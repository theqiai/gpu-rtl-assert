// UMA-VerifyPipe: per-cycle signal snapshots from an RTL simulator, checked on
// the Apple-silicon GPU without copying them.
//
// The simulator thread writes one row of 32-bit words per clock cycle straight
// into a Metal shared-storage buffer (a "chunk"). When a chunk fills, it is
// handed to the GPU asynchronously and the simulator carries on into the next
// one. The GPU accumulates per-bit toggle counts and evaluates temporal rules.
//
// Definitions, for s[g][j] = word j captured at global cycle g (g = 0, 1, ...):
//
//   toggle[j][b]   number of g >= 1 where bit b of s[g][j] differs from s[g-1][j]
//
//   A(k), B(k)     (s[k][a_word] & a_mask) != 0,  (s[k][b_word] & b_mask) != 0
//
//   A rule with window W (1 .. UMA_OVERLAP-1) is evaluated at every g >= W:
//     UMA_RULE_RESPONSE  attempt when A(g-W); passes if B(k) for some k in (g-W, g]
//     UMA_RULE_STABLE    attempt when A(g-W); passes if s[k][b_word] & b_mask is
//                        unchanged from cycle g-W for every k in (g-W, g]
//     UMA_RULE_NEVER     attempt when A(g);   passes unless B(g)
//   hits = attempts, fails = attempts that did not pass,
//   first_fail = smallest g that failed (UINT64_MAX if none).
//
// Field rules are the multi-bit shapes. A field is a run of f_len bits of the
// row (1 .. UMA_FIELD_MAX_BITS), where row bit i is bit i % 32 of word i / 32,
// so a field may start anywhere and span many words. F(k) is the field at
// f_pos and S(k) the field of the same length at s_pos, both at cycle k.
// X(v) is v itself for f_len <= 32 and otherwise its 32-column parity: the
// XOR of its consecutive 32-bit pieces (the last one zero-extended), so that
// X(F) == X(S) is equality for short fields and a checksum for long ones; any
// single-bit difference always shows. With D = delay (0 .. UMA_OVERLAP-1) a
// field rule is evaluated at every g >= max(D, 1), and A(g) counts as true
// when a_mask is 0:
//     UMA_RULE_ONEHOT   attempt when A(g); passes if exactly one bit of F(g) is set
//     UMA_RULE_ONEHOT0  attempt when A(g); passes if at most one bit of F(g) is set
//     UMA_RULE_EQUAL    attempt when A(g); passes if X(F(g)) == X(S(g-D))
//     UMA_RULE_COPY     attempt when F(g) != F(g-1) in any bit;
//                       passes if X(F(g)) == X(S(g-D)). "A register changes
//                       only to the value its source held D cycles earlier."
// b_word, b_mask and window are not used by a field rule; neither are a_word
// and a_mask by UMA_RULE_COPY.
//
// A rule looks back at most UMA_OVERLAP-1 cycles, so each chunk is preceded by
// a header holding the last UMA_OVERLAP rows of the chunk before it.
//
// Monitors are the second kind of check. A rule is a fixed-window predicate on
// two bits; a monitor is a small state machine that reads up to four fields of
// every row in cycle order and carries its state from one chunk to the next, so
// it can count, remember tags and time out over any distance. One GPU thread
// runs one monitor over a chunk. With f0..f3 the monitor's fields at cycle g:
//
//   UMA_MON_TAG       f0 = request fired, f1 = its tag, f2 = response fired,
//                     f3 = its tag. Pending requests are kept oldest first.
//                     Each cycle, in this order:
//                       1. response: hits += 1; the oldest pending request with
//                          that tag is retired. None pending is failure code 1
//                          (if flags & UMA_TAG_CHECK_UNKNOWN), aux = the tag.
//                       2. age: every pending request issued at cycle t with
//                          g - t > limit (limit != 0) that has not failed yet is
//                          failure code 3, aux = its tag. A request fails once.
//                       3. request: appended. More than max_out pending
//                          (max_out != 0) is failure code 2, aux = the count.
//                          A request that does not fit in UMA_TAG_CAPACITY is
//                          dropped and is failure code 4.
//   UMA_MON_QUORUM    f0 = barrier released, f1 = barrier id, f2 = arrival
//                     masks of all barriers (`limit` bits each), f3 = arrivals
//                     the release needed. At a release, hits += 1 and the
//                     number of bits set in that barrier's mask at cycle g-1
//                     (0 at g = 0) must equal f3; otherwise failure code 1,
//                     aux = id | found << 8 | needed << 16.
//   UMA_MON_PROGRESS  f0 = active mask, f1 = stalled mask, f2 and f3 = masks of
//                     warps that are waiting legitimately, each `max_out` bits
//                     per group and OR-ed over groups (width 0 = unused). A
//                     warp (bit w < 8) that is active, stalled and not waiting
//                     for more than `limit` consecutive cycles is failure code
//                     1 at the first cycle over the limit, aux = w.
//   UMA_MON_EVENT     f0 = a bit. hits counts the cycles it is set. Never fails.
//
//   first_hit = first cycle that added to hits, first_fail = first failing
//   cycle; fail_code and fail_aux describe that first failure.
//
// Heat is the third output: a matrix of counters, one row per epoch of
// `epoch_rows` cycles (epoch e covers cycles [e * epoch_rows, (e+1) * epoch_rows))
// and one column per unit or statistic the caller defines. Each heat term adds
// to one column, every cycle g, with a and b the term's words at cycle g:
//
//   UMA_HEAT_TOGGLE  popcount((a(g) ^ a(g-1)) & a_mask), nothing at g = 0
//   UMA_HEAT_LEVEL   popcount(a(g) & a_mask)
//   UMA_HEAT_AND     popcount((a(g) >> a_shift) & (b(g) >> b_shift) & a_mask)
//
// A column that sums toggle terms is the switching activity of the bits those
// terms cover; a level or and column counts signal-cycles (a stalled warp, a
// stalled cache bank), to be divided by the cycles in the epoch.

#ifndef UMA_VERIFY_PIPE_H
#define UMA_VERIFY_PIPE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UMA_OVERLAP 16
#define UMA_FIELD_MAX_BITS 4096

enum uma_mode {
  UMA_MODE_CPU_REF      = 0,  // streaming CPU reference, evaluated synchronously
  UMA_MODE_GPU_ZEROCOPY = 1,  // Arm T1: rows written into MTLStorageModeShared
  UMA_MODE_GPU_COPY     = 2   // Arm C3: rows written to host memory, then
                              // memcpy -> staging buffer -> blit -> private buffer
};

enum uma_rule_kind {
  UMA_RULE_RESPONSE = 0,
  UMA_RULE_STABLE   = 1,
  UMA_RULE_NEVER    = 2,
  UMA_RULE_ONEHOT   = 3,
  UMA_RULE_ONEHOT0  = 4,
  UMA_RULE_EQUAL    = 5,
  UMA_RULE_COPY     = 6
};

typedef struct uma_rule {
  uint32_t kind;
  uint32_t a_word, a_mask;
  uint32_t b_word, b_mask;
  uint32_t window;
  // Field rules only (UMA_RULE_ONEHOT and later); zero in the three above.
  uint32_t f_pos, f_len;
  uint32_t s_pos;
  uint32_t delay;
} uma_rule_t;

typedef struct uma_rule_result {
  uint32_t hits;
  uint32_t fails;
  uint64_t first_fail;
} uma_rule_result_t;

// One signal inside a probe word: bits [shift, shift + width) of word `word`.
typedef struct uma_field {
  uint32_t word;
  uint8_t  shift;
  uint8_t  width;   // 1..32, shift + width <= 32; 0 where a monitor field is unused
} uma_field_t;

#define UMA_TAG_CAPACITY      64   // pending requests one tag monitor can hold
#define UMA_TAG_CHECK_UNKNOWN 1u   // uma_monitor.flags
#define UMA_MAX_MONITORS      4096

enum uma_monitor_kind {
  UMA_MON_TAG      = 0,
  UMA_MON_QUORUM   = 1,
  UMA_MON_PROGRESS = 2,
  UMA_MON_EVENT    = 3
};

typedef struct uma_monitor {
  uint32_t kind;
  uint32_t limit;
  uint32_t max_out;
  uint32_t flags;
  uma_field_t f[4];
} uma_monitor_t;

enum uma_heat_kind {
  UMA_HEAT_TOGGLE = 0,
  UMA_HEAT_LEVEL  = 1,
  UMA_HEAT_AND    = 2
};

typedef struct uma_heat_term {
  uint32_t kind;
  uint32_t col;              // column the term adds to, < heat_cols
  uint32_t a_word, a_mask;
  uint32_t b_word;           // UMA_HEAT_AND only
  uint32_t a_shift, b_shift; // UMA_HEAT_AND only
  uint32_t pad;
} uma_heat_term_t;

typedef struct uma_monitor_result {
  uint64_t first_fail;   // UINT64_MAX if none
  uint64_t first_hit;    // UINT64_MAX if none
  uint32_t hits;
  uint32_t fails;
  uint32_t fail_code;
  uint32_t fail_aux;
} uma_monitor_result_t;

// The first monitor failure of a run: the earliest failing cycle of the first
// chunk in which any monitor failed (lowest monitor index on a tie).
typedef struct uma_trigger {
  uint64_t cycle;
  uint32_t monitor;
  uint32_t code;
  uint32_t aux;
  uint64_t known_ns;       // CLOCK_UPTIME_RAW when the evaluator reported it
  uint64_t known_cycles;   // cycles handed to the evaluator by then
} uma_trigger_t;

// Rows copied out of the ring by uma_capture_window(). Free with uma_free_window().
typedef struct uma_window {
  uint64_t  first_cycle;
  uint32_t  rows;
  uint32_t  words;
  uint32_t* data;          // rows * words
  uint64_t  copy_ns;       // time the copy took on the calling thread
} uma_window_t;

typedef struct uma_dump_stats {
  uint64_t raw_bytes;
  uint64_t file_bytes;
  uint64_t compress_ns;    // wall time of compression + write, off the simulator thread
  int      error;
} uma_dump_stats_t;

typedef struct uma_config {
  uint32_t mode;             // enum uma_mode
  uint32_t words;            // 32-bit words captured per cycle
  uint32_t snaps_per_chunk;  // rows per chunk, UMA_OVERLAP .. 32768
  uint32_t num_chunks;       // chunks in the ring (>= 2; the design point is 3)
  uint32_t num_rules;
  const uma_rule_t* rules;   // copied
  // Also feed every row to the CPU reference and compare at uma_finish().
  // For the bit-exactness gate only: it puts the reference on the hot path.
  uint32_t shadow_check;
  // GPU tuning: rows of one probe word counted by one toggle thread, and rows
  // of one rule evaluated by one rule thread. 0 picks the default. Neither
  // affects results.
  uint32_t seg_rows;
  uint32_t sva_seg_rows;
  uint32_t num_monitors;     // at most UMA_MAX_MONITORS
  const uma_monitor_t* monitors;   // copied
  // Heat matrix; num_heat = 0 turns it off. epoch_rows must divide
  // snaps_per_chunk and be 16..63 or a multiple of 64. A column must not be
  // able to exceed 2^32 - 1 in one epoch.
  uint32_t num_heat;
  const uma_heat_term_t* heat;     // copied
  uint32_t heat_cols;
  uint32_t epoch_rows;
} uma_config_t;

typedef struct uma_stats {
  uint64_t cycles;
  uint64_t chunks;
  uint64_t stall_ns;     // simulator blocked because the next chunk was still on the GPU
  uint64_t submit_ns;    // header copy + command encoding + commit, on the simulator thread
  uint64_t copy_ns;      // UMA_MODE_GPU_COPY: host -> staging memcpy
  uint64_t gpu_ns;       // sum of GPUEndTime - GPUStartTime over all chunks
  uint64_t cpu_ref_ns;   // UMA_MODE_CPU_REF: time spent evaluating
  uint64_t shadow_toggle_mismatches;  // valid after uma_finish() with shadow_check
  uint64_t shadow_rule_mismatches;
  uint64_t shadow_monitor_mismatches;
  uint64_t shadow_heat_mismatches;
  uint32_t gpu_error;    // a command buffer reported an error
} uma_stats_t;

// The fields the per-cycle fast path touches. The rest of the object is private.
typedef struct uma_pipe {
  uint32_t* cur;   // row for the cycle being captured
  uint32_t* end;   // one past the last row of the current chunk
  uint32_t  words;
} uma_pipe_t;

uma_pipe_t* uma_create(const uma_config_t* cfg);
void        uma_chunk_full(uma_pipe_t* p);   // called by uma_commit()
void        uma_finish(uma_pipe_t* p);       // flush the partial chunk, wait for the GPU
void        uma_destroy(uma_pipe_t* p);

// Valid after uma_finish().
const uint32_t*          uma_toggle_counts(const uma_pipe_t* p);  // words * 32 counters
const uma_rule_result_t* uma_rule_results(const uma_pipe_t* p);   // num_rules entries
const uma_monitor_result_t* uma_monitor_results(const uma_pipe_t* p);   // num_monitors entries
// epochs * heat_cols counters, row-major; *epochs = ceil(cycles / epoch_rows).
const uint32_t*          uma_heat_counts(const uma_pipe_t* p, uint64_t* epochs);
void                     uma_get_stats(const uma_pipe_t* p, uma_stats_t* out);

// Flight recorder. All three are called on the simulator thread, between cycles.
//
// uma_poll_trigger: 1 and *out filled once a monitor failure has been reported
// by the evaluator, which is at the earliest when the chunk it lies in has been
// evaluated; 0 until then.
int  uma_poll_trigger(const uma_pipe_t* p, uma_trigger_t* out);
// uma_capture_window: copy the captured rows of cycles [first, last] that are
// still held in the ring (UMA_MODE_GPU_ZEROCOPY: the last num_chunks - 1 chunks
// and the one being written; the other modes keep only the chunk being
// written). The window is clipped to what is held; returns 0 if nothing is.
int  uma_capture_window(uma_pipe_t* p, uint64_t first, uint64_t last, uma_window_t* out);
void uma_free_window(uma_window_t* w);
// uma_dump_window: write `w` to `path` as a 64-byte header followed by the rows
// as concatenated zstd frames, compressed by `workers` threads at background
// QoS, which macOS runs on the efficiency cores. Blocks until the file is
// written; the caller's thread only waits. Header, little-endian:
//   char[8] "UMAWIN01", u32 words, u32 rows, u64 first_cycle, u64 trigger_cycle,
//   u32 monitor, u32 code, u32 aux, u32 frames, u64 raw_bytes, zero padding.
void uma_dump_window(const uma_window_t* w, const uma_trigger_t* trigger, const char* path,
                     uint32_t workers, uma_dump_stats_t* out);

// Deterministic synthetic rule set over `fields`, so every rule lands on live
// signal bits. A rule's antecedent is one bit of one field. Its consequent is
// one bit of another field, or for a stability rule that whole field.
void uma_gen_rules(uma_rule_t* out, uint32_t num_rules, const uma_field_t* fields,
                   uint32_t num_fields, uint64_t seed);


// Per-cycle fast path: fill uma_slot(p)[0 .. words), then uma_commit(p).
static inline uint32_t* uma_slot(uma_pipe_t* p) { return p->cur; }
static inline void uma_commit(uma_pipe_t* p) {
  p->cur += p->words;
  if (p->cur == p->end) uma_chunk_full(p);
}

#ifdef __cplusplus
}
#endif

#endif  // UMA_VERIFY_PIPE_H
