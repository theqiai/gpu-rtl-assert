// UMA-VerifyPipe implementation. See include/uma_verify_pipe.h for the
// definitions every evaluator in this file has to agree on.
//
// There are two evaluators and they share no code on purpose:
//   - the Metal kernels below work a chunk at a time, read history through the
//     overlap header, count toggles with bit-sliced carry-save counters, and
//     evaluate rules 32 cycles at a time on per-term bitstreams;
//   - Ref is a streaming CPU evaluator with no notion of chunks, its own
//     16-row history, one counter increment per toggled bit, and rules
//     evaluated one cycle at a time straight from their definitions.
// The bit-exactness gate is the two producing identical output.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "uma_verify_pipe.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <tuple>
#include <mutex>
#include <vector>

#include <zstd.h>

#include <dispatch/dispatch.h>
#include <time.h>

namespace {

const char* kShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define OVERLAP 16

struct Params {
  uint  words;
  uint  rows;
  uint  num_rules;
  uint  first;        // 1 for the chunk that starts at global cycle 0
  ulong base_cycle;   // global cycle of data row 0
  uint  seg_rows;     // rows handled by one uma_toggle thread
  uint  num_terms;
  uint  blk_stride;   // 32-row blocks per term in the bitstream buffer
  uint  seg_blocks;   // blocks handled by one uma_sva thread
  uint  num_monitors;
  uint  num_heat;
  uint  heat_cols;
  uint  epoch_rows;
  uint  heat_seg;     // rows handled by one uma_heat thread; divides epoch_rows
  uint  pad;
};

// kind 0: nonzero, 1: changed, 2: always, and over the field of `len` bits at
// row bit `pos`: 3: not exactly one bit set, 4: more than one bit set,
// 5: X(field) differs from X(field at spos, `delay` rows earlier), 6: changed.
struct Term    { uint word; uint mask; uint kind; uint len; uint pos; uint spos; uint delay; uint pad; };
struct RuleMap { uint kind; uint a_term; uint b_term; uint window; };
struct Result  { uint hits; uint fails; ulong first_fail; };

// A chunk is cut into segments of seg_rows rows and the grid is (item, segment):
// x is the probe word or rule, y the segment. A thread that walked a whole
// column alone would be one long chain of dependent, cache-missing loads; cut
// this way the threads running at any moment are spread over a few adjacent
// rows of the ring, which is contiguous memory. Partial results are combined
// with relaxed atomic adds, which is exact because addition commutes.

// planes[k] holds bit k of 32 independent counters, so adding a 32-bit toggle
// mask is a ripple-carry that usually stops at k = 1.
kernel void uma_toggle(device const uint*  ring [[buffer(0)]],
                       device atomic_uint* acc  [[buffer(1)]],
                       constant Params&    p    [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
  uint j = gid.x;
  uint r0 = gid.y * p.seg_rows;
  if (j >= p.words || r0 >= p.rows) return;
  uint r1 = min(r0 + p.seg_rows, p.rows);
  // Row 0 of a later chunk toggles against the last header row; cycle 0 of the
  // run has no predecessor.
  if (p.first != 0 && r0 == 0) r0 = 1;

  uint planes[16];
  for (uint k = 0; k < 16; ++k) planes[k] = 0;
  uint seen = 0;
  uint prev = ring[(OVERLAP + r0 - 1) * p.words + j];
  for (uint r = r0; r < r1; ++r) {
    uint cur = ring[(OVERLAP + r) * p.words + j];
    uint carry = cur ^ prev;
    prev = cur;
    seen |= carry;
    for (uint k = 0; carry != 0 && k < 16; ++k) {
      uint t = planes[k] & carry;
      planes[k] ^= carry;
      carry = t;
    }
  }
  // Most bits never toggle within a segment; only those that did are written.
  while (seen != 0) {
    uint b = ctz(seen);
    seen &= seen - 1;
    uint c = 0;
    for (uint k = 0; k < 16; ++k) c |= ((planes[k] >> b) & 1u) << k;
    atomic_fetch_add_explicit(&acc[j * 32 + b], c, memory_order_relaxed);
  }
}

// Rules are evaluated in two passes, because a rule thread that read the ring
// directly would touch one cache line per row for each of its two words.
//
// Pass 1, uma_terms: every distinct (word, mask, test) a rule refers to is a
// term. Thread (term, block) turns 32 consecutive ring rows of its term into
// one word of a bitstream: bit i is the test at ring row 32*block + i, where
// the test is "masked value is nonzero" or "masked value differs from the row
// before". Terms are sorted by word, so the threads of one block sweep that
// block of the ring in memory order.
// n bits (1..32) of a row starting at row bit `pos`. The second word is read
// only when the piece crosses into it, so a field that ends at the end of the
// row never reads past it.
static inline uint piece(device const uint* row, uint pos, uint n) {
  uint w = pos >> 5, s = pos & 31u;
  uint v = row[w] >> s;
  if (s + n > 32u) v |= row[w + 1] << (32u - s);
  return n == 32u ? v : (v & ((1u << n) - 1u));
}

static inline uint field_fold(device const uint* row, uint pos, uint len) {
  uint x = 0;
  for (uint o = 0; o < len; o += 32u) x ^= piece(row, pos + o, min(32u, len - o));
  return x;
}

static inline uint field_ones(device const uint* row, uint pos, uint len) {
  uint n = 0;
  for (uint o = 0; o < len; o += 32u) n += popcount(piece(row, pos + o, min(32u, len - o)));
  return n;
}

static inline bool field_differs(device const uint* a, device const uint* b, uint pos, uint len) {
  for (uint o = 0; o < len; o += 32u) {
    uint n = min(32u, len - o);
    if (piece(a, pos + o, n) != piece(b, pos + o, n)) return true;
  }
  return false;
}

kernel void uma_terms(device const uint* ring  [[buffer(0)]],
                      device const Term* terms [[buffer(1)]],
                      device uint*       bits  [[buffer(2)]],
                      constant Params&   p     [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
  uint t = gid.x;
  uint row = gid.y * 32;
  uint total = OVERLAP + p.rows;   // ring rows that hold data, header included
  if (t >= p.num_terms || row >= total) return;
  uint n = min(32u, total - row);
  Term T = terms[t];
  uint out = 0;
  if (T.kind == 0) {
    for (uint i = 0; i < n; ++i) {
      out |= uint((ring[(row + i) * p.words + T.word] & T.mask) != 0) << i;
    }
  } else if (T.kind == 1) {
    // Ring row 0 has no predecessor; no rule window reaches back that far.
    uint prev = ring[(row == 0 ? 0u : row - 1) * p.words + T.word] & T.mask;
    for (uint i = 0; i < n; ++i) {
      uint cur = ring[(row + i) * p.words + T.word] & T.mask;
      out |= uint(cur != prev) << i;
      prev = cur;
    }
  } else if (T.kind == 2) {
    out = n == 32u ? 0xFFFFFFFFu : ((1u << n) - 1u);
  } else if (T.kind == 3 || T.kind == 4) {
    for (uint i = 0; i < n; ++i) {
      uint ones = field_ones(ring + (row + i) * p.words, T.pos, T.len);
      out |= uint(T.kind == 3 ? ones != 1u : ones > 1u) << i;
    }
  } else if (T.kind == 5) {
    // Rows that have no row `delay` earlier in the ring are never evaluated.
    for (uint i = 0; i < n; ++i) {
      uint r = row + i;
      if (r < T.delay) continue;
      uint x = field_fold(ring + r * p.words, T.pos, T.len);
      uint y = field_fold(ring + (r - T.delay) * p.words, T.spos, T.len);
      out |= uint(x != y) << i;
    }
  } else {
    for (uint i = 0; i < n; ++i) {
      uint r = row + i;
      if (r == 0u) continue;
      out |= uint(field_differs(ring + r * p.words, ring + (r - 1u) * p.words, T.pos, T.len)) << i;
    }
  }
  bits[t * p.blk_stride + gid.y] = out;
}

// Pass 2, uma_sva: thread (rule, segment of blocks) evaluates 32 cycles at a
// time on the two bitstreams of its rule. With A the antecedent stream and B
// the consequent stream (for a stability rule, the "changed" stream), and bit
// i standing for cycle g:
//   never:     attempt = A(g)      fail = attempt & B(g)
//   response:  attempt = A(g - W)  fail = attempt & ~(B(g-W+1) | ... | B(g))
//   stable:    attempt = A(g - W)  fail = attempt &  (B(g-W+1) | ... | B(g))
// scratch holds, per rule, this chunk's {hits, fails, first failing row}.
kernel void uma_sva(device const uint*    bits    [[buffer(0)]],
                    device const RuleMap* rmap    [[buffer(1)]],
                    device atomic_uint*   scratch [[buffer(2)]],
                    constant Params&      p       [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x;
  uint k0 = gid.y * p.seg_blocks;
  uint total = OVERLAP + p.rows;
  uint nblk = (total + 31) / 32;
  if (i >= p.num_rules || k0 >= nblk) return;
  uint k1 = min(k0 + p.seg_blocks, nblk);
  RuleMap R = rmap[i];
  uint W = R.window;
  // First ring row that is evaluated: data row 0, or global cycle W.
  uint lo = OVERLAP + (p.first != 0 ? W : 0u);
  uint abase = R.a_term * p.blk_stride;
  uint bbase = R.b_term * p.blk_stride;
  uint a_prev = k0 > 0 ? bits[abase + k0 - 1] : 0u;
  uint b_prev = k0 > 0 ? bits[bbase + k0 - 1] : 0u;

  uint hits = 0, fails = 0, first = 0xFFFFFFFFu;
  for (uint k = k0; k < k1; ++k) {
    uint a = bits[abase + k];
    uint b = bits[bbase + k];
    uint row = k * 32;
    uint valid = 0xFFFFFFFFu;
    if (row < lo) valid = (lo - row >= 32) ? 0u : (0xFFFFFFFFu << (lo - row));
    if (row + 32 > total) valid &= 0xFFFFFFFFu >> (row + 32 - total);
    uint attempt, fail;
    if (R.kind == 2) {
      attempt = a & valid;
      fail = attempt & b;
    } else {
      // Bit 32+i of a 64-bit view is ring row `row + i`; the low half is the
      // block before, which is as far back as a window of at most 15 reaches.
      ulong a64 = (ulong(a) << 32) | ulong(a_prev);
      ulong b64 = (ulong(b) << 32) | ulong(b_prev);
      attempt = uint(a64 >> (32 - W)) & valid;
      ulong acc = b64;
      for (uint d = 1; d < W; ++d) acc |= b64 << d;
      uint any = uint(acc >> 32);
      fail = attempt & (R.kind == 0 ? ~any : any);
    }
    hits += popcount(attempt);
    if (fail != 0) {
      fails += popcount(fail);
      if (first == 0xFFFFFFFFu) first = row + ctz(fail) - OVERLAP;
    }
    a_prev = a;
    b_prev = b;
  }
  if (hits != 0) atomic_fetch_add_explicit(&scratch[3 * i], hits, memory_order_relaxed);
  if (fails != 0) {
    atomic_fetch_add_explicit(&scratch[3 * i + 1], fails, memory_order_relaxed);
    atomic_fetch_min_explicit(&scratch[3 * i + 2], first, memory_order_relaxed);
  }
}

// One thread per rule, after uma_sva: add this chunk's counts to the running
// results and clear the scratch. Chunks are folded in order, so the first one
// that reports a failing row fixes first_fail.
kernel void uma_sva_fold(device atomic_uint* scratch [[buffer(0)]],
                         device Result*      res     [[buffer(1)]],
                         constant Params&    p       [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid >= p.num_rules) return;
  uint hits  = atomic_exchange_explicit(&scratch[3 * gid], 0u, memory_order_relaxed);
  uint fails = atomic_exchange_explicit(&scratch[3 * gid + 1], 0u, memory_order_relaxed);
  uint first = atomic_exchange_explicit(&scratch[3 * gid + 2], 0xFFFFFFFFu, memory_order_relaxed);
  res[gid].hits += hits;
  res[gid].fails += fails;
  if (first != 0xFFFFFFFFu) {
    ulong g = p.base_cycle + first;
    if (g < res[gid].first_fail) res[gid].first_fail = g;
  }
}

// Monitors: thread i walks the chunk's rows in cycle order for monitor i, with
// its state loaded from and stored back to `state`, so chunk n+1 continues
// where chunk n stopped. Chunks are evaluated in order on one serial queue.
struct MonField  { uint word; uint shift; uint mask; uint pad; };
struct Monitor   { uint kind; uint limit; uint max_out; uint flags; MonField f[4]; };
struct MonResult { ulong first_fail; ulong first_hit; uint hits; uint fails; uint fail_code; uint fail_aux; };
struct MonState  { uint n; uint nf; uint prev; uint pad; uint ctr[8]; uint tags[64]; ulong ts[64]; };

#define MON_NONE 0xFFFFFFFFFFFFFFFFul
#define MON_HIT() { R.hits += 1; if (R.first_hit == MON_NONE) R.first_hit = g; }
#define MON_FAIL(code, aux) { \
    R.fails += 1; \
    if (R.first_fail == MON_NONE) { R.first_fail = g; R.fail_code = (code); R.fail_aux = (aux); } \
    if (chunk_first == 0xFFFFFFFFu) chunk_first = r; }

inline uint mon_get(device const uint* ring, uint base, MonField f) {
  return (ring[base + f.word] >> f.shift) & f.mask;
}

// OR of the `group`-bit slices of v.
inline uint mon_fold(uint v, uint group) {
  if (group == 0 || group >= 32) return v;
  uint m = (1u << group) - 1u;
  uint o = 0;
  while (v != 0) { o |= v & m; v >>= group; }
  return o;
}

kernel void uma_monitor(device const uint*    ring    [[buffer(0)]],
                        device const Monitor* mons    [[buffer(1)]],
                        device MonState*      state   [[buffer(2)]],
                        device MonResult*     res     [[buffer(3)]],
                        device atomic_uint*   summary [[buffer(4)]],
                        constant Params&      p       [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
  if (gid >= p.num_monitors) return;
  Monitor M = mons[gid];
  MonResult R = res[gid];
  MonState S = state[gid];
  uint chunk_first = 0xFFFFFFFFu;

  for (uint r = 0; r < p.rows; ++r) {
    ulong g = p.base_cycle + r;
    uint base = (OVERLAP + r) * p.words;
    if (M.kind == 0) {
      // The pending list is kept oldest first; entries [0, nf) have already
      // failed the age check. Issue cycles never decrease along the list, so
      // the next entry to grow too old is always entry nf.
      if (mon_get(ring, base, M.f[2]) != 0) {
        uint t = mon_get(ring, base, M.f[3]);
        MON_HIT()
        uint i = 0;
        while (i < S.n && S.tags[i] != t) ++i;
        if (i < S.n) {
          for (uint k = i + 1; k < S.n; ++k) { S.tags[k - 1] = S.tags[k]; S.ts[k - 1] = S.ts[k]; }
          S.n -= 1;
          if (i < S.nf) S.nf -= 1;
        } else if ((M.flags & 1u) != 0) {
          MON_FAIL(1u, t)
        }
      }
      if (M.limit != 0) {
        while (S.nf < S.n && g - S.ts[S.nf] > ulong(M.limit)) {
          MON_FAIL(3u, S.tags[S.nf])
          S.nf += 1;
        }
      }
      if (mon_get(ring, base, M.f[0]) != 0) {
        uint t = mon_get(ring, base, M.f[1]);
        if (S.n < 64) {
          S.tags[S.n] = t;
          S.ts[S.n] = g;
          S.n += 1;
          if (M.max_out != 0 && S.n > M.max_out) MON_FAIL(2u, S.n)
        } else {
          MON_FAIL(4u, t)
        }
      }
    } else if (M.kind == 1) {
      if (mon_get(ring, base, M.f[0]) != 0) {
        uint id = mon_get(ring, base, M.f[1]);
        uint need = mon_get(ring, base, M.f[3]);
        uint sh = id * M.limit;
        uint found = sh < 32 ? popcount((S.prev >> sh) & ((1u << M.limit) - 1u)) : 0u;
        MON_HIT()
        if (found != need) MON_FAIL(1u, id | (found << 8) | (need << 16))
      }
      S.prev = mon_get(ring, base, M.f[2]);
    } else if (M.kind == 2) {
      uint waiting = mon_fold(mon_get(ring, base, M.f[2]), M.max_out)
                   | mon_fold(mon_get(ring, base, M.f[3]), M.max_out);
      uint stuck = mon_get(ring, base, M.f[0]) & mon_get(ring, base, M.f[1]) & ~waiting;
      for (uint w = 0; w < 8; ++w) {
        if (((stuck >> w) & 1u) != 0) {
          if (S.ctr[w] != 0xFFFFFFFFu) S.ctr[w] += 1;
          if (S.ctr[w] == M.limit + 1u) MON_FAIL(1u, w)
        } else {
          S.ctr[w] = 0;
        }
      }
    } else {
      if (mon_get(ring, base, M.f[0]) != 0) MON_HIT()
    }
  }

  state[gid] = S;
  res[gid] = R;
  // Earliest failing row of this chunk over all monitors, lowest index on a tie.
  if (chunk_first != 0xFFFFFFFFu) {
    atomic_fetch_min_explicit(&summary[0], (chunk_first << 12) | gid, memory_order_relaxed);
  }
}

// Heat: the grid is (term, segment) as for uma_toggle, and a segment lies in
// one epoch, so thread (j, y) adds its count to cell (epoch of y, column of j)
// of this chunk's matrix. Terms are sorted by word.
struct HeatTerm { uint kind; uint col; uint a_word; uint a_mask; uint b_word; uint a_shift; uint b_shift; uint pad; };

kernel void uma_heat(device const uint*     ring  [[buffer(0)]],
                     device const HeatTerm* terms [[buffer(1)]],
                     device atomic_uint*    out   [[buffer(2)]],
                     constant Params&       p     [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
  uint r0 = gid.y * p.heat_seg;
  if (gid.x >= p.num_heat || r0 >= p.rows) return;
  uint r1 = min(r0 + p.heat_seg, p.rows);
  HeatTerm T = terms[gid.x];
  uint cell = (r0 / p.epoch_rows) * p.heat_cols + T.col;
  uint n = 0;
  if (T.kind == 0) {
    if (p.first != 0 && r0 == 0) r0 = 1;
    uint prev = ring[(OVERLAP + r0 - 1) * p.words + T.a_word];
    for (uint r = r0; r < r1; ++r) {
      uint cur = ring[(OVERLAP + r) * p.words + T.a_word];
      n += popcount((cur ^ prev) & T.a_mask);
      prev = cur;
    }
  } else if (T.kind == 1) {
    for (uint r = r0; r < r1; ++r) n += popcount(ring[(OVERLAP + r) * p.words + T.a_word] & T.a_mask);
  } else {
    for (uint r = r0; r < r1; ++r) {
      uint base = (OVERLAP + r) * p.words;
      n += popcount((ring[base + T.a_word] >> T.a_shift) & (ring[base + T.b_word] >> T.b_shift) & T.a_mask);
    }
  }
  if (n != 0) atomic_fetch_add_explicit(&out[cell], n, memory_order_relaxed);
}
)METAL";

struct Params {
  uint32_t words;
  uint32_t rows;
  uint32_t num_rules;
  uint32_t first;
  uint64_t base_cycle;
  uint32_t seg_rows;
  uint32_t num_terms;
  uint32_t blk_stride;
  uint32_t seg_blocks;
  uint32_t num_monitors;
  uint32_t num_heat;
  uint32_t heat_cols;
  uint32_t epoch_rows;
  uint32_t heat_seg;
  uint32_t pad;
};
static_assert(sizeof(Params) == 64 && sizeof(uma_heat_term_t) == 32, "must match the Metal structs");

struct MonField { uint32_t word, shift, mask, pad; };
struct GpuMonitor { uint32_t kind, limit, max_out, flags; MonField f[4]; };
struct MonState { uint32_t n, nf, prev, pad; uint32_t ctr[8]; uint32_t tags[UMA_TAG_CAPACITY]; uint64_t ts[UMA_TAG_CAPACITY]; };
static_assert(sizeof(GpuMonitor) == 80 && sizeof(MonState) == 816 && sizeof(uma_monitor_result_t) == 32,
              "must match the Metal structs");
static_assert(UMA_TAG_CAPACITY == 64, "the Metal kernel hard-codes the capacity");

struct Term { uint32_t word, mask, kind, len, pos, spos, delay, pad; };
struct RuleMap { uint32_t kind, a_term, b_term, window; };
enum : uint32_t { kTermNonzero = 0, kTermChanged = 1, kTermAlways = 2, kTermNotOneHot = 3, kTermMultiHot = 4,
                  kTermFieldDiffers = 5, kTermFieldChanged = 6 };
static_assert(sizeof(Term) == 32 && sizeof(RuleMap) == 16, "must match the Metal structs");

// Rows per GPU thread when the caller does not choose (see uma_kernel_bench).
constexpr uint32_t kDefaultSegRows = 64;
constexpr uint32_t kDefaultSvaSegRows = 256;
static_assert(sizeof(uma_rule_result_t) == 16, "must match the Metal structs");

inline uint64_t now_ns() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// CPU reference for one monitor, written from the definitions in the header
// and sharing nothing with the kernel: pending requests carry their own
// "already failed" flag and every one of them is examined every cycle.
struct RefMonitor {
  uma_monitor_t m;
  uma_monitor_result_t r{UINT64_MAX, UINT64_MAX, 0, 0, 0, 0};
  struct Pending { uint32_t tag; uint64_t issued; bool failed; };
  std::vector<Pending> pending;
  uint32_t prev_masks = 0;
  uint32_t stuck_for[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  static uint32_t field(const uint32_t* row, const uma_field_t& f) {
    if (f.width == 0) return 0;
    const uint32_t v = row[f.word] >> f.shift;
    return f.width >= 32 ? v : (v & ((1u << f.width) - 1));
  }
  void hit(uint64_t g) {
    r.hits += 1;
    if (r.first_hit == UINT64_MAX) r.first_hit = g;
  }
  void fail(uint64_t g, uint32_t code, uint32_t aux) {
    r.fails += 1;
    if (r.first_fail == UINT64_MAX) { r.first_fail = g; r.fail_code = code; r.fail_aux = aux; }
  }
  static uint32_t any_group(uint32_t v, uint32_t group) {
    if (group == 0 || group >= 32) return v;
    uint32_t out = 0;
    for (uint32_t lo = 0; lo < 32; lo += group) out |= (v >> lo) & ((1u << group) - 1);
    return out;
  }

  void feed(uint64_t g, const uint32_t* row) {
    switch (m.kind) {
      case UMA_MON_TAG: {
        if (field(row, m.f[2]) != 0) {
          const uint32_t tag = field(row, m.f[3]);
          hit(g);
          bool found = false;
          for (size_t i = 0; i < pending.size(); ++i) {
            if (pending[i].tag == tag) { pending.erase(pending.begin() + long(i)); found = true; break; }
          }
          if (!found && (m.flags & UMA_TAG_CHECK_UNKNOWN)) fail(g, 1, tag);
        }
        if (m.limit != 0) {
          for (Pending& e : pending) {
            if (!e.failed && g - e.issued > m.limit) { e.failed = true; fail(g, 3, e.tag); }
          }
        }
        if (field(row, m.f[0]) != 0) {
          const uint32_t tag = field(row, m.f[1]);
          if (pending.size() < UMA_TAG_CAPACITY) {
            pending.push_back(Pending{tag, g, false});
            if (m.max_out != 0 && pending.size() > m.max_out) fail(g, 2, uint32_t(pending.size()));
          } else {
            fail(g, 4, tag);
          }
        }
        break;
      }
      case UMA_MON_QUORUM: {
        if (field(row, m.f[0]) != 0) {
          const uint32_t id = field(row, m.f[1]);
          const uint32_t need = field(row, m.f[3]);
          uint32_t found = 0;
          for (uint32_t b = 0; b < m.limit; ++b) {
            const uint64_t bit = uint64_t(id) * m.limit + b;
            if (bit < 32 && ((prev_masks >> bit) & 1u)) found += 1;
          }
          hit(g);
          if (found != need) fail(g, 1, id | (found << 8) | (need << 16));
        }
        prev_masks = field(row, m.f[2]);
        break;
      }
      case UMA_MON_PROGRESS: {
        const uint32_t waiting = any_group(field(row, m.f[2]), m.max_out) | any_group(field(row, m.f[3]), m.max_out);
        const uint32_t active = field(row, m.f[0]), stalled = field(row, m.f[1]);
        for (uint32_t w = 0; w < 8; ++w) {
          const bool stuck = ((active >> w) & 1u) && ((stalled >> w) & 1u) && !((waiting >> w) & 1u);
          if (!stuck) { stuck_for[w] = 0; continue; }
          if (stuck_for[w] != UINT32_MAX) stuck_for[w] += 1;
          if (stuck_for[w] == m.limit + 1) fail(g, 1, w);
        }
        break;
      }
      default:
        if (field(row, m.f[0]) != 0) hit(g);
        break;
    }
  }
};

// Streaming CPU reference: one row at a time, straight from the definitions.
struct Ref {
  uint32_t words;
  std::vector<uma_rule_t> rules;
  std::vector<RefMonitor> monitors;
  std::vector<uint32_t> hist;   // UMA_OVERLAP rows, indexed by cycle % UMA_OVERLAP
  std::vector<uint32_t> toggles;
  std::vector<uma_rule_result_t> results;
  std::vector<uma_heat_term_t> heat_terms;
  std::vector<uint32_t> heat;   // one row of heat_cols counters per epoch begun
  uint32_t heat_cols = 0, epoch_rows = 0;
  uint64_t g = 0;

  Ref(uint32_t w, const std::vector<uma_rule_t>& r)
      : words(w), rules(r), hist(size_t(UMA_OVERLAP) * w, 0), toggles(size_t(w) * 32, 0),
        results(r.size(), uma_rule_result_t{0, 0, UINT64_MAX}) {}

  uint32_t at(uint64_t cycle, uint32_t word) const {
    return hist[size_t(cycle % UMA_OVERLAP) * words + word];
  }
  // Field rules, one row bit at a time.
  uint32_t bit(uint64_t cycle, uint32_t pos) const { return (at(cycle, pos / 32) >> (pos % 32)) & 1u; }
  uint32_t fold(uint64_t cycle, uint32_t pos, uint32_t len) const {
    uint32_t x = 0;
    for (uint32_t i = 0; i < len; ++i) x ^= bit(cycle, pos + i) << (i % 32);
    return x;
  }
  bool field_rule(const uma_rule_t& R, bool* pass) const {
    if (R.kind == UMA_RULE_COPY) {
      bool changed = false;
      for (uint32_t i = 0; i < R.f_len && !changed; ++i) changed = bit(g, R.f_pos + i) != bit(g - 1, R.f_pos + i);
      if (!changed) return false;
    } else if (R.a_mask != 0 && (at(g, R.a_word) & R.a_mask) == 0) {
      return false;
    }
    if (R.kind == UMA_RULE_ONEHOT || R.kind == UMA_RULE_ONEHOT0) {
      uint32_t ones = 0;
      for (uint32_t i = 0; i < R.f_len; ++i) ones += bit(g, R.f_pos + i);
      *pass = R.kind == UMA_RULE_ONEHOT ? ones == 1 : ones <= 1;
    } else {
      *pass = fold(g, R.f_pos, R.f_len) == fold(g - R.delay, R.s_pos, R.f_len);
    }
    return true;
  }

  void feed(const uint32_t* row) {
    uint32_t* cur = &hist[size_t(g % UMA_OVERLAP) * words];
    std::memcpy(cur, row, size_t(words) * 4);
    if (g >= 1) {
      const uint32_t* prev = &hist[size_t((g - 1) % UMA_OVERLAP) * words];
      for (uint32_t j = 0; j < words; ++j) {
        uint32_t x = cur[j] ^ prev[j];
        while (x) {
          toggles[size_t(j) * 32 + __builtin_ctz(x)] += 1;
          x &= x - 1;
        }
      }
    }
    for (size_t i = 0; i < rules.size(); ++i) {
      const uma_rule_t& R = rules[i];
      const uint64_t W = R.kind > UMA_RULE_NEVER ? (R.delay > 1 ? R.delay : 1) : R.window;
      if (g < W) continue;
      bool pass;
      if (R.kind > UMA_RULE_NEVER) {
        if (!field_rule(R, &pass)) continue;
      } else if (R.kind == UMA_RULE_NEVER) {
        if ((at(g, R.a_word) & R.a_mask) == 0) continue;
        pass = (at(g, R.b_word) & R.b_mask) == 0;
      } else {
        if ((at(g - W, R.a_word) & R.a_mask) == 0) continue;
        if (R.kind == UMA_RULE_RESPONSE) {
          pass = false;
          for (uint64_t k = g - W + 1; k <= g; ++k) {
            if ((at(k, R.b_word) & R.b_mask) != 0) { pass = true; break; }
          }
        } else {
          const uint32_t held = at(g - W, R.b_word) & R.b_mask;
          pass = true;
          for (uint64_t k = g - W + 1; k <= g; ++k) {
            if ((at(k, R.b_word) & R.b_mask) != held) { pass = false; break; }
          }
        }
      }
      results[i].hits += 1;
      if (!pass) {
        results[i].fails += 1;
        if (g < results[i].first_fail) results[i].first_fail = g;
      }
    }
    for (RefMonitor& M : monitors) M.feed(g, row);
    if (!heat_terms.empty()) {
      if (g % epoch_rows == 0) heat.resize(heat.size() + heat_cols, 0);
      uint32_t* cells = &heat[size_t(g / epoch_rows) * heat_cols];
      for (const uma_heat_term_t& T : heat_terms) {
        uint32_t v;
        if (T.kind == UMA_HEAT_TOGGLE) {
          if (g == 0) continue;
          v = (at(g, T.a_word) ^ at(g - 1, T.a_word)) & T.a_mask;
        } else if (T.kind == UMA_HEAT_LEVEL) {
          v = at(g, T.a_word) & T.a_mask;
        } else {
          v = (at(g, T.a_word) >> T.a_shift) & (at(g, T.b_word) >> T.b_shift) & T.a_mask;
        }
        uint32_t n = 0;
        for (; v != 0; v &= v - 1) ++n;
        cells[T.col] += n;
      }
    }
    ++g;
  }
};

struct Slot {
  id<MTLBuffer> shared;          // T1: the chunk itself. C3: the staging buffer.
  id<MTLBuffer> priv;            // C3 only
  id<MTLBuffer> summary;         // earliest monitor failure of the chunk in this slot
  id<MTLBuffer> heat;            // heat matrix of the chunk in this slot
  dispatch_semaphore_t sem;      // held from first write until the GPU is done
};

struct Pipe {
  uma_pipe_t pub;                // must stay first: the public handle points here
  uma_config_t cfg;
  std::vector<uma_rule_t> rules;
  size_t row_bytes = 0;
  size_t chunk_bytes = 0;        // header + rows

  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> pso_toggle, pso_terms, pso_sva, pso_fold, pso_monitor, pso_heat;
  id<MTLBuffer> heat_terms_buf;
  std::vector<uma_heat_term_t> heat_terms;   // sorted by a_word
  uint32_t heat_seg = 0;
  std::mutex heat_mu;                        // guards out_heat while chunks are in flight
  std::vector<uint32_t> out_heat;
  id<MTLBuffer> acc_buf, terms_buf, rmap_buf, bits_buf, res_buf, scratch_buf;
  id<MTLBuffer> mon_buf, mon_state_buf, mon_res_buf;
  std::vector<uma_monitor_t> monitors;
  std::vector<uma_monitor_result_t> out_monitors;
  // 0 = none, 1 = being written, 2 = valid.
  std::atomic<int> trigger_state{0};
  uma_trigger_t trigger{};
  uint32_t seg_rows = kDefaultSegRows;
  uint32_t sva_seg_rows = kDefaultSvaSegRows;
  std::vector<Term> terms;       // distinct rule terms, sorted by word
  std::vector<RuleMap> rmap;     // each rule in terms of them
  uint32_t blk_stride = 0;
  id<MTLCommandBuffer> last_cb;
  std::vector<Slot> slots;
  uint32_t cur_slot = 0;

  uint32_t* host = nullptr;      // CPU_REF and GPU_COPY write here
  uint32_t* base = nullptr;      // header of the chunk being written
  uint64_t base_cycle = 0;

  Ref* ref = nullptr;            // CPU_REF evaluator, or the shadow check
  std::vector<uint32_t> out_toggles;
  std::vector<uma_rule_result_t> out_results;

  uma_stats_t stats{};
  std::atomic<uint64_t> gpu_ns{0};
  std::atomic<uint32_t> gpu_error{0};
  bool finished = false;
};

inline Pipe* impl(uma_pipe_t* p) { return reinterpret_cast<Pipe*>(p); }
inline const Pipe* impl(const uma_pipe_t* p) { return reinterpret_cast<const Pipe*>(p); }

bool is_gpu(const Pipe* P) { return P->cfg.mode != UMA_MODE_CPU_REF; }

void start_chunk(Pipe* P, uint32_t* base) {
  P->base = base;
  P->pub.cur = base + size_t(UMA_OVERLAP) * P->cfg.words;
  P->pub.end = P->pub.cur + size_t(P->cfg.snaps_per_chunk) * P->cfg.words;
}

// Encode both kernels over `ring` and commit. The completion handler releases
// the slot and records GPU time.
void commit_chunk(Pipe* P, uint32_t slot, uint32_t rows) {
  Slot& S = P->slots[slot];
  const bool copy = P->cfg.mode == UMA_MODE_GPU_COPY;
  const size_t used = (size_t(UMA_OVERLAP) + rows) * P->row_bytes;

  Params prm;
  prm.words = P->cfg.words;
  prm.rows = rows;
  prm.num_rules = P->cfg.num_rules;
  prm.first = P->base_cycle == 0 ? 1 : 0;
  prm.base_cycle = P->base_cycle;
  prm.seg_rows = P->seg_rows;
  prm.num_terms = uint32_t(P->terms.size());
  prm.blk_stride = P->blk_stride;
  prm.seg_blocks = P->sva_seg_rows / 32;
  prm.num_monitors = uint32_t(P->monitors.size());
  prm.num_heat = uint32_t(P->heat_terms.size());
  prm.heat_cols = P->cfg.heat_cols;
  prm.epoch_rows = P->cfg.epoch_rows;
  prm.heat_seg = P->heat_seg;
  prm.pad = 0;
  const NSUInteger segs = (rows + P->seg_rows - 1) / P->seg_rows;
  const NSUInteger blocks = (UMA_OVERLAP + rows + 31) / 32;

  id<MTLCommandBuffer> cb = [P->queue commandBuffer];
  if (copy) {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:S.shared sourceOffset:0 toBuffer:S.priv destinationOffset:0 size:used];
    [blit endEncoding];
  }
  id<MTLBuffer> ring = copy ? S.priv : S.shared;

  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:P->pso_toggle];
  [enc setBuffer:ring offset:0 atIndex:0];
  [enc setBuffer:P->acc_buf offset:0 atIndex:1];
  [enc setBytes:&prm length:sizeof(prm) atIndex:2];
  NSUInteger tg = P->pso_toggle.maxTotalThreadsPerThreadgroup;
  [enc dispatchThreads:MTLSizeMake(P->cfg.words, segs, 1)
      threadsPerThreadgroup:MTLSizeMake(tg < P->cfg.words ? tg : P->cfg.words, 1, 1)];
  if (P->cfg.num_rules > 0) {
    [enc setComputePipelineState:P->pso_terms];
    [enc setBuffer:ring offset:0 atIndex:0];
    [enc setBuffer:P->terms_buf offset:0 atIndex:1];
    [enc setBuffer:P->bits_buf offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof(prm) atIndex:3];
    NSUInteger xg = P->pso_terms.maxTotalThreadsPerThreadgroup;
    [enc dispatchThreads:MTLSizeMake(prm.num_terms, blocks, 1)
        threadsPerThreadgroup:MTLSizeMake(xg < prm.num_terms ? xg : prm.num_terms, 1, 1)];
    [enc setComputePipelineState:P->pso_sva];
    [enc setBuffer:P->bits_buf offset:0 atIndex:0];
    [enc setBuffer:P->rmap_buf offset:0 atIndex:1];
    [enc setBuffer:P->scratch_buf offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof(prm) atIndex:3];
    NSUInteger sg = P->pso_sva.maxTotalThreadsPerThreadgroup;
    [enc dispatchThreads:MTLSizeMake(P->cfg.num_rules, (blocks + prm.seg_blocks - 1) / prm.seg_blocks, 1)
        threadsPerThreadgroup:MTLSizeMake(sg < P->cfg.num_rules ? sg : P->cfg.num_rules, 1, 1)];
    [enc setComputePipelineState:P->pso_fold];
    [enc setBuffer:P->scratch_buf offset:0 atIndex:0];
    [enc setBuffer:P->res_buf offset:0 atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    NSUInteger fg = P->pso_fold.maxTotalThreadsPerThreadgroup;
    [enc dispatchThreads:MTLSizeMake(P->cfg.num_rules, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(fg < P->cfg.num_rules ? fg : P->cfg.num_rules, 1, 1)];
  }
  const uint32_t nmon = prm.num_monitors;
  if (nmon > 0) {
    *static_cast<uint32_t*>(S.summary.contents) = UINT32_MAX;
    [enc setComputePipelineState:P->pso_monitor];
    [enc setBuffer:ring offset:0 atIndex:0];
    [enc setBuffer:P->mon_buf offset:0 atIndex:1];
    [enc setBuffer:P->mon_state_buf offset:0 atIndex:2];
    [enc setBuffer:P->mon_res_buf offset:0 atIndex:3];
    [enc setBuffer:S.summary offset:0 atIndex:4];
    [enc setBytes:&prm length:sizeof(prm) atIndex:5];
    NSUInteger mg = P->pso_monitor.maxTotalThreadsPerThreadgroup;
    [enc dispatchThreads:MTLSizeMake(nmon, 1, 1) threadsPerThreadgroup:MTLSizeMake(mg < nmon ? mg : nmon, 1, 1)];
  }
  const uint32_t nheat = prm.num_heat;
  const size_t heat_cells = nheat ? size_t((rows + prm.epoch_rows - 1) / prm.epoch_rows) * prm.heat_cols : 0;
  const size_t heat_at = nheat ? size_t(P->base_cycle / prm.epoch_rows) * prm.heat_cols : 0;
  if (nheat > 0) {
    std::memset(S.heat.contents, 0, heat_cells * sizeof(uint32_t));
    {
      std::lock_guard<std::mutex> lock(P->heat_mu);
      P->out_heat.resize(heat_at + heat_cells, 0);
    }
    [enc setComputePipelineState:P->pso_heat];
    [enc setBuffer:ring offset:0 atIndex:0];
    [enc setBuffer:P->heat_terms_buf offset:0 atIndex:1];
    [enc setBuffer:S.heat offset:0 atIndex:2];
    [enc setBytes:&prm length:sizeof(prm) atIndex:3];
    NSUInteger hg = P->pso_heat.maxTotalThreadsPerThreadgroup;
    [enc dispatchThreads:MTLSizeMake(nheat, (rows + prm.heat_seg - 1) / prm.heat_seg, 1)
        threadsPerThreadgroup:MTLSizeMake(hg < nheat ? hg : nheat, 1, 1)];
  }
  [enc endEncoding];

  dispatch_semaphore_t sem = S.sem;
  id<MTLBuffer> heat = S.heat;
  id<MTLBuffer> summary = S.summary;
  const uint64_t chunk_base = P->base_cycle;
  [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
    if (done.error != nil) P->gpu_error.store(1);
    double dt = done.GPUEndTime - done.GPUStartTime;
    if (dt > 0) P->gpu_ns.fetch_add(uint64_t(dt * 1e9));
    if (nheat > 0) {
      // Out of the slot before it is released; the vector only ever grows.
      std::lock_guard<std::mutex> lock(P->heat_mu);
      std::memcpy(&P->out_heat[heat_at], heat.contents, heat_cells * sizeof(uint32_t));
    }
    if (nmon > 0) {
      // This slot's summary is not written again until the slot is released
      // below. The failing monitor's result entry was written during this
      // chunk; later chunks only rewrite its first-failure fields unchanged.
      const uint32_t v = *static_cast<const uint32_t*>(summary.contents);
      int expect = 0;
      if (v != UINT32_MAX && P->trigger_state.compare_exchange_strong(expect, 1)) {
        const uint32_t mon = v & 0xFFFu;
        const auto* mres = static_cast<const uma_monitor_result_t*>(P->mon_res_buf.contents);
        P->trigger.cycle = chunk_base + (v >> 12);
        P->trigger.monitor = mon;
        P->trigger.code = mres[mon].fail_code;
        P->trigger.aux = mres[mon].fail_aux;
        P->trigger.known_ns = now_ns();
        P->trigger.known_cycles = chunk_base + rows;
        P->trigger_state.store(2);
      }
    }
    dispatch_semaphore_signal(sem);
  }];
  [cb commit];
  P->last_cb = cb;
}

void feed_ref(Pipe* P, uint32_t rows) {
  const uint32_t* row = P->base + size_t(UMA_OVERLAP) * P->cfg.words;
  for (uint32_t r = 0; r < rows; ++r, row += P->cfg.words) P->ref->feed(row);
}

// Hand the rows written so far to the evaluator and set up the next chunk.
// `last` is the flush from uma_finish(): there is no next chunk to prepare.
void roll(Pipe* P, bool last) {
  const uint32_t words = P->cfg.words;
  const uint32_t rows = uint32_t((P->pub.cur - (P->base + size_t(UMA_OVERLAP) * words)) / words);
  if (rows == 0) return;
  // Where the next chunk's header comes from: the last UMA_OVERLAP rows written.
  const uint32_t* tail = P->base + size_t(rows) * words;
  const size_t header_bytes = size_t(UMA_OVERLAP) * P->row_bytes;

  switch (P->cfg.mode) {
    case UMA_MODE_CPU_REF: {
      const uint64_t t0 = now_ns();
      feed_ref(P, rows);
      P->stats.cpu_ref_ns += now_ns() - t0;
      if (P->trigger_state.load() == 0) {
        // Same choice as the GPU makes: this is the first chunk with a failure,
        // so every first_fail lies in it; take the earliest, lowest index first.
        uint64_t best = UINT64_MAX;
        uint32_t who = 0;
        for (size_t i = 0; i < P->ref->monitors.size(); ++i) {
          if (P->ref->monitors[i].r.first_fail < best) { best = P->ref->monitors[i].r.first_fail; who = uint32_t(i); }
        }
        if (best != UINT64_MAX) {
          P->trigger.cycle = best;
          P->trigger.monitor = who;
          P->trigger.code = P->ref->monitors[who].r.fail_code;
          P->trigger.aux = P->ref->monitors[who].r.fail_aux;
          P->trigger.known_ns = now_ns();
          P->trigger.known_cycles = P->base_cycle + rows;
          P->trigger_state.store(2);
        }
      }
      if (!last) start_chunk(P, P->host);
      break;
    }
    case UMA_MODE_GPU_ZEROCOPY: {
      if (P->ref) feed_ref(P, rows);
      const uint64_t t0 = now_ns();
      uint32_t next = P->cur_slot;
      uint32_t* nbase = nullptr;
      if (!last) {
        // The simulator only ever waits here, and only if the GPU has not yet
        // finished the chunk it wants to reuse.
        next = (P->cur_slot + 1) % P->cfg.num_chunks;
        dispatch_semaphore_wait(P->slots[next].sem, DISPATCH_TIME_FOREVER);
        nbase = static_cast<uint32_t*>(P->slots[next].shared.contents);
      }
      const uint64_t t1 = now_ns();
      if (!last) std::memcpy(nbase, tail, header_bytes);
      commit_chunk(P, P->cur_slot, rows);
      P->stats.stall_ns += t1 - t0;
      P->stats.submit_ns += now_ns() - t1;
      P->cur_slot = next;
      if (!last) start_chunk(P, nbase);
      break;
    }
    case UMA_MODE_GPU_COPY: {
      if (P->ref) feed_ref(P, rows);
      const uint64_t t0 = now_ns();
      Slot& S = P->slots[P->cur_slot];
      dispatch_semaphore_wait(S.sem, DISPATCH_TIME_FOREVER);
      const uint64_t t1 = now_ns();
      std::memcpy(S.shared.contents, P->host, (size_t(UMA_OVERLAP) + rows) * P->row_bytes);
      const uint64_t t2 = now_ns();
      commit_chunk(P, P->cur_slot, rows);
      if (!last) std::memcpy(P->host, tail, header_bytes);
      P->stats.stall_ns += t1 - t0;
      P->stats.copy_ns += t2 - t1;
      P->stats.submit_ns += now_ns() - t2;
      P->cur_slot = (P->cur_slot + 1) % P->cfg.num_chunks;
      if (!last) start_chunk(P, P->host);
      break;
    }
  }
  P->base_cycle += rows;
  P->stats.cycles += rows;
  P->stats.chunks += 1;
}

// Express every rule as two terms and keep one copy of each distinct term,
// ordered by probe word (see uma_terms).
void build_terms(Pipe* P) {
  auto key = [](const Term& t) {
    return std::make_tuple(t.word, t.mask, t.kind, t.len, t.pos, t.spos, t.delay);
  };
  std::vector<Term> all;
  all.reserve(P->rules.size() * 2);
  // A field rule is a NEVER over two streams: "attempt" and "attempt went wrong".
  auto a_term = [](const uma_rule_t& R) {
    if (R.kind == UMA_RULE_COPY) return Term{R.f_pos / 32, 0, kTermFieldChanged, R.f_len, R.f_pos, 0, 0, 0};
    if (R.kind > UMA_RULE_NEVER && R.a_mask == 0) return Term{0, 0, kTermAlways, 0, 0, 0, 0, 0};
    return Term{R.a_word, R.a_mask, kTermNonzero, 0, 0, 0, 0, 0};
  };
  auto b_term = [](const uma_rule_t& R) {
    switch (R.kind) {
      case UMA_RULE_STABLE:  return Term{R.b_word, R.b_mask, kTermChanged, 0, 0, 0, 0, 0};
      case UMA_RULE_ONEHOT:  return Term{R.f_pos / 32, 0, kTermNotOneHot, R.f_len, R.f_pos, 0, 0, 0};
      case UMA_RULE_ONEHOT0: return Term{R.f_pos / 32, 0, kTermMultiHot, R.f_len, R.f_pos, 0, 0, 0};
      case UMA_RULE_EQUAL:
      case UMA_RULE_COPY:    return Term{R.f_pos / 32, 0, kTermFieldDiffers, R.f_len, R.f_pos, R.s_pos, R.delay, 0};
      default:               return Term{R.b_word, R.b_mask, kTermNonzero, 0, 0, 0, 0, 0};
    }
  };
  for (const uma_rule_t& R : P->rules) {
    all.push_back(a_term(R));
    all.push_back(b_term(R));
  }
  std::sort(all.begin(), all.end(), [&](const Term& x, const Term& y) { return key(x) < key(y); });
  all.erase(std::unique(all.begin(), all.end(), [&](const Term& x, const Term& y) { return key(x) == key(y); }),
            all.end());
  auto find = [&](const Term& t) {
    return uint32_t(std::lower_bound(all.begin(), all.end(), t,
                                     [&](const Term& x, const Term& y) { return key(x) < key(y); }) - all.begin());
  };
  P->rmap.clear();
  for (const uma_rule_t& R : P->rules) {
    if (R.kind > UMA_RULE_NEVER) {
      P->rmap.push_back(RuleMap{UMA_RULE_NEVER, find(a_term(R)), find(b_term(R)), R.delay > 1 ? R.delay : 1});
    } else {
      P->rmap.push_back(RuleMap{R.kind, find(a_term(R)), find(b_term(R)), R.window});
    }
  }
  P->terms = std::move(all);
  P->blk_stride = (UMA_OVERLAP + P->cfg.snaps_per_chunk + 31) / 32;
}

bool init_gpu(Pipe* P) {
  build_terms(P);
  @autoreleasepool {
    P->dev = MTLCreateSystemDefaultDevice();
    if (P->dev == nil) return false;
    P->queue = [P->dev newCommandQueue];

    NSError* err = nil;
    id<MTLLibrary> lib = [P->dev newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                              options:nil
                                                error:&err];
    if (lib == nil) {
      std::fprintf(stderr, "uma: shader compile failed: %s\n", err.localizedDescription.UTF8String);
      return false;
    }
    P->pso_toggle = [P->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_toggle"] error:&err];
    P->pso_sva = [P->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_sva"] error:&err];
    P->pso_fold = [P->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_sva_fold"] error:&err];
    P->pso_terms = [P->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_terms"] error:&err];
    P->pso_monitor = [P->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_monitor"] error:&err];
    P->pso_heat = [P->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_heat"] error:&err];
    if (P->pso_toggle == nil || P->pso_terms == nil || P->pso_sva == nil || P->pso_fold == nil ||
        P->pso_monitor == nil || P->pso_heat == nil) {
      return false;
    }

    const bool copy = P->cfg.mode == UMA_MODE_GPU_COPY;
    P->slots.resize(P->cfg.num_chunks);
    for (Slot& S : P->slots) {
      S.shared = [P->dev newBufferWithLength:P->chunk_bytes options:MTLResourceStorageModeShared];
      if (copy) S.priv = [P->dev newBufferWithLength:P->chunk_bytes options:MTLResourceStorageModePrivate];
      S.summary = [P->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
      if (S.summary == nil) return false;
      std::memset(S.summary.contents, 0xFF, 16);
      if (!P->heat_terms.empty()) {
        const size_t hb = size_t(P->cfg.snaps_per_chunk / P->cfg.epoch_rows) * P->cfg.heat_cols * sizeof(uint32_t);
        S.heat = [P->dev newBufferWithLength:hb options:MTLResourceStorageModeShared];
        if (S.heat == nil) return false;
      }
      // Created at 0 and raised to 1: libdispatch aborts on disposing a
      // semaphore whose count is below its creation value, and the slot being
      // written is still held when the pipe is destroyed.
      S.sem = dispatch_semaphore_create(0);
      dispatch_semaphore_signal(S.sem);
      if (S.shared == nil || (copy && S.priv == nil)) return false;
      // Fault the pages in now so first-touch cost is not charged to the run.
      std::memset(S.shared.contents, 0, P->chunk_bytes);
    }

    const size_t acc_bytes = size_t(P->cfg.words) * 32 * sizeof(uint32_t);
    P->acc_buf = [P->dev newBufferWithLength:acc_bytes options:MTLResourceStorageModeShared];
    std::memset(P->acc_buf.contents, 0, acc_bytes);
    const size_t n = P->rules.empty() ? 1 : P->rules.size();
    const size_t nt = P->terms.empty() ? 1 : P->terms.size();
    P->terms_buf = [P->dev newBufferWithLength:nt * sizeof(Term) options:MTLResourceStorageModeShared];
    P->rmap_buf = [P->dev newBufferWithLength:n * sizeof(RuleMap) options:MTLResourceStorageModeShared];
    // Scratch that only the GPU touches: one bitstream per term for one chunk.
    P->bits_buf = [P->dev newBufferWithLength:nt * P->blk_stride * sizeof(uint32_t)
                                      options:MTLResourceStorageModePrivate];
    P->res_buf = [P->dev newBufferWithLength:n * sizeof(uma_rule_result_t) options:MTLResourceStorageModeShared];
    if (P->terms_buf == nil || P->rmap_buf == nil || P->bits_buf == nil || P->res_buf == nil) return false;
    if (!P->rules.empty()) {
      std::memcpy(P->terms_buf.contents, P->terms.data(), P->terms.size() * sizeof(Term));
      std::memcpy(P->rmap_buf.contents, P->rmap.data(), P->rmap.size() * sizeof(RuleMap));
    }
    auto* res = static_cast<uma_rule_result_t*>(P->res_buf.contents);
    for (size_t i = 0; i < n; ++i) res[i] = uma_rule_result_t{0, 0, UINT64_MAX};
    P->scratch_buf = [P->dev newBufferWithLength:n * 3 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (P->acc_buf == nil || P->scratch_buf == nil) return false;
    auto* scratch = static_cast<uint32_t*>(P->scratch_buf.contents);
    for (size_t i = 0; i < n; ++i) { scratch[3 * i] = 0; scratch[3 * i + 1] = 0; scratch[3 * i + 2] = UINT32_MAX; }

    if (!P->heat_terms.empty()) {
      const size_t tb = P->heat_terms.size() * sizeof(uma_heat_term_t);
      P->heat_terms_buf = [P->dev newBufferWithLength:tb options:MTLResourceStorageModeShared];
      if (P->heat_terms_buf == nil) return false;
      std::memcpy(P->heat_terms_buf.contents, P->heat_terms.data(), tb);
    }

    const size_t nm = P->monitors.empty() ? 1 : P->monitors.size();
    P->mon_buf = [P->dev newBufferWithLength:nm * sizeof(GpuMonitor) options:MTLResourceStorageModeShared];
    P->mon_state_buf = [P->dev newBufferWithLength:nm * sizeof(MonState) options:MTLResourceStorageModeShared];
    P->mon_res_buf = [P->dev newBufferWithLength:nm * sizeof(uma_monitor_result_t)
                                         options:MTLResourceStorageModeShared];
    if (P->mon_buf == nil || P->mon_state_buf == nil || P->mon_res_buf == nil) return false;
    std::memset(P->mon_buf.contents, 0, nm * sizeof(GpuMonitor));
    std::memset(P->mon_state_buf.contents, 0, nm * sizeof(MonState));
    auto* gm = static_cast<GpuMonitor*>(P->mon_buf.contents);
    auto* mr = static_cast<uma_monitor_result_t*>(P->mon_res_buf.contents);
    for (size_t i = 0; i < nm; ++i) mr[i] = uma_monitor_result_t{UINT64_MAX, UINT64_MAX, 0, 0, 0, 0};
    for (size_t i = 0; i < P->monitors.size(); ++i) {
      const uma_monitor_t& M = P->monitors[i];
      gm[i].kind = M.kind;
      gm[i].limit = M.limit;
      gm[i].max_out = M.max_out;
      gm[i].flags = M.flags;
      for (int k = 0; k < 4; ++k) {
        const uma_field_t& F = M.f[k];
        gm[i].f[k] = MonField{F.word, F.shift,
                              F.width == 0 ? 0u : (F.width >= 32 ? 0xFFFFFFFFu : ((1u << F.width) - 1)), 0};
      }
    }
    return true;
  }
}

}  // namespace

extern "C" {

uma_pipe_t* uma_create(const uma_config_t* cfg) {
  if (cfg == nullptr || cfg->words == 0 || cfg->mode > UMA_MODE_GPU_COPY) return nullptr;
  if (cfg->snaps_per_chunk < UMA_OVERLAP || cfg->snaps_per_chunk > 32768) return nullptr;
  if (cfg->mode != UMA_MODE_CPU_REF && cfg->num_chunks < 2) return nullptr;
  // The kernels index the ring with 32-bit arithmetic.
  if ((uint64_t(UMA_OVERLAP) + cfg->snaps_per_chunk) * cfg->words > UINT32_MAX) return nullptr;
  for (uint32_t i = 0; i < cfg->num_rules; ++i) {
    const uma_rule_t& R = cfg->rules[i];
    if (R.kind > UMA_RULE_COPY) return nullptr;
    if (R.kind > UMA_RULE_NEVER) {
      const uint64_t row_bits = uint64_t(cfg->words) * 32;
      if (R.f_len < 1 || R.f_len > UMA_FIELD_MAX_BITS || uint64_t(R.f_pos) + R.f_len > row_bits) return nullptr;
      if (R.kind >= UMA_RULE_EQUAL && (uint64_t(R.s_pos) + R.f_len > row_bits || R.delay >= UMA_OVERLAP)) return nullptr;
      if (R.kind != UMA_RULE_COPY && R.a_mask != 0 && R.a_word >= cfg->words) return nullptr;
      continue;
    }
    if (R.window < 1 || R.window >= UMA_OVERLAP) return nullptr;
    if (R.a_word >= cfg->words || R.b_word >= cfg->words) return nullptr;
  }
  if (cfg->num_monitors > UMA_MAX_MONITORS) return nullptr;
  for (uint32_t i = 0; i < cfg->num_monitors; ++i) {
    const uma_monitor_t& M = cfg->monitors[i];
    if (M.kind > UMA_MON_EVENT) return nullptr;
    for (const uma_field_t& F : M.f) {
      if (F.width == 0) continue;
      if (F.word >= cfg->words || F.width > 32 || uint32_t(F.shift) + F.width > 32) return nullptr;
    }
    if (M.kind == UMA_MON_QUORUM && (M.limit < 1 || M.limit > 16)) return nullptr;
    if (M.kind == UMA_MON_PROGRESS && (M.f[0].width > 8 || M.f[1].width > 8 || M.limit == UINT32_MAX)) return nullptr;
  }

  if (cfg->num_heat > 0) {
    const uint32_t E = cfg->epoch_rows;
    if (cfg->heat == nullptr || cfg->heat_cols == 0 || E < 16 || cfg->snaps_per_chunk % E != 0) return nullptr;
    if (E >= 64 && E % 64 != 0) return nullptr;
    for (uint32_t i = 0; i < cfg->num_heat; ++i) {
      const uma_heat_term_t& T = cfg->heat[i];
      if (T.kind > UMA_HEAT_AND || T.col >= cfg->heat_cols || T.a_word >= cfg->words) return nullptr;
      if (T.kind == UMA_HEAT_AND && (T.b_word >= cfg->words || T.a_shift > 31 || T.b_shift > 31)) return nullptr;
    }
  }

  Pipe* P = new Pipe();
  P->cfg = *cfg;
  P->cfg.rules = nullptr;
  P->cfg.monitors = nullptr;
  P->cfg.heat = nullptr;
  if (cfg->num_heat > 0) {
    P->heat_terms.assign(cfg->heat, cfg->heat + cfg->num_heat);
    // Memory order for the kernel; the result does not depend on the order.
    std::stable_sort(P->heat_terms.begin(), P->heat_terms.end(),
                     [](const uma_heat_term_t& x, const uma_heat_term_t& y) { return x.a_word < y.a_word; });
    P->heat_seg = cfg->epoch_rows >= 64 ? 64 : cfg->epoch_rows;
  }
  if (cfg->num_rules > 0) P->rules.assign(cfg->rules, cfg->rules + cfg->num_rules);
  if (cfg->num_monitors > 0) P->monitors.assign(cfg->monitors, cfg->monitors + cfg->num_monitors);
  P->pub.words = cfg->words;
  if (cfg->seg_rows != 0) P->seg_rows = cfg->seg_rows < 16 ? 16 : cfg->seg_rows;
  if (cfg->sva_seg_rows != 0) P->sva_seg_rows = cfg->sva_seg_rows < 32 ? 32 : cfg->sva_seg_rows;
  P->row_bytes = size_t(cfg->words) * sizeof(uint32_t);
  P->chunk_bytes = (size_t(UMA_OVERLAP) + cfg->snaps_per_chunk) * P->row_bytes;

  if (cfg->mode == UMA_MODE_CPU_REF || cfg->shadow_check) {
    P->ref = new Ref(cfg->words, P->rules);
    for (const uma_monitor_t& M : P->monitors) {
      RefMonitor rm;
      rm.m = M;
      P->ref->monitors.push_back(rm);
    }
    P->ref->heat_terms = P->heat_terms;
    P->ref->heat_cols = cfg->heat_cols;
    P->ref->epoch_rows = cfg->epoch_rows;
  }
  if (cfg->mode != UMA_MODE_GPU_ZEROCOPY) {
    P->host = static_cast<uint32_t*>(std::calloc(1, P->chunk_bytes));
    if (P->host == nullptr) { uma_destroy(&P->pub); return nullptr; }
  }
  if (is_gpu(P) && !init_gpu(P)) { uma_destroy(&P->pub); return nullptr; }

  if (cfg->mode == UMA_MODE_GPU_ZEROCOPY) {
    dispatch_semaphore_wait(P->slots[0].sem, DISPATCH_TIME_FOREVER);
    start_chunk(P, static_cast<uint32_t*>(P->slots[0].shared.contents));
  } else {
    start_chunk(P, P->host);
  }
  return &P->pub;
}

void uma_chunk_full(uma_pipe_t* p) {
  @autoreleasepool {
    roll(impl(p), false);
  }
}

void uma_finish(uma_pipe_t* p) {
  Pipe* P = impl(p);
  if (P->finished) return;
  @autoreleasepool {
    roll(P, true);
    P->pub.cur = P->pub.end = nullptr;
    if (is_gpu(P)) {
      // One serial queue: the last command buffer finishing means they all have.
      if (P->last_cb != nil) [P->last_cb waitUntilCompleted];
      P->last_cb = nil;
      const auto* acc = static_cast<const uint32_t*>(P->acc_buf.contents);
      P->out_toggles.assign(acc, acc + size_t(P->cfg.words) * 32);
      const auto* res = static_cast<const uma_rule_result_t*>(P->res_buf.contents);
      P->out_results.assign(res, res + P->rules.size());
      const auto* mres = static_cast<const uma_monitor_result_t*>(P->mon_res_buf.contents);
      P->out_monitors.assign(mres, mres + P->monitors.size());
      if (P->ref != nullptr) {
        if (P->out_heat.size() != P->ref->heat.size()) P->stats.shadow_heat_mismatches += 1;
        for (size_t i = 0; i < P->out_heat.size() && i < P->ref->heat.size(); ++i) {
          if (P->out_heat[i] != P->ref->heat[i]) P->stats.shadow_heat_mismatches += 1;
        }
        for (size_t i = 0; i < P->out_monitors.size(); ++i) {
          const uma_monitor_result_t& a = P->out_monitors[i];
          const uma_monitor_result_t& b = P->ref->monitors[i].r;
          if (a.first_fail != b.first_fail || a.first_hit != b.first_hit || a.hits != b.hits ||
              a.fails != b.fails || a.fail_code != b.fail_code || a.fail_aux != b.fail_aux) {
            P->stats.shadow_monitor_mismatches += 1;
          }
        }
        for (size_t i = 0; i < P->out_toggles.size(); ++i) {
          if (P->out_toggles[i] != P->ref->toggles[i]) P->stats.shadow_toggle_mismatches += 1;
        }
        for (size_t i = 0; i < P->out_results.size(); ++i) {
          const uma_rule_result_t& a = P->out_results[i];
          const uma_rule_result_t& b = P->ref->results[i];
          if (a.hits != b.hits || a.fails != b.fails || a.first_fail != b.first_fail) {
            P->stats.shadow_rule_mismatches += 1;
          }
        }
      }
    } else {
      P->out_toggles = P->ref->toggles;
      P->out_results = P->ref->results;
      P->out_heat = P->ref->heat;
      for (const RefMonitor& M : P->ref->monitors) P->out_monitors.push_back(M.r);
    }
  }
  P->stats.gpu_ns = P->gpu_ns.load();
  P->stats.gpu_error = P->gpu_error.load();
  P->finished = true;
}

void uma_destroy(uma_pipe_t* p) {
  if (p == nullptr) return;
  Pipe* P = impl(p);
  @autoreleasepool {
    // Never free buffers the GPU may still be reading.
    if (P->last_cb != nil) [P->last_cb waitUntilCompleted];
    delete P->ref;
    std::free(P->host);
    delete P;
  }
}

const uint32_t* uma_toggle_counts(const uma_pipe_t* p) {
  const Pipe* P = impl(p);
  return P->finished ? P->out_toggles.data() : nullptr;
}

const uint32_t* uma_heat_counts(const uma_pipe_t* p, uint64_t* epochs) {
  const Pipe* P = impl(p);
  if (!P->finished || P->cfg.heat_cols == 0) {
    if (epochs) *epochs = 0;
    return nullptr;
  }
  if (epochs) *epochs = P->out_heat.size() / P->cfg.heat_cols;
  return P->out_heat.data();
}

const uma_rule_result_t* uma_rule_results(const uma_pipe_t* p) {
  const Pipe* P = impl(p);
  return P->finished ? P->out_results.data() : nullptr;
}

const uma_monitor_result_t* uma_monitor_results(const uma_pipe_t* p) {
  const Pipe* P = impl(p);
  return P->finished ? P->out_monitors.data() : nullptr;
}

int uma_poll_trigger(const uma_pipe_t* p, uma_trigger_t* out) {
  const Pipe* P = impl(p);
  if (P->trigger_state.load() != 2) return 0;
  if (out != nullptr) *out = P->trigger;
  return 1;
}

int uma_capture_window(uma_pipe_t* p, uint64_t first, uint64_t last, uma_window_t* out) {
  Pipe* P = impl(p);
  if (out == nullptr || P->finished || P->pub.cur == nullptr) return 0;
  const uint64_t t0 = now_ns();
  const uint32_t words = P->cfg.words;
  const uint64_t S = P->cfg.snaps_per_chunk;
  const uint32_t* cur_data = P->base + size_t(UMA_OVERLAP) * words;
  const uint64_t in_cur = uint64_t(P->pub.cur - cur_data) / words;
  const uint64_t written = P->base_cycle + in_cur;
  if (written == 0) return 0;
  if (last >= written) last = written - 1;

  // Every chunk before the one being written is full, so chunk c holds cycles
  // [c*S, (c+1)*S) and, in zero-copy mode, lives in slot c % num_chunks until
  // the simulator starts writing chunk c + num_chunks there.
  const bool ring = P->cfg.mode == UMA_MODE_GPU_ZEROCOPY;
  const uint64_t cur_chunk = P->base_cycle / S;
  const uint64_t keep = ring ? P->cfg.num_chunks - 1 : 0;
  const uint64_t oldest = (cur_chunk > keep ? cur_chunk - keep : 0) * S;
  if (first < oldest) first = oldest;
  if (first > last) return 0;

  const uint64_t rows = last - first + 1;
  uint32_t* data = static_cast<uint32_t*>(std::malloc(size_t(rows) * P->row_bytes));
  if (data == nullptr) return 0;
  uint64_t g = first;
  while (g <= last) {
    const uint64_t c = g / S;
    const uint64_t n = std::min(last + 1, (c + 1) * S) - g;
    const uint32_t* src = (c == cur_chunk)
        ? cur_data
        : static_cast<const uint32_t*>(P->slots[c % P->cfg.num_chunks].shared.contents) + size_t(UMA_OVERLAP) * words;
    std::memcpy(data + size_t(g - first) * words, src + size_t(g - c * S) * words, size_t(n) * P->row_bytes);
    g += n;
  }
  out->first_cycle = first;
  out->rows = uint32_t(rows);
  out->words = words;
  out->data = data;
  out->copy_ns = now_ns() - t0;
  return 1;
}

void uma_free_window(uma_window_t* w) {
  if (w == nullptr) return;
  std::free(w->data);
  w->data = nullptr;
  w->rows = 0;
}

void uma_dump_window(const uma_window_t* w, const uma_trigger_t* trigger, const char* path,
                     uint32_t workers, uma_dump_stats_t* out) {
  uma_dump_stats_t st{};
  const uint64_t t0 = now_ns();
  if (workers == 0) workers = 1;
  if (workers > w->rows) workers = w->rows ? w->rows : 1;
  const size_t row_bytes = size_t(w->words) * 4;
  st.raw_bytes = uint64_t(w->rows) * row_bytes;

  struct Part { const void* src; size_t n; void* dst; size_t cap; size_t out; };
  std::vector<Part> parts(workers);
  for (uint32_t i = 0; i < workers; ++i) {
    const uint64_t r0 = uint64_t(w->rows) * i / workers, r1 = uint64_t(w->rows) * (i + 1) / workers;
    parts[i].src = w->data + size_t(r0) * w->words;
    parts[i].n = size_t(r1 - r0) * row_bytes;
    parts[i].cap = ZSTD_compressBound(parts[i].n);
    parts[i].dst = nullptr;
    parts[i].out = 0;
  }
  Part* pp = parts.data();
  uma_dump_stats_t* stp = &st;
  const uma_window_t win = *w;
  const uma_trigger_t trig = trigger ? *trigger : uma_trigger_t{};
  const std::string file(path);

  // Everything below runs at background QoS: the frames in parallel, then the
  // file write. The calling thread does nothing but wait.
  dispatch_queue_t q = dispatch_queue_create(
      "uma.recorder", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_BACKGROUND, 0));
  dispatch_semaphore_t done = dispatch_semaphore_create(0);
  dispatch_async(q, ^{
    dispatch_group_t grp = dispatch_group_create();
    for (uint32_t i = 0; i < workers; ++i) {
      dispatch_group_async(grp, q, ^{
        Part& P = pp[i];
        P.dst = std::malloc(P.cap);
        const size_t n = P.dst ? ZSTD_compress(P.dst, P.cap, P.src, P.n, 3) : size_t(-1);
        P.out = (P.dst == nullptr || ZSTD_isError(n)) ? 0 : n;
      });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    FILE* f = std::fopen(file.c_str(), "wb");
    if (f == nullptr) {
      stp->error = 1;
    } else {
      unsigned char hdr[64] = {0};
      std::memcpy(hdr, "UMAWIN01", 8);
      const uint32_t u32s[2] = {win.words, win.rows};
      std::memcpy(hdr + 8, u32s, 8);
      std::memcpy(hdr + 16, &win.first_cycle, 8);
      std::memcpy(hdr + 24, &trig.cycle, 8);
      const uint32_t tail[4] = {trig.monitor, trig.code, trig.aux, workers};
      std::memcpy(hdr + 32, tail, 16);
      std::memcpy(hdr + 48, &stp->raw_bytes, 8);
      uint64_t total = std::fwrite(hdr, 1, sizeof(hdr), f);
      for (uint32_t i = 0; i < workers; ++i) {
        if (pp[i].n != 0 && pp[i].out == 0) stp->error = 1;
        total += std::fwrite(pp[i].dst, 1, pp[i].out, f);
      }
      if (std::fclose(f) != 0) stp->error = 1;
      stp->file_bytes = total;
    }
    for (uint32_t i = 0; i < workers; ++i) std::free(pp[i].dst);
    dispatch_semaphore_signal(done);
  });
  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
  st.compress_ns = now_ns() - t0;
  if (out != nullptr) *out = st;
}

void uma_get_stats(const uma_pipe_t* p, uma_stats_t* out) {
  const Pipe* P = impl(p);
  *out = P->stats;
  out->gpu_ns = P->gpu_ns.load();
  out->gpu_error = P->gpu_error.load();
}

void uma_gen_rules(uma_rule_t* out, uint32_t num_rules, const uma_field_t* fields,
                   uint32_t num_fields, uint64_t seed) {
  uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
  auto next = [&s]() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return uint32_t((s * 0x2545F4914F6CDD1Dull) >> 32);
  };
  for (uint32_t i = 0; i < num_rules; ++i) {
    uma_rule_t& R = out[i];
    R = uma_rule_t{};
    R.kind = i % 3;
    R.window = 1 + next() % (UMA_OVERLAP - 1);
    const uma_field_t& A = fields[next() % num_fields];
    R.a_word = A.word;
    R.a_mask = 1u << (A.shift + next() % A.width);
    const uma_field_t& B = fields[next() % num_fields];
    R.b_word = B.word;
    // STABLE watches the whole field; the others a single bit of it.
    R.b_mask = (R.kind == UMA_RULE_STABLE)
                   ? ((B.width == 32 ? 0xFFFFFFFFu : ((1u << B.width) - 1)) << B.shift)
                   : (1u << (B.shift + next() % B.width));
  }
}

}  // extern "C"
