// Checks every evaluator in libuma_verify against a brute-force oracle that
// holds the whole run in memory and applies the definitions in
// uma_verify_pipe.h directly, with no chunks, history window or library code.
//
// The cases are chosen around the chunk machinery: runs shorter than the rule
// window, exactly one chunk, one row past a chunk, many rollovers of the
// smallest legal chunk, and a ring that wraps so slots are reused.

#include "uma_verify_pipe.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <tuple>
#include <vector>

#include <zstd.h>

namespace {

struct Rng {
  uint64_t s;
  uint32_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return uint32_t((s * 0x2545F4914F6CDD1Dull) >> 32);
  }
};

struct Run {
  uint32_t words;
  uint64_t cycles;
  std::vector<uint8_t> widths;
  std::vector<uint32_t> data;   // cycles * words
  std::vector<uma_rule_t> rules;
  uint32_t at(uint64_t g, uint32_t j) const { return data[size_t(g) * words + j]; }
};

// Signals with a spread of widths and activity, so rules both pass and fail.
Run make_run(uint32_t words, uint64_t cycles, uint32_t num_rules, uint64_t seed) {
  Run run;
  run.words = words;
  run.cycles = cycles;
  run.widths.resize(words);
  run.data.resize(size_t(cycles) * words);
  Rng rng{seed};
  std::vector<uint32_t> activity(words);
  for (uint32_t j = 0; j < words; ++j) {
    run.widths[j] = (j % 4 == 0) ? 32 : uint8_t(1 + rng.next() % 8);
    activity[j] = 1 + rng.next() % 12;   // changes roughly once every `activity` cycles
  }
  // Fields as the probe generator lays them out: a word is one wide signal, or
  // is shared by several narrow ones.
  std::vector<uma_field_t> fields;
  for (uint32_t j = 0; j < words; ++j) {
    if (run.widths[j] == 32 || j % 3 == 0) {
      fields.push_back(uma_field_t{j, 0, run.widths[j]});
    } else {
      run.widths[j] = 32;
      for (uint8_t shift : {0, 8, 16, 24}) fields.push_back(uma_field_t{j, shift, uint8_t(1 + rng.next() % 8)});
    }
  }
  std::vector<uint32_t> cur(words, 0);
  for (uint64_t g = 0; g < cycles; ++g) {
    for (uint32_t j = 0; j < words; ++j) {
      if (rng.next() % activity[j] == 0) {
        const uint32_t mask = run.widths[j] == 32 ? 0xFFFFFFFFu : ((1u << run.widths[j]) - 1);
        cur[j] = rng.next() & mask;
      }
      run.data[size_t(g) * words + j] = cur[j];
    }
  }
  run.rules.resize(num_rules);
  if (num_rules) uma_gen_rules(run.rules.data(), num_rules, fields.data(), uint32_t(fields.size()), seed ^ 0xABCDEF);
  return run;
}

struct Expected {
  std::vector<uint32_t> toggles;
  std::vector<uma_rule_result_t> results;
};

Expected oracle(const Run& run) {
  Expected e;
  e.toggles.assign(size_t(run.words) * 32, 0);
  for (uint64_t g = 1; g < run.cycles; ++g) {
    for (uint32_t j = 0; j < run.words; ++j) {
      const uint32_t x = run.at(g, j) ^ run.at(g - 1, j);
      for (uint32_t b = 0; b < 32; ++b) e.toggles[size_t(j) * 32 + b] += (x >> b) & 1u;
    }
  }
  // Field rules, from the definitions: one row bit at a time.
  auto bit = [&run](uint64_t g, uint32_t pos) { return (run.at(g, pos / 32) >> (pos % 32)) & 1u; };
  auto fold = [&bit](uint64_t g, uint32_t pos, uint32_t len) {
    uint32_t x = 0;
    for (uint32_t i = 0; i < len; ++i) x ^= bit(g, pos + i) << (i % 32);
    return x;
  };
  for (const uma_rule_t& R : run.rules) {
    uma_rule_result_t res{0, 0, UINT64_MAX};
    const uint64_t start = R.kind > UMA_RULE_NEVER ? std::max<uint64_t>(R.delay, 1) : R.window;
    for (uint64_t g = start; g < run.cycles; ++g) {
      bool attempt, pass = true;
      if (R.kind > UMA_RULE_NEVER) {
        uint32_t ones = 0, changed = 0;
        for (uint32_t i = 0; i < R.f_len; ++i) {
          ones += bit(g, R.f_pos + i);
          changed |= bit(g, R.f_pos + i) ^ bit(g - 1, R.f_pos + i);
        }
        attempt = R.kind == UMA_RULE_COPY ? changed != 0 : (R.a_mask == 0 || (run.at(g, R.a_word) & R.a_mask) != 0);
        if (R.kind == UMA_RULE_ONEHOT) pass = ones == 1;
        else if (R.kind == UMA_RULE_ONEHOT0) pass = ones <= 1;
        else pass = fold(g, R.f_pos, R.f_len) == fold(g - R.delay, R.s_pos, R.f_len);
      } else if (R.kind == UMA_RULE_NEVER) {
        attempt = (run.at(g, R.a_word) & R.a_mask) != 0;
        pass = (run.at(g, R.b_word) & R.b_mask) == 0;
      } else {
        const uint64_t g0 = g - R.window;
        attempt = (run.at(g0, R.a_word) & R.a_mask) != 0;
        if (R.kind == UMA_RULE_RESPONSE) {
          pass = false;
          for (uint64_t k = g0 + 1; k <= g; ++k) pass = pass || (run.at(k, R.b_word) & R.b_mask) != 0;
        } else {
          for (uint64_t k = g0 + 1; k <= g; ++k) {
            pass = pass && (run.at(k, R.b_word) & R.b_mask) == (run.at(g0, R.b_word) & R.b_mask);
          }
        }
      }
      if (!attempt) continue;
      res.hits += 1;
      if (!pass) {
        res.fails += 1;
        if (res.first_fail == UINT64_MAX) res.first_fail = g;
      }
    }
    e.results.push_back(res);
  }
  return e;
}

struct Outcome {
  bool created = false;
  uint64_t toggle_diffs = 0, rule_diffs = 0;
  uma_stats_t stats{};
};

// Feed `run` through one pipe and count disagreements with `want`.
// `corrupt` inverts one captured bit from the middle of the run onward, which
// moves exactly one toggle, to prove a disagreement is noticed. (Inverting it
// for a single cycle would not do: that can trade one toggle for another.)
Outcome drive(const Run& run, const Expected& want, uint32_t mode, uint32_t snaps,
              uint32_t chunks, bool shadow, bool corrupt = false, uint32_t seg_rows = 0,
              uint32_t sva_seg_rows = 0) {
  uma_config_t cfg{};
  cfg.mode = mode;
  cfg.words = run.words;
  cfg.snaps_per_chunk = snaps;
  cfg.num_chunks = chunks;
  cfg.num_rules = uint32_t(run.rules.size());
  cfg.rules = run.rules.data();
  cfg.shadow_check = shadow;
  cfg.seg_rows = seg_rows;
  cfg.sva_seg_rows = sva_seg_rows;

  Outcome out;
  uma_pipe_t* p = uma_create(&cfg);
  if (p == nullptr) return out;
  out.created = true;
  for (uint64_t g = 0; g < run.cycles; ++g) {
    uint32_t* slot = uma_slot(p);
    std::memcpy(slot, &run.data[size_t(g) * run.words], size_t(run.words) * 4);
    if (corrupt && g >= run.cycles / 2) slot[run.words / 2] ^= 1u;
    uma_commit(p);
  }
  uma_finish(p);
  const uint32_t* tog = uma_toggle_counts(p);
  const uma_rule_result_t* res = uma_rule_results(p);
  for (size_t i = 0; i < want.toggles.size(); ++i) out.toggle_diffs += tog[i] != want.toggles[i];
  for (size_t i = 0; i < want.results.size(); ++i) {
    out.rule_diffs += res[i].hits != want.results[i].hits || res[i].fails != want.results[i].fails ||
                      res[i].first_fail != want.results[i].first_fail;
  }
  uma_get_stats(p, &out.stats);
  uma_destroy(p);
  return out;
}

const char* mode_name(uint32_t m) {
  return m == UMA_MODE_CPU_REF ? "cpu_ref" : m == UMA_MODE_GPU_ZEROCOPY ? "gpu_zerocopy" : "gpu_copy";
}

// ---- Monitors -------------------------------------------------------------
//
// A synthetic stream that behaves like the buses the monitors watch, with every
// kind of violation mixed in, and an oracle that works from the whole run at
// once: requests are matched to responses per tag, each request's failure
// cycle is computed from its issue and retire cycles, and the events of a
// cycle are ordered by the step that produces them.
//
// Row layout:
//   word 0: [0] request fired  [1] response fired  [2] barrier released
//           [3] event bit      [6:4] barrier id    [10:8] arrivals needed
//           [15:12] active     [19:16] stalled
//   word 1: request tag   word 2: response tag
//   word 3: arrival masks, 8 barriers x 4 bits
//   word 4: waiting masks, 8 groups x 4 bits   word 5: a second waiting mask, 4 bits
constexpr uint32_t kMonWords = 6;

struct MonRun {
  uint64_t cycles;
  std::vector<uint32_t> data;
  std::vector<uma_monitor_t> monitors;
};

MonRun make_mon_run(uint64_t cycles, uint64_t seed, uint32_t age_limit, uint32_t max_out, uint32_t stall_limit) {
  MonRun run;
  run.cycles = cycles;
  run.data.assign(size_t(cycles) * kMonWords, 0);
  Rng rng{seed};
  struct Req { uint32_t tag; uint64_t due; };
  std::vector<Req> open;
  uint32_t masks = 0, active = 0xF, stalled = 0, hold[4] = {0, 0, 0, 0};
  for (uint64_t g = 0; g < cycles; ++g) {
    uint32_t* row = &run.data[size_t(g) * kMonWords];
    uint32_t w0 = 0;
    // Responses: usually to a request that is due, now and then to nothing.
    if (!open.empty() && rng.next() % 3 == 0) {
      const size_t i = rng.next() % open.size();
      if (open[i].due <= g) {
        w0 |= 2;
        row[2] = open[i].tag;
        open.erase(open.begin() + long(i));
      }
    } else if (rng.next() % 97 == 0) {
      w0 |= 2;
      row[2] = 0x800 + rng.next() % 16;   // a tag nobody is waiting for
    } else {
      row[2] = rng.next() & 0xFFF;        // tag lines are not quiet between responses
    }
    // Requests: 24 tags, so duplicates are common; a few are answered far too
    // late and a few never.
    if (rng.next() % 2 == 0) {
      w0 |= 1;
      row[1] = rng.next() % 24;
      const uint32_t k = rng.next() % 64;
      if (k != 0) open.push_back(Req{row[1], g + (k == 1 ? age_limit + 1 + rng.next() % 40 : 1 + rng.next() % 12)});
    } else {
      row[1] = rng.next() & 0xFFF;
    }
    // Barrier: arrivals accumulate; a release normally needs the count that is
    // there, sometimes one more or one less.
    if (rng.next() % 5 == 0) masks |= 1u << (rng.next() % 32);
    if (rng.next() % 9 == 0) {
      const uint32_t id = rng.next() % 8;
      uint32_t need = uint32_t(__builtin_popcount((masks >> (4 * id)) & 0xF));
      const uint32_t k = rng.next() % 6;
      if (k == 0) need = (need + 1) & 7;
      if (k == 1) need = (need + 7) & 7;
      w0 |= 4 | (id << 4) | (need << 8);
      run.data[size_t(g) * kMonWords + 3] = masks;   // the release cycle still shows the old mask...
      masks &= ~(0xFu << (4 * id));                   // ...and the next one shows it cleared
    }
    row[3] = (w0 & 4) ? row[3] : masks;
    // Warps: stalled bits flip often, except while a warp is held stalled.
    for (uint32_t w = 0; w < 4; ++w) {
      if (hold[w] > 0) { hold[w] -= 1; stalled |= 1u << w; continue; }
      if (rng.next() % 300 == 0) hold[w] = stall_limit / 2 + rng.next() % (2 * stall_limit);
      if (rng.next() % 2) stalled ^= 1u << w;
    }
    if (rng.next() % 400 == 0) active ^= 1u << (rng.next() % 4);
    w0 |= (active << 12) | (stalled << 16);
    row[4] = (rng.next() % 4 == 0) ? (1u << (rng.next() % 32)) : 0;
    row[5] = (rng.next() % 16 == 0) ? (1u << (rng.next() % 4)) : 0;
    if (rng.next() % 50 == 0) w0 |= 8;
    row[0] = w0;
  }
  uma_monitor_t tag{};
  tag.kind = UMA_MON_TAG;
  tag.limit = age_limit;
  tag.max_out = max_out;
  tag.flags = UMA_TAG_CHECK_UNKNOWN;
  tag.f[0] = uma_field_t{0, 0, 1};
  tag.f[1] = uma_field_t{1, 0, 12};
  tag.f[2] = uma_field_t{0, 1, 1};
  tag.f[3] = uma_field_t{2, 0, 12};
  run.monitors.push_back(tag);
  uma_monitor_t lax = tag;        // nothing enabled: must never fail short of overflowing
  lax.limit = 0;
  lax.max_out = 0;
  lax.flags = 0;
  run.monitors.push_back(lax);
  uma_monitor_t quorum{};
  quorum.kind = UMA_MON_QUORUM;
  quorum.limit = 4;
  quorum.f[0] = uma_field_t{0, 2, 1};
  quorum.f[1] = uma_field_t{0, 4, 3};
  quorum.f[2] = uma_field_t{3, 0, 32};
  quorum.f[3] = uma_field_t{0, 8, 3};
  run.monitors.push_back(quorum);
  uma_monitor_t prog{};
  prog.kind = UMA_MON_PROGRESS;
  prog.limit = stall_limit;
  prog.max_out = 4;
  prog.f[0] = uma_field_t{0, 12, 4};
  prog.f[1] = uma_field_t{0, 16, 4};
  prog.f[2] = uma_field_t{4, 0, 32};
  prog.f[3] = uma_field_t{5, 0, 4};
  run.monitors.push_back(prog);
  uma_monitor_t bare = prog;      // no waiting masks
  bare.f[2] = uma_field_t{0, 0, 0};
  bare.f[3] = uma_field_t{0, 0, 0};
  run.monitors.push_back(bare);
  uma_monitor_t ev{};
  ev.kind = UMA_MON_EVENT;
  ev.f[0] = uma_field_t{0, 3, 1};
  run.monitors.push_back(ev);
  return run;
}

uint32_t mon_field(const MonRun& run, uint64_t g, const uma_field_t& f) {
  if (f.width == 0) return 0;
  const uint32_t v = run.data[size_t(g) * kMonWords + f.word] >> f.shift;
  return f.width == 32 ? v : v & ((1u << f.width) - 1);
}

uma_monitor_result_t mon_oracle(const MonRun& run, const uma_monitor_t& M) {
  struct Ev { uint64_t g; int step; uint64_t seq; uint32_t code, aux; };
  std::vector<Ev> fails;
  uma_monitor_result_t r{UINT64_MAX, UINT64_MAX, 0, 0, 0, 0};
  auto hit = [&](uint64_t g) { r.hits += 1; if (r.first_hit == UINT64_MAX) r.first_hit = g; };
  if (M.kind == UMA_MON_TAG) {
    // Pass 1: which requests are accepted and when each is retired. A response
    // retires the oldest accepted, unretired request with its tag.
    struct Rq { uint32_t tag; uint64_t issued, retired; };
    std::vector<Rq> reqs;
    std::vector<std::vector<size_t>> by_tag(4096);
    std::vector<size_t> head(4096, 0);
    uint32_t pending = 0;
    for (uint64_t g = 0; g < run.cycles; ++g) {
      if (mon_field(run, g, M.f[2])) {
        const uint32_t t = mon_field(run, g, M.f[3]);
        hit(g);
        if (head[t] < by_tag[t].size()) {
          reqs[by_tag[t][head[t]++]].retired = g;
          pending -= 1;
        } else if (M.flags & UMA_TAG_CHECK_UNKNOWN) {
          fails.push_back(Ev{g, 1, 0, 1, t});
        }
      }
      if (mon_field(run, g, M.f[0])) {
        const uint32_t t = mon_field(run, g, M.f[1]);
        if (pending < UMA_TAG_CAPACITY) {
          by_tag[t].push_back(reqs.size());
          reqs.push_back(Rq{t, g, UINT64_MAX});
          pending += 1;
          if (M.max_out && pending > M.max_out) fails.push_back(Ev{g, 3, 0, 2, pending});
        } else {
          fails.push_back(Ev{g, 3, 0, 4, t});
        }
      }
    }
    // Pass 2: a request is too old at issued + limit + 1 unless a response of
    // that cycle or an earlier one retired it.
    if (M.limit) {
      for (size_t i = 0; i < reqs.size(); ++i) {
        const uint64_t at = reqs[i].issued + M.limit + 1;
        if (at < run.cycles && reqs[i].retired > at) fails.push_back(Ev{at, 2, i, 3, reqs[i].tag});
      }
    }
  } else if (M.kind == UMA_MON_QUORUM) {
    for (uint64_t g = 0; g < run.cycles; ++g) {
      if (!mon_field(run, g, M.f[0])) continue;
      const uint32_t id = mon_field(run, g, M.f[1]), need = mon_field(run, g, M.f[3]);
      const uint32_t before = g ? mon_field(run, g - 1, M.f[2]) : 0;
      const uint32_t found = uint32_t(__builtin_popcount((before >> (id * M.limit)) & ((1u << M.limit) - 1)));
      hit(g);
      if (found != need) fails.push_back(Ev{g, 0, 0, 1, id | (found << 8) | (need << 16)});
    }
  } else if (M.kind == UMA_MON_PROGRESS) {
    for (uint32_t w = 0; w < 8; ++w) {
      // Fails at g when cycles g-limit .. g are all stuck and g-limit-1 is not.
      uint64_t run_len = 0;
      for (uint64_t g = 0; g < run.cycles; ++g) {
        uint32_t waiting = 0;
        for (int k = 2; k < 4; ++k) {
          const uint32_t v = mon_field(run, g, M.f[k]);
          for (uint32_t lo = 0; lo < 32; lo += M.max_out) waiting |= (v >> lo) & ((1u << M.max_out) - 1);
        }
        const bool stuck = ((mon_field(run, g, M.f[0]) >> w) & 1) && ((mon_field(run, g, M.f[1]) >> w) & 1) &&
                           !((waiting >> w) & 1);
        run_len = stuck ? run_len + 1 : 0;
        if (run_len == uint64_t(M.limit) + 1) fails.push_back(Ev{g, 0, w, 1, w});
      }
    }
  } else {
    for (uint64_t g = 0; g < run.cycles; ++g) if (mon_field(run, g, M.f[0])) hit(g);
  }
  std::sort(fails.begin(), fails.end(), [](const Ev& a, const Ev& b) {
    return std::tie(a.g, a.step, a.seq) < std::tie(b.g, b.step, b.seq);
  });
  r.fails = uint32_t(fails.size());
  if (!fails.empty()) { r.first_fail = fails[0].g; r.fail_code = fails[0].code; r.fail_aux = fails[0].aux; }
  return r;
}

bool same(const uma_monitor_result_t& a, const uma_monitor_result_t& b) {
  return a.first_fail == b.first_fail && a.first_hit == b.first_hit && a.hits == b.hits && a.fails == b.fails &&
         a.fail_code == b.fail_code && a.fail_aux == b.fail_aux;
}

void monitor_tests(int& cases, int& failures) {
  struct Shape { uint64_t cycles; uint32_t snaps, chunks, age, max_out, stall; };
  const Shape shapes[] = {
    {     1,    16, 3,   30,  9,  20},
    {    17,    16, 3,    3,  2,   2},   // limits shorter than a chunk of 16
    {  3000,    16, 3,   30,  9,  20},   // timeouts span chunks, ring wraps
    {  3000,    64, 2,   30,  9,  20},
    {  8192,  1024, 4,  300, 12, 200},   // ends on a chunk boundary
    { 50000, 16384, 3, 2048, 16, 4096},  // design-point chunk; limits as used on Vortex
    { 20000,   128, 5,   30,  5,  20},   // max_out low enough to fail often
  };
  for (const Shape& s : shapes) {
    const MonRun run = make_mon_run(s.cycles, 0xFACE + s.cycles + s.snaps, s.age, s.max_out, s.stall);
    std::vector<uma_monitor_result_t> want;
    for (const uma_monitor_t& M : run.monitors) want.push_back(mon_oracle(run, M));
    uint64_t first = UINT64_MAX;
    uint32_t who = 0;
    for (size_t i = 0; i < want.size(); ++i) if (want[i].first_fail < first) { first = want[i].first_fail; who = uint32_t(i); }
    std::printf("monitors: cycles=%llu snaps=%u chunks=%u  (oracle fails: tag=%u quorum=%u progress=%u/%u, first at %lld)\n",
                (unsigned long long)s.cycles, s.snaps, s.chunks, want[0].fails, want[2].fails, want[3].fails,
                want[4].fails, first == UINT64_MAX ? -1LL : (long long)first);
    for (uint32_t mode : {UMA_MODE_CPU_REF, UMA_MODE_GPU_ZEROCOPY, UMA_MODE_GPU_COPY}) {
      uma_config_t cfg{};
      cfg.mode = mode;
      cfg.words = kMonWords;
      cfg.snaps_per_chunk = s.snaps;
      cfg.num_chunks = s.chunks;
      cfg.num_monitors = uint32_t(run.monitors.size());
      cfg.monitors = run.monitors.data();
      cfg.shadow_check = mode != UMA_MODE_CPU_REF;
      uma_pipe_t* p = uma_create(&cfg);
      bool ok = p != nullptr;
      uint64_t diffs = 0;
      bool trig_ok = false, window_ok = true;
      if (ok) {
        // Mid-run, ask for more history than the ring can hold and check that
        // what comes back is the right rows, clipped to what is still held.
        const uint64_t probe_at = s.cycles * 3 / 4;
        for (uint64_t g = 0; g < s.cycles; ++g) {
          std::memcpy(uma_slot(p), &run.data[size_t(g) * kMonWords], kMonWords * 4);
          uma_commit(p);
          if (g + 1 == probe_at && mode == UMA_MODE_GPU_ZEROCOPY) {
            uma_window_t w{};
            const uint64_t lo = probe_at > 3 * uint64_t(s.snaps) ? probe_at - 3 * uint64_t(s.snaps) : 0;
            const int got = uma_capture_window(p, lo, probe_at + 100, &w);
            const uint64_t cur_chunk = probe_at / s.snaps;
            const uint64_t held = (cur_chunk > s.chunks - 1 ? cur_chunk - (s.chunks - 1) : 0) * uint64_t(s.snaps);
            const uint64_t want_first = lo > held ? lo : held;
            window_ok = got == 1 && w.first_cycle == want_first && w.first_cycle + w.rows == probe_at &&
                        std::memcmp(w.data, &run.data[size_t(w.first_cycle) * kMonWords], size_t(w.rows) * kMonWords * 4) == 0;
            if (window_ok) {
              // Round trip through the recorder's file format.
              uma_trigger_t t{};
              t.cycle = probe_at - 1;
              t.monitor = 3;
              uma_dump_stats_t ds{};
              const char* path = "build/test_window.umawin";
              uma_dump_window(&w, &t, path, 3, &ds);
              std::vector<unsigned char> file;
              if (FILE* f = std::fopen(path, "rb")) {
                unsigned char buf[65536];
                size_t n;
                while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) file.insert(file.end(), buf, buf + n);
                std::fclose(f);
              }
              std::vector<unsigned char> raw;
              size_t off = 64;
              while (off < file.size()) {
                const size_t fsz = ZSTD_findFrameCompressedSize(file.data() + off, file.size() - off);
                const unsigned long long dsz = ZSTD_getFrameContentSize(file.data() + off, fsz);
                if (ZSTD_isError(fsz) || dsz > (1ull << 32)) break;
                const size_t at = raw.size();
                raw.resize(at + size_t(dsz));
                if (ZSTD_isError(ZSTD_decompress(raw.data() + at, size_t(dsz), file.data() + off, fsz))) break;
                off += fsz;
              }
              uint64_t hdr_first = 0, hdr_trig = 0;
              if (file.size() >= 64) { std::memcpy(&hdr_first, &file[16], 8); std::memcpy(&hdr_trig, &file[24], 8); }
              window_ok = ds.error == 0 && ds.file_bytes == file.size() && off == file.size() &&
                          file.size() >= 64 && std::memcmp(file.data(), "UMAWIN01", 8) == 0 &&
                          hdr_first == w.first_cycle && hdr_trig == t.cycle &&
                          raw.size() == size_t(w.rows) * kMonWords * 4 &&
                          std::memcmp(raw.data(), w.data, raw.size()) == 0;
              std::remove(path);
            }
            uma_free_window(&w);
          }
        }
        uma_finish(p);
        const uma_monitor_result_t* got = uma_monitor_results(p);
        for (size_t i = 0; i < want.size(); ++i) diffs += !same(got[i], want[i]);
        uma_trigger_t t{};
        const int have = uma_poll_trigger(p, &t);
        trig_ok = first == UINT64_MAX ? have == 0
                                      : (have == 1 && t.cycle == first && t.monitor == who &&
                                         t.code == want[who].fail_code && t.aux == want[who].fail_aux &&
                                         t.known_cycles > first);
        uma_stats_t st{};
        uma_get_stats(p, &st);
        ok = diffs == 0 && trig_ok && window_ok && st.gpu_error == 0 && st.shadow_monitor_mismatches == 0 &&
             want[1].fails == got[1].fails;
        uma_destroy(p);
      }
      ++cases;
      failures += !ok;
      std::printf("  %-12s %s  monitor_diffs=%llu trigger=%s window=%s\n", mode_name(mode), ok ? "ok  " : "FAIL",
                  (unsigned long long)diffs, trig_ok ? "ok" : "WRONG", window_ok ? "ok" : "WRONG");
    }
  }
}

// Heat matrix: random terms of all three kinds over random data, checked
// against a per-bit oracle that shares nothing with the library, and across
// modes, chunk sizes and epoch lengths (shorter than, equal to and a fraction
// of a chunk; runs that end mid-epoch and on an epoch boundary).
void heat_tests(int& cases, int& failures) {
  struct Shape { uint32_t words; uint64_t cycles; uint32_t snaps, chunks, epoch, terms, cols; };
  const Shape shapes[] = {
    {  37,      1,    16, 3,   16,   60,  5},   // one cycle: no toggles, levels only
    {  37,     16,    16, 3,   16,   60,  5},
    {  37,   1000,    64, 2,   16,  200,  7},   // epochs shorter than a segment of 64
    {  37,   1000,    64, 3,   64,  200,  7},
    { 257,   4096,  1024, 3,  256,  900, 22},   // ends on a chunk and epoch boundary
    { 257,   5000,  1024, 3, 1024,  900, 22},   // one epoch per chunk, partial last epoch
    {1024,  40000, 16384, 3, 1024, 5000, 38},   // design-point chunk
    { 257,   3001,   960, 4,   48,  900, 22},   // epoch that is not a power of two
  };
  for (const Shape& s : shapes) {
    const Run run = make_run(s.words, s.cycles, 0, 0xBEEF + s.cycles + s.epoch);
    Rng rng{0xC0FFEE + s.cycles * 31 + s.epoch};
    std::vector<uma_heat_term_t> terms(s.terms);
    for (uma_heat_term_t& T : terms) {
      T = uma_heat_term_t{};
      T.kind = uint32_t(rng.next() % 3);
      T.col = uint32_t(rng.next() % s.cols);
      T.a_word = uint32_t(rng.next() % s.words);
      T.a_mask = uint32_t(rng.next()) | (rng.next() % 4 == 0 ? 0xFFFFFFFFu : 0u);
      if (T.kind == UMA_HEAT_AND) {
        T.b_word = uint32_t(rng.next() % s.words);
        T.a_shift = uint32_t(rng.next() % 32);
        T.b_shift = uint32_t(rng.next() % 32);
        T.a_mask = (1u << (1 + rng.next() % 8)) - 1;
      }
    }
    const uint64_t epochs = (s.cycles + s.epoch - 1) / s.epoch;
    std::vector<uint32_t> want(size_t(epochs) * s.cols, 0);
    uint64_t total = 0;
    for (uint64_t g = 0; g < s.cycles; ++g) {
      for (const uma_heat_term_t& T : terms) {
        uint32_t n = 0;
        for (uint32_t b = 0; b < 32; ++b) {
          if (!((T.a_mask >> b) & 1u)) continue;
          if (T.kind == UMA_HEAT_TOGGLE) n += g > 0 && (((run.at(g, T.a_word) >> b) ^ (run.at(g - 1, T.a_word) >> b)) & 1u);
          else if (T.kind == UMA_HEAT_LEVEL) n += (run.at(g, T.a_word) >> b) & 1u;
          else n += b + T.a_shift < 32 && b + T.b_shift < 32 &&
                    ((run.at(g, T.a_word) >> (b + T.a_shift)) & (run.at(g, T.b_word) >> (b + T.b_shift)) & 1u);
        }
        want[size_t(g / s.epoch) * s.cols + T.col] += n;
        total += n;
      }
    }
    std::printf("heat: words=%u cycles=%llu snaps=%u chunks=%u epoch=%u terms=%u cols=%u  (oracle: %llu epochs, sum %llu)\n",
                s.words, (unsigned long long)s.cycles, s.snaps, s.chunks, s.epoch, s.terms, s.cols,
                (unsigned long long)epochs, (unsigned long long)total);
    for (uint32_t mode : {UMA_MODE_CPU_REF, UMA_MODE_GPU_ZEROCOPY, UMA_MODE_GPU_COPY}) {
      uma_config_t cfg{};
      cfg.mode = mode;
      cfg.words = s.words;
      cfg.snaps_per_chunk = s.snaps;
      cfg.num_chunks = s.chunks;
      cfg.shadow_check = mode != UMA_MODE_CPU_REF;
      cfg.num_heat = s.terms;
      cfg.heat = terms.data();
      cfg.heat_cols = s.cols;
      cfg.epoch_rows = s.epoch;
      uma_pipe_t* p = uma_create(&cfg);
      bool ok = p != nullptr;
      uint64_t diffs = 0, got_epochs = 0;
      if (ok) {
        for (uint64_t g = 0; g < s.cycles; ++g) {
          std::memcpy(uma_slot(p), &run.data[size_t(g) * s.words], size_t(s.words) * 4);
          uma_commit(p);
        }
        uma_finish(p);
        const uint32_t* got = uma_heat_counts(p, &got_epochs);
        for (size_t i = 0; got && got_epochs == epochs && i < want.size(); ++i) diffs += got[i] != want[i];
        uma_stats_t st{};
        uma_get_stats(p, &st);
        ok = got != nullptr && got_epochs == epochs && diffs == 0 && st.gpu_error == 0 && st.shadow_heat_mismatches == 0;
        uma_destroy(p);
      }
      ++cases;
      failures += !ok;
      std::printf("  %-12s %s  epochs=%llu heat_diffs=%llu\n", mode_name(mode), ok ? "ok  " : "FAIL",
                  (unsigned long long)got_epochs, (unsigned long long)diffs);
    }
  }
  // Configurations the library must refuse.
  {
    uma_heat_term_t T{};
    T.kind = UMA_HEAT_LEVEL;
    T.a_mask = 1;
    const uint32_t bad[][3] = {{1024, 100, 1}, {1024, 8, 1}, {1024, 96, 1}, {1024, 256, 0}};   // snaps, epoch, cols
    bool ok = true;
    for (const auto& b : bad) {
      uma_config_t cfg{};
      cfg.mode = UMA_MODE_CPU_REF;
      cfg.words = 4;
      cfg.snaps_per_chunk = b[0];
      cfg.num_chunks = 3;
      cfg.num_heat = 1;
      cfg.heat = &T;
      cfg.epoch_rows = b[1];
      cfg.heat_cols = b[2];
      uma_pipe_t* p = uma_create(&cfg);
      if (p != nullptr) { ok = false; uma_destroy(p); }
    }
    ++cases;
    failures += !ok;
    std::printf("heat: invalid epoch / column settings refused %s\n", ok ? "ok  " : "FAIL");
  }
}

}  // namespace

// Field rules (one-hot, equality, copy) over data built to make them both hold
// and break: the row is a chain of pipeline stages of `stage` words, stage k
// loading stage k-1 when a random enable is set, with occasional corrupted
// loads; the first words of a stage are a one-hot field that is occasionally
// zero or two-hot. Rules are drawn over aligned whole stages, over unaligned
// slices that cross word boundaries, and at random positions.
void field_rule_tests(int& cases, int& failures) {
  struct Shape { uint32_t stage; uint32_t stages; uint64_t cycles; uint32_t rules; uint32_t snaps; };
  const Shape shapes[] = {
    {  3,  5,    1,  400,   16},
    {  3,  5,   40,  400,   16},
    {  7, 12, 3000, 1500,   64},
    { 23,  9, 5000, 1500, 1024},   // 736-bit stages
    {129,  3,  700,  300,  256},   // fields at the size limit
  };
  for (const Shape& s : shapes) {
    Run run;
    run.words = s.stage * s.stages;
    run.cycles = s.cycles;
    run.data.resize(size_t(s.cycles) * run.words);
    Rng rng{0xF1E1D + s.cycles * 31 + s.stage};
    std::vector<uint32_t> cur(run.words, 0), nxt;
    for (uint64_t g = 0; g < s.cycles; ++g) {
      nxt = cur;
      for (uint32_t k = 0; k < s.stages; ++k) {
        if (rng.next() % 3 == 0) continue;                    // stage holds
        for (uint32_t j = 0; j < s.stage; ++j) {
          uint32_t v = k == 0 ? rng.next() : cur[(k - 1) * s.stage + j];
          if (k == 0 && j == 0) {
            const uint32_t r = rng.next() % 40;
            v = r == 0 ? 0 : (1u << (rng.next() % 32)) | (r == 1 ? 1u << (rng.next() % 32) : 0);
          }
          if (k > 0 && rng.next() % 200 == 0) v ^= 1u << (rng.next() % 32);   // a corrupted load
          nxt[k * s.stage + j] = v;
        }
      }
      cur = nxt;
      std::memcpy(&run.data[size_t(g) * run.words], cur.data(), size_t(run.words) * 4);
    }
    const uint32_t row_bits = run.words * 32, stage_bits = s.stage * 32;
    for (uint32_t i = 0; i < s.rules; ++i) {
      uma_rule_t R{};
      R.kind = UMA_RULE_ONEHOT + i % 4;
      const uint32_t k = 1 + rng.next() % (s.stages - 1);
      switch (rng.next() % 4) {
        case 0:   // a whole stage against the one before it
          R.f_len = std::min<uint32_t>(stage_bits, UMA_FIELD_MAX_BITS);
          R.f_pos = k * stage_bits;
          R.s_pos = (k - 1) * stage_bits;
          R.delay = 1;
          break;
        case 1: { // an unaligned slice of a stage against the same slice some stages back
          R.f_len = 1 + rng.next() % std::min<uint32_t>(stage_bits, 100);
          const uint32_t o = rng.next() % (stage_bits - R.f_len + 1), back = 1 + rng.next() % k;
          R.f_pos = k * stage_bits + o;
          R.s_pos = (k - back) * stage_bits + o;
          R.delay = rng.next() % 2 ? back : rng.next() % UMA_OVERLAP;
          break;
        }
        case 2:   // the one-hot word, or part of it
          R.f_len = 1 + rng.next() % 32;
          R.f_pos = (rng.next() % s.stages) * stage_bits + (32 - R.f_len);
          R.s_pos = rng.next() % (row_bits - R.f_len + 1);
          R.delay = rng.next() % UMA_OVERLAP;
          break;
        default:  // anywhere, including the last bits of the row
          R.f_len = 1 + rng.next() % std::min<uint32_t>(row_bits, 300);
          R.f_pos = rng.next() % 5 == 0 ? row_bits - R.f_len : rng.next() % (row_bits - R.f_len + 1);
          R.s_pos = rng.next() % 5 == 0 ? row_bits - R.f_len : rng.next() % (row_bits - R.f_len + 1);
          R.delay = rng.next() % UMA_OVERLAP;
      }
      if (rng.next() % 2) {
        R.a_word = rng.next() % run.words;
        R.a_mask = 1u << (rng.next() % 32);
      }
      run.rules.push_back(R);
    }
    const Expected want = oracle(run);
    uint64_t by_kind[4][3] = {};
    for (size_t i = 0; i < run.rules.size(); ++i) {
      uint64_t* c = by_kind[run.rules[i].kind - UMA_RULE_ONEHOT];
      c[0] += want.results[i].hits > 0;
      c[1] += want.results[i].hits > 0 && want.results[i].fails == 0;
      c[2] += want.results[i].fails > 0;
    }
    std::printf("field rules: words=%u cycles=%llu rules=%u snaps=%u  (oracle, exercised/always pass/fail: onehot %llu/%llu/%llu, "
                "onehot0 %llu/%llu/%llu, equal %llu/%llu/%llu, copy %llu/%llu/%llu)\n",
                run.words, (unsigned long long)s.cycles, s.rules, s.snaps,
                (unsigned long long)by_kind[0][0], (unsigned long long)by_kind[0][1], (unsigned long long)by_kind[0][2],
                (unsigned long long)by_kind[1][0], (unsigned long long)by_kind[1][1], (unsigned long long)by_kind[1][2],
                (unsigned long long)by_kind[2][0], (unsigned long long)by_kind[2][1], (unsigned long long)by_kind[2][2],
                (unsigned long long)by_kind[3][0], (unsigned long long)by_kind[3][1], (unsigned long long)by_kind[3][2]);
    for (uint32_t mode : {UMA_MODE_CPU_REF, UMA_MODE_GPU_ZEROCOPY, UMA_MODE_GPU_COPY}) {
      const Outcome o = drive(run, want, mode, s.snaps, 3, mode != UMA_MODE_CPU_REF);
      const bool ok = o.created && o.toggle_diffs == 0 && o.rule_diffs == 0 && o.stats.gpu_error == 0 &&
                      o.stats.shadow_rule_mismatches == 0 && o.stats.cycles == s.cycles;
      ++cases;
      failures += !ok;
      std::printf("  %-12s %s  rule_diffs=%llu shadow_rule_mismatches=%llu\n", mode_name(mode), ok ? "ok  " : "FAIL",
                  (unsigned long long)o.rule_diffs, (unsigned long long)o.stats.shadow_rule_mismatches);
    }
  }
  // Rules the library must refuse: a field past the end of the row, too long, or too old a source.
  {
    uma_rule_t bad[4] = {};
    bad[0].kind = UMA_RULE_ONEHOT;  bad[0].f_pos = 60; bad[0].f_len = 5;
    bad[1].kind = UMA_RULE_EQUAL;   bad[1].f_len = 8;  bad[1].s_pos = 57;
    bad[2].kind = UMA_RULE_COPY;    bad[2].f_len = 8;  bad[2].delay = UMA_OVERLAP;
    bad[3].kind = UMA_RULE_ONEHOT0; bad[3].f_len = 0;
    for (const uma_rule_t& R : bad) {
      uma_config_t cfg{};
      cfg.mode = UMA_MODE_CPU_REF;
      cfg.words = 2;
      cfg.snaps_per_chunk = 16;
      cfg.num_chunks = 3;
      cfg.num_rules = 1;
      cfg.rules = &R;
      uma_pipe_t* p = uma_create(&cfg);
      ++cases;
      failures += p != nullptr;
      std::printf("field rules: invalid rule (kind %u) %s\n", R.kind, p == nullptr ? "refused ok" : "ACCEPTED: FAIL");
      if (p) uma_destroy(p);
    }
  }
}

int main() {
  int failures = 0, cases = 0;
  struct Shape { uint32_t words; uint64_t cycles; uint32_t rules; uint32_t snaps; uint32_t chunks; };
  const Shape shapes[] = {
    {  37,     1,  300,    16, 3},   // a single cycle: nothing to toggle, no rule old enough
    {  37,     9,  300,    16, 3},   // shorter than most rule windows
    {  37,    16,  300,    16, 3},   // exactly one chunk
    {  37,    17,  300,    16, 3},   // one row into the second chunk
    { 257,  1000,  999,    16, 3},   // 62 rollovers of the smallest chunk, ring wraps 20 times
    { 257,  1000,  999,    64, 2},   // two-chunk ring
    { 257,  4096,  999,  1024, 3},   // ends exactly on a chunk boundary
    {1024, 40000, 4096, 16384, 3},   // design-point chunk, partial last chunk
    {  64,  5000,    0,   128, 3},   // no rules at all
  };
  for (const Shape& s : shapes) {
    const Run run = make_run(s.words, s.cycles, s.rules, 0x1234 + s.cycles);
    const Expected want = oracle(run);
    uint64_t hit_rules = 0, fail_rules = 0, live_bits = 0;
    for (const auto& r : want.results) { hit_rules += r.hits > 0; fail_rules += r.fails > 0; }
    for (uint32_t t : want.toggles) live_bits += t > 0;
    std::printf("words=%u cycles=%llu rules=%u snaps=%u chunks=%u  (oracle: %llu bits toggle, %llu rules hit, %llu fail)\n",
                s.words, (unsigned long long)s.cycles, s.rules, s.snaps, s.chunks,
                (unsigned long long)live_bits, (unsigned long long)hit_rules, (unsigned long long)fail_rules);
    for (uint32_t mode : {UMA_MODE_CPU_REF, UMA_MODE_GPU_ZEROCOPY, UMA_MODE_GPU_COPY}) {
      const bool shadow = mode != UMA_MODE_CPU_REF;
      const Outcome o = drive(run, want, mode, s.snaps, s.chunks, shadow);
      const bool ok = o.created && o.toggle_diffs == 0 && o.rule_diffs == 0 && o.stats.gpu_error == 0 &&
                      o.stats.shadow_toggle_mismatches == 0 && o.stats.shadow_rule_mismatches == 0 &&
                      o.stats.cycles == s.cycles;
      ++cases;
      failures += !ok;
      std::printf("  %-12s %s  toggle_diffs=%llu rule_diffs=%llu chunks=%llu\n", mode_name(mode),
                  ok ? "ok  " : "FAIL", (unsigned long long)o.toggle_diffs,
                  (unsigned long long)o.rule_diffs, (unsigned long long)o.stats.chunks);
    }
  }

  // The comparison itself has to be able to fail: one bit inverted from mid-run
  // must show up against the oracle, and in the library's own shadow check
  // nothing should, because both of its evaluators saw the same inverted bit.
  {
    const Run run = make_run(257, 1000, 999, 0x77);
    const Expected want = oracle(run);
    for (uint32_t mode : {UMA_MODE_CPU_REF, UMA_MODE_GPU_ZEROCOPY, UMA_MODE_GPU_COPY}) {
      const Outcome o = drive(run, want, mode, 64, 3, mode != UMA_MODE_CPU_REF, true);
      const bool ok = o.created && o.toggle_diffs > 0 && o.stats.shadow_toggle_mismatches == 0;
      ++cases;
      failures += !ok;
      std::printf("corrupted input, %-12s %s  toggle_diffs=%llu (must be > 0)\n", mode_name(mode),
                  ok ? "ok  " : "FAIL", (unsigned long long)o.toggle_diffs);
    }
  }

  // How the GPU work is cut into threads is a tuning choice and must not show
  // in the results: segments smaller than, unaligned with, and larger than a
  // chunk.
  {
    const Run run = make_run(257, 3000, 999, 0x99);
    const Expected want = oracle(run);
    const uint32_t tunings[][2] = {{16, 32}, {50, 96}, {1000, 1000}, {100000, 100000}};
    for (const auto& t : tunings) {
      for (uint32_t mode : {UMA_MODE_GPU_ZEROCOPY, UMA_MODE_GPU_COPY}) {
        const Outcome o = drive(run, want, mode, 1024, 3, false, false, t[0], t[1]);
        const bool ok = o.created && o.toggle_diffs == 0 && o.rule_diffs == 0 && o.stats.gpu_error == 0;
        ++cases;
        failures += !ok;
        std::printf("seg_rows=%-6u sva_seg_rows=%-6u %-12s %s  toggle_diffs=%llu rule_diffs=%llu\n", t[0], t[1],
                    mode_name(mode), ok ? "ok  " : "FAIL", (unsigned long long)o.toggle_diffs,
                    (unsigned long long)o.rule_diffs);
      }
    }
  }

  field_rule_tests(cases, failures);
  monitor_tests(cases, failures);
  heat_tests(cases, failures);

  std::printf("%d/%d cases passed\n", cases - failures, cases);
  return failures == 0 ? 0 : 1;
}
