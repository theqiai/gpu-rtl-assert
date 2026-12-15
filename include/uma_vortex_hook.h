// Glue between Vortex's rtlsim tick loop and UMA-VerifyPipe. Included by
// vortex/sim/rtlsim/processor.cpp when it is built with -DUMA_VERIFY, after
// the generated uma_probes.h.
//
// One binary serves every UMA arm; the arm is chosen at run time:
//   UMA_MODE    off (default) | cpu | gpu | copy     -> none, CPU reference, T1, C3
//   UMA_RULES   number of synthetic temporal rules (default 0)
//   UMA_SHADOW  1 = also run the CPU reference and compare (bit-exactness gate)
//   UMA_SNAPS   rows per chunk (default 16384)
//   UMA_CHUNKS  chunks in the ring (default 3)
//   UMA_SEED    rule generator seed (default 20261212)
//   UMA_OUT     if set, per-bit toggle counts and rule results are written to
//               <UMA_OUT>.toggles.csv and <UMA_OUT>.rules.csv
// At the end of simulation it prints a single "UMA:" line of key=value pairs.
//
// Phase 3 (bug study), on a model built with -DUMA_TAPS:
//   UMA_MONITORS     1 = build the four design rules over the model's uma_tap_*
//                    signals and check them every cycle (GPU in gpu/copy mode,
//                    CPU in cpu mode)
//   UMA_AGE_LIMIT    cycles a last-level-cache read may stay unanswered (2048)
//   UMA_MAX_CREDITS  reads one last-level-cache port may have outstanding (0 = no limit)
//   UMA_STALL_LIMIT  cycles an active warp may stay stalled outside a barrier (4096)
//   UMA_PRE/UMA_POST cycles kept before / after the trigger (32768 / 8192)
//   UMA_WINDOW       gpu mode: write that window to this file, zstd-compressed
//                    by UMA_WORKERS (4) background-QoS threads
//   UMA_STOP         1 (default) = end the simulation UMA_POST cycles after the trigger
//   UMA_MAX_CYCLES   end the simulation after this many cycles regardless (0 = never)
// With monitors on it also prints one "UMA_TRIGGER:" line, and one
// "UMA_MONITOR:" line per monitor that failed (first 16).
//
// Phase 4 (activity and stall heatmap):
//   UMA_HEAT   1 = also produce, per epoch, the toggle count of every SoC unit
//              (uma_field_unit[]) and, on a row generated with
//              UMA_PROBE_STATS=1, the warp and cache-bank stall counts
//   UMA_EPOCH  cycles per epoch (default 1024; must divide UMA_SNAPS)
// It prints one "UMA_HEAT:" line, and with UMA_OUT writes <UMA_OUT>.heat.csv
// (one row per epoch) and <UMA_OUT>.heat_units.csv (what each unit covers).
//
// Rule-mining study:
//   UMA_RULE_FILE   rules to check instead of UMA_RULES synthetic ones, one per
//                   line: kind window a_word a_mask b_word b_mask
//                   and for a field rule (kinds 3..6) four more numbers:
//                   f_pos f_len s_pos delay
//   UMA_TRACE_OUT   write the words listed in UMA_TRACE_COLS (a file of word
//                   indices, one per line) of every row in UMA_TRACE_CYCLES
//                   (first:count) to this file, raw, row after row
//   UMA_FAILED_OUT  write the rules that failed (index, fails, first_fail) here
//   UMA_FAULT       cycle:site:bit - after that cycle's row is captured, set
//                   that bit of the fault mask uma_fault_sites[site] for one
//                   cycle, which inverts the bit of that pipeline register at
//                   the next clock edge (model built with -DUMA_SEU)
//   UMA_MAX_CYCLES  also honoured without monitors
// With a rule file it prints one "UMA_RULECHECK:" line; with a fault, one
// "UMA_FAULT:" line.

#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <time.h>

#include "uma_verify_pipe.h"

class UmaHook {
public:
  // Called once per clock cycle, after the rising-edge evaluation. Only the
  // test for "capture is off" is inlined into the simulator's tick loop; the
  // copy itself is kept out of line so that loop stays as small as it is in a
  // build without the hook.
  template <typename Root>
  inline void capture(const Root* root) {
    if (__builtin_expect(pipe_ == nullptr, 0)) {
      if (tried_) return;
      init();
      if (pipe_ == nullptr) return;
    }
    capture_row(root);
  }

  template <typename Root>
  __attribute__((noinline)) void capture_row(const Root* root) {
    uint32_t* row = uma_slot(pipe_);
    // Time one pack in 256 so the timer itself stays out of the measurement.
    if ((cycles_ & 255) == 0) {
      const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      uma_probe_pack(root, row);
      pack_ns_ += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
      ++pack_samples_;
    } else {
      uma_probe_pack(root, row);
    }
    if (__builtin_expect(monitoring_, 0)) note_releases(row);
    if (__builtin_expect(cycles_ - trace_first_ < trace_count_, 0)) {
      for (size_t i = 0; i < trace_cols_.size(); ++i) trace_buf_[i] = row[trace_cols_[i]];
      std::fwrite(trace_buf_.data(), 4, trace_buf_.size(), trace_);
    }
    last_row_ = row;
    if (__builtin_expect(cycles_ - fault_cycle_ <= 1, 0)) inject(const_cast<Root*>(root), cycles_ == fault_cycle_);
    ++cycles_;
    uma_commit(pipe_);
    if (__builtin_expect(cycles_ == max_cycles_, 0)) stop_ = true;
    if (__builtin_expect(monitoring_, 0) && (cycles_ & 255) == 0) watch();
  }

  // True once the run should end: the trigger's window is complete (and, in
  // gpu mode, on disk), or UMA_MAX_CYCLES has passed.
  bool stop_requested() const { return stop_; }

  void finish() {
    if (pipe_ == nullptr) return;
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uma_finish(pipe_);
    const uint64_t drain_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
    uma_stats_t st;
    uma_get_stats(pipe_, &st);

    const uint32_t* tog = uma_toggle_counts(pipe_);
    const uma_rule_result_t* res = uma_rule_results(pipe_);
    uint64_t toggles = 0, live_bits = 0, hits = 0, fails = 0, rules_hit = 0, rules_failed = 0;
    for (size_t i = 0; i < size_t(UMA_PROBE_WORDS) * 32; ++i) {
      toggles += tog[i];
      live_bits += tog[i] != 0;
    }
    for (size_t i = 0; i < rules_.size(); ++i) {
      hits += res[i].hits;
      fails += res[i].fails;
      rules_hit += res[i].hits != 0;
      rules_failed += res[i].fails != 0;
    }
    if (monitoring_) report_monitors(st);
    if (rule_file_) {
      uint64_t first = UINT64_MAX, first_rule = 0, hit = 0;
      for (size_t i = 0; i < rules_.size(); ++i) {
        hit += res[i].hits != 0;
        if (res[i].first_fail < first) { first = res[i].first_fail; first_rule = i; }
      }
      std::printf("UMA_RULECHECK: rules=%zu rules_hit=%llu rules_failed=%llu first_fail=%lld first_rule=%llu\n",
                  rules_.size(), (unsigned long long)hit, (unsigned long long)rules_failed,
                  first == UINT64_MAX ? -1LL : (long long)first, (unsigned long long)first_rule);
      if (const char* fo = std::getenv("UMA_FAILED_OUT")) {
        if (FILE* f = std::fopen(fo, "w")) {
          std::fprintf(f, "rule,hits,fails,first_fail\n");
          for (size_t i = 0; i < rules_.size(); ++i) {
            if (res[i].fails) std::fprintf(f, "%zu,%u,%u,%llu\n", i, res[i].hits, res[i].fails, (unsigned long long)res[i].first_fail);
          }
          std::fclose(f);
        }
      }
    }
    if (fault_cycle_ != UINT64_MAX - 1) {
      std::printf("UMA_FAULT: cycle=%llu site=%u bit=%u applied=%d\n", (unsigned long long)fault_cycle_, fault_site_,
                  fault_bit_, int(fault_applied_));
    }
    if (!heat_.empty()) report_heat(st, tog);
    const double pack_ms = pack_samples_ ? double(pack_ns_) / pack_samples_ * cycles_ / 1e6 : 0;
    std::printf("UMA: mode=%s words=%d fields=%d rules=%zu snaps=%u ring_chunks=%u shadow=%d cycles=%llu chunks=%llu "
                "ring_pack_ms=%.3f gpu_wait_stall_ms=%.3f submit_ms=%.3f copy_ms=%.3f gpu_kernel_ms=%.3f "
                "cpu_ref_ms=%.3f drain_ms=%.3f toggles=%llu toggling_bits=%llu rule_hits=%llu rule_fails=%llu "
                "rules_hit=%llu rules_failed=%llu shadow_toggle_mismatches=%llu shadow_rule_mismatches=%llu "
                "gpu_error=%u\n",
                mode_name_.c_str(), UMA_PROBE_WORDS, UMA_PROBE_FIELDS, rules_.size(), snaps_, chunks_, shadow_,
                (unsigned long long)st.cycles, (unsigned long long)st.chunks, pack_ms, st.stall_ns / 1e6,
                st.submit_ns / 1e6, st.copy_ns / 1e6, st.gpu_ns / 1e6, st.cpu_ref_ns / 1e6, drain_ns / 1e6,
                (unsigned long long)toggles, (unsigned long long)live_bits, (unsigned long long)hits,
                (unsigned long long)fails, (unsigned long long)rules_hit, (unsigned long long)rules_failed,
                (unsigned long long)st.shadow_toggle_mismatches, (unsigned long long)st.shadow_rule_mismatches,
                st.gpu_error);

    if (const char* out = std::getenv("UMA_OUT")) {
      if (FILE* f = std::fopen((std::string(out) + ".toggles.csv").c_str(), "w")) {
        std::fprintf(f, "word,bit,toggles\n");
        for (uint32_t i = 0; i < UMA_PROBE_FIELDS; ++i) {
          const uma_field_t& F = uma_probe_fields[i];
          for (uint32_t b = F.shift; b < uint32_t(F.shift) + F.width; ++b) {
            std::fprintf(f, "%u,%u,%u\n", F.word, b, tog[size_t(F.word) * 32 + b]);
          }
        }
        std::fclose(f);
      }
      if (FILE* f = std::fopen((std::string(out) + ".rules.csv").c_str(), "w")) {
        std::fprintf(f, "rule,kind,window,a_word,a_mask,b_word,b_mask,hits,fails,first_fail\n");
        for (size_t i = 0; i < rules_.size(); ++i) {
          const uma_rule_t& R = rules_[i];
          std::fprintf(f, "%zu,%u,%u,%u,0x%x,%u,0x%x,%u,%u,%lld\n", i, R.kind, R.window, R.a_word, R.a_mask,
                       R.b_word, R.b_mask, res[i].hits, res[i].fails,
                       res[i].first_fail == UINT64_MAX ? -1LL : (long long)res[i].first_fail);
        }
        std::fclose(f);
      }
    }
    if (trace_ != nullptr) std::fclose(trace_);
    uma_destroy(pipe_);
    pipe_ = nullptr;
  }

private:
  static uint32_t env_u32(const char* name, uint32_t dflt) {
    const char* v = std::getenv(name);
    return (v && *v) ? uint32_t(std::strtoul(v, nullptr, 0)) : dflt;
  }

  void init() {
    tried_ = true;
    const char* mode = std::getenv("UMA_MODE");
    if (mode == nullptr || std::strcmp(mode, "off") == 0 || *mode == 0) return;
    uma_config_t cfg{};
    if (std::strcmp(mode, "cpu") == 0) cfg.mode = UMA_MODE_CPU_REF;
    else if (std::strcmp(mode, "gpu") == 0) cfg.mode = UMA_MODE_GPU_ZEROCOPY;
    else if (std::strcmp(mode, "copy") == 0) cfg.mode = UMA_MODE_GPU_COPY;
    else {
      std::fprintf(stderr, "UMA: unknown UMA_MODE '%s' (off|cpu|gpu|copy)\n", mode);
      std::exit(2);
    }
    mode_name_ = mode;
    snaps_ = env_u32("UMA_SNAPS", 16384);
    chunks_ = env_u32("UMA_CHUNKS", 3);
    shadow_ = env_u32("UMA_SHADOW", 0) != 0;
    rules_.resize(env_u32("UMA_RULES", 0));
    if (const char* rf = std::getenv("UMA_RULE_FILE")) {
      rules_.clear();
      rule_file_ = true;
      FILE* f = std::fopen(rf, "r");
      if (f == nullptr) {
        std::fprintf(stderr, "UMA: cannot read UMA_RULE_FILE %s\n", rf);
        std::exit(2);
      }
      char line[256];
      while (std::fgets(line, sizeof line, f) != nullptr) {
        uma_rule_t r{};
        const int n = std::sscanf(line, "%u %u %u %u %u %u %u %u %u %u", &r.kind, &r.window, &r.a_word, &r.a_mask,
                                  &r.b_word, &r.b_mask, &r.f_pos, &r.f_len, &r.s_pos, &r.delay);
        if (n <= 0) continue;
        if (n != (r.kind > UMA_RULE_NEVER ? 10 : 6)) {
          std::fprintf(stderr, "UMA: bad rule in %s: %s", rf, line);
          std::exit(2);
        }
        rules_.push_back(r);
      }
      std::fclose(f);
    } else if (!rules_.empty()) {
      uma_gen_rules(rules_.data(), uint32_t(rules_.size()), uma_probe_fields, UMA_PROBE_FIELDS,
                    env_u32("UMA_SEED", 20261212));
    }
    cfg.words = UMA_PROBE_WORDS;
    cfg.snaps_per_chunk = snaps_;
    cfg.num_chunks = chunks_;
    cfg.num_rules = uint32_t(rules_.size());
    cfg.rules = rules_.data();
    cfg.shadow_check = shadow_ && cfg.mode != UMA_MODE_CPU_REF;
    if (env_u32("UMA_MONITORS", 0) != 0) {
      build_monitors();
      cfg.num_monitors = uint32_t(monitors_.size());
      cfg.monitors = monitors_.data();
      monitoring_ = !monitors_.empty();
      gpu_ring_ = cfg.mode == UMA_MODE_GPU_ZEROCOPY;
      pre_ = env_u32("UMA_PRE", 32768);
      post_ = env_u32("UMA_POST", 8192);
      stop_on_fail_ = env_u32("UMA_STOP", 1) != 0;
      if (const char* m = std::getenv("UMA_MAX_CYCLES")) max_cycles_ = std::strtoull(m, nullptr, 0);
      if (!monitoring_) {
        std::fprintf(stderr, "UMA: UMA_MONITORS=1 but this model has no uma_tap_* signals (build with -DUMA_TAPS)\n");
        std::exit(2);
      }
    }
    if (const char* m = std::getenv("UMA_MAX_CYCLES")) max_cycles_ = std::strtoull(m, nullptr, 0);
    if (const char* ft = std::getenv("UMA_FAULT")) {
      unsigned long long c = 0;
      if (std::sscanf(ft, "%llu:%u:%u", &c, &fault_site_, &fault_bit_) != 3 || fault_site_ >= UMA_NUM_FAULT_SITES ||
          fault_bit_ >= uma_fault_sites[fault_site_].bits) {
        std::fprintf(stderr, "UMA: bad UMA_FAULT '%s' (cycle:site:bit, %d sites)\n", ft, UMA_NUM_FAULT_SITES);
        std::exit(2);
      }
      fault_cycle_ = c;
    }
    if (env_u32("UMA_HEAT", 0) != 0) {
      build_heat();
      cfg.num_heat = uint32_t(heat_.size());
      cfg.heat = heat_.data();
      cfg.heat_cols = kHeatStats * UMA_NUM_UNITS;
      cfg.epoch_rows = epoch_ = env_u32("UMA_EPOCH", 1024);
    }
    if (const char* to = std::getenv("UMA_TRACE_OUT")) {
      const char* cols = std::getenv("UMA_TRACE_COLS");
      const char* cyc = std::getenv("UMA_TRACE_CYCLES");
      unsigned long long first = 0, count = 0;
      FILE* cf = cols ? std::fopen(cols, "r") : nullptr;
      if (cf == nullptr || cyc == nullptr || std::sscanf(cyc, "%llu:%llu", &first, &count) != 2) {
        std::fprintf(stderr, "UMA: UMA_TRACE_OUT needs UMA_TRACE_COLS (a file) and UMA_TRACE_CYCLES (first:count)\n");
        std::exit(2);
      }
      uint32_t w;
      while (std::fscanf(cf, "%u", &w) == 1) {
        if (w < UMA_PROBE_WORDS) trace_cols_.push_back(w);
      }
      std::fclose(cf);
      trace_buf_.resize(trace_cols_.size());
      trace_ = std::fopen(to, "wb");
      if (trace_ == nullptr) {
        std::fprintf(stderr, "UMA: cannot write UMA_TRACE_OUT %s\n", to);
        std::exit(2);
      }
      trace_first_ = first;
      trace_count_ = count;
    }
    t_start_ = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    pipe_ = uma_create(&cfg);
    if (pipe_ == nullptr) {
      // Running on without capture would report a time that looks like a result.
      std::fprintf(stderr, "UMA: failed to create the pipe (mode=%s)\n", mode);
      std::exit(2);
    }
  }

  // ---- Fault injection -------------------------------------------------------
  // Sets one bit of one register's fault mask after cycle `fault_cycle_` and
  // clears it a cycle later. Only clocked logic reads the mask, so the model
  // needs no re-evaluation: the register takes the inverted bit at the edge.
  template <typename Root>
  __attribute__((noinline)) void inject(Root* root, bool set) {
    unsigned char* base = reinterpret_cast<unsigned char*>(root) + uma_fault_sites[fault_site_].offset;
    const unsigned char m = static_cast<unsigned char>(1u << (fault_bit_ % 8));
    if (set) base[fault_bit_ / 8] |= m; else base[fault_bit_ / 8] &= static_cast<unsigned char>(~m);
    fault_applied_ = true;
  }
  FILE* trace_ = nullptr;
  std::vector<uint32_t> trace_cols_, trace_buf_;
  uint64_t trace_first_ = 0, trace_count_ = 0;
  uint64_t fault_cycle_ = UINT64_MAX - 1;
  uint32_t fault_site_ = 0, fault_bit_ = 0;
  bool fault_applied_ = false, rule_file_ = false;

  // ---- Phase 4: heat matrix -------------------------------------------------
  // Columns: for each statistic, one per unit.
  enum { kHeatToggle = 0, kHeatActive, kHeatStalled, kHeatIbufFull, kHeatBankStall, kHeatStats };

  void build_heat() {
    unit_bits_.assign(UMA_NUM_UNITS, 0);
    unit_warps_.assign(UMA_NUM_UNITS, 0);
    unit_banks_.assign(UMA_NUM_UNITS, 0);
    // Toggles: one term per (word, unit), covering the field bits of that unit.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> masks;
    for (uint32_t i = 0; i < UMA_PROBE_FIELDS; ++i) {
      const uma_field_t& F = uma_probe_fields[i];
      const uint32_t m = (F.width >= 32 ? 0xFFFFFFFFu : ((1u << F.width) - 1)) << F.shift;
      masks[{F.word, uma_field_unit[i]}] |= m;
      unit_bits_[uma_field_unit[i]] += F.width;
    }
    for (const auto& kv : masks) {
      uma_heat_term_t t{};
      t.kind = UMA_HEAT_TOGGLE;
      t.col = kHeatToggle * UMA_NUM_UNITS + kv.first.second;
      t.a_word = kv.first.first;
      t.a_mask = kv.second;
      heat_.push_back(t);
    }
    // Statistics over the pinned signals.
    std::vector<const uma_stat_t*> active(UMA_NUM_UNITS, nullptr);
    for (int i = 0; i < UMA_NUM_STATS; ++i) {
      if (std::strcmp(uma_stats[i].stat, "warp_active") == 0) active[uma_stats[i].unit] = &uma_stats[i];
    }
    for (int i = 0; i < UMA_NUM_STATS; ++i) {
      const uma_stat_t& S = uma_stats[i];
      const uint32_t mask = S.bits >= 32 ? 0xFFFFFFFFu : ((1u << S.bits) - 1);
      uma_heat_term_t t{};
      t.a_word = S.word;
      if (std::strcmp(S.stat, "warp_active") == 0) {
        t.kind = UMA_HEAT_LEVEL;
        t.col = kHeatActive * UMA_NUM_UNITS + S.unit;
        t.a_mask = mask << S.shift;
        unit_warps_[S.unit] += S.bits;
      } else if (std::strcmp(S.stat, "bank_stall") == 0) {
        t.kind = UMA_HEAT_LEVEL;
        t.col = kHeatBankStall * UMA_NUM_UNITS + S.unit;
        t.a_mask = mask << S.shift;
        unit_banks_[S.unit] += S.bits;
      } else {
        // A stalled or full warp counts only while it is active.
        const uma_stat_t* A = active[S.unit];
        if (A == nullptr) continue;
        t.kind = UMA_HEAT_AND;
        t.col = (std::strcmp(S.stat, "warp_stalled") == 0 ? kHeatStalled : kHeatIbufFull) * UMA_NUM_UNITS + S.unit;
        t.a_shift = S.shift;
        t.a_mask = mask;
        t.b_word = A->word;
        t.b_shift = A->shift;
      }
      heat_.push_back(t);
    }
  }

  void report_heat(const uma_stats_t& st, const uint32_t* tog) {
    uint64_t epochs = 0;
    const uint32_t* h = uma_heat_counts(pipe_, &epochs);
    const uint32_t cols = kHeatStats * UMA_NUM_UNITS;
    // The toggle columns must add up to the per-bit counters of the same bits.
    uint64_t heat_toggles = 0, bit_toggles = 0, sums[kHeatStats] = {};
    for (uint64_t e = 0; e < epochs; ++e) {
      for (uint32_t c = 0; c < cols; ++c) sums[c / UMA_NUM_UNITS] += h[e * cols + c];
    }
    heat_toggles = sums[kHeatToggle];
    for (uint32_t i = 0; i < UMA_PROBE_FIELDS; ++i) {
      const uma_field_t& F = uma_probe_fields[i];
      for (uint32_t b = F.shift; b < uint32_t(F.shift) + F.width; ++b) bit_toggles += tog[size_t(F.word) * 32 + b];
    }
    std::printf("UMA_HEAT: units=%d stats=%d terms=%zu epoch=%u epochs=%llu heat_toggles=%llu field_toggles=%llu "
                "warp_active=%llu warp_stalled=%llu ibuf_full=%llu bank_stall=%llu shadow_heat_mismatches=%llu\n",
                UMA_NUM_UNITS, UMA_NUM_STATS, heat_.size(), epoch_, (unsigned long long)epochs,
                (unsigned long long)heat_toggles, (unsigned long long)bit_toggles,
                (unsigned long long)sums[kHeatActive], (unsigned long long)sums[kHeatStalled],
                (unsigned long long)sums[kHeatIbufFull], (unsigned long long)sums[kHeatBankStall],
                (unsigned long long)st.shadow_heat_mismatches);
    const char* out = std::getenv("UMA_OUT");
    if (out == nullptr) return;
    static const char* const names[kHeatStats] = {"toggles", "warp_active", "warp_stalled", "ibuf_full", "bank_stall"};
    if (FILE* f = std::fopen((std::string(out) + ".heat.csv").c_str(), "w")) {
      std::fprintf(f, "epoch,first_cycle,cycles");
      for (int k = 0; k < kHeatStats; ++k) {
        for (int u = 0; u < UMA_NUM_UNITS; ++u) std::fprintf(f, ",%s:%s", names[k], uma_unit_names[u]);
      }
      std::fprintf(f, "\n");
      for (uint64_t e = 0; e < epochs; ++e) {
        const uint64_t first = e * epoch_;
        const uint64_t n = first + epoch_ <= st.cycles ? epoch_ : st.cycles - first;
        std::fprintf(f, "%llu,%llu,%llu", (unsigned long long)e, (unsigned long long)first, (unsigned long long)n);
        for (uint32_t c = 0; c < cols; ++c) std::fprintf(f, ",%u", h[e * cols + c]);
        std::fprintf(f, "\n");
      }
      std::fclose(f);
    }
    if (FILE* f = std::fopen((std::string(out) + ".heat_units.csv").c_str(), "w")) {
      std::fprintf(f, "unit,name,toggle_bits,warps,cache_banks\n");
      for (int u = 0; u < UMA_NUM_UNITS; ++u) {
        std::fprintf(f, "%d,%s,%u,%u,%u\n", u, uma_unit_names[u], unit_bits_[u], unit_warps_[u], unit_banks_[u]);
      }
      std::fclose(f);
    }
  }

  std::vector<uma_heat_term_t> heat_;
  std::vector<uint32_t> unit_bits_, unit_warps_, unit_banks_;
  uint32_t epoch_ = 0;

  // ---- Phase 3: monitors over the model's taps ------------------------------
  struct MonMeta {
    const char* rule;       // rule_id as reported
    int cluster, core;      // where the monitor sits; -1 = not at that level
    int port;               // bus port for the tag monitors, else -1
  };
  struct Release { uint64_t cycle; uint32_t core; };

  static const uma_tap_t* tap(const char* path, const char* name) {
    for (int i = 0; i < UMA_NUM_TAPS; ++i) {
      if (std::strcmp(uma_taps[i].name, name) == 0 && std::strcmp(uma_taps[i].path, path) == 0) return &uma_taps[i];
    }
    return nullptr;
  }
  static const uma_tap_t* need(const char* path, const char* name) {
    const uma_tap_t* t = tap(path, name);
    if (t == nullptr) {
      std::fprintf(stderr, "UMA: tap %s missing under %s\n", name, path);
      std::exit(2);
    }
    return t;
  }
  static uma_field_t bit(const uma_tap_t* t, uint32_t i) {
    return uma_field_t{t->word + i / 32, uint8_t(i % 32), 1};
  }
  static uma_field_t whole(const uma_tap_t* t) {
    return uma_field_t{t->word, 0, uint8_t(t->bits > 32 ? 32 : t->bits)};
  }

  void add(const uma_monitor_t& m, const char* rule, int cluster, int core, int port) {
    monitors_.push_back(m);
    meta_.push_back(MonMeta{rule, cluster, core, port});
  }

  void build_monitors() {
    const uint32_t age = env_u32("UMA_AGE_LIMIT", 2048);
    const uint32_t credits = env_u32("UMA_MAX_CREDITS", 0);
    const uint32_t stall = env_u32("UMA_STALL_LIMIT", 4096);
    for (int i = 0; i < UMA_NUM_TAPS; ++i) {
      const uma_tap_t* t = &uma_taps[i];
      if (std::strcmp(t->name, "uma_tap_bus_req") == 0) {
        // One monitor per port of a cache's core side. A cluster's L2 answers
        // its sockets: a response must carry the tag of a read that port has
        // outstanding. The last-level cache answers the clusters: each read is
        // answered within `age` cycles and at most `credits` are outstanding.
        const uma_tap_t* rq = need(t->path, "uma_tap_bus_req_tag");
        const uma_tap_t* rs = need(t->path, "uma_tap_bus_rsp");
        const uma_tap_t* rt = need(t->path, "uma_tap_bus_rsp_tag");
        const bool llc = t->cluster < 0;
        const uint32_t per_cluster = llc && num_clusters() ? t->bits / num_clusters() : 1;
        for (uint32_t p = 0; p < t->bits; ++p) {
          uma_monitor_t m{};
          m.kind = UMA_MON_TAG;
          m.limit = llc ? age : 0;
          m.max_out = llc ? credits : 0;
          m.flags = llc ? 0 : UMA_TAG_CHECK_UNKNOWN;
          m.f[0] = bit(t, p);
          m.f[1] = uma_field_t{rq->word + p, 0, 32};
          m.f[2] = bit(rs, p);
          m.f[3] = uma_field_t{rt->word + p, 0, 32};
          if (llc) add(m, "SVA_CREDIT_CONSERVATION", int(p / (per_cluster ? per_cluster : 1)), -1, int(p));
          else add(m, "SVA_REQ_RSP_TAG_ONEHOT", t->cluster, -1, int(p));
        }
      } else if (std::strcmp(t->name, "uma_tap_gbar_release") == 0) {
        // A global barrier may release only when every other core it waits
        // for has arrived: the arrivals recorded the cycle before must number
        // exactly the count the releasing arrival asks for.
        const uma_tap_t* id = need(t->path, "uma_tap_gbar_id");
        const uma_tap_t* nd = need(t->path, "uma_tap_gbar_need");
        const uma_tap_t* mk = need(t->path, "uma_tap_gbar_masks");
        const uma_tap_t* co = need(t->path, "uma_tap_gbar_core");
        uma_monitor_t m{};
        m.kind = UMA_MON_QUORUM;
        m.limit = mk->bits >> id->bits;   // cores per barrier
        m.f[0] = bit(t, 0);
        m.f[1] = whole(id);
        m.f[2] = whole(mk);
        m.f[3] = whole(nd);
        if (mk->bits > 32 || m.limit == 0) {
          std::fprintf(stderr, "UMA: barrier mask of %u bits is not supported\n", mk->bits);
          std::exit(2);
        }
        gbar_.push_back(GbarTap{t->cluster, t->word, co->word, co->bits, monitors_.size()});
        add(m, "SVA_GBAR_QUORUM", t->cluster, -1, -1);
      } else if (std::strcmp(t->name, "uma_tap_warp_active") == 0) {
        // An active warp that is stalled and not held at a barrier must be
        // issued again within `stall` cycles.
        const uma_tap_t* sl = need(t->path, "uma_tap_warp_stalled");
        const uma_tap_t* bw = need(t->path, "uma_tap_warp_barwait");
        uma_monitor_t m{};
        m.kind = UMA_MON_PROGRESS;
        m.limit = stall;
        m.max_out = t->bits;              // warps per core
        m.f[0] = whole(t);
        m.f[1] = whole(sl);
        m.f[2] = whole(bw);
        add(m, "SVA_WARP_PROGRESS", t->cluster, global_core(t), -1);
      } else if (std::strcmp(t->name, "uma_tap_bug_fire") == 0 || std::strcmp(t->name, "uma_tap_bug_cand") == 0) {
        // Ground truth, not a rule: when the injected fault could fire and when it did.
        uma_monitor_t m{};
        m.kind = UMA_MON_EVENT;
        m.f[0] = bit(t, 0);
        // A fault can have several sites (one per cache bank, say), each with its own pair.
        const bool fire = t->name[12] == 'f';
        if (fire) sites_.push_back(Site{monitors_.size(), t, tap(t->path, "uma_tap_bug_info")});
        else cand_mons_.push_back(monitors_.size());
        add(m, fire ? "BUG_FIRE" : "BUG_CAND", t->cluster, global_core(t), -1);
      }
    }
  }

  static uint32_t num_clusters() {
    int n = 0;
    for (int i = 0; i < UMA_NUM_TAPS; ++i) n = uma_taps[i].cluster + 1 > n ? uma_taps[i].cluster + 1 : n;
    return uint32_t(n);
  }
  // Cores are numbered cluster-major across the design, as CORE_ID is in the RTL.
  static int global_core(const uma_tap_t* t) {
    if (t->core < 0) return -1;
    int sockets = 0, cores = 0;
    for (int i = 0; i < UMA_NUM_TAPS; ++i) {
      sockets = uma_taps[i].socket + 1 > sockets ? uma_taps[i].socket + 1 : sockets;
      cores = uma_taps[i].core + 1 > cores ? uma_taps[i].core + 1 : cores;
    }
    return (t->cluster * sockets + t->socket) * cores + t->core;
  }

  // The quorum monitor reports which barrier released early, not which core's
  // arrival released it. Keep the last few releases of each cluster so the
  // trigger can be attributed to a core in every mode, including those that
  // do not hold a window.
  void note_releases(const uint32_t* row) {
    for (GbarTap& g : gbar_) {
      if (row[g.release_word] & 1u) {
        g.recent[g.n++ & 63] = Release{cycles_, row[g.core_word] & ((1u << g.core_bits) - 1)};
      }
    }
  }

  // Every 256 cycles: has a monitor failed, and is the window around it complete?
  __attribute__((noinline)) void watch() {
    if (max_cycles_ && cycles_ >= max_cycles_) stop_ = true;
    if (!have_trigger_) {
      if (!uma_poll_trigger(pipe_, &trigger_)) return;
      have_trigger_ = true;
      seen_ns_ = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      seen_cycles_ = cycles_;
    }
    if (window_done_ || cycles_ <= trigger_.cycle + post_) return;
    window_done_ = true;
    if (gpu_ring_) {
      // Rows up to cycles_-1 are written; the window ends at trigger + post.
      const uint64_t first = trigger_.cycle > pre_ ? trigger_.cycle - pre_ : 0;
      uma_window_t w{};
      if (uma_capture_window(pipe_, first, trigger_.cycle + post_, &w)) {
        win_first_ = w.first_cycle;
        win_rows_ = w.rows;
        win_copy_ns_ = w.copy_ns;
        if (const char* path = std::getenv("UMA_WINDOW")) {
          uma_dump_window(&w, &trigger_, path, env_u32("UMA_WORKERS", 4), &dump_);
          dumped_ = true;
        }
        uma_free_window(&w);
      }
    }
    done_ns_ = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (stop_on_fail_) stop_ = true;
  }

  void report_monitors(const uma_stats_t& st) {
    const uma_monitor_result_t* res = uma_monitor_results(pipe_);
    // A run that ended before the 256-cycle poll saw it still has its trigger.
    if (!have_trigger_ && uma_poll_trigger(pipe_, &trigger_)) {
      have_trigger_ = true;
      seen_ns_ = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      seen_cycles_ = cycles_;
    }
    uint64_t failed = 0;
    for (size_t i = 0; i < monitors_.size(); ++i) {
      if (res[i].fails == 0) continue;
      if (failed++ < 16) {
        std::printf("UMA_MONITOR: index=%zu rule=%s cluster=%d core=%d port=%d fails=%u first_fail=%llu code=%u aux=0x%x\n",
                    i, meta_[i].rule, meta_[i].cluster, meta_[i].core, meta_[i].port, res[i].fails,
                    (unsigned long long)res[i].first_fail, res[i].fail_code, res[i].fail_aux);
      }
    }
    // Activity per rule, so a silent monitor can be told from an idle one.
    uint64_t tag_l2 = 0, tag_llc = 0, releases = 0;
    for (size_t i = 0; i < monitors_.size(); ++i) {
      if (monitors_[i].kind == UMA_MON_TAG) (monitors_[i].flags ? tag_l2 : tag_llc) += res[i].hits;
      if (monitors_[i].kind == UMA_MON_QUORUM) releases += res[i].hits;
    }
    std::printf("UMA_ACTIVITY: l2_responses=%llu llc_responses=%llu gbar_releases=%llu\n",
                (unsigned long long)tag_l2, (unsigned long long)tag_llc, (unsigned long long)releases);
    // Ground truth: the first site that fired, and how often any site could have.
    long long fire = -1, cand = -1;
    uint64_t cands = 0, fires = 0;
    const Site* site = nullptr;
    for (const Site& s : sites_) {
      fires += res[s.monitor].hits;
      if (res[s.monitor].hits && (fire < 0 || (long long)res[s.monitor].first_hit < fire)) {
        fire = (long long)res[s.monitor].first_hit;
        site = &s;
      }
    }
    for (size_t i : cand_mons_) {
      cands += res[i].hits;
      if (res[i].hits && (cand < 0 || (long long)res[i].first_hit < cand)) cand = (long long)res[i].first_hit;
    }
    const uint32_t info = site && site->info && last_row_ ? last_row_[site->info->word] & 0xFFFF : 0;
    std::printf("UMA_TRIGGER: monitors=%zu monitors_failed=%llu shadow_monitor_mismatches=%llu "
                "bug_sites=%zu bug_site_cluster=%d bug_site_core=%d bug_cand_first=%lld bug_cands=%llu "
                "bug_fires=%llu bug_fire_cycle=%lld bug_info=%u ",
                monitors_.size(), (unsigned long long)failed, (unsigned long long)st.shadow_monitor_mismatches,
                sites_.size(), site ? site->fire->cluster : -1, site ? global_core(site->fire) : -1, cand,
                (unsigned long long)cands, (unsigned long long)fires, fire, info);
    if (!have_trigger_) {
      std::printf("triggered=0\n");
      return;
    }
    const MonMeta& M = meta_[trigger_.monitor];
    int core = M.core;
    for (const GbarTap& g : gbar_) {
      if (g.monitor != trigger_.monitor) continue;
      for (const Release& r : g.recent) {
        // The tap is a register: the release shows one cycle after the arrival.
        if (r.cycle == trigger_.cycle && g.n) core = g.cluster * int(1u << g.core_bits) + int(r.core);
      }
    }
    std::printf("triggered=1 trigger_cycle=%llu rule=%s cluster=%d core=%d port=%d code=%u aux=0x%x "
                "detect_s=%.3f detect_cycles=%llu seen_s=%.3f seen_cycles=%llu window_done_s=%.3f "
                "window_first=%llu window_rows=%u window_copy_ms=%.3f window_raw_bytes=%llu window_file_bytes=%llu "
                "window_compress_ms=%.3f window_error=%d stopped=%d\n",
                (unsigned long long)trigger_.cycle, M.rule, M.cluster, core, M.port, trigger_.code, trigger_.aux,
                (trigger_.known_ns - t_start_) / 1e9, (unsigned long long)trigger_.known_cycles,
                (seen_ns_ - t_start_) / 1e9, (unsigned long long)seen_cycles_,
                window_done_ ? (done_ns_ - t_start_) / 1e9 : -1.0, (unsigned long long)win_first_, win_rows_,
                win_copy_ns_ / 1e6, (unsigned long long)dump_.raw_bytes, (unsigned long long)dump_.file_bytes,
                dump_.compress_ns / 1e6, dumped_ ? dump_.error : -1, int(stop_));
  }

  struct GbarTap {
    int cluster;
    uint32_t release_word, core_word, core_bits;
    size_t monitor;
    Release recent[64] = {};
    uint64_t n = 0;
  };
  std::vector<uma_monitor_t> monitors_;
  std::vector<MonMeta> meta_;
  std::vector<GbarTap> gbar_;
  bool monitoring_ = false, gpu_ring_ = false, stop_on_fail_ = true, stop_ = false;
  bool have_trigger_ = false, window_done_ = false, dumped_ = false;
  uint32_t pre_ = 0, post_ = 0, win_rows_ = 0;
  uint64_t max_cycles_ = 0, t_start_ = 0, seen_ns_ = 0, seen_cycles_ = 0, done_ns_ = 0, win_first_ = 0, win_copy_ns_ = 0;
  struct Site { size_t monitor; const uma_tap_t* fire; const uma_tap_t* info; };
  std::vector<Site> sites_;
  std::vector<size_t> cand_mons_;
  const uint32_t* last_row_ = nullptr;
  uma_trigger_t trigger_{};
  uma_dump_stats_t dump_{};

  uma_pipe_t* pipe_ = nullptr;
  bool tried_ = false;
  bool shadow_ = false;
  uint32_t snaps_ = 0, chunks_ = 0;
  uint64_t cycles_ = 0, pack_ns_ = 0, pack_samples_ = 0;
  std::string mode_name_;
  std::vector<uma_rule_t> rules_;
};
