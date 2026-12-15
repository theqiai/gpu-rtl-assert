// Times the UMA-VerifyPipe GPU kernels on synthetic chunks shaped like the
// three SoC scales, without the simulator. For tuning the kernels: the numbers
// are GPU time per chunk as reported by Metal, plus how long the feeding thread
// was blocked waiting for a chunk to come back.
//
// The signal mix follows what gen_probes.py selects from Vortex: mostly 1-bit
// control signals that sit high much of the time, some narrow fields, some
// full words, all changing on a small fraction of cycles.
//
// Usage: uma_kernel_bench [words rows chunks]   (default: sweep S1, S2, S3)
// SEG=<rows> and SVA_SEG=<rows> in the environment override how many rows one
// toggle thread and one rule thread cover.

#include "uma_verify_pipe.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <time.h>

namespace {

struct Rng {
  uint64_t s;
  uint32_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return uint32_t((s * 0x2545F4914F6CDD1Dull) >> 32);
  }
};

uint64_t now_ns() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

void bench(uint32_t words, uint32_t rows, uint32_t chunks, uint32_t mode) {
  Rng rng{0xC0FFEE ^ words};
  std::vector<uint8_t> widths(words);
  std::vector<uint32_t> period(words);
  for (uint32_t j = 0; j < words; ++j) {
    const uint32_t r = rng.next() % 100;
    widths[j] = r < 60 ? 1 : r < 85 ? uint8_t(2 + rng.next() % 7) : 32;
    period[j] = 2 + rng.next() % 40;
  }
  std::vector<uma_field_t> fields;
  for (uint32_t j = 0; j < words; ++j) fields.push_back(uma_field_t{j, 0, widths[j]});
  // One chunk of rows, replayed for every chunk fed.
  std::vector<uint32_t> data(size_t(rows) * words);
  std::vector<uint32_t> cur(words, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t j = 0; j < words; ++j) {
      if (rng.next() % period[j] == 0) {
        cur[j] = rng.next() & (widths[j] == 32 ? 0xFFFFFFFFu : ((1u << widths[j]) - 1));
      }
    }
    std::memcpy(&data[size_t(r) * words], cur.data(), size_t(words) * 4);
  }

  for (uint32_t num_rules : {0u, 512u, 4096u, 32768u}) {
    std::vector<uma_rule_t> rules(num_rules);
    if (num_rules) uma_gen_rules(rules.data(), num_rules, fields.data(), uint32_t(fields.size()), 20261212);
    uma_config_t cfg{};
    cfg.mode = mode;
    cfg.words = words;
    cfg.snaps_per_chunk = rows;
    cfg.num_chunks = 3;
    cfg.num_rules = num_rules;
    cfg.rules = rules.data();
    if (const char* seg = std::getenv("SEG")) cfg.seg_rows = uint32_t(std::atoi(seg));
    if (const char* seg = std::getenv("SVA_SEG")) cfg.sva_seg_rows = uint32_t(std::atoi(seg));
    uma_pipe_t* p = uma_create(&cfg);
    if (p == nullptr) { std::printf("uma_create failed\n"); return; }
    const uint64_t t0 = now_ns();
    for (uint32_t c = 0; c < chunks; ++c) {
      for (uint32_t r = 0; r < rows; ++r) {
        std::memcpy(uma_slot(p), &data[size_t(r) * words], size_t(words) * 4);
        uma_commit(p);
      }
    }
    uma_finish(p);
    const uint64_t wall = now_ns() - t0;
    uma_stats_t st;
    uma_get_stats(p, &st);
    const uma_rule_result_t* res = uma_rule_results(p);
    uint64_t hits = 0;
    for (uint32_t i = 0; i < num_rules; ++i) hits += res[i].hits;
    const double evals = double(num_rules) * rows * chunks;
    std::printf("  %s words=%-5u rules=%-5u  gpu %7.2f ms/chunk  stall %7.1f ms  feed wall %7.1f ms  attempt rate %.2f%s\n",
                mode == UMA_MODE_GPU_COPY ? "copy" : "zero", words, num_rules, st.gpu_ns / 1e6 / st.chunks,
                st.stall_ns / 1e6, wall / 1e6, evals > 0 ? hits / evals : 0.0, st.gpu_error ? "  GPU ERROR" : "");
    uma_destroy(p);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4) {
    bench(uint32_t(std::atoi(argv[1])), uint32_t(std::atoi(argv[2])), uint32_t(std::atoi(argv[3])), UMA_MODE_GPU_ZEROCOPY);
    return 0;
  }
  const uint32_t shapes[][2] = {{256, 12}, {1024, 12}, {4096, 8}};
  for (const auto& s : shapes) {
    std::printf("%u words/cycle, 16384 rows/chunk, %u chunks\n", s[0], s[1]);
    bench(s[0], 16384, s[1], UMA_MODE_GPU_ZEROCOPY);
  }
  return 0;
}
