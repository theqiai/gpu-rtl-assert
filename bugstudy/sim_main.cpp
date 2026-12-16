// Runs one ELF on the CVA6 testbench. Prints: result,<pass|fail|timeout>,<code>,<cycles>,<seconds>
//   ROWS=<file>   write one row of core state per cycle
//   RULES=<file>  check the rules on the GPU while running; ALARMS=<file> gets "rule,hits,fails,first_fail"
//   FIRST=<file>  binary: per rule, uint32 hits then uint32 first failing cycle (~0 = never)
//   TOG=<file>    binary: per row bit, uint32 toggle count
//   MAX=<cycles>  time-out (default 400000)      +trace  print retired instructions to stderr
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>
#include "Vtop.h"
#include "Vtop___024root.h"
#include "rows.h"
#include "uma_verify_pipe.h"
#ifdef BLACKPARROT   // the program is the .mem file next to the ELF, read by the testbench itself
#define SET_RESET(v) top->reset_i = (v)
#define RTC(v)
#else
#define SET_RESET(v) top->rst_ni = !(v)
#define RTC(v) top->rtc_i ^= (v)
#define SRAM ariane_testharness__DOT__i_sram__DOT__gen_cut__BRA__0__KET____DOT__i_tc_sram_wrapper__DOT__i_tc_sram__DOT__sram
#endif
template <class T> static T at(const std::vector<char>& b, size_t o) { T v; std::memcpy(&v, &b.at(o), sizeof v); return v; }
double sc_time_stamp() { return 0; }
int main(int argc, char** argv) {
  std::ifstream in(argv[1], std::ios::binary); std::vector<char> e((std::istreambuf_iterator<char>(in)), {});
  if (e.size() < 64) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
  uint64_t tohost = 0, shoff = at<uint64_t>(e, 40); const int shn = at<uint16_t>(e, 60), phn = at<uint16_t>(e, 56);
  for (int i = 0; i < shn; i++) { const size_t s = shoff + 64 * i; if (at<uint32_t>(e, s + 4) != 2) continue;
    const size_t str = at<uint64_t>(e, shoff + 64 * at<uint32_t>(e, s + 40) + 24), o = at<uint64_t>(e, s + 24), n = at<uint64_t>(e, s + 32) / 24;
    for (size_t k = 0; k < n; k++) if (!std::strcmp(&e[str + at<uint32_t>(e, o + 24 * k)], "tohost")) tohost = at<uint64_t>(e, o + 24 * k + 8); }
  char arg[64]; std::snprintf(arg, sizeof arg, "+tohost=%llx", (unsigned long long)tohost);
  std::vector<char*> av(argv, argv + argc); av.push_back(arg);
  std::string mf = "+init_mem=" + std::string(argv[1]); mf.replace(mf.size() - 3, 3, "mem"); av.push_back(mf.data());
  auto ctx = std::make_unique<VerilatedContext>(); if (std::getenv("KEEP_GOING")) { ctx->errorLimit(1 << 30); ctx->fatalOnError(false); }   // the design's own assertions then report without ending the run
  ctx->commandArgs(int(av.size()), av.data());
  auto top = std::make_unique<Vtop>(ctx.get()); auto* r = top->rootp;
  auto tick = [&] { top->clk_i = 0; top->eval(); top->clk_i = 1; top->eval(); };
  SET_RESET(1); RTC(0); for (int i = 0; i < 20; i++) tick(); SET_RESET(0);
#ifndef BLACKPARROT
  char* mem = (char*)r->SRAM.m_storage; const uint64_t msz = sizeof r->SRAM.m_storage;
  for (int i = 0; i < phn; i++) { const size_t p = at<uint64_t>(e, 32) + 56 * i; if (at<uint32_t>(e, p) != 1) continue;
    const uint64_t fo = at<uint64_t>(e, p + 8), pa = at<uint64_t>(e, p + 24), fs = at<uint64_t>(e, p + 32);
    if (fs && pa >= 0x80000000u && pa - 0x80000000u + fs <= msz) std::memcpy(mem + (pa - 0x80000000u), &e[fo], fs); }
#endif
  const char *ro = std::getenv("ROWS"), *ru = std::getenv("RULES"), *al = std::getenv("ALARMS"), *mx = std::getenv("MAX");
  const uint64_t max = mx ? std::strtoull(mx, 0, 0) : 400000;
  FILE* rf = ro ? std::fopen(ro, "wb") : nullptr; std::vector<uint32_t> row(ROW_WORDS); std::vector<uma_rule_t> rules; uma_pipe_t* pipe = nullptr;
  if (ru) { std::ifstream f(ru, std::ios::binary); uma_rule_t u{};   // 10 uint32 per rule, the fields of uma_rule_t
    static_assert(sizeof u == 40); while (f.read((char*)&u, sizeof u)) rules.push_back(u);
    uma_config_t c{}; c.mode = UMA_MODE_GPU_ZEROCOPY; c.words = ROW_WORDS; c.num_chunks = 3; c.snaps_per_chunk = std::getenv("SNAPS") ? std::atoi(std::getenv("SNAPS")) : 4096;
    c.num_rules = uint32_t(rules.size()); c.rules = rules.data(); pipe = uma_create(&c); if (!pipe) { std::fprintf(stderr, "uma_create failed\n"); return 2; } }
  const auto t0 = std::chrono::steady_clock::now(); uint64_t n = 0;
  while (!(top->exit_o & 1) && n < max && !ctx->gotFinish()) {
    tick(); RTC(!(n & 1)); n++;
    if (pipe) { rows_pack(r, uma_slot(pipe)); uma_commit(pipe); }
    if (rf) { rows_pack(r, row.data()); std::fwrite(row.data(), 4, ROW_WORDS, rf); }
  }
  if (pipe) uma_finish(pipe);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const uint32_t x = top->exit_o;
  std::printf("result,%s,%u,%llu,%.4f\n", !(x & 1) ? "timeout" : x >> 1 ? "fail" : "pass", x >> 1, (unsigned long long)n, sec);
  if (pipe) { uma_stats_t st; uma_get_stats(pipe, &st); const uma_rule_result_t* q = uma_rule_results(pipe); size_t bad = 0; uint64_t ff = UINT64_MAX;
    FILE* a = al ? std::fopen(al, "w") : nullptr; if (a) std::fprintf(a, "rule,hits,fails,first_fail\n");
    for (size_t i = 0; i < rules.size(); i++) if (q[i].fails) { bad++; if (q[i].first_fail < ff) ff = q[i].first_fail; if (a) std::fprintf(a, "%zu,%u,%u,%llu\n", i, q[i].hits, q[i].fails, (unsigned long long)q[i].first_fail); }
    if (a) std::fclose(a);
    if (const char* fo = std::getenv("FIRST")) { std::vector<uint32_t> v(2 * rules.size());
      for (size_t i = 0; i < rules.size(); i++) { v[i] = q[i].hits; v[rules.size() + i] = q[i].fails ? uint32_t(q[i].first_fail) : ~0u; }
      FILE* f = std::fopen(fo, "wb"); std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); }
    if (const char* to = std::getenv("TOG")) { FILE* f = std::fopen(to, "wb"); std::fwrite(uma_toggle_counts(pipe), 4, 32 * ROW_WORDS, f); std::fclose(f); } std::printf("rules,%zu,failed,%zu,first,%lld,stall_ms,%.2f,gpu_error,%u\n", rules.size(), bad, ff == UINT64_MAX ? -1LL : (long long)ff, st.stall_ns / 1e6, st.gpu_error); uma_destroy(pipe); }
  if (rf) std::fclose(rf);
  top->final(); std::fflush(nullptr); std::_Exit(0);
}
