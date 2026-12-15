// Smallest use of UMA-VerifyPipe: a toy "design" with a request bit and an
// acknowledge bit, one rule checked on the GPU, one dropped acknowledge.
//
//   make example
#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "uma_verify_pipe.h"

int main() {
  // Row layout: word 0, bit 0 = req, bit 1 = ack.
  uma_rule_t rule;
  std::memset(&rule, 0, sizeof rule);
  rule.kind   = UMA_RULE_RESPONSE;  // every req is followed by an ack ...
  rule.a_word = 0; rule.a_mask = 1u << 0;
  rule.b_word = 0; rule.b_mask = 1u << 1;
  rule.window = 4;                  // ... within 4 cycles

  uma_config_t cfg;
  std::memset(&cfg, 0, sizeof cfg);
  cfg.mode            = UMA_MODE_GPU_ZEROCOPY;
  cfg.words           = 1;          // 32-bit words captured per cycle
  cfg.snaps_per_chunk = 16384;
  cfg.num_chunks      = 3;
  cfg.num_rules       = 1;
  cfg.rules           = &rule;

  uma_pipe_t* pipe = uma_create(&cfg);
  if (!pipe) { std::fprintf(stderr, "uma_create failed (is Metal available?)\n"); return 1; }

  const uint64_t cycles = 100000, dropped = 50000;
  for (uint64_t g = 0; g < cycles; ++g) {
    bool req = g % 8 == 0;
    bool ack = g % 8 == 2 && g - 2 != dropped;   // the ack for one request is lost
    uma_slot(pipe)[0] = (req ? 1u : 0u) | (ack ? 2u : 0u);
    uma_commit(pipe);               // hands a full chunk to the GPU, does not wait
  }
  uma_finish(pipe);                 // flush the last chunk and wait for the GPU

  const uma_rule_result_t* r = uma_rule_results(pipe);
  std::printf("requests checked: %u\nfailures: %u\n", r->hits, r->fails);
  if (r->fails) std::printf("first failure reported at cycle %" PRIu64
                            " (request at cycle %" PRIu64 ")\n", r->first_fail, r->first_fail - rule.window);
  bool ok = r->fails == 1 && r->first_fail == dropped + rule.window;
  uma_destroy(pipe);
  return ok ? 0 : 1;
}
