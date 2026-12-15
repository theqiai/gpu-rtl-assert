#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// uma-rtl-verify Phase 3 workload (EXPERIMENT_SPEC.md, Experiment 2).
//
// A long, steady load on the four blocks the injected faults sit in:
//   * every warp of every core reads from a pool of `lines` cache lines that
//     are `stride` bytes apart. With the stride a multiple of each cache's way
//     size they share one set and one bank at every level, and with far more
//     lines than ways most reads miss: the L2 fills and evicts in one set, and
//     the clusters send reads to the same last-level-cache bank. Each core and
//     warp walks the pool from its own offset, so the caches cannot serve one
//     core's read from another's.
//   * after each pass every warp of every core meets at a global barrier. The
//     number of reads in a pass differs by core and rotates with the pass, so
//     the order in which cores arrive keeps changing.
//   * all warps stay active throughout, so each core's scheduler keeps
//     interleaving them.
#define GBAR_SYNC_ID 1

typedef struct {
  uint32_t num_warps;
  uint32_t iters;
  uint32_t lines;
  uint32_t reads;
  uint32_t stride_words;
  uint64_t buf_addr;   // uint32_t[lines * stride_words]
  uint64_t out_addr;   // uint32_t per (core, warp): checksum of what it read
} kernel_arg_t;

// Shared by the kernel and the host check.
static inline uint32_t stress_reads(const kernel_arg_t* a, uint32_t it, uint32_t cid) {
  return a->reads + (((it + cid) & 3) << 1);
}
static inline uint32_t stress_index(const kernel_arg_t* a, uint32_t it, uint32_t j, uint32_t cid, uint32_t wid) {
  return ((it * 5 + j + 11 * cid + 3 * wid) % a->lines) * a->stride_words + ((it + wid) & 7);
}

#endif // _COMMON_H_
