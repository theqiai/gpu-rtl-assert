#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  vortex::gbarrier sync(GBAR_SYNC_ID);

  auto buf = reinterpret_cast<const uint32_t*>(arg->buf_addr);
  auto out = reinterpret_cast<uint32_t*>(arg->out_addr);

  uint32_t cid = vx_core_id();
  uint32_t wid = vx_warp_id();
  uint32_t tid = vx_thread_id();

  uint32_t acc = 0;
  for (uint32_t it = 0; it < arg->iters; ++it) {
    uint32_t reads = stress_reads(arg, it, cid);
    for (uint32_t j = 0; j < reads; ++j) {
      acc = acc * 31 + buf[stress_index(arg, it, j, cid, wid)];
    }
    sync.arrive_and_wait();
  }

  if (tid == 0) {
    out[cid * arg->num_warps + wid] = acc;
  }
}
