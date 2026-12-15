#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

const char* kernel_file = "kernel.vxbin";
uint32_t iters = 64;
uint32_t lines = 64;
uint32_t reads = 16;
uint32_t stride_kb = 256;

vx_device_h device = nullptr;
vx_buffer_h buf_buffer = nullptr;
vx_buffer_h out_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-n iterations] [-l lines in the pool] [-r reads per pass] [-s stride in KB] [-h: help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:n:l:r:s:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'n': iters = atoi(optarg); break;
    case 'l': lines = atoi(optarg); break;
    case 'r': reads = atoi(optarg); break;
    case 's': stride_kb = atoi(optarg); break;
    case 'h': show_usage(); exit(0); break;
    default:  show_usage(); exit(-1);
    }
  }
  if (iters < 1 || lines < 1 || reads < 1 || stride_kb < 1) {
    show_usage();
    exit(-1);
  }
}

void cleanup() {
  if (device) {
    if (buf_buffer) vx_buffer_release(buf_buffer);
    if (out_buffer) vx_buffer_release(out_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  kernel_arg.num_warps    = static_cast<uint32_t>(num_warps);
  kernel_arg.iters        = iters;
  kernel_arg.lines        = lines;
  kernel_arg.reads        = reads;
  kernel_arg.stride_words = stride_kb * 1024 / sizeof(uint32_t);

  uint32_t num_groups = static_cast<uint32_t>(num_cores * num_warps);
  uint32_t buf_words  = lines * kernel_arg.stride_words;
  uint32_t buf_size   = buf_words * sizeof(uint32_t);
  uint32_t out_size   = num_groups * sizeof(uint32_t);

  std::cout << "num_cores=" << num_cores << ", num_warps=" << num_warps
            << ", num_threads=" << num_threads << std::endl;
  std::cout << "iters=" << iters << ", lines=" << lines << ", reads=" << reads
            << ", stride=" << stride_kb << "KB" << std::endl;

  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &buf_buffer));
  RT_CHECK(vx_buffer_address(buf_buffer, &kernel_arg.buf_addr));
  RT_CHECK(vx_buffer_create(device, out_size, VX_MEM_READ_WRITE, &out_buffer));
  RT_CHECK(vx_buffer_address(out_buffer, &kernel_arg.out_addr));

  std::vector<uint32_t> h_buf(buf_words);
  for (uint32_t i = 0; i < buf_words; ++i) {
    h_buf[i] = i * 2654435761u + 12345u;
  }
  std::vector<uint32_t> h_out(num_groups, 0xdeadbeef);

  std::cout << "upload source buffer" << std::endl;
  RT_CHECK(vx_enqueue_write(queue, buf_buffer, 0, h_buf.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, out_buffer, 0, h_out.data(), out_size, 0, nullptr, nullptr));

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "start device" << std::endl;
  vx_event_h launch_ev = nullptr;
  {
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &kernel_arg;
    li.args_size    = sizeof(kernel_arg);
    li.ndim         = 1;
    li.grid_dim[0]  = num_groups;
    li.block_dim[0] = static_cast<uint32_t>(num_threads);
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
  }

  std::cout << "download results" << std::endl;
  vx_event_h read_ev = nullptr;
  RT_CHECK(vx_enqueue_read(queue, h_out.data(), out_buffer, 0, out_size, 1, &launch_ev, &read_ev));

  std::cout << "wait for completion" << std::endl;
  RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  std::cout << "verify result" << std::endl;
  int errors = 0;
  for (uint32_t cid = 0; cid < num_cores; ++cid) {
    for (uint32_t wid = 0; wid < num_warps; ++wid) {
      uint32_t acc = 0;
      for (uint32_t it = 0; it < iters; ++it) {
        uint32_t n = stress_reads(&kernel_arg, it, cid);
        for (uint32_t j = 0; j < n; ++j) {
          acc = acc * 31 + h_buf[stress_index(&kernel_arg, it, j, cid, wid)];
        }
      }
      uint32_t got = h_out[cid * num_warps + wid];
      if (got != acc) {
        if (errors < 16) {
          printf("*** error: core %u warp %u: expected=0x%08x, actual=0x%08x\n", cid, wid, acc, got);
        }
        ++errors;
      }
    }
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
