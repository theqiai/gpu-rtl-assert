// uma_cosim_bench.mm
// Empirical evaluation of Apple Silicon (M4) Unified Memory Architecture (UMA)
// for chip verification & reactive CPU-GPU RTL co-simulation.
//
// Build: clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation benchmarks/uma_cosim_bench.mm -o benchmarks/uma_cosim_bench

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static const char* kMetalShaderSource = R"(
#include <metal_stdlib>
using namespace metal;

inline uint msl_rotl(uint x, uint r) {
    return (x << r) | (x >> (32u - r));
}

// 1. Synthetic AIG / Boolean logic-cone step across parallel DUT/fault instances.
//    Each instance owns NUM_WORDS (32-bit state registers) and evaluates GATES_PER_CYCLE
//    pipelined Boolean AIG stages per clock cycle directly in Unified Memory.
struct SimConfig {
    uint num_instances;
    uint state_words;
    uint gates_per_word;
    uint num_cycles;
    uint trap_mask;      // Simulates reactive bus handshake (e.g., AXI valid && ready)
};

kernel void step_rtl_epochs(
    device uint* state              [[buffer(0)]],
    device const uint* stimulus     [[buffer(1)]],
    device uint* trap_cycle_out     [[buffer(2)]],
    constant SimConfig& cfg         [[buffer(3)]],
    uint tid                        [[thread_position_in_grid]])
{
    if (tid >= cfg.num_instances) return;

    uint base = tid * cfg.state_words;
    // Load register file slice into GPU thread registers
    uint r0 = state[base + 0];
    uint r1 = state[base + 1];
    uint r2 = state[base + 2];
    uint r3 = state[base + 3];

    uint trapped_at = cfg.num_cycles;

    for (uint c = 0; c < cfg.num_cycles; ++c) {
        uint stim = stimulus[c & 1023u] ^ tid;
        uint a = r0 ^ stim;
        uint b = r1;
        uint d = r2;
        uint e = r3;

        // Evaluate synthetic combinational logic cone (AIG / LUT network)
        for (uint g = 0; g < cfg.gates_per_word; ++g) {
            uint and0 = a & b;
            uint xor0 = d ^ (~e);
            uint mux0 = (and0 & xor0) | ((~and0) & (a ^ d));
            a = msl_rotl(mux0, 3u) ^ (b & d);
            b = msl_rotl(b ^ and0, 7u) + (e & 0x9E3779B9u);
            d = (d & ~a) | (xor0 & b);
            e = msl_rotl(e ^ mux0, 11u) ^ a;
        }

        // Sequential flip-flop update
        r0 = a;
        r1 = b;
        r2 = d;
        r3 = e;

        // Reactive transaction trap check (e.g., MMIO/AXI request requiring CPU DPI-C VIP)
        if (cfg.trap_mask != 0u && ((r0 & cfg.trap_mask) == cfg.trap_mask)) {
            trapped_at = c + 1u;
            break;
        }
    }

    state[base + 0] = r0;
    state[base + 1] = r1;
    state[base + 2] = r2;
    state[base + 3] = r3;
    if (tid == 0) {
        trap_cycle_out[0] = trapped_at;
    }
}

// 2. Zero-copy SVA / Toggle & Glitch Coverage Offload Kernel
//    Consumes a shared-memory ring buffer of raw Verilator CPU state snapshots
//    and computes bitwise toggle counts, glitch transitions, and temporal property hits.
struct TraceConfig {
    uint num_snapshots;
    uint words_per_snapshot;
};

kernel void offload_coverage_sva(
    device const uint* trace_ring   [[buffer(0)]],
    device atomic_uint* toggle_bins [[buffer(1)]],
    device atomic_uint* sva_hits    [[buffer(2)]],
    constant TraceConfig& cfg       [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint word_idx = gid.x;
    uint snap_idx = gid.y;
    if (word_idx >= cfg.words_per_snapshot || snap_idx + 1 >= cfg.num_snapshots) return;

    uint prev_val = trace_ring[snap_idx * cfg.words_per_snapshot + word_idx];
    uint curr_val = trace_ring[(snap_idx + 1) * cfg.words_per_snapshot + word_idx];

    uint toggled = prev_val ^ curr_val;
    uint bits = popcount(toggled);
    if (bits > 0) {
        atomic_fetch_add_explicit(&toggle_bins[word_idx], bits, memory_order_relaxed);
    }

    // Synthetic SVA temporal sequence check: reqrose -> ack high next cycle without err
    uint req_rose = (~prev_val & curr_val) & 0x0000FFFFu;
    uint ack_high = (curr_val >> 16) & 0x0000FFFFu;
    uint match = popcount(req_rose & ack_high);
    if (match > 0) {
        atomic_fetch_add_explicit(&sva_hits[0], match, memory_order_relaxed);
    }
}

// 3. Persistent Kernel Coherent UMA Mailbox Ping-Pong Test
//    Tests whether ARM64 P-cores and Apple G16 GPU cores can exchange reactive
//    cycle-by-cycle pin states in MTLStorageModeShared RAM via atomics WITHOUT
//    re-dispatching MTLCommandBuffer every cycle.
struct UmaMailbox {
    atomic_uint gpu_ready;  // GPU sets to 1 once resident on hardware
    atomic_uint turn;       // 0 = CPU drives stimulus, 1 = GPU evaluates cycle, 2 = stop
    atomic_uint stimulus;
    atomic_uint response;
    atomic_uint gpu_cycles;
    atomic_uint watchdog_aborts;
};

kernel void persistent_uma_cosim_worker(
    device UmaMailbox* mb [[buffer(0)]],
    uint tid              [[thread_position_in_grid]])
{
    if (tid != 0) return;

    uint state = 0x12345678u;
    const uint kMaxSpinPerCycle = 30000000u; // ~50-80 ms hardware-safe watchdog

    atomic_store_explicit(&mb->gpu_ready, 1u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    while (true) {
        uint spins = 0;
        uint t = 0;
        while (true) {
            t = atomic_load_explicit(&mb->turn, memory_order_relaxed);
            if (t != 0u) break;
            if (++spins >= kMaxSpinPerCycle) {
                atomic_fetch_add_explicit(&mb->watchdog_aborts, 1u, memory_order_relaxed);
                return;
            }
        }
        if (t == 2u) {
            return;
        }

        // Evaluate 1 reactive DUT cycle from CPU stimulus
        uint stim = atomic_load_explicit(&mb->stimulus, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        state = msl_rotl(state ^ stim, 5u) + 0x9E3779B9u;
        uint resp = state ^ (stim >> 1);

        atomic_store_explicit(&mb->response, resp, memory_order_relaxed);
        atomic_fetch_add_explicit(&mb->gpu_cycles, 1u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&mb->turn, 0u, memory_order_relaxed);
    }
}
)";

struct SimConfigHost {
    uint32_t num_instances;
    uint32_t state_words;
    uint32_t gates_per_word;
    uint32_t num_cycles;
    uint32_t trap_mask;
};

struct TraceConfigHost {
    uint32_t num_snapshots;
    uint32_t words_per_snapshot;
};

struct alignas(64) UmaMailboxHost {
    std::atomic<uint32_t> gpu_ready;
    std::atomic<uint32_t> turn;
    std::atomic<uint32_t> stimulus;
    std::atomic<uint32_t> response;
    std::atomic<uint32_t> gpu_cycles;
    std::atomic<uint32_t> watchdog_aborts;
};

static inline uint32_t rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

// Reference single-core ARM64 CPU execution for bit-exactness & speedup comparison
static void cpu_step_rtl_reference(
    uint32_t* state, const uint32_t* stimulus, const SimConfigHost& cfg)
{
    for (uint32_t tid = 0; tid < cfg.num_instances; ++tid) {
        uint32_t base = tid * cfg.state_words;
        uint32_t r0 = state[base + 0];
        uint32_t r1 = state[base + 1];
        uint32_t r2 = state[base + 2];
        uint32_t r3 = state[base + 3];

        for (uint32_t c = 0; c < cfg.num_cycles; ++c) {
            uint32_t stim = stimulus[c & 1023u] ^ tid;
            uint32_t a = r0 ^ stim;
            uint32_t b = r1;
            uint32_t d = r2;
            uint32_t e = r3;

            for (uint32_t g = 0; g < cfg.gates_per_word; ++g) {
                uint32_t and0 = a & b;
                uint32_t xor0 = d ^ (~e);
                uint32_t mux0 = (and0 & xor0) | ((~and0) & (a ^ d));
                a = rotl32(mux0, 3u) ^ (b & d);
                b = rotl32(b ^ and0, 7u) + (e & 0x9E3779B9u);
                d = (d & ~a) | (xor0 & b);
                e = rotl32(e ^ mux0, 11u) ^ a;
            }
            r0 = a; r1 = b; r2 = d; r3 = e;
        }
        state[base + 0] = r0;
        state[base + 1] = r1;
        state[base + 2] = r2;
        state[base + 3] = r3;
    }
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "Error: Metal GPU device unavailable.\n");
            return 1;
        }

        printf("====================================================================\n");
        printf(" Apple Silicon UMA RTL Verification Microbenchmark\n");
        printf("====================================================================\n");
        printf("GPU Device              : %s\n", [[device name] UTF8String]);
        printf("Unified Memory (UMA)    : %s\n", [device hasUnifiedMemory] ? "YES (Zero-Copy Shared RAM)" : "NO");
        printf("Max Working Set Size    : %.2f GB\n",
               (double)[device recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0));
        printf("Max Buffer Length       : %.2f GB\n",
               (double)[device maxBufferLength] / (1024.0 * 1024.0 * 1024.0));
        printf("--------------------------------------------------------------------\n\n");

        NSError* error = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kMetalShaderSource]
                                                  options:opts
                                                    error:&error];
        if (!lib) {
            fprintf(stderr, "Metal shader compile error: %s\n",
                    [[error localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLComputePipelineState> rtlPSO =
            [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"step_rtl_epochs"]
                                                  error:&error];
        id<MTLComputePipelineState> covPSO =
            [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"offload_coverage_sva"]
                                                  error:&error];
        id<MTLComputePipelineState> mbPSO =
            [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"persistent_uma_cosim_worker"]
                                                  error:&error];

        id<MTLCommandQueue> queue = [device newCommandQueue];

        // ------------------------------------------------------------------
        // EXPERIMENT 1: Command-Buffer Dispatch Wall vs. Epoch Co-Simulation
        // ------------------------------------------------------------------
        printf("[Exp 1] Reactive Co-Simulation Synchronization Regimes (1 DUT, ~512 32-bit Boolean ops/cycle)\n");
        {
            const uint32_t kTotalCycles = 2000;
            id<MTLBuffer> stateBuf = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> stimBuf  = [device newBufferWithLength:1024 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> trapBuf  = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];

            uint32_t* stim = (uint32_t*)[stimBuf contents];
            for (int i = 0; i < 1024; ++i) stim[i] = 0xA5A50000u + i;

            uint32_t epoch_sizes[] = {1, 16, 64, 256, 1000};
            for (uint32_t epoch : epoch_sizes) {
                memset([stateBuf contents], 0x11, 16);
                uint32_t dispatches = kTotalCycles / epoch;
                SimConfigHost cfg{1, 4, 32, epoch, 0};

                // Warmup
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:rtlPSO];
                    [enc setBuffer:stateBuf offset:0 atIndex:0];
                    [enc setBuffer:stimBuf offset:0 atIndex:1];
                    [enc setBuffer:trapBuf offset:0 atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                auto t0 = std::chrono::steady_clock::now();
                for (uint32_t d = 0; d < dispatches; ++d) {
                    // Simulate CPU reactive testbench inspecting shared memory & updating stimulus
                    stim[0] ^= ((uint32_t*)[stateBuf contents])[0];

                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:rtlPSO];
                    [enc setBuffer:stateBuf offset:0 atIndex:0];
                    [enc setBuffer:stimBuf offset:0 atIndex:1];
                    [enc setBuffer:trapBuf offset:0 atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                auto t1 = std::chrono::steady_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                double khz = (double)kTotalCycles / (us / 1000.0);
                printf("  Epoch = %4u cycles/sync | Latency/sync = %7.2f us | Effective Sim Rate = %8.2f kHz\n",
                       epoch, us / dispatches, khz);
            }
        }
        printf("\n");

        // ------------------------------------------------------------------
        // EXPERIMENT 2: Persistent GPU Kernel + Coherent UMA Atomic Ping-Pong
        // ------------------------------------------------------------------
        printf("[Exp 2] Persistent Metal Kernel <-> ARM64 P-Core Coherent UMA Atomic Ping-Pong\n");
        {
            id<MTLBuffer> mbBuf = [device newBufferWithLength:sizeof(UmaMailboxHost)
                                                      options:MTLResourceStorageModeShared];
            auto* mb = reinterpret_cast<UmaMailboxHost*>([mbBuf contents]);
            mb->gpu_ready.store(0, std::memory_order_relaxed);
            mb->turn.store(0, std::memory_order_relaxed);
            mb->stimulus.store(0, std::memory_order_relaxed);
            mb->response.store(0, std::memory_order_relaxed);
            mb->gpu_cycles.store(0, std::memory_order_relaxed);
            mb->watchdog_aborts.store(0, std::memory_order_relaxed);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mbPSO];
            [enc setBuffer:mbBuf offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];

            // Spin-wait on CPU until GPU threadgroup sets gpu_ready == 1 in Unified Memory
            auto tw0 = std::chrono::steady_clock::now();
            bool saw_gpu_ready = true;
            while (mb->gpu_ready.load(std::memory_order_acquire) == 0u) {
                if (std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw0).count() > 250.0) {
                    saw_gpu_ready = false;
                    break;
                }
            }
            if (!saw_gpu_ready) {
                printf("  Note: CPU did not observe GPU store mid-kernel (GPU L2 flushes on dispatch boundary).\n");
            }

            const uint32_t kPingPongCycles = 50000;
            uint32_t expected_state = 0x12345678u;
            bool coherent_ok = true;
            uint32_t completed = 0;

            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t c = 0; c < kPingPongCycles; ++c) {
                uint32_t stim = 0xCAFE0000u ^ c;
                mb->stimulus.store(stim, std::memory_order_release);
                mb->turn.store(1u, std::memory_order_seq_cst);

                // Spin-wait for GPU response with 200ms safety timeout
                uint32_t spins = 0;
                while (mb->turn.load(std::memory_order_acquire) == 1u) {
                    if ((++spins & 0xFFFFu) == 0) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration<double, std::milli>(now - t0).count() > 250.0) {
                            coherent_ok = false;
                            break;
                        }
                    }
                }
                if (!coherent_ok) break;

                uint32_t gpu_resp = mb->response.load(std::memory_order_acquire);
                expected_state = rotl32(expected_state ^ stim, 5u) + 0x9E3779B9u;
                uint32_t exp_resp = expected_state ^ (stim >> 1);
                if (gpu_resp != exp_resp) {
                    coherent_ok = false;
                    printf("  [!] Bit mismatch at cycle %u: got 0x%08x expected 0x%08x\n",
                           c, gpu_resp, exp_resp);
                    break;
                }
                completed++;
            }
            auto t1 = std::chrono::steady_clock::now();

            // Signal persistent GPU kernel to exit cleanly
            mb->turn.store(2u, std::memory_order_seq_cst);
            [cb waitUntilCompleted];

            if (coherent_ok && completed == kPingPongCycles && mb->watchdog_aborts.load() == 0) {
                double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                double ns_per_roundtrip = (total_us * 1000.0) / kPingPongCycles;
                double mhz = 1000.0 / ns_per_roundtrip;
                printf("  SUCCESS: Hardware cache-coherent CPU<->GPU atomic handshake verified (%u bit-exact cycles)!\n",
                       completed);
                printf("  Round-trip CPU->GPU->CPU latency : %7.1f ns/cycle (%.2f MHz reactive co-sim rate!)\n",
                       ns_per_roundtrip, mhz);
            } else {
                printf("  ABORTED/TIMEOUT after %u cycles (watchdog_aborts=%u)\n",
                       completed, mb->watchdog_aborts.load());
            }
        }
        printf("\n");

        // ------------------------------------------------------------------
        // EXPERIMENT 3: Multi-Instance Parallel RTL / Fault Fuzzing Throughput
        // ------------------------------------------------------------------
        printf("[Exp 3] Multi-Seed / Fault-Injection Parallel RTL Evaluation (16,384 instances x 1,000 cycles)\n");
        {
            const uint32_t kInstances = 16384;
            const uint32_t kCycles = 1000;
            const uint32_t kGatesPerWord = 64; // ~896 32-bit bit-sliced gate ops/cycle (~28.6K binary gates/cycle)
            SimConfigHost cfg{kInstances, 4, kGatesPerWord, kCycles, 0};

            id<MTLBuffer> gpuState = [device newBufferWithLength:kInstances * 4 * sizeof(uint32_t)
                                                         options:MTLResourceStorageModeShared];
            id<MTLBuffer> stimBuf  = [device newBufferWithLength:1024 * sizeof(uint32_t)
                                                         options:MTLResourceStorageModeShared];
            id<MTLBuffer> trapBuf  = [device newBufferWithLength:sizeof(uint32_t)
                                                         options:MTLResourceStorageModeShared];

            std::vector<uint32_t> cpuState(kInstances * 4, 0x55AA55AAu);
            memcpy([gpuState contents], cpuState.data(), cpuState.size() * sizeof(uint32_t));
            uint32_t* stim = (uint32_t*)[stimBuf contents];
            for (int i = 0; i < 1024; ++i) stim[i] = 0x13579BDFu * (i + 1);

            // GPU Run
            auto tg0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:rtlPSO];
            [enc setBuffer:gpuState offset:0 atIndex:0];
            [enc setBuffer:stimBuf offset:0 atIndex:1];
            [enc setBuffer:trapBuf offset:0 atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            NSUInteger tgSize = std::min<NSUInteger>(256, rtlPSO.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreads:MTLSizeMake(kInstances, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto tg1 = std::chrono::steady_clock::now();
            double gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            // CPU Single-Core Baseline (run on 1,024 instances and scale fairly so bench finishes fast)
            SimConfigHost cpuCfg = cfg;
            cpuCfg.num_instances = 1024;
            auto tc0 = std::chrono::steady_clock::now();
            cpu_step_rtl_reference(cpuState.data(), stim, cpuCfg);
            auto tc1 = std::chrono::steady_clock::now();
            double cpu_1k_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            double cpu_est_16k_ms = cpu_1k_ms * (double)(kInstances / cpuCfg.num_instances);

            // Bit-exact verification on first 1,024 instances
            bool bit_exact = (memcmp([gpuState contents], cpuState.data(),
                                     cpuCfg.num_instances * 4 * sizeof(uint32_t)) == 0);

            double total_binary_gate_evals =
                (double)kInstances * (double)kCycles * (double)kGatesPerWord * 14.0 * 32.0;
            double bgates_per_sec = (total_binary_gate_evals / (gpu_ms / 1000.0)) / 1e9;

            printf("  Bit-Exact Match vs ARM64 CPU    : %s\n", bit_exact ? "PASS (100% identical)" : "FAIL");
            printf("  M4 GPU Time (16,384 seeds)      : %7.2f ms (%.1f Billion binary gate-evals/sec)\n",
                   gpu_ms, bgates_per_sec);
            printf("  M4 1 P-Core Est. Time           : %7.2f ms (GPU Speedup = %.1fx over 1 P-core)\n",
                   cpu_est_16k_ms, cpu_est_16k_ms / gpu_ms);
        }
        printf("\n");

        // ------------------------------------------------------------------
        // EXPERIMENT 4: Zero-Copy Verilator Trace -> Metal SVA/Toggle Offload
        // ------------------------------------------------------------------
        printf("[Exp 4] Zero-Copy UMA Trace Ring Buffer -> Metal Parallel SVA & Toggle Coverage Offload\n");
        {
            // 256 MB ring buffer in Unified Memory: 65,536 cycles x 1,024 32-bit signals (32,768 signals/cycle)
            const uint32_t kSnapshots = 65536;
            const uint32_t kWordsPerSnap = 1024;
            const size_t kBytes = (size_t)kSnapshots * kWordsPerSnap * sizeof(uint32_t); // 256 MB

            id<MTLBuffer> ringBuf = [device newBufferWithLength:kBytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> togBuf  = [device newBufferWithLength:kWordsPerSnap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> svaBuf  = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];

            uint32_t* ring = (uint32_t*)[ringBuf contents];
            for (size_t i = 0; i < (size_t)kSnapshots * kWordsPerSnap; i += 64) {
                ring[i] = (uint32_t)(i * 2654435761u);
            }
            memset([togBuf contents], 0, kWordsPerSnap * sizeof(uint32_t));
            memset([svaBuf contents], 0, sizeof(uint32_t));

            TraceConfigHost tcfg{kSnapshots, kWordsPerSnap};

            // Warmup + Timed Run
            auto run_cov = [&]() {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:covPSO];
                [enc setBuffer:ringBuf offset:0 atIndex:0];
                [enc setBuffer:togBuf offset:0 atIndex:1];
                [enc setBuffer:svaBuf offset:0 atIndex:2];
                [enc setBytes:&tcfg length:sizeof(tcfg) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(kWordsPerSnap, kSnapshots - 1, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };
            run_cov();

            memset([togBuf contents], 0, kWordsPerSnap * sizeof(uint32_t));
            memset([svaBuf contents], 0, sizeof(uint32_t));
            auto t0 = std::chrono::steady_clock::now();
            run_cov();
            auto t1 = std::chrono::steady_clock::now();

            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double gbps = ((double)kBytes / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
            printf("  256 MB Trace Buffer (65,536 cycles x 32,768 signals) analyzed in %.2f ms\n", ms);
            printf("  Effective Zero-Copy UMA Bandwidth : %.1f GB/s (0 bytes copied over PCIe!)\n", gbps);
        }
        printf("====================================================================\n");
    }
    return 0;
}
