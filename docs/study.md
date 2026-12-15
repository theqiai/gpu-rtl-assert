# Lab record: GPU rule checking for RTL simulation on Apple M4 unified memory

> This is the full, chronological record of the study behind [gpu-rtl-assert](../README.md): every experiment, table and caveat, including early plans (Section 3) that were written before any measurement. Commands in Section 10 are run from the repository root. For a short account see the [technical report](../paper/gpu-rtl-assert.pdf).

Empirical testbed and research roadmap for **GPU-accelerated chip verification on Apple Silicon Unified Memory Architecture (UMA)**, tailored to this workstation and existing local RTL designs (`../tiny-gpu`, `../noc_soc`, `../vortex`).

<p align="center">
  <img src="../assets/uma_verify_pipe_3d.jpg" alt="Apple M4 Unified Memory Architecture — UMA-VerifyPipe 3D Visualization" width="100%">
</p>
<p align="center">
  <em><strong>UMA-VerifyPipe Architecture on Apple M4:</strong> 4 ARM64 P-cores stream per-cycle <code>Verilator</code> RTL snapshots straight into a triple-buffered <code>MTLResourceStorageModeShared</code> ring (with a 16-cycle overlap header and SLC / <code>MTLSharedEvent</code> coherence, zero PCIe copy), while the 10-core G16 Metal GPU sweeps chunks asynchronously at 78.7 GB/s for bit-exact SAIF toggles and 32K SVA rules, and 6 E-cores compress flagged failure windows with <code>zstd</code>.</em>
</p>

---

## 1. Host Hardware & Toolchain Profile (Measured)

| Resource | Specification on This Mac mini | Verification Implication |
| :--- | :--- | :--- |
| **SoC** | Apple M4 (`AGXAcceleratorG16G`) | ARMv9.2-A CPU + G16 Metal 3/4 GPU on shared fabric |
| **CPU Cores** | 10 cores (**4 Performance + 6 Efficiency**) | 4 P-cores excel at high-IPC `Verilator` execution; 6 E-cores free for async I/O & trace compression |
| **Unified Memory** | **24.0 GB** (~120 GB/s fabric) | Zero PCIe bus bottleneck between C++/Python testbenches and GPU buffers |
| **Metal Max Working Set** | **17.76 GB** (`recommendedMaxWorkingSetSize`) | Fits massive multi-seed state arrays & multi-GB trace ring buffers in GPU-visible RAM |
| **Metal Max Single Buffer** | **13.32 GB** (`maxBufferLength`, `StorageModeShared`) | Single contiguous zero-copy `uint32_t*` state/waveform buffer shared by CPU & GPU |
| **Installed Simulators** | `Verilator 5.054`, `iverilog`, `clang++` (Metal), `zstd`/`lz4` | Ready for C++20 + Objective-C++/Metal co-simulation out of the box |

---

## 2. Empirical Baseline Findings (`make run`)

Run `./benchmarks/uma_cosim_bench` (built via `make`) to reproduce four foundational measurements on this M4:

### Finding A — The Command-Buffer Dispatch Wall (`Exp 1`)
* **1-cycle/dispatch synchronous co-sim:** `~155–161 us` per `MTLCommandBuffer` round-trip (`~6.4 kHz` effective clock).
* **256–1000 cycle transaction epochs:** Amortizes dispatch overhead up to `~715–829 kHz` even for a single tiny thread.
* **Takeaway:** Never dispatch a Metal kernel per clock cycle for a single DUT. Synchronize at **transaction boundaries** (e.g., AXI/MMIO/JTAG events) or run **multi-cycle epochs**.

### Finding B — Mid-Kernel Cache Coherence Reality Check (`Exp 2`)
* **Critical architectural discovery:** Even in `MTLResourceStorageModeShared` with `thread_scope_device` fences, **Apple M4's G16 GPU L2 cache does NOT hardware-snoop ARM64 P-core atomic stores mid-kernel**. Coherence between CPU and GPU is enforced by Apple's System Level Cache (SLC) at **Metal command-buffer / `MTLSharedEvent` boundaries**, not inside an infinite spin-loop shader.
* **Takeaway:** Do *not* design persistent spin-polling CPU↔GPU mailbox kernels on Metal (unlike Grace Hopper NVLink-C2C system-scope atomics). Instead, use **double-buffered UMA ring buffers** synchronized asynchronously via `MTLSharedEvent` or batched transaction traps!

### Finding C — Massive Parallel RTL / Fault-Seed Evaluation (`Exp 3`)
* Simulating **16,384 parallel RTL/fault instances × 1,000 cycles** (bit-sliced Boolean AIG cones, 100% bit-exact against ARM64 CPU):
  * **M4 GPU:** `12.29 ms` (**~38.2 Trillion binary gate-evals/sec**)
  * **M4 1 P-Core:** `2,278.59 ms` (**`185.5x` GPU speedup over 1 P-core**, or ~`46x` over all 4 P-cores)

### Finding D — Zero-Copy Trace Ring Buffer -> GPU Coverage & SVA Offload (`Exp 4`)
* Scanning a **256 MB `StorageModeShared` ring buffer** (`65,536 cycles × 32,768 signals`) for bitwise signal toggles + temporal SVA sequence hits:
  * **M4 GPU:** `3.18 ms` (**`78.7 GB/s` effective zero-copy throughput**, 0 bytes copied over PCIe).

---

## 3. What Is (and Isn't) Worth Doing on This 24 GB M4 Mac mini

### What NOT to Do
1. **Don't compete with H100/RTX 4090 on single-instance 500M-gate datacenter netlists (`NVlabs/GEM` style):** A 10-core M4 GPU (~120 GB/s) cannot out-bandwidth a 3.3 TB/s H100 on one giant monolithic netlist, and 17.76 GB working set targets medium SoCs (10K–5M gates), not full reticle GPUs.
2. **Don't do 1-cycle-per-kernel CPU↔GPU ping-pong:** As `Exp 1` and `Exp 2` prove, Metal synchronizes CPU/GPU coherence at command/event boundaries (~155 us).

---

### Top 3 High-Value Research Projects Worth Building Here

#### Project 1 (Most Practical + Publishable): Zero-Copy Heterogeneous `Verilator` Co-Processor (`UMA-VerifyPipe`)
* **The Problem:** `Verilator 5.054` runs RTL very fast on M4's 4 P-cores—until you enable **FST/VCD waveform tracing, toggle/functional cross-coverage, SVA temporal assertions, or gate-level glitch power estimation**, which slows Verilator down by **4x–12x** and pollutes P-core L2 cache.
* **The M4 UMA Solution:**
  1. **4 P-Cores:** Run `Verilator` (`--threads 2` or `4`) stripped of tracing/coverage overhead. At the end of each cycle, write raw flat `VlWide`/signal state words straight into a **4 GB double-buffered `MTLResourceStorageModeShared` ring buffer** (~1 `memcpy` into SLC).
  2. **M4 10-Core GPU (Async via `MTLSharedEvent`):** As each 64K-cycle ring chunk fills, Metal compute shaders sweep it at **~78 GB/s (`3.2 ms` per 256 MB)** to evaluate thousands of compiled SVA automata, toggle/cross-coverage histograms, and XOR delta bitmasks.
  3. **6 E-Cores:** Run `zstd`/`lz4` compression *only* on GPU-flagged delta windows or assertion-failure windows (`+-10,000` cycles around bug triggers).
* **Immediate Local Target:** Benchmark directly on `../vortex` (RISC-V SIMT GPGPU) and `../noc_soc` with `Verilator 5.054`!

#### Project 2 (High Algorithmic Novelty): Bit-Sliced GPU RTL Fuzzing & ISO-26262 Fault Campaign Engine
* **The Problem:** Functional safety (ISO 26262 stuck-at / transient fault grading) and constrained-random architectural fuzzing require running **10,000+ slightly perturbed runs** of a 10K–500K gate IP block (`../tiny-gpu`, `../noc_soc` routers, RISC-V cores).
* **The M4 UMA Solution:**
  * Compile Yosys/Verilator flattened combinational logic cones into **thread-per-seed (or 32-way bit-sliced per thread = 524,288 concurrent faults!)** Metal kernels (`Exp 3` showed **`185x` speedup** over an M4 P-core).
  * Keep golden architectural state checkpoints from a single CPU `Verilator` run in `StorageModeShared` RAM; fork **16,384 GPU fault-injection threads** from any checkpoint cycle with **zero host-to-device copy**, and immediately inspect diverging seeds in C++ on the CPU.

#### Project 3 (Co-Simulation Research): Transaction-Trapping Metal RTL Simulator (`Epoch-CoSim`)
* **The Problem:** Existing GPU RTL simulators (`GEM`, `RTLflow`) are non-reactive ("waveform-in, waveform-out").
* **The M4 UMA Solution:**
  * Run the DUT + lightweight bus/memory BFMs on Metal for `K`-cycle epochs (`K = 256..4096`), using an **in-shader transaction trap** (`trap_mask` in `Exp 1`, e.g., host MMIO/UART/JTAG/PCIe TLP request) to exit early *only* when higher-level C++/Python (`cocotb`/UVM-DPI) software needs to respond.
  * Because all simulated SRAM/DRAM (`up to 13.3 GB` single shared buffer!) lives in Unified Memory, the CPU testbench reads/modifies guest DRAM (e.g., loading ELF binaries or checking framebuffers for `../tiny-gpu` or `../vortex`) via raw C++ pointers with **zero DMA latency**.

---

## 4. Phase 0 Status: Vortex `rtlsim` Native on macOS arm64 (Done)

`EXPERIMENT_SPEC.md` Phase 0 exit criterion is met: all three SoC scales pass the `sgemm` self-check under `Arm C0` (bare Verilator, no VCD/SAIF). One fresh process per scale, default 64x64 problem, single-threaded Verilated model (`results/phase0_baseline.csv`):

| Scale | Vortex `CONFIGS` | Result | Cycles | Wall | Speed | Model build |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `S1` 1 core | `-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1` | PASSED | 801,213 | 1,310 ms | 611.6 kHz | 7 s |
| `S2` 4 cores + L2 | `-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE` | PASSED | 201,305 | 2,836 ms | 71.0 kHz | 17 s |
| `S3` 16 cores + L2/L3 | `-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE` | PASSED | 52,291 | 8,409 ms | 6.2 kHz | 60 s |

These are single runs to prove the build, not measurements: wall time includes device setup and there is no blocking or replication yet.

**What it took (Vortex `7b67f0210`, Verilator 5.054, Apple clang 21):**

* `patches/vortex-macos-arm64.patch` — Darwin branches in `configure`, `config.mk.in` and the rtlsim, runtime, test and third-party Makefiles (Mach-O link flags, `@rpath` library lookup, clang-only warning set), a small `<elf.h>` for the image loader, and two source fixes (`__unused` clash with `<sys/cdefs.h>`, SoftFloat thread-local linkage).
* `patches/ramulator-apple-clang.patch` — one missing `template` keyword in the Ramulator submodule.
* `scripts/vortex_toolchain_macos.sh` — Vortex's kernel toolchain (its LLVM fork + RISC-V gcc) is published for Linux x86-64 only. The script keeps it in a `linux/amd64` container and installs same-path shims, so `make` runs natively and only compiler/binutils calls cross into the container. The simulator itself is 100% native arm64.
* `scripts/phase0_baseline.sh` — builds each scale in its own Vortex build tree and runs the check above.

**Two things found along the way that change later phases:**

1. The scale flags as first written (`-DNUM_CORES=4`, `-DL2_ENABLE`) are silently ignored by this Vortex revision; every "scale" built the default 1-core design. The spec and `schedules/rcbd_run_schedule.csv` now use the `VX_CFG_`-prefixed names (run order and seed unchanged).
2. Default `sgemm` is far too short for Phases 1-3: `S3` finishes in 52K cycles, about three 16,384-cycle ring chunks, and the flight-recorder bugs arm after cycle 2,000,000. Workload sizes have to be raised before timing runs.

## 5. Phase 1 Status: Zero-Copy Ring-Buffer Library and Bit-Exactness Gate (Done)

`libuma_verify.a` (`include/uma_verify_pipe.h`, `src/uma_verify_pipe.mm`) is built and hooked into Vortex's `Processor::Impl::tick()`. The Phase 1 exit criterion is met at all three scales and for both GPU arms (`results/phase1_bit_exactness.csv`, `scripts/phase1_gate.sh`):

| Scale | Row size | Signals in the row | Cycles captured | Chunks | Toggle mismatches | Rule mismatches (of 4,096) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | 1 KB | 955 | 801,541 | 49 | 0 | 0 |
| `S2` | 4 KB | 3,849 | 210,666 | 13 | 0 | 0 |
| `S3` | 16 KB | 15,172 | 127,058 | 8 | 0 | 0 |

The same numbers hold for `T1` (zero-copy) and `C3` (copy ablation). "Mismatches" compares, per run, every per-bit toggle counter and every rule's hits, fails and first failing cycle between the Metal kernels and a streaming CPU reference fed the same rows.

**How it is built**

* **Ring:** 3 chunks of 16,384 rows in `MTLResourceStorageModeShared`, each preceded by a 16-row header copied from the tail of the previous chunk. A full chunk is committed asynchronously; the simulator blocks only if the chunk it wants next is still on the GPU, and that time is reported as `gpu_wait_stall_ms`.
* **Probes:** `scripts/gen_probes.py` reads the Verilated root class after Verilation and emits `uma_probe_pack()`. The row is a packed image of design state: members that are adjacent in the model are copied with one `memcpy` and keep their native size, so a 32-bit word of the row carries up to four narrow signals. Narrow members (control state) are taken first, and the kind that does not fit the budget is shared round-robin across cores; at the row widths used, the row is 1-byte control state only. Each copied span is `static_assert`ed to be contiguous in the model. No RTL is changed and no signal is forced public, so `C0` and `T1` simulate the same model. `C0` is built without the hook; `T1`, `C3` and the CPU reference share one binary and are selected with `UMA_MODE=gpu|copy|cpu`.
* **Toggle kernel:** one thread per (probe word, 64-row segment), bit-sliced carry-save counters, partial counts combined with atomic adds.
* **Rule kernels:** two passes. The first turns every distinct term a rule refers to into a bitstream, sweeping the ring in memory order; the second evaluates each rule 32 cycles at a time on two bitstreams. Rules are bounded-response, stability or mutual-exclusion with a window of up to 15 cycles.
* **Rules:** synthetic and seeded, generated over live signal fields. They exercise the evaluator; the four meaningful SoC assertions belong to Phase 3.

**How it is checked**

* `make test` drives all three evaluators (CPU reference, zero-copy, copy) through shapes chosen around chunk boundaries and compares each against a brute-force oracle that shares no code with the library. A deliberately corrupted input must be detected, and the GPU tuning parameters must not change any result. 38/38 cases pass.
* The gate then repeats the GPU-vs-CPU comparison on real Vortex signal traffic.
* Not done: comparing against Verilator's own `SAIF=1` output. The spec allows either that or a CPU XOR reference; SAIF also counts half-cycle activity, so it needs a per-signal analysis rather than an equality check.

**Row width and cost (4,096 rules, whole-process wall time; a first look, not the Phase 2 measurement)**

Overhead grows with the bytes captured per cycle, so the row was cut 4x from the first draft of the spec (4/16/64 KB) to 1/4/16 KB. `T1` against `C0`, median wall time:

| Row width relative to the first draft | `S1` | `S2` | `S3` |
| :--- | ---: | ---: | ---: |
| 1x (4 / 16 / 64 KB) | +20% | +9% | +9% to +13% |
| 1/2 | +15% | +5% | +10% |
| **1/4 (1 / 4 / 16 KB), now the default** | **+9% to +12%** | **+2% to +4%** | **+3%** |
| 1/8 | +12% | +3% | +1% |

`S1`, `S2` and the two narrowest `S3` rows are 5 runs per arm with the arms interleaved; the two widest `S3` rows are 3 runs, not interleaved, on a machine with other applications running, and are correspondingly rougher. Ranges are two separate sessions.

At the default width (5 interleaved runs, median):

| Scale | `C0` | hook off | `T1` | `T1` vs `C0` | `C3` | Row packing | Blocked on GPU | GPU time per chunk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | 1.39 s | 1.45 s | 1.52 s | +9% | 1.73 s | 30 ms | 0 ms | 1 ms |
| `S2` | 3.06 s | 3.01 s | 3.13 s | +2% | 3.15 s | 57 ms | 0 ms | 3 ms |
| `S3` | 8.51 s | 8.64 s | 8.80 s | +3% | 8.97 s | 106 ms | 0 ms | 10 ms |

"Hook off" is the `T1` binary run with `UMA_MODE=off`. GPU time per chunk is from `make kernel-bench`, which times the kernels alone; at 32,768 rules it is 3, 6 and 14 ms, so the full rule sweep fits inside the time the simulator needs to fill a chunk. Before the kernels were restructured (one thread per column, rules reading the ring directly) the same figures were 83-127 ms at 4,096 rules and 464-861 ms at 32,768, and `S1` spent most of its run blocked on the GPU.

What this leaves open for Phase 2:

1. **`S2` and `S3` are now under H1's 5%, with little to spare at `S3`** (the fastest-run comparison there is +4.7%). The price is coverage: 15,172 control signals at `S3` instead of 39,459 signals including data buses.
2. **At `S1` most of the gap to `C0` is not capture.** The hook-enabled binary with capture off is 4-8% slower than the `C0` binary, and `T1` is only about 5% slower than that. The slowdown appears whenever the UMA library is actually linked into the simulator library. It is not the per-cycle call (removing it changes nothing), not stack or code position (padding either changes nothing), not the hook object's place in `Processor::Impl`, and not the Metal or Foundation frameworks being loaded. The mechanism is not found. It is about 100 ns per cycle, so it is under 1% at `S2` and invisible at `S3`. Phase 2 should run `UMA_MODE=off` as an extra control.
3. **With narrow rows the copy ablation barely differs from zero-copy** (`S2`: 3.15 s vs 3.13 s; `S3`: 8.97 s vs 8.80 s). At 64 KB/cycle `C3` was about 10% slower than `T1` at `S3`. The zero-copy advantage scales with the bytes moved, so narrowing the row to meet H1 also shrinks the effect the `C3` arm is there to show.
4. **One data-path signal was not reproducible from run to run** at the original 64 KB width: six bits of core 0's `writeback_data[0]` at `S3` toggled a different number of times in two runs of the same workload. It is not in the narrower row, where the `T1` and `C3` gate runs agree on every count, but any later cross-run comparison that includes data-path signals cannot assume they repeat. The cause is not investigated.
5. The `sgemm` "Elapsed" figure excludes the final drain of the ring; the tables above and Phase 2 time the whole process.

## 6. Phase 2 Status: Experiment 1 Throughput & Scaling Matrix (Done)

All 360 timed runs passed their workload self-check with the expected cycle count: 270 for Experiment 1A (`results/exp1_throughput.csv`) and 90 for Sub-Experiment 1B (`results/exp1b_sva_sweep.csv`). Per-cell medians and ratios are in `results/exp1_summary.csv` and `results/exp1b_summary.csv`; `scripts/phase2_summarize.py` regenerates them and the tables below.

**Outcome against the hypotheses**

| Hypothesis | Result | Evidence |
| :--- | :--- | :--- |
| H1, `T1` within 5% of `C0` on the 16-core SoC | Met at `S3`; at `S2` the estimate is under 5% but its interval is not; not met at `S1` | `T1` vs `C0`: `S3` +3.2% [+2.3%, +4.0%], `S2` +4.2% [+2.1%, +6.4%], `S1` +11.7% [+10.9%, +12.5%] |
| H1, CPU arms 4x-15x slower | Met for `C1` at every scale; `C2` is at the 4x edge at `S2` and below it at `S3` | `C1` 13.5x / 7.0x / 5.7x, `C2` 12.4x / 4.0x / 3.7x (`S1` / `S2` / `S3`) |
| H2, copy ablation significantly slower, with CPU stalls | Not supported at this row width | `C3` vs `T1` is about +1% and only clears zero at `S3`; neither arm ever blocks on the GPU |
| H3, `T1` flat from 64 to 32,768 rules while the CPU loop slows linearly | Met | `T1` stays within 0.2% of its 0-rule time; the CPU loop is 2.2x slower at 32,768 rules |

Brackets are 95% confidence intervals on the ratio of wall times, paired within a block; pooled figures treat workload as a fixed factor. No correction for multiple comparisons is applied; the blocked ANOVA / Friedman tests are Phase 5.

**Experiment 1A: wall time against bare Verilator (`C0`), three workloads pooled, 15 pairs per cell**

| Scale | Hook off | `T1` | `C3` | `C1` (SAIF) | `C2` (VCD + CPU rules) | `T1` vs hook off | `C3` vs `T1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | +5.8% [+5.0%, +6.5%] | +11.7% [+10.9%, +12.5%] | +12.2% [+10.6%, +13.8%] | 13.54x [13.46x, 13.61x] | 12.40x [12.34x, 12.46x] | +5.6% [+4.5%, +6.6%] | +0.5% [-1.0%, +2.0%] |
| `S2` | +1.0% [-0.6%, +2.7%] | +4.2% [+2.1%, +6.4%] | +5.2% [+3.4%, +7.0%] | 7.04x [6.99x, 7.09x] | 3.99x [3.96x, 4.03x] | +3.1% [+1.0%, +5.4%] | +1.0% [-0.0%, +2.0%] |
| `S3` | +1.0% [+0.2%, +1.8%] | +3.2% [+2.3%, +4.0%] | +4.2% [+3.4%, +4.9%] | 5.67x [5.64x, 5.70x] | 3.67x [3.64x, 3.70x] | +2.2% [+1.3%, +3.0%] | +1.0% [+0.1%, +1.8%] |

`T1` against `C0` by workload:

| Scale | `sgemm` | `sort` | `vecadd` |
| :--- | ---: | ---: | ---: |
| `S1` | +11.4% [+8.5%, +14.4%] | +12.2% [+11.6%, +12.9%] | +11.5% [+10.5%, +12.4%] |
| `S2` | +2.9% [+1.4%, +4.4%] | +4.9% [-0.4%, +10.5%] | +4.9% [-1.0%, +11.1%] |
| `S3` | +4.0% [+2.3%, +5.8%] | +3.0% [+0.6%, +5.4%] | +2.6% [+1.4%, +3.7%] |

Median wall time and simulation speed per cell (5 runs each):

| Scale | Workload | Cycles | `C0` | Hook off | `C1` | `C2` | `C3` | `T1` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | `sgemm` | 801,541 | 1.33 s / 603.2 kHz | 1.40 s / 570.8 | 21.67 s / 37.0 | 17.54 s / 45.7 | 1.48 s / 543.1 | 1.47 s / 546.2 |
| `S1` | `sort` | 791,991 | 1.17 s / 675.5 | 1.23 s / 644.7 | 13.76 s / 57.5 | 13.48 s / 58.8 | 1.30 s / 608.6 | 1.31 s / 603.3 |
| `S1` | `vecadd` | 788,198 | 1.17 s / 671.7 | 1.24 s / 633.7 | 15.04 s / 52.4 | 14.53 s / 54.2 | 1.32 s / 598.3 | 1.31 s / 602.5 |
| `S2` | `sgemm` | 210,666 | 2.87 s / 73.3 | 2.89 s / 73.0 | 25.24 s / 8.3 | 12.84 s / 16.4 | 3.03 s / 69.5 | 2.97 s / 71.0 |
| `S2` | `sort` | 188,168 | 2.54 s / 74.2 | 2.53 s / 74.5 | 14.86 s / 12.7 | 9.21 s / 20.4 | 2.64 s / 71.3 | 2.60 s / 72.4 |
| `S2` | `vecadd` | 210,104 | 2.83 s / 74.3 | 2.82 s / 74.4 | 18.91 s / 11.1 | 11.05 s / 19.0 | 2.91 s / 72.2 | 2.92 s / 72.1 |
| `S3` | `sgemm` | 127,058 | 7.86 s / 16.2 | 8.06 s / 15.8 | 52.31 s / 2.4 | 30.47 s / 4.2 | 8.28 s / 15.3 | 8.19 s / 15.5 |
| `S3` | `sort` | 190,575 | 11.95 s / 15.9 | 11.88 s / 16.0 | 61.72 s / 3.1 | 43.72 s / 4.4 | 12.14 s / 15.7 | 12.25 s / 15.6 |
| `S3` | `vecadd` | 128,723 | 7.93 s / 16.2 | 8.00 s / 16.1 | 42.05 s / 3.1 | 27.45 s / 4.7 | 8.30 s / 15.5 | 8.15 s / 15.8 |

Where the time and bytes go (medians over all workloads):

| Scale | `T1` row packing | `T1` blocked on GPU | `T1` GPU kernel time | `C3` staging copy | `C3` blocked on GPU | `C1` SAIF file | `C2` VCD file | Peak RSS `C0` / `T1` / `C3` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | 26.4 ms | 0.03 ms | 104.0 ms | 15.2 ms | 0.01 ms | 44 MB | 6.7 GB | 10 / 72 / 88 MB |
| `S2` | 51.8 ms | 0.02 ms | 56.7 ms | 20.6 ms | 0.01 ms | 164 MB | 6.6 GB | 16 / 223 / 287 MB |
| `S3` | 107.8 ms | 0.01 ms | 69.6 ms | 55.3 ms | 0.00 ms | 659 MB | 11.0 GB | 44 / 828 / 1,084 MB |

**Experiment 1B: live rule count on `S3` + `sgemm` (127,058 cycles, 5 runs per cell)**

Speed is the median; the percentage is wall time against the same arm with 0 rules.

| Live rules | CPU loop | `C3` | `T1` | `T1` GPU kernel time | `T1` blocked on GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15.21 kHz | 15.51 kHz | 15.67 kHz | 34.1 ms | 0.01 ms |
| 64 | 15.09 kHz, +1.0% [-0.4%, +2.5%] | 15.60 kHz, +0.5% [-2.4%, +3.4%] | 15.63 kHz, -0.0% [-0.7%, +0.7%] | 42.6 ms | 0.01 ms |
| 512 | 14.89 kHz, +2.5% [+2.0%, +3.0%] | 15.57 kHz, -0.2% [-1.2%, +0.8%] | 15.74 kHz, -0.2% [-1.2%, +0.8%] | 58.6 ms | 0.01 ms |
| 4,096 | 13.36 kHz, +14.1% [+13.4%, +14.7%] | 15.43 kHz, +0.2% [-0.6%, +1.0%] | 15.71 kHz, -0.1% [-1.1%, +0.9%] | 70.3 ms | 0.01 ms |
| 16,384 | 9.81 kHz, +55.3% [+54.9%, +55.6%] | 15.55 kHz, +0.7% [-2.0%, +3.5%] | 15.67 kHz, -0.0% [-0.5%, +0.4%] | 109.3 ms | 0.01 ms |
| 32,768 | 7.04 kHz, +116.7% [+115.2%, +118.2%] | 15.56 kHz, -0.1% [-0.7%, +0.5%] | 15.65 kHz, -0.1% [-0.6%, +0.5%] | 145.0 ms | 0.01 ms |

**What the numbers say**

1. **H1 holds where it was stated, at 16 cores, and nowhere with much room.** `S3` is 3.2% over `C0` and its interval stays under 5%. `S2` is 4.2% with an interval that reaches 6.4%, so 5% cannot be claimed there; the `sort` and `vecadd` cells at `S2` are the noisy ones. `S1` is 11.7% over.
2. **About half of the `S1` gap is the hook binary, not capture.** The `T1` binary with `UMA_MODE=off` is 5.8% slower than the `C0` binary at `S1` and 1.0% slower at `S2` and `S3`. Against that control `T1` costs 5.6%, 3.1% and 2.2%. The Phase 1 finding is confirmed with replication; its mechanism is still not found.
3. **The CPU baselines are slower than `T1` by a wide margin, but `C2` is at or under the predicted 4x at the larger scales.** SAIF tracing is the most expensive arm everywhere (5.7x at `S3`). VCD tracing plus the CPU rule loop is 3.7x at `S3`. The predicted range was 4x-15x.
4. **H2 is not supported at 1/4/16 KB rows.** The staging copy costs 15, 21 and 55 ms per run, about 1% of wall time, and `C3` is about 1% slower than `T1`. The interval excludes zero only at `S3`. Experiment 1B agrees: pooled over the six rule counts, `C3` is 1.05% [+0.58%, +1.52%] slower than `T1` on `S3` + `sgemm`. Neither arm ever waits for the GPU, so there are no stalls to compare. The measurable difference is memory: `C3` holds 16, 64 and 256 MB more than `T1`. Phase 1 predicted this: the zero-copy advantage scales with bytes moved, and the row was narrowed to meet H1.
5. **H3 holds.** `T1` median wall time moves by at most 0.2% between 0 and 32,768 rules, and every interval lies within 1.2% of zero. Total GPU kernel time grows from 34 ms to 145 ms over 8 chunks, about 18 ms per chunk at 32,768 rules, against roughly 1 s for the simulator to fill a chunk at `S3`. The CPU loop's rule time grows from 0.35 s to 10.0 s, close to linear at about 2.3 ns per rule per cycle.
6. **The CPU loop slows 2.2x at 32,768 rules, not the 10x of the spec's Target Plot 1.** On this workload the `S3` model itself takes about 63 us per cycle, so 32,768 rules at 2.3 ns each roughly double the cycle time. A 10x drop would need about 250,000 rules at this scale, or the same rule counts on a smaller, faster model.

**How it was run, and where it departs from the spec**

* **Builds:** `scripts/phase2_build.sh` builds four trees per scale under `../vortex/build-uma/`: plain (`C0`), `SAIF=1` (`C1`), `VCD=1` with the hook (`C2`), and the hook alone (`T1`, `C3`, hook off, CPU loop).
* **Arms:** `C2` is the VCD build with the CPU reference evaluator running 4,096 rules. `T1` and `C3` also run 4,096 rules in 1A. The CPU loop in 1B is the hook binary with `UMA_MODE=cpu` and no VCD, so 1B isolates rule cost from trace cost.
* **Hook-off control (added):** 45 extra runs, one per workload, scale and block, placed at seeded random slots by `schedules/rcbd_hook_off_control.csv`. The 225 scheduled runs keep their order, so a block has 18 timed runs instead of 15.
* **Workload sizes (changed):** the default sizes are too short to time (Section 4), so each cell was sized to run for 127K-800K cycles: `sgemm -n64` at every scale; `sort -n21 / -n5 / -n2`; `vecadd -n35000 / -n32768 / -n32768` (`S1` / `S2` / `S3`). `sort` work grows with the square of the thread count, which is why its size shrinks with scale.
* **Timing:** `scripts/phase2_run.py` starts one fresh process per run and times the whole process, including start-up and the final drain of the ring. Each run is preceded by `sync`, a 20 s cooldown and `sync`; each block starts with one unrecorded warm-up run.
* **Cycle counts:** the plain and SAIF binaries only print the guest's own counter, which omits start-up ticks (about 75K at `S3`). `total_cycles` is therefore the hook's tick count from one unrecorded calibration run per workload and scale, and every hook run was checked against it.
* **Run order:** blocks were run one workload after another (`sgemm`, then `sort`, then `vecadd`), 147 minutes for 1A and 46 minutes for 1B, overnight on 2026-12-13/14.

**Caveats**

1. **The machine was not locked down as the spec asks.** It was on AC power with sleep disabled, but a browser and other GUI applications stayed open and no QoS pinning was applied. The 1-minute load average before a run had a median of 1.7 and a maximum of 3.7. Comparisons are paired within a block, which removes slow drift but not a burst during one run.
2. **`C2` does not capture exactly the same probe row as `T1`.** Building with `VCD=1` changes the Verilated model's layout, and the generated probe set differs slightly: 971 / 3,891 / 15,477 fields against 955 / 3,849 / 15,172.
3. **`C1` and `C2` do different work from `T1`.** SAIF and VCD trace every signal in the design; `T1` watches the probe row only. The ratios compare the cost of the usual CPU flows with the offloaded one, not equal coverage.
4. **Runs are short.** Every cell is 1.2 s to 62 s of wall time, and `S3` runs fill only 8 to 12 ring chunks. Start-up is inside the timed interval for every arm.
5. **CPU time is recorded but not used.** `cpu_user_ms` exceeds wall time in every arm, including `C0` (about 2x at `S1`), although the model is built single-threaded. The cause is not investigated, and `cpu_pcore_eval_ms` is derived from wall time instead.
6. **`gpu_kernel_ms` is GPU-side time, summed over a run's command buffers.** The GPU works while the simulator keeps running, so this is not time added to the run; the figure that matters for throughput is "blocked on GPU".
7. **Disk wear:** the `C2` runs wrote 384 GB of VCD in total. Each trace is deleted after its size is recorded, so peak use is about 11 GB.

## 7. Phase 3 Status: Experiment 2, Four-Bug Flight Recorder Study (Done)

All four injected faults were detected in all 20 `T1` runs, by the rule written for that fault and at the place it was injected. The recorded failure window is 24-26 MB against a 280-295 GB VCD for the same run. Per-run data is in `results/exp2_bug_detection.csv`, the per-bug summary in `results/exp2_summary.csv`; `scripts/phase3_summarize.py` regenerates the summary and the tables below.

**Outcome against the hypothesis**

| Hypothesis | Result | Evidence |
| :--- | :--- | :--- |
| H4, 100% bug-trigger recall | Met for the four fault instances tested | 20/20 `T1` runs correct in rule, location and cycle; the fault-free control ran 4.39M cycles twice with 0 monitor failures |
| H4, > 99% reduction in SSD bytes written | Met | 99.991% for every bug: 23.8-25.5 MB window against 280-295 GB of VCD, a ratio of about 11,500x |

The five replicates of a bug are the same simulated run: the model and the fault's LFSR are deterministic, so the fault fires at the same cycle every time. Recall is therefore over four distinct faults, not twenty. The replicates measure wall time.

**What was detected, and where**

| Bug | Fault fired at cycle | Rule that fired first | Trigger cycle | Lag | Reported location | Ground truth |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- |
| `BUG-1` | 2,002,282 | `SVA_CREDIT_CONSERVATION` | 2,004,265 | 1,983 | last-level cache port 2 (cluster 1), read tag `0x9` unanswered | response dropped on port 2 |
| `BUG-2` | 2,000,019 | `SVA_REQ_RSP_TAG_ONEHOT` | 2,000,137 | 118 | cluster 2, L2 port 6, response tag `0xb` | stale tag sent on cluster 2, port 6 |
| `BUG-3` | 2,021,350 | `SVA_GBAR_QUORUM` | 2,021,350 | 0 | cluster 1, core 7; barrier 1 released with 2 arrivals, 3 needed | cluster 1, released by its core 3 (global core 7) |
| `BUG-4` | 2,000,171 | `SVA_WARP_PROGRESS` | 2,004,259 | 4,088 | core 5, warp 1 | core 5, warp 1 |

Ground truth comes from registers inside each fault site that record when it fired and what it hit; no rule reads them. The trigger cycle, monitor, failure code and tag are identical in all five `T1` replicates and in the `C2` run, where the CPU reference evaluates the monitors on a separately built model.

**Time to detection and bytes written**

| Bug | `T1` time to detection (5 runs) | `C2` time to detection (1 run) | Ratio | `T1` window on disk | `C2` VCD on disk | Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BUG-1` | 136.6 s [136.2, 137.0] | 594.6 s | 4.35x | 24.58 MB | 288.1 GB | 99.9915% |
| `BUG-2` | 137.1 s [136.4, 137.5] | 625.3 s | 4.56x | 23.82 MB | 282.5 GB | 99.9916% |
| `BUG-3` | 137.4 s [136.9, 138.0] | 615.8 s | 4.48x | 25.52 MB | 294.8 GB | 99.9913% |
| `BUG-4` | 137.1 s [136.5, 137.3] | 607.5 s | 4.43x | 24.29 MB | 280.4 GB | 99.9913% |

Brackets are the minimum and maximum of the five runs. Time is measured from the first simulated cycle to the moment the trigger is known to the simulator. Each window is 40,961 rows of 4,096 words (cycles `[T-32768, T+8192]`, 671 MB raw). Copying it out of the ring takes 42-46 ms on the simulator thread; four background-QoS threads compress it with zstd level 3 in 0.38-0.40 s. The window is on disk about 0.45 s after the trigger is known.

**What the numbers say**

1. **The flight recorder finds each fault and keeps enough to explain it.** For `BUG-2`, `scripts/phase3_window.py` replays port 6 of cluster 2 from the recorded window: a read with tag `0x3` is still outstanding at the trigger, and three responses with tag `0xb` arrived for two reads. That is the stale tag, read directly from the 24 MB file.
2. **The time advantage is the throughput advantage of Experiment 1, not faster checking.** Both arms have to simulate 2.0M cycles before the fault arms. `T1` does that at 14.7 kHz, `C2` at 3.3 kHz with the VCD being written; the 4.4x ratio is the ratio of those speeds.
3. **A trigger is known at the end of its 16,384-cycle chunk, not at its cycle.** That is at most 1.1 s of simulation at this speed. The CPU reference reports at the same chunk boundary.
4. **`BUG-2` was caught late by its rule, and the reason is a limit of the rule.** The stale tag happened to equal the tag of another read outstanding on the same port, so the first wrong response was accepted as an answer to that read. The rule fired 118 cycles later, when a response arrived that no outstanding read could account for. A tag-matching rule cannot do better without also checking data or order. A pilot with the fault armed early, on an earlier version of the workload, saw a lag of 5 cycles.
5. **Vortex's own assertions catch `BUG-2` too, and then the window is lost.** With the design's assertions left on, `BUG-1`, `BUG-3` and `BUG-4` reach the monitors unchanged. `BUG-2` trips `VX_cache_mshr`'s "invalid fill" assertion at simulation time 4,000,313, which is within a few tens of cycles of the monitor's trigger cycle. Verilator aborts the process before that chunk is checked, so no window is written. The timed runs disable the design's assertions (`UMA_RTL_ASSERT_OFF=1`); a recorder that is to coexist with them needs to dump the ring on `$stop`.
6. **No false positives.** The fault-free model ran the full workload twice (4,393,717 cycles each) with the GPU monitors and the CPU reference side by side: workload self-check passed, 0 monitor failures, 0 disagreements between the two evaluators.

**How it was run, and where it departs from the spec**

* **Signals (RTL changed):** the rules need bus handshakes that Verilator keeps inside interface objects, out of reach of the Phase 1 probe generator. `patches/vortex-phase3-bugs.patch` adds 88 registered tap signals (`uma_tap_*`, compiled in with `-DUMA_TAPS`): request and response fire bits and tags on the core side of every L2 and of the last-level cache, the global barrier's release, and each core's active, stalled and waiting-at-barrier warp masks. They take 632 bytes of the 16 KB row. Unlike Phases 1 and 2, the models of this phase are not the unmodified design. With the patch applied and neither flag set, the `S3` hook build still runs `sgemm -n64` in the same 127,058 cycles and passes the GPU-against-CPU check, but the fault sites leave a few idle registers behind (15,180 probe fields against 15,172 before).
* **Monitors (new check type):** the rules are not compiled SVA. Each is a small state machine, `uma_monitor_t` in `include/uma_verify_pipe.h`, run by one GPU thread that walks a chunk's rows in order and carries its state to the next chunk. 60 monitors: 32 tag monitors on L2 ports, 8 on last-level-cache ports, 4 barrier quorum, 16 warp progress. The CPU reference implements the same monitors independently, and `make test` checks both against a third, brute-force oracle (21 new cases, 59 in all).
* **Faults:** all four are in `patches/vortex-phase3-bugs.patch`, selected by `-DBUG_INJECT_ID=1..4`. A site arms at cycle 2,000,000; after that each cycle in which its precondition holds is taken with probability 1/8 (a 16-bit LFSR), and a site fires once.
  * `BUG-1`: Vortex has no credit counter on its memory bus. The fault is a lost response instead: after four or more of the last-level cache's eight input ports ask for bank 0 in one cycle, bank 0's next read response is accepted from the pipeline and never queued. The rule is "every read is answered within 2,048 cycles"; the `MAX_CREDITS` half of the spec's rule was left off (`UMA_MAX_CREDITS=0`), apart from the monitor's fixed capacity of 64 outstanding reads.
  * `BUG-2`: in cluster 2's L2, a read answered from a fill that follows another fill into the same set is sent with the previous response's tag. The fault does not check that the second fill evicted; the workload keeps the set full.
  * `BUG-3`: cluster 1's barrier unit releases one arrival early when the arrival that would bring it to one short comes from its core 3. There is no I-cache-miss or warp-join condition.
  * `BUG-4`: on core 5, a warp's unlock from decode is dropped when another warp is scheduled in the same cycle. The warp stays active and stalled.
* **Workload (new):** `workloads/uma_stress` instead of `sgemm`. Every warp of every core reads from a pool of 64 cache lines that share one set at every cache level, then all cores meet at a global barrier; 1,000 passes take 4.39M cycles fault-free. It was shaped during piloting so that each fault's precondition occurs often after cycle 2,000,000; with the first version four-way collisions on bank 0 never occurred and core 3 never arrived third.
* **Arms:** `T1` is the fault build with GPU monitors and a 6-chunk ring. `C2` is the same fault in a `VCD=1` build with the monitors on the CPU reference; it stops at the same point, 8,192 cycles after the trigger, and the VCD is measured as it stands then. FST was not measured. `C2` has one run per bug.
* **Runs:** `scripts/phase3_run.py`, 30 runs in 2 hours on 2026-12-14: 2 control, 20 `T1` in five blocks of four bugs in seeded random order, 4 with the design's assertions on, 4 `C2`. One fresh process per run, `sync`, 20 s cooldown, `sync` before each.

**Caveats**

1. **Four faults, one seed, one workload.** Each fault was tuned until it fired and the workload until each precondition occurred. This shows the recorder works on these four cases; it is not a recall estimate for faults in general.
2. **The trigger-lag bound for `BUG-2` was widened after seeing the data,** from 64 cycles to 2,048 (one response deadline), for the reason in point 4 above. The other bounds are as first written.
3. **`T1` and `C2` time to detection include the 2.0M fault-free cycles.** The `C2` figure is a single run with no interval.
4. **Background QoS is requested for the compression threads; which cores they ran on was not measured.**
5. **Memory:** the 6-chunk ring and the window copy bring `T1`'s peak RSS to 2.3 GB, against 0.39 GB for `C2` and 0.83 GB for `T1` in Experiment 1.
6. **The machine was not isolated.** AC power, sleep disabled, GUI applications open. Load average before a run: median 2.6, maximum 4.9. One window was decompressed for inspection while a `T1` run was in progress.
7. **Disk wear:** the four `C2` runs wrote 1,146 GB of VCD in total, about 60% more than the 180 GB per run estimated beforehand. Each trace is deleted after its size is recorded; peak use was 295 GB.

## 8. Phase 4 Status: Experiment 3, Activity and Stall Heatmap (Done)

`EXPERIMENT_SPEC.md` Phase 4 asks for a per-epoch matrix of switching activity and stall ratios for every unit of the `S3` SoC, produced by the Metal kernel, a heatmap of it, and a runtime delta below 2% over bare `Arm C0`. Run on 2026-12-14.

![Per-epoch switching activity and stall ratios of every S3 unit, sgemm then sort](../assets/exp3_heatmap.svg)

**Outcome**

| Question | Result |
| :--- | :--- |
| Runtime of `T1` with the heat matrix over bare `C0` | **+1.02%** (95% CI +0.63% to +1.40%), 20 paired blocks. Below the 2% limit |
| Same, per workload | `sgemm` +1.52% (+1.17% to +1.87%); `sort` +0.51% (-0.05% to +1.08%) |
| Cost of the heat matrix itself (`T1` with heat over `T1` without) | -0.11% (-0.35% to +0.13%): not measurable. GPU kernel time rises from 44 ms to 69 ms per run, off the simulator thread |
| GPU matrix against the CPU reference | 0 mismatches in 125 + 187 epochs x 105 columns |
| Toggle columns against the per-bit counters | Equal: 52,065,332 (`sgemm`) and 62,563,720 (`sort`) toggles both ways |
| GPU toggle counts against SAIF | 11,052 of the 25,191 captured bits exist in the SAIF file. Every one of them agrees with SAIF up to a start-up offset of 0 to 11 toggles that is identical in both workloads |

**What was built**

* **Library:** a third output next to toggles and rules, the heat matrix. A heat term adds, every cycle, the number of masked bits of a probe word that toggled, are set, or are set in two words at once, to one column; the kernel `uma_heat` runs one thread per (term, 64-row segment) and writes one row per epoch. The CPU reference computes the same matrix. 25 new unit-test cases (`make test`: 84/84).
* **Probe generator:** every captured field is assigned to a heat unit (16 cores with their L1 caches, 4 L2 caches, L3). With `UMA_PROBE_STATS=1` the scheduler's warp masks and every cache bank's `pipe_stall` (136 signals the model has anyway) are pinned into the row. **No RTL was changed and no define added**: the model is the one `C0` simulates.
* **Hook:** `UMA_HEAT=1 UMA_EPOCH=1024` builds 4,152 terms and 105 columns (toggles, active warps, stalled warps, full issue buffers and stalled cache banks, each per unit).

**Overhead** (`results/exp3_overhead.csv`, `results/exp3_summary.csv`; 10 blocks x 2 workloads x 4 arms in random order, one process per run, medians)

| Arm | `sgemm` wall | `sort` wall | Delta over `C0`, pooled (95% CI) |
| :--- | ---: | ---: | :--- |
| `C0` bare Verilator | 8,092 ms | 12,189 ms | |
| Hook compiled in, capture off | 8,044 ms | 12,042 ms | -0.94% (-1.22% to -0.66%) |
| `T1` ring + per-bit toggles | 8,235 ms | 12,265 ms | +1.12% (+0.72% to +1.53%) |
| `T1` + heat matrix | 8,207 ms | 12,244 ms | +1.02% (+0.63% to +1.40%) |

**What the heatmap shows** (`results/exp3_heatmap.csv`, 6,552 rows)

* **Phases are visible.** In `sgemm` all 16 cores are busy for epochs 0 to 51, then go idle while L3 alone stays active until the end (the host reading the result back). `sort` shows the same hand-over at epoch 113.
* **Differences between cores are a sampling artifact, not behaviour.** Cores 4, 7, 8, 11, 14 and 15 show about 1.5x the toggle density of the rest in `sort`. They are the six cores with the most captured bits (1,376 to 1,438, against 1,126 to 1,339): the row budget cuts each core's signal list at a different point, so the cores are not compared over the same signals.
* **The stall ratios carry little contrast on these workloads.** Active warps are stalled 88% (`sgemm`) and 90% (`sort`) of the time in every core, issue buffers are full 5% and 1% of the time, and cache banks stall in almost no epoch (one epoch above 1%: L3 at 11.5% in epoch 51, as the `sgemm` kernel ends).

**Caveats**

1. **The 2% result depends on the baseline and on having no rules.** The hook-off binary is 0.9% *faster* than bare `C0` here, so against it the heat arm is +1.97% (+1.63% to +2.32%), which is not clearly below 2%. Phase 2 measured `T1` at +3.2% over `C0` at `S3`, with 4,096 rules; this phase checks none.
2. **SAIF validates less than half of the captured bits.** Vortex marks most of `hw/rtl/libs` as not traced, so 14,139 captured bits have no SAIF counterpart. For those the only check is the CPU reference.
3. **The start-up offset is explained, not eliminated.** SAIF counts from time 0 and the hook from its first call 15 cycles later. That the offset is the same for every bit in both programs is the evidence; no run was made with SAIF starting late.
4. **Captured activity does not rank units as whole-unit activity does.** The row holds 25,191 bits of narrow control state out of 7.8 million traced nets. Across the 21 units, captured toggles against all SAIF toggles of the unit have a rank correlation of 0.44 (`sgemm`) and 0.34 (`sort`). The toggle panel is a control-activity map, not a power estimate.
5. **"Warp stall" is the scheduler's own flag.** It is set from the cycle a warp is scheduled until its instruction resolves, so it is high in normal operation; it is not a count of lost cycles.
6. **The spec's "NoC" row is absent** (no captured signal falls outside the cores and caches), and `sgemm` and `sort` are two runs shown side by side, not one program.
7. **Runs are short** (8 s and 12 s), so process start-up is in every wall time. Load average was 2.3 (median) and at most 3.0.

## 9. Follow-up Study: Rules Mined from Vortex, Tested by Fault Injection (Done)

The rules of Experiment 1 are synthetic (random bit pairs, there to load the GPU) and the four bugs of Experiment 2 were placed by hand next to the monitors meant to catch them. This study replaces both with something real: rules derived from the design's own behaviour, and a random fault campaign that neither the rules nor their author chose. It is not part of `EXPERIMENT_SPEC.md`. Scripts: `scripts/exp4_build.sh`, `scripts/exp4_mine.py`, `scripts/exp4_faults.py`. Results: `results/exp4_*.csv`.

**Short version.** Mining produced 13,819 rules that hold on four fault-free programs. On seven programs they had never seen, 22% of them failed, so they are likely invariants of the training programs, not properties of the design. In the fault campaign 92 to 98% of single-bit upsets had no effect at all. On the 76 core faults that did have an effect, the mined rules fired on 37% and Vortex's hand-written RTL assertions on 12%; the rules gave no false alarm on 1,513 masked faults. Detection is slow (median about 3,000 cycles after the upset) and mostly reflects the program going down an unusual path, not a local check next to the fault.

### 9.1 Mining

* **Model:** `S3` (16 cores, L2, L3) with the hook, built with `-DUMA_SEU` (see 9.2). 15,416 captured fields, 28,893 live bits. Fault-free runs match the unmodified design cycle for cycle (`sgemm -n64` 127,058 cycles).
* **Candidates:** for every captured bit, 8 random partner bits from the same module instance, in the four shapes the rule kernel evaluates: `NEVER` (never both 1), `RESPONSE` within 1 and within 4 cycles, `STABLE` for 1 cycle. 28,893 bits in 4,660 instances give 548,132 candidates.
* **Mine:** all candidates checked by the GPU on `sgemm -n64` and `sort -n2` (34 simulator runs of 32,768 rules each, under 3 minutes of wall time). Kept if it never failed, was exercised at least 50 times in each program, and both bits toggled in each program.
* **Validate:** survivors re-checked on `vecadd -n32768` and `sgemv`; failures dropped.

| Step | Rules |
| --- | ---: |
| Candidates | 548,132 |
| Failed on a mining program | 310,816 |
| Exercised fewer than 50 times | 191,164 |
| A bit is constant | 29,827 |
| Mined | 16,325 |
| Failed in validation | 2,506 |
| **Rule set** (in 1,284 instances) | **13,819** |

By shape: 4,155 `NEVER`, 2,232 `RESPONSE`/1, 3,121 `RESPONSE`/4, 4,311 `STABLE`/1. The list with signal names is `results/exp4_rules.csv`.

**Held-out check.** The rule set was then run, unchanged, on fault-free programs used in neither step (`results/exp4_heldout.csv`):

| Program | Cycles | Rules that failed |
| --- | ---: | ---: |
| `sgemm -n96` | 239,116 | 185 (1.3%) |
| `sort -n3` | 334,123 | 8 (0.1%) |
| `relu -n32768` | 135,344 | 8 (0.1%) |
| `conv3` | 79,479 | 936 (6.8%) |
| `diverge` | 131,379 | 1,133 (8.2%) |
| `bfs` | 916,806 | 1,469 (10.6%) |
| `stencil3d` (first 1,000,000 cycles) | 1,000,000 | 1,313 (9.5%) |
| Any of them | | **3,055 (22.1%)** |

The same programs at another size break about 1% of the rules; programs with different control flow break 7 to 11%. Four training programs are far too few. The 10,764 rules that survived are called "held-out clean" below; they are marked in `exp4_rules.csv` but were not removed, so the campaign scores both sets.

### 9.2 Fault campaign

* **Fault model:** a single-event upset: one bit of one pipeline register inverted at one clock edge. `patches/vortex-exp4-seu.patch` gives `VX_pipe_register` a mask (`uma_seu_mask`, only with `-DUMA_SEU`); the hook sets one mask bit for one cycle (`UMA_FAULT=cycle:site:bit`). The model has 4,167 such registers with 314,133 bits. Registers written as plain `always_ff` blocks (state machines, counters, the warp tables) and memories are not fault sites.
* **Program:** `sgemm -n64`, upset at a random cycle in 2,000..50,000 (the cores are busy until about 52,000). A run is stopped at twice the fault-free length.
* **Samples:** 300 faults in registers of at most 64 bits, 300 in wider ones, and 1,000 restricted to the 16 sockets (core pipeline, caches, local memory). Every register bit in a sample is equally likely. Fixed seed.
* **Two runs per fault:** one with assertions off and the mined rules on the GPU, one with no rules and Vortex's RTL assertions on. In the socket sample the assertion run was made only for faults that were not masked, after no masked fault had fired one in the first 600.
* **Outcome:** *masked* (passed, same cycle count, no extra activity in the captured bits), *latent* (passed, but the run differed), *wrong* (finished with a wrong result), *hang*.

| Sample | Faults | Masked | Latent | Wrong | Hang |
| --- | ---: | ---: | ---: | ---: | ---: |
| Narrow registers, whole design | 300 | 293 (97.7%) | 5 | 0 | 2 |
| Wide registers, whole design | 300 | 296 (98.7%) | 2 | 2 | 0 |
| Sockets only | 1,000 | 924 (92.4%) | 25 | 46 | 5 |

In the first two samples 11 faults had an effect and neither detector fired on any of them. The socket sample has enough to measure (95% Wilson intervals in brackets, `results/exp4_summary.csv`):

| Detector | Faults with any effect (76) | Faults that broke the program (51) |
| --- | ---: | ---: |
| Mined rules, all 13,819 | 28, 36.8% [26.9, 48.1] | 22, 43.1% [30.5, 56.7] |
| Mined rules, held-out clean only | 24, 31.6% [22.2, 42.7] | 19, 37.3% [25.3, 51.0] |
| Vortex RTL assertions | 9, 11.8% [6.4, 21.0] | 8, 15.7% [8.2, 28.0] |
| Either | 32, 42.1% [31.6, 53.3] | 25, 49.0% [35.9, 62.3] |

* **False alarms:** none. No rule fired on any of the 1,513 masked faults, nor in the fault-free run.
* **Latency:** from the upset to the first failing rule, median 3,026 cycles (range 1 to 16,411; 4 of 28 within 100 cycles). For the held-out clean rules the median is 29,509 cycles, and most of them first fire near cycle 52,000, when the kernel ends: they notice that the end of the run looks different, long after the damage.
* **Where:** the first held-out clean rule to fire sits in the faulty core in 9 of 24 cases. When rules fire, many do (median 92 per detected fault).
* **Assertions:** four distinct ones fired (`VX_lsu_slice.sv:272` four times, `VX_scoreboard.sv:261` and `VX_cache_mshr.sv:290` twice, `VX_cache_mshr.sv:293` once). They caught 4 faults the rules missed; the rules caught 23 the assertions missed.

### 9.3 What this does and does not show

* The pipeline works end to end with real rules: half a million candidates are screened in minutes because the GPU checks 32,768 rules per run at about 1% cost (Experiment 1).
* The mined rules are a behaviour-anomaly detector, not a specification. They caught about three times as many effective faults as the design's own assertions, but late, and a fifth of them would raise false alarms on a new program. Mining on more, and more varied, programs is the obvious next step; so is checking candidates with a formal tool, which would turn the survivors into proven invariants.
* More than half of the faults that corrupted the result were caught by nothing. Rules over two single bits of the same instance do not see a wrong data value in a 300-bit payload.
* Limits of the campaign: one program, pipeline registers only, single-bit upsets, 76 effective faults (the intervals are wide), and "masked" is judged from the captured 28,893 bits and the program's own check.

### 9.4 Learning curve: more training programs

9.1 mined on four programs and 22% of the rules failed on unseen ones. This step asks whether more programs fix that. Script: `scripts/exp5_curve.py`. Results: `results/exp5_curve.csv`, `results/exp5_programs.csv`.

* **Data:** all 548,132 candidates checked on a fault-free run of each of 25 regression programs that pass on `S3` (425 simulator runs, about 25 minutes). Per program: which candidates failed, and which were usable (exercised at least 50 times with both bits toggling).
* **Curve:** 500 random orderings of the 25 programs. In each, the last 6 are held out and the first *k* are the training set. A candidate is mined if it failed in no training program and was usable in at least one. This is looser than 9.1, which required every training program to exercise the rule; that requirement cannot be kept with many small programs.

![Learning curve](../assets/exp5_curve.svg)

| Training programs | Rules mined (median) | Fail on at least one of 6 held-out programs | Fail on one held-out program |
| ---: | ---: | ---: | ---: |
| 1 | 21,125 | 45.0% | 19.2% |
| 2 | 24,876 | 33.5% | 11.1% |
| 4 | 26,624 | 17.5% | 4.8% |
| 8 | 29,566 | 9.0% | 2.0% |
| 12 | 30,186 | 6.4% | 1.3% |
| 16 | 30,528 | 5.1% | 0.95% |
| 19 | 30,582 | 4.5% | 0.82% |

* **It converges, slowly, and has not reached zero.** The failure rate falls tenfold from 1 to 19 programs. The first few programs do most of the work; from 12 to 19 it still falls, by about 0.25 points per added program. The number of rules settles near 30,500.
* **It depends on which program is new.** With 24 programs for training and one held out, the median program breaks 0.2% of the rules and 11 of 25 break under 0.1%. Three break far more: `sgemmx` 5.6%, `sgemm2` 4.1%, `sgemv` 2.5%. The spread across splits stays wide for the same reason (at 19 programs, 1.1% to 10.0% between the 10th and 90th percentile).
* **Mined from all 25:** 30,475 rules (12,269 `NEVER`, 3,221 `RESPONSE`/1, 4,999 `RESPONSE`/4, 9,986 `STABLE`/1).
* **Reading:** more programs clearly help, and for most new programs the mined set is close to clean. But a new kind of program can still break a few percent of it, so the rules stay likely invariants; mining alone does not make them a specification. The fault campaign of 9.2 was not repeated with this larger rule set.

### 9.5 Multi-bit rules on the wide row

9.2 left 26 of the 51 program-breaking faults caught by nothing. This step adds multi-bit rule shapes to the GPU kernel, mines them, and injects the same 1,600 faults again. Scripts: `scripts/exp6_mine.py`, `scripts/exp6_faults.py`. Results: `results/exp6_rules.csv`, `results/exp6_heldout.csv`, `results/exp6_faults.csv`, `results/exp6_fault_rules.csv`, `results/exp6_summary.csv`.

**Two things were missing, not one.** The rule shape was one limit. The other was found on the way: the 4,096-word row held only the 1 to 8 bit signals, so no data payload was captured at all and no rule of any shape could have seen a wrong value in one.

* **Wide row.** `gen_probes.py` with `UMA_PROBE_WIDE=1` appends every pipeline register and all socket state (core, L1 caches, local memory) to the row: 60,994 words (244 KB per cycle, 1.56 million bits) instead of 4,096. The first 4,096 words are unchanged, so the 13,819 rules of 9.1 run on it as they are. The simulator is `S3_16core_L2_L3.wide.uma`. One `sgemm -n64` run with those rules took 11.8 s against 9.4 s on the narrow row (one timing each, not a benchmark).
* **Kernel.** Four rule kinds over a *field*: any run of up to 4,096 bits of the row, at any bit offset. Definitions are in `include/uma_verify_pipe.h`.

| Kind | Holds when |
| :--- | :--- |
| `ONEHOT` | exactly one bit of the field is set (optionally only while a guard bit is set) |
| `ONEHOT0` | at most one bit of the field is set |
| `EQUAL` | the field equals a second field as it was *D* cycles earlier (*D* = 0 to 15) |
| `COPY` | whenever the field changes, it changes to the value the second field held *D* cycles earlier |

A field of up to 32 bits is compared exactly. A longer one is compared by the XOR of its 32-bit pieces, a 32-column parity checksum, which always shows a single-bit difference. On the GPU each of these is one more bitstream in the existing two-pass rule kernel. `make test` checks them against a brute-force oracle on the CPU reference and both GPU modes (103/103 cases pass, 19 of them new).

* **Mining.** The pairs of fields cannot be enumerated (1.56 million bits), so they are proposed from a trace and then checked on the GPU as in 9.1:
  1. A 24,000-cycle trace of one socket, one cluster and the top level is written from a fault-free `sgemm -n64` run.
  2. For every bit that toggles, the set of bits that held its new value 0, 1 or 2 cycles earlier at every one of its changes is narrowed one change at a time (at least 20 changes). 80,038 of the 130,750 toggling bits have such a source.
  3. Adjacent bits with adjacent sources are merged into slices: 30,835 `COPY` proposals, 15,474 of them also `EQUAL`. 214 signals of 2 to 64 bits were one-hot throughout.
  4. Each proposal is repeated for the other sockets and clusters by name: 403,408 candidates.
  5. The same programs and thresholds as 9.1: mined on `sgemm -n64` and `sort -n2` (no failure, exercised 50 times), then dropped if they fail on `vecadd` or `sgemv`.

| Rule set | Rules | Bits covered | Failed on a held-out program |
| :--- | ---: | ---: | ---: |
| `COPY` | 12,753 | 140,768 | 2,172 (17.0%) |
| `EQUAL` | 20,460 | 216,949 | 3,265 (16.0%) |
| `ONEHOT` | 336 | 704 | 0 |
| `ONEHOT0` | 514 | 2,116 | 28 (5.4%) |
| All field rules | 34,063 | | 5,465 (16.0%) |
| Two-bit rules of 9.1, for comparison | 13,819 | | 3,055 (22.1%) |

2,083 of the rules are longer than 32 bits (the longest is 437), so they use the checksum. The held-out programs are the seven of 9.1; "clean" below means the rules that failed on none of them (28,598).

**Fault campaign.** The same 1,600 faults, one run each with both rule sets loaded (47,882 rules). All 1,600 runs reproduced the program verdict, the cycle count and the two-bit-rule verdict of 9.2. The fault-free run fails no rule. Outcomes and assertion results are those of 9.2.

Core stratum, 1,000 faults:

| Detector | Faults with any effect (76) | Faults that broke the program (51) | Wrong result (46) |
| :--- | ---: | ---: | ---: |
| Two-bit rules (9.2) | 28 (36.8%) | 22 (43.1%) | 20 |
| Vortex RTL assertions (9.2) | 9 (11.8%) | 8 (15.7%) | 3 |
| Two-bit rules or assertions (9.2) | 32 (42.1%) | 25 (49.0%) | 20 |
| Field rules | 73 (96.1%, CI 89.0 to 98.6) | 49 (96.1%, CI 86.8 to 98.9) | 46 |
| Field rules, clean only | 69 (90.8%) | 46 (90.2%) | 43 |
| Any of the three | 75 (98.7%) | 51 (100%) | 46 |

* **The gap closed.** Of the 26 program-breaking faults nothing caught before, the field rules catch all 26. The two they miss are hangs from a flip in a cache bank's first-stage register, which an RTL assertion catches. Over all three strata it is 53 of 55 program-breaking faults against 22.
* **Latency.** The first field rule fires 1 cycle after the flip at the median and at the 90th percentile (clean rules: at most 1,644 cycles). The two-bit rules had a median of 3,026 cycles.
* **Which shapes.** Among the 51 program-breaking faults a `COPY` rule fired on 37, an `EQUAL` rule on 29, a `ONEHOT0` rule on 19 and a `ONEHOT` rule on none. A detected fault trips few rules (median 10, against 92 for the two-bit rules).
* **Masked faults are now seen too.** A field rule fired on 576 of the 1,513 faults that had no effect on the program (439 of 924 in the core stratum). These are real upsets, noticed before the pipeline overwrote them, not false alarms; but a rule firing no longer means the program was affected. The two-bit rules and the assertions fired on none of them.

**What this does not show.**

* **Shape and capture are not separated.** Only 5,330 of the field rules lie entirely in the old 4,096 words, and those alone catch 20 of the 51. The rest of the gain needs the wide row. Two-bit rules were not re-mined on the wide row, so how much they would have gained from it is not measured.
* **The fault model favours `COPY`.** The fault is a flip in a pipeline register, and "a register changes only to what its source held" is the property such a flip breaks. The rules were mined without knowledge of the fault sites, but a fault in combinational logic or in a memory array would be a different test.
* **Still likely invariants.** 16% of the field rules fail on some unseen fault-free program, and 9.4 suggests that needs more training programs, which was not repeated here. As in 9.2, the faults are injected into the same program the rules were mined on.
* **Cost.** Throughput with the 15 times wider row was not measured beyond the single timing above.

### 9.6 The same rules as assertions compiled by Verilator

The CPU baseline of Section 6 is this library's own per-cycle loop. This step compares against what a Verilator user would write. Script: `scripts/exp7_sva.py`. Results: `results/exp7_sva.csv`, `results/exp7_summary.csv`, `results/exp7_check.csv`.

* **Translation.** Each two-bit rule of 9.1 becomes one concurrent assertion over `$past`, in a module bound into `rtlsim_shim` and compiled with `--assert`. Verilator resolves 13,698 of the 13,819 rules; the other 121 name signals that exist only in the generated model and are left out of every arm. Subsets of 64, 512, 4,096 and all 13,698 rules are nested (one seeded shuffle). Each subset is its own build of the `S3` model, about 100 s.
* **Arms.** The hook binary of 9.1 with capture off (no rules), with the rules on the GPU, and with the rules in the CPU loop; and the assertion build with capture off. `sgemm -n64`, 5 blocks of 13 runs in random order, one process per run, 20 s cooldown. All 65 runs passed and no rule failed. Load average before a run: median 1.8, maximum 2.7.

| Rules | On the GPU | Compiled assertions | CPU loop | Assertions against GPU |
| ---: | ---: | ---: | ---: | ---: |
| 64 | +2.2% [1.6, 2.9] | +0.5% [-0.3, 1.4] | +6.7% [5.4, 8.1] | 0.98x [0.97, 0.99] |
| 512 | +2.3% [1.6, 3.0] | +0.4% [-0.3, 1.1] | +7.0% [6.2, 7.8] | 0.98x [0.98, 0.99] |
| 4,096 | +2.5% [1.3, 3.7] | +6.0% [5.5, 6.6] | +17.4% [16.8, 18.0] | 1.03x [1.03, 1.04] |
| 13,698 | +2.2% [1.3, 3.2] | +17.9% [14.2, 21.8] | +53.3% [52.4, 54.3] | 1.15x [1.12, 1.19] |

Wall time against the no-rules arm (9,160 ms, 13.87 kHz), 95% intervals paired within blocks.

* **Reading.** Compiled assertions cost about 0.9 ns per rule per cycle, the CPU loop 2.8 ns. Below about a thousand rules the assertions are the cheapest option, because capture alone costs the GPU path 2%. The lines cross between 512 and 4,096 rules, and at 13,698 the assertion build is 15% slower than the GPU path. The GPU path also needs no rebuild when the rules change.
* **Agreement.** The assertion builds have the hook compiled in, so the GPU can check the same rules in the same process (`check`). On `sgemm`, `conv3` and `bfs` the two flag exactly the same rules at every size (at 13,698: 0, 695 and 516). This covers the 4,886 rules whose signals are in that build's 4,096-word row.
* **Two mistakes found by that check.** Comparing verdicts between two separate builds does not work: the never-reset registers of `VX_cta_dispatch` start with different random values in each (120 rules disagreed). And `sig >> k` on a multi-dimensional packed signal does not select the bit the model stores at position `k`; the generator now reads every bit through a flat copy.
* **Limits.** One program, two-bit rules only, 5 blocks. The assertions detect failure but do not count attempts, which the GPU does. The 32,768-rule sweep of Section 6 uses synthetic rules and was not repeated with assertions. The field rules of 9.5 were not translated.

---

## 10. Quick Start

```bash
# One-time: Linux toolchain container + shims, then the Vortex patches
scripts/vortex_toolchain_macos.sh all
git -C ../vortex apply "$PWD/patches/vortex-macos-arm64.patch"
git -C ../vortex/third_party/ramulator apply "$PWD/patches/ramulator-apple-clang.patch"
git -C ../vortex apply "$PWD/patches/vortex-phase3-bugs.patch"   # Phase 3 only: taps and fault sites, off unless -DUMA_TAPS / -DBUG_INJECT_ID

# Phase 0 check: sgemm on S1, S2, S3 under Arm C0
scripts/phase0_baseline.sh

# Phase 1: library unit test, kernel timings, then the bit-exactness gate on Vortex
make test
make kernel-bench
scripts/phase1_gate.sh

# Phase 2: build the four trees per scale, run both experiments (about 3.5 hours,
# about 400 GB of temporary VCD writes), then summarise
scripts/phase2_build.sh
python3 scripts/phase2_run.py exp1a
python3 scripts/phase2_run.py exp1b
python3 scripts/phase2_summarize.py

# Phase 3: build the nine S3 simulators, run the bug study (about 2 hours, about
# 1.2 TB of temporary VCD writes, 320 GB free needed), then summarise
scripts/phase3_build.sh
python3 scripts/phase3_run.py
python3 scripts/phase3_summarize.py
python3 scripts/phase3_window.py results/raw/phase3/windows/T1_b2_r1.umawin
# Phase 4: build the three S3 simulators, heat matrices, SAIF check (1.3 GB of
# temporary SAIF), timed overhead matrix (about 30 minutes), then summarise
scripts/phase4_build.sh
python3 scripts/phase4_run.py heat
python3 scripts/phase4_run.py saif && python3 scripts/phase4_saif.py --delete
python3 scripts/phase4_run.py overhead
python3 scripts/phase4_summarize.py
python3 scripts/phase4_heatmap.py
# Rule-mining study (Section 9): fault masks for the pipeline registers, the S3
# simulator, mining + held-out check (about 10 minutes), fault campaign (about
# 90 minutes)
git -C ../vortex apply "$PWD/patches/vortex-exp4-seu.patch"   # off unless -DUMA_SEU
scripts/exp4_build.sh
python3 scripts/exp4_mine.py all
python3 scripts/exp4_faults.py run
# Learning curve (Section 9.4): all candidates on 25 programs (about 25 minutes),
# then the curve and its plot
python3 scripts/exp5_curve.py all
# Multi-bit rules (Section 9.5): the same simulator with the wide row, mining
# (about 30 minutes, 0.6 GB trace), the 1,600 faults again (about 2 hours)
TREE_TAG=wide UMA_PROBE_WIDE=1 scripts/exp4_build.sh
python3 scripts/exp6_mine.py all
python3 scripts/exp6_faults.py run
# Compiled-assertion baseline (Section 9.6): four more S3 builds (about 8 minutes),
# agreement check, timed comparison (about 45 minutes)
python3 scripts/exp7_sva.py probe
python3 scripts/exp7_sva.py build
python3 scripts/exp7_sva.py check
python3 scripts/exp7_sva.py run
python3 scripts/exp7_sva.py summarize
```

Metal baseline benchmark from Section 2:

```bash
make run
```

## License

Apache License 2.0, see [LICENSE](../LICENSE). The files in `patches/` are changes to [Vortex](https://github.com/vortexgpgpu/vortex) and its Ramulator dependency, which carry their own licenses.
