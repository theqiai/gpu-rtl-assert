# Experimental Protocol & Performing Steps Specification
## Zero-Copy Apple M4 UMA Co-Processor for Large-SoC RTL Verification (`UMA-VerifyPipe`)

* **Target Platform:** Apple M4 Mac mini (4P + 6E CPU cores, 10-core G16 GPU, 24 GB Unified Memory / 17.76 GB Metal working set, `Verilator 5.054`)
* **Primary Large-SoC DUT:** [Vortex RISC-V SIMT GPGPU SoC](../vortex) (`sim/rtlsim`, scaling 1 → 4 → 16 cores)
* **Design Methodology:** Randomized Complete Block Design (RCBD) across $B = 5$ thermal-isolated blocks (`seed = 20261212`) with explicit copy-ablation control (`Arm C3`).

---

## 1. Research Questions & Falsifiable Hypotheses

1. **H1 (Near-Zero Verification Tax at Large-SoC Scale):** Offloading toggle/SAIF power accounting and temporal SVA assertions from `Verilator` P-cores to M4 Metal compute kernels via double-buffered `MTLResourceStorageModeShared` ring buffers keeps end-to-end simulation throughput within **$\le 5\%$ of bare untraced Verilator (`Arm C0`)**, whereas CPU-native tracing/SAIF/assertions (`Arms C1, C2`) degrade throughput by **$4\times\text{–}15\times$** on a 16-core SoC.
2. **H2 (Zero-Copy UMA Contribution vs. GPU Parallelism Alone):** Explicit buffer staging/copying (`Arm C3`, modeling discrete PCIe host-to-device transfer + staging) incurs statistically significant throughput degradation and CPU stalls compared to zero-copy `StorageModeShared` (`Arm T1`), isolating the architectural benefit of Unified Memory.
3. **H3 (Assertion-Count Invariance):** Scaling live temporal SVA monitors from `64` to `32,768` rules on a 16-core SoC leaves `Arm T1` wall-clock runtime flat (GPU sweep time `< CPU ring-fill time`), while CPU C++ assertion checking scales slowdown linearly with rule count.
4. **H4 (Flight-Recorder Bug Capture & SSD Reduction):** On long multi-million-cycle runs with injected corner-case SoC bugs, `Arm T1` + E-core `zstd`/VCD window dumping achieves **100% bug-trigger recall** and bit-exact SAIF toggle parity while reducing SSD bytes written by **$> 99\%$** vs. full VCD/FST tracing.

---

## 2. Experimental Factors, Controls & Blocking Structure

### 2.1 Primary Factorial Matrix (`3 SoC Scales × 5 Verification Arms × 3 Workloads`)

| Factor | Levels | Exact Specification |
| :--- | :--- | :--- |
| **F1: SoC Scale (`S`)** | `S1` (Small)<br>`S2` (Medium)<br>`S3` (Large SoC) | `1 Cluster × 1 Core` (~300K gates, ~1,024 32-bit signal words/cycle = 4 KB/cycle)<br>`1 Cluster × 4 Cores + L2` (~1.2M gates, ~4,096 words/cycle = 16 KB/cycle)<br>`4 Clusters × 4 Cores (16 Cores) + L2/L3 + AXI Xbar` (~5M+ gates, ~16,384 words/cycle = 64 KB/cycle) |
| **F2: Verification Arm (`A`)** | `C0` (Upper Bound)<br>`C1` (CPU SAIF/Cov)<br>`C2` (CPU VCD+SVA)<br>`C3` (Copy Ablation)<br>`T1` (UMA Proposed) | Bare `Verilator` (`VCD=0, SAIF=0`, assertions off) — theoretical speed ceiling<br>CPU `Verilator` with `SAIF=1` (`VerilatedSaifC` / `--coverage-toggle`)<br>CPU `Verilator` with `VCD=1` (`VerilatedVcdC` / FST) + CPU C++ SVA check loop<br>Metal GPU kernels enabled, **but** CPU stages snapshots via `memcpy` + `MTLBlitCommandEncoder` into `MTLResourceStorageModePrivate`<br>**Zero-Copy M4 UMA Pipeline:** P-cores write straight to `MTLResourceStorageModeShared` ring buffers A/B; Metal sweeps async; E-cores compress failure windows |
| **F3: Workload (`W`)** | `W1: sgemm`<br>`W2: sort/bfs`<br>`W3: vecadd` | Dense compute + coherent cache traffic (`vortex/tests/regression/sgemm`)<br>Branch-divergent + irregular memory stalls (`vortex/tests/regression/sort`)<br>High-bandwidth AXI memory streaming (`vortex/tests/regression/vecadd`) |

### 2.2 Guarding Against Systems Confounders (Why RCBD Blocking Matters)
* **True Independent Replicate Unit:** One freshly launched OS process of `(S, A, W)` running to completion. *(Never treat individual 64K-cycle ring chunks within one process run as independent replicates—that is pseudoreplication.)*
* **Thermal & SSD Drift Control (Blocking):** Compact Mac minis experience thermal drift and SSD SLC-cache write throttling during heavy `VCD=1` runs. All `3 × 5 = 15` `(S, A)` combinations for a workload are grouped into **$B = 5$ time blocks**. Within each block:
  1. Run 1 unrecorded warm-up execution (compiles Metal PSO cache & warms file cache).
  2. Execute the 15 `(S, A)` runs in the **seeded randomized order** from `schedules/rcbd_run_schedule.csv`.
  3. Enforce a **20-second cooldown + `sync`** between runs so `C2` SSD flushes never bleed into the next run.

---

## 3. Step-by-Step Performing Protocol (Phases 0 → 5)

### Phase 0: Pre-Flight macOS ARM64 Build Adaptation for Vortex `rtlsim`
> **Important Discovery from Inspecting `../vortex/sim/rtlsim/Makefile`:**
> Lines 13 and 22–23 of `vortex/sim/rtlsim/Makefile` currently hardcode Linux/GCC flags (`-fno-tree-loop-distribute-patterns`, `softfloat/build/Linux-x86_64-GCC/softfloat.a`, and GNU ld `-Wl,--push-state,--no-as-needed`).

**Action Steps:**
1. Build `softfloat` and `ramulator` natively for macOS ARM64 (`Apple clang++`), or add an `OS := $(shell uname -s)` conditional in `../vortex/sim/rtlsim/Makefile`:
   * Remove GCC-only `-fno-tree-loop-distribute-patterns` under `Apple clang++`.
   * Point `softfloat.a` to native `arm64-Apple-darwin` archive.
   * Replace GNU ld `-Wl,--push-state,--no-as-needed -lramulator-vortex -Wl,--pop-state` with Apple `ld` `-Wl,-force_load,...` (or standard `-lramulator-vortex`).
2. Verify clean baseline builds at all 3 SoC scales (`S1`, `S2`, `S3`) using `/opt/homebrew/bin/verilator`:
   * `S1`: `CONFIGS="-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1"`
   * `S2`: `CONFIGS="-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE"`
   * `S3`: `CONFIGS="-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"`
   * The `VX_CFG_` prefix is required: this Vortex revision resolves `CONFIGS` through `ci/gen_config.py`, which silently ignores the unprefixed `-DNUM_CORES` / `-DL2_ENABLE` spellings and builds the default 1-core design at every "scale". Check the `CONFIGS: ... num_cores=N, num_clusters=M` line each run prints.
3. **Exit Criterion:** `S1`, `S2`, and `S3` pass `sgemm` self-check under `Arm C0` (`VCD=0, SAIF=0`) and report cycle counts.

---

### Phase 1: Build the Zero-Copy UMA Ring-Buffer Library (`libuma_verify.a`)
Create `src/uma_verify_pipe.mm` and `include/uma_verify_pipe.h` in this repository:

1. **Ring-Buffer Geometry (Sized for 17.76 GB M4 Metal Working Set):**
   * Allocate `K = 3` triple-buffered chunks (`MTLResourceStorageModeShared`), each holding `N_SNAP = 16,384` cycles. Row width is 1 KB/cycle at `S1`, 4 KB at `S2` and 16 KB at `S3` (for `S3`: **256 MB/chunk**, **768 MB total**—well under the 13.32 GB single-buffer limit).
   * *Row width was 4 KB / 16 KB / 64 KB in the first draft. It was cut 4x after Phase 1 measurements showed overhead growing in proportion to bytes captured per cycle (see README §5): at 64 KB/cycle `S3` ran 9-13% over `C0`, at 16 KB about 3%.*
   * Prepend a **16-cycle overlap header** copied from the tail of chunk `i - 1` to the head of chunk `i` so 16-cycle temporal SVA windows never miss cross-chunk transitions.
2. **Hook into Vortex `Processor::Impl::tick()` (`../vortex/sim/rtlsim/processor.cpp` line 292):**
   * Right after rising-edge `this->eval()` + `this->mem_bus_eval(1)`, copy the packed struct of probed Vortex internal words (`core_busy`, `warp_active`, `icache/dcache/l2_req_valid/ready/tag`, `mem_req/rsp`, `gbar`, ALU/FPU pipeline valid/stall vectors) directly into `ring_ptr[write_idx++]`.
   * When `write_idx == N_SNAP`:
     * Copy last 16 snapshots to next chunk's overlap header (`256 KB` `memcpy` at `S3`).
     * Commit async Metal command buffer on `chunk_id` (non-blocking—CPU immediately continues ticking into `chunk_id + 1`!).
     * Only block if `chunk_id + 1` is still in flight on the GPU (tracks GPU backpressure time explicitly as a metric!).
3. **Bit-Exactness Gate (Mandatory Verification Before Timing):**
   * Compare `Arm T1` GPU-accumulated toggle counts per signal against `Arm C1` (`SAIF=1` / CPU reference XOR counter) on a 50,000-cycle `S1` run.
   * **Exit Criterion:** **0 bit-toggle discrepancies** across 100% of probed signals, and identical SVA hit/fail counts vs. CPU reference evaluator.

---

### Phase 2: Execute Experiment 1 — Throughput & Scaling Matrix (`RCBD Schedule`)
1. Lock machine state before running:
   * Plug Mac mini into AC power; disable macOS sleep (`caffeinate -dimsu`); close browsers/heavy GUI apps; pin process QoS (`taskpolicy -c utility` for E-core workers, default user-interactive/P-core affinity for `Verilator` threads).
2. Run the automated driver following `schedules/rcbd_run_schedule.csv` (`5 blocks × 15 runs/block = 75 runs` per workload).
3. Record for every run into `results/exp1_throughput.csv`:
   * `total_cycles`, `wall_time_ms`, `effective_khz`
   * `cpu_pcore_eval_ms`, `ring_pack_ms`, `gpu_wait_stall_ms`, `gpu_kernel_ms` (via `MTLCommandBuffer.GPUEndTime - GPUStartTime`)
   * `peak_rss_mb`, `ssd_bytes_written`
4. **Sub-Experiment 1B (Assertion-Density Cliff Sweep on `S3` 16-Core SoC):**
   * Fix `S3` + `W1 (sgemm)`, sweep active temporal SVA rules `M ∈ {0, 64, 512, 4096, 16384, 32768}` comparing `CPU SVA Loop` vs. `Arm C3 (Copy Ablation)` vs. `Arm T1 (Zero-Copy UMA)` ($B = 5$ randomized blocks).
   * **Target Plot 1:** X-axis = Active SVA Rules (log scale), Y-axis = Simulation Speed (kHz). Shows CPU plunging $10\times$ while M4 UMA stays flat.
5. *As run (see README §6): a `UMA_MODE=off` control arm was added (45 runs, `schedules/rcbd_hook_off_control.csv`), workload sizes were raised per scale so each cell runs 127K-800K cycles, and the machine was on AC power with sleep disabled but not otherwise isolated. Results: `S3` `T1` is 3.2% over `C0`; the CPU loop slows 2.2x at 32,768 rules, not 10x.*

---

### Phase 3: Execute Experiment 2 — 4-Bug "Flight Recorder" Needle-in-a-Haystack Study
Inject 4 controlled, realistic SoC RTL bugs (via compile-time `-DBUG_INJECT_ID=1..4`, activated probabilistically after cycle `2,000,000` so shallow tests miss them):

| Bug ID | Subsystem in `Vortex` | Injected Fault Mechanism | SVA Rule on M4 GPU That Catches It |
| :--- | :--- | :--- | :--- |
| `BUG-1` | AXI / Memory Crossbar | Drop `mem_rsp_ready` credit counter increment when 4 clusters collide on bank 0 | `SVA_CREDIT_CONSERVATION`: `outstanding_reqs <= MAX_CREDITS` & response within `2048` cycles |
| `BUG-2` | L2 Cache MSHR | Return stale `rsp_tag` on back-to-back eviction + fill to same set | `SVA_REQ_RSP_TAG_ONEHOT`: every `rsp_valid` matches an active pending `req_tag` |
| `BUG-3` | Global Barrier (`VX_gbar`) | Prematurely release barrier when core 3 stalls on I-cache miss during warp join | `SVA_GBAR_QUORUM`: `gbar_release` implies all participating cores asserted `gbar_req` |
| `BUG-4` | SIMT Warp Scheduler | Mask update race causing 1 warp to livelock (`active && !issued` for `> 4096` cycles) | `SVA_WARP_PROGRESS`: `warp_active` must issue $\ge 1$ instruction within `4096` cycles |

**Measurements (`Arm C2 Full VCD/FST` vs. `Arm T1 UMA Flight Recorder`):**
* Time-to-bug-detection (seconds)
* Exact trigger `(cycle, cluster_id, core_id, rule_id)` accuracy
* Total SSD bytes written (`GB` for full trace vs. `MB` for E-core `zstd`-compressed `[-32768, +8192]` cycle failure window).

*As run (see README §7): all four faults were detected in 20/20 `T1` runs with the expected rule, location and cycle; the window is 24-26 MB against 280-295 GB of VCD (99.991% less), and detection takes 137 s against about 610 s. Departures: the rules read 88 tap registers added to the RTL and are hand-written monitors, not compiled SVA; `BUG-1` is a dropped last-level-cache response (Vortex has no credit counter) and the `MAX_CREDITS` check was left off; the workload is `workloads/uma_stress`, not `sgemm`; `C2` has one run per bug; the design's own assertions were disabled, and with them on they stop `BUG-2` before a window is written.*

---

### Phase 4: Execute Experiment 3 — Zero-Overhead Spatio-Temporal Power & Stall Heatmap
1. On `S3` (16-core Vortex running `sgemm` followed by `sort`), configure the Metal offload kernel to also write a compact `[num_epochs][16_cores + 4_L2_banks + 1_L3]` matrix of:
   * Per-block bit-toggle density (dynamic switching power proxy, matching SAIF)
   * Per-core pipeline stall ratio & memory backpressure ratio
2. Export a 2D spatio-temporal heatmap (`X = Cycle Epoch`, `Y = SoC Unit (Cores 0..15, L2 0..3, L3, NoC)`, `Color = Switching Activity / Stall %`) and verify `< 2%` runtime delta over bare `Arm C0`.

*As run (see README §8): `T1` with the heat matrix is +1.02% over `C0` (95% CI +0.63% to +1.40%, 20 paired blocks), and the matrix itself adds nothing measurable. The units are 16 cores, 4 L2 and L3; no signal fell into a "NoC" row. Stall ratios come from the scheduler's warp masks and the cache banks' `pipe_stall`, pinned into the row without changing the RTL. GPU toggles agree with SAIF on the 11,052 captured bits SAIF traces, up to a fixed start-up offset; the other 14,139 are checked against the CPU reference only. `sgemm` and `sort` are separate runs.*

---

### Phase 5: Statistical Analysis & Publication Figures
1. Fit a mixed/blocked ANOVA (or non-parametric Friedman + paired Wilcoxon / paired bootstrap CIs across the $B = 5$ blocks) reporting:
   * Geometric-mean speedup and **95% confidence intervals** (`Arm T1` vs. `C1`, `C2`, and `C3` copy-ablation)
   * Verification overhead `%` relative to bare `Arm C0`: $\text{Overhead} = \frac{T_{\text{T1}} - T_{\text{C0}}}{T_{\text{C0}}} \times 100\%$
2. Generate the 4 paper figures:
   * **Fig. 1:** System architecture diagram (4 P-cores $\rightarrow$ 24 GB UMA Triple Ring Buffer $\rightarrow$ 10-core M4 GPU + 6 E-core `zstd` Flight Recorder).
   * **Fig. 2:** Grouped bar chart of simulation kHz across `S1 (1-core)`, `S2 (4-core)`, `S3 (16-core)` for all 5 arms (`C0, C1, C2, C3, T1`) with 95% error bars.
   * **Fig. 3:** The "Flat Line vs. Cliff" curve (`0` to `32,768` live SVA rules on 16-core Vortex).
   * **Fig. 4:** Table + spatio-temporal 16-core switching/stall heatmap + 4-bug Flight-Recorder disk I/O comparison (`GB` $\rightarrow$ `MB`).
