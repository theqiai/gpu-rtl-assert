<h1 align="center">gpu-rtl-assert</h1>

<p align="center">
  <b>Check tens of thousands of rules on the GPU while your RTL simulation keeps running.</b><br>
  A zero-copy capture and checking pipeline for Verilator on Apple silicon (UMA-VerifyPipe).
</p>

<p align="center">
  <a href="paper/gpu-rtl-assert.pdf"><img alt="Technical report" src="https://img.shields.io/badge/paper-technical%20report-b31b1b"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
  <img alt="Platform: macOS arm64" src="https://img.shields.io/badge/platform-macOS%20arm64%20%7C%20Metal-lightgrey">
  <img alt="Tests: 103 cases" src="https://img.shields.io/badge/unit%20tests-103%20cases-brightgreen">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="paper/gpu-rtl-assert.pdf">Paper</a> ·
  <a href="docs/study.md">Full lab record</a>
</p>

---

RTL simulation depends on tracing, coverage and assertions, and all three slow it down. `gpu-rtl-assert` moves that work off the simulator thread. The Verilated model copies one row of design state per clock cycle into a ring buffer that the CPU and the integrated GPU both address. Metal compute kernels count toggles and check rules on full chunks while the simulator carries on.

<p align="center">
  <img src="assets/rule_sweep.svg" alt="Simulation speed against rule count: flat with rules on the GPU, falling for assertions compiled by Verilator and faster still for a per-cycle CPU loop" width="720">
</p>
<p align="center"><em>16-core Vortex GPGPU model, <code>sgemm</code>, median of 5 runs. With the rules on the GPU, speed does not depend on how many there are; below about a thousand rules, assertions compiled by Verilator are cheaper.</em></p>

## Highlights

- **3.2% overhead** (95% CI 2.3 to 4.0%) on a 16-core Vortex model with 4,096 live rules, against the unmodified simulator.
- **Flat in rule count.** Wall time moves by at most 0.2% between 0 and 32,768 rules.
- **Compared with Verilator's own assertions.** The same 13,698 mined rules compiled into the model as SystemVerilog assertions cost 17.9%; on the GPU they cost 2.2%. Below about a thousand rules the compiled assertions win. Both flag exactly the same rules.
- **No rebuild to change rules.** A rule set is a file read at start-up.
- **No RTL changes.** A generator reads the Verilated model and emits the capture function. The instrumented and the bare simulator run the same model.
- **Flight recorder.** On a failure, a 24 MB window around the failing cycle is on disk 0.45 s later. A full VCD of the same run is 280 to 295 GB.
- **Checked three ways.** GPU kernels, an independent CPU evaluator and a brute-force oracle agree on 103 unit-test cases and on real Vortex traffic.
- **Data and scripts included.** The repository has the run schedules, per-run data for every table, and the scripts that regenerate them.

This is an engineering project and a measured study, not a new verification method. Monitoring a CPU program from a GPU, mining invariants on a GPU, and scoring mined assertions by bit-flip injection all have prior work, cited in the [report](paper/gpu-rtl-assert.pdf).

## Quick start

Requirements: an Apple-silicon Mac, Xcode command-line tools, and `zstd` (`brew install zstd`).

```bash
git clone https://github.com/theqiai/gpu-rtl-assert.git
cd gpu-rtl-assert
make test      # 103 cases: CPU reference, GPU zero-copy and GPU copy against an oracle
make example   # one rule, one injected failure, about 30 lines of code
```

`make example` prints:

```
requests checked: 12500
failures: 1
first failure reported at cycle 50004 (request at cycle 50000)
```

### Using the library

```cpp
#include "uma_verify_pipe.h"

uma_rule_t rule = {};
rule.kind   = UMA_RULE_RESPONSE;          // every req is followed by an ack
rule.a_word = 0; rule.a_mask = 1u << 0;   // req: word 0, bit 0
rule.b_word = 0; rule.b_mask = 1u << 1;   // ack: word 0, bit 1
rule.window = 4;                          // within 4 cycles

uma_config_t cfg = {};
cfg.mode = UMA_MODE_GPU_ZEROCOPY;
cfg.words = 1;  cfg.snaps_per_chunk = 16384;  cfg.num_chunks = 3;
cfg.num_rules = 1;  cfg.rules = &rule;
uma_pipe_t* pipe = uma_create(&cfg);

for (/* every clock cycle */) {
  uma_slot(pipe)[0] = /* your signals, packed */;
  uma_commit(pipe);                       // hands a full chunk to the GPU, does not wait
}
uma_finish(pipe);
const uma_rule_result_t* r = uma_rule_results(pipe);   // hits, fails, first_fail
```

The full program is [`examples/minimal.cpp`](examples/minimal.cpp). Rule and monitor semantics are defined at the top of [`include/uma_verify_pipe.h`](include/uma_verify_pipe.h).

### Rule shapes

| Kind | Holds when |
| :--- | :--- |
| `RESPONSE` | after bit A, bit B within 1 to 15 cycles |
| `STABLE` | after bit A, field B unchanged for 1 to 15 cycles |
| `NEVER` | bits A and B are never set together |
| `ONEHOT`, `ONEHOT0` | exactly one, or at most one, bit of a field is set |
| `EQUAL` | a field equals a second field as it was *D* cycles earlier |
| `COPY` | whenever a field changes, it changes to what a second field held *D* cycles earlier |

Fields are 1 to 4,096 bits at any bit offset. Properties that need state (request and response tags, quorum, progress) are written as small monitors, each run by one GPU thread.

### On a real design

The study runs on the [Vortex](https://github.com/vortexgpgpu/vortex) RISC-V GPGPU, checked out next to this repository. The patches in [`patches/`](patches) make Vortex build natively on macOS arm64 and add the hook.

```bash
scripts/vortex_toolchain_macos.sh all
git -C ../vortex apply "$PWD/patches/vortex-macos-arm64.patch"
git -C ../vortex/third_party/ramulator apply "$PWD/patches/ramulator-apple-clang.patch"
scripts/phase0_baseline.sh     # sgemm on 1, 4 and 16 cores, bare Verilator
scripts/phase1_gate.sh         # GPU against CPU on real traffic: zero mismatches
```

Commands for every experiment, with run times and disk needs, are in [Section 10 of the lab record](docs/study.md#10-quick-start).

## How it works

<p align="center">
  <img src="assets/uma_verify_pipe_3d.jpg" alt="Illustration of the pipeline: CPU cores write into a shared ring, the GPU sweeps full chunks" width="82%">
</p>
<p align="center"><em>Illustration. The measured figures are in the tables below, not in the picture.</em></p>

1. **Capture.** `scripts/gen_probes.py` parses the Verilated root class and emits `uma_probe_pack()`, which copies a chosen subset of the model's state into one row per cycle. Adjacent members go in one `memcpy`.
2. **Ring.** Three chunks of 16,384 rows in Metal shared storage. A full chunk is committed asynchronously. The simulator blocks only if the chunk it needs next is still on the GPU, which never took more than 0.1 ms in a timed run.
3. **Kernels.** Toggle counters are bit-sliced. Rules run in two passes: every distinct term becomes a bitstream, then each rule is evaluated 32 cycles at a time on two bitstreams. 32,768 rules take about 18 ms of GPU time per chunk.
4. **Flight recorder.** When a rule or monitor fails, the rows around the failing cycle are copied out of the ring and compressed with zstd on background threads.

## Results

All measurements are on one Apple M4 Mac mini (24 GB) with Verilator 5.054 and a single-threaded model. Intervals are 95% confidence intervals, paired within blocks.

**Overhead against the bare simulator** (three workloads, 15 pairs per cell)

| Vortex size | GPU pipeline, 4,096 rules | Copy instead of zero-copy | SAIF trace | VCD + rules on CPU |
| :--- | ---: | ---: | ---: | ---: |
| 1 core | +11.7% [10.9, 12.5] | +0.5% more | 13.5x | 12.4x |
| 4 cores, L2 | +4.2% [2.1, 6.4] | +1.0% more | 7.0x | 4.0x |
| 16 cores, L2, L3 | +3.2% [2.3, 4.0] | +1.0% more | 5.7x | 3.7x |

**Against assertions compiled by Verilator** (16-core model, `sgemm`, mined rules, wall time against no rules, 5 blocks)

| Rules | On the GPU | Compiled assertions | CPU loop |
| ---: | ---: | ---: | ---: |
| 64 | +2.2% [1.6, 2.9] | +0.5% [-0.3, 1.4] | +6.7% [5.4, 8.1] |
| 512 | +2.3% [1.6, 3.0] | +0.4% [-0.3, 1.1] | +7.0% [6.2, 7.8] |
| 4,096 | +2.5% [1.3, 3.7] | +6.0% [5.5, 6.6] | +17.4% [16.8, 18.0] |
| 13,698 | +2.2% [1.3, 3.2] | +17.9% [14.2, 21.8] | +53.3% [52.4, 54.3] |

The lines cross between 512 and 4,096 rules. Run in the same simulation, the GPU and the assertions flag exactly the same rules on three programs (checked on the 4,886 rules whose signals are in that build's captured row). Reproduce with `python3 scripts/exp7_sva.py probe`, then `build`, `check`, `run`, `summarize`.

**Flight recorder** (four hand-written faults, each armed after two million cycles)

| | GPU pipeline | VCD + rules on CPU |
| :--- | ---: | ---: |
| Faults found at the injected location | 4 of 4, in 20 of 20 runs | 4 of 4 |
| Time to detection | 137 s | 595 to 625 s |
| Bytes on disk | 24 to 26 MB | 280 to 295 GB |

**Mined rules under fault injection** (1,000 single-bit upsets in core pipeline registers; 76 had any effect, 51 broke the program)

| Detector | Program-breaking faults caught |
| :--- | ---: |
| 13,819 mined two-bit rules | 22 of 51 |
| Vortex's own RTL assertions | 8 of 51 |
| 34,063 mined field rules (`COPY`, `EQUAL`, one-hot) | 49 of 51 |

Screening the 548,132 candidate two-bit rules took 34 simulator runs and under three minutes.

**Real bugs in two other designs** (CVA6 and BlackParrot; 48 fixed bugs brought back by undoing upstream commits one at a time)

| Pass mark, written first | Measured | Met |
| :--- | ---: | :--- |
| Catches at least half the bugs before the program goes wrong | 22 of 48 | **no** |
| A random 512 rules catch at most half as many as all rules | 1 against 22 | yes |
| At most 20% of unseen tests raise a false alarm | 47 to 60% | **no** |
| Cheaper than compiled assertions, 71,406 rules on CVA6 | 1.14x against 8.43x run time | yes |

Finding the bugs takes a large rule count, but the alarms are too noisy to use as they are: the median bug comes with 20 false ones. Method, data and limits are in [`bugstudy/`](bugstudy/README.md).

**Filtering the false alarms did not work.** Keeping only rules with strong evidence behind them brings false alarms down to about 20% of unseen tests, but on held-out bugs it catches 0 of the 11 that all rules catch. Most rules that catch a bug hold by coincidence, and break just as easily when a correct design does something new. See [`bugstudy/falsealarms/`](bugstudy/falsealarms/README.md).

<p align="center">
  <img src="assets/exp3_heatmap.svg" alt="Per-epoch switching activity and stall ratios for every unit of the 16-core model" width="92%">
</p>
<p align="center"><em>Activity and stall map of the 16-core model, computed on the GPU for about 1% of wall time.</em></p>

## Limitations

Read these before relying on any number above. The [report](paper/gpu-rtl-assert.pdf) and the [lab record](docs/study.md) give the detail.

- **It only pays for large rule sets.** Below about a thousand rules, assertions compiled by Verilator are cheaper than capturing for the GPU. The assertion comparison is one simulator and one program on each of two designs.
- **Zero-copy barely matters at these row sizes.** Copying each chunk to the GPU costs about 1%. The hypothesis that it would be clearly slower was not supported.
- **One machine, Metal only.** The overhead, flight-recorder and fault-injection results are on Vortex alone; CVA6 and BlackParrot were used only for the real-bug study.
- **Mined rules are noisy on real bugs.** They caught 22 of 48, and about half of unseen tests raised a false alarm. Filtering by evidence cut the false alarms but lost the catches too.
- **The fault result is close to circular.** A flipped pipeline-register bit is exactly what a `COPY` rule forbids; a parity bit per register would do as well. Mined rules are likely invariants: 16 to 22% of them fail on a program they were not mined on.
- **Low overhead is for a narrow row.** The 3.2% figure captures 16 KB of control state per cycle. The 244 KB row the field rules need was timed once, not benchmarked.
- **A failure is reported at the end of its 16,384-cycle chunk,** not at its cycle.
- **No SVA compiler.** Rules are fixed shapes plus hand-written monitors.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `include/`, `src/` | the library: C API, Metal kernels, CPU reference |
| `tests/`, `examples/`, `benchmarks/` | unit tests against a brute-force oracle, a minimal example, kernel timings |
| `scripts/` | probe generator, build and run scripts for every experiment, summarisers |
| `patches/` | changes to Vortex: macOS build, hook, fault sites |
| `schedules/` | randomised run orders used for the timed experiments |
| `results/` | per-run data and summaries behind every table |
| `bugstudy/` | real bugs in CVA6 and BlackParrot: plan, scripts, data |
| `paper/` | technical report, LaTeX source and PDF |
| `docs/` | full lab record and project page |

## Citing

```bibtex
@techreport{shen2026gpurtlassert,
  author      = {Tianqi Shen},
  title       = {Checking Rules on the {GPU} Beside a Live {RTL} Simulation:
                 A Zero-Copy Pipeline on Unified Memory},
  institution = {University of Southern California},
  year        = {2026},
  url         = {https://github.com/theqiai/gpu-rtl-assert}
}
```

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). The most useful contributions right now are a better source of rules than mining two-signal pairs (conditional or formally proven rules, for example) and a backend other than Metal.

## License

Apache License 2.0, see [LICENSE](LICENSE). The files in `patches/` are changes to [Vortex](https://github.com/vortexgpgpu/vortex) and its Ramulator dependency, which carry their own licenses.
