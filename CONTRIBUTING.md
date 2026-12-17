# Contributing

Thanks for looking. This is a small research code base; the bar for a change is that it is tested and that any number it produces can be regenerated.

## Before you open a pull request

- `make test` passes (103 cases at the time of writing). A change to a kernel or to the CPU reference needs a case in `tests/test_uma_pipe.cpp` that compares all three evaluators against the brute-force oracle.
- `make example` still prints one failure at cycle 50004.
- If you change `scripts/gen_probes.py`, check that its output for an existing model is unchanged unless the change is the point.

## Results

Files under `results/` are produced by the scripts in `scripts/` and are not edited by hand. If you rerun an experiment, say on what machine and commit the per-run CSV together with the summary.

## Good first contributions

- The Vortex assertion comparison (`scripts/exp7_sva.py`) on a second program, or with the field rules translated. On CVA6 it has been run with every rule shape (`bugstudy/cost.py`).
- A better source of rules: conditional or formally proven ones, or mining on random programs. Filtering the mined rules by evidence was tried and failed (see `bugstudy/falsealarms/`).
- A backend other than Metal.

## Reporting a problem

Open an issue with the macOS version, the chip, the Verilator version and the output of `make test`.
