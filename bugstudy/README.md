# Real bugs in other designs

Do large sets of mined rules, checked on the GPU, catch real bugs outside Vortex?
Pass marks were written first, in [PLAN.md](PLAN.md). **Two of four were met.**

| Mark | Needed | Measured | Met |
|---|---|---|---|
| B1 catches bugs before the program goes wrong | at least half | 22 of 48 (46%) | **no** |
| B2 a random 512 rules catch at most half as many | at most 11 | 1 (median of 100 draws, range 0 to 3) | yes |
| B3 tests left out of mining that raise a false alarm | at most 20% | 48%, 47% (CVA6), 60% (BlackParrot) | **no** |
| B4 all rules cheaper on the GPU than compiled in | intervals apart | 1.14x [1.13, 1.15] against 8.43x [8.37, 8.49] | yes |

In short: a large rule count is what finds the bugs, and only the GPU makes it
affordable, but the alarms are too noisy to use as they are. A later attempt to
filter the noise out failed, and showed that much of the catching is done by weak,
coincidental rules: see [falsealarms/](falsealarms/README.md).

## Designs and bugs

- **CVA6**, commit a40ea343, two configurations, about 72,000 bits captured per cycle.
- **BlackParrot**, commit 4a2cef1c, one core (44,000 bits). The four-core version
  (213,000 bits) was used to look for bugs, but no bug appeared only there, so no
  rules were mined on it.

`campaign.py` undid every RTL commit in a date range, one at a time, on the current
version and ran the test suite. Nothing was picked by hand.

| | CVA6 | BlackParrot |
|---|---|---|
| Commits tried | 107 | 48 |
| A test fails without the commit | 35 | 14 |
| No test notices | 48 | 20 |
| Cannot be undone on its own | 20 | 13 |
| Does not build | 4 | 1 |

One of the 35 is not a fix (3cdb64b1 removes an assertion) and was dropped: 48 bugs.

## Detection

Rules were mined on the buggy build from the tests that still pass on it. About
600,000 to 770,000 candidates per configuration leave 57,000 to 80,000 rules. An
alarm counts as real when the rule fails on the buggy build and not on the fixed
build running the same test, before the program retires an instruction the fixed
build never reaches.

| | Bugs | Caught | Caught at any time before the test ends |
|---|---|---|---|
| CVA6 | 34 | 15 | 19 |
| BlackParrot | 14 | 7 | 14 |
| Both | 48 | 22 | 33 |

The last column is inflated: it includes alarms caused by the test's own failure code.

| Rules used (random subset) | 64 | 512 | 4,096 | 16,384 | all |
|---|---|---|---|---|---|
| Bugs caught (median of 100 draws) | 0 | 1 | 5 | 13 | 22 |

CVA6's own assertions fire on 1 of its 34 bugs (398727c7), one the mined rules miss.
BlackParrot was built without its assertions, as its own Makefile does.

## Cost

CVA6, `bench_mm` (355,819 cycles), 8 blocks in random order, Apple M-series Mac.
Ratios are against the same simulator with no rules.

| Rules | GPU | Compiled by Verilator |
|---|---|---|
| 512 | 1.11x | 1.09x |
| 4,096 | 1.12x | 1.55x |
| 71,406 | 1.14x | 8.43x |

On 2,753 rules chosen because they fail somewhere, the two flag the same rules on
all four programs tried.

## Limits

- **Noise.** On the triggering test the median bug has 20 false alarms; a caught bug has
  a median of 3.5 real ones. Only 2 of the 22 caught bugs come with no false alarm. Telling
  them apart here used the fixed design, which a user would not have.
- **A departure from the plan.** Candidates were drawn from bits that toggle on the
  fixed build in any test, triggers included. Dropping every rule that could have gained
  from this (`leak.py`) still leaves 22 bugs caught.
- **Close calls.** In 8 of the 22 the first real alarm comes 25 cycles or less before
  the program goes wrong, so the processor may already have been fetching the wrong path.
  14 have a wider margin.
- The bugs are ones a directed test now exposes. Nothing here shows that rules would
  find a bug no test triggers.
- Undoing one commit on today's code is not exactly the historical bug.
- False alarms per left-out test are counted from one pass over all tests.

## Files

`campaign.py` finds the bugs, `mine.py` and `study.py` mine and test, `bugs.py` runs
all of them, `analyse.py` gives the numbers above, `cost.py` the timing. Data is in
`results/`.
