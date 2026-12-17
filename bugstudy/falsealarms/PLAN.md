# Can the false alarms be cut without losing the bugs?

Written 2026-12-16, after the bug study and before any filter was tried. Known at
this point: the totals in `../README.md` and the per-bug alarm counts in
`../results/bugs.csv`. Not known: which rule shapes or which rules the false
alarms come from.

## Idea

A rule that never failed but was only put to the test in a few programs is weak
evidence. A user can measure this without a fixed design: rules that failed in
exactly one mining test are the false alarms that test would have raised had it
been left out. So filters may use **only the mining tests on the build at hand**:

- *support*: in how many mining tests the rule was exercised;
- rule shape, and the failure rate of its shape and support measured as above;
- thresholds set so that the estimated share of tests with an alarm meets a target.

A filter never sees the fixed build, the failing test, or which alarms were real.

## Split

- **Tuning**: half of the 34 CVA6 bugs (17, drawn with seed 20261217) and the
  tests of the first CVA6 configuration (rva23).
- **Held out**: the other 17 CVA6 bugs, all 14 BlackParrot bugs, and the tests of
  the other two configurations (perf64, bp1). Looked at once, with one filter
  fixed and written down here first.

## Measures

- *Unseen tests with a false alarm*: 10-fold cross-validation on the fixed build.
  Mining **and** setting the threshold use nine tenths, the last tenth is scored.
- *Caught*: as in the study, a real alarm before the program diverges.
- *Alarms to read*: all alarms on the failing test, real and false.

## Pass marks, on held-out data

- **F1**: at most 20% of unseen tests raise a false alarm, in perf64 and in bp1.
- **F2**: at least 75% of the held-out bugs that all rules catch are still caught.
- **F3**: in at least half of the bugs still caught, real alarms are at least half
  of all alarms on the failing test.

All three are needed for "usable". Anything less is reported as it is.

## Fixed before the held-out data was read

Tried on the tuning half: minimum support; expected chance failures (two scores); a
logistic model of these; how often a signal's other rules break late; and a wider
candidate set, 32 partners per bit kept only if chance should have broken the rule.
At a 20% target all the filters kept 1 to 5 of the 11 tuning bugs that all rules
catch. The wider candidate set caught fewer bugs than the first one and was dropped.

**The filter (`chance`)**. For a two-bit rule, the failures expected in each mining
test if its two signals moved independently, summed over tests as log(1 + x); for a
field rule, the number of tests that exercised it. The cut is the smallest at which
at most **18%** of the mining tests would have raised an alarm if left out (18 and
not 20 because the cross-validated rate runs about even with the target).

Also reported on the held-out data, as context and not as marks: the same filter
with a 30% target, all rules, and a random subset of the same size as the filtered set.

**Expectation, from the tuning half:** F1 met narrowly, F2 missed clearly (4 of 11 is
36%), F3 met on few bugs.
