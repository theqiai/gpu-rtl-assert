# Can the false alarms be cut without losing the bugs?

**No, not by choosing better-supported rules.** The filter does cut false alarms to
about one unseen test in five, but on bugs it was not tuned on it catches **none of
the 11** that all rules catch. The plan and the filter were fixed first, in
[PLAN.md](PLAN.md).

| Mark, on held-out data | Needed | Measured | Met |
|---|---|---|---|
| F1 unseen tests with a false alarm | at most 20% | CVA6 perf64 56 of 289 (19.4%), BlackParrot 37 of 183 (20.2%) | **no**, by one test |
| F2 bugs still caught | at least 75% of 11 | 0 of 11 | **no** |
| F3 real alarms at least half, in caught bugs | half of them | nothing caught | **no** |

## The filter

A rule that never failed may only have lacked the chance. For each rule the mining
tests give the number of failures to expect if its two signals moved independently.
Rules with little such evidence are dropped until few enough mining tests would have
raised an alarm had they been left out. Nothing here needs a fixed design.

| | Rules (median) | Unseen tests alarmed: rva23 / perf64 / BlackParrot | Tuning: caught of 17 | Held out: caught of 31 | Held out: random subset of the same size |
|---|---|---|---|---|---|
| All rules | 67,099 | 54% / 51% / 62% | 11 | 11 | 11 |
| Filter, 30% target | 8,843 | 29% / 32% / 31% | 6 | 1 | 6 |
| Filter, 18% target | 3,917 | 18% / 19% / 20% | 3 | 0 | 4 |

False-alarm rates are 10-fold cross-validation, with mining and the cut redone in
each fold; they run a little above the leave-one-out rates in `../README.md`. Rule
counts are for the held-out bugs. The last column adds the medians of 100 draws for
CVA6 and BlackParrot. The draws range widely (0 to 5 for BlackParrot at 18%), so the
filter is *no better than* chance at keeping the useful rules; that it is worse is
not shown.

The false-alarm half does work: the rate an engineer asks for is close to the rate
they get, on two configurations it was not tuned on.

## Why

The rules that catch bugs are mostly not well supported (`why.py`, looked at after
the held-out test). The 18% cut keeps about the best 6% of the rules; in only 4 of
the 22 caught bugs does the best bug-catching rule rank near there or above (top 6%).
A typical one holds because two signals rarely met in the tests. A bug drives the
design into a new situation and such a rule breaks; so does a correct design in a new
situation. The mining tests do not tell the two apart.

This also changes how to read the bug study. "Many rules are needed" is true, but much
of the effect is many weak rules covering many situations, not many real properties of
the design.

## Also tried, on the tuning bugs only

- **More strong rules.** 3.9 million candidates per build, 32 partners for each bit,
  kept only if chance should have broken them: 28,000 rules (median), far better
  supported. They caught 6 of 17 unfiltered, against 11 for the first set, and
  1 at the 18% target.
- **Minimum number of tests, a logistic model, the history of a signal's other rules**:
  1 to 5 of 11 at a 20% target.
- **More tests.** With no filter, going from 160 to 300 mining tests lowers the unseen
  tests that alarm from 71% to 49%. It helps, but slowly.

## Limits

- 31 held-out bugs, of which 11 could be caught at all.
- The totals per bug were known from the first study when the filter was designed.
- Candidate bits still come from the fixed build, as in the first study.
- The chance model treats signals as independent, which registers rarely are.
- Not tried: rules with a condition attached, rules proven by a formal tool, and
  random program generation for mining.

## Files

`collect.py` and `activity.py` gather the evidence, `evidence.py` and `filt.py` are the
filters, `cvrun.py`, `bugeval.py` and `control.py` give the tables, `wide.py` is the
larger candidate set, `curve.py` the effect of more tests, `why.py` the ranking.
