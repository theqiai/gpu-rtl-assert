# Do mined rules catch real bugs in other designs?

Written 2026-12-16 while the bug campaign was running and before any rule was
mined on these designs.

**Question.** The published study shows that a GPU can check tens of thousands of
rules cheaply. It does not show that so many rules are useful. Here the rules meet
real, already fixed bugs in designs other than Vortex.

## Designs and bugs

- CVA6 (application-class RISC-V core, commit a40ea343) in two configurations,
  and BlackParrot (4a2cef1c) if its test programs can be built here.
- Bugs are not hand-picked. `campaign.py` takes every commit to the core RTL since
  2026-10-15, undoes each one alone on the current version, rebuilds, and runs the
  project's own suite. A commit counts as a reproduced bug when a test that
  passes on the current version fails without it. Those tests are its triggers.
- After that, commits that are not functional fixes (features, testbench,
  formatting) are removed by reading them, and the list of removals is reported.
  One bug reproduced in both configurations counts once, in the first.

## Rules

Mined **on the buggy build**, from tests that still pass on it. Triggers are never
used for mining. Candidates, fixed now:

1. two-bit rules as in the Vortex study (`NEVER`, `RESPONSE` 1 and 4, `STABLE` 1)
   between bits of one module instance, partners drawn at random;
2. `ONEHOT` / `ONEHOT0` on every signal of 2 to 64 bits;
3. `COPY` / `EQUAL` proposed from a trace.

Kept: no failure in any mining test, and exercised at least 50 times in total.

## Outcome for one bug

An alarm is a rule that fails on the trigger run. `real alarm` = the rule fails on
the buggy build and does not fail on the fixed build running the same trigger.
`false alarm` = it fails on the fixed build too. Only failures **before** the point
where the program leaves the fixed core's instruction path count for the main
result, because after that the program itself is reporting the error.

- **Caught (strict)**: at least one real alarm before the program diverges.
- **Caught (loose)**: at least one real alarm at any time before the test ends.

## Pass marks

- **B1, catches bugs:** strict catch on at least half of the bugs.
- **B2, the number of rules matters:** a random 512 of the rules (median of 100
  draws) catch at most half as many bugs as the full set.
- **B3, usable:** on the fixed build, at most 20% of tests left out of mining raise
  any false alarm.
- **B4, cost:** with the full rule set the GPU adds less time than the same rules
  compiled by Verilator as assertions, with non-overlapping 95% intervals.

Also reported, no mark: whether the design's own assertions fire on the same runs.
All four are needed for "a large rule count is useful, not just affordable".

## Added before the BlackParrot campaign ran

BlackParrot is included: 183 of its tests pass here on one core and 187 on four
cores. The range is every commit to its RTL since 2026-09-01 (its history is
slower). One core is the first configuration, four cores the second.
