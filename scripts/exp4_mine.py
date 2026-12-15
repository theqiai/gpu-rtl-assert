#!/usr/bin/env python3
"""
Rule-mining study, part 1 (README §9): derive real temporal rules for Vortex
from its own behaviour, instead of the synthetic ones of Experiment 1.

  candidates  Pairs of captured bits that belong to the same module instance
              (so a rule relates signals that sit together in the design), in
              the four shapes the GPU rule kernel evaluates:
                NEVER      a and b are never 1 in the same cycle
                RESPONSE/1 if a is 1, b is 1 in the next cycle
                RESPONSE/4 if a is 1, b is 1 within the next 4 cycles
                STABLE/1   if a is 1, b does not change in the next cycle
  mine        Every candidate is checked by the GPU on fault-free runs of the
              mining programs. A candidate is kept if it never failed, was
              exercised at least MIN_HITS times in each program, and both of
              its bits toggled in each program (so it is not true only because
              a signal is constant).
  validate    The survivors are run on further fault-free programs; any rule
              that fails there is dropped.
  select      At most MAX_RULES of what is left, spread evenly over module
              instances, become the rule set: results/exp4_rules.csv and the
              rule file the hook reads.
  heldout     The rule set is run on programs used in neither step. Rules that
              fail there are reported (they are not invariants) and are NOT
              removed: this is the measurement of how well mining generalises.

These are likely invariants, not proven ones. Standard library only.
Usage: scripts/exp4_mine.py [candidates|mine|validate|select|heldout|all]
"""

import collections
import concurrent.futures
import csv
import os
import random
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VORTEX_HOME = os.environ.get("VORTEX_HOME", os.path.join(os.path.dirname(REPO), "vortex"))
BUILD = os.path.join(VORTEX_HOME, "build-uma", "S3_16core_L2_L3.real.uma")
OBJ = os.path.join(BUILD, "sw", "runtime", "librtlsim.so.obj_dir")
RAW = os.path.join(REPO, "results", "raw", "exp4")
SEED = 20261214
PARTNERS = 8            # partner bits drawn per bit inside its instance
BATCH = 32768           # rules per simulator run
MIN_HITS = 50
MAX_RULES = 32768
MAX_CYCLES = 1000000
JOBS = 4

MINE = [("sgemm_n64", "sgemm", "-n64"), ("sort_n2", "sort", "-n2")]
VALIDATE = [("vecadd_n32768", "vecadd", "-n32768"), ("sgemv", "sgemv", None)]
HELDOUT = [("sgemm_n96", "sgemm", "-n96"), ("sort_n3", "sort", "-n3"), ("conv3", "conv3", None),
           ("relu_n32768", "relu", "-n32768"), ("diverge", "diverge", None), ("bfs", "bfs", None),
           ("stencil3d", "stencil3d", None)]
KINDS = {"NEVER": 2, "RESPONSE": 0, "STABLE": 1}


def run(tag, binary, arg, rule_file, extra_env=None):
    """One fault-free simulator run; returns (log text, path prefix of its outputs)."""
    out = os.path.join(RAW, "runs", tag)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UMA_")}
    env.update({"DYLD_LIBRARY_PATH": os.path.join(BUILD, "sw", "runtime"), "VORTEX_DRIVER": "rtlsim",
                "UMA_MODE": "gpu", "UMA_RULE_FILE": rule_file, "UMA_OUT": out, "UMA_MAX_CYCLES": str(MAX_CYCLES)})
    env.update(extra_env or {})
    cmd = ["./" + binary] + ([arg] if arg else [])
    with open(out + ".log", "w") as log:
        subprocess.run(cmd, cwd=os.path.join(BUILD, "tests", "regression", binary), env=env, stdout=log,
                       stderr=subprocess.STDOUT, timeout=3600)
    return open(out + ".log", errors="replace").read(), out


def status(text):
    m = re.search(r"^UMA: .*? cycles=(\d+) .*gpu_error=(\d+)", text, re.M)
    if not m or m.group(2) != "0":
        return "FAILED", 0
    if re.search(r"^PASSED!", text, re.M):
        return "PASSED", int(m.group(1))
    return ("STOPPED" if int(m.group(1)) >= MAX_CYCLES else "FAILED"), int(m.group(1))


def bits():
    """Captured bits: (word, bit, instance path, 'leaf[i]')."""
    out = []
    for r in csv.DictReader(open(os.path.join(OBJ, "uma_probes.csv"))):
        path, _, leaf = r["signal"].rpartition("__DOT__")
        for i in range(int(r["width"])):
            out.append((int(r["word"]), int(r["shift"]) + i, path, "%s[%d]" % (leaf, i)))
    return out


def write_rules(path, rules):
    with open(path, "w") as f:
        for kind, window, a, b in rules:
            f.write("%d %d %d %d %d %d\n" % (KINDS[kind], window, a[0], 1 << a[1], b[0], 1 << b[1]))


def load(name):
    """A stage's rule list: [(kind, window, a index, b index)] over bits()."""
    return [(r[0], int(r[1]), int(r[2]), int(r[3])) for r in csv.reader(open(os.path.join(RAW, name + ".csv")))]


def save(name, rules):
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, name + ".csv"), "w", newline="") as f:
        csv.writer(f).writerows(rules)


def evaluate(stage, rules, programs, B):
    """Runs `rules` in batches on every program. Returns per-rule (hits, fails)
    per program, the set of bits that toggled per program, and run statuses."""
    jobs = []
    for p, (tag, binary, arg) in enumerate(programs):
        for k in range(0, len(rules), BATCH):
            jobs.append((p, k, tag, binary, arg))
    res = [[None] * len(rules) for _ in programs]
    toggled = [set() for _ in programs]
    stat = {}

    def one(job):
        p, k, tag, binary, arg = job
        name = "%s_%s_%04d" % (stage, tag, k // BATCH)
        rf = os.path.join(RAW, "runs", name + ".rules.txt")
        os.makedirs(os.path.dirname(rf), exist_ok=True)
        write_rules(rf, [(kind, w, B[a][:2], B[b][:2]) for kind, w, a, b in rules[k:k + BATCH]])
        text, out = run(name, binary, arg, rf)
        st, cycles = status(text)
        rows = [(int(r["hits"]), int(r["fails"])) for r in csv.DictReader(open(out + ".rules.csv"))]
        tog = set()
        if k == 0:
            for r in csv.DictReader(open(out + ".toggles.csv")):
                if r["toggles"] != "0":
                    tog.add((int(r["word"]), int(r["bit"])))
        for ext in (".rules.csv", ".toggles.csv", ".rules.txt"):
            os.remove(out + ext)
        return p, k, tag, st, cycles, rows, tog

    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        for p, k, tag, st, cycles, rows, tog in pool.map(one, jobs):
            if st == "FAILED" or len(rows) != len(rules[k:k + BATCH]):
                sys.exit("%s: run %s batch %d %s" % (stage, tag, k // BATCH, st))
            res[p][k:k + len(rows)] = rows
            if k == 0:
                toggled[p] = tog
                stat[tag] = (st, cycles)
    for tag, (st, cycles) in stat.items():
        print("  %-9s %-18s %-7s %d cycles" % (stage, tag, st, cycles), flush=True)
    return res, toggled, stat


def candidates(B):
    rng = random.Random(SEED)
    by_inst = collections.defaultdict(list)
    for i, b in enumerate(B):
        by_inst[b[2]].append(i)
    rules, seen = [], set()
    for inst in sorted(by_inst):
        idx = by_inst[inst]
        if len(idx) < 2:
            continue
        for a in idx:
            others = [x for x in idx if x != a]
            for b in rng.sample(others, min(PARTNERS, len(others))):
                if (min(a, b), max(a, b)) not in seen:
                    seen.add((min(a, b), max(a, b)))
                    rules.append(("NEVER", 1, min(a, b), max(a, b)))
                rules.append(("RESPONSE", 1, a, b))
                rules.append(("RESPONSE", 4, a, b))
                rules.append(("STABLE", 1, a, b))
    save("candidates", rules)
    print("candidates: %d bits in %d instances -> %d candidate rules" % (
        len(B), sum(1 for v in by_inst.values() if len(v) > 1), len(rules)))
    return rules


def mine(B):
    rules = load("candidates")
    res, toggled, _ = evaluate("mine", rules, MINE, B)
    kept, why = [], collections.Counter()
    for i, r in enumerate(rules):
        a, b = B[r[2]][:2], B[r[3]][:2]
        if any(res[p][i][1] for p in range(len(MINE))):
            why["failed"] += 1
        elif any(res[p][i][0] < MIN_HITS for p in range(len(MINE))):
            why["exercised fewer than %d times" % MIN_HITS] += 1
        elif any(a not in toggled[p] or b not in toggled[p] for p in range(len(MINE))):
            why["a bit is constant"] += 1
        else:
            kept.append(r + (min(res[p][i][0] for p in range(len(MINE))),))
    save("mined", kept)
    print("mine: %d candidates -> %d kept; dropped: %s" % (len(rules), len(kept), dict(why)))


def validate(B):
    mined = [tuple(r) for r in csv.reader(open(os.path.join(RAW, "mined.csv")))]
    rules = [(r[0], int(r[1]), int(r[2]), int(r[3])) for r in mined]
    res, _, _ = evaluate("validate", rules, VALIDATE, B)
    kept = [m for i, m in enumerate(mined) if not any(res[p][i][1] for p in range(len(VALIDATE)))]
    save("validated", kept)
    print("validate: %d mined -> %d kept (%d failed on %s)" % (
        len(mined), len(kept), len(mined) - len(kept), ", ".join(t for t, _, _ in VALIDATE)))


def select(B):
    rows = [tuple(r) for r in csv.reader(open(os.path.join(RAW, "validated.csv")))]
    rng = random.Random(SEED + 1)
    by_inst = collections.defaultdict(list)
    for r in rows:
        by_inst[B[int(r[2])][2]].append(r)
    for v in by_inst.values():
        rng.shuffle(v)
    chosen = []
    while len(chosen) < MAX_RULES and any(by_inst.values()):
        for inst in sorted(by_inst):
            if by_inst[inst] and len(chosen) < MAX_RULES:
                chosen.append(by_inst[inst].pop())
    chosen.sort(key=lambda r: (int(r[2]), int(r[3]), r[0], int(r[1])))
    save("selected", [r[:4] for r in chosen])
    write_rules(os.path.join(RAW, "rules.txt"), [(r[0], int(r[1]), B[int(r[2])][:2], B[int(r[3])][:2]) for r in chosen])
    units = {}
    for r in csv.DictReader(open(os.path.join(OBJ, "uma_probes.units.csv"))):
        units[r["signal"]] = r["heat_unit"]
    with open(os.path.join(REPO, "results", "exp4_rules.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "kind", "window", "unit", "instance", "a", "b", "min_hits_in_mining"])
        for i, r in enumerate(chosen):
            a, b = B[int(r[2])], B[int(r[3])]
            unit = units.get(a[2] + "__DOT__" + a[3].rsplit("[", 1)[0], "")
            w.writerow([i, r[0], r[1], unit, a[2].split("__DOT__vortex__DOT__")[-1].replace("__DOT__", "."), a[3], b[3], r[4]])
    kinds = collections.Counter("%s/%s" % (r[0], r[1]) for r in chosen)
    print("select: %d validated rules in %d instances -> %d selected (%s) -> results/exp4_rules.csv" % (
        len(rows), len(by_inst), len(chosen), ", ".join("%s %d" % kv for kv in sorted(kinds.items()))))


def heldout(B):
    rules = load("selected")
    res, _, stat = evaluate("heldout", rules, HELDOUT, B)
    bad = set()
    with open(os.path.join(REPO, "results", "exp4_heldout.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "status", "cycles", "rules", "rules_exercised", "rules_failed", "failed_pct"])
        for p, (tag, _, _) in enumerate(HELDOUT):
            failed = [i for i in range(len(rules)) if res[p][i][1]]
            bad.update(failed)
            w.writerow([tag, stat[tag][0], stat[tag][1], len(rules), sum(1 for x in res[p] if x[0]), len(failed),
                        "%.3f" % (100.0 * len(failed) / len(rules))])
        w.writerow(["ANY", "", "", len(rules), "", len(bad), "%.3f" % (100.0 * len(bad) / len(rules))])
    # Mark them in the rule list (column failed_heldout).
    path = os.path.join(REPO, "results", "exp4_rules.csv")
    rows = list(csv.reader(open(path)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows[0][:8] + ["failed_heldout"])
        for r in rows[1:]:
            w.writerow(r[:8] + [int(int(r[0]) in bad)])
    print("heldout: %d of %d rules (%.2f%%) failed on at least one held-out program -> results/exp4_heldout.csv" % (
        len(bad), len(rules), 100.0 * len(bad) / len(rules)))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    B = bits()
    steps = {"candidates": candidates, "mine": mine, "validate": validate, "select": select, "heldout": heldout}
    for name in (steps if what == "all" else [what]):
        steps[name](B)


if __name__ == "__main__":
    main()
