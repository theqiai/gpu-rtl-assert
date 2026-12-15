#!/usr/bin/env python3
"""
Rule-mining study, part 2 (README §9): a random fault-injection campaign that
measures what the mined rule set (scripts/exp4_mine.py) actually catches.

Fault model: a single-event upset. One bit of one pipeline register is inverted
at one clock edge (the Vortex patch gives every VX_pipe_register a one-cycle
mask for this), at a random cycle while the cores are running the program.
Faults are drawn in two strata, because 94% of the register bits sit in a few
hundred wide data registers:
  narrow  registers of at most 64 bits (valid bits, tags, small control fields)
  wide    registers wider than 64 bits (packed instruction and memory payloads)
  core    a second, larger sample (N_CORE faults) restricted to the 16 sockets
          (core pipeline, its caches and local memory), any width. The first
          two strata showed that about 98% of faults are masked, most of them
          in the idle L2/L3 caches; this one collects enough faults that have
          an effect to say something about detection.
Within a stratum every register bit is equally likely.

Every fault is run twice on the same program:
  rules       RTL assertions off, the mined rules checked on the GPU. Records
              the program's verdict, the run length, and the failed rules with
              the cycle of the first failure.
  assertions  no rules, Vortex's own hand-written RTL assertions on. Records
              whether one fired. This is the reference detector. In the
              core stratum this run is made only for faults that were not
              masked (in the first two strata no masked fault fired one).

Outcome of a fault, from the rules run:
  masked      PASSED, same number of cycles, and no captured bit toggled more
              than the flipped bit itself accounts for
  latent      PASSED, but the run differed (timing or captured activity)
  wrong       the program finished and reported a wrong result
  hang        the program did not finish within 2x the fault-free cycle count
  crash       the simulator died

The summary scores two rule sets: all mined rules, and the "held-out clean"
subset that also never failed on the held-out programs (exp4_rules.csv,
failed_heldout = 0). A rule of the first set that fires in a faulty run may be
reacting to timing that is merely unusual; the subset is the stricter claim.

Standard library only.
A run resumes: faults already in results/exp4_faults.csv are not repeated.
Usage: scripts/exp4_faults.py [run|summary]   (env N_PER_STRATUM 300, N_CORE 1000)
"""

import concurrent.futures
import csv
import math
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
RULES = os.path.join(RAW, "rules.txt")
OUT = os.path.join(REPO, "results", "exp4_faults.csv")
SUMMARY = os.path.join(REPO, "results", "exp4_summary.csv")
FIRED = os.path.join(REPO, "results", "exp4_fault_rules.csv")
SEED = 20261214
N = int(os.environ.get("N_PER_STRATUM", "300"))
N_CORE = int(os.environ.get("N_CORE", "1000"))
STRATA = ("narrow", "wide", "core")
BINARY, ARG = "sgemm", "-n64"
FIRST, LAST = 2000, 50000      # injection window: the cores are busy for cycles 0..52K
JOBS = 4


def sim(tag, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UMA_")}
    env.update({"DYLD_LIBRARY_PATH": os.path.join(BUILD, "sw", "runtime"), "VORTEX_DRIVER": "rtlsim", "UMA_MODE": "gpu"})
    env.update(env_extra)
    log = os.path.join(RAW, "faults", tag + ".log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    try:
        with open(log, "w") as f:
            rc = subprocess.run(["./" + BINARY, ARG], cwd=os.path.join(BUILD, "tests", "regression", BINARY), env=env,
                                stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
    except subprocess.TimeoutExpired:
        rc = -999
    return rc, open(log, errors="replace").read(), log


def parse(text):
    d = {"passed": bool(re.search(r"^PASSED!", text, re.M)), "cycles": 0, "toggles": 0, "rules_failed": 0,
         "first_fail": -1, "applied": 0, "assertion": ""}
    m = re.search(r"^UMA: .*? cycles=(\d+)", text, re.M)
    if m:
        d["cycles"] = int(m.group(1))
    m = re.search(r"^UMA: .*? toggles=(\d+)", text, re.M)
    if m:
        d["toggles"] = int(m.group(1))
    m = re.search(r"^UMA_RULECHECK: .*rules_failed=(\d+) first_fail=(-?\d+)", text, re.M)
    if m:
        d["rules_failed"], d["first_fail"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"^UMA_FAULT: .*applied=(\d)", text, re.M)
    if m:
        d["applied"] = int(m.group(1))
    m = re.search(r"%Error: (\S+?):(\d+): Assertion failed", text)
    if m:
        d["assertion"] = "%s:%s" % (os.path.basename(m.group(1)), m.group(2))
    return d


def draw():
    sites = list(csv.DictReader(open(os.path.join(OBJ, "uma_probes.faults.csv"))))
    rng = random.Random(SEED)
    faults = []
    picks = {"narrow": lambda s: int(s["bits"]) <= 64, "wide": lambda s: int(s["bits"]) > 64,
             "core": lambda s: s["heat_unit"].startswith("core")}
    for stratum in STRATA:
        pool = [s for s in sites if picks[stratum](s)]
        weights = [int(s["bits"]) for s in pool]
        for s in rng.choices(pool, weights=weights, k=N_CORE if stratum == "core" else N):
            faults.append({"stratum": stratum, "site": int(s["site"]), "bit": rng.randrange(int(s["bits"])),
                           "cycle": rng.randrange(FIRST, LAST), "width": int(s["bits"]), "unit": s["heat_unit"],
                           "register": s["signal"].split("__DOT__vortex__DOT__")[-1].replace("__DOT__uma_seu_mask", "")
                                                  .replace("__DOT__", ".").replace("__BRA__", "[").replace("__KET__", "]")})
    strata = {st: sum(int(s["bits"]) for s in sites if picks[st](s)) for st in STRATA}
    return faults, strata


def run():
    faults, _ = draw()
    rc, text, _ = sim("golden", {"UMA_RULE_FILE": RULES, "UMA_RTL_ASSERT_OFF": "1"})
    g = parse(text)
    if not g["passed"] or g["rules_failed"]:
        sys.exit("golden run: passed=%s rules_failed=%d" % (g["passed"], g["rules_failed"]))
    rc, text, _ = sim("golden_assert", {})
    if not parse(text)["passed"]:
        sys.exit("golden run with assertions did not pass")
    print("golden: %d cycles, toggles %d, 0 rules failed, no assertion" % (g["cycles"], g["toggles"]), flush=True)
    limit = str(2 * g["cycles"])

    fired = {}

    def one(i):
        f = faults[i]
        spec = "%d:%d:%d" % (f["cycle"], f["site"], f["bit"])
        failed = os.path.join(RAW, "faults", "f%04d.failed.csv" % i)
        rc, text, log = sim("f%04d_rules" % i, {"UMA_RULE_FILE": RULES, "UMA_RTL_ASSERT_OFF": "1", "UMA_FAULT": spec,
                                                 "UMA_MAX_CYCLES": limit, "UMA_FAILED_OUT": failed})
        r = parse(text)
        if not r["cycles"]:
            outcome = "crash"
        elif r["passed"]:
            same = r["cycles"] == g["cycles"] and abs(r["toggles"] - g["toggles"]) <= 2
            outcome = "masked" if same else "latent"
        elif r["cycles"] >= int(limit):
            outcome = "hang"
        else:
            outcome = "wrong"
        first_rule = ""
        if os.path.exists(failed):
            rows = list(csv.DictReader(open(failed)))
            if rows:
                first_rule = min(rows, key=lambda x: int(x["first_fail"]))["rule"]
            fired[i] = [(int(x["rule"]), int(x["first_fail"])) for x in rows]
            os.remove(failed)
        assert_run = int(f["stratum"] != "core" or outcome != "masked")
        a = {"assertion": ""}
        if assert_run:
            rc2, text2, log2 = sim("f%04d_assert" % i, {"UMA_FAULT": spec, "UMA_MAX_CYCLES": limit})
            a = parse(text2)
            os.remove(log2)
        if outcome != "crash":
            os.remove(log)
        row = dict(f, fault=i, applied=r["applied"], outcome=outcome, cycles=r["cycles"],
                   rules_failed=r["rules_failed"], first_fail=r["first_fail"],
                   latency=(r["first_fail"] - f["cycle"]) if r["rules_failed"] else "", first_rule=first_rule,
                   assert_run=assert_run, assertion=a["assertion"])
        return row

    cols = ["fault", "stratum", "unit", "register", "width", "bit", "cycle", "site", "applied", "outcome", "cycles",
            "rules_failed", "first_fail", "latency", "first_rule", "assert_run", "assertion"]
    done = []
    if os.path.exists(OUT):
        done = list(csv.DictReader(open(OUT)))
        for r in done:
            r.setdefault("assert_run", "1")
            f0 = faults[int(r["fault"])]
            if (str(f0["site"]), str(f0["bit"]), str(f0["cycle"])) != (r["site"], r["bit"], r["cycle"]):
                sys.exit("results/exp4_faults.csv was made with another fault list; move it away to start over")
        if os.path.exists(FIRED):
            for r in csv.DictReader(open(FIRED)):
                fired.setdefault(int(r["fault"]), []).append((int(r["rule"]), int(r["first_fail"])))
    todo = [i for i in range(len(faults)) if i not in {int(r["fault"]) for r in done}]
    print("%d faults done, %d to run" % (len(done), len(todo)), flush=True)
    with open(OUT, "w", newline="") as f, concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(done)
        for k, row in enumerate(pool.map(one, todo)):
            w.writerow(row)
            f.flush()
            if (k + 1) % 100 == 0:
                print("  %d / %d faults" % (k + 1, len(todo)), flush=True)
    # Every rule that fired, per fault: lets the summary score subsets of the rule set.
    with open(FIRED, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fault", "rule", "first_fail"])
        for i in sorted(fired):
            w.writerows([i, r, c] for r, c in fired[i])
    summary()


def wilson(k, n):
    if n == 0:
        return 0.0, 0.0, 0.0
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def summary():
    rows = list(csv.DictReader(open(OUT)))
    _, strata = draw()
    clean = {int(r["rule"]) for r in csv.DictReader(open(os.path.join(REPO, "results", "exp4_rules.csv")))
             if r.get("failed_heldout", "0") == "0"}
    first_clean = {}
    for r in csv.DictReader(open(FIRED)):
        if int(r["rule"]) in clean:
            i = int(r["fault"])
            first_clean[i] = min(first_clean.get(i, 1 << 62), int(r["first_fail"]))
    for r in rows:
        r["clean"] = int(r["fault"]) in first_clean
    out = []

    def add(group, name, k, n):
        p, lo, hi = wilson(k, n)
        out.append([group, name, k, n, "%.1f" % p, "%.1f" % lo, "%.1f" % hi])

    for r in rows:
        r.setdefault("assert_run", "1")
    for st in STRATA:
        R = [r for r in rows if r["stratum"] == st]
        if not R:
            continue
        for o in ("masked", "latent", "wrong", "hang", "crash"):
            add(st, "outcome " + o, sum(1 for r in R if r["outcome"] == o), len(R))
        bad = [r for r in R if r["outcome"] in ("wrong", "hang", "crash")]
        vis = [r for r in R if r["outcome"] != "masked"]
        for label, S in ((("all faults", R),) if st != "core" else ()) + (("faults with any effect", vis), ("faults that broke the program", bad)):
            add(st, "rules fired | " + label, sum(1 for r in S if int(r["rules_failed"])), len(S))
            add(st, "held-out clean rules fired | " + label, sum(1 for r in S if r["clean"]), len(S))
            add(st, "assertion fired | " + label, sum(1 for r in S if r["assertion"]), len(S))
            add(st, "either fired | " + label, sum(1 for r in S if r["assertion"] or int(r["rules_failed"])), len(S))
        add(st, "rules fired | all faults", sum(1 for r in R if int(r["rules_failed"])), len(R)) if st == "core" else None
        add(st, "rules fired, assertion did not | faults with any effect", sum(1 for r in vis if int(r["rules_failed"]) and not r["assertion"]), len(vis))
        add(st, "assertion fired, rules did not | faults with any effect", sum(1 for r in vis if r["assertion"] and not int(r["rules_failed"])), len(vis))
        add(st, "rules fired on a masked fault", sum(1 for r in R if r["outcome"] == "masked" and int(r["rules_failed"])),
            sum(1 for r in R if r["outcome"] == "masked"))
        for name, lat in (("latency cycles min/median/p90/max, all rules", sorted(int(r["latency"]) for r in R if r["latency"] != "")),
                          ("latency cycles min/median/p90/max, held-out clean rules",
                           sorted(first_clean[int(r["fault"])] - int(r["cycle"]) for r in R if r["clean"]))):
            if lat:
                q = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))]
                out.append([st, name, "%d/%d/%d/%d" % (lat[0], q(0.5), q(0.9), lat[-1]), len(lat), "", "", ""])
    with open(SUMMARY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "measure", "count", "of", "pct", "ci95_lo", "ci95_hi"])
        for st in STRATA:
            w.writerow([st, "register bits in stratum", strata[st], "", "", "", ""])
        w.writerows(out)
    for r in out:
        print("%-7s %-62s %18s / %-4s %6s  [%s, %s]" % tuple(r))


if __name__ == "__main__":
    (summary if (len(sys.argv) > 1 and sys.argv[1] == "summary") else run)()
