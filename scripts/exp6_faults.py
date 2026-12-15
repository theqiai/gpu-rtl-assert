#!/usr/bin/env python3
"""
Multi-bit rule study, part 2 (README §9.5): the 1,600 faults of
scripts/exp4_faults.py, injected again, now checked by two rule sets at once:

  bit rules    the 13,819 two-bit rules of exp4 (results/exp4_rules.csv),
               unchanged: the first 4,096 words of the wide row are the exp4 row
  field rules  the multi-bit rules of scripts/exp6_mine.py (results/exp6_rules.csv)

The fault list is drawn by exp4_faults.draw() with the same seed, and each
fault's outcome and whether a Vortex RTL assertion fired are taken from
results/exp4_faults.csv; the run made here must reproduce the program's verdict
and cycle count (checked in the summary). One run per fault, RTL assertions off.

"Clean" subsets leave out rules that failed on a held-out fault-free program.

Standard library only. A run resumes.
Usage: scripts/exp6_faults.py [run|summary]
"""

import collections
import concurrent.futures
import csv
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp4_faults as E4   # noqa: E402

REPO = E4.REPO
BUILD = os.path.join(E4.VORTEX_HOME, "build-uma", "S3_16core_L2_L3.wide.uma")
OBJ = os.path.join(BUILD, "sw", "runtime", "librtlsim.so.obj_dir")
RAW = os.path.join(REPO, "results", "raw", "exp6")
BIT_RULES = os.path.join(REPO, "results", "raw", "exp4", "rules.txt")
FIELD_RULES = os.path.join(RAW, "rules.txt")
RULES = os.path.join(RAW, "fault_rules.txt")
OUT = os.path.join(REPO, "results", "exp6_faults.csv")
FIRED = os.path.join(REPO, "results", "exp6_fault_rules.csv")
SUMMARY = os.path.join(REPO, "results", "exp6_summary.csv")
SNAPS = "512"
JOBS = int(os.environ.get("JOBS", "4"))
COLS = ["fault", "stratum", "unit", "register", "width", "bit", "cycle", "site", "outcome", "assertion",
        "outcome_rerun", "cycles", "bit_rules_failed", "bit_first_fail", "field_rules_failed", "field_first_fail",
        "field_first_rule", "field_first_kind"]


def sim(tag, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UMA_")}
    env.update({"DYLD_LIBRARY_PATH": os.path.join(BUILD, "sw", "runtime"), "VORTEX_DRIVER": "rtlsim", "UMA_MODE": "gpu",
                "UMA_SNAPS": SNAPS, "UMA_RULE_FILE": RULES, "UMA_RTL_ASSERT_OFF": "1"})
    env.update(env_extra)
    log = os.path.join(RAW, "faults", tag + ".log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    try:
        with open(log, "w") as f:
            subprocess.run(["./" + E4.BINARY, E4.ARG], cwd=os.path.join(BUILD, "tests", "regression", E4.BINARY), env=env,
                           stdout=f, stderr=subprocess.STDOUT, timeout=1800)
    except subprocess.TimeoutExpired:
        pass
    return open(log, errors="replace").read(), log


def run():
    if open(os.path.join(OBJ, "uma_probes.faults.csv")).read() != open(os.path.join(E4.OBJ, "uma_probes.faults.csv")).read():
        sys.exit("the wide simulator's fault sites are not those of the exp4 simulator")
    faults, _ = E4.draw()
    old = {int(r["fault"]): r for r in csv.DictReader(open(E4.OUT))}
    for i, f in enumerate(faults):
        if (str(f["site"]), str(f["bit"]), str(f["cycle"])) != (old[i]["site"], old[i]["bit"], old[i]["cycle"]):
            sys.exit("results/exp4_faults.csv does not hold this fault list")
    nbit = sum(1 for _ in open(BIT_RULES))
    kinds = [r["kind"] for r in csv.DictReader(open(os.path.join(REPO, "results", "exp6_rules.csv")))]
    with open(RULES, "w") as f:
        f.write(open(BIT_RULES).read() + open(FIELD_RULES).read())

    text, _ = sim("golden", {})
    g = E4.parse(text)
    if not g["passed"] or g["rules_failed"]:
        sys.exit("golden run: passed=%s rules_failed=%d" % (g["passed"], g["rules_failed"]))
    print("golden: %d cycles, %d bit rules and %d field rules, none failed" % (g["cycles"], nbit, len(kinds)), flush=True)
    limit = str(2 * g["cycles"])
    fired = {}

    def one(i):
        f = faults[i]
        failed = os.path.join(RAW, "faults", "f%04d.failed.csv" % i)
        text, log = sim("f%04d" % i, {"UMA_FAULT": "%d:%d:%d" % (f["cycle"], f["site"], f["bit"]), "UMA_MAX_CYCLES": limit,
                                      "UMA_FAILED_OUT": failed})
        r = E4.parse(text)
        if not r["cycles"]:
            outcome = "crash"
        elif r["passed"]:
            outcome = "masked" if r["cycles"] == g["cycles"] and abs(r["toggles"] - g["toggles"]) <= 2 else "latent"
        else:
            outcome = "hang" if r["cycles"] >= int(limit) else "wrong"
        rows = []
        if os.path.exists(failed):
            rows = [(int(x["rule"]), int(x["first_fail"])) for x in csv.DictReader(open(failed))]
            os.remove(failed)
        if outcome != "crash" and r["applied"]:
            os.remove(log)
        bit = [x for x in rows if x[0] < nbit]
        field = [(x[0] - nbit, x[1]) for x in rows if x[0] >= nbit]
        fired[i] = field
        first = min(field, key=lambda x: (x[1], x[0])) if field else None
        return dict(f, fault=i, outcome=old[i]["outcome"], assertion=old[i]["assertion"], outcome_rerun=outcome,
                    cycles=r["cycles"], bit_rules_failed=len(bit), bit_first_fail=min(x[1] for x in bit) if bit else "",
                    field_rules_failed=len(field), field_first_fail=first[1] if first else "",
                    field_first_rule=first[0] if first else "", field_first_kind=kinds[first[0]] if first else "")

    done = []
    if os.path.exists(OUT):
        done = list(csv.DictReader(open(OUT)))
        if os.path.exists(FIRED):
            for r in csv.DictReader(open(FIRED)):
                fired.setdefault(int(r["fault"]), []).append((int(r["rule"]), int(r["first_fail"])))
    have = {int(r["fault"]) for r in done}
    todo = [i for i in range(len(faults)) if i not in have]
    print("%d faults done, %d to run" % (len(done), len(todo)), flush=True)

    def save_fired():
        with open(FIRED, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["fault", "rule", "first_fail"])
            for i in sorted(fired):
                w.writerows([i, r, c] for r, c in fired[i])

    with open(OUT, "w", newline="") as f, concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(done)
        for k, row in enumerate(pool.map(one, todo)):
            w.writerow(row)
            f.flush()
            if (k + 1) % 50 == 0:
                save_fired()
                print("  %d / %d faults" % (k + 1, len(todo)), flush=True)
    save_fired()
    summary()


def summary():
    rows = list(csv.DictReader(open(OUT)))
    R6 = list(csv.DictReader(open(os.path.join(REPO, "results", "exp6_rules.csv"))))
    kind = {int(r["rule"]): r["kind"] for r in R6}
    clean6 = {int(r["rule"]) for r in R6 if r.get("failed_heldout", "0") == "0"}
    clean4 = {int(r["rule"]) for r in csv.DictReader(open(os.path.join(REPO, "results", "exp4_rules.csv")))
              if r.get("failed_heldout", "0") == "0"}
    f6 = collections.defaultdict(list)
    for r in csv.DictReader(open(FIRED)):
        f6[int(r["fault"])].append((int(r["rule"]), int(r["first_fail"])))
    f4 = collections.defaultdict(list)
    for r in csv.DictReader(open(E4.FIRED)):
        f4[int(r["fault"])].append((int(r["rule"]), int(r["first_fail"])))
    for r in rows:
        i = int(r["fault"])
        r["bit"] = bool(f4[i])
        r["bit_clean"] = any(x in clean4 for x, _ in f4[i])
        r["field"] = bool(f6[i])
        r["field_clean"] = any(x in clean6 for x, _ in f6[i])
        r["kinds"] = {kind[x] for x, _ in f6[i]}
        r["kinds_clean"] = {kind[x] for x, _ in f6[i] if x in clean6}
        r["lat"] = min(c for _, c in f6[i]) - int(r["cycle"]) if f6[i] else None
        cl = [c for x, c in f6[i] if x in clean6]
        r["lat_clean"] = min(cl) - int(r["cycle"]) if cl else None
        r["asrt"] = bool(r["assertion"])
    out = []

    def add(group, name, k, n):
        p, lo, hi = E4.wilson(k, n)
        out.append([group, name, k, n, "%.1f" % p, "%.1f" % lo, "%.1f" % hi])

    # The wide row sees the flipped bit itself, so a fault exp4 called masked shows as
    # captured activity here; what has to agree is the program's verdict and run length.
    verdict = lambda o: "passed" if o in ("masked", "latent") else o
    old = {r["fault"]: r for r in csv.DictReader(open(E4.OUT))}
    add("all", "re-run reproduced the exp4 program verdict and cycle count",
        sum(1 for r in rows if verdict(r["outcome"]) == verdict(r["outcome_rerun"]) and r["cycles"] == old[r["fault"]]["cycles"]),
        len(rows))
    add("all", "re-run reproduced the exp4 bit-rule verdict",
        sum(1 for r in rows if (int(r["bit_rules_failed"]) > 0) == r["bit"]), len(rows))
    sets = [("faults with any effect", lambda r: r["outcome"] != "masked"),
            ("faults that broke the program", lambda r: r["outcome"] in ("wrong", "hang", "crash")),
            ("faults with a wrong result", lambda r: r["outcome"] == "wrong"),
            ("masked faults", lambda r: r["outcome"] == "masked")]
    for st in E4.STRATA + ("all",):
        R = [r for r in rows if st == "all" or r["stratum"] == st]
        for label, pick in sets:
            S = [r for r in R if pick(r)]
            if not S:
                continue
            for name, hit in (("bit rules", lambda r: r["bit"]), ("bit rules, clean", lambda r: r["bit_clean"]),
                              ("field rules", lambda r: r["field"]), ("field rules, clean", lambda r: r["field_clean"]),
                              ("assertion", lambda r: r["asrt"]),
                              ("bit or field rules", lambda r: r["bit"] or r["field"]),
                              ("bit or field rules, clean", lambda r: r["bit_clean"] or r["field_clean"]),
                              ("bit rules or assertion", lambda r: r["bit"] or r["asrt"]),
                              ("any of the three", lambda r: r["bit"] or r["field"] or r["asrt"]),
                              ("any of the three, clean rules", lambda r: r["bit_clean"] or r["field_clean"] or r["asrt"]),
                              ("field rules only (no bit rule, no assertion)", lambda r: r["field"] and not r["bit"] and not r["asrt"])):
                add(st, "%s fired | %s" % (name, label), sum(1 for r in S if hit(r)), len(S))
            for k in ("COPY", "EQUAL", "ONEHOT", "ONEHOT0"):
                add(st, "%s rule fired | %s" % (k, label), sum(1 for r in S if k in r["kinds"]), len(S))
                add(st, "%s rule fired, clean | %s" % (k, label), sum(1 for r in S if k in r["kinds_clean"]), len(S))
        for name, key in (("field rules", "lat"), ("field rules, clean", "lat_clean")):
            lat = sorted(r[key] for r in R if r[key] is not None and r["outcome"] != "masked")
            if lat:
                q = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))]
                out.append([st, "latency cycles min/median/p90/max, %s | faults with any effect" % name,
                            "%d/%d/%d/%d" % (lat[0], q(0.5), q(0.9), lat[-1]), len(lat), "", "", ""])
    with open(SUMMARY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "measure", "count", "of", "pct", "ci95_lo", "ci95_hi"])
        w.writerows(out)
    for r in out:
        if r[0] in ("core", "all") and ("clean" not in r[1] or "rule fired" not in r[1]):
            print("%-5s %-72s %16s / %-4s %6s  [%s, %s]" % tuple(r))


if __name__ == "__main__":
    (summary if (len(sys.argv) > 1 and sys.argv[1] == "summary") else run)()
