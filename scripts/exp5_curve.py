#!/usr/bin/env python3
"""
Rule-mining learning curve (README §9.4): does mining on more programs give
rules that hold on programs never seen?

  eval    Every candidate rule of scripts/exp4_mine.py (548,132) is checked by
          the GPU on a fault-free run of each of the 25 programs below. Stored
          per program as three bit sets over the candidates: failed, exercised
          at least MIN_HITS times, both bits toggled.
  curve   No more simulation. For each of SPLITS random orderings of the
          programs, the last TEST programs are held out and the first k are the
          training set, k = 1 .. 25-TEST. A candidate is mined from a training
          set if it failed in none of its programs and, in at least one of
          them, was exercised MIN_HITS times with both bits toggling. Recorded
          per (split, k): rules mined, and how many of them fail on at least
          one held-out program. Also: the same per single held-out program.
          -> results/exp5_curve.csv (one row per k), results/exp5_programs.csv
  plot    -> assets/exp5_curve.svg

Standard library only.
Usage: scripts/exp5_curve.py [eval|curve|plot|all]
"""

import csv
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp4_mine as m  # noqa: E402

RAW = os.path.join(m.RAW, "exp5")
PROGRAMS = [("sgemm_n64", "sgemm", "-n64"), ("sort_n2", "sort", "-n2"), ("vecadd_n32768", "vecadd", "-n32768"),
            ("relu_n32768", "relu", "-n32768")] + [(p, p, None) for p in (
                "sgemv", "conv3", "diverge", "bfs", "diverge_loop", "diverge_large", "mstress", "wgather", "demo",
                "ldst_order", "dropout", "dotproduct2", "arith", "io_addr", "async_barrier", "fence", "sgemmx",
                "jacobi", "multikernel", "sgemm2", "madmax")]
TEST = 6
SPLITS = 500
SEED = 20261215


def popcount(v):
    return bin(v).count("1")   # int.bit_count needs Python 3.10


def evaluate():
    os.makedirs(RAW, exist_ok=True)
    B = m.bits()
    rules = m.load("candidates")
    for prog in PROGRAMS:
        path = os.path.join(RAW, prog[0] + ".txt")
        if os.path.exists(path):
            continue
        res, toggled, stat = m.evaluate("exp5", rules, [prog], B)
        if stat[prog[0]][0] != "PASSED":
            sys.exit("%s did not pass" % prog[0])
        fail = ex = tog = 0
        for i, (hits, fails) in enumerate(res[0]):
            r = rules[i]
            if fails:
                fail |= 1 << i
            if hits >= m.MIN_HITS:
                ex |= 1 << i
            if B[r[2]][:2] in toggled[0] and B[r[3]][:2] in toggled[0]:
                tog |= 1 << i
        with open(path + ".tmp", "w") as f:
            f.write("%d\n%x\n%x\n%x\n" % (stat[prog[0]][1], fail, ex, tog))
        os.rename(path + ".tmp", path)


def load():
    data = {}
    for tag, _, _ in PROGRAMS:
        lines = open(os.path.join(RAW, tag + ".txt")).read().split()
        data[tag] = (int(lines[0]), int(lines[1], 16), int(lines[2], 16) & int(lines[3], 16))
    return data


def curve():
    data = load()
    rules = m.load("candidates")
    n = len(rules)
    tags = [p[0] for p in PROGRAMS]
    kinds = {}
    for i, r in enumerate(rules):
        key = "%s/%d" % (r[0], r[1])
        kinds[key] = kinds.get(key, 0) | (1 << i)

    with open(os.path.join(m.REPO, "results", "exp5_programs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "cycles", "candidates_failed", "candidates_usable", "mined_alone",
                    "mined_from_the_other_24", "of_those_failing_here", "failing_pct"])
        for t in tags:
            fail_o = use_o = 0
            for o in tags:
                if o != t:
                    fail_o |= data[o][1]
                    use_o |= data[o][2]
            kept = use_o & ~fail_o
            bad = kept & data[t][1]
            w.writerow([t, data[t][0], popcount(data[t][1]), popcount(data[t][2]),
                        popcount(data[t][2] & ~data[t][1]), popcount(kept), popcount(bad),
                        "%.3f" % (100.0 * popcount(bad) / popcount(kept))])

    rng = random.Random(SEED)
    K = len(tags) - TEST
    mined = [[] for _ in range(K)]
    rate_any = [[] for _ in range(K)]
    rate_one = [[] for _ in range(K)]
    for _ in range(SPLITS):
        order = tags[:]
        rng.shuffle(order)
        test = order[K:]
        test_fail = 0
        for t in test:
            test_fail |= data[t][1]
        fail = use = 0
        for k in range(K):
            fail |= data[order[k]][1]
            use |= data[order[k]][2]
            kept = use & ~fail
            c = popcount(kept)
            mined[k].append(c)
            rate_any[k].append(100.0 * popcount(kept & test_fail) / c if c else 0.0)
            rate_one[k].append(statistics.mean(100.0 * popcount(kept & data[t][1]) / c if c else 0.0 for t in test))

    def q(v, f):
        v = sorted(v)
        return v[min(len(v) - 1, int(f * len(v)))]

    with open(os.path.join(m.REPO, "results", "exp5_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["training_programs", "splits", "rules_mined_median", "rules_mined_p10", "rules_mined_p90",
                    "fail_any_heldout_pct_median", "fail_any_heldout_pct_p10", "fail_any_heldout_pct_p90",
                    "fail_one_heldout_pct_median", "fail_one_heldout_pct_p10", "fail_one_heldout_pct_p90"])
        for k in range(K):
            w.writerow([k + 1, SPLITS, q(mined[k], 0.5), q(mined[k], 0.1), q(mined[k], 0.9)] +
                       ["%.3f" % q(rate_any[k], x) for x in (0.5, 0.1, 0.9)] +
                       ["%.3f" % q(rate_one[k], x) for x in (0.5, 0.1, 0.9)])
            print("k=%2d  mined %6d  fail on any of %d held-out %6.2f%% [%5.2f, %5.2f]   on one held-out %5.2f%%" % (
                k + 1, q(mined[k], 0.5), TEST, q(rate_any[k], 0.5), q(rate_any[k], 0.1), q(rate_any[k], 0.9), q(rate_one[k], 0.5)))

    fail = use = 0
    for t in tags:
        fail |= data[t][1]
        use |= data[t][2]
    kept = use & ~fail
    print("mined from all %d programs: %d of %d candidates (%s)" % (
        len(tags), popcount(kept), n, ", ".join("%s %d" % (k, popcount(kept & v)) for k, v in sorted(kinds.items()))))


def plot():
    rows = list(csv.DictReader(open(os.path.join(m.REPO, "results", "exp5_curve.csv"))))
    W, H, L, R, T, PH, GAP = 760, 660, 70, 24, 72, 230, 70
    ink, muted, grid, blue = "#1f2328", "#59636e", "#d8dee4", "#2f6fb5"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="-apple-system, Helvetica, Arial, sans-serif" font-size="12">' % (W, H),
           '<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H),
           '<text x="%d" y="24" font-size="15" font-weight="600" fill="%s">Mined rules that fail on unseen programs, by number of training programs</text>' % (L, ink),
           '<text x="%d" y="42" fill="%s">S3 Vortex model, 25 programs, %s random splits with %d programs held out.</text>' % (L, muted, rows[0]["splits"], TEST),
           '<text x="%d" y="58" fill="%s">Line: median over splits. Band: 10th to 90th percentile.</text>' % (L, muted)]
    ks = [int(r["training_programs"]) for r in rows]
    x = lambda k: L + (k - 1) * (W - L - R) / (ks[-1] - 1)

    def panel(top, title, med, lo, hi, ymax, step, fmt, first_dy):
        y = lambda v: top + PH - v * PH / ymax
        out.append('<text x="%d" y="%d" font-weight="600" fill="%s">%s</text>' % (L, top - 10, ink, title))
        v = 0
        while v <= ymax + 1e-9:
            out.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (L, W - R, y(v), y(v), grid))
            out.append('<text x="%d" y="%.1f" text-anchor="end" fill="%s">%s</text>' % (L - 8, y(v) + 4, muted, fmt(v)))
            v += step
        for k in ks:
            if k == 1 or k % 2 == 0:
                out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="%s">%d</text>' % (x(k), top + PH + 18, muted, k))
        band = " ".join("%.1f,%.1f" % (x(k), y(float(r[hi]))) for k, r in zip(ks, rows)) + " " + \
               " ".join("%.1f,%.1f" % (x(k), y(float(r[lo]))) for k, r in reversed(list(zip(ks, rows))))
        out.append('<polygon points="%s" fill="%s" fill-opacity="0.18"/>' % (band, blue))
        out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2"/>' % (
            " ".join("%.1f,%.1f" % (x(k), y(float(r[med]))) for k, r in zip(ks, rows)), blue))
        for k, r in zip(ks, rows):
            out.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s" stroke="#ffffff" stroke-width="1.5"><title>%d training programs: %s (10th-90th: %s to %s)</title></circle>' % (
                x(k), y(float(r[med])), blue, k, fmt(float(r[med])), fmt(float(r[lo])), fmt(float(r[hi]))))
        for k in (1, ks[-1]):
            r = rows[k - 1]
            out.append('<text x="%.1f" y="%.1f" text-anchor="%s" fill="%s">%s</text>' % (
                x(k) + (10 if k == 1 else 0), y(float(r[med])) + (first_dy if k == 1 else -10),
                "start" if k == 1 else "end", ink, fmt(float(r[med]))))

    ymax = max(float(r["fail_any_heldout_pct_p90"]) for r in rows)
    ymax = 10 * (int(ymax / 10) + 1)
    panel(T + 30, "Share of mined rules that fail on at least one of the %d held-out programs" % TEST,
          "fail_any_heldout_pct_median", "fail_any_heldout_pct_p10", "fail_any_heldout_pct_p90",
          ymax, 10, lambda v: "%.0f%%" % v if v == int(v) else "%.1f%%" % v, 4)
    nmax = max(float(r["rules_mined_p90"]) for r in rows)
    nmax = 10000 * (int(nmax / 10000) + 1)
    top2 = T + 30 + PH + GAP
    panel(top2, "Rules mined", "rules_mined_median", "rules_mined_p10", "rules_mined_p90", nmax, 10000,
          lambda v: "{:,.0f}".format(v), 20)
    out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="%s">Training programs</text>' % ((L + W - R) / 2, top2 + PH + 40, muted))
    out.append("</svg>")
    os.makedirs(os.path.join(m.REPO, "assets"), exist_ok=True)
    open(os.path.join(m.REPO, "assets", "exp5_curve.svg"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("eval", evaluate), ("curve", curve), ("plot", plot)):
        if what in (name, "all"):
            fn()
