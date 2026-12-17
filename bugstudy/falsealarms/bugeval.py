"""Apply a filter to each bug. bugeval.py <work dir> <tune|held> <out.csv> name:share ...     Only `held` may read held-out bugs."""
import csv, os, sys, time
from filt import *
W, part, out = sys.argv[1:4]; SUB = os.environ.get("WIDE"); specs = [(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[4:]]
B = list(csv.DictReader(open(W + "/bugs.csv"))); cv6 = sorted(b["commit"] for b in B if b["config"] in ("rva23", "perf64")); TUNE = set(np.random.default_rng(20261217).permutation(cv6)[:17]); NONE = 0xFFFFFFFF
rows = []
for b in B:
    c, k = b["commit"], b["config"]
    if (c in TUNE) != (part == "tune") or SUB and not os.path.exists(f"{W}/{SUB}/{c}_{k}.npz") or not (os.path.exists(f"{W}/fa/{c}_{k}.npz") and os.path.exists(f"{W}/fa/act_{c}_{k}.npz")): continue
    if SUB: d = Wide(W, f"{c}_{k}", k, SUB, most=3); bug, fix, div = d.bug, d.fix, d.div[:, None]
    else: d = Data(W, f"{c}_{k}", k, most=3); z = np.load(f"{W}/fa/{c}_{k}.npz"); bug, fix = z["bug"][:, d.idx], z["fix"][:, d.idx]; div = z["div"][:, None]
    fa = (fix != NONE).any(0); real = (bug != NONE) & (fix == NONE); strict = (real & (bug < div)).any(0); real = real.any(0)
    alarm = (bug != NONE); early = np.where(alarm, bug, NONE)
    q, who, ev = evidence(d, np.arange(d.T)); g = who < 0; cache = {}
    for n, x in [("all", 1.0)] + specs:
        if n == "all": kq = q[g]; sc = np.zeros(len(kq))
        else:
            if n not in cache: cache[n] = SCORES[n](d, q, who, ev)
            s = cache[n]; m = g & (s >= threshold(s, who, d.T, x)); kq = q[m]; sc = s[m]
        al = alarm[:, kq].any(0); st = strict[kq]; o = np.argsort(-sc[al], kind="stable"); rk = np.flatnonzero(st[al][o])
        kinds = " ".join(f"{i}:{int((st & (d.kd[kq] == i)).sum())}" for i in range(7) if (st & (d.kd[kq] == i)).any())
        rows.append([c, k, n, x, len(kq), int(st.sum()), int(real[kq].sum()), int(fa[kq].sum()), int(al.sum()), int(rk[0]) + 1 if len(rk) else -1, kinds])
H = "commit config filter share rules real_in_time real false alarms rank_of_first_real kinds".split()
csv.writer(open(out, "w")).writerows([H] + rows); n = len({r[0] for r in rows}); print(n, "bugs")
for f in dict.fromkeys((r[2], r[3]) for r in rows):
    q = [r for r in rows if (r[2], r[3]) == f]; c = [r for r in q if r[5]]
    print(f, "rules", int(np.median([r[4] for r in q])), "caught", len(c), "| of these real >= half of alarms", sum(2 * r[6] >= r[8] for r in c), "no false", sum(r[7] == 0 for r in c), "| false per bug median", np.median([r[7] for r in q]), "bugs with a false alarm", sum(r[7] > 0 for r in q))
