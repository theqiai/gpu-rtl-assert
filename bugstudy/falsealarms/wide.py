#!/usr/bin/env python3
"""Candidates chosen for their evidence: many pairs per bit, kept only if chance would have broken the rule in the mining tests.
wide.py <work dir> <partners> <out dir> ref:<cfg> | bug:<commit> ...   Everything comes from the mining tests of that build."""
import collections, csv, json, os, shutil, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mine import *
from evidence import chance
NONE = 0xFFFFFFFF; W, P, OUT = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; os.makedirs(OUT, exist_ok=True); TD = lambda k: f"{W}/t/{k}" if k[:2] == "bp" else f"{W}/t/cva6_{k}"; BATCH = 1000000; SCREEN = 16
BUGS = {b["commit"]: b["config"] for b in csv.DictReader(open(W + "/bugs.csv"))}
def pairs(u, live, names, rng):
    """(a, b) indexes into u, both in one module instance, up to P partners per bit."""
    path = np.array([n.rpartition("__DOT__")[0] for n in names]); g = collections.defaultdict(list); out = []
    for i in np.flatnonzero(live): g[path[u[i] >> 20]].append(i)
    for p in sorted(g):
        x = np.array(g[p]); m = len(x)
        if m < 2: continue
        if m - 1 <= P: a, b = np.meshgrid(x, x); a, b = a.ravel(), b.ravel()
        else: a = np.repeat(x, P); b = x[rng.integers(0, m, len(a))]
        k = a != b; out.append(np.unique(np.stack([a[k], b[k]], 1), axis=0))
    return np.concatenate(out)
def one(spec):
    what, c = spec.split(":"); k = c if what == "ref" else BUGS[c]; tag = f"ref_{k}" if what == "ref" else f"{c}_{k}"; o = f"{OUT}/{tag}.npz"
    if os.path.exists(o): return
    t0 = time.time(); R0 = f"{W}/o/ref_{k}"; B = R0 if what == "ref" else f"{W}/o/s_{c}_{k}"; os.environ.pop("KEEP_GOING", None)
    if c == "398727c7": os.environ["KEEP_GOING"] = "1"
    act = np.load(f"{W}/fa/act_{tag}.npz"); act = {x: act[x] for x in act.files}; names = act["names"]; T = len(names); u = act["bits"]; z = np.load(f"{W}/cand_{k}.npz"); sn = z["names"]; rng = np.random.default_rng(20261219)
    live = act["tog"].any(0); ab = pairs(u, live, sn, rng); half = ab[ab[:, 0] < ab[:, 1]]; R = []; sub = np.arange(0, T, 3); tried = 0
    for kd, w, q in ((NEVER, 1, half), (RESPONSE, 1, ab), (RESPONSE, 4, ab), (STABLE, 1, ab)):
        for s in range(0, len(q), 500000):
            e = q[s:s + 500000]; r = np.zeros((len(e), 8), np.int32); r[:, 0] = kd; r[:, 1] = w; r[:, 2] = u[e[:, 0]] >> 20; r[:, 3] = u[e[:, 0]] & 0xFFFFF; r[:, 4] = u[e[:, 1]] >> 20; r[:, 5] = u[e[:, 1]] & 0xFFFFF; tried += len(r)
            R.append(r[(chance(r, act, sub) >= 3).any(0)])
    R = np.concatenate(R); t1 = time.time()
    def place(b): at = {n: (p, x) for p, x, n in signals(b)}; return np.array([at[n][0] if n in at and at[n][1] == x else -1 for n, x in zip(sn, z["bits"])], np.int64)
    sb, sr = place(B), place(R0); ok = pack(R, sb)[1] & pack(R, sr)[1]; R = R[ok]; n0 = len(R); tmp = tempfile.mkdtemp(); elf = lambda n: f"{TD(k)}/{n}.elf"
    first = sorted(rng.permutation(T)[:SCREEN]); keep = []
    for s in range(0, len(R), BATCH):
        q = R[s:s + BATCH]; recs = pack(q, sb)[0]; f = np.zeros(len(q), int)
        for x in evaluate(B, recs, [elf(names[i]) for i in first], tmp): f += x[4] != NONE
        keep.append(q[f <= 3])
    R = np.concatenate(keep); t2 = time.time(); recs = pack(R, sb)[0]; fl = np.zeros(len(R), np.int32); hits = np.zeros(len(R), np.uint64); E, F = [], []
    if len(R) > 4 * BATCH: raise SystemExit("too many rules")
    for _, res, _, h, f in evaluate(B, recs, [elf(n) for n in names], tmp):
        assert res == "pass"; E.append(np.packbits(h > 0)); F.append(np.packbits(f != NONE)); fl += f != NONE; hits += h
    x = np.flatnonzero((fl <= 40) & (hits >= 50)); E = np.array([np.packbits(np.unpackbits(e, count=len(R))[x]) for e in E]); F = np.array([np.packbits(np.unpackbits(f, count=len(R))[x]) for f in F]); d = dict(rules=R[x], E=E, F=F, hits=hits[x], names=names)
    if what == "bug":
        tr = json.load(open(f"{W}/r/{c}_{k}.json")); rb, rr = recs[x], pack(R[x], sr)[0]; d["trig"] = [t["trigger"] for t in tr]; d["div"] = [t["diverges"] for t in tr]
        d["bug"] = np.array([list(evaluate(B, rb, [elf(t)], tmp))[0][4] for t in d["trig"]]); d["fix"] = np.array([list(evaluate(R0, rr, [elf(t)], tmp))[0][4] for t in d["trig"]])
    shutil.rmtree(tmp); np.savez(o, **d); print(tag, f"tried {tried}, with evidence {n0}, after screen {len(R)}, never fail {int((fl[x] == 0).sum())}; {t1 - t0:.0f} + {t2 - t1:.0f} + {time.time() - t2:.0f} s", flush=True)
for s in sys.argv[4:]: one(s)
