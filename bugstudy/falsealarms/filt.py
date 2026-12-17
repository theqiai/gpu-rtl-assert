"""Filters that see only the mining tests of the build at hand, and their cross-validation."""
import numpy as np
from evidence import *
class Data:
    """Mining evidence of one build; rows are tests. Only rules that fail in at most `most` tests are kept."""
    def __init__(s, W, tag, k, most=40):
        z = np.load(f"{W}/fa/{tag}.npz"); R = np.load(f"{W}/cand_{k}.npz")["rules"]; n = len(R); F = np.unpackbits(z["F"], axis=1, count=n).astype(bool); fl = F.sum(0)
        s.idx = np.flatnonzero((fl <= most) & z["ok"] & (z["hits"] >= 50)); s.R = R[s.idx]; s.F = F[:, s.idx]; del F; s.E = np.unpackbits(z["E"], axis=1, count=n)[:, s.idx].astype(bool)
        act = np.load(f"{W}/fa/act_{tag}.npz"); assert list(act["names"]) == list(z["names"]); s.L = chance(s.R, act); s.names = z["names"]; s.T = len(s.names); s.kd = s.R[:, 0]; s.hits = z["hits"][s.idx]
class Wide(Data):
    """The evidence-directed two-bit rules, with the field rules of the first candidate set."""
    def __init__(s, W, tag, k, sub, most=40):
        z = np.load(f"{W}/{sub}/{tag}.npz"); R = z["rules"]; n = len(R); F = np.unpackbits(z["F"], axis=1, count=n).astype(bool); x = np.flatnonzero(F.sum(0) <= most); F = F[:, x]; E = np.unpackbits(z["E"], axis=1, count=n)[:, x].astype(bool)
        o = np.load(f"{W}/fa/{tag}.npz"); R0 = np.load(f"{W}/cand_{k}.npz")["rules"]; m = len(R0); F0 = np.unpackbits(o["F"], axis=1, count=m); y = np.flatnonzero((R0[:, 0] > NEVER) & (F0.sum(0) <= most) & o["ok"] & (o["hits"] >= 50))
        s.R = np.concatenate([R[x], R0[y]]); s.F = np.c_[F, F0[:, y].astype(bool)]; s.E = np.c_[E, np.unpackbits(o["E"], axis=1, count=m)[:, y].astype(bool)]; s.hits = np.r_[z["hits"][x], o["hits"][y]]
        act = np.load(f"{W}/fa/act_{tag}.npz"); s.L = chance(s.R, act); s.names = z["names"]; s.T = len(s.names); s.kd = s.R[:, 0]; assert list(s.names) == list(o["names"]) == list(act["names"])
        if "bug" in z.files: s.bug = np.c_[z["bug"][:, x], o["bug"][:, y]]; s.fix = np.c_[z["fix"][:, x], o["fix"][:, y]]; s.div = z["div"]
def evidence(d, rows):
    """For rules with no or one failure in `rows`: the failing test (-1 if none) and evidence from the other tests."""
    d.sib = siblings(d, rows); F = d.F[rows]; f = F.sum(0); q = np.flatnonzero(f <= 1); who = np.where(f[q] == 1, F[:, q].argmax(0), -1); L = d.L[rows][:, q]; E = d.E[rows][:, q]; b = np.flatnonzero(who >= 0); L[who[b], b] = 0; E[who[b], b] = False
    return q, who, dict(sup=E.sum(0), tot=L.sum(0), n1=(L >= 1).sum(0), n3=(L >= 3).sum(0), n10=(L >= 10).sum(0), lg=np.log1p(L).sum(0))
def learned(d, q, who, ev, lam=1.0):
    """Logistic model per shape group: would this rule have failed in an unseen test? Each failing test weighs the same. Score = -log odds."""
    kd = d.kd[q]; out = np.zeros(len(q)); ln = np.log1p
    for ks in ((RESPONSE,), (STABLE,), (NEVER,), (ONEHOT, ONEHOT0), (EQUAL,), (COPY,)):
        m = np.isin(kd, ks); y = who[m] >= 0
        if not m.any(): continue
        X = np.stack([ln(ev[c][m].astype(float)) for c in (("sup", "tot", "n1", "n3", "n10", "lg") if ks[0] <= NEVER else ("sup",))] + ([] if ks[0] <= NEVER else [ln(d.R[q][m, 6].astype(float))]), 1); X = (X - X.mean(0)) / (X.std(0) + 1e-9); X = np.c_[np.ones(len(X)), X]
        w = np.full(len(y), 1.0)
        if y.any(): c = np.bincount(who[m][y], minlength=d.T); w[y] = 1 / c[who[m][y]]
        w[~y] = 0.01; b = np.zeros(X.shape[1]); reg = lam * np.eye(len(b)); reg[0, 0] = .01   # a constant: good rules are many and all alike
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); H = (X * (w * p * (1 - p))[:, None]).T @ X + reg; s = np.linalg.solve(H, X.T @ (w * (y - p)) - reg @ b); b += s
            if abs(s).max() < 1e-6: break
        out[m] = -(X @ b)
    return out
def siblings(d, rows):
    """Per rule, how often other rules on its two signals survive many tests and then break (in 1 to 3 of `rows`)."""
    f = d.F[rows].sum(0); late = ((f >= 1) & (f <= 3)).astype(float); n = (f <= 3).astype(float); m = int(d.R[:, [2, 4]].max()) + 1; a = d.R[:, 2]; b = np.where(d.R[:, 4] < 0, a, d.R[:, 4]); x = np.zeros(m); y = np.zeros(m)
    for c in (a, b): x += np.bincount(c, late, m); y += np.bincount(c, n, m)
    r = lambda c: (x[c] - late + 1) / (y[c] - n + 4); return np.maximum(r(a), r(b))
SIB = {}
def with_sib(base):
    def f(d, q, who, ev):
        s = base(d, q, who, ev); return np.log1p(np.maximum(s, 0)) - 2 * np.log(d.sib[q])
    return f
SCORES = dict(support=lambda d, q, w, e: e["sup"].astype(float), n3=lambda d, q, w, e: np.where(d.kd[q] <= NEVER, e["n3"], e["sup"] / 10).astype(float), chance=lambda d, q, w, e: np.where(d.kd[q] <= NEVER, e["lg"], e["sup"]).astype(float), learned=learned)
def threshold(score, who, T, share):
    """Smallest cut at which at most share * T of the mining tests would have raised an alarm had they been left out."""
    best = np.full(T, -np.inf); b = who >= 0; np.maximum.at(best, who[b], score[b]); s = np.sort(best)[::-1]; m = int(share * T); return np.nextafter(s[m], np.inf) if m < T else -np.inf
def choose(d, rows, name, share):
    q, who, ev = evidence(d, rows); s = SCORES[name](d, q, who, ev); cut = threshold(s, who, len(rows), share); g = who < 0; keep = g & (s >= cut); return q[keep], s[keep], (q, who, s)
def cv(d, name, shares, folds=10, seed=20261218):
    order = np.random.default_rng(seed).permutation(d.T); bad = {x: 0 for x in shares}; size = {x: [] for x in shares}
    for f in range(folds):
        te = np.sort(order[f::folds]); tr = np.setdiff1d(np.arange(d.T), te); q, who, ev = evidence(d, tr); s = SCORES[name](d, q, who, ev); g = who < 0
        for x in shares: k = q[g & (s >= threshold(s, who, len(tr), x))]; bad[x] += int(d.F[np.ix_(te, k)].any(1).sum()); size[x].append(len(k))
    return {x: (bad[x], d.T, int(np.median(size[x]))) for x in shares}
SCORES["n3sib"] = with_sib(SCORES["n3"]); SCORES["chsib"] = with_sib(SCORES["chance"]); SCORES["sib"] = lambda d, q, w, e: -d.sib[q]
