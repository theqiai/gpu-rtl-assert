"""How strongly the mining tests support a rule: failures expected by chance if its two signals moved independently."""
import numpy as np
RESPONSE, STABLE, NEVER, ONEHOT, ONEHOT0, EQUAL, COPY = range(7)
def chance(rules, act, rows=slice(None)):
    """float32 (tests, rules): expected chance failures per test; field rules get 0 here."""
    u = act["bits"]; N = act["cyc"][rows].astype(np.float32)[:, None]; H = act["high"][rows].astype(np.float32); T = act["tog"][rows].astype(np.float32); out = np.zeros((len(N), len(rules)), np.float32)
    two = np.flatnonzero(rules[:, 0] <= NEVER); R = rules[two].astype(np.int64); a = np.searchsorted(u, R[:, 2] << 20 | R[:, 3]); b = np.searchsorted(u, R[:, 4] << 20 | R[:, 5]); k, w = R[:, 0], R[:, 1].astype(np.float32)
    for s in range(0, len(two), 100000):
        q = slice(s, s + 100000); ha, hb, ta, tb = H[:, a[q]], H[:, b[q]], T[:, a[q]], T[:, b[q]]; ea = np.where(ha > 0, np.maximum(ta / 2, 1), 0); eb = np.where(hb > 0, np.maximum(tb / 2, 1), 0)
        nev = np.minimum(ea * hb / N + eb * ha / N, np.minimum(ea, eb)); st = np.minimum(ha * tb / N * w[q], np.minimum(tb, ea * 2)); lo = np.maximum(0, 1 - hb / N - w[q] * tb / 2 / N); re = ea * lo
        out[:, two[q]] = np.where(k[q] == NEVER, nev, np.where(k[q] == STABLE, st, re))
    return out
