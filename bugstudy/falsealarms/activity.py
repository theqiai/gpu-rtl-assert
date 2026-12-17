#!/usr/bin/env python3
"""Per test and per signal bit used by a rule: cycles high, and toggles. activity.py <work dir> <ref|bugs>  -> <work dir>/fa/act_*.npz"""
import csv, json, os, shutil, sys, tempfile, time
import concurrent.futures as cf
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mine import *
W = os.path.abspath(sys.argv[1]); TD = lambda k: f"{W}/t/{k}" if k[:2] == "bp" else f"{W}/t/cva6_{k}"
def bits_of(k):
    """Every (signal, bit) a two-bit rule names, as one sorted array of signal * 4096 + bit; signals over 4096 bits are skipped by load()."""
    R = np.load(f"{W}/cand_{k}.npz")["rules"]; R = R[R[:, 0] <= NEVER].astype(np.int64); return np.unique(np.concatenate([R[:, 2] << 20 | R[:, 3], R[:, 4] << 20 | R[:, 5]]))
def go(build, k, names, out):
    if os.path.exists(out): return
    t0 = time.time(); u = bits_of(k); z = np.load(f"{W}/cand_{k}.npz"); at = {n: p for p, b, n in signals(build)}; sig = np.array([at.get(n, -1) for n in z["names"]], np.int64)
    p = np.where(sig[u >> 20] >= 0, sig[u >> 20] + (u & 0xFFFFF), 0); r = np.zeros((len(u), 10), np.uint32); r[:, 0] = NEVER; r[:, 1] = r[:, 3] = p // 32; r[:, 2] = r[:, 4] = 1 << (p % 32).astype(np.uint32); r[:, 5] = 1
    tmp = tempfile.mkdtemp(); r.tofile(tmp + "/r.bin")
    def one(n):
        f = f"{tmp}/{n}"; _, cyc, _ = run(build, f"{TD(k)}/{n}.elf", {"RULES": tmp + "/r.bin", "FIRST": f + ".f", "TOG": f + ".t", "SNAPS": "1024", "MAX": "400000"}); h = np.fromfile(f + ".f", np.uint32)[:len(u)]; t = np.fromfile(f + ".t", np.uint32)[p]; os.remove(f + ".f"); os.remove(f + ".t"); return cyc, h, t
    with cf.ThreadPoolExecutor(JOBS) as ex: q = list(ex.map(one, names))
    shutil.rmtree(tmp); np.savez(out, bits=u, names=names, cyc=[x[0] for x in q], high=np.array([x[1] for x in q]), tog=np.array([x[2] for x in q])); print(out, len(u), f"{time.time() - t0:.0f} s", flush=True)
names_of = lambda k: [l.strip() for l in open(f"{W}/{k}.pass")]
if sys.argv[2] == "ref":
    for k in ("rva23", "perf64", "bp1"): go(f"{W}/o/ref_{k}", k, names_of(k), f"{W}/fa/act_ref_{k}.npz")
else:
    for b in csv.DictReader(open(W + "/bugs.csv")):
        c, k = b["commit"], b["config"]; tn = [t["trigger"] for t in json.load(open(f"{W}/r/{c}_{k}.json"))]
        if c == "398727c7": os.environ["KEEP_GOING"] = "1"
        go(f"{W}/o/s_{c}_{k}", k, [n for n in names_of(k) if n not in tn], f"{W}/fa/act_{c}_{k}.npz"); os.environ.pop("KEEP_GOING", None)
