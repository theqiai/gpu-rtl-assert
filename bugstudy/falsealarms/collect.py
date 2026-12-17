#!/usr/bin/env python3
"""Per rule and per test: was it exercised, did it fail, and on a trigger when. collect.py <work dir> <ref|bugs>   -> <work dir>/fa/*.npz"""
import csv, glob, json, os, shutil, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mine import *
from study import load, NONE
W = os.path.abspath(sys.argv[1]); os.makedirs(W + "/fa", exist_ok=True); TD = lambda k: f"{W}/t/{k}" if k[:2] == "bp" else f"{W}/t/cva6_{k}"
def matrix(build, recs, k, names):
    tmp = tempfile.mkdtemp(); E, F, hits, bad = [], [], np.zeros(len(recs), np.uint64), []
    for name, res, cyc, h, f in evaluate(build, recs, [f"{TD(k)}/{n}.elf" for n in names], tmp):
        if res != "pass": bad.append(name)
        E.append(np.packbits(h > 0)); F.append(np.packbits(f != NONE)); hits += h
    shutil.rmtree(tmp); return np.array(E), np.array(F), hits, bad
def names_of(k): return [l.strip() for l in open(f"{W}/{k}.pass")]
if sys.argv[2] == "ref":
    for k in ("rva23", "perf64", "bp1"):
        t0 = time.time(); rules, recs, ok = load(f"{W}/cand_{k}.npz", f"{W}/o/ref_{k}"); E, F, hits, bad = matrix(f"{W}/o/ref_{k}", recs, k, names_of(k))
        assert not bad, bad; np.savez(f"{W}/fa/ref_{k}.npz", E=E, F=F, hits=hits, ok=ok, names=names_of(k)); print(k, len(rules), len(E), f"{time.time() - t0:.0f} s", flush=True)
else:
    for b in csv.DictReader(open(W + "/bugs.csv")):
        c, k = b["commit"], b["config"]; o = f"{W}/fa/{c}_{k}.npz"
        if os.path.exists(o): continue
        if c == "398727c7": os.environ["KEEP_GOING"] = "1"
        t0 = time.time(); B, R = f"{W}/o/s_{c}_{k}", f"{W}/o/ref_{k}"; trig = json.load(open(f"{W}/r/{c}_{k}.json")); tn = [t["trigger"] for t in trig]; names = [n for n in names_of(k) if n not in tn]
        _, recs, ok = load(f"{W}/cand_{k}.npz", B); _, rr, rok = load(f"{W}/cand_{k}.npz", R); ok &= rok; recs[~ok] = recs[ok][0]; rr[~ok] = rr[ok][0]; E, F, hits, bad = matrix(B, recs, k, names)
        tmp = tempfile.mkdtemp(); f1 = []; f0 = []
        for t in tn:
            (*_, a), = evaluate(B, recs, [f"{TD(k)}/{t}.elf"], tmp); (*_, z), = evaluate(R, rr, [f"{TD(k)}/{t}.elf"], tmp); f1.append(a); f0.append(z)
        shutil.rmtree(tmp); np.savez(o, E=E, F=F, hits=hits, ok=ok, names=names, trig=tn, div=[t["diverges"] for t in trig], bug=np.array(f1), fix=np.array(f0))
        os.environ.pop("KEEP_GOING", None); print(c, k, len(names), "not passing:", bad, f"{time.time() - t0:.0f} s", flush=True)
