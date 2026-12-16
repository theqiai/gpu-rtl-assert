#!/usr/bin/env python3
"""Candidates were drawn from bits that toggle on the FIXED build in any test, triggers included. Count again using only rules whose bits
all toggle in the mining tests on the BUGGY build, and no COPY/EQUAL rule if a trigger was among the traced tests. leak.py <work dir>"""
import csv, glob, json, os, random, sys, tempfile, concurrent.futures as cf
import numpy as np
from mine import *
W = os.path.abspath(sys.argv[1]); out = []; tmp = tempfile.mkdtemp(); np.array([[NEVER, 0, 1, 0, 2, 1, 0, 0, 0, 0]], np.uint32).tofile(tmp + "/none.bin")
for b in csv.DictReader(open(W + "/bugs.csv")):
    c, k = b["commit"], b["config"]; td = f"{W}/t/{k}" if k[:2] == "bp" else f"{W}/t/cva6_{k}"; B = f"{W}/o/s_{c}_{k}"; trig = [r["trigger"] for r in json.load(open(f"{W}/r/{c}_{k}.json"))]
    names = [l.strip() for l in open(f"{W}/{k}.pass")]; pick = random.Random(SEED + 1).sample(names, 24); traced = any(t in pick for t in trig)
    if int(b["real_alarms_before_divergence"]) == 0: out.append((c, k, 0, 0, traced)); continue
    def t1(n):
        f = f"{tmp}/{n}.tog"; run(B, f"{td}/{n}.elf", {"RULES": tmp + "/none.bin", "TOG": f, "SNAPS": "1024"}); v = np.fromfile(f, np.uint32); os.remove(f); return v > 0
    with cf.ThreadPoolExecutor(JOBS) as ex: tog = np.logical_or.reduce(list(ex.map(t1, [n for n in names if n not in trig])))
    z = np.load(f"{W}/cand_{k}.npz"); R = z["rules"]; at = {n: p for p, _, n in signals(B)}; keep = 0; st = np.unique(np.concatenate([np.load(f"{W}/r/{c}_{k}.{t}.npz")["strict"] for t in trig]))
    for i in st:
        kd, w, a, ab, s, sb, ln, _ = map(int, R[i])
        if kd <= NEVER: good = tog[at[z["names"][a]] + ab] and tog[at[z["names"][s]] + sb]
        elif kd in (EQUAL, COPY): good = not traced
        else: good = True
        keep += bool(good)
    out.append((c, k, len(st), keep, traced)); print(*out[-1], flush=True)
csv.writer(open(W + "/leak.csv", "w")).writerows([("commit", "config", "real_alarms", "real_alarms_without_leak", "trigger_was_traced")] + out); print("bugs caught", sum(o[2] > 0 for o in out), "without the leak", sum(o[3] > 0 for o in out))
