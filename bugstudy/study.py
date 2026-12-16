#!/usr/bin/env python3
"""study.py loo <cfg> <ref build> <test dir> <pass list> <cand.npz> <out.csv>      false alarms on tests left out of mining
   study.py bug <cfg> <ref build> <bug build> <test dir> <pass list> <cand.npz> <triggers> <out prefix>"""
import csv, json, os, time, shutil, sys, tempfile
import numpy as np
from mine import *
MIN_HITS, NONE = 50, 0xFFFFFFFF
def load(cand, build):
    z = np.load(cand); rules = z["rules"]; at = {n: p for p, b, n in signals(build)}; bt = {n: b for p, b, n in signals(build)}
    sig = np.array([at[n] if n in at and bt[n] == b else -1 for n, b in zip(z["names"], z["bits"])], np.int64); recs, ok = pack(rules, sig); return rules, recs, ok
def suite(build, recs, elfs, tmp, expect=True):
    n = len(recs); fails, last, hits, per = np.zeros(n, np.uint16), np.full(n, -1, np.int32), np.zeros(n, np.uint64), []
    for i, (name, res, cyc, h, f) in enumerate(evaluate(build, recs, elfs, tmp)):
        if expect and res != "pass": raise SystemExit(f"{name}: {res} on {build}")
        bad = f != NONE; fails += bad; last[bad] = i; hits += h; per.append((name, cyc, int(bad.sum())))
    return fails, last, hits, per
def executed(build, elf):
    """Retired program counters, with the cycle of each."""
    _, n, t = run(build, elf, {"MAX": "400000"}, ("+trace",)); out = []
    for l in t.splitlines():
        w = l.split()
        if len(w) >= 3 and w[0].isdigit(): out.append((int(w[0]), w[2] if w[1] == "trap" else w[1]))
    return n, out
def loo(cfg, ref, tdir, plist, cand, out):
    names = [l.strip() for l in open(plist)]; tmp = tempfile.mkdtemp(); rules, recs, ok = load(cand, ref); elfs = [f"{tdir}/{n}.elf" for n in names]
    fails, last, hits, per = suite(ref, recs, elfs, tmp); good = (fails == 0) & (hits >= MIN_HITS) & ok; np.savez_compressed(out[:-4] + ".npz", fails=fails, last=last, hits=hits)
    once = np.bincount(last[(fails == 1) & (hits >= MIN_HITS) & ok], minlength=len(names))   # hits outside the test are checked to first order only
    print(f"{len(rules)} candidates; {int(good.sum())} hold on all {len(names)} tests:", {KIND[k]: int((good & (rules[:, 0] == k)).sum()) for k in range(7)})
    with open(out, "w", newline="") as f: w = csv.writer(f); w.writerow(["config", "left_out_test", "cycles", "false_alarm_rules"]); w.writerows([cfg, n, c, int(o)] for (n, c, _), o in zip(per, once))
    print(f"left-out tests with a false alarm: {int((once > 0).sum())} of {len(names)}; rules per test: median {int(np.median(once))}, mean {once.mean():.0f}, max {once.max()}"); shutil.rmtree(tmp)
def bug(cfg, ref, bld, tdir, plist, cand, trig, out):
    trig = trig.split(); names = [l.strip() for l in open(plist) if l.strip() not in trig]; tmp = tempfile.mkdtemp()
    rules, recs, ok = load(cand, bld); _, rr, rok = load(cand, ref); ok &= rok; idx = np.flatnonzero(ok)
    fails, _, hits, _ = suite(bld, recs[idx], [f"{tdir}/{n}.elf" for n in names], tmp); idx = idx[(fails == 0) & (hits >= MIN_HITS)]; res = []
    for t in trig:
        e = f"{tdir}/{t}.elf"; (_, r1, c1, _, f1), = evaluate(bld, recs[idx], [e], tmp); (_, r0, c0, _, f0), = evaluate(ref, rr[idx], [e], tmp)
        _, pr = executed(ref, e); _, pb = executed(bld, e); known = {p for _, p in pr}; div = next((c for c, p in pb if p not in known), c1)
        real = (f1 != NONE) & (f0 == NONE); strict = real & (f1 < div)
        res.append(dict(trigger=t, result=r1, cycles=c1, fixed_result=r0, diverges=div, rules=len(idx), strict=int(strict.sum()), loose=int(real.sum()), false=int((f0 != NONE).sum()), first=int(f1[real].min()) if real.any() else -1))
        np.savez_compressed(f"{out}.{t}.npz", kept=idx, strict=idx[strict], loose=idx[real], false=idx[f0 != NONE], first=f1[real])
    json.dump(res, open(out + ".json", "w"), indent=1); print(os.path.basename(out), *[{k: r[k] for k in ("trigger", "result", "cycles", "diverges", "rules", "strict", "loose", "false")} for r in res], sep="\n   ", flush=True); shutil.rmtree(tmp)
if __name__ == "__main__": {"loo": loo, "bug": bug}[sys.argv[1]](*sys.argv[2:])
