#!/usr/bin/env python3
"""analyse.py <work dir>: bugs.csv and the pass marks."""
import csv, glob, json, os, sys
import numpy as np
W = sys.argv[1]; subj = {r["commit"]: r["subject"] for f in ("campaign.csv", "campaign_bp.csv") for r in csv.DictReader(open(f"{W}/{f}"))}; rng = np.random.default_rng(20261216)
rows = []; sets = {}
for j in sorted(glob.glob(W + "/r/*.json")):
    c, k = os.path.basename(j)[:-5].split("_"); R = json.load(open(j)); Z = [np.load(f"{j[:-5]}.{r['trigger']}.npz") for r in R]; kept = Z[0]["kept"]; st = np.unique(np.concatenate([z["strict"] for z in Z])); lo = np.unique(np.concatenate([z["loose"] for z in Z])); fa = np.unique(np.concatenate([z["false"] for z in Z]))
    sets[c] = (len(kept), len(st), len(lo)); rows.append([c, k, len(R), len(kept), len(st), len(lo), len(fa), min([r["first"] for r in R if r["first"] >= 0], default=-1), min(r["diverges"] for r in R), min(r["cycles"] for r in R), subj[c]])
with open(W + "/bugs.csv", "w", newline="") as f: w = csv.writer(f); w.writerow("commit config triggers rules real_alarms_before_divergence real_alarms false_alarms first_real_cycle divergence_cycle end_cycle subject".split()); w.writerows(rows)
for d, ks in (("all", "rva23 perf64 bp1 bp4"), ("CVA6", "rva23 perf64"), ("BlackParrot", "bp1 bp4")):
    q = [r for r in rows if r[1] in ks.split()]; n = len(q); print(f"{d}: {n} bugs; strict {sum(r[4] > 0 for r in q)}, loose {sum(r[5] > 0 for r in q)}; no false alarm on the trigger: {sum(r[6] == 0 for r in q)}; strict median alarms among caught {np.median([r[4] for r in q if r[4]] or [0])}; false alarms median {np.median([r[6] for r in q])}")
for m in (64, 512, 4096, 16384, 10**9):
    draws = [[(rng.hypergeometric(s, n - s, min(m, n)) > 0, rng.hypergeometric(l, n - l, min(m, n)) > 0) for n, s, l in sets.values()] for _ in range(100)]; a = np.array(draws).sum(1); print("subset", m, "strict median", np.median(a[:, 0]), "range", a[:, 0].min(), a[:, 0].max(), " loose median", np.median(a[:, 1]))
for r in rows: print(*r[:10], r[10][:75])
