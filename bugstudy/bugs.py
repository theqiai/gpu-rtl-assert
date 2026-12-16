#!/usr/bin/env python3
"""Rebuild each reproduced bug with the study harness and run study.py on it. bugs.py <work dir> [jobs]; restartable."""
import concurrent.futures as cf, csv, glob, os, shutil, subprocess, sys
W = os.path.abspath(sys.argv[1]); J = int(sys.argv[2]) if len(sys.argv) > 2 else 1; H = os.path.dirname(os.path.abspath(__file__))
CFG = {"rva23": "profile_rva23s64", "perf64": "profile_perf64_axi", "bp1": "e_bp_unicore_cfg", "bp4": "e_bp_multicore_4_cfg"}; FIRST = ("rva23", "bp1"); bp = lambda k: k.startswith("bp")
CV = [":(glob)core/**/*.sv", ":(glob)core/**/*.svh"]; BPP = [f":(glob){d}/src/**" for d in ("bp_common", "bp_fe", "bp_be", "bp_me", "bp_top")]; os.makedirs(W + "/r", exist_ok=True); os.makedirs(W + "/v2", exist_ok=True)
sh = lambda *a, **k: subprocess.run(a, capture_output=True, text=True, **k)
# Reproduced, but not a functional fix (read by hand): removes an assertion that stopped the simulation.
NOT_BUGS = {"3cdb64b1"}
rows = [r for f in ("campaign.csv", "campaign_bp.csv") for r in csv.DictReader(open(f"{W}/{f}")) if r["status"] == "reproduced"]; pick = {}
for r in rows:
    if r["commit"] not in pick or r["config"] in FIRST: pick[r["commit"]] = r
def one(r):
    c, k = r["commit"], r["config"]; G, P = (W + "/black-parrot", BPP) if bp(k) else (W + "/cva6", CV); td = f"{W}/t/{k}" if bp(k) else f"{W}/t/cva6_{k}"; out = f"{W}/r/{c}_{k}"
    if c in NOT_BUGS or os.path.exists(out + ".json") or not os.path.exists(f"{W}/cand_{k}.npz"): return
    T, O = f"{W}/v2/{c}", f"{W}/o/s_{c}_{k}"
    if not os.path.exists(O + "/sim"):
        shutil.rmtree(T, ignore_errors=True); sh("cp", "-cR", G, T); sh("git", "-C", T, "update-index", "-q", "--refresh")
        p = sh("git", "-C", G, "diff", f"{c}^", c, "--", *P).stdout
        subprocess.run(["git", "apply", "-R", "--3way", "-"], input=p, cwd=T, capture_output=True, text=True, check=True); sh("sh", H + ("/bp_build.sh" if bp(k) else "/cva6_build.sh"), T, CFG[k], O); shutil.rmtree(T)
        for x in glob.glob(O + "/*.o") + glob.glob(O + "/Vtop*.cpp"): os.remove(x)
    q = sh(W + "/py/bin/python", H + "/study.py", "bug", k, f"{W}/o/ref_{k}", O, td, f"{W}/{k}.pass", f"{W}/cand_{k}.npz", r["triggers"], out)
    print(q.stdout.strip() or q.stderr[-600:], "\n     ", r["subject"][:90], flush=True)
with cf.ThreadPoolExecutor(J) as ex: list(ex.map(one, pick.values()))
