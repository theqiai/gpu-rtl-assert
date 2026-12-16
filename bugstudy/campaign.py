#!/usr/bin/env python3
"""Find real bugs: revert every commit of a range on its own, rebuild, run the design's whole test suite.
A commit whose reversal makes a passing test fail is a reproduced bug; those tests are its triggers.
campaign.py <work dir> <since date> <jobs> [cva6|bp]     Appends to <work dir>/campaign.csv (restartable)."""
import concurrent.futures as cf, csv, glob, hashlib, os, shutil, subprocess, sys, threading
W, SINCE, JOBS = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]); H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[4] if len(sys.argv) > 4 else "cva6"; lock = threading.Lock()
if D == "cva6":
    CFG = {"rva23": "profile_rva23s64", "perf64": "profile_perf64_axi"}; G, OUT, BUILD = W + "/cva6", W + "/campaign.csv", "/cva6_build.sh"; REF, TD = W + "/o/cva6_%s", W + "/t/cva6_%s"
    PATHS = [":(glob)core/**/*.sv", ":(glob)core/**/*.svh"]
else:
    CFG = {"bp1": "e_bp_unicore_cfg", "bp4": "e_bp_multicore_4_cfg"}; G, OUT, BUILD = W + "/black-parrot", W + "/campaign_bp.csv", "/bp_build.sh"; REF, TD = W + "/o/ref_%s", W + "/t/%s"
    PATHS = [f":(glob){d}/src/**" for d in ("bp_common", "bp_fe", "bp_be", "bp_me", "bp_top")]
os.makedirs(W + "/cwd", exist_ok=True)
sh = lambda *a, **k: subprocess.run(a, capture_output=True, text=True, **k)
def suite(sim, tests):
    def one(t):
        r = sh(sim, t, cwd=W + "/cwd", errors="replace"); l = [x for x in r.stdout.splitlines() if x.startswith("result")]
        return os.path.basename(t)[:-4], tuple(l[0].split(",")[1:4]) if l else ("crash", str(r.returncode), "0")
    with cf.ThreadPoolExecutor(3) as ex: return dict(ex.map(one, tests))
def digest(d):
    h = hashlib.sha256()
    for f in sorted(glob.glob(d + "/Vtop*.cpp") + glob.glob(d + "/Vtop*.h")): h.update(open(f, "rb").read())
    return h.hexdigest()
tests = {c: sorted(glob.glob(TD % c + "/*.elf")) for c in CFG}; base = {}; dig = {}
for c in CFG:
    base[c] = {k: v for k, v in suite(REF % c + "/sim", tests[c]).items() if v[0] == "pass"}; dig[c] = digest(REF % c)
    print(c, len(base[c]), "of", len(tests[c]), "tests pass on the reference", flush=True)
done = {(r["commit"], r["config"]) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
if not done: open(OUT, "w").write("commit,date,config,status,flipped,triggers,subject\n")
def record(*r):
    with lock, open(OUT, "a", newline="") as f: csv.writer(f).writerow(r)
    print(*r[:5], r[6][:70], flush=True)
def commit(line):
    c, date, subj = line.split("|", 2); todo = [k for k in CFG if (c, k) not in done]
    if not todo: return
    T = f"{W}/v/{c}"; shutil.rmtree(T, ignore_errors=True); os.makedirs(W + "/v", exist_ok=True); sh("cp", "-cR", G, T); sh("git", "-C", T, "update-index", "-q", "--refresh")
    p = sh("git", "-C", G, "diff", f"{c}^", c, "--", *PATHS).stdout
    r = subprocess.run(["git", "apply", "-R", "--3way", "-"], input=p, cwd=T, capture_output=True, text=True)
    if r.returncode or "conflict" in r.stderr:
        for k in todo: record(c, date, k, "revert conflicts", 0, "", subj)
        shutil.rmtree(T); return
    for k in todo:
        O = f"{W}/o/b_{c}_{k}"; shutil.rmtree(O, ignore_errors=True); a = ("sh", H + BUILD, T, CFG[k], O)
        r = sh(*a, env={**os.environ, "VERILATE_ONLY": "1"})
        if not os.path.exists(O + "/Vtop.mk"): record(c, date, k, "does not build", 0, "", subj); shutil.rmtree(O, ignore_errors=True); continue
        if digest(O) == dig[k]: record(c, date, k, "same netlist", 0, "", subj); shutil.rmtree(O); continue
        sh(*a)
        if not os.path.exists(O + "/sim"): record(c, date, k, "does not build", 0, "", subj); shutil.rmtree(O, ignore_errors=True); continue
        res = suite(O + "/sim", [t for t in tests[k] if os.path.basename(t)[:-4] in base[k]]); f = sorted(t for t, v in res.items() if v[0] != "pass")
        record(c, date, k, "reproduced" if f else "no test notices", len(f), " ".join(f), subj)
        if not f: shutil.rmtree(O)
        else:
            for x in glob.glob(O + "/*.o") + glob.glob(O + "/*.cpp") + glob.glob(O + "/*.a"): os.remove(x)
    shutil.rmtree(T)
L = sh("git", "-C", G, "log", "--no-merges", f"--since={SINCE}", "--format=%h|%cs|%s", "--", *PATHS).stdout.splitlines()
print(len(L), "commits", flush=True)
with cf.ThreadPoolExecutor(JOBS) as ex: list(ex.map(commit, L))
print("campaign finished")
