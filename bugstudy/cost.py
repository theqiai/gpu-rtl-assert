#!/usr/bin/env python3
"""GPU rule checking against the same rules compiled by Verilator as assertions, on CVA6.
cost.py build|check|run|summarize <work dir>   rules: those that hold on every test of the reference (loo_rva23.npz)"""
import csv, math, os, random, re, statistics, subprocess, sys, tempfile, time
import numpy as np
from mine import KIND
from study import load, signals, MIN_HITS
W = os.path.abspath(sys.argv[2]); REF = W + "/o/ref_rva23"; H = os.path.dirname(os.path.abspath(__file__)); D = W + "/cost"; os.makedirs(D, exist_ok=True); START = 11; BLOCKS = 8
rules, recs, ok = load(W + "/cand_rva23.npz", REF); z = np.load(W + "/cand_rva23.npz"); l = np.load(W + "/loo_rva23.npz")
names = [str(n) for n in z["names"]]; bits = z["bits"]; good = np.flatnonzero((l["fails"] == 0) & (l["hits"] >= MIN_HITS) & ok)
good = np.array([i for i in good if "__V" not in names[rules[i, 2]] and (rules[i, 4] < 0 or "__V" not in names[rules[i, 4]])]); good = np.random.default_rng(20261216).permutation(good)
skip = set(map(int, open(D + "/skip.txt").read().split())) if os.path.exists(D + "/skip.txt") else set()
path = lambda s: re.sub(r"__BRA__(\d+)__KET__", r"[\1]", names[s].replace("__DOT__", "."))
def use(): return np.array([i for i in good if rules[i, 2] not in skip and rules[i, 4] not in skip])
def sizes(): return [512, 4096, len(use())]
def sv(n):
    pick = use()[:n]; flat = {}; body = []; f = lambda s: flat.setdefault(int(s), f"s{len(flat)}")
    for k, i in enumerate(pick):
        kd, w, a, ab, b, bb, ln, _ = map(int, rules[i]); A = f"{f(a)}[{ab}]" if kd < 3 else f"{f(a)}[{ab}+:{ln}]"; B = "" if b < 0 else f"{f(b)}[{bb}]" if kd < 3 else f"{f(b)}[{bb}+:{ln}]"; g = f"cyc > {START + 3 + (w if kd != 2 else 1)}"
        if kd == 2: p = f"({g}) |-> !({A} && {B})"
        elif kd == 0: p = f"({g} && $past({A}, {w})) |-> ({' || '.join([B] + [f'$past({B}, {j})' for j in range(1, w)])})"
        elif kd == 1: p = f"({g} && $past({A}, {w})) |-> ({' && '.join(f'{B} == $past({B}, {j})' for j in range(1, w + 1))})"
        elif kd in (3, 4): p = f"({g}) |-> {'$onehot' if kd == 3 else '$onehot0'}({A})"
        else:
            src = f"$past({B}, {w})" if w else B; p = f"({g}) |-> ({A} == {src})" if kd == 5 else f"({g} && {A} != $past({A}, 1)) |-> ({A} == {src})"
        body.append(f'  assert property (@(posedge clk) {p}) else if (!failed[{k}]) begin failed[{k}] = 1\'b1; $display("SVA_FAIL %0d", {k}); end\n')
    return ("/* verilator lint_off WIDTH */\nmodule mined_rules (input wire clk);\n  bit [%d:0] failed; int unsigned cyc; always @(posedge clk) cyc <= cyc + 1;\n" % (n - 1)
            + "".join(f"  wire [{int(bits[s]) - 1}:0] {v} = {path(s)};\n" for s, v in flat.items()) + "".join(body) + "endmodule\nbind ariane_testharness mined_rules mined_rules_i (.clk(clk_i));\n"), list(flat)
def build():
    global skip
    for n in (0, 1, 2)[::-1]:
        for _ in range(40):
            m = sizes()[n]; t, sg = sv(m); open(D + f"/sva{n}.sv", "w").write(t); t0 = time.time(); O = D + f"/b{n}"
            r = subprocess.run(["sh", H + "/cva6_build.sh", W + "/cva6", "profile_rva23s64", O, D + f"/sva{n}.sv"], capture_output=True, text=True); bad = {sg[int(x) - 4] for x in re.findall(rf"%Error[^\n]*sva{n}\.sv:(\d+):", r.stderr + r.stdout) if 0 <= int(x) - 4 < len(sg)}
            if not bad: break
            skip |= bad; open(D + "/skip.txt", "w").write("\n".join(map(str, skip))); print("signals Verilator cannot name from outside:", len(skip), flush=True)
        print(n, m, "rules, build", f"{time.time() - t0:.0f} s", os.path.exists(O + "/sim"), r.stderr[-300:] if not os.path.exists(O + "/sim") else "", flush=True)
    for n, m in enumerate(sizes()): recs[use()[:m]].tofile(D + f"/r{n}.bin")
def go(arm, n, prog):
    sim = REF if arm != "sva" else D + f"/b{n}"; e = {**os.environ, "SNAPS": "1024"}
    if arm == "gpu": e.update(RULES=D + f"/r{n}.bin", FIRST=D + "/f.bin")
    t0 = time.perf_counter(); r = subprocess.run([sim + "/sim", f"{W}/t/cva6_rva23/{prog}.elf"], env=e, capture_output=True, text=True); dt = time.perf_counter() - t0
    q = next(x for x in r.stdout.splitlines() if x.startswith("result")).split(","); return dt, float(q[4]), int(q[3]), q[1], {int(x) for x in re.findall(r"SVA_FAIL (\d+)", r.stdout)}
def check():
    """Do the compiled assertions and the GPU flag the same rules? Kept rules hold everywhere, so this uses 3000 rejected candidates of every kind."""
    global good
    c = np.array([i for k in range(7) for i in np.random.default_rng(k).permutation(np.flatnonzero((l["fails"] > 0) & ok & (rules[:, 0] == k)))[:3000] if "__V" not in names[rules[i, 2]] and (rules[i, 4] < 0 or "__V" not in names[rules[i, 4]])])
    good = np.random.default_rng(5).permutation(c)[:3000]; n = 3
    for _ in range(40):
        u = use(); t, sg = sv(len(u)); open(D + "/sva3.sv", "w").write(t); r = subprocess.run(["sh", H + "/cva6_build.sh", W + "/cva6", "profile_rva23s64", D + "/b3", D + "/sva3.sv"], capture_output=True, text=True)
        bad = {sg[int(x) - 4] for x in re.findall(r"%Error[^\n]*sva3\.sv:(\d+):", r.stderr + r.stdout) if 0 <= int(x) - 4 < len(sg)}
        if not bad: break
        skip.update(bad)
    recs[u].tofile(D + "/r3.bin")
    for prog in ("bench_median", "rv64h_p_vs_napot_gstage", "rv64ui_v_add", "bench_mm"):
        *_, s = go("sva", n, prog); go("gpu", n, prog); v = np.fromfile(D + "/f.bin", np.uint32); m = len(v) // 2; g = {int(i) for i in np.flatnonzero(v[m:] != 0xFFFFFFFF)}
        print(prog, len(u), "rules; gpu flags", len(g), "assertions flag", len(s), "both", len(g & s), "differ:", {KIND[k]: sum(int(rules[u[i], 0] == k) for i in g ^ s) for k in range(7)}, "first gpu-only cycles", sorted(int(v[m + i]) for i in g - s)[:5])
def run():
    arms = [("off", 0)] + [(a, n) for n in range(3) for a in ("gpu", "sva")]; R = random.Random(7); S = sizes()
    with open(W + "/cost.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["block", "arm", "rules", "run_s", "wall_s", "cycles", "result", "load"]); [go(a, n, "bench_mm") for a, n in arms]
        for b in range(BLOCKS):
            R.shuffle(arms)
            for a, n in arms: time.sleep(3); d, s, c, q, x = go(a, n, "bench_mm"); w.writerow([b, a, S[n] if a != "off" else 0, f"{s:.4f}", f"{d:.4f}", c, q, f"{os.getloadavg()[0]:.1f}"]); f.flush()
def summarize():
    q = list(csv.DictReader(open(W + "/cost.csv"))); t = {(r["arm"], int(r["rules"]), int(r["block"])): float(r["wall_s"]) for r in q}; B = range(BLOCKS)
    for key in sorted({k[:2] for k in t}, key=lambda k: (k[1], k[0])):
        x = [math.log(t[key + (b,)] / t[("off", 0, b)]) for b in B]; m = statistics.mean(x); h = 2.365 * statistics.stdev(x) / math.sqrt(len(x)); print(key, f"median {statistics.median(t[key + (b,)] for b in B):.2f} s, {math.exp(m):.2f}x no rules [{math.exp(m - h):.2f}, {math.exp(m + h):.2f}]")
globals()[sys.argv[1]]()
