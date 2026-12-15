#!/usr/bin/env python3
"""Baseline: the mined two-bit rules as SystemVerilog assertions compiled into
the model by Verilator, against the same rules on the GPU and in the CPU loop.

  gen        Write uma_sva_<N>.sv and the matching rule file for each N: the
             first N rules of one seeded shuffle of results/exp4_rules.csv, so
             the subsets are nested. Rules whose signals Verilator cannot
             resolve are listed in results/raw/exp7/skip.txt and left out of
             every arm.
  probe      Build the largest set, drop the rules Verilator rejects, repeat
             until it builds (run this instead of gen the first time).
  build      One Vortex S3 simulator per N with the assertions compiled in:
             ../vortex/build-uma/S3_16core_L2_L3.sva<N>.uma
  check      Run the SVA model with the GPU checking the same rules in the same
             process, on three programs, and compare which rules each flags.
  run        Timed comparison on sgemm -n64: 5 blocks, arms in random order.
  summarize  results/exp7_summary.csv and a table on stdout.

Needs results/raw/exp4/rules.txt (scripts/exp4_mine.py all) and the simulator
of scripts/exp4_build.sh. Results: results/exp7_sva.csv, results/exp7_summary.csv,
results/exp7_check.csv.

Semantics. With a, b the two bits of a rule and W its window, the library
evaluates at every captured cycle g >= W (include/uma_verify_pipe.h); the
assertions are gated to start at the same cycle (see START below):
  NEVER     !(a && b)
  RESPONSE  $past(a, W) |-> b || $past(b, 1) || ... || $past(b, W-1)
  STABLE    $past(a, W) |-> b == $past(b, 1) == ... == $past(b, W)
The assertions are written with $past only, which Verilator supports. An
assertion that fails sets a flag and prints its rule number once. It does not
count attempts, which the GPU and CPU arms do; that favours the SVA arm.
"""
import csv
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VORTEX = os.environ.get("VORTEX_HOME", os.path.abspath(os.path.join(REPO, "..", "vortex")))
TOOLDIR = os.environ.get("TOOLDIR", os.path.expanduser("~/tools/vortex"))
SCALE = "S3_16core_L2_L3"
CFG = "-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE -DUMA_SEU"
HOOK = os.path.join(VORTEX, "build-uma", SCALE + ".real.uma")
RAW = os.path.join(REPO, "results", "raw", "exp7")
RULES_TXT = os.path.join(REPO, "results", "raw", "exp4", "rules.txt")
RULES_CSV = os.path.join(REPO, "results", "exp4_rules.csv")
SMALL = [64, 512, 4096]   # plus one arm with every usable rule
SEED = 20261215
BLOCKS = 5
COOLDOWN = 20
PREFIX = "rtlsim_shim.vortex."
# The simulator clocks the model 2 * VX_CFG_RESET_DELAY = 16 times before the
# first captured cycle, and an assertion at a clock edge sees the state the
# previous edge left. Row g of the capture is therefore what an assertion
# samples when its edge counter reads START + g + 1, and "g >= W" becomes
# "cyc > START + W".
START = 16


def tree(n):
    return os.path.join(VORTEX, "build-uma", "%s.sva%d.uma" % (SCALE, n))


def sv_path(inst, leaf):
    """'g_clusters__BRA__2__KET__.cluster...', 'req_align[3]' -> (signal, bit)."""
    name, bit = re.fullmatch(r"(.*)\[(\d+)\]", leaf).groups()
    full = (PREFIX + inst + "." + name).replace("__BRA__", "[").replace("__KET__", "]")
    return full, int(bit)


def load():
    """Rules in file order: (index, kind, window, a, b, rule-file line)."""
    lines = [l.strip() for l in open(RULES_TXT) if l.strip()]
    rows = list(csv.DictReader(open(RULES_CSV)))
    assert len(lines) == len(rows), "rules.txt and exp4_rules.csv differ in length"
    code = {"RESPONSE": 0, "STABLE": 1, "NEVER": 2}
    out = []
    for i, (l, r) in enumerate(zip(lines, rows)):
        f = l.split()
        assert int(f[0]) == code[r["kind"]] and int(f[1]) == int(r["window"]), "rule %d does not match" % i
        out.append((i, r["kind"], int(r["window"]), sv_path(r["instance"], r["a"]), sv_path(r["instance"], r["b"]), l))
    return out


def skipped():
    p = os.path.join(RAW, "skip.txt")
    return {int(x) for x in open(p).read().split()} if os.path.exists(p) else set()


def order(rules):
    """One seeded shuffle of all rules, then the unusable ones removed, so that
    dropping a rule does not reorder the rest."""
    idx = [r[0] for r in rules]
    random.Random(SEED).shuffle(idx)
    skip = skipped()
    return [i for i in idx if i not in skip]


def sizes():
    return SMALL + [len(order(load()))]


def bit(sig, flat):
    """Bit k of a signal, through a flat copy of it: a part-select or a shift
    applied directly to a multi-dimensional packed array does not address the
    bits the way the model stores them."""
    return "%s[%d]" % (flat[sig[0]], sig[1])


def assertion(k, kind, w, a, b, flat):
    A, B = bit(a, flat), bit(b, flat)
    if kind == "NEVER":
        prop = "(cyc > %d) |-> !(%s && %s)" % (START + w, A, B)
    elif kind == "RESPONSE":
        seen = " || ".join([B] + ["$past(%s, %d)" % (B, j) for j in range(1, w)])
        prop = "(cyc > %d && $past(%s, %d)) |-> (%s)" % (START + w, A, w, seen)
    else:
        same = " && ".join("%s == $past(%s, %d)" % (B, B, j) for j in range(1, w + 1))
        prop = "(cyc > %d && $past(%s, %d)) |-> (%s)" % (START + w, A, w, same)
    return ("  assert property (@(posedge clk) %s)\n"
            "    else if (!failed[%d]) begin failed[%d] = 1'b1; $display(\"UMA_SVA_FAIL %%0d\", %d); end\n"
            % (prop, k, k, k))


def gen():
    os.makedirs(RAW, exist_ok=True)
    rules = load()
    if not os.path.exists(os.path.join(RAW, "skip.txt")):
        # A signal Verilator made up (a cell-input temporary) has no name in the source.
        internal = [r[0] for r in rules if "__V" in r[3][0] or "__V" in r[4][0]]
        open(os.path.join(RAW, "skip.txt"), "w").write("".join("%d\n" % i for i in internal))
    idx = order(rules)
    print("gen: %d rules, %d usable" % (len(rules), len(idx)))
    for n in SMALL + [len(idx)]:
        pick = idx[:min(n, len(idx))]
        with open(os.path.join(RAW, "rules_%d.txt" % n), "w") as f:
            f.write("".join(rules[i][5] + "\n" for i in pick))
        with open(os.path.join(RAW, "rules_%d.idx" % n), "w") as f:
            f.write("".join("%d\n" % i for i in pick))
        with open(os.path.join(RAW, "uma_sva_%d.sv" % n), "w") as f:
            f.write("// Generated by scripts/exp7_sva.py. Do not edit.\n"
                    "// %d mined two-bit rules (results/exp4_rules.csv) as concurrent assertions.\n"
                    "/* verilator lint_off WIDTH */\n/* verilator lint_off WIDTHTRUNC */\n"
                    "/* verilator lint_off WIDTHEXPAND */\n/* verilator lint_off UNUSED */\n"
                    "/* verilator lint_off UNUSEDSIGNAL */\n/* verilator lint_off BLKSEQ */\n"
                    "module uma_sva_rules (input wire clk);\n"
                    "  bit [%d:0] failed;\n"
                    "  int unsigned cyc;\n"
                    "  always @(posedge clk) cyc <= cyc + 1;\n" % (len(pick), len(pick) - 1))
            flat, body = {}, []
            for k, i in enumerate(pick):
                _, kind, w, a, b, _ = rules[i]
                for sig in (a[0], b[0]):
                    flat.setdefault(sig, "s%d" % len(flat))
                body.append(assertion(k, kind, w, a, b, flat))
            for sig, name in flat.items():
                f.write("  wire [$bits(%s)-1:0] %s = %s;\n" % (sig, name, sig))
            f.write("// rules\n" + "".join(body))
            f.write("endmodule\n\nbind rtlsim_shim uma_sva_rules uma_sva_rules_i (.clk(clk));\n")
        print("gen: %d rules -> %s" % (len(pick), os.path.join(RAW, "uma_sva_%d.sv" % n)))


def build(sizes):
    env = dict(os.environ)
    env["PATH"] = os.path.join(TOOLDIR, "shim-bin") + ":" + env["PATH"]
    subprocess.run(["make", "-C", REPO, "lib"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([os.path.join(REPO, "scripts", "vortex_toolchain_macos.sh"), "up"], check=True, env=env)
    for n in sizes:
        b = tree(n)
        os.makedirs(os.path.join(b, ".tmp"), exist_ok=True)
        env["TMPDIR"] = os.path.join(b, ".tmp")
        log = os.path.join(RAW, "build_sva%d.log" % n)
        for lib in ("librtlsim.so", "libvortex-rtlsim.so"):   # the .sv file is not a make dependency
            if os.path.exists(os.path.join(b, "sw", "runtime", lib)):
                os.remove(os.path.join(b, "sw", "runtime", lib))
        t0 = time.time()
        with open(log, "w") as f:
            subprocess.run(["../../configure", "--xlen=32", "--tooldir=" + TOOLDIR], cwd=b, env=env, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
            r = subprocess.run(["make", "-C", os.path.join(b, "tests", "regression", "sgemm"), "runtime-rtlsim",
                                "CONFIGS=" + CFG, "UMA_VERIFY=" + REPO, "UMA_PROBE_WORDS=4096",
                                "RTL_PRE_SRCS=" + os.path.join(RAW, "uma_sva_%d.sv" % n)],
                               env=env, stdout=f, stderr=subprocess.STDOUT)
        print("build: sva%d %s in %ds (%s)" % (n, "ok" if r.returncode == 0 else "FAILED", time.time() - t0, log))
        if r.returncode:
            return n
    return 0


def probe():
    """Find the rules Verilator cannot resolve: build the largest set, read the
    errors, drop those rules, repeat. Then every arm uses the same rules."""
    for _ in range(200):
        gen()
        n = sizes()[-1]
        rules_all = load()
        if not build([n]):
            return
        pick = [int(x) for x in open(os.path.join(RAW, "rules_%d.idx" % n)).read().split()]
        text = open(os.path.join(RAW, "build_sva%d.log" % n), errors="replace").read()
        src = open(os.path.join(RAW, "uma_sva_%d.sv" % n)).read().split("\n")
        first = src.index("// rules") + 2          # 1-based line of the first assertion, two lines per rule
        bad = set()
        for l in re.findall(r"%%Error[^\n]*uma_sva_%d\.sv:(\d+):" % n, text):
            if int(l) >= first:
                bad.add(pick[(int(l) - first) // 2])
            else:                                  # a flat copy: every rule that names the signal
                sig = re.search(r"= (.*);", src[int(l) - 1]).group(1)
                bad |= {i for i in pick if sig in (rules_all[i][3][0], rules_all[i][4][0])}
        if not bad:
            sys.exit("probe: the build failed for another reason, see the log")
        with open(os.path.join(RAW, "skip.txt"), "a") as f:
            f.write("".join("%d\n" % i for i in sorted(bad)))
        print("probe: dropped %d rules Verilator cannot resolve" % len(bad), flush=True)
    sys.exit("probe: did not converge")


def sim(runtime, binary, arg, env_extra, log):
    if not os.path.exists(os.path.join(runtime, "sw", "runtime", "librtlsim.so")):
        sys.exit("no simulator in %s (run the build step)" % runtime)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UMA_")}
    env.update({"DYLD_LIBRARY_PATH": os.path.join(runtime, "sw", "runtime"), "VORTEX_DRIVER": "rtlsim"})
    env.update(env_extra)
    cmd = ["./" + binary] + ([arg] if arg else [])
    t0 = time.perf_counter()
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=os.path.join(HOOK, "tests", "regression", binary), env=env, stdout=f,
                       stderr=subprocess.STDOUT, timeout=3600)
    wall = time.perf_counter() - t0
    return wall, open(log, errors="replace").read()


def arm_env(arm, n):
    if arm == "off":
        return HOOK, {"UMA_MODE": "off"}
    if arm == "sva":
        return tree(n), {"UMA_MODE": "off"}
    return HOOK, {"UMA_MODE": arm, "UMA_RULE_FILE": os.path.join(RAW, "rules_%d.txt" % n)}


def own_rules(n):
    """The rule file for the SVA model's own captured row: the same n rules,
    placed by signal name in that model's probe layout. Returns the file and
    the positions (in the n rules) that could be placed."""
    members = {}
    path = os.path.join(tree(n), "sw", "runtime", "librtlsim.so.obj_dir", "uma_probes.members.csv")
    for r in csv.DictReader(open(path)):
        members[r["signal"]] = (int(r["pos"]), int(r["bits"]))
    rules = load()
    pick = [int(x) for x in open(os.path.join(RAW, "rules_%d.idx" % n)).read().split()]
    rows = list(csv.DictReader(open(RULES_CSV)))
    code = {"RESPONSE": 0, "STABLE": 1, "NEVER": 2}

    def place(inst, leaf):
        name, b = re.fullmatch(r"(.*)\[(\d+)\]", leaf).groups()
        m = members.get("rtlsim_shim__DOT__vortex__DOT__" + inst.replace(".", "__DOT__") + "__DOT__" + name)
        if not m or int(b) >= m[1]:
            return None
        pos = m[0] + int(b)
        return pos // 32, 1 << (pos % 32)

    out, kept = [], []
    for k, i in enumerate(pick):
        r = rows[i]
        a, b = place(r["instance"], r["a"]), place(r["instance"], r["b"])
        if a and b:
            out.append("%d %d %d %d %d %d\n" % (code[r["kind"]], rules[i][2], a[0], a[1], b[0], b[1]))
            kept.append(k)
    f = os.path.join(RAW, "own_rules_%d.txt" % n)
    open(f, "w").write("".join(out))
    return f, kept


def check():
    """Do the compiled assertions and the GPU flag the same rules? Both run in
    one process on the SVA model, so they see the same simulation: the hook is
    compiled into that model too, and the rules are placed in its own row."""
    os.makedirs(os.path.join(RAW, "check"), exist_ok=True)
    rows = []
    for prog, arg in (("sgemm", "-n64"), ("conv3", None), ("bfs", None)):
        for n in sizes():
            rule_file, kept = own_rules(n)
            out = os.path.join(RAW, "check", "%s_%d" % (prog, n))
            if os.path.exists(out + ".failed.csv"):
                os.remove(out + ".failed.csv")
            _, text = sim(tree(n), prog, arg, {"UMA_MODE": "gpu", "UMA_RULE_FILE": rule_file, "UMA_OUT": out,
                                              "UMA_FAILED_OUT": out + ".failed.csv"}, out + ".log")
            gpu = set()
            if os.path.exists(out + ".failed.csv"):
                gpu = {kept[int(r["rule"])] for r in csv.DictReader(open(out + ".failed.csv"))}
            sva = {int(m) for m in re.findall(r"^UMA_SVA_FAIL (\d+)", text, re.M)} & set(kept)
            ok = "PASSED" in text and re.search(r"^UMA_RULECHECK: rules=%d " % len(kept), text, re.M)
            rows.append([prog, n, len(kept), len(gpu), len(sva), len(gpu & sva), len(gpu - sva), len(sva - gpu), int(bool(ok))])
            print("check: %-6s %6d rules, %6d in the row  gpu %5d  sva %5d  both %5d  gpu only %d  sva only %d  %s" % (
                prog, n, len(kept), len(gpu), len(sva), len(gpu & sva), len(gpu - sva), len(sva - gpu),
                "" if ok else "RUN FAILED"), flush=True)
    with open(os.path.join(REPO, "results", "exp7_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "rules", "rules_in_row", "failed_gpu", "failed_sva", "failed_both", "gpu_only", "sva_only",
                    "run_ok"])
        w.writerows(rows)


def run():
    os.makedirs(os.path.join(RAW, "runs"), exist_ok=True)
    arms = [("off", 0)] + [(a, n) for n in sizes() for a in ("gpu", "cpu", "sva")]
    rng = random.Random(SEED)
    path = os.path.join(REPO, "results", "exp7_sva.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "slot", "arm", "rules", "wall_ms", "cycles", "passed", "load_1min"])
        for a, n in arms:   # one unrecorded warm-up per arm
            rt, env = arm_env(a, n)
            sim(rt, "sgemm", "-n64", env, os.path.join(RAW, "runs", "warm_%s%d.log" % (a, n)))
        for b in range(1, BLOCKS + 1):
            seq = arms[:]
            rng.shuffle(seq)
            for s, (a, n) in enumerate(seq):
                subprocess.run(["sync"])
                time.sleep(COOLDOWN)
                subprocess.run(["sync"])
                load = os.getloadavg()[0]
                rt, env = arm_env(a, n)
                wall, text = sim(rt, "sgemm", "-n64", env, os.path.join(RAW, "runs", "b%d_%s%d.log" % (b, a, n)))
                m = re.search(r"^UMA: .*? cycles=(\d+)", text, re.M)
                passed = int("PASSED" in text and "UMA_SVA_FAIL" not in text)
                w.writerow([b, s, a, n, "%.1f" % (wall * 1000), m.group(1) if m else "", passed, "%.2f" % load])
                f.flush()
                print("run: block %d %-3s %6d  %.2f s  %s" % (b, a, n, wall, "ok" if passed else "FAILED"), flush=True)


def ratio_ci(pairs):
    """Geometric mean of paired ratios with a 95% t interval on the log scale."""
    logs = [math.log(x / y) for x, y in pairs]
    m = statistics.mean(logs)
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(len(logs), 2.0)
    h = t * statistics.stdev(logs) / math.sqrt(len(logs)) if len(logs) > 1 else 0.0
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def summarize():
    rows = list(csv.DictReader(open(os.path.join(REPO, "results", "exp7_sva.csv"))))
    bad = [r for r in rows if r["passed"] != "1"]
    wall = {(r["arm"], int(r["rules"]), int(r["block"])): float(r["wall_ms"]) for r in rows}
    cyc = next(int(r["cycles"]) for r in rows if r["cycles"])
    blocks = sorted({int(r["block"]) for r in rows})
    out = []
    off = statistics.median(wall[("off", 0, b)] for b in blocks)
    print("%d runs, %d not passed; %d cycles; no rules: %.0f ms, %.2f kHz" % (len(rows), len(bad), cyc, off, cyc / off))
    out.append(["off", 0, "%.0f" % off, "%.2f" % (cyc / off), "", "", "", "", "", ""])
    print("%7s  %-4s %9s %8s  %-26s %s" % ("rules", "arm", "median ms", "kHz", "vs no rules (95% CI)", "sva vs gpu (95% CI)"))
    for n in sorted({int(r["rules"]) for r in rows} - {0}):
        for a in ("gpu", "cpu", "sva"):
            med = statistics.median(wall[(a, n, b)] for b in blocks)
            r, lo, hi = ratio_ci([(wall[(a, n, b)], wall[("off", 0, b)]) for b in blocks])
            extra = ["", "", ""]
            if a == "sva":
                extra = ["%.3f" % v for v in ratio_ci([(wall[("sva", n, b)], wall[("gpu", n, b)]) for b in blocks])]
            out.append([a, n, "%.0f" % med, "%.2f" % (cyc / med), "%.3f" % r, "%.3f" % lo, "%.3f" % hi] + extra)
            print("%7d  %-4s %9.0f %8.2f  %+6.1f%% [%+.1f%%, %+.1f%%]   %s" % (
                n, a, med, cyc / med, (r - 1) * 100, (lo - 1) * 100, (hi - 1) * 100,
                "%.2fx [%.2f, %.2f]" % tuple(float(x) for x in extra) if a == "sva" else ""))
    with open(os.path.join(REPO, "results", "exp7_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rules", "median_wall_ms", "khz", "ratio_vs_no_rules", "ci_lo", "ci_hi",
                    "sva_vs_gpu", "sva_vs_gpu_lo", "sva_vs_gpu_hi"])
        w.writerows(out)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "gen":
        gen()
    elif step == "build":
        sys.exit(1 if build([int(x) for x in sys.argv[2:]] or sizes()) else 0)
    elif step == "probe":
        probe()
    elif step == "check":
        check()
    elif step == "run":
        run()
    elif step == "summarize":
        summarize()
    else:
        sys.exit(__doc__)
