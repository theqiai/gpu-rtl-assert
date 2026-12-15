#!/usr/bin/env python3
"""
Multi-bit rule study, part 1 (README §9.5): mine field rules for Vortex.

The rules of scripts/exp4_mine.py relate two single bits of the 1..8-bit
signals, and a data payload was not even in the captured row. This study runs
on a simulator whose row also holds the wide pipeline registers and all socket
state (scripts/exp4_build.sh with TREE_TAG=wide UMA_PROBE_WIDE=1), and mines
the multi-bit shapes of the GPU rule kernel:

  COPY      a slice of a register changes only to the value another slice held
            `delay` cycles earlier (0, 1 or 2): data moving down a pipeline
  EQUAL     the two slices are equal in every cycle (a COPY that never lags)
  ONEHOT    exactly one bit of a signal is set in every cycle
  ONEHOT0   at most one bit of a signal is set in every cycle

A slice of up to 32 bits is compared exactly; a longer one by the XOR of its
32-bit pieces (a 32-column parity checksum of the payload).

  trace       One fault-free run writes the rows of one instance of each
              replicated block (socket 0 of cluster 0, cluster 0 outside its
              sockets, the top level) for TRACE_CYCLES cycles.
  propose     Offline, on that trace. For every bit b that toggles, the set of
              bits a with b(g) == a(g - delay) at every cycle b changed is
              narrowed one change at a time; what is left after MIN_EVENTS
              changes is a source of b. Sources are merged into slices
              (consecutive bits of one signal copied from consecutive bits of
              another), at most SOURCES per bit. Signals of 2..64 bits that
              were one-hot throughout are proposed as ONEHOT / ONEHOT0.
  candidates  Every proposal is repeated for the other instances of its block
              by substituting the cluster and socket index in the names.
  mine        The GPU checks every candidate on the mining programs. Kept: no
              failure, and exercised (COPY: the slice changed MIN_HITS times;
              ONEHOT: two of its bits toggled) in each program.
  validate    Survivors that fail on the validation programs are dropped. An
              EQUAL that survives replaces its COPY.
  heldout     The rule set is run on programs used in neither step; failures
              are reported and marked, not removed.

Programs and thresholds are those of exp4_mine.py, so the two rule sets were
mined from the same evidence. Standard library only.
Usage: scripts/exp6_mine.py [trace|propose|candidates|mine|validate|heldout|all]
"""

import bisect
import collections
import concurrent.futures
import csv
import os
import random
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VORTEX_HOME = os.environ.get("VORTEX_HOME", os.path.join(os.path.dirname(REPO), "vortex"))
BUILD = os.path.join(VORTEX_HOME, "build-uma", "S3_16core_L2_L3.wide.uma")
OBJ = os.path.join(BUILD, "sw", "runtime", "librtlsim.so.obj_dir")
RAW = os.path.join(REPO, "results", "raw", "exp6")
SEED = 20261215
SNAPS = "512"            # rows per chunk: the row is 15 times wider than in exp4
BATCH = 32768
MIN_HITS = 50
MIN_EVENTS = 20          # changes of a bit a proposed source has to explain
MAX_EVENTS = 400         # changes examined per bit
DELAYS = (0, 1, 2)
SOURCES = 2
MAX_FIELD = 4096
MAX_CYCLES = 1000000
TRACE_CYCLES = (4000, 24000)
JOBS = 4

MINE = [("sgemm_n64", "sgemm", "-n64"), ("sort_n2", "sort", "-n2")]
VALIDATE = [("vecadd_n32768", "vecadd", "-n32768"), ("sgemv", "sgemv", None)]
HELDOUT = [("sgemm_n96", "sgemm", "-n96"), ("sort_n3", "sort", "-n3"), ("conv3", "conv3", None),
           ("relu_n32768", "relu", "-n32768"), ("diverge", "diverge", None), ("bfs", "bfs", None),
           ("stencil3d", "stencil3d", None)]
KINDS = {"ONEHOT": 3, "ONEHOT0": 4, "EQUAL": 5, "COPY": 6}
CLUSTER0 = "g_clusters__BRA__0__KET__"
SOCKET0 = "g_sockets__BRA__0__KET__"
CLUSTER = re.compile(r"g_clusters__BRA__(\d+)__KET__")
SOCKET = re.compile(r"g_sockets__BRA__(\d+)__KET__")


def members():
    """Captured members: [(pos, bits, heat unit, name)], and name -> index."""
    M = [(int(r["pos"]), int(r["bits"]), r["heat_unit"], r["signal"])
         for r in csv.DictReader(open(os.path.join(OBJ, "uma_probes.members.csv")))]
    return M, {m[3]: i for i, m in enumerate(M)}


def run(tag, binary, arg, env_extra):
    out = os.path.join(RAW, "runs", tag)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UMA_")}
    env.update({"DYLD_LIBRARY_PATH": os.path.join(BUILD, "sw", "runtime"), "VORTEX_DRIVER": "rtlsim",
                "UMA_MODE": "gpu", "UMA_SNAPS": SNAPS, "UMA_MAX_CYCLES": str(MAX_CYCLES)})
    env.update(env_extra)
    with open(out + ".log", "w") as log:
        subprocess.run(["./" + binary] + ([arg] if arg else []), cwd=os.path.join(BUILD, "tests", "regression", binary),
                       env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
    return open(out + ".log", errors="replace").read(), out


def status(text):
    m = re.search(r"^UMA: .*? cycles=(\d+) .*gpu_error=(\d+)", text, re.M)
    if not m or m.group(2) != "0":
        return "FAILED", 0
    if re.search(r"^PASSED!", text, re.M):
        return "PASSED", int(m.group(1))
    return ("STOPPED" if int(m.group(1)) >= MAX_CYCLES else "FAILED"), int(m.group(1))


# ---- trace ---------------------------------------------------------------------

def traced(name):
    c, s = CLUSTER.search(name), SOCKET.search(name)
    return (c is None or c.group(1) == "0") and (s is None or s.group(1) == "0")


def trace_layout(M):
    """Words written to the trace, and for each traced member its bit position there."""
    words = set()
    for pos, bits, _u, name in M:
        if traced(name):
            words.update(range(pos // 32, (pos + bits - 1) // 32 + 1))
    cols = sorted(words)
    at = {w: i for i, w in enumerate(cols)}
    T = [(32 * at[pos // 32] + pos % 32, bits, i) for i, (pos, bits, _u, name) in enumerate(M) if traced(name)]
    T.sort()
    return cols, T


def trace(M, _index):
    cols, T = trace_layout(M)
    os.makedirs(RAW, exist_ok=True)
    colfile = os.path.join(RAW, "trace.cols.txt")
    with open(colfile, "w") as f:
        f.write("".join("%d\n" % w for w in cols))
    tag, binary, arg = MINE[0]
    text, _ = run("trace", binary, arg, {"UMA_TRACE_OUT": os.path.join(RAW, "trace.bin"), "UMA_TRACE_COLS": colfile,
                                         "UMA_TRACE_CYCLES": "%d:%d" % TRACE_CYCLES})
    st, cycles = status(text)
    size = os.path.getsize(os.path.join(RAW, "trace.bin"))
    if st != "PASSED" or size != 4 * len(cols) * TRACE_CYCLES[1]:
        sys.exit("trace: run %s, %d bytes" % (st, size))
    print("trace: %s, %d cycles from cycle %d, %d members, %d words per row, %.0f MB" % (
        tag, TRACE_CYCLES[1], TRACE_CYCLES[0], len(T), len(cols), size / 1e6), flush=True)


# ---- propose -------------------------------------------------------------------

def propose(M, _index):
    cols, T = trace_layout(M)
    C = len(cols)
    data = open(os.path.join(RAW, "trace.bin"), "rb").read()
    n = len(data) // (4 * C)
    rows = [int.from_bytes(data[g * 4 * C:(g + 1) * 4 * C], "little") for g in range(n)]
    starts = [t[0] for t in T]
    valid = 0
    for tpos, bits, _i in T:
        valid |= ((1 << bits) - 1) << tpos

    def locate(b):
        k = bisect.bisect_right(starts, b) - 1
        return k, b - T[k][0]

    # Sources of every toggling bit. S[d][b]: bits a with b(g) == a(g - d) at every change of b so far.
    S = [dict() for _ in DELAYS]
    count = collections.Counter()
    done = ever = 0
    for g in range(max(max(DELAYS), 1), n):
        cur = rows[g]
        diff = (cur ^ rows[g - 1]) & valid
        ever |= diff
        diff &= ~done
        while diff:
            lsb = diff & -diff
            diff ^= lsb
            b = lsb.bit_length() - 1
            count[b] += 1
            first = count[b] == 1
            alive = False
            for k, d in enumerate(DELAYS):
                s = (valid ^ lsb) if first else S[k].get(b, 0)
                if s:
                    src = rows[g - d]
                    s &= src if cur & lsb else ~src
                    S[k][b] = s
                    alive = alive or s != 0
            if not alive or count[b] >= MAX_EVENTS:
                done |= lsb
        if g % 4000 == 0:
            print("  propose: cycle %d of %d, %d bits toggled so far" % (g, n, len(count)), flush=True)

    # Group (bit, source bit, delay) into (signal, source signal, delay, offset difference).
    groups = collections.defaultdict(list)
    explained = set()
    for k, d in enumerate(DELAYS):
        for b, s in S[k].items():
            if not s or count[b] < MIN_EVENTS or bin(s).count("1") > 64:
                continue
            explained.add(b)
            mb, ob = locate(b)
            while s:
                lsb = s & -s
                s ^= lsb
                ma, oa = locate(lsb.bit_length() - 1)
                groups[(mb, ma, d, oa - ob)].append(ob)
    static = valid & ~ever
    covered = collections.Counter()
    slices = []
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        mb, ma, d, delta = key
        tb, wb, _ = T[mb]
        ta, wa, _ = T[ma]
        offs = sorted(o for o in groups[key] if covered[(mb, o)] < SOURCES)
        runs = []
        for o in offs:
            if runs and o - runs[-1][1] <= 64 and all(
                    (static >> (tb + x)) & 1 and (static >> (ta + x + delta)) & 1 and
                    ((rows[0] >> (tb + x)) ^ (rows[0] >> (ta + x + delta))) & 1 == 0
                    for x in range(runs[-1][1] + 1, o)):
                runs[-1][1] = o     # the bits in between never moved and agree: same field
            else:
                runs.append([o, o])
        for lo, hi in runs:
            for o in range(lo, hi + 1):
                covered[(mb, o)] += 1
            for x in range(lo, hi + 1, MAX_FIELD):
                slices.append((mb, x, min(hi + 1 - x, MAX_FIELD), ma, x + delta, d))

    # Column view: lane[c] has bit 32*t + i = bit i of column c at trace row t.
    mv = memoryview(data).cast("I")
    lanes = {}
    one = int.from_bytes(b"\x01\x00\x00\x00" * n, "little")

    def series(b):
        c = b // 32
        if c not in lanes:
            lanes[c] = int.from_bytes(mv[c::C].tobytes(), "little")
        return (lanes[c] >> (b % 32)) & one

    out = []
    equal = 0
    for mb, ob, length, ma, oa, d in slices:
        tb, ta = T[mb][0] + ob, T[ma][0] + oa
        low = (1 << (32 * (n - d))) - 1
        always = all(((series(tb + x) >> (32 * d)) ^ series(ta + x)) & low == 0 for x in range(length))
        equal += always
        out.append(("COPY", M[T[mb][2]][3], ob, length, M[T[ma][2]][3], oa, d))
        if always:
            out.append(("EQUAL", M[T[mb][2]][3], ob, length, M[T[ma][2]][3], oa, d))
    hot = collections.Counter()
    for tpos, bits, i in T:
        if not 2 <= bits <= 64:
            continue
        acc, used, ok = 0, 0, True
        for x in range(bits):
            s = series(tpos + x)
            if acc & s:
                ok = False
                break
            acc |= s
            used += s != 0
        if ok and used >= 2:
            kind = "ONEHOT" if acc == one else "ONEHOT0"
            hot[kind] += 1
            out.append((kind, M[i][3], 0, bits, "", 0, 0))
    with open(os.path.join(RAW, "proposed.csv"), "w", newline="") as f:
        csv.writer(f).writerows(out)
    lens = sorted(s[2] for s in slices)
    print("propose: %d of %d traced bits toggled, %d have a source; %d slices (%d bits, longest %d, %d over 32 bits), "
          "%d of them equal in every cycle; one-hot signals: %s" % (
              len(count), bin(valid).count("1"), len(explained), len(slices), sum(lens), lens[-1] if lens else 0,
              sum(1 for x in lens if x > 32), equal, dict(hot)), flush=True)


# ---- candidates ----------------------------------------------------------------

def candidates(M, index):
    rows = list(csv.reader(open(os.path.join(RAW, "proposed.csv"))))
    clusters = sorted(set(int(m.group(1)) for m in (CLUSTER.search(x[3]) for x in M) if m))
    sockets = sorted(set(int(m.group(1)) for m in (SOCKET.search(x[3]) for x in M) if m))
    out, seen = [], set()
    for kind, f, fo, length, s, so, d in rows:
        both = f + " " + s
        variants = [(c, k) for c in (clusters if CLUSTER0 in both else [0]) for k in (sockets if SOCKET0 in both else [0])]
        for c, k in variants:
            sub = lambda x: x.replace(CLUSTER0, "g_clusters__BRA__%d__KET__" % c).replace(SOCKET0, "g_sockets__BRA__%d__KET__" % k)
            fi, si = index.get(sub(f)), index.get(sub(s)) if s else -1
            if fi is None or si is None:
                continue
            fpos = M[fi][0] + int(fo)
            spos = M[si][0] + int(so) if s else 0
            key = (kind, fpos, int(length), spos, int(d))
            if key not in seen:
                seen.add(key)
                out.append(key + (fi, int(fo), si, int(so), int((c, k) == (0, 0))))
    with open(os.path.join(RAW, "candidates.csv"), "w", newline="") as f:
        csv.writer(f).writerows(out)
    print("candidates: %d proposals -> %d candidate rules (%s)" % (
        len(rows), len(out), ", ".join("%s %d" % kv for kv in sorted(collections.Counter(r[0] for r in out).items()))))


def load(name):
    return [(r[0],) + tuple(int(x) for x in r[1:]) for r in csv.reader(open(os.path.join(RAW, name + ".csv")))]


def rule_line(r):
    return "%d 0 0 0 0 0 %d %d %d %d\n" % (KINDS[r[0]], r[1], r[2], r[3], r[4])


def evaluate(stage, rules, programs):
    """Runs `rules` in batches on every program: per-rule (hits, fails) per
    program, the row bits that toggled per program (as one integer), statuses."""
    jobs = [(p, k) for p in range(len(programs)) for k in range(0, len(rules), BATCH)]
    res = [[None] * len(rules) for _ in programs]
    toggled = [0] * len(programs)
    stat = {}

    def one(job):
        p, k = job
        tag, binary, arg = programs[p]
        name = "%s_%s_%04d" % (stage, tag, k // BATCH)
        rf = os.path.join(RAW, "runs", name + ".rules.txt")
        os.makedirs(os.path.dirname(rf), exist_ok=True)
        with open(rf, "w") as f:
            f.write("".join(rule_line(r) for r in rules[k:k + BATCH]))
        text, out = run(name, binary, arg, {"UMA_RULE_FILE": rf, "UMA_OUT": out_prefix(name)})
        st, cycles = status(text)
        rows = [(int(r["hits"]), int(r["fails"])) for r in csv.DictReader(open(out + ".rules.csv"))]
        tog = 0
        if k == 0:
            with open(out + ".toggles.csv") as f:
                next(f)
                for line in f:
                    w, b, t = line.split(",")
                    if t != "0\n":
                        tog |= 1 << (32 * int(w) + int(b))
        for ext in (".rules.csv", ".toggles.csv", ".rules.txt"):
            os.remove(out + ext)
        return p, k, st, cycles, rows, tog

    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        for p, k, st, cycles, rows, tog in pool.map(one, jobs):
            tag = programs[p][0]
            if st == "FAILED" or len(rows) != len(rules[k:k + BATCH]):
                sys.exit("%s: run %s batch %d %s" % (stage, tag, k // BATCH, st))
            res[p][k:k + len(rows)] = rows
            if k == 0:
                toggled[p] = tog
                stat[tag] = (st, cycles)
    for tag, (st, cycles) in stat.items():
        print("  %-9s %-18s %-7s %d cycles" % (stage, tag, st, cycles), flush=True)
    return res, toggled, stat


def out_prefix(name):
    return os.path.join(RAW, "runs", name)


def twin(r):
    return ("COPY",) + r[1:5]


def mine(_M, _index):
    rules = load("candidates")
    res, toggled, _ = evaluate("mine", rules, MINE)
    P = range(len(MINE))
    copy_hits = {r[:5]: min(res[p][i][0] for p in P) for i, r in enumerate(rules) if r[0] == "COPY"}
    kept, why = [], collections.Counter()
    for i, r in enumerate(rules):
        if any(res[p][i][1] for p in P):
            why[r[0] + " failed"] += 1
            continue
        if r[0] in ("COPY", "EQUAL"):
            hits = copy_hits.get(twin(r), 0)
        else:
            mask = ((1 << r[2]) - 1) << r[1]
            hits = MIN_HITS if all(bin(toggled[p] & mask).count("1") >= 2 for p in P) else 0
        if hits < MIN_HITS:
            why[r[0] + " not exercised"] += 1
        else:
            kept.append(r + (hits,))
    with open(os.path.join(RAW, "mined.csv"), "w", newline="") as f:
        csv.writer(f).writerows(kept)
    print("mine: %d candidates -> %d kept; dropped: %s" % (len(rules), len(kept), dict(sorted(why.items()))))


def validate(M, _index):
    mined = load("mined")
    res, _, _ = evaluate("validate", mined, VALIDATE)
    ok = [m for i, m in enumerate(mined) if not any(res[p][i][1] for p in range(len(VALIDATE)))]
    equal = set(twin(r) for r in ok if r[0] == "EQUAL")
    chosen = [r for r in ok if not (r[0] == "COPY" and r[:5] in equal)]
    chosen.sort(key=lambda r: (r[1], r[3], r[4], r[0]))
    with open(os.path.join(RAW, "selected.csv"), "w", newline="") as f:
        csv.writer(f).writerows(chosen)
    with open(os.path.join(RAW, "rules.txt"), "w") as f:
        f.write("".join(rule_line(r) for r in chosen))
    short = lambda n: n.split("__DOT__vortex__DOT__")[-1].replace("__DOT__", ".").replace("__BRA__", "[").replace("__KET__", "]")
    with open(os.path.join(REPO, "results", "exp6_rules.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "kind", "bits", "delay", "unit", "field", "field_lsb", "source", "source_lsb",
                    "from_traced_instance", "changes_in_mining"])
        for i, r in enumerate(chosen):
            w.writerow([i, r[0], r[2], r[4], M[r[5]][2], short(M[r[5]][3]), r[6], short(M[r[7]][3]) if r[7] >= 0 else "",
                        r[8] if r[7] >= 0 else "", r[9], r[10] if r[0] in ("COPY", "EQUAL") else ""])
    kinds = collections.Counter(r[0] for r in chosen)
    bits = collections.Counter()
    for r in chosen:
        bits[r[0]] += r[2]
    print("validate: %d mined -> %d passed %s -> %d rules after EQUAL replaces its COPY (%s; bits covered: %s) "
          "-> results/exp6_rules.csv" % (len(mined), len(ok), ", ".join(t for t, _, _ in VALIDATE), len(chosen),
                                         ", ".join("%s %d" % kv for kv in sorted(kinds.items())),
                                         ", ".join("%s %d" % kv for kv in sorted(bits.items()))))


def heldout(_M, _index):
    rules = load("selected")
    res, _, stat = evaluate("heldout", rules, HELDOUT)
    bad = set()
    with open(os.path.join(REPO, "results", "exp6_heldout.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "status", "cycles", "rules", "rules_failed", "failed_pct"] +
                   ["%s_failed" % k for k in sorted(KINDS)])
        for p, (tag, _, _) in enumerate(HELDOUT):
            failed = [i for i in range(len(rules)) if res[p][i][1]]
            bad.update(failed)
            by = collections.Counter(rules[i][0] for i in failed)
            w.writerow([tag, stat[tag][0], stat[tag][1], len(rules), len(failed), "%.3f" % (100.0 * len(failed) / len(rules))] +
                       [by[k] for k in sorted(KINDS)])
        by = collections.Counter(rules[i][0] for i in bad)
        w.writerow(["ANY", "", "", len(rules), len(bad), "%.3f" % (100.0 * len(bad) / len(rules))] + [by[k] for k in sorted(KINDS)])
    path = os.path.join(REPO, "results", "exp6_rules.csv")
    rows = list(csv.reader(open(path)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows[0][:11] + ["failed_heldout"])
        for r in rows[1:]:
            w.writerow(r[:11] + [int(int(r[0]) in bad)])
    print("heldout: %d of %d rules (%.2f%%) failed on at least one held-out program -> results/exp6_heldout.csv" % (
        len(bad), len(rules), 100.0 * len(bad) / len(rules)))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    M, index = members()
    steps = {"trace": trace, "propose": propose, "candidates": candidates, "mine": mine, "validate": validate,
             "heldout": heldout}
    for name in (steps if what == "all" else [what]):
        steps[name](M, index)


if __name__ == "__main__":
    main()
