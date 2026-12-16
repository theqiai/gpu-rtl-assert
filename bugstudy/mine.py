#!/usr/bin/env python3
"""Candidate rules, and one pass of a test suite with all of them on the GPU.
  mine.py candidates <ref build> <test dir> <pass list> <out.npz>   toggles, traces and candidates from the reference build
  (evaluate() is used by study.py)
A rule is stored by signal names, so it can be moved to a build whose row layout differs."""
import bisect, collections, concurrent.futures as cf, csv, os, random, subprocess, sys, tempfile, time
import numpy as np
SEED, PARTNERS, DELAYS, MIN_EVENTS, MAX_EVENTS, SOURCES, JOBS = 20261216, 4, (0, 1, 2), 20, 400, 2, int(os.environ.get("JOBS", 8))
RESPONSE, STABLE, NEVER, ONEHOT, ONEHOT0, EQUAL, COPY = range(7)
KIND = ["RESPONSE", "STABLE", "NEVER", "ONEHOT", "ONEHOT0", "EQUAL", "COPY"]

def signals(build):
    return [(int(r["pos"]), int(r["bits"]), r["signal"]) for r in csv.DictReader(open(build + "/signals.csv"))]
def words(build):
    for l in open(build + "/rows.h"):
        if l.startswith("#define ROW_WORDS"): return int(l.split()[2])

def run(build, elf, env, args=()):
    e = {**os.environ, **env}; r = subprocess.run([build + "/sim", elf, *args], env=e, capture_output=True, text=True, errors="replace", cwd=tempfile.gettempdir())
    l = [x for x in r.stdout.splitlines() if x.startswith("result")]; g = [x for x in r.stdout.splitlines() if x.startswith("rules,")]
    if not l or (g and not g[0].endswith("gpu_error,0")): raise SystemExit(f"run failed: {build} {elf} {r.stdout} {r.stderr[-300:]}")
    return l[0].split(",")[1], int(l[0].split(",")[3]), r.stderr

def pack(rules, sig):
    """rules: int array (n, 8): kind, window/delay, signal A, bit A, signal B, bit B, length, 0, with signal ids into `names`.
    sig: position of every signal id in this build (-1 if absent). Returns uma_rule_t records and the mask of usable rules."""
    k, w, a, ab, b, bb, ln = (rules[:, i].astype(np.int64) for i in range(7)); pa = sig[a]; pb = np.where(b >= 0, sig[b], 0)
    ok = (pa >= 0) & (pb >= 0); A, B = pa + ab, pb + bb; two = k <= NEVER; out = np.zeros((len(rules), 10), np.uint32); out[:, 0] = k
    z = lambda x, c: np.where(c, x, 0)
    out[:, 1] = z(A // 32, two); out[:, 2] = z(1 << (A % 32), two); out[:, 3] = z(B // 32, two); out[:, 4] = z(1 << (B % 32), two); out[:, 5] = z(w, two)
    out[:, 6] = z(A, ~two); out[:, 7] = z(ln, ~two); out[:, 8] = z(B, ~two); out[:, 9] = z(w, ~two); return out, ok

def evaluate(build, recs, elfs, tmp, keep=None):
    """Run every ELF with the rules; yields (name, result, cycles, hits, first) in order."""
    rf = f"{tmp}/rules.bin"; recs.tofile(rf); n = len(recs)
    def one(t):
        f = f"{tmp}/{os.path.basename(t)}.first"; res, cyc, _ = run(build, t, {"RULES": rf, "FIRST": f, "SNAPS": "1024", "MAX": "400000"})
        v = np.fromfile(f, np.uint32); os.remove(f); return os.path.basename(t)[:-4], res, cyc, v[:n], v[n:]
    with cf.ThreadPoolExecutor(JOBS) as ex:
        for i in range(0, len(elfs), 4 * JOBS): yield from ex.map(one, elfs[i:i + 4 * JOBS])

def propose(segs, sg, live):
    """COPY / EQUAL slices and one-hot signals over traced rows (each segment a list of big integers)."""
    T = [(p, b, i) for i, (p, b, _) in enumerate(sg) if b <= 4096]; T.sort(); starts = [t[0] for t in T]
    loc = lambda b: (lambda k: (T[k][2], b - T[k][0]))(bisect.bisect_right(starts, b) - 1)
    S = [dict() for _ in DELAYS]; cnt = collections.Counter(); done = 0
    for rows in segs:
        for g in range(2, len(rows)):
            cur = rows[g]; d = (cur ^ rows[g - 1]) & live & ~done
            while d:
                l = d & -d; d ^= l; b = l.bit_length() - 1; cnt[b] += 1; alive = False
                for k, dl in enumerate(DELAYS):
                    s = (live ^ l) if cnt[b] == 1 else S[k].get(b, 0)
                    if s: s &= rows[g - dl] if cur & l else ~rows[g - dl]; S[k][b] = s; alive |= s != 0
                if not alive or cnt[b] >= MAX_EVENTS: done |= l
    groups = collections.defaultdict(list)
    for k, dl in enumerate(DELAYS):
        for b, s in S[k].items():
            if not s or cnt[b] < MIN_EVENTS or bin(s).count("1") > 64: continue
            mb, ob = loc(b)
            while s: l = s & -s; s ^= l; ma, oa = loc(l.bit_length() - 1); groups[(mb, ma, dl, oa - ob)].append(ob)
    cov, out = collections.Counter(), []
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        mb, ma, dl, delta = key; offs = sorted(o for o in groups[key] if cov[(mb, o)] < SOURCES); runs = []
        for o in offs:
            if runs and o == runs[-1][1] + 1: runs[-1][1] = o
            else: runs.append([o, o])
        for lo, hi in runs:
            for o in range(lo, hi + 1): cov[(mb, o)] += 1
            for kd in (COPY, EQUAL): out.append((kd, dl, mb, lo, ma, lo + delta, hi - lo + 1, 0))
    return out

def candidates(build, tdir, plist, outf):
    sg, W = signals(build), words(build); names = [l.strip() for l in open(plist)]; elfs = [f"{tdir}/{n}.elf" for n in names]
    tmp = tempfile.mkdtemp(); np.zeros((1, 10), np.uint32).tofile(tmp + "/none.bin"); r0 = np.array([[NEVER, 0, 1, 0, 1, 1, 0, 0, 0, 0]], np.uint32); r0.tofile(tmp + "/none.bin")
    tog = np.zeros(32 * W, np.uint64)
    def t1(t):
        f = f"{tmp}/{os.path.basename(t)}.tog"; run(build, t, {"RULES": tmp + "/none.bin", "TOG": f, "SNAPS": "1024"}); v = np.fromfile(f, np.uint32); os.remove(f); return v
    with cf.ThreadPoolExecutor(JOBS) as ex:
        for v in ex.map(t1, elfs): tog += v
    live = [i for p, b, n in sg for i in range(p, p + b) if tog[i]]
    rng = random.Random(SEED); inst = collections.defaultdict(list)
    for s, (p, b, n) in enumerate(sg):
        for x in range(b):
            if tog[p + x]: inst[n.rpartition("__DOT__")[0]].append((s, x))
    R, seen = [], set()
    for path in sorted(inst):
        idx = inst[path]
        if len(idx) < 2: continue
        for a in range(len(idx)):
            for b in rng.sample(range(len(idx)), min(PARTNERS + 1, len(idx))):
                if a == b: continue
                A, B = idx[a], idx[b]; lo, hi = min(A, B), max(A, B)
                if (lo, hi) not in seen: seen.add((lo, hi)); R.append((NEVER, 1, *lo, *hi, 0, 0))
                R += [(RESPONSE, 1, *A, *B, 0, 0), (RESPONSE, 4, *A, *B, 0, 0), (STABLE, 1, *A, *B, 0, 0)]
    for s, (p, b, n) in enumerate(sg):
        if 2 <= b <= 64 and sum(tog[p:p + b] > 0) >= 2: R += [(ONEHOT, 0, s, 0, -1, 0, b, 0), (ONEHOT0, 0, s, 0, -1, 0, b, 0)]
    n2 = len(R); print(f"{len(sg)} signals, {sum(b for _, b, _ in sg)} bits, {len(live)} toggle; {n2} two-bit and one-hot candidates", flush=True)
    pick = random.Random(SEED + 1).sample(elfs, 24); segs = []
    for t in pick:
        f = tmp + "/rows.bin"; run(build, t, {"ROWS": f, "MAX": "1500"}); d = open(f, "rb").read(); z = 4 * W
        segs.append([int.from_bytes(d[i * z:(i + 1) * z], "little") for i in range(250, len(d) // z)])
    mask = 0; bm = np.zeros(32 * W, np.uint8); bm[live] = 1; mask = int.from_bytes(np.packbits(bm, bitorder="little").tobytes(), "little")
    t0 = time.time(); R += propose(segs, sg, mask); print(f"{len(R) - n2} copy/equal candidates from {sum(map(len, segs))} traced cycles ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(outf, rules=np.array(R, np.int32), names=np.array([n for _, _, n in sg]), bits=np.array([b for _, b, _ in sg]))
if __name__ == "__main__" and sys.argv[1] == "candidates": candidates(*sys.argv[2:6])
