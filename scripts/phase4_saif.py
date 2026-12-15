#!/usr/bin/env python3
"""
Phase 4: check the GPU's toggle counts against Verilator's SAIF output.

Inputs, per workload (from phase4_run.py heat and saif):
  results/raw/phase4/heat/<workload>.toggles.csv   per captured bit, from the Metal kernel
  results/raw/phase4/tmp/<workload>.saif           every net of the SAIF=1 model, same program
  <heat build>/uma_probes.units.csv                which signal and heat unit each captured bit is

Two questions:
  1. Per bit: is the kernel's count the SAIF toggle count (TC) of that net?
     SAIF samples twice per clock cycle and from time 0; the hook samples once
     per cycle, after the rising edge, from the first cycle it is called. A net
     that changes on both half-cycles, or during the first cycles, can
     therefore differ, so the script reports the distribution of differences
     and not only the exact matches. It then checks whether each bit's
     difference is the same in every workload: a difference that does not
     depend on the program is a fixed start-up offset, and the two counters
     then agree exactly on everything after it. Nets inside modules Vortex
     marks TRACING_OFF (most of hw/rtl/libs) are not in a SAIF file at all.
  2. Per unit: does activity over the captured bits rank the units the way
     activity over all of a unit's nets in the SAIF file does?

Writes results/exp3_saif_validation.csv (one row per workload and unit, plus
ALL) and, with --delete, removes the SAIF files afterwards.
Standard library only.
"""

import argparse
import csv
import os
import re
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VORTEX_HOME = os.environ.get("VORTEX_HOME", os.path.join(os.path.dirname(REPO), "vortex"))
RAW = os.path.join(REPO, "results", "raw", "phase4")
UNITS_CSV = os.path.join(VORTEX_HOME, "build-uma", "S3_16core_L2_L3.heat.uma", "sw", "runtime",
                         "librtlsim.so.obj_dir", "uma_probes.units.csv")
WORKLOADS = ["W1_sgemm", "W2_sort"]

NET = re.compile(r"^\s*\((.+?) \(T0 \d+\) \(T1 \d+\) \(TZ \d+\) \(TX \d+\) \(TB \d+\) \(TC (\d+)\)\)\s*$")
INST = re.compile(r"^\s*\(INSTANCE (\S+)\s*$")
CORE = re.compile(r"^TOP/rtlsim_shim/vortex/g_clusters\[(\d+)\]/cluster/g_sockets\[(\d+)\]/socket(/|$)")
L2 = re.compile(r"^TOP/rtlsim_shim/vortex/g_clusters\[(\d+)\]/cluster/l2cache(/|$)")
L3 = re.compile(r"^TOP/rtlsim_shim/vortex/l3cache(/|$)")


def saif_path(member):
    """Verilator root member name -> SAIF instance path and net name."""
    parts = member.split("__DOT__")
    parts = [re.sub(r"__BRA__(\d+)__KET__", r"[\1]", p).replace("__05F", "_") for p in parts]
    return "TOP/" + "/".join(parts[:-1]), parts[-1]


def unit_of_instance(path, sockets_per_cluster):
    m = CORE.match(path)
    if m:
        return "core %d" % (int(m.group(1)) * sockets_per_cluster + int(m.group(2)))
    m = L2.match(path)
    if m:
        return "L2 %s" % m.group(1)
    if L3.match(path):
        return "L3"
    return None


def read_saif(path, sockets_per_cluster):
    """{instance path: {net name: TC}}, and total TC and net count per heat unit."""
    nets = defaultdict(dict)
    unit_tc, unit_nets = defaultdict(int), defaultdict(int)
    stack, cur, unit = [], "", None
    duration = None
    for line in open(path, errors="replace"):
        m = NET.match(line)
        if m:
            tc = int(m.group(2))
            nets[cur][m.group(1)] = tc
            if unit:
                unit_tc[unit] += tc
                unit_nets[unit] += 1
            continue
        m = INST.match(line)
        if m:
            stack.append(m.group(1))
            cur = "/".join(stack)
            unit = unit_of_instance(cur, sockets_per_cluster)
            continue
        s = line.strip()
        if s == ")" and stack:
            # Closes a NET list or an INSTANCE; a NET list is opened by "(NET".
            if closing_net[0]:
                closing_net[0] = False
            else:
                stack.pop()
                cur = "/".join(stack)
                unit = unit_of_instance(cur, sockets_per_cluster)
        elif s == "(NET":
            closing_net[0] = True
        elif s.startswith("(DURATION"):
            duration = int(s.split()[1].rstrip(")"))
    return nets, unit_tc, unit_nets, duration


closing_net = [False]


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true", help="remove the SAIF files when done")
    args = ap.parse_args()

    fields = [r for r in csv.DictReader(open(UNITS_CSV)) if r["role"] == "field"]
    cores = sorted({r["heat_unit"] for r in fields if r["heat_unit"].startswith("core")}, key=lambda s: int(s.split()[1]))
    clusters = len({r["heat_unit"] for r in fields if r["heat_unit"].startswith("L2")}) or 1
    sockets_per_cluster = len(cores) // clusters
    by_word = defaultdict(list)
    for r in fields:
        by_word[int(r["word"])].append((int(r["shift"]), int(r["width"]), r["heat_unit"], r["signal"]))

    out_rows = []
    offsets = {}
    for w in WORKLOADS:
        closing_net[0] = False
        offsets[w] = {}
        saif = os.path.join(RAW, "tmp", w + ".saif")
        nets, unit_tc, unit_nets, duration = read_saif(saif, sockets_per_cluster)
        stat = defaultdict(lambda: defaultdict(int))
        diffs = defaultdict(int)
        worst = []
        for r in csv.DictReader(open(os.path.join(RAW, "heat", w + ".toggles.csv"))):
            word, bit, ours = int(r["word"]), int(r["bit"]), int(r["toggles"])
            for shift, width, unit, signal in by_word[word]:
                if shift <= bit < shift + width:
                    break
            else:
                continue
            inst, name = saif_path(signal)
            table = nets.get(inst, {})
            tc = table.get("%s\\[%d\\]" % (name, bit - shift))
            if tc is None and width == 1:
                tc = table.get(name)
            for scope in (unit, "ALL"):
                s = stat[scope]
                s["bits"] += 1
                if tc is None:
                    s["missing"] += 1
                    continue
                s["matched"] += 1
                s["ours"] += ours
                s["saif"] += tc
                s["exact"] += ours == tc
                s["within2"] += abs(ours - tc) <= 2
                s["saif_more"] += tc > ours + 2
                s["ours_more"] += ours > tc + 2
            if tc is not None:
                offsets[w][(word, bit)] = tc - ours
                diffs[tc - ours] += 1
                if abs(tc - ours) > 2:
                    worst.append((abs(tc - ours), tc, ours, signal, bit - shift))
        units = [u for u in stat if u != "ALL"]
        units.sort(key=lambda u: (0 if u.startswith("core") else 1 if u.startswith("L2") else 2, int(u.split()[1]) if " " in u else 0))
        rho = spearman([stat[u]["ours"] for u in units], [unit_tc[u] for u in units])
        for u in units + ["ALL"]:
            s = stat[u]
            out_rows.append({
                "workload": w, "unit": u, "captured_bits": s["bits"], "bits_found_in_saif": s["matched"],
                "bits_exact": s["exact"], "bits_within_2": s["within2"], "bits_saif_higher": s["saif_more"],
                "bits_gpu_higher": s["ours_more"], "gpu_toggles": s["ours"], "saif_tc_same_bits": s["saif"],
                "gpu_over_saif": "%.6f" % (s["ours"] / s["saif"]) if s["saif"] else "",
                "saif_nets_in_unit": unit_nets[u] if u != "ALL" else sum(unit_nets[x] for x in units),
                "saif_tc_whole_unit": unit_tc[u] if u != "ALL" else sum(unit_tc[x] for x in units),
                "spearman_units_captured_vs_whole": "%.3f" % rho if u == "ALL" else "",
            })
        a = stat["ALL"]
        print("%s: SAIF duration %s half-cycles; %d captured bits, %d found in SAIF (%d not); of those %d exact (%.2f%%), "
              "%d within 2 (%.2f%%), %d SAIF higher, %d GPU higher; toggles GPU %d vs SAIF %d (ratio %.6f); "
              "unit ranking captured-vs-whole Spearman %.3f" % (
                  w, duration, a["bits"], a["matched"], a["missing"], a["exact"], 100.0 * a["exact"] / a["matched"],
                  a["within2"], 100.0 * a["within2"] / a["matched"], a["saif_more"], a["ours_more"], a["ours"], a["saif"],
                  a["ours"] / a["saif"], rho))
        top = sorted(diffs.items(), key=lambda kv: -kv[1])[:6]
        print("  most common SAIF-minus-GPU differences: " + ", ".join("%+d: %d bits" % kv for kv in top))
        for d, tc, ours, signal, b in sorted(worst, reverse=True)[:5]:
            print("  largest: SAIF %d vs GPU %d  %s[%d]" % (tc, ours, signal.split("__DOT__vortex__DOT__")[-1][-110:], b))
        if args.delete:
            os.remove(saif)

    a, b = offsets[WORKLOADS[0]], offsets[WORKLOADS[-1]]
    moved = sum(1 for k in a if b.get(k) != a[k])
    print("SAIF-minus-GPU per bit: range %d..%d; %d of %d bits have a different value in %s than in %s" % (
        min(a.values()), max(a.values()), moved, len(a), WORKLOADS[-1], WORKLOADS[0]))
    for r in out_rows:
        r["bits_offset_differs_between_workloads"] = moved if r["unit"] == "ALL" else ""

    cols = list(out_rows[0].keys())
    dst = os.path.join(REPO, "results", "exp3_saif_validation.csv")
    with open(dst, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(out_rows)
    print("-> %s" % os.path.relpath(dst, REPO))


if __name__ == "__main__":
    sys.exit(main())
