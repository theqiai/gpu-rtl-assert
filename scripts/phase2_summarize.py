#!/usr/bin/env python3
"""
First-look summary of the Phase 2 runs (results/exp1_throughput.csv and
results/exp1b_sva_sweep.csv). Writes results/exp1_summary.csv and
results/exp1b_summary.csv and prints the same numbers as Markdown tables.

Every comparison is paired within a block: the ratio of two arms' wall times is
taken block by block, and the figure reported is the geometric mean of those
ratios with a t-based 95% confidence interval on the log scale. Pooling the
three workloads treats workload as a fixed factor: the pooled ratio is the mean
of the per-workload mean log ratios and its interval uses the within-workload
variance (12 degrees of freedom for 3 workloads x 5 blocks).

This is the descriptive pass. The blocked ANOVA / Friedman tests and the paper
figures are Phase 5.
"""

import csv
import math
import os
import statistics
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}

SCALES = ["S1_1core", "S2_4core_L2", "S3_16core_L2_L3"]
ARMS = ["C0_bare_verilator", "C0h_hook_off", "C1_cpu_saif_toggle", "C2_cpu_vcd_sva",
        "C3_gpu_explicit_copy_ablation", "T1_m4_uma_zerocopy"]
SHORT = {"C0_bare_verilator": "C0", "C0h_hook_off": "hook off", "C1_cpu_saif_toggle": "C1", "C2_cpu_vcd_sva": "C2",
         "C3_gpu_explicit_copy_ablation": "C3", "T1_m4_uma_zerocopy": "T1", "C2_cpu_sva_loop": "CPU loop"}


def load(path):
    rows = list(csv.DictReader(open(path)))
    bad = [r for r in rows if r["status"] != "PASSED"]
    for r in bad:
        print("excluded: run %s %s %s %s status=%s" % (r["run_id"], r["workload"], r["soc_scale"],
                                                        r["verification_arm"], r["status"]), file=sys.stderr)
    return [r for r in rows if r["status"] == "PASSED"], len(rows)


def ratio_ci(groups):
    """
    groups: list of lists of log ratios, one list per workload. Returns the
    geometric-mean ratio and its 95% interval, or None if there is nothing.
    """
    groups = [g for g in groups if g]
    n = sum(len(g) for g in groups)
    if n == 0:
        return None
    mean = sum(statistics.mean(g) for g in groups) / len(groups)
    df = n - len(groups)
    if df < 1:
        return (math.exp(mean), float("nan"), float("nan"), n)
    ss = sum(sum((x - statistics.mean(g)) ** 2 for x in g) for g in groups)
    # Standard error of an unweighted mean of group means.
    se = math.sqrt(ss / df * sum(1.0 / len(g) for g in groups)) / len(groups)
    half = T975[df] * se
    return (math.exp(mean), math.exp(mean - half), math.exp(mean + half), n)


def pct(r):
    return "%+.1f%%" % ((r - 1) * 100)


def fmt_ratio(ci, as_pct):
    if ci is None:
        return "n/a"
    f = pct if as_pct else (lambda r: "%.2fx" % r)
    return "%s [%s, %s]" % (f(ci[0]), f(ci[1]), f(ci[2]))


def exp1a():
    path = os.path.join(REPO, "results", "exp1_throughput.csv")
    if not os.path.exists(path):
        return
    rows, total = load(path)
    print("## Exp 1A: %d of %d runs passed\n" % (len(rows), total))
    if not rows:
        return
    wall = {}   # (workload, scale, arm, block) -> ms
    cell = defaultdict(list)
    for r in rows:
        wall[(r["workload"], r["soc_scale"], r["verification_arm"], r["block_id"])] = float(r["wall_time_ms"])
        cell[(r["workload"], r["soc_scale"], r["verification_arm"])].append(r)
    workloads = sorted({r["workload"] for r in rows})
    blocks = sorted({r["block_id"] for r in rows})

    def logratios(workload, scale, num, den):
        out = []
        for b in blocks:
            a, c = wall.get((workload, scale, num, b)), wall.get((workload, scale, den, b))
            if a and c:
                out.append(math.log(a / c))
        return out

    def med(rs, key):
        vals = [float(r[key]) for r in rs if r.get(key) not in ("", None)]
        return statistics.median(vals) if vals else float("nan")

    out_rows = []
    for scale in SCALES:
        for arm in ARMS:
            for workload in workloads + ["ALL"]:
                ws = workloads if workload == "ALL" else [workload]
                rs = [r for w in ws for r in cell[(w, scale, arm)]]
                if not rs:
                    continue
                nan3 = (float("nan"),) * 3
                vs_c0 = ratio_ci([logratios(w, scale, arm, "C0_bare_verilator") for w in ws]) or nan3
                vs_t1 = ratio_ci([logratios(w, scale, arm, "T1_m4_uma_zerocopy") for w in ws]) or nan3
                vs_off = ratio_ci([logratios(w, scale, arm, "C0h_hook_off") for w in ws]) or nan3
                out_rows.append({
                    "soc_scale": scale, "verification_arm": arm, "workload": workload, "runs": len(rs),
                    "total_cycles": rs[0]["total_cycles"] if workload != "ALL" else "",
                    "median_wall_ms": "%.1f" % med(rs, "wall_time_ms"),
                    "median_khz": "%.2f" % med(rs, "effective_khz"),
                    "min_wall_ms": "%.1f" % min(float(r["wall_time_ms"]) for r in rs),
                    "max_wall_ms": "%.1f" % max(float(r["wall_time_ms"]) for r in rs),
                    "ratio_vs_C0": "%.4f" % vs_c0[0], "ratio_vs_C0_lo": "%.4f" % vs_c0[1], "ratio_vs_C0_hi": "%.4f" % vs_c0[2],
                    "ratio_vs_hook_off": "%.4f" % vs_off[0], "ratio_vs_hook_off_lo": "%.4f" % vs_off[1],
                    "ratio_vs_hook_off_hi": "%.4f" % vs_off[2],
                    "ratio_vs_T1": "%.4f" % vs_t1[0], "ratio_vs_T1_lo": "%.4f" % vs_t1[1], "ratio_vs_T1_hi": "%.4f" % vs_t1[2],
                    "median_ring_pack_ms": "%.1f" % med(rs, "ring_pack_ms"),
                    "median_gpu_wait_stall_ms": "%.2f" % med(rs, "gpu_wait_stall_ms"),
                    "median_copy_ms": "%.1f" % med(rs, "copy_ms"),
                    "median_gpu_kernel_ms": "%.1f" % med(rs, "gpu_kernel_ms"),
                    "median_cpu_ref_ms": "%.1f" % med(rs, "cpu_ref_ms"),
                    "median_peak_rss_mb": "%.0f" % med(rs, "peak_rss_mb"),
                    "median_ssd_bytes_written": "%.0f" % med(rs, "ssd_bytes_written"),
                })
    with open(os.path.join(REPO, "results", "exp1_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    by = {(r["soc_scale"], r["verification_arm"], r["workload"]): r for r in out_rows}

    def ci_of(scale, arm, workload, base):
        r = by.get((scale, arm, workload))
        if not r:
            return None
        return (float(r["ratio_vs_" + base]), float(r["ratio_vs_" + base + "_lo"]), float(r["ratio_vs_" + base + "_hi"]))

    print("### Wall time against bare Verilator (C0), paired by block, all workloads pooled\n")
    print("| Scale | hook off | T1 | C3 | C1 (SAIF) | C2 (VCD + CPU rules) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for scale in SCALES:
        print("| `%s` | %s | %s | %s | %s | %s |" % (
            scale.split("_")[0],
            fmt_ratio(ci_of(scale, "C0h_hook_off", "ALL", "C0"), True),
            fmt_ratio(ci_of(scale, "T1_m4_uma_zerocopy", "ALL", "C0"), True),
            fmt_ratio(ci_of(scale, "C3_gpu_explicit_copy_ablation", "ALL", "C0"), True),
            fmt_ratio(ci_of(scale, "C1_cpu_saif_toggle", "ALL", "C0"), False),
            fmt_ratio(ci_of(scale, "C2_cpu_vcd_sva", "ALL", "C0"), False)))

    print("\n### T1 against C0 by workload, and against the hook-off control\n")
    print("| Scale | " + " | ".join(w.split("_")[1] for w in workloads) + " | pooled | T1 vs hook off (pooled) | C3 vs T1 (pooled) |")
    print("| :--- |" + " ---: |" * (len(workloads) + 3))
    for scale in SCALES:
        print("| `%s` | %s | %s | %s | %s |" % (
            scale.split("_")[0],
            " | ".join(fmt_ratio(ci_of(scale, "T1_m4_uma_zerocopy", w, "C0"), True) for w in workloads),
            fmt_ratio(ci_of(scale, "T1_m4_uma_zerocopy", "ALL", "C0"), True),
            fmt_ratio(ci_of(scale, "T1_m4_uma_zerocopy", "ALL", "hook_off"), True),
            fmt_ratio(ci_of(scale, "C3_gpu_explicit_copy_ablation", "ALL", "T1"), True)))

    print("\n### Median wall time (s) and speed (kHz) per cell\n")
    print("| Scale | Workload | Cycles | " + " | ".join(SHORT[a] for a in ARMS) + " |")
    print("| :--- | :--- | ---: |" + " ---: |" * len(ARMS))
    for scale in SCALES:
        for w in workloads:
            cells = [by.get((scale, a, w)) for a in ARMS]
            cyc = next((c["total_cycles"] for c in cells if c), "")
            print("| `%s` | %s | %s | %s |" % (scale.split("_")[0], w.split("_")[1], "{:,}".format(int(cyc)) if cyc else "",
                  " | ".join("%.2f s / %.1f" % (float(c["median_wall_ms"]) / 1e3, float(c["median_khz"])) if c else "n/a" for c in cells)))

    print("\n### Where the time goes in the UMA arms, and what the CPU arms write (medians, all workloads)\n")
    print("| Scale | T1 row packing | T1 blocked on GPU | T1 GPU kernel time | C3 staging copy | C3 blocked on GPU | C1 SAIF file | C2 VCD file | Peak RSS C0 / T1 / C3 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for scale in SCALES:
        t1, c3 = by.get((scale, "T1_m4_uma_zerocopy", "ALL")), by.get((scale, "C3_gpu_explicit_copy_ablation", "ALL"))
        c0, c1, c2 = (by.get((scale, a, "ALL")) for a in ("C0_bare_verilator", "C1_cpu_saif_toggle", "C2_cpu_vcd_sva"))
        if not (t1 and c3 and c0 and c1 and c2):
            continue
        print("| `%s` | %s ms | %s ms | %s ms | %s ms | %s ms | %.0f MB | %.1f GB | %s / %s / %s MB |" % (
            scale.split("_")[0], t1["median_ring_pack_ms"], t1["median_gpu_wait_stall_ms"], t1["median_gpu_kernel_ms"],
            c3["median_copy_ms"], c3["median_gpu_wait_stall_ms"], float(c1["median_ssd_bytes_written"]) / 1e6,
            float(c2["median_ssd_bytes_written"]) / 1e9, c0["median_peak_rss_mb"], t1["median_peak_rss_mb"],
            c3["median_peak_rss_mb"]))
    print()


def exp1b():
    path = os.path.join(REPO, "results", "exp1b_sva_sweep.csv")
    if not os.path.exists(path):
        return
    rows, total = load(path)
    print("## Exp 1B: %d of %d runs passed\n" % (len(rows), total))
    if not rows:
        return
    arms = ["C2_cpu_sva_loop", "C3_gpu_explicit_copy_ablation", "T1_m4_uma_zerocopy"]
    rules = sorted({int(r["sva_rules"]) for r in rows})
    wall = {(r["verification_arm"], int(r["sva_rules"]), r["block_id"]): float(r["wall_time_ms"]) for r in rows}
    blocks = sorted({r["block_id"] for r in rows})
    out_rows = []
    for arm in arms:
        for m in rules:
            rs = [r for r in rows if r["verification_arm"] == arm and int(r["sva_rules"]) == m]
            if not rs:
                continue
            lr = [math.log(wall[(arm, m, b)] / wall[(arm, 0, b)]) for b in blocks if (arm, m, b) in wall and (arm, 0, b) in wall]
            ci = ratio_ci([lr]) or (float("nan"),) * 3
            walls = [float(r["wall_time_ms"]) for r in rs]
            out_rows.append({
                "verification_arm": arm, "sva_rules": m, "runs": len(rs),
                "median_wall_ms": "%.1f" % statistics.median(walls), "min_wall_ms": "%.1f" % min(walls),
                "max_wall_ms": "%.1f" % max(walls),
                "median_khz": "%.2f" % statistics.median(float(r["effective_khz"]) for r in rs),
                "ratio_vs_0_rules": "%.4f" % ci[0], "ratio_vs_0_rules_lo": "%.4f" % ci[1], "ratio_vs_0_rules_hi": "%.4f" % ci[2],
                "median_gpu_kernel_ms": "%.1f" % statistics.median(float(r["gpu_kernel_ms"] or 0) for r in rs),
                "median_gpu_wait_stall_ms": "%.2f" % statistics.median(float(r["gpu_wait_stall_ms"] or 0) for r in rs),
                "median_cpu_ref_ms": "%.1f" % statistics.median(float(r["cpu_ref_ms"] or 0) for r in rs),
            })
    with open(os.path.join(REPO, "results", "exp1b_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    by = {(r["verification_arm"], r["sva_rules"]): r for r in out_rows}
    print("### S3 + sgemm, median speed (kHz) and wall time against the same arm with 0 rules\n")
    print("| Live rules | " + " | ".join(SHORT[a] for a in arms) + " | T1 GPU kernel time | T1 blocked on GPU |")
    print("| ---: |" + " ---: |" * (len(arms) + 2))
    for m in rules:
        cells = []
        for a in arms:
            r = by.get((a, m))
            if not r:
                cells.append("n/a")
            elif m == 0:
                cells.append("%s kHz" % r["median_khz"])
            else:
                cells.append("%s kHz, %s" % (r["median_khz"], fmt_ratio(
                    (float(r["ratio_vs_0_rules"]), float(r["ratio_vs_0_rules_lo"]), float(r["ratio_vs_0_rules_hi"])), True)))
        t1 = by.get(("T1_m4_uma_zerocopy", m), {})
        print("| %s | %s | %s ms | %s ms |" % ("{:,}".format(m), " | ".join(cells), t1.get("median_gpu_kernel_ms", "n/a"),
                                            t1.get("median_gpu_wait_stall_ms", "n/a")))
    print()


if __name__ == "__main__":
    exp1a()
    exp1b()
