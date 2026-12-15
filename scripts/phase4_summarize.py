#!/usr/bin/env python3
"""
Phase 4: summarise results/exp3_overhead.csv into results/exp3_summary.csv.

The timed matrix is blocked: every block holds each arm once per workload. The
overhead of arm A over arm B is therefore taken within blocks, as the ratio of
the two wall times of the same block, and summarised over blocks by its
geometric mean with a 95% t interval on the log ratios. The spec's criterion
is a runtime delta below 2% over bare Arm C0.
Standard library only.
"""

import csv
import math
import os
import statistics
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        24: 2.064, 29: 2.045, 39: 2.023}
PAIRS = [("C0h_hook_off", "C0_bare_verilator"), ("T1_toggles", "C0_bare_verilator"), ("T1_heat", "C0_bare_verilator"),
         ("T1_heat", "T1_toggles"), ("T1_heat", "C0h_hook_off")]
LIMIT = 2.0   # percent


def interval(logs):
    n = len(logs)
    m = statistics.fmean(logs)
    if n < 2:
        return m, float("nan"), float("nan")
    t = T975.get(n - 1) or T975[max(k for k in T975 if k <= n - 1)]
    h = t * statistics.stdev(logs) / math.sqrt(n)
    return m, m - h, m + h


def main():
    src = os.path.join(REPO, "results", "exp3_overhead.csv")
    rows = list(csv.DictReader(open(src)))
    bad = [r for r in rows if r["status"] != "PASSED"]
    if bad:
        print("WARNING: %d runs did not pass and are left out: %s" % (len(bad), ", ".join(r["run_id"] for r in bad)))
    wall = defaultdict(dict)   # (workload, block) -> arm -> ms
    for r in rows:
        if r["status"] == "PASSED":
            wall[(r["workload"], int(r["block_id"]))][r["verification_arm"]] = float(r["wall_time_ms"])
    workloads = sorted({w for w, _ in wall})
    out = []
    for scope in workloads + ["ALL"]:
        cells = [v for (w, _b), v in sorted(wall.items()) if scope in (w, "ALL")]
        for arm in ("C0_bare_verilator", "C0h_hook_off", "T1_toggles", "T1_heat"):
            ms = [c[arm] for c in cells if arm in c]
            rs = [r for r in rows if r["status"] == "PASSED" and r["verification_arm"] == arm and scope in (r["workload"], "ALL")]
            def med(key):
                v = [float(r[key]) for r in rs if r.get(key)]
                return "%.1f" % statistics.median(v) if v else ""
            out.append({"scope": scope, "row": "arm", "arm": arm, "versus": "", "n": len(ms),
                        "median_wall_ms": "%.1f" % statistics.median(ms),
                        "median_khz": med("effective_khz") if scope != "ALL" else "",
                        "median_ring_pack_ms": med("ring_pack_ms"), "median_gpu_wait_stall_ms": med("gpu_wait_stall_ms"),
                        "median_submit_ms": med("submit_ms"), "median_gpu_kernel_ms": med("gpu_kernel_ms"),
                        "median_peak_rss_mb": med("peak_rss_mb")})
        for a, b in PAIRS:
            logs = [math.log(c[a] / c[b]) for c in cells if a in c and b in c]
            m, lo, hi = interval(logs)
            pct = lambda x: 100 * (math.exp(x) - 1)
            verdict = ""
            if b == "C0_bare_verilator":
                verdict = "below" if pct(hi) < LIMIT else ("above" if pct(lo) > LIMIT else "inconclusive")
            out.append({"scope": scope, "row": "delta", "arm": a, "versus": b, "n": len(logs),
                        "delta_pct": "%.2f" % pct(m), "ci95_lo_pct": "%.2f" % pct(lo), "ci95_hi_pct": "%.2f" % pct(hi),
                        "vs_2pct_limit": verdict})
    cols = ["scope", "row", "arm", "versus", "n", "median_wall_ms", "median_khz", "median_ring_pack_ms",
            "median_gpu_wait_stall_ms", "median_submit_ms", "median_gpu_kernel_ms", "median_peak_rss_mb",
            "delta_pct", "ci95_lo_pct", "ci95_hi_pct", "vs_2pct_limit"]
    dst = os.path.join(REPO, "results", "exp3_summary.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(out)
    for r in out:
        if r["row"] == "arm":
            print("%-9s %-18s n=%-2d wall %8s ms  %6s kHz  pack %7s  gpu-wait %6s  submit %6s  gpu-kernel %7s ms  rss %s MB" % (
                r["scope"], r["arm"], r["n"], r["median_wall_ms"], r["median_khz"], r["median_ring_pack_ms"],
                r["median_gpu_wait_stall_ms"], r["median_submit_ms"], r["median_gpu_kernel_ms"], r["median_peak_rss_mb"]))
        else:
            print("%-9s %-13s vs %-18s n=%-2d %+6s%%  [%+6s, %+6s]  %s" % (
                r["scope"], r["arm"], r["versus"], r["n"], r["delta_pct"], r["ci95_lo_pct"], r["ci95_hi_pct"], r["vs_2pct_limit"]))
    loads = [float(r["loadavg_1m"]) for r in rows]
    print("load average: median %.2f, max %.2f; %d runs -> %s" % (statistics.median(loads), max(loads), len(rows), os.path.relpath(dst, REPO)))


if __name__ == "__main__":
    sys.exit(main())
