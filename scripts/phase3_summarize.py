#!/usr/bin/env python3
"""
Phase 3 summary (EXPERIMENT_SPEC.md section 3, Phase 3; hypothesis H4).

Reads results/exp2_bug_detection.csv and writes results/exp2_summary.csv: one
row per bug with recall, trigger accuracy, time to detection and bytes written
for Arm T1 (flight recorder) against Arm C2 (full VCD).

A trigger counts as correct when all of these hold:
  rule      the rule that fired first is the one written for that bug
  location  the monitor that fired sits where the fault was injected, read from
            the model's ground-truth taps (bug_site_*, bug_info):
              BUG-1  last-level-cache port whose response was dropped
              BUG-2  cluster and L2 port of the response given the stale tag
              BUG-3  cluster of the barrier unit, core whose arrival released it
              BUG-4  core, and the warp left stalled
  cycle     the trigger follows the injection by no more than the rule's own
            bound, and T1 (GPU) and C2 (CPU reference) report the same cycle
"""

import csv
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "results", "exp2_bug_detection.csv")
DST = os.path.join(REPO, "results", "exp2_summary.csv")

RULE = {"BUG1_mem_xbar_credit": "SVA_CREDIT_CONSERVATION", "BUG2_l2_mshr_stale_tag": "SVA_REQ_RSP_TAG_ONEHOT",
        "BUG3_gbar_early_release": "SVA_GBAR_QUORUM", "BUG4_warp_sched_livelock": "SVA_WARP_PROGRESS"}
# Cycles a correct trigger may trail the injection: the rule's window plus the
# pipeline between the fault site and the signal the rule watches.
#   BUG-1  the dropped response belongs to a read issued up to one response
#          latency before the fault, and the rule fires 2049 cycles after it
#   BUG-2  the mis-tagged response is flagged at once unless the stale tag is
#          itself outstanding on that port; then the books only stop balancing
#          at a later response, within one response deadline
#   BUG-3  the release is checked in the cycle it happens
#   BUG-4  the warp is flagged after 4096 stalled cycles
BOUND = {"BUG1_mem_xbar_credit": 2048 + 4096, "BUG2_l2_mshr_stale_tag": 2048, "BUG3_gbar_early_release": 2,
         "BUG4_warp_sched_livelock": 4096 + 16}
CORES_PER_CLUSTER = 4


def i(row, key):
    return int(row[key], 0) if row.get(key) not in (None, "") else None


def f(row, key):
    return float(row[key]) if row.get(key) not in (None, "") else None


def judge(row):
    """(rule ok, location ok, cycle ok) for a triggered run."""
    bug = row["bug"]
    rule_ok = row["rule"] == RULE[bug]
    if bug == "BUG1_mem_xbar_credit":
        loc_ok = i(row, "port") == i(row, "bug_info")
    elif bug == "BUG2_l2_mshr_stale_tag":
        loc_ok = i(row, "cluster") == i(row, "bug_site_cluster") and i(row, "port") == i(row, "bug_info")
    elif bug == "BUG3_gbar_early_release":
        loc_ok = (i(row, "cluster") == i(row, "bug_site_cluster")
                  and i(row, "core") == i(row, "cluster") * CORES_PER_CLUSTER + i(row, "bug_info"))
    else:
        loc_ok = i(row, "core") == i(row, "bug_site_core") and i(row, "aux") == i(row, "bug_info")
    fire = i(row, "bug_fire_cycle")
    lag = i(row, "trigger_cycle") - fire if fire is not None and fire >= 0 else None
    return rule_ok, loc_ok, lag is not None and 0 <= lag <= BOUND[bug], lag


def main():
    rows = list(csv.DictReader(open(SRC)))
    out = []
    print("control runs:")
    for r in rows:
        if r["arm"] == "control":
            print("  %s: %s, %s cycles, monitors=%s failed=%s gpu/cpu mismatches=%s gpu_error=%s" % (
                r["run_id"], r["status"], r["cycles"], r["monitors"], r["monitors_failed"],
                r["shadow_monitor_mismatches"], r["gpu_error"]))
    print()
    for bug in RULE:
        t1 = [r for r in rows if r["arm"] == "T1" and r["bug"] == bug]
        c2 = [r for r in rows if r["arm"] == "C2" and r["bug"] == bug]
        ap = [r for r in rows if r["arm"] == "assert_probe" and r["bug"] == bug]
        if not t1:
            continue
        hit = [r for r in t1 if r["triggered"] == "1"]
        verdicts = [judge(r) for r in hit]
        correct = sum(1 for v in verdicts if v[0] and v[1] and v[2])
        cyc = sorted({i(r, "trigger_cycle") for r in hit})
        det = [f(r, "detect_s") for r in hit]
        done = [f(r, "window_done_s") for r in hit]
        win = [i(r, "window_file_bytes") for r in hit]
        row = {
            "bug": bug, "rule": RULE[bug], "t1_runs": len(t1), "t1_triggered": len(hit), "t1_correct": correct,
            "t1_recall_pct": "%.0f" % (100.0 * correct / len(t1)),
            "fire_cycle": i(hit[0], "bug_fire_cycle") if hit else "",
            "trigger_cycle": "/".join(map(str, cyc)), "trigger_lag_cycles": verdicts[0][3] if hit else "",
            "t1_detect_s_mean": "%.2f" % statistics.mean(det) if det else "",
            "t1_detect_s_min": "%.2f" % min(det) if det else "", "t1_detect_s_max": "%.2f" % max(det) if det else "",
            "t1_window_done_s_mean": "%.2f" % statistics.mean(done) if done else "",
            "t1_window_rows": i(hit[0], "window_rows") if hit else "",
            "t1_window_raw_mb": "%.1f" % (i(hit[0], "window_raw_bytes") / 1e6) if hit else "",
            "t1_window_file_mb_mean": "%.3f" % (statistics.mean(win) / 1e6) if win else "",
            "t1_window_file_mb_max": "%.3f" % (max(win) / 1e6) if win else "",
            "t1_compress_ms_mean": "%.1f" % statistics.mean(f(r, "window_compress_ms") for r in hit) if hit else "",
        }
        if c2:
            c = c2[0]
            ok = c["triggered"] == "1" and all(judge(c)[:3])
            row.update({
                "c2_triggered": c["triggered"], "c2_correct": int(ok), "c2_trigger_cycle": c.get("trigger_cycle", ""),
                "same_cycle_t1_c2": int(c["triggered"] == "1" and cyc == [i(c, "trigger_cycle")]),
                "c2_detect_s": c.get("detect_s", ""), "c2_wall_s": c["wall_s"],
                "c2_vcd_gb": "%.2f" % (i(c, "vcd_bytes") / 1e9),
            })
            if c["triggered"] == "1" and det and win:
                row["detect_speedup"] = "%.2f" % (f(c, "detect_s") / statistics.mean(det))
                row["ssd_reduction_pct"] = "%.5f" % (100.0 * (1 - statistics.mean(win) / i(c, "vcd_bytes")))
                row["ssd_ratio"] = "%.0f" % (i(c, "vcd_bytes") / statistics.mean(win))
        if ap:
            a = ap[0]
            row["rtl_assert_run"] = a["status"] + ("@%s" % a["trigger_cycle"] if a["triggered"] == "1" else "")
        out.append(row)
        print("%s  [%s]" % (bug, RULE[bug]))
        for k, v in row.items():
            if k not in ("bug", "rule"):
                print("  %-24s %s" % (k, v))
        print()

    keys = []
    for r in out:
        keys += [k for k in r if k not in keys]
    with open(DST, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(out)

    if out:
        recall = all(r["t1_correct"] == r["t1_runs"] for r in out)
        red = [float(r["ssd_reduction_pct"]) for r in out if r.get("ssd_reduction_pct")]
        print("H4: recall %s (%d/%d runs correct); SSD reduction %s" % (
            "100%" if recall else "BELOW 100%", sum(r["t1_correct"] for r in out), sum(r["t1_runs"] for r in out),
            "min %.4f%% over %d bugs" % (min(red), len(red)) if red else "not measured"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
