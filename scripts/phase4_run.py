#!/usr/bin/env python3
"""
Phase 4 runner (EXPERIMENT_SPEC.md §3, Phase 4): Experiment 3, the per-epoch
activity and stall heatmap at SoC scale S3.

  heat      one untimed run per workload with the heat matrix on, the CPU
            reference shadowing the GPU (UMA_SHADOW=1) and the outputs kept:
            results/raw/phase4/heat/<workload>.{heat,heat_units,toggles}.csv
  saif      one run per workload of the SAIF=1 model; the SAIF file is kept
            under results/raw/phase4/tmp/ for phase4_saif.py and is deleted
            by that script
  overhead  the timed matrix: BLOCKS blocks per workload, each holding the
            four arms once in a random order (seeded), one fresh process per
            run, same launch and measurement code as Phase 2. Appends to
            results/exp3_overhead.csv and is resumable.

Arms of the timed matrix (the last three are one binary):
  C0_bare_verilator   bare model
  C0h_hook_off        hook compiled in, capture off
  T1_toggles          zero-copy ring + per-bit toggle counters (Phase 2's T1 without rules)
  T1_heat             the same plus the per-epoch heat matrix
"""

import argparse
import csv
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_run as p2   # noqa: E402

REPO = p2.REPO
RAW = os.path.join(REPO, "results", "raw", "phase4")
SCALE = "S3_16core_L2_L3"
WORKLOADS = ["W1_sgemm", "W2_sort"]
EPOCH = 1024
BLOCKS = 10
COOLDOWN_S = 10
SEED = 20261214

HEAT_ENV = {"UMA_MODE": "gpu", "UMA_HEAT": "1", "UMA_EPOCH": str(EPOCH)}
p2.ARMS.update({
    "C0h_hook_off": {"tree": ".heat.uma", "env": {"UMA_MODE": "off"}, "rules": False, "trace": None},
    "T1_toggles":   {"tree": ".heat.uma", "env": {"UMA_MODE": "gpu"}, "rules": False, "trace": None},
    "T1_heat":      {"tree": ".heat.uma", "env": HEAT_ENV,            "rules": False, "trace": None},
})
TIMED = ["C0_bare_verilator", "C0h_hook_off", "T1_toggles", "T1_heat"]
COLUMNS = p2.COLUMNS + ["heat_epochs", "heat_terms"]


def uma_line(log_path, tag):
    for line in open(log_path, errors="replace"):
        if line.startswith(tag + ": "):
            return dict(kv.split("=", 1) for kv in line[len(tag) + 2:].split())
    return {}


def run_heat():
    outdir = os.path.join(RAW, "heat")
    os.makedirs(outdir, exist_ok=True)
    for w in WORKLOADS:
        out = os.path.join(outdir, w)
        p2.ARMS["heat_shadow"] = {"tree": ".heat.uma", "rules": False, "trace": None,
                                  "env": dict(HEAT_ENV, UMA_SHADOW="1", UMA_OUT=out)}
        row = p2.launch(w, SCALE, "heat_shadow", 0, out + ".log")
        h, u = uma_line(out + ".log", "UMA_HEAT"), uma_line(out + ".log", "UMA")
        ok = (row["status"] == "PASSED" and h and h["shadow_heat_mismatches"] == "0"
              and u["shadow_toggle_mismatches"] == "0" and h["heat_toggles"] == h["field_toggles"])
        print("heat %-9s %-6s cycles=%s epochs=%s terms=%s heat_toggles=%s field_toggles=%s shadow_heat_mismatches=%s "
              "shadow_toggle_mismatches=%s gpu_kernel_ms=%s" % (
                  w, "ok" if ok else "FAILED", u.get("cycles"), h.get("epochs"), h.get("terms"), h.get("heat_toggles"),
                  h.get("field_toggles"), h.get("shadow_heat_mismatches"), u.get("shadow_toggle_mismatches"),
                  u.get("gpu_kernel_ms")), flush=True)
        if not ok:
            sys.exit(1)


def run_saif():
    os.makedirs(os.path.join(RAW, "tmp"), exist_ok=True)
    p2.TRACE_DIR = os.path.join(RAW, "tmp")
    keep = p2.os.remove
    for w in WORKLOADS:
        dst = os.path.join(RAW, "tmp", w + ".saif")
        if os.path.exists(dst):
            os.remove(dst)
        # launch() deletes the trace once it has measured it; keep this one.
        p2.os.remove = lambda path, dst=dst: os.rename(path, dst) if path.endswith("trace.saif") else keep(path)
        try:
            row = p2.launch(w, SCALE, "C1_cpu_saif_toggle", 0, os.path.join(RAW, "saif_%s.log" % w))
        finally:
            p2.os.remove = keep
        print("saif %-9s %-6s %.1f s, %.0f MB -> %s" % (
            w, row["status"], float(row["wall_time_ms"]) / 1e3, row["ssd_bytes_written"] / 1e6,
            os.path.relpath(dst, REPO)), flush=True)
        if row["status"] != "PASSED":
            sys.exit(1)


def run_overhead(blocks, cooldown, out):
    logdir = os.path.join(RAW, "overhead")
    os.makedirs(logdir, exist_ok=True)
    rng = random.Random(SEED)
    runs = []
    for block in range(1, BLOCKS + 1):
        for w in WORKLOADS:
            order = TIMED[:]
            rng.shuffle(order)
            for pos, arm in enumerate(order, start=1):
                runs.append({"run_id": "P4-%s-B%02d-%s" % (w, block, arm), "workload": w, "block_id": block,
                             "order_in_block": pos, "soc_scale": SCALE, "verification_arm": arm})
    runs = [r for r in runs if r["block_id"] in blocks]
    done = set()
    if os.path.exists(out):
        done = {r["run_id"] for r in csv.DictReader(open(out))}
    else:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
    todo = [r for r in runs if r["run_id"] not in done]
    print("overhead: %d runs scheduled, %d already recorded, %d to go -> %s" % (
        len(runs), len(runs) - len(todo), len(todo), out), flush=True)
    subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])

    # Simulated cycles per workload, from one unrecorded hook run each.
    cycles = {}
    for w in sorted({r["workload"] for r in todo}):
        p2.settle(5)
        row = p2.launch(w, SCALE, "T1_heat", 0, os.path.join(logdir, "calibrate_%s.log" % w))
        if row["status"] != "PASSED":
            sys.exit("calibration run failed: %s" % w)
        cycles[w] = (int(row["uma_cycles"]), int(row["perf_cycles"]))
        print("calibrate %-9s total_cycles=%d (guest counter %d)" % ((w,) + cycles[w]), flush=True)

    t_start = time.monotonic()
    for i, r in enumerate(todo, start=1):
        p2.settle(cooldown)
        log = os.path.join(logdir, "run_%s.log" % r["run_id"])
        row = p2.launch(r["workload"], SCALE, r["verification_arm"], 0, log)
        total, perf = cycles[r["workload"]]
        row.update(r)
        row["total_cycles"] = total
        if row["status"] == "PASSED" and (int(row.get("perf_cycles", -1)) != perf
                                          or int(row.get("uma_cycles", total)) != total):
            row["status"] = "CYCLE_MISMATCH"
        row["effective_khz"] = "%.2f" % (total / float(row["wall_time_ms"]))
        h = uma_line(log, "UMA_HEAT")
        row["heat_epochs"], row["heat_terms"] = h.get("epochs", ""), h.get("terms", "")
        if (r["verification_arm"] == "T1_heat") != bool(h):
            row["status"] = "FAILED"
        with open(out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=COLUMNS, restval="").writerow(row)
        print("[%3d/%d %4.0f min] %-9s b%-2d #%d %-18s %-6s %8.0f ms %6s kHz  load %s" % (
            i, len(todo), (time.monotonic() - t_start) / 60, r["workload"], r["block_id"], r["order_in_block"],
            r["verification_arm"], row["status"], float(row["wall_time_ms"]), row["effective_khz"],
            row["loadavg_1m"]), flush=True)
    print("done: %s" % out, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["heat", "saif", "overhead"])
    ap.add_argument("--blocks", default=",".join(str(b) for b in range(1, BLOCKS + 1)))
    ap.add_argument("--cooldown", type=int, default=COOLDOWN_S)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "exp3_overhead.csv"))
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    if args.what == "heat":
        run_heat()
    elif args.what == "saif":
        run_saif()
    else:
        run_overhead([int(b) for b in args.blocks.split(",")], args.cooldown, args.out)


if __name__ == "__main__":
    main()
