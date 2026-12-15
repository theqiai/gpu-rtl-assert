#!/usr/bin/env python3
"""
Phase 2 driver (EXPERIMENT_SPEC.md section 3, Phase 2): runs the RCBD schedules
and records one row per run.

  exp1a  schedules/rcbd_run_schedule.csv (+ rcbd_hook_off_control.csv)
         3 scales x 5 arms x 3 workloads x 5 blocks, plus the hook-off control
         -> results/exp1_throughput.csv
  exp1b  schedules/rcbd_sva_sweep_schedule.csv
         S3 + sgemm, rule count swept over three arms x 5 blocks
         -> results/exp1b_sva_sweep.csv

One run is one freshly launched process, run to completion. Before every run:
sync, the scheduled cooldown, sync. Each block starts with one unrecorded
warm-up. Wall time is the whole process, launch to exit, so it includes device
setup and the final drain of the ring.

The driver appends a row as each run finishes and skips runs already in the
output file, so an interrupted schedule is resumed by running it again.

Prerequisite: scripts/phase2_build.sh
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VORTEX_HOME = os.environ.get("VORTEX_HOME", os.path.join(os.path.dirname(REPO), "vortex"))
RAW = os.path.join(REPO, "results", "raw", "phase2")
TRACE_DIR = os.path.join(RAW, "tmp")
MAIN_RULES = 4096          # live rules in the Exp 1A arms that check rules
MIN_FREE_GB = 60           # refuse to start a traced run with less disk than this
RUN_TIMEOUT_S = 3600

# Each arm: build tree suffix, environment, whether it evaluates rules, and the
# trace file it writes (which is measured and then deleted).
ARMS = {
    "C0_bare_verilator":             {"tree": "",      "env": {},                    "rules": False, "trace": None},
    "C0h_hook_off":                  {"tree": ".uma",  "env": {"UMA_MODE": "off"},   "rules": False, "trace": None},
    "C1_cpu_saif_toggle":            {"tree": ".saif", "env": {},                    "rules": False, "trace": "saif"},
    "C2_cpu_vcd_sva":                {"tree": ".vcd",  "env": {"UMA_MODE": "cpu"},   "rules": True,  "trace": "vcd"},
    "C2_cpu_sva_loop":               {"tree": ".uma",  "env": {"UMA_MODE": "cpu"},   "rules": True,  "trace": None},
    "C3_gpu_explicit_copy_ablation": {"tree": ".uma",  "env": {"UMA_MODE": "copy"},  "rules": True,  "trace": None},
    "T1_m4_uma_zerocopy":            {"tree": ".uma",  "env": {"UMA_MODE": "gpu"},   "rules": True,  "trace": None},
}

# Problem size (-n) per workload and scale. The defaults are far too short or
# far too long for a timed run (vecadd -n64 is 1.6K cycles; sort grows with the
# square of the thread count), so each cell is sized to about the cycle count
# sgemm -n64 has at that scale: ~800K simulated cycles at S1, ~200K at S2,
# ~130K-190K at S3. A full VCD of any of them is 10-20 GB.
WORKLOAD_BIN = {"W1_sgemm": "sgemm", "W2_sort": "sort", "W3_vecadd": "vecadd"}
WORKLOAD_N = {
    ("W1_sgemm", "S1_1core"): 64,     ("W1_sgemm", "S2_4core_L2"): 64,     ("W1_sgemm", "S3_16core_L2_L3"): 64,
    ("W2_sort", "S1_1core"): 21,      ("W2_sort", "S2_4core_L2"): 5,       ("W2_sort", "S3_16core_L2_L3"): 2,
    ("W3_vecadd", "S1_1core"): 35000, ("W3_vecadd", "S2_4core_L2"): 32768, ("W3_vecadd", "S3_16core_L2_L3"): 32768,
}

COLUMNS = [
    "run_id", "workload", "block_id", "order_in_block", "soc_scale", "verification_arm", "workload_n", "sva_rules",
    "status", "total_cycles", "perf_cycles", "instrs", "wall_time_ms", "effective_khz", "sim_elapsed_ms",
    "cpu_user_ms", "cpu_sys_ms", "cpu_pcore_eval_ms", "ring_pack_ms", "gpu_wait_stall_ms", "submit_ms", "copy_ms",
    "gpu_kernel_ms", "cpu_ref_ms", "drain_ms", "uma_chunks", "uma_cycles", "gpu_error", "peak_rss_mb",
    "ssd_bytes_written", "loadavg_1m", "started_at",
]


def launch(workload, scale, arm, rules, log_path):
    """Runs one process to completion and returns the measured row fields."""
    spec = ARMS[arm]
    binary = WORKLOAD_BIN[workload]
    n = WORKLOAD_N[(workload, scale)]
    build = os.path.join(VORTEX_HOME, "build-uma", scale + spec["tree"])
    cwd = os.path.join(build, "tests", "regression", binary)
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH"] = os.path.join(build, "sw", "runtime")
    env["VORTEX_DRIVER"] = "rtlsim"
    for k in list(env):
        if k.startswith("UMA_"):
            del env[k]
    env.update(spec["env"])
    if spec["rules"]:
        env["UMA_RULES"] = str(rules)
    trace_path = None
    if spec["trace"]:
        os.makedirs(TRACE_DIR, exist_ok=True)
        free_gb = shutil.disk_usage(TRACE_DIR).free / 1e9
        if free_gb < MIN_FREE_GB:
            sys.exit("only %.0f GB free under %s; not starting a traced run" % (free_gb, TRACE_DIR))
        trace_path = os.path.join(TRACE_DIR, "trace." + spec["trace"])
        if os.path.exists(trace_path):
            os.remove(trace_path)
        env["VCD_FILE" if spec["trace"] == "vcd" else "SAIF_FILE"] = trace_path

    row = {"workload_n": n, "sva_rules": rules if spec["rules"] else "", "loadavg_1m": "%.2f" % os.getloadavg()[0],
           "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    status = "FAILED"
    with open(log_path, "w") as log:
        t0 = time.monotonic_ns()
        proc = subprocess.Popen(["./" + binary, "-n%d" % n], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        timed_out = []
        timer = threading.Timer(RUN_TIMEOUT_S, lambda: (timed_out.append(1), proc.kill()))
        timer.start()
        _, rc, ru = os.wait4(proc.pid, 0)
        wall_ns = time.monotonic_ns() - t0
        timer.cancel()
        proc.returncode = rc
        if timed_out:
            status = "TIMEOUT"
    text = open(log_path, errors="replace").read()

    if status != "TIMEOUT" and rc == 0 and re.search(r"^PASSED!", text, re.M):
        status = "PASSED"
    wall_ms = wall_ns / 1e6
    row.update({"status": status, "wall_time_ms": "%.1f" % wall_ms,
                "cpu_user_ms": "%.0f" % (ru.ru_utime * 1e3), "cpu_sys_ms": "%.0f" % (ru.ru_stime * 1e3),
                "peak_rss_mb": "%.1f" % (ru.ru_maxrss / 1048576.0)})   # ru_maxrss is bytes on macOS
    m = re.search(r"^PERF: instrs=(\d+), cycles=(\d+)", text, re.M)
    if m:
        row["instrs"], row["perf_cycles"] = m.group(1), m.group(2)
    m = re.search(r"^Elapsed: (\d+) ms", text, re.M)
    if m:
        row["sim_elapsed_ms"] = m.group(1)

    hook_ms = 0.0
    m = re.search(r"^UMA: (.*)$", text, re.M)
    if m:
        uma = dict(kv.split("=", 1) for kv in m.group(1).split())
        for key in ("ring_pack_ms", "gpu_wait_stall_ms", "submit_ms", "copy_ms", "gpu_kernel_ms", "cpu_ref_ms", "drain_ms"):
            row[key] = uma[key]
        row["uma_chunks"], row["uma_cycles"], row["gpu_error"] = uma["chunks"], uma["cycles"], uma["gpu_error"]
        # Time the simulator thread spent in the hook. GPU kernel time is not in
        # it: the kernels run while the simulator keeps ticking.
        hook_ms = sum(float(uma[k]) for k in ("ring_pack_ms", "gpu_wait_stall_ms", "submit_ms", "copy_ms", "cpu_ref_ms", "drain_ms"))
        if uma["gpu_error"] != "0" or (spec["rules"] and uma["rules"] != str(rules)):
            row["status"] = "FAILED"
    elif spec["env"].get("UMA_MODE", "off") != "off":
        row["status"] = "FAILED"   # a UMA arm that printed no summary did not capture
    # What is left of the wall time after the hook's own share: model evaluation,
    # plus tracing in C1/C2 and process start-up in every arm.
    row["cpu_pcore_eval_ms"] = "%.1f" % (wall_ms - hook_ms)

    bytes_written = 0
    if trace_path:
        if os.path.exists(trace_path):
            bytes_written = os.path.getsize(trace_path)
            os.remove(trace_path)
        else:
            row["status"] = "FAILED"   # a traced arm that wrote no trace did not trace
    row["ssd_bytes_written"] = bytes_written
    return row


def settle(cooldown):
    subprocess.run(["sync"])
    time.sleep(cooldown)
    subprocess.run(["sync"])


def calibrate(cells, cooldown):
    """
    Simulated cycles per (workload, scale): the tick count the capture hook
    reports. The bare and SAIF binaries have no hook and print only the guest's
    own cycle counter, which leaves out reset and start-up, so every arm of a
    cell is given this count. One unrecorded zero-copy run per cell; cached.
    """
    path = os.path.join(RAW, "total_cycles.json")
    table = json.load(open(path)) if os.path.exists(path) else {}
    for workload, scale in cells:
        key = "%s|%s|n%d" % (workload, scale, WORKLOAD_N[(workload, scale)])
        if key in table:
            continue
        settle(min(cooldown, 5))
        row = launch(workload, scale, "T1_m4_uma_zerocopy", MAIN_RULES, os.path.join(RAW, "calibrate_%s_%s.log" % (workload, scale)))
        if row["status"] != "PASSED":
            sys.exit("calibration run failed: %s %s" % (workload, scale))
        table[key] = {"total_cycles": int(row["uma_cycles"]), "perf_cycles": int(row["perf_cycles"])}
        print("calibrate %-10s %-16s n=%-6d total_cycles=%s (guest counter %s)" % (
            workload, scale, WORKLOAD_N[(workload, scale)], row["uma_cycles"], row["perf_cycles"]), flush=True)
        with open(path, "w") as f:
            json.dump(table, f, indent=1, sort_keys=True)
    return table


def load_exp1a(workloads, blocks):
    main = list(csv.DictReader(open(os.path.join(REPO, "schedules", "rcbd_run_schedule.csv"))))
    ctrl = list(csv.DictReader(open(os.path.join(REPO, "schedules", "rcbd_hook_off_control.csv"))))
    runs = []
    for workload in workloads:
        for block in blocks:
            mine = [r for r in main if r["workload"] == workload and int(r["block_id"]) == block]
            mine.sort(key=lambda r: int(r["slot_in_block"]))
            extra = [r for r in ctrl if r["workload"] == workload and int(r["block_id"]) == block]
            order = []
            for slot in range(0, len(mine) + 1):
                if slot > 0:
                    order.append(mine[slot - 1])
                order.extend(r for r in extra if int(r["insert_after_slot"]) == slot)
            for pos, r in enumerate(order, start=1):
                runs.append({"run_id": r["run_id"], "workload": workload, "block_id": block, "order_in_block": pos,
                             "soc_scale": r["soc_scale"], "verification_arm": r["verification_arm"],
                             "rules": MAIN_RULES, "cooldown": int(r["cooldown_before_sec"])})
    return runs


def load_exp1b(blocks):
    sched = list(csv.DictReader(open(os.path.join(REPO, "schedules", "rcbd_sva_sweep_schedule.csv"))))
    runs = []
    for r in sched:
        if int(r["block_id"]) in blocks:
            runs.append({"run_id": r["run_id"], "workload": r["workload"], "block_id": int(r["block_id"]),
                         "order_in_block": int(r["slot_in_block"]), "soc_scale": r["soc_scale"],
                         "verification_arm": r["verification_arm"], "rules": int(r["active_sva_rules"]),
                         "cooldown": int(r["cooldown_before_sec"])})
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["exp1a", "exp1b"])
    ap.add_argument("--workloads", default="W1_sgemm,W2_sort,W3_vecadd")
    ap.add_argument("--blocks", default="1,2,3,4,5")
    ap.add_argument("--cooldown", type=int, default=None, help="override the scheduled cooldown (seconds)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    blocks = [int(b) for b in args.blocks.split(",")]
    if args.experiment == "exp1a":
        runs = load_exp1a(args.workloads.split(","), blocks)
        out = args.out or os.path.join(REPO, "results", "exp1_throughput.csv")
    else:
        runs = load_exp1b(blocks)
        out = args.out or os.path.join(REPO, "results", "exp1b_sva_sweep.csv")
    logdir = os.path.join(RAW, args.experiment)
    os.makedirs(logdir, exist_ok=True)

    # Keep the machine awake for as long as this process lives.
    subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])

    done = set()
    if os.path.exists(out):
        done = {r["run_id"] for r in csv.DictReader(open(out))}
    else:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
    todo = [r for r in runs if r["run_id"] not in done]
    print("%s: %d runs scheduled, %d already recorded, %d to go -> %s" % (
        args.experiment, len(runs), len(runs) - len(todo), len(todo), out), flush=True)

    cooldown_of = (lambda r: r["cooldown"]) if args.cooldown is None else (lambda r: args.cooldown)
    cells = sorted({(r["workload"], r["soc_scale"]) for r in todo})
    cycles = calibrate(cells, 20 if args.cooldown is None else args.cooldown)

    block_seen = None
    t_start = time.monotonic()
    for i, r in enumerate(todo, start=1):
        block = (r["workload"], r["block_id"])
        if block != block_seen:
            block_seen = block
            settle(cooldown_of(r))
            launch(r["workload"], "S1_1core" if args.experiment == "exp1a" else r["soc_scale"], "T1_m4_uma_zerocopy",
                   MAIN_RULES, os.path.join(logdir, "warmup_%s_b%d.log" % block))
        settle(cooldown_of(r))
        row = launch(r["workload"], r["soc_scale"], r["verification_arm"], r["rules"],
                     os.path.join(logdir, "run_%s.log" % r["run_id"]))
        cell = cycles["%s|%s|n%d" % (r["workload"], r["soc_scale"], row["workload_n"])]
        row.update({k: r[k] for k in ("run_id", "workload", "block_id", "order_in_block", "soc_scale", "verification_arm")})
        row["total_cycles"] = cell["total_cycles"]
        # Every arm of a cell must have simulated the same thing.
        if row["status"] == "PASSED" and (int(row.get("perf_cycles", -1)) != cell["perf_cycles"]
                                          or int(row.get("uma_cycles", cell["total_cycles"])) != cell["total_cycles"]):
            row["status"] = "CYCLE_MISMATCH"
        row["effective_khz"] = "%.2f" % (cell["total_cycles"] / float(row["wall_time_ms"]))
        with open(out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=COLUMNS, restval="").writerow(row)
        print("[%3d/%d %5.0f min] %-9s b%d #%-2d %-16s %-30s %-6s %9.0f ms %8s kHz %s" % (
            i, len(todo), (time.monotonic() - t_start) / 60, r["workload"], r["block_id"], r["order_in_block"],
            r["soc_scale"], r["verification_arm"] + ("/%d" % r["rules"] if args.experiment == "exp1b" else ""),
            row["status"], float(row["wall_time_ms"]), row["effective_khz"],
            ("%.1f GB" % (row["ssd_bytes_written"] / 1e9)) if row["ssd_bytes_written"] else ""), flush=True)
    print("done: %s" % out, flush=True)


if __name__ == "__main__":
    main()
