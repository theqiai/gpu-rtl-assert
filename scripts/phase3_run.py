#!/usr/bin/env python3
"""
Phase 3 driver (EXPERIMENT_SPEC.md section 3, Phase 3): the four-bug
"flight recorder" study at SoC scale S3. One row per run in
results/exp2_bug_detection.csv.

  control       fault-free model, GPU monitors with the CPU reference running
                alongside, the design's own assertions on. Must finish with
                PASSED, no monitor failure and no GPU/CPU mismatch.
  T1            fault N compiled in; GPU monitors over the zero-copy ring; on a
                trigger the hook writes the [-32768, +8192]-cycle window,
                zstd-compressed on background-QoS threads, and ends the run.
  C2            the same fault in a model that also writes a full VCD; the same
                monitors evaluated by the CPU reference on the simulator
                thread. The VCD is measured and deleted.
  assert_probe  T1 with the design's own assertions left on, to record whether
                they would have ended the run before the monitors (not timed).

Runs go one at a time: sync, cooldown, sync, launch. T1 is run in blocks, each
holding the four bugs in a random order (fixed seed). The driver appends a row
as each run finishes and skips runs already recorded, so it can be resumed.

Prerequisite: scripts/phase3_build.sh
"""

import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VORTEX_HOME = os.environ.get("VORTEX_HOME", os.path.join(os.path.dirname(REPO), "vortex"))
RAW = os.path.join(REPO, "results", "raw", "phase3")
OUT = os.path.join(REPO, "results", "exp2_bug_detection.csv")
SCALE = "S3_16core_L2_L3"
WORKLOAD = "uma_stress"
WORKLOAD_N = 1000            # ~4.4M cycles fault-free; faults arm at cycle 2,000,000
MAX_CYCLES = 5000000         # a fault run that never triggers ends here
RING_CHUNKS = 6              # 5 full chunks behind the one being written: > 32768 + 8192 + detection lag
MIN_FREE_GB = 320            # a C2 run writes 280-295 GB of VCD
RUN_TIMEOUT_S = 3 * 3600
SEED = 20261214

BUGS = {1: "BUG1_mem_xbar_credit", 2: "BUG2_l2_mshr_stale_tag", 3: "BUG3_gbar_early_release",
        4: "BUG4_warp_sched_livelock"}

COLUMNS = [
    "run_id", "arm", "bug", "replicate", "order", "status", "exit_code", "wall_s", "cycles",
    "triggered", "trigger_cycle", "rule", "cluster", "core", "port", "code", "aux",
    "bug_cands", "bug_fires", "bug_fire_cycle", "bug_site_cluster", "bug_site_core", "bug_info",
    "detect_s", "detect_cycles", "seen_s", "window_done_s", "window_first", "window_rows", "window_copy_ms",
    "window_raw_bytes", "window_file_bytes", "window_compress_ms", "window_error", "vcd_bytes",
    "monitors", "monitors_failed", "shadow_monitor_mismatches", "gpu_error",
    "ring_pack_ms", "gpu_kernel_ms", "cpu_ref_ms", "cpu_user_ms", "cpu_sys_ms", "peak_rss_mb",
    "loadavg_1m", "started_at",
]


def plan(blocks):
    runs = [("control", 0, r) for r in (1, 2)]
    rng = random.Random(SEED)
    for b in range(1, blocks + 1):
        order = list(BUGS)
        rng.shuffle(order)
        runs += [("T1", n, b) for n in order]
    runs += [("assert_probe", n, 1) for n in BUGS]
    order = list(BUGS)
    rng.shuffle(order)
    runs += [("C2", n, 1) for n in order]
    return runs


def launch(arm, bug, rep, run_id):
    tree = {"control": "p3.uma", "T1": "p3b%d.uma" % bug, "assert_probe": "p3b%d.uma" % bug,
            "C2": "p3b%d.vcd" % bug}[arm]
    build = os.path.join(VORTEX_HOME, "build-uma", "%s.%s" % (SCALE, tree))
    cwd = os.path.join(build, "tests", "regression", WORKLOAD)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UMA_")}
    env["DYLD_LIBRARY_PATH"] = os.path.join(build, "sw", "runtime")
    env["VORTEX_DRIVER"] = "rtlsim"
    env.update({"UMA_MONITORS": "1", "UMA_CHUNKS": str(RING_CHUNKS), "UMA_MAX_CYCLES": str(MAX_CYCLES)})
    window = vcd = None
    if arm == "control":
        env.update({"UMA_MODE": "gpu", "UMA_SHADOW": "1"})
    elif arm == "C2":
        os.makedirs(os.path.join(RAW, "tmp"), exist_ok=True)
        free_gb = shutil.disk_usage(RAW).free / 1e9
        if free_gb < MIN_FREE_GB:
            raise SystemExit("only %.0f GB free under %s; not starting a VCD run" % (free_gb, RAW))
        vcd = os.path.join(RAW, "tmp", "trace.vcd")
        if os.path.exists(vcd):
            os.remove(vcd)
        env.update({"UMA_MODE": "cpu", "UMA_RTL_ASSERT_OFF": "1", "VCD_FILE": vcd})
    else:
        os.makedirs(os.path.join(RAW, "windows"), exist_ok=True)
        window = os.path.join(RAW, "windows", run_id + ".umawin")
        if os.path.exists(window):
            os.remove(window)
        env.update({"UMA_MODE": "gpu", "UMA_WINDOW": window})
        if arm == "T1":
            env["UMA_RTL_ASSERT_OFF"] = "1"

    row = {"loadavg_1m": "%.2f" % os.getloadavg()[0], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    log_path = os.path.join(RAW, "logs", run_id + ".log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    timed_out = []
    with open(log_path, "w") as log:
        t0 = time.monotonic_ns()
        proc = subprocess.Popen(["./" + WORKLOAD, "-n%d" % WORKLOAD_N], cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
        timer = threading.Timer(RUN_TIMEOUT_S, lambda: (timed_out.append(1), proc.kill()))
        timer.start()
        _, rc, ru = os.wait4(proc.pid, 0)
        wall_ns = time.monotonic_ns() - t0
        timer.cancel()
        proc.returncode = rc
    text = open(log_path, errors="replace").read()
    code = os.waitstatus_to_exitcode(rc)

    def fields(prefix):
        m = re.search(r"^%s: (.*)$" % prefix, text, re.M)
        return dict(kv.split("=", 1) for kv in m.group(1).split()) if m else {}

    trig, uma = fields("UMA_TRIGGER"), fields("UMA")
    row.update({k: trig[k] for k in COLUMNS if k in trig})
    row.update({k: uma[k] for k in ("cycles", "gpu_error", "ring_pack_ms", "gpu_kernel_ms", "cpu_ref_ms") if k in uma})
    passed = re.search(r"^PASSED!", text, re.M) is not None
    if timed_out:
        status = "TIMEOUT"
    elif code != 0:
        # The design's own assertion stopping the model shows up here.
        status = "ABORTED"
    elif trig.get("triggered") == "1":
        status = "TRIGGERED"
    elif passed:
        status = "PASSED"
    else:
        status = "NO_TRIGGER"
    row.update({"status": status, "exit_code": code, "wall_s": "%.3f" % (wall_ns / 1e9),
                "cpu_user_ms": "%.0f" % (ru.ru_utime * 1e3), "cpu_sys_ms": "%.0f" % (ru.ru_stime * 1e3),
                "peak_rss_mb": "%.1f" % (ru.ru_maxrss / 1048576.0)})
    if vcd:
        row["vcd_bytes"] = os.path.getsize(vcd) if os.path.exists(vcd) else 0
        if os.path.exists(vcd):
            os.remove(vcd)
    # Keep one recorded window per bug for inspection; the sizes are in the row.
    if window and os.path.exists(window) and not (arm == "T1" and rep == 1):
        os.remove(window)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=5, help="T1 replicates per bug")
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--only", help="comma-separated arms to run")
    args = ap.parse_args()

    done = set()
    if os.path.exists(OUT):
        done = {r["run_id"] for r in csv.DictReader(open(OUT))}
    else:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", newline="") as f:
            csv.DictWriter(f, COLUMNS).writeheader()
    subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])

    runs = plan(args.blocks)
    for order, (arm, bug, rep) in enumerate(runs, 1):
        run_id = "%s_b%d_r%d" % (arm, bug, rep)
        if run_id in done or (args.only and arm not in args.only.split(",")):
            continue
        subprocess.run(["sync"])
        time.sleep(args.cooldown)
        subprocess.run(["sync"])
        row = launch(arm, bug, rep, run_id)
        row.update({"run_id": run_id, "arm": arm, "bug": BUGS.get(bug, "none"), "replicate": rep, "order": order})
        with open(OUT, "a", newline="") as f:
            csv.DictWriter(f, COLUMNS, extrasaction="ignore").writerow(row)
        print("[%s] %-20s %-10s wall=%ss trigger=%s rule=%s detect=%ss" % (
            time.strftime("%H:%M:%S"), run_id, row["status"], row["wall_s"], row.get("trigger_cycle", "-"),
            row.get("rule", "-"), row.get("detect_s", "-")), flush=True)


if __name__ == "__main__":
    main()
