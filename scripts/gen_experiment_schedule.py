#!/usr/bin/env python3
"""
Generates reproducible Randomized Complete Block Design (RCBD) execution schedules
for the Apple M4 UMA Large-SoC RTL Verification experiments (EXPERIMENT_SPEC.md).

Why RCBD blocking?
- Prevents M4 thermal drift and macOS SSD SLC write-cache throttling (during VCD runs)
  from confounding treatment comparisons.
- Every block contains exactly one replicate of every factor combination in a
  seeded pseudo-random permutation, separated by explicit thermal cooldowns.
"""

import csv
import os
import random
from collections import Counter

SEED = 20261212
NUM_BLOCKS = 5
COOLDOWN_SEC = 20

SOC_SCALES = [
    ("S1_1core", "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1"),
    ("S2_4core_L2", "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE"),
    ("S3_16core_L2_L3", "-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"),
]

ARMS = [
    "C0_bare_verilator",
    "C1_cpu_saif_toggle",
    "C2_cpu_vcd_sva",
    "C3_gpu_explicit_copy_ablation",
    "T1_m4_uma_zerocopy",
]

WORKLOADS = ["W1_sgemm", "W2_sort", "W3_vecadd"]

SVA_RULE_COUNTS = [0, 64, 512, 4096, 16384, 32768]
SVA_SWEEP_ARMS = [
    "C2_cpu_sva_loop",
    "C3_gpu_explicit_copy_ablation",
    "T1_m4_uma_zerocopy",
]


def generate_exp1a_schedule(out_path: str, rng: random.Random) -> int:
    rows = []
    global_run_id = 1
    for workload in WORKLOADS:
        for block_id in range(1, NUM_BLOCKS + 1):
            cells = [(s_name, s_cfg, arm) for (s_name, s_cfg) in SOC_SCALES for arm in ARMS]
            rng.shuffle(cells)
            for slot_in_block, (s_name, s_cfg, arm) in enumerate(cells, start=1):
                rows.append({
                    "run_id": global_run_id,
                    "workload": workload,
                    "block_id": block_id,
                    "slot_in_block": slot_in_block,
                    "soc_scale": s_name,
                    "vortex_configs": s_cfg,
                    "verification_arm": arm,
                    "is_warmup": 0,
                    "cooldown_before_sec": COOLDOWN_SEC,
                    "seed": SEED,
                })
                global_run_id += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Sanity-check exact block balance
    counts = Counter((r["workload"], r["soc_scale"], r["verification_arm"]) for r in rows)
    assert all(c == NUM_BLOCKS for c in counts.values()), "Imbalanced RCBD schedule!"
    return len(rows)


def generate_hook_off_control(out_path: str) -> int:
    """
    Extra control for Exp 1A (README section 5, open point 2): the hook-enabled
    binary with capture off, once per (workload, block, scale). It is placed after
    a seeded random slot of the main schedule. It draws from its own generator so
    the two schedules above stay exactly as first generated.
    """
    rng = random.Random(f"{SEED}-hook-off-control")
    rows = []
    run_id = 1
    for workload in WORKLOADS:
        for block_id in range(1, NUM_BLOCKS + 1):
            for s_name, s_cfg in SOC_SCALES:
                rows.append({
                    "run_id": f"H{run_id}",
                    "workload": workload,
                    "block_id": block_id,
                    "insert_after_slot": rng.randint(0, len(SOC_SCALES) * len(ARMS)),
                    "soc_scale": s_name,
                    "vortex_configs": s_cfg,
                    "verification_arm": "C0h_hook_off",
                    "cooldown_before_sec": COOLDOWN_SEC,
                    "seed": SEED,
                })
                run_id += 1
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def generate_exp1b_sva_sweep(out_path: str, rng: random.Random) -> int:
    rows = []
    global_run_id = 1
    for block_id in range(1, NUM_BLOCKS + 1):
        cells = [(arm, rules) for arm in SVA_SWEEP_ARMS for rules in SVA_RULE_COUNTS]
        rng.shuffle(cells)
        for slot_in_block, (arm, rules) in enumerate(cells, start=1):
            rows.append({
                "run_id": global_run_id,
                "workload": "W1_sgemm",
                "soc_scale": "S3_16core_L2_L3",
                "block_id": block_id,
                "slot_in_block": slot_in_block,
                "verification_arm": arm,
                "active_sva_rules": rules,
                "cooldown_before_sec": COOLDOWN_SEC,
                "seed": SEED,
            })
            global_run_id += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter((r["verification_arm"], r["active_sva_rules"]) for r in rows)
    assert all(c == NUM_BLOCKS for c in counts.values()), "Imbalanced SVA sweep schedule!"
    return len(rows)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(SEED)
    p1 = os.path.join(base_dir, "schedules", "rcbd_run_schedule.csv")
    p2 = os.path.join(base_dir, "schedules", "rcbd_sva_sweep_schedule.csv")
    n1 = generate_exp1a_schedule(p1, rng)
    n2 = generate_exp1b_sva_sweep(p2, rng)
    print(f"[OK] Generated {n1} balanced RCBD runs -> {p1}")
    print(f"[OK] Generated {n2} balanced SVA-sweep RCBD runs -> {p2}")
    p3 = os.path.join(base_dir, "schedules", "rcbd_hook_off_control.csv")
    n3 = generate_hook_off_control(p3)
    print(f"[OK] Generated {n3} hook-off control runs -> {p3}")
