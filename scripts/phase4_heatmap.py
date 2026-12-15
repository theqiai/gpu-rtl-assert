#!/usr/bin/env python3
"""
Phase 4: turn the per-epoch heat matrices of phase4_run.py heat into the
deliverables of Experiment 3.

  results/exp3_heatmap.csv   one row per (workload, epoch, unit): toggle density
                             and the stall ratios
  assets/exp3_heatmap.svg    the spatio-temporal heatmap: X = cycle epoch
                             (sgemm, then sort), Y = SoC unit, one panel per
                             quantity, each with its own one-hue scale

Definitions, per unit and epoch of `cycles` cycles:
  toggle_density    toggles / (captured bits of the unit * cycles): the fraction
                    of the unit's captured bits that change in a cycle
  warp_stall_ratio  cycles an active warp spent stalled / active warp-cycles
                    (the scheduler's stalled_warps: waiting for an instruction
                    it issued to resolve, or held at a barrier)
  ibuf_full_ratio   cycles an active warp's issue buffer was full / active warp-cycles
  bank_stall_ratio  cache-bank pipeline-stall cycles / (banks * cycles): for a
                    core its L1 instruction and data cache banks, for L2 and L3
                    their own banks
Standard library only.
"""

import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAT = os.path.join(REPO, "results", "raw", "phase4", "heat")
WORKLOADS = [("W1_sgemm", "sgemm"), ("W2_sort", "sort")]
RAMP = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # one hue, light -> dark
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"


def load(workload):
    units = list(csv.DictReader(open(os.path.join(HEAT, workload + ".heat_units.csv"))))
    rows = []
    for r in csv.DictReader(open(os.path.join(HEAT, workload + ".heat.csv"))):
        n = int(r["cycles"])
        for u in units:
            name = u["name"]
            bits, warps, banks = int(u["toggle_bits"]), int(u["warps"]), int(u["cache_banks"])
            active = int(r["warp_active:" + name])
            rows.append({
                "workload": workload, "epoch": int(r["epoch"]), "first_cycle": int(r["first_cycle"]), "cycles": n,
                "unit": name, "toggle_bits": bits, "toggles": int(r["toggles:" + name]),
                "toggle_density": int(r["toggles:" + name]) / (bits * n) if bits else None,
                "active_warp_cycles": active if warps else None,
                "warp_stall_ratio": int(r["warp_stalled:" + name]) / active if warps and active else None,
                "ibuf_full_ratio": int(r["ibuf_full:" + name]) / active if warps and active else None,
                "bank_stall_ratio": int(r["bank_stall:" + name]) / (banks * n) if banks else None,
            })
    return [u["name"] for u in units], rows


def color(t):
    t = min(max(t, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(t), len(RAMP) - 2)
    a, b, f = RAMP[i], RAMP[i + 1], t - i
    return "#" + "".join("%02x" % round(int(a[k:k + 2], 16) * (1 - f) + int(b[k:k + 2], 16) * f) for k in (1, 3, 5))


def fmt(v, pct):
    return ("%.0f%%" % (100 * v)) if pct else ("%.3f" % v)


def svg(units, data, path):
    panels = [("toggle_density", "Switching activity: fraction of a unit's captured bits that toggle per cycle", False),
              ("warp_stall_ratio", "Warp stall ratio: share of active warp-cycles spent stalled (cores)", True),
              ("ibuf_full_ratio", "Issue-buffer backpressure: share of active warp-cycles with the warp's issue buffer full (cores)", True),
              ("bank_stall_ratio", "Cache backpressure: share of cache-bank cycles with the bank pipeline stalled", True)]
    epochs = [(w, label, max(r["epoch"] for r in data if r["workload"] == w) + 1) for w, label in WORKLOADS]
    total = sum(n for _, _, n in epochs)
    cw, ch, gap = 3, 11, 10                       # cell size, gap between the two workloads
    left, top, legend_w = 62, 46, 150
    plot_w = total * cw + gap * (len(epochs) - 1)
    width = left + plot_w + legend_w
    out = []
    y0 = 8
    cell = {(r["workload"], r["epoch"], r["unit"]): r for r in data}
    for key, title, pct in panels:
        rows_u = [u for u in units if any(cell[(w, 0, u)][key] is not None for w, _, _ in epochs)]
        vals = [r[key] for r in data if r[key] is not None]
        vmax = max(vals) if vals and max(vals) > 0 else 1.0
        out.append('<text x="%d" y="%d" font-size="13" font-weight="600" fill="%s">%s</text>' % (left, y0 + 14, INK, title))
        py = y0 + top - 14
        x = left
        for w, label, n in epochs:
            out.append('<text x="%d" y="%d" font-size="11" fill="%s">%s, %d epochs of 1,024 cycles</text>' % (x, py - 5, MUTED, label, n))
            for yi, u in enumerate(rows_u):
                for e in range(n):
                    v = cell[(w, e, u)][key]
                    if v is None:
                        continue
                    out.append('<rect x="%d" y="%d" width="%d" height="%d" fill="%s"/>' % (
                        x + e * cw, py + yi * ch, cw, ch - 1, color(v / vmax)))
            # Epoch axis: a tick every 32 epochs.
            for e in range(0, n, 32):
                out.append('<text x="%d" y="%d" font-size="9" fill="%s">%d</text>' % (x + e * cw, py + len(rows_u) * ch + 10, MUTED, e))
            x += n * cw + gap
        for yi, u in enumerate(rows_u):
            out.append('<text x="%d" y="%d" font-size="10" text-anchor="end" fill="%s">%s</text>' % (left - 6, py + yi * ch + 8, INK, u))
        # Scale: the ramp with its end values.
        lx, steps = left + plot_w + 24, 60
        for i in range(steps):
            out.append('<rect x="%.1f" y="%d" width="2" height="10" fill="%s"/>' % (lx + i * 1.5, py, color(i / (steps - 1))))
        out.append('<text x="%d" y="%d" font-size="10" fill="%s">0</text>' % (lx, py + 22, MUTED))
        out.append('<text x="%d" y="%d" font-size="10" text-anchor="end" fill="%s">%s</text>' % (lx + 90, py + 22, MUTED, fmt(vmax, pct)))
        out.append('<text x="%d" y="%d" font-size="10" fill="%s">epoch →</text>' % (left + plot_w - 40, py + len(rows_u) * ch + 22, MUTED))
        y0 = py + len(rows_u) * ch + 34
    head = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" '
            'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
            'aria-label="Per-epoch switching activity and stall ratios of every SoC unit, sgemm then sort">'
            '<rect width="100%%" height="100%%" fill="#ffffff"/>' % (width, y0, width, y0))
    with open(path, "w") as f:
        f.write(head + "".join(out) + "</svg>\n")


def main():
    data, units = [], None
    for w, _ in WORKLOADS:
        units, rows = load(w)
        data.extend(rows)
    cols = ["workload", "epoch", "first_cycle", "cycles", "unit", "toggle_bits", "toggles", "toggle_density",
            "active_warp_cycles", "warp_stall_ratio", "ibuf_full_ratio", "bank_stall_ratio"]
    out = os.path.join(REPO, "results", "exp3_heatmap.csv")
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for r in data:
            wr.writerow(["" if r[c] is None else ("%.6f" % r[c] if isinstance(r[c], float) else r[c]) for c in cols])
    svg_path = os.path.join(REPO, "assets", "exp3_heatmap.svg")
    svg(units, data, svg_path)
    print("%d rows -> %s\n%s" % (len(data), os.path.relpath(out, REPO), os.path.relpath(svg_path, REPO)))
    # Run-level summary per workload and unit kind.
    for w, label in WORKLOADS:
        for kind in ("core", "L2", "L3"):
            rs = [r for r in data if r["workload"] == w and r["unit"].startswith(kind)]
            tog = sum(r["toggles"] for r in rs) / sum(r["toggle_bits"] * r["cycles"] for r in rs)
            def mean(k):
                v = [r[k] for r in rs if r[k] is not None]
                return "%.3f" % (sum(v) / len(v)) if v else "-"
            print("%-6s %-4s toggle_density=%.4f warp_stall=%s ibuf_full=%s bank_stall=%s (epoch means)" % (
                label, kind, tog, mean("warp_stall_ratio"), mean("ibuf_full_ratio"), mean("bank_stall_ratio")))


if __name__ == "__main__":
    sys.exit(main())
