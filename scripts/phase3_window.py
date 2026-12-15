#!/usr/bin/env python3
"""
Read a flight-recorder window written by uma_dump_window (Phase 3).

  phase3_window.py <file.umawin>
      print the header and check that the zstd frames decompress to the size
      the header gives
  phase3_window.py <file.umawin> --probes <uma_probes.h> --bus <cluster> <port> [--last N]
      replay the read requests and responses seen on one port of a cache's core
      side (cluster -1 = the last-level cache) and mark each response whose tag
      no outstanding read carries. --probes is the header generated for the
      model that wrote the window; it maps the uma_tap_* signals to row words.

Needs the zstd command-line tool.
"""

import argparse
import re
import struct
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--probes")
    ap.add_argument("--bus", nargs=2, type=int, metavar=("CLUSTER", "PORT"))
    ap.add_argument("--last", type=int, default=12, help="events to print before the trigger")
    args = ap.parse_args()

    head = open(args.window, "rb").read(64)
    magic, words, rows, first, trig, mon, code, aux, frames, raw_bytes = struct.unpack("<8sIIQQIIIIQ", head[:56])
    if magic != b"UMAWIN01":
        sys.exit("not a UMAWIN01 file")
    raw = subprocess.run("tail -c +65 '%s' | zstd -dc" % args.window, shell=True, capture_output=True, check=True).stdout
    ok = len(raw) == raw_bytes == rows * words * 4
    print("words=%d rows=%d cycles=[%d, %d] trigger_cycle=%d monitor=%d code=%d aux=0x%x frames=%d raw_bytes=%d %s"
          % (words, rows, first, first + rows - 1, trig, mon, code, aux, frames, raw_bytes,
             "decompressed OK" if ok else "SIZE MISMATCH (%d bytes)" % len(raw)))
    if not ok:
        return 1
    if not args.bus:
        return 0

    cluster, port = args.bus
    taps = re.findall(r'\{"(uma_tap_bus_\w+)", "([^"]*)", (-?\d+), -?\d+, -?\d+, (\d+), \d+\}', open(args.probes).read())
    word = {name: int(w) for name, _path, c, w in taps if int(c) == cluster}
    a = memoryview(raw).cast("I")
    pending, events = {}, []
    for g in range(min(rows, trig - first + 1)):
        r = a[g * words:(g + 1) * words]
        if (r[word["uma_tap_bus_rsp"] + port // 32] >> (port % 32)) & 1:
            t = r[word["uma_tap_bus_rsp_tag"] + port]
            known = pending.get(t, 0) > 0
            if known:
                pending[t] -= 1
            events.append("%d  rsp tag=0x%x%s" % (first + g, t, "" if known else "   <-- no outstanding read has this tag"))
        if (r[word["uma_tap_bus_req"] + port // 32] >> (port % 32)) & 1:
            t = r[word["uma_tap_bus_req_tag"] + port]
            pending[t] = pending.get(t, 0) + 1
            events.append("%d  req tag=0x%x" % (first + g, t))
    print("\n".join(events[-args.last:]))
    print("outstanding at the trigger: %s" % (", ".join("0x%x x%d" % (t, n) for t, n in sorted(pending.items()) if n) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
