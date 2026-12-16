#!/usr/bin/env python3
"""Rows for an arbitrary Verilated design: every scalar or packed state member of the root class whose
name starts with a prefix. rows.py <root.h> <prefix> <out dir> [max bits per member]
Writes rows.h (rows_pack) and signals.csv (bit position in the row, width, name)."""
import csv, re, sys
root, prefix, out = sys.argv[1:4]; maxbits = int(sys.argv[4]) if len(sys.argv) > 4 else 1 << 30
text = open(root).read(); cls = re.search(r"class\s+(?:alignas\([^)]*\)\s+)?(\w+___024root)\b", text)[1]
M = re.compile(r"^\s*(?:::)?(CData|SData|IData|QData|VlWide<(\d+)>)/\*(\d+):(\d+)\*/\s+(\w+);\s*$")
size = {"CData": 1, "SData": 2, "IData": 4, "QData": 8}; members = []
for l in text.splitlines():
    m = M.match(l)
    if not m or not m[5].startswith(prefix) or "__V" in m[5]: continue
    b = int(m[3]) - int(m[4]) + 1
    if b <= maxbits: members.append((4 * int(m[2]) if m[2] else size[m[1]], b, m[5]))
pos, rows, runs = 0, [], []
for s in (8, 4, 2, 1):       # aligned members first, so the row needs no padding
    for z, b, n in members:
        if (z if z in (1, 2, 8) else 4) == s or (z > 8 and s == 4): rows.append((8 * pos, b, n)); runs.append((pos, z, n)); pos += z
seen = set(); rows = [r for r in rows if not (r[2] in seen or seen.add(r[2]))]
words = (pos + 3) // 4
with open(out + "/signals.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["pos", "bits", "signal"]); w.writerows(rows)
with open(out + "/rows.h", "w") as f:
    f.write(f'#pragma once\n#include <cstring>\n#include <cstdint>\n#define ROW_WORDS {words}\nstatic inline void rows_pack(const {cls}* r, uint32_t* d) {{\n  char* o = (char*)d; d[ROW_WORDS - 1] = 0;\n')
    for p, z, n in runs: f.write(f"  std::memcpy(o + {p}, &r->{n}, {z});\n")
    f.write("}\n")
print(f"{len(rows)} signals, {sum(r[1] for r in rows)} bits, {words} words per row")
