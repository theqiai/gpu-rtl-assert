#!/usr/bin/env python3
"""
Generate the per-cycle probe set for UMA-VerifyPipe from a Verilated model.

Verilator keeps the design state it did not optimise away as data members of
the root class (Vrtlsim_shim___024root.h). This script selects a budget of
those members and emits uma_probes.h, whose uma_probe_pack() copies them into
one row of the ring. Nothing is added to the RTL and no signal is forced
public, so the model that is simulated is the model Arm C0 simulates.

The row is a packed image of the selected members, not one signal per word:
members that sit next to each other in the root class are copied with a single
memcpy and keep their native size, so a 32-bit word of the row holds up to
four 1-bit or 8-bit signals. That is what makes the capture cheap: the cost
per cycle is that of copying the row, not of a load and a store per signal.

Selection, given a budget of --words 32-bit words (4 * words bytes):
  * Members are grouped into spans: consecutive declarations of the same kind
    (8, 16, 32, 64 bits, wide) inside one anonymous struct of the root class
    and belonging to the same unit (one core, one cluster's shared logic, or
    the top level). A span is contiguous in memory.
  * Kinds are taken narrowest first, because the narrow members are the
    control state (valid, ready, stall, state machines) and the wide ones are
    data buses. A kind that fits is taken whole.
  * The kind that does not fit is shared round-robin across units, so a
    16-core design is probed in every core rather than exhaustively in a few.
Verilator's own temporaries (__V...) are copied when they sit inside a span
but are not listed as fields, so no rule is generated over them.

The layout the copies rely on is asserted at compile time: every span carries
a static_assert that its first and last member are exactly as far apart as the
members between them require.

Taps (Phase 3). The paragraph above holds for the throughput experiments. The
bug study needs a handful of named signals that a budgeted selection cannot
promise to include, and some that live inside SystemVerilog interfaces, which
Verilator does not keep in the root class. The Vortex patch for that study adds
them as registers named uma_tap_* (compiled in with -DUMA_TAPS). Every root
member with such a name is always captured, in its own 4-byte-aligned slot at
the end of the row, and listed by name in uma_taps[] so the hook can build
monitors over it. A model without taps gets an empty table and the same row
as before.

Heat units and statistics (Phase 4). Every field is also assigned to one unit
of the SoC for the per-epoch activity matrix: a core together with its socket's
L1 caches, a cluster's L2 cache, the L3 cache, or "other" (cluster and top-level
glue). uma_field_unit[] and uma_unit_names[] carry that. With UMA_PROBE_STATS=1
in the environment, the root members named in STATS (the scheduler's warp masks
and every cache bank's pipeline stall) are additionally always captured, packed
after the budgeted fields, and listed in uma_stats[]. They are members the
model has anyway: nothing is added to the RTL. Without the variable the row is
exactly what it was before.

Fault sites (rule-mining study). The Vortex patch for that study gives every
pipeline register a mask named uma_seu_mask (compiled in with -DUMA_SEU): bits
set in it for one clock cycle invert those bits of the register at the next
edge. Every such root member is listed in uma_fault_sites[] (byte offset in the
root class and width) and in <out minus .h>.faults.csv, and is left out of the
captured fields.

Wide capture (multi-bit rule study). The budgeted row above ends up holding
only the 1..8-bit members, so a rule can never see a data payload. With
UMA_PROBE_WIDE=1 the row is extended beyond --words: every design-state member
not already captured that is pipeline-register state (inside a g_pipe block,
which is where the fault sites are) or belongs to a socket (a core, its L1
caches and local memory) is appended, whatever its width. The first --words
words are exactly the row generated without the variable, so rules written for
that row keep their meaning. <out minus .h>.members.csv lists every captured
member whole: its bit offset in the row, width, kind, heat unit and name.

Outputs: <out>               the C++ header
         <out minus .h>.csv  word, shift, width, kind, unit and name per field
"""

import argparse
import collections
import os
import re
import sys

MEMBER = re.compile(
    r"^\s*(?:::)?(CData|SData|IData|QData|VlWide<(\d+)>)/\*(\d+):(\d+)\*/\s+(\w+);\s*$")
IGNORABLE = re.compile(r"^\s*(//.*)?$")

CORE = re.compile(r"g_clusters__BRA__(\d+)__KET__.*?g_sockets__BRA__(\d+)__KET__.*?g_cores__BRA__(\d+)__KET__")
SOCKET = re.compile(r"g_clusters__BRA__(\d+)__KET__.*?g_sockets__BRA__(\d+)__KET__")
CLUSTER = re.compile(r"g_clusters__BRA__(\d+)__KET__")

KINDS = ["CData", "SData", "IData", "QData", "wide"]   # selection priority
ALIGN = {"CData": 1, "SData": 2, "IData": 4, "QData": 8, "wide": 4}

Member = collections.namedtuple("Member", "name kind size bits live unit")


def unit_of(name):
    m = CORE.search(name)
    if m:
        return "core c%s.s%s.k%s" % m.groups()
    m = SOCKET.search(name)
    if m:
        return "socket c%s.s%s" % m.groups()
    m = CLUSTER.search(name)
    if m:
        return "cluster c%s" % m.group(1)
    return "top"


# Statistic signals pinned into the row with UMA_PROBE_STATS=1: (name, pattern).
STATS = [
    ("warp_active",  re.compile(r"__DOT__scheduler__DOT__active_warps$")),
    ("warp_stalled", re.compile(r"__DOT__scheduler__DOT__stalled_warps$")),
    ("ibuf_full",    re.compile(r"__DOT__scheduler__DOT__ibuf_full$")),
    ("bank_stall",   re.compile(r"__DOT__bank__DOT__pipe_stall$")),
]


def heat_unit_key(name):
    """Sort key and label of the heat unit a signal belongs to."""
    m = SOCKET.search(name)
    if m:
        c = CORE.search(name)
        return (0, int(m.group(1)), int(m.group(2)), int(c.group(3)) if c else -1)
    m = CLUSTER.search(name)
    if m and "__DOT__l2cache__DOT__" in name:
        return (1, int(m.group(1)), 0, 0)
    if not m and "__DOT__l3cache__DOT__" in name:
        return (2, 0, 0, 0)
    return (3, 0, 0, 0)


def heat_units(names):
    """Unit index per name, and the unit labels. Cores are numbered
    cluster-major, as CORE_ID is in the RTL. Signals of a socket outside its
    cores (the L1 caches) go to the socket's core when it has only one, and to
    a unit of their own otherwise."""
    keys = [heat_unit_key(n) for n in names]
    cores = sorted(set(k for k in keys if k[0] == 0 and k[3] >= 0))
    per_socket = collections.Counter((k[1], k[2]) for k in cores)
    fixed = []
    for k in keys:
        if k[0] == 0 and k[3] < 0 and per_socket.get((k[1], k[2]), 0) == 1:
            k = next(c for c in cores if c[1:3] == k[1:3])
        fixed.append(k)
    order = sorted(set(fixed))
    labels = []
    for k in order:
        if k[0] == 0 and k[3] >= 0:
            labels.append("core %d" % cores.index(k))
        elif k[0] == 0:
            labels.append("L1 c%d.s%d" % (k[1], k[2]))
        elif k[0] == 1:
            labels.append("L2 %d" % k[1])
        else:
            labels.append("L3" if k[0] == 2 else "other")
    index = {k: i for i, k in enumerate(order)}
    return [index[k] for k in fixed], labels


def is_design_state(name):
    # Verilator's own temporaries, not design state.
    leaf = name.rsplit("__DOT__", 1)[-1]
    return not (name.startswith("__V") or "__V" in leaf or leaf == "uma_seu_mask")


def parse_spans(text):
    """Spans of consecutive same-kind, same-unit members, in declaration order."""
    spans = []
    cur = []

    def close():
        nonlocal cur
        # A span has to begin and end on design state.
        while cur and not cur[0].live:
            cur = cur[1:]
        while cur and not cur[-1].live:
            cur = cur[:-1]
        if cur:
            spans.append(cur)
        cur = []

    for line in text.splitlines():
        m = MEMBER.match(line)
        if not m:
            # Anything that is not a plain member (struct braces, ports, arrays,
            # other types) may be followed by padding: end the span there.
            if not IGNORABLE.match(line):
                close()
            continue
        ctype, wide_n, msb, lsb, name = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)
        if name.endswith("__DOT__uma_seu_mask"):
            close()   # never copied into the row
            continue
        kind = "wide" if wide_n else ctype
        size = 4 * int(wide_n) if wide_n else {"CData": 1, "SData": 2, "IData": 4, "QData": 8}[ctype]
        live = is_design_state(name)
        unit = unit_of(name)
        if cur and (cur[-1].kind != kind or (live and cur[-1].unit != unit)):
            close()
        if not cur and not live:
            continue
        # A temporary inherits the unit of the span it sits in.
        cur.append(Member(name, kind, size, msb - lsb + 1, live, cur[-1].unit if cur else unit))
    close()
    return spans


def span_bytes(span):
    return sum(m.size for m in span)


def select(spans, budget):
    """Spans to capture, as {span index: members taken}, within `budget` bytes."""
    chosen = {}
    left = budget
    for kind in KINDS:
        idx = [i for i, s in enumerate(spans) if s[0].kind == kind]
        if not idx:
            continue
        # Worst case, every span of this kind needs padding to its alignment.
        pad = ALIGN[kind] - 1
        need = sum(span_bytes(spans[i]) + pad for i in idx)
        if need <= left:
            for i in idx:
                chosen[i] = len(spans[i])
            left -= need
            continue
        # Does not fit: share what is left across units, a span at a time.
        queues = collections.OrderedDict()
        for i in idx:
            queues.setdefault(spans[i][0].unit, collections.deque()).append(i)
        progressed = True
        while progressed:
            progressed = False
            for q in queues.values():
                if not q:
                    continue
                i = q.popleft()
                take = 0
                size = pad
                for m in spans[i]:
                    if size + m.size > left:
                        break
                    size += m.size
                    take += 1
                # Do not end a cut span on a temporary.
                while take and not spans[i][take - 1].live:
                    take -= 1
                    size -= spans[i][take].size
                if take:
                    chosen[i] = take
                    left -= size
                progressed = progressed or bool(q) or bool(take)
        break   # wider kinds get nothing once one kind has been cut
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Vrtlsim_shim___024root.h")
    ap.add_argument("--words", type=int, required=True, help="row size in 32-bit words")
    ap.add_argument("--out", required=True, help="uma_probes.h to write")
    args = ap.parse_args()

    text = open(args.root).read()
    root_class = re.search(r"class\s+(?:alignas\([^)]*\)\s+)?(\w+___024root)\b", text).group(1)
    spans = parse_spans(text)

    # Taps: (path, leaf name, bytes, bits, cluster, socket, core), in declaration order.
    taps = []
    for line in text.splitlines():
        m = MEMBER.match(line)
        if not m:
            continue
        name = m.group(5)
        path, _, leaf = name.rpartition("__DOT__")
        if not leaf.startswith("uma_tap_"):
            continue
        size = 4 * int(m.group(2)) if m.group(2) else {"CData": 1, "SData": 2, "IData": 4, "QData": 8}[m.group(1)]
        core, sock, clus = CORE.search(name), SOCKET.search(name), CLUSTER.search(name)
        ids = (int(clus.group(1)) if clus else -1, int(sock.group(2)) if sock else -1,
               int(core.group(3)) if core else -1)
        taps.append((path, leaf, size, int(m.group(3)) - int(m.group(4)) + 1) + ids + (name,))
    tap_bytes = sum((t[2] + 3) // 4 * 4 for t in taps)

    # Statistic pins: (stat, member name, bytes, bits), in declaration order.
    pins = []
    if os.environ.get("UMA_PROBE_STATS", "0") not in ("", "0"):
        for line in text.splitlines():
            m = MEMBER.match(line)
            if not m or m.group(2) or not is_design_state(m.group(5)):
                continue
            for stat, pat in STATS:
                if pat.search(m.group(5)):
                    size = {"CData": 1, "SData": 2, "IData": 4, "QData": 8}[m.group(1)]
                    if size <= 4:
                        pins.append((stat, m.group(5), size, int(m.group(3)) - int(m.group(4)) + 1))
    pin_off = []
    o = 0
    for _stat, _name, size, _bits in pins:
        o = (o + size - 1) // size * size
        pin_off.append(o)
        o += size
    pin_bytes = (o + 3) // 4 * 4

    budget = 4 * args.words - tap_bytes - pin_bytes
    if budget <= 0:
        sys.exit("--words %d leaves no room beside %d bytes of taps and %d of statistics"
                 % (args.words, tap_bytes, pin_bytes))

    def layout(chosen):
        """Place the chosen spans in declaration order, so neighbours in the
        model stay neighbours in the row. Returns (copies, fields, bytes)."""
        copies = []      # (row byte offset, first member, last member, bytes)
        fields = []      # (word, shift, width, kind, unit, name)
        off = 0
        for i in sorted(chosen):
            span = spans[i][:chosen[i]]
            off = place(span, off, copies, fields, None)
        return copies, fields, off

    def place(span, off, copies, fields, members):
        align = ALIGN[span[0].kind]
        off = (off + align - 1) // align * align
        size = span_bytes(span)
        copies.append((off, span[0], span[-1], size))
        o = off
        for m in span:
            if m.live:
                for k in range(m.size // 4 if m.size > 4 else 1):
                    width = min(32, m.bits - 32 * k)
                    name = m.name if m.size <= 4 else "%s[%d]" % (m.name, k)
                    fields.append(((o + 4 * k) // 4, 8 * ((o + 4 * k) % 4), width, m.kind, m.unit, name))
            if m.live and members is not None:
                members.append((8 * o, m.bits, m.kind, m.name))
            o += m.size
        off += size
        return off

    # select() reserves worst-case alignment padding, so the first pass leaves
    # part of the row unused. Hand the unused bytes back until none are left.
    best = None
    target = budget
    for _ in range(16):
        chosen = select(spans, target)
        if not chosen:
            break
        copies, fields, off = layout(chosen)
        if off <= budget and (best is None or off > best[2]):
            best = (copies, fields, off)
        if off == budget:
            break
        step = budget - off if off < budget else -((off - budget + 1) // 2)
        if step == 0 or target + step <= 0:
            break
        target += step
    if best is None:
        sys.exit("no probe members found in %s" % args.root)
    copies, fields, off = best
    members = []
    # Member-level list of the budgeted row (same placement as layout()).
    _c, _f = [], []
    for (co, first, last, size) in copies:
        span = next(s for s in spans if s[0].name == first.name)
        k = next(j for j, m in enumerate(span) if m.name == last.name) + 1
        place(span[:k], co, _c, _f, members)
    assert _f == fields

    # Wide capture: runs of not-yet-captured members, appended after the row.
    total_words = args.words
    if os.environ.get("UMA_PROBE_WIDE", "0") not in ("", "0"):
        taken = {}
        for (co, first, last, size) in copies:
            for i, s in enumerate(spans):
                if s[0].name == first.name:
                    taken[i] = next(j for j, m in enumerate(s) if m.name == last.name) + 1
        wanted = lambda n: bool(SOCKET.search(n)) or "__DOT__g_pipe__DOT__" in n
        xoff = 4 * args.words
        for i, s in enumerate(spans):
            run = []
            for m in s[taken.get(i, 0):] + [None]:
                if m is not None and ((m.live and wanted(m.name)) or (not m.live and run)):
                    run.append(m)
                    continue
                while run and not run[-1].live:
                    run.pop()
                if run:
                    xoff = place(run, xoff, copies, fields, members)
                run = []
        total_words = (xoff + 3) // 4
        off += xoff - 4 * args.words

    with open(args.out, "w") as f:
        f.write("// Generated by uma-rtl-verify/scripts/gen_probes.py. Do not edit.\n")
        f.write("// %d-word row: %d bytes of model state in %d spans, %d fields, %d live bits.\n"
                % (total_words, off, len(copies), len(fields), sum(x[2] for x in fields)))
        f.write("#pragma once\n#include <cstddef>\n#include <cstdint>\n#include <cstring>\n")
        f.write('#include "uma_verify_pipe.h"\n#include "%s.h"\n\n' % root_class)
        f.write("#define UMA_PROBE_WORDS %d\n#define UMA_PROBE_FIELDS %d\n\n" % (total_words, len(fields)))
        f.write("// {word, shift, width}: one signal, or one 32-bit slice of a wide one.\n")
        f.write("static const uma_field_t uma_probe_fields[UMA_PROBE_FIELDS] = {\n")
        for i in range(0, len(fields), 8):
            f.write("  " + "".join("{%d,%d,%d}," % x[:3] for x in fields[i:i + 8]) + "\n")
        f.write("};\n\n")
        f.write("#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Winvalid-offsetof\"\n")
        f.write("#define UMA_SPAN(first, last, bytes) \\\n"
                "  static_assert(offsetof(%s, last) + sizeof(%s::last) - offsetof(%s, first) == bytes, \\\n"
                "                \"probe span is not contiguous in the model\")\n" % ((root_class,) * 3))
        for _o, first, last, size in copies:
            f.write("UMA_SPAN(%s, %s, %d);\n" % (first.name, last.name, size))
        f.write("#undef UMA_SPAN\n\n")
        f.write("static inline void uma_probe_pack(const %s* r, uint32_t* d) {\n" % root_class)
        f.write("  const char* src = reinterpret_cast<const char*>(r);\n")
        f.write("  char* dst = reinterpret_cast<char*>(d);\n")
        for o, first, _last, size in copies:
            f.write("  std::memcpy(dst + %d, src + offsetof(%s, %s), %d);\n" % (o, root_class, first.name, size))
        for (stat, name, size, bits), po in zip(pins, pin_off):
            f.write("  std::memcpy(dst + %d, src + offsetof(%s, %s), %d);\n" % (budget + po, root_class, name, size))
        tap_rows = []
        o = budget + pin_bytes
        for path, leaf, size, bits, clus, sock, core, name in taps:
            f.write("  std::memcpy(dst + %d, src + offsetof(%s, %s), %d);\n" % (o, root_class, name, size))
            tap_rows.append('  {"%s", "%s", %d, %d, %d, %d, %d},\n' % (leaf, path, clus, sock, core, o // 4, bits))
            o += (size + 3) // 4 * 4
        f.write("}\n#pragma clang diagnostic pop\n\n")
        f.write("// Named signals for the monitors: leaf name, hierarchy path, cluster / socket / core\n"
                "// index (-1 where the signal is above that level), first word in the row, width in bits.\n")
        f.write("struct uma_tap_t { const char* name; const char* path; int cluster, socket, core; uint32_t word, bits; };\n")
        f.write("#define UMA_NUM_TAPS %d\n" % len(taps))
        f.write("static const uma_tap_t uma_taps[UMA_NUM_TAPS + 1] = {\n%s  {nullptr, nullptr, -1, -1, -1, 0, 0},\n};\n"
                % "".join(tap_rows))

        units, labels = heat_units([x[5] for x in fields] + [x[1] for x in pins])
        f.write("\n// Heat units: the unit of the SoC each field belongs to.\n")
        f.write("#define UMA_NUM_UNITS %d\n" % len(labels))
        f.write("static const char* const uma_unit_names[UMA_NUM_UNITS] = {%s};\n"
                % ", ".join('"%s"' % x for x in labels))
        f.write("static const uint8_t uma_field_unit[UMA_PROBE_FIELDS] = {\n")
        for i in range(0, len(fields), 32):
            f.write("  " + "".join("%d," % u for u in units[:len(fields)][i:i + 32]) + "\n")
        f.write("};\n\n")
        f.write("// Statistic signals (UMA_PROBE_STATS=1): name, unit, word, shift and width in the row.\n")
        f.write("struct uma_stat_t { const char* stat; uint32_t unit, word, shift, bits; };\n")
        f.write("#define UMA_NUM_STATS %d\n" % len(pins))
        f.write("static const uma_stat_t uma_stats[UMA_NUM_STATS + 1] = {\n")
        for (stat, name, size, bits), po, u in zip(pins, pin_off, units[len(fields):]):
            f.write('  {"%s", %d, %d, %d, %d},\n' % (stat, u, (budget + po) // 4, 8 * ((budget + po) % 4), bits))
        f.write("  {nullptr, 0, 0, 0, 0},\n};\n")
        # Registers a fault can be injected into: one mask per pipeline register.
        sites = []
        for line in text.splitlines():
            m = MEMBER.match(line)
            if m and m.group(5).endswith("__DOT__uma_seu_mask"):
                sites.append((m.group(5), int(m.group(3)) - int(m.group(4)) + 1, "wide" if m.group(2) else m.group(1)))
        f.write("\n// Fault sites (-DUMA_SEU): byte offset of the mask in the root class, width in bits.\n")
        f.write("struct uma_fault_site_t { uint32_t offset, bits; };\n#define UMA_NUM_FAULT_SITES %d\n" % len(sites))
        f.write("#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Winvalid-offsetof\"\n")
        f.write("static const uma_fault_site_t uma_fault_sites[UMA_NUM_FAULT_SITES + 1] = {\n")
        for name, bits, _kind in sites:
            f.write("  {uint32_t(offsetof(%s, %s)), %d},\n" % (root_class, name, bits))
        f.write("  {0, 0},\n};\n#pragma clang diagnostic pop\n")
        if sites:
            with open(re.sub(r"\.h$", "", args.out) + ".faults.csv", "w") as g:
                g.write("site,bits,kind,heat_unit,signal\n")
                su, sl = heat_units([x[0] for x in sites])
                for i, ((name, bits, kind), u) in enumerate(zip(sites, su)):
                    g.write("%d,%d,%s,%s,%s\n" % (i, bits, kind, sl[u], name))
        if len(labels) > 255:
            sys.exit("%d heat units do not fit the unit table" % len(labels))

    csv_path = re.sub(r"\.h$", "", args.out) + ".csv"
    with open(csv_path, "w") as f:
        f.write("word,shift,width,kind,unit,signal\n")
        for row in fields:
            f.write("%d,%d,%d,%s,%s,%s\n" % row)
    munits, mlabels = heat_units([m[3] for m in members])
    with open(re.sub(r"\.h$", "", args.out) + ".members.csv", "w") as f:
        f.write("pos,bits,kind,heat_unit,signal\n")
        for (pos, bits, kind, name), u in zip(members, munits):
            f.write("%d,%d,%s,%s,%s\n" % (pos, bits, kind, mlabels[u], name))
    # The same for the statistic pins, with the heat unit of every row.
    with open(re.sub(r"\.h$", "", args.out) + ".units.csv", "w") as f:
        f.write("word,shift,width,role,heat_unit,signal\n")
        for row, u in zip(fields, units):
            f.write("%d,%d,%d,field,%s,%s\n" % (row[0], row[1], row[2], labels[u], row[5]))
        for (stat, name, size, bits), po, u in zip(pins, pin_off, units[len(fields):]):
            f.write("%d,%d,%d,%s,%s,%s\n" % ((budget + po) // 4, 8 * ((budget + po) % 4), bits, stat, labels[u], name))

    by_kind = collections.Counter(x[3] for x in fields)
    units = len(set(x[4] for x in fields))
    print("[gen_probes] %d-word row, %d bytes used, %d spans, %d fields in %d units, %d live bits; fields by kind: %s; "
          "%d taps in %d bytes; %d heat units, %d statistic pins in %d bytes"
          % (total_words, off, len(copies), len(fields), units, sum(x[2] for x in fields),
             " ".join("%s=%d" % (k, by_kind[k]) for k in KINDS if by_kind[k]), len(taps), tap_bytes,
             len(labels), len(pins), pin_bytes), file=sys.stderr)


if __name__ == "__main__":
    main()
