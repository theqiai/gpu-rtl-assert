#!/usr/bin/env python3
"""Compile every test CVA6's own test lists name for a 64-bit target, plus the riscv-tests ISA suite
(-p, and -v with virtual memory) and benchmarks. cva6_tests.py <cva6 tree> <config> <out dir>
The compiler runs in the container named by RISCV_CONTAINER (default rtl-bugs-riscv). Needs pyyaml."""
import collections, concurrent.futures as cf, glob, os, re, subprocess, sys, yaml
T, CFG, OUT = os.path.abspath(sys.argv[1]), sys.argv[2], os.path.abspath(sys.argv[3])
HERE = os.path.dirname(os.path.abspath(__file__)); TP = T + "/verif/tests"; BOX = os.environ.get("RISCV_CONTAINER", "rtl-bugs-riscv")
isa = yaml.safe_load(open(f"{T}/config/target/{CFG}/isa.yml")); LD = f"{T}/config/target/{CFG}/link.ld"
jobs = {}
def add(name, opts, src): jobs.setdefault(re.sub(r"\W", "_", name), (opts, src))
lists = sorted(glob.glob(TP + "/*.yaml")) + [f"{T}/config/target/{CFG}/verif/regression.yaml"]
for l in lists:
    if re.search(r"rv32|cv32|arch-test|compliance|isacov", l): continue
    for t in (yaml.safe_load(open(l)) or {}).get("testlist") or []:
        a = t.get("asm_tests") or t.get("c_tests")
        if not a or "rv32" in a or "rv32" in t["test"] or "/sv32/" in a: continue
        a = a.replace("<path_var>", TP); g = (t.get("gcc_opts") or "").replace("<path_var>", TP)
        g = re.sub(r"-T *(\.\./|config/)\S*link\.ld", "", g)      # a path relative to their run directory: use the target's own script
        if "-nostdlib" not in g: g += f" -static -mcmodel=medany -nostdlib -nostartfiles -I{TP}/custom/env -I{TP}/custom/common"
        if os.path.isfile(a): add(t["test"], g, a)
P = f"-static -mcmodel=medany -fvisibility=hidden -nostdlib -nostartfiles -I{TP}/riscv-tests/isa/macros/scalar -I{TP}/riscv-tests/env"
for d in ("ui", "um", "ua", "uf", "ud", "uc", "mi", "si"):
    for s in sorted(glob.glob(f"{TP}/riscv-tests/isa/rv64{d}/*.S")):
        n = f"rv64{d}-%s-{os.path.basename(s)[:-2]}"
        add(n % "p", P + "/p", s)
        if d not in ("mi", "si"):
            add(n % "v", f"-DENTROPY=0x{sum(map(ord, n)) * 7919 & 0xffffff:x} -std=gnu99 -O2 " + P + f"/v {TP}/riscv-tests/env/v/entry.S {TP}/riscv-tests/env/v/string.c {TP}/riscv-tests/env/v/vm.c", s)
B = TP + "/riscv-tests/benchmarks"
for d in ("dhrystone", "median", "mm", "multiply", "qsort", "rsort", "spmv", "towers", "vvadd", "mt-matmul", "mt-vvadd"):
    src = " ".join(sorted(glob.glob(f"{B}/{d}/*.c")))
    add("bench-" + d, f"-DPREALLOCATE=1 -mcmodel=medany -static -std=gnu99 -O2 -ffast-math -fno-common -fno-builtin-printf -fno-tree-loop-distribute-patterns -nostdlib -nostartfiles -I{TP}/riscv-tests/env -I{B}/common -I{B}/{d} {OUT}/bench_syscalls.c {B}/common/crt.S", src)
os.makedirs(OUT, exist_ok=True)
# There is no host to answer print calls: the benchmarks get a syscall() that returns at once.
sc = open(B + "/common/syscalls.c").read(); i = sc.index("static uintptr_t syscall("); j = sc.index("\n}", i)
open(OUT + "/bench_syscalls.c", "w").write(sc[:i] + "static uintptr_t syscall(uintptr_t which, uint64_t arg0, uint64_t arg1, uint64_t arg2)\n{ return 0;" + sc[j:])
def build(j):
    n, (o, s) = j; out = f"{OUT}/{n}.elf"
    ld = f"-T{TP}/riscv-tests/env/v/link.ld" if "/env/v/" in o else f"-T{B}/common/test.ld" if n.startswith("bench_") else "" if "-T" in o else f"-T{LD}"
    c = f"riscv64-unknown-elf-gcc -march={isa['march']} -mabi={isa['mabi']} -isystem {HERE}/compat -isystem /usr/lib/picolibc/riscv64-unknown-elf/include -w -Wno-implicit-function-declaration -Wno-implicit-int -Wno-int-conversion {o} {ld} {s} -o {out} -lgcc"
    r = subprocess.run(["docker", "exec", BOX, "sh", "-c", c], capture_output=True, text=True)
    return n, r.returncode, r.stderr
bad = []
with cf.ThreadPoolExecutor(8) as ex:
    for n, rc, e in ex.map(build, jobs.items()):
        if rc: bad.append((n, next((l for l in e.splitlines() if "rror" in l and "collect2" not in l or "undefined" in l or "multiple" in l), e[-200:])))
print(f"{len(jobs)} tests, {len(jobs) - len(bad)} built")
for n, e in bad: print("  not built:", n, e[-170:])
