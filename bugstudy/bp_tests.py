#!/usr/bin/env python3
"""Compile BlackParrot's own tests (bp-tests, perch) and the riscv-tests ISA suite: bp_tests.py <work dir> <out dir> <cores>
bp-tests normally link with BlackParrot's newlib; here a short start file and picolibc take its place."""
import concurrent.futures as cf, glob, os, re, subprocess, sys
W, OUT, N = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), int(sys.argv[3]); B, P = W + "/bp-tests", W + "/perch"; X = OUT + "/lib"; os.makedirs(X + "/dramfs", exist_ok=True)
box = lambda c: subprocess.run(["docker", "exec", os.environ.get("RISCV_CONTAINER", "rtl-bugs-riscv"), "sh", "-c", c], capture_output=True, text=True)
open(X + "/dramfs/encoding.h", "w").write(open(W + "/cva6/verif/tests/riscv-tests/env/encoding.h").read())
open(X + "/crt.S", "w").write('''.section .text.init,"ax"
.globl _start
_start: csrr t0, mhartid
  la sp, __stacks
  slli t1, t0, 18
  sub sp, sp, t1
  la t1, __mtvec_handler
  csrw mtvec, t1
  li t1, 131072
  sub t1, sp, t1
  csrw mscratch, t1
  li t1, 0x6000
  csrs mstatus, t1
.option push
.option norelax
  la gp, __global_pointer$
.option pop
  la tp, __tls
  mv s0, t0
#ifndef MULTI
1: bnez s0, 1b
#endif
  bnez s0, 2f
  call __libc_init_array
2: mv a0, zero
  mv a1, zero
  call main
  andi a0, a0, 255
  call bp_finish
''')
open(X + "/sys.c", "w").write('''#include <stdio.h>
#include <stdlib.h>
#include <bp_utils.h>
static int put(char c, FILE *f) { bp_cprint(c); return c; }
static int get(FILE *f) { return bp_cget(); }
static FILE io = FDEV_SETUP_STREAM(put, get, NULL, _FDEV_SETUP_RW);
FILE *const stdin = &io, *const stdout = &io, *const stderr = &io;
void _exit(int c) { bp_finish(c); }
void dramfs_exit(int c) { bp_finish(c); }
void dramfs_sendchar(int c) { bp_cprint(c); }
int dramfs_getchar(void) { return bp_cget(); }
''')
open(X + "/link.ld", "w").write('''OUTPUT_ARCH(riscv) ENTRY(_start) SECTIONS { . = 0x80000000; .text : { *(.text.init) *(.text .text.*) } . = ALIGN(64);
 .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } .eh_frame : { *(.eh_frame) } .gcc_except_table : { *(.gcc_except_table*) } . = ALIGN(64);
 .init_array : { PROVIDE_HIDDEN(__preinit_array_start = .); PROVIDE_HIDDEN(__preinit_array_end = .); __init_array_start = .; __bothinit_array_start = .; KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array)) __init_array_end = .; __bothinit_array_end = .; }
 .tdata : { __tls = .; *(.tdata .tdata.* .tbss .tbss.*) } .data : { *(.data .data.*) __global_pointer$ = . + 0x800; *(.sdata .sdata.*) } . = ALIGN(64);
 .bss : { *(.sbss .sbss.* .bss .bss.* COMMON) } . = ALIGN(64); _end = .; end = .; __heap_start = .; . = 0x81800000; __heap_end = .; . = 0x82000000; __stacks = .; }''')
M = "-march=rv64imafdc_zicsr_zifencei_zba_zbb_zbs_zicbom_zicboz -mabi=lp64d -mcmodel=medany -mstrict-align -w -O2 -isystem /usr/lib/picolibc/riscv64-unknown-elf/include"
mk = open(B + "/Makefile.frag").read(); rules = open(B + "/Makefile").read(); jobs = {}; multi = re.search(r"BP_MULTICORE_TESTS_C = (.*?)\n\n", mk, re.S)[1].replace("\\", " ").split()
acc = re.search(r"BP_ACCELERATOR_TESTS_C = (.*?)\n\n", mk, re.S)[1].replace("\\", " ").split(); cpp = re.search(r"BP_TESTS_CPP = (.*?)\n\n", mk, re.S)[1].replace("\\", " ").split()
for s in sorted(glob.glob(B + "/src/*.[cS]")):
    n = os.path.basename(s)[:-2]
    if n in ("vm", "vdp", "vm_start") or n in acc or (n in multi and N == 1): continue
    own = next((l for l in re.findall(r"^([^\n]*\.riscv[^\n]*):[^\n]*\n\t([^\n]*)", rules, re.M) if n + ".riscv" in l[0]), None); lib = f"{X}/sys.c {P}/*.c {P}/*.S"
    if own and "-nostdlib" in own[1]: jobs[n] = f"riscv64-unknown-elf-gcc {M} -I{P} -nostdlib -nostartfiles -Wl,--no-relax -T{B}/{re.search(r'src/[a-z_]+.ld', own[1])[0]} {s}"; continue
    ex = f"{B}/src/vm_start.S {s} {B}/src/vm.c" if own and "vm_start" in own[0] + rules[rules.index(n + ".riscv:"):][:200].split("\n")[0] else f"{X}/crt.S {s}"
    jobs[n] = f"riscv64-unknown-elf-gcc {M} {'-DMULTI' if n in multi and N > 1 else ''} -I{X} -I{P} -I{B}/src -nostartfiles -T{X}/link.ld {ex} {lib.replace(P + '/*.c', ' '.join(x for x in glob.glob(P + '/*.c') if 'newlib' not in x))} -L/usr/lib/picolibc/riscv64-unknown-elf/lib/release/rv64iafd/lp64d -L{X} -lm"
box(f"riscv64-unknown-elf-ar rcs {X}/libgloss.a")
T = W + "/cva6/verif/tests/riscv-tests"
E = OUT + "/env"; os.makedirs(E, exist_ok=True)      # tohost write -> BlackParrot's finish register
h = open(T + "/env/p/riscv_test.h").read()
h = h.replace("sw TESTNUM, tohost, t5;", "srli t5, gp, 1; li t6, 0x102000; sw t5, 0(t6); fence;"); assert "0x102000" in h; open(E + "/riscv_test.h", "w").write(h)
for d in ("ui", "um", "ua", "uf", "ud", "uc", "mi", "si"):
    for s in sorted(glob.glob(f"{T}/isa/rv64{d}/*.S")):
        n = os.path.basename(s)[:-2]; inc = f"-static -fvisibility=hidden -nostdlib -nostartfiles -I{T}/isa/macros/scalar -I{T}/env"
        jobs[f"rv64{d}_p_{n}"] = f"riscv64-unknown-elf-gcc {M} {inc} -I{E} -I{T}/env/p -T{T}/env/p/link.ld {s}"
def build(j):
    n, c = j; r = box(f"{c} -o {OUT}/{n}.elf -lgcc && riscv64-unknown-elf-objcopy -O binary {OUT}/{n}.elf {OUT}/{n}.bin && riscv64-unknown-elf-objcopy -I binary {OUT}/{n}.bin -O verilog {OUT}/{n}.mem && rm {OUT}/{n}.bin")
    return n, r.returncode, r.stderr
with cf.ThreadPoolExecutor(8) as ex: res = list(ex.map(build, jobs.items()))
bad = [(n, e) for n, rc, e in res if rc]; print(len(jobs), "tests,", len(jobs) - len(bad), "built")
for n, e in bad: print("  not built:", n, e[-int(os.environ.get("ELEN", 170)):])
