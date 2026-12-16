#!/bin/sh
# bp_build.sh <black-parrot tree> <bp config> <obj dir>
set -e
T=$(cd "$1" && pwd); C=$2; O=$3; shift 3; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$O"; O=$(cd "$O" && pwd)
python3 "$H/bp_tb.py" "$T" "$O/tb.sv"
cat "$T/bp_top/flist.vcs" "$T/bp_top/test/tb/bp_tethered/flist.vcs" | grep -v '^#' | grep -vE 'testbench.sv|cosim|tracer|watchdog|nonsynth_perf|if_verif|nonsynth_assert|clock_gen.sv|reset_gen.sv' > "$O/tb.f"
export BP_DIR=$T
cd "$T"
verilator --cc --timing -O3 --x-assign fast --x-initial fast "$T/bp_top/verilator/waiver.vlt" -f "$O/tb.f" "$O/tb.sv" --no-assert +define+BSG_NO_TIMESCALE "+define+BP_CFG_FLOWVAR=$C" --timescale 1ps/1ps \
  -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT -Wno-BLKANDNBLK --top-module testbench --prefix Vtop --Mdir "$O" "$@"
[ -n "$VERILATE_ONLY" ] && exit 0
R=$(verilator --getenv VERILATOR_ROOT); U=$H/..
python3 "$H/rows.py" "$O/Vtop___024root.h" testbench__DOT__wrapper__DOT__ "$O" 8192
make -s -C "$O" -f Vtop.mk OPT_FAST="-O2" OPT_SLOW="-O1" OPT_GLOBAL="-O2" libVtop libverilated 2>&1 | grep -E "error" || true
clang++ -std=c++20 -O2 -DBLACKPARROT -I"$O" -I"$R/include" -I"$R/include/vltstd" -I"$U/include" "$H/sim_main.cpp" "$O"/libVtop.a "$O"/libverilated.a "$U/build/libuma_verify.a" \
  -framework Metal -framework Foundation $(brew --prefix zstd)/lib/libzstd.a -o "$O/sim"
