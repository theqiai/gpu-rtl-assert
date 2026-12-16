#!/bin/sh
# cva6_build.sh <cva6 tree> <config> <obj dir> [verilator flags]   (Verilate only)
set -e
T=$(cd "$1" && pwd); C=$2; O=$3; shift 3; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$O"; O=$(cd "$O" && pwd)
python3 "$H/cva6_tb.py" "$T" "$O/tb.sv"
grep -vE 'ariane_tb.sv|ariane_testharness.sv|rvfi_tracer|SimDTM|SimJTAG|instr_tracing|core-v-verif|SPIKE' "$T/verif/tb/core/Flist.testharness" > "$O/tb.f"
export CVA6_REPO_DIR=$T TARGET_CFG=$C HPDCACHE_DIR=$T/core/cache_subsystem/hpdcache SPIKE_INSTALL_DIR=/nonexistent
cd "$T"
verilator --cc --no-timing -O3 --x-assign fast --x-initial fast verilator_config.vlt -f config/target/$C/Flist.cva6 -f "$O/tb.f" \
  "+incdir+$T/corev_apu/instr_tracing/ITI/include" "$T/corev_apu/instr_tracing/ITI/include/iti_pkg.sv" "$O/tb.sv" --unroll-count 256 -GNUM_WORDS=2097152 -Wno-fatal -Wno-lint -Wno-style -Wno-BLKANDNBLK -Wno-UNOPTFLAT --top-module ariane_testharness \
  --prefix Vtop --Mdir "$O" "$@"
[ -n "$VERILATE_ONLY" ] && exit 0
R=$(verilator --getenv VERILATOR_ROOT); U=$H/..
python3 "$H/rows.py" "$O/Vtop___024root.h" ariane_testharness__DOT__i_ariane__DOT__ "$O"
make -s -C "$O" -f Vtop.mk OPT_FAST="-O2" OPT_SLOW="-O1" OPT_GLOBAL="-O2" libVtop libverilated 2>&1 | grep -E "error" || true
clang++ -std=c++20 -O2 -I"$O" -I"$R/include" -I"$R/include/vltstd" -I"$U/include" "$H/sim_main.cpp" "$O"/libVtop.a "$O"/libverilated.a "$U/build/libuma_verify.a" \
  -framework Metal -framework Foundation $(brew --prefix zstd)/lib/libzstd.a -o "$O/sim"
