#!/bin/bash
# Phase 3 builds (EXPERIMENT_SPEC.md §3, Phase 3): the simulators of the bug
# study, all at SoC scale S3 and all with the uma_tap_* signals compiled in.
#
#   S3_16core_L2_L3.p3.uma        no fault            -> false-positive control
#   S3_16core_L2_L3.p3b<N>.uma    -DBUG_INJECT_ID=<N> -> Arm T1 (flight recorder)
#   S3_16core_L2_L3.p3b<N>.vcd    same, VCD=1         -> Arm C2 (full VCD + CPU rules)
#
# Prerequisites: scripts/vortex_toolchain_macos.sh all, and the three patches in
# patches/ applied to the Vortex checkout.
# Usage: scripts/phase3_build.sh [ctl] [b1 b2 b3 b4] [b1.vcd ...]   (default: all nine)
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VORTEX_HOME=${VORTEX_HOME:-$(cd "$REPO/../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
LOGDIR=$REPO/results/raw/phase3/build
SCALE=S3_16core_L2_L3
CFG="-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"
WORDS=${PROBE_WORDS:-4096}
WORKLOAD=uma_stress
BUG_FLAGS=${BUG_FLAGS:-}    # e.g. -DBUG_ARM_CYCLE=200000 for a short pilot

export PATH="$TOOLDIR/shim-bin:$PATH"
mkdir -p "$LOGDIR"
make -C "$REPO" lib > "$LOGDIR/libuma_verify.log" 2>&1
"$REPO/scripts/vortex_toolchain_macos.sh" up
make -C "$VORTEX_HOME/third_party" softfloat ramulator > "$LOGDIR/third_party.log" 2>&1

# The workload lives in this repository; Vortex builds it from its own tree.
mkdir -p "$VORTEX_HOME/tests/regression/$WORKLOAD"
cp "$REPO/workloads/$WORKLOAD"/* "$VORTEX_HOME/tests/regression/$WORKLOAD/"

if [ $# -eq 0 ]; then set -- ctl b1 b2 b3 b4 b1.vcd b2.vcd b3.vcd b4.vcd; fi
for what in "$@"; do
  case "$what" in
    ctl)     tree=p3.uma;               hw="-DUMA_TAPS";                                    model=() ;;
    b?)      tree=p3$what.uma;          hw="-DUMA_TAPS -DBUG_INJECT_ID=${what#b} $BUG_FLAGS"; model=() ;;
    b?.vcd)  n=${what%.vcd}; tree=p3$n.vcd; hw="-DUMA_TAPS -DBUG_INJECT_ID=${n#b} $BUG_FLAGS"; model=(VCD=1) ;;
    *) echo "unknown build '$what'" >&2; exit 2 ;;
  esac
  build=$VORTEX_HOME/build-uma/$SCALE.$tree
  blog=$LOGDIR/$SCALE.$tree.build.log
  mkdir -p "$build/.tmp"
  export TMPDIR=$build/.tmp   # tools run in the container, which sees only the Vortex tree
  t0=$(date +%s)
  ( cd "$build" && ../../configure --xlen=32 --tooldir="$TOOLDIR" ) > "$blog" 2>&1
  make -C "$build/sw/kernel" CONFIGS="$CFG" >> "$blog" 2>&1
  make -C "$build/tests/regression/$WORKLOAD" CONFIGS="$CFG" >> "$blog" 2>&1
  make -C "$build/tests/regression/$WORKLOAD" runtime-rtlsim CONFIGS="$CFG $hw" \
       UMA_VERIFY="$REPO" UMA_PROBE_WORDS="$WORDS" ${model[@]+"${model[@]}"} >> "$blog" 2>&1
  echo "built $SCALE.$tree in $(( $(date +%s) - t0 ))s"
done
