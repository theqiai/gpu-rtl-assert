#!/bin/bash
# Phase 4 builds (EXPERIMENT_SPEC.md §3, Phase 4): the simulators of the
# activity / stall heatmap study, all at SoC scale S3 and all from the same RTL
# with no extra defines.
#
#   S3_16core_L2_L3            bare model                    -> Arm C0
#   S3_16core_L2_L3.heat.uma   UMA hook, row generated with  -> hook off, T1 toggles,
#                              UMA_PROBE_STATS=1                T1 toggles + heat
#   S3_16core_L2_L3.saif       SAIF=1                        -> toggle validation
#
# Prerequisites: scripts/vortex_toolchain_macos.sh all, the patches in patches/
# applied to the Vortex checkout.
# Usage: scripts/phase4_build.sh [c0] [heat] [saif]   (default: all three)
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VORTEX_HOME=${VORTEX_HOME:-$(cd "$REPO/../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
LOGDIR=$REPO/results/raw/phase4/build
SCALE=S3_16core_L2_L3
CFG="-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"
WORDS=${PROBE_WORDS:-4096}
WORKLOADS=(sgemm sort)

export PATH="$TOOLDIR/shim-bin:$PATH"
mkdir -p "$LOGDIR"
make -C "$REPO" lib > "$LOGDIR/libuma_verify.log" 2>&1
"$REPO/scripts/vortex_toolchain_macos.sh" up
make -C "$VORTEX_HOME/third_party" softfloat ramulator > "$LOGDIR/third_party.log" 2>&1

if [ $# -eq 0 ]; then set -- c0 heat saif; fi
for what in "$@"; do
  unset UMA_PROBE_STATS
  case "$what" in
    c0)   tree=$SCALE;          model=() ;;
    heat) tree=$SCALE.heat.uma; model=(UMA_VERIFY="$REPO" UMA_PROBE_WORDS="$WORDS"); export UMA_PROBE_STATS=1 ;;
    saif) tree=$SCALE.saif;     model=(SAIF=1) ;;
    *) echo "unknown build '$what'" >&2; exit 2 ;;
  esac
  build=$VORTEX_HOME/build-uma/$tree
  blog=$LOGDIR/$tree.build.log
  mkdir -p "$build/.tmp"
  export TMPDIR=$build/.tmp   # tools run in the container, which sees only the Vortex tree
  t0=$(date +%s)
  ( cd "$build" && ../../configure --xlen=32 --tooldir="$TOOLDIR" ) > "$blog" 2>&1
  make -C "$build/sw/kernel" CONFIGS="$CFG" >> "$blog" 2>&1
  for w in "${WORKLOADS[@]}"; do
    make -C "$build/tests/regression/$w" CONFIGS="$CFG" >> "$blog" 2>&1
  done
  make -C "$build/tests/regression/${WORKLOADS[0]}" runtime-rtlsim CONFIGS="$CFG" ${model[@]+"${model[@]}"} >> "$blog" 2>&1
  echo "built $tree in $(( $(date +%s) - t0 ))s"
done
