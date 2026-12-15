#!/bin/bash
# Phase 2 builds (EXPERIMENT_SPEC.md §3, Phase 2): every simulator and every
# workload binary the throughput matrix needs, built ahead of the timed runs.
#
# Four Vortex build trees per SoC scale, one per distinct Verilated model:
#   <scale>        bare model                       -> Arm C0
#   <scale>.saif   SAIF=1                           -> Arm C1
#   <scale>.vcd    VCD=1 + UMA hook (CPU rule loop) -> Arm C2
#   <scale>.uma    UMA hook                         -> Arms T1, C3, the CPU rule
#                                                      loop of Exp 1B, hook-off control
#
# Prerequisites: scripts/vortex_toolchain_macos.sh all, both patches applied.
# Usage: scripts/phase2_build.sh [S1 S2 S3]
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VORTEX_HOME=${VORTEX_HOME:-$(cd "$REPO/../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
WORKLOADS=(${WORKLOADS:-sgemm sort vecadd})
LOGDIR=$REPO/results/raw/phase2/build

SCALES=("S1_1core" "S2_4core_L2" "S3_16core_L2_L3")
CONFIGS=(
  "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1"
  "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE"
  "-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"
)
PROBE_WORDS=(${PROBE_WORDS:-256 1024 4096})

export PATH="$TOOLDIR/shim-bin:$PATH"
mkdir -p "$LOGDIR"
make -C "$REPO" lib > "$LOGDIR/libuma_verify.log" 2>&1
"$REPO/scripts/vortex_toolchain_macos.sh" up
make -C "$VORTEX_HOME/third_party" softfloat ramulator > "$LOGDIR/third_party.log" 2>&1

for i in "${!SCALES[@]}"; do
  scale=${SCALES[$i]}; cfg=${CONFIGS[$i]}; words=${PROBE_WORDS[$i]}
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "${scale%%_*}"; then continue; fi
  for tree in "" .saif .vcd .uma; do
    build=$VORTEX_HOME/build-uma/$scale$tree
    blog=$LOGDIR/$scale$tree.build.log
    mkdir -p "$build/.tmp"
    export TMPDIR=$build/.tmp   # tools run in the container, which sees only the Vortex tree
    # The model's flags are make variables so the config stamp sees them.
    model=()
    case "$tree" in
      .saif) model=(SAIF=1) ;;
      .vcd)  model=(VCD=1 UMA_VERIFY="$REPO" UMA_PROBE_WORDS="$words") ;;
      .uma)  model=(UMA_VERIFY="$REPO" UMA_PROBE_WORDS="$words") ;;
    esac
    t0=$(date +%s)
    ( cd "$build" && ../../configure --xlen=32 --tooldir="$TOOLDIR" ) > "$blog" 2>&1
    make -C "$build/sw/kernel" CONFIGS="$cfg" >> "$blog" 2>&1
    for w in "${WORKLOADS[@]}"; do
      make -C "$build/tests/regression/$w" CONFIGS="$cfg" >> "$blog" 2>&1
    done
    make -C "$build/tests/regression/${WORKLOADS[0]}" runtime-rtlsim CONFIGS="$cfg" ${model[@]+"${model[@]}"} >> "$blog" 2>&1
    echo "built $scale$tree in $(( $(date +%s) - t0 ))s"
  done
done
