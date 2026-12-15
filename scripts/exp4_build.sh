#!/bin/bash
# Build for the rule-mining and fault-injection study (README §9): one S3
# simulator with the UMA hook, built with -DUMA_SEU so that every pipeline
# register carries a one-cycle fault mask (patches/vortex-exp4-seu.patch), and
# the programs used for mining, for held-out checks and for the fault campaign.
#
#   S3_16core_L2_L3.real.uma
#
# Prerequisites: scripts/vortex_toolchain_macos.sh all, the patches in patches/
# applied to the Vortex checkout.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VORTEX_HOME=${VORTEX_HOME:-$(cd "$REPO/../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
LOGDIR=$REPO/results/raw/exp4/build
SCALE=S3_16core_L2_L3
CFG="-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"
WORDS=${PROBE_WORDS:-4096}
WORKLOADS=(sgemm sort vecadd sgemv conv3 relu diverge bfs stencil3d
           diverge_loop diverge_large mstress wgather demo ldst_order dropout dotproduct2 arith
           io_addr async_barrier fence sgemmx jacobi multikernel sgemm2 madmax)

export PATH="$TOOLDIR/shim-bin:$PATH"
mkdir -p "$LOGDIR"
make -C "$REPO" lib > "$LOGDIR/libuma_verify.log" 2>&1
"$REPO/scripts/vortex_toolchain_macos.sh" up
make -C "$VORTEX_HOME/third_party" softfloat ramulator > "$LOGDIR/third_party.log" 2>&1

# TREE_TAG=wide UMA_PROBE_WIDE=1 builds the same simulator with the wide pipeline
# and socket state appended to the captured row (multi-bit rule study, README
# §9.5) as S3_16core_L2_L3.wide.uma; its programs are the ones built here.
tree=$SCALE.${TREE_TAG:-real}.uma
build=$VORTEX_HOME/build-uma/$tree
blog=$LOGDIR/$tree.build.log
mkdir -p "$build/.tmp"
export TMPDIR=$build/.tmp   # tools run in the container, which sees only the Vortex tree
t0=$(date +%s)
( cd "$build" && ../../configure --xlen=32 --tooldir="$TOOLDIR" ) > "$blog" 2>&1
make -C "$build/sw/kernel" CONFIGS="$CFG" >> "$blog" 2>&1
for w in "${WORKLOADS[@]}"; do
  make -C "$build/tests/regression/$w" CONFIGS="$CFG" >> "$blog" 2>&1 || echo "workload $w did not build"
done
make -C "$build/tests/regression/${WORKLOADS[0]}" runtime-rtlsim CONFIGS="$CFG -DUMA_SEU" \
     UMA_VERIFY="$REPO" UMA_PROBE_WORDS="$WORDS" >> "$blog" 2>&1
echo "built $tree in $(( $(date +%s) - t0 ))s"
