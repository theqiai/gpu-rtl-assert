#!/bin/bash
# Phase 0 exit criterion (EXPERIMENT_SPEC.md §3): build Vortex rtlsim natively
# on macOS arm64 at the three SoC scales and run sgemm under Arm C0 (bare
# Verilator: no VCD, no SAIF), recording pass/fail and cycle counts.
#
# Each scale gets its own Vortex build tree. The kernel library and the test's
# kernel image are compiled against the resolved hardware config, and the
# kernel library has no config stamp, so sharing one tree across scales would
# silently reuse a library built for a different core count.
#
# Prerequisites: scripts/vortex_toolchain_macos.sh all
#                patches/vortex-macos-arm64.patch applied to the Vortex checkout
# Usage: scripts/phase0_baseline.sh [S1 S2 S3]
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VORTEX_HOME=${VORTEX_HOME:-$(cd "$REPO/../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
WORKLOAD=${WORKLOAD:-sgemm}
OUT=$REPO/results/phase0_baseline.csv
LOGDIR=$REPO/results/raw/phase0

SCALES=("S1_1core" "S2_4core_L2" "S3_16core_L2_L3")
CONFIGS=(
  "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1"
  "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE"
  "-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"
)

export PATH="$TOOLDIR/shim-bin:$PATH"
mkdir -p "$LOGDIR" "$(dirname "$OUT")"
"$REPO/scripts/vortex_toolchain_macos.sh" up
make -C "$VORTEX_HOME/third_party" softfloat ramulator > "$LOGDIR/third_party.log" 2>&1

echo "soc_scale,vortex_configs,workload,verification_arm,status,instrs,cycles,ipc,wall_time_ms,effective_khz,model_build_s,verilator,host" > "$OUT.tmp"
verilator_ver=$(verilator --version | awk '{print $2}')
host="$(sysctl -n machdep.cpu.brand_string) / macOS $(sw_vers -productVersion)"
rc=0

for i in "${!SCALES[@]}"; do
  scale=${SCALES[$i]}; cfg=${CONFIGS[$i]}
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "${scale%%_*}"; then continue; fi
  build=$VORTEX_HOME/build-uma/$scale
  log=$LOGDIR/${scale}_${WORKLOAD}_C0
  mkdir -p "$build/.tmp"
  # Tools run in the container, which sees only the Vortex tree.
  export TMPDIR=$build/.tmp
  echo "== $scale: $cfg"
  ( cd "$build" && ../../configure --xlen=32 --tooldir="$TOOLDIR" ) > "$log.build.log" 2>&1
  make -C "$build/sw/kernel" CONFIGS="$cfg" >> "$log.build.log" 2>&1
  make -C "$build/tests/regression/$WORKLOAD" CONFIGS="$cfg" >> "$log.build.log" 2>&1
  t0=$(date +%s)
  make -C "$build/tests/regression/$WORKLOAD" runtime-rtlsim CONFIGS="$cfg" >> "$log.build.log" 2>&1
  build_s=$(( $(date +%s) - t0 ))

  status=FAILED
  ( cd "$build/tests/regression/$WORKLOAD" &&
    DYLD_LIBRARY_PATH="$build/sw/runtime" VORTEX_DRIVER=rtlsim "./$WORKLOAD" ) > "$log.run.log" 2>&1 || true
  grep -q '^PASSED!' "$log.run.log" && status=PASSED
  [ "$status" = PASSED ] || rc=1
  # The config the simulator itself reports must be the one that was asked for.
  grep '^CONFIGS:' "$log.run.log" || true
  instrs=$(sed -n 's/^PERF: instrs=\([0-9]*\).*/\1/p' "$log.run.log")
  cycles=$(sed -n 's/^PERF: .*cycles=\([0-9]*\).*/\1/p' "$log.run.log")
  ipc=$(sed -n 's/^PERF: .*IPC=\([0-9.]*\).*/\1/p' "$log.run.log")
  ms=$(sed -n 's/^Elapsed: \([0-9]*\) ms.*/\1/p' "$log.run.log")
  khz=$(awk -v c="${cycles:-0}" -v m="${ms:-0}" 'BEGIN { if (m > 0) printf "%.1f", c / m; }')
  echo "   $status cycles=$cycles instrs=$instrs wall=${ms}ms -> ${khz} kHz (model build ${build_s}s)"
  echo "$scale,$cfg,$WORKLOAD,C0_bare_verilator,$status,$instrs,$cycles,$ipc,$ms,$khz,$build_s,$verilator_ver,$host" >> "$OUT.tmp"
done

mv "$OUT.tmp" "$OUT"
echo "wrote $OUT"
exit $rc
