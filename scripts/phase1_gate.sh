#!/bin/bash
# Phase 1 bit-exactness gate (EXPERIMENT_SPEC.md §3, Phase 1 step 3).
#
# Builds Vortex rtlsim with the UMA-VerifyPipe capture hook at each SoC scale
# and runs sgemm with the shadow check on: every captured row goes both to the
# Metal kernels and to the streaming CPU reference, and the two must agree on
# every per-bit toggle count and on every rule's hits, fails and first failing
# cycle. Both GPU arms are gated: T1 (zero-copy) and C3 (copy ablation).
#
# This is a correctness gate. With the shadow check on, the CPU reference runs
# on the simulator thread, so none of the times it prints are measurements.
#
# Prerequisites: scripts/vortex_toolchain_macos.sh all, both patches applied.
# Usage: scripts/phase1_gate.sh [S1 S2 S3]
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VORTEX_HOME=${VORTEX_HOME:-$(cd "$REPO/../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
WORKLOAD=${WORKLOAD:-sgemm}
RULES=${RULES:-4096}
MIN_CYCLES=${MIN_CYCLES:-50000}
OUT=$REPO/results/phase1_bit_exactness.csv
LOGDIR=$REPO/results/raw/phase1

SCALES=("S1_1core" "S2_4core_L2" "S3_16core_L2_L3")
CONFIGS=(
  "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1"
  "-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE"
  "-DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_L3_ENABLE"
)
# Row width per cycle, in 32-bit words: 1 KB, 4 KB and 16 KB (EXPERIMENT_SPEC.md
# §3 Phase 1 step 1). Override with e.g. PROBE_WORDS="1024 4096 16384".
PROBE_WORDS=(${PROBE_WORDS:-256 1024 4096})

export PATH="$TOOLDIR/shim-bin:$PATH"
mkdir -p "$LOGDIR" "$(dirname "$OUT")"
make -C "$REPO" lib test > "$LOGDIR/libuma_verify.log" 2>&1 || { tail -5 "$LOGDIR/libuma_verify.log"; exit 1; }
tail -1 "$LOGDIR/libuma_verify.log"
"$REPO/scripts/vortex_toolchain_macos.sh" up
make -C "$VORTEX_HOME/third_party" softfloat ramulator > "$LOGDIR/third_party.log" 2>&1

# key=value lookup in the simulator's "UMA:" summary line
field() { sed -n "s/^UMA: .*[[:space:]]$1=\([^[:space:]]*\).*/\1/p" "$2"; }

echo "soc_scale,arm,uma_mode,probe_words,rules,cycles,chunks,toggles,toggling_bits,rule_hits,rule_fails,rules_hit,rules_failed,toggle_mismatches,rule_mismatches,gpu_error,workload_check,gate" > "$OUT.tmp"
rc=0

for i in "${!SCALES[@]}"; do
  scale=${SCALES[$i]}; cfg=${CONFIGS[$i]}; words=${PROBE_WORDS[$i]}
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "${scale%%_*}"; then continue; fi
  build=$VORTEX_HOME/build-uma/$scale.uma
  mkdir -p "$build/.tmp"
  export TMPDIR=$build/.tmp
  echo "== $scale: $words probe words/cycle, $RULES rules"
  blog=$LOGDIR/${scale}.build.log
  ( cd "$build" && ../../configure --xlen=32 --tooldir="$TOOLDIR" ) > "$blog" 2>&1
  make -C "$build/sw/kernel" CONFIGS="$cfg" >> "$blog" 2>&1
  make -C "$build/tests/regression/$WORKLOAD" CONFIGS="$cfg" >> "$blog" 2>&1
  UMA_VERIFY=$REPO UMA_PROBE_WORDS=$words \
    make -C "$build/tests/regression/$WORKLOAD" runtime-rtlsim CONFIGS="$cfg" >> "$blog" 2>&1
  sed -n '2p' "$build/sw/runtime/librtlsim.so.obj_dir/uma_probes.h"
  cp "$build/sw/runtime/librtlsim.so.obj_dir/uma_probes.csv" "$LOGDIR/${scale}.probes.csv"

  for arm in T1_m4_uma_zerocopy:gpu C3_gpu_explicit_copy_ablation:copy; do
    mode=${arm#*:}; arm=${arm%%:*}
    log=$LOGDIR/${scale}_${WORKLOAD}_${mode}.run.log
    ( cd "$build/tests/regression/$WORKLOAD" &&
      UMA_MODE=$mode UMA_RULES=$RULES UMA_SHADOW=1 UMA_OUT="$LOGDIR/${scale}_${WORKLOAD}_${mode}" \
      DYLD_LIBRARY_PATH="$build/sw/runtime" VORTEX_DRIVER=rtlsim "./$WORKLOAD" ) > "$log" 2>&1 || true
    check=FAILED; grep -q '^PASSED!' "$log" && check=PASSED
    cycles=$(field cycles "$log"); tm=$(field shadow_toggle_mismatches "$log"); rm=$(field shadow_rule_mismatches "$log")
    gerr=$(field gpu_error "$log"); shadow=$(field shadow "$log")
    gate=FAIL
    # Every condition has to hold, including that the comparison actually ran.
    if [ "$check" = PASSED ] && [ "$shadow" = 1 ] && [ "$tm" = 0 ] && [ "$rm" = 0 ] && [ "$gerr" = 0 ] \
       && [ "${cycles:-0}" -ge "$MIN_CYCLES" ] && [ "$(field words "$log")" = "$words" ] \
       && [ "$(field rules "$log")" = "$RULES" ] && [ "$(field rules_hit "$log")" -gt 0 ]; then
      gate=PASS
    fi
    [ "$gate" = PASS ] || rc=1
    echo "   $arm: $gate  cycles=$cycles toggle_mismatches=$tm rule_mismatches=$rm (rules hit $(field rules_hit "$log")/$RULES, failed $(field rules_failed "$log"); $(field toggling_bits "$log") bits toggle)"
    echo "$scale,$arm,$mode,$words,$RULES,$cycles,$(field chunks "$log"),$(field toggles "$log"),$(field toggling_bits "$log"),$(field rule_hits "$log"),$(field rule_fails "$log"),$(field rules_hit "$log"),$(field rules_failed "$log"),$tm,$rm,$gerr,$check,$gate" >> "$OUT.tmp"
  done
done

mv "$OUT.tmp" "$OUT"
echo "wrote $OUT"
exit $rc
