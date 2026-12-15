#!/bin/bash
# Vortex's kernel toolchain (its LLVM fork and the RISC-V GNU toolchain) is
# published for Linux x86-64 only. The kernels it produces are RISC-V images,
# so they do not care which host built them: this script keeps the Linux tools
# in a container and puts same-named shims where Vortex's Makefiles expect the
# tools, so `make` itself runs natively on macOS and only the compiler, linker
# and binutils invocations cross into the container.
#
#   $TOOLDIR/linux-x86_64/<tool>   the real Linux toolchain (mounted at $TOOLDIR
#                                  inside the container, so paths are identical)
#   $TOOLDIR/<tool>/bin/<name>     host shim: `docker exec` of the same path
#   $TOOLDIR/shim-bin/readelf      plain `readelf` for sw/kernel/scripts/vxbin.py
#
# Usage: vortex_toolchain_macos.sh {fetch|shims|up|stop|down|status|all}
set -euo pipefail

VORTEX_HOME=${VORTEX_HOME:-$(cd "$(dirname "$0")/../../vortex" && pwd)}
TOOLDIR=${TOOLDIR:-$HOME/tools/vortex}
TOOLCHAIN_REV=${TOOLCHAIN_REV:-v3.0.1}   # vortex/VERSION
CONTAINER=${CONTAINER:-vortex-toolchain}
IMAGE=${IMAGE:-ubuntu:22.04}   # the "focal" bundle needs glibc >= 2.32, i.e. jammy
REPO=https://github.com/vortexgpgpu/vortex-toolchain-prebuilt/raw/$TOOLCHAIN_REV
LINUX_DIR=$TOOLDIR/linux-x86_64

fetch() {
  local dl=$TOOLDIR/_dl
  mkdir -p "$dl" "$LINUX_DIR"
  cd "$dl"
  get() { curl -fsSL --retry 3 -o "$2" "$REPO/$1"; }
  for x in a b c d e f g h i j k; do
    get riscv32-gnu-toolchain/ubuntu/focal/riscv32-gnu-toolchain.tar.bz2.parta$x rv32.parta$x &
  done
  for x in a b c; do
    get llvm-vortex/ubuntu/focal/llvm-vortex.tar.bz2.parta$x llvm.parta$x &
  done
  get libc32/libc32.tar.bz2 libc32.tar.bz2 &
  get libcrt32/libcrt32.tar.bz2 libcrt32.tar.bz2 &
  wait
  cat rv32.parta* > riscv32-gnu-toolchain.tar.bz2 && rm rv32.parta*
  cat llvm.parta* > llvm-vortex.tar.bz2 && rm llvm.parta*
  for a in riscv32-gnu-toolchain llvm-vortex libc32 libcrt32; do
    tar -xjf "$a.tar.bz2" -C "$LINUX_DIR"
  done
}

shims() {
  local tool name
  for tool in llvm-vortex riscv32-gnu-toolchain; do
    mkdir -p "$TOOLDIR/$tool/bin"
    for f in "$LINUX_DIR/$tool/bin"/*; do
      name=$(basename "$f")
      printf '#!/bin/sh\nexec docker exec -i -w "$PWD" %s "%s" "$@"\n' \
        "$CONTAINER" "$TOOLDIR/$tool/bin/$name" > "$TOOLDIR/$tool/bin/$name"
      chmod +x "$TOOLDIR/$tool/bin/$name"
    done
  done
  mkdir -p "$TOOLDIR/shim-bin"
  printf '#!/bin/sh\nexec docker exec -i -w "$PWD" %s "%s" "$@"\n' \
    "$CONTAINER" "$TOOLDIR/riscv32-gnu-toolchain/bin/riscv32-unknown-elf-readelf" > "$TOOLDIR/shim-bin/readelf"
  chmod +x "$TOOLDIR/shim-bin/readelf"
}

up() {
  if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ]; then
    return 0
  fi
  # A stopped container still has its libraries installed; just restart it.
  if docker start "$CONTAINER" >/dev/null 2>&1; then
    return 0
  fi
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER" --platform linux/amd64 \
    -v "$VORTEX_HOME:$VORTEX_HOME" \
    -v "$LINUX_DIR:$TOOLDIR:ro" \
    "$IMAGE" sleep infinity >/dev/null
  # The RISC-V gcc (cc1) links these two; the base image has neither.
  docker exec "$CONTAINER" sh -c \
    'apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libmpc3 libmpfr6' >/dev/null
}

stop() { docker stop -t 1 "$CONTAINER" >/dev/null 2>&1 || true; }
down() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }

status() {
  docker inspect -f '{{.Name}} running={{.State.Running}} image={{.Config.Image}}' "$CONTAINER"
  cd "$VORTEX_HOME"   # shims run in the caller's directory, which must be mounted
  "$TOOLDIR/llvm-vortex/bin/clang" --version | head -1
  "$TOOLDIR/riscv32-gnu-toolchain/bin/riscv32-unknown-elf-gcc" --version | head -1
}

case "${1:-}" in
  fetch) fetch ;;
  shims) shims ;;
  up) up ;;
  stop) stop ;;
  down) down ;;
  status) status ;;
  all) [ -d "$LINUX_DIR/llvm-vortex" ] || fetch; shims; up; status ;;
  *) echo "usage: $0 {fetch|shims|up|stop|down|status|all}" >&2; exit 2 ;;
esac
