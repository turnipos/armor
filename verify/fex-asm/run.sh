#!/usr/bin/env bash
# Build fex-asm as a static-PIE aarch64-unknown-linux-musl binary (for exact 1:1
# FEX virtual address mappings 0x10000..0x5_0000_0000), assemble the FEX .asm
# corpus if not cached, and run it natively on aarch64 Linux (or via Docker on macOS).
#
# Usage: verify/fex-asm/run.sh [--fex-asm-args...]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(cd "$HERE/../.." && pwd -P)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
FEX_UNITTESTS="${FEX_UNITTESTS_DIR:-}"
CACHE_DIR="${FEX_ASM_CACHE_DIR:-$TARGET_DIR/fex-asm-cache}"
XFAIL_FILE="${FEX_ASM_XFAIL:-$HERE/xfail.txt}"

if [ -z "$FEX_UNITTESTS" ]; then
  if [ "${FEX_ASM_REQUIRE:-0}" = "1" ]; then
    echo "fex-asm: required but FEX_UNITTESTS_DIR is not set (needs a FEX-Emu checkout's unittests/ directory)" >&2
    exit 1
  fi
  echo "fex-asm: skipped: set FEX_UNITTESTS_DIR to a FEX-Emu checkout's unittests/ directory (has ASM/, 32Bit_ASM/)" >&2
  exit 0
fi
if [ ! -d "$FEX_UNITTESTS/ASM" ] || [ ! -d "$FEX_UNITTESTS/32Bit_ASM" ]; then
  echo "fex-asm: FEX_UNITTESTS_DIR='$FEX_UNITTESTS' is missing ASM/ or 32Bit_ASM/" >&2
  exit 1
fi

# 1. Ensure NASM cache is populated.
"$HERE/assemble.sh" "$FEX_UNITTESTS" "$CACHE_DIR"

# 2. Build static-PIE aarch64 Linux runner binary.
T=aarch64-unknown-linux-musl
rustup target list --installed | grep -x "$T" >/dev/null || rustup target add "$T"
(
  cd "$ROOT"
  CARGO_TARGET_DIR="$TARGET_DIR" \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER="$ROOT/crates/armor-linux/tools/static-pie-ld.sh" \
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C linker-flavor=ld.lld -C relocation-model=pic" \
    nice -n 10 cargo build -q -p fex-asm --release --target "$T"
)
BIN="$TARGET_DIR/$T/release/fex-asm"

# 3. Execute natively on Linux aarch64, or inside lightweight alpine container on macOS.
if [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "aarch64" ]; then
  exec "$BIN" \
    --fex-dir "$FEX_UNITTESTS" \
    --cache-dir "$CACHE_DIR" \
    --xfail "$XFAIL_FILE" \
    "$@"
else
  exec docker run --rm \
    -v "$BIN:/fex-asm:ro" \
    -v "$FEX_UNITTESTS:/fex:ro" \
    -v "$CACHE_DIR:/cache:ro" \
    -v "$XFAIL_FILE:/xfail.txt:ro" \
    alpine:3.20 /fex-asm \
      --fex-dir /fex \
      --cache-dir /cache \
      --xfail /xfail.txt \
      "$@"
fi
