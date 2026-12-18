#!/usr/bin/env bash
# Assemble FEX-Emu's public .asm test corpus (unittests/ASM and unittests/32Bit_ASM)
# into a local cache directory using NASM 2.16 (host `nasm` if installed, else Docker alpine:3.20).
#
# Usage: verify/fex-asm/assemble.sh [FEX_UNITTESTS_DIR] [CACHE_DIR]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(cd "$HERE/../.." && pwd -P)"
FEX_UNITTESTS="${1:-${FEX_UNITTESTS_DIR:-}}"
CACHE_DIR="${2:-${FEX_ASM_CACHE_DIR:-${CARGO_TARGET_DIR:-$ROOT/target}/fex-asm-cache}}"

if [ ! -d "$FEX_UNITTESTS/ASM" ] || [ ! -d "$FEX_UNITTESTS/32Bit_ASM" ]; then
  echo "fex-asm/assemble.sh: missing FEX unittests at '$FEX_UNITTESTS' (pass a FEX-Emu unittests/ directory or set FEX_UNITTESTS_DIR)" >&2
  exit 1
fi

USE_HOST_NASM=0
HOST_NASM_VER=""
if command -v nasm >/dev/null 2>&1; then
  HOST_NASM_VER="$(nasm -v 2>/dev/null | head -n 1 || true)"
  case "$HOST_NASM_VER" in
    "NASM version 2."*) USE_HOST_NASM=1 ;;
  esac
fi

STAMP="$CACHE_DIR/.assembled-stamp"
EXPECTED=$(find "$FEX_UNITTESTS/ASM" "$FEX_UNITTESTS/32Bit_ASM" -name '*.asm' | wc -l | tr -d ' ')
STAMP_VAL="${EXPECTED}:nasm2"
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$STAMP_VAL" ]; then
  HAVE=$(find "$CACHE_DIR/ASM" "$CACHE_DIR/32Bit_ASM" -name '*.asm.bin' 2>/dev/null | wc -l | tr -d ' ')
  if [ "$HAVE" = "$EXPECTED" ]; then
    exit 0
  fi
fi

mkdir -p "$CACHE_DIR/ASM" "$CACHE_DIR/32Bit_ASM"

if [ "$USE_HOST_NASM" = 1 ]; then
  echo "fex-asm: assembling $EXPECTED tests with host nasm ($HOST_NASM_VER) into $CACHE_DIR ..."
  (cd "$FEX_UNITTESTS/ASM" && find . -name '*.asm' | sed 's|^\./||' | sort) | \
    xargs -P 8 -I{} bash -c '
      rel="$1"; fex="$2"; cache="$3"
      dir="$(dirname "$rel")"
      out="$cache/ASM/${rel}.bin"
      mkdir -p "$(dirname "$out")"
      tmp="$(mktemp)"
      { printf "BITS 64\n"; cat "$fex/ASM/$rel"; printf "\nret\n"; } > "$tmp"
      nasm -i "$fex/ASM/Includes/" -i "$fex/ASM/$dir/" "$tmp" -o "$out"
      rm -f "$tmp"
    ' _ {} "$FEX_UNITTESTS" "$CACHE_DIR"
  (cd "$FEX_UNITTESTS/32Bit_ASM" && find . -name '*.asm' | sed 's|^\./||' | sort) | \
    xargs -P 8 -I{} bash -c '
      rel="$1"; fex="$2"; cache="$3"
      dir="$(dirname "$rel")"
      out="$cache/32Bit_ASM/${rel}.bin"
      mkdir -p "$(dirname "$out")"
      tmp="$(mktemp)"
      { printf "BITS 32\norg 10000h\nmov eax, 0x17\nmov ds, ax\nmov es, ax\n"; cat "$fex/32Bit_ASM/$rel"; printf "\nret\n"; } > "$tmp"
      nasm -i "$fex/32Bit_ASM/$dir/" "$tmp" -o "$out"
      rm -f "$tmp"
    ' _ {} "$FEX_UNITTESTS" "$CACHE_DIR"
else
  if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
    echo "fex-asm/assemble.sh: need NASM 2.x (found '${HOST_NASM_VER:-none}') or Docker to assemble FEX corpus" >&2
    exit 1
  fi
  if [ -n "$HOST_NASM_VER" ]; then
    echo "fex-asm: host nasm is '$HOST_NASM_VER' (need 2.x); assembling $EXPECTED tests via Docker alpine:3.20 (NASM 2.16) into $CACHE_DIR ..."
  else
    echo "fex-asm: assembling $EXPECTED tests via Docker alpine:3.20 (NASM 2.16) into $CACHE_DIR ..."
  fi
  docker run --rm -i \
    -v "$FEX_UNITTESTS:/fex:ro" \
    -v "$CACHE_DIR:/cache" \
    alpine:3.20 sh -eu <<'EOF'
apk add --no-cache nasm >/dev/null 2>&1

(cd /fex/ASM && find . -name '*.asm' | sed 's|^\./||' | sort) | xargs -P 8 -I{} sh -eu -c '
  rel="$1"
  dir="$(dirname "$rel")"
  out="/cache/ASM/${rel}.bin"
  mkdir -p "$(dirname "$out")"
  tmp="$(mktemp /tmp/fex64.XXXXXX)"
  { printf "BITS 64\n"; cat "/fex/ASM/$rel"; printf "\nret\n"; } > "$tmp"
  nasm -i /fex/ASM/Includes/ -i "/fex/ASM/$dir/" "$tmp" -o "$out"
  rm -f "$tmp"
' _ {}

(cd /fex/32Bit_ASM && find . -name '*.asm' | sed 's|^\./||' | sort) | xargs -P 8 -I{} sh -eu -c '
  rel="$1"
  dir="$(dirname "$rel")"
  out="/cache/32Bit_ASM/${rel}.bin"
  mkdir -p "$(dirname "$out")"
  tmp="$(mktemp /tmp/fex32.XXXXXX)"
  { printf "BITS 32\norg 10000h\nmov eax, 0x17\nmov ds, ax\nmov es, ax\n"; cat "/fex/32Bit_ASM/$rel"; printf "\nret\n"; } > "$tmp"
  nasm -i "/fex/32Bit_ASM/$dir/" "$tmp" -o "$out"
  rm -f "$tmp"
' _ {}
EOF
fi

echo "$STAMP_VAL" > "$STAMP"
echo "fex-asm: assembled $EXPECTED .asm tests"
