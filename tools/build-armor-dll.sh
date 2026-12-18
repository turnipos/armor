#!/usr/bin/env bash
# Build the drop-in ARM64EC translator DLL (`libarm64ecarmor.dll`).
# Defaults to Armor mode + quiet logging when ARMOR_SHIM / ARMOR_SHIM_QUIET are
# unset.
#
# Default (also spelled --standalone): no FEX at all. Built with
# `--features default-armor` (the crate's default has no `proxy`), it must import
# only ntdll.dll (checked: tools/check-pe-imports.sh) and fails ProcessInit with
# a stderr line instead of falling back to FEX.
#
# --proxy: the dev build that statically imports libarm64ecfex.dll, keeping the
# ARMOR_SHIM=proxy escape hatch and the below-baseline FEX fallback.
#
# Usage:
#   ./tools/build-armor-dll.sh [--standalone | --proxy] [OUTPUT_PATH]
# Default output: crates/armor-arm64ec/out/libarm64ecarmor.dll (+ .sha256)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
STANDALONE=1
case "${1:-}" in
  --standalone) shift ;;
  --proxy)
    STANDALONE=0
    shift
    ;;
esac
OUT="${1:-$ROOT/crates/armor-arm64ec/out/libarm64ecarmor.dll}"
mkdir -p "$(dirname "$OUT")"
# Content hash of the codegen / .armorcache inputs (tools/build-tag.sh): a rebuild that changes none of them keeps
# every game's .armorcache warm.
export ARMOR_BUILD_TAG="${ARMOR_BUILD_TAG:-$("$ROOT/tools/build-tag.sh")}"
# ARMv8.4 host code (Armor's baseline already requires LSE, LSE2, LRCPC2, FlagM): LSE atomics instead of LL/SC
# loops, LDAPR, CRC32 for the .armorcache checksum. Stable rustc names only (`v8.4a`, `lse2` warn as unstable).
# Keep in sync with crates/armor-arm64ec/.cargo/config.toml and crates/armor-wow64/build.sh.
HOST_FEATURES="-Ctarget-feature=+lse,+rcpc,+rcpc2,+crc,+flagm"

if [ "$STANDALONE" = 1 ]; then
  TARGET_DIR=target/armor-dll-standalone
  FEATURES=(--no-default-features --features default-armor)
else
  TARGET_DIR=target/armor-dll
  FEATURES=(--features default-armor,proxy)
fi

(
  cd "$ROOT/crates/armor-arm64ec"
  # Reproducible paths: the checkout, cargo home and rustc sysroot get fixed names, so the DLL is
  # byte-identical from any directory (tools/link.sh adds /Brepro and drops the PDB; the wrapper makes cargo's
  # crate hashes path-independent).
  export RUSTC_WRAPPER="$ROOT/tools/repro-rustc.sh" ARMOR_REPRO_ROOT="$ROOT"
  export CARGO_ENCODED_RUSTFLAGS="$HOST_FEATURES"$'\x1f'"--remap-path-prefix=$ROOT=/armor"$'\x1f'"--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"$'\x1f'"--remap-path-prefix=$(rustc --print sysroot)=/rustc"
  nice -n 10 cargo build --release "${FEATURES[@]}" --target-dir "$TARGET_DIR" -q
)

cp "$ROOT/crates/armor-arm64ec/$TARGET_DIR/arm64ec-pc-windows-msvc/release/armorshim.dll" "$OUT"

# Verify native PE (MZ header, no Wine builtin/placeholder marker at offset 64).
python3 - "$OUT" <<'PY'
import sys
p = sys.argv[1]
hdr = open(p, "rb").read(128)
assert hdr[:2] == b"MZ", f"{p}: missing MZ header"
assert b"Wine builtin" not in hdr[64:128] and b"Wine placeholder" not in hdr[64:128], \
    f"{p}: unexpected Wine builtin marker at offset 64"
PY

# PE checks need llvm-objdump: 0 __chkstk calls always; 0 libarm64ecfex.dll imports when standalone.
OBJDUMP="$(command -v llvm-objdump || xcrun --find llvm-objdump 2>/dev/null || ls /opt/homebrew/opt/llvm/bin/llvm-objdump /usr/local/opt/llvm/bin/llvm-objdump 2>/dev/null | head -n1 || true)"
if [ -z "$OBJDUMP" ]; then
  echo "error: llvm-objdump not found (PATH, xcrun, Homebrew llvm): cannot verify $OUT" >&2
  exit 1
fi
CHKSTK="$("$OBJDUMP" -d "$OUT" | grep -c __chkstk || true)"
if [ "$CHKSTK" != "0" ]; then
  echo "error: $OUT contains $CHKSTK __chkstk references" >&2
  exit 1
fi
if [ "$STANDALONE" = 1 ]; then
  # Exactly ntdll.dll: never libarm64ecfex.dll (or anything else Wine may lack).
  "$ROOT/tools/check-pe-imports.sh" "$OUT" ntdll.dll
else
  "$ROOT/tools/check-pe-imports.sh" "$OUT" ntdll.dll libarm64ecfex.dll
fi

# Write a sibling .sha256 file (`sha256sum` format, basename only).
(
  cd "$(dirname "$OUT")"
  BASE="$(basename "$OUT")"
  shasum -a 256 "$BASE" > "${BASE}.sha256"
  cat "${BASE}.sha256"
)
ls -lh "$OUT"
