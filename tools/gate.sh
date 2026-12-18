#!/usr/bin/env bash
# Armor gate: run before every push. Exits non-zero on the first failure.
#
# Options:
#   --require-fex       Fail instead of skipping if FEX corpus or its runner is unavailable
#   --require-difffuzz  Fail instead of skipping if macOS arm64 + Rosetta is unavailable
#   --require-dlls      Fail instead of skipping if arm64ec/aarch64 Windows targets or clang are unavailable
#   --require-all       Enable all --require-* checks
#   -h, --help          Show this help
set -euo pipefail
cd "$(dirname "$0")/.."

REQUIRE_FEX=0
REQUIRE_DIFFFUZZ=0
REQUIRE_DLLS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --require-fex)      REQUIRE_FEX=1; shift ;;
    --require-difffuzz) REQUIRE_DIFFFUZZ=1; shift ;;
    --require-dlls)     REQUIRE_DLLS=1; shift ;;
    --require-all)      REQUIRE_FEX=1; REQUIRE_DIFFFUZZ=1; REQUIRE_DLLS=1; shift ;;
    -h|--help)          sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)                  echo "gate: unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
done
# Explicitly setting FEX_UNITTESTS_DIR requests the FEX corpus; never silently skip it.
if [ -n "${FEX_UNITTESTS_DIR:-}" ]; then
  REQUIRE_FEX=1
fi

PURE_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
tools/check-arm64ec-cfg.py --self-test >/dev/null
tools/check-arm64ec-cfg.py
nice -n 10 cargo fmt --all --check
nice -n 10 cargo fmt --manifest-path crates/armor-arm64ec/pure/Cargo.toml --check
nice -n 10 cargo clippy --workspace --all-targets -- -D warnings
nice -n 10 cargo clippy --manifest-path crates/armor-arm64ec/pure/Cargo.toml --target-dir "$PURE_TARGET_DIR" --all-targets -- -D warnings
nice -n 10 cargo test --workspace
nice -n 10 cargo test --manifest-path crates/armor-arm64ec/pure/Cargo.toml --target-dir "$PURE_TARGET_DIR"
# Fast FEX-Emu .asm corpus (~2 s once assembled; skips cleanly only when unrequested and FEX_UNITTESTS_DIR is unset).
if { [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "aarch64" ]; } || docker info >/dev/null 2>&1; then
  FEX_ASM_REQUIRE="$REQUIRE_FEX" verify/fex-asm/run.sh
elif [ "$REQUIRE_FEX" = "1" ]; then
  echo "gate: fex-asm required but neither native Linux arm64 nor Docker is available" >&2
  exit 1
else
  echo "gate: skipped fex-asm (docker unavailable)"
fi
# Fast Rosetta vs Armor difffuzz smoke across all 14 instruction sets (~1.5 s on macOS arm64).
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] && /usr/bin/arch -x86_64 /usr/bin/true >/dev/null 2>&1; then
  nice -n 10 cargo run --release -q -p difffuzz -- smoke --strict
elif [ "$REQUIRE_DIFFFUZZ" = "1" ]; then
  echo "gate: difffuzz smoke required but macOS arm64 + Rosetta is unavailable" >&2
  exit 1
else
  echo "gate: skipped difffuzz smoke (not macOS arm64 / no Rosetta)"
fi
# The Wine emulator DLL calls ntdll only through `ntdll!` (EC bodies, so a game's hook on an export can't send
# Armor to its NULL exit-thunk slot): its macro body is the one ntdll raw-dylib block.
if [ "$(grep -rn 'name = "ntdll"' crates/armor-arm64ec/src | wc -l)" -ne 1 ]; then
  grep -rn 'name = "ntdll"' crates/armor-arm64ec/src
  echo "gate: declare ntdll imports with ntdll! (crates/armor-arm64ec/src/lib.rs), not #[link(name = \"ntdll\")]"
  exit 1
fi
# The Wine emulator DLL (own workspace, arm64ec target + clang).
if rustup target list --installed 2>/dev/null | grep -q arm64ec-pc-windows-msvc && clang --target=arm64ec-pc-windows-msvc -x c -c /dev/null -o /dev/null 2>/dev/null; then
  (cd crates/armor-arm64ec && nice -n 10 cargo build --release -q)
  # The drop-in libarm64ecarmor.dll, FEX-free by default and the --proxy dev build: each checks 0 __chkstk
  # and its exact import table (default: ntdll.dll only; tools/build-armor-dll.sh).
  DLL_TMP="$(mktemp -d)"
  trap 'rm -rf "$DLL_TMP"' EXIT
  tools/build-armor-dll.sh "$DLL_TMP/standalone/libarm64ecarmor.dll" >/dev/null
  tools/build-armor-dll.sh --proxy "$DLL_TMP/proxy/libarm64ecarmor.dll" >/dev/null
elif [ "$REQUIRE_DLLS" = "1" ]; then
  echo "gate: armor-arm64ec DLL required but arm64ec-pc-windows-msvc target or clang is unavailable" >&2
  exit 1
else
  echo "gate: skipped armor-arm64ec (no arm64ec target or clang)"
fi
# The WoW64 CPU DLL (aarch64-pc-windows-msvc, rust-lld only) + its PE check (exports, imports, 0 __chkstk),
# default and standalone.
if rustup target list --installed 2>/dev/null | grep -q aarch64-pc-windows-msvc; then
  crates/armor-wow64/build.sh >/dev/null
  # FEX-free --standalone: same PE check + 0 __chkstk, and 0 libwow64fex in the file and imports.
  WOW64_TMP="$(mktemp -d)"
  trap 'rm -rf "${DLL_TMP:-}" "$WOW64_TMP"' EXIT
  crates/armor-wow64/build.sh --standalone "$WOW64_TMP/libwow64armor.dll" >/dev/null
elif [ "$REQUIRE_DLLS" = "1" ]; then
  echo "gate: armor-wow64 DLL required but aarch64-pc-windows-msvc target is unavailable" >&2
  exit 1
else
  echo "gate: skipped armor-wow64 DLL (no aarch64-pc-windows-msvc target)"
fi
echo "gate: all green"
