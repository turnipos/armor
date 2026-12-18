#!/usr/bin/env bash
# Builds libwow64armor.dll (Wine's WoW64 CPU DLL) on macOS or Linux: rustc's aarch64-pc-windows-msvc target +
# bundled rust-lld, no CRT, no clang. Then verifies the PE (machine, exports, imports, no __chkstk, no Wine builtin
# marker) with examples/pecheck.rs.
#   rustup target add aarch64-pc-windows-msvc     (once; rust-toolchain.toml lists it)
#   ./build.sh                  -> out/libwow64armor.dll (ARMOR_WOW64 unset = proxy to libwow64fex.dll)
#   ./build.sh --default-armor  -> same file, ARMOR_WOW64 unset = armor
#   ./build.sh --standalone [OUT] -> FEX-free: --no-default-features --features default-armor (no proxy code),
#                                    own target dir; also checks 0 `libwow64fex` in the file and imports
set -euo pipefail
cd "$(dirname "$0")"
here=$(pwd)
target=aarch64-pc-windows-msvc
features=()
standalone=0
target_dir=target
dll=$here/out/libwow64armor.dll
map=$here/out/libwow64armor.map
case ${1:-} in
  --default-armor) features=(--features default-armor); shift ;;
  --standalone)
    standalone=1
    features=(--no-default-features --features default-armor)
    target_dir=target/standalone
    shift
    ;;
esac
if [[ $standalone == 1 ]]; then
  # Optional OUTPUT_PATH; default keeps the default build's out/libwow64armor.dll untouched.
  dll=${1:-out/standalone/libwow64armor.dll}
  [[ $dll == /* ]] || dll="$here/$dll"
  map="${dll%.dll}.map"
fi
mkdir -p out target "$(dirname "$dll")"

export CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER="$here/tools/link.sh"
export ARMOR_WOW64_LINK_LOG="$here/target/link-args.txt"
# Content hash of the codegen / .armorcache inputs (tools/build-tag.sh), not the git SHA.
export ARMOR_BUILD_TAG="${ARMOR_BUILD_TAG:-$(../../tools/build-tag.sh)}"
# The workspace's release profile keeps debug info and unwinding; the DLL wants neither.
export CARGO_PROFILE_RELEASE_PANIC=abort CARGO_PROFILE_RELEASE_LTO=true CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
       CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_OPT_LEVEL=2

# Reproducible paths: the checkout, cargo home and rustc sysroot get fixed names, so the DLL is byte-identical from
# any directory (tools/link.sh adds /Brepro for the timestamp/GUID).
# ARMv8.4 host code (as tools/build-armor-dll.sh): LSE atomics, LDAPR, CRC32.
export CARGO_ENCODED_RUSTFLAGS="-Ctarget-feature=+lse,+rcpc,+rcpc2,+crc,+flagm"$'\x1f'"--remap-path-prefix=$(cd ../.. && pwd -P)=/armor"$'\x1f'"--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"$'\x1f'"--remap-path-prefix=$(rustc --print sysroot)=/rustc"

# Lints for the Windows-only code the host workspace never compiles.
nice -n 10 cargo clippy -q --release --target $target --target-dir "$target_dir" ${features[@]+"${features[@]}"} -- -D warnings

nice -n 10 cargo rustc -q --release --target $target --target-dir "$target_dir" --crate-type cdylib ${features[@]+"${features[@]}"} -- \
  -C link-arg=/NOENTRY -C link-arg=/NODEFAULTLIB -C link-arg=/DEF:"$here/libwow64armor.def" \
  -C link-arg=/MAP:"$map"
cp "$target_dir/$target/release/libwow64armor.dll" "$dll"

nice -n 10 cargo run -q --example pecheck -- "$dll" "$map"
if [[ $standalone == 1 ]]; then
  # No FEX anywhere: no libwow64fex name (ASCII or UTF-16LE, the proxy path is built at runtime) and no
  # LdrLoadDll import (only the proxy loads a DLL), so no import or fallback either.
  python3 - "$dll" <<'PY'
import sys
b = open(sys.argv[1], "rb").read().lower()
bad = [(n, b.count(p)) for n, p in (
    ("libwow64fex", b"libwow64fex"),
    ("libwow64fex (UTF-16)", "libwow64fex".encode("utf-16le")),
    ("LdrLoadDll", b"ldrloaddll"),
) if b.count(p)]
if bad:
    sys.exit(f"build: standalone {sys.argv[1]} names FEX / loads DLLs: {bad}")
PY
  echo "libwow64fex: 0 in file and imports (no LdrLoadDll either)"
fi
ls -l "$dll"
