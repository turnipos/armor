#!/usr/bin/env bash
# Builds the ARM64EC emulator DLL on macOS (or Linux): rustc's arm64ec-pc-windows-msvc target + bundled rust-lld,
# clang for the LoadConfig object.
#   ./build.sh [--standalone]  -> out/libarm64ecarmor.dll: the drop-in (default-armor, no FEX): checked to
#                                 import only ntdll.dll and to call no __chkstk (tools/build-armor-dll.sh), + .sha256
#                                 out/armorprobe.dll: no default-armor (ARMOR_SHIM=armor|probe picks the mode)
#   ./build.sh --proxy         -> the above, plus the FEX proxy dev shims that statically import libarm64ecfex.dll:
#                                 out/armorshim.dll (proxy, trampolines), out/armorfwd.dll (DATA exports as PE
#                                 forwarders), out/libarm64ecarmor-proxy.dll (default-armor + FEX fallback)
#   rustup target add arm64ec-pc-windows-msvc    (once)
set -euo pipefail
cd "$(dirname "$0")"
here=$(pwd -P)
proxy=0
case ${1:-} in
  --proxy) proxy=1 ;;
  --standalone | "") ;;
  *)
    echo "usage: $0 [--standalone | --proxy]" >&2
    exit 2
    ;;
esac
mkdir -p out
../../tools/build-armor-dll.sh --standalone "$here/out/libarm64ecarmor.dll"
nice -n 10 cargo build --release --target-dir target/probe
cp target/probe/arm64ec-pc-windows-msvc/release/armorshim.dll out/armorprobe.dll
../../tools/check-pe-imports.sh out/armorprobe.dll ntdll.dll
if [[ $proxy == 1 ]]; then
  nice -n 10 cargo build --release --features proxy
  cp target/arm64ec-pc-windows-msvc/release/armorshim.dll out/armorshim.dll
  nice -n 10 cargo build --release --features forward-data,proxy --target-dir target/fwd
  cp target/fwd/arm64ec-pc-windows-msvc/release/armorshim.dll out/armorfwd.dll
  ../../tools/build-armor-dll.sh --proxy "$here/out/libarm64ecarmor-proxy.dll"
fi
ls -l out/*.dll
