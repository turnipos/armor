#!/usr/bin/env bash
# Build armor-linux as a static-PIE aarch64 Linux binary and check it: ET_DYN, EM_AARCH64, no PT_INTERP, lowest
# PT_LOAD at 0. The binary is stripped and byte-reproducible: the same bytes from any checkout directory (the
# checkout, CARGO_HOME and the toolchain sysroot are remapped, tools/repro-rustc.sh takes the checkout path out of
# cargo's -C metadata, no GNU build-id), docs/linux-elf.md §2.2.
#   crates/armor-linux/build.sh [OUT]      (default target/aarch64-unknown-linux-musl/release/armor-linux)
#   ARMOR_LINUX_SYMBOLS=1 build.sh [OUT]   keep the symbol table (ARMOR_SAMPLE + gdb `info symbol`)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
# Physical paths: cargo hands rustc canonical ones (macOS /tmp is /private/tmp), and the remap and
# tools/repro-rustc.sh must name the same prefix or the crate hashes depend on where the checkout lives.
ROOT=$(cd "$HERE/../.." && pwd -P)
T=aarch64-unknown-linux-musl
rustup target list --installed | grep -x $T >/dev/null || rustup target add $T
cd "$ROOT"
SYSROOT=$(rustc --print sysroot)
STRIP="-C strip=symbols"; [ -n "${ARMOR_LINUX_SYMBOLS:-}" ] && STRIP="-C strip=debuginfo"
REMAP="--remap-path-prefix=$ROOT=/armor --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
REMAP="$REMAP --remap-path-prefix=$SYSROOT=/rustc"
RUSTC_WRAPPER="$ROOT/tools/repro-rustc.sh" ARMOR_REPRO_ROOT="$ROOT" \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER="$HERE/tools/static-pie-ld.sh" \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C linker-flavor=ld.lld -C relocation-model=pic $STRIP \
-C target-feature=+lse,+rcpc,+rcpc2,+crc,+flagm -C link-arg=--build-id=none $REMAP" \
  nice -n 10 cargo build -q -p armor-linux --release --target $T
BIN=target/$T/release/armor-linux
python3 - "$BIN" <<'PY'
import struct, sys
b = open(sys.argv[1], 'rb').read()
assert b[:4] == b'\x7fELF' and b[4] == 2, 'not ELF64'
ety, mach = struct.unpack_from('<HH', b, 16)
phoff, = struct.unpack_from('<Q', b, 32)
phnum, = struct.unpack_from('<H', b, 56)
types = [struct.unpack_from('<I', b, phoff + i * 56)[0] for i in range(phnum)]
lo = min(struct.unpack_from('<Q', b, phoff + i * 56 + 16)[0] for i in range(phnum) if types[i] == 1)
problems = []
if ety != 3: problems.append(f'e_type {ety}, want 3 (ET_DYN)')
if mach != 183: problems.append(f'e_machine {mach}, want 183 (aarch64)')
if 3 in types: problems.append('has PT_INTERP')
if lo != 0: problems.append(f'lowest PT_LOAD {lo:#x}, want 0 (relocatable)')
if problems: sys.exit('build.sh: ' + '; '.join(problems))
import hashlib
print(f'{sys.argv[1]}: static-pie ok (ET_DYN, aarch64, no PT_INTERP, {len(b)} bytes, sha256 {hashlib.sha256(b).hexdigest()})')
PY
if [ $# -ge 1 ]; then cp "$BIN" "$1"; fi
