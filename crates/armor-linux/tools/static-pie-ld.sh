#!/usr/bin/env bash
# Linker for a static-PIE armor-linux (docs/linux-elf.md §2.2). The musl target spec has no static-PIE output kind, so
# rustc links a static ET_EXEC at 0x200000 with crt1.o, right where non-PIE x86-64 guests load. This wrapper takes the
# same rust-lld command line and swaps in musl's self-relocating start file (rcrt1.o), the PIC crtbegin/crtend, and
# `-static -pie --no-dynamic-linker`: an ET_DYN with no PT_INTERP that Linux loads at arm64 ELF_ET_DYN_BASE (2/3 of VA).
set -euo pipefail
lld=${RUST_LLD:-$(ls "$(rustc --print sysroot)"/lib/rustlib/*/bin/rust-lld | head -1)}
args=()
for a in "$@"; do
  case $a in
    */self-contained/crt1.o) args+=("${a%crt1.o}rcrt1.o") ;;
    */self-contained/crtbegin.o) args+=("${a%crtbegin.o}crtbeginS.o") ;;
    */self-contained/crtend.o) args+=("${a%crtend.o}crtendS.o") ;;
    -static) args+=(-static -pie --no-dynamic-linker) ;;
    *) args+=("$a") ;;
  esac
done
# rustc already passes `-flavor gnu` for the ld.lld flavor.
exec "$lld" "${args[@]}"
