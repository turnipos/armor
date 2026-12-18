#!/usr/bin/env bash
# Linker for aarch64-pc-windows-msvc on a non-Windows host: rustc's bundled LLD in link.exe mode. Drops every
# Windows SDK/CRT .lib rustc names except its own raw-dylib *_imports.lib (we link no CRT) and logs the command to
# $ARMOR_WOW64_LINK_LOG (default target/link-args.txt).
set -euo pipefail
LLD="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/rust-lld"
here=$(cd "$(dirname "$0")/.." && pwd)
log=${ARMOR_WOW64_LINK_LOG:-$here/target/link-args.txt}
args=()
keep() {
  case "$1" in
    *_imports.lib) return 0 ;;  # rustc's raw-dylib import libraries (ntdll, wow64)
    /DEF:*/lib.def) return 1 ;;  # rustc's export list (every #[no_mangle] item); libwow64armor.def is the one
    *.lib|/DEFAULTLIB:*|/defaultlib:*) return 1 ;;
  esac
  return 0
}
for a in "$@"; do
  if [[ $a == @* ]]; then
    f=${a#@}; out=$f.filtered
    if head -c2 "$f" | od -An -tx1 | grep -q 'ff fe\|fe ff'; then
      iconv -f UTF-16 -t UTF-8 "$f" > "$out.tmp"
    else cp "$f" "$out.tmp"; fi
    : > "$out"
    while IFS= read -r line; do l=${line//\"/}; keep "$l" && printf '%s\n' "$line" >> "$out"; done < "$out.tmp"
    rm -f "$out.tmp"; args+=("@$out")
  else
    keep "$a" && args+=("$a")
  fi
done
mkdir -p "$(dirname "$log")"; printf '%s\n' "${args[@]}" > "$log"
# Reproducible: /Brepro drops the timestamp, and /DEBUG:NONE (last, so it wins over rustc's /DEBUG) skips the PDB,
# whose object paths would otherwise change the PE debug hash from checkout to checkout.
exec "$LLD" -flavor link /Brepro "${args[@]}" /DEBUG:NONE
