#!/usr/bin/env bash
# rustc's arm64ec target passes softintrin.lib explicitly (MSVC's ARM64EC intrinsics lib). We link no CRT/SDK libs,
# so drop it (and any other *.lib that is not ours) and call rustc's bundled LLD in link.exe mode.
# Logs the final command line to target/link-args.txt.
set -euo pipefail
LLD="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/rust-lld"
here=$(cd "$(dirname "$0")/.." && pwd)
args=()
filter() {
  case "$1" in
    softintrin.lib|*/softintrin.lib|kernel32.lib|advapi32.lib|ntdll.lib|userenv.lib|ws2_32.lib|bcrypt.lib|msvcrt.lib|vcruntime.lib|ucrt.lib|libcmt.lib) return 1 ;;
  esac
  return 0
}
for a in "$@"; do
  if [[ $a == @* ]]; then
    # response file (UTF-16 or UTF-8 from rustc): normalize to UTF-8 lines, filter, re-write
    f=${a#@}; out=$f.filtered
    if iconv -f UTF-16 -t UTF-8 "$f" >/dev/null 2>&1 && head -c2 "$f" | od -An -tx1 | grep -q 'ff fe\|fe ff'; then
      iconv -f UTF-16 -t UTF-8 "$f" > "$out.tmp"
    else cp "$f" "$out.tmp"; fi
    : > "$out"
    while IFS= read -r line; do l=${line//\"/}; filter "$l" && printf '%s\n' "$line" >> "$out"; done < "$out.tmp"
    rm -f "$out.tmp"; args+=("@$out")
  else
    filter "$a" && args+=("$a")
  fi
done
mkdir -p "$here/target"; printf '%s\n' "${args[@]}" > "$here/target/link-args.txt"
# Reproducible: /Brepro drops the timestamp, and /DEBUG:NONE (last, so it wins over rustc's /DEBUG) skips the PDB,
# whose object paths would otherwise change the PE debug hash from checkout to checkout.
exec "$LLD" -flavor link /Brepro "${args[@]}" /DEBUG:NONE
