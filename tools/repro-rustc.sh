#!/usr/bin/env bash
# RUSTC_WRAPPER for reproducible DLL builds (tools/build-armor-dll.sh). Cargo mixes the absolute path of path
# dependencies outside the workspace (armor-arm64ec is its own workspace; ../armor-core etc. are not members) into
# each crate's `-C metadata`, which changes symbol hashes and code layout per checkout directory. Replace it with a
# hash of the rustc arguments with the checkout path ($ARMOR_REPRO_ROOT) and cargo's path-derived `-<16 hex>`
# suffixes removed. Calls without `-C metadata` (version / print probes) pass through untouched.
set -euo pipefail
rustc=$1; shift
has=0
for a in "$@"; do
  case $a in metadata=*|-Cmetadata=*) has=1 ;; esac
done
if [ "$has" = 0 ]; then exec "$rustc" "$@"; fi
keep=()
for a in "$@"; do
  case $a in
    metadata=*|-Cmetadata=*|extra-filename=*|-Cextra-filename=*) ;;
    *) keep+=("$a") ;;
  esac
done
norm=$(printf '%s\n' "${keep[@]}" | sed -E -e "s#${ARMOR_REPRO_ROOT:?}#/armor#g" -e 's#-[0-9a-f]{16}([^0-9a-f]|$)#\1#g')
meta=$(printf '%s' "$norm" | shasum -a 256 | cut -c1-16)
out=()
for a in "$@"; do
  case $a in
    metadata=*) out+=("metadata=$meta") ;;
    -Cmetadata=*) out+=("-Cmetadata=$meta") ;;
    *) out+=("$a") ;;
  esac
done
exec "$rustc" "${out[@]}"
