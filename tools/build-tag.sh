#!/usr/bin/env bash
# Prints the DLLs' ARMOR_BUILD_TAG: a content hash of every input that shapes translated code or the
# .armorcache layout, so `.armorcache` files survive a rebuild that changed nothing they depend on (docs,
# READMEs, tests, tools, host glue). `diskcache::DEFAULT_BUILD_TAG` mixes it with FORMAT_VERSION,
# CODEGEN_REV and the ABI offsets; tools/build-armor-dll.sh and crates/armor-wow64/build.sh export it
# unless ARMOR_BUILD_TAG is already set (tests, repro).
#
# Hashed (relative path + SHA-256 of each file, sorted by path):
#   crates/armor-core/src/**.rs, Cargo.toml          decode, IR, passes, ARM64 encoding, TSO policy
#   crates/armor-pdata/src/**.rs, Cargo.toml         .pdata frame proofs (relaxed orderings in code)
#   crates/armor-runtime/src/{cache,diskcache,glue,hints,host,knobs,rt}.rs, Cargo.toml
#                                                    compile options, hints, glue/ABI, features, knob
#                                                    defaults, .armorcache format
#   Cargo.lock's iced-x86 entry (version, checksum)  the decoder
# Not hashed: tests.rs / *_tests.rs files and tests/ directories, docs, tools, verify/, the DLL crates.
#
# Usage: tools/build-tag.sh   -> 16 hex digits
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"
if command -v sha256sum >/dev/null 2>&1; then
  sha() { sha256sum "$@"; }
else
  sha() { shasum -a 256 "$@"; }
fi
{
  find crates/armor-core/src crates/armor-pdata/src -type f -name '*.rs' \
    ! -name tests.rs ! -name '*_tests.rs' ! -path '*/tests/*'
  for f in cache diskcache glue hints host knobs rt; do echo "crates/armor-runtime/src/$f.rs"; done
  echo crates/armor-core/Cargo.toml
  echo crates/armor-pdata/Cargo.toml
  echo crates/armor-runtime/Cargo.toml
} | LC_ALL=C sort | {
  while IFS= read -r f; do
    printf '%s %s\n' "$f" "$(sha "$f" | cut -c1-64)"
  done
  # Only the decoder's lock entry: a verify/ dependency change must not move the tag.
  awk '/^\[\[package\]\]/{p=0} /^name = "iced-x86"$/{p=1} p' Cargo.lock
} | sha | cut -c1-16
