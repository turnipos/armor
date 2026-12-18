#!/usr/bin/env bash
# Builds every src/*.c into bins/<name>.exe (x86_64, or i686 for wow64_*.c; dynamic UCRT) with the pinned llvm-mingw.
# Uses the test container armor-wt-run when it is up (one container at a time), else a throwaway one (--memory 4g,
# removed on exit).
#   ./build.sh            all tests
#   ./build.sh NAME…      only these (no .c)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/bins"
names=("$@")
[ ${#names[@]} -gt 0 ] || names=($(cd "$HERE/src" && LC_ALL=C ls *.c | sed 's/\.c$//'))
if [ "$(docker inspect -f '{{.State.Running}}' armor-wt-run 2>/dev/null)" = true ]; then run=(docker exec -i armor-wt-run)
else run=(docker run --rm --name armor-wt-cc --platform linux/arm64 --memory 4g --network none \
  -v "${LLVM_MINGW_DIR:?set LLVM_MINGW_DIR to an llvm-mingw (ucrt, aarch64 Linux host) release directory}:/t:ro" -v "$HERE/src:/src:ro" -v "$HERE/bins:/out" "${ARMOR_WINE_IMAGE:-armor-wine-rootfs}"); fi
"${run[@]}" sh -uc '
  rc=0
  for n in "$@"; do
    libs=""; case $n in recv_into_code) libs="-lws2_32 -lntdll";; *) libs="-lntdll";; esac
    case $n in
      wow64_*) cc=/t/bin/i686-w64-mingw32-clang ;;
      *)       cc=/t/bin/x86_64-w64-mingw32-clang ;;
    esac
    "$cc" -O2 -Wall -Wno-unused-function -o "/out/$n.exe" "/src/$n.c" $libs || rc=1
  done
  exit $rc' sh "${names[@]}"
ls -l "$HERE/bins/"
