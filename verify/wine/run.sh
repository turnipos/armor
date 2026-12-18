#!/usr/bin/env bash
# Wine-in-Docker harness for these tests. Own container armor-wt-run and prefix volume armor-wt-pfx.
# Inputs (README.md, "Setup"): an arm64 Linux image with Wine's runtime libraries (ARMOR_WINE_IMAGE, default
# armor-wine-rootfs) and a volume holding an ARM64EC Wine/Proton tree with files/bin/wine (ARMOR_PROTON_VOLUME,
# default armor-proton; mounted read-only). arm64, software TSO (no-hwtso.json), --memory 4g, no network.
#   ./run.sh up | init | down | purge
#   ./run.sh sel fex|shim|armor       registry Wow64\{amd64,x86} → FEX / armorshim / libarm64ecarmor+libwow64armor
#   ./run.sh wine [ENV=V…] -- ARGS    wine ARGS as uid $WUID (default 1000)
#   ./run.sh sh CMD                   shell command as uid $WUID
# Also mounts llvm-mingw at /t and src/ at /src so build.sh compiles in this same container when it is up.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
C=armor-wt-run IMG=${ARMOR_WINE_IMAGE:-armor-wine-rootfs} PROTON_VOL=${ARMOR_PROTON_VOLUME:-armor-proton}
WUID=${WUID:-1000}
SEC=${SEC:-$HERE/../../tools/no-hwtso.json}
DLLDIR=${DLLDIR:-$(cd "$(dirname "$0")/../../crates/armor-arm64ec" && pwd)/out}
if [ -z "${WOW64_DLLDIR:-}" ]; then
  WOW64_OUT=$(cd "$(dirname "$0")/../../crates/armor-wow64" && pwd)/out
  if [ -f "$WOW64_OUT/standalone/libwow64armor.dll" ] &&
     { [ ! -f "$WOW64_OUT/libwow64armor.dll" ] || [ ! "$WOW64_OUT/libwow64armor.dll" -nt "$WOW64_OUT/standalone/libwow64armor.dll" ]; }; then
    WOW64_DLLDIR=$WOW64_OUT/standalone
  else
    WOW64_DLLDIR=$WOW64_OUT
  fi
fi
mkdir -p "$DLLDIR" "$WOW64_DLLDIR"
envs=(-e HOME=/home/wine -e WINEPREFIX=/home/wine/pfx -e "WINEDEBUG=${WINEDEBUG:--all,err+module}" -e XDG_RUNTIME_DIR=/tmp
      -e WINEDLLOVERRIDES="mscoree,mshtml,winemenubuilder.exe=d")
as_user() { docker exec -i -u $WUID:$WUID "${envs[@]}" "$@"; }
case ${1:-} in
up)
  : "${LLVM_MINGW_DIR:?set LLVM_MINGW_DIR to an llvm-mingw (ucrt, aarch64 Linux host) release directory}"
  docker volume create armor-wt-pfx >/dev/null
  docker rm -f $C >/dev/null 2>&1 || true
  docker run -d --init --name $C --platform linux/arm64 --memory 4g --cpus ${CPUS:-4} --security-opt "seccomp=$SEC" \
    --network none --tmpfs /tmp:mode=1777 --shm-size 256m -v "$PROTON_VOL:/p:ro" -v armor-wt-pfx:/home/wine \
    -v "$DLLDIR:/shim:ro" -v "$WOW64_DLLDIR:/wow64:ro" -v "$HERE/bins:/w:ro" -v "$HERE/src:/src:ro" \
    -v "$HERE/bins:/out" -v "$LLVM_MINGW_DIR:/t:ro" \
    "$IMG" sh -c "chown $WUID:$WUID /home/wine; exec sleep infinity" >/dev/null
  docker exec -d -u $WUID:$WUID "${envs[@]}" $C /p/files/bin/wineserver -p
  echo "up: $C" ;;
init)
  as_user $C sh -c '[ -f /home/wine/pfx/system.reg ] || /p/files/bin/wine wineboot -u >/dev/null 2>&1; ls /home/wine/pfx' ;;
sel)
  case $2 in
    armor) v=libarm64ecarmor.dll; w=libwow64armor.dll ;;
    shim)  v=armorshim.dll;       w=libwow64armor.dll ;;
    fex)   v=libarm64ecfex.dll;   w=libwow64fex.dll ;;
    *)     v=$2;                  w="" ;;
  esac
  as_user $C sh -c "S=/home/wine/pfx/drive_c/windows/system32
    for d in /shim/*.dll /wow64/*.dll; do [ -f \"\$d\" ] && cp \"\$d\" \"\$S/\"; done
    /p/files/bin/wine reg add 'HKLM\\Software\\Microsoft\\Wow64\\amd64' /ve /t REG_SZ /d $v /f /reg:64 >/dev/null
    /p/files/bin/wine reg query 'HKLM\\Software\\Microsoft\\Wow64\\amd64' /reg:64 | tr -d '\r' | grep -i REG_SZ
    if [ -n '$w' ]; then
      /p/files/bin/wine reg add 'HKLM\\Software\\Microsoft\\Wow64\\x86' /ve /t REG_SZ /d $w /f /reg:64 >/dev/null
      /p/files/bin/wine reg query 'HKLM\\Software\\Microsoft\\Wow64\\x86' /reg:64 | tr -d '\r' | grep -i REG_SZ
    fi" ;;
wine)
  shift; e=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do e+=(-e "$1"); shift; done; shift
  docker exec -i -u $WUID:$WUID "${envs[@]}" ${e[@]+"${e[@]}"} -w /home/wine $C /p/files/bin/wine "$@" ;;
sh)
  shift; docker exec -i -u $WUID:$WUID "${envs[@]}" -w /home/wine $C sh -c "$*" ;;
down) docker rm -f $C >/dev/null 2>&1 || true ;;
purge) docker rm -f $C >/dev/null 2>&1 || true; docker volume rm armor-wt-pfx >/dev/null 2>&1 || true ;;
*) sed -n '2,10p' "$0"; exit 2 ;;
esac
