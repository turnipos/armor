#!/usr/bin/env bash
# Phase 5c live: Debian amd64 Wine 10 (wine64) on armor-linux in one arm64 container (docs/linux-elf.md §10).
# Builds the static-PIE binary, a RootFS with the amd64 glibc + coreutils/dash + wine64 and its libraries
# (`apt-get download`, network needed, ~200 MB), then: wineboot --init, cmd /c echo + ver, reg query,
# wineserver -k; with and without ARMOR_LINUX_CACHE. Prints one timing table, removes the container.
#   crates/armor-linux/tools/docker-wine.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
C=armor-linux-wine IMG=${IMG:-armor-qemu-oracle:latest}
W=$(mktemp -d /tmp/armor-linux-wine.XXXXXX)
trap 'docker rm -f $C >/dev/null 2>&1 || true; rm -rf "$W"' EXIT
"$HERE/build.sh" "$W/armor-linux"
docker run -d --name $C --memory 4g --cpus 4 -v "$W:/w" --entrypoint sleep "$IMG" infinity >/dev/null
docker exec -w /w $C bash -euo pipefail -c '
mkdir -p root/lib/x86_64-linux-gnu root/lib64 debs
cp -a /usr/x86_64-linux-gnu/lib/. root/lib/x86_64-linux-gnu/
ln -sfn /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 root/lib64/ld-linux-x86-64.so.2
dpkg --add-architecture amd64; apt-get update -qq >/dev/null
(cd debs && apt-get download -qq coreutils:amd64 dash:amd64 libselinux1:amd64 libpcre2-8-0:amd64 libacl1:amd64 \
  libattr1:amd64 libcap2:amd64 libgmp10:amd64 libssl3t64:amd64 libzstd1:amd64 zlib1g:amd64 libz-mingw-w64 fonts-wine \
  >/dev/null)
mkdir -p debs/partial
apt-get install -y -qq --download-only --no-install-recommends -o Dir::Cache::archives=/w/debs wine64:amd64 >/dev/null
for d in debs/*_amd64.deb debs/*_all.deb; do dpkg-deb -x $d root; done
ln -sfn usr/bin root/bin
F="./armor-linux --rootfs /w/root"
for mode in off on; do
  [ $mode = on ] && export ARMOR_LINUX_CACHE=/tmp/fc || unset ARMOR_LINUX_CACHE
  for run in 1 2; do
    rm -rf /tmp/wpfx; export WINEPREFIX=/tmp/wpfx WINEDLLPATH=/usr/x86_64-w64-mingw32/lib WINEDEBUG=-all
    # wineboot exits 53 on a fresh prefix: its first process (start.exe) misses zlib1.dll before it is copied.
    t() { local n=$1; shift; local s=$EPOCHREALTIME rc=0; timeout 600 "$@" > /tmp/out 2>&1 || rc=$?
          awk -v a=$s -v b=$EPOCHREALTIME -v n="$n" -v rc=$rc -v m="cache $mode, run $run" \
              "BEGIN{printf \"%-16s %-20s rc=%d %6.2f s\n\", m, n, rc, b-a}"; }
    t "wineboot --init" $F /usr/lib/wine/wine64 wineboot --init
    # Debian splits MinGW zlib1.dll (needed by user32) out of Wine; a Windows install has it in system32.
    cp root/usr/x86_64-w64-mingw32/lib/zlib1.dll /tmp/wpfx/drive_c/windows/system32/
    t "cmd /c echo+ver" $F /usr/lib/wine/wine64 cmd /c "echo hello from cmd.exe under armor & ver"
    grep -q "hello from cmd.exe under armor" /tmp/out || { echo "FAIL cmd"; cat /tmp/out; exit 1; }
    t "reg query" $F /usr/lib/wine/wine64 reg query "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion" /v ProductName
    grep -q "Windows 10" /tmp/out || { echo "FAIL reg"; cat /tmp/out; exit 1; }
    t "wineserver -k" $F /usr/lib/wine/wineserver64 -k
  done
done
echo "wine: all green"'
