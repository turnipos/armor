#!/usr/bin/env bash
# Phase 5e live: a public x86-64 GE-Proton (classic WoW64: i386 + x86-64 Wine loaders) on armor-linux in one arm64
# container (docs/linux-elf.md §10). RootFS: a minimal Debian 13 amd64 + i386 package set for Wine and the EAC
# runtime (no python, no Steam Linux Runtime) unpacked with `apt-get --download-only` + `dpkg-deb`.
# Then: wineboot --init, 64-bit and 32-bit cmd.exe, with ARMOR_LINUX_CACHE; with an EAC game folder, its
# start_protected_game.exe with Proton's EasyAntiCheat runtime, and (GAME3D) a D3D11 game's first frame, on the
# container's own arm64 Xorg (dummy driver, 60 Hz).
#   PROTON_TGZ=/path/GE-Proton9-27.tar.gz [EAC_RUNTIME=<dir with v2/>] [EAC_GAME=<game folder>] \
#     [EAC_APPID=438100] [EAC_EXE=start_protected_game.exe] [GAME3D=<DRM-free D3D11 game> GAME3D_EXE=<its .exe>] \
#     crates/armor-linux/tools/docker-proton.sh          everything, then removes the container and scratch
#   KEEP=1 ...                                         keeps container `armor-linux-proton` and its /w for iterating
#   SHOTS=<host dir> ...                               copies the EAC screenshots there before the scratch goes
# EAC_RUNTIME and EAC_GAME are mounted read-only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
C=armor-linux-proton IMG=${IMG:-armor-qemu-oracle:latest}
: "${PROTON_TGZ:?PROTON_TGZ=<GE-Proton*.tar.gz>}"
W=$(mktemp -d /tmp/armor-linux-proton.XXXXXX)
[ -n "${KEEP:-}" ] || trap 'docker rm -f $C >/dev/null 2>&1 || true; rm -rf "$W"' EXIT
"$HERE/build.sh" "$W/armor-linux"
M=(-v "$W:/w" -v "$(cd "$(dirname "$PROTON_TGZ")" && pwd):/dl:ro")
[ -n "${EAC_RUNTIME:-}" ] && M+=(-v "$EAC_RUNTIME:/eacrt:ro")
[ -n "${EAC_GAME:-}" ] && M+=(-v "$EAC_GAME:/game:ro")
[ -n "${GAME3D:-}" ] && M+=(-v "$GAME3D:/game3d:ro")
docker run -d --name $C --memory 4g --cpus 4 "${M[@]}" --entrypoint sleep "$IMG" infinity >/dev/null
docker exec -w /w -e TGZ="$(basename "$PROTON_TGZ")" $C bash -euo pipefail -c '
export DEBIAN_FRONTEND=noninteractive
# coreutils/dash/python3 conflict with the arm64 ones apt sees as installed: fetched as plain debs. python3 runs
# GE-Proton'"'"'s own `proton` script for the EAC run, as Steam does.
CORE="coreutils dash libselinux1 libpcre2-8-0 libacl1 libattr1 libcap2 libgmp10 libssl3t64 libzstd1 zlib1g
 python3-minimal python3.13-minimal libpython3.13-minimal libpython3.13-stdlib python3 libpython3-stdlib python3.13
 libexpat1 libffi8 libbz2-1.0 liblzma5 libncursesw6 libtinfo6 libreadline8t64 libsqlite3-0 libuuid1 libdb5.3t64"
AMD64="libstdc++6 libgcc-s1 zlib1g libssl3t64 ca-certificates
 libfreetype6 libfontconfig1 fonts-dejavu-core libgnutls30t64 libx11-6 libx11-xcb1 libxext6 libxrender1 libxrandr2
 libxi6 libxcursor1 libxcomposite1 libxinerama1 libxfixes3 libxxf86vm1 libxkbcommon0 libwayland-client0
 libwayland-egl1 libwayland-cursor0 libvulkan1 mesa-vulkan-drivers libgl1 libegl1 libgbm1 libdbus-1-3 libudev1
 libasound2t64 libpulse0 libsdl2-2.0-0 libgssapi-krb5-2 libkrb5-3 libcurl4t64 libpcap0.8t64 libusb-1.0-0 libxml2
 libnss3 libcups2t64 libsm6 libice6 libglib2.0-0t64"
I386="libc6 libgcc-s1 libstdc++6 zlib1g libfreetype6 libfontconfig1 libgnutls30t64 libx11-6 libx11-xcb1 libxext6
 libxrender1 libxrandr2 libxi6 libxcursor1 libxcomposite1 libxinerama1 libxfixes3 libxxf86vm1 libxkbcommon0 libvulkan1
 mesa-vulkan-drivers libgl1 libegl1 libdbus-1-3 libudev1 libasound2t64 libpulse0 libsdl2-2.0-0 libusb-1.0-0
 libgssapi-krb5-2"
dpkg --add-architecture amd64; dpkg --add-architecture i386; apt-get update -qq >/dev/null
apt-get install -y -qq --no-install-recommends xserver-xorg-core xserver-xorg-video-dummy x11-apps netpbm >/dev/null 2>&1
# Xorg'"'"'s dummy driver at 60 Hz: Xvfb'"'"'s modes have no dot clock, Wine reports 0 Hz and DXVK divides by it.
cat > /w/xdummy.conf <<XC
Section "Device"
  Identifier "d"
  Driver "dummy"
  VideoRam 256000
EndSection
Section "Monitor"
  Identifier "m"
  HorizSync 28-80
  VertRefresh 48-75
  Modeline "1280x720" 74.25 1280 1390 1430 1650 720 725 730 750 +hsync +vsync
EndSection
Section "Screen"
  Identifier "s"
  Device "d"
  Monitor "m"
  DefaultDepth 24
  SubSection "Display"
    Depth 24
    Modes "1280x720"
  EndSubSection
EndSection
XC
mkdir -p debs/partial root/usr/bin root/usr/sbin root/usr/lib root/usr/lib64
for d in bin sbin lib lib64; do ln -sfn usr/$d root/$d; done
(cd debs && apt-get download -qq $(for p in $CORE; do printf "%s:amd64 " $p; done) media-types tzdata netbase >/dev/null)
apt-get install -y -qq --download-only --no-install-recommends -o Dir::Cache::archives=/w/debs \
  $(for p in $AMD64; do printf "%s:amd64 " $p; done) $(for p in $I386; do printf "%s:i386 " $p; done) >/dev/null
for d in debs/*_amd64.deb debs/*_i386.deb debs/*_all.deb; do dpkg-deb --fsys-tarfile $d | tar -x --keep-directory-symlink -C root; done
echo "rootfs: $(du -sm root | cut -f1) MB, $(ls debs/*.deb | wc -l) packages"
mkdir -p proton && tar xzf /dl/$TGZ -C proton --strip-components=1
'
[ -n "${KEEP:-}" ] && { echo "kept: docker exec -w /w $C ... (scratch $W)"; exit 0; }
rc=0
docker exec -w /w -e APPID="${EAC_APPID:-438100}" -e EXE="${EAC_EXE:-start_protected_game.exe}" \
  -e GAME3D_EXE="${GAME3D_EXE:-}" $C bash -uo pipefail -c '
F="/w/armor-linux --rootfs /w/root"
P=/w/proton/files
export WINEPREFIX=/tmp/ppfx WINEDEBUG=-all LD_LIBRARY_PATH=$P/lib64:$P/lib ARMOR_LINUX_CACHE=/tmp/fc
t() { local n=$1; shift; local s=$EPOCHREALTIME rc=0; timeout 900 "$@" > /tmp/out 2>&1 || rc=$?
      awk -v a=$s -v b=$EPOCHREALTIME -v n="$n" -v rc=$rc "BEGIN{printf \"%-28s rc=%-3d %7.2f s\n\", n, rc, b-a}"; }
fail=0
t "wineboot --init" $F $P/bin/wine64 wineboot --init
t "cmd.exe (x86-64)" $F $P/bin/wine64 cmd /c "echo hello64 & ver"
grep -q hello64 /tmp/out || { echo "FAIL cmd64"; tail -5 /tmp/out; fail=1; }
# With no wineserver running: the i386 loader starts it itself (fork + exec in what i386 Wine leaves of 4 GiB).
$F $P/bin/wineserver -k >/dev/null 2>&1; sleep 1
t "cmd.exe (i386 loader)" $F $P/bin/wine C:\\windows\\syswow64\\cmd.exe /c "echo hello32"
grep -q hello32 /tmp/out || { echo "FAIL cmd32"; tail -5 /tmp/out; fail=1; }
t "reg query" $F $P/bin/wine64 reg query "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion" /v ProductName
grep -q "Windows 10" /tmp/out || { echo "FAIL reg"; tail -5 /tmp/out; fail=1; }
t "cmd.exe warm cache" $F $P/bin/wine64 cmd /c "echo hello64"
(Xorg :99 -config /w/xdummy.conf -noreset -nolisten tcp -logfile /tmp/xorg.log >/dev/null 2>&1 &); sleep 3
shot() { xwd -root -display :99 2>/dev/null | xwdtopnm 2>/dev/null | pnmtopng > "$1" 2>/dev/null; }
colours() { xwd -root -display :99 2>/dev/null | xwdtopnm 2>/dev/null | ppmhist -noheader 2>/dev/null | wc -l; }
mkdir -p /tmp/compat /tmp/steam
if [ -d /game3d ]; then
  # A D3D11 game through the proton script (DXVK on lavapipe): seconds to its first frame of >= 16 colours.
  s=$(date +%s)
  (cd /game3d && DISPLAY=:99 ARMOR_STATS=1 STEAM_COMPAT_DATA_PATH=/tmp/compat STEAM_COMPAT_CLIENT_INSTALL_PATH=/tmp/steam \
    SteamGameId=0 SteamAppId=0 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
    timeout 480 $F /usr/bin/python3 /w/proton/proton run "/game3d/$GAME3D_EXE" > /w/game3d.log 2>&1 &)
  ff=""
  # A fresh prefix (default_pfx copy + wineboot under emulation) comes first: up to 7 minutes.
  for i in $(seq 1 90); do sleep 5; c=$(colours); [ "$c" -ge 16 ] && { ff=$(( $(date +%s) - s )); shot /w/eac-game3d.png; break; }; done
  [ -n "$ff" ] && echo "3d game: first frame after $ff s ($c colours)" || { echo "FAIL 3d game: no frame"; fail=1
    find /tmp/compat -name Player.log -exec tail -5 {} \; 2>/dev/null; grep -v "fixme\|ALSA" /w/game3d.log | tail -5; }
  for p in $(pidof wineserver); do kill -TERM $p; done 2>/dev/null; sleep 10; for p in $(pidof armor-linux); do kill -9 $p; done 2>/dev/null; sleep 2
  rm -rf /tmp/compat; mkdir -p /tmp/compat
fi
if [ -d /game ] && [ -d /eacrt ]; then
  # Through GE-Proton'"'"'s proton script (prefix from default_pfx, DXVK, fsync, EAC runtime paths, steam.exe), with
  # Steam'"'"'s ids: what Steam runs. The bootstrapper is the game'"'"'s EAC launcher (EAC_EXE, default
  # start_protected_game.exe). Without a Steam client the game'"'"'s SteamAPI_Init fails and EAC shows #1 (§10.11).
  (cd /game && DISPLAY=:99 ARMOR_STATS=1 STEAM_COMPAT_DATA_PATH=/tmp/compat STEAM_COMPAT_CLIENT_INSTALL_PATH=/tmp/steam \
    SteamGameId=$APPID SteamAppId=$APPID STEAM_COMPAT_APP_ID=$APPID PROTON_EAC_RUNTIME=/eacrt \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json WINEDEBUG=-all \
    timeout 300 $F /usr/bin/python3 /w/proton/proton run /game/$EXE > /w/eac.log 2>&1 &)
  for s in 45 120; do sleep $((s - ${last:-0})); last=$s
    shot /w/eac-$s.png; done
  grep "S_API\|guest tracer PTRACE_SYSCALL #30000" /w/eac.log | tail -3
  grep "armor-stats: tracee" /w/eac.log | head -1 | cut -c1-400
fi
[ $fail = 0 ] && echo "proton: all green" || exit 1' || rc=$?
[ -n "${SHOTS:-}" ] && cp "$W"/eac-*.png "$SHOTS"/ 2>/dev/null
exit $rc
