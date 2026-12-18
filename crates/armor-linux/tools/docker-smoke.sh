#!/usr/bin/env bash
# Phase 5b/5c/5d/5e live smoke (docs/linux-elf.md §10): run real x86-64 Linux ELFs on armor-linux in one arm64 container.
# Image armor-qemu-oracle (verify/oracle/qemu.Dockerfile: x86_64-linux-gnu-gcc, the amd64 glibc, qemu-user).
# Builds the static-PIE binary, compiles guest/*.c, assembles a minimal Debian amd64 RootFS (cross glibc + coreutils,
# dash and their libs via `apt-get download`, network needed), runs every milestone, then removes the container.
#   crates/armor-linux/tools/docker-smoke.sh            exits non-zero on the first failing milestone
#   ARMOR_MAPS_CHECK=1 crates/armor-linux/tools/docker-smoke.sh   also checks the host map cache against /proc/self/maps
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
C=armor-linux-smoke IMG=${IMG:-armor-qemu-oracle:latest}
W=$(mktemp -d /tmp/armor-linux-smoke.XXXXXX)
trap 'docker rm -f $C >/dev/null 2>&1 || true; rm -rf "$W"' EXIT
"$HERE/build.sh" "$W/armor-linux"
mkdir -p "$W/src" && cp "$HERE"/guest/* "$W/src/"
# /nx: a noexec mount like Android's /data and SD cards, where PROT_EXEC on a file mapping fails with EACCES.
docker run -d --name $C --memory 4g --cpus 4 -v "$W:/w" --tmpfs /nx:rw,noexec,size=1g --entrypoint sleep "$IMG" \
  infinity >/dev/null
docker exec -e ARMOR_MAPS_CHECK="${ARMOR_MAPS_CHECK:-}" -w /w $C bash -euo pipefail -c '
CC=x86_64-linux-gnu-gcc; mkdir -p bin root/lib/x86_64-linux-gnu root/lib64 debs
$CC -nostdlib -static -no-pie -o bin/t1_raw src/t1_raw.S
$CC -O2 -static -no-pie -o bin/t2_static src/t2_libc.c
$CC -O2 -static-pie -fPIE -o bin/t2_spie src/t2_libc.c
$CC -O2 -o bin/t2_dyn src/t2_libc.c
$CC -O2 -o bin/t3_dyn src/t3_dyn.c
$CC -O2 -static -no-pie -pthread -o bin/t4_static src/t4_pthread.c
$CC -O2 -pthread -o bin/t4_dyn src/t4_pthread.c
$CC -O2 -static -no-pie -o bin/t5_smc src/t5_smc.c
$CC -O2 -static -no-pie -o bin/t6_bench src/t6_bench.c
$CC -O2 -static -no-pie -o bin/t7_static src/t7_signal.c
$CC -O2 -o bin/t7_dyn src/t7_signal.c
$CC -O2 -o bin/t8_dyn src/t8_procmaps.c
$CC -O2 -o bin/t10_dyn src/t10_sud.c
cp -a /usr/x86_64-linux-gnu/lib/. root/lib/x86_64-linux-gnu/
ln -sfn /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 root/lib64/ld-linux-x86-64.so.2
dpkg --add-architecture amd64; apt-get update -qq >/dev/null
(cd debs && apt-get download -qq coreutils:amd64 dash:amd64 libselinux1:amd64 libpcre2-8-0:amd64 libacl1:amd64 \
  libattr1:amd64 libcap2:amd64 libgmp10:amd64 libssl3t64:amd64 libzstd1:amd64 zlib1g:amd64 >/dev/null)
for d in debs/*.deb; do dpkg-deb -x $d root; done
ln -sfn usr/bin root/bin
# i386 (5d): the i686 cross gcc + glibc, its loader in the RootFS.
apt-get install -y -qq gcc-i686-linux-gnu libc6-dev-i386-cross >/dev/null
CC32=i686-linux-gnu-gcc; mkdir -p root/lib/i386-linux-gnu
$CC32 -O2 -static -no-pie -pthread -o bin/t9_static src/t9_i386.c
$CC32 -O2 -pthread -o bin/t9_dyn src/t9_i386.c
cp -a /usr/i686-linux-gnu/lib/. root/lib/i386-linux-gnu/
ln -sfn /lib/i386-linux-gnu/ld-linux.so.2 root/lib/ld-linux.so.2
# 5d-2: seccomp and ptrace guests, both bitnesses.
$CC -O2 -pthread -o bin/t11_dyn src/t11_seccomp.c
$CC32 -O2 -pthread -o bin/t11_i386 src/t11_seccomp.c
$CC -O2 -o bin/t12_dyn src/t12_ptrace.c
$CC32 -O2 -o bin/t12_i386 src/t12_ptrace.c
# 5e-prep: signal FP state, ptrace FP + syscall info, CLONE_CLEAR_SIGHAND, SUD.
$CC -O2 -o bin/t13_dyn src/t13_eac_flow.c -lm
$CC32 -O2 -msse2 -o bin/t13_i386 src/t13_eac_flow.c -lm
# MXCSR flags with live FPSR: syscalls, sync and async signals.
$CC -O2 -o bin/t14_dyn src/t14_fpflags.c
$CC32 -O2 -msse2 -mfpmath=sse -o bin/t14_i386 src/t14_fpflags.c
$CC -O2 -o bin/t15_dyn src/t15_clock.c
$CC -O2 -static -no-pie -o bin/t16_static src/t16_rxcache.c
F="./armor-linux --rootfs /w/root"
run() { local want=$1; shift; local out rc=0; out=$(timeout 120 "$@" 2>&1) || rc=$?
  if grep -q -- "$want" <<<"$out"; then echo "PASS  $*"; else echo "FAIL  $* (rc $rc)"; echo "$out" | tail -5; exit 1; fi; }
run "raw syscall ok" ./armor-linux bin/t1_raw || true
./armor-linux bin/t1_raw >/dev/null || [ $? = 7 ] || { echo "FAIL t1 exit code"; exit 1; }
run PASS ./armor-linux bin/t2_static
run PASS ./armor-linux bin/t2_spie
run PASS $F bin/t2_dyn
run PASS $F bin/t3_dyn
run PASS ./armor-linux bin/t4_static
run PASS $F bin/t4_dyn
run PASS ./armor-linux bin/t5_smc
run PASS ./armor-linux bin/t7_static
run PASS $F bin/t7_dyn
run PASS $F bin/t8_dyn
run PASS $F bin/t10_dyn
run "t9_i386 PASS" ./armor-linux bin/t9_static
run "t9_i386 PASS" $F bin/t9_dyn
run "t11_seccomp PASS" $F bin/t11_dyn
run "t11_seccomp PASS" $F bin/t11_i386
run "t12_ptrace PASS" $F bin/t12_dyn
run "t12_ptrace PASS" $F bin/t12_i386
run "t12_ptrace PASS" env T12_OTHER=/w/bin/t12_dyn $F bin/t12_i386
run "t13_eac_flow PASS" $F bin/t13_dyn
run "t13_eac_flow PASS" $F bin/t13_i386
run "t14_fpflags PASS" $F bin/t14_dyn
run "t14_fpflags PASS" $F bin/t14_i386
run "t15_clock PASS" $F bin/t15_dyn
# mprotect-RX file mappings (PE sections under Wine) reach .armorcache, keyed by their bytes.
run "t16_rxcache PASS" env ARMOR_LINUX_CACHE=/tmp/frx ./armor-linux bin/t16_static 5
c=$(ARMOR_STATS=1 ARMOR_LINUX_CACHE=/tmp/frx ./armor-linux bin/t16_static 5 2>&1 | sed -n "s/^armor-stats: .* compiles \([0-9]*\) .*/\1/p")
[ "${c:-9999}" -lt 100 ] && echo "PASS  t16 warm run compiles $c" || { echo "FAIL t16 warm run compiles ${c:-?}"; exit 1; }
run "t16_rxcache PASS" env ARMOR_LINUX_CACHE=/tmp/frx ./armor-linux bin/t16_static 7
run "hello" $F /bin/echo hello
run "t2_libc.c" $F /bin/ls -la /w/src
run "sh-ok 42" $F /bin/sh -c "echo sh-ok \$((6*7)); /usr/bin/uname -m"
head -c 20000000 /dev/urandom > /tmp/big.bin
[ "$($F /bin/sha256sum /tmp/big.bin)" = "$(sha256sum /tmp/big.bin)" ] && echo "PASS  sha256sum 20 MB matches arm64" || { echo "FAIL sha256sum"; exit 1; }
# The ELF disk cache: a warm run loads (almost) every region from disk.
ARMOR_STATS=1 ARMOR_LINUX_CACHE=/tmp/fc $F /bin/true 2>/dev/null
hit=$(ARMOR_STATS=1 ARMOR_LINUX_CACHE=/tmp/fc $F /bin/true 2>&1 | sed -n "s/.* hit \([0-9.]*\)%.*/\1/p")
awk -v h="$hit" "BEGIN{exit !(h >= 90)}" && echo "PASS  ARMOR_LINUX_CACHE warm hit $hit%" || { echo "FAIL cache hit $hit%"; exit 1; }
# Guest code on a noexec mount (Android /data and SD cards: errno 13 at the first PT_LOAD): Armor never asks the host for
# PROT_EXEC on guest memory, and the warm disk cache still trusts that code.
cp -a root /nx/ && cp bin/t8_dyn /nx/root/
run PASS ./armor-linux --rootfs /nx/root /t8_dyn
ARMOR_LINUX_CACHE=/tmp/fcnx ./armor-linux --rootfs /nx/root /bin/true 2>/dev/null
hit=$(ARMOR_STATS=1 ARMOR_LINUX_CACHE=/tmp/fcnx ./armor-linux --rootfs /nx/root /bin/true 2>&1 | sed -n "s/.* hit \([0-9.]*\)%.*/\1/p")
awk -v h="$hit" "BEGIN{exit !(h >= 90)}" && echo "PASS  noexec RootFS warm hit $hit%" || { echo "FAIL noexec hit $hit%"; exit 1; }
echo "bench armor : $(./armor-linux bin/t6_bench)"
echo "bench qemu  : $(qemu-x86_64 bin/t6_bench)"
echo "smoke: all green"'
