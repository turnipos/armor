#!/usr/bin/env bash
# Runs every test under each selection (default: fex then shim) in the armor-wt-run container and prints
#   test | FEX | shim | notes
# Per run: PASS / FAIL n/m / HANG (watchdog or outer timeout) / CRASH (no RESULT line). Notes list FEX's failing
# cases and whether the shim run differs (per-case verdicts or checksum). Logs: logs/<sel>/<test>.log.
#   ./run-all.sh [SELS] [TESTS…]     e.g. ./run-all.sh "fex armor" dep vehresume
#   TABLE_ONLY=1 ./run-all.sh         rebuild the table from the existing logs
#   ./run-all.sh armor                standalone libarm64ecarmor.dll + libwow64armor.dll; CMP defaults to last non-fex sel
# Needs: ./run.sh up && ./run.sh init (once), ./build.sh.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SELS=${1:-"fex armor"}; shift || true
TESTS=("$@")
[ ${#TESTS[@]} -gt 0 ] || TESTS=($(cd "$HERE/src" && LC_ALL=C ls *.c | sed 's/\.c$//'))
budget() { case $1 in suspendctx) echo 700 ;; splitlock|guard_code|dep|ioctl_into_code|packed_torture) echo 360 ;; *) echo 240 ;; esac; }

if [ -z "${CMP:-}" ]; then
  CMP=""
  for s in $SELS; do [ "$s" != fex ] && CMP=$s; done
  [ -n "$CMP" ] || CMP=fex
fi

t_start=$(date +%s)
for s in $SELS; do
  [ -n "${TABLE_ONLY:-}" ] && break
  mkdir -p "$HERE/logs/$s"
  if ! "$HERE/run.sh" sel "$s" >/dev/null; then
    echo "run-all: failed to select '$s'" >&2
    exit 1
  fi
  env=(); [ "$s" = shim ] && env=(ARMOR_SHIM_QUIET=1); [ "$s" = armor ] && env=(ARMOR_SHIM=armor ARMOR_SHIM_QUIET=1 ARMOR_WOW64=armor ARMOR_WOW64_QUIET=1)
  for t in "${TESTS[@]}"; do
    f=$HERE/logs/$s/$t.log
    t0=$(date +%s)
    timeout "$(budget "$t")" "$HERE/run.sh" wine ${env[@]+"${env[@]}"} -- "/w/$t.exe" > "$f" 2>&1 < /dev/null
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    if [ $rc -eq 124 ]; then
      echo "HANG $t phase=outer-timeout" >> "$f"
      "$HERE/run.sh" sh '/p/files/bin/wineserver -k' >/dev/null 2>&1
    elif [ $rc -ne 0 ] && grep -qE '^RESULT .* PASS ' "$f"; then
      echo "CRASH $t exit=$rc" >> "$f"
    fi
    printf '%-5s %-22s %3ds %s\n' "$s" "$t" "$dt" "$(grep -E '^(RESULT|HANG|CRASH) ' "$f" | tail -1 | tr -d '\r')"
  done
done
t_total=$(( $(date +%s) - t_start ))

verdict() {  # file → short verdict
  local f=$1 r
  [ -f "$f" ] || { echo "-"; return; }
  if grep -q '^CRASH ' "$f"; then echo "CRASH"; return; fi
  r=$(grep -E '^RESULT ' "$f" | tail -1 | tr -d '\r')
  if [ -n "$r" ]; then
    case $r in *" PASS "*) echo "PASS";; *) awk '{for(i=1;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]} print "FAIL " v["fail"] "/" v["pass"]+v["fail"]}' <<< "$r";; esac
  elif grep -q '^HANG ' "$f"; then echo "HANG"; else echo "CRASH"; fi
}
cases() { grep -E '^(PASS|FAIL) ' "$1" 2>/dev/null | tr -d '\r' | awk '{print $1, $2}' | sort; }
sum() { grep -E '^RESULT ' "$1" 2>/dev/null | tail -1 | sed -E 's/.*sum=([0-9a-f]+).*/\1/'; }

echo
echo "| test | FEX | $CMP | notes |"
echo "|---|---|---|---|"
for t in "${TESTS[@]}"; do
  fx=$HERE/logs/fex/$t.log sh=$HERE/logs/$CMP/$t.log
  fails=$(grep -E '^FAIL ' "$fx" 2>/dev/null | awk '{print $2}' | sed "s/^$t\.//" | tr '\n' ' ' | sed 's/ $//')
  hang=$(grep -E '^HANG ' "$fx" 2>/dev/null | head -1 | awk '{print $3}')
  note=""
  [ -n "$fails" ] && note="FEX fails: $fails"
  [ -n "$hang" ] && note="${note:+$note; }FEX hang at $hang"
  if [ -f "$sh" ] && [ "$CMP" != fex ]; then
    if [ -f "$fx" ]; then
      if [ "$(cases "$fx")" = "$(cases "$sh")" ] && [ "$(verdict "$fx")" = "$(verdict "$sh")" ]; then
        [ "$(sum "$fx")" = "$(sum "$sh")" ] && d="$CMP identical" || d="$CMP same verdicts, checksum differs"
      else d="$CMP DIFFERS: $(diff <(cases "$fx") <(cases "$sh") | grep -E '^[<>]' | tr '\n' ' ')"; fi
      note="${note:+$note; }$d"
    else
      sh_fails=$(grep -E '^FAIL ' "$sh" 2>/dev/null | awk '{print $2}' | sed "s/^$t\.//" | tr '\n' ' ' | sed 's/ $//')
      sh_hang=$(grep -E '^HANG ' "$sh" 2>/dev/null | head -1 | awk '{print $3}')
      [ -n "$sh_fails" ] && note="${note:+$note; }$CMP fails: $sh_fails"
      [ -n "$sh_hang" ] && note="${note:+$note; }$CMP hang at $sh_hang"
    fi
  fi
  echo "| $t | $(verdict "$fx") | $(verdict "$sh") | ${note:-} |"
done
[ -z "${TABLE_ONLY:-}" ] && echo "Total wall time: ${t_total}s"

check_sels=()
if [ -n "${CHECK_ALL:-}" ]; then
  for s in $SELS; do check_sels+=("$s"); done
elif [ -n "${TABLE_ONLY:-}" ]; then
  check_sels=("$CMP")
else
  for s in $SELS; do [ "$s" != fex ] && check_sels+=("$s"); done
  [ ${#check_sels[@]} -gt 0 ] || check_sels=("$CMP")
fi

failed=0
for s in "${check_sels[@]}"; do
  for t in "${TESTS[@]}"; do
    v=$(verdict "$HERE/logs/$s/$t.log")
    if [ "$v" != "PASS" ]; then
      failed=$((failed + 1))
    fi
  done
done

if [ "$failed" -ne 0 ]; then
  echo "run-all: FAILED (non_pass=$failed in ${check_sels[*]})" >&2
  exit 1
fi
