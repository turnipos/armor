#!/usr/bin/env bash
# Armor pre-release / nightly gate: runs the fast push gate plus heavy runtime,
# container, memory-ordering, and differential-fuzz checks.
#
# Usage:
#   tools/gate-full.sh [OPTIONS]
#
# Default (no flags):
#   1. tools/gate.sh (cfg lint, fmt, clippy, workspace + armor-arm64ec-pure tests, DLL builds & PE checks)
#   2. ARMOR_MAPS_CHECK=1 crates/armor-linux/tools/docker-smoke.sh (when Docker + armor-qemu-oracle image exist)
#
# Options:
#   --all                Run default steps plus Wine, litmus soak, and difffuzz smoke (skipping unavailable hosts)
#   --require-all        Like --all, but fail instead of skipping any unavailable suite (also passes --require-all to gate.sh)
#   --require-fex        Forward --require-fex to tools/gate.sh
#   --skip-gate          Skip tools/gate.sh
#   --skip-linux-smoke   Skip armor-linux Docker smoke
#   --require-docker     Fail instead of skipping if Docker / armor-qemu-oracle image is unavailable
#   --wine               Run verify/wine/run-all.sh armor (requires initialized armor-wt-run container)
#   --wine-sels SELS     Selections passed to verify/wine/run-all.sh (default: "armor")
#   --litmus             Run verify/litmus soak (macOS arm64; armor + armor-proven)
#   --litmus-iters N     Iterations per litmus shape (default: 50000)
#   --difffuzz           Run verify/difffuzz smoke (macOS arm64 + Rosetta)
#   --difffuzz-n N       Cases per difffuzz smoke run (default: 2000)
#   -h, --help           Show this help
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"

RUN_GATE=1
GATE_ARGS=()
RUN_LINUX_SMOKE=1
REQUIRE_DOCKER=0
RUN_WINE=0
WINE_EXPLICIT=0
WINE_SELS="armor"
RUN_LITMUS=0
LITMUS_EXPLICIT=0
LITMUS_ITERS=50000
RUN_DIFFFUZZ=0
DIFFFUZZ_EXPLICIT=0
DIFFFUZZ_N=2000

while [ $# -gt 0 ]; do
  case "$1" in
    --all)
      RUN_WINE=1
      RUN_LITMUS=1
      RUN_DIFFFUZZ=1
      shift
      ;;
    --require-all)
      REQUIRE_DOCKER=1
      GATE_ARGS+=(--require-all)
      RUN_WINE=1
      WINE_EXPLICIT=1
      RUN_LITMUS=1
      LITMUS_EXPLICIT=1
      RUN_DIFFFUZZ=1
      DIFFFUZZ_EXPLICIT=1
      shift
      ;;
    --require-fex)
      GATE_ARGS+=(--require-fex)
      shift
      ;;
    --skip-gate)
      RUN_GATE=0
      shift
      ;;
    --skip-linux-smoke)
      RUN_LINUX_SMOKE=0
      shift
      ;;
    --require-docker)
      REQUIRE_DOCKER=1
      shift
      ;;
    --wine)
      RUN_WINE=1
      WINE_EXPLICIT=1
      shift
      ;;
    --wine-sels)
      WINE_SELS="${2:?missing argument to --wine-sels}"
      RUN_WINE=1
      WINE_EXPLICIT=1
      shift 2
      ;;
    --litmus)
      RUN_LITMUS=1
      LITMUS_EXPLICIT=1
      shift
      ;;
    --litmus-iters)
      LITMUS_ITERS="${2:?missing argument to --litmus-iters}"
      RUN_LITMUS=1
      LITMUS_EXPLICIT=1
      shift 2
      ;;
    --difffuzz)
      RUN_DIFFFUZZ=1
      DIFFFUZZ_EXPLICIT=1
      shift
      ;;
    --difffuzz-n)
      DIFFFUZZ_N="${2:?missing argument to --difffuzz-n}"
      RUN_DIFFFUZZ=1
      DIFFFUZZ_EXPLICIT=1
      shift 2
      ;;
    -h|--help)
      sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "gate-full: unknown option: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

SUMMARY=()
record() {
  SUMMARY+=("$1")
}

is_macos_arm64() {
  [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]
}

has_docker_image() {
  command -v docker >/dev/null 2>&1 \
    && docker info >/dev/null 2>&1 \
    && docker image inspect "${IMG:-armor-qemu-oracle:latest}" >/dev/null 2>&1
}

has_wine_container() {
  command -v docker >/dev/null 2>&1 \
    && docker info >/dev/null 2>&1 \
    && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'armor-wt-run'
}

has_rosetta() {
  is_macos_arm64 && /usr/bin/arch -x86_64 /usr/bin/true >/dev/null 2>&1
}

# 1. Fast gate
if [ "$RUN_GATE" = 1 ]; then
  echo "=== gate-full: tools/gate.sh ${GATE_ARGS[*]+"${GATE_ARGS[*]}"} ==="
  tools/gate.sh ${GATE_ARGS[@]+"${GATE_ARGS[@]}"}
  record "PASS  tools/gate.sh"
else
  record "SKIP  tools/gate.sh (--skip-gate)"
fi

# 2. armor-linux Docker smoke with ARMOR_MAPS_CHECK=1
if [ "$RUN_LINUX_SMOKE" = 1 ]; then
  echo "=== gate-full: armor-linux docker-smoke (ARMOR_MAPS_CHECK=1) ==="
  if has_docker_image; then
    ARMOR_MAPS_CHECK=1 crates/armor-linux/tools/docker-smoke.sh
    record "PASS  armor-linux docker-smoke (ARMOR_MAPS_CHECK=1)"
  elif [ "$REQUIRE_DOCKER" = 1 ]; then
    echo "gate-full: Docker or image ${IMG:-armor-qemu-oracle:latest} not available" >&2
    exit 1
  else
    echo "gate-full: skipped armor-linux docker-smoke (Docker or ${IMG:-armor-qemu-oracle:latest} unavailable)"
    record "SKIP  armor-linux docker-smoke (Docker/image unavailable)"
  fi
else
  record "SKIP  armor-linux docker-smoke (--skip-linux-smoke)"
fi

# 3. Wine ARM64EC test harness (verify/wine/run-all.sh)
if [ "$RUN_WINE" = 1 ]; then
  echo "=== gate-full: verify/wine/run-all.sh ($WINE_SELS) ==="
  if [ -x verify/wine/run-all.sh ] && has_wine_container; then
    CMP=armor verify/wine/run-all.sh "$WINE_SELS"
    record "PASS  verify/wine/run-all.sh ($WINE_SELS)"
  elif [ "$WINE_EXPLICIT" = 1 ]; then
    echo "gate-full: Wine container 'armor-wt-run' is not running (run verify/wine/run.sh up && init)" >&2
    exit 1
  else
    echo "gate-full: skipped verify/wine/run-all.sh (armor-wt-run container not running)"
    record "SKIP  verify/wine/run-all.sh (container not running)"
  fi
fi

# 4. Memory-ordering litmus soak (verify/litmus)
if [ "$RUN_LITMUS" = 1 ]; then
  echo "=== gate-full: verify/litmus soak ($LITMUS_ITERS iters) ==="
  if is_macos_arm64; then
    nice -n 10 cargo run --release -p armor-litmus --bin litmus -- "$LITMUS_ITERS" armor
    nice -n 10 cargo run --release -p armor-litmus --bin litmus -- "$LITMUS_ITERS" armor-proven
    record "PASS  verify/litmus soak ($LITMUS_ITERS iters: armor, armor-proven)"
  elif [ "$LITMUS_EXPLICIT" = 1 ]; then
    echo "gate-full: verify/litmus requires macOS arm64" >&2
    exit 1
  else
    echo "gate-full: skipped verify/litmus (requires macOS arm64)"
    record "SKIP  verify/litmus (requires macOS arm64)"
  fi
fi

# 5. Differential fuzz smoke (verify/difffuzz)
if [ "$RUN_DIFFFUZZ" = 1 ]; then
  echo "=== gate-full: verify/difffuzz smoke (n=$DIFFFUZZ_N) ==="
  if has_rosetta; then
    nice -n 10 cargo run --release -p difffuzz -- run --a rosetta --b armor --n "$DIFFFUZZ_N" --seed 1 --strict
    record "PASS  verify/difffuzz smoke (n=$DIFFFUZZ_N, seed=1, strict)"
  elif [ "$DIFFFUZZ_EXPLICIT" = 1 ]; then
    echo "gate-full: verify/difffuzz requires macOS arm64 + Rosetta" >&2
    exit 1
  else
    echo "gate-full: skipped verify/difffuzz (requires macOS arm64 + Rosetta)"
    record "SKIP  verify/difffuzz (requires macOS arm64 + Rosetta)"
  fi
fi

echo
echo "=== gate-full summary ==="
for line in "${SUMMARY[@]}"; do
  echo "  $line"
done
echo "gate-full: all green"
