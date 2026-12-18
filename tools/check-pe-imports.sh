#!/usr/bin/env bash
# Fail unless the PE file's import table names exactly the DLLs given (case-insensitive), e.g.
#   tools/check-pe-imports.sh out/libarm64ecarmor.dll ntdll.dll
# Reads the import directory with llvm-objdump -p (PATH, xcrun or Homebrew llvm).
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "usage: $0 FILE.dll IMPORT.dll..." >&2
  exit 2
fi
DLL="$1"
shift
OBJDUMP="$(command -v llvm-objdump || xcrun --find llvm-objdump 2>/dev/null || ls /opt/homebrew/opt/llvm/bin/llvm-objdump /usr/local/opt/llvm/bin/llvm-objdump 2>/dev/null | head -n1 || true)"
if [ -z "$OBJDUMP" ]; then
  echo "error: llvm-objdump not found (PATH, xcrun, Homebrew llvm): cannot check $DLL imports" >&2
  exit 1
fi
lower() { tr '[:upper:]' '[:lower:]'; }
GOT="$("$OBJDUMP" -p "$DLL" | sed -n 's/.*DLL Name: *//p' | lower | sort -u | tr '\n' ' ' | sed 's/ $//')"
WANT="$(printf '%s\n' "$@" | lower | sort -u | tr '\n' ' ' | sed 's/ $//')"
if [ "$GOT" != "$WANT" ]; then
  echo "error: $DLL imports [$GOT], want exactly [$WANT]" >&2
  exit 1
fi
echo "imports: $GOT ($(basename "$DLL"))"
