#!/usr/bin/env bash
# Build the two Armor Wine CPU DLLs and stage everything build.sh injects into the
# Proton tree, under compat/armor-proton/armor-dlls/:
#   libarm64ecarmor.dll  libwow64armor.dll  LICENSE.armor  armor-build-info.json
#
# Needs the devcontainer toolchain (docs/devcontainer.md): the rust-toolchain.toml
# toolchain with the arm64ec-pc-windows-msvc / aarch64-pc-windows-msvc targets,
# clang (ARM64EC LoadConfig object), llvm-objdump (PE checks) and python3.
set -euo pipefail

pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$(cd -- "${pkg}/../.." && pwd -P)"
out="${ARMOR_DLL_DIR:-${pkg}/armor-dlls}"
mkdir -p "${out}"

# Reproducible: the checkout, cargo home and rustc sysroot get fixed names
# (tools/repro-rustc.sh, crates/armor-wow64/build.sh), so the DLLs are byte-identical
# from any path.
export ARMOR_COMMIT="${ARMOR_COMMIT:-$(git -C "${repo}" rev-parse HEAD)}"
export ARMOR_BUILD_TAG="${ARMOR_BUILD_TAG:-$("${repo}/tools/build-tag.sh")}"

"${repo}/tools/build-armor-dll.sh" --standalone "${out}/libarm64ecarmor.dll"
"${repo}/crates/armor-wow64/build.sh" --standalone "${out}/libwow64armor.dll"
install -m 0644 "${repo}/LICENSE" "${out}/LICENSE.armor"

python3 - "${out}" "${repo}" "${ARMOR_COMMIT}" "${ARMOR_BUILD_TAG}" <<'PY'
import hashlib
import json
import pathlib
import subprocess
import sys

out, repo, commit, tag = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    res = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


info = {
    "armor": {
        "commit": commit,
        "describe": git("describe", "--tags", "--always", "--abbrev=8"),
        "build_tag": tag,
        "repo": "https://github.com/geeksville/armor",
        "source": "https://github.com/geeksville/armor/tree/" + commit,
    },
    "dlls": {
        name: {"sha256": sha256(out / name), "bytes": (out / name).stat().st_size}
        for name in ("libarm64ecarmor.dll", "libwow64armor.dll")
    },
}
(out / "armor-build-info.json").write_text(
    json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(info, indent=2, sort_keys=True))
PY
