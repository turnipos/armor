#!/usr/bin/env bash
# Local wrapper: build the Armor Proton compatibility tool in the Proton SDK
# container, the way .github/workflows/release-armor-proton.yml runs it.
#
# Prerequisites: compat/armor-proton/tools/prepare-dlls.sh has staged
#   compat/armor-proton/armor-dlls/{libarm64ecarmor.dll,libwow64armor.dll,LICENSE.armor,armor-build-info.json}
# Needs podman on an aarch64 host (or slow emulation); the devcontainer has no
# container runtime by default (docs/devcontainer.md).
#
# Usage: compat/armor-proton/tools/build-local.sh
set -euo pipefail

pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${pkg}/BASE.env"
image="${PROTON_SDK_IMAGE}"

for f in libarm64ecarmor.dll libwow64armor.dll LICENSE.armor armor-build-info.json; do
    [[ -s "${pkg}/armor-dlls/${f}" ]] || {
        echo "missing armor-dlls/${f}; run compat/armor-proton/tools/prepare-dlls.sh first" >&2
        exit 1
    }
done

if [ "$(uname -m)" != aarch64 ]; then
    echo "warning: armor-proton builds aarch64 under emulation on $(uname -m); expect it to be very slow" >&2
fi
command -v podman >/dev/null || {
    echo "podman not found (see docs/devcontainer.md; CI runs on ubuntu-24.04-arm)" >&2
    exit 1
}

ccache_dir="${CCACHE_DIR:-${pkg}/.ccache}"
mkdir -p "${ccache_dir}"
rm -rf "${pkg}/out"
mkdir -p "${pkg}/out"

podman run --rm \
    --volume "${pkg}:/work:Z" \
    --workdir /work \
    --platform linux/aarch64 \
    --volume "${ccache_dir}:/ccache:Z" --env CCACHE_DIR=/ccache \
    "${image}" ./build.sh

echo "built: ${pkg}/out"
