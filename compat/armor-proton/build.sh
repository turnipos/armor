#!/usr/bin/bash
# Runs inside Valve's Proton SDK image. See tools/build-local.sh for the contract.
# Builds the ARMOR PROTON compatibility tool: armada-proton's Proton Experimental,
# patches and game fixes, with Armor's Wine CPU DLLs in place of FEX. Not an image
# package: released as armor-proton.tar.gz on a GitHub release and installed by
# Armada Store (see .github/workflows/release-armor-proton.yml).
set -euxo pipefail

source ./BASE.env
source ./RELEASE.env
[[ "${PROTON_TAG}" =~ ^experimental-([0-9]+\.[0-9]+)-([0-9]{8})[a-z]?$ ]]
[[ "${VERSION}" =~ ^[0-9]+(\.[0-9]+)*$ ]] ||
    { echo "VERSION ${VERSION} should be a dotted version" >&2; exit 1; }

src=/tmp/proton
obj=/tmp/proton-build
armada=/tmp/armada
dlls=/work/armor-dlls
dist=/work/out/armor-proton
notes=/work/out/release-notes.md
rm -rf out "${src}" "${obj}" "${armada}"
mkdir -p out "${obj}"

# Armor's two drop-in Wine DLLs are built from the same tree by
# tools/prepare-dlls.sh (tools/build-armor-dll.sh --standalone,
# crates/armor-wow64/build.sh --standalone) and staged beside LICENSE.armor.
for f in libarm64ecarmor.dll libwow64armor.dll LICENSE.armor armor-build-info.json; do
    [[ -s "${dlls}/${f}" ]] ||
        { echo "missing armor-dlls/${f}; run compat/armor-proton/tools/prepare-dlls.sh" >&2; exit 1; }
done

# The Proton portion: armada-proton's patches and game fixes, from armada-os/armada at
# the pinned commit. One source of truth for the Proton/Wine/game-fix work.
git init -q "${armada}"
git -C "${armada}" remote add origin "${ARMADA_REPO}"
git -C "${armada}" fetch -q --depth=1 --filter=blob:none origin "${ARMADA_COMMIT}"
git -C "${armada}" checkout -q FETCH_HEAD
pkg=${armada}/packages/armada-proton
for tree in proton wine FEX dxvk dxvk-sarek vkd3d-proton; do
    [[ -n "$(find "${pkg}/patches/${tree}" -maxdepth 1 -name '*.patch' 2>/dev/null | head -n 1)" ]] ||
        { echo "armada@${ARMADA_COMMIT} has no packages/armada-proton/patches/${tree}/*.patch" >&2; exit 1; }
done
[[ -s "${pkg}/game-fixes/compile.py" ]] ||
    { echo "armada@${ARMADA_COMMIT} has no packages/armada-proton/game-fixes" >&2; exit 1; }

# Our BASE.env pins must be armada-proton's own, and its component overrides come
# from its BASE.env. A base bump that moves either fails here instead of drifting.
theirs=$( # shellcheck disable=SC1090
    source "${pkg}/BASE.env"
    printf '%s %s %s %s %s' "${PROTON_REPO}" "${PROTON_TAG}" "${PROTON_COMMIT}" \
        "${PROTON_SDK_VERSION}" "${PROTON_SDK_IMAGE}"
)
ours="${PROTON_REPO} ${PROTON_TAG} ${PROTON_COMMIT} ${PROTON_SDK_VERSION} ${PROTON_SDK_IMAGE}"
[[ "${ours}" == "${theirs}" ]] ||
    { echo "BASE.env Proton pins differ from armada@${ARMADA_COMMIT}'s packages/armada-proton/BASE.env" >&2; exit 1; }
# shellcheck disable=SC1090
source "${pkg}/BASE.env"   # COMPONENT_COMMITS, REPLACED_COMPONENTS, SAREK_*

git init -q "${src}"
git -C "${src}" remote add origin "${PROTON_REPO}"
git -C "${src}" fetch -q --depth=1 origin "refs/tags/${PROTON_TAG}:refs/tags/${PROTON_TAG}"
[[ "$(git -C "${src}" rev-parse "${PROTON_TAG}^{commit}")" == "${PROTON_COMMIT}" ]]
git -C "${src}" checkout -q "${PROTON_COMMIT}"

# PROTON_SDK_IMAGE is a digest, so a base bump that needs a new image fails here.
grep -qF "${PROTON_SDK_IMAGE%@*}:${PROTON_SDK_VERSION}" "${src}/Makefile.in"

# Commits without trees: git describe and the pin check need history.
git -C "${src}" submodule update -q --init --recursive --filter=tree:0 --jobs 8

{
    echo "# Armor on Armada OS is still experimental"
    echo
    echo "Armor Proton is experimental on Armada OS. Keep Armada Proton (FEX) for games that break, or switch a game back per title in Steam."
    echo
    echo "Armor Proton ${VERSION}: Proton ${PROTON_TAG} at https://github.com/ValveSoftware/Proton/commit/${PROTON_COMMIT}"
    echo "with armada-proton's patches and game fixes from ${ARMADA_REPO} at ${ARMADA_COMMIT}."
    echo
    echo "Translator: Armor. Wine's libarm64ecfex.dll and libwow64fex.dll in this tool are Armor's standalone"
    echo "DLLs (hashes below); FEX is not used and its runtime files are not shipped."
    echo "The FEX submodule and patches/FEX/* listed below are part of armada-proton's Proton build and are inert here."
    echo
    cat "${dlls}/armor-build-info.json"
    echo
    echo "Proton build inputs (inherited from armada-proton):"
} >"${notes}"

while read -r name; do
    commit=${COMPONENT_COMMITS[${name}]:-}
    tree=${src}/${name}
    # In a missing submodule git would resolve to the Proton repo instead.
    [[ -e "${tree}/.git" ]] || { echo "${name} is not a submodule" >&2; exit 1; }
    # The FEX and DXVK builds name themselves with git describe.
    git -C "${tree}" fetch -q --tags --filter=tree:0 origin
    if [[ -n "${commit}" ]]; then
        # Valve may already be past the pin after a base bump.
        git -C "${tree}" merge-base --is-ancestor HEAD "${commit}" ||
            { echo "${name}: ${commit} does not contain Proton's own pin" >&2; exit 1; }
        git -C "${tree}" checkout -q "${commit}"
        git -C "${tree}" submodule update -q --init --recursive --filter=tree:0
    fi
    label=$(git -C "${tree}" describe --tags --always --abbrev=8)
    url=$(git -C "${tree}" remote get-url origin)
    head=$(git -C "${tree}" rev-parse HEAD)
    echo "- ${name} ${label}: ${url} at ${head}" >>"${notes}"
done < <(printf '%s\n' FEX dxvk vkd3d-proton wine "${!COMPONENT_COMMITS[@]}" | LC_ALL=C sort -u)

# A base bump that moves Proton's pin fails here, so a replacement cannot go backwards.
for name in $(printf '%s\n' "${!REPLACED_COMPONENTS[@]}" | LC_ALL=C sort); do
    read -r pin commit release <<<"${REPLACED_COMPONENTS[${name}]}"
    tree=${src}/${name}
    [[ "$(git -C "${tree}" rev-parse HEAD)" == "${pin}" ]] ||
        { echo "${name} is not at Proton's pin ${pin}; recheck its replacement" >&2; exit 1; }
    git -C "${tree}" fetch -q --filter=tree:0 origin "${commit}"
    git -C "${tree}" checkout -q "${commit}"
    git -C "${tree}" submodule update -q --init --recursive --filter=tree:0
    echo "- ${name} ${release}: $(git -C "${tree}" remote get-url origin) at ${commit}" >>"${notes}"
done

sarek=${src}/dxvk-sarek
git init -q "${sarek}"
git -C "${sarek}" remote add origin "${SAREK_REPO}"
git -C "${sarek}" fetch -q --tags --filter=tree:0 origin "${SAREK_COMMIT}"
git -C "${sarek}" checkout -q "${SAREK_COMMIT}"
git -C "${sarek}" submodule update -q --init --recursive --filter=tree:0
label=$(git -C "${sarek}" describe --tags --always --abbrev=8)
echo "- DXVK-Sarek ${label}: ${SAREK_REPO} at ${SAREK_COMMIT}" >>"${notes}"

echo -e '\nEvery other submodule is at the commit that Proton tag pins.\n\nPatches, in order:\n' >>"${notes}"
patches=$(find "${pkg}/patches" -name '*.patch' | LC_ALL=C sort)
while read -r patch; do
    rel=${patch#"${pkg}/"}
    [[ "${rel}" == patches/*/* ]] || { echo "${rel} is not in a source tree directory" >&2; exit 1; }
    name=$(dirname "${rel#patches/}")
    tree=${src}
    [[ "${name}" == proton ]] || tree=${src}/${name}
    [[ -e "${tree}/.git" ]] || { echo "${rel}: ${name} is not a source tree" >&2; exit 1; }
    git -C "${tree}" apply --whitespace=nowarn "${patch}"
    echo "- \`${rel}\`" >>"${notes}"
done <<<"${patches}"

# Armor's own patches, on top of armada-proton's (same <tree>/NNNN-*.patch layout).
armor_patches=$(find /work/patches -name '*.patch' 2>/dev/null | LC_ALL=C sort || true)
while read -r patch; do
    [[ -n "${patch}" ]] || continue
    rel=${patch#/work/}
    [[ "${rel}" == patches/*/* ]] || { echo "armor:${rel} is not in a source tree directory" >&2; exit 1; }
    name=$(dirname "${rel#patches/}")
    tree=${src}
    [[ "${name}" == proton ]] || tree=${src}/${name}
    [[ -e "${tree}/.git" ]] || { echo "armor:${rel}: ${name} is not a source tree" >&2; exit 1; }
    git -C "${tree}" apply --whitespace=nowarn "${patch}"
    echo "- \`armor:${rel}\`" >>"${notes}"
done <<<"${armor_patches}"
# The translator-link refresh is what lets an existing Armada Proton prefix switch to Armor.
grep -q 'def refresh_translator_links' "${src}/proton" ||
    { echo "armor proton patch did not apply" >&2; exit 1; }

# FEX keys its code caches on its commit, so a change to its patches must change the commit.
git -C "${src}/FEX" add -A
GIT_AUTHOR_DATE='@0 +0000' GIT_COMMITTER_DATE='@0 +0000' git -C "${src}/FEX" -c user.name=Armada -c user.email=noreply@armada \
    commit -q -m "Armada patches"

# Game fixes: fail before the long build if one is wrong.
python3 -B "${pkg}/game-fixes/compile.py" "${pkg}/game-fixes/fixes" /tmp/game_fixes.json
echo -e "\nGame fixes: $(ls "${pkg}"/game-fixes/fixes/*.json | wc -l) in armada's \`packages/armada-proton/game-fixes/fixes/\`." >>"${notes}"

# What configure.sh would write, minus its container-engine probe.
cat >"${obj}/Makefile" <<EOF
SRCDIR := ${src}
BUILD_NAME := Armor Proton ${VERSION}
INTERNAL_TOOL_NAME := armor-proton
TARGET_ARCH := arm64
include \$(SRCDIR)/Makefile.in
EOF

export CARGO_HOME=/tmp/cargo
# Build time, not the tag's: a rebuild must not reuse a release's PE timestamps.
make -C "${obj}" CONTAINER=1 BASE_SOURCE_DATE_EPOCH="$(date +%s)" -j"$(nproc)" all

# A base bump that stops Proton passing FEX the patched commit fails here, before caches go stale.
[[ "$(<"${obj}/src-fex/.git_rev")" == "$(git -C "${src}/FEX" rev-parse --short=7 HEAD)" ]]

mv "${obj}/dist" "${dist}"
install -m 0644 "${pkg}"/game-fixes/{game_fixes.py,eac.py,launcher2k.py,prereqs.py} /tmp/game_fixes.json "${dist}/"

# Armor instead of FEX. Wine loads the DLL named by HKLM\Software\Microsoft\Wow64\{amd64,x86}
# -- libarm64ecfex.dll and libwow64fex.dll in every prefix, an empty one included -- from the
# tool's aarch64-windows directory. Armor's standalone DLLs are drop-ins for those names, so
# they go in the tree under them: no prefix files or registry values are touched, and a game
# can move between Armada Proton and Armor Proton in Steam without breaking either.
wine_pe="${dist}/files/lib/wine/aarch64-windows"
install -m 0644 "${dlls}/libarm64ecarmor.dll" "${wine_pe}/libarm64ecfex.dll"
install -m 0644 "${dlls}/libwow64armor.dll" "${wine_pe}/libwow64fex.dll"
install -m 0644 "${dlls}/LICENSE.armor" "${dist}/LICENSE.armor"
install -m 0644 "${dlls}/armor-build-info.json" "${dist}/armor-build-info.json"

# The FEX runtime Proton built belongs to the translator that was just replaced: Armor's
# standalone DLLs import only ntdll/wow64 and never load these (verified on odin3: the .so
# is not mapped and the Factorio checksum matches FEX). Do not ship a second translator.
rm -f "${dist}/files/lib/wine/aarch64-unix/libarm64ecfex.so" \
      "${dist}/files/lib/wine/aarch64-unix/libwow64fex.so"
rm -rf "${dist}/files/share/fex-emu"

# Armada Store rewrites compatibilitytool.vdf under the app id; keep the name users see.
python3 - "${dist}/compatibilitytool.vdf" <<'PY'
import re, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as fh:
    text = fh.read()
new, count = re.subn(r'("display_name"\s+")[^"\n]*(")', r"\1Armor Proton\2", text)
if count != 1:
    sys.exit(f"{path}: expected one display_name, found {count}")
with open(path, "w", encoding="utf-8") as fh:
    fh.write(new)
PY

read -r stamp name <"${dist}/version"
echo "${stamp} ${name}-armor-proton-${VERSION}" >"${dist}/version"

for f in proton game_fixes.py game_fixes.json eac.py launcher2k.py prereqs.py toolmanifest.vdf compatibilitytool.vdf \
    armor-build-info.json LICENSE.armor \
    files/bin-arm64/{wine,wineserver} \
    files/lib/wine/aarch64-unix/ntdll.so \
    files/lib/wine/aarch64-windows/{ntdll,libarm64ecfex,libwow64fex}.dll \
    files/lib/aarch64-linux-gnu/{libavcodec.so.61,libavformat.so.61,libavutil.so.59} \
    files/lib/aarch64-linux-gnu/gstreamer-1.0/{libgstlibav,libgstasf,libgstrealmedia,libgstmpegpsdemux,libgstmxf,libgstflv,libgstdash}.so \
    files/lib/wine/{dxvk,dxvk-sarek}/{aarch64,i386}-windows/d3d11.dll \
    files/lib/wine/vkd3d-proton/{aarch64,i386}-windows/d3d12core.dll \
    files/lib/wine/nvapi/aarch64-windows/nvapi64.dll; do
    [[ -s "${dist}/${f}" ]] || { echo "missing ${f}" >&2; exit 1; }
done
# The translator is Armor's, byte for byte.
cmp "${dlls}/libarm64ecarmor.dll" "${wine_pe}/libarm64ecfex.dll"
cmp "${dlls}/libwow64armor.dll" "${wine_pe}/libwow64fex.dll"
python3 -B "${pkg}/game-fixes/prereqs.py" --check-wine-gameinput "${wine_pe}/gameinput.dll"

echo "Armor Proton ${VERSION} built: ${dist}"
