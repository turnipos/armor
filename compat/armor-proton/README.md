# Armor Proton

**Armor on Armada OS is still experimental.** Keep Armada Proton (FEX) for games
that break, or switch a game back per title in Steam.

A Steam compatibility tool for Armada OS: **Armada Proton's Proton Experimental**
(the pins in `BASE.env`, the patches and game fixes taken from `armada-os/armada`
at the commit pinned there) with **Armor's** Wine CPU DLLs in place of FEX's:

| Wine asks for (`HKLM\Software\Microsoft\Wow64\…`) | Armor Proton ships |
| --- | --- |
| `files/lib/wine/aarch64-windows/libarm64ecfex.dll` | `libarm64ecarmor.dll` |
| `files/lib/wine/aarch64-windows/libwow64fex.dll` | `libwow64armor.dll` |

Both are Armor's standalone builds (no FEX imports, no proxy, no FEX names in the
file), built from the same tree by `tools/prepare-dlls.sh`.

## How the translator is switched

Wine loads the DLL named by `HKLM\Software\Microsoft\Wow64\amd64` / `…\x86` —
`libarm64ecfex.dll` and `libwow64fex.dll` in every prefix, an empty one included —
from the tool's `files/lib/wine/aarch64-windows/` directory. Armor's DLLs are
drop-ins for those names, so this tool ships them **under those names in its own
tree**. No prefix files and no registry values are touched:

- a prefix created under Armada Proton works unchanged under Armor Proton;
- a game can move between *Armada Proton* and *Armor Proton* in Steam
  (Properties → Compatibility) in either direction, and each tool resolves the
  translator from its own tree;
- "verify integrity of game files" is a no-op — `steamapps/common` is untouched.

One thing needs a patch: a prefix links `drive_c/windows/system32/libarm64ecfex.dll`
and `libwow64fex.dll` to the compatibility tool that *created* it, and Proton only
refreshes Wine builtin DLLs when a different tool runs the prefix
(`update_builtin_libs`) — the translator DLLs are not Wine builtins. Without a fix,
a prefix made under Armada Proton kept loading FEX from the old tool's tree.
`patches/proton/0001-proton-Refresh-the-ARM64EC-translator-links-when-the-tool-changes.patch`
re-points those two links at this tool's copies at every launch (a real file, a
user's drop-in, is left alone). Switching back to Armada Proton reverted to FEX
even without a matching change there.

Engine identity is still provable: `/proc/<pid>/maps` names the file under
`compatibilitytools.d/armor-proton/…`, and `ARMOR_STATS=1 ARMOR_SHIM_QUIET=0`
prints Armor's banner and compile/cache counters on stderr (Wine logs reach
`~/.steam/steam/logs` or the game's own log).

The FEX DLLs Proton builds are replaced in the tree, and the FEX runtime files it
builds (`files/lib/wine/aarch64-unix/lib{arm64ec,wow64}fex.so`, `files/share/fex-emu/`)
are removed from the tool (`tools/check-release.py` rejects them): Armor's standalone
DLLs import only `ntdll`/`wow64` and never load them (verified on odin3 — the `.so`
is not mapped and the game checksum matches FEX). The FEX submodule and
`patches/FEX/*` still appear in the release notes because they are part of
armada-proton's Proton build inputs; they are inert here. Armor's knobs
(`ARMOR_TSO=proven|game|strict`, `ARMOR_PROFILE=game`, …) and the FEX environment
values Armor inherits by design are documented in `docs/ENVIRONMENT.md`.

## Build

Needs an **aarch64 host** (or slow emulation) with `podman`/`runc` — the Proton SDK
image pinned in `BASE.env` builds Proton in ~4 hours; `.github/workflows/release-armor-proton.yml`
runs the same commands on `ubuntu-24.04-arm` with ccache:

```sh
# 1. the two DLLs + LICENSE.armor + armor-build-info.json -> compat/armor-proton/armor-dlls/
compat/armor-proton/tools/prepare-dlls.sh
# 2. Proton SDK container -> compat/armor-proton/out/armor-proton/
compat/armor-proton/tools/build-local.sh
```

`tools/check-release.py <tar.gz>` repeats Armada Store's own compatibility-tool
checks (same rules as `_compat_tool_payload` in armada's
`decky/shared/armada-apps/py_modules/armada_apps/installers.py`) on the packaged
archive, plus that the translator files are exactly those recorded in
`armor-build-info.json`.

The devcontainer has no container runtime by default (`docs/devcontainer.md`);
builds happen in CI, or on the device in a podman container
(`target-container-build` skill).

## Install

Normally through **Armada Store** (catalog entry `armor-proton`). Manually, for a
local test:

```sh
tar -xzf armor-proton.tar.gz -C ~/.local/share/Steam/compatibilitytools.d/
# or zip/tar the built folder straight from compat/armor-proton/out/armor-proton
```

Then restart Steam and pick **Armor Proton** under a game's Properties →
Compatibility.

## Pins and provenance

- `BASE.env`: Proton tag/commit + SDK digest — must equal `armada-os/armada`'s
  `packages/armada-proton/BASE.env` at `ARMADA_COMMIT` (checked by `build.sh`).
- `RELEASE.env`: `VERSION`, the tag `armor-proton-v<VERSION>`.
- Every release's notes list the Armor commit/tag, `ARMOR_BUILD_TAG`, DLL SHA-256s,
  the `armada-os/armada` commit the patches came from, and the Proton tag.

## Licence

Armor is **GPL-3.0-only**; `LICENSE.armor` (with the source URL) is shipped inside
the tool and a copy of Armor's source is this repository at the tag recorded in
`armor-build-info.json`. The Proton/Wine/DXVK/VKD3D parts are as in Armada Proton.
