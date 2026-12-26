#!/usr/bin/env python3
"""Check an armor-proton release archive the way Armada Store installs it.

Mirrors _compat_tool_payload in armada-os/armada
(decky/shared/armada-apps/py_modules/armada_apps/installers.py): the archive must
hold the catalog's `path` folder, a compatibilitytool.vdf declaring windows ->
linux, a toolmanifest.vdf whose commandline is an executable inside the archive,
and the Proton tree with Armor's DLLs in place of FEX. Also checks that the
translator files are exactly the ones armor-build-info.json records.

Usage: check-release.py <armor-proton.tar.gz> [archive-folder-in-catalog]
"""
import hashlib
import json
import posixpath
import re
import sys
import tarfile

CATALOG_PATH = "armor-proton"
REQUIRED = (
    "proton",
    "version",
    "toolmanifest.vdf",
    "compatibilitytool.vdf",
    "game_fixes.py",
    "game_fixes.json",
    "eac.py",
    "launcher2k.py",
    "prereqs.py",
    "armor-build-info.json",
    "LICENSE.armor",
    "files/bin-arm64/wine",
    "files/bin-arm64/wineserver",
    "files/lib/wine/aarch64-windows/ntdll.dll",
)
# Armor's two DLLs, shipped under the names Wine asks for (Wow64\amd64, Wow64\x86).
TRANSLATORS = (
    ("files/lib/wine/aarch64-windows/libarm64ecfex.dll", "libarm64ecarmor.dll"),
    ("files/lib/wine/aarch64-windows/libwow64fex.dll", "libwow64armor.dll"),
)
# FEX runtime files Proton builds; build.sh removes them so the tool carries Armor only.
FEX_RUNTIME = (
    "files/lib/wine/aarch64-unix/libarm64ecfex.so",
    "files/lib/wine/aarch64-unix/libwow64fex.so",
    "files/share/fex-emu",
)


def vdf_value(text, key):
    found = re.search(r'"{}"\s+"([^"\n]*)"'.format(re.escape(key)), text)
    return found.group(1) if found else None


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    archive = sys.argv[1]
    top = sys.argv[2] if len(sys.argv) == 3 else CATALOG_PATH
    with tarfile.open(archive, "r:*") as tar:
        members = {}
        for member in tar:
            if member.name.startswith("/") or ".." in member.name.split("/"):
                sys.exit("unsafe archive member: " + member.name)
            name = member.name[2:] if member.name.startswith("./") else member.name
            members[name] = member
        if not any(name.startswith(top + "/") for name in members):
            sys.exit("archive has no %s/ folder (catalog path)" % top)

        def payload(rel):
            member = members.get(top + "/" + rel)
            if member is None or not member.isfile():
                sys.exit("missing %s/%s" % (top, rel))
            fh = tar.extractfile(member)
            return fh.read() if fh else b""

        for rel in REQUIRED:
            payload(rel)
        for rel in FEX_RUNTIME:
            if any(name == top + "/" + rel or name.startswith(top + "/" + rel + "/")
                   for name in members):
                sys.exit("FEX runtime file shipped: %s/%s (armor-proton must ship Armor only)" % (top, rel))
        tool = payload("compatibilitytool.vdf").decode("utf-8", "replace")
        platforms = (vdf_value(tool, "from_oslist"), vdf_value(tool, "to_oslist"))
        if platforms != ("windows", "linux"):
            sys.exit("compatibilitytool.vdf is from %s to %s, not from windows to linux" % platforms)
        if vdf_value(tool, "display_name") != "Armor Proton":
            sys.exit("compatibilitytool.vdf display_name is not 'Armor Proton'")
        manifest = payload("toolmanifest.vdf").decode("utf-8", "replace")
        command = (vdf_value(manifest, "commandline") or "").split()
        program = command[0].lstrip("/") if command else ""
        # The store joins the program onto the folder on disk; match that in the archive.
        program = posixpath.normpath(program) if program else ""
        entry = members.get(top + "/" + program) if program and not program.startswith("..") else None
        if not (program and entry and entry.isfile() and entry.mode & 0o111):
            sys.exit("toolmanifest.vdf commandline %r is not an executable in the archive" % program)
        parts = payload("version").decode().strip().split(None, 1)
        if len(parts) != 2 or "-armor-proton-" not in parts[1]:
            sys.exit("version is not '<stamp> <name>-armor-proton-<version>': %r" % parts)
        info = json.loads(payload("armor-build-info.json"))
        recorded = {name: entry["sha256"] for name, entry in info.get("dlls", {}).items()}
        for rel, source in TRANSLATORS:
            data = payload(rel)
            if data[:2] != b"MZ":
                sys.exit("%s is not a PE image" % rel)
            digest = hashlib.sha256(data).hexdigest()
            if recorded.get(source) != digest:
                sys.exit("%s is %s, not Armor's %s (%s)" % (rel, digest, source, recorded.get(source)))
    print("ok: %s is an armor-proton compatibility tool (armor %s)" % (
        archive, info.get("armor", {}).get("describe", "unknown")))


if __name__ == "__main__":
    main()
