#!/usr/bin/env python3
"""Game-library ISA sweep driver for isa-census.

  python3 -I verify/isa-census/sweep.py discover CACHE OUT_DIR
  python3 -I verify/isa-census/sweep.py report   OUT_DIR RAW.tsv > isa-game-sweep.md

`discover` walks CACHE/<store>/<id>/files for .exe/.dll, drops stubs (< 4 KiB),
non-x86 machines, pure .NET assemblies and byte-identical duplicates, and
writes OUT_DIR/list.tsv (census input), OUT_DIR/owners.json (binary -> games)
and OUT_DIR/skipped.json. Run the census with `--raw` on list.tsv, then `report`.
"""
import collections
import hashlib
import json
import os
import struct
import sys


def read_header(path):
    """(machine, pure_managed, exec_bytes) or None when not a PE."""
    with open(path, "rb") as f:
        b = f.read(0x2000)
        if b[:2] != b"MZ" or len(b) < 0x40:
            return None
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        if pe + 24 > len(b) or b[pe:pe + 4] != b"PE\0\0":
            return None
        machine, nsec = struct.unpack_from("<HH", b, pe + 4)
        osz = struct.unpack_from("<H", b, pe + 20)[0]
        opt = pe + 24
        magic = struct.unpack_from("<H", b, opt)[0]
        dirs = opt + (112 if magic == 0x20B else 96)
        clr = struct.unpack_from("<I", b, dirs + 14 * 8)[0] if dirs + 120 <= len(b) else 0
        ex = 0
        secs = []
        for s in range(nsec):
            o = opt + osz + s * 40
            if o + 40 > len(b):
                break
            vs, rva, rs, rp = struct.unpack_from("<IIII", b, o + 8)
            secs.append((rva, max(vs, rs), rp))
            if struct.unpack_from("<I", b, o + 36)[0] & 0x20000020:
                ex += max(vs, rs)
        managed = False
        if clr:
            # COR20 header flags (+16): COMIMAGE_FLAGS_ILONLY means no native code.
            for rva, size, rp in secs:
                if rva <= clr < rva + size:
                    f.seek(rp + clr - rva + 16)
                    fl = f.read(4)
                    managed = len(fl) == 4 and struct.unpack("<I", fl)[0] & 1 != 0
                    break
        return machine, managed, ex


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def discover(cache, out):
    os.makedirs(out, exist_ok=True)
    games = {}
    for store in sorted(os.listdir(cache)):
        sd = os.path.join(cache, store)
        if not os.path.isdir(sd):
            continue
        for gid in sorted(os.listdir(sd)):
            gd = os.path.join(sd, gid)
            meta = {}
            try:
                meta = json.load(open(os.path.join(gd, "meta.json")))
            except Exception:
                pass
            name = meta.get("name") or meta.get("folder") or gid
            games[f"{store}/{gid}"] = (name, os.path.join(gd, "files"))
    by_hash = {}
    skipped = collections.Counter()
    skipped_files = collections.defaultdict(list)
    for gk, (name, root) in games.items():
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if not fn.lower().endswith((".exe", ".dll")):
                    continue
                p = os.path.join(dp, fn)
                try:
                    if os.path.islink(p):
                        continue
                    size = os.path.getsize(p)
                    if size < 4096:
                        skipped["stub (< 4 KiB)"] += 1
                        continue
                    h = read_header(p)
                except Exception as e:
                    skipped[f"unreadable: {type(e).__name__}"] += 1
                    continue
                if h is None:
                    skipped["not a PE"] += 1
                    continue
                machine, managed, ex = h
                if machine not in (0x8664, 0x014C):
                    skipped[f"machine {machine:#x} (ARM / other)"] += 1
                    continue
                if managed:
                    skipped["pure .NET (IL only)"] += 1
                    continue
                if ex == 0:
                    skipped["no executable section"] += 1
                    continue
                key = sha(p)
                rec = by_hash.setdefault(
                    key,
                    {"path": p, "name": fn, "size": size, "machine": machine, "games": {}},
                )
                rec["games"].setdefault(gk, []).append(os.path.relpath(p, root))
    with open(os.path.join(out, "list.tsv"), "w") as f:
        for key, r in sorted(by_hash.items(), key=lambda kv: (kv[1]["name"].lower(), kv[1]["size"])):
            f.write(f"{key[:12]}\t{r['path']}\n")
    json.dump(
        {
            "games": {k: v[0] for k, v in games.items()},
            "binaries": {k[:12]: r for k, r in by_hash.items()},
        },
        open(os.path.join(out, "owners.json"), "w"),
        indent=1,
    )
    json.dump(dict(skipped), open(os.path.join(out, "skipped.json"), "w"), indent=1)
    print(f"{len(games)} games, {len(by_hash)} unique binaries, skipped {dict(skipped)}")


def rank(rows, n_games_total):
    """rows: label -> {ext, reasons, static, bins:{name:{games:set,count}}} -> sorted list."""
    out = []
    for label, r in rows.items():
        games = set()
        for b in r["bins"].values():
            games |= b["games"]
        out.append((label, r, games))
    out.sort(key=lambda t: (-len(t[2]), -t[1]["static"], t[0]))
    return out


# Opcodes and forms no compiler emits: where they show up in a PE they are data
# decoded as code, packer/obfuscator output or anti-debug tricks.
LEGACY = {
    "les", "lds", "lss", "lfs", "lgs", "bound", "int1", "popa", "pusha", "enter",
    "arpl", "fndisi", "fneni", "fnsetpm", "fstpnce", "reservednop", "ud0", "ud1",
}
ODD_REASONS = (
    "string addressing", "16-bit", "ENTER with", "legacy i386", "selector load",
    "non-GPR register operand", "pop operand size", "call form", "jump form",
    "ret form", "memory operand size",
)


def impact(label, why, ngames, static):
    base = label.split()[-1] if label.split() else label
    if base in LEGACY or any(r in why for r in ODD_REASONS):
        return "misdecode?"
    if ngames >= 3 or static >= 100:
        return "hot"
    if ngames >= 2 or static >= 10:
        return "warm"
    return "rare"


def report(out, raw):
    own = json.load(open(os.path.join(out, "owners.json")))
    skipped = json.load(open(os.path.join(out, "skipped.json")))
    names, bins = own["games"], own["binaries"]
    mods = {}
    feats = collections.defaultdict(collections.Counter)
    miss = {t: collections.defaultdict(dict) for t in "UGS"}
    for ln in open(raw):
        f = ln.rstrip("\n").split("\t")
        if f[0] == "M":
            mods[f[1]] = dict(path=f[2], arch=f[3], avx=f[4], insts=int(f[5]), user=int(f[6]), sys=int(f[7]), gated=int(f[8]))
        elif f[0] == "F":
            feats[f[1]][f[2]] += int(f[3])
        else:
            miss[f[0]][f[1]][(f[2], f[3], f[4])] = int(f[5])
    by_path = {m["path"]: (k, m) for k, m in mods.items()}
    for k, m in mods.items():
        m["name"] = bins[k]["name"]
        m["games"] = set(bins[k]["games"])
    # per label aggregates, per arch
    agg = {a: {"U": {}, "G": {}, "S": {}} for a in ("x64", "x86")}
    avx_bins = collections.defaultdict(lambda: collections.defaultdict(int))
    for k, m in mods.items():
        for tag in "UGS":
            for (label, ext, why), c in miss[tag].get(m["path"], {}).items():
                r = agg[m["arch"]][tag].setdefault(label, dict(ext=ext, reasons=collections.Counter(), static=0, bins={}))
                r["static"] += c
                r["reasons"][why] += c
                r["bins"][m["name"]] = dict(games=m["games"], count=r["bins"].get(m["name"], {}).get("count", 0) + c)
    for k, m in mods.items():
        for ft, c in feats.get(m["path"], {}).items():
            if "VEX" in ft or "EVEX" in ft:
                avx_bins[ft][m["arch"] + "_bins"] = avx_bins[ft].get(m["arch"] + "_bins", 0) + 1
                avx_bins[ft][m["arch"] + "_insts"] = avx_bins[ft].get(m["arch"] + "_insts", 0) + c
    # per game
    gm = collections.defaultdict(list)
    for k, m in mods.items():
        for g in m["games"]:
            gm[g].append(m)
    o = []
    w = o.append
    ms = list(mods.values())
    def tot(arch, key):
        return sum(m[key] for m in ms if m["arch"] == arch)
    def cnt(arch, ok=lambda m: True):
        return sum(1 for m in ms if m["arch"] == arch and ok(m))
    g64 = {g for g, v in gm.items() if any(m["arch"] == "x64" for m in v)}
    g32 = {g for g, v in gm.items() if any(m["arch"] == "x86" for m in v)}
    w("# Game-library ISA sweep\n")
    w("Static census (`verify/isa-census`, recursive descent from `.pdata`/exports/entry/relocations) of every x86/x86-64 PE binary in a local game library, against Armor's frontend as shipped: PE32+ = `Mode::X64` with AVX/AVX2/FMA/F16C/BMI on (`ARMOR_AVX=1` default in `libarm64ecarmor.dll`); PE32 = `Mode::X86` with AVX off (the WoW64 CPU hides AVX from 32-bit guests, `engine.rs`). Source: `$ARMOR_GAME_CACHE/*/*/files` (`extras/` and `record/` skipped). Base `b4e87e0`.\n")
    w("Reproduce: `python3 -I verify/isa-census/sweep.py discover CACHE OUT`, `isa-census --raw OUT/list.tsv > OUT/raw.tsv`, `sweep.py report OUT OUT/raw.tsv`.\n")
    w("## Summary\n")
    w("| | x64 (PE32+) | x86 (PE32) | Total |")
    w("|---|---:|---:|---:|")
    w(f"| Games scanned (any binary of that arch) | {len(g64)} | {len(g32)} | {len(gm)} (both arches in {len(g64 & g32)}) |")
    w(f"| Unique binaries (by SHA-256) | {cnt('x64')} | {cnt('x86')} | {len(ms)} |")
    pairs = lambda a: sum(len(m['games']) for m in ms if m['arch'] == a)
    w(f"| (game, binary) pairs | {pairs('x64')} | {pairs('x86')} | {pairs('x64') + pairs('x86')} |")
    w(f"| Instructions decoded | {tot('x64','insts'):,} | {tot('x86','insts'):,} | {tot('x64','insts') + tot('x86','insts'):,} |")
    w(f"| User-mode unhandled (static) | {tot('x64','user'):,} | {tot('x86','user'):,} | {tot('x64','user') + tot('x86','user'):,} |")
    w(f"| CPUID-hidden features Armor rejects (static, AES/SHA/AVX-512/...) | {tot('x64','gated'):,} | {tot('x86','gated'):,} | {tot('x64','gated') + tot('x86','gated'):,} |")
    w(f"| Privileged / system rejects (static) | {tot('x64','sys'):,} | {tot('x86','sys'):,} | {tot('x64','sys') + tot('x86','sys'):,} |")
    z = lambda a: cnt(a, lambda m: m['user'] == 0)
    w(f"| Binaries at 0.000 % user-mode unhandled | {z('x64')} / {cnt('x64')} | {z('x86')} / {cnt('x86')} | {z('x64') + z('x86')} / {len(ms)} |")
    gz = lambda gs: sum(1 for g in gs if all(m['user'] == 0 for m in gm[g]))
    w(f"| Games with every binary at 0 user-mode unhandled | {gz(g64)} / {len(g64)} | {gz(g32)} / {len(g32)} | {gz(set(gm))} / {len(gm)} |")
    w("")
    w("Skipped before the census: " + ", ".join(f"{v} {k}" for k, v in sorted(skipped.items())) + ". Identical files (SHA-256) are decoded once and credited to every game that ships them. Counts are static (decoded occurrences, not executed), so dead code, packed sections and data that decodes as code add noise; the census is an upper bound on what a game can hit.\n")
    # Work list: user-mode gaps that are not legacy-opcode noise, both arches.
    work = []
    for arch in ("x64", "x86"):
        for label, r, games in rank(agg[arch]["U"], len(gm)):
            why = r["reasons"].most_common(1)[0][0]
            if impact(label, why, len(games), r["static"]) != "misdecode?":
                work.append((arch, label, r, games, why))
    w("## Work list: real user-mode gaps\n")
    w("User-mode instructions Armor rejects although CPUID advertises them (or they are base ISA), minus legacy opcodes and odd forms no compiler emits (`misdecode?` rows in the full tables below). The tables further down hold every mnemonic. Most of the cheap fixes are 2-6 instruction SSE/x87 forms.\n")
    w("| Mnemonic | Arch | ISA | Games | Static | Modules (static) | Frontend reason |")
    w("|---|---|---|---:|---:|---|---|")
    for arch, label, r, games, why in sorted(work, key=lambda t: (-len(t[3]), -t[2]["static"])):
        bl = sorted(r["bins"].items(), key=lambda kv: -kv[1]["count"])
        mod = ", ".join(f"`{n}` ({d['count']})" for n, d in bl[:3]) + (f" +{len(bl) - 3}" if len(bl) > 3 else "")
        w(f"| `{label}` | {arch} | {r['ext']} | {len(games)} | {r['static']} | {mod} | {why} |")
    w("")
    w("## Reading the tables\n")
    w("- **Games** credits a shared binary to every game that ships it (`d3dcompiler_4x`, `libcef`, `EOSSDK-Win64-Shipping`, `UnityPlayer`, `steam_api`, `dbghelp`), so one gap in a redistributable shows up as many games.")
    w("- **Static** is decoded occurrences, not executed ones. Recursive descent also decodes data tables in `.text`, packer stubs and anti-debug traps; PlanetSide2 (`PlanetSide2_x64.exe`, 2.5 M instructions) and the BattlEye/EAC launchers are mostly that. `misdecode?` marks opcodes no compiler emits.")
    w("- **User-mode unhandled** is what to implement; **CPUID-hidden** needs no work while CPUID stays as is (AES-NI, PCLMULQDQ, SHA, ADX, RDRAND/RDSEED, LZCNT, 3DNow!, XOP, AVX-512, and AVX/FMA/BMI on PE32); **privileged / system** is ring-0 or probe code (`in`/`out`/`cli`/`sti`/`retf`/`iretd`/`arpl`/`insb`/far `jmp`) that should keep faulting.")
    w("- A mnemonic only counts as hidden when every feature it needs is unadvertised. `crc32` (SSE4.2), `phminposuw`/`mpsadbw` (SSE4.1) and `maskmovdqu` (SSE2) are advertised, so any game that checks CPUID and takes them will `#UD`.\n")
    for arch, title in (("x64", "x64 (PE32+)"), ("x86", "x86 (PE32)")):
        for tag, sub, expl in (("U", "user-mode unhandled", "CPUID advertises the feature (or it is base ISA) and Armor rejects it: `#UD` if executed; implement"), ("G", "CPUID-hidden features", "Armor rejects them but never advertises the feature in CPUID, so games that check take a fallback; only a game that skips the check would `#UD` (not a work item unless one does)"), ("S", "privileged / system probes", "ring-0 or hardware probes (anti-cheat, packers, dead code); `#UD`/`SIGILL` is the right guest outcome")):
            rows = rank(agg[arch][tag], len(gm))
            w(f"## {title}: {sub} ({len(rows)} mnemonics)\n")
            if not rows:
                w("None.\n")
                continue
            w(f"{expl}. Sorted by games affected, then static count. Impact guess: `misdecode?` = legacy opcode or odd form no compiler emits (data decoded as code, packers, anti-debug); otherwise hot = 3+ games or 100+ static, warm = 2 games or 10+ static, rare = otherwise (static counts only, no execution data).\n")
            w("| # | Mnemonic | ISA | Games | Static | Impact | Modules (static) | Frontend reason |")
            w("|---:|---|---|---:|---:|---|---|---|")
            cap = len(rows) if tag == "U" else 40
            for i, (label, r, games) in enumerate(rows[:cap], 1):
                bl = sorted(r["bins"].items(), key=lambda kv: -kv[1]["count"])
                why = r["reasons"].most_common(1)[0][0]
                mod = ", ".join(f"`{n}` ({d['count']})" for n, d in bl[:4]) + (f" +{len(bl) - 4} more" if len(bl) > 4 else "")
                why = r["reasons"].most_common(1)[0][0]
                w(f"| {i} | `{label}` | {r['ext']} | {len(games)} | {r['static']} | {impact(label, why, len(games), r['static'])} | {mod} | {why} |")
            if len(rows) > cap:
                w(f"\n+{len(rows) - cap} more mnemonics (rarer; every record is in the `--raw` output).")
            w("")
    w("## AVX / FMA / BMI users\n")
    w("Binaries that contain VEX/EVEX code, by encoding feature (static instruction counts). On x64 these are translated; on x86 they stay hidden behind CPUID (not counted as unhandled above).\n")
    w("| Feature | x64 binaries | x64 insts | x86 binaries | x86 insts |")
    w("|---|---:|---:|---:|---:|")
    for ft, d in sorted(avx_bins.items(), key=lambda kv: -(kv[1].get("x64_insts", 0) + kv[1].get("x86_insts", 0))):
        w(f"| {ft} | {d.get('x64_bins', 0)} | {d.get('x64_insts', 0)} | {d.get('x86_bins', 0)} | {d.get('x86_insts', 0)} |")
    w("")
    avx_by_bin = collections.defaultdict(lambda: collections.Counter())
    for m in ms:
        for ft, c in feats.get(m["path"], {}).items():
            if "VEX" in ft or "EVEX" in ft:
                avx_by_bin[m["name"]][ft] += c
    top = sorted(avx_by_bin.items(), key=lambda kv: -sum(kv[1].values()))[:25]
    w("Largest AVX-family modules: " + ", ".join(f"`{n}` ({sum(c.values())})" for n, c in top) + ".\n")
    w("## Per-game readiness\n")
    w("Arch = arch of the game's native binaries (`x64+x86` = ships both). Every mnemonic Armor rejects in user mode over all the game's binaries, with static counts; `Real gaps` is the work list, `Likely misdecode` the legacy-opcode noise. A game is fully clean when both columns say none.\n")
    w("| Game | Store | Arch | Binaries | Instructions | User-mode unhandled | Real gaps (mnemonic: static) | Likely misdecode (mnemonic: static) | CPUID-gated |")
    w("|---|---|---|---:|---:|---:|---|---|---:|")
    rows = []
    for g, v in gm.items():
        a = {m["arch"] for m in v}
        arch = "x64+x86" if len(a) == 2 else next(iter(a))
        real, junk = collections.Counter(), collections.Counter()
        for m in v:
            for (label, ext, why), c in miss["U"].get(m["path"], {}).items():
                (junk if impact(label, why, 1, 1) == "misdecode?" else real)[label] += c
        rows.append((g, arch, v, real, junk))
    rows.sort(key=lambda t: (-sum(t[3].values()), -sum(t[4].values()), names[t[0]].lower()))
    fmt = lambda c: ", ".join(f"`{l}` {n}" for l, n in c.most_common()) or "none"
    for g, arch, v, real, junk in rows:
        tot_u = sum(real.values()) + sum(junk.values())
        w(f"| {names[g]} | {g.split('/')[0]} | {arch} | {len(v)} | {sum(m['insts'] for m in v):,} | {tot_u} | {fmt(real)} | {fmt(junk)} | {sum(m['gated'] for m in v):,} |")
    w("")
    print("\n".join(o))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "discover":
        discover(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
