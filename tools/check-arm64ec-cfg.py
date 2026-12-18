#!/usr/bin/env python3
"""Lint shared ARM64EC crates for bare `target_arch = "aarch64"` cfgs.

On Rust's `arm64ec-pc-windows-msvc` target, `target_arch` is `"arm64ec"`, NOT
`"aarch64"`. A bare `#[cfg(target_arch = "aarch64")]` (or `not(...)` / `all(...)`
/ `cfg!(...)` / `#[cfg_attr(...)]`) silently disables AArch64 code on ARM64EC
(commits 4f977fc, 1c84944).

Every `target_arch = "aarch64"` predicate in `crates/armor-arm64ec` and its
transitive local path dependencies must either:
  1. Be paired with `target_arch = "arm64ec"` inside the same `any(...)`, or
  2. Carry an explicit opt-out comment on the same or preceding comment line:
     `// arm64ec-intentionally-excluded: <non-empty reason>`
     (or `# arm64ec-intentionally-excluded: <reason>` in Cargo.toml).

Usage:
  tools/check-arm64ec-cfg.py              # scan armor-arm64ec + all local deps
  tools/check-arm64ec-cfg.py PATH...      # scan specific files or directories
  tools/check-arm64ec-cfg.py --self-test  # run internal parser/lint tests
"""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64EC_CRATE = ROOT / "crates" / "armor-arm64ec"

RS_OPTOUT_RE = re.compile(r"//\s*arm64ec-intentionally-excluded\s*:\s*(\S.*)")
TOML_OPTOUT_RE = re.compile(r"#\s*arm64ec-intentionally-excluded\s*:\s*(\S.*)")


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    expr: str
    reason: str


# ---------------------------------------------------------------------------
# cfg(...) boolean predicate parser
# ---------------------------------------------------------------------------

_CFG_TOKEN_RE = re.compile(
    r'\s*(?:'
    r'(?P<lparen>\()|'
    r'(?P<rparen>\))|'
    r'(?P<comma>,)|'
    r'(?P<eq>=)|'
    r'(?P<str>"(?:\\.|[^"\\])*")|'
    r'(?P<ident>[A-Za-z_][A-Za-z0-9_]*)'
    r')'
)


@dataclass(frozen=True)
class CfgCall:
    name: str
    args: tuple["CfgNode", ...]


@dataclass(frozen=True)
class CfgKV:
    key: str
    value: str


@dataclass(frozen=True)
class CfgIdent:
    name: str


CfgNode = CfgCall | CfgKV | CfgIdent


def _tokenize_cfg(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        m = _CFG_TOKEN_RE.match(expr, pos)
        if not m:
            if expr[pos].isspace():
                pos += 1
                continue
            # Unexpected token (e.g. raw string or path): skip one char safely.
            pos += 1
            continue
        kind = m.lastgroup
        assert kind is not None
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


def _parse_cfg_node(tokens: list[tuple[str, str]], i: int) -> tuple[CfgNode | None, int]:
    if i >= len(tokens):
        return None, i
    kind, val = tokens[i]
    if kind != "ident":
        return None, i + 1
    i += 1
    if i < len(tokens) and tokens[i][0] == "eq":
        i += 1
        if i < len(tokens) and tokens[i][0] == "str":
            s = tokens[i][1][1:-1]
            return CfgKV(val, s), i + 1
        return CfgIdent(val), i
    if i < len(tokens) and tokens[i][0] == "lparen":
        i += 1
        args: list[CfgNode] = []
        while i < len(tokens) and tokens[i][0] != "rparen":
            node, i = _parse_cfg_node(tokens, i)
            if node is not None:
                args.append(node)
            if i < len(tokens) and tokens[i][0] == "comma":
                i += 1
        if i < len(tokens) and tokens[i][0] == "rparen":
            i += 1
        return CfgCall(val, tuple(args)), i
    return CfgIdent(val), i


def parse_cfg_expr(expr: str) -> CfgNode | None:
    tokens = _tokenize_cfg(expr)
    node, _ = _parse_cfg_node(tokens, 0)
    return node


def _is_arch(node: CfgNode, arch: str) -> bool:
    return isinstance(node, CfgKV) and node.key == "target_arch" and node.value == arch


def _contains_arch(node: CfgNode, arch: str) -> bool:
    if _is_arch(node, arch):
        return True
    if isinstance(node, CfgCall):
        return any(_contains_arch(a, arch) for a in node.args)
    return False


def _has_bare_aarch64(node: CfgNode) -> bool:
    """Return True if `node` contains a `target_arch = "aarch64"` not paired
    with `target_arch = "arm64ec"` inside an enclosing `any(...)`."""
    if _is_arch(node, "aarch64"):
        return True
    if isinstance(node, CfgCall):
        if node.name == "any":
            has_a64_direct = any(_is_arch(a, "aarch64") for a in node.args)
            has_ec_direct = any(_is_arch(a, "arm64ec") for a in node.args)
            # Every child that is a direct `target_arch = "aarch64"` is satisfied
            # iff a sibling in this `any(...)` is `target_arch = "arm64ec"`.
            # Nested sub-expressions (e.g. `any(all(linux, aarch64), ...)` where
            # the inner `all` is not paired) are still checked recursively unless
            # the whole `any` has a matching arm64ec branch.
            for a in node.args:
                if _is_arch(a, "aarch64"):
                    if not has_ec_direct:
                        return True
                elif _has_bare_aarch64(a):
                    # Allow e.g. `any(all(target_arch = "aarch64", ...), all(target_arch = "arm64ec", ...))`
                    # only if another branch mentions arm64ec.
                    if not (has_ec_direct or any(_contains_arch(b, "arm64ec") for b in node.args if b is not a)):
                        return True
            return False
        return any(_has_bare_aarch64(a) for a in node.args)
    return False


# ---------------------------------------------------------------------------
# Rust lexer / cfg attribute & cfg! extractor
# ---------------------------------------------------------------------------


def _mask_rust_comments_and_strings(src: str) -> str:
    """Replace comments with spaces (preserving newlines) and keep string contents
    intact only outside comments; strings inside non-cfg code are left as-is for
    cfg scanning, while comments are blanked so commented-out cfgs never match."""
    out = list(src)
    n = len(src)
    i = 0
    while i < n:
        c = src[i]
        # Line comment
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # Block comment (supports nesting)
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        if c in ("r", "b", "c"):
            j = i
            if c in ("b", "c") and j + 1 < n and src[j + 1] == "r":
                j += 1
            if src[j] == "r":
                # Only treat as raw string if not preceded by identifier char
                prev_ok = i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")
                k = j + 1
                hashes = 0
                while k < n and src[k] == "#":
                    hashes += 1
                    k += 1
                if prev_ok and k < n and src[k] == '"':
                    # Blank raw string body so fake `#[cfg(...)]` inside raw strings aren't matched.
                    end_seq = '"' + "#" * hashes
                    end = src.find(end_seq, k + 1)
                    if end == -1:
                        end = n
                    else:
                        end += len(end_seq)
                    for p in range(i, end):
                        if out[p] != "\n":
                            out[p] = " "
                    i = end
                    continue
        # Normal / byte / c string literal (blank only if NOT inside a cfg? No: we need
        # `"aarch64"` inside cfg(...) to remain readable! So leave normal strings intact,
        # and only skip over them so `//` or `/*` inside strings don't start comments.)
        if c == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        # Char literal / lifetime: skip `'a'` or `'\''` so `'"'` doesn't open a string
        if c == "'":
            if i + 2 < n and src[i + 1] == "\\":
                # escaped char literal like '\'' or '\x7f'
                end = src.find("'", i + 2)
                if end != -1 and end - i <= 8:
                    i = end + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'":
                i += 3
                continue
        i += 1
    return "".join(out)


def _find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(s)
    in_str = False
    while i < n:
        c = s[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_first_top_level_comma(s: str) -> str:
    depth = 0
    in_str = False
    i = 0
    while i < len(s):
        c = s[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            return s[:i]
        i += 1
    return s


def _has_optout(lines: list[str], start_line_1: int, end_line_1: int, pattern: re.Pattern[str]) -> bool:
    """Check for opt-out comment on any line in `[start_line_1, end_line_1]`
    or in the contiguous comment/attribute block immediately above `start_line_1`."""
    for ln in range(start_line_1, min(end_line_1, len(lines)) + 1):
        if pattern.search(lines[ln - 1]):
            return True
    ln = start_line_1 - 1
    while ln >= 1:
        stripped = lines[ln - 1].strip()
        if pattern.search(stripped):
            return True
        if stripped.startswith("//") or stripped.startswith("#"):
            ln -= 1
            continue
        break
    return False


_CFG_START_RE = re.compile(
    r'(?:#!?\s*\[\s*(?P<attr>cfg_attr|cfg)\s*\()|(?:\b(?P<macro>cfg)\s*!\s*\()'
)


def scan_rust_source(path_label: str, src: str) -> list[Violation]:
    masked = _mask_rust_comments_and_strings(src)
    lines = src.splitlines()
    violations: list[Violation] = []

    # Mask normal strings that are OUTSIDE attributes/cfg! by tracking string quotes
    # while scanning for _CFG_START_RE.
    # Compute byte ranges of normal strings in `masked` so a string literal containing
    # `#[cfg(target_arch = "aarch64")]` is never falsely matched.
    str_ranges: list[tuple[int, int]] = []
    i = 0
    n = len(masked)
    while i < n:
        c = masked[i]
        if c == "'":
            if i + 2 < n and masked[i + 1] == "\\":
                end = masked.find("'", i + 2)
                if end != -1 and end - i <= 8:
                    i = end + 1
                    continue
            elif i + 2 < n and masked[i + 2] == "'":
                i += 3
                continue
        if c == '"':
            start = i
            i += 1
            while i < n:
                if masked[i] == "\\":
                    i += 2
                    continue
                if masked[i] == '"':
                    i += 1
                    break
                i += 1
            str_ranges.append((start, i))
            continue
        i += 1

    def in_string(pos: int) -> bool:
        lo, hi = 0, len(str_ranges)
        while lo < hi:
            mid = (lo + hi) // 2
            s, e = str_ranges[mid]
            if pos < s:
                hi = mid
            elif pos >= e:
                lo = mid + 1
            else:
                return True
        return False

    for m in _CFG_START_RE.finditer(masked):
        if in_string(m.start()):
            continue
        open_paren = m.end() - 1
        close_paren = _find_matching_delim(masked, open_paren, "(", ")")
        if close_paren == -1:
            continue
        inner = masked[open_paren + 1 : close_paren]
        is_cfg_attr = m.group("attr") == "cfg_attr"
        pred_text = _split_first_top_level_comma(inner) if is_cfg_attr else inner
        if "aarch64" not in pred_text:
            continue
        node = parse_cfg_expr(pred_text)
        if node is None or not _has_bare_aarch64(node):
            continue
        start_line = src.count("\n", 0, m.start()) + 1
        end_line = src.count("\n", 0, close_paren) + 1
        if _has_optout(lines, start_line, end_line, RS_OPTOUT_RE):
            continue
        compact = " ".join(pred_text.split())
        violations.append(
            Violation(
                path=path_label,
                line=start_line,
                expr=compact,
                reason='bare `target_arch = "aarch64"` without `target_arch = "arm64ec"` in `any(...)`',
            )
        )

    return violations


_TOML_TARGET_CFG_RE = re.compile(r"""^\s*\[target\.\s*['"]cfg\((?P<expr>.*)\)['"]""")


def scan_cargo_toml(path_label: str, src: str) -> list[Violation]:
    lines = src.splitlines()
    violations: list[Violation] = []
    for idx, line in enumerate(lines, 1):
        m = _TOML_TARGET_CFG_RE.match(line)
        if not m:
            continue
        expr = m.group("expr")
        if "aarch64" not in expr:
            continue
        node = parse_cfg_expr(expr)
        if node is None or not _has_bare_aarch64(node):
            continue
        if _has_optout(lines, idx, idx, TOML_OPTOUT_RE):
            continue
        violations.append(
            Violation(
                path=path_label,
                line=idx,
                expr=" ".join(expr.split()),
                reason='bare `target_arch = "aarch64"` in Cargo.toml target cfg without `target_arch = "arm64ec"`',
            )
        )
    return violations


# ---------------------------------------------------------------------------
# Crate graph discovery
# ---------------------------------------------------------------------------


def discover_arm64ec_crates(root_crate: pathlib.Path) -> list[pathlib.Path]:
    """Walk `root_crate/Cargo.toml` and all transitive local path dependencies."""
    seen: dict[pathlib.Path, None] = {}
    queue = [root_crate.resolve()]
    while queue:
        crate_dir = queue.pop(0)
        if crate_dir in seen:
            continue
        manifest = crate_dir / "Cargo.toml"
        if not manifest.is_file():
            continue
        seen[crate_dir] = None
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        dep_tables: list[dict] = []
        for section in ("dependencies", "build-dependencies"):
            tbl = data.get(section)
            if isinstance(tbl, dict):
                dep_tables.append(tbl)
        target_tbl = data.get("target")
        if isinstance(target_tbl, dict):
            for entry in target_tbl.values():
                if isinstance(entry, dict):
                    for section in ("dependencies", "build-dependencies"):
                        tbl = entry.get(section)
                        if isinstance(tbl, dict):
                            dep_tables.append(tbl)
        for tbl in dep_tables:
            for spec in tbl.values():
                if isinstance(spec, dict) and "path" in spec:
                    dep_path = (crate_dir / spec["path"]).resolve()
                    if dep_path not in seen:
                        queue.append(dep_path)
    return sorted(seen.keys())


def scan_path(target: pathlib.Path, rel_root: pathlib.Path) -> tuple[int, list[Violation]]:
    files = 0
    violations: list[Violation] = []
    if target.is_file():
        candidates = [target]
    else:
        candidates = []
        manifest = target / "Cargo.toml"
        if manifest.is_file():
            candidates.append(manifest)
        for p in sorted(target.rglob("*.rs")):
            # Skip build outputs and unrelated nested crates' target dirs.
            if "target" in p.relative_to(target).parts:
                continue
            candidates.append(p)
    for p in candidates:
        files += 1
        try:
            label = str(p.resolve().relative_to(rel_root))
        except ValueError:
            label = str(p)
        text = p.read_text(encoding="utf-8")
        if p.name == "Cargo.toml":
            violations.extend(scan_cargo_toml(label, text))
        else:
            violations.extend(scan_rust_source(label, text))
    return files, violations


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def run_self_tests() -> int:
    # 1. Valid patterns that MUST pass
    valid_rs = r'''
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    fn ok_simple() {}

    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    fn ok_not_any() {}

    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "arm64ec"),
        target_feature = "crc"
    ))]
    fn ok_multiline_all() {}

    const OK_MACRO: bool = cfg!(any(target_arch = "aarch64", target_arch = "arm64ec"));

    #[cfg_attr(any(target_arch = "aarch64", target_arch = "arm64ec"), inline(always))]
    fn ok_cfg_attr() {}

    // arm64ec-intentionally-excluded: Linux-only syscall wrapper
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn ok_optout_prev_line() {}

    #[cfg(target_arch = "aarch64")] // arm64ec-intentionally-excluded: host unit test helper
    fn ok_optout_same_line() {}

    // #[cfg(target_arch = "aarch64")]  <-- commented out, must be ignored
    /* #[cfg(target_arch = "aarch64")] */
    const FAKE_STR: &str = "#[cfg(target_arch = \"aarch64\")]";
    const FAKE_RAW: &str = r#"#[cfg(target_arch = "aarch64")]"#;
    '''
    v = scan_rust_source("valid.rs", valid_rs)
    assert v == [], f"expected no violations in valid_rs, got {v}"

    # 2. Invalid patterns that MUST be flagged
    invalid_rs = r'''
    #[cfg(target_arch = "aarch64")]
    fn bad_bare() {}

    #[cfg(not(target_arch = "aarch64"))]
    fn bad_not_bare() {}

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "crc"
    ))]
    fn bad_multiline_all() {}

    #[cfg(all(target_arch = "aarch64", target_arch = "arm64ec"))]
    fn bad_impossible_all() {}

    const BAD_MACRO: bool = cfg!(target_arch = "aarch64");

    #[cfg_attr(target_arch = "aarch64", inline(always))]
    fn bad_cfg_attr() {}

    // arm64ec-intentionally-excluded:
    #[cfg(target_arch = "aarch64")]
    fn bad_empty_optout_reason() {}
    '''
    v = scan_rust_source("invalid.rs", invalid_rs)
    assert len(v) == 7, f"expected 7 violations in invalid_rs, got {len(v)}: {v}"

    # 3. Cargo.toml checks
    valid_toml = '''
[target.'cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))'.dependencies]
foo = "1"
# arm64ec-intentionally-excluded: linux-only
[target.'cfg(all(target_os = "linux", target_arch = "aarch64"))'.dependencies]
bar = "1"
'''
    assert scan_cargo_toml("valid/Cargo.toml", valid_toml) == []

    invalid_toml = '''
[target.'cfg(target_arch = "aarch64")'.dependencies]
foo = "1"
'''
    tv = scan_cargo_toml("invalid/Cargo.toml", invalid_toml)
    assert len(tv) == 1, f"expected 1 Cargo.toml violation, got {tv}"

    print("check-arm64ec-cfg: self-test passed (11 cases)")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return run_self_tests()

    if len(argv) > 1:
        targets = [pathlib.Path(a) for a in argv[1:]]
    else:
        targets = discover_arm64ec_crates(ARM64EC_CRATE)

    total_files = 0
    all_violations: list[Violation] = []
    for t in targets:
        n, vs = scan_path(t, ROOT)
        total_files += n
        all_violations.extend(vs)

    if all_violations:
        for v in all_violations:
            print(f"{v.path}:{v.line}: error: {v.reason}", file=sys.stderr)
            print(f"  cfg({v.expr})", file=sys.stderr)
        print(
            f"\ncheck-arm64ec-cfg: {len(all_violations)} violation(s) across {total_files} file(s).\n"
            'Fix: use `any(target_arch = "aarch64", target_arch = "arm64ec")`, or add\n'
            "`// arm64ec-intentionally-excluded: <reason>` if genuinely non-ARM64EC.",
            file=sys.stderr,
        )
        return 1

    crate_names = ", ".join(str(t.relative_to(ROOT)) if t.is_relative_to(ROOT) else str(t) for t in targets)
    print(f"check-arm64ec-cfg: ok ({total_files} files in [{crate_names}])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
