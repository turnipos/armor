# macOS executor and Rosetta checks

[Run 49891903053, macos-15](https://github.com/turnipos/armor/actions/runs/49891903053/job/153754842994)
at `de348ee9` used macOS 15.8.3 (24H241). Rosetta installed successfully.
The `armor-exec` library reported **187 passed, 14 failed, 4 ignored**.
A subsequent run with host-feature logging confirmed GitHub-hosted `macos-15`
runs on an **`Apple M1 (Virtual)`** VM with `FEAT_AFP=0`, `FEAT_RPRES=0`,
macOS 15.8.3 Rosetta (no `XSAVE`/`XRSTOR`, crashes on `avx2` synchronous exceptions),
and no nested Docker for `armor-qemu-oracle` tie-breakers (141 `no-verdict` cases
under strict smoke). [CI](../.github/workflows/ci.yml) therefore scopes hosted
`macos-15` to non-Rosetta workspace crates, `armor-exec --test afp`,
`armor-arm64ec-pure`, `armor-codegen`, and `reproducible-artifacts`, without
claiming Rosetta or AFP coverage on M1 VMs. Full Rosetta `armor-exec` and strict
`difffuzz smoke` runs require an AFP-capable (`FEAT_AFP=1`) Mac with Rosetta and
Docker (`tools/gate.sh --require-all` or the block below).

| Failures on that run | What to check on a fresh run |
|---|---|
| 3 Rosetta invalid opcodes before the comparison | Fault RIPs relative to the case start were `+0x9b` and `+0x84` (XSAVE), `+0x8a` (XRSTOR). A reference failure leaves the comparison unresolved and fails the test. The separate Armor-only XCR0 checks must still run. |
| 1 disk cache invalidation assertion (6 loads, expected 0) | Disabling already-absent AFP gives the same key. The test now disables FlagM2 in that case, verifies different file names, then requires zero loads and a fresh compile. |
| 10 other state or exception assertions | Include the scalar `vcmpsd` predicate 0: actual upper lane 0, expected `0xdeadbeefcafebabe`. Keep every expectation. The failure now includes the guest input, requested, detected and effective features and a fresh translation, not a dump of the live cache. |

The Mac oracle now restricts AFP for lowering as well as FPCR setup; RPRES
requires both effective AFP and host RPRES. Previously the two paths could
disagree on a non-AFP Mac. This is not evidence that all ten assertions share
a cause. A fallback run is **not** AFP coverage.

## Rerun independently

Use an Apple Silicon Mac, a native arm64 terminal, the pinned Rust toolchain,
Xcode command-line tools and Rosetta. Record the host profile and run on an
AFP-capable Mac with a working XSAVE/XRSTOR reference before closing this
issue. Repeat on a non-AFP Mac for the fallback. If Rosetta needs an
adjudication tie-breaker, see [the QEMU setup](TESTING.md#executors-and-their-known-limits).

From the repository root, this block records each exit status and runs strict
smoke even when the workspace fails. It exits nonzero on any failed check.

```bash
bash <<'BASH'
set -u
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || exit 2
out=$(mktemp -d "${TMPDIR:-/tmp}/armor-mac.XXXXXX") || exit 2
echo "Logs: $out"
{
  git rev-parse HEAD
  sw_vers
  rustc -Vv
  for key in machdep.cpu.brand_string hw.optional.arm.FEAT_AFP hw.optional.arm.FEAT_RPRES; do
    sysctl "$key" || echo "$key unavailable"
  done
  arch -x86_64 /usr/bin/uname -m
} >"$out/host.log" 2>&1 || { cat "$out/host.log"; exit 2; }
cat "$out/host.log"
failed=0
check() {
  local name=$1 status
  shift
  "$@" >"$out/$name.log" 2>&1
  status=$?
  printf '%s: exit %d\n' "$name" "$status" | tee -a "$out/results.txt"
  if (( status != 0 )); then failed=1; fi
}
check features cargo test -p armor-exec --test afp -- --nocapture
check cache cargo test -p armor-exec --lib diskcache_tests::invalidates_on_version_feature_opts_base_and_pe_mismatch -- --exact --nocapture
check scalar cargo test -p armor-exec --lib tests::avx_tests::avx_all_32_vcmp_predicates_exact_masks_and_ie -- --exact --nocapture
check xsave cargo test -p armor-exec --lib tests::xsave_tests:: -- --nocapture
check workspace cargo test --workspace --no-fail-fast
check pure cargo test --manifest-path crates/armor-arm64ec/pure/Cargo.toml --target-dir target
check budget cargo test -p armor-codegen
check smoke cargo run --release -q -p difffuzz -- smoke --strict --out "$out/smoke"
exit "$failed"
BASH
```

Verify the filters actually ran: three capability tests on macOS, one cache
test, one scalar test and six XSAVE-family tests. Linux ARM64 runs only the
two portable capability tests in `cargo test -p armor-exec --test afp`.
For strict smoke, require **4,500/4,500** agreements across 14 sets, zero
unexpected mismatches, zero expected failures and zero no-verdict cases.
Keep the workspace and smoke outcomes separate; neither replaces the other.
