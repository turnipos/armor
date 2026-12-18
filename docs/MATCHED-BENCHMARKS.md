# Matched ARM64 Wine benchmarks

Use this protocol to compare **one pinned pair of builds on one ARM64 stack**.
It supplies a schedule and an offline evidence check, not measured results, a
game driver, a trace collector, or proof that a DLL was built from a given SHA.
The [example plan](../tools/matched-bench.example.json) deliberately fails
until filled. You need both guest widths, independent reference outputs, and
device-side module, execution and presentation telemetry. Missing evidence
means **incomplete**, not zero time, parity or a win.

## 1. Freeze the inputs before timing

On a clean checkout with the [build prerequisites](../README.md), build the
two standalone DLLs into otherwise empty directories. Use the separate source
checkout that actually produced the FEX binaries. For example, from the root:

```sh
set -eu
: "${FEX_SRC:?source checkout for the comparison build}"
: "${FEX_DLLS:?directory with both direct FEX DLLs}"
git rev-parse HEAD
git -C "$FEX_SRC" rev-parse HEAD
out=$(mktemp -d)
export DLLDIR="$out/ec" WOW64_DLLDIR="$out/wow"
tools/build-armor-dll.sh --standalone "$DLLDIR/libarm64ecarmor.dll"
crates/armor-wow64/build.sh --standalone "$WOW64_DLLDIR/libwow64armor.dll"
shasum -a 256 "$DLLDIR/libarm64ecarmor.dll" "$WOW64_DLLDIR/libwow64armor.dll" \
  "$FEX_DLLS/libarm64ecfex.dll" "$FEX_DLLS/libwow64fex.dll"
cp tools/matched-bench.example.json "$out/plan.json"
```

- Record both source URLs, full 40-hex revisions, release build recipes,
  compiler versions and patches. Pin the four SHA-256s printed above. The FEX
  **test corpus** revision, a Proton tar name, and an ARMOR proxy forwarding to
  FEX are not FEX build identities. A vendor build is not upstream. Use another
  plan to compare upstream if the same frontend is available.
- Follow the [Wine setup](../verify/wine/README.md) on a disposable target.
  Explicitly mount the pinned paths; a file on the host is not proof of a
  loaded file. Restore identical isolated prefixes for each engine. Match the
  ARM64 device, OS/kernel, Wine tree and RootFS artifact hashes, driver,
  renderer, DXVK/VKD3D, resolution, quality, affinity, power policy, charger,
  fan, starting temperature band and background load. Do not mix VM and
  handheld results.
- Run `defaults` first with clean per-app settings. In a separate `matched`
  plan require equal **effective** settings at each width: `afp`, `avx` and
  `loops` are `on`/`off`; `stack`, `vector` and `rep` are `ordered`/`relaxed`;
  describe the active TSO mechanism in `tso`. Use `f64` or `f80` for x87.
  ARMOR uses `f64` even if asked for full precision. Inspect inherited
  [FEX settings](ENVIRONMENT.md); do not infer equivalence from variable
  names. Keep unsupported precision, unverifiable settings and mismatches out
  of matched claims. Do not weaken a correctness check to make a pair match.
- Identify every translated image by role, name, width and hash. `guest` is
  the actual timed program; add `launcher`, `helper1`, etc. Record the exact
  guest command. Hash a saved input manifest covering the version, data,
  seeds, iteration count, save/replay, route, cache preparation and timing
  boundaries. Hash the **independent native reference** for `expected_sha256`.
  Define its canonical bytes before timing, e.g. workload name and checksum
  with LF, excluding only known variable fields. Include every checked output.

## 2. Choose the denominator

Use external, pinned `tb.exe` builds (not bundled). The macOS
[`tb_bench`](../verify/armor-exec/src/tb_bench.rs) is an internal diagnostic,
not this comparison. Predeclare the full suite, including hard cases; the
starter set is a regression shortlist, not a general score.

| Starter condition | Timed unit and separate attribution pass |
|---|---|
| i386 LZ4 | Launch to successful exit, including full round-trip check. Separately time input generation, compression, decompression and comparison on identical input. |
| i386 interpreter | Fixed program and iteration count in a fresh process per attempt. Avoid alternating static state across calls. Separate dispatch from arithmetic/indexing. |
| x64 virtual calls | Preserve the aggregate checksum. Separately measure virtual methods, function pointers and switch dispatch, varying target diversity. |
| Game frame pacing | Fixed active gameplay replay from the same save, not a menu. Verify scene checkpoints, visuals, audio, input, save/reload and clean exit. Repeat on a held-out route. |

Keep cold translator, warm translator, shaders and OS cache states explicit.
Warm identically in untimed processes, checking their outputs too. Separate
first launch from warm play. Use `scene_seconds: 0` for CPU work, at least
120 for gameplay. `cap_fps: 0` means uncapped; capped parity is censored.
Use a different plan for sustained thermal runs and equal-FPS power checks.

## 3. Collect in ticket order

Fill the plan, replacing every null. Choose a fresh random `session` and
freeze the file byte-for-byte. From the repo root, with Python 3.11+:

```sh
python3 tools/matched-bench.py schedule "$out/plan.json" > "$out/tickets.jsonl"
# Device collector writes runs.jsonl and the two files per ticket described below.
python3 tools/matched-bench.py check "$out/plan.json" "$out/runs.jsonl" > "$out/summary.json"
```

After separate pilots, take at least ten independent pairs per case. The
schedule balances AB/BA using the plan hash. Do not reorder, trim outliers
or replace a failed attempt. Append one JSON object per line. For failures
retain `ticket`, `status` (e.g. `no_boot`, `menu`, `wrong_output`, `timeout`),
reason and logs. A complete row has **exactly** these fields:

| Fields | Device collector contract |
|---|---|
| `ticket`, `status`, `exit_code`, `timeout`, `profiled` | Original ticket object; `"complete"`, `0`, `false`, `false` only after every required check and child exit. Record attribution runs separately. |
| `host`, `work` | Observed values in the same shape as the plan. Re-measure instead of copying expected values. |
| `processes`, `capture_pid` | Object keyed by the exact roles in `work.images`; integer PID supplying measurements must be the guest's. See below. |
| `log_sha256` | Hash of adjacent `<ticket.id>.log`, starting with the ID and LF, followed by the raw evidence. Write canonical observed result bytes to adjacent `<ticket.id>.output`. |
| `diagnostics` | `null` if unavailable, otherwise `{"compile_ms": …, "load_ms": …, "compile_scope": "includes_load"}` or `"excludes_load"`. [Runtime compile counters](../crates/armor-runtime/src/cache.rs) can include loading and checkpointing across callers. Never sum them or subtract them from wall time. |
| CPU only: `elapsed_ms` | Positive monotonic elapsed milliseconds, same launch-to-exit boundaries on both engines. |
| Game only: `ready_ms`, `frame_us`, `visual_ok` | Launch to playable milliseconds, then chronological positive integer microseconds between actual presentations through the first interval reaching the duration (≥100 intervals); require `true` for verified visuals. |

Each process has `pid`, `mode` (`standalone` ARMOR or `direct` FEX),
`modules` (all loaded translator DLL basenames in lowercase mapped to their
observed SHA-256), `entries` (positive integer count of actual translated-code
entries), `fallback` (must be `false`) and `effective` (same fields as that
width's plan). Save module paths, hashes, counter sources and command lines
in the raw log. A requested registry selection, compilation count or helper's
stats are insufficient. Collect this on **both** engines; if the target lacks
an execution counter, stop short of a speed comparison.

## 4. Read the report

The checker stops at the first error with nonzero status and **no summary**.
Keep the whole attempt ledger and report missing, failed and completed counts.
On success it returns the plan plus per-case medians, paired ARMOR minus FEX
deltas, range and a descriptive percentile interval (2,000 bootstrap resamples
of whole pairs). FPS is frames divided by total interval time. The 1% low is
the reciprocal mean of the slowest ceiling 1% of intervals. p95/p99 are
nearest-rank frame times. Preselect elapsed time or p99, show both directions,
and disclose cap, thermal drift and uncertainty. Do not generalize to other
builds or platforms.

This is a consistency check on collector-supplied evidence, not attestation.
Audit the raw logs, provenance, normalization and process inventory before
publication. For a runnable **synthetic** example and negative cases:
`python3 tools/test-matched-bench.py -v`. No ARM64 host is needed for that test.
