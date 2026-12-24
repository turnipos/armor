# Benchmarks

These are historical project measurements, not release scores. They do not include raw samples, spread or hashes of the timed DLLs. The commands below run the fixtures; they cannot recreate an unidentified build. None measures game FPS.

## Self-modifying code: Checked pages

**Wine in an arm64 Linux VM on Apple M4.** [`checked_loop`](../verify/wine/src/checked_loop.c#L31-L62) rewrites a loop count before each call. The split variant adds a forward branch. The time includes the rewrite and sum check, divided by total inner-loop passes. The fixture attempts 40 warmup calls (return value ignored), then checks sums over 200 timed calls.

| Loop, ns/pass (lower is better) | ARMOR inline (default) | FEX build tested | ARMOR dispatcher |
|---|---:|---:|---:|
| One region (`self`) | **0.32** | 0.42 | 31.4 |
| Two regions (`split`) | 0.57 | **0.50** | 30.3 |

Compared with the tested FEX build, ARMOR inline took about **24% less time** on one region and **14% more** on two. Both improved over ARMOR with `ARMOR_CHECKED_INLINE=0` (dispatcher). The [CI revision of FEX](../.github/workflows/ci.yml) identifies assembly tests, not the Wine DLL.

**Correctness is separate.** In the same program, [cross-thread checks](../verify/wine/src/checked_loop.c#L68-L109) reported both rewrites seen with ARMOR inline and both missed with the dispatcher and the tested FEX build. The inline elapsed times (21–23 ms and 24–31 ms) include a deliberate 20 ms sleep. They are not patch latency. The timed rows above describe subcases; a missed rewrite fails the program.

**Spin stress test.** [`hooked_ntdll`](../verify/wine/src/hooked_ntdll.c#L70-L140) reported 10,397 runs for ARMOR inline, 475 for its dispatcher and 7,633 for the tested FEX build. **21.9× compares ARMOR with itself** (10,397 / 475); the count ratio to FEX is 1.36×. The original report does not say whether it used the main counter or a sum. The fixture logs separate 6.5 s and 2.5 s counters, varies loop length, sleeps periodically, requests ARMOR sampling and accepts 10 of 19 hooks by default. Treat these as stress-test counts, not a throughput ranking.

After [building standalone DLLs](../README.md#wine) and preparing the [Wine environment](../verify/wine/README.md#setup) with both FEX DLLs available:

```sh
export DLLDIR="$PWD/crates/armor-arm64ec/out"
export WOW64_DLLDIR="$PWD/crates/armor-wow64/out/standalone"
cd verify/wine
./run.sh up && ./run.sh init && ./build.sh checked_loop hooked_ntdll
./run-all.sh "fex armor" checked_loop hooked_ntdll

# Separate ARMOR dispatcher controls. Check each exit status and RESULT.
./run.sh sel armor && ./run.sh wine ARMOR_SHIM=armor ARMOR_CHECKED_INLINE=0 -- /w/checked_loop.exe
./run.sh sel armor && ./run.sh wine ARMOR_SHIM=armor ARMOR_CHECKED_INLINE=0 -- /w/hooked_ntdll.exe
```

For new comparisons, follow the [matched ARM64 protocol](MATCHED-BENCHMARKS.md). Pin the hardware, VM, Wine build, patches, DLL and guest hashes, effective options (including inherited [`FEX_*` settings](ENVIRONMENT.md)) and cache state. Verify the engine for each process. Interleave repeated trials and publish raw logs, spread, failures and skips. Exclude incomplete or incorrect runs from performance scores.

**macOS arm64 development runner, Apple M4.** [`checked_loop_bench`](../verify/armor-exec/tests/checked_loop.rs#L240-L273) compares ARMOR paths without Wine (best of five). Dispatcher → inline: 20.90 → 0.36 ns/pass for one region, 21.02 → 0.60 for two.

```sh
cargo test --release -p armor-exec --test checked_loop -- --ignored --nocapture
```

## Linux frontend (`armor-linux`)

Arm64 Linux container on Apple M4, 48-bit virtual addresses. ARMOR and QEMU used the same x86-64 binary; the native column is a separate arm64 build of [`t6_bench.c`](../crates/armor-linux/guest/t6_bench.c). No Linux FEX time was recorded.

| Sum of integer hash, float dot product and vector loop times | ARMOR | Native arm64 | qemu-x86_64 |
|---|---:|---:|---:|
| `t6_bench` | 0.143 s | **0.139 s** | 0.692 s |
| `ARMOR_TSO=strict` | 0.148 s | | |

The original report notes matching printed checksums. The float result prints only three decimal places. The [Docker smoke script](../crates/armor-linux/tools/docker-smoke.sh) runs ARMOR and QEMU. To include the native and strict controls, run from the repository root in the same arm64 Linux environment with `armor-linux` built and both compilers installed:

```sh
src=crates/armor-linux/guest/t6_bench.c
x86_64-linux-gnu-gcc -O2 -static -no-pie -o /tmp/t6-x64 "$src"
cc -O2 -o /tmp/t6-native "$src"
/tmp/armor-linux /tmp/t6-x64
ARMOR_TSO=strict /tmp/armor-linux /tmp/t6-x64
qemu-x86_64 /tmp/t6-x64
/tmp/t6-native
```

## `.armorcache` verified records

[`verified_record_cost_bench`](../verify/armor-exec/src/diskcache_tests.rs#L1454-L1496), macOS arm64, Apple M4, release: one call to each of 20,000 synthetic functions in a writable executable module. The benchmark asserts completion and reports compile time separately from run, load and save times.

| Launch | Compile ms | Translations | Hits | Misses | Load ms |
|---|---:|---:|---:|---:|---:|
| Cold | 339 | 20,000 | 0 | 0 | 0 |
| Warm | **29** | 0 | 20,000 | 0 | 7.1 |
| Every function changed | 372 | 20,000 | 0 | 20,000 | 5.4 |

The 11.7× ratio compares cold to warm **compile time** (339 / 29), not total startup time. Replacing every function increased compile time by about 10% over cold. File size was about 390 bytes per record.

```sh
cargo test --release -p armor-exec verified_record_cost_bench -- --ignored --nocapture
```

The separate [Wine cache fixture](../verify/wine/src/rwx_armorcache.c) uses 3,000 functions and four child processes sharing one cache directory. The report lists 3,103 cold translations versus zero translations and 3,000 hits warm, with child time falling from 35 to 17 ms (`./run-all.sh armor rwx_armorcache` in `verify/wine`).

## Compile throughput (`armor-compile-bench`)

Historical Apple M4 Pro release results, best thread CPU time per input. **Base** predates the compile-speed work; its revision and command were not recorded here. **Scratch** reuses per-thread buffers. The ratios describe that historical comparison, not a speedup reproducible by toggling buffer reuse today.

| Mix | Inputs | Base ns/input | `Scratch` ns/input | Speedup | Inputs/s | Allocations per compile (base → `Scratch`) |
|---|---:|---:|---:|---:|---:|---|
| `tiny_jit` (1–4 instructions) | 535 | 13,380 | 6,756 | 1.98× | 148k | 282 → 16 |
| `medium_branch` (10–40, branches, calls, memory) | 1,538 | 55,756 | 30,849 | 1.81× | 32k | 964 → 51 |
| `inner_loop` (self-loops) | 309 | 41,565 | 22,068 | 1.88× | 45k | 899 → 75 |
| `avx_fp` (SSE/AVX2/FMA/x87) | 1,088 | 33,630 | 18,117 | 1.86× | 55k | 640 → 53 |

The [current harness](../verify/compile-bench/src/main.rs#L158-L221) compares fresh and reused buffers **at one revision**. It divides time by all attempted inputs, counting emitted bytes only for successes. It reports best and median for fresh buffers, best only for reuse. The optional [WoW64 PE preset](../verify/compile-bench/src/lib.rs#L385-L400) relaxes vector but not stack accesses, the reverse of the [frontend defaults](../crates/armor-wow64/src/engine.rs#L372-L381). The [golden tests](../verify/compile-bench/tests/golden.rs) compare fingerprints of translation results, including errors.

```sh
cargo run --release -p armor-compile-bench -- --rounds 5
```

## Code density (`armor-codegen`)

[`budget.txt`](../verify/codegen/budget.txt) tracks the number of ARM64 instructions emitted for a fixed corpus including MSVC prologues, vtable calls, loops and SSE math. The gate rejects unrecorded changes. Growth requires review and a recorded reason.

```sh
cargo test -p armor-codegen
```

## Handheld hardware benchmarks (Retroid Pocket 6, 8 GB)

Measured on a physical 8 GB Retroid Pocket 6 (Snapdragon 8 Gen 2 / Adreno 740, 720p, Balanced 60 FPS cap, Smart fan, Wi-Fi off, battery-fed measurement mode, no mirror). Capped 60 FPS games holding 59–61 are reported as `60 FPS`.

### Same-OS matched ARMOR vs. FEX (TurnipOS on RP6)

| Game | Arch / API | Same-build FEX | Same-build ARMOR | Delta |
|---|---|---|---|---|
| **Black Ops II Zombies** (Town) | x86-32 · DX11 | 60 FPS · 40.2 1% low · 5.23 W · 70.5 °C | **60 FPS** · 40.4 1% low · **4.93 W** · 71.3 °C | **−5.7% power** |
| **Muck** (creative lake) | x64 · Unity DX11 | 36 FPS · 7.35 W | **36 FPS** · **6.81 W** | **−7.3% power** |
| **Fallout 3 GOTY** (birth scene) | x86-32 · DX9 | 60 FPS · 45.2 1% low · 52.3 °C | **60 FPS** · **53.3 1% low** · **48.7 °C** · 1.89 W | **+18% 1% low, −3.6 °C** |

### Wave 2 (`4737b95`) vs. prior ARMOR (`3152985`) on RP6

| Game | Arch / API | Prior ARMOR (`3152985`) | ARMOR Wave 2 (`4737b95`) | Delta |
|---|---|---|---|---|
| **Tails Noir** | x64 · UE4 DX11 | 60 FPS · 50.4 1% low · 6.15 W · 64 °C | **60 FPS** · 59.3 1% low · 5.42 W · 59 °C | **+8.9 1% low, −0.73 W, −4.8 °C** |
| **Aperture Desk Job** | x64 · Source 2 DX11 | 49 FPS · 7.50 W · 81 °C | **55 FPS** · 6.92 W · 73 °C | **+6 FPS, −0.58 W, −8.3 °C** |
| **Prey** | x64 · CryEngine DX11 | 60 FPS · 21.2 1% low · 2,973 MB RAM | **60 FPS** · 58.7 1% low · 2,160 MB RAM | **+37.5 1% low, −813 MB RAM** |
| **McOsu** | x64 · OpenGL 4.5 | 60 FPS · 1.99 W · 2,585 MB RAM | **60 FPS** · 1.76 W · 1,967 MB RAM | **−0.23 W, −618 MB RAM** |
| **20 Small Mazes** | x64 · Godot Vulkan | 60 FPS · 3.96 W · 59 °C · 17.6 s start | **60 FPS** · 3.64 W · 51 °C · 6.2 s start | **2.8× faster start, −0.32 W, −8.3 °C** |
| **Skyrim SE** | x64 · DX11 | — | **60 FPS** · 7.07 W · 73 °C · 9.2 s warm start | Locked 60 FPS on Wave 2 |

### `.armorcache` real-game completeness (DOGWALK, Godot 4.4.1 Vulkan)

| Build / Run | Blocks compiled | Cached on disk | Deferred checkpoints | Warm TTFF |
|---|---:|---:|---:|---:|
| Prior ARMOR (cold → warm) | 440,739 → 383,095 | 56,322 (12.8%) | 11 | 28.2 s |
| **ARMOR Wave 2** (cold → warm) | 444,729 → **429** | **438,956 (98.7%)** | **0** | **5.2 s (5.4× faster)** |
