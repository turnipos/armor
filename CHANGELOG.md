# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/).

## [0.3.4] - 2026-12-28

### Performance & Codegen (`armor-core`, `armor-runtime`, `armor-wow64`)

- Skipped `wrap_guard` revocation on non-guard `PAGE_NOACCESS` protects and pure `MEM_RESERVE` allocations (keeping accessible/`PAGE_GUARD` pre-syscall revocation unconditional to avoid TOCTOU).
- Folded `VToInt(VFromInt(x)) => x` (with width-preserving casts) in `armor-core::opt` and deferred cold-snapshot-only `VFromInt` out of the hot path in `lower.rs`.
- Tracked short cold-exit CFG arms (`MAX_COLD_EXIT_ARMS = 4`) separately from hot CFG blocks and enabled `[anon]` committed RX/RWX superblock chaining in `Cache`.
- Bounded post-warmup dead-code arena compaction to 2 cooled-down stages (`MAX_COMPACTIONS = 2`, Stage 2 gated on `>= 48 MiB`, `>= 30 s` cooldown, and `>= 3 s` quiet since last unlink).
- Cancelled commuted `c + (w - c)` and `trunc(w ± c) ∓ c` constant pairs in `armor-core::opt` and sunk dead i386 epilogue `AddImm(ESP, k)` fault-snapshot additions out of the hot path under `wrap_guard_ends`.

### Correctness & Soundness (`armor-core`, `armor-runtime`, `armor-wow64`)

- Mapped out-of-line `TsoChecked` slow-path faults and grouped `v128` store fast-path (`stlur`) faults to exact guest PCs while keeping `RegionInfo::inst_count()` exact via an O(1) `RI2_SINGLE_INST` fast path (preserving 64-byte `RegionInfo` and `.armorcache` `FORMAT_VERSION`).
- Fixed `held_since_fetch_spans` per-span SMC verification across multi-span superblocks so Fetch #2 is skipped only when every Span 0 page and every extra span matches its exact capture and generation without capture overflow.

### Verified Hardware Benchmarks (Snapdragon 8 Gen 2, 8 GB)

Verified on an 8 GB Retroid Pocket 6 (Snapdragon 8 Gen 2, 6 archetypes, zero crashes):

- **Black Ops II Zombies** (`720p`, Perf uncapped, 32-bit WoW64): **`119.95 comp FPS`** (`119.0 SF`) · **`65.7` 1% low** (`+10.8`) · **`9 ms` p99** (halved from `17 ms`).
- **Skyrim Special Edition** (`720p`, Balanced 60, 64-bit ARM64EC): **`60.0 FPS`** · **`39.0` 1% low** (`+5.5`) · **`6.32 W`** (`−0.69 W` / `−9.8%`).
- **Left 4 Dead 2** (`720p`, Perf uncapped, 32-bit WoW64): **`106.51 comp FPS`** (`+1.5`) · **`50.0` 1% low** (`+3.3`) · **`8.94 W`** (`−0.24 W`) · **`90.3 °C`** (`−4.0 °C`).
- **Stardew Valley** (`1080p`, Balanced 60, 64-bit .NET 6): **`59.9 FPS`** · **`2.15 W`** (`−0.15 W` / `−6.5%`) · **`0` stalls**.
- **LEGO Star Wars III** (`720p`, Perf uncapped, 32-bit WoW64): **`57.1` 1% low** (`+1.2`) · **`8.27 W`** (`−0.27 W`) · **`0` stalls**.
- **Terraria** (`1080p`, Balanced 60, 32-bit Mono/XNA): **`57.2 FPS`** · **`4.70 W`** (`−0.13 W`) · stalls **`5–7 → 3`** · `checked_dispatches` **`−51%`**.

## [0.3.3] - 2026-12-27

### Performance & Codegen (`armor-core`, `armor-wow64`)

- Added an in-assembly WoW64 `Wow64SystemServiceEx` (`bridge+0`) syscall fast trampoline with synthetic 272-byte `.seh_proc` unwind frames for `RtlUnwind` safety, in-register x87 FP disarm (`FP_ARMED_X87 → OFF`), and the `ARMOR_WOW64_FAST_SYSCALL=0` opt-out (`docs/ENVIRONMENT.md`).
- Gated and shrunk the 32-bit `ebp_stack_guard` sequence in `armor-core` policy/lowering and deduplicated large static jump-table exit blocks.
- Coalesced adjacent x86 `push`/`pop` `ESP` adjustments, elided redundant x87 `movaps` stack-alignment sequences, and lowered power-of-two arithmetic to shifts.
- Sunk cold x87 compare joins out-of-line, split mixed-FP regions, added `cmpord` CSE, stopped region expansion at inner loops, and reused `AnalyseBufs` across trap scans.

### Correctness & Testing (`armor-core`, `armor-runtime`, `verify/armor-exec`)

- Preserved unshadowed `Op::X87Cmp` `FSW.IE` sticky-flag side effects across DCE, `lower.rs` `analyse()`, and `LoopX87` hot-liveness tracking (respecting `GetX87Ioc` ordering and matching signaling semantics).
- Added timed cross-process work-list (`XPWL`) drain tests covering pure-spin, two-region `A→B→A`, and polymorphic indirect loops, and clarified `Host::has_xpwl` documentation.

### Verified Hardware Benchmarks (Snapdragon 8 Gen 2, 8 GB)

Verified on an 8 GB Retroid Pocket 6 (Snapdragon 8 Gen 2, zero crashes):

- **Black Ops II Zombies** (`720p`, Perf uncapped, 32-bit WoW64): **`119.93 comp FPS`** (`118.5 SF`) · **`54.9` 1% low** · `8.88 W` · `90.0 °C` · **`381K dispatches/s`** (**4.5× reduction** vs. `v0.3.2` `1.7M/s`, **`+4.93 comp FPS`** vs. `v0.3.2` `115.0`, prime core `p7` load `99% → 15%`, matching/beating same-build FEX `119.89 comp FPS` / `8.95 W` at `294%` vs. `348%` CPU).
- **LEGO Star Wars III** (`720p`, Perf uncapped, 32-bit WoW64): **`100.2 comp FPS`** (`100.8 SF`) · **`51.3` 1% low** · `8.50 W` · **`89.6 °C`** (**`+3.8%` comp FPS**, `+1.7` 1% low, **`−3.9 °C`** vs. `v0.3.2` `96.5 comp` / `49.6` 1% / `93.5 °C` at matched clocks).
- **Terraria** (`1080p`, Balanced 60, 32-bit Mono/XNA): **`55.7 FPS`** · **`24.0` 1% low** (`+2–4 FPS`, **`+9–14` 1% low** vs. `v0.3.2` `51.5–53.7` / `9.7–14.9`).
- **Skyrim Special Edition** (`720p`, Balanced 60, 64-bit ARM64EC): **`60.0 FPS`** · **`47.8` 1% low** · `17 ms` p99 · **`0` stalls** (no regression vs. `v0.3.2`).
- **Stardew Valley** (`1080p`, Balanced 60, 64-bit .NET 6): **`57.2 FPS`** · `7` stalls · `2.30 W` (parity vs. `v0.3.2` and FEX).

## [0.3.2] - 2026-12-26

### Performance & Codegen (`armor-core`, `armor-runtime`)

- Added two-sided 32-bit `wrap_guard_ends` folding and SSA address anchoring for `Mode::X86` memory operands.
- Extended 32-bit `StackRelaxed` (`relax_stack_tso`) to cover `[ebp±k]` frame accesses via both zero-guard `sp_track` prologue proofs (`mov ebp, esp`) and a 64-bit unsigned TEB32 stack-bounds guard (`[ESP, TEB32.StackBase)` with `ESP >= TEB32.StackLimit`, off on non-TEB targets, with one-shot cold `Reason::EbpNotStack` fallback and `ebp_guarded`/`ebp_sp_relaxed`/`ebp_not_stack` stats counters).
- Added asymmetric `inline_ras_push` and skipped `poll_entry` on acyclic leaf backward calls.
- Added L2-aware deduplication of overlapping non-loop CFG tails against already-compiled L2 entries.
- Honored `relax_memcpy_tso` on non-`REP` `movs`/`stos` instructions.
- Sunk short cold `CallDirect` and `Trap` branch exit arms out-of-line in `lower_dag`.

### Correctness & Soundness (`armor-core`, `armor-pdata`)

- Hardened PE32 `EBP`-frame exemption in `armor-pdata::i386` against callees that may read `EBP` (including self-recursive local callees and deferred `[ebp-k]` spills).
- Preserved upper lanes of `SavedLoopXmm` values on `GetXmm` bases inside non-AFP (`!afp`) `in_region_loops`.
- Preserved lane-1 demand on `Op::VInsLow` from deferred scalar-single ops on non-AFP hosts.
- Replaced single `trap_from`/`cold_from` offsets in `armor-core`'s register allocator with a strict LIFO stub stack so nested `TrapBegin`/`FaultBegin` regions from `TsoChecked` loads/stores inside sunk cold arms compile and recover exact faults cleanly.

### Verified Hardware Benchmarks (Snapdragon 8 Gen 2, 8 GB)

Verified on an 8 GB Snapdragon 8 Gen 2 handheld (Balanced 60 FPS cap, zero crashes, zero stalls):

- **Terraria** (`1080p`, 32-bit Mono/XNA, *The Haven of the Picksaw*):
  - Stock `v0.3.1`: `32.9 FPS` · `11.4` 1% low · `82 ms` p99 · `3.95 W`
  - `v0.3.2` cold: **`53.7 FPS` (`+63.2%`)** · **`14.9` 1% low** · **`34 ms` p99 (`−58.5%`)** · `4.39 W` (`ebp_guarded=69,303`, `ebp_sp_relaxed=21,761`, `ebp_not_stack=717` [`1.0%`])
  - `v0.3.2` warm: **`51.5 FPS` (`+56.5%`)** · `9.7` 1% low · **`34 ms` p99 (`−58.5%`)** · `4.46 W` · TTFF **`27.8 s`** (down from `43.6 s` cold)
- **Skyrim Special Edition** (`720p`, 64-bit ARM64EC, Helgen courtyard): **`59.9 FPS`** · `42.6` 1% low · **`17 ms` p99** · **`0` stalls** · **`6.65 W`** · **`67.7 °C`** (down from `70.1 °C` in `v0.3.1`) · **`2,463 MB`** (down from `2,533 MB`).
- **Black Ops II Zombies** (`720p`, 32-bit WoW64): **`55.8 FPS`** · `29.8` 1% low · `26 ms` p99 · **`0` stalls** · **`2.97 W`** · **`53.5 °C`** · `2,002 MB` (`flushes=0`, `hot_kb=11.3 MB`, `ebp_guarded=668`, `ebp_sp_relaxed=207`, `ebp_not_stack=152`).

## [0.3.1] - 2026-12-25

### Performance & Runtime (`armor-core`, `armor-runtime`)

- Added inline-checked `CALL` (`no_ras_push`) and `cold_arm_fp_stub` support on Checked pages plus an O(`active_checked`) quiet-page demotion sweep (2 s idle window with CRC-32C co-located data guard and bounded sweep cap). On `.NET`/Mono workloads with hundreds of JIT-populated RWX pages, steady-state `checked_dispatches` dropped from **12,230/s → 0.25/s** (**48,920×** reduction) with 100% of quiet Checked pages cleanly demoted back to Protected.
- Handled bidirectional `SSE ↔ x87` FP arming (`FP_ARMED_LIVE ↔ FP_ARMED_X87` and `FP_ARMED_OFF → LIVE/X87`) in-register inside `glue::arm_fp` and `glue::arm_x87` when `live_fpsr` is active, preserving exact IEEE-754 sticky flags (`MXCSR[5:0]`, `x87_fsw.IE`, `IDC`), `FPCR` rounding/FTZ/DAZ, and `NZCV` without bouncing through Rust `Cache::dispatch()`. On Apple M4 Pro (`live_fpsr_x87` ping-pong microbenchmark), per-transition latency improved **2.79×** with `FEAT_AFP` (`104.0 → 37.3 ns/iter`) and **7.12×** without `FEAT_AFP` (`104.0 → 14.6 ns/iter`, matching Snapdragon 8 Gen 2 / Cortex-X3), reducing Rust dispatches from `200,000 → 1` and `fp_arm_slow` from `199,999 → 0`.
- Enabled cross-region dead-flag elision on `Protected` non-Checked pages (with full SMC safety across both compiled targets and 48-byte same-page cold lookaheads: `code_lines` marking, `on_patch_fault` lookup, post-`track_spans` re-verification, and non-immutable `.armorcache` staging skip).
- Fixed `fetch_span_cb` to accept warm `known_rx` PE `.text` pages (matching `prescan`), restoring multi-block superblocks on warm PE code, and replaced the process-wide sticky `has_single` superblock kill-switch with a per-span `cold.single` range check so one inline-SMC PC no longer disables superblocks on unrelated pages.
- Added one-shot post-warmup dead-code arena compaction (`hot_bytes >= 24 MiB`, `>= 50%` dead regions, `active_checked == 0` for a 2 s quiet window) reusing the existing epoch-bumped quiesce flush path.

### ISA, Compatibility & SMC Safety (`armor-runtime`, `armor-arm64ec`, `armor-wow64`)

- Fixed `armor_ec_call` on misaligned x64 `CALL` entries (`sp % 16 == 0`, e.g. Denuvo inline calls) so `x4` advances past the 8-byte return address before entering the ARM64EC entry thunk, and shared the preparation sequence via `ec_call_prepare_asm!`.
- Evicted `PAGE_GUARD` protection transitions (`prot & 0x100 != 0`) out of Checked in both `armor-wow64` and `armor-arm64ec` so the quiet-page sweep never touches a one-shot guard page under `PageLock`.
- Included `checked_set` in `ForkGuard` (preserving strict lock order after `pages`) and discarded stale `pre_checked` compiles that raced with page demotion.

### Observability (`armor-runtime`, `armor-wow64`)

- Added `dispatches`, `fp_arm_slow`, `superblocks`, `single_marks`, and `compactions` counters to `armor: stats`, plus `disp` and `fps` to `ARMOR_WOW64_DUMP=1`.
- Wired periodic 10 s `rip_top` reporting into `armor-wow64` under `ARMOR_SAMPLE_RIP=1` (using non-blocking `try_lock` on `BTCpuProcessTerm`) and logged `wrap_guard=1/0` at WoW64 init.

### Verified Hardware Benchmarks (Snapdragon 8 Gen 2, 8 GB)

Paired 4-game A/B (`v0.3.1` vs. `v0.3.0`, Balanced 60 FPS cap, warm `.armorcache`, zero regressions across all 4 titles):

- **Terraria** (`1080p`, 32-bit Mono/XNA): **`40.2 FPS`** vs. `35.7 FPS` (**`+4.5 FPS` / `+12.6%`**), **`3.97 W`** vs. `4.14 W` (`−0.17 W`), **`58.6 °C`** vs. `65.0 °C` (**`−6.4 °C`**), **`1,581 MB`** vs. `1,816 MB` (**`−235 MB`**), `20,636` superblocks, `1` compaction, `0` steady-state `fp_arm_slow`.
- **Stardew Valley** (`1080p`, 64-bit .NET 6): `56.5` vs. `57.1 FPS`, **`8` vs. `11` stalls (`−3`)**, **`2.16 W`** vs. `2.28 W` (`−0.12 W`), **`2,535 MB`** vs. `2,602 MB` (`−67 MB`).
- **Skyrim Special Edition** (`720p`, 64-bit ARM64EC): **`59.7 FPS` (`100% @ 60`)** vs. `60.0 FPS`, **`p99 17 ms`** vs. `26 ms` (**`−9 ms`**), **`70.1 °C`** vs. `75.3 °C` (**`−5.2 °C`**), **`2,533 MB`** vs. `2,881 MB` (**`−348 MB`**).
- **Black Ops II Zombies** (`720p`, 32-bit WoW64): **`60.0 FPS`**, **`52.9`** vs. `52.1` 1% low (`+0.8`), `0` stalls, **`4.14 W`** vs. `4.45 W` (**`−0.31 W`**), **`58.2 °C`** vs. `64.2 °C` (**`−6.0 °C`**).

## [0.3.0] - 2026-12-24

### Performance & Codegen (`armor-core`, `armor-pdata`)

- Reduced realistic-block code-size budget (`verify/codegen/budget.txt`) from **262 → 249 (−5.0%)** and shrank 12-workload `tb_bench` hot-stream bytes by **−10.4% (i386)** and **−9.2% (x86-64)** (`virt` hot stream −15.0% i386 / −16.2% x86-64).
- Added compiler scratch buffer pooling, flattened `MInst::Edge`, lazy RA use scanning, and single-block dominator skip: `armor-compile-bench` scratch time improved **−4.9% to −11.1%** (`tiny_jit` 8,202 → 7,698 ns, `inner_loop` 23,215 → 21,071 ns, `avx_fp` 21,431 → 19,045 ns) with **−32% to −74%** fewer allocations per compile.
- Pooled `LoopInfo`, `fold_trivial_brif`, and `build_dag` scratch buffers in `armor-core` (cutting `armor-compile-bench` scratch allocations by an additional **−19.5% to −46.3%** and `Loops` allocations **−87%**) and extended `Mode::X86` `below_4g_values` (`Lshr(_, Const(>= 32))`, `Or`/`Xor`/`Udiv`/`Urem`) and `guarded32` (eliminating a redundant W-register zero-extend `mov` before post-`cmpxchg8b` `[edx + disp]` loads, exercised by `fuzz:cx16:68`).
- Shrunk `armor-pdata::i386` parsed index vectors to fit after construction and added a 16 MiB byte-budget LRU eviction policy (`PDATA_INDEX_BUDGET_BYTES`) with preserved `roots` while `Cold` in `armor-wow64`.
- Added ISel & flag optimizations: constant-AF identities, half-nibble AF, direct-rotated `RMIF`, `!flagm2` `ccmp`/`rmif` `AXFLAG` (Cortex-X3), `FMulElem` / broadcast `VFmlaElem`, `rshrn` `pmulhrsw`, 1-hop `pmovmskb`, zero-mask shuffles, `csinc`/`csinv`/`csneg`, `cmn`, `sbfx`/`ubfiz`, `adc`/`sbb` `pre_store`, empty same-target direct side-exit forwarding, generalized `sp_rn` + `SyncSp` coalescing, and `SCRATCH0`/`SCRATCH1` exit-target coalescing.
- Added IR/loop/address optimizations: diamond GVN, `narrow32`-safe loop address & frame+`shufb` LICM, SSA address anchoring, split `hi12+lo` addressing, `FCmp` join-flag deferral fix, loop RA hint prioritization, broadened `CountedChunk` (including countdown `dec`/`sub`/`add -k; jnz` loops with live exit flags via exact zero-result `NZCV`/`PF`/`AF` and `Const(0)` exit tightening, shrinking two-block split loops from 6 insns / `140 B` to 4 insns / `132 B` under `fuel_poll = false`, tying at `0.34–0.35 ns/iter` on Apple M4 Pro), `LoopX87`, `ymm_zero_mask`, and inverted latches.
- Added static RO jump-table direct lowering (`B1a`) with per-page `ro_deps_by_page` invalidation, adaptive self-bypassing monomorphic inline caches (`A1`) with delay-load recovery and CMODX safety, compact i386 `patch_direct_ras` (`C1`), and `ret_empty_stub` (`C2`).
- Extended TSO & `.pdata` provenance proofs: LSE2 mod-16 splitting, cross-width `tso_forward`, diamond stack/TEB/RO proofs, exact `REP`/mask barriers, and extended x64/i386 `.pdata` alignment and spill survival.
- Took the FPSR save and restore off the hot path of `RCPSS`/`RCPPS`/`RSQRTSS`/`RSQRTPS` on hosts without `FEAT_RPRES` (Snapdragon 8 Gen 2). Results and status flags stay exact. A vec3 normalise kernel (M4 Pro, `ARMOR_NO_AFP=1`) runs **7.5×** faster with `rsqrtss`, **8.3×** with `rcpss`, and **3.9×** (four live lanes) to **13.9×** (zero lanes) with `rsqrtps`. Not yet measured on Snapdragon hardware.
- Translated x87 `FPREM` inline (39 integer instructions, exact, no FP flags) instead of leaving translated code for the runtime assist; operands whose exponents differ by 12 or more, NaN, infinity, and tiny or huge divisors still take the assist from a cold side exit. C libraries write `fmod` as a loop around it: Lua 5.4 with static glibc runs **1.20×** faster (429 → 356 ms, M4 Pro, `bench.lua 3`).

### ISA, Compatibility & Reliability (`armor-core`, `armor-runtime`, `armor-arm64ec`, `armor-wow64`)

- Implemented user-mode `CLZERO` (64/32/16-bit address-size forms), `SERIALIZE`, `RDPID`, and 64-bit `FSGSBASE` (`RDFSBASE`/`RDGSBASE`/`WRFSBASE`/`WRGSBASE` with canonical-address `#GP(0)` checks; first translated `WRGSBASE` permanently disables `immutable_teb` and flushes prior `PROOF_IMMUTABLE_TEB` and cached disk regions), enabling 17 additional FEX assembly corpus tests (`2,387 → 2,404` pass, `99 → 82` skip, 63 exact-signature xfail, 0 failures).
- Routed `STATUS_STACK_OVERFLOW` (`0xC00000FD`) through exact translated-code fault stubs in both `armor-arm64ec` (including `persistent_ec_stub` recovery) and `armor-wow64` (forwarding `[kind, addr]` when Wine's `NumberParameters == 2` and 0 parameters otherwise), and guarded `nt_raise_guest` so one-shot exceptions (`PAGE_GUARD`, `STATUS_STACK_OVERFLOW`, `#DB`, second-chance/`__fastfail`) are never diverted to `NtContinue` by a concurrent suspend doorbell.
- Released `PageLock` before every `Host::protect()` call across all SMC and memory-notification paths (`on_patch_fault`, `patch_bytes`, `release_pages`, `begin_protect`, `begin_commit`), waited on in-flight `busy` pages via `lock_pages_quiet` in `quiesce_for_fork`, `on_patch_fault`, `patch_bytes`, and `all_held_smc`, cleared inherited `protect_pending` in `after_fork_child`, and enforced zero host syscalls under `PageLock`.
- Fixed pre-existing flush step-1/step-5 L2 UAFs by snapshotting `limbo_l2` before signaling `FLUSH` and bumping the cache epoch only after swapping `shared.l2`.

### Runtime, `.armorcache` & Frontends (`armor-runtime`, `armor-arm64ec`, `armor-wow64`, `armor-linux`)

- Added demand-paged `LazyExec` for large immutable `.armorcache` modules (> 8,192 regions) with lock-free 32-neighbor cluster decoding outside `CodeLock`, cross-cluster pre-linking, and zero-header hot-stream layout: 20k-function warm compile dropped **20 → 16 ms** (**16.9×** cold-to-warm ratio, **1.6 ms** load), and `LAZY_FAIL_FAST_STREAK` cut all-changed verify misses from 20,000 → 64.
- Replaced global `by_guest` scans with page-bucketed pooling, added two-entry GPR/NEON `checked_stub`, LRCPC2/RCsc `l2_probe`, and monotonic granule bloom guards.
- Added in-assembly WoW64 unixcall (`ARMOR_WOW64_FAST_UNIXCALL=0` opt-out) and Linux `PASS_LUT` syscall (`ARMOR_LINUX_FAST_SYSCALL=0` opt-out) fast trampolines, single-probe ARM64EC RAS, direct doorbell check, and shared `VmCache`/`ThreadVmCache`.
- Scoped `.armorcache` `ro_tainted`, `ro_blocks_by_mod`, and `exec_flushed` per module and decoupled `LazyExec` from bounded process-wide `inval_log` overflow so unrelated DLL unloads and `.data`/`.bss`/IAT `VirtualProtect` calls never invalidate warm caches.
- Replaced `armor-wow64`'s 256 MiB `RtlCreateHeap` subheap and `armor-arm64ec`'s bounded-cold-cap allocator with a shared `no_std` chunk-reclaiming slab allocator (`armor_runtime::slab`) that unmaps empty 64 KiB chunks (retaining ≤ 640 KiB warm), prefers hot slots (including warm empty chunks) before cold slots, discards free page-class slots beyond the hot cap outside the lock via `MADV_DONTNEED`, and opts in to `MADV_NOHUGEPAGE` on metadata slabs (`slab_spike_reclamation_bench` mapped chunks + large bytes: **−94.3%** contiguous / **−50.4%** scattered survivors, plus 4,072 / 4,483 discarded partial page slots; 0 `Rtl*Heap` imports).
- Reduced steady-state `.armorcache` and runtime memory: replaced per-region `BTreeMap<DiskRegion>` staging with packed `PendingStore` (**−25.0%** staging RAM, **−37.8%** checkpoint encode time), added `Host::advise_cold_cache` (`MADV_PAGEOUT` only on Linux, triggered after 15 s idle across shared `Lazy`/`LazyExec` backings plus before dropping finished eager non-verified/snapshot views), capped `LazyExec` initial L2 pre-sizing at 32,768 slots, added non-flushing `L2_QUIESCE` limbo L2 reclamation with per-thread `Thread::maint_ticks` warm `serve_poll` ticks and `after_fork_child` owner reset, trimmed scratch/decode pools, and switched code-arena `MADV_HUGEPAGE` to one-band-ahead 2 MiB lookahead.

### Verified Hardware Benchmarks (Snapdragon 8 Gen 2, 8 GB)

Paired A/B (`7494403` vs. `5bb8473`, 1280×720, 60 FPS cap, warm cache, matched cool start temperatures, 2-minute steady-state windows; 0 crashes, 0 GPU hangs, 0 stalls):

- **Skyrim Special Edition** (ARM64EC 64-bit, matched 538 MHz GPU clocks): `60.0 FPS` / `37.8` 1% low (`96%` on 16.7 ms grid vs. `93%` baseline, 0 stalls), power **`5.79 W` vs. `6.01 W` (`−0.22 W` / `−3.7%`)**, game cgroup memory **`2,378 MB` vs. `2,604 MB` (`−226 MB` / `−8.7%`)**, session peak memory **`2,628 MB` vs. `3,615 MB` (`−987 MB` / `−27.3%`)**.
- **Black Ops II Zombies** (WoW64 32-bit, two independent passes): `60.0 FPS` / `44.9` 1% low (`99%` on-time, 0 stalls), process/JIT anonymous RSS (`memory.stat anon`) **`1,051–1,054 MiB` vs. `1,136 MiB` (`−81` to `−85 MiB` / `−7.2%` to `−7.5%`)**, session peak memory **`2,305–2,601 MB` vs. `2,818 MB` (`−217` to `−513 MB`, mean `−365 MB`)**, minimum `MemAvailable` **`+68` to `+92 MB`**.

## [0.2.0] - 2026-12-23

### Licensing

- Relicensed ARMOR from the Personal-Use License to **GNU General Public License v3.0 (`GPL-3.0-only`)** (commercial / non-GPL licensing available via `ignacio@post.com`).

### Performance & Codegen (`armor-core`, `armor-runtime`)

- Enabled PE `/volatileMetadata` (`ARMOR_VMETA=1`) by default under `Proven` policy, added `ARMOR_TSO=game` preset, and added sound `MOVNT*`, bounded `.rdata` LUT, and immutable TEB header provenance proofs.
- Added dynamic single-thread TSO bypass (`ARMOR_ST_TSO`, `armor-linux` only) and host hardware TSO support (`ARMOR_HW_TSO`).
- Improved inner-loop optimization and non-AFP (`!afp`) ARM64 lowering; reduced 32-bit WoW64 compile spikes (`compile_max_ms` down 4.3× in LEGO SW III; BO2 Zombies +23.4 1% low, −7.5 °C).
- Fixed `.armorcache` checkpoint draining (`ckpt_deferred=0`): DOGWALK cache completeness rose from 12.8% to 98.7%, cutting warm compiles by 99.9% and warm launch time 5.4× (28.2 s → 5.2 s).

### Compatibility & Bug Fixes (`armor-arm64ec`, `armor-wow64`, `armor-linux`)

- Replaced floored power-of-two `EcCodeBitMap` shift with exact `EC_BITMAP_VA_LIMIT` bounds checking so native ARM64EC DLLs at high 48-bit VAs are never misdecoded as x86-64.
- Fixed AArch64 SP-alignment fault on `ExitToX64` return-address-stack push (`SP = 8 mod 16`).
- Fixed Denuvo/protected-binary execution issues (`0xC000001D` in Jurassic World Evolution 2) and overlay hook glue stability (Far Cry 4).
- Added `mmap::PROT_NONE` ABI support in `armor-linux`.

## [0.1.0] - 2026-12-15

First public release.

### Translator (`armor-core`)

- x86-64 and i386 user-mode translation to AArch64: integer, SSE through SSE4.2, AVX, AVX2, FMA3, F16C, BMI1/2, AES-NI, PCLMULQDQ, SHA-NI (when the host has the ARMv8 crypto extensions), MMX, x87 (64-bit `f64` model), string instructions, `lock`ed atomics including `cmpxchg16b`.
- Typed SSA IR with lazy flags, Tier 0.5 optimisation (DCE, folding, GVN/CSE, TSO-safe store-to-load forwarding), multi-block regions with in-region loops, hot/cold code split.
- Memory-ordering policy with per-access provenance: `Strict`, or `Proven` (relax only with a proof: fresh stack, read-only image data, `.pdata` frame proofs, PE `/volatileMetadata`).
- Hardware floor ARMv8.4 (LSE, LSE2, LRCPC, LRCPC2, FlagM); uses FlagM2, AFP and crypto when present.

### Runtime (`armor-runtime`, `armor-pdata`)

- `no_std` code cache with lock-free lookup, linking, inline caches, return-address stack, epoch-based flushes.
- Self-modifying code: write-protected pages, byte-verified Checked pages with inline checks, patch stores finished in the fault handler, cross-process and I/O notifications.
- Exact guest state at every faulting memory access (per-access recovery stubs) for SEH, VEH, `GetThreadContext` and suspend.
- `.armorcache` persistent per-module disk cache with append-only checkpoints, tombstones and byte-verified records for writable code.
- Whole-function `.pdata` stack-escape analysis (x64) and anchor-verified function discovery for PE32.

### Frontends

- `libarm64ecarmor.dll`: Wine ARM64EC emulator, `ntdll.dll`-only, no CRT, reproducible.
- `libwow64armor.dll`: Wine WoW64 CPU for 32-bit x86 programs, reproducible, FEX-free standalone build.
- `armor-linux`: static-PIE x86-64/i386 Linux user-mode runner with RootFS overlay, signals, seccomp, `ptrace`, vDSO and an ELF disk cache.

### Verification

- Differential fuzzer against Rosetta 2 and QEMU 10 with automatic reduction and an errata adjudicator; TSO litmus suite with negative controls; FEX-Emu `.asm` corpus runner; 30 Wine test programs; `armor-linux` Docker smoke suite; code-size and compile-output golden gates; GitHub Actions CI.
