# Architecture

Armor translates x86-64 and i386 user-mode code to AArch64 at run time. One OS-free core and one OS-free runtime serve three frontends: Wine's ARM64EC emulator interface (64-bit Windows code), Wine's WoW64 CPU interface (32-bit Windows code) and a Linux ELF loader.

Deeper references: [ir.md](ir.md) (IR, flags, registers, private ABI), [runtime.md](runtime.md) (code cache, SMC, faults, suspend), [linux-elf.md](linux-elf.md). Browse module documentation with `cargo doc --workspace --no-deps --open`.

## Crates

```text
 armor-arm64ec   armor-wow64   armor-linux        frontends: OS glue, one Host impl each
       │              │             │
       └──────┬───────┴─────────────┘
              ▼
        armor-runtime  ◄── armor-pdata            code cache, SMC, faults · .pdata proofs
              │              │
              └──────┬───────┘
                     ▼
                armor-core                         x86 → IR → passes → ARM64 bytes
```

| Crate | Owns | `no_std` | May depend on | Never |
|---|---|---|---|---|
| `armor-core` | x86 decode, SSA IR, memory-ordering policy, passes, ARM64 lowering and encoding | yes | `alloc`, `iced-x86` | OS calls, mapping memory, global state |
| `armor-pdata` | Whole-function PE `.pdata` stack-escape analysis | yes | `armor-core`, `iced-x86` | OS calls |
| `armor-runtime` | Code cache, dispatch, linking, flushes, SMC tracking, fault recovery, `.armorcache`, `Host` trait, switches | yes | `armor-core` | Wine/Windows/Linux types (only through `Host`) |
| `armor-arm64ec` | `libarm64ecarmor.dll`: Wine's ARM64EC `BTCpu64*` exports, `WineHost`, ntdll-only syscalls | yes (cdylib) | runtime, core, pdata | translation logic |
| `armor-wow64` | `libwow64armor.dll`: Wine's WoW64 `BTCpu*` exports, 32-bit context, `Wow64Host` | yes (cdylib) | runtime, core, pdata | translation logic |
| `armor-linux` | Static-PIE ELF loader, Linux syscall ABI (x86-64 and i386), signals, `ptrace`, seccomp, RootFS | no (`std`) | runtime, core, `libc` | translation logic |
| `verify/*` | Oracles, fuzzers, litmus tests, benchmarks, Wine/FEX corpora | no | anything | shipping code |

Rules: dependencies point one way (frontends → runtime → core). `unsafe` lives in small modules at the edges; every block carries a `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks = "deny"`, `unsafe_op_in_unsafe_fn = "deny"`). `tools/check-arm64ec-cfg.py` rejects host `cfg(...)` assumptions in `no_std` and ARM64EC code.

## Repository layout

```text
crates/armor-core/      x86 → IR → passes → ARM64 (no_std, OS-free)
crates/armor-pdata/     PE .pdata / PE32 stack-escape proofs (no_std)
crates/armor-runtime/   code cache, SMC, faults, .armorcache, Host trait (no_std)
crates/armor-arm64ec/   libarm64ecarmor.dll (own workspace; pure/ holds its host-independent, unit-tested logic)
crates/armor-wow64/     libwow64armor.dll
crates/armor-linux/     armor-linux static-PIE binary
verify/                 oracles, fuzzers, litmus tests, corpora, benchmarks (std, never shipped)
tools/                  gate scripts, DLL builders, PE and cfg checkers, reproducibility helpers
```

## Pipeline

```text
guest bytes ─► decode (iced-x86) ─► IR region (SSA, block params) ─► policy (TSO classes + provenance)
            ─► opt (DCE, folding, GVN/CSE, forwarding) ─► lower ─► regalloc ─► encode
            ─► Compiled { code (hot | cold), exits, IC sites, fault map, relaxed-access provenance }
```

| Stage | Module | Notes |
|---|---|---|
| Decode | `armor-core::frontend` | `iced-x86` in `no_std`; one translator per ISA group (integer, SSE…SSE4.2, AVX/AVX2/FMA, x87, MMX, strings, system) |
| IR | `armor-core::ir` | Typed SSA with block parameters, `u32` arena ids, verifier in debug and tests. Flags are lazy values: consumers ask only for the bits they need |
| Policy | `armor-core::policy` | The only place that changes an access's ordering class (next section) |
| Opt | `armor-core::opt` | "Tier 0.5": DCE, constant folding, algebraic identities, windowed GVN/CSE, store-to-load forwarding (TSO-safe), dead fault-snapshot pruning |
| Loops | `armor-core::backend::loops` | Multi-block regions with in-region back-edges, register-resident loop state, cold side exits |
| Lower, RA, encode | `armor-core::backend` | Rust `match` lowering, linear-scan temps over fixed guest homes (the ARM64EC register map), hand encoder checked against `llvm-mc` |

Regions are split into a **hot part** (straight-line code, packed densely) and a **cold part** (side exits, traps, fault-recovery stubs, inline-cache miss paths), placed at opposite ends of 1 MiB arena windows so every branch between them stays in `b.cond`/`cbz` range.

The Wine DLLs require [LSE, LSE2, LRCPC2, FlagM and FRINTTS](../crates/armor-runtime/src/host.rs#L23-L34). The core's `Features::BASELINE` is a lowering preset, not the runtime check. [Wine startup](runtime.md#62-features) also differs from [Linux ELF startup](linux-elf.md#2-address-space). AES, PMULL and SHA depend on host support. Without AFP, DAZ-only and FTZ-only modes have precision limits.

## Memory ordering (TSO provenance)

x86 is TSO; ARM64 is weakly ordered. The frontend marks every guest access `Tso`. Only `armor-core::policy` changes a class, and every access it relaxes carries a [provenance record](../crates/armor-core/src/policy/mod.rs#L130-L159) (guest PC and reason) in the compiled output, so a relaxation can be traced to its proof or configuration.

| Class | Lowers to (LRCPC2 host) |
|---|---|
| `Tso` | `ldapur` / `stlur` for scalars; 128-bit vector paths below |
| `TsoSplit` (may cross 16 bytes) | Plain accesses with ordering barriers |
| `Plain` | `ldr` / `str` |
| atomics (`lock`, `xchg`) | LSE `ld<op>al`, `swpal`, `casal` |

[128-bit lowering](../crates/armor-core/src/backend/lower.rs#L5439-L5583): plain accesses use `ldr q` or `str q`. An ordered load adds `dmb ishld`. An ordered store uses two 64-bit release stores when LRCPC2 is available, the address is 16-byte aligned and the access is not `TsoSplit`. Otherwise it uses `dmb ishst; str q`. The latter barrier orders stores; prior ordered loads supply load-to-store ordering. Alignment keeps the pair within a page, but does not make two stores indivisible. A message-passing test checks ordering, not tearing.

| Policy | Relaxes |
|---|---|
| `Strict` ([core default](../crates/armor-core/src/lib.rs#L290-L309)) | No relaxations |
| `Proven` (frontend default) | Uses proofs and configured exceptions: fresh stack below the region's entry RSP before any escape (`PROOF_LOCAL_STACK`); loads from read-only image sections (`PROOF_READONLY_PAGE`); accesses to a non-escaping slot of the function's own frame (`PROOF_FRAME_SLOT`) or through a frame-derived pointer in a function whose frame never escapes (`PROOF_FRAME_DERIVED`), both from `armor-pdata`; optionally PE `/volatileMetadata` ranges (unlisted accesses relax, listed ones get fences) |

The [frontend defaults](../crates/armor-runtime/src/knobs.rs#L163-L186) also relax eligible RSP/ESP accesses — and on 32-bit (`Mode::X86`), pure `[ebp±k]` accesses proven SP-derived in-region (`mov ebp, esp`, zero guard on both Windows and Linux) plus on Windows (`immutable_teb`) entry-`EBP` `[ebp±k]` accesses runtime-guarded inside `[ESP, TEB32.StackBase)` with `ESP >= TEB32.StackLimit` (FPO/non-stack/coroutine `EBP` traps once and recompiles TSO) — **without a private-frame proof** (`StackRelaxed`). This assumes stack locals are not used for unfenced inter-thread polling (same contract as FEX `IsNonTSOReg`, including in regions containing `lea`). `ARMOR_STACK_TSO=1` disables all `StackRelaxed` rules; `ARMOR_TSO=strict` disables all relaxations. Vector and `REP` relaxations default off. [Environment settings](ENVIRONMENT.md) can change the effective policy. The [litmus constructor](../verify/litmus/src/armor.rs#L319-L341) starts with stack relaxation off.

## `.pdata` stack escape

Windows x64 images list every non-leaf function in `.pdata` (`RUNTIME_FUNCTION [begin, end)`). `armor-pdata` runs a forward dataflow over one function's CFG, tracking RSP-relative values (entry RSP + offset), and proves which instructions only touch slots of the function's own activation that never escape: never stored to memory, never passed to a call, never returned. Such accesses cannot be observed by another thread, so they need no ordering.

| Property | How |
|---|---|
| Lazy | A function is analysed when its first region compiles (`.pdata` binary search); results are cached per module |
| Exact vs derived | Exact slot proofs depend on no input. Derived proofs (unknown index into a non-escaping frame) additionally rely on in-bounds indexing; `ARMOR_PDATA=whole` switches to a whole-frame model |
| Bail-outs | Unresolved register-indirect jumps, `alloca` or other untracked RSP writes, paths that meet with different RSP, unbalanced `ret`, missing or malformed unwind info (handlers can't be ruled out), far control flow or TSX: no frame proof is issued; other policy rules still apply |
| i386 | PE32 has no `.pdata`: `armor-pdata::i386` starts from verified anchors (exports, the entry point, `.reloc` code pointers, direct `call` targets), accepts a function only when its bytes are fully explained by decoded instructions, and tracks ESP across one `and esp, -N` |
| Validation | The [opt-in Unicorn checker](../verify/armor-exec/src/pdata_uc_tests.rs) checks reached accesses against the active frame. A historical run selected 259,106 function entries. The old checker capped the examples used for its verdict and did not measure site coverage. This is not a verified zero-miss result. |

## Self-modifying code

Every guest page with translations is in one of these states ([runtime.md §4](runtime.md#4--smc-and-invalidation)):

| State | Entered | Guest write |
|---|---|---|
| Untracked | no translations | free |
| Protected | first compile on the page: Armor write-protects it | faults; Armor invalidates the page's regions and gives the page back |
| Checked | ≥ 8 write faults per second, a non-image view, or pending async I/O into the page | free: each region verifies its own guest bytes before it runs |
| Patcher | Mono/CoreCLR call-site patching (`xchg`, `lock cmpxchg`) | the store becomes store + invalidate |

**Checked pages, inline and byte-verified.** A Checked region carries an inline check at the end of its cold part that compares the region's guest bytes 8 at a time (`ldr`/`eor`/`cbnz`, flag-free) and is entered by links, the L1 lookup, inline caches and in-region loop back-edges. A mismatch, or every 1024th entry per thread, falls back to the dispatcher, which retranslates or demotes the page. Eligible loops avoid a dispatcher trip on most iterations ([BENCHMARKS.md](BENCHMARKS.md)).

**Patch stores.** A single ≤ 8-byte store from translated code into a Protected page (JIT call-site patching) is finished inside the fault handler: only the regions overlapping the written bytes are unlinked, and the page stays protected. More than 64 such patches on one page in 250 ms is hot SMC and takes the Checked path.

Wine notifications cover some cross-process writes and file reads into code. Kernel copies and server writes still have [reported I/O failures](../verify/wine/README.md#known-failures).

## Code cache and dispatch

| Piece | What |
|---|---|
| Arenas | Bump-allocated, `madvise(MADV_HUGEPAGE)` on 2 MiB-aligned interiors: 2 × 512 MiB in the ARM64EC DLL, 2 × 128 MiB in the WoW64 DLL (reserved above 4 GiB), 4 × 32 MiB by default |
| Lookup | Per-thread L1 (direct-mapped), shared lock-free L2 hash index, then the dispatcher |
| Linking | Direct exits are patched into branches to the target region; indirect exits use inline caches, then an inline L1 probe |
| Calls | A per-thread return-address stack makes `RET` a predicted host return when the guest stack still matches |
| Flush | Epoch-based: threads ack at their next poll; retired arenas are reused only after every thread has acked |
| Faults | Every guest memory access is a fault point with a cold recovery stub that writes back the exact x86 state before that instruction; SEH, VEH, `GetThreadContext` and suspend see precise registers and flags |
| Unaligned | LSE2 makes most misaligned ordered accesses legal; those that cross 16 bytes fault once, are emulated between barriers, and the site recompiles with split accesses (remembered in `.armorcache`) |

## `.armorcache` (disk cache)

Compiled regions are position-independent until linked, so they persist per PE module. Each module gets one file per configuration, keyed by build tag, host features, translation options and the PE identity (timestamp, size, checksum, header hash, load base); any change misses cleanly, and a corrupt or truncated file falls back to translation.

| Feature | What |
|---|---|
| Segments | A file is one or more checksummed (CRC-32C) segments. Mid-run checkpoints (a quiet module, at most every 5 s) only append; the full rewrite happens at process exit |
| Tombstones | SMC, protection changes and unaligned marks write tombstones that drop overlapping records of earlier segments |
| Verified records | Code in writable executable sections (packed or DRM-wrapped images) is stored with the exact guest bytes and a fingerprint of the policy hints it was compiled from. A record is used only when the live bytes and hints match, so a different unpack never runs stale code |
| Staging | A region is staged for disk only if no invalidation touched its pages between fetching its bytes and publishing it |

A verified hit skips translation. The [20,000-function benchmark](BENCHMARKS.md) compares compile times, not total launch times.

## Frontends

| Frontend | Integration | Notes |
|---|---|---|
| ARM64EC (`libarm64ecarmor.dll`) | Wine loads it from `HKLM\Software\Microsoft\Wow64\amd64` and calls its `BTCpu64*` exports and four code labels (`BeginSimulation`, `ExitToX64`, `DispatchJump`, `RetToEntryThunk`) | `no_std`, no CRT, standalone imports only `ntdll.dll` (raw-dylib, checked), 0 `__chkstk`. x64 code calls ARM64EC DLLs (DXVK, kernel32, ucrt) directly through Wine's ARM64EC thunks |
| WoW64 (`libwow64armor.dll`) | Wine loads it from `HKLM\Software\Microsoft\Wow64\x86` | `Mode::X86` translation; `int 0x2e`/`int 0x2f` bridge traps for syscalls and unix calls; a reserved guard at 4 GiB lets most `[x + d]` addressing skip the 32-bit wrap |
| Linux (`armor-linux`) | `armor-linux [--rootfs DIR] <elf>` | x86-64 and i386 Linux ABIs, RootFS overlay, guest signals, seccomp, `ptrace`, vDSO, ELF disk cache ([linux-elf.md](linux-elf.md)) |

All three implement `armor_runtime::Host` (code memory, W^X, icache flush, page queries, cache I/O, time, logging); `verify/armor-exec` implements it on macOS (`MAP_JIT`) so translated code runs natively in tests against Rosetta 2.

## Reproducible builds

The DLLs are built with `/Brepro`, no CRT and remapped paths (`tools/repro-rustc.sh`); `armor-linux` is a stripped static-PIE (`ET_DYN`) built with physical paths. The [CI build check](../.github/workflows/ci.yml) compares the three binaries built in two directories on one macOS runner with the same toolchain.

## Glossary

| Term | Meaning |
|---|---|
| ARM64EC | Windows ABI where ARM64 code shares an address space and calling convention with x64 code; Wine runs x64 programs as ARM64EC processes with an emulator DLL |
| WoW64 | Windows-on-Windows 64: 32-bit x86 processes on a 64-bit OS; Wine calls a CPU DLL to run their code |
| CHPE | Compiled Hybrid PE metadata that marks ARM64EC code ranges and thunks in a PE |
| `BTCpu64*` / `BTCpu*` | Wine's binary-translator interface exports (ARM64EC / WoW64) |
| Region | One translation unit: a block, trace or multi-block loop, from one guest entry PC |
| Hot / cold part | A region's main-path code and its out-of-line stubs, placed apart in the arena |
| TSO | Total store order, x86's memory model |
| Provenance | The guest PC and reason for each relaxation: proof, range or configured exception |
| Proven | The frontend policy with proof-based and configurable relaxations |
| `.pdata` | The x64 PE exception directory: one `RUNTIME_FUNCTION` per non-leaf function |
| SMC | Self-modifying (or cross-modified) code |
| Protected / Checked page | SMC tracking states: write-protected, or byte-verified on entry |
| Patch store | A small store into protected code finished inside the fault handler |
| L1 / L2 | Per-thread direct-mapped lookup / shared hash table, guest PC → host code |
| IC | Inline cache for indirect branches |
| RAS | Return-address stack for predicted guest returns |
| `.armorcache` | Per-module on-disk cache of compiled regions |
| Verified record | A cached region stored with the guest bytes it came from, used only when they still match |
| AFP | ARMv8.7 Alternate Floating-Point behaviour (`FPCR.AH/FIZ/NEP`), which matches x86 SSE NaN and denormal rules |
| LSE / LSE2 / LRCPC / LRCPC2 / FlagM | ARMv8.1–8.4 atomics, unaligned single-copy atomicity, RCpc loads and offset forms, flag-manipulation instructions |
