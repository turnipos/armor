# Environment variables

Every frontend (`libarm64ecarmor.dll`, `libwow64armor.dll`, `armor-linux`) resolves its translation switches with one function, `armor_runtime::knobs::Knobs::from_env` ([`knobs.rs`](../crates/armor-runtime/src/knobs.rs), unit-tested). An explicit `ARMOR_*` value wins. Without one, some switches inherit the `FEX_*` values below. This configuration mapping also applies to standalone builds and does not select a different engine. Unrecognised values fall through to the next rule.

The Wine DLLs read variables at `ProcessInit` through `RtlQueryEnvironmentVariable_U`; `armor-linux` reads them at start.

## Translation

| Switch | `ARMOR_*` | FEX fallback (first match) | Default |
|---|---|---|---|
| TSO policy / preset | `ARMOR_TSO=strict` → `Strict` (turns off every relaxation below and volatile metadata); `ARMOR_TSO=game` (or `ARMOR_PROFILE=game`) → `Proven` with vector + memcpy (`MOVS`/`STOS`) TSO relaxed (FEX game parity); `ARMOR_TSO=proven` → `Proven` with strict vector/memcpy defaults | none | `Proven` |
| Vector TSO relaxation | `ARMOR_VECTOR_TSO=0` relaxes, `=1` keeps TSO; `ARMOR_TSO=game` / `ARMOR_PROFILE=game` relaxes by default | `FEX_VECTORTSOENABLED=0/1`; `FEX_TSOENABLED=0` relaxes | off (`on` in `game` preset) |
| `MOVS`/`STOS` (`REP` and non-`REP`) relaxation (keeps `CMPS`/`SCAS`/`LODS`, `Strict`, and volatile-metadata listed accesses TSO) | `ARMOR_MEMCPY_TSO=0` relaxes, `=1` keeps TSO; `ARMOR_TSO=game` / `ARMOR_PROFILE=game` relaxes by default | `FEX_MEMCPYSETTSOENABLED=0/1`; `FEX_TSOENABLED=0` relaxes | off (`on` in `game` preset) |
| Stack relaxation: accesses whose base or index is RSP/ESP, `push`/`pop`/`call`/`ret`/`enter`/`leave`/`pushad`/`popad`/`pushf`/`popf`, and 32-bit `[ebp±k]` accesses when `EBP` is proven SP-derived in-region (`mov ebp, esp`, all OSes) or runtime-guarded inside `[ESP, TEB32.StackBase)` with `ESP >= TEB32.StackLimit` (Windows), as plain `ldr`/`str`. Assumes stack locals are not used for unfenced inter-thread polling (same contract as FEX `IsNonTSOReg`, including in regions containing `lea`). Heap accesses, `lea`-derived non-`EBP` pointers, FPO `EBP` (traps once and recompiles TSO), and `bt*` memory forms keep TSO; `lock`/`xchg` stay atomic | `ARMOR_STACK_TSO=1` keeps TSO, `=0` relaxes | none | on |
| Load reuse: a later `Tso` load takes the value an earlier `Tso` load or store of the same address holds when no ordered load, fence, atomic or possibly aliasing access runs between (litmus: [TESTING.md](TESTING.md#litmus-on-armor-litmus-n-armor-native-arm64-weakly-ordered)) | `ARMOR_TSO_FORWARD=0` off | none | on (`Proven` only) |
| PE `/volatileMetadata`: unlisted accesses in its ranges relax, listed ones keep TSO with fences | `ARMOR_VMETA=1` on, `=0` off (alias `FLINT_VMETA=1/0`) | `FEX_VOLATILEMETADATA=0` / `FEX_VOLATILEMETADATAFULL=0` off | on (`Proven` only) |
| Dynamic single-thread TSO bypass (`ST-TSO`): skip TSO barriers while OS thread count == 1, flush synchronously before a 2nd thread enters translated code (never persisted to `.armorcache`; restricted to `armor-linux`, always off on Wine DLLs) | `ARMOR_ST_TSO=0` off, `=1` on | none | on in `armor-linux` (`Proven` only), off on Wine DLLs |
| Host hardware TSO (`PR_SET_MEM_MODEL_TSO` / Apple Silicon TSO when kernel exposes it) | `ARMOR_HW_TSO=0` off, `=1` on | none | on when supported (`Proven` only) |
| `.pdata` frame proofs ([ARCHITECTURE.md](ARCHITECTURE.md#pdata-stack-escape)) | `ARMOR_PDATA=0` off; `=whole` uses the whole-frame escape model instead of per-slot escape | none | on (`Proven` only) |
| Full x87 precision (logged only; see below) | `ARMOR_X87=full`, `=reduced` | `FEX_X87REDUCEDPRECISION=0` | reduced |
| AVX, AVX2, FMA3, F16C, BMI1/2 | `ARMOR_AVX=0` off, `=1` on; `ARMOR_WOW64_AVX=1` opts in on WoW64 | `FEX_HOSTFEATURES` token `disableavx` | on in ARM64EC and Linux; off by default on WoW64 ([`engine.rs`](../crates/armor-wow64/src/engine.rs#L35-L70)) |
| Mask host AFP (exercise the non-AFP lowering) | `ARMOR_NO_AFP=1` | `FEX_HOSTFEATURES` token `disableafp` | off |
| Mask host crypto (AES, PMULL, SHA) | `ARMOR_NO_CRYPTO=1` | none | off |
| In-region loops | `ARMOR_LOOPS=0` off, `=1` on | `FEX_MULTIBLOCK=0` | on |
| Indirect-branch inline caches / inline L1 probes | `ARMOR_IC=0`, `ARMOR_L1_INDIRECT=0` | none | on |
| Inline return-address stack at direct `CALL`/`RET` | `ARMOR_INLINE_RAS=1` on, `=0` off; `ARMOR_WOW64_RAS=1/0` for 32-bit | none | 64-bit on, 32-bit off |
| Small stores into protected code finished in the fault handler (the page stays protected) | `ARMOR_PATCH_SMC=0` off | none | on |
| Checked pages verify their bytes in an inline check that links, L1, inline caches and in-region loops enter | `ARMOR_CHECKED_INLINE=0` off | none | on |
| i386 `[x + d]` without the 32-bit wrap, behind reserved 64 KiB guards at `4 GiB − 64 KiB` and `4 GiB` (or two-sided `wrap_guard_ends` when `4 GiB` is occupied; WoW64 only; init logs `wrap_guard=1/0 wrap_guard_ends=1/0`) | `ARMOR_WRAP_GUARD=0` off | none | on when guard(s) are reserved |
| x87 stack slots pinned in `d8`–`d15`; regions compiled for their entry `TOP` (`Mode::X86`) | `ARMOR_X87_PIN=0` off | none | on |

## Runtime

| Variable | Frontend | Effect | Default |
|---|---|---|---|
| `ARMOR_CACHE=0` | Wine DLLs | No `.armorcache` read or write | cache on |
| `ARMOR_CACHE_DIR=DIR` | Wine DLLs | Cache directory (a Windows path). Otherwise `%LOCALAPPDATA%\ArmorCache`, `$XDG_CACHE_HOME/armor`, then `%TEMP%\ArmorCache` | — |
| `ARMOR_LINUX_CACHE=DIR` | `armor-linux` | Persist translations of ELF code to `DIR` | off |
| `ARMOR_THP=0` | Wine DLLs, `armor-linux` | Skip `madvise(MADV_HUGEPAGE)` on the 2 MiB-aligned interior of each code arena | on |
| `ARMOR_BARRIER=fence` | `libarm64ecarmor.dll` | Cache-flush rendezvous with fences instead of `membarrier` | auto |
| `ARMOR_VDSO=0` | `armor-linux` | No guest vDSO (`AT_SYSINFO_EHDR` left out) | vDSO on |
| `ARMOR_WOW64_FAST_UNIXCALL=0` | `libwow64armor.dll` | Disable the in-assembly WoW64 unixcall and syscall fast trampolines and route bridge calls through the Rust dispatcher | fast trampolines on |
| `ARMOR_WOW64_FAST_SYSCALL=0` | `libwow64armor.dll` | Disable only the in-assembly WoW64 `Wow64SystemServiceEx` (`bridge+0`) fast trampoline while keeping the unixcall fast trampoline active | fast trampoline on |
| `ARMOR_LINUX_FAST_SYSCALL=0` | `armor-linux` | Disable the in-assembly `PASS_LUT` fast syscall trampoline and route every syscall through Rust `dispatch()` | fast trampoline on |
| `ARMOR_LINUX_PASSTHROUGH=/a:/b` | `armor-linux` | More host-live trees next to the built-in list (`/proc /sys /dev /tmp /run /home /data /media`), never redirected into the RootFS | — |

## Frontend selection (Wine)

[ARM64EC](../tools/build-armor-dll.sh) defaults to standalone; `--proxy` builds a proxy-capable DLL with ARMOR selected first. [WoW64](../crates/armor-wow64/build.sh) defaults to proxy; `--default-armor` changes the initial choice but keeps the proxy. Use `--standalone` for **both** to exclude FEX fallback. See [startup behavior](runtime.md#62-features).

| Variable | Values |
|---|---|
| `ARMOR_SHIM` | `libarm64ecarmor.dll`: `armor` runs Armor (the default of the drop-in build); `probe` loads, logs and fails `ThreadInit`. Proxy builds only (`tools/build-armor-dll.sh --proxy`): `proxy` forwards every export to `libarm64ecfex.dll`, `fast` also points ntdll's CHPE dispatch slots at FEX |
| `ARMOR_SHIM_QUIET=1` | Only failures and the exit table on stderr |
| `ARMOR_SHIM_TARGET=NAME.dll` | Proxy builds: the DLL to forward to |
| `ARMOR_WOW64` | `libwow64armor.dll`: `armor` runs Armor's `Mode::X86` core (default of `--standalone`); `proxy` forwards to `libwow64fex.dll` (proxy-capable builds only) |
| `ARMOR_WOW64_QUIET=1/0` | Force quiet or chatty stderr |
| `ARMOR_WOW64_TARGET=NAME.dll` | Proxy builds: the DLL to forward to |

## Diagnostics

| Variable | Frontend | Output |
|---|---|---|
| `ARMOR_STATS=1` | all | One `armor: stats proc=… pid=…` line every 5 s while compiling and at exit: compiles and compile time, cache load and checkpoint times, misses, flushes, SMC counters, `.armorcache` hits/verified misses, `dispatches`, `fp_arm_slow`, `superblocks`, `single_marks`, and `compactions`. Wine DLLs write through Wine's Unix stderr, so GUI games' lines reach the log |
| `ARMOR_SAMPLE_RIP=1` | Wine DLLs | Guest-RIP sampler: about every 1 ms every thread running guest code records its RIP's 4 KiB page at its next poll. Every 10 s and at exit (in both ARM64EC and WoW64) one `armor: rip_samples=N dropped=D … top_modules: game.exe=41.0% d3d9.dll=34.2% … other=…` line plus `rip_top` hot addresses. Off adds no instruction to translated code ([`sampler.rs`](../crates/armor-runtime/src/sampler.rs)) |
| `ARMOR_SAMPLE=SECS` | `armor-linux` | Every `SECS` seconds each guest thread logs its RIP and each host thread its PC/LR (finds threads stuck in translated code or in Armor) |
| `ARMOR_TRACE=N` | `libarm64ecarmor.dll` | Log the first `N` dispatcher entries and EC exits |
| `ARMOR_TRACE=1` | `armor-linux` | Syscall trace |
| `ARMOR_FAULT_DUMP=1` | `libarm64ecarmor.dll` | The first guest access violations of a process with the surrounding guest code |
| `ARMOR_WOW64_DUMP=1` | `libwow64armor.dll` | Runtime counters at exit (including `disp` total dispatches and `fps` slow FP-arm bounces) |
| `ARMOR_SHIM_DUMP=SECS` | proxy builds | Export-call counter table every `SECS` seconds |
| `ARMOR_MAPS_CHECK=1` | `armor-linux` | Re-read `/proc/self/maps` after every mapping change and check Armor's guest map against it |

## Build and test

| Variable | Where | Effect |
|---|---|---|
| `ARMOR_BUILD_TAG` | build time (`option_env!`) | Mixed into `.armorcache` keys; `tools/build-tag.sh` derives it from the tree |
| `FEX_UNITTESTS_DIR` | `verify/fex-asm`, `tools/gate.sh` | FEX-Emu's `unittests` directory (`ASM/`, `32Bit_ASM/`) |
| `ARMOR_TB_DIR` | `verify/armor-exec` `tb_bench` | Directory with the `transbench` `tb.exe` builds |
| `ARMOR_X86=HEX`, `ARMOR_I386=1`, `ARMOR_LOOP=1`, `ARMOR_NO_FUEL=1` | `armor-core` listing test | Print the ARM64 code for a hex x86 byte string |

## FEX settings with nothing to map

| FEX setting | Why |
|---|---|
| `FEX_TSOENABLED=1` | Armor's default (`Proven`) |
| `FEX_TSOENABLED=0` | Relaxes vector and `REP` accesses unless overridden. Independent stack relaxation remains on by default |
| `FEX_HALFBARRIERTSOENABLED` | Armor always fences accesses that cross 16 bytes (`TsoSplit`, the half-barrier form) |
| `FEX_SMCCHECKS` | Armor always tracks self-modifying code (page protection + Checked pages); there is no `none` or `full` mode |

## Full x87 precision

`x87_full` is only reported (one `armor: full x87 precision requested …` log line). Armor keeps x87 values as `f64`. What it does exactly is `fild m64` → `fistp m64` pairs inside one translated region, including `fxch`, `fld st(i)` copies and pushes or pops between them. The [expected-failure list](../verify/fex-asm/xfail.txt) records x87 precision differences; see [the historical corpus run](TESTING.md#fex-corpus-result).
