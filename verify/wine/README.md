# Wine tests

Small x64 (and one i686) Windows programs that exercise what a binary translator must get right under Wine: SEH/VEH, single-step, unwinding, suspend, self-modifying and cross-modified code, I/O into code pages, `.armorcache`, WoW64. Each prints `PASS`/`FAIL`/`INFO`/`SKIP` lines, a `RESULT <test> PASS|FAIL pass=N fail=M sum=<checksum>` line, and has a watchdog (`HANG <test> phase=… step=…`, exit 3; `TEST_TIMEOUT_MS` overrides). Cases that can kill or hang a process run in child processes, so one failure can't hide the rest. The "Spec" column points into [docs/runtime.md](../../docs/runtime.md).

## Known failures

The standalone ARMOR run reported **five failing I/O subcases**: `ioctl_into_code` (3), `readfile_code` (1) and `recv_into_code` (1). The [historical FEX control](baseline/fex-2026-12-10.md) reported the same failures. These involve writes to protected pages. Neither run isolates the cause to one component. See [the cases below](#kernel-and-server-writes-into-protected-code).

## Setup

The harness runs Wine in an arm64 Linux container (`--memory 4g`, no network, software TSO via [`tools/no-hwtso.json`](../../tools/no-hwtso.json)). It needs:

| Input | Default name | Contents |
|---|---|---|
| Image (`ARMOR_WINE_IMAGE`) | `armor-wine-rootfs` | An arm64 Linux userland with Wine's runtime libraries (X11, FreeType, GnuTLS, …) |
| Volume (`ARMOR_PROTON_VOLUME`) | `armor-proton` | An ARM64EC Wine or Proton tree at its root: `files/bin/wine`, `files/lib/wine/aarch64-windows/`. The documented test setup used wine-staging 11.0 with the non-image-view, unix write-unprotect, and dirty-page-queue patches |
| `LLVM_MINGW_DIR` | — | An [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) release (UCRT, aarch64 Linux host) to build the tests |

## Run

```sh
./run.sh up && ./run.sh init        # container armor-wt-run, prefix volume armor-wt-pfx (wineboot once)
./build.sh [NAME…]                  # src/*.c → bins/*.exe (x86_64, or i686 for wow64_*.c)
./run-all.sh ["fex armor"] [NAME…]  # every src/*.c under each selection; table: test | FEX | armor | notes; logs in logs/<sel>/
./run.sh wine -- /w/dep.exe         # one test; `child <case>` runs one case of the multi-process tests
./run.sh down                       # remove the container (purge: also the prefix volume)
```

`sel armor` installs `libarm64ecarmor.dll` (`crates/armor-arm64ec/out`) for `Wow64\amd64` and `libwow64armor.dll` (`crates/armor-wow64/out/standalone` or `out`) for `Wow64\x86`; `sel fex` selects `libarm64ecfex.dll` and `libwow64fex.dll` from the Wine tree.

## Tests

| Test | Spec | What |
|---|---|---|
| `ntcontinue_cache` | §3.1 | SMC rewrite + inline SMC, RAS depth 50 000 / mismatched returns / longjmp, misaligned atomics, 20 000 VEH resumes, suspends against x64↔EC traffic |
| `vehresume` | §5.3 | Exact GPR/XMM/EFLAGS at 6 fault kinds and VEH edits honoured on resume; divide errors; base register written just before the fault |
| `kiued_hook` | §5.6 | Detours-style hook on the x64 `KiUserExceptionDispatcher` thunk: observe, handle with `NtContinue`, unhook |
| `fiber_smc` | I2 | SMC write faults with 256 B–16 KiB of stack left on a fiber |
| `suspendctx` | §5.5 | Suspend/Get/SetThreadContext vs. hot loop, fault loop, protect storm, EC calls; VEH blocked on a lock; SMC thread; MXCSR |
| `susp_syscall` | §5.5 | A sampling profiler's Suspend/GetThreadContext/Resume (Chromium's `--start-stack-profiler`) vs. a thread in syscalls (callee-saved GPRs, XMM6-15, return values), overlapped pipe reads through an IOCP, and DF inside `STD`…`CLD` |
| `splitlock` | §5.4 | 4 threads × lock xadd/inc/cmpxchg/xchg-spinlock at aligned, in-16 B, 16 B-crossing, 64 B-crossing; cmpxchg16b |
| `luajit_pattern` | §4.3 | RW→RX cycles, free + realloc same address, decommit, size-0 release, trace relinking, partial W^X |
| `commit_wx` | §4.3 | W^X flips with `VirtualAlloc(MEM_COMMIT)` over committed pages (V8's `OS::SetPermissions`), RWX re-commit then rewrite |
| `ret_after_smc` | §3.4 | Callee rewrites the caller's code after the call site (imm, jmp, 8-deep, other thread) |
| `vprotect_race` | §3.6 | Protect + rewrite racing an executing thread for 3 s; no stale or torn code |
| `vprotect_restore` | §4.3 | `VirtualProtect` old values on emulator-protected pages; Harmony pattern; image `.text`; guard |
| `guard_code` | §5.8 | `PAGE_GUARD` on code: no read-ahead, fall-through, added later, straddling instruction; guarded data via load, fxrstor, rep movsb |
| `dep` | §5.8 | Execute RW / RO / NOACCESS / unmapped / NULL / after RX→RW / run off an RX page |
| `readfile_code` | §4.3 NotifyReadFile | ReadFile (file, overlapped, pipe, pending pipe, pending + re-protect) into a code page |
| `recv_into_code` | §4.4 | recv / WSARecv into a code page, incl. pending + re-protect |
| `ioctl_into_code` | §4.4 | FSCTL_PIPE_PEEK, registry (Win32 + direct NT), ReadProcessMemory into a code page |
| `xproc_wpm` | §4.4 | Another process's WriteProcessMemory into translated code: plain, +flush, RX page, VirtualProtectEx, 3 000-write flood, live spin |
| `mxcsr` | §5b | MXCSR through VEH contexts and SetThreadContext; DAZ/FTZ/RC semantics |
| `cpuid` | §5.8 | CPUID vs IsProcessorFeaturePresent vs XGETBV vs XState; AVX executes iff advertised; RDTSC rate |
| `native_misaligned` | §5.4 | Wine's native SRW lock, `InitOnceExecuteOnce` and critical section on guest objects that cross 16 bytes (`casal`/`ldaddal` in ntdll); a VEH fails any misalignment exception |
| `rtl_unwind` | §5.2 | Direct `RtlUnwind`/`RtlUnwindEx` from x64 (no exception first, as `_local_unwind` and packed games do) back to an outer frame: exact rbx, rbp, rsi, rdi, r12-r15, rsp, xmm6-15 and rax there; a language handler mid-unwind; 2000 repeats |
| `tf_single_step` | §5.3 | `TF` (`0x100`) via `POPFQ`, VEH re-arming multi-step chain, `INT1` (`0xF1`), nested exception inside `#DB` VEH + AV VEH arming `TF`, fault priority over `#DB` while `TF=1`, and 500-round stress |
| `unwindless_below_rsp` | §5.4 | In-image unwindless (`.text` with no `.pdata`) and nameless `VirtualAlloc` RWX code keeping live scratch data below `RSP` (`RSP - 0x600`, `RSP - 0x200`) across misaligned scalar R/W, misaligned atomics, byte-wise SMC, and AV + VEH resume |
| `wow64_smoke` | WoW64 | 32-bit i686 PE exercising `libwow64armor.dll` / `libwow64fex.dll`: WoW64 env/I/O, RWX & inline SMC, `MEM_COMMIT` W^X, 32-bit VEH (AV/int3/ud2/div0), 32-bit `TF`/`INT1`, cross-16 B `lock xadd`, and `SuspendThread` + `DF` |
| `packed_torture` | — | Combined hostile-packed-exe stress: nameless RWX (no `.pdata`) with below-`RSP` scratch, multi-threaded byte-wise SMC + polymorphic indirect jump dispatch, `RtlUnwindEx` through dynamic RWX frames, concurrent `SuspendThread` checking `DF`/`PF`/`AF`/nonvolatiles, and `.armorcache` save + reload round-trip |
| `hooked_ntdll` | §6.3 | [Stress test](src/hooked_ntdll.c#L89-L140) with sampling. Tries 19 exports and requires at least 10 by default. The main and worker spins have separate counters and run for 6.5 s and 2.5 s respectively |
| `seh_depth` | §5.2 | Guest stack per nested exception (VEH raising from inside itself, 300 deep): `RaiseException`, hardware AV, `int3` (INFO lines; Monster Hunter Rise's 8 MB overflow) |
| `rwx_armorcache` | `.armorcache` | A writable executable section (`0xE0000020`, as Monster Hunter Rise's packed sections) with 3000 functions over 4 child processes sharing one cache dir: cold writes a byte-verified record per function; warm reuses them (file unchanged); every 3rd function patched before its call runs the new code and its record is replaced; a fresh process runs the original bytes again. FEX: result checks only |
| `checked_loop` | §4.1 | One-region and split loops check exact sums and report ns/pass. Two further cases check visibility across threads. See [timings and missed rewrites](../../docs/BENCHMARKS.md#self-modifying-code-checked-pages) |

## Differences observed with the 10 December 2026 Proton ARM64 build

The [baseline table](baseline/fex-2026-12-10.md) compares `libarm64ecfex.dll` directly and through `armorshim.dll` forwarding to **that same DLL**. The shim is a forwarding control, not standalone ARMOR. The table reports matching verdicts, with different `splitlock` checksums. The three I/O programs were reported to give the same results on three runs per selection.

The run notes below give the observed values. The exact Proton revision, patch set, DLL hash and other trial counts were not recorded with the table. The tests below define the expectations; the observations apply only to that setup. Current upstream status and root cause are unverified.

| Fixture | Expected by the test | Reported observation |
|---|---|---|
| [`suspendctx`](src/suspendctx.c#L1-L13) | Suspend a busy worker and read or change its context | `susp_hot` and `setctx` hung on the first suspend |
| [`dep`](src/dep.c#L1-L12) | Fault at the guest target | Seven cases failed; the trace showed a read fault in the DLL |
| [`vehresume`](src/vehresume.c#L131-L148) | The fault context includes the preceding register update | `fault_after_mov.load` saw `0x1` instead of `0x1000`; `fault_after_add.load` saw `0x1000` instead of `0x1040` |
| [`vehresume`](src/vehresume.c#L1-L9) | Preserve the handler's flags on resume | AF was lost in rounds where it should have been set |
| [`vehresume`](src/vehresume.c#L108-L127) | Raise a divide exception | Divide-by-zero and signed-overflow cases returned instead |
| [`splitlock`](src/splitlock.c#L73-L97) | Exact four-thread count | `xadd.cross16` returned 399,869 instead of 400,000 |
| [`mxcsr`](src/mxcsr.c#L34-L75) | Preserve control bits and apply context edits | DAZ differed; `veh_set` saw `0x1f80` instead of `0x9fc0` |
| [`guard_code`](src/guard_code.c#L4-L14) | One guard exception | `fallthrough` and `added_after` recorded none |
| [`xproc_wpm`](src/xproc_wpm.c#L101-L114) | Child observes the latest value | `wpm_flush` returned 2 instead of 3 |
| [`vprotect_restore`](src/vprotect_restore.c#L18-L41) | Return the guest's prior protection | `old_rwx` saw `0x20` instead of read/write/execute |
| [`cpuid`](src/cpuid.c#L17-L45) | Windows processor features agree with CPUID | FSGSBASE was advertised in CPUID only |

Later notes for `commit_wx`, `native_misaligned` and `rtl_unwind` recorded a pass under the FEX selection without a corresponding shim run. They are not part of the linked control table.

## Kernel and server writes into protected code

Reported results for the historical control. The Wine paths and proposed changes are hypotheses from [the runtime notes](../../docs/runtime.md), not verified upstream diagnoses.

| Case | Wine path | Reported result | Proposed handling |
|---|---|---|---|
| `ioctl_into_code` pipe_peek | `virtual_locked_server_call` → `check_write_access` refuses | FAIL `ERROR_INVALID_USER_BUFFER` | Wine `check_write_access` fix |
| `readfile_code` pipe_pending_reprotect | pending read completes via `virtual_locked_read`: `read()` EFAULT → `check_write_access` | FAIL `ERROR_INVALID_USER_BUFFER` | Wine `check_write_access` fix |
| `recv_into_code` wsarecv_reprotect | pending recv completes via `virtual_locked_recvmsg`: EFAULT → `check_write_access` | FAIL `WSAEFAULT` | Wine `check_write_access` fix |
| `ioctl_into_code` nt_query_value, nt_enum_value | plain `wine_server_call`: reply `read()` straight into the buffer; EFAULT → `server_protocol_perror` → `abort_thread` ("wine client error: read: Bad address") | thread killed | Same unprotect + queue on EFAULT in `read_reply_data` (or switching those calls to `virtual_locked_server_call`) |
| `recv_into_code` recv_*, wsarecv_async | `sock_recv` pre-touches the buffer (`virtual_check_buffer_for_write`, `unix/socket.c:931`): user-space write → unix write-unprotect + dirty queue | PASS | Unix write-unprotect + dirty queue (spec R2·H overstates recv: only the re-protect-while-pending case fails) |
| `ioctl_into_code` rpm_cross, rpm_self | cross-process: `virtual_check_buffer_for_write` pre-touch then server read; self: unix `memmove` | PASS | Unix write-unprotect |
| `readfile_code` file_*, pipe_ready, pipe_pending | `BTCpu64NotifyReadFile` unprotects first | PASS | NotifyReadFile hook |
| `ioctl_into_code` reg_query, reg_enum | kernelbase bounce buffer + memcpy (ordinary SMC fault) | PASS | nothing |

ARMOR's Checked fallback was expected to avoid `pipe_pending_reprotect` by leaving pages with pending I/O writable. That case still failed in the reported standalone run. Recheck all five failures on pinned Wine builds with and without the patches before assigning a cause.

## Notes

- The prefix volume `armor-wt-pfx` survives `./run.sh down`; `./run.sh purge` drops it. `logs/` holds the last run
  per selection.

- Checksums mix every checked value; they match between FEX and the shim where noted. They are not meant to match
  across engines for `cpuid` (CPU model) or the timing-dependent tests.
- Wine paths are cited from upstream Wine; Proton's build differs in places.
