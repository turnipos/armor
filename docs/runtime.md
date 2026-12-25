# Runtime design (ARM64EC)

What `armor-runtime` and `armor-arm64ec` do to run x64 code as Wine's ARM64EC emulator (the role `libarm64ecfex.dll` has in FEX-Emu builds of Wine). The WoW64 and Linux frontends reuse the same runtime ([ARCHITECTURE.md](ARCHITECTURE.md)).

Cite keys:

| Key | Source |
|---|---|
| `FX/` | FEX `4f9c1f1e` `Source/Windows/` |
| `FXC/` | FEX `FEXCore/` |
| `W/` | Wine `f62d10f7` `dlls/ntdll/` |
| `WU/` | `W/unix/` |
| `KB` | Wine `dlls/kernelbase/memory.c` |
| `UW` | `W/unwind.h` |
| Wine patches | Optional Wine-side patches used in the Wine test suite (not yet upstream): non-image executable view notifications (`BTCpu64NotifyNonImageViews`), unix-side syscall write-unprotect on SEGV, cross-process dirty-page queuing, and the proposed kernel-I/O write-access retry in `check_write_access` (§4.4) |
| `SHIM` | `crates/armor-arm64ec/README.md` |

❓ marks a claim not yet verified.

## 0 · Targets

| Host | SoC | LSE/LSE2/LRCPC2/FlagM | AFP | LRCPC3 | VA | Page |
|---|---|---|---|---|---|---|
| Snapdragon 8 Gen 2 handhelds (e.g. Retroid Pocket 6) | Snapdragon 8 Gen 2 (QCS8550, Adreno 740) | ✓ | ✗ | ✗ | 39-bit | 4 KiB |
| Snapdragon 8 Elite | SM8750 (Oryon) | ✓ (+FlagM2) | ✓ | ❓ | ❓ | 4 KiB |
| Apple M4 (`MacHost` dev runner only) | Apple | ✓ (+FlagM2) | ✓ | ❓ | 47-bit | 16 KiB |
| Android emulator / Linux VM on Apple silicon | Host features under HVF ❓ (check `/proc/cpuinfo`) | | | | | 4 KiB |

- The [ARM64EC](../crates/armor-arm64ec/src/armor.rs#L311-L313) and [WoW64](../crates/armor-wow64/src/dll/host.rs#L555-L557) hosts assume 4 KiB pages. The table describes targets, not a list of validated devices.
- Snapdragon 8 Gen 2 has no AFP, so §5b's lazy path applies to Snapdragon 8 Elite and M4 only.

## 1 · Invariants

| # | Rule | Why / evidence |
|---|---|---|
| I1 | No Armor-private value in guest memory, and no cache address on any native stack. Only ABI pushes are allowed, such as `ExitToX64`'s EC return address | GC/SEH read the guest stack (`FX/ARM64EC/Module.S:32`). This also makes §3.6 reclamation sound |
| I2 | **Host SP ≤ guest RSP at every instruction that can fault.** Decrements reach SP first. Increments may lag ≤ 4 KiB, then SP resyncs | Wine writes the frame at `SP & ~15` (`WU/signal_arm64.c:870`) |
| I3 | Within a guest instruction, every faulting access comes before any register-home or flags write | A fault leaves no register effects |
| I4 | Only guest state is live across `call_guest`, `exit_*`, `syscall`, `unix_call`, `exit_native` or a `reenters` helper (allocator + verifier) | One spill array per thread is then enough (`armor-core` `state.rs`, `backend/ra.rs`) |
| I5 | **Suspend only at guest boundaries with no lock held:** region polls, entry glue, dispatcher top. Lock spins, flush waits, `Notify*` and the work-list drain only *ack flushes* (§5.5). A lock holder only does memory work and direct syscalls | Wine defers suspends while `InSimulation \|\| InSyscallCallback` (`WU/signal_arm64.c:1572-1580`). A suspend inside a drain would lose popped entries (`W/signal_arm64ec.c:1002`) |
| I6 | Armor's memory syscalls bypass Wine's wrapped set (`NtAllocate*`, `NtFree*`, `NtProtect*`, `NtMap*`/`NtUnmap*`, `NtFlushInstructionCache`, `NtReadFile`) | Wrappers call `Notify*` unless `InSyscallCallback` is set (`W:88-106, 629-652`) |
| I7 | Runtime code touches guest memory **only through `guarded` primitives** | A fault in a helper must be recoverable (I8) |
| I8 | A fault anywhere else in Armor's Rust code is fatal (log, `NtTerminateProcess`) | Wine would resume a helper natively with x23/x24/x28 zeroed (`Module.S:140`) |
| I9 | Nested guest code resumes the outer region only through `BeginSimulation` | Spills and private registers don't survive |
| I10 | Every `NtContinue`/`NtRaiseException` with a native context is the **direct syscall** | The exports convert x64 contexts (`W:679-684`); FEX's `NtContinueNative` (`Module.S:142-143`) |
| I11 | While holding an Armor lock, call **no Wine PE-side function that takes a lock** (loader, heap, PEB). Only direct syscalls are allowed: their unix side takes leaf locks (`virtual_mutex`) and never calls back into Armor. Armor's heap is a private allocator on direct `NtAllocateVirtualMemory`. Lock order everywhere: `ThreadLock → CodeLock → PageLock` | Wine calls `Notify*` with its own locks held (`NotifyMapViewOfSection` under the loader lock, `W:760-771`; heap growth ❓) → ABBA otherwise |

## 2 · Exports

Wine calls `ProcessInit`, then 64 feature queries, then creates the work list, then the main `ThreadInit` (`W:200-250`).

### 2.1 DATA entry points

Static `global_asm!` in the DLL, so EC code by image (`SHIM` recipe 4). Each loads `[x18,#0x1788]` (`ChpeV2CpuAreaInfo`) and branches through `EmulatorData[2..3]` (`Module.S:34-52`).

| Export (slot) | Contract | Armor |
|---|---|---|
| `ExitToX64` (`dispatch_call_no_redirect`) | EC calls x64 at `x9` (`Module.S:30-32`) | Push LR on the guest stack; **enter** |
| `DispatchJump` (`dispatch_fptr`) | Jump to `x9` with LR pushed (`Module.S:6-9`) | Push LR; EC bitmap (`Module.S:17-26`) → **EC exit** or enter |
| `RetToEntryThunk` (`dispatch_ret`) | Return to LR (`Module.S:13-15`); 200k/s at ULTRAKILL's menu (`SHIM`) | `x9=lr`; bitmap; enter. RAS top tag == `x9`\|epoch → pop, `ret` (`FXC/Source/Interface/Core/Dispatcher/Dispatcher.cpp:126-134`) |
| `BeginSimulation` | Resume from `ContextAmd64` (`W:1316-1321`; `WU/signal_arm64.c:379-389`) | `SP=EmulatorStackBase`; drain (§4.4); load the context (merges below); reset RAS; enter at `Rip` |

`BeginSimulation` merges:

| Field | Source |
|---|---|
| NZCV/TF | Context (all Wine's `eflags_to_cpsr` keeps, `UW:57-79`) |
| DF/PF/AF/AC/ID/NT | The parked RFLAGS of our own exit (suspend, raise, inline syscall) when RIP and RSP match; else the context. FEX merges them from its JIT state on every resume (`Module.cpp:742-754`). Losing DF across a suspend turns a backward `rep movs` forward. |
| MXCSR | Context, with masks from `CpuState` (§5b) |

**Enter:**
1. `InSimulation=1` (`dmb ish` here in Fence mode, §3.6).
2. `x28 = EmulatorData[0]`.
3. Poll the 8-byte word plus the work-list header (§5.5).
4. SP = guest RSP.
5. L1 probe on `x9` → `br`, or the dispatcher.

**EC exit** (Armor's `ExitFunctionEC`, `Module.S:57-97`):
1. Clear dirty private FPCR bits (§5b).
2. `InSimulation=0`, then a late check of **only the doorbell's low 32 bits** (`ldr w`) → `brk` (`Module.S:62-66, 99-102`). Pending Armor bits wait for the next entry.
3. `ldursw [x9,#-4]` vs `blr x16` picks between the entry thunk and a return.
4. Both paths pass `x4 = RSP + 8` (above the return address, so entry thunks read stack arguments 5+ at `[x4, #0x20]`): an 8-mod-16 SP pops `lr` and advances `sp` by 8, while a 16-byte-aligned SP keeps the return address at `[sp]` and sets `lr` to the x64 `ret` page (`Module.cpp:810-813`, not `EC_CODE`).

### 2.2 Function exports (16)

| Export | Armor | Evidence |
|---|---|---|
| `ProcessInit` | §6.3; below baseline → startup failure unless built with proxy support (§6.2) | `W:236`; failure terminates (`W/loader.c:4294-4298`) |
| `ProcessTerm` | No-op | `Module.cpp:834`; `W:878-883` |
| `ThreadInit`, `ThreadTerm` | §5.7 | `Module.cpp:1192-1318`; `W:255-264, 887-898` |
| `ResetToConsistentState` | §5.1 (prototype `void`, `W:64`) | `W:1350-1359`; `Module.cpp:937-1034` |
| `NotifyMemoryAlloc/Free/Protect`, `Notify{Map,Unmap}ViewOfSection`, `BTCpu64FlushInstructionCache`, `FlushInstructionCacheHeavy`, `BTCpu64NotifyMemoryDirty`, `BTCpu64NotifyReadFile` | §4.3 | `W:629-930, 993-1053`; `Module.cpp:1036-1190` |
| `IsProcessorFeaturePresent`, `UpdateProcessorInformation` | One CPU model (§5.8) | `W:240, 832`; `FX/Common/CPUFeatures.cpp:100-173` |

`ULONG BTCpu64NotifyNonImageViews = 1` is honoured by Wine builds with the non-image-view patch; upstream Wine reports images only (`W:765-767`).

### 2.3 CHPE slots

| Slot | Owner |
|---|---|
| `dispatch_call_no_redirect`, `dispatch_fptr`, `dispatch_ret` | Armor DATA exports, copied into every module (`W:206-208, 318-323`) |
| `dispatch_call`, `_icall`, `_icall_cfg` | Wine's `arm64x_check_call` (`W:245-247, 317-321, 1953-2018`); in Armor's DLL, a private ntdll-LUT checker (`Module.S:151-169`; `Module.cpp:182-225`) |
| `helper3–8`, `Get/SetX64Information` | Wine (`W:324-331`); MXCSR ↔ FPCR/FPSR (`W:949-985`, `UW:81-120`) |
| `helper0–2` | Untouched ❓ |

## 3 · Code cache

### 3.1 Memory

| Area | Wine | MacHost |
|---|---|---|
| Code cache | RWX + `MEM_EXTENDED_PARAMETER_EC_CODE`, reserved + committed by one `NtAllocateVirtualMemoryEx` (glue + 2 × 512 MiB arenas, pages backed on first touch) in `ProcessInit`, where `InSyscallCallback=1` (`W:235`). Only this path sets EC bits (`WU/virtual.c:5113-5116`); section views drop them (`:6334`), so no alias. FEX does the same (`FXC/include/FEXCore/Utils/AllocatorHooks.h:49-58`) | `MAP_JIT`, per-thread toggle |
| Why EC | Wine treats non-EC addresses as x64 (`WU/virtual.c:2642-2648`). A native resume of a cache PC (`set_frame_pc` `WU/signal_arm64.c:455-460`, `restore_context` `:379`, `usr2_handler` `:1621`) would otherwise become `BeginSimulation` at a host address | — |
| Arenas | 4 × 32 MiB, bump-allocated, all within `b` reach. Each arena is cut into 1 MiB windows: hot blocks (`[header 16 B][prologue 24 B, 40 B with FP][hot code]`, entry 8 mod 16) pack up from a window's start, cold parts (stubs, traps, fault recovery, IC literals, the prologue's slow path) pack down from its end, so a region's two parts are always within `b.cond`/`cbz`/`adr` reach | Same |
| Region metadata | Private heap: `RegionMeta { guest, host, len, arena, pub_seq, src_pages, gens, sites[], ic_sites[], state_maps, provenance[] }` | Same |
| L2 | Shared open-addressing table, 2¹⁶ × 16 B; grows by copy + pointer swap; old tables freed after an ack round | Same |
| Per thread | `CpuState`, L1 (4096 × 16 B), RAS ring 16 KiB (aligned to its size, §3.4), 256 KiB emulator stack + no-access guard page (`Module.cpp:1197-1201`) | Same |

### 3.2 Lookup

| Level | Rules |
|---|---|
| IC | 16 B literal `{guest, host}` read with `ldp` (LSE2 atomic); a second target makes the site megamorphic; listed in `ic_sites` |
| L1 | Per thread, `idx = (rip ^ rip>>12) & mask`, probed inline (`BranchOps.cpp:205-219`). EC targets map to the EC exit glue |
| L1 fill | `s1 = inval_seq` (acquire) → L2 → write L1 → `dmb ish` → `s2`; `s1 ≠ s2` → clear. The invalidator tombstones L2, then `dmb ish`, `inval_seq++`, then clears L1 tags |
| L2 read | `ldp; dmb ishld` |
| Dispatcher | EC bitmap → EC exit; DEP (§5.8); L2; compile; poll; `isb` rule (§3.6); `br` |
| EC targets | Unmapping or freeing a range clears L1 (all threads) and IC entries targeting it |

At every exit, `x9` = target RIP and `x28` = `CpuState`.

### 3.3 Linking

- Two entries per region: `poll_entry` (poll, then fall through) and `entry`; a region using FP also has `fp_entry` (FPCR armed check) between them. A region without FP has the 24-byte prologue (`b slow`, the 5-word poll), one with FP the 40-byte one; the header is found from a bare entry by the prologue's last word (`cbnz x16` vs `cbz w16`, `glue::prologue_uses_fp`). An unlinked `exit_direct` is `b stub`.
- **link(site, R)** under `CodeLock`:
  - Refuse if the epoch changed or R is dead; apply the reused-arena gate (§3.6 step 7).
  - Target `entry` if `R.guest > source.guest`, else `poll_entry`; a Checked R only its inline check (§4.1), and only if it has one.
  - A single 4-byte `b` + `flush_icache`. B→B is the only in-place patch (CMODX-safe set: B, BL, NOP, BRK, SVC, HVC, SMC, ISB; FEX links the same way, `FXC/Source/Interface/Core/JIT/JIT.cpp:509-538, 584-603`).
  - Record the site in `incoming`.
- **unlink(R):**
  1. Restore incoming sites and zero IC tags, in dead sources too: a thread still in a dead region (one looping on its own link) leaves at its next exit.
  2. Tombstone L2 only if `L2[guest].host == R.host`.
  3. `inval_seq++`; clear matching `{guest, host}` L1 entries in all threads.
  4. Bump the RAS epoch (§3.4), unless every unlinked region is Checked (they push nothing).

  FEX's equivalent is `FXC/Source/Interface/Core/LookupCache.h:116-145`.
- **Tier swap:** publish R′, then unlink(R).

### 3.4 Calls and returns

| Op | Behaviour |
|---|---|
| `call_guest T` → R | Push R on the guest stack (I2); push RAS `{R \| epoch16<<48, host_cont}`; then `bl` or IC/L1 |
| `ret_guest` | Pop R′ and the RAS top. Tag == `R′ \| CpuState.ras_epoch<<48` (`orr … lsl #48` keeps the low 16 bits) → `ret host`; else L1/dispatcher |
| Ring | 1024 × 16 B, aligned to its 16 KiB size. `RAS_SP` is the address of the next free entry; push and pop wrap it with one `bfxil sp, new, #0, #14` (`.armorcache` format 6) |
| Inline (`Options::inline_ras`: 64-bit on, 32-bit off; `ARMOR_INLINE_RAS=1/0` sets both) | A direct CALL pushes in 8 flag-free instructions (no `blr glue.ras_push`); a RET polls `POLL`, pops, compares and `ret`s in 13 (+4 with fuel). Poll, empty slot, tag miss or no fuel → a 2-instruction cold stub to `glue.ret` with `RAS_SP`, fuel and x16 untouched. Off for Checked, unmasked-`#XM` and single-instruction regions, which need the redirected glue |
| RAS epoch | Global `u64`. Invalidators and the thread's own `on_fault` store it into `CpuState.ras_epoch` **only with `stumax`** (LSE atomic max), so it never moves backwards |
| Wrap | The invalidator whose bump makes the low 16 bits 0 sets `RAS_RESET` in every poll word; each thread resets `ras_sp` at its next poll |
| RAS reset | `ras_sp = base + size/4` (`FX/Common/CallRetStack.h:16-21, 44-51`). Triggers: guard fault, `BeginSimulation`, `SetThreadContext`, flush ack, `RAS_RESET` |
| Checked pages | Regions end at `call_guest`; the continuation is a separate region that runs its byte check. A Checked region with a CALL has no inline check and pushes nothing (the dispatcher points `GLUE_RAS_PUSH` at `noop_ret`) |
| x64→EC | The RAS entry is pushed before the EC exit; `RetToEntryThunk` pops it |

### 3.5 Locks

| Lock | Covers | Order |
|---|---|---|
| `ThreadLock` | Thread registry | 1 |
| `CodeLock` | L2 writes, links, region meta, arenas, epoch | 2 |
| `PageLock` | Page tracker state + `gen` + **the host protection syscall itself** | 3 |

- Order everywhere: `ThreadLock → CodeLock → PageLock` (I11).
- L1, L2, IC and the I/O bitmap are read lock-free.
- Every lock spin is an ack-only wait (§5.5).
- Under a lock only memory work and direct syscalls run (I5, I11).

### 3.6 Compile, publish, flush

**Compile/publish:**
1. Under `PageLock`, for each source page:
   - Guest-writable and Untracked, with `io_pending = async_io = protect_pending = 0` → protect RX (direct syscall) → Protected.
   - Guest-writable with any of those counters set → translate as **Checked**, no protection.
   - Snapshot `gen`. Also snapshot `epoch`.
2. `guarded_copy` the bytes and translate, holding no lock.
3. Under `CodeLock → PageLock`: discard and redo step 1 if `epoch` or any `gen` changed, or a page that needed protection is no longer Protected/Checked. Otherwise copy, `flush_icache`, set `pub_seq`, publish, link.

**Barrier mode**, chosen at `ProcessInit`:

| Mode | When | Thread side | Flusher side |
|---|---|---|---|
| Membarrier | The probe passes (§6.3 step 4) | Nothing extra | `NtFlushProcessWriteBuffers` = `membarrier(PRIVATE_EXPEDITED)` (`WU/virtual.c:6996-7001`) |
| Fence | The probe fails, or MacHost | `dmb ish` between `strb InSimulation=1` and the poll load (~2–4 ms/s at 200k entries/s) | `dmb ish` between step 1's stores and step 3's loads |

The barrier answers the Dekker pair "glue stores `InSimulation=1`, then loads the poll word" against "flusher stores poll bits, then loads `InSimulation`".

**Full flush** (cache full, or `FlushInstructionCacheHeavy`):

| Step | Who | Action |
|---|---|---|
| 1 | Flusher | CAS `flush_owner` (**one flusher at a time**). If it is taken, ack-only wait until `epoch` advances, then return: that flush covers this request. Otherwise, under `CodeLock`: `epoch++`; retire the arena; switch arenas; install a fresh L2 (old to limbo); set `FLUSH` in **every** thread's poll word, its own included |
| 2 | Flusher | Release `CodeLock`; barrier (mode above) |
| 3 | Flusher | **Ack itself (step 4)**, then ack-only wait with no lock until every other thread has `ack_epoch ≥ epoch` or `InSimulation == 0` |
| 4 | Ack, any thread, any poll | Clear L1, reset RAS, `isb`, `ack_epoch = epoch`, clear `FLUSH`. **At a region poll, the thread then leaves through the dispatcher at the poll's guest RIP** (edge state in homes). In entry glue or the dispatcher it continues into the dispatcher. In Rust waits it returns to the caller, which obeys the continue rule (§5.1) |
| 5 | Flusher, under `CodeLock` | Free limbo tables and metadata; the retired arena joins the free list; release `flush_owner` |
| 6 | Dispatcher | Before `br` into a reused-arena region with `pub_seq > CpuState.isb_seq`: `isb`, then `isb_seq = global pub_seq` |
| 7 | Linker / IC fill | Link or fill into a reused-arena region only when `min(isb_seq of live threads) ≥ pub_seq`. Otherwise set `ISB_REQ` in every poll word (each thread does `isb` and updates `isb_seq` at its next poll) and leave the site unlinked; the dispatcher retries |

- **One ack round is enough** now:
  - An acking thread leaves retired code (step 4).
  - Threads out of simulation hold no cache address (I1).
  - Cooperatively suspended contexts are guest contexts.
  - Continues into retired arenas are rerouted (§5.1).
- Compiles that straddle a flush fail compile step 3.

**Provenance:** `RegionMeta.provenance[(host_off, proof_id)]` and `proof_deps: range → regions`. A protect change on a proof range invalidates its dependents. Empty under `Strict`.

## 4 · SMC and invalidation

### 4.1 Page tracker

Each guest 4 KiB page holds `guest_prot` (incl. `PAGE_GUARD`), `state`, `regions`, `gen`, `io_pending`, `async_io`, `protect_pending` and a fault counter. Seeded by an `NtQueryVirtualMemory` walk (`FX/Common/InvalidationTracker.cpp:20-30`).

| State | Entered | On guest write | Regions |
|---|---|---|---|
| Untracked | No regions, or invalidated | Free | — |
| Protected | Compile step 1 | Fault → §4.2 | Plain |
| Checked (T2) | ≥ 8 write faults/s; any pending counter; non-image view | Free | An inline check at the end of the cold part compares the bytes (`ldr`/`ldr =lit`/`eor`/`cbnz` per 8 B, flag-free, x16/x17/x30) and enters `poll_entry`; links, L1, ICs and loop yields enter there. Mismatch, every 1024th entry per thread, or a CALL / > 256 bytes / `ARMOR_CHECKED_INLINE=0` → the dispatcher compares, retranslates or demotes. A loop that stores stays out of in-region loops; a store ends the region (§4.1; numbers in [BENCHMARKS.md](BENCHMARKS.md)) |
| Patcher | Write fault from `xchg` (0x87) in `mono-2.0-bdwgc.dll`/`mono.dll` (FEX `MonoHacks` heuristic, `InvalidationTracker.cpp:155-168, 266-293`) | That instruction becomes store + `helper invalidate`; the page becomes Checked | FEX instead disables SMC process-wide (`:287-312`) |

### 4.2 Write fault on a Protected page (any PC, incl. EC `memcpy`; `Module.cpp:867-898`)

Under `CodeLock → PageLock` (FEX pairs them the same way, `InvalidationTracker.cpp:228-240`):
1. If the page is still Protected: `gen++`, invalidate its regions, restore `guest_prot` (direct syscall), → Untracked.
2. Count the fault toward T2.

After releasing:
3. `stumax` own RAS epoch; clear own L1.
4. **Inline SMC:** if the faulting region reads the written page, rebuild state and run the store as a 1-instruction unlinked region (`Module.cpp:880-891`); otherwise continue (§5.1).

### 4.2a Patch store (`Cache::on_patch_fault`, `ARMOR_PATCH_SMC=0` off)

A write fault from translated code that is one guest GPR store of ≤ 8 bytes (`str`/`stur`/`stlur`/`stlr`/`swpal`/`ld<op>al`/`casal`), single-copy atomic (atomics naturally aligned, plain stores inside one aligned 8-byte word), on one Protected page, not into the writing region: JIT call-site patching (Mono `xchg`, CoreCLR `lock cmpxchg`, `mov`).
1. `PageLock`: `protect_pending++`, `gen++` (compiles on the page wait; in-flight ones fail step 3 of §3.6).
2. Unlink only the regions overlapping the written bytes, before they change.
3. `PageLock`: unless `gen` moved, snapshot the page, make it writable, run the store as one host atomic (registers updated as the instruction would), protect it read-only, compare. A change outside the store (another thread wrote in the window) unlinks the whole page. `protect_pending--`, `gen++`.
4. Resume at `pc + 4`. The page stays Protected and the fault scores 0 toward Checked.

More than `Config::patch_burst` (64) patches on one page in 250 ms is hot SMC: its writes take §4.2 again and reach Checked. Anything else takes §4.2.

### 4.3 Notifications

| Notification | Before | After (success; After carries Wine's final range) |
|---|---|---|
| `NotifyMemoryAlloc` | `MEM_COMMIT` (not `MEM_RESET(_UNDO)`) at an address: as `NotifyMemoryProtect`, on pages Armor tracks (`Cache::begin_commit`) | Also on failure: `protect_pending--`. Success: forget Armor's read-only hold (the kernel replaced it), bump generations, invalidate (`Cache::end_commit`; `Module.cpp:1036-1050`). V8 flips its JIT pages W^X this way (`verify/wine` `commit_wx`) |
| `NotifyMemoryFree` | Size 0 + `MEM_RELEASE` (`W:719-722`) → resolve the extent (`InvalidationTracker.cpp:171-195`); invalidate | Invalidate again (`W:725-728`); drop pages; clear EC-target L1/IC |
| `NotifyMemoryProtect` | `protect_pending++`. If the page is Armor-Protected: restore `guest_prot` (direct syscall) and invalidate, so Wine reports the guest's own old protection | Record `guest_prot`. Invalidate whenever the new protection is executable (incl. RW→RX and adding `PAGE_GUARD`) or regions existed (`InvalidationTracker.cpp:46-85`). `protect_pending--` (also on failure) |
| `NotifyMapViewOfSection` | — | Image: sections, `.pdata`, IAT, X. Non-image view (when Wine honours `BTCpu64NotifyNonImageViews`): executable → Checked. Return `STATUS_SUCCESS` (`W:760-771`) |
| `NotifyUnmapViewOfSection` | Invalidate the extent; clear EC-target L1/IC | Drop records |
| `BTCpu64FlushInstructionCache` | — | Invalidate (`W:697-710`) and drop the static proofs of the range (below) |
| `FlushInstructionCacheHeavy` | — | `(NULL,0)` → full flush (`W:1004-1013`); a range as `BTCpu64FlushInstructionCache` |
| `BTCpu64NotifyMemoryDirty` | — | Invalidate → Untracked and drop the static proofs of the range. Arrives from the cross-process dirty-page drain |
| `BTCpu64NotifyReadFile` | Bitmap says no X page → return. Else, under `PageLock`: invalidate, restore `guest_prot`, `io_pending++` (no lock across the read; `Module.cpp:1145-1161`) | Success → invalidate. `STATUS_PENDING` → `async_io` (Checked). `io_pending--` (`W:845-862`) |

`Notify*` callbacks never suspend (I5). Callbacks arrive with Wine locks held, so I11 applies.

**Static proofs follow the bytes (2026-12-11).** A cross-process `WriteProcessMemory` changes guest bytes with no protect and no write fault; the flush or dirty entry is all Armor sees. Both (and `NotifyReadFile`, frees and unmaps, which reach the same `release`) drop every proof derived from the old bytes over the range's pages, before the next compile can reuse it: `.pdata` frame proofs (the host resets the modules whose code or read-only data it read there, `pdata_touch` / `pdata_writable`), `/volatileMetadata` ranges and listed PCs (`PolicyHintTable::forget_code`), `.rdata` read-only proofs with their regions unlinked (`make_writable`), and the `.armorcache` immutable-code claim (`Cache::forget_proofs`; code outside it persists only as byte-verified records). A full `(NULL,0)` flush keeps them: every in-process write reaches a protect or SMC fault first.

### 4.4 Cross-process and syscall writes

Wine never drains the work list; the emulator calls `ProcessPendingCrossProcessEmulatorWork` (`W:993-1053`). FEX does so at syscalls, before compiling and in `BeginSimulation` (`Module.cpp:695, 737, 743`).

| Producer | Path |
|---|---|
| Other process `VirtualAllocEx`/`FreeEx`/`ProtectEx` | Pre/Post entries (`W:640-648`; `KB:648-675`) |
| `WriteProcessMemory`, `FlushInstructionCache` | `CrossProcessFlushCache` (`KB:136-145, 642`) |
| A Wine **unix-side user-space** write during a syscall into a protected page | Wine's unix-side write-unprotect patch unprotects it (SEGV path, `is_inside_syscall`) and queues `CrossProcessMemoryWrite`, or sets the flush flag when full |
| **Kernel** copies (`read`, `recv`, `ioctl`) into a protected page | Not covered. The kernel returns EFAULT, not SIGSEGV, so the unix-side SEGV unprotect never runs. Wine's retry refuses non-writable pages (`check_write_access`, `WU/virtual.c:4677-4690`, used by `virtual_locked_read` `:4725-4743`), and the syscall fails. Only `NtReadFile` has a hook (§4.3). Proposed Wine-side fix: in `check_write_access`, unprotect emulator-protected pages and queue the dirty entry (plus matching handling in `read_reply_data` for plain server calls). Risk R4 |
| Upstream list full | Entry dropped (`KB:83-96`) ❓ |

- **Drain points:** `BeginSimulation`, the dispatcher before compiling, and every entry glue.
  - Header check = `CpuState.xpwl` → `first` (`include/winternl.h:308-335`). The pointer is cached at `ThreadInit`; the list exists only after `ProcessInit` (`W:242`).
- **Drain conditions:** `InSimulation=1`, no Armor lock, never suspend mid-drain (I5). With `InSimulation=1`, Wine's `leave_syscall_callback` can't continue into a suspend (`W:96-106`).
- **After draining a unix-unprotected page:** if `guest_prot` lacks W, restore it (unix-side unprotect also opens genuine guest-RX pages).
- **Dual-mapped JIT code** (CoreCLR W^X) is handled when Wine reports non-image views, as Checked; aliases are not identified (`W:768`).

## 5 · Faults, SEH, threads

### 5.1 `ResetToConsistentState(rec, GuestContext, NativeContext)`

**Entry (asm prologue):**
- Save the original SP; if it is outside the emulator stack, switch to it.
- `prev = InSyscallCallback`; `InSyscallCallback = 1` (`Module.cpp:836-850`).

**Exit protocol (every path):**

| Exit | Steps |
|---|---|
| **Continue** to a cache PC or resume point | `InSyscallCallback = prev`. If the target lies in a retired arena or `epoch` changed since the fault, rebuild state and resume through the dispatcher instead. Direct `NtContinue` (I10). `InSimulation` stays 1; a doorbell is served at the next poll |
| **Suspend** (case 9) | `InSimulation = 0`; `InSyscallCallback = prev`; direct `NtContinue` with the packed guest context |
| **Return to Wine** (cases 1, 8, 10) | `InSimulation = 0`; `InSyscallCallback = prev`; restore the original SP. **Then, if `prev == 0` and the doorbell's low 32 bits are set, serve it as `leave_syscall_callback` does (`W:96-106`):** capture the native context here (on the thread's own stack), direct `NtContinue` it, Wine runs `wait_suspend` (`WU/signal_arm64.c:410-427`) and resumes here; then return. This closes v2's residual window |

| # | Case | Action |
|---|---|---|
| 1 | No Armor thread state | Return (`Module.cpp:953-956`) |
| 2 | PC = EC-exit late `brk` | Resume point, clear the doorbell, continue (`:858-865`) |
| 3 | AV in a RAS guard page | Reset RAS, continue (`:870-872`) |
| 4 | PC in a `guarded` primitive | Resumable (§4.2) → handle, retry. Else landing pad `{code, addr}` → §5.2 |
| 5 | AV write on a Protected page, any PC | §4.2 |
| 6 | Misalignment (`WU/signal_arm64.c:1251-1257`) at a cache PC, or at a native PC on an instruction `unaligned::decode` handles (Wine's own atomics on a guest pointer) | §5.4 |
| 7 | PC in Armor's Rust code, not case 4 | Fatal (I8) |
| 8 | Elsewhere: EC code, raised guest RIP, DATA-stub stack push | Return (`:911-914`) |
| 9 | `brk #SUSPEND` in the cache | Rebuild; pack with the EC mapping (`:548-625`) + extended-eflags bits 26/27; suspend exit |
| 10 | Guest fault in the cache (SP on the guest stack, I2) | Rebuild; record per `FX/Common/Exception.h:13-83`; clear TF (`:630-635`); write `GuestContext`; return |

### 5.2 Raising guest faults from runtime code

Sources: guarded landing pads, the dispatcher's DEP check, helpers. State is a boundary state: `CpuState`, or the helper call site's map entry.

1. Poll the doorbell; if set, suspend from this state (the raise is re-done on resume).
2. Build the record.
3. Pack the context with `Pc` = guest RIP and `Sp` = guest RSP.
4. `InSimulation=0`.
5. Direct `NtRaiseException(rec, ctx, TRUE)`.

Wine builds the frame on the guest stack; `ResetToConsistentState` sees a guest RIP (case 8). This matches FEX (`Module.cpp:627-658`).

### 5.3 State maps

| Field | Encoding |
|---|---|
| `guest_rip` | Instruction start |
| `gpr[16]` | `Home` · `Reg(p)` · `Spill(slot)` · `Const(k)` · `Sum(loc, imm)` |
| `flags` | `Nzcv{cf_inverted}` · `Lazy{op, width, a, b, r}` · `InState` |
| `xmm[16]` | `Home` · `VReg(p)` · `VSpill(slot)` |

- One entry per fault point: host instructions that can fault, polls, trap `brk`s, helper calls. Edge polls get edge entries.
- Delta-encoded.
- The allocator keeps old values until the overwriting instruction's last fault point, and lazy-flag operands until the next producer **and** the next fault point.
- `rebuild(meta, regs) → GuestState`.

**As built: recovery stubs instead of a decoded map.** The frontend records each memory instruction's pre-instruction state (`Func.snapshots`; DCE keeps it alive). Lowering marks every guest access as a fault point and emits a cold stub after it. The stub is the exit write-back of that state (flags edge, RSP, GPR/XMM parallel move), then `trap(Access, rip)`. The allocator allocates the stub on its state right after the access and places it out of line. So every value is read where it was when the access faulted. The access's own destination is never read (ARM leaves it UNKNOWN on an abort). `Compiled.faults` maps each faulting host offset to its stub. The fault handler sets PC to the stub, and the stub leaves through the trap glue with exact guest state in `CpuState`. No decoder is needed, and the flag cases reuse the exit code. Cost: one extra `mov` where a load overwrites a register whose old value the stub still needs (+6 host instructions over the 73-instruction code-size snapshot), plus cold code.
- PF/AF bytes are stored early (at the producer) only when no later access in the same guest instruction can fault. Otherwise `add [m], r` with a read-only page would leak the new PF/AF into the fault state. The unit test `store_fault_after_load_reports_the_state_before_the_instruction` covers this.
- Wine (§5.1 case 10): `ResetToConsistentState` cannot run a stub in place. A `replay` glue loads the faulting ARM64 context's registers, runs the stub on the guest stack, and the trap glue returns to `replay`'s caller with `CpuState` exact. Then it builds the x64 context from that.

| Point | GPR/RIP | Flags | XMM/MXCSR |
|---|---|---|---|
| Fault point | Exact | Exact | Exact |
| Region edge, poll | Homes | NZCV + `CpuState.pf/af/df` | Homes, FPCR |
| Between fault points | Unobservable (§5.5) | — | — |
| EC boundary | ARM64EC mapping ([ir.md](ir.md#registers-arm64ec)) | NZCV+SS; PF/AF via extended-eflags bits or `CpuState` (`Module.cpp:600-608`) | v0–v15, FPCR (§5b) |

### 5.4 Unaligned and split-lock accesses

| Access | Faults under Linux? | First fault | Retranslated form |
|---|---|---|---|
| `ldapur`/`stlur`/`ldapr`/`stlr`, any misalignment | Yes, `SCTLR_EL1.nAA=0` ❓ (probe on Snapdragon 8 Gen 2, addr%16==1) | Emulate once via `guarded` accesses between barriers; add the guest RIP to `unaligned_rips`; unlink the region | LSE2 hosts, 2–8 B scalar loads/stores: `TsoChecked` (`ldapur`/`stlur` unless this run crosses 16 B again, then the split form out of line). Others: `ldur; dmb ishld` / `dmb ish; stur`. Atomic within 16 B (LSE2). **Not** atomic across 16 B, though x86 is atomic within a 64 B line: a known divergence, as in FEX |
| `lock` RMW / `xchg` / `cmpxchg` misaligned within 16 B | ❓ | If it faults: `caspal` on the covering aligned 16 B (atomic) | Helper call |
| `lock` RMW crossing 16 B, incl. **split lock** | Yes | `split_lock` + CAS on both covering windows | Same helper; atomic only against other split ops, may tear against aligned/plain accesses (`FXC/Source/Utils/ArchHelpers/Arm64.cpp:339-372`; `Context.h:384`) |
| `cmpxchg16b` misaligned | x86 #GP | Raise the guest #GP (§5.2) ❓ exact code | — |

- Emulation first asks Wine whether the bytes are committed with the access. A plain load/store where Wine has no committed view but Linux maps the page (a native Vulkan/GL buffer below Wine's 47-bit limit on 39-bit-VA kernels, as on Android emulators) is **not** emulated or faulted. It gets added to `unaligned_rips` and reruns from its recovery stub, so the split form either completes or takes the real fault (`retry_split`, stat `unaligned_retried`). Before this, For The King crashed at `UnityPlayer.dll+0x739718` on an Android emulator.
- A guest access whose address is known misaligned gets the split form up front (`policy::split_const`), with no first fault: a translation-time constant (RIP-relative, `moffs`) or, in 64-bit mode, RSP plus constants with RSP taken as 8-aligned. In ARM64EC SP is guest RSP, so every fault Armor takes in translated code makes Wine write ~0x610 bytes of exception frames below RSP (~3 KiB with `KiUserExceptionDispatcher`'s frames); Jurassic World Evolution 2's Denuvo lost a key stored there.
- Code no `.pdata` function covers (`PolicyHints::no_unwind_ranges`, from each x64 image's exception directory, under every policy) is outside the x64 ABI and may keep live data below RSP. There, `policy::fault_free_unwindless` gives scalar `Tso` accesses with unproven alignment (without assuming `RSP` is 8-aligned) `TsoChecked`: with LSE2 `and x16, addr, #15; add x16, x16, #(n-1); and x16, x16, #16; cbnz x16, cold` (the exact 16 B crossing; without LSE2 `and x16, addr, #(n-1); cbnz`) before the `ldapur`/`stlur`, with the split form out of line, so they never fault. Stores (including relaxed `Plain` stores, `Store256`, `MaskMovQ`, `VMaskProbe`/`VMaskStore`, and `RepString`) and atomics (`Rmw`, `Cas`, `Cas128`) can still take a fault x86 doesn't (an SMC write to a code page Armor holds read-only; a misaligned atomic has no fault-free form), so every non-stack store, `rep movs`/`stos`, and atomic there runs with SP 8 KiB below RSP (`UNWINDLESS_SP_GAP`; the recovery stub adds it back; contiguous ops coalesce `sub/add sp` only while guest `RSP` stays within `sync_sp_for_fault`) and Wine's frames land below that. No operand reads SP (`GetReg(RSP)` copies it in program order). Code with `.pdata` keeps taking faults: the ABI makes the stack below RSP volatile. Not covered yet: suspend `brk`s from code without `.pdata`.
- Native EC code faults too: Wine's ntdll runs `casal`/`ldaddal`/`swpal`/`ldar`/`stlr` on guest pointers (SRW locks, run-once, critical sections). One that crosses 16 bytes is finished the same way and stepped over (`native_unaligned`), as FEX does for non-JIT PCs (`FXC/Source/Utils/ArchHelpers/Arm64.cpp`, `HandleUnalignedAccess`); passed on, the guest saw `EXCEPTION_DATATYPE_MISALIGNMENT` from inside the API (Wine test `native_misaligned`).
- `unaligned_rips` is a global `HashSet<u64>` under `CodeLock`, **outside `RegionMeta`**, so it survives unlink, tier swaps and flushes.
- Never patch in place: FEX rewrites LDAPUR→LDUR at the fault (`Arm64.cpp:2120-2150`), which isn't CMODX-safe.
- Landing pads release `split_lock` before anything else.

### 5.5 Suspend and polling

**Wine protocol:**
- With `InSimulation || InSyscallCallback`, a suspend sets `*SuspendDoorbell=-1` (`WU/signal_arm64.c:1572-1580`).
- Wine then waits until the thread is in neither state (`WU:416`).
- The thread must reach a safe point and continue an x64 context.
- Cooperative only; roll-forward is impossible and unneeded.

**Poll word** `CpuState.poll: u64`: the low 32 bits are Wine's doorbell (`SuspendDoorbell` points here); the high bits are `FLUSH`, `ISB_REQ`, `RAS_RESET`, `DEV_TIMEOUT` and `SAMPLE` (`ARMOR_SAMPLE_RIP=1` only: the dispatcher records the exact guest RIP's page, `crates/armor-runtime/src/sampler.rs`).

| Site | Doorbell | `FLUSH` | `ISB_REQ` / `RAS_RESET` |
|---|---|---|---|
| Region poll (`poll_entry`, back-edges) | `brk #SUSPEND` (edge map) | Ack + leave via dispatcher | `isb` / reset `ras_sp` |
| Entry glue | Suspend (state = entry target `x9`, homes) | Ack | Same |
| Dispatcher top (no lock) | Suspend from `CpuState` | Ack | Same |
| EC exit (late) | Low 32 bits only → `brk` | — | — |
| Lock spin, flush wait, `Notify*`, drain | **Ignored (deferred)** | Ack | Same |

- **Coverage:** every cycle has a backward or indirect edge, so every loop polls. FEX polls every block entry (`JIT.cpp:778-825, 956, 1012`).
- **Latency bound:** the longest forward-only chain, a Tier 0 compile (< 100 µs), or the longest lock hold / `Notify*`.

### 5.6 SEH

- Translated code has no host frames; runtime code runs on the emulator stack (`W:80-86`) and never hosts guest dispatch (§5.2). `RtlUnwindEx` sees only x64 and EC frames.
- Wine's hooked-dispatcher path calls a patched x64 `KiUserExceptionDispatcher` via `dispatch_call_no_redirect` (`W:1355-1358`); `verify/wine` `kiued_hook` tests it.
- Game hooks on other ntdll exports never reach Armor's own calls (test `hooked_ntdll`). An ARM64EC import runs Wine's call checker on each call and takes the exit thunk once the x64 export is patched, and the emulator DLL's `__os_arm64x_dispatch_call_no_redirect` is 0 (Wine fills it before `ExitToX64` exists). ntdll's own `hybrid_patchable` calls (`#Nt*$hybpatch_thunk`, e.g. its heap committing) run the hook through `ExitToX64`, which resets SP to the emulator stack top. So `ntdll!` (`armor-arm64ec/src/lib.rs`) calls each export's EC body (its CHPE redirection target, `#Nt*$hp_target`), and the private heap takes its pages from direct syscalls, not `RtlAllocateHeap`.
- Guest stack exhaustion is reported (Monster Hunter Rise's 8 MiB main thread overflowed under FEX and Armor): the first exception that arrives with under a quarter of a ≥ 256 KiB guest stack left (at most 1 MiB; Windows' default 1 MiB main thread at 256 KiB, Far Cry 4's loader overflow) logs `armor: guest stack low` once per process, with the exception that began the thread's nest (`nest_start`: a nested exception is raised below the last one's stack pointer), the thread's recent exceptions and the most frequent code addresses on the used stack (`ResetToConsistentState`, emulator stack). One nested exception costs 3 376 B of guest stack for a hardware fault and 2 192 B for `RaiseException` under Wine ARM64EC, FEX and Armor alike (test `seh_depth`).

### 5.7 Threads

- **`ThreadInit`:**
  - Allocate on the private heap or with direct syscalls: `CpuState`, L1, RAS + guards, emulator stack + guard page.
  - CPU area: stack base/limit, `EmulatorData[0]=&CpuState`, `[2..3]` = glue, `SuspendDoorbell=&poll` (low 32 bits).
  - Cache `xpwl`.
  - `ContextAmd64` defaults: CS `0x33`, DS/ES/GS/SS `0x2b`, FS `0x53`, EFlags `0x202`, MXCSR `0x1f80`, FCW `0x27f` (`Module.cpp:1234-1244`).
  - Register under `ThreadLock`.
- **`ThreadTerm`:** for another thread, suspend + `NtGetContextThread` first (`Module.cpp:1275-1283`). Deregistered threads never block flushes. Memory goes to limbo until the next ack round.

### 5.8 Guest-visible machine

| Item | Rule |
|---|---|
| CPUID / XGETBV / `PF_*` / XState | One model. No AVX ⇒ CPUID AVX=0, OSXSAVE=1, XCR0=3, `PF_AVX*`=0, matching Wine's enabled XState (`W:747, 1305`) |
| RDTSC/RDTSCP | `CNTVCT_EL0` scaled to 1 GHz (`FXC/Source/Interface/Context/Context.h:67`). `CNTFRQ` is 19.2 MHz on Snapdragon ❓ and 24 MHz on Apple. CPUID 0x15/0x16 and invariant-TSC agree; `TSC_AUX`=0 |
| Segments | `gs` = TEB (`x18`), `fs` = 0 (`Module.cpp:420-430`) |
| DEP | Compile only if the page tracker says X; else `raise_guest(ACCESS_VIOLATION, [EXECUTE_FAULT, rip])`. Regions stop at the end of the X range (`FXC/Source/Interface/Core/OpcodeDispatcher.cpp:5318-5333`, `Frontend.cpp:111-120`) |
| `PAGE_GUARD` on code | Never read a guard or unknown page ahead. An instruction reaching into one is translated alone when executed; its fetch fault (`STATUS_GUARD_PAGE_VIOLATION`, `WU/virtual.c:4575`) is raised at that RIP |
| x87/MMX | Helpers at f64 precision; state packed per `Module.cpp:581-590` |
| Stacks | Emulator stack guard page; I2 lag ≤ 4 KiB |

### 5b · FPCR/MXCSR

- **Encoding:** Wine's (`UW:81-120`):
  - RC → RMode, FTZ → FZ, **DAZ → FPCR bit 19 (FZ16) as a carrier**.
  - Masks → inverted trap enables; sticky flags → FPSR.

  DAZ therefore survives every Wine context round trip.
- **Masks:** trap enables are RAZ/WI here ❓, so masks live in `CpuState.mxcsr_masks` and are merged at `BeginSimulation`.
- **Semantics:**
  - FTZ+DAZ (Unity) → FZ, exact.
  - DAZ-only or FTZ-only needs AFP `FIZ`/`AH` ❓. Without AFP (Snapdragon 8 Gen 2) it is inexact: log once; a per-game switch could route SSE through exact helpers.
- **Private bits** (`AH`, `NEP`, `FIZ`) exist only on AFP hosts.
  - Lazy dirty byte: the region prologue does `ldrb; cbnz` → set; EC exit does `ldrb; cbz` → clear. Tier 0 never uses AFP.
  - FEX instead toggles on every entry and exit (`Arm64Emitter.cpp:639-656`, `Module.S:58-61`): 2 × ~23 ns per round trip.
- **RCP\*/RSQRT\*:** with AFP + FEAT_RPRES (`HWCAP2_RPRES`, `ID_AA64ISAR2_EL1.RPRES`), one `frecpe`/`frsqrte .4s`. Under `AH` they give a 12-bit estimate, raise no flags, flush denormal inputs (→ ±∞) and tiny results (→ ±0), and ignore RMode/FZ: x86's rules. Probed on M4 over all 2³² inputs under 4 FPCR settings: worst relative error 1.23 × 2⁻¹² (rcp) and 1.34 × 2⁻¹² (rsqrt), SDM bound 1.5 × 2⁻¹², FPSR never set. Bit-identical to Rosetta on 20k `difffuzz --set rcp --features portal,+rpres` cases (the exact form differs from Rosetta in ~4.7k). With `AH` = 0 the same instructions are 8-bit and set flags. So a host without them (Snapdragon 8 Gen 2) computes the exact `fsqrt; fdiv`. `mrs fpsr` waits for all FP work in flight, so the hot path never reads it: for ordinary inputs the two raise only IXC, which changes nothing once the guest's sticky `MXCSR.PE` is set. One load of `CpuState.mxcsr` per region (per loop entry) and an integer range check decide; otherwise a cold path reads FPSR, remembers PE for the rest of the region, and puts FPSR back if the inputs need it. Packed forms compute +0 lanes as 1.0 and OR in +∞. ARM64EC keeps the flags in FPSR (live mode), so there the first use per region takes one `mrs`. Key bit 21 of the `.armorcache` host bits.

## 6 · `Host` trait

### 6.1 Trait

```rust
pub trait Host: Sync {
    fn features(&self) -> HostFeatures;            // LSE, LSE2, LRCPC 1/2/3, FlagM 1/2, AFP, page size
    fn code_mem(&self, len: usize) -> CodeMem;     // Wine: RWX + EC_CODE; Mac: MAP_JIT toggle
    unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]);
    unsafe fn flush_icache(&self, exec: *const u8, len: usize);
    fn barrier_mode(&self) -> BarrierMode;         // Membarrier | Fence (§3.6)
    fn process_barrier(&self);                     // Membarrier mode only
    fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, Err>;   // direct syscalls; backs the private heap
    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, Err>;
    fn query(&self, addr: u64) -> Option<MemInfo>;
    fn page_size(&self) -> usize;                  // WineHost assumes 4096
    fn yield_now(&self); fn now_ns(&self) -> u64;
    fn log(&self, bytes: &[u8]); fn env(&self, name: &str, buf: &mut [u8]) -> Option<usize>;
}
```

### 6.2 Features

- `features()` feeds `armor_core::Options { features }`. Lowering gates: `ldapur` needs LRCPC2, `swpal` needs LSE, 16 B atomicity needs LSE2.
- The [ARM64EC probe](../crates/armor-arm64ec/src/armor.rs#L46-L70) reads AArch64 ID registers and [decodes the fields](../crates/armor-arm64ec/pure/src/cpu.rs#L97-L126). The [runtime check](../crates/armor-runtime/src/host.rs#L23-L34) requires **LSE, LSE2, LRCPC2, FlagM and FRINTTS**.
- [ARM64EC](../tools/build-armor-dll.sh) builds standalone by default. If a required feature is missing or initialization fails, [`ProcessInit`](../crates/armor-arm64ec/src/lib.rs#L781-L827) returns `STATUS_NOT_SUPPORTED`. Only `--proxy` enables delegation to FEX.
- [WoW64](../crates/armor-wow64/build.sh) defaults to proxy. `--default-armor` selects ARMOR first but permits fallback. `--standalone` removes the proxy. If the [same feature check](../crates/armor-wow64/src/dll/sim.rs#L101-L114) or another startup step fails in that build, [`BTCpuProcessInit`](../crates/armor-wow64/src/dll/api.rs#L60-L92) ends the process.

### 6.3 Split and boot

| Crate | Owns |
|---|---|
| `armor-core` | Translation, state maps, provenance, `HostFeatures`, policy |
| `armor-runtime` (`no_std`+`alloc`) | Cache, arenas, L1/L2, links, epochs + flush, page tracker, `on_fault → ResumeAt \| RaiseGuest \| NotOurs \| Fatal`, `rebuild`, unaligned emulation, `guarded` primitives (asm + exception table), EC-neutral glue |
| `armor-arm64ec` | Exports, DATA stubs, LoadConfig, private checker, direct syscalls (`NtContinue`, `NtRaiseException`, `NtAllocateVirtualMemory(Ex)`, `NtProtectVirtualMemory`), CPU area, `CONTEXT` ↔ `GuestState`, `WineHost`, private heap, drain |
| `verify/armor-exec` | `MacHost` (Fence mode); SIGSEGV/SIGBUS → `on_fault` |

**Boot order:**
1. ntdll base, syscall ids, LUT, private checker (`Module.cpp:182-348`).
2. Env.
3. Check host features and initialize ARMOR, or follow the build-specific failure path in §6.2.
4. **Membarrier probe:**
   - Call `NtFlushProcessWriteBuffers` once; Wine registers lazily and logs only a diagnostic warning on failure (`WU/virtual.c:6987-7001`).
   - Then a raw Linux `membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED)` (idempotent) must return 0, and `membarrier(MEMBARRIER_CMD_QUERY)` must list `PRIVATE_EXPEDITED`.
   - Otherwise use Fence mode. ❓ Raw `svc` from PE code under the device's seccomp policy; Fence on doubt.
5. Code cache (`EC_CODE`) + glue (Fence-mode `dmb` if needed).
6. Seed the page tracker; register the main exe and ntdll (`Module.cpp:803-806`).
7. x64 `ret` page; `KiUserExceptionDispatcher` from the LUT (`:810-816`).

**Constraints:**
- ntdll only.
- No TLS (`TEB+0x1788`, `Module.cpp:104-137`).
- No `LdrLoadDll` of x64-entry DLLs (`SHIM`).
- `panic=abort`.
- No FP in runtime Rust; frames < 4 KiB; glue saves q0–q15.
