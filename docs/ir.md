# IR and pipeline

`armor-core`'s translation pipeline in detail. The overview is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Pipeline

```
x86 bytes ─► decode (iced-x86, no_std) ─► build IR (one region) ─► policy passes ─► opt passes
          ─► lower (Rust match → ARM64 MachInst) ─► regalloc ─► encode (hand, llvm-mc checked) ─► code + relocs + side tables
```

| Stage | Module (`armor-core`) | What |
|---|---|---|
| Region | `frontend` | one block, a straight trace, or a multi-block region with in-region loops (`backend::loops`) |
| Policy | `policy` | TSO classes with provenance, `.pdata`/metadata proofs, x87 `TOP`, FPCR |
| Passes | `opt` | DCE, constant folding, algebraic simplification, windowed GVN/CSE, store-to-load forwarding, dead-snapshot pruning |
| Regalloc | `backend::ra` | fixed guest map + linear scan for temps |
| Encode | `backend::a64` | hand-written encoder, checked against `llvm-mc` |

One frontend, one lowering; no separate template JIT.

## Values and types

- SSA, block parameters (no phis), `u32` ids in flat arenas (SoA). A verifier runs in debug builds and tests.
- Types: `i8 i16 i32 i64 i128`, `flags`, `v128`, `v256` (split into two `v128` late), `f32 f64` (scalar lanes in `v128`). Float ops (`f.add` … `f.cmpN`, `f.to_int`, `f.from_int`, `f.cvt`, `f.denorm`) take and return `v128`; `scalar` ones compute lane 0 and keep the first operand's other lanes.
- Guest state: `get_reg` reads a GPR's entry value (entry block only); every exit lists the final value of each GPR/XMM the region wrote, and the flags (`set_reg` folded into the exit). An unwritten register is never read: its home is reserved up to the last exit that leaves it unwritten (`Lowered.reserved`), so other values can't take it. Inside a region the builder keeps values in SSA. XMM/MXCSR join the exit state with SSE.

## Flags

- Flag-producing ops return a `flags` value carrying (op, width, operands, result), computed lazily: `flags.<op> a, b, r`. Partial writers compose: `flags.merge mask, new, old` (INC/DEC keep CF, rotates set CF/OF only, SAHF), `flags.sel count, new, old` (shift by CL with count 0). `cond f, cc` is the only reader besides exits and `flags.bits` (LAHF).
- Consumers (`brif`, `select`, `adc`/`sbb`, `pushf`, `lahf`, exits) ask only for the bits they need. Dead flags vanish.
- Lowering maps to NZCV with FlagM/FlagM2 (`CFINV`, `RMIF`, `AXFLAG`, `XAFLAG`); PF and AF materialise only when observed.
- ADC/SBB at 32/64 bits lower to one `adcs`/`sbcs` once C holds CF (ADC) or !CF (SBB); their flags are then direct only while NZCV still holds them. A shift by CL (`flags.sel`) computes the new flags (`tst` result + RMIF for CF/OF) and selects all of NZCV and the PF byte against the old flags with one `csel` each; a flag both sides agree on, or AF (undefined after any shift), comes straight from the old flags.
- A join's flags param that only fault snapshots read becomes `flags.sel sel, A', flags.sel (sel ^ 1), B', …` over an `i32` selector param (`opt::defer_join_flags`): `A'`, `B'` rebuild each edge's flags in the join, so only the recovery stub computes them.

## Memory and ordering

| Op | Notes |
|---|---|
| `load ty, addr, ord` / `store ty, addr, val, ord` | `ord` ∈ `Plain`, `Acquire` (RCpc), `Release`, `Tso` (x86 default before policy), `Unaligned` flag |
| `rmw op, addr, val` / `cmpxchg` | always sequentially consistent (x86 `lock`) |
| `fence kind` | from `mfence`/`sfence`/`lfence`, or added by policy |

- The frontend marks every guest access `Tso`. Only the `policy` pass changes classes, and it records **provenance** (metadata range, user range, proof id) for each relaxed access in `Func.provenance`; `Compiled.relaxed` carries it (guest pc + reason) for the accesses that survive DCE. Empty under `Strict`.
- Lowering picks instructions from the class and host features (`ldapr`/`ldapur`/LRCPC3, `stlr`/`stlur`, `dmb`), never the policy.

## Control flow and exits

| Op | Lowers to |
|---|---|
| `br`, `brif` | branches inside the region |
| `exit_direct pc` | patchable branch to the dispatcher, later linked to the target block |
| `exit_indirect target` | inline cache check, then L1 lookup, then dispatcher |
| `call_guest target` / `ret_guest` | host `bl`/`ret` with a guarded shadow return stack |
| `syscall`, `unix_call`, `exit_native` | ARM64EC exit thunks; FPCR handled by policy (lazy dirty bit) |
| `helper id, args` | out-of-line Rust helpers: cpuid, rdtsc, x87 slow path, rare ops |
| `trap x87assist` | leaves for `armor_core::x87::assist` (transcendentals, `fscale`, `fld m80`), then dispatches the next region. `fprem` computes small quotients inline and reaches it only from a cold side exit (`X87AssistOp`) |
| `trap kind` | precise fault with guest state restorable |

**Observation points** (calls, trapping ops, back-edges, exits) write guest-visible state back. The fault side table maps host PC → guest PC + register locations, so SEH, `GetThreadContext` and suspend see exact x86 state.

## Registers (ARM64EC)

- At region edges, guest GPRs live in their ARM64EC homes (RAX→x8, RCX→x0, RDX→x1, RBX→x27, RSP→sp, RBP→x29, RSI→x25, RDI→x26, R8–R11→x2–x5, R12–R15→x19–x22) and XMM0–15 → v0–v15.
- Temps use the rest. x13/x14/x23/x24/x28 and v16–v31 only inside private JIT code, with recovery info.
- The dev runner on macOS uses the same map, so codegen never changes between the dev loop and Wine.

### `Mode::X86` (i386 / WoW64)

| Guest | Home | `CpuState` slot | Why |
|---|---|---|---|
| EAX–EBX, EBP–EDI | as RAX–RBX, RBP–RDI (x8, x0, x1, x27, x29, x25, x26) | `gpr[0..8]` minus 4, upper 32 bits always 0 | 32-bit writes zero-extend |
| ESP | x19 (R12's home) | `gpr[12]` = `state::X86_ESP` | x86-32 ESP is 4-byte aligned; ARM64 SP must be 16-byte aligned as a base, and the host keeps SP for its own frames. No `Mode::X86` code reads or writes SP |
| — | SP | `gpr[4]` | the glue still loads it into SP: a WoW64 runtime keeps a 16-byte-aligned host stack there |
| XMM0–7 | v0–v7 | `xmm[0..8]` | XMM8–15 don't exist; FXSAVE/FXRSTOR touch only 0–7 |
| x87 physical slot `p` (= MMX `mm<p>`) | d(8+p) (v8–v15) | `x87_st[p]` | XMM8–15's homes are free; the glue loads/stores `d8`–`d15` |
| x2–x5, x20–x22 | unused guest homes | `gpr[8..16]` minus 12 | preserved, never written |

- x87 regions are compiled for the `TOP` they are entered with (`Options::x87_top`): every `ST(i)` is a known physical slot, so it is its home register. Their first instructions check `TOP` (`Reason::X87TopMiss` recompiles; a start that misses twice compiles for a dynamic `TOP`, which goes through `CpuState.x87_st` and stores/loads the homes around the region).
- Every effective address wraps at 32 bits (16 with `67h`); FS/GS-relative linear addresses wrap after the base add. `Options.guest_base` (0 under WoW64) is added after the wrap, for hosts that can't map the low 4 GiB (the macOS dev host).
- `Options::wrap_guard` (the WoW64 DLL, once it holds no-access 64 KiB guards at both `[4 GiB − 64 KiB, 4 GiB)` and `[4 GiB, 4 GiB + 64 KiB)`): `[x + d]` with `x` below 2³² and `-256 ≤ d`, `d + size ≤ 64 KiB` lowers to `[x, #d]`, the 64-bit sum. The IR keeps the exact wrap; only lowering skips it. When `x + d` wraps, x86 lands in the null region or the top of the 4 GiB (never mapped for the guest) and the host in the guard or the top of the 64-bit space: both fault, and the fault address mod 2³² is the x86 one.
- `Options::wrap_guard_ends` (WoW64 fallback when 4 GiB itself is occupied, e.g. Wine ARM64 WoW64's read-only page at `0x1_0000_0000`, while `[0, 64 KiB)` is unmapped and `[4 GiB − 64 KiB, 4 GiB)` is reserved `PAGE_NOACCESS`): folds negative displacements (`-256 ≤ d`, `d + size ≤ 0`), dominated displacements (`-256 ≤ d`, `d + size ≤ 0xFE00` after a dominating unconditional access on the same base in `[-256, 0x7FFF]`), same-block 32-bit SSA address anchors, and one small positive loop-invariant offset per GPR — never touching `4 GiB`. Both modes are revoked and flushed if any guest memory operation overlaps a guard window.
- Bridge traps: `int 0x2e` → `Reason::Wow64Syscall`, `int 0x2f` → `Reason::Wow64UnixCall`, both with `rip` = the next instruction. `state::WOW64_BOP_CODE` / `WOW64_UNIX_OPCODE` (`int n; ret`) are the bytes for Wine's `BTCpuGetBopCode` / `__wine_get_unix_opcode`.

### Private JIT ABI

| Register / slot | Use |
|---|---|
| x28 | `CpuState` pointer (`armor_core::state`, offsets checked by a test) |
| x16, x17 | glue arguments and parallel-move scratch; never allocated |
| v16–v30, then free XMM homes | SIMD&FP temps; v31 is vector move scratch |
| `CpuState.spill` / `.vspill` | 8-byte and 16-byte spill slots |
| x18 | never touched (platform register on macOS and Windows) |
| SP | guest RSP at edges; inside a region it is copied to a temp (guest RSP may be unaligned, and SP-based accesses would fault) |
| allocatable | x6, x7, x9–x15, x23, x24, x30, then guest homes whose entry value is dead |
| NZCV | SF/ZF/CF/OF at edges, x86 CF in C (inverted with `cfinv` after SUBS) |
| `CpuState.pf` / `.af` | PF = even parity of the byte; AF = bit 4 of the byte. Written only when the producing op's result reaches an exit |
| `CpuState.eflags_sys` | TF, NT, AC, ID as POPFQ left them (PUSHFQ reads them back; IF reads 1, IOPL 0). Nothing acts on TF or AC |

- **Allocation.** Guest entry values start pinned in their homes; each other value takes a free register of its class at its definition (its exit home when free) and frees it after its last use. When none is free, the value with the furthest next use is spilled to `CpuState` and reloaded at its next use. Side-exit code runs on a saved copy of the allocation state.
- **Vectors.** XMM0–15 live in v0–v15 at edges (the glue loads/stores `q0`–`q15`). 16-byte TSO accesses lower to `ldr q; dmb ishld` and `dmb ishst; str q`; 4/8-byte ones go through a GPR with `ldapur`/`stlur`.
- **SSE float.** The enter glue saves the host FPCR/FPSR, sets FPCR from `CpuState.mxcsr` (RMode with RC's bits swapped, FZ ← FTZ, FIZ and FZ16 ← DAZ, AH, NEP; `backend::fpenv`) and clears FPSR; the exit glue ORs FPSR's IOC/DZC/OFC/UFC/IXC into MXCSR's IE/ZE/OE/UE/PE and restores the host's. AH gives x86 NaN propagation, MIN/MAX, default NaN and tininess; NEP makes scalar ops keep the other lanes (measured on M4: two-input ops keep `Vn`'s, one-input ops `Vd`'s, scalar FCMxx `Vm`'s), so `addss` is one `fadd s`. Every float op may set status bits, so the IR never removes one (`has_effect`). `(U)COMISS` leaves the raw FCMP result in NZCV (CF = `lt`, CF|ZF = `le`, PF = `vs`); AXFLAG + CFINV give the edge format. MXCSR.DE has no ARM equivalent: with `Options::denormal_flag` an `f.denorm` op checks the inputs with integer SIMD (~20 instructions) and ORs DE into `CpuState.mxcsr` unless DAZ. Unmasked SSE exceptions (#XM) are not supported.
- **Exits.** A direct exit is a patchable `b` to an out-of-line stub (`x16` = target, `x17` = site, `br` to the exit glue in `CpuState`); the runtime links it to the target region. Back-edges first poll `CpuState.fuel` (timeouts now, suspend later). Traps load `x16` = guest RIP, `x17` = reason and jump to the trap glue.
- **Memory.** `Tso` lowers to `ldapur`/`stlur` (LRCPC2), atomics to `swpal`. Without LRCPC2: `ldapr` (LRCPC) or `ldar`, and `stlr`, on a computed address. With LSE2 these fault only across a 16-byte boundary; the host's fault handler finishes such an access between full barriers (`armor_runtime::unaligned`).

### Host features (`Options.features`)

| Feature | Lowering uses | Without it |
|---|---|---|
| LSE | `ld<op>al`, `swpal`, `casal` | LOCK ops `Unsupported` |
| LSE2 | nothing (unaligned `ldapur`/`stlur` fault only across 16 B) | every misaligned TSO access takes the runtime's emulation |
| LRCPC / LRCPC2 | `ldapr` / `ldapur`, `stlur` with offsets | `add` + `ldapr`/`ldar`, `stlr` |
| LRCPC3 | not used | |
| FlagM | `cfinv`, `rmif`, `setf` | region `Unsupported` (below the baseline) |
| FlagM2 | `axflag` | `mrs`, 4 bit ops, `msr` |
| AFP | FPCR.AH/FIZ/NEP for SSE float | explicit lane-0 inserts, compare+select MIN/MAX and NaN fix-ups (exact except DAZ/FTZ-only modes) |

`Features::BASELINE` (LSE, LSE2, LRCPC, LRCPC2, FlagM) is Snapdragon 8 Gen 2 and the runtime's floor ([runtime.md](runtime.md) §6.2); `Features::MODERN` (+ FlagM2, AFP) is the default: Snapdragon 8 Elite and Apple M4. `difffuzz --features` runs Armor with fewer features against `armor-modern`.

## Dev loop

`armor-runtime` provides a host-neutral `Host` trait (code memory, W^X toggle, icache flush, enter). The macOS dev host (`verify/armor-exec`) maps `MAP_JIT` memory and runs regions directly, implementing the oracle's `Executor`, so `difffuzz run --a rosetta --b armor` checks every change against Rosetta-run x86 in seconds, with no Wine and no Docker.
