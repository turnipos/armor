//! Armor core: x86-64 and i386 decode → SSA IR → memory-ordering policy →
//! optimisation passes → ARM64 lowering and encoding ([`translate`]).
//!
//! Pure and OS-free (`no_std` + `alloc`): no syscalls, no host memory
//! mapping, no global state. Every guest access starts `Tso`; only
//! [`policy`] relaxes one, and records why (its provenance). Design:
//! `docs/ARCHITECTURE.md`, `docs/ir.md`.
#![no_std]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod backend;
pub mod cpuid;
pub mod frontend;
pub mod ir;
mod maps;
pub mod opt;
pub mod policy;
pub mod state;
pub mod x87;

use alloc::string::String;

/// Why a region could not be translated. None of these is a guest fault;
/// the runtime decides what to report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A valid x86 instruction Armor does not translate yet. Never guessed.
    Unsupported { pc: u64, what: String },
    /// The code bytes end inside the instruction at `pc`.
    Truncated { pc: u64 },
    /// Too many values live at once; translate a shorter region.
    RegAlloc,
    /// The backend can't lower or encode this region (shape, branch range);
    /// a shorter region may work.
    Backend(String),
    /// An internal invariant broke (verifier, encoder range). An Armor bug.
    Internal(String),
}

/// Host CPU features lowering may use (docs/runtime.md §0, §6.2). Lowering
/// reads them; a missing one gets a fallback or a clean `Unsupported`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    /// LSE atomics (`ld<op>al`, `swpal`, `casal`). Without: LOCK ops are `Unsupported`.
    pub lse: bool,
    /// LSE2: unaligned `ldapur`/`stlur` fault only across 16 bytes. Lowering
    /// is the same either way; without it every misaligned TSO access takes
    /// the runtime's emulation path.
    pub lse2: bool,
    /// LRCPC `ldapr`. Without (and without LRCPC2): `ldar`.
    pub lrcpc: bool,
    /// LRCPC2 `ldapur`/`stlur` with an offset. Without: `add` + `ldapr`/`stlr`.
    pub lrcpc2: bool,
    /// LRCPC3 (SIMD&FP `ldapur`/`stlur`). Not used yet: no target has it to test on.
    pub lrcpc3: bool,
    /// FlagM `cfinv`/`rmif`/`setf`. Lowering's flag scheme needs it: without, `Unsupported`.
    pub flagm: bool,
    /// FlagM2 `axflag`. Without: `b.vc; ccmp; rmif` (3 instructions, zero GPRs).
    pub flagm2: bool,
    /// AFP: FPCR.AH/FIZ/NEP. Without: SSE float uses software lane-merging and
    /// compare+select `min`/`max` (exact for finite/±0/NaN `min`/`max`, with
    /// ARMv8 non-AFP default-NaN/DAZ deltas per `docs/runtime.md` §5b).
    pub afp: bool,
    /// FEAT_RPRES: with `FPCR.AH` (so only with [`Features::afp`]),
    /// single-precision `frecpe`/`frsqrte` give 12-bit estimates, raise no
    /// FP flags, flush denormal inputs and tiny results, and ignore the
    /// rounding mode: x86 `rcpps`/`rsqrtps` within the SDM's 1.5 × 2⁻¹²
    /// (worst 1.23/1.34 × 2⁻¹² over all 2³² inputs on M4). Without: exact
    /// `1/x`, `1/sqrt(x)` with FPSR saved and restored around them.
    pub rpres: bool,
    /// ARMv8 Cryptographic Extension AES (`aese`/`aesmc`/`aesd`/`aesimc`).
    /// Without: x86 AES-NI (`AES*` / `VAES*`) returns `Unsupported` and CPUID
    /// leaves `ecx1::AES` clear.
    pub aes: bool,
    /// ARMv8 Cryptographic Extension PMULL (`pmull`/`pmull2` 64×64→128).
    /// Without: x86 `PCLMULQDQ` / `VPCLMULQDQ` returns `Unsupported` and CPUID
    /// leaves `ecx1::PCLMULQDQ` clear.
    pub pmull: bool,
    /// ARMv8 Cryptographic Extension SHA1/SHA256 (`sha1*`/`sha256*`).
    /// Without: x86 SHA-NI (`SHA1*`/`SHA256*`) returns `Unsupported` and CPUID
    /// leaves `ebx7::SHA` clear.
    pub sha: bool,
}

impl Features {
    /// The hardware floor: ARMv8.4 with LSE, LSE2, LRCPC, LRCPC2 and FlagM
    /// (docs/runtime.md §6.2). Snapdragon 8 Gen 2 (Cortex-X3/A715/A510: no
    /// AFP, no FlagM2) is exactly this.
    pub const BASELINE: Features = Features {
        lse: true,
        lse2: true,
        lrcpc: true,
        lrcpc2: true,
        lrcpc3: false,
        flagm: true,
        flagm2: false,
        afp: false,
        rpres: false,
        aes: false,
        pmull: false,
        sha: false,
    };
    /// The baseline + FlagM2 + AFP: Snapdragon 8 Elite (SM8750, Oryon) and
    /// Apple M4. The default.
    pub const MODERN: Features = Features {
        flagm2: true,
        afp: true,
        ..Features::BASELINE
    };
    /// [`Features::MODERN`] + ARMv8 Cryptographic Extensions (AES-NI,
    /// PCLMULQDQ and SHA-NI translate).
    pub const MODERN_CRYPTO: Features = Features {
        aes: true,
        pmull: true,
        sha: true,
        ..Features::MODERN
    };
    /// Nothing optional: every fallback and `Unsupported` path (tests).
    pub const NONE: Features = Features {
        lse: false,
        lse2: false,
        lrcpc: false,
        lrcpc2: false,
        lrcpc3: false,
        flagm: false,
        flagm2: false,
        afp: false,
        rpres: false,
        aes: false,
        pmull: false,
        sha: false,
    };

    /// Has everything [`Features::BASELINE`] has.
    pub fn meets_baseline(&self) -> bool {
        self.lse && self.lse2 && self.lrcpc2 && self.flagm
    }
}

impl Default for Features {
    fn default() -> Self {
        Features::MODERN
    }
}

/// MXCSR exception-mask bits `[12:7]` all set (every SSE exception masked).
pub const MXCSR_ALL_MASKED: u8 = 0x3f;

/// Extract the 6 MXCSR exception-mask bits `[12:7]` (IM, DM, ZM, OM, UM, PM).
pub const fn mxcsr_masks_of(mxcsr: u32) -> u8 {
    ((mxcsr >> 7) & 0x3f) as u8
}

/// Guest instruction set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// x86-64 (ARM64EC): RSP lives in hardware SP.
    #[default]
    X64,
    /// 32-bit x86 (`i386`, WoW64). EIP, ESP and every address wrap at 32
    /// bits; ESP lives in [`state::X86_ESP`] (`x19`), never in hardware SP.
    X86,
}

/// Translation knobs.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Most guest instructions in one region.
    pub max_insts: usize,
    /// Memory-ordering policy (`Strict` unless a test asks otherwise).
    pub policy: policy::Policy,
    /// Relax non-atomic vector loads/stores (`Ty::V128` / `Store256`) to
    /// `Ordering::Plain` under [`policy::Policy::Proven`], matching FEX's
    /// `FEX_VECTORTSOENABLED=0` preset (default `false`: strict TSO for
    /// non-proven vector accesses). Also relaxes x87/XMM/MM scalar data
    /// loads/stores (`fld`/`fstp`/`movss`/`movsd`/`movq xmm`/..., IR `fp`), as
    /// FEX does. Never relaxes GPR loads/stores, x87 control/env words,
    /// atomics, fences, or `REP` string ops, and has no effect under
    /// [`policy::Policy::Strict`].
    pub relax_vector_tso: bool,
    /// Relax both `REP` and non-`REP` `MOVS`/`STOS` (`movsb`/`movsw`/`movsd`/
    /// `movsq`, `stosb`/`stosw`/`stosd`/`stosq`) to `Ordering::Plain` (no
    /// `dmb ish`, plain `ldr`/`str`) under [`policy::Policy::Proven`], matching
    /// FEX's `FEX_MEMCPYSETTSOENABLED=0` (default `false`). Keeps `CMPS`/`SCAS`/
    /// `LODS`, volatile-metadata listed accesses, and [`policy::Policy::Strict`]
    /// at TSO.
    pub relax_memcpy_tso: bool,
    /// Relax non-atomic accesses through RSP/ESP (base or index register,
    /// and `push`/`pop`/`call`/`ret`/`enter`/`leave`/`pushad`/`popad`/
    /// `pushf`/`popf`) to `Ordering::Plain` under [`policy::Policy::Proven`],
    /// matching FEX's `IsNonTSOReg` (default `false` here, the strict oracle;
    /// the Wine and Linux frontends turn it on unless `ARMOR_STACK_TSO=1`).
    /// Heap accesses keep TSO; `lock`ed and `xchg` accesses stay atomic. No
    /// effect under [`policy::Policy::Strict`].
    pub relax_stack_tso: bool,
    /// [`Mode::X86`] only, when `Policy::Proven` and `relax_stack_tso` are both
    /// active: relax pure `[ebp±k]` accesses proven SP-derived in-region
    /// (`mov ebp, esp`, zero runtime guard, all OSes) and — on Windows
    /// (`immutable_teb == true`) — entry-`EBP` `[ebp±k]` accesses behind a
    /// flag-free, wrap-proof `TEB32.StackLimit <= ESP` and
    /// `[EBP + min_off, EBP + max_end) ⊆ [ESP + max_esp_up, TEB32.StackBase)`
    /// guard (`Reason::EbpNotStack` trap on FPO/heap/coroutine `EBP`,
    /// recompiling once with `EBP` kept TSO). Default `true` (inactive unless
    /// `relax_stack_tso` and `Proven` are on).
    pub ebp_stack_guard: bool,
    /// Under [`policy::Policy::Proven`] only: reuse a value a `Tso` load or
    /// store already holds for a later `Tso` load of the same address when
    /// no ordered load, fence, atomic or possibly aliasing access runs in
    /// between (x86-TSO-sound redundant-load elimination and store-to-load
    /// forwarding, docs/TESTING.md, litmus `reuse_tests`). Default `true`.
    /// No effect under [`policy::Policy::Strict`], which stays the
    /// bit-exact fallback.
    pub tso_forward: bool,
    /// Compute MXCSR.DE (denormal operand) in software, ~20 host
    /// instructions per SSE float op. Off by default: ARM has no DE, games
    /// don't read it; the oracle runs turn it on.
    pub denormal_flag: bool,
    /// MXCSR exception-mask bits `[12:7]` (`0x3f` = all masked, no `#XM`
    /// checks). Any clear bit causes SSE float ops to check for unmasked
    /// exceptions and trap with [`state::Reason::SimdFp`] before committing.
    pub mxcsr_masks: u8,
    /// Host features lowering may use (default: [`Features::MODERN`]).
    pub features: Features,
    /// Poll `CpuState.fuel` on back-edges and `REP` string chunk back-edges
    /// (default: `true`; set `false` for hosts with external preemption such as
    /// `WineHost` to elide the 4-instruction `FUEL` check).
    pub fuel_poll: bool,
    /// Keep tight inner loops targeting `region_pc` inside the compiled region
    /// between polls, hoisting loop-invariant setup into a preheader
    /// (default: `false`; runtime must disable or set `checked_loop` for
    /// `Checked` SMC regions).
    pub in_region_loops: bool,
    /// When `in_region_loops` is set on a `Checked` SMC page, keep the tighter
    /// 64-iteration yield chunk so byte checks run frequently (default: `false`,
    /// using 4096 iterations when `fuel_poll` is off).
    pub checked_loop: bool,
    /// Emit a 4-instruction, zero-`NZCV`-clobber patchable monomorphic inline
    /// cache (`Compiled.ic_sites`) for `Indirect` and `CallIndirect` exits
    /// (default: `false`).
    pub indirect_ic: bool,
    /// Probe the thread's L1 inline at `Indirect` and `CallIndirect` exits
    /// (zero-`NZCV`-clobber `ldr`/`eor`/`and`/`add`/`ldp`/`eor`/`cbnz`/`br`,
    /// same hash as the glue) and jump straight to the target's poll entry on
    /// a hit; a miss takes the usual glue path. With `indirect_ic` it runs
    /// only on misses of patched sites, so cold sites still reach the
    /// dispatcher and get patched. Never used when `mxcsr_masks` unmasks an
    /// exception (those regions must leave through the redirected glue); the
    /// runtime must also disable it for `Checked` SMC regions (same as
    /// `indirect_ic`, since `CallIndirect` inlines the RAS push).
    /// Default `false`.
    pub inline_l1_indirect: bool,
    /// Inline the return address stack (spec §3.4) at `CallDirect` and `Ret`
    /// exits instead of going through `GLUE_RAS_PUSH` / `GLUE_RET`: a direct
    /// CALL pushes `{ret ^ (ras_epoch << 48), &cont}` with 4 flag-free
    /// instructions, and a RET polls, pops and compares the top entry, then
    /// `ret`s straight to the caller's continuation; a poll, fuel stop or
    /// RAS miss leaves through a 2-instruction cold stub to `GLUE_RET`. Never
    /// used when `mxcsr_masks` unmasks an exception (those regions leave
    /// through the redirected glue); the runtime must also disable it for
    /// `Checked` SMC regions, whose CALLs must not push (§4.1). Default `false`.
    pub inline_ras: bool,
    /// Inline ONLY the 4-instruction RAS push at `CallDirect` exits while keeping
    /// compact 1-instruction `b glue.ret` on `Ret` exits (`+12 B` hot, `-8 B` cold
    /// per CALL, avoiding the `+32 B` hot `Ret` L1i expansion on 32-bit `Mode::X86`).
    /// Ignored when `mxcsr_masks != MXCSR_ALL_MASKED` or `no_ras_push` is set.
    /// Default `false`.
    pub inline_ras_push: bool,
    /// Suppress return-address-stack pushes on `CallDirect` and `CallIndirect`
    /// exits (for `Checked` SMC regions, §4.1): `CallDirect` lowers to a plain
    /// linkable direct branch (`b stub`, no `GLUE_RAS_PUSH` or continuation
    /// stub) and `CallIndirect` lowers to a plain indirect L1/L2 exit
    /// (`x17 = 0`, `GLUE_EXIT`, no `GLUE_CALL`), while guest stack pushes stay
    /// intact. Default `false`.
    pub no_ras_push: bool,
    /// Enable AVX, AVX2, FMA3, F16C, BMI1, and BMI2 translation and CPUID/XGETBV
    /// advertisement (default: `false`: the base CPUID table, and VEX
    /// instructions raise `#UD`). The 64-bit frontends turn it on (`ARMOR_AVX`).
    pub avx: bool,
    /// Guest instruction set (default: [`Mode::X64`]).
    pub mode: Mode,
    /// [`Mode::X86`] only: host address of guest linear address 0, added to
    /// every 32-bit guest access (default 0: WoW64 maps the guest 1:1 in the
    /// low 4 GiB). Non-zero only for hosts that can't map the low 4 GiB
    /// (the macOS dev host); must be 64 KiB aligned. With a non-zero base,
    /// `REP MOVS`/`REP STOS` take the per-element path.
    pub guest_base: u64,
    /// Translate Linux user-mode ABI instructions:
    /// - [`Mode::X86`]: `int 0x80` → [`state::Reason::LinuxInt80`], `sysenter` →
    ///   [`state::Reason::LinuxSysenter`].
    /// - [`Mode::X64`]: `mov r/m, Sreg` (Linux x86-64 selectors `CS = 0x33`,
    ///   `SS = 0x2b`, `DS = ES = FS = GS = 0`), `mov DS/ES/SS, r/m`, and `iretq`.
    ///
    /// Default `false` (Windows ARM64EC / WoW64 semantics unchanged).
    pub linux_syscall: bool,
    /// [`Mode::X86`] only: the x87 `TOP` the region will be entered with
    /// (the runtime passes `CpuState.x87_fsw` bits `[13:11]` at compile
    /// time). `Some`: x87 slots stay in their homes `v8..v15` (physical
    /// slot `p` in `v(8 + p)`) with every stack index known, and the region
    /// checks `TOP` on entry ([`state::Reason::X87TopMiss`]). `None` (default):
    /// `TOP` stays dynamic and x87 code goes through `CpuState.x87_st`.
    pub x87_top: Option<u8>,
    /// [`Mode::X86`] only: the host promises that guest memory never wraps
    /// into its own (default `false`): `[guest_base + 2³², + WRAP_GUARD)` and
    /// `[guest_base − 256, guest_base)` are never accessible, and the guest
    /// never maps `[0, WRAP_GUARD)` or `[2³² − 256, 2³²)` (Windows: the
    /// null region and the top of a WoW64 process). Then an access to
    /// `[x + d]` with `−256 ≤ d < WRAP_GUARD` may skip the 32-bit wrap (one
    /// `add w` per access): when `x + d` wraps, both accesses fault, and the
    /// host fault address minus `guest_base`, mod 2³², is the x86 one.
    pub wrap_guard: bool,
    /// [`Mode::X86`] fallback when `[guest_base + 2³², + WRAP_GUARD)` is
    /// occupied (e.g. Wine ARM64 WoW64 mapping a read-only page at 4 GiB),
    /// while the host guarantees `[0, WRAP_GUARD)`, `[2³² − WRAP_GUARD, 2³²)`,
    /// and `[guest_base − 256, guest_base)` are never mapped/accessible.
    /// Enables 100%-sound folding of negative displacements (`-256 ≤ d`,
    /// `d + bytes ≤ 0`), dominated positive displacements (`-256 ≤ d`,
    /// `d + bytes ≤ 0xFE00` after a dominating access on the same base), and
    /// same-block 32-bit address anchoring without touching `2³²`.
    pub wrap_guard_ends: bool,
    /// Runtime manages lazy x87 FP mode (`OFF_X87_ARMED`): pure-x87 regions
    /// omit per-region `enter_x87_fp`/`leave_x87_fp` and set `Compiled::pure_x87`
    /// so the runtime arms `FPCR` (with `AH`, no `NEP`) and isolates `FPSR`
    /// once across contiguous x87 regions (default `false`).
    pub x87_fp_armed: bool,
    /// Dynamic single-thread TSO bypass (`ST-TSO`, `Policy::Proven` only):
    /// set per-compile by `armor-runtime` only while the process has 1 OS
    /// thread and no shared writable mapping. Never persisted to `.armorcache`,
    /// and flushed synchronously before a 2nd thread enters translated code.
    pub single_thread: bool,
    /// Host hardware TSO is active on every thread (`Policy::Proven` only,
    /// e.g. `PR_SET_MEM_MODEL_TSO` or Apple Silicon HW TSO). Plain loads/stores
    /// skip software barriers while atomics, `MFENCE`, and TSO-safe load reuse
    /// semantics stay enforced.
    pub hw_tso: bool,
    /// Windows TEB header proof (`Policy::Proven` only): loads from immutable
    /// TEB header slots (`fs:[0x18/0x20/0x24/0x30]` in `Mode::X86`,
    /// `gs:[0x30/0x40/0x48/0x60]` in `Mode::X64`) relax to `Ordering::Plain`.
    /// Default `false` (off on Linux where FS/GS are user-defined).
    pub immutable_teb: bool,
    /// Guest-visible logical CPU count advertised by CPUID Leaf 1 (`EBX[23:16]`
    /// and `EDX[28]` HTT), Leaf 4, Leaf `0x0B`, and Leaf `0x8000_0008`
    /// (clamped to `1..=255`; default `1`).
    pub cpu_count: u8,
}

/// Bytes past 4 GiB a [`Options::wrap_guard`] host keeps inaccessible (and
/// the low guest bytes the guest never maps): the 64 KiB allocation
/// granularity of Windows, whose null region is that size.
pub const WRAP_GUARD: u64 = 0x1_0000;

impl Default for Options {
    fn default() -> Self {
        Options {
            max_insts: 64,
            policy: policy::Policy::Strict,
            relax_vector_tso: false,
            relax_memcpy_tso: false,
            relax_stack_tso: false,
            ebp_stack_guard: true,
            tso_forward: true,
            denormal_flag: false,
            mxcsr_masks: MXCSR_ALL_MASKED,
            features: Features::MODERN,
            fuel_poll: true,
            in_region_loops: false,
            checked_loop: false,
            indirect_ic: false,
            inline_l1_indirect: false,
            inline_ras: false,
            inline_ras_push: false,
            no_ras_push: false,
            avx: false,
            mode: Mode::X64,
            guest_base: 0,
            linux_syscall: false,
            x87_top: None,
            wrap_guard: false,
            wrap_guard_ends: false,
            x87_fp_armed: false,
            single_thread: false,
            hw_tso: false,
            immutable_teb: false,
            cpu_count: 1,
        }
    }
}

/// Translate the region starting at `pc`; `code` holds the guest bytes from
/// `pc` on. Retries with shorter regions when registers run out.
pub fn translate(code: &[u8], pc: u64, opts: &Options) -> Result<backend::Compiled, Error> {
    translate_with(code, pc, opts, &|_| false)
}

/// [`translate`], with [`ir::Ordering::TsoSplit`] accesses for the guest
/// instructions `split` selects (the runtime's `unaligned_rips`).
pub fn translate_with(
    code: &[u8],
    pc: u64,
    opts: &Options,
    split: &dyn Fn(u64) -> bool,
) -> Result<backend::Compiled, Error> {
    translate_with_hints(code, pc, opts, split, &policy::PolicyHints::EMPTY)
}

/// [`translate_with`], supplying external [`policy::PolicyHints`] (read-only
/// memory ranges, PE `/volatileMetadata` ranges, user ranges) for
/// [`policy::Policy::Proven`].
pub fn translate_with_hints(
    code: &[u8],
    pc: u64,
    opts: &Options,
    split: &dyn Fn(u64) -> bool,
    hints: &policy::PolicyHints<'_>,
) -> Result<backend::Compiled, Error> {
    translate_with_scratch(&mut Scratch::new(), code, pc, opts, split, hints)
}

/// Buffers [`translate_with_scratch`] reuses across compiles, so a caller
/// that keeps one (one per thread) compiles without heap churn. Holds no
/// translation state: any `Scratch` gives the same result as a fresh one.
#[derive(Debug, Default)]
pub struct Scratch(alloc::boxed::Box<ScratchBufs>);

#[derive(Debug, Default)]
struct ScratchBufs {
    frontend: frontend::Scratch,
    policy: policy::Scratch,
    opt: opt::Scratch,
    backend: backend::Scratch,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch::default()
    }
}

/// [`translate_with_hints`] in `s`'s buffers.
pub fn translate_with_scratch(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    opts: &Options,
    split: &dyn Fn(u64) -> bool,
    hints: &policy::PolicyHints<'_>,
) -> Result<backend::Compiled, Error> {
    translate_probed(s, code, pc, opts, split, hints, &mut |_| {})
}

/// A compile stage, reported to a [`translate_probed`] probe when it ends
/// (compile-speed measurement: `verify/compile-bench`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Decode and IR build (`frontend`).
    Frontend,
    /// TSO policy and unaligned splits.
    Policy,
    /// IR optimisation.
    Opt,
    /// IR → machine instructions (`lower`), reported before and after `Loops`.
    Lower,
    /// In-region loop detection and preheader.
    Loops,
    /// Register allocation.
    Ra,
    /// Encoding and side tables.
    Emit,
}

/// Callback reading read-only guest bytes `[guest_addr, +dst.len())` into `dst`.
pub type ReadRoFn<'a> = &'a dyn Fn(u64, &mut [u8]) -> bool;

/// Extra runtime context for [`translate_probed_with`]: cross-region
/// `entry_flags_live` lookup, non-contiguous superblock span fetching, and
/// read-only guest memory reads for static jump tables.
pub struct CompileCtx<'a> {
    /// External cross-region `entry_flags_live` callback (`target_pc -> FlagSet`).
    pub target_flags: &'a dyn Fn(u64) -> ir::FlagSet,
    /// Optional non-contiguous extra-span fetcher for unconditional direct `JMP`s.
    pub fetch_span: Option<frontend::FetchSpanFn<'a>>,
    /// Optional reader for guest bytes proven read-only via `PolicyHints::readonly_ranges`
    /// (`guest_addr` before `Options::guest_base`, returns `true` iff `[guest_addr, +len)`
    /// is mapped, readable, non-guard, and copied into `dst`).
    pub read_ro: Option<ReadRoFn<'a>>,
    /// Optional lookup reporting whether a guest PC already has a linkable
    /// compiled region, used to deduplicate overlapping non-loop CFG tails.
    pub is_compiled: Option<frontend::IsCompiledFn<'a>>,
}

impl core::fmt::Debug for CompileCtx<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompileCtx")
            .field("has_fetch_span", &self.fetch_span.is_some())
            .field("has_read_ro", &self.read_ro.is_some())
            .field("has_is_compiled", &self.is_compiled.is_some())
            .finish()
    }
}

impl Default for CompileCtx<'static> {
    fn default() -> Self {
        CompileCtx {
            target_flags: &|_| ir::FlagSet::ALL,
            fetch_span: None,
            read_ro: None,
            is_compiled: None,
        }
    }
}

/// [`translate_with_scratch`], calling `probe` at the end of every [`Stage`].
pub fn translate_probed(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    opts: &Options,
    split: &dyn Fn(u64) -> bool,
    hints: &policy::PolicyHints<'_>,
    probe: &mut dyn FnMut(Stage),
) -> Result<backend::Compiled, Error> {
    translate_probed_with(
        s,
        code,
        pc,
        opts,
        split,
        hints,
        &CompileCtx::default(),
        probe,
    )
}

/// [`translate_probed`] with external cross-region flag liveness and optional
/// non-contiguous superblock span fetching ([`CompileCtx`]).
#[allow(clippy::too_many_arguments)]
pub fn translate_probed_with(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    opts: &Options,
    split: &dyn Fn(u64) -> bool,
    hints: &policy::PolicyHints<'_>,
    ctx: &CompileCtx<'_>,
    probe: &mut dyn FnMut(Stage),
) -> Result<backend::Compiled, Error> {
    if !opts.features.flagm {
        return Err(Error::Unsupported {
            pc,
            what: "host without FlagM (below the baseline: FEX mode)".into(),
        });
    }
    let base_max = opts.max_insts.max(1);
    s.0.frontend.clear_decode_cache();
    // A loop that closes just past the cap: grow the region to its back-edge
    // and keep the result only if it compiles as an in-region loop.
    let mut extended = if opts.in_region_loops && base_max > 1 {
        frontend::loop_budget_in(
            &mut s.0.frontend,
            code,
            pc,
            base_max,
            opts.mode == Mode::X86,
            opts.fuel_poll,
            ctx.fetch_span,
        )
    } else {
        None
    };
    let mut max = extended.unwrap_or(base_max);
    // x87 loop candidates first keep the x87 cache across internal edges;
    // if that does not compile as a loop, the old flush-per-edge form.
    s.0.frontend.x87_cache_loops = opts.in_region_loops;
    s.0.frontend.linux_syscall = opts.linux_syscall;
    // Pinned x87 homes need every stack index known; a region that can't
    // (a join of different stack depths) is rebuilt with a dynamic `TOP`.
    let mut x87_top = if opts.mode == Mode::X86 {
        opts.x87_top
    } else {
        None
    };
    let mut allow_superblock = ctx.fetch_span.is_some();
    loop {
        let build_ctx = frontend::BuildCtx {
            target_flags: ctx.target_flags,
            fetch_span: if allow_superblock {
                ctx.fetch_span
            } else {
                None
            },
            is_compiled: ctx.is_compiled,
        };
        let built = frontend::build_cfg_with_in(
            &mut s.0.frontend,
            code,
            pc,
            max,
            frontend::Cfg {
                denormal_flag: opts.denormal_flag,
                mxcsr_masks: opts.mxcsr_masks,
                avx: opts.avx,
                aes: opts.features.aes,
                pmull: opts.features.pmull,
                sha: opts.features.sha,
                x86: opts.mode == Mode::X86,
                guest_base: if opts.mode == Mode::X86 {
                    opts.guest_base
                } else {
                    0
                },
                x87_top,
                cpu_count: opts.cpu_count.max(1),
                fuel_poll: opts.fuel_poll,
                x87_fp_armed: opts.x87_fp_armed && opts.mxcsr_masks == MXCSR_ALL_MASKED,
            },
            &build_ctx,
        );
        if x87_top.is_some() && s.0.frontend.x87_pin_failed {
            x87_top = None;
            if let Ok(f) = built {
                s.0.frontend.recycle(f);
            }
            continue;
        }
        let mut f = match built {
            Err(_) if extended.is_some() => {
                extended = None;
                max = base_max;
                continue;
            }
            r => r?,
        };
        check(&f)?;
        probe(Stage::Frontend);
        policy::apply_with_opts_in(
            &mut f,
            opts.policy,
            hints,
            policy::Relax {
                vector_tso: opts.relax_vector_tso,
                memcpy_tso: opts.relax_memcpy_tso,
                stack_tso: opts.relax_stack_tso,
                single_thread: opts.single_thread,
                hw_tso: opts.hw_tso,
                immutable_teb: opts.immutable_teb,
                ebp_stack_guard: opts.ebp_stack_guard,
                in_region_loops: opts.in_region_loops,
            },
            &mut s.0.policy,
        );
        // Use branchless `TsoSplit` (`ldr; dmb ishld` / `dmb ishst; str`) for
        // guest PCs that already faulted crossing 16 bytes: on unaligned streams
        // (LZ4/codecs/parsers), `TsoChecked`'s runtime branch mispredicts up to
        // 44% of 8B accesses and adds a 5-insn address check + cold jump.
        policy::split(&mut f, split, false);
        policy::split_const_for(&mut f, opts.features.lse2);
        policy::fault_free_unwindless_for(&mut f, hints.no_unwind_ranges, opts.features.lse2);
        probe(Stage::Policy);
        opt::run_cfg(
            &mut f,
            &mut s.0.opt,
            opt::Cfg {
                tso_forward: opts.tso_forward && opts.policy == policy::Policy::Proven,
                wrap_guard: opts.wrap_guard && opts.mode == Mode::X86,
                wrap_guard_ends: opts.wrap_guard_ends && opts.mode == Mode::X86,
            },
        );
        check(&f)?;
        let ro_len_before_jt = f.ro_ranges.len();
        if opts.policy == policy::Policy::Proven && ctx.read_ro.is_some() {
            policy::detect_jump_tables(&mut f, hints, ctx.read_ro, &mut s.0.policy);
        }
        probe(Stage::Opt);
        let compile_opts = backend::CompileOpts {
            fuel_poll: opts.fuel_poll,
            in_region_loops: opts.in_region_loops,
            checked_loop: opts.checked_loop,
            indirect_ic: opts.indirect_ic,
            inline_l1: opts.inline_l1_indirect && opts.mxcsr_masks == MXCSR_ALL_MASKED,
            inline_ras_push: (opts.inline_ras || opts.inline_ras_push)
                && opts.mxcsr_masks == MXCSR_ALL_MASKED,
            inline_ras_ret: opts.inline_ras && opts.mxcsr_masks == MXCSR_ALL_MASKED,
            no_ras_push: opts.no_ras_push,
            wrap_guard: opts.wrap_guard && opts.mode == Mode::X86,
            wrap_guard_ends: opts.wrap_guard_ends && opts.mode == Mode::X86,
            x87_fp_armed: opts.x87_fp_armed && opts.mxcsr_masks == MXCSR_ALL_MASKED,
        };
        let compiled = match backend::compile_probed(
            &f,
            &opts.features,
            compile_opts,
            probe,
            &mut s.0.backend,
        ) {
            Err(Error::Backend(_)) if !f.jump_tables.is_empty() => {
                // Fall back cleanly to IC if e.g. `adr lr, .Ljtab_cold` exceeded ±1 MiB.
                f.jump_tables.clear();
                f.ro_ranges.truncate(ro_len_before_jt);
                backend::compile_probed(&f, &opts.features, compile_opts, probe, &mut s.0.backend)
            }
            r => r,
        };
        match compiled {
            Ok(_) | Err(Error::RegAlloc | Error::Backend(_) | Error::Unsupported { .. })
                if extended.is_some() && !s.0.backend.looped =>
            {
                extended = None;
                max = base_max;
            }
            Ok(_) | Err(Error::RegAlloc | Error::Backend(_))
                if s.0.frontend.x87_cached_loop && !s.0.backend.looped =>
            {
                s.0.frontend.x87_cache_loops = false;
            }
            Ok(ref c)
                if allow_superblock
                    && !f.extra_spans.is_empty()
                    && c.hot() > ir::MAX_SUPERBLOCK_HOT_BYTES =>
            {
                allow_superblock = false;
            }
            Err(Error::Backend(_))
                if allow_superblock
                    && !f.extra_spans.is_empty()
                    && s.0.backend.superblock_too_big =>
            {
                allow_superblock = false;
            }
            Err(Error::RegAlloc | Error::Backend(_)) if f.guest_insts > 1 => {
                max = f.guest_insts / 2
            }
            // A later instruction needs a host feature: end the region before it.
            // Scan in trace order (not `p < bad`) so backward superblock spans work.
            Err(Error::Unsupported { pc: bad, .. }) if bad != pc && f.guest_insts > 1 => {
                let before = f
                    .insts
                    .iter()
                    .filter_map(|i| match i.op {
                        ir::Op::GuestPc(p) => Some(p),
                        _ => None,
                    })
                    .take_while(|&p| p != bad)
                    .count();
                max = if before > 0 && before < f.guest_insts {
                    before
                } else {
                    (f.guest_insts - 1).max(1)
                };
            }
            r => {
                s.0.frontend.recycle(f);
                return r;
            }
        }
        s.0.frontend.recycle(f);
    }
}

fn check(f: &ir::Func) -> Result<(), Error> {
    if cfg!(debug_assertions) {
        ir::verify::verify(f).map_err(Error::Internal)?;
    }
    Ok(())
}
