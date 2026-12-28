//! x86-64 → IR for one region. Supports both straight traces and multi-block
//! forward acyclic DAGs (forward `jmp` chaining, short `if` skips, `if/else`
//! diamonds, and nested forward branches within a compact span).
//!
//! Guest registers stay in SSA inside the region (read once at entry, merged
//! via block parameters at join blocks, listed at every exit). Every guest
//! memory access is `Ordering::Tso`. An instruction Armor can't translate ends
//! its arm before it, or fails with [`Error::Unsupported`] when it comes first;
//! nothing is guessed.

mod atomic;
mod avx;
mod bits;
mod float;
mod i386;
mod int;
mod mmx;
mod muldiv;
mod sse;
mod sse4;
mod sse42;
mod string;
mod sys;
mod x87;

use crate::Error;
use crate::ir::{
    BinOp, Block, Cast, Cc, ExitKind, ExitState, FlagOp, FlagSet, Func, Gpr, HostReg, Op, Ordering,
    Term, TrapKind, Ty, Value,
};
use alloc::boxed::Box;
use alloc::format;
use alloc::vec::Vec;
use iced_x86::{
    ConditionCode, Decoder, DecoderError, DecoderOptions, Instruction, Mnemonic, OpKind, Register,
};

/// Maximum number of guest-PC CFG basic blocks in one acyclic region.
const MAX_CFG_BLOCKS: usize = 8;
/// Additional block slots reserved exclusively for short cold-exit arms
/// (`<= 4` straight-line insns skipped by a forward `jcc` and ending in
/// `Call | Ud2 | Int3 | Int`, e.g. Mono GC safepoints and bounds checks).
const MAX_COLD_EXIT_ARMS: usize = 4;
const MAX_STARTS: usize = MAX_CFG_BLOCKS + MAX_COLD_EXIT_ARMS;
/// Maximum forward byte span from region entry `pc` for internal branches.
const MAX_FORWARD_SPAN: u64 = 512;
/// Maximum instructions inspected by SMC-safe direct-exit flag lookahead.
const FLAG_LOOKAHEAD_INSTS: usize = 8;

/// Callback for fetching non-contiguous superblock target bytes into a caller buffer.
///
/// Called with an empty slice (`dst.is_empty()`) at the start of each CFG discovery
/// pass so callers can reset per-pass span-capture state across retry passes.
pub type FetchSpanFn<'a> = &'a dyn Fn(u64, &mut [u8]) -> usize;

/// Callback reporting whether a guest PC already has a linkable compiled region.
pub type IsCompiledFn<'a> = &'a dyn Fn(u64) -> bool;

/// Minimum instructions translated before cutting a non-loop fallthrough at an
/// already-compiled L2 entry (never split tiny `< 4`-instruction fallthroughs).
const MIN_TAIL_DEDUP_INSTS: usize = 4;

/// External context for [`build_cfg_with_in`]: cross-region `entry_flags_live`
/// lookup, optional non-contiguous superblock span fetching, and optional
/// compiled-entry deduplication for non-loop tails.
pub struct BuildCtx<'a> {
    pub target_flags: &'a dyn Fn(u64) -> FlagSet,
    pub fetch_span: Option<FetchSpanFn<'a>>,
    pub is_compiled: Option<IsCompiledFn<'a>>,
}

impl core::fmt::Debug for BuildCtx<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BuildCtx")
            .field("has_fetch_span", &self.fetch_span.is_some())
            .field("has_is_compiled", &self.is_compiled.is_some())
            .finish()
    }
}

impl Default for BuildCtx<'static> {
    fn default() -> Self {
        BuildCtx {
            target_flags: &|_| FlagSet::ALL,
            fetch_span: None,
            is_compiled: None,
        }
    }
}

struct ExtraBufs([[u8; crate::ir::MAX_EXTRA_SPAN_BYTES]; crate::ir::MAX_EXTRA_SPANS]);

impl Default for ExtraBufs {
    fn default() -> Self {
        Self([[0; crate::ir::MAX_EXTRA_SPAN_BYTES]; crate::ir::MAX_EXTRA_SPANS])
    }
}

/// Build the IR for the region at `pc` (at most `max_insts` instructions).
pub fn build(code: &[u8], pc: u64, max_insts: usize) -> Result<Func, Error> {
    build_with(code, pc, max_insts, false)
}

/// [`build`], with the software MXCSR.DE check when `denormal_flag`.
pub fn build_with(
    code: &[u8],
    pc: u64,
    max_insts: usize,
    denormal_flag: bool,
) -> Result<Func, Error> {
    build_opts(code, pc, max_insts, denormal_flag, crate::MXCSR_ALL_MASKED)
}

/// [`build_with`], with explicit MXCSR exception-mask bits `[12:7]` (`0x3f` = all masked).
#[inline(never)]
pub fn build_opts(
    code: &[u8],
    pc: u64,
    max_insts: usize,
    denormal_flag: bool,
    mxcsr_masks: u8,
) -> Result<Func, Error> {
    build_full(code, pc, max_insts, denormal_flag, mxcsr_masks, false)
}

/// [`build_opts`], with optional AVX/AVX2/FMA3/F16C/BMI1/BMI2 translation (`avx`).
#[inline(never)]
pub fn build_full(
    code: &[u8],
    pc: u64,
    max_insts: usize,
    denormal_flag: bool,
    mxcsr_masks: u8,
    avx: bool,
) -> Result<Func, Error> {
    build_cfg(
        code,
        pc,
        max_insts,
        Cfg {
            denormal_flag,
            mxcsr_masks,
            avx,
            aes: false,
            pmull: false,
            sha: false,
            x86: false,
            guest_base: 0,
            x87_top: None,
            cpu_count: 1,
            fuel_poll: false,
            x87_fp_armed: false,
        },
    )
}

/// Frontend knobs (the [`crate::Options`] fields the frontend reads).
#[derive(Clone, Copy, Debug, Default)]
pub struct Cfg {
    /// Emit software MXCSR.DE checks.
    pub denormal_flag: bool,
    /// MXCSR exception masks `[12:7]` (`0x3f` = all masked).
    pub mxcsr_masks: u8,
    /// Translate AVX/AVX2/FMA3/F16C/BMI1/BMI2.
    pub avx: bool,
    /// Translate AES-NI / VAES (`AES*` / 128- & 256-bit `VAES*`) and advertise `ecx1::AES` in CPUID.
    pub aes: bool,
    /// Translate `PCLMULQDQ` / 128- & 256-bit `VPCLMULQDQ` and advertise `ecx1::PCLMULQDQ` in CPUID.
    pub pmull: bool,
    /// Translate SHA-NI (`SHA1*` / `SHA256*`) and advertise `ebx7::SHA` in CPUID.
    pub sha: bool,
    /// Decode and translate 32-bit x86 ([`crate::Mode::X86`]).
    pub x86: bool,
    /// [`crate::Mode::X86`] host address of guest address 0.
    pub guest_base: u64,
    /// [`crate::Mode::X86`]: the x87 `TOP` at region entry
    /// ([`crate::Options::x87_top`]); `Some` keeps x87 slots in their homes.
    pub x87_top: Option<u8>,
    /// Guest-visible logical CPU count for CPUID topology (1..=255; 0 treated as 1).
    pub cpu_count: u8,
    /// Keep backward jumps (`target <= cur_ip`) as explicit back-edge exits so
    /// software `CpuState.fuel` polling cannot be bypassed by backward superblocks.
    pub fuel_poll: bool,
    /// Runtime manages lazy x87 FP mode (`Options::x87_fp_armed`): stop non-loop
    /// regions cleanly at SSE-FP ↔ x87-FP transitions so each half stays pure
    /// instead of paying inline `enter_x87_fp`/`leave_x87_fp` (`mrs`/`msr`).
    pub x87_fp_armed: bool,
}

impl Cfg {
    fn bitness(&self) -> u32 {
        if self.x86 { 32 } else { 64 }
    }
}

/// [`build_full`] with every frontend knob, including [`crate::Mode::X86`].
pub fn build_cfg(code: &[u8], pc: u64, max_insts: usize, cfg: Cfg) -> Result<Func, Error> {
    build_cfg_in(&mut Scratch::default(), code, pc, max_insts, cfg)
}

/// Buffers the frontend reuses across compiles (part of [`crate::Scratch`]).
#[derive(Default)]
pub struct Scratch {
    tr: Option<Box<Tr>>,
    func: Option<Func>,
    /// Decoded `(ip, Instruction)` cache populated by `discover_cfg_in` and
    /// consumed by `build_straight`/`build_dag` within a single compile call.
    decoded: Vec<(u64, Instruction)>,
    /// Result of `discover_cfg_in` from `loop_budget_in`, valid only for the
    /// same `translate_probed` call (cleared on entry/exit of `translate_probed`).
    /// Tuple: `(pc, max_insts, bits, fuel_poll, has_fetch_span, starts)`.
    cached_starts: Option<(u64, usize, u32, bool, bool, Starts)>,
    /// Input: in-region loop candidates keep x87 state cached across internal
    /// edges and side exits, and write it back only before the back-edge.
    /// Off (default): they write it back at every internal edge and side
    /// exit, the form the loop lowering kept in registers before.
    pub(crate) x87_cache_loops: bool,
    /// Output: the last build was a loop candidate with x87 state cached
    /// across its internal edges (`x87_cache_loops` on and x87 ops present).
    pub(crate) x87_cached_loop: bool,
    /// Output: the last build asked for pinned x87 homes
    /// ([`Cfg::x87_top`]) but needed a stack index `TOP` doesn't fix (a
    /// merge of different stack depths): its IR is void; build without.
    pub(crate) x87_pin_failed: bool,
    /// Input: translate Linux user-mode syscall instructions (`int 0x80` and
    /// `sysenter` in [`crate::Mode::X86`]).
    pub(crate) linux_syscall: bool,
    /// Inline scratch buffers for non-contiguous superblock extra spans (`1..=MAX_EXTRA_SPANS`).
    extra_bufs: ExtraBufs,
    /// `(guest_pc, fetched_len)` for each active extra span in `extra_bufs`.
    extra_meta: [(u64, u16); crate::ir::MAX_EXTRA_SPANS],
    /// Number of active extra spans fetched for the current compile (`0..=MAX_EXTRA_SPANS`).
    extra_len: u8,
    /// Reusable scratch buffers for `compute_entry_flags_live` (0 allocs steady-state).
    entry_flag_demand: Vec<FlagSet>,
    entry_flag_preds: Vec<Vec<usize>>,
    /// Reusable scratch buffers for `build_dag` (0 allocs steady-state).
    dag_incoming: Vec<Vec<IncomingEdge>>,
    dag_preds: Vec<(Block, BlockState)>,
    dag_caches: Vec<x87::X87Cache>,
    dag_edge_blocks: Vec<Block>,
}

impl core::fmt::Debug for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("frontend::Scratch")
    }
}

impl Scratch {
    /// Clear any per-call CFG/decode cache (must be called before and after
    /// using [`loop_budget_in`] so SMC bytes at the same `pc` are never reused
    /// across compiles).
    pub(crate) fn clear_decode_cache(&mut self) {
        self.cached_starts = None;
        self.decoded.clear();
        self.extra_len = 0;
    }

    /// Look up a cached decoded instruction at `ip` using advancing cursor `cur`.
    #[inline]
    fn cached_inst(&self, ip: u64, cur: &mut usize) -> Option<Instruction> {
        let d = &self.decoded;
        if let Some(&(p, ins)) = d.get(*cur)
            && p == ip
        {
            *cur += 1;
            return Some(ins);
        }
        if let Ok(i) = d.binary_search_by_key(&ip, |&(p, _)| p) {
            *cur = i + 1;
            return Some(d[i].1);
        }
        None
    }

    /// Keep the buffers of a [`Func`] nobody needs any more for the next build.
    pub fn recycle(&mut self, f: Func) {
        self.func = Some(f);
    }

    /// A fresh translator for `pc`, in recycled buffers.
    fn tr(&mut self, pc: u64) -> Box<Tr> {
        let f = match self.func.take() {
            Some(f) => f.reset(pc),
            None => Func::new(pc),
        };
        match self.tr.take() {
            Some(mut t) => {
                let mut targets = core::mem::take(&mut t.internal_targets);
                targets.clear();
                *t = Tr::with_func(f);
                t.internal_targets = targets;
                t
            }
            None => Box::new(Tr::with_func(f)),
        }
    }

    /// Done with `t`: keep its box, hand out its function.
    fn finish(&mut self, mut t: Box<Tr>) -> Func {
        t.x87_finish_exits();
        self.x87_pin_failed = t.x87_pin_failed;
        self.x87_cached_loop = t.x87_loop_candidate
            && !t.x87_loop
            && t.f.insts.iter().any(|i| {
                matches!(
                    i.op,
                    Op::GetX87St(_) | Op::SetX87St { .. } | Op::X87Bin { .. } | Op::X87Cmp { .. }
                )
            });
        let f = core::mem::take(&mut t.f);
        self.tr = Some(t);
        f
    }
}

/// When forward region discovery hit `max_insts` without closing a loop back to
/// `pc`, peek up to `INNER_LOOP_PEEK` instructions ahead (and inspect already-decoded
/// instructions) for a backward jump targeting an inner loop header `L` with
/// `pc < L <= last_ip`. Returning `Some(L)` stops the outer region cleanly at `L`
/// instead of cutting mid-loop, letting `L` compile as its own in-region loop.
fn inner_loop_header_stop_ip(
    code: &[u8],
    pc: u64,
    bitness: u32,
    decoded: &[(u64, Instruction)],
) -> Option<u64> {
    const INNER_LOOP_PEEK: usize = 32;
    let &(last_ip, last_ins) = decoded.last()?;
    let mut best: Option<u64> = None;
    let mut consider = |ins: &Instruction, cur_ip: u64| {
        if matches!(
            ins.flow_control(),
            iced_x86::FlowControl::ConditionalBranch | iced_x86::FlowControl::UnconditionalBranch
        ) {
            let target = ins.near_branch_target();
            if target > pc
                && target <= cur_ip
                && target <= last_ip
                && decoded.binary_search_by_key(&target, |&(ip, _)| ip).is_ok()
            {
                best = Some(best.map_or(target, |b| b.min(target)));
            }
        }
    };
    for &(ip, ref ins) in decoded {
        consider(ins, ip);
    }
    let next_ip = last_ins.next_ip();
    if let Some(off) = next_ip.checked_sub(pc).map(|d| d as usize)
        && off < code.len()
    {
        let mut dec = Decoder::with_ip(bitness, &code[off..], next_ip, DecoderOptions::NONE);
        let mut ins = Instruction::default();
        for _ in 0..INNER_LOOP_PEEK {
            if !dec.can_decode() {
                break;
            }
            let cur_ip = dec.ip();
            dec.decode_out(&mut ins);
            if ins.is_invalid() {
                break;
            }
            consider(&ins, cur_ip);
            if matches!(
                ins.flow_control(),
                iced_x86::FlowControl::UnconditionalBranch
                    | iced_x86::FlowControl::IndirectBranch
                    | iced_x86::FlowControl::Call
                    | iced_x86::FlowControl::IndirectCall
                    | iced_x86::FlowControl::Return
                    | iced_x86::FlowControl::Interrupt
                    | iced_x86::FlowControl::Exception
            ) {
                break;
            }
        }
    }
    best
}

/// True if `ins` executes SSE/AVX floating-point arithmetic, compare, or
/// conversion (uses SSE `FPCR`/`FPSR`, i.e., `leaves_x87_fp`), excluding pure
/// vector data moves and bitwise ops (`movaps`/`xorps`/`andps`/`unpcklps`…).
fn is_sse_fp_insn(ins: &Instruction) -> bool {
    use Mnemonic as M;
    matches!(
        ins.mnemonic(),
        M::Addps
            | M::Addpd
            | M::Addss
            | M::Addsd
            | M::Subps
            | M::Subpd
            | M::Subss
            | M::Subsd
            | M::Mulps
            | M::Mulpd
            | M::Mulss
            | M::Mulsd
            | M::Divps
            | M::Divpd
            | M::Divss
            | M::Divsd
            | M::Sqrtps
            | M::Sqrtpd
            | M::Sqrtss
            | M::Sqrtsd
            | M::Rcpps
            | M::Rcpss
            | M::Rsqrtps
            | M::Rsqrtss
            | M::Minps
            | M::Minpd
            | M::Minss
            | M::Minsd
            | M::Maxps
            | M::Maxpd
            | M::Maxss
            | M::Maxsd
            | M::Cmpps
            | M::Cmppd
            | M::Cmpss
            | M::Cmpsd
            | M::Comiss
            | M::Comisd
            | M::Ucomiss
            | M::Ucomisd
            | M::Addsubps
            | M::Addsubpd
            | M::Haddps
            | M::Haddpd
            | M::Hsubps
            | M::Hsubpd
            | M::Dpps
            | M::Dppd
            | M::Roundps
            | M::Roundpd
            | M::Roundss
            | M::Roundsd
            | M::Cvtdq2ps
            | M::Cvtps2dq
            | M::Cvttps2dq
            | M::Cvtpd2dq
            | M::Cvttpd2dq
            | M::Cvtps2pd
            | M::Cvtpd2ps
            | M::Cvtss2sd
            | M::Cvtsd2ss
            | M::Cvtsi2ss
            | M::Cvtsi2sd
            | M::Cvtss2si
            | M::Cvttss2si
            | M::Cvtsd2si
            | M::Cvttsd2si
            | M::Cvtpi2ps
            | M::Cvtps2pi
            | M::Cvttps2pi
            | M::Cvtpi2pd
            | M::Cvtpd2pi
            | M::Cvttpd2pi
            | M::Stmxcsr
            | M::Ldmxcsr
    )
}

/// True if `ins` executes an x87 FP operation that requires `enter_x87_fp`.
fn is_x87_fp_insn(ins: &Instruction) -> bool {
    use Mnemonic as M;
    match ins.mnemonic() {
        M::Fld | M::Fst | M::Fstp => {
            ins.op0_kind() == OpKind::Memory && ins.memory_size() == iced_x86::MemorySize::Float32
        }
        M::Fild
        | M::Fist
        | M::Fistp
        | M::Fisttp
        | M::Fadd
        | M::Faddp
        | M::Fiadd
        | M::Fsub
        | M::Fsubp
        | M::Fisub
        | M::Fsubr
        | M::Fsubrp
        | M::Fisubr
        | M::Fmul
        | M::Fmulp
        | M::Fimul
        | M::Fdiv
        | M::Fdivp
        | M::Fidiv
        | M::Fdivr
        | M::Fdivrp
        | M::Fidivr
        | M::Fcom
        | M::Fcomp
        | M::Fcompp
        | M::Fucom
        | M::Fucomp
        | M::Fucompp
        | M::Fcomi
        | M::Fcomip
        | M::Fucomi
        | M::Fucomip
        | M::Ficom
        | M::Ficomp
        | M::Ftst
        | M::Fxam
        | M::Fsqrt
        | M::Frndint
        | M::Fscale
        | M::Fsin
        | M::Fcos
        | M::Fsincos
        | M::Fptan
        | M::Fpatan
        | M::F2xm1
        | M::Fyl2x
        | M::Fyl2xp1
        | M::Fprem
        | M::Fprem1 => true,
        _ => false,
    }
}

/// When `x87_fp_armed` is active on a non-loop region, stop cleanly before the
/// first SSE-FP ↔ x87-FP transition so the SSE half avoids `enter_x87_fp` /
/// `leave_x87_fp` (`mrs`/`msr`) and the x87 half compiles as `pure_x87`.
fn mixed_fp_stop_ip(pc: u64, decoded: &[(u64, Instruction)]) -> Option<u64> {
    let mut saw_sse = false;
    let mut saw_x87 = false;
    for &(ip, ref ins) in decoded {
        let sse = is_sse_fp_insn(ins);
        let x87 = is_x87_fp_insn(ins);
        if ip > pc && ((saw_sse && x87) || (saw_x87 && sse)) {
            return Some(ip);
        }
        saw_sse |= sse;
        saw_x87 |= x87;
    }
    None
}

/// [`build_cfg`] in `s`'s buffers.
/// Maximum cold post-loop instructions kept after the last back-edge to `pc`
/// (enough for short flag-killing epilogues like `cmp; jnz` or `vzeroupper; ret`
/// without dragging cold `fldt`/outer-loop code into the hot inner loop).
const POST_LOOP_CAP: usize = 8;

/// Instructions that trap via `X87Assist` or switch/mutate x87 control state
/// (`FLDCW`, `FNINIT`, `FNCLEX`, `FNSTSW`, `FNSAVE`, `FXSAVE`, etc.) and must
/// not be dragged into a hot loop region's cold post-loop epilogue.
fn is_x87_assist_or_ctrl(ins: &Instruction) -> bool {
    use iced_x86::MemorySize;
    let m = ins.mnemonic();
    if matches!(m, Mnemonic::Fld | Mnemonic::Fstp | Mnemonic::Fst)
        && ins.memory_size() == MemorySize::Float80
    {
        return true;
    }
    matches!(
        m,
        Mnemonic::Fbld
            | Mnemonic::Fbstp
            | Mnemonic::Fsin
            | Mnemonic::Fcos
            | Mnemonic::Fsincos
            | Mnemonic::Fptan
            | Mnemonic::Fpatan
            | Mnemonic::F2xm1
            | Mnemonic::Fyl2x
            | Mnemonic::Fyl2xp1
            | Mnemonic::Fprem
            | Mnemonic::Fprem1
            | Mnemonic::Fscale
            | Mnemonic::Fxtract
            | Mnemonic::Fldcw
            | Mnemonic::Fninit
            | Mnemonic::Finit
            | Mnemonic::Fnclex
            | Mnemonic::Fclex
            | Mnemonic::Fnstsw
            | Mnemonic::Fstsw
            | Mnemonic::Fnsave
            | Mnemonic::Fsave
            | Mnemonic::Frstor
            | Mnemonic::Fnstenv
            | Mnemonic::Fstenv
            | Mnemonic::Fldenv
            | Mnemonic::Fxsave
            | Mnemonic::Fxsave64
            | Mnemonic::Fxrstor
            | Mnemonic::Fxrstor64
            | Mnemonic::Ldmxcsr
            | Mnemonic::Vldmxcsr
    )
}

/// Find the end PC of a bounded straight-line post-loop tail starting at
/// `back_end` (after the last back-edge to `pc`), stopping before cold
/// `x87_assist`/control ops or after `POST_LOOP_CAP` instructions.
fn post_loop_stop_ip(
    code: &[u8],
    pc: u64,
    back_end: u64,
    bitness: u32,
    decoded: &[(u64, Instruction)],
) -> u64 {
    let Some(off) = back_end.checked_sub(pc).map(|d| d as usize) else {
        return back_end;
    };
    if off >= code.len() {
        return back_end;
    }
    let mut dec_opt: Option<Decoder<'_>> = None;
    let mut cur_ip = back_end;
    let mut d_idx = decoded.partition_point(|&(ip, _)| ip < back_end);
    let mut ins = Instruction::default();
    let mut end_ip = back_end;
    for _ in 0..POST_LOOP_CAP {
        if let Some(&(ip, cached)) = decoded.get(d_idx)
            && ip == cur_ip
        {
            ins = cached;
            d_idx += 1;
        } else {
            let dec = dec_opt.get_or_insert_with(|| {
                let cur_off = (cur_ip - pc) as usize;
                Decoder::with_ip(bitness, &code[cur_off..], cur_ip, DecoderOptions::NONE)
            });
            if !dec.can_decode() {
                break;
            }
            dec.decode_out(&mut ins);
        }
        if ins.is_invalid() || is_x87_assist_or_ctrl(&ins) {
            break;
        }
        end_ip = ins.next_ip();
        cur_ip = end_ip;
        if matches!(
            ins.flow_control(),
            iced_x86::FlowControl::UnconditionalBranch
                | iced_x86::FlowControl::IndirectBranch
                | iced_x86::FlowControl::Call
                | iced_x86::FlowControl::IndirectCall
                | iced_x86::FlowControl::Return
                | iced_x86::FlowControl::Interrupt
                | iced_x86::FlowControl::Exception
        ) {
            break;
        }
        if ins.is_jcc_short_or_near() && ins.near_branch_target() >= end_ip {
            // Don't drag forward post-loop diamonds (e.g. cold `sqrtl` fallback) into the loop.
            break;
        }
    }
    end_ip
}

/// [`build_cfg`] in `s`'s buffers.
#[inline(never)]
pub fn build_cfg_in(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    max_insts: usize,
    cfg: Cfg,
) -> Result<Func, Error> {
    build_cfg_with_in(s, code, pc, max_insts, cfg, &BuildCtx::default())
}

/// [`build_cfg_in`] with external cross-region flag liveness and optional
/// non-contiguous superblock span fetching ([`BuildCtx`]).
#[inline(never)]
pub fn build_cfg_with_in(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    max_insts: usize,
    cfg: Cfg,
    ctx: &BuildCtx<'_>,
) -> Result<Func, Error> {
    let bits = cfg.bitness();
    let want_fetch = ctx.fetch_span.is_some();
    let mut starts = match s.cached_starts.take() {
        Some((c_pc, c_max, c_bits, c_fuel, c_fetch, st))
            if c_pc == pc
                && c_max == max_insts
                && c_bits == bits
                && (c_fetch == want_fetch || st.loops || !st.has_distant_jmp)
                && (!want_fetch || c_fuel == cfg.fuel_poll || st.loops || !st.has_distant_jmp) =>
        {
            if !want_fetch {
                s.extra_len = 0;
            }
            st
        }
        _ => {
            s.extra_len = 0;
            discover_cfg_in(
                &mut s.decoded,
                &mut s.extra_bufs.0,
                &mut s.extra_meta,
                &mut s.extra_len,
                code,
                pc,
                max_insts,
                bits,
                cfg.fuel_poll,
                ctx.fetch_span,
            )
        }
    };
    let stop_ip = starts
        .last_backedge_ip
        .map(|back_end| post_loop_stop_ip(code, pc, back_end, bits, &s.decoded))
        .or_else(|| {
            if starts.loops {
                return None;
            }
            let inner = (starts.used >= max_insts)
                .then(|| inner_loop_header_stop_ip(code, pc, bits, &s.decoded))
                .flatten();
            let mixed = cfg
                .x87_fp_armed
                .then(|| mixed_fp_stop_ip(pc, &s.decoded))
                .flatten();
            match (inner, mixed) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        });
    if let Some(end) = stop_ip {
        // Bound cold post-loop epilogue code past the last back-edge to `pc`
        // so cold `fldt`/outer-loop code never bloats or disqualifies the hot loop.
        starts.truncate_at(end);
        s.extra_len = 0;
    } else if !starts.loops
        && let Some(is_compiled) = ctx.is_compiled
    {
        // Deduplicate non-loop secondary CFG blocks already compiled in L2
        // (never runs when `starts.loops` is true, so in-region loop back-edges
        // are never split or broken).
        starts.prune_compiled(pc, is_compiled);
        if !starts.has_extra_spans() {
            s.extra_len = 0;
        }
    }
    if starts.len() <= 1 && s.extra_len == 0 {
        return build_straight(s, code, pc, max_insts, cfg, starts.loops, stop_ip, ctx);
    }
    build_dag(
        s,
        code,
        pc,
        max_insts,
        cfg,
        starts.as_slice(),
        starts.skipped_cold_slice(),
        starts.loops,
        stop_ip,
        ctx,
    )
}

/// Most guest instructions a region may grow to (`2 × max_insts`) so that a
/// loop whose back-edge to the region start lies just past `max_insts`
/// compiles as an in-region loop (32-bit code needs more instructions for the
/// same loop: 64-bit math in register pairs, spills).
const LOOP_EXTEND_FACTOR: usize = 2;

/// The instruction budget that closes an in-region loop at `pc` when the
/// region would otherwise stop at `max_insts` before its back-edge: the
/// count up to and including the first branch back to `pc`, at most
/// `LOOP_EXTEND_FACTOR × max_insts`. `None` when the region already closes
/// a loop, ends before the cap, or no back-edge is in reach.
pub fn loop_budget(code: &[u8], pc: u64, max_insts: usize, x86: bool) -> Option<usize> {
    let mut dummy = Vec::new();
    let mut extra_bufs = [[0u8; crate::ir::MAX_EXTRA_SPAN_BYTES]; crate::ir::MAX_EXTRA_SPANS];
    let mut extra_meta = [(0u64, 0u16); crate::ir::MAX_EXTRA_SPANS];
    let mut extra_len = 0u8;
    let bits = if x86 { 32 } else { 64 };
    let st = discover_cfg_in(
        &mut dummy,
        &mut extra_bufs,
        &mut extra_meta,
        &mut extra_len,
        code,
        pc,
        max_insts,
        bits,
        false,
        None,
    );
    if st.loops || st.used < max_insts {
        return None;
    }
    let ext = discover_cfg_in(
        &mut dummy,
        &mut extra_bufs,
        &mut extra_meta,
        &mut extra_len,
        code,
        pc,
        max_insts.saturating_mul(LOOP_EXTEND_FACTOR),
        bits,
        false,
        None,
    );
    ext.loop_at.filter(|&k| k > max_insts)
}

/// Like [`loop_budget`], caching `discover_cfg_in`'s result and decoded
/// instructions in `s` so the immediately following [`build_cfg_in`] avoids
/// re-decoding the same bytes.
pub(crate) fn loop_budget_in(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    max_insts: usize,
    x86: bool,
    fuel_poll: bool,
    fetch_span: Option<FetchSpanFn<'_>>,
) -> Option<usize> {
    let bits = if x86 { 32 } else { 64 };
    let has_fetch = fetch_span.is_some();
    s.extra_len = 0;
    let st = discover_cfg_in(
        &mut s.decoded,
        &mut s.extra_bufs.0,
        &mut s.extra_meta,
        &mut s.extra_len,
        code,
        pc,
        max_insts,
        bits,
        fuel_poll,
        fetch_span,
    );
    if st.loops || st.used < max_insts {
        s.cached_starts = Some((pc, max_insts, bits, fuel_poll, has_fetch, st));
        return None;
    }
    let saved_extra_len = s.extra_len;
    let ext = discover_cfg_in(
        &mut s.decoded,
        &mut s.extra_bufs.0,
        &mut s.extra_meta,
        &mut s.extra_len,
        code,
        pc,
        max_insts.saturating_mul(LOOP_EXTEND_FACTOR),
        bits,
        false,
        None,
    );
    if let Some(k) = ext.loop_at.filter(|&k| k > max_insts) {
        s.cached_starts = None;
        s.extra_len = 0;
        return Some(k);
    }
    // No loop found: keep `st` only if no extra spans were overwritten by `ext`.
    if saved_extra_len == 0 {
        s.cached_starts = Some((pc, max_insts, bits, fuel_poll, has_fetch, st));
    } else {
        s.cached_starts = None;
        s.extra_len = 0;
    }
    None
}

/// The sorted set of `(span_id, block_pc)` starts [`discover_cfg_in`] finds
/// (at most [`MAX_CFG_BLOCKS`] regular blocks plus [`MAX_COLD_EXIT_ARMS`] short
/// cold-exit arms), inline so straight traces never allocate.
#[derive(Clone, Copy)]
struct Starts {
    a: [(u8, u64); MAX_STARTS],
    n: usize,
    /// Bit `i` is set iff `a[i]` occupies one of the [`MAX_COLD_EXIT_ARMS`] slots.
    cold_mask: u16,
    /// Cold-exit fallthrough `next_ip`s skipped when block caps were full while
    /// still admitting the hot `target`, so Phase 2 emits `side_exit(!c, next_ip)`
    /// + internal `Jump(target)` instead of falling through into the cold call.
    skipped_cold: [(u8, u64); MAX_COLD_EXIT_ARMS],
    skipped_cold_len: u8,
    /// A scanned branch in Span 0 targets the region start (in-region loop candidate).
    loops: bool,
    /// Instructions scanned when the first such branch was found.
    loop_at: Option<usize>,
    /// `next_ip` of the last branch targeting `pc` (`None` when `!loops`).
    last_backedge_ip: Option<u64>,
    /// Instructions scanned in total.
    used: usize,
    /// Saw an unconditional direct `JMP` outside Span 0's forward window (non-loop).
    has_distant_jmp: bool,
}

impl Starts {
    fn one(pc: u64) -> Starts {
        let mut a = [(0u8, 0u64); MAX_STARTS];
        a[0] = (0, pc);
        Starts {
            a,
            n: 1,
            cold_mask: 0,
            skipped_cold: [(0, 0); MAX_COLD_EXIT_ARMS],
            skipped_cold_len: 0,
            loops: false,
            loop_at: None,
            last_backedge_ip: None,
            used: 0,
            has_distant_jmp: false,
        }
    }

    fn truncate_at(&mut self, stop_ip: u64) {
        let keep = self
            .as_slice()
            .partition_point(|&(s, x)| s == 0 && x < stop_ip)
            .max(1);
        self.n = keep;
        self.cold_mask &= (1u16 << keep) - 1;
    }

    fn drop_extra_spans(&mut self) {
        let keep = self.as_slice().partition_point(|&(s, _)| s == 0).max(1);
        self.n = keep;
        self.cold_mask &= (1u16 << keep) - 1;
    }

    /// Drop secondary starts (`b_pc != pc`) already compiled in the runtime
    /// cache so non-loop regions emit direct links instead of duplicating tails.
    fn prune_compiled(&mut self, pc: u64, is_compiled: IsCompiledFn<'_>) {
        let mut keep = 0usize;
        let mut new_mask = 0u16;
        for i in 0..self.n {
            let (span, b_pc) = self.a[i];
            if (span == 0 && b_pc == pc) || !is_compiled(b_pc) {
                self.a[keep] = (span, b_pc);
                if (self.cold_mask & (1u16 << i)) != 0 {
                    new_mask |= 1u16 << keep;
                }
                keep += 1;
            }
        }
        self.n = keep.max(1);
        self.cold_mask = new_mask;
    }

    fn has_extra_spans(&self) -> bool {
        self.a[..self.n].iter().any(|&(span, _)| span > 0)
    }

    fn as_slice(&self) -> &[(u8, u64)] {
        &self.a[..self.n]
    }

    fn skipped_cold_slice(&self) -> &[(u8, u64)] {
        &self.skipped_cold[..self.skipped_cold_len as usize]
    }

    fn len(&self) -> usize {
        self.n
    }

    fn cold_len(&self) -> usize {
        self.cold_mask.count_ones() as usize
    }

    fn regular_len(&self) -> usize {
        self.n - self.cold_len()
    }

    fn contains(&self, span: u8, x: u64) -> bool {
        self.as_slice().binary_search(&(span, x)).is_ok()
    }

    fn insert_kind(&mut self, span: u8, x: u64, is_cold: bool) {
        if let Err(i) = self.as_slice().binary_search(&(span, x)) {
            self.a.copy_within(i..self.n, i + 1);
            self.a[i] = (span, x);
            let lo_mask = (1u16 << i) - 1;
            let lo = self.cold_mask & lo_mask;
            let hi = (self.cold_mask & !lo_mask) << 1;
            self.cold_mask = lo | hi | (u16::from(is_cold) << i);
            self.n += 1;
        }
    }

    fn insert(&mut self, span: u8, x: u64) {
        self.insert_kind(span, x, false);
    }

    fn insert_cold(&mut self, span: u8, x: u64) {
        self.insert_kind(span, x, true);
    }

    fn record_skipped_cold(&mut self, span: u8, x: u64) {
        let len = self.skipped_cold_len as usize;
        if len < MAX_COLD_EXIT_ARMS && !self.skipped_cold[..len].contains(&(span, x)) {
            self.skipped_cold[len] = (span, x);
            self.skipped_cold_len += 1;
        }
    }

    /// The first start in the same `span` with `pc in [lo, hi)`.
    fn first_in_span(&self, span: u8, lo: u64, hi: u64) -> Option<u64> {
        let s = self.as_slice();
        s.get(s.partition_point(|&e| e < (span, lo)))
            .copied()
            .filter(|&(sp, x)| sp == span && x < hi)
            .map(|(_, x)| x)
    }

    /// The first start `>= min` in `(span_id, block_pc)` order.
    fn first_from(&self, min: (u8, u64)) -> Option<(u8, u64)> {
        let s = self.as_slice();
        s.get(s.partition_point(|&e| e < min)).copied()
    }
}

/// Track unique 4 KiB pages covered by a superblock, enforcing `MAX_SUPERBLOCK_PAGES`.
#[inline]
fn record_page(
    pages: &mut [u64; crate::ir::MAX_SUPERBLOCK_PAGES],
    len: &mut usize,
    page: u64,
) -> bool {
    let page = page & !0xfff;
    for &p in &pages[..*len] {
        if p == page {
            return true;
        }
    }
    if *len >= crate::ir::MAX_SUPERBLOCK_PAGES {
        return false;
    }
    pages[*len] = page;
    *len += 1;
    true
}

#[inline]
fn record_span_pages(
    pages: &mut [u64; crate::ir::MAX_SUPERBLOCK_PAGES],
    len: &mut usize,
    lo: u64,
    hi: u64,
) -> bool {
    if hi <= lo {
        return true;
    }
    let mut p = lo & !0xfff;
    let last = (hi - 1) & !0xfff;
    loop {
        if !record_page(pages, len, p) {
            return false;
        }
        if p == last {
            return true;
        }
        p = p.wrapping_add(0x1000);
    }
}

/// True iff `[next_ip, target)` inside `bytes` (starting at `base_pc`) decodes
/// as `<= 4` straight-line non-branching instructions ending exactly at `target`
/// with `Call | Ud2 | Int3 | Int` (e.g. a Mono GC safepoint or bounds-check throw).
fn is_short_cold_exit_arm(
    bytes: &[u8],
    base_pc: u64,
    next_ip: u64,
    target: u64,
    bitness: u32,
) -> bool {
    if target <= next_ip || next_ip < base_pc || target - next_ip > 40 {
        return false;
    }
    let start = (next_ip - base_pc) as usize;
    let end = (target - base_pc) as usize;
    if end > bytes.len() {
        return false;
    }
    let mut dec = Decoder::with_ip(bitness, &bytes[start..end], next_ip, DecoderOptions::NONE);
    let mut ins = Instruction::default();
    for _ in 0..4 {
        if !dec.can_decode() {
            return false;
        }
        dec.decode_out(&mut ins);
        if ins.is_invalid() {
            return false;
        }
        if matches!(
            ins.mnemonic(),
            Mnemonic::Call | Mnemonic::Ud2 | Mnemonic::Int3 | Mnemonic::Int
        ) {
            return ins.next_ip() == target;
        }
        if ins.flow_control() != iced_x86::FlowControl::Next {
            return false;
        }
    }
    false
}

/// Phase 1: discover reachable forward acyclic CFG block start `(span_id, pc)`s
/// in strictly ascending `(span_id, pc)` order (guaranteed topological / cycle-free),
/// caching decoded valid instructions into `decoded` for Phase 2.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn discover_cfg_in(
    decoded: &mut Vec<(u64, Instruction)>,
    extra_bufs: &mut [[u8; crate::ir::MAX_EXTRA_SPAN_BYTES]; crate::ir::MAX_EXTRA_SPANS],
    extra_meta: &mut [(u64, u16); crate::ir::MAX_EXTRA_SPANS],
    extra_len: &mut u8,
    code: &[u8],
    pc: u64,
    max_insts: usize,
    bitness: u32,
    fuel_poll: bool,
    fetch_span: Option<FetchSpanFn<'_>>,
) -> Starts {
    decoded.clear();
    *extra_len = 0;
    if let Some(fetch) = fetch_span {
        let _ = fetch(pc, &mut []);
    }
    if max_insts <= 1 || code.is_empty() {
        return Starts::one(pc);
    }
    let span0_end = pc.saturating_add(code.len().min(MAX_FORWARD_SPAN as usize) as u64);
    let mut discovered = Starts::one(pc);
    let mut next_min = (0u8, pc);
    let mut budget = 0usize;
    let mut ins = Instruction::default();
    let mut sorted = true;
    let mut pages = [0u64; crate::ir::MAX_SUPERBLOCK_PAGES];
    let mut pages_len = 0usize;
    let _ = record_page(&mut pages, &mut pages_len, pc);

    while let Some((b_span, b_pc)) = discovered.first_from(next_min) {
        next_min = if b_pc == u64::MAX {
            (b_span.saturating_add(1), 0)
        } else {
            (b_span, b_pc + 1)
        };
        if budget >= max_insts {
            break;
        }
        let (s_pc, s_bytes, s_span_end) = if b_span == 0 {
            (pc, code, span0_end)
        } else {
            let idx = (b_span - 1) as usize;
            if idx >= *extra_len as usize {
                continue;
            }
            let (epc, elen) = extra_meta[idx];
            let sl = &extra_bufs[idx][..elen as usize];
            (epc, sl, epc.saturating_add(elen as u64))
        };
        let off = (b_pc - s_pc) as usize;
        if off >= s_bytes.len() {
            continue;
        }
        let s_code_end = s_pc.saturating_add(s_bytes.len() as u64);
        let mut dec = Decoder::with_ip(bitness, &s_bytes[off..], b_pc, DecoderOptions::NONE);
        let mut cur_ip = b_pc;
        while budget < max_insts && dec.can_decode() {
            if cur_ip > b_pc && discovered.contains(b_span, cur_ip) {
                break;
            }
            if b_span == 0 && b_pc > pc && cur_ip >= s_span_end {
                break;
            }
            if b_span == 0 {
                // Ensure Span 0 never runs into a forward extra span.
                let mut hit_extra = false;
                for &(epc, _) in &extra_meta[..*extra_len as usize] {
                    if epc >= pc && cur_ip >= epc {
                        hit_extra = true;
                        break;
                    }
                }
                if hit_extra {
                    break;
                }
            }
            dec.decode_out(&mut ins);
            if ins.is_invalid() {
                break;
            }
            let next_ip = ins.next_ip();
            if next_ip > s_code_end {
                break;
            }
            if b_span == 0 {
                let mut hit_extra = false;
                for &(epc, _) in &extra_meta[..*extra_len as usize] {
                    if epc >= pc && next_ip > epc {
                        hit_extra = true;
                        break;
                    }
                }
                if hit_extra {
                    break;
                }
            } else {
                // Enforce unique-page budget inside extra spans.
                let mut tmp_pages = pages;
                let mut tmp_len = pages_len;
                if !record_span_pages(&mut tmp_pages, &mut tmp_len, cur_ip, next_ip) {
                    break;
                }
                pages = tmp_pages;
                pages_len = tmp_len;
            }
            if b_span == 0 {
                let _ = record_span_pages(&mut pages, &mut pages_len, cur_ip, next_ip);
            }
            if let Some(&(prev_ip, _)) = decoded.last()
                && cur_ip <= prev_ip
            {
                sorted = false;
            }
            decoded.push((cur_ip, ins));
            budget += 1;
            // If this instruction straddles an already-discovered block start,
            // stop here so no instruction PC is ever decoded in two blocks.
            if discovered
                .first_in_span(b_span, cur_ip + 1, next_ip)
                .is_some()
            {
                break;
            }
            let m = ins.mnemonic();
            if b_span == 0
                && matches!(
                    ins.flow_control(),
                    iced_x86::FlowControl::ConditionalBranch
                        | iced_x86::FlowControl::UnconditionalBranch
                )
                && ins.near_branch_target() == pc
            {
                discovered.loops = true;
                discovered.loop_at.get_or_insert(budget);
                discovered.last_backedge_ip = Some(
                    discovered
                        .last_backedge_ip
                        .map_or(next_ip, |prev| prev.max(next_ip)),
                );
                if *extra_len > 0 {
                    *extra_len = 0;
                    discovered.drop_extra_spans();
                }
            }
            if ins.is_jcc_short_or_near() {
                let target = ins.near_branch_target();
                if target >= next_ip
                    && target < s_span_end
                    && next_ip < s_span_end
                    && budget < max_insts
                {
                    let cold_arm = target > next_ip
                        && is_short_cold_exit_arm(s_bytes, s_pc, next_ip, target, bitness);
                    if cold_arm {
                        let need_cold = usize::from(!discovered.contains(b_span, next_ip));
                        let need_reg = usize::from(!discovered.contains(b_span, target));
                        if discovered.cold_len() + need_cold <= MAX_COLD_EXIT_ARMS
                            && discovered.regular_len() + need_reg <= MAX_CFG_BLOCKS
                        {
                            discovered.insert_cold(b_span, next_ip);
                            discovered.insert(b_span, target);
                            break;
                        }
                        if discovered.regular_len() + need_cold + need_reg <= MAX_CFG_BLOCKS {
                            discovered.insert(b_span, next_ip);
                            discovered.insert(b_span, target);
                            break;
                        }
                        // Never fall through into a cold-exit `next_ip` over `target`:
                        // admit `target` alone if a regular slot fits, else stop this block.
                        if discovered.regular_len() + need_reg <= MAX_CFG_BLOCKS {
                            discovered.insert(b_span, target);
                            discovered.record_skipped_cold(b_span, next_ip);
                        }
                        break;
                    }
                    let need = usize::from(!discovered.contains(b_span, next_ip))
                        + usize::from(target != next_ip && !discovered.contains(b_span, target));
                    if discovered.regular_len() + need <= MAX_CFG_BLOCKS {
                        discovered.insert(b_span, next_ip);
                        discovered.insert(b_span, target);
                        break;
                    }
                }
                cur_ip = next_ip;
                continue;
            }
            if m == Mnemonic::Jmp {
                if matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32) {
                    let target = ins.near_branch_target();
                    if target >= next_ip
                        && target < s_span_end
                        && budget < max_insts
                        && (discovered.contains(b_span, target)
                            || discovered.regular_len() < MAX_CFG_BLOCKS)
                    {
                        discovered.insert(b_span, target);
                    } else if target != pc && target.abs_diff(pc) <= crate::ir::MAX_SUPERBLOCK_DIST
                    {
                        discovered.has_distant_jmp = true;
                        if let Some(fetch) = fetch_span
                            && !(fuel_poll && target <= cur_ip)
                            && !discovered.loops
                            && max_insts.saturating_sub(budget) >= 4
                            && discovered.regular_len() < MAX_CFG_BLOCKS
                            && (*extra_len as usize) < crate::ir::MAX_EXTRA_SPANS
                        {
                            // Compute non-overlapping fetch cap strictly disjoint from
                            // Span 0 `[pc, span0_end)` and every prior extra span.
                            let mut cap = crate::ir::MAX_EXTRA_SPAN_BYTES;
                            let mut disjoint = true;
                            if target >= pc && target < span0_end {
                                disjoint = false;
                            } else if target < pc {
                                cap = cap.min((pc - target) as usize);
                            }
                            if disjoint {
                                for &(epc, elen) in &extra_meta[..*extra_len as usize] {
                                    let eend = epc.saturating_add(elen as u64);
                                    if target >= epc && target < eend {
                                        disjoint = false;
                                        break;
                                    }
                                    if target < epc {
                                        cap = cap.min((epc - target) as usize);
                                    }
                                }
                            }
                            let mut tmp_pages = pages;
                            let mut tmp_len = pages_len;
                            if disjoint
                                && cap > 0
                                && record_page(&mut tmp_pages, &mut tmp_len, target)
                            {
                                let idx = *extra_len as usize;
                                let got = fetch(target, &mut extra_bufs[idx][..cap]).min(cap);
                                if got > 0 {
                                    extra_meta[idx] = (target, got as u16);
                                    let new_sid = (idx + 1) as u8;
                                    *extra_len += 1;
                                    pages = tmp_pages;
                                    pages_len = tmp_len;
                                    discovered.insert(new_sid, target);
                                }
                            }
                        }
                    }
                }
                break;
            }
            if matches!(
                m,
                Mnemonic::Call
                    | Mnemonic::Ret
                    | Mnemonic::Retf
                    | Mnemonic::Iretq
                    | Mnemonic::Iretd
                    | Mnemonic::Iret
                    | Mnemonic::Ud2
                    | Mnemonic::Hlt
                    | Mnemonic::Vmcall
                    | Mnemonic::Vmmcall
                    | Mnemonic::Vmlaunch
                    | Mnemonic::Vmresume
                    | Mnemonic::Vmxon
                    | Mnemonic::Vmxoff
                    | Mnemonic::Vmread
                    | Mnemonic::Vmwrite
                    | Mnemonic::Vmptrld
                    | Mnemonic::Vmclear
                    | Mnemonic::Invept
                    | Mnemonic::Invvpid
                    | Mnemonic::Vmrun
                    | Mnemonic::Vmload
                    | Mnemonic::Vmsave
                    | Mnemonic::Stgi
                    | Mnemonic::Clgi
                    | Mnemonic::Skinit
                    | Mnemonic::Invlpga
                    | Mnemonic::Rdmsr
                    | Mnemonic::Wrmsr
                    | Mnemonic::Invd
                    | Mnemonic::Wbinvd
                    | Mnemonic::Xsetbv
                    | Mnemonic::Swapgs
                    | Mnemonic::Int
                    | Mnemonic::Int3
                    | Mnemonic::Int1
                    | Mnemonic::Syscall
                    | Mnemonic::Sysenter
                    | Mnemonic::Xgetbv
                    | Mnemonic::Ldmxcsr
                    | Mnemonic::Vldmxcsr
                    | Mnemonic::Fxrstor
                    | Mnemonic::Fxrstor64
                    | Mnemonic::Xsave
                    | Mnemonic::Xsave64
                    | Mnemonic::Xsaveopt
                    | Mnemonic::Xsaveopt64
                    | Mnemonic::Xrstor
                    | Mnemonic::Xrstor64
                    | Mnemonic::Frstor
            ) || (ins.is_string_instruction()
                && (ins.has_rep_prefix() || ins.has_repne_prefix()))
            {
                break;
            }
            cur_ip = next_ip;
        }
    }
    if !sorted {
        decoded.sort_unstable_by_key(|&(ip, _)| ip);
        decoded.dedup_by_key(|e| e.0);
    }
    discovered.used = budget;
    discovered
}

/// True when `ins` is a RIP-relative store or read-modify-write whose effective
/// address lies within `[region_pc, ins.next_ip() + 64)` — the inline
/// self-modifying / self-decrypting stub pattern (`xor dword [rip+0], imm32`,
/// `add dword [rip-14], imm32`, etc.). Ending the region immediately after such
/// a store guarantees the following instructions are always re-fetched after
/// the store executes, even on writable or `Checked` pages.
fn rip_rel_self_modifies_ahead(ins: &Instruction, region_pc: u64) -> bool {
    if ins.memory_base() != Register::RIP {
        return false;
    }
    if ins.op0_kind() != OpKind::Memory
        && !(ins.op_count() >= 2
            && ins.op1_kind() == OpKind::Memory
            && ins.mnemonic() == Mnemonic::Xchg)
    {
        return false;
    }
    if matches!(
        ins.mnemonic(),
        Mnemonic::Cmp
            | Mnemonic::Test
            | Mnemonic::Bt
            | Mnemonic::Lea
            | Mnemonic::Jmp
            | Mnemonic::Call
            | Mnemonic::Push
            | Mnemonic::Prefetch
            | Mnemonic::Prefetchw
            | Mnemonic::Prefetchwt1
            | Mnemonic::Prefetchnta
            | Mnemonic::Prefetcht0
            | Mnemonic::Prefetcht1
            | Mnemonic::Prefetcht2
            | Mnemonic::Clflush
            | Mnemonic::Clflushopt
            | Mnemonic::Clwb
            | Mnemonic::Cldemote
            | Mnemonic::Ldmxcsr
            | Mnemonic::Vldmxcsr
            | Mnemonic::Fxrstor
            | Mnemonic::Fxrstor64
            | Mnemonic::Xrstor
            | Mnemonic::Xrstor64
            | Mnemonic::Fld
            | Mnemonic::Fild
            | Mnemonic::Fcom
            | Mnemonic::Fcomp
            | Mnemonic::Ficom
            | Mnemonic::Ficomp
            | Mnemonic::Fadd
            | Mnemonic::Fsub
            | Mnemonic::Fsubr
            | Mnemonic::Fmul
            | Mnemonic::Fdiv
            | Mnemonic::Fdivr
            | Mnemonic::Fiadd
            | Mnemonic::Fisub
            | Mnemonic::Fisubr
            | Mnemonic::Fimul
            | Mnemonic::Fidiv
            | Mnemonic::Fidivr
            | Mnemonic::Fldcw
            | Mnemonic::Fldenv
            | Mnemonic::Frstor
    ) {
        return false;
    }
    let ea = ins.memory_displacement64();
    let next = ins.next_ip();
    ea >= region_pc && ea < next.saturating_add(64)
}

/// Fast path for straight-line traces (no internal forward branches).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_straight(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    max_insts: usize,
    cfg: Cfg,
    loops: bool,
    stop_ip: Option<u64>,
    ctx: &BuildCtx<'_>,
) -> Result<Func, Error> {
    let mut t = s.tr(pc);
    t.set_cfg(cfg);
    t.linux_syscall = s.linux_syscall;
    t.x87_loop_candidate = loops;
    t.x87_loop = loops && !s.x87_cache_loops;
    let code_end = pc.saturating_add(code.len() as u64);
    let mut dec = Decoder::with_ip(cfg.bitness(), code, pc, DecoderOptions::NONE);
    let mut dec_ip = pc;
    let mut cache_cur = 0usize;
    let mut ins = Instruction::default();
    let mut n = 0;
    let mut next = pc;
    loop {
        if n >= max_insts
            || next >= code_end
            || stop_ip.is_some_and(|e| next >= e)
            || (!loops
                && n >= MIN_TAIL_DEDUP_INSTS
                && next != pc
                && ctx.is_compiled.is_some_and(|f| f(next)))
        {
            t.exit(ExitKind::Direct {
                target: next,
                backedge: false,
            });
            break;
        }
        if let Some(cached) = s.cached_inst(next, &mut cache_cur) {
            ins = cached;
        } else {
            if dec_ip != next {
                let off = (next - pc) as usize;
                dec = Decoder::with_ip(cfg.bitness(), &code[off..], next, DecoderOptions::NONE);
            }
            dec.decode_out(&mut ins);
            dec_ip = ins.next_ip();
            if ins.is_invalid() {
                if dec.last_error() == DecoderError::NoMoreBytes {
                    if n == 0 {
                        return Err(Error::Truncated { pc: next });
                    }
                    t.exit(ExitKind::Direct {
                        target: next,
                        backedge: false,
                    });
                } else if n == 0 {
                    t.exit(ExitKind::Trap {
                        kind: TrapKind::InvalidOpcode,
                        pc: next,
                    });
                    next = ins.next_ip();
                    n += 1;
                } else {
                    // Defer non-first `#UD` to a direct exit so a preceding
                    // self-modifying store decrypts `next` before it is decoded
                    // and `guest_len` never covers stale encrypted bytes.
                    t.exit(ExitKind::Direct {
                        target: next,
                        backedge: false,
                    });
                }
                break;
            }
        }
        let cp = t.checkpoint();
        let arena = t.f.insts.len();
        t.f.push(t.cur, Op::GuestPc(ins.ip()), Ty::Unit);
        match t.inst(&ins) {
            Ok(flow) => {
                t.record_snapshots(&cp, arena, ins.ip());
                n += 1;
                next = ins.next_ip();
                if flow == Flow::End {
                    break;
                }
                if flow == Flow::Next && rip_rel_self_modifies_ahead(&ins, pc) {
                    t.exit(ExitKind::Direct {
                        target: next,
                        backedge: false,
                    });
                    break;
                }
            }
            Err(Error::Unsupported { .. }) if n > 0 => {
                t.rollback(cp);
                t.exit(ExitKind::Direct {
                    target: ins.ip(),
                    backedge: false,
                });
                break;
            }
            Err(e) => return Err(e),
        }
    }
    t.f.guest_len = next - pc;
    t.f.guest_insts = n;
    t.f.entry_flags_live =
        compute_entry_flags_live(&t.f, &mut s.entry_flag_demand, &mut s.entry_flag_preds);
    kill_dead_exit_flags(
        &mut t.f,
        code,
        pc,
        &s.decoded,
        &s.extra_bufs.0,
        &s.extra_meta[..0],
        cfg.bitness(),
        cfg.avx,
        ctx.target_flags,
    );
    Ok(s.finish(t))
}

#[derive(Clone, Copy)]
struct BlockState {
    regs: [Option<Value>; 16],
    xmm: [Option<Value>; 16],
    ymm_hi: [Option<Value>; 16],
    seg_sel: [Option<Value>; 6],
    flags: Option<Value>,
}

enum EdgeSource {
    Br(Block),
    BrIf { block: Block, is_then: bool },
}

struct IncomingEdge {
    src: EdgeSource,
    state: BlockState,
    /// The x87 cache on this edge (carried across internal blocks unflushed).
    x87: x87::X87Cache,
}

/// Queue edge `src` with `t`'s current state (out of line: keeps the x87
/// cache copies out of `build_dag`'s frame, which must stay under a page).
#[inline(never)]
fn push_edge(list: &mut Vec<IncomingEdge>, src: EdgeSource, t: &Tr) {
    list.push(IncomingEdge {
        src,
        state: t.capture_state(),
        x87: t.x87.clone(),
    });
}

/// Phase 2: translate discovered forward CFG blocks in ascending `(span_id, pc)`
/// order, constructing real SSA block parameters at merge blocks and splitting
/// critical edges so every edge `u -> v` satisfies `u.0 < v.0`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_dag(
    s: &mut Scratch,
    code: &[u8],
    pc: u64,
    max_insts: usize,
    cfg: Cfg,
    starts: &[(u8, u64)],
    skipped_cold: &[(u8, u64)],
    loops: bool,
    stop_ip: Option<u64>,
    ctx: &BuildCtx<'_>,
) -> Result<Func, Error> {
    let extra_len = s.extra_len as usize;
    let mut min_fwd_extra = u64::MAX;
    for &(epc, _) in &s.extra_meta[..extra_len] {
        if epc >= pc {
            min_fwd_extra = min_fwd_extra.min(epc);
        }
    }
    let span0_end = pc
        .saturating_add(code.len().min(MAX_FORWARD_SPAN as usize) as u64)
        .min(stop_ip.unwrap_or(u64::MAX))
        .min(min_fwd_extra);
    let span0_code_end = pc.saturating_add(code.len() as u64).min(min_fwd_extra);
    let mut t = s.tr(pc);
    t.set_cfg(cfg);
    t.linux_syscall = s.linux_syscall;
    t.x87_loop_candidate = loops;
    t.x87_loop = loops && !s.x87_cache_loops;
    t.internal_targets.extend_from_slice(starts);
    t.skipped_cold_len = skipped_cold.len().min(MAX_COLD_EXIT_ARMS) as u8;
    t.skipped_cold[..t.skipped_cold_len as usize]
        .copy_from_slice(&skipped_cold[..t.skipped_cold_len as usize]);

    let mut incoming = core::mem::take(&mut s.dag_incoming);
    if incoming.len() < starts.len() {
        incoming.resize_with(starts.len(), Vec::new);
    }
    for row in &mut incoming[..starts.len()] {
        row.clear();
    }
    let mut preds = core::mem::take(&mut s.dag_preds);
    preds.clear();
    let mut caches = core::mem::take(&mut s.dag_caches);
    caches.clear();
    let mut edge_blocks = core::mem::take(&mut s.dag_edge_blocks);
    edge_blocks.clear();
    let mut ins = Instruction::default();
    let mut cache_cur = 0usize;
    let mut n = 0usize;
    let mut max_next_ip = [0u64; 1 + crate::ir::MAX_EXTRA_SPANS];
    max_next_ip[0] = pc;
    for i in 0..extra_len {
        max_next_ip[i + 1] = s.extra_meta[i].0;
    }

    for (k, &(b_span, b_pc)) in starts.iter().enumerate() {
        t.cur_span = b_span;
        if k > 0 {
            if incoming[k].is_empty() {
                // Unreachable because predecessors exited early (e.g. Unsupported/Call/Trap).
                continue;
            }
            if incoming[k].len() == 1 {
                let edge = incoming[k].pop().unwrap();
                let b_ir = t.f.new_block();
                match edge.src {
                    EdgeSource::Br(from) => {
                        t.f.blocks[from.0 as usize].term = Some(Term::Br(b_ir, Vec::new()));
                    }
                    EdgeSource::BrIf { block, is_then } => {
                        if let Some(Term::BrIf { then, els, .. }) =
                            &mut t.f.blocks[block.0 as usize].term
                        {
                            if is_then {
                                *then = b_ir;
                            } else {
                                *els = b_ir;
                            }
                        }
                    }
                }
                t.cur = b_ir;
                t.restore_state(edge.state);
                t.x87 = edge.x87;
            } else {
                // Merge block: split any critical BrIf edges BEFORE allocating
                // `merge_ir` so every edge `u -> v` strictly keeps `u.0 < v.0`.
                preds.clear();
                caches.clear();
                for edge in incoming[k].drain(..) {
                    caches.push(edge.x87);
                    match edge.src {
                        EdgeSource::Br(from) => preds.push((from, edge.state)),
                        EdgeSource::BrIf { block, is_then } => {
                            let split = t.f.new_block();
                            if let Some(Term::BrIf { then, els, .. }) =
                                &mut t.f.blocks[block.0 as usize].term
                            {
                                if is_then {
                                    *then = split;
                                } else {
                                    *els = split;
                                }
                            }
                            preds.push((split, edge.state));
                        }
                    }
                }
                let merge_ir = t.f.new_block();
                let mut edge_args: Vec<Vec<Value>> = (0..preds.len()).map(|_| Vec::new()).collect();
                let mut merged = BlockState {
                    regs: [None; 16],
                    xmm: [None; 16],
                    ymm_hi: [None; 16],
                    seg_sel: [None; 6],
                    flags: None,
                };
                for r in 0..16 {
                    let first = preds[0].1.regs[r];
                    if preds[1..].iter().all(|(_, s)| s.regs[r] == first) {
                        merged.regs[r] = first;
                    } else {
                        let p = t.f.add_param(merge_ir, Ty::I64);
                        for (pi, (_, s)) in preds.iter().enumerate() {
                            let arg = s.regs[r].unwrap_or_else(|| t.reg_entry(r));
                            edge_args[pi].push(arg);
                        }
                        merged.regs[r] = Some(p);
                    }
                }
                for x in 0..16 {
                    let first = preds[0].1.xmm[x];
                    if preds[1..].iter().all(|(_, s)| s.xmm[x] == first) {
                        merged.xmm[x] = first;
                    } else {
                        let p = t.f.add_param(merge_ir, Ty::V128);
                        for (pi, (_, s)) in preds.iter().enumerate() {
                            let arg = s.xmm[x].unwrap_or_else(|| t.xmm_entry(x));
                            edge_args[pi].push(arg);
                        }
                        merged.xmm[x] = Some(p);
                    }
                }
                for y in 0..16 {
                    let first = preds[0].1.ymm_hi[y];
                    if preds[1..].iter().all(|(_, s)| s.ymm_hi[y] == first) {
                        merged.ymm_hi[y] = first;
                    } else {
                        let p = t.f.add_param(merge_ir, Ty::V128);
                        for (pi, (_, s)) in preds.iter().enumerate() {
                            let arg = s.ymm_hi[y].unwrap_or_else(|| t.ymm_hi_entry(y));
                            edge_args[pi].push(arg);
                        }
                        merged.ymm_hi[y] = Some(p);
                    }
                }
                for s in 0..6 {
                    let first = preds[0].1.seg_sel[s];
                    if preds[1..].iter().all(|(_, st)| st.seg_sel[s] == first) {
                        merged.seg_sel[s] = first;
                    } else {
                        let p = t.f.add_param(merge_ir, Ty::I16);
                        for (pi, (_, st)) in preds.iter().enumerate() {
                            let arg = st.seg_sel[s].unwrap_or_else(|| {
                                t.entry(Op::Const(u64::from(t.default_seg_sel(s))), Ty::I16)
                            });
                            edge_args[pi].push(arg);
                        }
                        merged.seg_sel[s] = Some(p);
                    }
                }
                let first_fl = preds[0].1.flags;
                if preds[1..].iter().all(|(_, s)| s.flags == first_fl) {
                    merged.flags = first_fl;
                } else {
                    let p = t.f.add_param(merge_ir, Ty::Flags);
                    for (pi, (_, s)) in preds.iter().enumerate() {
                        let arg = s.flags.unwrap_or_else(|| t.flags_entry());
                        edge_args[pi].push(arg);
                    }
                    merged.flags = Some(p);
                }
                edge_blocks.clear();
                edge_blocks.extend(preds.iter().map(|&(b, _)| b));
                let x87 = t.x87_merge(merge_ir, &edge_blocks, &mut caches, &mut edge_args);
                for ((from, _), args) in preds.drain(..).zip(edge_args) {
                    t.f.blocks[from.0 as usize].term = Some(Term::Br(merge_ir, args));
                }
                t.cur = merge_ir;
                t.restore_state(merged);
                t.x87 = x87;
            }
        }

        let (s_pc, s_bytes, s_span_end, s_code_end) = if b_span == 0 {
            (pc, code, span0_end, span0_code_end)
        } else {
            let idx = (b_span - 1) as usize;
            let (epc, elen) = s.extra_meta[idx];
            let sl = &s.extra_bufs.0[idx][..elen as usize];
            let end = epc.saturating_add(elen as u64);
            (epc, sl, end, end)
        };
        let off = (b_pc - s_pc) as usize;
        if off >= s_bytes.len() || n >= max_insts || (b_span == 0 && k > 0 && b_pc >= s_span_end) {
            t.exit(ExitKind::Direct {
                target: b_pc,
                backedge: false,
            });
            continue;
        }
        let mut dec: Option<(Decoder<'_>, u64)> = None;
        let mut cur_ip = b_pc;
        let next_start = starts
            .get(k + 1)
            .and_then(|&(ns_span, ns_pc)| (ns_span == b_span).then_some(ns_pc));

        loop {
            if cur_ip > b_pc
                && let Ok(ti) = starts.binary_search(&(b_span, cur_ip))
            {
                t.x87_edge();
                push_edge(&mut incoming[ti], EdgeSource::Br(t.cur), &t);
                break;
            }
            if n >= max_insts
                || cur_ip >= s_code_end
                || (b_span == 0 && k > 0 && cur_ip >= s_span_end)
                || (b_span == 0 && stop_ip.is_some_and(|e| cur_ip >= e))
                || (!loops
                    && n >= MIN_TAIL_DEDUP_INSTS
                    && cur_ip != pc
                    && ctx.is_compiled.is_some_and(|f| f(cur_ip)))
            {
                t.exit(ExitKind::Direct {
                    target: cur_ip,
                    backedge: false,
                });
                break;
            }
            if let Some(cached) = s.cached_inst(cur_ip, &mut cache_cur) {
                ins = cached;
            } else {
                let (d, ip) = match &mut dec {
                    Some((d, ip)) if *ip == cur_ip => (d, ip),
                    slot => {
                        let o = (cur_ip - s_pc) as usize;
                        let (d, ip) = slot.insert((
                            Decoder::with_ip(
                                cfg.bitness(),
                                &s_bytes[o..],
                                cur_ip,
                                DecoderOptions::NONE,
                            ),
                            cur_ip,
                        ));
                        (d, ip)
                    }
                };
                d.decode_out(&mut ins);
                *ip = ins.next_ip();
                if ins.is_invalid() {
                    if d.last_error() == DecoderError::NoMoreBytes {
                        if n == 0 {
                            return Err(Error::Truncated { pc: cur_ip });
                        }
                        t.exit(ExitKind::Direct {
                            target: cur_ip,
                            backedge: false,
                        });
                    } else if n == 0 {
                        t.exit(ExitKind::Trap {
                            kind: TrapKind::InvalidOpcode,
                            pc: cur_ip,
                        });
                        max_next_ip[b_span as usize] =
                            max_next_ip[b_span as usize].max(ins.next_ip());
                        n += 1;
                    } else {
                        // Defer non-first #UD traps to a direct exit so cold or
                        // self-encrypted invalid bytes never expand `guest_len`
                        // or execute unless reached.
                        t.exit(ExitKind::Direct {
                            target: cur_ip,
                            backedge: false,
                        });
                    }
                    break;
                }
            }
            let next_ip = ins.next_ip();
            if next_ip > s_code_end {
                if n == 0 {
                    return Err(Error::Truncated { pc: cur_ip });
                }
                t.exit(ExitKind::Direct {
                    target: cur_ip,
                    backedge: false,
                });
                break;
            }
            let straddles = next_start.is_some_and(|ns| cur_ip < ns && ns < next_ip);
            t.allow_internal_branch = !straddles && n + 1 < max_insts;
            let cp = t.checkpoint();
            let arena = t.f.insts.len();
            t.f.push(t.cur, Op::GuestPc(ins.ip()), Ty::Unit);
            match t.inst(&ins) {
                Ok(flow) => {
                    t.record_snapshots(&cp, arena, ins.ip());
                    n += 1;
                    max_next_ip[b_span as usize] = max_next_ip[b_span as usize].max(next_ip);
                    match flow {
                        Flow::Next => {
                            if straddles || rip_rel_self_modifies_ahead(&ins, pc) {
                                t.exit(ExitKind::Direct {
                                    target: next_ip,
                                    backedge: false,
                                });
                                break;
                            }
                            cur_ip = next_ip;
                        }
                        Flow::End => break,
                        Flow::Jump { target } => {
                            t.x87_edge();
                            let ti = if target >= next_ip
                                && let Ok(i) = starts.binary_search(&(b_span, target))
                            {
                                i
                            } else {
                                starts
                                    .iter()
                                    .position(|&(sp, p)| sp > b_span && p == target)
                                    .unwrap()
                            };
                            push_edge(&mut incoming[ti], EdgeSource::Br(t.cur), &t);
                            break;
                        }
                        Flow::Branch { cond, target } => {
                            t.x87_edge();
                            let ti = starts.binary_search(&(b_span, target)).unwrap();
                            let fi = starts.binary_search(&(b_span, next_ip)).unwrap();
                            if ti == fi {
                                push_edge(&mut incoming[fi], EdgeSource::Br(t.cur), &t);
                            } else {
                                let cur = t.cur;
                                t.f.blocks[cur.0 as usize].term = Some(Term::BrIf {
                                    cond,
                                    then: Block(0),
                                    els: Block(0),
                                });
                                push_edge(
                                    &mut incoming[ti],
                                    EdgeSource::BrIf {
                                        block: cur,
                                        is_then: true,
                                    },
                                    &t,
                                );
                                push_edge(
                                    &mut incoming[fi],
                                    EdgeSource::BrIf {
                                        block: cur,
                                        is_then: false,
                                    },
                                    &t,
                                );
                            }
                            break;
                        }
                    }
                }
                Err(Error::Unsupported { .. }) if n > 0 => {
                    t.rollback(cp);
                    t.exit(ExitKind::Direct {
                        target: ins.ip(),
                        backedge: false,
                    });
                    break;
                }
                Err(e) => return Err(e),
            }
        }
    }

    t.f.guest_len = max_next_ip[0] - pc;
    t.f.guest_insts = n;
    for i in 0..extra_len {
        let epc = s.extra_meta[i].0;
        let elen = max_next_ip[i + 1].saturating_sub(epc);
        if elen > 0 {
            t.f.extra_spans.push(epc, elen as u16);
        }
    }
    t.f.entry_flags_live =
        compute_entry_flags_live(&t.f, &mut s.entry_flag_demand, &mut s.entry_flag_preds);
    kill_dead_exit_flags(
        &mut t.f,
        code,
        pc,
        &s.decoded,
        &s.extra_bufs.0,
        &s.extra_meta[..extra_len],
        cfg.bitness(),
        cfg.avx,
        ctx.target_flags,
    );
    for row in &mut incoming[..starts.len()] {
        row.clear();
    }
    preds.clear();
    caches.clear();
    edge_blocks.clear();
    s.dag_incoming = incoming;
    s.dag_preds = preds;
    s.dag_caches = caches;
    s.dag_edge_blocks = edge_blocks;
    Ok(s.finish(t))
}

/// 1-hop local status-flag liveness at region entry (6-bit [`FlagSet`] mask).
/// Computed BEFORE any external `target_flags` exit pruning so every exit and
/// every fault snapshot conservatively demands `FlagSet::ALL`: result depends
/// solely on this region's own guest bytes and options (100% cache-pure, zero
/// cross-region cycles, fault-before-overwrite exact).
#[inline(never)]
fn compute_entry_flags_live(
    f: &Func,
    demand: &mut Vec<FlagSet>,
    br_preds: &mut Vec<Vec<usize>>,
) -> u8 {
    let Some(entry_gf) = f
        .blocks
        .first()
        .and_then(|b| b.insts.iter().copied().find(|&v| f.op(v) == Op::GetFlags))
    else {
        return 0;
    };
    let n = f.insts.len();
    let nb = f.blocks.len();
    demand.clear();
    demand.resize(n, FlagSet(0));
    if br_preds.len() < nb {
        br_preds.resize_with(nb, Vec::new);
    }
    for row in &mut br_preds[..nb] {
        row.clear();
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        if let Some(Term::Br(t, _)) = &b.term {
            br_preds[t.0 as usize].push(bi);
        }
    }
    for (_, snap) in &f.snapshots {
        if let Some(fl) = snap.flags {
            demand[fl.0 as usize] = FlagSet::ALL;
        }
    }
    for (bi, b) in f.blocks.iter().enumerate().rev() {
        if let Some(Term::Exit { state, .. }) = &b.term
            && let Some(fl) = state.flags
        {
            demand[fl.0 as usize] = FlagSet::ALL;
        }
        for &v in b.insts.iter().rev() {
            match f.op(v) {
                Op::FlagsBits(fl) => {
                    demand[fl.0 as usize] = FlagSet::ALL;
                }
                Op::Cond(fl, cc) => {
                    demand[fl.0 as usize] = demand[fl.0 as usize].union(cc.reads());
                }
                Op::FlagsMerge { mask, new, old } => {
                    let d = demand[v.0 as usize];
                    demand[new.0 as usize] = demand[new.0 as usize].union(FlagSet(d.0 & mask.0));
                    demand[old.0 as usize] = demand[old.0 as usize].union(FlagSet(d.0 & !mask.0));
                }
                Op::FlagsSel { new, old, .. } => {
                    let d = demand[v.0 as usize];
                    demand[new.0 as usize] = demand[new.0 as usize].union(d);
                    demand[old.0 as usize] = demand[old.0 as usize].union(d);
                }
                _ => {}
            }
        }
        for (pi, &p) in b.params.iter().enumerate() {
            if f.ty(p) != Ty::Flags {
                continue;
            }
            let d = demand[p.0 as usize];
            for &pred in &br_preds[bi] {
                if let Some(Term::Br(_, args)) = &f.blocks[pred].term {
                    let arg = args[pi];
                    demand[arg.0 as usize] = demand[arg.0 as usize].union(d);
                }
            }
        }
    }
    demand[entry_gf.0 as usize].0 & FlagSet::ALL.0
}

/// Narrow `state.flags` / `state.flags_live` on direct exits (`Direct` and
/// `CallDirect`) using:
/// 1. Intra-region SMC-safe lookahead within `[region_pc, region_pc + guest_len)`
///    (and active extra spans).
/// 2. External cross-region `target_flags(target)` callback for out-of-region
///    targets, recording narrowed targets in `f.flag_dep_targets`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn kill_dead_exit_flags(
    f: &mut Func,
    code: &[u8],
    region_pc: u64,
    decoded: &[(u64, Instruction)],
    extra_bufs: &[[u8; crate::ir::MAX_EXTRA_SPAN_BYTES]; crate::ir::MAX_EXTRA_SPANS],
    extra_meta: &[(u64, u16)],
    bitness: u32,
    avx: bool,
    target_flags: &dyn Fn(u64) -> FlagSet,
) {
    let guest_len = f.guest_len;
    let extra_spans = f.extra_spans;
    for b in &mut f.blocks {
        let Some(Term::Exit { kind, state }) = &mut b.term else {
            continue;
        };
        if state.flags.is_none() {
            continue;
        }
        let target = match *kind {
            ExitKind::Direct { target, .. } | ExitKind::CallDirect { target, .. } => target,
            _ => continue,
        };
        let in_span0 = target >= region_pc && (target - region_pc) < guest_len;
        let in_extra = extra_spans
            .as_slice()
            .iter()
            .find(|&&(epc, elen)| target >= epc && (target - epc) < u64::from(elen));
        let (live, used_external) = if in_span0 {
            (
                target_live_flags(code, region_pc, guest_len, target, bitness, avx, decoded),
                false,
            )
        } else if let Some(&(epc, elen)) = in_extra {
            if let Some(idx) = extra_meta.iter().position(|&(p, _)| p == epc) {
                (
                    target_live_flags(
                        &extra_bufs[idx][..extra_meta[idx].1 as usize],
                        epc,
                        u64::from(elen),
                        target,
                        bitness,
                        avx,
                        &[],
                    ),
                    false,
                )
            } else {
                (FlagSet::ALL, false)
            }
        } else {
            let ext = FlagSet(target_flags(target).0 & FlagSet::ALL.0);
            (ext, ext != FlagSet::ALL)
        };
        if live.0 == 0 {
            state.flags = None;
            state.flags_live = FlagSet(0);
        } else {
            state.flags_live = live;
        }
        if used_external && !f.flag_dep_targets.iter().any(|&(p, _)| p == target) {
            f.flag_dep_targets.push((target, live.0));
        }
    }
}

/// Conservative 1-hop status-flag liveness on raw guest bytes at `pc` (cold-target lookahead).
/// Returns `FlagSet::ALL` on any ambiguity, memory access before overwrite, or branch/invalid op.
pub fn quick_entry_flags_live(code: &[u8], pc: u64, bitness: u32, avx: bool) -> FlagSet {
    target_live_flags(code, pc, code.len() as u64, pc, bitness, avx, &[])
}

fn target_live_flags(
    code: &[u8],
    region_pc: u64,
    guest_len: u64,
    mut target: u64,
    bitness: u32,
    avx: bool,
    decoded: &[(u64, Instruction)],
) -> FlagSet {
    let limit = (guest_len as usize).min(code.len());
    if target < region_pc || (target - region_pc) as usize >= limit {
        return FlagSet::ALL;
    }
    let limit_ip = region_pc + limit as u64;
    let mut off = (target - region_pc) as usize;
    let mut d_idx = if decoded.is_empty() {
        0
    } else {
        decoded.partition_point(|&(ip, _)| ip < target)
    };
    let mut dec_opt: Option<Decoder<'_>> = None;
    let mut ins = Instruction::default();
    let mut killed = FlagSet(0);
    let mut read = FlagSet(0);
    let mut jumps = 0u8;
    for _ in 0..FLAG_LOOKAHEAD_INSTS {
        if target >= limit_ip {
            break;
        }
        if let Some(&(ip, cached)) = decoded.get(d_idx)
            && ip == target
            && cached.next_ip() <= limit_ip
        {
            ins = cached;
            d_idx += 1;
        } else {
            let dec = dec_opt.get_or_insert_with(|| {
                Decoder::with_ip(bitness, &code[off..limit], target, DecoderOptions::NONE)
            });
            if !dec.can_decode() {
                break;
            }
            dec.decode_out(&mut ins);
        }
        target = ins.next_ip();
        off = (target - region_pc) as usize;
        if ins.is_invalid() || ins.has_lock_prefix() {
            break;
        }
        let m = ins.mnemonic();
        // Follow unconditional direct jumps inside the same region bytes.
        if m == Mnemonic::Jmp
            && ins.op_count() == 1
            && matches!(
                ins.op0_kind(),
                OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
            )
            && jumps < 2
        {
            let dst = ins.near_branch_target();
            if dst >= region_pc && (dst - region_pc) as usize <= limit {
                target = dst;
                off = (target - region_pc) as usize;
                d_idx = if decoded.is_empty() {
                    0
                } else {
                    decoded.partition_point(|&(ip, _)| ip < target)
                };
                dec_opt = None;
                jumps += 1;
                continue;
            }
            break;
        }
        // LEA has OpKind::Memory on op1 without accessing memory; every other
        // instruction with a memory operand can fault (I3) and stops lookahead.
        if m == Mnemonic::Lea {
            if ins.op_count() == 2
                && ins.op0_kind() == OpKind::Register
                && ins.op0_register().is_gpr()
            {
                continue;
            }
            break;
        }
        if (0..ins.op_count()).any(|k| ins.op_kind(k) == OpKind::Memory) {
            break;
        }
        let gpr0 = ins.op_count() >= 1
            && ins.op0_kind() == OpKind::Register
            && ins.op0_register().is_gpr();
        let gpr1 = ins.op_count() >= 2
            && ins.op1_kind() == OpKind::Register
            && ins.op1_register().is_gpr();
        let gpr_or_imm1 = ins.op_count() == 2
            && match ins.op1_kind() {
                OpKind::Register => ins.op1_register().is_gpr(),
                OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64 => true,
                _ => false,
            };
        let vec0 = ins.op_count() >= 1
            && ins.op0_kind() == OpKind::Register
            && (ins.op0_register().is_xmm() || ins.op0_register().is_ymm());
        let vec1 = ins.op_count() >= 2
            && ins.op1_kind() == OpKind::Register
            && (ins.op1_register().is_xmm() || ins.op1_register().is_ymm());
        let vec2_ok = ins.op_count() == 2
            || (ins.op_count() == 3
                && ins.op2_kind() == OpKind::Register
                && (ins.op2_register().is_xmm() || ins.op2_register().is_ymm()));

        if let Some(cc) = cc_of(ins.condition_code()) {
            // Reg-only `setcc`/`cmovcc` reads `cc` without faulting or changing flags.
            let is_reg_cc = (ins.op_count() == 1 && gpr0) || (ins.op_count() == 2 && gpr0 && gpr1);
            if is_reg_cc && !matches!(ins.flow_control(), iced_x86::FlowControl::ConditionalBranch)
            {
                read = read.union(cc.reads().minus(killed));
                continue;
            }
            break;
        }

        match m {
            // Overwrite all 6 status flags (CF/PF/AF/ZF/SF/OF) without reading any
            // flag or faulting. (Logic ops leave AF SDM-undefined, matching Armor.)
            Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::Cmp
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Test
                if gpr0 && gpr_or_imm1 =>
            {
                return read;
            }
            Mnemonic::Neg if ins.op_count() == 1 && gpr0 => {
                return read;
            }
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar
                if gpr0 && ins.op_count() == 2 && ins.op1_kind() == OpKind::Immediate8 =>
            {
                let mask = if ins.op0_register().size() == 8 {
                    63u8
                } else {
                    31u8
                };
                let cnt = ins.immediate8() & mask;
                if cnt == 1 {
                    return read;
                }
                if cnt > 1 {
                    killed = killed.union(FlagSet(
                        FlagSet::CF.0 | FlagSet::PF.0 | FlagSet::ZF.0 | FlagSet::SF.0,
                    ));
                    if killed == FlagSet::ALL {
                        return read;
                    }
                }
            }
            Mnemonic::Imul
                if gpr0
                    && ((ins.op_count() == 2 && gpr1)
                        || (ins.op_count() == 3
                            && gpr1
                            && matches!(
                                ins.op2_kind(),
                                OpKind::Immediate8
                                    | OpKind::Immediate16
                                    | OpKind::Immediate32
                                    | OpKind::Immediate8to16
                                    | OpKind::Immediate8to32
                                    | OpKind::Immediate8to64
                                    | OpKind::Immediate32to64
                            ))) =>
            {
                killed = killed.union(FlagSet(FlagSet::CF.0 | FlagSet::OF.0));
                if killed == FlagSet::ALL {
                    return read;
                }
            }
            Mnemonic::Adc | Mnemonic::Sbb if gpr0 && gpr_or_imm1 => {
                return read.union(FlagSet::CF.minus(killed));
            }
            // INC/DEC overwrite PF/AF/ZF/SF/OF without reading any flag or faulting.
            Mnemonic::Inc | Mnemonic::Dec if ins.op_count() == 1 && gpr0 => {
                killed = killed.union(FlagSet::ALL.minus(FlagSet::CF));
                if killed == FlagSet::ALL {
                    return read;
                }
            }
            // CLC/STC overwrite CF without reading any flag or faulting.
            Mnemonic::Clc | Mnemonic::Stc => {
                killed = killed.union(FlagSet::CF);
                if killed == FlagSet::ALL {
                    return read;
                }
            }
            Mnemonic::Cmc => {
                read = read.union(FlagSet::CF.minus(killed));
                killed = killed.union(FlagSet::CF);
                if killed == FlagSet::ALL {
                    return read;
                }
            }
            // Pure register/immediate ops that neither read/write flags nor fault.
            Mnemonic::Mov if gpr0 && gpr_or_imm1 => {}
            Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd | Mnemonic::Xchg
                if ins.op_count() == 2 && gpr0 && gpr1 => {}
            Mnemonic::Not | Mnemonic::Bswap if ins.op_count() == 1 && gpr0 => {}
            Mnemonic::Nop
            | Mnemonic::Reservednop
            | Mnemonic::Pause
            | Mnemonic::Endbr64
            | Mnemonic::Endbr32
            | Mnemonic::Cbw
            | Mnemonic::Cwde
            | Mnemonic::Cdqe
            | Mnemonic::Cwd
            | Mnemonic::Cdq
            | Mnemonic::Cqo => {}
            Mnemonic::Vzeroupper if avx => {}
            Mnemonic::Movd | Mnemonic::Movq
                if ins.op_count() == 2 && ((vec0 && (vec1 || gpr1)) || (gpr0 && vec1)) => {}
            Mnemonic::Vmovd | Mnemonic::Vmovq
                if avx && ins.op_count() == 2 && ((vec0 && (vec1 || gpr1)) || (gpr0 && vec1)) => {}
            // Non-FP-exception reg-reg SSE moves and integer SIMD ops.
            Mnemonic::Movaps
            | Mnemonic::Movapd
            | Mnemonic::Movups
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu
            | Mnemonic::Movss
            | Mnemonic::Movsd
            | Mnemonic::Pxor
            | Mnemonic::Por
            | Mnemonic::Pand
            | Mnemonic::Pandn
            | Mnemonic::Paddb
            | Mnemonic::Paddw
            | Mnemonic::Paddd
            | Mnemonic::Paddq
            | Mnemonic::Psubb
            | Mnemonic::Psubw
            | Mnemonic::Psubd
            | Mnemonic::Psubq
                if vec0 && vec1 && vec2_ok => {}
            // VEX equivalents: safe to skip only when AVX translation is active (else #UD).
            Mnemonic::Vmovaps
            | Mnemonic::Vmovapd
            | Mnemonic::Vmovups
            | Mnemonic::Vmovupd
            | Mnemonic::Vmovdqa
            | Mnemonic::Vmovdqu
            | Mnemonic::Vmovss
            | Mnemonic::Vmovsd
            | Mnemonic::Vpxor
            | Mnemonic::Vpor
            | Mnemonic::Vpand
            | Mnemonic::Vpandn
            | Mnemonic::Vpaddb
            | Mnemonic::Vpaddw
            | Mnemonic::Vpaddd
            | Mnemonic::Vpaddq
            | Mnemonic::Vpsubb
            | Mnemonic::Vpsubw
            | Mnemonic::Vpsubd
            | Mnemonic::Vpsubq
                if avx && vec0 && vec1 && vec2_ok => {}
            _ => break,
        }
    }
    read.union(FlagSet::ALL.minus(killed))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    End,
    /// Internal forward conditional branch to `target` when `cond` holds.
    Branch {
        cond: Value,
        target: u64,
    },
    /// Internal forward unconditional jump to `target`.
    Jump {
        target: u64,
    },
}

/// Where an operand lives.
#[derive(Clone, Copy)]
enum Loc {
    Reg(Register),
    Mem(Value, Ty),
}

impl Loc {
    fn ty(self) -> Ty {
        match self {
            Loc::Reg(r) => Ty::from_bytes(r.size()).unwrap_or(Ty::I64),
            Loc::Mem(_, t) => t,
        }
    }
}

struct Checkpoint {
    blocks: usize,
    cur: Block,
    cur_len: usize,
    regs: [Option<Value>; 16],
    xmm: [Option<Value>; 16],
    ymm_hi: [Option<Value>; 16],
    seg_sel: [Option<Value>; 6],
    flags: Option<Value>,
    x87: Option<x87::X87Cache>,
    x87_exits: usize,
    prologue: usize,
}

/// Translator state for one region.
struct Tr {
    f: Func,
    cur: Block,
    /// Current value of each GPR (I64); `None` = still the entry value.
    regs: [Option<Value>; 16],
    entry_regs: [Option<Value>; 16],
    /// Current XMM values (V128); `None` = still the entry value.
    xmm: [Option<Value>; 16],
    entry_xmm: [Option<Value>; 16],
    /// Current YMM high 128-bit halves (V128); `None` = still the entry value.
    ymm_hi: [Option<Value>; 16],
    entry_ymm_hi: [Option<Value>; 16],
    /// In-region 16-bit segment selector overrides (ES, CS, SS, DS, FS, GS);
    /// `None` = mode default selector ([`Tr::default_seg_sel`]).
    seg_sel: [Option<Value>; 6],
    /// Current flags; `None` = still the entry flags.
    flags: Option<Value>,
    entry_flags: Option<Value>,
    /// Region-level hoisted x87 stack & status/tag cache.
    x87: x87::X87Cache,
    /// Source block of each `f.x87_exits` entry (same order).
    x87_exit_srcs: Vec<Block>,
    /// The region branches back to its start (an in-region loop candidate):
    /// x87 state is written back at internal edges and before side exits,
    /// the form the loop lowering keeps in registers across iterations.
    x87_loop: bool,
    /// The region branches back to its start, whatever `x87_loop` is.
    x87_loop_candidate: bool,
    /// `fcom`-family result: its `FSW` condition bits value, operands, and signaling flag.
    x87_cmp_bits: Option<(Value, Value, Value, bool)>,
    /// `fnstsw ax` of that compare: the `RAX` value it wrote, operands, and signaling flag.
    x87_sw_ax: Option<(Value, Value, Value, bool)>,
    /// Flags from `test ah, imm` (`X87FlagSrc::Test`), `sahf` (`Sahf`), or
    /// `fcomi`/`fucomi` (`Fcomi`) on an x87 compare.
    x87_flags: Option<(Value, Value, Value, x87::X87FlagSrc, bool)>,
    /// [`Func::x87_top`]: entry reads of the x87 homes (`GetX87Home`).
    x87_entry_home: [Option<Value>; 8],
    /// [`Func::x87_top`]: some stack index needed a dynamic `TOP`; the build
    /// is void (see [`Scratch::x87_pin_failed`]).
    x87_pin_failed: bool,
    /// Exact integer shadows of x87 stack values: `(f64 value, i64)` for every
    /// `fild m64` result. A slot holding that very SSA value holds exactly the
    /// integer (x87 registers keep 64-bit mantissas, our `f64` only 53), so
    /// `fistp m64` stores the integer; any new value (arithmetic, loads, block
    /// parameters, entry reads) has no shadow and converts.
    x87_int64: Vec<(Value, Value)>,
    /// Entry reads sit at the start of block 0.
    prologue: usize,
    /// Emit software MXCSR.DE checks.
    denormal_flag: bool,
    /// MXCSR exception masks `[12:7]` (`0x3f` = all masked).
    mxcsr_masks: u8,
    /// Translate AVX/AVX2/FMA3/F16C/BMI1/BMI2 (VEX) and advertise them in CPUID/XGETBV.
    avx: bool,
    /// Translate AES-NI / VAES (`AES*` / 128- & 256-bit `VAES*`) and advertise `ecx1::AES` in CPUID.
    aes: bool,
    /// Translate `PCLMULQDQ` / 128- & 256-bit `VPCLMULQDQ` and advertise `ecx1::PCLMULQDQ` in CPUID.
    pmull: bool,
    /// Translate SHA-NI (`SHA1*` / `SHA256*`) and advertise `ebx7::SHA` in CPUID.
    sha: bool,
    /// Guest-visible logical CPU count for CPUID (1..=255).
    cpu_count: u8,
    /// Sorted internal CFG block entry `(span_id, pc)`s (empty for single-block traces).
    internal_targets: Vec<(u8, u64)>,
    /// Cold-exit fallthrough `next_ip`s skipped in favour of admitting their hot `target`.
    skipped_cold: [(u8, u64); MAX_COLD_EXIT_ARMS],
    skipped_cold_len: u8,
    /// Span id currently being translated (`0` = primary span, `1..=MAX_EXTRA_SPANS` = extra).
    cur_span: u8,
    /// True when the current instruction may emit an internal forward edge.
    allow_internal_branch: bool,
    /// 32-bit x86 ([`crate::Mode::X86`]): ESP is GPR [`crate::state::X86_ESP`],
    /// addresses wrap at 32 bits and get `guest_base`.
    x86: bool,
    /// [`crate::Mode::X86`] host address of guest address 0.
    guest_base: u64,
    /// Linux user-mode syscall instructions (`int 0x80`/`sysenter` in `Mode::X86`).
    linux_syscall: bool,
    /// The current instruction's memory operand address when its base or
    /// index register is RSP/ESP (FEX `IsNonTSOReg`): accesses at it, or at
    /// it plus a constant, go to [`Func::stack_accesses`]. Cleared per
    /// instruction ([`Tr::inst`]); never set for `lock`ed instructions.
    stack_ea: Option<Value>,
    /// [`crate::Mode::X86`]: the current instruction's memory operand address
    /// when it is pure `[ebp ± disp]` (or `[ebp*1 ± disp]`), without segment
    /// overrides, `lock`, or `bt*`. Cleared per instruction ([`Tr::inst`]).
    ebp_ea: Option<Value>,
}

fn unsupported(i: &Instruction, what: &str) -> Error {
    Error::Unsupported {
        pc: i.ip(),
        what: format!("{:?}: {what}", i.code()),
    }
}

fn cc_of(c: ConditionCode) -> Option<Cc> {
    use ConditionCode as C;
    Some(match c {
        C::o => Cc::O,
        C::no => Cc::No,
        C::b => Cc::B,
        C::ae => Cc::Ae,
        C::e => Cc::E,
        C::ne => Cc::Ne,
        C::be => Cc::Be,
        C::a => Cc::A,
        C::s => Cc::S,
        C::ns => Cc::Ns,
        C::p => Cc::P,
        C::np => Cc::Np,
        C::l => Cc::L,
        C::ge => Cc::Ge,
        C::le => Cc::Le,
        C::g => Cc::G,
        _ => return None,
    })
}

impl Tr {
    fn with_func(f: Func) -> Tr {
        Tr {
            f,
            cur: Block(0),
            regs: [None; 16],
            entry_regs: [None; 16],
            xmm: [None; 16],
            entry_xmm: [None; 16],
            ymm_hi: [None; 16],
            entry_ymm_hi: [None; 16],
            seg_sel: [None; 6],
            flags: None,
            entry_flags: None,
            x87: x87::X87Cache::default(),
            x87_exit_srcs: Vec::new(),
            x87_loop: false,
            x87_loop_candidate: false,
            x87_cmp_bits: None,
            x87_sw_ax: None,
            x87_flags: None,
            x87_int64: Vec::new(),
            x87_entry_home: [None; 8],
            x87_pin_failed: false,
            prologue: 0,
            denormal_flag: false,
            mxcsr_masks: crate::MXCSR_ALL_MASKED,
            avx: false,
            aes: false,
            pmull: false,
            sha: false,
            cpu_count: 1,
            internal_targets: Vec::new(),
            skipped_cold: [(0, 0); MAX_COLD_EXIT_ARMS],
            skipped_cold_len: 0,
            cur_span: 0,
            allow_internal_branch: false,
            x86: false,
            guest_base: 0,
            linux_syscall: false,
            stack_ea: None,
            ebp_ea: None,
        }
    }

    fn set_cfg(&mut self, cfg: Cfg) {
        self.denormal_flag = cfg.denormal_flag;
        self.mxcsr_masks = cfg.mxcsr_masks & crate::MXCSR_ALL_MASKED;
        self.avx = cfg.avx;
        self.aes = cfg.aes;
        self.pmull = cfg.pmull;
        self.sha = cfg.sha;
        self.cpu_count = cfg.cpu_count.max(1);
        self.x86 = cfg.x86;
        self.guest_base = if cfg.x86 { cfg.guest_base } else { 0 };
        self.f.x86 = self.x86;
        self.f.guest_base = self.guest_base;
        self.f.x87_top = if cfg.x86 {
            cfg.x87_top.map(|t| t & 7)
        } else {
            None
        };
        self.x87.base_top_known = self.f.x87_top;
    }

    fn is_internal_jump(&self, next_ip: u64, target: u64) -> bool {
        self.allow_internal_branch
            && self.internal_targets.iter().any(|&(s, p)| {
                p == target && (s > self.cur_span || (s == self.cur_span && target >= next_ip))
            })
    }

    fn has_internal_branch(&self, next_ip: u64, target: u64) -> bool {
        self.allow_internal_branch
            && target >= next_ip
            && self
                .internal_targets
                .binary_search(&(self.cur_span, next_ip))
                .is_ok()
            && self
                .internal_targets
                .binary_search(&(self.cur_span, target))
                .is_ok()
    }

    fn is_skipped_cold_branch(&self, next_ip: u64, target: u64) -> bool {
        self.skipped_cold[..self.skipped_cold_len as usize].contains(&(self.cur_span, next_ip))
            && self.is_internal_jump(next_ip, target)
    }

    fn capture_state(&self) -> BlockState {
        BlockState {
            regs: self.regs,
            xmm: self.xmm,
            ymm_hi: self.ymm_hi,
            seg_sel: self.seg_sel,
            flags: self.flags,
        }
    }

    fn restore_state(&mut self, s: BlockState) {
        self.regs = s.regs;
        self.xmm = s.xmm;
        self.ymm_hi = s.ymm_hi;
        self.seg_sel = s.seg_sel;
        self.flags = s.flags;
    }

    fn record_snapshots(&mut self, cp: &Checkpoint, arena: usize, ip: u64) {
        if self.f.insts[arena..].iter().any(|d| d.op.is_access()) {
            let s = self.state_at(cp);
            self.f.snapshots.push((ip, s));
            if self.x86
                && self.regs[crate::state::X86_ESP] != cp.regs[crate::state::X86_ESP]
                && let Some(after) = self.regs[crate::state::X86_ESP]
            {
                self.f.x86_esp_after.push((ip, after));
            }
            if cp.x87.as_ref().is_some_and(|c| c.is_dirty()) {
                let ins_wrote_fsw = self.f.insts[arena..].iter().any(|d| {
                    matches!(
                        d.op,
                        Op::SetX87Ctrl(crate::ir::X87Ctrl::Fsw | crate::ir::X87Ctrl::FswSticky, _)
                    )
                });
                let ins_wrote_ftw = self.f.insts[arena..]
                    .iter()
                    .any(|d| matches!(d.op, Op::SetX87Ctrl(crate::ir::X87Ctrl::Ftw, _)));
                if let Some(xs) = self.x87_snapshot_at(cp, ins_wrote_fsw, ins_wrote_ftw) {
                    self.f.x87_snapshots.push((ip, xs));
                }
            }
        }
    }

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            blocks: self.f.blocks.len(),
            cur: self.cur,
            cur_len: self.f.block(self.cur).insts.len(),
            regs: self.regs,
            xmm: self.xmm,
            ymm_hi: self.ymm_hi,
            seg_sel: self.seg_sel,
            flags: self.flags,
            x87: if self.x87.is_pristine() {
                None
            } else {
                Some(self.x87.clone())
            },
            x87_exits: self.f.x87_exits.len(),
            prologue: self.prologue,
        }
    }

    /// Undo a partly translated instruction. Entry reads it added stay (they
    /// are valid and the exits use them anyway); unplaced arena slots are dead.
    fn rollback(&mut self, cp: Checkpoint) {
        self.f.blocks.truncate(cp.blocks);
        self.cur = cp.cur;
        let extra = if cp.cur.0 == 0 {
            self.prologue - cp.prologue
        } else {
            0
        };
        let b = &mut self.f.blocks[cp.cur.0 as usize];
        b.insts.truncate(cp.cur_len + extra);
        b.term = None;
        self.regs = cp.regs;
        self.xmm = cp.xmm;
        self.ymm_hi = cp.ymm_hi;
        self.seg_sel = cp.seg_sel;
        self.flags = cp.flags;
        self.x87 = cp.x87.unwrap_or_else(|| self.x87_fresh(self.f.x87_top));
        self.f.x87_exits.truncate(cp.x87_exits);
        self.x87_exit_srcs.truncate(cp.x87_exits);
    }

    // ---- IR construction helpers ----

    fn leaves_x87_fp_op(op: Op) -> bool {
        matches!(
            op,
            Op::GetMxcsr
                | Op::SetMxcsr(_)
                | Op::FBin { .. }
                | Op::FSqrt { .. }
                | Op::FRound { .. }
                | Op::FRecip { .. }
                | Op::FCvt { .. }
                | Op::FFromInt { .. }
                | Op::FToInt { .. }
                | Op::FCvtV { .. }
                | Op::FCmpMask { .. }
                | Op::FFma { .. }
                | Op::FCvtPsToPh { .. }
                | Op::FDenorm { .. }
                | Op::FDenorm3 { .. }
                | Op::FCheckXm { .. }
                | Op::Flags {
                    op: FlagOp::FCmp { .. },
                    ..
                }
                | Op::SetX87Ctrl(crate::ir::X87Ctrl::Fcw, _)
        )
    }

    fn push(&mut self, op: Op, ty: Ty) -> Value {
        if self.x87.fsw_ie_pending && Self::leaves_x87_fp_op(op) {
            self.x87_sync_ie();
        }
        let v = self.f.push(self.cur, op, ty);
        if let Some(sa) = self.stack_ea
            && let Op::Load { addr, .. }
            | Op::Store { addr, .. }
            | Op::MaskMovQ { addr, .. }
            | Op::Store256 { addr, .. }
            | Op::CondLoad { addr, .. }
            | Op::VMaskStore { addr, .. } = op
            && (addr == sa
                || matches!(self.f.op(addr), Op::Bin(BinOp::Add, a, k)
                    if a == sa && matches!(self.f.op(k), Op::Const(_))))
        {
            self.f.stack_accesses.push(v);
        }
        if let Some(ea) = self.ebp_ea
            && let Op::Load { addr, .. }
            | Op::Store { addr, .. }
            | Op::MaskMovQ { addr, .. }
            | Op::Store256 { addr, .. }
            | Op::CondLoad { addr, .. }
            | Op::VMaskStore { addr, .. } = op
            && (addr == ea
                || matches!(self.f.op(addr), Op::Bin(BinOp::Add, a, k)
                    if a == ea && matches!(self.f.op(k), Op::Const(_))))
        {
            self.f.ebp_accesses.push(v);
        }
        v
    }

    /// List the access `v` just built in [`Func::stack_accesses`] (an
    /// implicit stack access: `push`, `pop`, `call`, `ret`, ...).
    fn mark_stack(&mut self, v: Value) -> Value {
        if self.f.stack_accesses.last() != Some(&v) {
            self.f.stack_accesses.push(v);
        }
        v
    }

    /// List the non-temporal store `v` in [`Func::nontemporal_stores`].
    pub(super) fn mark_nontemporal(&mut self, v: Value) -> Value {
        if self.f.nontemporal_stores.last() != Some(&v) {
            self.f.nontemporal_stores.push(v);
        }
        v
    }

    fn konst(&mut self, ty: Ty, v: u64) -> Value {
        self.push(Op::Const(v & ty.mask()), ty)
    }

    fn bin(&mut self, op: BinOp, a: Value, b: Value) -> Value {
        let ty = self.f.ty(a);
        self.push(Op::Bin(op, a, b), ty)
    }

    fn cast(&mut self, c: Cast, v: Value, ty: Ty) -> Value {
        if self.f.ty(v) == ty {
            return v;
        }
        self.push(Op::Cast(c, v), ty)
    }

    fn flags_op(&mut self, op: FlagOp, a: Value, b: Value, r: Value) -> Value {
        self.push(Op::Flags { op, a, b, r }, Ty::Flags)
    }

    fn merge(&mut self, mask: FlagSet, new: Value) {
        let old = self.cur_flags();
        let v = self.push(Op::FlagsMerge { mask, new, old }, Ty::Flags);
        self.flags = Some(v);
    }

    fn cond(&mut self, cc: Cc) -> Value {
        if let Some(v) = self.x87_fused_cond(cc) {
            return v;
        }
        let f = self.cur_flags();
        self.push(Op::Cond(f, cc), Ty::B1)
    }

    /// Place an entry read in block 0's prologue.
    fn entry(&mut self, op: Op, ty: Ty) -> Value {
        let v = self.f.make(op, ty);
        self.f.blocks[0].insts.insert(self.prologue, v);
        self.prologue += 1;
        v
    }

    fn flags_entry(&mut self) -> Value {
        if self.entry_flags.is_none() {
            self.entry_flags = Some(self.entry(Op::GetFlags, Ty::Flags));
        }
        self.entry_flags.unwrap_or(Value(0))
    }

    fn cur_flags(&mut self) -> Value {
        if let Some(f) = self.flags {
            return f;
        }
        self.flags_entry()
    }

    fn reg64(&mut self, r: usize) -> Value {
        match self.regs[r] {
            Some(v) => v,
            None => self.reg_entry(r),
        }
    }

    /// GPR `r` at region entry.
    fn reg_entry(&mut self, r: usize) -> Value {
        if let Some(v) = self.entry_regs[r] {
            return v;
        }
        let v = self.entry(Op::GetReg(Gpr(r as u8)), Ty::I64);
        self.entry_regs[r] = Some(v);
        v
    }

    fn xmm_val(&mut self, n: usize) -> Value {
        match self.xmm[n] {
            Some(v) => v,
            None => self.xmm_entry(n),
        }
    }

    /// XMM `n` at region entry.
    fn xmm_entry(&mut self, n: usize) -> Value {
        if let Some(v) = self.entry_xmm[n] {
            return v;
        }
        let v = self.entry(Op::GetXmm(n as u8), Ty::V128);
        self.entry_xmm[n] = Some(v);
        v
    }

    fn ymm_hi_val(&mut self, n: usize) -> Value {
        match self.ymm_hi[n] {
            Some(v) => v,
            None => self.ymm_hi_entry(n),
        }
    }

    /// YMM `n` upper 128-bit half at region entry.
    fn ymm_hi_entry(&mut self, n: usize) -> Value {
        if let Some(v) = self.entry_ymm_hi[n] {
            return v;
        }
        let v = self.entry(Op::GetYmmHi(n as u8), Ty::V128);
        self.entry_ymm_hi[n] = Some(v);
        v
    }

    /// Zero 128-bit vector constant.
    fn vzero(&mut self) -> Value {
        let z = self.konst(Ty::I64, 0);
        self.push(Op::VFromInt(z), Ty::V128)
    }

    /// 128-bit VEX destination write: writes `lo` to `xmm[n]` and zeros `ymm_hi[n]` (SDM).
    fn set_vex_xmm(&mut self, n: usize, lo: Value) {
        self.xmm[n] = Some(lo);
        let z = self.vzero();
        self.ymm_hi[n] = Some(z);
    }

    /// 256-bit VEX destination write: writes `(lo, hi)` to `(xmm[n], ymm_hi[n])`.
    fn set_ymm(&mut self, n: usize, lo: Value, hi: Value) {
        self.xmm[n] = Some(lo);
        self.ymm_hi[n] = Some(hi);
    }

    /// Exit state: only registers the region wrote (the rest stay in their homes).
    fn state(&mut self) -> ExitState {
        let x87 = self.x87_exit_homes(None);
        ExitState {
            gpr: self.regs,
            xmm: self.xmm,
            ymm_hi: self.ymm_hi,
            flags: Some(self.cur_flags()),
            flags_live: FlagSet::ALL,
            x87,
        }
    }

    /// The guest state at checkpoint `cp` (before an instruction); registers
    /// the region hadn't written by then stay `None` (still in their homes).
    fn state_at(&mut self, cp: &Checkpoint) -> ExitState {
        let (gpr, xmm, ymm_hi) = (cp.regs, cp.xmm, cp.ymm_hi);
        let flags = match cp.flags {
            Some(f) => f,
            None => self.flags_entry(),
        };
        let x87 = match &cp.x87 {
            Some(c) => self.x87_exit_homes(Some(c)),
            None => [None; 8],
        };
        ExitState {
            gpr,
            xmm,
            ymm_hi,
            flags: Some(flags),
            flags_live: FlagSet::ALL,
            x87,
        }
    }

    fn exit(&mut self, kind: ExitKind) {
        if self.x87.is_dirty() {
            self.x87_flush_keep_clean();
        }
        if self.f.x87_pinned()
            && matches!(kind, ExitKind::Direct { target, .. } if target == self.f.pc)
            && self.x87.base_top_known != self.f.x87_top
        {
            self.f.x87_top_moves = true;
        }
        let state = self.state();
        self.f.blocks[self.cur.0 as usize].term = Some(Term::Exit { kind, state });
    }

    /// Side exit when `cond` holds; continue in a fresh block otherwise.
    ///
    /// Dirty cached x87 state is written back only inside the exit (a cold
    /// `Func::x87_exits` payload), so the fallthrough keeps it in registers.
    /// A possible loop back-edge (`target == f.pc`) flushes before the branch
    /// as before (`x87_finish_exits` handles regions that turn into loops).
    fn side_exit(&mut self, cond: Value, kind: ExitKind) {
        let back =
            self.x87_loop || matches!(kind, ExitKind::Direct { target, .. } if target == self.f.pc);
        let payload = if !self.x87.is_dirty() {
            None
        } else if back {
            self.x87_flush_keep_clean();
            None
        } else {
            Some(self.x87_exit_payload())
        };
        let src = self.cur;
        let exit = self.f.new_block();
        let cont = self.f.new_block();
        self.f.blocks[src.0 as usize].term = Some(Term::BrIf {
            cond,
            then: exit,
            els: cont,
        });
        self.cur = exit;
        if let Some(xs) = payload {
            self.f.x87_exits.push((exit, xs));
            self.x87_exit_srcs.push(src);
            let state = self.state();
            self.f.blocks[exit.0 as usize].term = Some(Term::Exit { kind, state });
        } else {
            self.exit(kind);
        }
        self.cur = cont;
    }

    // ---- operands ----

    /// The `regs` slot of a GPR operand (ESP is [`crate::state::X86_ESP`] in
    /// [`crate::Mode::X86`]).
    fn gpr_index(&self, i: &Instruction, r: Register) -> Result<usize, Error> {
        if r.is_gpr() {
            let n = r.full_register().number();
            Ok(if self.x86 && n == 4 {
                crate::state::X86_ESP
            } else {
                n
            })
        } else {
            Err(unsupported(i, "non-GPR register operand"))
        }
    }

    fn read_reg(&mut self, i: &Instruction, r: Register) -> Result<Value, Error> {
        let idx = self.gpr_index(i, r)?;
        let v = self.reg64(idx);
        Ok(match r.size() {
            8 => v,
            4 => self.cast(Cast::Trunc, v, Ty::I32),
            2 => self.cast(Cast::Trunc, v, Ty::I16),
            _ if matches!(r, Register::AH | Register::CH | Register::DH | Register::BH) => {
                self.push(Op::Extract(v, 8), Ty::I8)
            }
            _ => self.cast(Cast::Trunc, v, Ty::I8),
        })
    }

    fn write_reg(&mut self, i: &Instruction, r: Register, v: Value) -> Result<(), Error> {
        let idx = self.gpr_index(i, r)?;
        let new = match r.size() {
            8 => v,
            4 => self.cast(Cast::Zext, v, Ty::I64),
            size => {
                let old = self.reg64(idx);
                let lsb = if size == 1
                    && matches!(r, Register::AH | Register::CH | Register::DH | Register::BH)
                {
                    8
                } else {
                    0
                };
                self.push(Op::Insert { base: old, v, lsb }, Ty::I64)
            }
        };
        self.regs[idx] = Some(new);
        Ok(())
    }

    /// Effective address of the memory operand (no access).
    /// The linear address of the memory operand: the effective address plus
    /// the FS/GS base (runtime.md §5.8: GS = the TEB, FS = 0 on Windows x64).
    fn addr(&mut self, i: &Instruction) -> Result<Value, Error> {
        self.addr_with_delta(i, None)
    }

    /// Linear address of the memory operand with an optional signed byte
    /// `delta` added to the effective address before address-size wrapping,
    /// segment base addition, and `guest_base` translation (`BT* [mem], reg`).
    pub(super) fn addr_with_delta(
        &mut self,
        i: &Instruction,
        delta: Option<Value>,
    ) -> Result<Value, Error> {
        let ea = self.ea_with_delta(i, delta)?;
        let seg = match i.memory_segment() {
            Register::FS => HostReg::FsBase,
            Register::GS => HostReg::GsBase,
            _ => {
                let a = if self.x86 { self.lin(ea) } else { ea };
                // FEX `IsNonTSOReg` (OpcodeDispatcher.h:1603): RSP/ESP as
                // base or index. FS/GS operands are never stack ones here,
                // nor `bt*` memory forms (FEX builds their address without
                // the flag, OpcodeDispatcher.cpp:2527-2536).
                if !i.has_lock_prefix()
                    && delta.is_none()
                    && !matches!(
                        i.mnemonic(),
                        Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
                    )
                {
                    if i.memory_base().full_register() == Register::RSP
                        || i.memory_index().full_register() == Register::RSP
                    {
                        self.stack_ea = Some(a);
                    }
                    if self.x86
                        && ((i.memory_base() == Register::EBP
                            && i.memory_index() == Register::None)
                            || (i.memory_base() == Register::None
                                && i.memory_index() == Register::EBP
                                && i.memory_index_scale() == 1))
                    {
                        self.ebp_ea = Some(a);
                    }
                }
                return Ok(a);
            }
        };
        let base = self.push(Op::ReadHost(seg), Ty::I64);
        let a = self.bin(BinOp::Add, ea, base);
        if self.x86 {
            // i386 linear addresses wrap at 4 GiB (`fs:[-4]`).
            let a = self.zext32(a);
            return Ok(self.lin(a));
        }
        Ok(a)
    }

    /// `v` (I64) wrapped to its low 32 bits.
    fn zext32(&mut self, v: Value) -> Value {
        let t = self.cast(Cast::Trunc, v, Ty::I32);
        self.cast(Cast::Zext, t, Ty::I64)
    }

    /// [`crate::Mode::X86`]: host address of the 32-bit guest linear address
    /// `a` (adds `guest_base`; nothing when it is 0, as under WoW64).
    fn lin(&mut self, a: Value) -> Value {
        if self.guest_base == 0 {
            return a;
        }
        let b = self.konst(Ty::I64, self.guest_base);
        self.bin(BinOp::Add, a, b)
    }

    /// Address register `r`, zero-extended to I64. In [`crate::Mode::X86`] a
    /// 32-bit register whose value is known to have zero upper bits is used
    /// as is: no `Trunc`/`Zext` pair, so lowering emits no `mov wD, wS`
    /// before the 32-bit address add.
    fn addr_reg(&mut self, i: &Instruction, r: Register) -> Result<Value, Error> {
        if self.x86 && r.size() == 4 {
            let v = self.reg64(self.gpr_index(i, r)?);
            if self.upper_zero(v, 3) {
                return Ok(v);
            }
        }
        let x = self.read_reg(i, r)?;
        Ok(self.cast(Cast::Zext, x, Ty::I64))
    }

    /// `v` (I64) provably has zero bits `[63:32]`. Guest GPRs enter an
    /// [`crate::Mode::X86`] region zero-extended (the runtime keeps every
    /// GPR 32-bit; `verify/difffuzz` x86-sdm checks it after every case);
    /// host SP (`gpr[4]`) is never a guest register there.
    fn upper_zero(&self, v: Value, depth: u32) -> bool {
        match self.f.op(v) {
            Op::GetReg(Gpr(r)) => self.x86 && r != 4,
            Op::Const(c) => c >> 32 == 0,
            Op::Cast(Cast::Zext, x) => self.f.ty(x).bits() <= 32,
            Op::Insert { base, v: x, lsb } => {
                depth > 0
                    && self.f.ty(x).bits() + u32::from(lsb) <= 32
                    && self.upper_zero(base, depth - 1)
            }
            _ => false,
        }
    }

    /// The effective address of the memory operand (LEA's result: no segment base).
    pub(super) fn ea(&mut self, i: &Instruction) -> Result<Value, Error> {
        self.ea_with_delta(i, None)
    }

    fn ea_with_delta(&mut self, i: &Instruction, delta: Option<Value>) -> Result<Value, Error> {
        if i.is_ip_rel_memory_operand() {
            let mut a = self.konst(Ty::I64, i.ip_rel_memory_address());
            if let Some(d) = delta {
                a = self.bin(BinOp::Add, a, d);
                if i.memory_base().size() == 4 {
                    a = self.zext32(a);
                }
            }
            return Ok(a);
        }
        let base = i.memory_base();
        let index = i.memory_index();
        let addr32 = base.size() == 4 || index.size() == 4;
        // 67h in 32-bit code: [bx+si+disp16] wraps at 64 KiB.
        let addr16 = self.x86
            && (base.size() == 2
                || index.size() == 2
                || (base == Register::None
                    && index == Register::None
                    && i.memory_displ_size() == 2));
        let mut a: Option<Value> = None;
        for (r, scale) in [(base, 1u32), (index, i.memory_index_scale())] {
            if r == Register::None {
                continue;
            }
            let mut x = self.addr_reg(i, r)?;
            if scale > 1 {
                let s = self.konst(Ty::I64, scale.trailing_zeros() as u64);
                x = self.bin(BinOp::Shl, x, s);
            }
            a = Some(match a {
                Some(p) => self.bin(BinOp::Add, p, x),
                None => x,
            });
        }
        let disp = i.memory_displacement64();
        let mut a = match a {
            None => self.konst(Ty::I64, disp),
            Some(p) if disp != 0 => {
                let d = self.konst(Ty::I64, disp);
                self.bin(BinOp::Add, p, d)
            }
            Some(p) => p,
        };
        if let Some(d) = delta {
            a = self.bin(BinOp::Add, a, d);
        }
        if let (true, Op::Const(c)) = (self.x86, self.f.op(a)) {
            a = self.konst(Ty::I64, c & if addr16 { 0xffff } else { 0xffff_ffff });
        } else if addr16 {
            let t = self.cast(Cast::Trunc, a, Ty::I16);
            a = self.cast(Cast::Zext, t, Ty::I64);
        } else if (addr32 || self.x86) && !(self.x86 && self.upper_zero(a, 0)) {
            let t = self.cast(Cast::Trunc, a, Ty::I32);
            a = self.cast(Cast::Zext, t, Ty::I64);
        }
        Ok(a)
    }

    fn loc(&mut self, i: &Instruction, n: u32) -> Result<Loc, Error> {
        match i.op_kind(n) {
            OpKind::Register => Ok(Loc::Reg(i.op_register(n))),
            OpKind::Memory => {
                let ty = Ty::from_bytes(i.memory_size().size())
                    .ok_or_else(|| unsupported(i, "memory operand size"))?;
                Ok(Loc::Mem(self.addr(i)?, ty))
            }
            _ => Err(unsupported(i, "operand kind")),
        }
    }

    /// A guest load. Every guest access starts as `Tso`; only the policy pass relaxes it.
    fn load(&mut self, addr: Value, ty: Ty) -> Value {
        self.push(
            Op::Load {
                addr,
                ord: Ordering::Tso,
                fp: false,
            },
            ty,
        )
    }

    /// A guest store (`Tso`, see [`Tr::load`]).
    fn store(&mut self, addr: Value, v: Value) -> Value {
        self.push(
            Op::Store {
                addr,
                v,
                ord: Ordering::Tso,
                fp: false,
            },
            Ty::Unit,
        )
    }

    /// An implicit stack load (`pop`, `ret`, `leave`, ...): [`Tr::load`],
    /// listed in [`Func::stack_accesses`].
    pub(super) fn load_stack(&mut self, addr: Value, ty: Ty) -> Value {
        let v = self.load(addr, ty);
        self.mark_stack(v)
    }

    /// An implicit stack store (`push`, `call`, ...): [`Tr::store`], listed
    /// in [`Func::stack_accesses`].
    pub(super) fn store_stack(&mut self, addr: Value, v: Value) {
        let s = self.push(
            Op::Store {
                addr,
                v,
                ord: Ordering::Tso,
                fp: false,
            },
            Ty::Unit,
        );
        self.mark_stack(s);
    }

    /// A guest load whose data goes to an x87 slot or XMM/YMM/MM register
    /// (FP/SIMD data, never control words): `Tso` like [`Tr::load`], but
    /// `Options::relax_vector_tso` may relax it (FEX `VectorTSOEnabled=0`).
    fn load_fp(&mut self, addr: Value, ty: Ty) -> Value {
        self.push(
            Op::Load {
                addr,
                ord: Ordering::Tso,
                fp: true,
            },
            ty,
        )
    }

    /// A guest store of x87/XMM/YMM/MM data (see [`Tr::load_fp`]).
    fn store_fp(&mut self, addr: Value, v: Value) -> Value {
        self.push(
            Op::Store {
                addr,
                v,
                ord: Ordering::Tso,
                fp: true,
            },
            Ty::Unit,
        )
    }

    fn get(&mut self, i: &Instruction, l: Loc) -> Result<Value, Error> {
        match l {
            Loc::Reg(r) => self.read_reg(i, r),
            Loc::Mem(a, ty) => Ok(self.load(a, ty)),
        }
    }

    fn put(&mut self, i: &Instruction, l: Loc, v: Value) -> Result<(), Error> {
        match l {
            Loc::Reg(r) => self.write_reg(i, r, v),
            Loc::Mem(a, _) => {
                self.store(a, v);
                Ok(())
            }
        }
    }

    /// Segment register index in [`Tr::seg_sel`]: ES=0, CS=1, SS=2, DS=3, FS=4, GS=5.
    pub(super) fn seg_index(r: Register) -> Option<usize> {
        match r {
            Register::ES => Some(0),
            Register::CS => Some(1),
            Register::SS => Some(2),
            Register::DS => Some(3),
            Register::FS => Some(4),
            Register::GS => Some(5),
            _ => None,
        }
    }

    /// Default flat user-mode segment selector for index `idx` (ES..GS).
    /// - `Mode::X86` (WoW64): `CS = 0x23`, `FS = 0x53`, `ES = SS = DS = GS = 0x2b`.
    /// - `Mode::X64`: `CS = 0x33`, `SS = 0x2b`, `ES = DS = FS = GS = 0`.
    pub(super) fn default_seg_sel(&self, idx: usize) -> u16 {
        if self.x86 {
            match idx {
                1 => 0x23,
                4 => 0x53,
                _ => 0x2b,
            }
        } else {
            match idx {
                1 => 0x33,
                2 => 0x2b,
                _ => 0,
            }
        }
    }

    /// Read a 16-bit segment selector value (in-region override or mode default).
    pub(super) fn read_seg_sel(&mut self, i: &Instruction, r: Register) -> Result<Value, Error> {
        let idx = Self::seg_index(r).ok_or_else(|| unsupported(i, "segment register"))?;
        Ok(match self.seg_sel[idx] {
            Some(v) => v,
            None => self.konst(Ty::I16, u64::from(self.default_seg_sel(idx))),
        })
    }

    /// Record a 16-bit segment selector write (`MOV Sreg, r/m16` / `POP Sreg`);
    /// leaves `FS`/`GS` bases in `CpuState.seg_base` untouched.
    pub(super) fn write_seg_sel(
        &mut self,
        i: &Instruction,
        r: Register,
        v16: Value,
    ) -> Result<(), Error> {
        let idx = Self::seg_index(r).ok_or_else(|| unsupported(i, "segment register"))?;
        if idx == 1 {
            return Err(unsupported(i, "CS selector load"));
        }
        self.seg_sel[idx] = Some(v16);
        Ok(())
    }

    /// Operand `n` as a value of type `ty` (immediates are masked to it).
    fn read(&mut self, i: &Instruction, n: u32, ty: Ty) -> Result<Value, Error> {
        match i.op_kind(n) {
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => Ok(self.konst(ty, i.immediate(n))),
            OpKind::Register if i.op_register(n).is_segment_register() => {
                let sel = self.read_seg_sel(i, i.op_register(n))?;
                Ok(self.cast(Cast::Zext, sel, ty))
            }
            _ => {
                let l = self.loc(i, n)?;
                self.get(i, l)
            }
        }
    }
}

#[cfg(test)]
mod tests;
