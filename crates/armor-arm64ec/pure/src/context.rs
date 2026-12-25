//! ARM64EC / AMD64 context layout, conversion, CPSR/RFLAGS/MXCSR/AVX mapping,
//! `KiFrame` layout, EC bitmap lookup, SIMD FP exception decoding, and outer
//! SMC stack-overflow frame validation.

use armor_core::backend::HOMES;
use armor_core::backend::a64::PReg;
use armor_core::state::CpuState;
use armor_runtime::flags::{ec_fp_env, load_flags, store_flags};
use armor_runtime::xstate::{ARM_V16_OFF, CONTEXT_ARM64_FEX_YMMSTATE, CONTEXT_ARM64_FULL};
use core::mem::offset_of;

// AMD64 `CONTEXT` offsets.
pub const CTX_FLAGS: usize = 0x30;
pub const CTX_MXCSR: usize = 0x34;
pub const CTX_SEG_CS: usize = 0x38;
pub const CTX_EFLAGS: usize = 0x44;
pub const CTX_GPR: usize = 0x78;
pub const CTX_RIP: usize = 0xf8;
pub const CTX_FCW: usize = 0x100;
pub const CTX_FXSAVE_MXCSR: usize = 0x118;
pub const CTX_XMM: usize = 0x1a0;
pub const CONTEXT_AMD64_FULL: u32 = 0x0010_001f;

// `ARM64_NT_CONTEXT`: x0..x30 then Sp from 0x8, Pc at 0x108 (size 0x390).
pub const ARM_X0: usize = 0x8;
pub const ARM_SP: usize = 0x100;
pub const ARM_PC: usize = 0x108;
pub const ARM_V0: usize = 0x110;
pub const ARM_FPCR: usize = 0x310;
pub const ARM_FPSR: usize = 0x314;
pub const ARM_CTX_SIZE: usize = 0x390;

// Wine `setup_raise_exception` (`dlls/ntdll/unix/signal_arm64.c`) stack layout:
// `ARM64_NT_CONTEXT` at +0, `EXCEPTION_RECORD` at +0x3b0, total frame 0x470.
pub const WINE_EXC_REC_OFF: u64 = 0x3b0;
pub const WINE_EXC_FRAME_SIZE: u64 = 0x470;
pub const STATUS_GUARD_PAGE_VIOLATION: u64 = 0x8000_0001;
pub const STATUS_DATATYPE_MISALIGNMENT: u64 = 0x8000_0002;
pub const STATUS_STACK_OVERFLOW: u64 = 0xC000_00FD;
pub const STATUS_EMULATION_SYSCALL: u32 = 0x4000_0039;
pub const EXCEPTION_EXECUTE_FAULT: u64 = 8;

/// The ARM64EC homes hard-coded in `ec.rs` assembly, in x86 register order.
pub const ASM_HOMES: [PReg; 16] = [
    PReg(8),
    PReg(0),
    PReg(1),
    PReg(27),
    PReg::SP,
    PReg(29),
    PReg(25),
    PReg(26),
    PReg(2),
    PReg(3),
    PReg(4),
    PReg(5),
    PReg(19),
    PReg(20),
    PReg(21),
    PReg(22),
];

const _: () = {
    let mut i = 0;
    while i < 16 {
        assert!(HOMES[i].0 == ASM_HOMES[i].0);
        i += 1;
    }
};

/// An `ARM64_NT_CONTEXT` (16-byte aligned, `0x390` bytes).
#[repr(C, align(16))]
#[derive(Clone, Debug)]
pub struct ArmContext(pub [u8; ARM_CTX_SIZE]);

/// The stack frame Wine's ARM64EC `KiUserExceptionDispatcher` expects at SP
/// (`dlls/ntdll/signal_arm64ec.c`: `rec = sp + 0x3b0`, `arm_ctx = sp`).
#[repr(C, align(16))]
#[derive(Debug)]
pub struct KiFrame {
    pub ctx: ArmContext,
    /// Reserved after the context on newer Windows (SVE).
    pub pad: [u64; 4],
    /// `EXCEPTION_RECORD` (0x98 bytes).
    pub rec: [u64; 19],
    pub align: u64,
    pub redzone: [u64; 2],
}

const _: () = assert!(offset_of!(KiFrame, rec) == WINE_EXC_REC_OFF as usize);
const _: () = assert!(core::mem::size_of::<KiFrame>() == 0x460);

/// `ThreadInit` defaults (spec §5.7): CS 0x33, DS/ES/GS/SS 0x2b, FS 0x53,
/// EFLAGS 0x202, MXCSR 0x1f80, FCW 0x27f.
///
/// # Safety
/// `c` points at a writable `0x4d0`-byte AMD64 `CONTEXT`.
pub unsafe fn context_defaults(c: *mut u8) {
    // SAFETY: offsets inside the 0x4d0-byte CONTEXT.
    unsafe {
        let w16 = |off: usize, v: u16| (c.add(off) as *mut u16).write_unaligned(v);
        let w32 = |off: usize, v: u32| (c.add(off) as *mut u32).write_unaligned(v);
        w32(CTX_FLAGS, CONTEXT_AMD64_FULL);
        for (k, sel) in [0x33u16, 0x2b, 0x2b, 0x53, 0x2b, 0x2b].iter().enumerate() {
            w16(CTX_SEG_CS + 2 * k, *sel);
        }
        w32(CTX_EFLAGS, 0x202);
        w32(CTX_MXCSR, 0x1f80);
        w16(CTX_FCW, 0x27f);
        w32(CTX_FXSAVE_MXCSR, 0x1f80);
    }
}

/// GPRs, RIP, RFLAGS, MXCSR, XMM0-15 and (when `CONTEXT_XSTATE` is present)
/// YMM0-15 upper halves from an AMD64 `CONTEXT`.
///
/// # Safety
/// `st` is this thread's state, `c` an AMD64 `CONTEXT` (followed by `CONTEXT_EX`
/// when `CONTEXT_AMD64_XSTATE` is set in `ContextFlags`).
pub unsafe fn load_context(st: *mut CpuState, c: *const u8, avx_enabled: bool) {
    // SAFETY: offsets inside the CONTEXT; `st` is uniquely owned by this thread.
    unsafe {
        let r64 = |off: usize| (c.add(off) as *const u64).read_unaligned();
        let s = &mut *st;
        for (i, g) in s.gpr.iter_mut().enumerate() {
            *g = r64(CTX_GPR + 8 * i);
        }
        s.rip = r64(CTX_RIP);
        load_flags(s, (c.add(CTX_EFLAGS) as *const u32).read_unaligned() as u64);
        s.mxcsr = (c.add(CTX_MXCSR) as *const u32).read_unaligned();
        for (i, x) in s.xmm.iter_mut().enumerate() {
            *x = (c.add(CTX_XMM + 16 * i) as *const u128).read_unaligned();
        }
        s.ymm_hi = armor_runtime::xstate::load_xstate_ymm_hi(c, avx_enabled);
        s.ymm_dirty();
    }
}

/// Encode x86 RFLAGS into ARM64EC `Cpsr`:
/// `N = SF (31), Z = ZF (30), C = CF (29), V = OF (28)`,
/// plus Wine's extended eflags bits: `AF (27), PF (26), TF (21)`.
pub fn pack_cpsr(flags: u64) -> u32 {
    let bit = |n: u32| ((flags >> n) & 1) as u32;
    (bit(7) << 31)
        | (bit(6) << 30)
        | (bit(0) << 29)
        | (bit(11) << 28)
        | (bit(4) << 27)
        | (bit(2) << 26)
        | (bit(8) << 21)
}

/// Pack `st` at `rip` as an `ARM64_NT_CONTEXT` (spec §5.2): the ARM64EC
/// register mapping, CPSR/NZCV + Wine extended eflags, v0–v15 = XMM,
/// v16–v31 = YMM_Hi128 (with `CONTEXT_ARM64_FEX_YMMSTATE` when `avx` is set),
/// FPCR/FPSR from MXCSR in Wine's encoding.
///
/// Returns `(context, full_rflags)` so the caller can park `full_rflags`
/// (which includes bits the ARM64 context drops such as `DF`, `AC`, `ID`, `NT`).
pub fn pack_arm_context(st: &CpuState, rip: u64, teb: u64, avx: bool) -> (ArmContext, u64) {
    let mut c = ArmContext([0; ARM_CTX_SIZE]);
    let p = c.0.as_mut_ptr();
    let flags = store_flags(st);
    let (fpcr, fpsr) = ec_fp_env(st.mxcsr);
    let ctx_flags = if avx {
        CONTEXT_ARM64_FULL | CONTEXT_ARM64_FEX_YMMSTATE
    } else {
        CONTEXT_ARM64_FULL
    };
    // SAFETY: every offset is statically bounded within the `0x390`-byte `ArmContext`.
    unsafe {
        let w64 = |off: usize, v: u64| (p.add(off) as *mut u64).write_unaligned(v);
        let w32 = |off: usize, v: u32| (p.add(off) as *mut u32).write_unaligned(v);
        w32(0, ctx_flags);
        w32(4, pack_cpsr(flags));
        for (i, r) in ASM_HOMES.iter().enumerate() {
            // Sp follows x0..x30 in the context.
            let slot = if *r == PReg::SP { 31 } else { r.0 as usize };
            w64(ARM_X0 + 8 * slot, st.gpr[i]);
        }
        w64(ARM_X0 + 8 * 18, teb);
        w64(ARM_PC, rip);
        for (i, x) in st.xmm.iter().enumerate() {
            (p.add(ARM_V0 + 16 * i) as *mut u128).write_unaligned(*x);
        }
        if avx {
            for (i, y) in st.ymm_hi.iter().enumerate() {
                (p.add(ARM_V16_OFF + 16 * i) as *mut u128).write_unaligned(*y);
            }
        }
        w32(ARM_FPCR, fpcr as u32);
        w32(ARM_FPSR, fpsr as u32);
    }
    (c, flags)
}

/// Fold all 6 ARM64EC hardware `FPSR` cumulative sticky bits
/// (`IOC=0 -> IE=0`, `IDC=7 -> DE=1`, `DZC=1 -> ZE=2`, `OFC=2 -> OE=3`,
/// `UFC=3 -> UE=4`, `IXC=4 -> PE=5`) into `mxcsr`.
#[inline(always)]
pub const fn fold_fpsr_to_mxcsr(mxcsr: u32, fpsr: u64) -> u32 {
    mxcsr
        | ((fpsr & 1) as u32)
        | ((((fpsr >> 7) & 1) as u32) << 1)
        | ((((fpsr >> 1) & 0xf) as u32) << 2)
}

/// Convert `mxcsr[5:0]` into ARM64EC `FPSR` cumulative sticky bits (`const` twin
/// of `ec_fp_env(mxcsr).1`).
#[inline(always)]
pub const fn mxcsr_sticky_to_fpsr(mxcsr: u32) -> u64 {
    ((mxcsr & 1) as u64) | ((((mxcsr >> 1) & 1) as u64) << 7) | ((((mxcsr >> 2) & 0xf) as u64) << 1)
}

/// Compute `(stored_mxcsr, want_fpsr)` when entering live-FPSR simulation mode.
///
/// When all SSE exceptions are masked (`(mxcsr & 0x1f80) == 0x1f80`), hardware
/// `FPSR` becomes the single live home for sticky status bits `[5:0]`, and
/// `stored_mxcsr` clears `[5:0]` so default `0x1f80` stays `0x1f80` (keeping
/// `direct_ec_stub`, `armor_ec_ret_fast`, `armor_ec_fast_enter`, and
/// `armor_ec_fast_exit` on their zero-ping-pong fast path). `Op::GetMxcsr`
/// still returns `stored_mxcsr | fold(FPSR)` exactly, while any explicit guest
/// `ldmxcsr` writing non-zero sticky bits leaves `CpuState.mxcsr != 0x1f80` and
/// triggers the exact slow sync.
///
/// When any SSE exception is unmasked (`(mxcsr & 0x1f80) != 0x1f80`), `glue::enter`
/// runs in `OFF_FP_ARMED = 1` save/zero/restore mode, so sticky bits stay in
/// `stored_mxcsr` and `want_fpsr` starts at `0`.
#[inline(always)]
pub const fn prepare_live_fpsr_entry(mxcsr: u32) -> (u32, u64) {
    if (mxcsr & 0x1f80) == 0x1f80 {
        (mxcsr & !0x3f, mxcsr_sticky_to_fpsr(mxcsr))
    } else {
        (mxcsr, 0)
    }
}

/// Decode unmasked MXCSR status flags into the Windows NTSTATUS code per
/// Windows x64 / Wine `signal_x86_64.c`.
pub fn decode_simd_fp_exception(mxcsr: u32) -> u32 {
    let active = (mxcsr & 0x3f) & !((mxcsr >> 7) & 0x3f);
    match active {
        0x01 => 0xC000_0090,                    // STATUS_FLOAT_INVALID_OPERATION
        0x02 => 0xC000_008D,                    // STATUS_FLOAT_DENORMAL_OPERAND
        0x04 => 0xC000_008E,                    // STATUS_FLOAT_DIVIDE_BY_ZERO
        0x08 => 0xC000_0091,                    // STATUS_FLOAT_OVERFLOW
        0x10 => 0xC000_0093,                    // STATUS_FLOAT_UNDERFLOW
        0x20 => 0xC000_008F,                    // STATUS_FLOAT_INEXACT_RESULT
        _ if active & 0x07 != 0 => 0xC000_02B4, // STATUS_FLOAT_MULTIPLE_FAULTS
        _ => 0xC000_02B5,                       // STATUS_FLOAT_MULTIPLE_TRAPS
    }
}

/// Check the ARM64EC code bitmap (1 bit per 4 KiB page) for `rip` on a bounded
/// slice. Addresses at or above `2^47` are never EC code.
pub fn is_ec_code_in_bitmap(bitmap: &[u8], rip: u64) -> bool {
    if rip >> 47 != 0 {
        return false;
    }
    let idx = (rip >> 15) as usize;
    let Some(&byte) = bitmap.get(idx) else {
        return false;
    };
    (byte >> ((rip >> 12) & 7)) & 1 != 0
}

/// Raw-pointer form of [`is_ec_code_in_bitmap`] for `PEB+0x368`, bounded to
/// `va_limit` (derived from the mapped size of `EcCodeBitMap` so 39-bit VA
/// hosts cannot read past a 16 MiB bitmap).
///
/// # Safety
/// If `map` is non-null, it must be readable for `[0, va_limit >> 15)`.
pub unsafe fn is_ec_code_raw_bounded(map: *const u8, va_limit: u64, rip: u64) -> bool {
    if map.is_null() || rip >= va_limit {
        return false;
    }
    // SAFETY: `rip < va_limit`, so `(rip >> 15) < (va_limit >> 15)` is readable.
    let byte = unsafe { *map.add((rip >> 15) as usize) };
    (byte >> ((rip >> 12) & 7)) & 1 != 0
}

/// Raw-pointer form of [`is_ec_code_in_bitmap`] for `PEB+0x368`.
///
/// # Safety
/// If `map` is non-null, it must cover the user address space `[0, 2^47)`.
pub unsafe fn is_ec_code_raw(map: *const u8, rip: u64) -> bool {
    // SAFETY: caller guarantees `map` covers `[0, 2^47)`.
    unsafe { is_ec_code_raw_bounded(map, 1u64 << 47, rip) }
}

/// Flag-free exact VA bound check matching `armor_route` / `armor_ec_fast_exit`:
/// for any `va_limit <= (1 << 47)`, returns `true` iff `rip < va_limit`.
///
/// Unlike a power-of-two shift guard, this does not floor non-power-of-two
/// bitmap mappings (e.g. `0xFFFF_F000` bytes on 48-bit VA or `0x00FF_F000` on
/// 39-bit VA, which cover high system DLLs above `1 << 46` or `1 << 38`).
pub const fn ec_bitmap_in_bounds(rip: u64, va_limit: u64) -> bool {
    (rip >> 47) == 0 && (rip.wrapping_sub(va_limit) >> 63) == 1
}

/// Reference model of `armor_reset_entry`'s stack selection: always keeps
/// `[stack_base - fast_frame_off .. stack_base)` untouched so the permanent
/// `glue::save` return frame can never be clobbered by exception handling.
/// Returns `None` when the current `sp` is already safely inside
/// `[stack_limit, stack_base - fast_frame_off]` (no switch needed).
pub const fn choose_reset_sp(
    sp: u64,
    stack_base: u64,
    stack_limit: u64,
    fast_frame_off: u64,
    in_sim: bool,
    host_sp: u64,
) -> Option<u64> {
    if stack_base <= fast_frame_off {
        return None;
    }
    let top = stack_base - fast_frame_off;
    if top <= stack_limit {
        return None;
    }
    if sp >= stack_limit && sp <= top {
        return None;
    }
    if in_sim {
        let min_safe = stack_limit.saturating_add(0x1000);
        if host_sp >= min_safe && host_sp <= top {
            return Some(host_sp & !15);
        }
    }
    Some(top)
}

/// Reference model of `armor_ec_call` / `direct_ec_stub` entry-thunk ABI
/// preparation: given guest `sp` right after x64 `CALL` (or misaligned inline
/// syscall) and the `ARMOR_X64_RET` (`0xc3`) page address, returns
/// `(ec_sp, x4, lr)` passed into the ARM64EC entry thunk:
/// - Aligned x64 caller (`sp % 16 == 8`): pops the 8-byte return address from
///   `[sp]` into `lr` and advances both `ec_sp` and `x4` by 8 (`ec_sp % 16 == 0`).
/// - Misaligned x64 caller (`sp % 16 == 0`): keeps `ec_sp = sp` (16-byte aligned,
///   with the return address still at `[ec_sp]`), sets `lr = x64_ret` so the
///   thunk returns through x64 `ret`, and still advances `x4 = sp + 8` so the
///   entry thunk reads stack arguments 5+ at `[x4, #0x20]` past the 32-byte home space.
pub fn prepare_ec_entry_thunk_call(
    sp: u64,
    x64_ret: u64,
    read_u64: impl Fn(u64) -> u64,
) -> (u64, u64, u64) {
    let x4 = sp.wrapping_add(8);
    if (sp & 8) != 0 {
        let lr = read_u64(sp);
        (x4, x4, lr)
    } else {
        (sp, x4, x64_ret)
    }
}

/// True when `sp` lies on this thread's emulator stack `[stack_limit, stack_base]`
/// (Case 7 / I8 fault detector in `armor_reset_inner`).
pub const fn is_emulator_stack_fault(sp: u64, stack_limit: u64, stack_base: u64) -> bool {
    stack_limit != 0 && stack_base > stack_limit && sp >= stack_limit && sp <= stack_base
}

/// True iff `code` is a guest memory/stack fault delivered inside translated
/// code (or a persistent direct-EC stub) that must recover exact guest state
/// through `fault_stub(pc)` (leaving simulation cleanly before raising).
pub const fn is_translated_fault_code(code: u64) -> bool {
    matches!(
        code,
        0xC000_0005 | STATUS_GUARD_PAGE_VIOLATION | STATUS_STACK_OVERFLOW
    )
}

/// Bit 31 of `emulator_data[2]` packed fault metadata: set iff Wine's
/// `EXCEPTION_RECORD.NumberParameters == 2` so `STATUS_STACK_OVERFLOW`
/// forwards `[kind, addr]` when Wine supplied them and sends 0 parameters
/// only when converted without parameters.
pub const FAULT_META_HAS_PARAMS: u64 = 1 << 31;

/// Pack `(code, kind, nparams)` for `emulator_data[2]` across fault-stub
/// recovery.
pub const fn pack_fault_meta(code: u32, kind: u64, nparams: u32) -> u64 {
    ((code as u64) << 32)
        | if nparams == 2 {
            FAULT_META_HAS_PARAMS
        } else {
            0
        }
        | (kind & 0x7fff_ffff)
}

/// Unpack `(code, kind, has_params)` from `emulator_data[2]`.
pub const fn unpack_fault_meta(meta: u64) -> (u32, u64, bool) {
    (
        (meta >> 32) as u32,
        meta & 0x7fff_ffff,
        (meta & FAULT_META_HAS_PARAMS) != 0,
    )
}

/// True iff `nt_raise_guest` may divert a pending suspend doorbell into
/// `NtContinue(ctx, 0)` (re-executing the faulting instruction upon resume).
///
/// One-shot / post-trap exceptions (`STATUS_GUARD_PAGE_VIOLATION`, whose
/// `PAGE_GUARD` bit was already cleared; `STATUS_STACK_OVERFLOW`, whose last
/// guard page was already cleared; `STATUS_SINGLE_STEP`, where `TF` was already
/// cleared and `RIP` points at the following instruction) and second-chance
/// raises (`__fastfail`) cannot be retried without permanently losing the
/// exception, so they must go directly to `NtRaiseException`.
pub const fn is_doorbell_retryable_exception(code: u32, first_chance: bool) -> bool {
    const STATUS_SINGLE_STEP: u32 = 0x8000_0004;
    if !first_chance {
        return false;
    }
    !matches!(
        code,
        x if x == STATUS_GUARD_PAGE_VIOLATION as u32
            || x == STATUS_STACK_OVERFLOW as u32
            || x == STATUS_SINGLE_STEP
    )
}

/// Validate a Wine `setup_raise_exception` frame at `cand` built for an SMC
/// write fault (or RAS guard-page fault when `allow_read_av` is true) in
/// translated code `[lo, hi)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_outer_jit_av_frame(
    cand: u64,
    guard_page: u64,
    stack_base: u64,
    lo: u64,
    hi: u64,
    allow_read_av: bool,
    read_u32: impl Fn(u64) -> Option<u32>,
    read_u64: impl Fn(u64) -> Option<u64>,
) -> Option<(u64, u64, u64)> {
    let min_committed = guard_page.checked_add(4096)?;
    if (cand & 15) != 0
        || cand < min_committed
        || cand.checked_add(WINE_EXC_FRAME_SIZE)? > stack_base
    {
        return None;
    }
    let pc1 = read_u64(cand + ARM_PC as u64)?;
    if !(lo..hi).contains(&pc1) {
        return None;
    }
    let sp1 = read_u64(cand + ARM_SP as u64)?;
    if sp1 < min_committed || (sp1 & !15).wrapping_sub(WINE_EXC_FRAME_SIZE) != cand {
        return None;
    }
    let rec1 = cand + WINE_EXC_REC_OFF;
    let code1 = read_u32(rec1)? as u64;
    let exc_addr1 = read_u64(rec1 + 0x10)?;
    let info0 = read_u64(rec1 + 0x20)?;
    let info1 = read_u64(rec1 + 0x28)?;
    let kind_ok = info0 == 1 || (allow_read_av && info0 == 0);
    if code1 == 0xC000_0005 && exc_addr1 == pc1 && kind_ok {
        Some((pc1, info0, info1))
    } else {
        None
    }
}

/// Validate a Wine `setup_raise_exception` frame at `cand` built for an SMC
/// write fault in translated code `[lo, hi)`.
pub fn validate_outer_smc_frame(
    cand: u64,
    guard_page: u64,
    stack_base: u64,
    lo: u64,
    hi: u64,
    read_u32: impl Fn(u64) -> Option<u32>,
    read_u64: impl Fn(u64) -> Option<u64>,
) -> Option<(u64, u64)> {
    let (pc1, _, info1) = validate_outer_jit_av_frame(
        cand, guard_page, stack_base, lo, hi, false, read_u32, read_u64,
    )?;
    Some((pc1, info1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use armor_runtime::flags::{ParkedFlags, mxcsr_from_ec};
    use armor_runtime::xstate::{CONTEXT_AMD64_XSTATE, XSTATE_AVX_BIT};

    #[repr(C, align(16))]
    struct Amd64CtxBuf([u8; 0x700]);

    fn rd32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }
    fn rd16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
    }
    fn rd64(b: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }
    fn rd128(b: &[u8], off: usize) -> u128 {
        u128::from_le_bytes(b[off..off + 16].try_into().unwrap())
    }
    fn wr32(b: &mut [u8], off: usize, v: u32) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn wr64(b: &mut [u8], off: usize, v: u64) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn wr128(b: &mut [u8], off: usize, v: u128) {
        b[off..off + 16].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn context_defaults_sets_expected_selectors_and_fp() {
        let mut buf = Amd64CtxBuf([0xaa; 0x700]);
        // SAFETY: `buf` is larger than `0x4d0` bytes and 16-byte aligned.
        unsafe { context_defaults(buf.0.as_mut_ptr()) };
        assert_eq!(rd32(&buf.0, CTX_FLAGS), CONTEXT_AMD64_FULL);
        assert_eq!(rd16(&buf.0, CTX_SEG_CS), 0x33);
        assert_eq!(rd16(&buf.0, CTX_SEG_CS + 2), 0x2b); // DS
        assert_eq!(rd16(&buf.0, CTX_SEG_CS + 4), 0x2b); // ES
        assert_eq!(rd16(&buf.0, CTX_SEG_CS + 6), 0x53); // FS
        assert_eq!(rd16(&buf.0, CTX_SEG_CS + 8), 0x2b); // GS
        assert_eq!(rd16(&buf.0, CTX_SEG_CS + 10), 0x2b); // SS
        assert_eq!(rd32(&buf.0, CTX_EFLAGS), 0x202);
        assert_eq!(rd32(&buf.0, CTX_MXCSR), 0x1f80);
        assert_eq!(rd16(&buf.0, CTX_FCW), 0x27f);
        assert_eq!(rd32(&buf.0, CTX_FXSAVE_MXCSR), 0x1f80);
    }

    #[test]
    fn load_and_pack_context_roundtrip_all_gprs_xmm_ymm_and_fp() {
        let mut ctx = Amd64CtxBuf([0; 0x700]);
        wr32(
            &mut ctx.0,
            CTX_FLAGS,
            CONTEXT_AMD64_FULL | CONTEXT_AMD64_XSTATE,
        );
        for i in 0..16 {
            wr64(
                &mut ctx.0,
                CTX_GPR + 8 * i,
                0x1000_0000_0000_0000 + i as u64 * 0x1111,
            );
        }
        wr64(&mut ctx.0, CTX_RIP, 0x0000_0001_4000_1234);
        // Set CF(0), PF(2), AF(4), ZF(6), SF(7), TF(8), DF(10), OF(11) + reserved bit 1
        let eflags = 0x2
            | (1 << 0)
            | (1 << 2)
            | (1 << 4)
            | (1 << 6)
            | (1 << 7)
            | (1 << 8)
            | (1 << 10)
            | (1 << 11);
        wr32(&mut ctx.0, CTX_EFLAGS, eflags);
        // Non-default MXCSR: FZ(15)=1, round-down RC(13)=1, DAZ(6)=1, all masked, ZE(2)|PE(5) sticky
        let mxcsr = 0x1f80 | (1 << 15) | (1 << 13) | (1 << 6) | (1 << 2) | (1 << 5);
        wr32(&mut ctx.0, CTX_MXCSR, mxcsr);
        for i in 0..16 {
            wr128(
                &mut ctx.0,
                CTX_XMM + 16 * i,
                ((i as u128 + 1) << 64) | (0xdead_0000 + i as u128),
            );
        }
        // Append CONTEXT_EX at 0x4d0 pointing to XSTATE at 0x500 (AVX upper halves at +0x40)
        // CONTEXT_EX: All(0..8), Legacy(8..16), XState(16..24): each (i32 offset, u32 length)
        let ex_off = 0x4d0usize;
        let xstate_off = 0x500usize;
        wr32(&mut ctx.0, ex_off, (-(ex_off as i32)) as u32); // All.Offset = -0x4d0
        wr32(&mut ctx.0, ex_off + 4, (xstate_off + 0x140) as u32); // All.Length
        wr32(&mut ctx.0, ex_off + 8, (-(ex_off as i32)) as u32); // Legacy.Offset
        wr32(&mut ctx.0, ex_off + 12, ex_off as u32); // Legacy.Length
        wr32(&mut ctx.0, ex_off + 16, (xstate_off - ex_off) as u32); // XState.Offset = 0x30
        wr32(&mut ctx.0, ex_off + 20, 0x140); // header (0x40) + 16*16 (0x100)
        wr64(&mut ctx.0, xstate_off, XSTATE_AVX_BIT); // Mask
        for i in 0..16 {
            wr128(
                &mut ctx.0,
                xstate_off + 0x40 + 16 * i,
                ((0xbeef_0000 + i as u128) << 64) | (i as u128 * 3 + 7),
            );
        }

        let mut st = CpuState::default();
        // SAFETY: `ctx` has a valid `CONTEXT` + `CONTEXT_EX` + `XSTATE` layout.
        unsafe { load_context(&mut st, ctx.0.as_ptr(), true) };

        assert_eq!(st.rip, 0x0000_0001_4000_1234);
        assert_eq!(st.mxcsr, mxcsr);
        assert_eq!(st.gpr[0], 0x1000_0000_0000_0000);
        assert_eq!(st.gpr[4], 0x1000_0000_0000_0000 + 4 * 0x1111);
        assert_eq!(st.ymm_hi[15], ((0xbeef_000fu128) << 64) | (15 * 3 + 7));

        let teb = 0x0000_0000_7ff0_0000u64;
        let (arm, full_flags) = pack_arm_context(&st, st.rip, teb, true);

        // ContextFlags must include FEX YMM state when AVX is enabled.
        assert_eq!(
            rd32(&arm.0, 0),
            CONTEXT_ARM64_FULL | CONTEXT_ARM64_FEX_YMMSTATE
        );
        // CPSR bits: N=SF(31), Z=ZF(30), C=CF(29), V=OF(28), AF(27), PF(26), TF(21).
        assert_eq!(
            rd32(&arm.0, 4),
            (1 << 31) | (1 << 30) | (1 << 29) | (1 << 28) | (1 << 27) | (1 << 26) | (1 << 21)
        );
        // Full flags preserve DF(10) even though CPSR drops DF!
        assert_ne!(full_flags & (1 << 10), 0);

        // Check every GPR lands in its exact ARM64EC home slot (SP at slot 31).
        for (i, r) in ASM_HOMES.iter().enumerate() {
            let slot = if *r == PReg::SP { 31 } else { r.0 as usize };
            assert_eq!(rd64(&arm.0, ARM_X0 + 8 * slot), st.gpr[i], "gpr[{i}]");
        }
        assert_eq!(rd64(&arm.0, ARM_X0 + 8 * 18), teb);
        assert_eq!(rd64(&arm.0, ARM_PC), st.rip);
        for i in 0..16 {
            assert_eq!(rd128(&arm.0, ARM_V0 + 16 * i), st.xmm[i], "xmm[{i}]");
            assert_eq!(
                rd128(&arm.0, ARM_V16_OFF + 16 * i),
                st.ymm_hi[i],
                "ymm_hi[{i}]"
            );
        }
        let fpcr = rd32(&arm.0, ARM_FPCR) as u64;
        let fpsr = rd32(&arm.0, ARM_FPSR) as u64;
        assert_eq!(mxcsr_from_ec(0x1f80, fpcr, fpsr), mxcsr);

        // AVX disabled: omits CONTEXT_ARM64_FEX_YMMSTATE and leaves v16..v31 zero.
        let (arm_no_avx, _) = pack_arm_context(&st, st.rip, teb, false);
        assert_eq!(rd32(&arm_no_avx.0, 0), CONTEXT_ARM64_FULL);
        for i in 0..16 {
            assert_eq!(rd128(&arm_no_avx.0, ARM_V16_OFF + 16 * i), 0);
        }
    }

    #[test]
    fn parked_flags_preserve_df_pf_af_ac_id_nt_across_arm64_exit_and_begin() {
        // Simulate an exit (exception/suspend) where Wine only round-trips NZCV
        // through ARM64 CPSR and drops DF(10), PF(2), AF(4), NT(14), AC(18), ID(21).
        let mut st = CpuState::default();
        let rip = 0x1_4000_5000u64;
        let rsp = 0x0010_ff00u64;
        st.gpr[4] = rsp;
        let orig_flags: u64 = 0x2
            | (1 << 0)
            | (1 << 2)
            | (1 << 4)
            | (1 << 7)
            | (1 << 10)
            | (1 << 14)
            | (1 << 18)
            | (1 << 21);
        load_flags(&mut st, orig_flags);

        let (_arm, full_flags) = pack_arm_context(&st, rip, 0x7ff0_0000, false);
        assert_eq!(full_flags, orig_flags);
        let mut parked = ParkedFlags::new();
        parked.park(rip, rsp, full_flags);

        // Wine returns through BeginSimulation with only NZCV + IF surviving (DF/PF/AF/NT/AC/ID cleared).
        let wine_eflags = 0x202 | (1 << 0) | (1 << 7);
        let restored = parked.resume(rip, rsp, wine_eflags);
        assert_eq!(restored, orig_flags);

        // Second resume consumes the parked entry (one-shot) and does not leak to later entries.
        assert_eq!(parked.resume(rip, rsp, wine_eflags), wine_eflags);

        // If a VEH modified RIP (or RSP), parked flags must NOT be applied.
        parked.park(rip, rsp, full_flags);
        assert_eq!(parked.resume(rip + 4, rsp, wine_eflags), wine_eflags);
    }

    #[test]
    fn decode_simd_fp_exception_maps_single_and_multiple_unmasked_flags() {
        // Mask all except IE(0) -> INVALID_OPERATION
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x01) << 7 | 0x01),
            0xC000_0090
        );
        // DE(1) -> DENORMAL_OPERAND
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x02) << 7 | 0x02),
            0xC000_008D
        );
        // ZE(2) -> DIVIDE_BY_ZERO
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x04) << 7 | 0x04),
            0xC000_008E
        );
        // OE(3) -> OVERFLOW
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x08) << 7 | 0x08),
            0xC000_0091
        );
        // UE(4) -> UNDERFLOW
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x10) << 7 | 0x10),
            0xC000_0093
        );
        // PE(5) -> INEXACT_RESULT
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x20) << 7 | 0x20),
            0xC000_008F
        );
        // Multiple faults (IE + DE unmasked, or ZE + PE unmasked) -> MULTIPLE_FAULTS
        assert_eq!(decode_simd_fp_exception(0x03), 0xC000_02B4);
        assert_eq!(decode_simd_fp_exception(0x24), 0xC000_02B4);
        // Multiple traps (OE + PE unmasked, no IE/DE/ZE) -> MULTIPLE_TRAPS
        assert_eq!(decode_simd_fp_exception(0x28), 0xC000_02B5);
        // Masked bits ignored: IE set & masked, ZE set & unmasked -> DIVIDE_BY_ZERO
        assert_eq!(
            decode_simd_fp_exception((0x3f ^ 0x04) << 7 | 0x05),
            0xC000_008E
        );
    }

    #[test]
    fn ec_bitmap_lookup_handles_page_bits_and_47bit_limit() {
        let mut map = [0u8; 16];
        // Page 0 -> bit 0 of byte 0; page 5 -> bit 5 of byte 0; page 11 -> bit 3 of byte 1
        map[0] = (1 << 0) | (1 << 5);
        map[1] = 1 << 3;
        assert!(is_ec_code_in_bitmap(&map, 0x0000));
        assert!(is_ec_code_in_bitmap(&map, 0x0fff));
        assert!(!is_ec_code_in_bitmap(&map, 0x1000));
        assert!(is_ec_code_in_bitmap(&map, 5 * 0x1000 + 0x123));
        assert!(is_ec_code_in_bitmap(&map, 11 * 0x1000 + 0x4));
        assert!(!is_ec_code_in_bitmap(&map, 12 * 0x1000));
        // Out of slice bounds
        assert!(!is_ec_code_in_bitmap(&map, 16 * 8 * 0x1000));
        // Above 47-bit VA limit (even if raw pointer were checked)
        assert!(!is_ec_code_in_bitmap(&map, 1u64 << 47));
        assert!(!is_ec_code_in_bitmap(&map, u64::MAX));
        // SAFETY: null pointer is explicitly checked before dereference.
        assert!(!unsafe { is_ec_code_raw(core::ptr::null(), 0x1000) });
    }

    #[test]
    fn validate_outer_smc_frame_accepts_valid_and_rejects_corrupt() {
        let guard_page = 0x0020_1000u64;
        let min_committed = guard_page + 0x1000; // 0x20_2000
        let stack_base = 0x0021_0000u64;
        let jit_lo = 0x1000_0000u64;
        let jit_hi = 0x2000_0000u64;

        let sp1 = 0x0020_2808u64; // misaligned by 8; (sp1 & !15) - 0x470 = 0x20_2390
        let cand = (sp1 & !15) - WINE_EXC_FRAME_SIZE;
        let pc1 = 0x1000_4320u64;
        let smc_addr = 0x0001_4000_9990u64;

        let mut stack = vec![0u8; (stack_base - min_committed) as usize];
        let off = (cand - min_committed) as usize;
        wr64(&mut stack, off + ARM_PC, pc1);
        wr64(&mut stack, off + ARM_SP, sp1);
        let rec_off = off + WINE_EXC_REC_OFF as usize;
        wr32(&mut stack, rec_off, 0xC000_0005);
        wr64(&mut stack, rec_off + 0x10, pc1);
        wr64(&mut stack, rec_off + 0x20, 1); // write AV
        wr64(&mut stack, rec_off + 0x28, smc_addr);

        let r32 = |a: u64| -> Option<u32> {
            let i = usize::try_from(a.checked_sub(min_committed)?).ok()?;
            Some(rd32(&stack, i))
        };
        let r64 = |a: u64| -> Option<u64> {
            let i = usize::try_from(a.checked_sub(min_committed)?).ok()?;
            Some(rd64(&stack, i))
        };

        assert_eq!(
            validate_outer_smc_frame(cand, guard_page, stack_base, jit_lo, jit_hi, r32, r64),
            Some((pc1, smc_addr))
        );
        // Misaligned cand rejected
        assert_eq!(
            validate_outer_smc_frame(cand + 8, guard_page, stack_base, jit_lo, jit_hi, r32, r64),
            None
        );
        // Below min_committed rejected
        assert_eq!(
            validate_outer_smc_frame(guard_page, guard_page, stack_base, jit_lo, jit_hi, r32, r64),
            None
        );
        // PC outside JIT range rejected
        assert_eq!(
            validate_outer_smc_frame(
                cand,
                guard_page,
                stack_base,
                jit_hi,
                jit_hi + 0x1000,
                r32,
                r64
            ),
            None
        );
        // Read AV (info0 == 0) rejected
        wr64(&mut stack, rec_off + 0x20, 0);
        let r32b = |a: u64| -> Option<u32> {
            let i = usize::try_from(a.checked_sub(min_committed)?).ok()?;
            Some(rd32(&stack, i))
        };
        let r64b = |a: u64| -> Option<u64> {
            let i = usize::try_from(a.checked_sub(min_committed)?).ok()?;
            Some(rd64(&stack, i))
        };
        assert_eq!(
            validate_outer_smc_frame(cand, guard_page, stack_base, jit_lo, jit_hi, r32b, r64b),
            None
        );
        // Read AV accepted when `allow_read_av` is true (nested RAS guard-page underflow).
        assert_eq!(
            validate_outer_jit_av_frame(
                cand, guard_page, stack_base, jit_lo, jit_hi, true, r32b, r64b
            ),
            Some((pc1, 0, smc_addr))
        );
    }

    #[test]
    fn reset_sp_always_preserves_fast_frame_off() {
        let base = 0x1_0020_0000u64;
        let limit = 0x1_001c_0000u64;
        let off = 256u64;
        let top = base - off;
        let guest_sp = 0x0165_f000u64;
        // InSimulation == 0 (caught exception / SetThreadName / C++ throw): must NOT use `base`.
        assert_eq!(
            choose_reset_sp(guest_sp, base, limit, off, false, 0),
            Some(top)
        );
        // InSimulation == 1 with host_sp == 0 or OOB: falls back to `top`, not `base`.
        assert_eq!(
            choose_reset_sp(guest_sp, base, limit, off, true, 0),
            Some(top)
        );
        assert_eq!(
            choose_reset_sp(guest_sp, base, limit, off, true, base - 16),
            Some(top)
        );
        // InSimulation == 1 with valid host_sp below `top`: uses aligned `host_sp`.
        assert_eq!(
            choose_reset_sp(guest_sp, base, limit, off, true, base - 520),
            Some((base - 520) & !15)
        );
        // Already safely on emulator stack below `top`: no switch needed.
        assert_eq!(
            choose_reset_sp(base - 1024, base, limit, off, false, 0),
            None
        );
        // Inside the reserved FAST_FRAME_OFF header itself: switches down to `top`.
        assert_eq!(
            choose_reset_sp(base - 64, base, limit, off, false, 0),
            Some(top)
        );
    }

    #[test]
    fn ec_bitmap_va_bound_guards_39bit_and_48bit_hosts() {
        // Non-power-of-two 48-bit bitmap (4 GiB - 4 KiB) must cover DLLs above 1<<46.
        let lim48 = 0xFFFF_F000u64 << 15;
        assert!(ec_bitmap_in_bounds(0x0000_6fff_ff34_8d80, lim48));
        assert!(ec_bitmap_in_bounds(lim48 - 1, lim48));
        assert!(!ec_bitmap_in_bounds(lim48, lim48));
        assert!(!ec_bitmap_in_bounds(1u64 << 47, lim48));
        assert!(!ec_bitmap_in_bounds(u64::MAX, lim48));
        // Non-power-of-two 39-bit bitmap (16 MiB - 4 KiB) must cover DLLs above 1<<38
        // while rejecting OOB addresses >= 0x80_0000_0000.
        let lim39 = 0x00FF_F000u64 << 15;
        assert!(ec_bitmap_in_bounds(0x0000_006f_ffff_0000, lim39));
        assert!(ec_bitmap_in_bounds(lim39 - 1, lim39));
        assert!(!ec_bitmap_in_bounds(lim39, lim39));
        assert!(!ec_bitmap_in_bounds(0x80_0000_0000, lim39));
        // Full 2^47 ceiling.
        let lim_max = 1u64 << 47;
        assert!(ec_bitmap_in_bounds(lim_max - 1, lim_max));
        assert!(!ec_bitmap_in_bounds(lim_max, lim_max));
        assert!(!ec_bitmap_in_bounds(0, 0));
        let buf = [0xffu8; 64];
        let lim = 64u64 << 15;
        // SAFETY: `buf` covers `[0, lim >> 15)` (64 bytes).
        assert!(unsafe { is_ec_code_raw_bounded(buf.as_ptr(), lim, 0x1000) });
        // SAFETY: `rip >= lim` returns false without dereferencing.
        assert!(!unsafe { is_ec_code_raw_bounded(buf.as_ptr(), lim, lim) });
        // SAFETY: `rip >= lim` returns false without dereferencing.
        assert!(!unsafe { is_ec_code_raw_bounded(buf.as_ptr(), lim, 0x80_0000_0000) });
        // SAFETY: null pointer returns false without dereferencing.
        assert!(!unsafe { is_ec_code_raw_bounded(core::ptr::null(), lim, 0x1000) });
    }

    #[test]
    fn emulator_stack_fault_detector() {
        let limit = 0x1_001c_0000u64;
        let base = 0x1_0020_0000u64;
        assert!(is_emulator_stack_fault(0x1_001f_daf0, limit, base));
        assert!(!is_emulator_stack_fault(0x0165_f000, limit, base));
        assert!(!is_emulator_stack_fault(0x1_001f_daf0, 0, base));
    }

    #[test]
    fn live_fpsr_entry_preserves_sticky_bits_and_keeps_default_mxcsr_fast() {
        // Exhaustive check: `mxcsr_sticky_to_fpsr` agrees with `ec_fp_env(mx).1`
        // and `fold_fpsr_to_mxcsr` is an exact inverse across all 6 sticky bits.
        for sticky in 0..=0x3fu32 {
            let mx = 0x1f80 | sticky;
            let (_, ec_fpsr) = ec_fp_env(mx);
            assert_eq!(mxcsr_sticky_to_fpsr(mx), ec_fpsr, "sticky={sticky:#x}");
            let (stored, want_fpsr) = prepare_live_fpsr_entry(mx);
            // Default MXCSR stays `0x1f80` so fast-path `eor w12, w11, #0x1f80` hits!
            assert_eq!(stored, 0x1f80, "sticky={sticky:#x}");
            assert_eq!(want_fpsr, ec_fpsr, "sticky={sticky:#x}");
            // `Op::GetMxcsr` (`stored | fold(FPSR)`) recovers the exact sticky bits.
            assert_eq!(fold_fpsr_to_mxcsr(stored, want_fpsr), mx);
        }
        // Persistent EC stub SEH fault path: folding `arm.Fpsr` (including IDC->DE
        // and IXC->PE) into stripped `st.mxcsr == 0x1f80` reconstructs exact MXCSR.
        let arm_fpsr = (1u64 << 0) | (1u64 << 4) | (1u64 << 7); // IOC | IXC | IDC
        assert_eq!(fold_fpsr_to_mxcsr(0x1f80, arm_fpsr), 0x1f80 | 0x23);
        // Explicit `ldmxcsr` with non-zero sticky bits sets `CpuState.mxcsr = 0x1fa0`
        // and clears hardware `FPSR = 0`: `mxcsr != 0x1f80` forces the exact slow
        // boundary sync, and folding `FPSR = 0` preserves `0x1fa0`.
        let explicit_ldmxcsr = 0x1fa0u32;
        assert_ne!(explicit_ldmxcsr, 0x1f80);
        assert_eq!(fold_fpsr_to_mxcsr(explicit_ldmxcsr, 0), explicit_ldmxcsr);
        // Non-default rounding/FTZ/DAZ with all masked: strips sticky bits into FPSR
        // while keeping `stored != 0x1f80` so FPCR slow sync still runs.
        let (stored_ftz, fpsr_ftz) = prepare_live_fpsr_entry(0x9fa5);
        assert_eq!(stored_ftz, 0x9f80);
        assert_eq!(fold_fpsr_to_mxcsr(stored_ftz, fpsr_ftz), 0x9fa5);
        // Unmasked exceptions (`(mx & 0x1f80) != 0x1f80`): keep sticky bits in
        // `CpuState.mxcsr` and start host FPSR at 0 for `OFF_FP_ARMED = 1`.
        let (stored_unmasked, fpsr_unmasked) = prepare_live_fpsr_entry(0x1f00 | 0x25);
        assert_eq!(stored_unmasked, 0x1f25);
        assert_eq!(fpsr_unmasked, 0);
    }

    #[test]
    fn translated_fault_codes_and_doorbell_retryability() {
        assert!(is_translated_fault_code(0xC000_0005));
        assert!(is_translated_fault_code(STATUS_GUARD_PAGE_VIOLATION));
        assert!(is_translated_fault_code(STATUS_STACK_OVERFLOW));
        assert!(!is_translated_fault_code(STATUS_DATATYPE_MISALIGNMENT));
        assert!(!is_translated_fault_code(0xC000_001D));

        // Retryable first-chance exceptions may park via NtContinue on doorbell.
        assert!(is_doorbell_retryable_exception(0xC000_0005, true)); // ACCESS_VIOLATION
        assert!(is_doorbell_retryable_exception(0xC000_0094, true)); // INT_DIVIDE_BY_ZERO
        assert!(is_doorbell_retryable_exception(0xC000_001D, true)); // ILLEGAL_INSTRUCTION
        assert!(is_doorbell_retryable_exception(0x8000_0003, true)); // BREAKPOINT

        // One-shot / post-trap / non-first-chance exceptions must never be
        // converted to NtContinue, or the exception is permanently lost.
        assert!(!is_doorbell_retryable_exception(
            STATUS_GUARD_PAGE_VIOLATION as u32,
            true
        ));
        assert!(!is_doorbell_retryable_exception(
            STATUS_STACK_OVERFLOW as u32,
            true
        ));
        assert!(!is_doorbell_retryable_exception(0x8000_0004, true)); // SINGLE_STEP
        assert!(!is_doorbell_retryable_exception(0xC000_0409, false)); // __fastfail
        assert!(!is_doorbell_retryable_exception(0xC000_0005, false));

        // Fault metadata preserves 2-param vs 0-param STATUS_STACK_OVERFLOW records.
        let m2 = pack_fault_meta(STATUS_STACK_OVERFLOW as u32, 1, 2);
        assert_eq!(
            unpack_fault_meta(m2),
            (STATUS_STACK_OVERFLOW as u32, 1, true)
        );
        let m0 = pack_fault_meta(STATUS_STACK_OVERFLOW as u32, 0, 0);
        assert_eq!(
            unpack_fault_meta(m0),
            (STATUS_STACK_OVERFLOW as u32, 0, false)
        );
        let av = pack_fault_meta(0xC000_0005, 8, 2);
        assert_eq!(unpack_fault_meta(av), (0xC000_0005, 8, true));
    }

    #[test]
    fn ec_entry_thunk_call_preserves_5_6_8_stack_args_aligned_and_misaligned() {
        const X64_RET: u64 = 0x7ff7_9999_0000;
        const RET_ADDR: u64 = 0x0001_4000_5678;
        const STACK_BASE: u64 = 0x0010_0000;

        for arity in [5usize, 6, 8] {
            for misaligned in [false, true] {
                let mut mem = [0u8; 0x200];
                // Pre-CALL RSP: 16-byte aligned for standard x64 callers,
                // 8-mod-16 for misaligned callers (e.g. Denuvo inline syscalls).
                let pre_call_rsp = STACK_BASE + if misaligned { 0x88 } else { 0x80 };
                let post_call_rsp = pre_call_rsp - 8;
                assert_eq!(post_call_rsp & 15, if misaligned { 0 } else { 8 });

                let write64 = |buf: &mut [u8], va: u64, val: u64| {
                    let off = (va - STACK_BASE) as usize;
                    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
                };
                let read64 = |buf: &[u8], va: u64| -> u64 {
                    let off = (va - STACK_BASE) as usize;
                    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
                };

                // Push return address at [post_call_rsp].
                write64(&mut mem, post_call_rsp, RET_ADDR);
                // Poison the 32-byte x64 home space [pre_call_rsp + 0x00..0x20)
                // so an off-by-8 x4 shift immediately reads poison instead of arg 5.
                for slot in 0..4u64 {
                    write64(
                        &mut mem,
                        pre_call_rsp + slot * 8,
                        0xdead_beef_0000_0000 | slot,
                    );
                }
                // Populate stack arguments 5..=arity at [pre_call_rsp + 0x20..].
                for idx in 4..arity {
                    let arg_val =
                        0x5000_0000_0000_0000u64 | ((arity as u64) << 8) | (idx as u64 + 1);
                    write64(
                        &mut mem,
                        pre_call_rsp + 0x20 + ((idx - 4) as u64) * 8,
                        arg_val,
                    );
                }

                let (ec_sp, x4, lr) =
                    prepare_ec_entry_thunk_call(post_call_rsp, X64_RET, |va| read64(&mem, va));

                // ARM64EC entry thunk always receives a 16-byte aligned SP.
                assert_eq!(ec_sp & 15, 0, "arity={arity} misaligned={misaligned}");
                // x4 always points to the 32-byte home space above the return address.
                assert_eq!(x4, pre_call_rsp, "arity={arity} misaligned={misaligned}");

                // Entry thunk reads stack arguments 5..=arity from [x4 + 0x20..].
                for idx in 4..arity {
                    let got = read64(&mem, x4 + 0x20 + ((idx - 4) as u64) * 8);
                    let want = 0x5000_0000_0000_0000u64 | ((arity as u64) << 8) | (idx as u64 + 1);
                    assert_eq!(
                        got,
                        want,
                        "arg {} shifted (arity={arity} misaligned={misaligned})",
                        idx + 1
                    );
                }

                // Verify clean return: aligned returns directly to RET_ADDR;
                // misaligned returns via X64_RET (`ret`), popping [ec_sp] -> RET_ADDR
                // and restoring RSP to pre_call_rsp.
                if misaligned {
                    assert_eq!(lr, X64_RET);
                    assert_eq!(ec_sp, post_call_rsp);
                    let popped_ret = read64(&mem, ec_sp);
                    let restored_rsp = ec_sp + 8;
                    assert_eq!(popped_ret, RET_ADDR);
                    assert_eq!(restored_rsp, pre_call_rsp);
                } else {
                    assert_eq!(lr, RET_ADDR);
                    assert_eq!(ec_sp, pre_call_rsp);
                }
            }
        }
    }
}
