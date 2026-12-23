//! Win32 `WOW64_CONTEXT` (the i386 `CONTEXT`, 0x2cc bytes) and its
//! conversion to and from Armor's [`CpuState`].
//!
//! Layout: Wine `include/winnt.h` (`WOW64_CONTEXT`, `WOW64_FLOATING_SAVE_AREA`,
//! `XSAVE_FORMAT`). Register map (32-bit guest in a 64-bit `CpuState`):
//!
//! | `WOW64_CONTEXT` | `CpuState` |
//! |---|---|
//! | `Eax Ecx Edx Ebx`, `Ebp Esi Edi` | `gpr[0..4]`, `gpr[5..8]` (x86 order, zero-extended) |
//! | `Esp` | `gpr[12]` ([`armor_core::state::X86_ESP`], `CpuState::esp`) |
//! | — | `gpr[4]`: the host stack the glue loads into SP; never read or written here |
//! | `Eip` | `rip` |
//! | `EFlags` | `nzcv`, `pf`, `af`, `df`, `eflags_sys` ([`armor_runtime::flags`]) |
//! | `FloatSave` / FXSAVE x87 | `x87_st` (f64 bits, physical slots), `x87_fcw/fsw/ftw` |
//! | FXSAVE `MxCsr`, `XmmRegisters[0..8]` | `mxcsr`, `xmm[0..8]` |
//! | `Seg*`, `Dr*`, x87 error pointers | [`X86Extra`] (not in `CpuState`) |
//!
//! FS base (the 32-bit TEB) is not part of the context: the simulator sets
//! `seg_base[0]` from the TEB's `WowTebOffset`.

use armor_core::state::CpuState;
use armor_core::x87::{f64_to_f80, f80_to_f64};
use armor_runtime::flags::{load_flags, store_flags};

/// `ContextFlags` bits (`WOW64_CONTEXT_*`).
pub mod flags {
    pub const I386: u32 = 0x0001_0000;
    pub const CONTROL: u32 = I386 | 0x01;
    pub const INTEGER: u32 = I386 | 0x02;
    pub const SEGMENTS: u32 = I386 | 0x04;
    pub const FLOATING_POINT: u32 = I386 | 0x08;
    pub const DEBUG_REGISTERS: u32 = I386 | 0x10;
    pub const EXTENDED_REGISTERS: u32 = I386 | 0x20;
    pub const XSTATE: u32 = I386 | 0x40;
    pub const FULL: u32 = CONTROL | INTEGER | SEGMENTS;
    pub const ALL: u32 = FULL | FLOATING_POINT | DEBUG_REGISTERS | EXTENDED_REGISTERS;
    pub const ALL_XSTATE: u32 = ALL | XSTATE;
}

/// `WOW64_FLOATING_SAVE_AREA` (FNSAVE image, 112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatingSaveArea {
    pub control_word: u32,
    pub status_word: u32,
    pub tag_word: u32,
    pub error_offset: u32,
    pub error_selector: u32,
    pub data_offset: u32,
    pub data_selector: u32,
    /// ST(0)..ST(7), 10 bytes each, in stack order.
    pub register_area: [u8; 80],
    pub cr0_npx_state: u32,
}

/// `WOW64_CONTEXT` (716 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wow64Context {
    pub context_flags: u32,
    pub dr0: u32,
    pub dr1: u32,
    pub dr2: u32,
    pub dr3: u32,
    pub dr6: u32,
    pub dr7: u32,
    pub float_save: FloatingSaveArea,
    pub seg_gs: u32,
    pub seg_fs: u32,
    pub seg_es: u32,
    pub seg_ds: u32,
    pub edi: u32,
    pub esi: u32,
    pub ebx: u32,
    pub edx: u32,
    pub ecx: u32,
    pub eax: u32,
    pub ebp: u32,
    pub eip: u32,
    pub seg_cs: u32,
    pub eflags: u32,
    pub esp: u32,
    pub seg_ss: u32,
    /// FXSAVE image ([`fx`] offsets).
    pub extended_registers: [u8; 512],
}

pub const WOW64_CONTEXT_SIZE: usize = 0x2cc;

impl Wow64Context {
    pub const fn zeroed() -> Wow64Context {
        Wow64Context {
            context_flags: 0,
            dr0: 0,
            dr1: 0,
            dr2: 0,
            dr3: 0,
            dr6: 0,
            dr7: 0,
            float_save: FloatingSaveArea {
                control_word: 0,
                status_word: 0,
                tag_word: 0,
                error_offset: 0,
                error_selector: 0,
                data_offset: 0,
                data_selector: 0,
                register_area: [0; 80],
                cr0_npx_state: 0,
            },
            seg_gs: 0,
            seg_fs: 0,
            seg_es: 0,
            seg_ds: 0,
            edi: 0,
            esi: 0,
            ebx: 0,
            edx: 0,
            ecx: 0,
            eax: 0,
            ebp: 0,
            eip: 0,
            seg_cs: 0,
            eflags: 0,
            esp: 0,
            seg_ss: 0,
            extended_registers: [0; 512],
        }
    }
}

/// `XSAVE_FORMAT` (FXSAVE legacy area) byte offsets inside `ExtendedRegisters`.
pub mod fx {
    pub const FCW: usize = 0x00;
    pub const FSW: usize = 0x02;
    /// Abridged tag: one bit per physical register, 1 = not empty.
    pub const FTW: usize = 0x04;
    pub const FOP: usize = 0x06;
    pub const FIP: usize = 0x08;
    pub const FCS: usize = 0x0c;
    pub const FDP: usize = 0x10;
    pub const FDS: usize = 0x14;
    pub const MXCSR: usize = 0x18;
    pub const MXCSR_MASK: usize = 0x1c;
    /// ST(0)..ST(7) (10 bytes used of each 16-byte slot), stack order.
    pub const ST0: usize = 0x20;
    pub const XMM0: usize = 0xa0;
}

/// 32-bit guest state the context carries but `CpuState` doesn't: segment
/// selectors, debug registers, x87 error pointers. Kept per thread by the
/// simulator and round-tripped verbatim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86Extra {
    pub gs: u16,
    pub fs: u16,
    pub es: u16,
    pub ds: u16,
    pub cs: u16,
    pub ss: u16,
    /// Dr0, Dr1, Dr2, Dr3, Dr6, Dr7.
    pub dr: [u32; 6],
    pub fpu_ip: u32,
    pub fpu_cs: u16,
    pub fpu_op: u16,
    pub fpu_dp: u32,
    pub fpu_ds: u16,
    pub cr0_npx: u32,
    pub mxcsr_mask: u32,
}

impl X86Extra {
    /// Wine's WoW64 i386 selectors (`cs 0x23`, `ds/es/ss/gs 0x2b`, `fs 0x53`).
    pub const WOW64: X86Extra = X86Extra {
        gs: 0x2b,
        fs: 0x53,
        es: 0x2b,
        ds: 0x2b,
        cs: 0x23,
        ss: 0x2b,
        dr: [0; 6],
        fpu_ip: 0,
        fpu_cs: 0,
        fpu_op: 0,
        fpu_dp: 0,
        fpu_ds: 0,
        cr0_npx: 0,
        mxcsr_mask: 0xffff,
    };
}

impl Default for X86Extra {
    fn default() -> Self {
        X86Extra::WOW64
    }
}

/// x86 GPR indexes in `CpuState::gpr` (`Mode::X86`: ESP has its own slot).
pub mod gpr {
    pub const EAX: usize = 0;
    pub const ECX: usize = 1;
    pub const EDX: usize = 2;
    pub const EBX: usize = 3;
    /// `armor_core::state::X86_ESP`; slot 4 is the host stack.
    pub const ESP: usize = armor_core::state::X86_ESP;
    pub const EBP: usize = 5;
    pub const ESI: usize = 6;
    pub const EDI: usize = 7;
    /// The slot the runtime glue loads into hardware SP.
    pub const HOST_SP: usize = 4;
    /// The eight 32-bit GPRs in x86 encoding order.
    pub const ALL: [usize; 8] = [EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI];
}

/// EFLAGS.IF: always set in user mode; `CpuState` doesn't model it.
const EFLAGS_IF: u32 = 1 << 9;

fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn wr16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn wr32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

/// x87 TOP (status word bits 13:11).
fn top(fsw: u16) -> usize {
    ((fsw >> 11) & 7) as usize
}

/// Physical slot of ST(`i`).
fn phys(fsw: u16, i: usize) -> usize {
    (top(fsw) + i) & 7
}

/// ST(`i`) as an 80-bit image (`f64` → binary80 is exact).
fn st_f80(st: &CpuState, i: usize) -> [u8; 10] {
    let (m, se) = f64_to_f80(st.x87_st[phys(st.x87_fsw, i)]);
    let mut out = [0u8; 10];
    out[..8].copy_from_slice(&m.to_le_bytes());
    out[8..].copy_from_slice(&se.to_le_bytes());
    out
}

/// Load ST(`i`) from an 80-bit image, rounding with the FCW's RC.
fn set_st_f80(st: &mut CpuState, i: usize, b: &[u8]) {
    let m = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let se = rd16(b, 8);
    let rc = ((st.x87_fcw >> 10) & 3) as u8;
    let p = phys(st.x87_fsw, i);
    st.x87_st[p] = f80_to_f64(m, se, rc);
}

/// FXSAVE's abridged tag (1 bit per physical register, 1 = in use) from
/// the full 2-bit tag word.
pub fn abridged_tag(ftw: u16) -> u8 {
    (0..8).fold(0u8, |a, p| {
        if (ftw >> (2 * p)) & 3 != 3 {
            a | 1 << p
        } else {
            a
        }
    })
}

/// The full tag word from an abridged one: in-use registers read as valid
/// (`00`), which is all `CpuState` tracks.
pub fn expand_tag(abridged: u8) -> u16 {
    (0..8).fold(0u16, |a, p| {
        if abridged & (1 << p) == 0 {
            a | 3 << (2 * p)
        } else {
            a
        }
    })
}

/// FNSAVE's tag word: per physical register `11` empty, else classified
/// from its 80-bit value (`01` zero, `10` special, `00` valid).
pub fn fnsave_tag_word(st: &CpuState) -> u16 {
    if st.x87_ftw == 0xffff {
        return 0xffff;
    }
    let mut tw = 0u16;
    for p in 0..8 {
        let tag = if (st.x87_ftw >> (2 * p)) & 3 == 3 {
            3
        } else {
            let (m, se) = f64_to_f80(st.x87_st[p]);
            classify_f80_tag(m, se)
        };
        tw |= tag << (2 * p);
    }
    tw
}

#[inline]
fn classify_f80_tag(m: u64, se: u16) -> u16 {
    let exp = se & 0x7fff;
    if exp == 0 && m == 0 {
        1
    } else if exp == 0x7fff || exp == 0 || m >> 63 == 0 {
        2
    } else {
        0
    }
}

/// `WOW64_CONTEXT` → `CpuState` for the groups in `which` (a `ContextFlags`
/// value). When both x87 sources are present the FXSAVE image wins (it also
/// carries SSE).
pub fn load(ctx: &Wow64Context, which: u32, st: &mut CpuState, x: &mut X86Extra) {
    if which & flags::I386 == 0 {
        return;
    }
    let has = |f: u32| which & f == f;
    if has(flags::CONTROL) {
        st.gpr[gpr::EBP] = ctx.ebp as u64;
        st.rip = ctx.eip as u64;
        x.cs = ctx.seg_cs as u16;
        load_flags(st, ctx.eflags as u64);
        st.gpr[gpr::ESP] = ctx.esp as u64;
        x.ss = ctx.seg_ss as u16;
    }
    if has(flags::INTEGER) {
        st.gpr[gpr::EDI] = ctx.edi as u64;
        st.gpr[gpr::ESI] = ctx.esi as u64;
        st.gpr[gpr::EBX] = ctx.ebx as u64;
        st.gpr[gpr::EDX] = ctx.edx as u64;
        st.gpr[gpr::ECX] = ctx.ecx as u64;
        st.gpr[gpr::EAX] = ctx.eax as u64;
    }
    if has(flags::SEGMENTS) {
        x.gs = ctx.seg_gs as u16;
        x.fs = ctx.seg_fs as u16;
        x.es = ctx.seg_es as u16;
        x.ds = ctx.seg_ds as u16;
    }
    if has(flags::DEBUG_REGISTERS) {
        x.dr = [ctx.dr0, ctx.dr1, ctx.dr2, ctx.dr3, ctx.dr6, ctx.dr7];
    }
    if has(flags::EXTENDED_REGISTERS) {
        load_fxsave(&ctx.extended_registers, st, x);
    } else if has(flags::FLOATING_POINT) {
        load_fnsave(&ctx.float_save, st, x);
    }
}

/// `CpuState` → `WOW64_CONTEXT` for the groups in `which`. `ContextFlags`
/// itself is left alone (the CPU area keeps its own).
pub fn store(st: &CpuState, x: &X86Extra, which: u32, ctx: &mut Wow64Context) {
    if which & flags::I386 == 0 {
        return;
    }
    let has = |f: u32| which & f == f;
    if has(flags::CONTROL) {
        ctx.ebp = st.gpr[gpr::EBP] as u32;
        ctx.eip = st.rip as u32;
        ctx.seg_cs = x.cs as u32;
        ctx.eflags = store_flags(st) as u32 | EFLAGS_IF;
        ctx.esp = st.gpr[gpr::ESP] as u32;
        ctx.seg_ss = x.ss as u32;
    }
    if has(flags::INTEGER) {
        ctx.edi = st.gpr[gpr::EDI] as u32;
        ctx.esi = st.gpr[gpr::ESI] as u32;
        ctx.ebx = st.gpr[gpr::EBX] as u32;
        ctx.edx = st.gpr[gpr::EDX] as u32;
        ctx.ecx = st.gpr[gpr::ECX] as u32;
        ctx.eax = st.gpr[gpr::EAX] as u32;
    }
    if has(flags::SEGMENTS) {
        ctx.seg_gs = x.gs as u32;
        ctx.seg_fs = x.fs as u32;
        ctx.seg_es = x.es as u32;
        ctx.seg_ds = x.ds as u32;
    }
    if has(flags::DEBUG_REGISTERS) {
        [ctx.dr0, ctx.dr1, ctx.dr2, ctx.dr3, ctx.dr6, ctx.dr7] = x.dr;
    }
    match (has(flags::FLOATING_POINT), has(flags::EXTENDED_REGISTERS)) {
        (true, true) => {
            store_fpu_both(st, x, &mut ctx.float_save, &mut ctx.extended_registers);
        }
        (true, false) => store_fnsave(st, x, &mut ctx.float_save),
        (false, true) => store_fxsave(st, x, &mut ctx.extended_registers),
        (false, false) => {}
    }
}

/// Raw-pointer `WOW64_CONTEXT` (+ optional trailing `CONTEXT_EX` / `XSTATE`)
/// → `CpuState`. Takes a raw pointer rather than `&Wow64Context` so Rust
/// provenance covers the `CONTEXT_EX` and `XSTATE` chunks immediately after
/// `ctx + 0x2cc`.
///
/// # Safety
/// `ctx` must point to a readable `WOW64_CONTEXT`; when `avx` is true and
/// `which` includes `flags::XSTATE` and `ctx.context_flags` includes
/// `flags::XSTATE`, the trailing `CONTEXT_EX` and its `All` buffer must also be
/// readable.
pub unsafe fn load_area(
    ctx: *const Wow64Context,
    which: u32,
    avx: bool,
    st: &mut CpuState,
    x: &mut X86Extra,
) {
    // SAFETY: caller guarantees `ctx` points to a readable `WOW64_CONTEXT`.
    load(unsafe { &*ctx }, which, st, x);
    if avx && (which & flags::XSTATE) == flags::XSTATE {
        // SAFETY: raw `ctx` provenance extends past `0x2cc` into `CONTEXT_EX`/`XSTATE`.
        let hi = unsafe { armor_runtime::xstate::load_wow64_xstate_ymm_hi(ctx as *const u8, true) };
        st.ymm_hi[..8].copy_from_slice(&hi);
        st.ymm_hi[8..].fill(0);
        // Mark YMM upper halves dirty so lazy `zero_ymm_hi` (`vzeroupper`) does not skip zeroing.
        st.ymm_dirty();
    }
}

/// `CpuState` → raw-pointer `WOW64_CONTEXT` (+ optional trailing `CONTEXT_EX` /
/// `XSTATE`). Uses a raw pointer so writes to `XSTATE` past `ctx + 0x2cc` keep
/// valid provenance.
///
/// # Safety
/// `ctx` must point to a writable `WOW64_CONTEXT`; when `avx` is true and
/// `which` includes `flags::XSTATE` and `ctx.context_flags` includes
/// `flags::XSTATE`, the trailing `CONTEXT_EX` and its `XSTATE` chunk must also
/// be writable.
pub unsafe fn store_area(
    st: &CpuState,
    x: &X86Extra,
    which: u32,
    avx: bool,
    ctx: *mut Wow64Context,
) {
    // SAFETY: caller guarantees `ctx` points to a writable `WOW64_CONTEXT`.
    store(st, x, which, unsafe { &mut *ctx });
    if avx && (which & flags::XSTATE) == flags::XSTATE {
        let mut hi = [0u128; 8];
        hi.copy_from_slice(&st.ymm_hi[..8]);
        // SAFETY: raw `ctx` provenance extends past `0x2cc` into `CONTEXT_EX`/`XSTATE`.
        unsafe { armor_runtime::xstate::store_wow64_xstate_ymm_hi(ctx as *mut u8, &hi) };
    }
}

/// The unixcall fast path: `Eip` and the eight GPRs, nothing else. No
/// EFLAGS packing, no x87 conversion, no 512-byte FXSAVE copy. All eight
/// GPRs (not just the volatile `Eax Ecx Edx` + `Esp`) because another thread
/// can read them straight from the CPU area while this one sits in a unix
/// call: `NtGetContextThread` goes to `RtlWow64GetThreadContext` without the
/// CPU DLL (`dlls/wow64/syscall.c:739-745`), and a GC scanning roots (Mono,
/// .NET) needs `Ebx Esi Edi Ebp`.
pub fn store_fast(st: &CpuState, ctx: &mut Wow64Context) {
    ctx.eip = st.rip as u32;
    ctx.esp = st.gpr[gpr::ESP] as u32;
    ctx.ebp = st.gpr[gpr::EBP] as u32;
    ctx.eax = st.gpr[gpr::EAX] as u32;
    ctx.ecx = st.gpr[gpr::ECX] as u32;
    ctx.edx = st.gpr[gpr::EDX] as u32;
    ctx.ebx = st.gpr[gpr::EBX] as u32;
    ctx.esi = st.gpr[gpr::ESI] as u32;
    ctx.edi = st.gpr[gpr::EDI] as u32;
}

/// The words [`store_fast`] writes, in a fixed order (to see later whether
/// anyone else rewrote them).
pub fn fast_words(ctx: &Wow64Context) -> [u32; 9] {
    [
        ctx.eip, ctx.esp, ctx.ebp, ctx.eax, ctx.ecx, ctx.edx, ctx.ebx, ctx.esi, ctx.edi,
    ]
}

/// `WOW64_FLOATING_SAVE_AREA` → x87 state.
pub fn load_fnsave(fs: &FloatingSaveArea, st: &mut CpuState, x: &mut X86Extra) {
    st.x87_fcw = fs.control_word as u16;
    st.x87_fsw = fs.status_word as u16;
    // Only empty vs in use matters to CpuState.
    let tw = fs.tag_word as u16;
    st.x87_ftw = (0..8).fold(0u16, |a, p| {
        if (tw >> (2 * p)) & 3 == 3 {
            a | 3 << (2 * p)
        } else {
            a
        }
    });
    if st.x87_ftw != 0xffff {
        for i in 0..8 {
            if (st.x87_ftw >> (2 * phys(st.x87_fsw, i))) & 3 != 3 {
                set_st_f80(st, i, &fs.register_area[i * 10..i * 10 + 10]);
            }
        }
    }
    x.fpu_ip = fs.error_offset;
    x.fpu_cs = fs.error_selector as u16;
    x.fpu_op = (fs.error_selector >> 16) as u16 & 0x7ff;
    x.fpu_dp = fs.data_offset;
    x.fpu_ds = fs.data_selector as u16;
    x.cr0_npx = fs.cr0_npx_state;
}

/// x87 state → `WOW64_FLOATING_SAVE_AREA`.
pub fn store_fnsave(st: &CpuState, x: &X86Extra, fs: &mut FloatingSaveArea) {
    fs.control_word = st.x87_fcw as u32 | 0xffff_0000;
    fs.status_word = st.x87_fsw as u32 | 0xffff_0000;
    fs.tag_word = fnsave_tag_word(st) as u32 | 0xffff_0000;
    fs.error_offset = x.fpu_ip;
    fs.error_selector = x.fpu_cs as u32 | (x.fpu_op as u32) << 16;
    fs.data_offset = x.fpu_dp;
    fs.data_selector = x.fpu_ds as u32 | 0xffff_0000;
    if st.x87_ftw == 0xffff {
        fs.register_area.fill(0);
    } else {
        for i in 0..8 {
            let slot = &mut fs.register_area[i * 10..i * 10 + 10];
            if (st.x87_ftw >> (2 * phys(st.x87_fsw, i))) & 3 == 3 {
                slot.fill(0);
            } else {
                slot.copy_from_slice(&st_f80(st, i));
            }
        }
    }
    fs.cr0_npx_state = x.cr0_npx;
}

/// FXSAVE image → x87, MXCSR and XMM0–7.
pub fn load_fxsave(b: &[u8; 512], st: &mut CpuState, x: &mut X86Extra) {
    st.x87_fcw = rd16(b, fx::FCW);
    st.x87_fsw = rd16(b, fx::FSW);
    st.x87_ftw = expand_tag(b[fx::FTW]);
    if st.x87_ftw != 0xffff {
        for i in 0..8 {
            if (st.x87_ftw >> (2 * phys(st.x87_fsw, i))) & 3 != 3 {
                let o = fx::ST0 + 16 * i;
                set_st_f80(st, i, &b[o..o + 10]);
            }
        }
    }
    x.fpu_op = rd16(b, fx::FOP);
    x.fpu_ip = rd32(b, fx::FIP);
    x.fpu_cs = rd16(b, fx::FCS);
    x.fpu_dp = rd32(b, fx::FDP);
    x.fpu_ds = rd16(b, fx::FDS);
    st.mxcsr = rd32(b, fx::MXCSR);
    let mask = rd32(b, fx::MXCSR_MASK);
    x.mxcsr_mask = if mask == 0 { 0xffbf } else { mask };
    for (i, r) in st.xmm.iter_mut().take(8).enumerate() {
        let o = fx::XMM0 + 16 * i;
        let mut v = [0u8; 16];
        v.copy_from_slice(&b[o..o + 16]);
        *r = u128::from_le_bytes(v);
    }
}

/// x87, MXCSR and XMM0–7 → FXSAVE image (XMM8–15 and the reserved tail are
/// left as they were: a 32-bit guest has none).
pub fn store_fxsave(st: &CpuState, x: &X86Extra, b: &mut [u8; 512]) {
    wr16(b, fx::FCW, st.x87_fcw);
    wr16(b, fx::FSW, st.x87_fsw);
    b[fx::FTW] = abridged_tag(st.x87_ftw);
    b[fx::FTW + 1] = 0;
    wr16(b, fx::FOP, x.fpu_op);
    wr32(b, fx::FIP, x.fpu_ip);
    wr16(b, fx::FCS, x.fpu_cs);
    wr16(b, fx::FCS + 2, 0);
    wr32(b, fx::FDP, x.fpu_dp);
    wr16(b, fx::FDS, x.fpu_ds);
    wr16(b, fx::FDS + 2, 0);
    wr32(b, fx::MXCSR, st.mxcsr);
    wr32(b, fx::MXCSR_MASK, x.mxcsr_mask);
    if st.x87_ftw == 0xffff {
        b[fx::ST0..fx::ST0 + 128].fill(0);
    } else {
        for i in 0..8 {
            let o = fx::ST0 + 16 * i;
            if (st.x87_ftw >> (2 * phys(st.x87_fsw, i))) & 3 == 3 {
                b[o..o + 16].fill(0);
            } else {
                b[o..o + 10].copy_from_slice(&st_f80(st, i));
                b[o + 10..o + 16].fill(0);
            }
        }
    }
    for (i, r) in st.xmm.iter().take(8).enumerate() {
        let o = fx::XMM0 + 16 * i;
        b[o..o + 16].copy_from_slice(&r.to_le_bytes());
    }
}

/// Write both `WOW64_FLOATING_SAVE_AREA` and `FXSAVE` in a single pass,
/// converting each non-empty x87 slot via `f64_to_f80` once instead of 3×.
fn store_fpu_both(st: &CpuState, x: &X86Extra, fs: &mut FloatingSaveArea, b: &mut [u8; 512]) {
    fs.control_word = st.x87_fcw as u32 | 0xffff_0000;
    fs.status_word = st.x87_fsw as u32 | 0xffff_0000;
    fs.error_offset = x.fpu_ip;
    fs.error_selector = x.fpu_cs as u32 | (x.fpu_op as u32) << 16;
    fs.data_offset = x.fpu_dp;
    fs.data_selector = x.fpu_ds as u32 | 0xffff_0000;
    fs.cr0_npx_state = x.cr0_npx;

    wr16(b, fx::FCW, st.x87_fcw);
    wr16(b, fx::FSW, st.x87_fsw);
    b[fx::FTW] = abridged_tag(st.x87_ftw);
    b[fx::FTW + 1] = 0;
    wr16(b, fx::FOP, x.fpu_op);
    wr32(b, fx::FIP, x.fpu_ip);
    wr16(b, fx::FCS, x.fpu_cs);
    wr16(b, fx::FCS + 2, 0);
    wr32(b, fx::FDP, x.fpu_dp);
    wr16(b, fx::FDS, x.fpu_ds);
    wr16(b, fx::FDS + 2, 0);
    wr32(b, fx::MXCSR, st.mxcsr);
    wr32(b, fx::MXCSR_MASK, x.mxcsr_mask);

    if st.x87_ftw == 0xffff {
        fs.tag_word = 0xffff_ffff;
        fs.register_area.fill(0);
        b[fx::ST0..fx::ST0 + 128].fill(0);
    } else {
        let mut tw = 0u16;
        for i in 0..8 {
            let p = phys(st.x87_fsw, i);
            let fs_slot = &mut fs.register_area[i * 10..i * 10 + 10];
            let fx_off = fx::ST0 + 16 * i;
            if (st.x87_ftw >> (2 * p)) & 3 == 3 {
                tw |= 3 << (2 * p);
                fs_slot.fill(0);
                b[fx_off..fx_off + 16].fill(0);
            } else {
                let (m, se) = f64_to_f80(st.x87_st[p]);
                tw |= classify_f80_tag(m, se) << (2 * p);
                let mut f80 = [0u8; 10];
                f80[..8].copy_from_slice(&m.to_le_bytes());
                f80[8..].copy_from_slice(&se.to_le_bytes());
                fs_slot.copy_from_slice(&f80);
                b[fx_off..fx_off + 10].copy_from_slice(&f80);
                b[fx_off + 10..fx_off + 16].fill(0);
            }
        }
        fs.tag_word = tw as u32 | 0xffff_0000;
    }
    for (i, r) in st.xmm.iter().take(8).enumerate() {
        let o = fx::XMM0 + 16 * i;
        b[o..o + 16].copy_from_slice(&r.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn layout_matches_winnt_h() {
        assert_eq!(size_of::<FloatingSaveArea>(), 112);
        assert_eq!(size_of::<Wow64Context>(), WOW64_CONTEXT_SIZE);
        assert_eq!(core::mem::align_of::<Wow64Context>(), 4);
        let o = [
            (offset_of!(Wow64Context, context_flags), 0x00),
            (offset_of!(Wow64Context, dr0), 0x04),
            (offset_of!(Wow64Context, dr7), 0x18),
            (offset_of!(Wow64Context, float_save), 0x1c),
            (offset_of!(Wow64Context, seg_gs), 0x8c),
            (offset_of!(Wow64Context, seg_fs), 0x90),
            (offset_of!(Wow64Context, seg_es), 0x94),
            (offset_of!(Wow64Context, seg_ds), 0x98),
            (offset_of!(Wow64Context, edi), 0x9c),
            (offset_of!(Wow64Context, esi), 0xa0),
            (offset_of!(Wow64Context, ebx), 0xa4),
            (offset_of!(Wow64Context, edx), 0xa8),
            (offset_of!(Wow64Context, ecx), 0xac),
            (offset_of!(Wow64Context, eax), 0xb0),
            (offset_of!(Wow64Context, ebp), 0xb4),
            (offset_of!(Wow64Context, eip), 0xb8),
            (offset_of!(Wow64Context, seg_cs), 0xbc),
            (offset_of!(Wow64Context, eflags), 0xc0),
            (offset_of!(Wow64Context, esp), 0xc4),
            (offset_of!(Wow64Context, seg_ss), 0xc8),
            (offset_of!(Wow64Context, extended_registers), 0xcc),
            (offset_of!(FloatingSaveArea, register_area), 0x1c),
            (offset_of!(FloatingSaveArea, cr0_npx_state), 0x6c),
        ];
        for (got, want) in o {
            assert_eq!(got, want);
        }
        assert_eq!(flags::ALL, 0x1003f);
    }

    fn sample() -> (CpuState, X86Extra) {
        let mut st = CpuState::default();
        for (i, &g) in gpr::ALL.iter().enumerate() {
            st.gpr[g] = (0x1111_1111 * (i as u64 + 1)) & 0xffff_ffff;
        }
        st.gpr[gpr::HOST_SP] = HOST_SP;
        st.rip = 0x0040_1234;
        load_flags(&mut st, 0x8d7 | 0x400 | 1 << 21);
        st.x87_fcw = 0x027f;
        st.x87_fsw = 5 << 11 | 0x4100; // TOP = 5, C0 + C3
        st.x87_ftw = 0xffff;
        // ST(0)=1.5, ST(1)=-0.0, ST(2)=pi, ST(3)=inf, ST(4)=smallest subnormal f64
        let vals = [
            1.5f64.to_bits(),
            (-0.0f64).to_bits(),
            core::f64::consts::PI.to_bits(),
            f64::INFINITY.to_bits(),
            1,
        ];
        for (i, v) in vals.iter().enumerate() {
            let p = (5 + i) & 7;
            st.x87_st[p] = *v;
            st.x87_ftw &= !(3 << (2 * p));
        }
        st.mxcsr = 0x1f80 | 0x6000 | 0x21;
        for (i, x) in st.xmm.iter_mut().take(8).enumerate() {
            *x = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128.rotate_left(i as u32 * 8);
        }
        let x = X86Extra {
            dr: [0x1000, 0x2000, 0x3000, 0x4000, 0xffff_0ff0, 0x0000_0401],
            fpu_ip: 0x0040_2000,
            fpu_cs: 0x23,
            fpu_op: 0x1d9,
            fpu_dp: 0x0060_0000,
            fpu_ds: 0x2b,
            cr0_npx: 0,
            ..X86Extra::WOW64
        };
        (st, x)
    }

    const HOST_SP: u64 = 0x7_ffff_ff00;

    fn assert_same(a: &CpuState, b: &CpuState) {
        for g in gpr::ALL {
            assert_eq!(a.gpr[g], b.gpr[g], "gpr[{g}]");
        }
        assert_eq!(a.rip, b.rip);
        assert_eq!(store_flags(a), store_flags(b));
        assert_eq!(a.x87_fcw, b.x87_fcw);
        assert_eq!(a.x87_fsw, b.x87_fsw);
        assert_eq!(a.x87_ftw, b.x87_ftw);
        for p in 0..8 {
            if (a.x87_ftw >> (2 * p)) & 3 != 3 {
                assert_eq!(a.x87_st[p], b.x87_st[p], "slot {p}");
            }
        }
        assert_eq!(a.mxcsr, b.mxcsr);
        assert_eq!(a.xmm[..8], b.xmm[..8]);
    }

    #[test]
    fn full_round_trip_through_fxsave() {
        let (st, x) = sample();
        let mut ctx = Wow64Context::zeroed();
        store(&st, &x, flags::ALL, &mut ctx);
        assert_eq!(ctx.eflags & EFLAGS_IF, EFLAGS_IF);
        assert_eq!(ctx.eip, 0x0040_1234);
        assert_eq!(ctx.esp, 0x5555_5555);
        let mut back = CpuState::default();
        back.gpr[gpr::HOST_SP] = 0x1234_5670;
        let mut bx = X86Extra::default();
        load(&ctx, flags::ALL, &mut back, &mut bx);
        assert_same(&st, &back);
        assert_eq!(x, bx);
        assert_eq!(back.esp(), 0x5555_5555, "ESP lands in X86_ESP");
        assert_eq!(back.gpr[gpr::HOST_SP], 0x1234_5670, "host SP never touched");
    }

    #[test]
    fn esp_lives_in_x86_esp_and_values_zero_extend() {
        let mut ctx = Wow64Context::zeroed();
        ctx.esp = 0xffff_fffc;
        ctx.eax = 0x8000_0000;
        let mut st = CpuState::default();
        st.gpr[gpr::HOST_SP] = HOST_SP;
        st.gpr[gpr::EAX] = u64::MAX;
        let mut x = X86Extra::default();
        load(&ctx, flags::FULL, &mut st, &mut x);
        assert_eq!(st.gpr[12], 0xffff_fffc);
        assert_eq!(st.esp(), 0xffff_fffc);
        assert_eq!(
            st.gpr[gpr::EAX],
            0x8000_0000,
            "zero-extended, not sign-extended"
        );
        assert_eq!(st.gpr[gpr::HOST_SP], HOST_SP);
        // Store truncates: stale upper halves never leak into the context.
        st.gpr[gpr::EBX] = 0xdead_beef_0000_0007;
        st.set_esp(0x0019_ff00);
        let mut out = Wow64Context::zeroed();
        store(&st, &x, flags::FULL, &mut out);
        assert_eq!((out.ebx, out.esp), (7, 0x0019_ff00));
        store_fast(&st, &mut out);
        assert_eq!((out.ebx, out.esp), (7, 0x0019_ff00));
    }

    #[test]
    fn fnsave_only_round_trip() {
        let (st, x) = sample();
        let mut ctx = Wow64Context::zeroed();
        store(&st, &x, flags::FULL | flags::FLOATING_POINT, &mut ctx);
        assert!(
            ctx.extended_registers.iter().all(|&b| b == 0),
            "FXSAVE untouched"
        );
        let mut back = CpuState {
            mxcsr: st.mxcsr,
            xmm: st.xmm,
            ..CpuState::default()
        };
        let mut bx = X86Extra::default();
        load(
            &ctx,
            flags::FULL | flags::FLOATING_POINT,
            &mut back,
            &mut bx,
        );
        assert_same(&st, &back);
        assert_eq!(
            (bx.fpu_ip, bx.fpu_op, bx.fpu_dp),
            (x.fpu_ip, x.fpu_op, x.fpu_dp)
        );
    }

    #[test]
    fn x87_images_are_stack_ordered_binary80() {
        let (st, x) = sample();
        let mut ctx = Wow64Context::zeroed();
        store(&st, &x, flags::ALL, &mut ctx);
        // ST(0) = 1.5 = 0x3fff_c000000000000000
        let fs = &ctx.float_save.register_area;
        assert_eq!(&fs[..10], &[0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0x3f]);
        let xr = &ctx.extended_registers;
        assert_eq!(&xr[fx::ST0..fx::ST0 + 10], &fs[..10]);
        // ST(2) = pi: same bytes in both images.
        assert_eq!(&xr[fx::ST0 + 32..fx::ST0 + 42], &fs[20..30]);
        // Tags: physical 5 valid, 6 zero, 7 valid, 0 special (inf), 1 special (denormal-origin is normal in f80).
        let tw = ctx.float_save.tag_word as u16;
        assert_eq!((tw >> 10) & 3, 0);
        assert_eq!((tw >> 12) & 3, 1);
        assert_eq!((tw >> 14) & 3, 0);
        assert_eq!(tw & 3, 2);
        assert_eq!((tw >> 2) & 3, 0);
        assert_eq!((tw >> 4) & 3, 3);
        assert_eq!(xr[fx::FTW], 0b1110_0011);
        assert_eq!(rd32(xr, fx::MXCSR), st.mxcsr);
        assert_eq!(rd32(xr, fx::MXCSR_MASK), 0xffff);
    }

    #[test]
    fn tags_convert_both_ways() {
        for ftw in [0xffffu16, 0x0000, 0x3ffc, 0xf00f, 0x5aa5 | 0xc003] {
            let a = abridged_tag(ftw);
            let back = expand_tag(a);
            for p in 0..8 {
                assert_eq!((ftw >> (2 * p)) & 3 == 3, (back >> (2 * p)) & 3 == 3);
            }
        }
    }

    #[test]
    fn flags_groups_are_honoured() {
        let (st, x) = sample();
        let mut ctx = Wow64Context::zeroed();
        ctx.eax = 0xdead_beef;
        store(&st, &x, flags::CONTROL, &mut ctx);
        assert_eq!(ctx.eax, 0xdead_beef, "INTEGER not requested");
        assert_eq!(ctx.eip, st.rip as u32);
        assert_eq!(ctx.seg_ds, 0);
        // Missing CONTEXT_i386: nothing happens.
        let mut c2 = Wow64Context::zeroed();
        store(&st, &x, 0x3f, &mut c2);
        assert_eq!(c2, Wow64Context::zeroed());
        let mut st2 = CpuState::default();
        let mut x2 = X86Extra::default();
        ctx.ecx = 7;
        load(&ctx, flags::INTEGER, &mut st2, &mut x2);
        assert_eq!(st2.gpr[gpr::ECX], 7);
        assert_eq!(st2.rip, 0, "CONTROL not requested");
    }

    #[test]
    fn fast_store_touches_integer_words_only() {
        let (st, x) = sample();
        let mut ctx = Wow64Context::zeroed();
        store(&st, &x, flags::ALL, &mut ctx);
        let before = ctx;
        let mut st2 = st;
        st2.rip = 0x7000_0000;
        st2.gpr[gpr::ESP] = 0x0019_fe00;
        st2.gpr[gpr::EAX] = 1;
        st2.gpr[gpr::EBX] = 2;
        st2.x87_fcw = 0x37f;
        st2.mxcsr = 0x1f80;
        store_fast(&st2, &mut ctx);
        assert_eq!(ctx.eip, 0x7000_0000);
        assert_eq!(ctx.esp, 0x0019_fe00);
        assert_eq!(ctx.eax, 1);
        assert_eq!(ctx.ebx, 2, "callee-saved GPRs stay exact for other threads");
        assert_eq!(
            fast_words(&ctx),
            [
                0x7000_0000,
                0x0019_fe00,
                before.ebp,
                1,
                before.ecx,
                before.edx,
                2,
                before.esi,
                before.edi
            ]
        );
        assert_eq!(ctx.eflags, before.eflags, "EFLAGS not packed");
        assert_eq!(ctx.seg_cs, before.seg_cs);
        assert_eq!(ctx.float_save, before.float_save);
        assert_eq!(ctx.extended_registers, before.extended_registers);
    }

    #[test]
    fn area_xstate_roundtrips_ymm0_to_7_and_marks_dirty() {
        use armor_runtime::xstate::{
            CONTEXT_WOW64_XSTATE, CTX_WOW64_SIZE, XSTATE_HEADER_SIZE, YMM_HI_SIZE,
        };
        #[repr(C)]
        struct Chunk {
            offset: i32,
            length: u32,
        }
        #[repr(C)]
        struct Ex {
            all: Chunk,
            legacy: Chunk,
            xstate: Chunk,
        }
        let mut buf = [0u8; 4 + CTX_WOW64_SIZE + 0x40 + XSTATE_HEADER_SIZE + YMM_HI_SIZE];
        // SAFETY: `+4` stays well within `buf` to test 4-byte (non-8-byte) alignment.
        let ctx_ptr = unsafe { buf.as_mut_ptr().add(4) } as *mut Wow64Context;
        let xs_off = 0x34usize;
        let xs_len = (XSTATE_HEADER_SIZE + YMM_HI_SIZE) as u32;
        // SAFETY: `buf` holds a 4-byte-aligned `WOW64_CONTEXT` + `CONTEXT_EX` + `XSTATE`.
        unsafe {
            (ctx_ptr as *mut u32).write_unaligned(flags::ALL_XSTATE | CONTEXT_WOW64_XSTATE);
            let ex_ptr = (ctx_ptr as *mut u8).add(CTX_WOW64_SIZE);
            (ex_ptr as *mut Ex).write_unaligned(Ex {
                all: Chunk {
                    offset: -(CTX_WOW64_SIZE as i32),
                    length: (CTX_WOW64_SIZE + xs_off + xs_len as usize) as u32,
                },
                legacy: Chunk {
                    offset: -(CTX_WOW64_SIZE as i32),
                    length: CTX_WOW64_SIZE as u32,
                },
                xstate: Chunk {
                    offset: xs_off as i32,
                    length: xs_len,
                },
            });
            let (mut st, x) = sample();
            for i in 0..8 {
                st.ymm_hi[i] = 0x1000_0000_0000_0000u128 + i as u128;
            }
            st.ymm_hi[8] = 0xdead_beef;
            store_area(&st, &x, flags::ALL_XSTATE, true, ctx_ptr);

            let mut back = CpuState {
                ymm_clean: 1,
                ..CpuState::default()
            };
            back.ymm_hi[8] = 0x1234;
            let mut bx = X86Extra::default();
            load_area(
                ctx_ptr as *const Wow64Context,
                flags::ALL_XSTATE,
                true,
                &mut back,
                &mut bx,
            );
            assert_eq!(&back.ymm_hi[..8], &st.ymm_hi[..8]);
            assert_eq!(back.ymm_hi[8..], [0u128; 8]);
            assert_eq!(back.ymm_clean, 0, "load_area must mark ymm_hi dirty");
        }
    }

    #[test]
    fn store_fpu_both_matches_separate_fnsave_and_fxsave() {
        let (st, x) = sample();
        let mut both = Wow64Context::zeroed();
        store(
            &st,
            &x,
            flags::FLOATING_POINT | flags::EXTENDED_REGISTERS,
            &mut both,
        );
        let mut sep = Wow64Context::zeroed();
        store_fnsave(&st, &x, &mut sep.float_save);
        store_fxsave(&st, &x, &mut sep.extended_registers);
        assert_eq!(both.float_save.control_word, sep.float_save.control_word);
        assert_eq!(both.float_save.status_word, sep.float_save.status_word);
        assert_eq!(both.float_save.tag_word, sep.float_save.tag_word);
        assert_eq!(both.float_save.register_area, sep.float_save.register_area);
        assert_eq!(both.extended_registers, sep.extended_registers);
    }
}
