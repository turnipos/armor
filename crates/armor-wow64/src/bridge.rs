//! The 32-bit → 64-bit transition: Wine's bridge stubs, their stack frames,
//! when the CPU area's `WOW64_CONTEXT` is brought up to date, and how guest
//! faults become WoW64 exceptions.
//!
//! **Bridge.** One page below 2 GiB holds the two bridge stubs:
//! `int 0x2e; ret` at +0 (`BTCpuGetBopCode`; Wine writes it to 32-bit
//! `ntdll`'s `Wow64Transition` and `__wine_syscall_dispatcher`) and
//! `int 0x2f; ret` at +4 (`__wine_get_unix_opcode`;
//! `__wine_unix_call_dispatcher`). Wine stores both as `ULONG`s
//! (`dlls/wow64/syscall.c:888,1050-1051`, f62d10f7) and 32-bit code `call`s
//! them. Two ways in, one result:
//!
//! | Entry | How | Return |
//! |---|---|---|
//! | `call bridge+0` | `Stop::Native` (`Host::is_native`: never compiled, fastest) | pop `[esp]` like the stub's `ret` |
//! | `int 0x2e` translated | `Reason::Wow64Syscall`, `rip` = the `ret` after it | resume at `rip`: the `ret` pops |
//! | `call bridge+4` / `int 0x2f` | `Stop::Native` or `Reason::Wow64UnixCall` | stdcall `ret 16`: `eip = [esp]`, `esp += 20` |
//!
//! Syscall thunks are `mov eax, id; call *edx; ret $N`
//! (`include/wine/asm.h:239-247`): the bop returns with a plain `ret`.
//! `__wine_unix_call` is a `WINAPI` call through the function pointer
//! (`include/wine/unixlib.h:296-298`): on i386 the callee pops its 16 bytes
//! of arguments, so the host returns for it instead of running the plain
//! `ret` in `WOW64_UNIX_OPCODE` (that would leave ESP 16 bytes low).
//!
//! **Two tiers** (T4: FEX spent 7.8% of Brothers' CPU copying the whole
//! context and unpacking EFLAGS on every unix call):
//!
//! | Path | Before the call | After the call |
//! |---|---|---|
//! | unix call (hot: graphics, audio) | [`store_fast`]: `Eip` + 8 GPRs (no EFLAGS, x87, SSE) | reload only if `BTCpuSetContext` ran or one of those words changed |
//! | syscall, exception, suspend | full [`store`] (`WOW64_CONTEXT_ALL`) | full [`load`] |
//!
//! Between a fast store and the next full one the CPU area is *stale*.
//! `BTCpuGetContext`/`BTCpuSetContext` complete it from the live
//! `CpuState` first ([`AreaSync::complete`]), so `NtGetContextThread`, user
//! callbacks (`Wow64KiUserCallbackDispatcher`) and SEH still see exact state.

use crate::context::{
    Wow64Context, X86Extra, fast_words, flags, gpr, load_area, store_area, store_fast,
};
use armor_core::state::{CpuState, Reason, WOW64_BOP_CODE, WOW64_UNIX_OPCODE};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub const SYSCALL_OFFSET: u32 = 0;
pub const UNIXCALL_OFFSET: u32 = 4;

/// The bridge page's bytes: the two stubs, `int3` padding.
pub const BRIDGE_CODE: [u8; 8] = {
    let mut b = [0xcc; 8];
    let mut i = 0;
    while i < 3 {
        b[SYSCALL_OFFSET as usize + i] = WOW64_BOP_CODE[i];
        b[UNIXCALL_OFFSET as usize + i] = WOW64_UNIX_OPCODE[i];
        i += 1;
    }
    b
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Syscall,
    UnixCall,
}

/// Where the bridge page lives (a 32-bit guest address).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bridge {
    pub base: u32,
}

impl Bridge {
    pub const fn syscall(&self) -> u32 {
        self.base + SYSCALL_OFFSET
    }
    pub const fn unixcall(&self) -> u32 {
        self.base + UNIXCALL_OFFSET
    }
    /// Which bridge `rip` is, if any.
    pub fn kind(&self, rip: u64) -> Option<Kind> {
        if self.base == 0 {
            None
        } else if rip == self.syscall() as u64 {
            Some(Kind::Syscall)
        } else if rip == self.unixcall() as u64 {
            Some(Kind::UnixCall)
        } else {
            None
        }
    }
}

/// A syscall as the guest made it: `mov eax, num; call [Wow64Transition]`
/// inside a 32-bit `ntdll` stub that its caller called. At the bop: `[esp]`
/// the stub's return, `[esp+4]` the caller's return, `[esp+8]` the arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyscallFrame {
    pub num: u32,
    /// Guest address of the argument array (`Wow64SystemServiceEx`'s `args`).
    pub args: u32,
}

/// Take a syscall off the guest state. `native`: the guest called the
/// bridge and nothing ran there, so pop the return here (what the stub's
/// `ret` does). Otherwise `rip` already points at that `ret`.
pub fn syscall_entry(
    st: &mut CpuState,
    read_u32: impl Fn(u32) -> u32,
    native: bool,
) -> SyscallFrame {
    let esp = st.esp();
    let f = SyscallFrame {
        num: st.gpr[gpr::EAX] as u32,
        args: esp.wrapping_add(8),
    };
    if native {
        st.rip = read_u32(esp) as u64;
        st.set_esp(esp.wrapping_add(4));
    }
    f
}

/// `NTSTATUS WINAPI __wine_unix_call_dispatcher(unixlib_handle_t handle, unsigned code, void *args)`:
/// `[esp]` return, `[esp+4]` 64-bit handle, `[esp+12]` code, `[esp+16]` args.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnixCallFrame {
    pub handle: u64,
    pub code: u32,
    pub args: u32,
}

/// Take a unix call off the guest state and return for it (stdcall `ret 16`),
/// whichever way it came in.
pub fn unixcall_entry(st: &mut CpuState, read_u32: impl Fn(u32) -> u32) -> UnixCallFrame {
    let esp = st.esp();
    let f = UnixCallFrame {
        handle: read_u32(esp.wrapping_add(4)) as u64 | (read_u32(esp.wrapping_add(8)) as u64) << 32,
        code: read_u32(esp.wrapping_add(12)),
        args: read_u32(esp.wrapping_add(16)),
    };
    st.rip = read_u32(esp) as u64;
    st.set_esp(esp.wrapping_add(20));
    f
}

/// Counters per thread (what the two tiers saved).
#[repr(C)]
#[derive(Debug, Default)]
pub struct SyncStats {
    pub fast: AtomicU64,
    pub full: AtomicU64,
    pub completed: AtomicU64,
    pub reloads: AtomicU64,
}

/// What [`AreaSync::enter_fast`] wrote, to tell on return whether anyone
/// else touched the area or ran a nested `BTCpuSimulate` callback meanwhile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastToken {
    set_gen: u64,
    sim_gen: u64,
    words: [u32; 9],
}

impl FastToken {
    /// Reconstruct a token captured by the in-asm unixcall trampoline for the
    /// Rust slow-return path.
    pub const fn from_parts(set_gen: u64, sim_gen: u64, words: [u32; 9]) -> Self {
        Self {
            set_gen,
            sim_gen,
            words,
        }
    }

    pub const fn words(&self) -> [u32; 9] {
        self.words
    }
}

/// Preconditions checked by the in-asm `armor_wow64_unixcall_fast` trampoline
/// before committing to a direct unixcall without exiting `Cache::run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastUnixCheck {
    pub poll: u64,
    pub xpwl: u32,
    pub eflags_sys: u32,
    pub mxcsr: u32,
    pub sampler_on: bool,
    pub dispatch: usize,
    pub esp: u64,
}

/// True iff all fast-path preconditions hold for the in-asm unixcall trampoline:
/// no pending poll/doorbell/xpwl, TF clear, all SSE exceptions masked, sampler
/// off, valid dispatcher, and `[esp, esp + 20)` lies non-null within the 32-bit
/// guest address space without wrapping 4 GiB. Both lazy SSE and lazy x87 FP
/// modes are disarmed in-register, so neither forces a slow bailout.
pub const fn unixcall_fast_eligible(c: &FastUnixCheck) -> bool {
    const EFLAGS_TF: u32 = 1 << 8;
    const MXCSR_ALL_MASKED: u32 = 0x1f80;
    if c.poll != 0
        || c.xpwl != 0
        || (c.eflags_sys & EFLAGS_TF) != 0
        || (c.mxcsr & MXCSR_ALL_MASKED) != MXCSR_ALL_MASKED
        || c.sampler_on
        || c.dispatch == 0
    {
        return false;
    }
    let esp32 = c.esp as u32;
    if esp32 == 0 {
        return false;
    }
    match c.esp.checked_add(20) {
        Some(end) => (end >> 32) == 0,
        None => false,
    }
}

/// Preconditions checked by the in-asm `armor_wow64_syscall_fast` trampoline
/// (`bridge+0` -> `Wow64SystemServiceEx`) before committing to a direct syscall
/// without exiting `Cache::run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastSyscallCheck {
    pub poll: u64,
    pub xpwl: u32,
    pub eflags_sys: u32,
    pub mxcsr: u32,
    pub disabled: bool,
    pub syscall_fn: usize,
    pub esp: u64,
}

/// True iff all fast-path preconditions hold for the in-asm syscall trampoline:
/// no pending poll/doorbell/xpwl, TF clear, all SSE exceptions masked, fast
/// syscall enabled (not disabled by sampler or env toggle), valid
/// `Wow64SystemServiceEx` pointer, and `[esp, esp + 8)` lies non-null within
/// the 32-bit guest address space without wrapping 4 GiB (so `[esp]` is a valid
/// return EIP, `esp + 4` does not wrap, and `args = esp + 8` does not wrap).
pub const fn syscall_fast_eligible(c: &FastSyscallCheck) -> bool {
    const EFLAGS_TF: u32 = 1 << 8;
    const MXCSR_ALL_MASKED: u32 = 0x1f80;
    if c.poll != 0
        || c.xpwl != 0
        || (c.eflags_sys & EFLAGS_TF) != 0
        || (c.mxcsr & MXCSR_ALL_MASKED) != MXCSR_ALL_MASKED
        || c.disabled
        || c.syscall_fn == 0
    {
        return false;
    }
    let esp32 = c.esp as u32;
    if esp32 == 0 {
        return false;
    }
    match c.esp.checked_add(8) {
        Some(end) => (end >> 32) == 0,
        None => false,
    }
}

/// Pure model of the in-register FP disarm performed by both
/// `armor_wow64_unixcall_fast` and `armor_wow64_syscall_fast`:
/// - `fp_armed == 0`: unarmed (no-op, returns `false`).
/// - `fp_armed & 0x100 == 0` (SSE armed, `1` or `2`): folds `fpsr` (including
///   `IDC` bit 7 -> `DE` bit 1) into `mxcsr`, returns `true` (clear FPSR & restore FPCR).
/// - `fp_armed & 0x100 != 0` (x87 armed, `0x0100`): folds `fpsr.IOC` (bit 0)
///   into `x87_fsw.IE` (bit 0) without touching `mxcsr`, returns `true`.
pub const fn fold_bridge_fp_disarm(
    fp_armed: u32,
    fpsr: u64,
    mxcsr: &mut u32,
    x87_fsw: &mut u16,
) -> bool {
    if fp_armed == 0 {
        return false;
    }
    if fpsr != 0 {
        if (fp_armed & 0x100) != 0 {
            if (fpsr & 1) != 0 {
                *x87_fsw |= 1;
            }
        } else {
            let f = fpsr as u32;
            let folded = (f & 1) | (((f >> 7) & 1) << 1) | ((f & 0x1e) << 1);
            *mxcsr |= folded;
        }
    }
    true
}

/// The CPU area's `WOW64_CONTEXT` vs the live `CpuState`, per thread.
/// Atomics: another thread's `BTCpuGetContext`/`BTCpuSetContext` on a
/// suspended thread touches them. `#[repr(C)]` so the in-asm unixcall
/// trampoline accesses `stale`, `set_gen`, `sim_gen`, and `stats.fast` at
/// compile-time verified offsets.
#[repr(C)]
#[derive(Debug, Default)]
pub struct AreaSync {
    /// The area holds only the fast subset of the live state.
    stale: AtomicBool,
    /// Whether this thread's CPU area carries a validated `WOW64_CONTEXT_XSTATE`.
    avx: bool,
    _pad: [u8; 6],
    /// Bumped by every `BTCpuSetContext` aimed at this thread.
    set_gen: AtomicU64,
    /// Bumped on every `BTCpuSimulate` entry (nested callbacks).
    sim_gen: AtomicU64,
    pub stats: SyncStats,
}

impl AreaSync {
    pub const OFF_STALE: usize = core::mem::offset_of!(AreaSync, stale);
    pub const OFF_SET_GEN: usize = core::mem::offset_of!(AreaSync, set_gen);
    pub const OFF_SIM_GEN: usize = core::mem::offset_of!(AreaSync, sim_gen);
    pub const OFF_STATS_FAST: usize =
        core::mem::offset_of!(AreaSync, stats) + core::mem::offset_of!(SyncStats, fast);

    pub fn new(avx: bool) -> Self {
        Self {
            avx,
            ..Self::default()
        }
    }

    pub fn avx(&self) -> bool {
        self.avx
    }

    fn full_flags(&self) -> u32 {
        if self.avx {
            flags::ALL_XSTATE
        } else {
            flags::ALL
        }
    }

    pub fn is_stale(&self) -> bool {
        self.stale.load(Relaxed)
    }

    /// Unix call: store the fast subset only (zero XSTATE overhead).
    pub fn enter_fast(&self, st: &CpuState, ctx: &mut Wow64Context) -> FastToken {
        store_fast(st, ctx);
        self.stale.store(true, Relaxed);
        self.stats.fast.fetch_add(1, Relaxed);
        FastToken {
            set_gen: self.set_gen.load(Relaxed),
            sim_gen: self.sim_gen.load(Relaxed),
            words: fast_words(ctx),
        }
    }

    /// True if `BTCpuSetContext` modified the area since `tok` was captured.
    pub fn set_gen_changed(&self, tok: &FastToken) -> bool {
        self.set_gen.load(Relaxed) != tok.set_gen
    }

    /// True if a nested `BTCpuSimulate` (user callback) ran since `tok` was captured.
    pub fn sim_gen_changed(&self, tok: &FastToken) -> bool {
        self.sim_gen.load(Relaxed) != tok.sim_gen
    }

    /// Reload only the 9 integer registers (`Eip` + 8 GPRs) that [`enter_fast`]
    /// wrote into `ctx` (used when returning from a nested callback whose saved
    /// outer `WOW64_CONTEXT` only held those 9 fresh words).
    pub fn reload_fast_regs(&self, st: &mut CpuState, ctx: &Wow64Context) {
        st.rip = u64::from(ctx.eip);
        st.gpr[gpr::EAX] = u64::from(ctx.eax);
        st.gpr[gpr::ECX] = u64::from(ctx.ecx);
        st.gpr[gpr::EDX] = u64::from(ctx.edx);
        st.gpr[gpr::EBX] = u64::from(ctx.ebx);
        st.gpr[gpr::ESP] = u64::from(ctx.esp);
        st.gpr[gpr::EBP] = u64::from(ctx.ebp);
        st.gpr[gpr::ESI] = u64::from(ctx.esi);
        st.gpr[gpr::EDI] = u64::from(ctx.edi);
    }

    /// Back from a unix call. Reloads the whole state when the area was set
    /// meanwhile (a user callback's restore, a `BTCpuSetContext`, or an
    /// integer register rewritten behind our back); returns whether it did.
    ///
    /// # Safety
    /// `ctx` must point to a readable `WOW64_CONTEXT` (plus `CONTEXT_EX`/`XSTATE`
    /// when `self.avx` is true).
    pub unsafe fn leave_fast(
        &self,
        tok: FastToken,
        st: &mut CpuState,
        x: &mut X86Extra,
        ctx: *const Wow64Context,
    ) -> bool {
        // SAFETY: `ctx` points to a readable `WOW64_CONTEXT`.
        let cur_words = fast_words(unsafe { &*ctx });
        if self.set_gen.load(Relaxed) == tok.set_gen
            && self.sim_gen.load(Relaxed) == tok.sim_gen
            && cur_words == tok.words
        {
            return false;
        }
        // SAFETY: forwarded to `reload`.
        unsafe { self.reload(st, x, ctx) };
        true
    }

    /// Syscall, exception, suspend: the area gets everything (including XSTATE when enabled).
    ///
    /// # Safety
    /// `ctx` must point to a writable `WOW64_CONTEXT` (plus `CONTEXT_EX`/`XSTATE`
    /// when `self.avx` is true).
    pub unsafe fn flush_full(&self, st: &CpuState, x: &X86Extra, ctx: *mut Wow64Context) {
        // SAFETY: forwarded to `store_area`.
        unsafe { store_area(st, x, self.full_flags(), self.avx, ctx) };
        self.stale.store(false, Relaxed);
        self.stats.full.fetch_add(1, Relaxed);
    }

    /// The area is the truth again (Simulate entry, after a syscall or a raise).
    ///
    /// # Safety
    /// `ctx` must point to a readable `WOW64_CONTEXT` (plus `CONTEXT_EX`/`XSTATE`
    /// when `self.avx` is true).
    pub unsafe fn reload(&self, st: &mut CpuState, x: &mut X86Extra, ctx: *const Wow64Context) {
        // SAFETY: forwarded to `load_area`.
        unsafe { load_area(ctx, self.full_flags(), self.avx, st, x) };
        self.stale.store(false, Relaxed);
        self.stats.reloads.fetch_add(1, Relaxed);
    }

    /// Before Wine reads or merges into the area: finish a fast store.
    /// Returns whether there was anything to finish.
    ///
    /// # Safety
    /// `ctx` must point to a writable `WOW64_CONTEXT` (plus `CONTEXT_EX`/`XSTATE`
    /// when `self.avx` is true).
    pub unsafe fn complete(&self, st: &CpuState, x: &X86Extra, ctx: *mut Wow64Context) -> bool {
        if !self.stale.swap(false, Relaxed) {
            return false;
        }
        // SAFETY: forwarded to `store_area`.
        unsafe { store_area(st, x, self.full_flags(), self.avx, ctx) };
        self.stats.completed.fetch_add(1, Relaxed);
        true
    }

    /// `BTCpuSetContext` wrote the area: the live state must reload from it.
    pub fn note_set(&self) {
        self.set_gen.fetch_add(1, Relaxed);
    }

    /// A `BTCpuSimulate` entry began (e.g. a nested user callback inside a unix
    /// call): any enclosing `enter_fast` must treat `CpuState` as clobbered.
    pub fn note_sim_entry(&self) {
        self.sim_gen.fetch_add(1, Relaxed);
    }
}

pub const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
pub const STATUS_STACK_OVERFLOW: u32 = 0xC000_00FD;
pub const STATUS_FLOAT_MULTIPLE_TRAPS: u32 = 0xC000_02B5;
pub const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const STATUS_ASSERTION_FAILURE: u32 = 0xC000_0420;

/// True iff `code` is a guest memory/stack fault delivered inside translated
/// code that must recover exact guest state through `fault_stub(pc)` and leave
/// simulation cleanly before raising the 32-bit guest exception.
pub const fn is_translated_fault_code(code: u32) -> bool {
    matches!(
        code,
        STATUS_ACCESS_VIOLATION | STATUS_GUARD_PAGE_VIOLATION | STATUS_STACK_OVERFLOW
    )
}

/// `EXCEPTION_RECORD` (64-bit; `Wow64RaiseException(-1, rec)` converts it).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionRecord {
    pub code: u32,
    pub flags: u32,
    pub record: u64,
    pub address: u64,
    pub nparams: u32,
    pub _pad: u32,
    pub info: [u64; 15],
}

impl ExceptionRecord {
    pub fn new(code: u32, address: u64, params: &[u64]) -> ExceptionRecord {
        let mut info = [0u64; 15];
        info[..params.len()].copy_from_slice(params);
        ExceptionRecord {
            code,
            flags: 0,
            record: 0,
            address,
            nparams: params.len() as u32,
            _pad: 0,
            info,
        }
    }
}

/// How a stop becomes a guest exception.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Raise {
    /// `Wow64RaiseException(n, rec)`: Wine builds the record for x86 vector `n`
    /// from the context (`dlls/wow64/syscall.c:1634-1710`).
    Vector(i32),
    /// `Wow64RaiseException(-1, rec)` with this record.
    Record(ExceptionRecord),
    /// Not an exception: keep running.
    Resume,
}

/// Access kinds in `ExceptionInformation[0]`.
pub const ACCESS_READ: u64 = 0;
pub const ACCESS_WRITE: u64 = 1;
pub const ACCESS_EXECUTE: u64 = 8;

/// A data fault the fault handler recorded before resuming at the
/// region's recovery stub: NTSTATUS, access kind, address, and whether
/// Wine's `EXCEPTION_RECORD` carried 2 parameters (`[kind, addr]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataFault {
    pub code: u32,
    pub kind: u64,
    pub addr: u64,
    pub has_params: bool,
}

/// The guest exception for a runtime `Stop::Fault { reason, rip }`. An
/// `Access` stop without a recorded data fault is a failed code fetch.
/// `insn` is the two bytes at `rip` (for `Protection`: `int 0x29` fast
/// fail and `int 0x2d` debug service, which Wine special-cases).
pub fn raise_for(
    reason: Reason,
    rip: u64,
    fault: Option<DataFault>,
    insn: Option<[u8; 2]>,
) -> Raise {
    let eip = rip & 0xffff_ffff;
    match reason {
        Reason::Divide => Raise::Vector(0x00),
        Reason::Breakpoint => Raise::Vector(0x03),
        Reason::Overflow => Raise::Vector(0x04),
        Reason::InvalidOpcode => Raise::Vector(0x06),
        Reason::Privileged => Raise::Vector(0x0d),
        Reason::Protection => match insn {
            Some([0xcd, 0x29]) => Raise::Vector(0x29),
            Some([0xcd, 0x2d]) => Raise::Vector(0x2d),
            Some([0xcd, 0x2c]) => {
                Raise::Record(ExceptionRecord::new(STATUS_ASSERTION_FAILURE, eip, &[]))
            }
            _ => Raise::Record(ExceptionRecord::new(
                STATUS_ACCESS_VIOLATION,
                eip,
                &[ACCESS_READ, 0xffff_ffff],
            )),
        },
        // The x86 address: a guarded `[x + d]` that wrapped faulted at
        // `2³² + a` or `2⁶⁴ − k` (`armor_core::Options::wrap_guard`).
        Reason::Access => match fault {
            Some(f) if f.code == STATUS_STACK_OVERFLOW && !f.has_params => {
                Raise::Record(ExceptionRecord::new(f.code, eip, &[]))
            }
            Some(f) => Raise::Record(ExceptionRecord::new(
                f.code,
                eip,
                &[f.kind, f.addr & 0xffff_ffff],
            )),
            None => translate_failure(rip, false),
        },
        Reason::SimdFp => {
            Raise::Record(ExceptionRecord::new(STATUS_FLOAT_MULTIPLE_TRAPS, eip, &[0]))
        }
        // #DB trap (TF or INT1) at the next instruction. The caller clears TF
        // first, as Wine's x86 trap handler does for the handler's context.
        Reason::SingleStep => Raise::Record(ExceptionRecord::new(STATUS_SINGLE_STEP, eip, &[])),
        // Bridge exits are handled before raising; never exceptions.
        Reason::Timeout
        | Reason::Exit
        | Reason::X87Assist
        | Reason::Wow64Syscall
        | Reason::Wow64UnixCall
        | Reason::Syscall
        | Reason::LinuxInt80
        | Reason::LinuxSysenter
        | Reason::X87TopMiss
        | Reason::EbpNotStack => Raise::Resume,
    }
}

pub const STATUS_INTEGER_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
pub const STATUS_INTEGER_OVERFLOW: u32 = 0xC000_0095;
pub const STATUS_PRIVILEGED_INSTRUCTION: u32 = 0xC000_0096;
pub const STATUS_BREAKPOINT: u32 = 0x8000_0003;
pub const STATUS_SINGLE_STEP: u32 = 0x8000_0004;
pub const STATUS_STACK_BUFFER_OVERRUN: u32 = 0xC000_0409;

/// The `ExceptionCode` the guest's handlers see for `r`: what
/// `Wow64RaiseException` builds for an x86 vector
/// (`dlls/wow64/syscall.c:1654-1709`), or the record's own code.
pub fn guest_status(r: &Raise) -> Option<u32> {
    match r {
        Raise::Vector(0x00) => Some(STATUS_INTEGER_DIVIDE_BY_ZERO),
        Raise::Vector(0x03) | Raise::Vector(0x2d) => Some(STATUS_BREAKPOINT),
        Raise::Vector(0x04) => Some(STATUS_INTEGER_OVERFLOW),
        Raise::Vector(0x06) => Some(STATUS_ILLEGAL_INSTRUCTION),
        Raise::Vector(0x0d) => Some(STATUS_PRIVILEGED_INSTRUCTION),
        Raise::Vector(0x29) => Some(STATUS_STACK_BUFFER_OVERRUN),
        Raise::Vector(_) => Some(STATUS_ACCESS_VIOLATION),
        Raise::Record(r) => Some(r.code),
        Raise::Resume => None,
    }
}

/// `Stop::Translate { pc }`: unfetchable code is an execute fault, the rest
/// an invalid opcode.
pub fn translate_failure(pc: u64, fetchable: bool) -> Raise {
    if fetchable {
        Raise::Vector(0x06)
    } else {
        Raise::Record(ExceptionRecord::new(
            STATUS_ACCESS_VIOLATION,
            pc & 0xffff_ffff,
            &[ACCESS_EXECUTE, pc & 0xffff_ffff],
        ))
    }
}

/// `Stop::Translate { pc, error: Error::Truncated { pc: at } }` when `at == pc`:
/// the instruction started on a readable page and straddled into a locked or
/// unmapped next page. Raise an execute AV at the next page with `EIP = pc`.
pub fn truncated_fetch(pc: u64) -> Raise {
    let eip = pc & 0xffff_ffff;
    let next_page = (eip.wrapping_add(4096) & !0xfff) & 0xffff_ffff;
    Raise::Record(ExceptionRecord::new(
        STATUS_ACCESS_VIOLATION,
        eip,
        &[ACCESS_EXECUTE, next_page],
    ))
}

/// `Stop::Native { rip }` that isn't the bridge: the guest jumped to an
/// address it can't run.
pub fn stray_native(rip: u64) -> Raise {
    translate_failure(rip, false)
}

/// Live-FPSR mode (`Config::live_fpsr`, spec §5b): translated FP code keeps
/// the guest's MXCSR status flags in hardware FPSR between exits, and every
/// exit ORs FPSR into `CpuState.mxcsr`. That is exact only while FPSR holds
/// nothing the guest's MXCSR doesn't. Two things break it between runs:
/// a reload from the CPU area (`NtContinue`, `SetThreadContext`, an
/// exception handler may clear MXCSR flags), and Wine host code (unix calls
/// never restore FPSR; syscalls only when the context changed). After every
/// host return and reload, start the guest from a clean FPSR; its flags are
/// already in `mxcsr`. Returns the FPSR it cleared.
#[inline]
pub fn settle_fpsr() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: FPSR is readable and writable at EL0; only status bits change.
        unsafe {
            core::arch::asm!("mrs {}, fpsr", out(reg) v, options(nomem, nostack, preserves_flags));
            if v != 0 {
                core::arch::asm!("msr fpsr, xzr", options(nomem, nostack, preserves_flags));
            }
        }
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{Wow64Context, fx};

    fn stack(esp: u32, words: &[u32]) -> impl Fn(u32) -> u32 + '_ {
        move |a| words.get(((a - esp) / 4) as usize).copied().unwrap_or(0)
    }

    #[test]
    fn bridge_page_holds_f4as_stubs() {
        let b = Bridge { base: 0x7ffe_0000 };
        assert_eq!(b.kind(0x7ffe_0000), Some(Kind::Syscall));
        assert_eq!(b.kind(0x7ffe_0004), Some(Kind::UnixCall));
        assert_eq!(
            b.kind(0x7ffe_0002),
            None,
            "the `ret` itself is translated code"
        );
        assert_eq!(Bridge { base: 0 }.kind(0), None);
        assert_eq!(
            BRIDGE_CODE,
            [0xcd, 0x2e, 0xc3, 0xcc, 0xcd, 0x2f, 0xc3, 0xcc]
        );
    }

    #[test]
    fn stack_overflow_fault_preserves_parameter_count() {
        assert!(is_translated_fault_code(STATUS_ACCESS_VIOLATION));
        assert!(is_translated_fault_code(STATUS_GUARD_PAGE_VIOLATION));
        assert!(is_translated_fault_code(STATUS_STACK_OVERFLOW));
        assert!(!is_translated_fault_code(STATUS_ILLEGAL_INSTRUCTION));

        // Native Wine record with NumberParameters == 2 forwards `[kind, addr]`.
        let r2 = raise_for(
            Reason::Access,
            0x0040_1234,
            Some(DataFault {
                code: STATUS_STACK_OVERFLOW,
                kind: ACCESS_WRITE,
                addr: 0x0001_1ffc,
                has_params: true,
            }),
            None,
        );
        match r2 {
            Raise::Record(rec) => {
                assert_eq!(rec.code, STATUS_STACK_OVERFLOW);
                assert_eq!(rec.address, 0x0040_1234);
                assert_eq!(rec.nparams, 2);
                assert_eq!((rec.info[0], rec.info[1]), (ACCESS_WRITE, 0x0001_1ffc));
            }
            other => panic!("expected Record, got {other:?}"),
        }
        assert_eq!(guest_status(&r2), Some(STATUS_STACK_OVERFLOW));

        // 0-parameter / converted STATUS_STACK_OVERFLOW emits 0 parameters.
        let r0 = raise_for(
            Reason::Access,
            0x0040_1234,
            Some(DataFault {
                code: STATUS_STACK_OVERFLOW,
                kind: 0,
                addr: 0x0001_1ffc,
                has_params: false,
            }),
            None,
        );
        match r0 {
            Raise::Record(rec) => {
                assert_eq!(rec.code, STATUS_STACK_OVERFLOW);
                assert_eq!(rec.address, 0x0040_1234);
                assert_eq!(rec.nparams, 0);
            }
            other => panic!("expected Record, got {other:?}"),
        }
        assert_eq!(guest_status(&r0), Some(STATUS_STACK_OVERFLOW));
    }

    const ESP: u32 = 0x0019_f000;
    const HOST_SP: u64 = 0x7_ffff_ff00;

    fn at_bridge() -> CpuState {
        let mut st = CpuState::default();
        st.gpr[gpr::HOST_SP] = HOST_SP;
        st.set_esp(ESP);
        st.gpr[gpr::EAX] = 0x55;
        st
    }

    #[test]
    fn syscall_via_call_pops_the_return() {
        let mut st = at_bridge();
        st.rip = 0x7ffe_0000;
        let f = syscall_entry(
            &mut st,
            stack(ESP, &[0x7710_1234, 0x0040_5678, 11, 22]),
            true,
        );
        assert_eq!(
            f,
            SyscallFrame {
                num: 0x55,
                args: ESP + 8
            }
        );
        assert_eq!((st.rip, st.esp()), (0x7710_1234, ESP + 4));
        assert_eq!(
            st.gpr[gpr::HOST_SP],
            HOST_SP,
            "host SP never holds guest ESP"
        );
    }

    #[test]
    fn syscall_via_int_2e_resumes_at_the_ret() {
        // `Reason::Wow64Syscall` with rip = the `ret` after `int 0x2e`.
        let mut st = at_bridge();
        st.rip = 0x7ffe_0002;
        let f = syscall_entry(&mut st, stack(ESP, &[0x7710_1234]), false);
        assert_eq!(
            f,
            SyscallFrame {
                num: 0x55,
                args: ESP + 8
            }
        );
        assert_eq!(
            (st.rip, st.esp()),
            (0x7ffe_0002, ESP),
            "the translated `ret` pops"
        );
    }

    #[test]
    fn unixcall_returns_stdcall_either_way() {
        for rip in [0x7ffe_0004u64, 0x7ffe_0006] {
            let mut st = at_bridge();
            st.rip = rip;
            let u = unixcall_entry(
                &mut st,
                stack(ESP, &[0x7720_0000, 0xdead_beef, 0x1234, 7, 0x0019_f100]),
            );
            assert_eq!(
                u,
                UnixCallFrame {
                    handle: 0x1234_dead_beef,
                    code: 7,
                    args: 0x0019_f100
                }
            );
            assert_eq!((st.rip, st.esp()), (0x7720_0000, ESP + 20), "ret 16");
            assert_eq!(st.gpr[gpr::HOST_SP], HOST_SP);
        }
    }

    fn live() -> (CpuState, X86Extra) {
        let mut st = CpuState::default();
        for (i, &g) in gpr::ALL.iter().enumerate() {
            st.gpr[g] = 0x100 + i as u64;
        }
        st.gpr[gpr::HOST_SP] = HOST_SP;
        st.rip = 0x40_1000;
        st.mxcsr = 0x1f80;
        st.x87_fcw = 0x27f;
        st.x87_ftw = 0xffff;
        st.xmm[3] = 0xabcd;
        (st, X86Extra::WOW64)
    }

    #[test]
    fn fast_path_skips_fp_and_flags_until_someone_looks() {
        let (st, x) = live();
        let s = AreaSync::default();
        let mut area = Wow64Context::zeroed();
        let tok = s.enter_fast(&st, &mut area);
        assert!(s.is_stale());
        assert_eq!(
            (area.eip, area.esp, area.eax, area.ebx),
            (0x40_1000, 0x104, 0x100, 0x103)
        );
        assert_eq!(area.eflags, 0, "not packed on the fast path");
        assert_eq!(area.seg_cs, 0);
        assert!(area.extended_registers.iter().all(|&b| b == 0));
        // Nobody looked: no reload, area still stale.
        let (mut st2, mut x2) = (st, x);
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(!unsafe { s.leave_fast(tok, &mut st2, &mut x2, &area) });
        assert!(s.is_stale());
        // A GetContext completes it.
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(unsafe { s.complete(&st, &x, &mut area) });
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(!unsafe { s.complete(&st, &x, &mut area) });
        assert_eq!(area.seg_cs, 0x23);
        assert_eq!(area.eflags & 0x202, 0x202);
        assert_eq!(area.extended_registers[fx::XMM0 + 48], 0xcd);
        assert_eq!(s.stats.fast.load(Relaxed), 1);
        assert_eq!(s.stats.completed.load(Relaxed), 1);
    }

    #[test]
    fn user_callback_restore_reloads_the_outer_state() {
        // Outer unix call -> Wine saves (GetContext), runs a callback
        // (SetContext + nested Simulate clobber CpuState), restores (SetContext).
        let (outer, ox) = live();
        let s = AreaSync::default();
        let mut area = Wow64Context::zeroed();
        let mut st = outer;
        let mut x = ox;
        st.rip = 0x7720_0000; // popped to the return address before the call
        let tok = s.enter_fast(&st, &mut area);
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        unsafe { s.complete(&st, &x, &mut area) };
        let saved = area;
        // Callback: new context, nested run clobbers the live state.
        area.eip = 0x7730_0000;
        s.note_set();
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        unsafe { s.reload(&mut st, &mut x, &area) };
        st.gpr[gpr::EBX] = 0xbad;
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        unsafe { s.flush_full(&st, &x, &mut area) }; // NtCallbackReturn is a syscall
        // Restore.
        area = saved;
        s.note_set();
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(unsafe { s.leave_fast(tok, &mut st, &mut x, &area) });
        assert_eq!(st.rip, 0x7720_0000);
        assert_eq!(st.gpr[gpr::EBX], 0x103);
        assert_eq!(st.xmm[3], 0xabcd);
    }

    #[test]
    fn a_rewritten_register_is_noticed_without_set_context() {
        let (mut st, mut x) = live();
        let s = AreaSync::default();
        let mut area = Wow64Context::zeroed();
        let tok = s.enter_fast(&st, &mut area);
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        unsafe { s.complete(&st, &x, &mut area) };
        area.esi = 0x1234; // written behind our back (unix side, another process)
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(unsafe { s.leave_fast(tok, &mut st, &mut x, &area) });
        assert_eq!(st.gpr[gpr::ESI], 0x1234);
    }

    #[test]
    fn full_path_flushes_everything() {
        let (st, x) = live();
        let s = AreaSync::default();
        let mut area = Wow64Context::zeroed();
        s.enter_fast(&st, &mut area);
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        unsafe { s.flush_full(&st, &x, &mut area) };
        assert!(!s.is_stale());
        assert_eq!(area.seg_cs, 0x23);
        assert_eq!(area.ebx, 0x103);
    }

    #[test]
    fn nested_sim_entry_invalidates_leave_fast_even_when_area_words_match() {
        let (st, mut x) = live();
        let s = AreaSync::new(false);
        let mut area = Wow64Context::zeroed();
        let tok = s.enter_fast(&st, &mut area);
        // Simulate a nested `Wow64KiUserCallbackDispatcher` -> `BTCpuSimulate`:
        // `note_sim_entry` bumps `sim_gen` while `set_gen` stays unchanged, the
        // nested callback clobbers `CpuState`, and `NtCallbackReturn` restores
        // `area` verbatim so `cur_words == tok.words`.
        s.note_sim_entry();
        let mut clobbered = st;
        clobbered.rip = 0xdead_beef;
        clobbered.gpr[gpr::ESP] = 0x0019_0000;
        assert!(s.sim_gen_changed(&tok));
        assert!(!s.set_gen_changed(&tok));
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(unsafe { s.leave_fast(tok, &mut clobbered, &mut x, &area) });
        assert_eq!(clobbered.rip, st.rip);
        assert_eq!(clobbered.gpr[gpr::ESP], st.gpr[gpr::ESP]);
        assert_eq!(clobbered.gpr[gpr::EBP], st.gpr[gpr::EBP]);
    }

    #[test]
    fn faults_map_to_wow64_raises() {
        let st = |r| guest_status(&r).unwrap();
        let cases = [
            (
                Reason::Divide,
                Raise::Vector(0),
                STATUS_INTEGER_DIVIDE_BY_ZERO,
            ),
            (Reason::Breakpoint, Raise::Vector(3), STATUS_BREAKPOINT),
            (Reason::Overflow, Raise::Vector(4), STATUS_INTEGER_OVERFLOW),
            (
                Reason::InvalidOpcode,
                Raise::Vector(6),
                STATUS_ILLEGAL_INSTRUCTION,
            ),
            (
                Reason::Privileged,
                Raise::Vector(0xd),
                STATUS_PRIVILEGED_INSTRUCTION,
            ),
        ];
        for (reason, raise, status) in cases {
            let r = raise_for(reason, 0x40_1000, None, None);
            assert_eq!(r, raise, "{reason:?}");
            assert_eq!(st(r), status, "{reason:?}");
        }
        // User-mode #GP(0) maps to STATUS_ACCESS_VIOLATION.
        let gp = raise_for(Reason::Protection, 0x40_1000, None, None);
        assert_eq!(st(gp), STATUS_ACCESS_VIOLATION);
        assert_eq!(
            raise_for(Reason::Protection, 0, None, Some([0xcd, 0x29])),
            Raise::Vector(0x29)
        );
        assert_eq!(st(Raise::Vector(0x29)), STATUS_STACK_BUFFER_OVERRUN);
        assert_eq!(
            raise_for(Reason::Protection, 0, None, Some([0xcd, 0x2d])),
            Raise::Vector(0x2d)
        );
        let int2c = raise_for(Reason::Protection, 0x40_1000, None, Some([0xcd, 0x2c]));
        assert_eq!(st(int2c), STATUS_ASSERTION_FAILURE);
        let xm = raise_for(Reason::SimdFp, 0x40_1000, None, None);
        assert_eq!(st(xm), STATUS_FLOAT_MULTIPLE_TRAPS);
        // #DB trap: STATUS_SINGLE_STEP at the next instruction, no params.
        let Raise::Record(r) = raise_for(Reason::SingleStep, 0x1_0040_100a, None, None) else {
            panic!()
        };
        assert_eq!(
            (r.code, r.address, r.nparams),
            (STATUS_SINGLE_STEP, 0x40_100a, 0)
        );
        for r in [
            Reason::Timeout,
            Reason::Wow64Syscall,
            Reason::Wow64UnixCall,
            Reason::X87Assist,
        ] {
            assert_eq!(raise_for(r, 0, None, None), Raise::Resume);
        }
        let f = DataFault {
            code: STATUS_ACCESS_VIOLATION,
            kind: ACCESS_WRITE,
            addr: 0x1234,
            has_params: true,
        };
        let Raise::Record(r) = raise_for(Reason::Access, 0x40_1000, Some(f), None) else {
            panic!()
        };
        assert_eq!(
            (r.code, r.address, r.nparams, r.info[0], r.info[1]),
            (STATUS_ACCESS_VIOLATION, 0x40_1000, 2, 1, 0x1234)
        );
        // A guarded `[x + d]` that wrapped: the guard at 4 GiB, or below 0.
        for (host, guest) in [(0x1_0000_0010, 0x10), (0xffff_ffff_ffff_fffe, 0xffff_fffe)] {
            let f = DataFault {
                code: STATUS_ACCESS_VIOLATION,
                kind: ACCESS_READ,
                addr: host,
                has_params: true,
            };
            let Raise::Record(r) = raise_for(Reason::Access, 0x40_1000, Some(f), None) else {
                panic!()
            };
            assert_eq!(r.info[1], guest);
        }
        let Raise::Record(r) = raise_for(Reason::Access, 0x5000, None, None) else {
            panic!()
        };
        assert_eq!((r.info[0], r.info[1]), (ACCESS_EXECUTE, 0x5000));
        assert_eq!(translate_failure(0x5000, true), Raise::Vector(6));
        let Raise::Record(r) = truncated_fetch(0x40_1ffe) else {
            panic!()
        };
        assert_eq!(
            (r.code, r.address, r.nparams, r.info[0], r.info[1]),
            (
                STATUS_ACCESS_VIOLATION,
                0x40_1ffe,
                2,
                ACCESS_EXECUTE,
                0x40_2000
            )
        );
        let Raise::Record(r) = truncated_fetch(0xffff_fffe) else {
            panic!()
        };
        assert_eq!((r.address, r.info[1]), (0xffff_fffe, 0));
        assert_eq!(core::mem::size_of::<ExceptionRecord>(), 152);
        assert_eq!(core::mem::offset_of!(ExceptionRecord, info), 32);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn settle_fpsr_clears_stray_status_flags() {
        let read = || {
            let v: u64;
            // SAFETY: FPSR read at EL0.
            unsafe { core::arch::asm!("mrs {}, fpsr", out(reg) v, options(nomem, nostack)) };
            v
        };
        // IOC | DZC | OFC | UFC | IXC | IDC: what host float code leaves behind.
        // SAFETY: FPSR write at EL0; this test thread runs no other FP code.
        unsafe { core::arch::asm!("msr fpsr, {}", in(reg) 0x9fu64, options(nomem, nostack)) };
        assert_eq!(settle_fpsr(), 0x9f);
        assert_eq!(read(), 0);
        assert_eq!(settle_fpsr(), 0, "a clean FPSR is left alone");
        assert_eq!(read(), 0);
    }

    #[test]
    fn reload_fast_regs_maps_every_gpr_accurately() {
        let s = AreaSync::new(false);
        let mut area = Wow64Context::zeroed();
        area.eip = 0x7710_0001;
        area.eax = 0x1111_0002;
        area.ecx = 0x2222_0003;
        area.edx = 0x3333_0004;
        area.ebx = 0x4444_0005;
        area.esp = 0x5555_0006;
        area.ebp = 0x6666_0007;
        area.esi = 0x7777_0008;
        area.edi = 0x8888_0009;
        let mut st = CpuState::default();
        st.gpr[gpr::HOST_SP] = HOST_SP;
        s.reload_fast_regs(&mut st, &area);
        assert_eq!(st.rip, 0x7710_0001);
        assert_eq!(st.gpr[gpr::EAX], 0x1111_0002);
        assert_eq!(st.gpr[gpr::ECX], 0x2222_0003);
        assert_eq!(st.gpr[gpr::EDX], 0x3333_0004);
        assert_eq!(st.gpr[gpr::EBX], 0x4444_0005);
        assert_eq!(st.esp(), 0x5555_0006);
        assert_eq!(st.gpr[gpr::EBP], 0x6666_0007);
        assert_eq!(st.gpr[gpr::ESI], 0x7777_0008);
        assert_eq!(st.gpr[gpr::EDI], 0x8888_0009);
        assert_eq!(st.gpr[gpr::HOST_SP], HOST_SP, "host SP untouched");
    }

    #[test]
    fn fast_unixcall_asm_layout_contracts() {
        use core::mem::offset_of;
        // `AreaSync` offsets consumed by `armor_wow64_unixcall_fast` and `armor_wow64_syscall_fast`.
        assert_eq!(AreaSync::OFF_STALE, 0);
        assert_eq!(AreaSync::OFF_SET_GEN, 8);
        assert_eq!(AreaSync::OFF_SIM_GEN, 16);
        assert_eq!(AreaSync::OFF_STATS_FAST, 24);
        // `Wow64Context` pairs stored with 4x `stp w` + 1x `str w`.
        assert_eq!(offset_of!(Wow64Context, edi), 0x9c);
        assert_eq!(offset_of!(Wow64Context, esi), 0xa0);
        assert_eq!(offset_of!(Wow64Context, ebx), 0xa4);
        assert_eq!(offset_of!(Wow64Context, edx), 0xa8);
        assert_eq!(offset_of!(Wow64Context, ecx), 0xac);
        assert_eq!(offset_of!(Wow64Context, eax), 0xb0);
        assert_eq!(offset_of!(Wow64Context, ebp), 0xb4);
        assert_eq!(offset_of!(Wow64Context, eip), 0xb8);
        assert_eq!(offset_of!(Wow64Context, esp), 0xc4);
        // `OFF_FP_ARMED` (4-byte word) covers byte 0 (SSE) and byte 1 (`OFF_X87_ARMED`, `0x100`).
        assert_eq!(
            armor_runtime::rt::OFF_FP_ARMED + 1,
            armor_runtime::rt::OFF_X87_ARMED
        );
        assert_eq!(armor_runtime::rt::OFF_FP_ARMED % 4, 0);
        // `X87_FSW` is 2-byte aligned and within `ldrh`/`strh` unsigned imm12 range.
        assert_eq!(armor_core::state::X87_FSW % 2, 0);
        const { assert!(armor_core::state::X87_FSW / 2 < 4096) };
        // `Reason::Access` encoded by `armor_wow64_{unixcall,syscall}_fault`.
        assert_eq!(Reason::Access as u64, 3);
        // `glue::enter` frame layout popped by `.Lslow_ret`.
        assert_eq!(armor_runtime::glue::FRAME_BYTES, 176);
    }

    #[test]
    fn fast_unixcall_eligibility_checks_every_slow_condition() {
        let base = FastUnixCheck {
            poll: 0,
            xpwl: 0,
            eflags_sys: 0,
            mxcsr: 0x1f80,
            sampler_on: false,
            dispatch: 0x7fff_1000_0000,
            esp: 0x0019_f000,
        };
        assert!(unixcall_fast_eligible(&base));
        assert!(unixcall_fast_eligible(&FastUnixCheck {
            esp: 0xffff_ffeb,
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck { poll: 1, ..base }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            poll: armor_runtime::rt::FLUSH,
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck { xpwl: 1, ..base }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            eflags_sys: 1 << 8,
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            mxcsr: 0x1f00,
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            sampler_on: true,
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            dispatch: 0,
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck { esp: 0, ..base }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            esp: 0xffff_ffec, // + 20 wraps 4 GiB
            ..base
        }));
        assert!(!unixcall_fast_eligible(&FastUnixCheck {
            esp: 0x1_0019_f000, // upper 32 bits non-zero
            ..base
        }));
    }

    #[test]
    fn fast_syscall_eligibility_checks_every_slow_condition() {
        let base = FastSyscallCheck {
            poll: 0,
            xpwl: 0,
            eflags_sys: 0,
            mxcsr: 0x1f80,
            disabled: false,
            syscall_fn: 0x7fff_2000_0000,
            esp: 0x0019_f000,
        };
        assert!(syscall_fast_eligible(&base));
        assert!(syscall_fast_eligible(&FastSyscallCheck {
            esp: 0xffff_fff7, // + 8 = 0xffff_ffff (still < 4 GiB)
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            poll: 1,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            poll: armor_runtime::rt::FLUSH,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            xpwl: 1,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            eflags_sys: 1 << 8,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            mxcsr: 0x1f00,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            disabled: true,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            syscall_fn: 0,
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck { esp: 0, ..base }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            esp: 0xffff_fff8, // + 8 wraps 4 GiB
            ..base
        }));
        assert!(!syscall_fast_eligible(&FastSyscallCheck {
            esp: 0x1_0019_f000, // upper 32 bits non-zero
            ..base
        }));
    }

    #[test]
    fn fast_bridge_fp_disarm_folds_sse_and_x87_accurately() {
        // Unarmed: no fold.
        let (mut mxcsr, mut fsw) = (0x1f80u32, 0x3800u16);
        assert!(!fold_bridge_fp_disarm(0, 0x9f, &mut mxcsr, &mut fsw));
        assert_eq!((mxcsr, fsw), (0x1f80, 0x3800));

        // SSE armed (mode 1 and live-FPSR mode 2): folds IOC/DZC/OFC/UFC/IXC + IDC->DE into MXCSR.
        for mode in [1u32, 2u32] {
            let (mut mxcsr, mut fsw) = (0x1f80u32, 0x3800u16);
            // IOC(bit0) | DZC(bit1) | OFC(bit2) | UFC(bit3) | IXC(bit4) | IDC(bit7)
            assert!(fold_bridge_fp_disarm(mode, 0x9f, &mut mxcsr, &mut fsw));
            assert_eq!(mxcsr, 0x1f80 | 0x3f, "mode {mode} folds all 6 MXCSR flags");
            assert_eq!(fsw, 0x3800, "SSE disarm must not touch x87_fsw");
        }
        // SSE armed with only IDC (bit 7) sets DE (bit 1) in MXCSR.
        let (mut mxcsr, mut fsw) = (0x1f80u32, 0u16);
        assert!(fold_bridge_fp_disarm(2, 1 << 7, &mut mxcsr, &mut fsw));
        assert_eq!(mxcsr, 0x1f80 | 0x02);
        assert_eq!(fsw, 0);

        // x87 armed (`0x0100`): folds ONLY FPSR.IOC (bit 0) into x87_fsw.IE (bit 0), never MXCSR.
        let (mut mxcsr, mut fsw) = (0x1f80u32, 0x2000u16);
        assert!(fold_bridge_fp_disarm(0x0100, 0x9e, &mut mxcsr, &mut fsw));
        assert_eq!(mxcsr, 0x1f80, "x87 disarm must never leak FPSR into MXCSR");
        assert_eq!(fsw, 0x2000, "non-IOC bits must not set x87_fsw.IE");

        assert!(fold_bridge_fp_disarm(0x0100, 0x9f, &mut mxcsr, &mut fsw));
        assert_eq!(mxcsr, 0x1f80);
        assert_eq!(fsw, 0x2001, "FPSR.IOC sets x87_fsw.IE");
    }

    #[test]
    fn fast_token_from_parts_matches_enter_fast_and_handles_nested_callback() {
        let (outer, ox) = live();
        let s = AreaSync::new(false);
        let mut area = Wow64Context::zeroed();
        let mut st = outer;
        let mut x = ox;
        // Replicate what `armor_wow64_unixcall_fast` writes before `blr`:
        // fast-store 9 words, mark stale, capture (set_gen, sim_gen, words).
        let tok_enter = s.enter_fast(&st, &mut area);
        let tok_asm = FastToken::from_parts(0, 0, fast_words(&area));
        assert_eq!(tok_asm, tok_enter);
        assert!(s.is_stale());

        // Clean return: no reload, area remains stale.
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(!unsafe { s.leave_fast(tok_asm, &mut st, &mut x, &area) });
        assert!(s.is_stale());

        // Simulated concurrent `BTCpuGetContext` while inside fast unixcall:
        // completes `*area` from `st` (exact XMM/x87/EFlags/segments).
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(unsafe { s.complete(&st, &x, &mut area) });
        assert!(!s.is_stale());
        assert_eq!(area.extended_registers[fx::XMM0 + 48], 0xcd);

        // Simulated nested `BTCpuSimulate` callback (bumps `sim_gen`, NOT `set_gen`):
        // outer non-fast state is preserved by `SavedNonFast`, while Wine restores
        // the 9 fast integer words into `*area`.
        let tok2 = s.enter_fast(&st, &mut area);
        let tok2_asm = FastToken::from_parts(0, 0, tok2.words());
        s.note_sim_entry();
        let mut clobbered = st;
        clobbered.rip = 0xbad0_0000;
        clobbered.gpr[gpr::EBX] = 0xbad1;
        clobbered.gpr[gpr::ESP] = 0xbad2;
        assert!(s.sim_gen_changed(&tok2_asm));
        assert!(!s.set_gen_changed(&tok2_asm));
        s.reload_fast_regs(&mut clobbered, &area);
        assert_eq!(clobbered.rip, outer.rip);
        assert_eq!(clobbered.gpr[gpr::EBX], outer.gpr[gpr::EBX]);
        assert_eq!(clobbered.esp(), outer.esp());
        assert_eq!(clobbered.gpr[gpr::ESI], outer.gpr[gpr::ESI]);
        assert_eq!(clobbered.gpr[gpr::EDI], outer.gpr[gpr::EDI]);

        // Simulated `BTCpuSetContext` during fast unixcall: bumps `set_gen` and
        // forces full reload via `leave_fast`.
        area.ebx = 0xface_b00c;
        s.note_set();
        assert!(s.set_gen_changed(&tok2_asm));
        // SAFETY: `area` is a live local `Wow64Context` (`avx == false`).
        assert!(unsafe { s.leave_fast(tok2_asm, &mut clobbered, &mut x, &area) });
        assert_eq!(clobbered.gpr[gpr::EBX], 0xface_b00c);
    }
}
