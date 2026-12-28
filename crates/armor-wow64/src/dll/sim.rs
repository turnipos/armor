//! `ARMOR_WOW64=armor`: Armor runs the 32-bit guest. Process and thread
//! state, the simulate loop with the two-tier bridge, context get/set,
//! fault recovery and the memory notifications.

use super::diskio;
use super::heap::HEAP;
use super::host::{self, Wow64Host, query_cached, query_raw};
use super::nt::*;
use super::rt::{self, line, teb};
use crate::bridge::{self, AreaSync, Bridge, DataFault, FastToken, Kind, Raise};
use crate::context::{Wow64Context, X86Extra, gpr};
use crate::{engine, mem};
use alloc::boxed::Box;
use armor_core::state::{self, CpuState, Reason};
use armor_runtime::rt::{
    OFF_FP_ARMED, W_FAULT_ADDR, W_GLUE_POLL, W_GLUE_RET, W_IN_SIM, W_INEXACT, W_ISB_SEQ, W_POLL,
    W_RAS_SP, W_XPWL, off,
};
use armor_runtime::{BarrierMode, Cache, Config, Stop, Thread};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicUsize, Ordering::*};

static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Active 32-bit wrap-guard mode: `0 = None/revoked`, `1 = Ends`, `2 = Full`.
static WRAP_GUARD_ACTIVE: AtomicU8 = AtomicU8::new(0);
static AVX_ENABLED: AtomicBool = AtomicBool::new(false);
static NTDLL_HINTED: AtomicBool = AtomicBool::new(false);
static CACHE: AtomicPtr<Cache<Wow64Host>> = AtomicPtr::new(core::ptr::null_mut());
static BRIDGE_BASE: AtomicU32 = AtomicU32::new(0);
static UNIX_DISPATCH: AtomicUsize = AtomicUsize::new(0);
static EXEC_FLAGS: AtomicU32 = AtomicU32::new(0);

/// Global parameters read lock-free by `armor_wow64_unixcall_fast` and
/// `armor_wow64_syscall_fast`.
#[repr(C)]
struct Wow64Fast {
    /// Bit 0: `BarrierMode::Fence` (`1` => emit `dmb ish` after `W_IN_SIM = 1`).
    /// Bit 1: fast unixcall disabled (sampler active or `ARMOR_WOW64_FAST_UNIXCALL=0`).
    /// Bit 2: `!afp` (`1` => host lacks FEAT_AFP, so `FPCR == 0` satisfies default
    /// `mxcsr == 0x1f80` and fast return can pre-arm `OFF_FP_ARMED = 2`).
    /// Bit 3: fast syscall disabled (sampler active, `ARMOR_WOW64_FAST_UNIXCALL=0`,
    /// or `ARMOR_WOW64_FAST_SYSCALL=0`).
    flags: AtomicU32,
    /// Guest EIP of the unixcall bridge stub (`BRIDGE_BASE + 4`), reloaded into
    /// `w16` on cold bailout (`armor_wow64_unixcall_slow` / `fault`) so `glue::poll`
    /// and `glue::trap` always observe the exact bridge EIP.
    unixcall_rip: AtomicU32,
    /// Guest EIP of the syscall bridge stub (`BRIDGE_BASE + 0`), reloaded into
    /// `w16` on cold bailout (`armor_wow64_syscall_slow` / `fault`).
    syscall_rip: AtomicU32,
    _pad: u32,
    unix_dispatch: AtomicUsize,
    syscall_fn: AtomicUsize,
    has_reused: AtomicPtr<AtomicBool>,
    pub_seq: AtomicPtr<AtomicU64>,
}

const FAST_FLAG_FENCE: u32 = 1 << 0;
const FAST_FLAG_DISABLED: u32 = 1 << 1;
const FAST_FLAG_NO_AFP: u32 = 1 << 2;
const FAST_FLAG_SYSCALL_DISABLED: u32 = 1 << 3;

static WOW64_FAST: Wow64Fast = Wow64Fast {
    flags: AtomicU32::new(FAST_FLAG_DISABLED | FAST_FLAG_SYSCALL_DISABLED),
    unixcall_rip: AtomicU32::new(0),
    syscall_rip: AtomicU32::new(0),
    _pad: 0,
    unix_dispatch: AtomicUsize::new(0),
    syscall_fn: AtomicUsize::new(0),
    has_reused: AtomicPtr::new(core::ptr::null_mut()),
    pub_seq: AtomicPtr::new(core::ptr::null_mut()),
};

pub fn active() -> bool {
    ACTIVE.load(Acquire)
}

pub fn avx_enabled() -> bool {
    AVX_ENABLED.load(Acquire)
}

pub fn bridge() -> Bridge {
    Bridge {
        base: BRIDGE_BASE.load(Relaxed),
    }
}

fn cache() -> &'static Cache<Wow64Host> {
    // SAFETY: set once in `process_init` before ACTIVE, never freed.
    unsafe { &*CACHE.load(Acquire) }
}

/// `CHPE_V2_CPU_AREA_INFO` (Wine `include/winternl.h`): Wine reads
/// `InSimulation` and rings `SuspendDoorbell` to suspend a simulating thread.
#[repr(C)]
#[derive(Debug)]
struct CpuAreaInfo {
    /// Written with atomic stores so LTO cannot dead-store-eliminate the `0`
    /// before host syscalls (`SIGUSR1` / `usr1_handler` reads this async).
    in_simulation: AtomicU8,
    in_syscall_callback: AtomicU8,
    _pad: [u8; 6],
    emulator_stack_base: u64,
    emulator_stack_limit: u64,
    context_amd64: u64,
    suspend_doorbell: *mut u32,
    loading_module_modflag: u64,
    emulator_data: [u64; 4],
    emulator_data_inline: u64,
}

/// Non-fast `CpuState` + `X86Extra` snapshot saved ONLY when a nested
/// `BTCpuSimulate` (user callback) re-enters while an outer `unixcall` used
/// `enter_fast` (so `Wow64KiUserCallbackDispatcher`'s saved outer context only
/// held the 9 fast integer words). Zero cost on non-callback unixcalls.
#[derive(Clone, Debug)]
struct SavedNonFast {
    nzcv: u64,
    pf: u8,
    af: u8,
    df: u8,
    eflags_sys: u32,
    mxcsr: u32,
    xmm: [u128; 8],
    ymm_hi: [u128; 8],
    ymm_clean: u8,
    x87_st: [u64; 8],
    x87_fcw: u16,
    x87_fsw: u16,
    x87_ftw: u16,
    x87_fip: u64,
    x87_mmx_mask: u16,
    extra: X86Extra,
}

impl SavedNonFast {
    fn capture(st: &CpuState, extra: &X86Extra) -> Self {
        let mut xmm = [0u128; 8];
        xmm.copy_from_slice(&st.xmm[..8]);
        let mut ymm_hi = [0u128; 8];
        ymm_hi.copy_from_slice(&st.ymm_hi[..8]);
        Self {
            nzcv: st.nzcv,
            pf: st.pf,
            af: st.af,
            df: st.df,
            eflags_sys: st.eflags_sys,
            mxcsr: st.mxcsr,
            xmm,
            ymm_hi,
            ymm_clean: st.ymm_clean,
            x87_st: st.x87_st,
            x87_fcw: st.x87_fcw,
            x87_fsw: st.x87_fsw,
            x87_ftw: st.x87_ftw,
            x87_fip: st.x87_fip,
            x87_mmx_mask: st.x87_mmx_mask,
            extra: *extra,
        }
    }

    fn restore(&self, st: &mut CpuState, extra: &mut X86Extra) {
        st.nzcv = self.nzcv;
        st.pf = self.pf;
        st.af = self.af;
        st.df = self.df;
        st.eflags_sys = self.eflags_sys;
        st.mxcsr = self.mxcsr;
        st.xmm[..8].copy_from_slice(&self.xmm);
        st.ymm_hi[..8].copy_from_slice(&self.ymm_hi);
        st.ymm_clean = self.ymm_clean;
        st.x87_st = self.x87_st;
        st.x87_fcw = self.x87_fcw;
        st.x87_fsw = self.x87_fsw;
        st.x87_ftw = self.x87_ftw;
        st.x87_fip = self.x87_fip;
        st.x87_mmx_mask = self.x87_mmx_mask;
        *extra = self.extra;
    }
}

/// One per guest thread, in `TlsSlots[TLS_ARMOR_THREAD]`.
/// `#[repr(C)]` so `armor_wow64_unixcall_fast` reads `area`, `cpu_area`,
/// `sync`, and `nested_depth` at compile-time verified offsets.
#[repr(C)]
#[derive(Debug)]
struct ThreadData {
    /// This thread's `WOW64_CONTEXT` in its CPU area.
    area: *mut Wow64Context,
    cpu_area: CpuAreaInfo,
    sync: AreaSync,
    /// Mirror of `nested_fast.len()`, readable in one load by `armor_wow64_unixcall_fast`.
    nested_depth: usize,
    thread: Thread,
    extra: X86Extra,
    /// A data fault recorded by `reset_to_consistent_state`.
    fault: Option<DataFault>,
    /// The next `Access` stop is an inline-SMC re-dispatch, not a fault.
    retry: bool,
    /// Base of this thread's host stack (above 4 GiB); `gpr[4]` points near its top.
    host_stack: u64,
    /// Cached pointer to `xpwl->work_list` for `syscall` (avoids per-syscall TEB chase).
    xpwl: Option<*const AtomicU32>,
    /// Stack of outer non-fast state saved when `BTCpuSimulate` is entered
    /// recursively while an outer `unixcall` has `sync.is_stale() == true`.
    nested_fast: Vec<SavedNonFast>,
    /// 4-entry generation-checked front-cache for `host::query_cached` (lock-free).
    vm_cache: mem::ThreadVmCache,
}

/// Pointer to this thread's private `ThreadVmCache`, or `None` before
/// `BTCpuThreadInit` / after `BTCpuThreadTerm`.
pub(super) fn thread_vm_cache() -> Option<*mut mem::ThreadVmCache> {
    let p = this_thread();
    if p.is_null() {
        return None;
    }
    // SAFETY: `p` is this thread's live `ThreadData`; callers never hold
    // `&mut ThreadData` across `query_cached`.
    Some(unsafe { core::ptr::addr_of_mut!((*p).vm_cache) })
}

/// Per-thread host stack for the runtime glue (`CpuState.gpr[4]` -> SP).
/// `Mode::X86` code never touches SP; the glue and its helpers do.
const HOST_STACK_LEN: usize = 256 << 10;

/// # Safety
/// `teb` is a live TEB64.
unsafe fn thread_data_of(teb: usize) -> *mut ThreadData {
    // SAFETY: the caller's TEB; the slot holds our pointer or 0.
    unsafe { *rt::tls_slot(teb, rt::TLS_ARMOR_THREAD) as *mut ThreadData }
}

fn this_thread() -> *mut ThreadData {
    // SAFETY: our own TEB.
    unsafe { thread_data_of(teb()) }
}

/// Why Armor can't start. With the proxy it is logged here and the caller proxies to FEX; a
/// standalone build has no proxy, so the caller logs the reason and ends the process.
fn log_fail(what: &'static str) -> Result<(), &'static str> {
    #[cfg(feature = "proxy")]
    line("armor: ").s(what).s(" -> proxy").err();
    Err(what)
}

/// Synchronously transition the code cache out of single-thread TSO mode
/// (e.g. on a writable shared view mapping).
pub fn force_multi_thread() {
    if !CACHE.load(Acquire).is_null() {
        cache().force_multi_thread(None);
    }
}

/// 4-step runtime probe verifying that Wine's WoW64 `KUSER_SHARED_DATA.XState`
/// and the main thread's `WOW64_CONTEXT` carry a valid, writable `CONTEXT_EX`
/// + `XSTATE` chunk for `YMM0..YMM7` before enabling AVX/AVX2/FMA3/BMI2.
fn wow64_xstate_available() -> bool {
    use armor_runtime::xstate;
    const KUSD_XSTATE_ENABLED: u64 = 0x7ffe_03d8;
    const KUSD_XSTATE_SIZE: u64 = 0x7ffe_03e8;
    const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;
    // 1. Check KUSER_SHARED_DATA.XState before dereferencing past `0x2cc`
    //    (Wine sets CONTEXT_I386_XSTATE unconditionally in syscall frames,
    //    while `init_thread_stack` allocates CONTEXT_EX iff EnabledFeatures != 0).
    let Some(kusd) = host::query_raw(KUSD_XSTATE_ENABLED) else {
        return false;
    };
    if kusd.state != mem::MEM_COMMIT || kusd.protect & mem::PAGE_GUARD != 0 {
        return false;
    }
    // SAFETY: `KUSER_SHARED_DATA` at `0x7ffe_0000` is committed and readable.
    let (enabled, sz) = unsafe {
        (
            core::ptr::read_volatile(KUSD_XSTATE_ENABLED as *const u64),
            core::ptr::read_volatile(KUSD_XSTATE_SIZE as *const u32),
        )
    };
    let min_xsave = 512 + (xstate::XSTATE_HEADER_SIZE + xstate::WOW64_YMM_HI_SIZE) as u32;
    if (enabled & xstate::XSTATE_AVX_BIT) == 0 || sz < min_xsave {
        return false;
    }
    // 2. Locate the current thread's WoW64 CPU area.
    let mut area: PVOID = core::ptr::null_mut();
    let mut machine = 0u16;
    // SAFETY: out-pointers to locals.
    let st = unsafe { RtlWow64GetCurrentCpuArea(&mut machine, &mut area, core::ptr::null_mut()) };
    if st < 0 || machine != IMAGE_FILE_MACHINE_I386 || area.is_null() {
        return false;
    }
    // 3. Validate inline `CONTEXT_EX` at `area + 0x2cc` and its `XState` chunk.
    // SAFETY: `KUSER_SHARED_DATA.XState` is enabled and `area` is the live WoW64 CPU area.
    let Some((xs, xs_len)) = (unsafe { xstate::locate_wow64_xstate_header(area as *const u8) })
    else {
        return false;
    };
    // 4. Verify `[xs, xs + xs_len)` is committed, non-guard, writable memory.
    let xs_addr = xs as u64;
    let Some(xs_end) = xs_addr.checked_add(u64::from(xs_len)) else {
        return false;
    };
    let mut at = xs_addr;
    while at < xs_end {
        let Some(mbi) = host::query_raw(at) else {
            return false;
        };
        let p = mbi.protect & 0xff;
        let rw = matches!(
            p,
            mem::PAGE_READWRITE | mem::PAGE_EXECUTE_READWRITE | mem::PAGE_WRITECOPY
        );
        if mbi.state != mem::MEM_COMMIT || mbi.protect & mem::PAGE_GUARD != 0 || !rw {
            return false;
        }
        let Some(next) = mbi.base.checked_add(mbi.region_size) else {
            return false;
        };
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

#[inline(never)]
fn new_cache_boxed(host: Wow64Host, cfg: Config) -> Result<*mut Cache<Wow64Host>, &'static str> {
    let Ok(c) = Cache::new(host, cfg) else {
        return Err("code cache");
    };
    Ok(Box::into_raw(Box::new(c)))
}

/// Bring Armor up for this process. `Err(why)`: the caller proxies to FEX (or, standalone, dies).
#[inline(never)]
pub fn process_init() -> Result<(), &'static str> {
    // Nothing may allocate until `HEAP.init()`: before it only stack-buffer
    // environment reads (`rt::env`, `rt::env_raw`) and logging.
    rt::init_log();
    let features = host::features();
    let base = armor_core::Options {
        features: features.to_core(),
        ..armor_core::Options::default()
    };
    if !features.meets_baseline() {
        return log_fail("host below Armor's baseline (LSE, LSE2, LRCPC2, FlagM, FRINTTS)");
    }
    // Before any of Armor's own memory: the guard must be ours, at 4 GiB (or its ends).
    let want_guard = engine::wrap_guard_wanted(&rt::env_raw);
    let probe = if want_guard {
        host::reserve_wrap_guard()
    } else {
        host::WrapGuardProbe {
            kind: host::WrapGuardKind::None,
            st_hi: 0,
            st_4g: 0,
        }
    };
    let guard_kind = probe.kind;
    match guard_kind {
        host::WrapGuardKind::Full => {}
        host::WrapGuardKind::Ends => {
            line("armor: 4 GiB occupied; using two-sided 32-bit wrap-guard ends").out();
        }
        host::WrapGuardKind::None if want_guard => {
            line("armor: no 4 GiB wrap guard: 32-bit addresses keep the wrap").out();
        }
        host::WrapGuardKind::None => {}
    }
    match HEAP.init() {
        Ok(h) => line("armor: heap ").x(h).s(" (above 4 GiB)").out(),
        Err(_) => return log_fail("no heap above 4 GiB"),
    }
    // ARMOR_* switches, then FEX-compatible settings (`armor_runtime::knobs`):
    // `rt::env_string` allocates, so only now.
    let knobs = engine::Knobs::from_env(&rt::env_string);
    const _: () = assert!(
        armor_runtime::sampler::SUPPORTED,
        "ARMOR_SAMPLE_RIP needs CNTVCT_EL0"
    );
    if knobs.sample_rip && !armor_runtime::sampler::enable() {
        line("armor: ARMOR_SAMPLE_RIP=1 ignored: no CNTFRQ_EL0").out();
    }
    if knobs.x87_full {
        line("armor: full x87 precision requested (ARMOR_X87=full or FEX_X87REDUCEDPRECISION=0): not implemented, x87 stays f64 with exact fild/fistp m64").out();
    }
    let Some(mut opts) = engine::x86_options(base, knobs) else {
        return log_fail("no 32-bit translator options");
    };
    opts.wrap_guard = opts.wrap_guard && guard_kind == host::WrapGuardKind::Full;
    opts.wrap_guard_ends =
        want_guard && knobs.wrap_guard && guard_kind == host::WrapGuardKind::Ends;
    let wrap_guard = opts.wrap_guard;
    let wrap_guard_ends = opts.wrap_guard_ends;
    WRAP_GUARD_ACTIVE.store(
        if wrap_guard {
            2
        } else if wrap_guard_ends {
            1
        } else {
            0
        },
        Release,
    );
    let xstate_ok = opts.avx && wow64_xstate_available();
    if opts.avx && !xstate_ok {
        line("armor: WoW64 AVX disabled (no WOW64_CONTEXT_XSTATE)").out();
    }
    opts.avx = xstate_ok;
    AVX_ENABLED.store(xstate_ok, Release);
    opts.hw_tso = !knobs.strict_tso && knobs.hw_tso && features.hw_tso;
    opts.cpu_count = rt::host_cpu_count();
    let no_afp = !(opts.features.afp && features.afp);
    let cache_dir = diskio::resolve_cache_dir();
    let disk_cache = cache_dir.is_some();
    let barrier = host::barrier_probe();
    let host = Wow64Host {
        features,
        barrier,
        cache_dir,
    };
    // 2 x 256 MiB arenas + 16K-entry L2 (256 KiB; `Table::grown_for` pre-sizes
    // on warm `.armorcache` loads); reserved above 4 GiB, committed lazily.
    let cfg = Config {
        arena_size: 256 << 20,
        arenas: 2,
        l2_log2: 14,
        max_threads: 512,
        opts,
        smc: true,
        // Guest MXCSR flags stay in hardware FPSR across exits (§5b); every
        // host return and reload clears FPSR (`bridge::settle_fpsr`).
        live_fpsr: true,
        check_fuel: false,
        disk_cache,
        pdata_hints: knobs.pdata(),
        pdata_whole: knobs.pdata_whole,
        volatile_metadata: knobs.volatile_metadata,
        x87_pin: knobs.x87_pin,
        stats_log: knobs.stats,
        patch_smc: knobs.patch_smc,
        checked_inline: knobs.checked_inline,
        // Strictly off on Wine/Proton DLLs: native ARM64 DXVK/audio/wineserver
        // threads can share guest memory even when only 1 guest thread exists.
        st_tso: false,
        ..Config::default()
    };
    let Ok(c_ptr) = new_cache_boxed(host, cfg) else {
        return log_fail("code cache");
    };
    // SAFETY: `new_cache_boxed` just leaked a live `Cache<Wow64Host>`.
    let (lo, hi) = unsafe { (*c_ptr).code_range() };
    if !mem::is_high(lo, hi - lo) {
        return log_fail("code cache below 4 GiB");
    }
    pdata_init(knobs.pdata(), knobs.pdata_whole);
    CACHE.store(c_ptr, Release);
    let Ok(b) = host::alloc_bridge(&bridge::BRIDGE_CODE) else {
        return log_fail("bridge page");
    };
    BRIDGE_BASE.store(b, Release);
    // `__wine_unix_call_dispatcher` is a data export holding the function.
    let nt = ustr_of(rt::w!("ntdll.dll"));
    let mut h: HANDLE = core::ptr::null_mut();
    let mut p: PVOID = core::ptr::null_mut();
    const DISP: &[u8] = b"__wine_unix_call_dispatcher\0";
    const DISP_LENS: (u16, u16) = crate::ntstr::ansi_lens(DISP);
    let name = AnsiString {
        len: DISP_LENS.0,
        max: DISP_LENS.1,
        buf: DISP.as_ptr(),
    };
    // SAFETY: plain loader calls on live buffers; the export is a pointer-sized variable.
    let dispatch = unsafe {
        if LdrGetDllHandle(core::ptr::null(), 0, &nt, &mut h) < 0
            || LdrGetProcedureAddress(h, &name, 0, &mut p) < 0
        {
            0
        } else {
            *(p as *const usize)
        }
    };
    if dispatch == 0 {
        return log_fail("no __wine_unix_call_dispatcher");
    }
    UNIX_DISPATCH.store(dispatch, Release);
    let mut fast_env = [0u16; 64];
    let fast_off = matches!(
        rt::env(rt::w!("ARMOR_WOW64_FAST_UNIXCALL"), &mut fast_env),
        Some(n) if fast_env[..n].iter().copied().eq("0".encode_utf16())
    );
    let fast_syscall_off = matches!(
        rt::env(rt::w!("ARMOR_WOW64_FAST_SYSCALL"), &mut fast_env),
        Some(n) if fast_env[..n].iter().copied().eq("0".encode_utf16())
    );
    let mut fast_flags = 0u32;
    if barrier == BarrierMode::Fence {
        fast_flags |= FAST_FLAG_FENCE;
    }
    if fast_off || armor_runtime::sampler::on() {
        fast_flags |= FAST_FLAG_DISABLED | FAST_FLAG_SYSCALL_DISABLED;
    }
    if fast_syscall_off {
        fast_flags |= FAST_FLAG_SYSCALL_DISABLED;
    }
    if no_afp {
        fast_flags |= FAST_FLAG_NO_AFP;
    }
    // SAFETY: `c_ptr` is the live leaked `Cache<Wow64Host>`.
    let (has_reused, pub_seq) = unsafe { ((*c_ptr).has_reused_ptr(), (*c_ptr).pub_seq_ptr()) };
    let bridge_base = BRIDGE_BASE.load(Relaxed);
    WOW64_FAST
        .unixcall_rip
        .store(bridge_base + bridge::UNIXCALL_OFFSET, Relaxed);
    WOW64_FAST
        .syscall_rip
        .store(bridge_base + bridge::SYSCALL_OFFSET, Relaxed);
    WOW64_FAST.unix_dispatch.store(dispatch, Relaxed);
    WOW64_FAST
        .syscall_fn
        .store(Wow64SystemServiceEx as *const () as usize, Relaxed);
    WOW64_FAST.has_reused.store(has_reused.cast_mut(), Relaxed);
    WOW64_FAST.pub_seq.store(pub_seq.cast_mut(), Relaxed);
    WOW64_FAST.flags.store(fast_flags, Release);
    // wow64.dll creates the cross-process work list only for software CPUs.
    // SAFETY: TlsSlots[WOW64_TLS_WOW64INFO] is WOW64INFO, set by wow64 before loading us.
    unsafe {
        let info = *rt::tls_slot(teb(), rt::TLS_WOW64INFO);
        if info != 0 {
            *((info + 4) as *mut u32) |= 2; // CpuFlags |= WOW64_CPUFLAGS_SOFTWARE
        }
    }
    ACTIVE.store(true, Release);
    scan_loaded_modules();
    line("armor: running 32-bit code on Armor, bridge=")
        .x(b as u64)
        .s(" cache=")
        .x(lo)
        .s(" wrap_guard=")
        .d(wrap_guard as u64)
        .s(" wrap_guard_ends=")
        .d(wrap_guard_ends as u64)
        .s(" wg_hi=")
        .x(probe.st_hi as u32 as u64)
        .s(" wg_4g=")
        .x(probe.st_4g as u32 as u64)
        .out();
    Ok(())
}

/// Bounds- and protection-checked read of guest PE32 header bytes (low 4 GiB only).
fn read_pe_bytes(addr: u64, dst: &mut [u8]) -> bool {
    let mut off = 0usize;
    while off < dst.len() {
        let cur = match addr.checked_add(off as u64) {
            Some(a) if a < mem::LIMIT_4G => a,
            _ => return false,
        };
        let Some(mbi) = query_cached(cur) else {
            return false;
        };
        if mbi.state != mem::MEM_COMMIT || mbi.protect & mem::PAGE_GUARD != 0 {
            return false;
        }
        let readable = matches!(
            mbi.protect & 0xff,
            mem::PAGE_READONLY
                | mem::PAGE_READWRITE
                | mem::PAGE_WRITECOPY
                | mem::PAGE_EXECUTE_READ
                | mem::PAGE_EXECUTE_READWRITE
                | mem::PAGE_EXECUTE_WRITECOPY
        );
        if !readable {
            return false;
        }
        let end = mbi.base.saturating_add(mbi.size).min(mem::LIMIT_4G);
        let avail = end.saturating_sub(cur) as usize;
        if avail == 0 {
            return false;
        }
        let chunk = (dst.len() - off).min(avail);
        // SAFETY: `[cur, cur + chunk)` is committed, readable, non-guard memory below 4 GiB.
        unsafe { core::ptr::copy_nonoverlapping(cur as *const u8, dst[off..].as_mut_ptr(), chunk) };
        off += chunk;
    }
    true
}

/// Parse and register PE32 `.rdata` hints and `.armorcache` identity for a mapped 32-bit module.
pub fn register_module_hints(base: u64) {
    if base == 0 || base >= mem::LIMIT_4G || CACHE.load(Acquire).is_null() {
        return;
    }
    if let Some(m) = armor_runtime::hints::parse_pe_hints(base, read_pe_bytes) {
        cache().add_pe_hints(m);
    }
    pdata_register(base);
}

/// Scan `PEB32->ImageBaseAddress` and `PEB32->Ldr->InLoadOrderModuleList` at `ProcessInit`.
#[inline(never)]
fn scan_loaded_modules() {
    // SAFETY: our own TEB64; `wow_teb` returns TEB32 in the low 4 GiB.
    let teb32 = unsafe { rt::wow_teb(teb()) };
    if teb32 == 0 || teb32 >= mem::LIMIT_4G {
        return;
    }
    let mut w = [0u8; 4];
    if !read_pe_bytes(teb32 + 0x30, &mut w) {
        return;
    }
    let peb32 = u32::from_le_bytes(w) as u64;
    if peb32 == 0 || peb32 >= mem::LIMIT_4G {
        return;
    }
    if read_pe_bytes(peb32 + 0x08, &mut w) {
        register_module_hints(u32::from_le_bytes(w) as u64);
    }
    if !read_pe_bytes(peb32 + 0x0c, &mut w) {
        return;
    }
    let ldr32 = u32::from_le_bytes(w) as u64;
    if ldr32 == 0 || ldr32 >= mem::LIMIT_4G {
        return;
    }
    let head = ldr32.saturating_add(0x0c);
    if !read_pe_bytes(head, &mut w) {
        return;
    }
    let mut cur = u32::from_le_bytes(w) as u64;
    for _ in 0..256 {
        if cur == 0 || cur == head || cur >= mem::LIMIT_4G {
            break;
        }
        let mut entry = [0u8; 0x1c];
        if !read_pe_bytes(cur, &mut entry) {
            break;
        }
        let next = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) as u64;
        let dll_base =
            u32::from_le_bytes([entry[0x18], entry[0x19], entry[0x1a], entry[0x1b]]) as u64;
        if dll_base != 0 {
            register_module_hints(dll_base);
        }
        cur = next;
    }
}

/// Drop PE32 hints (and cached translations if present) for an unmapped view.
pub fn unregister_module_hints_at(addr: u64) {
    if addr == 0 || addr >= mem::LIMIT_4G || CACHE.load(Acquire).is_null() {
        return;
    }
    pdata_drop(addr, addr + 1);
    if let Some((base, end)) = cache().remove_pe_hints_at(addr) {
        cache().invalidate(None, base, end);
    }
}

/// Drop PE32 hints overlapping a freed memory range.
pub fn unregister_module_hints_free(addr: u64, len: u64) {
    if addr == 0 || addr >= mem::LIMIT_4G || CACHE.load(Acquire).is_null() {
        return;
    }
    if len == 0 {
        pdata_drop(addr, addr + 1);
        let _ = cache().remove_pe_hints_at(addr);
    } else {
        let hi = addr.saturating_add(len).min(mem::LIMIT_4G);
        pdata_drop(addr, hi);
        let _ = cache().remove_pe_hints_range(addr, hi);
    }
}

static SAMPLE_LOG_LOCK: SpinLock<()> = SpinLock::new(());

/// `ARMOR_SAMPLE_RIP=1`: the guest modules and top exact RIPs sampled so far.
pub fn print_samples() {
    if !armor_runtime::sampler::on() {
        return;
    }
    // Non-blocking: if another thread died while holding the lock at
    // `BTCpuProcessTerm`, skip instead of spinning forever on process exit.
    let Some(_g) = SAMPLE_LOG_LOCK.try_lock() else {
        return;
    };
    let s = armor_runtime::sampler::summary(host::sample_region, host::mapped_name);
    let (pid, name) = rt::process();
    rt::log_bytes(armor_runtime::sampler::line(&s, Some((pid, &name))).as_bytes());
    if s.total > 0 {
        let top = armor_runtime::sampler::top_rips(armor_runtime::sampler::TOP);
        if !top.is_empty() {
            let line = armor_runtime::sampler::rip_line(
                &top,
                s.total,
                Some((pid, &name)),
                host::sample_region,
                host::mapped_name,
            );
            rt::log_bytes(line.as_bytes());
        }
    }
}

/// Persist all dirty `.armorcache` modules on `BTCpuProcessTerm`.
pub fn save_disk_caches() {
    if !CACHE.load(Acquire).is_null() {
        cache().save_disk_caches();
    }
}

/// Print runtime stats when `ARMOR_WOW64_DUMP=1`.
pub fn dump_stats() {
    let mut v = [0u16; 64];
    if !matches!(rt::env(rt::w!("ARMOR_WOW64_DUMP"), &mut v), Some(n) if v[..n].iter().copied().eq("1".encode_utf16()))
    {
        return;
    }
    if CACHE.load(Acquire).is_null() {
        return;
    }
    let c = cache();
    let s = &c.stats;
    let (pe_mods, ro_rng, _) = c.hints_counts();
    let pd = pdata_stats();
    let r = |a: &core::sync::atomic::AtomicU64| a.load(Relaxed);
    line("armor stats: comp=")
        .d(r(&s.compiles))
        .s(" lnk=")
        .d(r(&s.links))
        .s(" ic=")
        .d(r(&s.ic_patched))
        .s(" lp=")
        .d(r(&s.loops_compiled))
        .s(" dl=")
        .d(r(&s.disk_loaded))
        .s(" ds=")
        .d(r(&s.disk_saved))
        .s(" pe=")
        .d(pe_mods as u64)
        .s(" ro=")
        .d(ro_rng as u64)
        .s(" pdh=")
        .d(r(&s.pdata_hits))
        .s(" pdq=")
        .d(pd[0])
        .s(" pdc=")
        .d(pd[1])
        .s(" pdf=")
        .d(pd[2])
        .s(" pdi=")
        .d(pd[3])
        .s(" pdx=")
        .d(pd[4])
        .s(" disp=")
        .d(r(&s.dispatches))
        .s(" fps=")
        .d(r(&s.fp_arm_slow))
        .err();
}

fn ustr_of(w: &[u16]) -> UnicodeString {
    rt::ustr(w)
}

pub fn thread_init() {
    // Wine allocates (and later frees) 32-bit thread stacks itself, with no
    // notification: a new stack may sit where a cached region was.
    host::vm_invalidate_all();
    let Ok(mut thread) = cache().attach() else {
        rt::fatal("armor: thread attach", STATUS_NOT_IMPLEMENTED);
    };
    let host_stack = match host::virt_alloc_high(
        HOST_STACK_LEN,
        mem::MEM_COMMIT | mem::MEM_RESERVE,
        mem::PAGE_READWRITE,
    ) {
        Ok(a) => a,
        Err(st) => rt::fatal("armor: no host stack above 4 GiB", st),
    };
    // 16-byte aligned with a little headroom, like F4a's dev-host tests.
    thread.state.gpr[gpr::HOST_SP] = (host_stack + HOST_STACK_LEN as u64 - 64) & !15;
    let mut area: PVOID = core::ptr::null_mut();
    let mut machine = 0u16;
    // SAFETY: out-pointers to locals.
    let st = unsafe { RtlWow64GetCurrentCpuArea(&mut machine, &mut area, core::ptr::null_mut()) };
    if st < 0 || area.is_null() {
        rt::fatal("armor: no WoW64 CPU area", st);
    }
    // SAFETY: `AVX_ENABLED` verified `KUSER_SHARED_DATA.XState` is live; `area` is this thread's CPU area.
    let thread_avx =
        avx_enabled() && unsafe { armor_runtime::xstate::has_wow64_xstate(area as *const u8) };
    let mut td = Box::new(ThreadData {
        area: area as *mut Wow64Context,
        cpu_area: CpuAreaInfo {
            in_simulation: AtomicU8::new(0),
            in_syscall_callback: AtomicU8::new(0),
            _pad: [0; 6],
            emulator_stack_base: 0,
            emulator_stack_limit: 0,
            context_amd64: 0,
            suspend_doorbell: core::ptr::null_mut(),
            loading_module_modflag: 0,
            emulator_data: [0; 4],
            emulator_data_inline: 0,
        },
        sync: AreaSync::new(thread_avx),
        nested_depth: 0,
        thread,
        extra: X86Extra::WOW64,
        fault: None,
        retry: false,
        host_stack,
        xpwl: xpwl_word(),
        nested_fast: Vec::new(),
        vm_cache: mem::ThreadVmCache::new(),
    });
    // The doorbell is the low half of the runtime's poll word (rt.rs `DOORBELL`).
    td.cpu_area.suspend_doorbell = core::ptr::addr_of_mut!(td.thread.state.rt[W_POLL]).cast();
    let p = Box::into_raw(td);
    // SAFETY: our own TEB; the box lives until `thread_term`.
    unsafe {
        *rt::tls_slot(teb(), rt::TLS_ARMOR_THREAD) = p as usize;
        *((teb() + rt::TEB_CHPE_CPU_AREA) as *mut usize) =
            core::ptr::addr_of_mut!((*p).cpu_area) as usize;
    }
}

/// `BTCpuThreadTerm`: retire the calling thread's state. Another thread's
/// is left alone (it may still be running; FEX suspends it first).
pub fn thread_term(handle: HANDLE) {
    if !is_self(handle) {
        return;
    }
    let p = this_thread();
    if p.is_null() {
        return;
    }
    // SAFETY: our own TEB slots; nothing runs on this state any more.
    unsafe {
        *rt::tls_slot(teb(), rt::TLS_ARMOR_THREAD) = 0;
        *((teb() + rt::TEB_CHPE_CPU_AREA) as *mut usize) = 0;
        let td = Box::from_raw(p);
        let stack = td.host_stack;
        cache().detach(td.thread);
        host::free(stack);
    }
    host::vm_invalidate_all();
}

fn thread_info(h: HANDLE) -> Option<ThreadBasicInformation> {
    let mut i = ThreadBasicInformation::default();
    // SAFETY: out-buffer is a local of the right size (ThreadBasicInformation = 0).
    let st = unsafe {
        NtQueryInformationThread(
            h,
            0,
            (&mut i as *mut ThreadBasicInformation).cast(),
            core::mem::size_of::<ThreadBasicInformation>() as u32,
            core::ptr::null_mut(),
        )
    };
    (st >= 0).then_some(i)
}

fn is_self(h: HANDLE) -> bool {
    if h.is_null() || h == current_thread() {
        return true;
    }
    // SAFETY: our own TEB.
    let tid = unsafe { *((teb() + rt::TEB_CLIENT_TID) as *const u64) };
    thread_info(h).is_some_and(|i| i.tid == tid)
}

/// The Armor state of the thread behind `h` (null if it has none).
fn thread_data_for(h: HANDLE) -> *mut ThreadData {
    if h.is_null() || h == current_thread() {
        return this_thread();
    }
    match thread_info(h) {
        // SAFETY: a live thread's TEB64 (it can't exit while we hold its handle).
        Some(i) if i.teb != 0 => unsafe { thread_data_of(i.teb as usize) },
        _ => core::ptr::null_mut(),
    }
}

/// `BTCpuGetContext`: finish a fast store, then let ntdll copy the area.
pub fn get_context(h: HANDLE, ctx: *mut Wow64Context) -> NTSTATUS {
    let td = thread_data_for(h);
    if !td.is_null() {
        // SAFETY: the target is the caller or suspended (Wine's contract for
        // reading another thread's context); its area (plus XSTATE if enabled) is live.
        unsafe {
            (*td)
                .sync
                .complete(&(*td).thread.state, &(*td).extra, (*td).area)
        };
    }
    // SAFETY: Wine's arguments.
    unsafe { RtlWow64GetThreadContext(h, ctx) }
}

/// `BTCpuSetContext`: complete first (a partial set merges into exact
/// state), write, then make the thread reload at its next boundary.
pub fn set_context(h: HANDLE, ctx: *const Wow64Context) -> NTSTATUS {
    let td = thread_data_for(h);
    if !td.is_null() {
        // SAFETY: as in `get_context`.
        unsafe {
            (*td)
                .sync
                .complete(&(*td).thread.state, &(*td).extra, (*td).area)
        };
    }
    // SAFETY: Wine's arguments.
    let st = unsafe { RtlWow64SetThreadContext(h, ctx) };
    if !td.is_null() {
        // SAFETY: as above.
        unsafe { (*td).sync.note_set() };
    }
    st
}

fn read_u32(a: u32) -> u32 {
    // SAFETY: a guest stack read at a bridge call; a bad ESP faults like it would on x86.
    unsafe { (a as usize as *const u32).read_unaligned() }
}

/// Guest code bytes for the translator: loops across adjacent readable/executable
/// committed regions below 4 GiB so instructions straddling a protection boundary
/// (e.g., an SMC-protected RX page followed by an RWX JIT page) never truncate.
fn fetch(pc: u64, buf: &mut [u8]) -> usize {
    let dep_off = mem::dep_off(EXEC_FLAGS.load(Relaxed));
    let mut n = 0usize;
    while n < buf.len() {
        let Some(at) = pc.checked_add(n as u64) else {
            break;
        };
        if at >= mem::LIMIT_4G {
            break;
        }
        let Some(m) = query_cached(at) else { break };
        if m.state != mem::MEM_COMMIT || !mem::fetchable(m.protect, dep_off) {
            break;
        }
        let k = mem::fetch_len(at, m.base.saturating_add(m.size), buf.len() - n);
        if k == 0 {
            break;
        }
        // SAFETY: `[at, at + k)` is committed, fetchable, and below 4 GiB.
        unsafe { core::ptr::copy_nonoverlapping(at as *const u8, buf[n..].as_mut_ptr(), k) };
        n += k;
    }
    n
}

/// The simulate loop (`BTCpuSimulate` in armor mode). Wine calls it again
/// whenever the guest context was replaced (NtContinue, APCs, callbacks),
/// so every entry reloads from the CPU area.
pub extern "C" fn simulate() {
    let p = this_thread();
    if p.is_null() {
        rt::fatal(
            "armor: BTCpuSimulate without BTCpuThreadInit",
            STATUS_NOT_IMPLEMENTED,
        );
    }
    let area = {
        // SAFETY: this thread's own data, live until thread_term; borrow ends
        // before any host call that may re-enter `simulate()` via callback.
        let td = unsafe { &mut *p };
        td.sync.note_sim_entry();
        if td.sync.is_stale() {
            // An enclosing `unixcall` left `EFlags`/`XMM`/`x87`/`YMM` live in
            // `td.thread.state` rather than `*area`. Preserve them before the
            // nested callback overwrites `td.thread.state`.
            let snap = SavedNonFast::capture(&td.thread.state, &td.extra);
            td.nested_fast.push(snap);
            td.nested_depth = td.nested_fast.len();
        }
        let area = td.area;
        // SAFETY: `area` is this thread's live CPU area (plus XSTATE when `td.sync.avx()`).
        unsafe { td.sync.reload(&mut td.thread.state, &mut td.extra, area) };
        bridge::settle_fpsr();
        if !NTDLL_HINTED.swap(true, AcqRel)
            && let Some(mbi) = query_raw(td.thread.state.rip)
        {
            register_module_hints(mbi.allocation_base);
        }
        // SAFETY: our own TEB.
        td.thread.state.seg_base = [unsafe { rt::wow_teb(teb()) }, 0];
        td.cpu_area.in_simulation.store(1, Release);
        cache().reset_ras(&mut td.thread);
        area
    };
    let c = cache();
    loop {
        let stop = {
            // SAFETY: project only `thread` (never `&mut ThreadData`) so
            // `query_cached` inside `fetch` / `Host::query` can access
            // `(*p).vm_cache` without aliasing `&mut ThreadData`.
            let thread = unsafe { &mut (*p).thread };
            if armor_runtime::sampler::on() {
                let st: *mut CpuState = &mut *thread.state;
                // SAFETY: this thread's registered state, back from a stop.
                if unsafe { armor_runtime::sampler::at_stop(c, st) } {
                    print_samples();
                }
            }
            c.run(thread, &fetch, None)
        };
        match stop {
            // A `call` to the bridge page: never compiled (Host::is_native).
            Stop::Native { rip } => match bridge().kind(rip) {
                Some(Kind::Syscall) => {
                    let handler =
                        if WOW64_FAST.flags.load(Relaxed) & FAST_FLAG_SYSCALL_DISABLED == 0 {
                            armor_wow64_syscall_fast as *const () as u64
                        } else {
                            c.glue().poll
                        };
                    link_bridge_native(p, rip, handler);
                    syscall(p, area, true);
                }
                Some(Kind::UnixCall) => {
                    if WOW64_FAST.flags.load(Relaxed) & FAST_FLAG_DISABLED == 0 {
                        link_bridge_native(p, rip, armor_wow64_unixcall_fast as *const () as u64);
                    }
                    unixcall(p, area);
                }
                None => raise(p, area, bridge::stray_native(rip)),
            },
            // A translated `int 0x2e` / `int 0x2f` (F4a), rip = the next instruction.
            Stop::Fault {
                reason: Reason::Wow64Syscall,
                ..
            } => syscall(p, area, false),
            Stop::Fault {
                reason: Reason::Wow64UnixCall,
                ..
            } => unixcall(p, area),
            Stop::Fault {
                reason: Reason::Access,
                ..
            } if {
                // SAFETY: this thread's own data.
                let td = unsafe { &mut *p };
                core::mem::take(&mut td.retry)
            } => {}
            Stop::Fault { reason, rip } => {
                // Fetch before borrowing `&mut ThreadData` so `query_cached` can
                // access `(*p).vm_cache` without aliasing `&mut ThreadData`.
                let mut b = [0u8; 2];
                let insn = (fetch(rip, &mut b) == 2).then_some(b);
                let r = {
                    // SAFETY: this thread's own data.
                    let td = unsafe { &mut *p };
                    if reason == Reason::SingleStep {
                        td.thread.state.eflags_sys &= !armor_runtime::cache::EFLAGS_TF;
                    }
                    let fault = td.fault.take();
                    if reason == Reason::Protection && insn == Some([0xcd, 0x29]) {
                        line("armor: __fastfail(")
                            .x(td.thread.state.gpr[gpr::ECX] & 0xffff_ffff)
                            .s(") at eip=")
                            .x(rip & 0xffff_ffff)
                            .s(" esp=")
                            .x(td.thread.state.gpr[armor_core::state::X86_ESP] & 0xffff_ffff)
                            .err();
                    }
                    bridge::raise_for(reason, rip, fault, insn)
                };
                raise(p, area, r);
            }
            Stop::Translate {
                pc,
                error: armor_core::Error::Truncated { pc: at },
            } if at == pc => {
                // SAFETY: this thread's own data.
                unsafe { (*p).thread.state.rip = pc & 0xffff_ffff };
                raise(p, area, bridge::truncated_fetch(pc));
            }
            Stop::Translate { pc, .. } => {
                let mut b = [0u8; 1];
                let ok = fetch(pc, &mut b) != 0;
                raise(p, area, bridge::translate_failure(pc, ok));
            }
            Stop::Done => {}
        }
    }
}

/// Publish `InSimulation = 0` visibly to Wine's `SIGUSR1` handler before a
/// host call, then park immediately if a suspend doorbell arrived just before
/// we cleared the flag (FEX `UnlockJITContext` protocol).
fn leave_simulation(cpu_area: &CpuAreaInfo) {
    cpu_area.in_simulation.store(0, SeqCst);
    // SAFETY: `suspend_doorbell` points to the low 32 bits of `rt[W_POLL]`.
    let bell = unsafe { &*(cpu_area.suspend_doorbell as *const AtomicU32) };
    // Check with a read-only SeqCst load (`ldar`, ordered after `stlrb` above)
    // before doing an atomic `swpal` RMW on every unixcall/syscall.
    while bell.load(SeqCst) != 0 {
        if bell.swap(0, AcqRel) == 0 {
            break;
        }
        // SAFETY: `InSimulation == 0` and guest state is published in `area`.
        unsafe {
            armor_wow64_suspend_point(
                RtlCaptureContext as *const () as usize,
                NtContinue as *const () as usize,
            );
        }
    }
}

/// Link a direct call, monomorphic IC, or L1 entry targeting a bridge stub
/// (`bridge+0` syscall -> `glue.poll`, `bridge+4` unixcall -> `armor_wow64_unixcall_fast`)
/// so subsequent calls bypass L1/L2 miss probes (and for unixcalls, bypass
/// `glue::save`/`Cache::run`/`glue::enter` completely).
fn link_bridge_native(p: *mut ThreadData, rip: u64, handler: u64) {
    // SAFETY: this thread's own `ThreadData`, not inside `Cache::run`.
    let st: *mut CpuState = unsafe { &mut *(*p).thread.state };
    // SAFETY: `st` is this thread's registered `CpuState`.
    let s = unsafe { &mut *st };
    let site = core::mem::take(&mut s.exit_site);
    let linkable = (s.mxcsr & 0x1f80) == 0x1f80
        && (s.eflags_sys & armor_runtime::cache::EFLAGS_TF) == 0
        && !armor_runtime::sampler::on();
    let c = cache();
    if linkable {
        // SAFETY: `st` is registered and `handler` is our native trampoline / `glue.poll`.
        unsafe {
            if site & 1 != 0 {
                c.patch_ic_native(st, site & !1, rip, handler);
            } else if site != 0 {
                c.link_native(st, site, rip, handler);
            } else {
                c.fill_l1_native(st, rip, handler);
            }
        }
    } else if site & 1 != 0 {
        // SAFETY: `st` is registered and `site & !1` is an IC branch.
        unsafe { c.disable_ic(st, site & !1) };
    }
}

/// Full tier: the whole context goes to the CPU area, `Wow64SystemServiceEx`
/// runs (it may read or replace the context), the whole context comes back.
fn syscall(p: *mut ThreadData, area: *mut Wow64Context, native: bool) {
    let (f, xpwl) = {
        // SAFETY: this thread's own data; borrow dropped before `Wow64SystemServiceEx`.
        let td = unsafe { &mut *p };
        let st = &mut *td.thread.state;
        let f = bridge::syscall_entry(st, read_u32, native);
        // SAFETY: `area` is this thread's live CPU area (plus XSTATE when `td.sync.avx()`).
        unsafe { td.sync.flush_full(st, &td.extra, area) };
        leave_simulation(&td.cpu_area);
        if td.xpwl.is_none() {
            td.xpwl = xpwl_word();
        }
        (f, td.xpwl)
    };
    // Pop only when the work-list head is set (a plain load, as the
    // runtime's back-edge poll does): skips a call into wow64 per syscall.
    // SAFETY: `xpwl` points at the live work-list header when `Some`.
    if xpwl.is_none_or(|w| unsafe { (*w).load(Acquire) } != 0) {
        // SAFETY: wow64's own drain; returns at once when the list is empty.
        unsafe { Wow64ProcessPendingCrossProcessItems() };
        host::vm_invalidate_all();
    }
    // SAFETY: wow64's syscall entry with the guest's argument array.
    let r = unsafe { Wow64SystemServiceEx(f.num, f.args as usize as *mut u32) };
    // SAFETY: this thread's own data, re-borrowed after host call returns.
    let td = unsafe { &mut *p };
    td.cpu_area.in_simulation.store(1, Release);
    let st = &mut *td.thread.state;
    // SAFETY: `area` is this thread's live CPU area (plus XSTATE when `td.sync.avx()`).
    unsafe { td.sync.reload(st, &mut td.extra, area) };
    bridge::settle_fpsr();
    // Context-replacing services (NtContinue) return the new EAX themselves.
    st.gpr[gpr::EAX] = u64::from(r as u32);
    if native {
        let ret_eip = st.rip;
        cache().pop_ras_if(&mut td.thread, ret_eip);
    }
}

/// Complete a unixcall after `__wine_unix_call_dispatcher` returned `r`,
/// handling nested `BTCpuSimulate` callbacks, `BTCpuSetContext`, or rewritten
/// area words. Shared by `unixcall` (slow/fallback path) and
/// `armor_wow64_unixcall_slow_return` (cold return from the in-asm trampoline).
#[inline(never)]
fn finish_unixcall_slow(td: &mut ThreadData, r: NTSTATUS, tok: FastToken, depth: usize) {
    let area = td.area;
    td.cpu_area.in_simulation.store(1, Release);
    let st = &mut *td.thread.state;
    if td.sync.sim_gen_changed(&tok) && !td.sync.set_gen_changed(&tok) {
        // A nested `Wow64KiUserCallbackDispatcher` -> `BTCpuSimulate` ran and
        // returned via `NtCallbackReturn`. Wine accurately restored the 9 fast
        // integer words in `*area`, while our `nested_fast[depth]` snapshot
        // preserved the outer live `EFlags`, `XMM`, `MXCSR`, `x87`, and `YMM`.
        // SAFETY: `area` is this thread's live `WOW64_CONTEXT`.
        td.sync.reload_fast_regs(st, unsafe { &*area });
        if let Some(snap) = td.nested_fast.get(depth).cloned() {
            snap.restore(st, &mut td.extra);
        }
        td.nested_fast.truncate(depth);
        td.nested_depth = td.nested_fast.len();
    } else {
        td.nested_fast.truncate(depth);
        td.nested_depth = td.nested_fast.len();
        // SAFETY: `area` is this thread's live CPU area (plus XSTATE when `td.sync.avx()`).
        unsafe { td.sync.leave_fast(tok, st, &mut td.extra, area) };
    }
    bridge::settle_fpsr();
    st.gpr[gpr::EAX] = u64::from(r as u32);
    let ret_eip = st.rip;
    cache().pop_ras_if(&mut td.thread, ret_eip);
}

/// Fast tier: EIP + the 8 GPRs only, reload if someone changed them or if a
/// nested `BTCpuSimulate` user callback ran during `__wine_unix_call_dispatcher`.
fn unixcall(p: *mut ThreadData, area: *mut Wow64Context) {
    let (f, tok, depth) = {
        // SAFETY: this thread's own data; borrow dropped before `d(...)` so a
        // nested `BTCpuSimulate` callback cannot alias `&mut ThreadData`.
        let td = unsafe { &mut *p };
        let depth = td.nested_fast.len();
        let st = &mut *td.thread.state;
        let f = bridge::unixcall_entry(st, read_u32);
        // SAFETY: `enter_fast` touches only the 9 integer fields inside `WOW64_CONTEXT`.
        let tok = td.sync.enter_fast(st, unsafe { &mut *area });
        leave_simulation(&td.cpu_area);
        (f, tok, depth)
    };
    // SAFETY: ntdll's `__wine_unix_call_dispatcher` value, read in process_init.
    let d =
        unsafe { core::mem::transmute::<usize, UnixCallDispatcher>(UNIX_DISPATCH.load(Relaxed)) };
    // SAFETY: Wine's unix call with the guest's own arguments.
    let r = unsafe { d(f.handle, f.code, f.args as usize as PVOID) };
    // SAFETY: this thread's own data, re-borrowed after host call returns.
    let td = unsafe { &mut *p };
    finish_unixcall_slow(td, r, tok, depth);
}

/// Cold helper called by `armor_wow64_unixcall_fast` when a suspend doorbell
/// arrived in the narrow window right before `in_simulation = 0`.
#[inline(never)]
extern "C" fn armor_wow64_unixcall_park(p: *mut ThreadData) {
    // SAFETY: `p` is this thread's live `ThreadData`; `in_simulation == 0` and
    // exact guest state is published in `CpuState` + fast words in `*area`.
    let td = unsafe { &*p };
    // SAFETY: `suspend_doorbell` points to the low 32 bits of `rt[W_POLL]`.
    let bell = unsafe { &*(td.cpu_area.suspend_doorbell as *const AtomicU32) };
    while bell.load(SeqCst) != 0 {
        if bell.swap(0, AcqRel) == 0 {
            break;
        }
        // SAFETY: `InSimulation == 0` and guest state is published in `CpuState`/`area`.
        unsafe {
            armor_wow64_suspend_point(
                RtlCaptureContext as *const () as usize,
                NtContinue as *const () as usize,
            );
        }
    }
}

/// Shared cold return implementation for `armor_wow64_unixcall_fast` and
/// `armor_wow64_syscall_fast`: runs when a nested callback, `BTCpuSetContext`,
/// area rewrite, or pending `W_POLL`/`W_XPWL` occurred during the host call.
/// Leaves `CpuState` ready for `Cache::dispatch` to resume with `Reason::Exit`
/// and `W_IN_SIM = 1` (`serve_poll` at the top of `Cache::dispatch` drains any
/// pending `W_XPWL` via `Wow64ProcessPendingCrossProcessItems` + `vm_invalidate_all`).
#[inline(never)]
fn bridge_slow_return(
    p: *mut ThreadData,
    r: NTSTATUS,
    set_gen: u64,
    sim_gen: u64,
    depth: usize,
    words: *const [u32; 9],
) {
    // SAFETY: `p` is this thread's live `ThreadData` and `words` points to the
    // 9 fast words saved on the trampoline's stack frame.
    let (td, w) = unsafe { (&mut *p, *words) };
    let tok = FastToken::from_parts(set_gen, sim_gen, w);
    finish_unixcall_slow(td, r, tok, depth);
    let st: *mut CpuState = &mut *td.thread.state;
    // SAFETY: `st` is this thread's registered `CpuState`; prepare clean `Reason::Exit`
    // and re-enter runtime simulation (`W_IN_SIM = 1` + Dekker/ISB) before `9:` returns
    // directly into `Cache::dispatch`.
    unsafe {
        (*st).reason = Reason::Exit as u64;
        (*st).exit_site = 0;
        // Clear `entry` so `Cache::dispatch` knows this return came from the
        // bridge slow-return path rather than a JIT `arm_fp_slow` exit.
        (*st).entry = 0;
        (*st).rt[W_INEXACT] = 0;
        armor_runtime::rt::word(st, W_IN_SIM).store(1, Relaxed);
        if WOW64_FAST.flags.load(Relaxed) & FAST_FLAG_FENCE != 0 {
            core::sync::atomic::fence(SeqCst);
        } else {
            core::sync::atomic::compiler_fence(SeqCst);
        }
        let has_reused = WOW64_FAST.has_reused.load(Relaxed);
        if !has_reused.is_null() && (*has_reused).load(Acquire) {
            let pub_seq = WOW64_FAST.pub_seq.load(Relaxed);
            let cur = (*pub_seq).load(Acquire);
            let mine = armor_runtime::rt::word(st, W_ISB_SEQ);
            if mine.load(Relaxed) < cur {
                armor_runtime::rt::isb();
                mine.store(cur, Release);
            }
        }
    }
}

#[inline(never)]
extern "C" fn armor_wow64_unixcall_slow_return(
    p: *mut ThreadData,
    r: NTSTATUS,
    set_gen: u64,
    sim_gen: u64,
    depth: usize,
    words: *const [u32; 9],
) {
    bridge_slow_return(p, r, set_gen, sim_gen, depth, words);
}

#[inline(never)]
extern "C" fn armor_wow64_syscall_slow_return(
    p: *mut ThreadData,
    r: NTSTATUS,
    set_gen: u64,
    sim_gen: u64,
    depth: usize,
    words: *const [u32; 9],
) {
    bridge_slow_return(p, r, set_gen, sim_gen, depth, words);
}

const _: () = assert!(armor_runtime::glue::FRAME_BYTES == 176);

// Direct in-asm WoW64 unixcall trampoline (`call bridge+4`).
//
// Entered directly from `Mode::X86` translated code via IC/direct/L1 native
// stubs (`x16 = bridge+4`, `x28 = CpuState*`, `x18 = TEB64`, `x19 = ESP`,
// `x20 = FS_BASE`, `x23 = RAS_SP`, `x25 = ESI`, `x26 = EDI`, `x27 = EBX`,
// `x29 = EBP`, `x8 = EAX`, `x0 = ECX`, `x1 = EDX`, `v0..v7 = XMM0..7`,
// `d8..d15 = x87_st[0..8]`, `sp = td.host_stack`, `NZCV` live).
//
// Fast path:
// 1. Pre-commit checks (`W_POLL`, `*W_XPWL`, `EFLAGS.TF`, `MXCSR` masks,
//    `WOW64_FAST.flags`, `ESP` range) — 100% flag-free; any failure jumps to
//    `armor_wow64_unixcall_slow` (`glue.poll`) with zero state mutated. Both
//    lazy SSE and lazy x87 FP modes are disarmed in-register (zero bailout).
// 2. Fault-guarded load of `[esp..esp+20]` (`ret_eip, handle, code, args`);
//    faults in `[flt_lo, flt_hi)` bounce via `reset_to_consistent_state` to
//    `armor_wow64_unixcall_fault` (`Reason::Access`).
// 3. Save live guest regs (`gpr`, `rip`, `nzcv`, `xmm[0..8]`, `x87_st[0..8]`,
//    `RAS_SP`) into `CpuState` (so `BTCpuGetContext` and nested `BTCpuSimulate`
//    see exact state), disarm SSE or x87 `FPCR`/`FPSR` if armed, fast-store 9
//    integer words into `*area`, mark `sync.stale = true`, switch `sp` to
//    Wine's native stack (`orig_host_sp - 96`), leave runtime + Wine simulation
//    (`W_IN_SIM = 0`, `in_simulation = 0`), check late suspend doorbell, call
//    `__wine_unix_call_dispatcher`.
// 4. Re-enter simulation, verify `W_POLL | *W_XPWL | set_gen | sim_gen | 9 area words`
//    unchanged in one branchless check, settle `FPSR`, write `EAX = NTSTATUS`,
//    reload volatile regs (`ECX/EDX`, `v0..v7`, `NZCV`, `sp`), and return directly
//    to translated code via `W_GLUE_RET` (RAS hit -> `ret x30` to caller).
// 5. Cold `.Lslow_ret`: calls `armor_wow64_unixcall_slow_return`, restores the
//    outer `glue::enter` 176-byte frame at `orig_host_sp`, and `ret`s into
//    `Cache::dispatch` (which serves polls and resumes at `st.rip`).
core::arch::global_asm!(
    ".text",
    ".balign 16",
    ".globl armor_wow64_unixcall_fast",
    "armor_wow64_unixcall_fast:",
    "  ldr  x9,  [x28, #{w_poll}]",
    "  ldr  x10, [x28, #{w_xpwl}]",
    "  ldr  w10, [x10]",
    "  orr  x9,  x9,  x10",
    "  ldr  w10, [x28, #{eflags_sys}]",
    "  ubfx w10, w10, #8, #1",
    "  orr  x9,  x9,  x10",
    "  ldr  w10, [x28, #{mxcsr}]",
    "  and  w10, w10, #0x1f80",
    "  eor  w10, w10, #0x1f80",
    "  orr  x9,  x9,  x10",
    "  adrp x11, {wow64_fast}",
    "  add  x11, x11, :lo12:{wow64_fast}",
    "  ldr  w10, [x11, #{fast_flags}]",
    "  ubfx w10, w10, #1, #1",
    "  orr  x9,  x9,  x10",
    "  cbnz x9,  armor_wow64_unixcall_slow",

    "  ldr  x12, [x11, #{fast_dispatch}]",
    "  cbz  x12, armor_wow64_unixcall_slow",
    "  ldr  x21, [x18, #{teb_armor_thread}]",
    "  cbz  x21, armor_wow64_unixcall_slow",
    "  ldr  x22, [x21, #{td_area}]",
    "  cbz  x22, armor_wow64_unixcall_slow",

    "  cbz  w19, armor_wow64_unixcall_slow",
    "  add  x9,  x19, #20",
    "  lsr  x9,  x9,  #32",
    "  cbnz x9,  armor_wow64_unixcall_slow",

    ".globl armor_wow64_unixcall_flt_lo",
    "armor_wow64_unixcall_flt_lo:",
    "  ldr  w9,  [x19]",
    "  ldur x13, [x19, #4]",
    "  ldr  w14, [x19, #12]",
    "  ldr  w15, [x19, #16]",
    ".globl armor_wow64_unixcall_flt_hi",
    "armor_wow64_unixcall_flt_hi:",

    // Committed: advance ESP (`ret 16`) and flush live guest state into CpuState.
    "  add  w19, w19, #20",
    "  str  x9,  [x28, #{rip}]",
    "  stp  x8,  x0,  [x28, #0]",
    "  stp  x1,  x27, [x28, #16]",
    "  str  x29, [x28, #40]",
    "  stp  x25, x26, [x28, #48]",
    "  str  x19, [x28, #96]",
    "  str  x23, [x28, #{w_ras_sp}]",
    "  mrs  x10, nzcv",
    "  str  x10, [x28, #{nzcv}]",
    "  stp  q0,  q1,  [x28, #{xmm}]",
    "  stp  q2,  q3,  [x28, #{xmm_32}]",
    "  stp  q4,  q5,  [x28, #{xmm_64}]",
    "  stp  q6,  q7,  [x28, #{xmm_96}]",
    "  add  x10, x28, #{x87_st}",
    "  stp  d8,  d9,  [x10, #0]",
    "  stp  d10, d11, [x10, #16]",
    "  stp  d12, d13, [x10, #32]",
    "  stp  d14, d15, [x10, #48]",

    // Disarm lazy SSE (`w10 & 0xff != 0`) or x87 (`w10 & 0x100 != 0`) FP in-register:
    // - SSE: fold FPSR (including IDC->DE) into MXCSR, clear FPSR, restore host FPCR.
    // - x87: fold FPSR.IOC (bit 0) into x87_fsw.IE (bit 0), clear FPSR, restore host FPCR.
    // Writing 32-bit `wzr` to `OFF_FP_ARMED` clears both byte 0 (SSE) and byte 1 (x87).
    "  ldr  x24, [x28, #{host_sp}]",
    "  ldr  w10, [x28, #{off_fp_armed}]",
    "  cbz  w10, 1f",
    "  str  wzr, [x28, #{off_fp_armed}]",
    "  mrs  x3,  fpsr",
    "  cbz  x3,  2f",
    "  tbnz w10, #8, 20f",
    "  ldr  w4,  [x28, #{mxcsr}]",
    "  and  w5,  w3,  #1",
    "  orr  w4,  w4,  w5",
    "  ubfx w5,  w3,  #7,  #1",
    "  orr  w4,  w4,  w5, lsl #1",
    "  and  w5,  w3,  #0x1e",
    "  orr  w4,  w4,  w5, lsl #1",
    "  str  w4,  [x28, #{mxcsr}]",
    "  b    21f",
    "20:",
    "  tbz  w3,  #0,  21f",
    "  ldrh w4,  [x28, #{x87_fsw}]",
    "  orr  w4,  w4,  #1",
    "  strh w4,  [x28, #{x87_fsw}]",
    "21:",
    "  msr  fpsr, xzr",
    "2:",
    "  ldr  x3,  [x24, #{host_fp}]",
    "  mrs  x4,  fpcr",
    "  eor  x5,  x4,  x3",
    "  cbz  x5,  1f",
    "  msr  fpcr, x3",
    "1:",

    // Fast-store 9 integer words into `*area`, mark `sync.stale = true`, bump per-thread fast count.
    "  stp  w26, w25, [x22, #0x9c]",
    "  stp  w27, w1,  [x22, #0xa4]",
    "  stp  w0,  w8,  [x22, #0xac]",
    "  stp  w29, w9,  [x22, #0xb4]",
    "  str  w19,      [x22, #0xc4]",
    "  mov  w3,  #1",
    "  strb w3,  [x21, #{td_sync_stale}]",
    "  ldr  x3,  [x21, #{td_sync_stats_fast}]",
    "  add  x3,  x3,  #1",
    "  str  x3,  [x21, #{td_sync_stats_fast}]",

    // Switch to Wine's native stack (`orig_host_sp - 96`) and save metadata +
    // caller-saved FastToken words (`w9/w8/w0/w1`) + guest EBP (`w29`, replaced
    // with the saved native frame pointer `[orig_host_sp + 80]` across native
    // calls so `RtlCaptureStackBackTrace` / SEH never dereferences 32-bit EBP).
    // The other 4 AAPCS64 callee-saved words (`w19/w25/w26/w27`) stay in
    // registers across `bl` and are sunk into cold label `9:`.
    "  sub  sp,  x24, #96",
    "  ldr  x3,  [x21, #{td_sync_set_gen}]",
    "  ldr  x4,  [x21, #{td_sync_sim_gen}]",
    "  ldr  x5,  [x21, #{td_nested_depth}]",
    "  stp  x3,  x4,  [sp, #0]",
    "  str  x5,  [sp, #16]",
    "  str  w9,       [sp, #24]",
    "  str  w29,      [sp, #32]",
    "  str  w8,       [sp, #36]",
    "  stp  w0,  w1,  [sp, #40]",
    "  ldr  x29,      [x24, #80]",

    // Leave runtime + Wine simulation; RCsc check late suspend doorbell.
    "  add  x3,  x28, #{w_in_sim}",
    "  stlr xzr, [x3]",
    "  add  x3,  x21, #{td_in_sim}",
    "  stlrb wzr, [x3]",
    "  add  x4,  x28, #{w_poll}",
    "  ldar w4,  [x4]",
    "  cbnz w4,  6f",

    "7:",
    "  mov  x0,  x13",
    "  mov  w1,  w14",
    "  mov  x2,  x15",
    "  bl   armor_wow64_unixcall_invoke",
    "  ldr  w29, [sp, #32]",

    // Re-enter Wine + runtime simulation (Dekker pair + reused-arena ISB rule).
    "  mov  w3,  #1",
    "  add  x4,  x21, #{td_in_sim}",
    "  stlrb w3, [x4]",
    "  str  x3,  [x28, #{w_in_sim}]",
    "  adrp x11, {wow64_fast}",
    "  add  x11, x11, :lo12:{wow64_fast}",
    "  ldr  w3,  [x11, #{fast_flags}]",
    "  tbz  w3,  #0,  3f",
    "  dmb  ish",
    "3:",
    "  ldr  x4,  [x11, #{fast_has_reused}]",
    "  ldarb w4, [x4]",
    "  cbnz w4,  8f",
    "4:",

    // Single combined branchless fast-return check: W_POLL, *W_XPWL, set_gen, sim_gen, 9 area words.
    "  add  x4,  x28, #{w_poll}",
    "  ldar x5,  [x4]",
    "  ldr  x4,  [x28, #{w_xpwl}]",
    "  ldr  w4,  [x4]",
    "  orr  x5,  x5,  x4",
    "  ldp  x6,  x7,  [sp, #0]",
    "  ldr  x3,  [x21, #{td_sync_set_gen}]",
    "  ldr  x4,  [x21, #{td_sync_sim_gen}]",
    "  eor  x3,  x3,  x6",
    "  eor  x4,  x4,  x7",
    "  orr  x5,  x5,  x3",
    "  orr  x5,  x5,  x4",
    "  ldp  w9,  w10, [x22, #0x9c]",
    "  eor  w9,  w9,  w26",
    "  eor  w10, w10, w25",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldp  w9,  w10, [x22, #0xa4]",
    "  ldp  w11, w12, [sp, #40]",
    "  eor  w9,  w9,  w27",
    "  eor  w10, w10, w12",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldp  w9,  w10, [x22, #0xac]",
    "  ldr  w14,      [sp, #36]",
    "  eor  w9,  w9,  w11",
    "  eor  w10, w10, w14",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldp  w9,  w10, [x22, #0xb4]",
    "  ldr  w15,      [sp, #24]",
    "  eor  w9,  w9,  w29",
    "  eor  w10, w10, w15",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldr  w9,       [x22, #0xc4]",
    "  eor  w9,  w9,  w19",
    "  orr  x5,  x5,  x9",
    "  cbnz x5,  9f",

    // Fast return: settle FPSR, pre-arm `OFF_FP_ARMED = 2` on `!afp` when
    // `(mxcsr & 0xffc0) == 0x1f80` and `FPCR == 0` (matching `ec.rs:1808` so
    // the next SSE region skips cold `glue.arm_fp`), write EAX = NTSTATUS,
    // reload volatile regs, and return via W_GLUE_RET.
    "  mrs  x3,  fpsr",
    "  cbz  x3,  5f",
    "  msr  fpsr, xzr",
    "5:",
    "  adrp x3,  {wow64_fast}",
    "  add  x3,  x3,  :lo12:{wow64_fast}",
    "  ldr  w3,  [x3, #{fast_flags}]",
    "  tbz  w3,  #2,  50f",
    "  ldr  w4,  [x28, #{mxcsr}]",
    "  and  w4,  w4,  #0xffc0",
    "  eor  w4,  w4,  #0x1f80",
    "  cbnz w4,  50f",
    "  mrs  x4,  fpcr",
    "  cbnz x4,  50f",
    "  mov  w4,  #2",
    "  str  w4,  [x28, #{off_fp_armed}]",
    "50:",
    "  mov  w8,  w0",
    "  mov  w16, w15",
    "  ldp  x0,  x1,  [x28, #8]",
    "  ldp  q0,  q1,  [x28, #{xmm}]",
    "  ldp  q2,  q3,  [x28, #{xmm_32}]",
    "  ldp  q4,  q5,  [x28, #{xmm_64}]",
    "  ldp  q6,  q7,  [x28, #{xmm_96}]",
    "  ldr  x3,  [x28, #{nzcv}]",
    "  msr  nzcv, x3",
    "  ldr  x3,  [x28, #32]",
    "  mov  sp,  x3",
    "  ldr  x30, [x28, #{w_glue_ret}]",
    "  br   x30",

    // Cold: late suspend doorbell before call.
    "6:",
    "  stp  x13, x12, [sp, #64]",
    "  stp  w14, w15, [sp, #80]",
    "  mov  x0,  x21",
    "  bl   {park_helper}",
    "  ldp  x13, x12, [sp, #64]",
    "  ldp  w14, w15, [sp, #80]",
    "  b    7b",

    // Cold: arena recycled while out of simulation -> sync W_ISB_SEQ.
    "8:",
    "  ldr  x4,  [x11, #{fast_pub_seq}]",
    "  ldar x4,  [x4]",
    "  ldr  x5,  [x28, #{w_isb_seq}]",
    "  eor  x6,  x4,  x5",
    "  cbz  x6,  4b",
    "  isb",
    "  add  x6,  x28, #{w_isb_seq}",
    "  stlr x4,  [x6]",
    "  b    4b",

    // Cold: nested callback, SetContext, rewritten area word, or pending W_POLL/W_XPWL.
    // Materialize the 4 remaining AAPCS64 callee-saved FastToken words (`w19/w27/w25/w26`;
    // `w29` is already in `[sp, #32]`) and restore native FP before handing `&words` to Rust.
    "9:",
    "  str  w19,      [sp, #28]",
    "  stp  w27, w25, [sp, #48]",
    "  str  w26,      [sp, #56]",
    "  ldr  x29,      [x24, #80]",
    "  add  x4,  x28, #{w_in_sim}",
    "  stlr xzr, [x4]",
    "  mov  w1,  w0",
    "  mov  x0,  x21",
    "  ldp  x2,  x3,  [sp, #0]",
    "  ldr  x4,  [sp, #16]",
    "  add  x5,  sp,  #24",
    "  bl   {slow_ret_helper}",
    "  mov  sp,  x24",
    "  ldp  x19, x20, [sp, #0]",
    "  ldp  x21, x22, [sp, #16]",
    "  ldp  x23, x24, [sp, #32]",
    "  ldp  x25, x26, [sp, #48]",
    "  ldp  x27, x28, [sp, #64]",
    "  ldp  x29, x30, [sp, #80]",
    "  ldp  d8,  d9,  [sp, #96]",
    "  ldp  d10, d11, [sp, #112]",
    "  ldp  d12, d13, [sp, #128]",
    "  ldp  d14, d15, [sp, #144]",
    "  add  sp,  sp,  #176",
    "  ret",

    ".globl armor_wow64_unixcall_slow",
    "armor_wow64_unixcall_slow:",
    "  adrp x16, {wow64_fast}",
    "  add  x16, x16, :lo12:{wow64_fast}",
    "  ldr  w16, [x16, #{fast_unixcall_rip}]",
    "  ldr  x30, [x28, #{w_glue_poll}]",
    "  br   x30",

    // Guest fault reading `[esp..esp+20)` before any state mutation: deliver exact
    // `Reason::Access` (`3`) via `glue_trap` so `simulate()` raises the 32-bit
    // `STATUS_GUARD_PAGE_VIOLATION` / `STATUS_ACCESS_VIOLATION` (`x16 = bridge+4`).
    ".globl armor_wow64_unixcall_fault",
    "armor_wow64_unixcall_fault:",
    "  adrp x16, {wow64_fast}",
    "  add  x16, x16, :lo12:{wow64_fast}",
    "  ldr  w16, [x16, #{fast_unixcall_rip}]",
    "  mov  x17, #{reason_access}",
    "  ldr  x30, [x28, #{glue_trap}]",
    "  br   x30",

    // SEH-described native call frame around `__wine_unix_call_dispatcher` (`x12`).
    // Callers enter at `armor_wow64_unixcall_invoke` (past `.seh_endprologue`)
    // with `sp = orig_host_sp - 96`; the unexecuted prologue emits exact `.xdata`
    // unwinding the 96B trampoline frame + `glue::enter`'s 176B frame (= 272B)
    // directly back to `Cache::dispatch` (`x19..x30` at `[sp+96..192]`, `d8..d15`
    // at `[sp+192..256]`) so `RtlUnwind` / `NtCallbackReturn` `longjmp` never
    // loops on unannotated trampoline or JIT code.
    ".balign 16",
    ".seh_proc armor_wow64_unixcall_invoke_seh",
    "armor_wow64_unixcall_invoke_seh:",
    "  sub  sp, sp, #272",
    "  .seh_stackalloc 272",
    "  stp  x19, x20, [sp, #96]",
    "  .seh_save_regp  x19, 96",
    "  stp  x21, x22, [sp, #112]",
    "  .seh_save_regp  x21, 112",
    "  stp  x23, x24, [sp, #128]",
    "  .seh_save_regp  x23, 128",
    "  stp  x25, x26, [sp, #144]",
    "  .seh_save_regp  x25, 144",
    "  stp  x27, x28, [sp, #160]",
    "  .seh_save_regp  x27, 160",
    "  stp  x29, x30, [sp, #176]",
    "  .seh_save_fplr  176",
    "  stp  d8,  d9,  [sp, #192]",
    "  .seh_save_fregp d8,  192",
    "  stp  d10, d11, [sp, #208]",
    "  .seh_save_fregp d10, 208",
    "  stp  d12, d13, [sp, #224]",
    "  .seh_save_fregp d12, 224",
    "  stp  d14, d15, [sp, #240]",
    "  .seh_save_fregp d14, 240",
    "  .seh_endprologue",
    "armor_wow64_unixcall_invoke:",
    "  str  x30, [sp, #48]",
    "  blr  x12",
    "  ldr  x30, [sp, #48]",
    "  ret",
    ".seh_endproc",

    wow64_fast = sym WOW64_FAST,
    park_helper = sym armor_wow64_unixcall_park,
    slow_ret_helper = sym armor_wow64_unixcall_slow_return,
    w_poll = const off(W_POLL),
    w_xpwl = const off(W_XPWL),
    w_in_sim = const off(W_IN_SIM),
    w_isb_seq = const off(W_ISB_SEQ),
    w_ras_sp = const off(W_RAS_SP),
    w_glue_poll = const off(W_GLUE_POLL),
    w_glue_ret = const off(W_GLUE_RET),
    glue_trap = const state::GLUE_TRAP,
    reason_access = const Reason::Access as u64,
    off_fp_armed = const OFF_FP_ARMED,
    rip = const state::RIP,
    nzcv = const state::NZCV,
    host_sp = const state::HOST_SP,
    mxcsr = const state::MXCSR,
    eflags_sys = const state::EFLAGS_SYS,
    xmm = const state::XMM,
    xmm_32 = const state::XMM + 32,
    xmm_64 = const state::XMM + 64,
    xmm_96 = const state::XMM + 96,
    x87_st = const state::X87_ST,
    x87_fsw = const state::X87_FSW,
    host_fp = const 160usize,
    teb_armor_thread = const rt::TEB_TLS_SLOTS + 8 * rt::TLS_ARMOR_THREAD,
    fast_flags = const core::mem::offset_of!(Wow64Fast, flags),
    fast_unixcall_rip = const core::mem::offset_of!(Wow64Fast, unixcall_rip),
    fast_dispatch = const core::mem::offset_of!(Wow64Fast, unix_dispatch),
    fast_has_reused = const core::mem::offset_of!(Wow64Fast, has_reused),
    fast_pub_seq = const core::mem::offset_of!(Wow64Fast, pub_seq),
    td_area = const core::mem::offset_of!(ThreadData, area),
    td_in_sim = const core::mem::offset_of!(ThreadData, cpu_area)
        + core::mem::offset_of!(CpuAreaInfo, in_simulation),
    td_sync_stale = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_STALE,
    td_sync_set_gen = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_SET_GEN,
    td_sync_sim_gen = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_SIM_GEN,
    td_sync_stats_fast = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_STATS_FAST,
    td_nested_depth = const core::mem::offset_of!(ThreadData, nested_depth),
);

// Direct in-asm WoW64 NT syscall trampoline (`call bridge+0` -> `Wow64SystemServiceEx`).
//
// Same `Mode::X86` JIT register contract as `armor_wow64_unixcall_fast`:
// `[esp]` = stub return EIP, `[esp+4]` = caller return, `args = esp + 8`,
// `num = EAX` (`w8`), commit pops `[esp]` (`esp += 4`, so `args = new_esp + 4`).
// Pre-checks `*W_XPWL == 0` before committing (non-zero bails to slow path to
// drain `Wow64ProcessPendingCrossProcessItems()` + `vm_invalidate_all()`) and
// post-checks `W_POLL | *W_XPWL | set_gen | sim_gen | 9 area words` on return
// (any mutation routes through `.Lslow_ret` -> `armor_wow64_syscall_slow_return`
// -> `Cache::dispatch`).
core::arch::global_asm!(
    ".text",
    ".balign 16",
    ".globl armor_wow64_syscall_fast",
    "armor_wow64_syscall_fast:",
    "  ldr  x9,  [x28, #{w_poll}]",
    "  ldr  x10, [x28, #{w_xpwl}]",
    "  ldr  w10, [x10]",
    "  orr  x9,  x9,  x10",
    "  ldr  w10, [x28, #{eflags_sys}]",
    "  ubfx w10, w10, #8, #1",
    "  orr  x9,  x9,  x10",
    "  ldr  w10, [x28, #{mxcsr}]",
    "  and  w10, w10, #0x1f80",
    "  eor  w10, w10, #0x1f80",
    "  orr  x9,  x9,  x10",
    "  adrp x11, {wow64_fast}",
    "  add  x11, x11, :lo12:{wow64_fast}",
    "  ldr  w10, [x11, #{fast_flags}]",
    "  ubfx w10, w10, #3, #1",
    "  orr  x9,  x9,  x10",
    "  cbnz x9,  armor_wow64_syscall_slow",

    "  ldr  x12, [x11, #{fast_syscall_fn}]",
    "  cbz  x12, armor_wow64_syscall_slow",
    "  ldr  x21, [x18, #{teb_armor_thread}]",
    "  cbz  x21, armor_wow64_syscall_slow",
    "  ldr  x22, [x21, #{td_area}]",
    "  cbz  x22, armor_wow64_syscall_slow",

    "  cbz  w19, armor_wow64_syscall_slow",
    "  add  x9,  x19, #8",
    "  lsr  x9,  x9,  #32",
    "  cbnz x9,  armor_wow64_syscall_slow",

    ".globl armor_wow64_syscall_flt_lo",
    "armor_wow64_syscall_flt_lo:",
    "  ldr  w9,  [x19]",
    ".globl armor_wow64_syscall_flt_hi",
    "armor_wow64_syscall_flt_hi:",

    // Committed: pop stub return (`esp += 4`; `args = esp_old + 8 = w19 + 4`)
    // and flush live guest state into CpuState.
    "  add  w19, w19, #4",
    "  str  x9,  [x28, #{rip}]",
    "  stp  x8,  x0,  [x28, #0]",
    "  stp  x1,  x27, [x28, #16]",
    "  str  x29, [x28, #40]",
    "  stp  x25, x26, [x28, #48]",
    "  str  x19, [x28, #96]",
    "  str  x23, [x28, #{w_ras_sp}]",
    "  mrs  x10, nzcv",
    "  str  x10, [x28, #{nzcv}]",
    "  stp  q0,  q1,  [x28, #{xmm}]",
    "  stp  q2,  q3,  [x28, #{xmm_32}]",
    "  stp  q4,  q5,  [x28, #{xmm_64}]",
    "  stp  q6,  q7,  [x28, #{xmm_96}]",
    "  add  x10, x28, #{x87_st}",
    "  stp  d8,  d9,  [x10, #0]",
    "  stp  d10, d11, [x10, #16]",
    "  stp  d12, d13, [x10, #32]",
    "  stp  d14, d15, [x10, #48]",

    // Disarm lazy SSE (`w10 & 0xff != 0`) or x87 (`w10 & 0x100 != 0`) FP in-register.
    "  ldr  x24, [x28, #{host_sp}]",
    "  ldr  w10, [x28, #{off_fp_armed}]",
    "  cbz  w10, 1f",
    "  str  wzr, [x28, #{off_fp_armed}]",
    "  mrs  x3,  fpsr",
    "  cbz  x3,  2f",
    "  tbnz w10, #8, 20f",
    "  ldr  w4,  [x28, #{mxcsr}]",
    "  and  w5,  w3,  #1",
    "  orr  w4,  w4,  w5",
    "  ubfx w5,  w3,  #7,  #1",
    "  orr  w4,  w4,  w5, lsl #1",
    "  and  w5,  w3,  #0x1e",
    "  orr  w4,  w4,  w5, lsl #1",
    "  str  w4,  [x28, #{mxcsr}]",
    "  b    21f",
    "20:",
    "  tbz  w3,  #0,  21f",
    "  ldrh w4,  [x28, #{x87_fsw}]",
    "  orr  w4,  w4,  #1",
    "  strh w4,  [x28, #{x87_fsw}]",
    "21:",
    "  msr  fpsr, xzr",
    "2:",
    "  ldr  x3,  [x24, #{host_fp}]",
    "  mrs  x4,  fpcr",
    "  eor  x5,  x4,  x3",
    "  cbz  x5,  1f",
    "  msr  fpcr, x3",
    "1:",

    // Fast-store 9 integer words into `*area`, mark `sync.stale = true`, bump per-thread fast count.
    "  stp  w26, w25, [x22, #0x9c]",
    "  stp  w27, w1,  [x22, #0xa4]",
    "  stp  w0,  w8,  [x22, #0xac]",
    "  stp  w29, w9,  [x22, #0xb4]",
    "  str  w19,      [x22, #0xc4]",
    "  mov  w3,  #1",
    "  strb w3,  [x21, #{td_sync_stale}]",
    "  ldr  x3,  [x21, #{td_sync_stats_fast}]",
    "  add  x3,  x3,  #1",
    "  str  x3,  [x21, #{td_sync_stats_fast}]",

    // Switch to Wine's native stack (`orig_host_sp - 96`), save metadata + FastToken
    // words, and restore native FP (`[orig_host_sp + 80]`) across the native call.
    "  sub  sp,  x24, #96",
    "  ldr  x3,  [x21, #{td_sync_set_gen}]",
    "  ldr  x4,  [x21, #{td_sync_sim_gen}]",
    "  ldr  x5,  [x21, #{td_nested_depth}]",
    "  stp  x3,  x4,  [sp, #0]",
    "  str  x5,  [sp, #16]",
    "  str  w9,       [sp, #24]",
    "  str  w29,      [sp, #32]",
    "  str  w8,       [sp, #36]",
    "  stp  w0,  w1,  [sp, #40]",
    "  ldr  x29,      [x24, #80]",

    // Leave runtime + Wine simulation; RCsc check late suspend doorbell.
    "  add  x3,  x28, #{w_in_sim}",
    "  stlr xzr, [x3]",
    "  add  x3,  x21, #{td_in_sim}",
    "  stlrb wzr, [x3]",
    "  add  x4,  x28, #{w_poll}",
    "  ldar w4,  [x4]",
    "  cbnz w4,  6f",

    "7:",
    "  mov  w0,  w8",
    "  add  w1,  w19, #4",
    "  bl   armor_wow64_syscall_invoke",
    "  ldr  w29, [sp, #32]",

    // Re-enter Wine + runtime simulation (Dekker pair + reused-arena ISB rule).
    "  mov  w3,  #1",
    "  add  x4,  x21, #{td_in_sim}",
    "  stlrb w3, [x4]",
    "  str  x3,  [x28, #{w_in_sim}]",
    "  adrp x11, {wow64_fast}",
    "  add  x11, x11, :lo12:{wow64_fast}",
    "  ldr  w3,  [x11, #{fast_flags}]",
    "  tbz  w3,  #0,  3f",
    "  dmb  ish",
    "3:",
    "  ldr  x4,  [x11, #{fast_has_reused}]",
    "  ldarb w4, [x4]",
    "  cbnz w4,  8f",
    "4:",

    // Single combined branchless fast-return check: W_POLL, *W_XPWL, set_gen, sim_gen, 9 area words.
    "  add  x4,  x28, #{w_poll}",
    "  ldar x5,  [x4]",
    "  ldr  x4,  [x28, #{w_xpwl}]",
    "  ldr  w4,  [x4]",
    "  orr  x5,  x5,  x4",
    "  ldp  x6,  x7,  [sp, #0]",
    "  ldr  x3,  [x21, #{td_sync_set_gen}]",
    "  ldr  x4,  [x21, #{td_sync_sim_gen}]",
    "  eor  x3,  x3,  x6",
    "  eor  x4,  x4,  x7",
    "  orr  x5,  x5,  x3",
    "  orr  x5,  x5,  x4",
    "  ldp  w9,  w10, [x22, #0x9c]",
    "  eor  w9,  w9,  w26",
    "  eor  w10, w10, w25",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldp  w9,  w10, [x22, #0xa4]",
    "  ldp  w11, w12, [sp, #40]",
    "  eor  w9,  w9,  w27",
    "  eor  w10, w10, w12",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldp  w9,  w10, [x22, #0xac]",
    "  ldr  w14,      [sp, #36]",
    "  eor  w9,  w9,  w11",
    "  eor  w10, w10, w14",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldp  w9,  w10, [x22, #0xb4]",
    "  ldr  w15,      [sp, #24]",
    "  eor  w9,  w9,  w29",
    "  eor  w10, w10, w15",
    "  orr  x5,  x5,  x9",
    "  orr  x5,  x5,  x10",
    "  ldr  w9,       [x22, #0xc4]",
    "  eor  w9,  w9,  w19",
    "  orr  x5,  x5,  x9",
    "  cbnz x5,  9f",

    // Fast return: settle FPSR, pre-arm `OFF_FP_ARMED = 2` on `!afp` when eligible,
    // write EAX = NTSTATUS, reload volatile regs, and return via W_GLUE_RET.
    "  mrs  x3,  fpsr",
    "  cbz  x3,  5f",
    "  msr  fpsr, xzr",
    "5:",
    "  adrp x3,  {wow64_fast}",
    "  add  x3,  x3,  :lo12:{wow64_fast}",
    "  ldr  w3,  [x3, #{fast_flags}]",
    "  tbz  w3,  #2,  50f",
    "  ldr  w4,  [x28, #{mxcsr}]",
    "  and  w4,  w4,  #0xffc0",
    "  eor  w4,  w4,  #0x1f80",
    "  cbnz w4,  50f",
    "  mrs  x4,  fpcr",
    "  cbnz x4,  50f",
    "  mov  w4,  #2",
    "  str  w4,  [x28, #{off_fp_armed}]",
    "50:",
    "  mov  w8,  w0",
    "  mov  w16, w15",
    "  ldp  x0,  x1,  [x28, #8]",
    "  ldp  q0,  q1,  [x28, #{xmm}]",
    "  ldp  q2,  q3,  [x28, #{xmm_32}]",
    "  ldp  q4,  q5,  [x28, #{xmm_64}]",
    "  ldp  q6,  q7,  [x28, #{xmm_96}]",
    "  ldr  x3,  [x28, #{nzcv}]",
    "  msr  nzcv, x3",
    "  ldr  x3,  [x28, #32]",
    "  mov  sp,  x3",
    "  ldr  x30, [x28, #{w_glue_ret}]",
    "  br   x30",

    // Cold: late suspend doorbell before call.
    "6:",
    "  str  x12, [sp, #64]",
    "  mov  x0,  x21",
    "  bl   {park_helper}",
    "  ldr  x12, [sp, #64]",
    "  ldr  w8,  [sp, #36]",
    "  b    7b",

    // Cold: arena recycled while out of simulation -> sync W_ISB_SEQ.
    "8:",
    "  ldr  x4,  [x11, #{fast_pub_seq}]",
    "  ldar x4,  [x4]",
    "  ldr  x5,  [x28, #{w_isb_seq}]",
    "  eor  x6,  x4,  x5",
    "  cbz  x6,  4b",
    "  isb",
    "  add  x6,  x28, #{w_isb_seq}",
    "  stlr x4,  [x6]",
    "  b    4b",

    // Cold: nested callback, SetContext, NtContinue, rewritten area word, or pending W_POLL/W_XPWL.
    "9:",
    "  str  w19,      [sp, #28]",
    "  stp  w27, w25, [sp, #48]",
    "  str  w26,      [sp, #56]",
    "  ldr  x29,      [x24, #80]",
    "  add  x4,  x28, #{w_in_sim}",
    "  stlr xzr, [x4]",
    "  mov  w1,  w0",
    "  mov  x0,  x21",
    "  ldp  x2,  x3,  [sp, #0]",
    "  ldr  x4,  [sp, #16]",
    "  add  x5,  sp,  #24",
    "  bl   {slow_ret_helper}",
    "  mov  sp,  x24",
    "  ldp  x19, x20, [sp, #0]",
    "  ldp  x21, x22, [sp, #16]",
    "  ldp  x23, x24, [sp, #32]",
    "  ldp  x25, x26, [sp, #48]",
    "  ldp  x27, x28, [sp, #64]",
    "  ldp  x29, x30, [sp, #80]",
    "  ldp  d8,  d9,  [sp, #96]",
    "  ldp  d10, d11, [sp, #112]",
    "  ldp  d12, d13, [sp, #128]",
    "  ldp  d14, d15, [sp, #144]",
    "  add  sp,  sp,  #176",
    "  ret",

    ".globl armor_wow64_syscall_slow",
    "armor_wow64_syscall_slow:",
    "  adrp x16, {wow64_fast}",
    "  add  x16, x16, :lo12:{wow64_fast}",
    "  ldr  w16, [x16, #{fast_syscall_rip}]",
    "  ldr  x30, [x28, #{w_glue_poll}]",
    "  br   x30",

    // Guest fault reading `[esp..esp+4)` before any state mutation: deliver exact
    // `Reason::Access` (`3`) via `glue_trap` (`x16 = bridge+0`).
    ".globl armor_wow64_syscall_fault",
    "armor_wow64_syscall_fault:",
    "  adrp x16, {wow64_fast}",
    "  add  x16, x16, :lo12:{wow64_fast}",
    "  ldr  w16, [x16, #{fast_syscall_rip}]",
    "  mov  x17, #{reason_access}",
    "  ldr  x30, [x28, #{glue_trap}]",
    "  br   x30",

    // SEH-described native call frame around `Wow64SystemServiceEx` (`x12`).
    // Callers enter at `armor_wow64_syscall_invoke` (past `.seh_endprologue`)
    // with `sp = orig_host_sp - 96`; the unexecuted prologue emits exact `.xdata`
    // unwinding the 96B trampoline frame + `glue::enter`'s 176B frame (= 272B)
    // directly back to `Cache::dispatch` so `wow64_NtCallbackReturn` -> `longjmp`
    // -> `RtlUnwind` unwinds cleanly to Wine's `cpu_simulate`.
    ".balign 16",
    ".seh_proc armor_wow64_syscall_invoke_seh",
    "armor_wow64_syscall_invoke_seh:",
    "  sub  sp, sp, #272",
    "  .seh_stackalloc 272",
    "  stp  x19, x20, [sp, #96]",
    "  .seh_save_regp  x19, 96",
    "  stp  x21, x22, [sp, #112]",
    "  .seh_save_regp  x21, 112",
    "  stp  x23, x24, [sp, #128]",
    "  .seh_save_regp  x23, 128",
    "  stp  x25, x26, [sp, #144]",
    "  .seh_save_regp  x25, 144",
    "  stp  x27, x28, [sp, #160]",
    "  .seh_save_regp  x27, 160",
    "  stp  x29, x30, [sp, #176]",
    "  .seh_save_fplr  176",
    "  stp  d8,  d9,  [sp, #192]",
    "  .seh_save_fregp d8,  192",
    "  stp  d10, d11, [sp, #208]",
    "  .seh_save_fregp d10, 208",
    "  stp  d12, d13, [sp, #224]",
    "  .seh_save_fregp d12, 224",
    "  stp  d14, d15, [sp, #240]",
    "  .seh_save_fregp d14, 240",
    "  .seh_endprologue",
    "armor_wow64_syscall_invoke:",
    "  str  x30, [sp, #48]",
    "  blr  x12",
    "  ldr  x30, [sp, #48]",
    "  ret",
    ".seh_endproc",

    wow64_fast = sym WOW64_FAST,
    park_helper = sym armor_wow64_unixcall_park,
    slow_ret_helper = sym armor_wow64_syscall_slow_return,
    w_poll = const off(W_POLL),
    w_xpwl = const off(W_XPWL),
    w_in_sim = const off(W_IN_SIM),
    w_isb_seq = const off(W_ISB_SEQ),
    w_ras_sp = const off(W_RAS_SP),
    w_glue_poll = const off(W_GLUE_POLL),
    w_glue_ret = const off(W_GLUE_RET),
    glue_trap = const state::GLUE_TRAP,
    reason_access = const Reason::Access as u64,
    off_fp_armed = const OFF_FP_ARMED,
    rip = const state::RIP,
    nzcv = const state::NZCV,
    host_sp = const state::HOST_SP,
    mxcsr = const state::MXCSR,
    eflags_sys = const state::EFLAGS_SYS,
    xmm = const state::XMM,
    xmm_32 = const state::XMM + 32,
    xmm_64 = const state::XMM + 64,
    xmm_96 = const state::XMM + 96,
    x87_st = const state::X87_ST,
    x87_fsw = const state::X87_FSW,
    host_fp = const 160usize,
    teb_armor_thread = const rt::TEB_TLS_SLOTS + 8 * rt::TLS_ARMOR_THREAD,
    fast_flags = const core::mem::offset_of!(Wow64Fast, flags),
    fast_syscall_rip = const core::mem::offset_of!(Wow64Fast, syscall_rip),
    fast_syscall_fn = const core::mem::offset_of!(Wow64Fast, syscall_fn),
    fast_has_reused = const core::mem::offset_of!(Wow64Fast, has_reused),
    fast_pub_seq = const core::mem::offset_of!(Wow64Fast, pub_seq),
    td_area = const core::mem::offset_of!(ThreadData, area),
    td_in_sim = const core::mem::offset_of!(ThreadData, cpu_area)
        + core::mem::offset_of!(CpuAreaInfo, in_simulation),
    td_sync_stale = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_STALE,
    td_sync_set_gen = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_SET_GEN,
    td_sync_sim_gen = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_SIM_GEN,
    td_sync_stats_fast = const core::mem::offset_of!(ThreadData, sync) + AreaSync::OFF_STATS_FAST,
    td_nested_depth = const core::mem::offset_of!(ThreadData, nested_depth),
);

unsafe extern "C" {
    fn armor_wow64_unixcall_fast();
    fn armor_wow64_unixcall_flt_lo();
    fn armor_wow64_unixcall_flt_hi();
    fn armor_wow64_unixcall_fault();
    fn armor_wow64_syscall_fast();
    fn armor_wow64_syscall_flt_lo();
    fn armor_wow64_syscall_flt_hi();
    fn armor_wow64_syscall_fault();
}

/// Deliver a guest exception through wow64 (it builds the 32-bit frame and
/// sets the context to `KiUserExceptionDispatcher`), then continue from
/// whatever context it left.
fn raise(p: *mut ThreadData, area: *mut Wow64Context, r: Raise) {
    let mut rec = match r {
        Raise::Resume => return,
        Raise::Vector(_) => bridge::ExceptionRecord::new(0, 0, &[]),
        Raise::Record(rec) => rec,
    };
    let code = if let Raise::Vector(n) = r { n } else { -1 };
    {
        // SAFETY: this thread's own data; borrow dropped before `Wow64RaiseException`.
        let td = unsafe { &mut *p };
        // SAFETY: `area` is this thread's live CPU area (plus XSTATE when `td.sync.avx()`).
        unsafe { td.sync.flush_full(&td.thread.state, &td.extra, area) };
        leave_simulation(&td.cpu_area);
    }
    // SAFETY: wow64's raise with a live record; it returns after redirecting the context.
    unsafe { Wow64RaiseException(code, &mut rec) };
    // SAFETY: this thread's own data, re-borrowed after host call returns.
    let td = unsafe { &mut *p };
    td.cpu_area.in_simulation.store(1, Release);
    // SAFETY: `area` is this thread's live CPU area (plus XSTATE when `td.sync.avx()`).
    unsafe { td.sync.reload(&mut td.thread.state, &mut td.extra, area) };
    cache().reset_ras(&mut td.thread);
    bridge::settle_fpsr();
    if !NTDLL_HINTED.swap(true, AcqRel)
        && let Some(mbi) = query_raw(td.thread.state.rip)
    {
        register_module_hints(mbi.allocation_base);
    }
}

// The suspend point: capture, then `NtContinue` to the capture once, so
// the thread makes a syscall with `InSimulation = 0` and Wine can park it
// there (FEX's `UnlockJITContext`, `Source/Windows/WOW64/Module.cpp:415-425`,
// does the same while the doorbell rings; the runtime has already cleared
// ours, so go once unconditionally). The "done" flag lives on the stack,
// which `NtContinue` doesn't restore.
core::arch::global_asm!(
    ".text",
    ".p2align 2",
    ".globl armor_wow64_suspend_point",
    "armor_wow64_suspend_point:",
    "  sub sp, sp, #0x3c0", // [sp, 0x30): saves + flag; ARM64 CONTEXT (0x390) at sp+0x30
    "  stp x29, x30, [sp]",
    "  stp x19, x20, [sp, #16]",
    "  mov x19, x0", // RtlCaptureContext
    "  mov x20, x1", // NtContinue
    "  str xzr, [sp, #32]",
    "  add x0, sp, #0x30",
    "  blr x19",
    "  ldr x8, [sp, #32]",
    "  cbnz x8, 1f",
    "  mov x8, #1",
    "  str x8, [sp, #32]",
    "  add x0, sp, #0x30",
    "  mov x1, #0",
    "  blr x20",
    "1:",
    "  ldp x19, x20, [sp, #16]",
    "  ldp x29, x30, [sp]",
    "  add sp, sp, #0x3c0",
    "  ret",
);

unsafe extern "C" {
    fn armor_wow64_suspend_point(capture: usize, cont: usize);
}

/// `Host::doorbell`: a suspend request reached a guest boundary with exact
/// `state`. Publish it, let Wine suspend us, take back whatever it set.
pub fn doorbell(state: &mut CpuState) {
    let p = this_thread();
    if p.is_null() {
        return;
    }
    // SAFETY: this thread's data; `state` is its CpuState (the runtime passes it).
    unsafe {
        let area = (*p).area;
        (*p).sync.flush_full(state, &(*p).extra, area);
        (*p).cpu_area.in_simulation.store(0, SeqCst);
        let bell = &*((*p).cpu_area.suspend_doorbell as *const AtomicU32);
        bell.store(0, Release);
        armor_wow64_suspend_point(
            RtlCaptureContext as *const () as usize,
            NtContinue as *const () as usize,
        );
        (*p).cpu_area.in_simulation.store(1, Release);
        (*p).sync.reload(state, &mut (*p).extra, area);
    }
    bridge::settle_fpsr();
}

/// `xpwl->work_list` (`WOW64INFO.CrossProcessWorkList` + 8), polled by
/// the runtime at back-edges.
pub fn xpwl_word() -> Option<*const AtomicU32> {
    // SAFETY: WOW64INFO from wow64's TLS slot; read-only metadata.
    unsafe {
        let info = *rt::tls_slot(teb(), rt::TLS_WOW64INFO);
        if info == 0 {
            return None;
        }
        let list = *((info + 0x18) as *const u64);
        (list != 0).then_some((list + 8) as *const AtomicU32)
    }
}

pub fn bop_code() -> PVOID {
    bridge().syscall() as usize as PVOID
}

pub fn unix_opcode() -> PVOID {
    bridge().unixcall() as usize as PVOID
}

// ---- faults ----

const STATUS_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
const ARM_X0: usize = 0x8;

enum Unaligned {
    Done,
    AccessFault {
        fault_code: u32,
        fault_kind: u64,
        fault_addr: u64,
    },
    NotOurs,
}

/// Check every page of `[lo, hi)` is committed, non-guard, readable and (if
/// `write`) writable. Clears one-shot `PAGE_GUARD` if encountered.
fn check_access(lo: u64, hi: u64, write: bool) -> Result<(), (u32, u64)> {
    let mut at = lo;
    while at < hi {
        let Some(mbi) = host::query_raw(at) else {
            return Err((bridge::STATUS_ACCESS_VIOLATION, at));
        };
        if mbi.state != mem::MEM_COMMIT {
            return Err((bridge::STATUS_ACCESS_VIOLATION, at));
        }
        if mbi.protect & mem::PAGE_GUARD != 0 {
            let _ = host::protect_raw(at & !0xfff, 0x1000, mbi.protect & !mem::PAGE_GUARD);
            return Err((STATUS_GUARD_PAGE_VIOLATION, at));
        }
        let p = mbi.protect & 0xff;
        let ok = if write {
            matches!(
                p,
                mem::PAGE_READWRITE
                    | mem::PAGE_WRITECOPY
                    | mem::PAGE_EXECUTE_READWRITE
                    | mem::PAGE_EXECUTE_WRITECOPY
            )
        } else {
            matches!(
                p,
                mem::PAGE_READONLY
                    | mem::PAGE_READWRITE
                    | mem::PAGE_WRITECOPY
                    | mem::PAGE_EXECUTE_READ
                    | mem::PAGE_EXECUTE_READWRITE
                    | mem::PAGE_EXECUTE_WRITECOPY
            )
        };
        if !ok {
            return Err((bridge::STATUS_ACCESS_VIOLATION, at));
        }
        let Some(next) = mbi.base.checked_add(mbi.region_size) else {
            break;
        };
        if next <= at {
            return Err((bridge::STATUS_ACCESS_VIOLATION, at));
        }
        at = next;
    }
    Ok(())
}

/// Finish a misaligned acquire/release access at `pc` between full barriers
/// and step over it (§5.4).
///
/// # Safety
/// `arm` is the faulting native `ARM64_NT_CONTEXT` at `pc` inside the code cache.
unsafe fn handle_unaligned(arm: *mut u8, pc: u64) -> Unaligned {
    use armor_runtime::unaligned::{decode, emulate};
    // SAFETY: `pc` is inside our code cache.
    let Some(acc) = decode(unsafe { *(pc as *const u32) }) else {
        return Unaligned::NotOurs;
    };
    let regs = arm.wrapping_add(ARM_X0) as *mut [u64; 32];
    // SAFETY: x0..x30 and Sp are 32 consecutive words of ARM64_NT_CONTEXT.
    let mut r = unsafe { regs.read_unaligned() };
    let at = r[acc.rn].wrapping_add(acc.offset as u64);
    let write = !acc.kind.is_load();
    let Some(end) = at.checked_add(1 << acc.size) else {
        return Unaligned::AccessFault {
            fault_code: bridge::STATUS_ACCESS_VIOLATION,
            fault_kind: write as u64,
            fault_addr: at,
        };
    };
    let c = cache();
    if write {
        let p0 = at & !0xfff;
        let p1 = (end - 1) & !0xfff;
        let smc0 = c.on_write_fault(p0);
        let smc1 = p1 != p0 && c.on_write_fault(p1);
        let td = this_thread();
        if (smc0 || smc1)
            && !td.is_null()
            && let Some(reg) = c.index().region_at(pc)
            && reg.inst_count() > 1
            && reg.overlaps_guest(at, end)
            && let (Some(stub), Some(rip)) = (reg.fault_stub(pc), reg.guest_pc_at(pc))
        {
            c.mark_single(rip);
            // SAFETY: this thread's data and native context.
            unsafe {
                (*td).retry = true;
                (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
                NtContinue(arm, 0);
            }
            return Unaligned::Done;
        }
    }
    if let Err((fault_code, fault_addr)) = check_access(at, end, write) {
        return Unaligned::AccessFault {
            fault_code,
            fault_kind: write as u64,
            fault_addr,
        };
    }
    // SAFETY: `[at, end)` is committed with the required access.
    unsafe {
        emulate(acc, &mut r);
        regs.write_unaligned(r);
        (arm.add(ARM_PC) as *mut u64).write_unaligned(pc + 4);
    }
    if acc.kind.is_plain()
        && let Some(rip) = c.index().guest_pc_at(pc)
    {
        c.mark_unaligned(rip);
    }
    // SAFETY: resuming the updated native context at `pc + 4`.
    unsafe { NtContinue(arm, 0) };
    Unaligned::Done
}

/// `BTCpuResetToConsistentState`: a native fault while this thread
/// simulates. Handled cases resume with `NtContinue`; the rest return to
/// Wine's dispatch.
pub fn reset_to_consistent_state(ptrs: *mut ExceptionPointers) -> NTSTATUS {
    // SAFETY: Wine's EXCEPTION_POINTERS with the native ARM64 context.
    let (code, nparams, kind, addr, arm) = unsafe {
        let rec = &*(*ptrs).record;
        (
            rec.code,
            rec.nparams,
            rec.info[0],
            rec.info[1],
            (*ptrs).context,
        )
    };
    let has_params = nparams == 2;
    // SAFETY: ARM64_NT_CONTEXT.Pc.
    let pc = unsafe { (arm.add(ARM_PC) as *const u64).read_unaligned() };
    // A fault proves the page's cached answer wrong or about to change (the
    // kernel clears a guard page as it faults).
    if matches!(
        code,
        bridge::STATUS_ACCESS_VIOLATION
            | STATUS_GUARD_PAGE_VIOLATION
            | bridge::STATUS_STACK_OVERFLOW
            | STATUS_DATATYPE_MISALIGNMENT
    ) {
        host::vm_invalidate(addr, 1);
    }
    // Fault reading guest `[esp..esp+20]` inside `armor_wow64_unixcall_fast`
    // or `[esp..esp+4]` inside `armor_wow64_syscall_fast` before any state
    // mutation: record exact `DataFault` and exit via `glue_trap` (`Reason::Access`)
    // so `simulate()` delivers `STATUS_GUARD_PAGE_VIOLATION` (extending
    // `TEB32.StackLimit`) or `STATUS_ACCESS_VIOLATION` as a 32-bit guest exception.
    let uflt_lo = armor_wow64_unixcall_flt_lo as *const () as u64;
    let uflt_hi = armor_wow64_unixcall_flt_hi as *const () as u64;
    let sflt_lo = armor_wow64_syscall_flt_lo as *const () as u64;
    let sflt_hi = armor_wow64_syscall_flt_hi as *const () as u64;
    let bridge_fault_target = if pc >= uflt_lo && pc < uflt_hi {
        Some(armor_wow64_unixcall_fault as *const () as u64)
    } else if pc >= sflt_lo && pc < sflt_hi {
        Some(armor_wow64_syscall_fault as *const () as u64)
    } else {
        None
    };
    if let Some(target) = bridge_fault_target {
        let td = this_thread();
        if !td.is_null() {
            // SAFETY: this thread's data and faulting native context; no guest state was mutated.
            unsafe {
                (*td).thread.state.rt[W_FAULT_ADDR] = addr;
                (*td).fault = Some(DataFault {
                    code,
                    kind,
                    addr,
                    has_params,
                });
                (arm.add(ARM_PC) as *mut u64).write_unaligned(target);
                NtContinue(arm, 0);
            }
            rt::fatal("NtContinue (bridge-fault)", STATUS_NOT_IMPLEMENTED);
        }
    }
    let c = cache();
    let (lo, hi) = c.code_range();
    // Guard-page RAS overflow/underflow (`x23 = RAS_SP`): check BEFORE SMC.
    if code == bridge::STATUS_ACCESS_VIOLATION && (lo..hi).contains(&pc) {
        // SAFETY: `arm` is ARM64_NT_CONTEXT; `x28` holds this thread's live `CpuState`.
        let st_ptr =
            unsafe { (arm.add(ARM_X0 + 8 * 28) as *const u64).read_unaligned() } as *mut CpuState;
        // SAFETY: `pc` is inside our code cache and `st_ptr` is this thread's `CpuState`.
        let new_x23 =
            unsafe { armor_runtime::thread::handle_ras_guard_fault(pc, addr, st_ptr, 4096) };
        if let Some(new_x23) = new_x23 {
            // SAFETY: update `x23` in the native context and retry `pc`.
            unsafe {
                (arm.add(ARM_X0 + 8 * 23) as *mut u64).write_unaligned(new_x23);
                NtContinue(arm, 0);
            }
            rt::fatal("NtContinue (ras-guard)", STATUS_NOT_IMPLEMENTED);
        }
    }
    // A small patch store from translated code into a page the SMC tracker
    // holds read-only (JIT call-site patching, §4.2a): finish it here and
    // step over it; the page stays protected and only the regions over the
    // written bytes drop.
    if code == bridge::STATUS_ACCESS_VIOLATION
        && kind == bridge::ACCESS_WRITE
        && (lo..hi).contains(&pc)
    {
        let regs = arm.wrapping_add(ARM_X0) as *mut [u64; 32];
        // SAFETY: x0..x30 and Sp are 32 consecutive words of ARM64_NT_CONTEXT.
        let mut r = unsafe { regs.read_unaligned() };
        // SAFETY: `r` is the faulting thread's register file at `pc`.
        if unsafe { c.on_patch_fault(addr, pc, &mut r) }.is_some() {
            pdata_writable(addr, addr.saturating_add(16));
            // SAFETY: the native context; resume after the emulated store.
            unsafe {
                regs.write_unaligned(r);
                (arm.add(ARM_PC) as *mut u64).write_unaligned(pc + 4);
                NtContinue(arm, 0);
            }
            rt::fatal("NtContinue (patch)", STATUS_NOT_IMPLEMENTED);
        }
    }
    // A write to a page the SMC tracker holds read-only, from any PC (§4.2):
    // the tracker gives it back and drops its translations; the write retries.
    if code == bridge::STATUS_ACCESS_VIOLATION
        && kind == bridge::ACCESS_WRITE
        && c.on_write_fault(addr)
    {
        pdata_writable(addr, addr.saturating_add(16));
        // Inline SMC: the store rewrote its own region. Resume at its
        // recovery stub (exact state before the store); the dispatcher reruns
        // it as a one-instruction region.
        let td = this_thread();
        if (lo..hi).contains(&pc)
            && !td.is_null()
            && let Some(r) = c.index().region_at(pc)
            && r.inst_count() > 1
            && r.overlaps_guest(addr, addr.saturating_add(16))
            && let (Some(stub), Some(rip)) = (r.fault_stub(pc), r.guest_pc_at(pc))
        {
            c.mark_single(rip);
            // SAFETY: this thread's data; the native context's PC.
            unsafe {
                (*td).retry = true;
                (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
            }
        }
        // SAFETY: resuming the (possibly redirected) native context.
        unsafe { NtContinue(arm, 0) };
        rt::fatal("NtContinue (smc)", STATUS_NOT_IMPLEMENTED);
    }
    if !(lo..hi).contains(&pc) {
        return STATUS_SUCCESS;
    }
    if code == STATUS_DATATYPE_MISALIGNMENT {
        // SAFETY: `arm` is the faulting native context at `pc` inside the code cache.
        match unsafe { handle_unaligned(arm, pc) } {
            Unaligned::Done => rt::fatal("NtContinue (unaligned)", STATUS_NOT_IMPLEMENTED),
            Unaligned::AccessFault {
                fault_code,
                fault_kind,
                fault_addr,
            } => {
                if let Some(stub) = c.index().fault_stub(pc) {
                    let td = this_thread();
                    if !td.is_null() {
                        // SAFETY: this thread's data and state; continue at recovery stub.
                        unsafe {
                            (*td).thread.state.rt[W_FAULT_ADDR] = fault_addr;
                            (*td).fault = Some(DataFault {
                                code: fault_code,
                                kind: fault_kind,
                                addr: fault_addr,
                                has_params: true,
                            });
                            (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
                            NtContinue(arm, 0);
                        }
                        rt::fatal("NtContinue (unaligned fault)", STATUS_NOT_IMPLEMENTED);
                    }
                }
            }
            Unaligned::NotOurs => {}
        }
    }
    // A guest data access, PAGE_GUARD access, or real guest stack overflow
    // faulted in translated code: its recovery stub writes exact guest state
    // and exits to the dispatcher, which leaves simulation cleanly and raises
    // the 32-bit exception (§5.2, §5.3).
    if bridge::is_translated_fault_code(code)
        && let Some(stub) = c.index().fault_stub(pc)
    {
        let td = this_thread();
        if !td.is_null() {
            // SAFETY: this thread's data and state; the native context's PC.
            unsafe {
                (*td).thread.state.rt[W_FAULT_ADDR] = addr;
                (*td).fault = Some(DataFault {
                    code,
                    kind,
                    addr,
                    has_params,
                });
                (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
                NtContinue(arm, 0);
            }
            rt::fatal("NtContinue (fault)", STATUS_NOT_IMPLEMENTED);
        }
    }
    // Not recoverable yet: misaligned atomics need `armor_runtime::unaligned`
    // wired like armor-arm64ec's `handle_unaligned`.
    let rip = c.index().guest_pc_at(pc).unwrap_or(0);
    line("armor: native fault ")
        .x(code as u64)
        .s(" addr=")
        .x(addr)
        .s(" pc=")
        .x(pc)
        .s(" eip=")
        .x(rip)
        .s(if code == STATUS_DATATYPE_MISALIGNMENT {
            " (misaligned atomic: not handled yet)"
        } else {
            ""
        })
        .err();
    STATUS_SUCCESS
}

// ---- memory notifications (§4.3); only the guest's low 4 GiB matter ----

fn own(lo: u64, hi: u64) -> bool {
    let (a, b) = cache().code_range();
    lo < b && hi > a
}

pub fn release(addr: u64, len: u64) {
    if let Some((lo, hi)) = mem::guest_range(addr, len) {
        // A write Armor didn't see: no frame proof outlives its code bytes.
        pdata_writable(lo, hi);
        cache().release_pages(lo, hi);
    }
}

pub fn invalidate(addr: u64, len: u64) {
    if let Some((lo, hi)) = mem::guest_range(addr, len)
        && !own(lo, hi)
    {
        cache().invalidate(None, lo, hi);
    }
}

fn writable(prot: u32) -> bool {
    matches!(prot & 0xff, 0x04 | 0x08 | 0x40 | 0x80)
}

/// True when `prot` is anything other than plain readable non-writable
/// (`PAGE_READONLY` / `PAGE_EXECUTE_READ` without `PAGE_GUARD`), invalidating
/// `PROOF_READONLY_PAGE` and dead-load-eliminated RO jump tables (`B1a`).
fn breaks_ro(prot: u32) -> bool {
    !matches!(prot & 0xff, 0x02 | 0x20) || (prot & 0x100) != 0
}

pub fn begin_protect(addr: u64, len: u64, prot: u32) {
    if let Some((lo, hi)) = mem::guest_range(addr, len) {
        let c = cache();
        if writable(prot) {
            // Code about to become writable: drop its frame proofs (re-indexed once read-only again).
            pdata_writable(lo, hi);
        }
        if breaks_ro(prot) {
            c.invalidate_readonly_hints(lo, hi);
        }
        c.begin_protect(lo, hi, false);
    }
}

pub fn end_protect(addr: u64, len: u64, ok: bool, prot: u32) {
    if let Some((lo, hi)) = mem::guest_range(addr, len) {
        let c = cache();
        if ok && breaks_ro(prot) {
            c.invalidate_readonly_hints(lo, hi);
        }
        c.end_protect(lo, hi, ok, mem::writable_non_guard(prot), false);
    }
}

/// `MEM_COMMIT` sets the pages' protection; `MEM_RESET` / `MEM_RESET_UNDO`
/// ignore the protection argument.
pub fn commit_sets_protection(ty: u32) -> bool {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESET: u32 = 0x8_0000;
    const MEM_RESET_UNDO: u32 = 0x100_0000;
    ty & MEM_COMMIT != 0 && ty & (MEM_RESET | MEM_RESET_UNDO) == 0
}

/// `BTCpuNotifyMemoryAlloc(after = 0)` for a commit at a given address: a
/// protect Wine reports only there (a commit over committed code pages).
pub fn begin_commit(addr: u64, len: u64) {
    if let Some((lo, hi)) = mem::guest_range(addr, len) {
        cache().begin_commit(lo, hi);
    }
}

/// `BTCpuNotifyMemoryAlloc(after = 1)` for that commit (also on failure).
pub fn end_commit(addr: u64, len: u64, ok: bool, prot: u32) {
    if let Some((lo, hi)) = mem::guest_range(addr, len) {
        let c = cache();
        if ok && writable(prot) {
            pdata_writable(lo, hi);
        }
        if ok && breaks_ro(prot) {
            c.invalidate_readonly_hints(lo, hi);
        }
        c.end_commit(lo, hi, ok, mem::writable_non_guard(prot), false);
    }
}

pub fn flush_icache(addr: u64, len: u64) {
    if addr == 0 && len == 0 {
        flush_all();
    } else if let Some((lo, hi)) = mem::guest_range(addr, len) {
        // Another process may have written these bytes (no protect, no
        // fault): stale frame proofs go here, `.rdata` ones in the cache.
        pdata_writable(lo, hi);
        cache().flush_icache_range(lo, hi);
    }
}

pub fn flush_all() {
    let p = this_thread();
    let st = if p.is_null() {
        None
    } else {
        // SAFETY: this thread's registered state.
        Some(unsafe { &mut *(*p).thread.state as *mut CpuState })
    };
    // SAFETY: `st` is the calling thread's registered state, or None.
    unsafe { cache().flush_state(st) };
}

fn revoke_wrap_guard_now(addr: u64, len: u64) {
    let p = this_thread();
    let st = if p.is_null() {
        None
    } else {
        // SAFETY: this thread's registered state.
        Some(unsafe { &mut *(*p).thread.state as *mut CpuState })
    };
    cache().revoke_wrap_guard(st);
    if WRAP_GUARD_ACTIVE.swap(0, AcqRel) != 0 {
        line("armor: wrap_guard revoked at ")
            .x(addr)
            .s(" len=")
            .x(len)
            .out();
    }
}

/// If a guest allocation, free, protection change, or section mapping overlaps
/// an active 32-bit wrap-guard window (`[0, WRAP_GUARD)`,
/// `[4 GiB − WRAP_GUARD, 4 GiB)`, or `[4 GiB, 4 GiB + WRAP_GUARD)` in `Full`
/// mode), permanently revoke `wrap_guard` / `wrap_guard_ends` and flush the
/// code cache before any wrapped translation can execute against it.
///
/// `is_free` is `true` only for `BTCpuNotifyMemoryFree`, where freeing
/// `[0, WRAP_GUARD)` leaves the null-guard window unmapped and does not break
/// the wrap-guard invariant.
pub fn check_wrap_guard_overlap(addr: u64, len: u64, is_free: bool) {
    let mode = WRAP_GUARD_ACTIVE.load(Relaxed);
    if mem::wrap_guard_overlap_revokes(mode, addr, len, is_free) {
        revoke_wrap_guard_now(addr, len);
    }
}

/// `NtAllocateVirtualMemory` variant of [`check_wrap_guard_overlap`]: skips
/// `PAGE_NOACCESS` (non-`PAGE_GUARD`) and pure `MEM_RESERVE`.
pub fn check_wrap_guard_alloc(addr: u64, len: u64, ty: u32, prot: u32) {
    let mode = WRAP_GUARD_ACTIVE.load(Relaxed);
    if mem::wrap_guard_alloc_revokes(mode, addr, len, ty, prot) {
        revoke_wrap_guard_now(addr, len);
    }
}

/// `NtProtectVirtualMemory` variant of [`check_wrap_guard_overlap`]: skips
/// `PAGE_NOACCESS` (non-`PAGE_GUARD`), and skips the pre-syscall revoke for
/// requests wholly inside `[0, WRAP_GUARD)` when `[0, WRAP_GUARD)` is `MEM_FREE`.
pub fn check_wrap_guard_protect(addr: u64, len: u64, prot: u32, after: bool) {
    let mode = WRAP_GUARD_ACTIVE.load(Relaxed);
    if mode == 0 || mem::prot_inaccessible(prot) {
        return;
    }
    let g = armor_core::WRAP_GUARD;
    let end = addr.saturating_add(len.max(1));
    let lo_free = !after
        && addr < g
        && end <= g
        && host::query_raw(0).is_some_and(|m| m.state == mem::MEM_FREE && m.region_size >= g);
    if mem::wrap_guard_protect_revokes(mode, addr, len, prot, after, lo_free) {
        revoke_wrap_guard_now(addr, len);
    }
}

/// The extent of the view mapped at `base` (every region of its allocation).
pub fn view_extent(base: u64) -> u64 {
    let Some(first) = query_raw(base) else {
        return 0;
    };
    let mut end = first.base + first.region_size;
    while let Some(m) = query_raw(end) {
        if m.allocation_base != first.allocation_base || m.region_size == 0 {
            break;
        }
        end = m.base + m.region_size;
    }
    end - base
}

pub fn set_exec_flags(f: u32) {
    EXEC_FLAGS.store(f, Relaxed);
}

// ---- i386 frame-escape proofs (`armor_pdata::i386`) ----
//
// Lock discipline: `PDATA32` is a leaf spinlock. Nothing under it calls a
// syscall, allocates, frees, or analyses: vectors are sized outside the lock
// (and grown by swapping in a bigger one built outside), evicted state is
// moved out and dropped after unlocking. Wine runs the memory notifications
// that touch it while holding its own `virtual_mutex`.

use alloc::sync::Arc;
use alloc::vec::Vec;
use armor_core::policy::AddrRange;
use armor_pdata::i386 as fp32;
use armor_runtime::sync::SpinLock;
use core::sync::atomic::AtomicU64;

/// `ARMOR_PDATA=0` (or `ARMOR_TSO=strict`) turns the proofs off.
static PDATA_ON: AtomicBool = AtomicBool::new(false);
/// `ARMOR_PDATA=whole`: the whole-frame escape model.
static PDATA_WHOLE: AtomicBool = AtomicBool::new(false);
/// queries, cache hits, functions analysed, indexes built, index rejects.
static PD_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const PD_MODS: usize = 1024;
/// Indexed lazily on first use; 32-bit images rarely come close.
const PD_MAX_IMAGE: u64 = 256 << 20;
/// Analysed functions kept per module (armor-arm64ec's cap); past it new
/// results are still returned, just not remembered.
const PD_MAX_ANALYZED: usize = 32_768;
/// Resets (exec made writable) before a module is given up.
const PD_MAX_RESETS: u8 = 8;
/// Max simultaneous LRU victims evicted in a single install under `PDATA32`.
const PD_MAX_EVICT_BATCH: usize = 32;

static PD_LRU_CLOCK: AtomicU64 = AtomicU64::new(1);

/// Exact-fit `(frame_ranges, frame_derived_ranges)` of one proven function.
type PdRanges = Arc<(Box<[AddrRange]>, Box<[AddrRange]>)>;
/// `(entry_rva, end_rva, ranges)`; `None` = analysed, nothing proven (most
/// functions): no heap allocation, no `Arc` traffic on a hit.
type PdAnalyzed = (u32, u32, Option<PdRanges>);
/// State moved out of a reset module, dropped after unlocking.
type PdEvicted = (
    Vec<PdAnalyzed>,
    Vec<u32>,
    Vec<u32>,
    Box<[(u32, u32)]>,
    Box<[u32]>,
    Option<Arc<fp32::Index>>,
);

enum PdState {
    /// Mapped; the index is built on the first query (after relocation).
    Pending,
    Built(Arc<fp32::Index>),
    /// Index evicted under [`engine::PDATA_INDEX_BUDGET_BYTES`] LRU budget;
    /// `analyzed`, `failed`, `verified`, `exec`, and `roots` remain cached.
    Cold,
    Dead,
}

struct PdMod {
    base: u64,
    end: u64,
    stamp: u32,
    entry: u32,
    /// Bumped on every reset: in-flight builds/analyses of an older epoch are discarded.
    epoch: u32,
    resets: u8,
    /// Monotonic touch tick for [`engine::PDATA_INDEX_BUDGET_BYTES`] LRU eviction.
    last_use: u64,
    /// Allocated bytes of the currently resident `Built(Arc<fp32::Index>)` (`0` otherwise).
    index_bytes: usize,
    state: PdState,
    /// Executable RVA ranges copied once when first built so `pdata_writable`
    /// stays exact even while `state` is [`PdState::Cold`].
    exec: Box<[(u32, u32)]>,
    /// Sorted root anchor RVAs preserved while [`PdState::Cold`] so no-candidate
    /// queries skip rebuilding the full DLL index.
    roots: Box<[u32]>,
    /// Completed analyses, sorted by entry.
    analyzed: Vec<PdAnalyzed>,
    /// Anchors whose `analyze_fn` bailed (sorted RVAs), so we never re-analyze them.
    failed: Vec<u32>,
    /// Verified anchors from analysed functions' direct calls (sorted RVAs).
    verified: Vec<u32>,
}

static PDATA32: SpinLock<Vec<PdMod>> = SpinLock::new(Vec::new());

fn pd_stat(k: usize) {
    PD_STATS[k].fetch_add(1, Relaxed);
}

/// Called once from `process_init` (before any module registers).
fn pdata_init(on: bool, whole: bool) {
    let v = Vec::with_capacity(PD_MODS);
    let old = core::mem::replace(&mut *PDATA32.lock_with(|| {}), v);
    drop(old);
    PDATA_WHOLE.store(whole, Release);
    PDATA_ON.store(on, Release);
}

/// `(SizeOfImage, TimeDateStamp, AddressOfEntryPoint)` of a mapped i386 PE32 at `base`.
fn pe32_meta(base: u64) -> Option<(u64, u32, u32)> {
    let mut h = [0u8; 0x40];
    if !read_pe_bytes(base, &mut h) || &h[..2] != b"MZ" {
        return None;
    }
    let pe = u32::from_le_bytes([h[0x3c], h[0x3d], h[0x3e], h[0x3f]]) as u64;
    let mut nt = [0u8; 24 + 60];
    if pe > 0x1000 || !read_pe_bytes(base + pe, &mut nt) {
        return None;
    }
    let ok = &nt[..4] == b"PE\0\0"
        && u16::from_le_bytes([nt[4], nt[5]]) == 0x014c
        && u16::from_le_bytes([nt[24], nt[25]]) == 0x010b;
    let stamp = u32::from_le_bytes([nt[8], nt[9], nt[10], nt[11]]);
    let entry = u32::from_le_bytes([nt[24 + 16], nt[24 + 17], nt[24 + 18], nt[24 + 19]]);
    let size = u32::from_le_bytes([nt[24 + 56], nt[24 + 57], nt[24 + 58], nt[24 + 59]]) as u64;
    (ok && size > 0 && size <= PD_MAX_IMAGE && base + size <= mem::LIMIT_4G)
        .then_some((size, stamp, entry))
}

/// Track a mapped i386 module (index built lazily). Re-registering the same
/// image at the same address is a no-op so its built index and cache survive.
fn pdata_register(base: u64) {
    if !PDATA_ON.load(Acquire) {
        return;
    }
    let Some((size, stamp, entry)) = pe32_meta(base) else {
        return;
    };
    let end = base + size;
    let mut evicted: Vec<PdMod> = Vec::with_capacity(4);
    {
        let mut reg = PDATA32.lock_with(|| {});
        if reg
            .iter()
            .any(|m| m.base == base && m.end == end && m.stamp == stamp && m.entry == entry)
        {
            return;
        }
        let mut i = 0;
        while i < reg.len() {
            if reg[i].end > base && reg[i].base < end && evicted.len() < evicted.capacity() {
                evicted.push(reg.swap_remove(i));
            } else {
                i += 1;
            }
        }
        if reg.len() < reg.capacity() && !reg.iter().any(|m| m.end > base && m.base < end) {
            reg.push(PdMod {
                base,
                end,
                stamp,
                entry,
                epoch: 0,
                resets: 0,
                last_use: 0,
                index_bytes: 0,
                state: PdState::Pending,
                exec: Box::new([]),
                roots: Box::new([]),
                analyzed: Vec::new(),
                failed: Vec::new(),
                verified: Vec::new(),
            });
        }
    }
    drop(evicted);
}

/// Drop every module overlapping `[lo, hi)`.
fn pdata_drop(lo: u64, hi: u64) {
    let mut evicted: Vec<PdMod> = Vec::with_capacity(8);
    loop {
        let more = {
            let mut reg = PDATA32.lock_with(|| {});
            let mut i = 0;
            while i < reg.len() && evicted.len() < evicted.capacity() {
                if reg[i].end > lo && reg[i].base < hi {
                    evicted.push(reg.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            reg.iter().any(|m| m.end > lo && m.base < hi)
        };
        evicted.clear();
        if !more {
            break;
        }
    }
}

/// `[lo, hi)` is about to become writable: reset modules whose code it touches.
fn pdata_writable(lo: u64, hi: u64) {
    let mut old: Vec<PdEvicted> = Vec::with_capacity(8);
    loop {
        let more = {
            let mut reg = PDATA32.lock_with(|| {});
            let mut more = false;
            for m in reg.iter_mut() {
                if m.end <= lo || m.base >= hi {
                    continue;
                }
                let hits_code = match &m.state {
                    PdState::Built(ix) => ix
                        .exec
                        .iter()
                        .any(|&(a, b)| lo < m.base + b as u64 && hi > m.base + a as u64),
                    PdState::Cold => m
                        .exec
                        .iter()
                        .any(|&(a, b)| lo < m.base + b as u64 && hi > m.base + a as u64),
                    PdState::Pending => true,
                    PdState::Dead => false,
                };
                if !hits_code {
                    continue;
                }
                if old.len() == old.capacity() {
                    more = true;
                    break;
                }
                m.epoch = m.epoch.wrapping_add(1);
                m.index_bytes = 0;
                let prev = core::mem::replace(&mut m.state, PdState::Pending);
                match prev {
                    PdState::Built(ix) => {
                        m.resets = m.resets.saturating_add(1);
                        if m.resets >= PD_MAX_RESETS {
                            m.state = PdState::Dead;
                        }
                        old.push((
                            core::mem::take(&mut m.analyzed),
                            core::mem::take(&mut m.failed),
                            core::mem::take(&mut m.verified),
                            core::mem::replace(&mut m.exec, Box::new([])),
                            core::mem::replace(&mut m.roots, Box::new([])),
                            Some(ix),
                        ));
                    }
                    PdState::Cold => {
                        m.resets = m.resets.saturating_add(1);
                        if m.resets >= PD_MAX_RESETS {
                            m.state = PdState::Dead;
                        }
                        old.push((
                            core::mem::take(&mut m.analyzed),
                            core::mem::take(&mut m.failed),
                            core::mem::take(&mut m.verified),
                            core::mem::replace(&mut m.exec, Box::new([])),
                            core::mem::replace(&mut m.roots, Box::new([])),
                            None,
                        ));
                    }
                    PdState::Pending | PdState::Dead => {}
                }
            }
            more
        };
        old.clear();
        if !more {
            break;
        }
    }
}

/// Every page of `[a, b)` committed, non-guard and in `ok` protections.
fn pages_ok(a: u64, b: u64, ok: &[u32]) -> bool {
    let mut cur = a;
    while cur < b {
        let Some(m) = query_cached(cur) else {
            return false;
        };
        if m.state != mem::MEM_COMMIT
            || m.protect & mem::PAGE_GUARD != 0
            || !ok.contains(&(m.protect & 0xff))
        {
            return false;
        }
        let next = m.base.saturating_add(m.size);
        if next <= cur {
            return false;
        }
        cur = next;
    }
    true
}

const READABLE: &[u32] = &[
    mem::PAGE_READONLY,
    mem::PAGE_READWRITE,
    mem::PAGE_WRITECOPY,
    mem::PAGE_EXECUTE_READ,
    mem::PAGE_EXECUTE_READWRITE,
    mem::PAGE_EXECUTE_WRITECOPY,
];
const IMMUTABLE_CODE: &[u32] = &[mem::PAGE_READONLY, mem::PAGE_EXECUTE_READ];

/// Build a module's index outside the lock: the whole image must be
/// readable and every executable section read-only. `Err(true)`: retry
/// later (protections), `Err(false)`: never indexable.
fn pdata_build(base: u64, end: u64) -> Result<fp32::Index, bool> {
    if !pages_ok(base, end, READABLE) {
        return Err(true);
    }
    // SAFETY: every page of `[base, end)` was just checked committed, readable
    // and non-guard; unmap/free/make-writable notifications evict the module.
    let img = unsafe { core::slice::from_raw_parts(base as *const u8, (end - base) as usize) };
    let ix = fp32::Index::parse(base, img).ok_or(false)?;
    if ix
        .exec
        .iter()
        .all(|&(a, b)| pages_ok(base + a as u64, base + b as u64, IMMUTABLE_CODE))
    {
        Ok(ix)
    } else {
        Err(true)
    }
}

fn pick_cands(
    roots: &[u32],
    verified: &[u32],
    analyzed: &[PdAnalyzed],
    failed: &[u32],
    rva: u32,
) -> ([u32; 4], usize) {
    engine::pick_pdata_cands(roots, verified, analyzed, |a| a.0, failed, rva)
}

/// [`armor_runtime::Host::pdata_hints`] for 32-bit guests.
pub fn pdata_hints(pc: u64) -> Option<(Vec<AddrRange>, Vec<AddrRange>)> {
    if !PDATA_ON.load(Acquire) || pc >= mem::LIMIT_4G {
        return None;
    }
    pd_stat(0);
    // 1. Look up the module, the per-function cache and unanalyzed candidate anchors.
    let mut cands = [0u32; 4];
    let mut n_cands = 0usize;
    let (base, end, epoch, rva, ix) = {
        let mut reg = PDATA32.lock_with(|| {});
        let m = reg.iter_mut().find(|m| pc >= m.base && pc < m.end)?;
        let rva = (pc - m.base) as u32;
        let ix = match &m.state {
            PdState::Dead => return None,
            PdState::Pending => None,
            PdState::Cold => {
                // Fast O(log N) cache hit without rebuilding the evicted index.
                let k = m.analyzed.partition_point(|e| e.0 <= rva);
                if k > 0 && rva < m.analyzed[k - 1].1 {
                    let hit = m.analyzed[k - 1].2.as_ref().map(Arc::clone);
                    drop(reg);
                    pd_stat(1);
                    return hit.map(|h| (h.0.to_vec(), h.1.to_vec()));
                }
                // Preserved `roots` let us skip a full DLL rebuild whenever every
                // nearby anchor was already analyzed or bailed.
                if !engine::pdata_cold_needs_rebuild(
                    &m.roots,
                    &m.verified,
                    &m.analyzed,
                    |a| a.0,
                    &m.failed,
                    rva,
                ) {
                    return None;
                }
                None
            }
            PdState::Built(ix) => {
                let tick = PD_LRU_CLOCK.fetch_add(1, Relaxed);
                let k = m.analyzed.partition_point(|e| e.0 <= rva);
                if k > 0 && rva < m.analyzed[k - 1].1 {
                    let hit = m.analyzed[k - 1].2.as_ref().map(Arc::clone);
                    m.last_use = tick;
                    drop(reg);
                    pd_stat(1);
                    return hit.map(|h| (h.0.to_vec(), h.1.to_vec()));
                }
                let (c, n) = pick_cands(&ix.roots, &m.verified, &m.analyzed, &m.failed, rva);
                m.last_use = tick;
                if n == 0 {
                    // Every nearby anchor was already analyzed (or bailed) and did not cover `rva`.
                    return None;
                }
                cands = c;
                n_cands = n;
                Some(Arc::clone(ix))
            }
        };
        (m.base, m.end, m.epoch, rva, ix)
    };
    // 2. Build the index on first use (or lazily rebuild after LRU eviction),
    //    evicting least-recently-used built indexes outside the lock only when
    //    total resident bytes exceed `engine::PDATA_INDEX_BUDGET_BYTES`.
    let ix = match ix {
        Some(ix) => ix,
        None => {
            let built = pdata_build(base, end).map(|ix| {
                let ix_bytes = ix.heap_bytes();
                let exec_copy: Box<[(u32, u32)]> = ix.exec.as_slice().into();
                let roots_copy: Box<[u32]> = ix.roots.as_slice().into();
                (Arc::new(ix), ix_bytes, exec_copy, roots_copy)
            });
            pd_stat(if built.is_ok() { 3 } else { 4 });
            let mut keep = None;
            let mut evicted_ix: Vec<Arc<fp32::Index>> = Vec::with_capacity(PD_MAX_EVICT_BATCH);
            let mut old_exec: Option<Box<[(u32, u32)]>> = None;
            let mut old_roots: Option<Box<[u32]>> = None;
            let mut built_opt = match built {
                Ok(v) => Ok(Some(v)),
                Err(e) => Err(e),
            };
            {
                let mut reg = PDATA32.lock_with(|| {});
                if let Some(pos) = reg.iter().position(|m| m.base == base && m.epoch == epoch)
                    && matches!(reg[pos].state, PdState::Pending | PdState::Cold)
                {
                    match &mut built_opt {
                        Ok(tuple) => {
                            let (ix, ix_bytes, exec_copy, roots_copy) =
                                tuple.take().expect("just built");
                            // Enforce total byte budget (`16 MiB`) with zero alloc/drop under lock.
                            let mut victims = [0usize; PD_MAX_EVICT_BATCH];
                            let nv = engine::select_pdata_evictions(
                                &reg,
                                pos,
                                ix_bytes,
                                engine::PDATA_INDEX_BUDGET_BYTES,
                                |m| {
                                    matches!(m.state, PdState::Built(_))
                                        .then_some((m.index_bytes, m.last_use))
                                },
                                &mut victims,
                            );
                            for &vpos in &victims[..nv] {
                                if evicted_ix.len() < evicted_ix.capacity()
                                    && let PdState::Built(old_ix) =
                                        core::mem::replace(&mut reg[vpos].state, PdState::Cold)
                                {
                                    reg[vpos].index_bytes = 0;
                                    evicted_ix.push(old_ix);
                                }
                            }
                            let m = &mut reg[pos];
                            m.last_use = PD_LRU_CLOCK.fetch_add(1, Relaxed);
                            m.index_bytes = ix_bytes;
                            let prev_exec = core::mem::replace(&mut m.exec, exec_copy);
                            if !prev_exec.is_empty() {
                                old_exec = Some(prev_exec);
                            }
                            let prev_roots = core::mem::replace(&mut m.roots, roots_copy);
                            if !prev_roots.is_empty() {
                                old_roots = Some(prev_roots);
                            }
                            let (c, n) =
                                pick_cands(&ix.roots, &m.verified, &m.analyzed, &m.failed, rva);
                            cands = c;
                            n_cands = n;
                            keep = Some(Arc::clone(&ix));
                            m.state = PdState::Built(ix);
                        }
                        // Protections not final yet (relocation): retry a few times.
                        Err(true) => {
                            let m = &mut reg[pos];
                            m.resets = m.resets.saturating_add(1);
                            if m.resets >= PD_MAX_RESETS {
                                m.state = PdState::Dead;
                            }
                        }
                        Err(false) => reg[pos].state = PdState::Dead,
                    }
                }
            }
            drop(evicted_ix);
            drop(old_exec);
            drop(old_roots);
            drop(built_opt);
            let ix = keep?;
            if n_cands == 0 {
                return None;
            }
            ix
        }
    };
    // 3. Analyse unanalyzed candidate anchors (no lock). `pdata_build` checked
    // readability; unmap, free and make-writable bump the epoch.
    if !query_cached(pc)
        .is_some_and(|m| m.state == mem::MEM_COMMIT && m.protect & mem::PAGE_GUARD == 0)
    {
        return None;
    }
    // SAFETY: as in `pdata_build`; the module was readable when indexed and
    // every unmap/free/protect that could change that evicts or resets it.
    let img = unsafe { core::slice::from_raw_parts(base as *const u8, (end - base) as usize) };
    let cfg = armor_pdata::Config {
        max_insts: 2_048,
        ..if PDATA_WHOLE.load(Acquire) {
            armor_pdata::Config::WHOLE_FRAME
        } else {
            armor_pdata::Config::default()
        }
    };
    let mut new_analyzed: Vec<PdAnalyzed> = Vec::new();
    let mut new_failed: Vec<u32> = Vec::new();
    let mut calls: Vec<u32> = Vec::new();
    let mut out = None;
    for &e in &cands[..n_cands] {
        let r = fp32::analyze_fn(&ix, img, e, Some(rva), &cfg);
        pd_stat(2);
        if matches!(r.status, fp32::Status::Bailed(_)) {
            new_failed.push(e);
            continue;
        }
        let (fr, fd) = r.ranges(base);
        let proven = !fr.is_empty() || !fd.is_empty();
        if r.has_pc && proven {
            out = Some((fr.clone(), fd.clone()));
        }
        let ranges = proven.then(|| Arc::new((fr.into_boxed_slice(), fd.into_boxed_slice())));
        new_analyzed.push((r.entry, r.end, ranges));
        calls.extend_from_slice(&r.calls);
        // Stop once we either covered `rva` or proved a valid non-overlapping
        // function ending strictly before `rva` (no earlier function can span over it).
        if r.has_pc || r.end <= rva {
            break;
        }
    }
    if new_analyzed.is_empty() && new_failed.is_empty() {
        return None;
    }
    calls.sort_unstable();
    calls.dedup();
    // 4. Publish all analyzed and failed anchors so none are ever re-analyzed.
    enum Need {
        Done,
        Swapped,
        Grow(usize, usize, usize),
    }
    let mut spare_a: Vec<PdAnalyzed> = Vec::new();
    let mut spare_f: Vec<u32> = Vec::new();
    let mut spare_v: Vec<u32> = Vec::new();
    for _ in 0..3 {
        let need = {
            let mut reg = PDATA32.lock_with(|| {});
            let m = reg
                .iter_mut()
                .find(|m| m.base == base && m.epoch == epoch)?;
            if !matches!(m.state, PdState::Built(_) | PdState::Cold) {
                return None;
            }
            // A full module keeps what it has; the results still go back.
            let fresh_a = if m.analyzed.len() >= PD_MAX_ANALYZED {
                0
            } else {
                new_analyzed
                    .iter()
                    .filter(|(e, _, _)| m.analyzed.binary_search_by_key(e, |a| a.0).is_err())
                    .count()
            };
            let fresh_f = new_failed
                .iter()
                .filter(|e| m.failed.binary_search(e).is_err())
                .count();
            let fresh_v = calls
                .iter()
                .filter(|c| m.verified.binary_search(c).is_err())
                .count();
            if m.analyzed.len() + fresh_a <= m.analyzed.capacity()
                && m.failed.len() + fresh_f <= m.failed.capacity()
                && m.verified.len() + fresh_v <= m.verified.capacity()
            {
                for (entry, end, ranges) in new_analyzed.iter_mut() {
                    if fresh_a == 0 {
                        break;
                    }
                    let k = m.analyzed.partition_point(|e| e.0 < *entry);
                    if m.analyzed.get(k).is_none_or(|e| e.0 != *entry) {
                        // Moved, not cloned: `new_analyzed` drops after unlocking.
                        m.analyzed.insert(k, (*entry, *end, ranges.take()));
                    }
                }
                for &e in &new_failed {
                    if let Err(k) = m.failed.binary_search(&e) {
                        m.failed.insert(k, e);
                    }
                }
                for &c in &calls {
                    if let Err(k) = m.verified.binary_search(&c) {
                        m.verified.insert(k, c);
                    }
                }
                Need::Done
            } else if spare_a.capacity() >= m.analyzed.len() + fresh_a
                && spare_f.capacity() >= m.failed.len() + fresh_f
                && spare_v.capacity() >= m.verified.len() + fresh_v
            {
                // Swap in the bigger vectors built outside the lock.
                spare_a.append(&mut m.analyzed);
                spare_f.append(&mut m.failed);
                spare_v.append(&mut m.verified);
                core::mem::swap(&mut m.analyzed, &mut spare_a);
                core::mem::swap(&mut m.failed, &mut spare_f);
                core::mem::swap(&mut m.verified, &mut spare_v);
                Need::Swapped
            } else {
                Need::Grow(
                    m.analyzed.len() + fresh_a,
                    m.failed.len() + fresh_f,
                    m.verified.len() + fresh_v,
                )
            }
        };
        match need {
            Need::Done => return out,
            Need::Swapped => {
                spare_a = Vec::new();
                spare_f = Vec::new();
                spare_v = Vec::new();
            }
            Need::Grow(ca, cf, cv) => {
                spare_a = Vec::with_capacity((ca * 2).max(64));
                spare_f = Vec::with_capacity((cf * 2).max(64));
                spare_v = Vec::with_capacity((cv * 2).max(64));
            }
        }
    }
    out
}

fn pdata_stats() -> [u64; 5] {
    core::array::from_fn(|k| PD_STATS[k].load(Relaxed))
}
