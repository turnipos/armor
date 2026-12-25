//! Armor as Wine's x64 emulator (spec §2.1, §5.7): `BeginSimulation`, the
//! three dispatch entries Wine copies into every module, `ThreadInit`, and
//! the dispatch loop that runs on the emulator stack.
//!
//! Interface facts (Wine and the ARM64EC ABI, as FEX relies on them in
//! `Source/Windows/ARM64EC/Module.S:6-97`):
//! - `TEB+0x1788` is the CPU area (`CHPE_V2_CPU_AREA_INFO`); `PEB+0x368` is
//!   the EC code bitmap, one bit per 4 KiB page.
//! - An EC function that x64 code may call has its entry thunk offset in the
//!   4 bytes before it. A return into EC code lands right after the exit
//!   thunk's `blr x16` (`0xd63f0200`).
//! - Entry thunks expect the target in x9, the x64 return address in lr
//!   (popped off the x64 stack unless that would misalign SP) and x4 = RSP
//!   after that pop, for stack arguments.

use super::{HANDLE, NTSTATUS, PVOID, STATUS_SUCCESS, line, teb, tid};
use crate::armor::{WineHost, current_process, virt_alloc};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use armor_arm64ec_pure::access::{
    check_access_with, is_exec_prot, is_readable_prot, is_writable_prot, should_retry_split,
    try_emulate_native_unaligned,
};
use armor_arm64ec_pure::context::{
    ARM_CTX_SIZE, ARM_FPSR, ARM_PC, ARM_SP, ARM_V0, ARM_X0, ASM_HOMES, ArmContext, CTX_EFLAGS,
    CTX_FLAGS, CTX_GPR, CTX_RIP, EXCEPTION_EXECUTE_FAULT, KiFrame, STATUS_DATATYPE_MISALIGNMENT,
    STATUS_EMULATION_SYSCALL, STATUS_GUARD_PAGE_VIOLATION, STATUS_STACK_OVERFLOW,
    WINE_EXC_FRAME_SIZE, WINE_EXC_REC_OFF, context_defaults, decode_simd_fp_exception,
    fold_fpsr_to_mxcsr, is_doorbell_retryable_exception, is_ec_code_raw_bounded,
    is_emulator_stack_fault, is_translated_fault_code, load_context as load_context_pure,
    pack_arm_context, pack_fault_meta, prepare_live_fpsr_entry, unpack_fault_meta,
    validate_outer_jit_av_frame,
};
use armor_arm64ec_pure::cpu::{feature_present_for, processor_feature_bits};
use armor_arm64ec_pure::pdata::{
    MAX_PDATA_ANALYZED_PER_MOD, MAX_PDATA_ENTRIES, PD_MAX_DISCOVER, PD_MODS, PdBuilt, PdLookup,
    PdState, PdataModule, PdataRanges, RegisterNeed, bytes_changed_is_harmful,
    collect_readable_spans_with, drop_step, lookup_module, pe64_meta_with, protect_is_harmful,
    publish_module, register_step, span_contains, touch_step,
};
use armor_arm64ec_pure::vm_cache::ThreadVmCache;
use armor_core::backend::HOMES;
use armor_core::state::{self, CpuState, Reason};
use armor_core::{MXCSR_ALL_MASKED, mxcsr_masks_of};
use armor_runtime::flags::{ec_fp_env, load_flags, mxcsr_from_ec};
use armor_runtime::rt::{
    OFF_FP_ARMED, W_ACK_EPOCH, W_ENTERED_EPOCH, W_FAULT_ADDR, W_GLUE_POLL, W_IN_SIM, W_INEXACT,
    W_ISB_SEQ, W_L1, W_POLL, W_RAS_EPOCH, W_RAS_SP, W_XPWL, off,
};
use armor_runtime::sync::SpinLock;
use armor_runtime::thread::L1_SET_MASK_BYTES;
use armor_runtime::unaligned::decode;
use armor_runtime::{BarrierMode, Cache, Config, Stop, Thread};
use core::arch::{asm, global_asm};
use core::ffi::c_void;
use core::mem::offset_of;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

const STATUS_NO_MEMORY: NTSTATUS = 0xC000_0017_u32 as i32;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const MEM_COMMIT: u32 = 0x1000;
const PAGE_GUARD: u32 = 0x100;
/// 256 KiB emulator stack per thread (spec §3.1).
const EMU_STACK: usize = 0x40000;
/// Top 256 bytes of each thread's emulator stack hold the permanent `glue::save`
/// return frame used when `armor_ec_fast_enter` jumps straight into translated code.
const FAST_FRAME_OFF: usize = 256;

const _: () = {
    assert!(FAST_FRAME_OFF >= armor_runtime::glue::FRAME_BYTES);
};

/// Per-thread Wine emulator state stored at `CpuArea.emulator_data[1]`.
/// `thread` MUST remain at offset 0.
#[repr(C)]
struct WineThread {
    thread: Thread,
    c_begin: u64,
    c_exit: u64,
    c_dispatch: u64,
    c_ret: u64,
    /// RFLAGS bits the ARM64 context of an exit drops (DF, PF, AF, AC/ID/NT).
    parked: armor_runtime::flags::ParkedFlags,
    /// Recent AMD64 `CONTEXT` pointers passed to `ResetToConsistentState`, so
    /// VEH edits to `AF` (`0x10`) and non-CPSR flags survive Wine's
    /// `NtSetContextThread` `cpsr_user_mask` truncation.
    exc_ctxs: armor_runtime::flags::ExceptionContexts,
    /// 4-entry generation-checked front-cache for `syscall::query` (lock-free).
    vm_cache: ThreadVmCache,
}

/// Pointer to this thread's private `ThreadVmCache`, or `None` before
/// `ThreadInit` / after `ThreadTerm`.
pub(crate) fn thread_vm_cache() -> Option<*mut ThreadVmCache> {
    let a = cpu_area();
    if a.is_null() {
        return None;
    }
    // SAFETY: this thread's CPU area; `emulator_data[1]` is null before
    // `ThreadInit` and after `ThreadTerm`, else points to our `WineThread`.
    let wt = unsafe { (*a).emulator_data[1] as *mut WineThread };
    if wt.is_null() {
        return None;
    }
    // SAFETY: `vm_cache` is exclusively accessed by this thread (never covered
    // by `&mut Thread` projections of `WineThread`).
    Some(unsafe { core::ptr::addr_of_mut!((*wt).vm_cache) })
}

static LIVE_THREADS: SpinLock<Vec<usize>> = SpinLock::new(Vec::new());
static RETIRED_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Sum of per-thread `[BeginSimulation, ExitToX64, DispatchJump, RetToEntryThunk]`
/// counters across live and terminated threads (zero cross-core contention on hot paths).
pub fn data_counts() -> [u64; 4] {
    let mut out = [
        RETIRED_COUNTS[0].load(Ordering::Relaxed),
        RETIRED_COUNTS[1].load(Ordering::Relaxed),
        RETIRED_COUNTS[2].load(Ordering::Relaxed),
        RETIRED_COUNTS[3].load(Ordering::Relaxed),
    ];
    let live = LIVE_THREADS.lock_with(|| {});
    for &p in live.iter() {
        // SAFETY: pointers in `LIVE_THREADS` stay allocated until removed in `thread_term`.
        unsafe {
            let wt = p as *const WineThread;
            out[0] += core::ptr::read_volatile(&(*wt).c_begin);
            out[1] += core::ptr::read_volatile(&(*wt).c_exit);
            out[2] += core::ptr::read_volatile(&(*wt).c_dispatch);
            out[3] += core::ptr::read_volatile(&(*wt).c_ret);
        }
    }
    out
}

/// Read-only-after-init hot dispatch globals packed into a single 64-byte
/// cache line for `armor_route`, `armor_ec_fast_enter`, `armor_ec_ret_fast`,
/// and `armor_ec_fast_exit`:
/// - `flags`: bit 0 = trace active, bit 1 = barrier fence mode, bit 2 = `!afp`
///   host (FPCR=0 matches SSE default).
/// - `has_reused_ptr`: `&Cache.shared.has_reused`.
/// - `pub_seq_ptr`: `&Cache.shared.pub_seq`.
/// - `ec_bitmap_va_limit`: exact VA upper bound (`<= 1 << 47`) for `PEB->EcCodeBitMap`.
#[repr(C, align(64))]
struct ArmorFastGlobals {
    flags: AtomicU32,
    _pad: u32,
    has_reused_ptr: AtomicUsize,
    pub_seq_ptr: AtomicUsize,
    ec_bitmap_va_limit: AtomicU64,
}

#[unsafe(no_mangle)]
static ARMOR_FAST: ArmorFastGlobals = ArmorFastGlobals {
    flags: AtomicU32::new(0),
    _pad: 0,
    has_reused_ptr: AtomicUsize::new(0),
    pub_seq_ptr: AtomicUsize::new(0),
    ec_bitmap_va_limit: AtomicU64::new(1u64 << 47),
};

/// 1024-entry write-once-until-ntdll-protect table mapping unpatched x64
/// `ntdll.dll` syscall stub RIPs to their native ARM64EC `#Nt*$hp_target`
/// entry points, consulted lock-free by `armor_ec_fast_exit`.
///
/// Cleared slots become `NTDLL_REDIR_TOMBSTONE` (never reused for another RIP)
/// so `ec_dst` of an occupied slot is strictly write-once and a lock-free
/// reader in `armor_ec_fast_exit` can never suffer an ABA overwrite.
const NTDLL_REDIR_CAP: usize = 1024;
const NTDLL_REDIR_TOMBSTONE: u64 = u64::MAX;
#[repr(C)]
struct NtdllRedirSlot {
    guest_rip: AtomicU64,
    ec_dst: AtomicU64,
}
impl NtdllRedirSlot {
    const EMPTY: Self = Self {
        guest_rip: AtomicU64::new(0),
        ec_dst: AtomicU64::new(0),
    };
}
#[unsafe(no_mangle)]
static ARMOR_NTDLL_REDIR: [NtdllRedirSlot; NTDLL_REDIR_CAP] =
    [NtdllRedirSlot::EMPTY; NTDLL_REDIR_CAP];
static NTDLL_REDIR_LOCK: SpinLock<()> = SpinLock::new(());

fn ntdll_redir_insert(rip: u64, dst: u64) -> bool {
    let _g = NTDLL_REDIR_LOCK.lock_with(|| {});
    let idx = ((rip >> 5) & (NTDLL_REDIR_CAP as u64 - 1)) as usize;
    let slot = &ARMOR_NTDLL_REDIR[idx];
    let cur = slot.guest_rip.load(Ordering::Relaxed);
    if cur == rip {
        return true;
    }
    // Re-activating a tombstoned slot with the exact same `ec_dst` is race-free
    // because any concurrent reader that matched the old `rip` still reads the
    // identical `ec_dst`.
    if cur != 0 && !(cur == NTDLL_REDIR_TOMBSTONE && slot.ec_dst.load(Ordering::Relaxed) == dst) {
        return false;
    }
    slot.ec_dst.store(dst, Ordering::Relaxed);
    slot.guest_rip.store(rip, Ordering::Release);
    true
}

fn ntdll_redir_clear() {
    let _g = NTDLL_REDIR_LOCK.lock_with(|| {});
    for slot in &ARMOR_NTDLL_REDIR {
        let cur = slot.guest_rip.load(Ordering::Relaxed);
        if cur != 0 && cur != NTDLL_REDIR_TOMBSTONE {
            slot.guest_rip
                .store(NTDLL_REDIR_TOMBSTONE, Ordering::Release);
        }
    }
}

fn ntdll_redir_clear_if_overlaps(lo: u64, hi: u64) {
    let nlo = crate::syscall::ntdll_base() as u64;
    let nhi = crate::syscall::ntdll_end() as u64;
    if nlo != 0 && lo < nhi && hi > nlo {
        let _g = NTDLL_REDIR_LOCK.lock_with(|| {});
        for slot in &ARMOR_NTDLL_REDIR {
            let cur = slot.guest_rip.load(Ordering::Relaxed);
            if cur != 0
                && cur != NTDLL_REDIR_TOMBSTONE
                && cur < hi
                && cur.saturating_add(24) > lo
            {
                slot.guest_rip
                    .store(NTDLL_REDIR_TOMBSTONE, Ordering::Release);
            }
        }
    }
}

/// `CHPE_V2_CPU_AREA_INFO` (Wine `include/winternl.h`).
#[repr(C)]
struct CpuArea {
    in_simulation: u8,
    in_syscall_callback: u8,
    _pad: [u8; 6],
    stack_base: u64,
    stack_limit: u64,
    context_amd64: *mut u8,
    suspend_doorbell: *mut u32,
    loading_module_modflag: u64,
    /// `[0]` = `CpuState`, `[1]` = `Thread`.
    emulator_data: [u64; 4],
    emulator_data_inline: u64,
}

const TEB_PEB: usize = 0x60;
const PEB_CHPE_INFO: usize = 0x338;
const PEB_EC_BITMAP: usize = 0x368;
const CHPE_WORK_LIST: usize = 0x10;
const WORK_LIST_HEAD: usize = 0x8;
const TEB_CPU_AREA: usize = 0x1788;

fn cpu_area() -> *mut CpuArea {
    // SAFETY: Wine sets TEB.ChpeV2CpuAreaInfo for every ARM64EC thread before ThreadInit.
    unsafe { *((teb() + TEB_CPU_AREA) as *const *mut CpuArea) }
}

/// Run `f` with `InSyscallCallback = 1` so Wine's `Nt*VirtualMemory` wrappers
/// inside Armor's private `RtlHeap` do not re-enter `NotifyMemory*` callbacks
/// (avoiding AB-BA and self-deadlocks with `CodeLock`/`PageLock`, I6/I11).
pub fn with_syscall_callback<R>(f: impl FnOnce() -> R) -> R {
    let a = cpu_area();
    if a.is_null() {
        return f();
    }
    // SAFETY: this thread's own CPU area.
    let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
    let r = f();
    // SAFETY: as above.
    unsafe { core::ptr::write_volatile(&mut (*a).in_syscall_callback, prev) };
    r
}

/// The EC bitmap bit for `rip`: native ARM64EC code.
pub fn is_ec_code(rip: u64) -> bool {
    let lim = ARMOR_FAST.ec_bitmap_va_limit.load(Ordering::Acquire);
    // SAFETY: TEB.Peb is always valid; `lim` bounds `[0, lim >> 15)` to mapped bitmap bytes.
    unsafe {
        let peb = *((teb() + TEB_PEB) as *const usize);
        if peb == 0 {
            return false;
        }
        let map = *((peb + PEB_EC_BITMAP) as *const *const u8);
        is_ec_code_raw_bounded(map, lim, rip)
    }
}

/// Probe `PEB->EcCodeBitMap` mapped extent once at `process_init` so 39-bit VA
/// hosts (16 MiB bitmap) never read past the mapped bitmap region, while
/// preserving exact non-power-of-two limits (e.g. `4 GiB - 4 KiB`) on 48-bit VA.
fn init_ec_bitmap_bounds() {
    // SAFETY: TEB.Peb is live during ProcessInit.
    let map = unsafe {
        let peb = *((teb() + TEB_PEB) as *const usize);
        if peb == 0 {
            0u64
        } else {
            *((peb + PEB_EC_BITMAP) as *const u64)
        }
    };
    if map == 0 {
        return;
    }
    let query_avail = match crate::syscall::query_uncached(map) {
        Some((base, size, state, _)) if state == MEM_COMMIT => {
            base.saturating_add(size).saturating_sub(map)
        }
        _ => 0,
    };
    let avail = crate::syscall::view_extent(map).max(query_avail);
    if avail == 0 {
        return;
    }
    let va_lim = avail.checked_shl(15).unwrap_or(1u64 << 47).min(1u64 << 47);
    // Sanity invariant: this native ARM64EC module's own code address must lie
    // below `va_lim`; never clamp below our own loaded VA range.
    let self_addr = init_ec_bitmap_bounds as *const () as usize as u64;
    if va_lim > self_addr {
        ARMOR_FAST
            .ec_bitmap_va_limit
            .store(va_lim, Ordering::Release);
    }
}

static CACHE: AtomicPtr<Cache<WineHost>> = AtomicPtr::new(core::ptr::null_mut());

/// Whether AVX/AVX2/FMA3/F16C/BMI1/BMI2 translation and `XSTATE_AVX` are enabled
/// (default `true`; `ARMOR_AVX=0` disables and falls back to SSE4.2 CPUID + `#UD`).
static AVX_ENABLED: AtomicBool = AtomicBool::new(true);

/// Whether lazy whole-function PE `.pdata` stack-escape proofs are enabled
/// (default `true` under `Policy::Proven`; `ARMOR_PDATA=0` disables).
static PDATA_ENABLED: AtomicBool = AtomicBool::new(true);

/// `ARMOR_PDATA=whole`: the whole-frame escape model (no flow-sensitive
/// escape, no save-slot proofs).
static PDATA_WHOLE: AtomicBool = AtomicBool::new(false);

/// Leaf lock: no syscalls, allocations or deallocations while held (Wine
/// sends memory notifications under its `virtual_mutex`).
static PDATA: SpinLock<Vec<PdataModule>> = SpinLock::new(Vec::new());

/// Recent `[lo, hi)` runs where `PEB->Ldr` had no image for a missed `pc`
/// (JIT heaps), so they are not walked again. Fixed array: no allocation.
static PD_NEG: SpinLock<([(u64, u64); 32], usize)> = SpinLock::new(([(0, 0); 32], 0));
static PD_DISCOVERED: AtomicU64 = AtomicU64::new(0);

/// Queries, cache hits, functions analysed, indexes built, build rejects,
/// resets, misses (no module), modules found via `PEB->Ldr`.
static PD_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const PD_Q: usize = 0;
const PD_C: usize = 1;
const PD_F: usize = 2;
const PD_I: usize = 3;
const PD_X: usize = 4;
const PD_R: usize = 5;
const PD_N: usize = 6;
const PD_L: usize = 7;

fn pd_stat(k: usize) {
    PD_STATS[k].fetch_add(1, Ordering::Relaxed);
}

/// `ARMOR_TRACE=N`: log the first N dispatcher entries and EC exits.
pub static TRACE: AtomicUsize = AtomicUsize::new(0);

pub fn trace(what: &str, a: u64, b: u64) {
    if TRACE.load(Ordering::Relaxed) == 0 {
        return;
    }
    if TRACE.fetch_sub(1, Ordering::Relaxed) > 0 {
        line("trace ").s(what).s(" ").x(a).s(" ").x(b).out();
    }
}

/// A page holding one x64 `ret` (not EC code): the return target an entry
/// thunk gets when the x64 return address must stay on the stack.
#[unsafe(no_mangle)]
static ARMOR_X64_RET: AtomicUsize = AtomicUsize::new(0);

/// 512-byte line formatter for `armor stats:` so long counter lines never clip
/// trailing fields (such as `pdata_hits=`) at `Buf`'s 256-byte cap.
struct WideBuf {
    b: [u8; 512],
    n: usize,
}

impl WideBuf {
    fn new(tag: &str) -> Self {
        let mut w = Self { b: [0; 512], n: 0 };
        w.s("armorshim[")
            .d(super::pid())
            .s(":")
            .d(tid())
            .s("] ")
            .s(tag);
        w
    }

    fn s(&mut self, s: &str) -> &mut Self {
        let k = s.len().min(self.b.len() - self.n);
        self.b[self.n..self.n + k].copy_from_slice(&s.as_bytes()[..k]);
        self.n += k;
        self
    }

    fn d(&mut self, mut v: u64) -> &mut Self {
        let mut t = [0u8; 20];
        let mut i = t.len();
        loop {
            i -= 1;
            t[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        let digits = &t[i..];
        let k = digits.len().min(self.b.len() - self.n);
        self.b[self.n..self.n + k].copy_from_slice(&digits[..k]);
        self.n += k;
        self
    }

    fn out(&mut self) {
        self.s("\n");
        super::log_bytes(&self.b[..self.n]);
    }
}

#[inline(never)]
pub fn dump_stats() {
    let p = CACHE.load(Ordering::Acquire);
    if p.is_null() {
        return;
    }
    // SAFETY: set once in process_init and never freed.
    let s = unsafe { &(*p).stats };
    let (pe_mods, ro_rng, meta_rng) = unsafe { (*p).hints_counts() };
    let r = |a: &core::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
    WideBuf::new("armor stats: compiles=")
        .d(r(&s.compiles))
        .s(" links=")
        .d(r(&s.links))
        .s(" ic_patched=")
        .d(r(&s.ic_patched))
        .s(" loops_compiled=")
        .d(r(&s.loops_compiled))
        .s(" unlinks=")
        .d(r(&s.unlinks))
        .s(" flushes=")
        .d(r(&s.flushes))
        .s(" smc_faults=")
        .d(r(&s.smc_faults))
        .s(" checked_pages=")
        .d(r(&s.checked_pages))
        .s(" checked_demotes=")
        .d(r(&s.checked_demotes))
        .s(" unaligned=")
        .d(r(&s.unaligned))
        .s(" l2_grows=")
        .d(r(&s.l2_grows))
        .s(" disk_loaded=")
        .d(r(&s.disk_loaded))
        .s(" disk_saved=")
        .d(r(&s.disk_saved))
        .s(" pe_mods=")
        .d(pe_mods as u64)
        .s(" ro_rng=")
        .d(ro_rng as u64)
        .s(" meta_rng=")
        .d(meta_rng as u64)
        .s(" pdata_hits=")
        .d(r(&s.pdata_hits))
        .out();
    WideBuf::new("armor smc: smc_faults=")
        .d(r(&s.smc_faults))
        .s(" smc_overwrite_faults=")
        .d(r(&s.smc_overwrite_faults))
        .s(" checked_pages=")
        .d(r(&s.checked_pages))
        .s(" checked_demotes=")
        .d(r(&s.checked_demotes))
        .s(" checked_dispatches=")
        .d(r(&s.checked_dispatches))
        .s(" checked_mismatches=")
        .d(r(&s.checked_mismatches))
        .s(" checked_inline=")
        .d(r(&s.checked_inline))
        .s(" unaligned=")
        .d(r(&s.unaligned))
        .out();
    let pd = |k: usize| PD_STATS[k].load(Ordering::Relaxed);
    WideBuf::new("armor pdata: pdata_hits=")
        .d(r(&s.pdata_hits))
        .s(" pdq=")
        .d(pd(PD_Q))
        .s(" pdc=")
        .d(pd(PD_C))
        .s(" pdf=")
        .d(pd(PD_F))
        .s(" pdi=")
        .d(pd(PD_I))
        .s(" pdx=")
        .d(pd(PD_X))
        .s(" pdr=")
        .d(pd(PD_R))
        .s(" pdn=")
        .d(pd(PD_N))
        .s(" pdl=")
        .d(pd(PD_L))
        .out();
}

/// `MEMORY_BASIC_INFORMATION`.
#[repr(C)]
#[derive(Default)]
struct Mbi {
    base: u64,
    alloc: u64,
    alloc_protect: u32,
    partition: u16,
    size: u64,
    state: u32,
    protect: u32,
    ty: u32,
}

/// `ARMOR_SAMPLE_RIP`: the memory region holding `addr`.
fn sample_region(addr: u64) -> Option<armor_runtime::sampler::Region> {
    let mut m = Mbi::default();
    // SAFETY: out-buffer is a local of the right size.
    let st = unsafe {
        NtQueryVirtualMemory(
            current_process(),
            addr as PVOID,
            0,
            (&mut m as *mut Mbi).cast(),
            core::mem::size_of::<Mbi>(),
            core::ptr::null_mut(),
        )
    };
    (st >= 0).then(|| armor_runtime::sampler::Region {
        start: m.base,
        end: m.base.saturating_add(m.size),
        alloc: m.alloc,
    })
}

/// `ARMOR_SAMPLE_RIP`: the file name mapped at `base`
/// (`MemoryMappedFilenameInformation`), `None` for memory without one.
fn mapped_name(base: u64) -> Option<alloc::string::String> {
    // UNICODE_STRING { u16 len, u16 max, u32 pad, u16 *buf } + the path.
    let mut b: Vec<u64> = alloc::vec![0; 520];
    let len = b.len() * 8;
    // SAFETY: out-buffer of `len` bytes that we own.
    let st = unsafe {
        NtQueryVirtualMemory(
            current_process(),
            base as PVOID,
            2,
            b.as_mut_ptr().cast(),
            len,
            core::ptr::null_mut(),
        )
    };
    let (chars, ptr) = ((b[0] & 0xffff) as usize / 2, b[1] as *const u16);
    let start = b.as_ptr() as usize;
    let ok = st >= 0
        && chars > 0
        && ptr as usize >= start + 16
        && ptr as usize + 2 * chars <= start + len;
    // SAFETY: checked to lie inside `b`.
    ok.then(|| armor_runtime::sampler::basename(unsafe { core::slice::from_raw_parts(ptr, chars) }))
}

static SAMPLER_STARTED: AtomicBool = AtomicBool::new(false);
static SAMPLER_STOP: AtomicBool = AtomicBool::new(false);
static SAMPLE_LOG_LOCK: SpinLock<()> = SpinLock::new(());

/// `ARMOR_SAMPLE_RIP=1`: the guest modules and top exact RIPs sampled so far.
pub fn print_samples() {
    if !armor_runtime::sampler::on() {
        return;
    }
    let _g = SAMPLE_LOG_LOCK.lock_with(|| {});
    let s = armor_runtime::sampler::summary(sample_region, mapped_name);
    let (pid, name) = super::process();
    super::log_bytes(armor_runtime::sampler::line(&s, Some((pid, &name))).as_bytes());
    if s.total > 0 {
        let top = armor_runtime::sampler::top_rips(armor_runtime::sampler::TOP);
        if !top.is_empty() {
            let line = armor_runtime::sampler::rip_line(
                &top,
                s.total,
                Some((pid, &name)),
                sample_region,
                mapped_name,
            );
            super::log_bytes(line.as_bytes());
        }
    }
}

/// Signal the background `ARMOR_SAMPLE_RIP=1` sampler thread (if any) to exit.
pub fn stop_sampler() {
    SAMPLER_STOP.store(true, Ordering::Release);
}

/// Start the background `ARMOR_SAMPLE_RIP=1` thread once (after loader init,
/// before guest code runs) so zero-syscall tight guest spin-loops are sampled
/// and flushed every ~2 s even if the process is killed before exit.
fn ensure_sampler_thread(a: *mut CpuArea) {
    if SAMPLER_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    // SAFETY: `a` is this thread's CPU area; defer Wine suspends across the
    // thread-creation syscall.
    let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
    let mut h: HANDLE = core::ptr::null_mut();
    // SAFETY: `sampler_thread_main` is an ARM64EC start routine in this DLL.
    let st = unsafe {
        RtlCreateUserThread(
            current_process(),
            core::ptr::null_mut(),
            0,
            0,
            0,
            0,
            sampler_thread_main,
            core::ptr::null_mut(),
            &mut h,
            core::ptr::null_mut(),
        )
    };
    if st >= 0 && !h.is_null() {
        // SAFETY: valid handle returned by `RtlCreateUserThread`.
        unsafe { NtClose(h) };
    }
    // SAFETY: restore previous callback flag.
    unsafe { (*a).in_syscall_callback = prev };
}

unsafe extern "system" fn sampler_thread_main(_param: PVOID) -> u32 {
    use armor_runtime::sampler::{self, BG_REPORT_MS, BG_TICK_MS};
    sampler::set_bg_active(true);
    let interval: i64 = -(BG_TICK_MS as i64) * 10_000;
    let report_ticks = (BG_REPORT_MS / BG_TICK_MS).max(1);
    let mut ticks: u64 = 0;
    let mut last_total: u64 = 0;
    while !SAMPLER_STOP.load(Ordering::Acquire) {
        // SAFETY: relative negative 100 ns interval.
        unsafe { NtDelayExecution(0, &interval) };
        if SAMPLER_STOP.load(Ordering::Acquire) {
            break;
        }
        let in_sim = sampler::tick_in_sim(cache());
        ticks += 1;
        if ticks >= report_ticks {
            ticks = 0;
            let cur_total = sampler::total_samples();
            if cur_total > last_total || in_sim > 0 {
                last_total = cur_total;
                print_samples();
            }
        }
    }
    sampler::set_bg_active(false);
    0
}

/// Persist all dirty `.armorcache` modules on `ProcessTerm`.
pub fn save_disk_caches() {
    let p = CACHE.load(Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: set once in `process_init` and never freed.
        unsafe { (*p).save_disk_caches() };
    }
}

fn cache() -> &'static Cache<WineHost> {
    // SAFETY: set once in `process_init`, before any thread starts, and never freed.
    unsafe { &*CACHE.load(Ordering::Acquire) }
}

/// The address of an asm label in this module.
macro_rules! label {
    ($name:literal) => {{
        let p: usize;
        // SAFETY: address arithmetic only.
        unsafe {
            asm!(concat!("adrp {0}, ", $name), concat!("add {0}, {0}, :lo12:", $name), out(reg) p,
                 options(nomem, nostack, preserves_flags))
        };
        p
    }};
}

/// The entry points ProcessInit gives Wine in Armor mode.
pub struct Entries {
    pub begin_simulation: usize,
    pub exit_to_x64: usize,
    pub dispatch_jump: usize,
    pub ret_to_entry_thunk: usize,
}

/// Create the shared code cache and the x64 `ret` page.
#[inline(never)]
pub fn process_init(
    host: WineHost,
    k: &armor_runtime::knobs::Knobs,
) -> Result<Entries, &'static str> {
    if HOMES != ASM_HOMES {
        return Err("register homes changed: update ec.rs");
    }
    crate::syscall::init()?;
    init_ec_bitmap_bounds();
    let fence_mode = host.barrier == BarrierMode::Fence;
    let tracing = TRACE.load(Ordering::Relaxed) != 0;
    // The generic timer must be visible to `armor_runtime` built for arm64ec.
    const _: () = assert!(
        armor_runtime::sampler::SUPPORTED,
        "ARMOR_SAMPLE_RIP needs CNTVCT_EL0 on arm64ec"
    );
    if k.sample_rip && !armor_runtime::sampler::enable() {
        line("armor: ARMOR_SAMPLE_RIP=1 ignored: no CNTFRQ_EL0").out();
    }
    let policy = k.policy();
    let relax_vector_tso = k.relax_vector_tso;
    let relax_memcpy_tso = k.relax_memcpy_tso;
    let in_region_loops = k.in_region_loops;
    let indirect_ic = k.indirect_ic;
    let inline_l1_indirect = k.inline_l1_indirect;
    let inline_ras = k.inline_ras_for(armor_core::Mode::X64);
    let avx = k.avx;
    let pdata_hints = k.pdata();
    if k.x87_full {
        line("armor: full x87 precision requested (ARMOR_X87=full or FEX_X87REDUCEDPRECISION=0): not implemented, x87 stays f64 with exact fild/fistp m64").out();
    }
    AVX_ENABLED.store(avx, Ordering::Release);
    PDATA_ENABLED.store(pdata_hints, Ordering::Release);
    PDATA_WHOLE.store(k.pdata_whole, Ordering::Release);
    if pdata_hints {
        let v = Vec::with_capacity(PD_MODS);
        let old = core::mem::replace(&mut *PDATA.lock_with(|| {}), v);
        drop(old);
    }
    let disk_cache = host.cache_dir.is_some();
    let cfg = Config {
        // A full arena flushes every translation. Large Chromium-embedded
        // processes translate ~300 MiB of hot+cold code in their first minute:
        // at 128 MiB they flushed 2-3 times and recompiled ~600k regions.
        // Pages are committed lazily, so small processes pay nothing.
        // L2 starts at 2^14 (256 KiB) and `Table::grown_for` pre-sizes on warm load.
        arena_size: 512 << 20,
        arenas: 2,
        l2_log2: 14,
        max_threads: 512,
        opts: armor_core::Options {
            policy,
            relax_vector_tso,
            relax_memcpy_tso,
            relax_stack_tso: k.relax_stack_tso,
            features: host.features.to_core(),
            fuel_poll: tracing,
            in_region_loops,
            indirect_ic,
            inline_l1_indirect,
            inline_ras,
            avx,
            tso_forward: k.tso_forward,
            hw_tso: k.hw_tso && host.features.hw_tso,
            immutable_teb: true,
            cpu_count: crate::host_cpu_count(),
            ..armor_core::Options::default()
        },
        smc: true,
        patch_smc: k.patch_smc,
        checked_inline: k.checked_inline,
        live_fpsr: true,
        live_fpsr_ec: true,
        check_fuel: tracing,
        disk_cache,
        pdata_hints,
        pdata_whole: k.pdata_whole,
        volatile_metadata: k.volatile_metadata,
        stats_log: k.stats,
        // Strictly off on Wine/Proton DLLs: native ARM64 graphics/audio/server
        // threads can share guest memory even when only 1 guest thread exists.
        st_tso: false,
        ..Config::default()
    };
    let no_afp = !(cfg.opts.features.afp && host.features.afp);
    let cache = Box::leak(Box::new(Cache::new(host, cfg).map_err(|_| "code cache")?));
    // Write-protect the immutable glue page (`[code_base, code_base + 4096)`) so
    // stray guest writes cannot silently overwrite `glue::enter` / dispatch glue.
    let (code_base, _) = cache.code_range();
    let _ = crate::syscall::protect(code_base, 4096, PAGE_EXECUTE_READ);
    let stats_on = k.stats || tracing;
    let fast_flags =
        u32::from(tracing) | (u32::from(fence_mode) << 1) | (u32::from(no_afp) << 2);
    ARMOR_FAST.flags.store(fast_flags, Ordering::Release);
    ARMOR_FAST
        .has_reused_ptr
        .store(cache.has_reused_ptr() as usize, Ordering::Release);
    ARMOR_FAST
        .pub_seq_ptr
        .store(cache.pub_seq_ptr() as usize, Ordering::Release);
    CACHE.store(cache as *mut Cache<WineHost>, Ordering::Release);
    scan_loaded_modules();
    let ret = virt_alloc(4096, PAGE_EXECUTE_READWRITE, false).map_err(|_| "ret page")?;
    // SAFETY: a fresh RW page.
    unsafe { *ret = 0xc3 };
    let _ = crate::syscall::protect(ret as u64, 4096, PAGE_EXECUTE_READ);
    ARMOR_X64_RET.store(ret as usize, Ordering::Release);
    Ok(Entries {
        begin_simulation: label!("armor_BeginSimulation"),
        exit_to_x64: if stats_on {
            label!("armor_ExitToX64")
        } else {
            label!("armor_ExitToX64_nostats")
        },
        dispatch_jump: if stats_on {
            label!("armor_DispatchJump")
        } else {
            label!("armor_DispatchJump_nostats")
        },
        ret_to_entry_thunk: if stats_on {
            label!("armor_RetToEntryThunk")
        } else {
            label!("armor_RetToEntryThunk_nostats")
        },
    })
}

/// `ThreadInit` (spec §5.7): register the thread, give it an emulator stack,
/// point the CPU area at its state and set the x64 context defaults.
pub fn thread_init() -> NTSTATUS {
    trace("thread_init", teb() as u64, 0);
    let Ok(mut t) = cache().attach() else {
        line("armor: ThreadInit: no thread slot").out();
        return STATUS_NO_MEMORY;
    };
    t.state.fuel = if TRACE.load(Ordering::Relaxed) != 0 {
        20_000_000
    } else {
        u64::MAX
    };
    t.state.mxcsr = 0x1f80;
    // GS = the TEB, FS = 0 (spec §5.8).
    t.state.seg_base = [0, teb() as u64];
    let Ok(stack) = virt_alloc(EMU_STACK, PAGE_READWRITE, false) else {
        cache().detach(t);
        return STATUS_NO_MEMORY;
    };
    let wt = Box::leak(Box::new(WineThread {
        thread: t,
        c_begin: 0,
        c_exit: 0,
        c_dispatch: 0,
        c_ret: 0,
        parked: armor_runtime::flags::ParkedFlags::new(),
        exc_ctxs: armor_runtime::flags::ExceptionContexts::new(),
        vm_cache: ThreadVmCache::new(),
    }));
    let st: *mut CpuState = &mut *wt.thread.state;
    // Pre-initialize the permanent `glue::save` return frame at the top 256 bytes
    // of the emulator stack so `armor_ec_fast_enter` can jump directly into
    // translated code without running `glue::enter`.
    let frame = (stack as usize + EMU_STACK - FAST_FRAME_OFF) as *mut u64;
    let reenter = label!("armor_reenter_dispatch") as u64;
    // SAFETY: freshly allocated RW emulator stack of size `EMU_STACK`.
    unsafe {
        core::ptr::write_bytes(frame, 0, FAST_FRAME_OFF / 8);
        *frame.add(9) = st as u64; // x28 = CpuState*
        *frame.add(11) = reenter; // x30 = return target
    }
    LIVE_THREADS
        .lock_with(|| {})
        .push(wt as *mut WineThread as usize);
    let a = cpu_area();
    // SAFETY: this thread's CPU area; Wine allocated it and ContextAmd64.
    unsafe {
        (*a).stack_limit = stack as u64;
        (*a).stack_base = stack as u64 + EMU_STACK as u64;
        (*a).emulator_data[0] = st as u64;
        (*a).emulator_data[1] = wt as *mut WineThread as u64;
        (*a).emulator_data[2] = 0;
        (*a).emulator_data[3] = 0;
        // The doorbell is the poll word's low 32 bits (spec §5.5).
        (*a).suspend_doorbell = core::ptr::addr_of_mut!((*st).rt[W_POLL]).cast();
        let c = (*a).context_amd64;
        if !c.is_null() {
            context_defaults(c);
            load_context(st, c);
        }
    }
    STATUS_SUCCESS
}

/// `ThreadTerm` (spec §5.7): release the thread's Armor state and emulator
/// stack. Another thread is suspended first (and its context read, which
/// waits for the suspend), so it isn't inside Armor code (FEX does the same,
/// `Module.cpp:1275-1283`).
pub fn thread_term(h: HANDLE) -> NTSTATUS {
    let current = h.is_null() || h as isize == -2;
    let target_teb = if current {
        teb()
    } else {
        // THREAD_BASIC_INFORMATION: TebBaseAddress at 8, ClientId.UniqueThread at 0x18.
        let mut info = [0u64; 6];
        // SAFETY: an out-buffer of the right size.
        let st = unsafe {
            NtQueryInformationThread(h, 0, info.as_mut_ptr().cast(), 48, core::ptr::null_mut())
        };
        if st < 0 {
            return st;
        }
        if info[3] != tid() {
            #[repr(C, align(16))]
            struct Ctx([u8; 0x4d0]);
            let mut c = Ctx([0; 0x4d0]);
            c.0[CTX_FLAGS..CTX_FLAGS + 4].copy_from_slice(&0x0010_0001u32.to_le_bytes()); // AMD64 | CONTROL
            // SAFETY: a thread handle of this process and a CONTEXT buffer.
            unsafe {
                NtSuspendThread(h, core::ptr::null_mut());
                NtGetContextThread(h, c.0.as_mut_ptr().cast());
            }
        }
        info[1] as usize
    };
    // SAFETY: a TEB of this process; the CPU area and its EmulatorData were set by ThreadInit.
    unsafe {
        let a = *((target_teb + TEB_CPU_AREA) as *const *mut CpuArea);
        if a.is_null() {
            return STATUS_SUCCESS;
        }
        let wt_ptr = core::mem::replace(&mut (*a).emulator_data[1], 0) as *mut WineThread;
        (*a).emulator_data[0] = 0;
        if wt_ptr.is_null() {
            return STATUS_SUCCESS;
        }
        {
            let mut live = LIVE_THREADS.lock_with(|| {});
            if let Some(pos) = live.iter().position(|&p| p == wt_ptr as usize) {
                live.swap_remove(pos);
            }
        }
        let wt = *Box::from_raw(wt_ptr);
        RETIRED_COUNTS[0].fetch_add(wt.c_begin, Ordering::Relaxed);
        RETIRED_COUNTS[1].fetch_add(wt.c_exit, Ordering::Relaxed);
        RETIRED_COUNTS[2].fetch_add(wt.c_dispatch, Ordering::Relaxed);
        RETIRED_COUNTS[3].fetch_add(wt.c_ret, Ordering::Relaxed);
        cache().detach(wt.thread);
        let mut base = (*a).stack_limit as PVOID;
        let mut size = 0usize;
        with_syscall_callback(|| {
            NtFreeVirtualMemory(
                current_process(),
                &mut base,
                &mut size,
                0x8000, /* MEM_RELEASE */
            );
        });
    }
    STATUS_SUCCESS
}

/// GPRs, RIP, RFLAGS, MXCSR, XMM0-15 and (when `CONTEXT_XSTATE` is present)
/// YMM0-15 upper halves from an AMD64 `CONTEXT`.
///
/// # Safety
/// `st` is this thread's state, `c` an AMD64 `CONTEXT` (followed by `CONTEXT_EX`
/// when `CONTEXT_AMD64_XSTATE` is set in `ContextFlags`).
unsafe fn load_context(st: *mut CpuState, c: *const u8) {
    // SAFETY: forwarded to `armor_arm64ec_pure::context::load_context`.
    unsafe { load_context_pure(st, c, AVX_ENABLED.load(Ordering::Relaxed)) };
}

/// `st` at `rip`, packed as the native context of x64 code (spec §5.2): the
/// ARM64EC register mapping, NZCV from the flags, v0–v15 = XMM, v16–v31 =
/// YMM_Hi128 (with `CONTEXT_ARM64_FEX_YMMSTATE` when AVX is enabled), FPCR/FPSR
/// from MXCSR in Wine's encoding. Wine sees a non-EC PC and resumes it
/// through `BeginSimulation`.
fn packed_context(st: &CpuState, rip: u64) -> ArmContext {
    let (c, flags) = pack_arm_context(st, rip, teb() as u64, AVX_ENABLED.load(Ordering::Relaxed));
    park_flags(rip, st.gpr[4], flags);
    c
}

/// Park the full RFLAGS of an exit at `rip`/`rsp` for `armor_begin` (spec §5.5).
fn park_flags(rip: u64, rsp: u64, rflags: u64) {
    let a = cpu_area();
    // SAFETY: this thread's CPU area; ThreadInit set EmulatorData[1].
    unsafe {
        let wt = (*a).emulator_data[1] as *mut WineThread;
        if !wt.is_null() {
            (*wt).parked.park(rip, rsp, rflags);
        }
    }
}

/// Raise an x64 exception record with the exact guest state at `at` (spec §5.2).
fn raise_record(st: &mut CpuState, code: u32, at: u64, params: &[u64]) -> ! {
    if code == 0xC000_0005 {
        fault_dump(st, at, params);
    }
    let a = cpu_area();
    // EXCEPTION_RECORD: code (u32), flags (u32), record, address at 0x10, count at 0x18, information from 0x20.
    let mut rec = [0u64; 19];
    let flags: u64 = if code == 0xC000_0409 { 1 } else { 0 }; // EXCEPTION_NONCONTINUABLE for __fastfail
    rec[0] = code as u64 | (flags << 32);
    rec[2] = at;
    rec[3] = params.len() as u64;
    rec[4..4 + params.len()].copy_from_slice(params);
    let mut ctx = packed_context(st, at);
    // Clear live TF after capturing the faulting context: Wine invokes x64
    // exception handlers via ExitToX64 (which preserves live `eflags_sys`), so
    // leaving TF set would single-step the handler's own prologue. For #DB the
    // caller cleared TF before `packed_context` so CONTEXT.EFlags clears it too.
    st.eflags_sys &= !armor_runtime::cache::EFLAGS_TF;
    let first_chance = u64::from(code != 0xC000_0409);
    let retry_on_doorbell = is_doorbell_retryable_exception(code, first_chance != 0);
    // SAFETY: this thread's CPU area; direct syscall on the guest stack (I10, §5.2).
    unsafe {
        crate::syscall::nt_raise_guest(
            rec.as_mut_ptr().cast(),
            ctx.0.as_mut_ptr(),
            st.gpr[4],
            a.cast(),
            first_chance,
            retry_on_doorbell,
        )
    }
}

/// A raw x64 `SYSCALL` or `int 0x2e` outside ntdll's stubs (Denuvo and
/// VMProtect inline them): hand `STATUS_EMULATION_SYSCALL` with the guest
/// state at `pc` (the instruction after the trap) to Wine's native
/// `KiUserExceptionDispatcher`. Wine's `dispatch_syscall` maps EAX/R10 to
/// its syscall thunk, sets `InSimulation = 1` and re-enters through
/// `BeginSimulation`, which polls the doorbell and drains the work list.
/// Stays in simulation on the emulator stack, as FEX does
/// (`Source/Windows/ARM64EC/Module.cpp:844-860`). Never inlined so the
/// 0x460-byte frame stays out of the caller and needs no `__chkstk`.
#[inline(never)]
fn emulation_syscall(st: &mut CpuState, pc: u64) -> ! {
    let Some(disp) = crate::syscall::ki_user_exception_dispatcher() else {
        fatal("guest syscall", pc, "no KiUserExceptionDispatcher")
    };
    trace("syscall", pc, st.gpr[0]);
    let mut f = KiFrame {
        ctx: packed_context(st, pc),
        pad: [0; 4],
        rec: [0; 19],
        align: 0,
        redzone: [0; 2],
    };
    // Clear live TF after capturing the syscall context so any x64 callback
    // invoked via ExitToX64 during the syscall does not inherit TF.
    st.eflags_sys &= !armor_runtime::cache::EFLAGS_TF;
    f.rec[0] = STATUS_EMULATION_SYSCALL as u64;
    f.rec[2] = pc;
    // SAFETY: `f` is a 16-byte-aligned frame on this thread's emulator stack.
    unsafe {
        crate::syscall::jump_ki_user_exception_dispatcher((&mut f as *mut KiFrame).cast(), disp)
    }
}

/// Raise a guest instruction-fetch fault at `rip` touching `fault_addr` (DEP or
/// `PAGE_GUARD`, spec §5.8). A guard page is one-shot: clear `PAGE_GUARD` so
/// continuing after the VEH runs the instruction.
fn raise_fetch_fault(st: &mut CpuState, rip: u64, fault_addr: u64) -> ! {
    crate::syscall::vm_cache_invalidate(fault_addr, 4096);
    let guard = crate::syscall::query_uncached(fault_addr).is_some_and(|(_, _, state, protect)| {
        if state == MEM_COMMIT && protect & PAGE_GUARD != 0 {
            let _ = crate::syscall::protect(fault_addr & !0xfff, 4096, protect & !PAGE_GUARD);
            true
        } else {
            false
        }
    });
    let code = if guard {
        STATUS_GUARD_PAGE_VIOLATION as u32
    } else {
        0xC000_0005
    };
    raise_record(st, code, rip, &[EXCEPTION_EXECUTE_FAULT, fault_addr])
}

/// Raise a guest fault the dispatcher stopped at as an x64 exception (spec
/// §5.2): Wine builds the frame on the guest stack and runs the guest's
/// handlers; `ResetToConsistentState` then sees a guest RIP (case 8).
fn raise_guest(st: &mut CpuState, reason: Reason, rip: u64) -> ! {
    let a = cpu_area();
    match reason {
        Reason::Access => {
            // SAFETY: `armor_reset_inner` packs `(code << 32) | access_kind`
            // into `emulator_data[2]` for data faults; 0 means `fetch` failed.
            let meta = unsafe { core::mem::replace(&mut (*a).emulator_data[2], 0) };
            if meta == 0 {
                raise_fetch_fault(st, rip, rip)
            }
            let (code, kind, has_params) = unpack_fault_meta(meta);
            if code == STATUS_STACK_OVERFLOW as u32 && !has_params {
                raise_record(st, code, rip, &[])
            } else {
                raise_record(st, code, rip, &[kind, st.rt[W_FAULT_ADDR]])
            }
        }
        Reason::Divide => raise_record(st, 0xC000_0094, rip, &[]),
        Reason::Overflow => raise_record(st, 0xC000_0095, rip, &[]),
        Reason::InvalidOpcode => raise_record(st, 0xC000_001D, rip, &[]),
        Reason::Privileged => raise_record(st, 0xC000_0096, rip, &[]),
        Reason::Protection => {
            // Windows `__fastfail(code)` is `int 0x29` (`cd 29`) with code in RCX.
            // `int 0x2d` (`cd 2d`) is `DebugService` (`STATUS_BREAKPOINT`).
            // `int 0x2c` (`cd 2c`) is `STATUS_ASSERTION_FAILURE`.
            // `int 0x2e` (`cd 2e`) is the legacy x64 syscall gate.
            let mut b = [0u8; 2];
            if fetch(rip, &mut b) == 2 {
                match b {
                    [0xcd, 0x29] => {
                        // Fatal and usually unhandled: Wine's log names neither
                        // the FAST_FAIL_* code (ExceptionInformation[0]) nor the stack.
                        line("armor: __fastfail(")
                            .x(st.gpr[1])
                            .s(") at rip=")
                            .x(rip)
                            .s(" rsp=")
                            .x(st.gpr[4])
                            .out();
                        raise_record(st, 0xC000_0409, rip, &[st.gpr[1]])
                    }
                    [0xcd, 0x2d] => raise_record(st, 0x8000_0003, rip, &[0]),
                    [0xcd, 0x2c] => raise_record(st, 0xC000_0420, rip, &[]),
                    [0xcd, 0x2e] => emulation_syscall(st, rip + 2),
                    _ => {}
                }
            }
            // User-mode #GP(0) (misaligned SSE/AVX/XSAVE, reserved MXCSR, invalid XRSTOR,
            // XGETBV ECX != 0, arbitrary `int N`) maps to STATUS_ACCESS_VIOLATION on Windows.
            raise_record(st, 0xC000_0005, rip, &[0, u64::MAX])
        }
        // `SYSCALL` (`0f 05`): `rip` is already the next instruction.
        Reason::Syscall => emulation_syscall(st, rip),
        // `rip` is after the INT3; Windows reports (and resumes at) the INT3 itself.
        Reason::Breakpoint => raise_record(st, 0x8000_0003, rip - 1, &[0]),
        // #DB trap (TF or INT1): STATUS_SINGLE_STEP at the next instruction.
        // The caller cleared TF (the live state runs the x64 handlers).
        Reason::SingleStep => raise_record(st, 0x8000_0004, rip, &[]),
        Reason::SimdFp => {
            let code = decode_simd_fp_exception(st.mxcsr);
            raise_record(st, code, rip, &[0, st.mxcsr as u64])
        }
        _ => fatal("guest fault", rip, &alloc::format!("{reason:?}")),
    }
}

/// Pointer to Wine's cross-process work-list head word (`first | flush<<31`,
/// zero when empty; `PEB+0x338 -> +0x10 -> +0x8`, §4.4). Returns `None` during
/// `ProcessInit` before Wine creates the list.
pub fn xpwl_word() -> Option<*const core::sync::atomic::AtomicU32> {
    // SAFETY: PEB and CHPE_V2_PROCESS_INFO pointers are read-only process
    // metadata set up by Wine's loader.
    unsafe {
        let peb = *((teb() + TEB_PEB) as *const usize);
        if peb == 0 {
            return None;
        }
        let info = *((peb + PEB_CHPE_INFO) as *const usize);
        if info == 0 {
            return None;
        }
        let list = *((info + CHPE_WORK_LIST) as *const usize);
        if list == 0 {
            return None;
        }
        Some((list + WORK_LIST_HEAD) as *const core::sync::atomic::AtomicU32)
    }
}

fn in_drain() -> bool {
    let a = cpu_area();
    // SAFETY: this thread's own CPU area.
    !a.is_null() && unsafe { (*a).emulator_data_inline != 0 }
}

/// Apply Wine's cross-process work list (spec §4.4): other processes'
/// allocations, protections, frees, writes and flushes, and writes Wine's
/// own syscalls made to pages Armor held read-only. Wine calls our
/// `Notify*` exports for each entry. Only at boundaries with no Armor lock
/// held and `InSimulation = 1` (§4.4 drain conditions).
pub fn drain() {
    if let Some(w) = xpwl_word() {
        // SAFETY: `w` points to the process's live `CHPE_WORK_LIST` head word.
        if unsafe { (*w).load(Ordering::Acquire) } == 0 {
            return;
        }
    }
    let a = cpu_area();
    if !a.is_null() {
        // SAFETY: this thread's own CPU area.
        unsafe { (*a).emulator_data_inline += 1 };
    }
    // SAFETY: ntdll's drain; it returns at once when the list is empty.
    unsafe { ProcessPendingCrossProcessEmulatorWork() };
    crate::syscall::vm_cache_invalidate_all();
    if !a.is_null() {
        // SAFETY: as above.
        unsafe { (*a).emulator_data_inline -= 1 };
    }
}

/// Read live hardware `FPSR` at EL0.
#[inline(always)]
fn read_hw_fpsr() -> u64 {
    let fpsr: u64;
    // SAFETY: FPSR is readable at EL0.
    unsafe { asm!("mrs {}, fpsr", out(reg) fpsr, options(nomem, nostack, preserves_flags)) };
    fpsr
}

/// Synchronize hardware `FPCR = 0` and `FPSR` from the complete guest `st.mxcsr`
/// and clear `st.mxcsr[5:0]` when all SSE exceptions are masked so `st.mxcsr`
/// stays `0x1f80` on the zero-ping-pong fast paths while hardware `FPSR` holds
/// the live sticky bits.
fn sync_live_fpsr_from_state(st: &mut CpuState) {
    let (stored_mxcsr, want_fpsr) = prepare_live_fpsr_entry(st.mxcsr);
    st.mxcsr = stored_mxcsr;
    // SAFETY: EL0 access to FPCR/FPSR; skip serializing `msr` when already equal.
    unsafe {
        asm!(
            "mrs x15, fpcr",
            "cbz x15, 1f",
            "msr fpcr, xzr",
            "1:",
            "mrs x15, fpsr",
            "cmp x15, {want}",
            "b.eq 2f",
            "msr fpsr, {want}",
            "2:",
            want = in(reg) want_fpsr,
            out("x15") _,
            options(nomem, nostack),
        );
    }
}

/// Wine's suspend reached a guest boundary (spec §5.5): leave the
/// simulation and continue the exact x64 context through the `NtContinue`
/// export. Wine parks the thread on that syscall and later resumes the
/// context through `BeginSimulation`.
pub fn suspend(st: &mut CpuState) -> ! {
    if mxcsr_masks_of(st.mxcsr) == MXCSR_ALL_MASKED {
        st.mxcsr = fold_fpsr_to_mxcsr(st.mxcsr, read_hw_fpsr());
    }
    let mut ctx = packed_context(st, st.rip);
    let a = cpu_area();
    // SAFETY: this thread's CPU area; direct syscall on the guest stack (I10, §5.5).
    unsafe { crate::syscall::nt_continue_guest(ctx.0.as_mut_ptr(), st.gpr[4], a.cast()) }
}

/// Guest code bytes at `pc`, across adjacent committed executable non-guard,
/// non-EC regions (spec §5.8 DEP and `PAGE_GUARD`). Stops before any 4 KiB
/// ARM64EC page so Span 0 forward branches inside hybrid DLL `.text` sections
/// can never read native ARM64 instructions as x86-64 code.
fn fetch(pc: u64, buf: &mut [u8]) -> usize {
    let mut n = 0;
    while n < buf.len() {
        let at = pc + n as u64;
        if is_ec_code(at) {
            break;
        }
        let Some((base, size, state, protect)) = crate::syscall::query(at) else {
            break;
        };
        if state != MEM_COMMIT || !is_exec_prot(protect) {
            break;
        }
        let end = (base + size).min(at.saturating_add((buf.len() - n) as u64));
        let mut stop = (at & !0xfff).saturating_add(0x1000).min(end);
        while stop < end && !is_ec_code(stop) {
            stop = stop.saturating_add(0x1000).min(end);
        }
        let k = (stop - at) as usize;
        // SAFETY: [at, at + k) is committed, executable, non-guard, and non-EC.
        unsafe { core::ptr::copy_nonoverlapping(at as *const u8, buf[n..].as_mut_ptr(), k) };
        n += k;
        if stop < end {
            break;
        }
    }
    trace("fetch", pc, n as u64);
    n
}

ntdll! {
    fn NtTerminateProcess(p: *mut c_void, code: NTSTATUS) -> NTSTATUS;
    fn NtQueryInformationThread(h: HANDLE, class: u32, out: PVOID, len: u32, ret: *mut u32) -> NTSTATUS;
    fn NtSuspendThread(h: HANDLE, count: *mut u32) -> NTSTATUS;
    fn NtGetContextThread(h: HANDLE, ctx: PVOID) -> NTSTATUS;
    fn NtFreeVirtualMemory(p: *mut c_void, addr: *mut PVOID, size: *mut usize, ty: u32) -> NTSTATUS;
    fn NtQueryVirtualMemory(p: HANDLE, addr: PVOID, class: u32, out: PVOID, len: usize, ret: *mut usize)
        -> NTSTATUS;
    fn NtDelayExecution(alertable: u8, interval: *const i64) -> NTSTATUS;
    fn NtClose(handle: HANDLE) -> NTSTATUS;
    fn RtlCreateUserThread(
        process: HANDLE,
        descr: PVOID,
        suspended: u8,
        zero_bits: u32,
        stack_reserve: usize,
        stack_commit: usize,
        start: unsafe extern "system" fn(PVOID) -> u32,
        param: PVOID,
        thread: *mut HANDLE,
        client_id: PVOID,
    ) -> NTSTATUS;
    fn ProcessPendingCrossProcessEmulatorWork();
}

fn fatal(what: &str, rip: u64, detail: &str) -> ! {
    line("armor: ")
        .s(what)
        .s(" at rip=")
        .x(rip)
        .s(" ")
        .s(detail)
        .out();
    // SAFETY: ends this process.
    unsafe { NtTerminateProcess(current_process(), 0xC000_0409_u32 as i32) };
    loop {
        core::hint::spin_loop();
    }
}

/// `BeginSimulation`: continue the x64 context in the CPU area.
///
/// # Safety
/// Called from `armor_BeginSimulation` on the emulator stack.
#[unsafe(no_mangle)]
unsafe extern "C" fn armor_begin(ctx: *const u8, entry_sp: u64) -> ! {
    // SAFETY: ThreadInit set EmulatorData[0] and EmulatorData[1].
    unsafe {
        let a = cpu_area();
        let wt = &mut *((*a).emulator_data[1] as *mut WineThread);
        wt.c_begin += 1;
        let st = (*a).emulator_data[0] as *mut CpuState;
        load_context(st, ctx);
        // DF/PF/AF/AC/ID/NT did not survive the ARM64 context of our own exit
        // (or Wine's NtSetContextThread `cpsr_user_mask` stripping AF bit 27 on
        // VEH NtContinue). Prefer a matching VEH-edited exception CONTEXT on
        // this thread's stack, falling back to `ParkedFlags` for suspends/syscalls.
        let ctx_flags = (ctx.add(CTX_EFLAGS) as *const u32).read_unaligned() as u64;
        let t = teb();
        let stack_base = *((t + TEB_STACK_BASE) as *const u64);
        let stack_limit = *((t + TEB_STACK_LIMIT) as *const u64);
        let flags = if let Some(exc_flags) =
            wt.exc_ctxs
                .take_matching_eflags(ctx, entry_sp, stack_limit, stack_base)
        {
            wt.parked.discard((*st).rip, (*st).gpr[4]);
            exc_flags
        } else {
            wt.parked.resume((*st).rip, (*st).gpr[4], ctx_flags)
        };
        if flags != ctx_flags {
            load_flags(&mut *st, flags);
        }
        trace("begin", (*st).rip, (*st).gpr[4]);
        armor_dispatch(st, u64::MAX, 0, 2)
    }
}

/// Continue dispatching after `armor_ec_fast_enter` jumped straight into
/// translated code and `glue::save` returned to `armor_reenter_dispatch`.
///
/// # Safety
/// `st` is this thread's state; called on the emulator stack with `W_IN_SIM == 1`.
#[unsafe(no_mangle)]
unsafe extern "C" fn armor_dispatch_after_fast(st: *mut CpuState) -> ! {
    let a = cpu_area();
    // SAFETY: this thread's CPU area and WineThread (offset 0 == Thread).
    let t = unsafe { &mut *((*a).emulator_data[1] as *mut Thread) };
    // `glue::save` folds hardware FPSR into `st.mxcsr` on SSE exits; move sticky
    // bits back into live hardware FPSR and strip `st.mxcsr[5:0]` before
    // `run_after_exit` enters the next region so `direct_ec_stub` stays fast.
    if mxcsr_masks_of(t.state.mxcsr) == MXCSR_ALL_MASKED {
        t.state.mxcsr = fold_fpsr_to_mxcsr(t.state.mxcsr, read_hw_fpsr());
        sync_live_fpsr_from_state(&mut t.state);
    }
    let first = cache().run_after_exit(t, &fetch, None);
    // SAFETY: as above.
    unsafe { armor_run_loop(a, t, st, Some(first)) }
}

/// Run x64 code from `st.rip` until it reaches EC code; then leave through
/// `armor_ec_exit` (never returns: the next entry starts a fresh loop on the
/// emulator stack).
///
/// `fpcr`/`fpsr`: the EC side's FP control and status when EC code called
/// x64 (`u64::MAX`: entered from `BeginSimulation`, MXCSR already loaded).
/// `entry_kind`: `0` = EC→x64 call/jump (`ExitToX64`/`DispatchJump`), `1` =
/// EC→x64 return (`RetToEntryThunk`), `2` = `BeginSimulation` (reset RAS).
///
/// # Safety
/// `st` is this thread's state; called on the emulator stack.
#[unsafe(no_mangle)]
unsafe extern "C" fn armor_dispatch(st: *mut CpuState, fpcr: u64, fpsr: u64, entry_kind: u64) -> ! {
    let a = cpu_area();
    // SAFETY: this thread's CPU area and Thread (EmulatorData[1], set in ThreadInit).
    let t = unsafe {
        core::ptr::write_volatile(&mut (*a).in_simulation, 1);
        &mut *((*a).emulator_data[1] as *mut Thread)
    };
    if entry_kind == 2 || xpwl_word().is_none_or(|p| unsafe { (*p).load(Ordering::Acquire) != 0 }) {
        drain();
    }
    if armor_runtime::sampler::on() && !SAMPLER_STARTED.load(Ordering::Acquire) {
        ensure_sampler_thread(a);
    }
    match entry_kind {
        1 => cache().pop_ras_if(t, t.state.rip),
        2 => cache().reset_ras(t),
        _ => {}
    }
    if fpcr != u64::MAX {
        t.state.mxcsr = mxcsr_from_ec(t.state.mxcsr, fpcr, fpsr);
    }
    // SAFETY: as above.
    unsafe { armor_run_loop(a, t, st, None) }
}

/// Shared Wine dispatch loop handling `Stop::Native`, faults and translations.
///
/// # Safety
/// `a`, `t`, `st` belong to the calling thread on its emulator stack.
unsafe fn armor_run_loop(
    a: *mut CpuArea,
    t: &mut Thread,
    st: *mut CpuState,
    mut first: Option<Stop>,
) -> ! {
    loop {
        let stop = match first.take() {
            Some(s) => s,
            None => {
                // SAFETY: this thread's CPU area; 0 marks "no data fault from ResetToConsistentState".
                unsafe { (*a).emulator_data[2] = 0 };
                trace("enter", t.state.rip, t.state.gpr[4]);
                // SAFETY: `st` is this thread's registered state, about to re-enter guest code.
                if armor_runtime::sampler::on()
                    && unsafe { armor_runtime::sampler::at_stop(cache(), st) }
                {
                    print_samples();
                }
                sync_live_fpsr_from_state(&mut t.state);
                cache().run(t, &fetch, None)
            }
        };
        // Reconstruct complete guest MXCSR from live hardware FPSR (covers
        // integer-only stops where `glue::save` skipped folding and FPSR.IDC->DE).
        if mxcsr_masks_of(t.state.mxcsr) == MXCSR_ALL_MASKED {
            t.state.mxcsr = fold_fpsr_to_mxcsr(t.state.mxcsr, read_hw_fpsr());
        }
        match stop {
            // SAFETY: `st` holds the exact guest state; rip is EC code or an ntdll syscall stub.
            Stop::Native { rip } => {
                let fast_exit = label!("armor_ec_fast_exit") as u64;
                let ec_late = label!("armor_ec_late") as u64;
                let x64_ret = ARMOR_X64_RET.load(Ordering::Acquire) as u64;
                unsafe {
                    let site = core::mem::replace(&mut (*st).exit_site, 0);
                    if let Some(dst) = crate::syscall::redirect_ntdll_syscall(rip) {
                        if mxcsr_masks_of((*st).mxcsr) == MXCSR_ALL_MASKED
                            && TRACE.load(Ordering::Relaxed) == 0
                            && ntdll_redir_insert(rip, dst)
                        {
                            if x64_ret != 0
                                && let Some(entry_thunk) = resolve_direct_ec_entry_thunk(dst)
                            {
                                if site & 1 != 0 {
                                    cache().patch_ic_native_direct(
                                        st,
                                        site & !1,
                                        rip,
                                        dst,
                                        entry_thunk,
                                        x64_ret,
                                        fast_exit,
                                        ec_late,
                                    );
                                } else if site != 0 {
                                    cache().link_native_direct(
                                        st,
                                        site,
                                        rip,
                                        dst,
                                        entry_thunk,
                                        x64_ret,
                                        fast_exit,
                                        ec_late,
                                    );
                                } else {
                                    cache().fill_l1_native_direct(
                                        st,
                                        rip,
                                        dst,
                                        entry_thunk,
                                        x64_ret,
                                        fast_exit,
                                        ec_late,
                                    );
                                }
                            } else if site & 1 != 0 {
                                cache().patch_ic_native(st, site & !1, rip, fast_exit);
                            } else if site != 0 {
                                cache().link_native(st, site, rip, fast_exit);
                            } else {
                                cache().fill_l1_native(st, rip, fast_exit);
                            }
                        } else if site & 1 != 0 {
                            cache().disable_ic(st, site & !1);
                        }
                        (*st).rip = dst;
                    } else if is_ec_code(rip)
                        && mxcsr_masks_of((*st).mxcsr) == MXCSR_ALL_MASKED
                        && TRACE.load(Ordering::Relaxed) == 0
                    {
                        if x64_ret != 0
                            && let Some(entry_thunk) = resolve_direct_ec_entry_thunk(rip)
                        {
                            if site & 1 != 0 {
                                cache().patch_ic_native_direct(
                                    st,
                                    site & !1,
                                    rip,
                                    rip,
                                    entry_thunk,
                                    x64_ret,
                                    fast_exit,
                                    ec_late,
                                );
                            } else if site != 0 {
                                cache().link_native_direct(
                                    st,
                                    site,
                                    rip,
                                    rip,
                                    entry_thunk,
                                    x64_ret,
                                    fast_exit,
                                    ec_late,
                                );
                            } else {
                                cache().fill_l1_native_direct(
                                    st,
                                    rip,
                                    rip,
                                    entry_thunk,
                                    x64_ret,
                                    fast_exit,
                                    ec_late,
                                );
                            }
                        } else if site & 1 != 0 {
                            cache().patch_ic_native(st, site & !1, rip, fast_exit);
                        } else if site != 0 {
                            cache().link_native(st, site, rip, fast_exit);
                        } else {
                            cache().fill_l1_native(st, rip, fast_exit);
                        }
                    } else if site & 1 != 0 {
                        cache().disable_ic(st, site & !1);
                    }
                    trace("ec", (*st).rip, (*st).gpr[4]);
                    let full_mxcsr = (*st).mxcsr;
                    let (fpcr, fpsr) = ec_fp_env(full_mxcsr);
                    // Hardware FPSR is about to receive all 6 sticky bits for EC;
                    // clear `st.mxcsr[5:0]` when all exceptions are masked so the
                    // next `armor_ec_fast_enter` stays on the `0x1f80` fast path.
                    if mxcsr_masks_of(full_mxcsr) == MXCSR_ALL_MASKED {
                        (*st).mxcsr = full_mxcsr & !0x3f;
                    }
                    // Lazy FPCR/FPSR switch (§5b): skip serializing `msr` writes when
                    // hardware FPCR/FPSR already match the EC environment.
                    asm!(
                        "mrs x15, fpcr",
                        "cmp x15, x10",
                        "b.eq 1f",
                        "msr fpcr, x10",
                        "1:",
                        "mrs x15, fpsr",
                        "cmp x15, x11",
                        "b.eq 2f",
                        "msr fpsr, x11",
                        "2:",
                        "mov x16, x12",
                        "b armor_ec_exit",
                        in("x10") fpcr, in("x11") fpsr, in("x12") st, options(noreturn)
                    )
                }
            }
            Stop::Done => {}
            Stop::Fault {
                reason: armor_core::state::Reason::Timeout,
                rip,
            } if TRACE.load(Ordering::Relaxed) != 0 => {
                let c = cache();
                let r = |a: &core::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
                trace("timeout rip/poll", rip, t.state.rt[W_POLL]);
                trace("  compiles/links", r(&c.stats.compiles), r(&c.stats.links));
                trace("  doorbells/acks", r(&c.stats.doorbells), r(&c.stats.acks));
                trace("  exit_site/reason", t.state.exit_site, t.state.reason);
                t.state.fuel = 20_000_000;
            }
            // Inline SMC (see `reset_to_consistent_state`): exact state at the
            // store; dispatch it again as a one-instruction region.
            // SAFETY: this thread's CPU area.
            Stop::Fault {
                reason: Reason::Access,
                ..
            } if unsafe { core::mem::replace(&mut (*a).emulator_data[3], 0) } != 0 => {}
            // #DB clears TF as the CPU does on delivery (Wine's x86 trap
            // handler too): the context shows it clear, and the live state
            // runs the x64 handlers, which must not be stepped.
            Stop::Fault {
                reason: Reason::SingleStep,
                rip,
            } => {
                t.state.eflags_sys &= !armor_runtime::cache::EFLAGS_TF;
                raise_guest(&mut t.state, Reason::SingleStep, rip)
            }
            Stop::Fault { reason, rip } => raise_guest(&mut t.state, reason, rip),
            // An instruction Armor doesn't translate at the region start: the
            // CPU we advertise lacks it (AVX, …) or the frontend does. Raise #UD
            // as that CPU would, and say so.
            Stop::Translate {
                pc,
                error: armor_core::Error::Unsupported { pc: at, what },
            } if at == pc => {
                line("armor: untranslated ")
                    .s(&what)
                    .s(" at rip=")
                    .x(pc)
                    .s(": #UD")
                    .out();
                t.state.rip = pc;
                raise_guest(&mut t.state, Reason::InvalidOpcode, pc)
            }
            // Instruction straddling into a non-executable, unmapped or guard page.
            Stop::Translate {
                pc,
                error: armor_core::Error::Truncated { pc: at },
            } if at == pc => {
                t.state.rip = pc;
                let next_page = (pc + 4096) & !0xfff;
                raise_fetch_fault(&mut t.state, pc, next_page)
            }
            Stop::Translate { pc, error } => {
                fatal("can't translate", pc, &alloc::format!("{error:?}"))
            }
        }
    }
}

global_asm!(
    ".arch_extension crc",
    // ExitToX64: an exit thunk's `blr x16`; x9 = x64 target, lr = EC return.
    ".balign 16",
    "armor_ExitToX64:",
    "  ldr x17, [x18, #{teb_area}]",
    "  ldr x16, [x17, #{area_thread}]",
    "  cbz x16, armor_ExitToX64_nostats",
    "  ldr x15, [x16, #{wt_exit}]",
    "  add x15, x15, #1",
    "  str x15, [x16, #{wt_exit}]",
    ".balign 16",
    "armor_ExitToX64_nostats:",
    "  str lr, [sp, #-8]!",
    "  mov x10, #2",
    "  b armor_ec_fast_enter",
    // DispatchJump: jump to x9 as if called from lr.
    ".balign 16",
    "armor_DispatchJump:",
    "  ldr x17, [x18, #{teb_area}]",
    "  ldr x16, [x17, #{area_thread}]",
    "  cbz x16, armor_DispatchJump_nostats",
    "  ldr x15, [x16, #{wt_dispatch}]",
    "  add x15, x15, #1",
    "  str x15, [x16, #{wt_dispatch}]",
    ".balign 16",
    "armor_DispatchJump_nostats:",
    "  str lr, [sp, #-8]!",
    "  mov x10, #0",
    "  b armor_route",
    // RetToEntryThunk: an entry thunk returning to its x64 caller at lr.
    ".balign 16",
    "armor_RetToEntryThunk:",
    "  ldr x17, [x18, #{teb_area}]",
    "  ldr x16, [x17, #{area_thread}]",
    "  cbz x16, armor_RetToEntryThunk_nostats",
    "  ldr x15, [x16, #{wt_ret}]",
    "  add x15, x15, #1",
    "  str x15, [x16, #{wt_ret}]",
    ".balign 16",
    "armor_RetToEntryThunk_nostats:",
    "  mov x9, lr",
    "  mov x10, #1",
    // RAS-first fast path: peek top of RAS using only volatile scratch x11..x17
    // (preserving callee-saved x23/x28 in case we fall back to `armor_route` ->
    // `armor_ec_call`). If `tag == lr ^ (W_RAS_EPOCH << 48)` and `host != 0 &&
    // host != armor_ec_ret_fast`, bypass `PEB->EcCodeBitMap` AND pass the
    // already-validated `(x23 = RAS_SP, x30 = host, x10 = 5 | (ep0 << 16))`
    // directly into `armor_ec_fast_enter_have_target` (zero second RAS ring load).
    "  ldr x17, [x18, #{teb_area}]",
    "  cbz x17, armor_route",
    "  ldr x16, [x17, #{area_state}]",
    "  cbz x16, armor_route",
    "  ldr x11, [x16, #{w_ras_sp}]",
    "  ldp x13, x14, [x11, #-16]",
    "  cbz x14, armor_route",
    "  ldr x15, [x16, #{w_ras_epoch}]",
    "  eor x12, x9, x15, lsl #48",
    "  eor x13, x13, x12",
    "  cbnz x13, armor_route",
    "  adrp x12, armor_ec_ret_fast",
    "  add x12, x12, :lo12:armor_ec_ret_fast",
    "  eor x12, x14, x12",
    "  cbz x12, armor_route",
    "  mov x28, x16",
    "  mov x23, x11",
    "  mov x30, x14",
    "  mov x10, #5",
    "  orr x10, x10, x15, lsl #16",
    "  b armor_ec_fast_enter_have_target",
    "armor_route:",
    "  ldr x16, [x18, #{teb_peb}]",
    "  cbz x16, armor_ec_fast_enter",
    "  ldr x16, [x16, #{peb_ec_bitmap}]",
    "  cbz x16, armor_ec_fast_enter",
    "  lsr x17, x9, #47",
    "  cbnz x17, armor_ec_fast_enter",
    "  adrp x17, ARMOR_FAST",
    "  add x17, x17, :lo12:ARMOR_FAST",
    "  ldr x17, [x17, #{fast_ec_limit}]",
    "  sub x17, x9, x17",
    "  tbz x17, #63, armor_ec_fast_enter",
    "  lsr x17, x9, #15",
    "  ldrb w16, [x16, x17]",
    "  ubfx x17, x9, #12, #3",
    "  lsr w16, w16, w17",
    "  tbnz w16, #0, armor_ec_call",
    // Fast inline EC -> x64 entry (100% flag-free: preserves guest NZCV!).
    // x9 = x64 target, x10 = entry_kind (0 = dispatch jump, 1 = ret, 2 = exit-thunk callback).
    "armor_ec_fast_enter:",
    "  ldr x17, [x18, #{teb_area}]",
    "  ldr x28, [x17, #{area_state}]",
    "armor_ec_fast_enter_have_target:",
    "  mov w16, #1",
    "  strb w16, [x17]",
    "  mov x11, #1",
    "  str x11, [x28, #{w_in_sim}]",
    "  adrp x15, ARMOR_FAST",
    "  add x15, x15, :lo12:ARMOR_FAST",
    "  ldr w16, [x15, #{fast_flags}]",
    "  tbnz w16, #0, 28f",
    "  tbz w16, #1, 21f",
    "  dmb ish",
    "21:",
    "  ldr x11, [x15, #{fast_has_reused}]",
    "  ldarb w11, [x11]",
    "  cbz w11, 22f",
    "  ldr x11, [x15, #{fast_pub_seq}]",
    "  ldar x11, [x11]",
    "  ldr x12, [x28, #{w_isb_seq}]",
    "  eor x13, x11, x12",
    "  cbz x13, 22f",
    "  isb",
    "  add x13, x28, #{w_isb_seq}",
    "  stlr x11, [x13]",
    "22:",
    "  ldr x11, [x28, #{w_poll}]",
    "  ldr x12, [x28, #{w_xpwl}]",
    "  ldr w12, [x12]",
    "  orr x11, x11, x12",
    "  cbnz x11, 28f",
    "  ldr w11, [x28, #{mxcsr}]",
    // Zero-ping-pong live-FPSR fast path (both `!afp` and `+afp`):
    // when `mxcsr == 0x1f80` and hardware `fpcr == 0`, skip `mrs fpsr` and
    // unpack completely. On `!afp` (w16 bit 2 = 1), `OFF_FP_ARMED = 2` (`4 << 31`);
    // on `+afp` (w16 bit 2 = 0), `OFF_FP_ARMED = 0` so integer callbacks skip
    // `msr fpcr` and FP regions arm `AH|NEP` lazily via `glue.arm_fp`.
    "  eor w12, w11, #0x1f80",
    "  cbnz w12, 220f",
    "  mrs x12, fpcr",
    "  cbnz x12, 221f",
    "  and x14, x16, #4",
    "  lsl x14, x14, #31",
    "  b 23f",
    "220:",
    "  and w12, w11, #0x1f80",
    "  eor w12, w12, #0x1f80",
    "  cbnz w12, 28f",
    "  mrs x12, fpcr",
    "221:",
    // Keep `CpuState.mxcsr[5:0] == 0` because hardware FPSR stays live across
    // the EC boundary; unpack only FPCR control bits into `w14 | 0x1f80`.
    "  mov w14, #0x1f80",
    "  cbz x12, 29f",
    "  and x15, x12, #0xfffffffffe3fffff",
    "  and x15, x15, #0xfffffffffff7ffff",
    "  cbnz x15, 28f",
    "  ubfx w15, w12, #23, #1",
    "  orr w14, w14, w15, lsl #13",
    "  ubfx w15, w12, #22, #1",
    "  orr w14, w14, w15, lsl #14",
    "  ubfx w15, w12, #24, #1",
    "  orr w14, w14, w15, lsl #15",
    "  ubfx w15, w12, #19, #1",
    "  orr w14, w14, w15, lsl #6",
    "29:",
    "  eor w15, w11, w14",
    "  cbz w15, 291f",
    "  str w14, [x28, #{mxcsr}]",
    "291:",
    "  mov x14, #0",
    "23:",
    "  ldr x11, [x17, #{area_stack}]",
    "  sub x11, x11, #{fast_frame_off}",
    "  str x11, [x28, #{host_sp}]",
    "  str x14, [x28, #{w_inexact}]",
    "  ldr x11, [x28, #{w_ack_epoch}]",
    "  str x11, [x28, #{w_entered_epoch}]",
    // If entered from `armor_RetToEntryThunk_nostats` with a pre-validated RAS
    // target (`x10` bit 2 set, `x23 = RAS_SP`, `x30 = host`), verify only that
    // `W_RAS_EPOCH` did not advance before `W_IN_SIM = 1` (closes unlink races)
    // and jump straight to `x30` without re-loading `RAS_SP` or `[RAS_SP-16]`.
    "  tbz x10, #2, 239f",
    "  ldr x14, [x28, #{w_ras_epoch}]",
    "  eor x14, x14, x10, lsr #16",
    "  cbnz x14, 24f",
    "  sub x23, x23, #16",
    "  mov x16, x9",
    "  ret x30",
    "239:",
    "  ldr x23, [x28, #{w_ras_sp}]",
    "24:",
    "  ldr x11, [x28, #{w_l1}]",
    "  crc32cx w12, wzr, x9",
    "  and x12, x12, #{l1_set_mask}",
    "  add x11, x11, x12",
    "  ldp x13, x30, [x11]",
    "  eor x13, x13, x9",
    "  cbz x13, 25f",
    "  ldp x14, x30, [x11, #16]",
    "  eor x14, x14, x9",
    "  cbnz x14, 28f",
    "25:",
    "  adrp x14, armor_ec_fast_exit",
    "  add x14, x14, :lo12:armor_ec_fast_exit",
    "  eor x14, x30, x14",
    "  cbz x14, 28f",
    "  tbz x10, #1, 26f",
    // Skip RAS push when `x30` is a polymorphic L1 `direct_ec_stub` (identified
    // by `[+4] == ldr w14, [x28, #OFF_FP_ARMED]`, which no translated region or
    // prologue emits): it exits straight back to EC without executing x64 `ret`.
    "  ldr w14, [x30, #4]",
    "  movz w13, #{direct_ec_sig_lo}",
    "  movk w13, #{direct_ec_sig_hi}, lsl #16",
    "  eor w14, w14, w13",
    "  cbz w14, 26f",
    // SP is 8 mod 16 after `armor_ExitToX64`'s `str lr, [sp, #-8]!`; dereference
    // via a GPR so AArch64 SCTLR_EL1.SA0 never raises an SP alignment fault.
    "  mov x13, sp",
    "  ldr x13, [x13]",
    "  ldr x14, [x28, #{w_ras_epoch}]",
    "  eor x13, x13, x14, lsl #48",
    "  adrp x14, armor_ec_ret_fast",
    "  add x14, x14, :lo12:armor_ec_ret_fast",
    ".globl armor_ec_ras_push_site",
    "armor_ec_ras_push_site:",
    "  stp x13, x14, [x23], #16",
    "26:",
    "  mov x16, x9",
    "  br x30",
    "28:",
    "  and x10, x10, #3",
    "  add x15, x28, #{w_in_sim}",
    "  stlr xzr, [x15]",
    // x9 = x64 target, guest registers in their homes: save them, switch
    // to the emulator stack, dispatch.
    "armor_enter_x64:",
    "  ldr x17, [x18, #{teb_area}]",
    // In simulation before anything else: a suspend from here on rings the
    // doorbell, which the dispatcher serves with the exact x64 state, instead
    // of parking the thread inside this glue on the emulator stack (§5.5).
    "  mov w16, #1",
    "  strb w16, [x17]",
    "  ldr x16, [x17, #{area_state}]",
    "  str x8, [x16, #{rax}]",
    "  stp x0, x1, [x16, #{rcx}]",
    "  str x27, [x16, #{rbx}]",
    "  mov x15, sp",
    "  stp x15, x29, [x16, #{rsp}]",
    "  stp x25, x26, [x16, #{rsi}]",
    "  stp x2, x3, [x16, #{r8}]",
    "  stp x4, x5, [x16, #{r10}]",
    "  stp x19, x20, [x16, #{r12}]",
    "  stp x21, x22, [x16, #{r14}]",
    "  str x9, [x16, #{rip}]",
    "  mrs x15, nzcv",
    "  str x15, [x16, #{nzcv}]",
    "  add x15, x16, #{xmm}",
    "  stp q0, q1, [x15]",
    "  stp q2, q3, [x15, #32]",
    "  stp q4, q5, [x15, #64]",
    "  stp q6, q7, [x15, #96]",
    "  stp q8, q9, [x15, #128]",
    "  stp q10, q11, [x15, #160]",
    "  stp q12, q13, [x15, #192]",
    "  stp q14, q15, [x15, #224]",
    "  ldr x15, [x17, #{area_stack}]",
    "  sub sp, x15, #{fast_frame_off}",
    "  mrs x1, fpcr",
    "  mrs x2, fpsr",
    "  mov x0, x16",
    "  mov x3, x10",
    "  bl {dispatch}",
    "  brk #0xf120",
    // Return target of `glue::save` when a region entered through `armor_ec_fast_enter`
    // exits back to the dispatcher (direct unlinked exit, L1 miss, trap, poll, x87).
    ".balign 16",
    "armor_reenter_dispatch:",
    "  mrs x15, fpcr",
    "  cbz x15, 30f",
    "  msr fpcr, xzr",
    "30:",
    "  ldr x17, [x18, #{teb_area}]",
    "  ldr x15, [x17, #{area_stack}]",
    "  sub sp, x15, #{fast_frame_off}",
    "  ldr x0, [x17, #{area_state}]",
    "  bl {dispatch_after_fast}",
    "  brk #0xf125",
    // Fast inline x64 callback return to an ARM64EC exit thunk via RAS hit:
    // x16 = EC exit-thunk return PC (right after `blr x16`), x23 = popped RAS_SP,
    // x28 = CpuState*, sp = 16B-aligned guest RSP, all homes & NZCV live.
    // Zero-ping-pong on both `!afp` and `+afp`.
    ".balign 16",
    "armor_ec_ret_fast:",
    "  ldr w14, [x28, #{off_fp_armed}]",
    "  ldr w11, [x28, #{mxcsr}]",
    "  eor w12, w11, #0x1f80",
    "  orr w12, w12, w14, lsr #8",
    "  cbnz w12, armor_ec_fast_exit",
    "  cbz w14, 40f",
    "  str wzr, [x28, #{off_fp_armed}]",
    "  adrp x15, ARMOR_FAST",
    "  ldr w15, [x15, :lo12:ARMOR_FAST]",
    "  tbnz w15, #2, 40f",
    "  msr fpcr, xzr",
    "40:",
    "  str x23, [x28, #{w_ras_sp}]",
    "  add x15, x28, #{w_poll}",
    "  stlur xzr, [x15, #{w_in_sim_from_poll}]",
    "  ldr x17, [x18, #{teb_area}]",
    "  stlrb wzr, [x17]",
    "  ldar w17, [x15]",
    "  cbnz w17, armor_ec_late",
    "  br x16",
    // Fast inline x64 -> EC exit from L1 hit in `glue::exit`:
    // x16 = EC target rip, x28 = CpuState*, sp = guest RSP, all homes live.
    ".balign 16",
    "armor_ec_fast_exit:",
    "  ldr x17, [x18, #{teb_peb}]",
    "  cbz x17, 39f",
    "  ldr x17, [x17, #{peb_ec_bitmap}]",
    "  cbz x17, 39f",
    "  lsr x15, x16, #47",
    "  cbnz x15, 39f",
    "  adrp x15, ARMOR_FAST",
    "  add x15, x15, :lo12:ARMOR_FAST",
    "  ldr x15, [x15, #{fast_ec_limit}]",
    "  sub x15, x16, x15",
    "  tbz x15, #63, 39f",
    "  lsr x15, x16, #15",
    "  ldrb w17, [x17, x15]",
    "  ubfx x15, x16, #12, #3",
    "  lsr w17, w17, w15",
    "  tbz w17, #0, 300f",
    "301:",
    "  ldr w14, [x28, #{off_fp_armed}]",
    // If x87 lazy FP mode is armed (byte +5 = bit 8), leave via slow path so
    // `glue::save` folds x87 FPSR.IOC into `x87_fsw.IE` and restores SSE FPSR.
    "  tbnz w14, #8, 39f",
    "  ldr w11, [x28, #{mxcsr}]",
    // Zero-ping-pong fast exit (both `!afp` and `+afp`): when `mxcsr == 0x1f80`,
    // hardware FPSR already holds all live sticky bits. Skip `mrs`/`msr fpsr`;
    // clear `OFF_FP_ARMED` and reset `FPCR = 0` only when armed on `+afp`.
    "  eor w12, w11, #0x1f80",
    "  cbnz w12, 305f",
    "  cbz w14, 38f",
    "  str wzr, [x28, #{off_fp_armed}]",
    "  adrp x15, ARMOR_FAST",
    "  ldr w15, [x15, :lo12:ARMOR_FAST]",
    "  tbnz w15, #2, 38f",
    "  msr fpcr, xzr",
    "  b 38f",
    "305:",
    "  cbz w14, 31f",
    "  str wzr, [x28, #{off_fp_armed}]",
    "31:",
    "  mrs x9, fpsr",
    "  cbz x9, 32f",
    "  and w12, w9, #1",
    "  orr w11, w11, w12",
    "  and w12, w9, #0x1e",
    "  orr w11, w11, w12, lsl #1",
    "  ubfx w12, w9, #7, #1",
    "  orr w11, w11, w12, lsl #1",
    "32:",
    "  and w12, w11, #0xffc0",
    "  eor w12, w12, #0x1f80",
    "  cbnz w12, 33f",
    "  mov x10, #0",
    "  b 34f",
    "33:",
    "  mov x10, #0",
    "  ubfx w12, w11, #13, #1",
    "  orr w10, w10, w12, lsl #23",
    "  ubfx w12, w11, #14, #1",
    "  orr w10, w10, w12, lsl #22",
    "  ubfx w12, w11, #15, #1",
    "  orr w10, w10, w12, lsl #24",
    "  ubfx w12, w11, #6, #1",
    "  orr w10, w10, w12, lsl #19",
    "  mvn w13, w11",
    "  ubfx w12, w13, #7, #1",
    "  orr w10, w10, w12, lsl #8",
    "  ubfx w12, w13, #8, #1",
    "  orr w10, w10, w12, lsl #15",
    "  ubfx w12, w13, #9, #4",
    "  orr w10, w10, w12, lsl #9",
    "34:",
    "  mrs x12, fpcr",
    "  cmp x12, x10",
    "  b.eq 35f",
    "  msr fpcr, x10",
    "35:",
    "  and w10, w11, #1",
    "  ubfx w12, w11, #2, #4",
    "  orr w10, w10, w12, lsl #1",
    "  ubfx w12, w11, #1, #1",
    "  orr w10, w10, w12, lsl #7",
    "  cmp x9, x10",
    "  b.eq 36f",
    "  msr fpsr, x10",
    "36:",
    // Hardware FPSR now holds all 6 sticky bits of w11; clear `mxcsr[5:0]` when
    // all exceptions are masked so future crossings self-heal onto the fast path.
    "  and w12, w11, #0x1f80",
    "  eor w12, w12, #0x1f80",
    "  cbnz w12, 37f",
    "  and w11, w11, #0xffffffc0",
    "37:",
    "  str w11, [x28, #{mxcsr}]",
    "38:",
    "  str x23, [x28, #{w_ras_sp}]",
    "  add x15, x28, #{w_in_sim}",
    "  stlr xzr, [x15]",
    "  mov x9, x16",
    "  b armor_ec_call",
    "39:",
    "  ldr x30, [x28, #{w_glue_poll}]",
    "  br x30",
    "300:",
    "  adrp x17, ARMOR_NTDLL_REDIR",
    "  add x17, x17, :lo12:ARMOR_NTDLL_REDIR",
    "  ubfx x15, x16, #5, #10",
    "  add x17, x17, x15, lsl #4",
    "  ldar x15, [x17]",
    "  eor x15, x15, x16",
    "  cbnz x15, 39b",
    "  ldr x16, [x17, #8]",
    "  b 301b",
    // From armor_dispatch (x16 = state): load the guest registers, x9 = rip.
    "armor_ec_exit:",
    "  ldr x17, [x16, #{rsp}]",
    "  mov sp, x17",
    "  ldr x9, [x16, #{rip}]",
    "  add x17, x16, #{xmm}",
    "  ldp q0, q1, [x17]",
    "  ldp q2, q3, [x17, #32]",
    "  ldp q4, q5, [x17, #64]",
    "  ldp q6, q7, [x17, #96]",
    "  ldp q8, q9, [x17, #128]",
    "  ldp q10, q11, [x17, #160]",
    "  ldp q12, q13, [x17, #192]",
    "  ldp q14, q15, [x17, #224]",
    "  ldr x8, [x16, #{rax}]",
    "  ldp x0, x1, [x16, #{rcx}]",
    "  ldr x27, [x16, #{rbx}]",
    "  ldr x29, [x16, #{rbp}]",
    "  ldp x25, x26, [x16, #{rsi}]",
    "  ldp x2, x3, [x16, #{r8}]",
    "  ldp x4, x5, [x16, #{r10}]",
    "  ldp x19, x20, [x16, #{r12}]",
    "  ldp x21, x22, [x16, #{r14}]",
    // x9 = EC target, guest registers live: prepare the entry thunk or exit
    // thunk return (x16 = target PC, 16-byte-aligned SP, LR, x4) while still
    // in simulation, then leave simulation and check the doorbell before br.
    "armor_ec_call:",
    "  ldur w16, [x9, #-4]",
    "  movz w17, #0x0200",
    "  movk w17, #0xd63f, lsl #16",
    "  cmp w16, w17",
    "  b.eq 1f",
    "  sxtw x16, w16",
    "  and x16, x16, #-4",
    "  add x16, x9, x16",
    // Entry thunks read x64 stack arguments through x4 = RSP (`ldr x4,
    // [x4, #0x20]` for the fifth); x4 (R10's home) is volatile in the x64 ABI.
    "  mov x4, sp",
    "  tbz x4, #3, 2f",
    // Pop through a copy: SP itself must be 16-byte aligned as a base register.
    "  ldr lr, [x4], #8",
    "  mov sp, x4",
    "  b 4f",
    "2:",
    // Return address stays at [sp] for `ARMOR_X64_RET`'s `ret`; advance x4 past
    // it so entry thunks still read stack arguments 5+ at `[x4, #0x20]`.
    "  add x4, x4, #8",
    "  adrp lr, ARMOR_X64_RET",
    "  ldr lr, [lr, :lo12:ARMOR_X64_RET]",
    "  b 4f",
    "1:",
    "  mov x16, x9",
    "4:",
    "  ldr x17, [x18, #{teb_area}]",
    // Sequentially consistent Store-Release (InSimulation=0) -> Load-Acquire (doorbell)
    // enforces the §5.5 late suspend check without a pipeline-draining `dmb ish`.
    "  stlrb wzr, [x17]",
    "  ldr x17, [x17, #{area_doorbell}]",
    "  ldar w17, [x17]",
    "  cbz w17, 5f",
    ".globl armor_ec_late",
    "armor_ec_late:",
    "  brk #0xf122",
    "5:",
    "  br x16",
    // BeginSimulation: continue ContextAmd64 on a fresh emulator stack.
    ".balign 16",
    "armor_BeginSimulation:",
    "  mov x1, sp",
    "  ldr x17, [x18, #{teb_area}]",
    "  ldr x16, [x17, #{area_stack}]",
    "  sub sp, x16, #{fast_frame_off}",
    "  ldr x0, [x17, #{area_ctx}]",
    "  bl {begin}",
    "  brk #0xf121",
    // ResetToConsistentState prologue (spec §5.1): if SP is outside the
    // emulator stack (e.g. a small fiber stack), switch to the emulator stack
    // before running Rust code so resumable SMC faults don't overflow it.
    ".balign 16",
    "armor_reset_entry:",
    "  ldr x16, [x18, #{teb_area}]",
    "  cbz x16, 1f",
    "  ldp x9, x10, [x16, #{area_stack}]",
    "  cbz x9, 1f",
    // Always reserve `FAST_FRAME_OFF` at the top of `EMU_STACK` so exception
    // handling (especially when `InSimulation == 0`) can never clobber the
    // permanent `glue::save` return frame initialized by `thread_init`.
    "  sub x9, x9, #{fast_frame_off}",
    "  cmp x9, x10",
    "  b.ls 1f",
    "  mov x11, sp",
    "  cmp x11, x10",
    "  b.lo 2f",
    "  cmp x11, x9",
    "  b.ls 1f",
    "2:",
    "  ldrb w12, [x16]",
    "  cbz w12, 3f",
    "  ldr x12, [x16, #{area_state}]",
    "  cbz x12, 3f",
    "  ldr x12, [x12, #{host_sp}]",
    "  add x15, x10, #0x1000",
    "  cmp x12, x15",
    "  b.lo 3f",
    "  cmp x12, x9",
    "  b.hi 3f",
    "  and x9, x12, #-16",
    "3:",
    "  stp x11, x30, [x9, #-16]!",
    "  mov sp, x9",
    "  bl {reset_inner}",
    "  ldp x11, x30, [sp]",
    "  mov sp, x11",
    "  ret",
    "1:",
    "  b {reset_inner}",
    teb_peb = const TEB_PEB,
    peb_ec_bitmap = const PEB_EC_BITMAP,
    teb_area = const TEB_CPU_AREA,
    fast_flags = const offset_of!(ArmorFastGlobals, flags),
    fast_has_reused = const offset_of!(ArmorFastGlobals, has_reused_ptr),
    fast_pub_seq = const offset_of!(ArmorFastGlobals, pub_seq_ptr),
    fast_ec_limit = const offset_of!(ArmorFastGlobals, ec_bitmap_va_limit),
    area_stack = const 0x8,
    area_ctx = const 0x18,
    area_doorbell = const 0x20,
    area_state = const 0x30,
    area_thread = const 0x38,
    wt_exit = const offset_of!(WineThread, c_exit),
    wt_dispatch = const offset_of!(WineThread, c_dispatch),
    wt_ret = const offset_of!(WineThread, c_ret),
    fast_frame_off = const FAST_FRAME_OFF,
    rax = const state::GPR,
    rcx = const state::GPR + 8,
    rbx = const state::GPR + 24,
    rsp = const state::GPR + 32,
    rbp = const state::GPR + 40,
    rsi = const state::GPR + 48,
    r8 = const state::GPR + 64,
    r10 = const state::GPR + 80,
    r12 = const state::GPR + 96,
    r14 = const state::GPR + 112,
    rip = const state::RIP,
    nzcv = const state::NZCV,
    mxcsr = const state::MXCSR,
    host_sp = const state::HOST_SP,
    xmm = const state::XMM,
    w_poll = const off(W_POLL),
    w_in_sim_from_poll = const {
        assert!(off(W_IN_SIM) - off(W_POLL) == 40);
        off(W_IN_SIM) - off(W_POLL)
    },
    w_l1 = const off(W_L1),
    w_glue_poll = const off(W_GLUE_POLL),
    w_ack_epoch = const off(W_ACK_EPOCH),
    w_isb_seq = const off(W_ISB_SEQ),
    w_in_sim = const off(W_IN_SIM),
    w_entered_epoch = const off(W_ENTERED_EPOCH),
    w_ras_epoch = const off(W_RAS_EPOCH),
    w_inexact = const off(W_INEXACT),
    off_fp_armed = const OFF_FP_ARMED,
    w_xpwl = const off(W_XPWL),
    w_ras_sp = const off(W_RAS_SP),
    l1_set_mask = const L1_SET_MASK_BYTES,
    direct_ec_sig_lo = const (armor_runtime::glue::DIRECT_EC_SIG & 0xffff),
    direct_ec_sig_hi = const (armor_runtime::glue::DIRECT_EC_SIG >> 16),
    dispatch = sym armor_dispatch,
    dispatch_after_fast = sym armor_dispatch_after_fast,
    begin = sym armor_begin,
    reset_inner = sym armor_reset_inner,
);

/// Validate that `ec_target` has a committed, non-guard, readable+executable
/// entry-thunk offset at `[ec_target - 4]` (rejecting exit-thunk return word
/// `0xd63f0200`) and that the resolved `entry_thunk_pc` is executable EC code.
fn resolve_direct_ec_entry_thunk(ec_target: u64) -> Option<u64> {
    if ec_target < 4 || ec_target & 3 != 0 || !is_ec_code(ec_target) {
        return None;
    }
    let (_, _, st0, prot0) = crate::syscall::query(ec_target - 4)?;
    if st0 != MEM_COMMIT
        || !is_exec_prot(prot0)
        || !is_readable_prot(prot0)
        || prot0 & PAGE_GUARD != 0
    {
        return None;
    }
    // SAFETY: `[ec_target - 4, ec_target)` is committed, non-guard, readable+exec EC code.
    let w = unsafe { ((ec_target - 4) as *const u32).read_unaligned() };
    // Exit-thunk return (`blr x16` at `[x9, #-4]`): not a function entry thunk.
    if w == 0xd63f_0200 {
        return None;
    }
    let off = ((w as i32) & !3) as i64 as u64;
    let entry_thunk_pc = ec_target.wrapping_add(off);
    if entry_thunk_pc == 0 || entry_thunk_pc & 3 != 0 || !is_ec_code(entry_thunk_pc) {
        return None;
    }
    let (_, _, st1, prot1) = crate::syscall::query(entry_thunk_pc)?;
    if st1 != MEM_COMMIT
        || !is_exec_prot(prot1)
        || !is_readable_prot(prot1)
        || prot1 & PAGE_GUARD != 0
    {
        return None;
    }
    Some(entry_thunk_pc)
}

/// Drop translations of guest code in `[a, a + len)` (frees, icache flushes,
/// file reads into code). Wine calls these outside the simulation.
pub fn invalidate(a: u64, len: usize) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        cache().invalidate_all_native();
        return;
    }
    let hi = a.saturating_add(len as u64);
    // Our own code memory is not guest code (and its lock may be held here).
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    ntdll_redir_clear_if_overlaps(a, hi);
    cache().invalidate_native_range(a, hi);
    cache().invalidate(None, a, hi);
}

/// Drop every translation (`FlushInstructionCacheHeavy(NULL, 0)`, §4.3).
pub fn flush_all() {
    ntdll_redir_clear();
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    cache().invalidate_all_native();
    // Pass this thread's registered state when present so a full flush called
    // inside `drain()` while in simulation acks itself instead of waiting on
    // its own `W_IN_SIM`.
    // SAFETY: TEB and CPU area belong to this thread; EmulatorData[0] holds
    // its registered CpuState after ThreadInit.
    let st = unsafe {
        let a = cpu_area();
        if a.is_null() {
            None
        } else {
            let p = (*a).emulator_data[0] as *mut CpuState;
            (!p.is_null()).then_some(p)
        }
    };
    // SAFETY: `st` is this thread's registered state, or None.
    unsafe { cache().flush_state(st) };
}

/// The guest is about to change the protection of, free, or read a file
/// into `[a, a + len)` (§4.3): give back pages the SMC tracker holds and drop
/// their translations.
pub fn release(a: u64, len: usize) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        cache().invalidate_all_native();
        return;
    }
    let hi = a.saturating_add(len as u64);
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    ntdll_redir_clear_if_overlaps(a, hi);
    pdata_bytes_changed(a, hi);
    cache().invalidate_native_range(a, hi);
    if in_drain() {
        cache().drop_pages(a, hi);
    } else {
        cache().release_pages(a, hi);
    }
}

/// Read guest bytes `[addr, addr + dst.len())` only after verifying every
/// covered page is committed, non-guard, and readable. Used by the PE header
/// hint parser so malformed, uncommitted, or non-PE views never fault.
fn read_pe_bytes(addr: u64, dst: &mut [u8]) -> bool {
    let mut off = 0usize;
    while off < dst.len() {
        let Some(cur) = addr.checked_add(off as u64) else {
            return false;
        };
        let Some((base, size, state, protect)) = crate::syscall::query(cur) else {
            return false;
        };
        if state != MEM_COMMIT || !is_readable_prot(protect) {
            return false;
        }
        let avail = match base.checked_add(size).and_then(|e| e.checked_sub(cur)) {
            Some(a) if a > 0 => a as usize,
            _ => return false,
        };
        let k = avail.min(dst.len() - off);
        // SAFETY: `[cur, cur + k)` is committed, non-guard, and readable.
        unsafe { core::ptr::copy_nonoverlapping(cur as *const u8, dst[off..].as_mut_ptr(), k) };
        off += k;
    }
    true
}

/// Walk `[addr, addr + len)` via `NtQueryVirtualMemory` and collect sorted,
/// coalesced committed non-guard readable VA spans `[start, end)`. Uncommitted,
/// guard, or non-readable gaps are skipped without touching them, and so is a
/// page whose query fails, so one bad page never hides the rest of the image.
fn collect_readable_spans(addr: u64, len: usize) -> Vec<(u64, u64)> {
    collect_readable_spans_with(addr, len, crate::syscall::query)
}

/// Copy `[va, va + dst.len())` into `dst` iff the full range lies wholly inside
/// a single pre-verified readable span in `spans`.
fn read_from_spans(spans: &[(u64, u64)], va: u64, dst: &mut [u8]) -> bool {
    if !span_contains(spans, va, dst.len()) {
        return false;
    }
    if !dst.is_empty() {
        // SAFETY: `[va, va + dst.len())` lies wholly inside a committed, non-guard,
        // readable span recorded by `pdata_build`; a protect that could make it
        // unreadable resets the module and unmap/free drop it.
        unsafe { core::ptr::copy_nonoverlapping(va as *const u8, dst.as_mut_ptr(), dst.len()) };
    }
    true
}

/// Every page of `[a, b)` committed, non-guard, with `ok(protect & 0xff)`.
fn pages_ok(a: u64, b: u64, ok: impl Fn(u32) -> bool) -> bool {
    let mut cur = a;
    while cur < b {
        let Some((base, size, state, protect)) = crate::syscall::query(cur) else {
            return false;
        };
        if state != MEM_COMMIT || protect & PAGE_GUARD != 0 || !ok(protect & 0xff) {
            return false;
        }
        let next = base.saturating_add(size);
        if next <= cur {
            return false;
        }
        cur = next;
    }
    true
}

/// `(SizeOfImage, TimeDateStamp)` of a mapped x86-64 PE32+ image at `base`.
fn pe64_meta(base: u64) -> Option<(u64, u32)> {
    pe64_meta_with(base, read_pe_bytes)
}

/// Index a module, outside `PDATA`. Its `.pdata` must parse from readable
/// pages, code must be immutable (`PAGE_READONLY`/`PAGE_EXECUTE_READ`) and
/// read-only sections (switch tables) non-writable, or a later write could
/// change what a cached proof was derived from without a protect.
/// `Err(true)`: retry after the next protect touching the module (loader
/// relocations, CRT pseudo-relocs, DRM unpacking); `Err(false)`: never.
fn pdata_build(base: u64, end: u64) -> Result<PdBuilt, bool> {
    let readable = collect_readable_spans(base, (end - base) as usize);
    let read = |va: u64, dst: &mut [u8]| read_from_spans(&readable, va, dst);
    let index = armor_pdata::PdataIndex::parse_with_reader(base, read).ok_or(true)?;
    if index.pdata_count == 0 || index.pdata_count as usize > MAX_PDATA_ENTRIES {
        return Err(false);
    }
    let code_ok = index.exec.iter().all(|&(a, b)| {
        pages_ok(base + a as u64, base + b as u64, |p| {
            matches!(p, 0x02 | 0x20)
        })
    });
    let ro_ok = code_ok
        && index
            .readonly
            .iter()
            .all(|&(a, b)| pages_ok(a, b, |p| is_readable_prot(p) && !is_writable_prot(p)));
    if !ro_ok {
        return Err(true);
    }
    Ok(PdBuilt {
        index,
        readable,
        analyzed: SpinLock::new(BTreeMap::new()),
    })
}

/// Globally unique epochs, so a module re-registered at the same address
/// never matches a stale build or analysis.
static PD_EPOCH: AtomicU64 = AtomicU64::new(1);

fn pd_next_epoch() -> u64 {
    PD_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// Forget negative `PEB->Ldr` lookups overlapping `[lo, hi)`.
fn pd_neg_clear(lo: u64, hi: u64) {
    let mut neg = PD_NEG.lock_with(|| {});
    for e in neg.0.iter_mut() {
        if e.1 > lo && e.0 < hi {
            *e = (0, 0);
        }
    }
}

/// Track a mapped x86-64 module; its index is built on the first query.
/// Re-registering the same image at the same address keeps its built index
/// and analyses; overlapping stale modules are evicted.
fn pdata_register(base: u64) -> bool {
    if !PDATA_ENABLED.load(Ordering::Acquire) {
        return false;
    }
    let Some((size, stamp)) = pe64_meta(base) else {
        return false;
    };
    let end = base + size;
    pd_neg_clear(base, end);
    // Evicted modules and outgrown buffers drop after unlocking.
    let mut evicted: Vec<PdataModule> = Vec::with_capacity(4);
    let mut grown: Vec<PdataModule> = Vec::new();
    loop {
        let need = {
            let mut reg = PDATA.lock_with(|| {});
            register_step(
                &mut reg,
                &mut evicted,
                &mut grown,
                base,
                end,
                stamp,
                pd_next_epoch,
            )
        };
        evicted.clear();
        match need {
            RegisterNeed::Done => return true,
            RegisterNeed::Evict => {}
            RegisterNeed::Grow(n) => grown = Vec::with_capacity(n),
        }
    }
}

/// Drop every module overlapping `[lo, hi)` (unmap, free).
fn pdata_drop(lo: u64, hi: u64) {
    pd_neg_clear(lo, hi);
    let mut evicted: Vec<PdataModule> = Vec::with_capacity(8);
    loop {
        let more = {
            let mut reg = PDATA.lock_with(|| {});
            drop_step(&mut reg, &mut evicted, lo, hi)
        };
        evicted.clear();
        if !more {
            break;
        }
    }
}

/// `[lo, hi)` changed (or is about to). Every pending module it touches gets
/// a new epoch and may retry its build; a built one for which `harmful`
/// holds is reset to pending (or dead after `PD_MAX_RESETS`), its index and
/// analyses dropped after unlocking.
fn pdata_touch(lo: u64, hi: u64, harmful: impl Fn(&PdBuilt) -> bool) {
    let mut old: Vec<Arc<PdBuilt>> = Vec::with_capacity(8);
    loop {
        let (more, resets) = {
            let mut reg = PDATA.lock_with(|| {});
            touch_step(&mut reg, &mut old, lo, hi, &harmful, pd_next_epoch)
        };
        if resets != 0 {
            PD_STATS[PD_R].fetch_add(resets as u64, Ordering::Relaxed);
        }
        old.clear();
        if !more {
            break;
        }
    }
}

/// `[a, hi)` is being changed to `prot` (called before and after it
/// applies). Only resets a built module when `prot` makes its code or
/// read-only data writable, or one of its readable spans unreadable;
/// harmless changes (e.g. `.data`, IAT fixups) keep the index.
fn pdata_on_protect(a: u64, hi: u64, prot: u32) {
    pdata_touch(a, hi, |b| protect_is_harmful(b, a, hi, prot));
}

/// Guest bytes in `[lo, hi)` changed without a protect (SMC write handed
/// back, cross-process write + `FlushInstructionCache`, `NotifyMemoryDirty`):
/// reset the modules whose code or read-only data (switch tables) the
/// `.pdata` analysis read there, so no cached frame proof outlives the bytes
/// it was derived from.
fn pdata_bytes_changed(lo: u64, hi: u64) {
    if lo < hi && PDATA_ENABLED.load(Ordering::Acquire) {
        pdata_touch(lo, hi, |b| bytes_changed_is_harmful(b, lo, hi));
    }
}

/// The SMC tracker gave a guest write to `addr` back (a page Armor held
/// read-only though the guest had it writable): code or read-only data on
/// that page may change without a protect, so reset modules covering it.
fn smc_write_fault(addr: u64) -> bool {
    let hit = cache().on_write_fault(addr);
    if hit {
        let lo = addr & !0xfff;
        pdata_bytes_changed(lo, lo.saturating_add(0x1000));
    }
    hit
}

fn pdata_lookup(pc: u64) -> PdLookup {
    let reg = PDATA.lock_with(|| {});
    lookup_module(&reg, pc)
}

/// Publish a build if its module is still pending at `epoch`.
fn pdata_publish(base: u64, epoch: u64, built: Result<PdBuilt, bool>) -> Option<Arc<PdBuilt>> {
    let built = built.map(Arc::new);
    pd_stat(if built.is_ok() { PD_I } else { PD_X });
    let keep = {
        let mut reg = PDATA.lock_with(|| {});
        publish_module(&mut reg, base, epoch, &built)
    };
    drop(built);
    keep
}

/// Walk `PEB->Ldr->InLoadOrderModuleList`, calling `f(DllBase, SizeOfImage)`
/// until it returns `true`. Every read is checked readable first; entries
/// are validated again by whoever registers them.
fn ldr_walk(mut f: impl FnMut(u64, u64) -> bool) {
    let peb = unsafe { *((teb() + TEB_PEB) as *const u64) };
    if peb == 0 {
        return;
    }
    let mut word = [0u8; 8];
    if !read_pe_bytes(peb + 0x18, &mut word) {
        return;
    }
    let ldr = u64::from_le_bytes(word);
    if ldr == 0 {
        return;
    }
    let head = ldr.saturating_add(0x10);
    if !read_pe_bytes(head, &mut word) {
        return;
    }
    let mut cur = u64::from_le_bytes(word);
    for _ in 0..1024 {
        if cur == 0 || cur == head {
            break;
        }
        let mut entry = [0u8; 0x48];
        if !read_pe_bytes(cur, &mut entry) {
            break;
        }
        let rd = |o: usize| {
            let mut w = [0u8; 8];
            w.copy_from_slice(&entry[o..o + 8]);
            u64::from_le_bytes(w)
        };
        let (next, dll_base, size) = (rd(0), rd(0x30), rd(0x40) & 0xffff_ffff);
        if dll_base != 0 && f(dll_base, size) {
            break;
        }
        cur = next;
    }
}

/// `pc` is in no registered module (a missed map notification): register
/// the `PEB->Ldr` image containing it. Called only from `compile()`, never
/// under Wine's `virtual_mutex`; holds no lock while reading guest memory.
/// Misses are remembered per VM run so JIT heaps are walked about once.
fn pdata_discover(pc: u64) -> bool {
    if PD_DISCOVERED.load(Ordering::Relaxed) >= PD_MAX_DISCOVER {
        return false;
    }
    {
        let neg = PD_NEG.lock_with(|| {});
        if neg.0.iter().any(|&(lo, hi)| pc >= lo && pc < hi) {
            return false;
        }
    }
    let Some((run_lo, run_size, _, _)) = crate::syscall::query(pc) else {
        return false;
    };
    PD_DISCOVERED.fetch_add(1, Ordering::Relaxed);
    let mut found = 0u64;
    ldr_walk(|base, size| {
        if pc >= base && pc - base < size {
            found = base;
            true
        } else {
            false
        }
    });
    if found != 0 && pdata_register(found) {
        pd_stat(PD_L);
        return true;
    }
    let run = (run_lo, run_lo.saturating_add(run_size));
    let mut neg = PD_NEG.lock_with(|| {});
    let i = neg.1 % neg.0.len();
    neg.0[i] = run;
    neg.1 = neg.1.wrapping_add(1);
    false
}

/// Lazily resolve whole-function PE `.pdata` stack-escape proof ranges for the
/// function containing `pc`. Each function is analysed at most once per index.
///
/// The module's index is built on its first query (after the loader has
/// finished relocating and protecting it), reset by protects that make its
/// code writable or its spans unreadable, and rebuilt on the next query.
///
/// Lock discipline: `PDATA` is a strict leaf spinlock — never call syscalls,
/// `alloc`, `dealloc`, `PdataIndex::parse_with_reader`, or
/// `armor_pdata::analyze_va_with_reader` while holding `PDATA`, because Wine
/// invokes `NotifyMemoryProtect`/`NotifyMapViewOfSection` while holding its
/// internal `virtual_mutex`.
pub fn pdata_hints(
    pc: u64,
) -> Option<(
    Vec<armor_core::policy::AddrRange>,
    Vec<armor_core::policy::AddrRange>,
)> {
    if !PDATA_ENABLED.load(Ordering::Acquire) {
        return None;
    }
    pd_stat(PD_Q);
    let mut found = pdata_lookup(pc);
    if matches!(found, PdLookup::Miss) {
        pd_stat(PD_N);
        if !pdata_discover(pc) {
            return None;
        }
        found = pdata_lookup(pc);
    }
    let (base, epoch, b) = match found {
        PdLookup::Miss | PdLookup::Skip => return None,
        PdLookup::Built(base, epoch, b) => (base, epoch, b),
        PdLookup::Pending(base, end, epoch) => {
            let b = pdata_publish(base, epoch, pdata_build(base, end))?;
            (base, epoch, b)
        }
    };
    let rva = u32::try_from(pc - base).ok()?;
    {
        let map = b.analyzed.lock_with(|| {});
        if let Some((_, (end, ranges))) = map.range(..=rva).next_back()
            && rva < *end
        {
            let hit = ranges.as_ref().map(Arc::clone);
            drop(map);
            pd_stat(PD_C);
            return hit.map(|h| (h.0.to_vec(), h.1.to_vec()));
        }
    }
    // Fast single-page check via VM_CACHE (~10 ns); readable spans were
    // collected by `pdata_build` and unmaps/protects evict or reset `PDATA`.
    if !crate::syscall::query(pc)
        .is_some_and(|(_, _, state, prot)| state == MEM_COMMIT && is_readable_prot(prot))
    {
        return None;
    }
    let idx = &b.index;
    let read = |va: u64, dst: &mut [u8]| read_from_spans(&b.readable, va, dst);
    // Cap startup decode cost (larger functions bail as `TooBig`).
    let cfg = armor_pdata::Config {
        max_insts: 2_048,
        ..if PDATA_WHOLE.load(Ordering::Acquire) {
            armor_pdata::Config::WHOLE_FRAME
        } else {
            armor_pdata::Config::default()
        }
    };
    let (begin, end, fr, fd) = armor_pdata::analyze_va_with_reader(idx, pc, &read, &cfg)?;
    pd_stat(PD_F);
    // `pc` in a chained (PGO hot/cold split) fragment: also key the result by
    // the fragment's own `.pdata` bounds, or every region there misses the
    // map and re-analyses the whole primary function.
    let frag = if rva < begin || rva >= end {
        idx.lookup_pdata_with_reader(rva, &read)
            .filter(|&(fb, fe, _)| fb <= rva && rva < fe)
    } else {
        None
    };
    // A protect reset the module mid-analysis: the proof may be stale.
    let live = PDATA.lock_with(|| {}).iter().any(|m| {
        m.base == base
            && m.epoch == epoch
            && matches!(&m.state, PdState::Built(x) if Arc::ptr_eq(x, &b))
    });
    if !live {
        return None;
    }
    let has = !fr.is_empty() || !fd.is_empty();
    let out = has.then(|| (fr.clone(), fd.clone()));
    let shared = has.then(|| Arc::new((fr.into_boxed_slice(), fd.into_boxed_slice())));
    let mut frag_entry = frag.map(|(fb, fe, _)| (fb, (fe, shared.clone())));
    let mut primary = Some((begin, (end, shared)));
    let mut dropped: [Option<(u32, Option<PdataRanges>)>; 2] = [None, None];
    {
        let mut map = b.analyzed.lock_with(|| {});
        for (slot, entry) in dropped.iter_mut().zip([&mut primary, &mut frag_entry]) {
            if map.len() >= MAX_PDATA_ANALYZED_PER_MOD {
                break;
            }
            if let Some((k, v)) = entry.take() {
                *slot = map.insert(k, v);
            }
        }
    }
    drop(dropped);
    drop(primary);
    drop(frag_entry);
    out
}

/// Parse PE64 `.rdata` and `/volatileMetadata` hints for a mapped image at
/// `base`, and track it for lazy `.pdata` proofs.
pub fn register_module_hints(base: u64) {
    if base == 0 || CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    let (lo, end) = cache().code_range();
    if base >= lo && base < end {
        return;
    }
    pdata_register(base);
    if let Some(m) = armor_runtime::hints::parse_pe_hints(base, read_pe_bytes)
        && (!m.readonly_ranges.is_empty()
            || !m.metadata_ranges.is_empty()
            || !m.exec_ranges.is_empty()
            || m.unwind_ranges.is_some())
    {
        cache().add_pe_hints(m);
    }
}

/// Register hints for the main `.exe` (`PEB->ImageBaseAddress`) and any DLLs
/// already present in `PEB->Ldr->InLoadOrderModuleList` at `ProcessInit`.
#[inline(never)]
fn scan_loaded_modules() {
    let peb = unsafe { *((teb() + TEB_PEB) as *const u64) };
    if peb == 0 {
        return;
    }
    let mut word = [0u8; 8];
    if read_pe_bytes(peb + 0x10, &mut word) {
        register_module_hints(u64::from_le_bytes(word));
    }
    ldr_walk(|dll_base, _| {
        register_module_hints(dll_base);
        false
    });
}

/// Synchronously transition the code cache out of single-thread TSO mode
/// (e.g. when a writable shared section view is mapped).
pub fn force_multi_thread() {
    if !CACHE.load(Ordering::Acquire).is_null() {
        cache().force_multi_thread(None);
    }
}

/// Drop PE hints (and cached translations if present) for an unmapped view.
pub fn unregister_module_hints_at(addr: u64) {
    if addr == 0 || CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    pdata_drop(addr, addr.saturating_add(1));
    if let Some((base, end)) = cache().remove_pe_hints_at(addr) {
        cache().invalidate(None, base, end);
    }
}

/// Drop PE hints overlapping a freed memory range (`NotifyMemoryFree`).
pub fn unregister_module_hints_free(addr: u64, len: usize) {
    if addr == 0 || CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        pdata_drop(addr, addr.saturating_add(1));
        let _ = cache().remove_pe_hints_at(addr);
    } else {
        let hi = addr.saturating_add(len as u64);
        pdata_drop(addr, hi);
        let _ = cache().remove_pe_hints_range(addr, hi);
    }
}

/// `NotifyMemoryProtect(after = 0)` (§4.3).
pub fn begin_protect(a: u64, len: usize, prot: u32) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        cache().invalidate_all_native();
        return;
    }
    let hi = a.saturating_add(len as u64);
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    ntdll_redir_clear_if_overlaps(a, hi);
    pdata_on_protect(a, hi, prot);
    cache().invalidate_native_range(a, hi);
    // Any protection other than plain readable non-writable (`PAGE_READONLY` /
    // `PAGE_EXECUTE_READ` without `PAGE_GUARD`) breaks `PROOF_READONLY_PAGE`
    // and dead-load-eliminated static RO jump tables (`B1a`).
    let breaks_ro = !matches!(prot & 0xff, 0x02 | 0x20) || (prot & 0x100) != 0;
    if breaks_ro {
        cache().invalidate_readonly_hints(a, hi);
    }
    cache().begin_protect(a, hi, in_drain());
}

/// `NotifyMemoryProtect(after = 1)` (§4.3).
pub fn end_protect(a: u64, len: usize, ok: bool, prot: u32) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        if ok {
            cache().invalidate_all_native();
        }
        return;
    }
    let hi = a.saturating_add(len as u64);
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    let writable_new = matches!(prot & 0xff, 0x04 | 0x08 | 0x40 | 0x80);
    let breaks_ro = !matches!(prot & 0xff, 0x02 | 0x20) || (prot & 0x100) != 0;
    if ok {
        ntdll_redir_clear_if_overlaps(a, hi);
        pdata_on_protect(a, hi, prot);
        cache().invalidate_native_range(a, hi);
        if breaks_ro {
            cache().invalidate_readonly_hints(a, hi);
        }
    }
    cache().end_protect(a, hi, ok, writable_new, in_drain());
}

/// `NotifyMemoryAlloc(after = 0)` for a `MEM_COMMIT` at a given address
/// (§4.3): a protect over pages that may already hold code (V8 flips its JIT
/// pages W^X this way).
pub fn begin_commit(a: u64, len: usize) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        cache().invalidate_all_native();
        return;
    }
    let hi = a.saturating_add(len as u64);
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    cache().invalidate_native_range(a, hi);
    cache().begin_commit(a, hi);
}

/// `NotifyMemoryAlloc(after = 1)` for that commit (also on failure).
pub fn end_commit(a: u64, len: usize, ok: bool, prot: u32) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        if ok {
            cache().invalidate_all_native();
        }
        return;
    }
    let hi = a.saturating_add(len as u64);
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    let writable_new = matches!(prot & 0xff, 0x04 | 0x08 | 0x40 | 0x80);
    let breaks_ro = !matches!(prot & 0xff, 0x02 | 0x20) || (prot & 0x100) != 0;
    if ok {
        ntdll_redir_clear_if_overlaps(a, hi);
        pdata_on_protect(a, hi, prot);
        cache().invalidate_native_range(a, hi);
        if breaks_ro {
            cache().invalidate_readonly_hints(a, hi);
        }
    }
    cache().end_commit(a, hi, ok, writable_new, in_drain());
}

/// `BTCpu64FlushInstructionCache` / `FlushInstructionCacheHeavy` for a non-zero
/// range (§4.3): clear any cross-process write hold and drop translations.
pub fn flush_icache_range(a: u64, len: usize) {
    if CACHE.load(Ordering::Acquire).is_null() {
        return;
    }
    if len == 0 {
        cache().invalidate_all_native();
        return;
    }
    let hi = a.saturating_add(len as u64);
    let (lo, end) = cache().code_range();
    if a < end && hi > lo {
        return;
    }
    // Another process may have written these bytes (no protect, no fault):
    // stale `.pdata` proofs go here, `.rdata`/metadata ones in the cache.
    ntdll_redir_clear_if_overlaps(a, hi);
    pdata_bytes_changed(a, hi);
    cache().invalidate_native_range(a, hi);
    cache().flush_icache_range(a, hi);
}

/// `IsProcessorFeaturePresent` (`PF_*`) for the CPU in `armor_core::cpuid`.
pub fn feature_present(pf: u32) -> bool {
    feature_present_for(pf, AVX_ENABLED.load(Ordering::Acquire))
}

/// `SYSTEM_CPU_INFORMATION` for the same CPU: AMD64, CPU_FEATURE_* bits
/// (Wine `include/winternl.h`) from the same table.
///
/// # Safety
/// `info` points at a `SYSTEM_CPU_INFORMATION`.
pub unsafe fn update_processor_information(info: PVOID) {
    const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
    let bits = processor_feature_bits(AVX_ENABLED.load(Ordering::Acquire));
    let ptr = info as *mut u8;
    // SAFETY: the caller's SYSTEM_CPU_INFORMATION: architecture, level, revision,
    // maximum processors (kept), feature bits.
    unsafe {
        (ptr as *mut u16).write_unaligned(PROCESSOR_ARCHITECTURE_AMD64);
        (ptr.add(2) as *mut u16).write_unaligned(6);
        (ptr.add(4) as *mut u16).write_unaligned(0);
        (ptr.add(8) as *mut u32).write_unaligned(bits);
    }
}

const TEB_STACK_BASE: usize = 0x8;
const TEB_STACK_LIMIT: usize = 0x10;
const TEB_DEALLOC_STACK: usize = 0x1478;

/// Finish an SMC write-fault recovery after copying `arm` to the emulator stack
/// and re-arming the thread/fiber's last stack guard page (spec §8 `fiber_smc`).
///
/// # Safety
/// `a` is this thread's CPU area, `arm` points to a readable `ARM64_NT_CONTEXT`,
/// and `guard_page` is `TEB.DeallocationStack + 0x1000` strictly below `arm.Sp`.
#[inline(never)]
unsafe fn resume_smc_restore_guard(
    a: *mut CpuArea,
    arm: *const u8,
    pc: u64,
    smc_addr: u64,
    guard_page: u64,
    prev: u8,
) -> ! {
    #[repr(C, align(16))]
    struct ArmCtx([u8; ARM_CTX_SIZE]);
    let mut copy = ArmCtx([0; ARM_CTX_SIZE]);
    // SAFETY: `arm` is a valid `ARM64_NT_CONTEXT` (possibly residing on `guard_page`).
    unsafe { core::ptr::copy_nonoverlapping(arm, copy.0.as_mut_ptr(), ARM_CTX_SIZE) };
    let (lo, hi) = cache().code_range();
    if (lo..hi).contains(&pc)
        && let Some(r) = cache().index().region_at(pc)
        && r.inst_count() > 1
        && r.overlaps_guest(smc_addr, smc_addr.saturating_add(16))
        && let (Some(stub), Some(rip)) = (r.fault_stub(pc), r.guest_pc_at(pc))
    {
        cache().mark_single(rip);
        // SAFETY: this thread's CPU area and local context copy.
        unsafe {
            (*a).emulator_data[3] = 1;
            (copy.0.as_mut_ptr().add(ARM_PC) as *mut u64).write_unaligned(stub);
        }
    }
    // Re-arm the guard page and TEB.StackLimit now that `arm` is safely on the emulator stack.
    let _ = crate::syscall::protect(guard_page, 4096, PAGE_READWRITE | PAGE_GUARD);
    let t = teb();
    // SAFETY: current thread's TEB; StackLimit sits at +0x10.
    unsafe {
        let lim = (t + TEB_STACK_LIMIT) as *mut u64;
        if *lim < guard_page + 4096 {
            *lim = guard_page + 4096;
        }
        (*a).in_syscall_callback = prev;
        crate::syscall::nt_continue(copy.0.as_mut_ptr());
    }
    fatal("NtContinue failed", pc, "smc-guard");
}

#[cold]
#[inline(never)]
unsafe fn resume_ras_restore_guard(
    a: *mut CpuArea,
    arm: *const u8,
    pc: u64,
    new_x23: u64,
    guard_page: u64,
    prev: u8,
) -> ! {
    #[repr(C, align(16))]
    struct ArmCtx([u8; ARM_CTX_SIZE]);
    let mut copy = ArmCtx([0; ARM_CTX_SIZE]);
    // SAFETY: `arm` is a valid `ARM64_NT_CONTEXT` (possibly residing on `guard_page`).
    unsafe {
        core::ptr::copy_nonoverlapping(arm, copy.0.as_mut_ptr(), ARM_CTX_SIZE);
        (copy.0.as_mut_ptr().add(ARM_X0 + 8 * 23) as *mut u64).write_unaligned(new_x23);
    }
    let _ = crate::syscall::protect(guard_page, 4096, PAGE_READWRITE | PAGE_GUARD);
    let t = teb();
    // SAFETY: current thread's TEB; StackLimit sits at +0x10.
    unsafe {
        let lim = (t + TEB_STACK_LIMIT) as *mut u64;
        if *lim < guard_page + 4096 {
            *lim = guard_page + 4096;
        }
        (*a).in_syscall_callback = prev;
        crate::syscall::nt_continue(copy.0.as_mut_ptr());
    }
    fatal("NtContinue failed", pc, "ras-guard");
}

/// Validate a Wine `setup_raise_exception` frame at `cand` built for an SMC
/// write fault in translated code `[lo, hi)`.
///
/// # Safety
/// `[guard_page + 0x1000, stack_base)` is committed readable stack memory.
unsafe fn check_outer_smc_frame(
    cand: u64,
    guard_page: u64,
    stack_base: u64,
    lo: u64,
    hi: u64,
) -> Option<(*const u8, u64, u64, u64)> {
    // SAFETY: `validate_outer_jit_av_frame` bounds-checks `[cand, cand + WINE_EXC_FRAME_SIZE)`
    // inside `[guard_page + 0x1000, stack_base)` before invoking the readers.
    let (pc1, info0, info1) = validate_outer_jit_av_frame(
        cand,
        guard_page,
        stack_base,
        lo,
        hi,
        true,
        |addr| Some(unsafe { (addr as *const u32).read_unaligned() }),
        |addr| Some(unsafe { (addr as *const u64).read_unaligned() }),
    )?;
    Some((cand as *const u8, pc1, info0, info1))
}

/// Recover an SMC write fault that Wine converted into `STATUS_STACK_OVERFLOW`
/// on a small fiber/thread stack (spec §8 `fiber_smc`):
/// - When guest headroom < `0x470`, `virtual_setup_exception` clears the last
///   guard page and overwrites `ExceptionCode` to `0xC000_00FD` while leaving
///   `pc` in translated code and `ExceptionInformation[0..1]` intact.
/// - When `0x470 <= headroom < ~0xb80`, `setup_raise_exception` succeeds above
///   the guard page and `KiUserExceptionDispatcher`/`dispatch_emulation` hits
///   the guard page while `InSimulation` is still 1; the outer SMC frame sits
///   just above the guard page.
///
/// # Safety
/// Called from `armor_reset_inner` on the emulator stack with Wine's `rec` and `arm`.
#[inline(never)]
unsafe fn try_recover_smc_stack_overflow(
    a: *mut CpuArea,
    rec: *const u8,
    arm: *const u8,
    addr: u64,
    pc: u64,
    lo: u64,
    hi: u64,
) {
    let t = teb();
    // SAFETY: current thread's TEB.
    let (stack_base, dealloc) = unsafe {
        (
            *((t + TEB_STACK_BASE) as *const u64),
            *((t + TEB_DEALLOC_STACK) as *const u64),
        )
    };
    let Some(guard_page) = dealloc.checked_add(4096) else {
        return;
    };
    let Some(min_committed) = guard_page.checked_add(4096) else {
        return;
    };
    if dealloc == 0 || stack_base <= min_committed {
        return;
    }

    if (lo..hi).contains(&pc) {
        // Direct conversion in `virtual_setup_exception`: guest RSP is still above `guard_page`.
        // SAFETY: `arm` and `rec` are valid Wine exception structures.
        let (arm_sp, info0) = unsafe {
            (
                (arm.add(ARM_SP) as *const u64).read_unaligned(),
                (rec.add(0x20) as *const u64).read_unaligned(),
            )
        };
        if arm_sp >= min_committed {
            // Guard-page RAS overflow on a tight fiber stack (< 0x470 headroom):
            // check before SMC so `x23` slides and retries cleanly.
            // SAFETY: `arm` is valid; `x28` is this thread's live `CpuState`.
            let st_ptr = unsafe { (arm.add(ARM_X0 + 8 * 28) as *const u64).read_unaligned() }
                as *mut CpuState;
            // SAFETY: `pc` is in `[lo, hi)` and `st_ptr` is this thread's `CpuState`.
            if let Some(new_x23) =
                unsafe { armor_runtime::thread::handle_ras_guard_fault(pc, addr, st_ptr, 4096) }
            {
                // SAFETY: this thread's CPU area.
                let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
                // SAFETY: `arm` is valid and `arm_sp >= guard_page + 4096`.
                unsafe { resume_ras_restore_guard(a, arm, pc, new_x23, guard_page, prev) };
            }
            if info0 == 1 {
                // SAFETY: this thread's CPU area.
                let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
                if smc_write_fault(addr) {
                    // SAFETY: `arm` is valid and `arm_sp >= guard_page + 4096`.
                    unsafe { resume_smc_restore_guard(a, arm, pc, addr, guard_page, prev) };
                }
                // SAFETY: restore previous callback flag.
                unsafe { (*a).in_syscall_callback = prev };
            }
        }
        return;
    }

    // Nested stack overflow in Wine's exception trampoline while still in simulation.
    // SAFETY: this thread's CPU area.
    if unsafe { (*a).in_simulation } == 0 || !(guard_page..min_committed).contains(&addr) {
        return;
    }
    // SAFETY: `arm` is a valid `ARM64_NT_CONTEXT` and `[min_committed, stack_base)` is committed.
    let found = unsafe {
        let x0 = (arm.add(ARM_X0) as *const u64).read_unaligned();
        let x2 = (arm.add(ARM_X0 + 8 * 2) as *const u64).read_unaligned();
        let x19 = (arm.add(ARM_X0 + 8 * 19) as *const u64).read_unaligned();
        let x21 = (arm.add(ARM_X0 + 8 * 21) as *const u64).read_unaligned();
        (x0 == x2.wrapping_add(WINE_EXC_REC_OFF))
            .then(|| check_outer_smc_frame(x2, guard_page, stack_base, lo, hi))
            .flatten()
            .or_else(|| {
                (x21 == x19.wrapping_add(WINE_EXC_REC_OFF))
                    .then(|| check_outer_smc_frame(x19, guard_page, stack_base, lo, hi))
                    .flatten()
            })
            .or_else(|| {
                let scan_hi = min_committed
                    .saturating_add(4096)
                    .min(stack_base)
                    .saturating_sub(WINE_EXC_FRAME_SIZE);
                let mut cand = min_committed;
                while cand <= scan_hi {
                    if let Some(hit) = check_outer_smc_frame(cand, guard_page, stack_base, lo, hi) {
                        return Some(hit);
                    }
                    cand += 16;
                }
                None
            })
    };
    if let Some((arm1, pc1, info0, fault_addr)) = found {
        // Check RAS guard-page overflow/underflow first (supports both read and write AVs).
        // SAFETY: `arm1` is validated on committed stack above `guard_page`.
        let st_ptr = unsafe { (arm1.add(ARM_X0 + 8 * 28) as *const u64).read_unaligned() }
            as *mut CpuState;
        // SAFETY: `pc1` is in `[lo, hi)` and `st_ptr` is this thread's live `CpuState`.
        if let Some(new_x23) =
            unsafe { armor_runtime::thread::handle_ras_guard_fault(pc1, fault_addr, st_ptr, 4096) }
        {
            // SAFETY: this thread's CPU area.
            let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
            // SAFETY: `arm1` is validated on committed stack above `guard_page`.
            unsafe { resume_ras_restore_guard(a, arm1, pc1, new_x23, guard_page, prev) };
        }
        if info0 == 1 {
            // SAFETY: this thread's CPU area.
            let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
            if smc_write_fault(fault_addr) {
                // SAFETY: `arm1` is validated on committed stack above `guard_page`.
                unsafe { resume_smc_restore_guard(a, arm1, pc1, fault_addr, guard_page, prev) };
            }
            // SAFETY: restore previous callback flag.
            unsafe { (*a).in_syscall_callback = prev };
        }
    }
}

/// `ResetToConsistentState` (spec §5.1): switch to the emulator stack if
/// needed and dispatch the exception.
#[inline(always)]
pub fn reset_to_consistent_state(rec: PVOID, x64: PVOID, arm: PVOID) -> NTSTATUS {
    let st: u64;
    // SAFETY: `armor_reset_entry` preserves callee-saved registers and calls `armor_reset_inner`.
    unsafe {
        asm!(
            "bl armor_reset_entry",
            inout("x0") rec as u64 => st,
            in("x1") x64 as u64,
            in("x2") arm as u64,
            clobber_abi("C"),
        );
    }
    st as u32 as NTSTATUS
}

/// The last exceptions `ResetToConsistentState` saw, any thread: `(tid << 32 | code, native pc)`.
static EXC_RING: [(AtomicU64, AtomicU64); 64] =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 64];
static EXC_NEXT: AtomicUsize = AtomicUsize::new(0);
static STACK_REPORTED: AtomicBool = AtomicBool::new(false);
/// Code addresses found on the reported guest stack, by count.
static STACK_WORDS: armor_runtime::sampler::Table<4096, 0> = armor_runtime::sampler::Table::new();
/// Per thread (its tid's slot; a collision only mislabels a diagnostic): the exception that began its current nest of
/// exceptions, `(tid, code, guest pc, sp)`, and the last exception's sp (`armor_arm64ec_pure::stack::starts_nest`).
/// A nest that recurses until the stack overflows (Wine's dispatcher re-raising, a handler faulting) pushes its first
/// exception out of [`EXC_RING`] long before the report; this keeps it.
struct NestSlot {
    tid: AtomicU64,
    code: AtomicU64,
    pc: AtomicU64,
    sp: AtomicU64,
    last_sp: AtomicU64,
}
static NESTS: [NestSlot; 32] = [const {
    NestSlot {
        tid: AtomicU64::new(0),
        code: AtomicU64::new(0),
        pc: AtomicU64::new(0),
        sp: AtomicU64::new(0),
        last_sp: AtomicU64::new(0),
    }
}; 32];

fn note_exception(code: u64, pc: u64, sp: u64) {
    let t = tid();
    let e = &EXC_RING[EXC_NEXT.fetch_add(1, Ordering::Relaxed) % EXC_RING.len()];
    e.0.store((t << 32) | (code & 0xffff_ffff), Ordering::Relaxed);
    e.1.store(pc, Ordering::Relaxed);
    let n = &NESTS[t as usize % NESTS.len()];
    let prev = if n.tid.load(Ordering::Relaxed) == t {
        n.last_sp.load(Ordering::Relaxed)
    } else {
        0
    };
    if armor_arm64ec_pure::stack::starts_nest(prev, sp) {
        n.tid.store(t, Ordering::Relaxed);
        n.code.store(code, Ordering::Relaxed);
        n.pc.store(pc, Ordering::Relaxed);
        n.sp.store(sp, Ordering::Relaxed);
    }
    n.last_sp.store(sp, Ordering::Relaxed);
}

/// MH Rise used up its 8 MiB main-thread stack under FEX and Armor alike (Wine: `virtual_setup_exception stack
/// overflow`), Far Cry 4 its 1 MiB one in the loader. The first time an exception arrives with less than a quarter
/// of a guest stack left (at most 1 MiB, `armor_arm64ec_pure::stack::low`), log what is eating it: the exception that
/// began this thread's nest, its recent exceptions and the code addresses most often on the stack (a recursion's
/// return addresses, or nested exception frames' return points). Once per process; costs two loads per exception
/// before.
fn stack_low_check(code: u64, pc: u64, sp: u64) {
    let t = teb();
    // SAFETY: this thread's TEB.
    let (base, dealloc) = unsafe {
        (
            *((t + TEB_STACK_BASE) as *const u64),
            *((t + TEB_DEALLOC_STACK) as *const u64),
        )
    };
    if dealloc == 0
        || sp <= dealloc
        || sp > base
        || !armor_arm64ec_pure::stack::low(base - dealloc, sp - dealloc)
        || STACK_REPORTED.swap(true, Ordering::AcqRel)
    {
        return;
    }
    stack_low_report(code, pc, sp, base, dealloc);
}

/// `module+offset` (`[anon]@addr` for unnamed memory) of a guest address; for Armor's translated code, of the guest
/// instruction it runs.
fn code_label(a: u64) -> alloc::string::String {
    use alloc::format;
    let (lo, hi) = cache().code_range();
    let a = if (lo..hi).contains(&a) {
        match cache().index().region_at(a).and_then(|r| r.guest_pc_at(a)) {
            Some(g) => g,
            None => return format!("jit@{a:#x}"),
        }
    } else {
        a
    };
    match sample_region(a) {
        Some(r) if r.start <= a && a < r.end => match mapped_name(r.alloc) {
            Some(m) => format!("{m}+{:#x}", a - r.alloc),
            None => format!("[anon]@{a:#x}"),
        },
        _ => format!("{a:#x}"),
    }
}

/// `ARMOR_FAULT_DUMP=1`: the first [`FAULT_DUMP_MAX`] guest access violations of a process, with the guest code
/// around them, the registers and the stack. MH Rise's hook on `NtQueryAttributesFile` reads `[0+8]` four bytes
/// after the target of its own `RtlUnwind`: which register is null, and why, needs the bytes. Off: one load.
static FAULT_DUMP: AtomicU32 = AtomicU32::new(u32::MAX);
const FAULT_DUMP_MAX: u32 = 8;

fn fault_dump(st: &CpuState, at: u64, params: &[u64]) {
    let mut n = FAULT_DUMP.load(Ordering::Relaxed);
    if n == u32::MAX {
        n = if super::env_string("ARMOR_FAULT_DUMP").as_deref() == Some("1") {
            0
        } else {
            FAULT_DUMP_MAX
        };
        FAULT_DUMP.store(n, Ordering::Relaxed);
    }
    if n >= FAULT_DUMP_MAX || FAULT_DUMP.fetch_add(1, Ordering::Relaxed) >= FAULT_DUMP_MAX {
        return;
    }
    fault_dump_report(st, at, params);
}

#[cold]
#[inline(never)]
fn fault_dump_report(st: &CpuState, at: u64, params: &[u64]) {
    use alloc::format;
    use alloc::string::String;
    use core::fmt::Write;
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    let readable = |p: u64| {
        crate::syscall::query(p).is_some_and(|(_, _, state, prot)| {
            state == MEM_COMMIT && prot & 0x66 != 0 && prot & 0x100 == 0
        })
    };
    let (pid, name) = super::process();
    let (rw, addr) = (
        params.first().copied().unwrap_or(0),
        params.get(1).copied().unwrap_or(0),
    );
    let mut out = format!(
        "armor: fault proc={name} pid={pid} tid={} code=0xc0000005 at={} rw={rw} addr={addr:#x}\n",
        tid(),
        code_label(at)
    );
    // 64 bytes before the faulting instruction and 32 from it (fewer where the code isn't executable memory).
    let mut b = [0u8; 96];
    let before = (1..=64u64)
        .rev()
        .find(|&k| fetch(at - k, &mut b[..1]) == 1)
        .unwrap_or(0);
    let got = fetch(at - before, &mut b);
    let _ = write!(out, "armor: fault bytes from {}:", code_label(at - before));
    for (i, x) in b[..got].iter().enumerate() {
        let _ = write!(
            out,
            "{}{x:02x}",
            if i as u64 == before { " | " } else { " " }
        );
    }
    out.push('\n');
    out.push_str("armor: fault regs");
    for (r, v) in NAMES.iter().zip(st.gpr.iter()) {
        let _ = write!(out, " {r}={v:#x}");
    }
    out.push('\n');
    // The stack words above RSP: return addresses and saved registers.
    out.push_str("armor: fault stack");
    let sp = st.gpr[4];
    for i in 0..24u64 {
        let w = sp + 8 * i;
        if !readable(w) {
            break;
        }
        // SAFETY: committed, readable, non-guard memory of this process.
        let v = unsafe { (w as *const u64).read() };
        let exec = crate::syscall::query(v)
            .is_some_and(|(_, _, state, prot)| state == MEM_COMMIT && is_exec_prot(prot));
        let shown: String = if exec {
            code_label(v)
        } else {
            format!("{v:#x}")
        };
        let _ = write!(out, " +{:#x}={shown}", 8 * i);
    }
    out.push('\n');
    super::log_bytes(out.as_bytes());
}

#[cold]
#[inline(never)]
fn stack_low_report(code: u64, pc: u64, sp: u64, base: u64, dealloc: u64) {
    use alloc::format;
    use alloc::string::String;
    let label = code_label;
    let (pid, name) = super::process();
    let mut out = format!(
        "armor: guest stack low proc={name} pid={pid} tid={} code={code:#x} at={} sp={sp:#x} used={} KiB of {} KiB\n",
        tid(),
        label(pc),
        (base - sp) >> 10,
        (base - dealloc) >> 10
    );
    // The exception that began this thread's nest: what the recursion re-raises on top of is usually the cause.
    let n = &NESTS[tid() as usize % NESTS.len()];
    if n.tid.load(Ordering::Relaxed) == tid() {
        let at = n.sp.load(Ordering::Relaxed);
        out.push_str(&format!(
            "armor: guest stack low nest_start: {:#x}@{} sp={at:#x} ({} KiB above this one)\n",
            n.code.load(Ordering::Relaxed) & 0xffff_ffff,
            label(n.pc.load(Ordering::Relaxed)),
            at.saturating_sub(sp) >> 10
        ));
    }
    // This thread's recent exceptions (code@guest address), most frequent first.
    let me = tid() << 32;
    let mut recent: Vec<(String, u32)> = Vec::new();
    for e in &EXC_RING {
        let (k, p) = (e.0.load(Ordering::Relaxed), e.1.load(Ordering::Relaxed));
        if k & !0xffff_ffff != me {
            continue;
        }
        let what = format!("{:#x}@{}", k & 0xffff_ffff, label(p));
        match recent.iter_mut().find(|r| r.0 == what) {
            Some(r) => r.1 += 1,
            None => recent.push((what, 1)),
        }
    }
    recent.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    out.push_str("armor: guest stack low recent_exceptions:");
    for (what, n) in recent.iter().take(8) {
        out.push_str(&format!(" {what}:{n}"));
    }
    out.push('\n');
    // Code addresses on the used stack: module images (Wine maps them at 0x6f.._....) and low exe/anon code.
    let words = ((base - sp) / 8).min(4 << 20);
    for i in 0..words {
        // SAFETY: [sp, base) is this thread's committed stack.
        let v = unsafe { ((sp + 8 * i) as *const u64).read() };
        if (0x1_0000_0000..0x8_0000_0000).contains(&v)
            || (0x6f00_0000_0000..0x7000_0000_0000).contains(&v)
        {
            STACK_WORDS.record(v);
        }
    }
    out.push_str(&format!(
        "armor: guest stack low top_code_on_stack ({words} words):"
    ));
    let mut shown = 0;
    for (v, n) in STACK_WORDS.top(64) {
        let exec = crate::syscall::query(v)
            .is_some_and(|(_, _, state, prot)| state == MEM_COMMIT && is_exec_prot(prot));
        if exec && shown < 12 {
            out.push_str(&format!(" {}:{n}", label(v)));
            shown += 1;
        }
    }
    out.push('\n');
    super::log_bytes(out.as_bytes());
}

#[unsafe(no_mangle)]
unsafe extern "C" fn armor_reset_inner(rec: PVOID, x64: PVOID, arm: PVOID) -> NTSTATUS {
    let arm = arm as *mut u8;
    // SAFETY: Wine passes the exception record and its native context.
    let (code, addr, pc) = unsafe {
        let r = rec as *const u8;
        (
            (r as *const u32).read_unaligned() as u64,
            (r.add(0x28) as *const u64).read_unaligned(),
            (arm.add(ARM_PC) as *const u64).read_unaligned(),
        )
    };
    // SAFETY: Wine's native context.
    let sp = unsafe { (arm.add(ARM_SP) as *const u64).read_unaligned() };
    note_exception(code, pc, sp);
    stack_low_check(code, pc, sp);
    trace("exception", code, pc);
    trace("  addr", addr, 0);
    let a = cpu_area();
    if pc == label!("armor_ec_late") as u64 {
        // Case 2: clear the doorbell and continue at the EC target in x16.
        // The direct NtContinue is a syscall with InSimulation = 0, so Wine
        // suspends the thread there first with SP aligned and LR/x4 ready.
        // SAFETY: this thread's CPU area and doorbell; then the native context.
        unsafe {
            *(*a).suspend_doorbell = 0;
            let dst = (arm.add(ARM_X0 + 8 * 16) as *const u64).read_unaligned();
            (arm.add(ARM_PC) as *mut u64).write_unaligned(dst);
            crate::syscall::nt_continue(arm);
        }
        fatal("NtContinue failed", pc, "late doorbell");
    }
    let (lo, hi) = cache().code_range();
    // Guard-page RAS overflow/underflow (`x23 = RAS_SP`): check BEFORE SMC.
    if code == 0xC000_0005
        && ((lo..hi).contains(&pc) || pc == label!("armor_ec_ras_push_site") as u64)
    {
        // SAFETY: `arm` is Wine's native context; `x28` is this thread's `CpuState`.
        let st_ptr =
            unsafe { (arm.add(ARM_X0 + 8 * 28) as *const u64).read_unaligned() } as *mut CpuState;
        // SAFETY: `pc` is inside our code cache and `st_ptr` is this thread's `CpuState`.
        if let Some(new_x23) =
            unsafe { armor_runtime::thread::handle_ras_guard_fault(pc, addr, st_ptr, 4096) }
        {
            // SAFETY: update `x23` in the native context and retry `pc`.
            unsafe {
                (arm.add(ARM_X0 + 8 * 23) as *mut u64).write_unaligned(new_x23);
                crate::syscall::nt_continue(arm);
            }
            fatal("NtContinue failed", pc, "ras-guard");
        }
    }
    // Case 5 (§4.2): a write to a page the SMC tracker holds read-only, from
    // any PC. The tracker gives the page back and drops its translations;
    // the write then retries.
    // SAFETY: Wine's record: information[0] = 1 for a write.
    if code == 0xC000_0005
        && unsafe { ((rec as *const u8).add(0x20) as *const u64).read_unaligned() } == 1
    {
        // SAFETY: this thread's CPU area.
        let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
        // A small patch store from translated code (JIT call-site patching,
        // §4.2a): finish it here and step over it; the page stays protected
        // and only the regions over the written bytes drop.
        if (lo..hi).contains(&pc) {
            let regs = arm.wrapping_add(ARM_X0) as *mut [u64; 32];
            // SAFETY: x0..x30 and Sp are 32 consecutive words of the context.
            let mut r = unsafe { regs.read_unaligned() };
            // SAFETY: `r` is the faulting thread's register file at `pc`.
            if let Some(w) = unsafe { cache().on_patch_fault(addr, pc, &mut r) } {
                pdata_bytes_changed(w.start, w.end);
                // SAFETY: the native context; resume after the emulated store.
                unsafe {
                    regs.write_unaligned(r);
                    (arm.add(ARM_PC) as *mut u64).write_unaligned(pc + 4);
                    (*a).in_syscall_callback = prev;
                    crate::syscall::nt_continue(arm);
                }
                fatal("NtContinue failed", pc, "smc patch");
            }
        }
        if smc_write_fault(addr) {
            // Inline SMC: the store rewrote its own region. Resume at its
            // recovery stub instead (exact state before the store); the
            // dispatcher reruns the store as a one-instruction region.
            // Only when the written bytes (up to 16 from `addr`) are this
            // region's own and the region has more than the store.
            if (lo..hi).contains(&pc)
                && let Some(r) = cache().index().region_at(pc)
                && r.inst_count() > 1
                && r.overlaps_guest(addr, addr.saturating_add(16))
                && let (Some(stub), Some(rip)) = (r.fault_stub(pc), r.guest_pc_at(pc))
            {
                cache().mark_single(rip);
                // SAFETY: this thread's CPU area; the native context.
                unsafe {
                    (*a).emulator_data[3] = 1;
                    (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
                }
            }
            // SAFETY: as above; continue the native context.
            unsafe {
                (*a).in_syscall_callback = prev;
                crate::syscall::nt_continue(arm);
            }
            fatal("NtContinue failed", pc, "smc");
        }
        // SAFETY: as above.
        unsafe { (*a).in_syscall_callback = prev };
    }
    if code == STATUS_STACK_OVERFLOW {
        // SAFETY: on the emulator stack; checks and recovers false stack overflows
        // triggered by Wine's exception frame on small fiber/thread stacks.
        unsafe { try_recover_smc_stack_overflow(a, rec as *const u8, arm, addr, pc, lo, hi) };
    }
    if !(lo..hi).contains(&pc) || cache().is_persistent_ec_stub(pc) {
        // Persistent direct-EC stub faulting at `+68` (`ldur lr, [x4, #-8]`) on an
        // invalid/guard/overflowed guest RSP while `InSimulation == 1`: reconstruct
        // guest `CpuState` from the live ARM64EC homes (including folding `arm.Fpsr`
        // into `st.mxcsr`) and raise the exact guest fault at `guest_rip` instead
        // of returning to Wine with a `.pdata`-less PC.
        if is_translated_fault_code(code)
            && !a.is_null()
            && unsafe { (*a).in_simulation } != 0
            && let Some(guest_rip) = cache().persistent_ec_stub_guest_rip(pc)
        {
            // SAFETY: this thread's CPU area, live `CpuState`, and Wine's native context.
            unsafe {
                let st_ptr = (*a).emulator_data[0] as *mut CpuState;
                if !st_ptr.is_null() {
                    let st = &mut *st_ptr;
                    for (i, r) in ASM_HOMES.iter().enumerate() {
                        let slot = if *r == armor_core::backend::a64::PReg::SP {
                            31
                        } else {
                            r.0 as usize
                        };
                        st.gpr[i] = (arm.add(ARM_X0 + 8 * slot) as *const u64).read_unaligned();
                    }
                    for i in 0..16 {
                        st.xmm[i] = (arm.add(ARM_V0 + 16 * i) as *const u128).read_unaligned();
                    }
                    let cpsr = (arm.add(4) as *const u32).read_unaligned() as u64;
                    let arm_fpsr = (arm.add(ARM_FPSR) as *const u32).read_unaligned() as u64;
                    st.nzcv = cpsr & 0xf000_0000;
                    st.mxcsr = fold_fpsr_to_mxcsr(st.mxcsr, arm_fpsr);
                    st.rip = guest_rip;
                    let nparams = ((rec as *const u8).add(0x18) as *const u32).read_unaligned();
                    if code == STATUS_STACK_OVERFLOW && nparams != 2 {
                        raise_record(st, code as u32, guest_rip, &[]);
                    } else {
                        let info0 = ((rec as *const u8).add(0x20) as *const u64).read_unaligned();
                        raise_record(st, code as u32, guest_rip, &[info0, addr]);
                    }
                }
            }
        }
        // Case 7 (spec §1 I8, §5.1): a fault on this thread's own emulator stack
        // can never be unwound by Wine's guest SEH (frame lies outside TEB stack
        // limits). Log complete diagnostics and abort instead of silently returning.
        if !a.is_null() && code != STATUS_EMULATION_SYSCALL as u64 {
            // SAFETY: this thread's CPU area and Wine's native context.
            let (sbase, slim, in_sim, lr) = unsafe {
                (
                    (*a).stack_base,
                    (*a).stack_limit,
                    (*a).in_simulation,
                    (arm.add(ARM_X0 + 8 * 30) as *const u64).read_unaligned(),
                )
            };
            if is_emulator_stack_fault(sp, slim, sbase) {
                line("armor: FATAL emulator-stack fault code=")
                    .x(code)
                    .s(" pc=")
                    .x(pc)
                    .s(" lr=")
                    .x(lr)
                    .s(" sp=")
                    .x(sp)
                    .s(" emu=")
                    .x(slim)
                    .s("..")
                    .x(sbase)
                    .s(" addr=")
                    .x(addr)
                    .s(" in_sim=")
                    .d(in_sim as u64)
                    .out();
                fatal("emulator-stack fault", pc, "case 7");
            }
        }
        if code == STATUS_DATATYPE_MISALIGNMENT && !(lo..hi).contains(&pc) {
            // SAFETY: `arm` is the faulting native context at `pc`.
            unsafe { native_unaligned(a, arm, pc) };
        }
        // Record the AMD64 CONTEXT Wine passes to VEH/SEH handlers so `armor_begin`
        // can recover AF (0x10) and non-CPSR flags after Wine's `NtSetContextThread`
        // strips CPSR bit 27 on `NtContinue`. Also restore any parked DF/NT/AC/ID
        // dropped by `context_arm_to_x64` before handlers inspect `ContextRecord`.
        if !a.is_null() && !x64.is_null() {
            // SAFETY: this thread's CPU area and Wine's exception AMD64 CONTEXT.
            unsafe {
                let wt = (*a).emulator_data[1] as *mut WineThread;
                if !wt.is_null() {
                    let t = teb();
                    let stack_base = *((t + TEB_STACK_BASE) as *const u64);
                    let stack_limit = *((t + TEB_STACK_LIMIT) as *const u64);
                    let x64_addr = x64 as u64;
                    if stack_limit != 0
                        && x64_addr >= stack_limit
                        && x64_addr
                            .checked_add(CTX_RIP as u64 + 8)
                            .is_some_and(|e| e <= stack_base)
                    {
                        (*wt).exc_ctxs.push(x64 as usize);
                        let c = x64 as *mut u8;
                        let cf = (c.add(CTX_FLAGS) as *const u32).read_unaligned();
                        if cf & 0x3 == 0x3 {
                            let rip = (c.add(CTX_RIP) as *const u64).read_unaligned();
                            let rsp = (c.add(CTX_GPR + 8 * 4) as *const u64).read_unaligned();
                            if let Some(parked) = (*wt).parked.peek(rip, rsp) {
                                let ef_ptr = c.add(CTX_EFLAGS) as *mut u32;
                                let ef = ef_ptr.read_unaligned() as u64;
                                let extra = parked & armor_runtime::flags::NON_CPSR_EXC_RFLAGS;
                                if extra != 0 {
                                    ef_ptr.write_unaligned((ef | extra) as u32);
                                }
                            }
                        }
                    }
                }
            }
        }
        return STATUS_SUCCESS;
    }
    // SAFETY: this thread's CPU area. Wine defers suspends while it is set (§5.1 entry).
    let prev = unsafe { core::ptr::replace(&mut (*a).in_syscall_callback, 1) };
    // SAFETY: `arm` is the faulting native context, `pc` translated code.
    if code == STATUS_DATATYPE_MISALIGNMENT {
        match unsafe { handle_unaligned(a, arm, pc, prev) } {
            Unaligned::Done => fatal("NtContinue failed", pc, "unaligned"),
            Unaligned::AccessFault {
                fault_code,
                fault_kind,
                fault_addr,
            } => {
                if let Some(stub) = cache().index().fault_stub(pc) {
                    // SAFETY: this thread's CPU area and state; continue at recovery stub.
                    unsafe {
                        let st = (*a).emulator_data[0] as *mut CpuState;
                        (*st).rt[W_FAULT_ADDR] = fault_addr;
                        (*a).emulator_data[2] = pack_fault_meta(fault_code as u32, fault_kind, 2);
                        (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
                        (*a).in_syscall_callback = prev;
                        crate::syscall::nt_continue(arm);
                    }
                    fatal("NtContinue failed", pc, "unaligned fault");
                }
            }
            Unaligned::NotOurs => {}
        }
    }
    // Case 10: a guest access, PAGE_GUARD access, or real guest stack overflow
    // faulted in translated code. Its recovery stub writes the exact guest state
    // and traps to the dispatcher, which leaves simulation cleanly and raises
    // the x64 exception (§5.2, §5.3).
    if is_translated_fault_code(code)
        && let Some(stub) = cache().index().fault_stub(pc)
    {
        // SAFETY: Wine's record (information[0] = access kind) and this
        // thread's CPU area and state; then continue at the stub.
        unsafe {
            let st = (*a).emulator_data[0] as *mut CpuState;
            let nparams = ((rec as *const u8).add(0x18) as *const u32).read_unaligned();
            let kind = if nparams == 2 {
                ((rec as *const u8).add(0x20) as *const u64).read_unaligned()
            } else {
                0
            };
            (*st).rt[W_FAULT_ADDR] = addr;
            (*a).emulator_data[2] = pack_fault_meta(code as u32, kind, nparams);
            (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
            (*a).in_syscall_callback = prev;
            crate::syscall::nt_continue(arm);
        }
        fatal("NtContinue failed", pc, "");
    }
    // SAFETY: as above.
    unsafe { (*a).in_syscall_callback = prev };
    let rip = cache().index().guest_pc_at(pc).unwrap_or(0);
    // SAFETY: `pc` is inside our code cache.
    let insn = unsafe { *(pc as *const u32) };
    line("armor: exception ")
        .x(code)
        .s(" addr=")
        .x(addr)
        .s(" in translated code pc=")
        .x(pc)
        .s(" insn=")
        .x(insn as u64)
        .s(" rip=")
        .x(rip)
        .out();
    STATUS_SUCCESS
}

enum Unaligned {
    Done,
    AccessFault {
        fault_code: u64,
        fault_kind: u64,
        fault_addr: u64,
    },
    NotOurs,
}

/// Finish a misaligned acquire/release access at `pc` between full barriers
/// and step over it (§5.4). Also handles SMC-protected pages (which raise
/// alignment fault before permission fault on ARM64 when crossing 16 bytes)
/// and translates unmapped/guard/read-only targets into guest access faults.
///
/// # Safety
/// `a` is this thread's CPU area, `arm` is the faulting native context at `pc`
/// inside the code cache.
unsafe fn handle_unaligned(a: *mut CpuArea, arm: *mut u8, pc: u64, prev: u8) -> Unaligned {
    use armor_runtime::unaligned::emulate;
    // SAFETY: `pc` is in our code memory.
    let Some(acc) = decode(unsafe { *(pc as *const u32) }) else {
        return Unaligned::NotOurs;
    };
    let regs = arm.wrapping_add(ARM_X0) as *mut [u64; 32];
    // SAFETY: x0..x30 and Sp are 32 consecutive words of the context.
    let mut r = unsafe { regs.read_unaligned() };
    let at = r[acc.rn].wrapping_add(acc.offset as u64);
    let write = !acc.kind.is_load();
    // checked_add: a wild address near 2^64 must not wrap past the check.
    let Some(end) = at.checked_add(1 << acc.size) else {
        return Unaligned::AccessFault {
            fault_code: 0xC000_0005,
            fault_kind: write as u64,
            fault_addr: at,
        };
    };
    if write {
        // A 16-byte-crossing store into an SMC-protected page raises alignment
        // fault instead of access violation on ARM64: release any SMC pages first.
        let p0 = at & !0xfff;
        let p1 = (end - 1) & !0xfff;
        let smc0 = smc_write_fault(p0);
        let smc1 = p1 != p0 && smc_write_fault(p1);
        if (smc0 || smc1)
            && let Some(reg) = cache().index().region_at(pc)
            && reg.inst_count() > 1
            && reg.overlaps_guest(at, end)
            && let (Some(stub), Some(rip)) = (reg.fault_stub(pc), reg.guest_pc_at(pc))
        {
            cache().mark_single(rip);
            // SAFETY: this thread's CPU area and native context.
            unsafe {
                (*a).emulator_data[3] = 1;
                (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
                (*a).in_syscall_callback = prev;
                crate::syscall::nt_continue(arm);
            }
            return Unaligned::Done;
        }
    }
    if let Err((fault_code, fault_addr)) = check_access(at, end, write) {
        // Wine can't vouch for a native mapping it doesn't track (a Vulkan or
        // GL buffer below its 47-bit limit on 39-bit-VA kernels, as on Android
        // emulators): rerun a plain load/store split, so the hardware decides.
        if should_retry_split(
            acc.kind,
            fault_code,
            fault_addr,
            crate::syscall::query_uncached,
            linux_page_mapped,
        )
            // SAFETY: as this function's.
            && unsafe { retry_split(a, arm, pc, prev) }
        {
            return Unaligned::Done;
        }
        return Unaligned::AccessFault {
            fault_code,
            fault_kind: write as u64,
            fault_addr,
        };
    }
    // SAFETY: [at, end) is committed with the access it needs.
    unsafe {
        emulate(acc, &mut r);
        regs.write_unaligned(r);
        (arm.add(ARM_PC) as *mut u64).write_unaligned(pc + 4);
    }
    // Plain loads/stores retranslate with split accesses + barriers; RMWs keep
    // faulting into the split lock (§5.4).
    if acc.kind.is_plain()
        && let Some(rip) = cache().index().guest_pc_at(pc)
    {
        cache().mark_unaligned(rip);
    }
    // SAFETY: this thread's CPU area and updated native context.
    unsafe {
        (*a).in_syscall_callback = prev;
        crate::syscall::nt_continue(arm);
    }
    Unaligned::Done
}

/// A misaligned acquire/release or LSE atomic in native EC code (Wine's
/// ntdll SRW locks, run-once, critical sections on a guest pointer that
/// crosses 16 bytes): finish it as FEX does
/// (`FEXCore/Source/Utils/ArchHelpers/Arm64.cpp`, `HandleUnalignedAccess`
/// with `!IsJIT`) and step over it. x86 never faults there, so passing it on
/// raised `EXCEPTION_DATATYPE_MISALIGNMENT` from inside the API (Wine harness
/// `native_misaligned`). Returns (to pass the exception on) when the
/// instruction isn't one [`decode`] handles or the bytes can't be accessed.
///
/// # Safety
/// `a` is this thread's CPU area, `arm` the faulting native context at `pc`.
unsafe fn native_unaligned(a: *mut CpuArea, arm: *mut u8, pc: u64) {
    let mut insn = [0u8; 4];
    if !read_pe_bytes(pc, &mut insn) {
        return;
    }
    let regs = arm.wrapping_add(ARM_X0) as *mut [u64; 32];
    // SAFETY: x0..x30 and Sp are 32 consecutive words of the context.
    let mut r = unsafe { regs.read_unaligned() };
    // SAFETY: this thread's CPU area; `try_emulate_native_unaligned` validates
    // `[at, end)` before calling `emulate`.
    let emulated = unsafe {
        let prev = core::ptr::replace(&mut (*a).in_syscall_callback, 1);
        let ok = try_emulate_native_unaligned(
            u32::from_le_bytes(insn),
            &mut r,
            crate::syscall::query_uncached,
            |page, new_prot| {
                let _ = crate::syscall::protect(page, 4096, new_prot);
            },
            linux_page_mapped,
        );
        if ok {
            regs.write_unaligned(r);
            (arm.add(ARM_PC) as *mut u64).write_unaligned(pc + 4);
            (*a).in_syscall_callback = prev;
            crate::syscall::nt_continue(arm);
        } else {
            (*a).in_syscall_callback = prev;
        }
        ok
    };
    if emulated {
        fatal("NtContinue failed", pc, "native unaligned");
    }
}

/// Mark the guest instruction at `pc` split (§5.4) and rerun it from its
/// recovery stub (exact state before it): the retranslated `dmb` + plain
/// access completes, or takes the real fault, which raises what x86 would.
/// False when `pc` has no stub.
///
/// # Safety
/// As [`handle_unaligned`]'s.
unsafe fn retry_split(a: *mut CpuArea, arm: *mut u8, pc: u64, prev: u8) -> bool {
    let Some(reg) = cache().index().region_at(pc) else {
        return false;
    };
    let (Some(stub), Some(rip)) = (reg.fault_stub(pc), reg.guest_pc_at(pc)) else {
        return false;
    };
    // Unlinks the regions holding `rip`; the dispatcher compiles it split.
    cache().mark_unaligned(rip);
    cache()
        .stats
        .unaligned_retried
        .fetch_add(1, Ordering::Relaxed);
    // SAFETY: this thread's CPU area and native context; the dispatcher
    // sees `emulator_data[3]` and dispatches `rip` again.
    unsafe {
        (*a).emulator_data[3] = 1;
        (arm.add(ARM_PC) as *mut u64).write_unaligned(stub);
        (*a).in_syscall_callback = prev;
        crate::syscall::nt_continue(arm);
    }
    true
}

/// Check whether a 4 KiB page is mapped in the Linux address space (for native
/// Linux `mmap` regions above Wine's 47-bit VA limit, e.g. Mesa/Vulkan/GL VBOs,
/// where `NtQueryVirtualMemory` returns `STATUS_INVALID_PARAMETER`).
fn linux_page_mapped(page: u64) -> bool {
    let mut vec = 0u8;
    let r: i64;
    // SAFETY: Linux arm64 `mincore` syscall (232) on a single 4 KiB page; writes 1 byte to `vec`.
    unsafe {
        asm!(
            "svc #0",
            in("x8") 232u64,
            inlateout("x0") page as i64 => r,
            in("x1") 4096u64,
            in("x2") &mut vec as *mut u8,
            options(nostack),
        );
    }
    r == 0
}

/// Check every page of `[lo, hi)` is committed, non-guard, readable and (if
/// `write`) writable. On failure returns `(NTSTATUS, faulting_addr)`; clears
/// one-shot `PAGE_GUARD` if that caused the fault.
fn check_access(lo: u64, hi: u64, write: bool) -> Result<(), (u64, u64)> {
    check_access_with(
        lo,
        hi,
        write,
        crate::syscall::query_uncached,
        |page, new_prot| {
            let _ = crate::syscall::protect(page, 4096, new_prot);
        },
        linux_page_mapped,
    )
}
