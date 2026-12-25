//! `Wow64Host`: the runtime's OS boundary inside Wine's WoW64. All of
//! Armor's memory comes from above 4 GiB (`MEM_ADDRESS_REQUIREMENTS`).

use super::diskio;
use super::nt::*;
use super::rt::env;
use super::sim;
use crate::bridge;
use crate::mem::{self, MemAddressRequirements, MemExtendedParameter};
use alloc::vec::Vec;
use armor_core::state::CpuState;
use armor_runtime::sync::SpinLock;
use armor_runtime::{BarrierMode, CodeMem, Host, HostError, HostFeatures, MemInfo, Prot};
use core::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

/// Cached result of probing `NtAllocateVirtualMemoryEx` with `mem::HIGH`:
/// `0` = untested, `1` = supported, `2` = unsupported (skip straight to `MEM_TOP_DOWN`).
static HIGH_EX_SUPPORTED: AtomicU8 = AtomicU8::new(0);

fn alloc_top_down(len: usize, ty: u32, prot: u32) -> Result<u64, NTSTATUS> {
    let mut addr: PVOID = core::ptr::null_mut();
    let mut size = len;
    // SAFETY: out-pointers to locals; zero extended parameters.
    let st = unsafe {
        NtAllocateVirtualMemoryEx(
            current_process(),
            &mut addr,
            &mut size,
            ty | mem::MEM_TOP_DOWN,
            prot,
            core::ptr::null_mut(),
            0,
        )
    };
    if st < 0 { Err(st) } else { Ok(addr as u64) }
}

fn alloc_ex(len: usize, ty: u32, prot: u32, req: &MemAddressRequirements) -> Result<u64, NTSTATUS> {
    let mut r = *req;
    let mut p = MemExtendedParameter {
        ty: mem::MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS,
        value: &mut r as *mut MemAddressRequirements as u64,
    };
    let mut addr: PVOID = core::ptr::null_mut();
    let mut size = len;
    // SAFETY: out-pointers to locals; one extended parameter pointing at `r`.
    let st = unsafe {
        NtAllocateVirtualMemoryEx(current_process(), &mut addr, &mut size, ty, prot, &mut p, 1)
    };
    if st < 0 { Err(st) } else { Ok(addr as u64) }
}

pub fn free(addr: u64) {
    let mut a = addr as PVOID;
    let mut size = 0usize;
    // Armor's own allocations (heap large blocks, host stacks, arenas) live
    // above 4 GiB, which `VM_CACHE` never caches. Only low-4 GiB frees need
    // to touch `VM_CACHE`.
    let low = addr < mem::LIMIT_4G;
    if low {
        vm_invalidate_alloc(addr);
    }
    // SAFETY: releasing a whole allocation of ours.
    unsafe { NtFreeVirtualMemory(current_process(), &mut a, &mut size, mem::MEM_RELEASE) };
    if low {
        vm_invalidate_alloc(addr);
    }
}

/// Memory at or above 4 GiB; refuses (and frees) anything that landed lower.
pub fn virt_alloc_high(len: usize, ty: u32, prot: u32) -> Result<u64, NTSTATUS> {
    let mode = HIGH_EX_SUPPORTED.load(Ordering::Relaxed);
    let a = if mode != 2 {
        match alloc_ex(len, ty, prot, &mem::HIGH) {
            Ok(a) => {
                if mode == 0 {
                    HIGH_EX_SUPPORTED.store(1, Ordering::Relaxed);
                }
                a
            }
            Err(_) => {
                // Wine's WoW64 `get_extended_params` rejects `LowestStartingAddress >= 4 GiB`,
                // while `MEM_TOP_DOWN` with no extended params allocates from the top of the
                // 47-bit 64-bit address space (`0x7fff_ffff_0000` downward). Cache this so
                // subsequent high allocations take 1 syscall instead of 2.
                let a = alloc_top_down(len, ty, prot)?;
                if mode == 0 && mem::is_high(a, len as u64) {
                    HIGH_EX_SUPPORTED.store(2, Ordering::Relaxed);
                }
                a
            }
        }
    } else {
        alloc_top_down(len, ty, prot)?
    };
    if !mem::is_high(a, len as u64) {
        free(a);
        return Err(STATUS_NOT_IMPLEMENTED);
    }
    Ok(a)
}

/// Result of probing / reserving 32-bit address wrap guards at `process_init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapGuardKind {
    /// No wrap-guard guarantees available; keep every 32-bit wrap.
    None,
    /// `[0, WRAP_GUARD)` is unmapped and `[4 GiB − WRAP_GUARD, 4 GiB)` is
    /// reserved `PAGE_NOACCESS`, while `4 GiB` itself is occupied (e.g. Wine
    /// ARM64 WoW64 read-only page).
    Ends,
    /// Both `[4 GiB − WRAP_GUARD, 4 GiB)` and `[4 GiB, 4 GiB + WRAP_GUARD)`
    /// are reserved `PAGE_NOACCESS` (with `[0, WRAP_GUARD)` unmapped).
    Full,
}

/// Outcome of [`reserve_wrap_guard`], including raw reservation statuses for
/// the startup log.
#[derive(Clone, Copy, Debug)]
pub struct WrapGuardProbe {
    pub kind: WrapGuardKind,
    pub st_hi: NTSTATUS,
    pub st_4g: NTSTATUS,
}

/// Reserve `[4 GiB − WRAP_GUARD, 4 GiB)` and `[4 GiB, 4 GiB + WRAP_GUARD)`
/// `PAGE_NOACCESS` for good, so an i386 access whose 32-bit address wraps
/// faults instead of reaching mapped memory (`armor_core::Options::wrap_guard`
/// / `Options::wrap_guard_ends`). Requires `[0, WRAP_GUARD)` unmapped/no-access
/// (Wine refuses allocations below 64 KiB, `dlls/ntdll/unix/virtual.c:5025-5031`)
/// and an actual `PAGE_NOACCESS` reservation covering `[4 GiB − WRAP_GUARD, 4 GiB)`.
pub fn reserve_wrap_guard() -> WrapGuardProbe {
    let g = armor_core::WRAP_GUARD;
    let free_span =
        |a: u64| query_raw(a).is_some_and(|m| m.state == mem::MEM_FREE && m.region_size >= g);
    let reserved_noaccess_span = |a: u64| {
        query_raw(a).is_some_and(|m| {
            m.state == mem::MEM_RESERVE
                && m.region_size >= g
                && (m.protect == 0 || m.protect == mem::PAGE_NOACCESS)
                && m.allocation_protect == mem::PAGE_NOACCESS
        })
    };
    if !(free_span(0) || reserved_noaccess_span(0)) {
        return WrapGuardProbe {
            kind: WrapGuardKind::None,
            st_hi: 0,
            st_4g: 0,
        };
    }
    if !(free_span(mem::LIMIT_4G - g) || reserved_noaccess_span(mem::LIMIT_4G - g)) {
        return WrapGuardProbe {
            kind: WrapGuardKind::None,
            st_hi: 0,
            st_4g: 0,
        };
    }
    // Always lock `[4 GiB - WRAP_GUARD, 4 GiB)` as `PAGE_NOACCESS` (for both
    // `Full` and `Ends` modes) so neither Wine nor guest `MEM_TOP_DOWN`
    // allocations can ever claim the top 64 KiB of the 32-bit space.
    let mut hi_addr = (mem::LIMIT_4G - g) as PVOID;
    let mut hi_size = g as usize;
    // SAFETY: out-pointers to locals; fixed-address reservation, no extended parameters.
    let st_hi = unsafe {
        NtAllocateVirtualMemoryEx(
            current_process(),
            &mut hi_addr,
            &mut hi_size,
            mem::MEM_RESERVE,
            mem::PAGE_NOACCESS,
            core::ptr::null_mut(),
            0,
        )
    };
    let hi_ok = (st_hi >= 0 && hi_addr as u64 == mem::LIMIT_4G - g && hi_size as u64 >= g)
        || reserved_noaccess_span(mem::LIMIT_4G - g);
    if !hi_ok {
        return WrapGuardProbe {
            kind: WrapGuardKind::None,
            st_hi,
            st_4g: 0,
        };
    }
    let mut addr = mem::LIMIT_4G as PVOID;
    let mut size = g as usize;
    // SAFETY: out-pointers to locals; a fixed-address reservation, no extended parameters.
    let st_4g = unsafe {
        NtAllocateVirtualMemoryEx(
            current_process(),
            &mut addr,
            &mut size,
            mem::MEM_RESERVE,
            mem::PAGE_NOACCESS,
            core::ptr::null_mut(),
            0,
        )
    };
    let full_ok = st_4g >= 0 && addr as u64 == mem::LIMIT_4G && size as u64 >= g;
    WrapGuardProbe {
        kind: if full_ok {
            WrapGuardKind::Full
        } else {
            WrapGuardKind::Ends
        },
        st_hi,
        st_4g,
    }
}

/// The bridge page: below 2 GiB, top-down, filled, then execute-read.
pub fn alloc_bridge(code: &[u8]) -> Result<u32, NTSTATUS> {
    let a = alloc_ex(
        0x1000,
        mem::MEM_COMMIT | mem::MEM_RESERVE | mem::MEM_TOP_DOWN,
        mem::PAGE_READWRITE,
        &mem::BRIDGE,
    )?;
    if a == 0 || a > mem::BRIDGE_HIGHEST {
        free(a);
        return Err(STATUS_NOT_IMPLEMENTED);
    }
    // SAFETY: our fresh read-write page.
    unsafe { core::ptr::copy_nonoverlapping(code.as_ptr(), a as *mut u8, code.len()) };
    protect_raw(a, 0x1000, mem::PAGE_EXECUTE_READ)?;
    Ok(a as u32)
}

pub fn protect_raw(addr: u64, len: usize, prot: u32) -> Result<u32, NTSTATUS> {
    let mut a = addr as PVOID;
    let mut size = len;
    let mut old = 0u32;
    // Before and after: a query racing the change can't keep the old protection.
    vm_invalidate(addr, len.max(1) as u64);
    // SAFETY: plain syscall on locals.
    let st =
        unsafe { NtProtectVirtualMemory(current_process(), &mut a, &mut size, prot, &mut old) };
    vm_invalidate(addr, len.max(1) as u64);
    if st < 0 { Err(st) } else { Ok(old) }
}

// ---- VM query cache (armor-arm64ec `syscall.rs` parity) ----
//
// `fetch`, `Host::query` (the SMC tracker), PE header reads and i386 frame
// proofs ask `NtQueryVirtualMemory` about the same guest pages over and
// over; each ask is a Wine syscall. Only stable answers are cached
// (`mem::vm_cacheable`: committed, non-guard, non-write-copy, below 4 GiB)
// and every memory mutation drops what it touches: the wow64 memory
// notifications, `protect_raw`, `free`, `virt_alloc_high`, the cross-process
// drain, thread start/exit (Wine reuses 32-bit stacks without telling us)
// and native data faults. Fault paths (`check_access`) and `view_extent`
// stay on `query_raw`.
//
// Lock discipline: `VM_CACHE` is a leaf spinlock over a fixed array; nothing
// under it allocates, frees or makes a syscall. `VM_GEN` moves on every
// invalidation so a query whose syscall raced a mutation never inserts its
// (possibly stale) answer.

static VM_CACHE: SpinLock<mem::VmCache> = SpinLock::new(mem::VmCache::new());
static VM_GEN: AtomicU64 = AtomicU64::new(0);

/// Drop cached regions overlapping `[addr, addr + len)`.
pub fn vm_invalidate(addr: u64, len: u64) {
    if len == 0 || addr >= mem::LIMIT_4G {
        return;
    }
    let mut c = VM_CACHE.lock_with(|| {});
    VM_GEN.fetch_add(1, Ordering::AcqRel);
    c.remove_overlap(addr, len);
}

/// Drop everything cached.
pub fn vm_invalidate_all() {
    let mut c = VM_CACHE.lock_with(|| {});
    VM_GEN.fetch_add(1, Ordering::AcqRel);
    c.clear();
}

/// [`vm_invalidate`], or everything when Wine passes no size (`MEM_RELEASE`
/// of a whole allocation, a view unmap) for a low-4 GiB guest address.
pub fn vm_invalidate_range_or_all(addr: u64, len: u64) {
    if addr >= mem::LIMIT_4G {
        return;
    }
    if len == 0 {
        vm_invalidate_all();
    } else {
        vm_invalidate(addr, len);
    }
}

/// Drop cached regions belonging to the allocation containing `addr`
/// (`MEM_RELEASE` where `addr` is exact allocation base).
pub fn vm_invalidate_alloc(addr: u64) {
    if addr == 0 {
        vm_invalidate_all();
        return;
    }
    if addr >= mem::LIMIT_4G {
        return;
    }
    if addr & (mem::GRANULARITY - 1) != 0 {
        vm_invalidate_all();
        return;
    }
    let mut c = VM_CACHE.lock_with(|| {});
    VM_GEN.fetch_add(1, Ordering::AcqRel);
    let _ = c.remove_alloc(addr);
}

/// Like [`vm_invalidate_alloc`], for `UnmapViewOfSection` or `len == 0`
/// `MEM_DECOMMIT`/`MEM_RELEASE` where `addr` may be an interior 64 KiB-aligned
/// address whose owning `alloc_base` is not cached.
pub fn vm_invalidate_view(addr: u64) {
    if addr == 0 {
        vm_invalidate_all();
        return;
    }
    if addr >= mem::LIMIT_4G {
        return;
    }
    let mut c = VM_CACHE.lock_with(|| {});
    VM_GEN.fetch_add(1, Ordering::AcqRel);
    if !c.remove_alloc(addr) {
        c.clear();
    }
}

fn vm_info(m: &MemoryBasicInformation) -> mem::VmInfo {
    mem::VmInfo {
        base: m.base,
        alloc_base: m.allocation_base,
        size: m.region_size,
        state: m.state,
        protect: m.protect,
    }
}

/// Cached `NtQueryVirtualMemory(MemoryBasicInformation)`: the region
/// holding `addr`. Uses a lock-free 4-entry generation-checked per-thread
/// front-cache before taking `VM_CACHE`. Not for fault paths (use [`query_raw`]).
pub fn query_cached(addr: u64) -> Option<mem::VmInfo> {
    if addr >= mem::LIMIT_4G {
        return query_raw(addr).map(|m| vm_info(&m));
    }
    let tvc = sim::thread_vm_cache();
    let gen0 = VM_GEN.load(Ordering::Acquire);
    if let Some(p) = tvc {
        // SAFETY: `p` belongs exclusively to this thread; no `&mut ThreadData` is live.
        if let Some(hit) = unsafe { (*p).lookup(addr, gen0) } {
            return Some(hit);
        }
    }
    let hit = {
        let c = VM_CACHE.lock_with(|| {});
        let g = VM_GEN.load(Ordering::Acquire);
        c.lookup(addr).map(|v| (v, g))
    };
    if let Some((m, g)) = hit {
        if let Some(p) = tvc {
            // SAFETY: `p` belongs exclusively to this thread.
            unsafe { (*p).insert(g, m) };
        }
        return Some(m);
    }
    let gen1 = VM_GEN.load(Ordering::Acquire);
    let m = vm_info(&query_raw(addr)?);
    if mem::vm_cacheable(&m) {
        let cached = {
            let mut c = VM_CACHE.lock_with(|| {});
            if VM_GEN.load(Ordering::Acquire) == gen1 {
                c.insert(m);
                true
            } else {
                false
            }
        };
        if cached && let Some(p) = tvc {
            // SAFETY: `p` belongs exclusively to this thread; `gen1` matched under lock.
            unsafe { (*p).insert(gen1, m) };
        }
    }
    Some(m)
}

/// `ARMOR_SAMPLE_RIP`: the memory region holding `addr`.
pub fn sample_region(addr: u64) -> Option<armor_runtime::sampler::Region> {
    let m = query_raw(addr)?;
    Some(armor_runtime::sampler::Region {
        start: m.base,
        end: m.base.saturating_add(m.region_size),
        alloc: m.allocation_base,
    })
}

/// `ARMOR_SAMPLE_RIP`: the file name mapped at `base`
/// (`NtQueryVirtualMemory(MemoryMappedFilenameInformation)`), `None` for
/// memory without one.
pub fn mapped_name(base: u64) -> Option<alloc::string::String> {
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

/// `NtQueryVirtualMemory(MemoryBasicInformation)`.
pub fn query_raw(addr: u64) -> Option<MemoryBasicInformation> {
    let mut mbi = MemoryBasicInformation::default();
    // SAFETY: out-buffer is a local of the right size.
    let st = unsafe {
        NtQueryVirtualMemory(
            current_process(),
            addr as PVOID,
            0,
            (&mut mbi as *mut MemoryBasicInformation).cast(),
            core::mem::size_of::<MemoryBasicInformation>(),
            core::ptr::null_mut(),
        )
    };
    (st >= 0).then_some(mbi)
}

/// ID_AA64ISAR0_EL1, ID_AA64ISAR1_EL1, ID_AA64MMFR1_EL1, ID_AA64MMFR2_EL1,
/// ID_AA64ISAR2_EL1.
fn id_regs() -> (u64, u64, u64, u64, u64) {
    let (i0, i1, m1, m2, i2): (u64, u64, u64, u64, u64);
    // SAFETY: EL0 ID register reads; Linux traps and emulates them (HWCAP_CPUID).
    unsafe {
        core::arch::asm!("mrs {}, ID_AA64ISAR0_EL1", out(reg) i0);
        core::arch::asm!("mrs {}, ID_AA64ISAR1_EL1", out(reg) i1);
        core::arch::asm!("mrs {}, ID_AA64MMFR1_EL1", out(reg) m1);
        core::arch::asm!("mrs {}, ID_AA64MMFR2_EL1", out(reg) m2);
        // ID_AA64ISAR2_EL1 (older assemblers lack the name); RAZ on kernels
        // that predate it.
        core::arch::asm!("mrs {}, S3_0_C0_C6_2", out(reg) i2);
    }
    (i0, i1, m1, m2, i2)
}

#[inline(never)]
pub fn features() -> HostFeatures {
    let (i0, i1, m1, m2, i2) = id_regs();
    let f = |r: u64, lsb: u32| (r >> lsb) & 0xf;
    let mut env_buf = [0u16; 64];
    let no_afp = matches!(
        env(super::rt::w!("ARMOR_NO_AFP"), &mut env_buf),
        Some(n) if env_buf[..n].iter().copied().eq("1".encode_utf16())
    );
    let no_crypto = matches!(
        env(super::rt::w!("ARMOR_NO_CRYPTO"), &mut env_buf),
        Some(n) if env_buf[..n].iter().copied().eq("1".encode_utf16())
    );
    HostFeatures {
        lse: f(i0, 20) >= 2,
        flagm: f(i0, 52) >= 1,
        flagm2: f(i0, 52) >= 2,
        lrcpc: f(i1, 20) >= 1,
        lrcpc2: f(i1, 20) >= 2,
        lrcpc3: f(i1, 20) >= 3,
        afp: !no_afp && f(m1, 44) >= 1,
        rpres: f(i2, 4) >= 1,
        aes: !no_crypto && f(i0, 4) >= 1,
        pmull: !no_crypto && f(i0, 4) >= 2,
        sha: !no_crypto && f(i0, 8) >= 1 && f(i0, 12) >= 1,
        frintts: f(i1, 32) >= 1,
        lse2: f(m2, 32) >= 1,
        hw_tso: probe_hw_tso_raw(),
        page_size: 4096,
    }
}

const PR_GET_MEM_MODEL: u64 = 0x6d4d_444c;
const PR_SET_MEM_MODEL: u64 = 0x4d4d_444c;
const PR_SET_MEM_MODEL_TSO: u64 = 1;

#[inline(never)]
fn linux_proc_stat_threads() -> Option<usize> {
    const SYS_OPENAT: u64 = 56;
    const SYS_CLOSE: u64 = 57;
    const SYS_READ: u64 = 63;
    const AT_FDCWD: i64 = -100;
    const O_RDONLY_CLOEXEC: u64 = 0x80000;
    let path = b"/proc/self/stat\0";
    let fd: i64;
    // SAFETY: plain Linux `openat` on a static NUL-terminated path.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") SYS_OPENAT,
            inlateout("x0") AT_FDCWD => fd,
            in("x1") path.as_ptr(),
            in("x2") O_RDONLY_CLOEXEC,
            in("x3") 0u64,
            options(nostack),
        );
    }
    if fd < 0 {
        return None;
    }
    let mut buf = [0u8; 256];
    let n: i64;
    // SAFETY: reading into our own stack buffer from a valid open fd.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") SYS_READ,
            inlateout("x0") fd => n,
            in("x1") buf.as_mut_ptr(),
            in("x2") buf.len() as u64,
            options(nostack),
        );
    }
    let _close_r: i64;
    // SAFETY: closing the fd we just opened.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") SYS_CLOSE,
            inlateout("x0") fd => _close_r,
            options(nostack),
        );
    }
    if n <= 0 {
        return None;
    }
    armor_runtime::host::parse_proc_stat_threads(&buf[..n as usize])
}

#[inline(never)]
fn linux_enable_hw_tso() -> bool {
    const SYS_PRCTL: u64 = 167;
    let set_r: i64;
    // SAFETY: plain Linux `prctl(PR_SET_MEM_MODEL, PR_SET_MEM_MODEL_TSO)` with no pointers.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") SYS_PRCTL,
            inlateout("x0") PR_SET_MEM_MODEL as i64 => set_r,
            in("x1") PR_SET_MEM_MODEL_TSO,
            in("x2") 0u64,
            in("x3") 0u64,
            in("x4") 0u64,
            options(nostack),
        );
    }
    if set_r != 0 {
        return false;
    }
    let get_r: i64;
    // SAFETY: plain Linux `prctl(PR_GET_MEM_MODEL)` with no pointers.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") SYS_PRCTL,
            inlateout("x0") PR_GET_MEM_MODEL as i64 => get_r,
            in("x1") 0u64,
            in("x2") 0u64,
            in("x3") 0u64,
            in("x4") 0u64,
            options(nostack),
        );
    }
    get_r == PR_SET_MEM_MODEL_TSO as i64
}

/// Probe hardware TSO before `HEAP.init()` using stack-only env checks.
#[inline(never)]
fn probe_hw_tso_raw() -> bool {
    let mut v = [0u16; 64];
    if matches!(env(super::rt::w!("ARMOR_TSO"), &mut v), Some(n) if v[..n].iter().copied().eq("strict".encode_utf16()))
    {
        return false;
    }
    if matches!(env(super::rt::w!("ARMOR_HW_TSO"), &mut v), Some(n) if v[..n].iter().copied().eq("0".encode_utf16()))
    {
        return false;
    }
    linux_enable_hw_tso()
}

/// [`armor_runtime::sync`] lock waiters' yield hook (already imported: `yield_now`).
fn nt_yield() {
    // SAFETY: no arguments.
    unsafe { NtYieldExecution() };
}

static THP_ENABLED: AtomicU8 = AtomicU8::new(0);

/// Linux `madvise(MADV_HUGEPAGE)` on the 2 MiB-aligned middle of `[addr, addr + len)`, raw like
/// `membarrier`: transparent huge pages under the code arenas cut iTLB misses; a no-op where THP is
/// off. Advice only. `ARMOR_THP=0` skips it (cached once). Returns the syscall's result (0: advised).
fn hugepage_advise(addr: u64, len: usize) -> i64 {
    const HUGE: u64 = 2 << 20;
    const MADVISE: u64 = 233;
    const MADV_HUGEPAGE: u64 = 14;
    let mut state = THP_ENABLED.load(Ordering::Relaxed);
    if state == 0 {
        let mut v = [0u16; 64];
        state = if matches!(env(super::rt::w!("ARMOR_THP"), &mut v), Some(n) if v[..n].iter().copied().eq("0".encode_utf16()))
        {
            2
        } else {
            1
        };
        THP_ENABLED.store(state, Ordering::Relaxed);
    }
    if state == 2 {
        return -1;
    }
    let lo = addr.saturating_add(HUGE - 1) & !(HUGE - 1);
    let hi = addr.saturating_add(len as u64) & !(HUGE - 1);
    if hi <= lo {
        return -22;
    }
    let r: i64;
    // SAFETY: a plain Linux syscall on memory this process owns; advice only.
    unsafe {
        core::arch::asm!("svc #0", in("x8") MADVISE, inlateout("x0") lo as i64 => r, in("x1") hi - lo,
                         in("x2") MADV_HUGEPAGE, options(nostack));
    }
    r
}

/// Linux `membarrier`, raw (Wine's PE side has no wrapper).
fn membarrier(cmd: u64) -> i64 {
    let r: i64;
    // SAFETY: a plain Linux syscall (283 on arm64) with no pointers.
    unsafe {
        core::arch::asm!("svc #0", in("x8") 283u64, inlateout("x0") cmd as i64 => r, in("x1") 0u64,
                         in("x2") 0u64, options(nostack));
    }
    r
}

pub fn barrier_probe() -> BarrierMode {
    let mut v = [0u16; 64];
    if let Some(n) = env(super::rt::w!("ARMOR_BARRIER"), &mut v)
        && v[..n].iter().copied().eq("fence".encode_utf16())
    {
        return BarrierMode::Fence;
    }
    // SAFETY: no arguments; makes Wine register its own membarrier.
    unsafe { NtFlushProcessWriteBuffers() };
    const QUERY: u64 = 0;
    const PRIVATE_EXPEDITED: u64 = 1 << 3;
    const REGISTER_PRIVATE_EXPEDITED: u64 = 1 << 4;
    let q = membarrier(QUERY);
    if q >= 0 && q as u64 & PRIVATE_EXPEDITED != 0 && membarrier(REGISTER_PRIVATE_EXPEDITED) == 0 {
        BarrierMode::Membarrier
    } else {
        BarrierMode::Fence
    }
}

fn win_prot(p: u32) -> Option<Prot> {
    Some(match p & 0xff {
        0x01 => Prot::None,
        0x02 => Prot::Read,
        0x04 | 0x08 => Prot::ReadWrite,
        0x10 | 0x20 => Prot::ReadExec,
        0x40 | 0x80 => Prot::ReadWriteExec,
        _ => return None,
    })
}

#[derive(Debug)]
pub struct Wow64Host {
    pub features: HostFeatures,
    pub barrier: BarrierMode,
    pub cache_dir: Option<Vec<u16>>,
}

impl Host for Wow64Host {
    fn features(&self) -> HostFeatures {
        self.features
    }

    /// One RWX mapping above 4 GiB (Wine on Linux allows RWX: write view = exec view).
    fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
        armor_runtime::sync::set_yield_hook(nt_yield);
        let p = virt_alloc_high(
            len,
            mem::MEM_COMMIT | mem::MEM_RESERVE,
            mem::PAGE_EXECUTE_READWRITE,
        )
        .map_err(|e| HostError(e as i64))? as *mut u8;
        Ok(CodeMem {
            exec: p,
            write: p,
            len,
        })
    }

    fn advise_huge_code(&self, exec: *const u8, len: usize) {
        let _ = hugepage_advise(exec as u64, len);
    }

    fn advise_cold_cache(&self, ptr: *const u8, len: usize) {
        const MADVISE: u64 = 233;
        const MADV_PAGEOUT: u64 = 21;
        if ptr.is_null() || len == 0 {
            return;
        }
        let _r: i64;
        // SAFETY: advice-only Linux `MADV_PAGEOUT` on a read-only `.armorcache`
        // view owned by this process; no-op if unsupported (never `MADV_DONTNEED`,
        // which would zero anonymous memory if Wine fell back to an anonymous view).
        unsafe {
            core::arch::asm!(
                "svc #0",
                in("x8") MADVISE,
                inlateout("x0") ptr as u64 => _r,
                in("x1") len as u64,
                in("x2") MADV_PAGEOUT,
                options(nostack),
            );
        }
    }

    unsafe fn discard_code(&self, exec: *const u8, len: usize) {
        const MADVISE: u64 = 233;
        const MADV_DONTNEED: u64 = 4;
        if len == 0 {
            return;
        }
        let _r: i64;
        // SAFETY: caller guarantees no thread executes or reads `[exec, exec+len)`;
        // Linux `madvise(MADV_DONTNEED)` drops physical backing pages while
        // keeping the RWX mapping intact (fixes retired-arena RSS/OOM).
        unsafe {
            core::arch::asm!(
                "svc #0",
                in("x8") MADVISE,
                inlateout("x0") exec as u64 => _r,
                in("x1") len as u64,
                in("x2") MADV_DONTNEED,
                options(nostack),
            );
        }
    }

    unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
        // SAFETY: the caller owns this range of the RWX cache; 4/8-byte
        // aligned patches are single-copy-atomic stores.
        unsafe {
            if bytes.len() == 4 {
                let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                (*(exec as *const AtomicU32)).store(w, Ordering::Release);
            } else if bytes.len() == 8 && (exec as usize).is_multiple_of(8) {
                let mut b = [0u8; 8];
                b.copy_from_slice(bytes);
                (*(exec as *const core::sync::atomic::AtomicU64))
                    .store(u64::from_le_bytes(b), Ordering::Release);
            } else {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), exec as *mut u8, bytes.len());
            }
        }
    }

    /// Cache maintenance by hand (`dc cvau` / `ic ivau`): no syscall per
    /// region, and none of Wine's notification side effects.
    unsafe fn flush_icache(&self, exec: *const u8, len: usize) {
        let ctr: u64;
        // SAFETY: CTR_EL0 is readable at EL0 (Linux sets SCTLR_EL1.UCT).
        unsafe {
            core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags))
        };
        let (start, end) = (exec as usize, exec as usize + len);
        if ctr >> 28 & 1 == 0 {
            let line = 4usize << (ctr >> 16 & 0xf);
            let mut a = start & !(line - 1);
            while a < end {
                // SAFETY: clean to PoU on our own code memory.
                unsafe {
                    core::arch::asm!("dc cvau, {}", in(reg) a, options(nostack, preserves_flags))
                };
                a += line;
            }
        }
        // SAFETY: barrier only.
        unsafe { core::arch::asm!("dsb ish", options(nostack, preserves_flags)) };
        if ctr >> 29 & 1 == 0 {
            let line = 4usize << (ctr & 0xf);
            let mut a = start & !(line - 1);
            while a < end {
                // SAFETY: invalidate to PoU on our own code memory.
                unsafe {
                    core::arch::asm!("ic ivau, {}", in(reg) a, options(nostack, preserves_flags))
                };
                a += line;
            }
            // SAFETY: barrier only.
            unsafe { core::arch::asm!("dsb ish", options(nostack, preserves_flags)) };
        }
        // SAFETY: barrier only.
        unsafe { core::arch::asm!("isb", options(nostack, preserves_flags)) };
    }

    fn barrier_mode(&self) -> BarrierMode {
        self.barrier
    }

    fn process_barrier(&self) {
        match self.barrier {
            BarrierMode::Membarrier => {
                membarrier(1 << 3);
            }
            BarrierMode::Fence => core::sync::atomic::fence(Ordering::SeqCst),
        }
    }

    fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError> {
        let p = match prot {
            Prot::ReadWriteExec | Prot::ReadExec => mem::PAGE_EXECUTE_READWRITE,
            _ => mem::PAGE_READWRITE,
        };
        virt_alloc_high(len, mem::MEM_COMMIT | mem::MEM_RESERVE, p)
            .map(|a| a as *mut u8)
            .map_err(|e| HostError(e as i64))
    }

    unsafe fn dealloc(&self, addr: *mut u8, _len: usize) {
        if !addr.is_null() {
            free(addr as u64);
        }
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
        let p = match prot {
            Prot::None => mem::PAGE_NOACCESS,
            Prot::Read => mem::PAGE_READONLY,
            Prot::ReadWrite => mem::PAGE_READWRITE,
            Prot::ReadExec => mem::PAGE_EXECUTE_READ,
            Prot::ReadWriteExec => mem::PAGE_EXECUTE_READWRITE,
        };
        let old = protect_raw(addr, len, p).map_err(|e| HostError(e as i64))?;
        Ok(win_prot(old).unwrap_or(Prot::None))
    }

    /// Committed pages only; guard pages read as `None` (the SMC tracker
    /// leaves them alone).
    fn query(&self, addr: u64) -> Option<MemInfo> {
        let m = query_cached(addr)?;
        if m.state != mem::MEM_COMMIT || m.protect & mem::PAGE_GUARD != 0 {
            return None;
        }
        Some(MemInfo {
            base: m.base,
            len: m.size,
            prot: win_prot(m.protect)?,
            committed: true,
        })
    }

    fn page_size(&self) -> usize {
        4096
    }

    fn yield_now(&self) {
        // SAFETY: no arguments.
        unsafe { NtYieldExecution() };
    }

    fn now_ns(&self) -> u64 {
        let (cnt, frq): (u64, u64);
        // SAFETY: the generic timer is readable at EL0.
        unsafe {
            core::arch::asm!("mrs {}, CNTVCT_EL0", out(reg) cnt);
            core::arch::asm!("mrs {}, CNTFRQ_EL0", out(reg) frq);
        }
        ((cnt as u128 * 1_000_000_000) / frq.max(1) as u128) as u64
    }

    fn log(&self, bytes: &[u8]) {
        super::rt::log_bytes(bytes);
    }

    fn process(&self) -> Option<(u64, alloc::string::String)> {
        Some(super::rt::process())
    }

    fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
        None
    }

    /// The bridge is the only native code a 32-bit guest can reach.
    fn is_native(&self, rip: u64) -> bool {
        sim::bridge().kind(rip).is_some()
    }

    fn doorbell(&self, state: &mut CpuState) {
        sim::doorbell(state);
    }

    fn drain(&self) {
        let need = match sim::xpwl_word() {
            // SAFETY: `w` points to the process's live `CHPE_WORK_LIST` head word.
            Some(w) => unsafe { (*w).load(Ordering::Acquire) != 0 },
            None => true,
        };
        if need {
            // SAFETY: wow64's own drain; returns at once when the list is empty.
            unsafe { Wow64ProcessPendingCrossProcessItems() };
            // Remote alloc/protect/free work just ran in this process.
            vm_invalidate_all();
        }
        bridge::settle_fpsr();
    }

    fn xpwl_word(&self) -> Option<*const AtomicU32> {
        sim::xpwl_word()
    }

    unsafe fn read_checked(&self, addr: u64, dst: &mut [u8]) -> bool {
        // SAFETY: the caller holds PageLock and verified every page is Checked.
        unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len()) };
        true
    }

    fn read_readonly(&self, host_addr: u64, dst: &mut [u8]) -> bool {
        // SAFETY: caller verified `[host_addr, host_addr + dst.len())` lies inside
        // a registered PE read-only range with committed readable pages.
        unsafe {
            core::ptr::copy_nonoverlapping(host_addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }

    fn cache_read(&self, name: &str, max_bytes: usize) -> Option<Vec<u8>> {
        let dir = self.cache_dir.as_deref()?;
        diskio::read_file(dir, name, max_bytes)
    }

    fn cache_map(&self, name: &str, max_bytes: usize) -> Option<armor_runtime::CacheBuf> {
        let dir = self.cache_dir.as_deref()?;
        diskio::map_file(dir, name, max_bytes)
    }

    fn cache_write_atomic(&self, name: &str, data: &[u8]) -> bool {
        let Some(dir) = self.cache_dir.as_deref() else {
            return false;
        };
        diskio::write_file_atomic(dir, name, data)
    }

    fn cache_append(&self, name: &str, expected_len: usize, data: &[u8]) -> bool {
        let Some(dir) = self.cache_dir.as_deref() else {
            return false;
        };
        diskio::append_file(dir, name, expected_len, data)
    }

    fn os_thread_count(&self) -> Option<usize> {
        linux_proc_stat_threads()
    }

    fn enable_thread_hw_tso(&self) -> bool {
        self.features.hw_tso && linux_enable_hw_tso()
    }

    /// Lazy i386 frame-escape proofs (`armor_pdata::i386`).
    fn pdata_hints(
        &self,
        pc: u64,
    ) -> Option<(
        Vec<armor_core::policy::AddrRange>,
        Vec<armor_core::policy::AddrRange>,
    )> {
        sim::pdata_hints(pc)
    }
}
