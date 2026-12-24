//! Armor inside Wine: the host, the boot probes and a
//! self-test that runs Armor-translated x86 in this process.
//!
//! - Features come from the ID registers (`mrs`; Linux emulates EL0 reads,
//!   HWCAP_CPUID). The spec's registry route (`CP 40xx`) gives the same
//!   values; `mrs` needs no registry access during `ProcessInit`.
//! - Barrier: Linux `membarrier` (private expedited) when registering and
//!   querying both work, else Fence mode. `ARMOR_BARRIER=fence` skips the probe.
//! - Code memory: `NtAllocateVirtualMemoryEx` with `MEM_EXTENDED_PARAMETER_EC_CODE`,
//!   so Wine's call checker treats the glue and the cache as EC code.

use super::{HANDLE, NTSTATUS, PVOID, env};
use alloc::vec::Vec;
use armor_arm64ec_pure::access::win_prot;
use armor_arm64ec_pure::cpu::parse_features_from_id_regs;
use armor_runtime::{BarrierMode, CodeMem, Host, HostError, HostFeatures, MemInfo, Prot};
use core::sync::atomic::Ordering;

#[repr(C)]
struct MemExtendedParameter {
    ty: u64,
    value: u64,
}

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_TOP_DOWN: u32 = 0x0010_0000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS: u64 = 5;
const MEM_EXTENDED_PARAMETER_EC_CODE: u64 = 0x40;

ntdll! {
    fn NtAllocateVirtualMemoryEx(p: HANDLE, addr: *mut PVOID, size: *mut usize, ty: u32, prot: u32,
                                 params: *mut MemExtendedParameter, count: u32) -> NTSTATUS;
    fn NtAllocateVirtualMemory(p: HANDLE, addr: *mut PVOID, zero: usize, size: *mut usize, ty: u32, prot: u32)
                               -> NTSTATUS;
    fn NtFreeVirtualMemory(p: HANDLE, addr: *mut PVOID, size: *mut usize, ty: u32) -> NTSTATUS;
    fn NtFlushProcessWriteBuffers();
    fn NtYieldExecution() -> NTSTATUS;
}

pub(crate) fn current_process() -> HANDLE {
    usize::MAX as HANDLE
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

const PR_GET_MEM_MODEL: u64 = 0x6d4d_444c;
const PR_SET_MEM_MODEL: u64 = 0x4d4d_444c;
const PR_SET_MEM_MODEL_TSO: u64 = 1;

/// Read `/proc/self/stat` via raw Linux syscalls (0 PE imports, 0 heap alloc,
/// 512-byte stack buffer) to count all OS threads in this process (Windows and
/// Wine unix/Vulkan pthreads alike). Fail-closed (`None`) on any error.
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

/// Enable Linux `PR_SET_MEM_MODEL_TSO` on the calling thread via raw `svc #0`
/// and verify read-back via `PR_GET_MEM_MODEL`. Returns `false` on kernels
/// without hardware TSO support (`-EINVAL`).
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

#[inline(never)]
pub fn features(knobs: &armor_runtime::knobs::Knobs) -> HostFeatures {
    let (i0, i1, m1, m2, i2) = id_regs();
    let mut env_buf = [0u16; 64];
    let no_crypto = matches!(env(w!("ARMOR_NO_CRYPTO"), &mut env_buf), Some(n) if super::env_is(&env_buf[..n], "1"));
    let mut f = parse_features_from_id_regs(i0, i1, m1, m2, i2, knobs.no_afp, no_crypto);
    if knobs.hw_tso && !knobs.strict_tso && linux_enable_hw_tso() {
        f.hw_tso = true;
    }
    f
}

/// [`armor_runtime::sync`] lock waiters' yield hook (already imported: `yield_now`).
fn nt_yield() {
    // SAFETY: no arguments.
    unsafe { NtYieldExecution() };
}

static THP_ENABLED: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

/// Linux `madvise(MADV_HUGEPAGE)` on the 2 MiB-aligned middle of `[addr, addr + len)`, raw like `membarrier`.
/// Transparent huge pages under the code arenas cut iTLB misses on hot translated code; on a kernel with THP
/// `never` (or seccomp refusing it) it is a no-op. A hint only: no content, protection or Wine view changes.
/// `ARMOR_THP=0` skips it (cached once). Returns the syscall's result (0: advised).
fn hugepage_advise(addr: u64, len: usize) -> i64 {
    const HUGE: u64 = 2 << 20;
    const MADVISE: u64 = 233;
    const MADV_HUGEPAGE: u64 = 14;
    let mut state = THP_ENABLED.load(Ordering::Relaxed);
    if state == 0 {
        let mut v = [0u16; 64];
        state = if matches!(env(w!("ARMOR_THP"), &mut v), Some(n) if super::env_is(&v[..n], "0")) {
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

/// Linux `membarrier`, raw: Wine's PE side has no wrapper.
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
    if let Some(n) = env(w!("ARMOR_BARRIER"), &mut v)
        && super::env_is(&v[..n], "fence")
    {
        return BarrierMode::Fence;
    }
    // Wine registers its own membarrier lazily here (spec §6.3 step 4).
    // SAFETY: no arguments.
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

pub struct WineHost {
    pub features: HostFeatures,
    pub barrier: BarrierMode,
    /// Resolved NT directory path (`\??\...`) for `.armorcache` persistence, or `None` if disabled.
    pub cache_dir: Option<Vec<u16>>,
}

pub(crate) fn virt_alloc(len: usize, prot: u32, ec: bool) -> Result<*mut u8, HostError> {
    crate::ec::with_syscall_callback(|| {
        // Allocate top-down first so the JIT code cache, immutable glue page,
        // emulator stacks, and return trampoline live high in the user address
        // space instead of immediately abutting low guest thread stacks
        // (`TEB.StackBase`), falling back to bottom-up if the host rejects it.
        for ty in [
            MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN,
            MEM_COMMIT | MEM_RESERVE,
        ] {
            let mut addr: PVOID = core::ptr::null_mut();
            let mut size = len;
            let st = if ec {
                let mut p = MemExtendedParameter {
                    ty: MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS,
                    value: MEM_EXTENDED_PARAMETER_EC_CODE,
                };
                // SAFETY: out-pointers to locals; one extended parameter.
                unsafe {
                    NtAllocateVirtualMemoryEx(
                        current_process(),
                        &mut addr,
                        &mut size,
                        ty,
                        prot,
                        &mut p,
                        1,
                    )
                }
            } else {
                // SAFETY: as above.
                unsafe {
                    NtAllocateVirtualMemory(current_process(), &mut addr, 0, &mut size, ty, prot)
                }
            };
            if st >= 0 {
                return Ok(addr as *mut u8);
            }
            if ty == (MEM_COMMIT | MEM_RESERVE) {
                return Err(HostError(st as i64));
            }
        }
        unreachable!()
    })
}

impl Host for WineHost {
    fn features(&self) -> HostFeatures {
        self.features
    }

    /// One RWX EC_CODE mapping: Wine on Linux allows RWX, so the write
    /// view is the exec view.
    fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
        armor_runtime::sync::set_yield_hook(nt_yield);
        // SAFETY: `code_base` was returned by `virt_alloc` (`MEM_COMMIT|MEM_RESERVE`)
        // and `flush_icache` handles cache maintenance.
        let p = virt_alloc(len, PAGE_EXECUTE_READWRITE, true)?;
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
        const MADV_DONTNEED: u64 = 4;
        const MADV_PAGEOUT: u64 = 21;
        if ptr.is_null() || len == 0 {
            return;
        }
        let r: i64;
        // SAFETY: advice-only Linux syscall on a read-only `.armorcache` file
        // mapping owned by this process; pages stay mapped and fault back on demand.
        unsafe {
            core::arch::asm!(
                "svc #0",
                in("x8") MADVISE,
                inlateout("x0") ptr as u64 => r,
                in("x1") len as u64,
                in("x2") MADV_PAGEOUT,
                options(nostack),
            );
        }
        if r == -22 {
            let _fb: i64;
            // SAFETY: fallback on kernels without MADV_PAGEOUT; advice-only on clean file view.
            unsafe {
                core::arch::asm!(
                    "svc #0",
                    in("x8") MADVISE,
                    inlateout("x0") ptr as u64 => _fb,
                    in("x1") len as u64,
                    in("x2") MADV_DONTNEED,
                    options(nostack),
                );
            }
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
        // keeping the RWX EC_CODE mapping intact (fixes retired-arena RSS/OOM).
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
        // SAFETY: the caller owns this range of the RWX cache.
        unsafe {
            if bytes.len() == 4 {
                // A link patch: one single-copy-atomic store.
                let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                (*(exec as *const core::sync::atomic::AtomicU32)).store(w, Ordering::Release);
            } else if bytes.len() == 8 && (exec as usize).is_multiple_of(8) {
                // An IC literal patch: one single-copy-atomic store.
                let w = u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                (*(exec as *const core::sync::atomic::AtomicU64)).store(w, Ordering::Release);
            } else {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), exec as *mut u8, bytes.len());
            }
        }
    }

    /// Cache maintenance by hand: `NtFlushInstructionCache` calls back into
    /// this DLL's `FlushInstructionCacheHeavy`, which would invalidate the
    /// cache under the code lock the caller holds.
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
                // SAFETY: clean to the point of unification; our own mapped code memory.
                unsafe {
                    core::arch::asm!("dc cvau, {}", in(reg) a, options(nostack, preserves_flags))
                };
                a += line;
            }
        }
        // SAFETY: barriers only.
        unsafe { core::arch::asm!("dsb ish", options(nostack, preserves_flags)) };
        if ctr >> 29 & 1 == 0 {
            let line = 4usize << (ctr & 0xf);
            let mut a = start & !(line - 1);
            while a < end {
                // SAFETY: invalidate to the point of unification; our own mapped code memory.
                unsafe {
                    core::arch::asm!("ic ivau, {}", in(reg) a, options(nostack, preserves_flags))
                };
                a += line;
            }
            // SAFETY: barriers only.
            unsafe { core::arch::asm!("dsb ish", options(nostack, preserves_flags)) };
        }
        // SAFETY: barriers only.
        unsafe { core::arch::asm!("isb", options(nostack, preserves_flags)) };
    }

    fn barrier_mode(&self) -> BarrierMode {
        self.barrier
    }

    fn process_barrier(&self) {
        match self.barrier {
            // MEMBARRIER_CMD_PRIVATE_EXPEDITED
            BarrierMode::Membarrier => {
                membarrier(1 << 3);
            }
            BarrierMode::Fence => core::sync::atomic::fence(Ordering::SeqCst),
        }
    }

    fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError> {
        let p = match prot {
            Prot::ReadWriteExec | Prot::ReadExec => PAGE_EXECUTE_READWRITE,
            _ => PAGE_READWRITE,
        };
        virt_alloc(len, p, false)
    }

    unsafe fn dealloc(&self, addr: *mut u8, _len: usize) {
        const MEM_RELEASE: u32 = 0x8000;
        if addr.is_null() {
            return;
        }
        crate::ec::with_syscall_callback(|| {
            let mut base = addr as PVOID;
            let mut size: usize = 0;
            // SAFETY: `addr` was allocated by `virt_alloc` (`NtAllocateVirtualMemory`).
            unsafe { NtFreeVirtualMemory(current_process(), &mut base, &mut size, MEM_RELEASE) };
        });
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
        let p = match prot {
            Prot::None => 0x01,
            Prot::Read => 0x02,
            Prot::ReadWrite => 0x04,
            Prot::ReadExec => 0x20,
            Prot::ReadWriteExec => 0x40,
        };
        let old = crate::syscall::protect(addr, len, p).map_err(|e| HostError(e as i64))?;
        Ok(win_prot(old).unwrap_or(Prot::None))
    }

    /// Committed pages only; guard pages and unknown protections read as
    /// `None`, so the SMC tracker leaves them alone.
    fn query(&self, addr: u64) -> Option<MemInfo> {
        let (base, len, state, protect) = crate::syscall::query(addr)?;
        if state != MEM_COMMIT || protect & 0x100 != 0 {
            return None;
        }
        Some(MemInfo {
            base,
            len,
            prot: win_prot(protect)?,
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
        super::log_bytes(bytes);
    }

    fn process(&self) -> Option<(u64, alloc::string::String)> {
        Some(super::process())
    }

    fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
        None
    }

    fn trace(&self, what: &'static str, a: u64, b: u64) {
        crate::ec::trace(what, a, b);
    }

    fn doorbell(&self, state: &mut armor_core::state::CpuState) {
        crate::ec::suspend(state)
    }

    fn drain(&self) {
        crate::ec::drain();
    }

    fn xpwl_word(&self) -> Option<*const core::sync::atomic::AtomicU32> {
        crate::ec::xpwl_word()
    }

    unsafe fn read_checked(&self, addr: u64, dst: &mut [u8]) -> bool {
        // SAFETY: caller holds PageLock and verified every page in
        // [addr, addr + dst.len()) is Checked (committed RWX, non-guard)
        // with no in-flight protect or free notification.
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

    fn is_native(&self, rip: u64) -> bool {
        crate::ec::is_ec_code(rip) || crate::syscall::redirect_ntdll_syscall(rip).is_some()
    }

    fn cache_read(&self, name: &str, max_bytes: usize) -> Option<Vec<u8>> {
        let dir = self.cache_dir.as_deref()?;
        crate::diskio::read_file(dir, name, max_bytes)
    }

    fn cache_map(&self, name: &str, max_bytes: usize) -> Option<armor_runtime::CacheBuf> {
        let dir = self.cache_dir.as_deref()?;
        crate::diskio::map_file(dir, name, max_bytes)
    }

    fn cache_write_atomic(&self, name: &str, data: &[u8]) -> bool {
        let Some(dir) = self.cache_dir.as_deref() else {
            return false;
        };
        crate::diskio::write_file_atomic(dir, name, data)
    }

    fn cache_append(&self, name: &str, expected_len: usize, data: &[u8]) -> bool {
        let Some(dir) = self.cache_dir.as_deref() else {
            return false;
        };
        crate::diskio::append_file(dir, name, expected_len, data)
    }

    fn os_thread_count(&self) -> Option<usize> {
        linux_proc_stat_threads()
    }

    fn enable_thread_hw_tso(&self) -> bool {
        self.features.hw_tso && linux_enable_hw_tso()
    }

    fn pdata_hints(
        &self,
        pc: u64,
    ) -> Option<(
        Vec<armor_core::policy::AddrRange>,
        Vec<armor_core::policy::AddrRange>,
    )> {
        crate::ec::pdata_hints(pc)
    }
}

/// Translate and run a counted x86 loop with a direct link and an indirect
/// exit, in this process, through the shared cache. Proves the core, the
/// runtime, the glue and EC_CODE memory work under Wine.
#[inline(never)]
pub fn selftest(host: WineHost) -> Result<u64, &'static str> {
    use armor_runtime::{Cache, Config, Stop, slice_fetch};
    // l: add rax, 3; dec rcx; jnz l; lea rdx, [rip+2]; jmp rdx  (rdx = end)
    //    48 83 c0 03 | 48 ff c9 | 75 f7 | 48 8d 15 02 00 00 00 | ff e2
    let code: [u8; 18] = [
        0x48, 0x83, 0xc0, 0x03, 0x48, 0xff, 0xc9, 0x75, 0xf7, 0x48, 0x8d, 0x15, 0x02, 0x00, 0x00,
        0x00, 0xff, 0xe2,
    ];
    const BASE: u64 = 0x1_0000;
    let end = BASE + code.len() as u64;
    let cfg = Config {
        arena_size: 64 << 10,
        arenas: 2,
        l2_log2: 6,
        max_threads: 2,
        opts: armor_core::Options {
            features: host.features().to_core(),
            ..armor_core::Options::default()
        },
        // The self-test loop lives in Armor's own memory.
        smc: false,
        ..Config::default()
    };
    let cache = Cache::new(host, cfg).map_err(|_| "cache")?;
    let mut t = cache.attach().map_err(|_| "attach")?;
    let n = 100u64;
    t.state.gpr[1] = n;
    t.state.rip = BASE;
    t.state.fuel = u64::MAX / 2;
    t.state.mxcsr = 0x1f80;
    let fetch = slice_fetch(BASE, &code);
    let stop = cache.run(&mut t, &fetch, Some(end));
    let (rax, rcx) = (t.state.gpr[0], t.state.gpr[1]);
    let links = cache.stats.links.load(Ordering::Relaxed);
    let (code_base, _) = cache.code_range();
    cache.detach(t);
    drop(cache);
    crate::ec::with_syscall_callback(|| {
        let mut base = code_base as PVOID;
        let mut size = 0usize;
        // SAFETY: `code_base` was returned by `virt_alloc` (`MEM_COMMIT|MEM_RESERVE`)
        // and `cache` was already dropped with no threads attached.
        unsafe {
            NtFreeVirtualMemory(
                current_process(),
                &mut base,
                &mut size,
                0x8000, /* MEM_RELEASE */
            );
        }
    });
    match stop {
        Stop::Done if rax == 3 * n && rcx == 0 => Ok(links),
        Stop::Done => Err("wrong result"),
        Stop::Fault { .. } => Err("guest fault"),
        Stop::Translate { .. } => Err("translate"),
        Stop::Native { .. } => Err("native"),
    }
}
