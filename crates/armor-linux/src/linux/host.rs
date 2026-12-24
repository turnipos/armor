//! `LinuxHost`: the `armor_runtime::Host` for aarch64 Linux
//! (`docs/linux-elf.md` §7). One RWX view for the code cache (single
//! address, no W^X toggling), `dc cvau`/`ic ivau` maintenance,
//! `membarrier(PRIVATE_EXPEDITED)` for the flush Dekker pair when the
//! kernel has it, `/proc/self/maps` for `query`.
//!
//! Guest memory never has host `PROT_EXEC` (`abi::flags::mmap::host_prot`;
//! Android refuses it on noexec file mappings). `query` takes read/write
//! from the host and the guest's `x` from the guest map table
//! ([`GUEST_MAPS`]), so the runtime's SMC tracker and `.armorcache` loader
//! still see guest code as `ReadExec`; `protect` applies only the
//! read/write half on the host.

use crate::layout::CODE_CACHE_HINT;
use armor_core::state::CpuState;
use armor_runtime::{BarrierMode, CodeMem, Host, HostError, HostFeatures, MemInfo, Prot};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

// arm64 `AT_HWCAP` / `AT_HWCAP2` bits (arch/arm64/include/uapi/asm/hwcap.h).
const HWCAP_AES: u64 = 1 << 3;
const HWCAP_PMULL: u64 = 1 << 4;
const HWCAP_SHA1: u64 = 1 << 5;
const HWCAP_SHA2: u64 = 1 << 6;
const HWCAP_ATOMICS: u64 = 1 << 8;
const HWCAP_LRCPC: u64 = 1 << 15;
const HWCAP_USCAT: u64 = 1 << 25;
const HWCAP_ILRCPC: u64 = 1 << 26;
const HWCAP_FLAGM: u64 = 1 << 27;
const HWCAP2_FLAGM2: u64 = 1 << 7;
const HWCAP2_FRINT: u64 = 1 << 8;
const HWCAP2_AFP: u64 = 1 << 20;
const HWCAP2_RPRES: u64 = 1 << 21;
const HWCAP2_LRCPC3: u64 = 1 << 46;

const MEMBARRIER_CMD_PRIVATE_EXPEDITED: libc::c_long = 8;
const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: libc::c_long = 16;

/// `-errno` of the last failed libc call.
pub fn errno() -> i64 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO) as i64
}

/// Raw syscall returning the kernel's `-errno` convention as `u64`.
///
/// Uses inline `svc #0` on Linux/aarch64 to bypass libc's PLT wrapper and TLS
/// `errno` store/load on every guest syscall.
///
/// # Safety
/// The arguments are valid for syscall `nr` (pointers point where the
/// kernel will read/write).
#[inline]
pub unsafe fn sys(nr: libc::c_long, a: [u64; 6]) -> u64 {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let r: u64;
        // SAFETY: caller guarantees `nr` and `a[0..6]` satisfy the Linux aarch64 syscall ABI.
        unsafe {
            core::arch::asm!(
                "svc #0",
                in("x8") nr as u64,
                inlateout("x0") a[0] => r,
                in("x1") a[1],
                in("x2") a[2],
                in("x3") a[3],
                in("x4") a[4],
                in("x5") a[5],
                options(nostack),
            );
        }
        r
    }
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    {
        // SAFETY: caller's contract.
        let r = unsafe { libc::syscall(nr, a[0], a[1], a[2], a[3], a[4], a[5]) };
        if r == -1 { (-errno()) as u64 } else { r as u64 }
    }
}

#[derive(Debug)]
pub struct LinuxHost {
    page: usize,
    hwcap: u64,
    hwcap2: u64,
    membarrier: bool,
    hw_tso: bool,
    /// `ARMOR_LOG`-style debug tracing (`--strace` turns it on).
    pub trace: bool,
    /// `ARMOR_LINUX_CACHE`: where `.armorcache` files live.
    pub cache_dir: Option<std::path::PathBuf>,
    pub barriers: AtomicU64,
}

const PR_GET_MEM_MODEL: libc::c_long = 0x6d4d_444c;
const PR_SET_MEM_MODEL: libc::c_long = 0x4d4d_444c;
const PR_SET_MEM_MODEL_TSO: u64 = 1;

fn enable_linux_hw_tso() -> bool {
    // SAFETY: plain `prctl(PR_SET_MEM_MODEL, PR_SET_MEM_MODEL_TSO)` with no pointers.
    let set_r = unsafe {
        sys(
            libc::SYS_prctl,
            [PR_SET_MEM_MODEL as u64, PR_SET_MEM_MODEL_TSO, 0, 0, 0, 0],
        )
    } as i64;
    if set_r != 0 {
        return false;
    }
    // SAFETY: plain `prctl(PR_GET_MEM_MODEL)` with no pointers.
    let get_r = unsafe { sys(libc::SYS_prctl, [PR_GET_MEM_MODEL as u64, 0, 0, 0, 0, 0]) } as i64;
    get_r == PR_SET_MEM_MODEL_TSO as i64
}

impl Default for LinuxHost {
    fn default() -> Self {
        LinuxHost::new()
    }
}

impl LinuxHost {
    pub fn new() -> LinuxHost {
        // SAFETY: getauxval and sysconf only read process state.
        let (hwcap, hwcap2, page) = unsafe {
            (
                libc::getauxval(libc::AT_HWCAP),
                libc::getauxval(libc::AT_HWCAP2),
                libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize,
            )
        };
        // SAFETY: registration takes no pointers; failure (old kernel,
        // seccomp) leaves us in Fence mode.
        let membarrier = unsafe {
            libc::syscall(
                libc::SYS_membarrier,
                MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED,
                0,
            )
        } == 0;
        let knobs = armor_runtime::knobs::Knobs::from_env(&|k| std::env::var(k).ok());
        let hw_tso = knobs.hw_tso && !knobs.strict_tso && enable_linux_hw_tso();
        LinuxHost {
            page,
            hwcap,
            hwcap2,
            membarrier,
            hw_tso,
            trace: false,
            cache_dir: None,
            barriers: AtomicU64::new(0),
        }
    }
}

/// Highest user VA bit count: 48 if a mapping at 2^47 (the start of Armor's
/// half, `layout::HOST_LO_48`) succeeds, else 39 (or less).
pub fn probe_va_bits() -> u32 {
    let at = 1u64 << 47;
    // SAFETY: a fresh PROT_NONE page we unmap again; NOREPLACE never
    // clobbers an existing mapping.
    unsafe {
        let p = libc::mmap(
            at as *mut libc::c_void,
            4096,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            // EEXIST means something already lives there: still 48 bits.
            return if errno() == libc::EEXIST as i64 {
                48
            } else {
                39
            };
        }
        libc::munmap(p, 4096);
        if p as u64 == at { 48 } else { 39 }
    }
}

fn prot_bits(p: Prot) -> i32 {
    match p {
        Prot::None => libc::PROT_NONE,
        Prot::Read => libc::PROT_READ,
        Prot::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
        Prot::ReadExec => libc::PROT_READ | libc::PROT_EXEC,
        Prot::ReadWriteExec => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
    }
}

/// `p` without execute: what guest memory gets on the host.
fn without_exec(p: Prot) -> Prot {
    match p {
        Prot::ReadExec => Prot::Read,
        Prot::ReadWriteExec => Prot::ReadWrite,
        p => p,
    }
}

/// `p` with execute added (readable host memory only).
fn with_exec(p: Prot) -> Prot {
    match p {
        Prot::Read => Prot::ReadExec,
        Prot::ReadWrite => Prot::ReadWriteExec,
        p => p,
    }
}

/// The guest's memory map: every guest mapping and its guest `PROT_*`
/// (`Process::maps` points here). `LinuxHost::query` reads the guest's `x`
/// from it, since the host never has `PROT_EXEC` on guest memory.
pub static GUEST_MAPS: std::sync::RwLock<crate::maps::Maps> =
    std::sync::RwLock::new(crate::maps::Maps::new());

/// Host view `(lo, hi, prot)` of the range holding `addr`, with the guest's
/// `x` bit where a guest mapping covers `addr` (clipped to that mapping).
fn overlay_guest_exec(host: (u64, u64, Prot), guest: Option<(u64, u64, u32)>) -> (u64, u64, Prot) {
    let (lo, hi, prot) = host;
    match guest {
        None => (lo, hi, prot),
        Some((glo, ghi, gprot)) => {
            let p = without_exec(prot);
            let p = if gprot & crate::abi::flags::mmap::PROT_EXEC != 0 {
                with_exec(p)
            } else {
                p
            };
            (lo.max(glo), hi.min(ghi), p)
        }
    }
}

/// The host's memory map, parsed from `/proc/self/maps` once and kept
/// current: `protect` and the guest's `mmap`/`munmap`/`mprotect`
/// ([`host_maps_changed`]) update it in place; `mremap`/`brk`/`shm*`, a
/// failed `mprotect` or `MAP_FIXED` (the kernel may have changed part of
/// the range) and Armor's own allocations call [`invalidate_host_maps`].
/// Before this cache, every `query` (several per compile) reread the whole
/// file: Wine processes, with thousands of mappings, spent minutes there
/// (5c live). Until 2026-12-14 every guest `mmap`/`mprotect` dropped it,
/// so a JIT or loader interleaving them with compiles still reread it.
static HOST_MAPS: std::sync::RwLock<Option<Vec<(u64, u64, Prot)>>> = std::sync::RwLock::new(None);

/// `msr fpsr, xzr` (only when `fpsr != 0`): with `Config::live_fpsr` hardware
/// FPSR carries guest MXCSR flags between region exits, each exit folds it into
/// `CpuState::mxcsr`, so after host code runs it must start from zero. Guarding
/// with `mrs; cbz` avoids the pipeline-serializing `msr fpsr` on syscalls that
/// left FPSR untouched (99%+ of calls).
pub fn clear_fpsr() {
    // SAFETY: FPSR is readable/writable at EL0; only cumulative flags change.
    unsafe {
        core::arch::asm!(
            "mrs {t}, fpsr",
            "cbz {t}, 1f",
            "msr fpsr, xzr",
            "1:",
            t = out(reg) _,
            options(nomem, nostack, preserves_flags),
        );
    }
}

/// Drop the cached host map (reread on the next `query`).
pub fn invalidate_host_maps() {
    *HOST_MAPS.write().unwrap_or_else(|e| e.into_inner()) = None;
}

/// What a guest syscall did to `[lo, hi)` on the host.
#[derive(Clone, Copy, Debug)]
pub enum MapChange {
    /// `mmap`: one new mapping with these host `PROT_*` bits.
    Map(u32),
    /// `munmap`.
    Unmap,
    /// `mprotect` that succeeded: these bits where mapped.
    Protect(u32),
}

/// Host `PROT_*` bits as the [`Prot`] `/proc/self/maps` would show.
fn prot_of_bits(b: u32) -> Prot {
    let (r, w) = (
        b & libc::PROT_READ as u32 != 0,
        b & libc::PROT_WRITE as u32 != 0,
    );
    match (r, w, b & libc::PROT_EXEC as u32 != 0) {
        (_, true, false) => Prot::ReadWrite,
        (_, false, true) => Prot::ReadExec,
        (true, false, false) => Prot::Read,
        _ => Prot::None,
    }
}

/// Apply a guest mapping change to the cached host map instead of dropping
/// it. Call it right after the host syscall, before the runtime re-protects
/// SMC pages (`Cache::end_protect`), which updates the cache itself.
/// `ARMOR_MAPS_CHECK=1` rereads `/proc/self/maps` after each one and
/// aborts on a difference around the range.
pub fn host_maps_changed(lo: u64, hi: u64, change: MapChange) {
    let mut g = HOST_MAPS.write().unwrap_or_else(|e| e.into_inner());
    let Some(v) = g.as_mut() else { return };
    match change {
        MapChange::Map(b) => crate::maps::set_range(v, lo, hi, Some(prot_of_bits(b))),
        MapChange::Unmap => crate::maps::set_range(v, lo, hi, None),
        MapChange::Protect(b) => crate::maps::set_covered(v, lo, hi, prot_of_bits(b)),
    }
    if maps_check() {
        check_host_maps(v, lo, hi, change);
    }
}

fn maps_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARMOR_MAPS_CHECK").is_some_and(|v| v == "1"))
}

/// The cached view of `[lo, hi)` and one page either side (the split edges)
/// must equal the kernel's,
/// adjacent equal protections merged (the kernel merges VMAs, the cache
/// splits ranges). The window stays near the change: another thread's
/// mapping change elsewhere may not be in the cache yet.
fn check_host_maps(v: &[(u64, u64, Prot)], lo: u64, hi: u64, change: MapChange) {
    let (wlo, whi) = (lo.saturating_sub(4096), hi.saturating_add(4096));
    let view = |it: &mut dyn Iterator<Item = (u64, u64, Prot)>| {
        let mut out: Vec<(u64, u64, Prot)> = Vec::new();
        for (s, e, p) in it {
            let (s, e) = (s.max(wlo), e.min(whi));
            if s >= e {
                continue;
            }
            match out.last_mut() {
                Some(l) if l.1 == s && l.2 == p => l.1 = e,
                _ => out.push((s, e, p)),
            }
        }
        out
    };
    let Ok(text) = std::fs::read_to_string("/proc/self/maps") else {
        return;
    };
    let kernel = view(&mut text.lines().filter_map(parse_maps_line));
    let cached = view(&mut v.iter().copied());
    if kernel != cached {
        flog!(
            "armor-linux: ARMOR_MAPS_CHECK: {change:?} [{lo:#x}, {hi:#x}) left the host map cache wrong\n kernel {kernel:x?}\n cached {cached:x?}"
        );
        std::process::abort();
    }
}

/// Parse one `/proc/self/maps` line: `lo-hi rwxp ...`.
pub fn parse_maps_line(l: &str) -> Option<(u64, u64, Prot)> {
    let mut f = l.split_whitespace();
    let (lo, hi) = f.next()?.split_once('-')?;
    let perms = f.next()?.as_bytes();
    let (r, w, x) = (
        perms.first() == Some(&b'r'),
        perms.get(1) == Some(&b'w'),
        perms.get(2) == Some(&b'x'),
    );
    let prot = match (r, w, x) {
        (_, true, true) => Prot::ReadWriteExec,
        (_, true, false) => Prot::ReadWrite,
        (_, false, true) => Prot::ReadExec,
        (true, false, false) => Prot::Read,
        _ => Prot::None,
    };
    Some((
        u64::from_str_radix(lo, 16).ok()?,
        u64::from_str_radix(hi, 16).ok()?,
        prot,
    ))
}

impl Host for LinuxHost {
    fn features(&self) -> HostFeatures {
        let no_crypto = std::env::var_os("ARMOR_NO_CRYPTO").is_some_and(|v| v == "1");
        HostFeatures {
            lse: self.hwcap & HWCAP_ATOMICS != 0,
            lse2: self.hwcap & HWCAP_USCAT != 0,
            lrcpc: self.hwcap & HWCAP_LRCPC != 0,
            lrcpc2: self.hwcap & HWCAP_ILRCPC != 0,
            lrcpc3: self.hwcap2 & HWCAP2_LRCPC3 != 0,
            flagm: self.hwcap & HWCAP_FLAGM != 0,
            flagm2: self.hwcap2 & HWCAP2_FLAGM2 != 0,
            afp: self.hwcap2 & HWCAP2_AFP != 0,
            rpres: self.hwcap2 & HWCAP2_RPRES != 0,
            frintts: self.hwcap2 & HWCAP2_FRINT != 0,
            aes: !no_crypto && self.hwcap & HWCAP_AES != 0,
            pmull: !no_crypto && self.hwcap & HWCAP_PMULL != 0,
            sha: !no_crypto && self.hwcap & HWCAP_SHA1 != 0 && self.hwcap & HWCAP_SHA2 != 0,
            hw_tso: self.hw_tso,
            page_size: self.page,
        }
    }

    fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
        let len = len.div_ceil(self.page) * self.page;
        let rwx = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        // SAFETY: fresh anonymous memory; the hint keeps it in Armor's half
        // (above the x86-64 guest window). NOREPLACE never clobbers.
        let mut p = unsafe {
            libc::mmap(
                CODE_CACHE_HINT as *mut libc::c_void,
                len,
                rwx,
                flags | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            // SAFETY: as above, kernel's choice of address.
            p = unsafe { libc::mmap(core::ptr::null_mut(), len, rwx, flags, -1, 0) };
        }
        if p == libc::MAP_FAILED {
            return Err(HostError(errno()));
        }
        armor_runtime::sync::set_yield_hook(std::thread::yield_now);
        invalidate_host_maps();
        Ok(CodeMem {
            exec: p.cast(),
            write: p.cast(),
            len,
        })
    }

    fn advise_huge_code(&self, exec: *const u8, len: usize) {
        static THP_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*THP_ON.get_or_init(|| std::env::var_os("ARMOR_THP").is_none_or(|v| v != "0")) {
            return;
        }
        const HUGE: usize = 2 << 20;
        let lo = (exec as usize).next_multiple_of(HUGE);
        let hi = (exec as usize + len) & !(HUGE - 1);
        if hi > lo {
            // SAFETY: advice-only on our code arena mapping.
            unsafe { libc::madvise(lo as *mut libc::c_void, hi - lo, libc::MADV_HUGEPAGE) };
        }
    }

    fn advise_cold_cache(&self, ptr: *const u8, len: usize) {
        const MADV_PAGEOUT: libc::c_int = 21;
        if ptr.is_null() || len == 0 {
            return;
        }
        // SAFETY: advice-only on a read-only file mapping owned by this process.
        let r = unsafe { libc::madvise(ptr.cast_mut().cast(), len, MADV_PAGEOUT) };
        if r != 0 && errno() == libc::EINVAL as i64 {
            // SAFETY: fallback on kernels without MADV_PAGEOUT.
            unsafe { libc::madvise(ptr.cast_mut().cast(), len, libc::MADV_DONTNEED) };
        }
    }

    unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
        let w = exec as *mut u8;
        if bytes.len() == 4 && (w as usize).is_multiple_of(4) {
            let v = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            // SAFETY: 4-byte aligned word inside our RWX code mapping (caller).
            unsafe { (*(w as *const AtomicU32)).store(v, Ordering::Release) };
        } else if bytes.len() == 8 && (w as usize).is_multiple_of(8) {
            let mut a = [0u8; 8];
            a.copy_from_slice(bytes);
            // SAFETY: 8-byte aligned doubleword inside our RWX code mapping.
            unsafe { (*(w as *const AtomicU64)).store(u64::from_le_bytes(a), Ordering::Release) };
        } else {
            // SAFETY: the caller keeps the range inside one code mapping.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), w, bytes.len()) };
        }
    }

    unsafe fn flush_icache(&self, exec: *const u8, len: usize) {
        // SAFETY: cache maintenance by VA on our own mapping is harmless;
        // CTR_EL0 is readable from EL0 on Linux (SCTLR_EL1.UCT).
        unsafe { flush_icache_range(exec as usize, len) }
    }

    fn barrier_mode(&self) -> BarrierMode {
        if self.membarrier {
            BarrierMode::Membarrier
        } else {
            BarrierMode::Fence
        }
    }

    fn process_barrier(&self) {
        self.barriers.fetch_add(1, Ordering::Relaxed);
        if self.membarrier {
            // SAFETY: no pointers; registered in `new`.
            unsafe {
                libc::syscall(libc::SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0);
            }
        } else {
            std::sync::atomic::fence(Ordering::SeqCst);
        }
    }

    fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError> {
        // SAFETY: fresh anonymous memory (kernel-chosen, Armor's half).
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                prot_bits(prot),
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(HostError(errno()));
        }
        invalidate_host_maps();
        Ok(p.cast())
    }

    unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
        if addr.is_null() || len == 0 {
            return;
        }
        // SAFETY: allocated by `LinuxHost::alloc` via `mmap`.
        unsafe { libc::munmap(addr.cast(), len) };
        invalidate_host_maps();
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
        // The runtime only protects guest pages (SMC holds and their
        // release) and ignores the returned old protection: skip the extra
        // `query` lock round trip. Execute stays in the guest map, never host.
        let host = without_exec(prot);
        // SAFETY: the runtime only protects guest pages it tracks.
        if unsafe { libc::mprotect(addr as *mut libc::c_void, len, prot_bits(host)) } != 0 {
            return Err(HostError(errno()));
        }
        // The runtime's SMC holds are the hot path: update the cached map
        // in place rather than rereading /proc/self/maps.
        if let Some(v) = HOST_MAPS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            crate::maps::set_covered(v, addr, addr + len as u64, host);
        }
        Ok(Prot::None)
    }

    unsafe fn discard_code(&self, exec: *const u8, len: usize) {
        if len == 0 {
            return;
        }
        // SAFETY: caller guarantees no thread executes from or reads `[exec, exec+len)`.
        unsafe {
            libc::madvise(exec as *mut libc::c_void, len, libc::MADV_DONTNEED);
        }
    }

    unsafe fn read_checked(&self, addr: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        // SAFETY: caller holds `PageLock` and verified every page in
        // `[addr, addr + dst.len())` is Checked (committed, readable, non-guard)
        // with no pending protect or free.
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }

    fn read_readonly(&self, host_addr: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        // Fault-safe guest read via `armor_uaccess_copy` so even a concurrent
        // `munmap`/`mprotect(PROT_NONE)` cannot crash translation.
        super::mem::read_partial(host_addr, dst) == dst.len()
    }

    fn query(&self, addr: u64) -> Option<MemInfo> {
        let host = {
            let fast = {
                let g = HOST_MAPS.read().unwrap_or_else(|e| e.into_inner());
                g.as_deref().map(|v| crate::maps::lookup(v, addr))
            };
            match fast {
                Some(hit) => hit?,
                None => {
                    let mut g = HOST_MAPS.write().unwrap_or_else(|e| e.into_inner());
                    if g.is_none() {
                        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
                        *g = Some(maps.lines().filter_map(parse_maps_line).collect());
                    }
                    crate::maps::lookup(g.as_deref()?, addr)?
                }
            }
        };
        // Taken after HOST_MAPS is released: no lock order between them.
        let guest = GUEST_MAPS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .prot_at(addr);
        let (lo, hi, prot) = overlay_guest_exec(host, guest);
        Some(MemInfo {
            base: lo,
            len: hi - lo,
            prot,
            committed: true,
        })
    }

    fn page_size(&self) -> usize {
        self.page
    }

    fn has_xpwl(&self) -> bool {
        false
    }

    fn os_thread_count(&self) -> Option<usize> {
        let bytes = std::fs::read("/proc/self/stat").ok()?;
        armor_runtime::host::parse_proc_stat_threads(&bytes)
    }

    fn enable_thread_hw_tso(&self) -> bool {
        self.hw_tso && enable_linux_hw_tso()
    }

    fn yield_now(&self) {
        // SAFETY: no arguments.
        unsafe { libc::sched_yield() };
    }

    fn now_ns(&self) -> u64 {
        #[cfg(target_arch = "aarch64")]
        {
            static FRQ: AtomicU64 = AtomicU64::new(0);
            let mut frq = FRQ.load(Ordering::Relaxed);
            if frq == 0 {
                // SAFETY: CNTFRQ_EL0 is readable at EL0 on Linux arm64.
                unsafe {
                    core::arch::asm!(
                        "mrs {}, CNTFRQ_EL0",
                        out(reg) frq,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                if frq != 0 {
                    FRQ.store(frq, Ordering::Relaxed);
                }
            }
            if frq != 0 {
                let cnt: u64;
                // SAFETY: CNTVCT_EL0 is readable at EL0 on Linux arm64.
                unsafe {
                    core::arch::asm!(
                        "mrs {}, CNTVCT_EL0",
                        out(reg) cnt,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                return ((cnt as u128 * 1_000_000_000) / frq as u128) as u64;
            }
        }
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: writes one timespec.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }

    fn log(&self, bytes: &[u8]) {
        super::log_line(String::from_utf8_lossy(bytes).trim_end_matches('\n'));
    }

    fn env(&self, name: &str, buf: &mut [u8]) -> Option<usize> {
        let v = std::env::var_os(name)?;
        let b = v.as_encoded_bytes();
        let n = b.len().min(buf.len());
        buf[..n].copy_from_slice(&b[..n]);
        Some(n)
    }

    fn doorbell(&self, state: &mut CpuState) {
        super::signals::on_doorbell(state);
        // Live-FPSR mode: a delivered signal reset or restored `mxcsr`, and
        // the guest's flags are already folded into it (`run_thread`).
        clear_fpsr();
    }

    fn is_native(&self, rip: u64) -> bool {
        super::vdso_fast::is_native(rip)
    }

    fn cache_read(&self, name: &str, max_bytes: usize) -> Option<Vec<u8>> {
        let p = self.cache_dir.as_ref()?.join(name);
        let len = std::fs::metadata(&p).ok()?.len() as usize;
        if len > max_bytes {
            return None;
        }
        std::fs::read(p).ok()
    }

    fn cache_map(&self, name: &str, max_bytes: usize) -> Option<armor_runtime::CacheBuf> {
        use std::os::unix::io::AsRawFd;
        unsafe fn unmap_linux_cache(ptr: *const u8, len: usize) {
            // SAFETY: `ptr..ptr+len` was returned by `libc::mmap` in `cache_map`.
            unsafe { libc::munmap(ptr.cast_mut().cast(), len) };
            invalidate_host_maps();
        }
        let p = self.cache_dir.as_ref()?.join(name);
        let file = std::fs::File::open(&p).ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.len() == 0 || meta.len() as usize > max_bytes {
            return None;
        }
        let len = meta.len() as usize;
        // SAFETY: mapping an open regular file read-only `MAP_PRIVATE`.
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        drop(file);
        if ptr == libc::MAP_FAILED {
            return self
                .cache_read(name, max_bytes)
                .map(armor_runtime::CacheBuf::from_vec);
        }
        // SAFETY: valid mapped range; advisory hint only.
        unsafe { libc::madvise(ptr, len, libc::MADV_SEQUENTIAL) };
        invalidate_host_maps();
        // SAFETY: `ptr..ptr+len` is a valid `PROT_READ|MAP_PRIVATE` mapping released by `unmap_linux_cache`.
        Some(unsafe { armor_runtime::CacheBuf::from_mapped(ptr.cast(), len, unmap_linux_cache) })
    }

    fn cache_write_atomic(&self, name: &str, data: &[u8]) -> bool {
        let Some(dir) = &self.cache_dir else {
            return false;
        };
        // SAFETY: no arguments.
        let tmp = dir.join(format!("{name}.tmp{}", unsafe { libc::getpid() }));
        std::fs::write(&tmp, data).is_ok() && std::fs::rename(&tmp, dir.join(name)).is_ok()
    }

    fn cache_append(&self, name: &str, expected_len: usize, data: &[u8]) -> bool {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;
        let Some(dir) = &self.cache_dir else {
            return false;
        };
        let Ok(mut f) = std::fs::OpenOptions::new()
            .append(true)
            .open(dir.join(name))
        else {
            return false;
        };
        // Serialize multi-process `.armorcache` segment appends with an advisory
        // exclusive flock so sibling processes never interleave segments.
        // SAFETY: `f.as_raw_fd()` is a valid open file descriptor; `LOCK_EX` blocks until held.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return false;
        }
        let ok =
            f.metadata().is_ok_and(|m| m.len() == expected_len as u64) && f.write_all(data).is_ok();
        // SAFETY: releasing the flock acquired above before close.
        unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_UN) };
        ok
    }

    fn trace(&self, what: &'static str, a: u64, b: u64) {
        if self.trace {
            self.log(format!("armor: {what} {a:#x} {b:#x}\n").as_bytes());
        }
    }
}

/// `dc cvau` + `dsb ish` + `ic ivau` + `dsb ish` + `isb` over a range,
/// skipping the halves CTR_EL0.IDC/DIC say the CPU doesn't need.
///
/// # Safety
/// The range is mapped.
pub unsafe fn flush_icache_range(start: usize, len: usize) {
    let ctr: u64;
    // SAFETY: CTR_EL0 is EL0-readable on Linux.
    unsafe { core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack)) };
    let end = start + len;
    if ctr & (1 << 28) == 0 {
        let line = 4usize << ((ctr >> 16) & 0xf);
        let mut a = start & !(line - 1);
        while a < end {
            // SAFETY: clean by VA to PoU on a mapped address.
            unsafe { core::arch::asm!("dc cvau, {}", in(reg) a, options(nostack)) };
            a += line;
        }
    }
    // SAFETY: barrier only.
    unsafe { core::arch::asm!("dsb ish", options(nostack)) };
    if ctr & (1 << 29) == 0 {
        let line = 4usize << (ctr & 0xf);
        let mut a = start & !(line - 1);
        while a < end {
            // SAFETY: invalidate I-cache by VA on a mapped address.
            unsafe { core::arch::asm!("ic ivau, {}", in(reg) a, options(nostack)) };
            a += line;
        }
        // SAFETY: barrier only.
        unsafe { core::arch::asm!("dsb ish", options(nostack)) };
    }
    // SAFETY: barrier only.
    unsafe { core::arch::asm!("isb", options(nostack)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_lines() {
        assert_eq!(
            parse_maps_line("7f12a000-7f12b000 r-xp 00000000 00:00 0  [vdso]"),
            Some((0x7f12a000, 0x7f12b000, Prot::ReadExec))
        );
        assert_eq!(
            parse_maps_line("1000-2000 ---p 0 0:0 0"),
            Some((0x1000, 0x2000, Prot::None))
        );
        assert_eq!(parse_maps_line("garbage"), None);
    }

    #[test]
    fn guest_exec_overlays_the_host_view() {
        use crate::abi::flags::mmap::{PROT_EXEC as X, PROT_READ as R, PROT_WRITE as W};
        let h = (0x1000, 0x9000, Prot::Read);
        assert_eq!(overlay_guest_exec(h, None), h, "not guest memory");
        assert_eq!(
            overlay_guest_exec(h, Some((0x2000, 0x3000, R | X))),
            (0x2000, 0x3000, Prot::ReadExec)
        );
        // An SMC hold (host r--) on guest rwx code still reads as code.
        assert_eq!(
            overlay_guest_exec(h, Some((0, 0x10000, R | W | X))).2,
            Prot::ReadExec
        );
        let rw = (0x1000, 0x2000, Prot::ReadWrite);
        assert_eq!(
            overlay_guest_exec(rw, Some((0x1000, 0x2000, R | W | X))).2,
            Prot::ReadWriteExec
        );
        assert_eq!(
            overlay_guest_exec(rw, Some((0x1000, 0x2000, R | W))).2,
            Prot::ReadWrite
        );
        // Host `x` on guest memory without guest `x` is not the guest's.
        let rx = (0x1000, 0x2000, Prot::ReadExec);
        assert_eq!(
            overlay_guest_exec(rx, Some((0x1000, 0x2000, R))).2,
            Prot::Read
        );
        let none = (0x1000, 0x2000, Prot::None);
        assert_eq!(
            overlay_guest_exec(none, Some((0x1000, 0x2000, X))).2,
            Prot::None
        );
    }

    /// A guest `r-x` file page is mapped without host `PROT_EXEC` (Android
    /// refuses it) yet `query` reports `ReadExec`, so warm `.armorcache`
    /// loads still trust it; SMC holds keep the host free of `x` too.
    #[test]
    fn guest_code_reads_as_read_exec_without_host_exec() {
        use crate::abi::flags::mmap::{PROT_EXEC as X, PROT_READ as R, PROT_WRITE as W, host_prot};
        use crate::maps::{Mapping, Name};
        let h = LinuxHost::new();
        let path = std::env::temp_dir().join(format!("armor-host-test-{}", std::process::id()));
        std::fs::write(&path, vec![0xc3u8; 3 * 4096]).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        // SAFETY: a fresh private file mapping we unmap at the end.
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                3 * 4096,
                host_prot(R | X) as i32,
                libc::MAP_PRIVATE,
                std::os::fd::AsRawFd::as_raw_fd(&f),
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        let a = p as u64;
        {
            let mut g = GUEST_MAPS.write().unwrap();
            g.map(Mapping::anon(
                a,
                a + 4096,
                R | X,
                Name::File("/lib/x.so".into()),
            ));
            g.map(Mapping::anon(a + 4096, a + 8192, R, Name::Anon));
            g.map(Mapping::anon(a + 8192, a + 12288, R | W | X, Name::Anon));
        }
        let rwx = host_prot(R | W | X) as i32;
        // SAFETY: page 3 of our own mapping.
        let r = unsafe { libc::mprotect((a + 8192) as *mut libc::c_void, 4096, rwx) };
        assert_eq!(r, 0);
        invalidate_host_maps();
        let host_line = std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .lines()
            .filter_map(parse_maps_line)
            .find(|l| l.0 <= a && a < l.1)
            .unwrap();
        assert_eq!(host_line.2, Prot::Read, "no host PROT_EXEC on guest code");
        let m = h.query(a).unwrap();
        assert_eq!((m.base, m.len, m.prot), (a, 4096, Prot::ReadExec));
        assert_eq!(h.query(a + 4096).unwrap().prot, Prot::Read);
        assert_eq!(h.query(a + 8192).unwrap().prot, Prot::ReadWriteExec);
        // The SMC hold: read-only on the host, still code to the runtime.
        assert_eq!(h.protect(a + 8192, 4096, Prot::ReadExec), Ok(Prot::None));
        assert_eq!(h.query(a + 8192).unwrap().prot, Prot::ReadExec);
        invalidate_host_maps();
        assert_eq!(h.query(a + 8192).unwrap().prot, Prot::ReadExec);
        assert_eq!(
            h.protect(a + 8192, 4096, Prot::ReadWriteExec),
            Ok(Prot::None)
        );
        assert_eq!(h.query(a + 8192).unwrap().prot, Prot::ReadWriteExec);
        GUEST_MAPS.write().unwrap().unmap(a, a + 3 * 4096);
        // SAFETY: our mapping.
        unsafe { libc::munmap(p, 3 * 4096) };
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn host_basics() {
        let h = LinuxHost::new();
        assert_eq!(h.page_size(), 4096);
        let a = h.alloc(4096, Prot::ReadWrite).unwrap();
        let m = h.query(a as u64).unwrap();
        assert_eq!(m.prot, Prot::ReadWrite);
        assert_eq!(h.protect(a as u64, 4096, Prot::Read), Ok(Prot::None));
        assert_eq!(h.query(a as u64).unwrap().prot, Prot::Read);
        assert!(h.now_ns() > 0);
    }
}
