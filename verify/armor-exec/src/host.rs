//! The macOS host: dual-mapped code memory (one RW view for the runtime's
//! writes, one RX view that runs), so no thread ever toggles W^X; Fence
//! barrier mode; fixed-address guest mappings.

use armor_runtime::{BarrierMode, CodeMem, Host, HostError, HostFeatures, MemInfo, Prot};
use libc::{c_void, munmap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

unsafe extern "C" {
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
    fn mach_vm_allocate(task: u32, addr: *mut u64, size: u64, flags: i32) -> i32;
    fn mach_vm_deallocate(task: u32, addr: u64, size: u64) -> i32;
    fn mach_vm_remap(
        target: u32,
        addr: *mut u64,
        size: u64,
        mask: u64,
        flags: i32,
        src_task: u32,
        src: u64,
        copy: i32,
        cur: *mut i32,
        max: *mut i32,
        inherit: u32,
    ) -> i32;
    fn mach_vm_protect(task: u32, addr: u64, size: u64, set_max: i32, prot: i32) -> i32;
    fn mach_vm_region(
        task: u32,
        addr: *mut u64,
        size: *mut u64,
        flavor: i32,
        info: *mut i32,
        count: *mut u32,
        object: *mut u32,
    ) -> i32;
    static mach_task_self_: u32;
}

const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_ANYWHERE: i32 = 1;
const VM_PROT_READ: i32 = 1;
const VM_PROT_EXECUTE: i32 = 4;
const VM_INHERIT_NONE: u32 = 2;

fn sysctl_bool(name: &str) -> bool {
    let c = std::ffi::CString::new(name).unwrap_or_default();
    let mut v: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: reads one int into `v`.
    let r = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&mut v as *mut i32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    r == 0 && v != 0
}

fn sysctl_set_tso_enable() -> bool {
    let c = std::ffi::CString::new("kern.tso_enable").unwrap_or_default();
    let one: i32 = 1;
    let mut old: i32 = 0;
    let mut old_len = std::mem::size_of::<i32>();
    // SAFETY: attempts to enable per-thread Apple Silicon TSO (succeeds only on
    // kernels exposing `kern.tso_enable`; returns ENOENT cleanly on stock macOS).
    let r = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&mut old as *mut i32).cast(),
            &mut old_len,
            (&one as *const i32).cast::<c_void>() as *mut c_void,
            std::mem::size_of::<i32>(),
        )
    };
    if r != 0 {
        return false;
    }
    sysctl_bool("kern.tso_enable")
}

/// One code mapping, both views.
#[derive(Debug)]
struct Dual {
    rw: u64,
    rx: u64,
    len: u64,
}

/// Called at each served doorbell with the exact guest state (tests check it).
pub type DoorbellHook = Box<dyn Fn(&mut armor_core::state::CpuState) + Send + Sync>;
/// Called when a thread's poll sees a non-zero `xpwl` word (tests check it).
pub type DrainHook = Box<dyn Fn() + Send + Sync>;

/// Test handle for patching dual-mapped code memory owned by a [`MacHost`].
#[derive(Clone, Debug)]
pub struct CodePatcher(Arc<std::sync::Mutex<Vec<Dual>>>);

impl CodePatcher {
    /// Write `bytes` to the RW alias of `exec` and invalidate the RX I-cache.
    ///
    /// # Safety
    /// `exec..exec + bytes.len()` must lie inside a live code mapping owned by the host.
    pub unsafe fn write_and_flush(&self, exec: u64, bytes: &[u8]) {
        let w = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|d| exec >= d.rx && exec < d.rx + d.len)
            .map(|d| d.rw + (exec - d.rx))
            .unwrap_or_else(|| panic!("write_and_flush outside code memory: {exec:#x}"));
        if bytes.len() == 4 {
            let v = u32::from_le_bytes(bytes.try_into().unwrap_or([0; 4]));
            // SAFETY: caller guarantees `w` is a 4-byte aligned live RW alias inside our mapping.
            unsafe { (*(w as *const AtomicU32)).store(v, Ordering::Release) };
        } else if bytes.len() == 8 && w.is_multiple_of(8) {
            let v = u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]));
            // SAFETY: caller guarantees `w` is an 8-byte aligned live RW alias inside our mapping.
            unsafe { (*(w as *const AtomicU64)).store(v, Ordering::Release) };
        } else {
            // SAFETY: caller guarantees the range lies inside one live RW code mapping.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), w as *mut u8, bytes.len()) };
        }
        // SAFETY: `exec..exec + bytes.len()` is a live RX mapping owned by this host.
        unsafe { sys_icache_invalidate(exec as *mut c_void, bytes.len()) };
    }
}

/// The dev host. Every hook a test wants to observe is a public field.
#[derive(Default)]
pub struct MacHost {
    maps: Arc<std::sync::Mutex<Vec<Dual>>>,
    /// Override `FEAT_AFP` (`None` queries the host). When `Some(false)`,
    /// `Cache::new` builds non-AFP glue (`glue::build_for(false)`), omitting
    /// `FIZ`/`AH`/`NEP` from `FPCR` so non-AFP codegen runs without AFP active.
    afp: Option<bool>,
    /// Doorbells served (suspend points reached).
    pub doorbells: AtomicU64,
    /// Fence mode is the only mode on macOS (no membarrier).
    pub process_barriers: AtomicU64,
    /// Number of `advise_cold_cache` calls observed (for cache RSS tests).
    pub cold_cache_advises: AtomicU64,
    /// Number of `advise_huge_code` calls observed (for lazy THP tests).
    pub huge_code_advises: AtomicU64,
    pub on_doorbell: Option<DoorbellHook>,
    pub xpwl: Option<Arc<AtomicU32>>,
    pub on_drain: Option<DrainHook>,
    /// Optional directory for persistent `.armorcache` disk code caching.
    pub cache_dir: Option<std::path::PathBuf>,
    /// Simulated OS thread count for deterministic `ST-TSO` tests (`None` by
    /// default so parallel `cargo test` runners fail closed to MT).
    pub os_threads: Option<Arc<std::sync::atomic::AtomicUsize>>,
    /// Opt-in Apple Silicon hardware TSO probe (`false` by default so
    /// `verify/litmus` negative controls stay weakly ordered).
    pub enable_hw_tso: bool,
    /// Optional `[lo, hi)` guest range reported as host-native (`Host::is_native`),
    /// modeling ARM64EC native pages inside hybrid PE `.text` sections.
    pub native_range: Option<(u64, u64)>,
    /// Opt-in direct Checked-page reads (`Host::read_checked`), matching
    /// production hosts (`Wow64Host`, `Arm64EcHost`, `LinuxHost`) to exercise
    /// whole-page CRC-32C demotion checks.
    pub enable_read_checked: bool,
}

impl std::fmt::Debug for MacHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacHost")
            .field("doorbells", &self.doorbells)
            .finish()
    }
}

impl MacHost {
    pub fn new() -> MacHost {
        MacHost::default()
    }

    /// Host reporting a fixed `FEAT_AFP` value (to exercise non-AFP codegen
    /// and `glue::build_for(false)` on an AFP host).
    pub fn with_afp(afp: bool) -> MacHost {
        let mut h = MacHost::default();
        h.afp = Some(afp);
        h
    }

    /// Host backed by a persistent `.armorcache` directory on disk.
    pub fn with_cache_dir(dir: impl Into<std::path::PathBuf>) -> MacHost {
        let mut h = MacHost::default();
        h.cache_dir = Some(dir.into());
        h
    }

    /// Host probing Apple Silicon hardware TSO (`kern.tso_enable`).
    pub fn with_hw_tso() -> MacHost {
        let mut h = MacHost::default();
        h.enable_hw_tso = true;
        h
    }

    /// Host with an injectable OS thread count for deterministic `ST-TSO` tests.
    pub fn with_os_threads(n: Arc<std::sync::atomic::AtomicUsize>) -> MacHost {
        let mut h = MacHost::default();
        h.os_threads = Some(n);
        h
    }

    /// Host with direct Checked-page reads (`Host::read_checked`) enabled.
    pub fn with_read_checked() -> MacHost {
        let mut h = MacHost::default();
        h.enable_read_checked = true;
        h
    }

    pub fn patcher(&self) -> CodePatcher {
        CodePatcher(Arc::clone(&self.maps))
    }

    fn rw_of(&self, exec: u64) -> Option<u64> {
        let m = self.maps.lock().unwrap_or_else(|e| e.into_inner());
        m.iter()
            .find(|d| exec >= d.rx && exec < d.rx + d.len)
            .map(|d| d.rw + (exec - d.rx))
    }
}

impl Drop for MacHost {
    fn drop(&mut self) {
        let m = self.maps.lock().unwrap_or_else(|e| e.into_inner());
        for d in m.iter() {
            // SAFETY: we own both views; nothing runs from them any more.
            unsafe {
                mach_vm_deallocate(mach_task_self_, d.rx, d.len);
                mach_vm_deallocate(mach_task_self_, d.rw, d.len);
            }
        }
    }
}

impl Host for MacHost {
    fn features(&self) -> HostFeatures {
        HostFeatures {
            lse: sysctl_bool("hw.optional.arm.FEAT_LSE"),
            lse2: sysctl_bool("hw.optional.arm.FEAT_LSE2"),
            lrcpc: sysctl_bool("hw.optional.arm.FEAT_LRCPC"),
            lrcpc2: sysctl_bool("hw.optional.arm.FEAT_LRCPC2"),
            lrcpc3: sysctl_bool("hw.optional.arm.FEAT_LRCPC3"),
            flagm: sysctl_bool("hw.optional.arm.FEAT_FlagM"),
            flagm2: sysctl_bool("hw.optional.arm.FEAT_FlagM2"),
            afp: self
                .afp
                .unwrap_or_else(|| sysctl_bool("hw.optional.arm.FEAT_AFP")),
            rpres: sysctl_bool("hw.optional.arm.FEAT_RPRES"),
            aes: sysctl_bool("hw.optional.arm.FEAT_AES"),
            pmull: sysctl_bool("hw.optional.arm.FEAT_PMULL"),
            sha: sysctl_bool("hw.optional.arm.FEAT_SHA1")
                && sysctl_bool("hw.optional.arm.FEAT_SHA256"),
            frintts: sysctl_bool("hw.optional.arm.FEAT_FRINTTS"),
            hw_tso: self.enable_hw_tso && sysctl_set_tso_enable(),
            page_size: self.page_size(),
        }
    }

    fn os_thread_count(&self) -> Option<usize> {
        self.os_threads.as_ref().map(|n| n.load(Ordering::Acquire))
    }

    fn enable_thread_hw_tso(&self) -> bool {
        self.enable_hw_tso && sysctl_set_tso_enable()
    }

    fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
        armor_runtime::sync::set_yield_hook(std::thread::yield_now);
        let len = len.div_ceil(16 << 10) as u64 * (16 << 10);
        let mut rw = 0u64;
        let mut rx = 0u64;
        let (mut cur, mut max) = (0i32, 0i32);
        // SAFETY: fresh anonymous memory, then a second view of it; macOS
        // lets a non-hardened process map that view RX (no MAP_JIT needed).
        unsafe {
            let kr = mach_vm_allocate(mach_task_self_, &mut rw, len, VM_FLAGS_ANYWHERE);
            if kr != 0 {
                return Err(HostError(kr as i64));
            }
            let kr = mach_vm_remap(
                mach_task_self_,
                &mut rx,
                len,
                0,
                VM_FLAGS_ANYWHERE,
                mach_task_self_,
                rw,
                0,
                &mut cur,
                &mut max,
                VM_INHERIT_NONE,
            );
            if kr != 0 {
                mach_vm_deallocate(mach_task_self_, rw, len);
                return Err(HostError(kr as i64));
            }
            let kr = mach_vm_protect(mach_task_self_, rx, len, 0, VM_PROT_READ | VM_PROT_EXECUTE);
            if kr != 0 {
                return Err(HostError(kr as i64));
            }
        }
        self.maps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Dual { rw, rx, len });
        Ok(CodeMem {
            exec: rx as *mut u8,
            write: rw as *mut u8,
            len: len as usize,
        })
    }

    unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
        let Some(w) = self.rw_of(exec as u64) else {
            panic!("write_code outside code memory: {exec:?}");
        };
        if bytes.len() == 4 {
            // Link patches race with execution: one single-copy-atomic store.
            let v = u32::from_le_bytes(bytes.try_into().unwrap_or([0; 4]));
            // SAFETY: 4-byte aligned word inside our RW view.
            unsafe { (*(w as *const std::sync::atomic::AtomicU32)).store(v, Ordering::Release) };
        } else if bytes.len() == 8 && w.is_multiple_of(8) {
            // IC literal patches race with execution: one single-copy-atomic store.
            let v = u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]));
            // SAFETY: 8-byte aligned doubleword inside our RW view.
            unsafe { (*(w as *const std::sync::atomic::AtomicU64)).store(v, Ordering::Release) };
        } else {
            // SAFETY: the caller keeps the range inside one mapping.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), w as *mut u8, bytes.len()) };
        }
    }

    unsafe fn flush_icache(&self, exec: *const u8, len: usize) {
        // SAFETY: invalidates I-cache lines for our own mapping.
        unsafe { sys_icache_invalidate(exec as *mut c_void, len) };
    }

    fn barrier_mode(&self) -> BarrierMode {
        BarrierMode::Fence
    }

    fn process_barrier(&self) {
        self.process_barriers.fetch_add(1, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    fn alloc(&self, len: usize, _prot: Prot) -> Result<*mut u8, HostError> {
        let mut a = 0u64;
        // SAFETY: fresh zeroed anonymous memory.
        let kr =
            unsafe { mach_vm_allocate(mach_task_self_, &mut a, len as u64, VM_FLAGS_ANYWHERE) };
        if kr != 0 {
            return Err(HostError(kr as i64));
        }
        Ok(a as *mut u8)
    }

    unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
        if !addr.is_null() && len != 0 {
            // SAFETY: allocated by `MacHost::alloc` via `mach_vm_allocate`.
            unsafe { mach_vm_deallocate(mach_task_self_, addr as u64, len as u64) };
        }
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
        let p = match prot {
            Prot::None => 0,
            Prot::Read => VM_PROT_READ,
            Prot::ReadWrite => VM_PROT_READ | 2,
            Prot::ReadExec => VM_PROT_READ | VM_PROT_EXECUTE,
            Prot::ReadWriteExec => 7,
        };
        // SAFETY: the caller owns the range.
        let kr = unsafe { mach_vm_protect(mach_task_self_, addr, len as u64, 0, p) };
        if kr != 0 {
            return Err(HostError(kr as i64));
        }
        Ok(Prot::ReadWrite)
    }

    fn query(&self, addr: u64) -> Option<MemInfo> {
        // VM_REGION_BASIC_INFO_64 (flavor 9): 9 ints, protection first.
        let (mut base, mut len, mut info, mut count, mut object) =
            (addr, 0u64, [0i32; 9], 9u32, 0u32);
        // SAFETY: out-pointers to locals of the sizes the flavor needs.
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &mut base,
                &mut len,
                9,
                info.as_mut_ptr(),
                &mut count,
                &mut object,
            )
        };
        if kr != 0 || base > addr {
            return None;
        }
        let prot = match info[0] & 7 {
            0 => Prot::None,
            1 => Prot::Read,
            3 => Prot::ReadWrite,
            5 => Prot::ReadExec,
            7 => Prot::ReadWriteExec,
            _ => return None,
        };
        Some(MemInfo {
            base,
            len,
            prot,
            committed: true,
        })
    }

    fn page_size(&self) -> usize {
        16 << 10
    }

    fn yield_now(&self) {
        std::thread::yield_now();
    }

    fn now_ns(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    }

    fn read_readonly(&self, host_addr: u64, dst: &mut [u8]) -> bool {
        // SAFETY: `Cache::compile` verified via `MacHost::query` (`mach_vm_region`)
        // that `[host_addr, host_addr + dst.len())` is mapped and readable.
        unsafe {
            core::ptr::copy_nonoverlapping(host_addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }

    fn log(&self, bytes: &[u8]) {
        eprint!("{}", String::from_utf8_lossy(bytes));
    }

    fn env(&self, name: &str, buf: &mut [u8]) -> Option<usize> {
        let v = std::env::var(name).ok()?;
        let n = v.len().min(buf.len());
        buf[..n].copy_from_slice(&v.as_bytes()[..n]);
        Some(v.len())
    }

    fn doorbell(&self, state: &mut armor_core::state::CpuState) {
        self.doorbells.fetch_add(1, Ordering::Relaxed);
        if let Some(h) = &self.on_doorbell {
            h(state);
        }
    }

    fn drain(&self) {
        if let Some(h) = &self.on_drain {
            h();
        }
    }

    fn xpwl_word(&self) -> Option<*const AtomicU32> {
        self.xpwl.as_ref().map(Arc::as_ptr)
    }

    fn cache_read(&self, name: &str, max_bytes: usize) -> Option<Vec<u8>> {
        let dir = self.cache_dir.as_ref()?;
        let path = dir.join(name);
        let meta = std::fs::metadata(&path).ok()?;
        if !meta.is_file() || meta.len() == 0 || meta.len() as usize > max_bytes {
            return None;
        }
        let bytes = std::fs::read(&path).ok()?;
        (bytes.len() <= max_bytes).then_some(bytes)
    }

    fn cache_map(&self, name: &str, max_bytes: usize) -> Option<armor_runtime::CacheBuf> {
        use std::os::unix::io::AsRawFd;
        unsafe fn unmap_mac_cache(ptr: *const u8, len: usize) {
            // SAFETY: `ptr..ptr+len` was returned by `libc::mmap` in `cache_map`.
            unsafe { libc::munmap(ptr.cast_mut().cast(), len) };
        }
        let dir = self.cache_dir.as_ref()?;
        let path = dir.join(name);
        let file = std::fs::File::open(&path).ok()?;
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
        // SAFETY: `ptr..ptr+len` is a valid `PROT_READ|MAP_PRIVATE` mapping released by `unmap_mac_cache`.
        Some(unsafe { armor_runtime::CacheBuf::from_mapped(ptr.cast(), len, unmap_mac_cache) })
    }

    fn cache_write_atomic(&self, name: &str, data: &[u8]) -> bool {
        static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
        let Some(dir) = self.cache_dir.as_ref() else {
            return false;
        };
        if std::fs::create_dir_all(dir).is_err() {
            return false;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("{name}.{}.{seq}.tmp", std::process::id()));
        if std::fs::write(&tmp, data).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        let dst = dir.join(name);
        if std::fs::rename(&tmp, &dst).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        true
    }

    fn is_native(&self, rip: u64) -> bool {
        self.native_range
            .is_some_and(|(lo, hi)| rip >= lo && rip < hi)
    }

    fn advise_huge_code(&self, _exec: *const u8, _len: usize) {
        self.huge_code_advises.fetch_add(1, Ordering::Relaxed);
    }

    fn advise_cold_cache(&self, ptr: *const u8, len: usize) {
        self.cold_cache_advises.fetch_add(1, Ordering::Relaxed);
        if !ptr.is_null() && len != 0 {
            // SAFETY: advice-only on a read-only file mapping owned by this process.
            unsafe { libc::madvise(ptr.cast_mut().cast(), len, libc::MADV_DONTNEED) };
        }
    }

    unsafe fn read_checked(&self, addr: u64, dst: &mut [u8]) -> bool {
        if !self.enable_read_checked {
            return false;
        }
        if dst.is_empty() {
            return true;
        }
        // SAFETY: caller holds `PageLock` and verified every page in `[addr, addr + dst.len())`
        // is Checked (committed, readable, non-guard) with no pending protect/free.
        unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len()) };
        true
    }

    fn cache_append(&self, name: &str, expected_len: usize, data: &[u8]) -> bool {
        use std::io::Write;
        let Some(dir) = self.cache_dir.as_ref() else {
            return false;
        };
        let Ok(mut f) = std::fs::OpenOptions::new()
            .append(true)
            .open(dir.join(name))
        else {
            return false;
        };
        f.metadata().is_ok_and(|m| m.len() == expected_len as u64) && f.write_all(data).is_ok()
    }
}

/// Anonymous read/write memory at a fixed guest address.
#[derive(Debug)]
pub struct Mapping {
    pub base: u64,
    pub len: usize,
}

const PAGE: usize = 16 << 10;

impl Mapping {
    /// macOS ignores mmap hints this low, and MAP_FIXED would replace an
    /// existing mapping, so allocate with `mach_vm_allocate(VM_FLAGS_FIXED)`,
    /// which fails instead when the range is in use.
    pub fn new(base: u64, len: usize) -> Result<Mapping, String> {
        let len = len.div_ceil(PAGE).max(1) * PAGE;
        let mut addr = base;
        // SAFETY: allocates fresh zeroed read/write memory or fails; never replaces.
        let kr =
            unsafe { mach_vm_allocate(mach_task_self_, &mut addr, len as u64, VM_FLAGS_FIXED) };
        if kr != 0 || addr != base {
            return Err(format!("can't map {base:#x} (kern_return {kr})"));
        }
        Ok(Mapping { base, len })
    }

    /// [`Mapping::new`], then no access: a guard every touch faults on.
    pub fn guard(base: u64, len: usize) -> Result<Mapping, String> {
        let m = Mapping::new(base, len)?;
        // SAFETY: our own fresh mapping.
        if unsafe { libc::mprotect(m.base as *mut c_void, m.len, libc::PROT_NONE) } != 0 {
            return Err(format!("can't protect {base:#x}"));
        }
        Ok(m)
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: we own `len` mapped bytes at `base`.
        unsafe { core::slice::from_raw_parts(self.base as *const u8, self.len) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` makes this the only view.
        unsafe { core::slice::from_raw_parts_mut(self.base as *mut u8, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: we own this mapping.
        unsafe { munmap(self.base as *mut c_void, self.len) };
    }
}
