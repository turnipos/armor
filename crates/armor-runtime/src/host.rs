//! The boundary between the runtime and the OS (spec §6.1). `WineHost`
//! (armor-arm64ec) and `MacHost` (verify/armor-exec) implement it; the
//! runtime never calls the OS any other way.

use armor_core::state::CpuState;

/// CPU features the translator and runtime care about (spec §6.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFeatures {
    pub lse: bool,
    pub lse2: bool,
    pub lrcpc: bool,
    pub lrcpc2: bool,
    pub lrcpc3: bool,
    pub flagm: bool,
    pub flagm2: bool,
    pub afp: bool,
    /// FEAT_RPRES (`armor_core::Features::rpres`).
    pub rpres: bool,
    pub aes: bool,
    pub pmull: bool,
    pub sha: bool,
    /// FEAT_FRINTTS (`frint32*`/`frint64*`, Armv8.5): `armor-core` lowers
    /// `cvt*2si` saturation with them unconditionally.
    pub frintts: bool,
    /// Host hardware TSO mode (`PR_SET_MEM_MODEL_TSO` / Apple Silicon TSO)
    /// probed and enabled for this process.
    pub hw_tso: bool,
    pub page_size: usize,
}

impl HostFeatures {
    /// Armor's baseline: LSE + LSE2 + LRCPC2 + FlagM + FRINTTS. Below it,
    /// Wine runs FEX (§6.2).
    pub fn meets_baseline(&self) -> bool {
        self.lse && self.lse2 && self.lrcpc2 && self.flagm && self.frintts
    }

    /// Features in the form `armor-core` lowering expects (`Options.features`).
    pub fn to_core(&self) -> armor_core::Features {
        armor_core::Features {
            lse: self.lse,
            lse2: self.lse2,
            lrcpc: self.lrcpc,
            lrcpc2: self.lrcpc2,
            lrcpc3: self.lrcpc3,
            flagm: self.flagm,
            flagm2: self.flagm2,
            afp: self.afp,
            rpres: self.rpres,
            aes: self.aes,
            pmull: self.pmull,
            sha: self.sha,
        }
    }
}

/// How the flusher and the entry glue order their Dekker pair (spec §3.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierMode {
    /// `membarrier(PRIVATE_EXPEDITED)` on the flusher side only.
    Membarrier,
    /// `dmb ish` on both sides.
    Fence,
}

/// Page protection, as the runtime needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prot {
    None,
    Read,
    ReadWrite,
    ReadExec,
    ReadWriteExec,
}

/// One `query` answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemInfo {
    pub base: u64,
    pub len: u64,
    pub prot: Prot,
    pub committed: bool,
}

/// A host call failed (OS status or errno).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostError(pub i64);

/// Code-cache memory. `write` is where the runtime writes the bytes that
/// execute at `exec` (the same address when the host has one RWX view).
#[derive(Clone, Copy, Debug)]
pub struct CodeMem {
    pub exec: *mut u8,
    pub write: *mut u8,
    pub len: usize,
}

// SAFETY: plain addresses of a mapping the host keeps for its lifetime.
unsafe impl Send for CodeMem {}
// SAFETY: as above; writers coordinate through the cache's CodeLock.
unsafe impl Sync for CodeMem {}

/// Owned or OS-mapped read-only byte buffer for `.armorcache` files (`Host::cache_map`).
///
/// Zero-copy `Mapped` views avoid copying multi-megabyte cache files into
/// anonymous heap RAM and let demand-loaded `Lazy` regions stay page-backed.
pub struct CacheBuf {
    inner: CacheBufInner,
}

enum CacheBufInner {
    Owned(alloc::vec::Vec<u8>),
    Mapped {
        ptr: *const u8,
        len: usize,
        unmap: unsafe fn(*const u8, usize),
    },
}

// SAFETY: `ptr..ptr+len` is an immutable read-only OS view unmapped exclusively in `Drop`.
unsafe impl Send for CacheBuf {}
// SAFETY: as above; readers only share `&[u8]` references to immutable pages.
unsafe impl Sync for CacheBuf {}

impl CacheBuf {
    /// Wrap an owned heap byte buffer.
    pub fn from_vec(v: alloc::vec::Vec<u8>) -> Self {
        CacheBuf {
            inner: CacheBufInner::Owned(v),
        }
    }

    /// Wrap an immutable read-only OS file mapping of `len` bytes at `ptr`.
    ///
    /// # Safety
    /// `ptr..ptr+len` must remain readable and unchanged until `unmap(ptr, len)` is
    /// called in `Drop`, and `unmap` must safely release the OS mapping.
    pub unsafe fn from_mapped(
        ptr: *const u8,
        len: usize,
        unmap: unsafe fn(*const u8, usize),
    ) -> Self {
        CacheBuf {
            inner: CacheBufInner::Mapped { ptr, len, unmap },
        }
    }

    /// True when backed by an OS read-only file mapping rather than a heap copy.
    pub fn is_mapped(&self) -> bool {
        matches!(self.inner, CacheBufInner::Mapped { .. })
    }
}

impl core::ops::Deref for CacheBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match &self.inner {
            CacheBufInner::Owned(v) => v,
            CacheBufInner::Mapped { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: constructor guarantees `ptr..ptr+len` is valid read-only memory.
                    unsafe { core::slice::from_raw_parts(*ptr, *len) }
                }
            }
        }
    }
}

impl AsRef<[u8]> for CacheBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl core::fmt::Debug for CacheBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CacheBuf")
            .field("len", &self.len())
            .field("mapped", &self.is_mapped())
            .finish()
    }
}

impl Drop for CacheBuf {
    fn drop(&mut self) {
        if let CacheBufInner::Mapped { ptr, len, unmap } = self.inner {
            // SAFETY: exclusive owner dropping the OS mapping once.
            unsafe { unmap(ptr, len) };
        }
    }
}

pub trait Host: Sync {
    fn features(&self) -> HostFeatures;
    /// Executable memory for the code cache, kept for the host's lifetime.
    fn code_mem(&self, len: usize) -> Result<CodeMem, HostError>;
    /// Copy `bytes` so they execute at `exec` (inside a `code_mem` mapping).
    /// 4-byte writes (4-byte aligned) and 8-byte writes (8-byte aligned) are
    /// single-copy-atomic release stores (`AtomicU32` / `AtomicU64`) so link
    /// and IC-literal patches race safely with concurrent execution.
    ///
    /// # Safety
    /// `exec..exec+bytes.len()` lies in this host's code memory and no thread
    /// executes those bytes while they change, except 4-byte `b`/`bl` patches
    /// and 8-byte aligned data-literal updates.
    unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]);
    /// Make written code visible to instruction fetch on every core.
    ///
    /// # Safety
    /// The range lies in this host's code memory.
    unsafe fn flush_icache(&self, exec: *const u8, len: usize);
    fn barrier_mode(&self) -> BarrierMode;
    /// Membarrier mode only: a process-wide barrier.
    fn process_barrier(&self);
    /// Fresh memory for runtime data (direct syscalls under Wine, I6/I11).
    fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError>;
    /// Release memory previously returned by [`Self::alloc`] (e.g. per-thread
    /// guard-page RAS allocations on thread detach / cache drop).
    ///
    /// # Safety
    /// `[addr, addr + len)` was returned by [`Self::alloc`] and is no longer
    /// accessed by any thread.
    unsafe fn dealloc(&self, _addr: *mut u8, _len: usize) {}
    /// Change protection; returns the old protection of the first page.
    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError>;
    fn query(&self, addr: u64) -> Option<MemInfo>;
    fn page_size(&self) -> usize;
    fn yield_now(&self);
    fn now_ns(&self) -> u64;
    fn log(&self, bytes: &[u8]);
    fn env(&self, name: &str, buf: &mut [u8]) -> Option<usize>;
    /// `(pid, image basename as one token)` for `ARMOR_STATS` lines, so a
    /// log holding several processes (Proton's `steam.exe`, the game) tells
    /// them apart. `None`: unknown.
    fn process(&self) -> Option<(u64, alloc::string::String)> {
        None
    }
    /// Run translated code: call the enter glue with `state` (C ABI) and
    /// return when it exits.
    ///
    /// # Safety
    /// `glue` is the runtime's enter glue and `state` a registered thread's state.
    unsafe fn enter(&self, glue: u64, state: *mut CpuState) {
        // SAFETY: the enter glue follows the C ABI: state in x0, every
        // callee-saved register preserved (see `crate::glue`).
        unsafe {
            let f: extern "C" fn(*mut CpuState) = core::mem::transmute(glue as usize);
            f(state);
        }
    }
    /// Release the physical backing pages of a retired code arena (`exec..exec+len`)
    /// after every thread has acked its flush (`madvise(MADV_DONTNEED)` on Linux).
    /// The virtual mapping stays valid; future writes re-fault zero pages.
    ///
    /// # Safety
    /// No thread executes from or reads `[exec, exec + len)`.
    unsafe fn discard_code(&self, exec: *const u8, len: usize) {
        let _ = (exec, len);
    }

    /// Lazily advise transparent huge pages (`MADV_HUGEPAGE`) on a 2 MiB-aligned
    /// band `[exec, exec + len)` of a code arena once the arena has grown past
    /// 2 MiB. Advice-only; tiny helper processes never trigger THP.
    fn advise_huge_code(&self, exec: *const u8, len: usize) {
        let _ = (exec, len);
    }

    /// Reclaim clean page-cache / resident pages of a read-only file-backed
    /// `.armorcache` mapping (`CacheBuf::is_mapped()`) via `MADV_PAGEOUT`
    /// (falling back to `MADV_DONTNEED`). Advice-only: the mapping stays valid
    /// and subsequent demand reads transparently fault pages back from disk.
    fn advise_cold_cache(&self, ptr: *const u8, len: usize) {
        let _ = (ptr, len);
    }

    /// `rip` is host-native code the guest calls or returns into (Wine's EC
    /// code bitmap); the dispatcher stops with [`crate::Stop::Native`].
    fn is_native(&self, rip: u64) -> bool {
        let _ = rip;
        false
    }
    /// Debug tracing at dispatch points (compile, enter, exit); off by default.
    fn trace(&self, what: &'static str, a: u64, b: u64) {
        let _ = (what, a, b);
    }
    /// A suspend request (the doorbell) reached a guest boundary; `state`
    /// holds exact guest state. Wine packs it and parks the thread (§5.5).
    fn doorbell(&self, state: &mut CpuState) {
        let _ = state;
    }
    /// Before a compile, with no Armor lock held: apply memory changes other
    /// processes and the host's own syscalls queued for this process (Wine's
    /// cross-process work list, §4.4).
    fn drain(&self) {}
    /// Pointer to an atomic `u32` that is non-zero when cross-process work is
    /// queued (Wine's `xpwl->work_list`, polled at region back-edges, §4.4).
    fn xpwl_word(&self) -> Option<*const core::sync::atomic::AtomicU32> {
        None
    }
    /// Whether this host ever uses a cross-process work list (`xpwl_word`).
    /// Defaults to `true` (Wine initializes the list after `ProcessInit`); hosts
    /// without cross-process work lists (such as `armor-linux`) return `false` so
    /// region `poll_entry` skips the dead 3-instruction `W_XPWL` check.
    fn has_xpwl(&self) -> bool {
        true
    }
    /// Fast direct read of guest bytes on Checked pages (§4.1), avoiding a
    /// `VirtualQuery` syscall when the host shares the guest address space and
    /// the caller holds `PageLock` confirming every page in `[addr, addr+len)`
    /// is Checked with no protect/free in flight. Returns `false` to fall back
    /// to `fetch`.
    ///
    /// # Safety
    /// Caller holds `PageLock` and verified every page in `[addr, addr + dst.len())`
    /// is Checked (committed, readable, executable, non-guard) with no pending
    /// protect or free notification.
    unsafe fn read_checked(&self, addr: u64, dst: &mut [u8]) -> bool {
        let _ = (addr, dst);
        false
    }
    /// Read immutable guest bytes at `host_addr` for static RO jump-table
    /// lowering (`B1a`), after `Cache::compile` has verified every page in
    /// `[host_addr, host_addr + dst.len())` is in `PolicyHints::readonly_ranges`,
    /// committed, readable, non-guard, and (under SMC) non-writable. Defaults
    /// to `false` so synthetic/mock hosts never dereference fake addresses.
    fn read_readonly(&self, host_addr: u64, dst: &mut [u8]) -> bool {
        let _ = (host_addr, dst);
        false
    }
    /// Read a persistent `.armorcache` file named `name` (plain ASCII filename)
    /// into a byte buffer, refusing files larger than `max_bytes`. Returns
    /// `None` when disk caching is disabled, the file is absent, or I/O fails.
    fn cache_read(&self, name: &str, max_bytes: usize) -> Option<alloc::vec::Vec<u8>> {
        let _ = (name, max_bytes);
        None
    }
    /// Zero-copy read-only mapping of a persistent `.armorcache` file named
    /// `name`, refusing files larger than `max_bytes`. Defaults to
    /// [`Self::cache_read`] wrapped in [`CacheBuf::from_vec`].
    fn cache_map(&self, name: &str, max_bytes: usize) -> Option<CacheBuf> {
        self.cache_read(name, max_bytes).map(CacheBuf::from_vec)
    }
    /// Atomically persist `data` to a `.armorcache` file named `name` (write
    /// sibling temp file, then rename over `name`). Best-effort; returns `true`
    /// on success.
    fn cache_write_atomic(&self, name: &str, data: &[u8]) -> bool {
        let _ = (name, data);
        false
    }
    /// Append `data` to the existing `.armorcache` file `name` if it is
    /// exactly `expected_len` bytes long (else another writer replaced or cut
    /// it: leave it alone). A torn append is harmless: the file's segments
    /// validate one by one and the cut one ends it. Returns `true` on success;
    /// `false` makes the caller rewrite the file whole.
    fn cache_append(&self, name: &str, expected_len: usize, data: &[u8]) -> bool {
        let _ = (name, expected_len, data);
        false
    }
    /// Current OS thread count of this process (`None` = unknown, fail-closed
    /// to multi-thread TSO). Used by `ST-TSO` so multi-threaded processes
    /// start directly in MT mode without compiling/flushing ST blocks.
    fn os_thread_count(&self) -> Option<usize> {
        None
    }
    /// Enable hardware TSO on the calling thread (`Cache::attach` when
    /// `hw_tso` is enabled). Returns `true` when hardware TSO is active.
    fn enable_thread_hw_tso(&self) -> bool {
        false
    }
    /// Lazily resolve whole-function PE `.pdata` stack-escape proof ranges for
    /// the function containing `pc`. Returns `(frame_ranges, frame_derived_ranges)`
    /// (sorted, non-overlapping) when available. Only called on cold compiles
    /// under `Policy::Proven` when `Config::pdata_hints` is enabled.
    fn pdata_hints(
        &self,
        _pc: u64,
    ) -> Option<(
        alloc::vec::Vec<armor_core::policy::AddrRange>,
        alloc::vec::Vec<armor_core::policy::AddrRange>,
    )> {
        None
    }
}

/// Parse Linux `/proc/self/stat` field 20 (`num_threads`, index 17 after the
/// last `") "`) without allocating. Returns `None` on malformed input (fail-closed).
pub fn parse_proc_stat_threads(buf: &[u8]) -> Option<usize> {
    let close = buf.iter().rposition(|&b| b == b')')?;
    let rest = buf.get(close + 2..)?;
    if buf.get(close + 1) != Some(&b' ') {
        return None;
    }
    let field = rest.split(|&b| b == b' ').nth(17)?;
    if field.is_empty() {
        return None;
    }
    let mut n = 0usize;
    for &b in field {
        if !b.is_ascii_digit() {
            return None;
        }
        n = n.checked_mul(10)?.checked_add(usize::from(b - b'0'))?;
    }
    (n > 0).then_some(n)
}

/// A process image path (UTF-16, `\` or `/` separated) as one
/// `key=value` token: the basename, at most 64 characters, spaces and `=`
/// as `_`, anything else outside printable ASCII as `?`.
pub fn image_token(path: &[u16]) -> alloc::string::String {
    let sep = |c: &u16| *c == u16::from(b'\\') || *c == u16::from(b'/');
    let start = path.iter().rposition(sep).map_or(0, |i| i + 1);
    path[start..]
        .iter()
        .take(64)
        .map(|&c| match c {
            0x20 | 0x3d => '_',
            0x21..=0x7e => char::from(c as u8),
            _ => '?',
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{HostFeatures, image_token};
    use alloc::vec::Vec;

    #[test]
    fn baseline_needs_frintts() {
        let all = HostFeatures {
            lse: true,
            lse2: true,
            lrcpc2: true,
            flagm: true,
            frintts: true,
            ..HostFeatures::default()
        };
        assert!(all.meets_baseline());
        for drop in 0..5 {
            let mut f = all;
            *[
                &mut f.lse,
                &mut f.lse2,
                &mut f.lrcpc2,
                &mut f.flagm,
                &mut f.frintts,
            ][drop] = false;
            assert!(!f.meets_baseline(), "baseline without feature {drop}");
        }
    }

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn image_token_is_one_ascii_basename() {
        assert_eq!(image_token(&w(r"C:\Games\BO2\t6zm.exe")), "t6zm.exe");
        assert_eq!(
            image_token(&w(r"Z:\home\deck\Stardew Valley.exe")),
            "Stardew_Valley.exe"
        );
        assert_eq!(image_token(&w("/usr/bin/a=b")), "a_b");
        assert_eq!(image_token(&w(r"C:\x\Ünï.exe")), "?n?.exe");
        assert_eq!(image_token(&w("steam.exe")), "steam.exe");
        assert_eq!(image_token(&w(r"C:\dir\")), "");
        assert_eq!(image_token(&w(&"a".repeat(100))).len(), 64);
    }

    #[test]
    fn parses_proc_stat_thread_count() {
        let one = b"1234 (my (game) bin) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 1 0 99\n";
        assert_eq!(super::parse_proc_stat_threads(one), Some(1));
        let many = b"1234 (wine) R 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 12 0 99\n";
        assert_eq!(super::parse_proc_stat_threads(many), Some(12));
        assert_eq!(super::parse_proc_stat_threads(b"1234 (bad) S 1 2"), None);
        assert_eq!(super::parse_proc_stat_threads(b""), None);
    }
}
