//! Native aarch64 Linux executor for FEX `.asm` tests on Armor.
//!
//! Runs 64-bit (`Mode::X64`) and 32-bit (`Mode::X86`, `guest_base: 0`) FEX
//! assembly tests at their exact 1:1 virtual addresses (`0x10000`, `0xb000_0000`,
//! `0xc000_0000`, `0xd000_0000`, `0xe000_0000`, `0xe800_0000`, plus per-test
//! `MemoryRegions` and `MemoryData`).

use crate::config::{RegKey, TestConfig, TestMode};
use crate::outcome::RegDiff;
pub use crate::outcome::{FailKind, RunOutcome};
use armor_core::state::{CpuState, Reason};
use armor_core::{Features, Mode, Options};
use armor_runtime::flags::load_flags;
use armor_runtime::rt::{INEXACT_BIT, W_FAULT_ADDR, W_INEXACT};
use armor_runtime::{
    BarrierMode, Cache, CodeMem, Config, Host, HostError, HostFeatures, MemInfo, Prot, Stop,
    Thread, unaligned,
};
use std::cell::Cell;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE: usize = 4096;
const CODE_BASE: u64 = 0x0001_0000;
const SENTINEL_HLT: u64 = 0x0020_0000;
const FS_BASE: u64 = 0xb000_0000;
const FS_LEN: usize = 0x1_0000;
const STACK_BASE: u64 = 0xc000_0000;
const STACK_LEN: usize = 0x1_0000;
const BRK_BASE: u64 = 0xd000_0000;
const BRK_LEN: usize = 0x1_0000;
const SCRATCH_BASE: u64 = 0xe000_0000;
const SCRATCH_LEN: usize = 0x10_0000;
const SIB8_BASE: u64 = 0xe7ff_c000;
const SIB8_LEN: usize = 0x8000;
const HOST_STACK_LEN: usize = 0x4_0000;

/// Fuel limit per test (back-edges). Generous enough for string/loop tests,
/// low enough to catch infinite loops quickly.
const FUEL: u64 = 5_000_000;

// arm64 AT_HWCAP / AT_HWCAP2 bits.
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

/// The host has FEAT_AFP. FEX runs tests that list `AFP` in `HostFeatures`
/// only on such hosts; without it DAZ-only and FTZ-only SSE are inexact.
pub fn host_has_afp() -> bool {
    // SAFETY: getauxval only reads kernel-provided process metadata.
    unsafe { libc::getauxval(libc::AT_HWCAP2) & HWCAP2_AFP != 0 }
}

/// Minimal single-threaded Linux aarch64 `Host` for running FEX ASM tests.
#[derive(Debug)]
pub struct FexHost {
    hwcap: u64,
    hwcap2: u64,
    page: usize,
    next_high: AtomicU64,
}

impl FexHost {
    fn new() -> Self {
        // SAFETY: getauxval and sysconf only query kernel-provided process metadata.
        let (hwcap, hwcap2, page) = unsafe {
            (
                libc::getauxval(libc::AT_HWCAP),
                libc::getauxval(libc::AT_HWCAP2),
                libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize,
            )
        };
        Self {
            hwcap,
            hwcap2,
            page,
            // Place code cache / runtime allocations high in VA, far above any
            // guest MemoryRegions (max FEX region is 0x5_0000_0000..0x6_0000_0000).
            next_high: AtomicU64::new(0x0000_6000_0000_0000),
        }
    }

    fn armor_features(&self, rpres: bool) -> Features {
        let hf = self.features();
        Features {
            lse: hf.lse,
            lse2: hf.lse2,
            lrcpc: hf.lrcpc,
            lrcpc2: hf.lrcpc2,
            lrcpc3: false,
            flagm: hf.flagm,
            flagm2: hf.flagm2,
            afp: hf.afp,
            rpres: rpres && hf.afp && hf.rpres,
            aes: hf.aes,
            pmull: hf.pmull,
            sha: hf.sha,
        }
    }

    fn mmap_high(&self, len: usize, prot: i32) -> Result<*mut u8, HostError> {
        let aligned = len.div_ceil(self.page).max(1) * self.page;
        let hint = self
            .next_high
            .fetch_add((aligned as u64) + 0x10_0000, Ordering::Relaxed);
        // SAFETY: anonymous private mapping at a hint far above guest space.
        let p = unsafe {
            libc::mmap(
                hint as *mut libc::c_void,
                aligned,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::ENOMEM) as i64;
            return Err(HostError(-err));
        }
        Ok(p.cast())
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

impl Host for FexHost {
    fn features(&self) -> HostFeatures {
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
            aes: self.hwcap & HWCAP_AES != 0,
            pmull: self.hwcap & HWCAP_PMULL != 0,
            sha: (self.hwcap & HWCAP_SHA1 != 0) && (self.hwcap & HWCAP_SHA2 != 0),
            frintts: self.hwcap2 & HWCAP2_FRINT != 0,
            hw_tso: false,
            page_size: self.page,
        }
    }

    fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
        let aligned = len.div_ceil(self.page).max(1) * self.page;
        let p = self.mmap_high(
            aligned,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        )?;
        Ok(CodeMem {
            exec: p,
            write: p,
            len: aligned,
        })
    }

    unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
        let w = exec as usize;
        if bytes.len() == 4 && w.is_multiple_of(4) {
            let v = u32::from_le_bytes(bytes.try_into().unwrap_or([0; 4]));
            // SAFETY: 4-byte aligned live RWX code slot.
            unsafe { (*(w as *const std::sync::atomic::AtomicU32)).store(v, Ordering::Release) };
        } else if bytes.len() == 8 && w.is_multiple_of(8) {
            let v = u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]));
            // SAFETY: 8-byte aligned live RWX code slot.
            unsafe { (*(w as *const AtomicU64)).store(v, Ordering::Release) };
        } else {
            // SAFETY: caller guarantees range is within our live RWX code mapping.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), w as *mut u8, bytes.len()) };
        }
    }

    unsafe fn flush_icache(&self, exec: *const u8, len: usize) {
        // SAFETY: caller guarantees the range is mapped.
        unsafe { flush_icache_range(exec as usize, len) };
    }

    fn barrier_mode(&self) -> BarrierMode {
        BarrierMode::Fence
    }

    fn process_barrier(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError> {
        self.mmap_high(len, prot_bits(prot))
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
        let start = addr & !(self.page as u64 - 1);
        let end = (addr + len as u64).div_ceil(self.page as u64) * self.page as u64;
        // SAFETY: caller owns the guest code page being protected for SMC.
        let r = unsafe {
            libc::mprotect(
                start as *mut libc::c_void,
                (end - start) as usize,
                prot_bits(prot),
            )
        };
        if r != 0 {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EACCES) as i64;
            return Err(HostError(-err));
        }
        Ok(Prot::ReadWriteExec)
    }

    fn query(&self, addr: u64) -> Option<MemInfo> {
        // Look up the active test's mapped ranges first (O(n) over ~7 entries).
        let found = GUEST_RANGES.with(|r| {
            let ptr = r.get();
            if ptr.is_null() {
                return None;
            }
            // SAFETY: `GUEST_RANGES` points to the live slice on the runner stack.
            let slice = unsafe { &*ptr };
            slice
                .iter()
                .find(|m| addr >= m.base && addr < m.base + m.len)
                .map(|m| MemInfo {
                    base: m.base,
                    len: m.len,
                    prot: if m.exec {
                        Prot::ReadWriteExec
                    } else {
                        Prot::ReadWrite
                    },
                    committed: true,
                })
        });
        if found.is_some() {
            return found;
        }
        query_proc_maps(addr)
    }

    fn page_size(&self) -> usize {
        self.page
    }

    fn yield_now(&self) {
        std::thread::yield_now();
    }

    fn now_ns(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    }

    fn log(&self, _bytes: &[u8]) {}

    fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
        None
    }

    fn doorbell(&self, _state: &mut CpuState) {}
}

fn query_proc_maps(addr: u64) -> Option<MemInfo> {
    let text = std::fs::read_to_string("/proc/self/maps").ok()?;
    for line in text.lines() {
        let mut f = line.split_whitespace();
        let (lo_s, hi_s) = f.next()?.split_once('-')?;
        let lo = u64::from_str_radix(lo_s, 16).ok()?;
        let hi = u64::from_str_radix(hi_s, 16).ok()?;
        if addr < lo || addr >= hi {
            continue;
        }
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
        return Some(MemInfo {
            base: lo,
            len: hi - lo,
            prot,
            committed: true,
        });
    }
    None
}

/// # Safety
/// The range `[start, start + len)` must be mapped.
unsafe fn flush_icache_range(start: usize, len: usize) {
    let ctr: u64;
    // SAFETY: CTR_EL0 is readable from EL0 on Linux arm64.
    unsafe { core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack)) };
    let end = start + len;
    if ctr & (1 << 28) == 0 {
        let line = 4usize << ((ctr >> 16) & 0xf);
        let mut a = start & !(line - 1);
        while a < end {
            // SAFETY: `a` lies inside the mapped range.
            unsafe { core::arch::asm!("dc cvau, {}", in(reg) a, options(nostack)) };
            a += line;
        }
    }
    // SAFETY: memory barrier only.
    unsafe { core::arch::asm!("dsb ish", options(nostack)) };
    if ctr & (1 << 29) == 0 {
        let line = 4usize << (ctr & 0xf);
        let mut a = start & !(line - 1);
        while a < end {
            // SAFETY: `a` lies inside the mapped range.
            unsafe { core::arch::asm!("ic ivau, {}", in(reg) a, options(nostack)) };
            a += line;
        }
        // SAFETY: memory barrier only.
        unsafe { core::arch::asm!("dsb ish", options(nostack)) };
    }
    // SAFETY: instruction synchronization barrier only.
    unsafe { core::arch::asm!("isb", options(nostack)) };
}

#[derive(Clone, Copy, Debug)]
struct GuestRange {
    base: u64,
    len: u64,
    exec: bool,
}

thread_local! {
    static ACTIVE_CACHE: Cell<*const Cache<FexHost>> = const { Cell::new(core::ptr::null()) };
    static GUEST_RANGES: Cell<*const [GuestRange]> = const { Cell::new(core::ptr::null::<[GuestRange; 0]>() as *const [GuestRange]) };
    static RETRY: Cell<bool> = const { Cell::new(false) };
    static USED_MARK_SINGLE: Cell<bool> = const { Cell::new(false) };
}

fn take_retry() -> bool {
    RETRY.with(|r| r.replace(false))
}

fn take_used_mark_single() -> bool {
    USED_MARK_SINGLE.with(|r| r.replace(false))
}

fn install_signal_handlers() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        const ALT_SIZE: usize = 64 << 10;
        // SAFETY: fresh anonymous memory for the thread's alternate signal stack.
        unsafe {
            let p = libc::mmap(
                core::ptr::null_mut(),
                ALT_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if p != libc::MAP_FAILED {
                let ss = libc::stack_t {
                    ss_sp: p,
                    ss_flags: 0,
                    ss_size: ALT_SIZE,
                };
                libc::sigaltstack(&ss, core::ptr::null_mut());
            }
            for sig in [libc::SIGSEGV, libc::SIGBUS] {
                let mut sa: libc::sigaction = core::mem::zeroed();
                sa.sa_sigaction = fault_handler as *const () as usize;
                sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut sa.sa_mask);
                libc::sigaction(sig, &sa, core::ptr::null_mut());
            }
        }
    });
}

fn in_guest_ranges(addr: u64, size: u64) -> bool {
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    GUEST_RANGES.with(|r| {
        let ptr = r.get();
        if ptr.is_null() {
            return false;
        }
        // SAFETY: points to the live guest range slice during execution.
        let slice = unsafe { &*ptr };
        slice
            .iter()
            .any(|m| addr >= m.base && end <= m.base.saturating_add(m.len))
    })
}

extern "C" fn fault_handler(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    // SAFETY: kernel passes valid siginfo and ucontext to SA_SIGINFO handlers.
    let (addr, mc) = unsafe {
        (
            (*info).si_addr() as u64,
            &mut (*(uc as *mut libc::ucontext_t)).uc_mcontext,
        )
    };
    let pc = mc.pc;
    let cache_ptr = ACTIVE_CACHE.with(Cell::get);
    // SAFETY: valid while `run_one` is inside `cache.run`.
    let Some(cache) = (unsafe { cache_ptr.as_ref() }) else {
        // SAFETY: reset to default disposition for unexpected crash.
        unsafe { libc::signal(sig, libc::SIG_DFL) };
        return;
    };
    let (jit_lo, jit_hi) = cache.code_range();
    let in_cache = pc >= jit_lo && pc < jit_hi;
    if !in_cache {
        // SAFETY: fault outside translated code — not ours.
        unsafe { libc::signal(sig, libc::SIG_DFL) };
        return;
    }

    // Check LSE2 16-byte crossing alignment fault first (SIGBUS).
    if sig == libc::SIGBUS {
        // SAFETY: `pc` is inside our readable JIT cache.
        let insn = unsafe { *(pc as *const u32) };
        if let Some(a) = unaligned::decode(insn) {
            let mut regs = [0u64; 32];
            regs[..31].copy_from_slice(&mc.regs);
            regs[31] = mc.sp;
            let ea = regs[a.rn].wrapping_add(a.offset as u64);
            let sz = 1u64 << a.size;
            if in_guest_ranges(ea, sz) {
                if !a.kind.is_load() {
                    cache.on_write_fault(ea);
                    cache.on_write_fault(ea + sz - 1);
                }
                // SAFETY: `[ea, ea + sz)` lies within mapped guest memory.
                unsafe { unaligned::emulate(a, &mut regs) };
                if let Some(rip) = cache.index().guest_pc_at(pc) {
                    cache.mark_unaligned(rip);
                }
                mc.regs.copy_from_slice(&regs[..31]);
                mc.pc = pc + 4;
                return;
            }
        }
    }

    // SMC write faults on SIGSEGV.
    if sig == libc::SIGSEGV {
        let mut regs = [0u64; 32];
        regs[..31].copy_from_slice(&mc.regs);
        regs[31] = mc.sp;
        // SAFETY: `regs` is this thread's live register state at `pc`.
        if unsafe { cache.on_patch_fault(addr, pc, &mut regs) }.is_some() {
            mc.regs.copy_from_slice(&regs[..31]);
            mc.pc = pc + 4;
            return;
        }
        if cache.on_write_fault(addr) {
            // Same-region SMC (§4.2 step 4): if the store writes into the
            // currently executing multi-instruction region, mark the writing
            // instruction single and exit via its recovery stub so it reruns
            // alone and subsequent instructions fetch the patched bytes.
            if let Some(reg) = cache.index().region_at(pc)
                && reg.inst_count() > 1
                && reg.overlaps_guest(addr, addr.saturating_add(1))
                && let (Some(stub), Some(rip)) = (reg.fault_stub(pc), reg.guest_pc_at(pc))
            {
                cache.mark_single(rip);
                USED_MARK_SINGLE.with(|r| r.set(true));
                RETRY.with(|r| r.set(true));
                mc.pc = stub;
            }
            return;
        }
    }

    // Exact guest access fault via recovery stub.
    let st = mc.regs[28] as *mut CpuState;
    // SAFETY: `st` is the executing thread's `CpuState`; modifying saved ucontext.
    unsafe {
        (*st).rt[W_FAULT_ADDR] = addr;
        match cache.index().fault_stub(pc) {
            Some(stub) => mc.pc = stub,
            None => {
                (*st).rt[W_INEXACT] |= INEXACT_BIT;
                mc.regs[16] = pc;
                mc.regs[17] = Reason::Access as u64;
                mc.pc = cache.glue().trap;
            }
        }
    }
}

/// Reusable 64-bit + 32-bit Armor runner with persistent guest scratch memory.
#[derive(Debug)]
pub struct FexRunner {
    use_rpres: bool,
    thread64: Option<Thread>,
    cache64: Box<Cache<FexHost>>,
    thread32: Option<Thread>,
    cache32: Box<Cache<FexHost>>,
    host_stack: u64,
    fixed_regions: Vec<(u64, usize)>,
}

fn make_cache(mode: Mode, use_rpres: bool) -> Result<(Box<Cache<FexHost>>, Thread), String> {
    let host = FexHost::new();
    let feats = host.armor_features(use_rpres);
    let cfg = Config {
        arena_size: if mode == Mode::X64 { 16 << 20 } else { 8 << 20 },
        arenas: 2,
        l2_log2: if mode == Mode::X64 { 14 } else { 13 },
        max_threads: 4,
        opts: Options {
            mode,
            guest_base: 0,
            avx: true,
            features: feats,
            ..Options::default()
        },
        smc: true,
        ..Config::default()
    };
    let cache = Box::new(Cache::new(host, cfg).map_err(|e| format!("cache({mode:?}): {e:?}"))?);
    let thread = cache
        .attach()
        .map_err(|e| format!("attach({mode:?}): {e:?}"))?;
    Ok((cache, thread))
}

impl FexRunner {
    pub fn new(use_rpres: bool) -> Result<Self, String> {
        install_signal_handlers();

        let (cache64, thread64) = make_cache(Mode::X64, use_rpres)?;
        let (cache32, thread32) = make_cache(Mode::X86, use_rpres)?;

        // Allocate 32-bit host stack high in VA (never overlaps guest space).
        // SAFETY: anonymous private RW mapping for Mode::X86 host stack.
        let hs = unsafe {
            libc::mmap(
                0x0000_5800_0000_0000u64 as *mut libc::c_void,
                HOST_STACK_LEN,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if hs == libc::MAP_FAILED {
            return Err("failed to map 32-bit host stack".into());
        }
        let host_stack = (hs as u64) + HOST_STACK_LEN as u64 - 64;

        // Map persistent fixed FEX scratch/stack/FS/BRK/sentinel regions.
        let mut fixed_regions = Vec::new();
        for &(base, len) in &[
            (SENTINEL_HLT, PAGE),
            (FS_BASE, FS_LEN),
            (STACK_BASE, STACK_LEN),
            (BRK_BASE, BRK_LEN),
            (SCRATCH_BASE, SCRATCH_LEN),
            (SIB8_BASE, SIB8_LEN),
        ] {
            mmap_fixed(base, len)?;
            fixed_regions.push((base, len));
        }
        // Write `hlt` (0xF4) at SENTINEL_HLT so falling into the appended `ret` stops cleanly.
        // SAFETY: `SENTINEL_HLT` was just mapped RW above.
        unsafe { *(SENTINEL_HLT as *mut u8) = 0xF4 };

        Ok(Self {
            use_rpres,
            thread64: Some(thread64),
            cache64,
            thread32: Some(thread32),
            cache32,
            host_stack,
            fixed_regions,
        })
    }

    pub fn run_test(&mut self, cfg: &TestConfig, code: &[u8]) -> RunOutcome {
        if code.is_empty() {
            return RunOutcome::Fail {
                kind: FailKind::Harness,
                detail: "empty assembled binary".into(),
            };
        }

        // Reset persistent scratch regions back to zero via MADV_DONTNEED.
        for &(base, len) in &self.fixed_regions {
            if base == SENTINEL_HLT {
                continue;
            }
            // SAFETY: `base..base+len` is our own anonymous mapping; MADV_DONTNEED
            // discards dirty pages so subsequent reads see fresh zeros.
            unsafe {
                libc::madvise(base as *mut libc::c_void, len, libc::MADV_DONTNEED);
            }
        }

        // Map code at 0x10000 (exact FEX Code_start_page).
        let code_len = code.len().div_ceil(PAGE).max(1) * PAGE;
        if let Err(e) = mmap_fixed(CODE_BASE, code_len) {
            return RunOutcome::Fail {
                kind: FailKind::Harness,
                detail: format!("map code: {e}"),
            };
        }
        // SAFETY: `CODE_BASE` was just mapped RW with `code_len >= code.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), CODE_BASE as *mut u8, code.len());
        }

        // Map per-test MemoryRegions.
        let mut extra_maps: Vec<(u64, usize)> = Vec::new();
        for (&raw_base, &raw_size) in &cfg.memory_regions {
            let aligned_base = raw_base & !(PAGE as u64 - 1);
            let raw_end = raw_base.saturating_add(raw_size);
            let aligned_end = raw_end.div_ceil(PAGE as u64).max(1) * PAGE as u64;
            let len = (aligned_end - aligned_base) as usize;
            if let Err(e) = mmap_fixed(aligned_base, len) {
                unmap_all(&extra_maps);
                unmap_one(CODE_BASE, code_len);
                return RunOutcome::Fail {
                    kind: FailKind::Harness,
                    detail: format!("map region {raw_base:#x}+{raw_size:#x}: {e}"),
                };
            }
            extra_maps.push((aligned_base, len));
        }

        // Prepopulate MemoryData.
        for (&addr, bytes) in &cfg.memory_data {
            if !bytes.is_empty() {
                // SAFETY: FEX tests declare the backing MemoryRegion (or use fixed scratch)
                // covering `addr..addr + bytes.len()`.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len());
                }
            }
        }

        // Build guest range list for `Host::query` and unaligned fault bounds.
        let mut ranges = Vec::with_capacity(self.fixed_regions.len() + extra_maps.len() + 1);
        ranges.push(GuestRange {
            base: CODE_BASE,
            len: code_len as u64,
            exec: true,
        });
        for &(b, l) in &self.fixed_regions {
            ranges.push(GuestRange {
                base: b,
                len: l as u64,
                exec: b == SENTINEL_HLT,
            });
        }
        for &(b, l) in &extra_maps {
            ranges.push(GuestRange {
                base: b,
                len: l as u64,
                exec: false,
            });
        }

        let outcome = match cfg.mode {
            TestMode::Bit64 => self.exec_64(cfg, code_len, &ranges),
            TestMode::Bit32 => self.exec_32(cfg, code_len, &ranges),
        };

        // Tear down per-test mappings cleanly.
        unmap_all(&extra_maps);
        unmap_one(CODE_BASE, code_len);

        outcome
    }

    fn exec_64(&mut self, cfg: &TestConfig, code_len: usize, ranges: &[GuestRange]) -> RunOutcome {
        let code_end = CODE_BASE + code_len as u64;
        self.cache64.invalidate(None, CODE_BASE, code_end + 16);

        let Some(t) = self.thread64.as_mut() else {
            return RunOutcome::Fail {
                kind: FailKind::Harness,
                detail: "no 64-bit thread".into(),
            };
        };

        let init_rsp = STACK_BASE + STACK_LEN as u64 - 0x100;
        // Push sentinel HLT return address onto stack.
        // SAFETY: `init_rsp` lies inside our mapped `STACK_BASE..STACK_BASE+STACK_LEN`.
        unsafe { *(init_rsp as *mut u64) = SENTINEL_HLT };

        let st: &mut CpuState = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = init_rsp;
        st.rip = CODE_BASE;
        st.fuel = FUEL;
        st.mxcsr = 0x1f80;
        st.xmm = [0; 16];
        st.ymm_hi = [0; 16];
        st.ymm_clean = 0;
        st.reset_x87();
        st.seg_base = [FS_BASE, 0];
        st.eflags_sys = 0;
        st.rt[W_INEXACT] = 0;
        st.rt[W_FAULT_ADDR] = 0;
        load_flags(st, 0x202);

        let fetch = |pc: u64, dst: &mut [u8]| -> usize { fetch_from_ranges(ranges, pc, dst) };

        let stop = {
            let _guard = FaultGuard::arm(&self.cache64, ranges);
            loop {
                let stop = self.cache64.run(t, &fetch, None);
                if matches!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Access,
                        ..
                    }
                ) && take_retry()
                {
                    continue;
                }
                break stop;
            }
        };

        // Release SMC write protection on CODE_BASE before unmapping/reusing.
        self.cache64.invalidate(None, CODE_BASE, code_end + 16);

        let outcome = check_stop_and_state(cfg, &t.state, stop, ranges);
        if take_used_mark_single() {
            // `mark_single` persists RIPs in the cache; rebuild so future tests at
            // `CODE_BASE` don't split multi-byte instructions at stale RIPs.
            if let Some(old_t) = self.thread64.take() {
                self.cache64.detach(old_t);
            }
            if let Ok((c, nt)) = make_cache(Mode::X64, self.use_rpres) {
                self.cache64 = c;
                self.thread64 = Some(nt);
            }
        }
        outcome
    }

    fn exec_32(&mut self, cfg: &TestConfig, code_len: usize, ranges: &[GuestRange]) -> RunOutcome {
        let code_end = CODE_BASE + code_len as u64;
        self.cache32.invalidate(None, CODE_BASE, code_end + 16);

        let Some(t) = self.thread32.as_mut() else {
            return RunOutcome::Fail {
                kind: FailKind::Harness,
                detail: "no 32-bit thread".into(),
            };
        };

        let init_esp = (STACK_BASE + 0xf00) as u32;
        // Push 32-bit sentinel HLT return address onto guest stack.
        // SAFETY: `init_esp` lies inside `STACK_BASE..STACK_BASE+STACK_LEN`.
        unsafe { *(u64::from(init_esp) as *mut u32) = SENTINEL_HLT as u32 };

        let st: &mut CpuState = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = self.host_stack;
        st.set_esp(init_esp);
        st.rip = CODE_BASE;
        st.fuel = FUEL;
        st.mxcsr = 0x1f80;
        st.xmm = [0; 16];
        st.ymm_hi = [0; 16];
        st.ymm_clean = 0;
        st.reset_x87();
        st.seg_base = [FS_BASE, 0];
        st.eflags_sys = 0;
        st.rt[W_INEXACT] = 0;
        st.rt[W_FAULT_ADDR] = 0;
        load_flags(st, 0x202);

        let fetch = |pc: u64, dst: &mut [u8]| -> usize { fetch_from_ranges(ranges, pc, dst) };

        let stop = {
            let _guard = FaultGuard::arm(&self.cache32, ranges);
            loop {
                let stop = self.cache32.run(t, &fetch, None);
                if matches!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Access,
                        ..
                    }
                ) && take_retry()
                {
                    continue;
                }
                break stop;
            }
        };

        self.cache32.invalidate(None, CODE_BASE, code_end + 16);

        let outcome = check_stop_and_state(cfg, &t.state, stop, ranges);
        if take_used_mark_single() {
            if let Some(old_t) = self.thread32.take() {
                self.cache32.detach(old_t);
            }
            if let Ok((c, nt)) = make_cache(Mode::X86, self.use_rpres) {
                self.cache32 = c;
                self.thread32 = Some(nt);
            }
        }
        outcome
    }
}

impl Drop for FexRunner {
    fn drop(&mut self) {
        if let Some(t) = self.thread64.take() {
            self.cache64.detach(t);
        }
        if let Some(t) = self.thread32.take() {
            self.cache32.detach(t);
        }
        for &(base, len) in &self.fixed_regions {
            unmap_one(base, len);
        }
    }
}

struct FaultGuard;

impl FaultGuard {
    fn arm(cache: &Cache<FexHost>, ranges: &[GuestRange]) -> Self {
        ACTIVE_CACHE.with(|c| c.set(cache as *const Cache<FexHost>));
        GUEST_RANGES.with(|r| r.set(ranges as *const [GuestRange]));
        FaultGuard
    }
}

impl Drop for FaultGuard {
    fn drop(&mut self) {
        ACTIVE_CACHE.with(|c| c.set(core::ptr::null()));
        GUEST_RANGES.with(|r| r.set(core::ptr::null::<[GuestRange; 0]>() as *const [GuestRange]));
        RETRY.with(|r| r.set(false));
    }
}

fn fetch_from_ranges(ranges: &[GuestRange], pc: u64, dst: &mut [u8]) -> usize {
    for r in ranges {
        if pc >= r.base && pc < r.base + r.len {
            let avail = (r.base + r.len - pc) as usize;
            let n = dst.len().min(avail);
            // SAFETY: `[pc, pc + n)` lies within a live readable guest mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(pc as *const u8, dst.as_mut_ptr(), n);
            }
            return n;
        }
    }
    0
}

fn byte_at(ranges: &[GuestRange], pc: u64) -> Option<u8> {
    let mut b = [0u8; 1];
    (fetch_from_ranges(ranges, pc, &mut b) == 1).then_some(b[0])
}

fn check_stop_and_state(
    cfg: &TestConfig,
    st: &CpuState,
    stop: Stop,
    ranges: &[GuestRange],
) -> RunOutcome {
    match stop {
        Stop::Done => {}
        Stop::Fault {
            reason: Reason::Protection | Reason::Privileged,
            rip,
        } if byte_at(ranges, rip) == Some(0xF4) => {
            // Normal FEX test termination: executed `hlt` (0xF4).
        }
        Stop::Fault {
            reason: Reason::Timeout,
            rip,
        } => {
            return RunOutcome::Fail {
                kind: FailKind::Timeout,
                detail: format!("timeout at rip={rip:#x}"),
            };
        }
        Stop::Fault { reason, rip } => {
            let extra = if reason == Reason::Access {
                format!(
                    " fault_addr={:#x} inexact={}",
                    st.rt[W_FAULT_ADDR],
                    (st.rt[W_INEXACT] & INEXACT_BIT) != 0
                )
            } else {
                String::new()
            };
            return RunOutcome::Fail {
                kind: FailKind::GuestFault,
                detail: format!("fault {reason:?} at rip={rip:#x}{extra}"),
            };
        }
        Stop::Translate { pc, error } => {
            let kind = match &error {
                armor_core::Error::Unsupported { .. } => FailKind::Unsupported,
                _ => FailKind::TranslateError,
            };
            return RunOutcome::Fail {
                kind,
                detail: format!("translate at {pc:#x}: {error:?}"),
            };
        }
        Stop::Native { rip } => {
            return RunOutcome::Fail {
                kind: FailKind::Harness,
                detail: format!("unexpected Stop::Native at {rip:#x}"),
            };
        }
    }

    // Verify all expected RegData entries.
    let mut diffs = Vec::new();
    for (&rk, expected) in &cfg.reg_data {
        match rk {
            RegKey::Rip => {
                if let Some(&want) = expected.first()
                    && st.rip != want
                {
                    diffs.push(RegDiff::Word(rk, st.rip, want));
                }
            }
            RegKey::Gpr(n) => {
                if let Some(&want) = expected.first() {
                    let got = if cfg.mode == TestMode::Bit32 && n == 4 {
                        u64::from(st.esp())
                    } else {
                        st.gpr[n as usize]
                    };
                    if got != want {
                        diffs.push(RegDiff::Word(rk, got, want));
                    }
                }
            }
            RegKey::Xmm(n) => {
                let lo = st.xmm[n as usize];
                let hi = if st.ymm_clean != 0 {
                    0u128
                } else {
                    st.ymm_hi[n as usize]
                };
                let got = [lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64];
                for (lane, &want) in expected.iter().enumerate().take(4) {
                    if got[lane] != want {
                        diffs.push(RegDiff::Lane(rk, lane, got[lane], want));
                    }
                }
            }
            RegKey::Mm(n) => {
                let raw = st.x87_st[n as usize];
                if expected.len() == 1 {
                    let want = expected[0];
                    if raw != want {
                        diffs.push(RegDiff::Word(rk, raw, want));
                    }
                } else if expected.len() >= 2 {
                    let (lo, hi) = armor_core::x87::f64_to_f80(raw);
                    if lo != expected[0] || u64::from(hi) != expected[1] {
                        diffs.push(RegDiff::X87(rk, (lo, hi), (expected[0], expected[1])));
                    }
                }
            }
            RegKey::Fs => {
                if let Some(&want) = expected.first()
                    && st.seg_base[0] != want
                {
                    diffs.push(RegDiff::Word(rk, st.seg_base[0], want));
                }
            }
            RegKey::Gs => {
                if let Some(&want) = expected.first()
                    && st.seg_base[1] != want
                {
                    diffs.push(RegDiff::Word(rk, st.seg_base[1], want));
                }
            }
        }
    }

    if diffs.is_empty() {
        RunOutcome::Pass
    } else {
        RunOutcome::RegMismatch(diffs)
    }
}

fn mmap_fixed(base: u64, len: usize) -> Result<(), String> {
    // SAFETY: fixed anonymous RW mapping with MAP_NORESERVE (supports 4 GiB sparse regions).
    let p = unsafe {
        libc::mmap(
            base as *mut libc::c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED || (p as u64) != base {
        return Err(format!(
            "mmap({base:#x}, {len:#x}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

fn unmap_one(base: u64, len: usize) {
    // SAFETY: unmapping a range we previously mapped via `mmap_fixed`.
    unsafe {
        libc::munmap(base as *mut libc::c_void, len);
    }
}

fn unmap_all(maps: &[(u64, usize)]) {
    for &(base, len) in maps {
        unmap_one(base, len);
    }
}
