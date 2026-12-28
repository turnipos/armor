//! The 23 exports Wine's `wow64.dll` calls. Each picks Armor (`sim`) when
//! `BTCpuProcessInit` brought it up, else forwards to the proxied FEX.
//! Signatures: Wine `dlls/wow64/syscall.c:98-120` (f62d10f7).

use super::diskio;
use super::host;
use super::nt::*;
#[cfg(feature = "proxy")]
use super::proxy::{self, forward};
use super::rt::{self, env, line, w};
use super::sim;
#[cfg(not(feature = "proxy"))]
use super::standalone::forward;
use crate::context::Wow64Context;
use crate::{cpu, mem, mode};
use core::ffi::c_void;
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// What `BTCpuSimulate` jumps to: FEX's `BTCpuSimulate` or `sim::simulate`.
static ARMOR_WOW64_SIM: AtomicUsize = AtomicUsize::new(0);

// `BTCpuSimulate` is a bare tail branch: no frame of ours sits between
// Wine's `cpu_simulate` loop and the engine, so unwinding (NtContinue,
// exceptions, user callbacks) sees exactly what it sees with FEX alone.
core::arch::global_asm!(
    ".text",
    ".p2align 2",
    ".globl BTCpuSimulate",
    "BTCpuSimulate:",
    "  adrp x16, {sim}",
    "  ldr x16, [x16, :lo12:{sim}]",
    "  cbz x16, 1f",
    "  br x16",
    "1:",
    "  b {no_sim}",
    sim = sym ARMOR_WOW64_SIM,
    no_sim = sym no_sim,
);

extern "C" fn no_sim() -> ! {
    rt::fatal(
        "BTCpuSimulate before BTCpuProcessInit",
        STATUS_NOT_IMPLEMENTED,
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuProcessInit() {
    let mut v = [0u16; 64];
    let raw = env(w!("ARMOR_WOW64"), &mut v);
    let m = mode::parse(raw.map(|n| &v[..n]));
    let mut q = [0u16; 64];
    let quiet_env = env(w!("ARMOR_WOW64_QUIET"), &mut q).map(|n| &q[..n]);
    rt::set_quiet(mode::quiet(quiet_env, raw.is_some()));
    line("BTCpuProcessInit: rust aarch64 wow64 cpu dll, mode=")
        .s(if m == mode::Mode::Armor {
            "armor"
        } else {
            "proxy"
        })
        .out();
    #[cfg(feature = "proxy")]
    {
        if m == mode::Mode::Armor && sim::process_init().is_ok() {
            ARMOR_WOW64_SIM.store(sim::simulate as *const () as usize, Relaxed);
            return;
        }
        if let Err(st) = proxy::load() {
            rt::fatal("proxy: can't load the FEX WoW64 DLL", st);
        }
        ARMOR_WOW64_SIM.store(proxy::get("BTCpuSimulate"), Relaxed);
        forward!("BTCpuProcessInit", unsafe extern "system" fn(), (), ())
    }
    #[cfg(not(feature = "proxy"))]
    {
        // No FEX in this build: Armor starts or the process ends (never a null FEX call).
        if m == mode::Mode::Proxy {
            line("armor: standalone build cannot fall back to FEX (ARMOR_WOW64=proxy)").err();
            rt::fatal(
                "armor: standalone build has no proxy",
                STATUS_NOT_IMPLEMENTED,
            );
        }
        if let Err(why) = sim::process_init() {
            line("armor: standalone build cannot fall back to FEX (")
                .s(why)
                .s(")")
                .err();
            rt::fatal("armor: can't start", STATUS_NOT_IMPLEMENTED);
        }
        ARMOR_WOW64_SIM.store(sim::simulate as *const () as usize, Relaxed);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuProcessTerm(h: HANDLE, after: i32, status: NTSTATUS) {
    if sim::active() {
        if after == 0 && diskio::is_self_process(h) {
            sim::save_disk_caches();
            sim::print_samples();
            sim::dump_stats();
        }
        return;
    }
    forward!(
        "BTCpuProcessTerm",
        unsafe extern "system" fn(HANDLE, i32, NTSTATUS),
        (h, after, status),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuThreadInit() {
    if sim::active() {
        return sim::thread_init();
    }
    forward!("BTCpuThreadInit", unsafe extern "system" fn(), (), ())
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuThreadTerm(h: HANDLE, code: i32) {
    if sim::active() {
        return sim::thread_term(h);
    }
    forward!(
        "BTCpuThreadTerm",
        unsafe extern "system" fn(HANDLE, i32),
        (h, code),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuGetBopCode() -> PVOID {
    if sim::active() {
        return sim::bop_code();
    }
    forward!(
        "BTCpuGetBopCode",
        unsafe extern "system" fn() -> PVOID,
        (),
        core::ptr::null_mut()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn __wine_get_unix_opcode() -> PVOID {
    if sim::active() {
        return sim::unix_opcode();
    }
    forward!(
        "__wine_get_unix_opcode",
        unsafe extern "system" fn() -> PVOID,
        (),
        core::ptr::null_mut()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuGetContext(
    th: HANDLE,
    process: HANDLE,
    unk: PVOID,
    ctx: *mut Wow64Context,
) -> NTSTATUS {
    if sim::active() {
        return sim::get_context(th, ctx);
    }
    forward!(
        "BTCpuGetContext",
        unsafe extern "system" fn(HANDLE, HANDLE, PVOID, *mut Wow64Context) -> NTSTATUS,
        (th, process, unk, ctx),
        // SAFETY: Wine's arguments.
        unsafe { RtlWow64GetThreadContext(th, ctx) }
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuSetContext(
    th: HANDLE,
    process: HANDLE,
    unk: PVOID,
    ctx: *mut Wow64Context,
) -> NTSTATUS {
    if sim::active() {
        return sim::set_context(th, ctx);
    }
    forward!(
        "BTCpuSetContext",
        unsafe extern "system" fn(HANDLE, HANDLE, PVOID, *mut Wow64Context) -> NTSTATUS,
        (th, process, unk, ctx),
        // SAFETY: Wine's arguments.
        unsafe { RtlWow64SetThreadContext(th, ctx) }
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuResetToConsistentState(ptrs: *mut ExceptionPointers) -> NTSTATUS {
    if sim::active() {
        return sim::reset_to_consistent_state(ptrs);
    }
    forward!(
        "BTCpuResetToConsistentState",
        unsafe extern "system" fn(*mut ExceptionPointers) -> NTSTATUS,
        (ptrs),
        STATUS_SUCCESS
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuSuspendLocalThread(th: HANDLE, count: *mut u32) -> NTSTATUS {
    if sim::active() {
        // SAFETY: Wine's arguments.
        return unsafe { NtSuspendThread(th, count) };
    }
    forward!(
        "BTCpuSuspendLocalThread",
        unsafe extern "system" fn(HANDLE, *mut u32) -> NTSTATUS,
        (th, count),
        // SAFETY: Wine's arguments.
        unsafe { NtSuspendThread(th, count) }
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuFlushInstructionCache2(a: *const c_void, s: usize) {
    if sim::active() {
        host::vm_invalidate_range_or_all(a as u64, s as u64);
        return sim::flush_icache(a as u64, s as u64);
    }
    forward!(
        "BTCpuFlushInstructionCache2",
        unsafe extern "system" fn(*const c_void, usize),
        (a, s),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuFlushInstructionCacheHeavy(a: *const c_void, s: usize) {
    if sim::active() {
        host::vm_invalidate_range_or_all(a as u64, s as u64);
        return sim::flush_icache(a as u64, s as u64);
    }
    forward!(
        "BTCpuFlushInstructionCacheHeavy",
        unsafe extern "system" fn(*const c_void, usize),
        (a, s),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyMemoryAlloc(
    a: PVOID,
    s: usize,
    ty: u32,
    prot: u32,
    after: i32,
    st: NTSTATUS,
) {
    if sim::active() {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESET: u32 = 0x8_0000;
        if !a.is_null() && (after == 0 || st >= 0) {
            sim::check_wrap_guard_alloc(a as u64, s as u64, ty, prot);
        }
        // Pure MEM_RESERVE cannot alter any committed `vm_cacheable` mapping.
        // Skip before the kernel chooses an address (`after == 0 && a == null`)
        // and on failed allocations (`after != 0 && st < 0`).
        if ty & (MEM_COMMIT | MEM_RESET) != 0
            && ((after == 0 && !a.is_null()) || (after != 0 && st >= 0))
        {
            host::vm_invalidate_range_or_all(a as u64, s as u64);
        }
        // That protect change drops translations too (V8's W^X JIT pages;
        // FEX `Source/Windows/ARM64EC/Module.cpp:1036-1050`): as a protect,
        // before (only with an address) and after (also on failure).
        if !a.is_null() && sim::commit_sets_protection(ty) {
            if after == 0 {
                sim::begin_commit(a as u64, s as u64);
            } else {
                sim::end_commit(a as u64, s as u64, st >= 0, prot);
            }
        } else if !a.is_null() && ty & MEM_RESET != 0 && after != 0 && st >= 0 {
            sim::invalidate(a as u64, s as u64);
        }
        return;
    }
    forward!(
        "BTCpuNotifyMemoryAlloc",
        unsafe extern "system" fn(PVOID, usize, u32, u32, i32, NTSTATUS),
        (a, s, ty, prot, after, st),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyMemoryFree(
    a: PVOID,
    s: usize,
    ty: u32,
    after: i32,
    st: NTSTATUS,
) {
    if sim::active() {
        let addr = a as u64;
        // Size 0 with MEM_RELEASE means the whole allocation: measure it before it goes.
        let len = if s == 0 && after == 0 {
            sim::view_extent(addr)
        } else {
            s as u64
        };
        if !a.is_null() && (after == 0 || st >= 0) {
            sim::check_wrap_guard_overlap(addr, len, true);
        }
        if addr >= mem::LIMIT_4G {
            return;
        }
        if after == 0 {
            if len > 0 {
                host::vm_invalidate(addr, len);
            } else {
                host::vm_invalidate_view(addr);
            }
            sim::unregister_module_hints_free(addr, len);
            sim::release(addr, len);
        } else if st >= 0 {
            if s > 0 {
                host::vm_invalidate(addr, s as u64);
            } else {
                host::vm_invalidate_view(addr);
            }
            sim::invalidate(addr, len);
        }
        return;
    }
    forward!(
        "BTCpuNotifyMemoryFree",
        unsafe extern "system" fn(PVOID, usize, u32, i32, NTSTATUS),
        (a, s, ty, after, st),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyMemoryProtect(
    a: PVOID,
    s: usize,
    prot: u32,
    after: i32,
    st: NTSTATUS,
) {
    if sim::active() {
        if after == 0 || st >= 0 {
            if !a.is_null() {
                sim::check_wrap_guard_protect(a as u64, s as u64, prot, after != 0);
            }
            host::vm_invalidate_range_or_all(a as u64, s as u64);
        }
        if after == 0 {
            sim::begin_protect(a as u64, s as u64, prot);
        } else {
            sim::end_protect(a as u64, s as u64, st >= 0, prot);
        }
        return;
    }
    forward!(
        "BTCpuNotifyMemoryProtect",
        unsafe extern "system" fn(PVOID, usize, u32, i32, NTSTATUS),
        (a, s, prot, after, st),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyMemoryDirty(a: PVOID, s: usize) {
    if sim::active() {
        // Memory writes cannot change `vm_cacheable` protections; any SMC-held
        // page invalidated by `sim::release` updates `VM_CACHE` via `protect_raw`.
        return sim::release(a as u64, s as u64);
    }
    forward!(
        "BTCpuNotifyMemoryDirty",
        unsafe extern "system" fn(PVOID, usize),
        (a, s),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyMemoryWrite(a: PVOID, s: usize) {
    if sim::active() {
        // Same as `BTCpuNotifyMemoryDirty`: SMC-held pages invalidate via `protect_raw`.
        return sim::release(a as u64, s as u64);
    }
    forward!(
        "BTCpuNotifyMemoryWrite",
        unsafe extern "system" fn(PVOID, usize),
        (a, s),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyMapViewOfSection(
    u1: PVOID,
    a: PVOID,
    u2: PVOID,
    s: usize,
    ty: u32,
    prot: u32,
) -> NTSTATUS {
    if sim::active() {
        if !a.is_null() {
            sim::check_wrap_guard_overlap(a as u64, s as u64, false);
        }
        if matches!(prot & 0xff, 0x04 | 0x08 | 0x40 | 0x80) {
            sim::force_multi_thread();
        }
        host::vm_invalidate_range_or_all(a as u64, s as u64);
        sim::register_module_hints(a as u64);
        return STATUS_SUCCESS;
    }
    forward!(
        "BTCpuNotifyMapViewOfSection",
        unsafe extern "system" fn(PVOID, PVOID, PVOID, usize, u32, u32) -> NTSTATUS,
        (u1, a, u2, s, ty, prot),
        STATUS_SUCCESS
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyUnmapViewOfSection(a: PVOID, after: i32, st: NTSTATUS) {
    if sim::active() {
        let addr = a as u64;
        if addr == 0 || addr >= mem::LIMIT_4G {
            return;
        }
        if after == 0 {
            let base = host::query_raw(addr)
                .map(|m| m.allocation_base)
                .filter(|&b| b != 0 && b <= addr)
                .unwrap_or(addr);
            let len = sim::view_extent(base);
            host::vm_invalidate_range_or_all(base, len);
            sim::unregister_module_hints_at(addr);
            sim::release(base, len);
        } else if st >= 0 {
            host::vm_invalidate_view(addr);
        }
        return;
    }
    forward!(
        "BTCpuNotifyUnmapViewOfSection",
        unsafe extern "system" fn(PVOID, i32, NTSTATUS),
        (a, after, st),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyReadFile(
    h: HANDLE,
    a: PVOID,
    s: usize,
    after: i32,
    st: NTSTATUS,
) {
    if sim::active() {
        // NtReadFile writes into an existing buffer and cannot change VM
        // mappings or protections of any `vm_cacheable` region (WRITECOPY and
        // GUARD pages are never cached), so `VM_CACHE` stays intact.
        if after == 0 {
            sim::release(a as u64, s as u64);
        } else if st >= 0 {
            sim::invalidate(a as u64, s as u64);
        }
        return;
    }
    forward!(
        "BTCpuNotifyReadFile",
        unsafe extern "system" fn(HANDLE, PVOID, usize, i32, NTSTATUS),
        (h, a, s, after, st),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuNotifyProcessExecuteFlagsChange(flags: u32) {
    if sim::active() {
        return sim::set_exec_flags(flags);
    }
    forward!(
        "BTCpuNotifyProcessExecuteFlagsChange",
        unsafe extern "system" fn(u32),
        (flags),
        ()
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuIsProcessorFeaturePresent(feature: u32) -> u8 {
    if sim::active() {
        return cpu::feature_present_for(feature, sim::avx_enabled()) as u8;
    }
    forward!(
        "BTCpuIsProcessorFeaturePresent",
        unsafe extern "system" fn(u32) -> u8,
        (feature),
        0
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn BTCpuUpdateProcessorInformation(info: PVOID) {
    if sim::active() {
        let i = cpu::cpu_info_for(sim::avx_enabled());
        let p = info as *mut u8;
        // SAFETY: Wine's SYSTEM_CPU_INFORMATION: architecture, level, revision,
        // (MaximumProcessors kept), feature bits.
        unsafe {
            (p as *mut u16).write_unaligned(i.architecture);
            (p.add(2) as *mut u16).write_unaligned(i.level);
            (p.add(4) as *mut u16).write_unaligned(i.revision);
            (p.add(8) as *mut u32).write_unaligned(i.feature_bits);
        }
        return;
    }
    forward!(
        "BTCpuUpdateProcessorInformation",
        unsafe extern "system" fn(PVOID),
        (info),
        ()
    )
}
