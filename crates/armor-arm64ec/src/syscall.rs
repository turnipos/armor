//! Direct syscalls (spec I10). Wine's ARM64EC `NtContinue` export takes an
//! x64 `CONTEXT` and drops the registers translated code keeps outside the
//! EC mapping (x28 = `CpuState`, scratch), so resuming a native context goes
//! straight to `__wine_syscall_dispatcher` with x8 = the syscall id, as
//! Wine's own ARM64 stubs do. FEX does the same with `NtContinueNative`
//! (`Source/Windows/ARM64EC/Module.S:118-143`).

use super::{HANDLE, NTSTATUS, find_export, ustr};
use armor_arm64ec_pure::vm_cache::{
    VmCache, VmEntry, is_unpatched_x64_syscall_stub, page_aligned_range, view_extent_with,
    vm_cacheable, x64_stub_id_bytes,
};
use armor_runtime::sync::SpinLock;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static DISPATCHER: AtomicUsize = AtomicUsize::new(0);
static NTDLL_BASE: AtomicUsize = AtomicUsize::new(0);
static NTDLL_END: AtomicUsize = AtomicUsize::new(0);
static ID_CONTINUE: AtomicUsize = AtomicUsize::new(0);
static ID_PROTECT: AtomicUsize = AtomicUsize::new(0);
static ID_QUERY: AtomicUsize = AtomicUsize::new(0);
static ID_RAISE: AtomicUsize = AtomicUsize::new(0);
static ID_ALLOC: AtomicUsize = AtomicUsize::new(0);
static ID_FREE: AtomicUsize = AtomicUsize::new(0);
/// Native ARM64EC `KiUserExceptionDispatcher` (0 when not found).
static KI_USER_EXCEPTION_DISPATCHER: AtomicUsize = AtomicUsize::new(0);
/// ARM64EC body of Wine's `__wine_dbg_write(str, len)` (0 when not found).
static DBG_WRITE: AtomicUsize = AtomicUsize::new(0);

/// Write `b` with Wine's `__wine_dbg_write`: `write(2)` on the Unix side,
/// where Wine's own `err:`/`fixme:` lines go and which every Wine process
/// inherits from the one Proton started. `false` before [`init`] or when
/// ntdll lacks it. GUI processes need this: Proton's `steam.exe` starts
/// them with `CONSOLE_HANDLE_ALLOC`, so wineserver doesn't duplicate its
/// std handles (Wine 11 `server/process.c:1392`) and the child's
/// `StdErrorHandle` is the parent's handle value, not a handle of its own.
pub fn dbg_write(b: &[u8]) -> bool {
    let p = DBG_WRITE.load(Ordering::Acquire);
    if p == 0 || !crate::ec::is_ec_code(p as u64) {
        return false;
    }
    // SAFETY: ntdll's `int WINAPI __wine_dbg_write(const char *, unsigned int)`
    // (EC code, checked above); it only reads `b`.
    let f: extern "C" fn(*const u8, u32) -> i32 = unsafe { core::mem::transmute(p) };
    f(b.as_ptr(), b.len() as u32);
    true
}

/// `ntdll.dll`'s image base, 0 before [`init`].
pub fn ntdll_base() -> usize {
    NTDLL_BASE.load(Ordering::Acquire)
}

/// `ntdll.dll`'s image end (`base + SizeOfImage`), 0 before [`init`].
pub fn ntdll_end() -> usize {
    NTDLL_END.load(Ordering::Acquire)
}

/// If `rip` is an unpatched x64 syscall stub inside `ntdll.dll`, return its
/// CHPE-redirected ARM64EC target (`#Nt*$hp_target`). Patched stubs fall
/// through so hooks execute as x64.
pub fn redirect_ntdll_syscall(rip: u64) -> Option<u64> {
    let lo = NTDLL_BASE.load(Ordering::Acquire) as u64;
    let hi = NTDLL_END.load(Ordering::Acquire) as u64;
    let end = rip.checked_add(24)?;
    if lo == 0 || rip < lo || end > hi {
        return None;
    }
    // Guard against jumps into uncommitted or PAGE_NOACCESS gaps inside ntdll's image.
    let readable = |va: u64| -> Option<u64> {
        let (base, size, state, prot) = query(va)?;
        if state != 0x1000 || !armor_arm64ec_pure::access::is_readable_prot(prot) {
            return None;
        }
        base.checked_add(size)
    };
    let span_end = readable(rip)?;
    if end > span_end && readable(end - 1).is_none() {
        return None;
    }
    // SAFETY: `[rip, rip + 24)` is verified committed and readable inside `ntdll.dll`.
    let b = unsafe { core::ptr::read_unaligned(rip as *const [u8; 24]) };
    if !is_unpatched_x64_syscall_stub(&b) {
        return None;
    }
    // SAFETY: `lo` is `ntdll.dll`'s image base.
    let dst = unsafe { super::redirect(lo as usize, rip as usize) } as u64;
    (dst != rip && crate::ec::is_ec_code(dst)).then_some(dst)
}

/// The id in an x64 syscall stub: `mov r10, rcx; mov eax, id` (the export
/// an ARM64EC process sees for every `Nt*` syscall).
fn x64_stub_id(p: usize) -> Option<usize> {
    // SAFETY: `p` is an ntdll export; its first 8 code bytes are readable.
    let b = unsafe { core::ptr::read_unaligned(p as *const [u8; 8]) };
    x64_stub_id_bytes(&b)
}

/// Find the dispatcher and the ids we need. Called once from `ProcessInit`.
pub fn init() -> Result<(), &'static str> {
    let name = ustr(w!("ntdll.dll"));
    let mut h: HANDLE = core::ptr::null_mut();
    // SAFETY: an out-pointer for the handle.
    if unsafe { super::LdrGetDllHandle(core::ptr::null(), 0, &name, &mut h) } != 0 {
        return Err("no ntdll");
    }
    let nt = h as usize;
    // SAFETY: `nt` is ntdll's PE image base; SizeOfImage sits at OptionalHeader+0x38 (nt_hdr+0x50).
    let size = unsafe {
        let pe = nt + super::rd32(nt + 0x3c) as usize;
        super::rd32(pe + 0x50) as usize
    };
    NTDLL_BASE.store(nt, Ordering::Release);
    NTDLL_END.store(nt.saturating_add(size), Ordering::Release);
    let export = |name: &str| {
        // SAFETY: ntdll is mapped; `find_export` walks its export directory.
        let p = unsafe { find_export(nt, name) };
        (p != 0 && p != usize::MAX)
            .then_some(p)
            .ok_or("missing ntdll export")
    };
    // Optional, first, so the lines below reach the Unix log too. The EC
    // export is an x64 thunk; the CHPE redirection table maps it to the EC
    // body (Proton 11-14.2 ntdll: 0x103ab0 -> 0xd85b0).
    if let Ok(p) = export("__wine_dbg_write") {
        // SAFETY: `nt` is ntdll's image base and `p` one of its exports.
        DBG_WRITE.store(unsafe { super::redirect(nt, p) }, Ordering::Release);
    }
    let disp = export("__wine_syscall_dispatcher")?;
    for (name, slot) in [
        ("NtContinue", &ID_CONTINUE),
        ("NtProtectVirtualMemory", &ID_PROTECT),
        ("NtQueryVirtualMemory", &ID_QUERY),
        ("NtRaiseException", &ID_RAISE),
        ("NtAllocateVirtualMemory", &ID_ALLOC),
        ("NtFreeVirtualMemory", &ID_FREE),
    ] {
        slot.store(
            x64_stub_id(export(name)?).ok_or("unknown syscall stub")?,
            Ordering::Release,
        );
    }
    // SAFETY: the export is ntdll's pointer to its dispatcher.
    let d = unsafe { *(disp as *const usize) };
    if d == 0 {
        return Err("null syscall dispatcher");
    }
    DISPATCHER.store(d, Ordering::Release);
    // The export is the x64 fast-forward sequence; the CHPE redirection
    // table maps it to the native ARM64EC body (as FEX does,
    // `Source/Windows/ARM64EC/Module.cpp:988-989`). Optional: without it
    // raw guest syscalls stay fatal.
    if let Ok(ffs) = export("KiUserExceptionDispatcher") {
        // SAFETY: `nt` is ntdll's image base and `ffs` one of its exports.
        let native = unsafe { super::redirect(nt, ffs) };
        if native != ffs {
            KI_USER_EXCEPTION_DISPATCHER.store(native, Ordering::Release);
        }
    }
    Ok(())
}

/// Native `KiUserExceptionDispatcher`, if `init` found it in EC code.
pub fn ki_user_exception_dispatcher() -> Option<u64> {
    let p = KI_USER_EXCEPTION_DISPATCHER.load(Ordering::Acquire) as u64;
    (p != 0 && crate::ec::is_ec_code(p)).then_some(p)
}

/// Jump to the native `KiUserExceptionDispatcher` with `sp = frame`, staying
/// in simulation on the emulator stack. Wine's ARM64EC dispatcher reads the
/// `ARM64_NT_CONTEXT` at `[sp]` and the `EXCEPTION_RECORD` at `[sp + 0x3b0]`;
/// for `STATUS_EMULATION_SYSCALL` it rewrites the context to its syscall
/// thunk and resumes it through `BeginSimulation`, which resets SP to the
/// emulator stack top, so this frame is never returned to.
///
/// # Safety
/// `frame` is 16-byte aligned on the emulator stack with that layout, and
/// `dispatcher` comes from [`ki_user_exception_dispatcher`].
pub unsafe fn jump_ki_user_exception_dispatcher(frame: *mut u8, dispatcher: u64) -> ! {
    // SAFETY: per the contract above; x18 stays the TEB.
    unsafe {
        asm!(
            "mov sp, x0",
            "br x16",
            in("x0") frame as u64,
            in("x16") dispatcher,
            options(noreturn),
        );
    }
}

/// Syscall `id` with up to six arguments.
///
/// # Safety
/// The arguments are valid for that syscall.
unsafe fn call(id: &AtomicUsize, a: [u64; 6]) -> NTSTATUS {
    let st: u64;
    // SAFETY: Wine's syscall ABI (x8 = id, x9 = return address, args in
    // x0..x5); the dispatcher preserves the callee-saved registers.
    unsafe {
        asm!(
            "adr x9, 2f",
            "blr x16",
            "2:",
            inout("x0") a[0] => st,
            in("x1") a[1], in("x2") a[2], in("x3") a[3], in("x4") a[4], in("x5") a[5],
            in("x8") id.load(Ordering::Acquire),
            in("x16") DISPATCHER.load(Ordering::Acquire),
            clobber_abi("C"),
        );
    }
    st as u32 as NTSTATUS
}

static VM_CACHE: SpinLock<VmCache> = SpinLock::new(VmCache::new());
static VM_CACHE_GEN: AtomicU64 = AtomicU64::new(0);

/// Drop cached VM metadata overlapping `[lo, lo + len)` and bump `VM_CACHE_GEN`
/// so in-flight `NtQueryVirtualMemory` calls cannot insert stale entries.
pub fn vm_cache_invalidate(lo: u64, len: usize) {
    let Some((page_lo, page_hi)) = page_aligned_range(lo, len) else {
        return;
    };
    let mut c = VM_CACHE.lock_with(|| {});
    VM_CACHE_GEN.fetch_add(1, Ordering::AcqRel);
    c.remove_overlap(page_lo, page_hi);
}

/// Drop cached VM metadata for an `UnmapViewOfSection` or `len == 0`
/// `MEM_DECOMMIT`/`MEM_RELEASE` address that may be an interior 64 KiB-aligned
/// address; conservatively clears if no cached entry resolves its owning
/// allocation.
pub fn vm_cache_invalidate_view(addr: u64) {
    if addr == 0 {
        vm_cache_invalidate_all();
        return;
    }
    let mut c = VM_CACHE.lock_with(|| {});
    VM_CACHE_GEN.fetch_add(1, Ordering::AcqRel);
    if !c.remove_alloc(addr) {
        c.clear();
    }
}

/// Drop cached VM metadata overlapping `[lo, lo + len)`, or the allocation at
/// `lo` when `len == 0` (e.g. `MEM_RELEASE`/`MEM_DECOMMIT` or unmap where the
/// kernel derives size), conservatively clearing if `lo`'s allocation isn't
/// resolved in `VM_CACHE`.
pub fn vm_cache_invalidate_range_or_all(lo: u64, len: usize) {
    if len == 0 {
        vm_cache_invalidate_view(lo);
    } else {
        vm_cache_invalidate(lo, len);
    }
}

/// Clear all cached VM metadata and bump `VM_CACHE_GEN`.
pub fn vm_cache_invalidate_all() {
    let mut c = VM_CACHE.lock_with(|| {});
    VM_CACHE_GEN.fetch_add(1, Ordering::AcqRel);
    c.clear();
}

/// `NtProtectVirtualMemory` on this process, bypassing Wine's notifying
/// wrapper and any guest hook on it (I6, I11). Returns the old protection.
pub fn protect(addr: u64, len: usize, prot: u32) -> Result<u32, NTSTATUS> {
    vm_cache_invalidate(addr, len.max(1));
    let (mut a, mut n, mut old) = (addr, len, 0u32);
    // SAFETY: out-pointers to locals.
    let st = unsafe {
        call(
            &ID_PROTECT,
            [
                u64::MAX,
                &mut a as *mut u64 as u64,
                &mut n as *mut usize as u64,
                prot as u64,
                &mut old as *mut u32 as u64,
                0,
            ],
        )
    };
    vm_cache_invalidate(addr, len.max(1));
    if st < 0 { Err(st) } else { Ok(old) }
}

/// `size` bytes of fresh committed read-write memory (64 KiB aligned) for Armor's allocator: a direct
/// `NtAllocateVirtualMemory`, so no guest hook, Wine notification or ntdll heap runs (`lib.rs` `Heap`). Works
/// before `ProcessInit` too (finds the dispatcher on first use). `None` when the syscall fails. Not inlined: it keeps
/// `init`'s frame out of every allocating caller (`ProcessInit` crossed 4 KiB and needed `__chkstk`).
#[inline(never)]
pub fn alloc_pages(size: usize) -> Option<u64> {
    if DISPATCHER.load(Ordering::Acquire) == 0 || ID_ALLOC.load(Ordering::Acquire) == 0 {
        init().ok()?;
    }
    let (mut a, mut n) = (0u64, size);
    // SAFETY: out-pointers to locals; MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE.
    let st = unsafe {
        call(
            &ID_ALLOC,
            [
                u64::MAX,
                &mut a as *mut u64 as u64,
                0,
                &mut n as *mut usize as u64,
                0x3000,
                0x04,
            ],
        )
    };
    (st >= 0 && a != 0).then_some(a)
}

/// Release an [`alloc_pages`] block.
#[inline(never)]
pub fn free_pages(addr: u64) {
    let (mut a, mut n) = (addr, 0usize);
    // SAFETY: out-pointers to locals; MEM_RELEASE of a whole allocation.
    unsafe {
        call(
            &ID_FREE,
            [
                u64::MAX,
                &mut a as *mut u64 as u64,
                &mut n as *mut usize as u64,
                0x8000,
                0,
                0,
            ],
        )
    };
}

fn query_uncached_full(addr: u64) -> Option<(u64, u64, u64, u32, u32)> {
    let mut m = [0u64; 6]; // MEMORY_BASIC_INFORMATION
    // SAFETY: an out-buffer of the right size.
    let st = unsafe { call(&ID_QUERY, [u64::MAX, addr, 0, m.as_mut_ptr() as u64, 48, 0]) };
    (st >= 0).then(|| (m[0], m[1], m[3], m[4] as u32, (m[4] >> 32) as u32))
}

/// Direct uncached `NtQueryVirtualMemory(MemoryBasicInformation)` on this
/// process: `(base, size, state, protect)`. Used on fault paths.
pub fn query_uncached(addr: u64) -> Option<(u64, u64, u32, u32)> {
    let (base, _, size, state, protect) = query_uncached_full(addr)?;
    Some((base, size, state, protect))
}

/// Extent in bytes of the allocation (view) containing `base`, measured from `base` with uncached
/// `NtQueryVirtualMemory` walks over contiguous regions sharing one `AllocationBase`. Call it with no Armor lock
/// held and before Wine drops the mapping (`after == 0`). 0 when `base` is unmapped.
pub fn view_extent(base: u64) -> u64 {
    view_extent_with(base, |addr| {
        let mut m = [0u64; 6]; // MEMORY_BASIC_INFORMATION
        // SAFETY: an out-buffer of the right size.
        let st = unsafe { call(&ID_QUERY, [u64::MAX, addr, 0, m.as_mut_ptr() as u64, 48, 0]) };
        (st >= 0 && m[3] != 0).then_some((m[0], m[1], m[3]))
    })
}

/// Cached `NtQueryVirtualMemory(MemoryBasicInformation)`: `(base, size, state, protect)`.
/// Uses a lock-free 4-entry generation-checked per-thread front-cache in front
/// of the shared `VM_CACHE` spinlock. Invalidated on every Wine memory
/// notification, `protect()`, and `drain()`.
pub fn query(addr: u64) -> Option<(u64, u64, u32, u32)> {
    let tvc = crate::ec::thread_vm_cache();
    let gen0 = VM_CACHE_GEN.load(Ordering::Acquire);
    if let Some(p) = tvc {
        // SAFETY: `p` belongs exclusively to this thread; no overlapping borrow is live.
        if let Some(hit) = unsafe { (*p).lookup(addr, gen0) } {
            return Some(hit);
        }
    }
    let hit = {
        let c = VM_CACHE.lock_with(|| {});
        let g = VM_CACHE_GEN.load(Ordering::Acquire);
        c.lookup(addr).map(|v| (v, g))
    };
    if let Some((res, g)) = hit {
        if let Some(p) = tvc {
            // SAFETY: `p` belongs exclusively to this thread.
            unsafe { (*p).insert(g, res.0, res.1, res.2, res.3) };
        }
        return Some(res);
    }
    let gen1 = VM_CACHE_GEN.load(Ordering::Acquire);
    let (base, alloc_base, size, state, protect) = query_uncached_full(addr)?;
    let res = (base, size, state, protect);
    if vm_cacheable(state, protect) && size != 0 {
        if let Some(end) = base.checked_add(size) {
            let cached = {
                let mut c = VM_CACHE.lock_with(|| {});
                if VM_CACHE_GEN.load(Ordering::Acquire) == gen1 {
                    c.insert(VmEntry {
                        base,
                        alloc_base,
                        end,
                        state,
                        protect,
                    });
                    true
                } else {
                    false
                }
            };
            if cached && let Some(p) = tvc {
                // SAFETY: `p` belongs exclusively to this thread; `gen1` matched under lock.
                unsafe { (*p).insert(gen1, base, size, state, protect) };
            }
        }
    }
    Some(res)
}

/// Leave simulation on `guest_rsp` and raise `rec` with the native context
/// `ctx` (spec §5.2). Switching SP before clearing `InSimulation` ensures a
/// suspend during the syscall never sees the emulator stack; for retryable
/// exceptions (`retry_on_doorbell`), if a suspend rang the doorbell right
/// before `InSimulation = 0`, clear the doorbell and park via `NtContinue(ctx)`
/// so the faulting instruction re-runs on resume. One-shot / post-trap
/// exceptions (`PAGE_GUARD`, `STATUS_STACK_OVERFLOW`, `#DB`, `__fastfail`)
/// pass `retry_on_doorbell = false` and invoke `NtRaiseException` directly so
/// the exception is never lost.
///
/// # Safety
/// `rec` is an `EXCEPTION_RECORD`, `ctx` a complete `ARM64_NT_CONTEXT`,
/// `cpu_area` this thread's `CHPE_V2_CPU_AREA_INFO`.
pub unsafe fn nt_raise_guest(
    rec: *mut u8,
    ctx: *mut u8,
    guest_rsp: u64,
    cpu_area: *mut u8,
    first_chance: u64,
    retry_on_doorbell: bool,
) -> ! {
    // SAFETY: Wine's syscall ABI (x8 = id, x9 = return, args in x0..x2).
    // `__wine_syscall_dispatcher` saves SP to syscall_frame and switches to
    // the unix stack without dereferencing SP for <= 6-arg syscalls.
    unsafe {
        asm!(
            "mov sp, x10",
            "strb wzr, [x11]",
            "dmb ish",
            "cbz x3, 1f",
            "ldr x12, [x11, #0x20]",
            "ldr w4, [x12]",
            "cbz w4, 1f",
            "str wzr, [x12]",
            "mov x0, x1",
            "mov x1, xzr",
            "mov x8, x15",
            "adr x9, 2f",
            "blr x16",
            "1:",
            "adr x9, 2f",
            "blr x16",
            "2:",
            "brk #0xf123",
            in("x0") rec as u64,
            in("x1") ctx as u64,
            in("x2") first_chance,
            in("x3") u64::from(retry_on_doorbell),
            in("x8") ID_RAISE.load(Ordering::Acquire),
            in("x10") guest_rsp,
            in("x11") cpu_area as u64,
            in("x15") ID_CONTINUE.load(Ordering::Acquire),
            in("x16") DISPATCHER.load(Ordering::Acquire),
            options(noreturn),
        );
    }
}

/// Leave simulation on `guest_rsp` and resume `ctx` (an `ARM64_NT_CONTEXT`
/// for a non-EC x64 target, spec §5.5). Wine parks the thread on the pending
/// suspend and later resumes `ctx` through `BeginSimulation`.
///
/// # Safety
/// `ctx` is a complete native context, `cpu_area` this thread's CPU area.
pub unsafe fn nt_continue_guest(ctx: *mut u8, guest_rsp: u64, cpu_area: *mut u8) -> ! {
    // SAFETY: as in `nt_raise_guest`.
    unsafe {
        asm!(
            "mov sp, x10",
            "strb wzr, [x11]",
            "adr x9, 2f",
            "blr x16",
            "2:",
            "brk #0xf124",
            in("x0") ctx as u64,
            in("x1") 0u64,
            in("x8") ID_CONTINUE.load(Ordering::Acquire),
            in("x10") guest_rsp,
            in("x11") cpu_area as u64,
            in("x16") DISPATCHER.load(Ordering::Acquire),
            options(noreturn),
        );
    }
}

/// Resume `ctx` (an `ARM64_NT_CONTEXT`). Returns only on failure.
///
/// # Safety
/// `ctx` is a complete native context to continue.
pub unsafe fn nt_continue(ctx: *mut u8) -> NTSTATUS {
    let st: u64;
    // SAFETY: Wine's syscall ABI (x8 = id, x9 = return address, args in
    // x0..); the dispatcher preserves the callee-saved registers.
    unsafe {
        asm!(
            "adr x9, 2f",
            "blr x16",
            "2:",
            inout("x0") ctx as u64 => st,
            in("x1") 0u64,
            in("x8") ID_CONTINUE.load(Ordering::Acquire),
            in("x16") DISPATCHER.load(Ordering::Acquire),
            clobber_abi("C"),
        );
    }
    st as u32 as NTSTATUS
}
