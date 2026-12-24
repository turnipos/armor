//! `libarm64ecarmor.dll`: Armor as Wine's ARM64EC emulator. Wine loads it for x64 processes
//! (`HKLM\Software\Microsoft\Wow64\amd64`), reads its four code labels (`BeginSimulation`, `ExitToX64`,
//! `DispatchJump`, `RetToEntryThunk`) and calls its 16 `BTCpu64*` exports; Armor then translates and runs the
//! process's x64 code (`ec.rs`) on `armor-runtime` with a Wine host (`armor.rs`).
//!
//! `no_std`, no CRT, `ntdll.dll` its only import (raw-dylib through the `ntdll!` macro), 0 `__chkstk`; the
//! design is in `docs/runtime.md`.
//!
//! Modes (`ARMOR_SHIM`, read at `ProcessInit`):
//! - `armor` (the default of the `default-armor` drop-in build): Armor runs the x64 code.
//! - `probe`: load, log `ProcessInit` and the feature queries, then fail `ThreadInit` (a load test).
//! - With the `proxy` feature only (dev builds that statically import `libarm64ecfex.dll`): `proxy` forwards
//!   every export to FEX and counts calls; `fast` also points ntdll's CHPE dispatch slots at FEX.
//!
//! `ARMOR_SHIM_QUIET=1`: only failures and the exit table. `ARMOR_SHIM_DUMP=secs`: an export-call counter table
//! every `secs` seconds. `ARMOR_SHIM_TARGET`: the DLL a proxy build forwards to.
#![no_std]
#![allow(non_snake_case, clippy::missing_safety_doc)]

#[cfg(all(feature = "forward-data", not(feature = "proxy")))]
compile_error!("forward-data forwards to libarm64ecfex.dll: it needs the proxy feature");

use core::arch::asm;
#[cfg(not(feature = "forward-data"))]
use core::arch::global_asm;
use core::ffi::c_void;
use core::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed,
};

type NTSTATUS = i32;
type HANDLE = *mut c_void;
type PVOID = *mut c_void;

const STATUS_SUCCESS: NTSTATUS = 0;
const STATUS_NOT_IMPLEMENTED: NTSTATUS = 0xC000_0002_u32 as i32;
#[cfg(not(feature = "proxy"))]
const STATUS_NOT_SUPPORTED: NTSTATUS = 0xC000_00BB_u32 as i32;
#[cfg(feature = "proxy")]
const STATUS_ENTRYPOINT_NOT_FOUND: NTSTATUS = 0xC000_0139_u32 as i32;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        unsafe { asm!("brk #0xf11e") }
    }
}

#[repr(C)]
struct UnicodeString {
    len: u16,
    max: u16,
    buf: *const u16,
}
#[repr(C)]
struct IoStatusBlock {
    status: usize,
    info: usize,
}

/// ntdll functions as this DLL must call them: through their native ARM64EC bodies, never through the export.
///
/// An ARM64EC import of an ntdll export runs Wine's call checker on every call (`__icall_helper_arm64ec` →
/// `__os_arm64x_dispatch_icall`). The export is an x64 syscall stub or fast-forward sequence, which the checker
/// follows to the EC body only while its bytes are intact. Once a game hooks it (an inline `jmp`), the checker
/// picks the exit thunk, which calls this DLL's `__os_arm64x_dispatch_call_no_redirect`: Wine fills that slot when
/// it maps the emulator DLL, before `ExitToX64` exists, so it is 0. MH Rise hooks `NtQueryVirtualMemory`, and
/// `ARMOR_SAMPLE_RIP=1`'s lookups called address 0 from the exit thunk (`+0x15318c`). Each function declared here
/// resolves its export once through ntdll's CHPE redirection table ([`ntdll_ec`]) and calls that EC body, so a
/// hook neither crashes Armor nor runs as x64 inside it. FEX does the same with its own call checker
/// (`Source/Windows/ARM64EC/Module.cpp:182-225`, `Module.S:150-170`). Every `raw-dylib` import goes through here
/// (`tools/gate.sh` checks).
macro_rules! ntdll {
    ($($(#[$m:meta])* $vis:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)?;)*) => {$(
        $(#[$m])*
        #[allow(non_snake_case, clippy::too_many_arguments)]
        $vis unsafe fn $name($($a: $t),*) $(-> $r)? {
            #[link(name = "ntdll", kind = "raw-dylib")]
            unsafe extern "system" {
                fn $name($($a: $t),*) $(-> $r)?;
            }
            static EC: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            let f = $crate::ntdll_ec(&EC, stringify!($name), $name as *const () as usize);
            // SAFETY: `f` is the import or the EC body the import's checker would reach: same signature and ABI.
            let f: unsafe extern "system" fn($($t),*) $(-> $r)? = unsafe { core::mem::transmute(f) };
            // SAFETY: the caller's contract for this ntdll function.
            unsafe { f($($a),*) }
        }
    )*};
}

/// The EC body of ntdll export `name` for [`ntdll!`], cached in `slot`: the CHPE redirection target of the export
/// (or the export itself when it is EC code). `import` before `syscall::init` found ntdll, or when neither is EC
/// code; that is not cached, so a later call can still resolve.
fn ntdll_ec(slot: &AtomicUsize, name: &str, import: usize) -> usize {
    let f = slot.load(Relaxed);
    if f != 0 {
        return f;
    }
    let nt = syscall::ntdll_base();
    if nt == 0 {
        return import;
    }
    // SAFETY: `nt` is ntdll's image base (mapped for the life of the process); `find_export` and `redirect` read
    // its export directory and CHPE metadata, which hooks on the code don't touch.
    let ec = match unsafe { find_export(nt, name) } {
        0 | usize::MAX => 0,
        p => unsafe { redirect(nt, p) },
    };
    if ec == 0 || !ec::is_ec_code(ec as u64) {
        return import;
    }
    slot.store(ec, Relaxed);
    ec
}

ntdll! {
    fn NtWriteFile(h: HANDLE, ev: HANDLE, apc: PVOID, ctx: PVOID, iosb: *mut IoStatusBlock, buf: *const c_void,
                   len: u32, off: *const i64, key: *const u32) -> NTSTATUS;
    fn LdrGetDllHandle(path: *const u16, flags: u32, name: *const UnicodeString, base: *mut HANDLE) -> NTSTATUS;
    fn RtlQueryEnvironmentVariable_U(env: PVOID, name: *const UnicodeString, value: *mut UnicodeString) -> NTSTATUS;
    fn NtProtectVirtualMemory(p: HANDLE, addr: *mut PVOID, size: *mut usize, prot: u32, old: *mut u32) -> NTSTATUS;
}

// The proxy's load-time dependency on FEX: ordinal 4 = BTCpu64NotifyNonImageViews (a DATA ULONG; ordinals follow the
// alphabetical .def order of FEX 2611). Imported by ordinal so its symbol can't clash with our own exports.
#[cfg(feature = "proxy")]
#[link(name = "libarm64ecfex", kind = "raw-dylib")]
unsafe extern "C" {
    #[link_ordinal(4)]
    static FEX_NIV: u32;
}

// ---------------------------------------------------------------------------------------------------------------
// tiny helpers (no CRT): wide literals, a stack text buffer, stderr through NtWriteFile

macro_rules! w {
    ($s:literal) => {{
        const S: &[u8] = $s.as_bytes();
        const W: [u16; S.len() + 1] = {
            let mut w = [0u16; S.len() + 1];
            let mut i = 0;
            while i < S.len() {
                w[i] = S[i] as u16;
                i += 1;
            }
            w
        };
        &W
    }};
}

fn ustr(w: &[u16]) -> UnicodeString {
    let n = w.iter().position(|&c| c == 0).unwrap_or(w.len());
    UnicodeString {
        len: (n * 2) as u16,
        max: (n * 2) as u16,
        buf: w.as_ptr(),
    }
}

struct Buf {
    b: [u8; 256],
    n: usize,
}
impl Buf {
    fn new() -> Self {
        Buf { b: [0; 256], n: 0 }
    }
    fn s(&mut self, s: &str) -> &mut Self {
        for &c in s.as_bytes() {
            if self.n < self.b.len() {
                self.b[self.n] = c;
                self.n += 1;
            }
        }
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
        for &c in &t[i..] {
            if self.n < self.b.len() {
                self.b[self.n] = c;
                self.n += 1;
            }
        }
        self
    }
    fn x(&mut self, v: u64) -> &mut Self {
        self.s("0x");
        let mut started = false;
        for sh in (0..16).rev() {
            let nib = ((v >> (sh * 4)) & 0xf) as u8;
            if nib != 0 || started || sh == 0 {
                started = true;
                if self.n < self.b.len() {
                    self.b[self.n] = if nib < 10 {
                        b'0' + nib
                    } else {
                        b'a' + nib - 10
                    };
                    self.n += 1;
                }
            }
        }
        self
    }
    fn out(&mut self) {
        self.s("\n");
        log_bytes(&self.b[..self.n]);
    }
}

#[inline(always)]
fn teb() -> usize {
    let t: usize;
    unsafe { asm!("mov {}, x18", out(reg) t, options(nomem, nostack, preserves_flags)) };
    t
}

fn stderr_handle() -> HANDLE {
    // TEB->Peb (0x60) -> ProcessParameters (0x20) -> StdErrorHandle (0x30)
    unsafe {
        let peb = *((teb() + 0x60) as *const usize);
        let pp = *((peb + 0x20) as *const usize);
        if pp == 0 {
            return core::ptr::null_mut();
        }
        *((pp + 0x30) as *const HANDLE)
    }
}

fn log_bytes(b: &[u8]) {
    if syscall::dbg_write(b) {
        return;
    }
    // Before `syscall::init`, or no `__wine_dbg_write`: the stderr handle.
    let h = stderr_handle();
    if h.is_null() {
        return;
    }
    let mut iosb = IoStatusBlock { status: 0, info: 0 };
    unsafe {
        NtWriteFile(
            h,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            &mut iosb,
            b.as_ptr().cast(),
            b.len() as u32,
            core::ptr::null(),
            core::ptr::null(),
        );
    }
}

fn pid() -> u64 {
    unsafe { *((teb() + 0x40) as *const u64) } // TEB->ClientId.UniqueProcess
}
fn tid() -> u64 {
    unsafe { *((teb() + 0x48) as *const u64) } // TEB->ClientId.UniqueThread
}

/// `(pid, image basename)` for `ARMOR_STATS` (`Host::process`):
/// `TEB->ClientId` and `ProcessParameters->ImagePathName` (+0x60).
pub(crate) fn process() -> (u64, alloc::string::String) {
    // SAFETY: TEB->Peb->ProcessParameters, normalized by the loader before
    // any emulator call; ImagePathName is a UNICODE_STRING (length in bytes).
    let path: &[u16] = unsafe {
        let peb = *((teb() + 0x60) as *const usize);
        let pp = *((peb + 0x20) as *const usize);
        let buf = if pp == 0 {
            core::ptr::null()
        } else {
            *((pp + 0x68) as *const *const u16)
        };
        if buf.is_null() {
            &[]
        } else {
            core::slice::from_raw_parts(buf, *((pp + 0x60) as *const u16) as usize / 2)
        }
    };
    (pid(), armor_runtime::host::image_token(path))
}

fn line(tag: &str) -> Buf {
    let mut b = Buf::new();
    b.s("armorshim[").d(pid()).s(":").d(tid()).s("] ").s(tag);
    b
}

/// Reads an env var into `out` (ASCII); returns its length or None.
fn env(name: &[u16], out: &mut [u16; 64]) -> Option<usize> {
    let n = ustr(name);
    let mut v = UnicodeString {
        len: 0,
        max: (out.len() * 2) as u16,
        buf: out.as_mut_ptr(),
    };
    let st = unsafe { RtlQueryEnvironmentVariable_U(core::ptr::null_mut(), &n, &mut v) };
    if st != 0 {
        None
    } else {
        Some(v.len as usize / 2)
    }
}
use armor_arm64ec_pure::access::commit_sets_protection;
use armor_arm64ec_pure::path::{BIN_CLASSES, bin_class, bin_hot_cap, env_is};
/// Environment variable `name` as ASCII (`None` when unset, longer than 255
/// UTF-16 units or not ASCII): the getter `armor_runtime::knobs` reads.
pub(crate) fn env_string(name: &str) -> Option<alloc::string::String> {
    let mut wname = [0u16; 64];
    if name.len() >= wname.len() {
        return None;
    }
    for (d, b) in wname.iter_mut().zip(name.bytes()) {
        *d = b as u16;
    }
    let mut out = [0u16; 256];
    let n = ustr(&wname);
    let mut v = UnicodeString {
        len: 0,
        max: (out.len() * 2) as u16,
        buf: out.as_mut_ptr(),
    };
    // SAFETY: `n` and `v` describe live, correctly sized buffers.
    let st = unsafe { RtlQueryEnvironmentVariable_U(core::ptr::null_mut(), &n, &mut v) };
    if st != 0 {
        return None;
    }
    out[..v.len as usize / 2]
        .iter()
        .map(|&u| (u < 0x80).then_some(u as u8 as char))
        .collect()
}

// No CRT: fast ARM64 16-byte-stride mem* symbols LLVM may emit, written with
// inline asm so LLVM cannot optimize them into self-recursive calls while rustc
// emits the ARM64EC `#memcpy`/`#memmove`/`#memset`/`#memcmp` EC symbols.
#[unsafe(no_mangle)]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memcpy(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    unsafe {
        asm!(
            "cmp {n}, #16",
            "b.lo 2f",
            "1:",
            "ldp x4, x5, [{s}], #16",
            "stp x4, x5, [{d}], #16",
            "sub {n}, {n}, #16",
            "cmp {n}, #16",
            "b.hs 1b",
            "2:",
            "cbz {n}, 4f",
            "3:",
            "ldrb w4, [{s}], #1",
            "strb w4, [{d}], #1",
            "subs {n}, {n}, #1",
            "b.ne 3b",
            "4:",
            d = inout(reg) d => _,
            s = inout(reg) s => _,
            n = inout(reg) n => _,
            out("x4") _,
            out("x5") _,
            options(nostack),
        );
    }
    d
}
#[unsafe(no_mangle)]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memmove(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    unsafe {
        asm!(
            "cmp {d}, {s}",
            "b.hi 10f",
            "cmp {n}, #16",
            "b.lo 2f",
            "1:",
            "ldp x4, x5, [{s}], #16",
            "stp x4, x5, [{d}], #16",
            "sub {n}, {n}, #16",
            "cmp {n}, #16",
            "b.hs 1b",
            "2:",
            "cbz {n}, 4f",
            "3:",
            "ldrb w4, [{s}], #1",
            "strb w4, [{d}], #1",
            "subs {n}, {n}, #1",
            "b.ne 3b",
            "4:",
            "b 20f",
            "10:",
            "add {d}, {d}, {n}",
            "add {s}, {s}, {n}",
            "cmp {n}, #16",
            "b.lo 12f",
            "11:",
            "ldp x4, x5, [{s}, #-16]!",
            "stp x4, x5, [{d}, #-16]!",
            "sub {n}, {n}, #16",
            "cmp {n}, #16",
            "b.hs 11b",
            "12:",
            "cbz {n}, 20f",
            "13:",
            "ldrb w4, [{s}, #-1]!",
            "strb w4, [{d}, #-1]!",
            "subs {n}, {n}, #1",
            "b.ne 13b",
            "20:",
            d = inout(reg) d => _,
            s = inout(reg) s => _,
            n = inout(reg) n => _,
            out("x4") _,
            out("x5") _,
            options(nostack),
        );
    }
    d
}
#[unsafe(no_mangle)]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memset(d: *mut u8, c: i32, n: usize) -> *mut u8 {
    unsafe {
        asm!(
            "and x4, {c}, #0xff",
            "orr x4, x4, x4, lsl #8",
            "orr x4, x4, x4, lsl #16",
            "orr x4, x4, x4, lsl #32",
            "cmp {n}, #16",
            "b.lo 2f",
            "1:",
            "stp x4, x4, [{d}], #16",
            "sub {n}, {n}, #16",
            "cmp {n}, #16",
            "b.hs 1b",
            "2:",
            "cbz {n}, 4f",
            "3:",
            "strb w4, [{d}], #1",
            "subs {n}, {n}, #1",
            "b.ne 3b",
            "4:",
            d = inout(reg) d => _,
            c = in(reg) c as usize,
            n = inout(reg) n => _,
            out("x4") _,
            options(nostack),
        );
    }
    d
}
#[unsafe(no_mangle)]
#[allow(suspicious_runtime_symbol_definitions)]
pub unsafe extern "C" fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    let r: i32;
    unsafe {
        asm!(
            "cmp {n}, #8",
            "b.lo 2f",
            "1:",
            "ldr x4, [{a}]",
            "ldr x5, [{b}]",
            "cmp x4, x5",
            "b.ne 2f",
            "add {a}, {a}, #8",
            "add {b}, {b}, #8",
            "sub {n}, {n}, #8",
            "cmp {n}, #8",
            "b.hs 1b",
            "2:",
            "cbz {n}, 4f",
            "3:",
            "ldrb w4, [{a}], #1",
            "ldrb w5, [{b}], #1",
            "subs {r:w}, w4, w5",
            "b.ne 5f",
            "subs {n}, {n}, #1",
            "b.ne 3b",
            "4:",
            "mov {r:w}, #0",
            "5:",
            a = inout(reg) a => _,
            b = inout(reg) b => _,
            n = inout(reg) n => _,
            r = out(reg) r,
            out("x4") _,
            out("x5") _,
            options(nostack),
        );
    }
    r
}

// ---------------------------------------------------------------------------------------------------------------
// PE helpers: exports (no forwarders), ARM64EC CHPE metadata and redirection (same lookup as Wine's
// arm64ec_redirect_ptr), all by hand so the shim needs nothing but the image bytes.

unsafe fn rd32(a: usize) -> u32 {
    unsafe { *(a as *const u32) }
}
unsafe fn data_dir(base: usize, idx: usize) -> (usize, usize) {
    unsafe {
        let nt = base + rd32(base + 0x3c) as usize;
        let dd = nt + 0x88 + idx * 8; // OptionalHeader64.DataDirectory
        (rd32(dd) as usize, rd32(dd + 4) as usize)
    }
}
unsafe fn cstr_eq(p: usize, name: &str) -> bool {
    unsafe {
        let b = name.as_bytes();
        for (i, &c) in b.iter().enumerate() {
            if *((p + i) as *const u8) != c {
                return false;
            }
        }
        *((p + b.len()) as *const u8) == 0
    }
}
/// Export address by name (0 = missing; usize::MAX = a forwarder string).
unsafe fn find_export(base: usize, name: &str) -> usize {
    unsafe {
        let (erva, esize) = data_dir(base, 0);
        if erva == 0 {
            return 0;
        }
        let ed = base + erva;
        let nnames = rd32(ed + 0x18) as usize;
        let funcs = base + rd32(ed + 0x1c) as usize;
        let names = base + rd32(ed + 0x20) as usize;
        let ords = base + rd32(ed + 0x24) as usize;
        for i in 0..nnames {
            if cstr_eq(base + rd32(names + i * 4) as usize, name) {
                let ord = *((ords + i * 2) as *const u16) as usize;
                let f = rd32(funcs + ord * 4) as usize;
                if f >= erva && f < erva + esize {
                    return usize::MAX;
                }
                return base + f;
            }
        }
        0
    }
}
unsafe fn chpe_metadata(base: usize) -> usize {
    unsafe {
        let (lrva, _) = data_dir(base, 10);
        if lrva == 0 || rd32(base + lrva) <= 200 + 8 {
            return 0;
        }
        *((base + lrva + 200) as *const usize) // IMAGE_LOAD_CONFIG_DIRECTORY64.CHPEMetadataPointer
    }
}
unsafe fn redirect(base: usize, p: usize) -> usize {
    unsafe {
        let m = chpe_metadata(base);
        if m == 0 || p == 0 {
            return p;
        }
        let map = base + rd32(m + 16) as usize; // RedirectionMetadata
        let cnt = rd32(m + 52) as isize; // RedirectionMetadataCount
        let rva = (p - base) as u32;
        let (mut lo, mut hi) = (0isize, cnt - 1);
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let src = rd32(map + mid as usize * 8);
            if src == rva {
                return base + rd32(map + mid as usize * 8 + 4) as usize;
            }
            if src < rva {
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        p
    }
}

// ---------------------------------------------------------------------------------------------------------------
// counters and FEX entry points

const N: usize = 17;
#[derive(Clone, Copy)]
#[repr(usize)]
enum F {
    ProcessInit,
    ProcessTerm,
    ThreadInit,
    ThreadTerm,
    ResetToConsistentState,
    NotifyMemoryAlloc,
    NotifyMemoryFree,
    NotifyMemoryProtect,
    NotifyMapViewOfSection,
    NotifyUnmapViewOfSection,
    FlushInstructionCacheHeavy,
    BTCpu64FlushInstructionCache,
    BTCpu64NotifyMemoryDirty,
    BTCpu64NotifyMemoryWrite,
    BTCpu64NotifyReadFile,
    BTCpu64IsProcessorFeaturePresent,
    UpdateProcessorInformation,
}
const NAMES: [&str; N] = [
    "ProcessInit",
    "ProcessTerm",
    "ThreadInit",
    "ThreadTerm",
    "ResetToConsistentState",
    "NotifyMemoryAlloc",
    "NotifyMemoryFree",
    "NotifyMemoryProtect",
    "NotifyMapViewOfSection",
    "NotifyUnmapViewOfSection",
    "FlushInstructionCacheHeavy",
    "BTCpu64FlushInstructionCache",
    "BTCpu64NotifyMemoryDirty",
    "BTCpu64NotifyMemoryWrite",
    "BTCpu64NotifyReadFile",
    "BTCpu64IsProcessorFeaturePresent",
    "UpdateProcessorInformation",
];
static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static FEX: [AtomicUsize; N] = [const { AtomicUsize::new(0) }; N];
static PROBE: AtomicBool = AtomicBool::new(false);
static QUIET: AtomicBool = AtomicBool::new(false);
static FAST: AtomicBool = AtomicBool::new(false);
static PRINTED: AtomicBool = AtomicBool::new(false);

/// Wine builds with the non-image-view notification patch (`docs/runtime.md`) read this before reporting non-image
/// views; mirrored from FEX at ProcessInit in proxy builds.
#[unsafe(no_mangle)]
pub static BTCpu64NotifyNonImageViews: AtomicU32 = AtomicU32::new(0);

// DATA exports: code labels Wine reads by address. Each counts (LSE stadd, x16/x17 only: IP0/IP1 are free at every
// call site of these dispatchers) and branches to FEX's label, leaving x0-x15, lr, sp and flags untouched.
#[unsafe(no_mangle)]
#[used]
static ARMOR_T_BeginSimulation: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_T_ExitToX64: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_T_DispatchJump: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_T_RetToEntryThunk: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_C_BeginSimulation: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_C_ExitToX64: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_C_DispatchJump: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
#[used]
static ARMOR_C_RetToEntryThunk: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
#[used]
static ARMOR_NO_TRAMP_COUNT: AtomicU32 = AtomicU32::new(0);

#[cfg(not(feature = "forward-data"))]
macro_rules! tramp {
    ($name:literal) => {
        concat!(
            ".balign 16\n.globl ",
            $name,
            "\n",
            $name,
            ":\n",
            "  adrp x16, ARMOR_NO_TRAMP_COUNT\n",
            "  ldr w17, [x16, :lo12:ARMOR_NO_TRAMP_COUNT]\n",
            "  cbnz w17, 2f\n",
            "  adrp x16, ARMOR_C_",
            $name,
            "\n",
            "  add x16, x16, :lo12:ARMOR_C_",
            $name,
            "\n",
            "  mov x17, #1\n",
            "  stadd x17, [x16]\n",
            "2:\n",
            "  adrp x16, ARMOR_T_",
            $name,
            "\n",
            "  ldr x16, [x16, :lo12:ARMOR_T_",
            $name,
            "]\n",
            "  cbz x16, 1f\n",
            "  br x16\n",
            "1: brk #0xf11f\n"
        )
    };
}
#[cfg(not(feature = "forward-data"))]
global_asm!(
    ".arch_extension lse",
    ".text",
    tramp!("BeginSimulation"),
    tramp!("ExitToX64"),
    tramp!("DispatchJump"),
    tramp!("RetToEntryThunk"),
);

#[inline(always)]
fn hit(f: F) -> usize {
    COUNT[f as usize].fetch_add(1, Relaxed);
    FEX[f as usize].load(Relaxed)
}

// ---------------------------------------------------------------------------------------------------------------
// exports

#[unsafe(no_mangle)]
pub unsafe extern "system" fn ProcessInit() -> NTSTATUS {
    COUNT[F::ProcessInit as usize].fetch_add(1, Relaxed);
    let mut v = [0u16; 64];
    let mode = env(w!("ARMOR_SHIM"), &mut v);
    let mode_s: &[u16] = match mode {
        Some(n) => &v[..n],
        None => &[],
    };
    let use_armor = env_is(mode_s, "armor") || (cfg!(feature = "default-armor") && mode.is_none());
    PROBE.store(env_is(mode_s, "probe"), Relaxed);
    FAST.store(env_is(mode_s, "fast"), Relaxed);
    let mut dv = [0u16; 64];
    let dump_env = env(w!("ARMOR_SHIM_DUMP"), &mut dv);
    if let Some(n) = dump_env {
        let secs = dv[..n].iter().fold(0u64, |a, &c| {
            if (b'0' as u16..=b'9' as u16).contains(&c) {
                a * 10 + (c - b'0' as u16) as u64
            } else {
                a
            }
        });
        DUMP_EVERY.store(secs * 10_000_000, Relaxed);
        DUMP_NEXT.store(now_100ns() + secs * 10_000_000, Relaxed);
    }
    let mut q = [0u16; 64];
    let quiet = match env(w!("ARMOR_SHIM_QUIET"), &mut q) {
        Some(n) => env_is(&q[..n], "1"),
        None => cfg!(feature = "default-armor") && dump_env.is_none(),
    };
    QUIET.store(quiet, Relaxed);
    if !quiet || PROBE.load(Relaxed) {
        let mut b = line("ProcessInit: rust arm64ec emulator dll loaded, mode=");
        b.s(if PROBE.load(Relaxed) {
            "probe"
        } else if FAST.load(Relaxed) {
            "fast"
        } else if use_armor {
            "armor"
        } else {
            "proxy"
        });
        b.s(" self=").x(ProcessInit as *const () as usize as u64);
        b.out();
    }
    if PROBE.load(Relaxed) {
        return STATUS_SUCCESS;
    }
    let mut tv = [0u16; 64];
    if let Some(n) = env(w!("ARMOR_TRACE"), &mut tv) {
        let v = tv[..n].iter().fold(0usize, |a, &c| {
            a * 10 + c.saturating_sub(b'0' as u16) as usize % 10
        });
        ec::TRACE.store(v, Relaxed);
    }
    if use_armor {
        let knobs = armor_runtime::knobs::Knobs::from_env(&env_string);
        if let Some(host) = armor_boot(quiet, &knobs) {
            match ec::process_init(host, &knobs) {
                Ok(e) => {
                    ARMOR_NO_TRAMP_COUNT.store(1, Relaxed);
                    ARMOR_T_BeginSimulation.store(e.begin_simulation, Relaxed);
                    ARMOR_T_ExitToX64.store(e.exit_to_x64, Relaxed);
                    ARMOR_T_DispatchJump.store(e.dispatch_jump, Relaxed);
                    ARMOR_T_RetToEntryThunk.store(e.ret_to_entry_thunk, Relaxed);
                    // Route ntdll and every later-loaded module straight to Armor's
                    // fast dispatch entries, skipping the counting trampolines.
                    patch_ntdll_dispatch(quiet);
                    // Wine builds with non-image-view notifications (docs/runtime.md) report non-image views only when this is nonzero; there is no FEX to
                    // mirror it from here, and non-PE code views (JIT, shared memory) must reach NotifyUnmapViewOfSection.
                    BTCpu64NotifyNonImageViews.store(1, Ordering::Release);
                    ARMOR.store(true, Relaxed);
                    if !quiet {
                        line("armor: running x64 code on Armor").out();
                    }
                    return STATUS_SUCCESS;
                }
                Err(e) => line("armor: ").s(e).s(FALLBACK).out(),
            }
        }
    }

    // Armor did not take over: FEX (proxy build) or a clean failure (standalone build).
    #[cfg(feature = "proxy")]
    {
        fex_forward(quiet)
    }
    #[cfg(not(feature = "proxy"))]
    {
        let why = if use_armor {
            "armor init failed, see above"
        } else {
            "ARMOR_SHIM selects a FEX mode"
        };
        line("armor: standalone build cannot fall back to FEX (")
            .s(why)
            .s("), failing ProcessInit")
            .out();
        STATUS_NOT_SUPPORTED
    }
}

/// Proxy build: take over the statically imported FEX and forward to it.
#[cfg(feature = "proxy")]
fn fex_forward(quiet: bool) -> NTSTATUS {
    let mut t = [0u16; 64];
    let target: &[u16] = match env(w!("ARMOR_SHIM_TARGET"), &mut t) {
        Some(n) => {
            t[n] = 0;
            &t[..=n]
        }
        None => w!("libarm64ecfex.dll"),
    };
    let name = ustr(target);
    let mut h: HANDLE = core::ptr::null_mut();
    // The target is a static import (see FEX_NIV), so Wine's load_dll(shim) already mapped it with imports resolved
    // and without DllMain, exactly as it loads an emulator. Loading it here would run its DllMain (an x64 export
    // thunk) before any emulator exists: EXCEPTION_ILLEGAL_INSTRUCTION.
    let st = unsafe { LdrGetDllHandle(core::ptr::null(), 0, &name, &mut h) };
    if st != 0 {
        line("getting the target failed status=")
            .x(st as u32 as u64)
            .out();
        return st;
    }
    let base = h as usize;
    for (i, n) in NAMES.iter().enumerate() {
        let p = unsafe { find_export(base, n) };
        if p == 0 || p == usize::MAX {
            if *n == "BTCpu64NotifyMemoryWrite" {
                continue;
            }
            line("target lacks export ").s(n).out();
            return STATUS_ENTRYPOINT_NOT_FOUND;
        }
        FEX[i].store(unsafe { redirect(base, p) }, Relaxed);
    }
    let data = [
        ("BeginSimulation", &ARMOR_T_BeginSimulation, true),
        ("ExitToX64", &ARMOR_T_ExitToX64, false),
        ("DispatchJump", &ARMOR_T_DispatchJump, false),
        ("RetToEntryThunk", &ARMOR_T_RetToEntryThunk, false),
    ];
    for (n, slot, redir) in data {
        let p = unsafe { find_export(base, n) };
        if p == 0 || p == usize::MAX {
            line("target lacks DATA export ").s(n).out();
            return STATUS_ENTRYPOINT_NOT_FOUND;
        }
        // Wine redirects BeginSimulation only (GET_PTR); the other three it takes as is.
        slot.store(
            if redir {
                unsafe { redirect(base, p) }
            } else {
                p
            },
            Relaxed,
        );
    }
    let niv = unsafe { find_export(base, "BTCpu64NotifyNonImageViews") };
    BTCpu64NotifyNonImageViews.store(
        if niv != 0 && niv != usize::MAX {
            unsafe { rd32(niv) }
        } else {
            0
        },
        Relaxed,
    );
    if niv != core::ptr::addr_of!(FEX_NIV) as usize {
        line("static import (ordinal 4) is not the target's BTCpu64NotifyNonImageViews").out();
        return STATUS_ENTRYPOINT_NOT_FOUND;
    }
    if !quiet {
        line("loaded target base=")
            .x(base as u64)
            .s(" ProcessInit=")
            .x(FEX[0].load(Relaxed) as u64)
            .s(" ExitToX64=")
            .x(ARMOR_T_ExitToX64.load(Relaxed) as u64)
            .s(" NotifyNonImageViews=")
            .d(BTCpu64NotifyNonImageViews.load(Relaxed) as u64)
            .out();
    }
    if FAST.load(Relaxed) {
        patch_ntdll_dispatch(quiet);
    }

    let f: unsafe extern "system" fn() -> NTSTATUS =
        unsafe { core::mem::transmute(FEX[F::ProcessInit as usize].load(Relaxed)) };
    let st = unsafe { f() };
    if !quiet {
        line("target ProcessInit status=").x(st as u32 as u64).out();
    }
    st
}

/// `fast` mode: point ntdll's own CHPE dispatch slots (the globals Wine copies into every module it loads later)
/// straight at FEX's labels.
#[inline(never)]
fn patch_ntdll_dispatch(quiet: bool) {
    let name = ustr(w!("ntdll.dll"));
    let mut h: HANDLE = core::ptr::null_mut();
    if unsafe { LdrGetDllHandle(core::ptr::null(), 0, &name, &mut h) } != 0 {
        line("fast: no ntdll handle").out();
        return;
    }
    let nt = h as usize;
    let m = unsafe { chpe_metadata(nt) };
    if m == 0 {
        line("fast: ntdll has no CHPE metadata").out();
        return;
    }
    // (metadata field offset, FEX label, our trampoline)
    let slots = [
        (
            20usize,
            ARMOR_T_ExitToX64.load(Relaxed),
            "dispatch_call_no_redirect",
        ),
        (24, ARMOR_T_RetToEntryThunk.load(Relaxed), "dispatch_ret"),
        (72, ARMOR_T_DispatchJump.load(Relaxed), "dispatch_fptr"),
    ];
    for (off, val, nm) in slots {
        let rva = unsafe { rd32(m + off) } as usize;
        if rva == 0 {
            continue;
        }
        let addr = nt + rva;
        let mut pa = addr as PVOID;
        let mut sz = 8usize;
        let mut old = 0u32;
        let cur = unsafe { NtCurrentProcess() };
        unsafe {
            NtProtectVirtualMemory(
                cur, &mut pa, &mut sz, 0x04, /* PAGE_READWRITE */
                &mut old,
            )
        };
        let prev = unsafe { core::ptr::replace(addr as *mut usize, val) };
        let mut pa = addr as PVOID;
        let mut sz = 8usize;
        unsafe { NtProtectVirtualMemory(cur, &mut pa, &mut sz, old, &mut old) };
        if !quiet {
            line("fast: ntdll __os_arm64x_")
                .s(nm)
                .s(" ")
                .x(prev as u64)
                .s(" -> ")
                .x(val as u64)
                .out();
        }
    }
}

#[allow(non_snake_case)]
unsafe fn NtCurrentProcess() -> HANDLE {
    usize::MAX as HANDLE
}

/// `ARMOR_SHIM_DUMP=secs`: counters every `secs` (checked on the memory/mapping notifications, so a killed game still
/// leaves numbers). Time from KUSER_SHARED_DATA.InterruptTime (100 ns units).
static DUMP_EVERY: AtomicU64 = AtomicU64::new(0);
static DUMP_NEXT: AtomicU64 = AtomicU64::new(0);
fn now_100ns() -> u64 {
    // SAFETY: KUSER_SHARED_DATA (0x7ffe_0000) is always mapped read-only in Windows/Wine processes.
    unsafe { core::ptr::read_volatile(0x7ffe_0008 as *const u64) }
}

/// Logical CPU count from `KUSER_SHARED_DATA.ActiveProcessorCount` (+0x3c0),
/// falling back to `PEB64.NumberOfProcessors` (+0xb8), clamped to `1..=255`.
pub(crate) fn host_cpu_count() -> u8 {
    // SAFETY: KUSER_SHARED_DATA (+0x3c0) and the current thread's TEB64->PEB64 (+0xb8)
    // are mapped for the lifetime of the Windows/Wine process.
    let n = unsafe {
        let kusd = core::ptr::read_volatile(0x7ffe_03c0 as *const u32);
        if kusd != 0 {
            kusd
        } else {
            let t = teb();
            let peb = if t != 0 {
                *((t + 0x60) as *const usize)
            } else {
                0
            };
            if peb != 0 {
                *((peb + 0xb8) as *const u32)
            } else {
                1
            }
        }
    };
    n.clamp(1, 255) as u8
}
#[inline(always)]
fn maybe_dump() {
    let every = DUMP_EVERY.load(Relaxed);
    if every == 0 {
        return;
    }
    let t = now_100ns();
    let next = DUMP_NEXT.load(Relaxed);
    if t >= next
        && DUMP_NEXT
            .compare_exchange(next, t + every, Relaxed, Relaxed)
            .is_ok()
    {
        let mut b = Buf::new();
        b.s("periodic t=").d(t / 10_000_000).s("s");
        let n = b.n;
        let s = core::str::from_utf8(&b.b[..n]).unwrap_or("periodic");
        dump(s);
    }
}

fn print_counts(tag: &str) {
    if cfg!(feature = "default-armor") && QUIET.load(Relaxed) && DUMP_EVERY.load(Relaxed) == 0 {
        return;
    }
    if PRINTED.swap(true, Relaxed) {
        return;
    }
    dump(tag);
}

fn dump(tag: &str) {
    line("call counts at ").s(tag).s(":").out();
    let fl = ARMOR.load(Relaxed);
    let per_thread = if fl { ec::data_counts() } else { [0; 4] };
    let data = [
        ("BeginSimulation", &ARMOR_C_BeginSimulation, per_thread[0]),
        ("ExitToX64", &ARMOR_C_ExitToX64, per_thread[1]),
        ("DispatchJump", &ARMOR_C_DispatchJump, per_thread[2]),
        ("RetToEntryThunk", &ARMOR_C_RetToEntryThunk, per_thread[3]),
    ];
    let mut total = 0u64;
    for (n, c, pt) in data {
        let v = c.load(Relaxed) + pt;
        total += v;
        line("  ").s(n).s(" (DATA) = ").d(v).out();
    }
    for i in 0..N {
        let v = COUNT[i].load(Relaxed);
        total += v;
        line("  ").s(NAMES[i]).s(" = ").d(v).out();
    }
    line("  total = ").d(total).out();
    if fl {
        ec::dump_stats();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn ProcessTerm(h: HANDLE, after: i32, st: NTSTATUS) {
    let f = hit(F::ProcessTerm);
    if after == 0 && diskio::is_self_process(h) {
        if ARMOR.load(Relaxed) {
            ec::stop_sampler();
            ec::save_disk_caches();
            ec::print_samples();
        }
        // Self-handle termination (`h != NULL`, e.g. direct `-1` or `.NET`
        // `Process.GetCurrentProcess().Kill()`) exits in kernel before
        // `ProcessTerm(after = 1)` can run.
        if !h.is_null() {
            print_counts("ProcessTerm(self)");
        }
    }
    if after != 0 {
        print_counts("ProcessTerm(after)");
    }
    if f != 0 {
        let f: unsafe extern "system" fn(HANDLE, i32, NTSTATUS) =
            unsafe { core::mem::transmute(f) };
        unsafe { f(h, after, st) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn ThreadInit() -> NTSTATUS {
    let f = hit(F::ThreadInit);
    if ARMOR.load(Relaxed) {
        return ec::thread_init();
    }
    if PROBE.load(Relaxed) {
        line("ThreadInit called; probe mode: failing with STATUS_NOT_IMPLEMENTED").out();
        print_counts("probe exit");
        return STATUS_NOT_IMPLEMENTED;
    }
    if f == 0 {
        return STATUS_NOT_IMPLEMENTED;
    }
    let f: unsafe extern "system" fn() -> NTSTATUS = unsafe { core::mem::transmute(f) };
    unsafe { f() }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn ThreadTerm(h: HANDLE, code: i32) -> NTSTATUS {
    let f = hit(F::ThreadTerm);
    if ARMOR.load(Relaxed) {
        return ec::thread_term(h);
    }
    if f == 0 {
        return STATUS_SUCCESS;
    }
    let f: unsafe extern "system" fn(HANDLE, i32) -> NTSTATUS = unsafe { core::mem::transmute(f) };
    unsafe { f(h, code) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn ResetToConsistentState(
    rec: PVOID,
    ctx: PVOID,
    arm: PVOID,
) -> NTSTATUS {
    let f = hit(F::ResetToConsistentState);
    if ARMOR.load(Relaxed) {
        return ec::reset_to_consistent_state(rec, ctx, arm);
    }
    if f == 0 {
        return STATUS_SUCCESS;
    }
    let f: unsafe extern "system" fn(PVOID, PVOID, PVOID) -> NTSTATUS =
        unsafe { core::mem::transmute(f) };
    unsafe { f(rec, ctx, arm) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn NotifyMemoryAlloc(
    a: PVOID,
    s: usize,
    ty: u32,
    prot: u32,
    after: i32,
    st: NTSTATUS,
) {
    let f = hit(F::NotifyMemoryAlloc);
    maybe_dump();
    if ARMOR.load(Relaxed) && !a.is_null() {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESET: u32 = 0x8_0000;
        // Pure MEM_RESERVE cannot alter any committed `vm_cacheable` mapping.
        if ty & (MEM_COMMIT | MEM_RESET) != 0 {
            syscall::vm_cache_invalidate_range_or_all(a as u64, s);
        }
        // A commit over committed pages is a protect Wine reports only here:
        // V8 flips its JIT pages W^X with `VirtualAlloc(MEM_COMMIT, prot)`
        // and rewrites them in between (FEX invalidates on it too,
        // `Source/Windows/ARM64EC/Module.cpp:1036-1050`). Before: only with
        // an address (a fresh allocation holds no code); after: also on
        // failure, to pair it.
        if commit_sets_protection(ty) {
            if after == 0 {
                ec::begin_commit(a as u64, s);
            } else {
                ec::end_commit(a as u64, s, st >= 0, prot);
            }
        } else if ty & MEM_RESET != 0 && after != 0 && st >= 0 {
            ec::invalidate(a as u64, s);
        }
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID, usize, u32, u32, i32, NTSTATUS) =
            unsafe { core::mem::transmute(f) };
        unsafe { f(a, s, ty, prot, after, st) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn NotifyMemoryFree(
    a: PVOID,
    s: usize,
    ty: u32,
    after: i32,
    st: NTSTATUS,
) {
    let f = hit(F::NotifyMemoryFree);
    maybe_dump();
    if ARMOR.load(Relaxed) {
        syscall::vm_cache_invalidate_range_or_all(a as u64, s);
        // Size 0 with MEM_RELEASE frees the whole allocation: measure it before Wine drops it (no Armor lock held).
        let len = if s == 0 && after == 0 && !a.is_null() {
            syscall::view_extent(a as u64) as usize
        } else {
            s
        };
        if after == 0 {
            ec::unregister_module_hints_free(a as u64, len);
            ec::release(a as u64, len);
        } else if st >= 0 {
            ec::invalidate(a as u64, len);
        }
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID, usize, u32, i32, NTSTATUS) =
            unsafe { core::mem::transmute(f) };
        unsafe { f(a, s, ty, after, st) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn NotifyMemoryProtect(
    a: PVOID,
    s: usize,
    prot: u32,
    after: i32,
    st: NTSTATUS,
) {
    let f = hit(F::NotifyMemoryProtect);
    maybe_dump();
    if ARMOR.load(Relaxed) {
        syscall::vm_cache_invalidate_range_or_all(a as u64, s);
        // Before: bump protect_pending and restore guest protection on
        // in-process calls so Wine reports it. After: drop protect_pending,
        // hold off re-protecting RX briefly for remote writable protects, and
        // drop translations on success.
        if after == 0 {
            ec::begin_protect(a as u64, s, prot);
        } else {
            ec::end_protect(a as u64, s, st >= 0, prot);
        }
        return;
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID, usize, u32, i32, NTSTATUS) =
            unsafe { core::mem::transmute(f) };
        unsafe { f(a, s, prot, after, st) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn NotifyMapViewOfSection(
    u1: PVOID,
    a: PVOID,
    u2: PVOID,
    s: usize,
    ty: u32,
    prot: u32,
) -> NTSTATUS {
    let f = hit(F::NotifyMapViewOfSection);
    maybe_dump();
    if ARMOR.load(Relaxed) {
        if matches!(prot & 0xff, 0x04 | 0x08 | 0x40 | 0x80) {
            ec::force_multi_thread();
        }
        syscall::vm_cache_invalidate_range_or_all(a as u64, s);
        if !a.is_null() {
            ec::register_module_hints(a as u64);
        }
        return STATUS_SUCCESS;
    }
    if f == 0 {
        return STATUS_SUCCESS;
    }
    let f: unsafe extern "system" fn(PVOID, PVOID, PVOID, usize, u32, u32) -> NTSTATUS =
        unsafe { core::mem::transmute(f) };
    unsafe { f(u1, a, u2, s, ty, prot) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn NotifyUnmapViewOfSection(a: PVOID, after: i32, st: NTSTATUS) {
    let f = hit(F::NotifyUnmapViewOfSection);
    maybe_dump();
    if ARMOR.load(Relaxed) {
        syscall::vm_cache_invalidate_alloc(a as u64);
        if !a.is_null() {
            if after == 0 {
                // Measure the view before Wine unmaps it (no Armor lock held), PE or not: JIT and shared-memory
                // code views are not registered modules, yet new code may be mapped at the same address.
                let len = syscall::view_extent(a as u64) as usize;
                ec::unregister_module_hints_at(a as u64);
                ec::release(a as u64, len);
                ec::invalidate(a as u64, len);
            } else if st >= 0 {
                ec::unregister_module_hints_at(a as u64);
            }
        }
        return;
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID, i32, NTSTATUS) = unsafe { core::mem::transmute(f) };
        unsafe { f(a, after, st) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn FlushInstructionCacheHeavy(a: *const c_void, s: usize) {
    let f = hit(F::FlushInstructionCacheHeavy);
    if ARMOR.load(Relaxed) {
        if a.is_null() && s == 0 {
            syscall::vm_cache_invalidate_all();
            ec::flush_all();
        } else {
            syscall::vm_cache_invalidate(a as u64, s);
            ec::flush_icache_range(a as u64, s);
        }
    }
    if f != 0 {
        let f: unsafe extern "system" fn(*const c_void, usize) = unsafe { core::mem::transmute(f) };
        unsafe { f(a, s) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn BTCpu64FlushInstructionCache(a: *const c_void, s: usize) {
    let f = hit(F::BTCpu64FlushInstructionCache);
    if ARMOR.load(Relaxed) {
        if a.is_null() && s == 0 {
            syscall::vm_cache_invalidate_all();
            ec::flush_all();
        } else {
            syscall::vm_cache_invalidate(a as u64, s);
            ec::flush_icache_range(a as u64, s);
        }
    }
    if f != 0 {
        let f: unsafe extern "system" fn(*const c_void, usize) = unsafe { core::mem::transmute(f) };
        unsafe { f(a, s) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn BTCpu64NotifyMemoryDirty(a: PVOID, s: usize) {
    let f = hit(F::BTCpu64NotifyMemoryDirty);
    if ARMOR.load(Relaxed) {
        // Memory writes do not alter `vm_cacheable` protections; if a page is
        // SMC-held RO, `ec::release` calls `syscall::protect` (which invalidates
        // `VM_CACHE`), or inside `drain()` `drain()` clears `VM_CACHE` on return.
        ec::release(a as u64, s);
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID, usize) = unsafe { core::mem::transmute(f) };
        unsafe { f(a, s) }
    }
}

/// Optional memory-write hook (self-process `NtWriteVirtualMemory` and Wine
/// write-notification patches): releases SMC holds and invalidates cached
/// translations and direct EC stubs for `[a, a + s)` without an extra fault.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn BTCpu64NotifyMemoryWrite(a: PVOID, s: usize) {
    let f = hit(F::BTCpu64NotifyMemoryWrite);
    if ARMOR.load(Relaxed) {
        // Same as `NotifyMemoryDirty`: SMC-held pages invalidate via `protect()`.
        ec::release(a as u64, s);
        return;
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID, usize) = unsafe { core::mem::transmute(f) };
        unsafe { f(a, s) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn BTCpu64NotifyReadFile(
    h: HANDLE,
    a: PVOID,
    s: usize,
    after: i32,
    st: NTSTATUS,
) {
    let f = hit(F::BTCpu64NotifyReadFile);
    if ARMOR.load(Relaxed) {
        // ReadFile does not alter VM protections (if a page is SMC-held RO,
        // `ec::release` calls `syscall::protect`, which invalidates VM_CACHE).
        if after == 0 {
            ec::release(a as u64, s);
        } else if st >= 0 {
            ec::invalidate(a as u64, s);
        }
    }
    if f != 0 {
        let f: unsafe extern "system" fn(HANDLE, PVOID, usize, i32, NTSTATUS) =
            unsafe { core::mem::transmute(f) };
        unsafe { f(h, a, s, after, st) }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn BTCpu64IsProcessorFeaturePresent(feature: u32) -> u8 {
    let f = hit(F::BTCpu64IsProcessorFeaturePresent);
    if ARMOR.load(Relaxed) {
        return ec::feature_present(feature) as u8;
    }
    if f == 0 {
        return 0;
    }
    let f: unsafe extern "system" fn(u32) -> u8 = unsafe { core::mem::transmute(f) };
    unsafe { f(feature) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn UpdateProcessorInformation(info: PVOID) {
    let f = hit(F::UpdateProcessorInformation);
    if ARMOR.load(Relaxed) {
        // SAFETY: Wine passes a SYSTEM_CPU_INFORMATION.
        unsafe { ec::update_processor_information(info) };
        return;
    }
    if f != 0 {
        let f: unsafe extern "system" fn(PVOID) = unsafe { core::mem::transmute(f) };
        unsafe { f(info) }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Armor's translator inside the DLL (Phase 2): host probes, a private heap and a self-test that runs
// Armor-translated code in Wine's process.

mod armor;
mod diskio;
mod ec;
mod syscall;
/// Appended to a failed Armor init: the proxy build falls back to FEX, the standalone build has no FEX.
const FALLBACK: &str = if cfg!(feature = "proxy") {
    " -> FEX mode"
} else {
    " -> standalone build has no FEX"
};
/// `ARMOR_SHIM=armor` passed its checks: Armor runs the x64 code, FEX is not called.
static ARMOR: AtomicBool = AtomicBool::new(false);

/// `ARMOR_SHIM=armor` (or `default-armor` build): probe the host and self-test
/// the translator. Below the baseline or on a failed self-test, FEX runs the
/// guest (spec §6.2).
#[inline(never)]
fn armor_boot(quiet: bool, knobs: &armor_runtime::knobs::Knobs) -> Option<armor::WineHost> {
    let f = armor::features(knobs);
    let mut b = line("armor: lse=");
    b.d(f.lse as u64)
        .s(" lse2=")
        .d(f.lse2 as u64)
        .s(" lrcpc2=")
        .d(f.lrcpc2 as u64)
        .s(" flagm=")
        .d(f.flagm as u64)
        .s(" flagm2=")
        .d(f.flagm2 as u64)
        .s(" frintts=")
        .d(f.frintts as u64)
        .s(" afp=")
        .d(f.afp as u64);
    if !f.meets_baseline() {
        b.s(" -> below baseline").s(FALLBACK).out();
        return None;
    }
    let barrier = armor::barrier_probe();
    b.s(" barrier=")
        .s(if barrier == armor_runtime::BarrierMode::Membarrier {
            "membarrier"
        } else {
            "fence"
        });
    match armor::selftest(armor::WineHost {
        features: f,
        barrier,
        cache_dir: None,
    }) {
        Ok(links) => {
            let cache_dir = diskio::resolve_cache_dir();
            if !cfg!(feature = "default-armor") || !quiet || DUMP_EVERY.load(Relaxed) != 0 {
                b.s(" selftest=ok links=")
                    .d(links)
                    .s(" cache=")
                    .d(u64::from(cache_dir.is_some()))
                    .out();
            }
            Some(armor::WineHost {
                features: f,
                barrier,
                cache_dir,
            })
        }
        Err(e) => {
            b.s(" selftest FAILED: ").s(e).s(FALLBACK).out();
            None
        }
    }
}

/// Armor's allocator (spec §6.3): never the process heap, whose lock the guest may hold, and no ntdll heap at all.
/// Wine's heap commits through `#NtAllocateVirtualMemory$hybpatch_thunk`, which honours an x64 hook on that export:
/// a game's hook then ran inside Armor, from ThreadInit with no `CpuState` yet (an AV in `ExitToX64`, test
/// `hooked_ntdll`) or under Armor's locks. Pages come from direct syscalls ([`syscall::alloc_pages`]):
/// - up to `BIN_MAX_SIZE` (16 KiB): power-of-two classes, each a free list refilled from a 64 KiB bump chunk;
///   page-sized classes (4K/8K/16K) cap their hot intrusive free lists and place excess freed blocks into an
///   out-of-band cold ring after discarding physical pages via raw Linux `madvise(MADV_DONTNEED)`;
/// - larger (> 16 KiB): their own pages, released immediately on free.
struct Heap;

const COLD_CAP: usize = 32;

struct Bin {
    free: *mut u8,
    free_len: usize,
    cold: [usize; COLD_CAP],
    cold_len: usize,
    cur: usize,
    end: usize,
}
// SAFETY: the free list, cold ring, and chunk hold blocks owned by this allocator only.
unsafe impl Send for Bin {}

static BINS: [armor_runtime::sync::SpinLock<Bin>; BIN_CLASSES] = [const {
    armor_runtime::sync::SpinLock::new(Bin {
        free: core::ptr::null_mut(),
        free_len: 0,
        cold: [0; COLD_CAP],
        cold_len: 0,
        cur: 0,
        end: 0,
    })
}; BIN_CLASSES];

/// Smallest chunk a class carves from (64 KiB matches `NtAllocateVirtualMemory` granularity).
const CHUNK_MIN: usize = 64 << 10;
/// `NtAllocateVirtualMemory`'s allocation granularity: the alignment of large blocks.
const PAGES_ALIGN: usize = 64 << 10;

/// Host Linux kernel page size (probed once via read-only `madvise(MADV_NORMAL)`).
/// Guarding `madvise(MADV_DONTNEED)` with `size >= host_page_size && addr % host_page_size == 0`
/// avoids zeroing adjacent live heap blocks on 16 KiB / 64 KiB ARM64 Linux/Android kernels.
static HOST_PAGE_SIZE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

fn madvise_raw(addr: u64, len: usize, advice: u64) -> i64 {
    const SYS_MADVISE: u64 = 233;
    let r: i64;
    // SAFETY: Linux arm64 `madvise(addr, len, advice)` syscall.
    unsafe {
        asm!(
            "svc #0",
            in("x8") SYS_MADVISE,
            inlateout("x0") addr => r,
            in("x1") len as u64,
            in("x2") advice,
            options(nostack),
        );
    }
    r
}

fn host_page_size(probe_block: u64) -> usize {
    let cached = HOST_PAGE_SIZE.load(core::sync::atomic::Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    // `probe_block` comes from a 64 KiB-aligned chunk; `MADV_NORMAL` (0) is a
    // read-only no-op that returns 0 iff `start` is aligned to Linux `PAGE_SIZE`.
    const MADV_NORMAL: u64 = 0;
    let base64 = probe_block & !0xffff;
    let ps = if madvise_raw(base64 + 4096, 4096, MADV_NORMAL) == 0 {
        4096
    } else if madvise_raw(base64 + 16384, 16384, MADV_NORMAL) == 0 {
        16384
    } else {
        65536
    };
    HOST_PAGE_SIZE.store(ps, core::sync::atomic::Ordering::Relaxed);
    ps
}

fn madvise_dontneed(addr: u64, len: usize) {
    const MADV_DONTNEED: u64 = 4;
    let ps = host_page_size(addr);
    if len >= ps && (addr as usize).is_multiple_of(ps) {
        let _ = madvise_raw(addr, len, MADV_DONTNEED);
    }
}

// SAFETY: class blocks are `size`-aligned (chunks are 64 KiB aligned and carved in `size` steps, `size` ≤ 16 KiB)
// and hold `max(size, align)` bytes; large blocks are whole fresh allocations.
unsafe impl alloc::alloc::GlobalAlloc for Heap {
    // Not inlined: one copy, and big callers (`ProcessInit`) stay under the 4 KiB frame that needs `__chkstk`.
    #[inline(never)]
    unsafe fn alloc(&self, l: core::alloc::Layout) -> *mut u8 {
        if let Some((idx, size)) = bin_class(l.size().max(l.align())) {
            let mut b = BINS[idx].lock_with(|| {});
            if !b.free.is_null() {
                let p = b.free;
                // SAFETY: a freed block of this class holds the next pointer.
                b.free = unsafe { *(p as *const *mut u8) };
                b.free_len -= 1;
                return p;
            }
            if b.cold_len > 0 {
                b.cold_len -= 1;
                return b.cold[b.cold_len] as *mut u8;
            }
            if b.end - b.cur < size {
                let chunk = CHUNK_MIN.max(size * 4);
                let Some(base) = syscall::alloc_pages(chunk) else {
                    return core::ptr::null_mut();
                };
                // The old chunk's tail (< `size`) is dropped.
                (b.cur, b.end) = (base as usize, base as usize + chunk);
            }
            let p = b.cur;
            b.cur += size;
            return p as *mut u8;
        }
        if l.align() > PAGES_ALIGN {
            return core::ptr::null_mut();
        }
        syscall::alloc_pages(l.size()).map_or(core::ptr::null_mut(), |p| p as *mut u8)
    }

    #[inline(never)]
    unsafe fn dealloc(&self, p: *mut u8, l: core::alloc::Layout) {
        if let Some((idx, size)) = bin_class(l.size().max(l.align())) {
            let discard = {
                let mut b = BINS[idx].lock_with(|| {});
                if size < 4096 || b.free_len < bin_hot_cap(size) || b.cold_len >= COLD_CAP {
                    // SAFETY: a block of this class (at least 32 bytes, 16-byte aligned) that the caller gave up.
                    unsafe { *(p as *mut *mut u8) = b.free };
                    b.free = p;
                    b.free_len += 1;
                    false
                } else {
                    true
                }
            };
            if discard {
                // `p` is exclusively owned (neither in `free` nor `cold`), page-aligned
                // (`size` is 4K/8K/16K carved from 64K chunks), and holds no live free-list link.
                madvise_dontneed(p as u64, size);
                let mut b = BINS[idx].lock_with(|| {});
                if b.cold_len < COLD_CAP {
                    let slot = b.cold_len;
                    b.cold[slot] = p as usize;
                    b.cold_len = slot + 1;
                } else {
                    // SAFETY: cold ring filled concurrently; `p` is still exclusively ours.
                    unsafe { *(p as *mut *mut u8) = b.free };
                    b.free = p;
                    b.free_len += 1;
                }
            }
            return;
        }
        syscall::free_pages(p as u64);
    }
}

extern crate alloc;

#[global_allocator]
static HEAP: Heap = Heap;

/// The prebuilt `alloc` carries unwind landing pads that name the MSVC C++
/// personality routine. With `panic = "abort"` nothing is ever caught here,
/// so it only ever answers "continue search" (`ExceptionContinueSearch`).
#[unsafe(no_mangle)]
pub extern "C" fn __CxxFrameHandler3(_rec: PVOID, _frame: PVOID, _ctx: PVOID, _dc: PVOID) -> i32 {
    1
}
