//! No-CRT basics: panic handler, `mem*`, the TEB, stderr logging and
//! environment variables.

use super::nt::*;
use core::arch::asm;

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        // SAFETY: a breakpoint; Wine reports it and the process dies.
        unsafe { asm!("brk #0xf11e") }
    }
}

// No CRT: the `mem*` symbols LLVM emits. Plain asm (not `#[no_mangle]`
// Rust) so they are neither exported (rustc marks a cdylib's `no_mangle`
// items dllexport) nor turned back into calls to themselves by LLVM.
core::arch::global_asm!(
    ".text",
    ".p2align 2",
    ".globl memcpy",
    "memcpy:",
    "  mov x3, x0",
    "  cmp x2, #16",
    "  b.lo 2f",
    "1: ldp x4, x5, [x1], #16",
    "  stp x4, x5, [x3], #16",
    "  sub x2, x2, #16",
    "  cmp x2, #16",
    "  b.hs 1b",
    "2: cbz x2, 4f",
    "3: ldrb w4, [x1], #1",
    "  strb w4, [x3], #1",
    "  subs x2, x2, #1",
    "  b.ne 3b",
    "4: ret",
    "",
    ".p2align 2",
    ".globl memmove",
    "memmove:",
    "  mov x3, x0",
    "  cmp x0, x1",
    "  b.hi 10f",
    "  cmp x2, #16",
    "  b.lo 2f",
    "1: ldp x4, x5, [x1], #16",
    "  stp x4, x5, [x3], #16",
    "  sub x2, x2, #16",
    "  cmp x2, #16",
    "  b.hs 1b",
    "2: cbz x2, 4f",
    "3: ldrb w4, [x1], #1",
    "  strb w4, [x3], #1",
    "  subs x2, x2, #1",
    "  b.ne 3b",
    "4: ret",
    "10: add x3, x0, x2",
    "  add x1, x1, x2",
    "  cmp x2, #16",
    "  b.lo 12f",
    "11: ldp x4, x5, [x1, #-16]!",
    "  stp x4, x5, [x3, #-16]!",
    "  sub x2, x2, #16",
    "  cmp x2, #16",
    "  b.hs 11b",
    "12: cbz x2, 14f",
    "13: ldrb w4, [x1, #-1]!",
    "  strb w4, [x3, #-1]!",
    "  subs x2, x2, #1",
    "  b.ne 13b",
    "14: ret",
    "",
    ".p2align 2",
    ".globl memset",
    "memset:",
    "  mov x3, x0",
    "  and x4, x1, #0xff",
    "  orr x4, x4, x4, lsl #8",
    "  orr x4, x4, x4, lsl #16",
    "  orr x4, x4, x4, lsl #32",
    "  cmp x2, #16",
    "  b.lo 2f",
    "1: stp x4, x4, [x3], #16",
    "  sub x2, x2, #16",
    "  cmp x2, #16",
    "  b.hs 1b",
    "2: cbz x2, 4f",
    "3: strb w4, [x3], #1",
    "  subs x2, x2, #1",
    "  b.ne 3b",
    "4: ret",
    "",
    ".p2align 2",
    ".globl memcmp",
    ".globl bcmp",
    "memcmp:",
    "bcmp:",
    "  cbz x2, 4f",
    "3: ldrb w4, [x0], #1",
    "  ldrb w5, [x1], #1",
    "  subs w4, w4, w5",
    "  b.ne 5f",
    "  subs x2, x2, #1",
    "  b.ne 3b",
    "4: mov w0, #0",
    "  ret",
    "5: mov w0, w4",
    "  ret",
    "",
    // The prebuilt `core`/`alloc`/`compiler_builtins` name the MSVC C++
    // personality routine in their unwind data. With `panic = "abort"`
    // nothing is caught: always `ExceptionContinueSearch` (1).
    ".p2align 2",
    ".globl __CxxFrameHandler3",
    "__CxxFrameHandler3:",
    "  mov w0, #1",
    "  ret",
);

/// The 64-bit TEB (x18 on Windows ARM64).
#[inline(always)]
pub fn teb() -> usize {
    let t: usize;
    // SAFETY: reads x18, which Windows/Wine keep pointing at the TEB.
    unsafe { asm!("mov {}, x18", out(reg) t, options(nomem, nostack, preserves_flags)) };
    t
}

/// Logical CPU count from `KUSER_SHARED_DATA.ActiveProcessorCount` (+0x3c0),
/// falling back to `PEB64.NumberOfProcessors` (+0xb8), clamped to `1..=255`.
pub fn host_cpu_count() -> u8 {
    // SAFETY: KUSER_SHARED_DATA (+0x3c0) and the current thread's TEB64->PEB64 (+0xb8)
    // are mapped for the lifetime of the Windows/Wine process.
    let n = unsafe {
        let kusd = core::ptr::read_volatile(0x7ffe_03c0 as *const u32);
        if kusd != 0 {
            kusd
        } else {
            let t = teb();
            let peb = if t != 0 {
                *((t + TEB_PEB) as *const usize)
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

/// TEB64 offsets (Wine `include/winternl.h`, f62d10f7).
pub const TEB_PEB: usize = 0x60;
pub const TEB_CLIENT_PID: usize = 0x40;
pub const TEB_CLIENT_TID: usize = 0x48;
pub const TEB_TLS_SLOTS: usize = 0x1480;
pub const TEB_CHPE_CPU_AREA: usize = 0x1788;
pub const TEB_WOW_TEB_OFFSET: usize = 0x180c;
/// `WOW64_TLS_WOW64INFO`.
pub const TLS_WOW64INFO: usize = 10;
/// Our per-thread state (`WOW64_TLS_MAX_NUMBER - 3`, the slot FEX uses for the same).
pub const TLS_ARMOR_THREAD: usize = 16;

/// # Safety
/// `teb` is a live TEB64.
pub unsafe fn tls_slot(teb: usize, i: usize) -> *mut usize {
    (teb + TEB_TLS_SLOTS + 8 * i) as *mut usize
}

/// The 32-bit TEB of the thread whose TEB64 is `teb` (the guest's FS base).
///
/// # Safety
/// `teb` is a live TEB64 of a WoW64 thread.
pub unsafe fn wow_teb(teb: usize) -> u64 {
    // SAFETY: the caller's TEB.
    let off = unsafe { *((teb + TEB_WOW_TEB_OFFSET) as *const i32) };
    (teb as i64 + off as i64) as u64
}

fn stderr_handle() -> HANDLE {
    // SAFETY: TEB->Peb->ProcessParameters->StdErrorHandle, set up by the loader before any CPU DLL call.
    unsafe {
        let peb = *((teb() + TEB_PEB) as *const usize);
        let pp = *((peb + 0x20) as *const usize);
        if pp == 0 {
            return core::ptr::null_mut();
        }
        *((pp + 0x30) as *const HANDLE)
    }
}

/// Wine's `__wine_dbg_write(str, len)` (0 until [`init_log`] finds it).
static DBG_WRITE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub fn log_bytes(b: &[u8]) {
    let f = DBG_WRITE.load(core::sync::atomic::Ordering::Acquire);
    if f != 0 {
        // SAFETY: the 64-bit (native ARM64) ntdll's
        // `int WINAPI __wine_dbg_write(const char *, unsigned int)`; it only reads `b`.
        let f: extern "C" fn(*const u8, u32) -> i32 = unsafe { core::mem::transmute(f) };
        f(b.as_ptr(), b.len() as u32);
        return;
    }
    // Before `init_log`, or no `__wine_dbg_write`: the stderr handle.
    let h = stderr_handle();
    if h.is_null() {
        return;
    }
    let mut iosb = IoStatusBlock { status: 0, info: 0 };
    // SAFETY: a plain write of our buffer.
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

/// `(pid, image basename)` for `ARMOR_STATS` (`Host::process`): TEB64
/// `ClientId` and the 64-bit `ProcessParameters->ImagePathName` (+0x60).
pub fn process() -> (u64, alloc::string::String) {
    // SAFETY: our TEB64; ProcessParameters is normalized by the loader
    // before any CPU DLL call; ImagePathName is a UNICODE_STRING (length in bytes).
    let (pid, path): (u64, &[u16]) = unsafe {
        let pid = *((teb() + TEB_CLIENT_PID) as *const u64);
        let peb = *((teb() + TEB_PEB) as *const usize);
        let pp = *((peb + 0x20) as *const usize);
        let buf = if pp == 0 {
            core::ptr::null()
        } else {
            *((pp + 0x68) as *const *const u16)
        };
        let path = if buf.is_null() {
            &[][..]
        } else {
            core::slice::from_raw_parts(buf, *((pp + 0x60) as *const u16) as usize / 2)
        };
        (pid, path)
    };
    (pid, armor_runtime::host::image_token(path))
}

/// A stack text line (no allocation: usable before the heap exists).
pub struct Line {
    b: [u8; 200],
    n: usize,
}

impl Line {
    pub fn new(tag: &str) -> Line {
        let mut l = Line { b: [0; 200], n: 0 };
        // SAFETY: our own TEB.
        let (pid, tid) = unsafe {
            (
                *((teb() + TEB_CLIENT_PID) as *const u64),
                *((teb() + TEB_CLIENT_TID) as *const u64),
            )
        };
        l.s("armorwow64[").d(pid).s(":").d(tid).s("] ").s(tag);
        l
    }
    pub fn s(&mut self, s: &str) -> &mut Self {
        for &c in s.as_bytes() {
            if self.n < self.b.len() {
                self.b[self.n] = c;
                self.n += 1;
            }
        }
        self
    }
    pub fn d(&mut self, mut v: u64) -> &mut Self {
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
    pub fn x(&mut self, v: u64) -> &mut Self {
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
    /// Informational: dropped when quiet ([`set_quiet`]).
    pub fn out(&mut self) {
        if !QUIET.load(core::sync::atomic::Ordering::Relaxed) {
            self.err();
        }
    }
    /// Failures and fallbacks: always written.
    pub fn err(&mut self) {
        self.s("\n");
        log_bytes(&self.b[..self.n]);
    }
}

static QUIET: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub fn set_quiet(q: bool) {
    QUIET.store(q, core::sync::atomic::Ordering::Relaxed);
}

pub fn line(tag: &str) -> Line {
    Line::new(tag)
}

/// Wide string literal with a trailing NUL.
macro_rules! w {
    ($s:expr) => {{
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
pub(crate) use w;

/// A `UNICODE_STRING` over a NUL-terminated wide buffer.
pub fn ustr(w: &[u16]) -> UnicodeString {
    let n = w.iter().position(|&c| c == 0).unwrap_or(w.len());
    UnicodeString {
        len: (n * 2) as u16,
        max: (n * 2) as u16,
        buf: w.as_ptr(),
    }
}

/// Look up Wine's `__wine_dbg_write`: `write(2)` on the Unix side, where
/// Wine's own `err:`/`fixme:` lines go and which every Wine process
/// inherits from the one Proton started. GUI games need it: Proton's
/// `steam.exe` starts them with `CONSOLE_HANDLE_ALLOC`, so wineserver
/// doesn't duplicate its std handles (Wine 11 `server/process.c:1392`) and
/// the child's `StdErrorHandle` is the parent's handle value. Called once
/// from `sim::process_init` (the loader calls take the loader lock, so
/// never from [`log_bytes`]).
pub fn init_log() {
    let nt = ustr(w!("ntdll.dll"));
    // NUL-terminated: Wine reads the name as a C string (crate::ntstr).
    const NAME: &[u8] = b"__wine_dbg_write\0";
    const LENS: (u16, u16) = crate::ntstr::ansi_lens(NAME);
    let a = AnsiString {
        len: LENS.0,
        max: LENS.1,
        buf: NAME.as_ptr(),
    };
    let mut h: HANDLE = core::ptr::null_mut();
    let mut p: PVOID = core::ptr::null_mut();
    // SAFETY: plain loader calls on live buffers.
    let found = unsafe {
        LdrGetDllHandle(core::ptr::null(), 0, &nt, &mut h) >= 0
            && LdrGetProcedureAddress(h, &a, 0, &mut p) >= 0
    };
    if found && !p.is_null() {
        DBG_WRITE.store(p as usize, core::sync::atomic::Ordering::Release);
    }
}

/// An environment variable into `out` (length in UTF-16 units), or None.
/// Environment variable `name` as ASCII (`None` when unset, longer than 255
/// UTF-16 units or not ASCII): the getter `armor_runtime::knobs` reads.
pub fn env_string(name: &str) -> Option<alloc::string::String> {
    let mut wname = [0u16; 64];
    if name.len() >= wname.len() {
        return None;
    }
    for (d, b) in wname.iter_mut().zip(name.bytes()) {
        *d = u16::from(b);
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

/// Environment variable `name` (ASCII) into `out`, no allocation: the
/// getter `sim::process_init` uses before Armor's heap exists.
pub fn env_raw(name: &str, out: &mut [u16; 64]) -> Option<usize> {
    let mut wname = [0u16; 64];
    if name.len() >= wname.len() {
        return None;
    }
    for (d, b) in wname.iter_mut().zip(name.bytes()) {
        *d = u16::from(b);
    }
    env(&wname, out)
}

pub fn env(name: &[u16], out: &mut [u16; 64]) -> Option<usize> {
    let n = ustr(name);
    let mut v = UnicodeString {
        len: 0,
        max: (out.len() * 2) as u16,
        buf: out.as_mut_ptr(),
    };
    // SAFETY: `n` and `v` describe live buffers.
    let st = unsafe { RtlQueryEnvironmentVariable_U(core::ptr::null_mut(), &n, &mut v) };
    if st != 0 {
        None
    } else {
        Some(v.len as usize / 2)
    }
}

/// Log and end the process: Wine can't run 32-bit code without a CPU.
pub fn fatal(what: &str, status: NTSTATUS) -> ! {
    line("fatal: ")
        .s(what)
        .s(" status=")
        .x(status as u32 as u64)
        .err();
    // SAFETY: terminating our own process.
    unsafe { NtTerminateProcess(current_process(), status) };
    loop {
        // SAFETY: unreachable after termination; a breakpoint if it isn't.
        unsafe { asm!("brk #0xf11f") }
    }
}
