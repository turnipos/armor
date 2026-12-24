//! Minimal, bounds-checked PE32+ reader over a *mapped* (RVA-layout) image:
//! sections, `.pdata` (`RUNTIME_FUNCTION` + `UNWIND_INFO`, chained fragments
//! folded into their primary function) and the import table (to recognise
//! CRT routines that never capture a pointer argument).
//!
//! Every read is bounds-checked: malformed images yield `None` or an empty
//! table, never a panic.

use alloc::vec::Vec;

const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const DIR_IMPORT: usize = 1;
const DIR_EXCEPTION: usize = 3;
const DIR_IAT: usize = 12;
const PAGE_SIZE: u32 = 4096;
const PAGE_MASK: u32 = PAGE_SIZE - 1;
const MAX_SECTIONS: usize = 512;
const MAX_IMPORT_DLLS: usize = 4096;
const MAX_IMPORTS_PER_DLL: usize = 1 << 16;
const MAX_CHAIN: usize = 32;

/// `UNWIND_INFO.Flags`: exception / termination handler, chained info.
pub const UNW_FLAG_EHANDLER: u8 = 1;
pub const UNW_FLAG_UHANDLER: u8 = 2;
pub const UNW_FLAG_CHAININFO: u8 = 4;

/// CRT / Win32 routines that read/write through their pointer arguments but
/// never store them, hand them to another thread, invoke a callback, or keep
/// them past the return (they may return a pointer derived from an argument,
/// which the escape analysis marks as tainted `MaybeFrame`).
pub const NOCAPTURE_IMPORTS: &[&[u8]] = &[
    b"memcpy",
    b"memmove",
    b"memset",
    b"memcmp",
    b"memchr",
    b"_memicmp",
    b"wmemcpy",
    b"wmemmove",
    b"wmemset",
    b"wmemcmp",
    b"wmemchr",
    b"strlen",
    b"strnlen",
    b"wcslen",
    b"wcsnlen",
    b"strcmp",
    b"strncmp",
    b"wcscmp",
    b"wcsncmp",
    b"_stricmp",
    b"_strnicmp",
    b"_wcsicmp",
    b"_wcsnicmp",
    b"strcpy",
    b"strncpy",
    b"wcscpy",
    b"wcsncpy",
    b"strcat",
    b"strncat",
    b"wcscat",
    b"wcsncat",
    b"strchr",
    b"strrchr",
    b"wcschr",
    b"wcsrchr",
    b"strstr",
    b"wcsstr",
    b"strspn",
    b"strcspn",
    b"strpbrk",
    b"wcsspn",
    b"wcscspn",
    b"wcspbrk",
    b"RtlCopyMemory",
    b"RtlMoveMemory",
    b"RtlFillMemory",
    b"RtlZeroMemory",
    b"RtlCompareMemory",
    // Bounded safe-CRT `_s` buffer routines (<= 4 register args, no callbacks).
    b"memcpy_s",
    b"memmove_s",
    b"wmemcpy_s",
    b"wmemmove_s",
    b"strcpy_s",
    b"strncpy_s",
    b"strcat_s",
    b"strncat_s",
    b"wcscpy_s",
    b"wcsncpy_s",
    b"wcscat_s",
    b"wcsncat_s",
    // Single-pointer string-to-number conversions (never write through a second pointer).
    b"atoi",
    b"atol",
    b"atof",
    b"_atoi64",
    b"_wtoi",
    b"_wtol",
    b"_wtof",
    b"_wtoi64",
    // Pure Win32 time/counter query & conversion APIs (1-2 register args).
    b"QueryPerformanceCounter",
    b"QueryPerformanceFrequency",
    b"GetSystemTimeAsFileTime",
    b"GetSystemTime",
    b"GetLocalTime",
    b"FileTimeToSystemTime",
    b"SystemTimeToFileTime",
];

/// Frozen `<= 4`-argument Win64 / CRT APIs.
///
/// Strictly orthogonal to [`NOCAPTURE_IMPORTS`]: these routines MAY capture
/// register/shadow pointer arguments (so any tainted argument register or
/// shadow-space slot `[call_rsp, call_rsp + 0x20)` still escapes), but under
/// the Win64 ABI they never read caller stack memory above `[call_rsp + 0x20)`,
/// allowing spilled frame pointers above shadow space to survive cleanly.
pub const MAX4_ARG_IMPORTS: &[&[u8]] = &[
    // CRT allocators and math (strictly <= 4 parameters; never variadic).
    b"malloc",
    b"free",
    b"calloc",
    b"realloc",
    b"_aligned_malloc",
    b"_aligned_free",
    b"_aligned_realloc",
    b"_msize",
    b"_errno",
    b"sinf",
    b"cosf",
    b"tanf",
    b"asinf",
    b"acosf",
    b"atanf",
    b"atan2f",
    b"sqrtf",
    b"powf",
    b"expf",
    b"exp2f",
    b"logf",
    b"log2f",
    b"log10f",
    b"floorf",
    b"ceilf",
    b"roundf",
    b"truncf",
    b"fmodf",
    b"fabsf",
    b"sin",
    b"cos",
    b"tan",
    b"asin",
    b"acos",
    b"atan",
    b"atan2",
    b"sqrt",
    b"pow",
    b"exp",
    b"exp2",
    b"log",
    b"log2",
    b"log10",
    b"floor",
    b"ceil",
    b"round",
    b"trunc",
    b"fmod",
    b"fabs",
    b"ldexp",
    b"frexp",
    b"modf",
    b"modff",
    b"rand",
    b"srand",
    b"qsort",
    b"fflush",
    b"fclose",
    b"fopen",
    b"fread",
    b"fwrite",
    b"fseek",
    b"ftell",
    b"getenv",
    b"abort",
    b"exit",
    b"_exit",
    b"puts",
    b"strtol",
    b"strtoul",
    b"strtoll",
    b"strtoull",
    b"strtod",
    b"strtof",
    b"time",
    b"_time64",
    b"clock",
    // Frozen Win32 / NTDLL synchronization, TLS, heap, timing & handle APIs (<= 4 args).
    b"EnterCriticalSection",
    b"LeaveCriticalSection",
    b"TryEnterCriticalSection",
    b"DeleteCriticalSection",
    b"InitializeCriticalSection",
    b"InitializeCriticalSectionAndSpinCount",
    b"InitializeCriticalSectionEx",
    b"InitializeSRWLock",
    b"AcquireSRWLockExclusive",
    b"ReleaseSRWLockExclusive",
    b"TryAcquireSRWLockExclusive",
    b"AcquireSRWLockShared",
    b"ReleaseSRWLockShared",
    b"TryAcquireSRWLockShared",
    b"InitializeConditionVariable",
    b"WakeConditionVariable",
    b"WakeAllConditionVariable",
    b"SleepConditionVariableCS",
    b"SleepConditionVariableSRW",
    b"TlsAlloc",
    b"TlsFree",
    b"TlsGetValue",
    b"TlsSetValue",
    b"FlsGetValue",
    b"FlsSetValue",
    b"GetProcessHeap",
    b"HeapAlloc",
    b"HeapFree",
    b"HeapReAlloc",
    b"HeapSize",
    b"LocalAlloc",
    b"LocalFree",
    b"GlobalAlloc",
    b"GlobalFree",
    b"GlobalLock",
    b"GlobalUnlock",
    b"VirtualAlloc",
    b"VirtualFree",
    b"VirtualProtect",
    b"WaitForSingleObject",
    b"WaitForSingleObjectEx",
    b"WaitForMultipleObjects",
    b"SetEvent",
    b"ResetEvent",
    b"PulseEvent",
    b"ReleaseMutex",
    b"ReleaseSemaphore",
    b"CloseHandle",
    b"GetLastError",
    b"SetLastError",
    b"GetCurrentThreadId",
    b"GetCurrentProcessId",
    b"GetCurrentThread",
    b"GetCurrentProcess",
    b"GetTickCount",
    b"GetTickCount64",
    b"Sleep",
    b"SleepEx",
    b"SwitchToThread",
    b"SetThreadPriority",
    b"GetStdHandle",
    b"GetProcAddress",
    b"GetModuleHandleA",
    b"GetModuleHandleW",
    b"GetModuleFileNameA",
    b"GetModuleFileNameW",
    b"OutputDebugStringA",
    b"OutputDebugStringW",
    b"IsDebuggerPresent",
    b"GetSystemInfo",
    b"GetNativeSystemInfo",
    b"InterlockedIncrement",
    b"InterlockedDecrement",
    b"InterlockedExchange",
    b"InterlockedExchangeAdd",
    b"InterlockedCompareExchange",
    b"RtlEnterCriticalSection",
    b"RtlLeaveCriticalSection",
    b"RtlTryEnterCriticalSection",
    b"RtlAcquireSRWLockExclusive",
    b"RtlReleaseSRWLockExclusive",
    b"RtlAcquireSRWLockShared",
    b"RtlReleaseSRWLockShared",
    b"RtlAllocateHeap",
    b"RtlFreeHeap",
    b"RtlReAllocateHeap",
    b"RtlSizeHeap",
];

/// One analysable function: its primary `.pdata` range plus every chained
/// fragment (hot/cold split) that unwinds through it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Function {
    pub begin: u32,
    pub end: u32,
    /// Chained fragments (`UNW_FLAG_CHAININFO`) folded into this function.
    pub frags: Vec<(u32, u32)>,
    /// `UNWIND_INFO.FrameRegister` (GPR number), if one is established.
    pub frame_reg: Option<u8>,
    /// `UWOP_ALLOC_SMALL` / `UWOP_ALLOC_LARGE` sizes in the prologue.
    pub allocs: Vec<u32>,
    /// Callee-saved register save slots: `(offset from entry RSP, bytes,
    /// register)`, register = GPR number or `16 + n` for `xmmN`.
    pub saves: Vec<(i64, u8, u8)>,
    /// An exception or termination handler (funclets may touch the frame).
    pub handler: bool,
    /// `UNWIND_INFO` parsed cleanly.
    pub unwind_ok: bool,
}

/// A mapped PE32+ image (`bytes[0]` is the image base).
#[derive(Debug)]
pub struct Image<'a> {
    pub base: u64,
    pub bytes: &'a [u8],
    /// Executable section RVA ranges.
    pub exec: Vec<(u32, u32)>,
    /// Read-only (non-writable, non-discardable, excluding `.idata` and IAT pages)
    /// section VA ranges `[start, end)`, sorted and merged.
    pub readonly: Vec<(u64, u64)>,
    /// Primary functions sorted by `begin`.
    pub funcs: Vec<Function>,
    /// `.pdata` entries seen (primaries + fragments).
    pub pdata_entries: usize,
    /// Sorted IAT slot RVAs importing a [`NOCAPTURE_IMPORTS`] routine.
    pub nocapture_iat: Vec<u32>,
    /// Sorted IAT slot RVAs importing a [`MAX4_ARG_IMPORTS`] routine.
    pub max4_arg_iat: Vec<u32>,
    pub(crate) size_of_image: u32,
    pub(crate) pdata_rva: u32,
    pub(crate) pdata_count: u32,
}

/// Lightweight, owned PE32+ `.pdata` index built at module load time with
/// zero per-function `.pdata` scan and zero instruction decoding (< 1 ms even
/// on 666k `.pdata` entries).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdataIndex {
    pub base: u64,
    pub size_of_image: u32,
    /// `.pdata` (Exception directory) RVA and valid entry count (12 bytes/entry).
    pub pdata_rva: u32,
    pub pdata_count: u32,
    /// Executable section RVA ranges `[start, end)`, sorted and merged.
    pub exec: Vec<(u32, u32)>,
    /// Read-only section VA ranges `[start, end)`, sorted and merged.
    pub readonly: Vec<(u64, u64)>,
    /// Sorted IAT slot RVAs importing a [`NOCAPTURE_IMPORTS`] routine.
    pub nocapture_iat: Vec<u32>,
    /// Sorted IAT slot RVAs importing a [`MAX4_ARG_IMPORTS`] routine.
    pub max4_arg_iat: Vec<u32>,
}

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off.checked_add(8)?)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Some(u64::from_le_bytes(a))
}

/// Headers common to file and mapped layouts.
struct Headers {
    opt: usize,
    opt_size: usize,
    nsec: usize,
    size_of_image: usize,
    size_of_headers: usize,
    ndirs: usize,
}

fn headers(b: &[u8]) -> Option<Headers> {
    if b.get(..2)? != b"MZ" {
        return None;
    }
    let nt = rd_u32(b, 0x3c)? as usize;
    if b.get(nt..nt + 4)? != b"PE\0\0" || rd_u16(b, nt + 4)? != IMAGE_FILE_MACHINE_AMD64 {
        return None;
    }
    let nsec = rd_u16(b, nt + 6)? as usize;
    let opt_size = rd_u16(b, nt + 20)? as usize;
    let opt = nt + 24;
    if rd_u16(b, opt)? != 0x20b || nsec > MAX_SECTIONS || opt_size < 112 {
        return None;
    }
    Some(Headers {
        opt,
        opt_size,
        nsec,
        size_of_image: rd_u32(b, opt + 56)? as usize,
        size_of_headers: rd_u32(b, opt + 60)? as usize,
        ndirs: rd_u32(b, opt + 108)? as usize,
    })
}

fn normalize_rva_ranges(ranges: &mut Vec<(u32, u32)>) {
    ranges.retain(|&(a, b)| a < b);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut w = 0usize;
    for i in 1..ranges.len() {
        let (s, e) = ranges[i];
        if s <= ranges[w].1 {
            if e > ranges[w].1 {
                ranges[w].1 = e;
            }
        } else {
            w += 1;
            ranges[w] = (s, e);
        }
    }
    ranges.truncate(w + 1);
}

fn subtract_rva_interval(ranges: &mut Vec<(u32, u32)>, lo: u32, hi: u32) {
    if ranges.is_empty() || lo >= hi {
        return;
    }
    let first = ranges.partition_point(|&(_, e)| e <= lo);
    if first >= ranges.len() || ranges[first].0 >= hi {
        return;
    }
    let mut out = Vec::with_capacity(ranges.len() + 1);
    out.extend_from_slice(&ranges[..first]);
    let mut i = first;
    while i < ranges.len() && ranges[i].0 < hi {
        let (s, e) = ranges[i];
        if s < lo {
            out.push((s, lo));
        }
        if e > hi {
            out.push((hi, e));
        }
        i += 1;
    }
    out.extend_from_slice(&ranges[i..]);
    *ranges = out;
}

fn data_dir(b: &[u8], h: &Headers, i: usize) -> Option<(usize, usize)> {
    if i >= h.ndirs || 112 + i * 8 + 8 > h.opt_size {
        return None;
    }
    let rva = rd_u32(b, h.opt + 112 + i * 8)? as usize;
    let size = rd_u32(b, h.opt + 112 + i * 8 + 4)? as usize;
    (rva != 0 && size != 0).then_some((rva, size))
}

/// `OptionalHeader.ImageBase` of a PE32+ file or image.
pub fn image_base(b: &[u8]) -> Option<u64> {
    let h = headers(b)?;
    rd_u64(b, h.opt + 24)
}

/// Lay a PE32+ *file* out like the loader would (headers + raw section data
/// at their RVAs), for offline analysis. `None` if malformed.
pub fn map_file(file: &[u8]) -> Option<Vec<u8>> {
    let h = headers(file)?;
    if h.size_of_image == 0 || h.size_of_image > (1 << 31) {
        return None;
    }
    let mut img = alloc::vec![0u8; h.size_of_image];
    let hdr = h.size_of_headers.min(file.len()).min(img.len());
    img[..hdr].copy_from_slice(&file[..hdr]);
    let sec = h.opt + h.opt_size;
    for i in 0..h.nsec {
        let s = sec + i * 40;
        let vsize = rd_u32(file, s + 8)? as usize;
        let va = rd_u32(file, s + 12)? as usize;
        let rsize = rd_u32(file, s + 16)? as usize;
        let raw = rd_u32(file, s + 20)? as usize;
        let n = rsize.min(if vsize != 0 { vsize } else { rsize });
        let Some(src) = file.get(raw..raw.saturating_add(n).min(file.len())) else {
            continue;
        };
        if va >= img.len() {
            continue;
        }
        let n = src.len().min(img.len() - va);
        img[va..va + n].copy_from_slice(&src[..n]);
    }
    Some(img)
}

/// Parsed `UNWIND_INFO` (only what the escape analysis needs).
#[derive(Default)]
struct Unwind {
    flags: u8,
    frame_reg: Option<u8>,
    allocs: Vec<u32>,
    saves: Vec<(i64, u8, u8)>,
    chain: Option<u32>,
    ok: bool,
}

/// Save slots of a prologue's unwind codes `ops` (listed order, i.e. reverse
/// prologue order), as offsets from the entry `RSP`. `UWOP_SAVE_*` offsets
/// count from the establisher frame: `RSP` after the fixed allocation, or
/// where `UWOP_SET_FPREG` took it (`FrameRegister - 16 * FrameOffset`), as
/// `RtlVirtualUnwind` reads them. Nothing for `UWOP_PUSH_MACHFRAME` frames.
pub(crate) fn save_slots(ops: &[(u8, u8, u32)]) -> Vec<(i64, u8, u8)> {
    let mut out = Vec::new();
    let mut later = Vec::new();
    let (mut d, mut fp) = (0i64, None);
    for &(op, info, arg) in ops.iter().rev() {
        match op {
            0 => {
                d += 8;
                out.push((-d, 8, info));
            }
            1 | 2 => d += i64::from(arg),
            3 => fp = Some(d),
            4 | 5 if arg != u32::MAX => later.push((i64::from(arg), 8, info)),
            8 | 9 if arg != u32::MAX => later.push((i64::from(arg), 16, 16 + info)),
            4 | 5 | 8 | 9 | 10 => return Vec::new(),
            _ => {}
        }
    }
    let frame = fp.unwrap_or(d);
    out.extend(later.into_iter().map(|(o, sz, r)| (o - frame, sz, r)));
    out
}

fn parse_unwind(b: &[u8], rva: usize) -> Unwind {
    let mut u = Unwind::default();
    let (Some(&vf), Some(&ncodes), Some(&fr)) = (b.get(rva), b.get(rva + 2), b.get(rva + 3)) else {
        return u;
    };
    let version = vf & 7;
    if version != 1 && version != 2 {
        return u;
    }
    u.flags = vf >> 3;
    if fr & 0xf != 0 {
        u.frame_reg = Some(fr & 0xf);
    }
    let ncodes = ncodes as usize;
    let codes = rva + 4;
    let arg16 = |k: usize| rd_u16(b, codes + k * 2).map(u32::from);
    let arg32 = |k: usize| Some(arg16(k)? | arg16(k + 1)? << 16);
    // Listed in reverse prologue order: (op, info, operand).
    let mut ops: Vec<(u8, u8, u32)> = Vec::new();
    let mut i = 0;
    while i < ncodes {
        let Some(slot) = rd_u16(b, codes + i * 2) else {
            return u;
        };
        let op = (slot >> 8) as u8 & 0xf;
        let info = (slot >> 12) as u8;
        let (n, arg) = match op {
            0 | 3 | 10 => (1, 0),
            1 if info == 0 => {
                let sz = arg16(i + 1).unwrap_or(0) * 8;
                u.allocs.push(sz);
                (2, sz)
            }
            1 => {
                let sz = arg32(i + 1).unwrap_or(0);
                u.allocs.push(sz);
                (3, sz)
            }
            2 => {
                u.allocs.push(info as u32 * 8 + 8);
                (1, info as u32 * 8 + 8)
            }
            4 => (2, arg16(i + 1).map_or(u32::MAX, |o| o * 8)),
            8 => (2, arg16(i + 1).map_or(u32::MAX, |o| o * 16)),
            5 | 9 => (3, arg32(i + 1).unwrap_or(u32::MAX)),
            // Version 2 `UWOP_EPILOG` (2 slots); version 1 `UWOP_SAVE_XMM` (2).
            6 => (2, 0),
            7 => (3, 0),
            _ => return u,
        };
        ops.push((op, info, arg));
        i += n;
    }
    u.saves = save_slots(&ops);
    if u.flags & UNW_FLAG_CHAININFO != 0 {
        let at = codes + ncodes.next_multiple_of(2) * 2;
        match rd_u32(b, at) {
            Some(begin) => u.chain = Some(begin),
            None => return u,
        }
    }
    u.ok = true;
    u
}

fn parse_unwind_with_reader(base: u64, rva: u32, read: &dyn Fn(u64, &mut [u8]) -> bool) -> Unwind {
    let mut hdr = [0u8; 4];
    let Some(va) = base.checked_add(rva as u64) else {
        return Unwind::default();
    };
    if !read(va, &mut hdr) {
        return Unwind::default();
    }
    let flags = hdr[0] >> 3;
    let ncodes = hdr[2] as usize;
    let need = if flags & UNW_FLAG_CHAININFO != 0 {
        4 + ncodes.next_multiple_of(2) * 2 + 4
    } else {
        4 + ncodes * 2
    };
    let mut buf = [0u8; 520];
    if need > buf.len() || !read(va, &mut buf[..need]) {
        return Unwind::default();
    }
    parse_unwind(&buf[..need], 0)
}

fn read_from_slice(base: u64, bytes: &[u8]) -> impl Fn(u64, &mut [u8]) -> bool + '_ {
    move |addr: u64, dst: &mut [u8]| {
        let Some(off) = addr.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
            return false;
        };
        let Some(end) = off.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = bytes.get(off..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    }
}

impl PdataIndex {
    /// Parse PE32+ headers, section tables (exec + read-only), `.pdata` bounds,
    /// and non-capturing imports from a mapped image slice.
    ///
    /// Does NOT scan `.pdata` entries or decode any instructions (< 1 ms even
    /// on 666k `.pdata` entries).
    pub fn parse(base: u64, bytes: &[u8]) -> Option<Self> {
        Self::parse_with_reader(base, read_from_slice(base, bytes))
    }

    /// Parse PE32+ headers, section tables, `.pdata` bounds, and non-capturing
    /// imports using a bounds/protection-checked reader callback `read(va, buf)`.
    pub fn parse_with_reader(base: u64, read: impl Fn(u64, &mut [u8]) -> bool) -> Option<Self> {
        let mut dos = [0u8; 0x40];
        if !read(base, &mut dos) || &dos[..2] != b"MZ" {
            return None;
        }
        let lfanew = rd_u32(&dos, 0x3c)? as u64;
        if !(0x40..=(1 << 20)).contains(&lfanew) {
            return None;
        }
        let nt_va = base.checked_add(lfanew)?;
        let mut nt = [0u8; 24];
        if !read(nt_va, &mut nt)
            || &nt[..4] != b"PE\0\0"
            || rd_u16(&nt, 4)? != IMAGE_FILE_MACHINE_AMD64
        {
            return None;
        }
        let nsec = rd_u16(&nt, 6)? as usize;
        let opt_size = rd_u16(&nt, 20)? as usize;
        if nsec > MAX_SECTIONS || !(112..=0x4000).contains(&opt_size) {
            return None;
        }
        let opt_va = nt_va.checked_add(24)?;
        let mut opt = [0u8; 112];
        if !read(opt_va, &mut opt) || rd_u16(&opt, 0)? != 0x20b {
            return None;
        }
        let section_align = rd_u32(&opt, 32)?;
        let size_of_image = rd_u32(&opt, 56)?;
        if size_of_image == 0 || size_of_image > (1 << 31) {
            return None;
        }
        let ndirs = rd_u32(&opt, 108)? as usize;

        let read_dir = |idx: usize| -> Option<(u32, u32)> {
            let off = 112 + idx * 8;
            if idx >= ndirs || off + 8 > opt_size {
                return None;
            }
            let mut dd = [0u8; 8];
            if !read(opt_va.checked_add(off as u64)?, &mut dd) {
                return None;
            }
            let rva = rd_u32(&dd, 0)?;
            let sz = rd_u32(&dd, 4)?;
            (rva != 0 && sz != 0).then_some((rva, sz))
        };

        // Section headers -> exec + read-only RVA ranges (subtracting RW & IAT pages).
        let mut exec = Vec::new();
        let mut readonly = Vec::new();
        let mut rw = Vec::new();
        let sec_va = opt_va.checked_add(opt_size as u64)?;
        let page_align = section_align >= PAGE_SIZE;
        let mut sh = [0u8; 40];
        for i in 0..nsec {
            if !read(sec_va.checked_add((i as u64) * 40)?, &mut sh) {
                return None;
            }
            let vsize = rd_u32(&sh, 8)?;
            let va = rd_u32(&sh, 12)?;
            let rsize = rd_u32(&sh, 16)?;
            let ch = rd_u32(&sh, 36)?;
            let span = if vsize != 0 { vsize } else { rsize };
            if span == 0 || va >= size_of_image {
                continue;
            }
            let end = va.saturating_add(span).min(size_of_image);
            if va >= end {
                continue;
            }
            if ch & (IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_CNT_CODE) != 0 {
                exec.push((va, end));
            }
            if ch & IMAGE_SCN_MEM_WRITE != 0 || sh[..8].starts_with(b".idata\0") {
                if page_align {
                    let p0 = va & !PAGE_MASK;
                    let p1 = end.saturating_add(PAGE_MASK) & !PAGE_MASK;
                    rw.push((p0, p1.min(size_of_image)));
                } else {
                    rw.push((va, end));
                }
            } else if ch & IMAGE_SCN_MEM_READ != 0 && ch & IMAGE_SCN_MEM_DISCARDABLE == 0 {
                readonly.push((va, end));
            }
        }
        if let Some((iat_rva, iat_sz)) = read_dir(DIR_IAT)
            && iat_rva < size_of_image
        {
            let iat_end = iat_rva.saturating_add(iat_sz).min(size_of_image);
            if page_align {
                let p0 = iat_rva & !PAGE_MASK;
                let p1 = iat_end.saturating_add(PAGE_MASK) & !PAGE_MASK;
                rw.push((p0, p1.min(size_of_image)));
            } else {
                rw.push((iat_rva, iat_end));
            }
        }
        normalize_rva_ranges(&mut exec);
        normalize_rva_ranges(&mut readonly);
        normalize_rva_ranges(&mut rw);
        for (lo, hi) in rw {
            subtract_rva_interval(&mut readonly, lo, hi);
        }

        // `.pdata` directory bounds (trimming any trailing zero-padded entries).
        let (pdata_rva, mut pdata_count) = match read_dir(DIR_EXCEPTION) {
            Some((rva, sz)) if rva < size_of_image => {
                let avail = (size_of_image - rva).min(sz);
                (rva, avail / 12)
            }
            _ => (0, 0),
        };
        while pdata_count > 0 {
            let mut ent = [0u8; 8];
            let off = (pdata_rva as u64) + ((pdata_count - 1) as u64) * 12;
            if base.checked_add(off).is_some_and(|va| read(va, &mut ent))
                && (rd_u32(&ent, 0).unwrap_or(0) != 0 || rd_u32(&ent, 4).unwrap_or(0) != 0)
            {
                break;
            }
            pdata_count -= 1;
        }

        // Import table: collect IAT slot RVAs for known non-capturing and
        // frozen <=4-argument Win64 routines.
        let mut nocapture_iat = Vec::new();
        let mut max4_arg_iat = Vec::new();
        if let Some((imp_rva, _)) = read_dir(DIR_IMPORT) {
            let mut desc = [0u8; 20];
            let mut ent_b = [0u8; 8];
            let mut name_b = [0u8; 64];
            for d in 0..MAX_IMPORT_DLLS {
                let Some(e_va) = base.checked_add(imp_rva as u64 + (d as u64) * 20) else {
                    break;
                };
                if !read(e_va, &mut desc) {
                    break;
                }
                let int = rd_u32(&desc, 0).unwrap_or(0);
                let name = rd_u32(&desc, 12).unwrap_or(0);
                let iat = rd_u32(&desc, 16).unwrap_or(0);
                if name == 0 && iat == 0 {
                    break;
                }
                let table = if int != 0 { int } else { iat } as u64;
                for k in 0..MAX_IMPORTS_PER_DLL {
                    let Some(t_va) = base.checked_add(table + (k as u64) * 8) else {
                        break;
                    };
                    if !read(t_va, &mut ent_b) {
                        break;
                    }
                    let ent = rd_u64(&ent_b, 0).unwrap_or(0);
                    if ent == 0 {
                        break;
                    }
                    if ent >> 63 != 0 {
                        continue; // by ordinal
                    }
                    let nm = (ent & 0x7fff_ffff) + 2;
                    if nm >= size_of_image as u64 {
                        continue;
                    }
                    let mut max_len =
                        ((size_of_image as u64) - nm).min(name_b.len() as u64) as usize;
                    let Some(n_va) = base.checked_add(nm) else {
                        continue;
                    };
                    if !read(n_va, &mut name_b[..max_len]) {
                        let page_rem = (PAGE_SIZE as u64 - (nm & PAGE_MASK as u64)) as usize;
                        max_len = max_len.min(page_rem);
                        if max_len == 0 || !read(n_va, &mut name_b[..max_len]) {
                            continue;
                        }
                    }
                    let slice = &name_b[..max_len];
                    let len = slice.iter().position(|&c| c == 0).unwrap_or(max_len);
                    let sym = &slice[..len];
                    if let Some(slot) = iat.checked_add((k as u32) * 8) {
                        if NOCAPTURE_IMPORTS.contains(&sym) {
                            nocapture_iat.push(slot);
                        } else if MAX4_ARG_IMPORTS.contains(&sym) {
                            max4_arg_iat.push(slot);
                        }
                    }
                }
            }
            nocapture_iat.sort_unstable();
            nocapture_iat.dedup();
            max4_arg_iat.sort_unstable();
            max4_arg_iat.dedup();
        }

        let readonly: Vec<(u64, u64)> = readonly
            .into_iter()
            .map(|(a, b)| (base + a as u64, base + b as u64))
            .collect();

        Some(PdataIndex {
            base,
            size_of_image,
            pdata_rva,
            pdata_count,
            exec,
            readonly,
            nocapture_iat,
            max4_arg_iat,
        })
    }

    /// End VA of the mapped image (`base + size_of_image`).
    pub fn end(&self) -> u64 {
        self.base.saturating_add(self.size_of_image as u64)
    }

    /// True iff `[lo, hi)` is a non-empty RVA range inside an executable section.
    pub fn in_exec(&self, lo: u32, hi: u32) -> bool {
        if lo >= hi {
            return false;
        }
        let i = self.exec.partition_point(|&(a, _)| a <= lo);
        i > 0 && hi <= self.exec[i - 1].1
    }

    /// Executable section RVA range `[start, end)` containing `rva`, if any.
    pub(crate) fn exec_section_of(&self, rva: u32) -> Option<(u32, u32)> {
        let i = self.exec.partition_point(|&(a, _)| a <= rva);
        if i > 0 && rva < self.exec[i - 1].1 {
            Some(self.exec[i - 1])
        } else {
            None
        }
    }

    /// True iff `[va, va + len)` lies wholly inside a read-only section.
    pub fn in_readonly(&self, va: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        let i = self.readonly.partition_point(|&(a, _)| a <= va);
        i > 0 && end <= self.readonly[i - 1].1
    }

    /// Is the IAT slot at VA `slot` a known non-capturing CRT import?
    pub fn is_nocapture_slot(&self, slot: u64) -> bool {
        slot.checked_sub(self.base)
            .and_then(|r| u32::try_from(r).ok())
            .is_some_and(|r| self.nocapture_iat.binary_search(&r).is_ok())
    }

    /// Is the IAT slot at VA `slot` a known frozen `<= 4`-argument Win64 import?
    pub fn is_max4_arg_slot(&self, slot: u64) -> bool {
        slot.checked_sub(self.base)
            .and_then(|r| u32::try_from(r).ok())
            .is_some_and(|r| self.max4_arg_iat.binary_search(&r).is_ok())
    }

    fn read_pdata_entry(
        &self,
        idx: u32,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Option<(u32, u32, u32)> {
        if idx >= self.pdata_count {
            return None;
        }
        let va = self
            .base
            .checked_add((self.pdata_rva as u64) + (idx as u64) * 12)?;
        let mut buf = [0u8; 12];
        if !read(va, &mut buf) {
            return None;
        }
        Some((rd_u32(&buf, 0)?, rd_u32(&buf, 4)?, rd_u32(&buf, 8)?))
    }

    /// O(log N) binary search in `.pdata` for the entry containing `rva`.
    /// Returns `(begin_rva, end_rva, unwind_rva)`.
    pub fn lookup_pdata_with_reader(
        &self,
        rva: u32,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Option<(u32, u32, u32)> {
        if self.pdata_count == 0 {
            return None;
        }
        // Find the first entry with `begin > rva`, then inspect `lo - 1`.
        let (mut lo, mut hi) = (0u32, self.pdata_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (begin, _, _) = self.read_pdata_entry(mid, read)?;
            if begin <= rva {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let (begin, end, uw) = self.read_pdata_entry(lo - 1, read)?;
        (rva >= begin && rva < end && self.in_exec(begin, end)).then_some((begin, end, uw))
    }

    /// O(log N) binary search in `.pdata` over a mapped image slice.
    pub fn lookup_pdata(&self, rva: u32, bytes: &[u8]) -> Option<(u32, u32, u32)> {
        let reader = read_from_slice(self.base, bytes);
        self.lookup_pdata_with_reader(rva, &reader)
    }

    /// O(log N) lookup of the `.pdata` entry starting at `begin`.
    fn find_pdata_by_begin(
        &self,
        begin: u32,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Option<(u32, u32, u32)> {
        let (mut lo, mut hi) = (0u32, self.pdata_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (m, _, _) = self.read_pdata_entry(mid, read)?;
            if m < begin {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= self.pdata_count {
            return None;
        }
        let (b, e, uw) = self.read_pdata_entry(lo, read)?;
        (b == begin && self.in_exec(b, e)).then_some((b, e, uw))
    }

    /// Resolve `rva` to its primary [`Function`] (following any
    /// `UNW_FLAG_CHAININFO` chain up to `MAX_CHAIN` hops). Any chained
    /// fragments traversed along the chain are placed in `Function::frags`.
    pub fn resolve_primary_with_reader(
        &self,
        rva: u32,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Option<Function> {
        let (mut begin, mut end, mut uw) = self.lookup_pdata_with_reader(rva, read)?;
        let mut frags = Vec::new();
        for _ in 0..=MAX_CHAIN {
            let u = parse_unwind_with_reader(self.base, uw & !3, read);
            if let Some(parent) = u.chain {
                frags.push((begin, end));
                let (pb, pe, puw) = self.find_pdata_by_begin(parent, read)?;
                begin = pb;
                end = pe;
                uw = puw;
            } else {
                return Some(Function {
                    begin,
                    end,
                    frags,
                    frame_reg: u.frame_reg,
                    allocs: u.allocs,
                    saves: u.saves,
                    handler: u.flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0,
                    unwind_ok: u.ok,
                });
            }
        }
        None
    }

    /// Resolve `rva` to its primary [`Function`] over a mapped image slice.
    pub fn resolve_primary(&self, rva: u32, bytes: &[u8]) -> Option<Function> {
        let reader = read_from_slice(self.base, bytes);
        self.resolve_primary_with_reader(rva, &reader)
    }

    /// Check in O(log N) whether `rva` lies inside a chained
    /// (`UNW_FLAG_CHAININFO`) `.pdata` fragment belonging to `primary_begin`.
    /// Returns `Some((frag_begin, frag_end))` if so.
    pub fn chain_fragment_for_primary(
        &self,
        rva: u32,
        primary_begin: u32,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Option<(u32, u32)> {
        let (begin, end, mut uw) = self.lookup_pdata_with_reader(rva, read)?;
        if begin == primary_begin {
            return Some((begin, end));
        }
        for _ in 0..MAX_CHAIN {
            let u = parse_unwind_with_reader(self.base, uw & !3, read);
            let parent = u.chain?;
            if parent == primary_begin {
                return Some((begin, end));
            }
            let (_, _, puw) = self.find_pdata_by_begin(parent, read)?;
            uw = puw;
        }
        None
    }

    /// Binary search `.pdata`, distinguishing "not present" (`Ok(None)`) from
    /// a failed memory read (`Err(())`) so unreadable `.pdata` pages are never
    /// misclassified as handler-free leaf functions.
    fn lookup_pdata_checked(
        &self,
        rva: u32,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Result<Option<(u32, u32, u32)>, ()> {
        if self.pdata_count == 0 {
            return Ok(None);
        }
        let (mut lo, mut hi) = (0u32, self.pdata_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (begin, _, _) = self.read_pdata_entry(mid, read).ok_or(())?;
            if begin <= rva {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        let (begin, end, uw) = self.read_pdata_entry(lo - 1, read).ok_or(())?;
        if rva >= begin && rva < end && self.in_exec(begin, end) {
            Ok(Some((begin, end, uw)))
        } else {
            Ok(None)
        }
    }

    /// Resolve a direct local call target VA `va` into a primary handler-free
    /// `.pdata` function entry or a handler-free executable leaf region.
    pub(crate) fn resolve_local_callee_with_reader(
        &self,
        va: u64,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
    ) -> Option<crate::escape::LocalCallee> {
        let rva = u32::try_from(va.checked_sub(self.base)?).ok()?;
        if rva >= self.size_of_image {
            return None;
        }
        match self.lookup_pdata_checked(rva, read).ok()? {
            Some((begin, end, uw)) => {
                if rva != begin {
                    return None;
                }
                let u = parse_unwind_with_reader(self.base, uw & !3, read);
                if !u.ok
                    || u.chain.is_some()
                    || u.flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0
                {
                    return None;
                }
                Some(crate::escape::LocalCallee::Pdata {
                    begin: self.base + begin as u64,
                    end: self.base + end as u64,
                })
            }
            None => {
                let (sec_lo, sec_hi) = self.exec_section_of(rva)?;
                Some(crate::escape::LocalCallee::Leaf {
                    sec_start: self.base + sec_lo as u64,
                    sec_end: self.base + sec_hi as u64,
                })
            }
        }
    }

    /// Slice fast path of [`PdataIndex::resolve_local_callee_with_reader`].
    pub(crate) fn resolve_local_callee(
        &self,
        va: u64,
        bytes: &[u8],
    ) -> Option<crate::escape::LocalCallee> {
        let reader = read_from_slice(self.base, bytes);
        self.resolve_local_callee_with_reader(va, &reader)
    }
}

impl<'a> Image<'a> {
    /// Parse a mapped image at `base`. `None` unless PE32+ AMD64.
    pub fn parse(base: u64, bytes: &'a [u8]) -> Option<Image<'a>> {
        let h = headers(bytes)?;
        let idx = PdataIndex::parse(base, bytes)?;
        let mut img = Image {
            base,
            bytes,
            exec: idx.exec,
            readonly: idx.readonly,
            funcs: Vec::new(),
            pdata_entries: 0,
            nocapture_iat: idx.nocapture_iat,
            max4_arg_iat: idx.max4_arg_iat,
            size_of_image: idx.size_of_image,
            pdata_rva: idx.pdata_rva,
            pdata_count: idx.pdata_count,
        };
        img.parse_pdata(&h);
        Some(img)
    }

    fn in_exec(&self, lo: u32, hi: u32) -> bool {
        if lo >= hi {
            return false;
        }
        let i = self.exec.partition_point(|&(a, _)| a <= lo);
        i > 0 && hi <= self.exec[i - 1].1
    }

    fn parse_pdata(&mut self, h: &Headers) {
        let b = self.bytes;
        let Some((rva, size)) = data_dir(b, h, DIR_EXCEPTION) else {
            return;
        };
        let n = size / 12;
        let mut prim: Vec<Function> = Vec::new();
        let mut frags: Vec<(u32, u32, u32)> = Vec::new(); // (begin, end, primary begin)
        for k in 0..n {
            let e = rva + k * 12;
            let (Some(begin), Some(end), Some(uw)) =
                (rd_u32(b, e), rd_u32(b, e + 4), rd_u32(b, e + 8))
            else {
                break;
            };
            if !self.in_exec(begin, end) {
                continue;
            }
            self.pdata_entries += 1;
            let u = parse_unwind(b, uw as usize & !3);
            if let Some(mut parent) = u.chain {
                // Follow the chain to the primary entry.
                let mut ok = false;
                for _ in 0..MAX_CHAIN {
                    // The chained RUNTIME_FUNCTION's unwind info may chain again.
                    let at = self.find_pdata_unwind(h, parent);
                    match at.map(|uw| parse_unwind(b, uw as usize & !3)) {
                        Some(pu) if pu.chain.is_some() => parent = pu.chain.unwrap_or(0),
                        Some(_) => {
                            ok = true;
                            break;
                        }
                        None => break,
                    }
                }
                if ok {
                    frags.push((begin, end, parent));
                }
                continue;
            }
            prim.push(Function {
                begin,
                end,
                frags: Vec::new(),
                frame_reg: u.frame_reg,
                allocs: u.allocs,
                saves: u.saves,
                handler: u.flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0,
                unwind_ok: u.ok,
            });
        }
        prim.sort_unstable_by_key(|f| f.begin);
        prim.dedup_by_key(|f| f.begin);
        for (fb, fe, p) in frags {
            if let Ok(i) = prim.binary_search_by_key(&p, |f| f.begin) {
                prim[i].frags.push((fb, fe));
            }
        }
        self.funcs = prim;
    }

    /// `UnwindData` RVA of the `.pdata` entry starting at `begin`.
    fn find_pdata_unwind(&self, h: &Headers, begin: u32) -> Option<u32> {
        let b = self.bytes;
        let (rva, size) = data_dir(b, h, DIR_EXCEPTION)?;
        let n = size / 12;
        // `.pdata` is sorted by BeginAddress.
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let m = rd_u32(b, rva + mid * 12)?;
            if m < begin {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo < n && rd_u32(b, rva + lo * 12)? == begin).then(|| rd_u32(b, rva + lo * 12 + 8))?
    }

    /// Bytes at RVA `rva` (to the end of the image).
    pub fn at(&self, rva: u32) -> &[u8] {
        self.bytes.get(rva as usize..).unwrap_or(&[])
    }

    /// Is the IAT slot at VA `slot` a known non-capturing CRT import?
    pub fn is_nocapture_slot(&self, slot: u64) -> bool {
        slot.checked_sub(self.base)
            .and_then(|r| u32::try_from(r).ok())
            .is_some_and(|r| self.nocapture_iat.binary_search(&r).is_ok())
    }

    /// Is the IAT slot at VA `slot` a known frozen `<= 4`-argument Win64 import?
    pub fn is_max4_arg_slot(&self, slot: u64) -> bool {
        slot.checked_sub(self.base)
            .and_then(|r| u32::try_from(r).ok())
            .is_some_and(|r| self.max4_arg_iat.binary_search(&r).is_ok())
    }

    /// The primary function whose range or fragment contains `va`.
    pub fn function_at(&self, va: u64) -> Option<&Function> {
        let rva = u32::try_from(va.checked_sub(self.base)?).ok()?;
        let i = self.funcs.partition_point(|f| f.begin <= rva);
        if i > 0 && rva < self.funcs[i - 1].end {
            return Some(&self.funcs[i - 1]);
        }
        self.funcs
            .iter()
            .find(|f| f.frags.iter().any(|&(a, b)| rva >= a && rva < b))
    }

    fn exec_section_of(&self, rva: u32) -> Option<(u32, u32)> {
        let i = self.exec.partition_point(|&(a, _)| a <= rva);
        if i > 0 && rva < self.exec[i - 1].1 {
            Some(self.exec[i - 1])
        } else {
            None
        }
    }

    fn read_pdata_entry_slice(&self, idx: u32) -> Option<(u32, u32, u32)> {
        if idx >= self.pdata_count {
            return None;
        }
        let off = (self.pdata_rva as usize).checked_add((idx as usize).checked_mul(12)?)?;
        Some((
            rd_u32(self.bytes, off)?,
            rd_u32(self.bytes, off + 4)?,
            rd_u32(self.bytes, off + 8)?,
        ))
    }

    fn lookup_pdata_slice(&self, rva: u32) -> Result<Option<(u32, u32, u32)>, ()> {
        if self.pdata_count == 0 {
            return Ok(None);
        }
        let (mut lo, mut hi) = (0u32, self.pdata_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (begin, _, _) = self.read_pdata_entry_slice(mid).ok_or(())?;
            if begin <= rva {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return Ok(None);
        }
        let (begin, end, uw) = self.read_pdata_entry_slice(lo - 1).ok_or(())?;
        if rva >= begin && rva < end && self.in_exec(begin, end) {
            Ok(Some((begin, end, uw)))
        } else {
            Ok(None)
        }
    }

    fn find_pdata_by_begin_slice(&self, begin: u32) -> Option<(u32, u32, u32)> {
        let (mut lo, mut hi) = (0u32, self.pdata_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (m, _, _) = self.read_pdata_entry_slice(mid)?;
            if m < begin {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= self.pdata_count {
            return None;
        }
        let (b, e, uw) = self.read_pdata_entry_slice(lo)?;
        (b == begin && self.in_exec(b, e)).then_some((b, e, uw))
    }

    /// Resolve a direct local call target VA `va` (exact parity with
    /// [`PdataIndex::resolve_local_callee_with_reader`]).
    pub(crate) fn resolve_local_callee(&self, va: u64) -> Option<crate::escape::LocalCallee> {
        let rva = u32::try_from(va.checked_sub(self.base)?).ok()?;
        if rva >= self.size_of_image {
            return None;
        }
        match self.lookup_pdata_slice(rva).ok()? {
            Some((begin, end, uw)) => {
                if rva != begin {
                    return None;
                }
                let u = parse_unwind(self.bytes, uw as usize & !3);
                if !u.ok
                    || u.chain.is_some()
                    || u.flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0
                {
                    return None;
                }
                Some(crate::escape::LocalCallee::Pdata {
                    begin: self.base + begin as u64,
                    end: self.base + end as u64,
                })
            }
            None => {
                let (sec_lo, sec_hi) = self.exec_section_of(rva)?;
                Some(crate::escape::LocalCallee::Leaf {
                    sec_start: self.base + sec_lo as u64,
                    sec_end: self.base + sec_hi as u64,
                })
            }
        }
    }

    /// Check in O(log N) whether `rva` belongs to a chained fragment of
    /// `primary_begin` (exact parity with [`PdataIndex::chain_fragment_for_primary`]).
    pub(crate) fn chain_fragment_for_primary(
        &self,
        rva: u32,
        primary_begin: u32,
    ) -> Option<(u32, u32)> {
        let (begin, end, mut uw) = self.lookup_pdata_slice(rva).ok()??;
        if begin == primary_begin {
            return Some((begin, end));
        }
        for _ in 0..MAX_CHAIN {
            let u = parse_unwind(self.bytes, uw as usize & !3);
            let parent = u.chain?;
            if parent == primary_begin {
                return Some((begin, end));
            }
            let (_, _, puw) = self.find_pdata_by_begin_slice(parent)?;
            uw = puw;
        }
        None
    }
}
