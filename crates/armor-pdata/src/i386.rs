//! i386 (PE32) whole-function stack-escape proofs without unwind tables.
//!
//! PE32 images carry no `.pdata`, so function bounds come from the code
//! itself: an analysis starts at a *verified anchor* (an export, the entry
//! point, a `.reloc` code pointer, or a direct `call` target decoded from an
//! earlier verified function), decodes by recursive descent, and accepts the
//! function only when its bytes `[entry, end)` are fully explained by decoded
//! instructions plus padding and nothing outside it can enter `(entry, end)`.
//!
//! Fixed-base images (`IMAGE_FILE_RELOCS_STRIPPED`, no `.reloc`) are indexed
//! at their `ImageBase`: a 1-byte-stride scan for 4-byte values that are code
//! VAs replaces `.reloc` as the interior-entry evidence, and boundary-checked
//! `call rel32` targets and data-section code pointers replace `.reloc`
//! anchors.
//!
//! The dataflow mirrors [`crate::escape`] for 32-bit code, with a two-anchor
//! `ESP` domain: `Base(o)` (`entry_esp + o`) and `Aligned(o)` (`A + o` after
//! one `and esp, -N`, `A <= entry_esp + o_and`). Soundness model and limits:
//! docs/ARCHITECTURE.md (`.pdata` stack escape).

use crate::escape::{Config, Escape};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;
use armor_core::policy::AddrRange;
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register, RflagsBits,
};

/// Largest image indexed.
const MAX_IMAGE: u32 = 256 << 20;
/// Largest total executable size scanned for `rel32` branches.
const MAX_EXEC: u64 = 48 << 20;
/// Largest function span `[entry, end)`.
const MAX_FN_BYTES: u32 = 64 << 10;
/// Offsets beyond this magnitude are unknown.
const MAX_OFF: i64 = 1 << 30;
/// Neighbourhood scanned for `rel8` branches into the function.
const REL8_WIN: u32 = 130;
/// Longest linear sweep back to a known instruction start.
const SWEEP: u32 = 16 << 10;
/// Instruction budget of one callee summary.
const SUM_INSTS: usize = 2048;
/// Callee summaries per analysis.
const SUM_BUDGET: usize = 32;
/// Maximum call depth of `summary` / `summarize`.
const SUM_DEPTH: u32 = 3;
/// Instruction budget of one neighbour descent ([`code_not`]).
const DESCENT: usize = 8192;
/// Largest jump table (entries) resolved for one indirect `jmp`.
const MAX_SWITCH: u32 = 4096;
/// Instruction visits of one nocapture summary.
const NC_INSTS: usize = 1024;
/// Nocapture summaries per analysis.
const NC_BUDGET: usize = 64;
/// Nesting of nocapture summaries (0 = the direct callee).
const NC_DEPTH: u32 = 3;
/// Largest jump table resolved inside a callee summary (`nc_walk` / `summarize`).
const NC_MAX_SWITCH: u32 = 64;
/// Tracked tainted / entry-value stack slots in one summary state.
const NC_SLOTS: usize = 16;
/// `arg_mask`: every outgoing stack slot may be tainted.
const ALL: u64 = u64::MAX;
/// Summary own-frame offsets after `and esp, -N` live at `AL + k` (`k <= 0`).
const AL: i32 = -(1 << 28);
/// Largest summary offset magnitude in either anchor.
const NC_OFF: i64 = 1 << 26;

const EAX: usize = 0;
const ESP: usize = 4;
const EBP: usize = 5;

/// Why a function could not be analysed (0 instructions proven).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Bail {
    /// Invalid / truncated decode or code outside an executable section.
    Decode,
    /// Two decoded instructions overlap.
    Overlap,
    /// Bytes inside `[entry, end)` that are neither decoded code nor padding.
    Gap,
    /// Something outside the function can enter `(entry, end)`.
    InteriorEntry,
    /// Branch out of the function with a live frame (`esp != entry`).
    OutOfRange,
    /// Register/memory-indirect jump (other than an import thunk).
    IndirectJump,
    /// `ESP` write the analysis cannot follow where it must (`enter`, `pusha`, a second `and esp`).
    DynamicStack,
    /// `ret` with `esp != entry`.
    UnbalancedRet,
    /// More than `Config::max_insts` instructions or `MAX_FN_BYTES`.
    TooBig,
    /// Far control flow, `call $+5`, TSX, ...
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Private,
    Escaped(Escape),
    Bailed(Bail),
}

// ---------------------------------------------------------------- PE32 index

/// CRT routines (cdecl) that read/write through pointer arguments but never
/// keep them, paired with their exact 32-bit cdecl argument byte width.
/// `Rtl*Memory` from `crate::pe` are stdcall on i386: listed in `NTDLL_STDCALL`.
const NOCAPTURE: &[(&[u8], u16)] = &[
    (b"memcpy", 12),
    (b"memmove", 12),
    (b"memset", 12),
    (b"memcmp", 12),
    (b"memchr", 12),
    (b"_memicmp", 12),
    (b"wmemcpy", 12),
    (b"wmemmove", 12),
    (b"wmemset", 12),
    (b"wmemcmp", 12),
    (b"wmemchr", 12),
    (b"strlen", 4),
    (b"strnlen", 8),
    (b"wcslen", 4),
    (b"wcsnlen", 8),
    (b"strcmp", 8),
    (b"strncmp", 12),
    (b"wcscmp", 8),
    (b"wcsncmp", 12),
    (b"_stricmp", 8),
    (b"_strnicmp", 12),
    (b"_wcsicmp", 8),
    (b"_wcsnicmp", 12),
    (b"strcpy", 8),
    (b"strncpy", 12),
    (b"wcscpy", 8),
    (b"wcsncpy", 12),
    (b"strcat", 8),
    (b"strncat", 12),
    (b"wcscat", 8),
    (b"wcsncat", 12),
    (b"strchr", 8),
    (b"strrchr", 8),
    (b"wcschr", 8),
    (b"wcsrchr", 8),
    (b"strstr", 8),
    (b"wcsstr", 8),
    (b"strspn", 8),
    (b"strcspn", 8),
    (b"strpbrk", 8),
    (b"wcsspn", 8),
    (b"wcscspn", 8),
    (b"wcspbrk", 8),
    // Bounded safe-CRT `_s` buffer routines (cdecl, no callbacks).
    (b"memcpy_s", 16),
    (b"memmove_s", 16),
    (b"wmemcpy_s", 16),
    (b"wmemmove_s", 16),
    (b"strcpy_s", 12),
    (b"strncpy_s", 16),
    (b"strcat_s", 12),
    (b"strncat_s", 16),
    (b"wcscpy_s", 12),
    (b"wcsncpy_s", 16),
    (b"wcscat_s", 12),
    (b"wcsncat_s", 16),
    // Single-pointer cdecl string-to-number conversions (no `endptr` out-param).
    (b"atoi", 4),
    (b"atol", 4),
    (b"atof", 4),
    (b"_atoi64", 4),
    (b"_wtoi", 4),
    (b"_wtol", 4),
    (b"_wtof", 4),
    (b"_wtoi64", 4),
];

/// Further cdecl CRT routines: `ESP` is unchanged after the call (pointer
/// arguments still escape).
const CDECL: &[&[u8]] = &[
    b"malloc",
    b"calloc",
    b"realloc",
    b"free",
    b"_aligned_malloc",
    b"_aligned_free",
    b"_aligned_realloc",
    b"puts",
    b"printf",
    b"fprintf",
    b"sprintf",
    b"snprintf",
    b"_snprintf",
    b"vsnprintf",
    b"abort",
    b"exit",
    b"_exit",
    b"rand",
    b"srand",
    b"sqrt",
    b"sin",
    b"cos",
    b"tan",
    b"atan",
    b"atan2",
    b"pow",
    b"exp",
    b"log",
    b"log10",
    b"floor",
    b"ceil",
    b"fmod",
    b"fabs",
    b"strtol",
    b"strtoul",
    b"strtod",
    b"qsort",
    b"time",
    b"clock",
    b"_time64",
    b"fflush",
    b"fwrite",
    b"fread",
    b"fopen",
    b"fclose",
    b"getenv",
    b"setvbuf",
    b"__acrt_iob_func",
    b"_errno",
];

fn crt_dll(name: &[u8]) -> bool {
    let mut low = [0u8; 16];
    let n = name.len().min(16);
    for (d, s) in low.iter_mut().zip(&name[..n]) {
        *d = s.to_ascii_lowercase();
    }
    let l = &low[..n];
    l.starts_with(b"api-ms-win-crt-")
        || l.starts_with(b"msvcr")
        || l.starts_with(b"ucrtbase")
        || l.starts_with(b"vcruntime")
}

/// Well-known immutable Win32 `KERNEL32.dll` stdcall imports and their exact
/// i386 `ret imm16` parameter byte counts. Used ONLY for caller `ESP` delta and
/// argument-window sizing (never `NoCapture`: frame pointers still escape).
/// Note: `Sleep` is intentionally omitted to preserve unknown-stdcall gating coverage.
const KERNEL32_STDCALL: &[(&[u8], u16)] = &[
    (b"GetLastError", 0),
    (b"GetCurrentThreadId", 0),
    (b"GetCurrentProcessId", 0),
    (b"GetTickCount", 0),
    (b"GetTickCount64", 0),
    (b"GetProcessHeap", 0),
    (b"GetCurrentProcess", 0),
    (b"GetCurrentThread", 0),
    (b"GetACP", 0),
    (b"GetOEMCP", 0),
    (b"GetVersion", 0),
    (b"GetCommandLineA", 0),
    (b"GetCommandLineW", 0),
    (b"IsDebuggerPresent", 0),
    (b"TlsAlloc", 0),
    (b"SwitchToThread", 0),
    (b"GetThreadLocale", 0),
    (b"GetUserDefaultLCID", 0),
    (b"GetSystemDefaultLCID", 0),
    (b"GetUserDefaultLangID", 0),
    (b"GetConsoleCP", 0),
    (b"GetConsoleOutputCP", 0),
    (b"SetLastError", 4),
    (b"TlsGetValue", 4),
    (b"TlsFree", 4),
    (b"FlsGetValue", 4),
    (b"FlsFree", 4),
    (b"FlsAlloc", 4),
    (b"EnterCriticalSection", 4),
    (b"LeaveCriticalSection", 4),
    (b"TryEnterCriticalSection", 4),
    (b"DeleteCriticalSection", 4),
    (b"InitializeCriticalSection", 4),
    (b"InitializeSRWLock", 4),
    (b"AcquireSRWLockExclusive", 4),
    (b"ReleaseSRWLockExclusive", 4),
    (b"TryAcquireSRWLockExclusive", 4),
    (b"AcquireSRWLockShared", 4),
    (b"ReleaseSRWLockShared", 4),
    (b"TryAcquireSRWLockShared", 4),
    (b"InitializeConditionVariable", 4),
    (b"WakeConditionVariable", 4),
    (b"WakeAllConditionVariable", 4),
    (b"CloseHandle", 4),
    (b"InterlockedIncrement", 4),
    (b"InterlockedDecrement", 4),
    (b"QueryPerformanceCounter", 4),
    (b"QueryPerformanceFrequency", 4),
    (b"GetSystemTimeAsFileTime", 4),
    (b"GetSystemTime", 4),
    (b"GetLocalTime", 4),
    (b"GetSystemInfo", 4),
    (b"GetNativeSystemInfo", 4),
    (b"GetStdHandle", 4),
    (b"SetEvent", 4),
    (b"ResetEvent", 4),
    (b"PulseEvent", 4),
    (b"ReleaseMutex", 4),
    (b"OutputDebugStringA", 4),
    (b"OutputDebugStringW", 4),
    (b"lstrlenA", 4),
    (b"lstrlenW", 4),
    (b"GetModuleHandleA", 4),
    (b"GetModuleHandleW", 4),
    (b"LoadLibraryA", 4),
    (b"LoadLibraryW", 4),
    (b"FreeLibrary", 4),
    (b"LocalFree", 4),
    (b"LocalLock", 4),
    (b"LocalUnlock", 4),
    (b"LocalSize", 4),
    (b"GlobalFree", 4),
    (b"GlobalLock", 4),
    (b"GlobalUnlock", 4),
    (b"GlobalSize", 4),
    (b"GetFileType", 4),
    (b"ResumeThread", 4),
    (b"SuspendThread", 4),
    (b"GetThreadPriority", 4),
    (b"GetPriorityClass", 4),
    (b"FlushFileBuffers", 4),
    (b"SetEndOfFile", 4),
    (b"FindClose", 4),
    (b"DeleteFileA", 4),
    (b"DeleteFileW", 4),
    (b"GetFileAttributesA", 4),
    (b"GetFileAttributesW", 4),
    (b"SetCurrentDirectoryA", 4),
    (b"SetCurrentDirectoryW", 4),
    (b"RemoveDirectoryA", 4),
    (b"RemoveDirectoryW", 4),
    (b"UnmapViewOfFile", 4),
    (b"HeapDestroy", 4),
    (b"GlobalMemoryStatus", 4),
    (b"GlobalMemoryStatusEx", 4),
    (b"GetVersionExA", 4),
    (b"GetVersionExW", 4),
    (b"IsProcessorFeaturePresent", 4),
    (b"ExitProcess", 4),
    (b"ExitThread", 4),
    (b"SetErrorMode", 4),
    (b"GetTimeZoneInformation", 4),
    (b"SetUnhandledExceptionFilter", 4),
    (b"EncodePointer", 4),
    (b"DecodePointer", 4),
    (b"GetDriveTypeA", 4),
    (b"GetDriveTypeW", 4),
    (b"TlsSetValue", 8),
    (b"FlsSetValue", 8),
    (b"SleepEx", 8),
    (b"InterlockedExchange", 8),
    (b"InterlockedExchangeAdd", 8),
    (b"WaitForSingleObject", 8),
    (b"GetProcAddress", 8),
    (b"LocalAlloc", 8),
    (b"GlobalAlloc", 8),
    (b"InitializeCriticalSectionAndSpinCount", 8),
    (b"FileTimeToSystemTime", 8),
    (b"SystemTimeToFileTime", 8),
    (b"FileTimeToLocalFileTime", 8),
    (b"LocalFileTimeToFileTime", 8),
    (b"CompareFileTime", 8),
    (b"SetThreadPriority", 8),
    (b"SetThreadAffinityMask", 8),
    (b"SetThreadIdealProcessor", 8),
    (b"GetExitCodeThread", 8),
    (b"GetExitCodeProcess", 8),
    (b"TerminateThread", 8),
    (b"TerminateProcess", 8),
    (b"GetFileSize", 8),
    (b"GetFileSizeEx", 8),
    (b"GetFileInformationByHandle", 8),
    (b"FindFirstFileA", 8),
    (b"FindFirstFileW", 8),
    (b"FindNextFileA", 8),
    (b"FindNextFileW", 8),
    (b"CreateDirectoryA", 8),
    (b"CreateDirectoryW", 8),
    (b"MoveFileA", 8),
    (b"MoveFileW", 8),
    (b"SetFileAttributesA", 8),
    (b"SetFileAttributesW", 8),
    (b"GetCurrentDirectoryA", 8),
    (b"GetCurrentDirectoryW", 8),
    (b"GetTempPathA", 8),
    (b"GetTempPathW", 8),
    (b"GetSystemDirectoryA", 8),
    (b"GetSystemDirectoryW", 8),
    (b"GetWindowsDirectoryA", 8),
    (b"GetWindowsDirectoryW", 8),
    (b"IsBadReadPtr", 8),
    (b"IsBadWritePtr", 8),
    (b"SetStdHandle", 8),
    (b"SetEnvironmentVariableA", 8),
    (b"SetEnvironmentVariableW", 8),
    (b"lstrcmpA", 8),
    (b"lstrcmpW", 8),
    (b"lstrcmpiA", 8),
    (b"lstrcmpiW", 8),
    (b"lstrcpyA", 8),
    (b"lstrcpyW", 8),
    (b"lstrcatA", 8),
    (b"lstrcatW", 8),
    (b"GetCPInfo", 8),
    (b"HeapAlloc", 12),
    (b"HeapFree", 12),
    (b"HeapSize", 12),
    (b"HeapCreate", 12),
    (b"HeapValidate", 12),
    (b"VirtualFree", 12),
    (b"VirtualQuery", 12),
    (b"InterlockedCompareExchange", 12),
    (b"ReleaseSemaphore", 12),
    (b"GetModuleFileNameA", 12),
    (b"GetModuleFileNameW", 12),
    (b"WaitForSingleObjectEx", 12),
    (b"InitializeCriticalSectionEx", 12),
    (b"SleepConditionVariableCS", 12),
    (b"LoadLibraryExA", 12),
    (b"LoadLibraryExW", 12),
    (b"GetModuleHandleExA", 12),
    (b"GetModuleHandleExW", 12),
    (b"CreateMutexA", 12),
    (b"CreateMutexW", 12),
    (b"OpenMutexA", 12),
    (b"OpenMutexW", 12),
    (b"OpenEventA", 12),
    (b"OpenEventW", 12),
    (b"CopyFileA", 12),
    (b"CopyFileW", 12),
    (b"MoveFileExA", 12),
    (b"MoveFileExW", 12),
    (b"GetEnvironmentVariableA", 12),
    (b"GetEnvironmentVariableW", 12),
    (b"lstrcpynA", 12),
    (b"lstrcpynW", 12),
    (b"MulDiv", 12),
    (b"FlushInstructionCache", 12),
    (b"GetFileAttributesExA", 12),
    (b"GetFileAttributesExW", 12),
    (b"HeapReAlloc", 16),
    (b"VirtualAlloc", 16),
    (b"VirtualProtect", 16),
    (b"SleepConditionVariableSRW", 16),
    (b"WaitForMultipleObjects", 16),
    (b"CreateEventA", 16),
    (b"CreateEventW", 16),
    (b"CreateSemaphoreA", 16),
    (b"CreateSemaphoreW", 16),
    (b"SetFilePointer", 16),
    (b"GetFullPathNameA", 16),
    (b"GetFullPathNameW", 16),
    (b"GetFileTime", 16),
    (b"SetFileTime", 16),
    (b"GetOverlappedResult", 16),
    (b"RaiseException", 16),
    (b"GetLocaleInfoA", 16),
    (b"GetLocaleInfoW", 16),
    (b"GetDiskFreeSpaceExA", 16),
    (b"GetDiskFreeSpaceExW", 16),
    (b"ReadFile", 20),
    (b"WriteFile", 20),
    (b"WaitForMultipleObjectsEx", 20),
    (b"MapViewOfFile", 20),
    (b"SetFilePointerEx", 20),
    (b"GetProcessTimes", 20),
    (b"GetThreadTimes", 20),
    (b"MultiByteToWideChar", 24),
    (b"CreateThread", 24),
    (b"CreateFileMappingA", 24),
    (b"CreateFileMappingW", 24),
    (b"LCMapStringA", 24),
    (b"LCMapStringW", 24),
    (b"CreateFileA", 28),
    (b"CreateFileW", 28),
    (b"DuplicateHandle", 28),
    (b"FormatMessageA", 28),
    (b"FormatMessageW", 28),
    (b"WideCharToMultiByte", 32),
    (b"DeviceIoControl", 32),
];

/// Frozen Win32 `USER32.dll` stdcall imports (never variadic `wsprintf*`, never `NoCapture`).
const USER32_STDCALL: &[(&[u8], u16)] = &[
    (b"GetActiveWindow", 0),
    (b"GetFocus", 0),
    (b"GetForegroundWindow", 0),
    (b"GetCapture", 0),
    (b"ReleaseCapture", 0),
    (b"GetDesktopWindow", 0),
    (b"GetMessageTime", 0),
    (b"GetMessagePos", 0),
    (b"GetDoubleClickTime", 0),
    (b"GetCursor", 0),
    (b"CloseClipboard", 0),
    (b"EmptyClipboard", 0),
    (b"WaitMessage", 0),
    (b"GetInputState", 0),
    (b"GetKeyState", 4),
    (b"GetAsyncKeyState", 4),
    (b"GetSystemMetrics", 4),
    (b"ShowCursor", 4),
    (b"SetCursor", 4),
    (b"GetCursorPos", 4),
    (b"ClipCursor", 4),
    (b"GetClipCursor", 4),
    (b"GetKeyboardState", 4),
    (b"SetKeyboardState", 4),
    (b"IsWindow", 4),
    (b"IsWindowVisible", 4),
    (b"IsWindowEnabled", 4),
    (b"IsIconic", 4),
    (b"IsZoomed", 4),
    (b"DestroyWindow", 4),
    (b"UpdateWindow", 4),
    (b"SetFocus", 4),
    (b"SetActiveWindow", 4),
    (b"SetForegroundWindow", 4),
    (b"BringWindowToTop", 4),
    (b"SetCapture", 4),
    (b"GetParent", 4),
    (b"GetDC", 4),
    (b"GetWindowDC", 4),
    (b"TranslateMessage", 4),
    (b"DispatchMessageA", 4),
    (b"DispatchMessageW", 4),
    (b"PostQuitMessage", 4),
    (b"MessageBeep", 4),
    (b"OpenClipboard", 4),
    (b"GetClipboardData", 4),
    (b"IsClipboardFormatAvailable", 4),
    (b"GetQueueStatus", 4),
    (b"RegisterClassA", 4),
    (b"RegisterClassW", 4),
    (b"RegisterClassExA", 4),
    (b"RegisterClassExW", 4),
    (b"DestroyIcon", 4),
    (b"DestroyCursor", 4),
    (b"DestroyMenu", 4),
    (b"GetMenu", 4),
    (b"GetKeyboardLayout", 4),
    (b"GetWindowTextLengthA", 4),
    (b"GetWindowTextLengthW", 4),
    (b"SetRectEmpty", 4),
    (b"SetCursorPos", 8),
    (b"ShowWindow", 8),
    (b"EnableWindow", 8),
    (b"GetClientRect", 8),
    (b"GetWindowRect", 8),
    (b"ClientToScreen", 8),
    (b"ScreenToClient", 8),
    (b"ReleaseDC", 8),
    (b"BeginPaint", 8),
    (b"EndPaint", 8),
    (b"GetWindowLongA", 8),
    (b"GetWindowLongW", 8),
    (b"GetClassLongA", 8),
    (b"GetClassLongW", 8),
    (b"GetWindowThreadProcessId", 8),
    (b"SetWindowTextA", 8),
    (b"SetWindowTextW", 8),
    (b"LoadCursorA", 8),
    (b"LoadCursorW", 8),
    (b"LoadIconA", 8),
    (b"LoadIconW", 8),
    (b"MapVirtualKeyA", 8),
    (b"MapVirtualKeyW", 8),
    (b"KillTimer", 8),
    (b"SetParent", 8),
    (b"GetWindow", 8),
    (b"IsChild", 8),
    (b"FindWindowA", 8),
    (b"FindWindowW", 8),
    (b"UnregisterClassA", 8),
    (b"UnregisterClassW", 8),
    (b"SetClipboardData", 8),
    (b"MonitorFromWindow", 8),
    (b"GetMonitorInfoA", 8),
    (b"GetMonitorInfoW", 8),
    (b"SetMenu", 8),
    (b"GetDlgItem", 8),
    (b"EndDialog", 8),
    (b"CopyRect", 8),
    (b"EqualRect", 8),
    (b"ValidateRect", 8),
    (b"ChangeDisplaySettingsA", 8),
    (b"ChangeDisplaySettingsW", 8),
    (b"SetWindowLongA", 12),
    (b"SetWindowLongW", 12),
    (b"GetWindowTextA", 12),
    (b"GetWindowTextW", 12),
    (b"InvalidateRect", 12),
    (b"GetUpdateRect", 12),
    (b"AdjustWindowRect", 12),
    (b"EnumDisplaySettingsA", 12),
    (b"EnumDisplaySettingsW", 12),
    (b"GetKeyNameTextA", 12),
    (b"GetKeyNameTextW", 12),
    (b"FillRect", 12),
    (b"OffsetRect", 12),
    (b"InflateRect", 12),
    (b"IntersectRect", 12),
    (b"UnionRect", 12),
    (b"PtInRect", 12),
    (b"RegisterRawInputDevices", 12),
    (b"GetRawInputDeviceList", 12),
    (b"DefWindowProcA", 16),
    (b"DefWindowProcW", 16),
    (b"SendMessageA", 16),
    (b"SendMessageW", 16),
    (b"PostMessageA", 16),
    (b"PostMessageW", 16),
    (b"GetMessageA", 16),
    (b"GetMessageW", 16),
    (b"MessageBoxA", 16),
    (b"MessageBoxW", 16),
    (b"AdjustWindowRectEx", 16),
    (b"SetTimer", 16),
    (b"SystemParametersInfoA", 16),
    (b"SystemParametersInfoW", 16),
    (b"LoadStringA", 16),
    (b"LoadStringW", 16),
    (b"EnumDisplayDevicesA", 16),
    (b"EnumDisplayDevicesW", 16),
    (b"EnumDisplayMonitors", 16),
    (b"SetWindowsHookExA", 16),
    (b"SetWindowsHookExW", 16),
    (b"CallNextHookEx", 16),
    (b"PeekMessageA", 20),
    (b"PeekMessageW", 20),
    (b"CallWindowProcA", 20),
    (b"CallWindowProcW", 20),
    (b"SetRect", 20),
    (b"GetRawInputData", 20),
    (b"DrawTextA", 20),
    (b"DrawTextW", 20),
    (b"MsgWaitForMultipleObjects", 20),
    (b"ToAscii", 20),
    (b"MoveWindow", 24),
    (b"LoadImageA", 24),
    (b"LoadImageW", 24),
    (b"ToUnicode", 24),
    (b"SetWindowPos", 28),
    (b"CreateWindowExA", 48),
    (b"CreateWindowExW", 48),
];

/// Frozen Win32 `GDI32.dll` stdcall imports (never `NoCapture`).
const GDI32_STDCALL: &[(&[u8], u16)] = &[
    (b"GdiFlush", 0),
    (b"DeleteObject", 4),
    (b"DeleteDC", 4),
    (b"CreateCompatibleDC", 4),
    (b"GetStockObject", 4),
    (b"SwapBuffers", 4),
    (b"GetPixelFormat", 4),
    (b"SaveDC", 4),
    (b"CreateSolidBrush", 4),
    (b"CreateFontIndirectA", 4),
    (b"CreateFontIndirectW", 4),
    (b"SelectObject", 8),
    (b"GetDeviceCaps", 8),
    (b"SetBkMode", 8),
    (b"SetTextColor", 8),
    (b"SetBkColor", 8),
    (b"RestoreDC", 8),
    (b"ChoosePixelFormat", 8),
    (b"GetTextMetricsA", 8),
    (b"GetTextMetricsW", 8),
    (b"GetDeviceGammaRamp", 8),
    (b"SetDeviceGammaRamp", 8),
    (b"SetPixelFormat", 12),
    (b"CreateCompatibleBitmap", 12),
    (b"GetObjectA", 12),
    (b"GetObjectW", 12),
    (b"CreatePen", 12),
    (b"LineTo", 12),
    (b"MoveToEx", 16),
    (b"DescribePixelFormat", 16),
    (b"GetTextExtentPoint32A", 16),
    (b"GetTextExtentPoint32W", 16),
    (b"Rectangle", 20),
    (b"TextOutA", 20),
    (b"TextOutW", 20),
    (b"CreateDIBSection", 24),
    (b"BitBlt", 36),
    (b"StretchBlt", 44),
];

/// Frozen Win32 `WINMM.dll` stdcall imports (never `NoCapture`).
const WINMM_STDCALL: &[(&[u8], u16)] = &[
    (b"timeGetTime", 0),
    (b"joyGetNumDevs", 0),
    (b"waveOutGetNumDevs", 0),
    (b"waveInGetNumDevs", 0),
    (b"timeBeginPeriod", 4),
    (b"timeEndPeriod", 4),
    (b"timeKillEvent", 4),
    (b"waveOutClose", 4),
    (b"waveOutReset", 4),
    (b"waveOutPause", 4),
    (b"waveOutRestart", 4),
    (b"timeGetDevCaps", 8),
    (b"timeGetSystemTime", 8),
    (b"joyGetPos", 8),
    (b"joyGetPosEx", 8),
    (b"waveOutSetVolume", 8),
    (b"waveOutGetVolume", 8),
    (b"joyGetDevCapsA", 12),
    (b"joyGetDevCapsW", 12),
    (b"PlaySoundA", 12),
    (b"PlaySoundW", 12),
    (b"waveOutPrepareHeader", 12),
    (b"waveOutUnprepareHeader", 12),
    (b"waveOutWrite", 12),
    (b"waveOutGetPosition", 12),
    (b"waveOutGetDevCapsA", 12),
    (b"waveOutGetDevCapsW", 12),
    (b"mciSendStringA", 16),
    (b"mciSendStringW", 16),
    (b"timeSetEvent", 20),
    (b"waveOutOpen", 24),
];

/// Frozen Win32 `ADVAPI32.dll` stdcall imports (never `NoCapture`).
const ADVAPI32_STDCALL: &[(&[u8], u16)] = &[
    (b"RegCloseKey", 4),
    (b"RegFlushKey", 4),
    (b"GetUserNameA", 8),
    (b"GetUserNameW", 8),
    (b"RegDeleteKeyA", 8),
    (b"RegDeleteKeyW", 8),
    (b"RegDeleteValueA", 8),
    (b"RegDeleteValueW", 8),
    (b"CryptReleaseContext", 8),
    (b"CryptGenRandom", 12),
    (b"RegOpenKeyA", 12),
    (b"RegOpenKeyW", 12),
    (b"RegCreateKeyA", 12),
    (b"RegCreateKeyW", 12),
    (b"RegOpenKeyExA", 20),
    (b"RegOpenKeyExW", 20),
    (b"CryptAcquireContextA", 20),
    (b"CryptAcquireContextW", 20),
    (b"RegQueryValueExA", 24),
    (b"RegQueryValueExW", 24),
    (b"RegSetValueExA", 24),
    (b"RegSetValueExW", 24),
    (b"RegCreateKeyExA", 36),
    (b"RegCreateKeyExW", 36),
];

/// Frozen Win32 `WS2_32.dll` stdcall imports (never `NoCapture`).
const WS2_32_STDCALL: &[(&[u8], u16)] = &[
    (b"WSAGetLastError", 0),
    (b"WSACleanup", 0),
    (b"WSASetLastError", 4),
    (b"closesocket", 4),
    (b"htonl", 4),
    (b"ntohl", 4),
    (b"htons", 4),
    (b"ntohs", 4),
    (b"inet_addr", 4),
    (b"inet_ntoa", 4),
    (b"gethostbyname", 4),
    (b"freeaddrinfo", 4),
    (b"WSAStartup", 8),
    (b"shutdown", 8),
    (b"listen", 8),
    (b"gethostname", 8),
    (b"socket", 12),
    (b"bind", 12),
    (b"connect", 12),
    (b"accept", 12),
    (b"getsockname", 12),
    (b"getpeername", 12),
    (b"ioctlsocket", 12),
    (b"gethostbyaddr", 12),
    (b"send", 16),
    (b"recv", 16),
    (b"getaddrinfo", 16),
    (b"select", 20),
    (b"setsockopt", 20),
    (b"getsockopt", 20),
    (b"sendto", 24),
    (b"recvfrom", 24),
];

/// Frozen Win32 `NTDLL.dll` stdcall imports (never `NoCapture`).
const NTDLL_STDCALL: &[(&[u8], u16)] = &[
    (b"NtYieldExecution", 0),
    (b"RtlGetLastWin32Error", 0),
    (b"RtlEnterCriticalSection", 4),
    (b"RtlLeaveCriticalSection", 4),
    (b"RtlTryEnterCriticalSection", 4),
    (b"RtlDeleteCriticalSection", 4),
    (b"RtlInitializeCriticalSection", 4),
    (b"RtlInitializeSRWLock", 4),
    (b"RtlAcquireSRWLockExclusive", 4),
    (b"RtlReleaseSRWLockExclusive", 4),
    (b"RtlTryAcquireSRWLockExclusive", 4),
    (b"RtlAcquireSRWLockShared", 4),
    (b"RtlReleaseSRWLockShared", 4),
    (b"RtlTryAcquireSRWLockShared", 4),
    (b"RtlInitializeConditionVariable", 4),
    (b"RtlWakeConditionVariable", 4),
    (b"RtlWakeAllConditionVariable", 4),
    (b"NtClose", 4),
    (b"ZwClose", 4),
    (b"RtlSetLastWin32Error", 4),
    (b"RtlZeroMemory", 8),
    (b"RtlInitializeCriticalSectionAndSpinCount", 8),
    (b"NtDelayExecution", 8),
    (b"NtQueryPerformanceCounter", 8),
    (b"RtlAllocateHeap", 12),
    (b"RtlFreeHeap", 12),
    (b"RtlSizeHeap", 12),
    (b"RtlFillMemory", 12),
    (b"RtlMoveMemory", 12),
    (b"RtlCopyMemory", 12),
    (b"RtlCompareMemory", 12),
    (b"NtWaitForSingleObject", 12),
    (b"RtlReAllocateHeap", 16),
    (b"NtQuerySystemInformation", 16),
    (b"NtFreeVirtualMemory", 16),
    (b"NtQueryInformationProcess", 20),
    (b"NtQueryInformationThread", 20),
    (b"NtProtectVirtualMemory", 20),
    (b"NtAllocateVirtualMemory", 24),
];

/// Frozen Win32 `OLE32.dll` stdcall imports (never `NoCapture`).
const OLE32_STDCALL: &[(&[u8], u16)] = &[
    (b"CoUninitialize", 0),
    (b"CoInitialize", 4),
    (b"CoTaskMemAlloc", 4),
    (b"CoTaskMemFree", 4),
    (b"CoCreateGuid", 4),
    (b"CoInitializeEx", 8),
    (b"CoTaskMemRealloc", 8),
    (b"CLSIDFromString", 8),
    (b"IIDFromString", 8),
    (b"StringFromGUID2", 12),
    (b"CoCreateInstance", 20),
];

/// Frozen Win32 `XINPUT1_3.dll` / `XINPUT1_4.dll` / `XINPUT9_1_0.dll` stdcall imports.
const XINPUT_STDCALL: &[(&[u8], u16)] = &[
    (b"XInputEnable", 4),
    (b"XInputGetState", 8),
    (b"XInputSetState", 8),
    (b"XInputGetCapabilities", 12),
    (b"XInputGetBatteryInformation", 12),
    (b"XInputGetKeystroke", 12),
    (b"XInputGetDSoundAudioDeviceGuids", 12),
    (b"XInputGetAudioDeviceIds", 20),
];

fn stdcall_table(name: &[u8]) -> Option<&'static [(&'static [u8], u16)]> {
    if name.eq_ignore_ascii_case(b"kernel32.dll") {
        Some(KERNEL32_STDCALL)
    } else if name.eq_ignore_ascii_case(b"user32.dll") {
        Some(USER32_STDCALL)
    } else if name.eq_ignore_ascii_case(b"gdi32.dll") {
        Some(GDI32_STDCALL)
    } else if name.eq_ignore_ascii_case(b"winmm.dll") {
        Some(WINMM_STDCALL)
    } else if name.eq_ignore_ascii_case(b"advapi32.dll") {
        Some(ADVAPI32_STDCALL)
    } else if name.eq_ignore_ascii_case(b"ws2_32.dll") {
        Some(WS2_32_STDCALL)
    } else if name.eq_ignore_ascii_case(b"ntdll.dll") {
        Some(NTDLL_STDCALL)
    } else if name.eq_ignore_ascii_case(b"ole32.dll") {
        Some(OLE32_STDCALL)
    } else if name.eq_ignore_ascii_case(b"xinput1_3.dll")
        || name.eq_ignore_ascii_case(b"xinput1_4.dll")
        || name.eq_ignore_ascii_case(b"xinput9_1_0.dll")
    {
        Some(XINPUT_STDCALL)
    } else {
        None
    }
}

/// Import slot class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Import {
    /// cdecl, pointer args not captured.
    NoCapture,
    /// cdecl, may capture.
    Cdecl,
    /// Well-known stdcall (`ret n`), may capture (`ESP` delta only).
    Stdcall(u16),
    /// Anything else (unknown WinAPI / unknown DLLs).
    Other,
}

/// Immutable per-module index (no instruction decoding beyond the `rel32`
/// byte scan).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Index {
    pub base: u64,
    pub size_of_image: u32,
    /// Executable section RVA ranges, sorted.
    pub exec: Vec<(u32, u32)>,
    /// Sorted `(iat_slot_va, class, arg_bytes)` for CRT and Win32 stdcall imports.
    slots: Vec<(u32, Import, u16)>,
    /// Verified anchors (exports, entry point, `.reloc` code pointers, SafeSEH
    /// handlers; fixed-base images: boundary-checked scan roots), sorted RVAs.
    pub roots: Vec<u32>,
    /// Every `.reloc` / export / entry target inside an executable section (sorted RVAs).
    pub ext: Vec<u32>,
    /// `E8/E9/0F 8x rel32` byte-scan hits into executable sections:
    /// `(target_rva, source_rva | CALL_BIT)`, sorted by target.
    rel32: Vec<(u32, u32)>,
    /// Functions with a DWARF LSDA (landing pads): RVA ranges.
    pub eh: Vec<(u32, u32)>,
    pub relocs: u32,
    /// Fixed-base image without relocations (`IMAGE_FILE_RELOCS_STRIPPED` or
    /// no `.reloc`), indexed at its `ImageBase`.
    pub fixed: bool,
    /// Fixed-base images only: every 4-byte window (any alignment) outside
    /// the headers and `.rsrc` whose value is a VA in an executable section,
    /// `(target_rva, source_rva)` sorted. A superset of what `.reloc` would list.
    ptrs: Vec<(u32, u32)>,
    /// Readable, non-writable section RVA ranges (`.text`, `.rdata`), sorted:
    /// where a bounded jump table may live.
    ro: Vec<(u32, u32)>,
    /// Relocatable images only: `(target_rva, site_rva)` of every HIGHLOW
    /// relocation whose target is in an executable section, sorted.
    rel_src: Vec<(u32, u32)>,
    /// Relocatable images only: `(target_rva, site_rva)` of every HIGHLOW
    /// relocation whose target is in a non-executable read-only section, sorted.
    ro_rel_src: Vec<(u32, u32)>,
    /// Relocatable images only: sorted site RVAs of EVERY HIGHLOW relocation
    /// (any target section). An x86 opcode byte never lies inside `[site, site+4)`.
    rel_sites: Vec<u32>,
    /// Exact anchors that are not relocation targets (entry point, exports,
    /// SafeSEH handlers), sorted.
    anch: Vec<u32>,
    /// Fixed-base images only: `(start, end)` ranges scanned by `ptr_scan`
    /// (image minus headers and `.rsrc`).
    scan_ranges: [(u32, u32); 2],
}

const CALL_BIT: u32 = 1 << 31;

fn rd16(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        b.get(o..o.checked_add(2)?)?.try_into().ok()?,
    ))
}

fn rd32(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        b.get(o..o.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn cstr(b: &[u8], o: usize) -> Option<&[u8]> {
    let s = b.get(o..)?;
    let n = s.iter().take(256).position(|&c| c == 0)?;
    Some(&s[..n])
}

impl Index {
    /// Index a mapped PE32 image (`img[0]` is at `base`, `img.len() >= SizeOfImage`).
    /// `None` unless the image is i386, its executable sections are not
    /// writable, and it is relocatable or mapped at its fixed `ImageBase`.
    pub fn parse(base: u64, img: &[u8]) -> Option<Index> {
        if img.get(0..2)? != b"MZ" {
            return None;
        }
        let pe = rd32(img, 0x3c)? as usize;
        if img.get(pe..pe + 4)? != b"PE\0\0" || rd16(img, pe + 4)? != 0x014c {
            return None;
        }
        let nsec = rd16(img, pe + 6)? as usize;
        let opt_size = rd16(img, pe + 20)? as usize;
        let chars = rd16(img, pe + 22)?;
        let opt = pe + 24;
        if rd16(img, opt)? != 0x010b || opt_size < 96 {
            return None;
        }
        let entry = rd32(img, opt + 16)?;
        let image_base = rd32(img, opt + 28)?;
        let size_of_image = rd32(img, opt + 56)?;
        if size_of_image == 0
            || size_of_image > MAX_IMAGE
            || (img.len() as u64) < size_of_image as u64
        {
            return None;
        }
        let img = &img[..size_of_image as usize];
        let ndirs = rd32(img, opt + 92)?.min(16) as usize;
        let dir = |i: usize| -> (u32, u32) {
            if i >= ndirs || 96 + 8 * i + 8 > opt_size {
                return (0, 0);
            }
            (
                rd32(img, opt + 96 + 8 * i).unwrap_or(0),
                rd32(img, opt + 100 + 8 * i).unwrap_or(0),
            )
        };
        let mut exec = Vec::new();
        let mut ro = Vec::new();
        let mut eh_frame = None;
        let sec = opt + opt_size;
        if nsec == 0 || nsec > 96 {
            return None;
        }
        for k in 0..nsec {
            let s = sec + 40 * k;
            let name = img.get(s..s + 8)?;
            let vsize = rd32(img, s + 8)?;
            let va = rd32(img, s + 12)?;
            let raw = rd32(img, s + 16)?;
            let ch = rd32(img, s + 36)?;
            let len = if vsize != 0 { vsize } else { raw };
            let end = va.checked_add(len)?.min(size_of_image);
            if va >= end {
                continue;
            }
            if ch & 0x2000_0020 != 0 {
                if ch & 0x8000_0000 != 0 {
                    return None; // writable code
                }
                exec.push((va, end));
            }
            if ch & 0x8000_0000 == 0 && ch & 0x6000_0020 != 0 {
                ro.push((va, end));
            }
            if name.starts_with(b".eh_fram") {
                eh_frame = Some((va, end));
            }
        }
        exec.sort_unstable();
        ro.sort_unstable();
        if exec.is_empty() || exec.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>() > MAX_EXEC {
            return None;
        }
        let in_exec = |r: u32| exec.iter().any(|&(a, b)| r >= a && r < b);
        let to_rva = |va: u32| {
            (va as u64)
                .checked_sub(base)
                .filter(|&r| r < size_of_image as u64)
                .map(|r| r as u32)
        };

        let mut ext = Vec::new();
        let mut roots = Vec::new();
        let mut anch = Vec::new();
        let mut rel_src = Vec::new();
        let mut ro_rel_src = Vec::new();
        let mut rel_sites = Vec::new();
        if entry != 0 && in_exec(entry) {
            roots.push(entry);
            anch.push(entry);
        }
        // Relocations: every HIGHLOW code pointer is an anchor. Without them
        // (`IMAGE_FILE_RELOCS_STRIPPED`, `/FIXED`) the image only runs at its
        // `ImageBase`, and the pointer scan below stands in for `.reloc`.
        let (rr, rs) = dir(5);
        let fixed = chars & 0x0001 != 0 || rr == 0 || rs < 8;
        if fixed && base != u64::from(image_base) {
            return None;
        }
        let mut relocs = 0u32;
        let mut o = rr as usize;
        let rend = if fixed {
            0
        } else {
            (rr as usize).checked_add(rs as usize)?.min(img.len())
        };
        while o + 8 <= rend {
            let page = rd32(img, o)?;
            let bsz = rd32(img, o + 4)? as usize;
            if bsz < 8 || o + bsz > rend {
                break;
            }
            for e in (o + 8..o + bsz).step_by(2) {
                let w = rd16(img, e)?;
                match w >> 12 {
                    0 => {}
                    3 => {
                        relocs += 1;
                        let site = page.wrapping_add(u32::from(w & 0xfff)) as usize;
                        rel_sites.push(site as u32);
                        if let Some(v) = rd32(img, site)
                            && let Some(t) = to_rva(v)
                        {
                            if in_exec(t) {
                                roots.push(t);
                                rel_src.push((t, site as u32));
                            } else if ro.iter().any(|&(a, b)| t >= a && t < b) {
                                ro_rel_src.push((t, site as u32));
                            }
                        }
                    }
                    _ => return None, // not a PE32 relocation
                }
            }
            o += bsz;
        }
        if relocs == 0 && !fixed {
            return None;
        }
        // Exports.
        let (er, es) = dir(0);
        if er != 0 && es >= 40 {
            let e = er as usize;
            let nfun = rd32(img, e + 20)?.min(1 << 16) as usize;
            let funs = rd32(img, e + 28)? as usize;
            for k in 0..nfun {
                let f = rd32(img, funs + 4 * k)?;
                // Forwarders point into the export directory.
                if f != 0 && !(f >= er && f < er + es) && in_exec(f) {
                    roots.push(f);
                    anch.push(f);
                }
            }
        }
        // SafeSEH handler table (load config: SEHandlerTable/SEHandlerCount).
        let (lr, ls) = dir(10);
        if lr != 0 && ls >= 0x48 {
            let l = lr as usize;
            let lsz = rd32(img, l)? as usize;
            if lsz >= 0x48 {
                let tab = rd32(img, l + 0x40)?;
                let cnt = rd32(img, l + 0x44)?.min(1 << 16) as usize;
                if let Some(t) = to_rva(tab) {
                    for k in 0..cnt {
                        if let Some(h) = rd32(img, t as usize + 4 * k)
                            && in_exec(h)
                        {
                            roots.push(h);
                            anch.push(h);
                        }
                    }
                }
            }
        }
        let hdr = rd32(img, opt + 60).unwrap_or(0).min(size_of_image);
        let rsrc = dir(2);
        let (ra, rb) = if rsrc.0 != 0 {
            (
                rsrc.0.min(size_of_image),
                rsrc.0.saturating_add(rsrc.1).min(size_of_image),
            )
        } else {
            (size_of_image, size_of_image)
        };
        let scan_ranges = [(hdr, ra.max(hdr)), (rb.max(hdr), size_of_image)];
        let mut ptrs = if fixed {
            ptr_scan(img, base, &exec, scan_ranges)
        } else {
            Vec::new()
        };

        // CRT and known Win32 stdcall imports.
        let mut slots = Vec::new();
        let (ir, _) = dir(1);
        if ir != 0 {
            let mut d = ir as usize;
            for _ in 0..512 {
                let oft = rd32(img, d)?;
                let name = rd32(img, d + 12)?;
                let ft = rd32(img, d + 16)?;
                if name == 0 && ft == 0 {
                    break;
                }
                if oft != 0 {
                    let dll = cstr(img, name as usize)?;
                    let is_crt = crt_dll(dll);
                    let std_tbl = if is_crt { None } else { stdcall_table(dll) };
                    if is_crt || std_tbl.is_some() {
                        for k in 0..4096usize {
                            let th = rd32(img, oft as usize + 4 * k)?;
                            if th == 0 {
                                break;
                            }
                            if th & 0x8000_0000 != 0 {
                                continue;
                            }
                            let Some(n) = cstr(img, th as usize + 2) else {
                                continue;
                            };
                            let (class, arg_bytes) = if is_crt {
                                if let Some(&(_, bytes)) =
                                    NOCAPTURE.iter().find(|&&(nm, _)| nm == n)
                                {
                                    (Import::NoCapture, bytes)
                                } else if CDECL.contains(&n) {
                                    (Import::Cdecl, 0)
                                } else {
                                    continue;
                                }
                            } else if let Some(&(_, bytes)) =
                                std_tbl.and_then(|tbl| tbl.iter().find(|&&(nm, _)| nm == n))
                            {
                                (Import::Stdcall(bytes), bytes)
                            } else {
                                continue;
                            };
                            let slot = (base as u32).wrapping_add(ft).wrapping_add(4 * k as u32);
                            slots.push((slot, class, arg_bytes));
                        }
                    }
                }
                d += 20;
            }
        }
        slots.sort_unstable_by_key(|s| s.0);

        // rel32 byte scan over every executable byte.
        let mut rel32 = Vec::new();
        for &(a, b) in &exec {
            let mut p = a as usize;
            while p < b as usize {
                let op = img[p];
                let (len, is_call) = match op {
                    0xe8 => (5usize, true),
                    0xe9 => (5, false),
                    0x0f if img.get(p + 1).is_some_and(|&x| x & 0xf0 == 0x80) => (6, false),
                    _ => {
                        p += 1;
                        continue;
                    }
                };
                if let Some(d) = rd32(img, p + len - 4)
                    && !(is_call && d == 0)
                {
                    let t = (p as u32).wrapping_add(len as u32).wrapping_add(d);
                    if in_exec(t) {
                        rel32.push((t, p as u32 | if is_call { CALL_BIT } else { 0 }));
                    }
                }
                p += 1;
            }
        }
        rel32.sort_unstable();

        // `ext` (targets that bail as interior entries) holds only the exact
        // anchors: the evidence behind a fixed-base scan root is its `rel32`
        // or pointer hit, which `analyze_fn` checks itself.
        ext.extend_from_slice(&roots);
        if fixed {
            fixed_roots(img, base, &exec, &rel32, &ptrs, &mut roots);
        }
        roots.sort_unstable();
        roots.dedup();

        let mut eh = Vec::new();
        if let Some((ea, eb)) = eh_frame {
            eh = parse_eh_frame(img, base, ea, eb)?;
        }
        ext.sort_unstable();
        ext.dedup();
        anch.sort_unstable();
        anch.dedup();
        rel_src.sort_unstable();
        ro_rel_src.sort_unstable();
        rel_sites.sort_unstable();
        rel_sites.dedup();
        // Trim geometric Vec growth slack (up to ~50% per table on large DLLs)
        // before publishing the long-lived `Index`.
        exec.shrink_to_fit();
        slots.shrink_to_fit();
        roots.shrink_to_fit();
        ext.shrink_to_fit();
        rel32.shrink_to_fit();
        eh.shrink_to_fit();
        ptrs.shrink_to_fit();
        ro.shrink_to_fit();
        rel_src.shrink_to_fit();
        ro_rel_src.shrink_to_fit();
        rel_sites.shrink_to_fit();
        anch.shrink_to_fit();
        Some(Index {
            base,
            size_of_image,
            exec,
            slots,
            roots,
            ext,
            rel32,
            eh,
            relocs,
            fixed,
            ptrs,
            ro,
            rel_src,
            ro_rel_src,
            rel_sites,
            anch,
            scan_ranges,
        })
    }

    /// Total heap + struct bytes held by this parsed module index.
    pub fn heap_bytes(&self) -> usize {
        use core::mem::size_of;
        size_of::<Self>()
            + self.exec.capacity() * size_of::<(u32, u32)>()
            + self.slots.capacity() * size_of::<(u32, Import, u16)>()
            + self.roots.capacity() * size_of::<u32>()
            + self.ext.capacity() * size_of::<u32>()
            + self.rel32.capacity() * size_of::<(u32, u32)>()
            + self.eh.capacity() * size_of::<(u32, u32)>()
            + self.ptrs.capacity() * size_of::<(u32, u32)>()
            + self.ro.capacity() * size_of::<(u32, u32)>()
            + self.rel_src.capacity() * size_of::<(u32, u32)>()
            + self.ro_rel_src.capacity() * size_of::<(u32, u32)>()
            + self.rel_sites.capacity() * size_of::<u32>()
            + self.anch.capacity() * size_of::<u32>()
    }

    /// `[rva, rva + len)` lies inside one readable, non-writable section.
    fn in_ro(&self, rva: u32, len: u32) -> bool {
        let Some(e) = rva.checked_add(len) else {
            return false;
        };
        self.ro.iter().any(|&(a, b)| rva >= a && e <= b)
    }

    /// `s` lies inside `[q, q + 4)` of a PE `HIGHLOW` relocation site (so `s`
    /// is part of a loader-patched 32-bit address, never an opcode byte).
    fn in_reloc(&self, s: u32) -> bool {
        let k = self.rel_sites.partition_point(|&q| q <= s);
        k > 0 && s < self.rel_sites[k - 1].saturating_add(4)
    }

    pub fn end(&self) -> u64 {
        self.base + self.size_of_image as u64
    }

    fn sec_end(&self, rva: u32) -> Option<u32> {
        self.exec
            .iter()
            .find(|&&(a, b)| rva >= a && rva < b)
            .map(|s| s.1)
    }

    pub fn in_exec(&self, rva: u32) -> bool {
        self.sec_end(rva).is_some()
    }

    /// Class of an IAT slot VA.
    pub fn import(&self, slot_va: u32) -> Import {
        self.import_with_args(slot_va).0
    }

    fn import_with_args(&self, slot_va: u32) -> (Import, u16) {
        match self.slots.binary_search_by_key(&slot_va, |s| s.0) {
            Ok(k) => (self.slots[k].1, self.slots[k].2),
            Err(_) => (Import::Other, 0),
        }
    }

    fn has_call_rel32(&self, rva: u32) -> bool {
        let k = self.rel32.partition_point(|h| h.0 < rva);
        self.rel32[k..]
            .iter()
            .take_while(|h| h.0 == rva)
            .any(|h| h.1 & CALL_BIT != 0)
    }

    /// A call/jump target is a known function entry (stop descent / tail call).
    fn is_entry(&self, rva: u32) -> bool {
        self.roots.binary_search(&rva).is_ok() || self.has_call_rel32(rva)
    }

    /// Up to `max` verified roots `<= rva`, nearest first, within `MAX_FN_BYTES`.
    pub fn roots_le(&self, rva: u32, out: &mut Vec<u32>, max: usize) {
        let k = self.roots.partition_point(|&r| r <= rva);
        for &r in self.roots[..k].iter().rev().take(max) {
            if rva - r < MAX_FN_BYTES {
                out.push(r);
            }
        }
    }
}

/// Fixed-base pointer scan. Without `.reloc`, every absolute code address
/// the linker wrote (vtables, callback and switch tables, SEH/C++ EH tables,
/// `push offset label`, `mov r, offset f`) is a little-endian `u32` equal to
/// its VA, so every 4-byte window at any offset whose value lands in an
/// executable section is a superset of them. Skipped: the headers and the
/// resource directory (`.rsrc` is compiled before the link and never
/// relocated, so it holds no linker-resolved address).
fn ptr_scan(
    img: &[u8],
    base: u64,
    exec: &[(u32, u32)],
    scan_ranges: [(u32, u32); 2],
) -> Vec<(u32, u32)> {
    let lo = exec.iter().map(|s| s.0).min().unwrap_or(0);
    let hi = exec.iter().map(|s| s.1).max().unwrap_or(0);
    let lo_va = (base as u32).wrapping_add(lo);
    let span = hi.saturating_sub(lo);
    let one = exec.len() == 1;
    let mut out = Vec::new();
    for (a, b) in scan_ranges {
        let Some(bytes) = img.get(a as usize..b as usize) else {
            continue;
        };
        for (k, w) in bytes.windows(4).enumerate() {
            let r = u32::from_le_bytes([w[0], w[1], w[2], w[3]]).wrapping_sub(lo_va);
            if r < span {
                let t = r + lo;
                if one || exec.iter().any(|&(x, y)| t >= x && t < y) {
                    out.push((t, a + k as u32));
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// Anchors of a fixed-base image besides the entry point, exports and
/// SafeSEH handlers: `call rel32` byte-scan targets and 4-byte aligned
/// data-section pointers (vtables, callback tables) that sit on a function
/// boundary (the section start, `int3` padding, or right after `ret`/`ret n`)
/// and decode to a real, non-padding instruction. Not proofs of a function
/// start: the residual assumption is that such a target is a real entry.
fn fixed_roots(
    img: &[u8],
    base: u64,
    exec: &[(u32, u32)],
    rel32: &[(u32, u32)],
    ptrs: &[(u32, u32)],
    roots: &mut Vec<u32>,
) {
    let sec = |r: u32| exec.iter().find(|&&(a, b)| r >= a && r < b).copied();
    let boundary = |t: u32| {
        let Some((a, b)) = sec(t) else { return false };
        let at = |k: u32| {
            t.checked_sub(k)
                .filter(|&p| p >= a)
                .map(|p| img[p as usize])
        };
        let edge = t == a || matches!(at(1), Some(0xcc | 0xc3)) || at(3) == Some(0xc2);
        if !edge {
            return false;
        }
        let code = &img[t as usize..(t as usize + 15).min(b as usize)];
        let i = Decoder::with_ip(32, code, base + t as u64, DecoderOptions::NONE).decode();
        !i.is_invalid() && !matches!(i.mnemonic(), Mnemonic::Int3 | Mnemonic::Nop)
    };
    let mut cand: Vec<u32> = rel32
        .iter()
        .filter(|h| h.1 & CALL_BIT != 0)
        .map(|h| h.0)
        .chain(
            ptrs.iter()
                .filter(|&&(_, s)| s % 4 == 0 && sec(s).is_none())
                .map(|p| p.0),
        )
        .collect();
    cand.sort_unstable();
    cand.dedup();
    roots.extend(cand.into_iter().filter(|&t| boundary(t)));
}

/// Read one DWARF pointer (`enc`) at `img[o]`; returns (value, bytes).
fn eh_ptr(img: &[u8], o: usize, enc: u8, field_va: u32) -> Option<(u32, usize)> {
    if enc == 0xff {
        return Some((0, 0));
    }
    let (raw, n): (u32, usize) = match enc & 0x0f {
        0x00 | 0x03 | 0x0b => (rd32(img, o)?, 4),
        0x02 | 0x0a => {
            let v = rd16(img, o)?;
            (
                if enc & 0x0f == 0x0a {
                    v as i16 as i32 as u32
                } else {
                    v as u32
                },
                2,
            )
        }
        _ => return None,
    };
    let v = match enc & 0x70 {
        0x00 => raw,
        0x10 => field_va.wrapping_add(raw),
        _ => return None,
    };
    if enc & 0x80 != 0 {
        return None;
    }
    Some((v, n))
}

fn uleb(img: &[u8], o: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for sh in (0..63).step_by(7) {
        let b = *img.get(*o)?;
        *o += 1;
        v |= u64::from(b & 0x7f) << sh;
        if b & 0x80 == 0 {
            return Some(v);
        }
    }
    None
}

/// Parse `.eh_frame`: RVA ranges of FDEs with a non-null LSDA. `None` on any
/// malformed or unsupported record (the module is then not indexed).
fn parse_eh_frame(img: &[u8], base: u64, a: u32, b: u32) -> Option<Vec<(u32, u32)>> {
    #[derive(Clone, Copy)]
    struct Cie {
        fde_enc: u8,
        lsda_enc: u8,
        z: bool,
    }
    let mut cies: BTreeMap<usize, Cie> = BTreeMap::new();
    let mut out = Vec::new();
    let mut o = a as usize;
    let end = b as usize;
    let va = |off: usize| (base as u32).wrapping_add(off as u32);
    while o + 4 <= end {
        let len = rd32(img, o)? as usize;
        if len == 0 {
            break;
        }
        if len == 0xffff_ffff {
            return None;
        }
        let rec = o + 4;
        let next = rec.checked_add(len)?;
        if next > end {
            return None;
        }
        let id = rd32(img, rec)?;
        if id == 0 {
            // CIE
            let mut p = rec + 4;
            let ver = *img.get(p)?;
            p += 1;
            let aug = cstr(img, p)?;
            p += aug.len() + 1;
            uleb(img, &mut p)?; // code align
            uleb(img, &mut p)?; // data align (sleb, same length)
            if ver == 1 {
                p += 1;
            } else {
                uleb(img, &mut p)?;
            }
            let mut c = Cie {
                fde_enc: 0,
                lsda_enc: 0xff,
                z: false,
            };
            if aug.first() == Some(&b'z') {
                c.z = true;
                uleb(img, &mut p)?;
                for &ch in &aug[1..] {
                    match ch {
                        b'L' => {
                            c.lsda_enc = *img.get(p)?;
                            p += 1;
                        }
                        b'R' => {
                            c.fde_enc = *img.get(p)?;
                            p += 1;
                        }
                        b'P' => {
                            let enc = *img.get(p)?;
                            p += 1;
                            let (_, n) = eh_ptr(img, p, enc & 0x7f, va(p))?;
                            p += n;
                        }
                        b'S' | b'B' => {}
                        _ => return None,
                    }
                }
            } else if !aug.is_empty() {
                return None;
            }
            cies.insert(o, c);
        } else {
            let cie_at = (rec).checked_sub(id as usize)?;
            let c = *cies.get(&cie_at)?;
            let mut p = rec + 4;
            let (begin, n) = eh_ptr(img, p, c.fde_enc, va(p))?;
            p += n;
            let (range, n) = eh_ptr(img, p, c.fde_enc & 0x0f, va(p))?;
            p += n;
            if c.z {
                let alen = uleb(img, &mut p)? as usize;
                if c.lsda_enc != 0xff && alen > 0 {
                    let (lsda, _) = eh_ptr(img, p, c.lsda_enc, va(p))?;
                    if lsda != 0 {
                        let r = begin.wrapping_sub(base as u32);
                        out.push((r, r.saturating_add(range)));
                    }
                }
            }
        }
        o = next;
    }
    out.sort_unstable();
    Some(out)
}

// ---------------------------------------------------------------- dataflow

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anc {
    Base,
    Al,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V {
    Top,
    Const(u32),
    Frame(Anc, i32),
    Derived(Anc, i32, i32),
    Maybe,
}

impl V {
    fn tainted(self) -> bool {
        matches!(self, V::Frame(..) | V::Derived(..) | V::Maybe)
    }

    fn join(self, o: V) -> V {
        if self == o {
            return self;
        }
        match (self, o) {
            (V::Frame(a, x), V::Frame(b, y)) if a == b => V::Derived(a, x.min(y), x.max(y)),
            (V::Frame(a, x), V::Derived(b, lo, hi)) | (V::Derived(b, lo, hi), V::Frame(a, x))
                if a == b =>
            {
                V::Derived(a, lo.min(x), hi.max(x))
            }
            (V::Derived(a, l0, h0), V::Derived(b, l1, h1)) if a == b => {
                V::Derived(a, l0.min(l1), h0.max(h1))
            }
            (a, b) if a.tainted() || b.tainted() => V::Maybe,
            _ => V::Top,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Esp {
    Known(Anc, i32),
    Unknown,
}

/// Lowest frame offset per anchor that any tainted pushed/spilled dword may point to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArgLo {
    base: i32,
    al: i32,
    unk: bool,
}

impl ArgLo {
    const NONE: ArgLo = ArgLo {
        base: i32::MAX,
        al: i32::MAX,
        unk: false,
    };
    const UNK: ArgLo = ArgLo {
        base: i32::MAX,
        al: i32::MAX,
        unk: true,
    };

    fn note(&mut self, v: V) {
        match v {
            V::Top | V::Const(_) => {}
            V::Frame(Anc::Base, o) | V::Derived(Anc::Base, o, _) => self.base = self.base.min(o),
            V::Frame(Anc::Al, o) | V::Derived(Anc::Al, o, _) => self.al = self.al.min(o),
            V::Maybe => self.unk = true,
        }
    }

    fn merge(&mut self, o: ArgLo) -> bool {
        let old = *self;
        self.base = self.base.min(o.base);
        self.al = self.al.min(o.al);
        self.unk |= o.unk;
        *self != old
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct St {
    esp: Esp,
    r: [V; 8],
    /// Bytes pushed since the last non-push `ESP` change (outgoing arguments).
    pushed: u16,
    /// Stack dwords that may hold a frame pointer (pushed tainted
    /// arguments or own-frame spills), relative to `ESP`: bit `k` = `[esp + 4k]`;
    /// [`ALL`]: any.
    arg_mask: u64,
    /// Lowest frame offset (per anchor) a tainted pushed/spilled value may point to.
    arg_lo: ArgLo,
    /// A frame address may have escaped on some path here
    /// ([`Config::temporal`]): stack memory is no longer tracked and
    /// nothing from here on is proven.
    esc: bool,
}

impl St {
    const ENTRY: St = St {
        esp: Esp::Known(Anc::Base, 0),
        r: [V::Top; 8],
        pushed: 0,
        arg_mask: 0,
        arg_lo: ArgLo::NONE,
        esc: false,
    };

    fn set_escaped(&mut self) {
        self.esc = true;
        self.arg_mask = 0;
        self.arg_lo = ArgLo::NONE;
    }

    fn get(&self, g: usize) -> V {
        if g == ESP {
            match self.esp {
                Esp::Known(a, o) => V::Frame(a, o),
                Esp::Unknown => V::Maybe,
            }
        } else {
            self.r[g]
        }
    }

    fn merge(&mut self, e: &St) -> bool {
        let mut ch = false;
        if e.esc && !self.esc {
            self.set_escaped();
            ch = true;
        }
        if self.esp != e.esp && self.esp != Esp::Unknown {
            self.esp = Esp::Unknown;
            ch = true;
        }
        for g in 0..8 {
            let j = self.r[g].join(e.r[g]);
            if j != self.r[g] {
                self.r[g] = j;
                ch = true;
            }
        }
        if e.pushed > self.pushed {
            self.pushed = e.pushed;
            ch = true;
        }
        if self.esc {
            return ch;
        }
        let m = if self.esp == Esp::Unknown && (self.arg_mask | e.arg_mask) != 0 {
            ALL
        } else {
            self.arg_mask | e.arg_mask
        };
        if m != self.arg_mask {
            self.arg_mask = m;
            ch = true;
        }
        if self.arg_lo.merge(e.arg_lo) {
            ch = true;
        }
        ch
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum A {
    NotFrame,
    Exact(Anc, i32),
    Must(Anc, i32, i32),
    Maybe,
}

fn gpr(r: Register) -> Option<usize> {
    let f = r.full_register32() as u32;
    let (a, z) = (Register::EAX as u32, Register::EDI as u32);
    (f >= a && f <= z).then(|| (f - a) as usize)
}

fn off32(x: u64) -> i64 {
    x as u32 as i32 as i64
}

fn bounded(o: i64) -> Option<i32> {
    (o.abs() <= MAX_OFF).then_some(o as i32)
}

fn addr(st: &St, seg: Register, base: Register, index: Register, scale: u32, disp: u64) -> A {
    if matches!(seg, Register::FS | Register::GS) {
        return A::NotFrame;
    }
    // 16-bit addressing (`67` prefix, `[bp+si]`) wraps at 64 KiB: never a frame address we can name.
    let narrow = |r: Register| r != Register::None && r.is_gpr() && r.size() != 4;
    if narrow(base) || narrow(index) {
        return A::Maybe;
    }
    let vb = gpr(base).map_or(V::Const(0), |g| st.get(g));
    let vi = gpr(index).map_or(V::Const(0), |g| st.get(g));
    let d = off32(disp);
    let s = scale as i64;
    match (vb, vi) {
        (V::Frame(a, o), V::Const(c)) => {
            bounded(o as i64 + (c as i32 as i64) * s + d).map_or(A::Maybe, |x| A::Exact(a, x))
        }
        (V::Const(c), V::Frame(a, o)) if scale == 1 => {
            bounded(o as i64 + c as i32 as i64 + d).map_or(A::Maybe, |x| A::Exact(a, x))
        }
        (V::Frame(a, o), V::Top) => bounded(o as i64 + d).map_or(A::Maybe, |x| A::Must(a, x, x)),
        (V::Top, V::Frame(a, o)) if scale == 1 => {
            bounded(o as i64 + d).map_or(A::Maybe, |x| A::Must(a, x, x))
        }
        (V::Derived(a, lo, hi), V::Const(_) | V::Top) => A::Must(a, lo, hi),
        (V::Const(_) | V::Top, V::Derived(a, lo, hi)) if scale == 1 => A::Must(a, lo, hi),
        (b, i) if b.tainted() || i.tainted() => A::Maybe,
        _ => A::NotFrame,
    }
}

fn lea_value(st: &St, base: Register, index: Register, scale: u32, disp: u64) -> V {
    match addr(st, Register::None, base, index, scale, disp) {
        A::Exact(a, o) => V::Frame(a, o),
        A::Must(a, lo, hi) => V::Derived(a, lo, hi),
        A::Maybe => V::Maybe,
        A::NotFrame => {
            let vb = gpr(base).map_or(V::Const(0), |g| st.get(g));
            let vi = gpr(index).map_or(V::Const(0), |g| st.get(g));
            match (vb, vi) {
                (V::Const(b), V::Const(i)) => V::Const(
                    b.wrapping_add(i.wrapping_mul(scale))
                        .wrapping_add(disp as u32),
                ),
                _ => V::Top,
            }
        }
    }
}

fn is_read(a: OpAccess) -> bool {
    matches!(
        a,
        OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

fn is_write(a: OpAccess) -> bool {
    matches!(
        a,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

#[derive(Clone, Copy)]
struct Mem {
    seg: Register,
    base: Register,
    index: Register,
    scale: u32,
    disp: u64,
    size: usize,
    access: OpAccess,
    vsib: bool,
}

struct Ins {
    i: Instruction,
    mem: Vec<Mem>,
    data_reads: u8,
    /// (gpr, size bytes, conditional)
    writes: Vec<(usize, usize, bool)>,
    writes_esp: bool,
    writes_non_gpr: bool,
    /// Touches FS/GS: segment-register operand, `lfs/lgs`, or a write through FS/GS.
    seg_write: bool,
    stack: bool,
}

fn prepare(i: Instruction, fac: &mut InstructionInfoFactory) -> Ins {
    let info = fac.info(&i);
    let mut mem = Vec::new();
    let mut addr_regs = 0u8;
    let mut stack = false;
    let mut seg_write = matches!(i.mnemonic(), Mnemonic::Lfs | Mnemonic::Lgs);
    for m in info.used_memory() {
        if let Some(b) = gpr(m.base()) {
            addr_regs |= 1 << b;
            stack |= b == ESP || b == EBP;
        }
        if let Some(x) = gpr(m.index()) {
            addr_regs |= 1 << x;
        }
        if matches!(m.access(), OpAccess::NoMemAccess | OpAccess::None) {
            continue;
        }
        if matches!(m.segment(), Register::FS | Register::GS) && is_write(m.access()) {
            seg_write = true;
        }
        mem.push(Mem {
            seg: m.segment(),
            base: m.base(),
            index: m.index(),
            scale: m.scale(),
            disp: m.displacement(),
            size: m.memory_size().size(),
            access: m.access(),
            vsib: m.vsib_size() != 0,
        });
    }
    for n in 0..i.op_count() {
        if i.op_kind(n) == OpKind::Register
            && matches!(i.op_register(n), Register::FS | Register::GS)
        {
            seg_write = true;
        }
    }
    let mut data_reads = 0u8;
    let mut writes = Vec::new();
    let mut writes_esp = false;
    let mut writes_non_gpr = false;
    for u in info.used_registers() {
        let r = u.register();
        match gpr(r) {
            Some(g) => {
                let explicit = (0..i.op_count())
                    .any(|n| i.op_kind(n) == OpKind::Register && gpr(i.op_register(n)) == Some(g));
                if is_read(u.access()) && (explicit || (g != ESP && addr_regs & (1 << g) == 0)) {
                    data_reads |= 1 << g;
                }
                if is_write(u.access()) {
                    if g == ESP {
                        writes_esp = true;
                    } else {
                        writes.push((
                            g,
                            r.size(),
                            matches!(u.access(), OpAccess::CondWrite | OpAccess::ReadCondWrite),
                        ));
                    }
                }
            }
            None => {
                if is_write(u.access()) && r != Register::None {
                    writes_non_gpr = true;
                }
            }
        }
    }
    Ins {
        i,
        mem,
        data_reads,
        writes,
        writes_esp,
        writes_non_gpr,
        seg_write,
        stack,
    }
}

fn imm(i: &Instruction, n: u32) -> Option<i64> {
    match i.op_kind(n) {
        OpKind::Immediate8
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32 => Some(i.immediate(n) as u32 as i32 as i64),
        _ => None,
    }
}

fn reg_op(i: &Instruction, n: u32) -> Option<usize> {
    (i.op_kind(n) == OpKind::Register)
        .then(|| gpr(i.op_register(n)))
        .flatten()
}

fn set(st: &mut St, g: usize, size: usize, v: V, cond: bool) {
    let old = st.r[g];
    let new = if size >= 4 {
        v
    } else if old.tainted() || v.tainted() {
        V::Maybe
    } else {
        V::Top
    };
    st.r[g] = if cond { old.join(new) } else { new };
}

enum Flow {
    Next,
    Stop,
}

enum Halt {
    Bail(Bail),
    Escape(Escape),
}

/// A call site's target as seen by the analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Callee {
    /// `(class, exact_arg_bytes)` for known CRT/Win32 imports (`exact_arg_bytes`
    /// is valid for `Import::NoCapture` and `Import::Stdcall(n)`).
    Import(Import, u16),
    Local(u32),
    Unknown,
}

fn arg_bits_mask(bytes: u16) -> u64 {
    let dwords = u32::from(bytes).div_ceil(4);
    if dwords >= 64 {
        ALL
    } else {
        (1u64 << dwords) - 1
    }
}

/// Inputs of a nocapture summary: which entry registers and outgoing stack
/// dwords (`[esp+4+4k]` at the callee entry, bit `k`; [`ALL`] = every
/// dword) may hold frame pointers, which of those registers may point to
/// memory holding a frame pointer (`dirty_regs`), whether memory reachable
/// through `stack` is clean (`clean_stack`), and whether `EBP` is the
/// caller's standard frame-pointer chain (`fp_ebp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NcKey {
    t: u32,
    regs: u8,
    dirty_regs: u8,
    stack: u64,
    clean_stack: bool,
    fp_ebp: bool,
}

impl NcKey {
    /// `self` is at least as conservative as `inner` for every taint/cleanliness input.
    fn subsumes(self, inner: NcKey) -> bool {
        inner.t == self.t
            && (inner.regs & !self.regs) == 0
            && (inner.dirty_regs & !self.dirty_regs) == 0
            && (self.stack == ALL || (inner.stack != ALL && (inner.stack & !self.stack) == 0))
            && (!self.clean_stack || inner.clean_stack)
            && (!self.fp_ebp || inner.fp_ebp)
    }
}

/// Pending unsigned `cmp reg, k`, `sub reg, k`, or `test reg, k` condition whose CF/ZF flags are live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlagKind {
    Cmp,
    Sub,
    Test,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CmpFlag {
    reg: u8,
    k: u32,
    kind: FlagKind,
}

/// [`Sv::T`] flag: may point into the callee's own frame.
const SV_OWN: u8 = 1;
/// [`Sv::T`] flag: may point to memory holding a frame pointer.
const SV_DIRTY: u8 = 2;

/// A register at the callee's `ret`, relative to its entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    /// Holds no frame pointer.
    Top,
    /// The entry value of that register.
    In(u8),
    /// May hold a frame pointer.
    Maybe,
}

/// Proven: the callee stores no tainted input (nor any pointer into its own
/// frame) outside its own frame, passes them only to proven callees, and
/// returns with `ESP` = entry + 4 + `pops` and `EBP` restored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NoCap {
    pops: u16,
    exit: [Exit; 8],
}

/// Summary value, relative to the callee entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sv {
    Top,
    Const(u32),
    /// The entry value of a GPR.
    In(u8),
    /// Callee entry `ESP` + offset.
    Own(i32),
    /// Derived from tainted values (`SV_OWN` | `SV_DIRTY`).
    T(u8),
}

impl Sv {
    fn tainted(self, regs: u8) -> bool {
        match self {
            Sv::In(g) => regs & (1 << g) != 0,
            Sv::Own(_) | Sv::T(_) => true,
            Sv::Top | Sv::Const(_) => false,
        }
    }

    fn own(self) -> bool {
        matches!(self, Sv::Own(_)) || matches!(self, Sv::T(f) if f & SV_OWN != 0)
    }

    fn dirty(self, dirty_regs: u8) -> bool {
        match self {
            Sv::In(g) => dirty_regs & (1 << g) != 0,
            Sv::T(f) => f & SV_DIRTY != 0,
            Sv::Own(_) | Sv::Top | Sv::Const(_) => false,
        }
    }

    fn flags(self, dirty_regs: u8) -> u8 {
        (if self.own() { SV_OWN } else { 0 }) | (if self.dirty(dirty_regs) { SV_DIRTY } else { 0 })
    }

    fn join(self, o: Sv, regs: u8, dirty_regs: u8) -> Sv {
        if self == o {
            return self;
        }
        if self.tainted(regs) || o.tainted(regs) {
            Sv::T(self.flags(dirty_regs) | o.flags(dirty_regs))
        } else {
            Sv::Top
        }
    }
}

/// Per-register small integer bounds `(lo, hi)` (`lo > hi`: unbounded).
type RegBounds = [(i16, i16); 8];
const NO_BOUNDS: RegBounds = [(1, 0); 8];

fn merge_bounds(a: &mut RegBounds, b: &RegBounds) {
    for g in 0..8 {
        if a[g] != b[g] {
            a[g] = (1, 0);
        }
    }
}

/// Summary state at one pc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ns {
    esp: i32,
    /// Entry-relative `ESP` at the one `and esp, -N` (`i32::MAX`: none).
    al: i32,
    /// Lowest entry-relative offset reserved above the aligned region (`<= 0`).
    /// Aligned accesses `[AL+d, AL+d+sz)` with `al + d + sz <= al_hi` stay
    /// disjoint from entry-relative slots `>= al_hi`, the return address, and
    /// caller arguments.
    al_hi: i32,
    r: [Sv; 8],
    n: u8,
    /// `(offset, value)` of 4-byte own-frame slots holding a non-`Top` value.
    slots: [(i32, Sv); NC_SLOTS],
    /// Caller stack-arg dwords `[entry_esp + 4 + 4k]` proven cleanly overwritten
    /// (bit `k`, `k < 64`), e.g. dead argument slots reused as float spills.
    arg_clean: u64,
    /// Per-GPR proven small integer ranges `(lo, hi)` for bounded switch resolution.
    bnd: RegBounds,
    /// Proven `(reg, mask)` with `(reg & mask) != 0` (from `test reg, mask; jne`).
    nz: Option<(u8, u32)>,
    /// Live CF/ZF condition from `cmp`/`sub`/`test reg, k`.
    cmp: Option<CmpFlag>,
}

impl Ns {
    fn get(&self, g: usize) -> Sv {
        if g == ESP {
            Sv::Own(self.esp)
        } else {
            self.r[g]
        }
    }

    fn slots(&self) -> &[(i32, Sv)] {
        &self.slots[..self.n as usize]
    }

    fn remove(&mut self, k: usize) {
        let n = self.n as usize;
        self.slots.copy_within(k + 1..n, k);
        self.n -= 1;
    }

    fn put(&mut self, o: i32, v: Sv) -> Option<()> {
        if let Some(e) = self.slots[..self.n as usize].iter_mut().find(|e| e.0 == o) {
            e.1 = v;
            return Some(());
        }
        if self.n as usize >= NC_SLOTS {
            return None;
        }
        self.slots[self.n as usize] = (o, v);
        self.n += 1;
        Some(())
    }

    /// Join `e` into `self`; `None` if `ESP` differs or the slots overflow.
    fn merge(&mut self, e: &Ns, regs: u8, dirty_regs: u8) -> Option<bool> {
        if self.esp != e.esp || self.al != e.al || self.al_hi != e.al_hi {
            return None;
        }
        let old = *self;
        for g in 0..8 {
            self.r[g] = self.r[g].join(e.r[g], regs, dirty_regs);
        }
        let mut k = 0;
        while k < self.n as usize {
            let (o, v) = self.slots[k];
            let w = e.slots().iter().find(|s| s.0 == o).map_or(Sv::Top, |s| s.1);
            let j = v.join(w, regs, dirty_regs);
            if j == Sv::Top {
                self.remove(k);
            } else {
                self.slots[k].1 = j;
                k += 1;
            }
        }
        for &(o, w) in e.slots() {
            if !old.slots().iter().any(|s| s.0 == o) {
                let j = w.join(Sv::Top, regs, dirty_regs);
                if j != Sv::Top {
                    self.put(o, j)?;
                }
            }
        }
        self.arg_clean &= e.arg_clean;
        merge_bounds(&mut self.bnd, &e.bnd);
        if self.nz != e.nz {
            self.nz = None;
        }
        if self.cmp != e.cmp {
            self.cmp = None;
        }
        Some(*self != old)
    }
}

/// Where a summary memory operand points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Na {
    /// Exact own-frame offset.
    Own(i32),
    /// Somewhere in the callee's own frame (or its caller's argument area).
    OwnAny,
    /// Memory reached through a tainted input (`true`: may hold a frame pointer).
    Caller(bool),
    /// Not frame memory.
    Other,
}

/// Proven `ESP` delta, optional upper bound on bytes read/written above
/// `[callee_entry_esp + 4]` (caller outgoing arguments), and whether incoming
/// `EBP` (and any stack slot where it is saved) is provably unread/unescaped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sum {
    pops: u16,
    max_arg: Option<u16>,
    ebp_clean: bool,
}

struct Ctx<'a> {
    ix: &'a Index,
    img: &'a [u8],
    entry: u32,
    /// `and esp, -N` fact: (Base offset before, N).
    align: Option<(i32, u32)>,
    /// Exclusion windows (callee argument slots of non-whitelisted calls).
    excl: Vec<(Anc, i32, i32)>,
    /// Lowest `ESP` seen per anchor.
    lo_base: i32,
    lo_al: i32,
    sums: BTreeMap<u32, Option<Sum>>,
    sum_budget: usize,
    /// Resolved switch `jmp` pc -> targets.
    switches: BTreeMap<u32, Vec<u32>>,
    /// Local nocapture summaries, memoized per (callee, inputs).
    ncs: BTreeMap<NcKey, Option<NoCap>>,
    nc_budget: usize,
    /// [`Config::temporal`].
    temporal: bool,
    /// First escape seen (the function's `Status` under `temporal`).
    escaped: Option<Escape>,
}

impl<'a> Ctx<'a> {
    fn new(ix: &'a Index, img: &'a [u8], entry: u32) -> Ctx<'a> {
        Ctx {
            ix,
            img,
            entry,
            align: None,
            excl: Vec::new(),
            lo_base: 0,
            lo_al: 0,
            sums: BTreeMap::new(),
            sum_budget: SUM_BUDGET,
            switches: BTreeMap::new(),
            ncs: BTreeMap::new(),
            nc_budget: NC_BUDGET,
            temporal: false,
            escaped: None,
        }
    }
}

impl Ctx<'_> {
    /// A frame address escapes here: drop the function (whole-frame model,
    /// locked frame access, segment write) or continue with it untracked.
    fn escape(&mut self, st: &mut St, e: Escape) -> Result<(), Halt> {
        if !self.temporal || matches!(e, Escape::Atomic | Escape::Handler) {
            return Err(Halt::Escape(e));
        }
        self.escaped.get_or_insert(e);
        st.set_escaped();
        Ok(())
    }

    /// `ESP` in Base coordinates: the largest value it may have.
    fn esp_ub(&self, e: Esp) -> Option<i64> {
        match e {
            Esp::Known(Anc::Base, x) => Some(x as i64),
            Esp::Known(Anc::Al, x) => self.align.map(|(o, _)| o as i64 + x as i64),
            Esp::Unknown => None,
        }
    }

    /// `[lo, hi)` in anchor `a` as a Base interval `[lo_min, hi_max)`.
    fn base_iv(&self, a: Anc, lo: i64, hi: i64) -> Option<(i64, i64)> {
        match a {
            Anc::Base => Some((lo, hi)),
            Anc::Al => self
                .align
                .map(|(o, n)| (o as i64 + lo - (n as i64 - 1), o as i64 + hi)),
        }
    }

    fn note_esp(&mut self, e: Esp) {
        match e {
            Esp::Known(Anc::Base, x) => self.lo_base = self.lo_base.min(x),
            Esp::Known(Anc::Al, x) => self.lo_al = self.lo_al.min(x),
            Esp::Unknown => {}
        }
    }

    fn frame_lo(&self, a: Anc) -> i64 {
        match a {
            Anc::Al => self.lo_al as i64,
            Anc::Base => {
                let al = self.align.map_or(i64::MAX, |(o, n)| {
                    o as i64 + self.lo_al as i64 - (n as i64 - 1)
                });
                (self.lo_base as i64).min(al)
            }
        }
    }

    fn excluded(&self, a: Anc, lo: i64, hi: i64) -> bool {
        let Some((l, h)) = self.base_iv(a, lo, hi) else {
            return true;
        };
        self.excl.iter().any(|&(b, x, y)| {
            if b == a {
                lo < y as i64 && hi > x as i64
            } else {
                self.base_iv(b, x as i64, y as i64)
                    .is_none_or(|(p, q)| l < q && h > p)
            }
        })
    }

    fn is_external_entry(&self, t: u32) -> bool {
        if self.switches.values().any(|v| v.binary_search(&t).is_ok()) {
            return false;
        }
        self.ix.is_entry(t)
    }

    fn read(&self, rva: u32, n: usize) -> Option<&[u8]> {
        let end = self.ix.sec_end(rva)?;
        let hi = (rva as usize + n).min(end as usize);
        self.img.get(rva as usize..hi)
    }

    fn decode(&self, rva: u32) -> Option<Instruction> {
        let b = self.read(rva, 15)?;
        let i = Decoder::with_ip(32, b, self.ix.base + rva as u64, DecoderOptions::NONE).decode();
        (!i.is_invalid()).then_some(i)
    }

    fn rva(&self, va: u64) -> Option<u32> {
        va.checked_sub(self.ix.base)
            .and_then(|r| u32::try_from(r).ok())
            .filter(|&r| r < self.ix.size_of_image)
    }

    /// Classify a `call` operand.
    fn callee(&self, i: &Instruction) -> Callee {
        match i.op0_kind() {
            OpKind::NearBranch32 => {
                let Some(t) = self.rva(i.near_branch_target()) else {
                    return Callee::Unknown;
                };
                // Import thunk `jmp [slot]`?
                if let Some(j) = self.decode(t)
                    && j.flow_control() == FlowControl::IndirectBranch
                    && j.op0_kind() == OpKind::Memory
                    && j.memory_base() == Register::None
                    && j.memory_index() == Register::None
                {
                    let (c, bytes) = self.ix.import_with_args(j.memory_displacement32());
                    return if c == Import::Other {
                        Callee::Unknown
                    } else {
                        Callee::Import(c, bytes)
                    };
                }
                if self.ix.in_exec(t) {
                    Callee::Local(t)
                } else {
                    Callee::Unknown
                }
            }
            OpKind::Memory
                if i.memory_base() == Register::None && i.memory_index() == Register::None =>
            {
                match self.ix.import_with_args(i.memory_displacement32()) {
                    (Import::Other, _) => Callee::Unknown,
                    (c, bytes) => Callee::Import(c, bytes),
                }
            }
            _ => Callee::Unknown,
        }
    }

    /// `ESP` bytes popped by a callee's `ret imm16` and optional upper bound on
    /// caller stack-argument bytes touched above `[callee_entry_esp + 4]`.
    fn summary(&mut self, c: Callee, depth: u32) -> Option<Sum> {
        match c {
            Callee::Import(Import::NoCapture, n) => Some(Sum {
                pops: 0,
                max_arg: Some(n),
                ebp_clean: true,
            }),
            Callee::Import(Import::Cdecl, _) => Some(Sum {
                pops: 0,
                max_arg: None,
                ebp_clean: true,
            }),
            Callee::Import(Import::Stdcall(n), _) => Some(Sum {
                pops: n,
                max_arg: Some(n),
                ebp_clean: true,
            }),
            Callee::Import(Import::Other, _) | Callee::Unknown => None,
            Callee::Local(t) => {
                if let Some(&s) = self.sums.get(&t) {
                    return s;
                }
                if depth > SUM_DEPTH || self.sum_budget == 0 {
                    return None;
                }
                self.sum_budget -= 1;
                self.sums.insert(t, None); // recursion guard
                let s = self.summarize(t, depth);
                self.sums.insert(t, s);
                s
            }
        }
    }

    /// Esp/ebp-only walk of a local callee: `Some(Sum)` iff every reachable
    /// return is `ret n` at the entry `ESP` with the entry `EBP`. Supports
    /// inductive self-recursion, bounded RO switches, FPO `mov [esp+k], ebp`
    /// save/restore, and proven `max_arg` (with `E::Entry` `ebp` unread).
    fn summarize(&mut self, t: u32, depth: u32) -> Option<Sum> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum E {
            Entry,
            Frame(i32),
            Other,
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct S {
            esp: Option<i32>,
            ebp: E,
            slot: Option<i32>,
            bnd: RegBounds,
            nz: Option<(u8, u32)>,
            cmp: Option<CmpFlag>,
        }
        let init = S {
            esp: Some(0),
            ebp: E::Entry,
            slot: None,
            bnd: NO_BOUNDS,
            nz: None,
            cmp: None,
        };
        let mut fac = InstructionInfoFactory::new();
        let mut self_pops: Option<u16> = None;
        for _pass in 0..2 {
            let mut states: BTreeMap<u32, S> = BTreeMap::new();
            let mut work = vec![t];
            states.insert(t, init);
            let mut pops: Option<u16> = None;
            let mut max_arg: Option<u16> = Some(0);
            let mut ebp_clean = true;
            let mut saw_self = false;
            let mut steps = 0usize;
            while let Some(pc) = work.pop() {
                steps += 1;
                if steps > SUM_INSTS {
                    return None;
                }
                let mut s = *states.get(&pc)?;
                let i = self.decode(pc)?;
                let next = pc.checked_add(i.len() as u32)?;
                let m = i.mnemonic();
                let mut succ_buf: [Option<(u32, S)>; 2] = [None, None];
                let mut sw_succ: Option<Vec<u32>> = None;
                let mut nsucc = 0usize;
                match i.flow_control() {
                    FlowControl::Return => {
                        if m != Mnemonic::Ret || s.esp != Some(0) || s.ebp != E::Entry {
                            return None;
                        }
                        let n = if i.op_count() > 0 { i.immediate16() } else { 0 };
                        if pops.is_some_and(|p| p != n) {
                            return None;
                        }
                        pops = Some(n);
                    }
                    FlowControl::Call | FlowControl::IndirectCall
                        if m == Mnemonic::Call && self.callee(&i) == Callee::Local(next) =>
                    {
                        // PIC GetPC idiom (`call $+5`): pushes constant `next` and falls through.
                        let old_e = s.esp;
                        s.esp = s.esp.map(|e| e - 4);
                        if let Some(sl) = s.slot
                            && old_e.is_none_or(|oe| {
                                (sl as i64) < (oe as i64) && (sl as i64) + 4 > (oe as i64) - 4
                            })
                        {
                            s.slot = None;
                        }
                        succ_buf[0] = Some((next, s));
                        nsucc = 1;
                    }
                    FlowControl::Call | FlowControl::IndirectCall => {
                        if m != Mnemonic::Call {
                            return None;
                        }
                        let c = self.callee(&i);
                        s.cmp = None;
                        if s.nz.is_some_and(|n| matches!(n.0, 0..=2)) {
                            s.nz = None;
                        }
                        for g in [0, 1, 2] {
                            s.bnd[g] = (1, 0);
                        }
                        let noreturn = self.ix.is_entry(next);
                        if noreturn {
                            max_arg = None;
                            if s.ebp == E::Entry || s.slot.is_some() {
                                ebp_clean = false;
                            }
                            s.slot = None;
                        } else if c == Callee::Local(t) {
                            saw_self = true;
                            max_arg = None;
                            if s.slot.is_some() {
                                ebp_clean = false;
                            }
                            s.slot = None;
                            if let Some(n) = self_pops {
                                s.esp = s.esp.map(|e| e + n as i32);
                                succ_buf[0] = Some((next, s));
                                nsucc = 1;
                            }
                        } else {
                            let csum = self.summary(c, depth + 1);
                            let known_import = matches!(
                                c,
                                Callee::Import(
                                    Import::NoCapture | Import::Cdecl | Import::Stdcall(_),
                                    _
                                )
                            );
                            if s.ebp == E::Entry && !csum.is_some_and(|cs| cs.ebp_clean) {
                                ebp_clean = false;
                            }
                            if let Some(sl) = s.slot
                                && !known_import
                            {
                                let slot_safe = matches!(
                                    (s.esp, csum),
                                    (
                                        Some(e),
                                        Some(Sum {
                                            max_arg: Some(cm),
                                            ebp_clean: true,
                                            ..
                                        })
                                    ) if (e as i64) + 4 + (cm as i64) <= (sl as i64)
                                );
                                if !slot_safe {
                                    ebp_clean = false;
                                }
                            }
                            match (s.esp, csum) {
                                (Some(e), Some(cs)) => {
                                    if let Some(cm) = cs.max_arg {
                                        let hi = (e as i64) + (cm as i64) - 4;
                                        if hi > u16::MAX as i64 {
                                            max_arg = None;
                                        } else if hi > 0 {
                                            max_arg = max_arg.map(|cur| cur.max(hi as u16));
                                        }
                                        if s.slot.is_some_and(|sl| sl < e + cm as i32) {
                                            ebp_clean = false;
                                            s.slot = None;
                                        }
                                    } else {
                                        max_arg = None;
                                        ebp_clean &= s.slot.is_none();
                                        // Unknown-`max_arg` callee may overwrite caller slots at `>= e`.
                                        s.slot = None;
                                    }
                                    s.esp = Some(e + cs.pops as i32);
                                }
                                _ => {
                                    ebp_clean &= s.slot.is_none();
                                    s.esp = None;
                                    s.slot = None;
                                    max_arg = None;
                                }
                            }
                            succ_buf[0] = Some((next, s));
                            nsucc = 1;
                        }
                    }
                    FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
                        let tg = self.rva(i.near_branch_target())?;
                        let mut s_taken = s;
                        let mut s_fall = s;
                        if i.flow_control() == FlowControl::ConditionalBranch
                            && let Some(c) = s.cmp
                        {
                            let g = c.reg as usize;
                            match c.kind {
                                FlagKind::Cmp => match m {
                                    Mnemonic::Ja if c.k < NC_MAX_SWITCH => {
                                        s_fall.bnd[g] = (0, c.k as i16);
                                    }
                                    Mnemonic::Jae if c.k >= 1 && c.k <= NC_MAX_SWITCH => {
                                        s_fall.bnd[g] = (0, (c.k - 1) as i16);
                                    }
                                    Mnemonic::Jb if c.k >= 1 && c.k <= NC_MAX_SWITCH => {
                                        s_taken.bnd[g] = (0, (c.k - 1) as i16);
                                    }
                                    Mnemonic::Jbe if c.k < NC_MAX_SWITCH => {
                                        s_taken.bnd[g] = (0, c.k as i16);
                                    }
                                    _ => {}
                                },
                                FlagKind::Sub => match m {
                                    Mnemonic::Jb if c.k >= 1 && c.k <= NC_MAX_SWITCH => {
                                        s_taken.bnd[g] = (-(c.k as i16), -1);
                                    }
                                    Mnemonic::Jbe if c.k >= 1 && c.k < NC_MAX_SWITCH => {
                                        s_taken.bnd[g] = (-(c.k as i16), 0);
                                    }
                                    _ => {}
                                },
                                FlagKind::Test => match m {
                                    Mnemonic::Jne => s_taken.nz = Some((c.reg, c.k)),
                                    Mnemonic::Je => s_fall.nz = Some((c.reg, c.k)),
                                    _ => {}
                                },
                            }
                        }
                        if self.ix.is_entry(tg) && tg != t {
                            // Tail call: the target returns for us.
                            if s_taken.esp != Some(0) || s_taken.ebp != E::Entry {
                                return None;
                            }
                            let cs = self.summary(Callee::Local(tg), depth + 1)?;
                            if pops.is_some_and(|p| p != cs.pops) {
                                return None;
                            }
                            pops = Some(cs.pops);
                            ebp_clean &= cs.ebp_clean;
                            max_arg = match (max_arg, cs.max_arg) {
                                (Some(a), Some(b)) => Some(a.max(b)),
                                _ => None,
                            };
                        } else {
                            succ_buf[nsucc] = Some((tg, s_taken));
                            nsucc += 1;
                        }
                        if i.flow_control() == FlowControl::ConditionalBranch {
                            succ_buf[nsucc] = Some((next, s_fall));
                            nsucc += 1;
                        }
                    }
                    FlowControl::IndirectBranch => {
                        if s.ebp == E::Entry
                            && (gpr(i.memory_base()) == Some(EBP)
                                || gpr(i.memory_index()) == Some(EBP)
                                || reg_op(&i, 0) == Some(EBP))
                        {
                            max_arg = None;
                            ebp_clean = false;
                        }
                        if let Some(targets) = self.sw_callee_targets(t, &i, &s.bnd) {
                            sw_succ = Some(targets);
                        } else if i.op0_kind() == OpKind::Memory
                            && i.memory_base() == Register::None
                            && i.memory_index() == Register::None
                            && s.esp == Some(0)
                            && s.ebp == E::Entry
                        {
                            let (n, ma) = match self.ix.import_with_args(i.memory_displacement32())
                            {
                                (Import::NoCapture, ab) => (0u16, Some(ab)),
                                (Import::Cdecl, _) => (0u16, None),
                                (Import::Stdcall(n), _) => (n, Some(n)),
                                (Import::Other, _) => return None,
                            };
                            if pops.is_some_and(|p| p != n) {
                                return None;
                            }
                            pops = Some(n);
                            max_arg = match (max_arg, ma) {
                                (Some(a), Some(b)) => Some(a.max(b)),
                                _ => None,
                            };
                        } else {
                            return None;
                        }
                    }
                    FlowControl::Next => {
                        let info = fac.info(&i);
                        let mut writes_mask = 0u8;
                        let mut addr_regs = 0u8;
                        let entry_ebp = s.ebp == E::Entry;
                        let fp_ebp = matches!(s.ebp, E::Frame(_));
                        let is_push_entry_ebp = entry_ebp
                            && m == Mnemonic::Push
                            && i.op0_kind() == OpKind::Register
                            && i.op0_register() == Register::EBP;
                        let fpo_save_slot = if entry_ebp
                            && m == Mnemonic::Mov
                            && i.op0_kind() == OpKind::Memory
                            && i.op1_kind() == OpKind::Register
                            && i.op1_register() == Register::EBP
                            && !matches!(i.memory_segment(), Register::FS | Register::GS)
                            && i.memory_base() == Register::ESP
                            && i.memory_index() == Register::None
                            && i.memory_size().size() == 4
                            && let Some(e) = s.esp
                            && let Some(sl) = bounded(e as i64 + off32(i.memory_displacement64()))
                            && sl >= e
                            && sl + 4 <= 0
                        {
                            Some(sl)
                        } else {
                            None
                        };
                        let is_fpo_restore = m == Mnemonic::Mov
                            && i.op0_kind() == OpKind::Register
                            && i.op0_register() == Register::EBP
                            && i.op1_kind() == OpKind::Memory
                            && !matches!(i.memory_segment(), Register::FS | Register::GS)
                            && i.memory_base() == Register::ESP
                            && i.memory_index() == Register::None
                            && i.memory_size().size() == 4;
                        let is_ebp_zero = matches!(m, Mnemonic::Xor | Mnemonic::Sub)
                            && i.op0_kind() == OpKind::Register
                            && i.op1_kind() == OpKind::Register
                            && i.op0_register() == Register::EBP
                            && i.op1_register() == Register::EBP;
                        let is_pop_ebp = m == Mnemonic::Pop && reg_op(&i, 0) == Some(EBP);
                        let mut clobbers_slot = false;
                        for mm in info.used_memory() {
                            let b = gpr(mm.base());
                            let ixr = gpr(mm.index());
                            if let Some(br) = b {
                                addr_regs |= 1 << br;
                            }
                            if let Some(xr) = ixr {
                                addr_regs |= 1 << xr;
                            }
                            if entry_ebp && (b == Some(EBP) || ixr == Some(EBP)) {
                                max_arg = None;
                                ebp_clean = false;
                            }
                            if matches!(mm.access(), OpAccess::NoMemAccess | OpAccess::None)
                                || matches!(mm.segment(), Register::FS | Register::GS)
                            {
                                continue;
                            }
                            let touches_stack = b == Some(ESP)
                                || ixr == Some(ESP)
                                || (fp_ebp && (b == Some(EBP) || ixr == Some(EBP)));
                            let base_off = match (b, ixr) {
                                (Some(ESP), None) => s.esp,
                                (Some(EBP), None) => match s.ebp {
                                    E::Frame(o) => Some(o),
                                    _ => None,
                                },
                                _ => None,
                            };
                            let sz = mm.memory_size().size();
                            let exact_range = if !i.is_string_instruction()
                                && mm.vsib_size() == 0
                                && sz > 0
                                && let Some(bo) = base_off
                            {
                                let lo = bo as i64 + off32(mm.displacement());
                                Some((lo, lo + sz as i64))
                            } else {
                                None
                            };
                            if max_arg.is_some() && touches_stack {
                                match exact_range {
                                    Some((lo, hi)) => {
                                        if hi - 4 > u16::MAX as i64 {
                                            max_arg = None;
                                        } else if hi > 4 {
                                            max_arg = max_arg.map(|cur| cur.max((hi - 4) as u16));
                                        }
                                        // Reading the saved `E::Entry` `ebp` slot into another
                                        // register (or partially overlapping it) exposes caller's
                                        // frame pointer chain.
                                        if is_read(mm.access())
                                            && m != Mnemonic::Leave
                                            && let Some(sl) = s.slot
                                            && lo < sl as i64 + 4
                                            && hi > sl as i64
                                        {
                                            let exact_restore = (is_pop_ebp || is_fpo_restore)
                                                && lo == sl as i64
                                                && hi == sl as i64 + 4;
                                            if !exact_restore {
                                                max_arg = None;
                                                ebp_clean = false;
                                            }
                                        }
                                    }
                                    None => {
                                        max_arg = None;
                                        if s.slot.is_some() && is_read(mm.access()) {
                                            ebp_clean = false;
                                        }
                                    }
                                }
                            } else if s.slot.is_some()
                                && touches_stack
                                && is_read(mm.access())
                                && m != Mnemonic::Leave
                            {
                                match exact_range {
                                    Some((lo, hi)) => {
                                        if let Some(sl) = s.slot
                                            && lo < sl as i64 + 4
                                            && hi > sl as i64
                                        {
                                            let exact_restore = (is_pop_ebp || is_fpo_restore)
                                                && lo == sl as i64
                                                && hi == sl as i64 + 4;
                                            if !exact_restore {
                                                ebp_clean = false;
                                            }
                                        }
                                    }
                                    None => ebp_clean = false,
                                }
                            }
                            if let Some(sl) = s.slot
                                && is_write(mm.access())
                                && !is_push_entry_ebp
                                && fpo_save_slot.is_none()
                                && !matches!(m, Mnemonic::Push | Mnemonic::Pushfd | Mnemonic::Pushf)
                                && touches_stack
                            {
                                let sl = sl as i64;
                                match exact_range {
                                    Some((lo, hi)) => {
                                        if lo < sl + 4 && hi > sl {
                                            clobbers_slot = true;
                                        }
                                    }
                                    None => clobbers_slot = true,
                                }
                            }
                        }
                        if s.slot.is_some()
                            && m == Mnemonic::Lea
                            && reg_op(&i, 0) != Some(ESP)
                            && !matches!(i.memory_segment(), Register::FS | Register::GS)
                        {
                            let b = gpr(i.memory_base());
                            let ixr = gpr(i.memory_index());
                            let touches_stack = b == Some(ESP)
                                || ixr == Some(ESP)
                                || (fp_ebp && (b == Some(EBP) || ixr == Some(EBP)));
                            // Any stack-derived `lea` into a non-ESP GPR can later write
                            // through that pointer at an offset hitting `s.slot`.
                            if touches_stack {
                                clobbers_slot = true;
                                ebp_clean = false;
                            }
                        }
                        if entry_ebp
                            && m == Mnemonic::Lea
                            && (gpr(i.memory_base()) == Some(EBP)
                                || gpr(i.memory_index()) == Some(EBP))
                        {
                            max_arg = None;
                            ebp_clean = false;
                        }
                        let mut reads_sp = false;
                        for u in info.used_registers() {
                            if let Some(g) = gpr(u.register()) {
                                if is_write(u.access()) {
                                    writes_mask |= 1 << g;
                                }
                                if entry_ebp
                                    && g == EBP
                                    && is_read(u.access())
                                    && !is_push_entry_ebp
                                    && fpo_save_slot.is_none()
                                    && !is_ebp_zero
                                {
                                    max_arg = None;
                                    ebp_clean = false;
                                }
                                if (max_arg.is_some() || s.slot.is_some() || entry_ebp)
                                    && (g == ESP || (fp_ebp && g == EBP))
                                    && is_read(u.access())
                                {
                                    let explicit = (0..i.op_count()).any(|n| {
                                        i.op_kind(n) == OpKind::Register
                                            && gpr(i.op_register(n)) == Some(g)
                                    });
                                    if explicit || (g != ESP && addr_regs & (1 << g) == 0) {
                                        reads_sp = true;
                                    }
                                }
                            }
                        }
                        // Standard prologue/epilogue stack adjustments that never leak
                        // `ESP` or frame-`EBP` into another GPR or memory slot.
                        let safe_push = m == Mnemonic::Push
                            && reg_op(&i, 0) != Some(ESP)
                            && !(fp_ebp && reg_op(&i, 0) == Some(EBP));
                        let std_frame_op = safe_push
                            || matches!(
                                m,
                                Mnemonic::Pop
                                    | Mnemonic::Pushfd
                                    | Mnemonic::Pushf
                                    | Mnemonic::Popfd
                                    | Mnemonic::Popf
                                    | Mnemonic::Leave
                            )
                            || (m == Mnemonic::Mov
                                && ((reg_op(&i, 0) == Some(EBP) && reg_op(&i, 1) == Some(ESP))
                                    || (reg_op(&i, 0) == Some(ESP) && reg_op(&i, 1) == Some(EBP))))
                            || (m == Mnemonic::Lea && reg_op(&i, 0) == Some(ESP))
                            || (matches!(m, Mnemonic::Add | Mnemonic::Sub | Mnemonic::And)
                                && reg_op(&i, 0) == Some(ESP));
                        if entry_ebp
                            && ((!std_frame_op && reads_sp)
                                || (m == Mnemonic::Lea
                                    && reg_op(&i, 0) != Some(ESP)
                                    && (gpr(i.memory_base()) == Some(ESP)
                                        || gpr(i.memory_index()) == Some(ESP))))
                        {
                            ebp_clean = false;
                        }
                        // A second save, or a save at an unknown/positive stack depth,
                        // leaves a saved copy of caller's `EBP` untracked.
                        if (is_push_entry_ebp && (s.slot.is_some() || s.esp.is_none_or(|e| e > 0)))
                            || (fpo_save_slot.is_some() && s.slot.is_some())
                        {
                            ebp_clean = false;
                        }
                        if s.slot.is_some()
                            && ((!std_frame_op && reads_sp)
                                || matches!(
                                    m,
                                    Mnemonic::Pushad | Mnemonic::Pusha | Mnemonic::Enter
                                ))
                        {
                            clobbers_slot = true;
                            ebp_clean = false;
                        }
                        if max_arg.is_some() && !std_frame_op {
                            let lea_stack = m == Mnemonic::Lea
                                && (gpr(i.memory_base()) == Some(ESP)
                                    || gpr(i.memory_index()) == Some(ESP)
                                    || (fp_ebp
                                        && (gpr(i.memory_base()) == Some(EBP)
                                            || gpr(i.memory_index()) == Some(EBP))));
                            if lea_stack
                                || reads_sp
                                || matches!(m, Mnemonic::Pushad | Mnemonic::Pusha | Mnemonic::Enter)
                            {
                                max_arg = None;
                            }
                        }
                        if clobbers_slot {
                            ebp_clean = false;
                            s.slot = None;
                        }
                        let wesp = writes_mask & (1 << ESP) != 0;
                        let webp = writes_mask & (1 << EBP) != 0;
                        match m {
                            Mnemonic::Push if reg_op(&i, 0) == Some(EBP) => {
                                let old_e = s.esp;
                                s.esp = s.esp.map(|e| e - 4);
                                if s.ebp == E::Entry {
                                    s.slot = s.esp.filter(|&e| e + 4 <= 0);
                                } else if let Some(sl) = s.slot
                                    && old_e.is_none_or(|oe| {
                                        (sl as i64) < (oe as i64)
                                            && (sl as i64) + 4 > (oe as i64) - 4
                                    })
                                {
                                    if old_e.is_none_or(|oe| {
                                        sl + 4 > oe || sl < s.esp.unwrap_or(i32::MAX)
                                    }) {
                                        ebp_clean = false;
                                    }
                                    s.slot = None;
                                }
                            }
                            Mnemonic::Push | Mnemonic::Pushfd | Mnemonic::Pushf => {
                                let d = i.stack_pointer_increment().unsigned_abs() as i32;
                                let old_e = s.esp;
                                s.esp = s.esp.map(|e| e - d);
                                if let Some(sl) = s.slot
                                    && old_e.is_none_or(|oe| {
                                        (sl as i64) < (oe as i64)
                                            && (sl as i64) + 4 > (oe as i64) - d as i64
                                    })
                                {
                                    if old_e.is_none_or(|oe| {
                                        sl + 4 > oe || sl < s.esp.unwrap_or(i32::MAX)
                                    }) {
                                        ebp_clean = false;
                                    }
                                    s.slot = None;
                                }
                            }
                            Mnemonic::Pop if is_pop_ebp => {
                                s.ebp = if s.esp.is_some() && s.esp == s.slot {
                                    E::Entry
                                } else {
                                    E::Other
                                };
                                s.esp = s.esp.map(|e| e + 4);
                            }
                            Mnemonic::Pop if wesp && !(reg_op(&i, 0) == Some(ESP)) => {
                                let d = i.stack_pointer_increment();
                                if max_arg.is_some()
                                    && let Some(sl) = s.slot
                                    && s.esp.is_none_or(|e| {
                                        (e as i64) < (sl as i64) + 4
                                            && (e as i64) + (d as i64) > (sl as i64)
                                    })
                                {
                                    max_arg = None;
                                }
                                s.esp = s.esp.map(|e| e + d);
                            }
                            Mnemonic::Mov if fpo_save_slot.is_some() => {
                                s.slot = fpo_save_slot;
                            }
                            Mnemonic::Mov if is_fpo_restore => {
                                let off = s.esp.and_then(|e| {
                                    bounded(e as i64 + off32(i.memory_displacement64()))
                                });
                                s.ebp = if off.is_some() && off == s.slot {
                                    E::Entry
                                } else {
                                    E::Other
                                };
                            }
                            Mnemonic::Mov
                                if reg_op(&i, 0) == Some(EBP) && reg_op(&i, 1) == Some(ESP) =>
                            {
                                s.ebp = s.esp.map_or(E::Other, E::Frame);
                            }
                            Mnemonic::Mov
                                if reg_op(&i, 0) == Some(ESP) && reg_op(&i, 1) == Some(EBP) =>
                            {
                                s.esp = match s.ebp {
                                    E::Frame(o) => Some(o),
                                    _ => None,
                                };
                            }
                            Mnemonic::Lea if reg_op(&i, 0) == Some(ESP) => {
                                s.esp = match (gpr(i.memory_base()), s.ebp) {
                                    (Some(EBP), E::Frame(o))
                                        if i.memory_index() == Register::None =>
                                    {
                                        Some(o + off32(i.memory_displacement32() as u64) as i32)
                                    }
                                    (Some(ESP), _) if i.memory_index() == Register::None => {
                                        s.esp.map(|e| {
                                            e + off32(i.memory_displacement32() as u64) as i32
                                        })
                                    }
                                    _ => None,
                                };
                            }
                            Mnemonic::Leave => {
                                if let E::Frame(o) = s.ebp {
                                    s.esp = Some(o + 4);
                                    s.ebp = if s.slot == Some(o) {
                                        E::Entry
                                    } else {
                                        E::Other
                                    };
                                } else {
                                    s.esp = None;
                                    s.ebp = E::Other;
                                }
                            }
                            Mnemonic::Add | Mnemonic::Sub if reg_op(&i, 0) == Some(ESP) => {
                                s.esp = match (s.esp, imm(&i, 1)) {
                                    (Some(e), Some(k)) => Some(if m == Mnemonic::Add {
                                        e + k as i32
                                    } else {
                                        e - k as i32
                                    }),
                                    _ => None,
                                };
                            }
                            _ => {
                                if wesp {
                                    s.esp = None;
                                }
                                if webp {
                                    s.ebp = E::Other;
                                }
                            }
                        }
                        if s.esp.is_some_and(|e| (e as i64).abs() > MAX_OFF) {
                            s.esp = None;
                        }
                        self.sw_step_bounds_mask(
                            &i,
                            writes_mask,
                            &mut s.bnd,
                            &mut s.nz,
                            &mut s.cmp,
                        );
                        succ_buf[0] = Some((next, s));
                        nsucc = 1;
                    }
                    _ => {
                        if matches!(m, Mnemonic::Int3 | Mnemonic::Ud2 | Mnemonic::Hlt)
                            || (m == Mnemonic::Int && i.immediate8() == 0x29)
                        {
                            // never falls through
                        } else {
                            return None;
                        }
                    }
                }
                let mut push_edge = |n: u32, edge: S| match states.get_mut(&n) {
                    None => {
                        states.insert(n, edge);
                        work.push(n);
                    }
                    Some(o) => {
                        let mut j = *o;
                        if j.esp != edge.esp {
                            j.esp = None;
                        }
                        if j.ebp != edge.ebp {
                            if j.ebp == E::Entry || edge.ebp == E::Entry {
                                ebp_clean = false;
                            }
                            j.ebp = E::Other;
                        }
                        if j.slot != edge.slot {
                            ebp_clean = false;
                            j.slot = None;
                        }
                        merge_bounds(&mut j.bnd, &edge.bnd);
                        if j.nz != edge.nz {
                            j.nz = None;
                        }
                        if j.cmp != edge.cmp {
                            j.cmp = None;
                        }
                        if j != *o {
                            *o = j;
                            work.push(n);
                        }
                    }
                };
                for &(n, edge) in succ_buf[..nsucc].iter().flatten() {
                    push_edge(n, edge);
                }
                if let Some(ts) = sw_succ {
                    for tg in ts {
                        push_edge(tg, s);
                    }
                }
            }
            let p = pops?;
            if !saw_self || self_pops == Some(p) {
                return Some(Sum {
                    pops: p,
                    max_arg: max_arg.map(|m| m.max(p)),
                    ebp_clean,
                });
            }
            self_pops = Some(p);
        }
        None
    }

    /// Local nocapture summary (memoized per callee and inputs; `None`: not
    /// proven). Computed on demand, never at `Index::parse`.
    fn nocap(&mut self, key: NcKey, depth: u32) -> Option<NoCap> {
        if let Some(&s) = self.ncs.get(&key) {
            return s;
        }
        if depth > NC_DEPTH || self.nc_budget == 0 {
            return None;
        }
        self.nc_budget -= 1;
        self.ncs.insert(key, None); // recursion guard
        let s = self.nc_walk(key, depth);
        #[cfg(test)]
        if s.is_none() {
            use core::sync::atomic::Ordering::Relaxed;
            NC_FAIL.store(NC_AT.load(Relaxed), Relaxed);
        }
        self.ncs.insert(key, s);
        s
    }

    /// Update small-integer switch bounds `(bnd, nz, cmp)` for one non-branch instruction.
    fn sw_step_bounds(
        &self,
        i: &Instruction,
        x: &Ins,
        bnd: &mut RegBounds,
        nz: &mut Option<(u8, u32)>,
        cmp: &mut Option<CmpFlag>,
    ) {
        let mut writes_mask = if x.writes_esp { 1u8 << ESP } else { 0 };
        for &(g, _, _) in &x.writes {
            writes_mask |= 1u8 << g;
        }
        self.sw_step_bounds_mask(i, writes_mask, bnd, nz, cmp);
    }

    fn sw_step_bounds_mask(
        &self,
        i: &Instruction,
        writes_mask: u8,
        bnd: &mut RegBounds,
        nz: &mut Option<(u8, u32)>,
        cmp: &mut Option<CmpFlag>,
    ) {
        let m = i.mnemonic();
        let cf_zf = i.rflags_modified() & (RflagsBits::CF | RflagsBits::ZF) != 0;
        let mut set_sub_cmp = None;
        if m == Mnemonic::Cmp
            && i.op0_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && let (Some(r), Some(kv)) = (gpr(i.op0_register()), imm(i, 1))
            && r != ESP
            && (kv as u32) <= NC_MAX_SWITCH
        {
            *cmp = Some(CmpFlag {
                reg: r as u8,
                k: kv as u32,
                kind: FlagKind::Cmp,
            });
        } else if m == Mnemonic::Sub
            && i.op0_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && let (Some(r), Some(kv)) = (gpr(i.op0_register()), imm(i, 1))
            && r != ESP
            && (1..=NC_MAX_SWITCH).contains(&(kv as u32))
        {
            let cf = CmpFlag {
                reg: r as u8,
                k: kv as u32,
                kind: FlagKind::Sub,
            };
            *cmp = Some(cf);
            set_sub_cmp = Some(r);
        } else if m == Mnemonic::Test
            && i.op0_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && let (Some(r), Some(kv)) = (gpr(i.op0_register()), imm(i, 1))
            && r != ESP
            && (1..NC_MAX_SWITCH).contains(&(kv as u32))
        {
            *cmp = Some(CmpFlag {
                reg: r as u8,
                k: kv as u32,
                kind: FlagKind::Test,
            });
        } else if cf_zf {
            *cmp = None;
        }
        if let Some(c) = *cmp
            && set_sub_cmp != Some(c.reg as usize)
            && writes_mask & (1u8 << c.reg) != 0
        {
            *cmp = None;
        }

        // Per-register integer range update.
        let mut keep_mask = 0u8;
        let mut nz_updated = false;
        if m == Mnemonic::And
            && i.op0_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && let (Some(r), Some(kv)) = (gpr(i.op0_register()), imm(i, 1))
            && r != ESP
            && (kv as u32) < NC_MAX_SWITCH
        {
            let ku = kv as u32;
            let lo = if nz.is_some_and(|(nr, nm)| nr as usize == r && nm == ku) && ku >= 1 {
                1
            } else {
                0
            };
            bnd[r] = (lo, ku as i16);
            keep_mask |= 1u8 << r;
        } else if m == Mnemonic::Neg
            && i.op0_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && let Some(r) = gpr(i.op0_register())
            && r != ESP
            && bnd[r].0 <= bnd[r].1
            && bnd[r].0 >= 0
            && (bnd[r].1 as i32) < NC_MAX_SWITCH as i32
        {
            let (lo, hi) = bnd[r];
            bnd[r] = (-hi, -lo);
            keep_mask |= 1u8 << r;
        } else if m == Mnemonic::Mov
            && i.op0_kind() == OpKind::Register
            && i.op1_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && i.op1_register().size() == 4
            && let (Some(d), Some(src)) = (gpr(i.op0_register()), gpr(i.op1_register()))
            && d != ESP
        {
            bnd[d] = bnd[src];
            keep_mask |= 1u8 << d;
            if let Some((nr, nm)) = *nz
                && nr as usize == src
            {
                *nz = Some((d as u8, nm));
                nz_updated = true;
            }
        } else if m == Mnemonic::Movzx
            && i.op0_kind() == OpKind::Register
            && i.op0_register().size() == 4
            && i.op1_kind() == OpKind::Memory
            && i.memory_size().size() == 1
            && !matches!(i.memory_segment(), Register::FS | Register::GS)
            && i.memory_displ_size() == 4
            && let Some(d) = gpr(i.op0_register())
            && d != ESP
        {
            let xr = match (i.memory_base(), i.memory_index()) {
                (b, Register::None) if b.size() == 4 => gpr(b),
                (Register::None, xi) if xi.size() == 4 && i.memory_index_scale() == 1 => gpr(xi),
                _ => None,
            };
            if let Some(br) = xr
                && bnd[br].0 <= bnd[br].1
                && bnd[br].0 >= 0
                && let (lo, hi) = (bnd[br].0 as i32, bnd[br].1 as i32)
                && let Some(tab) = self.rva(i.memory_displacement32() as u64)
                && let Some(start) = tab.checked_add(lo as u32)
                && let len = (hi - lo + 1) as u32
                && self.ix.in_ro(start, len)
                && let Some(bytes) = self.img.get(start as usize..(start + len) as usize)
                && let Some(&mx) = bytes.iter().max()
                && u32::from(mx) < NC_MAX_SWITCH
            {
                bnd[d] = (0, i16::from(mx));
                keep_mask |= 1u8 << d;
            }
        }
        let clob = writes_mask & !keep_mask;
        for (g, slot) in bnd.iter_mut().enumerate() {
            if clob & (1u8 << g) != 0 {
                *slot = (1, 0);
            }
        }
        if !nz_updated
            && let Some((nr, _)) = *nz
            && writes_mask & (1u8 << nr) != 0
        {
            *nz = None;
        }
    }

    /// Resolve a bounded RO switch `jmp dword ptr [r*4 + T]` inside a callee anchored at `t`.
    fn sw_callee_targets(&self, t: u32, i: &Instruction, bnd: &RegBounds) -> Option<Vec<u32>> {
        if i.op0_kind() != OpKind::Memory
            || i.memory_base() != Register::None
            || i.memory_index_scale() != 4
            || i.memory_size().size() != 4
            || i.memory_displ_size() != 4
            || matches!(i.memory_segment(), Register::FS | Register::GS)
            || i.memory_index().size() != 4
        {
            return None;
        }
        let reg = gpr(i.memory_index())?;
        let (lo, hi) = (bnd[reg].0 as i32, bnd[reg].1 as i32);
        if hi < lo || (hi as i64 - lo as i64) >= NC_MAX_SWITCH as i64 {
            return None;
        }
        let start_va = (i.memory_displacement32() as i64).checked_add((lo as i64) * 4)?;
        if start_va < 0 {
            return None;
        }
        let tab = self.rva(start_va as u64)?;
        let count = (hi as i64 - lo as i64 + 1) as u32;
        let len = count.checked_mul(4)?;
        if !self.ix.in_ro(tab, len) {
            return None;
        }
        let mut out = Vec::with_capacity(count as usize);
        for k in 0..count {
            let tg = self.rva(rd32(self.img, (tab + 4 * k) as usize)? as u64)?;
            if !self.ix.in_exec(tg)
                || tg < t
                || tg - t >= MAX_FN_BYTES
                || (tg != t
                    && (self.ix.anch.binary_search(&tg).is_ok() || self.ix.has_call_rel32(tg)))
            {
                return None;
            }
            out.push(tg);
        }
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    /// Forward walk of `key.t` tracking registers, `ESP` and its own stack
    /// slots relative to its entry (see [`NoCap`] for what is proven).
    fn nc_walk(&mut self, key: NcKey, depth: u32) -> Option<NoCap> {
        let t = key.t;
        let regs = key.regs & !(1 << ESP);
        let mut init = Ns {
            esp: 0,
            al: i32::MAX,
            al_hi: i32::MAX,
            r: [Sv::Top; 8],
            n: 0,
            slots: [(0, Sv::Top); NC_SLOTS],
            arg_clean: 0,
            bnd: NO_BOUNDS,
            nz: None,
            cmp: None,
        };
        for g in 0..8 {
            if g != ESP {
                init.r[g] = Sv::In(g as u8);
            }
        }
        let mut fac = InstructionInfoFactory::new();
        let mut assumed: Option<NoCap> = None;
        for _pass in 0..4 {
            let mut states: BTreeMap<u32, Ns> = BTreeMap::new();
            states.insert(t, init);
            let mut work = vec![t];
            let mut out: Option<NoCap> = None;
            let mut saw_self = false;
            let mut steps = 0usize;
            while let Some(pc) = work.pop() {
                steps += 1;
                if steps > NC_INSTS {
                    return None;
                }
                let mut s = *states.get(&pc)?;
                #[cfg(test)]
                NC_AT.store(pc, core::sync::atomic::Ordering::Relaxed);
                let i = self.decode(pc)?;
                let next = pc.checked_add(i.len() as u32)?;
                let x = prepare(i, &mut fac);
                if x.seg_write {
                    return None; // SEH install / segment games
                }
                let m = i.mnemonic();
                let mut succ_buf: [Option<(u32, Ns)>; 2] = [None, None];
                let mut nsucc = 0usize;
                let mut sw_succ: Option<Vec<u32>> = None;
                match i.flow_control() {
                    FlowControl::Return => {
                        if m != Mnemonic::Ret || s.esp != 0 || s.r[EBP] != Sv::In(EBP as u8) {
                            return None;
                        }
                        let n = if i.op_count() > 0 { i.immediate16() } else { 0 };
                        nc_exit(&mut out, n, &s.r, regs)?;
                    }
                    FlowControl::Call | FlowControl::IndirectCall
                        if m == Mnemonic::Call
                            && !i.is_call_far()
                            && !i.is_call_far_indirect()
                            && self.callee(&i) == Callee::Local(next) =>
                    {
                        // PIC GetPC idiom (`call $+5`): pushes constant `next` and falls through.
                        s.esp = own_add(s.esp, -4)?;
                        while let Some(k) = s
                            .slots()
                            .iter()
                            .position(|&(o, _)| o > s.esp - 4 && o < s.esp + 4)
                        {
                            s.remove(k);
                        }
                        succ_buf[0] = Some((next, s));
                        nsucc = 1;
                    }
                    FlowControl::Call | FlowControl::IndirectCall => {
                        if m != Mnemonic::Call || i.is_call_far() || i.is_call_far_indirect() {
                            return None;
                        }
                        let c = self.callee(&i);
                        let a = nc_args(&s, key, regs, s.esp);
                        s.cmp = None;
                        if s.nz.is_some_and(|n| matches!(n.0, 0..=2)) {
                            s.nz = None;
                        }
                        for g in [0, 1, 2] {
                            s.bnd[g] = (1, 0);
                        }
                        let mut skip_next = self.ix.is_entry(next);
                        match c {
                            Callee::Import(Import::NoCapture, arg_bytes) => {
                                let passed = a.sm == ALL || (a.sm & arg_bits_mask(arg_bytes)) != 0;
                                if passed && (!a.clean_sm || (a.own && a.own_tainted)) {
                                    return None;
                                }
                                let f = (if a.own { SV_OWN } else { 0 })
                                    | (if !a.clean_sm { SV_DIRTY } else { 0 });
                                s.r[EAX] = if passed { Sv::T(f) } else { Sv::Top };
                                s.r[1] = Sv::Top;
                                s.r[2] = Sv::Top;
                                if passed && a.own {
                                    nc_degrade(&mut s, regs, key.dirty_regs);
                                }
                            }
                            Callee::Import(Import::Cdecl, _) if !a.any => {
                                for g in [0, 1, 2] {
                                    s.r[g] = Sv::Top;
                                }
                            }
                            Callee::Import(Import::Stdcall(n), _)
                                if a.rm == 0 && a.sm != ALL && (a.sm & arg_bits_mask(n)) == 0 =>
                            {
                                for g in [0, 1, 2] {
                                    s.r[g] = Sv::Top;
                                }
                                s.esp = own_add(s.esp, n as i64)?;
                            }
                            Callee::Local(tc)
                                if !a.any
                                    && (!a.fp_ebp
                                        || tc != t
                                        || self
                                            .summary(c, depth + 1)
                                            .is_some_and(|x| x.ebp_clean)) =>
                            {
                                if tc == t {
                                    saw_self = true;
                                    if let Some(ns) = assumed {
                                        for g in [0, 1, 2] {
                                            s.r[g] = Sv::Top;
                                        }
                                        s.esp = own_add(s.esp, ns.pops as i64)?;
                                    } else {
                                        skip_next = true;
                                    }
                                } else {
                                    let sum = self.summary(c, depth + 1)?;
                                    if a.fp_ebp && !sum.ebp_clean {
                                        return None;
                                    }
                                    for g in [0, 1, 2] {
                                        s.r[g] = Sv::Top;
                                    }
                                    s.esp = own_add(s.esp, sum.pops as i64)?;
                                }
                            }
                            Callee::Local(tc) => {
                                let ebp_unclean = a.fp_ebp
                                    && !self.summary(c, depth + 1).is_some_and(|x| x.ebp_clean);
                                if ebp_unclean && tc != t {
                                    return None;
                                }
                                let k2 = NcKey {
                                    t: tc,
                                    regs: a.rm | if ebp_unclean { 1 << EBP } else { 0 },
                                    dirty_regs: a.dirty_rm | if ebp_unclean { 1 << EBP } else { 0 },
                                    stack: a.sm,
                                    clean_stack: a.clean_sm,
                                    fp_ebp: a.fp_ebp && !ebp_unclean,
                                };
                                let ns_opt = if tc == t && key.subsumes(k2) {
                                    if a.own {
                                        return None;
                                    }
                                    saw_self = true;
                                    assumed
                                } else if tc == t && !a.own {
                                    // Self-recursion with a wider taint mask (e.g.
                                    // shifting `key.stack` up across frames): widen
                                    // strictly monotonically so the recursive call
                                    // can close its inductive fixed point in one step.
                                    let w = NcKey {
                                        t: tc,
                                        regs: key.regs | k2.regs,
                                        dirty_regs: key.dirty_regs | k2.dirty_regs,
                                        stack: if k2.stack & !key.stack != 0 {
                                            ALL
                                        } else {
                                            key.stack
                                        },
                                        clean_stack: key.clean_stack && k2.clean_stack,
                                        fp_ebp: key.fp_ebp && k2.fp_ebp,
                                    };
                                    Some(self.nocap(w, depth + 1)?)
                                } else {
                                    Some(self.nocap(k2, depth + 1)?)
                                };
                                if let Some(ns) = ns_opt {
                                    let pre = s;
                                    let out_f = (if a.own || ebp_unclean { SV_OWN } else { 0 })
                                        | (if ebp_unclean || a.dirty_rm != 0 || !a.clean_sm || a.own
                                        {
                                            SV_DIRTY
                                        } else {
                                            0
                                        });
                                    for g in 0..8 {
                                        if g != ESP {
                                            s.r[g] = match ns.exit[g] {
                                                Exit::Top => Sv::Top,
                                                Exit::In(h) => pre.get(h as usize),
                                                Exit::Maybe => Sv::T(out_f),
                                            };
                                        }
                                    }
                                    s.esp = own_add(s.esp, ns.pops as i64)?;
                                    if a.own || ebp_unclean {
                                        nc_degrade(&mut s, regs, key.dirty_regs);
                                    }
                                } else {
                                    skip_next = true;
                                }
                            }
                            _ => return None, // unknown callee: may capture, `ESP` unknown
                        }
                        if !skip_next {
                            succ_buf[0] = Some((next, s));
                            nsucc = 1;
                        }
                    }
                    FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
                        if !matches!(i.op0_kind(), OpKind::NearBranch32) {
                            return None;
                        }
                        let tg = self.rva(i.near_branch_target())?;
                        let mut s_taken = s;
                        let mut s_fall = s;
                        if i.flow_control() == FlowControl::ConditionalBranch {
                            if x.writes.iter().any(|w| w.0 == 1) {
                                let clob = |st: &mut Ns| {
                                    let v = st.r[1];
                                    st.r[1] = if v.tainted(regs) {
                                        Sv::T(v.flags(key.dirty_regs))
                                    } else {
                                        Sv::Top
                                    };
                                    st.bnd[1] = (1, 0);
                                    if st.nz.is_some_and(|n| n.0 == 1) {
                                        st.nz = None;
                                    }
                                    if st.cmp.is_some_and(|c| c.reg == 1) {
                                        st.cmp = None;
                                    }
                                };
                                clob(&mut s_taken);
                                clob(&mut s_fall);
                            }
                            if let Some(c) = s.cmp {
                                let g = c.reg as usize;
                                match c.kind {
                                    FlagKind::Cmp => match m {
                                        Mnemonic::Ja if c.k < NC_MAX_SWITCH => {
                                            s_fall.bnd[g] = (0, c.k as i16);
                                        }
                                        Mnemonic::Jae if c.k >= 1 && c.k <= NC_MAX_SWITCH => {
                                            s_fall.bnd[g] = (0, (c.k - 1) as i16);
                                        }
                                        Mnemonic::Jb if c.k >= 1 && c.k <= NC_MAX_SWITCH => {
                                            s_taken.bnd[g] = (0, (c.k - 1) as i16);
                                        }
                                        Mnemonic::Jbe if c.k < NC_MAX_SWITCH => {
                                            s_taken.bnd[g] = (0, c.k as i16);
                                        }
                                        _ => {}
                                    },
                                    FlagKind::Sub => match m {
                                        Mnemonic::Jb if c.k >= 1 && c.k <= NC_MAX_SWITCH => {
                                            s_taken.bnd[g] = (-(c.k as i16), -1);
                                        }
                                        Mnemonic::Jbe if c.k >= 1 && c.k < NC_MAX_SWITCH => {
                                            s_taken.bnd[g] = (-(c.k as i16), 0);
                                        }
                                        _ => {}
                                    },
                                    FlagKind::Test => match m {
                                        Mnemonic::Jne => s_taken.nz = Some((c.reg, c.k)),
                                        Mnemonic::Je => s_fall.nz = Some((c.reg, c.k)),
                                        _ => {}
                                    },
                                }
                            }
                        }
                        if self.ix.is_entry(tg) && tg != t {
                            // Tail call: the target returns for us.
                            if s_taken.esp != 0 {
                                return None;
                            }
                            let a = nc_args(&s_taken, key, regs, 4);
                            let (n, r) = if a.any {
                                if a.fp_ebp
                                    && !self
                                        .summary(Callee::Local(tg), depth + 1)
                                        .is_some_and(|x| x.ebp_clean)
                                {
                                    return None;
                                }
                                let k2 = NcKey {
                                    t: tg,
                                    regs: a.rm,
                                    dirty_regs: a.dirty_rm,
                                    stack: key.stack,
                                    clean_stack: key.clean_stack,
                                    fp_ebp: a.fp_ebp,
                                };
                                let ns = self.nocap(k2, depth + 1)?;
                                let out_f = (if a.own { SV_OWN } else { 0 })
                                    | (if a.dirty_rm != 0 || !key.clean_stack || a.own {
                                        SV_DIRTY
                                    } else {
                                        0
                                    });
                                let mut r = [Sv::Top; 8];
                                for (g, slot) in r.iter_mut().enumerate() {
                                    if g != ESP {
                                        *slot = match ns.exit[g] {
                                            Exit::Top => Sv::Top,
                                            Exit::In(h) => s_taken.get(h as usize),
                                            Exit::Maybe => Sv::T(out_f),
                                        };
                                    }
                                }
                                (ns.pops, r)
                            } else {
                                let sum = self.summary(Callee::Local(tg), depth + 1)?;
                                if a.fp_ebp && !sum.ebp_clean {
                                    return None;
                                }
                                let mut r = s_taken.r;
                                for g in [0, 1, 2] {
                                    r[g] = Sv::Top;
                                }
                                (sum.pops, r)
                            };
                            if r[EBP] != Sv::In(EBP as u8) {
                                return None;
                            }
                            nc_exit(&mut out, n, &r, regs)?;
                        } else {
                            succ_buf[nsucc] = Some((tg, s_taken));
                            nsucc += 1;
                        }
                        if i.flow_control() == FlowControl::ConditionalBranch {
                            succ_buf[nsucc] = Some((next, s_fall));
                            nsucc += 1;
                        }
                    }
                    FlowControl::IndirectBranch => {
                        if let Some(targets) = self.sw_callee_targets(t, &i, &s.bnd) {
                            sw_succ = Some(targets);
                        } else {
                            // Tail jump to a CRT import thunk slot.
                            if i.op0_kind() != OpKind::Memory
                                || i.memory_base() != Register::None
                                || i.memory_index() != Register::None
                                || s.esp != 0
                                || s.r[EBP] != Sv::In(EBP as u8)
                            {
                                return None;
                            }
                            let a = nc_args(&s, key, regs, 4);
                            let mut r = s.r;
                            let n = match self.ix.import_with_args(i.memory_displacement32()) {
                                (Import::NoCapture, arg_bytes) => {
                                    let passed =
                                        a.sm == ALL || (a.sm & arg_bits_mask(arg_bytes)) != 0;
                                    if passed && (!a.clean_sm || (a.own && a.own_tainted)) {
                                        return None;
                                    }
                                    let f = (if a.own { SV_OWN } else { 0 })
                                        | (if !a.clean_sm { SV_DIRTY } else { 0 });
                                    r[EAX] = if passed { Sv::T(f) } else { Sv::Top };
                                    0
                                }
                                (Import::Cdecl, _) if !a.any => {
                                    r[EAX] = Sv::Top;
                                    0
                                }
                                (Import::Stdcall(n), _)
                                    if a.rm == 0
                                        && a.sm != ALL
                                        && (a.sm & arg_bits_mask(n)) == 0 =>
                                {
                                    r[EAX] = Sv::Top;
                                    n
                                }
                                _ => return None,
                            };
                            r[1] = Sv::Top;
                            r[2] = Sv::Top;
                            nc_exit(&mut out, n, &r, regs)?;
                        }
                    }
                    FlowControl::Interrupt | FlowControl::Exception => {
                        let stop = matches!(
                            m,
                            Mnemonic::Int3
                                | Mnemonic::Int1
                                | Mnemonic::Ud0
                                | Mnemonic::Ud1
                                | Mnemonic::Ud2
                        ) || (m == Mnemonic::Int && i.immediate8() == 0x29);
                        if !stop {
                            return None;
                        }
                    }
                    FlowControl::Next => {
                        if m != Mnemonic::Hlt {
                            self.nc_step(&mut s, &x, key, regs)?;
                            self.sw_step_bounds(&i, &x, &mut s.bnd, &mut s.nz, &mut s.cmp);
                            succ_buf[0] = Some((next, s));
                            nsucc = 1;
                        }
                    }
                    FlowControl::XbeginXabortXend => return None,
                }
                for &(n, ns_edge) in succ_buf[..nsucc].iter().flatten() {
                    match states.get_mut(&n) {
                        None => {
                            states.insert(n, ns_edge);
                            work.push(n);
                        }
                        Some(o) => {
                            if o.merge(&ns_edge, regs, key.dirty_regs)? {
                                work.push(n);
                            }
                        }
                    }
                }
                if let Some(ts) = sw_succ {
                    for n in ts {
                        match states.get_mut(&n) {
                            None => {
                                states.insert(n, s);
                                work.push(n);
                            }
                            Some(o) => {
                                if o.merge(&s, regs, key.dirty_regs)? {
                                    work.push(n);
                                }
                            }
                        }
                    }
                }
            }
            let cur = out?;
            if !saw_self || assumed == Some(cur) {
                return Some(cur);
            }
            assumed = Some(cur);
        }
        None
    }

    /// Address class of a memory operand in a summary.
    fn nc_addr(&self, s: &Ns, mm: &Mem, key: NcKey, regs: u8) -> Na {
        if matches!(mm.seg, Register::FS | Register::GS) {
            return Na::Other;
        }
        let v = nc_lea(
            s,
            mm.base,
            mm.index,
            mm.scale,
            mm.disp,
            regs,
            key.dirty_regs,
        );
        match v {
            Sv::Own(o) => own_na(s, o, mm.size as i32),
            v if v.own() => Na::OwnAny,
            v if v.tainted(regs) => Na::Caller(v.dirty(key.dirty_regs)),
            _ => Na::Other,
        }
    }

    /// One non-control-flow instruction of a summary. `None`: a tainted
    /// value escapes (or the walk cannot follow `ESP`).
    fn nc_step(&self, s: &mut Ns, x: &Ins, key: NcKey, regs: u8) -> Option<()> {
        let i = &x.i;
        let m = i.mnemonic();
        let dregs = key.dirty_regs;
        match m {
            Mnemonic::Push | Mnemonic::Pushfd | Mnemonic::Pushf => {
                let d = -i.stack_pointer_increment();
                let v = match (m, i.op0_kind()) {
                    (Mnemonic::Push, OpKind::Register) => {
                        let g = gpr(i.op0_register())?;
                        let v = s.get(g);
                        if d == 4 {
                            v
                        } else if v.tainted(regs) {
                            Sv::T(v.flags(dregs))
                        } else {
                            Sv::Top
                        }
                    }
                    (Mnemonic::Push, OpKind::Memory) => {
                        let mm = x.mem.iter().find(|mm| is_read(mm.access))?;
                        let a = self.nc_addr(s, mm, key, regs);
                        nc_load(s, key, regs, a, mm.size as i32)
                    }
                    _ => Sv::Top,
                };
                s.esp = own_add(s.esp, -(d as i64))?;
                return nc_store(s, regs, dregs, own_na(s, s.esp, d), d, v, false);
            }
            Mnemonic::Pop | Mnemonic::Popfd | Mnemonic::Popf => {
                let d = i.stack_pointer_increment();
                let v = nc_load(s, key, regs, own_na(s, s.esp, d), d);
                s.esp = own_add(s.esp, d as i64)?;
                if m == Mnemonic::Pop {
                    let g = reg_op(i, 0)?; // `pop [mem]` / `pop sreg`: unsupported
                    if g == ESP {
                        return None;
                    }
                    nc_set(s, g, i.op0_register().size(), v, false, regs, dregs);
                }
                return Some(());
            }
            Mnemonic::Leave => {
                let Sv::Own(o) = s.r[EBP] else { return None };
                let v = nc_load(s, key, regs, own_na(s, o, 4), 4);
                s.esp = own_add(o, 4)?;
                s.r[EBP] = v;
                return Some(());
            }
            _ => {}
        }
        let rep = i.is_string_instruction();
        // Memory reads.
        let mut memv_opt: Option<Sv> = None;
        for mm in &x.mem {
            if is_read(mm.access) {
                let a = match self.nc_addr(s, mm, key, regs) {
                    Na::Own(_) if rep => Na::OwnAny,
                    a => a,
                };
                let lv = nc_load(s, key, regs, a, mm.size as i32);
                memv_opt = Some(match memv_opt {
                    None => lv,
                    Some(prev) => prev.join(lv, regs, dregs),
                });
            }
        }
        let memv = memv_opt.unwrap_or(Sv::Top);
        let mut data = memv;
        for g in 0..8 {
            if x.data_reads & (1 << g) != 0 {
                data = data.join(s.get(g), regs, dregs);
            }
        }
        let td = data.tainted(regs);
        if td && x.writes_non_gpr {
            return None; // frame pointer into an x87/SSE/segment register
        }
        let atomic = i.has_lock_prefix()
            || matches!(
                m,
                Mnemonic::Xchg | Mnemonic::Cmpxchg | Mnemonic::Cmpxchg8b | Mnemonic::Xadd
            );
        if atomic
            && !x.mem.is_empty()
            && (td
                || x.mem
                    .iter()
                    .any(|mm| self.nc_addr(s, mm, key, regs) != Na::Other))
        {
            return None;
        }
        // Memory writes.
        for mm in &x.mem {
            if is_write(mm.access) {
                let v = match m {
                    Mnemonic::Mov if reg_op(i, 1).is_some() && i.op1_register().size() == 4 => {
                        s.get(reg_op(i, 1).unwrap())
                    }
                    Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd => {
                        let ax = s.get(EAX);
                        if mm.size == 4 {
                            ax
                        } else if ax.tainted(regs) {
                            Sv::T(ax.flags(dregs))
                        } else {
                            Sv::Top
                        }
                    }
                    Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsd => memv,
                    _ => data,
                };
                let a = match self.nc_addr(s, mm, key, regs) {
                    Na::Own(_) if mm.size == 0 => Na::OwnAny,
                    a => a,
                };
                nc_store(s, regs, dregs, a, mm.size as i32, v, rep)?;
            }
        }
        // ESP writes.
        if x.writes_esp {
            let dst = i.op_count() > 0
                && i.op0_kind() == OpKind::Register
                && i.op0_register() == Register::ESP;
            let new = match m {
                Mnemonic::Add | Mnemonic::Sub if dst => {
                    let k = imm(i, 1).or_else(|| match reg_op(i, 1).map(|g| s.get(g)) {
                        Some(Sv::Const(c)) => Some(c as i32 as i64),
                        _ => None,
                    })?;
                    own_add(s.esp, if m == Mnemonic::Add { k } else { -k })? as i64
                }
                Mnemonic::Lea if dst => match nc_lea(
                    s,
                    i.memory_base(),
                    i.memory_index(),
                    i.memory_index_scale(),
                    i.memory_displacement32() as u64,
                    regs,
                    dregs,
                ) {
                    Sv::Own(o) => o as i64,
                    _ => return None,
                },
                Mnemonic::Mov if dst => match reg_op(i, 1).map(|g| s.get(g)) {
                    Some(Sv::Own(o)) => o as i64,
                    _ => return None,
                },
                // One `and esp, -N`: a second anchor below the entry frame.
                Mnemonic::And
                    if dst
                        && s.al == i32::MAX
                        && s.esp <= 0
                        && s.esp as i64 > -NC_OFF
                        && s.slots().iter().all(|&(eo, _)| eo >= s.esp) =>
                {
                    let n = imm(i, 1).map(|k| -k)?;
                    if !(4..=4096).contains(&n) || n & (n - 1) != 0 {
                        return None;
                    }
                    s.al = s.esp;
                    s.al_hi = s.slots().iter().map(|&(eo, _)| eo).fold(0, i32::min);
                    AL as i64
                }
                _ => return None, // `xchg`, `enter`, `pusha`, ...
            };
            s.esp = own_off(new)?;
            if x.writes.is_empty() {
                return Some(());
            }
        }
        // GPR writes.
        let dst = reg_op(i, 0);
        let dsz = if i.op_count() > 0 && i.op0_kind() == OpKind::Register {
            i.op0_register().size()
        } else {
            0
        };
        match (m, dst) {
            (Mnemonic::Mov, Some(d)) if d != ESP => {
                let v = if let Some(g) = reg_op(i, 1) {
                    s.get(g)
                } else if let Some(k) = imm(i, 1) {
                    Sv::Const(k as u32)
                } else {
                    memv
                };
                nc_set(s, d, dsz, v, false, regs, dregs);
            }
            (Mnemonic::Lea, Some(d)) if d != ESP => {
                let v = nc_lea(
                    s,
                    i.memory_base(),
                    i.memory_index(),
                    i.memory_index_scale(),
                    i.memory_displacement32() as u64,
                    regs,
                    dregs,
                );
                nc_set(s, d, dsz, v, false, regs, dregs);
            }
            (Mnemonic::Xor | Mnemonic::Sub, Some(d))
                if reg_op(i, 1) == Some(d) && i.op1_register() == i.op0_register() =>
            {
                nc_set(s, d, dsz, Sv::Const(0), false, regs, dregs);
            }
            (Mnemonic::Add | Mnemonic::Sub, Some(d)) if dsz == 4 && d != ESP => {
                let a = s.r[d];
                let b = if let Some(k) = imm(i, 1) {
                    Sv::Const(k as u32)
                } else if let Some(g) = reg_op(i, 1) {
                    s.get(g)
                } else {
                    memv
                };
                let add = m == Mnemonic::Add;
                let v = match (a, b) {
                    (Sv::Own(o), Sv::Const(c)) => {
                        let c = c as i32 as i64;
                        own_add(o, if add { c } else { -c }).map_or(Sv::T(SV_OWN), Sv::Own)
                    }
                    (Sv::Const(c), Sv::Own(o)) if add => {
                        own_add(o, c as i32 as i64).map_or(Sv::T(SV_OWN), Sv::Own)
                    }
                    (Sv::Const(p), Sv::Const(q)) => Sv::Const(if add {
                        p.wrapping_add(q)
                    } else {
                        p.wrapping_sub(q)
                    }),
                    (Sv::Own(p), Sv::Own(q)) if !add => {
                        if own_is_al(p) == own_is_al(q) {
                            Sv::Const(p.wrapping_sub(q) as u32)
                        } else {
                            Sv::Top
                        }
                    }
                    (a, b) if a.tainted(regs) || b.tainted(regs) => {
                        Sv::T(a.flags(dregs) | b.flags(dregs))
                    }
                    _ => Sv::Top,
                };
                s.r[d] = v;
            }
            (Mnemonic::Xchg, Some(d)) if dsz == 4 && reg_op(i, 1).is_some() => {
                let g = reg_op(i, 1)?;
                if d == ESP || g == ESP {
                    return None;
                }
                s.r.swap(d, g);
            }
            _ => {
                for &(g, sz, c) in &x.writes {
                    let old = s.r[g];
                    let v = if rep && old.tainted(regs) {
                        Sv::T(old.flags(dregs))
                    } else if td {
                        Sv::T(data.flags(dregs))
                    } else {
                        Sv::Top
                    };
                    nc_set(s, g, sz, v, c, regs, dregs);
                }
            }
        }
        Some(())
    }
}

fn own_is_al(o: i32) -> bool {
    (o as i64 - AL as i64).abs() < NC_OFF
}

/// Own-frame access `[o, o + size)`: exact unless it may alias across the
/// `and esp` boundary (the alignment gap, or entry-relative slots below it).
fn own_na(s: &Ns, o: i32, size: i32) -> Na {
    let al = own_is_al(o);
    if (al && s.al as i64 + (o as i64 - AL as i64) + size.max(1) as i64 > s.al_hi as i64)
        || (!al && s.al != i32::MAX && o < s.al_hi)
    {
        Na::OwnAny
    } else {
        Na::Own(o)
    }
}

/// `o + d` in the same summary anchor (entry or `and esp` frame).
fn own_add(o: i32, d: i64) -> Option<i32> {
    let r = o as i64 + d;
    let al = own_is_al(o);
    let ok = if al {
        (r - AL as i64).abs() < NC_OFF
    } else {
        (o as i64).abs() < NC_OFF && r.abs() < NC_OFF
    };
    ok.then_some(r as i32)
}

/// A summary `ESP` value in range of one anchor.
fn own_off(x: i64) -> Option<i32> {
    (x.abs() < NC_OFF || (x - AL as i64).abs() < NC_OFF).then_some(x as i32)
}

/// Address (or `lea`) value in a summary.
fn nc_lea(
    s: &Ns,
    base: Register,
    index: Register,
    scale: u32,
    disp: u64,
    regs: u8,
    dregs: u8,
) -> Sv {
    let narrow = |r: Register| r != Register::None && r.is_gpr() && r.size() != 4;
    if narrow(base) || narrow(index) {
        let vb = gpr(base).map_or(Sv::Top, |g| s.get(g));
        let vi = gpr(index).map_or(Sv::Top, |g| s.get(g));
        return if vb.tainted(regs) || vi.tainted(regs) {
            Sv::T(SV_OWN | SV_DIRTY)
        } else {
            Sv::Top
        };
    }
    let vb = gpr(base).map_or(Sv::Const(0), |g| s.get(g));
    let vi = gpr(index).map_or(Sv::Const(0), |g| s.get(g));
    let d = off32(disp);
    let sc = scale as i64;
    match (vb, vi) {
        (Sv::Own(o), Sv::Const(c)) => {
            own_add(o, c as i32 as i64 * sc + d).map_or(Sv::T(SV_OWN), Sv::Own)
        }
        (Sv::Const(c), Sv::Own(o)) if scale == 1 => {
            own_add(o, c as i32 as i64 + d).map_or(Sv::T(SV_OWN), Sv::Own)
        }
        (Sv::Const(b), Sv::Const(x)) => Sv::Const(
            b.wrapping_add(x.wrapping_mul(scale))
                .wrapping_add(disp as u32),
        ),
        (b, x) if b.own() || x.own() => Sv::T(SV_OWN | b.flags(dregs) | x.flags(dregs)),
        (b, x) if b.tainted(regs) || x.tainted(regs) => Sv::T(b.flags(dregs) | x.flags(dregs)),
        _ => Sv::Top,
    }
}

/// Stack dword `k` of the summary inputs may be tainted.
fn sbit(stack: u64, k: i64) -> bool {
    stack == ALL || (k < 64 && stack & (1u64 << k) != 0)
}

/// Value read from `[a, a + size)` in a summary.
fn nc_load(s: &Ns, key: NcKey, regs: u8, a: Na, size: i32) -> Sv {
    match a {
        Na::Own(o) => {
            let (lo, hi) = (o as i64, o as i64 + size.max(1) as i64);
            // Own slots below the entry `ESP`.
            if hi <= 0
                && size == 4
                && let Some(e) = s.slots().iter().find(|e| e.0 == o)
            {
                return e.1;
            }
            let mut t = false;
            let mut f = 0u8;
            for &(eo, ev) in s.slots() {
                if (eo as i64) < hi && eo as i64 + 4 > lo && ev.tainted(regs) {
                    t = true;
                    f |= ev.flags(key.dirty_regs);
                }
            }
            // The caller's outgoing arguments `[entry + 4 + 4k]`.
            let (alo, ahi) = (lo.max(4), hi);
            if alo < ahi {
                let (k0, k1) = ((alo - 4) / 4, (ahi - 1 - 4) / 4);
                if (k0..=k1.min(k0 + 64))
                    .any(|k| sbit(key.stack, k) && !(k < 64 && s.arg_clean & (1u64 << k) != 0))
                {
                    t = true;
                    if !key.clean_stack {
                        f |= SV_DIRTY;
                    }
                }
            }
            if t { Sv::T(f) } else { Sv::Top }
        }
        Na::OwnAny => {
            if !key.clean_stack || key.stack != 0 || s.slots().iter().any(|e| e.1.tainted(regs)) {
                Sv::T(SV_OWN | if key.clean_stack { 0 } else { SV_DIRTY })
            } else {
                Sv::Top
            }
        }
        // In-bounds accesses through a clean pointer to one of the caller's
        // objects never reach the caller's in-flight argument pushes (they
        // lie below all its objects).
        Na::Caller(dirty) => {
            if dirty {
                Sv::T(SV_DIRTY)
            } else {
                Sv::Top
            }
        }
        Na::Other => Sv::Top,
    }
}

/// Write `v` to `[a, a + size)` in a summary; `None` if a tainted value
/// leaves the callee's own frame (or the return address is overwritten).
fn nc_store(s: &mut Ns, regs: u8, dregs: u8, a: Na, size: i32, v: Sv, rep: bool) -> Option<()> {
    let tv = v.tainted(regs);
    match a {
        Na::Own(o) => {
            let (lo, hi) = (o as i64, o as i64 + size.max(1) as i64);
            if lo < 4 && hi > 0 {
                return None; // return address
            }
            if lo >= 4 {
                // The caller's argument area: no frame pointer may land there.
                if tv {
                    return None;
                }
                if !rep && size >= 4 {
                    for k in 0..64i64 {
                        let s0 = 4 + 4 * k;
                        if lo <= s0 && hi >= s0 + 4 {
                            s.arg_clean |= 1u64 << k;
                        }
                    }
                }
                return Some(());
            }
            if rep {
                return nc_store(s, regs, dregs, Na::OwnAny, size, v, false);
            }
            let mut k = 0;
            while k < s.n as usize {
                let (eo, ev) = s.slots[k];
                if (eo as i64) < hi && eo as i64 + 4 > lo {
                    if eo == o && size == 4 {
                        s.remove(k);
                        continue;
                    }
                    if ev.tainted(regs) {
                        s.slots[k].1 = Sv::T(ev.flags(dregs));
                        k += 1;
                        continue;
                    }
                    s.remove(k);
                    continue;
                }
                k += 1;
            }
            match v {
                Sv::Top | Sv::Const(_) => {}
                _ if size == 4 => s.put(o, v)?,
                _ if tv => {
                    let old = s
                        .slots()
                        .iter()
                        .find(|e| e.0 == o)
                        .map_or(0, |e| e.1.flags(dregs));
                    s.put(o, Sv::T(v.flags(dregs) | old))?;
                }
                _ => {}
            }
            Some(())
        }
        Na::OwnAny => {
            if tv {
                return None;
            }
            nc_degrade(s, regs, dregs);
            Some(())
        }
        Na::Caller(_) | Na::Other => {
            if tv {
                None
            } else {
                Some(())
            }
        }
    }
}

/// Own slots after a write the walk cannot place (or a callee given a
/// pointer into the frame): each tracked value may have been overwritten,
/// except saved callee-saved registers (ABI / in-bounds assumption).
fn nc_degrade(s: &mut Ns, regs: u8, dregs: u8) {
    s.arg_clean = 0;
    let mut k = 0;
    while k < s.n as usize {
        let v = s.slots[k].1;
        match v {
            Sv::In(g) if matches!(g as usize, 3 | 5 | 6 | 7) => k += 1,
            _ if v.tainted(regs) => {
                s.slots[k].1 = Sv::T(v.flags(dregs));
                k += 1;
            }
            _ => s.remove(k),
        }
    }
}

fn nc_set(s: &mut Ns, g: usize, size: usize, v: Sv, cond: bool, regs: u8, dregs: u8) {
    let old = s.r[g];
    let new = if size >= 4 {
        v
    } else if old.tainted(regs) || v.tainted(regs) {
        Sv::T(old.flags(dregs) | v.flags(dregs))
    } else {
        Sv::Top
    };
    s.r[g] = if cond {
        old.join(new, regs, dregs)
    } else {
        new
    };
}

struct NcArgs {
    rm: u8,
    dirty_rm: u8,
    sm: u64,
    clean_sm: bool,
    own: bool,
    own_tainted: bool,
    any: bool,
    fp_ebp: bool,
}

/// Inputs a summary passes to a callee entered with `[esp]` = return
/// address at own offset `base - 4` (a `call` at `ESP` = `base`, or a tail
/// jump at `ESP` = 0 with `base` = 4).
fn nc_args(s: &Ns, key: NcKey, regs: u8, base: i32) -> NcArgs {
    let fp_slot = |o: i32| {
        s.slots()
            .iter()
            .any(|e| e.0 == o && e.1 == Sv::In(EBP as u8))
    };
    let own_tainted = s.slots().iter().any(|e| e.1.tainted(regs)) || key.stack != 0;
    let fp_ebp = (key.fp_ebp && s.r[EBP] == Sv::In(EBP as u8))
        || matches!(s.r[EBP], Sv::Own(o) if fp_slot(o));
    let mut rm = 0u8;
    let mut dirty_rm = 0u8;
    let mut own = false;
    let mut any = false;
    for g in 0..8 {
        let v = s.r[g];
        // `EBP` = the caller's or this frame's frame-pointer chain
        // (callees do not walk it: the caller-side `except_fp` assumption).
        let chain = g == EBP
            && ((key.fp_ebp && v == Sv::In(EBP as u8)) || matches!(v, Sv::Own(o) if fp_slot(o)));
        if g != ESP && v.tainted(regs) && !chain {
            rm |= 1 << g;
            if v.own() || v.dirty(key.dirty_regs) {
                dirty_rm |= 1 << g;
            }
            own |= v.own();
            any = true;
        }
    }
    let mut sm = 0u64;
    let mut clean_sm = true;
    let aligned = base.rem_euclid(4) == 0;
    for &(eo, ev) in s.slots() {
        if eo < base || !ev.tainted(regs) {
            continue;
        }
        own |= ev.own();
        let saved_fp = key.fp_ebp
            && ev == Sv::In(EBP as u8)
            && matches!(s.r[EBP], Sv::Own(fp) if eo == fp && base < fp);
        if !saved_fp {
            any = true;
        }
        if ev.own() || ev.dirty(key.dirty_regs) {
            clean_sm = false;
        }
        let k = (eo - base) / 4;
        if !aligned || (eo - base) % 4 != 0 || k >= 64 {
            sm = ALL;
        } else if sm != ALL {
            sm |= 1u64 << k;
            // A misaligned entry would straddle two dwords: covered by `ALL` above.
        }
    }
    // The caller's arguments above our entry (`[entry + 4 + 4j]`).
    if key.stack != 0 {
        any = true;
        if !key.clean_stack {
            clean_sm = false;
        }
        if sm != ALL {
            if key.stack == ALL || !aligned {
                sm = ALL;
            } else {
                for j in 0..64i64 {
                    if sbit(key.stack, j) {
                        let o = 4 + 4 * j;
                        let k = (o - base as i64) / 4;
                        if k >= 64 {
                            sm = ALL;
                            break;
                        }
                        sm |= 1u64 << k;
                    }
                }
            }
        }
    }
    NcArgs {
        rm,
        dirty_rm,
        sm,
        clean_sm,
        own,
        own_tainted,
        any,
        fp_ebp,
    }
}

/// Fold one `ret` (registers `r`, `ret n`) into the summary.
fn nc_exit(out: &mut Option<NoCap>, n: u16, r: &[Sv; 8], regs: u8) -> Option<()> {
    let mut ex = [Exit::Top; 8];
    for g in 0..8 {
        if g != ESP {
            ex[g] = match r[g] {
                Sv::Top | Sv::Const(_) => Exit::Top,
                Sv::In(h) => Exit::In(h),
                Sv::Own(_) | Sv::T(_) => Exit::Maybe,
            };
        }
    }
    match out {
        None => *out = Some(NoCap { pops: n, exit: ex }),
        Some(o) => {
            if o.pops != n {
                return None;
            }
            let t = |e: Exit| match e {
                Exit::Top => false,
                Exit::In(h) => regs & (1 << h) != 0,
                Exit::Maybe => true,
            };
            for (g, &e) in ex.iter().enumerate() {
                if o.exit[g] != e {
                    o.exit[g] = if t(o.exit[g]) || t(e) {
                        Exit::Maybe
                    } else {
                        Exit::Top
                    };
                }
            }
        }
    }
    Some(())
}

/// Transfer one instruction.
fn step(ctx: &mut Ctx<'_>, st: &mut St, x: &Ins, pc: u32) -> Result<Flow, Halt> {
    let i = &x.i;
    let m = i.mnemonic();
    if x.seg_write {
        return Err(Halt::Escape(Escape::Handler));
    }
    let taint_reg = (0..8).any(|g| x.data_reads & (1 << g) != 0 && st.get(g).tainted());
    // Addresses use the state before this instruction (`st` changes below).
    let pre = *st;
    let cls = |mm: &Mem| addr(&pre, mm.seg, mm.base, mm.index, mm.scale, mm.disp);
    let is_str = i.is_string_instruction();
    // A read that may hit a pushed tainted dword yields a frame pointer
    // (`pop`/`leave` handle their own stack read).
    let win_read = st.arg_mask != 0
        && !matches!(
            m,
            Mnemonic::Pop | Mnemonic::Popfd | Mnemonic::Popf | Mnemonic::Leave | Mnemonic::Ret
        )
        && x.mem.iter().any(|mm| {
            is_read(mm.access)
                && ((is_str && cls(mm) != A::NotFrame) || hits_mask(st, cls(mm), mm.size as i32))
        });
    let taint_in = taint_reg || win_read;
    let mem_write = x.mem.iter().any(|m| is_write(m.access));
    let mem_write_tainted = match m {
        Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd => st.get(EAX).tainted(),
        Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsd => win_read,
        _ => taint_in,
    };
    // A tainted push or exact 4-byte `mov [esp+4k], reg32` inside own live frame
    // is tracked in `arg_mask`; any other tainted store escapes.
    if mem_write_tainted && mem_write && m != Mnemonic::Push && !st.esc {
        if !win_read
            && !is_str
            && !i.has_lock_prefix()
            && m == Mnemonic::Mov
            && x.mem.len() == 1
            && is_write(x.mem[0].access)
            && !is_read(x.mem[0].access)
            && x.mem[0].size == 4
            && !x.mem[0].vsib
            && let Some(src_g) = reg_op(i, 1)
            && i.op1_register().size() == 4
            && let Esp::Known(ea, e) = st.esp
            && let A::Exact(a, o) = cls(&x.mem[0])
            && a == ea
            && o >= e
            && o + 4 <= 0
            && (o - e) % 4 == 0
            && (o - e) / 4 < 64
        {
            let k = ((o - e) / 4) as u32;
            let mk = if st.arg_mask == ALL {
                ALL
            } else {
                st.arg_mask | (1u64 << k)
            };
            let mut lo = st.arg_lo;
            lo.note(st.get(src_g));
            set_mask(st, mk, lo);
            return Ok(Flow::Next);
        }
        ctx.escape(st, Escape::Store)?;
    }
    if taint_in && x.writes_non_gpr && !st.esc {
        ctx.escape(st, Escape::NonGpr)?;
    }
    let atomic = (i.has_lock_prefix()
        || matches!(
            m,
            Mnemonic::Xchg | Mnemonic::Cmpxchg | Mnemonic::Cmpxchg8b | Mnemonic::Xadd
        ))
        && !x.mem.is_empty();
    let fence_idiom = i.has_lock_prefix()
        && matches!(m, Mnemonic::Or | Mnemonic::Add)
        && imm(i, 1) == Some(0)
        && x.mem.len() == 1
        && matches!(cls(&x.mem[0]), A::Exact(..));
    if atomic && !fence_idiom && x.mem.iter().any(|mm| cls(mm) != A::NotFrame) {
        return Err(Halt::Escape(Escape::Atomic));
    }
    // A clean full overwrite of a tainted pushed dword (`push ecx` as a
    // 4-byte allocation, then `fstp [esp]`) clears it.
    if mem_write
        && !taint_in
        && !is_str
        && m != Mnemonic::Push
        && st.arg_mask != 0
        && st.arg_mask != ALL
        && let Esp::Known(ea, e) = st.esp
    {
        let mut mk = st.arg_mask;
        for mm in x.mem.iter().filter(|mm| mm.access == OpAccess::Write) {
            if let A::Exact(a, o) = addr(st, mm.seg, mm.base, mm.index, mm.scale, mm.disp)
                && a == ea
            {
                let (o, n) = (o as i64, mm.size as i64);
                for k in 0..64 {
                    let s = e as i64 + 4 * k;
                    if o <= s && o + n >= s + 4 {
                        mk &= !(1u64 << k);
                    }
                }
            }
        }
        let lo = st.arg_lo;
        set_mask(st, mk, lo);
    }
    let any_taint = |st: &St, except_fp: bool| {
        (0..8).any(|g| {
            g != ESP
                && st.r[g].tainted()
                && !(except_fp && g == EBP && st.r[g] == V::Frame(Anc::Base, -4))
        })
    };
    if matches!(m, Mnemonic::Sysenter | Mnemonic::Syscall) {
        if !st.esc && (any_taint(st, true) || st.arg_mask != 0) {
            ctx.escape(st, Escape::Syscall)?;
        }
        for g in [0, 1, 2] {
            st.r[g] = V::Top;
        }
        return Ok(Flow::Next);
    }
    match i.flow_control() {
        FlowControl::Call | FlowControl::IndirectCall => {
            if m != Mnemonic::Call || i.is_call_far() || i.is_call_far_indirect() {
                return Err(Halt::Bail(Bail::Unsupported));
            }
            let c = ctx.callee(i);
            if let Callee::Local(t) = c
                && t == pc + i.len() as u32
            {
                // PIC GetPC idiom (`call $+5`): pushes the constant next PC onto the stack
                // and falls through (never a frame pointer).
                st.esp = shift(st.esp, -4);
                st.pushed = st.pushed.saturating_add(4).min(1024);
                set_mask(st, shift_by(st.arg_mask, Some(-4)), st.arg_lo);
                return Ok(Flow::Next);
            }
            let nocap_args = match c {
                Callee::Import(Import::NoCapture, n) => Some(n),
                _ => None,
            };
            let nocap = nocap_args.is_some();
            let mut nocap_passed = false;
            if let Some(arg_bytes) = nocap_args
                && st.arg_mask != 0
            {
                nocap_passed = st.arg_mask == ALL || (st.arg_mask & arg_bits_mask(arg_bytes)) != 0;
                if nocap_passed {
                    // `memcpy`-class CRT routines copy bytes from their pointer
                    // arguments: those pointers must not reach pushed/spilled frame pointers.
                    let top = 4 * (64 - st.arg_mask.leading_zeros()) as i64;
                    let clean =
                        st.arg_mask != ALL && arg_lo_clean_above(ctx, st.esp, top, st.arg_lo);
                    if !clean {
                        ctx.escape(st, Escape::Call)?;
                    }
                }
            }
            let mut sum_opt: Option<Option<Sum>> = None;
            let fp_ebp_live = st.r[EBP] == V::Frame(Anc::Base, -4);
            // Only exempt live frame-pointer `EBP` across calls whose callee is
            // proven not to read/escape incoming `EBP` (prevents nested/finally
            // funclets that access `[ebp - k]` from escaping unseen).
            let ebp_clean = if !fp_ebp_live {
                true
            } else {
                let s = ctx.summary(c, 0);
                sum_opt = Some(s);
                s.is_some_and(|sm| sm.ebp_clean)
            };
            if !nocap && !st.esc && (st.arg_mask != 0 || any_taint(st, ebp_clean)) {
                let mut survived = false;
                if !any_taint(st, ebp_clean) && st.arg_mask != 0 && st.arg_mask != ALL {
                    let s = sum_opt.unwrap_or_else(|| {
                        let s = ctx.summary(c, 0);
                        sum_opt = Some(s);
                        s
                    });
                    if let Some(Sum {
                        max_arg: Some(ma), ..
                    }) = s
                        && (st.arg_mask & arg_bits_mask(ma)) == 0
                    {
                        survived = true;
                    }
                }
                if !survived {
                    // A frame pointer reaches a local callee: proven non-capturing?
                    if let Callee::Local(t) = c
                        && let Some(ns) = local_nocap(ctx, st, t)
                    {
                        let pre = *st;
                        for g in 0..8 {
                            if g != ESP {
                                st.r[g] = match ns.exit[g] {
                                    Exit::Top => V::Top,
                                    Exit::In(h) if h as usize != ESP => pre.r[h as usize],
                                    _ => V::Maybe,
                                };
                            }
                        }
                        st.pushed = 0;
                        st.esp = shift(st.esp, ns.pops as i64);
                        set_mask(st, shift_by(pre.arg_mask, Some(ns.pops as i64)), pre.arg_lo);
                        return Ok(Flow::Next);
                    }
                    ctx.escape(st, Escape::Call)?;
                }
            }
            let sum = sum_opt.unwrap_or_else(|| ctx.summary(c, 0));
            if !nocap && let Esp::Known(a, e) = st.esp {
                let w = match sum.and_then(|s| s.max_arg) {
                    Some(m) => m as i32,
                    None => st.pushed as i32,
                }
                .max(0);
                if w > 0 && !ctx.excl.contains(&(a, e, e + w)) {
                    ctx.excl.push((a, e, e + w));
                }
            }
            let ret = if nocap_passed { V::Maybe } else { V::Top };
            st.pushed = 0;
            for g in [0, 1, 2] {
                st.r[g] = V::Top;
            }
            st.r[EAX] = ret;
            let pops = sum.map(|s| s.pops);
            st.esp = match (st.esp, pops) {
                (Esp::Known(a, e), Some(n)) => Esp::Known(a, e + n as i32),
                _ => Esp::Unknown,
            };
            let (m0, l0) = (st.arg_mask, st.arg_lo);
            set_mask(st, shift_by(m0, pops.map(i64::from)), l0);
            return Ok(Flow::Next);
        }
        FlowControl::Return => {
            if m != Mnemonic::Ret {
                return Err(Halt::Bail(Bail::Unsupported));
            }
            if !st.esc && (any_taint(st, false) || st.arg_mask != 0) {
                ctx.escape(st, Escape::Return)?;
            }
            if matches!(st.esp, Esp::Known(..)) && st.esp != Esp::Known(Anc::Base, 0) {
                return Err(Halt::Bail(Bail::UnbalancedRet));
            }
            return Ok(Flow::Stop);
        }
        FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
            if !matches!(i.op0_kind(), OpKind::NearBranch32) {
                return Err(Halt::Bail(Bail::Unsupported));
            }
            if is_tail(ctx, i) {
                if !st.esc && (any_taint(st, false) || st.arg_mask != 0) {
                    ctx.escape(st, Escape::TailCall)?;
                }
                if matches!(st.esp, Esp::Known(..)) && st.esp != Esp::Known(Anc::Base, 0) {
                    return Err(Halt::Bail(Bail::OutOfRange));
                }
            }
            if i.flow_control() == FlowControl::ConditionalBranch
                && x.writes.iter().any(|w| w.0 == 1)
            {
                let v = if st.r[1].tainted() { V::Maybe } else { V::Top };
                st.r[1] = v; // loop / jecxz family
            }
            return Ok(Flow::Next);
        }
        FlowControl::IndirectBranch => {
            if i.is_jmp_far() || i.is_jmp_far_indirect() {
                return Err(Halt::Bail(Bail::Unsupported));
            }
            if import_thunk_jump(ctx, i) {
                if !st.esc && (any_taint(st, false) || st.arg_mask != 0) {
                    ctx.escape(st, Escape::TailCall)?;
                }
                if matches!(st.esp, Esp::Known(..)) && st.esp != Esp::Known(Anc::Base, 0) {
                    return Err(Halt::Bail(Bail::OutOfRange));
                }
                return Ok(Flow::Stop);
            }
            if ctx.switches.contains_key(&pc) {
                return Ok(Flow::Next); // resolved jump table: successors in `run_block`
            }
            return Err(Halt::Bail(Bail::IndirectJump));
        }
        FlowControl::Interrupt => {
            return match m {
                Mnemonic::Int3 | Mnemonic::Int1 => Ok(Flow::Stop),
                Mnemonic::Int if i.immediate8() == 0x29 => Ok(Flow::Stop),
                _ => {
                    if !st.esc && (any_taint(st, true) || st.arg_mask != 0) {
                        ctx.escape(st, Escape::Syscall)?;
                    }
                    for g in [0, 1, 2] {
                        st.r[g] = V::Top;
                    }
                    Ok(Flow::Next)
                }
            };
        }
        FlowControl::Exception => {
            return match m {
                Mnemonic::Ud2 | Mnemonic::Ud0 | Mnemonic::Ud1 => Ok(Flow::Stop),
                _ => Err(Halt::Bail(Bail::Unsupported)),
            };
        }
        FlowControl::XbeginXabortXend => return Err(Halt::Bail(Bail::Unsupported)),
        FlowControl::Next => {}
    }
    if m == Mnemonic::Hlt {
        return Ok(Flow::Stop);
    }

    // ESP writes.
    if x.writes_esp {
        let dst_esp = i.op_count() > 0
            && i.op0_kind() == OpKind::Register
            && gpr(i.op0_register()) == Some(ESP);
        let mut pushed = 0u16;
        let old = st.esp;
        let (m0, l0) = (st.arg_mask, st.arg_lo);
        // Pushed / popped / re-based tainted stack dwords.
        let mut amask: Option<u64> = None;
        let mut popped = m0 == ALL || m0 & 1 != 0;
        let new: Esp = match m {
            Mnemonic::Push | Mnemonic::Pushfd | Mnemonic::Pushf => {
                let d = i.stack_pointer_increment();
                pushed = st.pushed.saturating_add(d.unsigned_abs() as u16).min(1024);
                // Relative to `ESP`, valid even when `ESP` itself is unknown.
                amask = Some(if d == -4 {
                    shift_by(m0, Some(-4)) | u64::from(taint_in)
                } else if m0 != 0 || taint_in {
                    ALL
                } else {
                    0
                });
                shift(st.esp, d as i64)
            }
            Mnemonic::Pop | Mnemonic::Popfd | Mnemonic::Popf if !dst_esp => {
                let d = i.stack_pointer_increment() as i64;
                amask = Some(shift_by(m0, Some(d)));
                shift(st.esp, d)
            }
            Mnemonic::Add | Mnemonic::Sub if dst_esp && i.op0_register() == Register::ESP => {
                let d = imm(i, 1).or_else(|| match reg_op(i, 1).map(|g| st.get(g)) {
                    Some(V::Const(c)) => Some(c as i32 as i64),
                    _ => None,
                });
                amask = Some(shift_by(
                    m0,
                    d.map(|d| if m == Mnemonic::Add { d } else { -d }),
                ));
                match d {
                    Some(d) => shift(st.esp, if m == Mnemonic::Add { d } else { -d }),
                    None => Esp::Unknown,
                }
            }
            Mnemonic::And if dst_esp && i.op0_register() == Register::ESP => {
                let k = imm(i, 1).unwrap_or(0);
                let n = (-k) as u32;
                if !(k < 0 && n.is_power_of_two() && (4..=4096).contains(&n)) {
                    Esp::Unknown
                } else {
                    match st.esp {
                        Esp::Known(Anc::Base, o) if o <= 0 => {
                            match ctx.align {
                                None => ctx.align = Some((o, n)),
                                Some(f) if f == (o, n) => {}
                                Some(_) => return Err(Halt::Bail(Bail::DynamicStack)),
                            }
                            Esp::Known(Anc::Al, 0)
                        }
                        _ => return Err(Halt::Bail(Bail::DynamicStack)),
                    }
                }
            }
            Mnemonic::Lea if dst_esp => match lea_value(
                st,
                i.memory_base(),
                i.memory_index(),
                i.memory_index_scale(),
                i.memory_displacement32() as u64,
            ) {
                V::Frame(a, o) => Esp::Known(a, o),
                _ => Esp::Unknown,
            },
            Mnemonic::Mov if dst_esp => match reg_op(i, 1).map(|g| st.get(g)) {
                Some(V::Frame(a, o)) => Esp::Known(a, o),
                _ => Esp::Unknown,
            },
            Mnemonic::Leave => {
                let v = st.r[EBP];
                match v {
                    V::Frame(a, o) => {
                        let at = Esp::Known(a, o);
                        let m1 = shift_mask(m0, old, at);
                        popped = m1 == ALL || m1 & 1 != 0;
                        amask = Some(shift_mask(m1, at, shift(at, 4)));
                        st.r[EBP] = if popped { V::Maybe } else { V::Top };
                        shift(at, 4)
                    }
                    _ => {
                        st.r[EBP] = if m0 != 0 { V::Maybe } else { V::Top };
                        Esp::Unknown
                    }
                }
            }
            Mnemonic::Enter
            | Mnemonic::Pushad
            | Mnemonic::Pusha
            | Mnemonic::Popad
            | Mnemonic::Popa => {
                return Err(Halt::Bail(Bail::DynamicStack));
            }
            Mnemonic::Xchg => return Err(Halt::Bail(Bail::DynamicStack)),
            _ => Esp::Unknown,
        };
        st.esp = new;
        st.pushed = pushed;
        let am = amask.unwrap_or_else(|| shift_mask(m0, old, new));
        let mut lo = l0;
        if m == Mnemonic::Push && taint_in {
            // A tainted register: where it may point; a copy of a tainted dword: anywhere.
            match reg_op(i, 0) {
                Some(g) if taint_reg => {
                    let v = if g == ESP {
                        match old {
                            Esp::Known(a, o) => V::Frame(a, o),
                            Esp::Unknown => V::Maybe,
                        }
                    } else {
                        st.r[g]
                    };
                    lo.note(v);
                }
                _ => lo = ArgLo::UNK,
            }
        }
        set_mask(st, am, lo);
        ctx.note_esp(new);
        if matches!(
            m,
            Mnemonic::Leave | Mnemonic::Push | Mnemonic::Pushfd | Mnemonic::Pushf
        ) {
            return Ok(Flow::Next);
        }
        if matches!(m, Mnemonic::Pop | Mnemonic::Popfd | Mnemonic::Popf) {
            let v = if popped { V::Maybe } else { V::Top };
            for &(g, sz, c) in &x.writes {
                set(st, g, sz, v, c);
            }
            return Ok(Flow::Next);
        }
        if x.writes.is_empty() {
            return Ok(Flow::Next);
        }
    }

    // GPR updates.
    let dst = reg_op(i, 0);
    let dsz = if i.op_count() > 0 && i.op0_kind() == OpKind::Register {
        i.op0_register().size()
    } else {
        0
    };
    match (m, dst) {
        (Mnemonic::Mov, Some(d)) if d != ESP => {
            let v = if let Some(s) = reg_op(i, 1) {
                st.get(s)
            } else if let Some(k) = imm(i, 1) {
                V::Const(k as u32)
            } else if win_read {
                V::Maybe
            } else {
                V::Top
            };
            set(st, d, dsz, v, false);
        }
        (Mnemonic::Lea, Some(d)) if d != ESP => {
            let v = if dsz == 4 {
                lea_value(
                    st,
                    i.memory_base(),
                    i.memory_index(),
                    i.memory_index_scale(),
                    i.memory_displacement32() as u64,
                )
            } else if taint_in
                || lea_value(
                    st,
                    i.memory_base(),
                    i.memory_index(),
                    i.memory_index_scale(),
                    0,
                )
                .tainted()
            {
                V::Maybe
            } else {
                V::Top
            };
            set(st, d, dsz, v, false);
        }
        (Mnemonic::Xor | Mnemonic::Sub, Some(d))
            if reg_op(i, 1) == Some(d) && i.op1_register() == i.op0_register() =>
        {
            set(st, d, dsz, V::Const(0), false);
        }
        // `/GS`: `cookie ^ esp` / `cookie ^ ebp` is not a pointer.
        (Mnemonic::Xor, Some(d))
            if dsz == 4
                && !st.r[d].tainted()
                && reg_op(i, 1).is_some_and(|s| {
                    s == ESP || (s == EBP && st.r[EBP] == V::Frame(Anc::Base, -4))
                }) =>
        {
            st.r[d] = V::Top;
        }
        (Mnemonic::Add | Mnemonic::Sub, Some(d)) if dsz == 4 && d != ESP => {
            let a = st.r[d];
            let b = if let Some(k) = imm(i, 1) {
                V::Const(k as u32)
            } else if let Some(s) = reg_op(i, 1) {
                st.get(s)
            } else if win_read {
                V::Maybe
            } else {
                V::Top
            };
            let add = m == Mnemonic::Add;
            let v = match (a, b) {
                (V::Frame(an, o), V::Const(c)) => {
                    let c = c as i32 as i64;
                    bounded(if add { o as i64 + c } else { o as i64 - c })
                        .map_or(V::Maybe, |x| V::Frame(an, x))
                }
                (V::Const(c), V::Frame(an, o)) if add => {
                    bounded(c as i32 as i64 + o as i64).map_or(V::Maybe, |x| V::Frame(an, x))
                }
                (V::Frame(an, o), V::Top) => V::Derived(an, o, o),
                (V::Top, V::Frame(an, o)) if add => V::Derived(an, o, o),
                (V::Derived(an, lo, hi), V::Const(_) | V::Top) => V::Derived(an, lo, hi),
                (V::Const(_) | V::Top, V::Derived(an, lo, hi)) if add => V::Derived(an, lo, hi),
                (V::Const(x1), V::Const(x2)) => V::Const(if add {
                    x1.wrapping_add(x2)
                } else {
                    x1.wrapping_sub(x2)
                }),
                (V::Frame(p, x1), V::Frame(q, x2)) if !add && p == q => {
                    V::Const(x1.wrapping_sub(x2) as u32)
                }
                (V::Frame(..) | V::Derived(..), V::Frame(..) | V::Derived(..)) if !add => V::Top,
                (a, b) if a.tainted() || b.tainted() => V::Maybe,
                _ => V::Top,
            };
            st.r[d] = v;
            for &(g, sz, c) in &x.writes {
                if g != d {
                    set(st, g, sz, V::Top, c);
                }
            }
        }
        (Mnemonic::Xchg, Some(d)) if reg_op(i, 1).is_some() && dsz == 4 => {
            let s = reg_op(i, 1).unwrap_or(d);
            if d == ESP || s == ESP {
                return Err(Halt::Bail(Bail::DynamicStack));
            }
            let (va, vb) = (st.r[d], st.r[s]);
            st.r[d] = vb;
            st.r[s] = va;
        }
        _ => {
            let is_str = i.is_string_instruction();
            let v = if taint_in { V::Maybe } else { V::Top };
            for &(g, sz, c) in &x.writes {
                let gv = if is_str && st.r[g].tainted() {
                    V::Maybe
                } else {
                    v
                };
                set(st, g, sz, gv, c);
            }
        }
    }
    Ok(Flow::Next)
}

fn shift(e: Esp, d: i64) -> Esp {
    match e {
        Esp::Known(a, o) => bounded(o as i64 + d).map_or(Esp::Unknown, |x| Esp::Known(a, x)),
        Esp::Unknown => Esp::Unknown,
    }
}

/// `arg_mask` (relative to `old`) re-based to `ESP` = `new`: dwords that
/// end up below `ESP` are dropped (dead, as after `add esp` cleanup).
fn shift_mask(mask: u64, old: Esp, new: Esp) -> u64 {
    match (old, new) {
        (Esp::Known(a, x), Esp::Known(b, y)) if a == b => shift_by(mask, Some(y as i64 - x as i64)),
        _ => shift_by(mask, None),
    }
}

/// `arg_mask` after `ESP += d` (`None`: unknown change).
fn shift_by(mask: u64, d: Option<i64>) -> u64 {
    if mask == 0 || mask == ALL {
        return mask;
    }
    match d {
        Some(d) if d % 4 == 0 => {
            let k = d / 4;
            if k >= 0 {
                if k >= 64 { 0 } else { mask >> k }
            } else if -k <= mask.leading_zeros() as i64 {
                mask << (-k) as u32
            } else {
                ALL
            }
        }
        _ => ALL,
    }
}

fn set_mask(st: &mut St, mask: u64, lo: ArgLo) {
    #[cfg(test)]
    if mask == ALL && st.arg_mask != ALL {
        use core::sync::atomic::Ordering::Relaxed;
        ALL_AT.store(HALT_PC.load(Relaxed), Relaxed);
    }
    st.arg_mask = mask;
    st.arg_lo = if mask == 0 { ArgLo::NONE } else { lo };
}

/// A read of `size` bytes at `a` may hit a tainted pushed dword.
fn hits_mask(st: &St, a: A, size: i32) -> bool {
    let m = st.arg_mask;
    match (a, st.esp) {
        (_, _) if m == 0 => false,
        (A::NotFrame, _) => false,
        (A::Exact(b, o), Esp::Known(e_a, e)) if m != ALL && b == e_a => (0..64).any(|k| {
            let s = e as i64 + 4 * k as i64;
            m & (1u64 << k) != 0 && (o as i64) < s + 4 && o as i64 + size.max(1) as i64 > s
        }),
        _ => true,
    }
}

/// Prove `v` points at or above `esp + top` (using exact same-anchor comparison
/// when both `v` and `esp` share `Anc::Al` or `Anc::Base`).
fn val_clean_above(ctx: &Ctx<'_>, esp: Esp, top: i64, v: V) -> bool {
    let (va, x) = match v {
        V::Top | V::Const(_) => return true,
        V::Maybe => return false,
        V::Frame(a, o) | V::Derived(a, o, _) => (a, o as i64),
    };
    match (esp, va) {
        (Esp::Unknown, _) => false,
        (Esp::Known(Anc::Base, e), Anc::Base) | (Esp::Known(Anc::Al, e), Anc::Al) => {
            x >= e as i64 + top
        }
        (Esp::Known(Anc::Al, e), Anc::Base) => {
            // `A <= entry + o`, so `A + e + top <= entry + o + e + top <= entry + x`.
            ctx.align
                .is_some_and(|(o, _)| x >= o as i64 + e as i64 + top)
        }
        (Esp::Known(Anc::Base, e), Anc::Al) => {
            // `A >= entry + o - (n - 1)`, so `A + x >= entry + o + x - (n - 1)`.
            ctx.align
                .is_some_and(|(o, n)| o as i64 + x - (n as i64 - 1) >= e as i64 + top)
        }
    }
}

/// Prove every pushed/spilled pointer tracked in `lo` points at or above `esp + top`.
fn arg_lo_clean_above(ctx: &Ctx<'_>, esp: Esp, top: i64, lo: ArgLo) -> bool {
    if lo.unk {
        return false;
    }
    if lo.base != i32::MAX && !val_clean_above(ctx, esp, top, V::Frame(Anc::Base, lo.base)) {
        return false;
    }
    if lo.al != i32::MAX && !val_clean_above(ctx, esp, top, V::Frame(Anc::Al, lo.al)) {
        return false;
    }
    true
}

/// Nocapture summary of local callee `t` for the frame pointers `st`
/// passes in registers and pushed arguments.
fn local_nocap(ctx: &mut Ctx<'_>, st: &St, t: u32) -> Option<NoCap> {
    let mut regs = 0u8;
    let mut dirty_regs = 0u8;
    let top = 4 * (64 - st.arg_mask.leading_zeros()) as i64;
    let clean_stack = if st.arg_mask == 0 {
        true
    } else if st.arg_mask == ALL {
        false
    } else {
        arg_lo_clean_above(ctx, st.esp, top, st.arg_lo)
    };
    for g in 0..8 {
        if g != ESP && st.r[g].tainted() {
            regs |= 1 << g;
            // `EBP` sits at the top of the frame (`Base - 4`), so negative
            // `[ebp - k]` accesses reach down into own-frame spills in `arg_mask`.
            if st.arg_mask != 0
                && (g == EBP || st.arg_mask == ALL || !val_clean_above(ctx, st.esp, top, st.r[g]))
            {
                dirty_regs |= 1 << g;
            }
        }
    }
    let fp_ebp = st.r[EBP] == V::Frame(Anc::Base, -4);
    #[cfg(test)]
    {
        use core::sync::atomic::Ordering::Relaxed;
        let why = if clean_stack && dirty_regs == 0 {
            0
        } else if st.arg_mask == ALL {
            1
        } else if !clean_stack && st.arg_lo.unk {
            2
        } else if ctx.esp_ub(st.esp).is_none() {
            3
        } else {
            4
        };
        NC_WHY.store(why, Relaxed);
    }
    ctx.nocap(
        NcKey {
            t,
            regs,
            dirty_regs,
            stack: st.arg_mask,
            clean_stack,
            fp_ebp,
        },
        0,
    )
}

/// `jmp/jcc` leaving the function (a tail call): to a known entry other
/// than this function's own, or outside `[entry, entry + MAX_FN_BYTES)`.
fn is_tail(ctx: &Ctx<'_>, i: &Instruction) -> bool {
    match ctx.rva(i.near_branch_target()) {
        Some(t) => {
            t < ctx.entry
                || t - ctx.entry >= MAX_FN_BYTES
                || !ctx.ix.in_exec(t)
                || (t != ctx.entry && ctx.is_external_entry(t))
        }
        None => true,
    }
}

fn import_thunk_jump(ctx: &Ctx<'_>, i: &Instruction) -> bool {
    i.op0_kind() == OpKind::Memory
        && i.memory_base() == Register::None
        && i.memory_index() == Register::None
        && ctx.ix.import(i.memory_displacement32()) != Import::Other
}

/// A resolved bounded jump table `jmp dword ptr [r*4 + T]`.
#[derive(Clone, Debug)]
struct Switch {
    /// The `jmp`.
    pc: u32,
    /// Every table entry (validated: inside `[entry, entry + MAX_FN_BYTES)`, not another entry).
    targets: Vec<u32>,
    /// Data read by the dispatch: the main table and an optional byte index table.
    tables: Vec<(u32, u32)>,
    /// Instructions after the bound check up to the `jmp`: none may be a
    /// branch target, so every path to the `jmp` passes the bound.
    path: Vec<u32>,
    /// `disp32` operands of the dispatch (`jmp` table, `movzx` index table) as RVAs.
    disps: Vec<u32>,
}

/// Bound of `reg` (unsigned, inclusive) at the start of the instruction at
/// `cur`, from a backward walk over straight-line predecessors:
/// `and reg, K`; `cmp reg, K` + `ja`/`jae` falling through; `movzx r32, r8/r16`;
/// `movzx r32, byte [x + IDX]` with `x` bounded (a read-only index table).
fn sw_bound(
    ctx: &Ctx<'_>,
    ins: &[Ins],
    at: &BTreeMap<u32, u32>,
    reg: Register,
    mut cur: u32,
    sw: &mut Switch,
    depth: u32,
) -> Option<u32> {
    let r = gpr(reg)?;
    let rsz = reg.size();
    let mask = match rsz {
        1 => 0xffu64,
        2 => 0xffffu64,
        4 => 0xffff_ffffu64,
        _ => return None,
    };
    for _ in 0..16 {
        let (&p, &k) = at.range(..cur).next_back()?;
        let x = &ins[k as usize];
        let y = &x.i;
        if p + y.len() as u32 != cur
            || !matches!(
                y.flow_control(),
                FlowControl::Next | FlowControl::ConditionalBranch
            )
        {
            return None;
        }
        let exact_reg = |n: u32| y.op_kind(n) == OpKind::Register && y.op_register(n) == reg;
        match y.mnemonic() {
            Mnemonic::And if exact_reg(0) => {
                let k = (imm(y, 1)? as u64) & mask;
                return (k < MAX_SWITCH as u64).then_some(k as u32);
            }
            Mnemonic::Ja | Mnemonic::Jae => {
                // `cmp reg, K` right before: the fallthrough (our path) has reg <= K (reg < K).
                if let Some((&q, &kk)) = at.range(..p).next_back() {
                    let c = &ins[kk as usize].i;
                    if q + c.len() as u32 == p
                        && c.mnemonic() == Mnemonic::Cmp
                        && c.op0_kind() == OpKind::Register
                        && c.op0_register() == reg
                        && let Some(kv) = imm(c, 1)
                    {
                        let kv = (kv as u64) & mask;
                        let b = if y.mnemonic() == Mnemonic::Ja {
                            kv
                        } else {
                            kv.checked_sub(1)?
                        };
                        sw.path.push(p);
                        return (b < MAX_SWITCH as u64).then_some(b as u32);
                    }
                }
            }
            Mnemonic::Mov if exact_reg(0) && y.op1_kind() == OpKind::Register && depth < 4 => {
                let src = y.op1_register();
                if gpr(src).is_some() && src.size() == rsz {
                    sw.path.push(p);
                    return sw_bound(ctx, ins, at, src, p, sw, depth + 1);
                }
            }
            Mnemonic::Movzx if rsz == 4 && exact_reg(0) && depth == 0 => {
                if y.op1_kind() == OpKind::Register {
                    let src = y.op1_register();
                    if gpr(src).is_some() && src.size() < 4 {
                        sw.path.push(p);
                        return sw_bound(ctx, ins, at, src, p, sw, depth + 1);
                    }
                } else if y.op1_kind() == OpKind::Memory && y.memory_size().size() == 1 {
                    let (mb, mi) = (y.memory_base(), y.memory_index());
                    let xr = match (mb, mi) {
                        (b, Register::None) if gpr(b).is_some() && b.size() == 4 => b,
                        (Register::None, x)
                            if gpr(x).is_some() && x.size() == 4 && y.memory_index_scale() == 1 =>
                        {
                            x
                        }
                        _ => return None,
                    };
                    if matches!(y.memory_segment(), Register::FS | Register::GS)
                        || y.memory_displ_size() != 4
                    {
                        return None;
                    }
                    sw.path.push(p);
                    let kx = sw_bound(ctx, ins, at, xr, p, sw, depth + 1)?;
                    let tab = ctx.rva(y.memory_displacement32() as u64)?;
                    if !ctx.ix.in_ro(tab, kx + 1) {
                        return None;
                    }
                    let bytes = ctx.img.get(tab as usize..(tab + kx + 1) as usize)?;
                    sw.tables.push((tab, tab + kx + 1));
                    sw.disps.push(tab);
                    return bytes.iter().max().map(|&m| m as u32);
                }
            }
            _ => {}
        }
        if x.writes.iter().any(|w| w.0 == r) || (r == ESP && x.writes_esp) {
            return None;
        }
        sw.path.push(p);
        cur = p;
    }
    None
}

/// Resolve `jmp dword ptr [r*4 + T]` at `pc` (MSVC / clang switch): bounded
/// index, table in a read-only section, every entry a valid in-function target.
fn resolve_switch(
    ctx: &Ctx<'_>,
    ins: &[Ins],
    at: &BTreeMap<u32, u32>,
    pc: u32,
    i: &Instruction,
) -> Option<Switch> {
    if i.op0_kind() != OpKind::Memory
        || i.memory_base() != Register::None
        || i.memory_index_scale() != 4
        || i.memory_size().size() != 4
        || i.memory_displ_size() != 4
        || matches!(i.memory_segment(), Register::FS | Register::GS)
        || i.memory_index().size() != 4
    {
        return None;
    }
    let reg = i.memory_index();
    let _ = gpr(reg)?;
    let mut sw = Switch {
        pc,
        targets: Vec::new(),
        tables: Vec::new(),
        path: vec![pc],
        disps: Vec::new(),
    };
    let k = sw_bound(ctx, ins, at, reg, pc, &mut sw, 0)?;
    let tab = ctx.rva(i.memory_displacement32() as u64)?;
    let len = (k + 1).checked_mul(4)?;
    if !ctx.ix.in_ro(tab, len) {
        return None;
    }
    for e in 0..=k {
        let t = ctx.rva(rd32(ctx.img, (tab + 4 * e) as usize)? as u64)?;
        if !ctx.ix.in_exec(t)
            || t < ctx.entry
            || t - ctx.entry >= MAX_FN_BYTES
            || (t != ctx.entry
                && (ctx.ix.anch.binary_search(&t).is_ok() || ctx.ix.has_call_rel32(t)))
        {
            return None;
        }
        sw.targets.push(t);
    }
    sw.targets.sort_unstable();
    sw.targets.dedup();
    sw.tables.push((tab, tab + len));
    sw.disps.push(tab);
    Some(sw)
}

/// Padding between functions or blocks.
fn is_pad(i: &Instruction) -> bool {
    match i.mnemonic() {
        Mnemonic::Nop | Mnemonic::Int3 => true,
        Mnemonic::Lea => {
            i.op0_kind() == OpKind::Register
                && i.memory_base() != Register::None
                && gpr(i.memory_base()) == gpr(i.op0_register())
                && i.op0_register().size() == 4
                && i.memory_index() == Register::None
                && i.memory_displacement32() == 0
        }
        Mnemonic::Mov | Mnemonic::Xchg => {
            i.op_count() == 2
                && i.op0_kind() == OpKind::Register
                && i.op1_kind() == OpKind::Register
                && i.op0_register() == i.op1_register()
                && i.op0_register().size() == 4
        }
        _ => false,
    }
}

/// One analysed function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnResult {
    pub status: Status,
    /// `[entry, end)` RVAs (end = entry + 1 if decoding failed early).
    pub entry: u32,
    pub end: u32,
    pub insts: u32,
    pub stack_insts: u32,
    /// Proven `PROOF_FRAME_SLOT` instruction RVAs (sorted).
    pub exact: Vec<u32>,
    /// Proven `PROOF_FRAME_DERIVED` instruction RVAs (sorted).
    pub derived: Vec<u32>,
    /// Direct call targets (RVAs) decoded from real code: new verified anchors.
    pub calls: Vec<u32>,
    /// Whether the queried pc is a decoded instruction start.
    pub has_pc: bool,
}

impl FnResult {
    /// One `[pc, pc + 1)` range per proven instruction start: a decoding of
    /// the same bytes from any other offset is never relaxed.
    pub fn ranges(&self, base: u64) -> (Vec<AddrRange>, Vec<AddrRange>) {
        let r = |v: &[u32]| {
            v.iter()
                .map(|&p| AddrRange::new(base + p as u64, base + p as u64 + 1))
                .collect()
        };
        (r(&self.exact), r(&self.derived))
    }
}

/// Analyse the function anchored at `entry` (an RVA the caller verified:
/// see [`Index::roots`] and [`FnResult::calls`]).
pub fn analyze_fn(
    ix: &Index,
    img: &[u8],
    entry: u32,
    want_pc: Option<u32>,
    cfg: &Config,
) -> Box<FnResult> {
    let mut rep = Box::new(FnResult {
        status: Status::Private,
        entry,
        end: entry.saturating_add(1),
        insts: 0,
        stack_insts: 0,
        exact: Vec::new(),
        derived: Vec::new(),
        calls: Vec::new(),
        has_pc: false,
    });
    let fail = |mut rep: Box<FnResult>, s: Status| {
        rep.status = s;
        rep.exact.clear();
        rep.derived.clear();
        rep
    };
    if !ix.in_exec(entry) || img.len() < ix.size_of_image as usize {
        return fail(rep, Status::Bailed(Bail::Decode));
    }
    let mut ctx = Ctx::new(ix, img, entry);
    ctx.temporal = cfg.temporal;

    // Phase 1: recursive descent.
    let mut fac = InstructionInfoFactory::new();
    let mut ins: Vec<Ins> = Vec::new();
    let mut at: BTreeMap<u32, u32> = BTreeMap::new();
    let mut leaders: Vec<u32> = vec![entry];
    let mut work: Vec<u32> = vec![entry];
    let mut calls: Vec<u32> = Vec::new();
    // Edges the analysis does not follow (tail jumps, noreturn fallthrough):
    // their targets must stay outside the function.
    let mut cut: Vec<u32> = Vec::new();
    // Direct branch and switch targets inside the function.
    let mut tgt: Vec<u32> = Vec::new();
    let mut sws: Vec<Switch> = Vec::new();
    while let Some(start) = work.pop() {
        let mut pc = start;
        loop {
            if at.contains_key(&pc) {
                leaders.push(pc);
                break;
            }
            if pc < entry || pc - entry >= MAX_FN_BYTES {
                return fail(rep, Status::Bailed(Bail::TooBig));
            }
            let Some(i) = ctx.decode(pc) else {
                return fail(rep, Status::Bailed(Bail::Decode));
            };
            if ins.len() >= cfg.max_insts {
                return fail(rep, Status::Bailed(Bail::TooBig));
            }
            let x = prepare(i, &mut fac);
            rep.stack_insts += u32::from(x.stack);
            at.insert(pc, ins.len() as u32);
            ins.push(x);
            let next = pc + i.len() as u32;
            match i.flow_control() {
                FlowControl::Next | FlowControl::Interrupt | FlowControl::Exception => {
                    if matches!(
                        i.mnemonic(),
                        Mnemonic::Int3
                            | Mnemonic::Int1
                            | Mnemonic::Ud0
                            | Mnemonic::Ud1
                            | Mnemonic::Ud2
                            | Mnemonic::Hlt
                    ) || (i.mnemonic() == Mnemonic::Int && i.immediate8() == 0x29)
                    {
                        break;
                    }
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    if i.op0_kind() == OpKind::NearBranch32
                        && let Some(t) = ctx.rva(i.near_branch_target())
                        && ix.in_exec(t)
                        && t != next
                    {
                        calls.push(t);
                    }
                    // A known entry right after the call: the call is noreturn.
                    if ctx.is_external_entry(next) {
                        cut.push(next);
                        break;
                    }
                }
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                    let t = ctx.rva(i.near_branch_target());
                    if is_tail(&ctx, &i) {
                        cut.extend(t);
                    } else if let Some(t) = t {
                        leaders.push(t);
                        work.push(t);
                        tgt.push(t);
                    }
                    if i.flow_control() == FlowControl::UnconditionalBranch {
                        break;
                    }
                    leaders.push(next);
                }
                FlowControl::IndirectBranch => {
                    if !import_thunk_jump(&ctx, &i)
                        && let Some(sw) = resolve_switch(&ctx, &ins, &at, pc, &i)
                    {
                        for &t in &sw.targets {
                            leaders.push(t);
                            work.push(t);
                            tgt.push(t);
                        }
                        // A case label in `.reloc` that an earlier branch cut
                        // before this switch was resolved is internal.
                        cut.retain(|c| sw.targets.binary_search(c).is_err());
                        ctx.switches.insert(sw.pc, sw.targets.clone());
                        sws.push(sw);
                    }
                    break;
                }
                FlowControl::Return | FlowControl::XbeginXabortXend => break,
            }
            pc = next;
        }
    }
    rep.insts = ins.len() as u32;
    let order: Vec<(u32, u32)> = at.iter().map(|(&p, &k)| (p, k)).collect();
    let end = order
        .last()
        .map_or(entry + 1, |&(p, k)| p + ins[k as usize].i.len() as u32);
    rep.end = end;
    rep.has_pc = want_pc.is_some_and(|p| at.contains_key(&p));
    calls.sort_unstable();
    calls.dedup();
    // Every path to a switch `jmp` passes its bound check.
    tgt.sort_unstable();
    tgt.dedup();
    if sws
        .iter()
        .any(|s| s.path.iter().any(|p| tgt.binary_search(p).is_ok()))
    {
        return fail(rep, Status::Bailed(Bail::IndirectJump));
    }
    let mut data: Vec<(u32, u32)> = sws.iter().flat_map(|s| s.tables.iter().copied()).collect();
    data.sort_unstable();
    data.dedup();
    let in_data = |s: u32| data.iter().any(|&(a, b)| s >= a && s < b);
    // Tables are data: no decoded instruction overlaps them.
    for &(a, b) in &data {
        if at
            .range(a.saturating_sub(15)..b)
            .any(|(&p, &k)| p + ins[k as usize].i.len() as u32 > a)
        {
            return fail(rep, Status::Bailed(Bail::Overlap));
        }
    }

    // Phase 2: contiguity, interior entries, handlers.
    for w in order.windows(2) {
        let pend = w[0].0 + ins[w[0].1 as usize].i.len() as u32;
        if pend > w[1].0 {
            return fail(rep, Status::Bailed(Bail::Overlap));
        }
        let mut p = pend;
        while p < w[1].0 {
            if let Some(&(_, b)) = data.iter().find(|&&(a, b)| p >= a && p < b) {
                p = b; // a resolved jump/index table
                continue;
            }
            match ctx.decode(p) {
                Some(g) if is_pad(&g) && p + g.len() as u32 <= w[1].0 => p += g.len() as u32,
                // MSVC `npad` >= 8: `jmp short` to the next instruction over padding.
                Some(g)
                    if g.mnemonic() == Mnemonic::Jmp
                        && g.len() == 2
                        && ctx.rva(g.near_branch_target()) == Some(w[1].0) =>
                {
                    p += 2
                }
                _ => return fail(rep, Status::Bailed(Bail::Gap)),
            }
        }
    }
    // From here on the decoded code is real: its direct call targets are anchors.
    rep.calls = calls;
    let inside = |t: u32| t > entry && t < end;
    let ours = |t: u32| t >= entry && t < end;
    let own_ins = |s: u32| {
        at.range(..=s)
            .next_back()
            .is_some_and(|(&p, &n)| p + ins[n as usize].i.len() as u32 > s)
    };
    let sw_tgt = |t: u32| sws.iter().any(|s| s.targets.binary_search(&t).is_ok());
    let tab_base = |t: u32| sws.iter().any(|s| s.disps.contains(&t));
    // Relocatable images: a relocation-only anchor inside the function is
    // fine when every relocation naming it is a resolved table entry (or our
    // own dispatch operand naming the table).
    let ext_ok = |t: u32| {
        if ix.fixed || sws.is_empty() || ix.anch.binary_search(&t).is_ok() {
            return false;
        }
        let k = ix.rel_src.partition_point(|r| r.0 < t);
        let mut sites = ix.rel_src[k..].iter().take_while(|r| r.0 == t).peekable();
        sites.peek().is_some()
            && sites.all(|&(_, s)| (sw_tgt(t) && in_data(s)) || (tab_base(t) && own_ins(s)))
    };
    let ext_inside = {
        let k = ix.ext.partition_point(|&t| t <= entry);
        ix.ext[k..]
            .iter()
            .take_while(|&&t| t < end)
            .any(|&t| !ext_ok(t))
    };
    if ext_inside || rep.calls.iter().any(|&t| inside(t)) || cut.iter().any(|&t| inside(t)) {
        return fail(rep, Status::Bailed(Bail::InteriorEntry));
    }
    // A table used by other code would make its entries interior entries:
    // every known reference to a table must be our own dispatch operand.
    let mut desc: Descents = Vec::new();
    for &(a, b) in &data {
        if ix.fixed && !ix.in_exec(a) {
            // Table in a read-only non-exec section (e.g. `.rdata`) of a fixed-base image.
            let lo_va = (ix.base as u32).wrapping_add(a);
            let span = b - a;
            for (ra, rb) in ix.scan_ranges {
                let Some(bytes) = img.get(ra as usize..rb as usize) else {
                    continue;
                };
                for (k, w) in bytes.windows(4).enumerate() {
                    if u32::from_le_bytes([w[0], w[1], w[2], w[3]]).wrapping_sub(lo_va) < span {
                        let s = ra + k as u32;
                        let own_code = at
                            .range(..=s.saturating_add(3))
                            .next_back()
                            .is_some_and(|(&p, &n)| p + ins[n as usize].i.len() as u32 > s);
                        let other_code = (s < entry || s >= end)
                            && ix.in_exec(s)
                            && ((!s.is_multiple_of(4) && !any_field_at(&ctx, s))
                                || code_not_ptr(&ctx, s, &mut desc));
                        if !own_code && !other_code && !in_data(s) {
                            return fail(rep, Status::Bailed(Bail::InteriorEntry));
                        }
                    }
                }
            }
        } else {
            let refs: &[(u32, u32)] = if ix.fixed {
                &ix.ptrs
            } else if ix.in_exec(a) {
                &ix.rel_src
            } else {
                &ix.ro_rel_src
            };
            let k = refs.partition_point(|r| r.0 < a);
            if refs[k..]
                .iter()
                .take_while(|r| r.0 < b)
                .any(|&(_, s)| !own_ins(s) && !in_data(s))
            {
                return fail(rep, Status::Bailed(Bail::InteriorEntry));
            }
        }
    }
    {
        // Fixed-base images: a byte-scan hit whose opcode byte lies in another
        // function's decoded code, under an instruction that is not that
        // branch, is not a branch. Relocatable images: an opcode byte never
        // lies inside a loader-patched HIGHLOW relocation `[q, q+4)`.
        let k = ix.rel32.partition_point(|h| h.0 <= entry);
        if ix.rel32[k..].iter().take_while(|h| h.0 < end).any(|h| {
            let s = h.1 & !CALL_BIT;
            let in_rel = !ix.fixed
                && (ix.in_reloc(s)
                    || (img.get(s as usize) == Some(&0x0f) && ix.in_reloc(s.saturating_add(1))));
            !ours(s)
                && !in_data(s)
                && !in_rel
                && !(ix.fixed && ix.in_exec(s) && code_not_branch(&ctx, s, h.0, &mut desc))
        }) {
            return fail(rep, Status::Bailed(Bail::InteriorEntry));
        }
    }
    if rel8_into(&ctx, entry, end, &data)
        || (ix.fixed && fixed_interior(&ctx, &ins, &at, entry, end, &data, &mut desc))
    {
        return fail(rep, Status::Bailed(Bail::InteriorEntry));
    }
    if ix.eh.iter().any(|&(a, b)| a < end && b > entry) {
        return fail(rep, Status::Escaped(Escape::Handler));
    }

    // Phase 3: blocks.
    leaders.sort_unstable();
    leaders.dedup();
    let is_leader = |pc: u32| leaders.binary_search(&pc).is_ok();
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut s = 0usize;
    for k in 0..order.len() {
        let x = &ins[order[k].1 as usize].i;
        let ends = k + 1 == order.len()
            || is_leader(order[k + 1].0)
            || x.next_ip() != ctx.ix.base + order[k + 1].0 as u64
            || x.flow_control() != FlowControl::Next;
        if ends {
            blocks.push((s, k + 1));
            s = k + 1;
        }
    }
    let mut block_of: BTreeMap<u32, usize> = BTreeMap::new();
    for (b, &(s, _)) in blocks.iter().enumerate() {
        block_of.insert(order[s].0, b);
    }

    // Phase 4: forward fixpoint.
    let nb = blocks.len();
    let mut states: Vec<Option<Box<St>>> = vec![None; nb];
    let Some(&b0) = block_of.get(&entry) else {
        return fail(rep, Status::Bailed(Bail::Decode));
    };
    states[b0] = Some(Box::new(St::ENTRY));
    let mut work: Vec<usize> = vec![b0];
    let mut iters = 0usize;
    let mut cur: Box<St> = Box::new(St::ENTRY);
    while let Some(b) = work.pop() {
        iters += 1;
        if iters > nb * 64 + 1024 {
            return fail(rep, Status::Bailed(Bail::TooBig));
        }
        let Some(src) = states[b].as_deref() else {
            continue;
        };
        *cur = *src;
        let succ = match run_block(&mut ctx, &ins, &order, &blocks, &mut cur, b, None) {
            Ok(s) => s,
            Err(Halt::Bail(x)) => return fail(rep, Status::Bailed(x)),
            Err(Halt::Escape(x)) => return fail(rep, Status::Escaped(x)),
        };
        for (t, edge) in succ {
            let Some(&tb) = block_of.get(&t) else {
                return fail(rep, Status::Bailed(Bail::Decode));
            };
            match states[tb].as_deref_mut() {
                None => {
                    states[tb] = Some(Box::new(edge));
                    work.push(tb);
                }
                Some(o) => {
                    if o.merge(&edge) {
                        work.push(tb);
                    }
                }
            }
        }
    }

    // Phase 5: classify every reachable instruction.
    let mut exact = Vec::new();
    let mut derived = Vec::new();
    let mut pre_states: Vec<(u32, St, St)> = Vec::new();
    for (b, s0) in states.iter().enumerate() {
        let Some(src) = s0.as_deref() else { continue };
        *cur = *src;
        let mut visit = |pc: u32, pre: &St, post: &St| pre_states.push((pc, *pre, *post));
        if run_block(
            &mut ctx,
            &ins,
            &order,
            &blocks,
            &mut cur,
            b,
            Some(&mut visit),
        )
        .is_err()
        {
            return fail(rep, Status::Bailed(Bail::Unsupported));
        }
    }
    for (pc, pre, post) in &pre_states {
        let x = &ins[at[pc] as usize];
        let i = &x.i;
        let excluded = pre.esc
            || post.esc
            || x.mem.is_empty()
            || i.flow_control() != FlowControl::Next
            || i.has_lock_prefix()
            || i.is_string_instruction()
            || x.seg_write
            || matches!(
                i.mnemonic(),
                Mnemonic::Xchg
                    | Mnemonic::Cmpxchg
                    | Mnemonic::Cmpxchg8b
                    | Mnemonic::Xadd
                    | Mnemonic::Enter
                    | Mnemonic::Maskmovq
                    | Mnemonic::Maskmovdqu
                    | Mnemonic::Pushad
                    | Mnemonic::Popad
                    | Mnemonic::Pusha
                    | Mnemonic::Popa
            )
            || (i.mnemonic() == Mnemonic::Pop && i.op0_kind() != OpKind::Register)
            || (matches!(
                i.mnemonic(),
                Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
            ) && i.op1_kind() == OpKind::Register);
        if excluded {
            continue;
        }
        let lower = match (ctx.esp_ub(pre.esp), ctx.esp_ub(post.esp)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            _ => None,
        };
        let mut kind_derived = false;
        let mut ok = true;
        for mm in &x.mem {
            let size = mm.size as i64;
            if mm.vsib || size == 0 || matches!(mm.seg, Register::FS | Register::GS) {
                ok = false;
                break;
            }
            match addr(pre, mm.seg, mm.base, mm.index, mm.scale, mm.disp) {
                A::Exact(a, off) => {
                    let (s, e) = (off as i64, off as i64 + size);
                    let same = |st: &St| matches!(st.esp, Esp::Known(b, _) if b == a);
                    let in_frame = if same(pre) && same(post) {
                        let (Esp::Known(_, p), Esp::Known(_, q)) = (pre.esp, post.esp) else {
                            unreachable!()
                        };
                        s >= (p.min(q)) as i64 && e <= 0
                    } else {
                        match (lower, ctx.base_iv(a, s, e)) {
                            (Some(l), Some((bl, bh))) => bl >= l && bh <= 0,
                            _ => false,
                        }
                    };
                    if !in_frame || ctx.excluded(a, s, e) {
                        ok = false;
                        break;
                    }
                }
                A::Must(a, lo, hi) => {
                    if !cfg.derived
                        || (lo as i64) < ctx.frame_lo(a)
                        || hi >= 0
                        || ctx.align.is_none() && a == Anc::Al
                        || ctx.excluded(a, lo as i64, hi as i64 + 1)
                    {
                        ok = false;
                        break;
                    }
                    kind_derived = true;
                }
                A::Maybe | A::NotFrame => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if kind_derived {
                derived.push(*pc);
            } else {
                exact.push(*pc);
            }
        }
    }
    if let Some(e) = ctx.escaped {
        rep.status = Status::Escaped(e);
    }
    exact.sort_unstable();
    derived.sort_unstable();
    rep.exact = exact;
    rep.derived = derived;
    rep
}

type Visit<'v> = Option<&'v mut dyn FnMut(u32, &St, &St)>;

/// Tests: the last instruction `step` ran (the escape/bail site).
#[cfg(test)]
static ALL_AT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static NC_WHY: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static NC_FAIL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static NC_AT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
static HALT_PC: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

fn run_block(
    ctx: &mut Ctx<'_>,
    ins: &[Ins],
    order: &[(u32, u32)],
    blocks: &[(usize, usize)],
    st: &mut St,
    b: usize,
    mut visit: Visit<'_>,
) -> Result<Vec<(u32, St)>, Halt> {
    let (s, e) = blocks[b];
    let mut succ = Vec::new();
    for (k, &(pc, idx)) in order.iter().enumerate().take(e).skip(s) {
        let x = &ins[idx as usize];
        let pre = *st;
        #[cfg(test)]
        HALT_PC.store(pc, core::sync::atomic::Ordering::Relaxed);
        let flow = step(ctx, st, x, pc)?;
        if let Some(v) = visit.as_mut() {
            v(pc, &pre, st);
        }
        if k + 1 == e {
            let i = &x.i;
            let next = pc + i.len() as u32;
            match flow {
                Flow::Stop => {}
                Flow::Next => match i.flow_control() {
                    FlowControl::ConditionalBranch => {
                        if !is_tail(ctx, i)
                            && let Some(t) = ctx.rva(i.near_branch_target())
                        {
                            succ.push((t, *st));
                        }
                        succ.push((next, *st));
                    }
                    FlowControl::UnconditionalBranch => {
                        if !is_tail(ctx, i)
                            && let Some(t) = ctx.rva(i.near_branch_target())
                        {
                            succ.push((t, *st));
                        }
                    }
                    FlowControl::IndirectBranch => {
                        if let Some(ts) = ctx.switches.get(&pc) {
                            for &t in ts {
                                succ.push((t, *st));
                            }
                        }
                    }
                    FlowControl::Call | FlowControl::IndirectCall
                        if ctx.is_external_entry(next) => {}
                    _ => succ.push((next, *st)),
                },
            }
        }
    }
    Ok(succ)
}

/// Fixed-base images: an absolute pointer into `(entry, end)`. A scan hit
/// whose window overlaps one of the function's own decoded instructions is
/// not data (those bytes execute), so the function's own `imm32`/`disp32`
/// operands are checked by value instead. A hit inside another function's
/// code is dropped the same way when a recursive descent from a nearby root
/// decodes an instruction over the window and none of the instructions over
/// it has a 4-byte immediate or displacement starting exactly at the window
/// ([`code_not_ptr`]); every other hit counts.
fn fixed_interior(
    ctx: &Ctx<'_>,
    ins: &[Ins],
    at: &BTreeMap<u32, u32>,
    entry: u32,
    end: u32,
    data: &[(u32, u32)],
    cache: &mut Descents,
) -> bool {
    let ix = ctx.ix;
    let base = ix.base as u32;
    let inside = |v: u32| {
        let t = v.wrapping_sub(base);
        t > entry && t < end && !data.iter().any(|&(a, _)| a == t)
    };
    let own = ins.iter().any(|x| {
        let i = &x.i;
        (0..i.op_count()).any(|n| match i.op_kind(n) {
            OpKind::Immediate32 => inside(i.immediate32()),
            OpKind::Memory => i.memory_displ_size() == 4 && inside(i.memory_displacement32()),
            _ => false,
        })
    });
    if own {
        return true;
    }
    let k = ix.ptrs.partition_point(|p| p.0 <= entry);
    ix.ptrs[k..]
        .iter()
        .take_while(|p| p.0 < end)
        .any(|&(_, s)| {
            let own_code = at
                .range(..=s.saturating_add(3))
                .next_back()
                .is_some_and(|(&p, &n)| p + ins[n as usize].i.len() as u32 > s);
            let other_code = (s < entry || s >= end)
                && ix.in_exec(s)
                && ((s % 4 != 0 && !any_field_at(ctx, s)) || code_not_ptr(ctx, s, cache));
            let table = data.iter().any(|&(a, b)| s >= a && s < b);
            !own_code && !other_code && !table
        })
}

/// Absolute-address operand field at `s` under any decoding: some
/// instruction starting in `[s - 15, s)` has a 4-byte immediate (not a
/// `rel32` branch) or displacement exactly at `s`. Independent of where
/// real instructions start.
fn any_field_at(ctx: &Ctx<'_>, s: u32) -> bool {
    (s.saturating_sub(15)..s).any(|p| {
        let Some(b) = ctx.read(p, 15) else {
            return false;
        };
        let mut d = Decoder::with_ip(32, b, ctx.ix.base + p as u64, DecoderOptions::NONE);
        let i = d.decode();
        !i.is_invalid() && abs_field(&d, &i, p, s)
    })
}

/// `i` (decoded at `p` by `d`) has a 4-byte absolute immediate or
/// displacement field starting at `s`.
fn abs_field(d: &Decoder<'_>, i: &Instruction, p: u32, s: u32) -> bool {
    let c = d.get_constant_offsets(i);
    let field = |off: usize, size: usize| size == 4 && p + off as u32 == s;
    // A `rel32` branch displacement is never an absolute address.
    let rel = matches!(i.op0_kind(), OpKind::NearBranch32);
    (field(c.immediate_offset(), c.immediate_size()) && !rel)
        || field(c.immediate_offset2(), c.immediate_size2())
        || field(c.displacement_offset(), c.displacement_size())
}

/// Resolved bounded RO switch inside a neighbour descent.
struct SwMapOut {
    targets: Vec<u32>,
    path: Vec<u32>,
    tables: Vec<(u32, u32)>,
}

/// Straight-line backward switch-bound check over a `seen: BTreeMap<u32, u8>` descent map.
fn sw_bound_map(
    ctx: &Ctx<'_>,
    seen: &BTreeMap<u32, u8>,
    fac: &mut InstructionInfoFactory,
    reg: Register,
    mut cur: u32,
    out: &mut SwMapOut,
    depth: u32,
) -> Option<u32> {
    let r = gpr(reg)?;
    let rsz = reg.size();
    let mask = match rsz {
        1 => 0xffu64,
        2 => 0xffffu64,
        4 => 0xffff_ffffu64,
        _ => return None,
    };
    for _ in 0..16 {
        let (&p, &len) = seen.range(..cur).next_back()?;
        if p + len as u32 != cur {
            return None;
        }
        let y = ctx.decode(p)?;
        if !matches!(
            y.flow_control(),
            FlowControl::Next | FlowControl::ConditionalBranch
        ) {
            return None;
        }
        let exact_reg = |n: u32| y.op_kind(n) == OpKind::Register && y.op_register(n) == reg;
        match y.mnemonic() {
            Mnemonic::And if exact_reg(0) => {
                let k = (imm(&y, 1)? as u64) & mask;
                return (k < MAX_SWITCH as u64).then_some(k as u32);
            }
            Mnemonic::Ja | Mnemonic::Jae => {
                if let Some((&q, &qlen)) = seen.range(..p).next_back()
                    && q + qlen as u32 == p
                    && let Some(c) = ctx.decode(q)
                    && c.mnemonic() == Mnemonic::Cmp
                    && c.op0_kind() == OpKind::Register
                    && c.op0_register() == reg
                    && let Some(kv) = imm(&c, 1)
                {
                    let kv = (kv as u64) & mask;
                    let b = if y.mnemonic() == Mnemonic::Ja {
                        kv
                    } else {
                        kv.checked_sub(1)?
                    };
                    out.path.push(p);
                    return (b < MAX_SWITCH as u64).then_some(b as u32);
                }
            }
            Mnemonic::Mov if exact_reg(0) && y.op1_kind() == OpKind::Register && depth < 4 => {
                let src = y.op1_register();
                if gpr(src).is_some() && src.size() == rsz {
                    out.path.push(p);
                    return sw_bound_map(ctx, seen, fac, src, p, out, depth + 1);
                }
            }
            Mnemonic::Movzx if rsz == 4 && exact_reg(0) && depth == 0 => {
                if y.op1_kind() == OpKind::Register {
                    let src = y.op1_register();
                    if gpr(src).is_some() && src.size() < 4 {
                        out.path.push(p);
                        return sw_bound_map(ctx, seen, fac, src, p, out, depth + 1);
                    }
                } else if y.op1_kind() == OpKind::Memory && y.memory_size().size() == 1 {
                    let xr = match (y.memory_base(), y.memory_index()) {
                        (b, Register::None) if gpr(b).is_some() && b.size() == 4 => b,
                        (Register::None, xi)
                            if gpr(xi).is_some()
                                && xi.size() == 4
                                && y.memory_index_scale() == 1 =>
                        {
                            xi
                        }
                        _ => return None,
                    };
                    if matches!(y.memory_segment(), Register::FS | Register::GS)
                        || y.memory_displ_size() != 4
                    {
                        return None;
                    }
                    out.path.push(p);
                    let kx = sw_bound_map(ctx, seen, fac, xr, p, out, depth + 1)?;
                    let tab = ctx.rva(y.memory_displacement32() as u64)?;
                    if !ctx.ix.in_ro(tab, kx + 1) {
                        return None;
                    }
                    let bytes = ctx.img.get(tab as usize..(tab + kx + 1) as usize)?;
                    out.tables.push((tab, tab + kx + 1));
                    return bytes.iter().max().map(|&m| m as u32);
                }
            }
            _ => {}
        }
        let writes_r = fac
            .info(&y)
            .used_registers()
            .iter()
            .any(|u| gpr(u.register()) == Some(r) && is_write(u.access()));
        if writes_r {
            return None;
        }
        out.path.push(p);
        cur = p;
    }
    None
}

/// Resolve a bounded RO switch `jmp dword ptr [r*4 + T]` inside a `descend` walk anchored at `r`.
fn resolve_switch_map(
    ctx: &Ctx<'_>,
    seen: &BTreeMap<u32, u8>,
    fac: &mut InstructionInfoFactory,
    r: u32,
    pc: u32,
    i: &Instruction,
) -> Option<SwMapOut> {
    if i.op0_kind() != OpKind::Memory
        || i.memory_base() != Register::None
        || i.memory_index_scale() != 4
        || i.memory_size().size() != 4
        || i.memory_displ_size() != 4
        || matches!(i.memory_segment(), Register::FS | Register::GS)
        || i.memory_index().size() != 4
    {
        return None;
    }
    let reg = i.memory_index();
    let _ = gpr(reg)?;
    let mut out = SwMapOut {
        targets: Vec::new(),
        path: vec![pc],
        tables: Vec::new(),
    };
    let k = sw_bound_map(ctx, seen, fac, reg, pc, &mut out, 0)?;
    let tab = ctx.rva(i.memory_displacement32() as u64)?;
    let len = (k + 1).checked_mul(4)?;
    if !ctx.ix.in_ro(tab, len) {
        return None;
    }
    out.targets.reserve((k + 1) as usize);
    for e in 0..=k {
        let t = ctx.rva(rd32(ctx.img, (tab + 4 * e) as usize)? as u64)?;
        if !ctx.ix.in_exec(t)
            || t < r
            || t - r >= MAX_FN_BYTES
            || (t != r && (ctx.ix.anch.binary_search(&t).is_ok() || ctx.ix.has_call_rel32(t)))
        {
            return None;
        }
        out.targets.push(t);
    }
    out.targets.sort_unstable();
    out.targets.dedup();
    out.tables.push((tab, tab + len));
    Some(out)
}

/// Recursive descent (direct branches + validated bounded RO switches,
/// ≤ `limit` instructions) from `r`: `(instruction start → length, switch tables)`.
fn descend_with_tables(
    ctx: &Ctx<'_>,
    r: u32,
    limit: usize,
) -> (BTreeMap<u32, u8>, Vec<(u32, u32)>) {
    let mut seen: BTreeMap<u32, u8> = BTreeMap::new();
    let mut work = vec![r];
    let mut tgts: BTreeSet<u32> = BTreeSet::new();
    let mut sw_paths: Vec<u32> = Vec::new();
    let mut tables: Vec<(u32, u32)> = Vec::new();
    let mut fac: Option<InstructionInfoFactory> = None;
    while let Some(mut pc) = work.pop() {
        loop {
            if seen.contains_key(&pc) || seen.len() >= limit || pc < r || pc - r >= MAX_FN_BYTES {
                break;
            }
            let Some(i) = ctx.decode(pc) else { break };
            seen.insert(pc, i.len() as u8);
            let next = pc + i.len() as u32;
            match i.flow_control() {
                FlowControl::Next => {}
                FlowControl::Call | FlowControl::IndirectCall => {
                    if ctx.ix.is_entry(next) {
                        break;
                    }
                }
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                    if let Some(t) = ctx.rva(i.near_branch_target())
                        && ctx.ix.in_exec(t)
                    {
                        tgts.insert(t);
                        work.push(t);
                    }
                    if i.flow_control() == FlowControl::UnconditionalBranch {
                        break;
                    }
                }
                FlowControl::IndirectBranch => {
                    if !import_thunk_jump(ctx, &i) {
                        let f = fac.get_or_insert_with(InstructionInfoFactory::new);
                        if let Some(sw) = resolve_switch_map(ctx, &seen, f, r, pc, &i) {
                            for t in sw.targets {
                                tgts.insert(t);
                                work.push(t);
                            }
                            sw_paths.extend(sw.path);
                            tables.extend(sw.tables);
                        }
                    }
                    break;
                }
                _ => break,
            }
            pc = next;
        }
    }
    if !sw_paths.is_empty()
        && (sw_paths.iter().any(|p| {
            tgts.contains(p)
                || ctx.ix.ext.binary_search(p).is_ok()
                || ctx.ix.roots.binary_search(p).is_ok()
                || ctx.ix.has_call_rel32(*p)
        }) || tables.iter().any(|&(a, b)| {
            seen.range(a.saturating_sub(15)..b)
                .any(|(&p, &l)| p + l as u32 > a)
        }))
    {
        return (BTreeMap::new(), Vec::new());
    }
    tables.sort_unstable();
    tables.dedup();
    (seen, tables)
}

/// Recursive descent (direct branches + validated bounded RO switches,
/// ≤ [`DESCENT`] instructions) from `r`: instruction start → length.
fn descend(ctx: &Ctx<'_>, r: u32) -> BTreeMap<u32, u8> {
    descend_with_tables(ctx, r, DESCENT).0
}

/// The bytes `[s, s + len)` (outside the analysed function) are executed
/// code that does not make `real` true: a descent from the nearest roots
/// `<= s` decodes instructions over them, and for every root whose descent
/// covers them those instructions do not overlap each other and none
/// satisfies `real` (e.g. "has an absolute `imm32` field at `s`" or "is a
/// branch to `t`"). Bytes reached from a real instruction start through
/// direct control flow execute, and code bytes are never also a pointer
/// table (the assumption that lets the analysed function's own body exempt
/// its bytes).
fn code_not<F>(ctx: &Ctx<'_>, s: u32, len: u32, cache: &mut Descents, real: F) -> bool
where
    F: Fn(&Decoder<'_>, &Instruction, u32) -> bool,
{
    let k = ctx.ix.roots.partition_point(|&r| r <= s);
    let mut covered = false;
    for &r in ctx.ix.roots[..k].iter().rev().take(2) {
        if s - r >= MAX_FN_BYTES {
            break;
        }
        let m = match cache.iter().position(|c| c.0 == r) {
            Some(n) => &cache[n].1,
            None => {
                if cache.len() >= 16 {
                    cache.remove(0);
                }
                cache.push((r, descend(ctx, r)));
                &cache[cache.len() - 1].1
            }
        };
        let over: Vec<(u32, u8)> = m
            .range(s.saturating_sub(15)..s.saturating_add(len))
            .map(|(&p, &l)| (p, l))
            .filter(|&(p, l)| p + l as u32 > s)
            .collect();
        if over.is_empty() {
            continue;
        }
        if over.windows(2).any(|w| w[0].0 + w[0].1 as u32 > w[1].0) {
            return false;
        }
        let hit = over.iter().any(|&(p, l)| {
            let Some(b) = ctx.read(p, l as usize) else {
                return true;
            };
            let mut d = Decoder::with_ip(32, b, ctx.ix.base + p as u64, DecoderOptions::NONE);
            let i = d.decode();
            i.is_invalid() || real(&d, &i, p)
        });
        if hit {
            return false;
        }
        covered = true;
    }
    covered
}

/// Per-analysis cache of neighbour descents: (root, instruction start → length).
type Descents = Vec<(u32, BTreeMap<u32, u8>)>;

/// [`code_not`] for a pointer-scan window: not an absolute operand field.
fn code_not_ptr(ctx: &Ctx<'_>, s: u32, cache: &mut Descents) -> bool {
    code_not(ctx, s, 4, cache, |d, i, p| abs_field(d, i, p, s))
}

/// [`code_not`] for a `rel32` byte-scan hit at `s`: the instruction over
/// the opcode byte is not a direct branch to `t`.
fn code_not_branch(ctx: &Ctx<'_>, s: u32, t: u32, cache: &mut Descents) -> bool {
    code_not(ctx, s, 1, cache, |_, i, _| {
        matches!(i.op0_kind(), OpKind::NearBranch32 | OpKind::NearBranch16)
            && ctx.rva(i.near_branch_target()) == Some(t)
    })
}

/// Any direct branch from just outside `[entry, end)` into `(entry, end)`
/// (`rel32` sources are in [`Index::rel32`]; this covers `rel8`):
/// a linear sweep from the nearest known instruction start before `entry`
/// that lands exactly on `entry` (roots first, then the section start, then
/// `call` targets), and a linear sweep from `end`. No such sweep: `true`.
fn rel8_into(ctx: &Ctx<'_>, entry: u32, end: u32, data: &[(u32, u32)]) -> bool {
    let hit = |i: &Instruction| {
        matches!(
            i.flow_control(),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch | FlowControl::Call
        ) && matches!(i.op0_kind(), OpKind::NearBranch32 | OpKind::NearBranch16)
            && ctx
                .rva(i.near_branch_target())
                .is_some_and(|t| t > entry && t < end)
    };
    let Some(&(sec, _)) = ctx.ix.exec.iter().find(|&&(a, b)| entry >= a && entry < b) else {
        return true;
    };
    if entry - sec > 0 {
        let lo = entry.saturating_sub(SWEEP).max(sec);
        let mut starts: Vec<u32> = Vec::with_capacity(8);
        let k = ctx.ix.roots.partition_point(|&r| r < entry);
        starts.extend(
            ctx.ix.roots[..k]
                .iter()
                .rev()
                .take_while(|&&r| r >= lo)
                .take(3),
        );
        if sec >= lo {
            starts.push(sec);
        }
        let k = ctx.ix.rel32.partition_point(|h| h.0 < entry);
        starts.extend(
            ctx.ix.rel32[..k]
                .iter()
                .rev()
                .take_while(|h| h.0 >= lo)
                .filter(|h| h.1 & CALL_BIT != 0)
                .map(|h| h.0)
                .take(3),
        );
        let mut synced = None;
        'starts: for &s0 in &starts {
            let mut p = s0;
            let mut any = false;
            while p < entry {
                let Some(i) = ctx.decode(p) else {
                    continue 'starts;
                };
                any |= hit(&i);
                p += i.len() as u32;
            }
            if p == entry {
                synced = Some(any);
                break;
            }
        }
        if synced.is_none() {
            // Fallback when the preceding function(s) contain inline switch tables
            // that desynchronize linear sweep: verify a closed descent (instructions
            // + validated switch tables + padding) from a root covering `[entry - REL8_WIN, entry)`.
            let win_lo = entry.saturating_sub(REL8_WIN).max(sec);
            let rk = ctx.ix.roots.partition_point(|&r| r <= win_lo);
            let fb_start = ctx.ix.roots[..rk]
                .last()
                .copied()
                .filter(|&r| r >= lo)
                .or_else(|| (sec >= lo && sec <= win_lo).then_some(sec));
            if let Some(s0) = fb_start {
                let mut cur = s0;
                let mut ok = false;
                'fb: for _ in 0..3 {
                    if cur == entry {
                        ok = true;
                        break;
                    }
                    let (seen, tables) = descend_with_tables(ctx, cur, 2048);
                    if seen.is_empty() {
                        break;
                    }
                    let mut p = cur;
                    for (&pc, &len) in &seen {
                        if pc >= entry || pc + len as u32 > entry || pc < p {
                            break 'fb;
                        }
                        while p < pc {
                            if let Some(&(_, b)) =
                                tables.iter().find(|&&(a, b)| p >= a && p < b && b <= pc)
                            {
                                p = b;
                                continue;
                            }
                            match ctx.decode(p) {
                                Some(g) if is_pad(&g) && p + g.len() as u32 <= pc => {
                                    p += g.len() as u32
                                }
                                Some(g)
                                    if g.mnemonic() == Mnemonic::Jmp
                                        && g.len() == 2
                                        && ctx.rva(g.near_branch_target()) == Some(pc) =>
                                {
                                    p += 2
                                }
                                _ => break 'fb,
                            }
                        }
                        let Some(i) = ctx.decode(pc) else {
                            break 'fb;
                        };
                        if hit(&i) {
                            break 'fb;
                        }
                        p = pc + len as u32;
                    }
                    let next_root = {
                        let k = ctx.ix.roots.partition_point(|&r| r < p);
                        ctx.ix.roots.get(k).copied().filter(|&r| r < entry)
                    };
                    let goal = next_root.unwrap_or(entry);
                    while p < goal {
                        if let Some(&(_, b)) =
                            tables.iter().find(|&&(a, b)| p >= a && p < b && b <= goal)
                        {
                            p = b;
                            continue;
                        }
                        match ctx.decode(p) {
                            Some(g) if is_pad(&g) && p + g.len() as u32 <= goal => {
                                p += g.len() as u32
                            }
                            Some(g)
                                if g.mnemonic() == Mnemonic::Jmp
                                    && g.len() == 2
                                    && ctx.rva(g.near_branch_target()) == Some(goal) =>
                            {
                                p += 2
                            }
                            _ => break 'fb,
                        }
                    }
                    if p != goal {
                        break 'fb;
                    }
                    cur = p;
                }
                if ok || cur == entry {
                    synced = Some(false);
                }
            }
        }
        match synced {
            Some(false) => {}
            _ => return true,
        }
    }
    // Resolved tables right after the function are data: sweep from past them.
    let mut p = end;
    loop {
        if let Some(&(_, b)) = data.iter().find(|&&(a, b)| p >= a && p < b) {
            p = b;
            continue;
        }
        match (
            data.iter().find(|&&(a, _)| a > p && a <= p + 16),
            ctx.decode(p),
        ) {
            (Some(&(a, _)), Some(i)) if is_pad(&i) && p + i.len() as u32 <= a => {
                p += i.len() as u32
            }
            _ => break,
        }
    }
    let stop = p.saturating_add(REL8_WIN);
    while p < stop && ctx.ix.in_exec(p) {
        let Some(i) = ctx.decode(p) else { break };
        if hit(&i) {
            return true;
        }
        p += i.len() as u32;
    }
    false
}

/// The function containing `pc`: tries the nearest anchors (`roots` plus
/// caller-supplied verified call targets), returns the first analysis that
/// decodes `pc` as an instruction start.
pub fn analyze_pc(
    ix: &Index,
    img: &[u8],
    pc_rva: u32,
    extra: &[u32],
    cfg: &Config,
) -> Option<Box<FnResult>> {
    let mut cands = Vec::with_capacity(8);
    ix.roots_le(pc_rva, &mut cands, 3);
    for &e in extra {
        if e <= pc_rva && pc_rva - e < MAX_FN_BYTES {
            cands.push(e);
        }
    }
    cands.sort_unstable_by(|a, b| b.cmp(a));
    cands.dedup();
    for &e in cands.iter().take(4) {
        let r = analyze_fn(ix, img, e, Some(pc_rva), cfg);
        if r.has_pc {
            return Some(r);
        }
    }
    None
}

/// Single-threaded lazy module (tests, census, in-process bench): index,
/// per-function cache and the growing verified-anchor set.
#[derive(Debug)]
pub struct Module {
    pub ix: Index,
    pub cfg: Config,
    pub verified: BTreeSet<u32>,
    cache: Vec<FnResult>,
    by_range: BTreeMap<u32, (u32, usize)>,
}

impl Module {
    pub fn new(ix: Index, cfg: Config) -> Module {
        Module {
            ix,
            cfg,
            verified: BTreeSet::new(),
            cache: Vec::new(),
            by_range: BTreeMap::new(),
        }
    }

    /// Verified anchors `<= rva` from the dynamic set (nearest first, up to `max`).
    pub fn verified_le(set: &BTreeSet<u32>, rva: u32, max: usize) -> Vec<u32> {
        set.range(..=rva).rev().take(max).copied().collect()
    }

    /// Hints for the function containing `pc` (VA).
    pub fn analyze_pc(&mut self, img: &[u8], pc: u64) -> Option<&FnResult> {
        let rva = u32::try_from(pc.checked_sub(self.ix.base)?).ok()?;
        if let Some((_, &(e, k))) = self.by_range.range(..=rva).next_back()
            && rva < e
        {
            return Some(&self.cache[k]);
        }
        let extra = Self::verified_le(&self.verified, rva, 3);
        let r = analyze_pc(&self.ix, img, rva, &extra, &self.cfg)?;
        self.verified.extend(r.calls.iter().copied());
        let k = self.cache.len();
        self.by_range.insert(r.entry, (r.end, k));
        self.cache.push(*r);
        Some(&self.cache[k])
    }

    pub fn cached(&self) -> &[FnResult] {
        &self.cache
    }
}

#[cfg(test)]
mod tests;
