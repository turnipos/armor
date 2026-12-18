//! The only two DLLs `libwow64armor.dll` imports (`raw-dylib`: no import
//! libraries, no CRT): `ntdll.dll` and `wow64.dll` (already loaded: it is
//! the one loading us).
#![allow(clippy::upper_case_acronyms)]

use crate::bridge::ExceptionRecord;
use crate::context::Wow64Context;
use crate::mem::MemExtendedParameter;
use core::ffi::c_void;

pub type NTSTATUS = i32;
pub type HANDLE = *mut c_void;
pub type PVOID = *mut c_void;

pub const STATUS_SUCCESS: NTSTATUS = 0;
#[cfg(feature = "proxy")]
pub const STATUS_ENTRYPOINT_NOT_FOUND: NTSTATUS = 0xC000_0139_u32 as i32;
pub const STATUS_NOT_IMPLEMENTED: NTSTATUS = 0xC000_0002_u32 as i32;

pub fn current_process() -> HANDLE {
    usize::MAX as HANDLE
}
/// `GetCurrentThread()`.
pub fn current_thread() -> HANDLE {
    (usize::MAX - 1) as HANDLE
}

#[repr(C)]
#[derive(Debug)]
pub struct UnicodeString {
    pub len: u16,
    pub max: u16,
    pub buf: *const u16,
}

#[repr(C)]
#[derive(Debug)]
pub struct AnsiString {
    pub len: u16,
    pub max: u16,
    pub buf: *const u8,
}

#[repr(C)]
#[derive(Debug)]
pub struct IoStatusBlock {
    pub status: usize,
    pub info: usize,
}

/// `MEMORY_BASIC_INFORMATION` (64-bit).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct MemoryBasicInformation {
    pub base: u64,
    pub allocation_base: u64,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub region_size: u64,
    pub state: u32,
    pub protect: u32,
    pub ty: u32,
}

/// `THREAD_BASIC_INFORMATION` (64-bit).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct ThreadBasicInformation {
    pub exit_status: i32,
    pub teb: u64,
    pub pid: u64,
    pub tid: u64,
    pub affinity: u64,
    pub priority: i32,
    pub base_priority: i32,
}

/// `EXCEPTION_POINTERS`.
#[repr(C)]
#[derive(Debug)]
pub struct ExceptionPointers {
    pub record: *mut ExceptionRecord,
    /// ARM64 `CONTEXT` of the faulting native code.
    pub context: *mut u8,
}

/// `ARM64_NT_CONTEXT.Pc`.
pub const ARM_PC: usize = 0x108;

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    pub fn NtWriteFile(
        h: HANDLE,
        ev: HANDLE,
        apc: PVOID,
        ctx: PVOID,
        iosb: *mut IoStatusBlock,
        buf: *const c_void,
        len: u32,
        off: *const i64,
        key: *const u32,
    ) -> NTSTATUS;
    pub fn RtlQueryEnvironmentVariable_U(
        env: PVOID,
        name: *const UnicodeString,
        value: *mut UnicodeString,
    ) -> NTSTATUS;
    #[cfg(feature = "proxy")]
    pub fn LdrLoadDll(
        path: *const u16,
        flags: *const u32,
        name: *const UnicodeString,
        base: *mut HANDLE,
    ) -> NTSTATUS;
    pub fn LdrGetDllHandle(
        path: *const u16,
        flags: u32,
        name: *const UnicodeString,
        base: *mut HANDLE,
    ) -> NTSTATUS;
    pub fn LdrGetProcedureAddress(
        module: HANDLE,
        name: *const AnsiString,
        ord: u32,
        addr: *mut PVOID,
    ) -> NTSTATUS;
    pub fn NtAllocateVirtualMemoryEx(
        p: HANDLE,
        addr: *mut PVOID,
        size: *mut usize,
        ty: u32,
        prot: u32,
        params: *mut MemExtendedParameter,
        count: u32,
    ) -> NTSTATUS;
    pub fn NtFreeVirtualMemory(p: HANDLE, addr: *mut PVOID, size: *mut usize, ty: u32) -> NTSTATUS;
    pub fn NtProtectVirtualMemory(
        p: HANDLE,
        addr: *mut PVOID,
        size: *mut usize,
        prot: u32,
        old: *mut u32,
    ) -> NTSTATUS;
    pub fn NtQueryVirtualMemory(
        p: HANDLE,
        addr: PVOID,
        class: u32,
        out: *mut c_void,
        len: usize,
        ret: *mut usize,
    ) -> NTSTATUS;
    pub fn NtFlushProcessWriteBuffers();
    pub fn NtYieldExecution() -> NTSTATUS;
    pub fn NtSuspendThread(h: HANDLE, count: *mut u32) -> NTSTATUS;
    pub fn NtQueryInformationThread(
        h: HANDLE,
        class: u32,
        out: *mut c_void,
        len: u32,
        ret: *mut u32,
    ) -> NTSTATUS;
    pub fn NtContinue(ctx: *mut u8, alert: u8) -> NTSTATUS;
    pub fn RtlCaptureContext(ctx: *mut u8);
    pub fn NtTerminateProcess(p: HANDLE, status: NTSTATUS) -> NTSTATUS;
    pub fn RtlCreateHeap(
        flags: u32,
        base: PVOID,
        reserve: usize,
        commit: usize,
        lock: PVOID,
        params: PVOID,
    ) -> PVOID;
    pub fn RtlAllocateHeap(heap: PVOID, flags: u32, size: usize) -> PVOID;
    pub fn RtlFreeHeap(heap: PVOID, flags: u32, p: PVOID) -> u8;
    pub fn RtlWow64GetCurrentCpuArea(
        machine: *mut u16,
        context: *mut PVOID,
        context_ex: *mut PVOID,
    ) -> NTSTATUS;
    pub fn RtlWow64GetThreadContext(h: HANDLE, ctx: *mut Wow64Context) -> NTSTATUS;
    pub fn RtlWow64SetThreadContext(h: HANDLE, ctx: *const Wow64Context) -> NTSTATUS;
}

#[link(name = "wow64", kind = "raw-dylib")]
unsafe extern "system" {
    pub fn Wow64SystemServiceEx(num: u32, args: *mut u32) -> NTSTATUS;
    pub fn Wow64RaiseException(code: i32, rec: *mut ExceptionRecord) -> NTSTATUS;
    pub fn Wow64ProcessPendingCrossProcessItems();
}

/// `__wine_unix_call_dispatcher`'s type (a data export of 64-bit `ntdll` holding it).
pub type UnixCallDispatcher =
    unsafe extern "system" fn(handle: u64, code: u32, args: PVOID) -> NTSTATUS;
