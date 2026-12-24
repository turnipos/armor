//! `no_std` Windows NT file I/O for persistent `.armorcache` files on `WineHost`.
//!
//! Uses only `ntdll` raw-dylib syscalls (`NtCreateFile`, `NtReadFile`, `NtWriteFile`,
//! `NtQueryInformationFile`, `NtSetInformationFile`, `NtClose`), wrapped in
//! `ec::with_syscall_callback` so Wine's `BTCpu64NotifyReadFile` never re-enters
//! Armor. All variable-sized path and I/O buffers live on Armor's private heap
//! (`HEAP`) to keep stack frames tiny (`0 __chkstk`).

use super::{HANDLE, IoStatusBlock, NTSTATUS, PVOID, UnicodeString, env_is, pid, ustr};
use alloc::vec;
use alloc::vec::Vec;
use armor_arm64ec_pure::path::{join_nt_path, push_ascii_u16, push_u64_u16, to_nt_dir_path};
use core::sync::atomic::{AtomicU64, Ordering};

const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const FILE_SHARE_DELETE: u32 = 0x0000_0004;

const FILE_OPEN: u32 = 0x0000_0001;
const FILE_OPEN_IF: u32 = 0x0000_0003;
const FILE_OVERWRITE_IF: u32 = 0x0000_0005;

const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;

const SYNCHRONIZE: u32 = 0x0010_0000;
const DELETE: u32 = 0x0001_0000;
const FILE_GENERIC_READ: u32 = 0x0012_0089;
const FILE_GENERIC_WRITE: u32 = 0x0012_0116;
const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
const DIR_ACCESS: u32 = SYNCHRONIZE | 0x0000_0007;

const FILE_STANDARD_INFORMATION: u32 = 5;
const FILE_RENAME_INFORMATION: u32 = 10;
const FILE_DISPOSITION_INFORMATION: u32 = 13;
const PROCESS_BASIC_INFORMATION: u32 = 0;

const SECTION_QUERY: u32 = 0x0001;
const SECTION_MAP_READ: u32 = 0x0004;
const PAGE_READONLY: u32 = 0x02;
const SEC_COMMIT: u32 = 0x0800_0000;
const MEM_TOP_DOWN: u32 = 0x0010_0000;
const VIEW_UNMAP: u32 = 2;

const IO_CHUNK: usize = 4 << 20;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    _pad0: u32,
    root_directory: HANDLE,
    object_name: *const UnicodeString,
    attributes: u32,
    _pad1: u32,
    security_descriptor: PVOID,
    security_qos: PVOID,
}

#[repr(C)]
struct FileStandardInformation {
    allocation_size: i64,
    end_of_file: i64,
    number_of_links: u32,
    delete_pending: u8,
    directory: u8,
    _pad: [u8; 2],
}

#[repr(C)]
struct ProcessBasicInformation {
    exit_status: NTSTATUS,
    _pad0: u32,
    peb_base_address: PVOID,
    affinity_mask: usize,
    base_priority: i32,
    _pad1: u32,
    unique_process_id: usize,
    inherited_from: usize,
}

ntdll! {
    fn NtCreateFile(
        file_handle: *mut HANDLE,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        io_status_block: *mut IoStatusBlock,
        allocation_size: *const i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: PVOID,
        ea_length: u32,
    ) -> NTSTATUS;
    fn NtReadFile(
        file_handle: HANDLE,
        event: HANDLE,
        apc_routine: PVOID,
        apc_context: PVOID,
        io_status_block: *mut IoStatusBlock,
        buffer: PVOID,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> NTSTATUS;
    fn NtWriteFile(
        file_handle: HANDLE,
        event: HANDLE,
        apc_routine: PVOID,
        apc_context: PVOID,
        io_status_block: *mut IoStatusBlock,
        buffer: *const core::ffi::c_void,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> NTSTATUS;
    fn NtQueryInformationFile(
        file_handle: HANDLE,
        io_status_block: *mut IoStatusBlock,
        file_information: PVOID,
        length: u32,
        file_information_class: u32,
    ) -> NTSTATUS;
    fn NtSetInformationFile(
        file_handle: HANDLE,
        io_status_block: *mut IoStatusBlock,
        file_information: PVOID,
        length: u32,
        file_information_class: u32,
    ) -> NTSTATUS;
    fn NtQueryInformationProcess(
        process_handle: HANDLE,
        process_information_class: u32,
        process_information: PVOID,
        process_information_length: u32,
        return_length: *mut u32,
    ) -> NTSTATUS;
    fn NtCreateSection(
        section_handle: *mut HANDLE,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        maximum_size: *const i64,
        section_page_protection: u32,
        allocation_attributes: u32,
        file_handle: HANDLE,
    ) -> NTSTATUS;
    fn NtMapViewOfSection(
        section_handle: HANDLE,
        process_handle: HANDLE,
        base_address: *mut PVOID,
        zero_bits: usize,
        commit_size: usize,
        section_offset: *mut i64,
        view_size: *mut usize,
        inherit_disposition: u32,
        allocation_type: u32,
        win32_protect: u32,
    ) -> NTSTATUS;
    fn NtUnmapViewOfSection(process_handle: HANDLE, base_address: PVOID) -> NTSTATUS;
    fn NtClose(handle: HANDLE) -> NTSTATUS;
}

/// True iff `h` terminates the current process: `NULL` (other-threads teardown),
/// `-1` (`GetCurrentProcess()` pseudo-handle), or a real process handle whose
/// `ProcessBasicInformation.UniqueProcessId` matches our own PID (e.g. .NET's
/// `Process.GetCurrentProcess().Kill()`).
pub fn is_self_process(h: HANDLE) -> bool {
    if h.is_null() || h as isize == -1 {
        return true;
    }
    crate::ec::with_syscall_callback(|| {
        let mut pbi = ProcessBasicInformation {
            exit_status: 0,
            _pad0: 0,
            peb_base_address: core::ptr::null_mut(),
            affinity_mask: 0,
            base_priority: 0,
            _pad1: 0,
            unique_process_id: 0,
            inherited_from: 0,
        };
        // SAFETY: valid 48-byte `PROCESS_BASIC_INFORMATION` output buffer.
        let st = unsafe {
            NtQueryInformationProcess(
                h,
                PROCESS_BASIC_INFORMATION,
                (&mut pbi as *mut ProcessBasicInformation).cast(),
                core::mem::size_of::<ProcessBasicInformation>() as u32,
                core::ptr::null_mut(),
            )
        };
        st >= 0 && pbi.unique_process_id as u64 == pid()
    })
}

fn env_wide(name: &[u16]) -> Option<Vec<u16>> {
    let n = ustr(name);
    let mut buf = vec![0u16; 512];
    let mut v = UnicodeString {
        len: 0,
        max: (buf.len() * 2) as u16,
        buf: buf.as_mut_ptr(),
    };
    // SAFETY: valid UnicodeString buffers; `RtlQueryEnvironmentVariable_U` writes <= `v.max` bytes.
    let st = unsafe { super::RtlQueryEnvironmentVariable_U(core::ptr::null_mut(), &n, &mut v) };
    if st != 0 || v.len == 0 {
        return None;
    }
    buf.truncate(v.len as usize / 2);
    Some(buf)
}

/// Resolve the persistent `.armorcache` NT directory path once at `ProcessInit`.
/// Returns `None` when `ARMOR_CACHE=0` or no writable cache directory is configured.
pub fn resolve_cache_dir() -> Option<Vec<u16>> {
    let mut flag = [0u16; 64];
    if matches!(super::env(w!("ARMOR_CACHE"), &mut flag), Some(n) if env_is(&flag[..n], "0")) {
        return None;
    }
    if let Some(v) = env_wide(w!("ARMOR_CACHE_DIR")) {
        return to_nt_dir_path(&v, None);
    }
    if let Some(v) = env_wide(w!("LOCALAPPDATA")) {
        return to_nt_dir_path(&v, Some("ArmorCache"));
    }
    if let Some(v) = env_wide(w!("XDG_CACHE_HOME")) {
        return to_nt_dir_path(&v, Some("armor"));
    }
    if let Some(v) = env_wide(w!("TEMP")) {
        return to_nt_dir_path(&v, Some("ArmorCache"));
    }
    None
}

fn make_oa(us: &UnicodeString) -> ObjectAttributes {
    ObjectAttributes {
        length: core::mem::size_of::<ObjectAttributes>() as u32,
        _pad0: 0,
        root_directory: core::ptr::null_mut(),
        object_name: us,
        attributes: OBJ_CASE_INSENSITIVE,
        _pad1: 0,
        security_descriptor: core::ptr::null_mut(),
        security_qos: core::ptr::null_mut(),
    }
}

fn create_dir_component(path: &[u16]) -> bool {
    let us = UnicodeString {
        len: (path.len() * 2) as u16,
        max: (path.len() * 2) as u16,
        buf: path.as_ptr(),
    };
    let oa = make_oa(&us);
    let mut h: HANDLE = core::ptr::null_mut();
    let mut iosb = IoStatusBlock { status: 0, info: 0 };
    // SAFETY: valid NT pointers; opens or creates a directory.
    let st = unsafe {
        NtCreateFile(
            &mut h,
            DIR_ACCESS,
            &oa,
            &mut iosb,
            core::ptr::null(),
            FILE_ATTRIBUTE_DIRECTORY,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_OPEN_IF,
            FILE_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT,
            core::ptr::null_mut(),
            0,
        )
    };
    if st >= 0 {
        // SAFETY: `h` was just opened by `NtCreateFile`.
        unsafe { NtClose(h) };
        true
    } else {
        false
    }
}

fn ensure_dir(nt_dir: &[u16]) -> bool {
    if create_dir_component(nt_dir) {
        return true;
    }
    // Walk and create missing intermediate components after `\??\X:\`.
    let start = 7usize.min(nt_dir.len());
    for i in start..nt_dir.len() {
        if nt_dir[i] == b'\\' as u16 {
            let _ = create_dir_component(&nt_dir[..i]);
        }
    }
    create_dir_component(nt_dir)
}

/// Zero-copy read-only section mapping of `nt_dir\name`, falling back to
/// [`read_file`] if section creation/mapping fails.
pub fn map_file(nt_dir: &[u16], name: &str, max_bytes: usize) -> Option<armor_runtime::CacheBuf> {
    unsafe fn unmap_wine_section(ptr: *const u8, _len: usize) {
        crate::ec::with_syscall_callback(|| {
            // SAFETY: `ptr` was returned by `NtMapViewOfSection` in the current process.
            unsafe { NtUnmapViewOfSection((-1isize) as HANDLE, ptr as PVOID) };
        });
    }
    let mapped = crate::ec::with_syscall_callback(|| {
        let path = join_nt_path(nt_dir, name);
        let us = UnicodeString {
            len: (path.len() * 2) as u16,
            max: (path.len() * 2) as u16,
            buf: path.as_ptr(),
        };
        let oa = make_oa(&us);
        let mut h: HANDLE = core::ptr::null_mut();
        let mut iosb = IoStatusBlock { status: 0, info: 0 };
        // SAFETY: valid NT structs; opens existing non-directory file for read-only mapping.
        let st = unsafe {
            NtCreateFile(
                &mut h,
                FILE_GENERIC_READ,
                &oa,
                &mut iosb,
                core::ptr::null(),
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_OPEN,
                FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
                core::ptr::null_mut(),
                0,
            )
        };
        if st < 0 || h.is_null() {
            return Ok(None);
        }
        let mut std_info = FileStandardInformation {
            allocation_size: 0,
            end_of_file: 0,
            number_of_links: 0,
            delete_pending: 0,
            directory: 0,
            _pad: [0; 2],
        };
        // SAFETY: `h` is a valid file handle; `std_info` has the exact 24-byte layout.
        let qst = unsafe {
            NtQueryInformationFile(
                h,
                &mut iosb,
                (&mut std_info as *mut FileStandardInformation).cast(),
                core::mem::size_of::<FileStandardInformation>() as u32,
                FILE_STANDARD_INFORMATION,
            )
        };
        if qst < 0 || std_info.directory != 0 || std_info.end_of_file <= 0 {
            // SAFETY: valid handle.
            unsafe { NtClose(h) };
            return Ok(None);
        }
        let size = std_info.end_of_file as usize;
        if size > max_bytes {
            // SAFETY: valid handle.
            unsafe { NtClose(h) };
            return Ok(None);
        }
        let mut sec: HANDLE = core::ptr::null_mut();
        // SAFETY: creates a read-only file-backed section over `h`.
        let cst = unsafe {
            NtCreateSection(
                &mut sec,
                SECTION_MAP_READ | SECTION_QUERY,
                core::ptr::null(),
                core::ptr::null(),
                PAGE_READONLY,
                SEC_COMMIT,
                h,
            )
        };
        // SAFETY: `h` is no longer needed once the section references the file object.
        unsafe { NtClose(h) };
        if cst < 0 || sec.is_null() {
            return Err(());
        }
        let mut base: PVOID = core::ptr::null_mut();
        let mut off: i64 = 0;
        let mut view_size: usize = 0;
        // Map top-down first so read-only `.armorcache` views stay out of the
        // low VA space needed by guest stacks/images, falling back to `0`.
        // SAFETY: maps a read-only private view of `sec` into the current process.
        let mut mst = unsafe {
            NtMapViewOfSection(
                sec,
                (-1isize) as HANDLE,
                &mut base,
                0,
                0,
                &mut off,
                &mut view_size,
                VIEW_UNMAP,
                MEM_TOP_DOWN,
                PAGE_READONLY,
            )
        };
        if mst < 0 {
            base = core::ptr::null_mut();
            off = 0;
            view_size = 0;
            // SAFETY: fallback mapping with allocation_type = 0.
            mst = unsafe {
                NtMapViewOfSection(
                    sec,
                    (-1isize) as HANDLE,
                    &mut base,
                    0,
                    0,
                    &mut off,
                    &mut view_size,
                    VIEW_UNMAP,
                    0,
                    PAGE_READONLY,
                )
            };
        }
        // SAFETY: section handle is no longer needed after mapping the view.
        unsafe { NtClose(sec) };
        if mst < 0 || base.is_null() || view_size < size {
            if !base.is_null() {
                // SAFETY: `base` was mapped by `NtMapViewOfSection`.
                unsafe { NtUnmapViewOfSection((-1isize) as HANDLE, base) };
            }
            return Err(());
        }
        // SAFETY: `base..base+size` is a valid read-only view unmapped in `Drop`.
        Ok(Some(unsafe {
            armor_runtime::CacheBuf::from_mapped(base.cast(), size, unmap_wine_section)
        }))
    });
    match mapped {
        Ok(buf) => buf,
        Err(()) => read_file(nt_dir, name, max_bytes).map(armor_runtime::CacheBuf::from_vec),
    }
}

/// Read `nt_dir\name` into a heap `Vec<u8>`, bounded by `max_bytes`.
pub fn read_file(nt_dir: &[u16], name: &str, max_bytes: usize) -> Option<Vec<u8>> {
    crate::ec::with_syscall_callback(|| {
        let path = join_nt_path(nt_dir, name);
        let us = UnicodeString {
            len: (path.len() * 2) as u16,
            max: (path.len() * 2) as u16,
            buf: path.as_ptr(),
        };
        let oa = make_oa(&us);
        let mut h: HANDLE = core::ptr::null_mut();
        let mut iosb = IoStatusBlock { status: 0, info: 0 };
        // SAFETY: valid NT structs; opens existing non-directory file for synchronous read.
        let st = unsafe {
            NtCreateFile(
                &mut h,
                FILE_GENERIC_READ,
                &oa,
                &mut iosb,
                core::ptr::null(),
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_OPEN,
                FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
                core::ptr::null_mut(),
                0,
            )
        };
        if st < 0 || h.is_null() {
            return None;
        }
        let mut std_info = FileStandardInformation {
            allocation_size: 0,
            end_of_file: 0,
            number_of_links: 0,
            delete_pending: 0,
            directory: 0,
            _pad: [0; 2],
        };
        // SAFETY: `h` is a valid file handle; `std_info` has the exact 24-byte layout.
        let qst = unsafe {
            NtQueryInformationFile(
                h,
                &mut iosb,
                (&mut std_info as *mut FileStandardInformation).cast(),
                core::mem::size_of::<FileStandardInformation>() as u32,
                FILE_STANDARD_INFORMATION,
            )
        };
        if qst < 0 || std_info.directory != 0 || std_info.end_of_file <= 0 {
            // SAFETY: valid handle.
            unsafe { NtClose(h) };
            return None;
        }
        let size = std_info.end_of_file as usize;
        if size > max_bytes {
            // SAFETY: valid handle.
            unsafe { NtClose(h) };
            return None;
        }
        let mut buf = vec![0u8; size];
        let mut off = 0usize;
        while off < size {
            let chunk = (size - off).min(IO_CHUNK) as u32;
            iosb = IoStatusBlock { status: 0, info: 0 };
            // SAFETY: `buf[off..off+chunk]` is valid writable heap memory.
            let rst = unsafe {
                NtReadFile(
                    h,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &mut iosb,
                    buf[off..].as_mut_ptr().cast(),
                    chunk,
                    core::ptr::null(),
                    core::ptr::null(),
                )
            };
            if rst < 0 || iosb.info == 0 {
                // SAFETY: valid handle.
                unsafe { NtClose(h) };
                return None;
            }
            off += iosb.info;
        }
        // SAFETY: valid handle.
        unsafe { NtClose(h) };
        Some(buf)
    })
}

/// Append `data` to the existing `nt_dir\name` if it is exactly
/// `expected_len` bytes long (`Host::cache_append`): a mid-run `.armorcache`
/// checkpoint writes only its new segment. A cut-short write leaves a segment
/// that fails validation and ends the file.
pub fn append_file(nt_dir: &[u16], name: &str, expected_len: usize, data: &[u8]) -> bool {
    crate::ec::with_syscall_callback(|| {
        let path = join_nt_path(nt_dir, name);
        let us = UnicodeString {
            len: (path.len() * 2) as u16,
            max: (path.len() * 2) as u16,
            buf: path.as_ptr(),
        };
        let oa = make_oa(&us);
        let mut h: HANDLE = core::ptr::null_mut();
        let mut iosb = IoStatusBlock { status: 0, info: 0 };
        // SAFETY: valid NT structs; opens the existing non-directory file for
        // synchronous writes (never creates it).
        let st = unsafe {
            NtCreateFile(
                &mut h,
                FILE_GENERIC_WRITE | FILE_READ_ATTRIBUTES,
                &oa,
                &mut iosb,
                core::ptr::null(),
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_READ | FILE_SHARE_DELETE,
                FILE_OPEN,
                FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
                core::ptr::null_mut(),
                0,
            )
        };
        if st < 0 || h.is_null() {
            return false;
        }
        let mut std_info = FileStandardInformation {
            allocation_size: 0,
            end_of_file: 0,
            number_of_links: 0,
            delete_pending: 0,
            directory: 0,
            _pad: [0; 2],
        };
        // SAFETY: `h` is a valid file handle; `std_info` has the exact 24-byte layout.
        let qst = unsafe {
            NtQueryInformationFile(
                h,
                &mut iosb,
                (&mut std_info as *mut FileStandardInformation).cast(),
                core::mem::size_of::<FileStandardInformation>() as u32,
                FILE_STANDARD_INFORMATION,
            )
        };
        let mut ok =
            qst >= 0 && std_info.directory == 0 && std_info.end_of_file == expected_len as i64;
        let mut off = 0usize;
        while ok && off < data.len() {
            let chunk = (data.len() - off).min(IO_CHUNK) as u32;
            let at = (expected_len + off) as i64;
            iosb = IoStatusBlock { status: 0, info: 0 };
            // SAFETY: `data[off..off+chunk]` is a valid readable slice; `at` is an
            // explicit byte offset.
            let wst = unsafe {
                NtWriteFile(
                    h,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &mut iosb,
                    data[off..].as_ptr().cast(),
                    chunk,
                    &at,
                    core::ptr::null(),
                )
            };
            ok = wst >= 0 && iosb.info != 0;
            off += iosb.info;
        }
        // SAFETY: valid handle.
        unsafe { NtClose(h) };
        ok
    })
}

/// Atomically write `data` to `nt_dir\name` via a sibling `.tmp` file and
/// `NtSetInformationFile(FileRenameInformation, ReplaceIfExists = 1)`.
pub fn write_file_atomic(nt_dir: &[u16], name: &str, data: &[u8]) -> bool {
    crate::ec::with_syscall_callback(|| {
        if !ensure_dir(nt_dir) {
            return false;
        }
        let final_path = join_nt_path(nt_dir, name);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_path = Vec::with_capacity(final_path.len() + 32);
        tmp_path.extend_from_slice(&final_path);
        tmp_path.push(b'.' as u16);
        push_u64_u16(&mut tmp_path, pid());
        tmp_path.push(b'.' as u16);
        push_u64_u16(&mut tmp_path, seq);
        push_ascii_u16(&mut tmp_path, ".tmp");

        let us = UnicodeString {
            len: (tmp_path.len() * 2) as u16,
            max: (tmp_path.len() * 2) as u16,
            buf: tmp_path.as_ptr(),
        };
        let oa = make_oa(&us);
        let mut h: HANDLE = core::ptr::null_mut();
        let mut iosb = IoStatusBlock { status: 0, info: 0 };
        // SAFETY: valid NT structs; creates/overwrites temp file with WRITE | DELETE access.
        let st = unsafe {
            NtCreateFile(
                &mut h,
                FILE_GENERIC_WRITE | DELETE,
                &oa,
                &mut iosb,
                core::ptr::null(),
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_DELETE,
                FILE_OVERWRITE_IF,
                FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
                core::ptr::null_mut(),
                0,
            )
        };
        if st < 0 || h.is_null() {
            return false;
        }

        let mut off = 0usize;
        let mut write_ok = true;
        while off < data.len() {
            let chunk = (data.len() - off).min(IO_CHUNK) as u32;
            iosb = IoStatusBlock { status: 0, info: 0 };
            // SAFETY: `data[off..off+chunk]` is valid readable slice.
            let wst = unsafe {
                NtWriteFile(
                    h,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &mut iosb,
                    data[off..].as_ptr().cast(),
                    chunk,
                    core::ptr::null(),
                    core::ptr::null(),
                )
            };
            if wst < 0 || iosb.info == 0 {
                write_ok = false;
                break;
            }
            off += iosb.info;
        }

        let mut renamed = false;
        if write_ok {
            // 64-bit `FILE_RENAME_INFORMATION`:
            //   +0  ReplaceIfExists: u8 (1)
            //   +8  RootDirectory: HANDLE (0)
            //   +16 FileNameLength: u32 (bytes)
            //   +20 FileName: [u16; ..]
            let name_bytes = final_path.len() * 2;
            let mut rbuf = vec![0u8; 20 + name_bytes];
            rbuf[0] = 1;
            rbuf[16..20].copy_from_slice(&(name_bytes as u32).to_le_bytes());
            for (i, &w) in final_path.iter().enumerate() {
                rbuf[20 + i * 2..20 + i * 2 + 2].copy_from_slice(&w.to_le_bytes());
            }
            iosb = IoStatusBlock { status: 0, info: 0 };
            // SAFETY: `h` has DELETE access; `rbuf` matches `FILE_RENAME_INFORMATION`.
            let rst = unsafe {
                NtSetInformationFile(
                    h,
                    &mut iosb,
                    rbuf.as_mut_ptr().cast(),
                    rbuf.len() as u32,
                    FILE_RENAME_INFORMATION,
                )
            };
            renamed = rst >= 0;
        }

        if !renamed {
            let mut del: u8 = 1;
            iosb = IoStatusBlock { status: 0, info: 0 };
            // SAFETY: delete incomplete temp file on close.
            unsafe {
                NtSetInformationFile(
                    h,
                    &mut iosb,
                    (&mut del as *mut u8).cast(),
                    1,
                    FILE_DISPOSITION_INFORMATION,
                );
            }
        }
        // SAFETY: valid file handle.
        unsafe { NtClose(h) };
        renamed
    })
}
