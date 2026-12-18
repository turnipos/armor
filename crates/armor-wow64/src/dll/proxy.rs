//! `ARMOR_WOW64=proxy`: load `libwow64fex.dll` and forward every export.
//! A native ARM64 DLL (not ARM64EC), so `LdrLoadDll` from
//! `BTCpuProcessInit` is safe: its entry point is ARM64 code (the ARM64EC
//! shim couldn't do this, see `crates/armor-arm64ec/README.md`).

use super::nt::*;
use super::rt::{env, line, ustr, w};
use crate::exports::{EXPORTS, REQUIRED, index};
use crate::mode::{PROXY_DIR, PROXY_TARGET};
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

static TARGET: [AtomicUsize; EXPORTS.len()] = [const { AtomicUsize::new(0) }; EXPORTS.len()];

/// FEX's address for export `name` (0 = it lacks it).
pub fn get(name: &str) -> usize {
    TARGET[index(name)].load(Relaxed)
}

/// Load the target DLL and resolve all 23 names.
pub fn load() -> Result<(), NTSTATUS> {
    let mut path = [0u16; 128];
    let mut n = 0;
    for c in PROXY_DIR.encode_utf16() {
        path[n] = c;
        n += 1;
    }
    let mut name = [0u16; 64];
    match env(w!("ARMOR_WOW64_TARGET"), &mut name) {
        Some(len) if len > 0 && len < 64 => {
            for &c in &name[..len] {
                path[n] = c;
                n += 1;
            }
        }
        _ => {
            for c in PROXY_TARGET.encode_utf16() {
                path[n] = c;
                n += 1;
            }
        }
    }
    let us = ustr(&path[..=n]);
    let mut h: HANDLE = core::ptr::null_mut();
    // SAFETY: a NUL-terminated path in a live buffer.
    let st = unsafe { LdrLoadDll(core::ptr::null(), core::ptr::null(), &us, &mut h) };
    if st < 0 {
        line("proxy: LdrLoadDll failed status=")
            .x(st as u32 as u64)
            .err();
        return Err(st);
    }
    for (i, e) in EXPORTS.iter().enumerate() {
        let mut buf = [0u8; 64];
        let eb = e.as_bytes();
        let len = eb.len().min(buf.len() - 1);
        buf[..len].copy_from_slice(&eb[..len]);
        let a = AnsiString {
            len: len as u16,
            max: (len + 1) as u16,
            buf: buf.as_ptr(),
        };
        let mut p: PVOID = core::ptr::null_mut();
        // SAFETY: `h` is the module we just loaded; `a` points at NUL-terminated ASCII name.
        let st = unsafe { LdrGetProcedureAddress(h, &a, 0, &mut p) };
        TARGET[i].store(if st < 0 { 0 } else { p as usize }, Relaxed);
    }
    for r in REQUIRED {
        if get(r) == 0 {
            line("proxy: target lacks ").s(r).err();
            return Err(STATUS_ENTRYPOINT_NOT_FOUND);
        }
    }
    line("proxy: forwarding to base=").x(h as u64).out();
    Ok(())
}

/// Call the target's `name` as `$ty` with `$args`, or evaluate `$absent`
/// when it lacks the export (Wine's behaviour for a missing optional one).
macro_rules! forward {
    ($name:literal, $ty:ty, ($($a:expr),*), $absent:expr) => {{
        let f = $crate::dll::proxy::get($name);
        if f == 0 {
            $absent
        } else {
            // SAFETY: an export of the proxied CPU DLL with Wine's signature for `$name`.
            let f: $ty = unsafe { core::mem::transmute::<usize, $ty>(f) };
            // SAFETY: forwarding Wine's own arguments unchanged.
            unsafe { f($($a),*) }
        }
    }};
}
pub(crate) use forward;
