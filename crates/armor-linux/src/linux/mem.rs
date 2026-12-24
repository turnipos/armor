//! Fault-safe guest memory access. Guest pointers are host pointers, but a
//! bad guest pointer must become `EFAULT`, never an Armor crash. Reads and
//! writes of guest-supplied addresses are plain loads and stores in
//! [`uaccess_copy`], whose faults `fault.rs` turns into an error return
//! (no syscall, as the kernel's own `copy_from_user`); before the fault
//! handler is installed they go through `process_vm_readv/writev` on our
//! own pid (one syscall, kernel-checked).

use super::host::sys;
use crate::abi::errno::{EFAULT, ENAMETOOLONG};

fn vm_rw(nr: libc::c_long, addr: u64, local: *mut u8, len: usize) -> Result<usize, i64> {
    if len == 0 {
        return Ok(0);
    }
    let l = libc::iovec {
        iov_base: local.cast(),
        iov_len: len,
    };
    let r = libc::iovec {
        iov_base: addr as *mut libc::c_void,
        iov_len: len,
    };
    // SAFETY: `local` is our buffer of `len` bytes; the remote side is
    // checked by the kernel (EFAULT/partial instead of a fault).
    let n = unsafe {
        sys(
            nr,
            [
                libc::getpid() as u64,
                &l as *const _ as u64,
                1,
                &r as *const _ as u64,
                1,
                0,
            ],
        )
    };
    if crate::abi::is_err(n) {
        Err(-(n as i64))
    } else {
        Ok(n as usize)
    }
}

// The copy loop and its fixup. A fault at any PC in
// [`armor_uaccess_copy`, `armor_uaccess_fixup`) resumes at the fixup
// (`fault.rs`), which returns 1; a finished copy returns 0. x0 = dst, x1 =
// src, x2 = len; unaligned `ldp`/`stp` and `ldr`/`str` are fine on normal memory.
core::arch::global_asm!(
    ".text",
    ".balign 16",
    ".globl armor_uaccess_copy",
    ".hidden armor_uaccess_copy",
    ".type armor_uaccess_copy, %function",
    "armor_uaccess_copy:",
    "    cmp x2, #16",
    "    b.lo 2f",
    "1:  ldp x3, x4, [x1], #16",
    "    stp x3, x4, [x0], #16",
    "    sub x2, x2, #16",
    "    cmp x2, #16",
    "    b.hs 1b",
    "2:  tbz x2, #3, 3f",
    "    ldr x3, [x1], #8",
    "    str x3, [x0], #8",
    "    sub x2, x2, #8",
    "3:  cbz x2, 5f",
    "4:  ldrb w3, [x1], #1",
    "    strb w3, [x0], #1",
    "    subs x2, x2, #1",
    "    b.ne 4b",
    "5:  mov x0, #0",
    "    ret",
    ".size armor_uaccess_copy, . - armor_uaccess_copy",
    ".globl armor_uaccess_fixup",
    ".hidden armor_uaccess_fixup",
    ".type armor_uaccess_fixup, %function",
    "armor_uaccess_fixup:",
    "    mov x0, #1",
    "    ret",
    ".size armor_uaccess_fixup, . - armor_uaccess_fixup",
);

unsafe extern "C" {
    fn armor_uaccess_copy(dst: *mut u8, src: *const u8, len: usize) -> u64;
    fn armor_uaccess_fixup() -> u64;
}

/// Where a fault at `pc` resumes, when `pc` is inside the copy loop.
pub fn uaccess_fixup(pc: u64) -> Option<u64> {
    let lo = armor_uaccess_copy as *const () as u64;
    let fix = armor_uaccess_fixup as *const () as u64;
    (lo..fix).contains(&pc).then_some(fix)
}

/// Set once `fault::install` has the `SIGSEGV`/`SIGBUS` handler in place.
pub static DIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Top of the user address space (48-bit VA). Above it an x86 pointer is
/// non-canonical; on arm64 a direct access would also alias through
/// top-byte-ignore, so those ranges fail like `process_vm_readv` does.
const USER_TOP: u64 = 1 << 48;

/// Bytes of `len` copied between guest `addr` and `local` before the first
/// page that faults (`write`: into the guest). Pages are uniformly
/// accessible, so copying 4 KiB-or-smaller chunks that never cross a page
/// gives exact partial counts.
fn uaccess(addr: u64, local: *mut u8, len: usize, write: bool) -> usize {
    let mut done = 0usize;
    while done < len {
        let a = addr.wrapping_add(done as u64);
        let n = ((4096 - (a & 4095)) as usize).min(len - done);
        if a.checked_add(n as u64).is_none_or(|end| end > USER_TOP) {
            break;
        }
        // SAFETY: `local` is the caller's buffer of `len` bytes; the guest
        // side may fault, and `fault.rs` resumes a fault inside the loop at
        // the fixup, which reports it.
        let r = unsafe {
            let l = local.add(done);
            if write {
                armor_uaccess_copy(a as *mut u8, l, n)
            } else {
                armor_uaccess_copy(l, a as *const u8, n)
            }
        };
        if r != 0 {
            break;
        }
        done += n;
    }
    done
}

/// `n` bytes moved between guest `addr` and `local` before the first bad
/// page (`nr`: `process_vm_readv`/`writev`, before the handler exists).
fn guest_rw(nr: libc::c_long, addr: u64, local: *mut u8, len: usize) -> Result<usize, i64> {
    if DIRECT.load(std::sync::atomic::Ordering::Acquire) {
        if len == 0 {
            return Ok(0);
        }
        return match uaccess(addr, local, len, nr == libc::SYS_process_vm_writev) {
            0 => Err(EFAULT),
            n => Ok(n),
        };
    }
    vm_rw(nr, addr, local, len)
}

/// Bytes read before the first unreadable page (code fetch).
pub fn read_partial(addr: u64, buf: &mut [u8]) -> usize {
    guest_rw(
        libc::SYS_process_vm_readv,
        addr,
        buf.as_mut_ptr(),
        buf.len(),
    )
    .unwrap_or(0)
}

pub fn read(addr: u64, buf: &mut [u8]) -> Result<(), i64> {
    match guest_rw(
        libc::SYS_process_vm_readv,
        addr,
        buf.as_mut_ptr(),
        buf.len(),
    )? {
        n if n == buf.len() => Ok(()),
        _ => Err(EFAULT),
    }
}

pub fn write(addr: u64, data: &[u8]) -> Result<(), i64> {
    match guest_rw(
        libc::SYS_process_vm_writev,
        addr,
        data.as_ptr() as *mut u8,
        data.len(),
    )? {
        n if n == data.len() => Ok(()),
        _ => Err(EFAULT),
    }
}

pub fn read_u64(addr: u64) -> Result<u64, i64> {
    let mut b = [0u8; 8];
    read(addr, &mut b)?;
    Ok(u64::from_le_bytes(b))
}

pub fn write_u32(addr: u64, v: u32) -> Result<(), i64> {
    write(addr, &v.to_le_bytes())
}

/// A NUL-terminated guest string (without the NUL), at most `max` bytes.
pub fn read_cstr(addr: u64, max: usize) -> Result<Vec<u8>, i64> {
    let mut out = Vec::new();
    let mut a = addr;
    let mut stack = [0u8; 256];
    loop {
        // Read up to 256 B (clamped to page end so a string ending before an
        // unmapped page reads cleanly without faulting or heap-allocating 4 KiB).
        let chunk = ((4096 - (a & 4095)) as usize).min(stack.len());
        let n = guest_rw(libc::SYS_process_vm_readv, a, stack.as_mut_ptr(), chunk)?;
        if n == 0 {
            return Err(EFAULT);
        }
        if let Some(z) = stack[..n].iter().position(|&c| c == 0) {
            out.extend_from_slice(&stack[..z]);
            return Ok(out);
        }
        out.extend_from_slice(&stack[..n]);
        if out.len() > max {
            return Err(ENAMETOOLONG);
        }
        a += n as u64;
    }
}

/// A NULL-terminated array of guest pointers (`argv`, `envp`) as strings.
pub fn read_str_array(addr: u64) -> Result<Vec<Vec<u8>>, i64> {
    let mut v = Vec::new();
    if addr == 0 {
        return Ok(v);
    }
    for i in 0.. {
        let p = read_u64(addr + i * 8)?;
        if p == 0 {
            break;
        }
        v.push(read_cstr(p, 1 << 20)?);
    }
    Ok(v)
}

pub fn read_u32(addr: u64) -> Result<u32, i64> {
    let mut b = [0u8; 4];
    read(addr, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// A NULL-terminated array of 32-bit guest pointers (i386 `argv`, `envp`).
pub fn read_str_array32(addr: u64) -> Result<Vec<Vec<u8>>, i64> {
    let mut v = Vec::new();
    if addr == 0 {
        return Ok(v);
    }
    for i in 0.. {
        let p = read_u32(addr + i * 4)?;
        if p == 0 {
            break;
        }
        v.push(read_cstr(u64::from(p), 1 << 20)?);
    }
    Ok(v)
}

/// Copy guest bytes into memory Armor just mapped for the guest.
///
/// # Safety
/// `[dst, dst+src.len())` is mapped writable and owned by the caller.
pub unsafe fn poke(dst: u64, src: &[u8]) {
    // SAFETY: caller's contract.
    unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst as *mut u8, src.len()) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct copy gives what `process_vm_readv/writev` gave: same
    /// count or errno for every range over RW, PROT_NONE and read-only
    /// pages and null, and the same bytes written. One difference, on
    /// purpose: at or past 2^48 (incl. top-byte-tagged pointers, which
    /// `process_vm_readv` untags and reads through) it is `EFAULT`, as for
    /// a non-canonical pointer on x86-64 Linux.
    #[test]
    fn direct_copies_match_process_vm_rw() {
        super::super::fault::install_handlers();
        DIRECT.store(true, std::sync::atomic::Ordering::Release);
        const P: usize = 4096;
        // SAFETY: fresh mapping, unmapped at the end.
        let base = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                4 * P,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as u64;
        assert_ne!(base, libc::MAP_FAILED as u64);
        let fill = || {
            for i in 0..2 * P {
                // SAFETY: the first two pages are RW until protected below.
                unsafe { *((base + i as u64) as *mut u8) = (i * 7 + 3) as u8 };
            }
        };
        fill();
        // RW, RW, PROT_NONE, read-only.
        // SAFETY: inside the mapping.
        unsafe {
            assert_eq!(
                libc::mprotect((base + 2 * P as u64) as *mut _, P, libc::PROT_NONE),
                0
            );
            assert_eq!(
                libc::mprotect((base + 3 * P as u64) as *mut _, P, libc::PROT_READ),
                0
            );
        }
        let mut addrs = vec![
            0u64,
            8,
            1 << 48,
            (1 << 48) - 8,
            u64::MAX - 7,
            (1 << 56) | base,
            base,
        ];
        for off in [
            0,
            1,
            7,
            P - 9,
            P - 1,
            P,
            2 * P - 5,
            2 * P - 1,
            2 * P,
            3 * P - 3,
            3 * P,
            4 * P - 2,
        ] {
            addrs.push(base + off as u64);
        }
        let lens = [
            0usize,
            1,
            7,
            8,
            9,
            15,
            16,
            17,
            23,
            24,
            31,
            32,
            64,
            P - 1,
            P,
            P + 3,
            2 * P + 5,
        ];
        for &a in &addrs {
            for &len in &lens {
                let mut d = vec![0xaa_u8; len];
                let mut v = vec![0xaa_u8; len];
                let got = guest_rw(libc::SYS_process_vm_readv, a, d.as_mut_ptr(), len);
                let high = a >= USER_TOP || a.checked_add(len as u64).is_none_or(|e| e > USER_TOP);
                if high {
                    assert_eq!(
                        got,
                        if len == 0 { Ok(0) } else { Err(EFAULT) },
                        "read {a:#x} +{len}"
                    );
                    continue;
                }
                let want = vm_rw(libc::SYS_process_vm_readv, a, v.as_mut_ptr(), len);
                assert_eq!(got, want, "read {a:#x} +{len}");
                assert_eq!(d, v, "read bytes {a:#x} +{len}");
                // Writes: same result and the same guest bytes after.
                let src: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
                fill();
                let got = guest_rw(libc::SYS_process_vm_writev, a, src.as_ptr() as *mut u8, len);
                let after_direct = snapshot(base, 2 * P);
                fill();
                let want = vm_rw(libc::SYS_process_vm_writev, a, src.as_ptr() as *mut u8, len);
                let after_vm = snapshot(base, 2 * P);
                assert_eq!(got, want, "write {a:#x} +{len}");
                assert_eq!(after_direct, after_vm, "write bytes {a:#x} +{len}");
            }
        }
        // A C string that ends right before the PROT_NONE page.
        // SAFETY: last byte of the second RW page.
        unsafe { *((base + 2 * P as u64 - 1) as *mut u8) = 0 };
        assert_eq!(read_cstr(base + 2 * P as u64 - 4, 64).unwrap().len(), 3);
        assert_eq!(read_cstr(base + 2 * P as u64, 64), Err(EFAULT));
        // SAFETY: the mapping above.
        unsafe { libc::munmap(base as *mut _, 4 * P) };
    }

    fn snapshot(base: u64, len: usize) -> Vec<u8> {
        // SAFETY: readable pages of the test mapping.
        unsafe { core::slice::from_raw_parts(base as *const u8, len).to_vec() }
    }
}
