//! Direct host-vDSO trampolines for guest `__vdso_clock_gettime`,
//! `__vdso_gettimeofday`, `__vdso_time`, and i386 `__vdso_clock_gettime{,64}`.
//!
//! Real x86 Linux executes these functions purely in userspace vDSO without
//! entering the kernel (`syscall` / `int 0x80`). Calling Linux's host AArch64
//! vDSO (`__kernel_clock_gettime` / `__kernel_gettimeofday`, compiled with
//! `-mgeneral-regs-only`) directly from translated code avoids `glue::save` /
//! `glue::enter` (256-byte Q-register spill/reload + Rust dispatch) while
//! keeping exact poll, fault, and ABI semantics.
//!
//! ABI mapping: every SysV x86-64 / i386 cdecl callee-saved register sits in
//! an AAPCS64 callee-saved register (`rbx=x27, rbp=x29, r12..r15=x19..x22`,
//! `CpuState*=x28`, plus `rsi=x25, rdi=x26`, and pinned `x23=RAS_SP, x24=L1_PTR`).
//! Hardware SP switches to `CpuState.host_sp - 32` across the host vDSO call
//! (`[sp, #0..#16]` = timespec/timeval, `[sp, #16]` = saved guest SP,
//! `[sp, #24]` = saved i386 `tp`), preserving callee-saved `x23, x24` per AAPCS64.

use super::host::LinuxHost;
use super::mem;
use super::syscall::Process;
use crate::abi::x86_64::reg as r64;
use crate::vdso;
use armor_core::state::{self, CpuState};
use armor_runtime::Cache;
use armor_runtime::rt::{W_GLUE_POLL, W_GLUE_RET, W_POLL, off};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const EFLAGS_TF: u32 = 1 << 8;

static VDSO_BASE: AtomicU64 = AtomicU64::new(0);
static VDSO_I386: AtomicBool = AtomicBool::new(false);
static HAS_GTOD: AtomicBool = AtomicBool::new(false);

core::arch::global_asm!(
    ".section .bss",
    ".balign 8",
    ".globl armor_vdso_host_cg",
    ".hidden armor_vdso_host_cg",
    "armor_vdso_host_cg: .quad 0",
    ".globl armor_vdso_host_gtod",
    ".hidden armor_vdso_host_gtod",
    "armor_vdso_host_gtod: .quad 0",
    ".globl armor_vdso_guest_base",
    ".hidden armor_vdso_guest_base",
    "armor_vdso_guest_base: .quad 0",

    ".text",
    ".balign 16",
    ".globl armor_vdso_x64_cg",
    ".hidden armor_vdso_x64_cg",
    ".type armor_vdso_x64_cg, %function",
    "armor_vdso_x64_cg:",
    "  ldr x17, [x28, #{w_poll}]",
    "  cbnz x17, 9f",
    "  cbz x25, 9f",
    "  add x17, x25, #16",
    "  lsr x17, x17, #47",
    "  cbnz x17, 9f",
    "  mov x16, sp",
    "  ldr x17, [x28, #{host_sp}]",
    "  sub sp, x17, #32",
    "  str x16, [sp, #16]",
    "  sxtw x0, w26",
    "  mov x1, sp",
    "  adrp x17, armor_vdso_host_cg",
    "  ldr x17, [x17, :lo12:armor_vdso_host_cg]",
    "  blr x17",
    "  cbnz x0, 2f",
    "  ldp x9, x10, [sp]",
    ".globl armor_vdso_x64_cg_flt_lo",
    ".hidden armor_vdso_x64_cg_flt_lo",
    "armor_vdso_x64_cg_flt_lo:",
    "  stp x9, x10, [x25]",
    "2:",
    "  ldr x17, [sp, #16]",
    "  ldr x16, [x17]",
    ".globl armor_vdso_x64_cg_flt_hi",
    ".hidden armor_vdso_x64_cg_flt_hi",
    "armor_vdso_x64_cg_flt_hi:",
    "  add x17, x17, #8",
    "  mov sp, x17",
    "  mov x8, x0",
    "  ldr x30, [x28, #{w_glue_ret}]",
    "  br x30",
    ".globl armor_vdso_x64_cg_fixup",
    ".hidden armor_vdso_x64_cg_fixup",
    "armor_vdso_x64_cg_fixup:",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "9:",
    "  adrp x16, armor_vdso_guest_base",
    "  ldr x16, [x16, :lo12:armor_vdso_guest_base]",
    "  add x16, x16, #{off_x64_cg}",
    "  ldr x30, [x28, #{w_glue_poll}]",
    "  br x30",
    ".size armor_vdso_x64_cg, . - armor_vdso_x64_cg",

    ".balign 16",
    ".globl armor_vdso_x64_gtod",
    ".hidden armor_vdso_x64_gtod",
    ".type armor_vdso_x64_gtod, %function",
    "armor_vdso_x64_gtod:",
    "  ldr x17, [x28, #{w_poll}]",
    "  cbnz x17, 19f",
    "  cbnz x25, 19f",
    "  cbz x26, 19f",
    "  add x17, x26, #16",
    "  lsr x17, x17, #47",
    "  cbnz x17, 19f",
    "  mov x16, sp",
    "  ldr x17, [x28, #{host_sp}]",
    "  sub sp, x17, #32",
    "  str x16, [sp, #16]",
    "  mov x0, sp",
    "  mov x1, xzr",
    "  adrp x17, armor_vdso_host_gtod",
    "  ldr x17, [x17, :lo12:armor_vdso_host_gtod]",
    "  blr x17",
    "  cbnz x0, 12f",
    "  ldp x9, x10, [sp]",
    ".globl armor_vdso_x64_gtod_flt_lo",
    ".hidden armor_vdso_x64_gtod_flt_lo",
    "armor_vdso_x64_gtod_flt_lo:",
    "  stp x9, x10, [x26]",
    "12:",
    "  ldr x17, [sp, #16]",
    "  ldr x16, [x17]",
    ".globl armor_vdso_x64_gtod_flt_hi",
    ".hidden armor_vdso_x64_gtod_flt_hi",
    "armor_vdso_x64_gtod_flt_hi:",
    "  add x17, x17, #8",
    "  mov sp, x17",
    "  mov x8, x0",
    "  ldr x30, [x28, #{w_glue_ret}]",
    "  br x30",
    ".globl armor_vdso_x64_gtod_fixup",
    ".hidden armor_vdso_x64_gtod_fixup",
    "armor_vdso_x64_gtod_fixup:",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "19:",
    "  adrp x16, armor_vdso_guest_base",
    "  ldr x16, [x16, :lo12:armor_vdso_guest_base]",
    "  add x16, x16, #{off_x64_gtod}",
    "  ldr x30, [x28, #{w_glue_poll}]",
    "  br x30",
    ".size armor_vdso_x64_gtod, . - armor_vdso_x64_gtod",

    ".balign 16",
    ".globl armor_vdso_x64_time",
    ".hidden armor_vdso_x64_time",
    ".type armor_vdso_x64_time, %function",
    "armor_vdso_x64_time:",
    "  ldr x17, [x28, #{w_poll}]",
    "  cbnz x17, 29f",
    "  cbz x26, 21f",
    "  add x17, x26, #8",
    "  lsr x17, x17, #47",
    "  cbnz x17, 29f",
    "21:",
    "  mov x16, sp",
    "  ldr x17, [x28, #{host_sp}]",
    "  sub sp, x17, #32",
    "  str x16, [sp, #16]",
    "  mov x0, xzr",
    "  mov x1, sp",
    "  adrp x17, armor_vdso_host_cg",
    "  ldr x17, [x17, :lo12:armor_vdso_host_cg]",
    "  blr x17",
    "  cbnz x0, armor_vdso_x64_time_fixup",
    "  ldr x9, [sp]",
    "  cbz x26, 22f",
    ".globl armor_vdso_x64_time_flt_lo",
    ".hidden armor_vdso_x64_time_flt_lo",
    "armor_vdso_x64_time_flt_lo:",
    "  str x9, [x26]",
    "22:",
    "  ldr x17, [sp, #16]",
    "  ldr x16, [x17]",
    ".globl armor_vdso_x64_time_flt_hi",
    ".hidden armor_vdso_x64_time_flt_hi",
    "armor_vdso_x64_time_flt_hi:",
    "  add x17, x17, #8",
    "  mov sp, x17",
    "  mov x8, x9",
    "  ldr x30, [x28, #{w_glue_ret}]",
    "  br x30",
    ".globl armor_vdso_x64_time_fixup",
    ".hidden armor_vdso_x64_time_fixup",
    "armor_vdso_x64_time_fixup:",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "29:",
    "  adrp x16, armor_vdso_guest_base",
    "  ldr x16, [x16, :lo12:armor_vdso_guest_base]",
    "  add x16, x16, #{off_x64_time}",
    "  ldr x30, [x28, #{w_glue_poll}]",
    "  br x30",
    ".size armor_vdso_x64_time, . - armor_vdso_x64_time",

    ".balign 16",
    ".globl armor_vdso_i386_cg",
    ".hidden armor_vdso_i386_cg",
    ".type armor_vdso_i386_cg, %function",
    "armor_vdso_i386_cg:",
    "  ldr x17, [x28, #{w_poll}]",
    "  cbnz x17, 39f",
    "  add x17, x19, #12",
    "  lsr x17, x17, #32",
    "  cbnz x17, 39f",
    "  mov x16, sp",
    "  ldr x17, [x28, #{host_sp}]",
    "  sub sp, x17, #32",
    "  str x16, [sp, #16]",
    ".globl armor_vdso_i386_cg_flt_lo",
    ".hidden armor_vdso_i386_cg_flt_lo",
    "armor_vdso_i386_cg_flt_lo:",
    "  ldrsw x0, [x19, #4]",
    "  ldr w16, [x19, #8]",
    "  cbz w16, armor_vdso_i386_cg_fixup",
    "  add x17, x16, #8",
    "  lsr x17, x17, #32",
    "  cbnz x17, armor_vdso_i386_cg_fixup",
    "  str x16, [sp, #24]",
    "  mov x1, sp",
    "  adrp x17, armor_vdso_host_cg",
    "  ldr x17, [x17, :lo12:armor_vdso_host_cg]",
    "  blr x17",
    "  cbnz x0, 32f",
    "  ldr x16, [sp, #24]",
    "  ldp x9, x10, [sp]",
    "  stp w9, w10, [x16]",
    "32:",
    "  ldr w16, [x19]",
    ".globl armor_vdso_i386_cg_flt_hi",
    ".hidden armor_vdso_i386_cg_flt_hi",
    "armor_vdso_i386_cg_flt_hi:",
    "  add w19, w19, #4",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "  mov w8, w0",
    "  ldr x30, [x28, #{w_glue_ret}]",
    "  br x30",
    ".globl armor_vdso_i386_cg_fixup",
    ".hidden armor_vdso_i386_cg_fixup",
    "armor_vdso_i386_cg_fixup:",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "39:",
    "  adrp x16, armor_vdso_guest_base",
    "  ldr x16, [x16, :lo12:armor_vdso_guest_base]",
    "  add x16, x16, #{off_i386_cg}",
    "  ldr x30, [x28, #{w_glue_poll}]",
    "  br x30",
    ".size armor_vdso_i386_cg, . - armor_vdso_i386_cg",

    ".balign 16",
    ".globl armor_vdso_i386_cg64",
    ".hidden armor_vdso_i386_cg64",
    ".type armor_vdso_i386_cg64, %function",
    "armor_vdso_i386_cg64:",
    "  ldr x17, [x28, #{w_poll}]",
    "  cbnz x17, 49f",
    "  add x17, x19, #12",
    "  lsr x17, x17, #32",
    "  cbnz x17, 49f",
    "  mov x16, sp",
    "  ldr x17, [x28, #{host_sp}]",
    "  sub sp, x17, #32",
    "  str x16, [sp, #16]",
    ".globl armor_vdso_i386_cg64_flt_lo",
    ".hidden armor_vdso_i386_cg64_flt_lo",
    "armor_vdso_i386_cg64_flt_lo:",
    "  ldrsw x0, [x19, #4]",
    "  ldr w16, [x19, #8]",
    "  cbz w16, armor_vdso_i386_cg64_fixup",
    "  add x17, x16, #16",
    "  lsr x17, x17, #32",
    "  cbnz x17, armor_vdso_i386_cg64_fixup",
    "  str x16, [sp, #24]",
    "  mov x1, sp",
    "  adrp x17, armor_vdso_host_cg",
    "  ldr x17, [x17, :lo12:armor_vdso_host_cg]",
    "  blr x17",
    "  cbnz x0, 42f",
    "  ldr x16, [sp, #24]",
    "  ldp x9, x10, [sp]",
    "  stp x9, x10, [x16]",
    "42:",
    "  ldr w16, [x19]",
    ".globl armor_vdso_i386_cg64_flt_hi",
    ".hidden armor_vdso_i386_cg64_flt_hi",
    "armor_vdso_i386_cg64_flt_hi:",
    "  add w19, w19, #4",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "  mov w8, w0",
    "  ldr x30, [x28, #{w_glue_ret}]",
    "  br x30",
    ".globl armor_vdso_i386_cg64_fixup",
    ".hidden armor_vdso_i386_cg64_fixup",
    "armor_vdso_i386_cg64_fixup:",
    "  ldr x17, [sp, #16]",
    "  mov sp, x17",
    "49:",
    "  adrp x16, armor_vdso_guest_base",
    "  ldr x16, [x16, :lo12:armor_vdso_guest_base]",
    "  add x16, x16, #{off_i386_cg64}",
    "  ldr x30, [x28, #{w_glue_poll}]",
    "  br x30",
    ".size armor_vdso_i386_cg64, . - armor_vdso_i386_cg64",

    w_poll = const off(W_POLL),
    host_sp = const state::HOST_SP,
    w_glue_ret = const off(W_GLUE_RET),
    w_glue_poll = const off(W_GLUE_POLL),
    off_x64_cg = const vdso::X64_CLOCK_GETTIME,
    off_x64_gtod = const vdso::X64_GETTIMEOFDAY,
    off_x64_time = const vdso::X64_TIME,
    off_i386_cg = const vdso::I386_CLOCK_GETTIME,
    off_i386_cg64 = const vdso::I386_CLOCK_GETTIME64,
);

unsafe extern "C" {
    static armor_vdso_host_cg: AtomicU64;
    static armor_vdso_host_gtod: AtomicU64;
    static armor_vdso_guest_base: AtomicU64;

    fn armor_vdso_x64_cg();
    fn armor_vdso_x64_cg_flt_lo();
    fn armor_vdso_x64_cg_flt_hi();
    fn armor_vdso_x64_cg_fixup();

    fn armor_vdso_x64_gtod();
    fn armor_vdso_x64_gtod_flt_lo();
    fn armor_vdso_x64_gtod_flt_hi();
    fn armor_vdso_x64_gtod_fixup();

    fn armor_vdso_x64_time();
    fn armor_vdso_x64_time_flt_lo();
    fn armor_vdso_x64_time_flt_hi();
    fn armor_vdso_x64_time_fixup();

    fn armor_vdso_i386_cg();
    fn armor_vdso_i386_cg_flt_lo();
    fn armor_vdso_i386_cg_flt_hi();
    fn armor_vdso_i386_cg_fixup();

    fn armor_vdso_i386_cg64();
    fn armor_vdso_i386_cg64_flt_lo();
    fn armor_vdso_i386_cg64_flt_hi();
    fn armor_vdso_i386_cg64_fixup();
}

/// Resolve an exported symbol from Linux's host ARM64 vDSO (`AT_SYSINFO_EHDR`).
fn resolve_host_vdso(ehdr: u64, want: &[u8]) -> Option<u64> {
    if ehdr == 0 {
        return None;
    }
    let base = ehdr as *const u8;
    let rd16 = |o: usize| {
        // SAFETY: `ehdr` is the kernel-mapped read-only host ELF64 vDSO; header/phdr/dynamic offsets lie within it.
        unsafe { core::ptr::read_unaligned(base.add(o) as *const u16) }
    };
    let rd32 = |o: usize| {
        // SAFETY: `ehdr` is the kernel-mapped read-only host ELF64 vDSO; header/phdr/dynamic offsets lie within it.
        unsafe { core::ptr::read_unaligned(base.add(o) as *const u32) }
    };
    let rd64 = |o: usize| {
        // SAFETY: `ehdr` is the kernel-mapped read-only host ELF64 vDSO; header/phdr/dynamic offsets lie within it.
        unsafe { core::ptr::read_unaligned(base.add(o) as *const u64) }
    };
    // SAFETY: `ehdr` is a mapped ELF64 vDSO header of at least 64 bytes.
    if unsafe { core::slice::from_raw_parts(base, 5) } != [0x7f, b'E', b'L', b'F', 2] {
        return None;
    }
    let phoff = rd64(32) as usize;
    let phent = rd16(54) as usize;
    let phnum = rd16(56) as usize;
    if phent < 56 || phnum == 0 || phnum > 32 {
        return None;
    }
    let mut load_vaddr = None;
    let mut dyn_off = None;
    for i in 0..phnum {
        let p = phoff + i * phent;
        let ty = rd32(p);
        if ty == 1 && load_vaddr.is_none() {
            load_vaddr = Some(rd64(p + 16));
        } else if ty == 2 {
            dyn_off = Some(rd64(p + 8) as usize);
        }
    }
    let bias = ehdr.wrapping_sub(load_vaddr?);
    let mut off_d = dyn_off?;
    let (mut symtab, mut strtab, mut hash, mut syment) = (0u64, 0u64, 0u64, 24usize);
    for _ in 0..64 {
        let tag = rd64(off_d);
        let val = rd64(off_d + 8);
        if tag == 0 {
            break;
        }
        match tag {
            4 => hash = val,
            5 => strtab = val,
            6 => symtab = val,
            11 => syment = val as usize,
            _ => {}
        }
        off_d += 16;
    }
    if symtab == 0 || strtab == 0 || hash == 0 || syment < 24 {
        return None;
    }
    let ptr = |v: u64| if v < ehdr { bias.wrapping_add(v) } else { v };
    let sym_p = ptr(symtab) as *const u8;
    let str_p = ptr(strtab) as *const u8;
    let hash_p = ptr(hash) as *const u32;
    // SAFETY: `DT_HASH` begins with `[nbucket, nchain]`.
    let nsym = unsafe { core::ptr::read_unaligned(hash_p.add(1)) } as usize;
    for i in 1..nsym.min(256) {
        // SAFETY: `i < nsym` inside the kernel vDSO's `.dynsym` (`syment >= 24`).
        let (st_name, st_shndx, st_value) = unsafe {
            let s = sym_p.add(i * syment);
            (
                core::ptr::read_unaligned(s as *const u32) as usize,
                core::ptr::read_unaligned(s.add(6) as *const u16),
                core::ptr::read_unaligned(s.add(8) as *const u64),
            )
        };
        if st_shndx == 0 || st_value == 0 {
            continue;
        }
        // SAFETY: `st_name` is a NUL-terminated string inside the kernel vDSO `.dynstr`.
        let matched = unsafe {
            let name_ptr = str_p.add(st_name);
            let mut ok = true;
            for (k, &b) in want.iter().enumerate() {
                if *name_ptr.add(k) != b {
                    ok = false;
                    break;
                }
            }
            ok && *name_ptr.add(want.len()) == 0
        };
        if matched {
            return Some(bias.wrapping_add(st_value));
        }
    }
    None
}

/// Enable native host-vDSO trampolines for `vdso_base` when the host kernel
/// exposes `__kernel_clock_gettime` and tracing is off.
pub fn init(vdso_base: u64, i386: bool, strace: bool) {
    if vdso_base == 0 || strace {
        return;
    }
    // SAFETY: `getauxval` reads process auxiliary vector.
    let host_ehdr = unsafe { libc::getauxval(libc::AT_SYSINFO_EHDR) };
    let Some(cg) = resolve_host_vdso(host_ehdr, b"__kernel_clock_gettime") else {
        return;
    };
    let gtod = resolve_host_vdso(host_ehdr, b"__kernel_gettimeofday").unwrap_or(0);
    // SAFETY: static BSS slots written once at process startup before guest threads run.
    unsafe {
        armor_vdso_host_cg.store(cg, Ordering::Relaxed);
        armor_vdso_host_gtod.store(gtod, Ordering::Relaxed);
        armor_vdso_guest_base.store(vdso_base, Ordering::Relaxed);
    }
    HAS_GTOD.store(gtod != 0, Ordering::Relaxed);
    VDSO_I386.store(i386, Ordering::Relaxed);
    VDSO_BASE.store(vdso_base, Ordering::Release);
}

/// Disable native vDSO hooks if the guest unmaps or changes protections on its vDSO page.
pub fn on_map_change(lo: u64, hi: u64) {
    let base = VDSO_BASE.load(Ordering::Acquire);
    if base != 0 && lo < base + vdso::SIZE as u64 && hi > base {
        VDSO_BASE.store(0, Ordering::Release);
        super::cache().invalidate(None, base, base + vdso::SIZE as u64);
    }
}

/// Fast check called by `LinuxHost::is_native`.
#[inline]
pub fn is_native(rip: u64) -> bool {
    let base = VDSO_BASE.load(Ordering::Relaxed);
    if base == 0 || rip < base || rip >= base + vdso::SIZE as u64 {
        return false;
    }
    handler_for(rip, base).is_some()
}

#[derive(Clone, Copy)]
enum Entry {
    X64ClockGettime,
    X64Gettimeofday,
    X64Time,
    I386ClockGettime,
    I386ClockGettime64,
}

fn classify(rip: u64, base: u64) -> Option<Entry> {
    let off = rip.checked_sub(base)?;
    if VDSO_I386.load(Ordering::Relaxed) {
        match off {
            vdso::I386_CLOCK_GETTIME => Some(Entry::I386ClockGettime),
            vdso::I386_CLOCK_GETTIME64 => Some(Entry::I386ClockGettime64),
            _ => None,
        }
    } else {
        match off {
            vdso::X64_CLOCK_GETTIME => Some(Entry::X64ClockGettime),
            vdso::X64_GETTIMEOFDAY if HAS_GTOD.load(Ordering::Relaxed) => {
                Some(Entry::X64Gettimeofday)
            }
            vdso::X64_TIME => Some(Entry::X64Time),
            _ => None,
        }
    }
}

fn handler_for(rip: u64, base: u64) -> Option<u64> {
    Some(match classify(rip, base)? {
        Entry::X64ClockGettime => armor_vdso_x64_cg as *const () as u64,
        Entry::X64Gettimeofday => armor_vdso_x64_gtod as *const () as u64,
        Entry::X64Time => armor_vdso_x64_time as *const () as u64,
        Entry::I386ClockGettime => armor_vdso_i386_cg as *const () as u64,
        Entry::I386ClockGettime64 => armor_vdso_i386_cg64 as *const () as u64,
    })
}

/// Fault-handler fixup for guest memory accesses inside the native vDSO stubs.
pub fn fixup(pc: u64) -> Option<u64> {
    let ranges: [(u64, u64, u64); 5] = [
        (
            armor_vdso_x64_cg_flt_lo as *const () as u64,
            armor_vdso_x64_cg_flt_hi as *const () as u64,
            armor_vdso_x64_cg_fixup as *const () as u64,
        ),
        (
            armor_vdso_x64_gtod_flt_lo as *const () as u64,
            armor_vdso_x64_gtod_flt_hi as *const () as u64,
            armor_vdso_x64_gtod_fixup as *const () as u64,
        ),
        (
            armor_vdso_x64_time_flt_lo as *const () as u64,
            armor_vdso_x64_time_flt_hi as *const () as u64,
            armor_vdso_x64_time_fixup as *const () as u64,
        ),
        (
            armor_vdso_i386_cg_flt_lo as *const () as u64,
            armor_vdso_i386_cg_flt_hi as *const () as u64,
            armor_vdso_i386_cg_fixup as *const () as u64,
        ),
        (
            armor_vdso_i386_cg64_flt_lo as *const () as u64,
            armor_vdso_i386_cg64_flt_hi as *const () as u64,
            armor_vdso_i386_cg64_fixup as *const () as u64,
        ),
    ];
    for (lo, hi, fix) in ranges {
        if pc >= lo && pc < hi {
            return Some(fix);
        }
    }
    None
}

/// Handle `Stop::Native { rip }` on the first call (linking IC/L1 to the fast
/// AArch64 trampoline) or on a slow-path fallback (null/bad pointer, non-null
/// timezone, poll). Returns `true` if handled (with `st.rip` advanced to the
/// guest return address), or `false` if `rip` is not a native vDSO entry.
///
/// # Safety
/// `st` is the calling thread's registered `CpuState`.
pub unsafe fn handle(
    p: &Process,
    cache: &Cache<LinuxHost>,
    st: *mut CpuState,
    rip: u64,
) -> Option<Result<(), u64>> {
    let base = VDSO_BASE.load(Ordering::Acquire);
    let kind = classify(rip, base)?;
    let handler = handler_for(rip, base)?;
    // SAFETY: `st` is the calling thread's own state.
    let s = unsafe { &mut *st };
    let site = core::mem::take(&mut s.exit_site);
    let linkable = (s.mxcsr & 0x1f80) == 0x1f80 && (s.eflags_sys & EFLAGS_TF) == 0;
    if linkable {
        // SAFETY: `st` is registered and `handler` is our native trampoline.
        unsafe {
            if site & 1 != 0 {
                cache.patch_ic_native(st, site & !1, rip, handler);
            } else if site != 0 {
                cache.link_native(st, site, rip, handler);
            } else {
                cache.fill_l1_native(st, rip, handler);
            }
        }
    } else if site & 1 != 0 {
        // SAFETY: `st` is registered and `site & !1` is an IC branch.
        unsafe { cache.disable_ic(st, site & !1) };
    }
    let to_ret = |r: Result<u64, i64>| match r {
        Ok(v) => v,
        Err(e) => (-e) as u64,
    };
    match kind {
        Entry::X64ClockGettime => {
            s.gpr[r64::RAX] = to_ret(p.clock_gettime(s.gpr[r64::RDI], s.gpr[r64::RSI]));
            let mut ret = [0u8; 8];
            if mem::read(s.gpr[r64::RSP], &mut ret).is_err() {
                return Some(Err(s.gpr[r64::RSP]));
            }
            s.gpr[r64::RSP] = s.gpr[r64::RSP].wrapping_add(8);
            s.rip = u64::from_le_bytes(ret);
            // SAFETY: `st` is this thread's registered state; pop the caller's RAS frame.
            unsafe { armor_runtime::thread::pop_ras_if(st, s.rip) };
            Some(Ok(()))
        }
        Entry::X64Gettimeofday => {
            let r = if s.gpr[r64::RSI] == 0 {
                p.gettimeofday(s.gpr[r64::RDI])
            } else {
                // Non-null timezone: invoke host syscall directly.
                let mut tv = [0u8; 16];
                let mut tz = [0u8; 8];
                // SAFETY: local stack buffers.
                let rv = unsafe {
                    super::host::sys(
                        libc::SYS_gettimeofday,
                        [
                            if s.gpr[r64::RDI] != 0 {
                                tv.as_mut_ptr() as u64
                            } else {
                                0
                            },
                            tz.as_mut_ptr() as u64,
                            0,
                            0,
                            0,
                            0,
                        ],
                    )
                };
                if crate::abi::is_err(rv) {
                    Err(-(rv as i64))
                } else {
                    if s.gpr[r64::RDI] != 0
                        && let Err(e) = mem::write(s.gpr[r64::RDI], &tv)
                    {
                        Err(e)
                    } else if let Err(e) = mem::write(s.gpr[r64::RSI], &tz) {
                        Err(e)
                    } else {
                        Ok(0)
                    }
                }
            };
            s.gpr[r64::RAX] = to_ret(r);
            let mut ret = [0u8; 8];
            if mem::read(s.gpr[r64::RSP], &mut ret).is_err() {
                return Some(Err(s.gpr[r64::RSP]));
            }
            s.gpr[r64::RSP] = s.gpr[r64::RSP].wrapping_add(8);
            s.rip = u64::from_le_bytes(ret);
            // SAFETY: `st` is this thread's registered state; pop the caller's RAS frame.
            unsafe { armor_runtime::thread::pop_ras_if(st, s.rip) };
            Some(Ok(()))
        }
        Entry::X64Time => {
            s.gpr[r64::RAX] = to_ret(p.time(s.gpr[r64::RDI]));
            let mut ret = [0u8; 8];
            if mem::read(s.gpr[r64::RSP], &mut ret).is_err() {
                return Some(Err(s.gpr[r64::RSP]));
            }
            s.gpr[r64::RSP] = s.gpr[r64::RSP].wrapping_add(8);
            s.rip = u64::from_le_bytes(ret);
            // SAFETY: `st` is this thread's registered state; pop the caller's RAS frame.
            unsafe { armor_runtime::thread::pop_ras_if(st, s.rip) };
            Some(Ok(()))
        }
        Entry::I386ClockGettime | Entry::I386ClockGettime64 => {
            let esp = s.esp();
            let mut frame = [0u8; 12];
            if mem::read(u64::from(esp), &mut frame).is_err() {
                return Some(Err(u64::from(esp)));
            }
            let ret_eip = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
            let clk =
                u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as i32 as i64 as u64;
            let tp = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]) as u64;
            let r = if matches!(kind, Entry::I386ClockGettime64) {
                p.clock_gettime(clk, tp)
            } else {
                let mut ts = [0u8; 16];
                // SAFETY: writes one timespec into `ts`.
                let rv = unsafe {
                    super::host::sys(
                        libc::SYS_clock_gettime,
                        [clk, ts.as_mut_ptr() as u64, 0, 0, 0, 0],
                    )
                };
                if crate::abi::is_err(rv) {
                    Err(-(rv as i64))
                } else {
                    mem::write(tp, &crate::abi::i386::timespec64_to_32(&ts)).map(|()| 0)
                }
            };
            s.gpr[r64::RAX] = to_ret(r) & 0xffff_ffff;
            s.set_esp(esp.wrapping_add(4));
            s.rip = u64::from(ret_eip);
            // SAFETY: `st` is this thread's registered state; pop the caller's RAS frame.
            unsafe { armor_runtime::thread::pop_ras_if(st, s.rip) };
            Some(Ok(()))
        }
    }
}
