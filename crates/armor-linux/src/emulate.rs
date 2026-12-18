//! Host-emulated instructions (`docs/linux-elf.md` §6.5): valid x86
//! instructions `armor-core` doesn't translate for Linux guests. The run
//! loop meets them as `Stop::Translate` at their address (a region ends
//! before an unsupported instruction), emulates them on `CpuState` here,
//! steps over them and continues.
//!
//! Only i386 (`Mode::X86`, [`try_emulate32`]) needs it now: `mov Sreg, r/m`
//! to `%gs`/`%fs` (32-bit glibc installs its TLS with `set_thread_area` then
//! `movw %ax, %gs`) takes the selector's base from the thread's TLS GDT
//! slots (`abi::i386::Tls`); `mov r/m, Sreg` reads the thread's selectors
//! (`__USER32_CS` 0x23, `__USER32_DS` 0x2b for the flat ones) if the core
//! ever stops at one.
//!
//! The x86-64 cases Wine hits (`mov r/m, Sreg`, `mov DS/ES/SS, r/m`,
//! `iretq`) were emulated here until `armor-core` translated them for
//! `Options::linux_syscall`; `core_translates_wines_x64_segment_ops`
//! checks the core keeps doing so.

use armor_core::state::CpuState;

struct Prefixes {
    /// i386: no REX (0x40–0x4f are `inc`/`dec`), `[disp32]` is absolute,
    /// ESP lives in `gpr[X86_ESP]`, addresses wrap at 32 bits.
    mode32: bool,
    len: usize,
    opsize16: bool,
    addr32: bool,
    /// `fs:` (0) or `gs:` (1) override.
    seg: Option<usize>,
    rex: u8,
}

fn prefixes_in(b: &[u8], mode32: bool) -> Prefixes {
    let mut p = Prefixes {
        mode32,
        len: 0,
        opsize16: false,
        addr32: false,
        seg: None,
        rex: 0,
    };
    while let Some(&c) = b.get(p.len) {
        match c {
            0x66 => p.opsize16 = true,
            0x67 => p.addr32 = true,
            0x64 => p.seg = Some(0),
            0x65 => p.seg = Some(1),
            0xf2 | 0xf3 | 0x2e | 0x36 | 0x3e | 0x26 => {}
            _ => break,
        }
        p.len += 1;
    }
    if let Some(&r) = b.get(p.len)
        && !mode32
        && (0x40..=0x4f).contains(&r)
    {
        p.rex = r;
        p.len += 1;
    }
    p
}

fn disp(b: &[u8], at: usize, n: usize) -> Option<i64> {
    Some(match n {
        0 => 0,
        1 => i64::from(*b.get(at)? as i8),
        _ => i64::from(i32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?)),
    })
}

/// GPR `i` as an address register (i386: ESP is `gpr[X86_ESP]`; `gpr[4]`
/// holds Armor's host stack there).
fn gpr(st: &CpuState, i: usize, mode32: bool) -> u64 {
    if mode32 {
        let i = if i == 4 {
            armor_core::state::X86_ESP
        } else {
            i
        };
        st.gpr[i] & 0xffff_ffff
    } else {
        st.gpr[i]
    }
}

/// Effective address of the ModRM memory operand at `b[m]` (the ModRM
/// byte). Returns `(address before RIP adjustment, bytes after ModRM,
/// rip_relative)`.
fn modrm_mem(st: &CpuState, b: &[u8], m: usize, p: &Prefixes) -> Option<(u64, usize, bool)> {
    let modrm = *b.get(m)?;
    let (md, rm) = (modrm >> 6, modrm & 7);
    let rexb = usize::from(p.rex & 1) << 3;
    let rexx = usize::from((p.rex >> 1) & 1) << 3;
    let mut used = 0;
    let mut addr: u64;
    let mut riprel = false;
    if rm == 4 {
        let sib = *b.get(m + 1)?;
        used += 1;
        let scale = 1u64 << (sib >> 6);
        let index = usize::from((sib >> 3) & 7) | rexx;
        let base = usize::from(sib & 7) | rexb;
        addr = if sib & 7 == 5 && md == 0 {
            let d = disp(b, m + 2, 4)?;
            used += 4;
            d as u64
        } else {
            gpr(st, base, p.mode32)
        };
        if index != 4 {
            addr = addr.wrapping_add(gpr(st, index, p.mode32).wrapping_mul(scale));
        }
    } else if rm == 5 && md == 0 {
        let d = disp(b, m + 1, 4)?;
        used += 4;
        addr = d as u64; // 64-bit: + next RIP, added by the caller
        riprel = !p.mode32;
    } else {
        addr = gpr(st, usize::from(rm) | rexb, p.mode32);
    }
    let n = match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    addr = addr.wrapping_add(disp(b, m + 1 + used, n)? as u64);
    used += n;
    Some((addr, used, riprel))
}

/// An i386 thread's segment state for [`try_emulate32`].
#[derive(Debug)]
pub struct Seg32<'a> {
    /// Current `%fs`, `%gs` selectors.
    pub sel: &'a mut [u16; 2],
    pub tls: &'a crate::abi::i386::Tls,
}

/// The i386 (`Mode::X86`) host-emulated instructions: `mov Sreg, r/m16`
/// to FS/GS and `mov r/m, Sreg`. Returns whether one ran.
pub fn try_emulate32(
    st: &mut CpuState,
    bytes: &[u8],
    seg: Seg32<'_>,
    load: impl Fn(u64, &mut [u8]) -> bool,
    store16: impl Fn(u64, u16) -> bool,
) -> bool {
    let p = prefixes_in(bytes, true);
    // iret (32-bit operand size, same privilege: Wine's i386 syscall
    // dispatcher returns to user code with it): pop EIP, CS, EFLAGS.
    if bytes.get(p.len) == Some(&0xcf) && !p.opsize16 {
        let esp = u64::from(st.esp());
        let mut b = [0u8; 12];
        if !load(esp, &mut b) {
            return false;
        }
        let w = |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        st.rip = u64::from(w(0));
        // User-writable flags: the arithmetic ones, DF, TF, NT, AC, ID.
        crate::abi::x86_64::set_rflags(
            st,
            u64::from(w(2)),
            (1 << 8) | (1 << 14) | (1 << 18) | (1 << 21),
        );
        st.set_esp((esp + 12) as u32);
        return true;
    }
    let (Some(&op), Some(&modrm)) = (bytes.get(p.len), bytes.get(p.len + 1)) else {
        return false;
    };
    let m = p.len + 1;
    let sreg = (modrm >> 3) & 7;
    // Memory operand address (32-bit), and the instruction length.
    let mem = |st: &CpuState| -> Option<(u64, u64)> {
        let (a, used, _) = modrm_mem(st, bytes, m, &p)?;
        let mut a = a & 0xffff_ffff;
        if let Some(s) = p.seg {
            a = a.wrapping_add(st.seg_base[s]) & 0xffff_ffff;
        }
        Some((a, (m + 1 + used) as u64))
    };
    match op {
        // mov Sreg, r/m16 (FS = 4, GS = 5)
        0x8e if sreg == 4 || sreg == 5 => {
            let (sel, len) = if modrm >> 6 == 3 {
                (gpr(st, usize::from(modrm & 7), true) as u16, (m + 1) as u64)
            } else {
                let Some((a, len)) = mem(st) else {
                    return false;
                };
                let mut v = [0u8; 2];
                if !load(a, &mut v) {
                    return false;
                }
                (u16::from_le_bytes(v), len)
            };
            let i = usize::from(sreg == 5);
            // `armor-core` shows %gs as 0x2b, so code that saved and now
            // restores %gs (Wine's dispatcher) loads 0x2b: keep the real one.
            let sel = if i == 1 && sel == 0x2b {
                seg.sel[1]
            } else {
                sel
            };
            let Some(base) = seg.tls.base_for_selector(sel) else {
                return false; // #GP: an unknown selector
            };
            st.seg_base[i] = base;
            seg.sel[i] = sel;
            st.rip = (st.rip + len) & 0xffff_ffff;
            true
        }
        // mov r/m, Sreg
        0x8c => {
            let value = match sreg {
                1 => 0x23,
                0 | 2 | 3 => 0x2b,
                4 => seg.sel[0],
                5 => seg.sel[1],
                _ => return false,
            };
            if modrm >> 6 == 3 {
                let r = usize::from(modrm & 7);
                let r = if r == 4 {
                    armor_core::state::X86_ESP
                } else {
                    r
                };
                st.gpr[r] = if p.opsize16 {
                    (st.gpr[r] & !0xffff) | u64::from(value)
                } else {
                    u64::from(value)
                };
                st.rip = (st.rip + (m + 1) as u64) & 0xffff_ffff;
                return true;
            }
            let Some((a, len)) = mem(st) else {
                return false;
            };
            if !store16(a, value) {
                return false;
            }
            st.rip = (st.rip + len) & 0xffff_ffff;
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i386_gs_tls_loads_and_reads() {
        use crate::abi::i386::{Tls, UserDesc};
        use armor_core::state::X86_ESP;
        let mut tls = Tls::default();
        tls.set(UserDesc {
            entry_number: u32::MAX,
            base_addr: 0xf7d0_0000,
            limit: 0xfffff,
            flags: 0x51,
        })
        .unwrap();
        let mut sel = [0u16; 2];
        let mut st = at(0x0804_8000);
        st.gpr[0] = 0x63; // eax = (12 << 3) | 3
        // 8e e8 = mov %eax, %gs
        let ok = try_emulate32(
            &mut st,
            &[0x8e, 0xe8],
            Seg32 {
                sel: &mut sel,
                tls: &tls,
            },
            |_, _| false,
            |_, _| false,
        );
        assert!(ok);
        assert_eq!(
            (st.seg_base[1], sel[1], st.rip),
            (0xf7d0_0000, 0x63, 0x0804_8002)
        );
        // 8c e8 = mov %gs, %eax reads it back; 8c c8 = mov %cs, %eax.
        st.gpr[0] = 0;
        assert!(try_emulate32(
            &mut st,
            &[0x8c, 0xe8],
            Seg32 {
                sel: &mut sel,
                tls: &tls
            },
            |_, _| false,
            |_, _| false
        ));
        assert_eq!(st.gpr[0], 0x63);
        assert!(try_emulate32(
            &mut st,
            &[0x8c, 0xc8],
            Seg32 {
                sel: &mut sel,
                tls: &tls
            },
            |_, _| false,
            |_, _| false
        ));
        assert_eq!(st.gpr[0], 0x23);
        // mov 4(%esp), %gs: ESP is gpr[X86_ESP], not gpr[4] (the host stack).
        st.gpr[4] = 0xdead_0000_0000;
        st.gpr[X86_ESP] = 0xffbf_0000;
        let load = |a: u64, out: &mut [u8]| {
            assert_eq!(a, 0xffbf_0004);
            out.copy_from_slice(&0x63u16.to_le_bytes());
            true
        };
        st.seg_base[1] = 0;
        assert!(try_emulate32(
            &mut st,
            &[0x8e, 0x6c, 0x24, 0x04],
            Seg32 {
                sel: &mut sel,
                tls: &tls
            },
            load,
            |_, _| false
        ));
        assert_eq!(st.seg_base[1], 0xf7d0_0000);
        // An unknown selector is #GP: not emulated.
        st.gpr[0] = 0x7b;
        assert!(!try_emulate32(
            &mut st,
            &[0x8e, 0xe8],
            Seg32 {
                sel: &mut sel,
                tls: &tls
            },
            |_, _| false,
            |_, _| false
        ));
        // 0x40 is `inc %eax` in 32-bit mode, not a REX prefix.
        assert!(!try_emulate32(
            &mut st,
            &[0x40, 0x8c, 0xe8],
            Seg32 {
                sel: &mut sel,
                tls: &tls
            },
            |_, _| false,
            |_, _| false
        ));
    }

    #[test]
    fn i386_wine_dispatcher_return() {
        use crate::abi::i386::{Tls, UserDesc};
        use armor_core::state::X86_ESP;
        let mut tls = Tls::default();
        tls.set(UserDesc {
            entry_number: u32::MAX,
            base_addr: 0xf7d0_0000,
            limit: 0xfffff,
            flags: 0x51,
        })
        .unwrap();
        let mut sel = [0u16, 0x63];
        let mut st = at(0xefcd_0013);
        st.seg_base[1] = 0xf7d0_0000;
        // mov 0x1a(%ebx), %gs with the saved value 0x2b (the core's read).
        st.gpr[3] = 0x1000;
        let mem = |a: u64, out: &mut [u8]| {
            if a == 0x101a {
                out.copy_from_slice(&0x2bu16.to_le_bytes());
                true
            } else if a == 0x2000 {
                // iret frame: eip, cs, eflags
                out[..4].copy_from_slice(&0x0804_9000u32.to_le_bytes());
                out[4..8].copy_from_slice(&0x23u32.to_le_bytes());
                out[8..12].copy_from_slice(&0x0000_0246u32.to_le_bytes());
                true
            } else {
                false
            }
        };
        fn seg<'a>(sel: &'a mut [u16; 2], tls: &'a Tls) -> Seg32<'a> {
            Seg32 { sel, tls }
        }
        assert!(try_emulate32(
            &mut st,
            &[0x8e, 0x6b, 0x1a],
            seg(&mut sel, &tls),
            mem,
            |_, _| false
        ));
        assert_eq!(
            (sel[1], st.seg_base[1], st.rip),
            (0x63, 0xf7d0_0000, 0xefcd_0016)
        );
        st.gpr[X86_ESP] = 0x2000;
        assert!(try_emulate32(
            &mut st,
            &[0xcf],
            seg(&mut sel, &tls),
            mem,
            |_, _| false
        ));
        assert_eq!((st.rip, st.esp()), (0x0804_9000, 0x200c));
        assert_eq!(crate::abi::x86_64::rflags_image(&st) & 0xff, 0x46);
    }

    #[test]
    fn core_translates_wines_x64_segment_ops() {
        // movw %cs, rel(%rip) (ntdll start-up); mov %ss, %eax; mov %eax, %ds
        // (the syscall dispatcher); iretq (its full-context return).
        let seqs: [&[u8]; 4] = [
            &[0x66, 0x8c, 0x0d, 0x82, 0x8a, 0x07, 0x00, 0xc3],
            &[0x8c, 0xd0, 0xc3],
            &[0x8e, 0xd8, 0xc3],
            &[0x48, 0xcf],
        ];
        let linux = armor_core::Options {
            linux_syscall: true,
            ..armor_core::Options::default()
        };
        for b in seqs {
            assert!(
                armor_core::translate(b, 0x40_1000, &linux).is_ok(),
                "{b:02x?}"
            );
            assert!(
                armor_core::translate(b, 0x40_1000, &armor_core::Options::default()).is_ok(),
                "{b:02x?} should translate unconditionally"
            );
        }
    }

    fn at(rip: u64) -> CpuState {
        CpuState {
            rip,
            ..CpuState::default()
        }
    }
}
