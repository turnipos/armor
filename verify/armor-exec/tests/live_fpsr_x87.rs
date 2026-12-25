//! Bidirectional in-register `SSE <-> x87` FP arming under `Config::live_fpsr`
//! (WoW64, ARM64EC, Linux) — exact IEEE-754 sticky-flag preservation, isolation,
//! Checked-page compatibility, and zero-exit ping-pong microbenchmark.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::state::{Reason, X86_ESP};
use armor_core::{Mode, Options};
use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop, slice_fetch};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

const PS: usize = 16 << 10;
const RAX: usize = 0;
const RCX: usize = 1;
const RBX: usize = 3;
const RSP: usize = 4;

struct Mem {
    base: u64,
    len: usize,
}

impl Mem {
    fn new(len: usize) -> Self {
        // SAFETY: private anonymous RW mapping.
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(p as isize, -1);
        Self {
            base: p as u64,
            len,
        }
    }

    fn put(&self, off: u64, bytes: &[u8]) {
        assert!(off as usize + bytes.len() <= self.len);
        // SAFETY: within our private RW mapping.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.base + off) as *mut u8,
                bytes.len(),
            );
        }
    }

    fn put32(&self, off: u64, v: u32) {
        self.put(off, &v.to_le_bytes());
    }

    fn put64(&self, off: u64, v: u64) {
        self.put(off, &v.to_le_bytes());
    }

    fn get32(&self, off: u64) -> u32 {
        let mut b = [0u8; 4];
        // SAFETY: within our private RW mapping.
        unsafe {
            core::ptr::copy_nonoverlapping((self.base + off) as *const u8, b.as_mut_ptr(), 4);
        }
        u32::from_le_bytes(b)
    }

    fn get64(&self, off: u64) -> u64 {
        let mut b = [0u8; 8];
        // SAFETY: within our private RW mapping.
        unsafe {
            core::ptr::copy_nonoverlapping((self.base + off) as *const u8, b.as_mut_ptr(), 8);
        }
        u64::from_le_bytes(b)
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: mapping from `Mem::new`.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

#[inline]
fn set_hw_fpsr(val: u64) {
    // SAFETY: FPSR is writable at EL0.
    unsafe {
        core::arch::asm!("msr fpsr, {}", in(reg) val, options(nomem, nostack));
    }
}

#[inline]
fn read_hw_fpsr() -> u64 {
    let v: u64;
    // SAFETY: FPSR is readable at EL0.
    unsafe {
        core::arch::asm!("mrs {}, fpsr", out(reg) v, options(nomem, nostack));
    }
    v
}

/// 32-bit `Mode::X86` with `live_fpsr: true` (WoW64 configuration):
/// verifies exact preservation of all MXCSR sticky bits (`IE`/`DE`/`ZE`/`OE`/`UE`/`PE`),
/// strict isolation of x87 sticky bits (`DZC`/`OFC`/`UFC`/`IXC` never leak into MXCSR;
/// `IOC` folds into `x87_fsw.IE` only), distinct rounding modes (`x87_fcw.RC` vs
/// `MXCSR.RC`), and `FTZ`/`DAZ` vs x87 non-flush across `SSE -> x87 -> SSE` ping-pong.
#[test]
fn live_fpsr_x86_sse_x87_sticky_flags_isolation_and_rounding() {
    let data = Mem::new(2 * PS);
    let host_stack = Mem::new(4 * PS);
    // Guest linear address 0x0010_0000 maps to `data.base`.
    const DATA_GUEST: u32 = 0x0010_0000;
    let guest_base = data.base - u64::from(DATA_GUEST);

    let cfg = Config {
        arena_size: 1 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 2,
        opts: Options {
            mode: Mode::X86,
            guest_base,
            x87_fp_armed: true,
            in_region_loops: false,
            fuel_poll: false,
            ..Options::default()
        },
        smc: false,
        live_fpsr: true,
        check_fuel: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::new(), cfg).unwrap();
    let mut t = cache.attach().unwrap();

    const EIP: u64 = 0x0040_1000;
    // Memory layout at [ebx + off]:
    //  +0x00: f64 sse_a
    //  +0x08: f64 sse_b
    //  +0x10: f64 sse_out
    //  +0x18: f64 x87_a
    //  +0x20: f64 x87_b
    //  +0x28: f64 x87_out
    //  +0x30: u32 stmxcsr_out
    //  +0x34: u32 mode_sel (0 = div, 1 = mul)
    // Code layout:
    //  +0x00: main: call sse_op (+0x100); call x87_op (+0x140); call sse_read (+0x180); jmp +0x1c0 (end)
    //  +0x100: sse_op (SSE2): divsd or mulsd based on [ebx+0x34] -> [ebx+0x10]; ret
    //  +0x140: x87_op (pure x87): fld [ebx+0x18]; fdiv or fmul [ebx+0x20]; fstp [ebx+0x28]; ret
    //  +0x180: sse_read (SSE2): stmxcsr [ebx+0x30]; ret
    //  +0x1c0: end
    let mut code = vec![0x90u8; 0x1c0];
    #[rustfmt::skip]
    let main_div: &[u8] = &[
        0xe8, 0xfb, 0x00, 0x00, 0x00, // +0:  call +0x100 (5 + 0xfb = 0x100)
        0xe8, 0x36, 0x01, 0x00, 0x00, // +5:  call +0x140 (10 + 0x136 = 0x140)
        0xe8, 0x71, 0x01, 0x00, 0x00, // +10: call +0x180 (15 + 0x171 = 0x180)
        0xe9, 0xac, 0x01, 0x00, 0x00, // +15: jmp  +0x1c0 (20 + 0x1ac = 0x1c0)
    ];
    #[rustfmt::skip]
    let main_mul: &[u8] = &[
        0xe8, 0x0b, 0x01, 0x00, 0x00, // +0x20: call +0x130 (0x25 + 0x10b = 0x130)
        0xe8, 0x36, 0x01, 0x00, 0x00, // +0x25: call +0x160 (0x2a + 0x136 = 0x160)
        0xe8, 0x51, 0x01, 0x00, 0x00, // +0x2a: call +0x180 (0x2f + 0x151 = 0x180)
        0xe9, 0x8c, 0x01, 0x00, 0x00, // +0x2f: jmp  +0x1c0 (0x34 + 0x18c = 0x1c0)
    ];
    #[rustfmt::skip]
    let sse_div: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x03,       // movsd xmm0, [ebx]
        0xf2, 0x0f, 0x5e, 0x43, 0x08, // divsd xmm0, [ebx+8]
        0xf2, 0x0f, 0x11, 0x43, 0x10, // movsd [ebx+0x10], xmm0
        0xc3,                         // ret
    ];
    #[rustfmt::skip]
    let sse_mul: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x03,       // movsd xmm0, [ebx]
        0xf2, 0x0f, 0x59, 0x43, 0x08, // mulsd xmm0, [ebx+8]
        0xf2, 0x0f, 0x11, 0x43, 0x10, // movsd [ebx+0x10], xmm0
        0xc3,                         // ret
    ];
    #[rustfmt::skip]
    let x87_div: &[u8] = &[
        0xdd, 0x43, 0x18,             // fld qword [ebx+0x18]
        0xdc, 0x73, 0x20,             // fdiv qword [ebx+0x20]
        0xdd, 0x5b, 0x28,             // fstp qword [ebx+0x28]
        0xc3,                         // ret
    ];
    #[rustfmt::skip]
    let x87_mul: &[u8] = &[
        0xdd, 0x43, 0x18,             // fld qword [ebx+0x18]
        0xdc, 0x4b, 0x20,             // fmul qword [ebx+0x20]
        0xdd, 0x5b, 0x28,             // fstp qword [ebx+0x28]
        0xc3,                         // ret
    ];
    #[rustfmt::skip]
    let sse_read: &[u8] = &[
        0x0f, 0xae, 0x5b, 0x30,       // stmxcsr [ebx+0x30]
        0xc3,                         // ret
    ];
    code[..main_div.len()].copy_from_slice(main_div);
    code[0x20..0x20 + main_mul.len()].copy_from_slice(main_mul);
    code[0x100..0x100 + sse_div.len()].copy_from_slice(sse_div);
    code[0x130..0x130 + sse_mul.len()].copy_from_slice(sse_mul);
    code[0x140..0x140 + x87_div.len()].copy_from_slice(x87_div);
    code[0x160..0x160 + x87_mul.len()].copy_from_slice(x87_mul);
    code[0x180..0x180 + sse_read.len()].copy_from_slice(sse_read);

    let fetch = slice_fetch(EIP, &code);
    let end = EIP + 0x1c0;
    let host_sp = host_stack.base + (4 * PS) as u64 - 64;
    let guest_esp = DATA_GUEST + 0x1000;

    struct Case {
        name: &'static str,
        use_mul: bool,
        mxcsr_in: u32,
        fcw_in: u16,
        sse_a: f64,
        sse_b: f64,
        x87_a: f64,
        x87_b: f64,
        want_mxcsr: u32,
        want_fsw_ie: bool,
    }

    let cases = [
        // 1. SSE raises IE (0/0), x87 is exact (4/2) -> MXCSR has IE only, x87_fsw.IE == 0.
        Case {
            name: "sse_IE_preserved_x87_clean",
            use_mul: false,
            mxcsr_in: 0x1f80,
            fcw_in: 0x037f,
            sse_a: 0.0,
            sse_b: 0.0,
            x87_a: 4.0,
            x87_b: 2.0,
            want_mxcsr: 0x1f80 | 0x01,
            want_fsw_ie: false,
        },
        // 2. SSE raises ZE (1/0), x87 raises IXC (1/3) -> MXCSR has ZE only (x87 IXC must NOT leak!).
        Case {
            name: "sse_ZE_preserved_x87_IXC_isolated",
            use_mul: false,
            mxcsr_in: 0x1f80,
            fcw_in: 0x037f,
            sse_a: 1.0,
            sse_b: 0.0,
            x87_a: 1.0,
            x87_b: 3.0,
            want_mxcsr: 0x1f80 | 0x04,
            want_fsw_ie: false,
        },
        // 3. SSE raises OE|PE (1e300*1e300), x87 raises UFC|IXC (1e-300*1e-300) -> MXCSR has OE|PE only (no UE!).
        Case {
            name: "sse_OE_PE_preserved_x87_UFC_isolated",
            use_mul: true,
            mxcsr_in: 0x1f80,
            fcw_in: 0x037f,
            sse_a: 1e300,
            sse_b: 1e300,
            x87_a: 1e-300,
            x87_b: 1e-300,
            want_mxcsr: 0x1f80 | 0x08 | 0x20,
            want_fsw_ie: false,
        },
        // 4. SSE raises UE|PE (1e-300*1e-300), x87 raises OFC|IXC (1e300*1e300) -> MXCSR has UE|PE only (no OE!).
        Case {
            name: "sse_UE_PE_preserved_x87_OFC_isolated",
            use_mul: true,
            mxcsr_in: 0x1f80,
            fcw_in: 0x037f,
            sse_a: 1e-300,
            sse_b: 1e-300,
            x87_a: 1e300,
            x87_b: 1e300,
            want_mxcsr: 0x1f80 | 0x10 | 0x20,
            want_fsw_ie: false,
        },
        // 5. SSE is exact (4/2) with pre-seeded DE (0x02), x87 raises IOC (0/0) -> MXCSR keeps DE only, x87_fsw.IE == 1!
        Case {
            name: "sse_DE_preserved_x87_IOC_to_fsw_not_mxcsr",
            use_mul: false,
            mxcsr_in: 0x1f80 | 0x02,
            fcw_in: 0x037f,
            sse_a: 4.0,
            sse_b: 2.0,
            x87_a: 0.0,
            x87_b: 0.0,
            want_mxcsr: 0x1f80 | 0x02,
            want_fsw_ie: true,
        },
        // 6. SSE is exact (4/2), x87 raises DZC (1/0) -> MXCSR stays clean (0x1f80), x87_fsw.IE == 0.
        Case {
            name: "x87_DZC_never_leaks_to_mxcsr",
            use_mul: false,
            mxcsr_in: 0x1f80,
            fcw_in: 0x037f,
            sse_a: 4.0,
            sse_b: 2.0,
            x87_a: 1.0,
            x87_b: 0.0,
            want_mxcsr: 0x1f80,
            want_fsw_ie: false,
        },
        // 7. Distinct rounding modes + FTZ/DAZ in SSE vs non-flush RC=up in x87!
        //    MXCSR = 0xbf80 (FTZ=1, RC=down=01) + DAZ (0x40) -> 0xbfc0:
        //      1.0 / 3.0 rounds DOWN in SSE (0x3fd5555555555555), PE set.
        //    x87_fcw = 0x0b7f (RC=up=10):
        //      1.0 / 3.0 rounds UP in x87 (0x3fd5555555555556).
        Case {
            name: "distinct_rounding_and_ftz_daz",
            use_mul: false,
            mxcsr_in: 0xbfc0,
            fcw_in: 0x0b7f,
            sse_a: 1.0,
            sse_b: 3.0,
            x87_a: 1.0,
            x87_b: 3.0,
            want_mxcsr: 0xbfc0 | 0x20,
            want_fsw_ie: false,
        },
        // 8. Subnormal under FTZ/DAZ in SSE vs preserved subnormal in x87:
        //    SSE with FTZ|DAZ (0x9fc0): subnormal * 1.0 flushes to 0.0 (no UE/PE? DAZ flushes input to 0.0 -> exact 0.0!).
        //    x87 (FTZ=0, DAZ=0): subnormal * 1.0 preserves the exact subnormal!
        Case {
            name: "sse_daz_vs_x87_subnormal_preserved",
            use_mul: true,
            mxcsr_in: 0x9fc0,
            fcw_in: 0x037f,
            sse_a: f64::from_bits(1),
            sse_b: 1.0,
            x87_a: f64::from_bits(1),
            x87_b: 1.0,
            want_mxcsr: 0x9fc0,
            want_fsw_ie: false,
        },
    ];

    for c in &cases {
        set_hw_fpsr(0);
        data.put64(0x00, c.sse_a.to_bits());
        data.put64(0x08, c.sse_b.to_bits());
        data.put64(0x10, 0);
        data.put64(0x18, c.x87_a.to_bits());
        data.put64(0x20, c.x87_b.to_bits());
        data.put64(0x28, 0);
        data.put32(0x30, 0);

        t.state.rip = if c.use_mul { EIP + 0x20 } else { EIP };
        t.state.gpr[RSP] = host_sp;
        t.state.gpr[X86_ESP] = u64::from(guest_esp);
        t.state.gpr[RBX] = u64::from(DATA_GUEST);
        t.state.mxcsr = c.mxcsr_in;
        t.state.x87_fcw = c.fcw_in;
        t.state.x87_fsw = 0;
        t.state.x87_ftw = 0xffff;

        assert_eq!(
            cache.run(&mut t, &fetch, Some(end)),
            Stop::Done,
            "{}",
            c.name
        );
        let got_stmxcsr = data.get32(0x30);
        assert_eq!(
            got_stmxcsr, c.want_mxcsr,
            "{}: stmxcsr mismatch (got={got_stmxcsr:#x} want={:#x})",
            c.name, c.want_mxcsr
        );
        assert_eq!(
            t.state.mxcsr, c.want_mxcsr,
            "{}: final mxcsr mismatch (got={:#x} want={:#x})",
            c.name, t.state.mxcsr, c.want_mxcsr
        );
        assert_eq!(
            (t.state.x87_fsw & 1) != 0,
            c.want_fsw_ie,
            "{}: x87_fsw.IE mismatch (fsw={:#x})",
            c.name,
            t.state.x87_fsw
        );
        if c.name == "distinct_rounding_and_ftz_daz" {
            assert_eq!(data.get64(0x10), 0x3fd5_5555_5555_5555, "SSE RC=down");
            assert_eq!(data.get64(0x28), 0x3fd5_5555_5555_5556, "x87 RC=up");
        }
        if c.name == "sse_daz_vs_x87_subnormal_preserved" {
            assert_eq!(data.get64(0x10), 0, "SSE DAZ flushes subnormal");
            assert_eq!(data.get64(0x28), 1, "x87 preserves subnormal");
        }
    }
    assert_eq!(
        cache.stats.fp_arm_slow.load(Relaxed),
        0,
        "all live_fpsr SSE <-> x87 transitions must stay in-register (fp_arm_slow == 0)"
    );
    cache.detach(t);
}

/// 64-bit `Mode::X64` with `live_fpsr: true`:
/// 1. `Int -> x87 -> SSE` preserves pre-seeded hardware `FPSR` (`IXC | IDC`, as on ARM64EC).
/// 2. `SSE -> x87 -> Stop::Done` (exiting directly from x87) preserves SSE sticky flags
///    in `CpuState.mxcsr` AND hardware `FPSR.IDC` AND x87 `x87_fsw.IE`.
/// 3. Unmasked `#XM` after `x87 -> SSE` still bounces through `arm_fp_slow` to `Reason::SimdFp`.
#[test]
fn live_fpsr_x64_int_x87_sse_ec_fpsr_and_direct_x87_exit() {
    let data = Mem::new(PS);
    let stack = Mem::new(4 * PS);
    let cfg = Config {
        arena_size: 1 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 2,
        opts: Options {
            x87_fp_armed: true,
            in_region_loops: false,
            fuel_poll: false,
            ..Options::default()
        },
        smc: false,
        live_fpsr: true,
        check_fuel: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::new(), cfg).unwrap();
    let mut t = cache.attach().unwrap();

    const BASE: u64 = 0x2_0000;
    // +0x00: Int -> x87 (+0x40) -> SSE stmxcsr (+0x80) -> end (+0xc0)
    // +0x20: SSE divsd (+0x60) -> x87 (+0x40) -> end (+0xc0) (exits while in x87!)
    // +0x40: pure x87: fld qword [rbx]; fdiv qword [rbx+8]; fstp qword [rbx+16]; ret
    // +0x60: SSE: movsd xmm0, [rbx+24]; divsd xmm0, [rbx+32]; movsd [rbx+40], xmm0; ret
    // +0x80: SSE: stmxcsr [rbx+48]; ret
    // +0xa0: SSE divss xmm0, xmm1; ret (for unmasked #XM bounce from x87)
    // +0x30: Int -> x87 (+0x40) -> SSE divss (+0xa0) -> end (+0xc0)
    let mut code = vec![0x90u8; 0xc0];
    #[rustfmt::skip]
    let seq_int_x87_sse: &[u8] = &[
        0x83, 0xc0, 0x01,             // +0x00: add eax, 1 (Int region)
        0xe8, 0x38, 0x00, 0x00, 0x00, // +0x03: call +0x40 (8 + 0x38 = 0x40)
        0xe8, 0x73, 0x00, 0x00, 0x00, // +0x08: call +0x80 (13 + 0x73 = 0x80)
        0xe9, 0xae, 0x00, 0x00, 0x00, // +0x0d: jmp  +0xc0 (18 + 0xae = 0xc0)
    ];
    #[rustfmt::skip]
    let seq_sse_x87_exit: &[u8] = &[
        0xe8, 0x3b, 0x00, 0x00, 0x00, // +0x20: call +0x60 (0x25 + 0x3b = 0x60)
        0xe8, 0x16, 0x00, 0x00, 0x00, // +0x25: call +0x40 (0x2a + 0x16 = 0x40)
        0xe9, 0x91, 0x00, 0x00, 0x00, // +0x2a: jmp  +0xc0 (0x2f + 0x91 = 0xc0)
    ];
    #[rustfmt::skip]
    let seq_x87_to_unmasked_sse: &[u8] = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, // +0x30: call +0x40 (0x35 + 0x0b = 0x40)
        0xe8, 0x66, 0x00, 0x00, 0x00, // +0x35: call +0xa0 (0x3a + 0x66 = 0xa0)
        0xe9, 0x81, 0x00, 0x00, 0x00, // +0x3a: jmp  +0xc0 (0x3f + 0x81 = 0xc0)
    ];
    #[rustfmt::skip]
    let x87_fn: &[u8] = &[
        0xdd, 0x03,       // fld qword [rbx]
        0xdc, 0x73, 0x08, // fdiv qword [rbx+8]
        0xdd, 0x5b, 0x10, // fstp qword [rbx+16]
        0xc3,
    ];
    #[rustfmt::skip]
    let sse_fn: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x43, 0x18, // movsd xmm0, [rbx+24]
        0xf2, 0x0f, 0x5e, 0x43, 0x20, // divsd xmm0, [rbx+32]
        0xf2, 0x0f, 0x11, 0x43, 0x28, // movsd [rbx+40], xmm0
        0xc3,
    ];
    #[rustfmt::skip]
    let stmxcsr_fn: &[u8] = &[
        0x0f, 0xae, 0x5b, 0x30, // stmxcsr [rbx+48]
        0xc3,
    ];
    #[rustfmt::skip]
    let divss_fn: &[u8] = &[
        0xf3, 0x0f, 0x5e, 0xc1, // divss xmm0, xmm1
        0xc3,
    ];
    code[..seq_int_x87_sse.len()].copy_from_slice(seq_int_x87_sse);
    code[0x20..0x20 + seq_sse_x87_exit.len()].copy_from_slice(seq_sse_x87_exit);
    code[0x30..0x30 + seq_x87_to_unmasked_sse.len()].copy_from_slice(seq_x87_to_unmasked_sse);
    code[0x40..0x40 + x87_fn.len()].copy_from_slice(x87_fn);
    code[0x60..0x60 + sse_fn.len()].copy_from_slice(sse_fn);
    code[0x80..0x80 + stmxcsr_fn.len()].copy_from_slice(stmxcsr_fn);
    code[0xa0..0xa0 + divss_fn.len()].copy_from_slice(divss_fn);

    let fetch = slice_fetch(BASE, &code);
    let end = BASE + 0xc0;
    let sp0 = stack.base + (4 * PS) as u64 - 64;

    // 1. Int -> x87 (0.0/0.0 -> IOC) -> SSE (stmxcsr) with pre-seeded live FPSR = IXC | IDC (0x90).
    //    Run twice (cold compile + warm linked) so in-register `arm_x87_from_int -> arm_fp` is exercised.
    for pass in 0..2 {
        data.put64(0, 0.0f64.to_bits());
        data.put64(8, 0.0f64.to_bits());
        data.put32(48, 0);
        t.state.rip = BASE;
        t.state.gpr[RAX] = 0;
        t.state.gpr[RBX] = data.base;
        t.state.gpr[RSP] = sp0;
        t.state.mxcsr = 0x1f80;
        t.state.x87_fcw = 0x037f;
        t.state.x87_fsw = 0;
        t.state.x87_ftw = 0xffff;
        set_hw_fpsr(0x90); // IXC (bit 4) | IDC (bit 7)
        assert_eq!(
            cache.run(&mut t, &fetch, Some(end)),
            Stop::Done,
            "pass {pass}"
        );
        let hw = read_hw_fpsr();
        assert_eq!(
            data.get32(48),
            0x1f80 | 0x20 | 0x02,
            "pass {pass}: stmxcsr must see pre-seeded IXC (PE) and IDC (DE) and not x87 IOC"
        );
        assert_eq!(t.state.mxcsr, 0x1f80 | 0x20, "pass {pass}: final mxcsr");
        assert_eq!(t.state.x87_fsw & 1, 1, "pass {pass}: x87 IOC -> x87_fsw.IE");
        assert_eq!(
            hw & 0x90,
            0x90,
            "pass {pass}: live hardware FPSR must preserve IXC|IDC ({hw:#x})"
        );
    }

    // 2. SSE (1.0/3.0 -> IXC) -> x87 (0.0/0.0 -> IOC) -> Stop::Done (exiting directly from x87!)
    //    with pre-seeded IDC (0x80) in hardware FPSR.
    for pass in 0..2 {
        data.put64(0, 0.0f64.to_bits());
        data.put64(8, 0.0f64.to_bits());
        data.put64(24, 1.0f64.to_bits());
        data.put64(32, 3.0f64.to_bits());
        t.state.rip = BASE + 0x20;
        t.state.gpr[RBX] = data.base;
        t.state.gpr[RSP] = sp0;
        t.state.mxcsr = 0x1f80;
        t.state.x87_fcw = 0x037f;
        t.state.x87_fsw = 0;
        t.state.x87_ftw = 0xffff;
        set_hw_fpsr(0x80); // IDC (bit 7) from EC
        assert_eq!(
            cache.run(&mut t, &fetch, Some(end)),
            Stop::Done,
            "exit pass {pass}"
        );
        let hw = read_hw_fpsr();
        assert_eq!(
            t.state.mxcsr,
            0x1f80 | 0x20,
            "exit pass {pass}: SSE PE must be folded into CpuState.mxcsr even when exiting from x87"
        );
        assert_eq!(
            t.state.x87_fsw & 1,
            1,
            "exit pass {pass}: x87 IOC -> fsw.IE"
        );
        assert_eq!(
            hw & 0x80,
            0x80,
            "exit pass {pass}: IDC must be preserved on exit from x87 ({hw:#x})"
        );
    }
    assert_eq!(
        cache.stats.fp_arm_slow.load(Relaxed),
        0,
        "masked live_fpsr x87 <-> SSE must have 0 fp_arm_slow"
    );

    // 3. Unmasked ZM (bit 9 clear) transitioning x87 -> SSE must still bounce via arm_fp_slow to #XM.
    set_hw_fpsr(0);
    data.put64(0, 4.0f64.to_bits());
    data.put64(8, 2.0f64.to_bits());
    t.state.rip = BASE + 0x30;
    t.state.gpr[RBX] = data.base;
    t.state.gpr[RSP] = sp0;
    t.state.mxcsr = 0x1f80 & !(1 << 9);
    t.state.xmm[0] = 1.0f32.to_bits() as u128;
    t.state.xmm[1] = 0.0f32.to_bits() as u128;
    t.state.x87_fcw = 0x037f;
    t.state.x87_fsw = 0;
    t.state.x87_ftw = 0xffff;
    assert_eq!(
        cache.run(&mut t, &fetch, Some(end)),
        Stop::Fault {
            reason: Reason::SimdFp,
            rip: BASE + 0xa0,
        }
    );
    cache.detach(t);
}

/// Checked-page `SSE <-> x87` ping-pong (`smc: true, checked_inline: true, live_fpsr: true`):
/// promotes the code page to Checked, then executes inline-checked SSE and x87 regions
/// back-to-back, asserting exact sticky-flag isolation and zero `fp_arm_slow`.
#[test]
fn live_fpsr_checked_page_sse_x87_ping_pong() {
    // Page 0: Checked code (SSE + x87 functions). Page 1: driver + patcher. Page 2: data.
    let m = Mem::new(3 * PS);
    let stack = Mem::new(4 * PS);
    let p_code = m.base;
    let p_drv = m.base + PS as u64;
    let p_data = m.base + 2 * PS as u64;

    #[rustfmt::skip]
    let x87_fn: &[u8] = &[
        0xdd, 0x03,       // fld qword [rbx]
        0xdc, 0x43, 0x08, // fadd qword [rbx+8]
        0xdd, 0x5b, 0x10, // fstp qword [rbx+16]
        0xc3,
    ];
    #[rustfmt::skip]
    let sse_fn: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x43, 0x10, // movsd xmm0, [rbx+16]
        0xf2, 0x0f, 0x5e, 0x43, 0x18, // divsd xmm0, [rbx+24]  (raises PE: 4.0 / 3.0)
        0xf2, 0x0f, 0x11, 0x43, 0x20, // movsd [rbx+32], xmm0
        0xc3,
    ];
    // Driver at p_drv: calls p_code+0x00 (x87) and p_code+0x40 (SSE) `rcx` times, then `ret` to STOP.
    let rel_x87 = (p_code as i64 - (p_drv as i64 + 5)) as i32;
    let rel_sse = ((p_code + 0x40) as i64 - (p_drv as i64 + 10)) as i32;
    let mut drv = Vec::new();
    drv.push(0xe8);
    drv.extend_from_slice(&rel_x87.to_le_bytes());
    drv.push(0xe8);
    drv.extend_from_slice(&rel_sse.to_le_bytes());
    drv.extend_from_slice(&[0x48, 0xff, 0xc9, 0x75, 0xf1, 0xc3]); // dec rcx; jnz -15; ret

    // Patcher at p_drv + 0x100: writes byte [p_code + 0x200] = al, then `ret` to STOP.
    let patcher_pc = p_drv + 0x100;
    let patcher: &[u8] = &[0x88, 0x07, 0xc3]; // mov [rdi], al; ret
    // Non-FP entry stub at p_drv + 0x140: `add eax, 1; jmp p_code + 0x40` (direct link
    // into Checked SSE region to test unmasked #XM `arm_fp_slow` accounting).
    let xm_drv_pc = p_drv + 0x140;
    let rel_xm = ((p_code + 0x40) as i64 - (xm_drv_pc as i64 + 8)) as i32;
    let mut xm_drv = vec![0x83, 0xc0, 0x01, 0xe9]; // add eax, 1; jmp rel32
    xm_drv.extend_from_slice(&rel_xm.to_le_bytes());
    const STOP_PC: u64 = 0x7_0000;

    m.put(0x00, x87_fn);
    m.put(0x40, sse_fn);
    m.put(PS as u64, &drv);
    m.put(PS as u64 + 0x100, patcher);
    m.put(PS as u64 + 0x140, &xm_drv);
    m.put64(2 * PS as u64, 1.5f64.to_bits());
    m.put64(2 * PS as u64 + 8, 2.5f64.to_bits());
    m.put64(2 * PS as u64 + 24, 3.0f64.to_bits());

    let cfg = Config {
        arena_size: 1 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 2,
        opts: Options {
            x87_fp_armed: true,
            in_region_loops: false,
            fuel_poll: false,
            ..Options::default()
        },
        smc: true,
        patch_smc: false,
        checked_inline: true,
        live_fpsr: true,
        check_fuel: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::with_read_checked(), cfg).unwrap();
    fault::install().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    let _f = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: m.base,
        mem_hi: m.base + m.len as u64,
        smc: &cache,
    });
    let mut t = cache.attach().unwrap();
    let fetch = |pc: u64, dst: &mut [u8]| -> usize {
        if pc < m.base || pc >= m.base + m.len as u64 {
            return 0;
        }
        let avail = (m.base + m.len as u64 - pc) as usize;
        let n = avail.min(dst.len());
        // SAFETY: readable slice inside `m`.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, dst.as_mut_ptr(), n) };
        n
    };
    let sp0 = stack.base + (4 * PS) as u64 - 64;

    // Promote page 0 to Checked via guest writes interspersed with executions.
    for step in 0..16u64 {
        set_hw_fpsr(0);
        stack.put64((4 * PS - 64) as u64, STOP_PC);
        t.state.rip = p_drv;
        t.state.gpr[RBX] = p_data;
        t.state.gpr[RCX] = 1;
        t.state.gpr[RSP] = sp0;
        t.state.mxcsr = 0x1f80;
        t.state.x87_fcw = 0x037f;
        t.state.x87_fsw = 0;
        t.state.x87_ftw = 0xffff;
        assert_eq!(cache.run(&mut t, &fetch, Some(STOP_PC)), Stop::Done);
        if cache.stats.checked_pages.load(Relaxed) > 0 {
            break;
        }
        stack.put64((4 * PS - 64) as u64, STOP_PC);
        t.state.rip = patcher_pc;
        t.state.gpr[RAX] = step + 1;
        t.state.gpr[7] = p_code + 0x200; // rdi
        t.state.gpr[RSP] = sp0;
        assert_eq!(cache.run(&mut t, &fetch, Some(STOP_PC)), Stop::Done);
    }
    assert!(
        cache.stats.checked_pages.load(Relaxed) >= 1,
        "page 0 must be Checked"
    );

    // Run 200 iterations on the Checked page (400 SSE <-> x87 transitions, well under
    // CHECK_BUDGET=16384 so it stays inline-checked without Rust dispatches!).
    let fp_slow_before = cache.stats.fp_arm_slow.load(Relaxed);
    let chk_disp_before = cache.stats.checked_dispatches.load(Relaxed);
    set_hw_fpsr(0);
    stack.put64((4 * PS - 64) as u64, STOP_PC);
    t.state.rip = p_drv;
    t.state.gpr[RBX] = p_data;
    t.state.gpr[RCX] = 200;
    t.state.gpr[RSP] = sp0;
    t.state.mxcsr = 0x1f80;
    t.state.x87_fcw = 0x037f;
    t.state.x87_fsw = 0;
    t.state.x87_ftw = 0xffff;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP_PC)), Stop::Done);

    assert_eq!(f64::from_bits(m.get64(2 * PS as u64 + 16)), 4.0);
    assert_eq!(f64::from_bits(m.get64(2 * PS as u64 + 32)), 4.0 / 3.0);
    assert_eq!(t.state.mxcsr, 0x1f80 | 0x20, "PE preserved on Checked page");
    assert_eq!(t.state.x87_fsw & 1, 0);
    assert_eq!(
        cache.stats.fp_arm_slow.load(Relaxed) - fp_slow_before,
        0,
        "Checked-page SSE <-> x87 must stay in-register (fp_arm_slow == 0)"
    );
    assert!(
        cache.stats.checked_dispatches.load(Relaxed) - chk_disp_before <= 4,
        "Checked-page SSE <-> x87 must not bounce to Rust per iteration"
    );
    // Verify `fp_arm_slow` is non-vacuous for Checked regions: link non-FP `xm_drv`
    // directly to the Checked SSE region (`p_code + 0x40`), then run twice with
    // unmasked PE so `xm_drv -> checked_stub -> cold_arm_fp_stub -> arm_fp_slow`
    // hits the compiled Checked region with `chk_count > 0` and increments `fp_arm_slow`.
    set_hw_fpsr(0);
    stack.put64((4 * PS - 64) as u64, STOP_PC);
    t.state.rip = xm_drv_pc;
    t.state.gpr[RBX] = p_data;
    t.state.gpr[RSP] = sp0;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP_PC)), Stop::Done);

    let fp_slow_xm = cache.stats.fp_arm_slow.load(Relaxed);
    for _ in 0..2 {
        set_hw_fpsr(0);
        stack.put64((4 * PS - 64) as u64, STOP_PC);
        t.state.rip = xm_drv_pc;
        t.state.gpr[RBX] = p_data;
        t.state.gpr[RSP] = sp0;
        t.state.mxcsr = 0x1f80 & !(1 << 12); // unmask PE
        assert_eq!(
            cache.run(&mut t, &fetch, Some(STOP_PC)),
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: p_code + 0x45, // divsd inside Checked sse_fn
            }
        );
    }
    assert!(
        cache.stats.fp_arm_slow.load(Relaxed) > fp_slow_xm,
        "Checked-page arm_fp_slow bounce must be counted in fp_arm_slow"
    );
    cache.detach(t);
}

/// Guest `NZCV` flags must survive both in-register `SSE -> x87` (`glue::arm_x87`)
/// and `x87 -> SSE` (`glue::arm_fp`) under `live_fpsr: true`, for both `+afp` and
/// `!afp`, and both with clean `FPSR == 0` and dirty `FPSR != 0` (IOC/IXC fold paths).
#[test]
fn live_fpsr_nzcv_preserved_across_arm_fp_and_arm_x87() {
    let data = Mem::new(PS);
    let stack = Mem::new(4 * PS);
    const BASE: u64 = 0x3_0000;
    let mut code = vec![0x90u8; 0x100];
    let emit_call = |c: &mut [u8], at: usize, to: usize| {
        c[at] = 0xe8;
        c[at + 1..at + 5].copy_from_slice(&(to as i32 - at as i32 - 5).to_le_bytes());
    };
    // +0x00: call SSE (+0x60) -> cmp eax, ecx (CF=1, SF=1) -> call x87 (+0x40) ->
    //        setb [rbx+64]; sets [rbx+65] -> cmp eax, ecx -> call SSE (+0x60) ->
    //        setb [rbx+66]; sets [rbx+67] -> jmp +0x100 (end)
    emit_call(&mut code, 0, 0x60);
    code[5..7].copy_from_slice(&[0x39, 0xc8]); // cmp eax, ecx
    emit_call(&mut code, 7, 0x40);
    code[12..20].copy_from_slice(&[
        0x0f, 0x92, 0x43, 0x40, // setb [rbx+64]
        0x0f, 0x98, 0x43, 0x41, // sets [rbx+65]
    ]);
    code[20..22].copy_from_slice(&[0x39, 0xc8]); // cmp eax, ecx
    emit_call(&mut code, 22, 0x60);
    code[27..35].copy_from_slice(&[
        0x0f, 0x92, 0x43, 0x42, // setb [rbx+66]
        0x0f, 0x98, 0x43, 0x43, // sets [rbx+67]
    ]);
    code[35] = 0xe9;
    code[36..40].copy_from_slice(&(0x100i32 - 40).to_le_bytes());
    // +0x40: pure x87 (fld [rbx]; fdiv [rbx+8]; fstp [rbx+16]; ret) — flag-free!
    code[0x40..0x49].copy_from_slice(&[0xdd, 0x03, 0xdc, 0x73, 0x08, 0xdd, 0x5b, 0x10, 0xc3]);
    // +0x60: SSE2 (movsd [rbx]; divsd [rbx+8]; movsd [rbx+24]; ret) — flag-free!
    code[0x60..0x70].copy_from_slice(&[
        0xf2, 0x0f, 0x10, 0x43, 0x00, 0xf2, 0x0f, 0x5e, 0x43, 0x08, 0xf2, 0x0f, 0x11, 0x43, 0x18,
        0xc3,
    ]);
    let fetch = slice_fetch(BASE, &code);
    let end = BASE + 0x100;
    let sp0 = stack.base + (4 * PS) as u64 - 64;

    for afp in [true, false] {
        let cfg = Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 2,
            opts: Options {
                features: armor_core::Features {
                    afp,
                    ..armor_core::Features::default()
                },
                x87_fp_armed: true,
                in_region_loops: false,
                fuel_poll: false,
                ..Options::default()
            },
            smc: false,
            live_fpsr: true,
            check_fuel: false,
            ..Config::default()
        };
        let cache = Cache::new(MacHost::new(), cfg).unwrap();
        let mut t = cache.attach().unwrap();
        // Test clean (4.0/2.0 -> FPSR=0), inexact (1.0/3.0 -> IXC), and invalid (0.0/0.0 -> IOC).
        for (a, b) in [(4.0f64, 2.0f64), (1.0, 3.0), (0.0, 0.0)] {
            for pass in 0..3 {
                set_hw_fpsr(0);
                data.put64(0, a.to_bits());
                data.put64(8, b.to_bits());
                data.put64(64, 0);
                t.state.rip = BASE;
                t.state.gpr[RAX] = 0;
                t.state.gpr[RCX] = 1;
                t.state.gpr[RBX] = data.base;
                t.state.gpr[RSP] = sp0;
                t.state.mxcsr = 0x1f80;
                t.state.x87_fcw = 0x037f;
                t.state.x87_fsw = 0;
                t.state.x87_ftw = 0xffff;
                assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
                assert_eq!(
                    data.get32(64),
                    0x0101_0101,
                    "afp={afp} a={a} b={b} pass={pass}: CF/SF must survive SSE->x87 and x87->SSE"
                );
            }
        }
        assert_eq!(
            cache.stats.fp_arm_slow.load(Relaxed),
            0,
            "afp={afp}: NZCV test must stay in-register"
        );
        cache.detach(t);
    }
}

/// 1. `ldmxcsr` clearing sticky flags between `Int -> x87 -> SSE` and a second
///    `SSE -> x87 -> SSE` must NOT revive stale saved `FPSR` from `[HOST_SP, HOST_FP + 8]`.
/// 2. `live_fpsr_ec: true` (ARM64EC config) preserves sticky flags and `IDC` across
///    `SSE <-> x87` transitions and `Cache::dispatch` stripping with `fp_arm_slow == 0`.
#[test]
fn live_fpsr_ldmxcsr_clears_flags_and_live_fpsr_ec_mode() {
    let data = Mem::new(PS);
    let stack = Mem::new(4 * PS);
    const BASE: u64 = 0x4_0000;
    let mut code = vec![0x90u8; 0x100];
    let emit_call = |c: &mut [u8], at: usize, to: usize| {
        c[at] = 0xe8;
        c[at + 1..at + 5].copy_from_slice(&(to as i32 - at as i32 - 5).to_le_bytes());
    };
    // +0x00: Int -> x87 (+0x40) -> SSE ldmxcsr [rbx+32] (+0x60) -> x87 (+0x40) ->
    //        SSE stmxcsr [rbx+36] (+0x80) -> end (+0x100)
    code[0..3].copy_from_slice(&[0x83, 0xc0, 0x01]); // add eax, 1 (Int)
    emit_call(&mut code, 3, 0x40); // Int -> x87 (saves pre-seeded FPSR to HOST_FP+8)
    emit_call(&mut code, 8, 0x60); // x87 -> SSE (restores pre-seeded FPSR, then ldmxcsr clears!)
    emit_call(&mut code, 13, 0x40); // SSE -> x87 (must overwrite HOST_FP+8 with 0!)
    emit_call(&mut code, 18, 0x80); // x87 -> SSE (must restore 0, NOT stale pre-seeded FPSR!)
    code[23] = 0xe9;
    code[24..28].copy_from_slice(&(0x100i32 - 28).to_le_bytes());

    // +0x20 (for live_fpsr_ec test): SSE divsd (+0xa0) -> x87 (+0x40) -> SSE stmxcsr (+0x80) -> end
    emit_call(&mut code, 0x20, 0xa0);
    emit_call(&mut code, 0x25, 0x40);
    emit_call(&mut code, 0x2a, 0x80);
    code[0x2f] = 0xe9;
    code[0x30..0x34].copy_from_slice(&(0x100i32 - 0x34).to_le_bytes());

    // +0x40: pure x87 exact (fld [rbx]; fdiv [rbx+8]; fstp [rbx+16]; ret)
    code[0x40..0x49].copy_from_slice(&[0xdd, 0x03, 0xdc, 0x73, 0x08, 0xdd, 0x5b, 0x10, 0xc3]);
    // +0x60: ldmxcsr [rbx+32]; ret
    code[0x60..0x65].copy_from_slice(&[0x0f, 0xae, 0x53, 0x20, 0xc3]);
    // +0x80: stmxcsr [rbx+36]; ret
    code[0x80..0x85].copy_from_slice(&[0x0f, 0xae, 0x5b, 0x24, 0xc3]);
    // +0xa0: movsd xmm0, [rbx+40]; divsd xmm0, [rbx+48]; movsd [rbx+56], xmm0; ret
    code[0xa0..0xb0].copy_from_slice(&[
        0xf2, 0x0f, 0x10, 0x43, 0x28, 0xf2, 0x0f, 0x5e, 0x43, 0x30, 0xf2, 0x0f, 0x11, 0x43, 0x38,
        0xc3,
    ]);

    let fetch = slice_fetch(BASE, &code);
    let end = BASE + 0x100;
    let sp0 = stack.base + (4 * PS) as u64 - 64;

    for live_fpsr_ec in [false, true] {
        let cfg = Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 2,
            opts: Options {
                x87_fp_armed: true,
                in_region_loops: false,
                fuel_poll: false,
                ..Options::default()
            },
            smc: false,
            live_fpsr: true,
            live_fpsr_ec,
            check_fuel: false,
            ..Config::default()
        };
        let cache = Cache::new(MacHost::new(), cfg).unwrap();
        let mut t = cache.attach().unwrap();

        // Part A: `ldmxcsr 0x1f80` clears pre-seeded `FPSR = 0x90` (IXC|IDC) and stays
        // clear across the subsequent `SSE -> x87 -> SSE` transition.
        for pass in 0..3 {
            data.put64(0, 4.0f64.to_bits());
            data.put64(8, 2.0f64.to_bits());
            data.put32(32, 0x1f80); // new clean MXCSR for ldmxcsr
            data.put32(36, 0xffff_ffff);
            t.state.rip = BASE;
            t.state.gpr[RAX] = 0;
            t.state.gpr[RBX] = data.base;
            t.state.gpr[RSP] = sp0;
            t.state.mxcsr = 0x1f80 | 0x20;
            t.state.x87_fcw = 0x037f;
            t.state.x87_fsw = 0;
            t.state.x87_ftw = 0xffff;
            set_hw_fpsr(0x90); // IXC | IDC
            assert_eq!(
                cache.run(&mut t, &fetch, Some(end)),
                Stop::Done,
                "ec={live_fpsr_ec} ldmxcsr pass {pass}"
            );
            assert_eq!(
                data.get32(36),
                0x1f80,
                "ec={live_fpsr_ec} pass {pass}: ldmxcsr-cleared sticky flags must not revive after SSE->x87->SSE"
            );
            assert_eq!(
                t.state.mxcsr, 0x1f80,
                "ec={live_fpsr_ec} pass {pass}: final mxcsr must stay 0x1f80"
            );
            assert_eq!(
                read_hw_fpsr() & 0x9f,
                0,
                "ec={live_fpsr_ec} pass {pass}: hw FPSR must stay clear"
            );
        }

        // Part B: `live_fpsr_ec` SSE (1.0/3.0 -> PE) -> x87 (0.0/0.0 -> IOC) -> SSE (stmxcsr)
        // with pre-seeded IDC (0x80) in hardware FPSR.
        for pass in 0..3 {
            data.put64(0, 0.0f64.to_bits());
            data.put64(8, 0.0f64.to_bits());
            data.put32(36, 0);
            data.put64(40, 1.0f64.to_bits());
            data.put64(48, 3.0f64.to_bits());
            t.state.rip = BASE + 0x20;
            t.state.gpr[RBX] = data.base;
            t.state.gpr[RSP] = sp0;
            t.state.mxcsr = 0x1f80;
            t.state.x87_fcw = 0x037f;
            t.state.x87_fsw = 0;
            t.state.x87_ftw = 0xffff;
            set_hw_fpsr(0x80); // IDC (EC DE)
            assert_eq!(
                cache.run(&mut t, &fetch, Some(end)),
                Stop::Done,
                "ec={live_fpsr_ec} ec-ping pass {pass}"
            );
            assert_eq!(
                data.get32(36),
                0x1f80 | 0x20 | 0x02,
                "ec={live_fpsr_ec} pass {pass}: stmxcsr must observe PE and preserved IDC->DE, without x87 IOC"
            );
            let hw = read_hw_fpsr();
            // In `live_fpsr_ec` mode, `Cache::dispatch` strips bits already mirrored
            // in live hardware `FPSR` from `s.mxcsr[5:0]`; the effective guest MXCSR
            // is `t.state.mxcsr | fpsr_to_mxcsr(hw)`.
            let eff_mxcsr = if live_fpsr_ec {
                t.state.mxcsr | armor_core::backend::fpenv::fpsr_to_mxcsr(hw)
            } else {
                t.state.mxcsr
            };
            assert_eq!(
                eff_mxcsr,
                0x1f80 | 0x20,
                "ec={live_fpsr_ec} pass {pass}: effective mxcsr (state={:#x}, hw={hw:#x})",
                t.state.mxcsr
            );
            assert_eq!(
                t.state.x87_fsw & 1,
                1,
                "ec={live_fpsr_ec} pass {pass}: x87 IE"
            );
            assert_eq!(
                hw & 0x80,
                0x80,
                "ec={live_fpsr_ec} pass {pass}: IDC preserved"
            );
        }

        assert_eq!(
            cache.stats.fp_arm_slow.load(Relaxed),
            0,
            "ec={live_fpsr_ec}: all masked transitions must stay in-register"
        );
        cache.detach(t);
    }
}

/// Tight 32-bit `Mode::X86` `SSE <-> x87` ping-pong microbenchmark (`live_fpsr: true`):
/// 100,000 iterations (200,000 `SSE <-> x87` transitions) modeling 32-bit Mono JIT
/// mixing x87 FP with SSE2/float code under WoW64.
/// Proves 0 Rust `fp_arm_slow` bounces and reports ns/iter.
#[test]
fn live_fpsr_x86_sse_x87_ping_pong_zero_exits_bench() {
    let data = Mem::new(2 * PS);
    let host_stack = Mem::new(4 * PS);
    const DATA_GUEST: u32 = 0x0010_0000;
    let guest_base = data.base - u64::from(DATA_GUEST);

    const EIP: u64 = 0x0040_1000;
    let mut code = vec![0x90u8; 0x140];
    #[rustfmt::skip]
    let main: &[u8] = &[
        0xe8, 0xfb, 0x00, 0x00, 0x00, // +0:  call +0x100 (x87)
        0xe8, 0x16, 0x01, 0x00, 0x00, // +5:  call +0x120 (SSE)
        0x49,                         // +10: dec ecx
        0x75, 0xf3,                   // +11: jne +0 (13 - 13 = 0)
        0xe9, 0x2e, 0x01, 0x00, 0x00, // +13: jmp +0x140 (18 + 0x12e = 0x140)
    ];
    #[rustfmt::skip]
    let func_x87: &[u8] = &[
        0xdd, 0x03,       // fld qword [ebx]
        0xdc, 0x43, 0x08, // fadd qword [ebx+8]
        0xdd, 0x5b, 0x10, // fstp qword [ebx+16]
        0xc3,
    ];
    #[rustfmt::skip]
    let func_sse: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x43, 0x10, // movsd xmm0, [ebx+16]
        0xf2, 0x0f, 0x58, 0x03,       // addsd xmm0, [ebx]
        0xf2, 0x0f, 0x11, 0x43, 0x10, // movsd [ebx+16], xmm0
        0xc3,
    ];
    code[0..main.len()].copy_from_slice(main);
    code[0x100..0x100 + func_x87.len()].copy_from_slice(func_x87);
    code[0x120..0x120 + func_sse.len()].copy_from_slice(func_sse);

    data.put64(0, 1.5f64.to_bits());
    data.put64(8, 2.5f64.to_bits());
    data.put64(16, 0.0f64.to_bits());

    let fetch = slice_fetch(EIP, &code);
    let end = EIP + 0x140;
    let host_sp = host_stack.base + (4 * PS) as u64 - 64;
    let guest_esp = DATA_GUEST + 0x1000;

    for afp in [true, false] {
        let features = armor_core::Features {
            afp,
            ..armor_core::Features::default()
        };
        let cfg = Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 2,
            opts: Options {
                mode: Mode::X86,
                guest_base,
                features,
                x87_fp_armed: true,
                in_region_loops: false,
                fuel_poll: false,
                ..Options::default()
            },
            smc: false,
            live_fpsr: true,
            check_fuel: false,
            ..Config::default()
        };
        let cache = Cache::new(MacHost::new(), cfg).unwrap();
        let mut t = cache.attach().unwrap();

        // Warmup: compile and link all 3 regions.
        set_hw_fpsr(0);
        t.state.rip = EIP;
        t.state.gpr[RSP] = host_sp;
        t.state.gpr[X86_ESP] = u64::from(guest_esp);
        t.state.gpr[RBX] = u64::from(DATA_GUEST);
        t.state.gpr[RCX] = 16;
        t.state.mxcsr = 0x1f80;
        t.state.x87_fcw = 0x037f;
        t.state.x87_fsw = 0;
        t.state.x87_ftw = 0xffff;
        assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);

        const ITERS: u64 = 100_000;
        let disp0 = cache.stats.dispatches.load(Relaxed);
        let fps0 = cache.stats.fp_arm_slow.load(Relaxed);
        set_hw_fpsr(0);
        t.state.rip = EIP;
        t.state.gpr[RSP] = host_sp;
        t.state.gpr[X86_ESP] = u64::from(guest_esp);
        t.state.gpr[RBX] = u64::from(DATA_GUEST);
        t.state.gpr[RCX] = ITERS;
        t.state.mxcsr = 0x1f80;
        t.state.x87_fcw = 0x037f;
        t.state.x87_fsw = 0;
        t.state.x87_ftw = 0xffff;

        let t0 = Instant::now();
        assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
        let dt = t0.elapsed();

        let disp = cache.stats.dispatches.load(Relaxed) - disp0;
        let fps = cache.stats.fp_arm_slow.load(Relaxed) - fps0;
        let ns_per_iter = dt.as_nanos() as f64 / ITERS as f64;
        eprintln!(
            "live_fpsr_x86_sse_x87_ping_pong (afp={afp}): {ITERS} iters ({} transitions) in {:.2} ms ({ns_per_iter:.1} ns/iter), dispatches={disp}, fp_arm_slow={fps}",
            ITERS * 2,
            dt.as_secs_f64() * 1e3,
        );

        assert_eq!(t.state.gpr[RCX], 0);
        assert_eq!(f64::from_bits(data.get64(16)), 5.5);
        assert_eq!(
            fps, 0,
            "afp={afp}: steady-state live_fpsr SSE <-> x87 ping-pong must have 0 fp_arm_slow exits (got {fps})"
        );
        assert_eq!(
            disp, 1,
            "afp={afp}: steady-state live_fpsr SSE <-> x87 ping-pong must take exactly 1 initial host.enter (got {disp})"
        );
        cache.detach(t);
    }
}
