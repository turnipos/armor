//! The guest-visible machine (CPUID, RDTSC, XGETBV, INT) on Armor. No
//! reference can be compared bit for bit here: Rosetta reports Apple's CPU and
//! its own TSC, so these check Armor against the Phase 2 table instead.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::{Features, cpuid};
use armor_exec::{Armor, Options};
use armor_oracle::{CODE_BASE, Case, Executor, FaultKind, MEM_BASE};
use std::sync::{Mutex, MutexGuard};

fn armor() -> (MutexGuard<'static, ()>, Armor) {
    armor_with(armor_exec::Options::default())
}

/// One Armor at a time: the guest mapping is fixed.
fn armor_with(opts: armor_exec::Options) -> (MutexGuard<'static, ()>, Armor) {
    static LOCK: Mutex<()> = Mutex::new(());
    let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    (g, Armor::with_options(opts).unwrap())
}

fn case(code: &[u8]) -> Case {
    let mut gpr = [0u64; 16];
    gpr[4] = MEM_BASE + 0x1800;
    Case {
        code: code.to_vec(),
        code_base: CODE_BASE,
        gpr,
        rflags: 2,
        xmm: [0; 16],
        mxcsr: 0x1f80,
        mem_base: MEM_BASE,
        mem: vec![0; 0x2000],
    }
}

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;

#[test]
fn cpuid_reads_the_phase2_table() {
    let (_g, mut f) = armor();
    let leaves = [
        (0, 0),
        (1, 0),
        (4, 0),
        (4, 3),
        (4, 4),
        (7, 0),
        (7, 1),
        (0x0b, 0),
        (0x0b, 1),
        (0x0b, 2),
        (0xd, 0),
        (0xd, 1),
        (0x15, 0),
        (0x8000_0000, 0),
        (0x8000_0001, 0),
        (0x8000_0002, 0),
        (0x8000_0007, 0),
        (0x8000_0008, 0),
        (0x4000_0000, 0),
    ];
    for (leaf, sub) in leaves {
        // Leaf and subleaf in registers: the select chain.
        let mut c = case(&[0x0f, 0xa2]);
        c.gpr[RAX] = 0xdead_0000_0000_0000 | leaf as u64;
        c.gpr[RCX] = 0xbeef_0000_0000_0000 | sub as u64;
        c.gpr[RBX] = u64::MAX;
        c.gpr[RDX] = u64::MAX;
        let s = f.run(&c).unwrap();
        let got = [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]];
        let want = cpuid::query(leaf, sub).map(u64::from);
        assert_eq!(got, want, "leaf {leaf:#x}.{sub}");
        // Leaf and subleaf known at translation time: folded.
        let mut code = vec![0xb8];
        code.extend(leaf.to_le_bytes());
        code.push(0xb9);
        code.extend(sub.to_le_bytes());
        code.extend([0x0f, 0xa2]);
        let s = f.run(&case(&code)).unwrap();
        let got = [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]];
        assert_eq!(got, want, "folded leaf {leaf:#x}.{sub}");
    }
}

#[test]
fn rdtsc_counts_at_1ghz() {
    let (_g, mut f) = armor();
    let tsc = |f: &mut Armor, code: &[u8]| {
        let s = f.run(&case(code)).unwrap();
        assert!(s.gpr[RAX] >> 32 == 0 && s.gpr[RDX] >> 32 == 0);
        (s.gpr[RDX] << 32 | s.gpr[RAX], s.gpr[RCX])
    };
    let (a, _) = tsc(&mut f, &[0x0f, 0x31]);
    let t = std::time::Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(100));
    let (b, aux) = tsc(&mut f, &[0x0f, 0x01, 0xf9]); // rdtscp
    let ns = t.elapsed().as_nanos() as f64;
    let d = (b - a) as f64;
    assert!(d > ns * 0.95 && d < ns * 1.05 + 5e6, "tsc {d} vs {ns} ns");
    assert_eq!(aux, 0, "TSC_AUX");
}

#[test]
fn xgetbv_reads_xcr0_and_rejects_other_registers() {
    let (_g, mut f) = armor();
    let mut c = case(&[0x0f, 0x01, 0xd0]);
    c.gpr[RAX] = u64::MAX;
    c.gpr[RDX] = u64::MAX;
    let s = f.run(&c).unwrap();
    assert_eq!((s.gpr[RAX], s.gpr[RDX]), (cpuid::XCR0, 0));
    c.gpr[RCX] = 1;
    let e = f.run(&c).unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE)));
}

#[test]
fn vmcall_and_vmmcall_trap_as_ud() {
    let (_g, mut f) = armor();
    // VMCALL (0F 01 C1) and VMMCALL (0F 01 D9) must translate to cached #UD,
    // not Error::Unsupported.
    for bytes in [
        &[0x90u8, 0x0f, 0x01, 0xc1, 0x90][..],
        &[0x90, 0x0f, 0x01, 0xd9, 0x90],
    ] {
        let e = f.run(&case(bytes)).unwrap_err();
        assert_eq!(
            (e.kind, e.rip),
            (FaultKind::InvalidOpcode, Some(CODE_BASE + 1))
        );
    }
}

#[test]
fn cpuid_reports_configured_cpu_count() {
    let (_g, mut f) = armor_with(armor_exec::Options {
        cpu_count: 8,
        avx: true,
        ..armor_exec::Options::default()
    });
    for (leaf, sub) in [
        (1u32, 0u32),
        (4, 0),
        (4, 3),
        (0x0b, 0),
        (0x0b, 1),
        (0x8000_0008, 0),
    ] {
        let mut c = case(&[0x0f, 0xa2]);
        c.gpr[RAX] = leaf as u64;
        c.gpr[RCX] = sub as u64;
        let s = f.run(&c).unwrap();
        let got = [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]];
        let want = cpuid::query_full(leaf, sub, true, false, false, false, 8).map(u64::from);
        assert_eq!(got, want, "dynamic leaf {leaf:#x}.{sub}");
    }
}

#[test]
fn int3_traps_after_and_int_n_faults_at() {
    let (_g, mut f) = armor();
    let e = f.run(&case(&[0x90, 0xcc, 0x90])).unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Trap, Some(CODE_BASE + 2)));
    let e = f.run(&case(&[0x90, 0xcd, 0x29])).unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE + 1)));
}

#[test]
fn ptest_clears_af_pf_sf_of() {
    // Rosetta keeps them (an erratum; QEMU and the SDM clear them).
    let (_g, mut f) = armor();
    let mut c = case(&[0x66, 0x0f, 0x38, 0x17, 0xc1]); // ptest xmm0, xmm1
    c.rflags = 0x8d5 | 2;
    c.xmm[0] = 0xff;
    c.xmm[1] = 0x0f00;
    let s = f.run(&c).unwrap();
    // a & b == 0 → ZF; !a & b != 0 → CF clear.
    assert_eq!(s.rflags & 0x8d5, 0x40);
}

#[test]
fn ldmxcsr_reserved_bits_raise_gp_and_stmxcsr_reads_back() {
    // Rosetta ignores reserved bits; the SDM raises #GP (Armor).
    let (_g, mut f) = armor();
    // ldmxcsr [rax]; stmxcsr [rax+4]
    let code = [0x0f, 0xae, 0x10, 0x0f, 0xae, 0x58, 0x04];
    let mut c = case(&code);
    c.gpr[RAX] = MEM_BASE;
    c.mem[..4].copy_from_slice(&0x1_1f80u32.to_le_bytes());
    let e = f.run(&c).unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE)));
    c.mem[..4].copy_from_slice(&0x7fc0u32.to_le_bytes()); // RC up+down, DAZ
    let s = f.run(&c).unwrap();
    assert_eq!(s.mxcsr, 0x7fc0);
    assert_eq!(&s.mem[4..8], &0x7fc0u32.to_le_bytes());
}

/// x86 `1/x` / `1/sqrt(x)` on f32 bits, each step correctly rounded (RNE).
fn recip(x: u32, rsqrt: bool) -> u32 {
    let f = f32::from_bits(x);
    if f.is_nan() {
        return x | 0x40_0000;
    }
    if rsqrt && f < 0.0 {
        return 0xffc0_0000; // x86 default NaN
    }
    let t = if rsqrt { f.sqrt() } else { f };
    (1.0f32 / t).to_bits()
}

#[test]
fn rcp_and_rsqrt_are_exact_and_raise_no_flags() {
    let (_g, mut f) = armor();
    // rcpps xmm0,xmm1; rsqrtps xmm2,xmm1; rcpss xmm3,xmm1; rsqrtss xmm4,xmm1
    let code = [
        0x0f, 0x53, 0xc1, 0x0f, 0x52, 0xd1, 0xf3, 0x0f, 0x53, 0xd9, 0xf3, 0x0f, 0x52, 0xe1,
    ];
    let specials = [
        0u32,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0x7f80_0001,
        0x0000_0001,
        0x0040_0000,
        0x807f_ffff,
        0x7f7f_ffff,
        0x0080_0000,
        0x4049_0fdb,
        0x3a83_126f,
        0xc2f6_e979,
    ];
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32
    };
    for round in 0..2000 {
        let lanes: [u32; 4] = core::array::from_fn(|k| {
            if round < 4 {
                specials[round * 4 + k]
            } else {
                next()
            }
        });
        let pack = |l: [u32; 4]| l.iter().rev().fold(0u128, |a, &x| a << 32 | x as u128);
        let mut c = case(&code);
        c.xmm[1] = pack(lanes);
        c.xmm[3] = pack([next(), next(), next(), next()]);
        c.xmm[4] = pack([next(), next(), next(), next()]);
        let s = f.run(&c).unwrap();
        assert_eq!(
            s.xmm[0],
            pack(lanes.map(|x| recip(x, false))),
            "rcpps {lanes:x?}"
        );
        assert_eq!(
            s.xmm[2],
            pack(lanes.map(|x| recip(x, true))),
            "rsqrtps {lanes:x?}"
        );
        let low = |old: u128, v: u32| old & !0xffff_ffff | v as u128;
        assert_eq!(s.xmm[3], low(c.xmm[3], recip(lanes[0], false)), "rcpss");
        assert_eq!(s.xmm[4], low(c.xmm[4], recip(lanes[0], true)), "rsqrtss");
        assert_eq!(s.mxcsr, 0x1f80, "no status flags");
    }
}

/// [`recip`] on a host with or without AFP: without it (`FPCR.AH`), an invalid
/// operation gives ARM's default NaN, positive (docs/runtime.md §5b).
fn recip_on(x: u32, rsqrt: bool, afp: bool) -> u32 {
    match recip(x, rsqrt) {
        0xffc0_0000 if !afp && !f32::from_bits(x).is_nan() => 0x7fc0_0000,
        r => r,
    }
}

/// Inputs for RCP*/RSQRT* around every edge of the fast path (normal range,
/// `2^126`), specials, and random bits.
fn recip_inputs(n: usize) -> Vec<u32> {
    let mut v: Vec<u32> = [
        0u32,
        1,
        0x0040_0000,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x3f80_0000,
        0x4080_0000,
        0x7dff_ffff,
        0x7e00_0000,
        0x7e7f_ffff,
        0x7e80_0000,
        0x7e80_0001,
        0x7f00_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7f80_0001,
        0x7fc0_0001,
    ]
    .into_iter()
    .flat_map(|x| [x, x | 0x8000_0000])
    .collect();
    let mut seed = 0x0bad_cafe_dead_beefu64;
    while v.len() < n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Mostly ordinary magnitudes, every fourth any bits.
        v.push(if v.len().is_multiple_of(4) {
            seed as u32
        } else {
            (seed as u32 & 0x07ff_ffff) + 0x3c00_0000
        });
    }
    v
}

/// RCP*/RSQRT* leave MXCSR alone whatever flags are already set, and the flags
/// ordinary SSE ops raise around them stay exact: same MXCSR as Rosetta, exact
/// results, on hosts with and without AFP.
#[test]
fn rcp_and_rsqrt_keep_the_flags_of_the_ops_around_them() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    #[rustfmt::skip]
    let code = [
        0x0f, 0xae, 0x13,       // ldmxcsr [rbx]    (own region: clears flags)
        0xf3, 0x0f, 0x52, 0xe1, // rsqrtss xmm4, xmm1
        0x0f, 0xae, 0x5b, 0x04, // stmxcsr [rbx+4]
        0xf3, 0x0f, 0x58, 0xd3, // addss xmm2, xmm3
        0x0f, 0x53, 0xe9,       // rcpps xmm5, xmm1
        0x0f, 0x52, 0xf1,       // rsqrtps xmm6, xmm1
        0x0f, 0xae, 0x5b, 0x08, // stmxcsr [rbx+8]
        0xf3, 0x0f, 0x5e, 0xd1, // divss xmm2, xmm1
        0xf3, 0x0f, 0x53, 0xf9, // rcpss xmm7, xmm1
        0x0f, 0xae, 0x5b, 0x0c, // stmxcsr [rbx+12]
    ];
    let xs = recip_inputs(400);
    for features in [Features::BASELINE, Features::MODERN] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        for (k, w) in xs.windows(4).enumerate() {
            let pack = |l: &[u32]| l.iter().rev().fold(0u128, |a, &x| a << 32 | x as u128);
            let mut c = case(&code);
            c.gpr[RBX] = MEM_BASE + 0x100;
            // Every combination of the six sticky flags, all exceptions masked.
            let mxcsr = 0x1f80 | (k as u32 & 0x3f);
            c.mem[0x100..0x104].copy_from_slice(&mxcsr.to_le_bytes());
            c.xmm[1] = pack(w);
            // Exact sums and inexact ones.
            c.xmm[2] = 1.0f32.to_bits().into();
            c.xmm[3] = if k % 3 == 0 { 1.0f32 } else { 1e-9 }.to_bits().into();
            let s = f.run(&c).unwrap();
            let r = ros.run(&c).unwrap();
            let at = |m: &[u8], o: usize| u32::from_le_bytes(m[o..o + 4].try_into().unwrap());
            let tag = format!("{w:x?} mxcsr {mxcsr:#x} afp {}", features.afp);
            assert_eq!(at(&s.mem, 0x104), mxcsr, "after rsqrtss: {tag}");
            for o in [0x104, 0x108, 0x10c] {
                // DE (bit 1) is only modelled with `denormal_flag`.
                assert_eq!(
                    (at(&s.mem, o) | mxcsr) & !2,
                    (at(&r.mem, o) | mxcsr) & !2,
                    "MXCSR at {o:#x}: {tag}"
                );
            }
            let lanes = |rsqrt| {
                let l: Vec<u32> = w
                    .iter()
                    .map(|&x| recip_on(x, rsqrt, features.afp))
                    .collect();
                pack(&l)
            };
            assert_eq!(
                s.xmm[4] as u32,
                recip_on(w[0], true, features.afp),
                "rsqrtss {tag}"
            );
            assert_eq!(s.xmm[5], lanes(false), "rcpps {tag}");
            assert_eq!(s.xmm[6], lanes(true), "rsqrtps {tag}");
            assert_eq!(
                s.xmm[7] as u32,
                recip_on(w[0], false, features.afp),
                "rcpss {tag}"
            );
        }
    }
}

/// The same inside an in-region loop, which keeps what it learnt about PE
/// across iterations: special inputs in between never leak a flag or a result.
#[test]
fn rsqrt_loops_are_exact_with_special_inputs_in_between() {
    #[rustfmt::skip]
    let code = [
        0xf3, 0x0f, 0x10, 0x04, 0x8b,       // 1: movss xmm0, [rbx+rcx*4]
        0xf3, 0x0f, 0x52, 0xc8,             // rsqrtss xmm1, xmm0
        0xf3, 0x0f, 0x53, 0xd0,             // rcpss xmm2, xmm0
        0xf3, 0x0f, 0x11, 0x0c, 0x8e,       // movss [rsi+rcx*4], xmm1
        0xf3, 0x0f, 0x11, 0x14, 0x8f,       // movss [rdi+rcx*4], xmm2
        0x48, 0xff, 0xc1,                   // inc rcx
        0x48, 0x81, 0xf9, 0x2c, 0x01, 0, 0, // cmp rcx, 300
        0x75, 0xdd,                         // jne 1b
    ];
    let xs = recip_inputs(300);
    for features in [Features::BASELINE, Features::MODERN] {
        for (loops, mxcsr) in [(true, 0x1f80u32), (true, 0x1fa0), (false, 0x1f80)] {
            let (_g, mut f) = armor_with(Options {
                features,
                in_region_loops: loops,
                ..Options::default()
            });
            let mut c = case(&code);
            c.mxcsr = mxcsr;
            c.gpr[RBX] = MEM_BASE;
            c.gpr[6] = MEM_BASE + 0x800;
            c.gpr[7] = MEM_BASE + 0x1000;
            for (k, x) in xs.iter().enumerate() {
                c.mem[4 * k..4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
            let s = f.run(&c).unwrap();
            for (k, &x) in xs.iter().enumerate() {
                let at = |o: usize| {
                    u32::from_le_bytes(s.mem[o + 4 * k..o + 4 * k + 4].try_into().unwrap())
                };
                let tag = format!("[{k}] {x:#x} loops {loops} afp {}", features.afp);
                assert_eq!(at(0x800), recip_on(x, true, features.afp), "rsqrtss {tag}");
                assert_eq!(at(0x1000), recip_on(x, false, features.afp), "rcpss {tag}");
            }
            assert_eq!(s.mxcsr, mxcsr, "status flags, loops {loops}");
        }
    }
}

#[test]
fn leave_restores_rsp_and_rbp() {
    let (_g, mut f) = armor();
    let mut c = case(&[0xc9]); // leave
    let frame = MEM_BASE + 0x1700;
    c.gpr[5] = frame;
    c.mem[0x1700..0x1708].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let s = f.run(&c).unwrap();
    assert_eq!((s.gpr[4], s.gpr[5]), (frame + 8, 0x1122_3344_5566_7788));
}

#[test]
fn popfq_keeps_writable_bits_and_ignores_system_ones() {
    // SDM POPF at CPL 3, IOPL 0: status flags, DF, NT, AC, ID change; IF,
    // IOPL, VIF, VIP, VM, RF and reserved bits don't (QEMU's gen_popf mask
    // agrees). Rosetta drops NT, and raises #AC once AC is set; Armor keeps
    // AC without alignment checks. TF is left out: single-step isn't raised yet.
    let (_g, mut f) = armor();
    // push 0x3ffeff; popfq; pushfq; pop rax
    let s = f
        .run(&case(&[0x68, 0xff, 0xfe, 0x3f, 0x00, 0x9d, 0x9c, 0x58]))
        .unwrap();
    assert_eq!(s.gpr[RAX], 0x24_4ed7);
    // Nothing leaks into the next case: pushfq; pop rax
    let s = f.run(&case(&[0x9c, 0x58])).unwrap();
    assert_eq!(s.gpr[RAX], 0x202);
}

#[test]
fn dpps_raises_only_for_selected_lanes() {
    // A fuzz case (seed 7): lanes 0 and 1 multiply to ~2.97e38 and ~1.96e18;
    // the sum is finite, so no OE (Rosetta agrees). Armor once added
    // leftover lanes (p0 + p0) and raised OE.
    let (_g, mut f) = armor();
    let mut c = case(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0x35]); // dpps xmm0, xmm1, 0x35
    c.xmm[0] = 0x807f_ffff_c8c8_a6c0_48fa_4cd0_c943_88e8;
    c.xmm[1] = 0xd832_264c_fe4f_edf4_545f_00ac_f592_5f8f;
    let s = f.run(&c).unwrap();
    assert_eq!(s.xmm[0], 0x7f5f_9a23_0000_0000_7f5f_9a23);
    assert_eq!(s.mxcsr & 0x3f, 0x20, "PE only");
}

#[test]
fn dpps_rounds_each_product_to_single() {
    // SDM DPPS: each product is a single-precision multiply with its own
    // exceptions. Lane 0: 3e38 * 10 overflows (OE, PE) even though lane 1's
    // inf makes the sum inf anyway (Rosetta agrees).
    let (_g, mut f) = armor();
    let mut c = case(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0x31]); // dpps xmm0, xmm1, 0x31
    c.xmm[0] = 0x7f80_0000_7f61_b1e6; // [3e38, inf]
    c.xmm[1] = 0x3f80_0000_4120_0000; // [10, 1]
    let s = f.run(&c).unwrap();
    assert_eq!(s.xmm[0], 0x7f80_0000);
    assert_eq!(s.mxcsr & 0x3f, 0x28, "OE | PE");
}

/// With RPRES + AFP, RCP*/RSQRT* are one `frecpe`/`frsqrte` under
/// `FPCR.AH`: checked against the SDM, not QEMU's exact model. Normal
/// inputs: |relative error| <= 1.5 * 2^-12; 0 and denormals (treated as 0)
/// give signed infinity; tiny `rcp` results are flushed to signed 0 (the SDM
/// guarantees tiny at or above 1.00000000000110000000001b * 2^126 and not
/// tiny at or below 1.11111111110100000000000b * 2^125); infinities give
/// signed 0; NaNs come back quieted; negative `rsqrt` inputs give the
/// default NaN. Every MXCSR rounding/FTZ/DAZ mode, no status flags, upper
/// lanes kept for the scalar forms. Exhaustive over all 2^32 inputs on the
/// bare instructions: docs/runtime.md §5b.
#[test]
fn rcp_and_rsqrt_with_rpres_meet_the_sdm_bound() {
    let has = |name: &str| {
        std::process::Command::new("sysctl")
            .args(["-n", name])
            .output()
            .is_ok_and(|o| o.stdout.starts_with(b"1"))
    };
    if !has("hw.optional.arm.FEAT_RPRES") || !has("hw.optional.arm.FEAT_AFP") {
        eprintln!("skipped: no FEAT_RPRES/FEAT_AFP");
        return;
    }
    let (_g, mut f) = armor_with(armor_exec::Options {
        features: armor_core::Features {
            rpres: true,
            ..armor_core::Features::MODERN
        },
        ..armor_exec::Options::default()
    });
    fn check(x: u32, y: u32, rsqrt: bool) -> Result<(), String> {
        let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
        let sign = x & 0x8000_0000;
        let bad = || {
            Err(format!(
                "{} {x:#010x} -> {y:#010x}",
                if rsqrt { "rsqrt" } else { "rcp" }
            ))
        };
        if fx.is_nan() {
            return if y == x | 0x40_0000 { Ok(()) } else { bad() };
        }
        let zeroish = x & 0x7f80_0000 == 0;
        if zeroish {
            return if y == sign | 0x7f80_0000 {
                Ok(())
            } else {
                bad()
            };
        }
        if rsqrt && sign != 0 {
            return if y == 0xffc0_0000 { Ok(()) } else { bad() };
        }
        if fx.is_infinite() {
            return if y == sign { Ok(()) } else { bad() };
        }
        let (x64, y64) = (f64::from(fx), f64::from(fy));
        let want = if rsqrt { 1.0 / x64.sqrt() } else { 1.0 / x64 };
        if !rsqrt && y & 0x7fff_ffff == 0 {
            // Flushed tiny result: allowed only where the SDM allows it.
            let not_tiny = f64::from(f32::from_bits(0x7e7f_e800)); // 1.11111111110100000000000b * 2^125
            return if y == sign && x64.abs() > not_tiny {
                Ok(())
            } else {
                bad()
            };
        }
        if !rsqrt && x64.abs() >= f64::from(f32::from_bits(0x7e80_0c01)) {
            return bad(); // must be tiny → 0
        }
        if y & 0x7f80_0000 == 0 || ((y64 - want) / want).abs() > 1.5 / 4096.0 {
            return bad();
        }
        Ok(())
    }
    // rcpps xmm0,xmm1; rsqrtps xmm2,xmm1; rcpss xmm3,xmm1; rsqrtss xmm4,xmm1
    let code = [
        0x0f, 0x53, 0xc1, 0x0f, 0x52, 0xd1, 0xf3, 0x0f, 0x53, 0xd9, 0xf3, 0x0f, 0x52, 0xe1,
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32
    };
    // Every exponent and sign with edge and random mantissas, then random bits.
    let mut inputs = Vec::new();
    for e in 0..256u32 {
        for s in [0, 1u32] {
            for m in [0, 1, 0x40_0000, 0x7f_ffff, 0x0f_ffff, 0x10_0000, 0x7f_f000] {
                inputs.push(s << 31 | e << 23 | m);
            }
        }
    }
    let n0 = inputs.len();
    inputs.extend((0..n0 + 40_000).map(|_| next()));
    inputs.extend([
        0x7e7f_e800,
        0x7e7f_e801,
        0x7e80_0c00,
        0x7e80_0c01,
        0xfe80_0c01,
    ]);
    let pack = |l: [u32; 4]| l.iter().rev().fold(0u128, |a, &x| a << 32 | x as u128);
    for (i, lanes) in inputs.chunks(4).enumerate() {
        let lanes: [u32; 4] =
            core::array::from_fn(|k| lanes.get(k).copied().unwrap_or(0x3f80_0000));
        let mut c = case(&code);
        // RC 0..3, FTZ, DAZ: none may change the estimate.
        c.mxcsr = 0x1f80
            | ((i as u32 & 3) << 13)
            | ((i as u32 >> 2 & 1) << 15)
            | ((i as u32 >> 3 & 1) << 6);
        c.xmm[1] = pack(lanes);
        c.xmm[3] = pack([next(), next(), next(), next()]);
        c.xmm[4] = pack([next(), next(), next(), next()]);
        let s = f.run(&c).unwrap();
        for (k, &x) in lanes.iter().enumerate() {
            let lane = |v: u128| (v >> (32 * k)) as u32;
            check(x, lane(s.xmm[0]), false).unwrap();
            check(x, lane(s.xmm[2]), true).unwrap();
        }
        assert_eq!(
            s.xmm[3] >> 32,
            c.xmm[3] >> 32,
            "rcpss keeps the upper lanes"
        );
        assert_eq!(
            s.xmm[4] >> 32,
            c.xmm[4] >> 32,
            "rsqrtss keeps the upper lanes"
        );
        assert_eq!(s.xmm[3] as u32, s.xmm[0] as u32, "rcpss = rcpps lane 0");
        assert_eq!(s.xmm[4] as u32, s.xmm[2] as u32, "rsqrtss = rsqrtps lane 0");
        assert_eq!(s.mxcsr, c.mxcsr, "no status flags");
    }
}
