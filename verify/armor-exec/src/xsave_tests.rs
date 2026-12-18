//! Execution tests for `XSAVE`, `XSAVE64`, `XSAVEOPT`, `XSAVEOPT64`, `XRSTOR`,
//! and `XRSTOR64` across `Mode::X64` (`avx = false` and `avx = true`, bit-exact
//! against Rosetta 2 on both `MODERN` and `BASELINE`) and `Mode::X86`.

use super::*;
use crate::tests::avx_tests::run_avx;
use armor_core::state::Reason;
use armor_core::{Features, Mode};
use armor_oracle::process::Process;

const RDX: usize = 2;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;

fn opts(avx: bool, features: Features) -> Options {
    Options {
        avx,
        features,
        ..Options::default()
    }
}

/// These cases require a successful reference execution. A reference #UD
/// is not a mismatch against Armor, nor a reason to silently skip a test.
fn rosetta_state(ros: &mut Process, c: &Case) -> State {
    ros.run(c).unwrap_or_else(|fault| {
        let at = fault
            .rip
            .and_then(|rip| rip.checked_sub(c.code_base))
            .and_then(|off| c.code.get(off as usize..))
            .unwrap_or_default();
        panic!(
            "Rosetta reference failed before Armor comparison: {fault}; bytes at RIP={:02x?}",
            &at[..at.len().min(4)]
        )
    })
}

fn make_xmms(seed: u128) -> [u128; 16] {
    core::array::from_fn(|i| {
        let k = i as u128 + 1;
        ((seed ^ k) << 96)
            | ((0x1122_3344u128 ^ (k * 0x101)) << 64)
            | ((0x5566_7788u128 ^ (k * 0x1001)) << 32)
            | (k * 0x0101_0101)
    })
}

/// Emit `vmovdqu ymm{0..15}, [rdi + 32*k]` (loads all 16 256-bit YMM registers from `[rdi]`).
fn emit_load_ymms(code: &mut Vec<u8>) {
    for r in 0..16u8 {
        let r_bit = if r >= 8 { 0 } else { 0x80 };
        let disp = (32 * r as i32).to_le_bytes();
        // VEX.256.F3.0F.WIG 6F /r: vmovdqu ymmR, [rdi + disp32]
        code.extend_from_slice(&[0xc5, r_bit | 0x7e, 0x6f, 0x87 | ((r & 7) << 3)]);
        code.extend_from_slice(&disp);
    }
}

/// Emit `vmovdqu [rsi + 32*k], ymm{0..15}` (stores all 16 256-bit YMM registers to `[rsi]`).
fn emit_store_ymms(code: &mut Vec<u8>) {
    for r in 0..16u8 {
        let r_bit = if r >= 8 { 0 } else { 0x80 };
        let disp = (32 * r as i32).to_le_bytes();
        // VEX.256.F3.0F.WIG 7F /r: vmovdqu [rsi + disp32], ymmR
        code.extend_from_slice(&[0xc5, r_bit | 0x7e, 0x7f, 0x86 | ((r & 7) << 3)]);
        code.extend_from_slice(&disp);
    }
}

/// Full XSAVE / XSAVE64 / XRSTOR / XRSTOR64 round-trip (x87 + MXCSR + XMM0..15 +
/// YMM_Hi0..15) verified bit-exact against Rosetta 2 on both `MODERN` and `BASELINE`.
#[test]
fn xsave_and_xrstor_full_round_trip_matches_rosetta() {
    let mut ros = Process::rosetta().expect("rosetta oracle");
    let xmms = make_xmms(0x10);
    let ymms_hi = make_xmms(0x90);

    for (save, rstor, name) in [
        (
            &[0x0f, 0xae, 0x23][..],
            &[0x0f, 0xae, 0x2b][..],
            "xsave/xrstor",
        ),
        (
            &[0x48, 0x0f, 0xae, 0x23][..],
            &[0x48, 0x0f, 0xae, 0x2b][..],
            "xsave64/xrstor64",
        ),
    ] {
        // 1. Set x87 (FCW=0x0b7f, 3 values, ftst), MXCSR=0x3f85, all 16 YMMs from [rdi],
        //    XSAVE to [rbx] with mask=7, clobber everything (fninit + vzeroall + ldmxcsr 0x1f80),
        //    XRSTOR from [rbx] with mask=7, then read back x87 + YMM0..15 to [rsi] and MXCSR.
        let mut code = Vec::new();
        code.extend_from_slice(&[
            0xdb, 0xe3, // fninit
            0xd9, 0x6c, 0x24, 0x00, // fldcw [rsp]
            0xdd, 0x44, 0x24, 0x08, // fld qword [rsp+0x08]
            0xdd, 0x44, 0x24, 0x10, // fld qword [rsp+0x10]
            0xdd, 0x44, 0x24, 0x18, // fld qword [rsp+0x18]
            0xd9, 0xe4, // ftst
        ]);
        emit_load_ymms(&mut code);
        code.extend_from_slice(&[
            0xb8, 0x07, 0x00, 0x00, 0x00, // mov eax, 7
            0x31, 0xd2, // xor edx, edx
        ]);
        code.extend_from_slice(save); // xsave/xsave64 [rbx]
        // Clobber x87, MXCSR, and all YMM registers before restoring.
        code.extend_from_slice(&[
            0xdb, 0xe3, // fninit
            0xc5, 0xfc, 0x77, // vzeroall
            0x0f, 0xae, 0x54, 0x24, 0x20, // ldmxcsr [rsp+0x20] (0x1f80)
        ]);
        code.extend_from_slice(rstor); // xrstor/xrstor64 [rbx]
        // Dump restored x87 state to [rsp+0x30..] and all 16 YMMs to [rsi].
        code.extend_from_slice(&[
            0xd9, 0x7c, 0x24, 0x30, // fnstcw [rsp+0x30]
            0xdd, 0x7c, 0x24, 0x32, // fnstsw [rsp+0x32]
            0xdd, 0x5c, 0x24, 0x38, // fstp qword [rsp+0x38]
            0xdd, 0x5c, 0x24, 0x40, // fstp qword [rsp+0x40]
            0xdd, 0x5c, 0x24, 0x48, // fstp qword [rsp+0x48]
            0xd9, 0xe5, // fxam (now empty!)
            0xdf, 0xe0, // fnstsw ax
        ]);
        emit_store_ymms(&mut code);

        let mut c = case(&code);
        c.mem.resize(0x2000, 0);
        c.gpr[RSP] = MEM_BASE + 0x100;
        c.gpr[RDI] = MEM_BASE + 0x200; // 512 B YMM input
        c.gpr[RSI] = MEM_BASE + 0x400; // 512 B YMM output
        c.gpr[RBX] = MEM_BASE + 0x800; // 64-byte aligned XSAVE area (832 B)
        c.mxcsr = 0x3f85;
        // x87 inputs at [rsp]:
        c.mem[0x100..0x102].copy_from_slice(&0x0b7fu16.to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&1.5f64.to_bits().to_le_bytes());
        c.mem[0x110..0x118].copy_from_slice(&(-42.25f64).to_bits().to_le_bytes());
        c.mem[0x118..0x120].copy_from_slice(&0.125f64.to_bits().to_le_bytes());
        c.mem[0x120..0x124].copy_from_slice(&0x1f80u32.to_le_bytes());
        // YMM0..15 inputs at [rdi]:
        for k in 0..16 {
            let off = 0x200 + 32 * k;
            c.mem[off..off + 16].copy_from_slice(&xmms[k].to_le_bytes());
            c.mem[off + 16..off + 32].copy_from_slice(&ymms_hi[k].to_le_bytes());
        }
        // Pre-fill XSAVE area with 0x5a sentinel, except header (512..576) = 0.
        c.mem[0x800..0x800 + 832].fill(0x5a);
        c.mem[0x800 + 512..0x800 + 576].fill(0);

        let sr = rosetta_state(&mut ros, &c);
        for features in [Features::MODERN, Features::BASELINE] {
            let (_g, mut f) = armor_with(opts(true, features));
            let sf = f.run(&c).unwrap();
            assert_eq!(sf.mxcsr, sr.mxcsr, "{name} mxcsr");
            assert_eq!(sf.xmm, sr.xmm, "{name} xmm");
            assert_eq!(sf.gpr[RAX] & 0x4700, 0x4100, "{name} empty fxam");
            // Check saved XSAVE area byte-for-byte vs Rosetta!
            let af = &sf.mem[0x800..0x800 + 832];
            let ar = &sr.mem[0x800..0x800 + 832];
            assert_eq!(read_u16(af, 0), read_u16(ar, 0), "{name} FCW");
            assert_eq!(
                read_u16(af, 2) & 0x7f00,
                read_u16(ar, 2) & 0x7f00,
                "{name} FSW"
            );
            assert_eq!(af[4], ar[4], "{name} abridged FTW");
            assert_eq!(&af[24..32], &ar[24..32], "{name} MXCSR/MXCSR_MASK");
            // Note: Rosetta 2's XSAVE has a known erratum that writes -QNaN (0xffffc000...)
            // to ST0..7 (whereas Rosetta's FXSAVE and Intel SDM write exact binary80 values).
            // Verify Armor's XSAVE ST0..2 match exact SDM binary80 encodings (and round-trip!).
            for (k, val) in [(0usize, 0.125f64), (1, -42.25), (2, 1.5)] {
                let (lo, hi) = armor_core::x87::f64_to_f80(val.to_bits());
                let mut want = [0u8; 10];
                want[0..8].copy_from_slice(&lo.to_le_bytes());
                want[8..10].copy_from_slice(&hi.to_le_bytes());
                assert_eq!(
                    &af[32 + 16 * k..42 + 16 * k],
                    &want,
                    "{name} ST({k}) binary80"
                );
            }
            assert_eq!(&af[160..416], &ar[160..416], "{name} XMM0..15 save");
            assert!(
                af[416..512].iter().all(|&b| b == 0x5a),
                "{name} bytes 416..512 untouched"
            );
            assert_eq!(&af[512..576], &ar[512..576], "{name} XSAVE header");
            assert_eq!(
                u64::from_le_bytes(af[512..520].try_into().unwrap()),
                7,
                "{name} xstate_bv"
            );
            assert_eq!(&af[576..832], &ar[576..832], "{name} YMM_Hi128 save");
            // Check restored YMM0..15 dumped to [rsi] and restored x87 at [rsp+0x30..]!
            assert_eq!(
                &sf.mem[0x400..0x600],
                &sr.mem[0x400..0x600],
                "{name} restored YMM0..15"
            );
            assert_eq!(read_u16(&sf.mem, 0x130), 0x0b7f, "{name} restored FCW");
            assert_eq!(
                read_u16(&sf.mem, 0x132) & 0x7f00,
                read_u16(&sr.mem, 0x132) & 0x7f00,
                "{name} restored FSW"
            );
            assert_eq!(read_f64(&sf.mem, 0x138), 0.125);
            assert_eq!(read_f64(&sf.mem, 0x140), -42.25);
            assert_eq!(read_f64(&sf.mem, 0x148), 1.5);
        }
    }
}

/// Partial `EDX:EAX` masks for `XSAVE` cross-checked with Rosetta 2.
#[test]
fn xsave_partial_masks_match_rosetta() {
    let mut ros = Process::rosetta().expect("rosetta oracle");
    let xmms = make_xmms(0x21);
    let ymms_hi = make_xmms(0xa5);

    // Compare XSAVE with partial masks (0, 1, 2, 3, 4, 7, ~0) against Rosetta 2 (avx=true).
    for (mask_lo, mask_hi, init_bv, want_bv) in [
        (0u32, 0xdead_beefu32, 0x5u64, 0x5u64),
        (1, 0, 0x6, 0x7),
        (2, 0, 0x5, 0x7),
        (4, 0, 0x3, 0x7),
        (3, 0, 0x4, 0x7),
        (7, 0, 0x0, 0x7),
        (0xffff_ffff, 0xffff_ffff, 0x0, 0x7),
    ] {
        let mut code = Vec::new();
        code.extend_from_slice(&[0xdb, 0xe3, 0xd9, 0xe8]); // fninit; fld1
        emit_load_ymms(&mut code);
        code.extend_from_slice(&[0x0f, 0xae, 0x23]); // xsave [rbx]
        let mut c = case(&code);
        c.mem.resize(0x1000, 0);
        c.gpr[RAX] = u64::from(mask_lo);
        c.gpr[RDX] = u64::from(mask_hi);
        c.gpr[RDI] = MEM_BASE + 0x100;
        c.gpr[RBX] = MEM_BASE + 0x400;
        c.mxcsr = 0x5f83;
        for k in 0..16 {
            let off = 0x100 + 32 * k;
            c.mem[off..off + 16].copy_from_slice(&xmms[k].to_le_bytes());
            c.mem[off + 16..off + 32].copy_from_slice(&ymms_hi[k].to_le_bytes());
        }
        c.mem[0x400..0x400 + 832].fill(0x5a);
        c.mem[0x400 + 512..0x400 + 520].copy_from_slice(&init_bv.to_le_bytes());
        let xcomp_sentinel = 0x1234_5678_9abc_def0u64;
        c.mem[0x400 + 520..0x400 + 528].copy_from_slice(&xcomp_sentinel.to_le_bytes());

        let sr = rosetta_state(&mut ros, &c);
        let (_g, mut f) = armor_with(opts(true, Features::MODERN));
        let sf = f.run(&c).unwrap();
        let af = &sf.mem[0x400..0x400 + 832];
        let ar = &sr.mem[0x400..0x400 + 832];
        let eff = mask_lo & 7;

        assert_eq!(
            u64::from_le_bytes(af[512..520].try_into().unwrap()),
            want_bv,
            "mask={mask_lo:#x} xstate_bv"
        );
        assert_eq!(
            &af[512..520],
            &ar[512..520],
            "mask={mask_lo:#x} xstate_bv vs rosetta"
        );
        // XCOMP_BV (+520) and reserved (+528..+576) untouched.
        assert_eq!(
            u64::from_le_bytes(af[520..528].try_into().unwrap()),
            xcomp_sentinel
        );
        assert!(af[528..576].iter().all(|&b| b == 0x5a));
        assert!(af[416..512].iter().all(|&b| b == 0x5a));

        if eff & 1 != 0 {
            assert_eq!(read_u16(af, 0), read_u16(ar, 0), "mask={eff} FCW");
            assert_eq!(af[4], ar[4], "mask={eff} FTW");
            // Verify ST(0) = 1.0 in binary80 (Rosetta 2's XSAVE writes -QNaN here).
            let (lo, hi) = armor_core::x87::f64_to_f80(1.0f64.to_bits());
            let mut want = [0u8; 10];
            want[0..8].copy_from_slice(&lo.to_le_bytes());
            want[8..10].copy_from_slice(&hi.to_le_bytes());
            assert_eq!(&af[32..42], &want, "mask={eff} ST(0)");
        } else {
            assert!(af[0..24].iter().all(|&b| b == 0x5a), "mask={eff} x87 hdr");
            assert!(af[32..160].iter().all(|&b| b == 0x5a), "mask={eff} x87 st");
        }
        // SDM Vol. 2: MXCSR/MXCSR_MASK saved iff RFBM[1]=1 or RFBM[2]=1.
        // (Rosetta 2 also writes MXCSR on mask=1; verify exact match when eff & 6 != 0
        // and verify SDM preservation when eff & 6 == 0.)
        if eff & 6 != 0 {
            assert_eq!(&af[24..32], &ar[24..32], "mask={eff} MXCSR/MXCSR_MASK");
            assert_eq!(u32::from_le_bytes(af[24..28].try_into().unwrap()), 0x5f83);
            assert_eq!(u32::from_le_bytes(af[28..32].try_into().unwrap()), 0xffff);
        } else {
            assert!(
                af[24..32].iter().all(|&b| b == 0x5a),
                "mask={eff} mxcsr untouched"
            );
        }
        if eff & 2 != 0 {
            assert_eq!(&af[160..416], &ar[160..416], "mask={eff} XMM0..15");
        } else {
            assert!(
                af[160..416].iter().all(|&b| b == 0x5a),
                "mask={eff} XMM untouched"
            );
        }
        if eff & 4 != 0 {
            assert_eq!(&af[576..832], &ar[576..832], "mask={eff} YMM_Hi128");
        } else {
            assert!(
                af[576..832].iter().all(|&b| b == 0x5a),
                "mask={eff} YMM_Hi untouched"
            );
        }
    }
}

/// Keep the Armor-only checks running even if Rosetta rejects XSAVE.
#[test]
fn xsave_xsaveopt_and_xcr0_gating() {
    let xmms = make_xmms(0x21);
    let ymms_hi = make_xmms(0xa5);

    // XSAVE with `!avx` (`XCR0 = 3`): mask=7 must only save bits 0..1 and leave +576..+832
    //    and bit 2 of xstate_bv untouched; also verify XSAVEOPT and XSAVEOPT64 in !avx and avx.
    for avx in [false, true] {
        for save in [
            &[0x0f, 0xae, 0x23][..],       // xsave [rbx]
            &[0x48, 0x0f, 0xae, 0x23][..], // xsave64 [rbx]
            &[0x0f, 0xae, 0x33][..],       // xsaveopt [rbx]
            &[0x48, 0x0f, 0xae, 0x33][..], // xsaveopt64 [rbx]
        ] {
            let mut c = case(save);
            c.mem.resize(0x1000, 0);
            c.gpr[RAX] = 7;
            c.gpr[RDX] = 0xffff_ffff;
            c.gpr[RBX] = MEM_BASE + 0x400;
            c.xmm = xmms;
            c.mxcsr = 0x3f81;
            c.mem[0x400..0x400 + 832].fill(0x5a);
            c.mem[0x400 + 512..0x400 + 520].copy_from_slice(&0u64.to_le_bytes());

            let (_g, mut f) = armor_with(opts(avx, Features::MODERN));
            let (stop, sf, _) = run_avx(&mut f, &c, ymms_hi);
            assert_eq!(stop, Stop::Done);
            let area = &sf.mem[0x400..0x400 + 832];
            let want_bv = if avx { 7u64 } else { 3u64 };
            assert_eq!(
                u64::from_le_bytes(area[512..520].try_into().unwrap()),
                want_bv,
                "avx={avx} {save:02x?}"
            );
            assert_eq!(u32::from_le_bytes(area[24..28].try_into().unwrap()), 0x3f81);
            for k in 0..16 {
                let got_x =
                    u128::from_le_bytes(area[160 + 16 * k..176 + 16 * k].try_into().unwrap());
                assert_eq!(got_x, xmms[k], "xmm{k}");
                if avx {
                    let got_y =
                        u128::from_le_bytes(area[576 + 16 * k..592 + 16 * k].try_into().unwrap());
                    assert_eq!(got_y, ymms_hi[k], "ymm_hi{k}");
                }
            }
            if !avx {
                assert!(
                    area[576..832].iter().all(|&b| b == 0x5a),
                    "!avx must not touch +576..+832"
                );
            }
        }
    }
}

/// `XRSTOR` init-from-zero (`xstate_bv[k] == 0`), selective component restore,
/// and MXCSR behavior (`RFBM[1] | RFBM[2]` loads MXCSR even when `xstate_bv == 0`),
/// verified bit-exact against Rosetta 2 across all `(rfbm, xstate_bv)` combinations.
#[test]
fn xrstor_init_from_zero_and_mxcsr_matrix_matches_rosetta() {
    let mut ros = Process::rosetta().expect("rosetta oracle");
    let pre_xmm = make_xmms(0x33);
    let pre_ymm = make_xmms(0x44);
    let img_xmm = make_xmms(0x77);
    let img_ymm = make_xmms(0x88);

    // Prepare a valid 832-byte XSAVE image with distinct x87 (FCW=0x0b7f, ST0=3.5),
    // MXCSR=0x5f83, XMM=img_xmm, YMM_Hi=img_ymm.
    let mut base_img = vec![0u8; 832];
    base_img[0..2].copy_from_slice(&0x0b7fu16.to_le_bytes()); // FCW
    base_img[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // FSW (TOP=7)
    base_img[4] = 0x80; // abridged FTW: slot 7 valid
    base_img[24..28].copy_from_slice(&0x5f83u32.to_le_bytes()); // MXCSR
    base_img[28..32].copy_from_slice(&0xffffu32.to_le_bytes());
    let (lo, hi) = armor_core::x87::f64_to_f80(3.5f64.to_bits());
    base_img[32..40].copy_from_slice(&lo.to_le_bytes());
    base_img[40..42].copy_from_slice(&hi.to_le_bytes());
    for k in 0..16 {
        base_img[160 + 16 * k..176 + 16 * k].copy_from_slice(&img_xmm[k].to_le_bytes());
        base_img[576 + 16 * k..592 + 16 * k].copy_from_slice(&img_ymm[k].to_le_bytes());
    }

    // Test every combination of (rfbm, xstate_bv) covering:
    // - rfbm=0 (no-op), rfbm=1 (x87 only), rfbm=2 (SSE only), rfbm=4 (AVX only),
    //   rfbm=3 (x87+SSE), rfbm=7 (all)
    // - xstate_bv=0 (init all requested, STILL load MXCSR if rfbm & 6 != 0!),
    //   xstate_bv=1, xstate_bv=2, xstate_bv=4, xstate_bv=5, xstate_bv=7
    for rfbm in [0u32, 1, 2, 4, 3, 7] {
        for bv in [0u64, 1, 2, 4, 5, 7] {
            let mut code = Vec::new();
            // Pre-populate non-default x87 (FCW=0x0f7f, ST0=7.25) and YMM0..15 from [rdi].
            code.extend_from_slice(&[
                0xdb, 0xe3, // fninit
                0xd9, 0x6c, 0x24, 0x00, // fldcw [rsp] (0x0f7f)
                0xdd, 0x44, 0x24, 0x08, // fld qword [rsp+8] (7.25)
            ]);
            emit_load_ymms(&mut code);
            // XRSTOR [rbx] with EAX=rfbm, EDX=0
            code.extend_from_slice(&[0x0f, 0xae, 0x2b]);
            // Dump post-XRSTOR x87 (FCW, FSW, FXAM, ST0) to [rsp+0x20..] and YMM0..15 to [rsi].
            code.extend_from_slice(&[
                0xd9, 0x7c, 0x24, 0x20, // fnstcw [rsp+0x20]
                0xdd, 0x7c, 0x24, 0x22, // fnstsw [rsp+0x22]
                0xd9, 0xe5, // fxam
                0xdf, 0xe0, // fnstsw ax (FXAM result)
                0xdd, 0x5c, 0x24, 0x28, // fstp qword [rsp+0x28]
            ]);
            emit_store_ymms(&mut code);

            let mut c = case(&code);
            c.mem.resize(0x2000, 0);
            c.gpr[RAX] = u64::from(rfbm);
            c.gpr[RDX] = 0;
            c.gpr[RSP] = MEM_BASE + 0x100;
            c.gpr[RDI] = MEM_BASE + 0x200;
            c.gpr[RSI] = MEM_BASE + 0x400;
            c.gpr[RBX] = MEM_BASE + 0x800;
            c.mxcsr = 0x1f80;
            c.mem[0x100..0x102].copy_from_slice(&0x0f7fu16.to_le_bytes());
            c.mem[0x108..0x110].copy_from_slice(&7.25f64.to_bits().to_le_bytes());
            for k in 0..16 {
                let off = 0x200 + 32 * k;
                c.mem[off..off + 16].copy_from_slice(&pre_xmm[k].to_le_bytes());
                c.mem[off + 16..off + 32].copy_from_slice(&pre_ymm[k].to_le_bytes());
            }
            let mut img = base_img.clone();
            img[512..520].copy_from_slice(&bv.to_le_bytes());
            c.mem[0x800..0x800 + 832].copy_from_slice(&img);

            let sr = rosetta_state(&mut ros, &c);
            for features in [Features::MODERN, Features::BASELINE] {
                let (_g, mut f) = armor_with(opts(true, features));
                let sf = f.run(&c).unwrap();

                // MXCSR: loaded from +24 (0x5f83) iff (rfbm & 6) != 0, regardless of bv!
                let want_mx = if rfbm & 6 != 0 { 0x5f83 } else { 0x1f80 };
                assert_eq!(sr.mxcsr, want_mx, "rosetta rfbm={rfbm} bv={bv}");
                assert_eq!(sf.mxcsr, sr.mxcsr, "armor rfbm={rfbm} bv={bv} mxcsr");

                // All 16 YMMs (both low XMM and high YMM_Hi) must match Rosetta bit-for-bit!
                assert_eq!(
                    &sf.mem[0x400..0x600],
                    &sr.mem[0x400..0x600],
                    "rfbm={rfbm} bv={bv} YMM0..15 (afp={})",
                    features.afp
                );
                // x87 FCW, FSW TOP, FXAM empty/normal, and ST(0) value:
                // (Note: Rosetta 2's XRSTOR loads 0.0 into ST(0) on xstate_bv[0]=1; check
                // FCW & TOP against Rosetta 2, and check ST(0) & FXAM against Intel SDM!)
                assert_eq!(
                    read_u16(&sf.mem, 0x120),
                    read_u16(&sr.mem, 0x120),
                    "rfbm={rfbm} bv={bv} FCW"
                );
                assert_eq!(
                    read_u16(&sf.mem, 0x122) & 0x3800,
                    read_u16(&sr.mem, 0x122) & 0x3800,
                    "rfbm={rfbm} bv={bv} TOP"
                );
                if rfbm & 1 == 0 {
                    // Component 0 not requested: x87 untouched (7.25, Normal = 0x0400).
                    assert_eq!(sf.gpr[RAX] & 0x4500, sr.gpr[RAX] & 0x4500);
                    assert_eq!(read_f64(&sf.mem, 0x128), 7.25);
                } else if bv & 1 != 0 {
                    // Component 0 restored from base_img: ST(0) = 3.5, Normal (0x0400).
                    assert_eq!(sf.gpr[RAX] & 0x4500, 0x0400, "rfbm={rfbm} bv={bv} FXAM");
                    assert_eq!(read_f64(&sf.mem, 0x128), 3.5, "rfbm={rfbm} bv={bv} ST(0)");
                } else {
                    // Initialized x87: FCW=0x037f, TOP=0, FXAM=empty (C3|C0 = 0x4100).
                    assert_eq!(sf.gpr[RAX] & 0x4500, sr.gpr[RAX] & 0x4500);
                    assert_eq!(read_u16(&sf.mem, 0x120), 0x037f);
                    assert_eq!(read_u16(&sf.mem, 0x122) & 0x3800, 0);
                    assert_eq!(sf.gpr[RAX] & 0x4500, 0x4100);
                }
            }
        }
    }
}

/// `#GP` checks (64-byte alignment, invalid `xstate_bv`, non-zero `xcomp_bv`,
/// non-zero reserved header bytes, reserved `MXCSR` bits) and access-fault I3
/// exactness (including 576-byte page-boundary straddling).
#[test]
fn xsave_and_xrstor_gp_and_access_faults_preserve_i3() {
    let xmms = make_xmms(0x55);
    let ymms_hi = make_xmms(0x66);

    for avx in [false, true] {
        let (_g, mut f) = armor_with(opts(avx, Features::MODERN));

        // 1. Misaligned pointer (not 64-byte aligned) -> #GP, even with mask=0, zero mutation.
        for code in [
            &[0x0f, 0xae, 0x23][..],       // xsave [rbx]
            &[0x48, 0x0f, 0xae, 0x23][..], // xsave64 [rbx]
            &[0x0f, 0xae, 0x33][..],       // xsaveopt [rbx]
            &[0x48, 0x0f, 0xae, 0x33][..], // xsaveopt64 [rbx]
            &[0x0f, 0xae, 0x2b][..],       // xrstor [rbx]
            &[0x48, 0x0f, 0xae, 0x2b][..], // xrstor64 [rbx]
        ] {
            for off in [1u64, 4, 16, 32, 48] {
                for mask in [0u64, 7] {
                    let mut c = case(code);
                    c.mem.fill(0xaa);
                    c.gpr[RAX] = mask;
                    c.gpr[RBX] = MEM_BASE + 0x100 + off;
                    c.xmm = xmms;
                    c.mxcsr = 0x1f80;
                    let (stop, st, yh) = run_avx(&mut f, &c, ymms_hi);
                    assert_eq!(
                        stop,
                        Stop::Fault {
                            reason: Reason::Protection,
                            rip: CODE_BASE
                        },
                        "avx={avx} {code:02x?} off={off} mask={mask}"
                    );
                    assert_eq!(st.xmm, xmms);
                    assert_eq!(yh, ymms_hi);
                    assert_eq!(st.mxcsr, 0x1f80);
                    assert!(st.mem.iter().all(|&b| b == 0xaa));
                }
            }
        }

        // 2. XRSTOR header #GP checks (even with mask = 0!):
        //    - (xstate_bv & !xcr0) != 0 (bit 2 when !avx; bit 3 / bit 63 always)
        //    - xcomp_bv != 0 (bit 0 or bit 63 compacted form)
        //    - any reserved byte in +528..+576 != 0
        let bad_bvs: &[u64] = if avx {
            &[8, 1 << 63, 0x100]
        } else {
            &[4, 7, 8, 1 << 63]
        };
        for &bad_bv in bad_bvs {
            for mask in [0u64, 7] {
                let mut c = case(&[0x0f, 0xae, 0x2b]); // xrstor [rbx]
                c.mem.resize(0x1000, 0);
                c.gpr[RAX] = mask;
                c.gpr[RBX] = MEM_BASE + 0x100;
                c.xmm = xmms;
                c.mxcsr = 0x1f80;
                c.mem[0x100 + 24..0x100 + 28].copy_from_slice(&0x1f80u32.to_le_bytes());
                c.mem[0x100 + 512..0x100 + 520].copy_from_slice(&bad_bv.to_le_bytes());
                let (stop, st, yh) = run_avx(&mut f, &c, ymms_hi);
                assert_eq!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Protection,
                        rip: CODE_BASE
                    },
                    "avx={avx} bad_bv={bad_bv:#x} mask={mask}"
                );
                assert_eq!(st.xmm, xmms);
                assert_eq!(yh, ymms_hi);
                assert_eq!(st.mxcsr, 0x1f80);
            }
        }
        for bad_comp in [1u64, 1 << 63, (1 << 63) | 7] {
            let mut c = case(&[0x48, 0x0f, 0xae, 0x2b]); // xrstor64 [rbx]
            c.mem.resize(0x1000, 0);
            c.gpr[RAX] = 0;
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.xmm = xmms;
            c.mxcsr = 0x1f80;
            c.mem[0x100 + 520..0x100 + 528].copy_from_slice(&bad_comp.to_le_bytes());
            let (stop, st, yh) = run_avx(&mut f, &c, ymms_hi);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Protection,
                    rip: CODE_BASE
                },
                "avx={avx} xcomp_bv={bad_comp:#x}"
            );
            assert_eq!(st.xmm, xmms);
            assert_eq!(yh, ymms_hi);
        }
        for res_off in [528usize, 550, 575] {
            let mut c = case(&[0x0f, 0xae, 0x2b]);
            c.mem.resize(0x1000, 0);
            c.gpr[RAX] = 0;
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.xmm = xmms;
            c.mxcsr = 0x1f80;
            c.mem[0x100 + res_off] = 1;
            let (stop, st, yh) = run_avx(&mut f, &c, ymms_hi);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Protection,
                    rip: CODE_BASE
                },
                "avx={avx} reserved[{res_off}]"
            );
            assert_eq!(st.xmm, xmms);
            assert_eq!(yh, ymms_hi);
        }

        // 3. XRSTOR reserved MXCSR bits (31:16): #GP iff (mask & 6) != 0 (regardless of xstate_bv!).
        for (mask, bv, want_gp) in [
            (0u64, 0u64, false),
            (1, 0, false),
            (1, 3, false),
            (2, 0, true),
            (2, 2, true),
            (4, 0, avx),
            (7, 3, true),
        ] {
            let mut c = case(&[0x0f, 0xae, 0x2b]);
            c.mem.resize(0x1000, 0);
            c.gpr[RAX] = mask;
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.xmm = xmms;
            c.mxcsr = 0x1f80;
            c.mem[0x100 + 24..0x100 + 28].copy_from_slice(&0x0001_1f80u32.to_le_bytes());
            c.mem[0x100 + 512..0x100 + 520].copy_from_slice(&bv.to_le_bytes());
            let (stop, st, yh) = run_avx(&mut f, &c, ymms_hi);
            if want_gp {
                assert_eq!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Protection,
                        rip: CODE_BASE
                    },
                    "avx={avx} bad_mx mask={mask} bv={bv}"
                );
                assert_eq!(st.xmm, xmms);
                assert_eq!(yh, ymms_hi);
                assert_eq!(st.mxcsr, 0x1f80);
            } else {
                assert_eq!(stop, Stop::Done, "avx={avx} bad_mx mask={mask} bv={bv}");
                assert_eq!(st.mxcsr, 0x1f80);
            }
        }
    }

    // 4. Page-boundary (576 bytes before unmapped page) & read-only/unmapped access faults (I3!).
    let (_g, mut f_avx) = armor_with(opts(true, Features::MODERN));
    let page_base = MEM_BASE + 0x40000;
    let map = host::Mapping::new(page_base, 1).unwrap();
    let page_len = map.bytes().len();
    let edge = page_base + page_len as u64 - 576; // 64-byte aligned, +576 is unmapped!
    // SAFETY: `edge..edge+576` lies inside our newly mapped writable page.
    unsafe {
        core::ptr::write_bytes(edge as *mut u8, 0, 576);
        let mx = 0x5f83u32;
        core::ptr::copy_nonoverlapping(mx.to_le_bytes().as_ptr(), (edge + 24) as *mut u8, 4);
    }

    // 4a. XSAVE(edge, mask=3) with avx=true: must NOT touch +576 -> succeeds!
    let mut c = case(&[0x0f, 0xae, 0x23]);
    c.gpr[RAX] = 3;
    c.gpr[RBX] = edge;
    c.xmm = xmms;
    c.mxcsr = 0x3f85;
    let (stop, _, _) = run_avx(&mut f_avx, &c, ymms_hi);
    assert_eq!(stop, Stop::Done, "xsave mask=3 at 576B edge");

    // 4b. XSAVE(edge, mask=7) with avx=true: faults on +576 with exact RIP and registers intact.
    c.gpr[RAX] = 7;
    let (stop, st, yh) = run_avx(&mut f_avx, &c, ymms_hi);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE
        },
        "xsave mask=7 at 576B edge"
    );
    assert_eq!(st.xmm, xmms);
    assert_eq!(yh, ymms_hi);

    // 4c. XRSTOR(edge, mask=7) with xstate_bv=3: must NOT read +576; zeros YMM_Hi0..15!
    // SAFETY: `edge + 512..edge + 520` is inside our writable `map` page.
    unsafe {
        let bv = 3u64;
        core::ptr::copy_nonoverlapping(bv.to_le_bytes().as_ptr(), (edge + 512) as *mut u8, 8);
    }
    let mut cr = case(&[0x0f, 0xae, 0x2b]);
    cr.gpr[RAX] = 7;
    cr.gpr[RBX] = edge;
    cr.xmm = [0x1111; 16];
    cr.mxcsr = 0x1f80;
    let (stop, st, yh) = run_avx(&mut f_avx, &cr, ymms_hi);
    assert_eq!(stop, Stop::Done, "xrstor mask=7 bv=3 at 576B edge");
    assert_eq!(st.xmm, xmms);
    assert_eq!(st.mxcsr, 0x3f85);
    assert_eq!(yh, [0; 16], "xrstor bv=3 must zero ymm_hi");

    // 4d. XRSTOR(edge, mask=7) with xstate_bv=7: faults on +576 probe BEFORE mutating MXCSR/XMM/YMM_Hi!
    // SAFETY: `edge + 512..edge + 520` is inside our writable `map` page.
    unsafe {
        let bv = 7u64;
        core::ptr::copy_nonoverlapping(bv.to_le_bytes().as_ptr(), (edge + 512) as *mut u8, 8);
    }
    let pre_x = [0x2222u128; 16];
    let pre_y = [0x3333u128; 16];
    cr.xmm = pre_x;
    cr.mxcsr = 0x1f80;
    let (stop, st, yh) = run_avx(&mut f_avx, &cr, pre_y);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE
        },
        "xrstor mask=7 bv=7 at 576B edge"
    );
    assert_eq!(st.mxcsr, 0x1f80, "I3: MXCSR untouched on straddling #PF");
    assert_eq!(st.xmm, pre_x, "I3: XMM untouched on straddling #PF");
    assert_eq!(yh, pre_y, "I3: YMM_Hi untouched on straddling #PF");

    // 4e. XSAVE [0], XRSTOR [0], XSAVE [ro]: exact Access faults.
    // SAFETY: `page_base..page_base + page_len` is our own private mapping.
    let rc = unsafe { libc::mprotect(page_base as *mut libc::c_void, page_len, libc::PROT_READ) };
    assert_eq!(rc, 0);
    for (code, addr) in [
        (&[0x0f, 0xae, 0x23][..], 0u64),
        (&[0x0f, 0xae, 0x23][..], page_base),
        (&[0x0f, 0xae, 0x2b][..], 0u64),
    ] {
        let mut cf = case(code);
        cf.gpr[RAX] = 7;
        cf.gpr[RBX] = addr;
        cf.xmm = pre_x;
        cf.mxcsr = 0x1f80;
        let (stop, st, yh) = run_avx(&mut f_avx, &cf, pre_y);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            },
            "code={code:02x?} addr={addr:#x}"
        );
        assert_eq!(st.xmm, pre_x);
        assert_eq!(yh, pre_y);
        assert_eq!(st.mxcsr, 0x1f80);
    }
    drop(map);
}

/// `Mode::X86` (32-bit) `XSAVE`, `XSAVEOPT`, and `XRSTOR` (`avx = false` and `avx = true`):
/// touches only `XMM0..7` (and `YMM_Hi0..7`), preserves `ESP`, enforces alignment/header `#GP`.
#[test]
fn x86_xsave_and_xrstor_round_trip_and_faults() {
    const GUEST_BASE: u64 = 0x90_0000_0000;
    const HOST_STACK: u64 = 0x91_0000_0000;
    const HOST_STACK_LEN: usize = 0x4_0000;
    const EIP: u64 = 0x0040_1000;
    const MEM: u32 = 0x0010_0000;
    const MEM_LEN: usize = 0x1_0000;
    const ESP0: u32 = 0x0010_7ff4;

    let xmms = make_xmms(0x19);
    let ymms_hi = make_xmms(0x73);
    let hi8_sentinel = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;

    for avx in [false, true] {
        let _g = lock();
        let mut f = Armor::with_options(Options {
            mode: Mode::X86,
            guest_base: GUEST_BASE,
            avx,
            ..Options::default()
        })
        .unwrap();
        let mut mem = Mapping::new(GUEST_BASE + u64::from(MEM), MEM_LEN).unwrap();
        let _stack = Mapping::new(HOST_STACK, HOST_STACK_LEN).unwrap();
        let host_sp = HOST_STACK + HOST_STACK_LEN as u64 - 64;

        let run32 = |f: &mut Armor,
                     mem: &Mapping,
                     code: &[u8],
                     init: &dyn Fn(&mut CpuState)|
         -> (Stop, Box<CpuState>) {
            let t = f.thread.as_mut().unwrap();
            let st: &mut CpuState = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = host_sp;
            st.set_esp(ESP0);
            st.rip = EIP;
            st.fuel = FUEL;
            st.mxcsr = 0x1f80;
            st.xmm = [0; 16];
            st.ymm_hi = [0; 16];
            st.reset_x87();
            st.seg_base = [0, 0];
            load_flags(st, 2);
            init(st);
            let end = EIP + code.len() as u64;
            f.cache.invalidate(None, EIP, end + 16);
            let (jit_lo, jit_hi) = f.cache.code_range();
            let _armed = fault::arm(fault::Ctx {
                jit_lo,
                jit_hi,
                trap_glue: f.cache.glue().trap,
                index: f.cache.index(),
                mem_lo: mem.base,
                mem_hi: mem.base + mem.len as u64,
                smc: &*f.cache,
            });
            let fetch = slice_fetch(EIP, code);
            let stop = f.cache.run(t, &fetch, Some(end));
            drop(_armed);
            let out = Box::new(*t.state);
            assert_eq!(out.gpr[4], host_sp, "host SP clobbered");
            (stop, out)
        };

        let area_off = 0x1000usize;
        let area_addr = MEM + area_off as u32; // 64-byte aligned

        // 1. XSAVE and XSAVEOPT save x87 + MXCSR + XMM0..7 (+ YMM_Hi0..7 when avx), leaving
        //    bytes +288..+416 (XMM8..15) and +704..+832 (YMM_Hi8..15) untouched!
        for save in [&[0x0f, 0xae, 0x23][..], &[0x0f, 0xae, 0x33][..]] {
            mem.bytes_mut()[area_off..area_off + 832].fill(0x5a);
            mem.bytes_mut()[area_off + 512..area_off + 576].fill(0);
            let mut code = vec![0xdb, 0xe3, 0xd9, 0xe8]; // fninit; fld1
            code.extend_from_slice(save);
            let (stop, st) = run32(&mut f, &mem, &code, &|s| {
                s.gpr[RAX] = 7;
                s.gpr[RBX] = u64::from(area_addr);
                s.mxcsr = 0x3f85;
                s.xmm = xmms;
                s.ymm_hi = ymms_hi;
                s.ymm_dirty();
            });
            assert_eq!(stop, Stop::Done, "x86 avx={avx} {save:02x?}");
            assert_eq!(st.esp(), ESP0, "esp unchanged");
            let area = &mem.bytes()[area_off..area_off + 832];
            assert_eq!(
                u64::from_le_bytes(area[512..520].try_into().unwrap()),
                if avx { 7 } else { 3 }
            );
            assert_eq!(u32::from_le_bytes(area[24..28].try_into().unwrap()), 0x3f85);
            for k in 0..8 {
                let got_x =
                    u128::from_le_bytes(area[160 + 16 * k..176 + 16 * k].try_into().unwrap());
                assert_eq!(got_x, xmms[k], "x86 xmm{k}");
                if avx {
                    let got_y =
                        u128::from_le_bytes(area[576 + 16 * k..592 + 16 * k].try_into().unwrap());
                    assert_eq!(got_y, ymms_hi[k], "x86 ymm_hi{k}");
                }
            }
            assert!(
                area[288..416].iter().all(|&b| b == 0x5a),
                "x86 XMM8..15 bytes untouched"
            );
            if avx {
                assert!(
                    area[704..832].iter().all(|&b| b == 0x5a),
                    "x86 YMM_Hi8..15 bytes untouched"
                );
            } else {
                assert!(area[576..832].iter().all(|&b| b == 0x5a));
            }
        }

        // 2. XRSTOR restores XMM0..7 (+ YMM_Hi0..7 when avx) and x87 + MXCSR, leaving
        //    XMM8..15, YMM_Hi8..15, and ESP untouched!
        let (stop, st) = run32(&mut f, &mem, &[0x0f, 0xae, 0x2b], &|s| {
            s.gpr[RAX] = 7;
            s.gpr[RBX] = u64::from(area_addr);
            s.mxcsr = 0x1f80;
            s.xmm = [hi8_sentinel; 16];
            s.ymm_hi = [hi8_sentinel; 16];
            s.ymm_dirty();
        });
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.esp(), ESP0);
        assert_eq!(st.mxcsr, 0x3f85);
        for k in 0..8 {
            assert_eq!(st.xmm[k], xmms[k], "x86 restored xmm{k}");
            if avx {
                assert_eq!(st.ymm_hi[k], ymms_hi[k], "x86 restored ymm_hi{k}");
            } else {
                assert_eq!(st.ymm_hi[k], hi8_sentinel);
            }
        }
        for k in 8..16 {
            assert_eq!(st.xmm[k], hi8_sentinel, "x86 xmm{k} must be untouched");
            assert_eq!(
                st.ymm_hi[k], hi8_sentinel,
                "x86 ymm_hi{k} must be untouched"
            );
        }
        // Restored x87 ST(0) = 1.0 (TOP = 7):
        assert_eq!((st.x87_fsw >> 11) & 7, 7);
        assert_eq!(f64::from_bits(st.x87_st[7]), 1.0);

        // 3. XRSTOR init-from-zero (`xstate_bv = 0`): inits x87, zeros XMM0..7 (and YMM_Hi0..7
        //    when avx), leaves XMM8..15 & YMM_Hi8..15 untouched, still loads MXCSR from +24!
        mem.bytes_mut()[area_off + 512..area_off + 576].fill(0);
        let (stop, st) = run32(&mut f, &mem, &[0x0f, 0xae, 0x2b], &|s| {
            s.gpr[RAX] = 7;
            s.gpr[RBX] = u64::from(area_addr);
            s.mxcsr = 0x1f80;
            s.xmm = [hi8_sentinel; 16];
            s.ymm_hi = [hi8_sentinel; 16];
            s.ymm_dirty();
            s.x87_fcw = 0x0f7f;
            s.x87_fsw = 0x3800;
            s.x87_ftw = 0x0000;
        });
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.esp(), ESP0);
        assert_eq!(st.mxcsr, 0x3f85, "x86 XRSTOR loads MXCSR even with bv=0");
        assert_eq!(st.x87_fcw, 0x037f);
        assert_eq!(st.x87_fsw, 0);
        assert_eq!(st.x87_ftw, 0xffff);
        assert_eq!(st.x87_st, [0; 8]);
        for k in 0..8 {
            assert_eq!(st.xmm[k], 0);
            if avx {
                assert_eq!(st.ymm_hi[k], 0);
            }
        }
        for k in 8..16 {
            assert_eq!(st.xmm[k], hi8_sentinel);
            assert_eq!(st.ymm_hi[k], hi8_sentinel);
        }

        // 4. Mode::X86 #GP checks (misaligned +16, invalid xstate_bv, non-zero xcomp_bv):
        let (stop, st) = run32(&mut f, &mem, &[0x0f, 0xae, 0x23], &|s| {
            s.gpr[RAX] = 3;
            s.gpr[RBX] = u64::from(area_addr + 16);
        });
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Protection,
                rip: EIP
            }
        );
        assert_eq!(st.esp(), ESP0);

        mem.bytes_mut()[area_off + 512..area_off + 520].copy_from_slice(&8u64.to_le_bytes());
        let (stop, st) = run32(&mut f, &mem, &[0x0f, 0xae, 0x2b], &|s| {
            s.gpr[RAX] = 3;
            s.gpr[RBX] = u64::from(area_addr);
        });
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Protection,
                rip: EIP
            }
        );
        assert_eq!(st.esp(), ESP0);

        mem.bytes_mut()[area_off + 512..area_off + 520].copy_from_slice(&0u64.to_le_bytes());
        mem.bytes_mut()[area_off + 520..area_off + 528].copy_from_slice(&1u64.to_le_bytes());
        let (stop, st) = run32(&mut f, &mem, &[0x0f, 0xae, 0x2b], &|s| {
            s.gpr[RAX] = 0;
            s.gpr[RBX] = u64::from(area_addr);
        });
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Protection,
                rip: EIP
            }
        );
        assert_eq!(st.esp(), ESP0);
    }
}
