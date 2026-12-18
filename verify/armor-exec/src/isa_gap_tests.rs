//! The user-mode ISA gaps a 50-game static sweep (`verify/isa-census/sweep.py`) found:
//! SSE4.2 `CRC32`, `PHMINPOSUW`, `MPSADBW`, `MASKMOVDQU` (+ VEX forms), x87 `FBLD`/`FBSTP`,
//! `CLFLUSH`, `LOCK NEG`. x64 forms run against Rosetta 2 on `MODERN` and `BASELINE`;
//! software models back the cases Rosetta cannot judge and the `Mode::X86` forms.

use super::*;
use armor_core::Features;
use armor_oracle::process::Process;

const RDI: usize = 7;

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

fn opts(features: Features) -> Options {
    Options {
        avx: true,
        features,
        ..Options::default()
    }
}

/// Run `c` on Rosetta and on Armor (`MODERN`, `BASELINE`, AVX on); both must reach the same
/// state or the same fault class at the same RIP. Returns Rosetta's outcome.
fn parity(ros: &mut Process, c: &Case, what: &str) -> armor_oracle::Outcome {
    let want = ros.run(c);
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        let got = f.run(c);
        let d = armor_oracle::compare(c, &want, &got);
        assert!(
            d.is_empty(),
            "{what} (afp={}): {d:?}\n  rosetta={}\n  armor  ={}",
            features.afp,
            brief(&want),
            brief(&got)
        );
    }
    want
}

fn brief(o: &armor_oracle::Outcome) -> String {
    match o {
        Ok(_) => "ok".into(),
        Err(f) => f.to_string(),
    }
}

/// Run `c` on Armor only and expect `#GP` (`Reason::Protection`) at `rip`. Rosetta does not
/// enforce legacy SSE 16-byte alignment, so these are judged against the SDM.
fn expect_gp(c: &Case, rip: u64, what: &str) {
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        let (stop, st) = run_stop(&mut f, c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Protection,
                rip
            },
            "{what} (afp={})",
            features.afp
        );
        assert_eq!(st.gpr, c.gpr, "{what}: registers untouched by the fault");
    }
}

pub(super) fn crc32c(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0x82F6_3B78 & 0u32.wrapping_sub(crc & 1));
        }
    }
    crc
}

pub(super) fn phminposuw_model(v: [u16; 8]) -> u128 {
    let (mut min, mut idx) = (v[0], 0u16);
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x < min {
            (min, idx) = (x, i as u16);
        }
    }
    u128::from(min) | u128::from(idx) << 16
}

pub(super) fn mpsadbw_model(dst: [u8; 16], src: [u8; 16], imm: u8) -> [u16; 8] {
    let o1 = usize::from((imm >> 2) & 1) * 4;
    let o2 = usize::from(imm & 3) * 4;
    let mut r = [0u16; 8];
    for (i, out) in r.iter_mut().enumerate() {
        for j in 0..4 {
            *out += u16::from(dst[o1 + i + j].abs_diff(src[o2 + j]));
        }
    }
    r
}

fn u128_bytes(v: u128) -> [u8; 16] {
    v.to_le_bytes()
}

fn is_access_fault(o: &armor_oracle::Outcome) -> bool {
    matches!(o, Err(f) if f.kind == FaultKind::Access)
}

// ---------------------------------------------------------------- CRC32

#[test]
fn crc32c_model_matches_the_castagnoli_check_value() {
    assert_eq!(crc32c(!0, b"123456789") ^ !0, 0xE306_9283);
}

#[test]
fn crc32_matches_rosetta_and_the_castagnoli_model() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0xc4c3_2c32_0001);
    // (name, code, source bytes, wide destination)
    let forms: &[(&str, &[u8], usize, bool)] = &[
        ("crc32 eax, cl", &[0xf2, 0x0f, 0x38, 0xf0, 0xc1], 1, false),
        (
            "crc32 rax, cl",
            &[0xf2, 0x48, 0x0f, 0x38, 0xf0, 0xc1],
            1,
            true,
        ),
        (
            "crc32 eax, cx",
            &[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1],
            2,
            false,
        ),
        ("crc32 eax, ecx", &[0xf2, 0x0f, 0x38, 0xf1, 0xc1], 4, false),
        (
            "crc32 rax, rcx",
            &[0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1],
            8,
            true,
        ),
        (
            "crc32 r8d, r9b",
            &[0xf2, 0x45, 0x0f, 0x38, 0xf0, 0xc1],
            1,
            false,
        ),
        (
            "crc32 r8, r9",
            &[0xf2, 0x4d, 0x0f, 0x38, 0xf1, 0xc1],
            8,
            true,
        ),
        // Mem sources at [rbx].
        (
            "crc32 eax, [rbx] b",
            &[0xf2, 0x0f, 0x38, 0xf0, 0x03],
            1,
            false,
        ),
        (
            "crc32 rax, [rbx] b",
            &[0xf2, 0x48, 0x0f, 0x38, 0xf0, 0x03],
            1,
            true,
        ),
        (
            "crc32 eax, [rbx] w",
            &[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0x03],
            2,
            false,
        ),
        (
            "crc32 eax, [rbx] d",
            &[0xf2, 0x0f, 0x38, 0xf1, 0x03],
            4,
            false,
        ),
        (
            "crc32 rax, [rbx] q",
            &[0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x03],
            8,
            true,
        ),
    ];
    for &(name, code, n, wide) in forms {
        let reg_src = code[code.len() - 1] == 0xc1;
        for k in 0..16 {
            let mut c = case(code);
            c.gpr[RAX] = r();
            c.gpr[RCX] = r();
            c.gpr[8] = r();
            c.gpr[9] = r();
            c.gpr[RBX] = MEM_BASE + 0x100;
            if k == 0 {
                c.gpr[RAX] = 0xffff_ffff_ffff_ffff;
            }
            if k == 1 {
                c.gpr[RAX] = 0;
                c.gpr[RCX] = 0;
            }
            for b in &mut c.mem[0x100..0x110] {
                *b = r() as u8;
            }
            c.rflags = 0x202 | (r() & 0x8d5);
            let want = parity(&mut ros, &c, name);
            let s = want.expect("crc32 runs");
            // Model: dest accumulator is the low 32 bits of the destination register.
            let (dst, src_val) = if name.contains("r8") {
                (c.gpr[8], c.gpr[9])
            } else {
                (c.gpr[RAX], c.gpr[RCX])
            };
            let bytes: Vec<u8> = if reg_src {
                src_val.to_le_bytes()[..n].to_vec()
            } else {
                c.mem[0x100..0x100 + n].to_vec()
            };
            let exp = u64::from(crc32c(dst as u32, &bytes));
            let got = if name.contains("r8") {
                s.gpr[8]
            } else {
                s.gpr[RAX]
            };
            assert_eq!(
                got, exp,
                "{name} k={k}: result and upper-32 zeroing ({wide})"
            );
            assert_eq!(
                s.rflags & 0x8d5,
                c.rflags & 0x8d5,
                "{name}: flags unchanged"
            );
        }
    }
}

#[test]
fn crc32_high_byte_register_and_memory_fault_match_rosetta() {
    let mut ros = Process::rosetta().unwrap();
    // crc32 eax, ah (no REX: rm=4 is AH) and crc32 eax, spl (REX).
    for code in [
        &[0xf2, 0x0f, 0x38, 0xf0, 0xc4][..],
        &[0xf2, 0x40, 0x0f, 0x38, 0xf0, 0xc4][..],
    ] {
        let mut c = case(code);
        c.gpr[RAX] = 0x1234_5678_9abc_def0;
        c.gpr[RCX] = 0;
        let want = parity(&mut ros, &c, "crc32 byte regs");
        assert!(want.is_ok());
    }
    // Unmapped source: #PF at the instruction, destination untouched.
    for code in [
        &[0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x03][..],
        &[0xf2, 0x0f, 0x38, 0xf0, 0x03][..],
    ] {
        let mut c = case(code);
        c.gpr[RAX] = 0xdead_beef_0bad_f00d;
        c.gpr[RBX] = 0x10;
        let want = parity(&mut ros, &c, "crc32 fault");
        assert!(is_access_fault(&want));
        let (_g, mut f) = armor();
        let e = f.run(&c).unwrap_err();
        assert_eq!(e.rip, Some(CODE_BASE));
        let st = e.state.expect("exact state");
        assert_eq!(
            st.gpr[RAX], c.gpr[RAX],
            "destination unchanged by the fault"
        );
    }
}

// ---------------------------------------------------------------- PHMINPOSUW

fn phmin_vectors(r: &mut impl FnMut() -> u64) -> Vec<[u16; 8]> {
    let mut v = vec![
        [0; 8],
        [0xffff; 8],
        [5, 5, 5, 5, 5, 5, 5, 5],
        [9, 3, 3, 7, 3, 8, 1, 1],
        [9, 3, 3, 7, 3, 8, 2, 1],
        [
            0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xfffe,
        ],
        [
            0xffff, 0xfffe, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xfffe,
        ],
        [0x8000, 0x7fff, 0x8001, 0x7fff, 1, 0, 0, 1],
        [1, 2, 3, 4, 5, 6, 7, 0],
        [0, 1, 2, 3, 4, 5, 6, 7],
    ];
    for _ in 0..24 {
        // Few distinct values so ties are common.
        v.push(core::array::from_fn(|_| (r() % 4) as u16 * 0x4000));
    }
    for _ in 0..24 {
        v.push(core::array::from_fn(|_| r() as u16));
    }
    v
}

pub(super) fn pack_u16(v: [u16; 8]) -> u128 {
    v.iter()
        .enumerate()
        .fold(0u128, |a, (i, &x)| a | u128::from(x) << (16 * i))
}

#[test]
fn phminposuw_matches_rosetta_and_alignment_rules() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0x9a11_0001);
    // 66 0f 38 41 c1: phminposuw xmm0, xmm1 ; 66 0f 38 41 03: phminposuw xmm0, [rbx]
    // c5 f9 38 41 c1 is not VEX-encodable (0f38 map): VEX.128.66.0F38.WIG 41 /r.
    let legacy_rr = [0x66, 0x0f, 0x38, 0x41, 0xc1];
    let legacy_rm = [0x66, 0x0f, 0x38, 0x41, 0x03];
    let vex_rr = [0xc4, 0xe2, 0x79, 0x41, 0xc1];
    let vex_rm = [0xc4, 0xe2, 0x79, 0x41, 0x03];
    for lanes in phmin_vectors(&mut r) {
        let v = pack_u16(lanes);
        let want = phminposuw_model(lanes);
        for (name, code) in [
            ("phminposuw rr", &legacy_rr[..]),
            ("vphminposuw rr", &vex_rr[..]),
        ] {
            let mut c = case(code);
            c.xmm[1] = v;
            c.xmm[0] = r() as u128 | (r() as u128) << 64;
            let s = parity(&mut ros, &c, name).expect("runs");
            assert_eq!(s.xmm[0], want, "{name} {lanes:x?}");
        }
        for (name, code) in [
            ("phminposuw rm", &legacy_rm[..]),
            ("vphminposuw rm", &vex_rm[..]),
        ] {
            let mut c = case(code);
            c.gpr[RBX] = MEM_BASE + 0x40; // 16-byte aligned
            c.mem[0x40..0x50].copy_from_slice(&u128_bytes(v));
            let s = parity(&mut ros, &c, name).expect("runs");
            assert_eq!(s.xmm[0], want, "{name} {lanes:x?}");
        }
    }
    // Misaligned m128: legacy #GP, VEX fine.
    let mut c = case(&legacy_rm);
    c.gpr[RBX] = MEM_BASE + 0x48;
    c.mem[0x48..0x58].copy_from_slice(&u128_bytes(pack_u16([4, 3, 2, 1, 0, 9, 9, 9])));
    expect_gp(&c, CODE_BASE, "phminposuw misaligned");
    let mut c = case(&vex_rm);
    c.gpr[RBX] = MEM_BASE + 0x48;
    c.mem[0x48..0x58].copy_from_slice(&u128_bytes(pack_u16([4, 3, 2, 1, 0, 9, 9, 9])));
    let s = parity(&mut ros, &c, "vphminposuw misaligned").expect("VEX is unaligned-ok");
    assert_eq!(s.xmm[0], 4 << 16);
}

#[test]
fn vphminposuw_zeroes_the_upper_ymm_half() {
    let (_g, mut f) = armor_with(opts(Features::MODERN));
    let mut c = case(&[0xc4, 0xe2, 0x79, 0x41, 0xc1]);
    c.xmm[1] = pack_u16([3, 2, 1, 2, 3, 4, 5, 6]);
    let mut hi = [0u128; 16];
    hi[0] = !0;
    let (st, s, hi) = avx_tests::run_avx(&mut f, &c, hi);
    assert_eq!(st, Stop::Done);
    assert_eq!((s.xmm[0], hi[0]), (2 << 16 | 1, 0));
}

// ---------------------------------------------------------------- MPSADBW

fn rand128(r: &mut impl FnMut() -> u64) -> u128 {
    r() as u128 | (r() as u128) << 64
}

#[test]
fn mpsadbw_matches_rosetta_for_every_immediate() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0x3b5a_dbf1);
    let datas: [(u128, u128); 5] = [
        (0, 0),
        (!0, 0),
        (0, !0),
        (!0, !0),
        (
            0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff,
            0xff00_ff00_ff00_ff00_ff00_ff00_ff00_ff00,
        ),
    ];
    for imm in 0..=255u8 {
        for k in 0..6 {
            let (a, b) = if k < datas.len() {
                datas[k]
            } else {
                (rand128(&mut r), rand128(&mut r))
            };
            // mpsadbw xmm0, xmm1, imm ; vmpsadbw xmm0, xmm2, xmm1, imm
            let legacy = [0x66, 0x0f, 0x3a, 0x42, 0xc1, imm];
            let vex = [0xc4, 0xe3, 0x69, 0x42, 0xc1, imm];
            let model = pack_u16(mpsadbw_model(u128_bytes(a), u128_bytes(b), imm));
            let mut c = case(&legacy);
            c.xmm[0] = a;
            c.xmm[1] = b;
            let s = parity(&mut ros, &c, &format!("mpsadbw imm={imm:#x}")).expect("runs");
            assert_eq!(s.xmm[0], model, "mpsadbw imm={imm:#x} model");
            let mut c = case(&vex);
            c.xmm[2] = a;
            c.xmm[1] = b;
            let s = parity(&mut ros, &c, &format!("vmpsadbw imm={imm:#x}")).expect("runs");
            assert_eq!(s.xmm[0], model, "vmpsadbw imm={imm:#x} model");
        }
    }
}

#[test]
fn mpsadbw_memory_alignment_and_vex_256_match_rosetta() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0x77aa_0042);
    // Aligned and misaligned legacy / VEX m128.
    for imm in [0u8, 0x05, 0x0f, 0xff] {
        let legacy = [0x66, 0x0f, 0x3a, 0x42, 0x03, imm]; // mpsadbw xmm0, [rbx], imm
        let vex = [0xc4, 0xe3, 0x69, 0x42, 0x03, imm]; // vmpsadbw xmm0, xmm2, [rbx], imm
        for (off, code, name, faults) in [
            (0x40u64, &legacy[..], "mpsadbw aligned", false),
            (0x48, &legacy[..], "mpsadbw misaligned", true),
            (0x48, &vex[..], "vmpsadbw misaligned", false),
        ] {
            let mut c = case(code);
            c.gpr[RBX] = MEM_BASE + off;
            c.xmm[0] = rand128(&mut r);
            c.xmm[2] = rand128(&mut r);
            for b in &mut c.mem[off as usize..off as usize + 16] {
                *b = r() as u8;
            }
            if faults {
                expect_gp(&c, CODE_BASE, name);
            } else {
                parity(&mut ros, &c, name).expect("runs");
            }
        }
    }
    // 256-bit, through memory: ymm0..2 <- [rbx..], result ymm0 -> [rbx+96].
    const PROLOGUE: &[u8] = &[
        0xc5, 0xfe, 0x6f, 0x03, // vmovdqu ymm0, [rbx]
        0xc5, 0xfe, 0x6f, 0x4b, 0x20, // vmovdqu ymm1, [rbx+32]
        0xc5, 0xfe, 0x6f, 0x53, 0x40, // vmovdqu ymm2, [rbx+64]
    ];
    const EPILOGUE: &[u8] = &[
        0xc5, 0xfe, 0x7f, 0x43, 0x60, // vmovdqu [rbx+96], ymm0
        0xc5, 0xf8, 0x77, // vzeroupper
    ];
    for imm in 0..=255u8 {
        let mut code = PROLOGUE.to_vec();
        code.extend_from_slice(&[0xc4, 0xe3, 0x75, 0x42, 0xc2, imm]); // vmpsadbw ymm0, ymm1, ymm2, imm
        code.extend_from_slice(EPILOGUE);
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE;
        let mut input = [[0u8; 16]; 6];
        for (n, lane) in input.iter_mut().enumerate() {
            for b in lane.iter_mut() {
                *b = if imm < 4 && n < 4 { 0xff } else { r() as u8 };
            }
        }
        for (n, lane) in input.iter().enumerate() {
            c.mem[16 * n..16 * n + 16].copy_from_slice(lane);
        }
        // ymm0 = [0,1], ymm1 = [2,3] (src1), ymm2 = [4,5] (src2).
        let want = parity(&mut ros, &c, &format!("vmpsadbw ymm imm={imm:#x}")).expect("runs");
        let lo = pack_u16(mpsadbw_model(input[2], input[4], imm));
        let hi = pack_u16(mpsadbw_model(input[3], input[5], (imm >> 3) & 7));
        assert_eq!(
            &want.mem[96..112],
            &u128_bytes(lo),
            "vmpsadbw ymm lo imm={imm:#x}"
        );
        assert_eq!(
            &want.mem[112..128],
            &u128_bytes(hi),
            "vmpsadbw ymm hi imm={imm:#x}"
        );
    }
}

// ---------------------------------------------------------------- MASKMOVDQU

#[test]
fn maskmovdqu_matches_rosetta_including_unmapped_masked_off_bytes() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0x5eed_0f00);
    // maskmovdqu xmm0, xmm1 ; vmaskmovdqu xmm0, xmm1 ; 67h address-size forms
    let forms: [(&str, &[u8]); 2] = [
        ("maskmovdqu", &[0x66, 0x0f, 0xf7, 0xc1]),
        ("vmaskmovdqu", &[0xc5, 0xf9, 0xf7, 0xc1]),
    ];
    for (name, code) in forms {
        for k in 0..24 {
            let mut c = case(code);
            c.xmm[0] = rand128(&mut r);
            c.xmm[1] = match k {
                0 => 0,
                1 => !0,
                2 => 0x8080_8080_8080_8080_8080_8080_8080_8080,
                3 => 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f,
                _ => rand128(&mut r),
            };
            c.gpr[RDI] = MEM_BASE + 0x200 + (k as u64 % 7);
            for b in &mut c.mem[0x200..0x240] {
                *b = 0xa5;
            }
            let s = parity(&mut ros, &c, name).expect("runs");
            // Model.
            let mut exp = c.mem.clone();
            let (d, m) = (u128_bytes(c.xmm[0]), u128_bytes(c.xmm[1]));
            let base = (c.gpr[RDI] - MEM_BASE) as usize;
            for b in 0..16 {
                if m[b] & 0x80 != 0 {
                    exp[base + b] = d[b];
                }
            }
            assert_eq!(s.mem, exp, "{name} k={k}");
        }
        // Edge of the mapped page (one 16 KiB host page). The SDM says masked-off bytes
        // neither write nor fault; Rosetta 2 faults on them (it stores all 16 bytes), so this
        // part is judged against the SDM on Armor alone.
        let end = 0x4000u64;
        let mut c = case(code);
        c.mem = vec![0x11; end as usize];
        c.xmm[0] = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
        c.gpr[RDI] = MEM_BASE + end - 8;
        for features in [Features::MODERN, Features::BASELINE] {
            let (_g, mut f) = armor_with(opts(features));
            // Only the 8 mapped bytes are active.
            c.xmm[1] = 0x0000_0000_0000_0000_8080_8080_8080_8080;
            let (stop, st) = run_stop(&mut f, &c);
            assert_eq!(
                stop,
                Stop::Done,
                "{name}: masked-off unmapped bytes must not fault"
            );
            assert_eq!(&st.mem[end as usize - 8..], &[0, 1, 2, 3, 4, 5, 6, 7]);
            // One active byte past the edge: #PF at the instruction.
            c.xmm[1] = 0x0000_0000_0000_0080_8080_8080_8080_8080;
            let (stop, _) = run_stop(&mut f, &c);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: CODE_BASE
                },
                "{name}: active byte on the unmapped page"
            );
            // A lone active byte in the unmapped tail faults and writes nothing.
            c.xmm[1] = 0x80 << 64;
            let (stop, st) = run_stop(&mut f, &c);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: CODE_BASE
                },
                "{name}: lone unmapped byte"
            );
            assert!(st.mem[end as usize - 8..].iter().all(|&b| b == 0x11));
        }
    }
}

#[test]
fn maskmovdqu_segment_override_and_address_size() {
    let (_g, mut f) = armor_with(opts(Features::MODERN));
    // gs maskmovdqu: base = gs (MEM_BASE in the harness) + rdi.
    let mut c = case(&[0x65, 0x66, 0x0f, 0xf7, 0xc1]);
    c.xmm[0] = 0x1111_1111_1111_1111_2222_2222_2222_2222;
    c.xmm[1] = 0x8000_0000_0000_0000_0000_0000_0000_0080;
    c.gpr[RDI] = 0x40;
    let s = f.run(&c).unwrap();
    assert_eq!((s.mem[0x40], s.mem[0x4f]), (0x22, 0x11));
    assert_eq!(s.mem[0x41..0x4f].iter().filter(|&&b| b != 0).count(), 0);
    // 67h: EDI only; upper RDI bits are ignored (gs-relative so it lands in the mapping).
    let mut c = case(&[0x65, 0x67, 0x66, 0x0f, 0xf7, 0xc1]);
    c.xmm[0] = 0x33;
    c.xmm[1] = 0x80;
    c.gpr[RDI] = 0xffff_ffff_0000_0050;
    let s = f.run(&c).unwrap();
    assert_eq!(s.mem[0x50], 0x33);
}

// ---------------------------------------------------------------- x87 BCD

/// The 10 bytes `FBSTP` stores for `x` under rounding control `rc` (0 nearest-even, 1 down,
/// 2 up, 3 truncate): 18 packed digits, then the sign byte; the indefinite when out of range.
pub(super) fn fbstp_model(x: f64, rc: u8) -> [u8; 10] {
    let r = match rc & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        _ => x.trunc(),
    };
    let mut out = [0u8; 10];
    if !r.is_finite() || r.abs() >= 1e18 {
        out[6] = 0;
        out[7] = 0xc0;
        out[8] = 0xff;
        out[9] = 0xff;
        return out;
    }
    let mut n = r.abs() as u64;
    for b in out.iter_mut().take(9) {
        let lo = (n % 10) as u8;
        n /= 10;
        let hi = (n % 10) as u8;
        n /= 10;
        *b = hi << 4 | lo;
    }
    out[9] = if x.is_sign_negative() { 0x80 } else { 0 };
    out
}

pub(super) fn bcd_bytes(n: u64, neg: bool) -> [u8; 10] {
    let mut out = [0u8; 10];
    let mut n = n;
    for b in out.iter_mut().take(9) {
        let lo = (n % 10) as u8;
        n /= 10;
        let hi = (n % 10) as u8;
        n /= 10;
        *b = hi << 4 | lo;
    }
    out[9] = if neg { 0x80 } else { 0 };
    out
}

pub(super) fn fbld_model(b: [u8; 10], rc: u8) -> f64 {
    let mut n: u128 = 0;
    for k in (0..9).rev() {
        n = n * 100 + u128::from(b[k] >> 4) * 10 + u128::from(b[k] & 15);
    }
    let neg = b[9] & 0x80 != 0;
    let near = n as f64;
    // The stack keeps f64: the exact integer rounds once, in the direction FCW.RC asks for.
    let away = match rc & 3 {
        1 => neg,
        2 => !neg,
        _ => false,
    };
    let v = match rc & 3 {
        0 => near,
        _ if away && (near as u128) < n => f64::from_bits(near.to_bits() + 1),
        _ if !away && (near as u128) > n => f64::from_bits(near.to_bits() - 1),
        _ => near,
    };
    if neg { -v } else { v }
}

const FCW_BASE: u16 = 0x037f;

fn fbstp_case(x: f64, rc: u8) -> Case {
    // fldcw [rbx+0x70]; fld qword [rbx]; fbstp [rbx+0x20]; fnstsw ax; and eax, 0x3800 (TOP)
    let mut c = case(&[
        0xd9, 0x6b, 0x70, 0xdd, 0x03, 0xdf, 0x73, 0x20, 0xdf, 0xe0, 0x25, 0x00, 0x38, 0x00, 0x00,
    ]);
    c.gpr[RBX] = MEM_BASE;
    c.mem[0..8].copy_from_slice(&x.to_le_bytes());
    c.mem[0x70..0x72].copy_from_slice(&(FCW_BASE | u16::from(rc) << 10).to_le_bytes());
    c
}

#[test]
fn fbstp_matches_rosetta_and_the_model_in_every_rounding_mode() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0xbcd0_0005);
    let mut vals: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        0.3,
        -0.3,
        0.7,
        -0.7,
        123456789.987,
        -987654321.125,
        4503599627370496.5, // 2^52 + 0.5 is exact in f64
        9007199254740993.0,
        999_999_999_999_999_872.0, // the largest f64 below 1e18
        -999_999_999_999_999_872.0,
        999_999_999_999_999_000.0,
        1e18,
        -1e18,
        1e19,
        9.3e18,
        9223372036854775808.0,
        -9223372036854775808.0,
        1e300,
        f64::NAN,
        -f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        5e-324,
        -5e-324,
    ];
    for _ in 0..40 {
        let bits = r();
        // Keep the exponent in a range where most values are in BCD range.
        let e = 900 + (r() % 200);
        vals.push(f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | e << 52));
    }
    for rc in 0..4u8 {
        for &x in &vals {
            let c = fbstp_case(x, rc);
            let s = parity(&mut ros, &c, &format!("fbstp {x:e} rc={rc}")).expect("runs");
            assert_eq!(
                &s.mem[0x20..0x2a],
                &fbstp_model(x, rc),
                "fbstp model {x:e} rc={rc}"
            );
            // The pop put TOP back to 0.
            assert_eq!(s.gpr[RAX], 0, "{x:e}: ST(0) must be popped");
        }
    }
}

#[test]
fn fbld_matches_rosetta_and_the_model() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0xbcd0_0006);
    let mut inputs: Vec<[u8; 10]> = vec![
        bcd_bytes(0, false),
        bcd_bytes(0, true),
        bcd_bytes(1, false),
        bcd_bytes(1, true),
        bcd_bytes(42, false),
        bcd_bytes(999_999_999_999_999_999, false),
        bcd_bytes(999_999_999_999_999_999, true),
        bcd_bytes(100_000_000_000_000_000, false),
        bcd_bytes(9_007_199_254_740_993, false),
        bcd_bytes(9_007_199_254_740_992, true),
        bcd_bytes(123_456_789_012_345_678, true),
    ];
    for _ in 0..40 {
        let digits = r() % 1_000_000_000_000_000_000;
        inputs.push(bcd_bytes(digits >> (r() % 50), r() & 1 == 1));
    }
    for rc in 0..4u8 {
        for b in &inputs {
            // fldcw [rbx+0x70]; fbld [rbx+0x40]; fstp qword [rbx+0x60]; fnstsw ax; and eax, 0x3800
            let mut c = case(&[
                0xd9, 0x6b, 0x70, 0xdf, 0x63, 0x40, 0xdd, 0x5b, 0x60, 0xdf, 0xe0, 0x25, 0x00, 0x38,
                0x00, 0x00,
            ]);
            c.gpr[RBX] = MEM_BASE;
            c.mem[0x40..0x4a].copy_from_slice(b);
            c.mem[0x70..0x72].copy_from_slice(&(FCW_BASE | u16::from(rc) << 10).to_le_bytes());
            let s = parity(&mut ros, &c, &format!("fbld {b:02x?} rc={rc}")).expect("runs");
            let got = f64::from_le_bytes(s.mem[0x60..0x68].try_into().unwrap());
            let want = fbld_model(*b, rc);
            assert_eq!(got.to_bits(), want.to_bits(), "fbld model {b:02x?} rc={rc}");
        }
    }
    // Exact round trip for values the f64 stack holds exactly: fbld then fbstp.
    for n in [0u64, 7, 1234567890123456, 9_007_199_254_740_992] {
        for neg in [false, true] {
            // fbld [rbx+0x40]; fbstp [rbx+0x20]
            let mut c = case(&[0xdf, 0x63, 0x40, 0xdf, 0x73, 0x20]);
            c.gpr[RBX] = MEM_BASE;
            c.mem[0x40..0x4a].copy_from_slice(&bcd_bytes(n, neg));
            let s = parity(&mut ros, &c, "fbld/fbstp round trip").expect("runs");
            assert_eq!(&s.mem[0x20..0x2a], &bcd_bytes(n, neg), "{n} {neg}");
        }
    }
}

#[test]
fn fbld_fbstp_faults_leave_the_x87_stack_alone() {
    let mut ros = Process::rosetta().unwrap();
    // fbld from an unmapped page.
    let mut c = case(&[0xd9, 0xe8, 0xdf, 0x23]); // fld1; fbld [rbx]
    c.gpr[RBX] = 0x10;
    let want = parity(&mut ros, &c, "fbld fault");
    assert!(is_access_fault(&want));
    // fbstp to an unmapped page keeps ST(0) (no pop).
    let mut c = case(&[0xd9, 0xe8, 0xdf, 0x33]); // fld1; fbstp [rbx]
    c.gpr[RBX] = 0x10;
    let want = parity(&mut ros, &c, "fbstp fault");
    assert!(is_access_fault(&want));
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        let (stop, _) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE + 2
            }
        );
        let st = &f.thread.as_ref().unwrap().state;
        assert_eq!(
            st.x87_ftw, 0x3fff,
            "fbstp fault must not pop (afp={})",
            features.afp
        );
    }
    // fbld fault: the load happens before TOP moves.
    let mut c = case(&[0xdf, 0x23]);
    c.gpr[RBX] = 0x10;
    let (_g, mut f) = armor();
    let (stop, _) = run_stop(&mut f, &c);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE
        }
    );
    let st = &f.thread.as_ref().unwrap().state;
    assert_eq!(st.x87_ftw, 0xffff, "fbld fault must not push");
}

// ---------------------------------------------------------------- CLFLUSH, LOCK NEG

#[test]
fn clflush_faults_like_a_read_and_changes_nothing() {
    let mut ros = Process::rosetta().unwrap();
    let mut c = case(&[0x0f, 0xae, 0x3b]); // clflush [rbx]
    c.gpr[RBX] = MEM_BASE + 0x40;
    c.mem[0x40] = 0x99;
    let s = parity(&mut ros, &c, "clflush").expect("runs");
    assert_eq!(s.mem[0x40], 0x99);
    // The SDM gives CLFLUSH a #PF on an unmapped page; Rosetta 2 executes it as a no-op, so the
    // faulting case is judged on Armor alone.
    c.gpr[RBX] = 0x10;
    let (_g, mut f) = armor();
    let e = f.run(&c).unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE)));
    drop(f);
    drop(_g);
    // CLFLUSHOPT (not advertised in CPUID, accepted anyway).
    let (_g, mut f) = armor();
    let mut c = case(&[0x66, 0x0f, 0xae, 0x3b]);
    c.gpr[RBX] = MEM_BASE + 0x40;
    assert!(f.run(&c).is_ok());
    c.gpr[RBX] = 0x10;
    assert!(is_access_fault(&f.run(&c)));
}

#[test]
fn lock_neg_matches_rosetta_for_every_width() {
    let mut ros = Process::rosetta().unwrap();
    let mut r = rng(0x1e9_0001);
    let forms: [(&str, &[u8], usize); 4] = [
        ("lock neg byte", &[0xf0, 0xf6, 0x1b], 1),
        ("lock neg word", &[0xf0, 0x66, 0xf7, 0x1b], 2),
        ("lock neg dword", &[0xf0, 0xf7, 0x1b], 4),
        ("lock neg qword", &[0xf0, 0x48, 0xf7, 0x1b], 8),
    ];
    for (name, code, n) in forms {
        for k in 0..12 {
            let mut c = case(code);
            c.gpr[RBX] = MEM_BASE + 0x40;
            let mut v = r().to_le_bytes();
            match k {
                0 => v = [0; 8],
                1 => v = [0xff; 8],
                2 => {
                    v = [0; 8];
                    v[n - 1] = 0x80; // the minimum: OF
                }
                3 => {
                    v = [0; 8];
                    v[0] = 1;
                }
                _ => {}
            }
            c.mem[0x40..0x48].copy_from_slice(&v);
            c.rflags = 0x202 | (r() & 0x8d5);
            let s = parity(&mut ros, &c, name).expect("runs");
            let mut want = v;
            let mut x = u64::from_le_bytes(v);
            x = (x & (u64::MAX >> (64 - 8 * n))).wrapping_neg() & (u64::MAX >> (64 - 8 * n));
            want[..n].copy_from_slice(&x.to_le_bytes()[..n]);
            assert_eq!(&s.mem[0x40..0x48], &want, "{name} k={k}");
        }
        // Unmapped destination faults (Rosetta's helper aborts on a faulting locked op, so
        // this is judged on Armor alone).
        let mut c = case(code);
        c.gpr[RBX] = 0x10;
        for features in [Features::MODERN, Features::BASELINE] {
            let (_g, mut f) = armor_with(opts(features));
            let e = f.run(&c).unwrap_err();
            assert_eq!(
                (e.kind, e.rip),
                (FaultKind::Access, Some(CODE_BASE)),
                "{name}"
            );
        }
    }
}

/// `lock not` already existed; keep it covered next to `lock neg`.
#[test]
fn lock_not_matches_rosetta() {
    let mut ros = Process::rosetta().unwrap();
    let mut c = case(&[0xf0, 0x48, 0xf7, 0x13]); // lock not qword [rbx]
    c.gpr[RBX] = MEM_BASE + 0x40;
    c.mem[0x40..0x48].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
    let s = parity(&mut ros, &c, "lock not").expect("runs");
    assert_eq!(
        &s.mem[0x40..0x48],
        &(!0x0123_4567_89ab_cdefu64).to_le_bytes()
    );
}

// ---------------------------------------------------------------- VERR, VERW, LAR, LSL

/// Flat Windows/Wine user-mode descriptor model: (readable, writable, access_rights, limit).
fn flat_selector_model(sel: u16) -> Option<(bool, bool, u32, u32)> {
    match sel {
        0x0023 => Some((true, false, 0x00cf_fb00, 0xffff_ffff)),
        0x002b | 0x0053 => Some((true, true, 0x00cf_f300, 0xffff_ffff)),
        0x0033 => Some((true, false, 0x00af_fb00, 0xffff_ffff)),
        _ => None,
    }
}

#[test]
fn verr_verw_lar_lsl_semantics_flags_and_faults() {
    let mut ros = Process::rosetta().unwrap();
    let selectors: &[u16] = &[
        0x0000, 0x0001, 0x0002, 0x0003, 0x0007, 0x0008, 0x0010, 0x0018, 0x0020, 0x0023, 0x0027,
        0x0028, 0x0029, 0x002a, 0x002b, 0x002f, 0x0030, 0x0033, 0x0037, 0x0043, 0x0050, 0x0053,
        0x0057, 0x005b, 0xffff,
    ];
    const RAX: usize = 0;
    const RCX: usize = 1;
    const ZF: u64 = 1 << 6;
    const STATUS: u64 = 0x8d5;
    const INIT_DST: u64 = 0xdead_beef_cafe_babe;

    // 1. VERR / VERW (reg & mem): verifies ZF and preservation of CF/PF/AF/SF/OF.
    let ver_forms: &[(&str, &[u8], bool, bool)] = &[
        ("verr cx", &[0x0f, 0x00, 0xe1], false, false),
        ("verr [rbx]", &[0x0f, 0x00, 0x23], false, true),
        ("verw cx", &[0x0f, 0x00, 0xe9], true, false),
        ("verw [rbx]", &[0x0f, 0x00, 0x2b], true, true),
    ];
    for &(name, code, is_write, is_mem) in ver_forms {
        for features in [Features::MODERN, Features::BASELINE] {
            let (_g, mut f) = armor_with(opts(features));
            for &sel in selectors {
                for &init_fl in &[0x202u64, 0x202 | STATUS, 0x202 | ZF, 0x202 | (STATUS & !ZF)] {
                    let mut c = case(code);
                    c.rflags = init_fl;
                    c.gpr[RAX] = INIT_DST;
                    c.gpr[RCX] = 0x1234_5678_9abc_0000 | u64::from(sel);
                    c.gpr[RBX] = MEM_BASE + 0x40;
                    c.mem[0x40..0x42].copy_from_slice(&sel.to_le_bytes());
                    let s = f.run(&c).expect(name);
                    let want_zf = flat_selector_model(sel)
                        .is_some_and(|(r, w, _, _)| if is_write { w } else { r });
                    let want_fl = (init_fl & STATUS & !ZF) | if want_zf { ZF } else { 0 };
                    assert_eq!(
                        s.rflags & STATUS,
                        want_fl,
                        "{name} sel={sel:#06x} init={init_fl:#x} afp={}",
                        features.afp
                    );
                    assert_eq!(s.gpr[RAX], INIT_DST, "{name} dst untouched");
                }
            }
            if is_mem {
                let mut c = case(code);
                c.rflags = 0x202 | STATUS;
                c.gpr[RAX] = INIT_DST;
                c.gpr[RBX] = 0x10;
                let (stop, st) = run_stop(&mut f, &c);
                assert_eq!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Access,
                        rip: CODE_BASE
                    },
                    "{name} #PF"
                );
                assert_eq!(st.gpr[RAX], INIT_DST);
                assert_eq!(st.rflags & STATUS, STATUS);
            }
        }
    }

    // 2. LAR / LSL (16/32/64-bit dst, reg & mem src): exact dest + ZF + untouched on ZF=0.
    // (name, code, is_lsl, dst_bytes, is_mem)
    let desc_forms: &[(&str, &[u8], bool, usize, bool)] = &[
        ("lar ax, cx", &[0x66, 0x0f, 0x02, 0xc1], false, 2, false),
        ("lar eax, ecx", &[0x0f, 0x02, 0xc1], false, 4, false),
        ("lar rax, rcx", &[0x48, 0x0f, 0x02, 0xc1], false, 8, false),
        ("lar ax, [rbx]", &[0x66, 0x0f, 0x02, 0x03], false, 2, true),
        ("lar eax, [rbx]", &[0x0f, 0x02, 0x03], false, 4, true),
        ("lar rax, [rbx]", &[0x48, 0x0f, 0x02, 0x03], false, 8, true),
        ("lsl ax, cx", &[0x66, 0x0f, 0x03, 0xc1], true, 2, false),
        ("lsl eax, ecx", &[0x0f, 0x03, 0xc1], true, 4, false),
        ("lsl rax, rcx", &[0x48, 0x0f, 0x03, 0xc1], true, 8, false),
        ("lsl ax, [rbx]", &[0x66, 0x0f, 0x03, 0x03], true, 2, true),
        ("lsl eax, [rbx]", &[0x0f, 0x03, 0x03], true, 4, true),
        ("lsl rax, [rbx]", &[0x48, 0x0f, 0x03, 0x03], true, 8, true),
    ];
    for &(name, code, is_lsl, dsz, is_mem) in desc_forms {
        for features in [Features::MODERN, Features::BASELINE] {
            let (_g, mut f) = armor_with(opts(features));
            for &sel in selectors {
                for &init_fl in &[0x202 | (STATUS & !ZF), 0x202 | ZF] {
                    let mut c = case(code);
                    c.rflags = init_fl;
                    c.gpr[RAX] = INIT_DST;
                    c.gpr[RCX] = 0xfeed_face_0000_0000 | u64::from(sel);
                    c.gpr[RBX] = MEM_BASE + 0x40;
                    c.mem[0x40..0x42].copy_from_slice(&sel.to_le_bytes());
                    let s = f.run(&c).expect(name);
                    let (want_zf, want_rax) = match flat_selector_model(sel) {
                        Some((_, _, ar, lim)) => {
                            let val = if is_lsl { lim } else { ar };
                            let dst = match dsz {
                                2 => (INIT_DST & !0xffff) | u64::from(val as u16),
                                4 | 8 => u64::from(val),
                                _ => unreachable!(),
                            };
                            (true, dst)
                        }
                        None => (false, INIT_DST),
                    };
                    let want_fl = (init_fl & STATUS & !ZF) | if want_zf { ZF } else { 0 };
                    assert_eq!(
                        s.rflags & STATUS,
                        want_fl,
                        "{name} sel={sel:#06x} init={init_fl:#x} afp={}",
                        features.afp
                    );
                    assert_eq!(
                        s.gpr[RAX], want_rax,
                        "{name} sel={sel:#06x} afp={}",
                        features.afp
                    );
                }
            }
            if is_mem {
                let mut c = case(code);
                c.rflags = 0x202 | STATUS;
                c.gpr[RAX] = INIT_DST;
                c.gpr[RBX] = 0x10;
                let (stop, st) = run_stop(&mut f, &c);
                assert_eq!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Access,
                        rip: CODE_BASE
                    },
                    "{name} #PF"
                );
                assert_eq!(st.gpr[RAX], INIT_DST, "{name} #PF dest untouched");
                assert_eq!(st.rflags & STATUS, STATUS);
            }
        }
        // 3. Rosetta 2 parity on LSL for selectors where macOS and Windows GDTs agree
        // (0x0023 & 0x002b are flat 4 GiB; 0x0000, 0x0008, 0xffff are invalid).
        // (Rosetta 2 raises SIGILL on VERR/VERW/LAR.)
        if is_lsl {
            for &sel in &[0x0000u16, 0x0008, 0x0023, 0x002b, 0xffff] {
                for &init_fl in &[0x202 | (STATUS & !ZF), 0x202 | ZF] {
                    let mut c = case(code);
                    c.rflags = init_fl;
                    c.gpr[RAX] = INIT_DST;
                    c.gpr[RCX] = 0xfeed_face_0000_0000 | u64::from(sel);
                    c.gpr[RBX] = MEM_BASE + 0x40;
                    c.mem[0x40..0x42].copy_from_slice(&sel.to_le_bytes());
                    parity(&mut ros, &c, &format!("{name} sel={sel:#06x}")).expect("lsl parity");
                }
            }
        }
    }

    // 4. Live lazy flags preserved across VERR/LAR (add sets CF/OF/SF/AF/PF, lar only sets ZF).
    #[rustfmt::skip]
    let live_seq = [
        0x48, 0x01, 0xd0,       // add rax, rdx  (sets all 6 flags lazily)
        0x48, 0x0f, 0x02, 0xc9, // lar rcx, rcx  (only updates ZF)
    ];
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        for &(sel, want_zf, want_rcx) in &[
            (0x0033u16, true, 0x00af_fb00u64),
            (0x0000u16, false, 0x1111_0000_0000_0000u64),
        ] {
            let mut c = case(&live_seq);
            // 0x8000_0000_0000_0001 + 0x8000_0000_0000_000f = 0x10 (CF=1, OF=1, AF=1, ZF=0, SF=0, PF=0)
            c.gpr[RAX] = 0x8000_0000_0000_0001;
            c.gpr[2] = 0x8000_0000_0000_000f;
            c.gpr[RCX] = 0x1111_0000_0000_0000 | u64::from(sel);
            let s = f.run(&c).expect("live seq");
            assert_eq!(s.gpr[RCX], want_rcx);
            let want_fl = 0x811 | if want_zf { ZF } else { 0 }; // CF(1)|AF(0x10)|OF(0x800) + ZF
            assert_eq!(s.rflags & STATUS, want_fl);
        }
    }
}

// ---------------------------------------------------------------- LEAVEW (66 C9)

#[test]
fn leavew_matches_rosetta_and_sdm_with_i3_fault() {
    let mut ros = Process::rosetta().unwrap();
    const RSP: usize = 4;
    const RBP: usize = 5;
    const LEAVEW: &[u8] = &[0x66, 0xc9];

    // 1. Rosetta 2 parity when RSP and RBP share the same 64 KiB stack page.
    for &(off, saved_bp) in &[(0x100u64, 0x1234u16), (0x208, 0xbeef), (0x0, 0x0000)] {
        let mut c = case(LEAVEW);
        c.gpr[RBP] = MEM_BASE + off;
        c.gpr[RSP] = MEM_BASE + off + 0x40;
        c.rflags = 0x202 | 0x8d5;
        c.mem[off as usize..off as usize + 2].copy_from_slice(&saved_bp.to_le_bytes());
        let s = parity(&mut ros, &c, "leavew same-page").expect("leavew");
        assert_eq!(s.gpr[RSP], MEM_BASE + off + 2);
        assert_eq!(
            s.gpr[RBP],
            ((MEM_BASE + off) & !0xffff) | u64::from(saved_bp)
        );
        assert_eq!(s.rflags & 0x8d5, 0x8d5);
    }

    // 2. SDM StackAddressSize=64: RSP := RBP (full 64-bit even when RSP[63:16] != RBP[63:16]),
    //    then BP := Pop16() (RSP = old_RBP + 2, RBP[63:16] preserved).
    //    (Rosetta 2 has a bug doing SP := BP here, so judged against the SDM.)
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        let mut c = case(LEAVEW);
        c.gpr[RBP] = MEM_BASE + 0x120;
        c.gpr[RSP] = 0x0000_1234_5678_9a00; // completely different upper 48 bits
        c.mem[0x120..0x122].copy_from_slice(&0x7788u16.to_le_bytes());
        let s = f.run(&c).expect("leavew sdm");
        assert_eq!(s.gpr[RSP], MEM_BASE + 0x122);
        assert_eq!(s.gpr[RBP], ((MEM_BASE + 0x120) & !0xffff) | 0x7788);

        // 3. I3 fault preservation: unmapped [RBP] faults without modifying RSP or RBP.
        let mut fault_c = case(LEAVEW);
        fault_c.gpr[RBP] = 0x10;
        fault_c.gpr[RSP] = MEM_BASE + 0x200;
        fault_c.rflags = 0x202 | 0x845;
        let (stop, st) = run_stop(&mut f, &fault_c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            },
            "leavew #PF (afp={})",
            features.afp
        );
        assert_eq!(st.gpr[RBP], 0x10, "RBP untouched on #PF");
        assert_eq!(st.gpr[RSP], MEM_BASE + 0x200, "RSP untouched on #PF");
    }
}

// ---------------------------------------------------------------- ADX (ADCX / ADOX)

/// Pure SDM oracle for `ADCX`/`ADOX` (returns `(result, carry_out)`).
fn adx_model(a: u64, b: u64, cin: bool, wide: bool) -> (u64, bool) {
    if wide {
        let sum = u128::from(a) + u128::from(b) + u128::from(cin);
        (sum as u64, (sum >> 64) != 0)
    } else {
        let sum = u64::from(a as u32) + u64::from(b as u32) + u64::from(cin);
        (u64::from(sum as u32), (sum >> 32) != 0)
    }
}

#[test]
fn adx_adcx_adox_exhaustive_sdm_interleaved_and_faults() {
    // Rosetta 2 on Apple Silicon does not implement ADX (SIGILL), so every form is
    // verified exhaustively against the Intel SDM oracle on MODERN and BASELINE.
    const RAX: usize = 0;
    const RCX: usize = 1;
    const RDX: usize = 2;
    const RSI: usize = 6;
    const R8: usize = 8;
    const R9: usize = 9;
    const R10: usize = 10;
    const R11: usize = 11;
    const CF: u64 = 1 << 0;
    const OF: u64 = 1 << 11;
    const STATUS: u64 = 0x8d5;
    let flag_bits: [u64; 6] = [1 << 0, 1 << 2, 1 << 4, 1 << 6, 1 << 7, 1 << 11];

    // 1. Single-instruction exhaustive check: reg & mem, 32-bit & 64-bit, all 64 flag combos.
    // (name, code, is_adox, wide, is_mem)
    let forms: &[(&str, &[u8], bool, bool, bool)] = &[
        (
            "adcx eax, ecx",
            &[0x66, 0x0f, 0x38, 0xf6, 0xc1],
            false,
            false,
            false,
        ),
        (
            "adcx eax, [rbx]",
            &[0x66, 0x0f, 0x38, 0xf6, 0x03],
            false,
            false,
            true,
        ),
        (
            "adcx rax, rcx",
            &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1],
            false,
            true,
            false,
        ),
        (
            "adcx rax, [rbx]",
            &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03],
            false,
            true,
            true,
        ),
        (
            "adox eax, ecx",
            &[0xf3, 0x0f, 0x38, 0xf6, 0xc1],
            true,
            false,
            false,
        ),
        (
            "adox eax, [rbx]",
            &[0xf3, 0x0f, 0x38, 0xf6, 0x03],
            true,
            false,
            true,
        ),
        (
            "adox rax, rcx",
            &[0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc1],
            true,
            true,
            false,
        ),
        (
            "adox rax, [rbx]",
            &[0xf3, 0x48, 0x0f, 0x38, 0xf6, 0x03],
            true,
            true,
            true,
        ),
    ];
    let edge32: &[u64] = &[
        0xdead_0000_0000_0000,
        0xbeef_0000_0000_0001,
        0x1234_0000_7fff_ffff,
        0x5678_0000_8000_0000,
        0x9abc_0000_ffff_fffe,
        0xffff_0000_ffff_ffff,
    ];
    let edge64: &[u64] = &[
        0,
        1,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0xffff_ffff_ffff_fffe,
        0xffff_ffff_ffff_ffff,
    ];
    for &(name, code, is_adox, wide, is_mem) in forms {
        let edges = if wide { edge64 } else { edge32 };
        for features in [Features::MODERN, Features::BASELINE] {
            let (_g, mut f) = armor_with(opts(features));
            // Check all 64 flag combinations on boundary inputs (0+0, max+0, max+1, max+max, 7fff+1).
            for fmask in 0u64..64 {
                let mut init_fl = 0x202u64;
                for (bit_i, &bit) in flag_bits.iter().enumerate() {
                    if (fmask >> bit_i) & 1 != 0 {
                        init_fl |= bit;
                    }
                }
                let a = edges[(fmask as usize) % edges.len()];
                let b = edges[((fmask as usize) / edges.len()) % edges.len()];
                let mut c = case(code);
                c.rflags = init_fl;
                c.gpr[RAX] = a;
                c.gpr[RCX] = b;
                c.gpr[RBX] = MEM_BASE + 0x40;
                c.mem[0x40..0x48].copy_from_slice(&b.to_le_bytes());
                let s = f.run(&c).expect(name);
                let cin = if is_adox {
                    (init_fl & OF) != 0
                } else {
                    (init_fl & CF) != 0
                };
                let (want_res, cout) = adx_model(a, b, cin, wide);
                let flag_bit = if is_adox { OF } else { CF };
                let want_fl = (init_fl & STATUS & !flag_bit) | if cout { flag_bit } else { 0 };
                assert_eq!(
                    s.gpr[RAX], want_res,
                    "{name} a={a:#x} b={b:#x} cin={cin} afp={}",
                    features.afp
                );
                assert_eq!(
                    s.rflags & STATUS,
                    want_fl,
                    "{name} flags a={a:#x} b={b:#x} init={init_fl:#x} afp={}",
                    features.afp
                );
            }
            // Also sweep all 36 edge*edge pairs with both cin=0 and cin=1.
            for &a in edges {
                for &b in edges {
                    for &init_fl in &[0x202 | (STATUS & !CF & !OF), 0x202 | STATUS] {
                        let mut c = case(code);
                        c.rflags = init_fl;
                        c.gpr[RAX] = a;
                        c.gpr[RCX] = b;
                        c.gpr[RBX] = MEM_BASE + 0x40;
                        c.mem[0x40..0x48].copy_from_slice(&b.to_le_bytes());
                        let s = f.run(&c).expect(name);
                        let cin = if is_adox {
                            (init_fl & OF) != 0
                        } else {
                            (init_fl & CF) != 0
                        };
                        let (want_res, cout) = adx_model(a, b, cin, wide);
                        let flag_bit = if is_adox { OF } else { CF };
                        let want_fl =
                            (init_fl & STATUS & !flag_bit) | if cout { flag_bit } else { 0 };
                        assert_eq!(s.gpr[RAX], want_res, "{name}");
                        assert_eq!(s.rflags & STATUS, want_fl, "{name}");
                    }
                }
            }
            // I3 #PF fault preservation on memory operands.
            if is_mem {
                let mut c = case(code);
                c.rflags = 0x202 | STATUS;
                c.gpr[RAX] = 0x1122_3344_5566_7788;
                c.gpr[RBX] = 0x10;
                let (stop, st) = run_stop(&mut f, &c);
                assert_eq!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Access,
                        rip: CODE_BASE
                    },
                    "{name} #PF"
                );
                assert_eq!(st.gpr[RAX], 0x1122_3344_5566_7788);
                assert_eq!(st.rflags & STATUS, STATUS);
            }
        }
    }

    // 2. Interleaved MULX + ADCX + ADOX 4-limb big-integer multiply-accumulate loop
    //    (both chains live simultaneously in CF and OF, with SF/ZF/PF/AF preserved from
    //    an initial lazy `sub`!).
    //    Computes: dst[0..4] += src[0..4] * RDX using two interleaved carry chains:
    //      - ADCX (CF chain) adds lo halves of MULX
    //      - ADOX (OF chain) adds hi halves of MULX (shifted by 1 limb)
    #[rustfmt::skip]
    let mulx_adx_chain = [
        // Set live lazy flags: sub r11, rsi (SF/ZF/PF/AF live, CF/OF set to known values),
        // then clear both CF and OF via `xor r11d, r11d`? No: keep non-trivial SF/PF/AF from `add`!
        // `sub r11, rsi` produces non-zero SF/AF/PF, then `adcx`/`adox` use its CF and OF!
        0x49, 0x29, 0xf3,                         // sub r11, rsi (sets all 6 flags lazily!)
        // Limb 0: mulx r9, r8, [rbx+0]; adcx rax, r8; adox rcx, r9
        0xc4, 0x62, 0xbb, 0xf6, 0x0b,             // mulx r9, r8, [rbx]
        0x66, 0x49, 0x0f, 0x38, 0xf6, 0xc0,       // adcx rax, r8
        0xf3, 0x49, 0x0f, 0x38, 0xf6, 0xc9,       // adox rcx, r9
        // Limb 1: mulx r9, r8, [rbx+8]; adcx rcx, r8; adox r10, r9
        0xc4, 0x62, 0xbb, 0xf6, 0x4b, 0x08,       // mulx r9, r8, [rbx+8]
        0x66, 0x49, 0x0f, 0x38, 0xf6, 0xc8,       // adcx rcx, r8
        0xf3, 0x4d, 0x0f, 0x38, 0xf6, 0xd1,       // adox r10, r9
        // Limb 2: mulx r9, r8, [rbx+16]; adcx r10, r8; adox rdi, r9
        0xc4, 0x62, 0xbb, 0xf6, 0x4b, 0x10,       // mulx r9, r8, [rbx+16]
        0x66, 0x4d, 0x0f, 0x38, 0xf6, 0xd0,       // adcx r10, r8
        0xf3, 0x49, 0x0f, 0x38, 0xf6, 0xf9,       // adox rdi, r9
        // Propagate final CF into rdi (adcx rdi, [rbx+24]) and OF into r8 (adox r8, [rbx+32]).
        0x66, 0x48, 0x0f, 0x38, 0xf6, 0x7b, 0x18, // adcx rdi, [rbx+24]
        0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0x43, 0x20, // adox r8, [rbx+32]
    ];
    let mut r = rng(0xadca_d0c0_5eed);
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        for trial in 0..24 {
            let mut c = case(&mulx_adx_chain);
            let sub_lhs = if trial == 0 {
                0x8000_0000_0000_0000
            } else {
                r()
            };
            let sub_rhs = if trial == 0 { 1 } else { r() };
            let mul_k = if trial < 2 { u64::MAX } else { r() };
            let src = if trial == 0 {
                [u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX]
            } else if trial == 1 {
                [0, u64::MAX, 0, 1, 0]
            } else {
                [r(), r(), r(), r(), r()]
            };
            let mut dst_rax = if trial == 0 { u64::MAX } else { r() };
            let mut dst_rcx = if trial == 0 { u64::MAX } else { r() };
            let mut dst_r10 = if trial == 0 { u64::MAX } else { r() };
            let mut dst_rdi = if trial == 0 { u64::MAX } else { r() };

            c.gpr[R11] = sub_lhs;
            c.gpr[RSI] = sub_rhs;
            c.gpr[RDX] = mul_k;
            c.gpr[RAX] = dst_rax;
            c.gpr[RCX] = dst_rcx;
            c.gpr[R10] = dst_r10;
            c.gpr[RDI] = dst_rdi;
            c.gpr[RBX] = MEM_BASE + 0x40;
            for (k, &v) in src.iter().enumerate() {
                c.mem[0x40 + k * 8..0x48 + k * 8].copy_from_slice(&v.to_le_bytes());
            }

            let s = f.run(&c).expect("interleaved adx");

            // SDM oracle for the exact sequence.
            let sub_res = sub_lhs.wrapping_sub(sub_rhs);
            let mut cf = sub_lhs < sub_rhs;
            let mut of = ((sub_lhs ^ sub_rhs) & (sub_lhs ^ sub_res)) >> 63 != 0;
            let sf = (sub_res >> 63) != 0;
            let zf = sub_res == 0;
            let pf = (sub_res as u8).count_ones().is_multiple_of(2);
            let af = ((sub_lhs ^ sub_rhs ^ sub_res) & 0x10) != 0;

            let p0 = u128::from(mul_k) * u128::from(src[0]);
            let (mut r8, r9) = (p0 as u64, (p0 >> 64) as u64);
            (dst_rax, cf) = adx_model(dst_rax, r8, cf, true);
            (dst_rcx, of) = adx_model(dst_rcx, r9, of, true);

            let p1 = u128::from(mul_k) * u128::from(src[1]);
            let (r8_1, r9_1) = (p1 as u64, (p1 >> 64) as u64);
            (dst_rcx, cf) = adx_model(dst_rcx, r8_1, cf, true);
            (dst_r10, of) = adx_model(dst_r10, r9_1, of, true);

            let p2 = u128::from(mul_k) * u128::from(src[2]);
            let (r8_2, r9_2) = (p2 as u64, (p2 >> 64) as u64);
            r8 = r8_2;
            (dst_r10, cf) = adx_model(dst_r10, r8, cf, true);
            (dst_rdi, of) = adx_model(dst_rdi, r9_2, of, true);

            (dst_rdi, cf) = adx_model(dst_rdi, src[3], cf, true);
            (r8, of) = adx_model(r8, src[4], of, true);

            let want_fl = u64::from(cf)
                | (u64::from(pf) << 2)
                | (u64::from(af) << 4)
                | (u64::from(zf) << 6)
                | (u64::from(sf) << 7)
                | (u64::from(of) << 11);

            assert_eq!(s.gpr[RAX], dst_rax, "trial {trial} RAX");
            assert_eq!(s.gpr[RCX], dst_rcx, "trial {trial} RCX");
            assert_eq!(s.gpr[R10], dst_r10, "trial {trial} R10");
            assert_eq!(s.gpr[RDI], dst_rdi, "trial {trial} RDI");
            assert_eq!(s.gpr[R8], r8, "trial {trial} R8");
            assert_eq!(s.gpr[R9], r9_2, "trial {trial} R9");
            assert_eq!(
                s.rflags & STATUS,
                want_fl,
                "trial {trial} flags (afp={})",
                features.afp
            );
        }
    }

    // 3. Interleaved 32-bit ADCX + ADOX chain after `adc` (tests held-only FlagOp::Adc preservation).
    #[rustfmt::skip]
    let adx32_after_adc = [
        0x11, 0xd8,                         // adc eax, ebx   (held-only FlagOp::Adc!)
        0xf3, 0x0f, 0x38, 0xf6, 0xca,       // adox ecx, edx  (updates only OF)
        0x66, 0x0f, 0x38, 0xf6, 0xf7,       // adcx esi, edi  (reads CF from adc, updates only CF)
        0xf3, 0x0f, 0x38, 0xf6, 0xce,       // adox ecx, esi  (reads OF from first adox)
        0x66, 0x0f, 0x38, 0xf6, 0xf1,       // adcx esi, ecx  (reads CF from first adcx)
    ];
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(opts(features));
        for trial in 0..16 {
            let mut c = case(&adx32_after_adc);
            let a = if trial == 0 { 0xffff_ffff } else { r() as u32 };
            let b = if trial == 0 { 0x8000_0000 } else { r() as u32 };
            let mut ecx = if trial == 0 { 0xffff_ffff } else { r() as u32 };
            let edx = if trial == 0 { 0xffff_ffff } else { r() as u32 };
            let mut esi = if trial == 0 { 0xffff_ffff } else { r() as u32 };
            let edi = if trial == 0 { 1 } else { r() as u32 };
            let cin0 = (trial & 1) != 0;
            c.rflags = 0x202 | u64::from(cin0);
            c.gpr[RAX] = 0xdead_0000_0000_0000 | u64::from(a);
            c.gpr[RBX] = u64::from(b);
            c.gpr[RCX] = 0xbeef_0000_0000_0000 | u64::from(ecx);
            c.gpr[RDX] = u64::from(edx);
            c.gpr[RSI] = 0xcafe_0000_0000_0000 | u64::from(esi);
            c.gpr[RDI] = u64::from(edi);
            let s = f.run(&c).expect("adx32_after_adc");

            let adc_sum = u64::from(a) + u64::from(b) + u64::from(cin0);
            let eax = adc_sum as u32;
            let mut cf = (adc_sum >> 32) != 0;
            let mut of = ((!(a ^ b) & (a ^ eax)) >> 31) != 0;
            let sf = (eax >> 31) != 0;
            let zf = eax == 0;
            let pf = (eax as u8).count_ones().is_multiple_of(2);
            let af = ((a ^ b ^ eax) & 0x10) != 0;

            let (r1, of1) = adx_model(u64::from(ecx), u64::from(edx), of, false);
            ecx = r1 as u32;
            of = of1;
            let (r2, cf1) = adx_model(u64::from(esi), u64::from(edi), cf, false);
            esi = r2 as u32;
            cf = cf1;
            let (r3, of2) = adx_model(u64::from(ecx), u64::from(esi), of, false);
            ecx = r3 as u32;
            of = of2;
            let (r4, cf2) = adx_model(u64::from(esi), u64::from(ecx), cf, false);
            esi = r4 as u32;
            cf = cf2;

            let want_fl = u64::from(cf)
                | (u64::from(pf) << 2)
                | (u64::from(af) << 4)
                | (u64::from(zf) << 6)
                | (u64::from(sf) << 7)
                | (u64::from(of) << 11);

            assert_eq!(s.gpr[RAX], u64::from(eax), "trial {trial} EAX");
            assert_eq!(s.gpr[RCX], u64::from(ecx), "trial {trial} ECX");
            assert_eq!(s.gpr[RSI], u64::from(esi), "trial {trial} ESI");
            assert_eq!(
                s.rflags & STATUS,
                want_fl,
                "trial {trial} flags (afp={})",
                features.afp
            );
        }
    }
}
