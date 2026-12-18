//! Execution and Rosetta 2 parity tests for AES-NI (`AESENC`, `AESENCLAST`,
//! `AESDEC`, `AESDECLAST`, `AESIMC`, `AESKEYGENASSIST`), `PCLMULQDQ`, their
//! 128-bit VEX (`VAES*`, `VPCLMULQDQ`) forms, NIST FIPS-197 AES-128 full
//! round-trip, CPUID crypto feature advertisement, legacy `#GP` alignment I3
//! traps, and 32-bit `Mode::X86` execution.

use super::*;
use armor_core::cpuid::{self, ecx1};
use armor_core::state::{Reason, X86_ESP};
use armor_core::{Features, Mode};
use armor_oracle::process::Process;

const RAX: usize = 0;
const RBX: usize = 3;
const RCX: usize = 1;
const RDX: usize = 2;
const RDI: usize = 7;

const BASELINE_CRYPTO: Features = Features {
    aes: true,
    pmull: true,
    ..Features::BASELINE
};

fn crypto_opts(features: Features, avx: bool) -> Options {
    Options {
        avx,
        features,
        ..Options::default()
    }
}

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

fn u128_from(lo: u64, hi: u64) -> u128 {
    u128::from(lo) | (u128::from(hi) << 64)
}

fn parity(ros: &mut Process, c: &Case, avx: bool, what: &str) -> State {
    let want = ros.run(c);
    assert!(
        want.is_ok(),
        "{what}: Rosetta 2 failed unexpectedly: {want:?}"
    );
    for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
        let (_g, mut f) = armor_with(crypto_opts(features, avx));
        let got = f.run(c);
        let d = armor_oracle::compare(c, &want, &got);
        assert!(
            d.is_empty(),
            "{what} (afp={}): {d:?}\n  rosetta={want:?}\n  armor  ={got:?}",
            features.afp,
        );
    }
    want.unwrap()
}

fn make_case(code: &[u8], xmm: [u128; 16], mem: &[u8]) -> Case {
    let mut c = case(code);
    c.xmm = xmm;
    c.gpr[RDI] = MEM_BASE;
    if !mem.is_empty() {
        if c.mem.len() < mem.len() {
            c.mem.resize(mem.len(), 0);
        }
        c.mem[..mem.len()].copy_from_slice(mem);
    }
    c
}

/// Emit legacy AES-128 key expansion step:
///   aeskeygenassist xmm2, xmm1, rcon
///   pshufd xmm2, xmm2, 0xff
///   movdqa xmm3, xmm1; pslldq xmm3, 4; pxor xmm1, xmm3
///   pslldq xmm3, 4; pxor xmm1, xmm3
///   pslldq xmm3, 4; pxor xmm1, xmm3
///   pxor xmm1, xmm2
fn emit_aes128_key_step(code: &mut Vec<u8>, rcon: u8) {
    // aeskeygenassist xmm2, xmm1, rcon
    code.extend_from_slice(&[0x66, 0x0f, 0x3a, 0xdf, 0xd1, rcon]);
    // pshufd xmm2, xmm2, 0xff
    code.extend_from_slice(&[0x66, 0x0f, 0x70, 0xd2, 0xff]);
    // movdqa xmm3, xmm1
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, 0xd9]);
    // 3x (pslldq xmm3, 4; pxor xmm1, xmm3)
    for _ in 0..3 {
        code.extend_from_slice(&[0x66, 0x0f, 0x73, 0xfb, 0x04]);
        code.extend_from_slice(&[0x66, 0x0f, 0xef, 0xcb]);
    }
    // pxor xmm1, xmm2
    code.extend_from_slice(&[0x66, 0x0f, 0xef, 0xca]);
}

/// Emit full AES-128 key expansion (11 round keys stored at `[rdi + 16*k]`),
/// 10-round encryption of `xmm0` -> `[rdi + 0x100]`, inverse key schedule via
/// `AESIMC` into `[rdi + 0x120 + 16*k]`, and 10-round decryption back into `xmm4`.
/// Works identically in both 64-bit (`[rdi + disp]`) and 32-bit (`[edi + disp]`) modes!
fn build_aes128_roundtrip_code() -> Vec<u8> {
    let mut code = Vec::new();
    // Initial key is in xmm1, plaintext is in xmm0.
    // Store rk[0] at [rdi + 0]: movdqa [rdi], xmm1
    code.extend_from_slice(&[0x66, 0x0f, 0x7f, 0x0f]);
    let rcons = [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
    for (idx, &rcon) in rcons.iter().enumerate() {
        emit_aes128_key_step(&mut code, rcon);
        let disp = ((idx + 1) * 16) as u32;
        // movdqa [rdi + disp32], xmm1
        code.extend_from_slice(&[0x66, 0x0f, 0x7f, 0x8f]);
        code.extend_from_slice(&disp.to_le_bytes());
    }

    // Encrypt: xmm0 ^= rk[0], 9x aesenc xmm0, rk[1..=9], aesenclast xmm0, rk[10]
    // pxor xmm0, [rdi]
    code.extend_from_slice(&[0x66, 0x0f, 0xef, 0x07]);
    for r in 1..=9u32 {
        let disp = r * 16;
        // aesenc xmm0, [rdi + disp32]
        code.extend_from_slice(&[0x66, 0x0f, 0x38, 0xdc, 0x87]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
    // aesenclast xmm0, [rdi + 160]
    code.extend_from_slice(&[0x66, 0x0f, 0x38, 0xdd, 0x87]);
    code.extend_from_slice(&160u32.to_le_bytes());
    // Save ciphertext to [rdi + 0x100]: movdqa [rdi + 0x100], xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x7f, 0x87]);
    code.extend_from_slice(&0x100u32.to_le_bytes());

    // Inverse key schedule: inv_rk[r] = aesimc(rk[r]) for r = 1..=9
    for r in 1..=9u32 {
        let src_disp = r * 16;
        let dst_disp = 0x120 + r * 16;
        // aesimc xmm2, [rdi + src_disp]
        code.extend_from_slice(&[0x66, 0x0f, 0x38, 0xdb, 0x97]);
        code.extend_from_slice(&src_disp.to_le_bytes());
        // movdqa [rdi + dst_disp], xmm2
        code.extend_from_slice(&[0x66, 0x0f, 0x7f, 0x97]);
        code.extend_from_slice(&dst_disp.to_le_bytes());
    }

    // Decrypt ciphertext (xmm0) into xmm4:
    // movdqa xmm4, xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, 0xe0]);
    // pxor xmm4, [rdi + 160] (rk[10])
    code.extend_from_slice(&[0x66, 0x0f, 0xef, 0xa7]);
    code.extend_from_slice(&160u32.to_le_bytes());
    for r in (1..=9u32).rev() {
        let inv_disp = 0x120 + r * 16;
        // aesdec xmm4, [rdi + inv_disp]
        code.extend_from_slice(&[0x66, 0x0f, 0x38, 0xde, 0xa7]);
        code.extend_from_slice(&inv_disp.to_le_bytes());
    }
    // aesdeclast xmm4, [rdi] (rk[0])
    code.extend_from_slice(&[0x66, 0x0f, 0x38, 0xdf, 0x27]);
    code
}

#[test]
fn aes_ni_all_six_legacy_ops_match_rosetta() {
    let mut ros = Process::rosetta().unwrap();
    let mut next = rng(0xae51_2345_6789_abcd);

    let mut vectors = vec![
        (0u128, 0u128),
        (u128::MAX, u128::MAX),
        (u128::MAX, 0),
        (0, u128::MAX),
        (
            u128::from_le_bytes([
                0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
                0x07, 0x34,
            ]),
            u128::from_le_bytes([
                0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
                0x4f, 0x3c,
            ]),
        ),
    ];
    for _ in 0..8 {
        vectors.push((u128_from(next(), next()), u128_from(next(), next())));
    }

    // 2-operand AES ops: reg-reg, dst==src, and aligned memory operand.
    let ops_2 = [
        (
            "aesenc",
            [0x66, 0x0f, 0x38, 0xdc, 0xc1], // xmm0, xmm1
            [0x66, 0x0f, 0x38, 0xdc, 0xc0], // xmm0, xmm0
            [0x66, 0x0f, 0x38, 0xdc, 0x07], // xmm0, [rdi]
        ),
        (
            "aesenclast",
            [0x66, 0x0f, 0x38, 0xdd, 0xc1],
            [0x66, 0x0f, 0x38, 0xdd, 0xc0],
            [0x66, 0x0f, 0x38, 0xdd, 0x07],
        ),
        (
            "aesdec",
            [0x66, 0x0f, 0x38, 0xde, 0xc1],
            [0x66, 0x0f, 0x38, 0xde, 0xc0],
            [0x66, 0x0f, 0x38, 0xde, 0x07],
        ),
        (
            "aesdeclast",
            [0x66, 0x0f, 0x38, 0xdf, 0xc1],
            [0x66, 0x0f, 0x38, 0xdf, 0xc0],
            [0x66, 0x0f, 0x38, 0xdf, 0x07],
        ),
        (
            "aesimc",
            [0x66, 0x0f, 0x38, 0xdb, 0xc1],
            [0x66, 0x0f, 0x38, 0xdb, 0xc0],
            [0x66, 0x0f, 0x38, 0xdb, 0x07],
        ),
    ];

    for (name, rr, self_op, rm) in ops_2 {
        for &(a, b) in &vectors {
            let mut xmm = [0u128; 16];
            xmm[0] = a;
            xmm[1] = b;
            let mem = b.to_le_bytes();
            parity(&mut ros, &make_case(&rr, xmm, &[]), false, name);
            parity(&mut ros, &make_case(&self_op, xmm, &[]), false, name);
            parity(&mut ros, &make_case(&rm, xmm, &mem), false, name);
        }
    }

    // AESKEYGENASSIST across key rcon values including 0x00 and 0xff.
    for imm in [0x00u8, 0x01, 0x02, 0x04, 0x1b, 0x36, 0x80, 0xff] {
        let rr = [0x66, 0x0f, 0x3a, 0xdf, 0xc1, imm]; // aeskeygenassist xmm0, xmm1, imm
        let self_op = [0x66, 0x0f, 0x3a, 0xdf, 0xc0, imm]; // aeskeygenassist xmm0, xmm0, imm
        let rm = [0x66, 0x0f, 0x3a, 0xdf, 0x07, imm]; // aeskeygenassist xmm0, [rdi], imm
        for &(a, b) in vectors.iter().take(6) {
            let mut xmm = [0u128; 16];
            xmm[0] = a;
            xmm[1] = b;
            let mem = b.to_le_bytes();
            let tag = format!("aeskeygenassist imm={imm:#04x}");
            parity(&mut ros, &make_case(&rr, xmm, &[]), false, &tag);
            parity(&mut ros, &make_case(&self_op, xmm, &[]), false, &tag);
            parity(&mut ros, &make_case(&rm, xmm, &mem), false, &tag);
        }
    }
}

#[test]
fn pclmulqdq_all_selectors_and_ignored_bits_match_rosetta() {
    let mut ros = Process::rosetta().unwrap();
    let mut next = rng(0xc100_9876_5432_10ef);

    let mut vectors = vec![
        (0u128, 0u128),
        (u128_from(1, 1), u128_from(1, 1)),
        (u128_from(1 << 63, 1 << 63), u128_from(1 << 63, 1 << 63)),
        (u128::MAX, u128::MAX),
        // GHASH polynomial & common AES-GCM operands.
        (
            u128_from(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
            u128_from(0xe100_0000_0000_0000, 0x8700_0000_0000_0001),
        ),
    ];
    for _ in 0..8 {
        vectors.push((u128_from(next(), next()), u128_from(next(), next())));
    }

    // All 4 selector combinations plus ignored bits (bits [7:5] and [3:1]).
    for imm in [0x00u8, 0x01, 0x10, 0x11, 0xee, 0xef, 0xfe, 0xff, 0x2a, 0x3b] {
        let rr = [0x66, 0x0f, 0x3a, 0x44, 0xc1, imm]; // pclmulqdq xmm0, xmm1, imm
        let self_op = [0x66, 0x0f, 0x3a, 0x44, 0xc0, imm]; // pclmulqdq xmm0, xmm0, imm
        let rm = [0x66, 0x0f, 0x3a, 0x44, 0x07, imm]; // pclmulqdq xmm0, [rdi], imm
        for &(a, b) in &vectors {
            let mut xmm = [0u128; 16];
            xmm[0] = a;
            xmm[1] = b;
            let mem = b.to_le_bytes();
            let tag = format!("pclmulqdq imm={imm:#04x}");
            parity(&mut ros, &make_case(&rr, xmm, &[]), false, &tag);
            parity(&mut ros, &make_case(&self_op, xmm, &[]), false, &tag);
            parity(&mut ros, &make_case(&rm, xmm, &mem), false, &tag);
        }
    }
}

#[test]
fn vex_128_vaes_and_vpclmulqdq_match_rosetta_and_zero_ymm_hi() {
    let mut ros = Process::rosetta().unwrap();
    let mut next = rng(0x7e40_cafe_babe_d00d);

    let a = u128_from(next(), next());
    let b = u128_from(next(), next());
    let sentinel = u128_from(0xdead_beef_cafe_babe, 0x1122_3344_5566_7788);
    let mut xmm = [0u128; 16];
    xmm[0] = sentinel;
    xmm[1] = a;
    xmm[2] = b;
    xmm[8] = sentinel;
    xmm[9] = a ^ 0x5555_5555_5555_5555;
    xmm[10] = b ^ 0xaaaa_aaaa_aaaa_aaaa;
    // Unaligned memory at [rdi + 3]: 128-bit VEX must NOT #GP!
    let mut mem = vec![0x99u8; 32];
    mem[3..19].copy_from_slice(&b.to_le_bytes());

    let vex_cases: &[(&str, Vec<u8>, usize)] = &[
        // vaesenc xmm0, xmm1, xmm2
        ("vaesenc rr", vec![0xc4, 0xe2, 0x71, 0xdc, 0xc2], 0),
        // vaesenc xmm0, xmm1, [rdi+3] (unaligned!)
        (
            "vaesenc rm unaligned",
            vec![0xc4, 0xe2, 0x71, 0xdc, 0x47, 0x03],
            0,
        ),
        // vaesenc xmm8, xmm9, xmm10 (REX.R/B via VEX)
        ("vaesenc hi regs", vec![0xc4, 0x42, 0x31, 0xdc, 0xc2], 8),
        // vaesenclast xmm0, xmm1, xmm2
        ("vaesenclast rr", vec![0xc4, 0xe2, 0x71, 0xdd, 0xc2], 0),
        // vaesenclast xmm0, xmm1, [rdi+3]
        (
            "vaesenclast rm unaligned",
            vec![0xc4, 0xe2, 0x71, 0xdd, 0x47, 0x03],
            0,
        ),
        // vaesdec xmm0, xmm1, xmm2
        ("vaesdec rr", vec![0xc4, 0xe2, 0x71, 0xde, 0xc2], 0),
        // vaesdec xmm0, xmm1, [rdi+3]
        (
            "vaesdec rm unaligned",
            vec![0xc4, 0xe2, 0x71, 0xde, 0x47, 0x03],
            0,
        ),
        // vaesdeclast xmm0, xmm1, xmm2
        ("vaesdeclast rr", vec![0xc4, 0xe2, 0x71, 0xdf, 0xc2], 0),
        // vaesdeclast xmm0, xmm1, [rdi+3]
        (
            "vaesdeclast rm unaligned",
            vec![0xc4, 0xe2, 0x71, 0xdf, 0x47, 0x03],
            0,
        ),
        // vaesimc xmm0, xmm2
        ("vaesimc rr", vec![0xc4, 0xe2, 0x79, 0xdb, 0xc2], 0),
        // vaesimc xmm0, [rdi+3]
        (
            "vaesimc rm unaligned",
            vec![0xc4, 0xe2, 0x79, 0xdb, 0x47, 0x03],
            0,
        ),
        // vaeskeygenassist xmm0, xmm2, 0x1b
        (
            "vaeskeygenassist rr",
            vec![0xc4, 0xe3, 0x79, 0xdf, 0xc2, 0x1b],
            0,
        ),
        // vaeskeygenassist xmm0, [rdi+3], 0x36
        (
            "vaeskeygenassist rm unaligned",
            vec![0xc4, 0xe3, 0x79, 0xdf, 0x47, 0x03, 0x36],
            0,
        ),
        // vpclmulqdq xmm0, xmm1, xmm2, 0x00 / 0x01 / 0x10 / 0x11 / 0xee
        (
            "vpclmulqdq 0x00",
            vec![0xc4, 0xe3, 0x71, 0x44, 0xc2, 0x00],
            0,
        ),
        (
            "vpclmulqdq 0x01",
            vec![0xc4, 0xe3, 0x71, 0x44, 0xc2, 0x01],
            0,
        ),
        (
            "vpclmulqdq 0x10",
            vec![0xc4, 0xe3, 0x71, 0x44, 0xc2, 0x10],
            0,
        ),
        (
            "vpclmulqdq 0x11",
            vec![0xc4, 0xe3, 0x71, 0x44, 0xc2, 0x11],
            0,
        ),
        (
            "vpclmulqdq 0xee",
            vec![0xc4, 0xe3, 0x71, 0x44, 0xc2, 0xee],
            0,
        ),
        // vpclmulqdq xmm0, xmm1, [rdi+3], 0x10 (unaligned!)
        (
            "vpclmulqdq rm unaligned",
            vec![0xc4, 0xe3, 0x71, 0x44, 0x47, 0x03, 0x10],
            0,
        ),
    ];

    let mut ymm_hi_in = [0u128; 16];
    for (k, slot) in ymm_hi_in.iter_mut().enumerate() {
        *slot = u128_from(0x1000_0000 + k as u64, 0x2000_0000 + k as u64);
    }

    for (name, code, dst) in vex_cases {
        let c = make_case(code, xmm, &mem);
        parity(&mut ros, &c, true, name);

        // Verify VEX zeros ymm_hi[dst] and preserves all other ymm_hi slots.
        let (_g, mut f) = armor_with(crypto_opts(Features::MODERN_CRYPTO, true));
        let (stop, _st, ymm_hi_out) = avx_tests::run_avx(&mut f, &c, ymm_hi_in);
        assert_eq!(stop, Stop::Done, "{name}: stop");
        for k in 0..16 {
            let want = if k == *dst { 0 } else { ymm_hi_in[k] };
            assert_eq!(ymm_hi_out[k], want, "{name}: ymm_hi[{k}]");
        }
    }

    // Legacy SSE AES/PCLMUL must preserve ymm_hi[dst] untouched.
    for (name, code) in [
        ("legacy aesenc", vec![0x66, 0x0f, 0x38, 0xdc, 0xc1]),
        ("legacy aesimc", vec![0x66, 0x0f, 0x38, 0xdb, 0xc1]),
        (
            "legacy aeskeygenassist",
            vec![0x66, 0x0f, 0x3a, 0xdf, 0xc1, 0x01],
        ),
        ("legacy pclmulqdq", vec![0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x11]),
    ] {
        let c = make_case(&code, xmm, &[]);
        let (_g, mut f) = armor_with(crypto_opts(Features::MODERN_CRYPTO, true));
        let (stop, _st, ymm_hi_out) = avx_tests::run_avx(&mut f, &c, ymm_hi_in);
        assert_eq!(stop, Stop::Done, "{name}: stop");
        assert_eq!(ymm_hi_out, ymm_hi_in, "{name}: must preserve ymm_hi");
    }
}

#[test]
fn nist_fips_197_aes128_full_key_expand_encrypt_decrypt_roundtrip() {
    let mut ros = Process::rosetta().unwrap();
    let code = build_aes128_roundtrip_code();

    // Official NIST FIPS-197 test vectors:
    // 1. Appendix C.1 (AES-128 Example)
    // 2. Appendix B (Cipher Example)
    let vectors = [
        (
            "FIPS-197 Appendix C.1",
            [
                0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
                0x0e, 0x0f,
            ],
            [
                0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff,
            ],
            [
                0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
                0xc5, 0x5a,
            ],
        ),
        (
            "FIPS-197 Appendix B",
            [
                0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
                0x4f, 0x3c,
            ],
            [
                0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
                0x07, 0x34,
            ],
            [
                0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
                0x0b, 0x32,
            ],
        ),
    ];

    for (name, key, plaintext, expected_ct) in vectors {
        let mut xmm = [0u128; 16];
        xmm[0] = u128::from_le_bytes(plaintext);
        xmm[1] = u128::from_le_bytes(key);
        let c = make_case(&code, xmm, &[0u8; 0x300]);

        let ros_out = parity(&mut ros, &c, false, name);
        // Verify exact NIST FIPS-197 ciphertext in xmm0 and [rdi + 0x100].
        assert_eq!(
            ros_out.xmm[0].to_le_bytes(),
            expected_ct,
            "{name}: ciphertext mismatch"
        );
        assert_eq!(
            &ros_out.mem[0x100..0x110],
            &expected_ct,
            "{name}: stored ciphertext mismatch"
        );
        // Verify exact round-trip decryption back to plaintext in xmm4.
        assert_eq!(
            ros_out.xmm[4].to_le_bytes(),
            plaintext,
            "{name}: decrypted plaintext mismatch"
        );
    }
}

#[test]
fn legacy_crypto_misaligned_memory_raises_gp_with_exact_i3_state() {
    let ops: &[(&str, Vec<u8>)] = &[
        ("aesenc", vec![0x66, 0x0f, 0x38, 0xdc, 0x07]),
        ("aesenclast", vec![0x66, 0x0f, 0x38, 0xdd, 0x07]),
        ("aesdec", vec![0x66, 0x0f, 0x38, 0xde, 0x07]),
        ("aesdeclast", vec![0x66, 0x0f, 0x38, 0xdf, 0x07]),
        ("aesimc", vec![0x66, 0x0f, 0x38, 0xdb, 0x07]),
        ("aeskeygenassist", vec![0x66, 0x0f, 0x3a, 0xdf, 0x07, 0x01]),
        ("pclmulqdq", vec![0x66, 0x0f, 0x3a, 0x44, 0x07, 0x11]),
    ];

    let sentinel_xmm0 = u128_from(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);

    for (name, insn) in ops {
        // Prepend `add rax, 7` (48 83 c0 07) before the misaligned crypto op so we
        // verify I3 exactness: earlier instruction's effect is committed, faulting
        // instruction's destination (xmm0) is untouched, and fault RIP is exact.
        let mut code = vec![0x48, 0x83, 0xc0, 0x07];
        let fault_rip = CODE_BASE + code.len() as u64;
        code.extend_from_slice(insn);

        for misalign in [1u64, 8] {
            let mut c = case(&code);
            c.gpr[RAX] = 100;
            c.gpr[RDI] = MEM_BASE + misalign;
            c.xmm[0] = sentinel_xmm0;
            c.mem[..64].fill(0xaa);

            for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
                let (_g, mut f) = armor_with(crypto_opts(features, false));
                let (stop, st) = run_stop(&mut f, &c);
                assert_eq!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Protection,
                        rip: fault_rip,
                    },
                    "{name} (+{misalign}, afp={})",
                    features.afp
                );
                assert_eq!(st.gpr[RAX], 107, "{name}: prior add must commit");
                assert_eq!(
                    st.xmm[0], sentinel_xmm0,
                    "{name}: faulting op must leave xmm0 untouched (I3)"
                );
            }
        }
    }
}

#[test]
fn cpuid_advertises_aes_and_pclmulqdq_iff_features_enabled() {
    let cases = [
        (false, false, false),
        (false, true, false),
        (false, false, true),
        (false, true, true),
        (true, false, false),
        (true, true, false),
        (true, false, true),
        (true, true, true),
    ];

    for (avx, aes, pmull) in cases {
        let features = Features {
            aes,
            pmull,
            ..Features::MODERN
        };
        let (_g, mut f) = armor_with(crypto_opts(features, avx));
        let want = cpuid::query_with_features(1, 0, avx, aes, pmull, false).map(u64::from);

        // Dynamic path (eax=1 in register -> select chain).
        let mut c = case(&[0x0f, 0xa2]);
        c.gpr[RAX] = 1;
        c.gpr[RCX] = 0;
        let s = f.run(&c).unwrap();
        assert_eq!(
            [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]],
            want,
            "dynamic cpuid(1) avx={avx} aes={aes} pmull={pmull}"
        );
        assert_eq!(s.gpr[RCX] as u32 & ecx1::AES != 0, aes);
        assert_eq!(s.gpr[RCX] as u32 & ecx1::PCLMULQDQ != 0, pmull);

        // Folded path (`mov eax, 1; xor ecx, ecx; cpuid`).
        let folded = [0xb8, 0x01, 0x00, 0x00, 0x00, 0x31, 0xc9, 0x0f, 0xa2];
        let s = f.run(&case(&folded)).unwrap();
        assert_eq!(
            [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]],
            want,
            "folded cpuid(1) avx={avx} aes={aes} pmull={pmull}"
        );
    }
}

#[test]
fn mode_x86_aes_ni_pclmulqdq_vex_and_gp() {
    const GUEST_BASE: u64 = 0x90_0000_0000;
    const HOST_STACK: u64 = 0x91_0000_0000;
    const HOST_STACK_LEN: usize = 0x4_0000;
    const EIP: u64 = 0x0040_1000;
    const MEM: u32 = 0x0010_0000;
    const MEM_LEN: usize = 0x1_0000;
    const ESP0: u32 = 0x0010_7ff4;

    let _g = lock();
    let mut f = Armor::with_options(Options {
        mode: Mode::X86,
        guest_base: GUEST_BASE,
        avx: true,
        features: Features::MODERN_CRYPTO,
        ..Options::default()
    })
    .unwrap();
    let mut mem = Mapping::new(GUEST_BASE + u64::from(MEM), MEM_LEN).unwrap();
    let _stack = Mapping::new(HOST_STACK, HOST_STACK_LEN).unwrap();
    let host_sp = HOST_STACK + HOST_STACK_LEN as u64 - 64;

    let run32 = |f: &mut Armor,
                 mem: &mut Mapping,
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
        assert_eq!(t.state.gpr[4], host_sp, "host SP clobbered in Mode::X86");
        assert_eq!(t.state.gpr[X86_ESP] >> 32, 0, "ESP must stay 32-bit");
        (stop, Box::new(*t.state))
    };

    // 1. Full NIST FIPS-197 Appendix C.1 AES-128 key expansion + encrypt + decrypt in 32-bit mode!
    let key = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f,
    ];
    let pt = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    let ct = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5,
        0x5a,
    ];
    let aes_code = build_aes128_roundtrip_code();
    let (stop, st) = run32(&mut f, &mut mem, &aes_code, &|s| {
        s.gpr[RDI] = u64::from(MEM);
        s.xmm[0] = u128::from_le_bytes(pt);
        s.xmm[1] = u128::from_le_bytes(key);
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.xmm[0].to_le_bytes(), ct, "x86 FIPS-197 ciphertext");
    assert_eq!(st.xmm[4].to_le_bytes(), pt, "x86 FIPS-197 round-trip");

    // 2. PCLMULQDQ + 128-bit VEX VPCLMULQDQ (unaligned mem + ymm_hi zeroing) in 32-bit mode!
    // (x^2 + 1) * (x + 1) = x^3 + x^2 + x + 1 => 0b101 * 0b11 = 0b1111 = 0xf.
    // Also test 64-bit carry-less product (1<<63) * (1<<63) = 1<<126 (hi64 = 1<<62).
    let operand_b = u128_from(0b11, 1u64 << 63);
    mem.bytes_mut()[3..19].copy_from_slice(&operand_b.to_le_bytes());
    let mut pcl_code = Vec::new();
    // pclmulqdq xmm0, xmm1, 0x00  (lo * lo: 0b101 * 0b11 = 0xf)
    pcl_code.extend_from_slice(&[0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x00]);
    // vpclmulqdq xmm2, xmm3, [edi+3], 0x11 (hi * hi: (1<<63) * (1<<63) = 1<<126; unaligned!)
    pcl_code.extend_from_slice(&[0xc4, 0xe3, 0x61, 0x44, 0x57, 0x03, 0x11]);
    let sentinel = 0xfeed_face_dead_beef_u128;
    let (stop, st) = run32(&mut f, &mut mem, &pcl_code, &|s| {
        s.gpr[RDI] = u64::from(MEM);
        s.xmm[0] = u128_from(0b101, 0);
        s.xmm[1] = operand_b;
        s.xmm[3] = u128_from(0, 1u64 << 63);
        s.ymm_hi[0] = sentinel;
        s.ymm_hi[2] = sentinel;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.xmm[0], 0xf);
    assert_eq!(st.xmm[2], 1u128 << 126);
    assert_eq!(st.ymm_hi[0], sentinel, "legacy x86 pclmul preserves ymm_hi");
    assert_eq!(st.ymm_hi[2], 0, "vex x86 vpclmul zeros ymm_hi");

    // 3. Misaligned legacy AESENC in 32-bit mode raises #GP with exact I3 state.
    let gp_code = [0x66, 0x0f, 0x38, 0xdc, 0x07]; // aesenc xmm0, [edi]
    let (stop, st) = run32(&mut f, &mut mem, &gp_code, &|s| {
        s.gpr[RDI] = u64::from(MEM + 4);
        s.xmm[0] = sentinel;
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Protection,
            rip: EIP,
        }
    );
    assert_eq!(st.xmm[0], sentinel);
}

#[test]
fn vex_256_vaes_and_vpclmulqdq_match_independent_lanes_and_fex_vectors() {
    let mut ros = Process::rosetta().unwrap();
    let mut next = rng(0x256a_e5c1_9a7b_4401);

    let a_lo = u128_from(next(), next());
    let a_hi = u128_from(next(), next());
    let b_lo = u128_from(next(), next());
    let b_hi = u128_from(next(), next());
    let sentinel = u128_from(0xdead_beef_cafe_babe, 0x1122_3344_5566_7788);

    // Helper: compute expected 128-bit lane via Rosetta's legacy 128-bit instruction.
    let mut ros_lane = |legacy_code: &[u8], a: u128, b: u128| -> u128 {
        let mut xmm = [0u128; 16];
        xmm[0] = a;
        xmm[1] = b;
        let c = make_case(legacy_code, xmm, &[]);
        ros.run(&c).expect("Rosetta 128-bit crypto lane").xmm[0]
    };

    // Unaligned 32-byte memory operand at [rdi + 3].
    let mut mem = vec![0x5au8; 64];
    mem[3..19].copy_from_slice(&b_lo.to_le_bytes());
    mem[19..35].copy_from_slice(&b_hi.to_le_bytes());

    let mut xmm_in = [0u128; 16];
    let mut ymm_hi_in = [sentinel; 16];
    xmm_in[0] = a_lo;
    ymm_hi_in[0] = a_hi;
    xmm_in[1] = a_lo;
    ymm_hi_in[1] = a_hi;
    xmm_in[2] = b_lo;
    ymm_hi_in[2] = b_hi;
    xmm_in[9] = a_lo ^ 0x5555_5555_5555_5555;
    ymm_hi_in[9] = a_hi ^ 0x3333_3333_3333_3333;
    xmm_in[10] = b_lo ^ 0xaaaa_aaaa_aaaa_aaaa;
    ymm_hi_in[10] = b_hi ^ 0xcccc_cccc_cccc_cccc;

    // 1. 256-bit VAESENC / VAESENCLAST / VAESDEC / VAESDECLAST (rr, rm unaligned,
    //    high regs ymm8..10, and self-aliasing ymm0, ymm0, ymm0).
    let vaes_ops: &[(&str, u8)] = &[
        ("vaesenc256", 0xdc),
        ("vaesenclast256", 0xdd),
        ("vaesdec256", 0xde),
        ("vaesdeclast256", 0xdf),
    ];
    for &(name, op) in vaes_ops {
        let leg = [0x66, 0x0f, 0x38, op, 0xc1]; // aes* xmm0, xmm1
        let want_lo = ros_lane(&leg, a_lo, b_lo);
        let want_hi = ros_lane(&leg, a_hi, b_hi);
        let want_hi_reg_lo = ros_lane(&leg, xmm_in[9], xmm_in[10]);
        let want_hi_reg_hi = ros_lane(&leg, ymm_hi_in[9], ymm_hi_in[10]);
        let want_self_lo = ros_lane(&leg, a_lo, a_lo);
        let want_self_hi = ros_lane(&leg, a_hi, a_hi);

        let forms: &[(&str, Vec<u8>, usize, u128, u128)] = &[
            (
                "rr",
                vec![0xc4, 0xe2, 0x75, op, 0xc2], // vaes* ymm0, ymm1, ymm2
                0,
                want_lo,
                want_hi,
            ),
            (
                "rm unaligned",
                vec![0xc4, 0xe2, 0x75, op, 0x47, 0x03], // vaes* ymm0, ymm1, [rdi+3]
                0,
                want_lo,
                want_hi,
            ),
            (
                "hi regs",
                vec![0xc4, 0x42, 0x35, op, 0xc2], // vaes* ymm8, ymm9, ymm10
                8,
                want_hi_reg_lo,
                want_hi_reg_hi,
            ),
            (
                "self alias",
                vec![0xc4, 0xe2, 0x7d, op, 0xc0], // vaes* ymm0, ymm0, ymm0
                0,
                want_self_lo,
                want_self_hi,
            ),
        ];

        for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
            let (_g, mut f) = armor_with(crypto_opts(features, true));
            for (form, code, dst, wlo, whi) in forms {
                let c = make_case(code, xmm_in, &mem);
                let (stop, st, hi_out) = avx_tests::run_avx(&mut f, &c, ymm_hi_in);
                assert_eq!(stop, Stop::Done, "{name} {form}");
                assert_eq!(st.xmm[*dst], *wlo, "{name} {form} lo");
                assert_eq!(hi_out[*dst], *whi, "{name} {form} hi");
                for (k, &got_hi) in hi_out.iter().enumerate() {
                    if k != *dst {
                        assert_eq!(got_hi, ymm_hi_in[k], "{name} {form} untouched ymm_hi[{k}]");
                    }
                }
            }
        }
    }

    // 2. 256-bit VPCLMULQDQ across all selector bits (0x00, 0x01, 0x10, 0x11, 0xee),
    //    unaligned memory, high registers, and self-aliasing.
    for imm in [0x00u8, 0x01, 0x10, 0x11, 0xee] {
        let leg = [0x66, 0x0f, 0x3a, 0x44, 0xc1, imm]; // pclmulqdq xmm0, xmm1, imm
        let want_lo = ros_lane(&leg, a_lo, b_lo);
        let want_hi = ros_lane(&leg, a_hi, b_hi);
        let want_hi_reg_lo = ros_lane(&leg, xmm_in[9], xmm_in[10]);
        let want_hi_reg_hi = ros_lane(&leg, ymm_hi_in[9], ymm_hi_in[10]);
        let want_self_lo = ros_lane(&leg, a_lo, a_lo);
        let want_self_hi = ros_lane(&leg, a_hi, a_hi);

        let forms: &[(&str, Vec<u8>, usize, u128, u128)] = &[
            (
                "rr",
                vec![0xc4, 0xe3, 0x75, 0x44, 0xc2, imm], // vpclmulqdq ymm0, ymm1, ymm2, imm
                0,
                want_lo,
                want_hi,
            ),
            (
                "rm unaligned",
                vec![0xc4, 0xe3, 0x75, 0x44, 0x47, 0x03, imm], // vpclmulqdq ymm0, ymm1, [rdi+3], imm
                0,
                want_lo,
                want_hi,
            ),
            (
                "hi regs",
                vec![0xc4, 0x43, 0x35, 0x44, 0xc2, imm], // vpclmulqdq ymm8, ymm9, ymm10, imm
                8,
                want_hi_reg_lo,
                want_hi_reg_hi,
            ),
            (
                "self alias",
                vec![0xc4, 0xe3, 0x7d, 0x44, 0xc0, imm], // vpclmulqdq ymm0, ymm0, ymm0, imm
                0,
                want_self_lo,
                want_self_hi,
            ),
        ];

        for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
            let (_g, mut f) = armor_with(crypto_opts(features, true));
            for (form, code, dst, wlo, whi) in forms {
                let c = make_case(code, xmm_in, &mem);
                let (stop, st, hi_out) = avx_tests::run_avx(&mut f, &c, ymm_hi_in);
                assert_eq!(stop, Stop::Done, "vpclmul256 {form} imm={imm:#04x}");
                assert_eq!(st.xmm[*dst], *wlo, "vpclmul256 {form} imm={imm:#04x} lo");
                assert_eq!(hi_out[*dst], *whi, "vpclmul256 {form} imm={imm:#04x} hi");
            }
        }
    }

    // 3. Exact FEX test vectors from ASM/VEX/vaes{enc,enclast,dec,declast}256.asm
    //    and ASM/VEX/vpclmulqdq_256.asm.
    let fex_aes_data: [[u64; 4]; 5] = [
        [0, 0, 0, 0],
        [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
        [
            0x0000_0001_0000_0001,
            0x0000_0001_0000_0001,
            0x0000_0001_0000_0001,
            0x0000_0001_0000_0001,
        ],
        [
            0xffff_ffff_0000_0000,
            0x0000_0001_ffff_ffff,
            0xffff_ffff_0000_0000,
            0x0000_0001_ffff_ffff,
        ],
        [
            0x0202_0202_0202_0202,
            0x0303_0303_0303_0303,
            0x0202_0202_0202_0202,
            0x0303_0303_0303_0303,
        ],
    ];
    let mut fex_mem = Vec::with_capacity(5 * 32);
    for row in fex_aes_data {
        for q in row {
            fex_mem.extend_from_slice(&q.to_le_bytes());
        }
    }
    let fex_aes_cases: &[(&str, u8, [[u64; 4]; 4])] = &[
        (
            "vaesenc256.asm",
            0xdc,
            [
                [
                    0x7763_7b6f_637b_6f77,
                    0x7b6f_7763_6f77_637b,
                    0x7763_7b6f_637b_6f77,
                    0x7b6f_7763_6f77_637b,
                ],
                [
                    0x889c_8490_9c84_9088,
                    0x8490_889c_9088_9c84,
                    0x889c_8490_9c84_9088,
                    0x8490_889c_9088_9c84,
                ],
                [
                    0x7763_7b6e_637b_6f76,
                    0x7b6f_7762_6f77_637a,
                    0x7763_7b6e_637b_6f76,
                    0x7b6f_7762_6f77_637a,
                ],
                [
                    0x889c_8490_637b_6f77,
                    0x7b6f_7762_9088_9c84,
                    0x889c_8490_637b_6f77,
                    0x7b6f_7762_9088_9c84,
                ],
            ],
        ),
        (
            "vaesenclast256.asm",
            0xdd,
            [
                [
                    0x777b_7b77_7b7b_7777,
                    0x7b77_777b_7777_7b7b,
                    0x777b_7b77_7b7b_7777,
                    0x7b77_777b_7777_7b7b,
                ],
                [
                    0x8884_8488_8484_8888,
                    0x8488_8884_8888_8484,
                    0x8884_8488_8484_8888,
                    0x8488_8884_8888_8484,
                ],
                [
                    0x777b_7b76_7b7b_7776,
                    0x7b77_777a_7777_7b7a,
                    0x777b_7b76_7b7b_7776,
                    0x7b77_777a_7777_7b7a,
                ],
                [
                    0x8884_8488_7b7b_7777,
                    0x7b77_777a_8888_8484,
                    0x8884_8488_7b7b_7777,
                    0x7b77_777a_8888_8484,
                ],
            ],
        ),
        (
            "vaesdec256.asm",
            0xde,
            [
                [
                    0x7a1f_c5a0_a07a_1fc5,
                    0xc5a0_7a1f_1fc5_a07a,
                    0x7a1f_c5a0_a07a_1fc5,
                    0xc5a0_7a1f_1fc5_a07a,
                ],
                [
                    0x85e0_3a5f_5f85_e03a,
                    0x3a5f_85e0_e03a_5f85,
                    0x85e0_3a5f_5f85_e03a,
                    0x3a5f_85e0_e03a_5f85,
                ],
                [
                    0x7a1f_c5a1_a07a_1fc4,
                    0xc5a0_7a1e_1fc5_a07b,
                    0x7a1f_c5a1_a07a_1fc4,
                    0xc5a0_7a1e_1fc5_a07b,
                ],
                [
                    0x85e0_3a5f_a07a_1fc5,
                    0xc5a0_7a1e_e03a_5f85,
                    0x85e0_3a5f_a07a_1fc5,
                    0xc5a0_7a1e_e03a_5f85,
                ],
            ],
        ),
        (
            "vaesdeclast256.asm",
            0xdf,
            [
                [
                    0xd5d5_6a6a_6ad5_d56a,
                    0x6a6a_d5d5_d56a_6ad5,
                    0xd5d5_6a6a_6ad5_d56a,
                    0x6a6a_d5d5_d56a_6ad5,
                ],
                [
                    0x2a2a_9595_952a_2a95,
                    0x9595_2a2a_2a95_952a,
                    0x2a2a_9595_952a_2a95,
                    0x9595_2a2a_2a95_952a,
                ],
                [
                    0xd5d5_6a6b_6ad5_d56b,
                    0x6a6a_d5d4_d56a_6ad4,
                    0xd5d5_6a6b_6ad5_d56b,
                    0x6a6a_d5d4_d56a_6ad4,
                ],
                [
                    0x2a2a_9595_6ad5_d56a,
                    0x6a6a_d5d4_2a95_952a,
                    0x2a2a_9595_6ad5_d56a,
                    0x6a6a_d5d4_2a95_952a,
                ],
            ],
        ),
    ];
    let (_g, mut f) = armor_with(crypto_opts(Features::MODERN_CRYPTO, true));
    for &(name, op, expected) in fex_aes_cases {
        let code = [
            0xc4, 0xe2, 0x7d, op, 0x0f, // vaes* ymm1, ymm0, [rdi + 0]
            0xc4, 0xe2, 0x7d, op, 0x57, 0x20, // vaes* ymm2, ymm0, [rdi + 32]
            0xc4, 0xe2, 0x7d, op, 0x5f, 0x40, // vaes* ymm3, ymm0, [rdi + 64]
            0xc4, 0xe2, 0x7d, op, 0x67, 0x60, // vaes* ymm4, ymm0, [rdi + 96]
        ];
        let mut xmm = [0u128; 16];
        let mut hi = [0u128; 16];
        xmm[0] = u128_from(fex_aes_data[4][0], fex_aes_data[4][1]);
        hi[0] = u128_from(fex_aes_data[4][2], fex_aes_data[4][3]);
        let c = make_case(&code, xmm, &fex_mem);
        let (stop, st, hi_out) = avx_tests::run_avx(&mut f, &c, hi);
        assert_eq!(stop, Stop::Done, "{name}");
        for (idx, exp) in expected.iter().enumerate() {
            let r = idx + 1;
            assert_eq!(st.xmm[r], u128_from(exp[0], exp[1]), "{name} ymm{r}.lo");
            assert_eq!(hi_out[r], u128_from(exp[2], exp[3]), "{name} ymm{r}.hi");
        }
    }

    // FEX ASM/VEX/vpclmulqdq_256.asm exact vectors.
    let pcl_code = [
        0xc4, 0xe3, 0x75, 0x44, 0xda, 0x00, // vpclmulqdq ymm3, ymm1, ymm2, 0
        0xc4, 0xe3, 0x75, 0x44, 0xe2, 0x01, // vpclmulqdq ymm4, ymm1, ymm2, 1
        0xc4, 0xe3, 0x75, 0x44, 0xea, 0x10, // vpclmulqdq ymm5, ymm1, ymm2, 16
        0xc4, 0xe3, 0x75, 0x44, 0xf2, 0x11, // vpclmulqdq ymm6, ymm1, ymm2, 17
        0xc4, 0xe3, 0x71, 0x44, 0xfa, 0xee, // vpclmulqdq xmm7, xmm1, xmm2, 0b11101110
    ];
    let mut pcl_xmm = [0u128; 16];
    let mut pcl_hi = [0u128; 16];
    pcl_xmm[1] = u128_from(0xa76c_4f06_a12b_fce0, 0x9b80_767f_1e6a_060f);
    pcl_hi[1] = u128_from(0xffff_ffff_ffff_ffff, 0xeeee_eeee_eeee_eeee);
    pcl_xmm[2] = u128_from(0x6868_c3f3_aaed_56e0, 0xf0fc_e9e2_94e6_e6de);
    pcl_hi[2] = u128_from(0xdddd_dddd_dddd_dddd, 0xcccc_cccc_cccc_cccc);
    for r in 3..=7 {
        pcl_xmm[r] = pcl_xmm[1];
        pcl_hi[r] = pcl_hi[1];
    }
    let c = make_case(&pcl_code, pcl_xmm, &[]);
    let (stop, st, hi_out) = avx_tests::run_avx(&mut f, &c, pcl_hi);
    assert_eq!(stop, Stop::Done, "vpclmulqdq_256.asm");
    let pcl_expected: [(usize, [u64; 4]); 5] = [
        (
            3,
            [
                0x1e20_17c5_bee2_9400,
                0x3835_8e40_cc36_7c7a,
                0x4b4b_4b4b_4b4b_4b4b,
                0x4b4b_4b4b_4b4b_4b4b,
            ],
        ),
        (
            4,
            [
                0xe208_1479_52de_57a0,
                0x317d_360f_86c8_0dc9,
                0x4646_4646_4646_4646,
                0x4646_4646_4646_4646,
            ],
        ),
        (
            5,
            [
                0xbba5_4c87_da87_2b40,
                0x6495_428b_7641_ebe6,
                0x4444_4444_4444_4444,
                0x4444_4444_4444_4444,
            ],
        ),
        (
            6,
            [
                0x170b_5a1b_5cdd_42ea,
                0x719f_094b_b235_8ca1,
                0x4848_4848_4848_4848,
                0x4848_4848_4848_4848,
            ],
        ),
        (7, [0x1e20_17c5_bee2_9400, 0x3835_8e40_cc36_7c7a, 0, 0]),
    ];
    for (r, exp) in pcl_expected {
        assert_eq!(
            st.xmm[r],
            u128_from(exp[0], exp[1]),
            "vpclmulqdq_256 ymm{r}.lo"
        );
        assert_eq!(
            hi_out[r],
            u128_from(exp[2], exp[3]),
            "vpclmulqdq_256 ymm{r}.hi"
        );
    }
}
