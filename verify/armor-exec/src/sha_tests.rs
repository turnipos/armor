//! Execution, Intel SDM reference oracle, and NIST FIPS-180-4 SHA-1 / SHA-256
//! tests for x86 SHA-NI (`SHA1RNDS4`, `SHA1NEXTE`, `SHA1MSG1`, `SHA1MSG2`,
//! `SHA256RNDS2`, `SHA256MSG1`, `SHA256MSG2`), including self-aliasing,
//! `xmm0` & `ymm_hi` preservation, legacy `#GP` alignment I3 traps, `#UD` /
//! `Unsupported` gating when `features.sha == false`, CPUID leaf 7 EBX[29],
//! and both `Mode::X64` and `Mode::X86` execution.

use super::*;
use armor_core::cpuid::{self, ebx7};
use armor_core::state::{Reason, X86_ESP};
use armor_core::{Features, Mode};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSI: usize = 6;
const RDI: usize = 7;

const BASELINE_CRYPTO: Features = Features {
    aes: true,
    pmull: true,
    sha: true,
    ..Features::BASELINE
};

fn sha_opts(features: Features, avx: bool) -> Options {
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

fn lanes(v: u128) -> [u32; 4] {
    [
        v as u32,
        (v >> 32) as u32,
        (v >> 64) as u32,
        (v >> 96) as u32,
    ]
}

fn from_lanes(w: [u32; 4]) -> u128 {
    u128::from(w[0])
        | (u128::from(w[1]) << 32)
        | (u128::from(w[2]) << 64)
        | (u128::from(w[3]) << 96)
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

// ---------------------------------------------------------------------------
// Exact Intel SDM Vol. 2B reference oracles for all 7 x86 SHA-NI instructions
// ---------------------------------------------------------------------------

fn ref_sha1rnds4(dst: u128, src: u128, imm8: u8) -> u128 {
    let [d0, c0, b0, a0] = lanes(dst);
    let [w3, w2, w1, w0] = lanes(src);
    let (mut a, mut b, mut c, mut d, mut e) = (a0, b0, c0, d0, 0u32);
    let (func, k): (fn(u32, u32, u32) -> u32, u32) = match imm8 & 3 {
        0 => (|x, y, z| (x & y) ^ (!x & z), 0x5A82_7999),
        1 => (|x, y, z| x ^ y ^ z, 0x6ED9_EBA1),
        2 => (|x, y, z| (x & y) ^ (x & z) ^ (y & z), 0x8F1B_BCDC),
        _ => (|x, y, z| x ^ y ^ z, 0xCA62_C1D6),
    };
    for &w in &[w0, w1, w2, w3] {
        let next_a = func(b, c, d)
            .wrapping_add(a.rotate_left(5))
            .wrapping_add(w)
            .wrapping_add(e)
            .wrapping_add(k);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = next_a;
    }
    from_lanes([d, c, b, a])
}

fn ref_sha1nexte(dst: u128, src: u128) -> u128 {
    let [_, _, _, a] = lanes(dst);
    let [w3, w2, w1, w0] = lanes(src);
    from_lanes([w3, w2, w1, w0.wrapping_add(a.rotate_left(30))])
}

fn ref_sha1msg1(dst: u128, src: u128) -> u128 {
    let [w3, w2, w1, w0] = lanes(dst);
    let [_, _, w5, w4] = lanes(src);
    from_lanes([w5 ^ w3, w4 ^ w2, w3 ^ w1, w2 ^ w0])
}

fn ref_sha1msg2(dst: u128, src: u128) -> u128 {
    let [s0, s1, s2, s3] = lanes(dst);
    let [w15, w14, w13, _] = lanes(src);
    let w16 = (s3 ^ w13).rotate_left(1);
    let w17 = (s2 ^ w14).rotate_left(1);
    let w18 = (s1 ^ w15).rotate_left(1);
    let w19 = (s0 ^ w16).rotate_left(1);
    from_lanes([w19, w18, w17, w16])
}

fn sha256_ch(e: u32, f: u32, g: u32) -> u32 {
    (e & f) ^ (!e & g)
}

fn sha256_maj(a: u32, b: u32, c: u32) -> u32 {
    (a & b) ^ (a & c) ^ (b & c)
}

fn sha256_big_sigma0(a: u32) -> u32 {
    a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)
}

fn sha256_big_sigma1(e: u32) -> u32 {
    e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)
}

fn sha256_sigma0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

fn sha256_sigma1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

fn ref_sha256rnds2(dst: u128, src: u128, wk: u128) -> u128 {
    let [mut h, mut g, mut d, mut c] = lanes(dst);
    let [mut f, mut e, mut b, mut a] = lanes(src);
    let [wk0, wk1, _, _] = lanes(wk);
    for &k in &[wk0, wk1] {
        let t1 = sha256_ch(e, f, g)
            .wrapping_add(sha256_big_sigma1(e))
            .wrapping_add(k)
            .wrapping_add(h);
        let t2 = sha256_maj(a, b, c).wrapping_add(sha256_big_sigma0(a));
        let new_a = t1.wrapping_add(t2);
        let new_e = t1.wrapping_add(d);
        h = g;
        g = f;
        f = e;
        e = new_e;
        d = c;
        c = b;
        b = a;
        a = new_a;
    }
    from_lanes([f, e, b, a])
}

fn ref_sha256msg1(dst: u128, src: u128) -> u128 {
    let [w0, w1, w2, w3] = lanes(dst);
    let [w4, _, _, _] = lanes(src);
    from_lanes([
        w0.wrapping_add(sha256_sigma0(w1)),
        w1.wrapping_add(sha256_sigma0(w2)),
        w2.wrapping_add(sha256_sigma0(w3)),
        w3.wrapping_add(sha256_sigma0(w4)),
    ])
}

fn ref_sha256msg2(dst: u128, src: u128) -> u128 {
    let [x0, x1, x2, x3] = lanes(dst);
    let [_, _, w14, w15] = lanes(src);
    let w16 = x0.wrapping_add(sha256_sigma1(w14));
    let w17 = x1.wrapping_add(sha256_sigma1(w15));
    let w18 = x2.wrapping_add(sha256_sigma1(w16));
    let w19 = x3.wrapping_add(sha256_sigma1(w17));
    from_lanes([w16, w17, w18, w19])
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS-180-4 SHA-1 and SHA-256 reference digesters for multi-block checks
// ---------------------------------------------------------------------------

fn pad_sha_message(msg: &[u8]) -> Vec<u8> {
    let bit_len = (msg.len() as u64) * 8;
    let mut buf = msg.to_vec();
    buf.push(0x80);
    while buf.len() % 64 != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());
    buf
}

fn ref_fips_sha1(msg: &[u8]) -> [u8; 20] {
    let padded = pad_sha_message(msg);
    let mut h = [
        0x6745_2301u32,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) ^ (!b & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) ^ (b & d) ^ (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn ref_fips_sha256(msg: &[u8]) -> [u8; 32] {
    let padded = pad_sha_message(msg);
    let mut h = [
        0x6a09_e667u32,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            w[i] = sha256_sigma1(w[i - 2])
                .wrapping_add(w[i - 7])
                .wrapping_add(sha256_sigma0(w[i - 15]))
                .wrapping_add(w[i - 16]);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let t1 = hh
                .wrapping_add(sha256_big_sigma1(e))
                .wrapping_add(sha256_ch(e, f, g))
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let t2 = sha256_big_sigma0(a).wrapping_add(sha256_maj(a, b, c));
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// x86 SHA-NI assembly builders (valid identically in Mode::X64 and Mode::X86!)
// ---------------------------------------------------------------------------

fn modrm_rr(dst: u8, src: u8) -> u8 {
    0xc0 | ((dst & 7) << 3) | (src & 7)
}

fn modrm_rdi_disp8(reg: u8, disp: i8) -> [u8; 2] {
    [0x47 | ((reg & 7) << 3), disp as u8]
}

fn modrm_rdi_disp32(reg: u8, disp: u32) -> [u8; 5] {
    let b = disp.to_le_bytes();
    [0x87 | ((reg & 7) << 3), b[0], b[1], b[2], b[3]]
}

fn modrm_rsi_disp8(reg: u8, disp: i8) -> [u8; 2] {
    [0x46 | ((reg & 7) << 3), disp as u8]
}

/// Emit a complete SHA-1 multi-block compression loop using `SHA1RNDS4`,
/// `SHA1NEXTE`, `SHA1MSG1`, and `SHA1MSG2`.
///
/// ABI (valid in both 64-bit and 32-bit x86):
/// - `rdi`/`edi`: state buffer (`[0x00..0x10]` = `[H3, H2, H1, H0]`,
///   `[0x10..0x20]` = `[0, 0, 0, H4]`, `[0x20..0x30]` = byte-reverse mask `[15..=0]`)
/// - `rsi`/`esi`: pointer to padded 64-byte message blocks
/// - `ecx`: number of 64-byte blocks (>= 1)
fn build_sha1_compress_loop() -> Vec<u8> {
    let mut code = Vec::new();
    // movdqa xmm0, [rdi + 0x00]  (ABCD = [D, C, B, A])
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, 0x07]);
    // movdqa xmm1, [rdi + 0x10]  (E0 = [0, 0, 0, E])
    code.extend_from_slice(&[0x66, 0x0f, 0x6f]);
    code.extend_from_slice(&modrm_rdi_disp8(1, 0x10));
    // movdqa xmm3, [rdi + 0x20]  (SHUF_MASK)
    code.extend_from_slice(&[0x66, 0x0f, 0x6f]);
    code.extend_from_slice(&modrm_rdi_disp8(3, 0x20));

    let loop_top = code.len();

    // Group 0 (rounds 0..3):
    // movdqu xmm4, [rsi + 0]; pshufb xmm4, xmm3
    code.extend_from_slice(&[0xf3, 0x0f, 0x6f, 0x26]);
    code.extend_from_slice(&[0x66, 0x0f, 0x38, 0x00, modrm_rr(4, 3)]);
    // paddd xmm1, xmm4
    code.extend_from_slice(&[0x66, 0x0f, 0xfe, modrm_rr(1, 4)]);
    // movdqa xmm2, xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(2, 0)]);
    // sha1rnds4 xmm0, xmm1, 0
    code.extend_from_slice(&[0x0f, 0x3a, 0xcc, modrm_rr(0, 1), 0]);

    // Group 1 (rounds 4..7):
    // movdqu xmm5, [rsi + 16]; pshufb xmm5, xmm3
    code.extend_from_slice(&[0xf3, 0x0f, 0x6f]);
    code.extend_from_slice(&modrm_rsi_disp8(5, 16));
    code.extend_from_slice(&[0x66, 0x0f, 0x38, 0x00, modrm_rr(5, 3)]);
    // sha1nexte xmm2, xmm5
    code.extend_from_slice(&[0x0f, 0x38, 0xc8, modrm_rr(2, 5)]);
    // movdqa xmm1, xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(1, 0)]);
    // sha1rnds4 xmm0, xmm2, 0
    code.extend_from_slice(&[0x0f, 0x3a, 0xcc, modrm_rr(0, 2), 0]);
    // sha1msg1 xmm4, xmm5
    code.extend_from_slice(&[0x0f, 0x38, 0xc9, modrm_rr(4, 5)]);

    // Group 2 (rounds 8..11):
    // movdqu xmm6, [rsi + 32]; pshufb xmm6, xmm3
    code.extend_from_slice(&[0xf3, 0x0f, 0x6f]);
    code.extend_from_slice(&modrm_rsi_disp8(6, 32));
    code.extend_from_slice(&[0x66, 0x0f, 0x38, 0x00, modrm_rr(6, 3)]);
    // sha1nexte xmm1, xmm6
    code.extend_from_slice(&[0x0f, 0x38, 0xc8, modrm_rr(1, 6)]);
    // movdqa xmm2, xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(2, 0)]);
    // sha1rnds4 xmm0, xmm1, 0
    code.extend_from_slice(&[0x0f, 0x3a, 0xcc, modrm_rr(0, 1), 0]);
    // sha1msg1 xmm5, xmm6; pxor xmm4, xmm6
    code.extend_from_slice(&[0x0f, 0x38, 0xc9, modrm_rr(5, 6)]);
    code.extend_from_slice(&[0x66, 0x0f, 0xef, modrm_rr(4, 6)]);

    // Group 3 (rounds 12..15):
    // movdqu xmm7, [rsi + 48]; pshufb xmm7, xmm3
    code.extend_from_slice(&[0xf3, 0x0f, 0x6f]);
    code.extend_from_slice(&modrm_rsi_disp8(7, 48));
    code.extend_from_slice(&[0x66, 0x0f, 0x38, 0x00, modrm_rr(7, 3)]);
    // sha1nexte xmm2, xmm7
    code.extend_from_slice(&[0x0f, 0x38, 0xc8, modrm_rr(2, 7)]);
    // movdqa xmm1, xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(1, 0)]);
    // sha1rnds4 xmm0, xmm2, 0
    code.extend_from_slice(&[0x0f, 0x3a, 0xcc, modrm_rr(0, 2), 0]);
    // sha1msg1 xmm6, xmm7; pxor xmm5, xmm7; sha1msg2 xmm4, xmm7
    code.extend_from_slice(&[0x0f, 0x38, 0xc9, modrm_rr(6, 7)]);
    code.extend_from_slice(&[0x66, 0x0f, 0xef, modrm_rr(5, 7)]);
    code.extend_from_slice(&[0x0f, 0x38, 0xca, modrm_rr(4, 7)]);

    // Groups 4..19 (rounds 16..79):
    for g in 4..20u8 {
        let m0 = 4 + (g % 4);
        let m1 = 4 + ((g + 1) % 4);
        let m2 = 4 + ((g + 2) % 4);
        let m3 = 4 + ((g + 3) % 4);
        let (e_cur, e_save) = if g % 2 == 0 { (1u8, 2u8) } else { (2u8, 1u8) };
        let func = g / 5;

        // sha1nexte e_cur, m0
        code.extend_from_slice(&[0x0f, 0x38, 0xc8, modrm_rr(e_cur, m0)]);
        // movdqa e_save, xmm0
        code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(e_save, 0)]);
        // sha1rnds4 xmm0, e_cur, func
        code.extend_from_slice(&[0x0f, 0x3a, 0xcc, modrm_rr(0, e_cur), func]);

        if g <= 16 {
            // sha1msg1 m3, m0
            code.extend_from_slice(&[0x0f, 0x38, 0xc9, modrm_rr(m3, m0)]);
        }
        if g <= 17 {
            // pxor m2, m0
            code.extend_from_slice(&[0x66, 0x0f, 0xef, modrm_rr(m2, m0)]);
        }
        if g <= 18 {
            // sha1msg2 m1, m0
            code.extend_from_slice(&[0x0f, 0x38, 0xca, modrm_rr(m1, m0)]);
        }
    }

    // Finalize block: xmm1 holds ABCD_76, xmm0 holds ABCD_80.
    // sha1nexte xmm1, [rdi + 0x10]   (E_new = ROL32(A_76, 30) + E_save)
    code.extend_from_slice(&[0x0f, 0x38, 0xc8]);
    code.extend_from_slice(&modrm_rdi_disp8(1, 0x10));
    // paddd xmm0, [rdi + 0x00]       (ABCD_new = ABCD_80 + ABCD_save)
    code.extend_from_slice(&[0x66, 0x0f, 0xfe, 0x07]);
    // movdqa [rdi + 0x00], xmm0
    code.extend_from_slice(&[0x66, 0x0f, 0x7f, 0x07]);
    // movdqa [rdi + 0x10], xmm1
    code.extend_from_slice(&[0x66, 0x0f, 0x7f]);
    code.extend_from_slice(&modrm_rdi_disp8(1, 0x10));

    // add esi, 64 (valid in both 32-bit and 64-bit since MEM_BASE < 4 GiB in tests? Wait:
    // MEM_BASE in x64 is 0x40_0000_0000 > 4 GiB! Use `lea esi/rsi, [rsi + 64]`? No, `add` on
    // 64-bit needs REX.W in x64, whereas `83 c6 40` truncates RSI to 32-bit in x64!)
    // Use caller-provided mode flag for pointer increment so both 64-bit and 32-bit work cleanly.
    // Wait: let's patch pointer increment via a boolean parameter instead!
    let _ = loop_top;
    code
}

fn build_sha1_loop(is_x64: bool) -> Vec<u8> {
    let mut code = build_sha1_compress_loop();
    // Loop top is after the 3 initial movdqa loads (4 + 5 + 5 = 14 bytes).
    let loop_top = 14usize;
    if is_x64 {
        // add rsi, 64
        code.extend_from_slice(&[0x48, 0x83, 0xc6, 0x40]);
    } else {
        // add esi, 64
        code.extend_from_slice(&[0x83, 0xc6, 0x40]);
    }
    // sub ecx, 1; jnz rel32 loop_top
    code.extend_from_slice(&[0x83, 0xe9, 0x01]);
    code.extend_from_slice(&[0x0f, 0x85]);
    let rel = (loop_top as isize) - ((code.len() + 4) as isize);
    code.extend_from_slice(&(rel as i32).to_le_bytes());
    code
}

/// Emit a complete SHA-256 multi-block compression loop using `SHA256RNDS2`,
/// `SHA256MSG1`, and `SHA256MSG2`.
///
/// ABI (valid in both 64-bit and 32-bit x86):
/// - `rdi`/`edi`: state buffer:
///   - `[0x00..0x10]`: `STATE0 = [H5, H4, H1, H0]`
///   - `[0x10..0x20]`: `STATE1 = [H7, H6, H3, H2]`
///   - `[0x20..0x30]`: byte-swap mask `[3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12]`
///   - `[0x40..0x140]`: `SHA256_K[0..64]` (64 little-endian u32s)
/// - `rsi`/`esi`: pointer to padded 64-byte message blocks
/// - `ecx`: number of 64-byte blocks (>= 1)
fn build_sha256_loop(is_x64: bool) -> Vec<u8> {
    let mut code = Vec::new();
    // movdqa xmm1, [rdi + 0x00]  (STATE0 = [F, E, B, A])
    code.extend_from_slice(&[0x66, 0x0f, 0x6f, 0x0f]);
    // movdqa xmm2, [rdi + 0x10]  (STATE1 = [H, G, D, C])
    code.extend_from_slice(&[0x66, 0x0f, 0x6f]);
    code.extend_from_slice(&modrm_rdi_disp8(2, 0x10));

    let loop_top = code.len();

    for g in 0..16u8 {
        let m0 = 4 + (g % 4);
        let m1 = 4 + ((g + 1) % 4);
        let m3 = 4 + ((g + 3) % 4);

        if g < 4 {
            // movdqu m0, [rsi + 16*g]
            code.extend_from_slice(&[0xf3, 0x0f, 0x6f]);
            code.extend_from_slice(&modrm_rsi_disp8(m0, (g * 16) as i8));
            // pshufb m0, [rdi + 0x20]
            code.extend_from_slice(&[0x66, 0x0f, 0x38, 0x00]);
            code.extend_from_slice(&modrm_rdi_disp8(m0, 0x20));
        }

        // movdqa xmm0, m0
        code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(0, m0)]);
        // paddd xmm0, [rdi + 0x40 + 16*g]
        code.extend_from_slice(&[0x66, 0x0f, 0xfe]);
        code.extend_from_slice(&modrm_rdi_disp32(0, 0x40 + u32::from(g) * 16));

        // sha256rnds2 xmm2, xmm1, <xmm0>
        code.extend_from_slice(&[0x0f, 0x38, 0xcb, modrm_rr(2, 1)]);
        // pshufd xmm0, xmm0, 0x0e
        code.extend_from_slice(&[0x66, 0x0f, 0x70, modrm_rr(0, 0), 0x0e]);
        // sha256rnds2 xmm1, xmm2, <xmm0>
        code.extend_from_slice(&[0x0f, 0x38, 0xcb, modrm_rr(1, 2)]);

        // Schedule updates (do palignr+paddd+msg2 BEFORE msg1 so m3 stays raw for palignr!):
        if (3..=14).contains(&g) {
            // movdqa xmm3, m0
            code.extend_from_slice(&[0x66, 0x0f, 0x6f, modrm_rr(3, m0)]);
            // palignr xmm3, m3, 4
            code.extend_from_slice(&[0x66, 0x0f, 0x3a, 0x0f, modrm_rr(3, m3), 4]);
            // paddd m1, xmm3
            code.extend_from_slice(&[0x66, 0x0f, 0xfe, modrm_rr(m1, 3)]);
            // sha256msg2 m1, m0
            code.extend_from_slice(&[0x0f, 0x38, 0xcd, modrm_rr(m1, m0)]);
        }
        if (1..=12).contains(&g) {
            // sha256msg1 m3, m0
            code.extend_from_slice(&[0x0f, 0x38, 0xcc, modrm_rr(m3, m0)]);
        }
    }

    // paddd xmm1, [rdi + 0x00]; movdqa [rdi + 0x00], xmm1
    code.extend_from_slice(&[0x66, 0x0f, 0xfe, 0x0f]);
    code.extend_from_slice(&[0x66, 0x0f, 0x7f, 0x0f]);
    // paddd xmm2, [rdi + 0x10]; movdqa [rdi + 0x10], xmm2
    code.extend_from_slice(&[0x66, 0x0f, 0xfe]);
    code.extend_from_slice(&modrm_rdi_disp8(2, 0x10));
    code.extend_from_slice(&[0x66, 0x0f, 0x7f]);
    code.extend_from_slice(&modrm_rdi_disp8(2, 0x10));

    if is_x64 {
        code.extend_from_slice(&[0x48, 0x83, 0xc6, 0x40]);
    } else {
        code.extend_from_slice(&[0x83, 0xc6, 0x40]);
    }
    code.extend_from_slice(&[0x83, 0xe9, 0x01]);
    code.extend_from_slice(&[0x0f, 0x85]);
    let rel = (loop_top as isize) - ((code.len() + 4) as isize);
    code.extend_from_slice(&(rel as i32).to_le_bytes());
    code
}

fn init_sha1_mem(msg: &[u8]) -> (Vec<u8>, usize) {
    let padded = pad_sha_message(msg);
    let blocks = padded.len() / 64;
    let mut mem = vec![0u8; 0x200 + padded.len()];
    // [0x00..0x10]: [D, C, B, A] = [H3, H2, H1, H0]
    let abcd = from_lanes([0x1032_5476, 0x98BA_DCFE, 0xEFCD_AB89, 0x6745_2301]);
    let e0 = from_lanes([0, 0, 0, 0xC3D2_E1F0]);
    mem[0x00..0x10].copy_from_slice(&abcd.to_le_bytes());
    mem[0x10..0x20].copy_from_slice(&e0.to_le_bytes());
    let shuf_mask: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
    mem[0x20..0x30].copy_from_slice(&shuf_mask);
    mem[0x200..0x200 + padded.len()].copy_from_slice(&padded);
    (mem, blocks)
}

fn read_sha1_digest(mem: &[u8]) -> [u8; 20] {
    let abcd = u128::from_le_bytes(mem[0x00..0x10].try_into().unwrap());
    let e0 = u128::from_le_bytes(mem[0x10..0x20].try_into().unwrap());
    let [d, c, b, a] = lanes(abcd);
    let [_, _, _, e] = lanes(e0);
    let mut out = [0u8; 20];
    for (i, w) in [a, b, c, d, e].iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn init_sha256_mem(msg: &[u8]) -> (Vec<u8>, usize) {
    let padded = pad_sha_message(msg);
    let blocks = padded.len() / 64;
    let mut mem = vec![0u8; 0x200 + padded.len()];
    // STATE0 = [F, E, B, A] = [H5, H4, H1, H0]
    // STATE1 = [H, G, D, C] = [H7, H6, H3, H2]
    let st0 = from_lanes([0x9b05_688c, 0x510e_527f, 0xbb67_ae85, 0x6a09_e667]);
    let st1 = from_lanes([0x5be0_cd19, 0x1f83_d9ab, 0xa54f_f53a, 0x3c6e_f372]);
    mem[0x00..0x10].copy_from_slice(&st0.to_le_bytes());
    mem[0x10..0x20].copy_from_slice(&st1.to_le_bytes());
    let shuf_mask: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
    mem[0x20..0x30].copy_from_slice(&shuf_mask);
    for (i, &k) in SHA256_K.iter().enumerate() {
        mem[0x40 + 4 * i..0x44 + 4 * i].copy_from_slice(&k.to_le_bytes());
    }
    mem[0x200..0x200 + padded.len()].copy_from_slice(&padded);
    (mem, blocks)
}

fn read_sha256_digest(mem: &[u8]) -> [u8; 32] {
    let st0 = u128::from_le_bytes(mem[0x00..0x10].try_into().unwrap());
    let st1 = u128::from_le_bytes(mem[0x10..0x20].try_into().unwrap());
    let [f, e, b, a] = lanes(st0);
    let [h, g, d, c] = lanes(st1);
    let mut out = [0u8; 32];
    for (i, w) in [a, b, c, d, e, f, g, h].iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn hex_decode(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn sha_ni_all_seven_ops_match_sdm_oracle_with_aliasing_and_mem() {
    let mut next = rng(0x54a1_2560_cafe_babe);
    let mut vectors = vec![
        (0u128, 0u128, 0u128),
        (u128::MAX, u128::MAX, u128::MAX),
        (u128::MAX, 0, u128::MAX),
        (0, u128::MAX, 0),
        // Distinct per-lane markers to catch any 32-bit lane-order mistake immediately.
        (
            from_lanes([0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888]),
            from_lanes([0x9999_aaaa, 0xbbbb_cccc, 0xdddd_eeee, 0xffff_0001]),
            from_lanes([0x1234_5678, 0x9abc_def0, 0xdead_beef, 0xcafe_babe]),
        ),
    ];
    for _ in 0..8 {
        vectors.push((
            u128_from(next(), next()),
            u128_from(next(), next()),
            u128_from(next(), next()),
        ));
    }

    for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
        let (_g, mut f) = armor_with(sha_opts(features, false));

        // 1. SHA1RNDS4: all 4 func values + upper ignored bits, rr / self-alias / mem / high-reg.
        let imms: Vec<u8> = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x58, 0xab, 0xfc, 0xfd, 0xfe, 0xff,
        ]
        .into_iter()
        .collect();
        for imm in imms {
            let rr = [0x0f, 0x3a, 0xcc, 0xc1, imm]; // sha1rnds4 xmm0, xmm1, imm
            let self_op = [0x0f, 0x3a, 0xcc, 0xc0, imm]; // sha1rnds4 xmm0, xmm0, imm
            let rm = [0x0f, 0x3a, 0xcc, 0x07, imm]; // sha1rnds4 xmm0, [rdi], imm
            let hi_rr = [0x45, 0x0f, 0x3a, 0xcc, 0xc1, imm]; // sha1rnds4 xmm8, xmm9, imm
            for &(a, b, _) in vectors.iter().take(7) {
                let mut xmm = [0u128; 16];
                xmm[0] = a;
                xmm[1] = b;
                xmm[8] = a;
                xmm[9] = b;
                let mem = b.to_le_bytes();
                let want_ab = ref_sha1rnds4(a, b, imm);
                let want_aa = ref_sha1rnds4(a, a, imm);

                let s = f.run(&make_case(&rr, xmm, &[])).unwrap();
                assert_eq!(s.xmm[0], want_ab, "sha1rnds4 rr imm={imm:#x}");
                assert_eq!(s.xmm[1], b, "sha1rnds4 rr clobbered src");

                let s = f.run(&make_case(&self_op, xmm, &[])).unwrap();
                assert_eq!(s.xmm[0], want_aa, "sha1rnds4 self imm={imm:#x}");

                let s = f.run(&make_case(&rm, xmm, &mem)).unwrap();
                assert_eq!(s.xmm[0], want_ab, "sha1rnds4 rm imm={imm:#x}");

                let s = f.run(&make_case(&hi_rr, xmm, &[])).unwrap();
                assert_eq!(s.xmm[8], want_ab, "sha1rnds4 hi_rr imm={imm:#x}");
                assert_eq!(s.xmm[9], b, "sha1rnds4 hi_rr clobbered src");
            }
        }
        // Exhaustively verify all 256 imm8 bytes (upper 6 bits ignored, only imm8 & 3 matters).
        let (a_ex, b_ex, _) = vectors[4];
        let mut xmm_ex = [0u128; 16];
        xmm_ex[0] = a_ex;
        xmm_ex[1] = b_ex;
        for imm in 0u8..=0xff {
            let rr = [0x0f, 0x3a, 0xcc, 0xc1, imm];
            let s = f.run(&make_case(&rr, xmm_ex, &[])).unwrap();
            assert_eq!(
                s.xmm[0],
                ref_sha1rnds4(a_ex, b_ex, imm),
                "sha1rnds4 exhaustive imm={imm:#04x}"
            );
        }

        // 2. Two-operand SHA-NI ops: SHA1NEXTE, SHA1MSG1, SHA1MSG2, SHA256MSG1, SHA256MSG2.
        type BinOracle = fn(u128, u128) -> u128;
        let ops2: [(&str, u8, BinOracle); 5] = [
            ("sha1nexte", 0xc8, ref_sha1nexte),
            ("sha1msg1", 0xc9, ref_sha1msg1),
            ("sha1msg2", 0xca, ref_sha1msg2),
            ("sha256msg1", 0xcc, ref_sha256msg1),
            ("sha256msg2", 0xcd, ref_sha256msg2),
        ];
        for (name, opc, oracle) in ops2 {
            let rr = [0x0f, 0x38, opc, 0xc1]; // op xmm0, xmm1
            let self_op = [0x0f, 0x38, opc, 0xc0]; // op xmm0, xmm0
            let rm = [0x0f, 0x38, opc, 0x07]; // op xmm0, [rdi]
            let hi_rr = [0x45, 0x0f, 0x38, opc, 0xd3]; // op xmm10, xmm11
            for &(a, b, _) in &vectors {
                let mut xmm = [0u128; 16];
                xmm[0] = a;
                xmm[1] = b;
                xmm[10] = a;
                xmm[11] = b;
                let mem = b.to_le_bytes();
                let want_ab = oracle(a, b);
                let want_aa = oracle(a, a);

                let s = f.run(&make_case(&rr, xmm, &[])).unwrap();
                assert_eq!(s.xmm[0], want_ab, "{name} rr");
                assert_eq!(s.xmm[1], b, "{name} rr clobbered src");

                let s = f.run(&make_case(&self_op, xmm, &[])).unwrap();
                assert_eq!(s.xmm[0], want_aa, "{name} self");

                let s = f.run(&make_case(&rm, xmm, &mem)).unwrap();
                assert_eq!(s.xmm[0], want_ab, "{name} rm");

                let s = f.run(&make_case(&hi_rr, xmm, &[])).unwrap();
                assert_eq!(s.xmm[10], want_ab, "{name} hi_rr");
                assert_eq!(s.xmm[11], b, "{name} hi_rr clobbered src");
            }
        }

        // 3. SHA256RNDS2: distinct, dst==src, dst==xmm0, src==xmm0, dst==src==xmm0,
        //    aligned mem (dst!=xmm0 and dst==xmm0), high regs, and ignored wk[127:64].
        let r2_distinct = [0x0f, 0x38, 0xcb, 0xca]; // sha256rnds2 xmm1, xmm2, <xmm0>
        let r2_dst_eq_src = [0x0f, 0x38, 0xcb, 0xc9]; // sha256rnds2 xmm1, xmm1, <xmm0>
        let r2_dst_eq_wk = [0x0f, 0x38, 0xcb, 0xc1]; // sha256rnds2 xmm0, xmm1, <xmm0>
        let r2_src_eq_wk = [0x0f, 0x38, 0xcb, 0xc8]; // sha256rnds2 xmm1, xmm0, <xmm0>
        let r2_all_eq = [0x0f, 0x38, 0xcb, 0xc0]; // sha256rnds2 xmm0, xmm0, <xmm0>
        let r2_mem = [0x0f, 0x38, 0xcb, 0x0f]; // sha256rnds2 xmm1, [rdi], <xmm0>
        let r2_mem_dst0 = [0x0f, 0x38, 0xcb, 0x07]; // sha256rnds2 xmm0, [rdi], <xmm0>
        let r2_hi = [0x45, 0x0f, 0x38, 0xcb, 0xca]; // sha256rnds2 xmm9, xmm10, <xmm0>

        for &(a, b, wk) in &vectors {
            let mut xmm = [0u128; 16];
            xmm[0] = wk;
            xmm[1] = a;
            xmm[2] = b;
            xmm[9] = a;
            xmm[10] = b;
            let mem = b.to_le_bytes();

            let s = f.run(&make_case(&r2_distinct, xmm, &[])).unwrap();
            assert_eq!(s.xmm[1], ref_sha256rnds2(a, b, wk), "sha256rnds2 distinct");
            assert_eq!(s.xmm[0], wk, "sha256rnds2 distinct clobbered xmm0");
            assert_eq!(s.xmm[2], b, "sha256rnds2 distinct clobbered src");

            // Upper 64 bits of xmm0 must be ignored.
            let mut xmm_alt = xmm;
            xmm_alt[0] = wk ^ (0xffff_ffff_ffff_ffffu128 << 64);
            let s_alt = f.run(&make_case(&r2_distinct, xmm_alt, &[])).unwrap();
            assert_eq!(s_alt.xmm[1], s.xmm[1], "sha256rnds2 upper xmm0 not ignored");

            let s = f.run(&make_case(&r2_dst_eq_src, xmm, &[])).unwrap();
            assert_eq!(s.xmm[1], ref_sha256rnds2(a, a, wk), "sha256rnds2 dst==src");
            assert_eq!(s.xmm[0], wk, "sha256rnds2 dst==src clobbered xmm0");

            let s = f.run(&make_case(&r2_dst_eq_wk, xmm, &[])).unwrap();
            assert_eq!(
                s.xmm[0],
                ref_sha256rnds2(wk, a, wk),
                "sha256rnds2 dst==xmm0"
            );
            assert_eq!(s.xmm[1], a, "sha256rnds2 dst==xmm0 clobbered src");

            let s = f.run(&make_case(&r2_src_eq_wk, xmm, &[])).unwrap();
            assert_eq!(
                s.xmm[1],
                ref_sha256rnds2(a, wk, wk),
                "sha256rnds2 src==xmm0"
            );
            assert_eq!(s.xmm[0], wk, "sha256rnds2 src==xmm0 clobbered xmm0");

            let s = f.run(&make_case(&r2_all_eq, xmm, &[])).unwrap();
            assert_eq!(
                s.xmm[0],
                ref_sha256rnds2(wk, wk, wk),
                "sha256rnds2 dst==src==xmm0"
            );

            let s = f.run(&make_case(&r2_mem, xmm, &mem)).unwrap();
            assert_eq!(s.xmm[1], ref_sha256rnds2(a, b, wk), "sha256rnds2 mem");
            assert_eq!(s.xmm[0], wk, "sha256rnds2 mem clobbered xmm0");

            let s = f.run(&make_case(&r2_mem_dst0, xmm, &mem)).unwrap();
            assert_eq!(
                s.xmm[0],
                ref_sha256rnds2(wk, b, wk),
                "sha256rnds2 mem dst==xmm0"
            );

            let s = f.run(&make_case(&r2_hi, xmm, &[])).unwrap();
            assert_eq!(s.xmm[9], ref_sha256rnds2(a, b, wk), "sha256rnds2 hi regs");
            assert_eq!(s.xmm[0], wk, "sha256rnds2 hi regs clobbered xmm0");
            assert_eq!(s.xmm[10], b, "sha256rnds2 hi regs clobbered src");
        }
    }
}

#[test]
fn nist_fips_180_4_sha1_and_sha256_vectors_x64() {
    let long_msg = vec![b'a'; 1000];
    let sha1_vectors: &[(&str, &[u8], &str)] = &[
        ("empty", b"", "da39a3ee5e6b4b0d3255bfef95601890afd80709"),
        ("abc", b"abc", "a9993e364706816aba3e25717850c26c9cd0d89d"),
        (
            "2-block 56B",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1",
        ),
        (
            "2-block 112B",
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "a49b2446a02c645bf419f995b67091253a04a259",
        ),
        (
            "16-block 1000x'a'",
            &long_msg,
            "291e9a6c66994949b57ba5e650361e98fc36b1ba",
        ),
    ];

    let sha256_vectors: &[(&str, &[u8], &str)] = &[
        (
            "empty",
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "abc",
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            "2-block 56B",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            "2-block 112B",
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
        (
            "16-block 1000x'a'",
            &long_msg,
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
        ),
    ];

    let sha1_code = build_sha1_loop(true);
    let sha256_code = build_sha256_loop(true);

    for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
        let (_g, mut f) = armor_with(sha_opts(features, false));

        for &(name, msg, hex_want) in sha1_vectors {
            let want = hex_decode(hex_want);
            assert_eq!(ref_fips_sha1(msg).as_slice(), want.as_slice());

            let (mem, blocks) = init_sha1_mem(msg);
            let mut c = make_case(&sha1_code, [0; 16], &mem);
            c.gpr[RSI] = MEM_BASE + 0x200;
            c.gpr[RCX] = blocks as u64;
            let st = f.run(&c).unwrap();
            let got = read_sha1_digest(&st.mem);
            assert_eq!(
                got.as_slice(),
                want.as_slice(),
                "x64 SHA-1 FIPS-180-4 vector {name} (afp={})",
                features.afp
            );
        }

        for &(name, msg, hex_want) in sha256_vectors {
            let want = hex_decode(hex_want);
            assert_eq!(ref_fips_sha256(msg).as_slice(), want.as_slice());

            let (mem, blocks) = init_sha256_mem(msg);
            let mut c = make_case(&sha256_code, [0; 16], &mem);
            c.gpr[RSI] = MEM_BASE + 0x200;
            c.gpr[RCX] = blocks as u64;
            let st = f.run(&c).unwrap();
            let got = read_sha256_digest(&st.mem);
            assert_eq!(
                got.as_slice(),
                want.as_slice(),
                "x64 SHA-256 FIPS-180-4 vector {name} (afp={})",
                features.afp
            );
        }
    }
}

#[test]
fn sha_ni_preserves_ymm_hi_and_raises_gp_on_misaligned_mem_and_ud_when_disabled() {
    let ops: &[(&str, Vec<u8>)] = &[
        ("sha1rnds4", vec![0x0f, 0x3a, 0xcc, 0x07, 0x02]),
        ("sha1nexte", vec![0x0f, 0x38, 0xc8, 0x07]),
        ("sha1msg1", vec![0x0f, 0x38, 0xc9, 0x07]),
        ("sha1msg2", vec![0x0f, 0x38, 0xca, 0x07]),
        ("sha256rnds2", vec![0x0f, 0x38, 0xcb, 0x0f]), // xmm1, [rdi], <xmm0>
        ("sha256msg1", vec![0x0f, 0x38, 0xcc, 0x07]),
        ("sha256msg2", vec![0x0f, 0x38, 0xcd, 0x07]),
    ];

    // 1. Legacy SHA-NI preserves ymm_hi[0..16] untouched even when AVX is enabled.
    let mut ymm_hi_in = [0u128; 16];
    for (k, slot) in ymm_hi_in.iter_mut().enumerate() {
        *slot = u128_from(0x3000_0000 + k as u64, 0x4000_0000 + k as u64);
    }
    let rr_ops: &[(&str, Vec<u8>)] = &[
        ("sha1rnds4", vec![0x0f, 0x3a, 0xcc, 0xc1, 0x01]),
        ("sha1nexte", vec![0x0f, 0x38, 0xc8, 0xc1]),
        ("sha1msg1", vec![0x0f, 0x38, 0xc9, 0xc1]),
        ("sha1msg2", vec![0x0f, 0x38, 0xca, 0xc1]),
        ("sha256rnds2", vec![0x0f, 0x38, 0xcb, 0xca]),
        ("sha256msg1", vec![0x0f, 0x38, 0xcc, 0xc1]),
        ("sha256msg2", vec![0x0f, 0x38, 0xcd, 0xc1]),
    ];
    for (name, code) in rr_ops {
        let mut xmm = [0u128; 16];
        xmm[0] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        xmm[1] = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000;
        xmm[2] = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        let c = make_case(code, xmm, &[]);
        let (_g, mut f) = armor_with(sha_opts(Features::MODERN_CRYPTO, true));
        let (stop, _st, ymm_hi_out) = avx_tests::run_avx(&mut f, &c, ymm_hi_in);
        assert_eq!(stop, Stop::Done, "{name}: stop");
        assert_eq!(ymm_hi_out, ymm_hi_in, "{name}: must preserve ymm_hi");
    }

    // 2. Misaligned memory operand raises #GP with exact I3 state.
    let sentinel0 = u128_from(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
    let sentinel1 = u128_from(0xaaaa_bbbb_cccc_dddd, 0xeeee_ffff_0000_1111);
    for (name, insn) in ops {
        let mut code = vec![0x48, 0x83, 0xc0, 0x07]; // add rax, 7
        let fault_rip = CODE_BASE + code.len() as u64;
        code.extend_from_slice(insn);

        for misalign in [1u64, 4, 8] {
            let mut c = case(&code);
            c.gpr[RAX] = 100;
            c.gpr[RDI] = MEM_BASE + misalign;
            c.xmm[0] = sentinel0;
            c.xmm[1] = sentinel1;
            c.mem[..64].fill(0xaa);

            for features in [Features::MODERN_CRYPTO, BASELINE_CRYPTO] {
                let (_g, mut f) = armor_with(sha_opts(features, false));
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
                assert_eq!(st.xmm[0], sentinel0, "{name}: xmm0 untouched (I3)");
                assert_eq!(st.xmm[1], sentinel1, "{name}: xmm1 untouched (I3)");
            }
        }
    }

    // 3. When features.sha == false, all 7 SHA-NI ops reject cleanly with Unsupported.
    for (name, code) in rr_ops {
        let (_g, mut f) = armor_with(sha_opts(Features::MODERN, false));
        let (stop, _) = run_stop(&mut f, &case(code));
        assert!(
            matches!(
                stop,
                Stop::Translate {
                    error: armor_core::Error::Unsupported { .. },
                    ..
                }
            ),
            "{name} must be Unsupported when features.sha == false, got {stop:?}"
        );
    }

    // 4. Invalid mandatory prefix (66 0F 38 C8 C1) raises #UD (InvalidOpcode) even with sha=true.
    let (_g, mut f) = armor_with(sha_opts(Features::MODERN_CRYPTO, false));
    let (stop, _) = run_stop(&mut f, &case(&[0x66, 0x0f, 0x38, 0xc8, 0xc1]));
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::InvalidOpcode,
            rip: CODE_BASE,
        }
    );
}

#[test]
fn cpuid_advertises_sha_in_leaf7_ebx29_iff_enabled() {
    for avx in [false, true] {
        for sha in [false, true] {
            let features = Features {
                sha,
                ..Features::MODERN
            };
            let (_g, mut f) = armor_with(sha_opts(features, avx));
            let want7_0 = cpuid::query_with_features(7, 0, avx, false, false, sha).map(u64::from);

            // Dynamic path (eax=7, ecx=0 in registers).
            let mut c = case(&[0x0f, 0xa2]);
            c.gpr[RAX] = 7;
            c.gpr[RCX] = 0;
            let s = f.run(&c).unwrap();
            assert_eq!(
                [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]],
                want7_0,
                "dynamic cpuid(7,0) avx={avx} sha={sha}"
            );
            assert_eq!(s.gpr[RBX] as u32 & ebx7::SHA != 0, sha);

            // Dynamic leaf 7 subleaf 1 must remain all zeros even when sha=true.
            c.gpr[RCX] = 1;
            let s1 = f.run(&c).unwrap();
            assert_eq!([s1.gpr[RAX], s1.gpr[RBX], s1.gpr[RCX], s1.gpr[RDX]], [0; 4]);

            // Folded path (`mov eax, 7; xor ecx, ecx; cpuid`).
            let folded = [0xb8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xc9, 0x0f, 0xa2];
            let s = f.run(&case(&folded)).unwrap();
            assert_eq!(
                [s.gpr[RAX], s.gpr[RBX], s.gpr[RCX], s.gpr[RDX]],
                want7_0,
                "folded cpuid(7,0) avx={avx} sha={sha}"
            );

            // Folded leaf 7 subleaf 1 (`mov eax, 7; mov ecx, 1; cpuid`) stays all zeros.
            let folded1 = [
                0xb8, 0x07, 0x00, 0x00, 0x00, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x0f, 0xa2,
            ];
            let s1 = f.run(&case(&folded1)).unwrap();
            assert_eq!([s1.gpr[RAX], s1.gpr[RBX], s1.gpr[RCX], s1.gpr[RDX]], [0; 4]);
        }
    }
}

#[test]
fn mode_x86_nist_fips_180_4_sha1_sha256_and_gp() {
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

    let long_msg = vec![b'a'; 1000];
    let vectors_sha1: &[(&str, &[u8], &str)] = &[
        ("empty", b"", "da39a3ee5e6b4b0d3255bfef95601890afd80709"),
        ("abc", b"abc", "a9993e364706816aba3e25717850c26c9cd0d89d"),
        (
            "2-block",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1",
        ),
        (
            "16-block",
            &long_msg,
            "291e9a6c66994949b57ba5e650361e98fc36b1ba",
        ),
    ];
    let vectors_sha256: &[(&str, &[u8], &str)] = &[
        (
            "empty",
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "abc",
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            "2-block",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            "16-block",
            &long_msg,
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
        ),
    ];

    let sha1_code = build_sha1_loop(false);
    let sha256_code = build_sha256_loop(false);

    for &(name, msg, hex_want) in vectors_sha1 {
        let want = hex_decode(hex_want);
        let (init_mem, blocks) = init_sha1_mem(msg);
        mem.bytes_mut()[..init_mem.len()].copy_from_slice(&init_mem);
        let (stop, _) = run32(&mut f, &mut mem, &sha1_code, &|s| {
            s.gpr[RDI] = u64::from(MEM);
            s.gpr[RSI] = u64::from(MEM + 0x200);
            s.gpr[RCX] = blocks as u64;
        });
        assert_eq!(stop, Stop::Done, "x86 SHA-1 {name}");
        assert_eq!(
            read_sha1_digest(mem.bytes()).as_slice(),
            want.as_slice(),
            "x86 SHA-1 FIPS-180-4 vector {name}"
        );
    }

    for &(name, msg, hex_want) in vectors_sha256 {
        let want = hex_decode(hex_want);
        let (init_mem, blocks) = init_sha256_mem(msg);
        mem.bytes_mut()[..init_mem.len()].copy_from_slice(&init_mem);
        let (stop, _) = run32(&mut f, &mut mem, &sha256_code, &|s| {
            s.gpr[RDI] = u64::from(MEM);
            s.gpr[RSI] = u64::from(MEM + 0x200);
            s.gpr[RCX] = blocks as u64;
        });
        assert_eq!(stop, Stop::Done, "x86 SHA-256 {name}");
        assert_eq!(
            read_sha256_digest(mem.bytes()).as_slice(),
            want.as_slice(),
            "x86 SHA-256 FIPS-180-4 vector {name}"
        );
    }

    // Misaligned legacy SHA256RNDS2 in 32-bit mode raises #GP with exact I3 state.
    let sentinel = 0xfeed_face_dead_beef_u128;
    let gp_code = [0x0f, 0x38, 0xcb, 0x0f]; // sha256rnds2 xmm1, [edi], <xmm0>
    let (stop, st) = run32(&mut f, &mut mem, &gp_code, &|s| {
        s.gpr[RDI] = u64::from(MEM + 4);
        s.xmm[1] = sentinel;
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Protection,
            rip: EIP,
        }
    );
    assert_eq!(st.xmm[1], sentinel);
}
