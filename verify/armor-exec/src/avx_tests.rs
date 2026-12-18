//! Comprehensive execution tests and benchmark for AVX / AVX2 / FMA3 / F16C /
//! BMI1 / BMI2 on NEON (`Options.avx`), tested on BOTH `MODERN` and `BASELINE`.

use super::*;
use armor_core::Features;
use armor_core::state::Reason;

const RDX: usize = 2;
const RDI: usize = 7;

fn avx_opts(features: Features) -> Options {
    Options {
        avx: true,
        features,
        ..Options::default()
    }
}

pub(super) fn run_avx(f: &mut Armor, c: &Case, ymm_hi_in: [u128; 16]) -> (Stop, State, [u128; 16]) {
    run_avx_inner(f, c, ymm_hi_in, true, false)
}

/// [`run_avx`] from all-zero YMM halves marked `ymm_clean`, as after a
/// `vzeroupper` exit.
fn run_avx_clean(f: &mut Armor, c: &Case) -> (Stop, State, [u128; 16]) {
    run_avx_inner(f, c, [0; 16], true, true)
}

fn run_avx_cached(f: &mut Armor, c: &Case, ymm_hi_in: [u128; 16]) -> (Stop, State, [u128; 16]) {
    run_avx_inner(f, c, ymm_hi_in, false, false)
}

fn run_avx_inner(
    f: &mut Armor,
    c: &Case,
    ymm_hi_in: [u128; 16],
    invalidate: bool,
    clean: bool,
) -> (Stop, State, [u128; 16]) {
    let mem = ensure(&mut f.mem, c.mem_base, c.mem.len()).unwrap();
    if invalidate {
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
    }
    let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
    let code = ensure(&mut f.code, c.code_base, c.code.len().max(1)).unwrap();
    if invalidate {
        code.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
    }
    let t = f.thread.as_mut().unwrap();
    let st: &mut CpuState = &mut t.state;
    st.gpr = c.gpr;
    st.rip = c.code_base;
    st.fuel = FUEL;
    st.mxcsr = c.mxcsr;
    st.xmm = c.xmm;
    st.ymm_hi = ymm_hi_in;
    st.ymm_dirty();
    if clean {
        st.ymm_clean = 1;
    }
    st.reset_x87();
    st.seg_base = [0, c.mem_base];
    load_flags(st, c.rflags);
    let end = c.code_base + c.code.len() as u64;
    if invalidate {
        f.cache.invalidate(None, c.code_base, end + 16);
    }
    let (jit_lo, jit_hi) = f.cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: f.cache.glue().trap,
        index: f.cache.index(),
        mem_lo,
        mem_hi,
        smc: &*f.cache,
    });
    let fetch = slice_fetch(c.code_base, &c.code);
    let stop = f.cache.run(t, &fetch, Some(end));
    drop(_armed);
    let st: &CpuState = &t.state;
    let state = State {
        gpr: st.gpr,
        rflags: store_flags(st),
        xmm: st.xmm,
        mxcsr: st.mxcsr,
        mem: f
            .mem
            .as_ref()
            .map_or_else(Vec::new, |m| m.bytes()[..c.mem.len()].to_vec()),
    };
    (stop, state, st.ymm_hi)
}

fn pack_u32(v: [u32; 4]) -> u128 {
    let mut b = [0u8; 16];
    for (i, x) in v.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    }
    u128::from_le_bytes(b)
}

fn unpack_u32(v: u128) -> [u32; 4] {
    let b = v.to_le_bytes();
    core::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
}

fn pack_f32(v: [f32; 4]) -> u128 {
    pack_u32(v.map(f32::to_bits))
}

fn unpack_f32(v: u128) -> [f32; 4] {
    unpack_u32(v).map(f32::from_bits)
}

fn pack_u64(v: [u64; 2]) -> u128 {
    (v[0] as u128) | ((v[1] as u128) << 64)
}

fn unpack_u64(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

fn pack_f64(v: [f64; 2]) -> u128 {
    pack_u64(v.map(f64::to_bits))
}

fn unpack_f64(v: u128) -> [f64; 2] {
    unpack_u64(v).map(f64::from_bits)
}

fn pack_u16(v: [u16; 8]) -> u128 {
    let mut b = [0u8; 16];
    for (i, x) in v.iter().enumerate() {
        b[2 * i..2 * i + 2].copy_from_slice(&x.to_le_bytes());
    }
    u128::from_le_bytes(b)
}

fn unpack_u16(v: u128) -> [u16; 8] {
    let b = v.to_le_bytes();
    core::array::from_fn(|i| u16::from_le_bytes(b[2 * i..2 * i + 2].try_into().unwrap()))
}

fn ref_pext(src: u64, mask: u64, bits: u32) -> u64 {
    let mut dst = 0u64;
    let mut k = 0u32;
    for b in 0..bits {
        if (mask >> b) & 1 != 0 {
            if (src >> b) & 1 != 0 {
                dst |= 1u64 << k;
            }
            k += 1;
        }
    }
    dst
}

fn ref_pdep(src: u64, mask: u64, bits: u32) -> u64 {
    let mut dst = 0u64;
    let mut k = 0u32;
    for b in 0..bits {
        if (mask >> b) & 1 != 0 {
            if (src >> k) & 1 != 0 {
                dst |= 1u64 << b;
            }
            k += 1;
        }
    }
    dst
}

/// Exact IEEE-754 binary16 -> binary32 reference (ignoring DAZ/FTZ).
fn ref_f16_to_f32(h: u16) -> u32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            // QNaN: set quiet bit (bit 22) and preserve payload.
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    }
}

/// Exact IEEE-754 binary32 -> binary16 reference (rounding mode: 0=RNE, 1=RD, 2=RU, 3=RZ).
fn ref_f32_to_f16(bits: u32, rmode: u8) -> u16 {
    let sign = ((bits >> 31) as u16) << 15;
    let neg = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 255 {
        return if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        };
    }
    let round_up = |lsb: u32, round_bits: u32, half: u32| -> bool {
        match rmode & 3 {
            0 => round_bits > half || (round_bits == half && (lsb & 1) != 0),
            1 => neg && round_bits != 0,
            2 => !neg && round_bits != 0,
            _ => false,
        }
    };
    let unb = exp - 127;
    if exp == 0 && frac == 0 {
        return sign;
    }
    if unb > 15 {
        // Overflow
        let to_inf = match rmode & 3 {
            0 => true,
            1 => neg,
            2 => !neg,
            _ => false,
        };
        return sign | if to_inf { 0x7c00 } else { 0x7bff };
    }
    if unb >= -14 {
        let mut h_exp = (unb + 15) as u32;
        let mut h_frac = frac >> 13;
        let rem = frac & 0x1fff;
        if round_up(h_frac, rem, 0x1000) {
            h_frac += 1;
            if h_frac == 0x400 {
                h_frac = 0;
                h_exp += 1;
                if h_exp >= 31 {
                    let to_inf = match rmode & 3 {
                        0 => true,
                        1 => neg,
                        2 => !neg,
                        _ => false,
                    };
                    return sign | if to_inf { 0x7c00 } else { 0x7bff };
                }
            }
        }
        return sign | ((h_exp as u16) << 10) | (h_frac as u16);
    }
    // Subnormal or underflow
    let mant = if exp == 0 { frac } else { frac | 0x80_0000 };
    let shift = (-14 - unb + 13) as u32;
    if shift >= 32 {
        let inc = round_up(0, if mant != 0 { 1 } else { 0 }, 2);
        return sign | u16::from(inc);
    }
    let mut h_frac = mant >> shift;
    let rem_mask = (1u32 << shift) - 1;
    let rem = mant & rem_mask;
    let half = 1u32 << (shift - 1);
    if round_up(h_frac, rem, half) {
        h_frac += 1;
    }
    sign | (h_frac as u16)
}

#[test]
fn avx_gating_cpuid_and_xgetbv() {
    // 1. Default (`avx: false`): VEX/BMI reject with Unsupported, CPUID/XGETBV stay Phase 2.
    {
        let (_g, mut f) = armor();
        let (stop, _) = run_stop(&mut f, &case(&[0xc5, 0xf4, 0x58, 0xc2])); // vaddps ymm0,ymm1,ymm2
        assert!(matches!(
            stop,
            Stop::Translate {
                error: armor_core::Error::Unsupported { .. },
                ..
            }
        ));
        let mut c = case(&[0x0f, 0xa2]); // cpuid
        c.gpr[RAX] = 1;
        let s = f.run(&c).unwrap();
        assert_eq!(s.gpr[RCX] & (1 << 28), 0, "Phase 2 CPUID must hide AVX");
        let mut x = case(&[0x0f, 0x01, 0xd0]); // xgetbv
        x.gpr[RCX] = 0;
        let sx = f.run(&x).unwrap();
        assert_eq!(sx.gpr[RAX], 3, "Phase 2 XCR0 must stay 3");
    }
    // 2. `avx: true`: CPUID advertises AVX/FMA/F16C/AVX2/BMI1/BMI2, XGETBV returns XCR0 = 7.
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));
        let mut c1 = case(&[0x0f, 0xa2]);
        c1.gpr[RAX] = 1;
        let (stop, s1, _) = run_avx(&mut f, &c1, [0; 16]);
        assert_eq!(stop, Stop::Done);
        let ecx1 = s1.gpr[RCX] as u32;
        assert_ne!(ecx1 & (1 << 12), 0, "FMA");
        assert_ne!(ecx1 & (1 << 27), 0, "OSXSAVE");
        assert_ne!(ecx1 & (1 << 28), 0, "AVX");
        assert_ne!(ecx1 & (1 << 29), 0, "F16C");

        let mut c7 = case(&[0x0f, 0xa2]);
        c7.gpr[RAX] = 7;
        c7.gpr[RCX] = 0;
        let (stop, s7, _) = run_avx(&mut f, &c7, [0; 16]);
        assert_eq!(stop, Stop::Done);
        let ebx7 = s7.gpr[RBX] as u32;
        assert_ne!(ebx7 & (1 << 3), 0, "BMI1");
        assert_ne!(ebx7 & (1 << 5), 0, "AVX2");
        assert_ne!(ebx7 & (1 << 8), 0, "BMI2");
        assert_ne!(ebx7 & (1 << 19), 0, "ADX");

        let mut x = case(&[0x0f, 0x01, 0xd0]);
        x.gpr[RCX] = 0;
        let (stop, sx, _) = run_avx(&mut f, &x, [0; 16]);
        assert_eq!(stop, Stop::Done);
        assert_eq!((sx.gpr[RAX], sx.gpr[RDX]), (7, 0));
    }
}

#[test]
fn bmi1_and_bmi2_exact_semantics_and_flags() {
    const ANDN32: &[u8] = &[0xc4, 0xe2, 0x60, 0xf2, 0xc1];
    const ANDN64: &[u8] = &[0xc4, 0xe2, 0xe0, 0xf2, 0xc1];
    const BEXTR32: &[u8] = &[0xc4, 0xe2, 0x70, 0xf7, 0xc3];
    const BEXTR64: &[u8] = &[0xc4, 0xe2, 0xf0, 0xf7, 0xc3];
    const BLSI32: &[u8] = &[0xc4, 0xe2, 0x78, 0xf3, 0xdb];
    const BLSI64: &[u8] = &[0xc4, 0xe2, 0xf8, 0xf3, 0xdb];
    const BLSMSK32: &[u8] = &[0xc4, 0xe2, 0x78, 0xf3, 0xd3];
    const BLSMSK64: &[u8] = &[0xc4, 0xe2, 0xf8, 0xf3, 0xd3];
    const BLSR32: &[u8] = &[0xc4, 0xe2, 0x78, 0xf3, 0xcb];
    const BLSR64: &[u8] = &[0xc4, 0xe2, 0xf8, 0xf3, 0xcb];
    const TZCNT32: &[u8] = &[0xf3, 0x0f, 0xbc, 0xc3];
    const TZCNT64: &[u8] = &[0xf3, 0x48, 0x0f, 0xbc, 0xc3];
    const BZHI32: &[u8] = &[0xc4, 0xe2, 0x70, 0xf5, 0xc3];
    const BZHI64: &[u8] = &[0xc4, 0xe2, 0xf0, 0xf5, 0xc3];
    const MULX32: &[u8] = &[0xc4, 0xe2, 0x63, 0xf6, 0xc1];
    const MULX64: &[u8] = &[0xc4, 0xe2, 0xe3, 0xf6, 0xc1];
    const MULX64_ALIAS: &[u8] = &[0xc4, 0xe2, 0xfb, 0xf6, 0xc1];
    const RORX32_7: &[u8] = &[0xc4, 0xe3, 0x7b, 0xf0, 0xc3, 0x07];
    const RORX64_13: &[u8] = &[0xc4, 0xe3, 0xfb, 0xf0, 0xc3, 0x0d];
    const RORX32_0: &[u8] = &[0xc4, 0xe3, 0x7b, 0xf0, 0xc3, 0x00];
    const SHLX32: &[u8] = &[0xc4, 0xe2, 0x71, 0xf7, 0xc3];
    const SHLX64: &[u8] = &[0xc4, 0xe2, 0xf1, 0xf7, 0xc3];
    const SHRX32: &[u8] = &[0xc4, 0xe2, 0x73, 0xf7, 0xc3];
    const SHRX64: &[u8] = &[0xc4, 0xe2, 0xf3, 0xf7, 0xc3];
    const SARX32: &[u8] = &[0xc4, 0xe2, 0x72, 0xf7, 0xc3];
    const SARX64: &[u8] = &[0xc4, 0xe2, 0xf2, 0xf7, 0xc3];
    const PDEP32: &[u8] = &[0xc4, 0xe2, 0x63, 0xf5, 0xc1];
    const PDEP64: &[u8] = &[0xc4, 0xe2, 0xe3, 0xf5, 0xc1];
    const PEXT32: &[u8] = &[0xc4, 0xe2, 0x62, 0xf5, 0xc1];
    const PEXT64: &[u8] = &[0xc4, 0xe2, 0xe2, 0xf5, 0xc1];

    const CF: u64 = 1;
    const ZF: u64 = 1 << 6;
    const SF: u64 = 1 << 7;
    const OF: u64 = 1 << 11;
    const FLAG_MASK: u64 = CF | ZF | SF | OF;

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));

        // ANDN 32 & 64: eax = !ebx & ecx; SF/ZF set, CF=OF=0
        let mut c = case(ANDN32);
        c.gpr[RAX] = u64::MAX;
        c.gpr[RBX] = 0x0f0f_0f0f;
        c.gpr[RCX] = 0x80ff_1234;
        c.rflags = 2 | CF | OF;
        let (st, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(st, Stop::Done);
        assert_eq!(s.gpr[RAX], (!0x0f0f_0f0fu32 & 0x80ff_1234u32) as u64);
        assert_eq!(s.rflags & FLAG_MASK, SF);

        let mut c = case(ANDN64);
        c.gpr[RBX] = u64::MAX;
        c.gpr[RCX] = 0x1234_5678_9abc_def0;
        c.rflags = 2 | CF | OF | SF;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.gpr[RAX], 0);
        assert_eq!(s.rflags & FLAG_MASK, ZF);

        // BEXTR 32 & 64: edge start/len combinations
        for &(src, start, len, expect32) in &[
            (0xdead_beefu64, 8u64, 16u64, 0xadbeu64),
            (0xdead_beef, 0, 0, 0),
            (0xdead_beef, 0, 32, 0xdead_beef),
            (0xdead_beef, 0, 255, 0xdead_beef),
            (0xdead_beef, 24, 16, 0xde),
            (0xdead_beef, 31, 1, 1),
            (0xdead_beef, 32, 8, 0),
            (0xdead_beef, 255, 255, 0),
        ] {
            let mut c = case(BEXTR32);
            c.gpr[RAX] = u64::MAX;
            c.gpr[RBX] = src;
            c.gpr[RCX] = start | (len << 8);
            c.rflags = 2 | CF | OF;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], expect32, "bextr32({src:#x}, {start}, {len})");
            assert_eq!(
                s.rflags & (CF | ZF | OF),
                if expect32 == 0 { ZF } else { 0 }
            );
        }
        let mut c = case(BEXTR64);
        c.gpr[RBX] = 0xfedc_ba98_7654_3210;
        c.gpr[RCX] = 40 | (20 << 8);
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(
            s.gpr[RAX],
            (0xfedc_ba98_7654_3210u64 >> 40) & ((1 << 20) - 1)
        );

        // BLSI / BLSMSK / BLSR 32 & 64
        for &src in &[0u64, 1, 6, 0x8000_0000, u32::MAX as u64] {
            let s32 = src as u32;
            // BLSI32
            let mut c = case(BLSI32);
            c.gpr[RAX] = u64::MAX;
            c.gpr[RBX] = src;
            c.rflags = 2 | OF;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            let want = s32.isolate_lowest_one();
            assert_eq!(s.gpr[RAX], want as u64);
            let want_fl = (if s32 != 0 { CF } else { 0 })
                | (if want == 0 { ZF } else { 0 })
                | (if (want as i32) < 0 { SF } else { 0 });
            assert_eq!(s.rflags & FLAG_MASK, want_fl, "blsi32({src:#x})");

            // BLSMSK32
            let mut c = case(BLSMSK32);
            c.gpr[RBX] = src;
            c.rflags = 2 | OF | ZF;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            let want = s32.wrapping_sub(1) ^ s32;
            assert_eq!(s.gpr[RAX], want as u64);
            let want_fl =
                (if s32 == 0 { CF } else { 0 }) | (if (want as i32) < 0 { SF } else { 0 });
            assert_eq!(s.rflags & FLAG_MASK, want_fl, "blsmsk32({src:#x})");

            // BLSR32
            let mut c = case(BLSR32);
            c.gpr[RBX] = src;
            c.rflags = 2 | OF;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            let want = s32.wrapping_sub(1) & s32;
            assert_eq!(s.gpr[RAX], want as u64);
            let want_fl = (if s32 == 0 { CF } else { 0 })
                | (if want == 0 { ZF } else { 0 })
                | (if (want as i32) < 0 { SF } else { 0 });
            assert_eq!(s.rflags & FLAG_MASK, want_fl, "blsr32({src:#x})");
        }
        // 64-bit BLSI / BLSMSK / BLSR
        for &src in &[0u64, 1, 0x8000_0000_0000_0000, 0x1234_0000_0000_0000] {
            let mut c = case(BLSI64);
            c.gpr[RBX] = src;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], src.isolate_lowest_one());
            let mut c = case(BLSMSK64);
            c.gpr[RBX] = src;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], src.wrapping_sub(1) ^ src);
            let mut c = case(BLSR64);
            c.gpr[RBX] = src;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], src.wrapping_sub(1) & src);
        }

        // TZCNT 32 & 64
        for &(code, val, want, cf, zf) in &[
            (TZCNT32, 0u64, 32u64, true, false),
            (TZCNT32, 1, 0, false, true),
            (TZCNT32, 0x8000_0000, 31, false, false),
            (TZCNT64, 0, 64, true, false),
            (TZCNT64, 1 << 45, 45, false, false),
        ] {
            let mut c = case(code);
            c.gpr[RBX] = val;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], want);
            assert_eq!(s.rflags & CF != 0, cf);
            assert_eq!(s.rflags & ZF != 0, zf);
        }

        // BZHI 32 & 64 (incl. saturation AND idx = 0x100 wrapping low byte to 0!)
        for &(idx, want, cf) in &[
            (0u64, 0u64, false),
            (1, 1, false),
            (31, 0x7fff_ffff, false),
            (32, 0xffff_ffff, true),
            (255, 0xffff_ffff, true),
            (0x100, 0, false),          // only low byte [7:0] = 0!
            (0x120, 0xffff_ffff, true), // low byte = 32!
        ] {
            let mut c = case(BZHI32);
            c.gpr[RAX] = u64::MAX;
            c.gpr[RBX] = 0xffff_ffff_ffff_ffff;
            c.gpr[RCX] = idx;
            c.rflags = 2 | OF;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], want, "bzhi32 idx={idx:#x}");
            let want_fl = (if cf { CF } else { 0 })
                | (if want == 0 { ZF } else { 0 })
                | (if (want as i32) < 0 { SF } else { 0 });
            assert_eq!(s.rflags & FLAG_MASK, want_fl, "bzhi32 flags idx={idx:#x}");
        }
        let mut c = case(BZHI64);
        c.gpr[RBX] = u64::MAX;
        c.gpr[RCX] = 64;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.gpr[RAX], u64::MAX);
        assert_eq!(s.rflags & FLAG_MASK, CF | SF);

        // MULX 32 & 64 + op0==op1 aliasing + preserves all flags
        let sentinel_flags = 2 | CF | ZF | SF | OF | (1 << 2) | (1 << 4);
        let mut c = case(MULX32);
        c.gpr[RDX] = 0xdead_beef;
        c.gpr[RCX] = 0xcafe_babe;
        c.gpr[RAX] = u64::MAX;
        c.gpr[RBX] = u64::MAX;
        c.rflags = sentinel_flags;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        let p = 0xdead_beefu64 * 0xcafe_babeu64;
        assert_eq!((s.gpr[RAX], s.gpr[RBX]), (p >> 32, p & 0xffff_ffff));
        assert_eq!(s.rflags & 0x8d5, sentinel_flags & 0x8d5, "mulx32 flags");

        let mut c = case(MULX64);
        c.gpr[RDX] = 0xfedc_ba98_7654_3211;
        c.gpr[RCX] = 0x1122_3344_5566_7789;
        c.rflags = sentinel_flags;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        let p128 = (c.gpr[RDX] as u128) * (c.gpr[RCX] as u128);
        assert_eq!((s.gpr[RAX], s.gpr[RBX]), ((p128 >> 64) as u64, p128 as u64));
        assert_eq!(s.rflags & 0x8d5, sentinel_flags & 0x8d5, "mulx64 flags");

        let mut c = case(MULX64_ALIAS);
        c.gpr[RDX] = 0xfedc_ba98_7654_3211;
        c.gpr[RCX] = 0x1122_3344_5566_7789;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.gpr[RAX], (p128 >> 64) as u64, "mulx op0==op1 high wins");

        // RORX / SHLX / SHRX / SARX (preserves all flags)
        let mut c = case(RORX32_7);
        c.gpr[RAX] = u64::MAX;
        c.gpr[RBX] = 0x1234_5678;
        c.rflags = sentinel_flags;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.gpr[RAX], 0x1234_5678u32.rotate_right(7) as u64);
        assert_eq!(s.rflags & 0x8d5, sentinel_flags & 0x8d5);

        let mut c = case(RORX32_0);
        c.gpr[RAX] = u64::MAX;
        c.gpr[RBX] = 0xffff_ffff_1234_5678;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.gpr[RAX], 0x1234_5678);

        let mut c = case(RORX64_13);
        c.gpr[RBX] = 0x0123_4567_89ab_cdef;
        c.rflags = sentinel_flags;
        let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.gpr[RAX], 0x0123_4567_89ab_cdefu64.rotate_right(13));
        assert_eq!(s.rflags & 0x8d5, sentinel_flags & 0x8d5);

        for &cnt in &[0u64, 1, 17, 31, 32, 63, 64, 255] {
            let mut c = case(SHLX32);
            c.gpr[RBX] = 0x8765_4321;
            c.gpr[RCX] = cnt;
            c.rflags = sentinel_flags;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], (0x8765_4321u32 << (cnt & 31)) as u64);
            assert_eq!(s.rflags & 0x8d5, sentinel_flags & 0x8d5);

            let mut c = case(SHRX32);
            c.gpr[RBX] = 0x8765_4321;
            c.gpr[RCX] = cnt;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], (0x8765_4321u32 >> (cnt & 31)) as u64);

            let mut c = case(SARX32);
            c.gpr[RBX] = 0x8765_4321;
            c.gpr[RCX] = cnt;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(
                s.gpr[RAX],
                ((0x8765_4321u32 as i32) >> (cnt & 31)) as u32 as u64
            );

            let mut c = case(SHLX64);
            c.gpr[RBX] = 0x8765_4321_fedc_ba98;
            c.gpr[RCX] = cnt;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], 0x8765_4321_fedc_ba98u64 << (cnt & 63));

            let mut c = case(SHRX64);
            c.gpr[RBX] = 0x8765_4321_fedc_ba98;
            c.gpr[RCX] = cnt;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(s.gpr[RAX], 0x8765_4321_fedc_ba98u64 >> (cnt & 63));

            let mut c = case(SARX64);
            c.gpr[RBX] = 0x8765_4321_fedc_ba98;
            c.gpr[RCX] = cnt;
            let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(
                s.gpr[RAX],
                ((0x8765_4321_fedc_ba98u64 as i64) >> (cnt & 63)) as u64
            );
        }

        // PDEP & PEXT (edge masks + 64 randomized deterministic vectors)
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut pairs: Vec<(u64, u64)> = vec![
            (0, 0),
            (u64::MAX, 0),
            (0, u64::MAX),
            (u64::MAX, u64::MAX),
            (0x0123_4567_89ab_cdef, 0x5555_5555_5555_5555),
            (0x0123_4567_89ab_cdef, 0xaaaa_aaaa_aaaa_aaaa),
            (0x0123_4567_89ab_cdef, 1),
            (0x0123_4567_89ab_cdef, 1 << 63),
            (0x0123_4567_89ab_cdef, 1 | (1 << 31) | (1 << 63)),
        ];
        for _ in 0..64 {
            pairs.push((next(), next()));
        }
        for (src, mask) in pairs {
            for &(code, bits, is_dep) in &[
                (PDEP32, 32u32, true),
                (PEXT32, 32, false),
                (PDEP64, 64, true),
                (PEXT64, 64, false),
            ] {
                let mut c = case(code);
                c.gpr[RAX] = u64::MAX;
                c.gpr[RBX] = src;
                c.gpr[RCX] = mask;
                c.rflags = sentinel_flags;
                let (_, s, _) = run_avx(&mut f, &c, [0; 16]);
                let want = if is_dep {
                    ref_pdep(src, mask, bits)
                } else {
                    ref_pext(src, mask, bits)
                };
                assert_eq!(
                    s.gpr[RAX], want,
                    "pdep={is_dep} w={bits} src={src:#x} mask={mask:#x}"
                );
                assert_eq!(s.rflags & 0x8d5, sentinel_flags & 0x8d5);
            }
        }
    }
}

#[test]
fn vex_legacy_interop_and_state_control() {
    const VZEROUPPER: &[u8] = &[0xc5, 0xf8, 0x77];
    const VZEROALL: &[u8] = &[0xc5, 0xfc, 0x77];
    const VADDPS_128: &[u8] = &[0xc5, 0xf0, 0x58, 0xc2];
    const VLDMXCSR: &[u8] = &[0xc5, 0xf8, 0xae, 0x13];
    const VSTMXCSR: &[u8] = &[0xc5, 0xf8, 0xae, 0x1b];
    // Legacy SSE `addps xmm0, xmm1` (`0f 58 c1`)
    const LEGACY_ADDPS: &[u8] = &[0x0f, 0x58, 0xc1];

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));
        let mut hi_in = [0u128; 16];
        for (k, slot) in hi_in.iter_mut().enumerate() {
            *slot = 0xaaaa_0000_0000_0000_bbbb_0000_0000_0000 | (k as u128);
        }

        // 1. 128-bit VEX write to xmm0 MUST zero ymm_hi[0] and leave ymm_hi[1..16] intact.
        let mut c = case(VADDPS_128);
        c.xmm[1] = pack_f32([1.0, 2.0, 3.0, 4.0]);
        c.xmm[2] = pack_f32([10.0, 20.0, 30.0, 40.0]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(unpack_f32(s.xmm[0]), [11.0, 22.0, 33.0, 44.0]);
        assert_eq!(hi[0], 0, "128-bit VEX must zero ymm_hi[0]");
        assert_eq!(&hi[1..], &hi_in[1..], "other ymm_hi must be untouched");

        // 2. Legacy SSE write to xmm0 MUST preserve ymm_hi[0] untouched!
        let mut c = case(LEGACY_ADDPS);
        c.xmm[0] = pack_f32([1.0, 2.0, 3.0, 4.0]);
        c.xmm[1] = pack_f32([5.0, 6.0, 7.0, 8.0]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(unpack_f32(s.xmm[0]), [6.0, 8.0, 10.0, 12.0]);
        assert_eq!(hi, hi_in, "legacy SSE must preserve all ymm_hi");

        // 3. vzeroupper zeros all ymm_hi[0..16], keeps xmm[0..16].
        let mut c = case(VZEROUPPER);
        for k in 0..16 {
            c.xmm[k] = 0x1111_2222_3333_4444_5555_6666_7777_8800 | (k as u128);
        }
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(s.xmm, c.xmm);
        assert_eq!(hi, [0; 16]);

        // 4. vzeroall zeros xmm[0..16] AND ymm_hi[0..16].
        let mut c = case(VZEROALL);
        for k in 0..16 {
            c.xmm[k] = 0xdead_beef_cafe_babe_0000 + (k as u128);
        }
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(s.xmm, [0; 16]);
        assert_eq!(hi, [0; 16]);

        // 5. vldmxcsr / vstmxcsr + #GP on reserved bits.
        let mut code = Vec::new();
        code.extend_from_slice(VLDMXCSR);
        code.extend_from_slice(VSTMXCSR);
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x40;
        c.mem[0x40..0x44].copy_from_slice(&0x5f80u32.to_le_bytes()); // RC = down
        let (st, s, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(st, Stop::Done);
        assert_eq!(s.mxcsr, 0x5f80);
        assert_eq!(
            u32::from_le_bytes(s.mem[0x40..0x44].try_into().unwrap()),
            0x5f80
        );

        let mut c = case(VLDMXCSR);
        c.gpr[RBX] = MEM_BASE + 0x40;
        c.mem[0x40..0x44].copy_from_slice(&0x0001_1f80u32.to_le_bytes());
        let (st, _, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::Protection,
                rip: CODE_BASE
            }
        );
    }
}

#[test]
fn avx_all_32_vcmp_predicates_exact_masks_and_ie() {
    fn ref_pred(pred: u8, a: f64, b: f64) -> (bool, bool) {
        let a_nan = a.is_nan();
        let b_nan = b.is_nan();
        let unord = a_nan || b_nan;
        let a_snan = a_nan && ((a.to_bits() & (1u64 << 51)) == 0);
        let b_snan = b_nan && ((b.to_bits() & (1u64 << 51)) == 0);
        let any_snan = a_snan || b_snan;
        let signaling = matches!(
            pred & 31,
            1 | 2 | 5 | 6 | 9 | 10 | 13 | 14 | 16 | 19 | 20 | 23 | 24 | 27 | 28 | 31
        );
        let ie = any_snan || (signaling && unord);
        let res = match pred & 31 {
            0 | 16 => !unord && a == b,  // EQ_OQ / EQ_OS
            1 | 17 => !unord && a < b,   // LT_OS / LT_OQ
            2 | 18 => !unord && a <= b,  // LE_OS / LE_OQ
            3 | 19 => unord,             // UNORD_Q / UNORD_S
            4 | 20 => unord || a != b,   // NEQ_UQ / NEQ_US
            5 | 21 => unord || a >= b,   // NLT_US / NLT_UQ
            6 | 22 => unord || a > b,    // NLE_US / NLE_UQ
            7 | 23 => !unord,            // ORD_Q / ORD_S
            8 | 24 => unord || a == b,   // EQ_UQ / EQ_US
            9 | 25 => unord || a < b,    // NGE_US / NGE_UQ
            10 | 26 => unord || a <= b,  // NGT_US / NGT_UQ
            11 | 27 => false,            // FALSE_OQ / FALSE_OS
            12 | 28 => !unord && a != b, // NEQ_OQ / NEQ_OS
            13 | 29 => !unord && a >= b, // GE_OS / GE_OQ
            14 | 30 => !unord && a > b,  // GT_OS / GT_OQ
            _ => true,                   // TRUE_UQ / TRUE_US
        };
        (res, ie)
    }

    let qnan_d = f64::from_bits(0x7ff8_0000_0000_0001);
    let snan_d = f64::from_bits(0x7ff0_0000_0000_0001);
    let qnan_s = f32::from_bits(0x7fc0_0001);
    let snan_s = f32::from_bits(0x7f80_0001);

    let pairs_d: &[(f64, f64)] = &[
        (1.0, 2.0),
        (2.0, 1.0),
        (-0.0, 0.0),
        (1.0, qnan_d),
        (qnan_d, 1.0),
        (1.0, snan_d),
        (snan_d, 1.0),
        (qnan_d, qnan_d),
    ];

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));
        for pred in 0..32u8 {
            // 1. Scalar vcmpsd: also check upper lane preservation + ymm_hi zeroing!
            for &(a, b) in pairs_d {
                let code = [0xc5, 0xf3, 0xc2, 0xc2, pred]; // vcmpsd $pred, xmm2, xmm1, xmm0
                let mut c = case(&code);
                c.xmm[1] = pack_u64([a.to_bits(), 0xdead_beef_cafe_babe]);
                c.xmm[2] = pack_u64([b.to_bits(), snan_d.to_bits()]); // upper SNaN must NOT signal!
                let (st, s, hi) = run_avx(&mut f, &c, [0x99; 16]);
                assert_eq!(st, Stop::Done);
                let (want_res, want_ie) = ref_pred(pred, a, b);
                let got = unpack_u64(s.xmm[0]);
                assert_eq!(
                    got[0],
                    if want_res { u64::MAX } else { 0 },
                    "vcmpsd pred={pred} ({a:?}, {b:?}) ({features:?})"
                );
                assert_eq!(
                    got[1],
                    0xdead_beef_cafe_babe,
                    "vcmpsd upper lane pred={pred} code={code:02x?} xmm1={:#034x} xmm2={:#034x} \
                     mxcsr={:#x} requested={features:?} host={:?} effective={:?} got={:#018x} \
                     fresh AArch64 translation={:02x?}",
                    c.xmm[1],
                    c.xmm[2],
                    c.mxcsr,
                    MacHost::new().features(),
                    f.cache().config().opts.features,
                    got[1],
                    armor_core::translate(&code, c.code_base, &f.cache().config().opts)
                        .map(|translated| translated.code)
                );
                assert_eq!(hi[0], 0, "vcmpsd ymm_hi zero pred={pred}");
                assert_eq!(
                    (s.mxcsr & 1) != 0,
                    want_ie,
                    "vcmpsd IE pred={pred} ({a:?}, {b:?}) mxcsr={:#x} ({features:?})",
                    s.mxcsr
                );
            }

            // 2. Packed 256-bit vcmppd (4 lanes simultaneously: <, >, ==, QNaN)
            let code = [0xc5, 0xf5, 0xc2, 0xc2, pred]; // vcmppd $pred, ymm2, ymm1, ymm0
            let mut c = case(&code);
            let a_lo = [1.0, 2.0];
            let a_hi = [-0.0, qnan_d];
            let b_lo = [2.0, 1.0];
            let b_hi = [0.0, 1.0];
            c.xmm[1] = pack_f64(a_lo);
            c.xmm[2] = pack_f64(b_lo);
            let mut hi_in = [0u128; 16];
            hi_in[1] = pack_f64(a_hi);
            hi_in[2] = pack_f64(b_hi);
            let (st, s, hi) = run_avx(&mut f, &c, hi_in);
            assert_eq!(st, Stop::Done);
            let mut any_ie = false;
            for (k, (&a, &b)) in a_lo.iter().zip(b_lo.iter()).enumerate() {
                let (w, ie) = ref_pred(pred, a, b);
                any_ie |= ie;
                assert_eq!(unpack_u64(s.xmm[0])[k], if w { u64::MAX } else { 0 });
            }
            for (k, (&a, &b)) in a_hi.iter().zip(b_hi.iter()).enumerate() {
                let (w, ie) = ref_pred(pred, a, b);
                any_ie |= ie;
                assert_eq!(unpack_u64(hi[0])[k], if w { u64::MAX } else { 0 });
            }
            assert_eq!(
                (s.mxcsr & 1) != 0,
                any_ie,
                "vcmppd256 IE pred={pred} ({features:?})"
            );

            // 3. Packed 256-bit vcmpps with SNaN in hi half
            let code = [0xc5, 0xf4, 0xc2, 0xc2, pred]; // vcmpps $pred, ymm2, ymm1, ymm0
            let mut c = case(&code);
            c.xmm[1] = pack_f32([1.0, 2.0, 3.0, qnan_s]);
            c.xmm[2] = pack_f32([2.0, 1.0, 3.0, 1.0]);
            hi_in[1] = pack_f32([1.0, -0.0, snan_s, 4.0]);
            hi_in[2] = pack_f32([1.0, 0.0, 2.0, 5.0]);
            let (st, s, hi) = run_avx(&mut f, &c, hi_in);
            assert_eq!(st, Stop::Done);
            assert!(
                (s.mxcsr & 1) != 0,
                "vcmpps256 SNaN always raises IE pred={pred}"
            );
            let (w_snan, _) = ref_pred(pred, snan_d, 2.0);
            assert_eq!(
                unpack_u32(hi[0])[2],
                if w_snan { u32::MAX } else { 0 },
                "vcmpps256 SNaN lane pred={pred}"
            );
        }
    }
}

#[test]
fn fma3_single_rounding_all_54_mnemonics_and_xm() {
    // 1. Single-rounding proof (double-rounding yields 0.0; fused yields exact 2^-104 / 2^-46!)
    let a64 = f64::from_bits(0x3ff0_0000_0000_0001); // 1.0 + 2^-52
    let b64 = f64::from_bits(0x3ff0_0000_0000_0001);
    let c64 = f64::from_bits(0xbff0_0000_0000_0002); // -(1.0 + 2^-51)
    assert_eq!((a64 * b64) + c64, 0.0, "non-fused must round to 0.0");
    let exact_fma64 = a64.mul_add(b64, c64);
    assert_eq!(exact_fma64.to_bits(), 0x3970_0000_0000_0000); // 2^-104

    let a32 = f32::from_bits(0x3f80_0001); // 1.0 + 2^-23
    let b32 = f32::from_bits(0x3f80_0001);
    let c32 = f32::from_bits(0xbf80_0002); // -(1.0 + 2^-22)
    assert_eq!((a32 * b32) + c32, 0.0, "non-fused f32 must round to 0.0");
    let exact_fma32 = a32.mul_add(b32, c32);
    assert_eq!(exact_fma32.to_bits(), 0x2880_0000); // 2^-46

    // All 54 FMA3 mnemonics: (code, kind: 0=madd 1=msub 2=nmadd 3=nmsub 4=maddsub 5=msubadd,
    // order: 0=132 1=213 2=231, is_f64, scalar)
    let table: &[(&[u8], u8, u8, bool, bool)] = &[
        (&[0xc4, 0xe2, 0x75, 0x98, 0xc2], 0, 0, false, false), // vfmadd132ps
        (&[0xc4, 0xe2, 0xf5, 0x98, 0xc2], 0, 0, true, false),  // vfmadd132pd
        (&[0xc4, 0xe2, 0x71, 0x99, 0xc2], 0, 0, false, true),  // vfmadd132ss
        (&[0xc4, 0xe2, 0xf1, 0x99, 0xc2], 0, 0, true, true),   // vfmadd132sd
        (&[0xc4, 0xe2, 0x75, 0xa8, 0xc2], 0, 1, false, false), // vfmadd213ps
        (&[0xc4, 0xe2, 0xf5, 0xa8, 0xc2], 0, 1, true, false),  // vfmadd213pd
        (&[0xc4, 0xe2, 0x71, 0xa9, 0xc2], 0, 1, false, true),  // vfmadd213ss
        (&[0xc4, 0xe2, 0xf1, 0xa9, 0xc2], 0, 1, true, true),   // vfmadd213sd
        (&[0xc4, 0xe2, 0x75, 0xb8, 0xc2], 0, 2, false, false), // vfmadd231ps
        (&[0xc4, 0xe2, 0xf5, 0xb8, 0xc2], 0, 2, true, false),  // vfmadd231pd
        (&[0xc4, 0xe2, 0x71, 0xb9, 0xc2], 0, 2, false, true),  // vfmadd231ss
        (&[0xc4, 0xe2, 0xf1, 0xb9, 0xc2], 0, 2, true, true),   // vfmadd231sd
        (&[0xc4, 0xe2, 0x75, 0x9a, 0xc2], 1, 0, false, false), // vfmsub132ps
        (&[0xc4, 0xe2, 0xf5, 0x9a, 0xc2], 1, 0, true, false),  // vfmsub132pd
        (&[0xc4, 0xe2, 0x71, 0x9b, 0xc2], 1, 0, false, true),  // vfmsub132ss
        (&[0xc4, 0xe2, 0xf1, 0x9b, 0xc2], 1, 0, true, true),   // vfmsub132sd
        (&[0xc4, 0xe2, 0x75, 0xaa, 0xc2], 1, 1, false, false), // vfmsub213ps
        (&[0xc4, 0xe2, 0xf5, 0xaa, 0xc2], 1, 1, true, false),  // vfmsub213pd
        (&[0xc4, 0xe2, 0x71, 0xab, 0xc2], 1, 1, false, true),  // vfmsub213ss
        (&[0xc4, 0xe2, 0xf1, 0xab, 0xc2], 1, 1, true, true),   // vfmsub213sd
        (&[0xc4, 0xe2, 0x75, 0xba, 0xc2], 1, 2, false, false), // vfmsub231ps
        (&[0xc4, 0xe2, 0xf5, 0xba, 0xc2], 1, 2, true, false),  // vfmsub231pd
        (&[0xc4, 0xe2, 0x71, 0xbb, 0xc2], 1, 2, false, true),  // vfmsub231ss
        (&[0xc4, 0xe2, 0xf1, 0xbb, 0xc2], 1, 2, true, true),   // vfmsub231sd
        (&[0xc4, 0xe2, 0x75, 0x9c, 0xc2], 2, 0, false, false), // vfnmadd132ps
        (&[0xc4, 0xe2, 0xf5, 0x9c, 0xc2], 2, 0, true, false),  // vfnmadd132pd
        (&[0xc4, 0xe2, 0x71, 0x9d, 0xc2], 2, 0, false, true),  // vfnmadd132ss
        (&[0xc4, 0xe2, 0xf1, 0x9d, 0xc2], 2, 0, true, true),   // vfnmadd132sd
        (&[0xc4, 0xe2, 0x75, 0xac, 0xc2], 2, 1, false, false), // vfnmadd213ps
        (&[0xc4, 0xe2, 0xf5, 0xac, 0xc2], 2, 1, true, false),  // vfnmadd213pd
        (&[0xc4, 0xe2, 0x71, 0xad, 0xc2], 2, 1, false, true),  // vfnmadd213ss
        (&[0xc4, 0xe2, 0xf1, 0xad, 0xc2], 2, 1, true, true),   // vfnmadd213sd
        (&[0xc4, 0xe2, 0x75, 0xbc, 0xc2], 2, 2, false, false), // vfnmadd231ps
        (&[0xc4, 0xe2, 0xf5, 0xbc, 0xc2], 2, 2, true, false),  // vfnmadd231pd
        (&[0xc4, 0xe2, 0x71, 0xbd, 0xc2], 2, 2, false, true),  // vfnmadd231ss
        (&[0xc4, 0xe2, 0xf1, 0xbd, 0xc2], 2, 2, true, true),   // vfnmadd231sd
        (&[0xc4, 0xe2, 0x75, 0x9e, 0xc2], 3, 0, false, false), // vfnmsub132ps
        (&[0xc4, 0xe2, 0xf5, 0x9e, 0xc2], 3, 0, true, false),  // vfnmsub132pd
        (&[0xc4, 0xe2, 0x71, 0x9f, 0xc2], 3, 0, false, true),  // vfnmsub132ss
        (&[0xc4, 0xe2, 0xf1, 0x9f, 0xc2], 3, 0, true, true),   // vfnmsub132sd
        (&[0xc4, 0xe2, 0x75, 0xae, 0xc2], 3, 1, false, false), // vfnmsub213ps
        (&[0xc4, 0xe2, 0xf5, 0xae, 0xc2], 3, 1, true, false),  // vfnmsub213pd
        (&[0xc4, 0xe2, 0x71, 0xaf, 0xc2], 3, 1, false, true),  // vfnmsub213ss
        (&[0xc4, 0xe2, 0xf1, 0xaf, 0xc2], 3, 1, true, true),   // vfnmsub213sd
        (&[0xc4, 0xe2, 0x75, 0xbe, 0xc2], 3, 2, false, false), // vfnmsub231ps
        (&[0xc4, 0xe2, 0xf5, 0xbe, 0xc2], 3, 2, true, false),  // vfnmsub231pd
        (&[0xc4, 0xe2, 0x71, 0xbf, 0xc2], 3, 2, false, true),  // vfnmsub231ss
        (&[0xc4, 0xe2, 0xf1, 0xbf, 0xc2], 3, 2, true, true),   // vfnmsub231sd
        (&[0xc4, 0xe2, 0x75, 0x96, 0xc2], 4, 0, false, false), // vfmaddsub132ps
        (&[0xc4, 0xe2, 0xf5, 0x96, 0xc2], 4, 0, true, false),  // vfmaddsub132pd
        (&[0xc4, 0xe2, 0x75, 0xa6, 0xc2], 4, 1, false, false), // vfmaddsub213ps
        (&[0xc4, 0xe2, 0xf5, 0xa6, 0xc2], 4, 1, true, false),  // vfmaddsub213pd
        (&[0xc4, 0xe2, 0x75, 0xb6, 0xc2], 4, 2, false, false), // vfmaddsub231ps
        (&[0xc4, 0xe2, 0xf5, 0xb6, 0xc2], 4, 2, true, false),  // vfmaddsub231pd
        (&[0xc4, 0xe2, 0x75, 0x97, 0xc2], 5, 0, false, false), // vfmsubadd132ps
        (&[0xc4, 0xe2, 0xf5, 0x97, 0xc2], 5, 0, true, false),  // vfmsubadd132pd
        (&[0xc4, 0xe2, 0x75, 0xa7, 0xc2], 5, 1, false, false), // vfmsubadd213ps
        (&[0xc4, 0xe2, 0xf5, 0xa7, 0xc2], 5, 1, true, false),  // vfmsubadd213pd
        (&[0xc4, 0xe2, 0x75, 0xb7, 0xc2], 5, 2, false, false), // vfmsubadd231ps
        (&[0xc4, 0xe2, 0xf5, 0xb7, 0xc2], 5, 2, true, false),  // vfmsubadd231pd
    ];

    let eval_f64 = |kind: u8, lane: usize, x: f64, y: f64, z: f64| match kind {
        0 => x.mul_add(y, z),
        1 => x.mul_add(y, -z),
        2 => (-x).mul_add(y, z),
        3 => (-x).mul_add(y, -z),
        4 => {
            if lane & 1 == 0 {
                x.mul_add(y, -z)
            } else {
                x.mul_add(y, z)
            }
        }
        _ => {
            if lane & 1 == 0 {
                x.mul_add(y, z)
            } else {
                x.mul_add(y, -z)
            }
        }
    };
    let eval_f32 = |kind: u8, lane: usize, x: f32, y: f32, z: f32| match kind {
        0 => x.mul_add(y, z),
        1 => x.mul_add(y, -z),
        2 => (-x).mul_add(y, z),
        3 => (-x).mul_add(y, -z),
        4 => {
            if lane & 1 == 0 {
                x.mul_add(y, -z)
            } else {
                x.mul_add(y, z)
            }
        }
        _ => {
            if lane & 1 == 0 {
                x.mul_add(y, z)
            } else {
                x.mul_add(y, -z)
            }
        }
    };

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));
        for &(code, kind, order, is_f64, scalar) in table {
            let mut c = case(code);
            let mut hi_in = [0u128; 16];
            if is_f64 {
                let v0 = [a64, 3.5, -2.25, 7.0];
                let v1 = [b64, -4.0, 5.5, 0.25];
                let v2 = [c64, 1.25, 10.0, -3.0];
                // Place single-rounding triple (a64, b64, c64) into (x, y, z) for every order!
                let (r0, r1, r2) = match order {
                    0 => (v0, v2, v1), // 132: x=r0, y=r2, z=r1
                    1 => (v1, v0, v2), // 213: x=r1, y=r0, z=r2
                    _ => (v2, v0, v1), // 231: x=r1, y=r2, z=r0
                };
                c.xmm[0] = pack_f64([r0[0], r0[1]]);
                c.xmm[1] = pack_f64([r1[0], r1[1]]);
                c.xmm[2] = pack_f64([r2[0], r2[1]]);
                hi_in[0] = pack_f64([r0[2], r0[3]]);
                hi_in[1] = pack_f64([r1[2], r1[3]]);
                hi_in[2] = pack_f64([r2[2], r2[3]]);
                let (st, s, hi) = run_avx(&mut f, &c, hi_in);
                assert_eq!(st, Stop::Done);
                let got_lo = unpack_f64(s.xmm[0]);
                let got_hi = unpack_f64(hi[0]);
                for lane in 0..4 {
                    let (x, y, z) = match order {
                        0 => (r0[lane], r2[lane], r1[lane]),
                        1 => (r1[lane], r0[lane], r2[lane]),
                        _ => (r1[lane], r2[lane], r0[lane]),
                    };
                    let want = if scalar && lane == 1 {
                        r0[1]
                    } else if scalar && lane >= 2 {
                        0.0
                    } else {
                        eval_f64(kind, lane, x, y, z)
                    };
                    let got = if lane < 2 {
                        got_lo[lane]
                    } else {
                        got_hi[lane - 2]
                    };
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "fma64 kind={kind} ord={order} sc={scalar} lane={lane} ({features:?})"
                    );
                }
            } else {
                let v0 = [a32, 3.5, -2.25, 7.0, 1.5, -0.5, 4.0, -8.25];
                let v1 = [b32, -4.0, 5.5, 0.25, 2.0, 3.0, -1.25, 0.5];
                let v2 = [c32, 1.25, 10.0, -3.0, -0.25, 6.0, 2.5, 1.0];
                let (r0, r1, r2) = match order {
                    0 => (v0, v2, v1),
                    1 => (v1, v0, v2),
                    _ => (v2, v0, v1),
                };
                c.xmm[0] = pack_f32([r0[0], r0[1], r0[2], r0[3]]);
                c.xmm[1] = pack_f32([r1[0], r1[1], r1[2], r1[3]]);
                c.xmm[2] = pack_f32([r2[0], r2[1], r2[2], r2[3]]);
                hi_in[0] = pack_f32([r0[4], r0[5], r0[6], r0[7]]);
                hi_in[1] = pack_f32([r1[4], r1[5], r1[6], r1[7]]);
                hi_in[2] = pack_f32([r2[4], r2[5], r2[6], r2[7]]);
                let (st, s, hi) = run_avx(&mut f, &c, hi_in);
                assert_eq!(st, Stop::Done);
                let got_lo = unpack_f32(s.xmm[0]);
                let got_hi = unpack_f32(hi[0]);
                for lane in 0..8 {
                    let (x, y, z) = match order {
                        0 => (r0[lane], r2[lane], r1[lane]),
                        1 => (r1[lane], r0[lane], r2[lane]),
                        _ => (r1[lane], r2[lane], r0[lane]),
                    };
                    let want = if scalar && (1..4).contains(&lane) {
                        r0[lane]
                    } else if scalar && lane >= 4 {
                        0.0
                    } else {
                        eval_f32(kind, lane, x, y, z)
                    };
                    let got = if lane < 4 {
                        got_lo[lane]
                    } else {
                        got_hi[lane - 4]
                    };
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "fma32 kind={kind} ord={order} sc={scalar} lane={lane} ({features:?})"
                    );
                }
            }
        }

        // Unmasked #XM on FMA3 (0.0 * Inf + 1.0 -> IE) must trap and leave ymm0 untouched!
        let mut c = case(&[0xc4, 0xe2, 0x75, 0xb8, 0xc2]); // vfmadd231ps ymm0, ymm1, ymm2
        c.mxcsr = 0x1f80 & !(1 << 7); // unmask IM
        c.xmm[0] = pack_f32([1.0, 2.0, 3.0, 4.0]);
        c.xmm[1] = pack_f32([0.0, 1.0, 1.0, 1.0]);
        c.xmm[2] = pack_f32([f32::INFINITY, 1.0, 1.0, 1.0]);
        let mut hi_in = [0u128; 16];
        hi_in[0] = pack_f32([5.0, 6.0, 7.0, 8.0]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(s.xmm[0], c.xmm[0], "FMA #XM must preserve xmm0");
        assert_eq!(hi[0], hi_in[0], "FMA #XM must preserve ymm_hi[0]");
        assert_ne!(s.mxcsr & 1, 0, "IE flag must be set");
    }
}

#[test]
fn f16c_conversions_rounding_and_daz_ftz_immunity() {
    const VCVTPH2PS_128: &[u8] = &[0xc4, 0xe2, 0x79, 0x13, 0xc1];
    const VCVTPH2PS_256: &[u8] = &[0xc4, 0xe2, 0x7d, 0x13, 0xc1];
    const VCVTPH2PS_256_MEM: &[u8] = &[0xc4, 0xe2, 0x7d, 0x13, 0x03];
    const VCVTPS2PH_128_MEM: &[u8] = &[0xc4, 0xe3, 0x79, 0x1d, 0x0b, 0x04];
    const VCVTPS2PH_256_MEM: &[u8] = &[0xc4, 0xe3, 0x7d, 0x1d, 0x0b, 0x04];

    // Diverse f16 values: +0, -0, smallest subnormal, largest subnormal, 1.0, -1.5, max finite, +Inf
    let h_vals: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xbe00, 0x7bff, 0x7c00,
    ];
    let h_specials: [u16; 8] = [
        0xfc00, 0x7e01, 0x7c01, 0xfe55, 0x0400, 0x8001, 0x83ff, 0xfbff,
    ];

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));
        // Test BOTH default MXCSR (0x1f80) AND DAZ=1 + FTZ=1 (0x9fc0)!
        for &mxcsr in &[0x1f80u32, 0x9fc0u32] {
            // 1. vcvtph2ps 256-bit reg (all 8 lanes incl. subnormals under DAZ=1, FTZ=1!)
            for vals in [h_vals, h_specials] {
                let mut c = case(VCVTPH2PS_256);
                c.mxcsr = mxcsr;
                c.xmm[1] = pack_u16(vals);
                let (st, s, hi) = run_avx(&mut f, &c, [0x77; 16]);
                assert_eq!(st, Stop::Done);
                let lo_got = unpack_u32(s.xmm[0]);
                let hi_got = unpack_u32(hi[0]);
                for k in 0..8 {
                    let got = if k < 4 { lo_got[k] } else { hi_got[k - 4] };
                    let want = ref_f16_to_f32(vals[k]);
                    if f32::from_bits(want).is_nan() {
                        assert!(f32::from_bits(got).is_nan(), "expected NaN lane {k}");
                    } else {
                        assert_eq!(
                            got, want,
                            "vcvtph2ps256 lane {k} h={:#06x} mxcsr={mxcsr:#x} ({features:?})",
                            vals[k]
                        );
                    }
                }
            }

            // 2. vcvtph2ps 128-bit zeros ymm_hi[0]
            let mut c = case(VCVTPH2PS_128);
            c.mxcsr = mxcsr;
            c.xmm[1] = pack_u16(h_vals);
            let (st, s, hi) = run_avx(&mut f, &c, [0x99; 16]);
            assert_eq!(st, Stop::Done);
            assert_eq!(hi[0], 0);
            for (k, &h) in h_vals.iter().enumerate().take(4) {
                assert_eq!(unpack_u32(s.xmm[0])[k], ref_f16_to_f32(h));
            }

            // 3. vcvtph2ps 256-bit mem
            let mut c = case(VCVTPH2PS_256_MEM);
            c.mxcsr = mxcsr;
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.mem[0x100..0x110].copy_from_slice(&pack_u16(h_vals).to_le_bytes());
            let (st, s, hi) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(st, Stop::Done);
            for (k, &h) in h_vals.iter().enumerate() {
                let got = if k < 4 {
                    unpack_u32(s.xmm[0])[k]
                } else {
                    unpack_u32(hi[0])[k - 4]
                };
                assert_eq!(got, ref_f16_to_f32(h));
            }

            // 4. vcvtps2ph 256-bit reg: all 4 fixed rounding modes + MXCSR override (imm = 4)
            let f_in: [f32; 8] = [
                1.0004883, // halfway between 1.0 and 1.0+2^-10
                -1.0004883,
                65536.0, // overflow > 65504
                -65536.0,
                5.9604645e-8, // smallest f16 subnormal (2^-24)
                3.0e-8,       // half of smallest subnormal
                f32::INFINITY,
                -0.0,
            ];
            for imm in [0u8, 1, 2, 3, 4] {
                let code = [0xc4, 0xe3, 0x7d, 0x1d, 0xc8, imm]; // vcvtps2ph $imm, ymm1, xmm0
                let mut c = case(&code);
                c.mxcsr = mxcsr | (2 << 13); // MXCSR.RC = round-up (+inf)
                c.xmm[1] = pack_f32([f_in[0], f_in[1], f_in[2], f_in[3]]);
                let mut hi_in = [0xaa; 16];
                hi_in[1] = pack_f32([f_in[4], f_in[5], f_in[6], f_in[7]]);
                let (st, s, hi) = run_avx(&mut f, &c, hi_in);
                assert_eq!(st, Stop::Done);
                assert_eq!(hi[0], 0, "vcvtps2ph must zero ymm_hi[0]");
                let eff_rm = if imm & 4 != 0 { 2 } else { imm & 3 };
                let got = unpack_u16(s.xmm[0]);
                for k in 0..8 {
                    let want = ref_f32_to_f16(f_in[k].to_bits(), eff_rm);
                    assert_eq!(
                        got[k], want,
                        "vcvtps2ph256 lane {k} imm={imm} mxcsr={:#x} ({features:?})",
                        c.mxcsr
                    );
                }
            }

            // 5. vcvtps2ph 128-bit reg (upper 64 bits of xmm0 + ymm_hi[0] zeroed)
            let mut c = case(&[0xc4, 0xe3, 0x79, 0x1d, 0xc8, 0x00]);
            c.mxcsr = mxcsr;
            c.xmm[1] = pack_f32([1.0, -2.0, 0.5, 65504.0]);
            let (st, s, hi) = run_avx(&mut f, &c, [0x55; 16]);
            assert_eq!(st, Stop::Done);
            assert_eq!(hi[0], 0);
            let got = unpack_u16(s.xmm[0]);
            assert_eq!(&got[0..4], &[0x3c00, 0xc000, 0x3800, 0x7bff]);
            assert_eq!(&got[4..8], &[0, 0, 0, 0]);

            // 6. vcvtps2ph mem (128 -> m64, 256 -> m128)
            let mut c = case(VCVTPS2PH_128_MEM);
            c.mxcsr = mxcsr;
            c.gpr[RBX] = MEM_BASE + 0x200;
            c.xmm[1] = pack_f32([1.0, 2.0, 3.0, 4.0]);
            c.mem[0x208..0x210].fill(0xee);
            let (st, s, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(st, Stop::Done);
            let m64 = u64::from_le_bytes(s.mem[0x200..0x208].try_into().unwrap());
            assert_eq!(m64, 0x4400_4200_4000_3c00);
            assert_eq!(
                &s.mem[0x208..0x210],
                &[0xee; 8],
                "128-bit vcvtps2ph mem must only write 8 bytes"
            );

            let mut c = case(VCVTPS2PH_256_MEM);
            c.mxcsr = mxcsr;
            c.gpr[RBX] = MEM_BASE + 0x220;
            c.xmm[1] = pack_f32([1.0, 2.0, 3.0, 4.0]);
            let mut hi_in = [0u128; 16];
            hi_in[1] = pack_f32([5.0, 6.0, 7.0, 8.0]);
            let (st, s, _) = run_avx(&mut f, &c, hi_in);
            assert_eq!(st, Stop::Done);
            let got_mem = unpack_u16(u128::from_le_bytes(s.mem[0x220..0x230].try_into().unwrap()));
            assert_eq!(
                got_mem,
                [
                    0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800
                ]
            );
        }
    }
}

#[test]
fn avx2_broadcasts_permutes_shuffles_blends_shifts_and_extends() {
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));

        // 1. Broadcasts (vbroadcastss/sd/f128/i128, vpbroadcastb/w/d/q)
        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x18, 0xc1]); // vbroadcastss ymm0, xmm1
        c.xmm[1] = pack_u32([0x3f80_0000, 0xdead_beef, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u32(s.xmm[0]), [0x3f80_0000; 4]);
        assert_eq!(unpack_u32(hi[0]), [0x3f80_0000; 4]);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x19, 0xc1]); // vbroadcastsd ymm0, xmm1
        c.xmm[1] = pack_u64([0x1122_3344_5566_7788, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u64(s.xmm[0]), [0x1122_3344_5566_7788; 2]);
        assert_eq!(unpack_u64(hi[0]), [0x1122_3344_5566_7788; 2]);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x5a, 0x03]); // vbroadcasti128 ymm0, [rbx]
        c.gpr[RBX] = MEM_BASE + 0x13; // unaligned OK!
        let pat = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128;
        c.mem[0x13..0x23].copy_from_slice(&pat.to_le_bytes());
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!((s.xmm[0], hi[0]), (pat, pat));

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x78, 0xc1]); // vpbroadcastb ymm0, xmm1
        c.xmm[1] = 0xdead_beef_00ab;
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(s.xmm[0], u128::from_le_bytes([0xab; 16]));
        assert_eq!(hi[0], u128::from_le_bytes([0xab; 16]));

        // 2. vinsertf128 / vextractf128 / vperm2f128 / vperm2i128
        let mut c = case(&[0xc4, 0xe3, 0x75, 0x18, 0xc2, 0x01]); // vinsertf128 ymm0, ymm1, xmm2, 1
        c.xmm[1] = 0x1111;
        c.xmm[2] = 0x2222;
        let mut hi_in = [0u128; 16];
        hi_in[1] = 0x9999;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((s.xmm[0], hi[0]), (0x1111, 0x2222));

        let c = case(&[0xc4, 0xe3, 0x7d, 0x19, 0xc8, 0x01]); // vextractf128 xmm0, ymm1, 1
        hi_in[1] = 0xfeed_face_cafe_babe;
        hi_in[0] = 0x7777;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((s.xmm[0], hi[0]), (0xfeed_face_cafe_babe, 0));

        // vperm2f128 imm=0x31: lo = a_hi (1), hi = b_hi (3)
        let mut c = case(&[0xc4, 0xe3, 0x75, 0x06, 0xc2, 0x31]);
        c.xmm[1] = 10;
        hi_in[1] = 20;
        c.xmm[2] = 30;
        hi_in[2] = 40;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((s.xmm[0], hi[0]), (20, 40));

        // vperm2i128 imm=0x82: lo = b_lo (2), hi = 0 (bit 3 set!)
        let mut c = case(&[0xc4, 0xe3, 0x75, 0x46, 0xc2, 0x82]);
        c.xmm[2] = 30;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((s.xmm[0], hi[0]), (30, 0));

        // 3. Cross-lane vpermq / vpermpd / vpermps / vpermd
        let mut c = case(&[0xc4, 0xe3, 0xfd, 0x00, 0xc1, 0x4e]); // vpermq ymm0, ymm1, 0x4e (lanes 2,3,0,1)
        c.xmm[1] = pack_u64([10, 20]);
        hi_in[1] = pack_u64([30, 40]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [30, 40]);
        assert_eq!(unpack_u64(hi[0]), [10, 20]);

        // vpermd ymm0, ymm1 (indices!), ymm2 (src data!)
        let mut c = case(&[0xc4, 0xe2, 0x75, 0x36, 0xc2]);
        c.xmm[1] = pack_u32([7, 0, 5, 2]);
        hi_in[1] = pack_u32([4 | 0x80, 1 | 0x38, 6, 3]); // upper bits ignored (& 7)
        c.xmm[2] = pack_u32([100, 101, 102, 103]);
        hi_in[2] = pack_u32([104, 105, 106, 107]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [107, 100, 105, 102]);
        assert_eq!(unpack_u32(hi[0]), [104, 101, 106, 103]);

        // vpermilpd variable (selects by BIT 1 of each 64-bit control lane!)
        let mut c = case(&[0xc4, 0xe2, 0x75, 0x0d, 0xc2]); // vpermilpd ymm0, ymm1, ymm2
        c.xmm[1] = pack_u64([11, 22]);
        hi_in[1] = pack_u64([33, 44]);
        c.xmm[2] = pack_u64([0x2, 0x1]); // bit1=1 -> lane1(22), bit1=0 -> lane0(11)
        hi_in[2] = pack_u64([0x0, 0x3]); // bit1=0 -> lane0(33), bit1=1 -> lane1(44)
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [22, 11]);
        assert_eq!(unpack_u64(hi[0]), [33, 44]);

        // vpermilps variable (selects by bits [1:0])
        let mut c = case(&[0xc4, 0xe2, 0x75, 0x0c, 0xc2]);
        c.xmm[1] = pack_u32([1, 2, 3, 4]);
        hi_in[1] = pack_u32([5, 6, 7, 8]);
        c.xmm[2] = pack_u32([3, 2, 1, 0]);
        hi_in[2] = pack_u32([2, 2, 0, 3]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [4, 3, 2, 1]);
        assert_eq!(unpack_u32(hi[0]), [7, 7, 5, 8]);

        // 4. 256-bit vshufpd (lo=imm[1:0], hi=imm[3:2]), vpblendw (same imm8), vpblendd (split imm8)
        let mut c = case(&[0xc5, 0xf5, 0xc6, 0xc2, 0x09]); // vshufpd imm=0b1001
        c.xmm[1] = pack_u64([1, 2]);
        c.xmm[2] = pack_u64([10, 20]);
        hi_in[1] = pack_u64([3, 4]);
        hi_in[2] = pack_u64([30, 40]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [2, 10]); // imm[1:0] = 01 -> a[1], b[0]
        assert_eq!(unpack_u64(hi[0]), [3, 40]); // imm[3:2] = 10 -> a[0], b[1]

        let mut c = case(&[0xc4, 0xe3, 0x75, 0x02, 0xc2, 0xc3]); // vpblendd imm=0b1100_0011
        c.xmm[1] = pack_u32([1, 2, 3, 4]);
        c.xmm[2] = pack_u32([10, 20, 30, 40]);
        hi_in[1] = pack_u32([5, 6, 7, 8]);
        hi_in[2] = pack_u32([50, 60, 70, 80]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [10, 20, 3, 4]);
        assert_eq!(unpack_u32(hi[0]), [5, 6, 70, 80]);

        let mut c = case(&[0xc4, 0xe3, 0x75, 0x0e, 0xc2, 0xaa]); // vpblendw imm=0xaa (odd words from b)
        c.xmm[1] = pack_u16([1, 2, 3, 4, 5, 6, 7, 8]);
        c.xmm[2] = pack_u16([11, 12, 13, 14, 15, 16, 17, 18]);
        hi_in[1] = pack_u16([21, 22, 23, 24, 25, 26, 27, 28]);
        hi_in[2] = pack_u16([31, 32, 33, 34, 35, 36, 37, 38]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0]), [1, 12, 3, 14, 5, 16, 7, 18]);
        assert_eq!(unpack_u16(hi[0]), [21, 32, 23, 34, 25, 36, 27, 38]);

        // 5. Variable shifts: vpsllvd, vpsrlvd, vpsravd, vpsllvq, vpsrlvq (incl. count >= width!)
        let mut c = case(&[0xc4, 0xe2, 0x75, 0x47, 0xc2]); // vpsllvd
        c.xmm[1] = pack_u32([1, 0x8000_0001, 0x1234_5678, 0xffff_ffff]);
        hi_in[1] = pack_u32([5, 7, 9, 11]);
        c.xmm[2] = pack_u32([0, 1, 31, 32]);
        hi_in[2] = pack_u32([4, 33, 0xffff_ffff, 3]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [1, 2, 0, 0]);
        assert_eq!(unpack_u32(hi[0]), [80, 0, 0, 88]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x46, 0xc2]); // vpsravd
        c.xmm[1] = pack_u32([0x8000_0000, 0x8000_0000, 0x7fff_ffff, 0x8000_0000]);
        hi_in[1] = pack_u32([0xffff_ff00, 0x0000_0100, 0x8000_0000, 0]);
        c.xmm[2] = pack_u32([0, 4, 32, 32]);
        hi_in[2] = pack_u32([8, 4, 100, 31]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            unpack_u32(s.xmm[0]),
            [0x8000_0000, 0xf800_0000, 0, 0xffff_ffff]
        );
        assert_eq!(unpack_u32(hi[0]), [0xffff_ffff, 0x10, 0xffff_ffff, 0]);

        let mut c = case(&[0xc4, 0xe2, 0xf5, 0x45, 0xc2]); // vpsrlvq
        c.xmm[1] = pack_u64([0x8000_0000_0000_0001, 0xffff_ffff_ffff_ffff]);
        hi_in[1] = pack_u64([0x0123_4567_89ab_cdef, 0xdead_beef_cafe_babe]);
        c.xmm[2] = pack_u64([63, 64]);
        hi_in[2] = pack_u64([16, u64::MAX]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [1, 0]);
        assert_eq!(unpack_u64(hi[0]), [0x0000_0123_4567_89ab, 0]);

        // 256-bit vpslld ymm0, ymm1, xmm2 (128-bit count applied to both halves)
        let mut c = case(&[0xc5, 0xf5, 0xf2, 0xc2]);
        c.xmm[1] = pack_u32([1, 2, 3, 4]);
        hi_in[1] = pack_u32([5, 6, 7, 8]);
        c.xmm[2] = pack_u64([4, 0xdead]); // only low 64 bits count!
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [16, 32, 48, 64]);
        assert_eq!(unpack_u32(hi[0]), [80, 96, 112, 128]);

        // 6. 256-bit vpmovsx* / vpmovzx* (spot-check all widths: bw, bd, bq, wd, wq, dq)
        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x20, 0xc1]); // vpmovsxbw ymm0, xmm1
        c.xmm[1] = u128::from_le_bytes([
            0xff, 0x80, 0x7f, 0x01, 0xfe, 0x00, 0x10, 0xf0, 0x81, 0x02, 0x7e, 0xfd, 0x03, 0x90,
            0x40, 0xc0,
        ]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(
            unpack_u16(s.xmm[0]),
            [
                0xffff, 0xff80, 0x007f, 0x0001, 0xfffe, 0x0000, 0x0010, 0xfff0
            ]
        );
        assert_eq!(
            unpack_u16(hi[0]),
            [
                0xff81, 0x0002, 0x007e, 0xfffd, 0x0003, 0xff90, 0x0040, 0xffc0
            ]
        );

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x22, 0xc1]); // vpmovsxbq ymm0, xmm1 (4 bytes -> 4×i64)
        c.xmm[1] =
            u128::from_le_bytes([0xff, 0x7f, 0x80, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u64(s.xmm[0]), [u64::MAX, 0x7f]);
        assert_eq!(unpack_u64(hi[0]), [(-128i64) as u64, 1]);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x35, 0xc1]); // vpmovzxdq ymm0, xmm1
        c.xmm[1] = pack_u32([0x8000_0001, 0xffff_ffff, 0x1234_5678, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u64(s.xmm[0]), [0x8000_0001, 0xffff_ffff]);
        assert_eq!(unpack_u64(hi[0]), [0x1234_5678, 0]);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x21, 0xc1]); // vpmovsxbd ymm0, xmm1 (8 bytes -> 8×i32)
        c.xmm[1] = u128::from_le_bytes([
            0xff, 0x80, 0x7f, 0x01, 0xfe, 0x00, 0x10, 0xf0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u32(s.xmm[0]), [0xffff_ffff, 0xffff_ff80, 0x7f, 1]);
        assert_eq!(unpack_u32(hi[0]), [0xffff_fffe, 0, 0x10, 0xffff_fff0]);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x23, 0xc1]); // vpmovsxwd ymm0, xmm1 (16 bytes -> 8×i32)
        c.xmm[1] = pack_u16([0xffff, 0x8000, 0x7fff, 1, 0xfffe, 0, 0x0100, 0xf000]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u32(s.xmm[0]), [0xffff_ffff, 0xffff_8000, 0x7fff, 1]);
        assert_eq!(unpack_u32(hi[0]), [0xffff_fffe, 0, 0x0100, 0xffff_f000]);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x24, 0xc1]); // vpmovsxwq ymm0, xmm1 (8 bytes -> 4×i64)
        c.xmm[1] = pack_u16([0xffff, 0x7fff, 0x8000, 2, 0, 0, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(unpack_u64(s.xmm[0]), [u64::MAX, 0x7fff]);
        assert_eq!(unpack_u64(hi[0]), [(-32768i64) as u64, 2]);

        // 7. vaddsubps, vdpps 256, vcvtps2pd 256, vcvtpd2ps 256 (reg & mem), vtestps 256, vptest 256
        let mut c = case(&[0xc5, 0xf7, 0xd0, 0xc2]); // vaddsubps ymm0, ymm1, ymm2
        c.xmm[1] = pack_f32([10.0, 20.0, 30.0, 40.0]);
        c.xmm[2] = pack_f32([1.0, 2.0, 3.0, 4.0]);
        hi_in[1] = pack_f32([50.0, 60.0, 70.0, 80.0]);
        hi_in[2] = pack_f32([5.0, 6.0, 7.0, 8.0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f32(s.xmm[0]), [9.0, 22.0, 27.0, 44.0]);
        assert_eq!(unpack_f32(hi[0]), [45.0, 66.0, 63.0, 88.0]);

        let mut c = case(&[0xc4, 0xe3, 0x75, 0x40, 0xc2, 0xff]); // vdpps ymm0, ymm1, ymm2, 0xff
        c.xmm[1] = pack_f32([1.0, 2.0, 3.0, 4.0]);
        c.xmm[2] = pack_f32([2.0, 3.0, 4.0, 5.0]); // dot = 2+6+12+20 = 40
        hi_in[1] = pack_f32([1.0, 1.0, 1.0, 1.0]);
        hi_in[2] = pack_f32([10.0, 20.0, 30.0, 40.0]); // dot = 100
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f32(s.xmm[0]), [40.0; 4]);
        assert_eq!(unpack_f32(hi[0]), [100.0; 4]);

        let mut c = case(&[0xc5, 0xfd, 0x5a, 0x03]); // vcvtpd2psy xmm0, ymmword ptr [rbx]
        c.gpr[RBX] = MEM_BASE + 0x300;
        c.mem[0x300..0x310].copy_from_slice(&pack_f64([1.5, -2.5]).to_le_bytes());
        c.mem[0x310..0x320].copy_from_slice(&pack_f64([3.25, -4.75]).to_le_bytes());
        let (_, s, hi) = run_avx(&mut f, &c, [0x99; 16]);
        assert_eq!(unpack_f32(s.xmm[0]), [1.5, -2.5, 3.25, -4.75]);
        assert_eq!(hi[0], 0);

        // vtestps tests ONLY sign bits (bit 31 of each f32 lane), NOT lower bits!
        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x0e, 0xc1]); // vtestps ymm0, ymm1
        c.xmm[0] = pack_u32([0x7fff_ffff, 0, 0, 0]);
        c.xmm[1] = pack_u32([0x7fff_ffff, 0, 0, 0]);
        hi_in[0] = 0;
        hi_in[1] = 0;
        let (_, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            s.rflags & 0x41,
            0x41,
            "vtestps non-sign bits must yield ZF=1 CF=1"
        );

        // vptest tests ALL bits (here bit 0 in hi_in[0]&hi_in[1] is set -> ZF=0, CF=1)
        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x17, 0xc1]);
        c.xmm[0] = 0;
        c.xmm[1] = 0;
        hi_in[0] = 0xff;
        hi_in[1] = 0x0f;
        let (_, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(s.rflags & 0x41, 0x01, "vptest ZF=0, CF=1");
    }
}

#[test]
fn avx2_maskmov_and_gathers_including_unmapped_masked_lanes_and_faults() {
    const VMASKMOVPS_256_LD: &[u8] = &[0xc4, 0xe2, 0x75, 0x2c, 0x03];
    const VMASKMOVPS_256_ST: &[u8] = &[0xc4, 0xe2, 0x75, 0x2e, 0x03];
    const VPGATHERDD_256: &[u8] = &[0xc4, 0xe2, 0x6d, 0x90, 0x04, 0x8b];
    const VPGATHERDQ_256: &[u8] = &[0xc4, 0xe2, 0xed, 0x90, 0x04, 0xcb];
    const VPGATHERQD_128: &[u8] = &[0xc4, 0xe2, 0x69, 0x91, 0x04, 0x8b];
    const VPGATHERQD_256: &[u8] = &[0xc4, 0xe2, 0x6d, 0x91, 0x04, 0x8b];
    const VPGATHERQQ_256: &[u8] = &[0xc4, 0xe2, 0xed, 0x91, 0x04, 0xcb];
    const VPGATHERDD_ALIAS_DM: &[u8] = &[0xc4, 0xe2, 0x7d, 0x90, 0x04, 0x8b];
    const VPGATHERDD_ALIAS_DI: &[u8] = &[0xc4, 0xe2, 0x6d, 0x90, 0x04, 0x83];
    const VPGATHERDD_ALIAS_IM: &[u8] = &[0xc4, 0xe2, 0x75, 0x90, 0x04, 0x8b];

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));

        // 1. vmaskmovps load straddling end of mapped page: lanes 4..7 are unmapped, masked OFF!
        let mut c = case(VMASKMOVPS_256_LD);
        c.mem = vec![0; 0x4000]; // exactly 1 Apple Silicon 16 KiB page
        let end_off = c.mem.len() - 16;
        c.gpr[RBX] = MEM_BASE + end_off as u64;
        c.mem[end_off..end_off + 16].copy_from_slice(&pack_u32([11, 22, 33, 44]).to_le_bytes());
        c.xmm[1] = pack_u32([0x8000_0000, 0, 0x8000_0000, 0]); // lanes 0,2 active; 1,3 off
        let mut hi_in = [0u128; 16];
        hi_in[1] = 0; // lanes 4..7 all masked OFF (pointing to unmapped page 2!)
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done, "masked-off unmapped lanes must NOT fault");
        assert_eq!(unpack_u32(s.xmm[0]), [11, 0, 33, 0]);
        assert_eq!(hi[0], 0);

        // 2. vmaskmovps store straddling end of page with lane 0 AND lane 5 active:
        //    MUST fault BEFORE modifying lane 0 on page 1 (I3)!
        let mut c = case(VMASKMOVPS_256_ST);
        c.mem = vec![0xaa; 0x4000];
        c.gpr[RBX] = MEM_BASE + (c.mem.len() - 16) as u64;
        c.xmm[0] = pack_u32([0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]);
        c.xmm[1] = pack_u32([0x8000_0000, 0, 0, 0]); // lane 0 active on page 1
        hi_in[0] = pack_u32([0x5555_5555, 0x6666_6666, 0, 0]);
        hi_in[1] = pack_u32([0, 0x8000_0000, 0, 0]); // lane 5 active on unmapped page 2!
        let (st, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            }
        );
        assert!(
            s.mem[c.mem.len() - 16..].iter().all(|&b| b == 0xaa),
            "vmaskmovps page-2 fault must leave page-1 bytes untouched (I3)"
        );

        // 3. vpgatherdd 256: negative 32-bit signed indices, partial mask (unmapped masked-off lane!),
        //    mask zeroing on completion!
        let mut c = case(VPGATHERDD_256);
        c.gpr[RBX] = MEM_BASE + 0x400; // center base
        for k in -4i32..8 {
            let off = (0x400 + k * 4) as usize;
            let val = (1000 + k) as u32;
            c.mem[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        c.xmm[0] = pack_u32([90, 91, 92, 93]);
        hi_in[0] = pack_u32([94, 95, 96, 97]);
        c.xmm[1] = pack_u32([(-4i32) as u32, 0x7fff_ffff, 2, (-1i32) as u32]); // lane 1 unmapped!
        hi_in[1] = pack_u32([5, (-2i32) as u32, 0x7fff_ffff, 7]); // lane 6 unmapped!
        c.xmm[2] = pack_u32([0x8000_0000, 0, 0x8000_0000, 0x8000_0000]);
        hi_in[2] = pack_u32([0x8000_0000, 0x8000_0000, 0, 0x8000_0000]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(unpack_u32(s.xmm[0]), [996, 91, 1002, 999]);
        assert_eq!(unpack_u32(hi[0]), [1005, 998, 96, 1007]);
        assert_eq!(
            (s.xmm[2], hi[2]),
            (0, 0),
            "gather must zero entire 256-bit mask"
        );

        // 4. vpgatherqd 128-bit MUST zero upper 64 bits of xmm0 AND ymm_hi[0]!
        let mut c = case(VPGATHERQD_128);
        c.gpr[RBX] = MEM_BASE + 0x400;
        c.mem[0x400..0x404].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        c.xmm[0] = pack_u32([0xaaaa, 0xbbbb, 0xcccc, 0xdddd]);
        hi_in[0] = 0xdead_beef;
        c.xmm[1] = pack_u64([0, 0x1000_0000]); // lane 1 masked off
        c.xmm[2] = pack_u32([0x8000_0000, 0, 0x8000_0000, 0x8000_0000]);
        hi_in[2] = 0xfeed_face;
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(unpack_u32(s.xmm[0]), [0x1234_5678, 0xbbbb, 0, 0]);
        assert_eq!(hi[0], 0);
        assert_eq!((s.xmm[2], hi[2]), (0, 0));

        // 5. vpgatherqd 256, vpgatherdq 256, vpgatherqq 256
        let mut c = case(VPGATHERQD_256);
        c.gpr[RBX] = MEM_BASE + 0x400;
        for k in 0..4usize {
            c.mem[0x400 + k * 4..0x404 + k * 4].copy_from_slice(&((20 + k) as u32).to_le_bytes());
        }
        c.xmm[1] = pack_u64([0, 1]);
        hi_in[1] = pack_u64([2, 3]);
        c.xmm[2] = pack_u32([0x8000_0000; 4]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(unpack_u32(s.xmm[0]), [20, 21, 22, 23]);
        assert_eq!(hi[0], 0);

        let mut c = case(VPGATHERDQ_256);
        c.gpr[RBX] = MEM_BASE + 0x400;
        for k in 0..4usize {
            c.mem[0x400 + k * 8..0x408 + k * 8]
                .copy_from_slice(&(0x1000_0000_0000_0000u64 + k as u64).to_le_bytes());
        }
        c.xmm[1] = pack_u32([3, 1, 2, 0]);
        c.xmm[2] = pack_u64([1 << 63, 1 << 63]);
        hi_in[2] = pack_u64([1 << 63, 1 << 63]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(
            unpack_u64(s.xmm[0]),
            [0x1000_0000_0000_0003, 0x1000_0000_0000_0001]
        );
        assert_eq!(
            unpack_u64(hi[0]),
            [0x1000_0000_0000_0002, 0x1000_0000_0000_0000]
        );

        let mut c = case(VPGATHERQQ_256);
        c.gpr[RBX] = MEM_BASE + 0x400;
        for k in 0..4usize {
            c.mem[0x400 + k * 8..0x408 + k * 8]
                .copy_from_slice(&(0x2000_0000_0000_0000u64 + k as u64).to_le_bytes());
        }
        c.xmm[1] = pack_u64([2, 0]);
        hi_in[1] = pack_u64([3, 1]);
        c.xmm[2] = pack_u64([1 << 63, 1 << 63]);
        hi_in[2] = pack_u64([1 << 63, 1 << 63]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        assert_eq!(
            unpack_u64(s.xmm[0]),
            [0x2000_0000_0000_0002, 0x2000_0000_0000_0000]
        );
        assert_eq!(
            unpack_u64(hi[0]),
            [0x2000_0000_0000_0003, 0x2000_0000_0000_0001]
        );

        // 6. Gather aliasing #UD (all 3 pairs!)
        for bad in [
            VPGATHERDD_ALIAS_DM,
            VPGATHERDD_ALIAS_DI,
            VPGATHERDD_ALIAS_IM,
        ] {
            let (st, _, _) = run_avx(&mut f, &case(bad), [0; 16]);
            assert_eq!(
                st,
                Stop::Fault {
                    reason: Reason::InvalidOpcode,
                    rip: CODE_BASE
                }
            );
        }

        // 7. Gather active-lane fault restores exact pre-instruction dest AND mask (I3)
        let mut c = case(VPGATHERDD_256);
        c.gpr[RBX] = MEM_BASE + 0x400;
        c.xmm[0] = pack_u32([1, 2, 3, 4]);
        hi_in[0] = pack_u32([5, 6, 7, 8]);
        c.xmm[1] = pack_u32([0, 1, 2, 3]);
        hi_in[1] = pack_u32([4, 0x7fff_ffff, 6, 7]); // lane 5 unmapped & active!
        c.xmm[2] = pack_u32([0x8000_0000; 4]);
        hi_in[2] = pack_u32([0x8000_0000; 4]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            }
        );
        assert_eq!(
            (s.xmm[0], hi[0]),
            (c.xmm[0], hi_in[0]),
            "gather fault must restore dest"
        );
        assert_eq!(
            (s.xmm[2], hi[2]),
            (c.xmm[2], hi_in[2]),
            "gather fault must restore mask"
        );
    }
}

#[test]
fn avx_256bit_straddling_faults_alignment_dag_and_loops() {
    const VMOVAPS_256_LD: &[u8] = &[0xc5, 0xfc, 0x28, 0x03];
    const VMOVUPS_256_LD: &[u8] = &[0xc5, 0xfc, 0x10, 0x03];
    const VMOVUPS_256_ST: &[u8] = &[0xc5, 0xfc, 0x11, 0x03];
    const VMOVDQU_256_ST: &[u8] = &[0xc5, 0xfe, 0x7f, 0x03];

    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            avx: true,
            in_region_loops: true,
            features,
            ..Options::default()
        });

        // 1. 32-byte alignment #GP on vmovaps ymm0, [rbx] at +16 (16B aligned, NOT 32B aligned!)
        let mut c = case(VMOVAPS_256_LD);
        c.gpr[RBX] = MEM_BASE + 16;
        c.xmm[0] = 0x1111;
        let mut hi_in = [0u128; 16];
        hi_in[0] = 0x2222;
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::Protection,
                rip: CODE_BASE
            }
        );
        assert_eq!((s.xmm[0], hi[0]), (0x1111, 0x2222));

        // 2. Straddling 256-bit LOAD fault across end of 16 KiB page: xmm0 & ymm_hi[0] untouched!
        let mut c = case(VMOVUPS_256_LD);
        c.mem = vec![0x55; 0x4000];
        c.gpr[RBX] = MEM_BASE + (c.mem.len() - 16) as u64;
        c.xmm[0] = 0xaaaa_bbbb_cccc_dddd;
        hi_in[0] = 0x1234_5678_9abc_def0;
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            }
        );
        assert_eq!(
            (s.xmm[0], hi[0]),
            (c.xmm[0], hi_in[0]),
            "straddling 256-bit load fault must leave xmm0 and ymm_hi[0] untouched"
        );

        // 3. Straddling 256-bit STORE fault across end of 16 KiB page: page 1 bytes 100% UNTOUCHED!
        for store_op in [VMOVUPS_256_ST, VMOVDQU_256_ST] {
            for tail in [1usize, 16, 31] {
                let mut c = case(store_op);
                c.mem = vec![0x77; 0x4000];
                let off = c.mem.len() - tail;
                c.gpr[RBX] = MEM_BASE + off as u64;
                c.xmm[0] = 0xdead_beef_cafe_babe_1111_2222_3333_4444;
                hi_in[0] = 0x9999_8888_7777_6666_5555_4444_3333_2222;
                let (st, s, hi) = run_avx(&mut f, &c, hi_in);
                assert_eq!(
                    st,
                    Stop::Fault {
                        reason: Reason::Access,
                        rip: CODE_BASE
                    },
                    "straddling store tail={tail}"
                );
                assert!(
                    s.mem[off..].iter().all(|&b| b == 0x77),
                    "straddling 256-bit store tail={tail} must NOT partially write page 1!"
                );
                assert_eq!((s.xmm[0], hi[0]), (c.xmm[0], hi_in[0]));
            }
        }

        // 4. Multi-block forward DAG (if/else diamond updating ymm_hi on one arm, zeroing on the other):
        //    test rax, rax; jz else_arm; vpaddd ymm0, ymm0, ymm1; jmp join;
        //    else_arm: vpaddd xmm0, xmm0, xmm1; join: vpaddd ymm0, ymm0, ymm2
        #[rustfmt::skip]
        let dag: [u8; 21] = [
            0x48, 0x85, 0xc0,       // test rax, rax
            0x74, 0x06,             // jz +6 -> else_arm (11)
            0xc5, 0xfd, 0xfe, 0xc1, // vpaddd ymm0, ymm0, ymm1
            0xeb, 0x04,             // jmp +4 -> join (15)
            0xc5, 0xf9, 0xfe, 0xc1, // vpaddd xmm0, xmm0, xmm1 (zeros ymm_hi[0]!)
            0xc5, 0xfd, 0xfe, 0xc2, // vpaddd ymm0, ymm0, ymm2
            0x90, 0x90,             // nop; nop
        ];
        for &take_else in &[false, true] {
            let mut c = case(&dag);
            c.gpr[RAX] = u64::from(!take_else);
            c.xmm[0] = pack_u32([1, 2, 3, 4]);
            c.xmm[1] = pack_u32([10, 10, 10, 10]);
            c.xmm[2] = pack_u32([100, 100, 100, 100]);
            hi_in[0] = pack_u32([5, 6, 7, 8]);
            hi_in[1] = pack_u32([20, 20, 20, 20]);
            hi_in[2] = pack_u32([200, 200, 200, 200]);
            let (st, s, hi) = run_avx(&mut f, &c, hi_in);
            assert_eq!(st, Stop::Done);
            assert_eq!(unpack_u32(s.xmm[0]), [111, 112, 113, 114]);
            if take_else {
                assert_eq!(unpack_u32(hi[0]), [200, 200, 200, 200]);
            } else {
                assert_eq!(unpack_u32(hi[0]), [225, 226, 227, 228]);
            }
        }

        // 5. `in_region_loops` AVX2+FMA loop (200 iterations across 3 LOOP_CHUNK=64 yields!)
        //    PLUS mid-loop fault on iter 0 AND iter 75 (verifying ymm_hi flush on fault!).
        #[rustfmt::skip]
        let fma_loop: [u8; 19] = [
            0xc5, 0xfc, 0x28, 0x17,       // vmovaps ymm2, [rdi]
            0xc4, 0xe2, 0x75, 0xb8, 0xc2, // vfmadd231ps ymm0, ymm1, ymm2
            0x48, 0x83, 0xc7, 0x20,       // add rdi, 32
            0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
            0x75, 0xed,                   // jnz -19 -> 0
        ];
        let mut c = case(&fma_loop);
        c.mem = vec![0; 0x4000]; // 16 KiB = 512 × 32B vectors
        for i in 0..200usize {
            let v = (i + 1) as f32;
            let lo = pack_f32([v, v + 0.25, v + 0.5, v + 0.75]);
            let hi = pack_f32([v + 1.0, v + 1.25, v + 1.5, v + 1.75]);
            c.mem[i * 32..i * 32 + 16].copy_from_slice(&lo.to_le_bytes());
            c.mem[i * 32 + 16..i * 32 + 32].copy_from_slice(&hi.to_le_bytes());
        }
        c.gpr[RDI] = MEM_BASE;
        c.gpr[RCX] = 200;
        c.xmm[0] = pack_f32([0.0; 4]);
        c.xmm[1] = pack_f32([2.0, 2.0, 2.0, 2.0]);
        hi_in[0] = pack_f32([0.0; 4]);
        hi_in[1] = pack_f32([3.0, 3.0, 3.0, 3.0]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(st, Stop::Done);
        let sum_1_200 = (200 * 201 / 2) as f32;
        assert_eq!(
            unpack_f32(s.xmm[0]),
            [
                2.0 * sum_1_200,
                2.0 * (sum_1_200 + 50.0),
                2.0 * (sum_1_200 + 100.0),
                2.0 * (sum_1_200 + 150.0),
            ]
        );
        assert_eq!(
            unpack_f32(hi[0]),
            [
                3.0 * (sum_1_200 + 200.0),
                3.0 * (sum_1_200 + 250.0),
                3.0 * (sum_1_200 + 300.0),
                3.0 * (sum_1_200 + 350.0),
            ]
        );

        // Fault on iter 75 (past the end of the 16 KiB page): starts at MEM_BASE + 0x4000 - 75*32
        let mut c = case(&fma_loop);
        c.mem = vec![0; 0x4000];
        let start_off = 0x4000 - 75 * 32;
        for i in 0..75usize {
            let lo = pack_f32([1.0, 2.0, 3.0, 4.0]);
            let hi = pack_f32([5.0, 6.0, 7.0, 8.0]);
            let off = start_off + i * 32;
            c.mem[off..off + 16].copy_from_slice(&lo.to_le_bytes());
            c.mem[off + 16..off + 32].copy_from_slice(&hi.to_le_bytes());
        }
        c.gpr[RDI] = MEM_BASE + start_off as u64;
        c.gpr[RCX] = 100;
        c.xmm[0] = pack_f32([0.0; 4]);
        c.xmm[1] = pack_f32([1.0; 4]);
        hi_in[0] = pack_f32([0.0; 4]);
        hi_in[1] = pack_f32([2.0; 4]);
        let (st, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            st,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            }
        );
        assert_eq!(
            s.gpr[RCX], 25,
            "must complete exactly 75 iters before faulting on iter 75"
        );
        assert_eq!(unpack_f32(s.xmm[0]), [75.0, 150.0, 225.0, 300.0]);
        assert_eq!(
            unpack_f32(hi[0]),
            [750.0, 900.0, 1050.0, 1200.0],
            "mid-loop fault on iter 75 must flush exact pinned ymm_hi[0]!"
        );
    }
}

#[test]
fn avx2_remaining_moves_packed_int_fp_maskmov_and_fp_gathers() {
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(avx_opts(features));
        let mut hi_in = [0xfeed_face_dead_beefu128; 16];

        // 3-op vmovss / vmovsd (zeroes ymm_hi[0]!)
        let mut c = case(&[0xc5, 0xf2, 0x10, 0xc2]); // vmovss xmm0, xmm1, xmm2
        c.xmm[1] = pack_u32([10, 20, 30, 40]);
        c.xmm[2] = pack_u32([99, 88, 77, 66]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [99, 20, 30, 40]);
        assert_eq!(hi[0], 0);

        let mut c = case(&[0xc5, 0xf3, 0x10, 0xc2]); // vmovsd xmm0, xmm1, xmm2
        c.xmm[1] = pack_u64([10, 20]);
        c.xmm[2] = pack_u64([99, 88]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [99, 20]);
        assert_eq!(hi[0], 0);

        // vmovd / vmovq from GPR
        let mut c = case(&[0xc5, 0xf9, 0x6e, 0xc0]); // vmovd xmm0, eax
        c.gpr[RAX] = 0x1122_3344_5566_7788;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((s.xmm[0], hi[0]), (0x5566_7788, 0));

        let mut c = case(&[0xc4, 0xe1, 0xf9, 0x6e, 0xc0]); // vmovq xmm0, rax
        c.gpr[RAX] = 0x1122_3344_5566_7788;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((s.xmm[0], hi[0]), (0x1122_3344_5566_7788, 0));

        // vmovlps / vmovhps / vmovlhps / vmovhlps
        let mut c = case(&[0xc5, 0xf0, 0x12, 0x03]); // vmovlps xmm0, xmm1, [rbx]
        c.gpr[RBX] = MEM_BASE + 0x10;
        c.mem[0x10..0x18].copy_from_slice(&0xaaaa_bbbb_cccc_ddddu64.to_le_bytes());
        c.xmm[1] = pack_u64([1, 2]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            (unpack_u64(s.xmm[0]), hi[0]),
            ([0xaaaa_bbbb_cccc_dddd, 2], 0)
        );

        let mut c = case(&[0xc5, 0xf0, 0x16, 0x03]); // vmovhps xmm0, xmm1, [rbx]
        c.gpr[RBX] = MEM_BASE + 0x10;
        c.mem[0x10..0x18].copy_from_slice(&0xaaaa_bbbb_cccc_ddddu64.to_le_bytes());
        c.xmm[1] = pack_u64([1, 2]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            (unpack_u64(s.xmm[0]), hi[0]),
            ([1, 0xaaaa_bbbb_cccc_dddd], 0)
        );

        let mut c = case(&[0xc5, 0xf0, 0x16, 0xc2]); // vmovlhps xmm0, xmm1, xmm2
        c.xmm[1] = pack_u64([1, 2]);
        c.xmm[2] = pack_u64([3, 4]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((unpack_u64(s.xmm[0]), hi[0]), ([1, 3], 0));

        let mut c = case(&[0xc5, 0xf0, 0x12, 0xc2]); // vmovhlps xmm0, xmm1, xmm2
        c.xmm[1] = pack_u64([1, 2]);
        c.xmm[2] = pack_u64([3, 4]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!((unpack_u64(s.xmm[0]), hi[0]), ([4, 2], 0));

        // vmovshdup / vmovsldup / vmovddup 256-bit
        let mut c = case(&[0xc5, 0xfe, 0x16, 0xc1]); // vmovshdup ymm0, ymm1
        c.xmm[1] = pack_u32([1, 2, 3, 4]);
        hi_in[1] = pack_u32([5, 6, 7, 8]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            (unpack_u32(s.xmm[0]), unpack_u32(hi[0])),
            ([2, 2, 4, 4], [6, 6, 8, 8])
        );

        let mut c = case(&[0xc5, 0xfe, 0x12, 0xc1]); // vmovsldup ymm0, ymm1
        c.xmm[1] = pack_u32([1, 2, 3, 4]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            (unpack_u32(s.xmm[0]), unpack_u32(hi[0])),
            ([1, 1, 3, 3], [5, 5, 7, 7])
        );

        let mut c = case(&[0xc5, 0xff, 0x12, 0xc1]); // vmovddup ymm0, ymm1
        c.xmm[1] = pack_u64([11, 22]);
        hi_in[1] = pack_u64([33, 44]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            (unpack_u64(s.xmm[0]), unpack_u64(hi[0])),
            ([11, 11], [33, 33])
        );

        // 256-bit vmovmskps / vmovmskpd / vpmovmskb
        let mut c = case(&[0xc5, 0xfc, 0x50, 0xc1]); // vmovmskps eax, ymm1
        c.xmm[1] = pack_u32([0x8000_0000, 0, 0x8000_0000, 0]);
        hi_in[1] = pack_u32([0, 0x8000_0000, 0x8000_0000, 0x8000_0000]);
        let (_, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(s.gpr[RAX], 0b1110_0101);

        let mut c = case(&[0xc5, 0xfd, 0x50, 0xc1]); // vmovmskpd eax, ymm1
        c.xmm[1] = pack_u64([1 << 63, 0]);
        hi_in[1] = pack_u64([0, 1 << 63]);
        let (_, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(s.gpr[RAX], 0b1001);

        let mut c = case(&[0xc5, 0xfd, 0xd7, 0xc1]); // vpmovmskb eax, ymm1
        c.xmm[1] =
            u128::from_le_bytes([0x80, 0, 0x80, 0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x80]);
        hi_in[1] = u128::from_le_bytes([0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80]);
        let (_, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(s.gpr[RAX], 0x8001_8085);

        // 256-bit AVX2 packed integer suite (both lanes exercised!)
        let mut c = case(&[0xc5, 0xf5, 0xe5, 0xc2]); // vpmulhw
        c.xmm[1] = pack_u16([0x4000; 8]);
        c.xmm[2] = pack_u16([0x8000; 8]);
        hi_in[1] = pack_u16([0x7fff; 8]);
        hi_in[2] = pack_u16([2; 8]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0]), [0xe000; 8]);
        assert_eq!(unpack_u16(hi[0]), [0; 8]);

        let mut c = case(&[0xc5, 0xf5, 0xe4, 0xc2]); // vpmulhuw
        c.xmm[1] = pack_u16([0x8000; 8]);
        c.xmm[2] = pack_u16([0x8000; 8]);
        hi_in[1] = pack_u16([0xffff; 8]);
        hi_in[2] = pack_u16([0xffff; 8]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0]), [0x4000; 8]);
        assert_eq!(unpack_u16(hi[0]), [0xfffe; 8]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x40, 0xc2]); // vpmulld
        c.xmm[1] = pack_u32([3, 4, 5, 6]);
        c.xmm[2] = pack_u32([7, 8, 9, 10]);
        hi_in[1] = pack_u32([11, 12, 13, 14]);
        hi_in[2] = pack_u32([2, 3, 4, 5]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [21, 32, 45, 60]);
        assert_eq!(unpack_u32(hi[0]), [22, 36, 52, 70]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x28, 0xc2]); // vpmuldq
        c.xmm[1] = pack_u32([(-3i32) as u32, 999, 5, 999]);
        c.xmm[2] = pack_u32([7, 888, (-4i32) as u32, 888]);
        hi_in[1] = pack_u32([(-10i32) as u32, 0, (-2i32) as u32, 0]);
        hi_in[2] = pack_u32([(-20i32) as u32, 0, 6, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [(-21i64) as u64, (-20i64) as u64]);
        assert_eq!(unpack_u64(hi[0]), [200, (-12i64) as u64]);

        let mut c = case(&[0xc5, 0xf5, 0xf4, 0xc2]); // vpmuludq
        c.xmm[1] = pack_u32([0xffff_ffff, 999, 10, 999]);
        c.xmm[2] = pack_u32([2, 888, 3, 888]);
        hi_in[1] = pack_u32([100, 0, 200, 0]);
        hi_in[2] = pack_u32([300, 0, 400, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [0x1_ffff_fffe, 30]);
        assert_eq!(unpack_u64(hi[0]), [30_000, 80_000]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x0b, 0xc2]); // vpmulhrsw
        c.xmm[1] = pack_u16([0x4000; 8]);
        c.xmm[2] = pack_u16([0x4000; 8]);
        hi_in[1] = pack_u16([0x8000; 8]);
        hi_in[2] = pack_u16([0x8000; 8]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0]), [0x2000; 8]);
        assert_eq!(unpack_u16(hi[0]), [0x8000; 8]);

        let mut c = case(&[0xc5, 0xf5, 0xf5, 0xc2]); // vpmaddwd
        c.xmm[1] = pack_u16([1, 2, 3, 4, 5, 6, 7, 8]);
        c.xmm[2] = pack_u16([10, 20, 30, 40, 1, 1, 2, 2]);
        hi_in[1] = pack_u16([2, 3, 4, 5, 0, 0, 0, 0]);
        hi_in[2] = pack_u16([6, 7, 8, 9, 0, 0, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [50, 250, 11, 30]);
        assert_eq!(unpack_u32(hi[0]), [33, 77, 0, 0]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x04, 0xc2]); // vpmaddubsw
        c.xmm[1] = u128::from_le_bytes([200, 100, 10, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        c.xmm[2] = u128::from_le_bytes([1, 0xff, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        hi_in[1] = u128::from_le_bytes([255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        hi_in[2] = u128::from_le_bytes([127, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0])[0..2], [100, 110]);
        assert_eq!(unpack_u16(hi[0])[0], 0x7fff); // saturates at i16::MAX

        // vpshufb, vpalignr, vphaddw, vphsubd, vphaddsw, vpabsb, vpsignd, vpsadbw, vpavgb, vpminsd, vpmaxud, vpackssdw, vpackusdw, vpunpcklbw
        let mut c = case(&[0xc4, 0xe2, 0x75, 0x00, 0xc2]); // vpshufb
        c.xmm[1] = u128::from_le_bytes(core::array::from_fn(|i| i as u8 + 1));
        hi_in[1] = u128::from_le_bytes(core::array::from_fn(|i| i as u8 + 17));
        c.xmm[2] = u128::from_le_bytes([15, 0, 0x80, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        hi_in[2] = u128::from_le_bytes([0, 15, 0x80, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(&s.xmm[0].to_le_bytes()[..4], &[16, 1, 0, 4]);
        assert_eq!(&hi[0].to_le_bytes()[..4], &[17, 32, 0, 18]);

        let mut c = case(&[0xc4, 0xe3, 0x75, 0x0f, 0xc2, 0x05]); // vpalignr imm=5
        c.xmm[1] = u128::from_le_bytes(core::array::from_fn(|i| 100 + i as u8));
        c.xmm[2] = u128::from_le_bytes(core::array::from_fn(|i| i as u8));
        hi_in[1] = u128::from_le_bytes(core::array::from_fn(|i| 200 + i as u8));
        hi_in[2] = u128::from_le_bytes(core::array::from_fn(|i| 50 + i as u8));
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(&s.xmm[0].to_le_bytes()[..3], &[5, 6, 7]);
        assert_eq!(&s.xmm[0].to_le_bytes()[11..14], &[100, 101, 102]);
        assert_eq!(&hi[0].to_le_bytes()[..3], &[55, 56, 57]);
        assert_eq!(&hi[0].to_le_bytes()[11..14], &[200, 201, 202]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x01, 0xc2]); // vphaddw
        c.xmm[1] = pack_u16([1, 2, 3, 4, 5, 6, 7, 8]);
        c.xmm[2] = pack_u16([10, 20, 30, 40, 50, 60, 70, 80]);
        hi_in[1] = pack_u16([2, 2, 3, 3, 4, 4, 5, 5]);
        hi_in[2] = pack_u16([6, 6, 7, 7, 8, 8, 9, 9]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0]), [3, 7, 11, 15, 30, 70, 110, 150]);
        assert_eq!(unpack_u16(hi[0]), [4, 6, 8, 10, 12, 14, 16, 18]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x06, 0xc2]); // vphsubd
        c.xmm[1] = pack_u32([10, 3, 20, 5]);
        c.xmm[2] = pack_u32([100, 40, 8, 1]);
        hi_in[1] = pack_u32([50, 10, 60, 20]);
        hi_in[2] = pack_u32([70, 30, 80, 40]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [7, 15, 60, 7]);
        assert_eq!(unpack_u32(hi[0]), [40, 40, 40, 40]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x03, 0xc2]); // vphaddsw
        c.xmm[1] = pack_u16([0x7fff, 1, 0x8000, 0xffff, 0, 0, 0, 0]);
        c.xmm[2] = pack_u16([1, 2, 0, 0, 0, 0, 0, 0]);
        hi_in[1] = pack_u16([0x7000, 0x2000, 0, 0, 0, 0, 0, 0]);
        hi_in[2] = 0;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0])[0..5], [0x7fff, 0x8000, 0, 0, 3]);
        assert_eq!(unpack_u16(hi[0])[0], 0x7fff);

        let mut c = case(&[0xc4, 0xe2, 0x7d, 0x1c, 0xc1]); // vpabsb
        c.xmm[1] =
            u128::from_le_bytes([0xff, 0x80, 0x7f, 0, 0xfe, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        hi_in[1] = u128::from_le_bytes([0xf6, 0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(&s.xmm[0].to_le_bytes()[..6], &[1, 0x80, 0x7f, 0, 2, 1]);
        assert_eq!(&hi[0].to_le_bytes()[..2], &[10, 5]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x0a, 0xc2]); // vpsignd
        c.xmm[1] = pack_u32([10, 20, 30, (-40i32) as u32]);
        c.xmm[2] = pack_u32([1, 0, (-1i32) as u32, (-5i32) as u32]);
        hi_in[1] = pack_u32([5, 6, 7, 8]);
        hi_in[2] = pack_u32([(-1i32) as u32, 0, 9, (-2i32) as u32]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [10, 0, (-30i32) as u32, 40]);
        assert_eq!(unpack_u32(hi[0]), [(-5i32) as u32, 0, 7, (-8i32) as u32]);

        let mut c = case(&[0xc5, 0xf5, 0xf6, 0xc2]); // vpsadbw
        c.xmm[1] = u128::from_le_bytes([10; 16]);
        c.xmm[2] = u128::from_le_bytes([7; 16]);
        hi_in[1] = u128::from_le_bytes([1; 16]);
        hi_in[2] = u128::from_le_bytes([5; 16]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u64(s.xmm[0]), [24, 24]);
        assert_eq!(unpack_u64(hi[0]), [32, 32]);

        let mut c = case(&[0xc5, 0xf5, 0xe0, 0xc2]); // vpavgb
        c.xmm[1] = u128::from_le_bytes([10; 16]);
        c.xmm[2] = u128::from_le_bytes([11; 16]);
        hi_in[1] = u128::from_le_bytes([254; 16]);
        hi_in[2] = u128::from_le_bytes([255; 16]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(s.xmm[0].to_le_bytes()[0], 11);
        assert_eq!(hi[0].to_le_bytes()[0], 255);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x39, 0xc2]); // vpminsd
        c.xmm[1] = pack_u32([(-5i32) as u32, 10, 0, (-100i32) as u32]);
        c.xmm[2] = pack_u32([5, 3, (-1i32) as u32, (-50i32) as u32]);
        hi_in[1] = pack_u32([1, 2, 3, 4]);
        hi_in[2] = pack_u32([4, 3, 2, 1]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            unpack_u32(s.xmm[0]),
            [(-5i32) as u32, 3, (-1i32) as u32, (-100i32) as u32]
        );
        assert_eq!(unpack_u32(hi[0]), [1, 2, 2, 1]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x3f, 0xc2]); // vpmaxud
        c.xmm[1] = pack_u32([0xffff_ffff, 10, 0, 5]);
        c.xmm[2] = pack_u32([5, 20, 1, 5]);
        hi_in[1] = pack_u32([100, 200, 300, 400]);
        hi_in[2] = pack_u32([400, 300, 200, 100]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [0xffff_ffff, 20, 1, 5]);
        assert_eq!(unpack_u32(hi[0]), [400, 300, 300, 400]);

        let mut c = case(&[0xc5, 0xf5, 0x6b, 0xc2]); // vpackssdw
        c.xmm[1] = pack_u32([1, 40_000, (-40_000i32) as u32, (-2i32) as u32]);
        c.xmm[2] = pack_u32([3, 4, 5, 6]);
        hi_in[1] = pack_u32([7, 8, 9, 10]);
        hi_in[2] = pack_u32([11, 12, 13, 14]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            unpack_u16(s.xmm[0]),
            [1, 0x7fff, 0x8000, 0xfffe, 3, 4, 5, 6]
        );
        assert_eq!(unpack_u16(hi[0]), [7, 8, 9, 10, 11, 12, 13, 14]);

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x2b, 0xc2]); // vpackusdw
        c.xmm[1] = pack_u32([1, 70_000, (-5i32) as u32, 2]);
        c.xmm[2] = pack_u32([3, 4, 5, 6]);
        hi_in[1] = pack_u32([7, 8, 9, 10]);
        hi_in[2] = pack_u32([11, 12, 13, 14]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u16(s.xmm[0]), [1, 0xffff, 0, 2, 3, 4, 5, 6]);
        assert_eq!(unpack_u16(hi[0]), [7, 8, 9, 10, 11, 12, 13, 14]);

        let mut c = case(&[0xc5, 0xf5, 0x60, 0xc2]); // vpunpcklbw
        c.xmm[1] = u128::from_le_bytes(core::array::from_fn(|i| i as u8));
        c.xmm[2] = u128::from_le_bytes(core::array::from_fn(|i| 100 + i as u8));
        hi_in[1] = u128::from_le_bytes(core::array::from_fn(|i| 20 + i as u8));
        hi_in[2] = u128::from_le_bytes(core::array::from_fn(|i| 120 + i as u8));
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(&s.xmm[0].to_le_bytes()[..6], &[0, 100, 1, 101, 2, 102]);
        assert_eq!(&hi[0].to_le_bytes()[..6], &[20, 120, 21, 121, 22, 122]);

        // vroundps, vhaddps, vhsubpd 256-bit
        let mut c = case(&[0xc4, 0xe3, 0x7d, 0x08, 0xc1, 0x01]); // vroundps imm=1 (floor)
        c.xmm[1] = pack_f32([1.7, -1.2, 2.5, -2.5]);
        hi_in[1] = pack_f32([0.1, -0.1, 3.9, -3.9]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f32(s.xmm[0]), [1.0, -2.0, 2.0, -3.0]);
        assert_eq!(unpack_f32(hi[0]), [0.0, -1.0, 3.0, -4.0]);

        let mut c = case(&[0xc5, 0xf7, 0x7c, 0xc2]); // vhaddps
        c.xmm[1] = pack_f32([1.0, 2.0, 3.0, 4.0]);
        c.xmm[2] = pack_f32([5.0, 6.0, 7.0, 8.0]);
        hi_in[1] = pack_f32([10.0, 20.0, 30.0, 40.0]);
        hi_in[2] = pack_f32([50.0, 60.0, 70.0, 80.0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f32(s.xmm[0]), [3.0, 7.0, 11.0, 15.0]);
        assert_eq!(unpack_f32(hi[0]), [30.0, 70.0, 110.0, 150.0]);

        let mut c = case(&[0xc5, 0xf5, 0x7d, 0xc2]); // vhsubpd
        c.xmm[1] = pack_f64([10.0, 3.0]);
        c.xmm[2] = pack_f64([20.0, 5.0]);
        hi_in[1] = pack_f64([30.0, 10.0]);
        hi_in[2] = pack_f64([40.0, 15.0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f64(s.xmm[0]), [7.0, 15.0]);
        assert_eq!(unpack_f64(hi[0]), [20.0, 25.0]);

        // FP gathers (vgatherdps, vgatherdpd, vgatherqps, vgatherqpd) & remaining maskmovs
        let mut c = case(&[0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x8b]); // vgatherdps ymm0, [rbx+ymm1*4], ymm2
        c.gpr[RBX] = MEM_BASE + 0x100;
        for k in 0..8usize {
            c.mem[0x100 + k * 4..0x104 + k * 4].copy_from_slice(&((k as f32) + 0.5).to_le_bytes());
        }
        c.xmm[1] = pack_u32([7, 5, 3, 1]);
        hi_in[1] = pack_u32([6, 4, 2, 0]);
        c.xmm[2] = pack_u32([0x8000_0000; 4]);
        hi_in[2] = pack_u32([0x8000_0000; 4]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f32(s.xmm[0]), [7.5, 5.5, 3.5, 1.5]);
        assert_eq!(unpack_f32(hi[0]), [6.5, 4.5, 2.5, 0.5]);
        assert_eq!((s.xmm[2], hi[2]), (0, 0));

        let mut c = case(&[0xc4, 0xe2, 0xed, 0x92, 0x04, 0xcb]); // vgatherdpd ymm0, [rbx+xmm1*8], ymm2
        c.gpr[RBX] = MEM_BASE + 0x100;
        for k in 0..4usize {
            c.mem[0x100 + k * 8..0x108 + k * 8].copy_from_slice(&((k as f64) + 1.25).to_le_bytes());
        }
        c.xmm[1] = pack_u32([3, 1, 2, 0]);
        c.xmm[2] = pack_u64([1 << 63; 2]);
        hi_in[2] = pack_u64([1 << 63; 2]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f64(s.xmm[0]), [4.25, 2.25]);
        assert_eq!(unpack_f64(hi[0]), [3.25, 1.25]);

        let mut c = case(&[0xc4, 0xe2, 0x6d, 0x93, 0x04, 0x8b]); // vgatherqps xmm0, [rbx+ymm1*4], xmm2
        c.gpr[RBX] = MEM_BASE + 0x100;
        for k in 0..4usize {
            c.mem[0x100 + k * 4..0x104 + k * 4].copy_from_slice(&((k as f32) + 10.0).to_le_bytes());
        }
        c.xmm[1] = pack_u64([3, 1]);
        hi_in[1] = pack_u64([2, 0]);
        c.xmm[2] = pack_u32([0x8000_0000; 4]);
        hi_in[0] = 0xdead;
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f32(s.xmm[0]), [13.0, 11.0, 12.0, 10.0]);
        assert_eq!(hi[0], 0);

        let mut c = case(&[0xc4, 0xe2, 0xed, 0x93, 0x04, 0xcb]); // vgatherqpd ymm0, [rbx+ymm1*8], ymm2
        c.gpr[RBX] = MEM_BASE + 0x100;
        for k in 0..4usize {
            c.mem[0x100 + k * 8..0x108 + k * 8].copy_from_slice(&((k as f64) + 20.5).to_le_bytes());
        }
        c.xmm[1] = pack_u64([2, 0]);
        hi_in[1] = pack_u64([3, 1]);
        c.xmm[2] = pack_u64([1 << 63; 2]);
        hi_in[2] = pack_u64([1 << 63; 2]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f64(s.xmm[0]), [22.5, 20.5]);
        assert_eq!(unpack_f64(hi[0]), [23.5, 21.5]);

        // vmaskmovpd load/store & vpmaskmovd load & vpmaskmovq store
        let mut c = case(&[0xc4, 0xe2, 0x75, 0x2d, 0x03]); // vmaskmovpd load
        c.gpr[RBX] = MEM_BASE + 0x200;
        c.mem[0x200..0x210].copy_from_slice(&pack_f64([1.5, 2.5]).to_le_bytes());
        c.mem[0x210..0x220].copy_from_slice(&pack_f64([3.5, 4.5]).to_le_bytes());
        c.xmm[1] = pack_u64([1 << 63, 0]);
        hi_in[1] = pack_u64([0, 1 << 63]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_f64(s.xmm[0]), [1.5, 0.0]);
        assert_eq!(unpack_f64(hi[0]), [0.0, 4.5]);

        let mut c = case(&[0xc4, 0xe2, 0xf5, 0x8e, 0x03]); // vpmaskmovq store
        c.gpr[RBX] = MEM_BASE + 0x200;
        c.mem[0x200..0x220].fill(0x55);
        c.xmm[0] = pack_u64([0x1111_2222_3333_4444, 0xaaaa_bbbb_cccc_dddd]);
        hi_in[0] = pack_u64([0x5555_6666_7777_8888, 0x9999_0000_1111_2222]);
        c.xmm[1] = pack_u64([0, 1 << 63]);
        hi_in[1] = pack_u64([1 << 63, 0]);
        let (_, s, _) = run_avx(&mut f, &c, hi_in);
        assert_eq!(
            unpack_u64(u128::from_le_bytes(s.mem[0x200..0x210].try_into().unwrap())),
            [0x5555_5555_5555_5555, 0xaaaa_bbbb_cccc_dddd]
        );
        assert_eq!(
            unpack_u64(u128::from_le_bytes(s.mem[0x210..0x220].try_into().unwrap())),
            [0x5555_6666_7777_8888, 0x5555_5555_5555_5555]
        );

        let mut c = case(&[0xc4, 0xe2, 0x75, 0x8c, 0x03]); // vpmaskmovd load
        c.gpr[RBX] = MEM_BASE + 0x200;
        c.mem[0x200..0x210].copy_from_slice(&pack_u32([10, 20, 30, 40]).to_le_bytes());
        c.mem[0x210..0x220].copy_from_slice(&pack_u32([50, 60, 70, 80]).to_le_bytes());
        c.xmm[1] = pack_u32([0, 0x8000_0000, 0, 0x8000_0000]);
        hi_in[1] = pack_u32([0x8000_0000, 0, 0x8000_0000, 0]);
        let (_, s, hi) = run_avx(&mut f, &c, hi_in);
        assert_eq!(unpack_u32(s.xmm[0]), [0, 20, 0, 40]);
        assert_eq!(unpack_u32(hi[0]), [50, 0, 70, 0]);
    }
}

#[test]
fn avx2_fma_inner_loop_bench_vs_sse() {
    use std::time::Instant;

    // 4096 floats (16 KiB) accumulated over passes.
    // 1-accumulator AVX2+FMA: 8 floats/iter (512 iters/pass)
    #[rustfmt::skip]
    let avx_1acc: [u8; 33] = [
        // outer:
        0x48, 0x89, 0xf7,             // mov rdi, rsi
        0xb9, 0x00, 0x02, 0x00, 0x00, // mov ecx, 512
        // inner (offset 8, len 19):
        0xc5, 0xfc, 0x28, 0x17,       // vmovaps ymm2, [rdi]
        0xc4, 0xe2, 0x75, 0xb8, 0xc2, // vfmadd231ps ymm0, ymm1, ymm2
        0x48, 0x83, 0xc7, 0x20,       // add rdi, 32
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xed,                   // jnz -19 -> 8
        0x48, 0x83, 0xea, 0x01,       // sub rdx, 1
        0x75, 0xdf,                   // jnz -33 -> 0
    ];

    // 1-accumulator 128-bit SSE: 4 floats/iter (1024 iters/pass)
    #[rustfmt::skip]
    let sse_1acc: [u8; 33] = [
        0x48, 0x89, 0xf7,             // mov rdi, rsi
        0xb9, 0x00, 0x04, 0x00, 0x00, // mov ecx, 1024
        0x0f, 0x28, 0x17,             // movaps xmm2, [rdi]
        0x0f, 0x59, 0xd1,             // mulps xmm2, xmm1
        0x0f, 0x58, 0xc2,             // addps xmm0, xmm2
        0x48, 0x83, 0xc7, 0x10,       // add rdi, 16
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xed,                   // jnz -19 -> 8
        0x48, 0x83, 0xea, 0x01,       // sub rdx, 1
        0x75, 0xdf,                   // jnz -33 -> 0
    ];

    // 2-accumulator AVX2+FMA: 16 floats/iter (256 iters/pass) — hides 4-cycle fmla latency!
    #[rustfmt::skip]
    let avx_2acc: [u8; 43] = [
        0x48, 0x89, 0xf7,                   // mov rdi, rsi
        0xb9, 0x00, 0x01, 0x00, 0x00,       // mov ecx, 256
        // inner (offset 8, len 29):
        0xc5, 0xfc, 0x28, 0x17,             // vmovaps ymm2, [rdi]
        0xc5, 0xfc, 0x28, 0x5f, 0x20,       // vmovaps ymm3, [rdi + 32]
        0xc4, 0xe2, 0x75, 0xb8, 0xc2,       // vfmadd231ps ymm0, ymm1, ymm2
        0xc4, 0xe2, 0x75, 0xb8, 0xe3,       // vfmadd231ps ymm4, ymm1, ymm3
        0x48, 0x83, 0xc7, 0x40,             // add rdi, 64
        0x48, 0x83, 0xe9, 0x01,             // sub rcx, 1
        0x75, 0xe3,                         // jnz -29 -> 8
        0x48, 0x83, 0xea, 0x01,             // sub rdx, 1
        0x75, 0xd5,                         // jnz -43 -> 0
    ];

    // 2-accumulator 128-bit SSE: 8 floats/iter (512 iters/pass)
    #[rustfmt::skip]
    let sse_2acc: [u8; 43] = [
        0x48, 0x89, 0xf7,                   // mov rdi, rsi
        0xb9, 0x00, 0x02, 0x00, 0x00,       // mov ecx, 512
        // inner (offset 8, len 29):
        0x0f, 0x28, 0x17,                   // movaps xmm2, [rdi]
        0x0f, 0x28, 0x5f, 0x10,             // movaps xmm3, [rdi + 16]
        0x0f, 0x59, 0xd1,                   // mulps xmm2, xmm1
        0x0f, 0x59, 0xd9,                   // mulps xmm3, xmm1
        0x0f, 0x58, 0xc2,                   // addps xmm0, xmm2
        0x0f, 0x58, 0xe3,                   // addps xmm4, xmm3
        0x48, 0x83, 0xc7, 0x20,             // add rdi, 32
        0x48, 0x83, 0xe9, 0x01,             // sub rcx, 1
        0x75, 0xe3,                         // jnz -29 -> 8
        0x48, 0x83, 0xea, 0x01,             // sub rdx, 1
        0x75, 0xd5,                         // jnz -43 -> 0
    ];

    let loop_opts = Options {
        avx: true,
        fuel_poll: false,
        in_region_loops: true,
        ..Options::default()
    };
    let c1 = armor_core::translate(&avx_1acc[8..27], CODE_BASE + 8, &loop_opts).unwrap();
    let c2 = armor_core::translate(&avx_2acc[8..37], CODE_BASE + 8, &loop_opts).unwrap();
    assert_eq!(c1.spills, 0, "1-acc AVX2+FMA inner loop must have 0 spills");
    assert_eq!(c2.spills, 0, "2-acc AVX2+FMA inner loop must have 0 spills");

    let mut mem = vec![0u8; 0x4000];
    for i in 0..4096usize {
        let v = (((i % 2) + 1) as f32) * 0.5;
        mem[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    let passes: u64 = if cfg!(debug_assertions) { 50 } else { 8000 };
    let (_g, mut f) = armor_with(loop_opts);
    let mut hi_in = [0u128; 16];
    hi_in[1] = pack_f32([2.0; 4]);

    let bench_pair = |f: &mut Armor, label: &str, avx: &[u8], sse: &[u8]| {
        let mut c_avx = case(avx);
        c_avx.mem = mem.clone();
        c_avx.gpr[6] = MEM_BASE;
        c_avx.gpr[RDX] = passes;
        c_avx.xmm[1] = pack_f32([2.0; 4]);
        let (st, _, _) = run_avx(f, &c_avx, hi_in);
        assert_eq!(st, Stop::Done);
        let t0 = Instant::now();
        let (st, s_avx, hi_avx) = run_avx_cached(f, &c_avx, hi_in);
        let avx_dt = t0.elapsed();
        assert_eq!(st, Stop::Done);

        let mut c_sse = case(sse);
        c_sse.mem = mem.clone();
        c_sse.gpr[6] = MEM_BASE;
        c_sse.gpr[RDX] = passes;
        c_sse.xmm[1] = pack_f32([2.0; 4]);
        let (st, _, _) = run_avx(f, &c_sse, [0; 16]);
        assert_eq!(st, Stop::Done);
        let t1 = Instant::now();
        let (st, s_sse, _) = run_avx_cached(f, &c_sse, [0; 16]);
        let sse_dt = t1.elapsed();
        assert_eq!(st, Stop::Done);

        let avx_sum: f32 = unpack_f32(s_avx.xmm[0]).iter().sum::<f32>()
            + unpack_f32(hi_avx[0]).iter().sum::<f32>()
            + unpack_f32(s_avx.xmm[4]).iter().sum::<f32>()
            + unpack_f32(hi_avx[4]).iter().sum::<f32>();
        let sse_sum: f32 = unpack_f32(s_sse.xmm[0]).iter().sum::<f32>()
            + unpack_f32(s_sse.xmm[4]).iter().sum::<f32>();
        assert!(
            (avx_sum - sse_sum).abs() < 1e-1,
            "{label}: AVX2 sum ({avx_sum}) vs SSE sum ({sse_sum})"
        );
        let flops = (passes as f64) * 4096.0 * 2.0;
        let avx_gf = flops / avx_dt.as_secs_f64() / 1e9;
        let sse_gf = flops / sse_dt.as_secs_f64() / 1e9;
        eprintln!(
            "{label} ({passes} passes, 0 spills): AVX2+FMA {:.2} ms ({avx_gf:.2} GFLOP/s) vs SSE {:.2} ms ({sse_gf:.2} GFLOP/s) -> {:.2}x",
            avx_dt.as_secs_f64() * 1e3,
            sse_dt.as_secs_f64() * 1e3,
            sse_dt.as_secs_f64() / avx_dt.as_secs_f64()
        );
    };

    bench_pair(&mut f, "1-acc streaming", &avx_1acc, &sse_1acc);
    bench_pair(&mut f, "2-acc streaming", &avx_2acc, &sse_2acc);
}

#[test]
fn rosetta_differential_bmi_avx2_fma3_f16c() {
    use armor_oracle::Executor;
    use armor_oracle::process::Process;

    let mut ros = Process::rosetta().expect("rosetta oracle");
    let (_g, mut f) = armor_with(Options {
        avx: true,
        denormal_flag: true,
        ..Options::default()
    });

    let mut rng = 0x2026_1211_cafe_babe_u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. BMI1 & BMI2: 26 encodings (32-bit + 64-bit) × 8 edge/random cases vs Rosetta 2!
    // Flag mask: defined flags only (SF=0x80, ZF=0x40, CF=0x01, OF=0x800, PF=0x04, AF=0x10).
    const ALL_FLAGS: u64 = 0x8d5;
    const SF_ZF_CF_OF: u64 = 0x8c1;
    const ZF_CF_OF: u64 = 0x841;
    let bmi_ops: &[(&str, &[u8], u64)] = &[
        ("andn32", &[0xc4, 0xe2, 0x70, 0xf2, 0xc2], SF_ZF_CF_OF),
        ("andn64", &[0xc4, 0xe2, 0xf0, 0xf2, 0xc2], SF_ZF_CF_OF),
        ("bextr32", &[0xc4, 0xe2, 0x68, 0xf7, 0xc1], ZF_CF_OF),
        ("bextr64", &[0xc4, 0xe2, 0xe8, 0xf7, 0xc1], ZF_CF_OF),
        ("blsi32", &[0xc4, 0xe2, 0x78, 0xf3, 0xd9], SF_ZF_CF_OF),
        ("blsi64", &[0xc4, 0xe2, 0xf8, 0xf3, 0xd9], SF_ZF_CF_OF),
        ("blsmsk32", &[0xc4, 0xe2, 0x78, 0xf3, 0xd1], SF_ZF_CF_OF),
        ("blsmsk64", &[0xc4, 0xe2, 0xf8, 0xf3, 0xd1], SF_ZF_CF_OF),
        ("blsr32", &[0xc4, 0xe2, 0x78, 0xf3, 0xc9], SF_ZF_CF_OF),
        ("blsr64", &[0xc4, 0xe2, 0xf8, 0xf3, 0xc9], SF_ZF_CF_OF),
        ("bzhi32", &[0xc4, 0xe2, 0x68, 0xf5, 0xc1], SF_ZF_CF_OF),
        ("bzhi64", &[0xc4, 0xe2, 0xe8, 0xf5, 0xc1], SF_ZF_CF_OF),
        ("mulx32", &[0xc4, 0xe2, 0x73, 0xf6, 0xc3], ALL_FLAGS),
        ("mulx64", &[0xc4, 0xe2, 0xf3, 0xf6, 0xc3], ALL_FLAGS),
        ("pdep32", &[0xc4, 0xe2, 0x73, 0xf5, 0xc2], ALL_FLAGS),
        ("pdep64", &[0xc4, 0xe2, 0xf3, 0xf5, 0xc2], ALL_FLAGS),
        ("pext32", &[0xc4, 0xe2, 0x72, 0xf5, 0xc2], ALL_FLAGS),
        ("pext64", &[0xc4, 0xe2, 0xf2, 0xf5, 0xc2], ALL_FLAGS),
        ("rorx32", &[0xc4, 0xe3, 0x7b, 0xf0, 0xc1, 13], ALL_FLAGS),
        ("rorx64", &[0xc4, 0xe3, 0xfb, 0xf0, 0xc1, 37], ALL_FLAGS),
        ("shlx32", &[0xc4, 0xe2, 0x69, 0xf7, 0xc1], ALL_FLAGS),
        ("shlx64", &[0xc4, 0xe2, 0xe9, 0xf7, 0xc1], ALL_FLAGS),
        ("shrx32", &[0xc4, 0xe2, 0x6b, 0xf7, 0xc1], ALL_FLAGS),
        ("shrx64", &[0xc4, 0xe2, 0xeb, 0xf7, 0xc1], ALL_FLAGS),
        ("sarx32", &[0xc4, 0xe2, 0x6a, 0xf7, 0xc1], ALL_FLAGS),
        ("sarx64", &[0xc4, 0xe2, 0xea, 0xf7, 0xc1], ALL_FLAGS),
    ];
    let edge_vals: [u64; 8] = [
        0,
        1,
        u64::MAX,
        0x8000_0000_8000_0000,
        0x0000_0000_7fff_ffff,
        0x5555_aaaa_3333_cccc,
        0x0000_0000_0000_0040,
        0xdead_beef_cafe_babe,
    ];
    for &(name, code, flag_mask) in bmi_ops {
        for i in 0..8usize {
            let mut c = case(code);
            c.gpr[RAX] = next_u64();
            c.gpr[RCX] = if i < 4 { edge_vals[i] } else { next_u64() };
            c.gpr[RDX] = if i < 4 {
                edge_vals[(i + 3) % 8]
            } else {
                next_u64()
            };
            c.gpr[RBX] = if i < 4 {
                edge_vals[(i + 5) % 8]
            } else {
                next_u64()
            };
            c.rflags = 0x202 | ((next_u64() & 0x8d5) & !0x200);
            let ros_out = ros.run(&c);
            let Ok(rs) = ros_out else {
                panic!("rosetta failed on {name} case {i}: {ros_out:?}");
            };
            let (st, fs, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(st, Stop::Done, "armor failed on {name} case {i}");
            assert_eq!(fs.gpr, rs.gpr, "{name} case {i} GPR mismatch");
            assert_eq!(
                fs.rflags & flag_mask,
                rs.rflags & flag_mask,
                "{name} case {i} RFLAGS mismatch: armor={:#x} rosetta={:#x}",
                fs.rflags,
                rs.rflags
            );
        }
    }

    // 2. 256-bit AVX / AVX2 / FMA3 / F16C vs Rosetta 2 via memory-wrapped YMM harness!
    // Prologue loads ymm0..2 from [rbx+0..96]; epilogue stores ymm0 to [rbx+96] + vzeroupper.
    const PROLOGUE: &[u8] = &[
        0xc5, 0xfe, 0x6f, 0x03, // vmovdqu ymm0, [rbx]
        0xc5, 0xfe, 0x6f, 0x4b, 0x20, // vmovdqu ymm1, [rbx+32]
        0xc5, 0xfe, 0x6f, 0x53, 0x40, // vmovdqu ymm2, [rbx+64]
    ];
    const EPILOGUE: &[u8] = &[
        0xc5, 0xfe, 0x7f, 0x43, 0x60, // vmovdqu [rbx+96], ymm0
        0xc5, 0xf8, 0x77, // vzeroupper
    ];

    // Special float pools so we hammer normal, subnormal, Inf, -0.0, QNaN, SNaN!
    let f32_pool: [u32; 16] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // 1.0
        0xbf80_0000, // -1.0
        0x4049_0fdb, // pi
        0xc120_0000, // -10.0
        0x0000_0001, // min subnormal
        0x807f_ffff, // -max subnormal
        0x7f7f_ffff, // max normal
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0001, // +QNaN
        0xffc0_0002, // -QNaN
        0x7f80_0003, // +SNaN
        0x3e20_0000, // 0.15625
        0x477f_e000, // 65504.0 (f16 max)
    ];
    let f64_pool: [u64; 12] = [
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x4009_21fb_5444_2d18,
        0x0000_0000_0000_0001,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0xfff8_0000_0000_0002,
        0x7ff0_0000_0000_0003,
        0x4330_0000_0000_0001,
    ];

    // (name, bytes, mode: 0=int, 1=f32, 2=f64, 3=f16, check_mxcsr)
    let avx_ops: &[(&str, &[u8], u8, bool)] = &[
        ("vaddps", &[0xc5, 0xf4, 0x58, 0xc2], 1, true),
        ("vsubpd", &[0xc5, 0xf5, 0x5c, 0xc2], 2, true),
        ("vmulps", &[0xc5, 0xf4, 0x59, 0xc2], 1, true),
        ("vdivpd", &[0xc5, 0xf5, 0x5e, 0xc2], 2, true),
        ("vsqrtps", &[0xc5, 0xfc, 0x51, 0xc1], 1, true),
        ("vminps", &[0xc5, 0xf4, 0x5d, 0xc2], 1, true),
        ("vmaxpd", &[0xc5, 0xf5, 0x5f, 0xc2], 2, true),
        ("vfmadd132ps", &[0xc4, 0xe2, 0x75, 0x98, 0xc2], 1, true),
        ("vfmadd213ps", &[0xc4, 0xe2, 0x75, 0xa8, 0xc2], 1, true),
        ("vfmadd231ps", &[0xc4, 0xe2, 0x75, 0xb8, 0xc2], 1, true),
        ("vfmsub231pd", &[0xc4, 0xe2, 0xf5, 0xba, 0xc2], 2, true),
        ("vfnmadd231ps", &[0xc4, 0xe2, 0x75, 0xbc, 0xc2], 1, true),
        ("vfnmsub213pd", &[0xc4, 0xe2, 0xf5, 0xae, 0xc2], 2, true),
        ("vfmaddsub231ps", &[0xc4, 0xe2, 0x75, 0xb6, 0xc2], 1, true),
        ("vfmsubadd132pd", &[0xc4, 0xe2, 0xf5, 0x97, 0xc2], 2, true),
        ("vcvtph2ps", &[0xc4, 0xe2, 0x7d, 0x13, 0xc1], 3, false),
        (
            "vcvtps2ph_rne",
            &[0xc4, 0xe3, 0x7d, 0x1d, 0xc8, 0x00],
            1,
            false,
        ),
        (
            "vcvtps2ph_rd",
            &[0xc4, 0xe3, 0x7d, 0x1d, 0xc8, 0x01],
            1,
            false,
        ),
        (
            "vcvtps2ph_ru",
            &[0xc4, 0xe3, 0x7d, 0x1d, 0xc8, 0x02],
            1,
            false,
        ),
        (
            "vcvtps2ph_rz",
            &[0xc4, 0xe3, 0x7d, 0x1d, 0xc8, 0x03],
            1,
            false,
        ),
        (
            "vcvtps2ph_mxcsr",
            &[0xc4, 0xe3, 0x7d, 0x1d, 0xc8, 0x04],
            1,
            false,
        ),
        ("vcvtpd2ps", &[0xc5, 0xfd, 0x5a, 0xc1], 2, true),
        ("vcvtps2pd", &[0xc5, 0xfc, 0x5a, 0xc1], 1, true),
        ("vcvtdq2ps", &[0xc5, 0xfc, 0x5b, 0xc1], 0, true),
        ("vcvttps2dq", &[0xc5, 0xfe, 0x5b, 0xc1], 1, true),
        ("vcvtps2dq", &[0xc5, 0xfd, 0x5b, 0xc1], 1, true),
        ("vpermd", &[0xc4, 0xe2, 0x75, 0x36, 0xc2], 0, true),
        ("vpermq", &[0xc4, 0xe3, 0xfd, 0x00, 0xc1, 0x39], 0, true),
        ("vperm2i128", &[0xc4, 0xe3, 0x75, 0x46, 0xc2, 0x21], 0, true),
        ("vpermilps_var", &[0xc4, 0xe2, 0x75, 0x0c, 0xc2], 0, true),
        ("vpermilpd_var", &[0xc4, 0xe2, 0x75, 0x0d, 0xc2], 0, true),
        (
            "vpermilps_imm",
            &[0xc4, 0xe3, 0x7d, 0x04, 0xc1, 0xb1],
            0,
            true,
        ),
        (
            "vpermilpd_imm",
            &[0xc4, 0xe3, 0x7d, 0x05, 0xc1, 0x05],
            0,
            true,
        ),
        ("vpsllvd", &[0xc4, 0xe2, 0x75, 0x47, 0xc2], 0, true),
        ("vpsrlvd", &[0xc4, 0xe2, 0x75, 0x45, 0xc2], 0, true),
        ("vpsravd", &[0xc4, 0xe2, 0x75, 0x46, 0xc2], 0, true),
        ("vpsllvq", &[0xc4, 0xe2, 0xf5, 0x47, 0xc2], 0, true),
        ("vpsrlvq", &[0xc4, 0xe2, 0xf5, 0x45, 0xc2], 0, true),
        ("vpshufb", &[0xc4, 0xe2, 0x75, 0x00, 0xc2], 0, true),
        ("vpalignr", &[0xc4, 0xe3, 0x75, 0x0f, 0xc2, 0x0b], 0, true),
        ("vpmaddubsw", &[0xc4, 0xe2, 0x75, 0x04, 0xc2], 0, true),
        ("vpmulhrsw", &[0xc4, 0xe2, 0x75, 0x0b, 0xc2], 0, true),
        ("vpmulld", &[0xc4, 0xe2, 0x75, 0x40, 0xc2], 0, true),
        ("vpmuldq", &[0xc4, 0xe2, 0x75, 0x28, 0xc2], 0, true),
        ("vphaddsw", &[0xc4, 0xe2, 0x75, 0x03, 0xc2], 0, true),
        ("vphsubd", &[0xc4, 0xe2, 0x75, 0x06, 0xc2], 0, true),
        ("vpabsd", &[0xc4, 0xe2, 0x7d, 0x1e, 0xc1], 0, true),
        ("vpsignw", &[0xc4, 0xe2, 0x75, 0x09, 0xc2], 0, true),
        ("vpmovsxbw", &[0xc4, 0xe2, 0x7d, 0x20, 0xc1], 0, true),
        ("vpmovsxbd", &[0xc4, 0xe2, 0x7d, 0x21, 0xc1], 0, true),
        ("vpmovsxwd", &[0xc4, 0xe2, 0x7d, 0x23, 0xc1], 0, true),
        ("vpmovzxdq", &[0xc4, 0xe2, 0x7d, 0x35, 0xc1], 0, true),
        ("vroundps", &[0xc4, 0xe3, 0x7d, 0x08, 0xc1, 0x02], 1, true),
        ("vhaddps", &[0xc5, 0xf7, 0x7c, 0xc2], 1, true),
        ("vaddsubpd", &[0xc5, 0xf5, 0xd0, 0xc2], 2, true),
        ("vaddsubps", &[0xc5, 0xf7, 0xd0, 0xc2], 1, true),
        ("vaddsubps128", &[0xc5, 0xf3, 0xd0, 0xc2], 1, true),
        ("vaddsubpd128", &[0xc5, 0xf1, 0xd0, 0xc2], 2, true),
        ("vdpps", &[0xc4, 0xe3, 0x75, 0x40, 0xc2, 0xf5], 1, true),
        ("vblendvps", &[0xc4, 0xe3, 0x75, 0x4a, 0xc2, 0x00], 0, true),
        ("vpblendvb", &[0xc4, 0xe3, 0x75, 0x4c, 0xc2, 0x00], 0, true),
    ];

    for &(name, op, mode, check_mxcsr) in avx_ops {
        let mut code = Vec::with_capacity(PROLOGUE.len() + op.len() + EPILOGUE.len());
        code.extend_from_slice(PROLOGUE);
        code.extend_from_slice(op);
        code.extend_from_slice(EPILOGUE);
        for iter in 0..8usize {
            let mut c = case(&code);
            c.gpr[RBX] = MEM_BASE + 0x100;
            // Rotate MXCSR rounding modes (0=RN, 1=RD, 2=RU, 3=RZ) on first 4 iters
            c.mxcsr = 0x1f80 | (((iter & 3) as u32) << 13);
            let buf = &mut c.mem[0x100..0x160];
            match mode {
                0 => {
                    for chunk in buf.as_chunks_mut::<8>().0 {
                        let mut v = if iter < 2 {
                            // Small shift/index values mixed with edge masks
                            (next_u64() & 0x0000_003f_0000_003f) | ((next_u64() & 0x80) << 24)
                        } else {
                            next_u64()
                        };
                        // Rosetta 2 erratum: vpsllvq/vpsrlvq ignores bits [63:32] of the
                        // 64-bit shift count (e.g. count=0x1_0000_0001 shifts by 1 instead
                        // of returning 0 per Intel SDM). Keep Rosetta counts < 2^32 here;
                        // Armor's full 64-bit count saturation is verified directly above.
                        if matches!(name, "vpsllvq" | "vpsrlvq") {
                            v &= 0x0000_0000_0000_007f;
                        }
                        *chunk = v.to_le_bytes();
                    }
                }
                1 => {
                    for chunk in buf.as_chunks_mut::<4>().0 {
                        let v = if iter < 5 {
                            f32_pool[(next_u64() as usize) % f32_pool.len()]
                        } else {
                            next_u64() as u32
                        };
                        *chunk = v.to_le_bytes();
                    }
                }
                2 => {
                    for chunk in buf.as_chunks_mut::<8>().0 {
                        let v = if iter < 5 {
                            f64_pool[(next_u64() as usize) % f64_pool.len()]
                        } else {
                            next_u64()
                        };
                        *chunk = v.to_le_bytes();
                    }
                }
                3 => {
                    // Half-precision edge pool + random u16
                    let f16_pool: [u16; 12] = [
                        0x0000, 0x8000, 0x0001, 0x03ff, 0x83ff, 0x0400, 0x3c00, 0xbc00, 0x7bff,
                        0x7c00, 0xfc00, 0x7e01,
                    ];
                    for chunk in buf.as_chunks_mut::<2>().0 {
                        let v = if iter < 5 {
                            f16_pool[(next_u64() as usize) % f16_pool.len()]
                        } else {
                            next_u64() as u16
                        };
                        *chunk = v.to_le_bytes();
                    }
                }
                _ => unreachable!(),
            }
            let ros_out = ros.run(&c);
            let Ok(rs) = ros_out else {
                panic!("rosetta failed on {name} iter {iter}: {ros_out:?}");
            };
            let (st, fs, _) = run_avx(&mut f, &c, [0; 16]);
            assert_eq!(st, Stop::Done, "armor failed on {name} iter {iter}");
            assert_eq!(
                &fs.mem[0x160..0x180],
                &rs.mem[0x160..0x180],
                "{name} iter {iter} YMM output mismatch!\n  in0={:02x?}\n  in1={:02x?}\n  in2={:02x?}\n  armor  ={:02x?}\n  rosetta={:02x?}",
                &c.mem[0x100..0x120],
                &c.mem[0x120..0x140],
                &c.mem[0x140..0x160],
                &fs.mem[0x160..0x180],
                &rs.mem[0x160..0x180],
            );
            if check_mxcsr {
                assert_eq!(
                    fs.mxcsr,
                    rs.mxcsr,
                    "{name} iter {iter} MXCSR mismatch: armor={:#x} rosetta={:#x}\n  in0={:08x?}\n  in1={:08x?}\n  in2={:08x?}",
                    fs.mxcsr,
                    rs.mxcsr,
                    &c.mem[0x100..0x120],
                    &c.mem[0x120..0x140],
                    &c.mem[0x140..0x160],
                );
            }
        }
    }

    // 3. All 32 vcmpps 256-bit predicates vs Rosetta 2 on mixed finite/±0/±Inf/QNaN/SNaN lanes!
    for pred in 0u8..32 {
        let mut code = Vec::new();
        code.extend_from_slice(PROLOGUE);
        code.extend_from_slice(&[0xc5, 0xf4, 0xc2, 0xc2, pred]); // vcmpps ymm0, ymm1, ymm2, pred
        code.extend_from_slice(EPILOGUE);
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        let a: [u32; 8] = [
            0x3f80_0000,
            0x4000_0000,
            0x0000_0000,
            0x7fc0_0001,
            0x7f80_0003,
            0x7f80_0000,
            0xff80_0000,
            0xbf80_0000,
        ];
        let b: [u32; 8] = [
            0x4000_0000,
            0x3f80_0000,
            0x8000_0000,
            0x3f80_0000,
            0x3f80_0000,
            0x7f80_0000,
            0x7f80_0000,
            0xbf80_0000,
        ];
        for k in 0..8 {
            c.mem[0x120 + k * 4..0x124 + k * 4].copy_from_slice(&a[k].to_le_bytes());
            c.mem[0x140 + k * 4..0x144 + k * 4].copy_from_slice(&b[k].to_le_bytes());
        }
        let Ok(rs) = ros.run(&c) else {
            panic!("rosetta failed on vcmpps pred {pred}");
        };
        let (st, fs, _) = run_avx(&mut f, &c, [0; 16]);
        assert_eq!(st, Stop::Done);
        assert_eq!(
            &fs.mem[0x160..0x180],
            &rs.mem[0x160..0x180],
            "vcmpps pred {pred} YMM mask mismatch"
        );
        // Compare IE bit (bit 0) — Rosetta matches SDM on QNaN/SNaN IE for all 32 preds!
        assert_eq!(
            fs.mxcsr & 1,
            rs.mxcsr & 1,
            "vcmpps pred {pred} IE mismatch: armor={:#x} rosetta={:#x}",
            fs.mxcsr,
            rs.mxcsr
        );
    }
}

/// `CpuState.ymm_clean`: an exit that only has zero halves to store skips
/// them when the state is known clean. Run with every region size so each
/// exit in between takes the lazy path: halves stored nonzero must clear the
/// mark (later VEX.128 writes may not wipe them), and `vzeroupper` must zero
/// whatever the harness or an earlier region left.
#[test]
fn lazy_vzeroupper_keeps_ymm_state_exact() {
    const A: u128 = 0x0a0a_0a0a_1111_1111_2222_2222_3333_3333;
    const AH: u128 = 0x0b0b_0b0b_4444_4444_5555_5555_6666_6666;
    const B: u128 = 0x0c0c_0c0c_7777_7777_8888_8888_9999_9999;
    const BH: u128 = 0x0d0d_0d0d_aaaa_aaaa_bbbb_bbbb_cccc_cccc;
    #[rustfmt::skip]
    let seq_a: &[u8] = &[
        0xc5, 0xfc, 0x10, 0x0b,       // vmovups ymm1, [rbx]
        0xc5, 0xf8, 0x77,             // vzeroupper
        0xc5, 0xf8, 0x77,             // vzeroupper (state already clean)
        0xc5, 0xe8, 0x58, 0xd2,       // vaddps xmm2, xmm2, xmm2
        0xc5, 0xfc, 0x10, 0x5b, 0x20, // vmovups ymm3, [rbx+32]
        0xc5, 0xd8, 0x58, 0xe4,       // vaddps xmm4, xmm4, xmm4
        0xc5, 0xfc, 0x11, 0x5b, 0x40, // vmovups [rbx+64], ymm3
        0xc5, 0xf8, 0x77,             // vzeroupper
        0xc5, 0xfc, 0x11, 0x5b, 0x60, // vmovups [rbx+96], ymm3
    ];
    #[rustfmt::skip]
    let seq_b: &[u8] = &[
        0xc5, 0xf8, 0x77,             // vzeroupper
        0xc5, 0xfc, 0x10, 0x2b,       // vmovups ymm5, [rbx]
        0xc5, 0xe8, 0x58, 0xd2,       // vaddps xmm2, xmm2, xmm2
        0xc5, 0xf8, 0x77,             // vzeroupper... after a store of ymm5:
        0xc5, 0xfc, 0x10, 0x2b,       // vmovups ymm5, [rbx]
        0xc5, 0xe8, 0x58, 0xd2,       // vaddps xmm2, xmm2, xmm2
        0xc5, 0xfc, 0x11, 0x6b, 0x40, // vmovups [rbx+64], ymm5
    ];
    let mut dirty_in = [0u128; 16];
    for (k, h) in dirty_in.iter_mut().enumerate() {
        *h = 0x5a5a_0000_0000_0000_0000_0000_0000_0000 | k as u128;
    }
    for features in [Features::MODERN, Features::BASELINE] {
        for max_insts in [1, 2, 3, 0] {
            let mut opts = avx_opts(features);
            if max_insts > 0 {
                opts.max_insts = max_insts;
            }
            let (_g, mut f) = armor_with(opts);
            for hi_in in [[0; 16], dirty_in] {
                let mut c = case(seq_a);
                c.gpr[RBX] = MEM_BASE + 0x100;
                for (o, v) in [(0, A), (16, AH), (32, B), (48, BH)] {
                    c.mem[0x100 + o..0x110 + o].copy_from_slice(&v.to_le_bytes());
                }
                let (st, s, hi) = run_avx(&mut f, &c, hi_in);
                let tag = format!(
                    "A {features:?} max_insts {max_insts} dirty_in {}",
                    hi_in[0] != 0
                );
                assert_eq!(st, Stop::Done, "{tag}");
                let at =
                    |o: usize| u128::from_le_bytes(s.mem[0x100 + o..0x110 + o].try_into().unwrap());
                assert_eq!((at(64), at(80)), (B, BH), "{tag}: ymm3 kept its high half");
                assert_eq!((at(96), at(112)), (B, 0), "{tag}: vzeroupper zeroed it");
                assert_eq!(hi, [0; 16], "{tag}");
                assert_eq!(
                    f.thread.as_ref().unwrap().state.ymm_clean,
                    1,
                    "{tag}: marked clean"
                );

                let mut c = case(seq_b);
                c.gpr[RBX] = MEM_BASE + 0x100;
                c.mem[0x100..0x110].copy_from_slice(&A.to_le_bytes());
                c.mem[0x110..0x120].copy_from_slice(&AH.to_le_bytes());
                let (st, s, hi) = run_avx(&mut f, &c, hi_in);
                let tag = format!("B {features:?} max_insts {max_insts}");
                assert_eq!(st, Stop::Done, "{tag}");
                let at =
                    |o: usize| u128::from_le_bytes(s.mem[0x100 + o..0x110 + o].try_into().unwrap());
                assert_eq!((at(64), at(80)), (A, AH), "{tag}: xmm2 write kept ymm5");
                let mut want = [0; 16];
                want[5] = AH;
                assert_eq!(hi, want, "{tag}");
                assert_eq!(
                    f.thread.as_ref().unwrap().state.ymm_clean,
                    0,
                    "{tag}: dirty"
                );
            }
        }
    }
}

/// In-region loops pin YMM halves in NEON homes and flush them on the way
/// out: the flush must clear `ymm_clean`, or the `vzeroupper` exit after a
/// clean start would skip zeroing.
#[test]
fn lazy_vzeroupper_after_an_in_region_ymm_loop() {
    const ONE: u32 = 0x3f80_0000;
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xc5, 0xfc, 0x10, 0x0b,       // vmovups ymm1, [rbx]
        0xb9, 0x03, 0x00, 0x00, 0x00, // mov ecx, 3
        0xc5, 0xe4, 0x58, 0xd9,       // L: vaddps ymm3, ymm3, ymm1
        0xff, 0xc9,                   // dec ecx
        0x75, 0xf8,                   // jnz L
        0xc5, 0xfc, 0x11, 0x5b, 0x40, // vmovups [rbx+64], ymm3
        0xc5, 0xf8, 0x77,             // vzeroupper
        0xc5, 0xfc, 0x11, 0x5b, 0x60, // vmovups [rbx+96], ymm3
    ];
    for features in [Features::MODERN, Features::BASELINE] {
        for loops in [false, true] {
            let mut opts = avx_opts(features);
            opts.in_region_loops = loops;
            let (_g, mut f) = armor_with(opts);
            let mut c = case(code);
            c.gpr[RBX] = MEM_BASE + 0x100;
            for k in 0..8 {
                c.mem[0x100 + 4 * k..0x104 + 4 * k].copy_from_slice(&ONE.to_le_bytes());
            }
            let (st, s, hi) = run_avx_clean(&mut f, &c);
            assert_eq!(st, Stop::Done, "{features:?} loops {loops}");
            let lanes = |o: usize| -> Vec<f32> {
                (0..8)
                    .map(|k| {
                        f32::from_le_bytes(
                            s.mem[0x100 + o + 4 * k..0x104 + o + 4 * k]
                                .try_into()
                                .unwrap(),
                        )
                    })
                    .collect()
            };
            assert_eq!(
                lanes(64),
                [3.0; 8],
                "{features:?} loops {loops}: ymm3 = 3 x ymm1"
            );
            assert_eq!(
                lanes(96),
                [3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0],
                "{features:?} loops {loops}"
            );
            assert_eq!(hi, [0; 16], "{features:?} loops {loops}");
        }
    }
}

/// A loop that writes 13 YMM registers keeps 10 in NEON homes and stores the
/// other halves to `CpuState` on every back-edge: those stores must clear
/// `ymm_clean`, or the `vzeroupper` exit after a clean start would skip them.
#[test]
fn lazy_vzeroupper_after_back_edge_ymm_stores() {
    const ONE: u32 = 0x3f80_0000;
    let mut body = vec![0xc4, 0xe2, 0x7d, 0x18, 0x0b]; // L: vbroadcastss ymm1, [rbx]
    for n in 2u8..14 {
        // vaddps ymmN, ymmN, ymm1
        let r = if n >= 8 { 0 } else { 0x80 };
        body.extend([
            0xc5,
            r | ((!n & 15) << 3) | 0b100,
            0x58,
            0xc0 | ((n & 7) << 3) | 1,
        ]);
    }
    body.extend([0xff, 0xc9]); // dec ecx
    let back = -((body.len() + 2) as i8);
    body.extend([0x75, back as u8]); // jnz L
    // The loop header is the region entry: nothing stores a half before it.
    let mut code = body;
    code.extend([0xc5, 0xf8, 0x77]); // vzeroupper
    for features in [Features::MODERN, Features::BASELINE] {
        for loops in [false, true] {
            let mut opts = avx_opts(features);
            opts.in_region_loops = loops;
            opts.fuel_poll = !loops;
            let (_g, mut f) = armor_with(opts);
            let mut c = case(&code);
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.gpr[RCX] = 3;
            c.mem[0x100..0x104].copy_from_slice(&ONE.to_le_bytes());
            let (st, s, hi) = run_avx_clean(&mut f, &c);
            assert_eq!(st, Stop::Done, "{features:?} loops {loops}");
            assert_eq!(
                unpack_f32(s.xmm[13]),
                [3.0; 4],
                "{features:?} loops {loops}"
            );
            assert_eq!(hi, [0; 16], "{features:?} loops {loops}");
        }
    }
}

/// CPUID leaf `0x8000_0001` ECX[5] (`ABM`/`LZCNT`) is advertised when
/// `Options.avx == true` and executes `lzcnt` cleanly across 16/32/64-bit widths.
#[test]
fn cpuid_80000001_advertises_abm_lzcnt() {
    // mov eax, 0x80000001; cpuid; lzcnt ax, dx; lzcnt ebx, edx; lzcnt r8, rdx
    let code = [
        0xb8, 0x01, 0x00, 0x00, 0x80, // mov eax, 0x80000001
        0x0f, 0xa2, // cpuid
        0x66, 0xf3, 0x0f, 0xbd, 0xc2, // lzcnt ax, dx
        0xf3, 0x0f, 0xbd, 0xda, // lzcnt ebx, edx
        0xf3, 0x4c, 0x0f, 0xbd, 0xc2, // lzcnt r8, rdx
    ];
    let (_g, mut f) = armor_with(avx_opts(Features::MODERN));
    let mut c = case(&code);
    // cpuid sets edx = 1<<11 | 1<<20 | 1<<27 | 1<<29 = 0x2810_0800
    let (st, s, _) = run_avx(&mut f, &c, [0; 16]);
    assert_eq!(st, Stop::Done);
    assert_ne!(s.gpr[RCX] & (1 << 5), 0, "ABM/LZCNT bit must be set");
    // low 16 bits = 0x0800 (4 leading zeros), 32 bits = 0x2810_0800 (2), 64 bits (34).
    assert_eq!(s.gpr[RAX] & 0xffff, 4);
    assert_eq!(s.gpr[RBX], 2);
    assert_eq!(s.gpr[8], 34);
    drop(f);
    drop(_g);

    // Phase 2 (`avx == false`) keeps ECX[5] clear.
    let (_g2, mut f_no_avx) = armor();
    c.code = vec![0xb8, 0x01, 0x00, 0x00, 0x80, 0x0f, 0xa2];
    let s2 = f_no_avx.run(&c).unwrap();
    assert_eq!(s2.gpr[RCX] & (1 << 5), 0);
}

#[test]
fn vex_pcmpstr_and_rex_w_pcmpestr64_match_rosetta_and_lane_rules() {
    use armor_oracle::process::Process;

    let mut ros = Process::rosetta().unwrap();
    let s1 = u128::from_le_bytes(*b"ABCDabcdIJKLijkl");
    let s1_nul = u128::from_le_bytes(*b"ABCDabcd\0JKLijkl");
    let s2 = u128::from_le_bytes(*b"Here I Am, Y'aLl");
    let sentinel = pack_u64([0xffff_ffff_ffff_ffff, 0xeeee_eeee_eeee_eeee]);
    let other_hi = pack_u64([0xaaaa_aaaa_aaaa_aaaa, 0xbbbb_bbbb_bbbb_bbbb]);

    let mut ymm_hi_in = [other_hi; 16];
    ymm_hi_in[0] = sentinel;

    // 1. VEX VPCMP[EI]STR[IM] (reg & unaligned mem) across aggregation modes,
    //    element sizes, polarities, and output forms vs Rosetta 2, plus ymm_hi[0]
    //    zeroing on VPCMP*STRM and preservation on VPCMP*STRI.
    let imms: &[u8] = &[
        0x00, // u8, equal any, positive, least/bitmask
        0x40, // u8, equal any, positive, most/bytemask
        0x10, // u8, equal any, negative
        0x30, // u8, equal any, masked negative
        0x04, // u8, ranges
        0x06, // i8, ranges (signed)
        0x08, // u8, equal each
        0x0c, // u8, equal ordered
        0x4d, // u16, equal ordered, most/wordmask
        0x35, // u16, ranges, masked negative
        0x79, // u16, equal each, masked negative, wordmask
    ];
    let ops: &[(&str, u8, bool)] = &[
        ("vpcmpestrm", 0x60, true),
        ("vpcmpestri", 0x61, false),
        ("vpcmpistrm", 0x62, true),
        ("vpcmpistri", 0x63, false),
    ];

    for &(name, opcode, writes_xmm0) in ops {
        for &imm in imms {
            // Register form: vpcmp* xmm2, xmm3, imm
            let code_rr = [0xc4, 0xe3, 0x79, opcode, 0xd3, imm];
            // Unaligned memory form: vpcmp* xmm2, [rdi+3], imm
            let code_rm = [0xc4, 0xe3, 0x79, opcode, 0x57, 0x03, imm];

            for (form, code) in [("rr", &code_rr[..]), ("rm", &code_rm[..])] {
                let mut c = case(code);
                c.gpr[RAX] = 15;
                c.gpr[RDX] = 16;
                c.gpr[RCX] = 0xdead_beef_cafe_babe;
                c.gpr[RDI] = MEM_BASE;
                c.xmm[0] = pack_u64([0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);
                c.xmm[2] = if opcode >= 0x62 { s1_nul } else { s1 };
                c.xmm[3] = s2;
                c.mem[3..19].copy_from_slice(&s2.to_le_bytes());

                let want = ros.run(&c);
                assert!(
                    want.is_ok(),
                    "{name} {form} imm={imm:#04x}: rosetta {want:?}"
                );
                let (_g, mut f) = armor_with(avx_opts(Features::MODERN));
                let got = f.run(&c);
                let diff = armor_oracle::compare(&c, &want, &got);
                assert!(
                    diff.is_empty(),
                    "{name} {form} imm={imm:#04x}: {diff:?}\n  rosetta={want:?}\n  armor={got:?}"
                );

                // Check YMM upper-128 semantics: VPCMP*STRM zeros ymm_hi[0];
                // VPCMP*STRI preserves every ymm_hi slot.
                let (stop, _st, hi_out) = run_avx(&mut f, &c, ymm_hi_in);
                assert_eq!(stop, Stop::Done, "{name} {form} imm={imm:#04x}");
                for (k, &got_hi) in hi_out.iter().enumerate() {
                    let want_hi = if writes_xmm0 && k == 0 {
                        0
                    } else {
                        ymm_hi_in[k]
                    };
                    assert_eq!(got_hi, want_hi, "{name} {form} imm={imm:#04x}: ymm_hi[{k}]");
                }
            }
        }
    }

    // 2. Legacy PCMPESTRM / PCMPISTRM preserve ymm_hi[0], whereas VEX forms zero it
    //    (FEX ASM/SSELanePreservation/pcmpestrm.asm & pcmpistrm.asm).
    for (name, legacy, vex, a_val, want_mask) in [
        (
            "pcmpestrm",
            [0x66, 0x0f, 0x3a, 0x60, 0xd3, 0x00],
            [0xc4, 0xe3, 0x79, 0x60, 0xd3, 0x00],
            s1,
            0x60a0u128,
        ),
        (
            "pcmpistrm",
            [0x66, 0x0f, 0x3a, 0x62, 0xd3, 0x00],
            [0xc4, 0xe3, 0x79, 0x62, 0xd3, 0x00],
            s1_nul,
            0x2080u128,
        ),
    ] {
        let (_g, mut f) = armor_with(avx_opts(Features::MODERN));
        let mut c_leg = case(&legacy);
        c_leg.gpr[RAX] = 15;
        c_leg.gpr[RDX] = 16;
        c_leg.xmm[2] = a_val;
        c_leg.xmm[3] = s2;
        let (st, s, hi) = run_avx(&mut f, &c_leg, ymm_hi_in);
        assert_eq!(st, Stop::Done, "{name} legacy");
        assert_eq!(s.xmm[0], want_mask, "{name} legacy mask");
        assert_eq!(hi[0], sentinel, "{name} legacy must preserve ymm_hi[0]");

        let mut c_vex = case(&vex);
        c_vex.gpr[RAX] = 15;
        c_vex.gpr[RDX] = 16;
        c_vex.xmm[2] = a_val;
        c_vex.xmm[3] = s2;
        let (st, s, hi) = run_avx(&mut f, &c_vex, ymm_hi_in);
        assert_eq!(st, Stop::Done, "{name} vex");
        assert_eq!(s.xmm[0], want_mask, "{name} vex mask");
        assert_eq!(hi[0], 0, "{name} vex must zero ymm_hi[0]");
    }

    // 3. REX.W PCMPESTRM64 / PCMPESTRI64 and VEX.W VPCMPESTRM64 / VPCMPESTRI64:
    //    use 64-bit RAX/RDX lengths (e.g. 0x1_0000_0000 saturates to 16, whereas
    //    32-bit EAX would truncate to 0!), plus negative and i64::MIN lengths.
    let len_pairs: &[(u64, u64)] = &[
        (0x0000_0001_0000_0000, 16),
        (15, 0x0000_0001_0000_0000),
        ((-5i64) as u64, (-16i64) as u64),
        (i64::MIN as u64, i64::MIN as u64),
        (0, 16),
    ];
    let wide_ops: &[(&str, Vec<u8>, bool, bool)] = &[
        (
            "pcmpestrm64",
            vec![0x66, 0x48, 0x0f, 0x3a, 0x60, 0xd3, 0x00],
            false,
            true,
        ),
        (
            "pcmpestri64",
            vec![0x66, 0x48, 0x0f, 0x3a, 0x61, 0xd3, 0x00],
            false,
            false,
        ),
        (
            "vpcmpestrm64",
            vec![0xc4, 0xe3, 0xf9, 0x60, 0xd3, 0x00],
            true,
            true,
        ),
        (
            "vpcmpestri64",
            vec![0xc4, 0xe3, 0xf9, 0x61, 0xd3, 0x00],
            true,
            false,
        ),
    ];
    for (name, code, is_vex, writes_xmm0) in wide_ops {
        for &(rax, rdx) in len_pairs {
            let mut c = case(code);
            c.gpr[RAX] = rax;
            c.gpr[RDX] = rdx;
            c.xmm[2] = s1;
            c.xmm[3] = s2;

            let want = ros.run(&c);
            assert!(want.is_ok(), "{name} ({rax:#x},{rdx:#x}): rosetta {want:?}");
            let (_g, mut f) = armor_with(avx_opts(Features::MODERN));
            let got = f.run(&c);
            let diff = armor_oracle::compare(&c, &want, &got);
            assert!(
                diff.is_empty(),
                "{name} ({rax:#x},{rdx:#x}): {diff:?}\n  rosetta={want:?}\n  armor={got:?}"
            );

            let (st, _s, hi) = run_avx(&mut f, &c, ymm_hi_in);
            assert_eq!(st, Stop::Done, "{name}");
            let want_hi0 = if *is_vex && *writes_xmm0 { 0 } else { sentinel };
            assert_eq!(hi[0], want_hi0, "{name}: ymm_hi[0]");
        }
    }

    // 4. FEX ASM/FEX_bugs/H0F3AREXBug.asm: REX.W-prefixed H0F3A PCMP*STR* and
    //    crypto instructions must all decode and execute cleanly.
    let h0f3a_rex_code: &[u8] = &[
        0x66, 0x48, 0x0f, 0x3a, 0x44, 0xc1, 0x00, // o64 pclmulqdq xmm0, xmm1, 0
        0x66, 0x48, 0x0f, 0x3a, 0x60, 0xc1, 0x00, // o64 pcmpestrm xmm0, xmm1, 0
        0x66, 0x48, 0x0f, 0x3a, 0x61, 0xc1, 0x00, // o64 pcmpestri xmm0, xmm1, 0
        0x66, 0x48, 0x0f, 0x3a, 0x62, 0xc1, 0x00, // o64 pcmpistrm xmm0, xmm1, 0
        0x66, 0x48, 0x0f, 0x3a, 0x63, 0xc1, 0x00, // o64 pcmpistri xmm0, xmm1, 0
        0x48, 0x0f, 0x3a, 0xcc, 0xc1, 0x00, // o64 sha1rnds4 xmm0, xmm1, 0
        0x66, 0x48, 0x0f, 0x3a, 0xdf, 0xc1, 0x00, // o64 aeskeygenassist xmm0, xmm1, 0
    ];
    let (_g, mut f) = armor_with(Options {
        avx: true,
        features: Features::MODERN_CRYPTO,
        ..Options::default()
    });
    let mut c = case(h0f3a_rex_code);
    c.gpr[RAX] = 8;
    c.gpr[RDX] = 8;
    c.xmm[0] = s1;
    c.xmm[1] = s2;
    let (st, _s, _hi) = run_avx(&mut f, &c, ymm_hi_in);
    assert_eq!(st, Stop::Done, "H0F3AREXBug REX.W sequence");
}
