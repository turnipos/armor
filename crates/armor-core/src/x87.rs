//! x87 FPU runtime helpers (64-bit `f64` reduced-precision model):
//! - IEEE-754 binary80 (`m80fp`) ↔ binary64 (`f64`) conversion.
//! - Pure `no_std` IEEE-754 `f64` transcendental and scaling instructions
//!   (`fsin`, `fcos`, `fsincos`, `fptan`, `fpatan`, `f2xm1`, `fyl2x`,
//!   `fyl2xp1`, `fprem`, `fprem1`, `fscale`, `fxtract`), dispatched from
//!   `armor_runtime::Cache::run` on [`crate::state::Reason::X87Assist`].
//!
//! No `std` dependencies and tiny stack frames (< 512 B) so `armor-arm64ec`
//! calls it safely on Wine's emulator stack.

use crate::state::CpuState;

/// Operation codes stored in [`CpuState::x87_assist_op`] before exiting with
/// [`crate::state::Reason::X87Assist`].
pub mod assist_op {
    pub const FSIN: u16 = 1;
    pub const FCOS: u16 = 2;
    pub const FSINCOS: u16 = 3;
    pub const FPTAN: u16 = 4;
    pub const FPATAN: u16 = 5;
    pub const F2XM1: u16 = 6;
    pub const FYL2X: u16 = 7;
    pub const FYL2XP1: u16 = 8;
    pub const FPREM: u16 = 9;
    pub const FPREM1: u16 = 10;
    pub const FSCALE: u16 = 11;
    pub const FXTRACT: u16 = 12;
    /// Convert loaded binary80 (`arg` = lo64, `arg2` = hi16) to `f64` and push.
    pub const FLD_F80: u16 = 13;
    /// Convert all 8 `FXRSTOR` binary80 slots (`x87_st` = lo64s, `arg`/`arg2` = packed hi16s)
    /// into `x87_st` in physical order.
    pub const FXRSTOR_ST: u16 = 14;
    /// Convert a loaded packed-BCD operand (`arg` = bytes 0..8, `arg2` = bytes 8..10) to `f64`
    /// and push (`FBLD`).
    pub const FBLD: u16 = 15;
}

/// x87 indefinite QNaN in `f64` reduced precision (`-QNaN`).
const QNAN_INDEF: u64 = 0xfff8_0000_0000_0000;

/// Status word bit positions.
const FSW_IE: u16 = 1 << 0;
const FSW_C0: u16 = 1 << 8;
const FSW_C1: u16 = 1 << 9;
const FSW_C2: u16 = 1 << 10;
const FSW_C3: u16 = 1 << 14;
const FSW_TOP_MASK: u16 = 0x3800;

#[inline]
fn top(st: &CpuState) -> usize {
    ((st.x87_fsw >> 11) & 7) as usize
}

#[inline]
fn set_top(st: &mut CpuState, t: usize) {
    st.x87_fsw = (st.x87_fsw & !FSW_TOP_MASK) | (((t & 7) as u16) << 11);
}

#[inline]
fn phys(st: &CpuState, i: usize) -> usize {
    (top(st) + i) & 7
}

#[inline]
fn set_tag_valid(st: &mut CpuState, p: usize) {
    st.x87_ftw &= !(3u16 << (2 * p));
}

#[inline]
fn set_tag_empty(st: &mut CpuState, p: usize) {
    st.x87_ftw |= 3u16 << (2 * p);
}

#[inline]
fn mark_x87_slot(st: &mut CpuState, p: usize) {
    st.x87_mmx_mask = (st.x87_mmx_mask & !(1u16 << p)) | (1u16 << (8 + p));
}

#[inline]
fn push_bits(st: &mut CpuState, bits: u64) {
    let t = (top(st) + 7) & 7;
    set_top(st, t);
    st.x87_st[t] = bits;
    set_tag_valid(st, t);
    mark_x87_slot(st, t);
}

#[inline]
fn pop(st: &mut CpuState) {
    let t = top(st);
    set_tag_empty(st, t);
    set_top(st, (t + 1) & 7);
}

#[inline]
fn is_snan(x: f64) -> bool {
    x.is_nan() && (x.to_bits() & (1u64 << 51)) == 0
}

#[inline]
fn quiet_nan(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | (1u64 << 51))
}

/// Convert IEEE-754 binary64 bits to x87 80-bit extended `(mantissa_64, sign_exp_16)`.
/// Every finite `f64` (normal or subnormal) converts to `f80` with zero loss.
pub fn f64_to_f80(bits: u64) -> (u64, u16) {
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as u16;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0 {
        if frac == 0 {
            return (0, sign);
        }
        // f64 subnormal -> normal f80 (bias diff 16383 - 1022 = 15361).
        let lz = frac.leading_zeros() - 11; // 1..=52
        let e80 = 15361u16 - lz as u16;
        let m80 = frac << (11 + lz);
        (m80, sign | e80)
    } else if exp == 0x7ff {
        if frac == 0 {
            (1u64 << 63, sign | 0x7fff)
        } else {
            ((1u64 << 63) | (frac << 11), sign | 0x7fff)
        }
    } else {
        (1u64 << 63 | (frac << 11), sign | (exp + 15360))
    }
}

/// Convert x87 80-bit extended `(lo: mantissa, hi: sign|exp)` to IEEE-754
/// binary64 bits using x87 rounding mode `rc` (`0`=RNE, `1`=RD, `2`=RU, `3`=RZ).
pub fn f80_to_f64(lo: u64, hi: u16, rc: u8) -> u64 {
    let sign = ((hi >> 15) as u64) << 63;
    let exp = (hi & 0x7fff) as i32;
    let j = (lo >> 63) != 0;
    if exp == 0x7fff {
        if !j {
            // Pseudo-infinity / pseudo-NaN: x87 indefinite QNaN.
            return QNAN_INDEF;
        }
        let frac80 = lo & 0x7fff_ffff_ffff_ffff;
        if frac80 == 0 {
            return sign | (0x7ffu64 << 52);
        }
        // NaN: quiet bit (bit 51) set, preserve top 51 payload bits.
        return sign | (0x7ffu64 << 52) | (1u64 << 51) | ((frac80 >> 11) & 0x0007_ffff_ffff_ffff);
    }
    if lo == 0 {
        return sign;
    }
    let lz = lo.leading_zeros() as i32;
    let sig = lo << lz; // bit 63 is 1
    let unbiased = (if exp == 0 { -16382 } else { exp - 16383 }) - lz;
    let mut e64 = unbiased + 1023;
    if e64 >= 0x7ff {
        let to_inf = match rc & 3 {
            0 => true,
            1 => sign != 0,
            2 => sign == 0,
            _ => false,
        };
        return if to_inf {
            sign | (0x7ffu64 << 52)
        } else {
            sign | 0x7fef_ffff_ffff_ffff
        };
    }
    if e64 >= 1 {
        let mut mant = sig >> 11;
        let rem = sig & 0x7ff;
        let round_up = match rc & 3 {
            0 => rem > 0x400 || (rem == 0x400 && (mant & 1) != 0),
            1 => sign != 0 && rem != 0,
            2 => sign == 0 && rem != 0,
            _ => false,
        };
        if round_up {
            mant += 1;
            if mant == (1u64 << 53) {
                mant >>= 1;
                e64 += 1;
                if e64 >= 0x7ff {
                    return sign | (0x7ffu64 << 52);
                }
            }
        }
        return sign | ((e64 as u64) << 52) | (mant & 0x000f_ffff_ffff_ffff);
    }
    // Subnormal / underflow: right shift by `11 + (1 - e64) = 12 - e64`.
    let shift = (12 - e64) as u32;
    let (mut mant, half, sticky) = if shift >= 65 {
        (0u64, false, true)
    } else if shift == 64 {
        (0u64, true, (sig & !(1u64 << 63)) != 0)
    } else {
        let m = sig >> shift;
        let h = ((sig >> (shift - 1)) & 1) != 0;
        let s = (sig & ((1u64 << (shift - 1)) - 1)) != 0;
        (m, h, s)
    };
    let round_up = match rc & 3 {
        0 => half && (sticky || (mant & 1) != 0),
        1 => sign != 0 && (half || sticky),
        2 => sign == 0 && (half || sticky),
        _ => false,
    };
    if round_up {
        mant += 1;
    }
    // If mant carried into bit 52 (0x0010_0000_0000_0000), that is exact e64 = 1, frac = 0.
    sign | mant
}

/// `FBLD`: the 18-digit packed BCD in `lo` (bytes 0..8, two digits per byte, low nibble =
/// lower digit) and `hi` (byte 8 = digits 16-17, bit 15 = sign) as `f64` bits. A nibble above 9
/// counts as its face value (hardware leaves it undefined). `-0` stays `-0`.
pub fn bcd_to_f64(lo: u64, hi: u16, rc: u8) -> u64 {
    let digits = lo as u128 | (u128::from(hi & 0xff) << 64);
    let mut n: u64 = 0;
    for k in (0..18).rev() {
        n = n * 10 + ((digits >> (4 * k)) & 0xf) as u64;
    }
    let sign_exp = hi & 0x8000;
    if n == 0 {
        return f80_to_f64(0, sign_exp, rc);
    }
    let lz = n.leading_zeros();
    f80_to_f64(n << lz, sign_exp | (16383 + 63 - lz as u16), rc)
}

/// Dispatch [`CpuState::x87_assist_op`] on `st`.
pub fn assist(st: &mut CpuState) {
    let op = st.x87_assist_op;
    let rc = ((st.x87_fcw >> 10) & 3) as u8;
    match op {
        assist_op::FLD_F80 => {
            let lo = st.x87_assist_arg;
            let hi = st.x87_assist_arg2 as u16;
            if (hi & 0x7fff) == 0x7fff && (lo >> 63) == 0 {
                st.x87_fsw |= FSW_IE;
            }
            let bits = f80_to_f64(lo, hi, rc);
            push_bits(st, bits);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::FBLD => {
            let bits = bcd_to_f64(st.x87_assist_arg, st.x87_assist_arg2 as u16, rc);
            push_bits(st, bits);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::FXRSTOR_ST => {
            let t = top(st);
            let mut raw_lo = [0u64; 8];
            raw_lo.copy_from_slice(&st.x87_st);
            let hi0 = st.x87_assist_arg;
            let hi1 = st.x87_assist_arg2;
            let mut mmx_mask = 0u16;
            for (k, &lo) in raw_lo.iter().enumerate() {
                let hi = if k < 4 {
                    ((hi0 >> (16 * k)) & 0xffff) as u16
                } else {
                    ((hi1 >> (16 * (k - 4))) & 0xffff) as u16
                };
                let p = (t + k) & 7;
                // MMX writes store raw 64-bit payloads with upper 16-bit exponent 0xFFFF.
                // Canonical x87 -Inf (0x8000_0000_0000_0000) and -QNaN (bits 63:62 = 11,
                // low 11 bits = 0) round-trip bit-exact via f80_to_f64 <-> f64_to_f80;
                // every other hi == 0xFFFF slot is preserved verbatim as an MMX payload.
                let is_x87_neg_inf_or_qnan =
                    lo == 0x8000_0000_0000_0000 || ((lo >> 62) == 3 && (lo & 0x7ff) == 0);
                if hi == 0xffff && !is_x87_neg_inf_or_qnan {
                    st.x87_st[p] = lo;
                    mmx_mask |= 1u16 << p;
                } else {
                    st.x87_st[p] = f80_to_f64(lo, hi, 0);
                    mmx_mask |= 1u16 << (8 + p);
                }
            }
            st.x87_mmx_mask = mmx_mask;
        }
        assist_op::FSIN => {
            let p0 = phys(st, 0);
            let x = f64::from_bits(st.x87_st[p0]);
            if x.is_finite() && x.abs() >= 9_223_372_036_854_775_808.0 {
                st.x87_fsw |= FSW_C2;
                return;
            }
            st.x87_fsw &= !(FSW_C2 | FSW_C1);
            let s = if x.is_nan() {
                if is_snan(x) {
                    st.x87_fsw |= FSW_IE;
                }
                quiet_nan(x)
            } else if x.is_infinite() {
                st.x87_fsw |= FSW_IE;
                f64::from_bits(QNAN_INDEF)
            } else {
                sin_cos_f64(x).0
            };
            st.x87_st[p0] = s.to_bits();
            mark_x87_slot(st, p0);
        }
        assist_op::FCOS => {
            let p0 = phys(st, 0);
            let x = f64::from_bits(st.x87_st[p0]);
            if x.is_finite() && x.abs() >= 9_223_372_036_854_775_808.0 {
                st.x87_fsw |= FSW_C2;
                return;
            }
            st.x87_fsw &= !(FSW_C2 | FSW_C1);
            let c = if x.is_nan() {
                if is_snan(x) {
                    st.x87_fsw |= FSW_IE;
                }
                quiet_nan(x)
            } else if x.is_infinite() {
                st.x87_fsw |= FSW_IE;
                f64::from_bits(QNAN_INDEF)
            } else {
                sin_cos_f64(x).1
            };
            st.x87_st[p0] = c.to_bits();
            mark_x87_slot(st, p0);
        }
        assist_op::FSINCOS => {
            let p0 = phys(st, 0);
            let x = f64::from_bits(st.x87_st[p0]);
            if x.is_finite() && x.abs() >= 9_223_372_036_854_775_808.0 {
                st.x87_fsw |= FSW_C2;
                return;
            }
            st.x87_fsw &= !(FSW_C2 | FSW_C1);
            let (s, c) = if x.is_nan() {
                if is_snan(x) {
                    st.x87_fsw |= FSW_IE;
                }
                let q = quiet_nan(x);
                (q, q)
            } else if x.is_infinite() {
                st.x87_fsw |= FSW_IE;
                let q = f64::from_bits(QNAN_INDEF);
                (q, q)
            } else {
                sin_cos_f64(x)
            };
            st.x87_st[p0] = s.to_bits();
            mark_x87_slot(st, p0);
            push_bits(st, c.to_bits());
        }
        assist_op::FPTAN => {
            let p0 = phys(st, 0);
            let x = f64::from_bits(st.x87_st[p0]);
            if x.is_finite() && x.abs() >= 9_223_372_036_854_775_808.0 {
                st.x87_fsw |= FSW_C2;
                return;
            }
            st.x87_fsw &= !(FSW_C2 | FSW_C1);
            let t = if x.is_nan() {
                if is_snan(x) {
                    st.x87_fsw |= FSW_IE;
                }
                quiet_nan(x)
            } else if x.is_infinite() {
                st.x87_fsw |= FSW_IE;
                f64::from_bits(QNAN_INDEF)
            } else {
                tan_f64(x)
            };
            st.x87_st[p0] = t.to_bits();
            mark_x87_slot(st, p0);
            push_bits(st, 1.0f64.to_bits());
        }
        assist_op::FPATAN => {
            let p0 = phys(st, 0);
            let p1 = phys(st, 1);
            let x = f64::from_bits(st.x87_st[p0]);
            let y = f64::from_bits(st.x87_st[p1]);
            if is_snan(x) || is_snan(y) {
                st.x87_fsw |= FSW_IE;
            }
            let r = atan2_f64(y, x);
            st.x87_st[p1] = r.to_bits();
            set_tag_valid(st, p1);
            mark_x87_slot(st, p1);
            pop(st);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::F2XM1 => {
            let p0 = phys(st, 0);
            let x = f64::from_bits(st.x87_st[p0]);
            if is_snan(x) {
                st.x87_fsw |= FSW_IE;
            }
            st.x87_st[p0] = f2xm1_f64(x).to_bits();
            mark_x87_slot(st, p0);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::FYL2X => {
            let p0 = phys(st, 0);
            let p1 = phys(st, 1);
            let x = f64::from_bits(st.x87_st[p0]);
            let y = f64::from_bits(st.x87_st[p1]);
            if is_snan(x)
                || is_snan(y)
                || (!x.is_nan()
                    && !y.is_nan()
                    && (x < 0.0
                        || (y == 0.0 && (x == 0.0 || x.is_infinite()))
                        || (y.is_infinite() && x == 1.0)))
            {
                st.x87_fsw |= FSW_IE;
            }
            let r = fyl2x_f64(y, x);
            st.x87_st[p1] = r.to_bits();
            set_tag_valid(st, p1);
            mark_x87_slot(st, p1);
            pop(st);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::FYL2XP1 => {
            let p0 = phys(st, 0);
            let p1 = phys(st, 1);
            let x = f64::from_bits(st.x87_st[p0]);
            let y = f64::from_bits(st.x87_st[p1]);
            if is_snan(x)
                || is_snan(y)
                || (!x.is_nan()
                    && !y.is_nan()
                    && (x < -1.0
                        || (y == 0.0 && (x == -1.0 || x.is_infinite()))
                        || (y.is_infinite() && x == 0.0)))
            {
                st.x87_fsw |= FSW_IE;
            }
            let r = fyl2xp1_f64(y, x);
            st.x87_st[p1] = r.to_bits();
            set_tag_valid(st, p1);
            mark_x87_slot(st, p1);
            pop(st);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::FPREM | assist_op::FPREM1 => {
            let p0 = phys(st, 0);
            let p1 = phys(st, 1);
            let x = f64::from_bits(st.x87_st[p0]);
            let y = f64::from_bits(st.x87_st[p1]);
            if is_snan(x)
                || is_snan(y)
                || (!x.is_nan() && !y.is_nan() && (x.is_infinite() || y == 0.0))
            {
                st.x87_fsw |= FSW_IE;
            }
            let ieee = op == assist_op::FPREM1;
            let (rem, q, partial) = fprem_f64(x, y, ieee);
            st.x87_st[p0] = rem.to_bits();
            mark_x87_slot(st, p0);
            st.x87_fsw &= !(FSW_C0 | FSW_C1 | FSW_C2 | FSW_C3);
            if partial {
                st.x87_fsw |= FSW_C2;
            } else {
                if q & 4 != 0 {
                    st.x87_fsw |= FSW_C0;
                }
                if q & 2 != 0 {
                    st.x87_fsw |= FSW_C3;
                }
                if q & 1 != 0 {
                    st.x87_fsw |= FSW_C1;
                }
            }
        }
        assist_op::FSCALE => {
            let p0 = phys(st, 0);
            let p1 = phys(st, 1);
            let x = f64::from_bits(st.x87_st[p0]);
            let y = f64::from_bits(st.x87_st[p1]);
            if is_snan(x)
                || is_snan(y)
                || (!x.is_nan()
                    && !y.is_nan()
                    && y.is_infinite()
                    && ((y.is_sign_negative() && x.is_infinite())
                        || (!y.is_sign_negative() && x == 0.0)))
            {
                st.x87_fsw |= FSW_IE;
            }
            st.x87_st[p0] = fscale_f64(x, y).to_bits();
            mark_x87_slot(st, p0);
            st.x87_fsw &= !FSW_C1;
        }
        assist_op::FXTRACT => {
            let p0 = phys(st, 0);
            let x = f64::from_bits(st.x87_st[p0]);
            if is_snan(x) {
                st.x87_fsw |= FSW_IE;
            }
            let (exp, sig) = fxtract_f64(x);
            st.x87_st[p0] = exp.to_bits();
            mark_x87_slot(st, p0);
            push_bits(st, sig.to_bits());
            st.x87_fsw &= !FSW_C1;
        }
        _ => {}
    }
}

// ---- Pure `no_std` IEEE-754 `f64` math ----

/// Truncate `x` toward zero (`no_std`).
fn trunc_f64(x: f64) -> f64 {
    let b = x.to_bits();
    let exp = ((b >> 52) & 0x7ff) as i32 - 1023;
    if exp < 0 {
        return f64::from_bits(b & (1u64 << 63));
    }
    if exp >= 52 {
        return x;
    }
    let mask = !((1u64 << (52 - exp)) - 1);
    f64::from_bits(b & mask)
}

/// Round `x` to nearest integer (ties away from zero / standard half-up for range reduction).
fn round_nearest_i64(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

/// Decompose finite non-zero `x` into `(exp, sig)` with `1.0 <= |sig| < 2.0`
/// and `x == sig * 2^exp`.
fn split_exp_sig(x: f64) -> (i32, f64) {
    let mut b = x.to_bits();
    let mut exp = ((b >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // Subnormal: scale up by 2^54.
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000);
        b = scaled.to_bits();
        exp = ((b >> 52) & 0x7ff) as i32 - 54;
    }
    let sig = f64::from_bits((b & 0x800f_ffff_ffff_ffff) | (1023u64 << 52));
    (exp - 1023, sig)
}

/// Scale `x` by `2^n` (IEEE-754 `ldexp` / `scalbn`).
pub fn ldexp_f64(mut x: f64, mut n: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || n == 0 {
        return x;
    }
    const TWO_1023: f64 = f64::from_bits(0x7fe0_0000_0000_0000);
    const TWO_N1022: f64 = f64::from_bits(0x0010_0000_0000_0000);
    const TWO_54: f64 = f64::from_bits(0x4350_0000_0000_0000);
    const TWO_N54: f64 = f64::from_bits(0x3c90_0000_0000_0000);
    if n > 1023 {
        x *= TWO_1023;
        n -= 1023;
        if n > 1023 {
            x *= TWO_1023;
            n -= 1023;
            if n > 1023 {
                n = 1023;
            }
        }
    } else if n < -1022 {
        x *= TWO_N1022 * TWO_54;
        n += 1022 - 54;
        if n < -1022 {
            x *= TWO_N1022 * TWO_54;
            n += 1022 - 54;
            if n < -1022 {
                n = -1022;
            }
        }
        if n == 0 {
            return x * TWO_N54;
        }
        return x * f64::from_bits(((n + 1023) as u64) << 52) * TWO_N54;
    }
    x * f64::from_bits(((n + 1023) as u64) << 52)
}

/// Reduce `x` (`|x| < 2^63`) modulo `π/2` into `(quadrant & 3, r_hi, r_lo)` with
/// `|r_hi + r_lo| <= π/4`.
fn rem_pio2(x: f64) -> (i32, f64, f64) {
    const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
    const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
    const PIO2_1T: f64 = f64::from_bits(0x3dd0_b461_1a62_6331);
    const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
    const PIO2_2T: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);
    const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
    const PIO2_3T: f64 = f64::from_bits(0x397b_839a_2520_49c1);

    let ax = x.abs();
    if ax <= core::f64::consts::FRAC_PI_4 {
        return (0, x, 0.0);
    }
    // Cody-Waite 3-stage exact reduction for |x| < 2^19 * (π/2).
    if ax < 800_000.0 {
        let n = round_nearest_i64(x * INV_PIO2);
        let fn_ = n as f64;
        let mut r = x - fn_ * PIO2_1;
        let mut w = fn_ * PIO2_1T;
        let mut y0 = r - w;
        // If significant cancellation occurred, refine with PIO2_2 / PIO2_3.
        let mut y1 = (r - y0) - w;
        if y0.abs() < ax * 1e-4 {
            let t = r;
            w = fn_ * PIO2_2;
            r = t - w;
            w = fn_ * PIO2_2T - ((t - r) - w);
            y0 = r - w;
            y1 = (r - y0) - w;
            if y0.abs() < ax * 1e-10 {
                let t = r;
                w = fn_ * PIO2_3;
                r = t - w;
                w = fn_ * PIO2_3T - ((t - r) - w);
                y0 = r - w;
                y1 = (r - y0) - w;
            }
        }
        return ((n & 3) as i32, y0, y1);
    }
    // Payne-Hanek 192-bit reduction for 800_000 <= |x| < 2^63.
    // Exact 192-bit expansion of 2 / π after the binary point.
    const TWO_OVER_PI: [u32; 6] = [
        0xa2f9_836e,
        0x4e44_1529,
        0xfc27_57d1,
        0xf534_ddc0,
        0xdb62_9599,
        0x3c43_9041,
    ];
    let b = ax.to_bits();
    let unbiased = ((b >> 52) & 0x7ff) as i32 - 1023;
    let m: u128 = (1u128 << 52) | ((b & 0x000f_ffff_ffff_ffff) as u128);
    // |x| = m * 2^e, with e = unbiased - 52 in [-33, +10].
    // Accumulate `(m * 2^e * 2/π) mod 4` with binary point at bit 96 of a 128-bit accumulator
    // (bits [97:96] = quadrant, bits [95:0] = 96-bit fraction).
    let e = unbiased - 52;
    let mut acc: u128 = 0;
    for (k, &word) in TWO_OVER_PI.iter().enumerate() {
        let prod = m * (word as u128); // up to 85 bits
        // Weight of prod's LSB is 2^(e - 32*(k+1)). We want binary point at bit 96,
        // so shift left by `s = 96 + e - 32*(k+1)`.
        let s = 96 + e - 32 * (k as i32 + 1);
        let term = if s >= 0 {
            prod.wrapping_shl(s as u32)
        } else if (-s) < 128 {
            prod >> ((-s) as u32)
        } else {
            0
        };
        acc = acc.wrapping_add(term);
    }
    let mut q = ((acc >> 96) & 3) as i32;
    let frac = acc & ((1u128 << 96) - 1);
    let (neg, mag) = if frac >= (1u128 << 95) {
        q = (q + 1) & 3;
        (true, (1u128 << 96) - frac)
    } else {
        (false, frac)
    };
    // Convert 96-bit fixed-point `mag * 2^-96` in [0, 0.5] into (f_hi, f_lo).
    let f_hi = ((mag >> 48) as u64) as f64 * f64::from_bits(0x3cf0_0000_0000_0000); // * 2^-48
    let f_lo = (mag as u64 & 0xffff_ffff_ffff) as f64 * f64::from_bits(0x39f0_0000_0000_0000); // * 2^-96
    // Exact double-double multiply (f_hi + f_lo) * (PIO2_1 + PIO2_1T).
    let r_hi = f_hi * PIO2_1;
    let r_lo = f_hi * PIO2_1T + f_lo * PIO2_1;
    let s = r_hi + r_lo;
    let c = (r_hi - s) + r_lo;
    let (y0, y1) = if neg { (-s, -c) } else { (s, c) };
    if x.is_sign_negative() {
        ((-q) & 3, -y0, -y1)
    } else {
        (q, y0, y1)
    }
}

/// FDLIBM `sin(x + y)` kernel on `|x| <= π/4`.
#[inline]
fn sin_kernel(x: f64, y: f64) -> f64 {
    const S1: f64 = f64::from_bits(0xbfc5_5555_5555_5549);
    const S2: f64 = f64::from_bits(0x3f81_1111_1110_f8a6);
    const S3: f64 = f64::from_bits(0xbf2a_01a0_19c1_61d5);
    const S4: f64 = f64::from_bits(0x3ec7_1de3_57b1_fe7d);
    const S5: f64 = f64::from_bits(0xbe5a_e5e6_8a2b_9ceb);
    const S6: f64 = f64::from_bits(0x3de5_d93a_5acf_d57c);
    let z = x * x;
    let w = z * z;
    let r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    let v = z * x;
    x - ((z * (0.5 * y - v * r) - y) - v * S1)
}

/// FDLIBM `cos(x + y)` kernel on `|x| <= π/4`.
#[inline]
fn cos_kernel(x: f64, y: f64) -> f64 {
    const C1: f64 = f64::from_bits(0x3fa5_5555_5555_554c);
    const C2: f64 = f64::from_bits(0xbf56_c16c_16c1_5177);
    const C3: f64 = f64::from_bits(0x3efa_01a0_19cb_1590);
    const C4: f64 = f64::from_bits(0xbe92_7e4f_809c_52ad);
    const C5: f64 = f64::from_bits(0x3e21_ee9e_bdb4_b1c4);
    const C6: f64 = f64::from_bits(0xbda8_fae9_be88_38d4);
    let z = x * x;
    let w = z * z;
    let r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    w + (((1.0 - w) - hz) + (z * r - x * y))
}

/// `(sin(x), cos(x))` for finite `|x| < 2^63`.
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (x, 1.0);
    }
    let (q, y0, y1) = rem_pio2(x);
    let s = sin_kernel(y0, y1);
    let c = cos_kernel(y0, y1);
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `tan(x)` for finite `|x| < 2^63`.
pub fn tan_f64(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    let (q, y0, y1) = rem_pio2(x);
    let s = sin_kernel(y0, y1);
    let c = cos_kernel(y0, y1);
    if q & 1 == 0 { s / c } else { -c / s }
}

/// FDLIBM `atan(x)` on `x >= 0`.
fn atan_pos(mut x: f64) -> f64 {
    const ATANHI: [f64; 5] = [
        0.0,
        f64::from_bits(0x3fdd_ac67_0561_bb4f), // atan(0.5)
        f64::from_bits(0x3fe9_21fb_5444_2d18), // atan(1.0)
        f64::from_bits(0x3fef_730b_d281_f69b), // atan(1.5)
        f64::from_bits(0x3ff9_21fb_5444_2d18), // π/2
    ];
    const ATANLO: [f64; 5] = [
        0.0,
        f64::from_bits(0x3c7a_2b7f_222f_65e2),
        f64::from_bits(0x3c81_a626_3314_5c07),
        f64::from_bits(0x3c70_0788_7af0_cbbd),
        f64::from_bits(0x3c91_a626_3314_5c07),
    ];
    const AT: [f64; 11] = [
        f64::from_bits(0x3fd5_5555_5555_550d),
        f64::from_bits(0xbfc9_9999_9998_ebc4),
        f64::from_bits(0x3fc2_4924_9200_83ff),
        f64::from_bits(0xbfbc_71c6_fe23_1671),
        f64::from_bits(0x3fb7_45cd_c54c_206e),
        f64::from_bits(0xbfb3_b0f2_af74_9a6d),
        f64::from_bits(0x3fb1_0d66_a0d0_3d51),
        f64::from_bits(0xbfad_de2d_52de_fd9a),
        f64::from_bits(0x3fa9_7b4b_2476_0deb),
        f64::from_bits(0xbfa2_b444_2c6a_6c2f),
        f64::from_bits(0x3f90_ad3a_e322_da11),
    ];
    if x > 4.503599627370496e15 {
        return ATANHI[4];
    }
    let id: i32;
    if x < 0.4375 {
        if x < 1.4901161193847656e-8 {
            return x;
        }
        id = -1;
    } else if x < 0.6875 {
        id = 1;
        x = (2.0 * x - 1.0) / (2.0 + x);
    } else if x < 1.1875 {
        id = 2;
        x = (x - 1.0) / (x + 1.0);
    } else if x < 2.4375 {
        id = 3;
        x = (x - 1.5) / (1.0 + 1.5 * x);
    } else {
        id = 4;
        x = -1.0 / x;
    }
    let z = x * x;
    let w = z * z;
    let s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
    let s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
    if id < 0 {
        x - x * (s1 + s2)
    } else {
        let i = id as usize;
        ATANHI[i] - ((x * (s1 + s2) - ATANLO[i]) - x)
    }
}

/// IEEE-754 `atan2(y, x)` (`FPATAN`: `atan2(ST(1), ST(0))`).
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if y.is_nan() {
        return quiet_nan(y);
    }
    let y_neg = y.is_sign_negative();
    let x_neg = x.is_sign_negative();
    let pi = core::f64::consts::PI;
    let pi_2 = core::f64::consts::FRAC_PI_2;
    let pi_4 = core::f64::consts::FRAC_PI_4;
    if y == 0.0 {
        return if !x_neg {
            y
        } else if y_neg {
            -pi
        } else {
            pi
        };
    }
    if x == 0.0 {
        return if y_neg { -pi_2 } else { pi_2 };
    }
    if x.is_infinite() {
        if y.is_infinite() {
            let a = if x_neg { 3.0 * pi_4 } else { pi_4 };
            return if y_neg { -a } else { a };
        }
        return if x_neg {
            if y_neg { -pi } else { pi }
        } else if y_neg {
            -0.0
        } else {
            0.0
        };
    }
    if y.is_infinite() {
        return if y_neg { -pi_2 } else { pi_2 };
    }
    let ay = y.abs();
    let ax = x.abs();
    let r = if ay > ax {
        pi_2 - atan_pos(ax / ay)
    } else {
        atan_pos(ay / ax)
    };
    let ang = if x_neg { pi - r } else { r };
    if y_neg { -ang } else { ang }
}

/// `2^x - 1` for `|x| <= 0.5`.
fn f2xm1_half(x: f64) -> f64 {
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    const Q1: f64 = f64::from_bits(0xbfa1_1111_1111_10f4);
    const Q2: f64 = f64::from_bits(0x3f5a_01a0_19fe_5585);
    const Q3: f64 = f64::from_bits(0xbf14_ce19_9eaa_dbb7);
    const Q4: f64 = f64::from_bits(0x3ed0_cfca_86e6_5239);
    const Q5: f64 = f64::from_bits(0xbe8a_fdb7_6e09_c32d);
    if x == 0.0 {
        return x;
    }
    // Exact double-double product `x * ln(2) = u + c`.
    let xh = f64::from_bits(x.to_bits() & 0xffff_ffff_f800_0000);
    let xl = x - xh;
    let u = x * core::f64::consts::LN_2;
    let c = ((xh * LN2_HI - u) + xh * LN2_LO + xl * LN2_HI) + xl * LN2_LO;
    let hfx = 0.5 * u;
    let hxs = u * hfx;
    let r1 = 1.0 + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    let t = 3.0 - r1 * hfx;
    let e = hxs * ((r1 - t) / (6.0 - u * t));
    // expm1(u + c) = expm1(u) + c * exp(u)
    let em1 = u - (u * e - hxs);
    em1 + c * (1.0 + em1)
}

/// x87 `F2XM1`: `2^x - 1` (domain `[-1.0, +1.0]`).
pub fn f2xm1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x == 0.0 {
        return x;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x == -1.0 {
        return -0.5;
    }
    if x > 0.5 && x < 1.0 {
        2.0 * f2xm1_half(x - 1.0) + 1.0
    } else if x < -0.5 && x > -1.0 {
        0.5 * f2xm1_half(x + 1.0) - 0.5
    } else if x.abs() <= 0.5 {
        f2xm1_half(x)
    } else {
        // Out of SDM [-1, 1] domain (undefined on x87; compute best-effort 2^x - 1).
        if x >= 1024.0 {
            f64::INFINITY
        } else if x <= -54.0 {
            -1.0
        } else {
            let k = round_nearest_i64(x) as i32;
            let r = x - k as f64;
            ldexp_f64(f2xm1_half(r) + 1.0, k) - 1.0
        }
    }
}

/// FDLIBM `log2(1 + f)` kernel for `f ∈ [sqrt(2)/2 - 1, sqrt(2) - 1]`.
fn log2_1p_kernel(f: f64) -> f64 {
    const L1: f64 = f64::from_bits(0x3fe5_5555_5555_5593);
    const L2: f64 = f64::from_bits(0x3fd9_9999_9997_fa04);
    const L3: f64 = f64::from_bits(0x3fd2_4924_9422_9359);
    const L4: f64 = f64::from_bits(0x3fcc_71c5_1d8e_78af);
    const L5: f64 = f64::from_bits(0x3fc7_4664_96cb_03de);
    const L6: f64 = f64::from_bits(0x3fc3_9a09_d078_c69f);
    const L7: f64 = f64::from_bits(0x3fc2_f112_df3e_5244);
    const IVLN2_HI: f64 = f64::from_bits(0x3ff7_1547_6520_0000);
    const IVLN2_LO: f64 = f64::from_bits(0x3de7_05fc_2eef_a200);
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (L2 + w * (L4 + w * L6));
    let t2 = z * (L1 + w * (L3 + w * (L5 + w * L7)));
    let r = t1 + t2;
    let hfsq = 0.5 * f * f;
    let ln_hi = f64::from_bits((f - hfsq).to_bits() & 0xffff_ffff_f800_0000);
    let ln_lo = (f - ln_hi) - hfsq + s * (hfsq + r);
    ln_hi * IVLN2_HI + (ln_lo * IVLN2_HI + (ln_hi + ln_lo) * IVLN2_LO)
}

/// `log2(x)` for positive finite `x`.
pub fn log2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::from_bits(QNAN_INDEF);
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (mut exp, mut sig) = split_exp_sig(x);
    if sig > core::f64::consts::SQRT_2 {
        sig *= 0.5;
        exp += 1;
    }
    exp as f64 + log2_1p_kernel(sig - 1.0)
}

/// `y * log2(x)` (`FYL2X`).
pub fn fyl2x_f64(y: f64, x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if y.is_nan() {
        return quiet_nan(y);
    }
    y * log2_f64(x)
}

/// `y * log2(1 + x)` (`FYL2XP1`).
pub fn fyl2xp1_f64(y: f64, x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if y.is_nan() {
        return quiet_nan(y);
    }
    if x == 0.0 {
        return y * x;
    }
    let l = if (-0.2928932188134525..=0.41421356237309505).contains(&x) {
        log2_1p_kernel(x)
    } else {
        log2_f64(1.0 + x)
    };
    y * l
}

/// Exact IEEE-754 `FPREM` (`ieee = false`, truncated quotient) and `FPREM1`
/// (`ieee = true`, nearest-even quotient). Returns `(remainder, q_low_3_bits, partial)`.
///
/// Per Intel SDM, when `exp(|x|) - exp(|y|) >= 64`, both `FPREM` and `FPREM1` perform
/// a partial truncated reduction by `N` bits (`32 <= N <= 63`, here `32 + (D & 31)`)
/// and return `partial = true` (`FSW.C2 = 1`) so caller loops converge step by step.
pub fn fprem_f64(x: f64, y: f64, ieee: bool) -> (f64, u8, bool) {
    if x.is_nan() {
        return (quiet_nan(x), 0, false);
    }
    if y.is_nan() {
        return (quiet_nan(y), 0, false);
    }
    if x.is_infinite() || y == 0.0 {
        return (f64::from_bits(QNAN_INDEF), 0, false);
    }
    if x == 0.0 || y.is_infinite() {
        return (x, 0, false);
    }
    let sx = x.is_sign_negative();
    let (ex, sig_x) = split_exp_sig(x.abs());
    let (ey, sig_y) = split_exp_sig(y.abs());
    let mx = (1u64 << 52) | (sig_x.to_bits() & 0x000f_ffff_ffff_ffff);
    let my = (1u64 << 52) | (sig_y.to_bits() & 0x000f_ffff_ffff_ffff);

    let mut rem: u64;
    let mut q_low: u64 = 0;
    let mut res_sign = sx;

    if ex < ey {
        // |x| < |y|
        if ieee && ex == ey - 1 && mx > my {
            // |x| > 0.5 * |y|: nearest quotient is 1, rem = |x| - |y| (flipped sign).
            // Exact difference: my * 2^ey - mx * 2^(ey - 1) = (2*my - mx) * 2^(ey - 1).
            rem = (my << 1) - mx;
            q_low = 1;
            res_sign = !sx;
            return (
                pack_sig_exp(res_sign, ey - 1, rem),
                (q_low & 7) as u8,
                false,
            );
        }
        return (x, 0, false);
    }

    let d = (ex - ey) as u32;
    let partial = d >= 64;
    let (n, shift) = if partial {
        let n = 32 + (d & 31);
        (n, (d - n) as i32)
    } else {
        (d, 0)
    };
    rem = mx;
    for _ in 0..n {
        q_low = q_low.wrapping_shl(1);
        if rem >= my {
            rem -= my;
            q_low |= 1;
        }
        rem <<= 1;
    }
    q_low = q_low.wrapping_shl(1);
    if rem >= my {
        rem -= my;
        q_low |= 1;
    }

    if partial {
        if rem == 0 {
            return (if sx { -0.0 } else { 0.0 }, 0, true);
        }
        return (pack_sig_exp(sx, ey + shift, rem), 0, true);
    }

    if ieee {
        let twice = rem << 1;
        if twice > my || (twice == my && (q_low & 1) != 0) {
            rem = my - rem;
            q_low = q_low.wrapping_add(1);
            res_sign = !sx;
        }
    }

    if rem == 0 {
        // SDM: zero remainder always takes the sign of the dividend x.
        return (if sx { -0.0 } else { 0.0 }, (q_low & 7) as u8, false);
    }
    (pack_sig_exp(res_sign, ey, rem), (q_low & 7) as u8, false)
}

/// Pack exact `(sign, exp, sig)` representing `(-1)^sign * (sig / 2^52) * 2^exp`
/// into an `f64` (exact: `sig` has at most 53 significant bits and `exp >= -1074`).
fn pack_sig_exp(neg: bool, exp: i32, sig: u64) -> f64 {
    let lz = sig.leading_zeros() as i32;
    let shift = lz - 11; // shifts bit 52 into position (>0 left, <0 right)
    let norm_sig = if shift >= 0 {
        sig << (shift as u32)
    } else {
        sig >> ((-shift) as u32)
    };
    let e = exp - shift;
    let sign = if neg { 1u64 << 63 } else { 0 };
    if e >= -1022 {
        let biased = (e + 1023) as u64;
        f64::from_bits(sign | (biased << 52) | (norm_sig & 0x000f_ffff_ffff_ffff))
    } else {
        let sub_shift = (-1022 - e) as u32;
        if sub_shift >= 64 {
            f64::from_bits(sign)
        } else {
            f64::from_bits(sign | (norm_sig >> sub_shift))
        }
    }
}

/// x87 `FSCALE`: `st(0) * 2^{trunc(st(1))}`.
pub fn fscale_f64(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if y.is_nan() {
        return quiet_nan(y);
    }
    if y.is_infinite() {
        if y.is_sign_negative() {
            return if x.is_infinite() {
                f64::from_bits(QNAN_INDEF)
            } else if x.is_sign_negative() {
                -0.0
            } else {
                0.0
            };
        } else {
            return if x == 0.0 {
                f64::from_bits(QNAN_INDEF)
            } else if x.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let t = trunc_f64(y);
    let k = if t > 4096.0 {
        4096
    } else if t < -4096.0 {
        -4096
    } else {
        t as i32
    };
    ldexp_f64(x, k)
}

/// x87 `FXTRACT`: returns `(exponent, significand)` where `ST(1) = exp`, `ST(0) = sig`.
pub fn fxtract_f64(x: f64) -> (f64, f64) {
    if x.is_nan() {
        let q = quiet_nan(x);
        return (q, q);
    }
    if x == 0.0 {
        return (f64::NEG_INFINITY, x);
    }
    if x.is_infinite() {
        return (f64::INFINITY, x);
    }
    let (exp, sig) = split_exp_sig(x);
    (exp as f64, sig)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> u64 {
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        if a == 0.0 && b == 0.0 {
            return u64::from(a.is_sign_negative() != b.is_sign_negative());
        }
        let ia = a.to_bits() as i64;
        let ib = b.to_bits() as i64;
        // Convert sign-magnitude to ordered two's complement.
        let ord = |x: i64| if x < 0 { i64::MIN - x } else { x };
        ord(ia).abs_diff(ord(ib))
    }

    #[test]
    fn f64_f80_round_trip_normals_subnormals_specials() {
        let vals = [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            core::f64::consts::PI,
            -core::f64::consts::E,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),                     // smallest f64 subnormal
            f64::from_bits(0x000f_ffff_ffff_ffff), // largest f64 subnormal
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for v in vals {
            let (lo, hi) = f64_to_f80(v.to_bits());
            let back = f80_to_f64(lo, hi, 0);
            assert_eq!(back, v.to_bits(), "v={v:?} lo={lo:#x} hi={hi:#x}");
        }
        // Binary80 pi constant: 0x4000 c90fdaa22168c235 -> rounds to f64::consts::PI.
        assert_eq!(
            f80_to_f64(0xc90f_daa2_2168_c235, 0x4000, 0),
            core::f64::consts::PI.to_bits()
        );
        // Binary80 rounding modes on 1.0 + 2^-53 + 2^-63 (between 1.0 and 1.0 + 2^-52):
        let lo = (1u64 << 63) | (1u64 << 10) | 1;
        let hi = 0x3fff; // exp = 0 -> 1.0 + 2^-53 + 2^-63
        assert_eq!(f80_to_f64(lo, hi, 0), (1.0f64.to_bits()) + 1); // RNE -> up
        assert_eq!(f80_to_f64(lo, hi, 1), 1.0f64.to_bits()); // RD -> down
        assert_eq!(f80_to_f64(lo, hi, 2), (1.0f64.to_bits()) + 1); // RU -> up
        assert_eq!(f80_to_f64(lo, hi, 3), 1.0f64.to_bits()); // RZ -> down
        // Binary80 overflow to f64: exp = 16383 + 2000 -> Inf under RNE, MAX under RZ.
        assert_eq!(
            f80_to_f64(1u64 << 63, 16383 + 2000, 0),
            f64::INFINITY.to_bits()
        );
        assert_eq!(f80_to_f64(1u64 << 63, 16383 + 2000, 3), f64::MAX.to_bits());
        // Binary80 underflow to f64 subnormal: 2^-1074.
        assert_eq!(f80_to_f64(1u64 << 63, 16383 - 1074, 0), 1u64);
    }

    #[test]
    fn transcendentals_match_std_within_2_ulp() {
        let angles = [
            0.0f64,
            -0.0,
            1e-12,
            0.123456789,
            core::f64::consts::FRAC_PI_4,
            1.0,
            core::f64::consts::FRAC_PI_2,
            2.5,
            core::f64::consts::PI,
            -3.7,
            100.0,
            -123456.789,
            1e7,
            -1e12,
            1e15,
        ];
        for x in angles {
            let (s, c) = sin_cos_f64(x);
            let rs = x.sin();
            let rc = x.cos();
            assert!(
                ulp_diff(s, rs) <= 2,
                "sin({x}): got {s:?} want {rs:?} ulp={}",
                ulp_diff(s, rs)
            );
            assert!(
                ulp_diff(c, rc) <= 2,
                "cos({x}): got {c:?} want {rc:?} ulp={}",
                ulp_diff(c, rc)
            );
            let t = tan_f64(x);
            let rt = x.tan();
            assert!(
                ulp_diff(t, rt) <= 4,
                "tan({x}): got {t:?} want {rt:?} ulp={}",
                ulp_diff(t, rt)
            );
        }
        // atan2 across all 4 quadrants and axes.
        for y in [-100.0, -1.5, -0.3, -0.0, 0.0, 0.3, 1.5, 100.0] {
            for x in [-100.0, -1.5, -0.3, -0.0, 0.0, 0.3, 1.5, 100.0] {
                let got = atan2_f64(y, x);
                let want = y.atan2(x);
                assert!(
                    ulp_diff(got, want) <= 2,
                    "atan2({y}, {x}): got {got:?} want {want:?}"
                );
            }
        }
        // f2xm1 on [-1, 1] (use exp_m1 to avoid catastrophic cancellation in `x.exp2() - 1.0`).
        for k in -20..=20 {
            let x = k as f64 / 20.0;
            let got = f2xm1_f64(x);
            let want = (x * core::f64::consts::LN_2).exp_m1();
            assert!(
                ulp_diff(got, want) <= 2,
                "f2xm1({x}): got {got:?} want {want:?} ulp={}",
                ulp_diff(got, want)
            );
        }
        // fyl2x / fyl2xp1.
        for x in [
            1e-300,
            1e-10,
            0.5,
            core::f64::consts::FRAC_1_SQRT_2,
            1.0,
            1.5,
            2.0,
            10.0,
            1e100,
        ] {
            let got = log2_f64(x);
            let want = x.log2();
            assert!(
                ulp_diff(got, want) <= 2,
                "log2({x}): got {got:?} want {want:?} ulp={}",
                ulp_diff(got, want)
            );
        }
        for x in [-0.25, -1e-12, 0.0, 1e-12, 1e-5, 0.25] {
            let got = fyl2xp1_f64(1.0, x);
            let want = x.ln_1p() / core::f64::consts::LN_2;
            assert!(
                ulp_diff(got, want) <= 2,
                "log2p1({x}): got {got:?} want {want:?} ulp={}",
                ulp_diff(got, want)
            );
        }
        // fprem / fprem1 exactness and partial reduction (C2 = 1 when D >= 64).
        let (r, q, partial) = fprem_f64(10.5, 3.0, false);
        assert_eq!((r, q, partial), (1.5, 3, false));
        let (r, q, partial) = fprem_f64(10.5, 3.0, true);
        assert_eq!((r, q, partial), (-1.5, 4, false)); // 10.5 / 3 = 3.5 -> tie rounds to even 4!
        let (r, q, partial) = fprem_f64(7.5, 3.0, true);
        assert_eq!((r, q, partial), (1.5, 2, false)); // 7.5 / 3 = 2.5 -> tie rounds to even 2!
        let (mut r, _, mut partial) = fprem_f64(1e100, 3.0, false);
        assert!(partial, "D=331 >= 64 must perform partial reduction");
        assert_eq!(r.to_bits(), 0x5203_e800_0000_0000);
        let mut steps = 1;
        while partial {
            let next = fprem_f64(r, 3.0, false);
            r = next.0;
            partial = next.2;
            steps += 1;
            assert!(steps <= 16);
        }
        assert!((0.0..3.0).contains(&r));
        // fscale / fxtract.
        assert_eq!(fscale_f64(1.5, 3.9), 12.0);
        assert_eq!(fscale_f64(1.5, -2.9), 0.375);
        assert_eq!(fxtract_f64(-6.0), (2.0, -1.5));
    }
}
