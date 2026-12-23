//! CRC-32C (Castagnoli, reflected polynomial `0x82F6_3B78`): the `.armorcache`
//! payload checksum. Built with `+crc` (both DLLs, `tools/build-armor-dll.sh`
//! and `crates/armor-wow64/build.sh`; Apple targets by default) it runs ARM's
//! `crc32cx`/`crc32cb`, 8 bytes per instruction; elsewhere a table loop with
//! bit-identical results. `core::arch::arm64ec` has no CRC intrinsics, so the
//! hardware path is inline asm on both `aarch64` and `arm64ec`.

const POLY: u32 = 0x82f6_3b78;

const TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

/// CRC-32C of `bytes` (init and final XOR `!0`; `"123456789"` → `0xE306_9283`).
pub fn crc32c(bytes: &[u8]) -> u32 {
    !update(!0, bytes)
}

/// Raw register update (no init or final XOR), hardware when compiled in.
pub fn update(crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "arm64ec"),
        target_feature = "crc"
    ))]
    {
        update_hw(crc, bytes)
    }
    #[cfg(not(all(
        any(target_arch = "aarch64", target_arch = "arm64ec"),
        target_feature = "crc"
    )))]
    {
        update_sw(crc, bytes)
    }
}

/// Single-instruction hardware hash `crc32cx wd, wzr, v` (seed 0, NO `!0`
/// init/final XOR). Bit-identical to translated code's inline L1 and asm L2
/// probe hash (`crc32cx w9, wzr, rip`).
#[inline]
pub fn crc32cx_zero(v: u64) -> u32 {
    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "arm64ec"),
        target_feature = "crc"
    ))]
    {
        let out: u32;
        // SAFETY: register-only `crc32cx` instruction; target enables `crc`.
        unsafe {
            core::arch::asm!(
                "crc32cx {out:w}, wzr, {v}",
                out = lateout(reg) out,
                v = in(reg) v,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }
    #[cfg(not(all(
        any(target_arch = "aarch64", target_arch = "arm64ec"),
        target_feature = "crc"
    )))]
    {
        update_sw(0, &v.to_le_bytes())
    }
}

/// [`crc32c`] by the portable table loop on every target (tests compare
/// the two).
pub fn crc32c_soft(bytes: &[u8]) -> u32 {
    !update_sw(!0, bytes)
}

/// The portable table loop.
fn update_sw(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = TABLE[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc
}

/// GF(2) matrix-vector product (reflected CRC-32C representation).
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
const fn gf2_mul(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if vec & 1 != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
const fn gf2_square(mat: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    let mut i = 0usize;
    while i < 32 {
        out[i] = gf2_mul(mat, mat[i]);
        i += 1;
    }
    out
}

/// Matrix that advances a CRC-32C state by `bytes` zero bytes (exact GF(2)
/// exponentiation of the reflected 1-bit shift operator).
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
const fn shift_matrix(mut bytes: usize) -> [u32; 32] {
    // 1-bit step operator (multiply by x mod POLY in reflected form).
    let mut odd = [0u32; 32];
    odd[0] = POLY;
    let mut row = 1u32;
    let mut i = 1usize;
    while i < 32 {
        odd[i] = row;
        row <<= 1;
        i += 1;
    }
    // 2, 4, 8 bits (1 byte).
    let even = gf2_square(&odd);
    let odd = gf2_square(&even);
    let mut step = gf2_square(&odd);
    // Identity matrix.
    let mut acc = [0u32; 32];
    let mut k = 0usize;
    while k < 32 {
        acc[k] = 1u32 << k;
        k += 1;
    }
    while bytes != 0 {
        if bytes & 1 != 0 {
            let mut next = [0u32; 32];
            let mut j = 0usize;
            while j < 32 {
                next[j] = gf2_mul(&step, acc[j]);
                j += 1;
            }
            acc = next;
        }
        step = gf2_square(&step);
        bytes >>= 1;
    }
    acc
}

/// 3-way parallel chunk size per lane (1024 B = 128 × 8 B words; 3 KiB total).
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
const LANE_BYTES: usize = 1024;
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
const SHIFT_LANE: [u32; 32] = shift_matrix(LANE_BYTES);
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
const SHIFT_2LANES: [u32; 32] = shift_matrix(LANE_BYTES * 2);

/// ARMv8 CRC32 instructions: 3-way parallel `crc32cx` over 3 KiB stripes to
/// saturate out-of-order pipelines, then 8-byte `crc32cx` and byte tail.
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
pub(crate) fn update_hw(mut crc: u32, mut bytes: &[u8]) -> u32 {
    while bytes.len() >= LANE_BYTES * 3 {
        let (stripe, rest) = bytes.split_at(LANE_BYTES * 3);
        let (a, bc) = stripe.split_at(LANE_BYTES);
        let (b, c) = bc.split_at(LANE_BYTES);
        let (aw, _) = a.as_chunks::<8>();
        let (bw, _) = b.as_chunks::<8>();
        let (cw, _) = c.as_chunks::<8>();
        let (mut c0, mut c1, mut c2) = (crc, 0u32, 0u32);
        for ((wa, wb), wc) in aw.iter().zip(bw.iter()).zip(cw.iter()) {
            let va = u64::from_le_bytes(*wa);
            let vb = u64::from_le_bytes(*wb);
            let vc = u64::from_le_bytes(*wc);
            // SAFETY: register-only instructions; the build enables `crc`.
            unsafe {
                core::arch::asm!(
                    "crc32cx {c0:w}, {c0:w}, {va}",
                    "crc32cx {c1:w}, {c1:w}, {vb}",
                    "crc32cx {c2:w}, {c2:w}, {vc}",
                    c0 = inout(reg) c0,
                    c1 = inout(reg) c1,
                    c2 = inout(reg) c2,
                    va = in(reg) va,
                    vb = in(reg) vb,
                    vc = in(reg) vc,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
        }
        crc = gf2_mul(&SHIFT_2LANES, c0) ^ gf2_mul(&SHIFT_LANE, c1) ^ c2;
        bytes = rest;
    }
    let (words, tail) = bytes.as_chunks::<8>();
    for w in words {
        let v = u64::from_le_bytes(*w);
        // SAFETY: register-only instruction; the build enables `crc`.
        unsafe {
            core::arch::asm!("crc32cx {c:w}, {c:w}, {v}", c = inout(reg) crc, v = in(reg) v,
                             options(pure, nomem, nostack, preserves_flags));
        }
    }
    for &b in tail {
        // SAFETY: as above.
        unsafe {
            core::arch::asm!("crc32cb {c:w}, {c:w}, {b:w}", c = inout(reg) crc, b = in(reg) b as u32,
                             options(pure, nomem, nostack, preserves_flags));
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn known_vectors() {
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(&[0u8; 32]), 0x8a91_36aa);
        assert_eq!(crc32c(&[0xffu8; 32]), 0x62a8_ab43);
        assert_eq!(!update_sw(!0, b"123456789"), 0xe306_9283);
    }

    /// Every length 0..=300 at every start offset 0..8 of an odd-sized
    /// buffer: the hardware path (when built in) equals the table loop.
    #[test]
    fn hardware_matches_software_on_any_length_and_alignment() {
        let buf: Vec<u8> = (0..320u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for off in 0..8 {
            for len in 0..=300 {
                let s = &buf[off..off + len];
                let sw = !update_sw(!0, s);
                assert_eq!(crc32c(s), sw, "off {off} len {len}");
                #[cfg(all(
                    any(target_arch = "aarch64", target_arch = "arm64ec"),
                    target_feature = "crc"
                ))]
                assert_eq!(!update_hw(!0, s), sw, "hw off {off} len {len}");
            }
        }
        // Chained updates equal one pass.
        let (a, b) = buf.split_at(77);
        assert_eq!(!update(update(!0, a), b), crc32c(&buf));
        // Multi-stripe parallel path (>= 3 KiB) matches software bit-for-bit
        // across stripe boundaries and odd offsets.
        let big: Vec<u8> = (0..10_000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for &len in &[3071usize, 3072, 3073, 3080, 6144, 6151, 9216, 9993] {
            for off in 0..8 {
                let s = &big[off..off + len];
                assert_eq!(crc32c(s), crc32c_soft(s), "big off {off} len {len}");
            }
        }
        // `crc32cx_zero` matches `update_sw(0, &v.to_le_bytes())` bit-for-bit.
        for &v in &[
            0u64,
            1,
            0x40_1000,
            0x1_4000_1234,
            0x7fff_8000_0010,
            0xdead_beef_cafe_babe,
            u64::MAX,
        ] {
            assert_eq!(crc32cx_zero(v), update_sw(0, &v.to_le_bytes()), "v={v:#x}");
        }
    }
}
