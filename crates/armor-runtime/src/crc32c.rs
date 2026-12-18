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
fn update(crc: u32, bytes: &[u8]) -> u32 {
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

/// ARMv8 CRC32 instructions: 8 bytes per `crc32cx`, then the tail by byte.
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "arm64ec"),
    target_feature = "crc"
))]
pub(crate) fn update_hw(mut crc: u32, bytes: &[u8]) -> u32 {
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
    }
}
