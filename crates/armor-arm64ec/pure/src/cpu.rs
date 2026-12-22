//! CPUID-derived `IsProcessorFeaturePresent` (`PF_*`), `SYSTEM_CPU_INFORMATION`
//! `CPU_FEATURE_*` bitmask, and ARM64 ID register feature decoding.

use armor_core::cpuid::{XCR0, XCR0_AVX, ecx1, query_with_avx};
use armor_runtime::HostFeatures;

struct Cpu {
    c1: u32,
    d1: u32,
    b7: u32,
    dx: u32,
    avx_on: bool,
}

impl Cpu {
    fn from_avx(avx_on: bool) -> Self {
        let [_, _, c1, d1] = query_with_avx(1, 0, avx_on);
        let [_, b7, _, _] = query_with_avx(7, 0, avx_on);
        let [_, _, _, dx] = query_with_avx(0x8000_0001, 0, avx_on);
        Self {
            c1,
            d1,
            b7,
            dx,
            avx_on,
        }
    }

    fn avx(&self) -> bool {
        let xcr0 = if self.avx_on { XCR0_AVX } else { XCR0 };
        self.c1 & ecx1::AVX != 0 && self.c1 & ecx1::OSXSAVE != 0 && xcr0 & 6 == 6
    }
}

const fn bit(r: u32, b: u32) -> bool {
    r & (1 << b) != 0
}

/// `IsProcessorFeaturePresent` (`PF_*`) for the CPU advertised by
/// `armor_core::cpuid` with `avx_on`.
pub fn feature_present_for(pf: u32, avx_on: bool) -> bool {
    let p = Cpu::from_avx(avx_on);
    match pf {
        2 => bit(p.d1, 8),            // PF_COMPARE_EXCHANGE_DOUBLE
        3 => bit(p.d1, 23),           // PF_MMX_INSTRUCTIONS_AVAILABLE
        6 => bit(p.d1, 25),           // PF_XMMI_INSTRUCTIONS_AVAILABLE
        7 => bit(p.dx, 31),           // PF_3DNOW_INSTRUCTIONS_AVAILABLE
        8 => bit(p.d1, 4),            // PF_RDTSC_INSTRUCTION_AVAILABLE
        9 => bit(p.d1, 6),            // PF_PAE_ENABLED
        10 | 11 => bit(p.d1, 26),     // PF_XMMI64_*, PF_SSE_DAZ_MODE_AVAILABLE
        12 => bit(p.dx, 20),          // PF_NX_ENABLED
        13 => p.c1 & ecx1::SSE3 != 0, // PF_SSE3_INSTRUCTIONS_AVAILABLE
        14 => p.c1 & ecx1::CX16 != 0, // PF_COMPARE_EXCHANGE128
        17 => p.c1 & ecx1::XSAVE != 0 && p.c1 & ecx1::OSXSAVE != 0, // PF_XSAVE_ENABLED
        22 => bit(p.b7, 0),           // PF_RDWRFSGSBASE_AVAILABLE
        23 => true,                   // PF_FASTFAIL_AVAILABLE
        28 => bit(p.c1, 30),          // PF_RDRAND_INSTRUCTION_AVAILABLE
        32 => bit(p.dx, 27),          // PF_RDTSCP_INSTRUCTION_AVAILABLE
        36 => p.c1 & ecx1::SSSE3 != 0, // PF_SSSE3_INSTRUCTIONS_AVAILABLE
        37 => p.c1 & ecx1::SSE41 != 0, // PF_SSE4_1_INSTRUCTIONS_AVAILABLE
        38 => p.c1 & ecx1::SSE42 != 0, // PF_SSE4_2_INSTRUCTIONS_AVAILABLE
        39 => p.avx(),                // PF_AVX_INSTRUCTIONS_AVAILABLE
        40 => p.avx() && bit(p.b7, 5), // PF_AVX2_INSTRUCTIONS_AVAILABLE
        42 => bit(p.b7, 9),           // PF_ERMS_AVAILABLE
        _ => false,
    }
}

/// `SYSTEM_CPU_INFORMATION.ProcessorFeatureBits` (`CPU_FEATURE_*`, Wine
/// `include/winternl.h`) matching `armor_core::cpuid` with `avx_on`.
pub fn processor_feature_bits(avx_on: bool) -> u32 {
    let p = Cpu::from_avx(avx_on);
    let has = [
        (bit(p.d1, 4), 0x2),                   // TSC
        (bit(p.d1, 15), 0x8),                  // CMOV
        (bit(p.d1, 8), 0x80),                  // CX8
        (bit(p.d1, 23), 0x100),                // MMX
        (true, 0x200),                         // X86
        (bit(p.d1, 24), 0x800),                // FXSR
        (bit(p.d1, 25), 0x2000),               // SSE
        (p.c1 & ecx1::SSSE3 != 0, 0x8000),     // SSSE3
        (bit(p.d1, 26), 0x10000),              // SSE2
        (p.c1 & ecx1::SSE3 != 0, 0x80000),     // SSE3
        (p.c1 & ecx1::CX16 != 0, 0x100000),    // CX128
        (bit(p.d1, 6), 0x200000),              // PAE
        (bit(p.d1, 26), 0x400000),             // DAZ
        (p.c1 & ecx1::XSAVE != 0, 0x800000),   // XSAVE
        (p.c1 & ecx1::SSE41 != 0, 0x1000000),  // SSE41
        (p.c1 & ecx1::SSE42 != 0, 0x2000000),  // SSE42
        (bit(p.dx, 20), 0x20000000),           // NX
        (p.avx(), 0x40000000),                 // AVX
        (p.avx() && bit(p.b7, 5), 0x80000000), // AVX2
    ];
    has.iter().filter(|h| h.0).fold(0u32, |a, h| a | h.1)
}

/// Decode ARM64 `ID_AA64ISAR0/1/2_EL1` and `ID_AA64MMFR1/2_EL1` into
/// [`HostFeatures`], applying the `no_afp` and `no_crypto` overrides.
pub fn parse_features_from_id_regs(
    i0: u64,
    i1: u64,
    m1: u64,
    m2: u64,
    i2: u64,
    no_afp: bool,
    no_crypto: bool,
) -> HostFeatures {
    let f = |r: u64, lsb: u32| (r >> lsb) & 0xf;
    HostFeatures {
        lse: f(i0, 20) >= 2,
        flagm: f(i0, 52) >= 1,
        flagm2: f(i0, 52) >= 2,
        lrcpc: f(i1, 20) >= 1,
        lrcpc2: f(i1, 20) >= 2,
        lrcpc3: f(i1, 20) >= 3,
        afp: !no_afp && f(m1, 44) >= 1,
        rpres: f(i2, 4) >= 1,
        aes: !no_crypto && f(i0, 4) >= 1,
        pmull: !no_crypto && f(i0, 4) >= 2,
        sha: !no_crypto && f(i0, 8) >= 1 && f(i0, 12) >= 1,
        frintts: f(i1, 32) >= 1,
        lse2: f(m2, 32) >= 1,
        hw_tso: false,
        page_size: 4096,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_present_and_processor_bits_track_avx_toggle() {
        // Baseline SSE/SSE4.2/CX16/FASTFAIL always advertised
        for pf in [2, 6, 8, 10, 11, 12, 13, 14, 17, 23, 36, 37, 38] {
            assert!(feature_present_for(pf, true), "pf={pf} with avx=true");
            assert!(feature_present_for(pf, false), "pf={pf} with avx=false");
        }
        // Unknown PF returns false
        assert!(!feature_present_for(999, true));

        // AVX (39) and AVX2 (40) follow avx_on
        assert!(feature_present_for(39, true));
        assert!(feature_present_for(40, true));
        assert!(!feature_present_for(39, false));
        assert!(!feature_present_for(40, false));

        let bits_on = processor_feature_bits(true);
        let bits_off = processor_feature_bits(false);
        assert_ne!(bits_on & 0x4000_0000, 0); // AVX
        assert_ne!(bits_on & 0x8000_0000, 0); // AVX2
        assert_eq!(bits_off & 0xc000_0000, 0); // neither AVX nor AVX2
        // SSE4.2 stays set when AVX is off
        assert_ne!(bits_off & 0x0200_0000, 0);
    }

    #[test]
    fn id_reg_feature_decoding_and_overrides() {
        // Baseline v8.4: LSE=2 (i0[23:20]), FlagM2=2 (i0[55:52]), AES+PMULL=2 (i0[7:4]),
        // SHA1=1 (i0[11:8]), SHA2=1 (i0[15:12]), LRCPC2=2 (i1[23:20]), FRINTTS=1 (i1[35:32]),
        // AFP=1 (m1[47:44]), LSE2=1 (m2[35:32]), RPRES=1 (i2[7:4]).
        let i0 = (2 << 20) | (2 << 52) | (2 << 4) | (1 << 8) | (1 << 12);
        let i1 = (2 << 20) | (1 << 32);
        let m1 = 1 << 44;
        let m2 = 1 << 32;
        let i2 = 1 << 4;

        let f = parse_features_from_id_regs(i0, i1, m1, m2, i2, false, false);
        assert!(f.meets_baseline());
        assert!(f.lse && f.lse2 && f.flagm && f.flagm2 && f.lrcpc && f.lrcpc2 && !f.lrcpc3);
        assert!(f.afp && f.rpres && f.aes && f.pmull && f.sha && f.frintts);
        assert_eq!(f.page_size, 4096);

        let f_ov = parse_features_from_id_regs(i0, i1, m1, m2, i2, true, true);
        assert!(!f_ov.afp && !f_ov.aes && !f_ov.pmull && !f_ov.sha);

        // Missing LSE2 drops below baseline
        let f_no_lse2 = parse_features_from_id_regs(i0, i1, m1, 0, i2, false, false);
        assert!(!f_no_lse2.lse2);
        assert!(!f_no_lse2.meets_baseline());
    }
}
