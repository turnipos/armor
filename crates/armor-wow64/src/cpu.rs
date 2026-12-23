//! What the 32-bit guest is told about the CPU: `IsProcessorFeaturePresent`
//! (`PF_*`) and `SYSTEM_CPU_INFORMATION`, both from `armor_core::cpuid`
//! (the table translated CPUID reads too). 32-bit mode has no CMPXCHG16B
//! and no RDFSBASE/WRFSBASE, so those read false.

use armor_core::cpuid::{XCR0, XCR0_AVX, ecx1, query_with_avx};

const fn bit(r: u32, b: u32) -> bool {
    r & (1 << b) != 0
}

/// `BTCpuIsProcessorFeaturePresent(PF_*)` with explicit AVX toggle.
pub fn feature_present_for(pf: u32, avx: bool) -> bool {
    let [_, _, c1, d1] = query_with_avx(1, 0, avx);
    let [_, b7, _, _] = query_with_avx(7, 0, avx);
    let [_, _, _, dx] = query_with_avx(0x8000_0001, 0, avx);
    let xcr0 = if avx { XCR0_AVX } else { XCR0 };
    let avx_usable = c1 & ecx1::AVX != 0 && c1 & ecx1::OSXSAVE != 0 && xcr0 & 6 == 6;
    match pf {
        0 => false,                 // PF_FLOATING_POINT_PRECISION_ERRATA
        1 => !bit(d1, 0),           // PF_FLOATING_POINT_EMULATED
        2 => bit(d1, 8),            // PF_COMPARE_EXCHANGE_DOUBLE
        3 => bit(d1, 23),           // PF_MMX_INSTRUCTIONS_AVAILABLE
        6 => bit(d1, 25),           // PF_XMMI_INSTRUCTIONS_AVAILABLE
        7 => bit(dx, 31),           // PF_3DNOW_INSTRUCTIONS_AVAILABLE
        8 => bit(d1, 4),            // PF_RDTSC_INSTRUCTION_AVAILABLE
        9 => bit(d1, 6),            // PF_PAE_ENABLED
        10 | 11 => bit(d1, 26),     // PF_XMMI64_*, PF_SSE_DAZ_MODE_AVAILABLE
        12 => bit(dx, 20),          // PF_NX_ENABLED
        13 => c1 & ecx1::SSE3 != 0, // PF_SSE3_INSTRUCTIONS_AVAILABLE
        14 => false,                // PF_COMPARE_EXCHANGE128 (64-bit only)
        17 => c1 & ecx1::XSAVE != 0 && c1 & ecx1::OSXSAVE != 0, // PF_XSAVE_ENABLED
        22 => false,                // PF_RDWRFSGSBASE_AVAILABLE (64-bit only)
        23 => true,                 // PF_FASTFAIL_AVAILABLE
        28 => bit(c1, 30),          // PF_RDRAND_INSTRUCTION_AVAILABLE
        32 => bit(dx, 27),          // PF_RDTSCP_INSTRUCTION_AVAILABLE
        36 => c1 & ecx1::SSSE3 != 0, // PF_SSSE3_INSTRUCTIONS_AVAILABLE
        37 => c1 & ecx1::SSE41 != 0, // PF_SSE4_1_INSTRUCTIONS_AVAILABLE
        38 => c1 & ecx1::SSE42 != 0, // PF_SSE4_2_INSTRUCTIONS_AVAILABLE
        39 => avx_usable,           // PF_AVX_INSTRUCTIONS_AVAILABLE
        40 => avx_usable && bit(b7, 5), // PF_AVX2_INSTRUCTIONS_AVAILABLE
        42 => bit(b7, 9),           // PF_ERMS_AVAILABLE
        60 => bit(b7, 8),           // PF_BMI2_INSTRUCTIONS_AVAILABLE
        _ => false,
    }
}

/// `BTCpuIsProcessorFeaturePresent(PF_*)` (baseline non-AVX view).
pub fn feature_present(pf: u32) -> bool {
    feature_present_for(pf, false)
}

pub const PROCESSOR_ARCHITECTURE_INTEL: u16 = 0;

/// `SYSTEM_CPU_INFORMATION` fields Armor fills (architecture, level,
/// revision, feature bits; `MaximumProcessors` is Wine's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuInfo {
    pub architecture: u16,
    pub level: u16,
    pub revision: u16,
    pub feature_bits: u32,
}

/// The guest's `SYSTEM_CPU_INFORMATION`: Wine's i386 feature-bit recipe
/// (`dlls/ntdll/unix/system.c:478-492`, f62d10f7) over Armor's PF answers,
/// adding AVX/AVX2 feature bits when `avx` is enabled.
pub fn cpu_info_for(avx: bool) -> CpuInfo {
    let [eax1, _, _, _] = query_with_avx(1, 0, avx);
    let pf = |n| feature_present_for(n, avx);
    let has = [
        (true, 0x0000_0275),   // vme | pge | pse | mtrr (Wine's i386 base)
        (pf(8), 0x0000_0002),  // tsc
        (pf(2), 0x0000_0080),  // cx8
        (pf(3), 0x0000_0100),  // mmx
        (pf(6), 0x0004_2800),  // sse | fxsr | clfsh
        (pf(10), 0x0001_0000), // sse2
        (pf(13), 0x0008_0000), // sse3
        (pf(28), 0x0200_0000), // rdrand
        (pf(12), 0x2000_0000), // nx
        (pf(7), 0x0000_4000),  // 3dnow
        (true, 0x0800_0000),   // intel (the guest CPU says GenuineIntel)
        (pf(39), 0x4000_0000), // avx
        (pf(40), 0x8000_0000), // avx2
    ];
    let family = (eax1 >> 8) & 0xf;
    let model = ((eax1 >> 4) & 0xf) | ((eax1 >> 12) & 0xf0);
    let stepping = eax1 & 0xf;
    CpuInfo {
        architecture: PROCESSOR_ARCHITECTURE_INTEL,
        level: family as u16,
        revision: (model << 8 | stepping) as u16,
        feature_bits: has.iter().filter(|h| h.0).fold(0, |a, h| a | h.1),
    }
}

pub fn cpu_info() -> CpuInfo {
    cpu_info_for(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn westmere_class_32_bit_guest() {
        assert!(feature_present(2)); // CX8
        assert!(feature_present(6)); // SSE
        assert!(feature_present(10)); // SSE2
        assert!(feature_present(38)); // SSE4.2
        assert!(!feature_present(14), "no CMPXCHG16B in 32-bit mode");
        assert!(!feature_present(22), "no FSGSBASE in 32-bit mode");
        assert!(!feature_present(39), "AVX off when avx=false");
        assert!(!feature_present(40), "AVX2 off when avx=false");
        assert!(!feature_present(60), "BMI2 off when avx=false");
        assert!(feature_present_for(39, true), "AVX on when avx=true");
        assert!(feature_present_for(40, true), "AVX2 on when avx=true");
        assert!(feature_present_for(60, true), "BMI2 on when avx=true");
        assert!(!feature_present_for(14, true), "no CX16 even with AVX");
        assert!(!feature_present_for(22, true), "no FSGSBASE even with AVX");
        assert!(!feature_present(9999));
        let i = cpu_info();
        assert_eq!(i.architecture, PROCESSOR_ARCHITECTURE_INTEL);
        assert_eq!(i.level, 6);
        assert_eq!(i.revision, 0x2c02);
        let base_bits = 0x0000_0275
            | 0x2
            | 0x80
            | 0x100
            | 0x4_2800
            | 0x1_0000
            | 0x8_0000
            | 0x2000_0000
            | 0x0800_0000;
        // Base | tsc | cx8 | mmx | sse/fxsr/clfsh | sse2 | sse3 | nx | intel.
        assert_eq!(i.feature_bits, base_bits);
        let i_avx = cpu_info_for(true);
        assert_eq!(i_avx.feature_bits, base_bits | 0x4000_0000 | 0x8000_0000);
    }
}
