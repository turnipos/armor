//! The guest-visible CPU (docs/runtime.md §5.8). The base table is a
//! Westmere-class x86-64 with SSE up to SSE4.2, POPCNT, CMPXCHG16B, MOVBE and
//! XSAVE (XCR0 = x87 | SSE), and no AVX, FMA, F16C, BMI1/2, LZCNT, ADX, AES-NI
//! or SHA; [`query_with_avx`] adds AVX/AVX2/FMA3/F16C/BMI1/2/LZCNT (what the
//! 64-bit frontends advertise by default), and host crypto adds AES-NI,
//! PCLMULQDQ and SHA.
//! RDTSC counts at 1 GHz and the TSC is invariant. Translated CPUID, the
//! runtime's `IsProcessorFeaturePresent` and XGETBV all read this table.

/// Leaf 1 ECX bits.
pub mod ecx1 {
    pub const SSE3: u32 = 1 << 0;
    pub const PCLMULQDQ: u32 = 1 << 1;
    pub const SSSE3: u32 = 1 << 9;
    pub const FMA: u32 = 1 << 12;
    pub const CX16: u32 = 1 << 13;
    pub const SSE41: u32 = 1 << 19;
    pub const SSE42: u32 = 1 << 20;
    pub const MOVBE: u32 = 1 << 22;
    pub const POPCNT: u32 = 1 << 23;
    pub const AES: u32 = 1 << 25;
    pub const XSAVE: u32 = 1 << 26;
    pub const OSXSAVE: u32 = 1 << 27;
    pub const AVX: u32 = 1 << 28;
    pub const F16C: u32 = 1 << 29;
}

/// Leaf 7 subleaf 0 EBX bits.
pub mod ebx7 {
    pub const BMI1: u32 = 1 << 3;
    pub const AVX2: u32 = 1 << 5;
    pub const BMI2: u32 = 1 << 8;
    pub const ADX: u32 = 1 << 19;
    pub const SHA: u32 = 1 << 29;
}

/// Leaf 1 EDX bits.
pub mod edx1 {
    pub const HTT: u32 = 1 << 28;
}

/// Leaf 1 EDX: FPU VME DE PSE TSC MSR PAE MCE CX8 APIC SEP MTRR PGE MCA CMOV
/// PAT PSE36 CLFSH MMX FXSR SSE SSE2.
pub const EDX1: u32 = 0x078B_FBFF;
/// XCR0: x87 and SSE state.
pub const XCR0: u64 = 3;
/// XCR0 with AVX enabled: x87, SSE, and YMM high-128 state.
pub const XCR0_AVX: u64 = 7;
/// RDTSC frequency.
pub const TSC_HZ: u64 = 1_000_000_000;

const fn w(s: &[u8; 16], k: usize) -> u32 {
    u32::from_le_bytes([s[k], s[k + 1], s[k + 2], s[k + 3]])
}

const fn s4(s: &[u8; 16]) -> [u32; 4] {
    [w(s, 0), w(s, 4), w(s, 8), w(s, 12)]
}

const BRAND: [[u32; 4]; 3] = [
    s4(b"Armor x86-64 SSE"),
    s4(b"4.2 @ 1.00GHz\0\0\0"),
    s4(b"\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"),
];

/// `(leaf, subleaf or None, [eax, ebx, ecx, edx])`. Leaves not listed (and
/// subleaves not listed) read as zeros.
pub const TABLE: &[(u32, Option<u32>, [u32; 4])] = &[
    // Max basic leaf 0x16, "GenuineIntel".
    (0, None, [0x16, 0x756e_6547, 0x6c65_746e, 0x4965_6e69]),
    // Family 6 model 0x2C (Westmere) stepping 2; 64-byte CLFLUSH line, 1 logical CPU.
    (
        1,
        None,
        [
            0x0002_06C2,
            0x0001_0800,
            ecx1::SSE3
                | ecx1::SSSE3
                | ecx1::CX16
                | ecx1::SSE41
                | ecx1::SSE42
                | ecx1::MOVBE
                | ecx1::POPCNT
                | ecx1::XSAVE
                | ecx1::OSXSAVE,
            EDX1,
        ],
    ),
    // Structured extended features: none (no BMI1/2, AVX2, ERMS).
    (7, Some(0), [0, 0, 0, 0]),
    // XSAVE: XCR0 bits 0–1 supported, 576-byte area (legacy 512 + header 64).
    (0xd, Some(0), [XCR0 as u32, 576, 576, 0]),
    (0xd, Some(1), [0, 0, 0, 0]),
    // TSC = crystal (ECX Hz) × EBX / EAX = 1 GHz.
    (0x15, None, [1, 1, TSC_HZ as u32, 0]),
    // Base, max and bus MHz.
    (0x16, None, [1000, 1000, 100, 0]),
    (0x8000_0000, None, [0x8000_0008, 0, 0, 0]),
    // LAHF/SAHF, PREFETCHW; SYSCALL, NX, RDTSCP, LM.
    (
        0x8000_0001,
        None,
        [0, 0, 1 | 1 << 8, 1 << 11 | 1 << 20 | 1 << 27 | 1 << 29],
    ),
    (0x8000_0002, None, BRAND[0]),
    (0x8000_0003, None, BRAND[1]),
    (0x8000_0004, None, BRAND[2]),
    // Extended L2 cache features: 256 KiB, 8-way (0x6), 64-byte line (UE4/Wwise GetCacheLineSize).
    (0x8000_0006, None, [0, 0, 0x0100_6040, 0]),
    // Invariant TSC.
    (0x8000_0007, None, [0, 0, 0, 1 << 8]),
    // 48-bit virtual and physical addresses.
    (0x8000_0008, None, [0x3030, 0, 0, 0]),
];

/// CPUID table when `Options.avx == true`: adds AVX, AVX2, FMA3, F16C, BMI1,
/// BMI2, ADX, LZCNT (ABM) and XSAVE YMM_Hi128 (XCR0 = 7, 832-byte XSAVE area).
pub const TABLE_AVX: &[(u32, Option<u32>, [u32; 4])] = &[
    // Max basic leaf 0x16, "GenuineIntel".
    (0, None, [0x16, 0x756e_6547, 0x6c65_746e, 0x4965_6e69]),
    // Family 6 model 0x3C (Haswell-class with AVX2/FMA/F16C/BMI1/BMI2).
    (
        1,
        None,
        [
            0x0003_06C3,
            0x0001_0800,
            ecx1::SSE3
                | ecx1::SSSE3
                | ecx1::FMA
                | ecx1::CX16
                | ecx1::SSE41
                | ecx1::SSE42
                | ecx1::MOVBE
                | ecx1::POPCNT
                | ecx1::XSAVE
                | ecx1::OSXSAVE
                | ecx1::AVX
                | ecx1::F16C,
            EDX1,
        ],
    ),
    // Structured extended features: BMI1 | AVX2 | BMI2 | ADX.
    (
        7,
        Some(0),
        [0, ebx7::BMI1 | ebx7::AVX2 | ebx7::BMI2 | ebx7::ADX, 0, 0],
    ),
    // XSAVE: XCR0 bits 0–2 supported, 832-byte area (legacy 512 + header 64 + YMM_Hi128 256).
    (0xd, Some(0), [XCR0_AVX as u32, 832, 832, 0]),
    (0xd, Some(1), [0, 0, 0, 0]),
    (0xd, Some(2), [256, 576, 0, 0]),
    // TSC = crystal (ECX Hz) × EBX / EAX = 1 GHz.
    (0x15, None, [1, 1, TSC_HZ as u32, 0]),
    // Base, max and bus MHz.
    (0x16, None, [1000, 1000, 100, 0]),
    (0x8000_0000, None, [0x8000_0008, 0, 0, 0]),
    // LAHF/SAHF, ABM/LZCNT, PREFETCHW; SYSCALL, NX, RDTSCP, LM.
    (
        0x8000_0001,
        None,
        [
            0,
            0,
            1 | 1 << 5 | 1 << 8,
            1 << 11 | 1 << 20 | 1 << 27 | 1 << 29,
        ],
    ),
    (0x8000_0002, None, BRAND[0]),
    (0x8000_0003, None, BRAND[1]),
    (0x8000_0004, None, BRAND[2]),
    // Extended L2 cache features: 256 KiB, 8-way (0x6), 64-byte line (UE4/Wwise GetCacheLineSize).
    (0x8000_0006, None, [0, 0, 0x0100_6040, 0]),
    // Invariant TSC.
    (0x8000_0007, None, [0, 0, 0, 1 << 8]),
    // 48-bit virtual and physical addresses.
    (0x8000_0008, None, [0x3030, 0, 0, 0]),
];

/// CPUID table for the given `avx` gating flag.
pub fn table(avx: bool) -> &'static [(u32, Option<u32>, [u32; 4])] {
    if avx { TABLE_AVX } else { TABLE }
}

/// CPUID for `leaf`/`subleaf` from the base table (AVX hidden).
pub fn query(leaf: u32, subleaf: u32) -> [u32; 4] {
    query_with_avx(leaf, subleaf, false)
}

/// Extra Leaf 1 ECX feature bits enabled by host crypto support (`aes` / `pmull`).
pub const fn leaf1_ecx_crypto(aes: bool, pmull: bool) -> u32 {
    (if aes { ecx1::AES } else { 0 }) | (if pmull { ecx1::PCLMULQDQ } else { 0 })
}

/// Extra Leaf 7 subleaf 0 EBX feature bits enabled by host crypto support (`sha`).
pub const fn leaf7_ebx_crypto(sha: bool) -> u32 {
    if sha { ebx7::SHA } else { 0 }
}

/// CPUID for `leaf`/`subleaf`, optionally advertising AVX/AVX2/FMA3/F16C/BMI1/BMI2.
pub fn query_with_avx(leaf: u32, subleaf: u32, avx: bool) -> [u32; 4] {
    if leaf == 4 {
        return leaf4(subleaf, 1);
    }
    if leaf == 0x0b {
        return leaf0b(subleaf, 1);
    }
    table(avx)
        .iter()
        .find(|(l, s, _)| *l == leaf && s.is_none_or(|s| s == subleaf))
        .map_or([0; 4], |e| e.2)
}

/// Leaf 4 (Deterministic Cache Parameters) for `subleaf` and `cpu_count`
/// logical cores (1..=255): L1d 32 KiB, L1i 32 KiB, L2 256 KiB (private),
/// L3 8 MiB (shared across all `n` cores), 64-byte line.
pub const fn leaf4(subleaf: u32, cpu_count: u8) -> [u32; 4] {
    let n = if cpu_count == 0 { 1 } else { cpu_count as u32 };
    let cores_m1 = (if n > 64 { 63 } else { n - 1 }) << 26;
    let share_all = (n - 1) << 14;
    match subleaf {
        // L1d: 32 KiB, 8-way, 64B line, 64 sets, self-init, private.
        0 => [0x121 | cores_m1, (7 << 22) | 63, 63, 0],
        // L1i: 32 KiB, 8-way, 64B line, 64 sets, self-init, private.
        1 => [0x122 | cores_m1, (7 << 22) | 63, 63, 0],
        // L2 unified: 256 KiB, 8-way, 64B line, 512 sets, self-init, private.
        2 => [0x143 | cores_m1, (7 << 22) | 63, 511, 0],
        // L3 unified: 8 MiB, 16-way, 64B line, 8192 sets, inclusive, shared.
        3 => [0x163 | share_all | cores_m1, (15 << 22) | 63, 8191, 2],
        _ => [0; 4],
    }
}

/// Leaf 0x0B (Extended Topology Enumeration) for `subleaf` and `cpu_count`
/// logical cores (1..=255): 1 thread/core (SMT level), `n` cores (Core level).
pub const fn leaf0b(subleaf: u32, cpu_count: u8) -> [u32; 4] {
    let n = if cpu_count == 0 { 1 } else { cpu_count as u32 };
    match subleaf {
        // Level 0: SMT (1 logical processor per core, shift 0).
        0 => [0, 1, 0x0100, 0],
        // Level 1: Core (`n` logical processors per package, shift = ceil(log2(n))).
        1 => {
            let shift = if n <= 1 {
                0
            } else {
                32 - (n - 1).leading_zeros()
            };
            [shift, n, 0x0201, 0]
        }
        _ => [0; 4],
    }
}

/// CPUID for `leaf`/`subleaf`, optionally advertising AVX and host crypto (`aes`/`pmull`/`sha`).
pub fn query_with_features(
    leaf: u32,
    subleaf: u32,
    avx: bool,
    aes: bool,
    pmull: bool,
    sha: bool,
) -> [u32; 4] {
    query_full(leaf, subleaf, avx, aes, pmull, sha, 1)
}

/// CPUID for `leaf`/`subleaf` with AVX, host crypto, and logical `cpu_count` (1..=255).
pub fn query_full(
    leaf: u32,
    subleaf: u32,
    avx: bool,
    aes: bool,
    pmull: bool,
    sha: bool,
    cpu_count: u8,
) -> [u32; 4] {
    let n = cpu_count.max(1) as u32;
    if leaf == 4 {
        return leaf4(subleaf, cpu_count);
    }
    if leaf == 0x0b {
        return leaf0b(subleaf, cpu_count);
    }
    let mut r = query_with_avx(leaf, subleaf, avx);
    if leaf == 1 {
        r[1] = (r[1] & !0x00ff_0000) | (n << 16);
        r[2] |= leaf1_ecx_crypto(aes, pmull);
        if n > 1 {
            r[3] |= edx1::HTT;
        }
    } else if leaf == 7 && subleaf == 0 {
        r[1] |= leaf7_ebx_crypto(sha);
    } else if leaf == 0x8000_0008 {
        r[2] = (n - 1) & 0xff;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase2_policy() {
        let [_, _, c, d] = query(1, 0);
        assert_eq!(c & ecx1::AVX, 0);
        assert_ne!(c & ecx1::SSE42, 0);
        assert_ne!(c & ecx1::POPCNT, 0);
        assert_ne!(c & ecx1::OSXSAVE, 0);
        assert_eq!(d & (1 << 26), 1 << 26, "SSE2");
        assert_eq!(query(7, 0), [0; 4], "no AVX2/BMI");
        assert_eq!(query(0x8000_0001, 0)[2] & (1 << 5), 0, "no LZCNT");
        assert_eq!(query(0xd, 0)[0] as u64, XCR0);
        let mut brand = std::vec::Vec::new();
        for l in 0x8000_0002..=0x8000_0004 {
            for w in query(l, 0) {
                brand.extend_from_slice(&w.to_le_bytes());
            }
        }
        assert!(brand.starts_with(b"Armor x86-64 SSE4.2 @ 1.00GHz\0"));
        assert_eq!(query(0x4000_0000, 0), [0; 4]);
        // Leaf 0x8000_0006: 64-byte L2 cache line (UE4 FWindowsPlatformMisc::GetCacheLineSize).
        assert_eq!(query(0x8000_0006, 0), [0, 0, 0x0100_6040, 0]);
        assert_eq!(query(0x8000_0006, 0)[2] & 0xff, 64);
    }

    #[test]
    fn avx_policy() {
        let [_, _, c, d] = query_with_avx(1, 0, true);
        assert_ne!(c & ecx1::OSXSAVE, 0);
        assert_ne!(c & ecx1::AVX, 0);
        assert_ne!(c & ecx1::FMA, 0);
        assert_ne!(c & ecx1::F16C, 0);
        assert_ne!(c & ecx1::MOVBE, 0);
        assert_ne!(c & ecx1::POPCNT, 0);
        assert_eq!(d, EDX1);
        let [_, b7, _, _] = query_with_avx(7, 0, true);
        assert_eq!(
            b7 & (ebx7::BMI1 | ebx7::AVX2 | ebx7::BMI2 | ebx7::ADX),
            ebx7::BMI1 | ebx7::AVX2 | ebx7::BMI2 | ebx7::ADX
        );
        assert_eq!(query_with_avx(0xd, 0, true)[0] as u64, XCR0_AVX);
        assert_eq!(query_with_avx(0xd, 0, true)[1], 832);
        assert_eq!(query_with_avx(0xd, 2, true), [256, 576, 0, 0]);
        assert_ne!(
            query_with_avx(0x8000_0001, 0, true)[2] & (1 << 5),
            0,
            "ABM/LZCNT advertised in TABLE_AVX"
        );
        // The base query() still hides AVX.
        assert_eq!(query(1, 0), query_with_avx(1, 0, false));
        assert_eq!(query(7, 0), [0; 4]);
        assert_eq!(query_with_avx(0x8000_0006, 0, true), [0, 0, 0x0100_6040, 0]);
    }

    #[test]
    fn crypto_policy() {
        for avx in [false, true] {
            let base = query_with_avx(1, 0, avx);
            assert_eq!(base[2] & (ecx1::AES | ecx1::PCLMULQDQ), 0);
            assert_eq!(query_with_features(1, 0, avx, false, false, false), base);
            let aes_only = query_with_features(1, 0, avx, true, false, false);
            assert_eq!(aes_only[2], base[2] | ecx1::AES);
            assert_eq!(aes_only[2] & ecx1::PCLMULQDQ, 0);
            let pmull_only = query_with_features(1, 0, avx, false, true, false);
            assert_eq!(pmull_only[2], base[2] | ecx1::PCLMULQDQ);
            assert_eq!(pmull_only[2] & ecx1::AES, 0);
            let both = query_with_features(1, 0, avx, true, true, true);
            assert_eq!(both[2], base[2] | ecx1::AES | ecx1::PCLMULQDQ);

            let base7 = query_with_avx(7, 0, avx);
            assert_eq!(base7[1] & ebx7::SHA, 0);
            assert_eq!(query_with_features(7, 0, avx, true, true, false), base7);
            let sha_on = query_with_features(7, 0, avx, false, false, true);
            assert_eq!(sha_on[1], base7[1] | ebx7::SHA);
            assert_eq!(
                [sha_on[0], sha_on[2], sha_on[3]],
                [base7[0], base7[2], base7[3]]
            );
            // Leaf 7 subleaf != 0 must stay zero even when sha == true.
            assert_eq!(query_with_features(7, 1, avx, true, true, true), [0; 4]);
        }
    }

    #[test]
    fn cpu_count_and_topology_leaves() {
        // 1 core preserves legacy Leaf 1 EBX/EDX and Leaf 0x8000_0008 ECX.
        let l1_1 = query_full(1, 0, true, false, false, false, 1);
        assert_eq!((l1_1[1] >> 16) & 0xff, 1);
        assert_eq!(l1_1[3] & edx1::HTT, 0);
        assert_eq!(
            query_full(0x8000_0008, 0, true, false, false, false, 1)[2],
            0
        );
        // 8 cores sets EBX[23:16]=8, HTT=1, Leaf 4 cores-1=7, Leaf 0x0B shift=3/n=8, NC=7.
        let l1_8 = query_full(1, 0, true, false, false, false, 8);
        assert_eq!((l1_8[1] >> 16) & 0xff, 8);
        assert_ne!(l1_8[3] & edx1::HTT, 0);
        assert_eq!(
            query_full(0x8000_0008, 0, true, false, false, false, 8)[2],
            7
        );
        let l4_0 = query_full(4, 0, true, false, false, false, 8);
        assert_eq!(l4_0[0] & 0x1f, 1); // L1d
        assert_eq!((l4_0[0] >> 26) & 0x3f, 7);
        let l4_3 = query_full(4, 3, true, false, false, false, 8);
        assert_eq!(l4_3[0] & 0x1f, 3); // L3 unified
        assert_eq!((l4_3[0] >> 14) & 0xfff, 7); // shared across 8 logical CPUs
        assert_eq!(query_full(4, 4, true, false, false, false, 8), [0; 4]);
        assert_eq!(
            query_full(0x0b, 0, true, false, false, false, 8),
            [0, 1, 0x0100, 0]
        );
        assert_eq!(
            query_full(0x0b, 1, true, false, false, false, 8),
            [3, 8, 0x0201, 0]
        );
        assert_eq!(query_full(0x0b, 2, true, false, false, false, 8), [0; 4]);
        // Non-power-of-two (12 cores) rounds shift up to 4.
        assert_eq!(
            query_full(0x0b, 1, false, false, false, false, 12),
            [4, 12, 0x0201, 0]
        );
    }
}
