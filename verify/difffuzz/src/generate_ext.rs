//! Extended 64-bit differential-fuzzing sets:
//! - `avx`: VEX 128/256-bit FP, moves, shuffles, blends, broadcasts, permutes, F16C,
//!   `vzeroupper`/`vzeroall`, plus legacy SSE mix (VEX upper-128 zeroing vs legacy SSE preservation).
//! - `avx2`: VEX 128/256-bit integer ALU, variable shifts, cross-lane permutes, broadcasts,
//!   masked loads/stores, gathers, `vptest`/`vtestps`/`vtestpd`, VAES/VPCLMULQDQ, plus legacy SSE mix.
//! - `fma`: All 96 FMA3 instructions (128/256-bit, scalar/packed, f32/f64) with cancellation & edge inputs,
//!   plus AVX/legacy SSE mix.
//! - `bmi`: BMI1 (`andn`, `bextr`, `blsi`, `blsmsk`, `blsr`, `tzcnt`) & BMI2 (`bzhi`, `mulx`, `pdep`,
//!   `pext`, `rorx`, `sarx`, `shlx`, `shrx`) plus bit scans/counts and flag readers.
//! - `x87-64`: 64-bit x87 including `fild`/`fistp`/`fisttp` m16/m32/m64 (including lossless 64-bit integer
//!   shadow round-trips), `fld`/`fst`/`fstp`, arithmetic, `fcomi`/`fucomi`/`fcmov`, `frndint`/`fsqrt`,
//!   `fscale`/`fxtract`/`fprem`/`fprem1`, rounding modes (`fldcw`), `fnstsw`/`fnstenv`/`fldenv`/`fnsave`/`frstor`,
//!   checking FCW, FSW (TOP + CCs), and FTW tag word.
//! - `riprel`: 64-bit RIP-relative (`[rip + disp32]`) loads, stores, RMW, LOCK RMW, `lea` (positive,
//!   negative, code-relative, and near-2GiB displacements), code-page reads, SSE, and AVX/FMA.

use crate::generate::{
    DATA_LEN, F32S, F64S, FAULT_PAGE, FLAG_READERS, Generated, Generator, INT, INTERESTING64,
    LOCKABLE, MEM_LEN, Op, RSP0, assemble, build, valid,
};
use armor_oracle::{CODE_BASE, Case, MEM_BASE, flags};
use iced_x86::{
    Code, CpuidFeature, EncodingKind, Instruction, MemoryOperand, Mnemonic, OpCodeOperandKind as K,
    OpKind, Register,
};
use rand::{Rng, RngCore};

/// Body data sandbox limit when YMM prologue/epilogue slots live in `[0x0c00, 0x1000)`.
pub(crate) const YMM_DATA_LEN: u64 = 0x0c00;
const YMM_IN_OFF: u64 = 0x0c00;
const YMM_OUT_OFF: u64 = 0x0e00;
/// Pinned 32-byte gather index masks at `[0x0b80, 0x0bc0)` (safe from body stores if body < 0x0b80).
const GATHER_DATA_LEN: u64 = 0x0b80;
const GATHER_MASK32_OFF: u64 = 0x0b80;
const GATHER_MASK64_OFF: u64 = 0x0ba0;

/// Special IEEE-754 binary16 bit patterns for F16C fuzzing.
const F16S: &[u16] = &[
    0x0000, // +0.0
    0x8000, // -0.0
    0x3c00, // +1.0
    0xbc00, // -1.0
    0x4000, // +2.0
    0x3800, // +0.5
    0x7c00, // +Inf
    0xfc00, // -Inf
    0x7e00, // QNaN
    0xfe00, // -QNaN
    0x7d00, // SNaN
    0x0001, // min subnormal
    0x03ff, // max subnormal
    0x0400, // min normal
    0x7bff, // max finite
    0xfbff, // -max finite
];

/// VEX / AVX / F16C mnemonics for `--set avx`.
const AVX_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        // Moves, broadcasts, inserts/extracts, masks, state
        Vmovaps,
        Vmovapd,
        Vmovups,
        Vmovupd,
        Vmovdqa,
        Vmovdqu,
        Vmovss,
        Vmovsd,
        Vmovd,
        Vmovq,
        Vmovhlps,
        Vmovlhps,
        Vmovlps,
        Vmovhps,
        Vmovlpd,
        Vmovhpd,
        Vmovddup,
        Vmovshdup,
        Vmovsldup,
        Vlddqu,
        Vmovntps,
        Vmovntpd,
        Vmovntdq,
        Vmovntdqa,
        Vmovmskps,
        Vmovmskpd,
        Vmaskmovps,
        Vmaskmovpd,
        Vbroadcastss,
        Vbroadcastsd,
        Vbroadcastf128,
        Vextractf128,
        Vinsertf128,
        Vextractps,
        Vinsertps,
        Vzeroupper,
        Vzeroall, // FP arithmetic, compares, bitwise
        Vaddps,
        Vaddpd,
        Vaddss,
        Vaddsd,
        Vsubps,
        Vsubpd,
        Vsubss,
        Vsubsd,
        Vmulps,
        Vmulpd,
        Vmulss,
        Vmulsd,
        Vdivps,
        Vdivpd,
        Vdivss,
        Vdivsd,
        Vminps,
        Vminpd,
        Vminss,
        Vminsd,
        Vmaxps,
        Vmaxpd,
        Vmaxss,
        Vmaxsd,
        Vsqrtps,
        Vsqrtpd,
        Vsqrtss,
        Vsqrtsd,
        Vcmpps,
        Vcmppd,
        Vcmpss,
        Vcmpsd,
        Vcomiss,
        Vcomisd,
        Vucomiss,
        Vucomisd,
        Vandps,
        Vandpd,
        Vandnps,
        Vandnpd,
        Vorps,
        Vorpd,
        Vxorps,
        Vxorpd,
        Vaddsubps,
        Vaddsubpd,
        Vhaddps,
        Vhaddpd,
        Vhsubps,
        Vhsubpd,
        Vdpps,
        Vdppd,
        Vroundps,
        Vroundpd,
        Vroundss,
        Vroundsd, // Conversions & F16C
        Vcvtsi2ss,
        Vcvtsi2sd,
        Vcvtss2si,
        Vcvtsd2si,
        Vcvttss2si,
        Vcvttsd2si,
        Vcvtss2sd,
        Vcvtsd2ss,
        Vcvtps2pd,
        Vcvtpd2ps,
        Vcvtdq2ps,
        Vcvtps2dq,
        Vcvttps2dq,
        Vcvtdq2pd,
        Vcvtpd2dq,
        Vcvttpd2dq,
        Vcvtph2ps,
        Vcvtps2ph, // Shuffles, blends, permutes
        Vunpcklps,
        Vunpcklpd,
        Vunpckhps,
        Vunpckhpd,
        Vshufps,
        Vshufpd,
        Vblendps,
        Vblendpd,
        Vblendvps,
        Vblendvpd,
        Vpermilps,
        Vpermilpd,
        Vperm2f128,
    ]
};

/// VEX / AVX2 integer, shifts, cross-lane permutes, broadcasts, masked moves, tests, VAES/VPCLMUL.
const AVX2_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Vmovdqa,
        Vmovdqu,
        Vlddqu,
        Vmovd,
        Vmovq,
        Vmovntdq,
        Vmovntdqa,
        Vpaddb,
        Vpaddw,
        Vpaddd,
        Vpaddq,
        Vpsubb,
        Vpsubw,
        Vpsubd,
        Vpsubq,
        Vpaddsb,
        Vpaddsw,
        Vpaddusb,
        Vpaddusw,
        Vpsubsb,
        Vpsubsw,
        Vpsubusb,
        Vpsubusw,
        Vpmullw,
        Vpmulhw,
        Vpmulhuw,
        Vpmuludq,
        Vpmuldq,
        Vpmulld,
        Vpmulhrsw,
        Vpmaddwd,
        Vpmaddubsw,
        Vpand,
        Vpandn,
        Vpor,
        Vpxor,
        Vpcmpeqb,
        Vpcmpeqw,
        Vpcmpeqd,
        Vpcmpeqq,
        Vpcmpgtb,
        Vpcmpgtw,
        Vpcmpgtd,
        Vpcmpgtq,
        Vpsllw,
        Vpslld,
        Vpsllq,
        Vpsrlw,
        Vpsrld,
        Vpsrlq,
        Vpsraw,
        Vpsrad,
        Vpslldq,
        Vpsrldq,
        Vpsllvd,
        Vpsllvq,
        Vpsrlvd,
        Vpsrlvq,
        Vpsravd,
        Vpavgb,
        Vpavgw,
        Vpmaxsb,
        Vpmaxsw,
        Vpmaxsd,
        Vpmaxub,
        Vpmaxuw,
        Vpmaxud,
        Vpminsb,
        Vpminsw,
        Vpminsd,
        Vpminub,
        Vpminuw,
        Vpminud,
        Vpabsb,
        Vpabsw,
        Vpabsd,
        Vpsignb,
        Vpsignw,
        Vpsignd,
        Vphaddw,
        Vphaddd,
        Vphaddsw,
        Vphsubw,
        Vphsubd,
        Vphsubsw,
        Vphminposuw,
        Vpsadbw,
        Vmpsadbw,
        Vpmovmskb,
        Vpshufb,
        Vpshufd,
        Vpshuflw,
        Vpshufhw,
        Vpalignr,
        Vpunpcklbw,
        Vpunpcklwd,
        Vpunpckldq,
        Vpunpcklqdq,
        Vpunpckhbw,
        Vpunpckhwd,
        Vpunpckhdq,
        Vpunpckhqdq,
        Vpacksswb,
        Vpackssdw,
        Vpackuswb,
        Vpackusdw,
        Vpmovsxbw,
        Vpmovsxbd,
        Vpmovsxbq,
        Vpmovsxwd,
        Vpmovsxwq,
        Vpmovsxdq,
        Vpmovzxbw,
        Vpmovzxbd,
        Vpmovzxbq,
        Vpmovzxwd,
        Vpmovzxwq,
        Vpmovzxdq,
        Vpextrb,
        Vpextrw,
        Vpextrd,
        Vpextrq,
        Vpinsrb,
        Vpinsrw,
        Vpinsrd,
        Vpinsrq,
        Vpblendw,
        Vpblendd,
        Vpblendvb,
        Vpbroadcastb,
        Vpbroadcastw,
        Vpbroadcastd,
        Vpbroadcastq,
        Vbroadcasti128,
        Vinserti128,
        Vextracti128,
        Vperm2i128,
        Vpermd,
        Vpermq,
        Vpermpd,
        Vpermps,
        Vpmaskmovd,
        Vpmaskmovq,
        Vptest,
        Vtestps,
        Vtestpd,
        Vaesenc,
        Vaesenclast,
        Vaesdec,
        Vaesdeclast,
        Vaesimc,
        Vaeskeygenassist,
        Vpclmulqdq,
        Vzeroupper,
        Vzeroall,
    ]
};

/// All 96 FMA3 mnemonics (`--set fma`).
const FMA_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Vfmadd132ps,
        Vfmadd132pd,
        Vfmadd132ss,
        Vfmadd132sd,
        Vfmadd213ps,
        Vfmadd213pd,
        Vfmadd213ss,
        Vfmadd213sd,
        Vfmadd231ps,
        Vfmadd231pd,
        Vfmadd231ss,
        Vfmadd231sd,
        Vfmsub132ps,
        Vfmsub132pd,
        Vfmsub132ss,
        Vfmsub132sd,
        Vfmsub213ps,
        Vfmsub213pd,
        Vfmsub213ss,
        Vfmsub213sd,
        Vfmsub231ps,
        Vfmsub231pd,
        Vfmsub231ss,
        Vfmsub231sd,
        Vfnmadd132ps,
        Vfnmadd132pd,
        Vfnmadd132ss,
        Vfnmadd132sd,
        Vfnmadd213ps,
        Vfnmadd213pd,
        Vfnmadd213ss,
        Vfnmadd213sd,
        Vfnmadd231ps,
        Vfnmadd231pd,
        Vfnmadd231ss,
        Vfnmadd231sd,
        Vfnmsub132ps,
        Vfnmsub132pd,
        Vfnmsub132ss,
        Vfnmsub132sd,
        Vfnmsub213ps,
        Vfnmsub213pd,
        Vfnmsub213ss,
        Vfnmsub213sd,
        Vfnmsub231ps,
        Vfnmsub231pd,
        Vfnmsub231ss,
        Vfnmsub231sd,
        Vfmaddsub132ps,
        Vfmaddsub132pd,
        Vfmaddsub213ps,
        Vfmaddsub213pd,
        Vfmaddsub231ps,
        Vfmaddsub231pd,
        Vfmsubadd132ps,
        Vfmsubadd132pd,
        Vfmsubadd213ps,
        Vfmsubadd213pd,
        Vfmsubadd231ps,
        Vfmsubadd231pd,
    ]
};

/// VEX-encoded BMI1 and BMI2 mnemonics (`--set bmi`).
const BMI_VEX_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Andn, Bextr, Blsi, Blsmsk, Blsr, Bzhi, Mulx, Pdep, Pext, Rorx, Sarx, Shlx, Shrx,
    ]
};

/// Legacy bit-manipulation & flag-reader helpers mixed into `--set bmi`.
const BMI_LEGACY_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Tzcnt, Lzcnt, Popcnt, Bsf, Bsr, Movbe, Add, Sub, And, Or, Xor, Mov,
    ]
};

/// Legacy SSE instructions mixed into `avx`/`avx2`/`fma` to test upper-128 preservation vs VEX zeroing.
const LEGACY_SSE_FP_MIX: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Addps, Addpd, Addss, Addsd, Mulps, Mulss, Movaps, Movups, Movss, Movsd, Xorps, Shufps,
    ]
};

const LEGACY_SSE_INT_MIX: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Paddb, Paddw, Paddd, Paddq, Pxor, Pand, Movdqa, Movdqu, Pshufd, Pshufb,
    ]
};

/// RIP-relative VEX subset mixed into `--set riprel`.
const RIPREL_VEX_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Vmovaps,
        Vmovapd,
        Vmovups,
        Vmovupd,
        Vmovdqa,
        Vmovdqu,
        Vmovss,
        Vmovsd,
        Vaddps,
        Vaddpd,
        Vaddss,
        Vaddsd,
        Vpaddd,
        Vpaddq,
        Vpxor,
        Vfmadd213ps,
        Vfmadd213pd,
        Vbroadcastss,
        Vbroadcastsd,
        Vpbroadcastd,
        Vpbroadcastq,
        Andn,
        Bextr,
        Bzhi,
        Mulx,
        Pdep,
        Pext,
        Rorx,
        Sarx,
        Shlx,
        Shrx,
    ]
};

const RIPREL_LEGACY_SSE_MNEMS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Movaps, Movups, Movdqa, Movdqu, Movss, Movsd, Addps, Addpd, Addss, Addsd, Paddd, Pxor,
        Pshufd,
    ]
};

const CPUID_VEX_OK: &[CpuidFeature] = &[
    CpuidFeature::X64,
    CpuidFeature::AVX,
    CpuidFeature::AVX2,
    CpuidFeature::FMA,
    CpuidFeature::F16C,
    CpuidFeature::BMI1,
    CpuidFeature::BMI2,
    CpuidFeature::AES,
    CpuidFeature::PCLMULQDQ,
    CpuidFeature::SSE,
    CpuidFeature::SSE2,
    CpuidFeature::SSE3,
    CpuidFeature::SSSE3,
    CpuidFeature::SSE4_1,
    CpuidFeature::SSE4_2,
];

fn vex_kind_ok(k: K) -> bool {
    matches!(
        k,
        K::r8_or_mem
            | K::r16_or_mem
            | K::r32_or_mem
            | K::r64_or_mem
            | K::xmm_or_mem
            | K::ymm_or_mem
            | K::mem
            | K::r8_reg
            | K::r16_reg
            | K::r32_reg
            | K::r32_rm
            | K::r32_vvvv
            | K::r64_reg
            | K::r64_rm
            | K::r64_vvvv
            | K::xmm_reg
            | K::xmm_rm
            | K::xmm_vvvv
            | K::xmm_is4
            | K::ymm_reg
            | K::ymm_rm
            | K::ymm_vvvv
            | K::ymm_is4
            | K::imm8
            | K::imm8_const_1
    )
}

/// Collect VEX-encoded 64-bit templates matching `mnems`.
pub(crate) fn vex_templates(mnems: &[Mnemonic]) -> Vec<Code> {
    Code::values()
        .filter(|&c| {
            let op = c.op_code();
            op.is_instruction()
                && op.mode64()
                && op.encoding() == EncodingKind::VEX
                && mnems.contains(&op.mnemonic())
                && c.cpuid_features().iter().all(|f| CPUID_VEX_OK.contains(f))
                && op.op_kinds().iter().all(|&k| vex_kind_ok(k))
        })
        .collect()
}

/// Does a VEX mnemonic read or write MXCSR FP exception status flags (unsafe for QEMU tie-breaker)?
pub(crate) fn is_vex_float(m: Mnemonic) -> bool {
    use Mnemonic::*;
    FMA_MNEMS.contains(&m)
        || matches!(
            m,
            Vaddps
                | Vaddpd
                | Vaddss
                | Vaddsd
                | Vsubps
                | Vsubpd
                | Vsubss
                | Vsubsd
                | Vmulps
                | Vmulpd
                | Vmulss
                | Vmulsd
                | Vdivps
                | Vdivpd
                | Vdivss
                | Vdivsd
                | Vminps
                | Vminpd
                | Vminss
                | Vminsd
                | Vmaxps
                | Vmaxpd
                | Vmaxss
                | Vmaxsd
                | Vsqrtps
                | Vsqrtpd
                | Vsqrtss
                | Vsqrtsd
                | Vcmpps
                | Vcmppd
                | Vcmpss
                | Vcmpsd
                | Vcomiss
                | Vcomisd
                | Vucomiss
                | Vucomisd
                | Vaddsubps
                | Vaddsubpd
                | Vhaddps
                | Vhaddpd
                | Vhsubps
                | Vhsubpd
                | Vdpps
                | Vdppd
                | Vroundps
                | Vroundpd
                | Vroundss
                | Vroundsd
                | Vcvtsi2ss
                | Vcvtsi2sd
                | Vcvtss2si
                | Vcvtsd2si
                | Vcvttss2si
                | Vcvttsd2si
                | Vcvtss2sd
                | Vcvtsd2ss
                | Vcvtps2pd
                | Vcvtpd2ps
                | Vcvtdq2ps
                | Vcvtps2dq
                | Vcvttps2dq
                | Vcvtdq2pd
                | Vcvtpd2dq
                | Vcvttpd2dq
                | Vcvtph2ps
                | Vcvtps2ph
        )
}

/// Extended set classification for `Generator::with_set`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExtMode {
    None,
    Avx,
    Avx2,
    Fma,
    Bmi,
    X87_64,
    RipRel,
}

impl ExtMode {
    pub(crate) fn from_set(set: &str) -> Option<Self> {
        Some(match set {
            "avx" => ExtMode::Avx,
            "avx2" => ExtMode::Avx2,
            "fma" => ExtMode::Fma,
            "bmi" => ExtMode::Bmi,
            "x87-64" => ExtMode::X87_64,
            "riprel" => ExtMode::RipRel,
            _ => return None,
        })
    }
}

/// Templates for an extended set: `(primary, secondary_legacy_mix)`.
pub(crate) fn ext_templates(mode: ExtMode, legacy_all: &[Code]) -> (Vec<Code>, Vec<Code>) {
    match mode {
        ExtMode::None => (Vec::new(), Vec::new()),
        ExtMode::Avx => {
            let mut primary = vex_templates(AVX_MNEMS);
            // Add flag readers (legacy) so vcomiss/vcomisd/vucomiss/vucomisd flags are consumed.
            let mix: Vec<Code> = legacy_all
                .iter()
                .copied()
                .filter(|c| {
                    LEGACY_SSE_FP_MIX.contains(&c.mnemonic())
                        || FLAG_READERS.contains(&c.mnemonic())
                })
                .collect();
            primary.sort_by_key(|c| *c as u32);
            (primary, mix)
        }
        ExtMode::Avx2 => {
            let mut primary = vex_templates(AVX2_MNEMS);
            let mix: Vec<Code> = legacy_all
                .iter()
                .copied()
                .filter(|c| {
                    LEGACY_SSE_INT_MIX.contains(&c.mnemonic())
                        || FLAG_READERS.contains(&c.mnemonic())
                })
                .collect();
            primary.sort_by_key(|c| *c as u32);
            (primary, mix)
        }
        ExtMode::Fma => {
            let mut primary = vex_templates(FMA_MNEMS);
            let mut mix = vex_templates(&[
                Mnemonic::Vmovaps,
                Mnemonic::Vmovups,
                Mnemonic::Vaddps,
                Mnemonic::Vaddpd,
                Mnemonic::Vaddss,
                Mnemonic::Vaddsd,
                Mnemonic::Vmulps,
                Mnemonic::Vmulpd,
            ]);
            mix.extend(
                legacy_all
                    .iter()
                    .copied()
                    .filter(|c| LEGACY_SSE_FP_MIX.contains(&c.mnemonic())),
            );
            primary.sort_by_key(|c| *c as u32);
            (primary, mix)
        }
        ExtMode::Bmi => {
            let mut primary = vex_templates(BMI_VEX_MNEMS);
            let mix: Vec<Code> = legacy_all
                .iter()
                .copied()
                .filter(|c| {
                    BMI_LEGACY_MNEMS.contains(&c.mnemonic()) || FLAG_READERS.contains(&c.mnemonic())
                })
                .collect();
            primary.sort_by_key(|c| *c as u32);
            (primary, mix)
        }
        ExtMode::X87_64 => (Vec::new(), Vec::new()),
        ExtMode::RipRel => {
            // Templates that take at least one memory operand (or LEA).
            let has_mem = |c: &Code| {
                c.op_code().op_kinds().iter().any(|k| {
                    matches!(
                        k,
                        K::r8_or_mem
                            | K::r16_or_mem
                            | K::r32_or_mem
                            | K::r64_or_mem
                            | K::xmm_or_mem
                            | K::ymm_or_mem
                            | K::mem
                    )
                })
            };
            let mut primary: Vec<Code> = legacy_all
                .iter()
                .copied()
                .filter(|c| {
                    has_mem(c)
                        && (INT.contains(&c.mnemonic())
                            || BMI_LEGACY_MNEMS.contains(&c.mnemonic())
                            || RIPREL_LEGACY_SSE_MNEMS.contains(&c.mnemonic()))
                })
                .collect();
            primary.extend(vex_templates(RIPREL_VEX_MNEMS).into_iter().filter(has_mem));
            primary.sort_by_key(|c| *c as u32);
            (primary, Vec::new())
        }
    }
}

/// Build an instruction with 0..=4 operands.
pub(crate) fn build_any(code: Code, ops: &[Op]) -> Option<Instruction> {
    if ops.len() <= 3 {
        return build(code, ops);
    }
    use Op::*;
    let r = match *ops {
        [R(a), R(b), R(c), R(d)] => Instruction::with4(code, a, b, c, d),
        [R(a), R(b), M(c), R(d)] => Instruction::with4(code, a, b, c, d),
        [R(a), R(b), R(c), U32(d)] => Instruction::with4(code, a, b, c, d),
        [R(a), R(b), M(c), U32(d)] => Instruction::with4(code, a, b, c, d),
        [R(a), R(b), R(c), I32(d)] => Instruction::with4(code, a, b, c, d),
        [R(a), R(b), M(c), I32(d)] => Instruction::with4(code, a, b, c, d),
        _ => return None,
    };
    r.ok()
}

/// Finite/interesting doubles for 64-bit x87 fuzzing.
const X87_64_F64S: &[f64] = &[
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.0,
    0.5,
    -0.5,
    0.25,
    -0.125,
    3.5,
    -7.25,
    10.0,
    -42.625,
    100.0,
    1024.0,
    -65536.0,
    1e6,
    -1e6,
    1e-6,
    core::f64::consts::PI,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

/// Full 64-bit signed integers (including >53-bit values for lossless `fild`/`fistp m64` tests).
const X87_64_I64_FULL: &[i64] = &[
    0,
    1,
    -1,
    42,
    -42,
    i16::MAX as i64,
    i16::MIN as i64,
    i32::MAX as i64,
    i32::MIN as i64,
    (1i64 << 53) - 1,
    1i64 << 53,
    (1i64 << 53) + 1,
    -((1i64 << 53) + 1),
    0x1234_5678_9abc_def1,
    -0x1234_5678_9abc_def1,
    i64::MAX,
    i64::MAX - 1,
    i64::MIN,
    i64::MIN + 1,
];

/// Generate one case for any [`ExtMode`] (`avx`, `avx2`, `fma`, `bmi`, `x87-64`, `riprel`).
impl Generator {
    pub(crate) fn case_ext(&mut self, mode: ExtMode) -> Generated {
        match mode {
            ExtMode::Avx | ExtMode::Avx2 | ExtMode::Fma => self.case_vex(mode),
            ExtMode::Bmi => self.case_bmi(),
            ExtMode::X87_64 => self.case_x87_64(),
            ExtMode::RipRel => self.case_riprel(),
            ExtMode::None => unreachable!(),
        }
    }

    /// Rich 128-bit lane data with optional F16C/FMA cancellation patterns.
    fn vex_half_value(&mut self, mode: ExtMode) -> u128 {
        match mode {
            ExtMode::Avx if self.rng.random_bool(0.25) => {
                // F16C half-precision patterns packed in 8 lanes.
                let mut v = 0u128;
                for l in 0..8 {
                    let x = if self.rng.random_bool(0.75) {
                        F16S[self.rng.random_range(0..F16S.len())]
                    } else {
                        self.rng.random()
                    };
                    v |= u128::from(x) << (16 * l);
                }
                v
            }
            ExtMode::Fma => {
                // Bias heavily toward F32/F64 edge & cancellation values.
                let mut v = 0u128;
                if self.rng.random_bool(0.55) {
                    for l in 0..4 {
                        let x = match self.rng.random_range(0..10) {
                            0..=4 => F32S[self.rng.random_range(0..F32S.len())],
                            5..=6 => {
                                // Near-cancellation values around 1.0 ± 2^-23
                                let base = 0x3f80_0000u32;
                                let sign = if self.rng.random_bool(0.5) {
                                    0x8000_0000
                                } else {
                                    0
                                };
                                sign | (base + self.rng.random_range(0..8u32))
                            }
                            _ => f32::to_bits(self.rng.random_range(-1.0e6f32..1.0e6)),
                        };
                        v |= u128::from(x) << (32 * l);
                    }
                } else {
                    for l in 0..2 {
                        let x = match self.rng.random_range(0..10) {
                            0..=4 => F64S[self.rng.random_range(0..F64S.len())],
                            5..=6 => {
                                let base = 0x3ff0_0000_0000_0000u64;
                                let sign = if self.rng.random_bool(0.5) {
                                    0x8000_0000_0000_0000
                                } else {
                                    0
                                };
                                sign | (base + self.rng.random_range(0..8u64))
                            }
                            _ => f64::to_bits(self.rng.random_range(-1.0e12f64..1.0e12)),
                        };
                        v |= u128::from(x) << (64 * l);
                    }
                }
                v
            }
            _ => self.xmm_value(),
        }
    }

    /// Pick 8 active YMM register indices: 4 from `0..8` and 4 from `8..16`.
    fn pick_active_ymms(&mut self) -> [usize; 8] {
        let mut lo: [usize; 8] = core::array::from_fn(|i| i);
        let mut hi: [usize; 8] = core::array::from_fn(|i| i + 8);
        for i in 0..4 {
            let j = self.rng.random_range(i..8);
            lo.swap(i, j);
            let k = self.rng.random_range(i..8);
            hi.swap(i, k);
        }
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }

    fn mem_in_range(
        &mut self,
        size: usize,
        limit: u64,
        base: (Register, u64),
        index: (Register, u64),
        allow_fault: bool,
    ) -> MemoryOperand {
        let size = size.max(1) as u64;
        let mut off = self.rng.random_range(0..=limit - size);
        if size >= 32 {
            if self.rng.random_bool(0.9) {
                off &= !31;
            }
        } else if size >= 16 {
            if self.rng.random_bool(0.9) {
                off &= !15;
            }
        } else if self.rng.random_bool(0.75) {
            off &= !(size - 1);
        }
        if allow_fault && self.rng.random_bool(0.05) {
            off += FAULT_PAGE;
        }
        let target = MEM_BASE + off;
        if self.rng.random_bool(0.5) {
            let scale = [1u32, 2, 4, 8][self.rng.random_range(0..4)];
            let disp = target as i64 - base.1 as i64 - (index.1 * scale as u64) as i64;
            MemoryOperand::with_base_index_scale_displ_size(
                base.0,
                index.0,
                scale,
                disp,
                if disp == 0 { 0 } else { 1 },
            )
        } else {
            let disp = target as i64 - base.1 as i64;
            MemoryOperand::with_base_displ_size(base.0, disp, if disp == 0 { 0 } else { 1 })
        }
    }

    /// Build one VEX or legacy instruction using `active_ymms` for vector registers.
    #[allow(clippy::too_many_arguments)]
    fn one_vex_or_legacy(
        &mut self,
        code: Code,
        base: (Register, u64),
        index: (Register, u64),
        protected: &[Register],
        active_ymms: &[usize],
        data_limit: u64,
        force_riprel: bool,
    ) -> Option<Instruction> {
        let op = code.op_code();
        let mnem = op.mnemonic();
        let is_vex = op.encoding() == EncodingKind::VEX;
        let msize = op.memory_size().size();
        let lock = !is_vex && LOCKABLE.contains(&mnem) && self.rng.random_bool(0.25);
        let mut ops = Vec::with_capacity(op.op_count() as usize);
        let is_shift = matches!(
            mnem,
            Mnemonic::Shl
                | Mnemonic::Shr
                | Mnemonic::Sar
                | Mnemonic::Rol
                | Mnemonic::Ror
                | Mnemonic::Rcl
                | Mnemonic::Rcr
                | Mnemonic::Shld
                | Mnemonic::Shrd
                | Mnemonic::Rorx
        );
        let has_mem_kind = op.op_kinds().iter().any(|k| {
            matches!(
                k,
                K::r8_or_mem
                    | K::r16_or_mem
                    | K::r32_or_mem
                    | K::r64_or_mem
                    | K::xmm_or_mem
                    | K::ymm_or_mem
                    | K::mem
            )
        });
        let pick_xmm = |g: &mut Self| -> Register {
            let idx = active_ymms[g.rng.random_range(0..active_ymms.len())];
            Register::XMM0 + idx as u32
        };
        let pick_ymm = |g: &mut Self| -> Register {
            let idx = active_ymms[g.rng.random_range(0..active_ymms.len())];
            Register::YMM0 + idx as u32
        };

        for (n, &k) in op.op_kinds().iter().enumerate() {
            let is_mem_slot = matches!(
                k,
                K::r8_or_mem
                    | K::r16_or_mem
                    | K::r32_or_mem
                    | K::r64_or_mem
                    | K::xmm_or_mem
                    | K::ymm_or_mem
                    | K::mem
            );
            let use_mem = k == K::mem
                || (force_riprel && is_mem_slot)
                || (lock && n == 0)
                || self.rng.random_bool(0.35);
            let o = if is_mem_slot && use_mem {
                if force_riprel {
                    let read_only = n > 0
                        && mnem != Mnemonic::Xchg
                        && mnem != Mnemonic::Xadd
                        && mnem != Mnemonic::Cmpxchg
                        && !matches!(mnem, Mnemonic::Div | Mnemonic::Idiv);
                    Op::M(self.mem_riprel(msize, data_limit, mnem == Mnemonic::Lea, read_only))
                } else {
                    // Rosetta 2 crashes (`EmulateForward on synchronous exception`) when
                    // `vmaskmov*`/`vpmaskmov*`/`vcvtps2ph [mem]` faults on an unmapped page;
                    // keep them in-bounds.
                    let allow_fault = !matches!(
                        mnem,
                        Mnemonic::Vmaskmovps
                            | Mnemonic::Vmaskmovpd
                            | Mnemonic::Vpmaskmovd
                            | Mnemonic::Vpmaskmovq
                            | Mnemonic::Vcvtps2ph
                    );
                    Op::M(self.mem_in_range(msize, data_limit, base, index, allow_fault))
                }
            } else {
                match k {
                    K::r8_or_mem | K::r8_reg | K::r8_opcode => {
                        Op::R(self.pick(&self.gpr8.clone(), protected))
                    }
                    K::r16_or_mem | K::r16_reg | K::r16_rm | K::r16_opcode => {
                        Op::R(self.pick(&self.gpr16.clone(), protected))
                    }
                    K::r32_or_mem | K::r32_reg | K::r32_rm | K::r32_vvvv | K::r32_opcode => {
                        Op::R(self.pick(&self.gpr32.clone(), protected))
                    }
                    K::r64_or_mem | K::r64_reg | K::r64_rm | K::r64_vvvv | K::r64_opcode => {
                        Op::R(self.pick(&self.gpr64.clone(), protected))
                    }
                    K::xmm_or_mem | K::xmm_reg | K::xmm_rm | K::xmm_vvvv | K::xmm_is4 => {
                        Op::R(pick_xmm(self))
                    }
                    K::ymm_or_mem | K::ymm_reg | K::ymm_rm | K::ymm_vvvv | K::ymm_is4 => {
                        Op::R(pick_ymm(self))
                    }
                    K::al => Op::R(Register::AL),
                    K::cl => Op::R(Register::CL),
                    K::ax => Op::R(Register::AX),
                    K::eax => Op::R(Register::EAX),
                    K::rax => Op::R(Register::RAX),
                    K::imm8_const_1 => Op::U32(1),
                    K::imm8 | K::imm8sex16 | K::imm8sex32 | K::imm8sex64 => {
                        Op::U32(self.imm8(is_shift))
                    }
                    K::imm16 => Op::U32(self.rng.random_range(0..0x1_0000)),
                    K::imm32 => Op::U32(self.value64() as u32),
                    K::imm32sex64 => Op::I32(self.value64() as i32),
                    K::imm64 => Op::U64(self.value64()),
                    _ => return None,
                }
            };
            ops.push(o);
        }
        if force_riprel && !has_mem_kind {
            return None;
        }
        // Predicate / immediate constraints per SDM.
        match mnem {
            Mnemonic::Cmpps | Mnemonic::Cmppd | Mnemonic::Cmpss | Mnemonic::Cmpsd => {
                if let Some(Op::U32(c)) = ops.last_mut() {
                    *c &= 7;
                }
            }
            Mnemonic::Vcmpps | Mnemonic::Vcmppd | Mnemonic::Vcmpss | Mnemonic::Vcmpsd => {
                if let Some(Op::U32(c)) = ops.last_mut() {
                    *c &= 31;
                }
            }
            Mnemonic::Vcvtps2ph => {
                if let Some(Op::U32(c)) = ops.last_mut() {
                    // Bits [2:0] select rounding/MS; bits [7:3] are ignored in VEX per SDM,
                    // but Rosetta 2 mistakenly checks `imm8 >= 4` instead of `(imm8 & 4) != 0`.
                    *c &= 7;
                }
            }
            // 16-bit SHLD/SHRD with count > 16 leave the destination undefined (SDM).
            Mnemonic::Shld | Mnemonic::Shrd if op.operand_size() == 16 => match ops.last_mut() {
                Some(Op::U32(c)) => *c &= 15,
                _ => return None,
            },
            _ => {}
        }
        let mut i = build_any(code, &ops)?;
        if lock && matches!(ops.first(), Some(Op::M(_))) {
            i.set_has_lock_prefix(true);
        }
        Some(i)
    }

    /// Generate a safe AVX2 gather snippet (`vpand` index clamp + `vpgather*`/`vgather*`).
    fn gather_op(
        &mut self,
        base: (Register, u64),
        active_ymms: &[usize],
    ) -> Option<Vec<Instruction>> {
        // Pick 3 distinct active register indices (SDM requires dst != idx != mask).
        let a = self.rng.random_range(0..active_ymms.len());
        let mut b = self.rng.random_range(0..active_ymms.len() - 1);
        if b >= a {
            b += 1;
        }
        let mut c = self.rng.random_range(0..active_ymms.len() - 2);
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if c >= lo {
            c += 1;
        }
        if c >= hi {
            c += 1;
        }
        let (dst_i, idx_i, mask_i) = (active_ymms[a], active_ymms[b], active_ymms[c]);
        let wide = self.rng.random_bool(0.5);
        // (code, idx_is_64, idx_is_ymm, dst_is_ymm, mask_is_ymm)
        let choices: [(Code, bool, bool, bool, bool); 16] = [
            (
                Code::VEX_Vpgatherdd_xmm_vm32x_xmm,
                false,
                false,
                false,
                false,
            ),
            (Code::VEX_Vpgatherdd_ymm_vm32y_ymm, false, true, true, true),
            (
                Code::VEX_Vpgatherdq_xmm_vm32x_xmm,
                false,
                false,
                false,
                false,
            ),
            (Code::VEX_Vpgatherdq_ymm_vm32x_ymm, false, false, true, true),
            (
                Code::VEX_Vpgatherqd_xmm_vm64x_xmm,
                true,
                false,
                false,
                false,
            ),
            (Code::VEX_Vpgatherqd_xmm_vm64y_xmm, true, true, false, false),
            (
                Code::VEX_Vpgatherqq_xmm_vm64x_xmm,
                true,
                false,
                false,
                false,
            ),
            (Code::VEX_Vpgatherqq_ymm_vm64y_ymm, true, true, true, true),
            (
                Code::VEX_Vgatherdps_xmm_vm32x_xmm,
                false,
                false,
                false,
                false,
            ),
            (Code::VEX_Vgatherdps_ymm_vm32y_ymm, false, true, true, true),
            (
                Code::VEX_Vgatherdpd_xmm_vm32x_xmm,
                false,
                false,
                false,
                false,
            ),
            (Code::VEX_Vgatherdpd_ymm_vm32x_ymm, false, false, true, true),
            (
                Code::VEX_Vgatherqps_xmm_vm64x_xmm,
                true,
                false,
                false,
                false,
            ),
            (Code::VEX_Vgatherqps_xmm_vm64y_xmm, true, true, false, false),
            (
                Code::VEX_Vgatherqpd_xmm_vm64x_xmm,
                true,
                false,
                false,
                false,
            ),
            (Code::VEX_Vgatherqpd_ymm_vm64y_ymm, true, true, true, true),
        ];
        let base_idx = self.rng.random_range(0..8) * 2 + usize::from(wide);
        let (code, idx64, idx_y, dst_y, mask_y) = choices[base_idx];
        let reg = |idx: usize, y: bool| {
            if y {
                Register::YMM0 + idx as u32
            } else {
                Register::XMM0 + idx as u32
            }
        };
        let dst = reg(dst_i, dst_y);
        let idx = reg(idx_i, idx_y);
        let mask = reg(mask_i, mask_y);
        let mask_off = if idx64 {
            GATHER_MASK64_OFF
        } else {
            GATHER_MASK32_OFF
        };
        let mask_mem =
            MemoryOperand::with_base_displ(base.0, (MEM_BASE + mask_off) as i64 - base.1 as i64);
        let clamp = if idx_y {
            Instruction::with3(Code::VEX_Vpand_ymm_ymm_ymmm256, idx, idx, mask_mem).ok()?
        } else {
            Instruction::with3(Code::VEX_Vpand_xmm_xmm_xmmm128, idx, idx, mask_mem).ok()?
        };
        let scale = [1u32, 2, 4, 8][self.rng.random_range(0..4)];
        // Keep gathers inside mapped sandbox: Rosetta 2 aborts on a faulting gather.
        let disp = MEM_BASE as i64 - base.1 as i64;
        let mem = MemoryOperand::with_base_index_scale_displ_size(base.0, idx, scale, disp, 1);
        let gather = Instruction::with3(code, dst, mem, mask).ok()?;
        Some(vec![clamp, gather])
    }

    /// Generate a VEX (`avx`, `avx2`, `fma`) case with YMM prologue/epilogue for full 256-bit checking.
    fn case_vex(&mut self, mode: ExtMode) -> Generated {
        self.pinned.clear();
        let pool = [
            Register::RBX,
            Register::RBP,
            Register::RSI,
            Register::RDI,
            Register::R8,
            Register::R9,
            Register::R10,
            Register::R11,
            Register::R12,
            Register::R13,
            Register::R14,
            Register::R15,
        ];
        let b = pool[self.rng.random_range(0..pool.len())];
        let ix = loop {
            let r = pool[self.rng.random_range(0..pool.len())];
            if r != b {
                break r;
            }
        };
        let data_limit = if mode == ExtMode::Avx2 {
            GATHER_DATA_LEN
        } else {
            YMM_DATA_LEN
        };
        let base = (b, MEM_BASE + 32 * self.rng.random_range(0..data_limit / 32));
        let index = (ix, self.rng.random_range(0..16));
        let protected = [b, ix];
        let active = self.pick_active_ymms();

        // Prologue: load all 8 active 256-bit YMM registers deterministically from YMM_IN_OFF.
        let mut prologue = Vec::with_capacity(active.len());
        for (k, &r) in active.iter().enumerate() {
            let m = MemoryOperand::with_base_displ(
                base.0,
                (MEM_BASE + YMM_IN_OFF + 32 * k as u64) as i64 - base.1 as i64,
            );
            prologue.push(
                Instruction::with2(Code::VEX_Vmovdqu_ymm_ymmm256, Register::YMM0 + r as u32, m)
                    .expect("vmovdqu prologue"),
            );
        }

        // Body: mix primary VEX ops + ~15% legacy SSE/flag-reader mix (+ gathers in avx2).
        let n = self.rng.random_range(1..=self.max_len);
        let mut body: Vec<Instruction> = Vec::with_capacity(n + 4);
        let mut tries = 0;
        while body.len() < n && tries < n * 50 {
            tries += 1;
            if mode == ExtMode::Avx2 && self.rng.random_bool(0.12) {
                if let Some(s) = self.gather_op(base, &active) {
                    let mut trial = body.clone();
                    trial.extend(s.iter().copied());
                    if assemble(&s).is_some() && valid(&trial, &protected) {
                        body = trial;
                    }
                }
                continue;
            }
            let use_mix = !self.secondary_templates.is_empty() && self.rng.random_bool(0.18);
            let code = if use_mix {
                self.secondary_templates[self.rng.random_range(0..self.secondary_templates.len())]
            } else {
                self.templates[self.rng.random_range(0..self.templates.len())]
            };
            let Some(i) =
                self.one_vex_or_legacy(code, base, index, &protected, &active, data_limit, false)
            else {
                continue;
            };
            let mut trial = body.clone();
            trial.push(i);
            if assemble(&[i]).is_some() && valid(&trial, &protected) {
                body = trial;
            }
        }
        // Occasional forward branches or counted loops over the VEX body (testing cross-block YMM state!).
        // Never branch over a `vpand + vgather` pair (would skip index clamping and crash Rosetta).
        let has_gather = body.iter().any(|i| {
            matches!(
                i.mnemonic(),
                Mnemonic::Vpgatherdd
                    | Mnemonic::Vpgatherdq
                    | Mnemonic::Vpgatherqd
                    | Mnemonic::Vpgatherqq
                    | Mnemonic::Vgatherdps
                    | Mnemonic::Vgatherdpd
                    | Mnemonic::Vgatherqps
                    | Mnemonic::Vgatherqpd
            )
        });
        if !has_gather {
            match self.rng.random_range(0..20) {
                0..=4 => self.add_forward_branches(&mut body, &protected),
                5..=7 => self.add_loop(&mut body, &protected, &pool),
                _ => {}
            }
        }

        // Epilogue: store all 8 active 256-bit YMM registers to YMM_OUT_OFF and vzeroupper.
        let mut epilogue = Vec::with_capacity(active.len() + 1);
        for (k, &r) in active.iter().enumerate() {
            let m = MemoryOperand::with_base_displ(
                base.0,
                (MEM_BASE + YMM_OUT_OFF + 32 * k as u64) as i64 - base.1 as i64,
            );
            epilogue.push(
                Instruction::with2(Code::VEX_Vmovdqu_ymmm256_ymm, m, Register::YMM0 + r as u32)
                    .expect("vmovdqu epilogue"),
            );
        }
        epilogue.push(Instruction::with(Code::VEX_Vzeroupper));

        let fixed_head = prologue.len();
        let fixed_tail = epilogue.len();
        let mut instrs = prologue;
        instrs.extend(body);
        instrs.extend(epilogue);

        let (gpr, rflags, xmm, mxcsr, mut mem) = self.init_state(base, index);
        // Populate YMM_IN_OFF with rich 256-bit patterns (both lo128 and hi128 non-zero!).
        for k in 0..active.len() {
            let off = (YMM_IN_OFF + 32 * k as u64) as usize;
            let lo = self.vex_half_value(mode);
            let mut hi = self.vex_half_value(mode);
            if hi == 0 {
                hi = 0x3f80_0000_bf80_0000_4000_0000_c000_0000;
            }
            mem[off..off + 16].copy_from_slice(&lo.to_le_bytes());
            mem[off + 16..off + 32].copy_from_slice(&hi.to_le_bytes());
        }
        // Zero YMM_OUT_OFF so untouched bytes stay predictable.
        mem[YMM_OUT_OFF as usize..YMM_OUT_OFF as usize + 32 * active.len()].fill(0);
        // Pinned gather index masks for avx2 (0x0000_00ff per 32-bit or 64-bit lane).
        if mode == ExtMode::Avx2 {
            for l in 0..8 {
                let off = GATHER_MASK32_OFF as usize + 4 * l;
                mem[off..off + 4].copy_from_slice(&0x0000_00ffu32.to_le_bytes());
            }
            for l in 0..4 {
                let off = GATHER_MASK64_OFF as usize + 8 * l;
                mem[off..off + 8].copy_from_slice(&0x0000_0000_0000_00ffu64.to_le_bytes());
            }
        }
        let code = assemble(&instrs).expect("validated VEX instructions encode");
        Generated {
            case: Case {
                code,
                code_base: CODE_BASE,
                gpr,
                rflags,
                xmm,
                mxcsr,
                mem_base: MEM_BASE,
                mem,
            },
            instrs,
            protected,
            fixed_head,
            fixed_tail,
        }
    }

    /// Generate a BMI1/BMI2 case (32-bit & 64-bit GPR bit manipulation + flags).
    fn case_bmi(&mut self) -> Generated {
        self.pinned.clear();
        let pool = [
            Register::RBX,
            Register::RBP,
            Register::RSI,
            Register::RDI,
            Register::R8,
            Register::R9,
            Register::R10,
            Register::R11,
            Register::R12,
            Register::R13,
            Register::R14,
            Register::R15,
        ];
        let b = pool[self.rng.random_range(0..pool.len())];
        let ix = loop {
            let r = pool[self.rng.random_range(0..pool.len())];
            if r != b {
                break r;
            }
        };
        let base = (b, MEM_BASE + 16 * self.rng.random_range(0..DATA_LEN / 16));
        let index = (ix, self.rng.random_range(0..16));
        let protected = [b, ix];
        let n = self.rng.random_range(1..=self.max_len);
        let mut instrs: Vec<Instruction> = Vec::with_capacity(n + 4);
        let mut tries = 0;
        let dummy_active = [0usize; 1];
        while instrs.len() < n && tries < n * 50 {
            tries += 1;
            let use_mix = !self.secondary_templates.is_empty() && self.rng.random_bool(0.3);
            let code = if use_mix {
                self.secondary_templates[self.rng.random_range(0..self.secondary_templates.len())]
            } else {
                self.templates[self.rng.random_range(0..self.templates.len())]
            };
            let Some(i) = self.one_vex_or_legacy(
                code,
                base,
                index,
                &protected,
                &dummy_active,
                DATA_LEN,
                false,
            ) else {
                continue;
            };
            let mut trial = instrs.clone();
            trial.push(i);
            if assemble(&[i]).is_some() && valid(&trial, &protected) {
                instrs = trial;
            }
        }
        match self.rng.random_range(0..20) {
            0..=5 => self.add_forward_branches(&mut instrs, &protected),
            6..=8 => self.add_loop(&mut instrs, &protected, &pool),
            9..=11 => self.add_call(&mut instrs, &protected),
            _ => {}
        }
        let (gpr, rflags, xmm, mxcsr, mem) = self.init_state(base, index);
        let code = assemble(&instrs).expect("validated BMI instructions encode");
        Generated {
            case: Case {
                code,
                code_base: CODE_BASE,
                gpr,
                rflags,
                xmm,
                mxcsr,
                mem_base: MEM_BASE,
                mem,
            },
            instrs,
            protected,
            fixed_head: 0,
            fixed_tail: 0,
        }
    }

    /// Generate a 64-bit x87 case testing `fild`/`fistp`/`fisttp` m16/m32/m64 (including lossless
    /// 64-bit integer round-trips), `fld`/`fst`/`fstp`, arithmetic, `fcomi`/`fucomi`/`fcmov`,
    /// `frndint`/`fsqrt`/`fscale`/`fxtract`/`fprem`/`fprem1`, rounding modes, and status/tag words.
    fn case_x87_64(&mut self) -> Generated {
        self.pinned.clear();
        let pool = [
            Register::RBX,
            Register::RBP,
            Register::RSI,
            Register::RDI,
            Register::R8,
            Register::R9,
            Register::R10,
            Register::R11,
            Register::R12,
            Register::R13,
            Register::R14,
            Register::R15,
        ];
        let b = pool[self.rng.random_range(0..pool.len())];
        let ix = loop {
            let r = pool[self.rng.random_range(0..pool.len())];
            if r != b {
                break r;
            }
        };
        let base = (b, MEM_BASE + 16 * self.rng.random_range(0..0x400 / 16));
        let index = (ix, self.rng.random_range(0..16));
        let protected = [b, ix];

        let (gpr, rflags, xmm, mxcsr, mut mem) = self.init_state(base, index);

        // Sandbox layout for x87-64:
        // [0x000..0x100): 32 f64 values (slot 31 = QNaN for unordered compares)
        // [0x100..0x180): 32 f32 values
        // [0x180..0x200): 32 i32 / 64 i16 values
        // [0x200..0x280): 16 full 64-bit i64 values (for lossless fild/fistp m64 round-trips)
        // [0x280..0x288): 4 u16 FCW words (PC=53-bit, all exceptions masked, RC=0..3)
        // [0x290..0x310): 16 53-bit-exact i64 values (safe for fild m64 + arithmetic)
        // [0x400..0x600): FNSTENV / FNSAVE round-trip scratch
        // [0x800..0x900): body store outputs
        // [0x900..0x980): epilogue stack drain (fstp m64fp)
        // [0x980..0x9a0): epilogue fnstenv (FCW, FSW TOP+CC, FTW tag word)
        for k in 0..32usize {
            let v = if k == 31 {
                f64::NAN
            } else if self.rng.random_bool(0.75) {
                X87_64_F64S[self.rng.random_range(0..X87_64_F64S.len())]
            } else {
                self.rng.random_range(-1000.0f64..1000.0)
            };
            mem[8 * k..8 * k + 8].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        for k in 0..32usize {
            let v = self.rng.random_range(-1000.0f32..1000.0);
            mem[0x100 + 4 * k..0x100 + 4 * k + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        for k in 0..32usize {
            let v: i32 = match self.rng.random_range(0..5) {
                0 => 0,
                1 => self.rng.random_range(-20..=20),
                2 => self.rng.random_range(-10000..=10000),
                3 => [i32::MIN, i32::MAX, i16::MIN as i32, i16::MAX as i32]
                    [self.rng.random_range(0..4)],
                _ => self.rng.random(),
            };
            mem[0x180 + 4 * k..0x180 + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        for k in 0..16usize {
            let v = if self.rng.random_bool(0.75) {
                X87_64_I64_FULL[self.rng.random_range(0..X87_64_I64_FULL.len())]
            } else {
                self.rng.random()
            };
            mem[0x200 + 8 * k..0x200 + 8 * k + 8].copy_from_slice(&v.to_le_bytes());
        }
        for rc in 0..4u16 {
            let cw = 0x027fu16 | (rc << 10);
            mem[0x280 + 2 * rc as usize..0x280 + 2 * rc as usize + 2]
                .copy_from_slice(&cw.to_le_bytes());
        }
        for k in 0..16usize {
            // Strictly within 53-bit exact range for f64 arithmetic.
            let v: i64 = match self.rng.random_range(0..4) {
                0 => 0,
                1 => self.rng.random_range(-1000..=1000),
                2 => self.rng.random_range(-(1i64 << 40)..=(1i64 << 40)),
                _ => self.rng.random_range(-(1i64 << 52)..=(1i64 << 52)),
            };
            mem[0x290 + 8 * k..0x290 + 8 * k + 8].copy_from_slice(&v.to_le_bytes());
        }
        // [0x310..0x390): 16 bounded scale values in [-16.0, 16.0] for fscale (stays in f64 range).
        for k in 0..16usize {
            let v = self.rng.random_range(-16..=16) as f64
                + [0.0, 0.25, -0.5, 0.75][self.rng.random_range(0..4)];
            mem[0x310 + 8 * k..0x310 + 8 * k + 8].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        mem[0x400..0x9c0].fill(0);

        let at = |off: u64| {
            MemoryOperand::with_base_displ(base.0, (MEM_BASE + off) as i64 - base.1 as i64)
        };
        let st = |i: usize| Register::ST0 + i as u32;

        let mut instrs = Vec::new();
        // Fixed prologue: fninit + fldcw PC=53-bit (RC=0 or random).
        instrs.push(Instruction::with(Code::Fninit));
        let init_rc = if self.rng.random_bool(0.5) {
            0
        } else {
            self.rng.random_range(0..4u64)
        };
        instrs
            .push(Instruction::with1(Code::Fldcw_m2byte, at(0x280 + 2 * init_rc)).expect("fldcw"));
        let fixed_head = instrs.len();

        let init_depth = self.rng.random_range(2..=4usize);
        for _ in 0..init_depth {
            let slot = self.rng.random_range(0..32u64) * 8;
            instrs.push(Instruction::with1(Code::Fld_m64fp, at(slot)).expect("fld64"));
        }
        let mut depth = init_depth;
        let mut out_slot = 0u64;
        let steps = self.rng.random_range(1..=self.max_len.min(12));

        for _ in 0..steps {
            match self.rng.random_range(0..20) {
                // Lossless 64-bit integer round-trip (`fild m64` -> optional `fxch`/`fld st0`/pair -> `fistp`/`fisttp m64`).
                0..=2 if depth <= 5 && out_slot + 2 <= 32 => {
                    let s1 = 0x200 + self.rng.random_range(0..16u64) * 8;
                    let o1 = 0x800 + out_slot * 8;
                    out_slot += 1;
                    instrs.push(Instruction::with1(Code::Fild_m64int, at(s1)).expect("fild64"));
                    match self.rng.random_range(0..4) {
                        0 => {
                            // Simple fild m64 -> fistp/fisttp m64
                            let c = if self.rng.random_bool(0.5) {
                                Code::Fistp_m64int
                            } else {
                                Code::Fisttp_m64int
                            };
                            instrs.push(Instruction::with1(c, at(o1)).expect("fistp64"));
                        }
                        1 if depth >= 1 => {
                            // fild m64; fxch st(1); fxch st(1); fistp m64
                            instrs.push(
                                Instruction::with2(Code::Fxch_st0_sti, Register::ST0, st(1))
                                    .expect("fxch"),
                            );
                            instrs.push(
                                Instruction::with2(Code::Fxch_st0_sti, Register::ST0, st(1))
                                    .expect("fxch"),
                            );
                            instrs.push(
                                Instruction::with1(Code::Fistp_m64int, at(o1)).expect("fistp64"),
                            );
                        }
                        2 => {
                            // fild m64; fld st(0); fisttp m64; fistp m64
                            let o2 = 0x800 + out_slot * 8;
                            out_slot += 1;
                            instrs.push(
                                Instruction::with1(Code::Fld_sti, Register::ST0).expect("fld st0"),
                            );
                            instrs.push(
                                Instruction::with1(Code::Fisttp_m64int, at(o1)).expect("fisttp64"),
                            );
                            instrs.push(
                                Instruction::with1(Code::Fistp_m64int, at(o2)).expect("fistp64"),
                            );
                        }
                        _ => {
                            // Delphi/FastCode LIFO pair: fild a; fild b; fistp b; fistp a
                            let s2 = 0x200 + self.rng.random_range(0..16u64) * 8;
                            let o2 = 0x800 + out_slot * 8;
                            out_slot += 1;
                            instrs.push(
                                Instruction::with1(Code::Fild_m64int, at(s2)).expect("fild64"),
                            );
                            instrs.push(
                                Instruction::with1(Code::Fistp_m64int, at(o1)).expect("fistp64"),
                            );
                            instrs.push(
                                Instruction::with1(Code::Fistp_m64int, at(o2)).expect("fistp64"),
                            );
                        }
                    }
                }
                // Push constant, f64, f32, i16, i32, or 53-bit-exact i64, or st(k)
                3..=4 if depth < 6 => {
                    let i = match self.rng.random_range(0..7) {
                        0 => Instruction::with(Code::Fld1),
                        1 => Instruction::with(Code::Fldz),
                        2 => Instruction::with1(
                            Code::Fld_m64fp,
                            at(self.rng.random_range(0..32u64) * 8),
                        )
                        .expect("fld64"),
                        3 => Instruction::with1(
                            Code::Fld_m32fp,
                            at(0x100 + self.rng.random_range(0..32u64) * 4),
                        )
                        .expect("fld32"),
                        4 => Instruction::with1(
                            Code::Fild_m16int,
                            at(0x180 + self.rng.random_range(0..64u64) * 2),
                        )
                        .expect("fild16"),
                        5 => Instruction::with1(
                            Code::Fild_m32int,
                            at(0x180 + self.rng.random_range(0..32u64) * 4),
                        )
                        .expect("fild32"),
                        _ => Instruction::with1(
                            Code::Fild_m64int,
                            at(0x290 + self.rng.random_range(0..16u64) * 8),
                        )
                        .expect("fild64_53"),
                    };
                    instrs.push(i);
                    depth += 1;
                }
                // Binary reg-reg (non-popping)
                5..=6 if depth >= 2 => {
                    let k = self.rng.random_range(1..depth);
                    let codes = [
                        Code::Fadd_st0_sti,
                        Code::Fadd_sti_st0,
                        Code::Fsub_st0_sti,
                        Code::Fsub_sti_st0,
                        Code::Fsubr_st0_sti,
                        Code::Fsubr_sti_st0,
                        Code::Fmul_st0_sti,
                        Code::Fmul_sti_st0,
                        Code::Fdiv_st0_sti,
                        Code::Fdiv_sti_st0,
                        Code::Fdivr_st0_sti,
                        Code::Fdivr_sti_st0,
                    ];
                    let c = codes[self.rng.random_range(0..codes.len())];
                    let (a, b) = if format!("{c:?}").contains("st0_sti") {
                        (Register::ST0, st(k))
                    } else {
                        (st(k), Register::ST0)
                    };
                    instrs.push(Instruction::with2(c, a, b).expect("x87 bin"));
                }
                // Binary popping
                7..=8 if depth >= 2 => {
                    let k = self.rng.random_range(1..depth);
                    let codes = [
                        Code::Faddp_sti_st0,
                        Code::Fsubp_sti_st0,
                        Code::Fsubrp_sti_st0,
                        Code::Fmulp_sti_st0,
                        Code::Fdivp_sti_st0,
                        Code::Fdivrp_sti_st0,
                    ];
                    let c = codes[self.rng.random_range(0..codes.len())];
                    instrs.push(Instruction::with2(c, st(k), Register::ST0).expect("x87 pop"));
                    depth -= 1;
                }
                // Memory arithmetic (f64/f32/i32/i16)
                9 if depth >= 1 => {
                    let i = match self.rng.random_range(0..8) {
                        0 => Instruction::with1(
                            Code::Fadd_m64fp,
                            at(self.rng.random_range(0..32u64) * 8),
                        ),
                        1 => Instruction::with1(
                            Code::Fsub_m64fp,
                            at(self.rng.random_range(0..32u64) * 8),
                        ),
                        2 => Instruction::with1(
                            Code::Fmul_m64fp,
                            at(self.rng.random_range(0..32u64) * 8),
                        ),
                        3 => Instruction::with1(
                            Code::Fdiv_m64fp,
                            at(self.rng.random_range(0..32u64) * 8),
                        ),
                        4 => Instruction::with1(
                            Code::Fdivr_m32fp,
                            at(0x100 + self.rng.random_range(0..32u64) * 4),
                        ),
                        5 => Instruction::with1(
                            Code::Fiadd_m32int,
                            at(0x180 + self.rng.random_range(0..32u64) * 4),
                        ),
                        6 => Instruction::with1(
                            Code::Fisub_m32int,
                            at(0x180 + self.rng.random_range(0..32u64) * 4),
                        ),
                        _ => Instruction::with1(
                            Code::Fimul_m16int,
                            at(0x180 + self.rng.random_range(0..64u64) * 2),
                        ),
                    };
                    instrs.push(i.expect("x87 mem"));
                }
                // Unary ops: fchs, fabs, frndint, fxch, fsqrt (on |st0|), fscale, fprem/fprem1
                10..=11 if depth >= 1 => {
                    match self.rng.random_range(0..7) {
                        0 => instrs.push(Instruction::with(Code::Fchs)),
                        1 => instrs.push(Instruction::with(Code::Fabs)),
                        2 => instrs.push(Instruction::with(Code::Frndint)),
                        3 if depth >= 2 => {
                            let k = self.rng.random_range(1..depth);
                            instrs.push(
                                Instruction::with2(Code::Fxch_st0_sti, Register::ST0, st(k))
                                    .expect("fxch"),
                            );
                        }
                        4 => {
                            instrs.push(Instruction::with(Code::Fabs));
                            instrs.push(Instruction::with(Code::Fsqrt));
                        }
                        5 if depth < 7 => {
                            // fscale with bounded scale in [-16, 16]: push scale, swap to st(1),
                            // fscale (`st(0) *= 2^trunc(st(1))`), then swap & pop scale.
                            let s = 0x310 + self.rng.random_range(0..16u64) * 8;
                            instrs.push(
                                Instruction::with1(Code::Fld_m64fp, at(s)).expect("fld scale"),
                            );
                            instrs.push(
                                Instruction::with2(Code::Fxch_st0_sti, Register::ST0, st(1))
                                    .expect("fxch"),
                            );
                            instrs.push(Instruction::with(Code::Fscale));
                            instrs.push(
                                Instruction::with2(Code::Fxch_st0_sti, Register::ST0, st(1))
                                    .expect("fxch"),
                            );
                            instrs.push(
                                Instruction::with1(Code::Fstp_sti, Register::ST0).expect("fstp"),
                            );
                        }
                        _ if depth >= 2 => {
                            let c = if self.rng.random_bool(0.5) {
                                Code::Fprem
                            } else {
                                Code::Fprem1
                            };
                            instrs.push(Instruction::with(c));
                        }
                        _ => instrs.push(Instruction::with(Code::Fchs)),
                    }
                }
                // FCOMI / FUCOMI / FCOMIP / FUCOMIP (sets RFLAGS ZF, PF, CF!)
                12..=13 if depth >= 2 => {
                    let k = self.rng.random_range(1..depth);
                    let pop = self.rng.random_bool(0.4);
                    let c = match (self.rng.random_bool(0.5), pop) {
                        (false, false) => Code::Fcomi_st0_sti,
                        (true, false) => Code::Fucomi_st0_sti,
                        (false, true) => Code::Fcomip_st0_sti,
                        (true, true) => Code::Fucomip_st0_sti,
                    };
                    instrs.push(Instruction::with2(c, Register::ST0, st(k)).expect("fcomi"));
                    if pop {
                        depth -= 1;
                    }
                }
                // FCMOVcc (reads RFLAGS)
                14 if depth >= 2 => {
                    let k = self.rng.random_range(1..depth);
                    let codes = [
                        Code::Fcmovb_st0_sti,
                        Code::Fcmove_st0_sti,
                        Code::Fcmovbe_st0_sti,
                        Code::Fcmovu_st0_sti,
                        Code::Fcmovnb_st0_sti,
                        Code::Fcmovne_st0_sti,
                        Code::Fcmovnbe_st0_sti,
                        Code::Fcmovnu_st0_sti,
                    ];
                    let c = codes[self.rng.random_range(0..codes.len())];
                    instrs.push(Instruction::with2(c, Register::ST0, st(k)).expect("fcmov"));
                }
                // FCOM / FUCOM / FTST / FXAM + FNSTSW AX + mask C0|C2|C3|TOP
                15 if depth >= 2 => {
                    let k = self.rng.random_range(1..depth);
                    let is_fxam = match self.rng.random_range(0..4) {
                        0 => {
                            instrs.push(
                                Instruction::with2(Code::Fcom_st0_sti, Register::ST0, st(k))
                                    .expect("fcom"),
                            );
                            false
                        }
                        1 => {
                            instrs.push(
                                Instruction::with2(Code::Fucom_st0_sti, Register::ST0, st(k))
                                    .expect("fucom"),
                            );
                            false
                        }
                        2 => {
                            instrs.push(Instruction::with(Code::Ftst));
                            false
                        }
                        _ => {
                            instrs.push(Instruction::with(Code::Fxam));
                            true
                        }
                    };
                    instrs.push(Instruction::with1(Code::Fnstsw_AX, Register::AX).expect("fnstsw"));
                    // Fxam sets C1 (sign); other compares leave C1=0 (or stack-fault). Mask out sticky exceptions [7:0].
                    let mask = if is_fxam { 0x7f00u32 } else { 0x7d00u32 };
                    instrs.push(
                        Instruction::with2(Code::And_rm32_imm32, Register::EAX, mask).expect("and"),
                    );
                }
                // FST / FSTP / FIST / FISTP / FISTTP (m16/m32/m64) to scratch output area
                16..=17 if depth >= 1 && out_slot < 32 => {
                    let off = 0x800 + out_slot * 8;
                    out_slot += 1;
                    let (c, pops) = match self.rng.random_range(0..9) {
                        0 => (Code::Fst_m64fp, false),
                        1 => (Code::Fst_m32fp, false),
                        2 => (Code::Fist_m16int, false),
                        3 => (Code::Fist_m32int, false),
                        4 => (Code::Fistp_m16int, true),
                        5 => (Code::Fistp_m32int, true),
                        6 => (Code::Fistp_m64int, true),
                        7 => (Code::Fisttp_m32int, true),
                        _ => (Code::Fisttp_m64int, true),
                    };
                    instrs.push(Instruction::with1(c, at(off)).expect("fst/fist"));
                    if pops {
                        depth -= 1;
                    }
                }
                // FLDCW (rounding mode change) + FNSTCW
                18 => {
                    let rc = self.rng.random_range(0..4u64);
                    instrs.push(
                        Instruction::with1(Code::Fldcw_m2byte, at(0x280 + rc * 2)).expect("fldcw"),
                    );
                    if out_slot < 32 {
                        let off = 0x800 + out_slot * 8;
                        out_slot += 1;
                        instrs.push(
                            Instruction::with1(Code::Fnstcw_m2byte, at(off)).expect("fnstcw"),
                        );
                    }
                }
                // FNSTENV + FLDENV or FNSAVE + FRSTOR round-trip (verifying FCW/FSW/FTW/stack preservation!)
                19 => {
                    if self.rng.random_bool(0.5) {
                        instrs.push(Instruction::with(Code::Fnclex));
                        instrs.push(
                            Instruction::with1(Code::Fnstenv_m28byte, at(0x400)).expect("fnstenv"),
                        );
                        instrs.push(
                            Instruction::with1(Code::Fldenv_m28byte, at(0x400)).expect("fldenv"),
                        );
                        // Keep only the arch-defined 16-bit FCW, FSW (TOP+C0/C2/C3), FTW words;
                        // zero reserved upper 16-bit halves (+2/+6/+10) and FIP/FDP/FOP [12..28].
                        instrs.push(
                            Instruction::with2(Code::And_rm32_imm32, at(0x400), 0xffffu32)
                                .expect("m0"),
                        );
                        instrs.push(
                            Instruction::with2(Code::And_rm32_imm32, at(0x404), 0x7d00u32)
                                .expect("m4"),
                        );
                        instrs.push(
                            Instruction::with2(Code::And_rm32_imm32, at(0x408), 0xffffu32)
                                .expect("m8"),
                        );
                        instrs.push(
                            Instruction::with2(Code::Mov_rm64_imm32, at(0x40c), 0i32).expect("z1"),
                        );
                        instrs.push(
                            Instruction::with2(Code::Mov_rm64_imm32, at(0x414), 0i32).expect("z2"),
                        );
                    } else {
                        instrs.push(Instruction::with(Code::Fnclex));
                        instrs.push(
                            Instruction::with1(Code::Fnsave_m108byte, at(0x440)).expect("fnsave"),
                        );
                        instrs.push(
                            Instruction::with1(Code::Frstor_m108byte, at(0x440)).expect("frstor"),
                        );
                        // Keep only arch-defined 16-bit FCW/FSW/FTW; zero reserved halves & 80-bit image.
                        instrs.push(
                            Instruction::with2(Code::And_rm32_imm32, at(0x440), 0xffffu32)
                                .expect("m0"),
                        );
                        instrs.push(
                            Instruction::with2(Code::And_rm32_imm32, at(0x444), 0x7d00u32)
                                .expect("m4"),
                        );
                        instrs.push(
                            Instruction::with2(Code::And_rm32_imm32, at(0x448), 0xffffu32)
                                .expect("m8"),
                        );
                        for off in (0x44c..0x4ac).step_by(8) {
                            instrs.push(
                                Instruction::with2(Code::Mov_rm64_imm32, at(off), 0i32)
                                    .expect("zs"),
                            );
                        }
                    }
                }
                _ => {}
            }
            if depth == 0 {
                instrs.push(Instruction::with(Code::Fld1));
                depth = 1;
            }
        }

        // Epilogue:
        // 1. Clear sticky FSW exception bits (`fnclex`), capture FCW/FSW(TOP+CC)/FTW via `fnstenv`,
        //    mask out C1 (bit 9 of FSW) and zero FIP/FDP/FOP [12..28].
        // 2. Drain all remaining stack slots to `[base + 0x900 + 8*k]`.
        // 3. `fninit` to leave the FPU clean.
        // Keep only arch-defined 16-bit FCW, FSW (TOP[13:11] + C0/C2/C3 = 0x7d00), and FTW;
        // zero SDM-reserved upper 16-bit halves (+2/+6/+10) and FIP/FDP/FOP [12..28].
        let mut epilogue = vec![
            Instruction::with(Code::Fnclex),
            Instruction::with1(Code::Fnstenv_m28byte, at(0x980)).expect("fnstenv epi"),
            Instruction::with2(Code::And_rm32_imm32, at(0x980), 0xffffu32).expect("mask fcw"),
            Instruction::with2(Code::And_rm32_imm32, at(0x984), 0x7d00u32).expect("mask fsw"),
            Instruction::with2(Code::And_rm32_imm32, at(0x988), 0xffffu32).expect("mask ftw"),
            Instruction::with2(Code::Mov_rm64_imm32, at(0x98c), 0i32).expect("z1"),
            Instruction::with2(Code::Mov_rm64_imm32, at(0x994), 0i32).expect("z2"),
        ];
        for k in 0..depth {
            epilogue.push(
                Instruction::with1(Code::Fstp_m64fp, at(0x900 + 8 * k as u64)).expect("fstp epi"),
            );
        }
        epilogue.push(Instruction::with(Code::Fninit));
        let fixed_tail = epilogue.len();
        instrs.extend(epilogue);

        let code = assemble(&instrs).expect("validated x87-64 instructions encode");
        Generated {
            case: Case {
                code,
                code_base: CODE_BASE,
                gpr,
                rflags,
                xmm,
                mxcsr,
                mem_base: MEM_BASE,
                mem,
            },
            instrs,
            protected,
            fixed_head,
            fixed_tail,
        }
    }

    /// Build a RIP-relative `[rip + disp32]` memory operand.
    fn mem_riprel(
        &mut self,
        size: usize,
        data_limit: u64,
        is_lea: bool,
        allow_code_read: bool,
    ) -> MemoryOperand {
        if is_lea && self.rng.random_bool(0.5) {
            // LEA never dereferences: test negative, zero, small positive, and large ±disp32!
            let disp: i64 = match self.rng.random_range(0..5) {
                0 => 0,
                1 => self.rng.random_range(-0x4000..=0x4000),
                2 => -self.rng.random_range(1..=0x10_0000),
                3 => self.rng.random_range(-0x7000_0000..=0x7000_0000),
                _ => [-0x7000_0000i64, -0x1000, -1, 1, 0x1000, 0x7000_0000]
                    [self.rng.random_range(0..6)],
            };
            return MemoryOperand::with_base_displ(Register::RIP, CODE_BASE as i64 + disp);
        }
        let size = size.max(1) as u64;
        if allow_code_read && size <= 16 && self.rng.random_bool(0.12) {
            // Negative RIP-relative displacement reading the case's own code bytes at CODE_BASE!
            let off = self.rng.random_range(0..=32u64) & !(size - 1);
            return MemoryOperand::with_base_displ(Register::RIP, (CODE_BASE + off) as i64);
        }
        let mut off = self.rng.random_range(0..=data_limit - size);
        if size >= 32 {
            if self.rng.random_bool(0.9) {
                off &= !31;
            }
        } else if size >= 16 {
            if self.rng.random_bool(0.9) {
                off &= !15;
            }
        } else if self.rng.random_bool(0.75) {
            off &= !(size - 1);
        }
        if self.rng.random_bool(0.05) {
            off += FAULT_PAGE;
        }
        MemoryOperand::with_base_displ(Register::RIP, (MEM_BASE + off) as i64)
    }

    /// Generate a 64-bit RIP-relative (`[rip + disp32]`) case across ALU, LEA, BMI, SSE, and AVX.
    fn case_riprel(&mut self) -> Generated {
        self.pinned.clear();
        let pool = [
            Register::RBX,
            Register::RBP,
            Register::RSI,
            Register::RDI,
            Register::R8,
            Register::R9,
            Register::R10,
            Register::R11,
            Register::R12,
            Register::R13,
            Register::R14,
            Register::R15,
        ];
        let b = pool[self.rng.random_range(0..pool.len())];
        let ix = loop {
            let r = pool[self.rng.random_range(0..pool.len())];
            if r != b {
                break r;
            }
        };
        let base = (
            b,
            MEM_BASE + 32 * self.rng.random_range(0..YMM_DATA_LEN / 32),
        );
        let index = (ix, self.rng.random_range(0..16));
        let protected = [b, ix];
        let active = [0usize, 1, 2, 3, 8, 9, 10, 11];

        // Prologue: load active YMM registers via RIP-relative `vmovdqu ymmK, [rip + ...]`!
        let mut prologue = Vec::with_capacity(active.len());
        for (k, &r) in active.iter().enumerate() {
            let m = MemoryOperand::with_base_displ(
                Register::RIP,
                (MEM_BASE + YMM_IN_OFF + 32 * k as u64) as i64,
            );
            prologue.push(
                Instruction::with2(Code::VEX_Vmovdqu_ymm_ymmm256, Register::YMM0 + r as u32, m)
                    .expect("riprel vmovdqu prologue"),
            );
        }

        let n = self.rng.random_range(1..=self.max_len);
        let mut body: Vec<Instruction> = Vec::with_capacity(n + 4);
        let mut tries = 0;
        while body.len() < n && tries < n * 60 {
            tries += 1;
            let code = self.templates[self.rng.random_range(0..self.templates.len())];
            let Some(i) =
                self.one_vex_or_legacy(code, base, index, &protected, &active, YMM_DATA_LEN, true)
            else {
                continue;
            };
            // Skip DIV/IDIV/BT* reg-offset with RIP-rel (would write to memory or need unbounded offset).
            if matches!(
                i.mnemonic(),
                Mnemonic::Div
                    | Mnemonic::Idiv
                    | Mnemonic::Bt
                    | Mnemonic::Bts
                    | Mnemonic::Btr
                    | Mnemonic::Btc
            ) {
                continue;
            }
            // Skip CMPXCHG r32, r32 (already filtered in case_once, mem form is fine).
            if i.mnemonic() == Mnemonic::Cmpxchg
                && i.op0_kind() == OpKind::Register
                && i.op0_register().size() == 4
            {
                continue;
            }
            let mut trial = body.clone();
            trial.push(i);
            if assemble(&[i]).is_some() && valid(&trial, &protected) {
                body = trial;
            }
        }
        // Branches, counted loops, and calls around RIP-relative instructions!
        match self.rng.random_range(0..20) {
            0..=5 => self.add_forward_branches(&mut body, &protected),
            6..=8 => self.add_loop(&mut body, &protected, &pool),
            9..=11 => self.add_call(&mut body, &protected),
            _ => {}
        }

        // Epilogue: store active YMM registers via RIP-relative `vmovdqu [rip + ...], ymmK` + vzeroupper!
        let mut epilogue = Vec::with_capacity(active.len() + 1);
        for (k, &r) in active.iter().enumerate() {
            let m = MemoryOperand::with_base_displ(
                Register::RIP,
                (MEM_BASE + YMM_OUT_OFF + 32 * k as u64) as i64,
            );
            epilogue.push(
                Instruction::with2(Code::VEX_Vmovdqu_ymmm256_ymm, m, Register::YMM0 + r as u32)
                    .expect("riprel vmovdqu epilogue"),
            );
        }
        epilogue.push(Instruction::with(Code::VEX_Vzeroupper));

        let fixed_head = prologue.len();
        let fixed_tail = epilogue.len();
        let mut instrs = prologue;
        instrs.extend(body);
        instrs.extend(epilogue);

        let (gpr, rflags, xmm, mxcsr, mut mem) = self.init_state(base, index);
        for k in 0..active.len() {
            let off = (YMM_IN_OFF + 32 * k as u64) as usize;
            let lo = self.xmm_value();
            let mut hi = self.xmm_value();
            if hi == 0 {
                hi = 0x3f80_0000_bf80_0000_4000_0000_c000_0000;
            }
            mem[off..off + 16].copy_from_slice(&lo.to_le_bytes());
            mem[off + 16..off + 32].copy_from_slice(&hi.to_le_bytes());
        }
        mem[YMM_OUT_OFF as usize..YMM_OUT_OFF as usize + 32 * active.len()].fill(0);

        let code = assemble(&instrs).expect("validated RIP-relative instructions encode");
        Generated {
            case: Case {
                code,
                code_base: CODE_BASE,
                gpr,
                rflags,
                xmm,
                mxcsr,
                mem_base: MEM_BASE,
                mem,
            },
            instrs,
            protected,
            fixed_head,
            fixed_tail,
        }
    }

    /// Standard initial register & sandbox memory setup shared by extended sets.
    fn init_state(
        &mut self,
        base: (Register, u64),
        index: (Register, u64),
    ) -> ([u64; 16], u64, [u128; 16], u32, Vec<u8>) {
        let mut gpr = [0u64; 16];
        for g in gpr.iter_mut() {
            *g = self.value64();
        }
        gpr[4] = RSP0;
        gpr[base.0.number()] = base.1;
        gpr[index.0.number()] = index.1;
        let mut xmm = [0u128; 16];
        for x in xmm.iter_mut() {
            *x = self.xmm_value();
        }
        let status = flags::CF | flags::PF | flags::AF | flags::ZF | flags::SF | flags::OF;
        let rflags = (self.rng.next_u64() & status) | 2;
        let mxcsr = if self.rng.random_bool(0.6) {
            0x1f80
        } else {
            0x1f80
                | (self.rng.random_range(0..4u32) << 13)
                | (self.rng.random_range(0..2u32) << 15)
                | (self.rng.random_range(0..2u32) << 6)
        };
        let mut mem = vec![0u8; MEM_LEN];
        self.rng.fill_bytes(&mut mem);
        for chunk in mem[..DATA_LEN as usize].as_chunks_mut::<16>().0 {
            if self.rng.random_bool(0.4) {
                *chunk = self.xmm_value().to_le_bytes();
            }
        }
        (gpr, rflags, xmm, mxcsr, mem)
    }
}

/// Also include INTERESTING64 usage check (avoid unused warning if needed).
#[allow(dead_code)]
fn _keep_imports() -> usize {
    INTERESTING64.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_sets_are_deterministic_and_valid() {
        for set in ["avx", "avx2", "fma", "bmi", "x87-64", "riprel"] {
            let mut g1 = Generator::with_set(11, set).unwrap();
            let mut g2 = Generator::with_set(11, set).unwrap();
            for i in 0..40 {
                g1.reseed(11, i);
                g2.reseed(11, i);
                let c1 = g1.case();
                let c2 = g2.case();
                assert_eq!(c1.case, c2.case, "determinism failed for {set} #{i}");
                let info = flags::analyze(&c1.case.code, c1.case.code_base);
                assert!(
                    !info.reads_undefined,
                    "undefined flag read in {set} #{i}: {}",
                    crate::generate::disasm(&c1.instrs)
                );
            }
        }
    }

    #[test]
    fn extended_sets_cover_expected_families() {
        let avx = vex_templates(AVX_MNEMS);
        for m in [
            Mnemonic::Vaddps,
            Mnemonic::Vaddpd,
            Mnemonic::Vshufps,
            Mnemonic::Vblendvps,
            Mnemonic::Vperm2f128,
            Mnemonic::Vcvtph2ps,
            Mnemonic::Vcvtps2ph,
            Mnemonic::Vzeroupper,
        ] {
            assert!(avx.iter().any(|c| c.mnemonic() == m), "avx missing {m:?}");
        }
        let avx2 = vex_templates(AVX2_MNEMS);
        for m in [
            Mnemonic::Vpaddd,
            Mnemonic::Vpsllvd,
            Mnemonic::Vpsrlvq,
            Mnemonic::Vpermd,
            Mnemonic::Vpermq,
            Mnemonic::Vpbroadcastd,
            Mnemonic::Vpmaskmovd,
            Mnemonic::Vptest,
        ] {
            assert!(avx2.iter().any(|c| c.mnemonic() == m), "avx2 missing {m:?}");
        }
        let fma = vex_templates(FMA_MNEMS);
        assert!(
            fma.len() >= 96,
            "expected >= 96 FMA templates, got {}",
            fma.len()
        );
        let bmi = vex_templates(BMI_VEX_MNEMS);
        for m in [
            Mnemonic::Andn,
            Mnemonic::Bextr,
            Mnemonic::Blsi,
            Mnemonic::Blsmsk,
            Mnemonic::Blsr,
            Mnemonic::Bzhi,
            Mnemonic::Mulx,
            Mnemonic::Pdep,
            Mnemonic::Pext,
            Mnemonic::Rorx,
            Mnemonic::Sarx,
            Mnemonic::Shlx,
            Mnemonic::Shrx,
        ] {
            assert!(bmi.iter().any(|c| c.mnemonic() == m), "bmi missing {m:?}");
        }
        // Verify riprel emits actual RIP-relative memory operands.
        let mut g = Generator::with_set(3, "riprel").unwrap();
        let rip_ops: usize = (0..100)
            .map(|i| {
                g.reseed(3, i);
                let c = g.case();
                c.instrs
                    .iter()
                    .filter(|ins| ins.is_ip_rel_memory_operand())
                    .count()
            })
            .sum();
        assert!(rip_ops > 500, "too few RIP-relative ops: {rip_ops}");
        // Verify x87-64 emits fild/fistp m64 and fnstenv.
        let mut gx = Generator::with_set(3, "x87-64").unwrap();
        let mut saw_fild64 = false;
        let mut saw_fistp64 = false;
        let mut saw_fnstenv = false;
        for i in 0..100 {
            gx.reseed(3, i);
            let c = gx.case();
            for ins in &c.instrs {
                if ins.code() == Code::Fild_m64int {
                    saw_fild64 = true;
                }
                if ins.code() == Code::Fistp_m64int {
                    saw_fistp64 = true;
                }
                if ins.code() == Code::Fnstenv_m28byte {
                    saw_fnstenv = true;
                }
            }
        }
        assert!(saw_fild64 && saw_fistp64 && saw_fnstenv);
    }
}
