//! Random straight-line x86-64 sequences over a whitelist of mnemonics.
//!
//! Every legacy-encoded 64-bit `iced_x86::Code` whose mnemonic is whitelisted
//! becomes a template; operands are filled from its `OpCodeOperandKind`s.
//! Invariants every generated case keeps:
//! - two reserved GPRs (`base`, `index`) and RSP are never written, except
//!   RSP by push/pop; explicit memory operands are `[base + index*s + disp]`
//!   inside the data half of the sandbox;
//! - push/pop stay within ±0x700 bytes of the initial RSP (middle of the stack half);
//! - no instruction reads a flag that is undefined on any path to it;
//! - branches are forward Jcc/JMP (skipping up to 3 instructions), one
//!   counted loop (`mov ctr, n; body; dec ctr; jnz body`, no push/pop in it)
//!   or one call (`call L; jmp M; L: body; ret; M:`, see [`calls_well_formed`]);
//!   they keep a relative target ([`BR_TAG`]) so the reducer can delete freely;
//! - 5 % of explicit memory operands hit an unmapped page ([`FAULT_PAGE`]) and
//!   10 % of 16-byte ones are misaligned (legacy SSE then raises #GP).

use armor_oracle::{CODE_BASE, Case, FaultKind, MEM_BASE, flags};
use iced_x86::{
    Code, CpuidFeature, Encoder, EncodingKind, Instruction, InstructionInfoFactory, MemoryOperand,
    Mnemonic, OpAccess, OpCodeOperandKind as K, Register,
};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Sandbox layout: [0, 0x1000) data, [0x1000, 0x2000) stack.
pub const MEM_LEN: usize = 0x2000;
pub(crate) const DATA_LEN: u64 = 0x1000;
pub(crate) const RSP0: u64 = MEM_BASE + 0x1800;
/// Offset of a page no executor maps (16 KiB past the sandbox: macOS hosts
/// map 16 KiB pages, so the next 4 KiB page would still be mapped there).
pub const FAULT_PAGE: u64 = 0x4000;
/// Tag in `near_branch64` of a generated branch; the low 32 bits hold the
/// target as a signed instruction offset from the next instruction.
pub const BR_TAG: u64 = 0xb0b0_0000_0000_0000;

/// The relative target of a generated branch.
fn rel_of(i: &Instruction) -> Option<i64> {
    (i.op_count() == 1
        && i.op0_kind() == iced_x86::OpKind::NearBranch64
        && i.near_branch64() & 0xffff_0000_0000_0000 == BR_TAG)
        .then(|| i.near_branch64() as u32 as i32 as i64)
}

/// A generated branch to `rel` instructions after the next one.
pub(crate) fn branch(code: Code, rel: i64) -> Instruction {
    Instruction::with_branch(code, BR_TAG | (rel as i32 as u32 as u64)).expect("rel32 branch")
}

fn is_loop(m: Mnemonic) -> bool {
    matches!(
        m,
        Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne | Mnemonic::Jrcxz
    )
}

/// The instructions with real targets at [`CODE_BASE`] (rel32 branches, and
/// rel8 LOOP/LOOPE/LOOPNE/JRCXZ).
pub fn resolve(instrs: &[Instruction]) -> Option<Vec<Instruction>> {
    let mut enc = Encoder::new(64);
    let mut addr = Vec::with_capacity(instrs.len() + 1);
    let mut ip = CODE_BASE;
    for i in instrs {
        addr.push(ip);
        ip += match rel_of(i) {
            Some(_) if matches!(i.mnemonic(), Mnemonic::Jmp | Mnemonic::Call) => 5,
            Some(_) if is_loop(i.mnemonic()) => 2,
            Some(_) => 6,
            None => enc.encode(i, ip).ok()? as u64,
        };
    }
    addr.push(ip);
    let n = instrs.len() as i64;
    Some(
        instrs
            .iter()
            .enumerate()
            .map(|(k, i)| {
                let mut i = *i;
                if let Some(r) = rel_of(&i) {
                    i.set_near_branch64(addr[(k as i64 + 1 + r).clamp(0, n) as usize]);
                }
                i
            })
            .collect(),
    )
}
const STACK_SLACK: i64 = 0x700;

const WHITELIST: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        // integer ALU and moves
        Add, Adc, Sub, Sbb, And, Or, Xor, Cmp, Test, Inc, Dec, Neg, Not, Mov, Movzx, Movsx, Movsxd,
        Xchg, Xadd, Cmpxchg, Bswap, Cbw, Cwde, Cdqe, Cwd, Cdq, Cqo, Lea, // flags
        Clc, Stc, Cmc, Lahf, Sahf, // shifts and rotates
        Shl, Shr, Sar, Rol, Ror, Rcl, Rcr, Shld, Shrd, // mul/div
        Mul, Imul, Div, Idiv, // cmov / setcc
        Cmovo, Cmovno, Cmovb, Cmovae, Cmove, Cmovne, Cmovbe, Cmova, Cmovs, Cmovns, Cmovp, Cmovnp,
        Cmovl, Cmovge, Cmovle, Cmovg, Seto, Setno, Setb, Setae, Sete, Setne, Setbe, Seta, Sets,
        Setns, Setp, Setnp, Setl, Setge, Setle, Setg, // bit tests
        Bt, Bts, Btr, Btc, // stack
        Push, Pop, // SSE/SSE2 moves
        Movd, Movq, Movss, Movsd, Movaps, Movapd, Movups, Movupd, Movdqa, Movdqu, Movhlps, Movlhps,
        Movlps, Movhps, Movlpd, Movhpd, // SSE/SSE2 float arithmetic
        Addss, Addsd, Addps, Addpd, Subss, Subsd, Subps, Subpd, Mulss, Mulsd, Mulps, Mulpd, Divss,
        Divsd, Divps, Divpd, Minss, Minsd, Minps, Minpd, Maxss, Maxsd, Maxps, Maxpd, Sqrtss,
        Sqrtsd, Sqrtps, Sqrtpd, Cmpss, Cmpsd, Cmpps, Cmppd, Comiss, Comisd, Ucomiss, Ucomisd,
        Andps, Andpd, Andnps, Andnpd, Orps, Orpd, Xorps, Xorpd, // conversions
        Cvtsi2ss, Cvtsi2sd, Cvtss2si, Cvtsd2si, Cvttss2si, Cvttsd2si, Cvtss2sd, Cvtsd2ss, Cvtps2pd,
        Cvtpd2ps, Cvtdq2ps, Cvtps2dq, Cvttps2dq, Cvtdq2pd, Cvtpd2dq, Cvttpd2dq, // shuffles
        Unpcklps, Unpcklpd, Unpckhps, Unpckhpd, Shufps, Shufpd, Pshufd, Pshuflw, Pshufhw,
        Punpcklbw, Punpcklwd, Punpckldq, Punpcklqdq, Punpckhbw, Punpckhwd, Punpckhdq, Punpckhqdq,
        Packsswb, Packssdw, Packuswb, // SSE2 integer
        Paddb, Paddw, Paddd, Paddq, Psubb, Psubw, Psubd, Psubq, Paddsb, Paddsw, Paddusb, Paddusw,
        Psubsb, Psubsw, Psubusb, Psubusw, Pmullw, Pmulhw, Pmulhuw, Pmuludq, Pmaddwd, Pand, Pandn,
        Por, Pxor, Pcmpeqb, Pcmpeqw, Pcmpeqd, Pcmpgtb, Pcmpgtw, Pcmpgtd, Psllw, Pslld, Psllq,
        Psrlw, Psrld, Psrlq, Psraw, Psrad, Pslldq, Psrldq, Pavgb, Pavgw, Pmaxsw, Pmaxub, Pminsw,
        Pminub, Psadbw, Pmovmskb, Movmskps, Movmskpd, Pextrw, Pinsrw,
    ]
};

/// SSE3/SSSE3/SSE4 integer and lane ops (`--set sse4` adds SSE_INT).
const SSE4: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Pshufb, Phaddw, Phaddd, Phsubw, Phsubd, Pmuldq, Pmulld, Pmaddubsw, Pminsb, Pminsd, Pminuw,
        Pminud, Pmaxsb, Pmaxsd, Pmaxuw, Pmaxud, Pcmpeqq, Pcmpgtq, Packusdw, Pextrb, Pextrw, Pextrd,
        Pextrq, Extractps, Pinsrb, Pinsrw, Pinsrd, Pinsrq, Insertps, Blendps, Blendpd, Pblendw,
        Blendvps, Blendvpd, Pblendvb, Pmovsxbw, Pmovsxbd, Pmovsxbq, Pmovsxwd, Pmovsxwq, Pmovsxdq,
        Pmovzxbw, Pmovzxbd, Pmovzxbq, Pmovzxwd, Pmovzxwq, Pmovzxdq, Palignr, Movddup, Movshdup,
        Movsldup, Lddqu, Movntdqa, Ptest,
    ]
};

/// Traps, hints and non-temporal stores (`--set sys` adds INT and SSE_INT).
const SYS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Int3,
        Int,
        Pause,
        Prefetchnta,
        Prefetcht0,
        Prefetcht1,
        Prefetcht2,
        Prefetchw,
        Nop,
        Movntps,
        Movntpd,
        Movntdq,
        Movnti,
    ]
};

/// Bit scans, counts and MOVBE (`--set bits` adds INT).
/// Template sets added after the Phase 1 whitelist.
const EXTRA: &[&[Mnemonic]] = &[
    BITS,
    SYS,
    SSE4,
    &[Mnemonic::Cld, Mnemonic::Std, Mnemonic::Cmpxchg16b],
    RCP,
    ROUND,
    PCMPSTR,
];

/// SSE4.2 string compares (`--set sse42` adds SSE_INT).
const PCMPSTR: &[Mnemonic] = &[
    Mnemonic::Pcmpistri,
    Mnemonic::Pcmpestri,
    Mnemonic::Pcmpistrm,
    Mnemonic::Pcmpestrm,
];

/// SSE4.1 ROUND* and SSE3 ADDSUB/HADD/HSUB (`--set round` adds the float sets).
const ROUND: &[Mnemonic] = &[
    Mnemonic::Dpps,
    Mnemonic::Dppd,
    Mnemonic::Roundps,
    Mnemonic::Roundpd,
    Mnemonic::Roundss,
    Mnemonic::Roundsd,
    Mnemonic::Addsubps,
    Mnemonic::Addsubpd,
    Mnemonic::Haddps,
    Mnemonic::Haddpd,
    Mnemonic::Hsubps,
    Mnemonic::Hsubpd,
];

/// Approximate reciprocals (`--set rcp` adds SSE_INT). Hardware tables
/// differ by vendor; Armor and QEMU compute them exactly, so every such case
/// runs on the QEMU tie-breaker (`errata::needs_tie`).
const RCP: &[Mnemonic] = &[
    Mnemonic::Rcpps,
    Mnemonic::Rcpss,
    Mnemonic::Rsqrtps,
    Mnemonic::Rsqrtss,
];

const BITS: &[Mnemonic] = {
    use Mnemonic::*;
    &[Bsf, Bsr, Tzcnt, Lzcnt, Popcnt, Movbe]
};

/// The integer part of [`WHITELIST`] (`--set int`).
pub(crate) const INT: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Add, Adc, Sub, Sbb, And, Or, Xor, Cmp, Test, Inc, Dec, Neg, Not, Mov, Movzx, Movsx, Movsxd,
        Xchg, Xadd, Cmpxchg, Bswap, Cbw, Cwde, Cdqe, Cwd, Cdq, Cqo, Lea, Clc, Stc, Cmc, Lahf, Sahf,
        Shl, Shr, Sar, Rol, Ror, Rcl, Rcr, Shld, Shrd, Mul, Imul, Div, Idiv, Cmovo, Cmovno, Cmovb,
        Cmovae, Cmove, Cmovne, Cmovbe, Cmova, Cmovs, Cmovns, Cmovp, Cmovnp, Cmovl, Cmovge, Cmovle,
        Cmovg, Seto, Setno, Setb, Setae, Sete, Setne, Setbe, Seta, Sets, Setns, Setp, Setnp, Setl,
        Setge, Setle, Setg, Bt, Bts, Btr, Btc, Push, Pop,
    ]
};

/// Integer instructions outside the Phase 1 core (`--set core` leaves them out).
const NOT_CORE: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Mul, Imul, Div, Idiv, Bt, Bts, Btr, Btc, Rcl, Rcr, Shld, Shrd, Xadd, Cmpxchg,
    ]
};

/// SSE float instructions (they read or write MXCSR state).
const FLOAT: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Addss, Addsd, Addps, Addpd, Subss, Subsd, Subps, Subpd, Mulss, Mulsd, Mulps, Mulpd, Divss,
        Divsd, Divps, Divpd, Minss, Minsd, Minps, Minpd, Maxss, Maxsd, Maxps, Maxpd, Sqrtss,
        Sqrtsd, Sqrtps, Sqrtpd, Cmpss, Cmpsd, Cmpps, Cmppd, Comiss, Comisd, Ucomiss, Ucomisd,
        Cvtsi2ss, Cvtsi2sd, Cvtss2si, Cvtsd2si, Cvttss2si, Cvttsd2si, Cvtss2sd, Cvtsd2ss, Cvtps2pd,
        Cvtpd2ps, Cvtdq2ps, Cvtps2dq, Cvttps2dq, Cvtdq2pd, Cvtpd2dq, Cvttpd2dq,
    ]
};

/// Mnemonics that take a LOCK prefix with a memory destination. NEG is
/// left out (Armor has no CAS loop yet); BT* only with an immediate offset.
pub(crate) const LOCKABLE: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Add, Adc, And, Btc, Btr, Bts, Cmpxchg, Cmpxchg16b, Dec, Inc, Not, Or, Sbb, Sub, Xor, Xadd,
        Xchg,
    ]
};

/// SSE2 moves and integer/bitwise ops (`--set sse-int` adds them to `int`).
const SSE_INT: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Movd, Movq, Movss, Movsd, Movaps, Movapd, Movups, Movupd, Movdqa, Movdqu, Andps, Andpd,
        Andnps, Andnpd, Orps, Orpd, Xorps, Xorpd, Pand, Pandn, Por, Pxor, Paddb, Paddw, Paddd,
        Paddq, Psubb, Psubw, Psubd, Psubq,
    ]
};

/// Scalar SSE float (`--set float-scalar` adds SSE_INT and flag readers).
const FLOAT_SCALAR: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Addss, Addsd, Subss, Subsd, Mulss, Mulsd, Divss, Divsd, Minss, Minsd, Maxss, Maxsd, Sqrtss,
        Sqrtsd, Cmpss, Cmpsd, Comiss, Comisd, Ucomiss, Ucomisd, Cvtsi2ss, Cvtsi2sd, Cvtss2si,
        Cvtsd2si, Cvttss2si, Cvttsd2si, Cvtss2sd, Cvtsd2ss,
    ]
};

/// Packed SSE/SSE2 float (`--set float-packed` adds SSE_INT).
const FLOAT_PACKED: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Addps, Addpd, Subps, Subpd, Mulps, Mulpd, Divps, Divpd, Minps, Minpd, Maxps, Maxpd, Sqrtps,
        Sqrtpd, Cmpps, Cmppd, Cvtps2pd, Cvtpd2ps, Cvtdq2ps, Cvtps2dq, Cvttps2dq, Cvtdq2pd,
        Cvtpd2dq, Cvttpd2dq,
    ]
};

/// SSE2 integer, shuffles, shifts, masks and half moves (`--set sse2-int`
/// adds SSE_INT).
const SSE2_INT: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Paddsb, Paddsw, Paddusb, Paddusw, Psubsb, Psubsw, Psubusb, Psubusw, Pmullw, Pmulhw,
        Pmulhuw, Pmuludq, Pmaddwd, Pcmpeqb, Pcmpeqw, Pcmpeqd, Pcmpgtb, Pcmpgtw, Pcmpgtd, Psllw,
        Pslld, Psllq, Psrlw, Psrld, Psrlq, Psraw, Psrad, Pslldq, Psrldq, Pavgb, Pavgw, Pmaxsw,
        Pmaxub, Pminsw, Pminub, Psadbw, Pmovmskb, Movmskps, Movmskpd, Unpcklps, Unpcklpd, Unpckhps,
        Unpckhpd, Shufps, Shufpd, Pshufd, Pshuflw, Pshufhw, Punpcklbw, Punpcklwd, Punpckldq,
        Punpcklqdq, Punpckhbw, Punpckhwd, Punpckhdq, Punpckhqdq, Packsswb, Packssdw, Packuswb,
        Movhlps, Movlhps, Movlps, Movhps, Movlpd, Movhpd,
    ]
};

/// Integer instructions that read the flags a float compare sets.
pub(crate) const FLAG_READERS: &[Mnemonic] = {
    use Mnemonic::*;
    &[
        Adc, Sbb, Lahf, Cmovo, Cmovno, Cmovb, Cmovae, Cmove, Cmovne, Cmovbe, Cmova, Cmovs, Cmovns,
        Cmovp, Cmovnp, Cmovl, Cmovge, Cmovle, Cmovg, Seto, Setno, Setb, Setae, Sete, Setne, Setbe,
        Seta, Sets, Setns, Setp, Setnp, Setl, Setge, Setle, Setg, Mov,
    ]
};

/// Is `m` in the named template set?
fn in_set(set: &str, m: Mnemonic) -> Option<bool> {
    Some(match set {
        "all" => true,
        "int" => INT.contains(&m),
        "sse-int" => INT.contains(&m) || SSE_INT.contains(&m),
        "float-scalar" => {
            FLOAT_SCALAR.contains(&m) || SSE_INT.contains(&m) || FLAG_READERS.contains(&m)
        }
        "float-packed" => FLOAT_PACKED.contains(&m) || SSE_INT.contains(&m),
        "sse2-int" => SSE2_INT.contains(&m) || SSE_INT.contains(&m),
        "core" => INT.contains(&m) && !NOT_CORE.contains(&m),
        "bits" => BITS.contains(&m) || INT.contains(&m),
        "sys" => SYS.contains(&m) || INT.contains(&m) || SSE_INT.contains(&m),
        "sse4" => SSE4.contains(&m) || SSE_INT.contains(&m),
        // LDMXCSR/STMXCSR come from `Generator::mxcsr_op`.
        "mxcsr" => {
            FLOAT_SCALAR.contains(&m)
                || FLOAT_PACKED.contains(&m)
                || SSE_INT.contains(&m)
                || FLAG_READERS.contains(&m)
        }
        "round" => ROUND.contains(&m) || FLOAT_PACKED.contains(&m) || SSE_INT.contains(&m),
        "sse42" => PCMPSTR.contains(&m) || SSE_INT.contains(&m),
        "loop" => INT.contains(&m) && !NOT_CORE.contains(&m),
        "rcp" => RCP.contains(&m) || SSE_INT.contains(&m),
        "cx16" => (INT.contains(&m) && !NOT_CORE.contains(&m)) || m == Mnemonic::Cmpxchg16b,
        // PUSHFQ/POPFQ come from `Generator::pushf_op`.
        "pushf" => {
            (INT.contains(&m) && !NOT_CORE.contains(&m))
                || matches!(m, Mnemonic::Cld | Mnemonic::Std)
        }
        // String instructions come from `Generator::string_op`.
        "string" => {
            (INT.contains(&m) && !NOT_CORE.contains(&m))
                || matches!(m, Mnemonic::Cld | Mnemonic::Std)
        }
        _ => return None,
    })
}

const CPUID_OK: &[CpuidFeature] = &[
    CpuidFeature::INTEL8086,
    CpuidFeature::INTEL186,
    CpuidFeature::INTEL286,
    CpuidFeature::INTEL386,
    CpuidFeature::INTEL486,
    CpuidFeature::X64,
    CpuidFeature::CMOV,
    CpuidFeature::SSE,
    CpuidFeature::SSE2,
    CpuidFeature::BMI1,
    CpuidFeature::LZCNT,
    CpuidFeature::POPCNT,
    CpuidFeature::MOVBE,
    CpuidFeature::PAUSE,
    CpuidFeature::PREFETCHW,
    CpuidFeature::MULTIBYTENOP,
    CpuidFeature::SSE3,
    CpuidFeature::SSSE3,
    CpuidFeature::SSE4_1,
    CpuidFeature::SSE4_2,
    CpuidFeature::CMPXCHG16B,
];

fn kind_ok(k: K) -> bool {
    matches!(
        k,
        K::r8_or_mem
            | K::r16_or_mem
            | K::r32_or_mem
            | K::r64_or_mem
            | K::xmm_or_mem
            | K::mem
            | K::r8_reg
            | K::r8_opcode
            | K::r16_reg
            | K::r16_rm
            | K::r16_opcode
            | K::r32_reg
            | K::r32_rm
            | K::r32_opcode
            | K::r64_reg
            | K::r64_rm
            | K::r64_opcode
            | K::xmm_reg
            | K::xmm_rm
            | K::al
            | K::cl
            | K::ax
            | K::eax
            | K::rax
            | K::imm8
            | K::imm8_const_1
            | K::imm8sex16
            | K::imm8sex32
            | K::imm8sex64
            | K::imm16
            | K::imm32
            | K::imm32sex64
            | K::imm64
    )
}

/// All usable templates.
pub fn templates() -> Vec<Code> {
    Code::values()
        .filter(|&c| {
            let op = c.op_code();
            op.is_instruction()
                && op.mode64()
                && op.encoding() == EncodingKind::Legacy
                && (WHITELIST.contains(&op.mnemonic()) || EXTRA.iter().any(|s| s.contains(&op.mnemonic())))
                && !op.can_use_rep_prefix()
                && c.cpuid_features().iter().all(|f| CPUID_OK.contains(f))
                && op.op_kinds().iter().all(|&k| kind_ok(k))
                // Undocumented aliases (TEST F6/F7 /1): real CPUs accept them,
                // Unicorn doesn't, and no compiler emits them.
                && !format!("{c:?}").ends_with("r1")
                // 0F 0D /2../7 are reserved (Rosetta raises #UD or dies).
                && (op.mnemonic() != Mnemonic::Prefetchw || c == Code::Prefetchw_m8)
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Op {
    R(Register),
    M(MemoryOperand),
    I32(i32),
    U32(u32),
    U64(u64),
}

pub(crate) fn build(code: Code, ops: &[Op]) -> Option<Instruction> {
    use Op::*;
    let r = match *ops {
        [] => Ok(Instruction::with(code)),
        [R(a)] => Instruction::with1(code, a),
        [M(a)] => Instruction::with1(code, a),
        [I32(a)] => Instruction::with1(code, a),
        [U32(a)] => Instruction::with1(code, a),
        [R(a), R(b)] => Instruction::with2(code, a, b),
        [R(a), M(b)] => Instruction::with2(code, a, b),
        [R(a), I32(b)] => Instruction::with2(code, a, b),
        [R(a), U32(b)] => Instruction::with2(code, a, b),
        [R(a), U64(b)] => Instruction::with2(code, a, b),
        [M(a), R(b)] => Instruction::with2(code, a, b),
        [M(a), I32(b)] => Instruction::with2(code, a, b),
        [M(a), U32(b)] => Instruction::with2(code, a, b),
        [R(a), R(b), R(c)] => Instruction::with3(code, a, b, c),
        [R(a), R(b), M(c)] => Instruction::with3(code, a, b, c),
        [R(a), M(b), R(c)] => Instruction::with3(code, a, b, c),
        [R(a), R(b), U32(c)] => Instruction::with3(code, a, b, c),
        [R(a), R(b), I32(c)] => Instruction::with3(code, a, b, c),
        [R(a), M(b), U32(c)] => Instruction::with3(code, a, b, c),
        [R(a), M(b), I32(c)] => Instruction::with3(code, a, b, c),
        [M(a), R(b), R(c)] => Instruction::with3(code, a, b, c),
        [M(a), R(b), U32(c)] => Instruction::with3(code, a, b, c),
        _ => return None,
    };
    r.ok()
}

/// A generated case plus the instruction list it was assembled from.
#[derive(Clone, Debug)]
pub struct Generated {
    pub case: Case,
    pub instrs: Vec<Instruction>,
    /// The reserved base and index registers.
    pub protected: [Register; 2],
    /// Fixed prologue instructions the reducer must keep intact (e.g., YMM load / `fninit`).
    pub fixed_head: usize,
    /// Fixed epilogue instructions the reducer must keep intact (e.g., YMM store / `vzeroupper`).
    pub fixed_tail: usize,
}

/// Encode `instrs` back to back at [`CODE_BASE`].
pub fn assemble(instrs: &[Instruction]) -> Option<Vec<u8>> {
    let mut enc = Encoder::new(64);
    let mut ip = CODE_BASE;
    for i in resolve(instrs)? {
        let n = enc.encode(&i, ip).ok()?;
        ip += n as u64;
    }
    Some(enc.take_buffer())
}

pub fn disasm(instrs: &[Instruction]) -> String {
    use iced_x86::{Formatter, IntelFormatter};
    let mut f = IntelFormatter::new();
    let mut out = String::new();
    for i in &resolve(instrs).unwrap_or_else(|| instrs.to_vec()) {
        if !out.is_empty() {
            out.push_str("; ");
        }
        f.format(i, &mut out);
    }
    out
}

/// Checks the invariants on an instruction list; used by the generator and
/// by the reducer (removing instructions can break them).
pub fn valid(instrs: &[Instruction], protected: &[Register]) -> bool {
    let Some(code) = assemble(instrs) else {
        return false;
    };
    if !calls_well_formed(instrs) || flags::analyze(&code, CODE_BASE).reads_undefined {
        return false;
    }
    let mut f = InstructionInfoFactory::new();
    let mut sp: i64 = 0;
    for i in instrs {
        let info = f.info(i);
        let stack_op = matches!(
            i.mnemonic(),
            Mnemonic::Push
                | Mnemonic::Pop
                | Mnemonic::Call
                | Mnemonic::Ret
                | Mnemonic::Pushfq
                | Mnemonic::Popfq
        );
        for r in info.used_registers() {
            let w = matches!(
                r.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            );
            let full = r.register().full_register();
            if w && (protected.contains(&full) || (full == Register::RSP && !stack_op)) {
                return false;
            }
        }
        sp += i.stack_pointer_increment() as i64;
        if sp.abs() > STACK_SLACK {
            return false;
        }
    }
    true
}

/// Every `ret` pops the address its own `call` pushed. A generated call is
/// `call L; jmp M; L: body; ret; M:` with a body free of stack ops and
/// branches, and no other branch lands in the body or on the `ret`. What the
/// reducer or a fault variant leaves of it is fine (a call without its `ret`
/// is a push and a jump) unless a `ret` loses its call.
fn calls_well_formed(instrs: &[Instruction]) -> bool {
    let n = instrs.len();
    let target =
        |k: usize| rel_of(&instrs[k]).map(|r| (k as i64 + 1 + r).clamp(0, n as i64) as usize);
    // owner[t] = the call whose body (or `ret`) holds instruction t.
    let mut owner = vec![None; n + 1];
    for r in (0..n).filter(|&r| instrs[r].mnemonic() == Mnemonic::Ret) {
        let mut k = r;
        let call = loop {
            if k < 2 {
                return false;
            }
            k -= 1;
            let i = &instrs[k];
            if i.mnemonic() == Mnemonic::Jmp {
                let c = k - 1;
                let ok = instrs[c].mnemonic() == Mnemonic::Call
                    && target(c) == Some(k + 1)
                    && target(k) == Some(r + 1);
                if !ok {
                    return false;
                }
                break c;
            }
            if i.stack_pointer_increment() != 0 || i.flow_control() != iced_x86::FlowControl::Next {
                return false;
            }
        };
        for o in &mut owner[call + 2..=r] {
            *o = Some(call);
        }
    }
    (0..n).all(|k| match target(k) {
        Some(t) => owner[t].is_none_or(|c| c == k),
        None => true,
    })
}

/// Sandbox offsets the fault variants use, above the push/pop range: a
/// zero qword (#DE divisor) and a misaligned 16-byte slot (#GP).
const ZERO_SLOT: u64 = 0x1f00;
const MISALIGNED_SLOT: u64 = 0x1f08;
/// Pinned LDMXCSR words: above `DATA_LEN` and above the stack slack
/// (`[0x1100, 0x1f00]`), so earlier random stores and push/pop can never
/// overwrite them.
const MXCSR_SLOTS: usize = 0x1f20;

/// One instruction that always faults, of kind `k` (0..13), and its class:
/// #PF on [`FAULT_PAGE`] (load, store, RMW, LOCK XADD, XCHG, CMP, PUSH m,
/// POP m, SSE load and store, INC), #DE (DIV by a zero qword) or #GP
/// (misaligned MOVDQA). `at(off)` addresses sandbox offset `off` through the
/// base register.
fn fault_instr(k: u64, at: &dyn Fn(u64) -> MemoryOperand) -> Option<(Instruction, FaultKind)> {
    use Code as C;
    let r = [Register::RAX, Register::RCX, Register::RDX][(k % 3) as usize];
    let pf = at(FAULT_PAGE + 8 * (k % 4));
    let (i, kind) = match k % 13 {
        0 => (
            Instruction::with2(C::Mov_r64_rm64, r, pf),
            FaultKind::Access,
        ),
        1 => (
            Instruction::with2(C::Mov_rm64_r64, pf, r),
            FaultKind::Access,
        ),
        2 => (
            Instruction::with2(C::Add_rm64_r64, pf, r),
            FaultKind::Access,
        ),
        3 => (
            Instruction::with2(C::Xadd_rm64_r64, pf, r).map(|mut i| {
                i.set_has_lock_prefix(true);
                i
            }),
            FaultKind::Access,
        ),
        4 => (
            Instruction::with2(C::Xchg_rm64_r64, pf, r),
            FaultKind::Access,
        ),
        5 => (
            Instruction::with2(C::Cmp_rm64_r64, pf, r),
            FaultKind::Access,
        ),
        6 => (Instruction::with1(C::Push_rm64, pf), FaultKind::Access),
        7 => (Instruction::with1(C::Pop_rm64, pf), FaultKind::Access),
        8 => (
            Instruction::with2(C::Movups_xmm_xmmm128, Register::XMM3, pf),
            FaultKind::Access,
        ),
        9 => (
            Instruction::with2(C::Movups_xmmm128_xmm, pf, Register::XMM5),
            FaultKind::Access,
        ),
        10 => (Instruction::with1(C::Inc_rm32, pf), FaultKind::Access),
        11 => (
            Instruction::with1(C::Div_rm64, at(ZERO_SLOT)),
            FaultKind::Divide,
        ),
        _ => (
            Instruction::with2(C::Movdqa_xmm_xmmm128, Register::XMM1, at(MISALIGNED_SLOT)),
            FaultKind::Access,
        ),
    };
    Some((i.ok()?, kind))
}

/// A `--fault-at-each` case: `full` runs `prefix` and then an instruction
/// that faults with `kind` at `rip`. The exact state there is the state the
/// reference reaches running `prefix` alone.
pub struct FaultVariant {
    pub full: Generated,
    pub prefix: Case,
    pub kind: FaultKind,
    pub rip: u64,
}

/// `--fault-at-each`: for every instruction boundary of `g` whose prefix
/// stands alone (no branch past it), a [`FaultVariant`] ending in a faulting
/// instruction of a kind rotating with `salt`.
pub fn fault_variants(g: &Generated, salt: u64) -> Vec<FaultVariant> {
    let base = g.protected[0];
    let bv = g.case.gpr[base.number()];
    let at = |off: u64| MemoryOperand::with_base_displ(base, (MEM_BASE + off) as i64 - bv as i64);
    let mut out = Vec::new();
    for j in 0..=g.instrs.len() {
        let k = (salt.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 7).wrapping_add(j as u64);
        let Some((f, kind)) = fault_instr(k % 13, &at) else {
            continue;
        };
        // Branches past the prefix's end land on the faulting instruction
        // (the prefix alone clamps them to its end: the same path).
        let pre: Vec<Instruction> = g.instrs[..j]
            .iter()
            .enumerate()
            .map(|(k, i)| match rel_of(i) {
                Some(r) if k as i64 + 1 + r > j as i64 => {
                    let mut i = *i;
                    i.set_near_branch64(BR_TAG | (j as i64 - k as i64 - 1) as u32 as u64);
                    i
                }
                _ => *i,
            })
            .collect();
        let pre = &pre[..];
        let mut instrs = pre.to_vec();
        instrs.push(f);
        if !valid(pre, &g.protected) || !valid(&instrs, &g.protected) {
            continue;
        }
        let (Some(code), Some(pcode)) = (assemble(&instrs), assemble(pre)) else {
            continue;
        };
        let mut case = g.case.clone();
        case.mem[ZERO_SLOT as usize..ZERO_SLOT as usize + 8].fill(0);
        let prefix = Case {
            code: pcode,
            ..case.clone()
        };
        case.code = code;
        out.push(FaultVariant {
            rip: CODE_BASE + prefix.code.len() as u64,
            prefix,
            kind,
            full: Generated {
                case,
                instrs,
                protected: g.protected,
                fixed_head: 0,
                fixed_tail: 0,
            },
        });
    }
    out
}

pub struct Generator {
    pub(crate) rng: ChaCha8Rng,
    pub(crate) templates: Vec<Code>,
    pub(crate) secondary_templates: Vec<Code>,
    pub max_len: usize,
    pub(crate) gpr8: Vec<Register>,
    pub(crate) gpr16: Vec<Register>,
    pub(crate) gpr32: Vec<Register>,
    pub(crate) gpr64: Vec<Register>,
    xmm: Vec<Register>,
    /// Mix in string-instruction snippets (`--set string`).
    strings: bool,
    /// Mix in LDMXCSR/STMXCSR snippets (`--set mxcsr`).
    mxcsr: bool,
    /// Mix in CMPXCHG16B snippets that succeed (`--set cx16`).
    cx16: bool,
    pushf: bool,
    /// Half the forward branches are LOOP/LOOPE/LOOPNE/JRCXZ (`--set loop`).
    loops: bool,
    /// Extended 64-bit generator mode (`avx`, `avx2`, `fma`, `bmi`, `x87-64`, `riprel`).
    pub(crate) ext: crate::generate_ext::ExtMode,
    /// Sandbox words set after the random fill: (offset, value).
    pub(crate) pinned: Vec<(usize, u32)>,
}

pub(crate) const INTERESTING64: &[u64] = &[
    0,
    1,
    2,
    0x7f,
    0x80,
    0xff,
    0x7fff,
    0x8000,
    0xffff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    u64::MAX,
    u64::MAX - 1,
];

pub(crate) const F32S: &[u32] = &[
    0x0000_0000,
    0x8000_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffc0_0000,
    0x7fa0_0000,
    0x0000_0001,
    0x807f_ffff,
    0x0080_0000,
    0x7f7f_ffff,
    0x4f00_0000,
    0xcf00_0000,
    0x3f00_0000,
    0x4b00_0000,
];
pub(crate) const F64S: &[u64] = &[
    0,
    0x8000_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0xfff8_0000_0000_0000,
    0x7ff4_0000_0000_0000,
    1,
    0x800f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0x43e0_0000_0000_0000,
    0xc3e0_0000_0000_0000,
    0x41e0_0000_0000_0000,
    0x3fe0_0000_0000_0000,
];

impl Generator {
    /// A generator over the templates of `set` (`all`, `int`, `core`, `avx`, `avx2`, `fma`, `bmi`, `x87-64`, `riprel`, ...).
    pub fn with_set(seed: u64, set: &str) -> Result<Self, String> {
        if let Some(ext) = crate::generate_ext::ExtMode::from_set(set) {
            let mut g = Self::new(seed);
            g.ext = ext;
            let (primary, secondary) = crate::generate_ext::ext_templates(ext, &g.templates);
            g.templates = primary;
            g.secondary_templates = secondary;
            return Ok(g);
        }
        in_set(set, Mnemonic::Add).ok_or_else(|| {
            format!("unknown set {set:?} (all, int, core, sse-int, float-scalar, float-packed, sse2-int, bits, sys, sse4, string, mxcsr, cx16, rcp, round, sse42, loop, pushf, avx, avx2, fma, bmi, x87-64, riprel)")
        })?;
        let mut g = Self::new(seed);
        g.strings = set == "string";
        g.mxcsr = set == "mxcsr";
        g.cx16 = set == "cx16";
        g.pushf = set == "pushf";
        g.loops = set == "loop";
        g.templates
            .retain(|c| in_set(set, c.mnemonic()).unwrap_or(false));
        Ok(g)
    }

    pub fn new(seed: u64) -> Self {
        let regs = |size: usize| -> Vec<Register> {
            Register::values()
                .filter(|r| r.is_gpr() && r.size() == size)
                .collect()
        };
        Generator {
            rng: ChaCha8Rng::seed_from_u64(seed),
            templates: templates(),
            secondary_templates: Vec::new(),
            max_len: 12,
            gpr8: regs(1),
            gpr16: regs(2),
            gpr32: regs(4),
            gpr64: regs(8),
            xmm: Register::values()
                .filter(|r| r.is_xmm() && r.number() < 16)
                .collect(),
            strings: false,
            mxcsr: false,
            cx16: false,
            pushf: false,
            loops: false,
            ext: crate::generate_ext::ExtMode::None,
            pinned: Vec::new(),
        }
    }

    pub(crate) fn value64(&mut self) -> u64 {
        match self.rng.random_range(0..10) {
            0..=2 => INTERESTING64[self.rng.random_range(0..INTERESTING64.len())],
            3 => self.rng.random_range(0..64),
            4 => (self.rng.random::<i8>() as i64) as u64,
            _ => self.rng.random(),
        }
    }

    pub(crate) fn xmm_value(&mut self) -> u128 {
        let mut v = 0u128;
        match self.rng.random_range(0..4) {
            0 => {
                for l in 0..4 {
                    let x = if self.rng.random_bool(0.6) {
                        F32S[self.rng.random_range(0..F32S.len())]
                    } else {
                        f32::to_bits(self.rng.random_range(-1.0e6f32..1.0e6))
                    };
                    v |= (x as u128) << (32 * l);
                }
            }
            1 => {
                for l in 0..2 {
                    let x = if self.rng.random_bool(0.6) {
                        F64S[self.rng.random_range(0..F64S.len())]
                    } else {
                        f64::to_bits(self.rng.random_range(-1.0e12f64..1.0e12))
                    };
                    v |= (x as u128) << (64 * l);
                }
            }
            _ => v = self.rng.random(),
        }
        v
    }

    pub(crate) fn pick(&mut self, v: &[Register], protected: &[Register]) -> Register {
        loop {
            let r = v[self.rng.random_range(0..v.len())];
            let full = r.full_register();
            if !protected.contains(&full) && full != Register::RSP {
                return r;
            }
        }
    }

    fn mem(&mut self, size: usize, base: (Register, u64), index: (Register, u64)) -> MemoryOperand {
        let size = size.max(1) as u64;
        let mut off = self.rng.random_range(0..=DATA_LEN - size);
        if size >= 16 {
            if self.rng.random_bool(0.9) {
                off &= !15;
            }
        } else if self.rng.random_bool(0.7) {
            off &= !(size - 1);
        }
        if self.rng.random_bool(0.05) {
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

    pub(crate) fn imm8(&mut self, shift: bool) -> u32 {
        if shift && self.rng.random_bool(0.8) {
            self.rng.random_range(0..66)
        } else {
            self.rng.random_range(0..256)
        }
    }

    /// Try to make one instruction from a random template.
    fn one(&mut self, base: (Register, u64), index: (Register, u64)) -> Option<Instruction> {
        let code = self.templates[self.rng.random_range(0..self.templates.len())];
        let op = code.op_code();
        // String cases keep RCX/RSI/RDI for the string ops (`string_op`).
        let protected: &[Register] = if self.strings {
            &[base.0, index.0, Register::RCX, Register::RSI, Register::RDI]
        } else {
            &[base.0, index.0]
        };
        let mnem = op.mnemonic();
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
        );
        let bt_reg_offset = matches!(
            mnem,
            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
        ) && op.op_kinds().get(1).is_some_and(|k| !matches!(k, K::imm8));
        let msize = op.memory_size().size();
        let lock = LOCKABLE.contains(&mnem) && self.rng.random_bool(0.3);
        let mut ops = Vec::new();
        for (n, &k) in op.op_kinds().iter().enumerate() {
            // Multi-byte NOPs only in the memory form compilers emit (Rosetta
            // raises #UD on `0F 1F` with a register operand; the SDM allows it).
            let use_mem = (lock && n == 0) || mnem == Mnemonic::Nop || self.rng.random_bool(0.35);
            let mut mk_mem = |sz: usize| {
                if bt_reg_offset {
                    self.mem_bt_reg(sz, base, index)
                } else {
                    self.mem(sz, base, index)
                }
            };
            let o = match k {
                K::r8_or_mem if use_mem => Op::M(mk_mem(msize)),
                K::r16_or_mem if use_mem => Op::M(mk_mem(msize)),
                K::r32_or_mem if use_mem => Op::M(mk_mem(msize)),
                K::r64_or_mem if use_mem => Op::M(mk_mem(msize)),
                K::xmm_or_mem if use_mem => Op::M(mk_mem(msize)),
                K::mem => Op::M(mk_mem(msize)),
                K::r8_or_mem | K::r8_reg | K::r8_opcode => {
                    Op::R(self.pick(&self.gpr8.clone(), protected))
                }
                K::r16_or_mem | K::r16_reg | K::r16_rm | K::r16_opcode => {
                    Op::R(self.pick(&self.gpr16.clone(), protected))
                }
                K::r32_or_mem | K::r32_reg | K::r32_rm | K::r32_opcode => {
                    Op::R(self.pick(&self.gpr32.clone(), protected))
                }
                K::r64_or_mem | K::r64_reg | K::r64_rm | K::r64_opcode => {
                    Op::R(self.pick(&self.gpr64.clone(), protected))
                }
                K::xmm_or_mem | K::xmm_reg | K::xmm_rm => Op::R(self.pick(&self.xmm.clone(), &[])),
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
            };
            ops.push(o);
        }
        // CMPPS/PD/SS/SD: imm8[7:3] are reserved for the legacy encoding.
        if matches!(
            mnem,
            Mnemonic::Cmpps | Mnemonic::Cmppd | Mnemonic::Cmpss | Mnemonic::Cmpsd
        ) {
            match ops.last_mut() {
                Some(Op::U32(c)) => *c &= 7,
                _ => return None,
            }
        }
        // 16-bit SHLD/SHRD with count > 16 leave the destination undefined (SDM).
        if matches!(mnem, Mnemonic::Shld | Mnemonic::Shrd) && op.operand_size() == 16 {
            match ops.last_mut() {
                Some(Op::U32(c)) => *c &= 15,
                _ => return None,
            }
        }
        // INT n: macOS gives 4, 5 and 0x80–0x83 user gates (Rosetta: 5 traps,
        // 0x7f is #UD); everywhere else, and on Windows, they are #GP.
        if mnem == Mnemonic::Int && matches!(ops.last(), Some(Op::U32(4 | 5 | 0x7f | 0x80..=0x83)))
        {
            return None;
        }
        let mut i = build(code, &ops)?;
        if lock && matches!(ops.first(), Some(Op::M(_))) {
            i.set_has_lock_prefix(true);
        }
        Some(i)
    }

    /// `mov rax, [m]; mov rdx, [m+8]; [lock] cmpxchg16b [m]`: a compare
    /// that succeeds unless something in between changed the memory.
    /// PUSHFQ alone, PUSHFQ + flip random flag bits in the image + POPFQ, or
    /// POPFQ of a random pushed immediate (writable bits). Never
    /// TF (single-step is not raised yet), AC (Rosetta raises #AC, Armor
    /// doesn't) or NT (Rosetta drops it; the SDM and QEMU keep it): unit tests
    /// cover those.
    fn pushf_op(&mut self) -> Option<Vec<Instruction>> {
        const NOT: u32 = 1 << 8 | 1 << 14 | 1 << 18;
        // CF PF AF ZF SF DF OF ID
        const FLIP: [u32; 8] = [1, 4, 0x10, 0x40, 0x80, 0x400, 0x800, 0x20_0000];
        let pushf = Instruction::with(Code::Pushfq);
        let popf = Instruction::with(Code::Popfq);
        Some(match self.rng.random_range(0..3) {
            0 => vec![pushf],
            1 => {
                let mut x = 0u32;
                for b in FLIP {
                    if self.rng.random_bool(0.4) {
                        x |= b;
                    }
                }
                let top = MemoryOperand::with_base(Register::RSP);
                vec![
                    pushf,
                    Instruction::with2(Code::Xor_rm64_imm32, top, x as i32).ok()?,
                    popf,
                ]
            }
            _ => {
                // Only bits CPL 3 may write: Rosetta's harness dies on IOPL,
                // VIF and reserved bits (POPFQ ignores them; unit-tested).
                const WRITABLE: u32 = 0x20_0cd5;
                let v = self.rng.random::<u32>() & WRITABLE & !NOT;
                vec![Instruction::with1(Code::Pushq_imm32, v as i32).ok()?, popf]
            }
        })
    }

    fn cx16_op(&mut self, base: (Register, u64)) -> Option<Vec<Instruction>> {
        let mut off = self.rng.random_range(0..=DATA_LEN - 16);
        if self.rng.random_bool(0.9) {
            off &= !15;
        }
        let m = |d: u64| {
            MemoryOperand::with_base_displ(base.0, (MEM_BASE + off + d) as i64 - base.1 as i64)
        };
        let mut c = Instruction::with1(Code::Cmpxchg16b_m128, m(0)).ok()?;
        c.set_has_lock_prefix(self.rng.random_bool(0.7));
        Some(vec![
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, m(0)).ok()?,
            Instruction::with2(Code::Mov_r64_rm64, Register::RDX, m(8)).ok()?,
            c,
        ])
    }

    /// STMXCSR, or `mov dword [m], imm` + LDMXCSR of a value with all
    /// exceptions masked and random RC/FTZ/DAZ/status. Each LDMXCSR gets its
    /// own slot in `[MXCSR_SLOTS, MEM_LEN)` (disjoint from `[0, DATA_LEN)` and
    /// stack slack) and is pinned in the sandbox, so neither earlier random
    /// stores nor a branch over the MOV can make LDMXCSR load reserved bits or
    /// unmasked exceptions (#XM is not translated yet, and Rosetta ignores
    /// reserved bits; `tests/machine.rs` covers Armor).
    fn mxcsr_op(&mut self, base: (Register, u64)) -> Option<Vec<Instruction>> {
        if self.rng.random_bool(0.3) {
            let off = 4 * self.rng.random_range(0..DATA_LEN / 4) as usize;
            let m = MemoryOperand::with_base_displ(
                base.0,
                (MEM_BASE + off as u64) as i64 - base.1 as i64,
            );
            return Some(vec![Instruction::with1(Code::Stmxcsr_m32, m).ok()?]);
        }
        let off = MXCSR_SLOTS + 4 * self.pinned.len();
        if off + 4 > MEM_LEN {
            return None;
        }
        let m =
            MemoryOperand::with_base_displ(base.0, (MEM_BASE + off as u64) as i64 - base.1 as i64);
        let v = 0x1f80
            | self.rng.random_range(0..4u32) << 13
            | self.rng.random_range(0..2u32) << 15
            | self.rng.random_range(0..2u32) << 6
            | self.rng.random_range(0..64u32);
        let ops = vec![
            Instruction::with2(Code::Mov_rm32_imm32, m, v).ok()?,
            Instruction::with1(Code::Ldmxcsr_m32, m).ok()?,
        ];
        self.pinned.push((off, v));
        Some(ops)
    }

    /// `lea rsi/rdi` into the sandbox, `mov ecx, n`, maybe STD, then one
    /// MOVS/STOS/LODS/CMPS/SCAS of a random width and REP form, maybe CLD.
    fn string_op(
        &mut self,
        base: (Register, u64),
        protected: &[Register],
    ) -> Option<Vec<Instruction>> {
        use iced_x86::RepPrefixKind as R;
        let e = self.rng.random_range(0..4usize);
        let size = 1u64 << e;
        let kind = self.rng.random_range(0..5);
        let rep = match kind {
            0 | 1 if self.rng.random_bool(0.8) => R::Repe,
            3 | 4 => [R::None, R::Repe, R::Repne][self.rng.random_range(0..3)],
            _ => R::None,
        };
        let (si, di) = (matches!(kind, 0 | 2 | 3), kind != 2);
        let needs = [
            (si, Register::RSI),
            (di, Register::RDI),
            (rep != R::None, Register::RCX),
        ];
        if needs.iter().any(|&(u, r)| u && protected.contains(&r)) {
            return None;
        }
        let down = self.rng.random_bool(0.3);
        // A compare that runs 0 times leaves earlier undefined flags undefined.
        let n: u64 = self
            .rng
            .random_range(if kind >= 3 && rep != R::None { 1 } else { 0 }..=12);
        let span = n.max(1) * size;
        let ptr = |g: &mut Self| {
            let mut off = if down {
                g.rng.random_range(span - size..=DATA_LEN - size)
            } else {
                g.rng.random_range(0..=DATA_LEN - span)
            };
            if g.rng.random_bool(0.7) {
                off &= !(size - 1);
            }
            if g.rng.random_bool(0.05) {
                off += FAULT_PAGE;
            }
            MemoryOperand::with_base_displ(base.0, (MEM_BASE + off) as i64 - base.1 as i64)
        };
        let mut v = Vec::new();
        if si {
            v.push(Instruction::with2(Code::Lea_r64_m, Register::RSI, ptr(self)).ok()?);
        }
        if di {
            v.push(Instruction::with2(Code::Lea_r64_m, Register::RDI, ptr(self)).ok()?);
        }
        if rep != R::None {
            v.push(Instruction::with2(Code::Mov_r32_imm32, Register::ECX, n as u32).ok()?);
        }
        if down {
            v.push(Instruction::with(Code::Std));
        }
        let ds = Register::None;
        let i = match (kind, e) {
            (0, 0) => Instruction::with_movsb(64, ds, rep),
            (0, 1) => Instruction::with_movsw(64, ds, rep),
            (0, 2) => Instruction::with_movsd(64, ds, rep),
            (0, _) => Instruction::with_movsq(64, ds, rep),
            (1, 0) => Instruction::with_stosb(64, rep),
            (1, 1) => Instruction::with_stosw(64, rep),
            (1, 2) => Instruction::with_stosd(64, rep),
            (1, _) => Instruction::with_stosq(64, rep),
            (2, 0) => Instruction::with_lodsb(64, ds, rep),
            (2, 1) => Instruction::with_lodsw(64, ds, rep),
            (2, 2) => Instruction::with_lodsd(64, ds, rep),
            (2, _) => Instruction::with_lodsq(64, ds, rep),
            (3, 0) => Instruction::with_cmpsb(64, ds, rep),
            (3, 1) => Instruction::with_cmpsw(64, ds, rep),
            (3, 2) => Instruction::with_cmpsd(64, ds, rep),
            (3, _) => Instruction::with_cmpsq(64, ds, rep),
            (_, 0) => Instruction::with_scasb(64, rep),
            (_, 1) => Instruction::with_scasw(64, rep),
            (_, 2) => Instruction::with_scasd(64, rep),
            (_, _) => Instruction::with_scasq(64, rep),
        };
        v.push(i.ok()?);
        if down && self.rng.random_bool(0.6) {
            v.push(Instruction::with(Code::Cld));
        }
        Some(v)
    }

    fn mem_bt_reg(
        &mut self,
        size: usize,
        base: (Register, u64),
        index: (Register, u64),
    ) -> MemoryOperand {
        let size = size.max(1) as u64;
        // Keep base in the middle of [0, DATA_LEN) so signed bit offsets in
        // [-2048, 2047] (+/-256 bytes) stay inside the data sandbox.
        let mut off = self.rng.random_range(0x200..=DATA_LEN - 0x200 - size);
        if self.rng.random_bool(0.7) {
            off &= !(size - 1);
        }
        if !self.pushf && self.rng.random_bool(0.05) {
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

    /// Pre-instruction loading a bounded signed bit offset for `BT* [mem], reg`
    /// so most cases exercise cross-word positive/negative indexing inside `[0, DATA_LEN)`.
    fn bt_mem_fixup(&mut self, i: &Instruction) -> Option<Instruction> {
        const INTERESTING: [i32; 22] = [
            0, 1, 15, 16, 31, 32, 63, 64, 65, 129, 511, -1, -15, -16, -17, -31, -32, -33, -64, -65,
            -129, -512,
        ];
        let r = i.op1_register();
        let bit_off = if self.rng.random_bool(0.6) {
            INTERESTING[self.rng.random_range(0..INTERESTING.len())]
        } else {
            self.rng.random_range(-2048..=2047)
        };
        match r.size() {
            2 => Instruction::with2(Code::Mov_r16_imm16, r, bit_off as i16 as u16 as u32).ok(),
            4 => Instruction::with2(Code::Mov_r32_imm32, r, bit_off as u32).ok(),
            8 => Instruction::with2(Code::Mov_rm64_imm32, r, bit_off).ok(),
            _ => None,
        }
    }

    /// Pre-instructions that make a DIV/IDIV not fault (most of the time).
    fn div_fixups(i: &Instruction) -> Option<Vec<Instruction>> {
        use iced_x86::OpKind;
        let size = match i.op0_kind() {
            OpKind::Register => {
                let full = i.op0_register().full_register();
                if full == Register::RAX || full == Register::RDX {
                    return None;
                }
                i.op0_register().size()
            }
            _ => i.memory_size().size(),
        };
        let or_code = match size {
            1 => Code::Or_rm8_imm8,
            2 => Code::Or_rm16_imm8,
            4 => Code::Or_rm32_imm8,
            _ => Code::Or_rm64_imm8,
        };
        let or1 = match i.op0_kind() {
            OpKind::Register => Instruction::with2(or_code, i.op0_register(), 1u32).ok()?,
            _ => {
                let m = MemoryOperand::with_base_index_scale_displ_size(
                    i.memory_base(),
                    i.memory_index(),
                    i.memory_index_scale(),
                    i.memory_displacement64() as i64,
                    1,
                );
                Instruction::with2(or_code, m, 1u32).ok()?
            }
        };
        let high = if i.mnemonic() == Mnemonic::Div {
            match size {
                1 => Instruction::with2(Code::Mov_r8_imm8, Register::AH, 0u32).ok()?,
                2 => Instruction::with2(Code::Xor_rm16_r16, Register::DX, Register::DX).ok()?,
                _ => Instruction::with2(Code::Xor_rm32_r32, Register::EDX, Register::EDX).ok()?,
            }
        } else {
            Instruction::with(match size {
                1 => Code::Cbw,
                2 => Code::Cwd,
                4 => Code::Cdq,
                _ => Code::Cqo,
            })
        };
        Some(vec![or1, high])
    }

    /// Insert one or two forward Jcc/JMP that skip 0–3 instructions.
    pub(crate) fn add_forward_branches(
        &mut self,
        instrs: &mut Vec<Instruction>,
        protected: &[Register],
    ) {
        const JCC: [Code; 16] = [
            Code::Jo_rel32_64,
            Code::Jno_rel32_64,
            Code::Jb_rel32_64,
            Code::Jae_rel32_64,
            Code::Je_rel32_64,
            Code::Jne_rel32_64,
            Code::Jbe_rel32_64,
            Code::Ja_rel32_64,
            Code::Js_rel32_64,
            Code::Jns_rel32_64,
            Code::Jp_rel32_64,
            Code::Jnp_rel32_64,
            Code::Jl_rel32_64,
            Code::Jge_rel32_64,
            Code::Jle_rel32_64,
            Code::Jg_rel32_64,
        ];
        for _ in 0..self.rng.random_range(1..=2) {
            for _ in 0..8 {
                const LOOPS: [Code; 4] = [
                    Code::Loop_rel8_64_RCX,
                    Code::Loope_rel8_64_RCX,
                    Code::Loopne_rel8_64_RCX,
                    Code::Jrcxz_rel8_64,
                ];
                let code = if self.loops && self.rng.random_bool(0.5) {
                    LOOPS[self.rng.random_range(0..4)]
                } else if self.rng.random_bool(0.15) {
                    Code::Jmp_rel32_64
                } else {
                    JCC[self.rng.random_range(0..16)]
                };
                let at = self.rng.random_range(0..=instrs.len());
                let mut trial = instrs.clone();
                trial.insert(at, branch(code, self.rng.random_range(0..=3)));
                if valid(&trial, protected) {
                    *instrs = trial;
                    break;
                }
            }
        }
    }

    /// Make up to 4 instructions a function called once:
    /// `call L; jmp M; L: body; ret; M:`.
    pub(crate) fn add_call(&mut self, instrs: &mut Vec<Instruction>, protected: &[Register]) {
        for _ in 0..8 {
            let a = self.rng.random_range(0..=instrs.len());
            let len = self.rng.random_range(0..=4.min(instrs.len() - a));
            let mut trial = instrs[..a].to_vec();
            trial.push(branch(Code::Call_rel32_64, 1));
            trial.push(branch(Code::Jmp_rel32_64, len as i64 + 1));
            trial.extend_from_slice(&instrs[a..a + len]);
            trial.push(Instruction::with(Code::Retnq));
            trial.extend_from_slice(&instrs[a + len..]);
            if valid(&trial, protected) {
                *instrs = trial;
                return;
            }
        }
    }

    /// Wrap up to 6 instructions in `mov ctr, n; body; dec ctr; jnz body`.
    pub(crate) fn add_loop(
        &mut self,
        instrs: &mut Vec<Instruction>,
        protected: &[Register],
        pool: &[Register],
    ) {
        if instrs.is_empty() {
            return;
        }
        let a = self.rng.random_range(0..instrs.len());
        let b = self.rng.random_range(a + 1..=instrs.len().min(a + 6));
        let ctr = loop {
            let r = pool[self.rng.random_range(0..pool.len())];
            if !protected.contains(&r) {
                break r;
            }
        };
        let mut f = InstructionInfoFactory::new();
        let ok = instrs[a..b].iter().all(|i| {
            !matches!(i.mnemonic(), Mnemonic::Push | Mnemonic::Pop)
                && f.info(i)
                    .used_registers()
                    .iter()
                    .all(|r| r.register().full_register() != ctr)
        });
        if !ok {
            return;
        }
        let ctr32 = Register::EAX + (ctr.number() as u32);
        let n = if self.loops {
            self.rng.random_range(1..=12u32)
        } else {
            self.rng.random_range(1..=5u32)
        };
        let mut trial = instrs[..a].to_vec();
        let latch_kind = self.rng.random_range(0..4u32);
        let (init, latch) = match latch_kind {
            0 => (n, Instruction::with1(Code::Dec_rm32, ctr32).expect("dec")),
            1 => {
                let k = 1u32 << self.rng.random_range(0..5u32);
                (
                    n.wrapping_mul(k),
                    Instruction::with2(Code::Sub_rm32_imm8, ctr32, k as i32).expect("sub"),
                )
            }
            2 => {
                let k = 1u32 << self.rng.random_range(0..5u32);
                (
                    n.wrapping_mul(k),
                    Instruction::with2(Code::Add_rm32_imm8, ctr32, -(k as i32)).expect("add -k"),
                )
            }
            _ => (
                0u32.wrapping_sub(n),
                Instruction::with1(Code::Inc_rm32, ctr32).expect("inc"),
            ),
        };
        trial.push(Instruction::with2(Code::Mov_r32_imm32, ctr32, init).expect("mov"));
        if self.loops && self.rng.random_bool(0.5) {
            // Force a region boundary before the loop header so the header starts Block(0)
            // and exercises in-region `CountedChunk` compilation.
            trial.push(branch(Code::Jmp_rel32_64, 0));
        }
        trial.extend_from_slice(&instrs[a..b]);
        trial.push(latch);
        trial.push(branch(Code::Jne_rel32_64, -((b - a) as i64 + 2)));
        trial.extend_from_slice(&instrs[b..]);
        if valid(&trial, protected) {
            *instrs = trial;
        }
    }

    /// Generate one case. Cases for the tie-breaker (errata.rs) contain
    /// nothing QEMU gets wrong: SSE float (no DE), BSWAP r16 (undefined; QEMU
    /// differs from Rosetta, Unicorn and Intel), BSF/BSR r32 (see below).
    pub fn case(&mut self) -> Generated {
        loop {
            let g = if self.ext != crate::generate_ext::ExtMode::None {
                self.case_ext(self.ext)
            } else {
                self.case_once()
            };
            // BSF/BSR r32 of 0: SDM-undefined; QEMU clears the upper half
            // (Intel), Rosetta and Armor keep all 64 bits (AMD).
            let unsafe_for_tie = |i: &Instruction| {
                FLOAT.contains(&i.mnemonic())
                    || ROUND.contains(&i.mnemonic())
                    || crate::generate_ext::is_vex_float(i.mnemonic())
                    || matches!(i.mnemonic(), Mnemonic::Fprem | Mnemonic::Fprem1)
                    || (i.mnemonic() == Mnemonic::Bswap && i.op0_register().size() == 2)
                    || (matches!(i.mnemonic(), Mnemonic::Bsf | Mnemonic::Bsr)
                        && i.op0_register().size() == 4)
            };
            if !(crate::errata::needs_tie(&g.case) && g.instrs.iter().any(unsafe_for_tie)) {
                return g;
            }
        }
    }

    fn case_once(&mut self) -> Generated {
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
        while instrs.len() < n && tries < n * 50 {
            tries += 1;
            if self.cx16 && self.rng.random_bool(0.2) {
                if let Some(s) = self.cx16_op(base) {
                    let mut trial = instrs.clone();
                    trial.extend(s.iter().copied());
                    if assemble(&s).is_some() && valid(&trial, &protected) {
                        instrs = trial;
                    }
                }
                continue;
            }
            if self.pushf && self.rng.random_bool(0.25) {
                if let Some(s) = self.pushf_op() {
                    let mut trial = instrs.clone();
                    trial.extend(s.iter().copied());
                    if assemble(&s).is_some() && valid(&trial, &protected) {
                        instrs = trial;
                    }
                }
                continue;
            }
            if self.mxcsr && self.rng.random_bool(0.2) {
                let pinned_len = self.pinned.len();
                if let Some(s) = self.mxcsr_op(base) {
                    let mut trial = instrs.clone();
                    trial.extend(s.iter().copied());
                    if assemble(&s).is_some() && valid(&trial, &protected) {
                        instrs = trial;
                    } else {
                        self.pinned.truncate(pinned_len);
                    }
                }
                continue;
            }
            if self.strings && self.rng.random_bool(0.3) {
                if let Some(s) = self.string_op(base, &protected) {
                    let mut trial = instrs.clone();
                    trial.extend(s.iter().copied());
                    if assemble(&s).is_some() && valid(&trial, &protected) {
                        instrs = trial;
                    }
                }
                continue;
            }
            let Some(i) = self.one(base, index) else {
                continue;
            };
            let mut add = Vec::new();
            if matches!(i.mnemonic(), Mnemonic::Div | Mnemonic::Idiv) && self.rng.random_bool(0.9) {
                match Self::div_fixups(&i) {
                    Some(f) => add.extend(f),
                    None => continue,
                }
            }
            if matches!(
                i.mnemonic(),
                Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
            ) && i.op0_kind() == iced_x86::OpKind::Memory
                && i.op1_kind() == iced_x86::OpKind::Register
            {
                // Always bound the bit offset so it cannot land in the 8–16 KiB
                // tail of a 16 KiB macOS page (unmapped on 4 KiB x86-64).
                // Fault cases still happen via `mem_bt_reg`'s `+ FAULT_PAGE`.
                match self.bt_mem_fixup(&i) {
                    Some(f) => add.push(f),
                    None => continue,
                }
            }
            add.push(i);
            let mut trial = instrs.clone();
            trial.extend(add.iter().copied());
            // CMPXCHG r32, r32: no reference is right (Rosetta reverses the
            // flags, QEMU skips the write-back on failure); a unit test covers it.
            if i.mnemonic() == Mnemonic::Cmpxchg
                && i.op0_kind() == iced_x86::OpKind::Register
                && i.op0_register().size() == 4
            {
                continue;
            }
            if assemble(&add).is_some() && valid(&trial, &protected) {
                instrs = trial;
            }
        }
        // PUSHFQ/POPFQ cases stay straight-line: a branch over a PUSH or a
        // second loop pass would make POPFQ load random stack bits (TF).
        // Likewise skip control-flow insertion when a `BT* [mem], reg` is
        // present so a branch cannot jump past its `bt_mem_fixup` clamp.
        let has_bt_mem_reg = instrs.iter().any(|i| {
            matches!(
                i.mnemonic(),
                Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
            ) && i.op0_kind() == iced_x86::OpKind::Memory
                && i.op1_kind() == iced_x86::OpKind::Register
        });
        match self.rng.random_range(0..20) {
            _ if self.pushf || has_bt_mem_reg => {}
            0..=5 => self.add_forward_branches(&mut instrs, &protected),
            6..=8 => self.add_loop(&mut instrs, &protected, &pool),
            9..=11 => self.add_call(&mut instrs, &protected),
            _ => {}
        }

        let mut gpr = [0u64; 16];
        for g in gpr.iter_mut() {
            *g = self.value64();
        }
        gpr[4] = RSP0;
        if self.strings {
            // A branch may skip a string op's setup: keep the walk in the sandbox.
            gpr[1] = self.rng.random_range(0..=16);
            gpr[6] = MEM_BASE + self.rng.random_range(0x400..0xc00);
            gpr[7] = MEM_BASE + self.rng.random_range(0x400..0xc00);
        }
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
            // all exceptions masked; random rounding, FTZ, DAZ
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
        for &(off, v) in &self.pinned {
            mem[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let code = assemble(&instrs).expect("validated instructions encode");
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

    /// Restart the stream so case `index` of `seed` is reproducible on its own.
    pub fn reseed(&mut self, seed: u64, index: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed ^ index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_valid() {
        let a: Vec<_> = (0..50)
            .map({
                let mut g = Generator::new(7);
                move |_| g.case().case
            })
            .collect();
        let mut g = Generator::new(7);
        for c in &a {
            assert_eq!(c, &g.case().case);
            let info = flags::analyze(&c.code, c.code_base);
            assert!(!info.reads_undefined);
        }
    }

    #[test]
    fn every_ret_keeps_its_call() {
        let add = Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::RCX).unwrap();
        let push = Instruction::with1(Code::Push_r64, Register::RAX).unwrap();
        let ret = Instruction::with(Code::Retnq);
        let call = branch(Code::Call_rel32_64, 1);
        let shape = |body: &[Instruction]| {
            let mut v = vec![call, branch(Code::Jmp_rel32_64, body.len() as i64 + 1)];
            v.extend_from_slice(body);
            v.push(ret);
            v
        };
        assert!(calls_well_formed(&shape(&[add, add])));
        assert!(calls_well_formed(&shape(&[])));
        // A call whose `ret` was cut off is a push and a jump.
        assert!(calls_well_formed(&shape(&[add])[..3]));
        // The reducer dropped the call, or the jump over the body: the `ret` would pop data.
        assert!(!calls_well_formed(&shape(&[add])[1..]));
        let mut v = shape(&[add]);
        v.remove(1);
        assert!(!calls_well_formed(&v));
        // The body moves RSP, or a branch from outside lands in it.
        assert!(!calls_well_formed(&shape(&[push])));
        let mut v = vec![branch(Code::Je_rel32_64, 2)];
        v.extend(shape(&[add]));
        assert!(!calls_well_formed(&v));
        // Generated cases contain calls and keep them well formed.
        let mut g = Generator::new(3);
        let n = (0..2000)
            .map(|_| g.case())
            .filter(|c| c.instrs.iter().any(|i| i.mnemonic() == Mnemonic::Ret))
            .inspect(|c| assert!(calls_well_formed(&c.instrs)))
            .count();
        assert!(n > 50, "{n} cases with a call");
    }

    #[test]
    fn ldmxcsr_pinned_words_cannot_be_overwritten() {
        let mut g = Generator::with_set(20261210, "mxcsr").unwrap();
        let mut seen = 0usize;
        for _ in 0..2000 {
            let c = g.case();
            let ea = |i: &Instruction| -> Option<u64> {
                let b = match i.memory_base() {
                    Register::None => 0,
                    r if r.is_gpr() && r.size() == 8 => c.case.gpr[r.number()],
                    _ => return None,
                };
                let x = match i.memory_index() {
                    Register::None => 0,
                    r if r.is_gpr() && r.size() == 8 => c.case.gpr[r.number()],
                    _ => return None,
                };
                Some(
                    b.wrapping_add(x.wrapping_mul(i.memory_index_scale() as u64))
                        .wrapping_add(i.memory_displacement64()),
                )
            };
            for i in &c.instrs {
                if i.mnemonic() == Mnemonic::Ldmxcsr {
                    seen += 1;
                    let off = (ea(i).unwrap() - MEM_BASE) as usize;
                    assert!(
                        (MXCSR_SLOTS..=MEM_LEN - 4).contains(&off),
                        "LDMXCSR offset {off:#x} outside pinned region"
                    );
                    let w = u32::from_le_bytes(c.case.mem[off..off + 4].try_into().unwrap());
                    assert_eq!(w & 0xffff_0000, 0, "reserved bits set: {w:#x}");
                    assert_eq!(w & 0x1f80, 0x1f80, "unmasked exceptions: {w:#x}");
                } else if (0..i.op_count()).any(|k| i.op_kind(k) == iced_x86::OpKind::Memory)
                    && i.code() != Code::Mov_rm32_imm32
                {
                    let addr = ea(i).unwrap();
                    let off = addr.wrapping_sub(MEM_BASE);
                    let size = i.memory_size().size().max(1) as u64;
                    assert!(
                        off >= FAULT_PAGE || off + size <= MXCSR_SLOTS as u64,
                        "mem op {i} at {off:#x}+{size} overlaps pinned LDMXCSR slots"
                    );
                }
            }
        }
        assert!(seen > 100, "too few LDMXCSR ops generated: {seen}");
    }

    #[test]
    fn has_templates_for_each_family() {
        let t = templates();
        for m in [
            Mnemonic::Adc,
            Mnemonic::Shld,
            Mnemonic::Cmovne,
            Mnemonic::Bts,
            Mnemonic::Push,
            Mnemonic::Addps,
            Mnemonic::Cvttsd2si,
            Mnemonic::Pshufd,
            Mnemonic::Pinsrw,
        ] {
            assert!(t.iter().any(|c| c.mnemonic() == m), "{m:?}");
        }
    }

    #[test]
    fn bt_mem_reg_always_has_bounded_fixup_without_branches() {
        let mut g = Generator::with_set(1, "all").unwrap();
        let mut seen = 0usize;
        for idx in 0..2000u64 {
            g.reseed(1, idx);
            let generated = g.case();
            let instrs = &generated.instrs;
            for (pos, i) in instrs.iter().enumerate() {
                if matches!(
                    i.mnemonic(),
                    Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
                ) && i.op0_kind() == iced_x86::OpKind::Memory
                    && i.op1_kind() == iced_x86::OpKind::Register
                {
                    seen += 1;
                    assert!(pos > 0, "bt_mem_reg at index 0 without fixup");
                    let prev = instrs[pos - 1];
                    assert_eq!(prev.mnemonic(), Mnemonic::Mov);
                    assert_eq!(prev.op0_register(), i.op1_register());
                    assert!(
                        !instrs.iter().any(|x| matches!(
                            x.flow_control(),
                            iced_x86::FlowControl::ConditionalBranch
                                | iced_x86::FlowControl::UnconditionalBranch
                                | iced_x86::FlowControl::IndirectBranch
                                | iced_x86::FlowControl::Call
                                | iced_x86::FlowControl::IndirectCall
                                | iced_x86::FlowControl::Return
                        )),
                        "bt_mem_reg case unexpectedly contained branch/call/ret: {instrs:?}"
                    );
                }
            }
        }
        assert!(seen > 0, "expected at least one bt_mem_reg case in 2000");
    }

    #[test]
    fn tie_breaker_cases_never_contain_round_float_ops() {
        let mut g = Generator::with_set(1, "all").unwrap();
        for idx in 0..5000u64 {
            g.reseed(1, idx);
            let generated = g.case();
            if crate::errata::needs_tie(&generated.case) {
                assert!(
                    !generated
                        .instrs
                        .iter()
                        .any(|i| ROUND.contains(&i.mnemonic())),
                    "tie-breaker case {idx} contained ROUND float op: {:?}",
                    generated.instrs
                );
            }
        }
    }
}
