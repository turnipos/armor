//! Region IR (docs/ir.md): SSA values in one flat arena, blocks with
//! parameters, lazy flags, and an ordering class on every guest memory access.
//!
//! Every instruction is a [`Value`] (its result; `Unit` when it has none).
//! Guest registers are read with [`Op::GetReg`] at region entry and written
//! back by listing their final values in each [`Term::Exit`].

pub mod verify;

use alloc::vec::Vec;
use core::fmt;

/// Value types. Narrow integers live in 64-bit host registers; bits above
/// their width are unspecified (lowering normalises where it matters).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    /// No result (stores, markers).
    Unit,
    /// Boolean (conditions).
    B1,
    I8,
    I16,
    I32,
    I64,
    /// x86 status flags, computed lazily from a producer.
    Flags,
    /// An XMM register's 128 bits.
    V128,
}

impl Ty {
    /// Width in bits for integer types.
    pub fn bits(self) -> u32 {
        match self {
            Ty::B1 => 1,
            Ty::I8 => 8,
            Ty::I16 => 16,
            Ty::I32 => 32,
            Ty::I64 => 64,
            Ty::V128 => 128,
            Ty::Unit | Ty::Flags => 0,
        }
    }

    pub fn is_int(self) -> bool {
        matches!(self, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
    }

    /// Integer type of `bytes` bytes.
    pub fn from_bytes(bytes: usize) -> Option<Ty> {
        match bytes {
            1 => Some(Ty::I8),
            2 => Some(Ty::I16),
            4 => Some(Ty::I32),
            8 => Some(Ty::I64),
            16 => Some(Ty::V128),
            _ => None,
        }
    }

    /// All-ones mask of the integer width.
    pub fn mask(self) -> u64 {
        match self.bits() {
            64 | 128 => u64::MAX,
            b => (1u64 << b) - 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Value(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block(pub u32);

/// A guest GPR in x86 encoding order (RAX = 0 … R15 = 15).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Gpr(pub u8);

impl Gpr {
    pub const RAX: Gpr = Gpr(0);
    pub const RCX: Gpr = Gpr(1);
    pub const RDX: Gpr = Gpr(2);
    pub const RBX: Gpr = Gpr(3);
    pub const RSP: Gpr = Gpr(4);
    pub const NAMES: [&'static str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
}

/// Memory ordering class (docs/ir.md § Memory). The frontend marks every
/// guest access `Tso`; only the `policy` pass may change it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordering {
    Plain,
    Acquire,
    Release,
    Tso,
    /// `Tso` through a plain access and a barrier (load: `ldur; dmb ishld`,
    /// store: `dmb ishst; stur`), for guest instructions whose access crossed
    /// 16 bytes, where `ldapur`/`stlur` fault (runtime spec §5.4).
    TsoSplit,
    /// `Tso` that must never take an alignment fault: `ldapur`/`stlur` when
    /// the access can't fault (LSE2: doesn't cross 16 bytes; else naturally
    /// aligned), else the `TsoSplit` form out of line. For scalar accesses in
    /// code no `.pdata` function covers (DRM and packer VMs), which may keep
    /// live data below RSP, where Wine would write a fault's exception frames
    /// (`policy::fault_free_unwindless`), and, with LSE2, for the scalar
    /// accesses of guest instructions that crossed 16 bytes once
    /// (`policy::split`): they pay the barrier only when they cross again.
    TsoChecked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    /// Count in `[0, 63]`; result is the low bits of the infinite-precision shift.
    Shl,
    Lshr,
    Ashr,
    /// Count taken modulo the width.
    Rotl,
    Rotr,
    Mul,
    /// High half of the 128-bit product (I64 only).
    Umulh,
    Smulh,
    /// Divisor must be non-zero and the quotient must fit (the frontend traps first).
    Udiv,
    Sdiv,
    Urem,
    Srem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    /// Byte swap (I32, I64).
    Bswap,
    /// Count leading zeros (I32, I64).
    Clz,
    /// Reverse the bits (I32, I64).
    Rbit,
    /// Population count (number of 1 bits; I32, I64).
    Popcnt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    Zext,
    Sext,
    Trunc,
}

/// An explicit memory barrier (MFENCE, LFENCE, SFENCE), or PAUSE's
/// spin-wait hint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fence {
    Full,
    Load,
    Store,
    /// PAUSE: `isb`, which stalls the fetch pipe for a few dozen cycles at low
    /// power (`yield` is a 1-cycle NOP on Cortex-X/Oryon). Not an ordering
    /// barrier; passes treat it as one, which only keeps spin loops re-reading.
    Spin,
}

/// Atomic read-modify-write (x86 `lock`, `xchg` with memory): the new memory
/// value is `old <op> v`; always sequentially consistent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmwOp {
    Add,
    /// `old & !v` (ARM LDCLR).
    Clr,
    Or,
    Xor,
    /// Store `v` (XCHG).
    Swap,
}

/// 128-bit vector operations (SSE2 integer and bitwise). Lanes are
/// `1 << esz` bytes; x86 operand order (`a` is the destination operand).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VOp {
    And,
    /// `!a & b` (PANDN, ANDNPS).
    AndNot,
    Or,
    Xor,
    Add(u8),
    Sub(u8),
    /// Saturating add/sub (PADDS*/PSUBS* signed, PADDUS*/PSUBUS* unsigned).
    AddSat {
        signed: bool,
        esz: u8,
    },
    SubSat {
        signed: bool,
        esz: u8,
    },
    /// All-ones lanes where equal / signed greater (PCMPEQ*, PCMPGT*).
    CmpEq(u8),
    CmpGt(u8),
    /// Low half of the products (PMULLW).
    MulLo(u8),
    /// High half of the 16-bit products (PMULHW, PMULHUW).
    MulHi {
        signed: bool,
    },
    /// Even 32-bit lanes multiplied to 64-bit products (PMULUDQ).
    MulUDq,
    /// Pairs of signed 16-bit products summed to 32 bits (PMADDWD).
    MAddWd,
    /// Sum of absolute byte differences per 64-bit half (PSADBW).
    SadBw,
    /// Unsigned rounding average (PAVGB, PAVGW).
    Avg(u8),
    Min {
        signed: bool,
        esz: u8,
    },
    Max {
        signed: bool,
        esz: u8,
    },
    /// Interleave the low/high halves: a0 b0 a1 b1 … (PUNPCKL*, UNPCKL*).
    UnpackLo(u8),
    UnpackHi(u8),
    /// Narrow `a` then `b` from `esz` lanes with signed (PACKSS*) or
    /// unsigned (PACKUSWB) saturation.
    PackSs(u8),
    PackUs(u8),
    /// Shift every lane by the unsigned count in `b`'s low 64 bits; counts
    /// past the lane width give 0 (or the sign for `Ashr`).
    Shift(VShift, u8),
    /// Bytes of `a` picked by `b` (PSHUFB): `b[i]` bit 7 gives 0, else
    /// `a[b[i] & 15]`.
    Shufb,
    /// Pairwise sums/differences of `a` then `b` (PHADD*, PHSUB*).
    HAdd(u8),
    HSub(u8),
    /// Saturating signed 16-bit horizontal add/sub (PHADDSW, PHSUBSW).
    HAddSw,
    HSubSw,
    /// Lane-wise absolute value of `a` (PABSB/W/D; `b` ignored).
    Abs(u8),
    /// Lane-wise negate/zero/keep `a` by sign of `b` (PSIGNB/W/D).
    Sign(u8),
    /// Signed 16-bit multiply-high-round-scale (PMULHRSW).
    MulHrsw,
    /// Even 32-bit lanes multiplied to signed 64-bit products (PMULDQ).
    MulSDq,
    /// Unsigned bytes of `a` times signed bytes of `b`, adjacent pairs
    /// summed with signed 16-bit saturation (PMADDUBSW).
    MAddUbsw,
    /// AVX2 per-lane variable shift (`vpsllvd`/`vq`/`vpsrlvd`/`vq`/`vpsravd`):
    /// each lane of `a` shifted by the unsigned count in the corresponding lane of `b`.
    ShiftVar(VShift, u8),
    /// AVX variable in-lane 32-bit permute (`vpermilps`): `a` permuted by `b[i] & 3`.
    PermilPs,
    /// AVX variable in-lane 64-bit permute (`vpermilpd`): `a` permuted by `(b[i] >> 1) & 1`.
    PermilPd,
    /// AES-NI single encryption round (`AESENC`/`VAESENC`):
    /// `MixColumns(ShiftRows(SubBytes(a))) XOR b`.
    AesEnc,
    /// AES-NI final encryption round (`AESENCLAST`/`VAESENCLAST`):
    /// `ShiftRows(SubBytes(a)) XOR b`.
    AesEncLast,
    /// AES-NI single decryption round (`AESDEC`/`VAESDEC`):
    /// `InvMixColumns(InvShiftRows(InvSubBytes(a))) XOR b`.
    AesDec,
    /// AES-NI final decryption round (`AESDECLAST`/`VAESDECLAST`):
    /// `InvShiftRows(InvSubBytes(a)) XOR b`.
    AesDecLast,
    /// AES-NI Inverse MixColumns (`AESIMC`/`VAESIMC`) of `a` (`b` ignored).
    AesImc,
    /// AES-NI Key Generation Assist (`AESKEYGENASSIST`/`VAESKEYGENASSIST`) of `a`
    /// with round constant `imm8` (`b` ignored).
    AesKeyGenAssist(u8),
    /// Carry-less 64×64→128-bit polynomial multiply (`PCLMULQDQ`/`VPCLMULQDQ`) of
    /// `a` and `b`; `sel` is `imm8 & 0x11` (bit 0 selects lane of `a`, bit 4 lane of `b`).
    Pclmul(u8),
    /// SHA-NI 4 rounds of SHA-1 (`SHA1RNDS4`): `func` is `imm8 & 3` (0..=3).
    Sha1Rnds4(u8),
    /// SHA-NI SHA-1 next state E (`SHA1NEXTE`): adds `ROL32(a[127:96], 30)` to `b[127:96]`.
    Sha1NextE,
    /// SHA-NI SHA-1 message schedule update 1 (`SHA1MSG1`).
    Sha1Msg1,
    /// SHA-NI SHA-1 message schedule update 2 (`SHA1MSG2`).
    Sha1Msg2,
    /// SHA-NI SHA-256 message schedule update 1 (`SHA256MSG1`).
    Sha256Msg1,
    /// SHA-NI SHA-256 message schedule update 2 (`SHA256MSG2`).
    Sha256Msg2,
}

/// Vector shift kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VShift {
    Shl,
    Lshr,
    Ashr,
}

/// Packed SSE2 conversions (`FCvtV`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CvtV {
    /// CVTDQ2PS.
    DqToPs,
    /// CVTPS2DQ / CVTTPS2DQ (`trunc`).
    PsToDq { trunc: bool },
    /// CVTDQ2PD (lanes 0–1).
    DqToPd,
    /// CVTPD2DQ / CVTTPD2DQ; upper 64 bits cleared.
    PdToDq { trunc: bool },
    /// CVTPS2PD (lanes 0–1).
    PsToPd,
    /// CVTPD2PS; upper 64 bits cleared.
    PdToPs,
    /// VCVTPH2PS low 4 f16 lanes -> 4 f32 lanes (DAZ/FTZ ignored).
    PhToPsLo,
    /// VCVTPH2PS high 4 f16 lanes -> 4 f32 lanes (DAZ/FTZ ignored).
    PhToPsHi,
}

/// FMA3 single-rounding fused multiply-add/sub operation on `(x, y, z)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmaOp {
    /// `+(x * y) + z`
    Madd,
    /// `+(x * y) - z`
    Msub,
    /// `-(x * y) + z`
    Nmadd,
    /// `-(x * y) - z`
    Nmsub,
    /// Odd lanes `+(x * y) + z`, even lanes `+(x * y) - z` (packed only).
    MaddSub,
    /// Odd lanes `+(x * y) - z`, even lanes `+(x * y) + z` (packed only).
    MsubAdd,
}

/// SSE floating-point arithmetic (x86 operand order: `a op b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FOp {
    Add,
    Sub,
    Mul,
    Div,
    /// x86 MIN/MAX: `b` when either is NaN or both are zero.
    Min,
    Max,
    /// Packed pairwise FP add (`faddp .4s/.2d`: `HADDPS`/`HADDPD`/`DPPS`/`DPPD`).
    Addp,
}

/// Which inputs a software DE (denormal operand) check looks at, and what
/// suppresses it. x86 priority: a NaN, an invalid operation or a divide by
/// zero beats DE (measured on Rosetta 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denorm {
    /// Both inputs; a NaN in the lane suppresses DE.
    Two,
    /// As `Two`, and a zero divisor (`b`) suppresses DE.
    Div,
    /// `a` only; only a positive denormal (a negative one is invalid).
    Sqrt,
    /// `a` only (float → float conversions).
    One,
}

/// Integer comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntCc {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// x86 condition codes, in encoding order (`cc` nibble of Jcc/SETcc/CMOVcc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cc {
    O,
    No,
    B,
    Ae,
    E,
    Ne,
    Be,
    A,
    S,
    Ns,
    P,
    Np,
    L,
    Ge,
    Le,
    G,
}

impl Cc {
    pub const ALL: [Cc; 16] = [
        Cc::O,
        Cc::No,
        Cc::B,
        Cc::Ae,
        Cc::E,
        Cc::Ne,
        Cc::Be,
        Cc::A,
        Cc::S,
        Cc::Ns,
        Cc::P,
        Cc::Np,
        Cc::L,
        Cc::Ge,
        Cc::Le,
        Cc::G,
    ];

    /// The negated condition.
    pub fn negate(self) -> Cc {
        Cc::ALL[(self as usize) ^ 1]
    }

    /// The condition without negation, and whether it was negated.
    pub fn positive(self) -> (Cc, bool) {
        if (self as usize) & 1 == 1 {
            (self.negate(), true)
        } else {
            (self, false)
        }
    }

    /// Flags the condition reads.
    pub fn reads(self) -> FlagSet {
        match self.positive().0 {
            Cc::O => FlagSet::OF,
            Cc::B => FlagSet::CF,
            Cc::E => FlagSet::ZF,
            Cc::Be => FlagSet(FlagSet::CF.0 | FlagSet::ZF.0),
            Cc::S => FlagSet::SF,
            Cc::P => FlagSet::PF,
            Cc::L => FlagSet(FlagSet::SF.0 | FlagSet::OF.0),
            _ => FlagSet(FlagSet::ZF.0 | FlagSet::SF.0 | FlagSet::OF.0), // Le
        }
    }
}

/// One x86 status flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flag {
    Cf,
    Pf,
    Af,
    Zf,
    Sf,
    Of,
}

impl Flag {
    pub const ALL: [Flag; 6] = [Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of];

    /// Bit position in RFLAGS.
    pub fn pos(self) -> u32 {
        match self {
            Flag::Cf => 0,
            Flag::Pf => 2,
            Flag::Af => 4,
            Flag::Zf => 6,
            Flag::Sf => 7,
            Flag::Of => 11,
        }
    }

    pub fn set(self) -> FlagSet {
        FlagSet(1 << (self as u8))
    }
}

/// A set of [`Flag`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlagSet(pub u8);

impl FlagSet {
    pub const CF: FlagSet = FlagSet(1);
    pub const PF: FlagSet = FlagSet(2);
    pub const AF: FlagSet = FlagSet(4);
    pub const ZF: FlagSet = FlagSet(8);
    pub const SF: FlagSet = FlagSet(16);
    pub const OF: FlagSet = FlagSet(32);
    pub const ALL: FlagSet = FlagSet(63);

    pub fn has(self, f: Flag) -> bool {
        self.0 & f.set().0 != 0
    }

    pub fn union(self, o: FlagSet) -> FlagSet {
        FlagSet(self.0 | o.0)
    }

    pub fn minus(self, o: FlagSet) -> FlagSet {
        FlagSet(self.0 & !o.0)
    }
}

/// How a [`Op::Flags`] value derives the flags from `(a, b, r)`; the width
/// is the type of `a`. Flags the SDM leaves undefined get any cheap value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlagOp {
    /// `r = a + b`.
    Add,
    /// `r = a + b + CF`.
    Adc,
    /// `r = a - b` (also CMP and NEG with `a = 0`).
    Sub,
    /// `r = a - b - CF`.
    Sbb,
    /// AND/OR/XOR/TEST: CF = OF = 0, rest from `r`.
    Logic,
    /// `r = a << b`, `b` in `1..=31` (or 63); CF = last bit out.
    Shl,
    Shr,
    Sar,
    /// Rotates define CF and OF only; `a = b = r` is the rotated value.
    Rol,
    Ror,
    /// SHRD: CF/SF/ZF/PF as for SHR of `a`; OF = MSB(r) ^ MSB(a).
    Shrd,
    /// `a` holds flags in RFLAGS bit layout (SAHF, CLC/STC/CMC, RCL/RCR, BT*).
    Raw,
    /// MUL/IMUL: CF = OF = (`a != 0`), `a` = "upper half is significant".
    Mul,
    /// (U)COMISS/SD: compare lane 0 of the V128 values `a` and `b` (`r` = `a`).
    /// ZF/PF/CF from the result (all set when unordered), OF/SF/AF cleared.
    /// `esz` 2 = f32, 3 = f64; `signal`: any NaN raises IE (COMIS), else
    /// only an SNaN (UCOMIS). Sets MXCSR status flags, so it is never removed.
    FCmp {
        esz: u8,
        signal: bool,
    },
    /// Cold-only quiet `(U)COMISS/SD` cloned by `defer_join_flags` into a join
    /// block solely for fault-recovery snapshots: `has_effect() == false`, never
    /// emitted on the hot path, and lowered on demand as quiet `fcmp`.
    FCmpCold {
        esz: u8,
    },
    /// PTEST/VPTEST: `a` and `b` are `V128` (`r` = `a`); `ZF = (a == 0)`,
    /// `CF = (b == 0)`, and `SF = OF = PF = AF = 0`.
    PTest,
}

/// A guest exit's reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapKind {
    /// #DE from division by zero.
    Divide,
    /// #DE from division quotient overflow (e.g. `INT_MIN / -1`).
    Overflow,
    InvalidOpcode,
    /// #GP from a user-mode fault (e.g. misaligned 16-byte SSE operand,
    /// reserved MXCSR bits, arbitrary `int N`).
    Protection,
    /// #GP from a ring-0 privileged instruction (`hlt`, `rdmsr`, `in`/`out`,
    /// `cli`/`sti`, `mov crN`/`drN`, etc.); Windows `STATUS_PRIVILEGED_INSTRUCTION`.
    Privileged,
    /// #BP (INT3); the trap's `pc` is the next instruction.
    Breakpoint,
    /// #XM: unmasked SSE/SSE2 floating-point exception.
    SimdFp,
    /// Internal runtime assist for x87 transcendentals / binary80 loads
    /// (`crate::x87::assist`); `pc` is `next_ip`.
    X87Assist,
    /// [`TrapKind::X87Assist`] from a side exit: the exit itself stores the
    /// argument-free assist op (`crate::x87::assist_op`), so the instruction's
    /// inline fast path keeps the region going and only the cold path traps.
    X87AssistOp(u16),
    /// [`crate::Mode::X86`] WoW64 syscall bop (`int 0x2e`); `pc` is `next_ip`.
    Wow64Syscall,
    /// [`crate::Mode::X86`] Wine unix call (`int 0x2f`); `pc` is `next_ip`.
    Wow64UnixCall,
    /// [`crate::Mode::X64`] `SYSCALL` (`0F 05`); `pc` is `next_ip`.
    Syscall,
    /// [`crate::Mode::X86`] Linux `int 0x80` (`CD 80`); `pc` is `next_ip`.
    LinuxInt80,
    /// [`crate::Mode::X86`] Linux `sysenter` (`0F 34`); `pc` is `next_ip`.
    LinuxSysenter,
    /// #DB from `INT1` (`F1`, ICEBP); `pc` is `next_ip`.
    SingleStep,
    /// Not an exception: back to the runtime at `pc` (`Reason::Exit`), never
    /// through a link. POPF that sets TF ends here so the runtime single-steps
    /// from the next instruction.
    Dispatch,
}

/// An x87 control/status/tag/FIP/MMX-mask field in [`crate::state::CpuState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X87Ctrl {
    Fcw,
    /// Full overwrite of `CpuState.x87_fsw` (`Ty::I16`).
    Fsw,
    /// Sticky-IE write of `CpuState.x87_fsw` (`Ty::I16`): preserves `FSW.IE`
    /// across mixed x87+SSE multi-block edges, lowers to a plain `strh` elsewhere.
    FswSticky,
    Ftw,
    /// Last x87 instruction pointer (`CpuState.x87_fip`, `Ty::I64`).
    Fip,
    /// Per-physical-slot MMX-written bitmask (`CpuState.x87_mmx_mask`, `Ty::I16`).
    MmxMask,
}

impl X87Ctrl {
    pub fn ty(self) -> Ty {
        match self {
            X87Ctrl::Fip => Ty::I64,
            X87Ctrl::Fcw | X87Ctrl::Fsw | X87Ctrl::FswSticky | X87Ctrl::Ftw | X87Ctrl::MmxMask => {
                Ty::I16
            }
        }
    }
}

/// Unary x87 floating-point operations (all operating on `I64` `f64` bit
/// patterns using `x87_fcw.RC`, without polluting `MXCSR`/`FPSR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X87UnOp {
    Abs,
    Neg,
    Sqrt,
    RndInt,
    F32ToF64,
    F64ToF32,
    I64ToF64,
    F64ToI32 { trunc: bool },
    F64ToI64 { trunc: bool },
}

/// A host value guest instructions read (RDTSC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostReg {
    /// The host's virtual counter.
    Counter,
    /// The counter's frequency in Hz.
    CounterFreq,
    /// FS and GS segment bases (`CpuState::seg_base`).
    FsBase,
    GsBase,
}

/// Kind of inline bounded repeated string loop (`REP MOVS*/STOS*/CMPSB/SCASB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepStringOp {
    Movs,
    Stos,
    Cmps { repne: bool },
    Scas { repne: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitKind {
    /// Continue at a known guest address. `backedge`: target ≤ branch pc,
    /// so the exit polls the fuel counter (timeouts, later suspend).
    Direct { target: u64, backedge: bool },
    /// Continue at a computed guest address (`jmp r/m`).
    Indirect(Value),
    /// Direct `CALL rel32`: push `{ret_pc | epoch, cont}` onto the return stack,
    /// `bl` the target, and continue at `ret_pc` on return (spec §3.4).
    CallDirect {
        target: u64,
        ret_pc: u64,
        ret: Value,
        backedge: bool,
    },
    /// Indirect `CALL r/m64`: push `{ret_pc | epoch, cont}` onto the return stack,
    /// dispatch `target` via L1/dispatcher, and continue at `ret_pc` on return.
    CallIndirect {
        target: Value,
        ret_pc: u64,
        ret: Value,
    },
    /// `RET` / `RET imm16`: probe the return stack for `target`, falling back
    /// to L1/dispatcher on mismatch or epoch change (spec §3.4).
    Ret(Value),
    /// Raise a guest exception at `pc` with the exit state.
    Trap { kind: TrapKind, pc: u64 },
    /// Inline bounded loop for `REP MOVS{b,w,d,q}` / `REP STOS{b,w,d,q}`:
    /// runs up to a bounded chunk of elements in ARM64 with exact `I3` fault
    /// state (`RSI`/`RDI`/`RCX` updated per element), then exits via a
    /// back-edge to `pc` (polling fuel) if `RCX != 0`, or to `next_ip` if 0.
    RepString {
        op: RepStringOp,
        ty: Ty,
        ord: Ordering,
        pc: u64,
        next_ip: u64,
        /// Lowered with `SP` lowered by `UNWINDLESS_SP_GAP` around accesses.
        gapped: bool,
    },
}

/// Guest state written back at an exit. `None` in `gpr`/`xmm`: the register
/// still holds its entry value in its home, so the region never reads it.
/// `None` in `flags`: flags are proven dead at this exit (overwritten before
/// any read or possible fault), so NZCV/PF/AF need not be materialised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitState {
    pub gpr: [Option<Value>; 16],
    pub xmm: [Option<Value>; 16],
    pub ymm_hi: [Option<Value>; 16],
    pub flags: Option<Value>,
    /// Subset of status flags live on this exit (`FlagSet::ALL` unless lookahead proved fewer).
    pub flags_live: FlagSet,
    /// [`Func::x87_top`] regions only: physical x87 slot `p` (`I64` `f64`
    /// bits) for its home `v(8 + p)`; `None` = still the entry value.
    pub x87: [Option<Value>; 8],
}

/// Dirty cached x87 state to flush inside a cold fault stub before trapping
/// on a memory access (I3 exactness for hoisted x87 stack/control updates).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct X87Snapshot {
    pub fsw: Option<Value>,
    pub ftw: Option<Value>,
    /// Dirty `(phys_idx: I64, bits: I64)` entries to write to `CpuState.x87_st`.
    pub st: Vec<(Value, Value)>,
    /// Dirty `CpuState.x87_fip` (`Ty::I64`) to write on this fault/exit.
    pub fip: Option<Value>,
    /// Dirty `CpuState.x87_mmx_mask` (`Ty::I16`) to write on this fault/exit.
    pub mmx_mask: Option<Value>,
}

impl X87Snapshot {
    pub fn for_each(&self, mut f: impl FnMut(Value)) {
        if let Some(v) = self.fsw {
            f(v);
        }
        if let Some(v) = self.ftw {
            f(v);
        }
        for &(idx, v) in &self.st {
            f(idx);
            f(v);
        }
        if let Some(v) = self.fip {
            f(v);
        }
        if let Some(v) = self.mmx_mask {
            f(v);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.fsw.is_none()
            && self.ftw.is_none()
            && self.st.is_empty()
            && self.fip.is_none()
            && self.mmx_mask.is_none()
    }
}

// One terminator per block; boxing the exit state would cost an allocation each.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Term {
    Br(Block, Vec<Value>),
    BrIf {
        cond: Value,
        then: Block,
        els: Block,
    },
    Exit {
        kind: ExitKind,
        state: ExitState,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Const(u64),
    /// Block parameter `index` of `block`.
    Param(Block, u32),
    /// Guest GPR at region entry (I64).
    GetReg(Gpr),
    /// Guest flags at region entry.
    GetFlags,
    /// Guest XMM register at region entry (V128).
    GetXmm(u8),
    /// [`Func::x87_top`] regions: physical x87 slot `p` (`I64` `f64` bits)
    /// at region entry, from its home `v(8 + p)`.
    GetX87Home(u8),
    /// Guest YMM high 128-bit half (`CpuState.ymm_hi[n]`) at region entry (V128).
    GetYmmHi(u8),
    /// Write guest YMM high 128-bit half (`CpuState.ymm_hi[n]`) directly (V128 -> Unit).
    SetYmmHi(u8, Value),
    /// Broadcast lane 0 (`1 << esz` bytes, `esz` 0–3) of `a` across all 128 bits.
    VBroadcast {
        esz: u8,
        a: Value,
    },
    /// Cross-lane 32-bit permute from `(lo, hi)` using 3-bit indices in `idx` (`vpermps`/`vpermd`).
    VPerm256D {
        lo: Value,
        hi: Value,
        idx: Value,
    },
    /// SHA-NI 2 rounds of SHA-256 (`SHA256RNDS2 dst, src, <xmm0>`): `dst` holds
    /// `[H, G, D, C]`, `src` holds `[F, E, B, A]`, `wk` (`xmm0`) holds `[WK0, WK1, _, _]`.
    VSha256Rnds2 {
        dst: Value,
        src: Value,
        wk: Value,
    },
    VBin(VOp, Value, Value),
    /// I32/I64 into lane 0, other bits zero.
    VFromInt(Value),
    /// The low 32/64 bits as an integer.
    VToInt(Value),
    /// Low 64 bits kept, high 64 cleared.
    VZext64(Value),
    /// `base` with lane 0 (`1 << esz` bytes) taken from `v`.
    VInsLow {
        base: Value,
        v: Value,
        esz: u8,
    },
    /// `base` with lane `di` taken from lane `si` of `v`.
    VLane {
        base: Value,
        v: Value,
        esz: u8,
        di: u8,
        si: u8,
    },
    /// 64-bit lane `lane` as an I64.
    VLaneToInt(Value, u8),
    /// Lane `lane` (`1 << esz` bytes) zero-extended to the result type
    /// (I32 for `esz` ≤ 2, I64 for 3).
    VGetLane {
        a: Value,
        esz: u8,
        lane: u8,
    },
    /// `base` with lane `lane` replaced by the low bits of the integer `v`.
    VSetLane {
        base: Value,
        v: Value,
        esz: u8,
        lane: u8,
    },
    /// The low lanes of `a` widened from `from` to `to` lane sizes (PMOVSX/ZX).
    VExtend {
        signed: bool,
        from: u8,
        to: u8,
        a: Value,
    },
    /// CRC-32C (Castagnoli, polynomial `0x1EDC6F41` reflected: SSE4.2 `CRC32`):
    /// folds the whole of `src` (`I8`/`I16`/`I32`/`I64`) into the `I32` accumulator `acc`.
    Crc32 {
        acc: Value,
        src: Value,
    },
    /// Bytes `amt .. amt + 16` of the 32 bytes `hi ‖ lo` (PALIGNR); zeros past the end.
    VAlign {
        hi: Value,
        lo: Value,
        amt: u8,
    },
    /// Shift every lane by `amt` (≥ the lane width: 0, or the sign for `Ashr`).
    VShiftImm {
        kind: VShift,
        esz: u8,
        a: Value,
        amt: u8,
    },
    /// Shift the 16 bytes left (toward higher addresses) or right by `amt`
    /// bytes, filling zeros (PSLLDQ, PSRLDQ).
    VByteShift {
        left: bool,
        a: Value,
        amt: u8,
    },
    /// Lane `i` = lane `sel[i]` of `a ‖ b` (`< 16 >> esz` from `a`).
    VShuffle {
        esz: u8,
        a: Value,
        b: Value,
        sel: [u8; 8],
    },
    /// The top bit of every lane, as an I32 (PMOVMSKB, MOVMSKPS/PD).
    VMovMask {
        esz: u8,
        a: Value,
    },
    /// Start of the guest instruction at this address (fault side table).
    GuestPc(u64),
    /// A host register as an I64.
    ReadHost(HostReg),
    /// Scale host counter `cnt` (`I64`) at `freq` Hz (`I64`) to 1 GHz (`I64`):
    /// `floor(cnt * 1_000_000_000 / freq)` via udiv-free reciprocal paths for
    /// 19.2 MHz, 24 MHz, and 1 GHz, falling back to exact integer arithmetic.
    ScaleTsc {
        cnt: Value,
        freq: Value,
    },
    /// Write FS (`0`) or GS (`1`) segment base (`CpuState::seg_base`, `WRFSBASE`/`WRGSBASE`).
    SetSegBase(u8, Value),
    /// RFLAGS.DF (0 or 1, I64). DF lives in `CpuState`, not in the flags.
    GetDf,
    /// Set RFLAGS.DF from an I64 0/1 (CLD, STD).
    /// `CpuState.eflags_sys` (TF/NT/AC/ID as POPFQ left them), I64.
    GetEflagsSys,
    SetEflagsSys(Value),
    SetDf(Value),
    /// MXCSR with the status flags raised so far (STMXCSR), I32.
    GetMxcsr,
    /// Load MXCSR from an I32 (LDMXCSR): status flags replaced, FPCR recomputed.
    SetMxcsr(Value),
    /// Materialise hardware `SP` to `a` before a below-`SP` stack store
    /// (`push`/`pushfq`/`call`, `docs/runtime.md` §1 I2).
    SyncSp(Value),
    Bin(BinOp, Value, Value),
    Un(UnOp, Value),
    Cast(Cast, Value),
    /// Bits `[lsb, lsb + width(result))` of the operand, zero-extended.
    Extract(Value, u8),
    /// Concatenate `hi:lo` (both `I32` or both `I64`) and extract bits `[lsb, lsb + width)`.
    Extr {
        hi: Value,
        lo: Value,
        lsb: u8,
    },
    /// `base` with bits `[lsb, lsb + width(v))` replaced by `v`.
    Insert {
        base: Value,
        v: Value,
        lsb: u8,
    },
    Icmp(IntCc, Value, Value),
    /// `cond ? a : b`.
    Select(Value, Value, Value),
    Flags {
        op: FlagOp,
        a: Value,
        b: Value,
        r: Value,
    },
    /// Flags in `mask` from `new`, the rest from `old`.
    FlagsMerge {
        mask: FlagSet,
        new: Value,
        old: Value,
    },
    /// `count != 0 ? new : old` (shifts by CL leave flags alone on a zero count).
    FlagsSel {
        count: Value,
        new: Value,
        old: Value,
    },
    /// Is the x86 condition true for these flags?
    Cond(Value, Cc),
    /// The six status flags in RFLAGS layout (I64; other bits zero).
    FlagsBits(Value),
    /// Guest load. `fp`: the data goes to an x87 slot or an XMM/YMM/MM
    /// register (`fld`, `movss`, `movq xmm`, ...), never to a GPR or x87
    /// control state; `Options::relax_vector_tso` relaxes it like `V128`.
    Load {
        addr: Value,
        ord: Ordering,
        fp: bool,
    },
    /// Guest store; `fp` as in [`Op::Load`] (data from an x87 slot or vector register).
    Store {
        addr: Value,
        v: Value,
        ord: Ordering,
        fp: bool,
    },
    /// Byte-masked 64-bit store (MASKMOVQ): stores byte `k` of `data` to
    /// `addr + k` iff bit 7 of byte `k` of `mask` is set.
    MaskMovQ {
        addr: Value,
        data: Value,
        mask: Value,
        ord: Ordering,
    },
    /// 256-bit store `(lo, hi)` to `[addr, addr + 32)` with `I3`-atomic page-straddle
    /// write probing before either half is written.
    Store256 {
        addr: Value,
        lo: Value,
        hi: Value,
        ord: Ordering,
    },
    /// Conditional `I32`/`I64` guest load: when `cond` is true, loads `[addr]`;
    /// otherwise does not touch memory and returns `fallback`.
    CondLoad {
        cond: Value,
        addr: Value,
        fallback: Value,
        ord: Ordering,
    },
    /// Probe write permission on every active (`mask` lane sign bit = 1) `esz`-sized
    /// lane at `addr` before committing [`Op::VMaskStore`] (`I3` atomicity).
    VMaskProbe {
        addr: Value,
        mask: Value,
        esz: u8,
    },
    /// Lane-masked 128-bit store (`vmaskmovps`/`pd`, `vpmaskmovd`/`q`, `maskmovdqu`): stores
    /// `esz`-sized (`0` = byte, `2` = 32-bit, `3` = 64-bit) lane `k` of `data` to
    /// `addr + k * (1 << esz)` iff the sign bit of `mask` lane `k` is set. Masked-off lanes
    /// neither write nor fault.
    VMaskStore {
        addr: Value,
        mask: Value,
        data: Value,
        esz: u8,
        ord: Ordering,
    },
    /// Atomic read-modify-write (sequentially consistent); returns the old value.
    Rmw {
        op: RmwOp,
        addr: Value,
        v: Value,
    },
    Fence(Fence),
    /// 16-byte atomic compare-and-swap (CMPXCHG16B; `addr` 16-byte aligned):
    /// stores `new` when memory equals `expected`; returns the old value.
    Cas128 {
        addr: Value,
        expected: Value,
        new: Value,
    },
    /// Atomic compare-and-swap (sequentially consistent): stores `new` when
    /// memory equals `expected`; returns the old value.
    Cas {
        addr: Value,
        expected: Value,
        new: Value,
    },
    // ---- SSE floating point. Lanes are f32 (`esz` 2) or f64 (`esz` 3).
    // Every op may set MXCSR status flags, so none is ever removed. With
    // `scalar`, only lane 0 is computed and the other lanes come from the
    // first operand (`a` or `base`), as x86 `*ss`/`*sd` do.
    /// `a op b` lane-wise.
    FBin {
        op: FOp,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
    },
    /// Square root of `src`; scalar: lane 0 into `base`.
    FSqrt {
        esz: u8,
        scalar: bool,
        base: Value,
        src: Value,
    },
    /// Packed conversion (never removed: may set MXCSR status flags).
    FCvtV {
        kind: CvtV,
        a: Value,
    },
    /// RCPPS/RSQRTPS (and the scalar forms into `base`'s lane 0): `1 / x` or
    /// `1 / sqrt(x)` of the f32 lanes of `src`, each step rounded with
    /// MXCSR. Within the SDM's 1.5 × 2^-12 bound; the same model as QEMU.
    /// Sets no MXCSR status flags.
    FRecip {
        rsqrt: bool,
        scalar: bool,
        base: Value,
        src: Value,
    },
    /// ROUNDPS/PD/SS/SD with `imm` (bits 1:0 mode, 2 = use MXCSR, 3 = no
    /// precision exception) on the lanes of `src`; scalar: lane 0 into `base`.
    FRound {
        esz: u8,
        scalar: bool,
        imm: u8,
        base: Value,
        src: Value,
    },
    /// Lane 0 of `src` converted to the other float size (`to`), into `base`.
    FCvt {
        to: u8,
        base: Value,
        src: Value,
    },
    /// Signed I32/I64 `v` converted (MXCSR rounding) into lane 0 of `base`.
    FFromInt {
        esz: u8,
        base: Value,
        v: Value,
    },
    /// Lane 0 of `v` to a signed integer of the result type, rounding with
    /// MXCSR or toward zero (`trunc`); NaN and overflow give the integer
    /// indefinite (`1 << (bits - 1)`) and IE.
    FToInt {
        esz: u8,
        trunc: bool,
        v: Value,
    },
    /// CMPPS/CMPSS (0–7) and AVX VCMP* (0–31) predicate `pred`:
    /// all-ones lanes where `a pred b` holds.
    FCmpMask {
        pred: u8,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
    },
    /// Single-rounding FMA3 operation on `(x, y, z)`; when `scalar`, lane 0 is
    /// computed and upper lanes come from `base` (for packed, `base` is ignored).
    FFma {
        op: FmaOp,
        esz: u8,
        scalar: bool,
        base: Value,
        x: Value,
        y: Value,
        z: Value,
    },
    /// F16C `vcvtps2ph`: convert 4 f32 lanes in `lo` (and optionally 4 more in `hi`)
    /// to packed IEEE-754 binary16 lanes (upper 64 bits zero when `hi.is_none()`),
    /// ignoring `MXCSR.FTZ`/`DAZ` and using `imm[2:0]` rounding mode.
    FCvtPsToPh {
        imm: u8,
        lo: Value,
        hi: Option<Value>,
    },
    /// Software MXCSR.DE for 3-input FMA3 operations (same `store` convention as [`Op::FDenorm`]).
    FDenorm3 {
        op: FmaOp,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
        c: Value,
        store: bool,
    },
    /// Software MXCSR.DE: detect a denormal input (when DAZ is clear) unless
    /// `kind` says a higher-priority exception wins. With `store`, ORs DE into
    /// `CpuState.mxcsr` (`Ty::Unit`); without `store`, returns `0` or `2` (`Ty::I32`)
    /// for [`Op::FCheckXm`].
    FDenorm {
        kind: Denorm,
        esz: u8,
        scalar: bool,
        a: Value,
        b: Value,
        store: bool,
    },
    /// `#XM` check after an SSE float op: reads FPSR (plus optional `de`),
    /// folds newly raised flags into `CpuState.mxcsr` (applying SDM exception
    /// priority), clears FPSR, and returns the raised unmasked bits (`Ty::I32`).
    FCheckXm {
        unmasked: u8,
        scalar: bool,
        de: Option<Value>,
    },
    // ---- x87 FPU (64-bit `f64` reduced-precision model) ----
    /// Read `CpuState.x87_{fcw,fsw,ftw}` (`Ty::I16`).
    GetX87Ctrl(X87Ctrl),
    /// Write `CpuState.x87_{fcw,fsw,ftw}` from a `Ty::I16`.
    SetX87Ctrl(X87Ctrl, Value),
    /// Read `CpuState.x87_st[idx & 7]` (`idx: Ty::I64` -> `Ty::I64` f64 bits).
    GetX87St(Value),
    /// Write `CpuState.x87_st[idx & 7]` (`idx: Ty::I64`, `v: Ty::I64`).
    SetX87St {
        idx: Value,
        v: Value,
    },
    /// Store assist op + arguments into `CpuState` before `TrapKind::X87Assist`.
    SetX87Assist {
        op: u16,
        arg1: Value,
        arg2: Value,
    },
    /// x87 binary `f64` op (`Add`/`Sub`/`Mul`/`Div`) on `I64` bits using `FCW.RC`.
    X87Bin {
        op: FOp,
        a: Value,
        b: Value,
    },
    /// x87 unary `f64` / conversion op on `I64` bits using `FCW.RC`.
    X87Un {
        op: X87UnOp,
        a: Value,
    },
    /// x87 compare of two `I64` `f64` values; returns RFLAGS bits
    /// (`0x00` gt, `0x01` lt, `0x40` eq, `0x45` unord; `<< 8` gives FSW C3/C2/C0).
    /// `signal`: true for signaling compares (`FCOM`/`FCOMI`/`FTST`, `fcmpe`),
    /// false for quiet compares (`FUCOM`/`FUCOMI`, `fcmp`).
    X87Cmp {
        a: Value,
        b: Value,
        signal: bool,
    },
    /// `B1`: does `x87 compare(a, b)` fall in `set` (bit 0 `a > b`, 1 `a < b`,
    /// 2 `a == b`, 3 unordered)? A branch condition fused from
    /// `fcom` / `fnstsw ax` / `test ah, imm` or `sahf` / `jcc` (`X87Cmp` keeps
    /// the exact `FSW`, `AX` and `EFLAGS` for any other reader).
    X87CmpCond {
        a: Value,
        b: Value,
        set: u8,
        signal: bool,
    },
    /// Read pending x87 invalid-operation bit (`Ty::I16`, `0` or `1`): `(FPSR & 1)`
    /// while x87 FP mode is active, or `(CpuState.x87_fsw & 1)` after leaving it.
    GetX87Ioc,
    /// Explicitly leave hoisted x87 FP mode, folding `FPSR.IOC` into
    /// `CpuState.x87_fsw |= 1` and restoring SSE `FPCR`/`FPSR`.
    X87LeaveFp,
}

/// [`Op::args`]: the present operands, packed.
struct Args {
    a: [Value; 4],
    i: u8,
    n: u8,
}

impl Args {
    #[inline]
    fn new(slots: [Option<Value>; 4]) -> Args {
        let mut a = [Value(0); 4];
        let mut n = 0;
        for v in slots.into_iter().flatten() {
            a[n] = v;
            n += 1;
        }
        Args {
            a,
            i: 0,
            n: n as u8,
        }
    }
}

impl Iterator for Args {
    type Item = Value;

    #[inline]
    fn next(&mut self) -> Option<Value> {
        (self.i < self.n).then(|| {
            self.i += 1;
            self.a[self.i as usize - 1]
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let k = (self.n - self.i) as usize;
        (k, Some(k))
    }
}

impl Op {
    /// Operands, in order.
    #[inline]
    pub fn args(&self) -> impl Iterator<Item = Value> {
        Args::new(self.arg_slots())
    }

    /// Call `f` on every operand, in order (the [`Op::args`] of hot loops).
    #[inline]
    pub fn for_each_arg(&self, mut f: impl FnMut(Value)) {
        for v in self.arg_slots().into_iter().flatten() {
            f(v);
        }
    }

    /// Operand slots (`None` = absent), in order.
    #[inline]
    fn arg_slots(&self) -> [Option<Value>; 4] {
        let a: [Option<Value>; 4] = match *self {
            Op::Const(_)
            | Op::Param(..)
            | Op::GetReg(_)
            | Op::GetFlags
            | Op::GetXmm(_)
            | Op::GetX87Home(_)
            | Op::GetYmmHi(_)
            | Op::GuestPc(_)
            | Op::ReadHost(_)
            | Op::GetDf
            | Op::GetEflagsSys
            | Op::GetMxcsr
            | Op::GetX87Ctrl(_)
            | Op::GetX87Ioc
            | Op::X87LeaveFp
            | Op::Fence(_) => [None; 4],
            Op::SetDf(a)
            | Op::SetEflagsSys(a)
            | Op::SetSegBase(_, a)
            | Op::SetMxcsr(a)
            | Op::SyncSp(a)
            | Op::SetYmmHi(_, a)
            | Op::SetX87Ctrl(_, a)
            | Op::GetX87St(a)
            | Op::X87Un { a, .. } => [Some(a), None, None, None],
            Op::SetX87St { idx, v } => [Some(idx), Some(v), None, None],
            Op::SetX87Assist { arg1, arg2, .. } => [Some(arg1), Some(arg2), None, None],
            Op::X87Bin { a, b, .. } | Op::X87Cmp { a, b, .. } | Op::X87CmpCond { a, b, .. } => {
                [Some(a), Some(b), None, None]
            }
            Op::ScaleTsc { cnt, freq } => [Some(cnt), Some(freq), None, None],
            Op::VBroadcast { a, .. }
            | Op::VFromInt(a)
            | Op::VToInt(a)
            | Op::VZext64(a)
            | Op::VLaneToInt(a, _)
            | Op::VGetLane { a, .. }
            | Op::VExtend { a, .. }
            | Op::VShiftImm { a, .. }
            | Op::VByteShift { a, .. }
            | Op::VMovMask { a, .. }
            | Op::FCvtV { a, .. } => [Some(a), None, None, None],
            Op::VPerm256D { lo, hi, idx } => [Some(lo), Some(hi), Some(idx), None],
            Op::VSha256Rnds2 { dst, src, wk } => [Some(dst), Some(src), Some(wk), None],
            Op::VShuffle { a, b, .. } => [Some(a), Some(b), None, None],
            Op::VLane { base, v, .. } | Op::VSetLane { base, v, .. } => {
                [Some(base), Some(v), None, None]
            }
            Op::VAlign { hi, lo, .. } => [Some(hi), Some(lo), None, None],
            Op::Crc32 { acc, src } => [Some(acc), Some(src), None, None],
            Op::VBin(_, a, b) => [Some(a), Some(b), None, None],
            Op::VInsLow { base, v, .. } => [Some(base), Some(v), None, None],
            Op::Un(_, a) | Op::Cast(_, a) | Op::Extract(a, _) | Op::Cond(a, _) => {
                [Some(a), None, None, None]
            }
            Op::FlagsBits(a) => [Some(a), None, None, None],
            Op::Load { addr, .. } => [Some(addr), None, None, None],
            Op::Bin(_, a, b) | Op::Icmp(_, a, b) | Op::Extr { hi: a, lo: b, .. } => {
                [Some(a), Some(b), None, None]
            }
            Op::Insert { base, v, .. } => [Some(base), Some(v), None, None],
            Op::Store { addr, v, .. }
            | Op::Rmw { addr, v, .. }
            | Op::VMaskProbe { addr, mask: v, .. } => [Some(addr), Some(v), None, None],
            Op::MaskMovQ {
                addr, data, mask, ..
            }
            | Op::VMaskStore {
                addr, data, mask, ..
            } => [Some(addr), Some(data), Some(mask), None],
            Op::Store256 { addr, lo, hi, .. } => [Some(addr), Some(lo), Some(hi), None],
            Op::CondLoad {
                cond,
                addr,
                fallback,
                ..
            } => [Some(cond), Some(addr), Some(fallback), None],
            Op::Cas {
                addr,
                expected,
                new,
            }
            | Op::Cas128 {
                addr,
                expected,
                new,
            } => [Some(addr), Some(expected), Some(new), None],
            Op::Select(c, a, b) => [Some(c), Some(a), Some(b), None],
            Op::Flags { a, b, r, .. } => [Some(a), Some(b), Some(r), None],
            Op::FBin { a, b, .. } | Op::FCmpMask { a, b, .. } | Op::FDenorm { a, b, .. } => {
                [Some(a), Some(b), None, None]
            }
            Op::FFma { base, x, y, z, .. } => [Some(base), Some(x), Some(y), Some(z)],
            Op::FCvtPsToPh { lo, hi, .. } => [Some(lo), hi, None, None],
            Op::FDenorm3 { a, b, c, .. } => [Some(a), Some(b), Some(c), None],
            Op::FCheckXm { de, .. } => [de, None, None, None],
            Op::FSqrt { base, src, .. }
            | Op::FCvt { base, src, .. }
            | Op::FRecip { base, src, .. }
            | Op::FRound { base, src, .. } => [Some(base), Some(src), None, None],
            Op::FFromInt { base, v, .. } => [Some(base), Some(v), None, None],
            Op::FToInt { v, .. } => [Some(v), None, None, None],
            Op::FlagsMerge { new, old, .. } => [Some(new), Some(old), None, None],
            Op::FlagsSel { count, new, old } => [Some(count), Some(new), Some(old), None],
        };
        a
    }

    /// Has an effect besides its result (never removed when unused).
    /// A guest memory access (it can fault).
    pub fn is_access(&self) -> bool {
        matches!(
            self,
            Op::Load { .. }
                | Op::Store { .. }
                | Op::MaskMovQ { .. }
                | Op::Store256 { .. }
                | Op::CondLoad { .. }
                | Op::VMaskProbe { .. }
                | Op::VMaskStore { .. }
                | Op::Rmw { .. }
                | Op::Cas { .. }
                | Op::Cas128 { .. }
        )
    }

    pub fn has_effect(&self) -> bool {
        matches!(
            self,
            Op::GuestPc(_)
                | Op::ReadHost(HostReg::Counter)
                | Op::SetDf(_)
                | Op::SetEflagsSys(_)
                | Op::SetSegBase(_, _)
                | Op::GetMxcsr
                | Op::SetMxcsr(_)
                | Op::SyncSp(_)
                | Op::SetYmmHi(_, _)
                | Op::SetX87Ctrl(_, _)
                | Op::SetX87St { .. }
                | Op::SetX87Assist { .. }
                | Op::X87Bin { .. }
                | Op::X87Un {
                    op: X87UnOp::Sqrt
                        | X87UnOp::RndInt
                        | X87UnOp::F32ToF64
                        | X87UnOp::F64ToF32
                        | X87UnOp::F64ToI32 { .. }
                        | X87UnOp::F64ToI64 { .. },
                    ..
                }
                | Op::X87LeaveFp
                | Op::Load { .. }
                | Op::Store { .. }
                | Op::MaskMovQ { .. }
                | Op::Store256 { .. }
                | Op::CondLoad { .. }
                | Op::VMaskProbe { .. }
                | Op::VMaskStore { .. }
                | Op::Rmw { .. }
                | Op::Cas { .. }
                | Op::Cas128 { .. }
                | Op::Fence(_)
                | Op::FBin { .. }
                | Op::FSqrt { .. }
                | Op::FCvt { .. }
                | Op::FRound { .. }
                | Op::FFromInt { .. }
                | Op::FToInt { .. }
                | Op::FCvtV { .. }
                | Op::FCmpMask { .. }
                | Op::FFma { .. }
                | Op::FCvtPsToPh { .. }
                | Op::FDenorm { .. }
                | Op::FDenorm3 { .. }
                | Op::FCheckXm { .. }
                | Op::Flags {
                    op: FlagOp::FCmp { .. },
                    ..
                }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstData {
    pub op: Op,
    pub ty: Ty,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockData {
    pub params: Vec<Value>,
    pub insts: Vec<Value>,
    pub term: Option<Term>,
}

/// Maximum number of non-contiguous extra spans chained into one superblock.
pub const MAX_EXTRA_SPANS: usize = 2;
/// Maximum guest bytes per non-contiguous extra span.
pub const MAX_EXTRA_SPAN_BYTES: usize = 256;
/// Maximum signed distance (`|target - pc|`) from region entry to an extra span.
pub const MAX_SUPERBLOCK_DIST: u64 = 1 << 20;
/// Maximum unique 4 KiB guest pages covered by a superblock (Span 0 + extra spans).
pub const MAX_SUPERBLOCK_PAGES: usize = 4;
/// Hard cap on compiled hot bytes for a multi-span superblock so chained spans
/// cannot thrash 64 KiB L1i caches (exceeding it retries Span 0 only).
pub const MAX_SUPERBLOCK_HOT_BYTES: usize = 2048;

/// Non-contiguous extra guest spans (`(guest_pc, guest_len)`) chained into one
/// superblock via unconditional direct `JMP`s. Inline (`Copy`, 0 heap allocs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtraSpans {
    pub spans: [(u64, u16); MAX_EXTRA_SPANS],
    pub len: u8,
}

impl ExtraSpans {
    pub fn as_slice(&self) -> &[(u64, u16)] {
        &self.spans[..self.len as usize]
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, pc: u64, len: u16) {
        let i = self.len as usize;
        debug_assert!(i < MAX_EXTRA_SPANS);
        if i < MAX_EXTRA_SPANS {
            self.spans[i] = (pc, len);
            self.len += 1;
        }
    }
}

/// Static read-only jump table lowered directly from an `ExitKind::Indirect`
/// whose target is loaded from an affine table in `PolicyHints::readonly_ranges`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JumpTable {
    /// Block whose terminator is `Term::Exit { kind: ExitKind::Indirect(_), .. }`.
    pub block: Block,
    /// The `PROOF_READONLY_PAGE` `Op::Load` reading the jump-table entry.
    pub load: Value,
    /// Switch index value proven to lie in `0..targets.len()`.
    pub idx: Value,
    /// Resolved canonical guest target RIP for each index `0..targets.len()`.
    pub targets: Vec<u64>,
    /// Exact guest address range `[table_base, table_base + N * stride)` read at compile time.
    pub table_range: crate::policy::AddrRange,
}

/// [`crate::Mode::X86`] runtime stack-bounds guard for `StackRelaxed` `[ebp±k]`
/// accesses: emitted flag-free at region entry (before any guest state mutation)
/// to trap with [`crate::state::Reason::EbpNotStack`] unless
/// `TEB32.StackLimit <= ESP` and `[EBP + min_off, EBP + max_end)` lies inside
/// `[ESP + max_esp_up, TEB32.StackBase)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EbpStackGuard {
    /// Minimum signed offset (`<= 0`, in `[-4096, 0]`) across all guarded `[ebp+off]` accesses.
    pub min_off: i32,
    /// Maximum signed exclusive end (`>= 0`, in `[0, 4096]`) across all guarded `[ebp+off]`.
    pub max_end: i32,
    /// Maximum upward movement of guest `ESP` (`>= 0`, in `[0, 4096]`) before any guarded access.
    pub max_esp_up: i32,
}

/// One translation region: a straight trace or forward CFG with side exits in Tier 0.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Func {
    pub insts: Vec<InstData>,
    pub blocks: Vec<BlockData>,
    /// Guest address of the first instruction.
    pub pc: u64,
    /// Guest bytes covered.
    pub guest_len: u64,
    /// Guest instructions covered.
    pub guest_insts: usize,
    /// Non-contiguous extra spans chained into this superblock (`len == 0` for
    /// ordinary contiguous regions). Pairwise disjoint from `[pc, pc + guest_len)`.
    pub extra_spans: ExtraSpans,
    /// 1-hop local status-flag demand at region entry (6-bit [`FlagSet`] mask,
    /// computed before any cross-region exit flag pruning so it depends solely
    /// on this region's own guest bytes and options).
    pub entry_flags_live: u8,
    /// External `(target_pc, used_live_mask)` dependencies where cross-region
    /// `target_flags` returned `< 0x3f` and narrowed an exit's live flags.
    pub flag_dep_targets: Vec<(u64, u8)>,
    /// Why each relaxed (non-`Tso`) guest access may be relaxed. Only the
    /// policy pass writes it.
    pub provenance: Vec<crate::policy::Relaxed>,
    /// Exact guest address ranges proved read-only via `PROOF_READONLY_PAGE`
    /// during `policy::apply_proven` (used by the runtime to index RO
    /// dependencies per page rather than flushing every RO block process-wide).
    pub ro_ranges: Vec<crate::policy::AddrRange>,
    /// Static read-only jump tables proved by `policy::detect_jump_tables`.
    pub jump_tables: Vec<JumpTable>,
    /// Guest state before each instruction that accesses memory, by guest
    /// pc in trace order: what a fault there writes back.
    pub snapshots: Vec<(u64, ExitState)>,
    /// Dirty cached x87 state before each memory-accessing instruction, by
    /// guest pc in trace order: flushed inside the cold fault stub (I3).
    pub x87_snapshots: Vec<(u64, X87Snapshot)>,
    /// Dirty cached x87 state a side exit block writes back before leaving
    /// (lowered inside the cold exit stub, so the hot path keeps it cached).
    pub x87_exits: Vec<(Block, X87Snapshot)>,
    /// True when translated in [`crate::Mode::X86`] (32-bit i386 / WoW64):
    /// guest ESP lives in [`crate::state::X86_ESP`] and addresses wrap at 32 bits.
    pub x86: bool,
    /// [`crate::Mode::X86`] only: host base added to 32-bit guest linear addresses.
    pub guest_base: u64,
    /// [`crate::Mode::X86`] only: post-instruction `X86_ESP` value for memory-accessing
    /// instructions that update ESP (e.g. `push`/`pop`/`pushad`/`enter`/`call`), read by
    /// `policy::Policy::Proven` so `Mode::X86` IR never emits `Op::SyncSp`.
    pub x86_esp_after: Vec<(u64, Value)>,
    /// Guest accesses addressed through RSP/ESP, ascending: a memory operand
    /// whose base or index register is RSP/ESP, and the implicit stack
    /// accesses of `push`/`pop`/`call`/`ret`/`enter`/`leave`/`pushad`/
    /// `popad`/`pushf`/`popf`/`iretq` (FEX `IsNonTSOReg` plus its
    /// `Push`/`Pop`, `OpcodeDispatcher.h:1603`, `:2720-2746`). Only
    /// `Options::relax_stack_tso` reads it.
    pub stack_accesses: Vec<Value>,
    /// [`crate::Mode::X86`] only: non-atomic, non-segment, non-`bt*` guest
    /// accesses whose x86 memory operand uses pure `[ebp ± disp]` (or
    /// `[ebp*1 ± disp]`), ascending. Read by `Options::relax_stack_tso` +
    /// `Options::ebp_stack_guard` so `lea eax, [ebp-k]; mov [eax], ...` keeps
    /// `[eax]` strictly `Tso` while `[ebp±k]` relaxes.
    pub ebp_accesses: Vec<Value>,
    /// Guest loads and stores emitted by `MOVS*`/`STOS*` string instructions
    /// that lower as IR `Op::Load`/`Op::Store` (non-`REP` `movsb`/`movsw`/
    /// `movsd`/`movsq` and `stosb`/`stosw`/`stosd`/`stosq`, plus `REP` fallback
    /// forms), ascending. Only `Options::relax_memcpy_tso` reads it.
    pub memcpy_accesses: Vec<Value>,
    /// Non-temporal stores (`MOVNTI`/`MOVNTQ`/`MOVNTPS`/`MOVNTPD`/`MOVNTDQ`/
    /// `VMOVNTPS`/`VMOVNTPD`/`VMOVNTDQ`), ascending: weakly ordered on x86
    /// (Intel SDM Vol. 3A §12.10.2) until `SFENCE`/`MFENCE`/`LOCK`, so
    /// [`crate::policy::Policy::Proven`] relaxes them to `Ordering::Plain`
    /// with `PROOF_NONTEMPORAL`.
    pub nontemporal_stores: Vec<Value>,
    /// Stores and atomics of code no `.pdata` covers that may take a fault
    /// x86 wouldn't (SMC write protection, a misaligned atomic), ascending:
    /// lowering runs them with SP moved down by a gap, so Wine's fault frames
    /// miss the data such code may keep below RSP
    /// (`policy::fault_free_unwindless`).
    pub unwindless_gapped: Vec<Value>,
    /// [`crate::Mode::X86`] with a known entry `TOP` (`crate::Options::x87_top`):
    /// x87 slots live in their homes `v8..v15` ([`Op::GetX87Home`],
    /// [`ExitState::x87`]), never in `CpuState.x87_st`, and every stack index
    /// is a constant. `None`: `GetX87St`/`SetX87St` use `CpuState` with a
    /// dynamic `TOP`, and the backend spills the homes around them.
    pub x87_top: Option<u8>,
    /// The code depends on `x87_top`: the backend checks `TOP` on entry (a
    /// mismatch traps with [`crate::state::Reason::X87TopMiss`]).
    pub x87_guard: bool,
    /// A back-edge to `pc` leaves another `TOP` than `x87_top`: with
    /// `x87_guard`, the next iteration needs other code (no in-region loop).
    pub x87_top_moves: bool,
    /// [`crate::Mode::X86`]: runtime stack-bounds guard proving every relaxed
    /// `[ebp±k]` access in this region lands inside the current thread's active
    /// stack (`Options::relax_stack_tso` + `Options::ebp_stack_guard`).
    pub ebp_stack_guard: Option<EbpStackGuard>,
    /// [`crate::Mode::X86`]: true iff at least one `[ebp±k]` access was relaxed
    /// via `sp_track` (e.g. after `push ebp; mov ebp, esp`) with zero guard.
    pub ebp_sp_relaxed: bool,
    /// Recycled `BlockData` buffers retained across [`Func::reset`] so
    /// multi-block compiles avoid reallocating `blocks[1..]`'s `Vec`s.
    recycled_blocks: Vec<BlockData>,
}

impl Func {
    /// x87 slots live in their homes `v8..v15` (see [`Func::x87_top`]).
    pub fn x87_pinned(&self) -> bool {
        self.x87_top.is_some()
    }

    pub fn new(pc: u64) -> Func {
        Func {
            pc,
            entry_flags_live: FlagSet::ALL.0,
            blocks: alloc::vec![BlockData::default()],
            ..Func::default()
        }
    }

    /// `Func::new(pc)`, keeping `self`'s buffers (blocks and side tables).
    pub fn reset(mut self, pc: u64) -> Func {
        self.insts.clear();
        while self.blocks.len() > 1 {
            let mut b = self.blocks.pop().unwrap();
            b.params.clear();
            b.insts.clear();
            b.term = None;
            self.recycled_blocks.push(b);
        }
        match self.blocks.first_mut() {
            Some(b) => {
                b.params.clear();
                b.insts.clear();
                b.term = None;
            }
            None => self.blocks.push(BlockData::default()),
        }
        self.pc = pc;
        self.guest_len = 0;
        self.guest_insts = 0;
        self.extra_spans = ExtraSpans::default();
        self.entry_flags_live = FlagSet::ALL.0;
        self.flag_dep_targets.clear();
        self.provenance.clear();
        self.ro_ranges.clear();
        self.jump_tables.clear();
        self.snapshots.clear();
        self.x87_snapshots.clear();
        self.x87_exits.clear();
        self.x86 = false;
        self.guest_base = 0;
        self.x86_esp_after.clear();
        self.stack_accesses.clear();
        self.ebp_accesses.clear();
        self.memcpy_accesses.clear();
        self.nontemporal_stores.clear();
        self.unwindless_gapped.clear();
        self.x87_top = None;
        self.x87_guard = false;
        self.x87_top_moves = false;
        self.ebp_stack_guard = None;
        self.ebp_sp_relaxed = false;
        self
    }

    pub fn op(&self, v: Value) -> Op {
        self.insts[v.0 as usize].op
    }

    pub fn ty(&self, v: Value) -> Ty {
        self.insts[v.0 as usize].ty
    }

    pub fn block(&self, b: Block) -> &BlockData {
        &self.blocks[b.0 as usize]
    }

    pub fn new_block(&mut self) -> Block {
        let b = self.recycled_blocks.pop().unwrap_or_default();
        self.blocks.push(b);
        Block(self.blocks.len() as u32 - 1)
    }

    /// Append a block parameter of type `ty` to `b`.
    pub fn add_param(&mut self, b: Block, ty: Ty) -> Value {
        let idx = self.blocks[b.0 as usize].params.len() as u32;
        let v = self.make(Op::Param(b, idx), ty);
        self.blocks[b.0 as usize].params.push(v);
        v
    }

    /// Append an instruction to `b`.
    pub fn push(&mut self, b: Block, op: Op, ty: Ty) -> Value {
        let v = self.make(op, ty);
        self.blocks[b.0 as usize].insts.push(v);
        v
    }

    /// Create an instruction without placing it (callers insert it).
    pub fn make(&mut self, op: Op, ty: Ty) -> Value {
        self.insts.push(InstData { op, ty });
        Value(self.insts.len() as u32 - 1)
    }

    /// Number of uses of every value (terminators and exit states included).
    pub fn use_counts(&self) -> Vec<u32> {
        let mut n = Vec::new();
        self.use_counts_into(&mut n);
        n
    }

    /// [`Func::use_counts`] into `n`'s buffer.
    pub fn use_counts_into(&self, n: &mut Vec<u32>) {
        n.clear();
        n.resize(self.insts.len(), 0);
        for b in &self.blocks {
            for &v in &b.insts {
                self.op(v).for_each_arg(|a| n[a.0 as usize] += 1);
            }
            if let Some(t) = &b.term {
                t.for_each_use(|a| n[a.0 as usize] += 1);
            }
        }
        for (_, s) in &self.snapshots {
            s.for_each(|a| n[a.0 as usize] += 1);
        }
        for (_, xs) in &self.x87_snapshots {
            xs.for_each(|a| n[a.0 as usize] += 1);
        }
        for (_, xs) in &self.x87_exits {
            xs.for_each(|a| n[a.0 as usize] += 1);
        }
    }

    /// The fault snapshot of the instruction at `pc`, if it has one.
    pub fn snapshot(&self, pc: u64) -> Option<&ExitState> {
        self.snapshots.iter().find(|s| s.0 == pc).map(|s| &s.1)
    }

    /// The x87 fault snapshot of the instruction at `pc`, if it has one.
    pub fn x87_snapshot(&self, pc: u64) -> Option<&X87Snapshot> {
        self.x87_snapshots.iter().find(|s| s.0 == pc).map(|s| &s.1)
    }

    /// The x87 state exit block `b` writes back, if any.
    pub fn x87_exit(&self, b: Block) -> Option<&X87Snapshot> {
        self.x87_exits.iter().find(|s| s.0 == b).map(|s| &s.1)
    }
}

impl ExitState {
    pub fn for_each(&self, mut f: impl FnMut(Value)) {
        self.gpr.iter().flatten().for_each(|&a| f(a));
        self.xmm.iter().flatten().for_each(|&a| f(a));
        self.ymm_hi.iter().flatten().for_each(|&a| f(a));
        if let Some(fl) = self.flags {
            f(fl);
        }
        self.x87.iter().flatten().for_each(|&a| f(a));
    }
}

impl Term {
    pub fn for_each_use(&self, mut f: impl FnMut(Value)) {
        match self {
            Term::Br(_, args) => args.iter().for_each(|&a| f(a)),
            Term::BrIf { cond, .. } => f(*cond),
            Term::Exit { kind, state } => {
                match kind {
                    ExitKind::Indirect(t) | ExitKind::Ret(t) => f(*t),
                    ExitKind::CallDirect { ret, .. } => f(*ret),
                    ExitKind::CallIndirect { target, ret, .. } => {
                        f(*target);
                        f(*ret);
                    }
                    ExitKind::Direct { .. }
                    | ExitKind::Trap { .. }
                    | ExitKind::RepString { .. } => {}
                }
                state.for_each(f);
            }
        }
    }

    pub fn succs(&self) -> impl Iterator<Item = Block> {
        match self {
            Term::Br(b, _) => [Some(*b), None],
            Term::BrIf { then, els, .. } => [Some(*then), Some(*els)],
            Term::Exit { .. } => [None, None],
        }
        .into_iter()
        .flatten()
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

impl fmt::Display for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b{}", self.0)
    }
}

fn lower_name<T: fmt::Debug>(x: T, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut s = alloc::string::String::new();
    let _ = fmt::write(&mut s, format_args!("{x:?}"));
    f.write_str(&s.to_lowercase())
}

/// Float lane prefix: `f` for scalar (lane 0), `vf` for every lane.
fn fl(scalar: bool) -> &'static str {
    if scalar { "f" } else { "vf" }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        lower_name(self, f)
    }
}

impl fmt::Display for Func {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (bi, b) in self.blocks.iter().enumerate() {
            write!(f, "b{bi}(")?;
            for (i, p) in b.params.iter().enumerate() {
                write!(f, "{}{p}: {}", if i > 0 { ", " } else { "" }, self.ty(*p))?;
            }
            writeln!(f, "):")?;
            for &v in &b.insts {
                let InstData { op, ty } = self.insts[v.0 as usize];
                write!(f, "  ")?;
                if ty != Ty::Unit {
                    write!(f, "{v} = ")?;
                }
                match op {
                    Op::Const(c) => write!(f, "const.{ty} {c:#x}")?,
                    Op::Param(b, i) => write!(f, "param {b}.{i}")?,
                    Op::GetReg(r) => write!(f, "get_reg {}", Gpr::NAMES[r.0 as usize])?,
                    Op::GetFlags => write!(f, "get_flags")?,
                    Op::GetXmm(n) => write!(f, "get_xmm xmm{n}")?,
                    Op::GetX87Home(p) => write!(f, "x87.get_home st.phys{p}")?,
                    Op::GetYmmHi(n) => write!(f, "get_ymm_hi ymm{n}")?,
                    Op::SetYmmHi(n, a) => write!(f, "set_ymm_hi ymm{n}, {a}")?,
                    Op::VBroadcast { esz, a } => write!(f, "v.broadcast.{esz} {a}")?,
                    Op::VPerm256D { lo, hi, idx } => write!(f, "v.perm256d {lo}, {hi}, {idx}")?,
                    Op::VSha256Rnds2 { dst, src, wk } => {
                        write!(f, "v.sha256rnds2 {dst}, {src}, {wk}")?
                    }
                    Op::VBin(o, a, b) => {
                        write!(f, "v.")?;
                        lower_name(o, f)?;
                        write!(f, " {a}, {b}")?
                    }
                    Op::VFromInt(a) => write!(f, "v.from_int {a}")?,
                    Op::VToInt(a) => write!(f, "v.to_int.{ty} {a}")?,
                    Op::VZext64(a) => write!(f, "v.zext64 {a}")?,
                    Op::VInsLow { base, v, esz } => write!(f, "v.ins_low.{esz} {base}, {v}")?,
                    Op::VLane {
                        base,
                        v,
                        esz,
                        di,
                        si,
                    } => write!(f, "v.lane.{esz} {base}[{di}], {v}[{si}]")?,
                    Op::VLaneToInt(a, lane) => write!(f, "v.lane_to_int {a}[{lane}]")?,
                    Op::VGetLane { a, esz, lane } => write!(f, "v.get_lane.{esz} {a}[{lane}]")?,
                    Op::VSetLane { base, v, esz, lane } => {
                        write!(f, "v.set_lane.{esz} {base}[{lane}], {v}")?
                    }
                    Op::VExtend {
                        signed,
                        from,
                        to,
                        a,
                    } => write!(f, "v.{}ext.{from}.{to} {a}", if signed { "s" } else { "z" })?,
                    Op::VAlign { hi, lo, amt } => write!(f, "v.align {hi}, {lo}, {amt}")?,
                    Op::Crc32 { acc, src } => write!(f, "crc32c {acc}, {src}")?,
                    Op::VShiftImm { kind, esz, a, amt } => {
                        write!(f, "v.")?;
                        lower_name(kind, f)?;
                        write!(f, ".{esz} {a}, {amt}")?
                    }
                    Op::VByteShift { left, a, amt } => {
                        write!(f, "v.byte_{} {a}, {amt}", if left { "shl" } else { "shr" })?
                    }
                    Op::VShuffle { esz, a, b, sel } => {
                        write!(f, "v.shuffle.{esz} {a}, {b}, {:?}", &sel[..16 >> esz])?
                    }
                    Op::VMovMask { esz, a } => write!(f, "v.movmask.{esz} {a}")?,
                    Op::FCvtV { kind, a } => {
                        write!(f, "f.cvt_v.")?;
                        lower_name(kind, f)?;
                        write!(f, " {a}")?
                    }
                    Op::GuestPc(pc) => write!(f, "guest_pc {pc:#x}")?,
                    Op::GetDf => write!(f, "get_df")?,
                    Op::SetDf(a) => write!(f, "set_df {a}")?,
                    Op::GetEflagsSys => write!(f, "get_eflags_sys")?,
                    Op::SetEflagsSys(a) => write!(f, "set_eflags_sys {a}")?,
                    Op::SetSegBase(s, a) => {
                        write!(f, "set_{}_base {a}", if s == 0 { "fs" } else { "gs" })?
                    }
                    Op::GetMxcsr => write!(f, "get_mxcsr")?,
                    Op::SetMxcsr(a) => write!(f, "set_mxcsr {a}")?,
                    Op::SyncSp(a) => write!(f, "sync_sp {a}")?,
                    Op::ReadHost(r) => {
                        write!(f, "read_host.")?;
                        lower_name(r, f)?
                    }
                    Op::ScaleTsc { cnt, freq } => write!(f, "scale_tsc {cnt}, {freq}")?,
                    Op::Fence(k) => {
                        write!(f, "fence.")?;
                        lower_name(k, f)?
                    }
                    Op::Bin(o, a, b) => {
                        lower_name(o, f)?;
                        write!(f, ".{ty} {a}, {b}")?
                    }
                    Op::Un(o, a) => {
                        lower_name(o, f)?;
                        write!(f, ".{ty} {a}")?
                    }
                    Op::Cast(o, a) => {
                        lower_name(o, f)?;
                        write!(f, ".{ty} {a}")?
                    }
                    Op::Extract(a, lsb) => write!(f, "extract.{ty} {a}, {lsb}")?,
                    Op::Extr { hi, lo, lsb } => write!(f, "extr.{ty} {hi}, {lo}, {lsb}")?,
                    Op::Insert { base, v, lsb } => write!(f, "insert.{ty} {base}, {v}, {lsb}")?,
                    Op::Icmp(c, a, b) => {
                        write!(f, "icmp.")?;
                        lower_name(c, f)?;
                        write!(f, " {a}, {b}")?
                    }
                    Op::Select(c, a, b) => write!(f, "select.{ty} {c}, {a}, {b}")?,
                    Op::Flags {
                        op: FlagOp::FCmp { esz, signal },
                        a,
                        b,
                        ..
                    } => write!(
                        f,
                        "flags.{}.f{} {a}, {b}",
                        if signal { "comi" } else { "ucomi" },
                        8 << esz
                    )?,
                    Op::Flags {
                        op: FlagOp::FCmpCold { esz },
                        a,
                        b,
                        ..
                    } => write!(f, "flags.ucomi_cold.f{} {a}, {b}", 8 << esz)?,
                    Op::Flags { op, a, b, r } => {
                        write!(f, "flags.")?;
                        lower_name(op, f)?;
                        write!(f, ".{} {a}, {b}, {r}", self.ty(a))?
                    }
                    Op::FlagsMerge { mask, new, old } => {
                        write!(f, "flags.merge {:#x}, {new}, {old}", mask.0)?
                    }
                    Op::FlagsSel { count, new, old } => {
                        write!(f, "flags.sel {count}, {new}, {old}")?
                    }
                    Op::Cond(fl, cc) => {
                        write!(f, "cond.")?;
                        lower_name(cc, f)?;
                        write!(f, " {fl}")?
                    }
                    Op::FlagsBits(fl) => write!(f, "flags.bits {fl}")?,
                    Op::Load { addr, ord, .. } => {
                        write!(f, "load.{ty}.")?;
                        lower_name(ord, f)?;
                        write!(f, " {addr}")?
                    }
                    Op::Store { addr, v, ord, .. } => {
                        write!(f, "store.{}.", self.ty(v))?;
                        lower_name(ord, f)?;
                        write!(f, " {addr}, {v}")?
                    }
                    Op::MaskMovQ {
                        addr,
                        data,
                        mask,
                        ord,
                    } => {
                        write!(f, "maskmovq.")?;
                        lower_name(ord, f)?;
                        write!(f, " {addr}, {data}, {mask}")?
                    }
                    Op::Store256 { addr, lo, hi, ord } => {
                        write!(f, "store256.")?;
                        lower_name(ord, f)?;
                        write!(f, " {addr}, {lo}, {hi}")?
                    }
                    Op::CondLoad {
                        cond,
                        addr,
                        fallback,
                        ord,
                    } => {
                        write!(f, "cond_load.{ty}.")?;
                        lower_name(ord, f)?;
                        write!(f, " {cond}, {addr}, {fallback}")?
                    }
                    Op::VMaskProbe { addr, mask, esz } => {
                        write!(f, "vmask_probe.{esz} {addr}, {mask}")?
                    }
                    Op::VMaskStore {
                        addr,
                        mask,
                        data,
                        esz,
                        ord,
                    } => {
                        write!(f, "vmask_store.{esz}.")?;
                        lower_name(ord, f)?;
                        write!(f, " {addr}, {mask}, {data}")?
                    }
                    Op::Rmw { op, addr, v } => {
                        write!(f, "rmw.")?;
                        lower_name(op, f)?;
                        write!(f, ".{ty} {addr}, {v}")?
                    }
                    Op::Cas {
                        addr,
                        expected,
                        new,
                    } => write!(f, "cas.{ty} {addr}, {expected}, {new}")?,
                    Op::Cas128 {
                        addr,
                        expected,
                        new,
                    } => write!(f, "cas128 {addr}, {expected}, {new}")?,
                    Op::FBin {
                        op,
                        esz,
                        scalar,
                        a,
                        b,
                    } => {
                        write!(f, "f.")?;
                        lower_name(op, f)?;
                        write!(f, ".{}{} {a}, {b}", fl(scalar), 8 << esz)?
                    }
                    Op::FSqrt {
                        esz,
                        scalar,
                        base,
                        src,
                    } => write!(f, "f.sqrt.{}{} {base}, {src}", fl(scalar), 8 << esz)?,
                    Op::FCvt { to, base, src } => write!(f, "f.cvt.f{} {base}, {src}", 8 << to)?,
                    Op::FRound {
                        esz,
                        scalar,
                        imm,
                        base,
                        src,
                    } => write!(f, "f.round{imm}.{}{} {base}, {src}", fl(scalar), 8 << esz)?,
                    Op::FRecip {
                        rsqrt,
                        scalar,
                        base,
                        src,
                    } => write!(
                        f,
                        "f.{}.{}32 {base}, {src}",
                        if rsqrt { "rsqrt" } else { "rcp" },
                        fl(scalar)
                    )?,
                    Op::FFromInt { esz, base, v } => {
                        write!(f, "f.from_int.f{} {base}, {v}", 8 << esz)?
                    }
                    Op::FToInt { esz, trunc, v } => write!(
                        f,
                        "f.to_int{}.{ty}.f{} {v}",
                        if trunc { "_trunc" } else { "" },
                        8 << esz
                    )?,
                    Op::FCmpMask {
                        pred,
                        esz,
                        scalar,
                        a,
                        b,
                    } => write!(f, "f.cmp{pred}.{}{} {a}, {b}", fl(scalar), 8 << esz)?,
                    Op::FFma {
                        op,
                        esz,
                        scalar,
                        base,
                        x,
                        y,
                        z,
                    } => {
                        write!(f, "f.")?;
                        lower_name(op, f)?;
                        write!(f, ".{}{} {base}, {x}, {y}, {z}", fl(scalar), 8 << esz)?
                    }
                    Op::FCvtPsToPh { imm, lo, hi } => {
                        write!(f, "f.cvt_ps2ph.{imm} {lo}")?;
                        if let Some(h) = hi {
                            write!(f, ", {h}")?;
                        }
                    }
                    Op::FDenorm3 {
                        esz,
                        scalar,
                        a,
                        b,
                        c,
                        ..
                    } => write!(f, "f.denorm3.{}{} {a}, {b}, {c}", fl(scalar), 8 << esz)?,
                    Op::FDenorm {
                        kind,
                        esz,
                        scalar,
                        a,
                        b,
                        ..
                    } => {
                        write!(f, "f.denorm.")?;
                        lower_name(kind, f)?;
                        write!(f, ".{}{} {a}, {b}", fl(scalar), 8 << esz)?
                    }
                    Op::FCheckXm {
                        unmasked,
                        scalar,
                        de,
                    } => {
                        write!(f, "f.check_xm.{} {unmasked:#x}", fl(scalar))?;
                        if let Some(d) = de {
                            write!(f, ", {d}")?;
                        }
                    }
                    Op::GetX87Ctrl(c) => {
                        write!(f, "x87.get_")?;
                        lower_name(c, f)?
                    }
                    Op::SetX87Ctrl(c, a) => {
                        write!(f, "x87.set_")?;
                        lower_name(c, f)?;
                        write!(f, " {a}")?
                    }
                    Op::GetX87St(idx) => write!(f, "x87.get_st {idx}")?,
                    Op::SetX87St { idx, v } => write!(f, "x87.set_st {idx}, {v}")?,
                    Op::SetX87Assist { op, arg1, arg2 } => {
                        write!(f, "x87.assist {op}, {arg1}, {arg2}")?
                    }
                    Op::X87Bin { op, a, b } => {
                        write!(f, "x87.")?;
                        lower_name(op, f)?;
                        write!(f, " {a}, {b}")?
                    }
                    Op::X87Un { op, a } => {
                        write!(f, "x87.")?;
                        lower_name(op, f)?;
                        write!(f, " {a}")?
                    }
                    Op::X87Cmp { a, b, signal } => {
                        let s = if signal { "e" } else { "" };
                        write!(f, "x87.cmp{s} {a}, {b}")?
                    }
                    Op::X87CmpCond { a, b, set, signal } => {
                        let s = if signal { "e" } else { "" };
                        write!(f, "x87.cmp.cond{s} {a}, {b}, {set:#x}")?
                    }
                    Op::GetX87Ioc => write!(f, "x87.get_ioc")?,
                    Op::X87LeaveFp => write!(f, "x87.leave_fp")?,
                }
                writeln!(f)?;
            }
            match &b.term {
                None => writeln!(f, "  <no terminator>")?,
                Some(Term::Br(t, args)) => {
                    write!(f, "  br {t}(")?;
                    for (i, a) in args.iter().enumerate() {
                        write!(f, "{}{a}", if i > 0 { ", " } else { "" })?;
                    }
                    writeln!(f, ")")?
                }
                Some(Term::BrIf { cond, then, els }) => {
                    writeln!(f, "  brif {cond}, {then}, {els}")?
                }
                Some(Term::Exit { kind, state }) => {
                    match kind {
                        ExitKind::Direct { target, backedge } => write!(
                            f,
                            "  exit_direct {target:#x}{}",
                            if *backedge { " backedge" } else { "" }
                        )?,
                        ExitKind::Indirect(t) => write!(f, "  exit_indirect {t}")?,
                        ExitKind::CallDirect {
                            target,
                            ret_pc,
                            ret,
                            backedge,
                        } => write!(
                            f,
                            "  call_direct {target:#x} ret={ret_pc:#x}({ret}){}",
                            if *backedge { " backedge" } else { "" }
                        )?,
                        ExitKind::CallIndirect {
                            target,
                            ret_pc,
                            ret,
                        } => write!(f, "  call_indirect {target} ret={ret_pc:#x}({ret})")?,
                        ExitKind::Ret(t) => write!(f, "  ret_guest {t}")?,
                        ExitKind::Trap { kind, pc } => {
                            write!(f, "  trap ")?;
                            lower_name(kind, f)?;
                            write!(f, " {pc:#x}")?
                        }
                        ExitKind::RepString {
                            op,
                            ty,
                            ord,
                            pc,
                            next_ip,
                            gapped,
                        } => {
                            let op_name = match op {
                                RepStringOp::Movs => "rep_movs",
                                RepStringOp::Stos => "rep_stos",
                                RepStringOp::Cmps { repne: false } => "repe_cmps",
                                RepStringOp::Cmps { repne: true } => "repne_cmps",
                                RepStringOp::Scas { repne: false } => "repe_scas",
                                RepStringOp::Scas { repne: true } => "repne_scas",
                            };
                            write!(f, "  {op_name}.{ty}.")?;
                            lower_name(ord, f)?;
                            if *gapped {
                                write!(f, ".gap")?;
                            }
                            write!(f, " {pc:#x} -> {next_ip:#x}")?
                        }
                    }
                    write!(f, " [")?;
                    let mut first = true;
                    for (i, &v) in state.gpr.iter().enumerate() {
                        // Unchanged registers print nothing.
                        let Some(v) = v else { continue };
                        if self.op(v) == Op::GetReg(Gpr(i as u8)) {
                            continue;
                        }
                        write!(f, "{}{}={v}", if first { "" } else { " " }, Gpr::NAMES[i])?;
                        first = false;
                    }
                    for (i, &v) in state.xmm.iter().enumerate() {
                        if let Some(v) = v
                            && self.op(v) != Op::GetXmm(i as u8)
                        {
                            write!(f, "{}xmm{i}={v}", if first { "" } else { " " })?;
                            first = false;
                        }
                    }
                    for (i, &v) in state.ymm_hi.iter().enumerate() {
                        if let Some(v) = v
                            && self.op(v) != Op::GetYmmHi(i as u8)
                        {
                            write!(f, "{}ymm_hi{i}={v}", if first { "" } else { " " })?;
                            first = false;
                        }
                    }
                    for (p, &v) in state.x87.iter().enumerate() {
                        if let Some(v) = v
                            && self.op(v) != Op::GetX87Home(p as u8)
                        {
                            write!(f, "{}st.phys{p}={v}", if first { "" } else { " " })?;
                            first = false;
                        }
                    }
                    match state.flags {
                        None => write!(f, "{}flags=dead", if first { "" } else { " " })?,
                        Some(fl) if self.op(fl) != Op::GetFlags => {
                            write!(f, "{}flags={fl}", if first { "" } else { " " })?;
                        }
                        Some(_) => {}
                    }
                    writeln!(f, "]")?
                }
            }
        }
        Ok(())
    }
}
