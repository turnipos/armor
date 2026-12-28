use super::*;
use std::string::String;
use std::vec::Vec;

/// `llvm-mc`, if installed (`ARMOR_LLVM_MC` overrides the Homebrew path).
pub fn llvm_mc() -> Option<String> {
    let p = std::env::var("ARMOR_LLVM_MC")
        .unwrap_or_else(|_| "/opt/homebrew/opt/llvm/bin/llvm-mc".into());
    std::path::Path::new(&p).exists().then_some(p)
}

/// Disassemble words with llvm-mc; one normalised line per word.
pub fn disassemble(words: &[u32]) -> Option<Vec<String>> {
    use std::io::Write;
    let mc = llvm_mc()?;
    let mut child = std::process::Command::new(mc)
        .args([
            "--disassemble",
            "-triple=aarch64",
            "-mattr=+v8.7a,+rcpc-immo,+flagm,+altnzcv,+fptoint,+lse,+aes,+sha2",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    let mut input = String::new();
    for w in words {
        for b in w.to_le_bytes() {
            input += &std::format!("0x{b:02x} ");
        }
        input += "\n";
    }
    child.stdin.take()?.write_all(input.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.trim().is_empty(), "llvm-mc: {err}");
    Some(
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('.'))
            .map(|l| {
                l.split("//")
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase()
            })
            .collect(),
    )
}

fn x(n: u8) -> PReg {
    PReg::x(n)
}

fn v(n: u8) -> PReg {
    PReg::v(n)
}

const ZR: PReg = PReg::ZR;
const SP: PReg = PReg::SP;

#[test]
fn encodings_match_llvm_mc() {
    use Inst::*;
    let alu = |op, sz, rd, rn, rm, shift, amt| Alu {
        op,
        sz,
        rd,
        rn,
        rm,
        shift,
        amt,
    };
    let bf = |op, sz, rd, rn, immr, imms| Bitfield {
        op,
        sz,
        rd,
        rn,
        immr,
        imms,
    };
    let ld = |sz, rt, rn, off, acq| Ld {
        sz,
        rt,
        rn,
        off,
        acq,
    };
    let st = |sz, rt, rn, off, rel| St {
        sz,
        rt,
        rn,
        off,
        rel,
    };
    // (instruction, byte offset it sits at, expected text). Label 0 is at byte 8.
    let cases: Vec<(Inst<PReg>, u32, &str)> = std::vec![
        (
            alu(AluOp::Add, Sz::X, x(0), x(1), x(2), Shift::Lsl, 0),
            0,
            "add x0, x1, x2"
        ),
        (
            alu(AluOp::Add, Sz::X, x(0), x(1), x(2), Shift::Lsl, 3),
            0,
            "add x0, x1, x2, lsl #3"
        ),
        (
            alu(AluOp::Subs, Sz::X, ZR, x(1), x(2), Shift::Lsl, 0),
            0,
            "cmp x1, x2"
        ),
        (
            alu(AluOp::Subs, Sz::W, ZR, x(1), x(2), Shift::Lsl, 24),
            0,
            "cmp w1, w2, lsl #24"
        ),
        (
            alu(AluOp::Adds, Sz::W, ZR, x(3), x(4), Shift::Lsl, 24),
            0,
            "cmn w3, w4, lsl #24"
        ),
        (
            alu(AluOp::Adds, Sz::X, x(8), x(8), x(27), Shift::Lsl, 0),
            0,
            "adds x8, x8, x27"
        ),
        (
            alu(AluOp::Ands, Sz::X, ZR, x(5), x(5), Shift::Lsl, 0),
            0,
            "tst x5, x5"
        ),
        (
            alu(AluOp::Orr, Sz::X, x(0), ZR, x(9), Shift::Lsl, 0),
            0,
            "mov x0, x9"
        ),
        (
            alu(AluOp::Orr, Sz::W, x(0), ZR, x(9), Shift::Lsl, 0),
            0,
            "mov w0, w9"
        ),
        (
            alu(AluOp::Orn, Sz::X, x(0), ZR, x(9), Shift::Lsl, 0),
            0,
            "mvn x0, x9"
        ),
        (
            alu(AluOp::Sub, Sz::X, x(0), ZR, x(9), Shift::Lsl, 0),
            0,
            "neg x0, x9"
        ),
        (
            alu(AluOp::Eor, Sz::W, x(1), x(2), x(3), Shift::Lsr, 4),
            0,
            "eor w1, w2, w3, lsr #4"
        ),
        (
            alu(AluOp::Orr, Sz::X, x(1), x(2), x(3), Shift::Ror, 5),
            0,
            "orr x1, x2, x3, ror #5"
        ),
        (
            alu(AluOp::Bic, Sz::X, x(1), x(2), x(3), Shift::Lsl, 0),
            0,
            "bic x1, x2, x3"
        ),
        (
            alu(AluOp::Eon, Sz::X, x(1), x(2), x(3), Shift::Asr, 1),
            0,
            "eon x1, x2, x3, asr #1"
        ),
        (
            alu(AluOp::Bics, Sz::W, x(1), x(2), x(3), Shift::Lsl, 0),
            0,
            "bics w1, w2, w3"
        ),
        (
            AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x(0),
                rn: SP,
                imm12: 0,
                lsl12: false
            },
            0,
            "mov x0, sp"
        ),
        (
            AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: SP,
                rn: x(16),
                imm12: 0,
                lsl12: false
            },
            0,
            "mov sp, x16"
        ),
        (
            AddImm {
                op: AddOp::Sub,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                imm12: 4095,
                lsl12: false
            },
            0,
            "sub x1, x2, #4095"
        ),
        (
            AddImm {
                op: AddOp::Subs,
                sz: Sz::W,
                rd: ZR,
                rn: x(3),
                imm12: 1,
                lsl12: false
            },
            0,
            "cmp w3, #1"
        ),
        (
            AddImm {
                op: AddOp::Adds,
                sz: Sz::X,
                rd: x(6),
                rn: x(7),
                imm12: 2,
                lsl12: false
            },
            0,
            "adds x6, x7, #2"
        ),
        (
            AddImm {
                op: AddOp::Add,
                sz: Sz::X,
                rd: x(4),
                rn: x(5),
                imm12: 1,
                lsl12: true
            },
            0,
            "add x4, x5, #1, lsl #12"
        ),
        (
            LogImm {
                op: LogOp::And,
                sz: Sz::W,
                rd: x(0),
                rn: x(1),
                imm: 0xff
            },
            0,
            "and w0, w1, #0xff"
        ),
        (
            LogImm {
                op: LogOp::Orr,
                sz: Sz::X,
                rd: x(0),
                rn: ZR,
                imm: 0x5555_5555_5555_5555
            },
            0,
            "mov x0, #6148914691236517205"
        ),
        (
            LogImm {
                op: LogOp::Eor,
                sz: Sz::W,
                rd: x(2),
                rn: x(2),
                imm: 1
            },
            0,
            "eor w2, w2, #0x1"
        ),
        (
            LogImm {
                op: LogOp::Ands,
                sz: Sz::X,
                rd: ZR,
                rn: x(3),
                imm: 0x80
            },
            0,
            "tst x3, #0x80"
        ),
        (
            LogImm {
                op: LogOp::And,
                sz: Sz::X,
                rd: x(3),
                rn: x(3),
                imm: 0xffff_ffff_0000_0000
            },
            0,
            "and x3, x3, #0xffffffff00000000"
        ),
        (
            MovWide {
                op: MovOp::Z,
                sz: Sz::X,
                rd: x(1),
                imm16: 0x1234,
                hw: 0
            },
            0,
            "mov x1, #4660"
        ),
        (
            MovWide {
                op: MovOp::K,
                sz: Sz::X,
                rd: x(1),
                imm16: 0xbeef,
                hw: 1
            },
            0,
            "movk x1, #48879, lsl #16"
        ),
        (
            MovWide {
                op: MovOp::K,
                sz: Sz::X,
                rd: x(1),
                imm16: 3,
                hw: 3
            },
            0,
            "movk x1, #3, lsl #48"
        ),
        (
            MovWide {
                op: MovOp::N,
                sz: Sz::W,
                rd: x(2),
                imm16: 0,
                hw: 0
            },
            0,
            "mov w2, #-1"
        ),
        (
            bf(BfOp::Ubfm, Sz::W, x(1), x(2), 8, 7),
            0,
            "lsl w1, w2, #24"
        ),
        (
            bf(BfOp::Ubfm, Sz::X, x(1), x(2), 4, 63),
            0,
            "lsr x1, x2, #4"
        ),
        (
            bf(BfOp::Sbfm, Sz::X, x(1), x(2), 63, 63),
            0,
            "asr x1, x2, #63"
        ),
        (
            bf(BfOp::Ubfm, Sz::X, x(1), x(2), 7, 7),
            0,
            "ubfx x1, x2, #7, #1"
        ),
        (
            bf(BfOp::Bfm, Sz::X, x(8), x(9), 56, 7),
            0,
            "bfi x8, x9, #8, #8"
        ),
        (
            bf(BfOp::Bfm, Sz::X, x(8), x(9), 0, 15),
            0,
            "bfxil x8, x9, #0, #16"
        ),
        (bf(BfOp::Sbfm, Sz::X, x(1), x(2), 0, 31), 0, "sxtw x1, w2"),
        (bf(BfOp::Ubfm, Sz::W, x(1), x(2), 0, 7), 0, "uxtb w1, w2"),
        (bf(BfOp::Ubfm, Sz::W, x(1), x(2), 0, 15), 0, "uxth w1, w2"),
        (bf(BfOp::Sbfm, Sz::X, x(1), x(2), 0, 7), 0, "sxtb x1, w2"),
        (bf(BfOp::Sbfm, Sz::W, x(1), x(2), 0, 15), 0, "sxth w1, w2"),
        (
            bf(BfOp::Sbfm, Sz::X, x(1), x(2), 4, 11),
            0,
            "sbfx x1, x2, #4, #8"
        ),
        (
            Extr {
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(2),
                lsb: 3
            },
            0,
            "ror x1, x2, #3"
        ),
        (
            Extr {
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3),
                lsb: 3
            },
            0,
            "extr w1, w2, w3, #3"
        ),
        (
            ShiftV {
                op: Shift::Lsl,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "lsl x1, x2, x3"
        ),
        (
            ShiftV {
                op: Shift::Lsr,
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "lsr w1, w2, w3"
        ),
        (
            ShiftV {
                op: Shift::Asr,
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "asr w1, w2, w3"
        ),
        (
            ShiftV {
                op: Shift::Ror,
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "ror w1, w2, w3"
        ),
        (
            MulAdd {
                sub: false,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3),
                ra: ZR
            },
            0,
            "mul x1, x2, x3"
        ),
        (
            MulAdd {
                sub: true,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3),
                ra: x(4)
            },
            0,
            "msub x1, x2, x3, x4"
        ),
        (
            MulAdd {
                sub: false,
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3),
                ra: x(4)
            },
            0,
            "madd w1, w2, w3, w4"
        ),
        (
            MulHi {
                signed: false,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "umulh x1, x2, x3"
        ),
        (
            MulHi {
                signed: true,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "smulh x1, x2, x3"
        ),
        (
            Div {
                signed: false,
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "udiv w1, w2, w3"
        ),
        (
            Div {
                signed: true,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "sdiv x1, x2, x3"
        ),
        (
            Crc32c {
                size: 0,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "crc32cb w1, w2, w3"
        ),
        (
            Crc32c {
                size: 1,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "crc32ch w1, w2, w3"
        ),
        (
            Crc32c {
                size: 2,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "crc32cw w1, w2, w3"
        ),
        (
            Crc32c {
                size: 3,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "crc32cx w1, w2, x3"
        ),
        (
            Crc32c {
                size: 2,
                rd: x(30),
                rn: ZR,
                rm: x(28)
            },
            0,
            "crc32cw w30, wzr, w28"
        ),
        (
            Csel {
                op: CsOp::Csel,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3),
                cond: Cond::Eq
            },
            0,
            "csel x1, x2, x3, eq"
        ),
        (
            CcmpImm {
                sz: Sz::W,
                rn: ZR,
                imm5: 0,
                nzcv: 4,
                cond: Cond::Vc,
            },
            0,
            "ccmp wzr, #0, #4, vc"
        ),
        (
            CcmpImm {
                sz: Sz::X,
                rn: x(5),
                imm5: 17,
                nzcv: 0b1010,
                cond: Cond::Ne,
            },
            0,
            "ccmp x5, #17, #10, ne"
        ),
        (
            VShift {
                op: VSh::Rshrn,
                esz: 1,
                q: false,
                rd: v(2),
                rn: v(3),
                amt: 15,
            },
            0,
            "rshrn v2.4h, v3.4s, #15"
        ),
        (
            VShift {
                op: VSh::Rshrn,
                esz: 1,
                q: true,
                rd: v(2),
                rn: v(4),
                amt: 15,
            },
            0,
            "rshrn2 v2.8h, v4.4s, #15"
        ),
        (
            Csel {
                op: CsOp::Csinc,
                sz: Sz::W,
                rd: x(1),
                rn: ZR,
                rm: ZR,
                cond: Cond::Ne
            },
            0,
            "cset w1, eq"
        ),
        (
            Csel {
                op: CsOp::Csinv,
                sz: Sz::X,
                rd: x(1),
                rn: ZR,
                rm: ZR,
                cond: Cond::Lo
            },
            0,
            "csetm x1, hs"
        ),
        (
            Csel {
                op: CsOp::Csneg,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3),
                cond: Cond::Gt
            },
            0,
            "csneg x1, x2, x3, gt"
        ),
        (
            Carry {
                op: CarryOp::Adc,
                sz: Sz::X,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "adc x1, x2, x3"
        ),
        (
            Carry {
                op: CarryOp::Sbcs,
                sz: Sz::W,
                rd: x(1),
                rn: x(2),
                rm: x(3)
            },
            0,
            "sbcs w1, w2, w3"
        ),
        (
            Unary {
                op: Un1::Rev,
                sz: Sz::X,
                rd: x(1),
                rn: x(2)
            },
            0,
            "rev x1, x2"
        ),
        (
            Unary {
                op: Un1::Rev,
                sz: Sz::W,
                rd: x(1),
                rn: x(2)
            },
            0,
            "rev w1, w2"
        ),
        (
            Unary {
                op: Un1::Rev16,
                sz: Sz::W,
                rd: x(1),
                rn: x(2)
            },
            0,
            "rev16 w1, w2"
        ),
        (
            Unary {
                op: Un1::Rev32,
                sz: Sz::X,
                rd: x(1),
                rn: x(2)
            },
            0,
            "rev32 x1, x2"
        ),
        (
            Unary {
                op: Un1::Clz,
                sz: Sz::X,
                rd: x(1),
                rn: x(2)
            },
            0,
            "clz x1, x2"
        ),
        (
            Unary {
                op: Un1::Rbit,
                sz: Sz::W,
                rd: x(1),
                rn: x(2)
            },
            0,
            "rbit w1, w2"
        ),
        (Cfinv, 0, "cfinv"),
        (
            Rmif {
                rn: x(1),
                rot: 63,
                mask: 2
            },
            0,
            "rmif x1, #63, #2"
        ),
        (MrsNzcv { rd: x(1) }, 0, "mrs x1, nzcv"),
        (
            LdAcq {
                sz: MSz::W,
                rt: x(1),
                rn: x(9),
                rcpc: true,
            },
            0,
            "ldapr w1, [x9]",
        ),
        (
            LdAcq {
                sz: MSz::B,
                rt: x(1),
                rn: x(9),
                rcpc: false,
            },
            0,
            "ldarb w1, [x9]",
        ),
        (
            LdAcq {
                sz: MSz::X,
                rt: x(1),
                rn: x(9),
                rcpc: false,
            },
            0,
            "ldar x1, [x9]",
        ),
        (
            StRel {
                sz: MSz::H,
                rt: x(1),
                rn: x(9),
            },
            0,
            "stlrh w1, [x9]",
        ),
        (
            StRel {
                sz: MSz::X,
                rt: x(1),
                rn: x(9),
            },
            0,
            "stlr x1, [x9]",
        ),
        (
            Ldaxp {
                rt: x(16),
                rt2: x(17),
                rn: x(9),
            },
            0,
            "ldaxp x16, x17, [x9]",
        ),
        (
            Stlxp {
                rs: x(10),
                rt: x(16),
                rt2: x(17),
                rn: x(9),
            },
            0,
            "stlxp w10, x16, x17, [x9]",
        ),
        (
            MrsSys {
                rd: x(3),
                reg: SysReg::Cntvct,
            },
            0,
            "mrs x3, cntvct_el0",
        ),
        (
            MrsSys {
                rd: x(4),
                reg: SysReg::Cntfrq,
            },
            0,
            "mrs x4, cntfrq_el0",
        ),
        (MsrNzcv { rn: x(1) }, 0, "msr nzcv, x1"),
        (ld(MSz::B, x(1), x(2), -4, true), 0, "ldapurb w1, [x2, #-4]"),
        (ld(MSz::X, x(1), x(2), 0, true), 0, "ldapur x1, [x2]"),
        (
            ld(MSz::H, x(1), x(2), 255, true),
            0,
            "ldapurh w1, [x2, #255]"
        ),
        (
            ld(MSz::W, x(1), x(2), -256, true),
            0,
            "ldapur w1, [x2, #-256]"
        ),
        (ld(MSz::X, x(1), x(28), 8, false), 0, "ldr x1, [x28, #8]"),
        (
            ld(MSz::B, x(1), x(28), 200, false),
            0,
            "ldrb w1, [x28, #200]"
        ),
        (ld(MSz::W, x(1), x(2), -4, false), 0, "ldur w1, [x2, #-4]"),
        (ld(MSz::X, x(1), x(2), 3, false), 0, "ldur x1, [x2, #3]"),
        (
            st(MSz::H, x(1), x(2), 255, true),
            0,
            "stlurh w1, [x2, #255]"
        ),
        (st(MSz::X, x(1), x(2), -8, true), 0, "stlur x1, [x2, #-8]"),
        (st(MSz::X, x(1), SP, 16, false), 0, "str x1, [sp, #16]"),
        (
            st(MSz::B, ZR, x(28), 201, false),
            0,
            "strb wzr, [x28, #201]"
        ),
        (
            LdpW {
                rt: x(16),
                rt2: x(17),
                rn: x(20),
                off: 4
            },
            0,
            "ldp w16, w17, [x20, #4]"
        ),
        (
            LdpX {
                rt: x(19),
                rt2: x(20),
                rn: SP,
                off: 16
            },
            0,
            "ldp x19, x20, [sp, #16]"
        ),
        (
            StpX {
                rt: x(29),
                rt2: x(30),
                rn: SP,
                off: 0
            },
            0,
            "stp x29, x30, [sp]"
        ),
        (
            StpXPost {
                rt: x(9),
                rt2: x(10),
                rn: x(23),
                off: 16
            },
            0,
            "stp x9, x10, [x23], #16"
        ),
        (
            StpD {
                d1: 8,
                d2: 9,
                rn: SP,
                off: 96
            },
            0,
            "stp d8, d9, [sp, #96]"
        ),
        (
            LdpD {
                d1: 14,
                d2: 15,
                rn: SP,
                off: -16
            },
            0,
            "ldp d14, d15, [sp, #-16]"
        ),
        (
            StpQ {
                rt: v(0),
                rt2: v(1),
                rn: x(28),
                off: 224
            },
            0,
            "stp q0, q1, [x28, #224]"
        ),
        (
            LdpQ {
                rt: v(14),
                rt2: v(15),
                rn: x(28),
                off: 448
            },
            0,
            "ldp q14, q15, [x28, #448]"
        ),
        (
            Atomic {
                op: AtOp::Swp,
                sz: MSz::X,
                rs: x(1),
                rt: x(2),
                rn: x(3)
            },
            0,
            "swpal x1, x2, [x3]"
        ),
        (
            Atomic {
                op: AtOp::Swp,
                sz: MSz::B,
                rs: x(1),
                rt: x(2),
                rn: x(3)
            },
            0,
            "swpalb w1, w2, [x3]"
        ),
        (
            Atomic {
                op: AtOp::Add,
                sz: MSz::W,
                rs: x(1),
                rt: x(2),
                rn: SP
            },
            0,
            "ldaddal w1, w2, [sp]"
        ),
        (
            Atomic {
                op: AtOp::Clr,
                sz: MSz::H,
                rs: x(1),
                rt: x(2),
                rn: x(3)
            },
            0,
            "ldclralh w1, w2, [x3]"
        ),
        (
            Atomic {
                op: AtOp::Eor,
                sz: MSz::X,
                rs: x(1),
                rt: x(2),
                rn: x(3)
            },
            0,
            "ldeoral x1, x2, [x3]"
        ),
        (
            Atomic {
                op: AtOp::Set,
                sz: MSz::B,
                rs: ZR,
                rt: x(2),
                rn: x(3)
            },
            0,
            "ldsetalb wzr, w2, [x3]"
        ),
        (
            Casal {
                sz: MSz::X,
                rs: x(1),
                rt: x(2),
                rn: x(3)
            },
            0,
            "casal x1, x2, [x3]"
        ),
        (
            Casal {
                sz: MSz::H,
                rs: x(1),
                rt: ZR,
                rn: SP
            },
            0,
            "casalh w1, wzr, [sp]"
        ),
        (Dmb(Barrier::Ish), 0, "dmb ish"),
        (Dmb(Barrier::IshLd), 0, "dmb ishld"),
        (Dmb(Barrier::IshSt), 0, "dmb ishst"),
        (Isb, 0, "isb"),
        (B(Label(0)), 0, "b #8"),
        (Bl(Label(0)), 0, "bl #8"),
        (Bcond(Cond::Ne, Label(0)), 12, "b.ne #-4"),
        (
            Cbz {
                nz: true,
                sz: Sz::W,
                rt: x(1),
                target: Label(0)
            },
            0,
            "cbnz w1, #8"
        ),
        (
            Cbz {
                nz: false,
                sz: Sz::X,
                rt: x(16),
                target: Label(0)
            },
            4,
            "cbz x16, #4"
        ),
        (Br(x(16)), 0, "br x16"),
        (Blr(x(16)), 0, "blr x16"),
        (Ret(PReg::LR), 0, "ret"),
        (
            Adr {
                rd: x(17),
                target: Label(0)
            },
            0,
            "adr x17, #8"
        ),
        (
            LdrLit {
                rd: x(16),
                target: Label(0)
            },
            0,
            "ldr x16, #8"
        ),
        (
            LdrLit {
                rd: x(16),
                target: Label(0)
            },
            16,
            "ldr x16, #-8"
        ),
        (
            Adr {
                rd: x(17),
                target: Label(0)
            },
            20,
            "adr x17, #-12"
        ),
        (Brk(1), 0, "brk #0x1"),
        (Nop, 0, "nop"),
        (
            LdQ {
                rt: v(3),
                rn: x(28),
                off: 224
            },
            0,
            "ldr q3, [x28, #224]"
        ),
        (
            StQ {
                rt: v(15),
                rn: x(28),
                off: 464
            },
            0,
            "str q15, [x28, #464]"
        ),
        (
            LdQ {
                rt: v(16),
                rn: x(2),
                off: -8
            },
            0,
            "ldur q16, [x2, #-8]"
        ),
        (
            StQ {
                rt: v(17),
                rn: x(2),
                off: 3
            },
            0,
            "stur q17, [x2, #3]"
        ),
        (
            LdD {
                rt: v(3),
                rn: x(28),
                off: 1648
            },
            0,
            "ldr d3, [x28, #1648]"
        ),
        (
            StD {
                rt: v(15),
                rn: x(28),
                off: 1704
            },
            0,
            "str d15, [x28, #1704]"
        ),
        (
            LdD {
                rt: v(16),
                rn: x(2),
                off: -8
            },
            0,
            "ldur d16, [x2, #-8]"
        ),
        (
            StD {
                rt: v(17),
                rn: x(2),
                off: 3
            },
            0,
            "stur d17, [x2, #3]"
        ),
        (
            LdS {
                rt: v(3),
                rn: x(28),
                off: 1652
            },
            0,
            "ldr s3, [x28, #1652]"
        ),
        (
            StS {
                rt: v(15),
                rn: x(28),
                off: 8
            },
            0,
            "str s15, [x28, #8]"
        ),
        (
            LdS {
                rt: v(16),
                rn: x(2),
                off: -4
            },
            0,
            "ldur s16, [x2, #-4]"
        ),
        (
            StS {
                rt: v(17),
                rn: x(2),
                off: 3
            },
            0,
            "stur s17, [x2, #3]"
        ),
        (
            VLogic {
                op: VLog::And,
                rd: v(1),
                rn: v(2),
                rm: v(3)
            },
            0,
            "and v1.16b, v2.16b, v3.16b"
        ),
        (
            VLogic {
                op: VLog::Bic,
                rd: v(1),
                rn: v(2),
                rm: v(3)
            },
            0,
            "bic v1.16b, v2.16b, v3.16b"
        ),
        (
            VLogic {
                op: VLog::Orr,
                rd: v(1),
                rn: v(2),
                rm: v(2)
            },
            0,
            "mov v1.16b, v2.16b"
        ),
        (
            VLogic {
                op: VLog::Eor,
                rd: v(31),
                rn: v(30),
                rm: v(0)
            },
            0,
            "eor v31.16b, v30.16b, v0.16b"
        ),
        (
            VAdd {
                sub: false,
                esz: 0,
                rd: v(1),
                rn: v(2),
                rm: v(3)
            },
            0,
            "add v1.16b, v2.16b, v3.16b"
        ),
        (
            VAdd {
                sub: true,
                esz: 1,
                rd: v(1),
                rn: v(2),
                rm: v(3)
            },
            0,
            "sub v1.8h, v2.8h, v3.8h"
        ),
        (
            VAdd {
                sub: false,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3)
            },
            0,
            "add v1.4s, v2.4s, v3.4s"
        ),
        (
            VAdd {
                sub: true,
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(3)
            },
            0,
            "sub v1.2d, v2.2d, v3.2d"
        ),
        (
            FmovToV {
                sz: Sz::W,
                rd: v(4),
                rn: x(5)
            },
            0,
            "fmov s4, w5"
        ),
        (
            FmovToV {
                sz: Sz::X,
                rd: v(4),
                rn: x(5)
            },
            0,
            "fmov d4, x5"
        ),
        (
            FmovFromV {
                sz: Sz::W,
                rd: x(5),
                rn: v(4)
            },
            0,
            "fmov w5, s4"
        ),
        (
            FmovFromV {
                sz: Sz::X,
                rd: x(5),
                rn: v(4)
            },
            0,
            "fmov x5, d4"
        ),
        (FmovD { rd: v(1), rn: v(2) }, 0, "fmov d1, d2"),
        (
            InsLane0 {
                esz: 2,
                rd: v(1),
                rn: v(2)
            },
            0,
            "mov v1.s[0], v2.s[0]"
        ),
        (
            InsLane0 {
                esz: 3,
                rd: v(1),
                rn: v(2)
            },
            0,
            "mov v1.d[0], v2.d[0]"
        ),
    ];
    let v3 = |op, esz| V3 {
        op,
        esz,
        rd: v(1),
        rn: v(2),
        rm: v(3),
    };
    let v2 = |op, esz, q| V2 {
        op,
        esz,
        q,
        rd: v(1),
        rn: v(2),
    };
    let sh = |op, esz, q, amt| VShift {
        op,
        esz,
        q,
        rd: v(1),
        rn: v(2),
        amt,
    };
    let more: Vec<(Inst<PReg>, u32, &str)> = std::vec![
        (v3(V3Op::Fadd, 2), 0, "fadd v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Fsub, 3), 0, "fsub v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Fmul, 2), 0, "fmul v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Fdiv, 3), 0, "fdiv v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Fmax, 2), 0, "fmax v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Fmin, 3), 0, "fmin v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Fcmeq, 2), 0, "fcmeq v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Fcmge, 3), 0, "fcmge v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Fcmgt, 2), 0, "fcmgt v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Add, 0), 0, "add v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Sub, 3), 0, "sub v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Cmeq, 1), 0, "cmeq v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Cmtst, 2), 0, "cmtst v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Cmgt, 0), 0, "cmgt v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Cmge, 2), 0, "cmge v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Cmhi, 3), 0, "cmhi v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Cmhs, 2), 0, "cmhs v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Smax, 1), 0, "smax v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Smin, 1), 0, "smin v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Umax, 0), 0, "umax v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Umin, 0), 0, "umin v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Sqadd, 0), 0, "sqadd v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Uqadd, 1), 0, "uqadd v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Sqsub, 1), 0, "sqsub v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Uqsub, 0), 0, "uqsub v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Mul, 1), 0, "mul v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Urhadd, 0), 0, "urhadd v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Uabd, 0), 0, "uabd v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Sshl, 1), 0, "sshl v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Ushl, 3), 0, "ushl v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Addp, 2), 0, "addp v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Uzp1, 1), 0, "uzp1 v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Uzp2, 1), 0, "uzp2 v1.8h, v2.8h, v3.8h"),
        (v3(V3Op::Zip1, 0), 0, "zip1 v1.16b, v2.16b, v3.16b"),
        (v3(V3Op::Zip2, 3), 0, "zip2 v1.2d, v2.2d, v3.2d"),
        (v3(V3Op::Trn1, 2), 0, "trn1 v1.4s, v2.4s, v3.4s"),
        (v3(V3Op::Trn2, 2), 0, "trn2 v1.4s, v2.4s, v3.4s"),
        (
            FcmScalar {
                op: V3Op::Fcmeq,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fcmeq s1, s2, s3",
        ),
        (
            FcmScalar {
                op: V3Op::Fcmgt,
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fcmgt d1, d2, d3",
        ),
        (
            FcmScalar {
                op: V3Op::Fcmge,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fcmge s1, s2, s3",
        ),
        (v2(V2Op::Not, 0, true), 0, "mvn v1.16b, v2.16b"),
        (v2(V2Op::Cmeq0, 2, true), 0, "cmeq v1.4s, v2.4s, #0"),
        (v2(V2Op::Cmlt0, 0, true), 0, "cmlt v1.16b, v2.16b, #0"),
        (v2(V2Op::Fsqrt, 2, true), 0, "fsqrt v1.4s, v2.4s"),
        (v2(V2Op::Fsqrt, 3, true), 0, "fsqrt v1.2d, v2.2d"),
        (v2(V2Op::Frecpe, 2, true), 0, "frecpe v1.4s, v2.4s"),
        (v2(V2Op::Frsqrte, 2, true), 0, "frsqrte v1.4s, v2.4s"),
        (v2(V2Op::Scvtf, 2, true), 0, "scvtf v1.4s, v2.4s"),
        (v2(V2Op::Scvtf, 3, true), 0, "scvtf v1.2d, v2.2d"),
        (v2(V2Op::Fcvtzs, 2, true), 0, "fcvtzs v1.4s, v2.4s"),
        (v2(V2Op::Fcvtzs, 3, true), 0, "fcvtzs v1.2d, v2.2d"),
        (v2(V2Op::Frint32x, 2, true), 0, "frint32x v1.4s, v2.4s"),
        (v2(V2Op::Frint32z, 3, true), 0, "frint32z v1.2d, v2.2d"),
        (v2(V2Op::Frintn, 2, true), 0, "frintn v1.4s, v2.4s"),
        (v2(V2Op::Frintm, 3, true), 0, "frintm v1.2d, v2.2d"),
        (v2(V2Op::Frintp, 2, true), 0, "frintp v1.4s, v2.4s"),
        (v2(V2Op::Frintz, 3, true), 0, "frintz v1.2d, v2.2d"),
        (v2(V2Op::Frintx, 2, true), 0, "frintx v1.4s, v2.4s"),
        (v2(V2Op::Frinti, 3, true), 0, "frinti v1.2d, v2.2d"),
        (v2(V2Op::Fcvtl, 3, false), 0, "fcvtl v1.2d, v2.2s"),
        (v2(V2Op::Fcvtn, 2, false), 0, "fcvtn v1.2s, v2.2d"),
        (v2(V2Op::Xtn, 2, false), 0, "xtn v1.2s, v2.2d"),
        (v2(V2Op::Sqxtn, 0, false), 0, "sqxtn v1.8b, v2.8h"),
        (v2(V2Op::Sqxtn, 0, true), 0, "sqxtn2 v1.16b, v2.8h"),
        (v2(V2Op::Sqxtn, 1, true), 0, "sqxtn2 v1.8h, v2.4s"),
        (v2(V2Op::Sqxtun, 0, false), 0, "sqxtun v1.8b, v2.8h"),
        (v2(V2Op::Uaddlp, 0, true), 0, "uaddlp v1.8h, v2.16b"),
        (v2(V2Op::Uaddlp, 2, true), 0, "uaddlp v1.2d, v2.4s"),
        (v2(V2Op::Umaxv, 2, true), 0, "umaxv s1, v2.4s"),
        (v2(V2Op::Umaxv, 0, true), 0, "umaxv b1, v2.16b"),
        (v2(V2Op::Uminv, 0, true), 0, "uminv b1, v2.16b"),
        (v2(V2Op::Uminv, 2, true), 0, "uminv s1, v2.4s"),
        (v2(V2Op::Cnt, 0, false), 0, "cnt v1.8b, v2.8b"),
        (v2(V2Op::Cnt, 0, true), 0, "cnt v1.16b, v2.16b"),
        (v2(V2Op::Addv, 0, false), 0, "addv b1, v2.8b"),
        (v2(V2Op::Addv, 0, true), 0, "addv b1, v2.16b"),
        (v2(V2Op::Addv, 2, true), 0, "addv s1, v2.4s"),
        (sh(VSh::Shl, 2, true, 1), 0, "shl v1.4s, v2.4s, #1"),
        (sh(VSh::Shl, 3, true, 63), 0, "shl v1.2d, v2.2d, #63"),
        (sh(VSh::Ushr, 2, true, 8), 0, "ushr v1.4s, v2.4s, #8"),
        (sh(VSh::Ushr, 0, true, 7), 0, "ushr v1.16b, v2.16b, #7"),
        (sh(VSh::Sshr, 1, true, 16), 0, "sshr v1.8h, v2.8h, #16"),
        (sh(VSh::Usra, 1, true, 7), 0, "usra v1.8h, v2.8h, #7"),
        (sh(VSh::Usra, 3, true, 28), 0, "usra v1.2d, v2.2d, #28"),
        (sh(VSh::Sshll, 2, false, 0), 0, "sshll v1.2d, v2.2s, #0"),
        (sh(VSh::Ushll, 0, true, 3), 0, "ushll2 v1.8h, v2.16b, #3"),
        (
            MulL {
                signed: true,
                esz: 1,
                q: false,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "smull v1.4s, v2.4h, v3.4h",
        ),
        (
            MulL {
                signed: false,
                esz: 2,
                q: true,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "umull2 v1.2d, v2.4s, v3.4s",
        ),
        (
            Movi {
                rd: v(1),
                imm: 0xffff_ffff,
                q: false,
            },
            0,
            "movi d1, #0x000000ffffffff",
        ),
        (
            Movi {
                rd: v(1),
                imm: u64::MAX,
                q: true,
            },
            0,
            "movi v1.2d, #0xffffffffffffffff",
        ),
        (
            Movi {
                rd: v(1),
                imm: 0,
                q: true,
            },
            0,
            "movi v1.2d, #0000000000000000",
        ),
        (
            InsElem {
                esz: 2,
                rd: v(1),
                di: 3,
                rn: v(2),
                si: 1,
            },
            0,
            "mov v1.s[3], v2.s[1]",
        ),
        (
            InsElem {
                esz: 1,
                rd: v(1),
                di: 7,
                rn: v(2),
                si: 0,
            },
            0,
            "mov v1.h[7], v2.h[0]",
        ),
        (
            InsElem {
                esz: 3,
                rd: v(1),
                di: 0,
                rn: v(2),
                si: 1,
            },
            0,
            "mov v1.d[0], v2.d[1]",
        ),
        (
            InsGpr {
                esz: 3,
                rd: v(1),
                di: 1,
                rn: x(5),
            },
            0,
            "mov v1.d[1], x5",
        ),
        (
            InsGpr {
                esz: 1,
                rd: v(1),
                di: 6,
                rn: x(5),
            },
            0,
            "mov v1.h[6], w5",
        ),
        (
            Umov {
                esz: 3,
                rd: x(5),
                rn: v(1),
                si: 1,
            },
            0,
            "mov x5, v1.d[1]",
        ),
        (
            Umov {
                esz: 0,
                rd: x(5),
                rn: v(1),
                si: 8,
            },
            0,
            "umov w5, v1.b[8]",
        ),
        (
            Umov {
                esz: 1,
                rd: x(5),
                rn: v(1),
                si: 3,
            },
            0,
            "umov w5, v1.h[3]",
        ),
        (
            DupGpr {
                esz: 1,
                rd: v(1),
                rn: x(5),
            },
            0,
            "dup v1.8h, w5",
        ),
        (
            DupGpr {
                esz: 3,
                rd: v(1),
                rn: x(5),
            },
            0,
            "dup v1.2d, x5",
        ),
        (
            DupElem {
                esz: 2,
                rd: v(1),
                rn: v(2),
                si: 3,
            },
            0,
            "dup v1.4s, v2.s[3]",
        ),
        (
            DupElem {
                esz: 1,
                rd: v(1),
                rn: v(2),
                si: 5,
            },
            0,
            "dup v1.8h, v2.h[5]",
        ),
        (
            FMulElem {
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
                lane: 0,
            },
            0,
            "fmul v1.4s, v2.4s, v3.s[0]",
        ),
        (
            FMulElem {
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(20),
                lane: 3,
            },
            0,
            "fmul v1.4s, v2.4s, v20.s[3]",
        ),
        (
            FMulElem {
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(20),
                lane: 1,
            },
            0,
            "fmul v1.2d, v2.2d, v20.d[1]",
        ),
        (
            Ext {
                rd: v(1),
                rn: v(2),
                rm: v(3),
                idx: 5,
            },
            0,
            "ext v1.16b, v2.16b, v3.16b, #5",
        ),
        (
            Tbl {
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "tbl v1.16b, { v2.16b }, v3.16b",
        ),
        (
            FScalar2 {
                op: FS2::Add,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fadd s1, s2, s3",
        ),
        (
            FScalar2 {
                op: FS2::Sub,
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fsub d1, d2, d3",
        ),
        (
            FScalar2 {
                op: FS2::Mul,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fmul s1, s2, s3",
        ),
        (
            FScalar2 {
                op: FS2::Div,
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fdiv d1, d2, d3",
        ),
        (
            FScalar2 {
                op: FS2::Max,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fmax s1, s2, s3",
        ),
        (
            FScalar2 {
                op: FS2::Min,
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(3),
            },
            0,
            "fmin d1, d2, d3",
        ),
        (
            FScalar1 {
                op: FS1::Abs,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "fabs d1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Neg,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "fneg d1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Sqrt,
                esz: 2,
                merge: true,
                rd: v(1),
                rn: v(2),
            },
            0,
            "fsqrt s1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Cvt,
                esz: 2,
                merge: true,
                rd: v(1),
                rn: v(2),
            },
            0,
            "fcvt d1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Cvt,
                esz: 3,
                merge: true,
                rd: v(1),
                rn: v(2),
            },
            0,
            "fcvt s1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Frintn,
                esz: 2,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frintn s1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Frintp,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frintp d1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Frintm,
                esz: 2,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frintm s1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Frintz,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frintz d1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Frintx,
                esz: 2,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frintx s1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Frinti,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frinti d1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Frint32z,
                esz: 2,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frint32z s1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Frint32x,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frint32x d1, d2",
        ),
        (
            FScalar1 {
                op: FS1::Frint64z,
                esz: 2,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frint64z s1, s2",
        ),
        (
            FScalar1 {
                op: FS1::Frint64x,
                esz: 3,
                merge: false,
                rd: v(1),
                rn: v(2),
            },
            0,
            "frint64x d1, d2",
        ),
        (
            Scvtf {
                esz: 2,
                sz: Sz::W,
                merge: true,
                rd: v(1),
                rn: x(5),
            },
            0,
            "scvtf s1, w5",
        ),
        (
            Scvtf {
                esz: 3,
                sz: Sz::X,
                merge: true,
                rd: v(1),
                rn: x(5),
            },
            0,
            "scvtf d1, x5",
        ),
        (
            Fcvtzs {
                esz: 2,
                sz: Sz::X,
                rd: x(5),
                rn: v(1),
            },
            0,
            "fcvtzs x5, s1",
        ),
        (
            Fcvtzs {
                esz: 3,
                sz: Sz::W,
                rd: x(5),
                rn: v(1),
            },
            0,
            "fcvtzs w5, d1",
        ),
        (
            Fcmp {
                esz: 2,
                signal: false,
                rn: v(1),
                rm: v(2),
            },
            0,
            "fcmp s1, s2",
        ),
        (
            Fcmp {
                esz: 3,
                signal: true,
                rn: v(1),
                rm: v(2),
            },
            0,
            "fcmpe d1, d2",
        ),
        (
            Fcsel {
                esz: 2,
                rd: v(0),
                rn: v(1),
                rm: v(2),
                cond: Cond::Mi,
            },
            0,
            "fcsel s0, s1, s2, mi",
        ),
        (
            Fcsel {
                esz: 3,
                rd: v(16),
                rn: v(3),
                rm: v(4),
                cond: Cond::Gt,
            },
            0,
            "fcsel d16, d3, d4, gt",
        ),
        (
            Bsl {
                rd: v(16),
                rn: v(1),
                rm: v(2),
            },
            0,
            "bsl v16.16b, v1.16b, v2.16b",
        ),
        (
            Bit {
                rd: v(13),
                rn: v(17),
                rm: v(16),
            },
            0,
            "bit v13.16b, v17.16b, v16.16b",
        ),
        (
            Bif {
                rd: v(14),
                rn: v(17),
                rm: v(16),
            },
            0,
            "bif v14.16b, v17.16b, v16.16b",
        ),
        (Axflag, 0, "axflag"),
        (
            MrsFp {
                reg: FpReg::Fpcr,
                rd: x(9),
            },
            0,
            "mrs x9, fpcr",
        ),
        (
            MrsFp {
                reg: FpReg::Fpsr,
                rd: x(9),
            },
            0,
            "mrs x9, fpsr",
        ),
        (
            MsrFp {
                reg: FpReg::Fpcr,
                rn: x(9),
            },
            0,
            "msr fpcr, x9",
        ),
        (
            MsrFp {
                reg: FpReg::Fpsr,
                rn: ZR,
            },
            0,
            "msr fpsr, xzr",
        ),
        (
            V2 {
                op: V2Op::Rev64,
                esz: 2,
                q: true,
                rd: v(1),
                rn: v(16),
            },
            0,
            "rev64 v1.4s, v16.4s",
        ),
        (
            V2 {
                op: V2Op::Rev64,
                esz: 1,
                q: true,
                rd: v(2),
                rn: v(3),
            },
            0,
            "rev64 v2.8h, v3.8h",
        ),
        (
            V2 {
                op: V2Op::Rev64,
                esz: 0,
                q: true,
                rd: v(4),
                rn: v(5),
            },
            0,
            "rev64 v4.16b, v5.16b",
        ),
        (
            V2 {
                op: V2Op::Rev32,
                esz: 1,
                q: true,
                rd: v(2),
                rn: v(3),
            },
            0,
            "rev32 v2.8h, v3.8h",
        ),
        (
            V2 {
                op: V2Op::Rev32,
                esz: 0,
                q: true,
                rd: v(4),
                rn: v(5),
            },
            0,
            "rev32 v4.16b, v5.16b",
        ),
        (
            V2 {
                op: V2Op::Uqxtn,
                esz: 2,
                q: false,
                rd: v(16),
                rn: v(1),
            },
            0,
            "uqxtn v16.2s, v1.2d",
        ),
        (
            V2 {
                op: V2Op::Uqxtn,
                esz: 2,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "uqxtn2 v16.4s, v1.2d",
        ),
        (
            V2 {
                op: V2Op::Abs,
                esz: 0,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "abs v16.16b, v1.16b",
        ),
        (
            V2 {
                op: V2Op::Abs,
                esz: 1,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "abs v16.8h, v1.8h",
        ),
        (
            V2 {
                op: V2Op::Abs,
                esz: 2,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "abs v16.4s, v1.4s",
        ),
        (
            V2 {
                op: V2Op::Cmgt0,
                esz: 0,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "cmgt v16.16b, v1.16b, #0",
        ),
        (
            V2 {
                op: V2Op::Cmgt0,
                esz: 1,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "cmgt v16.8h, v1.8h, #0",
        ),
        (
            V2 {
                op: V2Op::Cmgt0,
                esz: 2,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "cmgt v16.4s, v1.4s, #0",
        ),
        (
            V2 {
                op: V2Op::Neg,
                esz: 0,
                q: true,
                rd: v(16),
                rn: v(16),
            },
            0,
            "neg v16.16b, v16.16b",
        ),
        (Movi32 { rd: v(17), imm: 32 }, 0, "movi v17.4s, #32",),
        (Movi32 { rd: v(17), imm: 64 }, 0, "movi v17.4s, #64",),
        (
            Movi8 {
                rd: v(17),
                imm: 0x8f
            },
            0,
            "movi v17.16b, #143"
        ),
        (
            Tbz {
                nz: false,
                rt: x(1),
                bit: 7,
                target: Label(0),
            },
            0,
            "tbz w1, #7, #8",
        ),
        (
            Tbz {
                nz: true,
                rt: x(2),
                bit: 63,
                target: Label(0),
            },
            4,
            "tbnz x2, #63, #4",
        ),
        (
            LdSigned {
                sz: MSz::B,
                wide: Sz::X,
                rt: x(0),
                rn: x(1),
                off: 3,
                acq: false,
            },
            0,
            "ldrsb x0, [x1, #3]",
        ),
        (
            LdSigned {
                sz: MSz::B,
                wide: Sz::W,
                rt: x(0),
                rn: x(1),
                off: -4,
                acq: false,
            },
            0,
            "ldursb w0, [x1, #-4]",
        ),
        (
            LdSigned {
                sz: MSz::H,
                wide: Sz::X,
                rt: x(0),
                rn: x(1),
                off: 6,
                acq: false,
            },
            0,
            "ldrsh x0, [x1, #6]",
        ),
        (
            LdSigned {
                sz: MSz::W,
                wide: Sz::X,
                rt: x(0),
                rn: x(1),
                off: 8,
                acq: false,
            },
            0,
            "ldrsw x0, [x1, #8]",
        ),
        (
            LdSigned {
                sz: MSz::B,
                wide: Sz::X,
                rt: x(0),
                rn: x(1),
                off: -8,
                acq: true,
            },
            0,
            "ldapursb x0, [x1, #-8]",
        ),
        (
            LdSigned {
                sz: MSz::H,
                wide: Sz::W,
                rt: x(0),
                rn: x(1),
                off: 4,
                acq: true,
            },
            0,
            "ldapursh w0, [x1, #4]",
        ),
        (
            LdSigned {
                sz: MSz::W,
                wide: Sz::X,
                rt: x(0),
                rn: x(1),
                off: 12,
                acq: true,
            },
            0,
            "ldapursw x0, [x1, #12]",
        ),
        (
            LdReg {
                sz: MSz::X,
                signed: None,
                rt: x(0),
                rn: x(1),
                rm: x(2),
                ext: MemExt::Lsl,
                scaled: true,
            },
            0,
            "ldr x0, [x1, x2, lsl #3]",
        ),
        (
            LdReg {
                sz: MSz::W,
                signed: Some(Sz::X),
                rt: x(0),
                rn: x(1),
                rm: x(2),
                ext: MemExt::Uxtw,
                scaled: true,
            },
            0,
            "ldrsw x0, [x1, w2, uxtw #2]",
        ),
        (
            LdReg {
                sz: MSz::B,
                signed: Some(Sz::W),
                rt: x(0),
                rn: x(1),
                rm: x(2),
                ext: MemExt::Sxtw,
                scaled: false,
            },
            0,
            "ldrsb w0, [x1, w2, sxtw]",
        ),
        (
            StReg {
                sz: MSz::W,
                rt: x(0),
                rn: x(1),
                rm: x(2),
                ext: MemExt::Uxtw,
                scaled: true,
            },
            0,
            "str w0, [x1, w2, uxtw #2]",
        ),
        (
            LdRegQ {
                rt: v(3),
                rn: x(1),
                rm: x(2),
                ext: MemExt::Lsl,
                scaled: true,
            },
            0,
            "ldr q3, [x1, x2, lsl #4]",
        ),
        (
            StRegQ {
                rt: v(3),
                rn: x(1),
                rm: x(2),
                ext: MemExt::Uxtw,
                scaled: false,
            },
            0,
            "str q3, [x1, w2, uxtw]",
        ),
        (
            st(MSz::H, x(9), x(28), 200, false),
            0,
            "strh w9, [x28, #200]",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fmadd,
                esz: 2,
                rd: v(0),
                rn: v(1),
                rm: v(2),
                ra: v(3),
            },
            0,
            "fmadd s0, s1, s2, s3",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fmsub,
                esz: 2,
                rd: v(4),
                rn: v(5),
                rm: v(6),
                ra: v(7),
            },
            0,
            "fmsub s4, s5, s6, s7",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fnmadd,
                esz: 2,
                rd: v(8),
                rn: v(9),
                rm: v(10),
                ra: v(11),
            },
            0,
            "fnmadd s8, s9, s10, s11",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fnmsub,
                esz: 2,
                rd: v(12),
                rn: v(13),
                rm: v(14),
                ra: v(15),
            },
            0,
            "fnmsub s12, s13, s14, s15",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fmadd,
                esz: 3,
                rd: v(0),
                rn: v(1),
                rm: v(2),
                ra: v(3),
            },
            0,
            "fmadd d0, d1, d2, d3",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fmsub,
                esz: 3,
                rd: v(4),
                rn: v(5),
                rm: v(6),
                ra: v(7),
            },
            0,
            "fmsub d4, d5, d6, d7",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fnmadd,
                esz: 3,
                rd: v(16),
                rn: v(17),
                rm: v(18),
                ra: v(19),
            },
            0,
            "fnmadd d16, d17, d18, d19",
        ),
        (
            FMulAdd {
                op: FMulAddOp::Fnmsub,
                esz: 3,
                rd: v(20),
                rn: v(21),
                rm: v(22),
                ra: v(23),
            },
            0,
            "fnmsub d20, d21, d22, d23",
        ),
        (
            VFmla {
                sub: false,
                esz: 2,
                rd: v(16),
                rn: v(17),
                rm: v(18),
            },
            0,
            "fmla v16.4s, v17.4s, v18.4s",
        ),
        (
            VFmla {
                sub: true,
                esz: 2,
                rd: v(16),
                rn: v(17),
                rm: v(18),
            },
            0,
            "fmls v16.4s, v17.4s, v18.4s",
        ),
        (
            VFmla {
                sub: false,
                esz: 3,
                rd: v(16),
                rn: v(17),
                rm: v(18),
            },
            0,
            "fmla v16.2d, v17.2d, v18.2d",
        ),
        (
            VFmla {
                sub: true,
                esz: 3,
                rd: v(16),
                rn: v(17),
                rm: v(18),
            },
            0,
            "fmls v16.2d, v17.2d, v18.2d",
        ),
        (
            VFmlaElem {
                sub: false,
                esz: 2,
                rd: v(1),
                rn: v(2),
                rm: v(3),
                lane: 0,
            },
            0,
            "fmla v1.4s, v2.4s, v3.s[0]",
        ),
        (
            VFmlaElem {
                sub: false,
                esz: 2,
                rd: v(16),
                rn: v(17),
                rm: v(20),
                lane: 3,
            },
            0,
            "fmla v16.4s, v17.4s, v20.s[3]",
        ),
        (
            VFmlaElem {
                sub: true,
                esz: 2,
                rd: v(16),
                rn: v(17),
                rm: v(20),
                lane: 2,
            },
            0,
            "fmls v16.4s, v17.4s, v20.s[2]",
        ),
        (
            VFmlaElem {
                sub: false,
                esz: 3,
                rd: v(1),
                rn: v(2),
                rm: v(20),
                lane: 1,
            },
            0,
            "fmla v1.2d, v2.2d, v20.d[1]",
        ),
        (
            VFmlaElem {
                sub: true,
                esz: 3,
                rd: v(16),
                rn: v(17),
                rm: v(31),
                lane: 0,
            },
            0,
            "fmls v16.2d, v17.2d, v31.d[0]",
        ),
        (
            V2 {
                op: V2Op::Fneg,
                esz: 2,
                q: true,
                rd: v(16),
                rn: v(17),
            },
            0,
            "fneg v16.4s, v17.4s",
        ),
        (
            V2 {
                op: V2Op::Fneg,
                esz: 3,
                q: true,
                rd: v(16),
                rn: v(17),
            },
            0,
            "fneg v16.2d, v17.2d",
        ),
        (
            V2 {
                op: V2Op::Fcvtl,
                esz: 2,
                q: false,
                rd: v(16),
                rn: v(1),
            },
            0,
            "fcvtl v16.4s, v1.4h",
        ),
        (
            V2 {
                op: V2Op::Fcvtl,
                esz: 2,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "fcvtl2 v16.4s, v1.8h",
        ),
        (
            V2 {
                op: V2Op::Fcvtn,
                esz: 1,
                q: false,
                rd: v(16),
                rn: v(1),
            },
            0,
            "fcvtn v16.4h, v1.4s",
        ),
        (
            V2 {
                op: V2Op::Fcvtn,
                esz: 1,
                q: true,
                rd: v(16),
                rn: v(1),
            },
            0,
            "fcvtn2 v16.8h, v1.4s",
        ),
        (Aese { rd: v(0), rn: v(1) }, 0, "aese v0.16b, v1.16b"),
        (
            Aese {
                rd: v(16),
                rn: v(31)
            },
            0,
            "aese v16.16b, v31.16b"
        ),
        (Aesmc { rd: v(2), rn: v(3) }, 0, "aesmc v2.16b, v3.16b"),
        (
            Aesmc {
                rd: v(17),
                rn: v(24)
            },
            0,
            "aesmc v17.16b, v24.16b"
        ),
        (Aesd { rd: v(4), rn: v(5) }, 0, "aesd v4.16b, v5.16b"),
        (
            Aesd {
                rd: v(18),
                rn: v(25)
            },
            0,
            "aesd v18.16b, v25.16b"
        ),
        (Aesimc { rd: v(6), rn: v(7) }, 0, "aesimc v6.16b, v7.16b"),
        (
            Aesimc {
                rd: v(19),
                rn: v(26)
            },
            0,
            "aesimc v19.16b, v26.16b"
        ),
        (
            Pmull {
                rd: v(8),
                rn: v(9),
                rm: v(10),
            },
            0,
            "pmull v8.1q, v9.1d, v10.1d",
        ),
        (
            Pmull {
                rd: v(20),
                rn: v(21),
                rm: v(31),
            },
            0,
            "pmull v20.1q, v21.1d, v31.1d",
        ),
        (
            Pmull2 {
                rd: v(11),
                rn: v(12),
                rm: v(13),
            },
            0,
            "pmull2 v11.1q, v12.2d, v13.2d",
        ),
        (
            Pmull2 {
                rd: v(22),
                rn: v(23),
                rm: v(30),
            },
            0,
            "pmull2 v22.1q, v23.2d, v30.2d",
        ),
        (
            Sha1c {
                rd: v(0),
                rn: v(1),
                rm: v(2),
            },
            0,
            "sha1c q0, s1, v2.4s",
        ),
        (
            Sha1c {
                rd: v(16),
                rn: v(24),
                rm: v(31),
            },
            0,
            "sha1c q16, s24, v31.4s",
        ),
        (
            Sha1p {
                rd: v(3),
                rn: v(4),
                rm: v(5),
            },
            0,
            "sha1p q3, s4, v5.4s",
        ),
        (
            Sha1p {
                rd: v(17),
                rn: v(25),
                rm: v(30),
            },
            0,
            "sha1p q17, s25, v30.4s",
        ),
        (
            Sha1m {
                rd: v(6),
                rn: v(7),
                rm: v(8),
            },
            0,
            "sha1m q6, s7, v8.4s",
        ),
        (
            Sha1m {
                rd: v(18),
                rn: v(26),
                rm: v(29),
            },
            0,
            "sha1m q18, s26, v29.4s",
        ),
        (
            Sha1h {
                rd: v(9),
                rn: v(10)
            },
            0,
            "sha1h s9, s10"
        ),
        (
            Sha1h {
                rd: v(19),
                rn: v(27)
            },
            0,
            "sha1h s19, s27"
        ),
        (
            Sha1su0 {
                rd: v(11),
                rn: v(12),
                rm: v(13),
            },
            0,
            "sha1su0 v11.4s, v12.4s, v13.4s",
        ),
        (
            Sha1su0 {
                rd: v(20),
                rn: v(28),
                rm: v(31),
            },
            0,
            "sha1su0 v20.4s, v28.4s, v31.4s",
        ),
        (
            Sha1su1 {
                rd: v(14),
                rn: v(15)
            },
            0,
            "sha1su1 v14.4s, v15.4s",
        ),
        (
            Sha1su1 {
                rd: v(21),
                rn: v(29)
            },
            0,
            "sha1su1 v21.4s, v29.4s",
        ),
        (
            Sha256h {
                rd: v(0),
                rn: v(1),
                rm: v(2),
            },
            0,
            "sha256h q0, q1, v2.4s",
        ),
        (
            Sha256h {
                rd: v(22),
                rn: v(23),
                rm: v(30),
            },
            0,
            "sha256h q22, q23, v30.4s",
        ),
        (
            Sha256h2 {
                rd: v(3),
                rn: v(4),
                rm: v(5),
            },
            0,
            "sha256h2 q3, q4, v5.4s",
        ),
        (
            Sha256h2 {
                rd: v(24),
                rn: v(25),
                rm: v(31),
            },
            0,
            "sha256h2 q24, q25, v31.4s",
        ),
        (
            Sha256su0 { rd: v(6), rn: v(7) },
            0,
            "sha256su0 v6.4s, v7.4s",
        ),
        (
            Sha256su0 {
                rd: v(26),
                rn: v(27)
            },
            0,
            "sha256su0 v26.4s, v27.4s",
        ),
        (
            Sha256su1 {
                rd: v(8),
                rn: v(9),
                rm: v(10),
            },
            0,
            "sha256su1 v8.4s, v9.4s, v10.4s",
        ),
        (
            Sha256su1 {
                rd: v(28),
                rn: v(29),
                rm: v(31),
            },
            0,
            "sha256su1 v28.4s, v29.4s, v31.4s",
        ),
    ];
    let cases: Vec<(Inst<PReg>, u32, &str)> = cases.into_iter().chain(more).collect();
    let words: Vec<u32> = cases
        .iter()
        .map(|(i, at, want)| {
            i.encode(*at, &|_| 8)
                .unwrap_or_else(|_| panic!("can't encode {i:?} ({want})"))
        })
        .collect();
    let Some(got) = disassemble(&words) else {
        std::eprintln!("llvm-mc not found: skipping encoder cross-check");
        return;
    };
    assert_eq!(got.len(), cases.len(), "{got:?}");
    let mut bad = Vec::new();
    for ((i, _, want), (g, w)) in cases.iter().zip(got.iter().zip(&words)) {
        if g != want {
            bad.push(std::format!("{i:?}: {w:#010x} = {g:?}, want {want:?}"));
        }
    }
    assert!(bad.is_empty(), "\n{}", bad.join("\n"));
}

#[test]
fn rejects_unencodable_forms() {
    let l = |_| 0;
    let ldx = |off, acq| Inst::Ld {
        sz: MSz::X,
        rt: x(1),
        rn: x(2),
        off,
        acq,
    };
    assert!(ldx(256, true).encode(0, &l).is_err());
    assert!(ldx(-257, false).encode(0, &l).is_err());
    assert!(ldx(32760, false).encode(0, &l).is_ok());
    let sp_as_zr = Inst::Alu {
        op: AluOp::Add,
        sz: Sz::X,
        rd: x(0),
        rn: SP,
        rm: x(1),
        shift: Shift::Lsl,
        amt: 0,
    };
    assert!(sp_as_zr.encode(0, &l).is_err());
    let not_bitmask = Inst::LogImm {
        op: LogOp::And,
        sz: Sz::X,
        rd: x(0),
        rn: x(1),
        imm: 0x1234,
    };
    assert!(not_bitmask.encode(0, &l).is_err());
    assert!(Inst::<PReg>::B(Label(0)).encode(0, &|_| 1 << 28).is_err());
    assert!(
        Inst::VFmlaElem {
            sub: false,
            esz: 2,
            rd: v(0),
            rn: v(1),
            rm: v(2),
            lane: 4,
        }
        .encode(0, &l)
        .is_err()
    );
    assert!(
        Inst::VFmlaElem {
            sub: true,
            esz: 3,
            rd: v(0),
            rn: v(1),
            rm: v(2),
            lane: 2,
        }
        .encode(0, &l)
        .is_err()
    );
    assert!(
        Inst::VFmlaElem {
            sub: false,
            esz: 1,
            rd: v(0),
            rn: v(1),
            rm: v(2),
            lane: 0,
        }
        .encode(0, &l)
        .is_err()
    );
}

/// ARM `DecodeBitMasks` (wmask only).
fn decode_bitmask(n: u32, immr: u32, imms: u32, sz: Sz) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3f);
    if combined == 0 || (sz == Sz::W && n == 1) {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    if imms & levels == levels {
        return None;
    }
    let esize = 1u32 << len;
    let s = imms & levels;
    let r = immr & levels;
    let welem: u64 = (1u64 << (s + 1)) - 1;
    let emask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let elem = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };
    let mut v = 0u64;
    let mut k = 0;
    while k < 64 {
        v |= elem << k;
        k += esize;
    }
    Some(if sz == Sz::W { v & 0xffff_ffff } else { v })
}

#[test]
fn bitmask_encoder_round_trips_every_pattern() {
    for sz in [Sz::W, Sz::X] {
        let mut count = 0;
        for n in 0..2 {
            for immr in 0..64 {
                for imms in 0..64 {
                    if sz == Sz::W && immr >= 32 {
                        continue;
                    }
                    let Some(v) = decode_bitmask(n, immr, imms, sz) else {
                        continue;
                    };
                    count += 1;
                    let (n2, r2, s2) = bitmask(v, sz).unwrap_or_else(|| panic!("{v:#x}"));
                    assert_eq!(decode_bitmask(n2, r2, s2, sz), Some(v), "{v:#x}");
                }
            }
        }
        assert!(count > 1000);
    }
    assert_eq!(bitmask(0, Sz::X), None);
    assert_eq!(bitmask(u64::MAX, Sz::X), None);
    assert_eq!(bitmask(0x1_0000_0000, Sz::W), None);
}

fn run_mov(seq: &[Inst<PReg>], sz: Sz) -> u64 {
    let mut v = 0u64;
    for i in seq {
        match *i {
            Inst::MovWide { op, imm16, hw, .. } => {
                let sh = 16 * hw as u32;
                let c = (imm16 as u64) << sh;
                v = match op {
                    MovOp::Z => c,
                    MovOp::N => !c,
                    MovOp::K => (v & !(0xffffu64 << sh)) | c,
                };
            }
            Inst::LogImm {
                op: LogOp::Orr,
                imm,
                rn: PReg::ZR,
                ..
            } => v = imm,
            ref o => panic!("unexpected {o:?}"),
        }
    }
    if sz == Sz::W { v & 0xffff_ffff } else { v }
}

#[test]
fn mov_imm_builds_every_constant() {
    let vals = [
        0u64,
        1,
        0xffff,
        0x1_0000,
        0x1234_5678,
        u64::MAX,
        0xffff_ffff,
        0x8000_0000_0000_0000,
        0x5555_5555_5555_5555,
        0xffff_ffff_ffff_0000,
        0xfffe_ffff_ffff_ffff,
        0x1234_0000_5678_0000,
        0x3_0010_1800,
        0xdead_beef_cafe_f00d,
    ];
    for &v in &vals {
        for sz in [Sz::W, Sz::X] {
            let seq = mov_imm(x(1), ZR, v, sz);
            let want = if sz == Sz::W { v & 0xffff_ffff } else { v };
            assert_eq!(run_mov(&seq, sz), want, "{v:#x} {sz:?}: {seq:?}");
            assert!(seq.len() <= if sz == Sz::W { 2 } else { 4 });
            for i in seq.iter() {
                assert!(i.encode(0, &|_| 0).is_ok());
            }
        }
    }
    assert_eq!(mov_imm(x(1), ZR, 0x1234, Sz::X).len(), 1);
    assert_eq!(mov_imm(x(1), ZR, u64::MAX - 0x1234, Sz::X).len(), 1);
    assert_eq!(mov_imm(x(1), ZR, 0x5555_5555_5555_5555, Sz::X).len(), 1);
}
