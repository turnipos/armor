//! Which RFLAGS bits are architecturally undefined after a straight-line block.
//!
//! Source of truth: the per-instruction "Flags Affected" sections of the Intel
//! SDM Vol. 2, as encoded in `iced-x86`'s `InstructionInfo` tables
//! (`rflags_undefined/written/cleared/set/read`). We add one rule on top:
//! a shift or rotate whose count may be 0 (CL form, or immediate masked to 0)
//! leaves flags unchanged, so its writes cannot be trusted to *define* a flag
//! that was undefined before; nor can a REP CMPS/SCAS (RCX may be 0). See
//! `docs/verification.md`.

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, RflagsBits};

pub const CF: u64 = 1 << 0;
pub const PF: u64 = 1 << 2;
pub const AF: u64 = 1 << 4;
pub const ZF: u64 = 1 << 6;
pub const SF: u64 = 1 << 7;
pub const DF: u64 = 1 << 10;
pub const OF: u64 = 1 << 11;
/// The RFLAGS bits the oracle compares: the six status flags plus DF.
/// Everything else (IF, TF, AC, ID, …) is host- or OS-controlled.
pub const COMPARED: u64 = CF | PF | AF | ZF | SF | DF | OF;

/// Convert iced's `RflagsBits` layout to architectural RFLAGS bits.
pub fn from_iced(bits: u32) -> u64 {
    let map = [
        (RflagsBits::CF, CF),
        (RflagsBits::PF, PF),
        (RflagsBits::AF, AF),
        (RflagsBits::ZF, ZF),
        (RflagsBits::SF, SF),
        (RflagsBits::DF, DF),
        (RflagsBits::OF, OF),
    ];
    map.iter()
        .filter(|(i, _)| bits & i != 0)
        .fold(0, |acc, (_, x)| acc | x)
}

fn may_be_zero_count(i: &Instruction) -> bool {
    use Mnemonic::*;
    // REP CMPS/SCAS with RCX = 0 compare nothing and keep the flags.
    if i.is_string_instruction() && (i.has_rep_prefix() || i.has_repne_prefix()) {
        return true;
    }
    if !matches!(
        i.mnemonic(),
        Shl | Sal | Shr | Sar | Rol | Ror | Rcl | Rcr | Shld | Shrd
    ) {
        return false;
    }
    let last = i.op_count() - 1;
    match i.op_kind(last) {
        OpKind::Immediate8 => {
            let size = match i.op0_kind() {
                OpKind::Register => i.op0_register().size(),
                _ => i.memory_size().size(),
            };
            let mask = if size == 8 { 63 } else { 31 };
            i.immediate8() & mask == 0
        }
        _ => true, // CL
    }
}

/// One step of the undefined-flags dataflow.
/// Returns (undefined flags after `i`, whether `i` reads an undefined flag).
pub fn step(undefined: u64, i: &Instruction) -> (u64, bool) {
    let read = from_iced(i.rflags_read());
    let reads_undefined = read & undefined != 0;
    let defined = from_iced(i.rflags_written() | i.rflags_cleared() | i.rflags_set());
    let newly_undefined = from_iced(i.rflags_undefined());
    let kept = if may_be_zero_count(i) {
        undefined
    } else {
        undefined & !defined
    };
    (kept | newly_undefined, reads_undefined)
}

/// Result of [`analyze`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlagInfo {
    /// RFLAGS bits whose final value is undefined.
    pub undefined: u64,
    /// Some instruction consumed an undefined flag, so later results may
    /// legitimately differ between conforming CPUs. Such cases are not verifiable.
    pub reads_undefined: bool,
}

/// Decode `code` (64-bit, straight-line) and compute [`FlagInfo`].
pub fn analyze(code: &[u8], ip: u64) -> FlagInfo {
    let insts: Vec<Instruction> = Decoder::with_ip(64, code, ip, DecoderOptions::NONE)
        .into_iter()
        .collect();
    let n = insts.len();
    let end = ip + code.len() as u64;
    // Index of the instruction at `addr` (n = the end of the code).
    let at = |addr: u64| {
        if addr == end {
            Some(n)
        } else {
            insts.iter().position(|i| i.ip() == addr)
        }
    };
    // Forward dataflow over the block's branches (both directions): a flag is
    // undefined at an instruction if it is undefined on any path reaching it.
    // A `ret` may return after any call (conservative: the union of them).
    let returns: Vec<usize> = (0..n)
        .filter(|&k| insts[k].mnemonic() == Mnemonic::Call)
        .map(|k| k + 1)
        .collect();
    let mut into: Vec<Option<u64>> = vec![None; n + 1];
    into[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for k in 0..n {
            let Some(u) = into[k] else { continue };
            let (out, _) = step(u, &insts[k]);
            let i = &insts[k];
            let mut succs = Vec::with_capacity(2);
            match i.mnemonic() {
                Mnemonic::Ret => succs.extend(returns.iter().copied()),
                // The call's next instruction runs after the callee's `ret`.
                Mnemonic::Jmp | Mnemonic::Call => {}
                _ => succs.push(k + 1),
            }
            if matches!(i.op0_kind(), OpKind::NearBranch64) {
                succs.extend(at(i.near_branch_target()));
            }
            for s in succs {
                let v = into[s].unwrap_or(0) | out;
                if into[s] != Some(v) {
                    into[s] = Some(v);
                    changed = true;
                }
            }
        }
    }
    let reads_undefined = (0..n).any(|k| into[k].is_some_and(|u| step(u, &insts[k]).1));
    FlagInfo {
        undefined: into[n].unwrap_or(0),
        reads_undefined,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul_leaves_szap_undefined() {
        // mul rbx
        let f = analyze(&[0x48, 0xf7, 0xe3], 0);
        assert_eq!(f.undefined, SF | ZF | AF | PF);
        assert!(!f.reads_undefined);
    }

    #[test]
    fn add_defines_everything_again() {
        // mul rbx; add rax, rcx
        let f = analyze(&[0x48, 0xf7, 0xe3, 0x48, 0x01, 0xc8], 0);
        assert_eq!(f.undefined, 0);
    }

    #[test]
    fn a_skipped_definition_stays_undefined() {
        // mul rbx; jo +3; add rax, rcx; (end): SF..PF undefined via the jump.
        let f = analyze(&[0x48, 0xf7, 0xe3, 0x70, 0x03, 0x48, 0x01, 0xc8], 0);
        assert_eq!(f.undefined, SF | ZF | AF | PF);
        // ... and a reader after the join reads them.
        let f = analyze(
            &[
                0x48, 0xf7, 0xe3, 0x70, 0x03, 0x48, 0x01, 0xc8, 0x0f, 0x94, 0xc0,
            ],
            0,
        );
        assert!(f.reads_undefined);
    }

    #[test]
    fn shift_by_cl_does_not_define() {
        // mul rbx; shl rax, cl; setz al
        let f = analyze(&[0x48, 0xf7, 0xe3, 0x48, 0xd3, 0xe0, 0x0f, 0x94, 0xc0], 0);
        assert!(f.reads_undefined);
    }
}
