//! 32-bit x86 (`i386`) undefined-flags dataflow analysis.
//!
//! `armor_oracle::flags::analyze` decodes in 64-bit mode, which cannot decode
//! 32-bit-only opcodes (`40..4F` inc/dec, BCD, `pushad`/`popad`, `pushfd`/`popfd`,
//! `salc`, `into`, `jecxz`, 32-bit `call`/`jmp`). This module runs the exact
//! same SDM-based forward dataflow over 32-bit instructions.

use armor_oracle::flags::{self, FlagInfo};
use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind};

/// Decode `code` in 32-bit mode at `ip` and compute [`FlagInfo`].
pub fn analyze_32(code: &[u8], ip: u64) -> FlagInfo {
    let insts: Vec<Instruction> = Decoder::with_ip(32, code, ip, DecoderOptions::NONE)
        .into_iter()
        .collect();
    let n = insts.len();
    let end = ip + code.len() as u64;
    let at = |addr: u64| {
        if addr == end {
            Some(n)
        } else {
            insts.iter().position(|i| i.ip() == addr)
        }
    };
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
            let (out, _) = step_32(u, &insts[k]);
            let i = &insts[k];
            let mut succs = Vec::with_capacity(2);
            match i.mnemonic() {
                Mnemonic::Ret => succs.extend(returns.iter().copied()),
                Mnemonic::Jmp | Mnemonic::Call => {}
                _ => succs.push(k + 1),
            }
            if matches!(i.op0_kind(), OpKind::NearBranch32 | OpKind::NearBranch16) {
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
    let reads_undefined = (0..n).any(|k| into[k].is_some_and(|u| step_32(u, &insts[k]).1));
    FlagInfo {
        undefined: into[n].unwrap_or(0),
        reads_undefined,
    }
}

/// One step of the 32-bit undefined-flags dataflow.
pub fn step_32(undefined: u64, i: &Instruction) -> (u64, bool) {
    // SDM: `POPFD` writes all status flags and DF; `iced_x86` reports rflags_written
    // for it, and `flags::step` handles shifts/strings/BCD/mul/div accurately.
    flags::step(undefined, i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use armor_oracle::flags::{AF, CF, OF, PF, SF, ZF};

    #[test]
    fn one_byte_inc_preserves_cf_and_defines_others() {
        // mul ecx (SF/ZF/AF/PF undef); inc eax (0x40: defines OF/SF/ZF/AF/PF, keeps CF)
        let f = analyze_32(&[0xf7, 0xe1, 0x40], 0x40_1000);
        assert_eq!(f.undefined, 0);
        assert!(!f.reads_undefined);
    }

    #[test]
    fn daa_leaves_of_undefined_and_reads_af_cf() {
        // daa (0x27)
        let f = analyze_32(&[0x27], 0x40_1000);
        assert_eq!(f.undefined, OF);
        assert!(!f.reads_undefined);
        // mul ecx (AF undef); daa -> reads undefined AF!
        let f2 = analyze_32(&[0xf7, 0xe1, 0x27], 0x40_1000);
        assert!(f2.reads_undefined);
    }

    #[test]
    fn aaa_leaves_szpo_undefined() {
        let f = analyze_32(&[0x37], 0x40_1000);
        assert_eq!(f.undefined, SF | ZF | PF | OF);
    }

    #[test]
    fn aam_leaves_oac_undefined() {
        let f = analyze_32(&[0xd4, 0x0a], 0x40_1000);
        assert_eq!(f.undefined, OF | AF | CF);
    }
}
