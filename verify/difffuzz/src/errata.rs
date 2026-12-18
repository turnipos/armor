//! Known reference-executor errata, adjudicated against the Intel SDM
//! (docs/verification.md). A case hitting one runs on the reference with
//! the instruction replaced by an SDM-equivalent encoding of the same length,
//! so the other executor is still checked bit for bit.
//!
//! Rosetta: MOVSXD without REX.W (`63 /r`, 16/32-bit operand size) sign-extends
//! to 64 bits. SDM: it is a plain move (`8B /r`, same prefixes and ModRM).
//!
//! Rosetta: CMPXCHG sets CF/PF/AF/SF/OF from `DEST - accumulator`. SDM ("compares
//! the accumulator with the destination", as CMP), Unicorn/QEMU and Bochs use
//! `accumulator - DEST`. Rosetta also zero-extends a 32-bit accumulator on
//! success; the SDM writes it only on failure (QEMU 10 agrees). No same-length
//! rewrite exists, so such cases run on the tie-breaker (QEMU 10 user mode,
//! `verify/oracle/qemu.Dockerfile`); the generator keeps SSE float out of them
//! (QEMU never sets DE).
//!
//! Rosetta (and Unicorn): legacy SSE instructions with a misaligned 16-byte
//! memory operand run instead of raising #GP (SDM: only MOVUPS/MOVUPD/MOVDQU/
//! LDDQU may be misaligned). Rewritten to `3E… F4` (HLT, which #GPs in user
//! mode at the same RIP). Generated cases never write the base/index
//! registers, so the address is known from the initial state.
//!
//! Rosetta: CMPSS/CMPSD/CMPPS/CMPPD with the UNORD (3) or ORD (7) predicate set
//! DE when a lane pairs a NaN with a denormal (with an SNaN: IE and DE).
//! SDM Vol. 1 §4.9.2: an SNaN (invalid) or a QNaN operand takes precedence
//! over the denormal-operand exception; Rosetta's own EQ/NEQ/LT/LE/NLT/NLE
//! and (U)COMISS/SD follow that. No same-length rewrite exists and the
//! tie-breaker never sets DE, so MXCSR.DE is not compared for cases with
//! such a compare ([`de_unverifiable`]); `armor-exec`'s
//! `cmp_unord_ord_de_follows_the_sdm` test pins Armor's DE there.
//!
//! Rosetta: SAHF after an 8-bit DIV/IDIV sets CF from a stale AH (two cases in
//! `verify/corpus/disagreements/rosetta-erratum_*`: a later SBB borrows when
//! the remainder's bit 0 is clear). Unicorn and the SDM agree; such cases
//! also run on the tie-breaker.

use armor_oracle::Case;
#[cfg(target_os = "macos")]
use armor_oracle::{Executor, Fault, Limits, Outcome};
use iced_x86::{Code, Decoder, DecoderOptions, Instruction};

/// `case` with Rosetta's errata rewritten, if it hits any.
pub fn rewrite(case: &Case) -> Option<Case> {
    let mut code = case.code.clone();
    let mut hit = false;
    for i in Decoder::with_ip(64, &case.code, case.code_base, DecoderOptions::NONE) {
        if misaligned_sse(case, &i) {
            let start = (i.ip() - case.code_base) as usize;
            let end = start + i.len();
            code[start..end - 1].fill(0x3e);
            code[end - 1] = 0xf4;
            hit = true;
            continue;
        }
        if !matches!(i.code(), Code::Movsxd_r16_rm16 | Code::Movsxd_r32_rm32) {
            continue;
        }
        let start = (i.ip() - case.code_base) as usize;
        let op = (start..start + i.len()).find(|&k| {
            !matches!(
                code[k],
                0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x40
                    ..=0x4f
            )
        })?;
        if code[op] != 0x63 {
            return None;
        }
        code[op] = 0x8b;
        hit = true;
    }
    hit.then(|| Case {
        code,
        ..case.clone()
    })
}

/// A legacy SSE or aligned VEX instruction whose 16/32-byte memory operand must
/// be aligned and isn't.
fn misaligned_sse(case: &Case, i: &Instruction) -> bool {
    use iced_x86::{EncodingKind, Mnemonic as M, OpKind, Register};
    let mem = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory);
    if !mem {
        return false;
    }
    let size = i.memory_size().size() as u64;
    let align = match i.encoding() {
        EncodingKind::Legacy => {
            if size != 16
                // SDM: PCMPxSTRx "does not cause #GP if the memory operand is not aligned".
                || matches!(
                    i.mnemonic(),
                    M::Movups
                        | M::Movupd
                        | M::Movdqu
                        | M::Lddqu
                        | M::Pcmpestri
                        | M::Pcmpestrm
                        | M::Pcmpistri
                        | M::Pcmpistrm
                )
            {
                return false;
            }
            16
        }
        EncodingKind::VEX => {
            // SDM: VEX arithmetic/memory operands are unaligned except the explicit aligned
            // moves and non-temporal loads/stores (16B for XMM, 32B for YMM).
            if !matches!(
                i.mnemonic(),
                M::Vmovaps
                    | M::Vmovapd
                    | M::Vmovdqa
                    | M::Vmovntps
                    | M::Vmovntpd
                    | M::Vmovntdq
                    | M::Vmovntdqa
            ) || !matches!(size, 16 | 32)
            {
                return false;
            }
            size
        }
        _ => return false,
    };
    let ea = if i.is_ip_rel_memory_operand() {
        i.ip_rel_memory_address()
    } else {
        let reg = |r: Register| -> Option<u64> {
            match r {
                Register::None => Some(0),
                Register::RSP | Register::RIP => None,
                r if r.size() == 8 => Some(case.gpr[r.number()]),
                _ => None,
            }
        };
        let (Some(b), Some(x)) = (reg(i.memory_base()), reg(i.memory_index())) else {
            return false;
        };
        b.wrapping_add(x.wrapping_mul(i.memory_index_scale() as u64))
            .wrapping_add(i.memory_displacement64())
    };
    ea % align != 0
}

/// Does the case contain a (V)CMPxx whose DE Rosetta gets wrong?
/// Rosetta sets DE on (NaN, denormal) for legacy UNORD/ORD (`imm8 & 3 == 3`)
/// and for VEX extended compare predicates (`imm8 & 0x18 != 0`, e.g. EQ_US, LT_OQ).
pub fn de_unverifiable(case: &Case) -> bool {
    use iced_x86::Mnemonic as M;
    let mut dec = Decoder::with_ip(64, &case.code, case.code_base, DecoderOptions::NONE);
    dec.iter().any(|i| {
        (matches!(i.mnemonic(), M::Cmpss | M::Cmpsd | M::Cmpps | M::Cmppd)
            && i.op_count() == 3
            && i.immediate8() & 3 == 3)
            || (matches!(i.mnemonic(), M::Vcmpss | M::Vcmpsd | M::Vcmpps | M::Vcmppd)
                && i.op_count() == 4
                && (i.immediate8() & 3 == 3 || i.immediate8() & 0x18 != 0))
    })
}

/// Does the case contain a VEX `VFMADDSUB*` or `VFMSUBADD*`?
/// Rosetta 2 evaluates both `fmadd` and `fmsub` on every lane and blends,
/// polluting MXCSR status flags (`IE`/`OE`/`UE`/`PE`) from the discarded
/// opposite-sign lane; QEMU and Armor follow the SDM (0/87 non-DE diffs in 20k).
pub fn fma_addsub_mxcsr_unverifiable(case: &Case) -> bool {
    use iced_x86::Mnemonic as M;
    let mut dec = Decoder::with_ip(64, &case.code, case.code_base, DecoderOptions::NONE);
    dec.iter().any(|i| {
        matches!(
            i.mnemonic(),
            M::Vfmaddsub132ps
                | M::Vfmaddsub132pd
                | M::Vfmaddsub213ps
                | M::Vfmaddsub213pd
                | M::Vfmaddsub231ps
                | M::Vfmaddsub231pd
                | M::Vfmsubadd132ps
                | M::Vfmsubadd132pd
                | M::Vfmsubadd213ps
                | M::Vfmsubadd213pd
                | M::Vfmsubadd231ps
                | M::Vfmsubadd231pd
        )
    })
}

/// Does the case contain an instruction only the tie-breaker gets right?
pub fn needs_tie(case: &Case) -> bool {
    use iced_x86::Mnemonic as M;
    let mut div8 = false;
    for i in Decoder::with_ip(64, &case.code, case.code_base, DecoderOptions::NONE) {
        match i.mnemonic() {
            M::Cmpxchg => return true,
            M::Div | M::Idiv if i.memory_size().size() == 1 || i.op0_register().size() == 1 => {
                div8 = true
            }
            M::Sahf if div8 => return true,
            // Rosetta's (V)PTEST / VTESTPS / VTESTPD keep AF/PF/SF/OF; the SDM clears them (QEMU agrees).
            M::Ptest | M::Vptest | M::Vtestps | M::Vtestpd => return true,
            // Rosetta truncates 64-bit shift counts in VPSLLVQ/VPSRLVQ to 32 bits (e.g. count=0x1_0000_0001
            // shifts by 1 instead of returning 0); SDM and QEMU inspect all 64 bits.
            M::Vpsllvq | M::Vpsrlvq => return true,
            // Rosetta's x87 FSQRT ignores FCW.PC=53-bit and double-rounds from 80-bit under
            // non-RNE rounding modes (1-ULP diff on 8/20k x87-64 cases; QEMU and Armor agree).
            M::Fsqrt => return true,
            // Approximate by spec: Armor and QEMU both compute 1/x, 1/sqrt(x).
            M::Rcpps
            | M::Rcpss
            | M::Rsqrtps
            | M::Rsqrtss
            | M::Vrcpps
            | M::Vrcpss
            | M::Vrsqrtps
            | M::Vrsqrtss => return true,
            _ => {}
        }
    }
    false
}

#[cfg(target_os = "macos")]
type MakeTie = fn() -> Result<Box<dyn Executor>, String>;

#[cfg(target_os = "macos")]
/// A reference executor with its errata adjudicated; the tie-breaker
/// (started on first use) runs the cases no rewrite can fix.
pub struct Adjudicated {
    reference: Box<dyn Executor>,
    tie: Option<Box<dyn Executor>>,
    make_tie: MakeTie,
}

#[cfg(target_os = "macos")]
impl Adjudicated {
    pub fn new(reference: Box<dyn Executor>, make_tie: MakeTie) -> Self {
        Adjudicated {
            reference,
            tie: None,
            make_tie,
        }
    }

    fn tie(&mut self) -> Result<&mut Box<dyn Executor>, Fault> {
        if self.tie.is_none() {
            self.tie = Some((self.make_tie)().map_err(Fault::harness)?);
        }
        self.tie
            .as_mut()
            .ok_or_else(|| Fault::harness("tie-breaker"))
    }
}

#[cfg(target_os = "macos")]
impl Executor for Adjudicated {
    fn name(&self) -> &str {
        self.reference.name()
    }

    fn run(&mut self, case: &Case) -> Outcome {
        if needs_tie(case) {
            return self.tie()?.run(case);
        }
        match rewrite(case) {
            Some(c) => self.reference.run(&c),
            None => self.reference.run(case),
        }
    }

    fn run_batch(&mut self, cases: &[Case]) -> Vec<Outcome> {
        let tie: Vec<bool> = cases.iter().map(needs_tie).collect();
        let fixed: Vec<Case> = cases
            .iter()
            .zip(&tie)
            .filter(|(_, t)| !**t)
            .map(|(c, _)| rewrite(c).unwrap_or_else(|| c.clone()))
            .collect();
        let tied: Vec<Case> = cases
            .iter()
            .zip(&tie)
            .filter(|(_, t)| **t)
            .map(|(c, _)| c.clone())
            .collect();
        let mut a = self.reference.run_batch(&fixed).into_iter();
        let mut b = if tied.is_empty() {
            Vec::new()
        } else {
            match self.tie() {
                Ok(t) => t.run_batch(&tied),
                Err(f) => tied.iter().map(|_| Err(f.clone())).collect(),
            }
        }
        .into_iter();
        tie.iter()
            .map(|&t| if t { b.next() } else { a.next() })
            .map(|o| o.expect("one outcome per case"))
            .collect()
    }

    fn limits(&self) -> Limits {
        self.reference.limits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(code: &[u8]) -> Case {
        Case {
            code: code.to_vec(),
            code_base: armor_oracle::CODE_BASE,
            gpr: [0; 16],
            rflags: 2,
            xmm: [0; 16],
            mxcsr: 0x1f80,
            mem_base: armor_oracle::MEM_BASE,
            mem: vec![],
        }
    }

    /// Armor follows the SDM where Rosetta's DE erratum keeps the fuzzer
    /// from checking: a NaN beats DE for every compare predicate.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn cmp_unord_ord_de_follows_the_sdm() {
        let opts = armor_exec::Options {
            denormal_flag: true,
            ..Default::default()
        };
        let mut f = armor_exec::Armor::with_options(opts).unwrap();
        // (predicate, xmm0 lane 0, xmm1 lane 0, MXCSR after cmpss xmm0, xmm1)
        let rows: [(u8, u32, u32, u32); 7] = [
            (3, 0x7fc0_0000, 1, 0x1f80), // UNORD QNaN, denormal: no DE
            (3, 1, 0x7fc0_0000, 0x1f80), // and swapped
            (7, 0x7fa0_0000, 1, 0x1f81), // ORD SNaN, denormal: IE only
            (7, 0x3f80_0000, 1, 0x1f82), // ORD 1.0, denormal: DE
            (3, 1, 0x3f80_0000, 0x1f82), // UNORD denormal, 1.0: DE
            (0, 0x7fc0_0000, 1, 0x1f80), // EQ QNaN, denormal (as Rosetta)
            (1, 0x7fc0_0000, 1, 0x1f81), // LT QNaN, denormal: IE (as Rosetta)
        ];
        for (p, x0, x1, want) in rows {
            let mut c = case(&[0xf3, 0x0f, 0xc2, 0xc1, p]);
            c.xmm[0] = x0 as u128;
            c.xmm[1] = x1 as u128;
            let st = f.run(&c).unwrap();
            assert_eq!(st.mxcsr, want, "cmpss pred {p} {x0:#x} {x1:#x}");
        }
        assert!(de_unverifiable(&case(&[0xf3, 0x0f, 0xc2, 0xc1, 7])));
        assert!(!de_unverifiable(&case(&[0xf3, 0x0f, 0xc2, 0xc1, 4])));
    }

    #[test]
    fn rewrites_only_movsxd_without_rex_w() {
        // movsxd eax, ecx; movsxd rax, ecx; movsxd r9w, [rbx]
        let c = case(&[0x63, 0xc1, 0x48, 0x63, 0xc1, 0x66, 0x44, 0x63, 0x0b]);
        let r = rewrite(&c).unwrap();
        assert_eq!(
            r.code,
            [0x8b, 0xc1, 0x48, 0x63, 0xc1, 0x66, 0x44, 0x8b, 0x0b]
        );
        assert!(rewrite(&case(&[0x48, 0x63, 0xc1])).is_none());
    }

    #[test]
    fn vex_and_riprel_errata_detection() {
        // Misaligned VEX 128-bit vmovdqa xmm0, [rax] (c5 f9 6f 00) -> rewritten to HLT.
        let mut c = case(&[0xc5, 0xf9, 0x6f, 0x00]);
        c.gpr[0] = armor_oracle::MEM_BASE + 1;
        let r = rewrite(&c).unwrap();
        assert_eq!(r.code, [0x3e, 0x3e, 0x3e, 0xf4]);
        // Aligned VEX 128-bit vmovdqa -> NOT rewritten.
        c.gpr[0] = armor_oracle::MEM_BASE + 16;
        assert!(rewrite(&c).is_none());
        // Misaligned VEX 256-bit vmovdqa ymm0, [rax] at +16 (needs 32B!) -> rewritten.
        let mut c256 = case(&[0xc5, 0xfd, 0x6f, 0x00]);
        c256.gpr[0] = armor_oracle::MEM_BASE + 16;
        assert!(rewrite(&c256).is_some());
        c256.gpr[0] = armor_oracle::MEM_BASE + 32;
        assert!(rewrite(&c256).is_none());
        // Unaligned VEX ALU vaddps xmm0, xmm1, [rax] (c5 f0 58 00) -> NOT rewritten (SDM allows unaligned).
        let mut valu = case(&[0xc5, 0xf0, 0x58, 0x00]);
        valu.gpr[0] = armor_oracle::MEM_BASE + 1;
        assert!(rewrite(&valu).is_none());
        // Misaligned RIP-relative legacy movaps xmm0, [rip + 0x0ffffa] (target = CODE_BASE + 7 + 0xffffa = 0x80_0010_0001).
        let rip_mis = case(&[0x0f, 0x28, 0x05, 0xfa, 0xff, 0x0f, 0x00]);
        assert!(rewrite(&rip_mis).is_some());
        // Aligned RIP-relative legacy movaps xmm0, [rip + 0x0ffff9] (target = 0x80_0010_0000).
        let rip_ok = case(&[0x0f, 0x28, 0x05, 0xf9, 0xff, 0x0f, 0x00]);
        assert!(rewrite(&rip_ok).is_none());
        // VEX tie-breakers: vptest, vtestps, vpsrlvq, vpsllvq, fsqrt.
        assert!(needs_tie(&case(&[0xc4, 0xe2, 0x79, 0x17, 0xc1]))); // vptest
        assert!(needs_tie(&case(&[0xc4, 0xe2, 0x79, 0x0e, 0xc1]))); // vtestps
        assert!(needs_tie(&case(&[0xc4, 0xe2, 0xf1, 0x45, 0xc2]))); // vpsrlvq
        assert!(needs_tie(&case(&[0xc4, 0xe2, 0xf1, 0x47, 0xc2]))); // vpsllvq
        assert!(needs_tie(&case(&[0xd9, 0xfa]))); // fsqrt
        // VEX extended vcmp* DE and vfmaddsub MXCSR status flags.
        assert!(de_unverifiable(&case(&[0xc5, 0xf0, 0xc2, 0xc2, 0x10]))); // vcmpeq_usps
        assert!(!de_unverifiable(&case(&[0xc5, 0xf0, 0xc2, 0xc2, 0x00]))); // vcmpeqps
        assert!(fma_addsub_mxcsr_unverifiable(&case(&[
            0xc4, 0xe2, 0x71, 0xa6, 0xc1
        ]))); // vfmaddsub213ps
        assert!(!fma_addsub_mxcsr_unverifiable(&case(&[
            0xc4, 0xe2, 0x71, 0xa8, 0xc1
        ]))); // vfmadd213ps
    }
}
