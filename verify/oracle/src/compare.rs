use crate::{Case, FaultKind, GPR_NAMES, Limits, Outcome, State, flags};
use std::fmt;

/// One difference between two outcomes. [`compare`] returns them in a fixed
/// order (fault, gpr, rflags, xmm, mxcsr, mem), so the first one is a stable
/// category key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Diff {
    /// One side faulted and the other did not, or fault classes differ.
    Fault {
        a: Option<FaultKind>,
        b: Option<FaultKind>,
    },
    /// Same fault class at different instructions.
    FaultRip {
        a: u64,
        b: u64,
    },
    Gpr {
        reg: usize,
        a: u64,
        b: u64,
    },
    /// `mask` is the set of bits compared.
    Rflags {
        a: u64,
        b: u64,
        mask: u64,
    },
    Xmm {
        reg: usize,
        a: u128,
        b: u128,
    },
    Mxcsr {
        a: u32,
        b: u32,
    },
    /// First differing byte and how many bytes differ.
    Mem {
        offset: usize,
        a: u8,
        b: u8,
        count: usize,
    },
    /// The code reads a flag that is undefined at that point; not verifiable.
    Unverifiable,
}

impl Diff {
    /// Coarse class for reports: `fault`, `gpr`, `rflags`, `xmm`, `mxcsr`, `mem`.
    pub fn class(&self) -> &'static str {
        match self {
            Diff::Fault { .. } | Diff::FaultRip { .. } => "fault",
            Diff::Gpr { .. } => "gpr",
            Diff::Rflags { .. } => "rflags",
            Diff::Xmm { .. } => "xmm",
            Diff::Mxcsr { .. } => "mxcsr",
            Diff::Mem { .. } => "mem",
            Diff::Unverifiable => "unverifiable",
        }
    }
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Diff::Fault { a, b } => write!(f, "fault {a:?} vs {b:?}"),
            Diff::FaultRip { a, b } => write!(f, "fault rip {a:#x} vs {b:#x}"),
            Diff::Gpr { reg, a, b } => write!(f, "{} {a:#018x} vs {b:#018x}", GPR_NAMES[*reg]),
            Diff::Rflags { a, b, mask } => {
                write!(
                    f,
                    "rflags {:#x} vs {:#x} (differ {:#x})",
                    a & mask,
                    b & mask,
                    (a ^ b) & mask
                )
            }
            Diff::Xmm { reg, a, b } => write!(f, "xmm{reg} {a:#034x} vs {b:#034x}"),
            Diff::Mxcsr { a, b } => write!(f, "mxcsr {a:#x} vs {b:#x}"),
            Diff::Mem {
                offset,
                a,
                b,
                count,
            } => {
                write!(
                    f,
                    "mem[{offset:#x}] {a:#04x} vs {b:#04x} ({count} bytes differ)"
                )
            }
            Diff::Unverifiable => write!(f, "reads an undefined flag"),
        }
    }
}

/// Compare two outcomes of `case`. Empty = agreement.
///
/// RFLAGS: only [`flags::COMPARED`] bits, minus those undefined after the
/// code ([`flags::analyze`]). Fault outcomes compare class and, when both
/// sides know it, the faulting RIP. Not the state at the fault: reference
/// signal contexts are wrong there (Rosetta's RFLAGS and AH, Unicorn's flags
/// after `rcl`); [`compare_fault_state`] checks it against a prefix run.
pub fn compare(case: &Case, a: &Outcome, b: &Outcome) -> Vec<Diff> {
    compare_with(case, a, b, Limits::default())
}

/// [`compare`], minus state an executor declares it does not model.
/// Use it only between two reference executors; Armor is always compared strictly.
pub fn compare_with(case: &Case, a: &Outcome, b: &Outcome, limits: Limits) -> Vec<Diff> {
    let info = flags::analyze(&case.code, case.code_base);
    let mut d = Vec::new();
    if info.reads_undefined {
        d.push(Diff::Unverifiable);
        return d;
    }
    let (sa, sb) = match (a, b) {
        (Ok(sa), Ok(sb)) => (sa, sb),
        (Err(fa), Err(fb)) => {
            if fa.kind != fb.kind {
                d.push(Diff::Fault {
                    a: Some(fa.kind),
                    b: Some(fb.kind),
                });
            } else if let (Some(ra), Some(rb)) = (fa.rip, fb.rip)
                && ra != rb
            {
                d.push(Diff::FaultRip { a: ra, b: rb });
            }
            return d;
        }
        _ => {
            let k = |o: &Outcome| o.as_ref().err().map(|f| f.kind);
            d.push(Diff::Fault { a: k(a), b: k(b) });
            return d;
        }
    };
    diff_states(sa, sb, info.undefined, limits, &mut d);
    d
}

/// The fault-at-each check: `got` (the full case, ending in an instruction
/// that always faults at `rip`) must fault with `kind` at `rip`, with the
/// state `expect` the reference reached running only the code before it
/// (`prefix`). Flags undefined after the prefix are masked.
pub fn compare_fault_state(
    prefix: &Case,
    expect: &State,
    kind: FaultKind,
    rip: u64,
    got: &Outcome,
    limits: Limits,
) -> Vec<Diff> {
    let info = flags::analyze(&prefix.code, prefix.code_base);
    let mut d = Vec::new();
    if info.reads_undefined {
        d.push(Diff::Unverifiable);
        return d;
    }
    match got {
        Err(f) if f.kind == kind => {
            if let Some(r) = f.rip
                && r != rip
            {
                d.push(Diff::FaultRip { a: rip, b: r });
            } else if let Some(s) = &f.state {
                diff_states(expect, s, info.undefined, limits, &mut d);
            } else {
                d.push(Diff::Fault {
                    a: Some(kind),
                    b: Some(FaultKind::Harness),
                });
            }
        }
        other => d.push(Diff::Fault {
            a: Some(kind),
            b: other.as_ref().err().map(|f| f.kind),
        }),
    }
    d
}

fn diff_states(sa: &State, sb: &State, undefined: u64, limits: Limits, d: &mut Vec<Diff>) {
    for reg in 0..16 {
        if sa.gpr[reg] != sb.gpr[reg] {
            d.push(Diff::Gpr {
                reg,
                a: sa.gpr[reg],
                b: sb.gpr[reg],
            });
        }
    }
    let mask = flags::COMPARED & !undefined;
    if (sa.rflags ^ sb.rflags) & mask != 0 {
        d.push(Diff::Rflags {
            a: sa.rflags,
            b: sb.rflags,
            mask,
        });
    }
    for reg in 0..16 {
        if sa.xmm[reg] != sb.xmm[reg] {
            d.push(Diff::Xmm {
                reg,
                a: sa.xmm[reg],
                b: sb.xmm[reg],
            });
        }
    }
    let mxcsr_mask = match (limits.no_mxcsr_status, limits.no_mxcsr_de) {
        (true, _) => !0x3f,
        (false, true) => !0x2,
        _ => !0,
    };
    if (sa.mxcsr ^ sb.mxcsr) & mxcsr_mask != 0 {
        d.push(Diff::Mxcsr {
            a: sa.mxcsr,
            b: sb.mxcsr,
        });
    }
    let differ: Vec<usize> = (0..sa.mem.len().min(sb.mem.len()))
        .filter(|&i| sa.mem[i] != sb.mem[i])
        .collect();
    if let Some(&offset) = differ.first() {
        d.push(Diff::Mem {
            offset,
            a: sa.mem[offset],
            b: sb.mem[offset],
            count: differ.len(),
        });
    } else if sa.mem.len() != sb.mem.len() {
        let offset = sa.mem.len().min(sb.mem.len());
        d.push(Diff::Mem {
            offset,
            a: 0,
            b: 0,
            count: sa.mem.len().abs_diff(sb.mem.len()),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fault, State};

    fn case(code: &[u8]) -> Case {
        Case {
            code: code.to_vec(),
            code_base: 0,
            gpr: [0; 16],
            rflags: 2,
            xmm: [0; 16],
            mxcsr: 0x1f80,
            mem_base: 0,
            mem: vec![0; 16],
        }
    }

    fn state() -> State {
        State {
            gpr: [0; 16],
            rflags: 2,
            xmm: [0; 16],
            mxcsr: 0x1f80,
            mem: vec![0; 16],
        }
    }

    #[test]
    fn undefined_flags_are_masked() {
        let c = case(&[0x48, 0xf7, 0xe3]); // mul rbx
        let mut b = state();
        b.rflags |= flags::ZF | flags::PF;
        assert!(compare(&c, &Ok(state()), &Ok(b.clone())).is_empty());
        b.rflags |= flags::CF;
        assert_eq!(compare(&c, &Ok(state()), &Ok(b)).len(), 1);
    }

    #[test]
    fn fault_class_and_rip() {
        let c = case(&[0x90]);
        let f = |rip| {
            Err(Fault {
                kind: FaultKind::Divide,
                rip: Some(rip),
                addr: None,
                detail: String::new(),
                state: None,
            })
        };
        assert!(compare(&c, &f(1), &f(1)).is_empty());
        assert_eq!(
            compare(&c, &f(1), &f(2)),
            vec![Diff::FaultRip { a: 1, b: 2 }]
        );
        assert_eq!(compare(&c, &f(1), &Ok(state()))[0].class(), "fault");
    }

    #[test]
    fn fault_state_masks_flags_undefined_before_the_fault() {
        // mul rbx (SF/ZF/AF/PF undefined); div rcx faults at code_base + 3.
        let c = case(&[0x48, 0xf7, 0xe3, 0x48, 0xf7, 0xf1]);
        let prefix = case(&c.code[..3]);
        let rip = c.code_base + 3;
        let f = |s: State| {
            Err(Fault {
                kind: FaultKind::Divide,
                rip: Some(rip),
                addr: None,
                detail: String::new(),
                state: Some(Box::new(s)),
            })
        };
        let check = |o| {
            compare_fault_state(
                &prefix,
                &state(),
                FaultKind::Divide,
                rip,
                &o,
                Limits::default(),
            )
        };
        let mut b = state();
        b.rflags |= flags::ZF;
        assert!(check(f(b.clone())).is_empty());
        b.gpr[2] = 1;
        assert_eq!(check(f(b.clone()))[0].class(), "gpr");
        // Plain `compare` leaves fault states alone (reference contexts are wrong).
        assert!(compare(&c, &f(state()), &f(b)).is_empty());
    }
}
