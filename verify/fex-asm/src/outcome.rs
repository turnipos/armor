//! Host-independent failure classification for the FEX corpus.
use crate::config::{RegKey, XfailList};

/// Result of running one FEX `.asm` test on Armor.
#[derive(Clone, Debug)]
pub enum RunOutcome {
    Pass,
    RegMismatch(Vec<RegDiff>),
    Fail { kind: FailKind, detail: String },
}

/// High-level failure category for triage and reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FailKind {
    Unsupported,
    TranslateError,
    GuestFault,
    Timeout,
    RegMismatch,
    Harness,
}

impl FailKind {
    pub fn as_str(self) -> &'static str {
        match self {
            FailKind::Unsupported => "unsupported",
            FailKind::TranslateError => "translate-err",
            FailKind::GuestFault => "guest-fault",
            FailKind::Timeout => "timeout",
            FailKind::RegMismatch => "reg-mismatch",
            FailKind::Harness => "harness",
        }
    }
}

/// Differences collected only after normal guest termination.
#[derive(Clone, Debug)]
pub enum RegDiff {
    Word(RegKey, u64, u64),
    Lane(RegKey, usize, u64, u64),
    X87(RegKey, (u64, u16), (u64, u64)),
}

impl RegDiff {
    /// Lossless, separate from the human-readable diagnostic. Both the
    /// observed value and the exact bits that differ must match.
    fn signature(&self) -> String {
        let (field, got, want) = match *self {
            Self::Word(reg, got, want) => (reg.display_name(), u128::from(got), u128::from(want)),
            Self::Lane(reg, lane, got, want) => (
                format!("{}[{lane}]", reg.display_name()),
                u128::from(got),
                u128::from(want),
            ),
            Self::X87(reg, (lo, hi), (want_lo, want_hi)) => (
                format!("{}.f80", reg.display_name()),
                u128::from(hi) << 64 | u128::from(lo),
                u128::from(want_hi) << 64 | u128::from(want_lo),
            ),
        };
        format!("{field}={got:x}^{:x}", got ^ want)
    }

    fn detail(&self) -> String {
        match *self {
            Self::Word(reg, got, want) => {
                format!("{} got={got:#018x} want={want:#018x}", reg.display_name())
            }
            Self::Lane(reg, lane, got, want) => format!(
                "{}[{lane}] got={got:#018x} want={want:#018x}",
                reg.display_name()
            ),
            Self::X87(reg, (lo, hi), (want_lo, want_hi)) => format!(
                "{} (x87 f64->f80) got=({lo:#018x}, {hi:#06x}) want=({want_lo:#018x}, {want_hi:#06x})",
                reg.display_name(),
            ),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Verdict<'a> {
    Pass,
    Xpass(&'a str),
    Failure {
        kind: FailKind,
        detail: String,
        xfail: Option<&'a str>,
    },
}

impl XfailList {
    pub fn classify(&self, path: &str, outcome: RunOutcome) -> Verdict<'_> {
        let expected = self.entries.get(path);
        match outcome {
            RunOutcome::Pass => match expected {
                Some(entry) => Verdict::Xpass(&entry.reason),
                None => Verdict::Pass,
            },
            // No timeout, fault, translation or harness error can be excused,
            // even if its diagnostic happens to look like a register delta.
            RunOutcome::Fail { kind, detail } => Verdict::Failure {
                kind,
                detail,
                xfail: None,
            },
            RunOutcome::RegMismatch(diffs) => {
                let signature = diffs
                    .iter()
                    .map(RegDiff::signature)
                    .collect::<Vec<_>>()
                    .join(",");
                let detail = diffs
                    .iter()
                    .map(RegDiff::detail)
                    .collect::<Vec<_>>()
                    .join("; ");
                let xfail = expected
                    .filter(|entry| entry.signature == signature)
                    .map(|entry| entry.reason.as_str());
                Verdict::Failure {
                    kind: FailKind::RegMismatch,
                    detail,
                    xfail,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LISTED: &str = "ASM/X87/D9_EB.asm";
    const OTHER: &str = "ASM/other.asm";

    fn allowlist() -> XfailList {
        XfailList::parse(include_str!("../xfail.txt")).unwrap()
    }

    #[test]
    fn only_listed_passes_are_xpass() {
        let xf = allowlist();
        assert_eq!(xf.classify(OTHER, RunOutcome::Pass), Verdict::Pass);
        assert_eq!(
            xf.classify(LISTED, RunOutcome::Pass),
            Verdict::Xpass(xf.reason(LISTED).unwrap())
        );
    }

    #[test]
    fn listed_precision_mismatch_must_match_every_field_and_bit() {
        let xf = allowlist();
        let (lo, hi) = armor_core::x87::f64_to_f80(std::f64::consts::PI.to_bits());
        let want = (lo ^ 0x235, u64::from(hi));
        let exact = RegDiff::X87(RegKey::Mm(7), (lo, hi), want);
        let mismatch = |diffs| xf.classify(LISTED, RunOutcome::RegMismatch(diffs));
        assert!(matches!(
            mismatch(vec![exact.clone()]),
            Verdict::Failure {
                kind: FailKind::RegMismatch,
                xfail: Some(_),
                ..
            }
        ));
        for verdict in [
            xf.classify(OTHER, RunOutcome::RegMismatch(vec![exact.clone()])),
            mismatch(vec![RegDiff::X87(RegKey::Mm(6), (lo, hi), want)]),
            mismatch(vec![RegDiff::X87(RegKey::Mm(7), (lo + 1, hi), want)]),
            mismatch(vec![RegDiff::X87(
                RegKey::Mm(7),
                (lo, hi),
                (want.0, want.1 + 1),
            )]),
            // The XOR is unchanged, but both the expected and observed values moved.
            mismatch(vec![RegDiff::X87(
                RegKey::Mm(7),
                (lo ^ 1, hi),
                (want.0 ^ 1, want.1),
            )]),
            mismatch(vec![exact, RegDiff::Word(RegKey::Gpr(0), 1, 2)]),
        ] {
            assert!(matches!(
                verdict,
                Verdict::Failure {
                    kind: FailKind::RegMismatch,
                    xfail: None,
                    ..
                }
            ));
        }
    }

    #[test]
    fn no_subset_or_wrong_lane_matches_a_saved_x87_result() {
        let xf = XfailList::parse(
            "ASM/test.asm # design:x87-f64-precision: saved value | XMM0[0]=10^1,XMM0[1]=20^2",
        )
        .unwrap();
        let lane = |n| RegDiff::Lane(RegKey::Xmm(0), n, 0x20, 0x22);
        let first = RegDiff::Lane(RegKey::Xmm(0), 0, 0x10, 0x11);
        let classify = |diffs| xf.classify("ASM/test.asm", RunOutcome::RegMismatch(diffs));
        assert!(matches!(
            classify(vec![first.clone(), lane(1)]),
            Verdict::Failure { xfail: Some(_), .. }
        ));
        assert!(matches!(
            classify(vec![first.clone()]),
            Verdict::Failure { xfail: None, .. }
        ));
        assert!(matches!(
            classify(vec![first, lane(2)]),
            Verdict::Failure { xfail: None, .. }
        ));
    }

    #[test]
    fn listed_runner_errors_stay_unexpected_and_keep_their_diagnostics() {
        let xf = allowlist();
        for kind in [
            FailKind::Timeout,
            FailKind::GuestFault,
            FailKind::Unsupported,
            FailKind::TranslateError,
            FailKind::Harness,
        ] {
            let detail = xf.entries[LISTED].signature.clone();
            assert_eq!(
                xf.classify(
                    LISTED,
                    RunOutcome::Fail {
                        kind,
                        detail: detail.clone()
                    }
                ),
                Verdict::Failure {
                    kind,
                    detail,
                    xfail: None
                }
            );
        }
    }
}
