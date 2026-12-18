//! Memory-ordering litmus tests as data, plus a runner API.
//!
//! A [`Test`] is a few threads of loads/stores/fences over shared locations.
//! A [`Runner`] executes it many times and returns a histogram of observed
//! register outcomes; [`check`] counts outcomes x86-TSO forbids.
//! [`RosettaRunner`] runs native x86-64 code under Rosetta (Apple Silicon's
//! hardware TSO mode, so it proves nothing about Armor's mapping).
//! [`armor::ArmorRunner`] translates each thread with Armor and runs it on a
//! weakly ordered arm64 core, litmus7-style (unrolled over fresh locations).

use std::collections::BTreeMap;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod armor;

/// One operation of a litmus thread. Locations are 64 bytes apart; values are 64-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `mov qword [loc], val`
    Store { loc: u8, val: u32 },
    /// `mov reg, qword [loc]`
    Load { loc: u8, reg: u8 },
    /// `mfence`
    Fence,
    /// 16-byte store of `val` (zero-extended): `movq xmm0, rax; movdqu [loc], xmm0`
    VStore { loc: u8, val: u32 },
    /// 16-byte load; the low 8 bytes go to `reg`.
    VLoad { loc: u8, reg: u8 },
    /// `lock add qword [loc], 0` (a full fence on x86)
    LockAdd { loc: u8 },
    /// [`Op::Store`] whose instruction PE `/volatileMetadata` lists as a
    /// volatile access (MSVC `volatile`); runners with metadata on fence it.
    VolStore { loc: u8, val: u32 },
    /// [`Op::Load`] listed as a volatile access.
    VolLoad { loc: u8, reg: u8 },
    /// `mov kept_reg, qword [loc]`: the value stays in a register (`r8 + reg`,
    /// i386 `eax`/`ebx`/`edx`/`ebp`) and goes to `reg` only after the last op,
    /// so no output store sits between loads ([`reuse_tests`]). `reg` < 4.
    LoadKeep { loc: u8, reg: u8 },
    /// `mov kept[to], kept[from]`: a load the code reuses by hand
    /// ([`reuse_controls`]).
    Copy { from: u8, to: u8 },
    /// `mov kept[reg], val`: a stored value the code forwards by hand.
    Const { reg: u8, val: u32 },
}

impl Op {
    fn loc(&self) -> Option<u8> {
        match *self {
            Op::Store { loc, .. }
            | Op::Load { loc, .. }
            | Op::VStore { loc, .. }
            | Op::VLoad { loc, .. }
            | Op::VolStore { loc, .. }
            | Op::VolLoad { loc, .. }
            | Op::LoadKeep { loc, .. }
            | Op::LockAdd { loc } => Some(loc),
            Op::Fence | Op::Copy { .. } | Op::Const { .. } => None,
        }
    }

    pub fn reg(&self) -> Option<u8> {
        match *self {
            Op::Load { reg, .. }
            | Op::VLoad { reg, .. }
            | Op::VolLoad { reg, .. }
            | Op::LoadKeep { reg, .. }
            | Op::Copy { to: reg, .. }
            | Op::Const { reg, .. } => Some(reg),
            _ => None,
        }
    }
}

/// A litmus test. Outcomes are the loaded registers, thread-major.
#[derive(Clone, Debug)]
pub struct Test {
    pub name: &'static str,
    pub threads: Vec<Vec<Op>>,
    /// Locations whose final values follow the registers in each outcome.
    pub finals: Vec<u8>,
    /// Outcomes x86-TSO forbids. `None` matches any value.
    pub forbidden: Vec<Vec<Option<u64>>>,
    /// An outcome TSO allows but sequential consistency forbids, if any:
    /// seeing it proves the harness really races.
    pub relaxed: Option<Vec<u64>>,
}

impl Test {
    pub fn nlocs(&self) -> u32 {
        let max = self.threads.iter().flatten().filter_map(|op| op.loc());
        max.max().map_or(0, |m| m as u32 + 1)
    }

    /// Registers per thread (highest register index + 1).
    pub fn nregs(&self) -> Vec<u32> {
        self.threads
            .iter()
            .map(|t| {
                t.iter()
                    .filter_map(|op| op.reg().map(|r| r as u32 + 1))
                    .max()
                    .unwrap_or(0)
            })
            .collect()
    }
}

/// Outcome → how many iterations produced it.
pub type Histogram = BTreeMap<Vec<u64>, u64>;

/// Executes a litmus test `iterations` times.
pub trait Runner {
    fn name(&self) -> &str;
    fn run(&mut self, test: &Test, iterations: u32) -> Result<Histogram, String>;
}

/// The standard shapes. Location 0 = x, 1 = y.
pub fn tests() -> Vec<Test> {
    use Op::*;
    let (x, y) = (0, 1);
    vec![
        Test {
            name: "MP",
            threads: vec![
                vec![Store { loc: x, val: 1 }, Store { loc: y, val: 1 }],
                vec![Load { loc: y, reg: 0 }, Load { loc: x, reg: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0)]],
            relaxed: None,
        },
        Test {
            name: "SB",
            threads: vec![
                vec![Store { loc: x, val: 1 }, Load { loc: y, reg: 0 }],
                vec![Store { loc: y, val: 1 }, Load { loc: x, reg: 0 }],
            ],
            finals: vec![],
            forbidden: vec![],
            relaxed: Some(vec![0, 0]),
        },
        Test {
            name: "SB+mfences",
            threads: vec![
                vec![Store { loc: x, val: 1 }, Fence, Load { loc: y, reg: 0 }],
                vec![Store { loc: y, val: 1 }, Fence, Load { loc: x, reg: 0 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(0), Some(0)]],
            relaxed: None,
        },
        Test {
            name: "LB",
            threads: vec![
                vec![Load { loc: x, reg: 0 }, Store { loc: y, val: 1 }],
                vec![Load { loc: y, reg: 0 }, Store { loc: x, val: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(1)]],
            relaxed: None,
        },
        Test {
            name: "IRIW",
            threads: vec![
                vec![Store { loc: x, val: 1 }],
                vec![Store { loc: y, val: 1 }],
                vec![Load { loc: x, reg: 0 }, Load { loc: y, reg: 1 }],
                vec![Load { loc: y, reg: 0 }, Load { loc: x, reg: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0), Some(1), Some(0)]],
            relaxed: None,
        },
        Test {
            name: "2+2W",
            threads: vec![
                vec![Store { loc: x, val: 1 }, Store { loc: y, val: 2 }],
                vec![Store { loc: y, val: 1 }, Store { loc: x, val: 2 }],
            ],
            finals: vec![x, y],
            forbidden: vec![vec![Some(1), Some(1)]],
            relaxed: None,
        },
        Test {
            name: "R+mfence",
            threads: vec![
                vec![Store { loc: x, val: 1 }, Store { loc: y, val: 1 }],
                vec![Store { loc: y, val: 2 }, Fence, Load { loc: x, reg: 0 }],
            ],
            finals: vec![y],
            forbidden: vec![vec![Some(0), Some(2)]],
            relaxed: None,
        },
        Test {
            name: "S",
            threads: vec![
                vec![Store { loc: x, val: 2 }, Store { loc: y, val: 1 }],
                vec![Load { loc: y, reg: 0 }, Store { loc: x, val: 1 }],
            ],
            finals: vec![x],
            forbidden: vec![vec![Some(1), Some(2)]],
            relaxed: None,
        },
        Test {
            name: "MP+vec",
            threads: vec![
                vec![VStore { loc: x, val: 1 }, Store { loc: y, val: 1 }],
                vec![Load { loc: y, reg: 0 }, VLoad { loc: x, reg: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0)]],
            relaxed: None,
        },
        Test {
            name: "SB+lock",
            threads: vec![
                vec![
                    Store { loc: x, val: 1 },
                    LockAdd { loc: 2 },
                    Load { loc: y, reg: 0 },
                ],
                vec![
                    Store { loc: y, val: 1 },
                    LockAdd { loc: 3 },
                    Load { loc: x, reg: 0 },
                ],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(0), Some(0)]],
            relaxed: None,
        },
    ]
    .into_iter()
    .chain(reuse_tests())
    .collect()
}

/// Load reuse (`Options::tso_forward`): reloads and store forwarding with
/// no output store between the loads, so the optimiser sees them.
pub fn reuse_tests() -> Vec<Test> {
    use Op::*;
    let (x, y) = (0, 1);
    vec![
        // Reload across an ordered load: once `y` reads 1, the reload of `x`
        // must read 1 (MP). Reusing the first `x` would allow 0, 1, 0.
        Test {
            name: "MP+reload",
            threads: vec![
                vec![Store { loc: x, val: 1 }, Store { loc: y, val: 1 }],
                vec![
                    LoadKeep { loc: x, reg: 0 },
                    LoadKeep { loc: y, reg: 1 },
                    LoadKeep { loc: x, reg: 2 },
                ],
            ],
            finals: vec![],
            forbidden: vec![vec![None, Some(1), Some(0)]],
            relaxed: None,
        },
        // Store forwarding across an ordered load: if `y` reads 1, thread 0's
        // `x = 2` is visible, so the reload sees 2 unless thread 1's `x = 1`
        // is still buffered, and then it lands last (final x = 1).
        // Forwarding the 1 regardless would allow 1, 1 with final x = 2.
        Test {
            name: "MP+storefwd",
            threads: vec![
                vec![Store { loc: x, val: 2 }, Store { loc: y, val: 1 }],
                vec![
                    Store { loc: x, val: 1 },
                    LoadKeep { loc: y, reg: 0 },
                    LoadKeep { loc: x, reg: 1 },
                ],
            ],
            finals: vec![x],
            forbidden: vec![vec![Some(1), Some(1), Some(2)]],
            relaxed: None,
        },
        // Reload across a disjoint store (reused under `tso_forward`):
        // coherence holds.
        Test {
            name: "CoRR+reload",
            threads: vec![
                vec![Store { loc: x, val: 1 }],
                vec![
                    LoadKeep { loc: x, reg: 0 },
                    Store { loc: y, val: 1 },
                    LoadKeep { loc: x, reg: 1 },
                ],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0)]],
            relaxed: None,
        },
        // Store, disjoint store, reload (forwarded under `tso_forward`):
        // reads its own 1 or thread 0's later 2, and a 2 means thread 0's
        // store landed last.
        Test {
            name: "CoWR+fwd",
            threads: vec![
                vec![Store { loc: x, val: 2 }],
                vec![
                    Store { loc: x, val: 1 },
                    Store { loc: y, val: 1 },
                    LoadKeep { loc: x, reg: 0 },
                ],
            ],
            finals: vec![x],
            forbidden: vec![vec![Some(0), None], vec![Some(2), Some(1)]],
            relaxed: None,
        },
    ]
}

/// [`reuse_tests`] with the reuse done by hand in the guest code ([`Op::Copy`]):
/// what an unsound `tso_forward` would emit. Any x86-TSO machine shows their
/// forbidden outcomes, which proves the shapes can catch one.
pub fn reuse_controls() -> Vec<Test> {
    use Op::*;
    let mut v = reuse_tests();
    v.truncate(2);
    v[0].name = "MP+reload (hand-reused)";
    v[0].threads[1][2] = Copy { from: 0, to: 2 };
    v[1].name = "MP+storefwd (hand-forwarded)";
    v[1].threads[1][2] = Const { reg: 1, val: 1 };
    v
}

/// Seqlock halves under PE `/volatileMetadata` (location 0 = data, 1 = the
/// sequence word): unlisted accesses relax, listed ones keep TSO and get
/// fences. Each forbidden outcome is "saw the new
/// data but the old sequence" (a torn seqlock read).
pub fn vmeta_tests() -> Vec<Test> {
    use Op::*;
    let (data, seq) = (0, 1);
    vec![
        // Reader side: a plain load must not complete after a later listed
        // load (`ldapr` orders only later accesses). The writer is fenced.
        Test {
            name: "MP+vmeta-reader",
            threads: vec![
                vec![
                    VolStore { loc: seq, val: 1 },
                    Fence,
                    Store { loc: data, val: 1 },
                ],
                vec![Load { loc: data, reg: 0 }, VolLoad { loc: seq, reg: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0)]],
            relaxed: None,
        },
        // Writer side: a plain store must not become visible before an
        // earlier listed store (`stlr` orders only earlier accesses). The
        // reader is fenced.
        Test {
            name: "MP+vmeta-writer",
            threads: vec![
                vec![VolStore { loc: seq, val: 1 }, Store { loc: data, val: 1 }],
                vec![Load { loc: data, reg: 0 }, Fence, Load { loc: seq, reg: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0)]],
            relaxed: None,
        },
        // Both sides, no `mfence` anywhere: the seqlock as MSVC compiles it.
        Test {
            name: "seqlock+vmeta",
            threads: vec![
                vec![VolStore { loc: seq, val: 1 }, Store { loc: data, val: 1 }],
                vec![Load { loc: data, reg: 0 }, VolLoad { loc: seq, reg: 1 }],
            ],
            finals: vec![],
            forbidden: vec![vec![Some(1), Some(0)]],
            relaxed: None,
        },
    ]
}

/// SysV x86-64 code for one thread: `fn(locs: *mut u64 /*rdi*/, out: *mut u64 /*rsi*/)`.
pub fn encode_thread(ops: &[Op]) -> Vec<u8> {
    let mut c = Vec::new();
    for op in ops {
        match *op {
            Op::Store { loc, val } | Op::VolStore { loc, val } => {
                c.extend_from_slice(&[0x48, 0xc7, 0x87]); // mov qword [rdi+disp32], imm32
                c.extend_from_slice(&(loc as u32 * 64).to_le_bytes());
                c.extend_from_slice(&val.to_le_bytes());
            }
            Op::Load { loc, reg } | Op::VolLoad { loc, reg } => {
                c.extend_from_slice(&[0x48, 0x8b, 0x87]); // mov rax, [rdi+disp32]
                c.extend_from_slice(&(loc as u32 * 64).to_le_bytes());
                c.extend_from_slice(&[0x48, 0x89, 0x86]); // mov [rsi+disp32], rax
                c.extend_from_slice(&(reg as u32 * 8).to_le_bytes());
            }
            Op::Fence => c.extend_from_slice(&[0x0f, 0xae, 0xf0]),
            _ => unreachable!("vector and locked ops run on Armor only"),
        }
    }
    c.push(0xc3);
    c
}

/// Shapes the Rosetta helper can run (plain scalar ops, no final values).
pub fn rosetta_can_run(t: &Test) -> bool {
    t.finals.is_empty()
        && t.threads.iter().flatten().all(|op| {
            matches!(
                op,
                Op::Store { .. }
                    | Op::Load { .. }
                    | Op::VolStore { .. }
                    | Op::VolLoad { .. }
                    | Op::Fence
            )
        })
}

/// Result of [`check`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub iterations: u64,
    /// Iterations that produced a TSO-forbidden outcome. Must be 0.
    pub forbidden: u64,
    /// Iterations that produced the TSO-only (non-SC) outcome.
    pub relaxed: u64,
    pub distinct: usize,
}

pub fn check(t: &Test, h: &Histogram) -> Report {
    let matches = |o: &Vec<u64>, pat: &Vec<Option<u64>>| {
        o.iter().zip(pat).all(|(v, p)| p.is_none_or(|p| p == *v))
    };
    let mut r = Report {
        distinct: h.len(),
        ..Report::default()
    };
    for (o, n) in h {
        r.iterations += n;
        if t.forbidden.iter().any(|p| matches(o, p)) {
            r.forbidden += n;
        }
        if t.relaxed.as_ref() == Some(o) {
            r.relaxed += n;
        }
    }
    r
}

/// Runs litmus tests natively through the oracle's x86-64 helper.
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct RosettaRunner(armor_oracle::process::Process);

#[cfg(target_os = "macos")]
impl RosettaRunner {
    pub fn new() -> std::io::Result<Self> {
        Ok(RosettaRunner(armor_oracle::process::Process::rosetta()?))
    }
}

#[cfg(target_os = "macos")]
impl Runner for RosettaRunner {
    fn name(&self) -> &str {
        "rosetta"
    }

    fn run(&mut self, t: &Test, iterations: u32) -> Result<Histogram, String> {
        let threads: Vec<(Vec<u8>, u32)> = t
            .threads
            .iter()
            .zip(t.nregs())
            .map(|(ops, n)| (encode_thread(ops), n))
            .collect();
        let rows = self
            .0
            .run_litmus(&threads, t.nlocs(), iterations)
            .map_err(|e| e.to_string())?;
        let mut h = Histogram::new();
        for r in rows {
            *h.entry(r).or_default() += 1;
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_are_well_formed() {
        for t in tests()
            .into_iter()
            .chain(vmeta_tests())
            .chain(reuse_controls())
        {
            let n = t.nregs().iter().sum::<u32>() + t.finals.len() as u32;
            for f in &t.forbidden {
                assert_eq!(f.len() as u32, n, "{}", t.name);
            }
            assert!((2..=4).contains(&t.nlocs()), "{}", t.name);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn rosetta_is_tso() {
        let mut r = RosettaRunner::new().unwrap();
        for t in tests()
            .into_iter()
            .chain(vmeta_tests())
            .filter(rosetta_can_run)
        {
            let h = r.run(&t, 5_000).unwrap();
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, 5_000, "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
    }
}
