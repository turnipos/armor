//! Unicorn executor: an independent software x86-64 (QEMU TCG, Unicorn 2.1)
//! used to cross-check Rosetta. Neither is ground truth; see docs/verification.md.

use crate::{Case, Executor, Fault, FaultKind, Limits, Outcome, State};
use unicorn_engine::{Arch, Mode, Prot, RegisterX86 as R, uc_error};

const GPRS: [R; 16] = [
    R::RAX,
    R::RCX,
    R::RDX,
    R::RBX,
    R::RSP,
    R::RBP,
    R::RSI,
    R::RDI,
    R::R8,
    R::R9,
    R::R10,
    R::R11,
    R::R12,
    R::R13,
    R::R14,
    R::R15,
];
const XMMS: [R; 16] = [
    R::XMM0,
    R::XMM1,
    R::XMM2,
    R::XMM3,
    R::XMM4,
    R::XMM5,
    R::XMM6,
    R::XMM7,
    R::XMM8,
    R::XMM9,
    R::XMM10,
    R::XMM11,
    R::XMM12,
    R::XMM13,
    R::XMM14,
    R::XMM15,
];
const PAGE: u64 = 0x1000;

/// Unicorn 2.1 is QEMU 5.0 TCG, which never sets MXCSR exception flags
/// (measured: every inexact SSE op disagrees with Rosetta on PE).
pub const LIMITS: Limits = Limits {
    no_mxcsr_status: true,
    no_mxcsr_de: false,
};

#[derive(Default)]
struct Data {
    intr: Option<u32>,
}

/// Unicorn executor. Reuses one engine and its mappings across cases.
pub struct Unicorn {
    uc: unicorn_engine::Unicorn<'static, Data>,
    code_map: Option<(u64, u64)>,
    mem_map: Option<(u64, u64)>,
    /// Per-case limit in microseconds.
    pub timeout_us: u64,
}

impl std::fmt::Debug for Unicorn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Unicorn")
            .field("code_map", &self.code_map)
            .field("mem_map", &self.mem_map)
            .finish()
    }
}

fn round_up(n: u64) -> u64 {
    n.div_ceil(PAGE).max(1) * PAGE
}

impl Unicorn {
    pub fn new() -> Result<Self, uc_error> {
        Ok(Unicorn {
            uc: Self::engine()?,
            code_map: None,
            mem_map: None,
            timeout_us: 1_000_000,
        })
    }

    fn engine() -> Result<unicorn_engine::Unicorn<'static, Data>, uc_error> {
        let mut uc =
            unicorn_engine::Unicorn::new_with_data(Arch::X86, Mode::MODE_64, Data::default())?;
        uc.add_intr_hook(|uc, intno| {
            uc.get_data_mut().intr = Some(intno);
            let _ = uc.emu_stop();
        })?;
        Ok(uc)
    }

    /// A stop requested from a hook can leak into the next `emu_start`
    /// (observed: the next case "finished" at its first instruction), so any
    /// case that did not end cleanly gets a fresh engine afterwards.
    fn reset(&mut self) {
        if let Ok(uc) = Self::engine() {
            self.uc = uc;
            self.code_map = None;
            self.mem_map = None;
        }
    }

    fn ensure(&mut self, code: bool, base: u64, len: u64, prot: Prot) -> Result<(), uc_error> {
        let want = (base, round_up(len));
        let slot = if code {
            &mut self.code_map
        } else {
            &mut self.mem_map
        };
        if *slot == Some(want) {
            return Ok(());
        }
        if let Some((b, l)) = slot.take() {
            self.uc.mem_unmap(b, l)?;
        }
        self.uc.mem_map(want.0, want.1, prot)?;
        let slot = if code {
            &mut self.code_map
        } else {
            &mut self.mem_map
        };
        *slot = Some(want);
        Ok(())
    }

    fn setup(&mut self, c: &Case) -> Result<(), uc_error> {
        // Unmap both first so a moved region never overlaps a stale one.
        if self.code_map != Some((c.code_base, round_up(c.code.len() as u64 + 16)))
            || self.mem_map != Some((c.mem_base, round_up(c.mem.len() as u64)))
        {
            for (b, l) in [self.code_map.take(), self.mem_map.take()]
                .into_iter()
                .flatten()
            {
                self.uc.mem_unmap(b, l)?;
            }
        }
        self.ensure(true, c.code_base, c.code.len() as u64 + 16, Prot::ALL)?;
        if !c.mem.is_empty() {
            self.ensure(
                false,
                c.mem_base,
                c.mem.len() as u64,
                Prot::READ | Prot::WRITE,
            )?;
            self.uc.mem_write(c.mem_base, &c.mem)?;
        }
        self.uc.mem_write(c.code_base, &c.code)?;
        // Drop translated blocks from the previous case at this address.
        self.uc
            .ctl_remove_cache(c.code_base, c.code_base + c.code.len() as u64 + 16)?;
        for (r, v) in GPRS.iter().zip(c.gpr) {
            self.uc.reg_write(*r, v)?;
        }
        self.uc.reg_write(R::RFLAGS, c.rflags)?;
        for (r, v) in XMMS.iter().zip(c.xmm) {
            self.uc.reg_write_long(*r, &v.to_le_bytes())?;
        }
        self.uc.reg_write(R::MXCSR, c.mxcsr as u64)?;
        self.uc.get_data_mut().intr = None;
        Ok(())
    }

    /// A guest fault; QEMU restores the state of the faulting instruction.
    fn fault(&self, kind: FaultKind, detail: String, c: &Case) -> Fault {
        let rip = self.uc.reg_read(R::RIP).ok();
        let exact = !matches!(kind, FaultKind::Timeout | FaultKind::Harness);
        Fault {
            kind,
            rip: (kind != FaultKind::Timeout).then_some(rip).flatten(),
            addr: None,
            detail,
            state: exact
                .then(|| self.read_state(c).ok())
                .flatten()
                .map(Box::new),
        }
    }

    fn read_state(&self, c: &Case) -> Result<State, uc_error> {
        let mut gpr = [0u64; 16];
        for (g, r) in gpr.iter_mut().zip(GPRS) {
            *g = self.uc.reg_read(r)?;
        }
        let mut xmm = [0u128; 16];
        for (x, r) in xmm.iter_mut().zip(XMMS) {
            let b = self.uc.reg_read_long(r)?;
            *x = u128::from_le_bytes(b[..16].try_into().expect("16-byte xmm"));
        }
        Ok(State {
            gpr,
            rflags: self.uc.reg_read(R::RFLAGS)?,
            xmm,
            mxcsr: self.uc.reg_read(R::MXCSR)? as u32,
            mem: self.uc.mem_read_as_vec(c.mem_base, c.mem.len())?,
        })
    }
}

impl Executor for Unicorn {
    fn name(&self) -> &str {
        "unicorn"
    }

    fn limits(&self) -> Limits {
        LIMITS
    }

    fn run(&mut self, c: &Case) -> Outcome {
        let out = self.run_inner(c);
        if out.is_err() {
            self.reset();
        }
        out
    }
}

impl Unicorn {
    fn run_inner(&mut self, c: &Case) -> Outcome {
        if let Err(e) = self.setup(c) {
            // Leave a clean slate for the next case.
            for (b, l) in [self.code_map.take(), self.mem_map.take()]
                .into_iter()
                .flatten()
            {
                let _ = self.uc.mem_unmap(b, l);
            }
            return Err(Fault::harness(format!("setup: {e:?}")));
        }
        let end = c.code_base + c.code.len() as u64;
        let res = self.uc.emu_start(c.code_base, end, self.timeout_us, 0);
        if let Some(n) = self.uc.get_data().intr {
            let kind = match n {
                0 => FaultKind::Divide,
                6 => FaultKind::InvalidOpcode,
                1 | 3 => FaultKind::Trap,
                19 => FaultKind::SimdFloat,
                10..=14 | 17 => FaultKind::Access,
                _ => FaultKind::Harness,
            };
            return Err(self.fault(kind, format!("vector {n}"), c));
        }
        if let Err(e) = res {
            let kind = match e {
                uc_error::INSN_INVALID => FaultKind::InvalidOpcode,
                uc_error::READ_UNMAPPED
                | uc_error::WRITE_UNMAPPED
                | uc_error::FETCH_UNMAPPED
                | uc_error::READ_PROT
                | uc_error::WRITE_PROT
                | uc_error::FETCH_PROT
                | uc_error::READ_UNALIGNED
                | uc_error::WRITE_UNALIGNED
                | uc_error::FETCH_UNALIGNED => FaultKind::Access,
                _ => FaultKind::Harness,
            };
            return Err(self.fault(kind, format!("{e:?}"), c));
        }
        let rip = self.uc.reg_read(R::RIP).unwrap_or(0);
        if rip != end {
            return Err(self.fault(FaultKind::Timeout, format!("stopped at {rip:#x}"), c));
        }
        self.read_state(c)
            .map_err(|e| Fault::harness(format!("read back: {e:?}")))
    }
}

/// Serve the [`crate::wire`] protocol on stdin/stdout with a Unicorn engine.
/// Run this in a child process (see [`crate::process::Process::spawn`]):
/// Unicorn aborts the whole process on some inputs.
pub fn serve() -> std::io::Result<()> {
    use std::io::{BufReader, BufWriter, Write};
    let mut u = Unicorn::new().map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    let mut r = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    let mut w = BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    while let Some((case, timeout_ms)) = crate::wire::read_case(&mut r)? {
        u.timeout_us = u64::from(timeout_ms) * 1000;
        let o = u.run(&case);
        crate::wire::write_outcome(&mut w, &o)?;
        if r.buffer().is_empty() {
            w.flush()?;
        }
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CODE_BASE, MEM_BASE};

    #[test]
    fn add_and_div0() {
        let mut u = Unicorn::new().unwrap();
        let mut gpr = [0u64; 16];
        gpr[0] = u64::MAX;
        gpr[3] = 1;
        gpr[4] = MEM_BASE + 0x800;
        let c = Case {
            code: vec![0x48, 0x01, 0xd8],
            code_base: CODE_BASE,
            gpr,
            rflags: 2,
            xmm: [0; 16],
            mxcsr: 0x1f80,
            mem_base: MEM_BASE,
            mem: vec![0; 0x1000],
        };
        let s = u.run(&c).unwrap();
        assert_eq!(s.gpr[0], 0);
        assert_eq!(s.rflags & 0x41, 0x41);
        let d = Case {
            code: vec![0x48, 0xf7, 0xf1],
            ..c.clone()
        };
        let f = u.run(&d).unwrap_err();
        assert_eq!(f.kind, FaultKind::Divide);
        assert_eq!(f.rip, Some(CODE_BASE));
        // The case after a fault must run normally (stop requests must not leak).
        assert_eq!(u.run(&c).unwrap().gpr[0], 0);
    }

    #[test]
    fn empty_code_returns_the_input_state() {
        let mut u = Unicorn::new().unwrap();
        let mut gpr = [0u64; 16];
        for (i, g) in gpr.iter_mut().enumerate() {
            *g = 0x0101_0101_0101_0101u64.wrapping_mul(i as u64 + 1);
        }
        let mut xmm = [0u128; 16];
        for (i, x) in xmm.iter_mut().enumerate() {
            *x = u128::MAX / (i as u128 + 2);
        }
        let c = Case {
            code: vec![],
            code_base: CODE_BASE,
            gpr,
            rflags: 0x8d5 | 2,
            xmm,
            mxcsr: 0x1f80 | 0x6000 | 0x8040 | 0x3f,
            mem_base: MEM_BASE,
            mem: (0..0x1000).map(|i| i as u8).collect(),
        };
        let s = u.run(&c).unwrap();
        assert_eq!(s.gpr, c.gpr);
        assert_eq!(s.xmm, c.xmm);
        assert_eq!(
            s.rflags & crate::flags::COMPARED,
            c.rflags & crate::flags::COMPARED
        );
        assert_eq!(s.mxcsr, c.mxcsr);
        assert_eq!(s.mem, c.mem);
    }
}
