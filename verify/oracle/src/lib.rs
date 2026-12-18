//! Armor correctness oracle.
//!
//! A [`Case`] is straight-line x86-64 code plus an initial machine state and a
//! sandbox memory region. An [`Executor`] runs it and returns the final
//! [`State`] or a [`Fault`]. [`compare`] diffs two outcomes, masking flags the
//! Intel SDM leaves undefined (see [`flags`]).
//!
//! Executors: [`process::Process::rosetta`] (native x86-64 helper process,
//! under Rosetta on Apple Silicon) and `unicorn::Unicorn` (QEMU-derived
//! emulator; in-process, or out of process via `unicorn::serve` so its
//! crashes stay contained). Armor's own runner implements the same trait later.

mod case;
mod compare;
pub mod flags;
pub mod process;
#[cfg(feature = "unicorn")]
pub mod unicorn;
pub mod wire;

pub use case::{Case, Fault, FaultKind, Outcome, State};
pub use compare::{Diff, compare, compare_fault_state, compare_with};

/// Default address of the case code. Both executors map code here. Under
/// Rosetta, x86-64 processes can't map 0x10_0000_0000 or 0x20_0000_0000
/// (measured 2026-12-10), and native arm64 processes on macOS 27 find
/// 8–48 GiB reserved (shared region), so the bases sit at 512 GiB, free in both.
pub const CODE_BASE: u64 = 0x80_0000_0000;
/// Default sandbox base. Generated cases keep every access inside it.
pub const MEM_BASE: u64 = 0x80_0010_0000;

/// GPR names in x86 encoding order (the index into `Case::gpr` / `State::gpr`).
pub const GPR_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

/// State an executor knowingly does not model. [`compare_with`] skips it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// MXCSR exception status bits (IE, DE, ZE, OE, UE, PE) are not updated.
    pub no_mxcsr_status: bool,
    /// MXCSR.DE is wrong for this case (an adjudicated reference erratum).
    pub no_mxcsr_de: bool,
}

impl Limits {
    pub fn union(self, o: Limits) -> Limits {
        Limits {
            no_mxcsr_status: self.no_mxcsr_status || o.no_mxcsr_status,
            no_mxcsr_de: self.no_mxcsr_de || o.no_mxcsr_de,
        }
    }
}

/// Something that can execute a [`Case`]: Rosetta, Unicorn, later Armor itself.
///
/// Contract for implementors:
/// - Map `case.code` at `case.code_base` and `case.mem` at `case.mem_base`.
///   Nothing else is mapped for the guest except what the implementation needs.
/// - Load `gpr`, `rflags` (status flags + DF; bit 1 set), `xmm`, `mxcsr`, then
///   start at `code_base` and stop when RIP reaches `code_base + code.len()`.
/// - Return the final GPRs, RFLAGS, XMM0–15, MXCSR and the sandbox bytes, or a
///   [`Fault`] for the first guest exception. Never panic on guest behaviour.
pub trait Executor {
    /// Short stable name used on the command line and in reports.
    fn name(&self) -> &str;
    /// Run one case.
    fn run(&mut self, case: &Case) -> Outcome;
    /// Known modelling gaps; Armor's runner must keep the default (none).
    fn limits(&self) -> Limits {
        Limits::default()
    }
    /// Run many cases; implementations override this to pipeline.
    fn run_batch(&mut self, cases: &[Case]) -> Vec<Outcome> {
        cases.iter().map(|c| self.run(c)).collect()
    }
}
