use serde::{Deserialize, Serialize};
use std::fmt;

/// Input to an executor: code, initial registers and a sandbox.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub code: Vec<u8>,
    pub code_base: u64,
    /// RAX..R15 in encoding order (see [`crate::GPR_NAMES`]).
    pub gpr: [u64; 16],
    pub rflags: u64,
    pub xmm: [u128; 16],
    pub mxcsr: u32,
    pub mem_base: u64,
    pub mem: Vec<u8>,
}

/// Machine state after a case ran to completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub gpr: [u64; 16],
    pub rflags: u64,
    pub xmm: [u128; 16],
    pub mxcsr: u32,
    pub mem: Vec<u8>,
}

/// Guest exception class. Only the class is compared across executors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FaultKind {
    /// #DE: divide by zero or quotient overflow.
    Divide,
    /// #UD.
    InvalidOpcode,
    /// #GP, #SS, #PF, #AC: any memory or protection fault.
    Access,
    /// #XM: unmasked SSE exception.
    SimdFloat,
    /// #DB / #BP.
    Trap,
    /// Did not reach the end of the code in time.
    Timeout,
    /// The executor itself failed (helper died, mapping refused). Not a guest result.
    Harness,
}

/// A guest fault (or harness failure) instead of a final state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub kind: FaultKind,
    /// Address of the faulting instruction, when the executor knows it.
    pub rip: Option<u64>,
    /// Faulting data address, when known.
    pub addr: Option<u64>,
    pub detail: String,
    /// Guest state at the fault (RIP = the faulting instruction), when the
    /// executor delivers it exactly. Compared when both sides have it.
    pub state: Option<Box<State>>,
}

impl Fault {
    pub fn harness(detail: impl Into<String>) -> Self {
        Fault {
            kind: FaultKind::Harness,
            rip: None,
            addr: None,
            detail: detail.into(),
            state: None,
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.kind)?;
        if let Some(r) = self.rip {
            write!(f, " rip={r:#x}")?;
        }
        if let Some(a) = self.addr {
            write!(f, " addr={a:#x}")?;
        }
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        Ok(())
    }
}

pub type Outcome = Result<State, Fault>;

/// On-disk form: hex strings, trailing zero bytes of `mem` trimmed.
#[derive(Serialize, Deserialize)]
struct CaseFile {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    note: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    asm: String,
    code: String,
    code_base: String,
    gpr: Vec<String>,
    rflags: String,
    xmm: Vec<String>,
    mxcsr: String,
    mem_base: String,
    mem_len: usize,
    mem: String,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>, String> {
    if !s.len().is_multiple_of(2) {
        return Err("odd hex length".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn num(s: &str) -> Result<u128, String> {
    let t = s.trim_start_matches("0x");
    u128::from_str_radix(t, 16).map_err(|e| format!("{s}: {e}"))
}

impl Case {
    /// Serialise as pretty JSON. `note` and `asm` are free-form context.
    pub fn to_json(&self, note: &str, asm: &str) -> String {
        let end = self.mem.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let f = CaseFile {
            note: note.into(),
            asm: asm.into(),
            code: hex(&self.code),
            code_base: format!("{:#x}", self.code_base),
            gpr: self.gpr.iter().map(|v| format!("{v:#018x}")).collect(),
            rflags: format!("{:#x}", self.rflags),
            xmm: self.xmm.iter().map(|v| format!("{v:#034x}")).collect(),
            mxcsr: format!("{:#x}", self.mxcsr),
            mem_base: format!("{:#x}", self.mem_base),
            mem_len: self.mem.len(),
            mem: hex(&self.mem[..end]),
        };
        serde_json::to_string_pretty(&f).expect("serialise case")
    }

    pub fn from_json(s: &str) -> Result<Case, String> {
        let f: CaseFile = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let mut mem = unhex(&f.mem)?;
        if mem.len() > f.mem_len {
            return Err("mem longer than mem_len".into());
        }
        mem.resize(f.mem_len, 0);
        let gpr: Vec<u64> = f
            .gpr
            .iter()
            .map(|s| num(s).map(|v| v as u64))
            .collect::<Result<_, _>>()?;
        let xmm: Vec<u128> = f.xmm.iter().map(|s| num(s)).collect::<Result<_, _>>()?;
        Ok(Case {
            code: unhex(&f.code)?,
            code_base: num(&f.code_base)? as u64,
            gpr: gpr.try_into().map_err(|_| "need 16 gpr")?,
            rflags: num(&f.rflags)? as u64,
            xmm: xmm.try_into().map_err(|_| "need 16 xmm")?,
            mxcsr: num(&f.mxcsr)? as u32,
            mem_base: num(&f.mem_base)? as u64,
            mem,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        let mut c = Case {
            code: vec![0x48, 0x01, 0xd8],
            code_base: crate::CODE_BASE,
            gpr: [7; 16],
            rflags: 0x202,
            xmm: [u128::MAX; 16],
            mxcsr: 0x1f80,
            mem_base: crate::MEM_BASE,
            mem: vec![0; 64],
        };
        c.mem[3] = 9;
        let back = Case::from_json(&c.to_json("n", "add rax, rbx")).unwrap();
        assert_eq!(c, back);
    }
}
