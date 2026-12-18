//! Binary case protocol (little-endian), shared by the C helper
//! (`helper/helper.c`) and Rust servers such as `crate::unicorn::serve`.
//!
//! ```text
//! request  = case_req (432 B: magic "FLC1", code_len, mem_len, timeout_ms,
//!            code_base, mem_base, gpr[16], rflags, xmm[16], mxcsr, pad) + code + mem
//! response = case_resp (432 B: status, signo, si_code, mem_len, fault_addr,
//!            fault_rip, gpr[16], rflags, xmm[16], mxcsr, has_state) + mem
//! status: 0 = state, 1 = fault (signal numbers as on macOS), 2 = harness error
//! A fault carries the state at the faulting instruction (and mem) when
//! `has_state` is 1.
//! ```

use crate::{Case, Fault, FaultKind, Outcome, State};
use std::io::{self, Read, Write};

pub const MAGIC_CASE: u32 = 0x3143_4c46;
pub const MAGIC_LITMUS: u32 = 0x314c_4c46;
pub const HDR: usize = 432;

// macOS signal numbers and SIGFPE codes.
const SIGILL: i32 = 4;
const SIGTRAP: i32 = 5;
const SIGFPE: i32 = 8;
const SIGBUS: i32 = 10;
const SIGSEGV: i32 = 11;
const SIGALRM: i32 = 14;
const FPE_FLTINV: i32 = 5;
const FPE_INTDIV: i32 = 7;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

pub fn encode_case(c: &Case, timeout_ms: u32, out: &mut Vec<u8>) {
    let start = out.len();
    for v in [
        MAGIC_CASE,
        c.code.len() as u32,
        c.mem.len() as u32,
        timeout_ms,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&c.code_base.to_le_bytes());
    out.extend_from_slice(&c.mem_base.to_le_bytes());
    for g in c.gpr {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out.extend_from_slice(&c.rflags.to_le_bytes());
    for x in c.xmm {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&c.mxcsr.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    debug_assert_eq!(out.len() - start, HDR);
    out.extend_from_slice(&c.code);
    out.extend_from_slice(&c.mem);
}

/// Server side: next request, or `None` at end of input.
pub fn read_case(r: &mut impl Read) -> io::Result<Option<(Case, u32)>> {
    let mut h = [0u8; HDR];
    match r.read_exact(&mut h) {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        x => x?,
    }
    if u32_at(&h, 0) != MAGIC_CASE {
        return Err(io::Error::other("bad case magic"));
    }
    let (code_len, mem_len, timeout_ms) = (
        u32_at(&h, 4) as usize,
        u32_at(&h, 8) as usize,
        u32_at(&h, 12),
    );
    let mut gpr = [0u64; 16];
    for (i, g) in gpr.iter_mut().enumerate() {
        *g = u64_at(&h, 32 + 8 * i);
    }
    let mut xmm = [0u128; 16];
    for (i, x) in xmm.iter_mut().enumerate() {
        *x = u128::from_le_bytes(h[168 + 16 * i..184 + 16 * i].try_into().unwrap());
    }
    let mut code = vec![0; code_len];
    r.read_exact(&mut code)?;
    let mut mem = vec![0; mem_len];
    r.read_exact(&mut mem)?;
    let case = Case {
        code,
        code_base: u64_at(&h, 16),
        gpr,
        rflags: u64_at(&h, 160),
        xmm,
        mxcsr: u32_at(&h, 424),
        mem_base: u64_at(&h, 24),
        mem,
    };
    Ok(Some((case, timeout_ms)))
}

fn signal_for(k: FaultKind) -> (i32, i32) {
    match k {
        FaultKind::Divide => (SIGFPE, FPE_INTDIV),
        FaultKind::InvalidOpcode => (SIGILL, 0),
        FaultKind::Access => (SIGSEGV, 0),
        FaultKind::SimdFloat => (SIGFPE, FPE_FLTINV),
        FaultKind::Trap => (SIGTRAP, 0),
        FaultKind::Timeout => (SIGALRM, 0),
        FaultKind::Harness => (0, 0),
    }
}

fn fault_kind(signo: i32, si_code: i32) -> FaultKind {
    match signo {
        SIGILL => FaultKind::InvalidOpcode,
        SIGTRAP => FaultKind::Trap,
        SIGFPE if (1..=6).contains(&si_code) => FaultKind::SimdFloat,
        SIGFPE => FaultKind::Divide,
        SIGBUS | SIGSEGV => FaultKind::Access,
        SIGALRM => FaultKind::Timeout,
        _ => FaultKind::Harness,
    }
}

/// Server side: send one outcome.
pub fn write_outcome(w: &mut impl Write, o: &Outcome) -> io::Result<()> {
    let mut h = vec![0u8; HDR];
    let put32 =
        |h: &mut Vec<u8>, at: usize, v: u32| h[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 =
        |h: &mut Vec<u8>, at: usize, v: u64| h[at..at + 8].copy_from_slice(&v.to_le_bytes());
    match o {
        Err(f) if f.kind == FaultKind::Harness => put32(&mut h, 0, 2),
        Err(f) => {
            let (signo, code) = signal_for(f.kind);
            put32(&mut h, 0, 1);
            put32(&mut h, 4, signo as u32);
            put32(&mut h, 8, code as u32);
            put64(&mut h, 16, f.addr.unwrap_or(0));
            put64(&mut h, 24, f.rip.unwrap_or(0));
        }
        Ok(_) => {}
    }
    let state = match o {
        Ok(s) => Some(s),
        Err(f) if f.kind != FaultKind::Harness => f.state.as_deref(),
        Err(_) => None,
    };
    if let Some(s) = state {
        put32(&mut h, 12, s.mem.len() as u32);
        for (i, g) in s.gpr.iter().enumerate() {
            put64(&mut h, 32 + 8 * i, *g);
        }
        put64(&mut h, 160, s.rflags);
        for (i, x) in s.xmm.iter().enumerate() {
            h[168 + 16 * i..184 + 16 * i].copy_from_slice(&x.to_le_bytes());
        }
        put32(&mut h, 424, s.mxcsr);
        if o.is_err() {
            put32(&mut h, 428, 1);
        }
    }
    w.write_all(&h)?;
    if let Some(s) = state {
        w.write_all(&s.mem)?;
    }
    Ok(())
}

fn state_of(h: &[u8], r: &mut impl Read) -> io::Result<State> {
    let mut gpr = [0u64; 16];
    for (i, g) in gpr.iter_mut().enumerate() {
        *g = u64_at(h, 32 + 8 * i);
    }
    let mut xmm = [0u128; 16];
    for (i, x) in xmm.iter_mut().enumerate() {
        *x = u128::from_le_bytes(h[168 + 16 * i..184 + 16 * i].try_into().unwrap());
    }
    let mut mem = vec![0; u32_at(h, 12) as usize];
    r.read_exact(&mut mem)?;
    Ok(State {
        gpr,
        rflags: u64_at(h, 160),
        xmm,
        mxcsr: u32_at(h, 424),
        mem,
    })
}

/// Client side: read one outcome.
pub fn read_outcome(r: &mut impl Read) -> io::Result<Outcome> {
    let mut h = [0u8; HDR];
    r.read_exact(&mut h)?;
    let signo = u32_at(&h, 4) as i32;
    let si_code = u32_at(&h, 8) as i32;
    match u32_at(&h, 0) {
        0 => {}
        1 => {
            let kind = fault_kind(signo, si_code);
            let state = if u32_at(&h, 428) == 1 {
                Some(Box::new(state_of(&h, r)?))
            } else {
                None
            };
            return Ok(Err(Fault {
                kind,
                rip: (kind != FaultKind::Timeout).then(|| u64_at(&h, 24)),
                addr: (kind == FaultKind::Access).then(|| u64_at(&h, 16)),
                detail: format!("signal {signo} code {si_code}"),
                state,
            }));
        }
        _ => return Ok(Err(Fault::harness("server could not set up the case"))),
    }
    Ok(Ok(state_of(&h, r)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_and_outcome_round_trip() {
        let c = Case {
            code: vec![1, 2, 3],
            code_base: 0x1000,
            gpr: [9; 16],
            rflags: 0x8d7,
            xmm: [u128::MAX - 5; 16],
            mxcsr: 0x1fbf,
            mem_base: 0x2000,
            mem: vec![7; 33],
        };
        let mut buf = Vec::new();
        encode_case(&c, 55, &mut buf);
        assert_eq!(
            read_case(&mut buf.as_slice()).unwrap(),
            Some((c.clone(), 55))
        );
        let s: Outcome = Ok(State {
            gpr: c.gpr,
            rflags: 3,
            xmm: c.xmm,
            mxcsr: 1,
            mem: c.mem.clone(),
        });
        let mut w = Vec::new();
        write_outcome(&mut w, &s).unwrap();
        assert_eq!(read_outcome(&mut w.as_slice()).unwrap(), s);
        for kind in [
            FaultKind::Divide,
            FaultKind::InvalidOpcode,
            FaultKind::Access,
            FaultKind::SimdFloat,
        ] {
            let st = s.as_ref().ok().cloned().map(Box::new);
            for state in [None, st] {
                let f: Outcome = Err(Fault {
                    kind,
                    rip: Some(0x1003),
                    addr: None,
                    detail: String::new(),
                    state: state.clone(),
                });
                let mut w = Vec::new();
                write_outcome(&mut w, &f).unwrap();
                let back = read_outcome(&mut w.as_slice()).unwrap().unwrap_err();
                assert_eq!((back.kind, back.rip), (kind, Some(0x1003)));
                assert_eq!(back.state, state);
            }
        }
    }
}
