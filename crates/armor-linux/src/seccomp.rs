//! Guest seccomp: classic BPF filters over the x86 `seccomp_data`, run by
//! Armor at each guest syscall. A guest filter is never installed on the
//! host: it is written for x86 numbers and would filter Armor's own calls.
//!
//! Kernel references: `kernel/seccomp.c` (`seccomp_check_filter`,
//! `seccomp_run_filters`, `__seccomp_filter`), `net/core/filter.c`
//! (`bpf_check_classic`), `include/uapi/linux/{seccomp,filter,bpf_common}.h`.

use crate::abi::errno::{EFAULT, EINVAL, ENOMEM};

/// `SECCOMP_RET_*` actions (high 16 bits; `ACTION_FULL` mask 0xffff0000).
pub mod ret {
    pub const KILL_PROCESS: u32 = 0x8000_0000;
    pub const KILL_THREAD: u32 = 0x0000_0000;
    pub const TRAP: u32 = 0x0003_0000;
    pub const ERRNO: u32 = 0x0005_0000;
    pub const USER_NOTIF: u32 = 0x7fc0_0000;
    pub const TRACE: u32 = 0x7ff0_0000;
    pub const LOG: u32 = 0x7ffc_0000;
    pub const ALLOW: u32 = 0x7fff_0000;
    pub const ACTION_FULL: u32 = 0xffff_0000;
    pub const DATA: u32 = 0x0000_ffff;
}

/// `seccomp(2)` operations and filter flags.
pub mod op {
    pub const SET_MODE_STRICT: u64 = 0;
    pub const SET_MODE_FILTER: u64 = 1;
    pub const GET_ACTION_AVAIL: u64 = 2;
    pub const GET_NOTIF_SIZES: u64 = 3;
    pub const FLAG_TSYNC: u64 = 1;
    pub const FLAG_LOG: u64 = 2;
    pub const FLAG_SPEC_ALLOW: u64 = 4;
    pub const FLAG_NEW_LISTENER: u64 = 8;
    pub const FLAG_TSYNC_ESRCH: u64 = 16;
    pub const FLAG_WAIT_KILLABLE_RECV: u64 = 32;
    pub const ALL_FLAGS: u64 = 63;
}

/// `prctl(PR_GET_SECCOMP)` / `/proc/self/status` modes.
pub const MODE_DISABLED: u8 = 0;
pub const MODE_STRICT: u8 = 1;
pub const MODE_FILTER: u8 = 2;

/// `BPF_MAXINSNS`.
pub const MAX_INSNS: usize = 4096;
/// `MAX_INSNS_PER_PATH`: the instructions of all attached filters.
pub const MAX_TOTAL: usize = (1 << 18) / 8;
/// `sizeof(struct seccomp_data)`.
pub const DATA_LEN: u32 = 64;

/// One `struct sock_filter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

impl Insn {
    pub fn from_bytes(b: &[u8; 8]) -> Insn {
        Insn {
            code: u16::from_le_bytes([b[0], b[1]]),
            jt: b[2],
            jf: b[3],
            k: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        }
    }

    pub fn to_bytes(self) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[..2].copy_from_slice(&self.code.to_le_bytes());
        b[2] = self.jt;
        b[3] = self.jf;
        b[4..].copy_from_slice(&self.k.to_le_bytes());
        b
    }
}

/// Classic BPF opcode parts (`bpf_common.h`).
mod bpf {
    pub const LD: u16 = 0x00;
    pub const LDX: u16 = 0x01;
    pub const ST: u16 = 0x02;
    pub const STX: u16 = 0x03;
    pub const ALU: u16 = 0x04;
    pub const JMP: u16 = 0x05;
    pub const RET: u16 = 0x06;
    pub const MISC: u16 = 0x07;
    pub const W: u16 = 0x00;
    pub const ABS: u16 = 0x20;
    pub const IMM: u16 = 0x00;
    pub const MEM: u16 = 0x60;
    pub const LEN: u16 = 0x80;
    pub const K: u16 = 0x00;
    pub const X: u16 = 0x08;
    pub const A: u16 = 0x10;
    pub const ADD: u16 = 0x00;
    pub const SUB: u16 = 0x10;
    pub const MUL: u16 = 0x20;
    pub const DIV: u16 = 0x30;
    pub const OR: u16 = 0x40;
    pub const AND: u16 = 0x50;
    pub const LSH: u16 = 0x60;
    pub const RSH: u16 = 0x70;
    pub const NEG: u16 = 0x80;
    pub const MOD: u16 = 0x90;
    pub const XOR: u16 = 0xa0;
    pub const JA: u16 = 0x00;
    pub const JEQ: u16 = 0x10;
    pub const JGT: u16 = 0x20;
    pub const JGE: u16 = 0x30;
    pub const JSET: u16 = 0x40;
    pub const TAX: u16 = 0x00;
    pub const TXA: u16 = 0x80;
}

/// `bpf_check_classic` + `seccomp_check_filter`: every instruction is one
/// seccomp allows, jumps stay in the program, scratch slots exist, constant
/// divisors are non-zero and the program ends in a return. Loads of the
/// data must be aligned 32-bit words inside `seccomp_data`; `LD|W|LEN`
/// becomes an immediate of its size, as the kernel rewrites it.
pub fn check(prog: &mut [Insn]) -> Result<(), i64> {
    use bpf::*;
    if prog.is_empty() || prog.len() > MAX_INSNS {
        return Err(EINVAL);
    }
    let n = prog.len();
    for (pc, i) in prog.iter_mut().enumerate() {
        let class = i.code & 0x07;
        let ok = match class {
            LD | LDX => match i.code {
                c if c == LD | W | ABS => {
                    if i.k & 3 != 0 || i.k >= DATA_LEN {
                        return Err(EINVAL);
                    }
                    true
                }
                c if c == LD | W | LEN => {
                    i.code = LD | IMM;
                    i.k = DATA_LEN;
                    true
                }
                c if c == LDX | W | LEN => {
                    i.code = LDX | IMM;
                    i.k = DATA_LEN;
                    true
                }
                c if c == LD | IMM || c == LDX | IMM => true,
                c if c == LD | MEM || c == LDX | MEM => i.k < 16,
                _ => false,
            },
            ST | STX => i.code & !0x07 == 0 && i.k < 16,
            ALU => {
                let o = i.code & 0xf0;
                let src = i.code & 0x08;
                if i.code & !0xf8 != ALU {
                    false
                } else if o == NEG {
                    src == K
                } else if [ADD, SUB, MUL, DIV, OR, AND, LSH, RSH, MOD, XOR].contains(&o) {
                    !((o == DIV || o == MOD) && src == K && i.k == 0)
                } else {
                    false
                }
            }
            JMP => {
                let o = i.code & 0xf0;
                if i.code & !0xf8 != JMP {
                    false
                } else if o == JA {
                    i.code & 0x08 == 0 && (i.k as usize) < n - pc - 1
                } else if [JEQ, JGT, JGE, JSET].contains(&o) {
                    (i.jt as usize) < n - pc - 1 && (i.jf as usize) < n - pc - 1
                } else {
                    false
                }
            }
            RET => matches!(i.code & 0x18, K | A) && i.code & !0x1f == 0,
            _ => i.code == MISC | TAX || i.code == MISC | TXA,
        };
        if !ok {
            return Err(EINVAL);
        }
    }
    if prog[n - 1].code & 0x07 != RET {
        return Err(EINVAL);
    }
    Ok(())
}

/// `struct seccomp_data` for one call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Data {
    pub nr: i32,
    pub arch: u32,
    pub ip: u64,
    pub args: [u64; 6],
}

impl Data {
    fn word(&self, off: u32) -> u32 {
        let lo = |v: u64| v as u32;
        let hi = |v: u64| (v >> 32) as u32;
        match off {
            0 => self.nr as u32,
            4 => self.arch,
            8 => lo(self.ip),
            12 => hi(self.ip),
            o => {
                let a = self.args[((o - 16) / 8) as usize];
                if o % 8 == 0 { lo(a) } else { hi(a) }
            }
        }
    }
}

/// Run one checked program.
pub fn run(prog: &[Insn], d: &Data) -> u32 {
    use bpf::*;
    let (mut a, mut x) = (0u32, 0u32);
    let mut m = [0u32; 16];
    let mut pc = 0usize;
    while let Some(&i) = prog.get(pc) {
        pc += 1;
        let src = |x: u32| if i.code & 0x08 == X { x } else { i.k };
        match i.code & 0x07 {
            LD => {
                a = match i.code & 0xe0 {
                    ABS => d.word(i.k),
                    MEM => m[i.k as usize & 15],
                    _ => i.k,
                }
            }
            LDX => {
                x = if i.code & 0xe0 == MEM {
                    m[i.k as usize & 15]
                } else {
                    i.k
                }
            }
            ST => m[i.k as usize & 15] = a,
            STX => m[i.k as usize & 15] = x,
            ALU => {
                let s = src(x);
                a = match i.code & 0xf0 {
                    ADD => a.wrapping_add(s),
                    SUB => a.wrapping_sub(s),
                    MUL => a.wrapping_mul(s),
                    DIV => a.checked_div(s).unwrap_or(0),
                    MOD => a.checked_rem(s).unwrap_or(0),
                    OR => a | s,
                    AND => a & s,
                    // Shifts of 32 or more give 0 (the kernel's eBPF view).
                    LSH => a.checked_shl(s).unwrap_or(0),
                    RSH => a.checked_shr(s).unwrap_or(0),
                    XOR => a ^ s,
                    _ => a.wrapping_neg(),
                };
                // A division by a zero X returns 0 from the program.
                if matches!(i.code & 0xf0, DIV | MOD) && s == 0 {
                    return 0;
                }
            }
            JMP => {
                let o = i.code & 0xf0;
                if o == JA {
                    pc += i.k as usize;
                    continue;
                }
                let s = src(x);
                let t = match o {
                    JEQ => a == s,
                    JGT => a > s,
                    JGE => a >= s,
                    _ => a & s != 0,
                };
                pc += usize::from(if t { i.jt } else { i.jf });
            }
            RET => return if i.code & 0x18 == A { a } else { i.k },
            _ => {
                if i.code & 0xf8 == TXA {
                    a = x
                } else {
                    x = a
                }
            }
        }
    }
    // `check` guarantees a final return.
    ret::KILL_PROCESS
}

/// Precedence of an action: lower wins (`ACTION_ONLY` as `s32`).
fn rank(r: u32) -> i32 {
    (r & ret::ACTION_FULL) as i32
}

/// One attached filter; `prev` is the filter attached before it (shared
/// with forks and threads, like the kernel's `seccomp_filter` list).
#[derive(Debug)]
pub struct Filter {
    pub prog: Vec<Insn>,
    pub log: bool,
    pub prev: Option<std::sync::Arc<Filter>>,
    pub depth: usize,
    pub total: usize,
}

/// A thread's filter list (newest first).
pub type Chain = Option<std::sync::Arc<Filter>>;

/// Attach `prog` (already checked) on top of `chain`.
pub fn attach(chain: &Chain, prog: Vec<Insn>, log: bool) -> Result<Chain, i64> {
    let (depth, prior) = chain.as_ref().map_or((0, 0), |f| (f.depth, f.total));
    // Each filter costs its length + 4 instructions on the kernel's path.
    let total = prior + prog.len() + 4;
    if total > MAX_TOTAL {
        return Err(ENOMEM);
    }
    Ok(Some(std::sync::Arc::new(Filter {
        prog,
        log,
        prev: chain.clone(),
        depth: depth + 1,
        total,
    })))
}

/// `seccomp_run_filters`: every filter runs, the highest-precedence result
/// wins; among equals the newest filter's.
pub fn evaluate(chain: &Chain, d: &Data) -> u32 {
    let mut best = ret::ALLOW;
    let mut f = chain.as_deref();
    while let Some(x) = f {
        let r = run(&x.prog, d);
        if rank(r) < rank(best) {
            best = r;
        }
        f = x.prev.as_deref();
    }
    best
}

/// Is `a` the same list as `b` or one `b` was built on (`is_ancestor`)?
pub fn is_ancestor(a: &Chain, b: &Chain) -> bool {
    let Some(a) = a else { return true };
    let mut f = b.as_ref();
    while let Some(x) = f {
        if std::sync::Arc::ptr_eq(a, x) {
            return true;
        }
        f = x.prev.as_ref();
    }
    false
}

/// What Armor does with a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Allow,
    /// Skip the call; it returns `-errno` (capped at `MAX_ERRNO`).
    Errno(u32),
    /// Skip it; `SIGSYS` (`SYS_SECCOMP`, `si_errno` = data).
    Trap(u32),
    KillThread,
    KillProcess,
    /// No tracer (or a guest tracer Armor doesn't run filters for) and no
    /// listener: the call is skipped with `ENOSYS`.
    Enosys,
}

pub fn action(r: u32) -> Action {
    let data = r & ret::DATA;
    match r & ret::ACTION_FULL {
        ret::ALLOW | ret::LOG => Action::Allow,
        ret::ERRNO => Action::Errno(data.min(4095)),
        ret::TRAP => Action::Trap(data),
        ret::TRACE | ret::USER_NOTIF => Action::Enosys,
        ret::KILL_THREAD => Action::KillThread,
        _ => Action::KillProcess,
    }
}

/// `SECCOMP_GET_ACTION_AVAIL`.
pub fn action_avail(a: u32) -> bool {
    matches!(
        a,
        ret::KILL_PROCESS
            | ret::KILL_THREAD
            | ret::TRAP
            | ret::ERRNO
            | ret::TRACE
            | ret::LOG
            | ret::ALLOW
    )
}

/// Strict mode (`SECCOMP_MODE_STRICT`): only these calls run, anything
/// else is `SIGKILL`. x86-64: read, write, exit, rt_sigreturn; i386: read,
/// write, exit, sigreturn (`mode1_syscalls_32`).
pub fn strict_allows(i386: bool, nr: u64) -> bool {
    if i386 {
        matches!(nr, 3 | 4 | 1 | 119)
    } else {
        matches!(nr, 0 | 1 | 60 | 15)
    }
}

/// Read a `sock_fprog`'s filter (`len` instructions at `bytes`).
pub fn parse(bytes: &[u8]) -> Result<Vec<Insn>, i64> {
    if !bytes.len().is_multiple_of(8) {
        return Err(EFAULT);
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(Insn::from_bytes)
        .collect())
}

/// Serialize a chain for an `execve` re-exec: oldest filter first, each as
/// `u32 len, u32 log`, then its instructions.
pub fn serialize(chain: &Chain) -> Vec<u8> {
    let mut v = Vec::new();
    let mut f = chain.as_deref();
    while let Some(x) = f {
        v.push(x);
        f = x.prev.as_deref();
    }
    let mut out = Vec::new();
    for x in v.iter().rev() {
        out.extend_from_slice(&(x.prog.len() as u32).to_le_bytes());
        out.extend_from_slice(&u32::from(x.log).to_le_bytes());
        for i in &x.prog {
            out.extend_from_slice(&i.to_bytes());
        }
    }
    out
}

pub fn deserialize(mut b: &[u8]) -> Result<Chain, i64> {
    let mut chain = None;
    while !b.is_empty() {
        let (len, log) = match (b.get(..4), b.get(4..8)) {
            (Some(l), Some(g)) => (
                u32::from_le_bytes(l.try_into().map_err(|_| EINVAL)?) as usize,
                g != [0, 0, 0, 0],
            ),
            _ => return Err(EINVAL),
        };
        let body = b.get(8..8 + len * 8).ok_or(EINVAL)?;
        let mut prog = parse(body)?;
        check(&mut prog)?;
        chain = attach(&chain, prog, log)?;
        b = &b[8 + len * 8..];
    }
    Ok(chain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::{AUDIT_ARCH_I386, AUDIT_ARCH_X86_64};

    const fn stmt(code: u16, k: u32) -> Insn {
        Insn {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }
    const fn jump(code: u16, k: u32, jt: u8, jf: u8) -> Insn {
        Insn { code, jt, jf, k }
    }
    // BPF_LD|BPF_W|BPF_ABS, BPF_JMP|BPF_JEQ|BPF_K, BPF_RET|BPF_K, ...
    const LD_ABS: u16 = 0x20;
    const JEQ_K: u16 = 0x15;
    const RET_K: u16 = 0x06;

    /// The usual libseccomp shape: check arch, then per-syscall actions.
    fn sample() -> Vec<Insn> {
        vec![
            stmt(LD_ABS, 4),
            jump(JEQ_K, AUDIT_ARCH_X86_64, 1, 0),
            stmt(RET_K, ret::KILL_PROCESS),
            stmt(LD_ABS, 0),
            jump(JEQ_K, 39, 0, 1), // getpid
            stmt(RET_K, ret::ERRNO | 1),
            jump(JEQ_K, 110, 0, 1), // getppid
            stmt(RET_K, ret::TRAP | 7),
            stmt(LD_ABS, 16), // args[0] low
            jump(JEQ_K, 0xdead, 0, 1),
            stmt(RET_K, ret::LOG),
            stmt(RET_K, ret::ALLOW),
        ]
    }

    fn data(nr: i32, arg0: u64) -> Data {
        Data {
            nr,
            arch: AUDIT_ARCH_X86_64,
            ip: 0x40_1000,
            args: [arg0, 0, 0, 0, 0, 0],
        }
    }

    #[test]
    fn libseccomp_style_filter() {
        let mut p = sample();
        check(&mut p).unwrap();
        assert_eq!(run(&p, &data(39, 0)), ret::ERRNO | 1);
        assert_eq!(run(&p, &data(110, 0)), ret::TRAP | 7);
        assert_eq!(run(&p, &data(0, 0xdead)), ret::LOG);
        assert_eq!(run(&p, &data(0, 0)), ret::ALLOW);
        let mut i = data(39, 0);
        i.arch = AUDIT_ARCH_I386;
        assert_eq!(run(&p, &i), ret::KILL_PROCESS);
        assert_eq!(action(ret::ERRNO | 9999), Action::Errno(4095));
        assert_eq!(action(ret::TRAP | 7), Action::Trap(7));
        assert_eq!(action(ret::LOG), Action::Allow);
        assert_eq!(action(0x1234_0000), Action::KillProcess);
    }

    #[test]
    fn checker_refuses_what_the_kernel_refuses() {
        let bad = [
            vec![],
            vec![stmt(LD_ABS, 2), stmt(RET_K, 0)], // misaligned
            vec![stmt(LD_ABS, 64), stmt(RET_K, 0)], // past seccomp_data
            vec![stmt(0x28, 0), stmt(RET_K, 0)],   // LD|H|ABS
            vec![stmt(0x30, 0), stmt(RET_K, 0)],   // LD|B|ABS
            vec![stmt(0x40, 0), stmt(RET_K, 0)],   // LD|W|IND
            vec![jump(JEQ_K, 0, 5, 0), stmt(RET_K, 0)], // jump out
            vec![stmt(0x34, 0), stmt(RET_K, 0)],   // ALU|DIV|K 0
            vec![stmt(LD_ABS, 0)],                 // no final return
            vec![stmt(0x61, 16), stmt(RET_K, 0)],  // LDX|MEM slot 16
        ];
        for mut p in bad {
            assert_eq!(check(&mut p), Err(EINVAL), "{p:?}");
        }
        let mut len = vec![stmt(0x80, 0), stmt(0x16, 0)]; // LD|W|LEN; RET|A
        check(&mut len).unwrap();
        assert_eq!(run(&len, &Data::default()), 64);
        assert_eq!(check(&mut vec![stmt(RET_K, 0); MAX_INSNS + 1]), Err(EINVAL));
    }

    #[test]
    fn alu_scratch_and_jumps() {
        // A = args[1] high; M[3] = A; X = 5; A = A * X + 1; A = M[3] ^ A.
        let mut p = vec![
            stmt(LD_ABS, 28),
            stmt(0x02, 3),       // ST M[3]
            stmt(0x01, 5),       // LDX|IMM 5
            stmt(0x2c, 0),       // ALU|MUL|X
            stmt(0x04, 1),       // ALU|ADD|K 1
            stmt(0x61, 3),       // LDX|MEM M[3]
            stmt(0xac, 0),       // ALU|XOR|X
            jump(0x45, 1, 1, 0), // JSET 1
            stmt(RET_K, ret::ALLOW),
            stmt(0x16, 0), // RET|A
        ];
        check(&mut p).unwrap();
        let mut d = Data::default();
        d.args[1] = 2 << 32;
        // 2 * 5 + 1 = 11; 11 ^ 2 = 9 (bit 0 set → jt skips to RET A).
        assert_eq!(run(&p, &d), 9);
        // Division by a zero X returns 0.
        let mut div = vec![stmt(0x01, 0), stmt(0x3c, 0), stmt(RET_K, ret::ALLOW)];
        check(&mut div).unwrap();
        assert_eq!(run(&div, &d), 0);
        // JA over the first return.
        let mut ja = vec![stmt(0x05, 1), stmt(RET_K, 1), stmt(RET_K, 2)];
        check(&mut ja).unwrap();
        assert_eq!(run(&ja, &d), 2);
    }

    #[test]
    fn chain_precedence_inheritance_and_serialization() {
        let allow = vec![stmt(RET_K, ret::ALLOW)];
        let errno = vec![stmt(RET_K, ret::ERRNO | 5)];
        let trap = vec![stmt(RET_K, ret::TRAP)];
        let kill = vec![stmt(RET_K, ret::KILL_PROCESS)];
        let c1 = attach(&None, allow, false).unwrap();
        let c2 = attach(&c1, errno, false).unwrap();
        assert_eq!(evaluate(&c2, &Data::default()), ret::ERRNO | 5);
        let c3 = attach(&c2, trap, true).unwrap();
        assert_eq!(evaluate(&c3, &Data::default()), ret::TRAP);
        assert_eq!(evaluate(&None, &Data::default()), ret::ALLOW);
        assert!(is_ancestor(&c1, &c3) && is_ancestor(&None, &c3) && !is_ancestor(&c3, &c1));
        let c4 = attach(&c3, kill, false).unwrap();
        assert_eq!(action(evaluate(&c4, &Data::default())), Action::KillProcess);
        // A re-exec rebuilds the same list.
        let back = deserialize(&serialize(&c3)).unwrap();
        assert_eq!(back.as_ref().unwrap().depth, 3);
        assert!(back.as_ref().unwrap().log);
        assert_eq!(evaluate(&back, &Data::default()), ret::TRAP);
        assert!(deserialize(&[]).unwrap().is_none());
        assert_eq!(deserialize(&[1, 0, 0, 0]).err(), Some(EINVAL));
    }

    #[test]
    fn strict_mode_and_avail() {
        assert!(strict_allows(false, 0) && strict_allows(false, 15) && !strict_allows(false, 39));
        assert!(strict_allows(true, 119) && !strict_allows(true, 173));
        assert!(action_avail(ret::LOG) && !action_avail(ret::USER_NOTIF) && !action_avail(1));
        assert!(rank(ret::KILL_PROCESS) < rank(ret::KILL_THREAD));
    }
}
