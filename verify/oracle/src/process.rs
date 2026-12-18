//! Out-of-process executors, pipelined over stdin/stdout with the binary
//! protocol in [`crate::wire`]. If the server dies (a crash in the guest
//! harness or in an emulator), the case it died on becomes a `Harness` fault
//! and the batch continues on a fresh server.
//!
//! - [`Process::rosetta`]: the x86-64 helper built by `build.rs` from `helper/`
//!   runs each case on the real x86-64 ISA (Rosetta 2 on Apple Silicon,
//!   natively on an Intel Mac).
//! - [`Process::spawn`]: any server speaking the protocol, e.g. Unicorn via
//!   `crate::unicorn::serve` (`--features unicorn`).

use crate::wire::{self, MAGIC_LITMUS};
use crate::{Case, Executor, Fault, Limits, Outcome};
use std::ffi::OsString;
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Path of the x86-64 helper built for this host.
#[cfg(target_os = "macos")]
pub fn helper_path() -> String {
    std::env::var("ARMOR_ORACLE_HELPER").unwrap_or_else(|_| env!("ARMOR_ORACLE_HELPER").to_string())
}

/// An executor that runs cases in a child process.
#[derive(Debug)]
pub struct Process {
    name: String,
    program: OsString,
    args: Vec<OsString>,
    limits: Limits,
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    /// Per-case wall-clock limit, enforced by the server.
    pub timeout_ms: u32,
}

impl Process {
    /// The native x86-64 helper (Rosetta on Apple Silicon).
    #[cfg(target_os = "macos")]
    pub fn rosetta() -> std::io::Result<Self> {
        Self::spawn(
            "rosetta",
            helper_path(),
            Vec::<OsString>::new(),
            Limits::default(),
        )
    }

    /// Start `program args…` as a case server.
    pub fn spawn(
        name: &str,
        program: impl Into<OsString>,
        args: impl IntoIterator<Item = impl Into<OsString>>,
        limits: Limits,
    ) -> std::io::Result<Self> {
        let program = program.into();
        let args: Vec<OsString> = args.into_iter().map(Into::into).collect();
        let mut child = Command::new(&program)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = BufWriter::with_capacity(1 << 20, child.stdin.take().expect("piped stdin"));
        let stdout = BufReader::with_capacity(1 << 20, child.stdout.take().expect("piped stdout"));
        Ok(Process {
            name: name.into(),
            program,
            args,
            limits,
            child,
            stdin,
            stdout,
            timeout_ms: 1000,
        })
    }

    fn respawn(&mut self) -> std::io::Result<()> {
        let _ = self.child.kill(); // our own child only
        let _ = self.child.wait();
        let mut fresh = Process::spawn(
            &self.name,
            self.program.clone(),
            self.args.clone(),
            self.limits,
        )?;
        fresh.timeout_ms = self.timeout_ms;
        *self = fresh;
        Ok(())
    }

    /// Run a litmus test (Rosetta helper only): one code blob per thread
    /// (SysV `fn(locs: *mut u64, out: *mut u64)`), `nlocs` shared locations
    /// 64 bytes apart, zeroed before every iteration.
    /// Returns `iterations` rows of the registers each thread wrote to `out`.
    pub fn run_litmus(
        &mut self,
        threads: &[(Vec<u8>, u32)],
        nlocs: u32,
        iterations: u32,
    ) -> std::io::Result<Vec<Vec<u64>>> {
        assert!((1..=4).contains(&threads.len()));
        let mut hdr = Vec::with_capacity(48);
        for v in [MAGIC_LITMUS, threads.len() as u32, iterations, nlocs] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        for t in 0..4 {
            hdr.extend_from_slice(&threads.get(t).map_or(0, |x| x.1).to_le_bytes());
        }
        for t in 0..4 {
            hdr.extend_from_slice(&threads.get(t).map_or(0, |x| x.0.len() as u32).to_le_bytes());
        }
        self.stdin.write_all(&hdr)?;
        for (code, _) in threads {
            self.stdin.write_all(code)?;
        }
        self.stdin.flush()?;
        let mut magic = [0; 4];
        self.stdout.read_exact(&mut magic)?;
        if u32::from_le_bytes(magic) != MAGIC_LITMUS {
            return Err(std::io::Error::other("bad litmus reply"));
        }
        let stride: usize = threads.iter().map(|t| t.1 as usize).sum();
        let mut buf = vec![0u8; iterations as usize * stride * 8];
        self.stdout.read_exact(&mut buf)?;
        if stride == 0 {
            return Ok(vec![Vec::new(); iterations as usize]);
        }
        let words: Vec<u64> = buf
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        Ok(words.chunks(stride).map(<[u64]>::to_vec).collect())
    }
}

/// Send `sig` (`TERM`, `KILL`) to `pid`. `docker run` forwards TERM to its
/// container; a KILL would leave the container running.
fn signal(pid: u32, sig: &str) {
    let _ = Command::new("kill")
        .args([format!("-{sig}"), pid.to_string()])
        .status();
}

impl Drop for Process {
    fn drop(&mut self) {
        signal(self.child.id(), "TERM");
        for _ in 0..20 {
            if self.child.try_wait().ok().flatten().is_some() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Executor for Process {
    fn name(&self) -> &str {
        &self.name
    }

    fn limits(&self) -> Limits {
        self.limits
    }

    fn run(&mut self, case: &Case) -> Outcome {
        self.run_batch(std::slice::from_ref(case))
            .pop()
            .expect("one outcome")
    }

    /// Pipelined: a writer thread streams requests while we read replies.
    fn run_batch(&mut self, cases: &[Case]) -> Vec<Outcome> {
        let mut out = Vec::with_capacity(cases.len());
        while out.len() < cases.len() {
            let rest = &cases[out.len()..];
            let timeout = self.timeout_ms;
            let stdin = &mut self.stdin;
            let stdout = &mut self.stdout;
            // Watchdog: a child that blocks (its CPU-time limit never fires) or
            // hangs gets TERM, then KILL, so the reads below end.
            let pid = self.child.id();
            let limit = Duration::from_millis((timeout as u64 * 30).max(30_000));
            let progress = AtomicUsize::new(0);
            let done = AtomicBool::new(false);
            std::thread::scope(|s| {
                let dog = s.spawn(|| {
                    let (mut last, mut since, mut strikes) = (0, Instant::now(), 0);
                    while !done.load(Relaxed) {
                        std::thread::park_timeout(Duration::from_millis(500));
                        let p = progress.load(Relaxed);
                        if p != last {
                            (last, since) = (p, Instant::now());
                        } else if since.elapsed() > limit {
                            signal(pid, if strikes == 0 { "TERM" } else { "KILL" });
                            (since, strikes) = (Instant::now(), strikes + 1);
                        }
                    }
                });
                let writer = s.spawn(move || {
                    let mut buf = Vec::new();
                    for c in rest {
                        buf.clear();
                        wire::encode_case(c, timeout, &mut buf);
                        if stdin.write_all(&buf).is_err() {
                            return;
                        }
                    }
                    let _ = stdin.flush();
                });
                for _ in rest {
                    match wire::read_outcome(stdout) {
                        Ok(o) => {
                            out.push(o);
                            progress.fetch_add(1, Relaxed);
                        }
                        Err(_) => break,
                    }
                }
                // The reader is done but the writer isn't: a child that stopped
                // reading (an unreadable reply, or one out of step with its
                // requests) blocks the writer on a full stdin and the scope
                // would never join. Kill it so the writer sees a broken pipe.
                let start = Instant::now();
                while !writer.is_finished() {
                    if start.elapsed() > Duration::from_secs(1) {
                        signal(pid, "KILL");
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                done.store(true, Relaxed);
                dog.thread().unpark();
            });
            if out.len() < cases.len() {
                let status = self.child.try_wait().ok().flatten();
                out.push(Err(Fault::harness(format!(
                    "{} died: {status:?}",
                    self.name
                ))));
                if self.respawn().is_err() {
                    while out.len() < cases.len() {
                        out.push(Err(Fault::harness("respawn failed")));
                    }
                }
            }
        }
        out
    }
}

#[cfg(target_os = "macos")]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CODE_BASE, FaultKind, MEM_BASE};

    fn case(code: &[u8]) -> Case {
        let mut gpr = [0u64; 16];
        gpr[4] = MEM_BASE + 0x800; // rsp
        Case {
            code: code.to_vec(),
            code_base: CODE_BASE,
            gpr,
            rflags: 0x2,
            xmm: [0; 16],
            mxcsr: 0x1f80,
            mem_base: MEM_BASE,
            mem: vec![0; 0x1000],
        }
    }

    #[test]
    fn runs_add_and_reports_flags() {
        let mut r = Process::rosetta().unwrap();
        let mut c = case(&[0x48, 0x01, 0xd8]); // add rax, rbx
        c.gpr[0] = u64::MAX;
        c.gpr[3] = 1;
        let s = r.run(&c).unwrap();
        assert_eq!(s.gpr[0], 0);
        assert_eq!(
            s.rflags & (crate::flags::CF | crate::flags::ZF),
            crate::flags::CF | crate::flags::ZF
        );
        assert_eq!(s.gpr[4], c.gpr[4]);
    }

    #[test]
    fn code_rewrite_at_same_address_is_seen() {
        let mut r = Process::rosetta().unwrap();
        let a = case(&[0x48, 0xc7, 0xc0, 1, 0, 0, 0]); // mov rax, 1
        let b = case(&[0x48, 0xc7, 0xc0, 2, 0, 0, 0]); // mov rax, 2
        let o = r.run_batch(&[a.clone(), b, a]);
        let rax: Vec<u64> = o.iter().map(|s| s.as_ref().unwrap().gpr[0]).collect();
        assert_eq!(rax, vec![1, 2, 1]);
    }

    #[test]
    fn faults_are_results_not_crashes() {
        let mut r = Process::rosetta().unwrap();
        let div0 = case(&[0x48, 0xf7, 0xf1]); // div rcx (rcx = 0)
        let ud = case(&[0x0f, 0x0b]); // ud2
        let mut segv = case(&[0x48, 0x8b, 0x00]); // mov rax, [rax]
        segv.gpr[0] = 0x8;
        let ok = case(&[0x90]);
        let o = r.run_batch(&[div0, ud, segv, ok]);
        let kinds: Vec<_> = o.iter().map(|x| x.as_ref().err().map(|f| f.kind)).collect();
        assert_eq!(
            kinds,
            vec![
                Some(FaultKind::Divide),
                Some(FaultKind::InvalidOpcode),
                Some(FaultKind::Access),
                None
            ]
        );
        assert_eq!(o[0].as_ref().unwrap_err().rip, Some(CODE_BASE));
    }

    /// A helper that answers garbage and never reads its requests (`yes`)
    /// blocks on its stdout while our writer blocks on its stdin. Each batch
    /// must still end, with harness faults.
    #[test]
    fn unreadable_replies_end_the_batch() {
        let mut p =
            Process::spawn("yes", "yes", Vec::<OsString>::new(), Limits::default()).unwrap();
        let cases = vec![case(&[0x90]); 32]; // 32 × 4 KiB: more than a pipe holds
        let o = p.run_batch(&cases);
        assert_eq!(o.len(), cases.len());
        assert!(
            o.iter()
                .all(|x| x.as_ref().is_err_and(|f| f.kind == FaultKind::Harness))
        );
    }

    #[test]
    fn infinite_loop_times_out_and_helper_survives() {
        let mut r = Process::rosetta().unwrap();
        r.timeout_ms = 100;
        let o = r.run_batch(&[case(&[0xeb, 0xfe]), case(&[0x48, 0xff, 0xc0])]); // jmp $; inc rax
        assert_eq!(o[0].as_ref().unwrap_err().kind, FaultKind::Timeout);
        assert_eq!(o[1].as_ref().unwrap().gpr[0], 1);
    }

    #[test]
    fn empty_code_returns_the_input_state() {
        let mut r = Process::rosetta().unwrap();
        let mut c = case(&[]);
        for (i, g) in c.gpr.iter_mut().enumerate() {
            *g = 0x0101_0101_0101_0101u64.wrapping_mul(i as u64 + 1);
        }
        c.gpr[4] = MEM_BASE + 0x800;
        for (i, x) in c.xmm.iter_mut().enumerate() {
            *x = u128::MAX / (i as u128 + 2);
        }
        c.rflags = 0x8d5 | 2;
        c.mxcsr = 0x1f80 | 0x6000 | 0x8040 | 0x3f;
        c.mem[5] = 0x5a;
        let s = r.run(&c).unwrap();
        assert_eq!(s.gpr, c.gpr);
        assert_eq!(s.xmm, c.xmm);
        assert_eq!(
            s.rflags & crate::flags::COMPARED,
            c.rflags & crate::flags::COMPARED
        );
        assert_eq!(s.mxcsr, c.mxcsr);
        assert_eq!(s.mem, c.mem);
    }

    #[test]
    fn memory_round_trips() {
        let mut r = Process::rosetta().unwrap();
        // mov qword [rsp], rax ; push rbx
        let mut c = case(&[0x48, 0x89, 0x04, 0x24, 0x53]);
        c.gpr[0] = 0x1122_3344_5566_7788;
        c.gpr[3] = 0xaa;
        let s = r.run(&c).unwrap();
        assert_eq!(
            &s.mem[0x800..0x808],
            &0x1122_3344_5566_7788u64.to_le_bytes()
        );
        assert_eq!(s.mem[0x7f8], 0xaa);
        assert_eq!(s.gpr[4], MEM_BASE + 0x7f8);
    }
}
