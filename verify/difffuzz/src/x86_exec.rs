//! [`armor_core::Mode::X86`] (32-bit i386 / WoW64) executor on macOS Apple Silicon.
//!
//! Maps guest memory at `guest_base + mem_base` (above macOS's 4 GiB `__PAGEZERO`),
//! keeps a separate 16-byte-aligned host stack in `gpr[4]` (never touched by guest
//! code), stores guest `ESP` in `gpr[X86_ESP]`, and checks the Mode::X86 invariants
//! on every single run (host SP untouched, upper 32 bits of GPRs zero, exact fault
//! recovery).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::state::{CpuState, Reason, X86_ESP};
use armor_core::{Features, Mode, Options};
use armor_exec::host::{MacHost, Mapping};
use armor_exec::{FUEL, fault, load_flags, oracle_config, store_flags};
use armor_oracle::FaultKind;
use armor_runtime::{Cache, Config, Stop, Thread, rt, slice_fetch};
use std::fmt;

/// Default guest EIP for 32-bit snippets (fetched from slice, not mapped).
pub const X86_CODE_BASE: u32 = 0x0040_1000;
/// 32-bit GPR names in x86 encoding order.
pub const X86_GPR_NAMES: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];

/// Process-wide lock for `ArmorX86` unit tests (shared signal handler & fixed guest memory).
#[cfg(test)]
pub static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Input case for a 32-bit (`Mode::X86`) execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86Case {
    pub code: Vec<u8>,
    pub code_base: u32,
    /// `EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI`.
    pub gpr: [u32; 8],
    pub eflags: u32,
    pub xmm: [u128; 8],
    pub mxcsr: u32,
    /// 32-bit `FS` segment base (WoW64 TEB).
    pub fs_base: u32,
    /// Guest linear address corresponding to `mem[0]`.
    pub mem_base: u32,
    pub mem: Vec<u8>,
}

/// Final architectural state of a 32-bit execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86State {
    pub gpr: [u32; 8],
    pub eflags: u32,
    pub xmm: [u128; 8],
    pub mxcsr: u32,
    pub mem: Vec<u8>,
    pub x87_st: [u64; 8],
    pub x87_fcw: u16,
    pub x87_fsw: u16,
    pub x87_ftw: u16,
}

/// Fault returned by a 32-bit execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86Fault {
    pub kind: FaultKind,
    /// Guest EIP of the faulting/trapping instruction.
    pub eip: Option<u32>,
    /// Guest linear fault address (with `guest_base` subtracted).
    pub addr: Option<u32>,
    pub detail: String,
    pub state: Option<Box<X86State>>,
}

impl fmt::Display for X86Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.kind)?;
        if let Some(eip) = self.eip {
            write!(f, " eip={eip:#x}")?;
        }
        if let Some(addr) = self.addr {
            write!(f, " addr={addr:#x}")?;
        }
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        Ok(())
    }
}

pub type X86Outcome = Result<X86State, X86Fault>;

/// `Mode::X86` runner backed by `armor-runtime` on macOS Apple Silicon.
#[derive(Debug)]
pub struct ArmorX86 {
    // Dropped (detached) before `cache`.
    thread: Option<Thread>,
    cache: Box<Cache<MacHost>>,
    /// `DIFFFUZZ_WRAP_GUARD=1`: no-access guards at `guest_base + 4 GiB` and below `guest_base`.
    _guards: Vec<Mapping>,
    mem: Mapping,
    /// Synthetic 4 KiB `TEB32` page (`StackBase` at `+4`, `StackLimit` at `+8`)
    /// used when `case.fs_base == 0` so `ebp_stack_guard` is actively exercised.
    teb: Mapping,
    _host_stack: Mapping,
    host_sp: u64,
    guest_base: u64,
    mem_base: u32,
    mem_len: usize,
}

const HOST_STACK_LEN: usize = 0x4_0000;
/// Synthetic 32-bit guest `TEB32` linear address (in the high 32-bit TEB region,
/// disjoint from `SDM_MEM [0x0, 0x1_0000)`, `fault-at-each` unmapped `0x2_0000`,
/// and `X86_MEM [0x10_0000, 0x10_2000)`).
const X86_SYNTH_TEB: u32 = 0x7ffd_0000;

impl ArmorX86 {
    /// Create a `Mode::X86` runner with fixed `guest_base`, `host_stack_base`,
    /// guest memory window `[mem_base, mem_base + mem_len)`, and `armor-core` options.
    pub fn new(
        guest_base: u64,
        host_stack_base: u64,
        mem_base: u32,
        mem_len: usize,
        features: Features,
        policy: armor_core::policy::Policy,
        max_insts: usize,
    ) -> Result<Self, String> {
        let mut opts = Options {
            mode: Mode::X86,
            guest_base,
            features,
            policy,
            denormal_flag: true,
            ..Options::default()
        };
        if max_insts > 0 {
            opts.max_insts = max_insts;
        }
        // `DIFFFUZZ_FORWARD=0`: no `tso_forward` load reuse under `Proven`.
        opts.tso_forward = std::env::var_os("DIFFFUZZ_FORWARD").is_none_or(|v| v != "0");
        // `DIFFFUZZ_LOOPS=1`: the WoW64 region options (in-region loops,
        // indirect ICs, inline L1, inline RAS, stack/EBP relaxation), so loop
        // lowering and the TEB32-guarded EBP fast path are fuzzed too.
        if std::env::var_os("DIFFFUZZ_LOOPS").is_some() {
            opts.in_region_loops = true;
            opts.indirect_ic = true;
            opts.inline_l1_indirect = true;
            // `DIFFFUZZ_RAS=0`: the glue return stack instead.
            opts.inline_ras = std::env::var_os("DIFFFUZZ_RAS").is_none_or(|v| v != "0");
        }
        // `DIFFFUZZ_STACK_TSO=1` (or `DIFFFUZZ_LOOPS` under `Proven`): fuzz
        // 32-bit `StackRelaxed` + `ebp_stack_guard` (`TEB32` bounds).
        if std::env::var_os("DIFFFUZZ_STACK_TSO").is_some_and(|v| v == "1")
            || (policy == armor_core::policy::Policy::Proven
                && std::env::var_os("DIFFFUZZ_LOOPS").is_some()
                && std::env::var_os("DIFFFUZZ_STACK_TSO").is_none_or(|v| v != "0"))
        {
            opts.relax_stack_tso = true;
            opts.immutable_teb = true;
        }
        // `DIFFFUZZ_WRAP_GUARD=1`: the WoW64 DLL's i386 `[x + d]` fold, behind
        // the guards it promises (`Options::wrap_guard`): no access at
        // `guest_base + 4 GiB` or just below `guest_base`.
        let mut guards = Vec::new();
        if std::env::var_os("DIFFFUZZ_WRAP_GUARD").is_some_and(|v| v == "1") {
            opts.wrap_guard = true;
            let g = armor_core::WRAP_GUARD;
            guards.push(Mapping::guard(guest_base + (1 << 32), g as usize)?);
            guards.push(Mapping::guard(guest_base - g, g as usize)?);
        }
        let host = if features.afp {
            MacHost::new()
        } else {
            MacHost::with_afp(false)
        };
        // `ARMOR_X87_PIN=0`: every region keeps a dynamic x87 `TOP` (the
        // runtime's fallback for region starts entered with several).
        let cfg = Config {
            opts,
            x87_pin: std::env::var("ARMOR_X87_PIN").as_deref() != Ok("0"),
            ..oracle_config()
        };
        let cache = Box::new(Cache::new(host, cfg).map_err(|e| format!("runtime: {e:?}"))?);
        let thread = Some(cache.attach().map_err(|e| format!("attach: {e:?}"))?);
        let mem = Mapping::new(guest_base + u64::from(mem_base), mem_len)?;
        let teb = Mapping::new(guest_base + u64::from(X86_SYNTH_TEB), 0x1000)?;
        let host_stack = Mapping::new(host_stack_base, HOST_STACK_LEN)?;
        let host_sp = host_stack_base + HOST_STACK_LEN as u64 - 64;
        fault::install()?;
        Ok(ArmorX86 {
            thread,
            cache,
            _guards: guards,
            mem,
            teb,
            _host_stack: host_stack,
            host_sp,
            guest_base,
            mem_base,
            mem_len,
        })
    }

    /// `(ebp_guarded, ebp_sp_relaxed, ebp_not_stack)` stats from the underlying cache.
    pub fn ebp_guard_stats(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.cache.stats.ebp_guarded.load(Relaxed),
            self.cache.stats.ebp_sp_relaxed.load(Relaxed),
            self.cache.stats.ebp_not_stack.load(Relaxed),
        )
    }

    /// Execute one 32-bit case, checking all `Mode::X86` invariants.
    pub fn run(&mut self, case: &X86Case) -> X86Outcome {
        if case.mem_base != self.mem_base || case.mem.len() > self.mem_len {
            return Err(harness(format!(
                "mem mismatch: case {:#x}+{:#x} vs mapping {:#x}+{:#x}",
                case.mem_base,
                case.mem.len(),
                self.mem_base,
                self.mem_len
            )));
        }
        self.mem.bytes_mut()[..case.mem.len()].copy_from_slice(&case.mem);
        if case.mem.len() < self.mem_len {
            self.mem.bytes_mut()[case.mem.len()..self.mem_len].fill(0);
        }
        let t = self.thread.as_mut().ok_or_else(|| harness("no thread"))?;
        let st: &mut CpuState = &mut t.state;
        st.gpr = [0; 16];
        for r in 0..8 {
            if r != 4 {
                st.gpr[r] = u64::from(case.gpr[r]);
            }
        }
        st.gpr[4] = self.host_sp;
        st.set_esp(case.gpr[4]);
        st.rip = u64::from(case.code_base);
        st.fuel = FUEL;
        st.mxcsr = case.mxcsr;
        st.xmm = [0; 16];
        st.xmm[..8].copy_from_slice(&case.xmm);
        st.reset_x87();
        let fs_base = if case.fs_base != 0 {
            case.fs_base
        } else {
            let stack_limit = case.mem_base;
            let stack_base = case.mem_base.wrapping_add(case.mem.len() as u32);
            let tb = self.teb.bytes_mut();
            tb[4..8].copy_from_slice(&stack_base.to_le_bytes());
            tb[8..12].copy_from_slice(&stack_limit.to_le_bytes());
            X86_SYNTH_TEB
        };
        st.seg_base = [u64::from(fs_base), 0];
        load_flags(st, u64::from(case.eflags));

        let start = u64::from(case.code_base);
        let end = start + case.code.len() as u64;
        self.cache.clear_ebp_not_stack();
        self.cache.invalidate(None, start, end + 16);
        let (jit_lo, jit_hi) = self.cache.code_range();
        let armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: self.cache.glue().trap,
            index: self.cache.index(),
            mem_lo: self.mem.base,
            mem_hi: self.mem.base + self.mem.len as u64,
            smc: &*self.cache,
        });
        let fetch = slice_fetch(start, &case.code);
        let stop = self.cache.run(t, &fetch, Some(end));
        drop(armed);

        let st: &CpuState = &t.state;
        // Mode::X86 invariants: host SP never clobbered; every 32-bit GPR zero-extended.
        if st.gpr[4] != self.host_sp {
            return Err(harness(format!(
                "hardware SP clobbered: got {:#x}, want {:#x}",
                st.gpr[4], self.host_sp
            )));
        }
        for (r, name) in X86_GPR_NAMES.iter().enumerate() {
            if r != 4 && (st.gpr[r] >> 32) != 0 {
                return Err(harness(format!(
                    "upper 32 bits non-zero in {name}: {:#x}",
                    st.gpr[r]
                )));
            }
        }
        if (st.gpr[X86_ESP] >> 32) != 0 {
            return Err(harness(format!(
                "upper 32 bits non-zero in esp (gpr[X86_ESP]): {:#x}",
                st.gpr[X86_ESP]
            )));
        }

        let mut gpr = [0u32; 8];
        for (r, slot) in gpr.iter_mut().enumerate() {
            *slot = if r == 4 { st.esp() } else { st.gpr[r] as u32 };
        }
        let mut xmm = [0u128; 8];
        xmm.copy_from_slice(&st.xmm[..8]);
        let state = X86State {
            gpr,
            eflags: store_flags(st) as u32,
            xmm,
            mxcsr: st.mxcsr,
            mem: self.mem.bytes()[..case.mem.len()].to_vec(),
            x87_st: st.x87_st,
            x87_fcw: st.x87_fcw,
            x87_fsw: st.x87_fsw,
            x87_ftw: st.x87_ftw,
        };

        match stop {
            Stop::Done => Ok(state),
            Stop::Fault { reason, rip } => {
                let kind = match reason {
                    Reason::Divide | Reason::Overflow => FaultKind::Divide,
                    Reason::InvalidOpcode => FaultKind::InvalidOpcode,
                    Reason::Access | Reason::Protection | Reason::Privileged => FaultKind::Access,
                    Reason::Timeout => FaultKind::Timeout,
                    Reason::Breakpoint | Reason::SingleStep => FaultKind::Trap,
                    Reason::SimdFp => FaultKind::SimdFloat,
                    Reason::Exit
                    | Reason::X87Assist
                    | Reason::Wow64Syscall
                    | Reason::Wow64UnixCall
                    | Reason::Syscall
                    | Reason::LinuxInt80
                    | Reason::LinuxSysenter
                    | Reason::X87TopMiss
                    | Reason::EbpNotStack => FaultKind::Harness,
                };
                let access = reason == Reason::Access;
                let exact = !access || (st.rt[rt::W_INEXACT] & rt::INEXACT_BIT) == 0;
                if access && exact {
                    let sp = fault::LAST_FAULT_SP.load(std::sync::atomic::Ordering::Relaxed);
                    if sp != self.host_sp {
                        return Err(harness(format!(
                            "signal delivered with wrong hardware SP: {sp:#x} vs {:#x}",
                            self.host_sp
                        )));
                    }
                }
                let guest_addr =
                    access.then_some(st.rt[rt::W_FAULT_ADDR].wrapping_sub(self.guest_base) as u32);
                Err(X86Fault {
                    kind: if exact { kind } else { FaultKind::Harness },
                    eip: Some(rip as u32),
                    addr: guest_addr,
                    detail: if exact {
                        if reason == Reason::Overflow {
                            "overflow".into()
                        } else {
                            String::new()
                        }
                    } else {
                        "access fault outside a recovery stub".into()
                    },
                    state: (exact && kind != FaultKind::Timeout).then(|| Box::new(state)),
                })
            }
            Stop::Translate { pc, error } => Err(X86Fault {
                kind: FaultKind::Harness,
                eip: Some(pc as u32),
                addr: None,
                detail: format!("armor can't translate: {error:?}"),
                state: None,
            }),
            Stop::Native { rip } => Err(X86Fault {
                kind: FaultKind::Harness,
                eip: Some(rip as u32),
                addr: None,
                detail: "native target on the dev host".into(),
                state: None,
            }),
        }
    }
}

impl Drop for ArmorX86 {
    fn drop(&mut self) {
        if let Some(t) = self.thread.take() {
            self.cache.detach(t);
        }
    }
}

fn harness(detail: impl Into<String>) -> X86Fault {
    X86Fault {
        kind: FaultKind::Harness,
        eip: None,
        addr: None,
        detail: detail.into(),
        state: None,
    }
}
