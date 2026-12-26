//! Armor on a macOS (Apple Silicon) dev host: [`host::MacHost`] gives the
//! runtime dual-mapped code memory, [`fault`] turns guest memory faults into
//! exact guest exceptions (and finishes unaligned acquire/release accesses),
//! and [`Armor`] runs oracle cases through translated code.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod afp;
pub mod fault;
pub mod host;

pub use armor_core::Options;

use armor_core::state::{CpuState, Reason};
use armor_oracle::{Case, Executor, Fault, FaultKind, Outcome, State};
use armor_runtime::{Cache, Config, Host, Stop, Thread, rt, slice_fetch};
use host::{MacHost, Mapping};

/// Back-edges a case may take before it is a `Timeout`.
pub const FUEL: u64 = 1_000_000;

/// The oracle executor backed by Armor.
#[derive(Debug)]
pub struct Armor {
    // Declared first: dropped (detached) before the cache.
    thread: Option<Thread>,
    cache: Box<Cache<MacHost>>,
    mem: Option<Mapping>,
    code: Option<Mapping>,
}

/// A small cache: cases are short, and a full arena flushes.
pub fn oracle_config() -> Config {
    Config {
        arena_size: 4 << 20,
        arenas: 2,
        l2_log2: 12,
        max_threads: 8,
        opts: armor_core::Options::default(),
        // Cases run from a copy of their code, not from guest memory.
        smc: false,
        ..Config::default()
    }
}

impl Armor {
    pub fn new() -> Result<Armor, String> {
        Armor::with_options(armor_core::Options::default())
    }

    pub fn with_options(opts: armor_core::Options) -> Result<Armor, String> {
        Armor::with_config(opts, |_| {})
    }

    /// [`Armor::with_options`], with `edit` adjusting the runtime [`Config`]
    /// (e.g. `volatile_metadata`).
    pub fn with_config(
        opts: armor_core::Options,
        edit: impl FnOnce(&mut Config),
    ) -> Result<Armor, String> {
        // Claim the default guest addresses before anything else can land there.
        let code = Some(Mapping::new(armor_oracle::CODE_BASE, 1)?);
        let mem = Some(Mapping::new(armor_oracle::MEM_BASE, 0x2000)?);
        let mut cfg = Config {
            opts,
            ..oracle_config()
        };
        edit(&mut cfg);
        // Cache::new gates the FPCR glue on host AFP, but lowering consumes
        // cfg.opts directly. Apply the same restriction after any caller edits.
        let host = MacHost::new();
        let requested = cfg.opts.features;
        let detected = host.features();
        cfg.opts.features = afp::for_host(requested, detected);
        cfg.opts.hw_tso &= detected.hw_tso;
        if cfg.opts.features != requested {
            static REPORT: std::sync::Once = std::sync::Once::new();
            REPORT.call_once(|| {
                eprintln!(
                    "armor-exec: FP fallback; requested={requested:?} detected={detected:?} effective={:?}",
                    cfg.opts.features
                );
            });
        }
        let cache = Box::new(Cache::new(host, cfg).map_err(|e| format!("runtime: {e:?}"))?);
        let thread = Some(cache.attach().map_err(|e| format!("{e:?}"))?);
        fault::install()?;
        Ok(Armor {
            thread,
            cache,
            mem,
            code,
        })
    }

    /// The cache (for tests that look at translations).
    pub fn cache(&self) -> &Cache<MacHost> {
        &self.cache
    }
}

impl Drop for Armor {
    fn drop(&mut self) {
        if let Some(t) = self.thread.take() {
            self.cache.detach(t);
        }
    }
}

/// Map (or keep) `slot` at exactly `base` with at least `len` bytes.
fn ensure(slot: &mut Option<Mapping>, base: u64, len: usize) -> Result<&mut Mapping, String> {
    if slot.as_ref().is_some_and(|m| m.base != base || m.len < len) {
        *slot = None;
    }
    if slot.is_none() {
        *slot = Some(Mapping::new(base, len)?);
    }
    slot.as_mut().ok_or_else(|| "mapping".into())
}

pub use armor_runtime::flags::{load_flags, store_flags};

impl Executor for Armor {
    fn name(&self) -> &str {
        "armor"
    }

    fn run(&mut self, case: &Case) -> Outcome {
        let mem = ensure(&mut self.mem, case.mem_base, case.mem.len()).map_err(Fault::harness)?;
        mem.bytes_mut()[..case.mem.len()].copy_from_slice(&case.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let code = ensure(&mut self.code, case.code_base, case.code.len().max(1))
            .map_err(Fault::harness)?;
        code.bytes_mut()[..case.code.len()].copy_from_slice(&case.code);
        let t = self
            .thread
            .as_mut()
            .ok_or_else(|| Fault::harness("no thread"))?;
        let st: &mut CpuState = &mut t.state;
        st.gpr = case.gpr;
        st.rip = case.code_base;
        st.fuel = FUEL;
        st.mxcsr = case.mxcsr;
        st.xmm = case.xmm;
        st.reset_x87();
        // FS = 0 as on Windows x64; GS (the TEB there) is the sandbox here.
        st.seg_base = [0, case.mem_base];
        load_flags(st, case.rflags);
        // The previous case's code sat at the same guest addresses.
        let end = case.code_base + case.code.len() as u64;
        self.cache.invalidate(None, case.code_base, end + 16);
        let (jit_lo, jit_hi) = self.cache.code_range();
        let armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: self.cache.glue().trap,
            index: self.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*self.cache,
        });
        armed.rerun_split();
        let fetch = slice_fetch(case.code_base, &case.code);
        let stop = loop {
            let stop = self.cache.run(t, &fetch, Some(end));
            // A plain access the handler sent back to rerun split.
            if matches!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    ..
                }
            ) && fault::take_retry()
            {
                continue;
            }
            break stop;
        };
        drop(armed);
        let st: &CpuState = &t.state;
        let state = State {
            gpr: st.gpr,
            rflags: store_flags(st),
            xmm: st.xmm,
            mxcsr: st.mxcsr,
            mem: self
                .mem
                .as_ref()
                .map_or_else(Vec::new, |m| m.bytes()[..case.mem.len()].to_vec()),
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
                // An access fault without a recovery stub has no exact state.
                let exact = !access || (st.rt[rt::W_INEXACT] & rt::INEXACT_BIT) == 0;
                Err(Fault {
                    kind: if exact { kind } else { FaultKind::Harness },
                    rip: Some(rip),
                    addr: access.then_some(st.rt[rt::W_FAULT_ADDR]),
                    detail: if exact {
                        String::new()
                    } else {
                        "access fault outside a recovery stub".into()
                    },
                    state: (exact && kind != FaultKind::Timeout).then(|| Box::new(state)),
                })
            }
            Stop::Translate { pc, error } => Err(Fault {
                kind: FaultKind::Harness,
                rip: Some(pc),
                addr: None,
                detail: format!("armor can't translate: {error:?}"),
                state: None,
            }),
            Stop::Native { rip } => Err(Fault {
                kind: FaultKind::Harness,
                rip: Some(rip),
                addr: None,
                detail: "native target on the dev host".into(),
                state: None,
            }),
        }
    }
}

#[cfg(test)]
mod diskcache_tests;
#[cfg(test)]
mod tests;
