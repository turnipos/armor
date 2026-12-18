//! RFLAGS in and out of [`CpuState`]: NZCV (x86 CF in C), the PF source
//! byte, the AF byte, DF and TF/NT/AC/ID (`eflags_sys`, POPFQ's).

use armor_core::state::{CpuState, EFLAGS_SYS_MASK};

/// RFLAGS → NZCV and the PF/AF/DF bytes.
pub fn load_flags(st: &mut CpuState, rflags: u64) {
    let bit = |n: u32| (rflags >> n) & 1;
    st.nzcv = bit(7) << 31 | bit(6) << 30 | bit(0) << 29 | bit(11) << 28;
    st.pf = if bit(2) == 1 { 0 } else { 1 };
    st.af = (bit(4) << 4) as u8;
    st.df = bit(10) as u8;
    st.eflags_sys = (rflags & EFLAGS_SYS_MASK) as u32;
}

/// The six status flags, DF and TF/NT/AC/ID in RFLAGS layout, plus the reserved bit 1.
pub fn store_flags(st: &CpuState) -> u64 {
    let n = |b: u32| (st.nzcv >> b) & 1;
    let pf = st.pf.count_ones().is_multiple_of(2) as u64;
    let af = ((st.af >> 4) & 1) as u64;
    2 | n(29)
        | pf << 2
        | af << 4
        | n(30) << 6
        | n(31) << 7
        | (st.df as u64 & 1) << 10
        | n(28) << 11
        | st.eflags_sys as u64
}

/// RFLAGS bits an ARM64 context carries through Wine (`eflags_to_cpsr`):
/// CF, ZF, SF, TF and OF. DF, PF, AF and AC/ID/NT are lost on the way.
pub const CPSR_RFLAGS: u64 = 1 | 1 << 6 | 1 << 7 | 1 << 8 | 1 << 11;

/// RFLAGS bits dropped even on Wine's ARM64→AMD64 exception delivery path
/// (`cpsr_to_eflags` carries CF, PF, AF, ZF, SF, TF and OF, never DF/NT/AC/ID).
pub const NON_CPSR_EXC_RFLAGS: u64 = 1 << 10 | 1 << 14 | 1 << 18 | 1 << 21;

/// RFLAGS of guest exits whose context goes out as an ARM64 context
/// (cooperative suspend, raised exceptions, inline syscalls). Wine resumes
/// them through `BeginSimulation` with only [`CPSR_RFLAGS`] intact, so a
/// thread suspended between `STD` and `CLD` would resume copying forward,
/// and one between `UCOMISD` and `JP` would lose PF. FEX merges the lost
/// bits from its JIT state (`SyncThreadContext`); here they come back only
/// when the resumed RIP and RSP match a parked exit, so a context that
/// moved (SEH unwind, `SetThreadContext` to elsewhere) keeps its own.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParkedFlags {
    /// (rip, rsp, rflags), newest at `next - 1`; rflags 0 = empty (bit 1 is always set).
    slots: [(u64, u64, u64); 4],
    next: usize,
}

impl ParkedFlags {
    pub const fn new() -> Self {
        Self {
            slots: [(0, 0, 0); 4],
            next: 0,
        }
    }

    /// Remember the full RFLAGS of an exit at `rip` with stack `rsp`.
    pub fn park(&mut self, rip: u64, rsp: u64, rflags: u64) {
        self.slots[self.next % 4] = (rip, rsp, rflags | 2);
        self.next = self.next.wrapping_add(1);
    }

    /// Inspect the newest parked RFLAGS matching `rip`/`rsp` without consuming it.
    pub fn peek(&self, rip: u64, rsp: u64) -> Option<u64> {
        for k in 1..=4 {
            let i = self.next.wrapping_sub(k) % 4;
            let (r, s, f) = self.slots[i];
            if f != 0 && r == rip && s == rsp {
                return Some(f);
            }
        }
        None
    }

    /// Drop the newest parked entry matching `rip`/`rsp` when another source
    /// (such as a VEH-edited exception context) already supplied the flags.
    pub fn discard(&mut self, rip: u64, rsp: u64) {
        for k in 1..=4 {
            let i = self.next.wrapping_sub(k) % 4;
            let (r, s, f) = self.slots[i];
            if f != 0 && r == rip && s == rsp {
                self.slots[i].2 = 0;
                return;
            }
        }
    }

    /// RFLAGS to resume a context at `rip`/`rsp` with: `ctx` for the bits
    /// Wine carried, the parked exit's for the rest when one matches (it is
    /// used up). Without a match `ctx` stands as is.
    pub fn resume(&mut self, rip: u64, rsp: u64, ctx: u64) -> u64 {
        for k in 1..=4 {
            let i = self.next.wrapping_sub(k) % 4;
            let (r, s, f) = self.slots[i];
            if f != 0 && r == rip && s == rsp {
                self.slots[i].2 = 0;
                return ctx & CPSR_RFLAGS | f & !CPSR_RFLAGS;
            }
        }
        ctx
    }
}

/// AMD64 `CONTEXT` offsets needed to verify and recover `EFlags` from a
/// VEH-edited exception context before Wine's `NtSetContextThread` masks off
/// CPSR bit 27 (`AF`, `0x10`) and non-CPSR flags (`DF`/`NT`/`AC`/`ID`).
const CTX_FLAGS: usize = 0x30;
const CTX_EFLAGS: usize = 0x44;
const CTX_GPR: usize = 0x78;
const CTX_RSP: usize = CTX_GPR + 8 * 4;
const CTX_RIP: usize = 0xf8;
const CTX_CHECK_END: usize = CTX_RIP + 8;
const CTX_CONTROL_INT: u32 = 0x3; // CONTEXT_AMD64_CONTROL | CONTEXT_AMD64_INTEGER

/// Recent AMD64 `CONTEXT` pointers handed by Wine's `KiUserExceptionDispatcher`
/// to `ResetToConsistentState` before calling VEH/SEH handlers.
///
/// Wine's `NtContinue` converts the VEH-edited AMD64 `CONTEXT` to an ARM64
/// context (`AF` in CPSR bit 27) and passes it to `ntdll.so`'s
/// `NtSetContextThread`, which masks `Cpsr` with `cpsr_user_mask = 0xf620fc30`
/// and drops bit 27 (`AF`, `0x10`) before `BeginSimulation` runs. The
/// original AMD64 `CONTEXT` still sits untouched further down the guest stack;
/// verifying stack bounds, non-overlap with `KiUserEmulationDispatcher`'s
/// frame, all 16 GPRs, `Rip`, and the Wine-carried `CPSR_RFLAGS` recovers the
/// exact `EFlags` the handler wrote.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExceptionContexts {
    slots: [usize; 4],
    next: usize,
}

impl ExceptionContexts {
    pub const fn new() -> Self {
        Self {
            slots: [0; 4],
            next: 0,
        }
    }

    /// Record an AMD64 `CONTEXT` pointer seen in `ResetToConsistentState`.
    pub fn push(&mut self, ctx_ptr: usize) {
        if ctx_ptr != 0 {
            self.slots[self.next % 4] = ctx_ptr;
            self.next = self.next.wrapping_add(1);
        }
    }

    /// If a recorded exception `CONTEXT` lies safely on the current thread's
    /// stack `[stack_limit, stack_base)`, does not overlap the
    /// `KiUserEmulationDispatcher` frame `[entry_sp, resumed_rsp)`, and matches
    /// `ctx` on all 16 GPRs, `Rip`, and [`CPSR_RFLAGS`], consume that slot and
    /// return the merged `EFlags` (`ctx` for [`CPSR_RFLAGS`], the exception
    /// context for the remaining bits including `AF`, `PF`, `DF`, `NT`, `AC`, `ID`).
    ///
    /// # Safety
    /// `ctx` points to a readable AMD64 `CONTEXT`, and `[stack_limit, stack_base)`
    /// is the current thread's committed stack range.
    pub unsafe fn take_matching_eflags(
        &mut self,
        ctx: *const u8,
        entry_sp: u64,
        stack_limit: u64,
        stack_base: u64,
    ) -> Option<u64> {
        if stack_limit == 0 || stack_base <= stack_limit {
            return None;
        }
        // SAFETY: caller guarantees `ctx` points to an AMD64 CONTEXT.
        let (ctx_flags, ctx_eflags, ctx_rip, ctx_rsp) = unsafe {
            (
                (ctx.add(CTX_FLAGS) as *const u32).read_unaligned(),
                (ctx.add(CTX_EFLAGS) as *const u32).read_unaligned() as u64,
                (ctx.add(CTX_RIP) as *const u64).read_unaligned(),
                (ctx.add(CTX_RSP) as *const u64).read_unaligned(),
            )
        };
        if ctx_flags & CTX_CONTROL_INT != CTX_CONTROL_INT {
            return None;
        }
        for k in 1..=4 {
            let i = self.next.wrapping_sub(k) % 4;
            let p = self.slots[i];
            if p == 0 || (p & 7) != 0 {
                continue;
            }
            let start = p as u64;
            let Some(end) = start.checked_add(CTX_CHECK_END as u64) else {
                continue;
            };
            if start < stack_limit || end > stack_base {
                continue;
            }
            // Reject candidates overlapped by KiUserEmulationDispatcher's frame.
            if entry_sp < ctx_rsp && start < ctx_rsp && end > entry_sp {
                continue;
            }
            let cand = p as *const u8;
            // SAFETY: `[start, end)` lies inside `[stack_limit, stack_base)`.
            let matched = unsafe {
                let cf = (cand.add(CTX_FLAGS) as *const u32).read_unaligned();
                let ef = (cand.add(CTX_EFLAGS) as *const u32).read_unaligned() as u64;
                let rip = (cand.add(CTX_RIP) as *const u64).read_unaligned();
                let gprs_match = (0..16).all(|g| {
                    let off = CTX_GPR + 8 * g;
                    (cand.add(off) as *const u64).read_unaligned()
                        == (ctx.add(off) as *const u64).read_unaligned()
                });
                (cf & CTX_CONTROL_INT == CTX_CONTROL_INT
                    && rip == ctx_rip
                    && (ef & CPSR_RFLAGS) == (ctx_eflags & CPSR_RFLAGS)
                    && gprs_match)
                    .then_some(ef)
            };
            if let Some(ef) = matched {
                self.slots[i] = 0;
                return Some((ctx_eflags & CPSR_RFLAGS) | (ef & !CPSR_RFLAGS));
            }
        }
        None
    }
}

// MXCSR bits and their FPCR/FPSR places in Wine's ARM64EC encoding (spec
// §5b): RC ↔ RMode (the two bits swap), FTZ ↔ FZ, DAZ ↔ FZ16, masks ↔
// inverted trap enables, status flags ↔ FPSR cumulative bits.
const MX_MASKS: u32 = 0x1f80;
/// (MXCSR mask bit, FPCR trap-enable bit): IM IOE, DM IDE, ZM DZE, OM OFE, UM UFE, PM IXE.
const TRAPS: [(u32, u32); 6] = [(7, 8), (8, 15), (9, 9), (10, 10), (11, 11), (12, 12)];
/// (MXCSR flag bit, FPSR bit): IE IOC, DE IDC, ZE DZC, OE OFC, UE UFC, PE IXC.
const FLAGS: [(u32, u32); 6] = [(0, 0), (1, 7), (2, 1), (3, 2), (4, 3), (5, 4)];

/// The FPCR and FPSR EC code runs with for guest `mx`.
pub fn ec_fp_env(mx: u32) -> (u64, u64) {
    let bit = |n: u32| ((mx >> n) & 1) as u64;
    let mut fpcr = bit(13) << 23 | bit(14) << 22 | bit(15) << 24 | bit(6) << 19;
    for (m, t) in TRAPS {
        fpcr |= (1 - bit(m)) << t;
    }
    let fpsr = FLAGS.iter().fold(0, |a, &(f, s)| a | bit(f) << s);
    (fpcr, fpsr)
}

/// Guest MXCSR after EC code ran with `fpcr`/`fpsr`. The masks stay the
/// guest's: trap enables read as zero on these cores.
pub fn mxcsr_from_ec(old: u32, fpcr: u64, fpsr: u64) -> u32 {
    let bit = |v: u64, n: u32| ((v >> n) & 1) as u32;
    let mut mx = old & MX_MASKS;
    mx |= bit(fpcr, 23) << 13 | bit(fpcr, 22) << 14 | bit(fpcr, 24) << 15 | bit(fpcr, 19) << 6;
    FLAGS.iter().fold(mx, |a, &(f, s)| a | bit(fpsr, s) << f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_the_status_flags_and_df() {
        let mut st = CpuState::default();
        for f in [0x2u64, 0x8d7, 0x403, 0x46, 0x897, 0x24_48d7] {
            load_flags(&mut st, f);
            assert_eq!(store_flags(&st), f);
        }
    }

    #[test]
    fn mxcsr_survives_the_ec_boundary() {
        // Default; RC=up + FTZ + DAZ + flags; RC=zero with ZM cleared.
        for mx in [0x1f80u32, 0x5fff & !0x2000 | 0x1f80, 0x7d80 | 0x25] {
            let (fpcr, fpsr) = ec_fp_env(mx);
            assert_eq!(mxcsr_from_ec(mx, fpcr, fpsr), mx, "{mx:#x}");
        }
        // RC=down is RMode RM (bit 23); FTZ is FZ; masked exceptions trap nowhere.
        assert_eq!(ec_fp_env(0x3f80).0, 1 << 23);
        assert_eq!(ec_fp_env(0x9f80).0, 1 << 24);
        // EC code that sets FZ and raises inexact shows up in MXCSR.
        assert_eq!(mxcsr_from_ec(0x1f80, 1 << 24, 1 << 4), 0x9fa0);
    }

    #[test]
    fn parked_flags_restore_what_the_arm64_context_drops() {
        let mut p = ParkedFlags::new();
        // STD + PF + AF + ZF + AC at the exit; Wine hands back NZCV/TF only (0x202 base).
        let exit = 0x2 | 1 << 10 | 1 << 2 | 1 << 4 | 1 << 6 | 1 << 18;
        p.park(0x1000, 0x8000, exit);
        let ctx = 0x202 | 1 << 6 | 1 << 11; // the resumer also set OF
        assert_eq!(
            p.resume(0x1000, 0x8000, ctx),
            0x2 | 1 << 10 | 1 << 2 | 1 << 4 | 1 << 6 | 1 << 18 | 1 << 11
        );
        // Used up: a second resume at the same spot keeps the context's flags.
        assert_eq!(p.resume(0x1000, 0x8000, 0x202), 0x202);
    }

    #[test]
    fn parked_flags_ignore_a_context_that_moved() {
        let mut p = ParkedFlags::new();
        p.park(0x1000, 0x8000, 0x402);
        // SEH unwind to another frame or RIP: DF stays clear as the ABI wants.
        assert_eq!(p.resume(0x2000, 0x8000, 0x202), 0x202);
        assert_eq!(p.resume(0x1000, 0x7f00, 0x202), 0x202);
        // Nested exits: the newest match wins, older ones stay parked.
        p.park(0x3000, 0x7000, 0x406);
        p.park(0x3000, 0x7000, 0x006);
        assert_eq!(p.resume(0x3000, 0x7000, 0x202), 0x006);
        assert_eq!(p.resume(0x3000, 0x7000, 0x202), 0x406);
        assert_eq!(p.resume(0x1000, 0x8000, 0x202), 0x402);
    }

    #[test]
    fn exception_contexts_recover_af_and_reject_stale_or_overlapped() {
        #[repr(C, align(16))]
        struct FakeCtx([u8; 0x120]);
        fn make_ctx(rip: u64, rsp: u64, eflags: u32, rax: u64) -> FakeCtx {
            let mut c = FakeCtx([0; 0x120]);
            c.0[CTX_FLAGS..CTX_FLAGS + 4].copy_from_slice(&0x0010_0003u32.to_le_bytes());
            c.0[CTX_EFLAGS..CTX_EFLAGS + 4].copy_from_slice(&eflags.to_le_bytes());
            c.0[CTX_GPR..CTX_GPR + 8].copy_from_slice(&rax.to_le_bytes());
            c.0[CTX_RSP..CTX_RSP + 8].copy_from_slice(&rsp.to_le_bytes());
            c.0[CTX_RIP..CTX_RIP + 8].copy_from_slice(&rip.to_le_bytes());
            c
        }

        // Simulate a thread stack containing two nested VEH-edited contexts below entry_sp.
        let mut stack = [FakeCtx([0; 0x120]), FakeCtx([0; 0x120])];
        let stack_limit = stack.as_ptr() as u64;
        let stack_base = stack_limit + 0x2000;
        let resumed_rsp = stack_base - 0x100;
        let entry_sp = resumed_rsp - 0x400;

        // Outer VEH set AF (0x10) + DF (0x400) + CF (0x1); inner VEH set AF + PF (0x4) + ZF (0x40).
        stack[0] = make_ctx(0x401007, resumed_rsp, 0x202 | 0x411, 0xaaaa);
        stack[1] = make_ctx(0x402003, resumed_rsp, 0x202 | 0x054, 0xbbbb);

        let mut ec = ExceptionContexts::new();
        ec.push(stack[0].0.as_ptr() as usize);
        ec.push(stack[1].0.as_ptr() as usize);

        // Wine's NtSetContextThread stripped AF (0x10) and DF (0x400) before BeginSimulation.
        let wine_inner = make_ctx(0x402003, resumed_rsp, 0x202 | 0x044, 0xbbbb);
        // SAFETY: `wine_inner` is valid and `[stack_limit, stack_base)` covers `stack`.
        let got_inner = unsafe {
            ec.take_matching_eflags(wine_inner.0.as_ptr(), entry_sp, stack_limit, stack_base)
        };
        assert_eq!(got_inner, Some(0x202 | 0x054));

        // Slot consumed: a second call with the same context returns None.
        assert_eq!(
            // SAFETY: `wine_inner` is valid and `[stack_limit, stack_base)` covers `stack`.
            unsafe {
                ec.take_matching_eflags(wine_inner.0.as_ptr(), entry_sp, stack_limit, stack_base)
            },
            None
        );

        // Mismatched GPR must not match outer.
        let bad_gpr = make_ctx(0x401007, resumed_rsp, 0x202 | 0x001, 0xdead);
        assert_eq!(
            // SAFETY: `bad_gpr` is valid and `[stack_limit, stack_base)` covers `stack`.
            unsafe {
                ec.take_matching_eflags(bad_gpr.0.as_ptr(), entry_sp, stack_limit, stack_base)
            },
            None
        );

        // Overlapping `[entry_sp, resumed_rsp)` must be rejected without reading.
        let wine_outer = make_ctx(0x401007, resumed_rsp, 0x202 | 0x001, 0xaaaa);
        assert_eq!(
            // SAFETY: `wine_outer` is valid and `[stack_limit, stack_base)` covers `stack`.
            unsafe {
                ec.take_matching_eflags(wine_outer.0.as_ptr(), stack_limit, stack_limit, stack_base)
            },
            None
        );

        // Outside `[stack_limit, stack_base)` (e.g. after fiber switch) must be rejected.
        assert_eq!(
            // SAFETY: bounds reject every slot before any dereference.
            unsafe {
                ec.take_matching_eflags(
                    wine_outer.0.as_ptr(),
                    entry_sp,
                    stack_base + 0x1000,
                    stack_base + 0x2000,
                )
            },
            None
        );

        // Valid outer VEH resume recovers AF and DF.
        // SAFETY: as above.
        let got_outer = unsafe {
            ec.take_matching_eflags(wine_outer.0.as_ptr(), entry_sp, stack_limit, stack_base)
        };
        assert_eq!(got_outer, Some(0x202 | 0x411));
    }
}
