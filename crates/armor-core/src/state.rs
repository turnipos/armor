//! Per-thread CPU state block shared by translated code, glue and runtime.
//! Translated code addresses it through x28 (docs/ir.md § Registers), so
//! the layout is ABI: offsets are constants checked by a test.

/// Guest state at dispatcher boundaries plus runtime fields.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuState {
    /// Guest GPRs (x86 order) while not in translated code.
    pub gpr: [u64; 16],
    /// Next guest RIP after an exit (or the faulting RIP after a trap).
    pub rip: u64,
    /// NZCV holding SF/ZF/CF/OF (x86 CF in C) while not in translated code.
    pub nzcv: u64,
    /// Host address `enter` jumps to.
    pub entry: u64,
    /// Host SP saved by `enter`.
    pub host_sp: u64,
    /// Host address of the patchable branch that exited, 0 if none.
    pub exit_site: u64,
    /// [`Reason`] of the last exit.
    pub reason: u64,
    /// Back-edges left before a [`Reason::Timeout`] exit.
    pub fuel: u64,
    /// Host addresses of the exit and trap glue.
    pub glue_exit: u64,
    pub glue_trap: u64,
    /// PF is the even parity of this byte.
    pub pf: u8,
    /// AF is bit 4 of this byte.
    pub af: u8,
    /// Direction flag (0/1): CLD/STD write it, string ops read it.
    pub df: u8,
    /// Nonzero: every `ymm_hi` is known zero (set by a region exit that
    /// zeroed all 16, e.g. after `vzeroupper`), so an exit that would only
    /// store zero halves skips them. 0 (the default) promises nothing: any
    /// writer of a possibly nonzero `ymm_hi` clears it, translated code with
    /// `strb wzr` and hosts by assignment ([`CpuState::ymm_dirty`]).
    pub ymm_clean: u8,
    /// Runtime-owned: entries into inline-checked regions (Checked pages,
    /// `armor_runtime::glue::checked_stub`), counted so every
    /// `CHECK_BUDGET`-th one verifies in the dispatcher instead. Translated
    /// code from `armor-core` never touches it.
    pub chk_count: u32,
    pub mxcsr: u32,
    /// EFLAGS bits POPFQ sets that Armor keeps but does not act on yet:
    /// TF (8), NT (14), AC (18), ID (21). PUSHFQ reads them back.
    pub eflags_sys: u32,
    pub xmm: [u128; 16],
    /// Register allocator spill slots (translated code only).
    pub spill: [u64; SPILL_SLOTS],
    pub vspill: [u128; VSPILL_SLOTS],
    /// Words owned by the runtime (poll word, L1 pointer, epochs; see
    /// `armor_runtime::rt`). Translated code never touches them; the
    /// runtime's glue and region prologues do.
    pub rt: [u64; RT_WORDS],
    /// FS and GS bases for segment-prefixed operands (Wine: 0 and the TEB).
    pub seg_base: [u64; 2],
    /// x87 FPU stack registers in 64-bit reduced-precision mode (IEEE-754 `f64`
    /// bit patterns), indexed by physical slot `0..8` (`ST(i)` = `(TOP + i) & 7`).
    pub x87_st: [u64; 8],
    /// x87 FPU control word (default `0x037f`).
    pub x87_fcw: u16,
    /// x87 FPU status word (`TOP` in bits `[13:11]`, C0–C3 condition codes).
    pub x87_fsw: u16,
    /// x87 FPU tag word (2 bits per physical slot, `0b11` = empty, default `0xffff`).
    pub x87_ftw: u16,
    /// Pending assist operation for [`Reason::X87Assist`].
    pub x87_assist_op: u16,
    /// Payload words passed to [`crate::x87::assist`] (e.g. loaded binary80 bytes).
    pub x87_assist_arg: u64,
    pub x87_assist_arg2: u64,
    /// Upper 128 bits (`[255:128]`) of AVX YMM0–YMM15 registers at region
    /// boundaries (appended at end to preserve every existing field offset).
    pub ymm_hi: [u128; 16],
    /// x87 FPU last-instruction pointer (`FIP`), updated by non-control x87 ops
    /// and saved/restored by `FNSTENV`/`FLDENV`/`FNSAVE`/`FRSTOR`/`FXSAVE`/`FXRSTOR`.
    pub x87_fip: u64,
    /// Per-physical-slot bitmask of x87 slots `0..8` last written by an MMX
    /// instruction (stores raw 64-bit value + `0xFFFF` upper-16 in `FNSAVE`/`FXSAVE`,
    /// preserves `0x0000` all-valid tag word in `FNSAVE`/`FNSTENV` while non-zero,
    /// and converts x87 `f64` slots to 80-bit significands on MMX read when bit is 0).
    pub x87_mmx_mask: u16,
    pub _pad_x87: [u8; 6],
}

/// Runtime-owned words at the end of the [`CpuState`].
pub const RT_WORDS: usize = 16;

/// Spill slots per region.
pub const SPILL_SLOTS: usize = 64;
pub const VSPILL_SLOTS: usize = 32;

/// Why translated code returned to the dispatcher.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Continue at `rip`.
    Exit = 0,
    Divide = 1,
    InvalidOpcode = 2,
    /// Memory fault (set by the host's fault handler).
    Access = 3,
    /// Fuel ran out on a back-edge.
    Timeout = 4,
    /// #GP.
    Protection = 5,
    /// #BP (INT3); `rip` is the next instruction.
    Breakpoint = 6,
    /// #DE from division quotient overflow (Windows: `STATUS_INTEGER_OVERFLOW`).
    Overflow = 7,
    /// #XM: unmasked SSE/SSE2 floating-point exception.
    SimdFp = 8,
    /// Internal runtime assist for x87 transcendentals / binary80 conversion
    /// (`crate::x87::assist`); handled inside `Cache::run`, never a guest fault.
    X87Assist = 9,
    /// [`crate::Mode::X86`]: the WoW64 syscall bop (`int 0x2e`, see
    /// [`WOW64_BOP_CODE`]); `rip` is the next instruction, EAX the service.
    Wow64Syscall = 10,
    /// [`crate::Mode::X86`]: the Wine unix-call opcode (`int 0x2f`, see
    /// [`WOW64_UNIX_OPCODE`]); `rip` is the next instruction.
    Wow64UnixCall = 11,
    /// [`crate::Mode::X64`]: `SYSCALL` (`0F 05`); `rcx = next_rip`, `r11 = rflags`,
    /// `rip` is the next instruction.
    Syscall = 12,
    /// [`crate::Mode::X86`] with `Options::linux_syscall`: `int 0x80` (`CD 80`);
    /// `rip` is the next instruction.
    LinuxInt80 = 13,
    /// [`crate::Mode::X86`] with `Options::linux_syscall`: `sysenter` (`0F 34`);
    /// `rip` is the next instruction.
    LinuxSysenter = 14,
    /// [`crate::Mode::X86`]: the region at `rip` was compiled for another x87
    /// `TOP` than the one in `x87_fsw` (`Options::x87_top`); nothing ran yet.
    /// The runtime drops and recompiles it; never a guest fault.
    X87TopMiss = 15,
    /// #DB trap: an instruction ran with TF set (single-step) or `INT1`
    /// (`F1`, ICEBP); `rip` is the next instruction. The runtime raises it,
    /// TF still set; Windows hosts clear TF in the exception context.
    SingleStep = 16,
    /// #GP from a ring-0 privileged instruction (Windows: `STATUS_PRIVILEGED_INSTRUCTION`;
    /// Linux: `SIGSEGV` `SI_KERNEL`).
    Privileged = 17,
    /// [`crate::Mode::X86`]: the region at `rip` guarded `[ebp±k]` `StackRelaxed`
    /// accesses on `EBP` lying inside the active thread stack, and was entered
    /// with `EBP` outside those bounds (e.g. an FPO heap pointer); nothing ran yet.
    /// The runtime drops and recompiles `rip` with `EBP` kept `Ordering::Tso`.
    EbpNotStack = 18,
}

impl Reason {
    pub fn from_u64(x: u64) -> Option<Reason> {
        Some(match x {
            0 => Reason::Exit,
            1 => Reason::Divide,
            2 => Reason::InvalidOpcode,
            3 => Reason::Access,
            4 => Reason::Timeout,
            5 => Reason::Protection,
            6 => Reason::Breakpoint,
            7 => Reason::Overflow,
            8 => Reason::SimdFp,
            9 => Reason::X87Assist,
            10 => Reason::Wow64Syscall,
            11 => Reason::Wow64UnixCall,
            12 => Reason::Syscall,
            13 => Reason::LinuxInt80,
            14 => Reason::LinuxSysenter,
            15 => Reason::X87TopMiss,
            16 => Reason::SingleStep,
            17 => Reason::Privileged,
            18 => Reason::EbpNotStack,
            _ => return None,
        })
    }
}

/// [`crate::Mode::X86`]: the `gpr` slot holding guest ESP at `CpuState`
/// boundaries (home `x19`, R12's slot: R8–R15 don't exist in 32-bit code).
/// `gpr[4]` stays the slot the glue loads into hardware SP, so a WoW64
/// runtime keeps a 16-byte-aligned host stack there; translated `Mode::X86`
/// code never reads or writes SP (4-byte-aligned ESP can't live in SP).
pub const X86_ESP: usize = 12;

/// [`crate::Mode::X86`] bytes for Wine's `BTCpuGetBopCode`: `int 0x2e; ret`.
/// The 32-bit syscall thunk calls them; Armor exits with
/// [`Reason::Wow64Syscall`] at the `ret`, which returns to the thunk.
pub const WOW64_BOP_CODE: [u8; 3] = [0xcd, 0x2e, 0xc3];
/// [`crate::Mode::X86`] bytes for Wine's `__wine_get_unix_opcode`:
/// `int 0x2f; ret` (Windows never uses vector 0x2f from user mode).
pub const WOW64_UNIX_OPCODE: [u8; 3] = [0xcd, 0x2f, 0xc3];

pub const GPR: u32 = 0;
pub const RIP: u32 = 128;
pub const NZCV: u32 = 136;
pub const ENTRY: u32 = 144;
pub const HOST_SP: u32 = 152;
pub const EXIT_SITE: u32 = 160;
pub const REASON: u32 = 168;
pub const FUEL: u32 = 176;
pub const GLUE_EXIT: u32 = 184;
pub const GLUE_TRAP: u32 = 192;
pub const PF: u32 = 200;
pub const AF: u32 = 201;
pub const DF: u32 = 202;
pub const YMM_CLEAN: u32 = 203;
pub const CHK_COUNT: u32 = 204;
pub const MXCSR: u32 = 208;
pub const EFLAGS_SYS: u32 = 212;
/// The EFLAGS bits kept in `eflags_sys`.
pub const EFLAGS_SYS_MASK: u64 = 1 << 8 | 1 << 14 | 1 << 18 | 1 << 21;
pub const XMM: u32 = 224;
pub const SPILL: u32 = 480;
pub const VSPILL: u32 = 992;
pub const RT: u32 = 1504;
/// Runtime-populated return address stack (spec §3.4) fields and glue entry
/// points inside `CpuState.rt` (must match `armor_runtime::rt` / `thread`).
/// Pointer to the thread's indirect-branch L1 (`armor_runtime::rt::W_L1`):
/// [`L1_SETS`] sets × [`L1_WAYS`] ways (`L1_ENTRIES` = 1024 entries = 16 KiB)
/// of `{ guest_rip: u64, host_code: u64 }`, indexed by
/// `(crc32cx(0, rip) & L1_SET_MASK_BYTES)` (pinned in `x24`).
pub const L1_PTR: u32 = RT + 8;
/// The thread's poll word (`armor_runtime::rt::W_POLL`): non-zero when the
/// runtime wants the thread back in the dispatcher (doorbell, flush, ...).
/// Only `Options.inline_ras` code reads it from translated code.
pub const POLL: u32 = RT;
/// 2-way set-associative L1 geometry (`512 × 2 × 16 B = 16 KiB`).
pub const L1_SETS: u64 = 512;
pub const L1_WAYS: u64 = 2;
/// Total entries in the runtime's L1 (`armor_runtime::thread::L1_ENTRIES`).
pub const L1_ENTRIES: u64 = L1_SETS * L1_WAYS;
/// Byte-offset mask for a 32-byte 2-way set (`511 << 5 = 0x3fe0`, single ARM64 `LogImm`).
pub const L1_SET_MASK_BYTES: u64 = (L1_SETS - 1) << 5;
pub const RAS_EPOCH: u32 = RT + 8 * 8;
/// Base of the thread's return address stack: guard-page bracketed buffer of
/// `1 << RAS_BITS` bytes (`16 KiB = 1024 × 16 B`). Slot 0 holds sentinel
/// `{RAS_EMPTY, ret_empty_stub}` so an empty RAS never underflow-faults on `RET`.
pub const RAS_BASE: u32 = RT + 8 * 11;
/// Address of the next free RAS entry (pinned in `x23` while executing
/// translated code; synced back at glue/EC exit). Reset value is
/// `RAS_BASE + RAS_INIT_OFF`.
pub const RAS_SP: u32 = RT + 8 * 12;
/// log2 of the RAS buffer's usable bytes (1024 entries × 16 B = 16 KiB).
pub const RAS_BITS: u8 = 14;
/// Total usable bytes in the RAS buffer (between the lower and upper guard pages).
pub const RAS_BYTES: u64 = 1 << RAS_BITS;
/// Initial `RAS_SP` offset from `RAS_BASE` (slot 0 is the sentinel `{RAS_EMPTY, ret_empty_stub}`).
pub const RAS_INIT_OFF: u64 = 16;
/// Byte-offset mask of an entry in the RAS buffer.
pub const RAS_MASK: u64 = (1 << RAS_BITS) - 16;
pub const GLUE_RAS_PUSH: u32 = RT + 8 * 13;
pub const GLUE_CALL: u32 = RT + 8 * 14;
pub const GLUE_RET: u32 = RT + 8 * 15;
pub const SEG_BASE: u32 = 1632;
pub const X87_ST: u32 = 1648;
pub const X87_FCW: u32 = 1712;
pub const X87_FSW: u32 = 1714;
pub const X87_FTW: u32 = 1716;
pub const X87_ASSIST_OP: u32 = 1718;
pub const X87_ASSIST_ARG: u32 = 1720;
pub const X87_ASSIST_ARG2: u32 = 1728;
pub const YMM_HI: u32 = 1744;
pub const X87_FIP: u32 = 2000;
pub const X87_MMX_MASK: u32 = 2008;

/// Default x87 control word after `FNINIT` / reset (all exceptions masked, 64-bit PC, RNE).
pub const X87_FCW_DEFAULT: u16 = 0x037f;
/// Default x87 tag word after `FNINIT` / reset (all 8 slots empty).
pub const X87_FTW_EMPTY: u16 = 0xffff;

impl CpuState {
    /// [`crate::Mode::X86`] guest ESP (see [`X86_ESP`]).
    pub fn esp(&self) -> u32 {
        self.gpr[X86_ESP] as u32
    }

    /// Set [`crate::Mode::X86`] guest ESP (zero-extended, see [`X86_ESP`]).
    pub fn set_esp(&mut self, esp: u32) {
        self.gpr[X86_ESP] = u64::from(esp);
    }

    /// Host code wrote `ymm_hi` (context restore, signal return, ptrace):
    /// drop the all-zero promise of [`CpuState::ymm_clean`].
    pub fn ymm_dirty(&mut self) {
        self.ymm_clean = 0;
    }

    /// [`CpuState::ymm_clean`]'s invariant: clean means all halves zero.
    pub fn ymm_clean_holds(&self) -> bool {
        self.ymm_clean == 0 || self.ymm_hi == [0; 16]
    }

    /// Reset the x87 FPU state to power-on / `FNINIT` defaults.
    pub fn reset_x87(&mut self) {
        self.x87_st = [0; 8];
        self.x87_fcw = X87_FCW_DEFAULT;
        self.x87_fsw = 0;
        self.x87_ftw = X87_FTW_EMPTY;
        self.x87_assist_op = 0;
        self.x87_assist_arg = 0;
        self.x87_assist_arg2 = 0;
        self.x87_fip = 0;
        self.x87_mmx_mask = 0;
    }
}

impl Default for CpuState {
    fn default() -> Self {
        CpuState {
            gpr: [0; 16],
            rip: 0,
            nzcv: 0,
            entry: 0,
            host_sp: 0,
            exit_site: 0,
            reason: 0,
            fuel: 0,
            glue_exit: 0,
            glue_trap: 0,
            pf: 0,
            af: 0,
            df: 0,
            ymm_clean: 0,
            chk_count: 0,
            mxcsr: 0,
            eflags_sys: 0,
            xmm: [0; 16],
            spill: [0; SPILL_SLOTS],
            vspill: [0; VSPILL_SLOTS],
            rt: [0; RT_WORDS],
            seg_base: [0; 2],
            x87_st: [0; 8],
            x87_fcw: X87_FCW_DEFAULT,
            x87_fsw: 0,
            x87_ftw: X87_FTW_EMPTY,
            x87_assist_op: 0,
            x87_assist_arg: 0,
            x87_assist_arg2: 0,
            ymm_hi: [0; 16],
            x87_fip: 0,
            x87_mmx_mask: 0,
            _pad_x87: [0; 6],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;

    #[test]
    fn layout_matches_constants() {
        assert_eq!(offset_of!(CpuState, gpr), GPR as usize);
        assert_eq!(offset_of!(CpuState, rip), RIP as usize);
        assert_eq!(offset_of!(CpuState, nzcv), NZCV as usize);
        assert_eq!(offset_of!(CpuState, entry), ENTRY as usize);
        assert_eq!(offset_of!(CpuState, host_sp), HOST_SP as usize);
        assert_eq!(offset_of!(CpuState, exit_site), EXIT_SITE as usize);
        assert_eq!(offset_of!(CpuState, reason), REASON as usize);
        assert_eq!(offset_of!(CpuState, fuel), FUEL as usize);
        assert_eq!(offset_of!(CpuState, glue_exit), GLUE_EXIT as usize);
        assert_eq!(offset_of!(CpuState, glue_trap), GLUE_TRAP as usize);
        assert_eq!(offset_of!(CpuState, pf), PF as usize);
        assert_eq!(offset_of!(CpuState, af), AF as usize);
        assert_eq!(offset_of!(CpuState, df), DF as usize);
        assert_eq!(offset_of!(CpuState, chk_count), CHK_COUNT as usize);
        assert_eq!(offset_of!(CpuState, mxcsr), MXCSR as usize);
        assert_eq!(offset_of!(CpuState, eflags_sys), EFLAGS_SYS as usize);
        assert_eq!(offset_of!(CpuState, xmm), XMM as usize);
        assert_eq!(offset_of!(CpuState, spill), SPILL as usize);
        assert_eq!(offset_of!(CpuState, vspill), VSPILL as usize);
        assert_eq!(offset_of!(CpuState, rt), RT as usize);
        assert_eq!(offset_of!(CpuState, seg_base), SEG_BASE as usize);
        assert_eq!(offset_of!(CpuState, x87_st), X87_ST as usize);
        assert_eq!(offset_of!(CpuState, x87_fcw), X87_FCW as usize);
        assert_eq!(offset_of!(CpuState, x87_fsw), X87_FSW as usize);
        assert_eq!(offset_of!(CpuState, x87_ftw), X87_FTW as usize);
        assert_eq!(offset_of!(CpuState, x87_assist_op), X87_ASSIST_OP as usize);
        assert_eq!(
            offset_of!(CpuState, x87_assist_arg),
            X87_ASSIST_ARG as usize
        );
        assert_eq!(
            offset_of!(CpuState, x87_assist_arg2),
            X87_ASSIST_ARG2 as usize
        );
        assert_eq!(offset_of!(CpuState, ymm_hi), YMM_HI as usize);
        assert_eq!(offset_of!(CpuState, x87_fip), X87_FIP as usize);
        assert_eq!(offset_of!(CpuState, x87_mmx_mask), X87_MMX_MASK as usize);
        assert_eq!(offset_of!(CpuState, ymm_clean), YMM_CLEAN as usize);
    }

    #[test]
    fn reason_from_u64_round_trips() {
        for (n, want) in [
            (0, Reason::Exit),
            (1, Reason::Divide),
            (2, Reason::InvalidOpcode),
            (3, Reason::Access),
            (4, Reason::Timeout),
            (5, Reason::Protection),
            (6, Reason::Breakpoint),
            (7, Reason::Overflow),
            (8, Reason::SimdFp),
            (9, Reason::X87Assist),
            (10, Reason::Wow64Syscall),
            (11, Reason::Wow64UnixCall),
            (12, Reason::Syscall),
            (13, Reason::LinuxInt80),
            (14, Reason::LinuxSysenter),
            (15, Reason::X87TopMiss),
            (16, Reason::SingleStep),
            (17, Reason::Privileged),
            (18, Reason::EbpNotStack),
        ] {
            assert_eq!(want as u64, n);
            assert_eq!(Reason::from_u64(n), Some(want));
        }
        assert_eq!(Reason::from_u64(19), None);
    }
}
