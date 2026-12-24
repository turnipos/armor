//! Whole-function stack-escape analysis over one `.pdata` function.
//!
//! Decodes the function's CFG (recursive descent, chained fragments
//! included), runs a forward dataflow fixpoint tracking each GPR's abstract
//! value relative to the function-entry `RSP`, and proves which guest
//! instructions only touch this activation's own, never-escaping frame.
//!
//! Abstract values ([`V`]): `Top` (not frame-derived), `Const(c)`,
//! `Frame(o)` (exactly `entry_rsp + o`), `Derived{lo, hi}` (must be derived
//! from this frame, anchored at exact offsets in `[lo, hi]`), and `MaybeFrame`
//! (tainted for escape, never relaxed on dereference — e.g. a join of a frame
//! pointer and a heap pointer).
//!
//! The frame escapes, as a whole, as soon as any frame-derived value is
//! stored to memory, moved into a non-GPR register, live in any GPR at a
//! call (except `RSP` and the `UNWIND_INFO` frame register, and pointer
//! arguments of known non-capturing CRT routines), returned, live at a tail
//! jump / syscall, or used as the address of a locked/atomic access. An
//! escaped or bailed function yields no proven PCs at all.
//!
//! A proven instruction must be a plain (non-atomic, non-string, non-branch)
//! instruction whose *every* memory access is either
//! - `PROOF_FRAME_SLOT`: an exact span inside `[min(rsp_before, rsp_after), 0)`
//!   that overlaps no callee home area, or
//! - `PROOF_FRAME_DERIVED` (opt-in, [`Config::derived`]): through a
//!   frame-derived pointer whose anchors all lie in `[frame_lo, 0)`.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register, RflagsBits,
};

/// Offsets beyond this magnitude are treated as unknown (no wraparound games).
const MAX_OFF: i64 = 1 << 30;
/// Maximum jump-table entries resolved for one bounded indirect branch.
const MAX_SWITCH_ENTRIES: u32 = 4096;
/// Maximum iterative switch-table discovery rounds per function.
const MAX_SWITCH_ROUNDS: usize = 32;
/// Safety cap on a single `.pdata` range read via `read_mem`.
const MAX_RANGE_READ_BYTES: usize = 4 * 1024 * 1024;
/// Win64 callee home (shadow) area above the call-site `RSP`.
const HOME: i64 = 0x20;
/// Maximum tracked own-frame 8-byte pointer spill / stack-arg slots in `St`.
const MAX_FRAME_SLOTS: usize = 16;
const RAX: usize = 0;
const RSP: usize = 4;
/// Volatile GPRs a Win64 callee may clobber (and return values in).
const VOLATILE: [usize; 7] = [0, 1, 2, 8, 9, 10, 11];
/// GPRs a callee may read as arguments: `rcx, rdx, r8, r9`, plus `r10/r11`
/// (syscall stubs and helper conventions).
const CALL_ARGS: [usize; 6] = [1, 2, 8, 9, 10, 11];
/// GPRs the caller observes after `ret`: `rax` and the callee-saved ones.
const RET_LIVE: [usize; 9] = [0, 3, 5, 6, 7, 12, 13, 14, 15];

/// Why a function could not be analysed (0 instructions proven).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Bail {
    /// Invalid / truncated decode, or code running off the function.
    Decode,
    /// Two decoded instructions overlap.
    Overlap,
    /// Branch out of the function with a live frame (`rsp != entry`).
    OutOfRange,
    /// Register-indirect jump (switch table) we do not resolve.
    IndirectJump,
    /// `alloca`, `and rsp, -N`, or another untracked `RSP` write.
    DynamicStack,
    /// Two paths reach one block with different `RSP`.
    StackMismatch,
    /// `ret` with `rsp != entry`.
    UnbalancedRet,
    /// More than [`Config::max_insts`] instructions.
    TooBig,
    /// Unwind info missing or malformed (can't rule out handlers).
    NoUnwind,
    /// Instruction class the analysis refuses (far control flow, TSX, ...).
    Unsupported,
}

/// Why the frame escaped (whole-frame: 0 instructions proven).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Escape {
    /// A frame-derived value written to memory.
    Store,
    /// A frame-derived value moved into a non-GPR register.
    NonGpr,
    /// A frame-derived value live in a GPR at a (non-whitelisted) call.
    Call,
    /// A frame-derived value live at `ret`.
    Return,
    /// A frame-derived value live at a tail jump.
    TailCall,
    /// Locked / atomic access to the frame.
    Atomic,
    /// A frame-derived value live at `syscall` / `int`.
    Syscall,
    /// The function has an exception/termination handler (funclets share the frame).
    Handler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Analysed; the frame never escapes.
    Private,
    Escaped(Escape),
    Bailed(Bail),
}

/// Call target as seen at a `call` site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Callee {
    /// `call rel32`.
    Direct(u64),
    /// `call [rip+disp]`: the function-pointer slot's address.
    Slot(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Also prove accesses through frame-derived pointers with unknown
    /// offsets (`PROOF_FRAME_DERIVED`; relies on pointer provenance).
    pub derived: bool,
    pub max_insts: usize,
    /// Flow-sensitive escape: an escape only drops the proofs at program
    /// points it can reach (pre-escape accesses keep theirs). Locked/atomic
    /// frame accesses and handlers still drop the whole function.
    pub temporal: bool,
    /// Callee-saved register save slots named by the unwind codes
    /// ([`FnInput::saves`]) stay `PROOF_FRAME_SLOT` after an escape: they
    /// belong to no object, so no escaped pointer can reach them without
    /// leaving its object. Needs [`Config::derived`] (pointer provenance).
    pub save_slots: bool,
}

impl Config {
    /// The pre-2026-12-12 whole-frame model (any escape drops every proof).
    pub const WHOLE_FRAME: Config = Config {
        derived: true,
        max_insts: 100_000,
        temporal: false,
        save_slots: false,
    };
}

impl Default for Config {
    fn default() -> Self {
        Config {
            derived: true,
            max_insts: 100_000,
            temporal: true,
            save_slots: true,
        }
    }
}

/// Safe memory reader callback `read(va, dst) -> bool`.
pub type MemReader<'a> = &'a dyn Fn(u64, &mut [u8]) -> bool;

/// Lazy chained-fragment resolver callback `find(va) -> Option<(frag_start, frag_end)>`.
pub type ChainResolver<'a> = &'a dyn Fn(u64) -> Option<(u64, u64)>;

/// Classification of a direct local call target VA within the same PE32+ image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalCallee {
    /// Primary `.pdata` entry (`va == begin`) with valid unwind info and no
    /// exception/termination handler.
    Pdata { begin: u64, end: u64 },
    /// Handler-free leaf function (or jump thunk) inside an executable section
    /// `[sec_start, sec_end)` with no `.pdata` entry.
    Leaf { sec_start: u64, sec_end: u64 },
}

/// Local callee resolver callback `resolve(va) -> Option<LocalCallee>`.
pub type CalleeResolver<'a> = &'a dyn Fn(u64) -> Option<LocalCallee>;

/// Chained-fragment resolver for a local callee:
/// `(callee_primary_begin_va, target_va) -> Option<(frag_start, frag_end)>`.
pub type CalleeFragResolver<'a> = &'a dyn Fn(u64, u64) -> Option<(u64, u64)>;

/// One function to analyse.
pub struct FnInput<'a> {
    /// VA of `bytes[0]`.
    pub base: u64,
    pub bytes: &'a [u8],
    /// VA ranges `[start, end)` belonging to the function (primary first).
    pub ranges: &'a [(u64, u64)],
    pub entry: u64,
    /// `UNWIND_INFO.FrameRegister`.
    pub frame_reg: Option<u8>,
    /// Prologue allocation sizes from unwind codes (validates `__chkstk`).
    pub allocs: &'a [u32],
    /// Callee-saved register save slots from the unwind codes:
    /// `(offset from entry RSP, bytes, register)` (`UWOP_PUSH_NONVOL`,
    /// `UWOP_SAVE_NONVOL*`, `UWOP_SAVE_XMM128*`; register = GPR number or
    /// `16 + n` for `xmmN`); see [`Config::save_slots`].
    pub saves: &'a [(i64, u8, u8)],
    pub handler: bool,
    pub unwind_ok: bool,
    /// Known non-capturing callee (pointer args are not escapes).
    pub nocapture: &'a dyn Fn(Callee) -> bool,
    /// Optional known frozen `<= 4`-argument Win64 callee (may capture register
    /// or shadow-space args, never reads caller stack above `[call_rsp + 0x20)`).
    pub max4_arg: Option<&'a dyn Fn(Callee) -> bool>,
    /// Read-only VA ranges `[start, end)` (e.g. `.rdata`, `.text`) where
    /// bounded jump tables may reside. Empty disables switch-table resolution.
    pub readonly: &'a [(u64, u64)],
    /// Optional memory reader for lazy on-demand analysis without a full image
    /// slice. Used when `bytes` is empty (or for reads outside `bytes`).
    pub read_mem: Option<MemReader<'a>>,
    /// Optional lazy chained-fragment resolver: given a target VA outside
    /// `ranges`, returns `Some((frag_start, frag_end))` if it belongs to a
    /// `UNW_FLAG_CHAININFO` fragment of this primary function.
    pub find_chain_frag: Option<ChainResolver<'a>>,
}

impl core::fmt::Debug for FnInput<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FnInput")
            .field("entry", &self.entry)
            .field("ranges", &self.ranges)
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnReport {
    pub status: Status,
    /// Decoded reachable instructions.
    pub insts: u32,
    /// Instructions with an `RSP`/`RBP`-based memory operand (syntactic).
    pub stack_insts: u32,
    /// Instructions the analysis tied to this frame (exact or derived), or
    /// syntactic stack instructions: the denominator for "% proven".
    pub frame_insts: u32,
    /// Proven `PROOF_FRAME_SLOT` instructions: `(pc, len)`, sorted.
    pub exact: Vec<(u64, u8)>,
    /// Proven `PROOF_FRAME_DERIVED` instructions: `(pc, len)`, sorted.
    pub derived: Vec<(u64, u8)>,
    /// Lowest `RSP` offset reached (frame size).
    pub frame_lo: i64,
}

/// Stack frame coordinate anchor: entry `RSP` (`Base`) or the aligned `RSP`
/// established by a single `and rsp, -N` (`Al`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Anc {
    Base,
    Al,
}

/// Abstract GPR value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V {
    /// Not frame-derived (heap pointer, integer, global, ...).
    Top,
    /// Known 64-bit constant (not frame-derived).
    Const(u64),
    /// Exactly `anchor + o` (must-frame).
    Frame(Anc, i64),
    /// Must be derived from this frame, anchored at exact offsets in `[lo, hi]`.
    Derived { anc: Anc, lo: i64, hi: i64 },
    /// May be frame-derived (tainted for escape), or may be non-frame /
    /// mangled (never relaxed on dereference).
    MaybeFrame,
}

impl V {
    fn tainted(self) -> bool {
        matches!(self, V::Frame(..) | V::Derived { .. } | V::MaybeFrame)
    }

    fn join(self, o: V) -> V {
        if self == o {
            return self;
        }
        match (self, o) {
            (V::Frame(a, x), V::Frame(b, y)) if a == b => V::Derived {
                anc: a,
                lo: x.min(y),
                hi: x.max(y),
            },
            (V::Frame(a, x), V::Derived { anc: b, lo, hi })
            | (V::Derived { anc: b, lo, hi }, V::Frame(a, x))
                if a == b =>
            {
                V::Derived {
                    anc: a,
                    lo: lo.min(x),
                    hi: hi.max(x),
                }
            }
            (
                V::Derived {
                    anc: a,
                    lo: a0,
                    hi: a1,
                },
                V::Derived {
                    anc: b,
                    lo: b0,
                    hi: b1,
                },
            ) if a == b => V::Derived {
                anc: a,
                lo: a0.min(b0),
                hi: a1.max(b1),
            },
            (a, b) if a.tainted() || b.tainted() => V::MaybeFrame,
            _ => V::Top,
        }
    }
}

/// Upper bound of `(a, o)` in `Anc::Base` coordinates (`A <= entry_rsp + o_and`).
fn rsp_ub_with(align: Option<(i64, u64)>, a: Anc, o: i64) -> Option<i64> {
    match a {
        Anc::Base => Some(o),
        Anc::Al => align.map(|(o_and, _)| o_and + o),
    }
}

/// Sound Base-coordinate half-open interval `[lo_min, hi_max)` containing `[lo, hi)`
/// in anchor `a`: `(Al, lo, hi)` widens to `[o_and + lo - (N - 1), o_and + hi)`.
fn base_iv_with(align: Option<(i64, u64)>, a: Anc, lo: i64, hi: i64) -> Option<(i64, i64)> {
    match a {
        Anc::Base => Some((lo, hi)),
        Anc::Al => align.map(|(o_and, n)| (o_and + lo - (n as i64 - 1), o_and + hi)),
    }
}

/// Exact same-anchor overlap, or sound Base-widened cross-anchor overlap of
/// half-open intervals `[lo1, hi1)` and `[lo2, hi2)`.
fn intervals_overlap_with(
    align: Option<(i64, u64)>,
    a1: Anc,
    lo1: i64,
    hi1: i64,
    a2: Anc,
    lo2: i64,
    hi2: i64,
) -> bool {
    if a1 == a2 {
        lo1 < hi2 && hi1 > lo2
    } else {
        match (
            base_iv_with(align, a1, lo1, hi1),
            base_iv_with(align, a2, lo2, hi2),
        ) {
            (Some((l1, h1)), Some((l2, h2))) => l1 < h2 && h1 > l2,
            _ => true,
        }
    }
}

/// True iff an 8-byte slot `(sa, eo)` is NOT proven strictly below `(ra, r)`.
fn slot_live_above_rsp_with(align: Option<(i64, u64)>, ra: Anc, r: i64, sa: Anc, eo: i64) -> bool {
    if sa == ra {
        eo + 8 > r
    } else {
        match (align, sa, ra) {
            (Some((o_and, n)), Anc::Base, Anc::Al) => eo + 8 > o_and + r - (n as i64 - 1),
            (Some((o_and, _)), Anc::Al, Anc::Base) => o_and + eo + 8 > r,
            _ => true,
        }
    }
}

fn bounded(o: i64) -> Option<i64> {
    (o.abs() <= MAX_OFF).then_some(o)
}

/// Per-GPR abstract state for sound bounded jump-table resolution.
/// Completely orthogonal to [`V`] (never affects frame-escape soundness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwVal {
    None,
    /// Upper 32 bits are known zero (written by a 32-bit GPR operation).
    ZeroHi32,
    /// Upper 32 bits equal copies of bit 31 (written by `movsxd`/`cdqe`/`movsx r64`).
    SignExt32,
    /// Provably in `0..=max` (unsigned) at `bits` (8, 16, 32, or 64).
    /// `full64` is true iff the full 64-bit GPR equals its low `bits`.
    Bound {
        max: u32,
        bits: u8,
        full64: bool,
    },
    /// 32-bit offset/RVA loaded from a read-only table of `count` entries.
    Table32 {
        table_va: u64,
        count: u32,
        signed: bool,
    },
    /// Resolved 32-bit jump target `base + Table32[0..count]` ready for `jmp reg`.
    Target32 {
        table_va: u64,
        count: u32,
        base: u64,
        signed: bool,
    },
    /// Resolved 64-bit jump target pointer loaded from a read-only table.
    Target64 {
        table_va: u64,
        count: u32,
    },
}

impl SwVal {
    fn join(self, o: SwVal) -> SwVal {
        if self == o {
            return self;
        }
        match (self, o) {
            (
                SwVal::Bound {
                    max: m1,
                    bits: b1,
                    full64: f1,
                },
                SwVal::Bound {
                    max: m2,
                    bits: b2,
                    full64: f2,
                },
            ) if b1 == b2 => SwVal::Bound {
                max: m1.max(m2),
                bits: b1,
                full64: f1 && f2,
            },
            (SwVal::Bound { full64: true, .. }, SwVal::ZeroHi32)
            | (SwVal::ZeroHi32, SwVal::Bound { full64: true, .. }) => SwVal::ZeroHi32,
            (
                SwVal::Bound {
                    max, full64: true, ..
                },
                SwVal::SignExt32,
            )
            | (
                SwVal::SignExt32,
                SwVal::Bound {
                    max, full64: true, ..
                },
            ) if max <= 0x7fff_ffff => SwVal::SignExt32,
            (
                SwVal::Table32 {
                    table_va: t1,
                    count: c1,
                    signed: s1,
                },
                SwVal::Table32 {
                    table_va: t2,
                    count: c2,
                    signed: s2,
                },
            ) if t1 == t2 && s1 == s2 => SwVal::Table32 {
                table_va: t1,
                count: c1.max(c2),
                signed: s1,
            },
            (
                SwVal::Target32 {
                    table_va: t1,
                    count: c1,
                    base: b1,
                    signed: s1,
                },
                SwVal::Target32 {
                    table_va: t2,
                    count: c2,
                    base: b2,
                    signed: s2,
                },
            ) if t1 == t2 && b1 == b2 && s1 == s2 => SwVal::Target32 {
                table_va: t1,
                count: c1.max(c2),
                base: b1,
                signed: s1,
            },
            (
                SwVal::Target64 {
                    table_va: t1,
                    count: c1,
                },
                SwVal::Target64 {
                    table_va: t2,
                    count: c2,
                },
            ) if t1 == t2 => SwVal::Target64 {
                table_va: t1,
                count: c1.max(c2),
            },
            _ => SwVal::None,
        }
    }
}

/// Last `cmp reg, imm` whose `CF`/`ZF` flags are still live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CmpFact {
    reg: u8,
    bits: u8,
    imm: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SwState {
    v: [SwVal; 16],
    cmp: Option<CmpFact>,
}

impl SwState {
    const EMPTY: Self = SwState {
        v: [SwVal::None; 16],
        cmp: None,
    };

    fn narrow_bound(&mut self, reg: usize, bits: u8, max_u64: u64, const_val: Option<u64>) {
        if max_u64 >= MAX_SWITCH_ENTRIES as u64 {
            return;
        }
        let max = max_u64 as u32;
        let prev = self.v[reg];
        let full64 = match bits {
            64 => true,
            32 => {
                // `max <= MAX_SWITCH_ENTRIES - 1 < 0x8000_0000`, so bit 31 is 0 and
                // `SignExt32` guarantees all upper 32 bits are 0 as well.
                matches!(
                    prev,
                    SwVal::ZeroHi32 | SwVal::SignExt32 | SwVal::Bound { full64: true, .. }
                ) || matches!(const_val, Some(c) if c <= u32::MAX as u64)
            }
            8 | 16 => {
                let lim = 1u32 << bits;
                matches!(prev, SwVal::Bound { max: om, full64: true, .. } if om < lim)
                    || matches!(const_val, Some(c) if c < lim as u64)
            }
            _ => false,
        };
        let (max, full64) = match prev {
            SwVal::Bound {
                max: om,
                bits: ob,
                full64: of,
            } if ob == bits => (max.min(om), full64 || of),
            SwVal::Bound {
                max: om,
                full64: true,
                ..
            } => (max.min(om), true),
            _ => (max, full64),
        };
        self.v[reg] = SwVal::Bound { max, bits, full64 };
    }

    fn apply_branch(&mut self, m: Mnemonic, taken: bool, get_const: impl Fn(usize) -> Option<u64>) {
        let Some(cf) = self.cmp else {
            return;
        };
        let reg = cf.reg as usize;
        match (m, taken) {
            (Mnemonic::Ja, false) | (Mnemonic::Jbe, true) => {
                self.narrow_bound(reg, cf.bits, cf.imm, get_const(reg));
            }
            (Mnemonic::Jae, false) | (Mnemonic::Jb, true) => {
                if cf.imm > 0 {
                    self.narrow_bound(reg, cf.bits, cf.imm - 1, get_const(reg));
                }
            }
            (Mnemonic::Je, true) | (Mnemonic::Jne, false) => {
                self.narrow_bound(reg, cf.bits, cf.imm, get_const(reg));
            }
            _ => {}
        }
    }
}

/// Dataflow state at a program point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct St {
    rsp_anc: Anc,
    rsp: i64,
    r: [V; 16],
    sw: SwState,
    /// Number of active entries in `slots` (exact 8-byte own-frame slots
    /// currently holding a frame-derived value).
    slot_len: u8,
    slot_anc: [Anc; MAX_FRAME_SLOTS],
    slots: [(i64, V); MAX_FRAME_SLOTS],
    /// A frame address may have escaped on some path to this point
    /// ([`Config::temporal`]). Once set, no slot is tracked (another thread
    /// may rewrite any reachable frame byte) and only save slots are proven.
    esc: bool,
}

impl St {
    const ENTRY: Self = St {
        rsp_anc: Anc::Base,
        rsp: 0,
        r: [V::Top; 16],
        sw: SwState::EMPTY,
        slot_len: 0,
        slot_anc: [Anc::Base; MAX_FRAME_SLOTS],
        slots: [(0, V::Top); MAX_FRAME_SLOTS],
        esc: false,
    };

    #[inline(never)]
    fn new_entry() -> Box<Self> {
        Box::new(Self::ENTRY)
    }

    #[inline(never)]
    fn clone_boxed(&self) -> Box<Self> {
        let mut b = Self::new_entry();
        b.copy_from(self);
        b
    }

    fn copy_from(&mut self, src: &Self) {
        self.rsp_anc = src.rsp_anc;
        self.rsp = src.rsp;
        self.r = src.r;
        self.sw = src.sw;
        self.esc = src.esc;
        self.slot_len = src.slot_len;
        let n = src.slot_len as usize;
        if n > 0 {
            self.slot_anc[..n].copy_from_slice(&src.slot_anc[..n]);
            self.slots[..n].copy_from_slice(&src.slots[..n]);
        }
    }

    fn get(&self, i: usize) -> V {
        if i == RSP {
            V::Frame(self.rsp_anc, self.rsp)
        } else {
            self.r[i]
        }
    }

    fn active_slots(&self) -> &[(i64, V)] {
        &self.slots[..self.slot_len as usize]
    }

    fn has_live_slots_above_rsp(&self, align: Option<(i64, u64)>) -> bool {
        let n = self.slot_len as usize;
        (0..n).any(|k| {
            slot_live_above_rsp_with(
                align,
                self.rsp_anc,
                self.rsp,
                self.slot_anc[k],
                self.slots[k].0,
            )
        })
    }

    fn has_slots_overlapping(&self, align: Option<(i64, u64)>, a: Anc, lo: i64, hi: i64) -> bool {
        let n = self.slot_len as usize;
        (0..n).any(|k| {
            let eo = self.slots[k].0;
            intervals_overlap_with(align, self.slot_anc[k], eo, eo + 8, a, lo, hi)
        })
    }

    fn put_slot(&mut self, anc: Anc, o: i64, v: V) -> Result<(), Escape> {
        let n = self.slot_len as usize;
        for k in 0..n {
            if self.slot_anc[k] == anc && self.slots[k].0 == o {
                self.slots[k].1 = v;
                return Ok(());
            }
        }
        if n >= MAX_FRAME_SLOTS {
            return Err(Escape::Store);
        }
        self.slot_anc[n] = anc;
        self.slots[n] = (o, v);
        self.slot_len = (n + 1) as u8;
        Ok(())
    }

    /// Clean store to `(a, [lo, hi))` removes completely covered same-anchor
    /// slots and degrades partially or cross-anchor overlapped slots to
    /// `V::MaybeFrame` (never removes a cross-anchor slot).
    fn clear_slots_range(&mut self, align: Option<(i64, u64)>, a: Anc, lo: i64, hi: i64) {
        let mut k = 0usize;
        let mut n = self.slot_len as usize;
        while k < n {
            let sa = self.slot_anc[k];
            let (eo, _) = self.slots[k];
            let ehi = eo + 8;
            if sa == a {
                if eo < hi && ehi > lo {
                    if eo >= lo && ehi <= hi {
                        n -= 1;
                        self.slot_anc[k] = self.slot_anc[n];
                        self.slots[k] = self.slots[n];
                        continue;
                    }
                    self.slots[k].1 = V::MaybeFrame;
                }
            } else if intervals_overlap_with(align, sa, eo, ehi, a, lo, hi) {
                self.slots[k].1 = V::MaybeFrame;
            }
            k += 1;
        }
        self.slot_len = n as u8;
    }

    /// Degrade every slot overlapping `(a, [lo, hi))` to `V::MaybeFrame` (never removes).
    fn degrade_slots_range(&mut self, align: Option<(i64, u64)>, a: Anc, lo: i64, hi: i64) {
        let n = self.slot_len as usize;
        for k in 0..n {
            let eo = self.slots[k].0;
            if intervals_overlap_with(align, self.slot_anc[k], eo, eo + 8, a, lo, hi) {
                self.slots[k].1 = V::MaybeFrame;
            }
        }
    }

    /// Degrade all tracked slots to `V::MaybeFrame` (never removes).
    fn degrade_all_slots(&mut self) {
        for slot in &mut self.slots[..self.slot_len as usize] {
            slot.1 = V::MaybeFrame;
        }
    }

    /// From here on a frame address may be known elsewhere: stop trusting
    /// frame memory (loads read `V::Top`, nothing is tracked).
    fn set_escaped(&mut self) {
        self.esc = true;
        self.slot_len = 0;
    }

    /// Abstract value loaded from a memory operand of `size` bytes at `a`.
    fn load_slots(&self, align: Option<(i64, u64)>, a: A, size: usize) -> V {
        let n = self.slot_len as usize;
        if n == 0 {
            return V::Top;
        }
        match a {
            A::NotFrame => V::Top,
            A::Exact(la, o) => {
                let sz = (size as i64).max(1);
                let hi = o.saturating_add(sz);
                if size == 8 {
                    let mut exact = None;
                    let mut overlap_other = false;
                    for k in 0..n {
                        let sa = self.slot_anc[k];
                        let (eo, ev) = self.slots[k];
                        if sa == la && eo == o {
                            exact = Some(ev);
                        } else if intervals_overlap_with(align, sa, eo, eo + 8, la, o, hi) {
                            overlap_other = true;
                        }
                    }
                    if let Some(ev) = exact
                        && !overlap_other
                    {
                        return ev;
                    }
                }
                if (0..n).any(|k| {
                    let eo = self.slots[k].0;
                    intervals_overlap_with(align, self.slot_anc[k], eo, eo + 8, la, o, hi)
                }) {
                    V::MaybeFrame
                } else {
                    V::Top
                }
            }
            A::MustDerived(..) | A::MaybeFrame => V::MaybeFrame,
        }
    }
}

/// Merge `edge` into `slot` in place; returns `Ok(true)` if `slot` changed.
fn merge_state(slot: &mut Option<Box<St>>, edge: Box<St>, temporal: bool) -> Result<bool, Halt> {
    let Some(old) = slot.as_deref_mut() else {
        *slot = Some(edge);
        return Ok(true);
    };
    if old.rsp_anc != edge.rsp_anc || old.rsp != edge.rsp {
        return Err(Halt::Bail(Bail::StackMismatch));
    }
    let mut changed = false;
    if edge.esc && !old.esc {
        old.set_escaped();
        changed = true;
    }
    for g in 0..16 {
        let j = old.r[g].join(edge.r[g]);
        if j != old.r[g] {
            old.r[g] = j;
            changed = true;
        }
    }
    let prev_cmp = old.sw.cmp;
    for g in 0..16 {
        let j = old.sw.v[g].join(edge.sw.v[g]);
        if j != old.sw.v[g] {
            old.sw.v[g] = j;
            changed = true;
        }
    }
    if prev_cmp != edge.sw.cmp && old.sw.cmp.is_some() {
        old.sw.cmp = None;
        changed = true;
    }
    if !old.esc && (old.slot_len > 0 || edge.slot_len > 0) {
        // Sound union of tracked tainted slots: a slot absent on one predecessor
        // joins with `V::Top` -> `V::MaybeFrame` (stays tainted!).
        let en = edge.slot_len as usize;
        let mut k = 0usize;
        while k < old.slot_len as usize {
            let sa = old.slot_anc[k];
            let (o, v) = old.slots[k];
            let w = (0..en)
                .find(|&j| edge.slot_anc[j] == sa && edge.slots[j].0 == o)
                .map_or(V::Top, |j| edge.slots[j].1);
            let j = v.join(w);
            if j != v {
                old.slots[k].1 = j;
                changed = true;
            }
            k += 1;
        }
        for ek in 0..en {
            let sa = edge.slot_anc[ek];
            let (o, w) = edge.slots[ek];
            let on = old.slot_len as usize;
            if !(0..on).any(|j| old.slot_anc[j] == sa && old.slots[j].0 == o) {
                let j = w.join(V::Top);
                if let Err(e) = old.put_slot(sa, o, j) {
                    if !temporal {
                        return Err(Halt::Escape(e));
                    }
                    old.set_escaped();
                    return Ok(true);
                }
                changed = true;
            }
        }
    }
    Ok(changed)
}

/// Address classification of one memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum A {
    NotFrame,
    Exact(Anc, i64),
    MustDerived(Anc, i64, i64),
    MaybeFrame,
}

fn gpr(r: Register) -> Option<usize> {
    let f = r.full_register();
    let (a, z) = (Register::RAX as u32, Register::R15 as u32);
    let v = f as u32;
    (v >= a && v <= z).then(|| (v - a) as usize)
}

fn addr(st: &St, seg: Register, base: Register, index: Register, scale: u32, disp: u64) -> A {
    if matches!(seg, Register::FS | Register::GS) || base == Register::RIP || base == Register::EIP
    {
        return A::NotFrame;
    }
    let vb = gpr(base).map_or(V::Const(0), |i| st.get(i));
    let vi = gpr(index).map_or(V::Const(0), |i| st.get(i));
    let d = disp as i64;
    match (vb, vi) {
        (V::Frame(a, o), V::Const(c)) => (c as i64)
            .checked_mul(scale as i64)
            .and_then(|x| x.checked_add(o))
            .and_then(|x| x.checked_add(d))
            .and_then(bounded)
            .map_or(A::MaybeFrame, |x| A::Exact(a, x)),
        (V::Const(c), V::Frame(a, o)) if scale == 1 => (c as i64)
            .checked_add(o)
            .and_then(|x| x.checked_add(d))
            .and_then(bounded)
            .map_or(A::MaybeFrame, |x| A::Exact(a, x)),
        (V::Frame(a, o), V::Top) => o
            .checked_add(d)
            .and_then(bounded)
            .map_or(A::MaybeFrame, |x| A::MustDerived(a, x, x)),
        (V::Top, V::Frame(a, o)) if scale == 1 => o
            .checked_add(d)
            .and_then(bounded)
            .map_or(A::MaybeFrame, |x| A::MustDerived(a, x, x)),
        (V::Derived { anc: a, lo, hi }, V::Const(_) | V::Top) => A::MustDerived(a, lo, hi),
        (V::Const(_) | V::Top, V::Derived { anc: a, lo, hi }) if scale == 1 => {
            A::MustDerived(a, lo, hi)
        }
        (b, i) if b.tainted() || i.tainted() => A::MaybeFrame,
        _ => A::NotFrame,
    }
}

/// Value of `lea`'s (64-bit) address computation.
fn lea_value(st: &St, base: Register, index: Register, scale: u32, disp: u64) -> V {
    match addr(st, Register::None, base, index, scale, disp) {
        A::Exact(a, o) => V::Frame(a, o),
        A::MustDerived(a, lo, hi) => V::Derived { anc: a, lo, hi },
        A::MaybeFrame => V::MaybeFrame,
        A::NotFrame => {
            let vb = gpr(base).map_or(V::Const(0), |i| st.get(i));
            let vi = gpr(index).map_or(V::Const(0), |i| st.get(i));
            match (vb, vi) {
                (V::Const(b), V::Const(i)) if base != Register::RIP => V::Const(
                    b.wrapping_add(i.wrapping_mul(scale as u64))
                        .wrapping_add(disp),
                ),
                _ if base == Register::RIP => V::Const(disp),
                (b, i) if b.tainted() || i.tainted() => V::MaybeFrame,
                _ => V::Top,
            }
        }
    }
}

fn is_read(a: OpAccess) -> bool {
    matches!(
        a,
        OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

fn is_write(a: OpAccess) -> bool {
    matches!(
        a,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

fn is_cond_write(a: OpAccess) -> bool {
    matches!(a, OpAccess::CondWrite | OpAccess::ReadCondWrite)
}

/// One real memory access of an instruction (from `InstructionInfo`).
#[derive(Clone, Copy)]
struct Mem {
    seg: Register,
    base: Register,
    index: Register,
    scale: u32,
    disp: u64,
    size: usize,
    access: OpAccess,
    vsib: bool,
}

/// Per-instruction callback of the classification pass: (pre, post, insn).
type Visit<'v> = Option<&'v mut dyn FnMut(&St, &St, &Ins)>;

/// Decoded instruction plus what the analysis needs from `InstructionInfo`.
struct Ins {
    i: Instruction,
    /// Real (non-`lea`) memory accesses.
    mem: Vec<Mem>,
    /// GPR reads used as data (not purely as an address), full-register index.
    data_reads: u32,
    /// Written GPRs: (index, reg size in bytes, conditional).
    writes: Vec<(usize, usize, bool)>,
    writes_rsp: bool,
    writes_non_gpr: bool,
    /// Syntactic stack access (`RSP`/`RBP` base).
    stack: bool,
}

fn explicit_reg(i: &Instruction, full: usize) -> bool {
    (0..i.op_count())
        .any(|n| i.op_kind(n) == OpKind::Register && gpr(i.op_register(n)) == Some(full))
}

fn prepare(i: Instruction, fac: &mut InstructionInfoFactory) -> Ins {
    let info = fac.info(&i);
    let mut mem = Vec::new();
    let mut addr_regs = 0u32;
    let mut stack = false;
    for m in info.used_memory() {
        if let Some(b) = gpr(m.base()) {
            addr_regs |= 1 << b;
            stack |= b == RSP || b == 5;
        }
        if let Some(x) = gpr(m.index()) {
            addr_regs |= 1 << x;
        }
        if matches!(m.access(), OpAccess::NoMemAccess | OpAccess::None) {
            continue;
        }
        mem.push(Mem {
            seg: m.segment(),
            base: m.base(),
            index: m.index(),
            scale: m.scale(),
            disp: m.displacement(),
            size: m.memory_size().size(),
            access: m.access(),
            vsib: m.vsib_size() != 0,
        });
    }
    let mut data_reads = 0u32;
    let mut writes = Vec::new();
    let mut writes_rsp = false;
    let mut writes_non_gpr = false;
    for u in info.used_registers() {
        let r = u.register();
        match gpr(r) {
            Some(g) => {
                let explicit = explicit_reg(&i, g);
                if is_read(u.access()) && (explicit || (g != RSP && addr_regs & (1 << g) == 0)) {
                    data_reads |= 1 << g;
                }
                if is_write(u.access()) {
                    if g == RSP {
                        writes_rsp = true;
                    } else {
                        writes.push((g, r.size(), is_cond_write(u.access())));
                    }
                }
            }
            None => {
                if is_write(u.access()) && r != Register::None {
                    writes_non_gpr = true;
                }
            }
        }
    }
    Ins {
        i,
        mem,
        data_reads,
        writes,
        writes_rsp,
        writes_non_gpr,
        stack,
    }
}

/// Result of one instruction's transfer.
enum Flow {
    Next,
    Stop,
    /// Resolved bounded switch jump targets (all validated inside the function).
    Switch(Vec<u64>),
}

enum Halt {
    Bail(Bail),
    Escape(Escape),
}

struct Ctx<'a, 'b> {
    inp: &'a FnInput<'b>,
    /// Optional local-callee resolver for bounded Win64 nocapture summaries.
    resolve_callee: Option<CalleeResolver<'a>>,
    /// Optional chained-fragment resolver for local `.pdata` callees.
    find_callee_frag: Option<CalleeFragResolver<'a>>,
    /// Function VA ranges `[start, end)` (starts with `inp.ranges`, plus any
    /// lazily-discovered `UNW_FLAG_CHAININFO` fragments).
    ranges: Vec<(u64, u64)>,
    /// Cached raw bytes per range when `inp.bytes` is empty and `inp.read_mem` is used.
    range_bufs: Vec<Vec<u8>>,
    /// Single `and rsp, -N` alignment fact: `(o_and, N)` (`o_and <= 0`, `N` power of 2 in `8..=4096`).
    align: Option<(i64, u64)>,
    /// Lowest `RSP` offset reached per anchor.
    lo_base: i64,
    lo_al: i64,
    /// Call-site `(anchor, RSP)` offsets (callee home areas start there).
    homes: Vec<(Anc, i64)>,
    /// Call-site `(anchor, RSP)` offsets whose shadow space `[h, h + 0x20)` received a
    /// tainted pointer spill from a proven local callee.
    tainted_homes: Vec<(Anc, i64)>,
    /// Memoized local nocapture callee summaries for this function analysis.
    ncs: BTreeMap<NcKey, Option<NoCap>>,
    /// Remaining callee summaries allowed during this function analysis.
    nc_budget: usize,
    /// [`Config::temporal`].
    temporal: bool,
    /// First escape seen (the function's `Status` under `temporal`).
    escaped: Option<Escape>,
}

impl<'a, 'b> Ctx<'a, 'b> {
    /// A frame address escapes at this instruction. Whole-frame model, or a
    /// locked/atomic frame access (evidence of sharing set up out of our
    /// sight): drop the function. Temporal: remember it and go on with the
    /// frame untrusted.
    fn escape(&mut self, st: &mut St, e: Escape) -> Result<(), Halt> {
        if !self.temporal || e == Escape::Atomic {
            return Err(Halt::Escape(e));
        }
        self.escaped.get_or_insert(e);
        st.set_escaped();
        Ok(())
    }

    fn new(
        inp: &'a FnInput<'b>,
        resolve_callee: Option<CalleeResolver<'a>>,
        find_callee_frag: Option<CalleeFragResolver<'a>>,
    ) -> Result<Self, Bail> {
        let mut ctx = Ctx {
            inp,
            resolve_callee,
            find_callee_frag,
            ranges: Vec::with_capacity(inp.ranges.len()),
            range_bufs: Vec::new(),
            align: None,
            lo_base: 0,
            lo_al: 0,
            homes: Vec::new(),
            tainted_homes: Vec::new(),
            ncs: BTreeMap::new(),
            nc_budget: NC_BUDGET,
            temporal: false,
            escaped: None,
        };
        for &(a, b) in inp.ranges {
            ctx.add_range(a, b)?;
        }
        Ok(ctx)
    }

    fn add_range(&mut self, a: u64, b: u64) -> Result<(), Bail> {
        if a >= b {
            return Ok(());
        }
        if self.ranges.iter().any(|&(x, y)| a >= x && b <= y) {
            return Ok(());
        }
        if self.inp.bytes.is_empty() {
            let Some(read) = self.inp.read_mem else {
                return Err(Bail::Decode);
            };
            let len = usize::try_from(b - a).map_err(|_| Bail::TooBig)?;
            if len > MAX_RANGE_READ_BYTES {
                return Err(Bail::TooBig);
            }
            let mut buf = vec![0u8; len];
            if !read(a, &mut buf) {
                return Err(Bail::Decode);
            }
            self.range_bufs.push(buf);
        }
        self.ranges.push((a, b));
        Ok(())
    }

    fn local(&self, va: u64) -> bool {
        self.ranges.iter().any(|&(a, b)| va >= a && va < b)
    }

    /// True if `va` is inside the function or belongs to a lazily-discovered
    /// `UNW_FLAG_CHAININFO` fragment of this primary function.
    fn ensure_local(&mut self, va: u64) -> bool {
        if self.local(va) {
            return true;
        }
        if let Some(find) = self.inp.find_chain_frag
            && let Some((a, b)) = find(va)
            && va >= a
            && va < b
            && self.add_range(a, b).is_ok()
        {
            return true;
        }
        false
    }

    /// Bytes starting at `pc` to the end of its containing function range.
    fn code_at(&self, pc: u64) -> Option<&[u8]> {
        let idx = self.ranges.iter().position(|&(a, b)| pc >= a && pc < b)?;
        let (a, b) = self.ranges[idx];
        if !self.inp.bytes.is_empty() {
            let lo = usize::try_from(pc.checked_sub(self.inp.base)?).ok()?;
            let hi = usize::try_from(b.checked_sub(self.inp.base)?).ok()?;
            self.inp.bytes.get(lo..hi.min(self.inp.bytes.len()))
        } else {
            let off = usize::try_from(pc - a).ok()?;
            self.range_bufs.get(idx)?.get(off..)
        }
    }

    /// True iff `[va, va + len)` lies wholly inside a read-only section.
    fn in_readonly(&self, va: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        self.inp.readonly.iter().any(|&(a, b)| va >= a && end <= b)
    }

    /// Read arbitrary bytes from the image (used for read-only jump tables).
    fn read_at(&self, va: u64, dst: &mut [u8]) -> bool {
        if !self.inp.bytes.is_empty() {
            let Some(off) = va
                .checked_sub(self.inp.base)
                .and_then(|o| usize::try_from(o).ok())
            else {
                return false;
            };
            let Some(end) = off.checked_add(dst.len()) else {
                return false;
            };
            let Some(src) = self.inp.bytes.get(off..end) else {
                return false;
            };
            dst.copy_from_slice(src);
            return true;
        }
        if let Some(read) = self.inp.read_mem {
            return read(va, dst);
        }
        false
    }

    /// True iff `pc` lies in a read-only section and starts with a hardware trap
    /// (`int3` or `ud2`), so straight-line fallthrough off a `.pdata` range end
    /// cannot continue executing.
    fn is_ro_trap_at(&self, pc: u64) -> bool {
        let mut b = [0u8; 2];
        if self.in_readonly(pc, 1) && self.read_at(pc, &mut b[..1]) && b[0] == 0xcc {
            return true;
        }
        self.in_readonly(pc, 2) && self.read_at(pc, &mut b) && b == [0x0f, 0x0b]
    }

    fn note_rsp(&mut self, a: Anc, o: i64) {
        match a {
            Anc::Base => self.lo_base = self.lo_base.min(o),
            Anc::Al => self.lo_al = self.lo_al.min(o),
        }
    }

    fn frame_lo(&self, a: Anc) -> i64 {
        match a {
            Anc::Al => self.lo_al,
            Anc::Base => {
                let al = self
                    .align
                    .map_or(i64::MAX, |(o_and, n)| o_and + self.lo_al - (n as i64 - 1));
                self.lo_base.min(al)
            }
        }
    }

    fn frame_reg_ok(&self, st: &St, g: usize) -> bool {
        self.inp.frame_reg == Some(g as u8) && matches!(st.r[g], V::Frame(..))
    }

    /// Any frame-derived GPR other than `RSP` (and the frame register if `fr`).
    fn any_tainted(&self, st: &St, fr: bool) -> bool {
        (0..16).any(|g| g != RSP && st.r[g].tainted() && !(fr && self.frame_reg_ok(st, g)))
    }
}

/// Extract `(table_va, count)` for a bounded indexed read-only memory operand
/// `[base + idx*scale + disp]` with `scale == want_scale`.
fn indexed_ro_table_sw(
    ctx: &Ctx<'_, '_>,
    sw: &SwState,
    pre_const: &dyn Fn(usize) -> Option<u64>,
    i: &Instruction,
    want_scale: u32,
    entry_size: u64,
) -> Option<(u64, u32)> {
    if matches!(i.memory_segment(), Register::FS | Register::GS)
        || i.is_ip_rel_memory_operand()
        || i.memory_index_scale() != want_scale
    {
        return None;
    }
    let breg = i.memory_base();
    let xreg = i.memory_index();
    let disp = i.memory_displacement64();
    let resolve = |base_r: Register, idx_r: Register| -> Option<(u64, u32)> {
        let base_va = if base_r == Register::None {
            0u64
        } else {
            pre_const(gpr(base_r)?)?
        };
        let SwVal::Bound {
            max, full64: true, ..
        } = sw.v[gpr(idx_r)?]
        else {
            return None;
        };
        let count = max.checked_add(1)?;
        if count == 0 || count > MAX_SWITCH_ENTRIES {
            return None;
        }
        let table_va = base_va.wrapping_add(disp);
        let bytes = (count as u64).checked_mul(entry_size)?;
        ctx.in_readonly(table_va, bytes)
            .then_some((table_va, count))
    };
    if let Some(hit) = resolve(breg, xreg) {
        return Some(hit);
    }
    // For scale == 1 (byte index table), base and index are commutative.
    if want_scale == 1 && breg != Register::None && xreg != Register::None {
        return resolve(xreg, breg);
    }
    None
}

/// Resolve a 2-level MSVC byte-index table `movzx dst, byte ptr [base + idx + disp]`:
/// reads all `count` bytes from read-only memory and returns `max(table[0..count])`.
fn match_byte_index_table_sw(
    ctx: &Ctx<'_, '_>,
    sw: &SwState,
    pre_const: &dyn Fn(usize) -> Option<u64>,
    i: &Instruction,
) -> Option<u8> {
    let (table_va, count) = indexed_ro_table_sw(ctx, sw, pre_const, i, 1, 1)?;
    let mut buf = vec![0u8; count as usize];
    if !ctx.read_at(table_va, &mut buf) {
        return None;
    }
    buf.into_iter().max()
}

/// Resolve a bounded switch-table indirect jump (`jmp reg` or `jmp [base + idx*8 + disp]`)
/// with caller-provided target validation `accept(target_va) -> bool` and entry cap `max_entries`.
fn resolve_switch_sw(
    ctx: &mut Ctx<'_, '_>,
    sw: &SwState,
    pre_const: &dyn Fn(usize) -> Option<u64>,
    i: &Instruction,
    max_entries: u32,
    mut accept: impl FnMut(&mut Ctx<'_, '_>, u64) -> bool,
) -> Option<Vec<u64>> {
    match i.op0_kind() {
        OpKind::Register => {
            let g = gpr(i.op0_register())?;
            match sw.v[g] {
                SwVal::Target32 {
                    table_va,
                    count,
                    base,
                    signed,
                } => {
                    if count == 0 || count > max_entries {
                        return None;
                    }
                    let byte_len = (count as usize).checked_mul(4)?;
                    if !ctx.in_readonly(table_va, byte_len as u64) {
                        return None;
                    }
                    let mut buf = vec![0u8; byte_len];
                    if !ctx.read_at(table_va, &mut buf) {
                        return None;
                    }
                    let mut targets = Vec::with_capacity(count as usize);
                    for &chunk in buf.as_chunks::<4>().0 {
                        let e = u32::from_le_bytes(chunk);
                        let off = if signed {
                            (e as i32) as i64 as u64
                        } else {
                            e as u64
                        };
                        let t = base.wrapping_add(off);
                        if !accept(ctx, t) {
                            return None;
                        }
                        targets.push(t);
                    }
                    targets.sort_unstable();
                    targets.dedup();
                    Some(targets)
                }
                SwVal::Target64 { table_va, count } => {
                    read_targets64(ctx, table_va, count, max_entries, accept)
                }
                _ => None,
            }
        }
        OpKind::Memory => {
            let (table_va, count) = indexed_ro_table_sw(ctx, sw, pre_const, i, 8, 8)?;
            read_targets64(ctx, table_va, count, max_entries, accept)
        }
        _ => None,
    }
}

fn read_targets64(
    ctx: &mut Ctx<'_, '_>,
    table_va: u64,
    count: u32,
    max_entries: u32,
    mut accept: impl FnMut(&mut Ctx<'_, '_>, u64) -> bool,
) -> Option<Vec<u64>> {
    if count == 0 || count > max_entries {
        return None;
    }
    let byte_len = (count as usize).checked_mul(8)?;
    if !ctx.in_readonly(table_va, byte_len as u64) {
        return None;
    }
    let mut buf = vec![0u8; byte_len];
    if !ctx.read_at(table_va, &mut buf) {
        return None;
    }
    let mut targets = Vec::with_capacity(count as usize);
    for &chunk in buf.as_chunks::<8>().0 {
        let t = u64::from_le_bytes(chunk);
        if !accept(ctx, t) {
            return None;
        }
        targets.push(t);
    }
    targets.sort_unstable();
    targets.dedup();
    Some(targets)
}

fn resolve_switch(ctx: &mut Ctx<'_, '_>, pre: &St, i: &Instruction) -> Option<Vec<u64>> {
    let pre_const = |g: usize| match pre.r[g] {
        V::Const(c) => Some(c),
        _ => None,
    };
    resolve_switch_sw(ctx, &pre.sw, &pre_const, i, MAX_SWITCH_ENTRIES, |c, t| {
        c.ensure_local(t)
    })
}

/// Update `sw` (orthogonal switch-table abstract state) in place for a
/// non-control-flow instruction given pre-instruction constants `pre_const`.
fn update_sw_core(
    ctx: &Ctx<'_, '_>,
    sw: &mut SwState,
    pre_const: &dyn Fn(usize) -> Option<u64>,
    x: &Ins,
) {
    let i = &x.i;
    let m = i.mnemonic();

    // 1. Update live `cmp reg, imm` fact.
    if m == Mnemonic::Cmp {
        if let (Some(reg), Some(k)) = (reg_op(i, 0), imm(i, 1)) {
            let bits = (i.op0_register().size() * 8) as u8;
            let uimm = match bits {
                8 => k as u8 as u64,
                16 => k as u16 as u64,
                32 => k as u32 as u64,
                64 => k as u64,
                _ => u64::MAX,
            };
            sw.cmp = (bits != 0).then_some(CmpFact {
                reg: reg as u8,
                bits,
                imm: uimm,
            });
        } else {
            sw.cmp = None;
        }
        return;
    }
    if i.rflags_modified() & (RflagsBits::CF | RflagsBits::ZF) != 0 {
        sw.cmp = None;
    }

    // 2. Update written GPRs in `sw.v`.
    let dst = reg_op(i, 0);
    let dsz = if i.op_count() > 0 && i.op0_kind() == OpKind::Register {
        i.op0_register().size()
    } else {
        0
    };
    let mut handled_dst: Option<usize> = None;
    match (m, dst) {
        (Mnemonic::Cdqe, _) => {
            sw.v[RAX] = match sw.v[RAX] {
                SwVal::Bound {
                    max, bits, full64, ..
                } if (bits >= 32 || full64) && max <= 0x7fff_ffff => SwVal::Bound {
                    max,
                    bits: 64,
                    full64: true,
                },
                _ => SwVal::SignExt32,
            };
            handled_dst = Some(RAX);
        }
        (Mnemonic::Mov, Some(d)) if d != RSP => {
            let sv = if let Some(s) = reg_op(i, 1) {
                match dsz {
                    8 => sw.v[s],
                    4 => match sw.v[s] {
                        SwVal::Bound {
                            max, bits, full64, ..
                        } if bits >= 32 || full64 => SwVal::Bound {
                            max,
                            bits: 64,
                            full64: true,
                        },
                        _ => SwVal::ZeroHi32,
                    },
                    _ => SwVal::None,
                }
            } else if i.op1_kind() == OpKind::Memory {
                if dsz == 4 {
                    match indexed_ro_table_sw(ctx, sw, pre_const, i, 4, 4) {
                        Some((table_va, count)) => SwVal::Table32 {
                            table_va,
                            count,
                            signed: false,
                        },
                        None => SwVal::ZeroHi32,
                    }
                } else if dsz == 8 {
                    match indexed_ro_table_sw(ctx, sw, pre_const, i, 8, 8) {
                        Some((table_va, count)) => SwVal::Target64 { table_va, count },
                        None => SwVal::None,
                    }
                } else {
                    SwVal::None
                }
            } else if dsz == 4 {
                SwVal::ZeroHi32
            } else {
                SwVal::None
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::Movsxd, Some(d)) if d != RSP && dsz == 8 => {
            let sv = if let Some(s) = reg_op(i, 1) {
                match sw.v[s] {
                    SwVal::Bound {
                        max, bits, full64, ..
                    } if (bits >= 32 || full64) && max <= 0x7fff_ffff => SwVal::Bound {
                        max,
                        bits: 64,
                        full64: true,
                    },
                    _ => SwVal::SignExt32,
                }
            } else if i.op1_kind() == OpKind::Memory {
                match indexed_ro_table_sw(ctx, sw, pre_const, i, 4, 4) {
                    Some((table_va, count)) => SwVal::Table32 {
                        table_va,
                        count,
                        signed: true,
                    },
                    None => SwVal::SignExt32,
                }
            } else {
                SwVal::SignExt32
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::Movsx, Some(d)) if d != RSP && dsz >= 4 => {
            let sv = if let Some(s) = reg_op(i, 1) {
                let sbits = (i.op1_register().size() * 8) as u8;
                match sw.v[s] {
                    SwVal::Bound {
                        max, bits, full64, ..
                    } if sbits < 32 && (bits == sbits || full64) && max < (1u32 << (sbits - 1)) => {
                        SwVal::Bound {
                            max,
                            bits: 64,
                            full64: true,
                        }
                    }
                    _ if dsz == 8 => SwVal::SignExt32,
                    _ if dsz == 4 => SwVal::ZeroHi32,
                    _ => SwVal::None,
                }
            } else if dsz == 8 {
                SwVal::SignExt32
            } else if dsz == 4 {
                SwVal::ZeroHi32
            } else {
                SwVal::None
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::Movzx, Some(d)) if d != RSP && dsz >= 4 => {
            let sv = if let Some(s) = reg_op(i, 1) {
                let sbits = (i.op1_register().size() * 8) as u8;
                match sw.v[s] {
                    SwVal::Bound {
                        max, bits, full64, ..
                    } if sbits < 32 && (bits == sbits || full64) => SwVal::Bound {
                        max: max.min((1u32 << sbits) - 1),
                        bits: 64,
                        full64: true,
                    },
                    _ => SwVal::ZeroHi32,
                }
            } else if i.op1_kind() == OpKind::Memory && i.memory_size().size() == 1 {
                match match_byte_index_table_sw(ctx, sw, pre_const, i) {
                    Some(max_byte) => SwVal::Bound {
                        max: max_byte as u32,
                        bits: 64,
                        full64: true,
                    },
                    None => SwVal::ZeroHi32,
                }
            } else {
                SwVal::ZeroHi32
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::And, Some(d)) if d != RSP && dsz >= 4 => {
            let sv = if let Some(k) = imm(i, 1) {
                let mask = if dsz == 4 { k as u32 as u64 } else { k as u64 };
                if mask < MAX_SWITCH_ENTRIES as u64 {
                    SwVal::Bound {
                        max: mask as u32,
                        bits: 64,
                        full64: true,
                    }
                } else if dsz == 4 {
                    SwVal::ZeroHi32
                } else {
                    SwVal::None
                }
            } else if dsz == 4 {
                SwVal::ZeroHi32
            } else {
                SwVal::None
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::Add, Some(d)) if d != RSP && dsz == 8 => {
            let sv = if let Some(s) = reg_op(i, 1) {
                match (sw.v[d], pre_const(s), pre_const(d), sw.v[s]) {
                    (
                        SwVal::Table32 {
                            table_va,
                            count,
                            signed,
                        },
                        Some(base),
                        _,
                        _,
                    )
                    | (
                        _,
                        _,
                        Some(base),
                        SwVal::Table32 {
                            table_va,
                            count,
                            signed,
                        },
                    ) => SwVal::Target32 {
                        table_va,
                        count,
                        base,
                        signed,
                    },
                    _ => SwVal::None,
                }
            } else {
                SwVal::None
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::Lea, Some(d)) if d != RSP && dsz == 8 => {
            let bg = gpr(i.memory_base());
            let xg = gpr(i.memory_index());
            let sc = i.memory_index_scale();
            let disp = i.memory_displacement64();
            let sv = match (bg, xg, sc) {
                (Some(b), Some(idx), 1) => match (sw.v[b], pre_const(idx), pre_const(b), sw.v[idx])
                {
                    (
                        SwVal::Table32 {
                            table_va,
                            count,
                            signed,
                        },
                        Some(base),
                        _,
                        _,
                    )
                    | (
                        _,
                        _,
                        Some(base),
                        SwVal::Table32 {
                            table_va,
                            count,
                            signed,
                        },
                    ) => SwVal::Target32 {
                        table_va,
                        count,
                        base: base.wrapping_add(disp),
                        signed,
                    },
                    _ => SwVal::None,
                },
                (Some(b), None, _) if disp == 0 => sw.v[b],
                _ => SwVal::None,
            };
            sw.v[d] = sv;
            handled_dst = Some(d);
        }
        (Mnemonic::Xchg, Some(d)) if d != RSP && dsz == 8 && reg_op(i, 1).is_some() => {
            if let Some(s) = reg_op(i, 1)
                && s != RSP
            {
                sw.v.swap(d, s);
                if sw.cmp.is_some_and(|c| c.reg == d as u8 || c.reg == s as u8) {
                    sw.cmp = None;
                }
                return;
            }
        }
        _ => {}
    }

    for &(g, sz, cond) in &x.writes {
        if sw.cmp.is_some_and(|c| c.reg == g as u8) {
            sw.cmp = None;
        }
        if handled_dst == Some(g) {
            continue;
        }
        let eff_sz = if dst == Some(g) && dsz != 0 { dsz } else { sz };
        sw.v[g] = if eff_sz == 4 && !cond {
            SwVal::ZeroHi32
        } else {
            SwVal::None
        };
    }
}

/// Update `st.sw` (orthogonal switch-table abstract state) for a non-control-flow
/// instruction given pre-state `pre`.
fn update_sw(ctx: &Ctx<'_, '_>, pre: &St, st: &mut St, x: &Ins) {
    let pre_const = |g: usize| match pre.r[g] {
        V::Const(c) => Some(c),
        _ => None,
    };
    update_sw_core(ctx, &mut st.sw, &pre_const, x);
}

fn tainted_in(st: &St, regs: &[usize]) -> bool {
    regs.iter().any(|&g| st.r[g].tainted())
}

/// Set a GPR honouring x86 partial-write semantics.
fn set(st: &mut St, g: usize, size: usize, v: V, cond: bool) {
    let old = st.r[g];
    let new = match size {
        8 => v,
        4 => match v {
            V::Const(c) => V::Const(c & 0xffff_ffff),
            V::Top => V::Top,
            _ => V::MaybeFrame,
        },
        _ => {
            // 8/16-bit writes keep the old upper bits.
            if old.tainted() || v.tainted() {
                V::MaybeFrame
            } else {
                V::Top
            }
        }
    };
    st.r[g] = if cond { old.join(new) } else { new };
}

fn imm(i: &Instruction, n: u32) -> Option<i64> {
    match i.op_kind(n) {
        OpKind::Immediate8
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => Some(i.immediate(n) as i64),
        _ => None,
    }
}

fn reg_op(i: &Instruction, n: u32) -> Option<usize> {
    (i.op_kind(n) == OpKind::Register)
        .then(|| gpr(i.op_register(n)))
        .flatten()
}

/// Transfer one instruction. `next` is the following decoded instruction
/// (for the `__chkstk` pattern).
#[inline(never)]
fn step(
    ctx: &mut Ctx<'_, '_>,
    pre: &St,
    st: &mut St,
    x: &Ins,
    next: Option<&Ins>,
) -> Result<Flow, Halt> {
    let i = &x.i;
    let is_str = i.is_string_instruction();
    let mem_loaded = if st.slot_len > 0 {
        let mut acc: Option<V> = None;
        for mm in &x.mem {
            if is_read(mm.access) {
                let a = addr(st, mm.seg, mm.base, mm.index, mm.scale, mm.disp);
                let v = if is_str || mm.vsib || mm.size == 0 {
                    if a == A::NotFrame {
                        V::Top
                    } else {
                        V::MaybeFrame
                    }
                } else {
                    st.load_slots(ctx.align, a, mm.size)
                };
                acc = Some(match acc {
                    None => v,
                    Some(prev) => prev.join(v),
                });
            }
        }
        acc.unwrap_or(V::Top)
    } else {
        V::Top
    };
    let taint_reg = (0..16).any(|g| x.data_reads & (1 << g) != 0 && st.get(g).tainted());
    let taint_in = taint_reg || mem_loaded.tainted();
    let mem_write = x.mem.iter().any(|m| is_write(m.access));

    // Escapes of frame-derived values (allow exact 8-byte `mov [own_frame], reg64`
    // spills and 5th+ stack args into `st.slots`, strictly within `[st.rsp, 0)`).
    if taint_in && mem_write && !st.esc {
        if !mem_loaded.tainted()
            && !is_str
            && !i.has_lock_prefix()
            && i.mnemonic() == Mnemonic::Mov
            && x.mem.len() == 1
            && is_write(x.mem[0].access)
            && !is_read(x.mem[0].access)
            && x.mem[0].size == 8
            && !x.mem[0].vsib
            && let Some(src_g) = reg_op(i, 1)
            && i.op1_register().size() == 8
        {
            let mm = &x.mem[0];
            if let A::Exact(a, o) = addr(st, mm.seg, mm.base, mm.index, mm.scale, mm.disp) {
                let in_own = if a == st.rsp_anc {
                    o >= st.rsp && o + 8 <= 0
                } else {
                    match (
                        rsp_ub_with(ctx.align, st.rsp_anc, st.rsp),
                        base_iv_with(ctx.align, a, o, o + 8),
                    ) {
                        (Some(ub), Some((bl, bh))) => bl >= ub && bh <= 0,
                        _ => false,
                    }
                };
                if in_own {
                    let v = st.get(src_g);
                    st.clear_slots_range(ctx.align, a, o, o + 8);
                    if let Err(e) = st.put_slot(a, o, v) {
                        ctx.escape(st, e)?;
                    }
                    return Ok(Flow::Next);
                }
            }
        }
        ctx.escape(st, Escape::Store)?;
    }
    if taint_in && x.writes_non_gpr && !st.esc {
        ctx.escape(st, Escape::NonGpr)?;
    }
    let atomic = i.has_lock_prefix()
        || matches!(
            i.mnemonic(),
            Mnemonic::Xchg
                | Mnemonic::Cmpxchg
                | Mnemonic::Cmpxchg8b
                | Mnemonic::Cmpxchg16b
                | Mnemonic::Xadd
        ) && !x.mem.is_empty();
    // `lock or [rsp+k], 0` is MSVC's `MemoryBarrier()` idiom: a fence that
    // changes no value and publishes no address (and is never relaxed).
    let fence_idiom = i.has_lock_prefix()
        && matches!(i.mnemonic(), Mnemonic::Or | Mnemonic::Add)
        && imm(i, 1) == Some(0)
        && x.mem.len() == 1
        && matches!(
            addr(
                st,
                x.mem[0].seg,
                x.mem[0].base,
                x.mem[0].index,
                x.mem[0].scale,
                x.mem[0].disp
            ),
            A::Exact(..)
        );
    if atomic
        && !fence_idiom
        && x.mem
            .iter()
            .any(|m| addr(st, m.seg, m.base, m.index, m.scale, m.disp) != A::NotFrame)
    {
        return Err(Halt::Escape(Escape::Atomic));
    }

    // Clean memory writes update/clear tracked own-frame slots (`push` is handled below).
    if mem_write
        && !taint_in
        && st.slot_len > 0
        && !matches!(
            i.mnemonic(),
            Mnemonic::Push | Mnemonic::Pushfq | Mnemonic::Pushf
        )
    {
        for mm in &x.mem {
            if !is_write(mm.access) {
                continue;
            }
            let a = addr(st, mm.seg, mm.base, mm.index, mm.scale, mm.disp);
            if is_str || mm.vsib || mm.size == 0 {
                if a != A::NotFrame {
                    st.degrade_all_slots();
                }
            } else {
                match a {
                    A::Exact(anc, o) => {
                        let hi = o.saturating_add(mm.size as i64);
                        if is_cond_write(mm.access) {
                            st.degrade_slots_range(ctx.align, anc, o, hi);
                        } else {
                            st.clear_slots_range(ctx.align, anc, o, hi);
                        }
                    }
                    A::MustDerived(..) | A::MaybeFrame => st.degrade_all_slots(),
                    A::NotFrame => {}
                }
            }
        }
    }

    if matches!(i.mnemonic(), Mnemonic::Syscall | Mnemonic::Sysenter) {
        if !st.esc && (ctx.any_tainted(st, true) || st.slot_len > 0) {
            ctx.escape(st, Escape::Syscall)?;
        }
        st.sw.cmp = None;
        for g in [RAX, 1, 11] {
            st.r[g] = V::Top;
            st.sw.v[g] = SwVal::None;
        }
        return Ok(Flow::Next);
    }
    match i.flow_control() {
        FlowControl::Call | FlowControl::IndirectCall => {
            if i.mnemonic() != Mnemonic::Call {
                return Err(Halt::Bail(Bail::Unsupported));
            }
            let callee = match i.op0_kind() {
                OpKind::NearBranch64 => Some(Callee::Direct(i.near_branch_target())),
                OpKind::Memory if i.is_ip_rel_memory_operand() => {
                    Some(Callee::Slot(i.ip_rel_memory_address()))
                }
                _ => None,
            };
            let known = callee.is_some_and(|c| (ctx.inp.nocapture)(c));
            let max4 = !known && callee.is_some_and(|c| ctx.inp.max4_arg.is_some_and(|f| f(c)));
            let shadow_tainted =
                st.has_slots_overlapping(ctx.align, st.rsp_anc, st.rsp, st.rsp + HOME);
            let live_slots = st.has_live_slots_above_rsp(ctx.align);
            let args_tainted = if known {
                let reg_tainted = [1usize, 2, 8, 9].iter().any(|&g| st.r[g].tainted());
                // A known CRT routine copying from a frame with stored frame pointers
                // (`st.slot_len > 0`) could copy those pointers out to global/heap memory.
                if reg_tainted && st.slot_len > 0 {
                    ctx.escape(st, Escape::Call)?;
                }
                if st.slot_len > 0 {
                    st.degrade_slots_range(ctx.align, st.rsp_anc, st.rsp, st.rsp + HOME);
                }
                reg_tainted
            } else if max4 && !tainted_in(st, &CALL_ARGS) && !shadow_tainted {
                // Frozen <=4-arg Win64 API with clean arg registers and clean shadow
                // space `[st.rsp, st.rsp + 0x20)`: callee never reads above shadow
                // space, so spilled frame pointers `>= st.rsp + 0x20` survive.
                if st.slot_len > 0 {
                    st.degrade_slots_range(ctx.align, st.rsp_anc, st.rsp, st.rsp + HOME);
                }
                false
            } else {
                if tainted_in(st, &CALL_ARGS) || live_slots {
                    if !st.esc
                        && let Some(Callee::Direct(target)) = callee
                        && let Some(ns) = ctx.local_nocap(st, target)
                    {
                        if ns.touched_home || ns.tainted_home {
                            ctx.homes.push((st.rsp_anc, st.rsp));
                        }
                        if ns.tainted_home {
                            ctx.tainted_homes.push((st.rsp_anc, st.rsp));
                        }
                        if st.slot_len > 0 {
                            st.degrade_all_slots();
                        }
                        st.sw.cmp = None;
                        for g in 0..16 {
                            if g == RSP {
                                continue;
                            }
                            match ns.exit[g] {
                                Exit::Top => {
                                    st.r[g] = V::Top;
                                    st.sw.v[g] = SwVal::None;
                                }
                                Exit::In(h) if (h as usize) != RSP => {
                                    let h = h as usize;
                                    st.r[g] = pre.r[h];
                                    if h != g {
                                        st.sw.v[g] = SwVal::None;
                                    }
                                }
                                _ => {
                                    st.r[g] = V::MaybeFrame;
                                    st.sw.v[g] = SwVal::None;
                                }
                            }
                        }
                        return Ok(Flow::Next);
                    }
                    if !st.esc {
                        ctx.escape(st, Escape::Call)?;
                    }
                    true
                } else {
                    false
                }
            };
            if !known {
                ctx.homes.push((st.rsp_anc, st.rsp));
            }
            // `mov eax, K; call __chkstk; sub rsp, rax` keeps rax iff the
            // unwind codes declare exactly that allocation.
            let before_rax = st.r[RAX];
            let keep_rax = match (st.r[RAX], next) {
                (V::Const(k), Some(n)) => {
                    n.i.mnemonic() == Mnemonic::Sub
                        && n.i.op0_kind() == OpKind::Register
                        && n.i.op0_register() == Register::RSP
                        && reg_op(&n.i, 1) == Some(RAX)
                        && ctx.inp.allocs.iter().any(|&a| a as u64 == k)
                }
                _ => false,
            };
            // Win64: volatile GPRs are undefined after a call; only rax
            // carries a result (tainted if a known callee got a frame pointer).
            st.sw.cmp = None;
            for g in VOLATILE {
                st.r[g] = V::Top;
                st.sw.v[g] = SwVal::None;
            }
            if !keep_rax {
                st.r[RAX] = if args_tainted { V::MaybeFrame } else { V::Top };
            } else {
                st.r[RAX] = before_rax;
            }
            return Ok(Flow::Next);
        }
        FlowControl::Return => {
            if i.mnemonic() != Mnemonic::Ret {
                return Err(Halt::Bail(Bail::Unsupported));
            }
            if !st.esc && tainted_in(st, &RET_LIVE) {
                ctx.escape(st, Escape::Return)?;
            }
            if st.rsp_anc != Anc::Base || st.rsp != 0 {
                return Err(Halt::Bail(Bail::UnbalancedRet));
            }
            return Ok(Flow::Stop);
        }
        FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
            let t = i.near_branch_target();
            if !ctx.local(t) {
                if !st.esc && ctx.any_tainted(st, false) {
                    ctx.escape(st, Escape::TailCall)?;
                }
                if st.rsp_anc != Anc::Base || st.rsp != 0 {
                    return Err(Halt::Bail(Bail::OutOfRange));
                }
            }
            if i.flow_control() == FlowControl::ConditionalBranch
                && x.writes.iter().any(|w| w.0 == 1)
            {
                // loop / jrcxz family: rcx changes.
                let v = if st.r[1].tainted() {
                    V::MaybeFrame
                } else {
                    V::Top
                };
                set(st, 1, 8, v, false);
                st.sw.v[1] = SwVal::None;
                if st.sw.cmp.is_some_and(|c| c.reg == 1) {
                    st.sw.cmp = None;
                }
            }
            return Ok(Flow::Next);
        }
        FlowControl::IndirectBranch => {
            if i.op0_kind() == OpKind::Memory && i.is_ip_rel_memory_operand() {
                if !st.esc && ctx.any_tainted(st, false) {
                    ctx.escape(st, Escape::TailCall)?;
                }
                if st.rsp_anc != Anc::Base || st.rsp != 0 {
                    return Err(Halt::Bail(Bail::OutOfRange));
                }
                return Ok(Flow::Stop);
            }
            if let Some(targets) = resolve_switch(ctx, pre, i) {
                return Ok(Flow::Switch(targets));
            }
            return Err(Halt::Bail(Bail::IndirectJump));
        }
        FlowControl::Interrupt => {
            return match i.mnemonic() {
                Mnemonic::Int3 | Mnemonic::Int1 => Ok(Flow::Stop),
                Mnemonic::Int if i.immediate8() == 0x29 => Ok(Flow::Stop),
                _ => {
                    if !st.esc && (ctx.any_tainted(st, true) || st.slot_len > 0) {
                        ctx.escape(st, Escape::Syscall)?;
                    }
                    Ok(Flow::Next)
                }
            };
        }
        FlowControl::Exception => {
            return match i.mnemonic() {
                Mnemonic::Ud2 | Mnemonic::Ud0 | Mnemonic::Ud1 => Ok(Flow::Stop),
                _ => Err(Halt::Bail(Bail::Unsupported)),
            };
        }
        FlowControl::XbeginXabortXend => return Err(Halt::Bail(Bail::Unsupported)),
        FlowControl::Next => {}
    }
    if matches!(i.mnemonic(), Mnemonic::Hlt) {
        return Ok(Flow::Stop);
    }

    // RSP writes.
    if x.writes_rsp {
        let m = i.mnemonic();
        let new: Option<(Anc, i64)> = match m {
            Mnemonic::Push | Mnemonic::Pushfq | Mnemonic::Pushf => {
                let sz = x
                    .mem
                    .iter()
                    .find(|m| gpr(m.base) == Some(RSP) && is_write(m.access))
                    .map_or(8, |m| m.size as i64);
                Some((st.rsp_anc, st.rsp - sz))
            }
            Mnemonic::Pop | Mnemonic::Popfq | Mnemonic::Popf => {
                if reg_op(i, 0) == Some(RSP) {
                    None
                } else {
                    let sz = x
                        .mem
                        .iter()
                        .find(|m| gpr(m.base) == Some(RSP) && is_read(m.access))
                        .map_or(8, |m| m.size as i64);
                    Some((st.rsp_anc, st.rsp + sz))
                }
            }
            Mnemonic::Add | Mnemonic::Sub
                if reg_op(i, 0) == Some(RSP) && i.op0_register() == Register::RSP =>
            {
                let d = match imm(i, 1) {
                    Some(k) => Some(k),
                    None => match reg_op(i, 1).map(|g| st.get(g)) {
                        Some(V::Const(c)) if (c as i64).abs() <= MAX_OFF => Some(c as i64),
                        _ => None,
                    },
                };
                d.map(|d| {
                    (
                        st.rsp_anc,
                        if m == Mnemonic::Add {
                            st.rsp + d
                        } else {
                            st.rsp - d
                        },
                    )
                })
            }
            Mnemonic::And if reg_op(i, 0) == Some(RSP) && i.op0_register() == Register::RSP => {
                let k = imm(i, 1).unwrap_or(0);
                let n = k.unsigned_abs();
                if k < 0 && n.is_power_of_two() && (8..=4096).contains(&n) {
                    match (st.rsp_anc, st.rsp) {
                        (Anc::Base, o) if o <= 0 => {
                            match ctx.align {
                                None => ctx.align = Some((o, n)),
                                Some(f) if f == (o, n) => {}
                                Some(_) => return Err(Halt::Bail(Bail::DynamicStack)),
                            }
                            Some((Anc::Al, 0))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }
            Mnemonic::Lea if i.op0_register() == Register::RSP => {
                match lea_value(
                    st,
                    i.memory_base(),
                    i.memory_index(),
                    i.memory_index_scale(),
                    i.memory_displacement64(),
                ) {
                    V::Frame(a, o) => Some((a, o)),
                    _ => None,
                }
            }
            Mnemonic::Mov if i.op0_register() == Register::RSP => {
                match reg_op(i, 1).map(|g| st.get(g)) {
                    Some(V::Frame(a, o)) => Some((a, o)),
                    _ => None,
                }
            }
            Mnemonic::Leave => match st.r[5] {
                V::Frame(a, o) => {
                    st.r[5] = st.load_slots(ctx.align, A::Exact(a, o), 8);
                    Some((a, o + 8))
                }
                _ => None,
            },
            _ => None,
        };
        let (old_anc, old_rsp) = (st.rsp_anc, st.rsp);
        match new.and_then(|(a, o)| bounded(o).map(|o| (a, o))) {
            Some((a, n)) => {
                st.rsp_anc = a;
                st.rsp = n;
            }
            None => return Err(Halt::Bail(Bail::DynamicStack)),
        }
        if i.rflags_modified() & (RflagsBits::CF | RflagsBits::ZF) != 0 {
            st.sw.cmp = None;
        }
        if matches!(m, Mnemonic::Leave) {
            st.sw.v[5] = SwVal::None;
            if st.sw.cmp.is_some_and(|c| c.reg == 5) {
                st.sw.cmp = None;
            }
            return Ok(Flow::Next);
        }
        if matches!(m, Mnemonic::Push | Mnemonic::Pushfq | Mnemonic::Pushf) {
            if st.slot_len > 0 && st.rsp < old_rsp {
                st.clear_slots_range(ctx.align, st.rsp_anc, st.rsp, old_rsp);
            }
            return Ok(Flow::Next);
        }
        if matches!(m, Mnemonic::Pop | Mnemonic::Popfq | Mnemonic::Popf) {
            let pop_sz = (st.rsp - old_rsp).max(1) as usize;
            let pop_v = st.load_slots(ctx.align, A::Exact(old_anc, old_rsp), pop_sz);
            for &(g, sz, c) in &x.writes {
                set(st, g, sz, pop_v, c);
                st.sw.v[g] = if sz == 4 && !c {
                    SwVal::ZeroHi32
                } else {
                    SwVal::None
                };
                if st.sw.cmp.is_some_and(|cf| cf.reg == g as u8) {
                    st.sw.cmp = None;
                }
            }
            return Ok(Flow::Next);
        }
        if x.writes.is_empty() {
            return Ok(Flow::Next);
        }
    }

    // GPR value updates.
    let m = i.mnemonic();
    let dst = reg_op(i, 0);
    let dsz = if i.op_count() > 0 && i.op0_kind() == OpKind::Register {
        i.op0_register().size()
    } else {
        0
    };
    match (m, dst) {
        (Mnemonic::Mov, Some(d)) if d != RSP => {
            let v = if let Some(s) = reg_op(i, 1) {
                st.get(s)
            } else if let Some(k) = imm(i, 1) {
                V::Const(k as u64)
            } else {
                mem_loaded
            };
            set(st, d, dsz, v, false);
        }
        (Mnemonic::Lea, Some(d)) if d != RSP => {
            let v = lea_value(
                st,
                i.memory_base(),
                i.memory_index(),
                i.memory_index_scale(),
                i.memory_displacement64(),
            );
            set(st, d, dsz, v, false);
        }
        (Mnemonic::Xor | Mnemonic::Sub, Some(d))
            if reg_op(i, 1) == Some(d) && i.op1_register() == i.op0_register() =>
        {
            set(st, d, dsz, V::Const(0), false);
        }
        // `xor reg, rsp`: the /GS cookie idiom (`cookie ^ rsp`) is not a pointer.
        (Mnemonic::Xor, Some(d))
            if dsz == 8
                && !st.r[d].tainted()
                && reg_op(i, 1).is_some_and(|s| s == RSP || ctx.frame_reg_ok(st, s)) =>
        {
            st.r[d] = V::Top;
        }
        (Mnemonic::Add | Mnemonic::Sub, Some(d)) if dsz == 8 && d != RSP => {
            let a = st.r[d];
            let b = if let Some(k) = imm(i, 1) {
                V::Const(k as u64)
            } else if let Some(s) = reg_op(i, 1) {
                st.get(s)
            } else {
                mem_loaded
            };
            let add = m == Mnemonic::Add;
            let v = match (a, b) {
                (V::Frame(anc, o), V::Const(c)) => {
                    let n = if add {
                        o.checked_add(c as i64)
                    } else {
                        o.checked_sub(c as i64)
                    };
                    n.and_then(bounded)
                        .map_or(V::MaybeFrame, |x| V::Frame(anc, x))
                }
                (V::Const(c), V::Frame(anc, o)) if add => (c as i64)
                    .checked_add(o)
                    .and_then(bounded)
                    .map_or(V::MaybeFrame, |x| V::Frame(anc, x)),
                (V::Frame(anc, o), V::Top) => V::Derived { anc, lo: o, hi: o },
                (V::Top, V::Frame(anc, o)) if add => V::Derived { anc, lo: o, hi: o },
                (V::Derived { anc, lo, hi }, V::Const(_) | V::Top) => V::Derived { anc, lo, hi },
                (V::Const(_) | V::Top, V::Derived { anc, lo, hi }) if add => {
                    V::Derived { anc, lo, hi }
                }
                (V::Const(x1), V::Const(x2)) => V::Const(if add {
                    x1.wrapping_add(x2)
                } else {
                    x1.wrapping_sub(x2)
                }),
                // Pointer difference within the frame is a plain integer.
                (V::Frame(pa, p), V::Frame(qa, q)) if !add && pa == qa => {
                    V::Const(p.wrapping_sub(q) as u64)
                }
                (V::Frame(..) | V::Derived { .. }, V::Frame(..) | V::Derived { .. }) if !add => {
                    V::Top
                }
                (a, b) if a.tainted() || b.tainted() => V::MaybeFrame,
                _ => V::Top,
            };
            st.r[d] = v;
            for &(g, sz, c) in &x.writes {
                if g != d {
                    set(st, g, sz, V::Top, c);
                }
            }
        }
        (Mnemonic::Xchg, Some(d)) if reg_op(i, 1).is_some() && dsz == 8 => {
            let s = reg_op(i, 1).unwrap_or(d);
            let (va, vb) = (st.get(d), st.get(s));
            if d != RSP && s != RSP {
                st.r[d] = vb;
                st.r[s] = va;
            } else {
                return Err(Halt::Bail(Bail::DynamicStack));
            }
        }
        _ => {
            // Generic: written GPRs inherit taint (never promoted to MustDerived).
            // String instructions advance rdi/rsi in place, so keep their taint.
            let is_str = i.is_string_instruction();
            let v = if taint_in { V::MaybeFrame } else { V::Top };
            for &(g, sz, c) in &x.writes {
                let gv = if is_str && st.r[g].tainted() {
                    V::MaybeFrame
                } else {
                    v
                };
                set(st, g, sz, gv, c);
            }
        }
    }
    update_sw(ctx, pre, st, x);
    Ok(Flow::Next)
}

/// Analyse one function.
pub fn analyze(inp: &FnInput<'_>, cfg: &Config) -> FnReport {
    analyze_discovered(inp, cfg, None, None).0
}

/// Analyse one function with optional local-callee resolution and return all
/// VA ranges (primary + any lazily discovered `UNW_FLAG_CHAININFO` fragments).
pub(crate) fn analyze_discovered(
    inp: &FnInput<'_>,
    cfg: &Config,
    resolve_callee: Option<CalleeResolver<'_>>,
    find_callee_frag: Option<CalleeFragResolver<'_>>,
) -> (FnReport, Vec<(u64, u64)>) {
    let mut rep = FnReport {
        status: Status::Private,
        insts: 0,
        stack_insts: 0,
        frame_insts: 0,
        exact: Vec::new(),
        derived: Vec::new(),
        frame_lo: 0,
    };
    let fail = |mut rep: FnReport, s: Status, ranges: Vec<(u64, u64)>| {
        rep.status = s;
        rep.exact.clear();
        rep.derived.clear();
        rep.frame_insts = rep.stack_insts;
        (rep, ranges)
    };

    let mut ctx = match Ctx::new(inp, resolve_callee, find_callee_frag) {
        Ok(c) => c,
        Err(b) => return fail(rep, Status::Bailed(b), inp.ranges.to_vec()),
    };
    ctx.temporal = cfg.temporal;

    let mut fac = InstructionInfoFactory::new();
    let mut ins: Vec<Ins> = Vec::new();
    let mut at: BTreeMap<u64, u32> = BTreeMap::new();
    let mut leaders: Vec<u64> = vec![inp.entry];
    let mut decode_work: Vec<u64> = vec![inp.entry];

    let mut round = 0usize;
    let (order, blocks, block_of, ins_state) = loop {
        // Phase 1: recursive-descent decode of every newly discovered reachable instruction.
        let mut decode_err = false;
        'walk: while let Some(start) = decode_work.pop() {
            let mut pc = start;
            // Only `nop`s since the last call: running off the function here
            // means the call was noreturn (MSVC pads `call; nop` at the end).
            let mut after_call = false;
            loop {
                if at.contains_key(&pc) {
                    leaders.push(pc);
                    break;
                }
                if !ctx.ensure_local(pc) {
                    if pc != start && (after_call || ctx.is_ro_trap_at(pc)) {
                        break;
                    }
                    decode_err = true;
                    break 'walk;
                }
                let Some(bytes) = ctx.code_at(pc) else {
                    decode_err = true;
                    break 'walk;
                };
                let mut dec = Decoder::with_ip(64, bytes, pc, DecoderOptions::NONE);
                let i = dec.decode();
                if i.is_invalid() {
                    decode_err = true;
                    break 'walk;
                }
                if ins.len() >= cfg.max_insts {
                    return fail(rep, Status::Bailed(Bail::TooBig), ctx.ranges);
                }
                let x = prepare(i, &mut fac);
                rep.stack_insts += u32::from(x.stack);
                at.insert(pc, ins.len() as u32);
                ins.push(x);
                let next = i.next_ip();
                after_call = match i.flow_control() {
                    FlowControl::Call | FlowControl::IndirectCall => true,
                    _ => after_call && i.mnemonic() == Mnemonic::Nop,
                };
                match i.flow_control() {
                    FlowControl::Next | FlowControl::Interrupt | FlowControl::Exception => {
                        if matches!(
                            i.mnemonic(),
                            Mnemonic::Int3
                                | Mnemonic::Int1
                                | Mnemonic::Ud0
                                | Mnemonic::Ud1
                                | Mnemonic::Ud2
                                | Mnemonic::Hlt
                        ) || (i.mnemonic() == Mnemonic::Int && i.immediate8() == 0x29)
                        {
                            break;
                        }
                    }
                    FlowControl::Call | FlowControl::IndirectCall => {
                        // A call ending the function is a noreturn call (unless a
                        // contiguous chained `.pdata` fragment starts right at `next`).
                        if !ctx.ensure_local(next) {
                            break;
                        }
                    }
                    FlowControl::ConditionalBranch => {
                        let t = i.near_branch_target();
                        if ctx.ensure_local(t) {
                            leaders.push(t);
                            decode_work.push(t);
                        }
                        leaders.push(next);
                    }
                    FlowControl::UnconditionalBranch => {
                        let t = i.near_branch_target();
                        if ctx.ensure_local(t) {
                            leaders.push(t);
                            decode_work.push(t);
                        }
                        break;
                    }
                    FlowControl::IndirectBranch
                    | FlowControl::Return
                    | FlowControl::XbeginXabortXend => {
                        break;
                    }
                }
                pc = next;
            }
        }
        rep.insts = ins.len() as u32;
        if decode_err {
            return fail(rep, Status::Bailed(Bail::Decode), ctx.ranges);
        }
        if !inp.unwind_ok {
            return fail(rep, Status::Bailed(Bail::NoUnwind), ctx.ranges);
        }
        if inp.handler {
            return fail(rep, Status::Escaped(Escape::Handler), ctx.ranges);
        }

        // Phase 2: basic blocks over the sorted instructions.
        let order: Vec<(u64, u32)> = at.iter().map(|(&p, &k)| (p, k)).collect();
        for w in order.windows(2) {
            if w[0].0 + ins[w[0].1 as usize].i.len() as u64 > w[1].0 {
                return fail(rep, Status::Bailed(Bail::Overlap), ctx.ranges);
            }
        }
        leaders.sort_unstable();
        leaders.dedup();
        let is_leader = |pc: u64| leaders.binary_search(&pc).is_ok();
        let mut blocks: Vec<(usize, usize)> = Vec::new(); // [start, end) into `order`
        let mut s = 0usize;
        for k in 0..order.len() {
            let x = &ins[order[k].1 as usize].i;
            let ends = k + 1 == order.len()
                || is_leader(order[k + 1].0)
                || x.next_ip() != order[k + 1].0
                || x.flow_control() != FlowControl::Next;
            if ends {
                blocks.push((s, k + 1));
                s = k + 1;
            }
        }
        // Insert in a loop rather than `BTreeMap::from_iter` (which pulls in
        // `core::slice::sort::stable::driftsort_main` and emits `__chkstk` on ARM64EC).
        let mut block_of: BTreeMap<u64, usize> = BTreeMap::new();
        for (b, &(s, _)) in blocks.iter().enumerate() {
            block_of.insert(order[s].0, b);
        }

        // Phase 3: forward fixpoint (also resolves bounded switch tables).
        ctx.align = None;
        ctx.lo_base = 0;
        ctx.lo_al = 0;
        ctx.homes.clear();
        ctx.tainted_homes.clear();
        let mut ins_state: Vec<Option<Box<St>>> = vec![None; blocks.len()];
        let Some(&b0) = block_of.get(&inp.entry) else {
            return fail(rep, Status::Bailed(Bail::Decode), ctx.ranges);
        };
        ins_state[b0] = Some(St::new_entry());
        let mut work_st = St::new_entry();
        let mut pre_st = St::new_entry();
        let mut work: Vec<usize> = vec![b0];
        let mut pending_decode: Vec<u64> = Vec::new();
        let mut iters = 0usize;
        while let Some(b) = work.pop() {
            iters += 1;
            if iters > blocks.len() * 64 + 1024 {
                return fail(rep, Status::Bailed(Bail::TooBig), ctx.ranges);
            }
            let Some(src) = ins_state[b].as_deref() else {
                continue;
            };
            work_st.copy_from(src);
            let succ = match run_block(
                &mut ctx,
                &ins,
                &order,
                &blocks,
                &mut work_st,
                &mut pre_st,
                b,
                None,
            ) {
                Ok(s) => s,
                Err(Halt::Bail(x)) => return fail(rep, Status::Bailed(x), ctx.ranges),
                Err(Halt::Escape(x)) => return fail(rep, Status::Escaped(x), ctx.ranges),
            };
            for (t, edge_st) in succ {
                let Some(&tb) = block_of.get(&t) else {
                    // Newly resolved switch target not yet decoded / split as a block.
                    pending_decode.push(t);
                    continue;
                };
                match merge_state(&mut ins_state[tb], edge_st, ctx.temporal) {
                    Ok(true) => {
                        // A slot-table overflow at the join escapes there.
                        if ins_state[tb].as_deref().is_some_and(|s| s.esc) {
                            ctx.escaped.get_or_insert(Escape::Store);
                        }
                        work.push(tb);
                    }
                    Ok(false) => {}
                    Err(Halt::Bail(b)) => return fail(rep, Status::Bailed(b), ctx.ranges),
                    Err(Halt::Escape(e)) => return fail(rep, Status::Escaped(e), ctx.ranges),
                }
            }
        }
        if pending_decode.is_empty() {
            break (order, blocks, block_of, ins_state);
        }
        round += 1;
        if round > MAX_SWITCH_ROUNDS {
            return fail(rep, Status::Bailed(Bail::TooBig), ctx.ranges);
        }
        pending_decode.sort_unstable();
        pending_decode.dedup();
        for t in pending_decode {
            leaders.push(t);
            decode_work.push(t);
        }
    };

    ctx.homes.sort_unstable();
    ctx.homes.dedup();
    ctx.tainted_homes.sort_unstable();
    ctx.tainted_homes.dedup();
    let align = ctx.align;
    let flo_base = ctx.frame_lo(Anc::Base);
    let flo_al = ctx.frame_lo(Anc::Al);
    rep.frame_lo = flo_base;

    // Phase 4: classify every reachable instruction under its fixpoint state.
    let homes = core::mem::take(&mut ctx.homes);
    let tainted_homes = core::mem::take(&mut ctx.tainted_homes);
    let local_ranges = if cfg.save_slots && cfg.derived && !inp.saves.is_empty() {
        ctx.ranges.clone()
    } else {
        Vec::new()
    };
    let mut exact = Vec::new();
    let mut derived = Vec::new();
    let mut frame_insts = 0u32;
    let mut home_leaked = false;
    // Save slots (`Config::save_slots`): instructions that need one wait in
    // `save_cands` with a mask of the slots they touch, until the pass has
    // seen every frame pointer the function makes (a slot whose address is
    // taken, or that a derived access may hit, is an ordinary local).
    let saves: &[(i64, u8, u8)] = if cfg.save_slots && cfg.derived && inp.saves.len() <= 64 {
        inp.saves
    } else {
        &[]
    };
    let mut save_cands: Vec<((u64, u8), u64)> = Vec::new();
    // Slots whose address is taken, or written other than by saving their register.
    let mut save_taken = 0u64;
    // Slots seen receiving their register (checks the unwind-code offsets).
    let mut save_stored = 0u64;
    let hits_saves = |anc: Anc, lo: i64, hi: i64| -> u64 {
        let mut m = 0u64;
        for (k, &(so, sz, _)) in saves.iter().enumerate() {
            if intervals_overlap_with(align, anc, lo, hi, Anc::Base, so, so + sz as i64) {
                m |= 1 << k;
            }
        }
        m
    };
    let frame_reg = inp.frame_reg.map(usize::from);
    let mut work_st = St::new_entry();
    let mut pre_st = St::new_entry();
    for (b, s0) in ins_state.iter().enumerate() {
        let Some(src) = s0.as_deref() else { continue };
        work_st.copy_from(src);
        let succ = {
            let mut visit = |pre: &St, post: &St, x: &Ins| {
                let i = &x.i;
                let classes: Vec<A> = x
                    .mem
                    .iter()
                    .map(|m| addr(pre, m.seg, m.base, m.index, m.scale, m.disp))
                    .collect();
                if !tainted_homes.is_empty() {
                    // If any local callee spilled a tainted pointer into a caller
                    // shadow space `[h, h + HOME)`, ensure the caller never reads
                    // from (or takes an address into) that shadow space.
                    if i.mnemonic() == Mnemonic::Lea {
                        let la = addr(
                            pre,
                            Register::None,
                            i.memory_base(),
                            i.memory_index(),
                            i.memory_index_scale(),
                            i.memory_displacement64(),
                        );
                        let hits = match la {
                            A::Exact(a, off) => tainted_homes.iter().any(|&(ha, h)| {
                                intervals_overlap_with(align, a, off, off + 1, ha, h, h + HOME)
                            }),
                            A::MustDerived(a, lo, hi) => tainted_homes.iter().any(|&(ha, h)| {
                                intervals_overlap_with(align, a, lo, hi + 1, ha, h, h + HOME)
                            }),
                            A::MaybeFrame => true,
                            A::NotFrame => false,
                        };
                        if hits {
                            home_leaked = true;
                        }
                    }
                    for (m, c) in x.mem.iter().zip(&classes) {
                        if !is_read(m.access) {
                            continue;
                        }
                        let sz = (m.size as i64).max(1);
                        let hits = match *c {
                            A::Exact(a, off) => tainted_homes.iter().any(|&(ha, h)| {
                                intervals_overlap_with(align, a, off, off + sz, ha, h, h + HOME)
                            }),
                            A::MustDerived(a, lo, hi) => tainted_homes.iter().any(|&(ha, h)| {
                                intervals_overlap_with(align, a, lo, hi + 1, ha, h, h + HOME)
                            }),
                            A::MaybeFrame => true,
                            A::NotFrame => false,
                        };
                        if hits {
                            home_leaked = true;
                        }
                    }
                    if matches!(
                        i.flow_control(),
                        FlowControl::Call | FlowControl::IndirectCall
                    ) {
                        for &g in &CALL_ARGS {
                            let hits = match pre.r[g] {
                                V::Frame(a, off) => tainted_homes.iter().any(|&(ha, h)| {
                                    intervals_overlap_with(align, a, off, off + 1, ha, h, h + HOME)
                                }),
                                V::Derived { anc: a, lo, hi } => {
                                    tainted_homes.iter().any(|&(ha, h)| {
                                        intervals_overlap_with(
                                            align,
                                            a,
                                            lo,
                                            hi + 1,
                                            ha,
                                            h,
                                            h + HOME,
                                        )
                                    })
                                }
                                V::MaybeFrame => true,
                                V::Top | V::Const(_) => false,
                            };
                            if hits {
                                home_leaked = true;
                            }
                        }
                    }
                }
                if x.stack || classes.iter().any(|&c| c != A::NotFrame) {
                    frame_insts += 1;
                }
                if !saves.is_empty() {
                    // Every frame pointer value anywhere: its anchor names an object,
                    // except `RSP`, `frame_reg`, and MSVC's epilogue `r11` when `r11`
                    // stays exact and never reaches an escape site, non-exact access,
                    // derived pointer, or non-matching write.
                    for st in [pre, post] {
                        for g in 0..16 {
                            if g == RSP || Some(g) == frame_reg {
                                continue;
                            }
                            save_taken |= match st.r[g] {
                                V::Frame(anc, o) if g != 11 => hits_saves(anc, o, o + 1),
                                V::Derived { anc, lo, hi } => hits_saves(anc, lo, hi + 1),
                                _ => 0,
                            };
                        }
                        for &(_, v) in st.active_slots() {
                            save_taken |= match v {
                                V::Frame(anc, a) => hits_saves(anc, a, a + 1),
                                V::Derived { anc, lo, hi } => hits_saves(anc, lo, hi + 1),
                                _ => 0,
                            };
                        }
                    }
                    if let V::Frame(anc, o) = pre.r[11] {
                        let r11_hit = hits_saves(anc, o, o + 1);
                        if r11_hit != 0 {
                            let degraded = matches!(post.r[11], V::MaybeFrame | V::Derived { .. });
                            let is_mov_rsp_r11 = i.mnemonic() == Mnemonic::Mov
                                && i.op0_kind() == OpKind::Register
                                && i.op0_register() == Register::RSP
                                && reg_op(i, 1) == Some(11);
                            let bad_data_read = (x.data_reads & (1 << 11) != 0) && !is_mov_rsp_r11;
                            let bad_lea = i.mnemonic() == Mnemonic::Lea
                                && reg_op(i, 0) != Some(RSP)
                                && (gpr(i.memory_base()) == Some(11)
                                    || gpr(i.memory_index()) == Some(11));
                            let bad_mem = x.mem.iter().zip(&classes).any(|(m, c)| {
                                if gpr(m.base) != Some(11) && gpr(m.index) != Some(11) {
                                    return false;
                                }
                                match *c {
                                    A::Exact(Anc::Base, off) if is_write(m.access) => {
                                        let end = off + (m.size as i64).max(1);
                                        let src = save_source(i);
                                        !saves.iter().any(|&(so, sz, reg)| {
                                            so == off && end == so + sz as i64 && src == Some(reg)
                                        })
                                    }
                                    A::Exact(..) if is_write(m.access) => true,
                                    A::Exact(..) => false,
                                    _ => true,
                                }
                            });
                            let bad_cf = matches!(
                                i.flow_control(),
                                FlowControl::Call | FlowControl::IndirectCall
                            ) || matches!(
                                i.mnemonic(),
                                Mnemonic::Syscall | Mnemonic::Sysenter
                            ) || (i.flow_control() == FlowControl::Interrupt
                                && !matches!(i.mnemonic(), Mnemonic::Int3 | Mnemonic::Int1)
                                && !(i.mnemonic() == Mnemonic::Int && i.immediate8() == 0x29))
                                || (matches!(
                                    i.flow_control(),
                                    FlowControl::UnconditionalBranch
                                        | FlowControl::ConditionalBranch
                                ) && !local_ranges.iter().any(|&(a, b)| {
                                    let t = i.near_branch_target();
                                    t >= a && t < b
                                }))
                                || (i.flow_control() == FlowControl::IndirectBranch
                                    && i.op0_kind() == OpKind::Memory
                                    && i.is_ip_rel_memory_operand());
                            if degraded || bad_data_read || bad_lea || bad_mem || bad_cf {
                                save_taken |= r11_hit;
                            }
                        }
                    }
                    for (m, c) in x.mem.iter().zip(&classes) {
                        match *c {
                            A::MustDerived(anc, lo, hi) => {
                                save_taken |= hits_saves(anc, lo, hi + 1)
                            }
                            A::Exact(anc, off) if is_write(m.access) => {
                                let end = off + (m.size as i64).max(1);
                                let hit = hits_saves(anc, off, end);
                                let src = save_source(i);
                                for (k, &(so, sz, reg)) in saves.iter().enumerate() {
                                    if hit & 1 << k == 0 {
                                        continue;
                                    }
                                    if anc == Anc::Base
                                        && so == off
                                        && end == so + sz as i64
                                        && src == Some(reg)
                                    {
                                        save_stored |= 1 << k;
                                    } else {
                                        save_taken |= 1 << k;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let excluded = x.mem.is_empty()
                    || i.flow_control() != FlowControl::Next
                    || i.has_lock_prefix()
                    || i.is_string_instruction()
                    || matches!(
                        i.mnemonic(),
                        Mnemonic::Xchg
                            | Mnemonic::Cmpxchg
                            | Mnemonic::Cmpxchg8b
                            | Mnemonic::Cmpxchg16b
                            | Mnemonic::Xadd
                            | Mnemonic::Enter
                            | Mnemonic::Syscall
                    )
                    || (i.mnemonic() == Mnemonic::Pop && i.op0_kind() != OpKind::Register)
                    || (matches!(
                        i.mnemonic(),
                        Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
                    ) && i.op1_kind() == OpKind::Register);
                if excluded {
                    return;
                }
                let lower = rsp_ub_with(align, pre.rsp_anc, pre.rsp)
                    .zip(rsp_ub_with(align, post.rsp_anc, post.rsp))
                    .map(|(a, b)| a.min(b));
                // After a (possible) escape only save slots stay private.
                let esc = pre.esc || post.esc;
                let mut kind_derived = false;
                let mut need_saves = 0u64;
                for (m, c) in x.mem.iter().zip(&classes) {
                    let size = m.size as i64;
                    if m.vsib || size == 0 {
                        return;
                    }
                    match *c {
                        A::Exact(a, off) => {
                            let end = off + size;
                            let in_frame = if pre.rsp_anc == a && post.rsp_anc == a {
                                off >= pre.rsp.min(post.rsp) && end <= 0
                            } else {
                                match (lower, base_iv_with(align, a, off, end)) {
                                    (Some(l), Some((bl, bh))) => bl >= l && bh <= 0,
                                    _ => false,
                                }
                            };
                            let home = homes.iter().any(|&(ha, h)| {
                                intervals_overlap_with(align, a, off, end, ha, h, h + HOME)
                            });
                            if home {
                                return;
                            }
                            if in_frame && !esc {
                                continue;
                            }
                            // The whole access is one save slot at or above `RSP`: in
                            // this frame, or in the caller's home area (never the
                            // return address).
                            let ours =
                                a == Anc::Base && (end <= 0 || (off >= 8 && end <= 8 + HOME));
                            let above_rsp = lower.is_some_and(|l| off >= l);
                            match saves
                                .iter()
                                .position(|&(so, sz, _)| so == off && sz as i64 == size)
                            {
                                Some(k) if ours && above_rsp => need_saves |= 1 << k,
                                _ => return,
                            }
                        }
                        A::MustDerived(a, lo, hi) => {
                            let flo = match a {
                                Anc::Base => flo_base,
                                Anc::Al => flo_al,
                            };
                            let home = homes.iter().any(|&(ha, h)| {
                                intervals_overlap_with(align, a, lo, hi + 1, ha, h, h + HOME)
                            });
                            if esc
                                || !cfg.derived
                                || (a == Anc::Al && align.is_none())
                                || lo < flo
                                || hi >= 0
                                || home
                            {
                                return;
                            }
                            kind_derived = true;
                        }
                        A::MaybeFrame | A::NotFrame => return,
                    }
                }
                let e = (i.ip(), i.len() as u8);
                if need_saves != 0 {
                    // Mixed with a derived access: not worth a third list.
                    if !kind_derived {
                        save_cands.push((e, need_saves));
                    }
                } else if kind_derived {
                    derived.push(e);
                } else {
                    exact.push(e);
                }
            };
            match run_block(
                &mut ctx,
                &ins,
                &order,
                &blocks,
                &mut work_st,
                &mut pre_st,
                b,
                Some(&mut visit),
            ) {
                Ok(s) => s,
                Err(_) => return fail(rep, Status::Bailed(Bail::Unsupported), ctx.ranges),
            }
        };
        if !saves.is_empty()
            && let V::Frame(anc, o) = work_st.r[11]
        {
            let r11_hit = hits_saves(anc, o, o + 1);
            if r11_hit != 0 {
                for (t, _) in &succ {
                    if block_of
                        .get(t)
                        .and_then(|&tb| ins_state[tb].as_deref())
                        .is_some_and(|s| s.r[11] != work_st.r[11])
                    {
                        save_taken |= r11_hit;
                    }
                }
            }
        }
    }
    if home_leaked {
        return fail(rep, Status::Escaped(Escape::Store), ctx.ranges);
    }
    for (e, need) in save_cands {
        if need & (save_taken | !save_stored) == 0 {
            exact.push(e);
        }
    }
    if let Some(e) = ctx.escaped {
        rep.status = Status::Escaped(e);
    }
    exact.sort_unstable();
    derived.sort_unstable();
    rep.exact = exact;
    rep.derived = derived;
    rep.frame_insts = frame_insts;
    (rep, ctx.ranges)
}

/// Register a plain store writes in full: `push r64`, or `mov`-class
/// `[m], r64` / `[m], xmmN` (GPR number, or `16 + n` for `xmmN`).
fn save_source(i: &Instruction) -> Option<u8> {
    let r = match i.mnemonic() {
        Mnemonic::Push if i.op0_kind() == OpKind::Register => i.op0_register(),
        Mnemonic::Mov
        | Mnemonic::Movaps
        | Mnemonic::Movapd
        | Mnemonic::Movups
        | Mnemonic::Movupd
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Vmovaps
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovups
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu
            if i.op_count() == 2
                && i.op0_kind() == OpKind::Memory
                && i.op1_kind() == OpKind::Register =>
        {
            i.op1_register()
        }
        _ => return None,
    };
    if r.is_gpr64() {
        gpr(r).map(|g| g as u8)
    } else if r.is_xmm() {
        Some(16 + (r as u32 - Register::XMM0 as u32) as u8)
    } else {
        None
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_block(
    ctx: &mut Ctx<'_, '_>,
    ins: &[Ins],
    order: &[(u64, u32)],
    blocks: &[(usize, usize)],
    st: &mut St,
    pre: &mut St,
    b: usize,
    mut visit: Visit<'_>,
) -> Result<Vec<(u64, Box<St>)>, Halt> {
    let (s, e) = blocks[b];
    let mut succ = Vec::new();
    for k in s..e {
        let x = &ins[order[k].1 as usize];
        let next = order.get(k + 1).map(|n| &ins[n.1 as usize]);
        pre.copy_from(st);
        let flow = step(ctx, pre, st, x, next)?;
        ctx.note_rsp(pre.rsp_anc, pre.rsp);
        ctx.note_rsp(st.rsp_anc, st.rsp);
        if let Some(v) = visit.as_mut() {
            v(pre, st, x);
        }
        if k + 1 == e {
            let i = &x.i;
            match flow {
                Flow::Switch(targets) => {
                    for t in targets {
                        succ.push((t, st.clone_boxed()));
                    }
                }
                Flow::Stop => {}
                Flow::Next => match i.flow_control() {
                    FlowControl::ConditionalBranch => {
                        let mut taken_st = st.clone_boxed();
                        let mut fall_st = st.clone_boxed();
                        let get_c = |g: usize| match st.r[g] {
                            V::Const(c) => Some(c),
                            _ => None,
                        };
                        taken_st.sw.apply_branch(i.mnemonic(), true, get_c);
                        fall_st.sw.apply_branch(i.mnemonic(), false, get_c);
                        let t = i.near_branch_target();
                        if ctx.local(t) {
                            succ.push((t, taken_st));
                        }
                        if ctx.local(i.next_ip()) {
                            succ.push((i.next_ip(), fall_st));
                        }
                    }
                    FlowControl::UnconditionalBranch => {
                        let t = i.near_branch_target();
                        if ctx.local(t) {
                            succ.push((t, st.clone_boxed()));
                        }
                    }
                    // Noreturn call (possibly `call; nop`) ending the function:
                    // phase 1 only accepts running off the end there.
                    FlowControl::Call | FlowControl::IndirectCall | FlowControl::Next
                        if !ctx.local(i.next_ip()) => {}
                    _ => {
                        succ.push((i.next_ip(), st.clone_boxed()));
                    }
                },
            }
        }
    }
    Ok(succ)
}

// ---------------------------------------------------------------------------
// Bounded Win64 local nocapture callee summaries
// ---------------------------------------------------------------------------

/// Maximum call nesting depth for local nocapture summaries (0 = direct callee,
/// 1 = depth-2 helper, 2 = depth-3 helper, 3 = depth-4 leaf).
const NC_DEPTH: u32 = 3;
/// Maximum single-instruction `jmp rel32` trampoline hops that do not consume
/// a nesting depth level.
const NC_TRAMPOLINE_HOPS: u32 = 2;
/// Maximum worklist steps (instruction visits) per callee summary.
const NC_MAX_STEPS: usize = 512;
/// Maximum distinct decoded PCs per callee summary.
const NC_MAX_INSTS: usize = 384;
/// Maximum jump-table entries resolved inside one local callee summary.
const NC_MAX_SWITCH_ENTRIES: u32 = 64;
/// Maximum callee summaries computed per top-level analysed function.
const NC_BUDGET: usize = 64;
/// Maximum tracked own-frame / shadow-space 8-byte slots in one summary state.
const NC_SLOTS: usize = 24;
/// Maximum stack offset magnitude tracked inside a callee summary (1 MiB).
const NC_MAX_OFF: i64 = 1 << 20;
/// Maximum internal branch distance from entry for a non-`.pdata` leaf callee.
const NC_LEAF_SPAN: u64 = 4096;
/// Maximum chained fragments resolved for one `.pdata` callee.
const NC_MAX_FRAGS: usize = 16;
/// Sentinel `stack` bitmask meaning every outgoing stack/shadow qword may be tainted.
const NC_ALL_STACK: u32 = u32::MAX;
/// `Sv::T` flag: may point into the callee's own stack frame / shadow space.
const SV_OWN: u8 = 1;
/// `Sv::T` flag: may point to memory that itself contains a tainted pointer.
const SV_DIRTY: u8 = 2;
/// Bitmask of `CALL_ARGS` (`rcx, rdx, r8, r9, r10, r11`).
const CALL_ARGS_MASK: u16 = (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);
/// Bitmask of all Win64 volatile GPRs (`rax, rcx, rdx, r8, r9, r10, r11`).
const VOLATILE_MASK: u16 = (1 << 0) | CALL_ARGS_MASK;
/// Bitmask of Win64 non-volatile (callee-saved) GPRs (`rbx, rbp, rsi, rdi, r12..r15`).
const CALLEE_SAVED_MASK: u16 =
    (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15);

fn is_callee_saved(g: usize) -> bool {
    g < 16 && (CALLEE_SAVED_MASK & (1u16 << g)) != 0
}

/// Memoization key for one Win64 local nocapture callee summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NcKey {
    /// Target callee VA.
    target: u64,
    /// Bitmask of entry GPRs (`0..16`, bit 4 = RSP always 0) holding tainted values.
    regs: u16,
    /// Subset of `regs` whose pointee memory may itself contain a tainted pointer.
    dirty_regs: u16,
    /// Bitmask of entry `[entry_rsp + 8 + 8*k]` qwords (shadow space `k=0..4`,
    /// stack args `k>=4`) that may hold tainted values (`NC_ALL_STACK` = all).
    stack: u32,
    /// True iff no tainted qword in `stack` points to memory holding a tainted pointer.
    clean_stack: bool,
}

/// Register value at a proven callee's `ret`, relative to its entry state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    /// Holds no frame pointer.
    Top,
    /// Exact entry value of GPR `h`.
    In(u8),
    /// May hold a caller frame pointer (tainted, never `SV_OWN`).
    Maybe,
}

/// Proven summary: the callee never writes a tainted value outside its own
/// private stack frame (except saving an exact callee-saved `Sv::In(g)` to
/// shadow space), never leaks via syscalls/atomics/indirect calls/handlers,
/// never returns an own-stack/shadow-space pointer, and returns with `rsp == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NoCap {
    exit: [Exit; 16],
    /// True iff the callee may have written to caller shadow space `[entry_rsp + 8..40)`.
    touched_home: bool,
    /// True iff the callee may have spilled a tainted pointer into caller shadow space.
    tainted_home: bool,
}

/// Abstract value inside a callee summary, relative to callee entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sv {
    Top,
    Const(u64),
    /// Exact entry value of GPR `g` (`0..16`, `g != RSP`).
    In(u8),
    /// Exact own-stack address `callee_entry_rsp + o`.
    Own(i32),
    /// Derived from tainted values (`SV_OWN | SV_DIRTY`).
    T(u8),
}

impl Sv {
    fn tainted(self, regs: u16) -> bool {
        match self {
            Sv::In(g) => (regs & (1u16 << g)) != 0,
            Sv::Own(_) | Sv::T(_) => true,
            Sv::Top | Sv::Const(_) => false,
        }
    }

    fn own(self) -> bool {
        matches!(self, Sv::Own(_)) || matches!(self, Sv::T(f) if f & SV_OWN != 0)
    }

    fn dirty(self, dirty_regs: u16) -> bool {
        match self {
            Sv::In(g) => (dirty_regs & (1u16 << g)) != 0,
            Sv::T(f) => f & SV_DIRTY != 0,
            Sv::Own(_) | Sv::Top | Sv::Const(_) => false,
        }
    }

    fn flags(self, dirty_regs: u16) -> u8 {
        (if self.own() { SV_OWN } else { 0 }) | (if self.dirty(dirty_regs) { SV_DIRTY } else { 0 })
    }

    fn join(self, o: Sv, regs: u16, dirty_regs: u16) -> Sv {
        if self == o {
            return self;
        }
        if self.tainted(regs) || o.tainted(regs) {
            Sv::T(self.flags(dirty_regs) | o.flags(dirty_regs))
        } else {
            Sv::Top
        }
    }
}

/// Abstract state at one PC inside a callee summary (kept heap-boxed to avoid
/// large stack frames / `__chkstk` on ARM64EC).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ns {
    rsp: i32,
    touched_home: bool,
    tainted_home: bool,
    r: [Sv; 16],
    /// Tracked 8-byte stack slots `(offset, value)` relative to `callee_entry_rsp`.
    slots: Vec<(i32, Sv)>,
    /// Orthogonal bounded switch-table state inside the callee summary.
    sw: SwState,
}

impl Ns {
    #[inline(never)]
    fn new_entry() -> Box<Self> {
        let mut r = [Sv::Top; 16];
        for (g, slot) in r.iter_mut().enumerate() {
            if g != RSP {
                *slot = Sv::In(g as u8);
            }
        }
        Box::new(Ns {
            rsp: 0,
            touched_home: false,
            tainted_home: false,
            r,
            slots: Vec::new(),
            sw: SwState::EMPTY,
        })
    }

    #[inline(never)]
    fn clone_boxed(&self) -> Box<Self> {
        let mut b = Self::new_entry();
        b.copy_from(self);
        b
    }

    fn copy_from(&mut self, src: &Self) {
        self.rsp = src.rsp;
        self.touched_home = src.touched_home;
        self.tainted_home = src.tainted_home;
        self.r = src.r;
        self.slots.clear();
        self.slots.extend_from_slice(&src.slots);
        self.sw = src.sw;
    }

    fn get(&self, g: usize) -> Sv {
        if g == RSP {
            Sv::Own(self.rsp)
        } else {
            self.r[g]
        }
    }

    fn put(&mut self, o: i32, v: Sv) -> Option<()> {
        if let Some(e) = self.slots.iter_mut().find(|e| e.0 == o) {
            e.1 = v;
            return Some(());
        }
        if self.slots.len() >= NC_SLOTS {
            return None;
        }
        self.slots.push((o, v));
        Some(())
    }

    /// Join `e` into `self`; `None` if `RSP` differs or tracked slots overflow.
    fn merge(&mut self, e: &Ns, regs: u16, dirty_regs: u16) -> Option<bool> {
        if self.rsp != e.rsp {
            return None;
        }
        let mut changed = false;
        if e.touched_home && !self.touched_home {
            self.touched_home = true;
            changed = true;
        }
        if e.tainted_home && !self.tainted_home {
            self.tainted_home = true;
            changed = true;
        }
        for g in 0..16 {
            let j = self.r[g].join(e.r[g], regs, dirty_regs);
            if j != self.r[g] {
                self.r[g] = j;
                changed = true;
            }
            let sj = self.sw.v[g].join(e.sw.v[g]);
            if sj != self.sw.v[g] {
                self.sw.v[g] = sj;
                changed = true;
            }
        }
        if self.sw.cmp != e.sw.cmp && self.sw.cmp.is_some() {
            self.sw.cmp = None;
            changed = true;
        }
        let mut k = 0;
        while k < self.slots.len() {
            let (o, v) = self.slots[k];
            let w = e.slots.iter().find(|s| s.0 == o).map_or(Sv::Top, |s| s.1);
            let j = v.join(w, regs, dirty_regs);
            if j == Sv::Top {
                self.slots.swap_remove(k);
                changed = true;
            } else {
                if j != v {
                    self.slots[k].1 = j;
                    changed = true;
                }
                k += 1;
            }
        }
        for &(o, w) in &e.slots {
            if !self.slots.iter().any(|s| s.0 == o) {
                let j = w.join(Sv::Top, regs, dirty_regs);
                if j != Sv::Top {
                    self.put(o, j)?;
                    changed = true;
                }
            }
        }
        Some(changed)
    }
}

/// Address classification of a memory operand inside a callee summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Na {
    /// Exact offset relative to `callee_entry_rsp`.
    Own(i32),
    /// Unknown offset inside the callee's own stack / caller arg area.
    OwnAny,
    /// Memory addressed through a tainted caller pointer (`true`: may hold a tainted ptr).
    Caller(bool),
    /// Global / heap / RIP-relative / FS/GS / untainted memory.
    Other,
}

fn nc_off(x: i64) -> Option<i32> {
    (x.abs() <= NC_MAX_OFF).then_some(x as i32)
}

fn nc_sbit(stack: u32, k: i64) -> bool {
    stack == NC_ALL_STACK || ((0..32).contains(&k) && (stack & (1u32 << k)) != 0)
}

fn nc_lea(
    s: &Ns,
    base: Register,
    index: Register,
    scale: u32,
    disp: u64,
    regs: u16,
    dregs: u16,
) -> Sv {
    if base == Register::RIP || base == Register::EIP {
        return Sv::Const(disp);
    }
    let narrow = |r: Register| r != Register::None && r.is_gpr() && r.size() != 8;
    if narrow(base) || narrow(index) {
        let vb = gpr(base).map_or(Sv::Top, |g| s.get(g));
        let vi = gpr(index).map_or(Sv::Top, |g| s.get(g));
        return if vb.tainted(regs) || vi.tainted(regs) {
            Sv::T(SV_OWN | SV_DIRTY)
        } else {
            Sv::Top
        };
    }
    let vb = gpr(base).map_or(Sv::Const(0), |g| s.get(g));
    let vi = gpr(index).map_or(Sv::Const(0), |g| s.get(g));
    let d = disp as i64;
    let sc = scale as i64;
    match (vb, vi) {
        (Sv::Own(o), Sv::Const(c)) => (c as i64)
            .checked_mul(sc)
            .and_then(|x| x.checked_add(o as i64))
            .and_then(|x| x.checked_add(d))
            .and_then(nc_off)
            .map_or(Sv::T(SV_OWN), Sv::Own),
        (Sv::Const(c), Sv::Own(o)) if scale == 1 => (c as i64)
            .checked_add(o as i64)
            .and_then(|x| x.checked_add(d))
            .and_then(nc_off)
            .map_or(Sv::T(SV_OWN), Sv::Own),
        (Sv::Const(b), Sv::Const(x)) => Sv::Const(
            b.wrapping_add(x.wrapping_mul(scale as u64))
                .wrapping_add(disp),
        ),
        (b, x) if b.own() || x.own() => Sv::T(SV_OWN | b.flags(dregs) | x.flags(dregs)),
        (b, x) if b.tainted(regs) || x.tainted(regs) => Sv::T(b.flags(dregs) | x.flags(dregs)),
        _ => Sv::Top,
    }
}

fn nc_addr(s: &Ns, mm: &Mem, key: NcKey, regs: u16) -> Na {
    if matches!(mm.seg, Register::FS | Register::GS)
        || mm.base == Register::RIP
        || mm.base == Register::EIP
    {
        return Na::Other;
    }
    let v = nc_lea(
        s,
        mm.base,
        mm.index,
        mm.scale,
        mm.disp,
        regs,
        key.dirty_regs,
    );
    match v {
        Sv::Own(_) if mm.vsib => Na::OwnAny,
        Sv::Own(o) => Na::Own(o),
        v if v.own() => Na::OwnAny,
        v if v.tainted(regs) => Na::Caller(v.dirty(key.dirty_regs)),
        _ => Na::Other,
    }
}

fn nc_load(s: &Ns, key: NcKey, regs: u16, a: Na, size: i32) -> Sv {
    match a {
        Na::Own(o) => {
            let lo = o as i64;
            let hi = lo + size.max(1) as i64;
            if size == 8 && (hi <= 0 || (lo >= 8 && hi <= 40 && key.stack == 0)) {
                let mut exact = None;
                let mut overlap_other = false;
                for &(eo, ev) in &s.slots {
                    if eo == o {
                        exact = Some(ev);
                    } else if (eo as i64) < hi && (eo as i64) + 8 > lo {
                        overlap_other = true;
                    }
                }
                if let Some(ev) = exact
                    && !overlap_other
                {
                    return ev;
                }
            }
            let mut t = false;
            let mut f = 0u8;
            for &(eo, ev) in &s.slots {
                if (eo as i64) < hi && (eo as i64) + 8 > lo && ev.tainted(regs) {
                    t = true;
                    f |= ev.flags(key.dirty_regs);
                }
            }
            let alo = lo.max(8);
            if alo < hi && key.stack != 0 {
                let k0 = (alo - 8) / 8;
                let k1 = (hi - 1 - 8) / 8;
                if (k0..=k1.min(k0 + 64)).any(|k| nc_sbit(key.stack, k)) {
                    t = true;
                    if !key.clean_stack {
                        f |= SV_DIRTY;
                    }
                }
            }
            if t { Sv::T(f) } else { Sv::Top }
        }
        Na::OwnAny => {
            let mut any_t = key.stack != 0 || !key.clean_stack;
            let mut f = SV_OWN | if key.clean_stack { 0 } else { SV_DIRTY };
            for &(_, ev) in &s.slots {
                if ev.tainted(regs) {
                    any_t = true;
                    f |= ev.flags(key.dirty_regs);
                }
            }
            if any_t { Sv::T(f) } else { Sv::Top }
        }
        Na::Caller(dirty) => {
            if dirty {
                Sv::T(SV_DIRTY)
            } else {
                Sv::Top
            }
        }
        Na::Other => Sv::Top,
    }
}

/// Remove or degrade slots in `[lo, hi)` (for writes to own frame or shadow space).
fn nc_clear_range(s: &mut Ns, regs: u16, dregs: u16, lo: i64, hi: i64) {
    let mut k = 0;
    while k < s.slots.len() {
        let (eo, ev) = s.slots[k];
        let elo = eo as i64;
        let ehi = elo + 8;
        if elo < hi && ehi > lo {
            if elo >= lo && ehi <= hi {
                s.slots.swap_remove(k);
                continue;
            }
            if ev.tainted(regs) {
                s.slots[k].1 = Sv::T(ev.flags(dregs));
                k += 1;
                continue;
            }
            s.slots.swap_remove(k);
            continue;
        }
        k += 1;
    }
}

fn nc_degrade(s: &mut Ns, regs: u16, dregs: u16) {
    let mut k = 0;
    while k < s.slots.len() {
        let v = s.slots[k].1;
        match v {
            Sv::In(g) if is_callee_saved(g as usize) => k += 1,
            _ if v.tainted(regs) => {
                s.slots[k].1 = Sv::T(v.flags(dregs));
                k += 1;
            }
            _ => {
                s.slots.swap_remove(k);
            }
        }
    }
}

/// Store `v` of `size` bytes to `a`; returns `None` if a tainted value escapes
/// the callee's private stack frame (or overwrites the return address).
fn nc_store(s: &mut Ns, regs: u16, dregs: u16, a: Na, size: i32, v: Sv, rep: bool) -> Option<()> {
    let tv = v.tainted(regs);
    match a {
        Na::Own(o) => {
            let lo = o as i64;
            let hi = lo + size.max(1) as i64;
            // Never overwrite the return address `[0, 8)`.
            if lo < 8 && hi > 0 {
                return None;
            }
            // Caller shadow space `[8, 40)`.
            if lo >= 8 && hi <= 40 {
                s.touched_home = true;
                if rep {
                    return None;
                }
                if tv {
                    // Never spill a pointer into the callee's own stack into caller shadow space.
                    if size != 8 || v.own() {
                        return None;
                    }
                    s.tainted_home = true;
                }
                nc_clear_range(s, regs, dregs, lo, hi);
                if size == 8 && (tv || matches!(v, Sv::In(g) if is_callee_saved(g as usize))) {
                    s.put(o, v)?;
                }
                return Some(());
            }
            // Above shadow space (`[40, ..)` — caller's 5th+ stack args or caller frame):
            // never store any tainted value there.
            if hi > 40 {
                if lo < 40 {
                    s.touched_home = true;
                    nc_clear_range(s, regs, dregs, lo, hi.min(40));
                }
                return if tv { None } else { Some(()) };
            }
            // Callee's own private stack frame (`hi <= 0`).
            if rep {
                return nc_store(s, regs, dregs, Na::OwnAny, size, v, false);
            }
            let old_flags = s
                .slots
                .iter()
                .find(|e| e.0 == o)
                .map_or(0, |e| e.1.flags(dregs));
            nc_clear_range(s, regs, dregs, lo, hi);
            match v {
                Sv::Top | Sv::Const(_) => {}
                _ if size == 8 => s.put(o, v)?,
                _ if tv => s.put(o, Sv::T(v.flags(dregs) | old_flags))?,
                _ => {}
            }
            Some(())
        }
        Na::OwnAny => {
            if tv {
                return None;
            }
            s.touched_home = true;
            nc_degrade(s, regs, dregs);
            Some(())
        }
        Na::Caller(_) | Na::Other => {
            if tv {
                None
            } else {
                Some(())
            }
        }
    }
}

fn nc_set(s: &mut Ns, g: usize, size: usize, v: Sv, cond: bool, regs: u16, dregs: u16) {
    let old = s.r[g];
    let new = match size {
        8 => v,
        4 => match v {
            Sv::Const(c) => Sv::Const(c & 0xffff_ffff),
            Sv::Top => Sv::Top,
            Sv::In(_) if !v.tainted(regs) => Sv::Top,
            _ => Sv::T(v.flags(dregs)),
        },
        _ => {
            if old.tainted(regs) || v.tainted(regs) {
                Sv::T(old.flags(dregs) | v.flags(dregs))
            } else {
                Sv::Top
            }
        }
    };
    s.r[g] = if cond {
        old.join(new, regs, dregs)
    } else {
        new
    };
}

struct NcArgs {
    rm: u16,
    dirty_rm: u16,
    sm: u32,
    clean_sm: bool,
    own: bool,
    own_tainted: bool,
}

/// Build the taint summary of inputs passed to a nested callee entered with
/// `[callee_entry_rsp + 8]` corresponding to `G_entry_rsp + base`
/// (`base = s.rsp` for a `call`, `base = 8` for a tail `jmp` at `s.rsp == 0`).
fn nc_args(s: &Ns, key: NcKey, regs: u16, base: i32) -> NcArgs {
    let own_tainted = key.stack != 0 || s.slots.iter().any(|e| e.1.tainted(regs));
    let mut rm = 0u16;
    let mut dirty_rm = 0u16;
    let mut own = false;
    for g in 0..16 {
        if g == RSP {
            continue;
        }
        let v = s.r[g];
        if v.tainted(regs) {
            rm |= 1u16 << g;
            if (v.own() && own_tainted) || v.dirty(key.dirty_regs) {
                dirty_rm |= 1u16 << g;
            }
            own |= v.own();
        }
    }
    let mut sm = 0u32;
    let mut clean_sm = true;
    for &(eo, ev) in &s.slots {
        if (eo as i64) + 8 <= base as i64 || !ev.tainted(regs) {
            continue;
        }
        own |= ev.own();
        if (ev.own() && own_tainted) || ev.dirty(key.dirty_regs) {
            clean_sm = false;
        }
        if eo >= base && (eo - base) % 8 == 0 {
            let k = (eo - base) / 8;
            if k >= 32 {
                sm = NC_ALL_STACK;
            } else if sm != NC_ALL_STACK {
                sm |= 1u32 << k;
            }
        } else {
            sm = NC_ALL_STACK;
        }
    }
    if key.stack != 0 {
        if !key.clean_stack {
            clean_sm = false;
        }
        if sm != NC_ALL_STACK {
            if key.stack == NC_ALL_STACK || (base as i64).rem_euclid(8) != 0 {
                sm = NC_ALL_STACK;
            } else {
                for j in 0..32i64 {
                    if nc_sbit(key.stack, j) {
                        let o = 8 + 8 * j;
                        if o >= base as i64 {
                            let k = (o - base as i64) / 8;
                            if k >= 32 {
                                sm = NC_ALL_STACK;
                                break;
                            }
                            sm |= 1u32 << k;
                        }
                    }
                }
            }
        }
    }
    NcArgs {
        rm,
        dirty_rm,
        sm,
        clean_sm,
        own,
        own_tainted,
    }
}

/// Fold one `ret` (register array `r` and home flags) into the summary.
/// Rejects if `RAX` or any callee-saved register may hold an own-stack or
/// shadow-space pointer; handles MSVC's `lea r11, [rsp+N]; mov rsp, r11; ret`
/// epilogue where dead scratch `r11` equals `entry_rsp`.
fn nc_exit(
    out: &mut Option<NoCap>,
    r: &[Sv; 16],
    regs: u16,
    touched_home: bool,
    tainted_home: bool,
) -> Option<()> {
    let mut ex = [Exit::Top; 16];
    for g in 0..16 {
        if g == RSP {
            continue;
        }
        if r[g].own() {
            if g == 11 && r[11] == Sv::Own(0) {
                // MSVC's standard Win64 epilogue `lea r11, [rsp+N]; mov rsp, r11; ret`.
                ex[g] = Exit::Top;
                continue;
            }
            if g == RAX || is_callee_saved(g) {
                return None;
            }
            ex[g] = Exit::Maybe;
            continue;
        }
        ex[g] = match r[g] {
            Sv::Top | Sv::Const(_) => Exit::Top,
            Sv::In(h) => Exit::In(h),
            Sv::T(_) => Exit::Maybe,
            Sv::Own(_) => return None,
        };
    }
    match out {
        None => {
            *out = Some(NoCap {
                exit: ex,
                touched_home,
                tainted_home,
            })
        }
        Some(o) => {
            o.touched_home |= touched_home;
            o.tainted_home |= tainted_home;
            let is_t = |e: Exit| match e {
                Exit::Top => false,
                Exit::In(h) => (regs & (1u16 << h)) != 0,
                Exit::Maybe => true,
            };
            for (g, &e) in ex.iter().enumerate() {
                if o.exit[g] != e {
                    o.exit[g] = if is_t(o.exit[g]) || is_t(e) {
                        Exit::Maybe
                    } else {
                        Exit::Top
                    };
                }
            }
        }
    }
    Some(())
}

/// Execute one non-control-flow instruction inside a callee summary.
#[inline(never)]
fn nc_step(ctx: &Ctx<'_, '_>, s: &mut Ns, x: &Ins, key: NcKey, regs: u16) -> Option<()> {
    let i = &x.i;
    let m = i.mnemonic();
    let dregs = key.dirty_regs;

    // Explicit stack-frame manipulation instructions first.
    match m {
        Mnemonic::Push | Mnemonic::Pushfq | Mnemonic::Pushf => {
            let d = -i.stack_pointer_increment();
            if d <= 0 {
                return None;
            }
            let v = match (m, i.op0_kind()) {
                (Mnemonic::Push, OpKind::Register) => {
                    let g = gpr(i.op0_register())?;
                    let v = s.get(g);
                    if d == 8 {
                        v
                    } else if v.tainted(regs) {
                        Sv::T(v.flags(dregs))
                    } else {
                        Sv::Top
                    }
                }
                (Mnemonic::Push, OpKind::Memory) => {
                    let mm = x.mem.iter().find(|mm| is_read(mm.access))?;
                    let a = nc_addr(s, mm, key, regs);
                    let v = nc_load(s, key, regs, a, mm.size as i32);
                    if d == 8 {
                        v
                    } else if v.tainted(regs) {
                        Sv::T(v.flags(dregs))
                    } else {
                        Sv::Top
                    }
                }
                _ => Sv::Top,
            };
            s.rsp = nc_off(s.rsp as i64 - d as i64)?;
            return nc_store(s, regs, dregs, Na::Own(s.rsp), d, v, false);
        }
        Mnemonic::Pop | Mnemonic::Popfq | Mnemonic::Popf => {
            let d = i.stack_pointer_increment();
            if d <= 0 {
                return None;
            }
            let v = nc_load(s, key, regs, Na::Own(s.rsp), d);
            s.rsp = nc_off(s.rsp as i64 + d as i64)?;
            if i.rflags_modified() & (RflagsBits::CF | RflagsBits::ZF) != 0 {
                s.sw.cmp = None;
            }
            if m == Mnemonic::Pop {
                let g = reg_op(i, 0)?; // `pop [mem]` / `pop sreg`: reject
                if g == RSP {
                    return None;
                }
                let sz = i.op0_register().size();
                nc_set(s, g, sz, v, false, regs, dregs);
                s.sw.v[g] = if sz == 4 {
                    SwVal::ZeroHi32
                } else {
                    SwVal::None
                };
                if s.sw.cmp.is_some_and(|cf| cf.reg == g as u8) {
                    s.sw.cmp = None;
                }
            }
            return Some(());
        }
        Mnemonic::Leave => {
            let Sv::Own(o) = s.r[5] else {
                return None;
            };
            let v = nc_load(s, key, regs, Na::Own(o), 8);
            s.rsp = nc_off(o as i64 + 8)?;
            s.r[5] = v;
            s.sw.v[5] = SwVal::None;
            if s.sw.cmp.is_some_and(|cf| cf.reg == 5) {
                s.sw.cmp = None;
            }
            return Some(());
        }
        _ => {}
    }
    let pre_r = s.r;

    let rep = i.is_string_instruction();
    // Memory reads (preserve exact `Sv::In(g)` on a single load like `mov rbx, [rsp+0x30]`).
    let mut memv_opt: Option<Sv> = None;
    for mm in &x.mem {
        if is_read(mm.access) {
            let a = match nc_addr(s, mm, key, regs) {
                Na::Own(_) if rep || mm.vsib => Na::OwnAny,
                a => a,
            };
            let loaded = nc_load(s, key, regs, a, mm.size as i32);
            memv_opt = Some(match memv_opt {
                None => loaded,
                Some(prev) => prev.join(loaded, regs, dregs),
            });
        }
    }
    let memv = memv_opt.unwrap_or(Sv::Top);
    let mut data = memv;
    for g in 0..16 {
        if x.data_reads & (1 << g) != 0 {
            data = data.join(s.get(g), regs, dregs);
        }
    }
    let td = data.tainted(regs);
    if td && x.writes_non_gpr {
        return None; // frame pointer into an XMM/YMM/x87/segment/k register
    }

    let atomic = i.has_lock_prefix()
        || matches!(
            m,
            Mnemonic::Xchg
                | Mnemonic::Cmpxchg
                | Mnemonic::Cmpxchg8b
                | Mnemonic::Cmpxchg16b
                | Mnemonic::Xadd
        );
    // `lock or/add [rsp+k], 0`: MSVC's `MemoryBarrier()` fence idiom (writes no value).
    let fence_idiom = i.has_lock_prefix()
        && matches!(m, Mnemonic::Or | Mnemonic::Add)
        && imm(i, 1) == Some(0)
        && !td
        && x.mem.len() == 1
        && matches!(nc_addr(s, &x.mem[0], key, regs), Na::Own(o) if o <= -(x.mem[0].size.max(1) as i32));
    if atomic
        && !fence_idiom
        && !x.mem.is_empty()
        && (td
            || x.mem
                .iter()
                .any(|mm| nc_addr(s, mm, key, regs) != Na::Other))
    {
        return None;
    }

    // Memory writes.
    for mm in &x.mem {
        if is_write(mm.access) {
            let v = match reg_op(i, 1) {
                Some(g) if m == Mnemonic::Mov && i.op1_register().size() == 8 => s.get(g),
                _ => data,
            };
            let a = match nc_addr(s, mm, key, regs) {
                Na::Own(_) if mm.size == 0 || mm.vsib => Na::OwnAny,
                a => a,
            };
            nc_store(s, regs, dregs, a, mm.size as i32, v, rep)?;
        }
    }

    // RSP writes.
    if x.writes_rsp {
        let dst = i.op_count() > 0
            && i.op0_kind() == OpKind::Register
            && i.op0_register() == Register::RSP;
        let new = match m {
            Mnemonic::Add | Mnemonic::Sub if dst => {
                let k = imm(i, 1).or_else(|| match reg_op(i, 1).map(|g| s.get(g)) {
                    Some(Sv::Const(c)) if (c as i64).abs() <= NC_MAX_OFF => Some(c as i64),
                    _ => None,
                })?;
                if m == Mnemonic::Add {
                    s.rsp as i64 + k
                } else {
                    s.rsp as i64 - k
                }
            }
            Mnemonic::Lea if dst => match nc_lea(
                s,
                i.memory_base(),
                i.memory_index(),
                i.memory_index_scale(),
                i.memory_displacement64(),
                regs,
                dregs,
            ) {
                Sv::Own(o) => o as i64,
                _ => return None,
            },
            Mnemonic::Mov if dst => match reg_op(i, 1).map(|g| s.get(g)) {
                Some(Sv::Own(o)) => o as i64,
                _ => return None,
            },
            _ => return None,
        };
        s.rsp = nc_off(new)?;
        if i.rflags_modified() & (RflagsBits::CF | RflagsBits::ZF) != 0 {
            s.sw.cmp = None;
        }
        if x.writes.is_empty() {
            return Some(());
        }
    }

    // GPR writes.
    let dst = reg_op(i, 0);
    let dsz = if i.op_count() > 0 && i.op0_kind() == OpKind::Register {
        i.op0_register().size()
    } else {
        0
    };
    match (m, dst) {
        (Mnemonic::Mov, Some(d)) if d != RSP => {
            let v = if let Some(g) = reg_op(i, 1) {
                s.get(g)
            } else if let Some(k) = imm(i, 1) {
                Sv::Const(k as u64)
            } else {
                memv
            };
            nc_set(s, d, dsz, v, false, regs, dregs);
        }
        (Mnemonic::Lea, Some(d)) if d != RSP => {
            let v = nc_lea(
                s,
                i.memory_base(),
                i.memory_index(),
                i.memory_index_scale(),
                i.memory_displacement64(),
                regs,
                dregs,
            );
            nc_set(s, d, dsz, v, false, regs, dregs);
        }
        (Mnemonic::Xor | Mnemonic::Sub, Some(d))
            if reg_op(i, 1) == Some(d) && i.op1_register() == i.op0_register() =>
        {
            nc_set(s, d, dsz, Sv::Const(0), false, regs, dregs);
        }
        // `/GS` stack cookie idiom `xor reg, rsp` (or `xor reg, rbp` frame pointer).
        (Mnemonic::Xor, Some(d))
            if dsz == 8
                && !s.r[d].tainted(regs)
                && reg_op(i, 1)
                    .is_some_and(|g| g == RSP || (g == 5 && matches!(s.r[5], Sv::Own(_)))) =>
        {
            s.r[d] = Sv::Top;
        }
        (Mnemonic::Add | Mnemonic::Sub, Some(d)) if dsz == 8 && d != RSP => {
            let a = s.r[d];
            let b = if let Some(k) = imm(i, 1) {
                Sv::Const(k as u64)
            } else if let Some(g) = reg_op(i, 1) {
                s.get(g)
            } else {
                memv
            };
            let add = m == Mnemonic::Add;
            let v = match (a, b) {
                (Sv::Own(o), Sv::Const(c)) => {
                    let n = if add {
                        (o as i64).checked_add(c as i64)
                    } else {
                        (o as i64).checked_sub(c as i64)
                    };
                    n.and_then(nc_off).map_or(Sv::T(SV_OWN), Sv::Own)
                }
                (Sv::Const(c), Sv::Own(o)) if add => (o as i64)
                    .checked_add(c as i64)
                    .and_then(nc_off)
                    .map_or(Sv::T(SV_OWN), Sv::Own),
                (Sv::Const(p), Sv::Const(q)) => Sv::Const(if add {
                    p.wrapping_add(q)
                } else {
                    p.wrapping_sub(q)
                }),
                (Sv::Own(p), Sv::Own(q)) if !add => Sv::Const((p as i64 - q as i64) as u64),
                (a, b) if a.tainted(regs) || b.tainted(regs) => {
                    Sv::T(a.flags(dregs) | b.flags(dregs))
                }
                _ => Sv::Top,
            };
            s.r[d] = v;
        }
        (Mnemonic::Xchg, Some(d)) if reg_op(i, 1).is_some() => {
            let g = reg_op(i, 1)?;
            if d == RSP || g == RSP {
                return None;
            }
            if dsz == 8 {
                s.r.swap(d, g);
            } else {
                let (va, vb) = (s.r[d], s.r[g]);
                nc_set(s, d, dsz, vb, false, regs, dregs);
                nc_set(s, g, dsz, va, false, regs, dregs);
            }
        }
        _ => {
            for &(g, sz, c) in &x.writes {
                let old = s.r[g];
                let v = if rep && old.tainted(regs) {
                    Sv::T(old.flags(dregs))
                } else if td {
                    Sv::T(data.flags(dregs))
                } else {
                    Sv::Top
                };
                nc_set(s, g, sz, v, c, regs, dregs);
            }
        }
    }
    let pre_const = |g: usize| match pre_r[g] {
        Sv::Const(c) => Some(c),
        _ => None,
    };
    update_sw_core(ctx, &mut s.sw, &pre_const, x);
    Some(())
}

/// Decode one instruction at `pc` strictly within `[pc, max_end)`, supporting
/// both full-image slices and page-safe `read_mem` callbacks.
fn nc_decode_at(ctx: &Ctx<'_, '_>, pc: u64, max_end: u64) -> Option<Instruction> {
    if pc >= max_end {
        return None;
    }
    let avail = (max_end - pc).min(15) as usize;
    if !ctx.inp.bytes.is_empty() {
        let off = usize::try_from(pc.checked_sub(ctx.inp.base)?).ok()?;
        let end = off.checked_add(avail)?.min(ctx.inp.bytes.len());
        let code = ctx.inp.bytes.get(off..end)?;
        if code.is_empty() {
            return None;
        }
        let i = Decoder::with_ip(64, code, pc, DecoderOptions::NONE).decode();
        return (!i.is_invalid() && pc.checked_add(i.len() as u64)? <= max_end).then_some(i);
    }
    let mut buf = [0u8; 15];
    let mut len = avail;
    if !ctx.read_at(pc, &mut buf[..len]) {
        let page_rem = (4096 - (pc & 4095)) as usize;
        len = len.min(page_rem);
        if len == 0 || !ctx.read_at(pc, &mut buf[..len]) {
            return None;
        }
    }
    let i = Decoder::with_ip(64, &buf[..len], pc, DecoderOptions::NONE).decode();
    (!i.is_invalid() && pc.checked_add(i.len() as u64)? <= max_end).then_some(i)
}

impl Ctx<'_, '_> {
    /// Entry point from the caller's `step()` at a `call target` with tainted args
    /// or live own-frame pointer slots.
    #[inline(never)]
    fn local_nocap(&mut self, st: &St, target: u64) -> Option<NoCap> {
        if self.resolve_callee.is_none() || target == self.inp.entry {
            return None;
        }
        let mut regs = 0u16;
        for g in 0..16 {
            if g != RSP && st.r[g].tainted() {
                regs |= 1u16 << g;
            }
        }
        let mut stack = 0u32;
        for idx in 0..st.slot_len as usize {
            let sa = st.slot_anc[idx];
            let eo = st.slots[idx].0;
            if !slot_live_above_rsp_with(self.align, st.rsp_anc, st.rsp, sa, eo) {
                continue;
            }
            if sa == st.rsp_anc && eo >= st.rsp && (eo - st.rsp) % 8 == 0 {
                let k = (eo - st.rsp) / 8;
                if k < 32 {
                    if stack != NC_ALL_STACK {
                        stack |= 1u32 << k;
                    }
                } else {
                    stack = NC_ALL_STACK;
                }
            } else {
                stack = NC_ALL_STACK;
            }
        }
        let clean_stack = st.slot_len == 0;
        let dirty_regs = if st.slot_len > 0 { regs } else { 0 };
        let key = NcKey {
            target,
            regs,
            dirty_regs,
            stack,
            clean_stack,
        };
        self.nocap(key, 0, 0)
    }

    #[inline(never)]
    fn nocap(&mut self, key: NcKey, depth: u32, tramp: u32) -> Option<NoCap> {
        if let Some(&cached) = self.ncs.get(&key) {
            return cached;
        }
        if depth > NC_DEPTH || self.nc_budget == 0 {
            return None;
        }
        self.nc_budget -= 1;
        // Recursion guard: cycles on the same `(target, taint)` fail cleanly.
        self.ncs.insert(key, None);
        let res = self.nc_walk(key, depth, tramp);
        self.ncs.insert(key, res);
        res
    }

    #[inline(never)]
    fn nc_walk(&mut self, key: NcKey, depth: u32, tramp: u32) -> Option<NoCap> {
        let resolve = self.resolve_callee?;
        let callee_kind = resolve(key.target)?;
        let t = key.target;
        let regs = key.regs & !(1u16 << RSP);
        let is_leaf = matches!(callee_kind, LocalCallee::Leaf { .. });

        let mut callee_ranges: Vec<(u64, u64)> = Vec::new();
        let (prim_begin, leaf_bounds) = match callee_kind {
            LocalCallee::Pdata { begin, end } => {
                callee_ranges.push((begin, end));
                (Some(begin), None)
            }
            LocalCallee::Leaf { sec_start, sec_end } => (None, Some((sec_start, sec_end))),
        };

        let mut states: BTreeMap<u64, Box<Ns>> = BTreeMap::new();
        states.insert(t, Ns::new_entry());
        let mut work: Vec<u64> = vec![t];
        let mut s = Ns::new_entry();
        let mut out: Option<NoCap> = None;
        let mut steps = 0usize;
        let mut fac = InstructionInfoFactory::new();

        while let Some(pc) = work.pop() {
            steps += 1;
            if steps > NC_MAX_STEPS {
                return None;
            }
            s.copy_from(states.get(&pc)?);
            let max_end = if let Some((_, sec_end)) = leaf_bounds {
                sec_end
            } else {
                callee_ranges
                    .iter()
                    .find(|&&(a, b)| pc >= a && pc < b)
                    .map(|&(_, b)| b)?
            };
            let i = nc_decode_at(self, pc, max_end)?;
            let next = i.next_ip();
            let x = prepare(i, &mut fac);
            let m = i.mnemonic();

            // Never allow syscalls inside a nocapture callee.
            if matches!(m, Mnemonic::Syscall | Mnemonic::Sysenter) {
                return None;
            }

            let mut succ_one: Option<u64> = None;
            let mut succ_extra: Vec<(u64, Box<Ns>)> = Vec::new();
            let mut succ_switch: Vec<u64> = Vec::new();
            match i.flow_control() {
                FlowControl::Return => {
                    if m != Mnemonic::Ret || i.op_count() != 0 || s.rsp != 0 {
                        return None;
                    }
                    nc_exit(&mut out, &s.r, regs, s.touched_home, s.tainted_home)?;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    if is_leaf || m != Mnemonic::Call {
                        return None;
                    }
                    let c = match i.op0_kind() {
                        OpKind::NearBranch64 => Some(Callee::Direct(i.near_branch_target())),
                        OpKind::Memory if i.is_ip_rel_memory_operand() => {
                            Some(Callee::Slot(i.ip_rel_memory_address()))
                        }
                        _ => None,
                    };
                    let known = c.is_some_and(|cc| (self.inp.nocapture)(cc));
                    let max4 =
                        !known && c.is_some_and(|cc| self.inp.max4_arg.is_some_and(|f| f(cc)));
                    let a = nc_args(&s, key, regs, s.rsp);
                    // Under Win64 ABI (same assumption as top-level `escape.rs`), a call with
                    // ZERO tainted volatile GPRs (`rax, rcx, rdx, r8..r11`), ZERO tainted
                    // outgoing stack slots (`a.sm == 0`, or clean shadow space for frozen
                    // `<= 4`-arg imports), a non-tainted call target, and private shadow space
                    // (`s.rsp <= -32`) cannot observe any caller frame pointer.
                    let target_clean = match i.op0_kind() {
                        OpKind::NearBranch64 => true,
                        OpKind::Register => {
                            gpr(i.op0_register()).is_some_and(|g| !s.get(g).tainted(regs))
                        }
                        OpKind::Memory => x.mem.iter().all(|mm| {
                            !is_read(mm.access) || nc_addr(&s, mm, key, regs) == Na::Other
                        }),
                        _ => false,
                    };
                    let shadow_clean = a.sm != NC_ALL_STACK && (a.sm & 0xf) == 0;
                    let abi_clean_call = (a.rm & VOLATILE_MASK) == 0
                        && (a.sm == 0 || (max4 && shadow_clean))
                        && s.rsp <= -32
                        && target_clean;
                    if known {
                        // All Win64 `NOCAPTURE_IMPORTS` take <= 3 register args (`rcx/rdx/r8`).
                        let reg_own = CALL_ARGS.iter().any(|&g| s.r[g].own());
                        let reg_dirty = (a.dirty_rm & CALL_ARGS_MASK) != 0;
                        let reg_tainted = (a.rm & CALL_ARGS_MASK) != 0;
                        if reg_dirty || (reg_own && a.own_tainted) {
                            return None;
                        }
                        s.sw.cmp = None;
                        for g in VOLATILE {
                            s.r[g] = Sv::Top;
                            s.sw.v[g] = SwVal::None;
                        }
                        s.r[RAX] = if reg_tainted {
                            Sv::T(if reg_own { SV_OWN } else { 0 })
                        } else {
                            Sv::Top
                        };
                        if reg_own {
                            nc_degrade(&mut s, regs, key.dirty_regs);
                        }
                    } else if abi_clean_call {
                        if let Some(Callee::Direct(tc)) = c
                            && (tc == t || tc == next || tc == self.inp.entry)
                        {
                            return None;
                        }
                        s.sw.cmp = None;
                        for g in VOLATILE {
                            s.r[g] = Sv::Top;
                            s.sw.v[g] = SwVal::None;
                        }
                        let lo = s.rsp as i64;
                        nc_clear_range(&mut s, regs, key.dirty_regs, lo, lo + 32);
                        if (a.rm & CALLEE_SAVED_MASK) != 0 {
                            let tf = if (a.dirty_rm & CALLEE_SAVED_MASK) != 0 {
                                SV_DIRTY
                            } else {
                                0
                            };
                            for k in 0..4i32 {
                                s.put(s.rsp + k * 8, Sv::T(tf))?;
                            }
                        }
                    } else if let Some(Callee::Direct(tc)) = c {
                        if tc == t || tc == next || tc == self.inp.entry {
                            return None;
                        }
                        let k2 = NcKey {
                            target: tc,
                            regs: a.rm,
                            dirty_regs: a.dirty_rm,
                            stack: a.sm,
                            clean_stack: a.clean_sm,
                        };
                        let ns = self.nocap(k2, depth + 1, 0)?;
                        let pre_r = s.r;
                        let out_f = (if a.own { SV_OWN } else { 0 })
                            | (if a.dirty_rm != 0 || !a.clean_sm || (a.own && a.own_tainted) {
                                SV_DIRTY
                            } else {
                                0
                            });
                        s.sw.cmp = None;
                        for g in 0..16 {
                            if g != RSP {
                                match ns.exit[g] {
                                    Exit::Top => {
                                        s.r[g] = Sv::Top;
                                        s.sw.v[g] = SwVal::None;
                                    }
                                    Exit::In(h) if (h as usize) != RSP => {
                                        let h = h as usize;
                                        s.r[g] = pre_r[h];
                                        if h != g {
                                            s.sw.v[g] = SwVal::None;
                                        }
                                    }
                                    _ => {
                                        s.r[g] = Sv::T(out_f);
                                        s.sw.v[g] = SwVal::None;
                                    }
                                }
                            }
                        }
                        if a.own {
                            nc_degrade(&mut s, regs, key.dirty_regs);
                        }
                        if ns.touched_home || ns.tainted_home {
                            if s.rsp > -32 {
                                return None;
                            }
                            let lo = s.rsp as i64;
                            nc_clear_range(&mut s, regs, key.dirty_regs, lo, lo + 32);
                            if ns.tainted_home || (a.rm & CALLEE_SAVED_MASK) != 0 {
                                let tf =
                                    if a.dirty_rm != 0 || !a.clean_sm || (a.own && a.own_tainted) {
                                        SV_DIRTY
                                    } else {
                                        0
                                    };
                                for k in 0..4i32 {
                                    s.put(s.rsp + k * 8, Sv::T(tf))?;
                                }
                            }
                        }
                    } else {
                        // Tainted args to unknown IAT / indirect call: reject.
                        return None;
                    }
                    // Callee stack usage below `s.rsp` clobbers any non-tainted slots there.
                    let cur_rsp = s.rsp;
                    s.slots
                        .retain(|&(eo, ev)| eo >= cur_rsp || ev.tainted(regs));
                    // Continue after call if `next` is inside callee's bounds (noreturn
                    // call at the end of a `.pdata` range stops this path cleanly).
                    let next_in = if let Some(pb) = prim_begin {
                        if callee_ranges.iter().any(|&(a, b)| next >= a && next < b) {
                            true
                        } else if let Some(find_frag) = self.find_callee_frag
                            && callee_ranges.len() < NC_MAX_FRAGS
                            && let Some((fb, fe)) = find_frag(pb, next)
                            && next >= fb
                            && next < fe
                        {
                            callee_ranges.push((fb, fe));
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if next_in {
                        succ_one = Some(next);
                    }
                }
                FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
                    if !matches!(
                        i.op0_kind(),
                        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                    ) {
                        return None;
                    }
                    let tg = i.near_branch_target();
                    let is_internal = if let Some(pb) = prim_begin {
                        if callee_ranges.iter().any(|&(a, b)| tg >= a && tg < b) {
                            true
                        } else if let Some(find_frag) = self.find_callee_frag
                            && callee_ranges.len() < NC_MAX_FRAGS
                            && let Some((fb, fe)) = find_frag(pb, tg)
                            && tg >= fb
                            && tg < fe
                        {
                            callee_ranges.push((fb, fe));
                            true
                        } else {
                            false
                        }
                    } else if let Some((sec_start, sec_end)) = leaf_bounds {
                        let is_trampoline = pc == t
                            && steps == 1
                            && i.flow_control() == FlowControl::UnconditionalBranch;
                        if is_trampoline && (self.inp.nocapture)(Callee::Direct(tg)) {
                            false
                        } else {
                            tg >= sec_start
                                && tg < sec_end
                                && tg.abs_diff(t) <= NC_LEAF_SPAN
                                && matches!(resolve(tg), Some(LocalCallee::Leaf { .. }))
                        }
                    } else {
                        false
                    };

                    if !is_internal {
                        // Tail call out of this callee.
                        if s.rsp != 0 {
                            return None;
                        }
                        if (self.inp.nocapture)(Callee::Direct(tg)) {
                            let a = nc_args(&s, key, regs, 8);
                            let reg_own = CALL_ARGS.iter().any(|&g| s.r[g].own());
                            let reg_dirty = (a.dirty_rm & CALL_ARGS_MASK) != 0;
                            let reg_tainted = (a.rm & CALL_ARGS_MASK) != 0;
                            if reg_dirty || (reg_own && a.own_tainted) {
                                return None;
                            }
                            let mut r = s.r;
                            for g in VOLATILE {
                                r[g] = Sv::Top;
                            }
                            r[RAX] = if reg_tainted {
                                Sv::T(if reg_own { SV_OWN } else { 0 })
                            } else {
                                Sv::Top
                            };
                            nc_exit(&mut out, &r, regs, s.touched_home, s.tainted_home)?;
                        } else {
                            if tg == t || tg == self.inp.entry {
                                return None;
                            }
                            let a = nc_args(&s, key, regs, 8);
                            if (a.rm & VOLATILE_MASK) == 0 && a.sm == 0 {
                                // Clean Win64 tail call: zero tainted volatile/stack args.
                                let mut r = s.r;
                                for g in VOLATILE {
                                    r[g] = Sv::Top;
                                }
                                let th = s.tainted_home || (a.rm & CALLEE_SAVED_MASK) != 0;
                                nc_exit(&mut out, &r, regs, true, th)?;
                            } else {
                                let is_tramp = pc == t
                                    && steps == 1
                                    && i.flow_control() == FlowControl::UnconditionalBranch
                                    && tramp < NC_TRAMPOLINE_HOPS;
                                let (nd, nt) = if is_tramp {
                                    (depth, tramp + 1)
                                } else {
                                    (depth + 1, 0)
                                };
                                let k2 = NcKey {
                                    target: tg,
                                    regs: a.rm,
                                    dirty_regs: a.dirty_rm,
                                    stack: a.sm,
                                    clean_stack: a.clean_sm,
                                };
                                let ns = self.nocap(k2, nd, nt)?;
                                let out_f = (if a.own { SV_OWN } else { 0 })
                                    | (if a.dirty_rm != 0 || !a.clean_sm || (a.own && a.own_tainted)
                                    {
                                        SV_DIRTY
                                    } else {
                                        0
                                    });
                                let mut r = [Sv::Top; 16];
                                for (g, slot) in r.iter_mut().enumerate() {
                                    if g != RSP {
                                        *slot = match ns.exit[g] {
                                            Exit::Top => Sv::Top,
                                            Exit::In(h) if (h as usize) != RSP => s.get(h as usize),
                                            _ => Sv::T(out_f),
                                        };
                                    }
                                }
                                nc_exit(
                                    &mut out,
                                    &r,
                                    regs,
                                    s.touched_home || ns.touched_home,
                                    s.tainted_home || ns.tainted_home,
                                )?;
                            }
                        }
                    }

                    if i.flow_control() == FlowControl::ConditionalBranch {
                        if x.writes.iter().any(|w| w.0 == 1) {
                            let v = s.r[1];
                            s.r[1] = if v.tainted(regs) {
                                Sv::T(v.flags(key.dirty_regs))
                            } else {
                                Sv::Top
                            };
                            s.sw.v[1] = SwVal::None;
                            if s.sw.cmp.is_some_and(|c| c.reg == 1) {
                                s.sw.cmp = None;
                            }
                        }
                        let get_c = |g: usize| match s.r[g] {
                            Sv::Const(c) => Some(c),
                            _ => None,
                        };
                        if is_internal {
                            let mut taken_s = s.clone_boxed();
                            taken_s.sw.apply_branch(m, true, get_c);
                            succ_extra.push((tg, taken_s));
                        } else {
                            // Tail call on taken branch already folded into `out` above.
                        }
                        s.sw.apply_branch(m, false, get_c);
                        succ_one = Some(next);
                    } else if is_internal {
                        succ_one = Some(tg);
                    }
                }
                FlowControl::IndirectBranch => {
                    // 1. Bounded read-only switch table strictly inside this callee.
                    let sw_targets = {
                        let pre_const = |g: usize| match s.r[g] {
                            Sv::Const(c) => Some(c),
                            _ => None,
                        };
                        resolve_switch_sw(
                            self,
                            &s.sw,
                            &pre_const,
                            &i,
                            NC_MAX_SWITCH_ENTRIES,
                            |c, tg| {
                                if let Some(pb) = prim_begin {
                                    if callee_ranges.iter().any(|&(a, b)| tg >= a && tg < b) {
                                        true
                                    } else if let Some(find_frag) = c.find_callee_frag
                                        && callee_ranges.len() < NC_MAX_FRAGS
                                        && let Some((fb, fe)) = find_frag(pb, tg)
                                        && tg >= fb
                                        && tg < fe
                                    {
                                        callee_ranges.push((fb, fe));
                                        true
                                    } else {
                                        false
                                    }
                                } else if let Some((sec_start, sec_end)) = leaf_bounds {
                                    tg >= sec_start
                                        && tg < sec_end
                                        && tg.abs_diff(t) <= NC_LEAF_SPAN
                                        && matches!(resolve(tg), Some(LocalCallee::Leaf { .. }))
                                } else {
                                    false
                                }
                            },
                        )
                    };
                    if let Some(targets) = sw_targets {
                        succ_switch = targets;
                    } else {
                        // 2. Tail jump to an IAT slot `jmp [rip + disp]`: allowed if known
                        // nocapture (with guards) OR if all volatile/stack args are clean.
                        if i.op0_kind() != OpKind::Memory
                            || !i.is_ip_rel_memory_operand()
                            || s.rsp != 0
                        {
                            return None;
                        }
                        let a = nc_args(&s, key, regs, 8);
                        if (self.inp.nocapture)(Callee::Slot(i.ip_rel_memory_address())) {
                            let reg_own = CALL_ARGS.iter().any(|&g| s.r[g].own());
                            let reg_dirty = (a.dirty_rm & CALL_ARGS_MASK) != 0;
                            let reg_tainted = (a.rm & CALL_ARGS_MASK) != 0;
                            if reg_dirty || (reg_own && a.own_tainted) {
                                return None;
                            }
                            let mut r = s.r;
                            for g in VOLATILE {
                                r[g] = Sv::Top;
                            }
                            r[RAX] = if reg_tainted {
                                Sv::T(if reg_own { SV_OWN } else { 0 })
                            } else {
                                Sv::Top
                            };
                            nc_exit(&mut out, &r, regs, s.touched_home, s.tainted_home)?;
                        } else if (a.rm & VOLATILE_MASK) == 0 && a.sm == 0 {
                            let mut r = s.r;
                            for g in VOLATILE {
                                r[g] = Sv::Top;
                            }
                            let th = s.tainted_home || (a.rm & CALLEE_SAVED_MASK) != 0;
                            nc_exit(&mut out, &r, regs, true, th)?;
                        } else {
                            return None;
                        }
                    }
                }
                FlowControl::Interrupt | FlowControl::Exception => {
                    let stop = matches!(
                        m,
                        Mnemonic::Int3
                            | Mnemonic::Int1
                            | Mnemonic::Ud0
                            | Mnemonic::Ud1
                            | Mnemonic::Ud2
                    ) || (m == Mnemonic::Int && i.immediate8() == 0x29);
                    if !stop {
                        return None;
                    }
                }
                FlowControl::Next => {
                    if m != Mnemonic::Hlt {
                        nc_step(self, &mut s, &x, key, regs)?;
                        succ_one = Some(next);
                    }
                }
                FlowControl::XbeginXabortXend => return None,
            }

            let mut enqueue = |n: u64, edge: &Ns| -> Option<()> {
                if let Some((sec_start, sec_end)) = leaf_bounds
                    && (n < sec_start
                        || n >= sec_end
                        || n.abs_diff(t) > NC_LEAF_SPAN
                        || (!states.contains_key(&n)
                            && !matches!(resolve(n), Some(LocalCallee::Leaf { .. }))))
                {
                    return None;
                }
                match states.get_mut(&n) {
                    None => {
                        if states.len() >= NC_MAX_INSTS {
                            return None;
                        }
                        states.insert(n, edge.clone_boxed());
                        work.push(n);
                    }
                    Some(o) => {
                        if o.merge(edge, regs, key.dirty_regs)? {
                            work.push(n);
                        }
                    }
                }
                Some(())
            };
            if let Some(n) = succ_one {
                enqueue(n, &s)?;
            }
            for (n, edge) in succ_extra {
                enqueue(n, &edge)?;
            }
            for n in succ_switch {
                enqueue(n, &s)?;
            }
        }
        out
    }
}
