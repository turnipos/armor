//! The shared code cache and the dispatcher (spec §3).
//!
//! - Code lives in arenas, bump-allocated; one is active. A full flush
//!   retires it, switches to a free one and reuses it only after every
//!   thread in simulation has acked (§3.6).
//! - Each region is a zero-header hot block `[prologue 8..28 B][hot code]`
//!   (with `entry` 8-byte aligned) and a cold part (stubs, traps, fault
//!   recovery, IC literals and miss stubs, optional 8-byte cold FP-arming
//!   stub, the prologue's slow path; see [`armor_core::backend::Compiled`]).
//!   docs/ARCHITECTURE.md. An arena is cut into 1 MiB windows:
//!   hot blocks pack up from a window's start, cold parts down from its end,
//!   so hot code stays dense and every branch between a region's two parts
//!   stays in `b.cond`/`cbz`/`adr` range. [`ArenaIndex`] holds each slot's
//!   block offset and [`RegionInfo`] pointer (with `pub_seq`/`reused` inside
//!   [`RegionInfo`]), so fault handlers map a host pc lock-free with zero hot
//!   header bytes in executable memory.
//! - Lookups: per-thread L1 (glue probes it inline for indirect exits),
//!   shared L2 ([`crate::l2`]), then compile. Writers hold `CodeLock`.
//! - Lock order: `ThreadLock → CodeLock` (I11). Every spin is an ack-only
//!   wait (§5.5).

use crate::glue::{self, FP_CHECK_BYTES, FpPrologue, Glue, poll_back, prologue_len_for};
use crate::host::{BarrierMode, CodeMem, Host, HostError, MemInfo, Prot};
use crate::l2::{EMPTY, Table};
use crate::rt::{
    DEV_TIMEOUT, DOORBELL, FLUSH, FP_ARMED_BIT, FP_ARMED_LIVE, FP_ARMED_X87, INEXACT_BIT, ISB_REQ,
    L2_QUIESCE, RAS_RESET, W_ACK_EPOCH, W_ENTERED_EPOCH, W_GLUE_CALL, W_GLUE_POLL, W_GLUE_RAS_PUSH,
    W_GLUE_RET, W_IN_SIM, W_INEXACT, W_ISB_SEQ, W_POLL, W_RAS_EPOCH, W_XPWL, ZERO_XPWL, isb, word,
};
use crate::sync::{Guard, SpinLock};
use crate::thread::{L1Entry, Thread, l1_of, l1_set_index, pop_ras_if, reset_ras};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;
use armor_core::state::{CpuState, Reason};
use armor_core::{Error, MXCSR_ALL_MASKED, Mode, Options, mxcsr_masks_of};
use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};

/// Bytes before a region's prologue (zero: metadata lives in [`ArenaIndex`] / [`RegionInfo`],
/// with an 8-byte cold `RegionInfo` pointer immediately after `slow_stub` for O(1) lookup).
pub const HEADER: usize = 0;
/// Cold 8-byte `*const RegionInfo` pointer stored immediately after `slow_stub`.
const COLD_INFO_BYTES: usize = 8;

/// The [`RegionInfo`] of the published region entered at `entry`, resolved in
/// O(1) with zero hot-header bytes by decoding `poll_entry`'s `cbnz x16, slow`
/// (at `entry - 4` without FP, `entry - 12` with FP) and reading the 8-byte
/// cold pointer stored right after `slow_stub`.
///
/// # Safety
/// `entry` is the entry of a region published in a live arena whose slab
/// outlives `'a`.
unsafe fn info_at<'a>(entry: u64) -> &'a RegionInfo {
    // SAFETY: `entry - 4` is the prologue's final word; if it is `cbz w16`
    // (`fp_entry`), `poll_entry`'s `cbnz x16, slow` sits 8 bytes earlier.
    // A published prologue and its cold `slow_stub` pointer never change.
    unsafe {
        let last = *((entry - 4) as *const u32);
        let (cbnz_pc, cbnz_w) = if glue::prologue_uses_fp(last) {
            (entry - 12, *((entry - 12) as *const u32))
        } else {
            (entry - 4, last)
        };
        let rel = ((((cbnz_w >> 5) & 0x7_ffff) as i32) << 13 >> 13) as i64 * 4;
        let slow = cbnz_pc.wrapping_add(rel as u64);
        let ptr = ((slow + glue::SLOW_STUB as u64) as *const u64).read_unaligned();
        &*(ptr as *const RegionInfo)
    }
}
/// Most guest bytes one region covers (64 instructions × 15 bytes).
pub const MAX_GUEST: u64 = 1024;
/// Fixed 4 KiB guest page size for [`Inner::by_guest`] page-bucket indexing.
const GUEST_PAGE: u64 = 4096;
const GUEST_PAGE_MASK: u64 = !(GUEST_PAGE - 1);

/// EFLAGS.TF in `CpuState::eflags_sys`.
pub const EFLAGS_TF: u32 = 1 << 8;

/// Region-key bit above the six MXCSR mask bits: a one-instruction region
/// compiled while TF is set. Any key other than `MXCSR_ALL_MASKED` lives in
/// the `unmasked` side map, never links, fills L1 or pushes RAS, and leaves
/// through the dispatcher on every exit, which is what single-step needs.
const STEP_KEY: u8 = 0x40;
const GLUE_AREA: usize = 4096;
/// Hot/cold window: a region's hot block and cold part lie in one window
/// (counted from the arena base), so the branches between them (`b.cond`,
/// `cbz`, `adr`, `ldr` literal: ±1 MiB) always reach.
pub const WINDOW: usize = 1 << 20;

/// Band size covered by each branch-veneer island (250 MiB < 2 × 128 MiB).
const ISLAND_SPAN: usize = 250 << 20;
/// Offset of an island from its band's start (125 MiB: max reach to/from any
/// byte in `[band_start, band_start + ISLAND_SPAN)` is ±127 MiB < ±128 MiB).
const ISLAND_MID: usize = 125 << 20;
/// Reserved size of each island (2 MiB, window-aligned).
const ISLAND_SIZE: usize = 2 << 20;
/// Persistent non-discarded prefix of every 2 MiB island (256 KiB, page-aligned):
/// holds the 128-byte island header plus persistent 128-byte direct ARM64EC
/// entry-thunk stubs (never discarded by `flush_st`, safe across `W_IN_SIM = 0`
/// and SEH unwind).
const PERSIST_EC_BYTES: usize = 256 << 10;
/// Fixed glue-trampoline header at the start of every island:
///   +0:   16-byte `arm_fp` trampoline (`ldr x16, .+8; br x16; .quad glue.arm_fp`)
///   +16:  16-byte `indirect_exit` / `l2_probe` trampoline (`ldr x30, .+8; br x30; .quad ...`)
///   +32:  16-byte `arm_x87` trampoline (`ldr x16, .+8; br x16; .quad glue.arm_x87`)
///   +48:  16-byte `ras_push` trampoline (`ldr x16, .+8; br x16; .quad glue.ras_push`)
///   +64:  16-byte `ret` trampoline (`ldr x30, .+8; br x30; .quad glue.ret`)
///   +80:  16-byte `ec_slow` trampoline (`ldr x30, .+8; br x30; .quad armor_ec_fast_exit`)
///   +96:  16-byte `ec_late` trampoline (`ldr x17, .+8; br x17; .quad armor_ec_late`)
///   +112: 8-byte `armor_x64_ret` literal (+8-byte pad; keeps `ISLAND_HDR == 128`)
const ISLAND_CORE_HDR: usize = 80;
const ISLAND_HDR: usize = 128;
const ISLAND_ARM_FP_OFF: u64 = 0;
const ISLAND_INDIRECT_EXIT_OFF: u64 = 16;
const ISLAND_ARM_X87_OFF: u64 = 32;
const ISLAND_RAS_PUSH_OFF: u64 = 48;
const ISLAND_RET_OFF: u64 = 64;
const ISLAND_EC_SLOW_OFF: u64 = 80;
const ISLAND_EC_LATE_OFF: u64 = 96;
const ISLAND_EC_X64_RET_OFF: u64 = 112;

fn island_count(arena_size: usize) -> usize {
    if arena_size < (128 << 20) {
        0
    } else {
        arena_size.div_ceil(ISLAND_SPAN)
    }
}

fn island_range(idx: usize, arena_size: usize) -> (usize, usize) {
    let ideal = idx * ISLAND_SPAN + ISLAND_MID;
    let raw = if ideal + ISLAND_SIZE <= arena_size {
        ideal
    } else {
        arena_size.saturating_sub(ISLAND_SIZE)
    };
    let start = (raw / WINDOW) * WINDOW;
    (start, (start + ISLAND_SIZE).min(arena_size))
}

fn island_for_off(off: usize, arena_size: usize) -> Option<usize> {
    let n = island_count(arena_size);
    if n == 0 {
        None
    } else {
        Some((off / ISLAND_SPAN).min(n - 1))
    }
}

fn island_end_containing(off: usize, arena_size: usize) -> Option<usize> {
    for idx in 0..island_count(arena_size) {
        let (s, e) = island_range(idx, arena_size);
        if off >= s && off < e {
            return Some(e);
        }
    }
    None
}

fn island_end_overlapping(off: usize, len: usize, arena_size: usize) -> Option<usize> {
    let end = off.saturating_add(len);
    for idx in 0..island_count(arena_size) {
        let (s, e) = island_range(idx, arena_size);
        if off < e && end > s {
            return Some(e);
        }
    }
    None
}

/// Max guest bytes read by same-page cold-target dead-flag lookahead
/// (`quick_entry_flags_live`) and the corresponding lower-bound widening on
/// exact-range `flag_deps_by_target` invalidations.
const COLD_FLAG_LOOKAHEAD: usize = 48;
/// Minimum hot bytes published in the active arena before Stage-1 post-warmup
/// dead-code arena compaction can trigger (`24 MiB`; smaller games never flush early).
const COMPACT_MIN_HOT_BYTES: u64 = 24 << 20;
/// Quiet window after the last Checked page clears before arena compaction may
/// trigger, avoiding mid-warmup churn while JIT pages are still promoting/demoting.
const COMPACT_QUIET_AFTER_CHECKED_NS: u64 = 2_000_000_000;
/// Hard lifetime cap on automatic post-warmup arena compactions:
/// Stage 1 (`done == 0`, `>= 1x` threshold) after initial startup/JIT warmup, and
/// Stage 2 (`done == 1`, `>= 2x` threshold, e.g. `48 MiB`) after world/level load.
const MAX_COMPACTIONS: u8 = 2;
/// Minimum cooldown between Stage 1 and Stage 2 arena compactions (30 s).
const COMPACT_STAGE2_COOLDOWN_NS: u64 = 30_000_000_000;
/// Quiet window since the last `unlink_batch` before Stage 2 may trigger (3 s),
/// avoiding a flush while Mono/JIT is still actively unlinking pages.
const COMPACT_STAGE2_QUIET_UNLINK_NS: u64 = 3_000_000_000;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub arena_size: usize,
    pub arenas: usize,
    pub l2_log2: u32,
    pub max_threads: usize,
    pub opts: Options,
    /// Detect self-modifying code by holding guest-writable source pages
    /// read-only (spec §4). Off for hosts whose guest code doesn't live in
    /// guest memory (the oracle harness).
    pub smc: bool,
    /// Keep hardware FPSR live across translated-code entries/exits in masked
    /// mode and arm FPCR in-register via `glue.arm_fp` (Wine ARM64EC, §5b).
    pub live_fpsr: bool,
    /// ARM64EC boundary mode: host never clears hardware `FPSR` between runs,
    /// so internal `dispatch` turns may strip from `CpuState.mxcsr[5:0]` only
    /// the bits already mirrored in hardware `FPSR` (keeping `0x1f80` fast paths
    /// hot without dropping software `DE` or explicit `ldmxcsr` sticky bits).
    /// Must stay `false` on hosts that clear `FPSR` between runs (`armor-linux`,
    /// `armor-wow64`).
    pub live_fpsr_ec: bool,
    /// Enforce guest fuel limits in `glue::exit`, `glue::ret`, and `dispatch`.
    /// On for oracle/tests/tracing; off on production Wine where fuel is infinite.
    pub check_fuel: bool,
    /// Enable persistent per-PE-module `.armorcache` disk code caching via
    /// [`Host::cache_read`] / [`Host::cache_write_atomic`].
    pub disk_cache: bool,
    /// Enable lazy whole-function PE `.pdata` stack-escape proofs via
    /// [`Host::pdata_hints`] under `Policy::Proven`. Mixed into `.armorcache`
    /// validation keys so caches with/without `.pdata` proofs never mix.
    pub pdata_hints: bool,
    /// The host's `.pdata` proofs use the whole-frame escape model
    /// (`ARMOR_PDATA=whole`); only keys `.armorcache` files apart.
    pub pdata_whole: bool,
    /// Build/ABI tag mixed into `.armorcache` validation keys.
    pub build_tag: u64,
    /// Relax the unlisted accesses inside PE `/volatileMetadata` ranges under
    /// `Policy::Proven`, fencing the listed ones (FEX patch 0002 semantics).
    /// Enabled by default in frontend [`crate::knobs::Knobs`] under
    /// `Policy::Proven` (`ARMOR_VMETA=0` or `ARMOR_TSO=strict` disable it);
    /// `Config::default()` keeps it `false` (matches `Policy::Strict`). With
    /// it off [`Cache::add_pe_hints`] drops the metadata. Mixed into
    /// `.armorcache` validation keys.
    pub volatile_metadata: bool,
    /// `Mode::X86`: compile each region for the x87 `TOP` it is entered with
    /// (`Options::x87_top`, slots in `d8..d15`). Off (`ARMOR_X87_PIN=0`):
    /// every region keeps a dynamic `TOP` and goes through `CpuState.x87_st`.
    pub x87_pin: bool,
    /// Finish small (<= 8 byte) stores into code pages Armor holds read-only
    /// in the fault handler ([`Cache::on_patch_fault`]): the page stays
    /// protected, only the regions over the written bytes drop, and the
    /// write never scores toward `Checked` (JIT call-site patching, §4.2a).
    /// Off (`ARMOR_PATCH_SMC=0`): every such write takes `on_write_fault`.
    pub patch_smc: bool,
    /// Patch stores one page may take per `CHECKED_WINDOW_NS` (250 ms);
    /// past that it is hot SMC, not call-site patching, and its writes take
    /// the page path again (which promotes it to `Checked`). Default 64.
    pub patch_burst: u32,
    /// Give each Checked region without a CALL an inline byte check in its
    /// cold part (`checked_stub`) and let links, L1 and in-region loops
    /// enter it there instead of returning to the dispatcher on every entry
    /// (§4.1). Off (`ARMOR_CHECKED_INLINE=0`): every entry of a Checked
    /// region verifies its bytes in the dispatcher.
    pub checked_inline: bool,
    /// `ARMOR_STATS=1`: log [`Stats::line`] at most every 5 s while
    /// compiling and on `ProcessTerm` ([`Cache::log_stats`]).
    pub stats_log: bool,
    /// Dynamic single-thread TSO bypass (`ST-TSO`, `Policy::Proven` only):
    /// skip TSO barriers while `Host::os_thread_count() == Some(1)` and
    /// synchronously flush before a 2nd thread enters translated code. Never
    /// persisted to `.armorcache`. Default `false` here; frontends enable via
    /// `Knobs::st_tso`.
    pub st_tso: bool,
}

impl Default for Config {
    /// Spec §3.1: 4 × 32 MiB arenas, 2¹⁶-slot L2.
    fn default() -> Self {
        Config {
            arena_size: 32 << 20,
            arenas: 4,
            l2_log2: 16,
            max_threads: 4096,
            opts: Options::default(),
            smc: true,
            live_fpsr: false,
            live_fpsr_ec: false,
            check_fuel: true,
            disk_cache: false,
            pdata_hints: false,
            pdata_whole: false,
            build_tag: crate::diskcache::DEFAULT_BUILD_TAG,
            volatile_metadata: false,
            x87_pin: true,
            patch_smc: true,
            patch_burst: 64,
            checked_inline: true,
            stats_log: false,
            st_tso: false,
        }
    }
}

/// Why [`Cache::run`] returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// RIP reached the stop address.
    Done,
    /// Guest exception (or timeout) at `rip`; the thread's state is exact.
    Fault { reason: Reason, rip: u64 },
    /// The code at `pc` could not be translated (not a guest result).
    Translate { pc: u64, error: Error },
    /// RIP is host-native code ([`Host::is_native`], ARM64EC's EC code).
    Native { rip: u64 },
}

const RI_CHECKED: u8 = 1 << 0;
const RI_HAS_CALL: u8 = 1 << 1;
const RI_USES_FP: u8 = 1 << 2;

/// Monotonic ST-TSO -> MT transition states (`Cache::mt_state`).
const ST_ACTIVE: u8 = 0;
const MT_TRANSITIONING: u8 = 1;
const MT_READY: u8 = 2;

const TEB_IMMUTABLE: u8 = 0;
const TEB_FLUSHING: u8 = 1;
const TEB_DYNAMIC: u8 = 2;

/// Monotonic 32-bit wrap-guard state (`Cache::wrap_guard_state`):
/// `0 = WG_ACTIVE`, `1 = WG_FLUSHING`, `2 = WG_REVOKED` (sticky).
const WG_ACTIVE: u8 = 0;
const WG_FLUSHING: u8 = 1;
const WG_REVOKED: u8 = 2;
const RI_SETS_MXCSR: u8 = 1 << 3;
const RI_WIDE_TABLES: u8 = 1 << 4;
/// Dual-use bit (mutually exclusive on `RI_CHECKED`):
/// - When `RI_CHECKED != 0`: cold part ends with a [`glue::checked_stub`].
/// - When `RI_CHECKED == 0`: acyclic leaf/backward-direct region (`Compiled::skip_l1_poll`).
const RI_CHECK_OR_SKIP: u8 = 1 << 5;
const RI_NO_XPWL: u8 = 1 << 6;
const RI_PURE_X87: u8 = 1 << 7;
/// Every guest page covered by this region was non-writable `ReadExec` at
/// compile time (safe for cross-region `entry_flags_live` propagation).
const RI2_IMMUTABLE: u8 = 1 << 0;
/// Published into a reused arena (§3.6 step 6: readers must `isb` before running).
const RI2_REUSED: u8 = 1 << 1;
/// Region maps at most one distinct guest instruction (O(1) fast path for
/// [`RegionInfo::inst_count`], even when out-of-line slow paths repeat that PC).
const RI2_SINGLE_INST: u8 = 1 << 2;
/// 40-bit saturation sentinel for [`RegionInfo`]'s packed `pub_seq` (~1.1T publishes).
const PUB_SEQ_SAT: u64 = (1u64 << 40) - 1;

/// What a published region looks like; immutable until its arena is reused.
///
/// Allocated inline inside its arena's `MetaSlab` immediately followed by
/// `[pcs][faults][guest_bytes]` (addressed via `tail`, which retains full
/// provenance of the backing slab chunk). Stays 64 bytes (one cache line).
#[repr(C)]
#[derive(Debug)]
pub struct RegionInfo {
    pub guest: u64,
    pub entry: u64,
    /// End of the hot code (`entry` + [`armor_core::backend::Compiled::hot`]).
    pub end: u64,
    pub guest_len: u64,
    /// Pointer to the inline `[pcs][faults][extra_spans][guest_bytes]` tail in [`MetaSlab`].
    tail: *const u8,
    /// [`Self::cold`] `- entry` (the cold part always lies above the entry).
    cold_off: u32,
    /// Bytes of the cold part (cold code, IC-miss stubs, optional cold arm_fp, slow stub).
    cold_len: u32,
    /// Low 32 bits of the region's `pub_seq` (high 8 bits in `pub_seq_hi`).
    pub_seq_lo: u32,
    pcs_len: u16,
    faults_len: u16,
    guest_bytes_len: u16,
    /// High 8 bits of the region's 40-bit `pub_seq` (`PUB_SEQ_SAT` -> conservative `u64::MAX`).
    pub_seq_hi: u8,
    flags: u8,
    /// MXCSR exception-mask bits `[12:7]` this region was compiled for (`0x3f` = all masked).
    pub mxcsr_masks: u8,
    /// 1-hop local status-flag demand at region entry (6-bit `FlagSet` mask).
    entry_flags_live: u8,
    /// Number of non-contiguous extra guest spans `(guest_pc, guest_len)` in `tail`.
    extra_spans_len: u8,
    flags2: u8,
}

// SAFETY: `RegionInfo` and the slab tail addressed by `tail` are immutable once
// published until the owning `MetaSlab` is dropped after an ack round.
unsafe impl Send for RegionInfo {}
// SAFETY: as above.
unsafe impl Sync for RegionInfo {}

impl RegionInfo {
    /// Start address of this region's hot block (`entry - prologue_len_for`).
    pub fn block(&self) -> u64 {
        self.entry - prologue_len_for(self.uses_fp(), self.has_xpwl()) as u64
    }

    /// Host address of the cold part: offset `end - entry` of the region's
    /// code (`end` itself when the region is laid out in one piece).
    pub fn cold(&self) -> u64 {
        self.entry + self.cold_off as u64
    }

    /// End of the cold part.
    pub fn cold_end(&self) -> u64 {
        self.cold() + self.cold_len as u64
    }

    /// True if host address `pc` lies in this region's hot block or cold part.
    pub fn contains(&self, pc: u64) -> bool {
        (self.block()..self.end).contains(&pc) || (self.cold()..self.cold_end()).contains(&pc)
    }

    /// Offset in the region's code (as in `Compiled`) of the `len` bytes at
    /// host address `pc`, if they lie in its hot or its cold code.
    pub fn offset_of(&self, pc: u64, len: u64) -> Option<u32> {
        let hot = self.end - self.entry;
        let off = if pc >= self.entry && pc.checked_add(len)? <= self.end {
            pc - self.entry
        } else if pc >= self.cold() && pc.checked_add(len)? <= self.cold_end() {
            hot + (pc - self.cold())
        } else {
            return None;
        };
        u32::try_from(off).ok()
    }

    /// Host address of offset `off` in the region's code.
    pub fn addr_of(&self, off: u32) -> u64 {
        let hot = self.end - self.entry;
        if (off as u64) < hot {
            self.entry + off as u64
        } else {
            self.cold() + (off as u64 - hot)
        }
    }

    /// Covers at least one Checked (hot-written) page (§4.1): never linked or
    /// cached in L1; verified against [`Self::guest_bytes`] on each dispatch.
    pub fn checked(&self) -> bool {
        self.flags & RI_CHECKED != 0
    }

    /// A Checked region's polling inline byte check (`check_poll_entry` of
    /// [`glue::checked_stub`], the end of its cold part): backward links, L1,
    /// IC, and loop yields enter it here (checking `W_POLL`/`W_XPWL`,
    /// `CHK_COUNT`, and all guest bytes). `None` for other regions and for
    /// Checked ones without one (a CALL, too many bytes, `ARMOR_CHECKED_INLINE=0`).
    pub fn check_entry(&self) -> Option<u64> {
        (self.checked() && self.flags & RI_CHECK_OR_SKIP != 0).then(|| {
            self.cold_end()
                - glue::checked_stub_code_len(self.guest_bytes_len as usize, self.has_xpwl()) as u64
        })
    }

    /// Forward-link entry (`check_fwd_entry`) of a Checked region's
    /// [`glue::checked_stub`]: skips `W_POLL`/`W_XPWL` and `CHK_COUNT` while
    /// still verifying all guest bytes before branching to `fp_entry`. Used
    /// exclusively for forward direct links (`dst_guest > src_guest`).
    pub fn check_fwd_entry(&self) -> Option<u64> {
        self.check_entry()
            .map(|poll| poll + glue::checked_stub_fwd_offset(self.has_xpwl()) as u64)
    }

    /// Acyclic leaf/backward-direct region safe to skip `poll_entry` on L1 / IC entry.
    pub fn skip_l1_poll(&self) -> bool {
        !self.checked() && self.flags & RI_CHECK_OR_SKIP != 0
    }

    /// Where L1 maps this region's guest address: `fp_entry` for acyclic
    /// `skip_l1_poll` leaves, `poll_entry` for general regions, or a Checked
    /// region's [`Self::check_entry`]. `None`: never in L1.
    pub fn l1_host(&self) -> Option<u64> {
        if self.checked() {
            self.check_entry()
        } else if self.skip_l1_poll() {
            Some(self.fp_entry())
        } else {
            Some(self.poll_entry())
        }
    }

    /// Contains a guest CALL (used to suppress RAS pushes for Checked regions).
    pub fn has_call(&self) -> bool {
        self.flags & RI_HAS_CALL != 0
    }

    /// Uses ARM64 SIMD/FP or FPCR/FPSR instructions (needs guest FPCR armed, §5b).
    pub fn uses_fp(&self) -> bool {
        self.flags & RI_USES_FP != 0
    }

    /// Pure x87 FP region using runtime-managed lazy x87 FPCR/FPSR mode (`OFF_X87_ARMED`).
    pub fn pure_x87(&self) -> bool {
        self.flags & RI_PURE_X87 != 0
    }

    /// True when every source page of this region was non-writable `ReadExec`
    /// at compile time (safe to propagate `entry_flags_live` to callers).
    pub fn immutable(&self) -> bool {
        self.flags2 & RI2_IMMUTABLE != 0
    }

    /// Writes FPCR (`LDMXCSR` / `FXRSTOR`): never direct-linked out so the
    /// dispatcher re-checks `mxcsr_masks` after a mask change.
    pub fn sets_mxcsr(&self) -> bool {
        self.flags & RI_SETS_MXCSR != 0
    }

    fn wide_tables(&self) -> bool {
        self.flags & RI_WIDE_TABLES != 0
    }

    /// Number of distinct guest instructions mapped in this region's `pcs` table.
    pub fn inst_count(&self) -> usize {
        if self.pcs_len <= 1 {
            return self.pcs_len as usize;
        }
        if self.flags2 & RI2_SINGLE_INST != 0 {
            return 1;
        }
        if self.wide_tables() {
            let pcs = self.pcs_wide();
            let mut count = 0usize;
            for (i, &(_, d)) in pcs.iter().enumerate() {
                if !pcs[..i].iter().any(|&(_, prev)| prev == d) {
                    count += 1;
                }
            }
            count
        } else {
            let pcs = self.pcs_compact();
            let mut count = 0usize;
            for (i, &(_, d)) in pcs.iter().enumerate() {
                if !pcs[..i].iter().any(|&(_, prev)| prev == d) {
                    count += 1;
                }
            }
            count
        }
    }

    /// 1-hop local status-flag demand at region entry (6-bit `FlagSet` mask).
    pub fn entry_flags_live(&self) -> u8 {
        self.entry_flags_live
    }

    /// Non-contiguous extra guest spans `(guest_pc, guest_len)` covered by this
    /// superblock (empty for ordinary single-span regions).
    pub fn extra_spans(&self) -> &[(u64, u64)] {
        if self.extra_spans_len == 0 {
            return &[];
        }
        let elem = if self.wide_tables() { 8usize } else { 4usize };
        let extra_off = ((self.pcs_len as usize + self.faults_len as usize) * elem + 7) & !7;
        // SAFETY: `tail + extra_off` is 8-byte aligned and holds `extra_spans_len` `(u64, u64)` pairs.
        unsafe {
            core::slice::from_raw_parts(
                self.tail.add(extra_off) as *const (u64, u64),
                self.extra_spans_len as usize,
            )
        }
    }

    /// True when any guest byte covered by this region (Span 0 or any extra
    /// superblock span) overlaps `[lo, hi)`.
    pub fn overlaps_guest(&self, lo: u64, hi: u64) -> bool {
        let end0 = self.guest.saturating_add(self.guest_len.max(1));
        if self.guest < hi && end0 > lo {
            return true;
        }
        self.extra_spans().iter().any(|&(epc, elen)| {
            let eend = epc.saturating_add(elen.max(1));
            epc < hi && eend > lo
        })
    }

    /// Snapshot of source guest bytes when [`Self::checked`] is true (empty otherwise).
    pub fn guest_bytes(&self) -> &[u8] {
        if self.guest_bytes_len == 0 {
            return &[];
        }
        let elem = if self.wide_tables() { 8usize } else { 4usize };
        let base_off = (self.pcs_len as usize + self.faults_len as usize) * elem;
        let off = if self.extra_spans_len == 0 {
            base_off
        } else {
            ((base_off + 7) & !7) + self.extra_spans_len as usize * 16
        };
        // SAFETY: `tail + off` holds `guest_bytes_len` initialized bytes in the owning `MetaSlab`.
        unsafe { core::slice::from_raw_parts(self.tail.add(off), self.guest_bytes_len as usize) }
    }

    fn pcs_compact(&self) -> &[(u16, u16)] {
        debug_assert!(!self.wide_tables());
        if self.pcs_len == 0 {
            return &[];
        }
        // SAFETY: `tail` is 8-byte aligned and holds `pcs_len` initialized `(u16, u16)` pairs.
        unsafe {
            core::slice::from_raw_parts(self.tail as *const (u16, u16), self.pcs_len as usize)
        }
    }

    fn pcs_wide(&self) -> &[(u32, i32)] {
        debug_assert!(self.wide_tables());
        if self.pcs_len == 0 {
            return &[];
        }
        // SAFETY: `tail` is 8-byte aligned and holds `pcs_len` initialized `(u32, i32)` pairs.
        unsafe {
            core::slice::from_raw_parts(self.tail as *const (u32, i32), self.pcs_len as usize)
        }
    }

    fn faults_compact(&self) -> &[(u16, u16)] {
        debug_assert!(!self.wide_tables());
        if self.faults_len == 0 {
            return &[];
        }
        let off = self.pcs_len as usize * 4;
        // SAFETY: `tail + off` is 4-byte aligned and holds `faults_len` initialized `(u16, u16)` pairs.
        unsafe {
            core::slice::from_raw_parts(
                self.tail.add(off) as *const (u16, u16),
                self.faults_len as usize,
            )
        }
    }

    fn faults_wide(&self) -> &[(u32, u32)] {
        debug_assert!(self.wide_tables());
        if self.faults_len == 0 {
            return &[];
        }
        let off = self.pcs_len as usize * 8;
        // SAFETY: `tail + off` is 8-byte aligned and holds `faults_len` initialized `(u32, u32)` pairs.
        unsafe {
            core::slice::from_raw_parts(
                self.tail.add(off) as *const (u32, u32),
                self.faults_len as usize,
            )
        }
    }

    /// Read `(pub_seq, reused)` stored inline in this [`RegionInfo`].
    fn pub_seq_reused(&self) -> (u64, bool) {
        let raw = u64::from(self.pub_seq_lo) | (u64::from(self.pub_seq_hi) << 32);
        let seq = if raw == PUB_SEQ_SAT { u64::MAX } else { raw };
        (seq, self.flags2 & RI2_REUSED != 0)
    }

    pub fn has_xpwl(&self) -> bool {
        self.flags & RI_NO_XPWL == 0
    }

    pub fn poll_entry(&self) -> u64 {
        self.entry - poll_back(self.uses_fp(), self.has_xpwl()) as u64
    }

    /// Prologue entry that checks `OFF_FP_ARMED` before entering `entry`
    /// (§5b); `entry` itself for a region without FP (nothing to arm).
    pub fn fp_entry(&self) -> u64 {
        if self.uses_fp() {
            self.entry - FP_CHECK_BYTES as u64
        } else {
            self.entry
        }
    }

    /// Guest pc of the instruction containing host address `pc`.
    pub fn guest_pc_at(&self, pc: u64) -> Option<u64> {
        let off = self.offset_of(pc, 1)?;
        if self.wide_tables() {
            let pcs = self.pcs_wide();
            let i = pcs.partition_point(|&(o, _)| o <= off);
            let delta = pcs.get(i.checked_sub(1)?)?.1;
            Some(self.guest.wrapping_add(delta as i64 as u64))
        } else {
            let pcs = self.pcs_compact();
            let off16 = u16::try_from(off).unwrap_or(u16::MAX);
            let i = pcs.partition_point(|&(o, _)| o <= off16);
            Some(self.guest + pcs.get(i.checked_sub(1)?)?.1 as u64)
        }
    }

    /// The recovery stub for a fault at host address `pc`, if `pc` is a fault point.
    pub fn fault_stub(&self, pc: u64) -> Option<u64> {
        let off = self.offset_of(pc, 4)?;
        if self.wide_tables() {
            let faults = self.faults_wide();
            let i = faults.binary_search_by_key(&off, |f| f.0).ok()?;
            Some(self.addr_of(faults[i].1))
        } else {
            let off16 = u16::try_from(off).ok()?;
            let faults = self.faults_compact();
            let i = faults.binary_search_by_key(&off16, |f| f.0).ok()?;
            Some(self.addr_of(faults[i].1 as u32))
        }
    }
}

/// One 8-byte-aligned owned chunk inside a [`MetaSlab`].
///
/// Stored as raw `(ptr, len)` instead of `Box<[u64]>` so growing `MetaSlab::chunks`
/// never retags the chunk pointer under Stacked Borrows while lock-free readers
/// hold `*const RegionInfo` pointers into it.
#[derive(Debug)]
struct SlabChunk {
    ptr: *mut u64,
    len: usize,
}

// SAFETY: `SlabChunk` exclusively owns its heap allocation; only mutated under
// `CodeLock` and dropped after all readers ack or on `Cache::drop`.
unsafe impl Send for SlabChunk {}

impl Drop for SlabChunk {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` came from `Box::into_raw(vec![0u64; len].into_boxed_slice())`.
        unsafe {
            drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(
                self.ptr, self.len,
            )));
        }
    }
}

/// Chunked per-arena bump allocator for immutable [`RegionInfo`] + inline
/// `pcs`, `faults`, and `guest_bytes`. Freed in bulk when its arena is reclaimed.
#[derive(Debug, Default)]
struct MetaSlab {
    chunks: Vec<SlabChunk>,
    used_words: usize,
}

struct RegionSpec<'a> {
    guest: u64,
    guest_len: u64,
    entry: u64,
    end: u64,
    cold: u64,
    cold_len: u32,
    pub_seq: u64,
    reused: bool,
    checked: bool,
    /// The cold part ends with a [`glue::checked_stub`].
    inline_check: bool,
    has_call: bool,
    uses_fp: bool,
    pure_x87: bool,
    skip_l1_poll: bool,
    has_xpwl: bool,
    sets_mxcsr: bool,
    immutable: bool,
    mxcsr_masks: u8,
    entry_flags_live: u8,
    extra_spans: &'a [(u64, u16)],
    guest_bytes: &'a [u8],
    pcs: &'a [(u32, u64)],
    faults: &'a [(u32, u32)],
}

impl MetaSlab {
    fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Allocate and initialize one [`RegionInfo`] plus its compact `(u16, u16)`
    /// (or signed-delta `(u32, i32)` for >64 KiB / backward-span regions) `pcs`,
    /// `faults`, `extra_spans`, and `guest_bytes` contiguously inside this slab.
    fn alloc_region(&mut self, spec: &RegionSpec<'_>) -> *const RegionInfo {
        let pcs_len = spec.pcs.len();
        let faults_len = spec.faults.len();
        let extra_spans_len = spec.extra_spans.len();
        let guest_bytes_len = spec.guest_bytes.len();
        assert!(
            spec.cold >= spec.entry && spec.cold - spec.entry <= u32::MAX as u64,
            "region cold part below its entry"
        );
        assert!(pcs_len <= u16::MAX as usize, "region pcs overflow");
        assert!(faults_len <= u16::MAX as usize, "region faults overflow");
        assert!(
            extra_spans_len <= armor_core::ir::MAX_EXTRA_SPANS,
            "region extra_spans overflow"
        );
        assert!(
            guest_bytes_len <= u16::MAX as usize,
            "region guest_bytes overflow"
        );
        let fits_u16 = spec.pcs.iter().all(|&(off, pc)| {
            off <= u16::MAX as u32 && pc >= spec.guest && pc - spec.guest <= u16::MAX as u64
        }) && spec
            .faults
            .iter()
            .all(|&(a, b)| a <= u16::MAX as u32 && b <= u16::MAX as u32);
        let wide = !fits_u16;
        let elem_bytes = if wide { 8usize } else { 4usize };
        let pcs_bytes = pcs_len * elem_bytes;
        let faults_bytes = faults_len * elem_bytes;
        let extra_off = if extra_spans_len == 0 {
            pcs_bytes + faults_bytes
        } else {
            (pcs_bytes + faults_bytes + 7) & !7
        };
        let extra_bytes = extra_spans_len * 16;
        let total_bytes =
            core::mem::size_of::<RegionInfo>() + extra_off + extra_bytes + guest_bytes_len;
        let need_words = total_bytes.div_ceil(8);

        let cap = self.chunks.last().map_or(0, |c| c.len);
        if self.used_words + need_words > cap {
            // Start small for tiny test caches, ramp quickly to 256 KiB chunks for real workloads.
            let next_cap = match self.chunks.len() {
                0 => 2048,      // 16 KiB
                1 => 8192,      // 64 KiB
                _ => 32 * 1024, // 256 KiB
            };
            let words = next_cap.max(need_words);
            let boxed = alloc::vec![0u64; words].into_boxed_slice();
            let ptr = Box::into_raw(boxed) as *mut u64;
            self.chunks.push(SlabChunk { ptr, len: words });
            self.used_words = 0;
        }
        let chunk = self.chunks.last().expect("chunk allocated");
        let base_words = self.used_words;
        self.used_words += need_words;

        let bit5 = if spec.checked {
            spec.inline_check
        } else {
            spec.skip_l1_poll
        };
        let flags = (u8::from(spec.checked) * RI_CHECKED)
            | (u8::from(spec.has_call) * RI_HAS_CALL)
            | (u8::from(spec.uses_fp) * RI_USES_FP)
            | (u8::from(spec.sets_mxcsr) * RI_SETS_MXCSR)
            | (u8::from(wide) * RI_WIDE_TABLES)
            | (u8::from(bit5) * RI_CHECK_OR_SKIP)
            | (u8::from(!spec.has_xpwl) * RI_NO_XPWL)
            | (u8::from(spec.pure_x87) * RI_PURE_X87);

        // SAFETY: `base_words..base_words + need_words` is an exclusive,
        // 8-byte-aligned range inside `chunk`. `tail_ptr` is derived from
        // `chunk.ptr` so it retains provenance over the trailing arrays.
        unsafe {
            let base_u8 = chunk.ptr.add(base_words) as *mut u8;
            let info_ptr = base_u8 as *mut RegionInfo;
            let tail_ptr = base_u8.add(core::mem::size_of::<RegionInfo>());
            let mut cursor = tail_ptr;
            if wide {
                let p = cursor as *mut (u32, i32);
                for (i, &(off, pc)) in spec.pcs.iter().enumerate() {
                    p.add(i)
                        .write((off, pc.wrapping_sub(spec.guest) as i64 as i32));
                }
                cursor = cursor.add(pcs_bytes);
                let f = cursor as *mut (u32, u32);
                for (i, &(a, b)) in spec.faults.iter().enumerate() {
                    f.add(i).write((a, b));
                }
            } else {
                let p = cursor as *mut (u16, u16);
                for (i, &(off, pc)) in spec.pcs.iter().enumerate() {
                    p.add(i).write((off as u16, (pc - spec.guest) as u16));
                }
                cursor = cursor.add(pcs_bytes);
                let f = cursor as *mut (u16, u16);
                for (i, &(a, b)) in spec.faults.iter().enumerate() {
                    f.add(i).write((a as u16, b as u16));
                }
            }
            if extra_spans_len != 0 {
                let ep = tail_ptr.add(extra_off) as *mut (u64, u64);
                for (i, &(epc, elen)) in spec.extra_spans.iter().enumerate() {
                    ep.add(i).write((epc, u64::from(elen)));
                }
            }
            if guest_bytes_len != 0 {
                core::ptr::copy_nonoverlapping(
                    spec.guest_bytes.as_ptr(),
                    tail_ptr.add(extra_off + extra_bytes),
                    guest_bytes_len,
                );
            }
            let seq = spec.pub_seq.min(PUB_SEQ_SAT);
            let single_inst =
                !spec.pcs.is_empty() && spec.pcs.iter().all(|&(_, pc)| pc == spec.pcs[0].1);
            info_ptr.write(RegionInfo {
                guest: spec.guest,
                entry: spec.entry,
                end: spec.end,
                guest_len: spec.guest_len,
                tail: tail_ptr as *const u8,
                cold_off: (spec.cold - spec.entry) as u32,
                cold_len: spec.cold_len,
                pub_seq_lo: seq as u32,
                pcs_len: pcs_len as u16,
                faults_len: faults_len as u16,
                guest_bytes_len: guest_bytes_len as u16,
                pub_seq_hi: (seq >> 32) as u8,
                flags,
                mxcsr_masks: spec.mxcsr_masks,
                entry_flags_live: spec.entry_flags_live & 0x3f,
                extra_spans_len: extra_spans_len as u8,
                flags2: (u8::from(spec.immutable) * RI2_IMMUTABLE)
                    | (u8::from(spec.reused) * RI2_REUSED)
                    | (u8::from(single_inst) * RI2_SINGLE_INST),
            });
            info_ptr as *const RegionInfo
        }
    }
}

/// Sentinel stored in an `IcSite` 8-byte literal when a site targets an
/// unpatchable destination (e.g. out of ±128 MiB range or redirected syscall):
/// never equals any canonical user x64 RIP, and makes `ic_miss_stub` take the
/// fast inline L1 probe with zero dispatcher round-trips.
const IC_DISABLED: u64 = u64::MAX;

#[derive(Clone, Copy, Debug)]
struct Site {
    /// Code offset of the patchable `b` (hot or cold, see [`RegionInfo::addr_of`]).
    off: u32,
    orig: u32,
}

#[derive(Debug)]
struct IcSlot {
    /// Code offset of the patchable `b` (`branch_offset`).
    branch_off: u32,
    /// Code offset of the 8-byte aligned cached guest RIP literal (`literal_offset`).
    lit_off: u32,
    /// Code offset of the patchable `b` at `slow_offset + 4`.
    slow_site_off: u32,
    /// Code offset of cold `.Lmiss: b .Lslow` (`u32::MAX` when `!inline_l1`).
    miss_off: u32,
    /// Code offset of hot CMODX gate (`nop` for Jump, `bl .Lafter_cont` for Call;
    /// `u32::MAX` when `!inline_l1`).
    gate_off: u32,
    /// Original `b slow_offset` instruction at `branch_off`.
    orig_branch: u32,
    /// `b ic_miss_stub` instruction placed at `slow_site_off` while unpatched.
    b_miss_stub: u32,
    /// 0 = unpatched, `IC_DISABLED` = L1-only, else cached target guest RIP.
    patched_rip: u64,
    /// Active arena slot index of `patched_rip` (`u32::MAX` when unpatched or native).
    patched_dst_slot: u32,
    /// Minimum `W_ISB_SEQ` required before re-patching after an unpatch (0 on first patch).
    repatch_isb_seq: u64,
    /// Most recent mismatched target RIP observed in State 1 (for delay-load recovery).
    last_miss_rip: u64,
    /// Times this slot was unpatched by SMC or delay-load recovery.
    unpatches: u8,
    /// Total mismatched targets observed since last patch (promotes to bypass at >= 4).
    poly_misses: u8,
    /// Consecutive misses to `last_miss_rip` (delay-load unpatch at >= 3 when `unpatches == 0`).
    same_miss_streak: u8,
    /// True iff `IcKind::Call`.
    is_call: bool,
    /// True once `bypass_ic_slot` has promoted this site to direct L1/L2 dispatch.
    bypassed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Incoming {
    /// Slot index of the source region in the active arena's `metas`.
    src_slot: u32,
    /// Code offset of the patched branch instruction in the source region.
    site_off: u32,
    /// Original branch instruction restored on unlink.
    orig: u32,
    /// `0` for direct branches (`None`); non-zero `v` encodes an `IcSite`
    /// literal at code offset `v - 1` of the source region.
    ic_lit_off: u32,
}

impl Incoming {
    fn direct(src_slot: u32, site_off: u32, orig: u32) -> Self {
        Self {
            src_slot,
            site_off,
            orig,
            ic_lit_off: 0,
        }
    }

    fn ic(src_slot: u32, site_off: u32, orig: u32, lit_off: u32) -> Self {
        Self {
            src_slot,
            site_off,
            orig,
            ic_lit_off: lit_off + 1,
        }
    }

    fn ic_lit_offset(self) -> Option<u32> {
        self.ic_lit_off.checked_sub(1)
    }
}

const NO_INCOMING: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct IncomingNode {
    inc: Incoming,
    next: u32,
}

const SITE_DEAD: u16 = 1 << 15;
const SITE_LEN_MASK: u16 = !SITE_DEAD;

#[derive(Debug)]
struct Meta {
    info: *const RegionInfo,
    sites_start: u32,
    ic_start: u32,
    incoming_head: u32,
    /// Low 15 bits = count in `Arena::sites_pool`; bit 15 = `dead`.
    sites_len_and_dead: u16,
    /// Count in `Arena::ic_pool` (`0` once dead).
    ic_len: u16,
}

impl Meta {
    fn new(
        info: *const RegionInfo,
        sites_start: u32,
        sites_len: usize,
        ic_start: u32,
        ic_len: usize,
    ) -> Self {
        debug_assert!(sites_len <= SITE_LEN_MASK as usize);
        debug_assert!(ic_len <= u16::MAX as usize);
        Self {
            info,
            sites_start,
            ic_start,
            incoming_head: NO_INCOMING,
            sites_len_and_dead: (sites_len as u16) & SITE_LEN_MASK,
            ic_len: ic_len as u16,
        }
    }

    fn info(&self) -> &RegionInfo {
        // SAFETY: `info` points into this arena's `MetaSlab`, valid for the
        // entire lifetime of `Meta`.
        unsafe { &*self.info }
    }

    fn is_dead(&self) -> bool {
        self.sites_len_and_dead & SITE_DEAD != 0
    }

    fn mark_dead(&mut self) {
        self.sites_len_and_dead = SITE_DEAD;
        self.ic_len = 0;
    }

    fn sites_range(&self) -> core::ops::Range<usize> {
        let s = self.sites_start as usize;
        s..s + (self.sites_len_and_dead & SITE_LEN_MASK) as usize
    }

    fn ic_range(&self) -> core::ops::Range<usize> {
        let s = self.ic_start as usize;
        s..s + self.ic_len as usize
    }
}

#[derive(Debug)]
struct Arena {
    /// Hot bump offset: hot blocks (and native stubs) go up from here.
    used: usize,
    /// Cold bump offset: cold parts go down from here, never below `used`;
    /// the end of `used`'s window while that window takes more regions.
    cold_top: usize,
    /// Held code before: links into it wait for every thread's `isb` (§3.6 step 7).
    reused: bool,
    ever_used: bool,
    /// Dense per-region control metadata, indexed identically to `CodeIndex::arenas[k]`.
    metas: Vec<Meta>,
    /// Flat per-arena pools backing `Meta` slices and incoming link lists.
    sites_pool: Vec<Site>,
    ic_pool: Vec<IcSlot>,
    incoming_pool: Vec<IncomingNode>,
    incoming_free: u32,
    /// Bump slab owning immutable `RegionInfo` + compact `pcs`/`faults`/`guest_bytes`.
    slab: MetaSlab,
    /// Per-island ephemeral bump offset (relative to each island's start, starting at
    /// [`PERSIST_EC_BYTES`]; reset on arena restart and discarded by `flush_st`).
    islands: Vec<usize>,
    /// Per-island persistent direct-EC stub bump offset (starting at [`ISLAND_HDR`],
    /// bounded by [`PERSIST_EC_BYTES`]; NEVER reset on restart or discarded on flush).
    persist_ec: Vec<usize>,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            used: 0,
            cold_top: 0,
            reused: false,
            ever_used: false,
            metas: Vec::new(),
            sites_pool: Vec::new(),
            ic_pool: Vec::new(),
            incoming_pool: Vec::new(),
            incoming_free: NO_INCOMING,
            slab: MetaSlab::default(),
            islands: Vec::new(),
            persist_ec: Vec::new(),
        }
    }
}

/// Where one region goes: its hot block, and its cold part (`block +
/// prologue + hot code` when the region is laid out in one piece).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    block: u64,
    cold: u64,
}

impl Arena {
    /// Empty, taking regions from window 0 of an arena of `size` bytes.
    fn restart(&mut self, size: usize) {
        self.used = 0;
        self.cold_top = WINDOW.min(size);
        let n = island_count(size);
        self.islands = alloc::vec![PERSIST_EC_BYTES; n];
        if self.persist_ec.len() != n {
            self.persist_ec = alloc::vec![ISLAND_HDR; n];
        }
    }

    /// Reserve `pro + hot_code` hot bytes (aligning `block + pro` to 8 bytes
    /// so `entry % 8 == 0` for `l2_tagged` and 8-byte `LdrLit` literals, with
    /// 4-byte block packing to halve inter-region alignment waste) and `cold`
    /// bytes, as offsets `(block, cold)` in an arena of `size` bytes. The cold
    /// part goes in the hot block's window, below the window's other cold
    /// parts, at an offset congruent to `entry + hot_code` mod 8 so cold
    /// literals keep their 8-byte alignment. A region too big for a window is
    /// laid out in one piece (`cold == block + pro + hot_code`). `ix` records
    /// which slots each window opened with.
    fn take(
        &mut self,
        pro: usize,
        hot_code: usize,
        cold: usize,
        size: usize,
        ix: &ArenaIndex,
    ) -> Option<(usize, usize)> {
        let hot = pro + hot_code;
        let phase = hot_code & 7;
        let slot = self.metas.len();
        loop {
            if let Some(after) = island_end_containing(self.used, size) {
                for w in (self.used / WINDOW)..=(after / WINDOW) {
                    ix.open_window(w, slot);
                }
                if after >= size {
                    return None;
                }
                self.used = after;
                self.cold_top = (after + WINDOW).min(size);
                continue;
            }
            let pad = (self.used + pro).wrapping_neg() & 7;
            let block = self.used + pad;
            let hot_end = (block + hot + 3) & !3;
            let cold_fit = if cold == 0 {
                (self.cold_top >= hot_end).then_some(self.cold_top)
            } else {
                self.cold_top
                    .checked_sub(cold + phase)
                    .map(|t| (t & !7) + phase)
                    .filter(|&c| c >= hot_end)
            };
            if let Some(c) = cold_fit {
                self.used = hot_end;
                self.cold_top = c;
                return Some((block, c));
            }
            if !self.used.is_multiple_of(WINDOW) {
                // This window is full: the next (skipping any reserved island).
                let mut next = (self.used / WINDOW + 1) * WINDOW;
                if let Some(after) = island_end_containing(next, size) {
                    for w in (next / WINDOW)..(after / WINDOW) {
                        ix.open_window(w, slot);
                    }
                    next = after;
                }
                if next >= size {
                    return None;
                }
                self.used = next;
                self.cold_top = (next + WINDOW).min(size);
                ix.open_window(next / WINDOW, slot);
                continue;
            }
            // Bigger than a whole window: one piece, then a fresh window.
            let total_end = (block + hot + cold + 3) & !3;
            let span = total_end - self.used;
            if let Some(after) = island_end_overlapping(self.used, span, size) {
                for w in (self.used / WINDOW)..=(after / WINDOW) {
                    ix.open_window(w, slot);
                }
                if after >= size {
                    return None;
                }
                self.used = after;
                self.cold_top = (after + WINDOW).min(size);
                continue;
            }
            if total_end > size {
                return None;
            }
            self.used = total_end;
            self.cold_top = ((self.used / WINDOW + 1) * WINDOW).min(size);
            for w in block / WINDOW + 1..=self.used / WINDOW {
                ix.open_window(w, slot + 1);
            }
            return Some((block, block + hot));
        }
    }

    fn clear_control(&mut self) {
        self.metas = Vec::new();
        self.sites_pool = Vec::new();
        self.ic_pool = Vec::new();
        self.incoming_pool = Vec::new();
        self.incoming_free = NO_INCOMING;
    }

    fn push_incoming(&mut self, slot: usize, inc: Incoming) {
        let next = self.metas[slot].incoming_head;
        let idx = if self.incoming_free != NO_INCOMING {
            let i = self.incoming_free;
            self.incoming_free = self.incoming_pool[i as usize].next;
            self.incoming_pool[i as usize] = IncomingNode { inc, next };
            i
        } else {
            let i = self.incoming_pool.len() as u32;
            self.incoming_pool.push(IncomingNode { inc, next });
            i
        };
        self.metas[slot].incoming_head = idx;
    }

    fn remove_incoming(&mut self, slot: usize, target: Incoming) {
        let Some(meta) = self.metas.get_mut(slot) else {
            return;
        };
        let mut prev = NO_INCOMING;
        let mut cur = meta.incoming_head;
        while cur != NO_INCOMING {
            let node = self.incoming_pool[cur as usize];
            if node.inc == target {
                if prev == NO_INCOMING {
                    self.metas[slot].incoming_head = node.next;
                } else {
                    self.incoming_pool[prev as usize].next = node.next;
                }
                self.incoming_pool[cur as usize].next = self.incoming_free;
                self.incoming_free = cur;
                return;
            }
            prev = cur;
            cur = node.next;
        }
    }
}

/// Lookup key for persistent direct ARM64EC stubs: `(arena_k, island_idx, guest_rip)`.
type DirectEcKey = (u16, u16, u64);

/// Active persistent direct ARM64EC entry-thunk stub in an island's
/// non-discarded `[ISLAND_HDR, PERSIST_EC_BYTES)` band.
#[derive(Debug)]
struct DirectEcStub {
    arena: u16,
    stub_addr: u64,
    pub_seq: u64,
    guest_rip: u64,
    ec_target: u64,
    entry_thunk_pc: u64,
    /// Patched incoming sites in the current active arena (cleared on arena flush).
    incoming: Vec<Incoming>,
}

/// Collect every unique 4 KiB guest page covered by Span 0 `[guest, guest + guest_len)`
/// and any superblock `extra_spans`.
fn region_guest_pages(
    guest: u64,
    guest_len: u64,
    extra_spans: impl Iterator<Item = (u64, u64)>,
) -> ([u64; 8], usize) {
    let mut pages = [0u64; 8];
    let mut len = 0usize;
    let mut add_span = |lo: u64, slen: u64| {
        let hi = lo.saturating_add(slen.max(1));
        let mut p = lo & GUEST_PAGE_MASK;
        let last = hi.saturating_sub(1) & GUEST_PAGE_MASK;
        loop {
            if !pages[..len].contains(&p) && len < pages.len() {
                pages[len] = p;
                len += 1;
            }
            if p >= last {
                break;
            }
            p = p.saturating_add(GUEST_PAGE);
        }
    };
    add_span(guest, guest_len);
    for (epc, elen) in extra_spans {
        add_span(epc, elen);
    }
    (pages, len)
}

#[derive(Clone, Copy, Debug)]
struct ByGuestNode {
    slot: u32,
    next: u32,
}

const NO_BY_GUEST: u32 = u32::MAX;

struct ByGuestIter<'a> {
    pool: &'a [ByGuestNode],
    cur: u32,
}

impl Iterator for ByGuestIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.cur == NO_BY_GUEST {
            return None;
        }
        let n = self.pool[self.cur as usize];
        self.cur = n.next;
        Some(n.slot)
    }
}

#[derive(Debug)]
struct Inner {
    arenas: Vec<Arena>,
    active: usize,
    free: Vec<usize>,
    retired: Vec<usize>,
    /// Live regions bucketed by 4 KiB guest page (`guest_pc & !4095`): maps
    /// each page to the head index in `by_guest_pool` (`NO_BY_GUEST` = empty).
    /// Each region is inserted into every 4 KiB page touched by its Span 0 or
    /// superblock extra spans (no duplicate `slot` per page).
    by_guest: BTreeMap<u64, u32>,
    by_guest_pool: Vec<ByGuestNode>,
    by_guest_free: u32,
    /// Reverse index for cross-region `entry_flags_live` dependencies: maps an
    /// exact target `guest` RIP to active-arena source slots whose exit
    /// narrowed flags using that target. Drained atomically on unlink / exact
    /// byte invalidation.
    flag_deps_by_target: BTreeMap<u64, Vec<u32>>,
    /// Per-page reverse index for `PROOF_READONLY_PAGE` dependencies: maps a
    /// proved read-only host page address to active-arena slots that relied on
    /// that page being read-only.
    ro_deps_by_page: BTreeMap<u64, Vec<u32>>,
    /// Per-module slot lists for `.armorcache`-loaded `used_ro_hint` regions,
    /// keyed by `(mod_base, mod_end)` so unloading or tainting an unrelated DLL
    /// never unlinks another module's warm-loaded regions.
    ro_blocks_by_mod: BTreeMap<(u64, u64), Vec<u32>>,
    /// Fallback slot list for live regions whose `used_ro_hint` lacked explicit
    /// per-page RO range tracking.
    ro_blocks_legacy: Vec<u32>,
    /// Live regions compiled with unmasked `#XM` exception masks (`masks != 0x3f`),
    /// kept out of L2/L1/RAS so the all-masked (`0x3f`) fast path stays untouched.
    unmasked: BTreeMap<(u64, u8), u64>,
    /// Native-exit trampolines in the active arena, keyed by `(island_idx, ec_rip, handler)`:
    /// maps to `(stub_addr, pub_seq)` so direct exits (`JMP`/`CALL` into ARM64EC
    /// fast-forward sequences) bypass the Rust dispatcher even in >128 MiB arenas.
    native_stubs: BTreeMap<(usize, u64, u64), (u64, u64)>,
    /// Persistent direct ARM64EC entry-thunk stubs keyed by `(arena_k, island_idx, guest_rip)`.
    /// Survive full flushes (with `incoming` cleared on arena retirement); invalidated
    /// via CMODX `nop -> b .Lfallback` on any overlapping protect/free/unmap/dirty/flush.
    direct_ec_stubs: BTreeMap<DirectEcKey, DirectEcStub>,
    /// Long-range branch veneers in the active arena's islands, keyed by
    /// `(island_idx, target_host)` -> `(veneer_addr, pub_seq)` for links spanning >±128 MiB.
    branch_veneers: BTreeMap<(usize, u64), (u64, u64)>,
    /// Guarded veneers for `sets_mxcsr` direct exits, keyed by
    /// `(island_idx, target_host, dst_guest)` -> `(veneer_addr, pub_seq)`.
    mxcsr_veneers: BTreeMap<(usize, u64, u64), (u64, u64)>,
    limbo_l2: Vec<*mut Table>,
    /// Retired L2 tables already signaled with [`L2_QUIESCE`] awaiting
    /// non-flushing quiesce verification.
    limbo_l2_pending: Vec<*mut Table>,
    limbo_slabs: Vec<MetaSlab>,
    limbo_threads: Vec<Thread>,
    /// Number of `PROOF_SINGLE_THREAD` blocks published in the active arena.
    st_blocks: u64,
    /// Max flush epoch that retired an arena containing `st_blocks > 0`.
    retired_st_epoch: u64,
    /// Number of `PROOF_IMMUTABLE_TEB` blocks published in the active arena.
    teb_blocks: u64,
    /// Max flush epoch that retired an arena containing `teb_blocks > 0`.
    retired_teb_epoch: u64,
    /// Hot bytes published in the active arena since the last flush.
    epoch_hot_bytes: u64,
    /// Hot bytes of regions unlinked (dead) in the active arena since the last flush.
    epoch_dead_hot_bytes: u64,
    /// Regions unlinked in the active arena since the last flush.
    epoch_unlinks: u64,
}

// SAFETY: raw L2 table and `RegionInfo` pointers are owned by `Inner` / its slabs
// and only freed after an ack round.
unsafe impl Send for Inner {}

impl Inner {
    #[inline]
    fn alloc_by_guest_node(&mut self, slot: u32, next: u32) -> u32 {
        if self.by_guest_free != NO_BY_GUEST {
            let i = self.by_guest_free;
            self.by_guest_free = self.by_guest_pool[i as usize].next;
            self.by_guest_pool[i as usize] = ByGuestNode { slot, next };
            i
        } else {
            let i = self.by_guest_pool.len() as u32;
            self.by_guest_pool.push(ByGuestNode { slot, next });
            i
        }
    }

    #[inline]
    fn by_guest_iter(&self, head: u32) -> ByGuestIter<'_> {
        ByGuestIter {
            pool: &self.by_guest_pool,
            cur: head,
        }
    }

    #[cfg(test)]
    fn by_guest_count(&self, page: u64) -> Option<usize> {
        self.by_guest
            .get(&page)
            .map(|&head| self.by_guest_iter(head).count())
    }

    fn clear_by_guest(&mut self) {
        self.by_guest.clear();
        self.by_guest_pool.clear();
        self.by_guest_free = NO_BY_GUEST;
    }

    /// Insert `slot` into every 4 KiB guest page bucket touched by Span 0 and
    /// `extra_spans` (deduplicated per page).
    fn insert_by_guest(
        &mut self,
        slot: u32,
        guest: u64,
        guest_len: u64,
        extra_spans: &[(u64, u16)],
    ) {
        let (pages, len) = region_guest_pages(
            guest,
            guest_len,
            extra_spans
                .iter()
                .map(|&(epc, elen)| (epc, u64::from(elen))),
        );
        for &p in &pages[..len] {
            let prev = self.by_guest.get(&p).copied().unwrap_or(NO_BY_GUEST);
            let node = self.alloc_by_guest_node(slot, prev);
            self.by_guest.insert(p, node);
        }
    }

    /// Remove `slot` from each page bucket in `pages`, pruning empty buckets
    /// and recycling freed nodes into `by_guest_free`.
    fn remove_by_guest_pages(&mut self, slot: u32, pages: &[u64]) {
        for &p in pages {
            let Some(&head) = self.by_guest.get(&p) else {
                continue;
            };
            let mut prev = NO_BY_GUEST;
            let mut cur = head;
            while cur != NO_BY_GUEST {
                let node = self.by_guest_pool[cur as usize];
                if node.slot == slot {
                    if prev == NO_BY_GUEST {
                        if node.next == NO_BY_GUEST {
                            self.by_guest.remove(&p);
                        } else {
                            self.by_guest.insert(p, node.next);
                        }
                    } else {
                        self.by_guest_pool[prev as usize].next = node.next;
                    }
                    self.by_guest_pool[cur as usize].next = self.by_guest_free;
                    self.by_guest_free = cur;
                    break;
                }
                prev = cur;
                cur = node.next;
            }
        }
    }
}

/// Region lookup by host address without locks (fault handlers). Per arena,
/// an append-only, demand-allocated array of block offsets.
#[derive(Debug)]
pub struct CodeIndex {
    lo: u64,
    arena_size: u64,
    arenas: Box<[ArenaIndex]>,
}

/// Slots per demand-allocated chunk of an [`ArenaIndex`] (64 KiB of `AtomicU32`).
const CHUNK_SLOTS: usize = 1 << 14;

/// Append-only offsets of published blocks in one arena, relative to the
/// arena base (`u32`: arenas are at most 4 GiB). Slots live in fixed-size
/// chunks allocated on first use, so an untouched arena costs only its
/// pointer spine and a small process one 64 KiB chunk.
///
/// Writers hold the code lock. Readers (fault handlers) take no lock and
/// allocate nothing. Chunks are never freed before drop (a flush only resets
/// `len`), so a reader that straddles a flush cannot touch freed memory.
#[derive(Debug)]
struct ArenaIndex {
    /// Host address of the arena start.
    base: u64,
    /// Most blocks the arena may hold.
    max_slots: usize,
    /// One pointer per chunk, null until first needed. A non-null entry owns
    /// a leaked `Box<[AtomicU32; CHUNK_SLOTS]>`.
    chunks: Box<[AtomicPtr<AtomicU32>]>,
    /// Parallel chunks storing each slot's immutable `*const RegionInfo`,
    /// eliminating the 16-byte hot header from executable code memory.
    infos: Box<[AtomicPtr<AtomicPtr<RegionInfo>>]>,
    /// Published blocks. Slots `< len` have non-null chunks and initialized values.
    len: AtomicUsize,
    /// Per [`WINDOW`]: the first slot placed in it, `u32::MAX` until the
    /// arena's bump pointer reaches it. A window's split regions are the
    /// slots up to the next window's first, with cold parts in descending
    /// address order.
    windows: Box<[AtomicU32]>,
}

impl ArenaIndex {
    fn new(base: u64, max_slots: usize, size: usize) -> ArenaIndex {
        let nchunks = max_slots.div_ceil(CHUNK_SLOTS);
        let ix = ArenaIndex {
            base,
            max_slots,
            chunks: (0..nchunks)
                .map(|_| AtomicPtr::new(core::ptr::null_mut()))
                .collect(),
            infos: (0..nchunks)
                .map(|_| AtomicPtr::new(core::ptr::null_mut()))
                .collect(),
            len: AtomicUsize::new(0),
            windows: (0..size.div_ceil(WINDOW).max(1))
                .map(|_| AtomicU32::new(u32::MAX))
                .collect(),
        };
        ix.restart_windows();
        ix
    }

    /// Only window 0 open, from slot 0 (writers, on (re)activating the arena;
    /// readers see an empty index then).
    fn restart_windows(&self) {
        for (w, x) in self.windows.iter().enumerate() {
            x.store(if w == 0 { 0 } else { u32::MAX }, Ordering::Release);
        }
    }

    /// Window `w`'s regions start at `slot` (writers, before publishing any).
    fn open_window(&self, w: usize, slot: usize) {
        if let Some(x) = self.windows.get(w) {
            x.store(slot as u32, Ordering::Release);
        }
    }

    /// The [`RegionInfo`] of published `slot`.
    fn info(&self, slot: usize) -> &RegionInfo {
        // Chunk pointer was published before `self.len.store(n, Release)` and
        // the caller already observed `self.len.load(Acquire)` (or holds CodeLock).
        let p = self.infos[slot / CHUNK_SLOTS].load(Ordering::Relaxed);
        debug_assert!(!p.is_null());
        // SAFETY: `slot` was stored before `publish` (`Release`) and the
        // caller observed `len` (`Acquire`); the pointed `RegionInfo` lives
        // in the arena's `MetaSlab` and is freed only after an ack round.
        unsafe { &*(&*p.add(slot % CHUNK_SLOTS)).load(Ordering::Relaxed) }
    }

    /// The slot in `..n` whose hot block or cold part contains `addr`.
    /// Lock-free and allocation-free.
    fn slot_of(&self, n: usize, addr: u64) -> Option<usize> {
        // A hot block, or a region laid out in one piece.
        if let Some(s) = self.find(n, addr)
            && self.info(s).contains(addr)
        {
            return Some(s);
        }
        // A cold part: among its window's slots, cold parts descend.
        let w = (addr.checked_sub(self.base)? / WINDOW as u64) as usize;
        let lo = self.windows.get(w)?.load(Ordering::Acquire) as usize;
        if lo >= n {
            return None;
        }
        let hi = self
            .windows
            .get(w + 1)
            .map_or(n, |x| x.load(Ordering::Acquire) as usize)
            .min(n);
        let (mut l, mut h) = (lo, hi);
        while l < h {
            let mid = (l + h) / 2;
            if self.info(mid).cold() > addr {
                l = mid + 1;
            } else {
                h = mid;
            }
        }
        (l < hi && self.info(l).contains(addr)).then_some(l)
    }

    fn capacity(&self) -> usize {
        self.max_slots
    }

    /// Chunks allocated so far.
    #[cfg(test)]
    fn allocated_chunks(&self) -> usize {
        self.chunks
            .iter()
            .filter(|c| !c.load(Ordering::Relaxed).is_null())
            .count()
    }

    /// Record `block` and its immutable `info` in `slot` without publishing it.
    /// Callers hold the code lock; `slot < capacity()`. Readers see it once
    /// `publish` covers it.
    fn store(&self, slot: usize, block: u64, info: *const RegionInfo) {
        debug_assert!(slot < self.max_slots);
        debug_assert!(block >= self.base && block - self.base <= u32::MAX as u64);
        let ci = slot / CHUNK_SLOTS;
        let si = slot % CHUNK_SLOTS;
        let c = &self.chunks[ci];
        let mut p = c.load(Ordering::Relaxed);
        if p.is_null() {
            let chunk: Box<[AtomicU32]> = (0..CHUNK_SLOTS).map(|_| AtomicU32::new(0)).collect();
            p = Box::into_raw(chunk) as *mut AtomicU32;
            c.store(p, Ordering::Release);
        }
        let ic = &self.infos[ci];
        let mut ip = ic.load(Ordering::Relaxed);
        if ip.is_null() {
            let chunk: Box<[AtomicPtr<RegionInfo>]> = (0..CHUNK_SLOTS)
                .map(|_| AtomicPtr::new(core::ptr::null_mut()))
                .collect();
            ip = Box::into_raw(chunk) as *mut AtomicPtr<RegionInfo>;
            ic.store(ip, Ordering::Release);
        }
        // SAFETY: `p` and `ip` point at live chunks of CHUNK_SLOTS entries and
        // `si` is in range.
        unsafe {
            (&*p.add(si)).store((block - self.base) as u32, Ordering::Relaxed);
            (&*ip.add(si)).store(info as *mut RegionInfo, Ordering::Relaxed);
        }
    }

    /// Make slots `..n` visible to lock-free readers.
    fn publish(&self, n: usize) {
        self.len.store(n, Ordering::Release);
    }

    /// Host address stored in `slot`, which must have been `store`d.
    fn start(&self, slot: usize) -> u64 {
        // Synchronized by caller's `self.len.load(Acquire)` (or holding CodeLock).
        let p = self.chunks[slot / CHUNK_SLOTS].load(Ordering::Relaxed);
        debug_assert!(!p.is_null());
        if p.is_null() {
            return u64::MAX; // unreachable: callers pass stored slots
        }
        // SAFETY: as in `store`; chunks are never freed while `self` lives.
        self.base + unsafe { &*p.add(slot % CHUNK_SLOTS) }.load(Ordering::Relaxed) as u64
    }

    /// Last slot in `..n` whose block starts at or below `addr`. Lock-free
    /// and allocation-free.
    fn find(&self, n: usize, addr: u64) -> Option<usize> {
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.start(mid) <= addr {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo.checked_sub(1)
    }
}

impl Drop for ArenaIndex {
    fn drop(&mut self) {
        for c in self.chunks.iter_mut() {
            let p = *c.get_mut();
            if !p.is_null() {
                // SAFETY: allocated in `store` from a `Box<[AtomicU32]>` of
                // CHUNK_SLOTS entries; `&mut self` means no readers remain.
                drop(unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(p, CHUNK_SLOTS)) });
            }
        }
        for c in self.infos.iter_mut() {
            let p = *c.get_mut();
            if !p.is_null() {
                // SAFETY: allocated in `store` from a `Box<[AtomicPtr<RegionInfo>]>`
                // of CHUNK_SLOTS entries; `&mut self` means no readers remain.
                drop(unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(p, CHUNK_SLOTS)) });
            }
        }
    }
}

impl CodeIndex {
    /// The region containing host address `pc`, if any.
    ///
    /// The reference stays valid while the calling thread is in simulation
    /// and has not acked a flush since it entered that code.
    pub fn region_at(&self, pc: u64) -> Option<&RegionInfo> {
        let k = (pc.checked_sub(self.lo)? / self.arena_size) as usize;
        let a = self.arenas.get(k)?;
        // Binary searches without locking or allocating: fault handlers call this.
        let slot = a.slot_of(a.len.load(Ordering::Acquire), pc)?;
        Some(a.info(slot))
    }

    pub fn fault_stub(&self, pc: u64) -> Option<u64> {
        self.region_at(pc)?.fault_stub(pc)
    }

    pub fn guest_pc_at(&self, pc: u64) -> Option<u64> {
        self.region_at(pc)?.guest_pc_at(pc)
    }

    /// Host range of all arenas.
    pub fn range(&self) -> (u64, u64) {
        (
            self.lo,
            self.lo + self.arena_size * self.arenas.len() as u64,
        )
    }
}

/// Counters for tests and logs. Cache-line aligned to avoid false sharing
/// with the runtime's hot locks and read-only metadata.
#[repr(C, align(64))]
#[derive(Debug, Default)]
pub struct Stats {
    pub compiles: AtomicU64,
    pub discarded: AtomicU64,
    pub links: AtomicU64,
    pub links_refused: AtomicU64,
    pub unlinks: AtomicU64,
    pub flushes: AtomicU64,
    pub acks: AtomicU64,
    pub doorbells: AtomicU64,
    pub isb_reqs: AtomicU64,
    pub l2_grows: AtomicU64,
    /// Guest instructions retranslated with split accesses (§5.4) after
    /// faulting in this process.
    pub unaligned: AtomicU64,
    /// Unaligned sites seeded from `.armorcache` files at load: they compile
    /// split from the start instead of faulting first.
    pub unaligned_loaded: AtomicU64,
    /// Unaligned plain loads/stores the host couldn't vouch for (a native
    /// mapping its memory map doesn't track) that reran split from their
    /// recovery stub instead of being emulated (§5.4).
    pub unaligned_retried: AtomicU64,
    /// `Mode::X86` region entries whose x87 `TOP` differed from the one
    /// the region was compiled for (`Reason::X87TopMiss`).
    pub x87_top_misses: AtomicU64,
    /// Writes to pages Armor held read-only (§4.2).
    pub smc_faults: AtomicU64,
    /// Pages promoted to Checked (T2) after hot writes (§4.1).
    pub checked_pages: AtomicU64,
    /// Checked pages demoted back to Protected after a quiet cooldown.
    pub checked_demotes: AtomicU64,
    /// Dispatches that verified a Checked region's guest bytes (`memcmp` path).
    pub checked_dispatches: AtomicU64,
    /// Checked dispatches that found the guest bytes changed.
    pub checked_mismatches: AtomicU64,
    /// Checked regions published with an inline byte check
    /// ([`glue::checked_stub`]): links, L1 and loops enter them.
    pub checked_inline: AtomicU64,
    /// Write faults that overwrote live translated code (`on_write_fault`).
    pub smc_overwrite_faults: AtomicU64,
    /// Small stores into protected code pages finished in software, page kept
    /// protected and only overlapping regions dropped (`on_patch_fault`).
    pub smc_patches: AtomicU64,
    /// Patch stores whose page another thread changed during the writable
    /// window (the whole page's regions dropped).
    pub smc_patch_races: AtomicU64,
    /// Indirect-branch/call inline cache (`IcSite`) sites patched.
    pub ic_patched: AtomicU64,
    /// Regions compiled with an in-region inner loop (`Options.in_region_loops`).
    pub loops_compiled: AtomicU64,
    /// Regions loaded from persistent `.armorcache` files (bypassing JIT).
    pub disk_loaded: AtomicU64,
    /// Regions persisted to `.armorcache` files on `save_disk_caches` / `ProcessTerm`.
    pub disk_saved: AtomicU64,
    /// `.armorcache` files loaded.
    pub disk_files_loaded: AtomicU64,
    /// Segments in the files loaded (more than `disk_files_loaded`: some
    /// held mid-run appends not yet merged), and the time spent reading,
    /// decoding and publishing them (ns, inside `compile_ns`).
    pub disk_segments_loaded: AtomicU64,
    pub disk_load_ns: AtomicU64,
    /// Verified records (code outside a module's immutable sections) in the
    /// files loaded, misses that used one in place of a translation (its
    /// bytes and hints matched), and misses that found one not matching.
    pub disk_verified_loaded: AtomicU64,
    pub disk_verified: AtomicU64,
    pub disk_verify_misses: AtomicU64,
    /// `.armorcache` files written.
    pub disk_files_saved: AtomicU64,
    /// Cold regions compiled with non-empty `.pdata` frame proofs.
    pub pdata_hits: AtomicU64,
    /// `translate` passes run by compiles, retranslations included.
    pub translations: AtomicU64,
    /// Compiles that skipped re-reading guest bytes (fetch #2, §3.6) because
    /// Armor held every source page read-only since before fetch #1.
    pub refetch_skipped: AtomicU64,
    /// Bytes of published hot blocks (header, prologue, hot code).
    pub hot_bytes: AtomicU64,
    /// Bytes of published cold parts (stubs, traps, fault recovery, IC
    /// literals and miss stubs).
    pub cold_bytes: AtomicU64,
    /// Segments appended by mid-run checkpoints (one per module written).
    pub disk_appends: AtomicU64,
    /// Tombstone ranges those segments carried (invalidated on-disk records).
    pub disk_tombstones: AtomicU64,
    /// Mid-run checkpoints' fresh files: modules with nothing on disk to keep.
    pub disk_ckpt_fresh: AtomicU64,
    /// Modules a mid-run checkpoint left for `ProcessTerm` because only a
    /// read-merge-rewrite could save them (torn or replaced file, segment
    /// or size limit).
    pub disk_ckpt_deferred: AtomicU64,
    /// Full writes (`ProcessTerm` only): the delta merged with the existing
    /// file, if any, into one segment.
    pub disk_rewrites: AtomicU64,
    /// Checkpoint ticks that wrote anything, and their total and longest
    /// time on the compiling thread (ns).
    pub disk_ckpts: AtomicU64,
    pub disk_ckpt_ns: AtomicU64,
    pub disk_ckpt_max_ns: AtomicU64,
    /// Time in `compile` (cache loads, translation, publish), total and
    /// longest (ns): what a game thread waits for on a miss.
    pub compile_ns: AtomicU64,
    pub compile_max_ns: AtomicU64,
    /// Dynamic single-thread TSO (`ST-TSO`) compiles, 1T→MT transition flushes,
    /// blocks flushed by the transition, and transition flush latency (ns).
    pub st_tso_compiles: AtomicU64,
    pub st_tso_flushes: AtomicU64,
    pub st_tso_flushed_blocks: AtomicU64,
    pub st_tso_flush_ns: AtomicU64,
    /// Regions compiled as chunked counted loops (`CountedChunk`), and those
    /// using countdown live-exit-flag materialization (`result_exit_flags`).
    pub counted_chunks: AtomicU64,
    pub counted_chunk_exit_flags: AtomicU64,
    /// Total dispatcher entries into translated code (`host.enter` calls).
    pub dispatches: AtomicU64,
    /// Slow-path Rust dispatches re-entering an already-compiled FP/x87 region
    /// (Protected or inline-Checked with `chk_count > 0`) from JIT with
    /// `site == 0` and no poll pending (`arm_fp_slow` / missing
    /// `cold_arm_fp_stub` bounces).
    pub fp_arm_slow: AtomicU64,
    /// Published regions that chained at least one non-contiguous superblock span.
    pub superblocks: AtomicU64,
    /// Guest store PCs marked single-instruction via `mark_single` (inline SMC).
    pub single_marks: AtomicU64,
    /// Post-warmup dead-code compaction flushes triggered by maintenance.
    pub compactions: AtomicU64,
    /// Compiled regions guarded by a 32-bit `Func::ebp_stack_guard` runtime check.
    pub ebp_guarded: AtomicU64,
    /// Compiled regions with zero-guard `[ebp±k]` relaxation via `sp_track` (prologues).
    pub ebp_sp_relaxed: AtomicU64,
    /// Runtime `Reason::EbpNotStack` traps (FPO/non-stack `EBP` permanently recompiled `Tso`).
    pub ebp_not_stack: AtomicU64,
}

impl Stats {
    /// One line for `ARMOR_STATS=1`: the process (`proc=… pid=…`, when the
    /// host knows it), then compiles, cache, SMC and stall counters.
    pub fn line(&self, process: Option<(u64, &str)>) -> alloc::string::String {
        let r = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let ms = |a: &AtomicU64| r(a) / 1_000_000;
        let who = match process {
            Some((pid, name)) => alloc::format!("proc={name} pid={pid} "),
            None => alloc::string::String::new(),
        };
        alloc::format!(
            "armor: stats {who}compiles={} translations={} discarded={} compile_ms={} compile_max_ms={} \
             links={} unlinks={} flushes={} x87_top_misses={} unaligned={} unaligned_loaded={} unaligned_retried={} smc_faults={} \
             smc_patches={} checked_pages={} checked_demotes={} checked_dispatches={} checked_inline={} disk_loaded={} \
             disk_files_loaded={} disk_segments_loaded={} disk_load_ms={} disk_saved={} disk_files_saved={} \
             ckpts={} ckpt_ms={} ckpt_max_ms={} disk_appends={} disk_tombstones={} ckpt_fresh={} \
             ckpt_deferred={} disk_rewrites={} disk_verified_loaded={} disk_verified={} disk_verify_miss={} \
             hot_kb={} cold_kb={} st_compiles={} st_flushes={} st_flushed={} st_flush_ms={} \
             dispatches={} fp_arm_slow={} superblocks={} single_marks={} compactions={} \
             ebp_guarded={} ebp_sp_relaxed={} ebp_not_stack={}\n",
            r(&self.compiles),
            r(&self.translations),
            r(&self.discarded),
            ms(&self.compile_ns),
            ms(&self.compile_max_ns),
            r(&self.links),
            r(&self.unlinks),
            r(&self.flushes),
            r(&self.x87_top_misses),
            r(&self.unaligned),
            r(&self.unaligned_loaded),
            r(&self.unaligned_retried),
            r(&self.smc_faults),
            r(&self.smc_patches),
            r(&self.checked_pages),
            r(&self.checked_demotes),
            r(&self.checked_dispatches),
            r(&self.checked_inline),
            r(&self.disk_loaded),
            r(&self.disk_files_loaded),
            r(&self.disk_segments_loaded),
            ms(&self.disk_load_ns),
            r(&self.disk_saved),
            r(&self.disk_files_saved),
            r(&self.disk_ckpts),
            ms(&self.disk_ckpt_ns),
            ms(&self.disk_ckpt_max_ns),
            r(&self.disk_appends),
            r(&self.disk_tombstones),
            r(&self.disk_ckpt_fresh),
            r(&self.disk_ckpt_deferred),
            r(&self.disk_rewrites),
            r(&self.disk_verified_loaded),
            r(&self.disk_verified),
            r(&self.disk_verify_misses),
            r(&self.hot_bytes) >> 10,
            r(&self.cold_bytes) >> 10,
            r(&self.st_tso_compiles),
            r(&self.st_tso_flushes),
            r(&self.st_tso_flushed_blocks),
            ms(&self.st_tso_flush_ns),
            r(&self.dispatches),
            r(&self.fp_arm_slow),
            r(&self.superblocks),
            r(&self.single_marks),
            r(&self.compactions),
            r(&self.ebp_guarded),
            r(&self.ebp_sp_relaxed),
            r(&self.ebp_not_stack),
        )
    }
}

/// Cache-line-isolated wrapper to prevent false sharing between hot locks
/// and concurrently mutated atomics in [`Cache`].
#[repr(C, align(64))]
struct CachePadded<T>(T);

const _: () = {
    assert!(core::mem::size_of::<CachePadded<AtomicU64>>() == 64);
    assert!(core::mem::size_of::<CachePadded<AtomicUsize>>() == 64);
};

impl<T> core::ops::Deref for CachePadded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Pinned lock-free lookup block owned by [`Cache`] (`Box<SharedLookup>` so
/// its address stays constant across `Cache` moves and can be embedded into
/// `glue::l2_probe`).
#[repr(C, align(64))]
pub(crate) struct SharedLookup {
    pub l2: AtomicPtr<Table>,   // +0
    pub inval_seq: AtomicU64,   // +8
    pub pub_seq: AtomicU64,     // +16
    pub has_reused: AtomicBool, // +24
}

const _: () = {
    assert!(core::mem::offset_of!(SharedLookup, l2) == 0);
    assert!(core::mem::offset_of!(SharedLookup, inval_seq) == 8);
    assert!(core::mem::offset_of!(SharedLookup, pub_seq) == 16);
    assert!(core::mem::offset_of!(SharedLookup, has_reused) == 24);
};

/// Tag an 8-byte-aligned region `entry` for `l2::Table` so the asm L2 probe
/// recovers `l1_host = (tagged & !7) - ((tagged & 7) << 2)` in 3 instructions
/// and bails to Rust when `tag == 1` (Checked region).
#[inline]
fn l2_tagged(entry: u64, info: &RegionInfo) -> u64 {
    debug_assert_eq!(entry & 7, 0);
    if info.checked() {
        entry | 1
    } else {
        let l1 = info.l1_host().expect("non-checked region has l1_host");
        let delta_words = (entry - l1) >> 2;
        debug_assert!(delta_words <= 7 && delta_words != 1);
        entry | delta_words
    }
}

/// Race-free 2-way L1 victim picker (never migrates `way0 -> way1`, which
/// would race with a concurrent invalidator scanning `way = 0..2`).
#[inline]
fn pick_l1_way(l1: &[L1Entry], rip: u64, host: u64) -> &L1Entry {
    let base = l1_set_index(rip) * 2;
    let w0 = &l1[base];
    let w1 = &l1[base + 1];
    let g0 = w0.guest.load(Ordering::Relaxed);
    if g0 == rip {
        return w0;
    }
    let g1 = w1.guest.load(Ordering::Relaxed);
    if g1 == rip {
        return w1;
    }
    if g0 == EMPTY {
        return w0;
    }
    if g1 == EMPTY {
        return w1;
    }
    if (host >> 6) & 1 == 0 { w0 } else { w1 }
}

/// Cold / infrequently contended leaf tables boxed out of [`Cache`] so
/// `size_of::<Cache<H>>()` stays well below the 4 KiB Windows ARM64EC/WoW64
/// stack-probe (`__chkstk`) threshold even when callers construct
/// `Result<Cache<H>, Error>` by value while hot atomics stay `CachePadded`
/// inline.
struct ColdTables {
    /// Pool of detached, unreferenced [`Thread`]s ready for reuse by [`Cache::attach`].
    free_threads: SpinLock<Vec<Thread>>,
    /// In-flight in-process `begin_protect` ranges covering pages not yet in `pages`,
    /// so data-page `mprotect`/`VirtualProtect` calls never leak permanent `PageRec`s.
    pending_protects: SpinLock<Vec<(u64, u64)>>,
    /// Guest instructions whose access crossed 16 bytes (`unaligned_rips`,
    /// §5.4). A leaf lock, outside region metadata, so it outlives unlinks
    /// and flushes.
    unaligned: SpinLock<BTreeSet<u64>>,
    /// `Mode::X86` region starts entered with another x87 `TOP` than their
    /// code assumed, and how often (`Reason::X87TopMiss`). From the second
    /// miss on a start compiles with a dynamic `TOP` (`Options::x87_top =
    /// None`). A leaf lock, like `unaligned`.
    x87_top_misses: SpinLock<BTreeMap<u64, u8>>,
    /// `Mode::X86` Windows (`immutable_teb`) region starts that trapped
    /// `Reason::EbpNotStack` (entered with `ESP < TEB32.StackLimit`, null
    /// `TEB32`, or `EBP` outside `[ESP, TEB32.StackBase)`): recompiled
    /// permanently with `Options::ebp_stack_guard = false`.
    ebp_not_stack: SpinLock<BTreeSet<u64>>,
    /// Preallocated 2-page snapshot buffer for [`Cache::on_patch_fault`], avoiding
    /// heap allocation inside signal/exception handlers (locked only under `PageLock`).
    patch_buf: SpinLock<Box<[u8]>>,
    /// Guest stores that rewrote their own region (inline SMC, §4.2 step
    /// 4): each runs as a one-instruction region, and no region runs past it.
    single: SpinLock<BTreeSet<u64>>,
    /// Exact set of guest page addresses currently in `Checked` state
    /// (leaf lock strictly below `PageLock`), so `maybe_sweep_checked_pages`
    /// runs in O(active_checked) instead of scanning all tracked pages.
    checked_set: SpinLock<BTreeSet<u64>>,
    /// Per-module PE64 `.rdata` and `/volatileMetadata` hints for `Policy::Proven`.
    hints: SpinLock<crate::hints::PolicyHintTable>,
    /// Per-PE-module persistent `.armorcache` staging and load state (leaf lock).
    disk: SpinLock<crate::diskcache::DiskCacheTable>,
    /// Serializes `.armorcache` merges/writes (held across file I/O, never
    /// with another lock taken inside except the `disk` leaf).
    disk_io: SpinLock<()>,
}

pub struct Cache<H: Host> {
    pub host: H,
    mem: CodeMem,
    glue: Glue,
    cfg: Config,
    index: Box<CodeIndex>,
    code: CachePadded<SpinLock<Box<Inner>>>,
    thread_lock: CachePadded<SpinLock<()>>,
    threads: Box<[AtomicPtr<CpuState>]>,
    /// One past the highest occupied index in `threads`, so `each_thread` only
    /// scans active slots instead of all `max_threads` entries.
    threads_hi: CachePadded<AtomicUsize>,
    /// Number of threads currently inside [`Self::each_thread`]: allows
    /// [`Self::detach`] to recycle or drop detached [`Thread`]s immediately
    /// when 0 instead of leaking them until a full cache flush.
    each_thread_readers: CachePadded<AtomicUsize>,
    /// Per-arena bitmask of lazily initialized branch-veneer island headers (`+0..32`).
    island_inited: Box<[AtomicU32]>,
    /// Per-arena bitmask of islands whose persistent direct-EC band (`+32..PERSIST_EC_BYTES`)
    /// has been initialized (never cleared; skipped by `flush_st::discard_code`).
    island_ec_inited: Box<[AtomicU32]>,
    /// Lock-free 256-bit 64 KiB-granularity bloom filter of `guest_rip`,
    /// `ec_target - 4`, and `entry_thunk_pc` covered by active `direct_ec_stubs`.
    direct_ec_bloom: [AtomicU64; 4],
    /// Sticky/live flag indicating at least one persistent direct-EC stub was created.
    has_direct_ec: AtomicBool,
    has_pending_protects: AtomicBool,
    epoch: CachePadded<AtomicU64>,
    /// Highest flush epoch whose Step 3 ack round has finished (every thread
    /// in simulation has acked and left retired arenas).
    completed_epoch: AtomicU64,
    ras_epoch: CachePadded<AtomicU64>,
    flush_owner: AtomicBool,
    /// Monotonic single-thread → multi-thread TSO state:
    /// `0 = ST_ACTIVE`, `1 = MT_TRANSITIONING`, `2 = MT_READY` (sticky).
    mt_state: core::sync::atomic::AtomicU8,
    /// Monotonic `Options::immutable_teb` state: disabled and flushed on the
    /// first translated `WRGSBASE` so subsequent `gs:[0x30/0x40/0x48/0x60]`
    /// loads stay `Ordering::Tso`.
    teb_state: core::sync::atomic::AtomicU8,
    /// Monotonic `Options::wrap_guard` / `Options::wrap_guard_ends` state:
    /// revoked and flushed if the guest ever maps, protects, or frees memory
    /// overlapping a 32-bit wrap-guard window.
    wrap_guard_state: core::sync::atomic::AtomicU8,
    /// Monotonic count of [`Cache::attach`] calls so a 2nd thread always
    /// transitions to `MT_READY` even if the 1st already detached.
    ever_attached: AtomicUsize,
    shared: Box<SharedLookup>,
    barrier: BarrierMode,
    has_unaligned: AtomicBool,
    /// Some module holds `.armorcache` verified records waiting for a miss
    /// (`DiskCacheTable::lookup_verified_entry`): set at load, cleared when the
    /// last store is released.
    has_verified: AtomicBool,
    /// Some large module holds demand-paged `.armorcache` exec records
    /// (`LazyExec`): set at load, cleared when all views drain.
    has_lazy_exec: AtomicBool,
    has_x87_top_misses: AtomicBool,
    has_ebp_not_stack: AtomicBool,
    /// The SMC page tracker (`PageLock`, §4.1), by page address. Order:
    /// CodeLock before PageLock.
    pages: CachePadded<SpinLock<BTreeMap<u64, PageRec>>>,
    /// Lock-free 512-bit 1 MiB granule bloom filter of pages ever tracked in
    /// `pages`: lets `release_pages` (`NtReadFile`) skip all locks in O(1) on
    /// pure data buffers.
    page_bloom: [AtomicU64; 8],
    /// Lock-free 512-bit 1 MiB granule bloom filter of PE modules registered
    /// via `add_pe_hints` (covering both `hints` and `disk` module ranges).
    module_bloom: [AtomicU64; 8],
    /// Monotonic generation seed for fresh `PageRec`s so evicting a page in
    /// `release_pages` and later re-inserting it never collides with an
    /// in-flight `pages_unchanged` snapshot (ABA-free).
    page_gen_seed: AtomicU64,
    /// Monotonic counter bumped on every page-protection/mapping transition
    /// (including untracked pages) so `track_spans` never caches `known_rx = true`
    /// from a stale `host.query` that raced with `RX -> RWX`.
    page_mut_seq: AtomicU64,
    has_single: AtomicBool,
    hints_gen: AtomicU64,
    /// Count of in-flight `invalidate_readonly_hints` calls whose `make_writable`
    /// actually removed/split a `readonly_ranges` entry and are still running
    /// `taint_ro_range` + `unlink_ro_deps`.
    ro_invalidating: AtomicU32,
    /// Timestamp (`host.now_ns()`) of the last quiescent `.armorcache` checkpoint.
    disk_checkpoint_ns: AtomicU64,
    /// Per-arena high-water end address already advised with `MADV_HUGEPAGE`
    /// (lazy 2 MiB bands once an arena crosses 2 MiB; reset on arena discard).
    arena_thp_end: Vec<AtomicUsize>,
    /// Non-zero when `limbo_l2` or `limbo_l2_pending` holds retired L2 tables.
    has_limbo_l2: AtomicBool,
    /// Single-owner non-blocking guard for non-flushing `limbo_l2` reclamation.
    l2_reclaim_owner: AtomicBool,
    /// Bumped under the `disk` lock whenever an invalidation touches a
    /// registered module. A compile reads it before fetching guest bytes and
    /// stages its region only if it is unchanged at `record_compiled` (same
    /// lock), so every staged region is newer than every invalidation still
    /// queued for the module's file (tombstones in the same segment, and the
    /// full merge, keep it).
    disk_inval_seq: AtomicU64,
    /// Boxed cold leaf tables (`free_threads`, `pending_protects`, `unaligned`,
    /// `x87_top_misses`, `patch_buf`, `single`, `hints`, `disk`, `disk_io`).
    cold: Box<ColdTables>,
    /// Live count of `PageRec`s currently in `Checked` state (0 on fast path).
    active_checked: AtomicUsize,
    /// Last `host.now_ns()` when `maybe_sweep_checked_pages` scanned `pages`.
    checked_sweep_ns: AtomicU64,
    /// Guest page address cursor for incremental `maybe_sweep_checked_pages` scans.
    checked_sweep_cursor: AtomicU64,
    /// `host.now_ns()` stored with Release BEFORE `active_checked` drops to 0.
    checked_zero_since: AtomicU64,
    /// Number of automatic post-warmup arena compactions completed (`<= MAX_COMPACTIONS`).
    compactions_done: core::sync::atomic::AtomicU8,
    /// `host.now_ns().max(1)` recorded when the most recent compaction fired (0 before Stage 1).
    last_compact_ns: AtomicU64,
    /// `host.now_ns()` of the most recent non-empty `unlink_batch` (updated `Relaxed`).
    last_unlink_ns: AtomicU64,
    /// Fast hint set under `CodeLock` when the active arena crosses dead-code
    /// compaction thresholds; cleared on flush.
    compact_pending: AtomicBool,
    /// Hot-byte threshold for post-warmup compaction (`COMPACT_MIN_HOT_BYTES`).
    compact_min_hot_bytes: u64,
    /// Small pool of reusable `armor_core::Scratch` + fetch buffers so compiles
    /// avoid heap churn and keep `Cache::compile`'s stack frame tiny (`0 __chkstk`).
    #[allow(clippy::vec_box)]
    scratch_pool: CachePadded<SpinLock<Vec<Box<CompileSlot>>>>,
    pub stats: Stats,
}

const MAX_SCRATCH_POOL: usize = 2;
/// Cap recycled per-record decode scratches kept on each `DecodeBatch` so
/// 33-record `LazyExec` clusters run with minimal heap churn while capping
/// idle per-slot RAM (`<= 16 * 8 KiB = 128 KiB` code buffers).
const MAX_BATCH_SCRATCHES: usize = 16;

#[allow(clippy::large_enum_variant)]
enum BatchItem {
    RoStale(u32),
    Corrupt,
    Ready {
        rip_rva: u32,
        r_rip: u64,
        rf: crate::diskcache::RecordFlags,
        uses_fp: bool,
        compiled: armor_core::backend::Compiled,
    },
}

#[derive(Clone, Copy)]
struct BatchTarget {
    slot: u32,
    entry: u64,
    uses_fp: bool,
    pure_x87: bool,
    skip_l1_poll: bool,
    fp_entry: u64,
    poll_entry: u64,
}

#[derive(Clone, Copy)]
struct PendingLinkExit {
    src_slot: u32,
    src_guest: u64,
    src_uses_fp: bool,
    src_pure_x87: bool,
    off: u32,
    site: u64,
    orig: u32,
    target_rip: u64,
    is_call_cont: bool,
}

/// Reusable heap-boxed staging & pre-decode batch attached to [`CompileSlot`]:
/// decodes `.armorcache` records (and faults in `mmap` pages) completely
/// outside `CodeLock`, and eliminates per-cluster `BTreeMap`/`Vec` allocations
/// inside `publish_cached_batch`.
#[derive(Default)]
struct DecodeBatch {
    items: Vec<BatchItem>,
    scratches: Vec<crate::diskcache::DecodeScratch>,
    /// Per-window `(win, hot_lo, hot_hi, cold_lo, cold_hi)`.
    win_ranges: Vec<(usize, u64, u64, u64, u64)>,
    /// `(guest_rip, tagged_l2_entry)`.
    entries: Vec<(u64, u64)>,
    /// Sorted `(guest_rip, BatchTarget)` for O(log N) intra-batch lookup.
    targets: Vec<(u64, BatchTarget)>,
    /// Flattened linkable direct exits across the whole batch.
    pending_exits: Vec<PendingLinkExit>,
}

impl DecodeBatch {
    fn reclaim(&mut self) {
        for item in self.items.drain(..) {
            if let BatchItem::Ready { compiled, .. } = item
                && self.scratches.len() < MAX_BATCH_SCRATCHES
            {
                let mut sc = crate::diskcache::DecodeScratch::default();
                sc.reclaim(compiled);
                self.scratches.push(sc);
            }
        }
        // Drop high-water eager-batch capacity (> 64) while keeping 33-entry
        // `LazyExec` cluster capacity warm.
        if self.items.capacity() > 64 {
            self.items = Vec::new();
        }
        if self.win_ranges.capacity() > 64 {
            self.win_ranges = Vec::new();
        } else {
            self.win_ranges.clear();
        }
        if self.entries.capacity() > 64 {
            self.entries = Vec::new();
        } else {
            self.entries.clear();
        }
        if self.targets.capacity() > 64 {
            self.targets = Vec::new();
        } else {
            self.targets.clear();
        }
        if self.pending_exits.capacity() > 128 {
            self.pending_exits = Vec::new();
        } else {
            self.pending_exits.clear();
        }
    }
}

struct CompileSlot {
    scratch: armor_core::Scratch,
    decode: crate::diskcache::DecodeScratch,
    batch: Box<DecodeBatch>,
    buf: [u8; MAX_GUEST as usize],
    again: [u8; MAX_GUEST as usize],
    extra_buf: [[u8; armor_core::ir::MAX_EXTRA_SPAN_BYTES]; armor_core::ir::MAX_EXTRA_SPANS],
    extra_again: [u8; armor_core::ir::MAX_EXTRA_SPAN_BYTES],
}

struct ScratchGuard<'a, H: Host> {
    cache: &'a Cache<H>,
    slot: Option<Box<CompileSlot>>,
}

impl<H: Host> core::ops::Deref for ScratchGuard<'_, H> {
    type Target = CompileSlot;
    fn deref(&self) -> &Self::Target {
        self.slot.as_ref().expect("compile slot present")
    }
}

impl<H: Host> core::ops::DerefMut for ScratchGuard<'_, H> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slot.as_mut().expect("compile slot present")
    }
}

impl<H: Host> Drop for ScratchGuard<'_, H> {
    fn drop(&mut self) {
        if let Some(s) = self.slot.take() {
            let mut overflow = None;
            {
                let mut pool = self.cache.scratch_pool.lock_with(|| {});
                if pool.len() < MAX_SCRATCH_POOL {
                    pool.push(s);
                } else {
                    overflow = Some(s);
                }
            }
            drop(overflow);
        }
    }
}

#[inline(never)]
fn alloc_compile_slot() -> Box<CompileSlot> {
    Box::new(CompileSlot {
        scratch: armor_core::Scratch::new(),
        decode: crate::diskcache::DecodeScratch::default(),
        batch: Box::new(DecodeBatch::default()),
        buf: [0u8; MAX_GUEST as usize],
        again: [0u8; MAX_GUEST as usize],
        extra_buf: [[0u8; armor_core::ir::MAX_EXTRA_SPAN_BYTES]; armor_core::ir::MAX_EXTRA_SPANS],
        extra_again: [0u8; armor_core::ir::MAX_EXTRA_SPAN_BYTES],
    })
}

/// Write-fault score that promotes a page to Checked within
/// `CHECKED_WINDOW_NS` (spec §4.1). A fault that overwrites live translated
/// code scores `CHECKED_OVERWRITE_WEIGHT`, any other fault 1: an in-place SMC
/// loop promotes after 4 faults, while a CoreCLR/Mono JIT bump-allocating new
/// methods into fresh bytes needs 16 faults in 250 ms. A Checked page loses
/// direct links, L1, RAS, loops and IC, so a few ~14 µs faults are far cheaper
/// than promoting a JIT code page. Quiet pages demote after `CHECKED_COOLDOWN_NS`.
const CHECKED_FAULTS: u32 = 16;
const CHECKED_OVERWRITE_WEIGHT: u32 = 4;
const CHECKED_WINDOW_NS: u64 = 250_000_000;
/// Base quiet period after which a hot-executed Checked page (e.g. a
/// CoreCLR/Mono JIT code page that finished being filled) demotes back to
/// Protected so its regions can direct-link, fill L1, and use RAS again.
/// Doubles per prior demotion of the page (see [`PageRec::cooldown_ns`]).
const CHECKED_COOLDOWN_NS: u64 = 100_000_000;
const CHECKED_DEMOTE_HITS: u32 = 64;
/// Minimum interval between periodic quiet-Checked sweeps once a full pass
/// completes; drops to `CHECKED_SWEEP_CONT_NS` while draining a large burst
/// (e.g. hundreds of .NET/JVM JIT pages after warmup) in hitch-free batches.
const CHECKED_SWEEP_INTERVAL_NS: u64 = CHECKED_COOLDOWN_NS;
const CHECKED_SWEEP_CONT_NS: u64 = 25_000_000;
/// Per-tick caps for `maybe_sweep_checked_pages`: bound `PageLock` hold time
/// (~50 us max CRC on Apple Silicon) and spread recompile work smoothly across
/// frames without hitches.
const CHECKED_SWEEP_MAX_HASH: usize = 128;
const CHECKED_SWEEP_MAX_DEMOTE: usize = 64;
/// A demoted page that then stays clean in `Protected` this long forgets its
/// demotion history at its next write fault (see [`PageRec::demotions`]).
const DEMOTION_DECAY_NS: u64 = 30_000_000_000;
/// Cost-weighted leaky-bucket promotion parameters for dense code pages whose
/// periodic unpatchable writers fault slower than `CHECKED_WINDOW_NS`.
const HEAT_HALF_LIFE_NS: u64 = 2_000_000_000;
const HEAT_PROMOTE_THRESHOLD: u32 = 256;
const HEAT_MIN_UNLINKED: usize = 16;
/// Window and thresholds distinguishing a streaming JIT bump allocator from
/// repeating co-located data writes on a `Protected` code page.
const FRESH_WRITE_WINDOW_NS: u64 = 10_000_000;
const FRESH_JIT_MAX_BUCKETS: u32 = 4;
const FRESH_JIT_MAX_WRITES: u16 = 16;

/// A guest page the SMC tracker has seen (spec §4.1).
#[derive(Clone, Copy, Debug, Default)]
struct PageRec {
    /// The guest's own protection while Armor holds the page read-only.
    guest: Option<Prot>,
    /// Bumped whenever the page may have changed under a translation.
    generation: u64,
    /// In-flight `NotifyMemoryProtect` calls on this page (§4.1, §4.3).
    protect_pending: u32,
    /// Host timestamp (`now_ns`) until which Armor leaves this page writable
    /// after a cross-process protect-to-writable, so a remote `WriteProcessMemory`
    /// write immediately after its `PreProtect`/`PostProtect(RWX)` does not race
    /// with `track_pages` re-protecting the page RX.
    xproc_write_until: u64,
    /// Checked (T2) state (§4.1): page stays writable and regions verify their
    /// source bytes on entry instead of faulting on every write.
    checked: bool,
    /// Window start and write-fault score toward Checked promotion.
    fault_window_ns: u64,
    fault_count: u32,
    /// Cost-weighted leaky-bucket recompile heat (2 s half-life) for dense
    /// pages hit by periodic unpatchable writers slower than `CHECKED_WINDOW_NS`.
    recompiles_heat: u32,
    recompiles_heat_ns: u64,
    /// Whole-page CRC-32C sampled on Checked promotion / cooldown check so
    /// co-located data writes keep the page Checked instead of falsely demoting.
    checked_page_crc: Option<u32>,
    /// Last `now_ns` when this Checked page promoted, observed a byte change
    /// or demoted (so after a demotion it times the clean `Protected` spell).
    checked_last_change_ns: u64,
    /// Matched Checked dispatches since last byte change or cooldown check.
    checked_hits: u32,
    /// Times this page demoted from Checked (saturating); reset when the page
    /// is freed or reused, or when its next write fault comes after
    /// `DEMOTION_DECAY_NS` clean in `Protected`. Backs off the cooldown so pages with periodic
    /// lazy-trampoline / tier-up patches stop thrashing promote <-> demote.
    demotions: u8,
    /// Window start and count of patch stores (`on_patch_fault`), against
    /// `Config::patch_burst`.
    patch_window_ns: u64,
    patch_count: u32,
    /// Bitmask of 1/64-page buckets on this page previously patched by
    /// `on_patch_fault` (cleared on full page invalidation/release), so repeated
    /// plain-`mov` patches to the same site stay on the patch path while fresh
    /// JIT bump-allocator writes fall through to `on_write_fault`.
    patched_lines: u64,
    /// Conservative union of 1/64-page buckets on this page containing live
    /// translated code (cleared on full page release/flush/write-fault).
    code_lines: u64,
    /// Streaming JIT bump-allocator detector for non-code writes in `on_patch_fault`.
    fresh_window_ns: u64,
    fresh_buckets: u64,
    fresh_count: u16,
    /// An Armor `protect` of this page runs outside `PageLock` (`track_pages`
    /// holding it read-only, `on_write_fault` giving it back). The claimant
    /// owns `guest` until it clears this under `PageLock`: every path that
    /// takes or replaces `guest` waits ([`Cache::lock_pages_quiet`]), compiles
    /// treat the page as busy, and `prescan` does not count it as held.
    busy: bool,
    /// True once `host.query` verified this page is committed `Prot::ReadExec`
    /// (`guest.is_none()`, not Checked, no protect/commit/free since). Cleared
    /// atomically under `PageLock` on every protect, commit, release, drop, or
    /// write fault (`DE-RT-4`), letting `track_spans` skip redundant `query`
    /// syscalls and Step 3's second `PageLock` on cold compiles.
    known_rx: bool,
}

impl PageRec {
    /// Quiet period before this Checked page may demote:
    /// 100 ms, 200 ms, 400 ms, 800 ms, 1.6 s, 3.2 s, 6.4 s, then 12.8 s
    /// (prevents thrashing on periodic 4–10 s heartbeat/anti-cheat writers).
    fn cooldown_ns(&self) -> u64 {
        CHECKED_COOLDOWN_NS << self.demotions.min(7)
    }

    /// Add `weight` to this page's write-fault score, restarting the window
    /// when it has lapsed. True once the score reaches `CHECKED_FAULTS`.
    fn score_fault(&mut self, now: u64, weight: u32) -> bool {
        if self.fault_count == 0 || now.saturating_sub(self.fault_window_ns) >= CHECKED_WINDOW_NS {
            self.fault_window_ns = now;
            self.fault_count = weight;
        } else {
            self.fault_count = self.fault_count.saturating_add(weight);
        }
        self.fault_count >= CHECKED_FAULTS
    }

    /// Decay and add `unlinked` regions to the leaky-bucket heat score. True
    /// when a dense page (`unlinked >= HEAT_MIN_UNLINKED`) crosses the budget.
    fn score_heat(&mut self, now: u64, unlinked: usize) -> bool {
        if self.recompiles_heat != 0 && now > self.recompiles_heat_ns {
            let shift = ((now - self.recompiles_heat_ns) / HEAT_HALF_LIFE_NS).min(31) as u32;
            self.recompiles_heat >>= shift;
        }
        self.recompiles_heat_ns = now;
        self.recompiles_heat = self
            .recompiles_heat
            .saturating_add(u32::try_from(unlinked).unwrap_or(u32::MAX));
        unlinked >= HEAT_MIN_UNLINKED && self.recompiles_heat >= HEAT_PROMOTE_THRESHOLD
    }

    /// Enter Checked (T2) at `now`.
    fn promote(&mut self, now: u64) {
        self.checked = true;
        self.checked_last_change_ns = now;
        self.checked_hits = 0;
    }
}

/// 64-bit mask of 1/64-page buckets overlapping `[lo, hi)` inside page `p` of size `ps`.
fn page_bucket_mask(p: u64, ps: u64, lo: u64, hi: u64) -> u64 {
    let a = lo.max(p);
    let b = hi.min(p.saturating_add(ps));
    if a >= b {
        return 0;
    }
    let shift = ps.trailing_zeros().saturating_sub(6);
    let b0 = ((a - p) >> shift).min(63) as u32;
    let b1 = ((b - 1 - p) >> shift).min(63) as u32;
    let span = b1 - b0 + 1;
    let bits = if span >= 64 {
        u64::MAX
    } else {
        (1u64 << span) - 1
    };
    bits << b0
}

/// Snapshot returned by `track_spans`: up to 6 unique source pages across Span 0
/// and up to `MAX_EXTRA_SPANS` superblock spans.
struct TrackedPages {
    pages: [(u64, u64); 6],
    len: usize,
    checked: bool,
    immutable: bool,
}

/// Page state sampled by `prescan` before fetch #1 of a compile.
struct PreScan {
    /// Bytes read directly from Checked page(s), if all of them were Checked.
    fetched: Option<usize>,
    /// The page at `rip` is Checked or under a cross-process write hold, so
    /// `track_pages` will very likely report Checked: compile for that.
    checked: bool,
    /// `(page, generation)` of each page (from `rip`'s) that Armor already
    /// held read-only, with no protect, Checked state or cross-process hold.
    held: [Option<(u64, u64)>; 2],
}

/// True for pure ARM64 loads `armor-core` emits at fault points; anything else
/// (stores, atomics) is treated conservatively as a write.
fn is_pure_load(w: u32) -> bool {
    // ldapur / ldapurs* (LRCPC2, opc = 01/10/11)
    (w & 0x3f20_0c00 == 0x1900_0000 && ((w >> 22) & 3) != 0)
        // ldur / ldurs* (unscaled, opc != 00)
        || (w & 0x3f20_0c00 == 0x3800_0000 && ((w >> 22) & 3) != 0)
        // ldr / ldrs* (unsigned immediate, opc != 00)
        || (w & 0x3f00_0000 == 0x3900_0000 && ((w >> 22) & 3) != 0)
        // ldr / ldrs* (register offset, opc != 00)
        || (w & 0x3f20_0c00 == 0x3820_0800 && ((w >> 22) & 3) != 0)
        // ldapr / ldar
        || w & 0x3fff_fc00 == 0x38bf_c000
        || w & 0x3fff_fc00 == 0x08df_fc00
        // ldur q / ldr q / ldr q (reg offset)
        || w & 0x3fe0_0c00 == 0x3cc0_0000
        || w & 0x3fc0_0000 == 0x3dc0_0000
        || w & 0xffe0_0c00 == 0x3ce0_0800
        // ldur s/d / ldr s/d
        || w & 0xbfe0_0c00 == 0xbc40_0000
        || w & 0xbfc0_0000 == 0xbd40_0000
        // ldp x / ldp q (signed offset)
        || w & 0xffc0_0000 == 0xa940_0000
        || w & 0xffc0_0000 == 0xad40_0000
        // ldaxp
        || w & 0xffff_8000 == 0xc87f_8000
}

/// If a multi-instruction region executes a guest store before its last
/// instruction, return the `max_insts` cutoff that ends the region right after
/// that store (preserves inline-SMC semantics on writable Checked pages).
fn first_write_before_end(c: &armor_core::backend::Compiled) -> Option<usize> {
    if c.guest_insts <= 1 || c.pcs.len() <= 1 {
        return None;
    }
    let mut earliest: Option<usize> = None;
    for &(host_off, _) in &c.faults {
        let i = host_off as usize;
        if i + 4 > c.code.len() {
            continue;
        }
        let w = u32::from_le_bytes([c.code[i], c.code[i + 1], c.code[i + 2], c.code[i + 3]]);
        if !is_pure_load(w) {
            let idx = c
                .pcs
                .partition_point(|&(o, _)| o <= host_off)
                .saturating_sub(1);
            let gpc = c.pcs[idx].1;
            let first = c.pcs.iter().position(|&(_, p)| p == gpc).unwrap_or(idx);
            let mut ord = 0usize;
            for (j, &(_, p)) in c.pcs[..first].iter().enumerate() {
                if !c.pcs[..j].iter().any(|&(_, prev)| prev == p) {
                    ord += 1;
                }
            }
            let cut = ord + 1;
            if cut < c.guest_insts {
                earliest = Some(earliest.map_or(cut, |e| e.min(cut)));
            }
        }
    }
    earliest
}

/// Whether `info`'s exits may be linked: not a Checked region the
/// dispatcher alone verifies (its CALLs rely on the dispatcher's glue
/// swap), nor one that sets or was compiled for an unmasked MXCSR.
fn links_out(info: &RegionInfo) -> bool {
    (!info.checked() || info.check_entry().is_some())
        && !info.sets_mxcsr()
        && info.mxcsr_masks == MXCSR_ALL_MASKED
}

/// True if any guest access in `c` (a fault point) is not a pure load: a
/// store or an atomic, conservatively.
fn has_guest_store(c: &armor_core::backend::Compiled) -> bool {
    c.faults.iter().any(|&(off, _)| {
        let i = off as usize;
        c.code
            .get(i..i + 4)
            .is_none_or(|b| !is_pure_load(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
    })
}

/// True when `code` loads `W_GLUE_RAS_PUSH` or `W_GLUE_CALL` from `[x28, #off]`.
fn has_call_glue(code: &[u8]) -> bool {
    use crate::rt::off;
    const LDR_X28_BASE: u32 = 0xf940_0000 | (28 << 5);
    let w_push = LDR_X28_BASE | ((off(W_GLUE_RAS_PUSH) / 8) << 10);
    let w_call = LDR_X28_BASE | ((off(W_GLUE_CALL) / 8) << 10);
    code.as_chunks::<4>().0.iter().any(|&b| {
        let w = u32::from_le_bytes(b) & !0x1f;
        w == w_push || w == w_call
    })
}

/// True when `c` contains an in-region inner loop (`Options.in_region_loops`):
/// a self-targeting yield exit back to `rip` plus a backward `cbnz` or `b` back-edge.
fn is_in_region_loop(rip: u64, c: &armor_core::backend::Compiled) -> bool {
    if !c.exits.iter().any(|x| x.target == rip) {
        return false;
    }
    c.code.as_chunks::<4>().0.iter().any(|&b| {
        let w = u32::from_le_bytes(b);
        // 32/64-bit `cbnz` (`bits[30:24] = 0b0110101`) with negative imm19 (`bit 23 = 1`),
        // or unconditional `b` (`bits[31:26] = 0b000101`) with negative imm26 (`bit 25 = 1`).
        (w & 0x7f80_0000) == 0x3580_0000 || (w & 0xfe00_0000) == 0x1600_0000
    })
}

/// True when an ARM64 instruction reads `FPCR` (including `FEAT_AFP`'s
/// `AH`/`NEP`) or reads/writes `FPSR`, so `glue::enter`/`save` must arm
/// the guest FP environment (§5b). Pure-integer NEON instructions and
/// GPR↔FP / 64-bit register `fmov` bit transfers return `false`.
fn is_fp_insn(w: u32) -> bool {
    // `mrs`/`msr` `fpcr` (`0xd51b_4400`/`0xd53b_4400`) or `fpsr` (`0xd51b_4420`/`0xd53b_4420`).
    let sys = w & 0xffdf_ffe0;
    if sys == 0xd51b_4400 || sys == 0xd51b_4420 {
        return true;
    }
    // Not Data Processing — SIMD and Floating Point (bits 27:25 != 111).
    if w & 0x0e00_0000 != 0x0e00_0000 {
        return false;
    }
    // Bit 28 == 1: Scalar FP (`0x1e`/`0x9e`/`0x1f`/`0x9f`) and Scalar AdvSIMD
    // (`0x5e`/`0x7e`/`0x5f`/`0x7f`, e.g. `fcmeq`/`fcmge`/`fcmgt s/d`).
    // All are FP-sensitive except GPR↔FP bit-moves and `fmov d, d`.
    if w & 0x1000_0000 != 0 {
        return !matches!(
            w & 0xffff_fc00,
            0x1e26_0000 | 0x1e27_0000 | 0x9e66_0000 | 0x9e67_0000 | 0x1e60_4000
        );
    }
    // Bit 28 == 0: Vector AdvSIMD.
    // 1. AdvSIMD three-same (`bits[28:24]=01110`, bit 21=1, bit 10=1):
    //    FP ops have `bits[15:14] == 11` (`fadd`/`fsub`/`fmul`/`fdiv`/`fmax`/`fmin`/`fcm*`/`fmla`/...).
    if w & 0x1f20_0400 == 0x0e20_0400 {
        return w & 0x0000_c000 == 0x0000_c000;
    }
    // 2. AdvSIMD two-register misc (`bits[28:24]=01110`, `bits[21:17]=10000`, `bits[11:10]=10`):
    //    FP ops have `opcode` (`bits[16:12]`) in `0b01100..=0b01111` (`fcm* #0`, `fabs`, `fneg`)
    //    or `>= 0b10110` (`fcvtn`, `fcvtl`, `frint*`, `fcvtzs`, `scvtf`, `fsqrt`, `frecpe`, `frsqrte`).
    if w & 0x1f3e_0c00 == 0x0e20_0800 {
        let opc = (w >> 12) & 0x1f;
        return (0b01100..=0b01111).contains(&opc) || opc >= 0b10110;
    }
    // 3. AdvSIMD across-lanes (`bits[28:24]=01110`, `bits[21:17]=11000`, `bits[11:10]=10`):
    //    FP reductions (`fmaxnmv`/`fminnmv`/`fmaxv`/`fminv`) have `opc` in `0b01100..=0b01111`.
    if w & 0x1f3e_0c00 == 0x0e30_0800 {
        let opc = (w >> 12) & 0x1f;
        return (0b01100..=0b01111).contains(&opc);
    }
    // 4. AdvSIMD shift-by-immediate (`bits[28:24]=01111`, bit 10=1, `immh != 0`):
    //    FP fixed-point `scvtf`/`ucvtf`/`fcvtzs`/`fcvtzu` have `bits[15:11] >= 0b11100`.
    if w & 0x1f00_0400 == 0x0f00_0400 {
        let immh = (w >> 19) & 0xf;
        if immh != 0 {
            return ((w >> 11) & 0x1f) >= 0b11100;
        }
        return false;
    }
    // 5. AdvSIMD vector indexed element (`bits[28:24]=01111`, bit 10=0):
    //    FP `fmla`/`fmls`/`fmul`/`fmulx` by element have `bits[15:12]` in `{0001, 0101, 1001}`.
    if w & 0x1f00_0400 == 0x0f00_0000 {
        let opc = (w >> 12) & 0xf;
        return matches!(opc, 0b0001 | 0b0101 | 0b1001);
    }
    false
}

/// True when `code` executes any FP-sensitive ARM64 instruction or accesses
/// `FPCR`/`FPSR`. Pure-integer and integer-NEON regions return `false` so
/// `glue::enter`/`save` can skip `msr fpcr`/`fpsr` (§5b) and the region gets
/// the compact prologue ([`glue::prologue_len_for`]).
pub fn uses_fp_code(code: &[u8]) -> bool {
    code.as_chunks::<4>()
        .0
        .iter()
        .any(|&b| is_fp_insn(u32::from_le_bytes(b)))
}

/// `(prologue_bytes, hot_code_bytes, cold_bytes)` region `c` takes in an arena:
/// zero hot header, `(uses_fp, has_xpwl)` prologue, hot code, and cold code
/// plus IC-miss stubs (`ic`), optional 8-byte cold FP-arming stub (`has_arm_fp`),
/// and the prologue's slow stub.
fn region_bytes(
    c: &armor_core::backend::Compiled,
    ic: bool,
    uses_fp: bool,
    has_xpwl: bool,
    has_arm_fp: bool,
) -> (usize, usize, usize) {
    let hot = c.hot();
    let stubs = if ic && !c.ic_sites.is_empty() {
        ((c.code.len() + 7) & !7) - c.code.len() + c.ic_sites.len() * glue::IC_MISS_STUB
    } else {
        0
    };
    let arm = if has_arm_fp {
        glue::COLD_ARM_FP_STUB
    } else {
        0
    };
    (
        prologue_len_for(uses_fp, has_xpwl),
        hot,
        c.code.len() - hot + stubs + arm + glue::SLOW_STUB + COLD_INFO_BYTES,
    )
}

/// Lay region `c` (guest `rip`) out at `place`: patch its branches between
/// hot and cold code; when `ic`, append an IC-miss stub per patchable IC site
/// to the cold part (recorded in `ic_pool`); optionally append the 8-byte cold
/// FP-arming stub (`arm_target` returns `Some(glue_or_island_target)`) right
/// before the prologue's slow stub; reserve 8 bytes immediately after `slow_stub`
/// for the region's `*const RegionInfo` pointer (`info_off`). Returns
/// `(ic_len, slow_addr, cold_arm_stub_addr, info_off)`, or `None` if a branch
/// can't reach (only a corrupt `.armorcache` record: `alloc` keeps a region's
/// parts in one window).
fn lay_out(
    c: &mut armor_core::backend::Compiled,
    rip: u64,
    place: Place,
    ic: bool,
    pro_len: usize,
    arm_target: impl FnOnce(u64) -> Option<u64>,
    ic_pool: &mut Vec<IcSlot>,
) -> Option<(usize, u64, Option<u64>, usize)> {
    const ORR_X16_XZR_X17: u32 = 0xaa11_03f0;
    const MOVZ_X17_0: u32 = 0xd280_0011;
    const NOP: u32 = 0xd503_201f;
    const BL_PLUS8: u32 = 0x9400_0002;
    let entry = place.block + pro_len as u64;
    let hot = c.hot();
    c.relocate(place.cold.wrapping_sub(entry + hot as u64) as i64)
        .ok()?;
    // Pin the split before stubs grow `code` (`0` means "all of `code`").
    c.hot_len = hot as u32;
    let at = |off: usize| {
        if off < hot {
            entry + off as u64
        } else {
            place.cold + (off - hot) as u64
        }
    };
    let word =
        |code: &[u8], o: usize| u32::from_le_bytes(code[o..o + 4].try_into().unwrap_or([0; 4]));
    let mut n = 0;
    if ic && !c.ic_sites.is_empty() {
        let stubs_off = (c.code.len() + 7) & !7;
        let cold_len = c.code.len().saturating_sub(hot);
        let mut stubs = Vec::with_capacity(c.ic_sites.len() * glue::IC_MISS_STUB);
        for s in &c.ic_sites {
            let slow = s.slow_offset as usize;
            let branch = s.branch_offset as usize;
            let lit = s.literal_offset as usize;
            if slow + 8 > c.code.len()
                || branch + 4 > c.code.len()
                || lit + 8 > c.code.len()
                || !at(lit).is_multiple_of(8)
            {
                continue;
            }
            let orig_branch = word(&c.code, branch);
            if word(&c.code, slow) != ORR_X16_XZR_X17
                || word(&c.code, slow + 4) != MOVZ_X17_0
                || (orig_branch & 0xfc00_0000) != 0x1400_0000
            {
                continue;
            }
            let is_call = s.kind == armor_core::backend::IcKind::Call;
            // Derive `(miss_off, gate_off)` from the relocated `cbnz x16, .Lmiss`
            // immediately preceding `branch` and verify the CMODX gate (`nop` for
            // Jump at `branch - 16`, `bl +8` for Call at `branch - 32`).
            let (miss_off, gate_off) = if branch >= 4 {
                let cbnz = word(&c.code, branch - 4);
                if (cbnz & 0xff00_001f) == 0xb500_0010 {
                    let imm19 = ((((cbnz >> 5) & 0x7_ffff) as i32) << 13) >> 13;
                    let miss_addr = at(branch - 4).wrapping_add((imm19 as i64 * 4) as u64);
                    if miss_addr != at(slow)
                        && miss_addr >= place.cold
                        && miss_addr < place.cold + cold_len as u64
                    {
                        let m_off = hot + (miss_addr - place.cold) as usize;
                        let b_slow_ok = glue::branch(miss_addr, at(slow))
                            .is_some_and(|exp| word(&c.code, m_off) == exp);
                        let g_ok = if is_call {
                            branch >= 32
                                && m_off + 20 <= c.code.len()
                                && word(&c.code, branch - 32) == BL_PLUS8
                                && word(&c.code, m_off + 16) == ORR_X16_XZR_X17
                        } else {
                            branch >= 16
                                && m_off + 8 <= c.code.len()
                                && word(&c.code, branch - 16) == NOP
                                && word(&c.code, m_off + 4) == ORR_X16_XZR_X17
                        };
                        if b_slow_ok && g_ok {
                            let g_off = if is_call { branch - 32 } else { branch - 16 };
                            (m_off as u32, g_off as u32)
                        } else {
                            (u32::MAX, u32::MAX)
                        }
                    } else {
                        (u32::MAX, u32::MAX)
                    }
                } else {
                    (u32::MAX, u32::MAX)
                }
            } else {
                (u32::MAX, u32::MAX)
            };
            let stub_off = stubs_off + stubs.len();
            let Some(stub) = glue::ic_miss_stub(at(stub_off), at(branch)) else {
                continue;
            };
            let Some(b_stub) = glue::branch(at(slow + 4), at(stub_off)) else {
                continue;
            };
            // Single-threaded pre-publish patch: route misses through `ic_miss_stub`
            // until the adaptive state machine promotes the site to bypassed L1/L2.
            c.code[slow + 4..slow + 8].copy_from_slice(&b_stub.to_le_bytes());
            stubs.extend_from_slice(&stub);
            ic_pool.push(IcSlot {
                branch_off: s.branch_offset,
                lit_off: s.literal_offset,
                slow_site_off: s.slow_offset + 4,
                miss_off,
                gate_off,
                orig_branch,
                b_miss_stub: b_stub,
                patched_rip: 0,
                patched_dst_slot: u32::MAX,
                repatch_isb_seq: 0,
                last_miss_rip: 0,
                unpatches: 0,
                poly_misses: 0,
                same_miss_streak: 0,
                is_call,
                bypassed: false,
            });
            n += 1;
        }
        if !stubs.is_empty() {
            c.code.resize(stubs_off, 0);
            c.code.extend_from_slice(&stubs);
        }
    }
    let arm_site = at(c.code.len());
    let arm_stub = if let Some(target) = arm_target(arm_site)
        && let Some(stub) = glue::cold_arm_fp_stub(arm_site, target, entry)
    {
        c.code.extend_from_slice(&stub);
        Some(arm_site)
    } else {
        None
    };
    let slow = at(c.code.len());
    c.code.extend_from_slice(&glue::slow_stub(rip));
    let info_off = c.code.len();
    c.code.extend_from_slice(&[0u8; COLD_INFO_BYTES]);
    Some((n, slow, arm_stub, info_off))
}

/// Metadata returned from dispatch lookup / compile.
#[derive(Clone, Copy)]
struct Target {
    entry: u64,
    pub_seq: u64,
    reused: bool,
    checked: bool,
    has_call: bool,
    uses_fp: bool,
    pure_x87: bool,
    /// Where links and L1 enter the region ([`RegionInfo::l1_host`]):
    /// `None` for a Checked region the dispatcher alone verifies.
    l1_host: Option<u64>,
}

fn writable(p: Prot) -> bool {
    matches!(p, Prot::ReadWrite | Prot::ReadWriteExec)
}

impl<H: Host> core::fmt::Debug for Cache<H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Cache")
            .field("epoch", &self.epoch.load(Ordering::Relaxed))
            .field("stats", &self.stats)
            .finish()
    }
}

// SAFETY: shared state is atomics or behind SpinLocks; raw pointers point
// at memory the cache owns (threads, tables) or the host's code memory.
unsafe impl<H: Host> Sync for Cache<H> {}
// SAFETY: as above.
unsafe impl<H: Host + Send> Send for Cache<H> {}

fn take(x: &mut u64) -> u64 {
    core::mem::replace(x, 0)
}

impl<H: Host> Cache<H> {
    #[inline(never)]
    pub fn new(host: H, cfg: Config) -> Result<Cache<H>, Error> {
        if cfg.arenas < 2 {
            return Err(Error::Internal("arenas must be >= 2".into()));
        }
        if cfg.arena_size > u32::MAX as usize {
            return Err(Error::Internal("arena_size exceeds 4 GiB".into()));
        }
        let total = GLUE_AREA + cfg.arenas * cfg.arena_size;
        let mem = host
            .code_mem(total)
            .map_err(|HostError(e)| Error::Internal(alloc::format!("code_mem: {e}")))?;
        let afp = cfg.opts.features.afp && host.features().afp;
        // `.armorcache` files are named per configuration (`CacheKey::config`).
        let disk_config = crate::diskcache::CacheKey::for_module(
            cfg.build_tag,
            &cfg,
            host.features(),
            crate::hints::PeIdentity::default(),
        )
        .config();
        let shared = Box::new(SharedLookup {
            l2: AtomicPtr::new(Box::into_raw(Box::new(Table::new(cfg.l2_log2)))),
            inval_seq: AtomicU64::new(0),
            pub_seq: AtomicU64::new(0),
            has_reused: AtomicBool::new(false),
        });
        let lrcpc = cfg.opts.features.lrcpc && host.features().lrcpc;
        let lrcpc2 = lrcpc && cfg.opts.features.lrcpc2 && host.features().lrcpc2;
        let g = glue::build_full(
            afp,
            cfg.check_fuel,
            cfg.opts.mode == Mode::X86,
            &*shared as *const SharedLookup as u64,
            host.has_xpwl(),
            cfg.live_fpsr,
            lrcpc,
            lrcpc2,
        )?;
        if g.code.len() > GLUE_AREA {
            return Err(Error::Internal("glue too big".into()));
        }
        // SAFETY: fresh code memory, nothing runs from it yet.
        unsafe {
            host.write_code(mem.exec, &g.code);
            host.flush_icache(mem.exec, g.code.len());
        }
        let lo = mem.exec as u64 + GLUE_AREA as u64;
        // One index slot per 256 arena bytes (393,216 per 96 MiB arena): regions
        // average far more than 256 B, and a full index just ends the arena early.
        let per = (cfg.arena_size / 256).max(16);
        let index = Box::new(CodeIndex {
            lo,
            arena_size: cfg.arena_size as u64,
            arenas: (0..cfg.arenas)
                .map(|k| ArenaIndex::new(lo + (k * cfg.arena_size) as u64, per, cfg.arena_size))
                .collect(),
        });
        let mut arenas: Vec<Arena> = (0..cfg.arenas).map(|_| Arena::default()).collect();
        for a in &mut arenas {
            a.restart(cfg.arena_size);
        }
        arenas[0].ever_used = true;
        let inner = Inner {
            arenas,
            active: 0,
            free: (1..cfg.arenas).rev().collect(),
            retired: Vec::new(),
            by_guest: BTreeMap::new(),
            by_guest_pool: Vec::new(),
            by_guest_free: NO_BY_GUEST,
            flag_deps_by_target: BTreeMap::new(),
            ro_deps_by_page: BTreeMap::new(),
            ro_blocks_by_mod: BTreeMap::new(),
            ro_blocks_legacy: Vec::new(),
            unmasked: BTreeMap::new(),
            native_stubs: BTreeMap::new(),
            direct_ec_stubs: BTreeMap::new(),
            branch_veneers: BTreeMap::new(),
            mxcsr_veneers: BTreeMap::new(),
            limbo_l2: Vec::new(),
            limbo_l2_pending: Vec::new(),
            limbo_slabs: Vec::new(),
            limbo_threads: Vec::new(),
            st_blocks: 0,
            retired_st_epoch: 0,
            teb_blocks: 0,
            retired_teb_epoch: 0,
            epoch_hot_bytes: 0,
            epoch_dead_hot_bytes: 0,
            epoch_unlinks: 0,
        };
        let patch_buf = alloc::vec![0u8; 2 * host.page_size()].into_boxed_slice();
        let st_eligible = cfg.st_tso
            && cfg.opts.policy == armor_core::policy::Policy::Proven
            && !cfg.opts.hw_tso
            && host.os_thread_count() == Some(1);
        let teb_eligible =
            cfg.opts.immutable_teb && cfg.opts.policy == armor_core::policy::Policy::Proven;
        let cold = Box::new(ColdTables {
            free_threads: SpinLock::new(Vec::new()),
            pending_protects: SpinLock::new(Vec::new()),
            unaligned: SpinLock::new(BTreeSet::new()),
            x87_top_misses: SpinLock::new(BTreeMap::new()),
            ebp_not_stack: SpinLock::new(BTreeSet::new()),
            patch_buf: SpinLock::new(patch_buf),
            single: SpinLock::new(BTreeSet::new()),
            checked_set: SpinLock::new(BTreeSet::new()),
            hints: SpinLock::new(crate::hints::PolicyHintTable::new()),
            disk: SpinLock::new(crate::diskcache::DiskCacheTable::new(disk_config)),
            disk_io: SpinLock::new(()),
        });
        let cache = Cache {
            barrier: host.barrier_mode(),
            host,
            mem,
            glue: g.at(mem.exec as u64),
            cfg,
            index,
            code: CachePadded(SpinLock::new(Box::new(inner))),
            thread_lock: CachePadded(SpinLock::new(())),
            threads: (0..cfg.max_threads)
                .map(|_| AtomicPtr::new(core::ptr::null_mut()))
                .collect(),
            threads_hi: CachePadded(AtomicUsize::new(0)),
            each_thread_readers: CachePadded(AtomicUsize::new(0)),
            island_inited: (0..cfg.arenas).map(|_| AtomicU32::new(0)).collect(),
            island_ec_inited: (0..cfg.arenas).map(|_| AtomicU32::new(0)).collect(),
            direct_ec_bloom: core::array::from_fn(|_| AtomicU64::new(0)),
            has_direct_ec: AtomicBool::new(false),
            has_pending_protects: AtomicBool::new(false),
            epoch: CachePadded(AtomicU64::new(1)),
            completed_epoch: AtomicU64::new(1),
            ras_epoch: CachePadded(AtomicU64::new(1)),
            flush_owner: AtomicBool::new(false),
            mt_state: core::sync::atomic::AtomicU8::new(if st_eligible {
                ST_ACTIVE
            } else {
                MT_READY
            }),
            teb_state: core::sync::atomic::AtomicU8::new(if teb_eligible {
                TEB_IMMUTABLE
            } else {
                TEB_DYNAMIC
            }),
            wrap_guard_state: core::sync::atomic::AtomicU8::new(
                if cfg.opts.wrap_guard || cfg.opts.wrap_guard_ends {
                    WG_ACTIVE
                } else {
                    WG_REVOKED
                },
            ),
            ever_attached: AtomicUsize::new(0),
            shared,
            has_unaligned: AtomicBool::new(false),
            has_verified: AtomicBool::new(false),
            has_lazy_exec: AtomicBool::new(false),
            has_x87_top_misses: AtomicBool::new(false),
            has_ebp_not_stack: AtomicBool::new(false),
            pages: CachePadded(SpinLock::new(BTreeMap::new())),
            page_bloom: core::array::from_fn(|_| AtomicU64::new(0)),
            module_bloom: core::array::from_fn(|_| AtomicU64::new(0)),
            page_gen_seed: AtomicU64::new(1),
            page_mut_seq: AtomicU64::new(0),
            has_single: AtomicBool::new(false),
            hints_gen: AtomicU64::new(0),
            ro_invalidating: AtomicU32::new(0),
            disk_checkpoint_ns: AtomicU64::new(0),
            arena_thp_end: (0..cfg.arenas).map(|_| AtomicUsize::new(0)).collect(),
            has_limbo_l2: AtomicBool::new(false),
            l2_reclaim_owner: AtomicBool::new(false),
            disk_inval_seq: AtomicU64::new(0),
            cold,
            active_checked: AtomicUsize::new(0),
            checked_sweep_ns: AtomicU64::new(0),
            checked_sweep_cursor: AtomicU64::new(0),
            checked_zero_since: AtomicU64::new(0),
            compactions_done: core::sync::atomic::AtomicU8::new(0),
            last_compact_ns: AtomicU64::new(0),
            last_unlink_ns: AtomicU64::new(0),
            compact_pending: AtomicBool::new(false),
            compact_min_hot_bytes: COMPACT_MIN_HOT_BYTES,
            scratch_pool: CachePadded(SpinLock::new(Vec::new())),
            stats: Stats::default(),
        };
        // Advise band 0 of arena 0 before its very first write so Linux 4K VM
        // faults 2 MiB THPs from page 0 instead of 4 KiB pages.
        cache.maybe_advise_huge_code(0, 0);
        Ok(cache)
    }

    #[inline(never)]
    fn take_scratch(&self) -> ScratchGuard<'_, H> {
        let pooled = self.scratch_pool.lock_with(|| {}).pop();
        let slot = pooled.unwrap_or_else(alloc_compile_slot);
        ScratchGuard {
            cache: self,
            slot: Some(slot),
        }
    }

    fn bloom_mark(bloom: &[AtomicU64; 8], lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let first = lo >> 20;
        let last = hi.saturating_sub(1) >> 20;
        if last.saturating_sub(first) >= 512 {
            for w in bloom {
                w.store(u64::MAX, Ordering::SeqCst);
            }
            return;
        }
        for g in first..=last {
            let bit = (g & 511) as usize;
            bloom[bit >> 6].fetch_or(1u64 << (bit & 63), Ordering::SeqCst);
        }
    }

    fn bloom_may_hit(bloom: &[AtomicU64; 8], lo: u64, hi: u64) -> bool {
        if lo >= hi {
            return false;
        }
        let first = lo >> 20;
        let last = hi.saturating_sub(1) >> 20;
        if last.saturating_sub(first) >= 512 {
            return bloom.iter().any(|w| w.load(Ordering::SeqCst) != 0);
        }
        for g in first..=last {
            let bit = (g & 511) as usize;
            if (bloom[bit >> 6].load(Ordering::SeqCst) >> (bit & 63)) & 1 != 0 {
                return true;
            }
        }
        false
    }

    fn bloom64k_mark(bloom: &[AtomicU64; 4], lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let first = lo >> 16;
        let last = hi.saturating_sub(1) >> 16;
        if last.saturating_sub(first) >= 256 {
            for w in bloom {
                w.store(u64::MAX, Ordering::Release);
            }
            return;
        }
        for g in first..=last {
            let bit = (g & 255) as usize;
            bloom[bit >> 6].fetch_or(1u64 << (bit & 63), Ordering::Release);
        }
    }

    fn bloom64k_may_hit(bloom: &[AtomicU64; 4], lo: u64, hi: u64) -> bool {
        if lo >= hi {
            return false;
        }
        let first = lo >> 16;
        let last = hi.saturating_sub(1) >> 16;
        if last.saturating_sub(first) >= 256 {
            return bloom.iter().any(|w| w.load(Ordering::Acquire) != 0);
        }
        for g in first..=last {
            let bit = (g & 255) as usize;
            if (bloom[bit >> 6].load(Ordering::Acquire) >> (bit & 63)) & 1 != 0 {
                return true;
            }
        }
        false
    }

    /// Quiesce all cache locks in canonical order (`disk_io` -> `thread_lock` ->
    /// `code` -> `pages` -> `disk`) around a POSIX `fork()` so the child inherits
    /// a lock-free, consistent cache. Call [`ForkGuard::after_fork_child`] in the
    /// child, or drop the guard in the parent.
    pub fn quiesce_for_fork(&self) -> ForkGuard<'_, H> {
        let disk_io = self.cold.disk_io.lock_with(|| {});
        let thread_lock = self.thread_lock.lock_with(|| {});
        let code = self.code.lock_with(|| {});
        let pages = self.lock_pages_quiet(0, u64::MAX);
        let checked_set = self.cold.checked_set.lock_with(|| {});
        let disk = self.cold.disk.lock_with(|| {});
        ForkGuard {
            cache: self,
            _disk_io: disk_io,
            _thread_lock: thread_lock,
            _code: code,
            _pages: pages,
            _checked_set: checked_set,
            disk,
        }
    }

    /// Register parsed PE64 hints (`.rdata` + `/volatileMetadata`) and immutable
    /// executable ranges for a mapped module so `Policy::Proven` and `.armorcache`
    /// can optimize and persist translations for it.
    pub fn add_pe_hints(&self, mut module: crate::hints::ModuleHints) {
        // Mark `module.base..module.end` directly (and `image_base` separately
        // only when relocated, never spanning the gap between them so a distant
        // relocation cannot saturate all 512 bits of `module_bloom`).
        Self::bloom_mark(&self.module_bloom, module.base, module.end);
        if module.identity.image_base != 0 && module.identity.image_base != module.base {
            let img_end = module
                .identity
                .image_base
                .saturating_add(u64::from(module.identity.size_of_image));
            Self::bloom_mark(&self.module_bloom, module.identity.image_base, img_end);
        }
        if !self.cfg.volatile_metadata {
            // Nothing relaxes on metadata, so nothing needs its fences.
            module.metadata_ranges.clear();
            module.volatile_ranges.clear();
        }
        crate::hints::fold_frame_hints(&mut module);
        if self.cfg.disk_cache && !(module.exec_ranges.is_empty() && module.code_ranges.is_empty())
        {
            self.cold.disk.lock_with(|| {}).register_module_code(
                module.identity,
                module.end,
                module.exec_ranges.clone(),
                module.code_ranges.clone(),
            );
        }
        self.cold.hints.lock_with(|| {}).add_module(module);
    }

    /// The `.armorcache` file name this process uses for `identity`
    /// ([`crate::diskcache::cache_filename`] under this configuration).
    pub fn disk_file_name(&self, identity: &crate::hints::PeIdentity) -> alloc::string::String {
        let key = crate::diskcache::CacheKey::for_module(
            self.cfg.build_tag,
            &self.cfg,
            self.host.features(),
            *identity,
        );
        crate::diskcache::cache_filename(identity, key.config())
    }

    /// Remove hints for the module containing `addr` (`NotifyUnmapViewOfSection`
    /// or `MEM_RELEASE`). Returns the removed module's `(base, end)` if present.
    pub fn remove_pe_hints_at(&self, addr: u64) -> Option<(u64, u64)> {
        if self.cfg.disk_cache {
            let mut d = self.cold.disk.lock_with(|| {});
            if let Some((base, end)) = d.remove_containing(addr) {
                let seq = self.disk_inval_seq.fetch_add(1, Ordering::Release) + 1;
                d.note_invalidation(seq, base, end);
            }
        }
        let removed = self.cold.hints.lock_with(|| {}).remove_containing(addr);
        if let Some((base, end)) = removed {
            self.hints_gen.fetch_add(1, Ordering::AcqRel);
            self.unlink_ro_deps(base, end);
        }
        removed
    }

    /// Remove hints for any module overlapping `[lo, hi)` (`NotifyMemoryFree`).
    pub fn remove_pe_hints_range(&self, lo: u64, hi: u64) -> bool {
        if self.cfg.disk_cache {
            self.disk_invalidate(lo, hi, |d| d.remove_overlap(lo, hi));
        }
        let removed = self.cold.hints.lock_with(|| {}).remove_overlap(lo, hi);
        if removed {
            self.hints_gen.fetch_add(1, Ordering::AcqRel);
            self.unlink_ro_deps(lo, hi);
        }
        removed
    }

    /// Selectively unlink any live regions whose `PROOF_READONLY_PAGE` / static
    /// RO jump-table dependencies overlap `[lo, hi)`.
    fn unlink_ro_deps(&self, lo: u64, hi: u64) -> usize {
        let ps = self.host.page_size() as u64;
        let page_lo = lo & !(ps - 1);
        let page_hi = hi.saturating_add(ps - 1) & !(ps - 1);
        let mut g = self.lock_code(None);
        let mut slots = core::mem::take(&mut g.ro_blocks_legacy);
        if !g.ro_blocks_by_mod.is_empty() && lo < hi {
            let mods: Vec<(u64, u64)> = g
                .ro_blocks_by_mod
                .keys()
                .copied()
                .filter(|&(m_base, m_end)| m_base < hi && m_end > lo)
                .collect();
            for k in mods {
                if let Some(s) = g.ro_blocks_by_mod.remove(&k) {
                    slots.extend(s);
                }
            }
        }
        if !g.ro_deps_by_page.is_empty() && page_lo < page_hi {
            let pages: Vec<u64> = g
                .ro_deps_by_page
                .range(page_lo..page_hi)
                .map(|(&p, _)| p)
                .collect();
            for p in pages {
                if let Some(s) = g.ro_deps_by_page.remove(&p) {
                    slots.extend(s);
                }
            }
        }
        if slots.is_empty() {
            return 0;
        }
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        self.unlink_batch(&mut g, &slots)
    }

    /// Remove or split any `readonly_ranges` overlapping `[lo, hi)` when pages
    /// become writable or non-readable/guarded (`NotifyMemoryProtect`), and
    /// selectively unlink any live translations that relied on `PROOF_READONLY_PAGE`
    /// or static RO jump tables (no full cache flush). Returns the number of live
    /// regions unlinked.
    pub fn invalidate_readonly_hints(&self, lo: u64, hi: u64) -> usize {
        if !Self::bloom_may_hit(&self.module_bloom, lo, hi) {
            return 0;
        }
        struct RoInvalGuard<'a>(&'a AtomicU32);
        impl Drop for RoInvalGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        let ro_changed = {
            let mut h = self.cold.hints.lock_with(|| {});
            let (changed, _) = h.make_writable(lo, hi);
            if changed {
                self.hints_gen.fetch_add(1, Ordering::AcqRel);
                self.ro_invalidating.fetch_add(1, Ordering::AcqRel);
            }
            changed
        };
        if !ro_changed {
            // Still remove any `exec_ranges` code pages overlapping `[lo, hi)`
            // (e.g. `VirtualProtect(RW)` on `.text` before first miss), without
            // tainting `ro_tainted` or unlinking unrelated RO-hinted regions.
            if self.cfg.disk_cache {
                self.disk_invalidate(lo, hi, |d| d.taint_writable_range(lo, hi));
            }
            // Wait if a concurrent `VirtualProtect` on the same RO range is
            // still finishing `taint_ro_range` + `unlink_ro_deps`.
            while self.ro_invalidating.load(Ordering::Acquire) != 0 {
                self.host.yield_now();
            }
            return 0;
        }
        let _guard = RoInvalGuard(&self.ro_invalidating);
        if self.cfg.disk_cache {
            self.disk_invalidate(lo, hi, |d| {
                let a = d.taint_writable_range(lo, hi);
                let b = d.taint_ro_range(lo, hi);
                a || b
            });
        }
        self.unlink_ro_deps(lo, hi)
    }

    /// Drain retired `Arc<CacheBuf>` views, waiting briefly for any concurrent
    /// lock-free reader that cloned an `Arc` before `release_all_lazy()` to
    /// finish decoding and release its handle so Windows never sees an open
    /// section mapping during atomic `.armorcache` rename.
    fn drain_retired_bufs(&self, retired: Vec<Arc<crate::host::CacheBuf>>, wait_readers: bool) {
        const MAX_WAIT_YIELDS: u32 = 256;
        const MAX_WAIT_NS: u64 = 50_000_000;
        for buf in retired {
            if wait_readers && Arc::strong_count(&buf) > 1 {
                let t0 = self.host.now_ns();
                let mut yields = 0u32;
                while Arc::strong_count(&buf) > 1
                    && yields < MAX_WAIT_YIELDS
                    && self.host.now_ns().saturating_sub(t0) < MAX_WAIT_NS
                {
                    yields += 1;
                    self.host.yield_now();
                }
            }
            drop(buf);
        }
    }

    /// Persist all dirty per-module `.armorcache` staging tables atomically via
    /// [`Host::cache_write_atomic`] (`ProcessTerm` or explicit test save).
    /// Returns the total number of regions written across all saved files.
    pub fn save_disk_caches(&self) -> usize {
        self.log_stats();
        if !self.cfg.disk_cache {
            return 0;
        }
        let _io = self.cold.disk_io.lock_with(|| {});
        let (snapshots, retired) = {
            let mut d = self.cold.disk.lock_with(|| {});
            // Unmap every `Lazy` and `LazyExec` view outside `self.cold.disk` before
            // atomic renames (`ProcessTerm`) for Windows file-lock safety.
            d.release_all_lazy();
            self.has_verified.store(false, Ordering::Release);
            self.has_lazy_exec.store(false, Ordering::Release);
            (d.take_dirty_snapshots(), d.take_retired_lazy())
        };
        self.drain_retired_bufs(retired, true);
        self.write_disk_snapshots(None, snapshots)
    }

    /// A mid-run checkpoint now (tests and tools): every dirty module, any
    /// quiet time and delta, appending where it can. Returns regions written.
    pub fn checkpoint_disk_caches_now(&self) -> usize {
        if !self.cfg.disk_cache {
            return 0;
        }
        let _io = self.cold.disk_io.lock_with(|| {});
        let now = self.host.now_ns();
        let snapshots = {
            let mut d = self.cold.disk.lock_with(|| {});
            let s = d.take_checkpoint_snapshots(now, 0, usize::MAX, 0);
            self.stats
                .disk_ckpt_deferred
                .fetch_add(d.take_deferred(), Ordering::Relaxed);
            s
        };
        self.write_disk_snapshots(None, snapshots)
    }

    /// `ARMOR_STATS=1`: one [`Stats::line`] to the host log (at most every
    /// 5 s while compiling, and on `ProcessTerm`).
    pub fn log_stats(&self) {
        if self.cfg.stats_log {
            let process = self.host.process();
            let process = process.as_ref().map(|(pid, name)| (*pid, name.as_str()));
            self.host.log(self.stats.line(process).as_bytes());
        }
    }

    /// Write each module's moved-out delta. A mid-run snapshot appends one
    /// segment (regions, tombstones, unaligned RVAs) or writes a fresh file
    /// when nothing on disk needs keeping; it never reads or rewrites an
    /// existing file (an append that finds the file changed puts the delta
    /// back for `ProcessTerm`). Otherwise (`ProcessTerm`) the delta is merged
    /// with the existing `.armorcache` (raw record copy, no decode) and
    /// written atomically. Caller holds `disk_io` so writes for one module
    /// never interleave.
    fn write_disk_snapshots(
        &self,
        st: Option<*mut CpuState>,
        snapshots: Vec<crate::diskcache::DiskSnapshot>,
    ) -> usize {
        use crate::diskcache::{
            CacheKey, MAX_MODULE_CACHE_BYTES, encode_segment_packed, merge_encode_packed,
        };
        let mut total_saved = 0usize;
        let host_features = self.host.features();
        for snap in snapshots {
            if let Some(st) = st {
                // SAFETY: `st` is the calling thread's registered state; ack any
                // pending flush between lock-free disk writes so flushers never stall.
                unsafe { self.ack_if_flush(st) };
            }
            let key =
                CacheKey::for_module(self.cfg.build_tag, &self.cfg, host_features, snap.identity);
            // Mid-run checkpoint: one new segment on the end of the file, if it
            // is still the file this process last read or wrote.
            if let Some(at) = snap.append_at {
                let Some((seg, n)) = encode_segment_packed(
                    &key,
                    &snap.exec_ranges,
                    &snap.pending,
                    &snap.invalidated,
                    &snap.unaligned,
                ) else {
                    // Nothing writable, or a format limit: leave it to `ProcessTerm`.
                    if !(snap.pending.is_empty() && snap.unaligned.is_empty()) {
                        self.stats
                            .disk_ckpt_deferred
                            .fetch_add(1, Ordering::Relaxed);
                        self.cold.disk.lock_with(|| {}).restore_failed(
                            snap.base,
                            &snap.identity,
                            snap.pending,
                            snap.unaligned,
                            true,
                        );
                    }
                    continue;
                };
                if self.host.cache_append(&snap.filename, at, &seg) {
                    total_saved += n;
                    self.stats.disk_saved.fetch_add(n as u64, Ordering::Relaxed);
                    self.stats.disk_files_saved.fetch_add(1, Ordering::Relaxed);
                    self.stats.disk_appends.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .disk_tombstones
                        .fetch_add(snap.invalidated.len() as u64, Ordering::Relaxed);
                    self.cold.disk.lock_with(|| {}).commit_appended(
                        snap.base,
                        &snap.identity,
                        at + seg.len(),
                        snap.invalidated.len(),
                    );
                } else {
                    // Replaced, removed or cut short: only `ProcessTerm` merges it.
                    self.stats
                        .disk_ckpt_deferred
                        .fetch_add(1, Ordering::Relaxed);
                    self.cold.disk.lock_with(|| {}).restore_failed(
                        snap.base,
                        &snap.identity,
                        snap.pending,
                        snap.unaligned,
                        true,
                    );
                }
                continue;
            }
            // A mid-run snapshot without `append_at` has nothing on disk to keep.
            debug_assert!(!(snap.mid_run && snap.read_existing));
            let existing = if snap.read_existing && !snap.mid_run {
                self.host.cache_map(&snap.filename, MAX_MODULE_CACHE_BYTES)
            } else {
                None
            };
            let merged = merge_encode_packed(
                &key,
                existing.as_deref(),
                &snap.exec_ranges,
                &snap.invalidated,
                &snap.pending,
                &snap.unaligned,
            );
            if let Some(ex) = existing.as_ref() {
                self.advise_cold_buf(ex);
            }
            drop(existing);
            // Nothing survived and no file can exist: skip the empty write.
            let empty = merged.rvas.is_empty() && merged.unaligned.is_empty();
            let skip = empty && !snap.read_existing;
            let ok = skip || self.host.cache_write_atomic(&snap.filename, &merged.blob);
            if !ok {
                self.cold.disk.lock_with(|| {}).restore_failed(
                    snap.base,
                    &snap.identity,
                    snap.pending,
                    snap.unaligned,
                    false,
                );
                continue;
            }
            drop(snap.pending);
            let n = merged.rvas.len();
            total_saved += n;
            self.stats.disk_saved.fetch_add(n as u64, Ordering::Relaxed);
            if !empty {
                self.stats.disk_files_saved.fetch_add(1, Ordering::Relaxed);
            }
            if !skip {
                let fresh = if snap.mid_run {
                    &self.stats.disk_ckpt_fresh
                } else {
                    &self.stats.disk_rewrites
                };
                fresh.fetch_add(1, Ordering::Relaxed);
            }
            let saved = merged.into_saved();
            self.cold.disk.lock_with(|| {}).commit_saved(
                snap.base,
                &snap.identity,
                saved,
                snap.invalidated.len(),
            );
        }
        total_saved
    }

    /// Periodically (every 5 s, checked only on cold `compile()` misses) persist
    /// up to 8 dirty PE modules that have been quiet for >= 3 s. Guarantees games
    /// that hard-exit via `TerminateProcess(self)` (bypassing Wine `ProcessTerm`,
    /// e.g. `.NET` `Process.Kill()`) or overlay/power-off still persist `.armorcache`
    /// without slowing short CLI processes or active boot bursts.
    ///
    /// It runs on whichever game thread missed, so it must stay short: a
    /// module whose file this process last read or wrote byte for byte gets
    /// one appended segment with its new regions (O(new regions));
    /// `ProcessTerm` merges the segments back into one. Before 2026-12-12
    /// every checkpoint re-read, re-hashed and rewrote the module's whole file.
    fn maybe_checkpoint_disk_caches(&self, st: *mut CpuState) {
        /// A module's verified records no miss has used for this long are
        /// freed (its boot is over; later misses compile).
        const LAZY_IDLE_NS: u64 = 60_000_000_000;
        const CHECKPOINT_INTERVAL_NS: u64 = 5_000_000_000;
        const QUIET_NS: u64 = 3_000_000_000;
        const MAX_MODULES_PER_TICK: usize = 8;
        if !self.cfg.disk_cache && !self.cfg.stats_log && !self.has_limbo_l2.load(Ordering::Relaxed)
        {
            return;
        }
        let now = self.host.now_ns();
        let last = self.disk_checkpoint_ns.load(Ordering::Relaxed);
        if last == 0 {
            let _ = self.disk_checkpoint_ns.compare_exchange(
                0,
                now.max(1),
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            return;
        }
        if now.saturating_sub(last) < CHECKPOINT_INTERVAL_NS {
            return;
        }
        if self
            .disk_checkpoint_ns
            .compare_exchange(last, now, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        self.log_stats();
        if self.has_limbo_l2.load(Ordering::Acquire) {
            self.try_reclaim_limbo_l2(Some(st));
        }
        if !self.cfg.disk_cache {
            return;
        }
        let (retired, cold_backings) = {
            let mut d = self.cold.disk.lock_with(|| {});
            if self.has_verified.load(Ordering::Acquire) {
                d.release_idle_lazy(now, LAZY_IDLE_NS);
                if !d.has_lazy() {
                    self.has_verified.store(false, Ordering::Release);
                }
            }
            if !d.has_lazy_exec() {
                self.has_lazy_exec.store(false, Ordering::Release);
            }
            let cold = d.take_cold_advise_backings(now);
            let ret = if d.has_retired_lazy() {
                d.take_retired_lazy()
            } else {
                Vec::new()
            };
            (ret, cold)
        };
        for b in &cold_backings {
            self.advise_cold_buf(b);
        }
        drop(cold_backings);
        if !retired.is_empty() {
            self.drain_retired_bufs(retired, false);
        }
        // Another thread is writing: skip this tick instead of waiting.
        let Some(_io) = self.cold.disk_io.try_lock() else {
            return;
        };
        let snapshots = {
            let mut d = self.cold.disk.lock_with(|| {});
            let s = d.take_quiescent_dirty_snapshots(now, QUIET_NS, MAX_MODULES_PER_TICK);
            self.stats
                .disk_ckpt_deferred
                .fetch_add(d.take_deferred(), Ordering::Relaxed);
            s
        };
        if !snapshots.is_empty() {
            self.write_disk_snapshots(Some(st), snapshots);
            let dt = self.host.now_ns().saturating_sub(now);
            self.stats.disk_ckpts.fetch_add(1, Ordering::Relaxed);
            self.stats.disk_ckpt_ns.fetch_add(dt, Ordering::Relaxed);
            self.stats.disk_ckpt_max_ns.fetch_max(dt, Ordering::Relaxed);
        }
    }

    /// Advise the OS to page out a mapped `.armorcache` file view so its clean
    /// file-cache pages do not stay duplicated alongside translated JIT arenas.
    #[inline]
    fn advise_cold_buf(&self, buf: &crate::CacheBuf) {
        if buf.is_mapped() && !buf.is_empty() {
            self.host.advise_cold_cache(buf.as_ptr(), buf.len());
        }
    }

    /// Advise `MADV_HUGEPAGE` one 2 MiB band ahead of `used_end` so each 2 MiB
    /// band already has `VM_HUGEPAGE` set before its first page faults
    /// (`used_end == 0` advises band 0; entering band `N` advises band `N + 1`).
    /// Runs lock-free outside `CodeLock`.
    fn maybe_advise_huge_code(&self, k: usize, used_end: usize) {
        const HUGE: usize = 2 << 20;
        let Some(slot) = self.arena_thp_end.get(k) else {
            return;
        };
        let base = self.arena_base(k) as usize;
        let first_aligned = (base + HUGE - 1) & !(HUGE - 1);
        let arena_end = (base + self.cfg.arena_size) & !(HUGE - 1);
        if arena_end <= first_aligned {
            return;
        }
        let end_addr = base.saturating_add(used_end);
        let want = if end_addr <= first_aligned {
            // Before the first write into band 0: advise band 0 ahead of fault.
            first_aligned.saturating_add(HUGE)
        } else {
            // Inside band `N`: advise band `N + 1` before its first write.
            let band_start = (end_addr - 1) & !(HUGE - 1);
            band_start.saturating_add(2 * HUGE)
        };
        let target = want.min(arena_end);
        if target <= first_aligned {
            return;
        }
        loop {
            let prev = slot.load(Ordering::Relaxed);
            let start = prev.max(first_aligned);
            if target <= start {
                return;
            }
            if slot
                .compare_exchange(prev, target, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                self.host
                    .advise_huge_code(start as *const u8, target - start);
                return;
            }
        }
    }

    /// Cheap rate-limited maintenance tick callable from warm `serve_poll` /
    /// dispatch hits so `limbo_l2` reclamation and 15 s idle `.armorcache`
    /// page-outs still run when a warmed game stops taking compile misses.
    /// Uses per-thread `ticks` (`Thread::maint_ticks`) for zero cross-thread
    /// cache-line writes on hot dispatch.
    #[inline]
    fn maybe_tick_maintenance(&self, st: *mut CpuState, ticks: &mut u32, force: bool) {
        if !self.cfg.disk_cache && !self.cfg.stats_log && !self.has_limbo_l2.load(Ordering::Relaxed)
        {
            return;
        }
        let n = *ticks;
        *ticks = n.wrapping_add(1);
        if force || (n & 63) == 0 {
            self.maybe_checkpoint_disk_caches(st);
        }
    }

    /// Two-phase non-blocking reclamation of retired L2 tables (`limbo_l2`)
    /// without flushing JIT code, L1, or RAS.
    fn try_reclaim_limbo_l2(&self, st: Option<*mut CpuState>) {
        if self
            .l2_reclaim_owner
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let mut to_drop: Vec<*mut Table> = Vec::new();
        let mut need_phase1 = false;
        let mut has_pending = false;
        {
            let mut g = self.lock_code(st);
            if !g.limbo_l2_pending.is_empty() {
                has_pending = true;
            } else if !g.limbo_l2.is_empty() {
                g.limbo_l2_pending = core::mem::take(&mut g.limbo_l2);
                need_phase1 = true;
                has_pending = true;
            } else {
                self.has_limbo_l2.store(false, Ordering::Release);
            }
        }
        if need_phase1 {
            match self.barrier {
                BarrierMode::Membarrier => self.host.process_barrier(),
                BarrierMode::Fence => fence(Ordering::SeqCst),
            }
            let mut signaled = 0usize;
            // SAFETY: registered states stay valid while `each_thread` runs.
            self.each_thread(|p| unsafe {
                if Some(p) != st && word(p, W_IN_SIM).load(Ordering::Acquire) != 0 {
                    word(p, W_POLL).fetch_or(L2_QUIESCE, Ordering::AcqRel);
                    signaled += 1;
                }
            });
            if signaled == 0 {
                let mut g = self.lock_code(st);
                to_drop = core::mem::take(&mut g.limbo_l2_pending);
                if g.limbo_l2.is_empty() {
                    self.has_limbo_l2.store(false, Ordering::Release);
                }
                has_pending = false;
            }
        }
        if has_pending && !need_phase1 {
            let mut busy = false;
            // SAFETY: registered states stay valid while `each_thread` runs.
            self.each_thread(|p| unsafe {
                if Some(p) != st
                    && word(p, W_IN_SIM).load(Ordering::Acquire) != 0
                    && (word(p, W_POLL).load(Ordering::Acquire) & L2_QUIESCE) != 0
                {
                    busy = true;
                }
            });
            if !busy {
                let mut g = self.lock_code(st);
                to_drop = core::mem::take(&mut g.limbo_l2_pending);
                if g.limbo_l2.is_empty() {
                    self.has_limbo_l2.store(false, Ordering::Release);
                }
            }
        }
        self.l2_reclaim_owner.store(false, Ordering::Release);
        for t in to_drop {
            // SAFETY: swapped out before the Dekker barrier and every thread
            // that was in simulation has either reached a poll boundary or left
            // simulation, so no reader holds `&Table`.
            drop(unsafe { Box::from_raw(t) });
        }
    }

    /// Run an invalidation `f` of `[lo, hi)` on the disk table; when it
    /// touched a registered module, bump `disk_inval_seq` and log the range
    /// under the same lock hold.
    fn disk_invalidate(
        &self,
        lo: u64,
        hi: u64,
        f: impl FnOnce(&mut crate::diskcache::DiskCacheTable) -> bool,
    ) {
        let mut d = self.cold.disk.lock_with(|| {});
        if f(&mut d) {
            let seq = self.disk_inval_seq.fetch_add(1, Ordering::Release) + 1;
            d.note_invalidation(seq, lo, hi);
        }
    }

    /// Counts `(modules, readonly_ranges, metadata_ranges)` currently registered.
    pub fn hints_counts(&self) -> (usize, usize, usize) {
        self.cold.hints.lock_with(|| {}).counts()
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn glue(&self) -> Glue {
        self.glue
    }

    /// The lock-free host-pc index (fault handlers keep a pointer to it).
    pub fn index(&self) -> &CodeIndex {
        &self.index
    }

    /// Host range of the code memory (glue + arenas).
    pub fn code_range(&self) -> (u64, u64) {
        let lo = self.mem.exec as u64;
        (lo, lo + self.mem.len as u64)
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Pointer to the cache's sticky "any arena was ever reused" flag (for
    /// fast host entry glue to skip `isb` before the first arena recycle).
    pub fn has_reused_ptr(&self) -> *const AtomicBool {
        &self.shared.has_reused
    }

    /// Pointer to the cache's `pub_seq` counter (for fast host entry glue).
    pub fn pub_seq_ptr(&self) -> *const AtomicU64 {
        &self.shared.pub_seq
    }

    /// Lazily write the fixed 32-byte glue trampolines (`arm_fp`, `l2_probe`/`indirect_exit`)
    /// at the start of island `idx` in arena `k` on first use. Avoids touching
    /// 2 MiB THP pages for small processes (< 125 MiB JIT) and re-initializes
    /// cleanly after `Host::discard_code` (`MADV_DONTNEED`).
    #[inline(never)]
    fn ensure_island(&self, k: usize, idx: usize) {
        if idx >= 32 {
            return;
        }
        let bit = 1u32 << idx;
        if self.island_inited[k].load(Ordering::Acquire) & bit != 0 {
            return;
        }
        let mut buf = [0u8; ISLAND_CORE_HDR];
        // +0:  arm_fp trampoline: ldr x16, .+8; br x16; .quad glue.arm_fp (preserves lr & NZCV)
        buf[0..4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
        buf[4..8].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
        buf[8..16].copy_from_slice(&self.glue.arm_fp.to_le_bytes());
        // +16: IC slow exit trampoline: routes to `glue.l2_probe` when inline L1 already
        //      probed (skips redundant L1 probe, probes L2 + fills L1 in asm!), else
        //      `glue.indirect_exit` (preserves x16 & NZCV).
        let ic_slow_target = if self.cfg.opts.inline_l1_indirect {
            self.glue.l2_probe
        } else {
            self.glue.indirect_exit
        };
        buf[16..20].copy_from_slice(&0x5800_005eu32.to_le_bytes());
        buf[20..24].copy_from_slice(&0xd61f_03c0u32.to_le_bytes());
        buf[24..32].copy_from_slice(&ic_slow_target.to_le_bytes());
        // +32: arm_x87 trampoline: ldr x16, .+8; br x16; .quad glue.arm_x87 (preserves lr & NZCV)
        buf[32..36].copy_from_slice(&0x5800_0050u32.to_le_bytes());
        buf[36..40].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
        buf[40..48].copy_from_slice(&self.glue.arm_x87.to_le_bytes());
        // +48: ras_push trampoline: ldr x16, .+8; br x16; .quad glue.ras_push (preserves lr, x15 & NZCV)
        buf[48..52].copy_from_slice(&0x5800_0050u32.to_le_bytes());
        buf[52..56].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
        buf[56..64].copy_from_slice(&self.glue.ras_push.to_le_bytes());
        // +64: ret trampoline: ldr x30, .+8; br x30; .quad glue.ret (preserves x16 & NZCV)
        buf[64..68].copy_from_slice(&0x5800_005eu32.to_le_bytes());
        buf[68..72].copy_from_slice(&0xd61f_03c0u32.to_le_bytes());
        buf[72..80].copy_from_slice(&self.glue.ret.to_le_bytes());
        let arena_base = self.arena_base(k);
        let (start, _) = island_range(idx, self.cfg.arena_size);
        let addr = arena_base + start as u64;
        // SAFETY: reserved island header in arena `k`, written before any region branches to it.
        unsafe {
            self.host.write_code(addr as *const u8, &buf);
            self.host.flush_icache(addr as *const u8, ISLAND_CORE_HDR);
        }
        self.island_inited[k].fetch_or(bit, Ordering::Release);
    }

    /// Lazily write the persistent ARM64EC section of island `idx` (`+80..+128`:
    /// `ec_slow`, `ec_late`, and `armor_x64_ret` literal) once per `(k, idx)`.
    /// Never discarded by `flush_st` once set.
    #[inline(never)]
    fn ensure_island_ec(
        &self,
        k: usize,
        idx: usize,
        fast_exit: u64,
        ec_late: u64,
        armor_x64_ret: u64,
    ) {
        if idx >= 32 {
            return;
        }
        let bit = 1u32 << idx;
        if self.island_ec_inited[k].load(Ordering::Acquire) & bit != 0 {
            return;
        }
        let mut buf = [0u8; ISLAND_HDR - ISLAND_CORE_HDR];
        // +80 (buf+0): ec_slow trampoline: ldr x30, .+8; br x30; .quad fast_exit
        buf[0..4].copy_from_slice(&0x5800_005eu32.to_le_bytes());
        buf[4..8].copy_from_slice(&0xd61f_03c0u32.to_le_bytes());
        buf[8..16].copy_from_slice(&fast_exit.to_le_bytes());
        // +96 (buf+16): ec_late trampoline: ldr x17, .+8; br x17; .quad ec_late
        buf[16..20].copy_from_slice(&0x5800_0051u32.to_le_bytes());
        buf[20..24].copy_from_slice(&0xd61f_0220u32.to_le_bytes());
        buf[24..32].copy_from_slice(&ec_late.to_le_bytes());
        // +112 (buf+32..40): shared `armor_x64_ret` literal (reached via ±1 MiB PC-rel `ldr lr`)
        buf[32..40].copy_from_slice(&armor_x64_ret.to_le_bytes());
        let arena_base = self.arena_base(k);
        let (start, _) = island_range(idx, self.cfg.arena_size);
        let addr = arena_base + start as u64 + ISLAND_EC_SLOW_OFF;
        // SAFETY: reserved persistent island header in arena `k`, written before any stub jumps to it.
        unsafe {
            self.host.write_code(addr as *const u8, &buf);
            self.host.flush_icache(addr as *const u8, buf.len());
        }
        self.island_ec_inited[k].fetch_or(bit, Ordering::Release);
    }

    /// Lock-free check (safe inside SEH/fault handlers) whether `pc` lies in a
    /// persistent non-discarded direct-EC island band.
    pub fn is_persistent_ec_stub(&self, pc: u64) -> bool {
        if !self.has_direct_ec.load(Ordering::Acquire) || pc < self.index.lo {
            return false;
        }
        let rel = pc - self.index.lo;
        let k = (rel / self.index.arena_size) as usize;
        if k >= self.cfg.arenas {
            return false;
        }
        let ec_mask = self.island_ec_inited[k].load(Ordering::Acquire);
        if ec_mask == 0 {
            return false;
        }
        let off = (rel % self.index.arena_size) as usize;
        for idx in 0..island_count(self.cfg.arena_size).min(32) {
            if ec_mask & (1u32 << idx) == 0 {
                continue;
            }
            let (start, _) = island_range(idx, self.cfg.arena_size);
            if off >= start && off < start + PERSIST_EC_BYTES {
                return true;
            }
        }
        false
    }

    /// If `pc` lies inside a persistent direct-EC stub, return the stub's
    /// embedded `guest_rip` literal (`stub_base + 144`, lock-free).
    pub fn persistent_ec_stub_guest_rip(&self, pc: u64) -> Option<u64> {
        if !self.has_direct_ec.load(Ordering::Acquire) || pc < self.index.lo {
            return None;
        }
        let rel = pc - self.index.lo;
        let k = (rel / self.index.arena_size) as usize;
        if k >= self.cfg.arenas {
            return None;
        }
        let ec_mask = self.island_ec_inited[k].load(Ordering::Acquire);
        if ec_mask == 0 {
            return None;
        }
        let off = (rel % self.index.arena_size) as usize;
        for idx in 0..island_count(self.cfg.arena_size).min(32) {
            if ec_mask & (1u32 << idx) == 0 {
                continue;
            }
            let (start, _) = island_range(idx, self.cfg.arena_size);
            if off >= start && off < start + PERSIST_EC_BYTES {
                let in_band = off - start;
                if in_band < ISLAND_HDR {
                    return None;
                }
                let stub_off = ISLAND_HDR
                    + ((in_band - ISLAND_HDR) / glue::DIRECT_EC_STUB) * glue::DIRECT_EC_STUB;
                let stub_base = self.arena_base(k) + (start + stub_off) as u64;
                // SAFETY: `stub_base` is a committed 128-byte persistent EC stub;
                // `.Llit_guest_rip` sits at `DIRECT_EC_GUEST_RIP_OFF` (+120).
                let rip = unsafe {
                    ((stub_base + glue::DIRECT_EC_GUEST_RIP_OFF as u64) as *const u64)
                        .read_unaligned()
                };
                return (rip != 0).then_some(rip);
            }
        }
        None
    }

    /// Return `glue_target` if within ±128 MiB of `call_site`, else the arena
    /// island's trampoline at `island_off` (always within ±127 MiB).
    fn glue_or_island(
        &self,
        k: usize,
        block: u64,
        call_site: u64,
        glue_target: u64,
        island_off: u64,
    ) -> u64 {
        if glue::branch_like(0x9400_0000, call_site, glue_target).is_some() {
            return glue_target;
        }
        let base = self.arena_base(k);
        if let Some(off) = block.checked_sub(base).map(|d| d as usize)
            && let Some(idx) = island_for_off(off, self.cfg.arena_size)
        {
            self.ensure_island(k, idx);
            let (start, _) = island_range(idx, self.cfg.arena_size);
            return base + start as u64 + island_off;
        }
        glue_target
    }

    /// Return `self.glue.arm_fp` if within ±128 MiB of `call_site` (the cold
    /// `cold_arm_fp_stub` address), else the covering island's `arm_fp` trampoline.
    fn arm_fp_for(&self, k: usize, call_site: u64) -> u64 {
        self.glue_or_island(k, call_site, call_site, self.glue.arm_fp, ISLAND_ARM_FP_OFF)
    }

    /// Return `self.glue.arm_x87` if within ±128 MiB of `call_site` (the cold
    /// `cold_arm_fp_stub` address), else the covering island's `arm_x87` trampoline.
    fn arm_x87_for(&self, k: usize, call_site: u64) -> u64 {
        self.glue_or_island(
            k,
            call_site,
            call_site,
            self.glue.arm_x87,
            ISLAND_ARM_X87_OFF,
        )
    }

    /// For non-Checked, all-masked regions without `inline_ras` (e.g. 32-bit
    /// `Mode::X86`), patch CALL/RET RAS stubs directly to `glue.ras_push`/`glue.ret`
    /// (or the covering arena island trampoline):
    /// - Compact (`indirect_ic` on): `bl .Lras_push_stub` (1 hot insn, `o - 4`)
    ///   → `bl glue.ras_push/island`, and `b .Lret_stub` (1 hot insn in `c.relocs`)
    ///   → `b glue.ret/island` (zero dead bytes in hot L1i).
    /// - Legacy (`indirect_ic` off): `ldr x16, [x28, GLUE_RAS_PUSH]; blr x16`
    ///   → `nop; bl glue.ras_push/island`, and `ldr x30, [x28, GLUE_RET]; br x30`
    ///   → `b glue.ret/island`.
    fn patch_direct_ras(
        &self,
        k: usize,
        block: u64,
        entry: u64,
        cold: u64,
        c: &mut armor_core::backend::Compiled,
    ) {
        const NOP: u32 = 0xd503_201f;
        const BLR_X16: u32 = 0xd63f_0200;
        const BR_X16: u32 = 0xd61f_0200;
        const BR_X30: u32 = 0xd61f_03c0;
        let ldr_ras_push: u32 =
            0xf940_0000 | ((crate::rt::off(W_GLUE_RAS_PUSH) / 8) << 10) | (28 << 5) | 16;
        let ldr_ret: u32 = 0xf940_0000 | ((crate::rt::off(W_GLUE_RET) / 8) << 10) | (28 << 5) | 30;
        let hot = c.hot();
        let cold_len = c.code.len().saturating_sub(hot);
        let word =
            |code: &[u8], o: usize| u32::from_le_bytes(code[o..o + 4].try_into().unwrap_or([0; 4]));
        let host_addr = |o: usize| -> u64 {
            if o < hot {
                entry + o as u64
            } else {
                cold + (o - hot) as u64
            }
        };
        let resolve_branch = |o: usize, w: u32| -> Option<usize> {
            let imm26 = ((w as i32) << 6) >> 6;
            let dst = host_addr(o).wrapping_add((imm26 as i64 * 4) as u64);
            if dst >= cold && dst < cold + cold_len as u64 {
                Some(hot + (dst - cold) as usize)
            } else if dst >= entry && dst < entry + hot as u64 {
                Some((dst - entry) as usize)
            } else {
                None
            }
        };
        for x in &c.exits {
            let o = x.offset as usize;
            if o >= 4 && o + 4 <= c.code.len() {
                let w = word(&c.code, o);
                if (w & 0xfc00_0000) == 0x9400_0000 {
                    let prev = word(&c.code, o - 4);
                    if o < hot
                        && (prev & 0xfc00_0000) == 0x9400_0000
                        && let Some(t) = resolve_branch(o - 4, prev)
                        && t + 8 <= c.code.len()
                        && word(&c.code, t) == ldr_ras_push
                        && word(&c.code, t + 4) == BR_X16
                    {
                        let site = host_addr(o - 4);
                        let target = self.glue_or_island(
                            k,
                            block,
                            site,
                            self.glue.ras_push,
                            ISLAND_RAS_PUSH_OFF,
                        );
                        if let Some(bl) = glue::branch_like(0x9400_0000, site, target) {
                            c.code[o - 4..o].copy_from_slice(&bl.to_le_bytes());
                        }
                    } else if o >= 8
                        && o < hot
                        && word(&c.code, o - 8) == ldr_ras_push
                        && prev == BLR_X16
                    {
                        let site = entry + (o - 4) as u64;
                        let target = self.glue_or_island(
                            k,
                            block,
                            site,
                            self.glue.ras_push,
                            ISLAND_RAS_PUSH_OFF,
                        );
                        if let Some(bl) = glue::branch_like(0x9400_0000, site, target) {
                            c.code[o - 8..o - 4].copy_from_slice(&NOP.to_le_bytes());
                            c.code[o - 4..o].copy_from_slice(&bl.to_le_bytes());
                        }
                    }
                }
            }
        }
        // Compact C1 `Ret`: hot `b .Lret_stub` entries sit in `c.relocs`.
        for &at in &c.relocs {
            let o = at as usize;
            if o + 4 > hot {
                continue;
            }
            let w = word(&c.code, o);
            if (w & 0xfc00_0000) == 0x1400_0000
                && let Some(t) = resolve_branch(o, w)
                && t + 8 <= c.code.len()
                && word(&c.code, t) == ldr_ret
                && word(&c.code, t + 4) == BR_X30
            {
                let site = entry + o as u64;
                let target = self.glue_or_island(k, block, site, self.glue.ret, ISLAND_RET_OFF);
                if let Some(b) = glue::branch(site, target) {
                    c.code[o..o + 4].copy_from_slice(&b.to_le_bytes());
                }
            }
        }
        // Legacy `!indirect_ic` `Ret`: inline `ldr lr, [x28, GLUE_RET]; br lr`.
        let mut o = 0usize;
        while o + 8 <= hot {
            if word(&c.code, o) == ldr_ret && word(&c.code, o + 4) == BR_X30 {
                let site = entry + o as u64;
                let target = self.glue_or_island(k, block, site, self.glue.ret, ISLAND_RET_OFF);
                if let Some(b) = glue::branch(site, target) {
                    c.code[o..o + 4].copy_from_slice(&b.to_le_bytes());
                    o += 8;
                    continue;
                }
            }
            o += 4;
        }
    }

    /// Allocate `size` bytes inside the island covering `site` (for arenas ≥ 128 MiB),
    /// or fall back to normal arena bump allocation for smaller arenas.
    fn alloc_island_bytes(
        &self,
        g: &mut Inner,
        site: u64,
        size: usize,
    ) -> Option<(usize, u64, bool)> {
        let k = g.active;
        let reused = g.arenas[k].reused;
        let base = self.arena_base(k);
        if let Some(off) = site.checked_sub(base).map(|d| d as usize)
            && let Some(idx) = island_for_off(off, self.cfg.arena_size)
        {
            let (start, end) = island_range(idx, self.cfg.arena_size);
            let cap = end - start;
            let used = g.arenas[k].islands[idx];
            let next = used.checked_add(size)?;
            if next > cap {
                return None;
            }
            g.arenas[k].islands[idx] = next;
            return Some((idx, base + (start + used) as u64, reused));
        }
        let (off, _) = g.arenas[k].take(0, size, 0, self.cfg.arena_size, &self.index.arenas[k])?;
        Some((usize::MAX, base + off as u64, reused))
    }

    /// Allocate or reuse a 16-byte branch veneer (`ldr x16, .+8; br x16; .quad target`)
    /// inside the island covering `site` so links spanning > ±128 MiB still direct-link.
    /// Preserves `lr` (for `bl` RSB priming) and `NZCV`.
    fn alloc_branch_veneer(
        &self,
        g: &mut Inner,
        site: u64,
        target: u64,
    ) -> Option<(u64, u64, bool)> {
        let k = g.active;
        let reused = g.arenas[k].reused;
        let base = self.arena_base(k);
        let off = site.checked_sub(base)? as usize;
        let idx = island_for_off(off, self.cfg.arena_size)?;
        if let Some(&(addr, seq)) = g.branch_veneers.get(&(idx, target)) {
            return Some((addr, seq, reused));
        }
        let (_, addr, _) = self.alloc_island_bytes(g, site, 16)?;
        let seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
        buf[4..8].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
        buf[8..16].copy_from_slice(&target.to_le_bytes());
        // SAFETY: freshly allocated 16-byte slot in the active arena's island.
        unsafe {
            self.host.write_code(addr as *const u8, &buf);
            self.host.flush_icache(addr as *const u8, 16);
        }
        g.branch_veneers.insert((idx, target), (addr, seq));
        Some((addr, seq, reused))
    }

    /// Allocate or reuse a 64-byte MXCSR-guarded veneer for a `sets_mxcsr` direct
    /// exit: stays in JIT when all 6 `#XM` exceptions remain masked (`0x1f80`),
    /// otherwise bounces through `glue.poll` so the dispatcher picks an unmasked
    /// region.
    fn alloc_mxcsr_veneer(
        &self,
        g: &mut Inner,
        site: u64,
        target: u64,
        dst_guest: u64,
    ) -> Option<(u64, u64, bool)> {
        let k = g.active;
        let reused = g.arenas[k].reused;
        let base = self.arena_base(k);
        let idx = site
            .checked_sub(base)
            .and_then(|d| island_for_off(d as usize, self.cfg.arena_size))
            .unwrap_or(usize::MAX);
        if let Some(&(addr, seq)) = g.mxcsr_veneers.get(&(idx, target, dst_guest)) {
            return Some((addr, seq, reused));
        }
        let (_, addr, _) = self.alloc_island_bytes(g, site, glue::MXCSR_GUARD_VENEER)?;
        let seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let buf = glue::mxcsr_guard_veneer(target, dst_guest);
        // SAFETY: freshly allocated 64-byte slot in the active arena.
        unsafe {
            self.host.write_code(addr as *const u8, &buf);
            self.host
                .flush_icache(addr as *const u8, glue::MXCSR_GUARD_VENEER);
        }
        g.mxcsr_veneers
            .insert((idx, target, dst_guest), (addr, seq));
        Some((addr, seq, reused))
    }

    /// Allocate or reuse a 32-byte native-exit trampoline reachable from `site`
    /// (in `site`'s island for ≥ 128 MiB arenas). Returns `(stub_addr, pub_seq, arena_reused)`.
    fn alloc_native_stub(
        &self,
        g: &mut Inner,
        site: u64,
        ec_rip: u64,
        handler: u64,
    ) -> Option<(u64, u64, bool)> {
        let k = g.active;
        let reused = g.arenas[k].reused;
        let base = self.arena_base(k);
        let idx = site
            .checked_sub(base)
            .and_then(|d| island_for_off(d as usize, self.cfg.arena_size))
            .unwrap_or(usize::MAX);
        if let Some(&(addr, seq)) = g.native_stubs.get(&(idx, ec_rip, handler)) {
            return Some((addr, seq, reused));
        }
        let (_, addr, _) = self.alloc_island_bytes(g, site, 32)?;
        let seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let mut buf = [0u8; 32];
        // +0:  ldr x16, .+16  (PC+16 = ec_rip)
        // +4:  ldr x30, .+20  (PC+24 = handler)
        // +8:  br  x30
        // +12: nop
        // +16: ec_rip; +24: handler
        buf[0..4].copy_from_slice(&0x5800_0090u32.to_le_bytes());
        buf[4..8].copy_from_slice(&0x5800_00beu32.to_le_bytes());
        buf[8..12].copy_from_slice(&0xd61f_03c0u32.to_le_bytes());
        buf[12..16].copy_from_slice(&0xd503_201fu32.to_le_bytes());
        buf[16..24].copy_from_slice(&ec_rip.to_le_bytes());
        buf[24..32].copy_from_slice(&handler.to_le_bytes());
        // SAFETY: freshly allocated 32-byte range in the active arena.
        unsafe {
            self.host.write_code(addr as *const u8, &buf);
            self.host.flush_icache(addr as *const u8, 32);
        }
        g.native_stubs.insert((idx, ec_rip, handler), (addr, seq));
        Some((addr, seq, reused))
    }

    /// Allocate or reuse a 128-byte persistent direct ARM64EC entry-thunk stub
    /// inside `site`'s island's non-discarded `[ISLAND_HDR, PERSIST_EC_BYTES)`
    /// band. Returns `None` on `< 128 MiB` arenas (no islands) or if the band
    /// is full (caller falls back seamlessly to [`Self::alloc_native_stub`]).
    #[allow(clippy::too_many_arguments)]
    fn alloc_direct_ec_stub(
        &self,
        g: &mut Inner,
        site: u64,
        guest_rip: u64,
        ec_target: u64,
        entry_thunk_pc: u64,
        armor_x64_ret: u64,
        fast_exit: u64,
        ec_late: u64,
    ) -> Option<(DirectEcKey, u64, u64, bool)> {
        let k = g.active;
        let off = site.checked_sub(self.arena_base(k))? as usize;
        let idx = island_for_off(off, self.cfg.arena_size)?;
        self.alloc_direct_ec_stub_in(
            g,
            idx,
            guest_rip,
            ec_target,
            entry_thunk_pc,
            armor_x64_ret,
            fast_exit,
            ec_late,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_direct_ec_stub_in(
        &self,
        g: &mut Inner,
        idx: usize,
        guest_rip: u64,
        ec_target: u64,
        entry_thunk_pc: u64,
        armor_x64_ret: u64,
        fast_exit: u64,
        ec_late: u64,
    ) -> Option<(DirectEcKey, u64, u64, bool)> {
        let k = g.active;
        let reused = g.arenas[k].reused;
        let base = self.arena_base(k);
        let key = (k as u16, idx as u16, guest_rip);
        if let Some(existing) = g.direct_ec_stubs.get(&key) {
            if existing.ec_target == ec_target && existing.entry_thunk_pc == entry_thunk_pc {
                return Some((key, existing.stub_addr, existing.pub_seq, reused));
            }
            // Defense in depth: target/thunk changed without prior invalidation.
            if let Some(old) = g.direct_ec_stubs.remove(&key) {
                self.retire_direct_ec_stub(g, old);
            }
        }
        let used = g.arenas[k].persist_ec[idx];
        let next = used.checked_add(glue::DIRECT_EC_STUB)?;
        if next > PERSIST_EC_BYTES {
            return None;
        }
        let (island_start, _) = island_range(idx, self.cfg.arena_size);
        let island_base = base + island_start as u64;
        let stub_addr = island_base + used as u64;
        let afp = self.cfg.opts.features.afp && self.host.features().afp;
        let buf = glue::direct_ec_stub(
            stub_addr,
            island_base + ISLAND_EC_SLOW_OFF,
            island_base + ISLAND_EC_LATE_OFF,
            island_base + ISLAND_EC_X64_RET_OFF,
            guest_rip,
            ec_target,
            entry_thunk_pc,
            afp,
        )?;
        self.ensure_island_ec(k, idx, fast_exit, ec_late, armor_x64_ret);
        g.arenas[k].persist_ec[idx] = next;
        let seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
        // SAFETY: freshly allocated 128-byte persistent slot in arena `k`'s island.
        unsafe {
            self.host.write_code(stub_addr as *const u8, &buf);
            self.host.flush_icache(stub_addr as *const u8, buf.len());
        }
        Self::bloom64k_mark(
            &self.direct_ec_bloom,
            guest_rip,
            guest_rip.saturating_add(24),
        );
        Self::bloom64k_mark(
            &self.direct_ec_bloom,
            ec_target.saturating_sub(4),
            ec_target.saturating_add(4),
        );
        Self::bloom64k_mark(
            &self.direct_ec_bloom,
            entry_thunk_pc,
            entry_thunk_pc.saturating_add(4),
        );
        self.has_direct_ec.store(true, Ordering::Release);
        g.direct_ec_stubs.insert(
            key,
            DirectEcStub {
                arena: k as u16,
                stub_addr,
                pub_seq: seq,
                guest_rip,
                ec_target,
                entry_thunk_pc,
                incoming: Vec::new(),
            },
        );
        Some((key, stub_addr, seq, reused))
    }

    /// Retire one persistent direct EC stub under `CodeLock`: patch its `+0`
    /// gate from `nop` to `b .Lfallback` (CMODX-safe) and unpatch all incoming
    /// sites in the active arena.
    fn retire_direct_ec_stub(&self, g: &mut Inner, stub: DirectEcStub) {
        // SAFETY: persistent stub `+0` is `nop`; patching `NOP -> B` is CMODX-safe.
        unsafe {
            self.host.write_code(
                stub.stub_addr as *const u8,
                &glue::DIRECT_EC_FALLBACK_PATCH.to_le_bytes(),
            );
            self.host.flush_icache(stub.stub_addr as *const u8, 4);
        }
        if stub.arena == g.active as u16 {
            let k = g.active;
            for inc in stub.incoming {
                self.unpatch_incoming(g, k, inc);
            }
        }
    }

    /// Invalidate any persistent direct ARM64EC entry-thunk stub whose
    /// `guest_rip`, `[ec_target - 4, ec_target + 4)`, or `entry_thunk_pc`
    /// overlaps `[lo, hi)`. Lock-free bloom filter skips non-EC heap mutations
    /// in ~3 ns without taking `CodeLock`.
    pub fn invalidate_native_range(&self, lo: u64, hi: u64) {
        if lo >= hi
            || !self.has_direct_ec.load(Ordering::Acquire)
            || !Self::bloom64k_may_hit(&self.direct_ec_bloom, lo, hi)
        {
            return;
        }
        let mut g = self.lock_code(None);
        let doomed: Vec<DirectEcKey> = g
            .direct_ec_stubs
            .iter()
            .filter_map(|(&key, s)| {
                let g_hit = s.guest_rip < hi && s.guest_rip.saturating_add(24) > lo;
                let t_hit =
                    s.ec_target.saturating_sub(4) < hi && s.ec_target.saturating_add(4) > lo;
                let e_hit = s.entry_thunk_pc < hi && s.entry_thunk_pc.saturating_add(4) > lo;
                (g_hit || t_hit || e_hit).then_some(key)
            })
            .collect();
        for key in doomed {
            if let Some(stub) = g.direct_ec_stubs.remove(&key) {
                self.retire_direct_ec_stub(&mut g, stub);
            }
        }
    }

    /// Invalidate every persistent direct ARM64EC entry-thunk stub (used on
    /// whole-process icache flushes or zero-length memory notifications).
    pub fn invalidate_all_native(&self) {
        if !self.has_direct_ec.load(Ordering::Acquire) {
            return;
        }
        let mut g = self.lock_code(None);
        let all = core::mem::take(&mut g.direct_ec_stubs);
        for (_, stub) in all {
            self.retire_direct_ec_stub(&mut g, stub);
        }
    }

    /// Link a direct exit `site` targeting validated ARM64EC code (`guest_rip`,
    /// `ec_target`, `entry_thunk_pc`) straight to a persistent 128-byte entry-thunk
    /// stub (bypassing `armor_ec_fast_exit`'s EC bitmap & `[x9, #-4]` walk).
    /// Falls back seamlessly to [`Self::alloc_native_stub`] on `< 128 MiB` arenas
    /// or when the persistent island band is full.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state (not currently in simulation).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn link_native_direct(
        &self,
        st: *mut CpuState,
        site: u64,
        guest_rip: u64,
        ec_target: u64,
        entry_thunk_pc: u64,
        armor_x64_ret: u64,
        fast_exit: u64,
        ec_late: u64,
    ) {
        let mut g = self.lock_code(None);
        // SAFETY: the calling thread's own state; epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, site) else {
            return;
        };
        let k = g.active;
        let src = &g.arenas[k].metas[src_slot];
        let src_info = src.info();
        let off = src_info.offset_of(site, 4);
        if src.is_dead() || !links_out(src_info) || off.is_none() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let off = off.unwrap_or(0);
        let Some(orig) = g.arenas[k].sites_pool[src.sites_range()]
            .iter()
            .find(|s| s.off == off)
            .map(|s| s.orig)
        else {
            return;
        };
        let (direct_key, stub, stub_seq, reused) = match self.alloc_direct_ec_stub(
            &mut g,
            site,
            guest_rip,
            ec_target,
            entry_thunk_pc,
            armor_x64_ret,
            fast_exit,
            ec_late,
        ) {
            Some((key, s, seq, r)) => (Some(key), s, seq, r),
            None => {
                let Some((s, seq, r)) = self.alloc_native_stub(&mut g, site, guest_rip, fast_exit)
                else {
                    return;
                };
                (None, s, seq, r)
            }
        };
        if reused && self.request_isb_if_behind(st, stub_seq) {
            return;
        }
        let Some(patched) = glue::branch_like(orig, site, stub) else {
            return;
        };
        // SAFETY: `site` is a patchable `b` or `bl` inside a live region of this epoch.
        unsafe {
            self.host
                .write_code(site as *const u8, &patched.to_le_bytes());
            self.host.flush_icache(site as *const u8, 4);
        }
        if let Some(key) = direct_key
            && let Some(entry) = g.direct_ec_stubs.get_mut(&key)
        {
            entry
                .incoming
                .push(Incoming::direct(src_slot as u32, off, orig));
        }
        self.stats.links.fetch_add(1, Ordering::Relaxed);
    }

    /// Patch an indirect-branch/call `IcSite` targeting validated ARM64EC code
    /// (`guest_rip`, `ec_target`, `entry_thunk_pc`) directly to a persistent
    /// 128-byte entry-thunk stub. Falls back seamlessly to [`Self::alloc_native_stub`].
    ///
    /// # Safety
    /// `st` is the calling thread's registered state (not currently in simulation).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn patch_ic_native_direct(
        &self,
        st: *mut CpuState,
        branch: u64,
        guest_rip: u64,
        ec_target: u64,
        entry_thunk_pc: u64,
        armor_x64_ret: u64,
        fast_exit: u64,
        ec_late: u64,
    ) {
        let mut g = self.lock_code(None);
        // SAFETY: the calling thread's own state; epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, branch) else {
            return;
        };
        let k = g.active;
        let src = &g.arenas[k].metas[src_slot];
        let src_info = src.info();
        let Some(off) = src_info.offset_of(branch, 4).filter(|_| {
            !(src.is_dead()
                || src_info.checked()
                || src_info.sets_mxcsr()
                || src_info.mxcsr_masks != MXCSR_ALL_MASKED)
        }) else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let ic_range = src.ic_range();
        let Some((ic_idx, lit_off, lit_addr, orig_branch, patched_rip, repatch_seq)) = g.arenas[k]
            .ic_pool[ic_range.clone()]
        .iter()
        .enumerate()
        .find(|(_, s)| s.branch_off == off)
        .map(|(i, s)| {
            (
                ic_range.start + i,
                s.lit_off,
                src_info.addr_of(s.lit_off),
                s.orig_branch,
                s.patched_rip,
                s.repatch_isb_seq,
            )
        }) else {
            return;
        };
        if patched_rip != 0 {
            self.handle_ic_state1_miss(&mut g, k, src_slot, ic_idx, guest_rip);
            return;
        }
        let (direct_key, stub, stub_seq, reused) = match self.alloc_direct_ec_stub(
            &mut g,
            branch,
            guest_rip,
            ec_target,
            entry_thunk_pc,
            armor_x64_ret,
            fast_exit,
            ec_late,
        ) {
            Some((key, s, seq, r)) => (Some(key), s, seq, r),
            None => {
                let Some((s, seq, r)) =
                    self.alloc_native_stub(&mut g, branch, guest_rip, fast_exit)
                else {
                    return;
                };
                (None, s, seq, r)
            }
        };
        let need_isb = repatch_seq.max(if reused { stub_seq } else { 0 });
        if self.request_isb_if_behind(st, need_isb) {
            return;
        }
        let Some(b_word) = glue::branch_like(orig_branch, branch, stub) else {
            // SAFETY: 8-byte aligned literal in a live region of this epoch.
            unsafe {
                self.host
                    .write_code(lit_addr as *const u8, &IC_DISABLED.to_le_bytes());
                fence(Ordering::Release);
            }
            let src_info = g.arenas[k].metas[src_slot].info;
            // SAFETY: `src_info` lives in the active arena's slab while `g` is held.
            let src_info = unsafe { &*src_info };
            let slot = &mut g.arenas[k].ic_pool[ic_idx];
            slot.patched_rip = IC_DISABLED;
            slot.patched_dst_slot = u32::MAX;
            self.bypass_ic_slot(src_info, slot);
            return;
        };
        // SAFETY: `branch` and 8-byte aligned `lit_addr` lie inside live region `src_slot`.
        unsafe {
            self.host
                .write_code(branch as *const u8, &b_word.to_le_bytes());
            self.host.flush_icache(branch as *const u8, 4);
            fence(Ordering::Release);
            self.host
                .write_code(lit_addr as *const u8, &guest_rip.to_le_bytes());
        }
        let slot = &mut g.arenas[k].ic_pool[ic_idx];
        slot.patched_rip = guest_rip;
        slot.patched_dst_slot = u32::MAX;
        slot.last_miss_rip = 0;
        slot.poly_misses = 0;
        slot.same_miss_streak = 0;
        if let Some(key) = direct_key
            && let Some(entry) = g.direct_ec_stubs.get_mut(&key)
        {
            entry
                .incoming
                .push(Incoming::ic(src_slot as u32, off, orig_branch, lit_off));
        }
        self.stats.ic_patched.fetch_add(1, Ordering::Relaxed);
    }

    /// If any in-simulation thread's `W_ISB_SEQ` is below `need`, set `ISB_REQ`
    /// on lagging threads and return `true` (caller defers the patch). Updates
    /// the calling thread's own `W_ISB_SEQ` via `isb()` first so single-threaded
    /// SMC re-patches succeed immediately without an extra round-trip.
    fn request_isb_if_behind(&self, st: *mut CpuState, need: u64) -> bool {
        if need == 0 {
            return false;
        }
        // SAFETY: `st` is the calling thread's registered state.
        let mine = unsafe { word(st, W_ISB_SEQ) };
        if mine.load(Ordering::Relaxed) < need {
            isb();
            mine.store(
                self.shared.pub_seq.load(Ordering::Acquire),
                Ordering::Release,
            );
        }
        // Dekker barrier against concurrent `enter_sim` (`W_IN_SIM = 1` -> `isb()`
        // when `has_reused` is set) so no thread entering simulation can miss
        // `repatch_isb_seq` while `min_isb_seq` saw `W_IN_SIM == 0`.
        match self.barrier {
            BarrierMode::Membarrier => self.host.process_barrier(),
            BarrierMode::Fence => fence(Ordering::SeqCst),
        }
        if self.min_isb_seq() >= need {
            return false;
        }
        // SAFETY: registered states stay valid until a flush after detach.
        self.each_thread(|p| unsafe {
            if word(p, W_IN_SIM).load(Ordering::Acquire) != 0
                && word(p, W_ISB_SEQ).load(Ordering::Acquire) < need
            {
                word(p, W_POLL).fetch_or(ISB_REQ, Ordering::AcqRel);
            }
        });
        self.stats.isb_reqs.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Map a host address `addr` inside the active arena to the index in
    /// `g.arenas[g.active].metas` of the published region whose hot block or
    /// cold part contains it.
    fn active_slot_at(&self, g: &Inner, addr: u64) -> Option<usize> {
        let k = g.active;
        let base = self.arena_base(k);
        let off = addr.checked_sub(base)?;
        if off >= self.cfg.arena_size as u64 {
            return None;
        }
        let len = g.arenas[k].metas.len();
        self.index.arenas[k].slot_of(len, addr)
    }

    /// Map an exact block start `block` in the active arena to its `metas` index.
    fn active_slot_exact(&self, g: &Inner, block: u64) -> Option<usize> {
        let slot = self.active_slot_at(g, block)?;
        (self.index.arenas[g.active].start(slot) == block).then_some(slot)
    }

    /// Map a published region `entry` in the active arena to its `metas` index.
    fn active_slot_entry(&self, g: &Inner, entry: u64) -> Option<usize> {
        let slot = self.active_slot_at(g, entry)?;
        (g.arenas[g.active].metas[slot].info().entry == entry).then_some(slot)
    }

    /// Whether `info` may supply cross-region `entry_flags_live` to callers:
    /// immutable RX or SMC-protected (`!checked()`) with all-masked MXCSR.
    /// Shared by `target_flags_cb`, fetch-#2 lookahead re-check, and `flag_deps_ok`
    /// so eligibility can never drift.
    #[inline]
    fn flag_target_eligible(&self, info: &RegionInfo) -> bool {
        (info.immutable() || self.cfg.smc)
            && !info.checked()
            && info.mxcsr_masks == MXCSR_ALL_MASKED
    }

    /// Look up the immutable [`RegionInfo`] of a live published `entry` in O(1)
    /// (zero hot-header bytes, zero binary search).
    #[inline]
    fn region_of_entry(&self, entry: u64) -> &RegionInfo {
        // SAFETY: callers only pass live published region entries whose owning
        // arena slab stays alive while this thread is in simulation or holds CodeLock.
        unsafe { info_at(entry) }
    }

    /// Link a direct exit `site` targeting host-native code `ec_rip` (e.g. an
    /// ARM64EC fast-forward sequence's `jmp rel32`) to a small arena trampoline
    /// that loads `x16 = ec_rip` and jumps straight to `handler`.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state (not currently in simulation).
    pub unsafe fn link_native(&self, st: *mut CpuState, site: u64, ec_rip: u64, handler: u64) {
        let mut g = self.lock_code(None);
        // SAFETY: the calling thread's own state; epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, site) else {
            return;
        };
        let k = g.active;
        let src = &g.arenas[k].metas[src_slot];
        let src_info = src.info();
        let off = src_info.offset_of(site, 4);
        if src.is_dead() || !links_out(src_info) || off.is_none() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let off = off.unwrap_or(0);
        let Some(orig) = g.arenas[k].sites_pool[src.sites_range()]
            .iter()
            .find(|s| s.off == off)
            .map(|s| s.orig)
        else {
            return;
        };
        let Some((stub, stub_seq, reused)) = self.alloc_native_stub(&mut g, site, ec_rip, handler)
        else {
            return;
        };
        if reused && self.request_isb_if_behind(st, stub_seq) {
            return;
        }
        let Some(patched) = glue::branch_like(orig, site, stub) else {
            return;
        };
        // SAFETY: `site` is a patchable `b` or `bl` inside a live region of this epoch.
        unsafe {
            self.host
                .write_code(site as *const u8, &patched.to_le_bytes());
            self.host.flush_icache(site as *const u8, 4);
        }
        self.stats.links.fetch_add(1, Ordering::Relaxed);
    }

    /// Promote an `IcSlot` to direct L1/L2 dispatch under `CodeLock` using
    /// strictly CMODX-safe `{NOP, B, BL}` patches:
    /// 1. `.Lmiss`: `b .Lslow -> nop` (Jump) or `b .Lslow -> b .Ll1_fast` (Call).
    /// 2. `.Lslow + 4`: `b ic_miss_stub -> b glue.l2_probe`/island (or `indirect_exit`).
    /// 3. `.Lgate`: `nop -> b .Ll1_fast` (Jump) or `bl .Lafter_cont -> bl .Lcold_call_poly` (Call).
    /// 4. Mark `slot.bypassed = true`.
    fn bypass_ic_slot(&self, src_info: &RegionInfo, slot: &mut IcSlot) {
        const NOP: u32 = 0xd503_201f;
        if slot.bypassed {
            return;
        }
        if slot.miss_off != u32::MAX {
            let miss_addr = src_info.addr_of(slot.miss_off);
            let miss_word = if slot.is_call {
                let l1_fast = src_info.addr_of(slot.miss_off + 16);
                glue::branch(miss_addr, l1_fast).expect("in-range b .Ll1_fast")
            } else {
                NOP
            };
            // SAFETY: `.Lmiss` is a 4-byte `b` inside live `src_info`; B->NOP / B->B is CMODX-safe.
            unsafe {
                self.host
                    .write_code(miss_addr as *const u8, &miss_word.to_le_bytes());
                self.host.flush_icache(miss_addr as *const u8, 4);
            }
        }
        let slow_site = src_info.addr_of(slot.slow_site_off);
        self.route_ic_slow_to_l1(slow_site, slot.miss_off != u32::MAX);
        if slot.miss_off != u32::MAX && slot.gate_off != u32::MAX {
            let gate_addr = src_info.addr_of(slot.gate_off);
            let target = src_info.addr_of(slot.miss_off + 4);
            let op = if slot.is_call {
                0x9400_0000
            } else {
                0x1400_0000
            };
            if let Some(gate_word) = glue::branch_like(op, gate_addr, target) {
                // SAFETY: `.Lgate` is `nop` (Jump) or `bl` (Call) inside live `src_info`;
                // NOP->B and BL->BL are CMODX-safe.
                unsafe {
                    self.host
                        .write_code(gate_addr as *const u8, &gate_word.to_le_bytes());
                    self.host.flush_icache(gate_addr as *const u8, 4);
                }
            }
        }
        slot.bypassed = true;
    }

    /// Adaptive State-1 IC miss handler under `CodeLock` (`slot.patched_rip != 0`):
    /// - Delay-load recovery: if the same mismatched target `rip` repeats
    ///   `>= 3` times consecutively with `unpatches == 0`, unpatch `T0` cleanly
    ///   so the next call re-monomorphizes to `T1`.
    /// - Polymorphic promotion: else once `poly_misses >= 4`, self-bypass into
    ///   direct L1/L2 dispatch via [`Self::bypass_ic_slot`].
    fn handle_ic_state1_miss(
        &self,
        g: &mut Inner,
        k: usize,
        src_slot: usize,
        ic_idx: usize,
        rip: u64,
    ) {
        let src_info_ptr = g.arenas[k].metas[src_slot].info;
        // SAFETY: `src_info_ptr` lives in the active arena's slab while `g` is held.
        let src_info = unsafe { &*src_info_ptr };
        let (do_delay_unpatch, do_bypass, dst_slot, branch_off, lit_off, orig_branch) = {
            let slot = &mut g.arenas[k].ic_pool[ic_idx];
            if slot.bypassed || slot.patched_rip == IC_DISABLED || slot.patched_rip == rip {
                return;
            }
            if slot.last_miss_rip == rip {
                slot.same_miss_streak = slot.same_miss_streak.saturating_add(1);
            } else {
                slot.last_miss_rip = rip;
                slot.same_miss_streak = 1;
            }
            slot.poly_misses = slot.poly_misses.saturating_add(1);
            let delay = slot.same_miss_streak >= 3 && slot.unpatches == 0;
            let bypass = !delay && slot.poly_misses >= 4;
            (
                delay,
                bypass,
                slot.patched_dst_slot,
                slot.branch_off,
                slot.lit_off,
                slot.orig_branch,
            )
        };
        if do_delay_unpatch {
            let lit_addr = src_info.addr_of(lit_off);
            let branch_addr = src_info.addr_of(branch_off);
            // SAFETY: 8-byte aligned `lit_addr` and 4-byte `branch_addr` lie in live `src_slot`.
            unsafe {
                self.host
                    .write_code(lit_addr as *const u8, &0u64.to_le_bytes());
                fence(Ordering::Release);
                self.host
                    .write_code(branch_addr as *const u8, &orig_branch.to_le_bytes());
                self.host.flush_icache(branch_addr as *const u8, 4);
            }
            let inc = Incoming::ic(src_slot as u32, branch_off, orig_branch, lit_off);
            if dst_slot != u32::MAX {
                g.arenas[k].remove_incoming(dst_slot as usize, inc);
            } else {
                for entry in g.direct_ec_stubs.values_mut() {
                    entry.incoming.retain(|&x| x != inc);
                }
            }
            // Ensure threads re-entering from `W_IN_SIM == 0` execute `isb()`
            // before observing the subsequent IC re-patch (`A1` CMODX barrier).
            self.shared.has_reused.store(true, Ordering::SeqCst);
            let next_seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let slot = &mut g.arenas[k].ic_pool[ic_idx];
            slot.patched_rip = 0;
            slot.patched_dst_slot = u32::MAX;
            slot.repatch_isb_seq = next_seq;
            slot.unpatches = slot.unpatches.saturating_add(1);
            slot.last_miss_rip = 0;
            slot.same_miss_streak = 0;
            slot.poly_misses = 0;
        } else if do_bypass {
            let slot = &mut g.arenas[k].ic_pool[ic_idx];
            self.bypass_ic_slot(src_info, slot);
        }
    }

    /// Once an `IcSite` is promoted to bypassed/disabled, retarget `slow_offset + 4`
    /// from `b ic_miss_stub` straight to `b glue.l2_probe` (when `inline_l1_indirect`
    /// already probed L1!) or `b glue.indirect_exit` (`B → B`, CMODX-safe) so
    /// polymorphic misses skip `ic_miss_stub` and probe L2 + fill L1 in assembly.
    fn route_ic_slow_to_l1(&self, slow_site: u64, has_inline_l1: bool) {
        let direct_target = if has_inline_l1 {
            self.glue.l2_probe
        } else {
            self.glue.indirect_exit
        };
        let target = if glue::branch(slow_site, direct_target).is_some() {
            direct_target
        } else {
            let rel = slow_site.wrapping_sub(self.index.lo);
            let k = (rel / self.index.arena_size) as usize;
            let base = self.arena_base(k);
            let off = slow_site.saturating_sub(base) as usize;
            let Some(idx) = island_for_off(off, self.cfg.arena_size) else {
                return;
            };
            self.ensure_island(k, idx);
            let (start, _) = island_range(idx, self.cfg.arena_size);
            base + start as u64 + ISLAND_INDIRECT_EXIT_OFF
        };
        if let Some(b_l1) = glue::branch(slow_site, target) {
            // SAFETY: `slow_site` is a 4-byte `b` instruction in a live region; B→B is CMODX-safe.
            unsafe {
                self.host
                    .write_code(slow_site as *const u8, &b_l1.to_le_bytes());
                self.host.flush_icache(slow_site as *const u8, 4);
            }
        }
    }

    /// Patch an indirect-branch/call [`armor_core::backend::IcSite`] (`branch` = `branch_offset`)
    /// targeting host-native code `ec_rip` (e.g. a Windows IAT call into an
    /// ARM64EC DLL) directly to a 32-byte native-exit trampoline.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state (not currently in simulation).
    pub unsafe fn patch_ic_native(
        &self,
        st: *mut CpuState,
        branch: u64,
        ec_rip: u64,
        handler: u64,
    ) {
        let mut g = self.lock_code(None);
        // SAFETY: the calling thread's own state; epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, branch) else {
            return;
        };
        let k = g.active;
        let src = &g.arenas[k].metas[src_slot];
        let src_info = src.info();
        let Some(off) = src_info.offset_of(branch, 4).filter(|_| {
            !(src.is_dead()
                || src_info.checked()
                || src_info.sets_mxcsr()
                || src_info.mxcsr_masks != MXCSR_ALL_MASKED)
        }) else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let ic_range = src.ic_range();
        let Some((ic_idx, lit_addr, orig_branch, patched_rip, repatch_seq)) = g.arenas[k].ic_pool
            [ic_range.clone()]
        .iter()
        .enumerate()
        .find(|(_, s)| s.branch_off == off)
        .map(|(i, s)| {
            (
                ic_range.start + i,
                src_info.addr_of(s.lit_off),
                s.orig_branch,
                s.patched_rip,
                s.repatch_isb_seq,
            )
        }) else {
            return;
        };
        if patched_rip != 0 {
            self.handle_ic_state1_miss(&mut g, k, src_slot, ic_idx, ec_rip);
            return;
        }
        let Some((stub, stub_seq, reused)) =
            self.alloc_native_stub(&mut g, branch, ec_rip, handler)
        else {
            return;
        };
        let need_isb = repatch_seq.max(if reused { stub_seq } else { 0 });
        if self.request_isb_if_behind(st, need_isb) {
            return;
        }
        let Some(b_word) = glue::branch_like(orig_branch, branch, stub) else {
            // Out of ±128 MiB range: permanently bypass to fast L1/L2.
            // SAFETY: 8-byte aligned literal in a live region of this epoch.
            unsafe {
                self.host
                    .write_code(lit_addr as *const u8, &IC_DISABLED.to_le_bytes());
                fence(Ordering::Release);
            }
            let src_info = g.arenas[k].metas[src_slot].info;
            // SAFETY: `src_info` lives in the active arena's slab while `g` is held.
            let src_info = unsafe { &*src_info };
            let slot = &mut g.arenas[k].ic_pool[ic_idx];
            slot.patched_rip = IC_DISABLED;
            slot.patched_dst_slot = u32::MAX;
            self.bypass_ic_slot(src_info, slot);
            return;
        };
        // Lock-free IC publish order:
        // 1. Patch `b stub` at `branch` + flush I-cache.
        // 2. Release fence, then publish `ec_rip` (8-byte Release store) into `lit_addr`.
        // Keep `.Lmiss = b .Lslow` and `.Lslow+4 = b ic_miss_stub` for State-1 adaptation.
        // SAFETY: `branch` and 8-byte aligned `lit_addr` lie inside live region `src_slot`.
        unsafe {
            self.host
                .write_code(branch as *const u8, &b_word.to_le_bytes());
            self.host.flush_icache(branch as *const u8, 4);
            fence(Ordering::Release);
            self.host
                .write_code(lit_addr as *const u8, &ec_rip.to_le_bytes());
        }
        let slot = &mut g.arenas[k].ic_pool[ic_idx];
        slot.patched_rip = ec_rip;
        slot.patched_dst_slot = u32::MAX;
        slot.last_miss_rip = 0;
        slot.poly_misses = 0;
        slot.same_miss_streak = 0;
        self.stats.ic_patched.fetch_add(1, Ordering::Relaxed);
    }

    /// Permanently bypass an `IcSite` into direct L1/L2 dispatch so
    /// unpatchable targets (e.g. redirected syscalls) do not re-enter the dispatcher.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state (not currently in simulation).
    pub unsafe fn disable_ic(&self, st: *mut CpuState, branch: u64) {
        let mut g = self.lock_code(None);
        // SAFETY: the calling thread's own state; epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, branch) else {
            return;
        };
        let k = g.active;
        let (info, off, ic_range) = {
            let src = &g.arenas[k].metas[src_slot];
            let src_info = src.info();
            let Some(off) = src_info.offset_of(branch, 4).filter(|_| !src.is_dead()) else {
                return;
            };
            (src.info, off, src.ic_range())
        };
        // SAFETY: `info` lives in the active arena's slab while `g` is held.
        let info = unsafe { &*info };
        if let Some(slot) = g.arenas[k].ic_pool[ic_range]
            .iter_mut()
            .find(|s| s.branch_off == off)
            && !slot.bypassed
        {
            if slot.patched_rip == 0 {
                let lit_addr = info.addr_of(slot.lit_off);
                // SAFETY: 8-byte aligned literal in a live region of this epoch.
                unsafe {
                    self.host
                        .write_code(lit_addr as *const u8, &IC_DISABLED.to_le_bytes());
                    fence(Ordering::Release);
                }
                slot.patched_rip = IC_DISABLED;
            }
            self.bypass_ic_slot(info, slot);
        }
    }

    /// Cache a host-native target (`host`, e.g. `armor_ec_fast_exit`) in `st`'s
    /// L1 for guest address `rip`.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state.
    pub unsafe fn fill_l1_native(&self, st: *mut CpuState, rip: u64, host: u64) {
        // SAFETY: the calling thread's own L1 table.
        let e = pick_l1_way(unsafe { l1_of(st) }, rip, host);
        if e.guest.load(Ordering::Relaxed) == rip && e.host.load(Ordering::Relaxed) == host {
            return;
        }
        e.host.store(host, Ordering::Relaxed);
        e.guest.store(rip, Ordering::Release);
    }

    /// Allocate or reuse a persistent 128-byte direct ARM64EC entry-thunk stub
    /// for polymorphic indirect calls (`site == 0`) and install it in `st`'s L1
    /// for `guest_rip`, falling back to `fast_exit` on `< 128 MiB` arenas or
    /// when the persistent band is full.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state (not currently in simulation).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fill_l1_native_direct(
        &self,
        st: *mut CpuState,
        guest_rip: u64,
        ec_target: u64,
        entry_thunk_pc: u64,
        armor_x64_ret: u64,
        fast_exit: u64,
        ec_late: u64,
    ) {
        let host = {
            let mut g = self.lock_code(None);
            if island_count(self.cfg.arena_size) > 0
                && let Some((_, stub, stub_seq, reused)) = self.alloc_direct_ec_stub_in(
                    &mut g,
                    0,
                    guest_rip,
                    ec_target,
                    entry_thunk_pc,
                    armor_x64_ret,
                    fast_exit,
                    ec_late,
                )
                && (!reused || !self.request_isb_if_behind(st, stub_seq))
            {
                stub
            } else {
                fast_exit
            }
        };
        // SAFETY: `st` is the calling thread's registered state.
        unsafe { self.fill_l1_native(st, guest_rip, host) };
    }

    // ---- threads ----

    /// Whether dynamic single-thread TSO bypass (`ST-TSO`) is currently active.
    pub fn is_single_threaded(&self) -> bool {
        self.mt_state.load(Ordering::Acquire) == ST_ACTIVE
    }

    /// Monotonically transition this cache from `ST_ACTIVE` to `MT_READY`,
    /// synchronously flushing any `PROOF_SINGLE_THREAD` code and waiting until
    /// every thread in simulation has acked out of retired arenas.
    ///
    /// Safe to call concurrently from multiple threads; once `MT_READY`, this
    /// is a single `Acquire` load (zero locks, zero oscillation).
    pub fn force_multi_thread(&self, st: Option<*mut CpuState>) {
        if self.mt_state.load(Ordering::Acquire) == MT_READY {
            return;
        }
        match self.mt_state.compare_exchange(
            ST_ACTIVE,
            MT_TRANSITIONING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let t0 = self.host.now_ns();
                let (st_blocks, retired_ep, seen_ep) = {
                    let g = self.lock_code(st);
                    (g.st_blocks, g.retired_st_epoch, self.epoch())
                };
                let wait_ep = if st_blocks > 0 {
                    self.flush_st(st, seen_ep);
                    seen_ep + 1
                } else {
                    retired_ep
                };
                // Wait even if a racing flush retired ST-TSO blocks before us.
                while wait_ep != 0 && self.completed_epoch.load(Ordering::Acquire) < wait_ep {
                    if let Some(st) = st {
                        // SAFETY: caller's own registered state.
                        unsafe { self.ack_if_flush(st) };
                    }
                    self.host.yield_now();
                }
                if st_blocks > 0 {
                    if self.cfg.disk_cache {
                        self.cold.disk.lock_with(|| {}).reset_loaded_after_flush();
                    }
                    let dt = self.host.now_ns().saturating_sub(t0);
                    self.stats.st_tso_flushes.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .st_tso_flushed_blocks
                        .fetch_add(st_blocks, Ordering::Relaxed);
                    self.stats.st_tso_flush_ns.fetch_add(dt, Ordering::Relaxed);
                }
                self.mt_state.store(MT_READY, Ordering::Release);
            }
            Err(MT_READY) => {}
            Err(_) => {
                while self.mt_state.load(Ordering::Acquire) != MT_READY {
                    if let Some(st) = st {
                        // SAFETY: caller's own registered state.
                        unsafe { self.ack_if_flush(st) };
                    }
                    self.host.yield_now();
                }
            }
        }
    }

    /// Permanently disable `Options::immutable_teb` for this process and flush
    /// any previously compiled `PROOF_IMMUTABLE_TEB` regions (including cached
    /// `.armorcache` blocks) before a translated `WRGSBASE` can execute.
    pub fn disable_immutable_teb(&self, st: Option<*mut CpuState>) {
        if self.teb_state.load(Ordering::Acquire) == TEB_DYNAMIC {
            return;
        }
        match self.teb_state.compare_exchange(
            TEB_IMMUTABLE,
            TEB_FLUSHING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let (teb_blocks, retired_ep, seen_ep, had_disk) = {
                    let g = self.lock_code(st);
                    (
                        g.teb_blocks,
                        g.retired_teb_epoch,
                        self.epoch(),
                        self.stats.disk_loaded.load(Ordering::Relaxed) > 0,
                    )
                };
                let need_flush = teb_blocks > 0 || had_disk;
                let wait_ep = if need_flush {
                    self.flush_st(st, seen_ep);
                    seen_ep + 1
                } else {
                    retired_ep
                };
                while wait_ep != 0 && self.completed_epoch.load(Ordering::Acquire) < wait_ep {
                    if let Some(st) = st {
                        // SAFETY: caller's own registered state.
                        unsafe { self.ack_if_flush(st) };
                    }
                    self.host.yield_now();
                }
                if need_flush {
                    self.has_lazy_exec.store(false, Ordering::Release);
                    if self.cfg.disk_cache {
                        self.cold.disk.lock_with(|| {}).reset_loaded_after_flush();
                    }
                }
                self.teb_state.store(TEB_DYNAMIC, Ordering::Release);
            }
            Err(TEB_DYNAMIC) => {}
            Err(_) => {
                while self.teb_state.load(Ordering::Acquire) != TEB_DYNAMIC {
                    if let Some(st) = st {
                        // SAFETY: caller's own registered state.
                        unsafe { self.ack_if_flush(st) };
                    }
                    self.host.yield_now();
                }
            }
        }
    }

    /// Permanently disable `Options::wrap_guard` and `Options::wrap_guard_ends`
    /// for this process and synchronously flush all translations (including
    /// cached `.armorcache` blocks) if a guest memory operation overlaps a
    /// 32-bit wrap-guard window.
    pub fn revoke_wrap_guard(&self, st: Option<*mut CpuState>) {
        if self.wrap_guard_state.load(Ordering::Acquire) == WG_REVOKED {
            return;
        }
        match self.wrap_guard_state.compare_exchange(
            WG_ACTIVE,
            WG_FLUSHING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let seen_ep = {
                    let _g = self.lock_code(st);
                    self.epoch()
                };
                self.flush_st(st, seen_ep);
                let wait_ep = seen_ep + 1;
                while self.completed_epoch.load(Ordering::Acquire) < wait_ep {
                    if let Some(st) = st {
                        // SAFETY: caller's own registered state.
                        unsafe { self.ack_if_flush(st) };
                    }
                    self.host.yield_now();
                }
                self.has_lazy_exec.store(false, Ordering::Release);
                if self.cfg.disk_cache {
                    self.cold.disk.lock_with(|| {}).reset_loaded_after_flush();
                }
                self.wrap_guard_state.store(WG_REVOKED, Ordering::Release);
            }
            Err(WG_REVOKED) => {}
            Err(_) => {
                while self.wrap_guard_state.load(Ordering::Acquire) != WG_REVOKED {
                    if let Some(st) = st {
                        // SAFETY: caller's own registered state.
                        unsafe { self.ack_if_flush(st) };
                    }
                    self.host.yield_now();
                }
            }
        }
    }

    /// Register a new thread (§5.7). Detach it with [`Cache::detach`].
    pub fn attach(&self) -> Result<Thread, Error> {
        if self.cfg.opts.policy == armor_core::policy::Policy::Proven
            && self.cfg.opts.hw_tso
            && self.host.features().hw_tso
            && !self.host.enable_thread_hw_tso()
        {
            return Err(Error::Internal("enable_thread_hw_tso failed".into()));
        }
        let prev = self.ever_attached.fetch_add(1, Ordering::AcqRel);
        if self.mt_state.load(Ordering::Acquire) != MT_READY
            && (prev >= 1 || self.host.os_thread_count() != Some(1))
        {
            self.force_multi_thread(None);
        }
        let mut t = match self.cold.free_threads.lock_with(|| {}).pop() {
            Some(mut reused) => {
                reused.reset_for_reuse();
                reused
            }
            None => Thread::new_with_host(&self.host, self.glue.ret_empty_stub)
                .map_err(|HostError(e)| Error::Internal(alloc::format!("ras alloc: {e}")))?,
        };
        let st: *mut CpuState = &mut *t.state;
        {
            let _g = self.thread_lock.lock_with(|| {});
            let (idx, slot) = self
                .threads
                .iter()
                .enumerate()
                .find(|(_, s)| s.load(Ordering::Relaxed).is_null())
                .ok_or_else(|| Error::Internal("too many threads".into()))?;
            slot.store(st, Ordering::Release);
            self.threads_hi.fetch_max(idx + 1, Ordering::SeqCst);
        }
        // SAFETY: `st` is the new thread's state.
        unsafe {
            (*st).glue_exit = self.glue.exit;
            (*st).glue_trap = self.glue.trap;
            (*st).rt[W_GLUE_POLL] = self.glue.poll;
            (*st).rt[W_GLUE_RAS_PUSH] = self.glue.ras_push;
            (*st).rt[W_GLUE_CALL] = self.glue.call;
            (*st).rt[W_GLUE_RET] = self.glue.ret;
            (*st).rt[W_ACK_EPOCH] = self.epoch();
            (*st).rt[W_RAS_EPOCH] = self.ras_epoch.load(Ordering::Acquire);
            (*st).rt[W_XPWL] = self
                .host
                .xpwl_word()
                .unwrap_or(&ZERO_XPWL as *const AtomicU32) as u64;
        }
        Ok(t)
    }

    /// Clear `t`'s return stack (`BeginSimulation`, `NtContinue`, fiber switch, §3.4).
    pub fn reset_ras(&self, t: &mut Thread) {
        // SAFETY: `t` is the calling thread's state.
        unsafe { reset_ras(&mut *t.state, self.glue.ret_empty_stub) };
    }

    /// Pop the top RAS frame if it matches `rip` (`RetToEntryThunk`, §3.4).
    pub fn pop_ras_if(&self, t: &mut Thread, rip: u64) {
        // SAFETY: `t` is the calling thread's state.
        unsafe { pop_ras_if(&mut *t.state, rip) };
    }

    /// Deregister and recycle/drop once no concurrent `each_thread` reader can
    /// observe `t`'s state pointer.
    pub fn detach(&self, mut t: Thread) {
        const MAX_FREE_THREADS: usize = 16;
        let st: *mut CpuState = &mut *t.state;
        {
            let _g = self.thread_lock.lock_with(|| {});
            let hi = self.threads_hi.load(Ordering::Relaxed);
            for s in &self.threads[..hi] {
                if s.load(Ordering::Relaxed) == st {
                    s.store(core::ptr::null_mut(), Ordering::SeqCst);
                }
            }
            let mut new_hi = hi;
            while new_hi > 0 && self.threads[new_hi - 1].load(Ordering::Relaxed).is_null() {
                new_hi -= 1;
            }
            if new_hi != hi {
                self.threads_hi.store(new_hi, Ordering::SeqCst);
            }
        }
        // `threads[idx] = null` (SeqCst) is ordered before loading
        // `each_thread_readers` (SeqCst), while `each_thread` increments
        // `each_thread_readers` (SeqCst) before reading `threads[..hi]`.
        // Observing 0 proves no reader holds `st` or any prior limbo thread.
        if self.each_thread_readers.load(Ordering::SeqCst) == 0 {
            let drained = {
                let mut g = self.code.lock_with(|| {});
                if g.limbo_threads.is_empty() {
                    Vec::new()
                } else {
                    core::mem::take(&mut g.limbo_threads)
                }
            };
            let mut excess = Vec::new();
            {
                let mut pool = self.cold.free_threads.lock_with(|| {});
                if pool.len() < MAX_FREE_THREADS {
                    pool.push(t);
                } else {
                    excess.push(t);
                }
                for lt in drained {
                    if pool.len() < MAX_FREE_THREADS {
                        pool.push(lt);
                    } else {
                        excess.push(lt);
                    }
                }
            }
            for mut ex in excess {
                // SAFETY: `ex` is detached with zero active `each_thread` readers.
                unsafe { ex.free_ras(&self.host) };
            }
        } else {
            self.code.lock_with(|| {}).limbo_threads.push(t);
        }
    }

    fn each_thread(&self, mut f: impl FnMut(*mut CpuState)) {
        struct Guard<'a>(&'a AtomicUsize);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        self.each_thread_readers.fetch_add(1, Ordering::SeqCst);
        let _guard = Guard(&self.each_thread_readers);
        let hi = self.threads_hi.load(Ordering::Acquire);
        for s in &self.threads[..hi] {
            let p = s.load(Ordering::Acquire);
            if !p.is_null() {
                f(p);
            }
        }
    }

    // ---- polls and acks (§3.6 step 4, §5.5) ----

    /// Ack a pending flush on `st`. True if it acked.
    ///
    /// # Safety
    /// `st` is the calling thread's registered state.
    pub unsafe fn ack_if_flush(&self, st: *mut CpuState) -> bool {
        // SAFETY: `st` is the calling thread's registered state.
        let poll = unsafe { word(st, W_POLL) };
        let bits = poll.load(Ordering::Acquire);
        if bits & L2_QUIESCE != 0 {
            poll.fetch_and(!L2_QUIESCE, Ordering::AcqRel);
        }
        if bits & FLUSH == 0 {
            return false;
        }
        poll.fetch_and(!FLUSH, Ordering::AcqRel);
        // SAFETY: as above.
        for e in unsafe { l1_of(st) } {
            e.guest.store(EMPTY, Ordering::Relaxed);
        }
        // SAFETY: as above; clear continuations into retired arenas (§3.4).
        unsafe { reset_ras(st, self.glue.ret_empty_stub) };
        isb();
        // SAFETY: as above.
        unsafe {
            word(st, W_RAS_EPOCH)
                .fetch_max(self.ras_epoch.load(Ordering::Acquire), Ordering::AcqRel);
            word(st, W_ISB_SEQ).store(
                self.shared.pub_seq.load(Ordering::Acquire),
                Ordering::Relaxed,
            );
            word(st, W_ACK_EPOCH).store(self.epoch.load(Ordering::Acquire), Ordering::Release);
        }
        self.stats.acks.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Serve the poll word at a guest boundary (`st` holds exact guest state).
    /// Returns a stop for `DEV_TIMEOUT`.
    fn serve_poll(&self, st: *mut CpuState, maint_ticks: &mut u32) -> Option<Stop> {
        // Drain Wine's cross-process work list when its header is non-zero (§4.4).
        // SAFETY: `st` is the calling thread's state; W_XPWL points at a valid
        // AtomicU32 (either &ZERO_XPWL or the host's work-list header).
        let xpwl = unsafe { &*((*st).rt[W_XPWL] as *const AtomicU32) };
        if xpwl.load(Ordering::Acquire) != 0 {
            self.host.drain();
        }
        // SAFETY: the calling thread's registered state.
        let poll = unsafe { word(st, W_POLL) };
        let p = poll.load(Ordering::Acquire);
        if p == 0 {
            if self.active_checked.load(Ordering::Relaxed) != 0 {
                self.maybe_sweep_checked_pages(st);
            }
            if self.compactions_done.load(Ordering::Relaxed) < MAX_COMPACTIONS
                && self.compact_pending.load(Ordering::Relaxed)
                && self.active_checked.load(Ordering::Acquire) == 0
            {
                self.maybe_compact_arena(Some(st));
            }
            self.maybe_tick_maintenance(st, maint_ticks, false);
            return None;
        }
        if p & FLUSH != 0 {
            // SAFETY: as above.
            unsafe { self.ack_if_flush(st) };
        }
        if p & L2_QUIESCE != 0 {
            poll.fetch_and(!L2_QUIESCE, Ordering::AcqRel);
        }
        if p & ISB_REQ != 0 {
            poll.fetch_and(!ISB_REQ, Ordering::AcqRel);
            isb();
            // SAFETY: as above.
            unsafe {
                word(st, W_ISB_SEQ).store(
                    self.shared.pub_seq.load(Ordering::Acquire),
                    Ordering::Release,
                )
            };
        }
        if p & RAS_RESET != 0 {
            poll.fetch_and(!RAS_RESET, Ordering::AcqRel);
            // SAFETY: the calling thread's registered state (§3.4 epoch wrap).
            unsafe { reset_ras(st, self.glue.ret_empty_stub) };
        }
        // Don't suspend at a native (EC) target: Wine resumes an EC PC
        // natively instead of through BeginSimulation, skipping the EC exit
        // thunk setup (entry thunk lookup, LR pop, SP alignment). Leave the
        // doorbell set so the EC exit's late check serves it once the native
        // state is ready.
        // SAFETY: `st` is the calling thread's registered state.
        let rip = unsafe { (*st).rip };
        if p & crate::rt::SAMPLE != 0 {
            poll.fetch_and(!crate::rt::SAMPLE, Ordering::AcqRel);
            crate::sampler::record(rip);
        }
        if p & DOORBELL != 0 && !self.host.is_native(rip) {
            poll.fetch_and(!DOORBELL, Ordering::AcqRel);
            self.stats.doorbells.fetch_add(1, Ordering::Relaxed);
            // Out of simulation while parked: a host that never returns here
            // (Wine resumes through BeginSimulation) must not hold up flushes.
            self.leave_sim(st);
            // SAFETY: exact guest state at a boundary; no lock held (I5).
            self.host.doorbell(unsafe { &mut *st });
            self.enter_sim(st);
        }
        if p & DEV_TIMEOUT != 0 {
            poll.fetch_and(!DEV_TIMEOUT, Ordering::AcqRel);
            // SAFETY: as above.
            let rip = unsafe { (*st).rip };
            return Some(Stop::Fault {
                reason: Reason::Timeout,
                rip,
            });
        }
        if self.active_checked.load(Ordering::Relaxed) != 0 {
            self.maybe_sweep_checked_pages(st);
        }
        if self.compactions_done.load(Ordering::Relaxed) < MAX_COMPACTIONS
            && self.compact_pending.load(Ordering::Relaxed)
            && self.active_checked.load(Ordering::Acquire) == 0
        {
            self.maybe_compact_arena(Some(st));
        }
        self.maybe_tick_maintenance(st, maint_ticks, true);
        None
    }

    /// Set `bits` in every registered thread's poll word.
    pub fn signal_all(&self, bits: u64) {
        // SAFETY: registered states stay valid until a flush after detach.
        self.each_thread(|p| unsafe {
            word(p, W_POLL).fetch_or(bits, Ordering::AcqRel);
        });
    }

    /// Set `bits` in the poll word of every registered thread currently inside
    /// guest simulation (`W_IN_SIM != 0`), returning how many threads were
    /// in simulation. Holds the leaf `thread_lock` so detached states cannot
    /// be retired while iterating.
    pub fn signal_in_sim(&self, bits: u64) -> usize {
        let _g = self.thread_lock.lock_with(|| {});
        let mut count = 0;
        // SAFETY: holding `thread_lock` keeps every non-null slot registered.
        self.each_thread(|p| unsafe {
            if word(p, W_IN_SIM).load(Ordering::Acquire) != 0 {
                word(p, W_POLL).fetch_or(bits, Ordering::AcqRel);
                count += 1;
            }
        });
        count
    }

    /// Ring one thread's doorbell (what Wine's suspend does, §5.5).
    pub fn ring_doorbell(&self, t: &Thread) {
        let st = &*t.state as *const CpuState as *mut CpuState;
        // SAFETY: a registered thread's state.
        unsafe { word(st, W_POLL).fetch_or(DOORBELL, Ordering::AcqRel) };
    }

    fn enter_sim(&self, st: *mut CpuState) {
        // SAFETY: the calling thread's registered state.
        unsafe {
            word(st, W_IN_SIM).store(1, Ordering::Relaxed);
        }
        match self.barrier {
            BarrierMode::Fence => fence(Ordering::SeqCst),
            BarrierMode::Membarrier => core::sync::atomic::compiler_fence(Ordering::SeqCst),
        }
        // Code linked while we were out of simulation only needs an isb once
        // an arena has been reused (§3.6 step 7).
        if self.shared.has_reused.load(Ordering::Acquire) {
            let cur = self.shared.pub_seq.load(Ordering::Acquire);
            // SAFETY: as above.
            let mine = unsafe { word(st, W_ISB_SEQ) };
            if mine.load(Ordering::Relaxed) < cur {
                isb();
                mine.store(cur, Ordering::Release);
            }
        }
    }

    fn leave_sim(&self, st: *mut CpuState) {
        // SAFETY: the calling thread's registered state; leaving simulation
        // proves no `&Table` reference is live on this thread.
        unsafe {
            let poll = word(st, W_POLL);
            if poll.load(Ordering::Relaxed) & L2_QUIESCE != 0 {
                poll.fetch_and(!L2_QUIESCE, Ordering::AcqRel);
            }
            word(st, W_IN_SIM).store(0, Ordering::Release);
        }
    }

    // ---- lookups ----

    fn l2(&self) -> &Table {
        // SAFETY: tables are freed only after an ack round; callers are in
        // simulation (or hold CodeLock).
        unsafe { &*self.shared.l2.load(Ordering::Acquire) }
    }

    fn lock_code(&self, st: Option<*mut CpuState>) -> crate::sync::Guard<'_, Box<Inner>> {
        self.code.lock_with(|| {
            if let Some(st) = st {
                // SAFETY: lock callers pass their own registered state.
                unsafe { self.ack_if_flush(st) };
            }
        })
    }

    /// Entry of the live region at `guest`, if any.
    pub fn lookup(&self, guest: u64) -> Option<u64> {
        self.l2().get(guest).map(|h| h & !7)
    }

    fn lookup_unmasked(&self, st: *mut CpuState, guest: u64, masks: u8) -> Option<u64> {
        let g = self.lock_code(Some(st));
        g.unmasked.get(&(guest, masks)).copied()
    }

    // ---- dispatch ----

    /// Run `t` from `t.state.rip` until RIP equals `stop`, a guest fault, or
    /// a translation error. `fetch(pc, buf)` copies guest code bytes and
    /// returns how many it could read (0: `pc` is not executable).
    pub fn run(
        &self,
        t: &mut Thread,
        fetch: &dyn Fn(u64, &mut [u8]) -> usize,
        stop: Option<u64>,
    ) -> Stop {
        let st: *mut CpuState = &mut *t.state;
        // SAFETY: `st` is this thread's registered state; only this thread
        // writes its guest fields.
        unsafe {
            (*st).exit_site = 0;
            (*st).rt[W_INEXACT] = 0;
            if (*st).rt[W_XPWL] == &ZERO_XPWL as *const AtomicU32 as u64
                && let Some(p) = self.host.xpwl_word()
            {
                (*st).rt[W_XPWL] = p as u64;
            }
        }
        // A host write of `ymm_hi` that kept `ymm_clean` would let translated
        // code skip zeroing halves that aren't zero (`CpuState::ymm_dirty`).
        #[cfg(debug_assertions)]
        {
            // SAFETY: the caller's thread state, not running.
            let holds = unsafe { (*st).ymm_clean_holds() };
            assert!(holds, "ymm_clean set over nonzero ymm_hi");
        }
        self.enter_sim(st);
        let r = self.dispatch(st, &mut t.maint_ticks, fetch, stop);
        self.leave_sim(st);
        r
    }

    /// Continue dispatching after a host fast-entry path jumped directly into
    /// translated code (with `W_IN_SIM` already set to `1`) and exited through
    /// `glue::save`. Processes `t.state.reason` first, then loops in `dispatch`
    /// and leaves simulation before returning.
    pub fn run_after_exit(
        &self,
        t: &mut Thread,
        fetch: &dyn Fn(u64, &mut [u8]) -> usize,
        stop: Option<u64>,
    ) -> Stop {
        let st: *mut CpuState = &mut *t.state;
        // SAFETY: the calling thread's own registered state.
        let s = unsafe { &mut *st };
        self.host.trace("exit", s.rip, s.reason);
        let r = match self.handle_exit(s) {
            Some(stop) => stop,
            None => self.dispatch(st, &mut t.maint_ticks, fetch, stop),
        };
        self.leave_sim(st);
        r
    }

    fn run_x87_assist(&self, s: &mut CpuState) {
        // `arm64ec` too: the 64-bit DLL keeps guest MXCSR flags in FPSR.
        #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
        let saved_fpsr = if self.cfg.live_fpsr {
            let v: u64;
            // SAFETY: FPSR is readable at EL0.
            unsafe {
                core::arch::asm!("mrs {}, fpsr", out(reg) v, options(nomem, nostack, preserves_flags));
            }
            Some(v)
        } else {
            None
        };
        armor_core::x87::assist(s);
        #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
        if let Some(prev) = saved_fpsr {
            let cur: u64;
            // SAFETY: FPSR is readable/writable at EL0.
            unsafe {
                core::arch::asm!("mrs {}, fpsr", out(reg) cur, options(nomem, nostack, preserves_flags));
                if cur != prev {
                    core::arch::asm!("msr fpsr, {}", in(reg) prev, options(nomem, nostack, preserves_flags));
                }
            }
        }
    }

    fn handle_exit(&self, s: &mut CpuState) -> Option<Stop> {
        match Reason::from_u64(s.reason) {
            Some(Reason::Exit) => None,
            Some(Reason::X87Assist) => {
                self.run_x87_assist(s);
                None
            }
            Some(Reason::X87TopMiss) => {
                self.x87_top_miss(s.rip);
                None
            }
            Some(Reason::EbpNotStack) => {
                self.ebp_not_stack_miss(s.rip);
                None
            }
            Some(Reason::Access) => {
                // A recovery stub put the exact guest pc in `rip`. Without
                // one (W_INEXACT, an Armor bug) `rip` is the host pc and
                // the state is not exact; callers can check the word.
                if (s.rt[W_INEXACT] & INEXACT_BIT) != 0 {
                    s.rip = self.index.guest_pc_at(s.rip).unwrap_or(s.rip);
                }
                Some(Stop::Fault {
                    reason: Reason::Access,
                    rip: s.rip,
                })
            }
            Some(reason) => Some(Stop::Fault { reason, rip: s.rip }),
            None => Some(Stop::Translate {
                pc: s.rip,
                error: Error::Internal(alloc::format!("bad exit reason {}", s.reason)),
            }),
        }
    }

    fn dispatch(
        &self,
        st: *mut CpuState,
        maint_ticks: &mut u32,
        fetch: &dyn Fn(u64, &mut [u8]) -> usize,
        stop: Option<u64>,
    ) -> Stop {
        let mut prev_from_jit = false;
        let mut prev_unmasked_fp = false;
        let mut prev_checked_call = false;
        let mut prev_reason: Option<Reason> = None;
        loop {
            // SAFETY: `st` is this thread's registered `CpuState`; `W_XPWL`
            // points at a valid `AtomicU32`.
            let poll_pending = unsafe {
                (*((*st).rt[W_XPWL] as *const AtomicU32)).load(Ordering::Relaxed) != 0
                    || word(st, W_POLL).load(Ordering::Relaxed) != 0
            };
            if let Some(s) = self.serve_poll(st, maint_ticks) {
                return s;
            }
            // SAFETY: the calling thread's own state (see `run`).
            let s = unsafe { &mut *st };
            if Some(s.rip) == stop {
                return Stop::Done;
            }
            if self.host.is_native(s.rip) {
                return Stop::Native { rip: s.rip };
            }
            // Every dispatch costs fuel when fuel checking is enabled.
            if self.cfg.check_fuel {
                if s.fuel == 0 {
                    return Stop::Fault {
                        reason: Reason::Timeout,
                        rip: s.rip,
                    };
                }
                s.fuel -= 1;
            }
            let rip = s.rip;
            // TF set: run one instruction as its own region, keyed apart
            // (`STEP_KEY`) so it never links, fills L1 or pushes RAS, then
            // raise #DB after it (§ single-step below).
            let step = s.eflags_sys & EFLAGS_TF != 0;
            let masks = mxcsr_masks_of(s.mxcsr) & self.cfg.opts.mxcsr_masks
                | if step { STEP_KEY } else { 0 };
            let unmasked = masks != MXCSR_ALL_MASKED;
            let site = take(&mut s.exit_site);
            // SAFETY: the calling thread's state.
            let acked = unsafe { word(st, W_ACK_EPOCH) };
            let ack0 = acked.load(Ordering::Relaxed);
            // The epoch before the lookup: links from the code we enter are
            // refused once it changes (§3.3).
            let e_top = self.epoch();
            let seq = self.shared.inval_seq.load(Ordering::Acquire);
            let found = if !unmasked {
                self.lookup(rip)
            } else {
                self.lookup_unmasked(st, rip, masks)
            };
            let tgt = match found {
                Some(e) => {
                    let info = self.region_of_entry(e);
                    let (pub_seq, reused) = info.pub_seq_reused();
                    if !info.checked() {
                        let uses_fp = info.uses_fp();
                        let pure_x87 = info.pure_x87();
                        if prev_from_jit
                            && prev_reason == Some(Reason::Exit)
                            && !poll_pending
                            && !prev_unmasked_fp
                            && !prev_checked_call
                            && site == 0
                            && (uses_fp || pure_x87)
                        {
                            self.stats.fp_arm_slow.fetch_add(1, Ordering::Relaxed);
                        }
                        Target {
                            entry: e,
                            pub_seq,
                            reused,
                            checked: false,
                            has_call: false,
                            uses_fp,
                            pure_x87,
                            l1_host: info.l1_host(),
                        }
                    } else {
                        let guest_bytes = info.guest_bytes();
                        let len = guest_bytes.len();
                        let mut live = [0u8; MAX_GUEST as usize];
                        self.stats
                            .checked_dispatches
                            .fetch_add(1, Ordering::Relaxed);
                        // An inline-checked region reaches Rust only once per
                        // `CHECK_BUDGET` entries (or cold): check its cooldown
                        // on every visit.
                        let weight = if info.check_entry().is_some() {
                            CHECKED_DEMOTE_HITS
                        } else {
                            1
                        };
                        let (fast_ok, demote) =
                            self.read_checked_pages(rip, &mut live[..len], weight);
                        let ok = if fast_ok {
                            live[..len] == *guest_bytes
                        } else {
                            fetch(rip, &mut live[..len]) == len && live[..len] == *guest_bytes
                        };
                        if ok {
                            if prev_from_jit
                                && prev_reason == Some(Reason::Exit)
                                && !poll_pending
                                && !prev_unmasked_fp
                                && !prev_checked_call
                                && site == 0
                                && (info.check_entry().is_some() || unmasked)
                                && s.chk_count > 0
                                && (info.uses_fp() || info.pure_x87())
                            {
                                self.stats.fp_arm_slow.fetch_add(1, Ordering::Relaxed);
                            }
                            if demote {
                                self.demote_checked(st, rip, rip + len as u64);
                                match self.compile(st, rip, masks, fetch) {
                                    Ok(v) => v,
                                    Err(stop) => return stop,
                                }
                            } else {
                                Target {
                                    entry: e,
                                    pub_seq,
                                    reused,
                                    checked: true,
                                    has_call: info.has_call(),
                                    uses_fp: info.uses_fp(),
                                    pure_x87: info.pure_x87(),
                                    l1_host: info.l1_host(),
                                }
                            }
                        } else {
                            let blk = info.block();
                            self.stats
                                .checked_mismatches
                                .fetch_add(1, Ordering::Relaxed);
                            self.note_checked_change(rip, rip + len as u64);
                            self.unlink_block(Some(st), e_top, blk);
                            match self.compile(st, rip, masks, fetch) {
                                Ok(v) => v,
                                Err(stop) => return stop,
                            }
                        }
                    }
                }
                None => match self.compile(st, rip, masks, fetch) {
                    Ok(v) => v,
                    Err(stop) => return stop,
                },
            };
            let entry = tgt.entry;
            // Checked regions take links and L1 only at their inline check.
            let linkable = !unmasked && tgt.l1_host.is_some();
            if site != 0 && linkable {
                if site & 1 != 0 {
                    self.patch_ic(st, site & !1, rip, entry);
                } else {
                    self.link(st, site, entry);
                }
            }
            // Continue rule: an ack (in a lock wait or our own flush) may have
            // retired `entry`; look it up again.
            if acked.load(Ordering::Relaxed) != ack0 {
                continue;
            }
            self.isb_rule(st, tgt.pub_seq, tgt.reused);
            if let Some(host) = tgt.l1_host.filter(|_| linkable) {
                self.l1_fill(st, rip, host, seq);
            }
            if tgt.checked {
                s.chk_count = glue::CHECK_BUDGET;
            }
            s.entry = entry;
            s.rt[W_ENTERED_EPOCH] = e_top;
            s.rt[W_INEXACT] &= !(FP_ARMED_BIT | FP_ARMED_LIVE | FP_ARMED_X87);
            if tgt.pure_x87 {
                s.rt[W_INEXACT] |= FP_ARMED_X87;
            } else if tgt.uses_fp {
                s.rt[W_INEXACT] |= if self.cfg.live_fpsr && !unmasked {
                    FP_ARMED_LIVE
                } else {
                    FP_ARMED_BIT
                };
            }
            self.host.trace("enter", rip, entry);
            // Unmasked `#XM` regions must return to `dispatch` on every exit so
            // they never jump into an all-masked (`0x3f`) region through L1 or
            // RAS; Checked regions with a CALL suppress RAS pushes (§4.1, §3.4).
            let saved_glue = if unmasked {
                let prev = (
                    s.glue_exit,
                    s.rt[W_GLUE_RAS_PUSH],
                    s.rt[W_GLUE_CALL],
                    s.rt[W_GLUE_RET],
                );
                s.glue_exit = self.glue.poll;
                s.rt[W_GLUE_RAS_PUSH] = self.glue.noop_ret;
                s.rt[W_GLUE_CALL] = self.glue.poll;
                s.rt[W_GLUE_RET] = self.glue.poll;
                Some(prev)
            } else if tgt.checked && tgt.has_call {
                let prev = (
                    s.glue_exit,
                    s.rt[W_GLUE_RAS_PUSH],
                    s.rt[W_GLUE_CALL],
                    s.rt[W_GLUE_RET],
                );
                s.rt[W_GLUE_RAS_PUSH] = self.glue.noop_ret;
                s.rt[W_GLUE_CALL] = self.glue.poll;
                Some(prev)
            } else {
                None
            };
            // In ARM64EC live-FPSR mode, hardware `FPSR` stays live across EC
            // boundaries and is never cleared by the host. Strip from `s.mxcsr[5:0]`
            // ONLY the bits already mirrored in hardware `FPSR` (never software `DE`
            // `0x02` or explicit `ldmxcsr` sticky bits, and never on Linux/WoW64
            // hosts that clear `FPSR` between runs).
            if self.cfg.live_fpsr
                && self.cfg.live_fpsr_ec
                && (s.mxcsr & 0x1f80) == 0x1f80
                && (s.mxcsr & 0x3d) != 0
            {
                #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
                {
                    let hw_fpsr: u64;
                    // SAFETY: FPSR is readable at EL0.
                    unsafe {
                        core::arch::asm!(
                            "mrs {}, fpsr",
                            out(reg) hw_fpsr,
                            options(nomem, nostack, preserves_flags)
                        );
                    }
                    s.mxcsr &= !armor_core::backend::fpenv::fpsr_to_mxcsr(hw_fpsr);
                }
            }
            self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `entry` is a published region; the state holds the glue
            // addresses its exits use.
            unsafe { self.host.enter(self.glue.enter, st) };
            if let Some((ge, rp, cg, rt)) = saved_glue {
                s.glue_exit = ge;
                s.rt[W_GLUE_RAS_PUSH] = rp;
                s.rt[W_GLUE_CALL] = cg;
                s.rt[W_GLUE_RET] = rt;
            }
            self.host.trace("exit", s.rip, s.reason);
            let reason = Reason::from_u64(s.reason);
            prev_from_jit = s.entry != 0;
            prev_unmasked_fp = unmasked && (tgt.uses_fp || tgt.pure_x87);
            prev_checked_call = tgt.checked && tgt.has_call;
            prev_reason = reason;
            if let Some(stop) = self.handle_exit(s) {
                return stop;
            }
            // Single-step: the instruction ran with TF set, so #DB follows
            // it (a trap: `rip` is the next instruction; a fault or other
            // trap above wins). TF stays set; the host decides what the
            // handler sees. An x87 TOP miss ran nothing: go again.
            if step && matches!(reason, Some(Reason::Exit | Reason::X87Assist)) {
                return Stop::Fault {
                    reason: Reason::SingleStep,
                    rip: s.rip,
                };
            }
        }
    }

    /// §3.6 step 6: before running a reused-arena region this thread may
    /// have stale instructions for, `isb`.
    fn isb_rule(&self, st: *mut CpuState, seq: u64, reused: bool) {
        if !reused {
            return;
        }
        // SAFETY: the calling thread's state.
        let mine = unsafe { word(st, W_ISB_SEQ) };
        if seq > mine.load(Ordering::Relaxed) {
            isb();
            mine.store(
                self.shared.pub_seq.load(Ordering::Acquire),
                Ordering::Release,
            );
        }
    }

    /// L1 fill (`rip` → the region's `poll` entry) with the invalidation re-check (§3.2).
    fn l1_fill(&self, st: *mut CpuState, rip: u64, poll: u64, seq: u64) {
        // SAFETY: the calling thread's state.
        let e = pick_l1_way(unsafe { l1_of(st) }, rip, poll);
        if e.guest.load(Ordering::Relaxed) == rip && e.host.load(Ordering::Relaxed) == poll {
            return;
        }
        e.host.store(poll, Ordering::Relaxed);
        // RCsc `stlr` -> `ldar` Dekker check (paired with `unlink_batch`'s
        // `inval_seq.fetch_add(SeqCst)` -> `e.guest.load(SeqCst)`).
        e.guest.store(rip, Ordering::SeqCst);
        if self.shared.inval_seq.load(Ordering::SeqCst) != seq {
            e.guest.store(EMPTY, Ordering::Release);
        }
    }

    /// Attempt to warm-load the `.armorcache` for the PE module containing `rip`
    /// on the first `compile()` miss in that module. Runs file I/O lock-free,
    /// validates the full `CacheKey` + checksum + bounds, publishes the batch
    /// with pre-linked intra-module exits and one `flush_icache`, and returns
    /// `Some(Target)` if `rip` is now live in L2 (`compiles` untouched).
    fn try_load_module_cache(&self, st: *mut CpuState, rip: u64) -> Option<Target> {
        use crate::diskcache::LoadState;
        if !self.cfg.disk_cache {
            return None;
        }
        let (base, identity, filename, exec_ranges, code_ranges, ro_tainted) = loop {
            let state = self.cold.disk.lock_with(|| {}).begin_load_for_pc(rip);
            match state {
                None => return None,
                Some((_, LoadState::Loaded, _)) => return None,
                Some((_, LoadState::Loading, _)) => {
                    // Another thread is loading this module's `.armorcache`; ack
                    // any flush and wait briefly so we hit L2 instead of JITting.
                    // SAFETY: `st` is this thread's registered state.
                    unsafe { self.ack_if_flush(st) };
                    self.host.yield_now();
                    if let Some(e) = self.lookup(rip) {
                        let info = self.region_of_entry(e);
                        if !info.checked() {
                            let (pub_seq, reused) = info.pub_seq_reused();
                            return Some(Target {
                                entry: e,
                                pub_seq,
                                reused,
                                checked: false,
                                has_call: false,
                                uses_fp: info.uses_fp(),
                                pure_x87: info.pure_x87(),
                                l1_host: info.l1_host(),
                            });
                        }
                    }
                }
                Some((base, LoadState::Unloaded, Some((id, fname, exec, code, ro_t)))) => {
                    break (base, id, fname, exec, code, ro_t);
                }
                Some((_, LoadState::Unloaded, None)) => return None,
            }
        };
        let t0 = self.host.now_ns();
        let hit = self.load_claimed_module(
            st,
            rip,
            base,
            identity,
            &filename,
            [&exec_ranges, &code_ranges],
            ro_tainted,
        );
        let dt = self.host.now_ns().saturating_sub(t0);
        self.stats.disk_load_ns.fetch_add(dt, Ordering::Relaxed);
        hit
    }

    /// Filter candidate `.armorcache` [`RecordSpan`]s against `unaligned`,
    /// `single`, `is_native`, current `exec_ranges` (including `used_ext_flags`
    /// exit targets), and live OS VMA `Prot::ReadExec` (single-VMA fast path
    /// before falling back to a stack `[u64; 128]` multi-VMA walk). Appends
    /// rejected RVAs and spans for tombstoning.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn filter_exec_spans(
        &self,
        base: u64,
        buf: &[u8],
        exec_ranges: &[armor_core::policy::AddrRange],
        spans: &mut Vec<crate::diskcache::RecordSpan>,
        rejected_rvas: &mut Vec<u32>,
        rejected_spans: &mut Vec<(u32, u32)>,
    ) {
        use crate::diskcache::{RecordSpan, record_all_exits_ok};
        if spans.is_empty() {
            return;
        }
        // Bound `unaligned`/`single` BTree queries tightly to `[q_lo, q_hi)`
        // of this cluster/batch instead of scanning the entire module.
        let (mut q_lo, mut q_hi) = (u64::MAX, 0u64);
        for sp in spans.iter() {
            let lo0 = base + u64::from(sp.rip_rva);
            q_lo = q_lo.min(lo0);
            q_hi = q_hi.max(lo0.saturating_add(u64::from(sp.guest_len)));
            for &(erva, elen) in sp.extra_spans_slice() {
                let elo = base + u64::from(erva);
                q_lo = q_lo.min(elo);
                q_hi = q_hi.max(elo.saturating_add(u64::from(elen)));
            }
        }
        let skip_unaligned: Vec<u64> = if self.has_unaligned.load(Ordering::Acquire) && q_lo < q_hi
        {
            self.cold
                .unaligned
                .lock_with(|| {})
                .range(q_lo..q_hi)
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        let skip_single: Vec<u64> = if self.has_single.load(Ordering::Acquire) && q_lo < q_hi {
            self.cold
                .single
                .lock_with(|| {})
                .range(q_lo..q_hi)
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        let mut reject = |sp: &RecordSpan| {
            rejected_rvas.push(sp.rip_rva);
            rejected_spans.push((sp.rip_rva, sp.rip_rva + u32::from(sp.guest_len)));
            for &(erva, elen) in sp.extra_spans_slice() {
                rejected_spans.push((erva, erva + u32::from(elen)));
            }
        };
        let span_hits = |list: &[u64], lo: u64, hi: u64| {
            list.partition_point(|&p| p < lo)
                .lt(&list.partition_point(|&p| p < hi))
        };
        let in_exec_span = |lo: u64, len: u64| {
            if len == 0 || exec_ranges.is_empty() {
                return false;
            }
            let idx = exec_ranges.partition_point(|r| r.start <= lo);
            idx.checked_sub(1)
                .and_then(|i| exec_ranges.get(i))
                .is_some_and(|r| r.contains_span(lo, len))
        };
        // Check current `exec_ranges`, `unaligned`, `single`, `is_native`, and
        // `FLAG2_USED_EXT_FLAGS` exit targets in one pass.
        spans.retain(|sp| {
            let lo0 = base + u64::from(sp.rip_rva);
            let len0 = u64::from(sp.guest_len);
            let hi0 = lo0 + len0;
            let mut keep = in_exec_span(lo0, len0) && !self.host.is_native(lo0);
            if keep && !skip_unaligned.is_empty() && !sp.is_split() {
                keep = !span_hits(&skip_unaligned, lo0, hi0);
            }
            if keep && !skip_single.is_empty() {
                keep = !span_hits(&skip_single, lo0, hi0);
            }
            if keep {
                for &(erva, elen) in sp.extra_spans_slice() {
                    let elo = base + u64::from(erva);
                    let elen64 = u64::from(elen);
                    let ehi = elo + elen64;
                    if !in_exec_span(elo, elen64)
                        || self.host.is_native(elo)
                        || (!skip_unaligned.is_empty()
                            && !sp.is_split()
                            && span_hits(&skip_unaligned, elo, ehi))
                        || (!skip_single.is_empty() && span_hits(&skip_single, elo, ehi))
                    {
                        keep = false;
                        break;
                    }
                }
            }
            if keep && sp.used_ext_flags() {
                keep = record_all_exits_ok(&buf[sp.start as usize..sp.end as usize], |t| {
                    in_exec_span(t, 1)
                });
            }
            if !keep {
                reject(sp);
            }
            keep
        });

        // Under SMC mode, verify covered pages (Span 0, extra spans, and `used_ext_flags`
        // exit target pages) are still immutable `ReadExec`.
        if self.cfg.smc && !spans.is_empty() {
            let ps = self.host.page_size() as u64;
            let mask = !(ps - 1);
            let p0 = (base + u64::from(spans[0].rip_rva)) & mask;
            let (ok_base, ok_end) = match self.host.query(p0) {
                Some(m) if m.committed && m.prot == Prot::ReadExec => {
                    (m.base, m.base.saturating_add(m.len))
                }
                _ => (0u64, 0u64),
            };
            // Single-VMA fast path: 1 `host.query`, 0 heap allocations, 0 sorting
            // when every span and `used_ext_flags` exit target lies in `[ok_base, ok_end)`.
            let all_in_vma = ok_base < ok_end
                && spans.iter().all(|sp| {
                    let lo0 = base + u64::from(sp.rip_rva);
                    let hi0 = lo0 + u64::from(sp.guest_len);
                    if lo0 < ok_base || hi0 > ok_end {
                        return false;
                    }
                    for &(erva, elen) in sp.extra_spans_slice() {
                        let elo = base + u64::from(erva);
                        let ehi = elo + u64::from(elen);
                        if elo < ok_base || ehi > ok_end {
                            return false;
                        }
                    }
                    if sp.used_ext_flags()
                        && !record_all_exits_ok(&buf[sp.start as usize..sp.end as usize], |t| {
                            t >= ok_base && t < ok_end
                        })
                    {
                        return false;
                    }
                    true
                });
            if !all_in_vma {
                self.filter_exec_spans_multi_vma(
                    base,
                    buf,
                    ok_base,
                    ok_end,
                    mask,
                    spans,
                    rejected_rvas,
                    rejected_spans,
                );
            }
        }
    }

    /// Slow multi-VMA / tainted-page fallback for [`Self::filter_exec_spans`]:
    /// uses a 1 KiB stack `[u64; 128]` buffer before spilling to `Vec`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn filter_exec_spans_multi_vma(
        &self,
        base: u64,
        buf: &[u8],
        ok_base: u64,
        ok_end: u64,
        mask: u64,
        spans: &mut Vec<crate::diskcache::RecordSpan>,
        rejected_rvas: &mut Vec<u32>,
        rejected_spans: &mut Vec<(u32, u32)>,
    ) {
        use crate::diskcache::{RecordSpan, record_all_exits_ok};
        let mut stack_pages = [0u64; 128];
        let mut stack_len = 0usize;
        let mut heap_pages: Vec<u64> = Vec::new();
        let mut spilled = false;
        let mut push_page = |p: u64| {
            if ok_base < ok_end && p >= ok_base && p < ok_end {
                return;
            }
            if !spilled {
                if stack_len < stack_pages.len() {
                    stack_pages[stack_len] = p;
                    stack_len += 1;
                    return;
                }
                heap_pages.reserve(256);
                heap_pages.extend_from_slice(&stack_pages);
                spilled = true;
            }
            heap_pages.push(p);
        };
        for sp in spans.iter() {
            let lo0 = base + u64::from(sp.rip_rva);
            let hi0 = lo0 + u64::from(sp.guest_len);
            let p0 = lo0 & mask;
            let p1 = (hi0 - 1) & mask;
            push_page(p0);
            if p1 != p0 {
                push_page(p1);
            }
            for &(erva, elen) in sp.extra_spans_slice() {
                let elo = base + u64::from(erva);
                let ehi = elo + u64::from(elen);
                let ep0 = elo & mask;
                let ep1 = (ehi - 1) & mask;
                push_page(ep0);
                if ep1 != ep0 {
                    push_page(ep1);
                }
            }
            if sp.used_ext_flags() {
                let _ = record_all_exits_ok(&buf[sp.start as usize..sp.end as usize], |t| {
                    push_page(t & mask);
                    true
                });
            }
        }
        let sorted_pages: &[u64] = if spilled {
            heap_pages.sort_unstable();
            heap_pages.dedup();
            &heap_pages
        } else {
            stack_pages[..stack_len].sort_unstable();
            let mut w = 0usize;
            for i in 0..stack_len {
                if w == 0 || stack_pages[i] != stack_pages[w - 1] {
                    stack_pages[w] = stack_pages[i];
                    w += 1;
                }
            }
            &stack_pages[..w]
        };
        let mut bad_pages = Vec::new();
        let mut cur_ok_end = 0u64;
        for &p in sorted_pages {
            if p < cur_ok_end {
                continue;
            }
            match self.host.query(p) {
                Some(m) if m.committed && m.prot == Prot::ReadExec => {
                    cur_ok_end = m.base.saturating_add(m.len);
                }
                _ => bad_pages.push(p),
            }
        }
        if !bad_pages.is_empty() {
            let mut reject = |sp: &RecordSpan| {
                rejected_rvas.push(sp.rip_rva);
                rejected_spans.push((sp.rip_rva, sp.rip_rva + u32::from(sp.guest_len)));
                for &(erva, elen) in sp.extra_spans_slice() {
                    rejected_spans.push((erva, erva + u32::from(elen)));
                }
            };
            let span_ok = |lo: u64, hi: u64| {
                let p0 = lo & mask;
                let p1 = (hi - 1) & mask;
                bad_pages.binary_search(&p0).is_err()
                    && (p1 == p0 || bad_pages.binary_search(&p1).is_err())
            };
            spans.retain(|sp| {
                let lo0 = base + u64::from(sp.rip_rva);
                let mut keep = span_ok(lo0, lo0 + u64::from(sp.guest_len));
                if keep {
                    for &(erva, elen) in sp.extra_spans_slice() {
                        let elo = base + u64::from(erva);
                        if !span_ok(elo, elo + u64::from(elen)) {
                            keep = false;
                            break;
                        }
                    }
                }
                if keep && sp.used_ext_flags() {
                    keep = record_all_exits_ok(&buf[sp.start as usize..sp.end as usize], |t| {
                        bad_pages.binary_search(&(t & mask)).is_err()
                    });
                }
                if !keep {
                    reject(sp);
                }
                keep
            });
        }
    }

    /// [`Cache::try_load_module_cache`] once this thread holds the module's
    /// load claim: zero-copy `mmap` + cursor-only index. Small modules
    /// (`<= LAZY_EXEC_THRESHOLD`) eagerly publish in 256-record `CodeLock`
    /// chunks; large immutable modules (`> LAZY_EXEC_THRESHOLD`) install a
    /// compact 8 B/record [`LazyExec`] index and demand-publish only the tight
    /// cluster around `rip`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn load_claimed_module(
        &self,
        st: *mut CpuState,
        rip: u64,
        base: u64,
        identity: crate::hints::PeIdentity,
        filename: &str,
        [exec_ranges, code_ranges]: [&[armor_core::policy::AddrRange]; 2],
        ro_tainted: Arc<AtomicBool>,
    ) -> Option<Target> {
        use crate::diskcache::{
            CacheKey, EAGER_BATCH_CHUNK, LAZY_EXEC_THRESHOLD, Lazy, LazyExec,
            MAX_MODULE_CACHE_BYTES, RecordSpan, index_module,
        };
        let load_disk_seq = self.disk_inval_seq.load(Ordering::Acquire);
        let load_epoch = self.epoch.load(Ordering::Acquire);
        let expected = CacheKey::for_module(
            self.cfg.build_tag,
            &self.cfg,
            self.host.features(),
            identity,
        );
        let indexed = self
            .host
            .cache_map(filename, MAX_MODULE_CACHE_BYTES)
            .and_then(|buf| index_module(buf, &expected, exec_ranges, code_ranges));
        let Some(crate::diskcache::IndexedModule {
            buf,
            mut exec_spans,
            verified_spans,
            layout,
            unaligned,
            outside,
        }) = indexed
        else {
            self.cold.disk.lock_with(|| {}).finish_load(
                base,
                Vec::new(),
                Vec::new(),
                None,
                Vec::new(),
            );
            return None;
        };

        // Sites earlier processes saw fault (§5.4): compile them split from
        // the start instead of faulting, unlinking and retranslating again.
        if !unaligned.is_empty() {
            let mut added = 0u64;
            {
                let mut u = self.cold.unaligned.lock_with(|| {});
                for &rva in &unaligned {
                    added += u64::from(u.insert(base + rva as u64));
                }
            }
            self.has_unaligned.store(true, Ordering::Release);
            self.stats
                .unaligned_loaded
                .fetch_add(added, Ordering::Relaxed);
        }

        self.stats
            .disk_segments_loaded
            .fetch_add(u64::from(layout.segments), Ordering::Relaxed);
        self.stats
            .disk_verified_loaded
            .fetch_add(verified_spans.len() as u64, Ordering::Relaxed);

        let end = base.saturating_add(identity.size_of_image as u64);
        let any_verified = !verified_spans.is_empty();

        // Large immutable module (> 8,192 exec records): keep `Arc<CacheBuf>` +
        // 8 B/record `(rip_rva, rec_off)` index in `LazyExec` and demand-publish
        // tight clusters on miss instead of stalling for ~1.5s under `CodeLock`.
        if exec_spans.len() > LAZY_EXEC_THRESHOLD {
            let lazy_exec_count = exec_spans.len();
            let lazy_ro_tainted = if exec_spans.iter().any(RecordSpan::used_ro_hint) {
                let mut h = self.cold.hints.lock_with(|| {});
                h.mark_all_ro_cached();
                Some(ro_tainted)
            } else {
                None
            };
            let mut loaded_rvas = Vec::with_capacity(exec_spans.len() + verified_spans.len());
            let mut loaded_extra = Vec::new();
            let mut loaded_bytes = 0usize;
            let mut lazy_exec_index = Vec::with_capacity(exec_spans.len());
            for sp in &exec_spans {
                loaded_rvas.push(sp.rip_rva);
                loaded_bytes += sp.byte_len();
                lazy_exec_index.push((sp.rip_rva, sp.start));
                for &(erva, elen) in sp.extra_spans_slice() {
                    loaded_extra.push((erva, elen, sp.rip_rva));
                }
            }
            let mut lazy_index = Vec::with_capacity(verified_spans.len());
            for sp in &verified_spans {
                loaded_rvas.push(sp.rip_rva);
                loaded_bytes += sp.byte_len();
                lazy_index.push((sp.rip_rva, sp.start));
            }
            drop(exec_spans);
            drop(verified_spans);
            let backing = Arc::new(buf);
            // Keep `backing` hot in page cache during warm-up demand cluster
            // reads; `take_cold_advise_backings` pages it out once 15 s idle.
            let lazy = if any_verified {
                Lazy::from_backing(Arc::clone(&backing), lazy_index)
            } else {
                None
            };
            let lazy_exec = LazyExec::from_backing(backing, lazy_exec_index, lazy_ro_tainted);
            let has_le = lazy_exec.is_some();
            let retired = {
                let mut d = self.cold.disk.lock_with(|| {});
                d.finish_load_indexed(
                    base,
                    loaded_rvas,
                    loaded_extra,
                    loaded_bytes,
                    lazy,
                    lazy_exec,
                    outside,
                    Some(layout),
                    unaligned,
                );
                d.take_retired_lazy()
            };
            self.drain_retired_bufs(retired, false);
            if any_verified {
                self.has_verified.store(true, Ordering::Release);
            }
            if has_le {
                // Pre-size L2 up to 32K slots (1 MiB) for the initial `LazyExec`
                // working set instead of 16 MiB upfront; if the game warms more
                // blocks, L2 grows on demand and `try_reclaim_limbo_l2` frees old tables.
                let pre_size = lazy_exec_count.min(32_768);
                {
                    let mut g = self.lock_code(Some(st));
                    if let Some(bigger) = self.l2().grown_for(pre_size) {
                        let bigger = Box::into_raw(Box::new(bigger));
                        let old = self.shared.l2.swap(bigger, Ordering::AcqRel);
                        g.limbo_l2.push(old);
                        self.has_limbo_l2.store(true, Ordering::Release);
                        self.stats.l2_grows.fetch_add(1, Ordering::Relaxed);
                    }
                }
                self.has_lazy_exec.store(true, Ordering::Release);
                self.stats.disk_files_loaded.fetch_add(1, Ordering::Relaxed);
                return self.try_demand_publish_exec(st, rip);
            }
            return None;
        }

        // Small module (<= 8,192 exec records): eager filtered publish, chunked
        // in 256-record `CodeLock` batches so other threads are never starved.
        let mut rejected_rvas = Vec::new();
        let mut rejected: Vec<(u32, u32)> = outside;
        self.filter_exec_spans(
            base,
            &buf,
            exec_ranges,
            &mut exec_spans,
            &mut rejected_rvas,
            &mut rejected,
        );

        let eager_ro_tainted = if exec_spans.iter().any(RecordSpan::used_ro_hint) {
            let mut h = self.cold.hints.lock_with(|| {});
            h.mark_all_ro_cached();
            Some(ro_tainted)
        } else {
            None
        };
        let mut published_len = 0usize;
        let mut any_published = false;
        if !exec_spans.is_empty() {
            let mut slot = self.take_scratch();
            while published_len < exec_spans.len() {
                let chunk_end = (published_len + EAGER_BATCH_CHUNK).min(exec_spans.len());
                let chunk = &exec_spans[published_len..chunk_end];
                let (done, loaded) = self.publish_cached_batch(
                    st,
                    base,
                    identity.size_of_image,
                    &buf,
                    chunk,
                    eager_ro_tainted.as_deref(),
                    &mut slot.batch,
                    Some((load_disk_seq, base, end)),
                    load_epoch,
                    true,
                    None,
                );
                published_len += done;
                any_published |= loaded > 0;
                if done < chunk.len() {
                    break;
                }
                if published_len < exec_spans.len() {
                    // SAFETY: `st` is the calling thread's registered state.
                    unsafe { self.ack_if_flush(st) };
                }
            }
            drop(slot);
        }
        if any_published {
            self.stats.disk_files_loaded.fetch_add(1, Ordering::Relaxed);
        }

        let published_spans = &exec_spans[..published_len];
        let mut loaded_rvas = Vec::with_capacity(published_spans.len() + verified_spans.len());
        let mut loaded_extra = Vec::new();
        let mut loaded_bytes = 0usize;
        for sp in published_spans {
            loaded_rvas.push(sp.rip_rva);
            loaded_bytes += sp.byte_len();
            for &(erva, elen) in sp.extra_spans_slice() {
                loaded_extra.push((erva, elen, sp.rip_rva));
            }
        }
        let mut lazy_index = Vec::with_capacity(verified_spans.len());
        for sp in &verified_spans {
            loaded_rvas.push(sp.rip_rva);
            loaded_bytes += sp.byte_len();
            lazy_index.push((sp.rip_rva, sp.start));
        }
        // Keep the zero-copy `CacheBuf` hot in `Lazy` when verified records
        // remain (paged out after 15 s idle); otherwise advise cold right
        // before unmapping since eager decode already consumed the whole file.
        let lazy = if any_verified {
            Lazy::from_backing(Arc::new(buf), lazy_index)
        } else {
            self.advise_cold_buf(&buf);
            drop(buf);
            None
        };
        let retired = {
            let mut d = self.cold.disk.lock_with(|| {});
            d.finish_load_indexed(
                base,
                loaded_rvas,
                loaded_extra,
                loaded_bytes,
                lazy,
                None,
                rejected,
                Some(layout),
                unaligned,
            );
            d.take_retired_lazy()
        };
        self.drain_retired_bufs(retired, false);
        if any_verified {
            self.has_verified.store(true, Ordering::Release);
        }

        let e = self.lookup(rip)?;
        let info = self.region_of_entry(e);
        let (pub_seq, reused) = info.pub_seq_reused();
        (!info.checked()).then_some(Target {
            entry: e,
            pub_seq,
            reused,
            checked: false,
            has_call: false,
            uses_fp: info.uses_fp(),
            pure_x87: info.pure_x87(),
            l1_host: info.l1_host(),
        })
    }

    /// Demand-publish a tight cluster (missing target + up to 32 contiguous /
    /// direct-exit neighbors in the same 64 KiB guest window) from a large
    /// module's [`LazyExec`] store in `< 0.2 ms`, enforcing VMA `ReadExec`,
    /// `skip_unaligned`/`skip_single`/`is_native`/`used_ext_flags`, and
    /// `disk_inval_seq` SMC tainting.
    #[inline(never)]
    fn try_demand_publish_exec(&self, st: *mut CpuState, rip: u64) -> Option<Target> {
        use crate::diskcache::{
            LAZY_EXEC_CLUSTER_MAX, RecordSpan, record_direct_exit_rvas, record_span_at,
        };
        let pre_seq = self.disk_inval_seq.load(Ordering::Acquire);
        let ep0 = self.epoch.load(Ordering::Acquire);
        let cluster = self
            .cold
            .disk
            .lock_with(|| {})
            .lookup_lazy_exec_cluster(rip, self.host.now_ns())?;
        let base = cluster.base;
        let identity = cluster.identity;
        let backing = cluster.backing;
        let win_lo = cluster.win_lo;
        let win_hi = cluster.win_hi;

        // Lock-free: inspect target's in-window direct exits so callees / jump
        // targets inside the 64 KiB window pre-link immediately in the same cluster.
        let mut exit_rvas = [0u32; 16];
        let exit_len = record_direct_exit_rvas(
            &backing,
            cluster.target_off,
            base,
            cluster.img_size,
            &mut exit_rvas,
        );
        let mut missing_exits = [0u32; 16];
        let mut missing_len = 0usize;
        let contig = &cluster.neighbors[..cluster.neighbors_len];
        for &erva in &exit_rvas[..exit_len] {
            if erva >= win_lo
                && erva < win_hi
                && erva != cluster.target_rva
                && !contig.iter().any(|&(r, _)| r == erva)
                && missing_len < missing_exits.len()
            {
                missing_exits[missing_len] = erva;
                missing_len += 1;
            }
        }
        let mut direct_hits = [(0u32, 0u32); 16];
        let direct_len = if missing_len > 0 {
            self.cold.disk.lock_with(|| {}).lookup_lazy_exec_rvas(
                base,
                &identity,
                &backing,
                &missing_exits[..missing_len],
                &mut direct_hits,
            )
        } else {
            0
        };

        // Build candidate list: target first (always gets priority), then
        // in-window direct-exit targets, then contiguous neighbors (cap 1 + 32).
        let mut spans: Vec<RecordSpan> = Vec::with_capacity(1 + LAZY_EXEC_CLUSTER_MAX);
        spans.push(record_span_at(&backing, cluster.target_off)?);
        for &(rva, off) in &direct_hits[..direct_len] {
            if spans.len() > LAZY_EXEC_CLUSTER_MAX {
                break;
            }
            if !spans.iter().any(|s| s.rip_rva == rva)
                && let Some(sp) = record_span_at(&backing, off)
            {
                spans.push(sp);
            }
        }
        for &(rva, off) in contig {
            if spans.len() > LAZY_EXEC_CLUSTER_MAX {
                break;
            }
            if !spans.iter().any(|s| s.rip_rva == rva)
                && let Some(sp) = record_span_at(&backing, off)
            {
                spans.push(sp);
            }
        }

        // Enforce all safety filters (unaligned, single, is_native, exec_ranges,
        // used_ext_flags, coalesced VMA ReadExec) completely outside `CodeLock`.
        let mut rejected_rvas = Vec::new();
        let mut rejected_spans = Vec::new();
        self.filter_exec_spans(
            base,
            &backing,
            &cluster.exec_ranges,
            &mut spans,
            &mut rejected_rvas,
            &mut rejected_spans,
        );

        // Span 0 and extra spans are already tombstoned synchronously in
        // `LazyExec` by `drop_staged_in_module` / `finish_load_indexed`. Only
        // `used_ext_flags` exit targets need a per-module `exec_flushed` check
        // (skipped completely when this module has had zero code flushes).
        if cluster.has_exec_flushed && spans.iter().any(RecordSpan::used_ext_flags) {
            let d = self.cold.disk.lock_with(|| {});
            spans.retain(|sp| {
                if !sp.used_ext_flags() {
                    return true;
                }
                let ok = crate::diskcache::record_all_exits_ok(
                    &backing[sp.start as usize..sp.end as usize],
                    |t| !d.target_exec_flushed(base, &identity, t),
                );
                if !ok {
                    rejected_rvas.push(sp.rip_rva);
                    rejected_spans.push((sp.rip_rva, sp.rip_rva + u32::from(sp.guest_len)));
                    for &(erva, elen) in sp.extra_spans_slice() {
                        rejected_spans.push((erva, erva + u32::from(elen)));
                    }
                }
                ok
            });
        }

        // Compute tight guest address bounds for concurrent `pre_seq` race check.
        // Include all `used_ext_flags` exit targets so concurrent invalidation of
        // any cross-region flag-narrowing target aborts publication cleanly.
        let (mut span_lo, mut span_hi) = (u64::MAX, 0u64);
        for sp in &spans {
            let lo0 = base + u64::from(sp.rip_rva);
            let hi0 = lo0.saturating_add(u64::from(sp.guest_len));
            span_lo = span_lo.min(lo0);
            span_hi = span_hi.max(hi0);
            for &(erva, elen) in sp.extra_spans_slice() {
                let elo = base + u64::from(erva);
                span_lo = span_lo.min(elo);
                span_hi = span_hi.max(elo.saturating_add(u64::from(elen)));
            }
            if sp.used_ext_flags() {
                let _ = crate::diskcache::record_all_exits_ok(
                    &backing[sp.start as usize..sp.end as usize],
                    |t| {
                        span_lo = span_lo.min(t);
                        span_hi = span_hi.max(t.saturating_add(1));
                        true
                    },
                );
            }
        }

        let mut tombstoned_rvas = Vec::with_capacity(spans.len());
        if !spans.is_empty() {
            let mut slot = self.take_scratch();
            let _ = self.publish_cached_batch(
                st,
                base,
                cluster.img_size,
                &backing,
                &spans,
                cluster.ro_tainted.as_deref(),
                &mut slot.batch,
                Some((pre_seq, span_lo, span_hi)),
                ep0,
                false,
                Some(&mut tombstoned_rvas),
            );
            drop(slot);
        }

        let retired = if (!tombstoned_rvas.is_empty() || !rejected_rvas.is_empty())
            && self.epoch.load(Ordering::Acquire) == ep0
        {
            let mut d = self.cold.disk.lock_with(|| {});
            d.finish_lazy_exec_cluster(
                base,
                &identity,
                &backing,
                &tombstoned_rvas,
                &rejected_rvas,
                &rejected_spans,
            );
            if !d.has_lazy_exec() {
                self.has_lazy_exec.store(false, Ordering::Release);
            }
            d.take_retired_lazy()
        } else {
            Vec::new()
        };
        // Release our `Arc<CacheBuf>` clone before draining retired views so
        // `ProcessTerm` / unmap draining never sees a lingering reference.
        drop(backing);
        if !retired.is_empty() {
            self.drain_retired_bufs(retired, false);
        }

        let e = self.lookup(rip)?;
        let info = self.region_of_entry(e);
        let (pub_seq, reused) = info.pub_seq_reused();
        (!info.checked()).then_some(Target {
            entry: e,
            pub_seq,
            reused,
            checked: false,
            has_call: false,
            uses_fp: info.uses_fp(),
            pure_x87: info.pure_x87(),
            l1_host: info.l1_host(),
        })
    }

    /// Publish a validated batch of `.armorcache` spans into the active arena:
    /// decodes all spans (pre-faulting `mmap` pages and computing `uses_fp`)
    /// OUTSIDE `CodeLock` into the reusable heap-boxed `batch`, then acquires
    /// `CodeLock` to emit code with page-cursor `by_guest` indexing, intra-
    /// and cross-cluster direct pre-linking, and window-exact `flush_icache`.
    /// Returns `(processed_spans, loaded_count)`. Never increments `stats.compiles`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn publish_cached_batch(
        &self,
        st: *mut CpuState,
        base: u64,
        img_size: u32,
        buf: &[u8],
        spans: &[crate::diskcache::RecordSpan],
        ro_tainted: Option<&AtomicBool>,
        batch: &mut DecodeBatch,
        check_inval: Option<(u64, u64, u64)>,
        ep0: u64,
        enforce_half_cap: bool,
        mut tombstoned_out: Option<&mut Vec<u32>>,
    ) -> (usize, u64) {
        struct ReclaimBatch<'a>(&'a mut DecodeBatch);
        impl Drop for ReclaimBatch<'_> {
            fn drop(&mut self) {
                self.0.reclaim();
            }
        }
        batch.reclaim();
        let guard = ReclaimBatch(batch);
        let batch = &mut *guard.0;

        // Step 1 (OUTSIDE `CodeLock`): decode every span into `batch.items` so
        // any cold `mmap` page fault or legacy `uses_fp_code` scan never stalls
        // threads waiting on `CodeLock`.
        let ro_stale_pre = ro_tainted.is_some_and(|f| f.load(Ordering::Acquire));
        batch.items.reserve(spans.len());
        for sp in spans {
            if sp.used_ro_hint() && ro_stale_pre {
                batch.items.push(BatchItem::RoStale(sp.rip_rva));
                continue;
            }
            let mut sc = batch.scratches.pop().unwrap_or_default();
            let Some((compiled, rf)) = crate::diskcache::decode_record_into(
                &buf[sp.start as usize..sp.end as usize],
                base,
                img_size,
                &mut sc,
            ) else {
                if batch.scratches.len() < MAX_BATCH_SCRATCHES {
                    batch.scratches.push(sc);
                }
                batch.items.push(BatchItem::Corrupt);
                continue;
            };
            let uses_fp = rf.uses_fp.unwrap_or_else(|| {
                compiled.pure_x87 || compiled.x87_sync || uses_fp_code(&compiled.code)
            });
            batch.items.push(BatchItem::Ready {
                rip_rva: sp.rip_rva,
                r_rip: base + u64::from(sp.rip_rva),
                rf,
                uses_fp,
                compiled,
            });
        }

        // Step 2 (INSIDE `CodeLock`): verify ABA invariants, lay out, publish,
        // and pre-link intra-batch + cross-cluster direct exits before one
        // batched `flush_icache`.
        let mut g = self.lock_code(Some(st));
        if self.epoch.load(Ordering::Acquire) != ep0
            || (self.cfg.opts.immutable_teb
                && self.teb_state.load(Ordering::Acquire) != TEB_IMMUTABLE)
            || ((self.cfg.opts.wrap_guard || self.cfg.opts.wrap_guard_ends)
                && self.wrap_guard_state.load(Ordering::Acquire) != WG_ACTIVE)
        {
            return (0, 0);
        }
        if let Some((seq0, check_lo, check_hi)) = check_inval
            && self.disk_inval_seq.load(Ordering::Acquire) != seq0
            && self
                .cold
                .disk
                .lock_with(|| {})
                .invalidated_since(seq0, check_lo, check_hi)
        {
            return (0, 0);
        }
        let ro_stale = ro_tainted.is_some_and(|f| f.load(Ordering::Acquire));
        let k = g.active;
        let arena_base = self.arena_base(k);
        let reused = g.arenas[k].reused;
        let seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let ix = &self.index.arenas[k];
        let mut ix_n = ix.len.load(Ordering::Relaxed);
        debug_assert_eq!(g.arenas[k].metas.len(), ix_n);
        let has_xpwl = self.host.has_xpwl();
        let mut loaded_count = 0u64;
        let mut loop_count = 0u64;
        let mut prelinked_count = 0u64;
        let mut processed = 0usize;
        // Cached 4 KiB page bucket `(page, head_node)` to skip redundant
        // `by_guest` BTree lookups for co-located regions in the same cluster.
        let mut bg_cursor: Option<(u64, u32)> = None;

        for item in &mut batch.items {
            let (rip_rva, r_rip, rf, uses_fp, c) = match item {
                BatchItem::RoStale(rva) => {
                    if let Some(out) = tombstoned_out.as_deref_mut() {
                        out.push(*rva);
                    }
                    processed += 1;
                    continue;
                }
                BatchItem::Corrupt => {
                    processed += 1;
                    continue;
                }
                BatchItem::Ready {
                    rip_rva,
                    r_rip,
                    rf,
                    uses_fp,
                    compiled,
                } => (*rip_rva, *r_rip, *rf, *uses_fp, compiled),
            };
            if rf.used_ro_hint && ro_stale {
                if let Some(out) = tombstoned_out.as_deref_mut() {
                    out.push(rip_rva);
                }
                processed += 1;
                continue;
            }
            if self.lookup(r_rip).is_some()
                || batch
                    .targets
                    .binary_search_by_key(&r_rip, |&(g, _)| g)
                    .is_ok()
            {
                if let Some(out) = tombstoned_out.as_deref_mut() {
                    out.push(rip_rva);
                }
                processed += 1;
                continue;
            }
            if ix_n >= ix.capacity()
                || (enforce_half_cap && !disk_load_fits(g.arenas[k].used, 64, self.cfg.arena_size))
            {
                break;
            }
            let sets_mxcsr = c.sets_mxcsr;
            let pure_x87 = c.pure_x87;
            let fp_mode = if pure_x87 {
                FpPrologue::X87
            } else if uses_fp {
                FpPrologue::Sse
            } else {
                FpPrologue::None
            };
            let need = region_bytes(c, !sets_mxcsr, uses_fp, has_xpwl, uses_fp);
            if need.0 + need.1 + need.2 + 12 > self.cfg.arena_size || ix_n >= ix.capacity() {
                processed += 1;
                continue;
            }
            if enforce_half_cap
                && !disk_load_fits(
                    g.arenas[k].used,
                    need.0 + need.1 + need.2,
                    self.cfg.arena_size,
                )
            {
                break;
            }
            let Some(place) = self.alloc(&mut g, need) else {
                // Active arena full: stop publishing gracefully without flushing.
                break;
            };
            processed += 1;
            let block = place.block;
            let pro_len = need.0;
            let entry = block + pro_len as u64;
            let ic_start = g.arenas[k].ic_pool.len() as u32;
            let ic_pool_len = g.arenas[k].ic_pool.len();
            let Some((ic_len, slow, arm_stub, info_off)) = lay_out(
                c,
                r_rip,
                place,
                !sets_mxcsr,
                pro_len,
                |call_site| match fp_mode {
                    FpPrologue::Sse => Some(self.arm_fp_for(k, call_site)),
                    FpPrologue::X87 => Some(self.arm_x87_for(k, call_site)),
                    FpPrologue::None => None,
                },
                &mut g.arenas[k].ic_pool,
            ) else {
                continue;
            };
            let Some(pro) = glue::prologue_for_mode(block, slow, fp_mode, arm_stub, has_xpwl)
            else {
                g.arenas[k].ic_pool.truncate(ic_pool_len);
                continue;
            };
            let hot = c.hot();
            let len = pro.bytes().len() + hot;
            let sites_start = g.arenas[k].sites_pool.len() as u32;
            let mut sites_len = 0usize;
            let slot = g.arenas[k].metas.len() as u32;
            debug_assert_eq!(slot as usize, ix_n);
            for x in &c.exits {
                let off_us = x.offset as usize;
                let orig =
                    u32::from_le_bytes(c.code[off_us..off_us + 4].try_into().unwrap_or([0; 4]));
                g.arenas[k].sites_pool.push(Site {
                    off: x.offset,
                    orig,
                });
                sites_len += 1;
                if !sets_mxcsr {
                    let is_call_cont =
                        (orig & 0xfc00_0000) == 0x1400_0000 && off_us >= 4 && off_us != hot && {
                            let prev = u32::from_le_bytes(
                                c.code[off_us - 4..off_us].try_into().unwrap_or([0; 4]),
                            );
                            (prev & 0xfc00_0000) == 0x9400_0000 || prev == 0xd63f_03c0
                        };
                    let site = if off_us < hot {
                        entry + x.offset as u64
                    } else {
                        place.cold + (off_us - hot) as u64
                    };
                    batch.pending_exits.push(PendingLinkExit {
                        src_slot: slot,
                        src_guest: r_rip,
                        src_uses_fp: uses_fp,
                        src_pure_x87: pure_x87,
                        off: x.offset,
                        site,
                        orig,
                        target_rip: x.target,
                        is_call_cont,
                    });
                }
            }
            let cold_len = c.code.len() - hot;
            let info_ptr = g.arenas[k].slab.alloc_region(&RegionSpec {
                guest: r_rip,
                guest_len: c.guest_len,
                entry,
                end: block + len as u64,
                cold: place.cold,
                cold_len: cold_len as u32,
                pub_seq: seq,
                reused,
                checked: false,
                inline_check: false,
                has_call: false,
                uses_fp,
                pure_x87,
                skip_l1_poll: c.skip_l1_poll,
                has_xpwl,
                sets_mxcsr,
                immutable: true,
                mxcsr_masks: MXCSR_ALL_MASKED,
                entry_flags_live: c.entry_flags_live,
                extra_spans: c.extra_spans.as_slice(),
                guest_bytes: &[],
                pcs: &c.pcs,
                faults: &c.faults,
            });
            // SAFETY: freshly allocated in `g.arenas[k].slab` under `CodeLock`.
            let info_ref = unsafe { &*info_ptr };
            let fp_entry = info_ref.fp_entry();
            let poll_entry = info_ref.poll_entry();
            c.code[info_off..info_off + COLD_INFO_BYTES]
                .copy_from_slice(&(info_ptr as u64).to_le_bytes());
            if !self.cfg.opts.inline_ras && !sets_mxcsr {
                self.patch_direct_ras(k, block, entry, place.cold, c);
            }
            // SAFETY: freshly allocated arena space not yet visible in L2 or CodeIndex.
            unsafe { self.write_region(block, pro.bytes(), &c.code, hot, place.cold) };
            self.note_bytes(len, cold_len);
            g.epoch_hot_bytes = g.epoch_hot_bytes.saturating_add(len as u64);
            if !c.extra_spans.is_empty() {
                self.stats.superblocks.fetch_add(1, Ordering::Relaxed);
            }
            g.arenas[k].metas.push(Meta::new(
                info_ptr,
                sites_start,
                sites_len,
                ic_start,
                ic_len,
            ));
            let (gpages, gp_len) = region_guest_pages(
                r_rip,
                c.guest_len,
                c.extra_spans
                    .as_slice()
                    .iter()
                    .map(|&(epc, elen)| (epc, u64::from(elen))),
            );
            for &p in &gpages[..gp_len] {
                if let Some((cp, ref mut cur_head)) = bg_cursor
                    && cp == p
                {
                    let node = g.alloc_by_guest_node(slot, *cur_head);
                    *cur_head = node;
                } else {
                    if let Some((cp, head)) = bg_cursor.take() {
                        g.by_guest.insert(cp, head);
                    }
                    let prev = g.by_guest.get(&p).copied().unwrap_or(NO_BY_GUEST);
                    let node = g.alloc_by_guest_node(slot, prev);
                    bg_cursor = Some((p, node));
                }
            }
            if rf.used_ro_hint {
                g.ro_blocks_by_mod
                    .entry((base, base.saturating_add(u64::from(img_size))))
                    .or_default()
                    .push(slot);
            }
            if rf.used_ext_flags {
                for x in &c.exits {
                    g.flag_deps_by_target
                        .entry(x.target)
                        .or_default()
                        .push(slot);
                }
            }
            ix.store(ix_n, block, info_ptr);
            ix_n += 1;
            let win = ((block - arena_base) as usize) / WINDOW;
            if let Some(wr) = batch.win_ranges.iter_mut().find(|w| w.0 == win) {
                wr.1 = wr.1.min(block);
                wr.2 = wr.2.max(block + len as u64);
            } else {
                batch
                    .win_ranges
                    .push((win, block, block + len as u64, u64::MAX, 0));
            }
            if cold_len > 0 {
                let cwin = ((place.cold - arena_base) as usize) / WINDOW;
                if let Some(cwr) = batch.win_ranges.iter_mut().find(|w| w.0 == cwin) {
                    cwr.3 = cwr.3.min(place.cold);
                    cwr.4 = cwr.4.max(place.cold + cold_len as u64);
                } else {
                    batch.win_ranges.push((
                        cwin,
                        u64::MAX,
                        0,
                        place.cold,
                        place.cold + cold_len as u64,
                    ));
                }
            }
            // SAFETY: `info_ptr` was just allocated in the active arena's slab.
            let tagged = l2_tagged(entry, unsafe { &*info_ptr });
            batch.entries.push((r_rip, tagged));
            let bt = BatchTarget {
                slot,
                entry,
                uses_fp,
                pure_x87,
                skip_l1_poll: c.skip_l1_poll,
                fp_entry,
                poll_entry,
            };
            if batch.targets.last().is_none_or(|&(g, _)| g < r_rip) {
                batch.targets.push((r_rip, bt));
            } else if let Err(pos) = batch.targets.binary_search_by_key(&r_rip, |&(g, _)| g) {
                batch.targets.insert(pos, (r_rip, bt));
            }
            if let Some(out) = tombstoned_out.as_deref_mut() {
                out.push(rip_rva);
            }
            loaded_count += 1;
            if rf.compiled_loop {
                loop_count += 1;
            }
        }
        if let Some((cp, head)) = bg_cursor.take() {
            g.by_guest.insert(cp, head);
        }

        // Intra-batch + cross-cluster direct pre-linking before the single
        // batched `flush_icache` and before this batch is published to L2.
        let mut cached_min_isb: Option<u64> = None;
        for exit in &batch.pending_exits {
            let dst = if let Ok(pos) = batch
                .targets
                .binary_search_by_key(&exit.target_rip, |&(g, _)| g)
            {
                batch.targets[pos].1
            } else {
                let Some(dst_entry) = self.lookup(exit.target_rip) else {
                    continue;
                };
                let Some(dst_slot) = self.active_slot_entry(&g, dst_entry) else {
                    continue;
                };
                let dst_meta = &g.arenas[k].metas[dst_slot];
                let dst_info = dst_meta.info();
                if dst_meta.is_dead()
                    || dst_info.checked()
                    || dst_info.mxcsr_masks != MXCSR_ALL_MASKED
                {
                    continue;
                }
                let (dst_seq, dst_reused) = dst_info.pub_seq_reused();
                if dst_reused {
                    let min_isb = *cached_min_isb.get_or_insert_with(|| self.min_isb_seq());
                    if min_isb < dst_seq {
                        continue;
                    }
                }
                BatchTarget {
                    slot: dst_slot as u32,
                    entry: dst_entry,
                    uses_fp: dst_info.uses_fp(),
                    pure_x87: dst_info.pure_x87(),
                    skip_l1_poll: dst_info.skip_l1_poll(),
                    fp_entry: dst_info.fp_entry(),
                    poll_entry: dst_info.poll_entry(),
                }
            };
            let target_host = if exit.target_rip > exit.src_guest {
                if dst.uses_fp
                    && (exit.is_call_cont || !exit.src_uses_fp || exit.src_pure_x87 != dst.pure_x87)
                {
                    dst.fp_entry
                } else {
                    dst.entry
                }
            } else if (exit.orig & 0xfc00_0000) == 0x9400_0000 && dst.skip_l1_poll {
                // Backward `CallDirect` (`bl`) into an acyclic `skip_l1_poll` leaf:
                // every exit of `dst` is `Ret` (polls `W_POLL`), `Trap`, or a
                // strictly backward `Direct` (links to `poll_entry`), so skipping
                // `poll_entry` here cannot form an unpolled cycle.
                dst.fp_entry
            } else {
                dst.poll_entry
            };
            let word = if let Some(w) = glue::branch_like(exit.orig, exit.site, target_host) {
                w
            } else if let Some((veneer, v_seq, v_reused)) =
                self.alloc_branch_veneer(&mut g, exit.site, target_host)
            {
                if v_reused {
                    let min_isb = *cached_min_isb.get_or_insert_with(|| self.min_isb_seq());
                    if min_isb < v_seq {
                        continue;
                    }
                }
                let Some(w) = glue::branch_like(exit.orig, exit.site, veneer) else {
                    continue;
                };
                w
            } else {
                continue;
            };
            // SAFETY: `exit.site` is inside freshly written arena code not yet visible in L2.
            unsafe {
                self.host
                    .write_code(exit.site as *const u8, &word.to_le_bytes());
            }
            g.arenas[k].push_incoming(
                dst.slot as usize,
                Incoming::direct(exit.src_slot, exit.off, exit.orig),
            );
            prelinked_count += 1;
        }

        if loaded_count > 0 {
            for &(_, h_lo, h_hi, c_lo, c_hi) in &batch.win_ranges {
                if h_lo < h_hi {
                    // SAFETY: `[h_lo, h_hi)` lies inside freshly written hot code.
                    unsafe {
                        self.host
                            .flush_icache(h_lo as *const u8, (h_hi - h_lo) as usize);
                    }
                }
                if c_lo < c_hi {
                    // SAFETY: `[c_lo, c_hi)` lies inside freshly written cold code.
                    unsafe {
                        self.host
                            .flush_icache(c_lo as *const u8, (c_hi - c_lo) as usize);
                    }
                }
            }
            ix.publish(ix_n);
            if let Some(bigger) = self.l2().grown_for(batch.entries.len()) {
                let bigger = Box::into_raw(Box::new(bigger));
                let old = self.shared.l2.swap(bigger, Ordering::AcqRel);
                g.limbo_l2.push(old);
                self.has_limbo_l2.store(true, Ordering::Release);
                self.stats.l2_grows.fetch_add(1, Ordering::Relaxed);
            }
            for &(r_rip, tagged_entry) in &batch.entries {
                if !self.l2().insert(r_rip, tagged_entry) {
                    let bigger = Box::into_raw(Box::new(self.l2().grown()));
                    // SAFETY: fresh table we own.
                    unsafe { (*bigger).insert(r_rip, tagged_entry) };
                    let old = self.shared.l2.swap(bigger, Ordering::AcqRel);
                    g.limbo_l2.push(old);
                    self.has_limbo_l2.store(true, Ordering::Release);
                    self.stats.l2_grows.fetch_add(1, Ordering::Relaxed);
                }
            }
            self.stats
                .disk_loaded
                .fetch_add(loaded_count, Ordering::Relaxed);
            if loop_count > 0 {
                self.stats
                    .loops_compiled
                    .fetch_add(loop_count, Ordering::Relaxed);
            }
            if prelinked_count > 0 {
                self.stats
                    .links
                    .fetch_add(prelinked_count, Ordering::Relaxed);
            }
        }
        let thp_k = g.active;
        let thp_used = g.arenas[thp_k].used;
        // Release `CodeLock` before reclaiming/dropping decoded buffers.
        drop(g);
        if loaded_count > 0 {
            self.maybe_advise_huge_code(thp_k, thp_used);
        }
        drop(guard);
        (processed, loaded_count)
    }

    // ---- compile and publish (§3.6) ----

    /// [`Cache::compile_untimed`], timed: how long the missing thread waits.
    fn compile(
        &self,
        st: *mut CpuState,
        rip: u64,
        masks: u8,
        fetch: &dyn Fn(u64, &mut [u8]) -> usize,
    ) -> Result<Target, Stop> {
        let t0 = self.host.now_ns();
        let r = self.compile_untimed(st, rip, masks, fetch);
        let dt = self.host.now_ns().saturating_sub(t0);
        self.stats.compile_ns.fetch_add(dt, Ordering::Relaxed);
        self.stats.compile_max_ns.fetch_max(dt, Ordering::Relaxed);
        r
    }

    fn compile_untimed(
        &self,
        st: *mut CpuState,
        rip: u64,
        masks: u8,
        fetch: &dyn Fn(u64, &mut [u8]) -> usize,
    ) -> Result<Target, Stop> {
        let disk_teb_ok =
            !self.cfg.opts.immutable_teb || self.teb_state.load(Ordering::Acquire) == TEB_IMMUTABLE;
        let disk_wg_ok = !(self.cfg.opts.wrap_guard || self.cfg.opts.wrap_guard_ends)
            || self.wrap_guard_state.load(Ordering::Acquire) == WG_ACTIVE;
        if self.cfg.disk_cache && disk_teb_ok && disk_wg_ok && masks == MXCSR_ALL_MASKED {
            if let Some(hit) = self.try_load_module_cache(st, rip) {
                self.maybe_checkpoint_disk_caches(st);
                return Ok(hit);
            }
            if self.has_lazy_exec.load(Ordering::Acquire)
                && let Some(hit) = self.try_demand_publish_exec(st, rip)
            {
                self.maybe_checkpoint_disk_caches(st);
                return Ok(hit);
            }
        }
        self.maybe_checkpoint_disk_caches(st);
        let mut slot = self.take_scratch();
        let mut tries = 0u32;
        loop {
            tries = tries.saturating_add(1);
            if tries >= 8 {
                self.host.yield_now();
            }
            let epoch = self.epoch();
            let hints_gen = self.hints_gen.load(Ordering::Acquire);
            let disk_seq = self.disk_inval_seq.load(Ordering::Acquire);
            // SAFETY: `st` is this thread's state; W_XPWL points at an AtomicU32.
            let xpwl = unsafe { &*((*st).rt[W_XPWL] as *const AtomicU32) };
            if xpwl.load(Ordering::Acquire) != 0 {
                self.host.drain();
            }
            let pre = if self.cfg.smc {
                self.prescan(rip, &mut slot.buf)
            } else {
                PreScan {
                    fetched: None,
                    checked: false,
                    held: [None; 2],
                }
            };
            // Compile for Checked from the start when the page already is,
            // instead of translating with loops/ICs/frame proofs and then
            // retranslating once `track_pages` reports Checked.
            let pre_checked = pre.checked;
            let checked_inline = self.cfg.checked_inline && self.cfg.opts.guest_base == 0;
            let mut n = match pre.fetched {
                Some(n) => n,
                None => fetch(rip, &mut slot.buf),
            };
            let mut opts = self.cfg.opts;
            opts.mxcsr_masks = masks & MXCSR_ALL_MASKED;
            opts.x87_fp_armed = masks == MXCSR_ALL_MASKED;
            if masks & STEP_KEY != 0 {
                opts.max_insts = 1;
            }
            opts.x87_top = self.x87_top_for(st, rip);
            let mut st_tso = self.mt_state.load(Ordering::Acquire) == ST_ACTIVE
                && opts.policy == armor_core::policy::Policy::Proven
                && !opts.hw_tso
                && !pre_checked
                && masks == MXCSR_ALL_MASKED
                && opts.max_insts == self.cfg.opts.max_insts;
            if st_tso
                && (self.stats.st_tso_compiles.load(Ordering::Relaxed) & 31) == 0
                && self.host.os_thread_count() != Some(1)
            {
                self.force_multi_thread(Some(st));
                st_tso = false;
            }
            opts.single_thread = st_tso;
            let imm_teb = self.teb_state.load(Ordering::Acquire) == TEB_IMMUTABLE;
            opts.immutable_teb = imm_teb;
            let wg_active = self.wrap_guard_state.load(Ordering::Acquire) == WG_ACTIVE;
            opts.wrap_guard &= wg_active;
            opts.wrap_guard_ends &= wg_active;
            let ebp_excluded = self.has_ebp_not_stack.load(Ordering::Acquire)
                && self.cold.ebp_not_stack.lock_with(|| {}).contains(&rip);
            opts.ebp_stack_guard = opts.ebp_stack_guard && !pre_checked && !ebp_excluded;
            if self.has_single.load(Ordering::Acquire) {
                let single = self.cold.single.lock_with(|| {});
                if single.contains(&rip) {
                    opts.max_insts = 1;
                } else if let Some(&s) = single.range(rip + 1..rip + n as u64).next() {
                    n = (s - rip) as usize;
                }
            }
            if masks != MXCSR_ALL_MASKED || pre_checked || opts.max_insts == 1 {
                // A Checked region keeps its in-region loop when it can get
                // an inline check: each yield re-enters that check.
                if pre_checked && checked_inline && masks == MXCSR_ALL_MASKED && opts.max_insts != 1
                {
                    opts.checked_loop = opts.in_region_loops;
                } else {
                    opts.in_region_loops = false;
                }
                if pre_checked && checked_inline && masks == MXCSR_ALL_MASKED {
                    // Emit CALLs without RAS pushes so Checked CALL regions
                    // stay inline-checked, linkable, and L1-cached (no Rust trap).
                    opts.no_ras_push = true;
                }
                opts.indirect_ic = false;
                opts.inline_l1_indirect = false;
                // Checked CALLs must not push (`no_ras_push` or `GLUE_RAS_PUSH`
                // → `noop_ret`) and unmasked RETs leave through `glue.poll`.
                opts.inline_ras = false;
                opts.inline_ras_push = false;
            }
            if n == 0 {
                return Err(Stop::Fault {
                    reason: Reason::Access,
                    rip,
                });
            }
            let split: Vec<u64> = if self.has_unaligned.load(Ordering::Acquire) {
                let u = self.cold.unaligned.lock_with(|| {});
                u.range(rip..rip.saturating_add(n as u64))
                    .copied()
                    .collect()
            } else {
                Vec::new()
            };
            let hint_snap = if opts.policy == armor_core::policy::Policy::Proven {
                Some(self.cold.hints.lock_with(|| {}).snapshot())
            } else {
                None
            };
            let hi = rip.saturating_add(n as u64);
            let lazy_pdata = if opts.policy == armor_core::policy::Policy::Proven
                && self.cfg.pdata_hints
                && !pre_checked
                && hint_snap.as_ref().is_none_or(|s| {
                    crate::hints::slice_overlapping(&s.frame_ranges, rip, hi).is_empty()
                        && crate::hints::slice_overlapping(&s.frame_derived_ranges, rip, hi)
                            .is_empty()
                }) {
                self.host.pdata_hints(rip)
            } else {
                None
            };
            let mut policy_hints = match &hint_snap {
                Some(s) => {
                    let mut fr = crate::hints::slice_overlapping(&s.frame_ranges, rip, hi);
                    let mut fd = crate::hints::slice_overlapping(&s.frame_derived_ranges, rip, hi);
                    if fr.is_empty()
                        && fd.is_empty()
                        && let Some((lfr, lfd)) = &lazy_pdata
                    {
                        fr = crate::hints::slice_overlapping(lfr, rip, hi);
                        fd = crate::hints::slice_overlapping(lfd, rip, hi);
                    }
                    armor_core::policy::PolicyHints {
                        readonly_ranges: &s.readonly_ranges,
                        metadata_ranges: s.metadata_overlapping(rip, hi),
                        volatile_ranges: s.volatile_overlapping(rip, hi),
                        user_ranges: &[],
                        frame_ranges: fr,
                        frame_derived_ranges: fd,
                        no_unwind_ranges: &[],
                    }
                }
                None => armor_core::policy::PolicyHints::EMPTY,
            };
            // Under every policy: code outside the x64 ABI gets fault-free TSO.
            let no_unwind = hint_snap
                .clone()
                .unwrap_or_else(|| self.cold.hints.lock_with(|| {}).snapshot())
                .no_unwind_ranges(rip, hi);
            policy_hints.no_unwind_ranges = &no_unwind;
            if pre_checked {
                // Checked regions never use stack-escape frame proofs (below).
                policy_hints.frame_ranges = &[];
                policy_hints.frame_derived_ranges = &[];
            }
            if !policy_hints.frame_ranges.is_empty()
                || !policy_hints.frame_derived_ranges.is_empty()
            {
                self.stats.pdata_hits.fetch_add(1, Ordering::Relaxed);
            }
            // What decides this translation besides the bytes, for verified
            // `.armorcache` records (`diskcache::hints_fingerprint`).
            let fingerprint = |p: &armor_core::policy::PolicyHints<'_>, len: u64| {
                crate::diskcache::hints_fingerprint(
                    rip,
                    len,
                    [
                        p.frame_ranges,
                        p.frame_derived_ranges,
                        p.metadata_ranges,
                        p.volatile_ranges,
                        p.no_unwind_ranges,
                    ],
                    &split,
                    opts.x87_top,
                )
            };
            // The options a staged region was compiled with (below).
            // NEVER persist `ST-TSO` blocks (or regions after `WRGSBASE`
            // disabled `immutable_teb`) into `.armorcache`.
            let stageable = self.cfg.disk_cache
                && !pre_checked
                && !ebp_excluded
                && !opts.single_thread
                && (!self.cfg.opts.immutable_teb || imm_teb)
                && (!(self.cfg.opts.wrap_guard || self.cfg.opts.wrap_guard_ends) || wg_active)
                && masks == MXCSR_ALL_MASKED
                && opts.max_insts == self.cfg.opts.max_insts;
            // Lock-free verified record check + zero-alloc decode: hold
            // `self.cold.disk` only for the ~30 ns binary search + `Arc::clone`,
            // verify bytes and decode into `slot.decode` completely unlocked,
            // and re-acquire `self.cold.disk` only on mismatch to tombstone.
            let from_disk = if stageable && self.has_verified.load(Ordering::Acquire) {
                let lookup = self
                    .cold
                    .disk
                    .lock_with(|| {})
                    .lookup_verified_entry(rip, self.host.now_ns());
                if let Some(v) = lookup {
                    let s = &mut *slot;
                    let decoded = crate::diskcache::verify_and_decode_record(
                        &v.backing,
                        v.off,
                        v.base,
                        v.img_size,
                        &s.buf[..n],
                        |len| fingerprint(&policy_hints, len),
                        &mut s.decode,
                    );
                    if decoded.is_none() {
                        let retired = {
                            let mut d = self.cold.disk.lock_with(|| {});
                            d.record_verified_mismatch(v.base, &v.identity, &v.backing, v.rva);
                            if !d.has_lazy() {
                                self.has_verified.store(false, Ordering::Release);
                            }
                            d.take_retired_lazy()
                        };
                        drop(v.backing);
                        if !retired.is_empty() {
                            self.drain_retired_bufs(retired, false);
                        }
                        self.stats
                            .disk_verify_misses
                            .fetch_add(1, Ordering::Relaxed);
                    } else {
                        drop(v.backing);
                    }
                    decoded
                } else {
                    None
                }
            } else {
                None
            };
            let from_disk_hit = from_disk.is_some();
            let mut extra_captured = [(0u64, 0usize); armor_core::ir::MAX_EXTRA_SPANS];
            let mut extra_held = [None::<(u64, u64)>; armor_core::ir::MAX_EXTRA_SPANS];
            let mut extra_captured_len = 0usize;
            let mut c = match from_disk {
                Some(c) => c,
                None => {
                    let allow_ext_flags =
                        masks == MXCSR_ALL_MASKED && !pre_checked && opts.max_insts > 1;
                    // Per-span `single` filtering in `fetch_span_cb` keeps superblocks
                    // active across unrelated pages even after an inline-SMC `mark_single`.
                    let allow_superblocks =
                        masks == MXCSR_ALL_MASKED && !pre_checked && opts.max_insts > 1;
                    let rip_guest_page = rip & !0xfff;
                    let rip_guest_page_end = rip_guest_page.saturating_add(0x1000);
                    let allow_cold_flags = allow_ext_flags
                        && (!self.cfg.disk_cache
                            || !Self::bloom_may_hit(
                                &self.module_bloom,
                                rip,
                                rip.saturating_add(1),
                            )
                            || self.cold.disk.lock_with(|| {}).exec_span_cap(rip, 1) > 0);
                    let bitness = if self.cfg.opts.mode == armor_core::Mode::X86 {
                        32
                    } else {
                        64
                    };
                    let target_flags_cb = |target: u64| -> armor_core::ir::FlagSet {
                        if !allow_ext_flags {
                            return armor_core::ir::FlagSet::ALL;
                        }
                        if let Some(e) = self.lookup(target) {
                            let info = self.region_of_entry(e);
                            // Both immutable RX and SMC-protected (`!checked()`) regions
                            // are write-watched and drain `flag_deps_by_target` on any
                            // write/patch/unlink (`invalidate_hit_ex` + `unlink_batch`).
                            if self.flag_target_eligible(info) {
                                return armor_core::ir::FlagSet(info.entry_flags_live());
                            }
                            return armor_core::ir::FlagSet::ALL;
                        }
                        // Cold-target same-4KiB-page SMC-safe byte lookahead: `rip`'s 4 KiB
                        // guest page is already tracked and generation-checked (and immutable
                        // when disk-cached), so reading up to `COLD_FLAG_LOOKAHEAD` bytes
                        // within it computes conservative `entry_flags_live` with zero locks.
                        if allow_cold_flags
                            && target >= rip_guest_page
                            && target < rip_guest_page_end
                            && !self.host.is_native(target)
                        {
                            let mut buf = [0u8; COLD_FLAG_LOOKAHEAD];
                            let want = (rip_guest_page_end - target).min(buf.len() as u64) as usize;
                            let got = fetch(target, &mut buf[..want]);
                            if got > 0 {
                                return armor_core::frontend::quick_entry_flags_live(
                                    &buf[..got],
                                    target,
                                    bitness,
                                    opts.avx,
                                );
                            }
                        }
                        armor_core::ir::FlagSet::ALL
                    };
                    let has_unaligned_global = self.has_unaligned.load(Ordering::Acquire);
                    let split_cb = |pc: u64| -> bool {
                        if pc >= rip && pc < rip.saturating_add(n as u64) {
                            split.binary_search(&pc).is_ok()
                        } else if has_unaligned_global {
                            self.cold.unaligned.lock_with(|| {}).contains(&pc)
                        } else {
                            false
                        }
                    };
                    let s = &mut *slot;
                    let cap_cell = core::cell::RefCell::new((
                        &mut s.extra_buf,
                        &mut extra_captured,
                        &mut extra_held,
                        &mut extra_captured_len,
                    ));
                    let allow_tail_dedup =
                        !pre_checked && masks == MXCSR_ALL_MASKED && opts.max_insts > 1;
                    let is_compiled_cb = |target: u64| -> bool {
                        self.lookup(target).is_some_and(|e| {
                            let info = self.region_of_entry(e);
                            !info.checked() && info.mxcsr_masks == MXCSR_ALL_MASKED
                        })
                    };
                    let fetch_span_cb = |target: u64, dst: &mut [u8]| -> usize {
                        if dst.is_empty() {
                            let mut st = cap_cell.borrow_mut();
                            *st.3 = 0;
                            st.1.fill((0, 0));
                            st.2.fill(None);
                            return 0;
                        }
                        // Never chain superblocks into host-native code (e.g. ARM64EC
                        // function bodies sharing a hybrid PE `.text` section with x64
                        // fast-forward thunks, or redirected ntdll syscall stubs), or
                        // duplicate an already-compiled linkable target.
                        if self.host.is_native(target)
                            || (allow_tail_dedup && is_compiled_cb(target))
                        {
                            return 0;
                        }
                        let (p, ps) = self.page_of(target);
                        let page_rem = (p.saturating_add(ps).saturating_sub(target)) as usize;
                        let mut held_page: Option<(u64, u64)> = None;
                        let cap = if self.cfg.smc {
                            let pg = self.pages.lock_with(|| {});
                            if self.is_protect_pending(p) {
                                0
                            } else if let Some(r) = pg.get(&p) {
                                // Accept both write-protected (`guest.is_some()`) and verified
                                // immutable RX (`known_rx`) pages, matching `prescan`.
                                if (r.guest.is_some() || r.known_rx)
                                    && !r.busy
                                    && !r.checked
                                    && r.protect_pending == 0
                                    && r.xproc_write_until == 0
                                {
                                    held_page = Some((p, r.generation));
                                    dst.len().min(page_rem)
                                } else {
                                    0
                                }
                            } else {
                                drop(pg);
                                let in_bloom = self.cfg.disk_cache
                                    && Self::bloom_may_hit(
                                        &self.module_bloom,
                                        target,
                                        target.saturating_add(1),
                                    );
                                if in_bloom {
                                    self.cold
                                        .disk
                                        .lock_with(|| {})
                                        .exec_span_cap(target, dst.len().min(page_rem))
                                } else if let Some(m) = self.host.query(p)
                                    && m.committed
                                    && matches!(m.prot, Prot::ReadExec | Prot::ReadWriteExec)
                                    && !self.is_protect_pending(p)
                                {
                                    let avail = m.base.saturating_add(m.len).saturating_sub(target)
                                        as usize;
                                    dst.len().min(page_rem).min(avail)
                                } else {
                                    0
                                }
                            }
                        } else if dst.len() > page_rem && self.host.is_native(p.saturating_add(ps))
                        {
                            page_rem
                        } else {
                            dst.len()
                        };
                        if cap == 0 {
                            return 0;
                        }
                        // Never chain superblock spans across unwindless code or
                        // `/volatileMetadata` ranges outside Span 0's sliced hints:
                        // unwindless code requires `TsoChecked` + `UNWINDLESS_SP_GAP`,
                        // and listed volatile PCs require explicit fences.
                        let span_end = target.saturating_add(cap as u64);
                        let mut safe_end = span_end;
                        if let Some(ref hs) = hint_snap {
                            let vr = hs.volatile_overlapping(target, safe_end);
                            for r in vr {
                                if r.start <= target {
                                    return 0;
                                }
                                safe_end = safe_end.min(r.start);
                            }
                            let nu = hs.no_unwind_ranges(target, safe_end);
                            for r in &nu {
                                if r.start <= target {
                                    return 0;
                                }
                                safe_end = safe_end.min(r.start);
                            }
                        } else if !no_unwind.is_empty() {
                            return 0;
                        }
                        // Per-span inline-SMC `single` guard: stop strictly before any
                        // single-instruction PC without disabling superblocks elsewhere.
                        if self.has_single.load(Ordering::Acquire) {
                            let single = self.cold.single.lock_with(|| {});
                            if let Some(&s) = single.range(target..safe_end).next() {
                                if s == target {
                                    return 0;
                                }
                                safe_end = s;
                            }
                        }
                        let cap = safe_end.saturating_sub(target) as usize;
                        if cap == 0 {
                            return 0;
                        }
                        let got = fetch(target, &mut dst[..cap]).min(cap);
                        if got > 0 {
                            let mut st = cap_cell.borrow_mut();
                            let idx = *st.3;
                            if idx < armor_core::ir::MAX_EXTRA_SPANS {
                                st.0[idx][..got].copy_from_slice(&dst[..got]);
                                st.1[idx] = (target, got);
                                st.2[idx] = held_page;
                            }
                            *st.3 = idx.saturating_add(1);
                        }
                        got
                    };
                    let allow_ro_jtab = opts.policy == armor_core::policy::Policy::Proven
                        && !pre_checked
                        && masks == MXCSR_ALL_MASKED
                        && !policy_hints.readonly_ranges.is_empty();
                    let read_ro_cb = |guest_addr: u64, dst: &mut [u8]| -> bool {
                        if dst.is_empty() {
                            return true;
                        }
                        let byte_len = dst.len() as u64;
                        let Some(guest_end) = guest_addr.checked_add(byte_len) else {
                            return false;
                        };
                        let idx = policy_hints
                            .readonly_ranges
                            .partition_point(|r| r.start <= guest_addr);
                        if idx == 0
                            || !policy_hints.readonly_ranges[idx - 1]
                                .contains_span(guest_addr, byte_len)
                        {
                            return false;
                        }
                        let host_base = if opts.mode == armor_core::Mode::X86 {
                            opts.guest_base
                        } else {
                            0
                        };
                        let Some(host_start) = guest_addr.checked_add(host_base) else {
                            return false;
                        };
                        let Some(host_end) = guest_end.checked_add(host_base) else {
                            return false;
                        };
                        let mut cur = host_start;
                        while cur < host_end {
                            let Some(m) = self.host.query(cur) else {
                                return false;
                            };
                            if !m.committed || matches!(m.prot, Prot::None) {
                                return false;
                            }
                            if self.cfg.smc && writable(m.prot) {
                                return false;
                            }
                            let Some(m_end) = m.base.checked_add(m.len) else {
                                return false;
                            };
                            if m_end <= cur {
                                return false;
                            }
                            cur = m_end.min(host_end);
                        }
                        self.host.read_readonly(host_start, dst)
                    };
                    let ctx = armor_core::CompileCtx {
                        target_flags: &target_flags_cb,
                        fetch_span: allow_superblocks
                            .then_some(&fetch_span_cb as &dyn Fn(u64, &mut [u8]) -> usize),
                        read_ro: allow_ro_jtab
                            .then_some(&read_ro_cb as &dyn Fn(u64, &mut [u8]) -> bool),
                        is_compiled: allow_tail_dedup
                            .then_some(&is_compiled_cb as &dyn Fn(u64) -> bool),
                    };
                    let c = armor_core::translate_probed_with(
                        &mut s.scratch,
                        &s.buf[..n],
                        rip,
                        &opts,
                        &split_cb,
                        &policy_hints,
                        &ctx,
                        &mut |_| {},
                    )
                    .map_err(|error| Stop::Translate { pc: rip, error })?;
                    self.stats.translations.fetch_add(1, Ordering::Relaxed);
                    c
                }
            };
            self.host.trace("compiled", rip, c.code.len() as u64);
            // First translated `WRGSBASE`: permanently disable `immutable_teb`,
            // flush any prior `PROOF_IMMUTABLE_TEB` code, and re-translate this
            // region with `immutable_teb = false` before installing it.
            if c.writes_gs_base && self.teb_state.load(Ordering::Acquire) != TEB_DYNAMIC {
                if from_disk_hit {
                    slot.decode.reclaim(c);
                }
                self.disable_immutable_teb(Some(st));
                continue;
            }
            // §3.6 step 1: hold the source pages read-only (Span 0 + any extra
            // superblock spans), then re-read the bytes. Checked pages stay
            // writable (§4.1) and verify bytes at dispatch (always single-span).
            let mut len = c.guest_len.clamp(1, n as u64) as usize;
            let tracked = if self.cfg.smc {
                let mut span_ranges = [(0u64, 0u64); 1 + armor_core::ir::MAX_EXTRA_SPANS];
                span_ranges[0] = (rip, rip + len as u64);
                let mut nspans = 1usize;
                for &(epc, elen) in c.extra_spans.as_slice() {
                    span_ranges[nspans] = (epc, epc + u64::from(elen));
                    nspans += 1;
                }
                let Some(t) = self.track_spans(st, &span_ranges[..nspans]) else {
                    if from_disk_hit {
                        slot.decode.reclaim(c);
                    }
                    self.stats.discarded.fetch_add(1, Ordering::Relaxed);
                    self.host.yield_now();
                    continue;
                };
                if t.checked {
                    // Inline SMC on a writable Checked page does not fault:
                    // disable indirect ICs, superblocks, cross-region flag deps,
                    // and in-region loops unless the region gets an inline check.
                    let loops = opts.in_region_loops && checked_inline && masks == MXCSR_ALL_MASKED;
                    let no_ras = checked_inline && masks == MXCSR_ALL_MASKED;
                    let mut retranslate = opts.in_region_loops != loops
                        || (loops && !opts.checked_loop)
                        || opts.no_ras_push != no_ras
                        || opts.indirect_ic
                        || opts.inline_l1_indirect
                        || opts.inline_ras
                        || opts.inline_ras_push
                        || opts.ebp_stack_guard
                        || !c.extra_spans.is_empty()
                        || !c.flag_dep_targets.is_empty()
                        || c.has_jump_table;
                    opts.in_region_loops = loops;
                    opts.checked_loop = loops;
                    opts.no_ras_push = no_ras;
                    opts.indirect_ic = false;
                    opts.inline_l1_indirect = false;
                    opts.inline_ras = false;
                    opts.inline_ras_push = false;
                    opts.ebp_stack_guard = false;
                    if !policy_hints.frame_ranges.is_empty()
                        || !policy_hints.frame_derived_ranges.is_empty()
                    {
                        policy_hints.frame_ranges = &[];
                        policy_hints.frame_derived_ranges = &[];
                        retranslate = true;
                    }
                    // Ends: loops go off at most once; then `cut` < the
                    // region's instruction count <= `max_insts`, so
                    // `max_insts` strictly shrinks.
                    loop {
                        if retranslate {
                            c = {
                                let s = &mut *slot;
                                armor_core::translate_with_scratch(
                                    &mut s.scratch,
                                    &s.buf[..n],
                                    rip,
                                    &opts,
                                    &|pc| split.binary_search(&pc).is_ok(),
                                    &policy_hints,
                                )
                            }
                            .map_err(|error| Stop::Translate { pc: rip, error })?;
                            self.stats.translations.fetch_add(1, Ordering::Relaxed);
                            len = c.guest_len.clamp(1, n as u64) as usize;
                        }
                        retranslate = true;
                        // A loop runs up to 64 passes between checks: only
                        // one that stores nothing (so never into its own
                        // bytes) may loop on a Checked page.
                        if opts.in_region_loops && has_guest_store(&c) {
                            opts.in_region_loops = false;
                            // Not a loop after all: cut in the same pass.
                            if !is_in_region_loop(rip, &c)
                                && let Some(cut) = first_write_before_end(&c)
                            {
                                opts.max_insts = cut;
                            }
                        } else if let Some(cut) = first_write_before_end(&c) {
                            opts.max_insts = cut;
                        } else {
                            break;
                        }
                    }
                } else if Self::held_since_fetch_spans(
                    &pre,
                    &extra_captured,
                    &extra_held,
                    extra_captured_len,
                    &t,
                    rip,
                    rip + len as u64,
                    c.extra_spans.as_slice(),
                    self.page_of(rip).1,
                ) && xpwl.load(Ordering::Acquire) == 0
                {
                    // Fetch #2 would re-read bytes no one could have changed:
                    // the pages were read-only before fetch #1 and their
                    // generations held, and no cross-process entry is queued.
                    self.stats.refetch_skipped.fetch_add(1, Ordering::Relaxed);
                } else {
                    let mut changed = fetch(rip, &mut slot.again[..len]) < len
                        || slot.again[..len] != slot.buf[..len];
                    if !changed && !c.extra_spans.is_empty() {
                        if extra_captured_len > extra_captured.len() {
                            changed = true;
                        } else {
                            for &(epc, elen) in c.extra_spans.as_slice() {
                                let elen = elen as usize;
                                let orig_idx = extra_captured[..extra_captured_len]
                                    .iter()
                                    .position(|&(p, got)| p == epc && got >= elen);
                                let Some(idx) = orig_idx else {
                                    changed = true;
                                    break;
                                };
                                if fetch(epc, &mut slot.extra_again[..elen]) < elen
                                    || slot.extra_again[..elen] != slot.extra_buf[idx][..elen]
                                {
                                    changed = true;
                                    break;
                                }
                            }
                        }
                    }
                    // Lookahead bytes were read before the page was held: redo
                    // them now that it is, like fetch #2 does for the spans.
                    let gp = rip & !0xfff;
                    if !changed && !from_disk_hit {
                        let bitness = if self.cfg.opts.mode == Mode::X86 {
                            32
                        } else {
                            64
                        };
                        changed = c.flag_dep_targets.iter().any(|&(t, used)| {
                            if t & !0xfff != gp {
                                return false;
                            }
                            let live = if let Some(e) = self.lookup(t) {
                                let info = self.region_of_entry(e);
                                if self.flag_target_eligible(info) {
                                    info.entry_flags_live()
                                } else {
                                    armor_core::ir::FlagSet::ALL.0
                                }
                            } else {
                                let mut b = [0u8; COLD_FLAG_LOOKAHEAD];
                                let want = (gp + 0x1000 - t).min(b.len() as u64) as usize;
                                let got = fetch(t, &mut b[..want]);
                                armor_core::frontend::quick_entry_flags_live(
                                    &b[..got],
                                    t,
                                    bitness,
                                    opts.avx,
                                )
                                .0
                            };
                            live & !used != 0
                        });
                    }
                    if changed {
                        if from_disk_hit {
                            slot.decode.reclaim(c);
                        }
                        self.stats.discarded.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                }
                t
            } else {
                TrackedPages {
                    pages: [(0, 0); 6],
                    len: 0,
                    checked: false,
                    immutable: true,
                }
            };
            let checked = tracked.checked;
            if pre_checked && !checked {
                // Page demoted between `prescan` and `track_spans`: discard this
                // `pre_checked` translation (`no_ras_push`, no IC/L1/frame proofs)
                // and retry so the newly Protected page compiles at full speed.
                if from_disk_hit {
                    slot.decode.reclaim(c);
                }
                self.stats.discarded.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let sets_mxcsr = c.sets_mxcsr;
            let pure_x87 = c.pure_x87;
            let ic_eligible =
                !checked && !sets_mxcsr && masks == MXCSR_ALL_MASKED && !c.ic_sites.is_empty();
            let uses_fp = pure_x87 || c.x87_sync || uses_fp_code(&c.code);
            let has_call = checked && has_call_glue(&c.code);
            // Checked CALL regions keep the dispatcher's glue swap (no RAS
            // pushes): links, L1 and RAS never reach them.
            let inline_check = checked
                && checked_inline
                && !has_call
                && !sets_mxcsr
                && masks == MXCSR_ALL_MASKED
                && len <= glue::CHECK_MAX_BYTES;
            let has_xpwl = self.host.has_xpwl();
            let has_arm_fp = uses_fp && masks == MXCSR_ALL_MASKED;
            let mut need = region_bytes(&c, ic_eligible, uses_fp, has_xpwl, has_arm_fp);
            if inline_check {
                need.2 += glue::checked_stub_max_len(len, has_xpwl);
            }
            if need.0 + need.1 + need.2 + 12 > self.cfg.arena_size {
                return Err(Stop::Translate {
                    pc: rip,
                    error: Error::Internal("region larger than an arena".into()),
                });
            }
            let used_ro_hint = !c.ro_ranges.is_empty()
                || c.relaxed.iter().any(|r| {
                    r.why
                        == armor_core::policy::Provenance::Proof(
                            armor_core::policy::PROOF_READONLY_PAGE,
                        )
                });
            if let Some(snap) = &hint_snap
                && !snap.ro_used.load(Ordering::Relaxed)
                && used_ro_hint
            {
                let mut h = self.cold.hints.lock_with(|| {});
                snap.ro_used.store(true, Ordering::Release);
                h.mark_all_ro_cached();
            }
            let used_teb_hint = imm_teb
                && c.relaxed.iter().any(|r| {
                    r.why
                        == armor_core::policy::Provenance::Proof(
                            armor_core::policy::PROOF_IMMUTABLE_TEB,
                        )
                });
            let compiled_loop = opts.in_region_loops && is_in_region_loop(rip, &c);
            let counted_chunk = c.counted_chunk;
            let counted_chunk_exit_flags = c.counted_chunk_exit_flags;
            // Prepare `DiskRegion` lock-free outside both `CodeLock` and `self.cold.disk`,
            // capturing the unmutated position-independent `Compiled` before `publish`
            // relocates branches and patches direct RAS.
            let staged = if !from_disk_hit
                && stageable
                && !c.writes_gs_base
                && !checked
                && (c.flag_dep_targets.is_empty()
                    || (tracked.immutable
                        && c.flag_dep_targets.iter().all(|&(t, _)| {
                            self.lookup(t)
                                .is_none_or(|e| self.region_of_entry(e).immutable())
                        })))
                && Self::bloom_may_hit(&self.module_bloom, rip, rip.saturating_add(1))
            {
                debug_assert!(
                    !opts.single_thread
                        && !c.relaxed.iter().any(|r| {
                            r.why
                                == armor_core::policy::Provenance::Proof(
                                    armor_core::policy::PROOF_SINGLE_THREAD,
                                )
                        })
                );
                let cur_seq = self.disk_inval_seq.load(Ordering::Acquire);
                let target = self.cold.disk.lock_with(|| {}).stage_target(
                    rip,
                    &c,
                    used_ro_hint,
                    disk_seq,
                    cur_seq,
                );
                target.and_then(|st_tgt| {
                    let verify = if st_tgt.needs_verify {
                        let bytes = &slot.buf[..len];
                        if bytes.len() as u64 != c.guest_len {
                            return None;
                        }
                        Some((fingerprint(&policy_hints, c.guest_len), bytes))
                    } else {
                        None
                    };
                    let r = crate::diskcache::PackedRecord::from_compiled(
                        st_tgt.base,
                        st_tgt.identity.size_of_image,
                        rip,
                        &c,
                        used_ro_hint,
                        compiled_loop,
                        !split.is_empty(),
                        Some(uses_fp),
                        verify,
                    )?;
                    Some((st_tgt.base, st_tgt.identity, r))
                })
            } else {
                None
            };
            let mut g = self.lock_code(Some(st));
            // Step 3: discard if a flush ran, ST-TSO transitioned to MT, PE
            // hints changed, any source page's generation moved, or any
            // cross-region `entry_flags_live` target changed since step 1.
            let rip_guest_page = rip & !0xfff;
            let rip_guest_page_end = rip_guest_page.saturating_add(0x1000);
            let flag_deps_ok = c.flag_dep_targets.iter().all(|&(dep_rip, used_live)| {
                if let Some(e) = self.lookup(dep_rip) {
                    let info = self.region_of_entry(e);
                    self.flag_target_eligible(info) && (info.entry_flags_live() & !used_live) == 0
                } else {
                    // Same-4KiB-page cold lookahead is validated by `pages_unchanged` below
                    // and invalidated whenever `rip`'s Protected/RX page changes.
                    !checked && dep_rip >= rip_guest_page && dep_rip < rip_guest_page_end
                }
            });
            if self.epoch() != epoch
                || (st_tso && self.mt_state.load(Ordering::Acquire) != ST_ACTIVE)
                || (imm_teb && self.teb_state.load(Ordering::Acquire) != TEB_IMMUTABLE)
                || ((opts.wrap_guard || opts.wrap_guard_ends)
                    && self.wrap_guard_state.load(Ordering::Acquire) != WG_ACTIVE)
                || self.hints_gen.load(Ordering::Acquire) != hints_gen
                || !self.pages_unchanged(&tracked.pages[..tracked.len])
                || !flag_deps_ok
            {
                drop(g);
                if from_disk_hit {
                    slot.decode.reclaim(c);
                }
                self.stats.discarded.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let existing = if masks == MXCSR_ALL_MASKED {
                self.lookup(rip)
            } else {
                g.unmasked.get(&(rip, masks)).copied()
            };
            if let Some(e) = existing {
                let other = self.region_of_entry(e);
                let (pub_seq, reused) = other.pub_seq_reused();
                if !other.checked() {
                    let tgt = Target {
                        entry: e,
                        pub_seq,
                        reused,
                        checked: false,
                        has_call: false,
                        uses_fp: other.uses_fp(),
                        pure_x87: other.pure_x87(),
                        l1_host: other.l1_host(),
                    };
                    drop(g);
                    if from_disk_hit {
                        slot.decode.reclaim(c);
                    }
                    self.stats.discarded.fetch_add(1, Ordering::Relaxed);
                    return Ok(tgt);
                }
                if checked && other.guest_bytes() == &slot.buf[..len] {
                    let tgt = Target {
                        entry: e,
                        pub_seq,
                        reused,
                        checked: true,
                        has_call: other.has_call(),
                        uses_fp: other.uses_fp(),
                        pure_x87: other.pure_x87(),
                        l1_host: other.l1_host(),
                    };
                    drop(g);
                    if from_disk_hit {
                        slot.decode.reclaim(c);
                    }
                    self.stats.discarded.fetch_add(1, Ordering::Relaxed);
                    return Ok(tgt);
                }
                let blk = other.block();
                if let Some(other_slot) = self.active_slot_exact(&g, blk) {
                    self.unlink_batch(&mut g, &[other_slot as u32]);
                }
            }
            let Some(place) = self.alloc(&mut g, need) else {
                drop(g);
                if from_disk_hit {
                    slot.decode.reclaim(c);
                }
                self.flush_st(Some(st), epoch);
                continue;
            };
            let Some(entry) = self.publish(
                &mut g,
                place,
                rip,
                &mut c,
                checked,
                tracked.immutable,
                has_call,
                uses_fp,
                sets_mxcsr,
                masks,
                used_ro_hint,
                &slot.buf[..len],
                inline_check,
            ) else {
                drop(g);
                if from_disk_hit {
                    slot.decode.reclaim(c);
                }
                return Err(Stop::Translate {
                    pc: rip,
                    error: Error::Internal("cold part out of branch range".into()),
                });
            };
            if st_tso {
                g.st_blocks = g.st_blocks.saturating_add(1);
                self.stats.st_tso_compiles.fetch_add(1, Ordering::Relaxed);
            }
            if used_teb_hint || (from_disk_hit && imm_teb) {
                g.teb_blocks = g.teb_blocks.saturating_add(1);
            }
            if counted_chunk {
                self.stats.counted_chunks.fetch_add(1, Ordering::Relaxed);
            }
            if counted_chunk_exit_flags {
                self.stats
                    .counted_chunk_exit_flags
                    .fetch_add(1, Ordering::Relaxed);
            }
            let pub_info = g.arenas[g.active]
                .metas
                .last()
                .expect("just published")
                .info();
            let l1_host = pub_info.l1_host();
            let (pub_seq, reused) = pub_info.pub_seq_reused();
            let thp_k = g.active;
            let thp_used = g.arenas[thp_k].used;
            drop(g);
            self.maybe_advise_huge_code(thp_k, thp_used);
            if from_disk_hit {
                slot.decode.reclaim(c);
                self.stats.disk_verified.fetch_add(1, Ordering::Relaxed);
            } else if let Some((base, id, r)) = staged
                && (!r.used_ro_hint() || self.hints_gen.load(Ordering::Acquire) == hints_gen)
            {
                let cur_seq = self.disk_inval_seq.load(Ordering::Acquire);
                self.cold.disk.lock_with(|| {}).insert_staged_packed(
                    base,
                    &id,
                    r,
                    disk_seq,
                    cur_seq,
                    self.host.now_ns(),
                );
            }
            if compiled_loop {
                self.stats.loops_compiled.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Target {
                entry,
                pub_seq,
                reused,
                checked,
                has_call,
                uses_fp,
                pure_x87,
                l1_host,
            });
        }
    }

    fn arena_base(&self, k: usize) -> u64 {
        self.index.lo + (k * self.cfg.arena_size) as u64
    }

    /// Room in the active arena for a region of `(pro, hot_code, cold)` bytes
    /// ([`region_bytes`]).
    fn alloc(&self, g: &mut Inner, (pro, hot_code, cold): (usize, usize, usize)) -> Option<Place> {
        let k = g.active;
        let ix = &self.index.arenas[k];
        let a = &mut g.arenas[k];
        if a.metas.len() >= ix.capacity() {
            return None;
        }
        let (block, c) = a.take(pro, hot_code, cold, self.cfg.arena_size, ix)?;
        let base = self.arena_base(k);
        Some(Place {
            block: base + block as u64,
            cold: base + c as u64,
        })
    }

    /// Write and publish region `c` at `place` (from [`Cache::alloc`] with
    /// [`region_bytes`]). `None` (nothing published) if its parts can't reach
    /// each other.
    #[allow(clippy::too_many_arguments)]
    fn publish(
        &self,
        g: &mut Inner,
        place: Place,
        rip: u64,
        c: &mut armor_core::backend::Compiled,
        checked: bool,
        immutable: bool,
        has_call: bool,
        uses_fp: bool,
        sets_mxcsr: bool,
        mxcsr_masks: u8,
        used_ro_hint: bool,
        guest_src: &[u8],
        inline_check: bool,
    ) -> Option<u64> {
        let k = g.active;
        let reused = g.arenas[k].reused;
        let has_xpwl = self.host.has_xpwl();
        let pro_len = prologue_len_for(uses_fp, has_xpwl);
        let block = place.block;
        let entry = block + pro_len as u64;
        let pure_x87 = c.pure_x87;
        let fp_mode = if pure_x87 {
            FpPrologue::X87
        } else if uses_fp {
            FpPrologue::Sse
        } else {
            FpPrologue::None
        };
        let ic_start = g.arenas[k].ic_pool.len() as u32;
        let ic = !checked && !sets_mxcsr && mxcsr_masks == MXCSR_ALL_MASKED;
        let ic_pool_len = g.arenas[k].ic_pool.len();
        let (ic_len, slow, arm_stub, info_off) = lay_out(
            c,
            rip,
            place,
            ic,
            pro_len,
            |call_site| {
                if mxcsr_masks == MXCSR_ALL_MASKED {
                    match fp_mode {
                        FpPrologue::Sse => Some(self.arm_fp_for(k, call_site)),
                        FpPrologue::X87 => Some(self.arm_x87_for(k, call_site)),
                        FpPrologue::None => None,
                    }
                } else {
                    None
                }
            },
            &mut g.arenas[k].ic_pool,
        )?;
        if inline_check {
            // The two-entry inline byte check goes last (`RegionInfo::check_entry`
            // / `check_fwd_entry`), in the room `checked_stub_max_len` reserved.
            let at = place.cold + (c.code.len() - c.hot()) as u64;
            let fp_entry = if uses_fp {
                entry - FP_CHECK_BYTES as u64
            } else {
                entry
            };
            let Some(stub) = glue::checked_stub(at, rip, guest_src, slow, fp_entry, has_xpwl)
            else {
                g.arenas[k].ic_pool.truncate(ic_pool_len);
                return None;
            };
            let base = c.code.len() as u32;
            c.faults
                .extend(stub.loads.iter().map(|&l| (base + l, base + stub.trap)));
            c.code.extend_from_slice(&stub.bytes);
            self.stats.checked_inline.fetch_add(1, Ordering::Relaxed);
        }
        let Some(pro) = glue::prologue_for_mode(block, slow, fp_mode, arm_stub, has_xpwl) else {
            g.arenas[k].ic_pool.truncate(ic_pool_len);
            return None;
        };
        let hot = c.hot();
        let len = pro.bytes().len() + hot;
        let guest_bytes = if checked { guest_src } else { &[] };
        let sites_start = g.arenas[k].sites_pool.len() as u32;
        let sites_len = c.exits.len();
        for x in &c.exits {
            g.arenas[k].sites_pool.push(Site {
                off: x.offset,
                orig: u32::from_le_bytes(
                    c.code[x.offset as usize..x.offset as usize + 4]
                        .try_into()
                        .unwrap_or([0; 4]),
                ),
            });
        }
        let seq = self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let info_ptr = g.arenas[k].slab.alloc_region(&RegionSpec {
            guest: rip,
            guest_len: c.guest_len,
            entry,
            end: block + len as u64,
            cold: place.cold,
            cold_len: (c.code.len() - hot) as u32,
            pub_seq: seq,
            reused,
            checked,
            inline_check,
            has_call,
            uses_fp,
            pure_x87,
            skip_l1_poll: c.skip_l1_poll,
            has_xpwl,
            sets_mxcsr,
            immutable,
            mxcsr_masks,
            entry_flags_live: c.entry_flags_live,
            extra_spans: c.extra_spans.as_slice(),
            guest_bytes,
            pcs: &c.pcs,
            faults: &c.faults,
        });
        c.code[info_off..info_off + COLD_INFO_BYTES]
            .copy_from_slice(&(info_ptr as u64).to_le_bytes());
        if !self.cfg.opts.inline_ras && !checked && !sets_mxcsr && mxcsr_masks == MXCSR_ALL_MASKED {
            self.patch_direct_ras(k, block, entry, place.cold, c);
        }
        // SAFETY: `block..block+len` and the cold part were just allocated in
        // the active arena; nothing executes them before they are published below.
        unsafe {
            self.write_region(block, pro.bytes(), &c.code, hot, place.cold);
            self.host.flush_icache(block as *const u8, len);
            if c.code.len() > hot {
                self.host
                    .flush_icache(place.cold as *const u8, c.code.len() - hot);
            }
        }
        self.note_bytes(len, c.code.len() - hot);
        g.epoch_hot_bytes = g.epoch_hot_bytes.saturating_add(len as u64);
        if !c.extra_spans.is_empty() {
            self.stats.superblocks.fetch_add(1, Ordering::Relaxed);
        }
        if c.has_ebp_guard {
            self.stats.ebp_guarded.fetch_add(1, Ordering::Relaxed);
        }
        if c.has_ebp_sp_relaxed {
            self.stats.ebp_sp_relaxed.fetch_add(1, Ordering::Relaxed);
        }
        let slot = g.arenas[k].metas.len() as u32;
        g.arenas[k].metas.push(Meta::new(
            info_ptr,
            sites_start,
            sites_len,
            ic_start,
            ic_len,
        ));
        g.insert_by_guest(slot, rip, c.guest_len, c.extra_spans.as_slice());
        if self.cfg.smc {
            let ps = self.host.page_size() as u64;
            let mask = !(ps - 1);
            let mut pg = self.pages.lock_with(|| {});
            let mut mark_span = |lo: u64, hi: u64| {
                let mut p = lo & mask;
                while p < hi {
                    if let Some(rec) = pg.get_mut(&p) {
                        rec.code_lines |= page_bucket_mask(p, ps, lo, hi);
                    }
                    p = p.saturating_add(ps);
                }
            };
            mark_span(rip, rip.saturating_add(c.guest_len.max(1)));
            for &(epc, elen) in c.extra_spans.as_slice() {
                mark_span(epc, epc.saturating_add(u64::from(elen).max(1)));
            }
            // Cold dead-flag lookahead bytes are dependencies too: a patch
            // store there must not take the zero-invalidation path.
            for &(t, _) in &c.flag_dep_targets {
                let page_end = (t & !0xfff).saturating_add(0x1000);
                mark_span(
                    t,
                    t.saturating_add(COLD_FLAG_LOOKAHEAD as u64).min(page_end),
                );
            }
        }
        if used_ro_hint {
            if !c.ro_ranges.is_empty() {
                let ps = self.host.page_size() as u64;
                let mask = !(ps - 1);
                for r in &c.ro_ranges {
                    let mut p = r.start & mask;
                    while p < r.end {
                        g.ro_deps_by_page.entry(p).or_default().push(slot);
                        p = p.saturating_add(ps);
                    }
                }
            } else {
                g.ro_blocks_legacy.push(slot);
            }
        }
        if !c.flag_dep_targets.is_empty() {
            for &(dep_rip, _) in &c.flag_dep_targets {
                g.flag_deps_by_target.entry(dep_rip).or_default().push(slot);
            }
        }
        let ix = &self.index.arenas[k];
        let n = ix.len.load(Ordering::Relaxed);
        debug_assert_eq!(n, slot as usize);
        ix.store(n, block, info_ptr);
        ix.publish(n + 1);
        if mxcsr_masks == MXCSR_ALL_MASKED {
            // SAFETY: `info_ptr` was just allocated in the active arena's slab.
            let tagged = l2_tagged(entry, unsafe { &*info_ptr });
            if !self.l2().insert(rip, tagged) {
                let bigger = Box::into_raw(Box::new(self.l2().grown()));
                // SAFETY: fresh table we own.
                unsafe { (*bigger).insert(rip, tagged) };
                let old = self.shared.l2.swap(bigger, Ordering::AcqRel);
                g.limbo_l2.push(old);
                self.has_limbo_l2.store(true, Ordering::Release);
                self.stats.l2_grows.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            g.unmasked.insert((rip, mxcsr_masks), entry);
        }
        self.stats.compiles.fetch_add(1, Ordering::Relaxed);
        Some(entry)
    }

    /// Write a region's prologue, hot code `code[..hot]` (after the prologue)
    /// and cold code `code[hot..]` (at `cold`).
    ///
    /// # Safety
    /// The block and cold ranges are freshly allocated and not yet published.
    unsafe fn write_region(&self, block: u64, pro: &[u8], code: &[u8], hot: usize, cold: u64) {
        let entry = block + pro.len() as u64;
        // SAFETY: the caller's contract.
        unsafe {
            self.host.write_code(block as *const u8, pro);
            self.host.write_code(entry as *const u8, &code[..hot]);
            if code.len() > hot {
                self.host.write_code(cold as *const u8, &code[hot..]);
            }
        }
    }

    /// Count a published region's hot (`hot`: header, prologue, hot code) and
    /// `cold` bytes.
    fn note_bytes(&self, hot: usize, cold: usize) {
        self.stats
            .hot_bytes
            .fetch_add(hot as u64, Ordering::Relaxed);
        self.stats
            .cold_bytes
            .fetch_add(cold as u64, Ordering::Relaxed);
    }

    // ---- links (§3.3) ----

    fn min_isb_seq(&self) -> u64 {
        let mut m = u64::MAX;
        // SAFETY: registered states stay valid until a flush after detach.
        self.each_thread(|p| unsafe {
            if word(p, W_IN_SIM).load(Ordering::Acquire) != 0 {
                m = m.min(word(p, W_ISB_SEQ).load(Ordering::Acquire));
            }
        });
        m
    }

    fn link(&self, st: *mut CpuState, site: u64, entry: u64) {
        let mut g = self.lock_code(Some(st));
        // SAFETY: the calling thread's state. Epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, site) else {
            return;
        };
        let k = g.active;
        let src = &g.arenas[k].metas[src_slot];
        let src_info = src.info();
        let src_sets_mxcsr = src_info.sets_mxcsr();
        let can_link = (!src_info.checked() || src_info.check_entry().is_some())
            && src_info.mxcsr_masks == MXCSR_ALL_MASKED;
        let Some(off) = src_info
            .offset_of(site, 4)
            .filter(|_| !src.is_dead() && can_link)
        else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let src_guest = src_info.guest;
        let src_has_call = src_info.has_call();
        let src_uses_fp = src_info.uses_fp();
        let src_pure_x87 = src_info.pure_x87();
        let Some(orig) = g.arenas[k].sites_pool[src.sites_range()]
            .iter()
            .find(|s| s.off == off)
            .map(|s| s.orig)
        else {
            return;
        };
        let is_call_cont = (orig & 0xfc00_0000) == 0x1400_0000
            && site >= src_info.entry + 4
            && src_info.offset_of(site - 4, 4).is_some()
            && {
                // SAFETY: `site - 4` is the instruction preceding this exit site inside `src`.
                let prev = unsafe { *((site - 4) as *const u32) };
                (prev & 0xfc00_0000) == 0x9400_0000 || prev == 0xd63f_03c0
            };
        let Some(dst_slot) = self.active_slot_entry(&g, entry) else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let dst = &g.arenas[k].metas[dst_slot];
        let dst_info = dst.info();
        let Some(dst_l1) = dst_info
            .l1_host()
            .filter(|_| !dst.is_dead() && dst_info.mxcsr_masks == MXCSR_ALL_MASKED)
        else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let (dst_seq, dst_reused) = dst_info.pub_seq_reused();
        if dst_reused && self.request_isb_if_behind(st, dst_seq) {
            return;
        }
        // A Checked region is entered only through its inline check: forward
        // direct links (`dst_guest > src_guest`) take `check_fwd_entry` (no
        // `CHK_COUNT`/`W_POLL`/`W_XPWL`, full byte check -> `fp_entry`), while
        // backward links (`dst_guest <= src_guest`) take `check_poll_entry` so
        // every cycle still polls and bounds `CHK_COUNT` (DE-CF-2 / DE-RT-3).
        let target = if dst_info.checked() {
            if dst_info.guest > src_guest {
                dst_info.check_fwd_entry().unwrap_or(dst_l1)
            } else {
                dst_l1
            }
        } else if dst_info.guest > src_guest {
            if dst_info.uses_fp()
                && (src_has_call
                    || is_call_cont
                    || !src_uses_fp
                    || src_pure_x87 != dst_info.pure_x87())
            {
                dst_info.fp_entry()
            } else {
                entry
            }
        } else if (orig & 0xfc00_0000) == 0x9400_0000 && dst_info.skip_l1_poll() {
            // Backward `CallDirect` (`bl`) into an acyclic `skip_l1_poll` leaf:
            // every exit of `dst` is `Ret` (polls `W_POLL`), `Trap`, or a
            // strictly backward `Direct` (links to `poll_entry`), so skipping
            // `poll_entry` here cannot form an unpolled cycle. Backward
            // `ExitKind::Direct` (`b`/`b.cc`/`cbz`) never takes this path.
            dst_info.fp_entry()
        } else {
            dst_info.poll_entry()
        };
        let dst_guest = dst_info.guest;
        let word = if src_sets_mxcsr {
            let Some((veneer, v_seq, v_reused)) =
                self.alloc_mxcsr_veneer(&mut g, site, target, dst_guest)
            else {
                return;
            };
            if v_reused && self.request_isb_if_behind(st, v_seq) {
                return;
            }
            let Some(w) = glue::branch_like(orig, site, veneer) else {
                return;
            };
            w
        } else if let Some(w) = glue::branch_like(orig, site, target) {
            w
        } else if let Some((veneer, v_seq, v_reused)) =
            self.alloc_branch_veneer(&mut g, site, target)
        {
            if v_reused && self.request_isb_if_behind(st, v_seq) {
                return;
            }
            let Some(w) = glue::branch_like(orig, site, veneer) else {
                return;
            };
            w
        } else {
            return;
        };
        // SAFETY: `site` is a patchable `b` or `bl` inside a live region of
        // this epoch; B→B and BL→BL are CMODX-safe single-word patches.
        // Skip duplicate patch + icache flush + incoming entry if another thread
        // already linked this exact site to the same target.
        unsafe {
            if *(site as *const u32) == word {
                return;
            }
            self.host.write_code(site as *const u8, &word.to_le_bytes());
            self.host.flush_icache(site as *const u8, 4);
        }
        g.arenas[k].push_incoming(dst_slot, Incoming::direct(src_slot as u32, off, orig));
        self.stats.links.fetch_add(1, Ordering::Relaxed);
    }

    /// Lock-free runtime patching of a monomorphic indirect-branch [`IcSite`]:
    /// patches `b target_entry` at `branch`, flushes I-cache, fences `Release`,
    /// then publishes `rip` into the 8-byte aligned literal (`AtomicU64::Release`).
    fn patch_ic(&self, st: *mut CpuState, branch: u64, rip: u64, entry: u64) {
        let mut g = self.lock_code(Some(st));
        // SAFETY: the calling thread's state. Epochs change only under CodeLock.
        if unsafe { (*st).rt[W_ENTERED_EPOCH] } != self.epoch() {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(src_slot) = self.active_slot_at(&g, branch) else {
            return;
        };
        let k = g.active;
        let src = &g.arenas[k].metas[src_slot];
        let src_info = src.info();
        let Some(off) = src_info.offset_of(branch, 4).filter(|_| {
            !(src.is_dead()
                || src_info.checked()
                || src_info.sets_mxcsr()
                || src_info.mxcsr_masks != MXCSR_ALL_MASKED)
        }) else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let src_guest = src_info.guest;
        let src_has_call = src_info.has_call();
        let src_uses_fp = src_info.uses_fp();
        let src_pure_x87 = src_info.pure_x87();
        let ic_range = src.ic_range();
        let Some((ic_idx, lit_off, lit_addr, orig_branch, patched_rip, repatch_seq)) = g.arenas[k]
            .ic_pool[ic_range.clone()]
        .iter()
        .enumerate()
        .find(|(_, s)| s.branch_off == off)
        .map(|(i, s)| {
            (
                ic_range.start + i,
                s.lit_off,
                src_info.addr_of(s.lit_off),
                s.orig_branch,
                s.patched_rip,
                s.repatch_isb_seq,
            )
        }) else {
            return;
        };
        if patched_rip != 0 {
            self.handle_ic_state1_miss(&mut g, k, src_slot, ic_idx, rip);
            return;
        }
        let Some(dst_slot) = self.active_slot_entry(&g, entry) else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let dst = &g.arenas[k].metas[dst_slot];
        let dst_info = dst.info();
        let Some(dst_l1) = dst_info
            .l1_host()
            .filter(|_| !dst.is_dead() && dst_info.mxcsr_masks == MXCSR_ALL_MASKED)
        else {
            self.stats.links_refused.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let (dst_seq, dst_reused) = dst_info.pub_seq_reused();
        let need_isb = repatch_seq.max(if dst_reused { dst_seq } else { 0 });
        if self.request_isb_if_behind(st, need_isb) {
            return;
        }
        // A Checked region is entered only through its inline check.
        let target = if dst_info.checked() {
            dst_l1
        } else if dst_info.guest > src_guest || dst_info.skip_l1_poll() {
            if dst_info.uses_fp()
                && (src_has_call || !src_uses_fp || src_pure_x87 != dst_info.pure_x87())
            {
                dst_info.fp_entry()
            } else {
                entry
            }
        } else {
            dst_info.poll_entry()
        };
        let b_word = if let Some(w) = glue::branch_like(orig_branch, branch, target) {
            w
        } else if let Some((veneer, v_seq, v_reused)) =
            self.alloc_branch_veneer(&mut g, branch, target)
        {
            if v_reused && self.request_isb_if_behind(st, v_seq) {
                return;
            }
            let Some(w) = glue::branch_like(orig_branch, branch, veneer) else {
                // Out of ±128 MiB range: permanently bypass to fast L1/L2.
                // SAFETY: 8-byte aligned literal in a live region of this epoch.
                unsafe {
                    self.host
                        .write_code(lit_addr as *const u8, &IC_DISABLED.to_le_bytes());
                    fence(Ordering::Release);
                }
                let src_info = g.arenas[k].metas[src_slot].info;
                // SAFETY: `src_info` lives in the active arena's slab while `g` is held.
                let src_info = unsafe { &*src_info };
                let slot = &mut g.arenas[k].ic_pool[ic_idx];
                slot.patched_rip = IC_DISABLED;
                slot.patched_dst_slot = u32::MAX;
                self.bypass_ic_slot(src_info, slot);
                return;
            };
            w
        } else {
            // Out of ±128 MiB range: permanently bypass to fast L1/L2.
            // SAFETY: 8-byte aligned literal in a live region of this epoch.
            unsafe {
                self.host
                    .write_code(lit_addr as *const u8, &IC_DISABLED.to_le_bytes());
                fence(Ordering::Release);
            }
            let src_info = g.arenas[k].metas[src_slot].info;
            // SAFETY: `src_info` lives in the active arena's slab while `g` is held.
            let src_info = unsafe { &*src_info };
            let slot = &mut g.arenas[k].ic_pool[ic_idx];
            slot.patched_rip = IC_DISABLED;
            slot.patched_dst_slot = u32::MAX;
            self.bypass_ic_slot(src_info, slot);
            return;
        };
        // Lock-free IC publish order:
        // 1. Patch `b target` at `branch` + flush I-cache.
        // 2. Release fence, then publish `rip` (8-byte Release store) into `lit_addr`.
        // Keep `.Lmiss = b .Lslow` and `.Lslow+4 = b ic_miss_stub` (0 overhead for
        // monomorphic sites; enables delay-load recovery & polymorphic self-bypass).
        // SAFETY: `branch` and 8-byte aligned `lit_addr` lie inside live region `src_slot`.
        unsafe {
            self.host
                .write_code(branch as *const u8, &b_word.to_le_bytes());
            self.host.flush_icache(branch as *const u8, 4);
            fence(Ordering::Release);
            self.host
                .write_code(lit_addr as *const u8, &rip.to_le_bytes());
        }
        let slot = &mut g.arenas[k].ic_pool[ic_idx];
        slot.patched_rip = rip;
        slot.patched_dst_slot = dst_slot as u32;
        slot.last_miss_rip = 0;
        slot.poly_misses = 0;
        slot.same_miss_streak = 0;
        g.arenas[k].push_incoming(
            dst_slot,
            Incoming::ic(src_slot as u32, off, orig_branch, lit_off),
        );
        self.stats.ic_patched.fetch_add(1, Ordering::Relaxed);
    }

    // ---- SMC page tracker (§4) ----

    fn page_of(&self, addr: u64) -> (u64, u64) {
        let ps = self.host.page_size() as u64;
        (addr & !(ps - 1), ps)
    }

    /// Read `dst` directly under `PageLock` when every page covering
    /// `[addr, addr + dst.len())` is Checked with no protect in flight (§4.1).
    /// Also returns `true` in the second element once the covered Checked
    /// page(s) have run quietly past `CHECKED_COOLDOWN_NS` and should demote
    /// back to `Protected` for full-speed linking/L1/RAS. Each call counts
    /// `weight` hits toward the next cooldown check.
    fn read_checked_pages(&self, addr: u64, dst: &mut [u8], weight: u32) -> (bool, bool) {
        if dst.is_empty() {
            return (true, false);
        }
        let Some(end) = addr.checked_add(dst.len() as u64) else {
            return (false, false);
        };
        let (first, ps) = self.page_of(addr);
        let mut g = self.pages.lock_with(|| {});
        let mut p = first;
        let mut check_cool = false;
        while p < end {
            let Some(r) = g.get_mut(&p) else {
                return (false, false);
            };
            if !r.checked || r.protect_pending != 0 {
                return (false, false);
            }
            r.checked_hits = r.checked_hits.saturating_add(weight);
            if r.checked_hits >= CHECKED_DEMOTE_HITS {
                r.checked_hits = 0;
                check_cool = true;
            }
            p += ps;
        }
        // SAFETY: `PageLock` is held and every page in `[addr, end)` is Checked
        // (committed, executable, non-guard) with no pending protect/free.
        let ok = unsafe { self.host.read_checked(addr, dst) };
        if !check_cool {
            return (ok, false);
        }
        let now = self.host.now_ns();
        let mut ready = true;
        let mut q = first;
        while q < end {
            if !g.get(&q).is_some_and(|r| {
                r.checked
                    && r.protect_pending == 0
                    && now >= r.xproc_write_until
                    && now.saturating_sub(r.checked_last_change_ns) >= r.cooldown_ns()
            }) {
                ready = false;
                break;
            }
            q += ps;
        }
        (ok, ready)
    }

    /// Record a byte change observed on Checked page(s) covering `[lo, hi)` so
    /// actively-mutated SMC pages stay Checked until mutations stop.
    fn note_checked_change(&self, lo: u64, hi: u64) {
        let (first, ps) = self.page_of(lo);
        let now = self.host.now_ns();
        let mut g = self.pages.lock_with(|| {});
        let mut p = first;
        while p < hi {
            if let Some(rec) = g.get_mut(&p) {
                rec.checked_last_change_ns = now;
                rec.checked_hits = 0;
            }
            p += ps;
        }
    }

    /// Compute the hardware CRC-32C of one guest page in 256-byte stack chunks
    /// (zero `__chkstk`). Returns `None` if the host does not support
    /// `read_checked` (e.g. synthetic clock hosts) or the read fails.
    fn hash_checked_page(&self, p: u64, ps: u64) -> Option<u32> {
        let mut crc = !0u32;
        let mut chunk = [0u8; 256];
        let mut off = 0u64;
        while off < ps {
            let n = (ps - off).min(chunk.len() as u64) as usize;
            // SAFETY: caller holds `PageLock` and verified `p` is committed,
            // readable, and has no protect/free in flight.
            if !unsafe { self.host.read_checked(p + off, &mut chunk[..n]) } {
                return None;
            }
            crc = crate::crc32c::update(crc, &chunk[..n]);
            off += n as u64;
        }
        Some(!crc)
    }

    /// Live count of pages currently in Checked (T2) state.
    pub fn active_checked_pages(&self) -> usize {
        self.active_checked.load(Ordering::Relaxed)
    }

    fn set_page_checked(&self, p: u64, rec: &mut PageRec, now: u64) {
        if !rec.checked {
            self.cold.checked_set.lock_with(|| {}).insert(p);
            let prev = self.active_checked.fetch_add(1, Ordering::Relaxed);
            if prev == 0 {
                // Seed sweep timestamp so the first sweep fires after one cooldown.
                let _ = self.checked_sweep_ns.fetch_max(now, Ordering::Relaxed);
            }
        }
        rec.promote(now);
    }

    fn clear_page_checked(&self, p: u64, rec: &mut PageRec) {
        if rec.checked {
            rec.checked = false;
            self.cold.checked_set.lock_with(|| {}).remove(&p);
            // Store quiet timestamp BEFORE `active_checked` drops to 0 (both
            // Release) so readers observing `active_checked == 0` (Acquire)
            // never miss the quiet window.
            self.checked_zero_since
                .store(self.host.now_ns(), Ordering::Release);
            self.active_checked.fetch_sub(1, Ordering::Release);
        }
    }

    /// Bounded 2-stage post-warmup dead-code compaction flush (`MAX_COMPACTIONS = 2`):
    /// - Stage 1 (`done == 0`): `>= compact_min_hot_bytes` (`24 MiB`), `>= 50%` dead,
    ///   `>= 50%` unlinks, `active_checked == 0`, and `>= 2s` quiet after Checked cleared.
    /// - Stage 2 (`done == 1`): `>= 2 * compact_min_hot_bytes` (`48 MiB`), `>= 50%` dead,
    ///   `>= 50%` unlinks, `active_checked == 0`, `>= 30s` cooldown since Stage 1,
    ///   `>= 2s` quiet after Checked cleared, and `>= 3s` quiet since `last_unlink_ns`.
    fn maybe_compact_arena(&self, st: Option<*mut CpuState>) -> bool {
        let done = self.compactions_done.load(Ordering::Acquire);
        if done >= MAX_COMPACTIONS
            || !self.compact_pending.load(Ordering::Relaxed)
            || self.cfg.arenas < 2
            || self.active_checked.load(Ordering::Acquire) != 0
        {
            return false;
        }
        let now = self.host.now_ns();
        let cz = self.checked_zero_since.load(Ordering::Acquire);
        if cz != 0 && now.saturating_sub(cz) < COMPACT_QUIET_AFTER_CHECKED_NS {
            return false;
        }
        if done >= 1 {
            let last_c = self.last_compact_ns.load(Ordering::Acquire);
            if last_c == 0 || now.saturating_sub(last_c) < COMPACT_STAGE2_COOLDOWN_NS {
                return false;
            }
            let last_u = self.last_unlink_ns.load(Ordering::Relaxed);
            if last_u != 0 && now.saturating_sub(last_u) < COMPACT_STAGE2_QUIET_UNLINK_NS {
                return false;
            }
        }
        let min_hot = if done == 0 {
            self.compact_min_hot_bytes
        } else {
            self.compact_min_hot_bytes.saturating_mul(2)
        };
        let seen = {
            let g = self.lock_code(st);
            let total_regions = g.arenas[g.active].metas.len() as u64;
            let ready = g.epoch_hot_bytes >= min_hot
                && g.epoch_dead_hot_bytes.saturating_mul(2) >= g.epoch_hot_bytes
                && g.epoch_unlinks.saturating_mul(2) >= total_regions;
            if !ready {
                self.compact_pending.store(false, Ordering::Release);
                return false;
            }
            self.epoch()
        };
        if self
            .compactions_done
            .compare_exchange(done, done + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.last_compact_ns.store(now.max(1), Ordering::Release);
        self.flush_st(st, seen);
        self.stats.compactions.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Check cooldown and whole-page CRC-32C for one Checked `PageRec` under
    /// `PageLock`, demoting it back to Untracked when quiet. Returns `true`
    /// iff `rec` was demoted.
    fn try_demote_page_rec(&self, p: u64, ps: u64, now: u64, rec: &mut PageRec) -> bool {
        if !rec.checked
            || rec.busy
            || rec.protect_pending != 0
            || now < rec.xproc_write_until
            || now.saturating_sub(rec.checked_last_change_ns) < rec.cooldown_ns()
        {
            return false;
        }
        let cur_crc = self.hash_checked_page(p, ps);
        if let (Some(cur), Some(prev)) = (cur_crc, rec.checked_page_crc)
            && cur != prev
        {
            rec.checked_page_crc = Some(cur);
            rec.checked_last_change_ns = now;
            rec.checked_hits = 0;
            return false;
        }
        self.clear_page_checked(p, rec);
        rec.known_rx = false;
        rec.checked_page_crc = None;
        rec.fault_count = 0;
        rec.recompiles_heat = 0;
        rec.checked_hits = 0;
        rec.demotions = rec.demotions.saturating_add(1);
        rec.checked_last_change_ns = now;
        rec.generation += 1;
        self.stats.checked_demotes.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Demote quiet Checked page(s) covering `[lo, hi)` back to Untracked and
    /// unlink their Checked regions so the next compile re-protects them and
    /// restores direct links, L1, and RAS (e.g. CoreCLR/Mono JIT code pages
    /// after code emission finishes). Pages whose co-located data bytes are
    /// still mutating (detected via whole-page CRC-32C) stay Checked instead
    /// of thrashing promote <-> demote.
    fn demote_checked(&self, st: *mut CpuState, lo: u64, hi: u64) {
        let (first, ps) = self.page_of(lo);
        let now = self.host.now_ns();
        let mut demoted = [0u64; 2];
        let mut len = 0usize;
        {
            let mut g = self.pages.lock_with(|| {});
            let mut p = first;
            while p < hi {
                if let Some(rec) = g.get_mut(&p)
                    && self.try_demote_page_rec(p, ps, now, rec)
                    && len < demoted.len()
                {
                    demoted[len] = p;
                    len += 1;
                }
                p += ps;
            }
        }
        if len > 0 {
            self.invalidate_pages_batch(Some(st), &demoted[..len], ps);
        }
    }

    /// Periodic hitch-free sweep of quiet Checked pages: prevents hundreds of
    /// post-warmup .NET/JVM JIT pages from staying Checked indefinitely while
    /// executing via inline `checked_stub` (where a single `chk_count` lottery
    /// only visits one page per 16,384 backward/L1 entries and never visits
    /// forward-linked pages). Runs in O(active_checked) via `cold.checked_set`,
    /// caps CRC work and demotions per tick, and unlinks all demoted pages in
    /// one batched `CodeLock` + `SeqCst` fence (`unlink_batch`).
    fn maybe_sweep_checked_pages(&self, st: *mut CpuState) -> usize {
        if self.active_checked.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        let now = self.host.now_ns();
        let prev = self.checked_sweep_ns.load(Ordering::Relaxed);
        if now.saturating_sub(prev) < CHECKED_SWEEP_INTERVAL_NS {
            return 0;
        }
        if self
            .checked_sweep_ns
            .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return 0;
        }
        let ps = self.host.page_size() as u64;
        let cursor = self.checked_sweep_cursor.load(Ordering::Relaxed);
        let mut cands = [0u64; CHECKED_SWEEP_MAX_HASH];
        let mut cand_len = 0usize;
        let mut next_cursor: Option<u64> = None;
        {
            let cs = self.cold.checked_set.lock_with(|| {});
            for &p in cs.range(cursor..) {
                if cand_len >= cands.len() {
                    next_cursor = Some(p);
                    break;
                }
                cands[cand_len] = p;
                cand_len += 1;
            }
            if next_cursor.is_none() && cursor != 0 {
                for &p in cs.range(..cursor) {
                    if cand_len >= cands.len() {
                        next_cursor = Some(p);
                        break;
                    }
                    cands[cand_len] = p;
                    cand_len += 1;
                }
            }
        }
        if cand_len == 0 {
            self.checked_sweep_cursor.store(0, Ordering::Relaxed);
            return 0;
        }
        let mut demoted = [0u64; CHECKED_SWEEP_MAX_DEMOTE];
        let mut demoted_len = 0usize;
        {
            let mut g = self.pages.lock_with(|| {});
            for &p in &cands[..cand_len] {
                if demoted_len >= CHECKED_SWEEP_MAX_DEMOTE {
                    next_cursor = Some(p);
                    break;
                }
                if let Some(rec) = g.get_mut(&p)
                    && self.try_demote_page_rec(p, ps, now, rec)
                {
                    demoted[demoted_len] = p;
                    demoted_len += 1;
                }
            }
        }
        self.checked_sweep_cursor
            .store(next_cursor.unwrap_or(0), Ordering::Relaxed);
        if next_cursor.is_some() && demoted_len > 0 {
            // More ready Checked pages remain and this slice made demotion
            // progress: continue draining after `CHECKED_SWEEP_CONT_NS`. When
            // `> CHECKED_SWEEP_MAX_HASH` pages are actively mutating
            // (`demoted_len == 0`), back off to `CHECKED_SWEEP_INTERVAL_NS`.
            let resume_ts = now.saturating_sub(CHECKED_SWEEP_INTERVAL_NS - CHECKED_SWEEP_CONT_NS);
            let _ = self.checked_sweep_ns.compare_exchange(
                now,
                resume_ts,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        if demoted_len > 0 {
            self.invalidate_pages_batch(Some(st), &demoted[..demoted_len], ps);
        }
        demoted_len
    }

    /// Compile step 0, under one `PageLock` before fetch #1: sample the state
    /// of the (at most 2) pages under `[rip, rip + buf.len())`, and read the
    /// bytes directly when they all lie on Checked page(s), avoiding a
    /// `VirtualQuery` syscall on hot SMC pages (`fetched`).
    fn prescan(&self, rip: u64, buf: &mut [u8]) -> PreScan {
        let mut s = PreScan {
            fetched: None,
            checked: false,
            held: [None; 2],
        };
        let end = rip.saturating_add(buf.len() as u64);
        let (first, ps) = self.page_of(rip);
        let g = self.pages.lock_with(|| {});
        let mut all_checked = true;
        let mut p = first;
        let mut i = 0usize;
        while p < end && i < s.held.len() {
            let rec = g.get(&p);
            let pp = self.is_protect_pending(p);
            all_checked &= !pp && rec.is_some_and(|r| r.checked && r.protect_pending == 0);
            if let Some(r) = rec {
                if i == 0 {
                    // `track_pages` will report Checked for this page unless it
                    // demotes or its cross-process hold ends first.
                    s.checked = !pp
                        && r.protect_pending == 0
                        && (r.checked
                            || (r.xproc_write_until != 0
                                && self.host.now_ns() < r.xproc_write_until));
                }
                // Armor holds the page read-only (or verified immutable RX):
                // from here on, every in-process write faults into
                // `on_write_fault` (or faults as an RX violation), and every
                // protect, commit, free, flush or drained cross-process entry
                // bumps `generation` and clears `known_rx`.
                if !pp
                    && (r.guest.is_some() || r.known_rx)
                    && !r.busy
                    && !r.checked
                    && r.protect_pending == 0
                    && r.xproc_write_until == 0
                {
                    s.held[i] = Some((p, r.generation));
                }
            }
            p += ps;
            i += 1;
        }
        if all_checked && p >= end {
            // SAFETY: as in `read_checked_pages`.
            s.fetched = unsafe { self.host.read_checked(rip, buf) }.then_some(buf.len());
        }
        s
    }

    /// True when fetch #2 can be skipped (§3.6): every Span 0 page under
    /// `[lo, hi)` was held at `pre` with the exact generation `track_spans`
    /// observed (never satisfied by `extra_held`), every extra span matches its
    /// exact capture in `extra_captured` with matching `extra_held` generation,
    /// and no extra-span capture overflowed `MAX_EXTRA_SPANS`.
    #[allow(clippy::too_many_arguments)]
    fn held_since_fetch_spans(
        pre: &PreScan,
        extra_captured: &[(u64, usize)],
        extra_held: &[Option<(u64, u64)>],
        extra_captured_len: usize,
        t: &TrackedPages,
        lo: u64,
        hi: u64,
        extra_spans: &[(u64, u16)],
        ps: u64,
    ) -> bool {
        if extra_spans.is_empty() {
            return Self::held_since_fetch(pre, t, lo, hi, ps);
        }
        if t.len == 0
            || hi <= lo
            || extra_captured_len > armor_core::ir::MAX_EXTRA_SPANS
            || extra_captured_len > extra_captured.len()
            || extra_captured_len > extra_held.len()
        {
            return false;
        }
        let mask = !(ps - 1);
        let first = lo & mask;
        let span0_pages = (hi.saturating_sub(1) & mask).saturating_sub(first) / ps + 1;
        if span0_pages as usize > pre.held.len() || t.len < span0_pages as usize {
            return false;
        }
        for i in 0..span0_pages as usize {
            let p = first + i as u64 * ps;
            let Some(&t_pg) = t.pages[..t.len].iter().find(|&&(tp, _)| tp == p) else {
                return false;
            };
            if pre.held[i] != Some(t_pg) {
                return false;
            }
        }
        for &(epc, elen) in extra_spans {
            let elen_u64 = u64::from(elen);
            if elen_u64 == 0 {
                return false;
            }
            let Some(eend) = epc.checked_add(elen_u64) else {
                return false;
            };
            let ep = epc & mask;
            if (eend - 1) & mask != ep {
                return false;
            }
            let Some(&t_pg) = t.pages[..t.len].iter().find(|&&(tp, _)| tp == ep) else {
                return false;
            };
            let mut found = false;
            for (idx, &(p, got)) in extra_captured[..extra_captured_len].iter().enumerate() {
                if p == epc && got >= elen as usize {
                    if extra_held[idx] != Some(t_pg) {
                        return false;
                    }
                    found = true;
                }
            }
            if !found {
                return false;
            }
        }
        true
    }

    /// True when fetch #2 can be skipped (§3.6): every page under `[lo, hi)`
    /// was already held read-only by Armor at `pre` (before fetch #1) and
    /// `track_pages` saw the same generation, so no write, protect, free,
    /// flush or drained cross-process entry touched it since fetch #1.
    fn held_since_fetch(pre: &PreScan, t: &TrackedPages, lo: u64, hi: u64, ps: u64) -> bool {
        let first = lo & !(ps - 1);
        let pages = (hi.saturating_sub(1) & !(ps - 1)).saturating_sub(first) / ps + 1;
        pages as usize <= pre.held.len()
            && t.len == pages as usize
            && (0..t.len)
                .all(|i| pre.held[i] == Some(t.pages[i]) && t.pages[i].0 == first + i as u64 * ps)
    }

    /// Compile step 1 (§3.6, §4.1): hold the guest-writable pages of
    /// `[lo, hi)` read-only and return `(generations, count, any_checked)`.
    /// Pages in Checked (T2) state or under a cross-process write hold stay
    /// writable and return `any_checked = true`. Returns `None` when an
    /// in-process `VirtualProtect` (or another Armor protect) is in flight on
    /// a source page.
    ///
    /// No syscall runs under `PageLock` (it sits under `CodeLock` holders'
    /// `pages_unchanged` and every Checked dispatch):
    ///
    /// 1. `PageLock`: note each non-Checked page's generation.
    /// 2. Unlocked: `query` them.
    /// 3. `PageLock`: if any generation moved, the answers may be stale:
    ///    start over (a few times, then `None`). Else decide as before; a
    ///    writable page to hold read-only gets `guest` and `busy` (the claim).
    /// 4. Unlocked: `protect` the claimed pages read-only.
    /// 5. `PageLock`: drop the claims (and `guest` where `protect` failed).
    ///
    /// Every path that takes or replaces `guest` (write faults, protect,
    /// free, remote changes) waits for `busy` to clear, so a claim's
    /// read-only protect can never land after the guest's own protection
    /// was restored. Generations bump exactly as before.
    #[cfg(test)]
    fn track_pages(&self, st: *mut CpuState, lo: u64, hi: u64) -> Option<TrackedPages> {
        self.track_spans(st, &[(lo, hi)])
    }

    fn track_spans(&self, st: *mut CpuState, spans: &[(u64, u64)]) -> Option<TrackedPages> {
        const ATTEMPTS: u32 = 4;
        const MAX_TRACKED: usize = 6;
        let ps = self.host.page_size() as u64;
        let mask = !(ps - 1);
        let mut unique = [0u64; MAX_TRACKED];
        let mut ulen = 0usize;
        for &(lo, hi) in spans {
            let mut p = lo & mask;
            while p < hi {
                if !unique[..ulen].contains(&p) {
                    if ulen >= MAX_TRACKED {
                        return None;
                    }
                    unique[ulen] = p;
                    ulen += 1;
                }
                p = p.saturating_add(ps);
            }
        }
        let now = self.host.now_ns();
        for _ in 0..ATTEMPTS {
            let mut ask = [(0u64, None::<u64>); MAX_TRACKED];
            let mut ask_len = 0usize;
            let mut snap = [(0u64, 0u64); MAX_TRACKED];
            let mut snap_len = 0usize;
            let mut any_checked = false;
            let mut all_immutable = true;
            // Dekker pair with `page_mut_seq.fetch_add(SeqCst) -> bloom_may_hit(SeqCst)`:
            // mark `page_bloom` BEFORE sampling `mut_seq0` so no concurrent
            // protect/commit/release can observe an unset bloom bit and skip
            // `PageLock` while we pass the `mut_seq0` check with stale `query` info.
            for &p in &unique[..ulen] {
                Self::bloom_mark(&self.page_bloom, p, p.saturating_add(ps));
            }
            let mut_seq0 = self.page_mut_seq.load(Ordering::SeqCst);
            {
                let g = self.pages.lock_with(|| {});
                for &p in &unique[..ulen] {
                    if self.is_protect_pending(p) {
                        return None;
                    }
                    let rec = g.get(&p);
                    if let Some(rec) = rec
                        && rec.checked
                        && rec.protect_pending == 0
                    {
                        any_checked = true;
                        all_immutable = false;
                        snap[snap_len] = (p, rec.generation);
                        snap_len += 1;
                    } else if let Some(rec) = rec
                        && rec.guest.is_some()
                        && !rec.busy
                        && !rec.checked
                        && rec.protect_pending == 0
                        && rec.xproc_write_until == 0
                    {
                        // Already held read-only by Armor: skip `host.query`
                        // and Step 3's second `PageLock`.
                        all_immutable = false;
                        snap[snap_len] = (p, rec.generation);
                        snap_len += 1;
                    } else if let Some(rec) = rec
                        && rec.known_rx
                        && rec.guest.is_none()
                        && !rec.busy
                        && !rec.checked
                        && rec.protect_pending == 0
                        && now >= rec.xproc_write_until
                    {
                        // Verified committed `Prot::ReadExec` with no protect,
                        // commit, release, drop, or write fault since: skip
                        // `host.query` and Step 3's second `PageLock`.
                        snap[snap_len] = (p, rec.generation);
                        snap_len += 1;
                    } else {
                        if rec.is_some_and(|r| r.busy || r.protect_pending != 0) {
                            return None;
                        }
                        ask[ask_len] = (p, rec.map(|r| r.generation));
                        ask_len += 1;
                    }
                }
            }
            if ask_len == 0 {
                return Some(TrackedPages {
                    pages: snap,
                    len: snap_len,
                    checked: any_checked,
                    immutable: all_immutable,
                });
            }
            // Step 2.
            let mut info = [None::<MemInfo>; MAX_TRACKED];
            for (i, &(p, _)) in ask[..ask_len].iter().enumerate() {
                info[i] = self.host.query(p);
            }
            // Step 3.
            let mut arm = [(0u64, Prot::None); MAX_TRACKED];
            let mut arm_len = 0usize;
            let mut dirty = [0u64; MAX_TRACKED];
            let mut dirty_len = 0usize;
            let mut bail = false;
            {
                let mut g = self.pages.lock_with(|| {});
                let untracked_raced = ask[..ask_len].iter().any(|&(_, g0)| g0.is_none())
                    && self.page_mut_seq.load(Ordering::SeqCst) != mut_seq0;
                if untracked_raced
                    || ask[..ask_len]
                        .iter()
                        .any(|&(p, gen0)| g.get(&p).map(|r| r.generation) != gen0)
                {
                    drop(g);
                    self.host.yield_now();
                    continue;
                }
                for (i, &(p, _)) in ask[..ask_len].iter().enumerate() {
                    let Some(info) = info[i] else {
                        all_immutable = false;
                        continue;
                    };
                    let rec = g.entry(p).or_insert_with(|| {
                        Self::bloom_mark(&self.page_bloom, p, p.saturating_add(ps));
                        PageRec {
                            generation: self.page_gen_seed.fetch_add(1, Ordering::Relaxed),
                            ..PageRec::default()
                        }
                    });
                    if rec.busy || rec.protect_pending != 0 || self.is_protect_pending(p) {
                        bail = true;
                        break;
                    }
                    if rec.checked {
                        any_checked = true;
                        all_immutable = false;
                        rec.known_rx = false;
                    } else if writable(info.prot) {
                        all_immutable = false;
                        rec.known_rx = false;
                        if rec.guest.take().is_some() {
                            rec.generation += 1;
                            if dirty_len < dirty.len() {
                                dirty[dirty_len] = p;
                                dirty_len += 1;
                            }
                        }
                        if now >= rec.xproc_write_until {
                            let ro = if info.prot == Prot::ReadWrite {
                                Prot::Read
                            } else {
                                Prot::ReadExec
                            };
                            rec.guest = Some(info.prot);
                            rec.busy = true;
                            arm[arm_len] = (p, ro);
                            arm_len += 1;
                        } else {
                            any_checked = true;
                        }
                    } else if rec.guest.is_some()
                        || !info.committed
                        || info.prot != Prot::ReadExec
                        || now < rec.xproc_write_until
                    {
                        all_immutable = false;
                        rec.known_rx = false;
                    } else {
                        rec.known_rx = true;
                    }
                    if snap_len < snap.len() {
                        snap[snap_len] = (p, rec.generation);
                        snap_len += 1;
                    }
                }
                if bail {
                    for &(q, _) in &arm[..arm_len] {
                        if let Some(r) = g.get_mut(&q) {
                            r.busy = false;
                            r.guest = None;
                        }
                    }
                    arm_len = 0;
                }
            }
            // Step 4.
            let mut ok = [false; MAX_TRACKED];
            for (i, &(p, ro)) in arm[..arm_len].iter().enumerate() {
                ok[i] = self.host.protect(p, ps as usize, ro).is_ok();
            }
            // Step 5.
            if arm_len > 0 {
                let mut g = self.pages.lock_with(|| {});
                for (i, &(p, _)) in arm[..arm_len].iter().enumerate() {
                    if let Some(rec) = g.get_mut(&p) {
                        rec.busy = false;
                        if !ok[i] {
                            rec.guest = None;
                        }
                    }
                }
            }
            for &p in &dirty[..dirty_len] {
                self.invalidate_st(Some(st), p, p + ps);
            }
            return (!bail).then_some(TrackedPages {
                pages: snap,
                len: snap_len,
                checked: any_checked,
                immutable: all_immutable,
            });
        }
        None
    }

    /// `PageLock` once no page in `[lo, hi)` has an Armor protect in flight
    /// ([`PageRec::busy`]): the caller may then take or replace `guest`
    /// there. Spins, then yields to the claimant (its `protect` syscall).
    fn lock_pages_quiet(&self, lo: u64, hi: u64) -> crate::sync::Guard<'_, BTreeMap<u64, PageRec>> {
        let mut spins = 0u32;
        loop {
            let g = self.pages.lock_with(|| {});
            if !g.range(lo..hi).any(|(_, r)| r.busy) {
                return g;
            }
            drop(g);
            if spins < 64 {
                spins += 1;
                crate::sync::spin_pause();
            } else {
                self.host.yield_now();
            }
        }
    }

    /// Step 3's check, under CodeLock.
    fn pages_unchanged(&self, snap: &[(u64, u64)]) -> bool {
        let g = self.pages.lock_with(|| {});
        snap.iter().all(|(p, n)| {
            !self.is_protect_pending(*p)
                && g.get(p)
                    .is_some_and(|r| r.generation == *n && r.protect_pending == 0)
        })
    }

    /// A write faulted at `addr`, from any PC (§4.2). If Armor holds that
    /// page read-only, give the guest its protection back, mark the page
    /// changed and drop its translations; the caller then retries the write.
    /// False: the fault is not Armor's.
    ///
    /// Promotion to Checked: every fault scores 1 under `PageLock`. If the
    /// write then turns out (under `CodeLock`, after `PageLock` is dropped) to
    /// overwrite live translated code, a second short `PageLock` adds the rest
    /// of `CHECKED_OVERWRITE_WEIGHT` and promotes only if the page is exactly
    /// as this fault left it (same generation, still writable, no protect in
    /// flight), then drops any translation published in between.
    ///
    /// The restoring `protect` runs outside `PageLock` under a `busy` claim
    /// (see `Cache::track_pages`); the page's state changes (`guest` taken,
    /// generation, score) happen under the lock before it, as before.
    pub fn on_write_fault(&self, addr: u64) -> bool {
        let (p, ps) = self.page_of(addr);
        let now = self.host.now_ns();
        let (generation, prot) = loop {
            let mut g = self.lock_pages_quiet(p, p + ps);
            let Some(rec) = g.get_mut(&p) else {
                return false;
            };
            match rec.guest.take() {
                Some(prot) => {
                    rec.known_rx = false;
                    rec.generation += 1;
                    // Clean for `DEMOTION_DECAY_NS` since it demoted: forget the backoff.
                    if !rec.checked
                        && rec.demotions != 0
                        && now.saturating_sub(rec.checked_last_change_ns) >= DEMOTION_DECAY_NS
                    {
                        rec.demotions = 0;
                    }
                    if rec.score_fault(now, 1) && !rec.checked {
                        self.set_page_checked(p, rec, now);
                        rec.checked_page_crc = self.hash_checked_page(p, ps);
                        self.stats.checked_pages.fetch_add(1, Ordering::Relaxed);
                    }
                    rec.busy = true;
                    rec.patched_lines = 0;
                    rec.code_lines = 0;
                    rec.fresh_buckets = 0;
                    rec.fresh_count = 0;
                    break (rec.generation, prot);
                }
                // Another thread's fault (or a protect or free) got here first.
                None => {
                    drop(g);
                    if self.host.query(p).is_some_and(|i| writable(i.prot)) {
                        return true;
                    }
                    // Not writable: unless Armor held the page read-only again
                    // after the check above (retry), the fault is not Armor's.
                    let g = self.pages.lock_with(|| {});
                    if !g.get(&p).is_some_and(|r| r.guest.is_some() || r.busy) {
                        return false;
                    }
                }
            }
        };
        let _ = self.host.protect(p, ps as usize, prot);
        if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
            rec.busy = false;
        }
        self.stats.smc_faults.fetch_add(1, Ordering::Relaxed);
        if self.cfg.disk_cache {
            self.disk_invalidate(p, p + ps, |d| d.taint_writable_range(p, p + ps));
        }
        let (unlinked, overwrote) = self.invalidate_hit(None, p, p + ps, Some(addr));
        if overwrote {
            self.stats
                .smc_overwrite_faults
                .fetch_add(1, Ordering::Relaxed);
        }
        if (overwrote || unlinked >= HEAT_MIN_UNLINKED)
            && self.score_overwrite_or_heat(p, ps, generation, now, overwrote, unlinked)
        {
            // Promoted after a gap: drop anything compiled in between.
            self.invalidate_hit_ex(None, p, p + ps, None, false);
        }
        true
    }

    /// A store at host `pc` (translated code) faulted writing `addr` (§4.2a).
    /// If it is a supported guest GPR store ([`crate::patch::decode`]),
    /// single-copy atomic ([`crate::patch::fits`]), on one page Armor holds
    /// read-only (not Checked, no protect or cross-process hold in flight),
    /// and not into the writing region's own bytes, finish it here and keep
    /// the page protected:
    ///
    /// 1. `PageLock`: classify code-line overlap via `PageRec::code_lines` (O(1)
    ///    zero-invalidation path for co-located data writes; streaming JIT
    ///    bump-allocators touching >4 distinct fresh buckets or >16 writes in
    ///    10 ms escape to `on_write_fault`), raise `protect_pending`, and bump
    ///    `generation`.
    /// 2. If `[ea, end)` overlaps live translated code, drop only the regions
    ///    overlapping `[ea, end)` *before* the bytes change.
    /// 3. `PageLock` again, unless anything touched the page since 1
    ///    (generation): snapshot the page, make it writable, run the store as
    ///    host atomic(s), protect it read-only again, and compare. On a race,
    ///    diff `before` vs `after` by 64-byte chunks and invalidate only the
    ///    exact changed sub-ranges.
    ///
    /// # Safety
    /// `regs` holds the faulting thread's x0–x30 and SP (index 31) at `pc`,
    /// and that thread resumes from them only after this returns.
    pub unsafe fn on_patch_fault(
        &self,
        addr: u64,
        pc: u64,
        regs: &mut [u64; 32],
    ) -> Option<core::ops::Range<u64>> {
        if !self.cfg.patch_smc || !self.cfg.smc || self.cfg.opts.guest_base != 0 {
            return None;
        }
        let (lo, hi) = self.code_range();
        if !(lo..hi).contains(&pc) {
            return None;
        }
        let writer = self.index.region_at(pc)?;
        // SAFETY: `pc` lies in the code cache, which stays mapped readable.
        let store = crate::patch::decode(unsafe { (pc as *const u32).read() })?;
        let ea = crate::patch::ea(&store, regs);
        let store_len = crate::patch::len(&store);
        let end = ea.checked_add(store_len)?;
        let (p, ps) = self.page_of(ea);
        if !(ea..end).contains(&addr)
            || (end - 1) & !(ps - 1) != p
            || !crate::patch::fits(&store, ea)
            // The store rewrites its own region: the page path cuts it (§4.2 step 4).
            || writer.overlaps_guest(ea, end)
        {
            return None;
        }
        let buckets = page_bucket_mask(p, ps, ea, end);
        let is_plain_store = crate::patch::is_plain(&store);
        let (code_hit, patched_hit) = {
            let g = self.lock_pages_quiet(p, p.saturating_add(ps));
            let rec = g.get(&p)?;
            if rec.guest.is_none()
                || rec.busy
                || rec.checked
                || rec.protect_pending != 0
                || rec.xproc_write_until != 0
            {
                return None;
            }
            (
                (rec.code_lines & buckets) != 0,
                (rec.patched_lines & buckets) != 0,
            )
        };
        let overlaps_live = if !code_hit {
            false
        } else if !is_plain_store || patched_hit {
            true
        } else {
            let g = self.lock_code(None);
            let k = g.active;
            let first_gp = ea & GUEST_PAGE_MASK;
            let last_gp = end.saturating_sub(1) & GUEST_PAGE_MASK;
            let check_bucket = |head: u32| {
                g.by_guest_iter(head).any(|slot| {
                    g.arenas[k]
                        .metas
                        .get(slot as usize)
                        .is_some_and(|m| !m.is_dead() && m.info().overlaps_guest(ea, end))
                })
            };
            g.flag_deps_by_target
                .range(ea.saturating_sub(COLD_FLAG_LOOKAHEAD as u64)..end)
                .next()
                .is_some()
                || if first_gp == last_gp {
                    g.by_guest.get(&first_gp).is_some_and(|&h| check_bucket(h))
                } else {
                    g.by_guest
                        .range(first_gp..=last_gp)
                        .any(|(_, &h)| check_bucket(h))
                }
        };
        let generation = {
            let mut g = self.lock_pages_quiet(p, p.saturating_add(ps));
            let rec = g.get_mut(&p)?;
            if rec.guest.is_none()
                || rec.busy
                || rec.checked
                || rec.protect_pending != 0
                || rec.xproc_write_until != 0
            {
                return None;
            }
            let now = self.host.now_ns();
            if !overlaps_live && is_plain_store && (rec.patched_lines & buckets) == 0 {
                // Distinguish a streaming JIT bump-allocator (>4 distinct fresh
                // buckets or >16 writes in 10 ms -> escape to `on_write_fault`)
                // from repeating co-located data writes on a code page (0
                // invalidations, page stays Protected).
                if now.saturating_sub(rec.fresh_window_ns) >= FRESH_WRITE_WINDOW_NS {
                    rec.fresh_window_ns = now;
                    rec.fresh_buckets = 0;
                    rec.fresh_count = 0;
                }
                rec.fresh_buckets |= buckets;
                rec.fresh_count = rec.fresh_count.saturating_add(1);
                if rec.fresh_buckets.count_ones() > FRESH_JIT_MAX_BUCKETS
                    || rec.fresh_count > FRESH_JIT_MAX_WRITES
                {
                    return None;
                }
            }
            // Hot SMC (a stub or hot data field rewritten in a tight loop):
            // past `patch_burst` in 250 ms, fall back to the page path (`Checked`).
            if now.saturating_sub(rec.patch_window_ns) >= CHECKED_WINDOW_NS {
                rec.patch_window_ns = now;
                rec.patch_count = 0;
            }
            if rec.patch_count >= self.cfg.patch_burst {
                return None;
            }
            rec.patch_count += 1;
            if overlaps_live {
                rec.patched_lines |= buckets;
            }
            rec.protect_pending += 1;
            rec.generation += 1;
            rec.generation
        };
        if self.cfg.disk_cache {
            self.disk_invalidate(ea, end, |d| d.taint_writable_range(ea, end));
        }
        if overlaps_live {
            self.invalidate_st(None, ea, end);
        }
        let mut race_chunks = [(0u64, 0u64); 64];
        let mut race_len = 0usize;
        // Claim page `p` (`busy = true`) under `PageLock`, then drop `PageLock`
        // before taking `patch_buf` or calling `host.protect()` so no host
        // syscall ever runs under `PageLock` (preventing Wine `virtual_mutex`
        // AB-BA deadlocks and `CodeLock -> PageLock` lock convoys).
        let (prot, ro) = {
            let mut g = self.pages.lock_with(|| {});
            let rec = g.get_mut(&p)?;
            rec.protect_pending = rec.protect_pending.saturating_sub(1);
            rec.generation += 1;
            let guest = rec
                .guest
                .filter(|_| rec.generation == generation + 1 && !rec.busy);
            let Some(prot) = guest else {
                // A protect, free, flush or page-path fault got here first.
                return None;
            };
            let ro = match prot {
                Prot::ReadWrite => Prot::Read,
                _ => Prot::ReadExec,
            };
            rec.busy = true;
            (prot, ro)
        };
        enum PatchOutcome {
            ProtectRwFailed,
            ProtectRoFailed,
            Done(bool),
        }
        let outcome = {
            let mut snap = self.cold.patch_buf.lock_with(|| {});
            let (before, after) = snap[..2 * ps as usize].split_at_mut(ps as usize);
            // SAFETY: Armor holds `p` read-only and committed (`guest` is set
            // and `rec.busy == true` blocks protect/free/fault until cleared).
            unsafe {
                core::ptr::copy_nonoverlapping(p as *const u8, before.as_mut_ptr(), ps as usize)
            };
            if self.host.protect(p, ps as usize, prot).is_err() {
                PatchOutcome::ProtectRwFailed
            } else {
                // SAFETY: the page is writable now, `fits` holds, and `regs` is
                // the faulting thread's register file (caller).
                let (old_b, new_b) = unsafe { crate::patch::run(&store, ea, regs) };
                if self.host.protect(p, ps as usize, ro).is_err() {
                    PatchOutcome::ProtectRoFailed
                } else {
                    // SAFETY: as for the snapshot.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            p as *const u8,
                            after.as_mut_ptr(),
                            ps as usize,
                        )
                    };
                    let (o, n) = ((ea - p) as usize, store_len as usize);
                    let exact = before[..o] == after[..o]
                        && before[o + n..] == after[o + n..]
                        && before[o..o + n] == old_b[..n]
                        && after[o..o + n] == new_b[..n];
                    if !exact {
                        // Compute changed sub-ranges in `ps/64`-byte chunks so a
                        // concurrent writer only invalidates the bytes it actually touched.
                        let chunk = (ps as usize / 64).max(1);
                        let mut i = 0usize;
                        while i < ps as usize {
                            let c_end = (i + chunk).min(ps as usize);
                            let mut diff = false;
                            for j in i..c_end {
                                if j >= o && j < o + n {
                                    if before[j] != old_b[j - o] || after[j] != new_b[j - o] {
                                        diff = true;
                                        break;
                                    }
                                } else if before[j] != after[j] {
                                    diff = true;
                                    break;
                                }
                            }
                            if diff {
                                let rlo = p + i as u64;
                                let rhi = p + c_end as u64;
                                if race_len > 0 && race_chunks[race_len - 1].1 == rlo {
                                    race_chunks[race_len - 1].1 = rhi;
                                } else if race_len < race_chunks.len() {
                                    race_chunks[race_len] = (rlo, rhi);
                                    race_len += 1;
                                }
                            }
                            i = c_end;
                        }
                    }
                    PatchOutcome::Done(exact)
                }
            }
        };
        let clean = match outcome {
            PatchOutcome::ProtectRwFailed => {
                if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
                    rec.busy = false;
                }
                return None;
            }
            PatchOutcome::ProtectRoFailed => {
                // Leave it writable, as the page path would: the next
                // compile on the page re-protects it and drops its regions.
                if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
                    rec.guest = None;
                    rec.known_rx = false;
                    rec.generation += 1;
                    rec.busy = false;
                }
                self.invalidate_st(None, p, p + ps);
                return Some(ea..end);
            }
            PatchOutcome::Done(exact) => {
                if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
                    rec.busy = false;
                }
                exact
            }
        };
        self.stats.smc_patches.fetch_add(1, Ordering::Relaxed);
        if !clean {
            // Another thread wrote the page during the window.
            self.stats.smc_patch_races.fetch_add(1, Ordering::Relaxed);
            if race_len == 0 {
                if self.cfg.disk_cache {
                    self.disk_invalidate(p, p + ps, |d| d.taint_writable_range(p, p + ps));
                }
                self.invalidate_st(None, p, p + ps);
            } else {
                for &(rlo, rhi) in &race_chunks[..race_len] {
                    if self.cfg.disk_cache {
                        self.disk_invalidate(rlo, rhi, |d| d.taint_writable_range(rlo, rhi));
                    }
                    self.invalidate_st(None, rlo, rhi);
                }
            }
        }
        Some(ea..end)
    }

    /// Sub-page patch write for kernel-write syscalls (`read`/`pread64`/etc.)
    /// targeting SMC-held page(s) when `data.len() <= page_size`. Keeps the
    /// page(s) Protected and unlinks only live regions overlapping
    /// `[addr, addr + data.len())`. Returns `false` if any touched page is not
    /// currently SMC-held (caller falls back to `on_write_fault`).
    pub fn patch_bytes(&self, addr: u64, data: &[u8]) -> bool {
        if !self.cfg.patch_smc || !self.cfg.smc || self.cfg.opts.guest_base != 0 || data.is_empty()
        {
            return false;
        }
        let ps = self.host.page_size() as u64;
        if data.len() as u64 > ps {
            return false;
        }
        let Some(total_end) = addr.checked_add(data.len() as u64) else {
            return false;
        };
        // Pre-verify every touched page is SMC-held before writing any prefix.
        {
            let first = addr & !(ps - 1);
            let g = self.lock_pages_quiet(first, total_end);
            let mut p = first;
            while p < total_end {
                let Some(rec) = g.get(&p) else {
                    return false;
                };
                if rec.guest.is_none()
                    || rec.busy
                    || rec.checked
                    || rec.protect_pending != 0
                    || rec.xproc_write_until != 0
                {
                    return false;
                }
                p = p.saturating_add(ps);
            }
        }
        let mut off = 0usize;
        while off < data.len() {
            let cur = addr + off as u64;
            let p = cur & !(ps - 1);
            let seg_len = ((p + ps - cur) as usize).min(data.len() - off);
            let seg_end = cur + seg_len as u64;
            let src = &data[off..off + seg_len];
            let buckets = page_bucket_mask(p, ps, cur, seg_end);
            let (generation, code_hit) = {
                let mut g = self.lock_pages_quiet(p, p.saturating_add(ps));
                let Some(rec) = g.get_mut(&p) else {
                    return false;
                };
                if rec.guest.is_none()
                    || rec.busy
                    || rec.checked
                    || rec.protect_pending != 0
                    || rec.xproc_write_until != 0
                {
                    return false;
                }
                let hit = (rec.code_lines & buckets) != 0;
                rec.protect_pending += 1;
                rec.generation += 1;
                (rec.generation, hit)
            };
            if self.cfg.disk_cache {
                self.disk_invalidate(cur, seg_end, |d| d.taint_writable_range(cur, seg_end));
            }
            if code_hit {
                self.invalidate_st(None, cur, seg_end);
            }
            let ro = {
                let mut g = self.pages.lock_with(|| {});
                let Some(rec) = g.get_mut(&p) else {
                    return false;
                };
                rec.protect_pending = rec.protect_pending.saturating_sub(1);
                rec.generation += 1;
                let guest = rec
                    .guest
                    .filter(|_| rec.generation == generation + 1 && !rec.busy);
                let Some(prot) = guest else {
                    return false;
                };
                let ro = match prot {
                    Prot::ReadWrite => Prot::Read,
                    _ => Prot::ReadExec,
                };
                // Claim `p` (`busy = true`) before dropping `PageLock` so no
                // host syscall runs under `PageLock`.
                rec.busy = true;
                ro
            };
            enum BytesOutcome {
                ProtectRwFailed,
                ProtectRoFailed,
                Done(bool),
            }
            let outcome = {
                let mut snap = self.cold.patch_buf.lock_with(|| {});
                let (before, after) = snap[..2 * ps as usize].split_at_mut(ps as usize);
                // SAFETY: Armor holds `p` read-only and committed (`rec.busy == true`).
                unsafe {
                    core::ptr::copy_nonoverlapping(p as *const u8, before.as_mut_ptr(), ps as usize)
                };
                if self.host.protect(p, ps as usize, Prot::ReadWrite).is_err() {
                    BytesOutcome::ProtectRwFailed
                } else {
                    // SAFETY: `p` is writable and `[cur, seg_end)` lies inside `p`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(src.as_ptr(), cur as *mut u8, seg_len);
                    }
                    if self.host.protect(p, ps as usize, ro).is_err() {
                        BytesOutcome::ProtectRoFailed
                    } else {
                        // SAFETY: as above.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                p as *const u8,
                                after.as_mut_ptr(),
                                ps as usize,
                            )
                        };
                        let o = (cur - p) as usize;
                        BytesOutcome::Done(
                            before[..o] == after[..o]
                                && before[o + seg_len..] == after[o + seg_len..]
                                && after[o..o + seg_len] == *src,
                        )
                    }
                }
            };
            let clean = match outcome {
                BytesOutcome::ProtectRwFailed => {
                    if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
                        rec.busy = false;
                    }
                    return false;
                }
                BytesOutcome::ProtectRoFailed => {
                    if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
                        rec.guest = None;
                        rec.known_rx = false;
                        rec.generation += 1;
                        rec.busy = false;
                    }
                    self.invalidate_st(None, p, p + ps);
                    off += seg_len;
                    continue;
                }
                BytesOutcome::Done(exact) => {
                    if let Some(rec) = self.pages.lock_with(|| {}).get_mut(&p) {
                        rec.busy = false;
                    }
                    exact
                }
            };
            self.stats.smc_patches.fetch_add(1, Ordering::Relaxed);
            if !clean {
                self.stats.smc_patch_races.fetch_add(1, Ordering::Relaxed);
                if self.cfg.disk_cache {
                    self.disk_invalidate(p, p + ps, |d| d.taint_writable_range(p, p + ps));
                }
                self.invalidate_st(None, p, p + ps);
            }
            off += seg_len;
        }
        true
    }

    /// Second half of `on_write_fault`: add the overwrite bonus (when live
    /// translated code was hit) and/or decay-weighted recompile heat (for dense
    /// pages hit by periodic unpatchable writers slower than 250 ms), promoting
    /// to Checked if nothing touched page `p` since `generation`.
    fn score_overwrite_or_heat(
        &self,
        p: u64,
        ps: u64,
        generation: u64,
        now: u64,
        overwrote: bool,
        unlinked: usize,
    ) -> bool {
        let mut g = self.pages.lock_with(|| {});
        // A protect, free, flush or demotion since the fault: its own reset wins.
        let Some(rec) = g.get_mut(&p).filter(|r| r.generation == generation) else {
            return false;
        };
        let by_overwrite = overwrote && rec.score_fault(now, CHECKED_OVERWRITE_WEIGHT - 1);
        let by_heat = rec.score_heat(now, unlinked);
        if (!by_overwrite && !by_heat)
            || rec.checked
            || rec.guest.is_some()
            || rec.busy
            || rec.protect_pending != 0
        {
            return false;
        }
        // Discard compiles whose `track_pages` saw the page unChecked.
        rec.generation += 1;
        self.set_page_checked(p, rec, now);
        rec.checked_page_crc = self.hash_checked_page(p, ps);
        self.stats.checked_pages.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The region at `rip` was entered with another x87 `TOP` than it was
    /// compiled for: drop it (the next dispatch compiles for the current
    /// `TOP`, or for a dynamic one from the second miss on).
    fn x87_top_miss(&self, rip: u64) {
        self.stats.x87_top_misses.fetch_add(1, Ordering::Relaxed);
        {
            let mut m = self.cold.x87_top_misses.lock_with(|| {});
            let n = m.entry(rip).or_insert(0);
            *n = n.saturating_add(1);
        }
        self.has_x87_top_misses.store(true, Ordering::Release);
        self.invalidate_st(None, rip, rip.saturating_add(1));
    }

    /// Clear the `ebp_not_stack` blacklist (for test/fuzz harnesses reusing one
    /// fixed guest code address across unrelated snippets).
    pub fn clear_ebp_not_stack(&self) {
        if self.has_ebp_not_stack.load(Ordering::Acquire) {
            self.cold.ebp_not_stack.lock_with(|| {}).clear();
            self.has_ebp_not_stack.store(false, Ordering::Release);
        }
    }

    /// The region at `rip` guarded `[ebp±k]` `StackRelaxed` accesses on `EBP`
    /// lying inside the active thread stack and was entered with a non-stack
    /// `EBP`: record `rip` so it recompiles permanently with `EBP` kept `Tso`,
    /// invalidate the guarded translation, and tombstone any `.armorcache` entry.
    fn ebp_not_stack_miss(&self, rip: u64) {
        self.stats.ebp_not_stack.fetch_add(1, Ordering::Relaxed);
        self.cold.ebp_not_stack.lock_with(|| {}).insert(rip);
        self.has_ebp_not_stack.store(true, Ordering::Release);
        if self.cfg.disk_cache {
            let hi = rip.saturating_add(1);
            let mut d = self.cold.disk.lock_with(|| {});
            let seq = self.disk_inval_seq.fetch_add(1, Ordering::Release) + 1;
            d.note_invalidation(seq, rip, hi);
        }
        self.invalidate_st(None, rip, rip.saturating_add(1));
    }

    /// The x87 `TOP` to compile the region at `rip` for (`Options::x87_top`):
    /// the current one, unless the region start already missed twice.
    fn x87_top_for(&self, st: *mut CpuState, rip: u64) -> Option<u8> {
        if self.cfg.opts.mode != Mode::X86 || !self.cfg.x87_pin {
            return None;
        }
        if self.has_x87_top_misses.load(Ordering::Acquire)
            && self
                .cold
                .x87_top_misses
                .lock_with(|| {})
                .get(&rip)
                .is_some_and(|&n| n >= 2)
        {
            return None;
        }
        // SAFETY: `st` is this thread's state.
        Some(((unsafe { (*st).x87_fsw } >> 11) & 7) as u8)
    }

    /// The guest store at `rip` wrote into its own region: from now on it
    /// runs alone (§4.2 step 4). Unlinks the regions holding it.
    pub fn mark_single(&self, rip: u64) {
        if self.cold.single.lock_with(|| {}).insert(rip) {
            self.stats.single_marks.fetch_add(1, Ordering::Relaxed);
        }
        self.has_single.store(true, Ordering::Release);
        if self.cfg.disk_cache {
            let hi = rip.saturating_add(1);
            let mut d = self.cold.disk.lock_with(|| {});
            let _ = d.taint_writable_range(rip, hi);
            let seq = self.disk_inval_seq.fetch_add(1, Ordering::Release) + 1;
            d.note_invalidation(seq, rip, hi);
        }
        self.invalidate_st(None, rip, rip.saturating_add(1));
    }

    fn is_protect_pending(&self, page: u64) -> bool {
        if !self.has_pending_protects.load(Ordering::Acquire) {
            return false;
        }
        let p = self.cold.pending_protects.lock_with(|| {});
        p.iter().any(|&(lo, hi)| page >= lo && page < hi)
    }

    /// True if any page in `[lo, hi)` is currently tracked by the SMC page map.
    pub fn has_tracked_pages(&self, lo: u64, hi: u64) -> bool {
        let (first, _) = self.page_of(lo);
        let g = self.pages.lock_with(|| {});
        g.range(first..hi).next().is_some()
    }

    /// The guest is about to change, free or read a file into `[lo, hi)`
    /// (§4.3): give back its own protection first, so Wine sees and reports
    /// it, and drop the translations there.
    pub fn release_pages(&self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let mod_hit = Self::bloom_may_hit(&self.module_bloom, lo, hi);
        if self.cfg.smc && !mod_hit && !Self::bloom_may_hit(&self.page_bloom, lo, hi) {
            return;
        }
        if mod_hit {
            self.forget_proofs(lo, hi);
        }
        let (first, ps) = self.page_of(lo);
        let mut had_tracked = false;
        let mut restore = Vec::new();
        {
            let mut g = self.lock_pages_quiet(first, hi);
            let mut evict = Vec::new();
            for (&p, rec) in g.range_mut(first..hi) {
                had_tracked = true;
                if let Some(prot) = rec.guest.take() {
                    rec.busy = true;
                    restore.push((p, prot));
                }
                self.clear_page_checked(p, rec);
                rec.known_rx = false;
                rec.checked_page_crc = None;
                rec.fault_count = 0;
                rec.recompiles_heat = 0;
                rec.demotions = 0;
                rec.code_lines = 0;
                rec.patched_lines = 0;
                rec.fresh_buckets = 0;
                rec.fresh_count = 0;
                rec.generation += 1;
                if rec.protect_pending == 0 && !rec.busy {
                    evict.push(p);
                }
            }
            for p in evict {
                g.remove(&p);
            }
        }
        if !restore.is_empty() {
            for &(p, prot) in &restore {
                let _ = self.host.protect(p, ps as usize, prot);
            }
            let mut g = self.pages.lock_with(|| {});
            for &(p, _) in &restore {
                let evict = if let Some(rec) = g.get_mut(&p) {
                    rec.busy = false;
                    rec.guest.is_none()
                        && rec.protect_pending == 0
                        && !rec.checked
                        && !rec.known_rx
                        && rec.xproc_write_until == 0
                } else {
                    false
                };
                if evict {
                    g.remove(&p);
                }
            }
        }
        if had_tracked || !self.cfg.smc || (self.cfg.disk_cache && mod_hit) {
            self.invalidate_st(None, lo, hi);
        }
    }

    /// True if every page covering `[lo, hi)` is currently SMC-held read-only
    /// (not Checked, not busy, no protect or cross-process write hold in flight).
    pub fn all_held_smc(&self, lo: u64, hi: u64) -> bool {
        if !self.cfg.patch_smc || !self.cfg.smc || lo >= hi {
            return false;
        }
        let (first, ps) = self.page_of(lo);
        let g = self.lock_pages_quiet(first, hi);
        let mut p = first;
        while p < hi {
            let Some(rec) = g.get(&p) else {
                return false;
            };
            if rec.guest.is_none()
                || rec.busy
                || rec.checked
                || rec.protect_pending != 0
                || rec.xproc_write_until != 0
            {
                return false;
            }
            p = p.saturating_add(ps);
        }
        true
    }

    /// Lazy `RX -> RWX` upgrade on private non-shared mappings: keeps pages
    /// with live compiled code read-only on the host (`rec.guest = Some(RWX)`),
    /// calling `apply(&writable_runs)` only for untracked/Checked sub-ranges
    /// that have no live SMC hold. Invalidates 0 regions; returns `false` if
    /// SMC is off or any page has a concurrent protect in flight (caller falls
    /// back to `begin_protect` + `end_protect`).
    pub fn upgrade_ro_to_rwx(
        &self,
        lo: u64,
        hi: u64,
        apply: impl FnOnce(&[(u64, u64)]) -> bool,
    ) -> bool {
        if !self.cfg.smc || lo >= hi {
            return false;
        }
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, ps) = self.page_of(lo);
        let hi_aligned = hi.saturating_add(ps - 1) & !(ps - 1);
        if first >= hi_aligned {
            return false;
        }
        {
            let mut pp = self.cold.pending_protects.lock_with(|| {});
            pp.push((first, hi_aligned));
            self.has_pending_protects.store(true, Ordering::Release);
        }
        let pop_pending = || {
            let mut pp = self.cold.pending_protects.lock_with(|| {});
            if let Some(pos) = pp.iter().rposition(|&r| r == (first, hi_aligned)) {
                pp.swap_remove(pos);
            }
            if pp.is_empty() {
                self.has_pending_protects.store(false, Ordering::Release);
            }
        };
        // Snapshot every page in `[first, hi_aligned)` with live compiled code
        // (including `.armorcache`-loaded regions not yet in `self.pages`).
        let mut live_pages: BTreeMap<u64, u64> = BTreeMap::new();
        {
            let g = self.lock_code(None);
            let k = g.active;
            let mask = !(ps - 1);
            let mut add_span = |slo: u64, shi: u64| {
                let a = slo.max(first);
                let b = shi.min(hi_aligned);
                if a >= b {
                    return;
                }
                let mut p = a & mask;
                while p < b {
                    *live_pages.entry(p).or_insert(0) |= page_bucket_mask(p, ps, a, b);
                    p = p.saturating_add(ps);
                }
            };
            let first_gp = first & GUEST_PAGE_MASK;
            let last_gp = hi_aligned.saturating_sub(1) & GUEST_PAGE_MASK;
            for (_, &head) in g.by_guest.range(first_gp..=last_gp) {
                for slot in g.by_guest_iter(head) {
                    let Some(m) = g.arenas[k].metas.get(slot as usize) else {
                        continue;
                    };
                    if m.is_dead() {
                        continue;
                    }
                    let info = m.info();
                    add_span(info.guest, info.guest.saturating_add(info.guest_len.max(1)));
                    for &(epc, elen) in info.extra_spans() {
                        add_span(epc, epc.saturating_add(elen.max(1)));
                    }
                }
            }
        }
        // Hold live pages read-only with `guest = Some(ReadWriteExec)` and
        // collect untracked/Checked pages into contiguous host-mprotect runs.
        let mut writable_runs: Vec<(u64, u64)> = Vec::new();
        let mut armed: Vec<(u64, Option<Prot>, bool)> = Vec::new();
        {
            let mut pg = self.lock_pages_quiet(first, hi_aligned);
            if pg
                .range(first..hi_aligned)
                .any(|(_, r)| r.protect_pending != 0)
            {
                drop(pg);
                pop_pending();
                return false;
            }
            let mut p = first;
            while p < hi_aligned {
                if let Some(&mask) = live_pages.get(&p) {
                    let existed = pg.contains_key(&p);
                    let rec = pg.entry(p).or_insert_with(|| {
                        Self::bloom_mark(&self.page_bloom, p, p.saturating_add(ps));
                        PageRec {
                            generation: self.page_gen_seed.fetch_add(1, Ordering::Relaxed),
                            ..PageRec::default()
                        }
                    });
                    rec.code_lines |= mask;
                    rec.known_rx = false;
                    if !rec.checked && rec.xproc_write_until == 0 {
                        let prev = rec.guest;
                        rec.guest = Some(Prot::ReadWriteExec);
                        rec.protect_pending += 1;
                        rec.generation += 1;
                        armed.push((p, prev, !existed));
                    } else if let Some(last) = writable_runs.last_mut()
                        && last.1 == p
                    {
                        last.1 = p + ps;
                    } else {
                        writable_runs.push((p, p + ps));
                    }
                } else if pg
                    .get(&p)
                    .is_some_and(|r| r.guest.is_some() && !r.checked && r.xproc_write_until == 0)
                {
                    let rec = pg.get_mut(&p).unwrap();
                    let prev = rec.guest;
                    rec.guest = Some(Prot::ReadWriteExec);
                    rec.known_rx = false;
                    rec.protect_pending += 1;
                    rec.generation += 1;
                    armed.push((p, prev, false));
                } else if let Some(last) = writable_runs.last_mut()
                    && last.1 == p
                {
                    last.1 = p + ps;
                } else {
                    writable_runs.push((p, p + ps));
                }
                p = p.saturating_add(ps);
            }
        }
        let ok = apply(&writable_runs);
        {
            let mut pg = self.pages.lock_with(|| {});
            for &(p, prev, inserted) in &armed {
                if let Some(rec) = pg.get_mut(&p) {
                    rec.protect_pending = rec.protect_pending.saturating_sub(1);
                    if !ok {
                        rec.guest = prev;
                        rec.generation += 1;
                    }
                }
                if !ok
                    && inserted
                    && pg
                        .get(&p)
                        .is_some_and(|r| r.protect_pending == 0 && !r.busy)
                {
                    pg.remove(&p);
                }
            }
        }
        if ok && self.cfg.disk_cache {
            for &(rlo, rhi) in &writable_runs {
                self.disk_invalidate(rlo, rhi, |d| d.taint_writable_range(rlo, rhi));
            }
        }
        pop_pending();
        ok
    }

    /// Clean `RWX -> RX` downgrade on private non-shared mappings: pages still
    /// held read-only by Armor (`rec.guest.is_some() && !rec.checked`) were
    /// never written, so they drop `rec.guest` with 0 host `mprotect` syscalls
    /// and 0 invalidations. Only pages that actually became writable/Checked
    /// (or untracked) are passed to `apply(&need_ro_runs)` for host `PROT_READ`
    /// and selectively invalidated. Returns `false` if SMC is off or a protect
    /// is already in flight (caller falls back to `begin_protect`/`end_protect`).
    pub fn downgrade_rwx_to_rx(
        &self,
        lo: u64,
        hi: u64,
        apply: impl FnOnce(&[(u64, u64)]) -> bool,
    ) -> bool {
        if !self.cfg.smc || lo >= hi {
            return false;
        }
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, ps) = self.page_of(lo);
        let hi_aligned = hi.saturating_add(ps - 1) & !(ps - 1);
        if first >= hi_aligned {
            return false;
        }
        {
            let mut pp = self.cold.pending_protects.lock_with(|| {});
            pp.push((first, hi_aligned));
            self.has_pending_protects.store(true, Ordering::Release);
        }
        let pop_pending = || {
            let mut pp = self.cold.pending_protects.lock_with(|| {});
            if let Some(pos) = pp.iter().rposition(|&r| r == (first, hi_aligned)) {
                pp.swap_remove(pos);
            }
            if pp.is_empty() {
                self.has_pending_protects.store(false, Ordering::Release);
            }
        };
        let mut need_ro_runs: Vec<(u64, u64)> = Vec::new();
        let mut held_pages: Vec<u64> = Vec::new();
        let mut checked_pages: Vec<u64> = Vec::new();
        let mut unheld_pages: Vec<u64> = Vec::new();
        {
            let mut pg = self.lock_pages_quiet(first, hi_aligned);
            if pg
                .range(first..hi_aligned)
                .any(|(_, r)| r.protect_pending != 0)
            {
                drop(pg);
                pop_pending();
                return false;
            }
            let mut p = first;
            while p < hi_aligned {
                if let Some(rec) = pg.get_mut(&p) {
                    rec.protect_pending += 1;
                    rec.busy = true;
                    if rec.guest.is_some() && !rec.checked {
                        held_pages.push(p);
                    } else {
                        if rec.checked {
                            checked_pages.push(p);
                        } else {
                            unheld_pages.push(p);
                        }
                        if let Some(last) = need_ro_runs.last_mut()
                            && last.1 == p
                        {
                            last.1 = p + ps;
                        } else {
                            need_ro_runs.push((p, p + ps));
                        }
                    }
                } else if let Some(last) = need_ro_runs.last_mut()
                    && last.1 == p
                {
                    last.1 = p + ps;
                } else {
                    need_ro_runs.push((p, p + ps));
                }
                p = p.saturating_add(ps);
            }
        }
        let ok = apply(&need_ro_runs);
        {
            let mut pg = self.pages.lock_with(|| {});
            for &p in &held_pages {
                if let Some(rec) = pg.get_mut(&p) {
                    rec.protect_pending = rec.protect_pending.saturating_sub(1);
                    rec.busy = false;
                    if ok {
                        rec.guest = None;
                        rec.known_rx = false;
                        rec.patched_lines = 0;
                        rec.fresh_buckets = 0;
                        rec.fresh_count = 0;
                        rec.xproc_write_until = 0;
                        rec.generation += 1;
                    }
                }
            }
            for &p in checked_pages.iter().chain(unheld_pages.iter()) {
                if let Some(rec) = pg.get_mut(&p) {
                    rec.protect_pending = rec.protect_pending.saturating_sub(1);
                    rec.busy = false;
                    if ok {
                        rec.guest = None;
                        rec.known_rx = false;
                        self.clear_page_checked(p, rec);
                        rec.checked_page_crc = None;
                        rec.fault_count = 0;
                        rec.recompiles_heat = 0;
                        rec.xproc_write_until = 0;
                        rec.generation += 1;
                    }
                }
            }
        }
        pop_pending();
        if ok {
            for &p in &checked_pages {
                self.invalidate_hit_ex(None, p, p + ps, None, false);
            }
            for &p in &unheld_pages {
                self.invalidate_hit_ex(None, p, p + ps, None, true);
            }
        }
        ok
    }

    /// Drop translations covering `[lo, hi)` because guest execute permission
    /// was removed (`RX -> R` / `RX -> NONE`) without modifying guest bytes.
    pub fn invalidate_nx(&self, lo: u64, hi: u64) -> usize {
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, _) = self.page_of(lo);
        {
            let mut g = self.pages.lock_with(|| {});
            for (_, rec) in g.range_mut(first..hi) {
                rec.known_rx = false;
                rec.generation += 1;
            }
        }
        self.invalidate_hit_ex(None, lo, hi, None, false).0
    }

    /// `NotifyMemoryProtect(after = 0)` (§4.3): for in-process calls, track
    /// the in-flight range without inserting permanent `PageRec`s for
    /// untracked data pages, bump `protect_pending` on tracked pages, and
    /// restore guest protection so Wine reports it; for cross-process entries
    /// arriving via `drain()`, drop `guest` without clobbering the remote
    /// protection and hold off re-protecting RX briefly.
    pub fn begin_protect(&self, lo: u64, hi: u64, from_xproc: bool) {
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, ps) = self.page_of(lo);
        let hi_aligned = hi.saturating_add(ps - 1) & !(ps - 1);
        let hold = if from_xproc {
            self.host.now_ns().saturating_add(50_000_000)
        } else {
            0
        };
        if !from_xproc && first < hi_aligned {
            let mut pp = self.cold.pending_protects.lock_with(|| {});
            pp.push((first, hi_aligned));
            self.has_pending_protects.store(true, Ordering::Release);
        }
        if !from_xproc && self.cfg.smc && !Self::bloom_may_hit(&self.page_bloom, first, hi) {
            if self.cfg.disk_cache && Self::bloom_may_hit(&self.module_bloom, lo, hi) {
                self.invalidate_st(None, lo, hi);
            }
            return;
        }
        let mut had_tracked = false;
        let mut restore = Vec::new();
        {
            let mut g = self.lock_pages_quiet(first, hi);
            if from_xproc && hi.saturating_sub(first) <= 16 << 20 {
                let mut p = first;
                while p < hi {
                    let rec = g.entry(p).or_insert_with(|| {
                        Self::bloom_mark(&self.page_bloom, p, p.saturating_add(ps));
                        PageRec {
                            generation: self.page_gen_seed.fetch_add(1, Ordering::Relaxed),
                            ..PageRec::default()
                        }
                    });
                    rec.guest.take();
                    rec.known_rx = false;
                    rec.xproc_write_until = rec.xproc_write_until.max(hold);
                    self.clear_page_checked(p, rec);
                    rec.fault_count = 0;
                    rec.generation += 1;
                    p += ps;
                }
                had_tracked = true;
            } else {
                for (&p, rec) in g.range_mut(first..hi) {
                    had_tracked = true;
                    if let Some(prot) = rec.guest.take()
                        && !from_xproc
                    {
                        rec.busy = true;
                        restore.push((p, prot));
                    }
                    rec.known_rx = false;
                    if from_xproc {
                        rec.xproc_write_until = rec.xproc_write_until.max(hold);
                        self.clear_page_checked(p, rec);
                        rec.fault_count = 0;
                    } else {
                        rec.protect_pending = rec.protect_pending.saturating_add(1);
                    }
                    rec.generation += 1;
                }
            }
        }
        if !restore.is_empty() {
            for &(p, prot) in &restore {
                let _ = self.host.protect(p, ps as usize, prot);
            }
            let mut g = self.pages.lock_with(|| {});
            for &(p, _) in &restore {
                if let Some(rec) = g.get_mut(&p) {
                    rec.busy = false;
                }
            }
        }
        if had_tracked
            || from_xproc
            || !self.cfg.smc
            || (self.cfg.disk_cache && Self::bloom_may_hit(&self.module_bloom, lo, hi))
        {
            self.invalidate_st(None, lo, hi);
        }
    }

    /// `NotifyMemoryProtect(after = 1)` (§4.3): drop `protect_pending` (for
    /// in-process calls), hold off re-protecting RX briefly when a remote
    /// process made the range writable (e.g. `WriteProcessMemory`'s RWX
    /// protect before its write), and invalidate on success.
    pub fn end_protect(&self, lo: u64, hi: u64, ok: bool, writable_new: bool, from_xproc: bool) {
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, ps) = self.page_of(lo);
        let hi_aligned = hi.saturating_add(ps - 1) & !(ps - 1);
        if !from_xproc && self.cfg.smc && !Self::bloom_may_hit(&self.page_bloom, first, hi) {
            if first < hi_aligned {
                let mut pp = self.cold.pending_protects.lock_with(|| {});
                if let Some(pos) = pp.iter().rposition(|&r| r == (first, hi_aligned)) {
                    pp.swap_remove(pos);
                }
                if pp.is_empty() {
                    self.has_pending_protects.store(false, Ordering::Release);
                }
            }
            if ok && self.cfg.disk_cache && Self::bloom_may_hit(&self.module_bloom, lo, hi) {
                self.invalidate_st(None, lo, hi);
            }
            return;
        }
        let hold = if ok && from_xproc && writable_new {
            self.host.now_ns().saturating_add(50_000_000)
        } else {
            0
        };
        let mut had_tracked = false;
        {
            let mut g = self.pages.lock_with(|| {});
            if hold != 0 && hi.saturating_sub(first) <= 16 << 20 {
                let mut p = first;
                while p < hi {
                    let rec = g.entry(p).or_insert_with(|| {
                        Self::bloom_mark(&self.page_bloom, p, p.saturating_add(ps));
                        PageRec {
                            generation: self.page_gen_seed.fetch_add(1, Ordering::Relaxed),
                            ..PageRec::default()
                        }
                    });
                    rec.known_rx = false;
                    rec.xproc_write_until = rec.xproc_write_until.max(hold);
                    rec.generation += 1;
                    p += ps;
                }
                had_tracked = true;
            } else {
                for (&p, rec) in g.range_mut(first..hi) {
                    had_tracked = true;
                    rec.known_rx = false;
                    if !from_xproc {
                        rec.protect_pending = rec.protect_pending.saturating_sub(1);
                    }
                    if hold != 0 {
                        rec.xproc_write_until = rec.xproc_write_until.max(hold);
                    } else if ok && !writable_new {
                        rec.xproc_write_until = 0;
                        self.clear_page_checked(p, rec);
                        rec.fault_count = 0;
                    }
                    if ok {
                        rec.generation += 1;
                    }
                }
            }
        }
        if !from_xproc && first < hi_aligned {
            let mut pp = self.cold.pending_protects.lock_with(|| {});
            if let Some(pos) = pp.iter().rposition(|&r| r == (first, hi_aligned)) {
                pp.swap_remove(pos);
            }
            if pp.is_empty() {
                self.has_pending_protects.store(false, Ordering::Release);
            }
        }
        if ok
            && (had_tracked
                || from_xproc
                || !self.cfg.smc
                || (self.cfg.disk_cache && Self::bloom_may_hit(&self.module_bloom, lo, hi)))
        {
            self.invalidate_st(None, lo, hi);
        }
    }

    /// `NotifyMemoryAlloc(after = 0)` for a `MEM_COMMIT` at a given address
    /// (§4.3). A commit sets the protection of every page in the range,
    /// already committed ones included, so it is a protect Wine reports only
    /// through `NotifyMemoryAlloc`: V8 on Windows flips its code pages W^X
    /// this way (`VirtualAlloc(MEM_COMMIT, PAGE_READWRITE)`, rewrite, then
    /// `PAGE_EXECUTE_READ`, no x64 icache flush). As `begin_protect`, but only
    /// for pages Armor already tracks (fresh memory has no translations, and
    /// heap commits must not grow the page map): give back Armor's hold,
    /// raise `protect_pending` so no compile re-takes it during the commit,
    /// and drop the translations.
    pub fn begin_commit(&self, lo: u64, hi: u64) {
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, ps) = self.page_of(lo);
        let mod_hit = self.cfg.disk_cache && Self::bloom_may_hit(&self.module_bloom, lo, hi);
        if self.cfg.smc && !Self::bloom_may_hit(&self.page_bloom, first, hi) {
            if mod_hit {
                self.invalidate_st(None, lo, hi);
            }
            return;
        }
        let mut tracked = false;
        let mut restore = Vec::new();
        {
            let mut g = self.lock_pages_quiet(first, hi);
            for (&p, rec) in g.range_mut(first..hi) {
                tracked = true;
                if let Some(prot) = rec.guest.take() {
                    rec.busy = true;
                    restore.push((p, prot));
                }
                rec.known_rx = false;
                rec.protect_pending = rec.protect_pending.saturating_add(1);
                rec.generation += 1;
            }
        }
        if !restore.is_empty() {
            for &(p, prot) in &restore {
                let _ = self.host.protect(p, ps as usize, prot);
            }
            let mut g = self.pages.lock_with(|| {});
            for &(p, _) in &restore {
                if let Some(rec) = g.get_mut(&p) {
                    rec.busy = false;
                }
            }
        }
        if tracked || !self.cfg.smc || mod_hit {
            self.invalidate_st(None, lo, hi);
        }
    }

    /// `NotifyMemoryAlloc(after = 1)` after [`Cache::begin_commit`] (also on
    /// failure, to drop `protect_pending`). On success the kernel set the new
    /// protection: forget any hold (never restore an old protection over
    /// it), bump the generations and drop the translations, as `end_protect`.
    pub fn end_commit(&self, lo: u64, hi: u64, ok: bool, writable_new: bool, from_xproc: bool) {
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let (first, _) = self.page_of(lo);
        let mod_hit = self.cfg.disk_cache && Self::bloom_may_hit(&self.module_bloom, lo, hi);
        if !from_xproc && self.cfg.smc && !Self::bloom_may_hit(&self.page_bloom, first, hi) {
            if ok && mod_hit {
                self.invalidate_st(None, lo, hi);
            }
            return;
        }
        let hold = if ok && from_xproc && writable_new {
            self.host.now_ns().saturating_add(50_000_000)
        } else {
            0
        };
        let mut tracked = false;
        {
            let mut g = self.lock_pages_quiet(first, hi);
            for (&p, rec) in g.range_mut(first..hi) {
                tracked = true;
                rec.known_rx = false;
                rec.protect_pending = rec.protect_pending.saturating_sub(1);
                if !ok {
                    continue;
                }
                rec.guest = None;
                if hold != 0 {
                    rec.xproc_write_until = rec.xproc_write_until.max(hold);
                } else if !writable_new {
                    rec.xproc_write_until = 0;
                    self.clear_page_checked(p, rec);
                    rec.fault_count = 0;
                }
                rec.generation += 1;
            }
        }
        // With SMC tracking every translated page has a record: a commit of
        // untracked (fresh) memory has nothing to drop, so heap growth never
        // takes the code lock.
        if ok && (tracked || from_xproc || !self.cfg.smc || mod_hit) {
            self.invalidate_st(None, lo, hi);
        }
    }

    /// `BTCpu64FlushInstructionCache` / `FlushInstructionCacheHeavy` for a range:
    /// a remote `WriteProcessMemory` finished writing, so clear any cross-process
    /// hold, bump page generations and drop translations in `[lo, hi)`.
    pub fn flush_icache_range(&self, lo: u64, hi: u64) {
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        // The bytes changed (often by another process, with no protect or
        // write fault Armor saw): the static proofs derived from them go too.
        self.forget_proofs(lo, hi);
        let (first, _) = self.page_of(lo);
        {
            let mut g = self.pages.lock_with(|| {});
            for (_, rec) in g.range_mut(first..hi) {
                rec.known_rx = false;
                rec.xproc_write_until = 0;
                rec.generation += 1;
            }
        }
        self.invalidate_st(None, lo, hi);
    }

    /// Guest bytes in `[lo, hi)` changed without a protect Armor saw
    /// (cross-process `WriteProcessMemory` + `FlushInstructionCache`,
    /// `NotifyMemoryDirty`): drop the static proofs derived from them, the
    /// `/volatileMetadata` ranges over patched code, `.rdata` read-only
    /// proofs (unlinking regions that used them) and the `.armorcache`
    /// immutable-code claim. `.pdata` frame proofs live in the host (its
    /// `pdata_hints`), which resets them on the same notifications. Returns
    /// the live regions unlinked for `.rdata`.
    pub fn forget_proofs(&self, lo: u64, hi: u64) -> usize {
        if lo >= hi {
            return 0;
        }
        if self.cold.hints.lock_with(|| {}).forget_code(lo, hi) {
            self.hints_gen.fetch_add(1, Ordering::AcqRel);
        }
        // Also taints the disk cache's immutable code ranges.
        self.invalidate_readonly_hints(lo, hi)
    }

    /// Drop tracked page state without calling `host.protect` (remote free
    /// already unmapped the range, or a drained cross-process write changed
    /// it). Evicts idle `PageRec`s so VMA churn never leaks page entries.
    pub fn drop_pages(&self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        self.page_mut_seq.fetch_add(1, Ordering::SeqCst);
        let mod_hit = Self::bloom_may_hit(&self.module_bloom, lo, hi);
        if mod_hit {
            self.forget_proofs(lo, hi);
        }
        let (first, _) = self.page_of(lo);
        let mut had_tracked = false;
        {
            let mut g = self.lock_pages_quiet(first, hi);
            let mut evict = Vec::new();
            for (&p, rec) in g.range_mut(first..hi) {
                had_tracked = true;
                rec.guest = None;
                rec.known_rx = false;
                rec.xproc_write_until = 0;
                self.clear_page_checked(p, rec);
                rec.checked_page_crc = None;
                rec.fault_count = 0;
                rec.recompiles_heat = 0;
                rec.demotions = 0;
                rec.code_lines = 0;
                rec.patched_lines = 0;
                rec.fresh_buckets = 0;
                rec.fresh_count = 0;
                rec.generation += 1;
                if rec.protect_pending == 0 && !rec.busy {
                    evict.push(p);
                }
            }
            for p in evict {
                g.remove(&p);
            }
        }
        if had_tracked || !self.cfg.smc || (self.cfg.disk_cache && mod_hit) {
            self.invalidate_st(None, lo, hi);
        }
    }

    /// The access of the guest instruction at `rip` crossed 16 bytes and
    /// faulted (§5.4): retranslate it with split accesses from now on. Unlinks
    /// the regions holding it even if it was already marked (a region
    /// compiled before the mark may have been published after it). Safe from
    /// a fault handler on a thread in simulation: it doesn't ack flushes, so
    /// the region it resumes in stays mapped.
    pub fn mark_unaligned(&self, rip: u64) {
        if self.cold.unaligned.lock_with(|| {}).insert(rip) {
            self.has_unaligned.store(true, Ordering::Release);
            self.stats.unaligned.fetch_add(1, Ordering::Relaxed);
            if self.cfg.disk_cache {
                // Persisted with the module's file (`.armorcache` trailer), and
                // bump `disk_inval_seq` so an in-flight `publish_cached_batch`
                // cannot race and publish a non-split disk region over `rip`.
                let hi = rip.saturating_add(1);
                let mut d = self.cold.disk.lock_with(|| {});
                d.note_unaligned(rip);
                let seq = self.disk_inval_seq.fetch_add(1, Ordering::Release) + 1;
                d.note_invalidation(seq, rip, hi);
            }
        }
        self.invalidate_st(None, rip, rip.saturating_add(1));
    }

    /// Unlink every live region whose guest bytes overlap `[lo, hi)` (SMC,
    /// unmaps, protect changes). `st`: the calling thread, if it is in
    /// simulation (its lock wait then acks flushes).
    pub fn invalidate(&self, t: Option<&mut Thread>, lo: u64, hi: u64) -> usize {
        self.invalidate_st(t.map(|t| &mut *t.state as *mut CpuState), lo, hi)
    }

    fn invalidate_st(&self, st: Option<*mut CpuState>, lo: u64, hi: u64) -> usize {
        self.invalidate_hit(st, lo, hi, None).0
    }

    /// Unlink every live region overlapping any page in `pages` under a single
    /// `CodeLock` + `unlink_batch` (one `inval_seq` bump and one `SeqCst` fence),
    /// used by `demote_checked` and `maybe_sweep_checked_pages` (`bytes_changed = false`).
    fn invalidate_pages_batch(&self, st: Option<*mut CpuState>, pages: &[u64], ps: u64) -> usize {
        if pages.is_empty() {
            return 0;
        }
        let mut g = self.lock_code(st);
        let k = g.active;
        let mut slots: Vec<u32> = Vec::new();
        for &p in pages {
            let lo = p;
            let hi = p.saturating_add(ps);
            if lo >= hi {
                continue;
            }
            let first_gp = lo & GUEST_PAGE_MASK;
            let last_gp = hi.saturating_sub(1) & GUEST_PAGE_MASK;
            let mut scan = |head: u32| {
                for slot in g.by_guest_iter(head) {
                    if g.arenas[k]
                        .metas
                        .get(slot as usize)
                        .is_some_and(|m| m.info().overlaps_guest(lo, hi))
                    {
                        slots.push(slot);
                    }
                }
            };
            if first_gp == last_gp {
                if let Some(&head) = g.by_guest.get(&first_gp) {
                    scan(head);
                }
            } else {
                for (_, &head) in g.by_guest.range(first_gp..=last_gp) {
                    scan(head);
                }
            }
        }
        if slots.is_empty() {
            return 0;
        }
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        self.unlink_batch(&mut g, &slots)
    }

    fn invalidate_hit(
        &self,
        st: Option<*mut CpuState>,
        lo: u64,
        hi: u64,
        hit: Option<u64>,
    ) -> (usize, bool) {
        self.invalidate_hit_ex(st, lo, hi, hit, true)
    }

    /// Internal invalidation entry point with `bytes_changed`: when `false`
    /// (e.g. `demote_checked` or pure-NX `RX -> R/NONE`), skips staging removal
    /// and range-based `flag_deps_by_target` scans while `unlink_batch` still
    /// cleanly drains exact `flag_deps_by_target[guest]` for any unlinked live
    /// region.
    fn invalidate_hit_ex(
        &self,
        st: Option<*mut CpuState>,
        lo: u64,
        hi: u64,
        hit: Option<u64>,
        bytes_changed: bool,
    ) -> (usize, bool) {
        if bytes_changed && self.cfg.disk_cache {
            self.disk_invalidate(lo, hi, |d| d.remove_staged_range(lo, hi));
        }
        let mut g = self.lock_code(st);
        let k = g.active;
        let mut overwrote = false;
        let mut slots: Vec<u32> = Vec::new();
        if lo < hi {
            let first_gp = lo & GUEST_PAGE_MASK;
            let last_gp = hi.saturating_sub(1) & GUEST_PAGE_MASK;
            let mut scan = |head: u32| {
                for slot in g.by_guest_iter(head) {
                    if g.arenas[k].metas.get(slot as usize).is_some_and(|m| {
                        let info = m.info();
                        if let Some(a) = hit
                            && !m.is_dead()
                            && info.overlaps_guest(a, a.saturating_add(1))
                        {
                            overwrote = true;
                        }
                        info.overlaps_guest(lo, hi)
                    }) {
                        slots.push(slot);
                    }
                }
            };
            if first_gp == last_gp {
                if let Some(&head) = g.by_guest.get(&first_gp) {
                    scan(head);
                }
            } else {
                for (_, &head) in g.by_guest.range(first_gp..=last_gp) {
                    scan(head);
                }
            }
        }
        if bytes_changed && !g.flag_deps_by_target.is_empty() && lo < hi {
            // Widen the lower bound by `COLD_FLAG_LOOKAHEAD` so patching mid-way
            // into an uncompiled same-page cold-lookahead target still unlinks
            // its callers; `unlink_batch` also drains `flag_deps_by_target[guest]`
            // for every live region unlinked above (covering multi-page /
            // superblock targets whose trailing span overlapped `[lo, hi)`).
            let scan_lo = lo.saturating_sub(COLD_FLAG_LOOKAHEAD as u64);
            let exact_targets: Vec<u64> = g
                .flag_deps_by_target
                .range(scan_lo..hi)
                .map(|(&rip, _)| rip)
                .collect();
            for t in exact_targets {
                if let Some(deps) = g.flag_deps_by_target.remove(&t) {
                    slots.extend(deps);
                }
            }
        }
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        (self.unlink_batch(&mut g, &slots), overwrote)
    }

    fn unlink_block(&self, st: Option<*mut CpuState>, expected_epoch: u64, block: u64) {
        let mut g = self.lock_code(st);
        if self.epoch() != expected_epoch {
            return;
        }
        if let Some(slot) = self.active_slot_exact(&g, block) {
            self.unlink_batch(&mut g, &[slot as u32]);
        }
    }

    /// Unpatch one recorded incoming link (direct branch or `IcSite`) inside
    /// arena `k` under `CodeLock`. Shared between region unlinking and direct
    /// EC stub invalidation.
    fn unpatch_incoming(&self, g: &mut Inner, k: usize, inc: Incoming) {
        let src_slot = inc.src_slot as usize;
        let Some((src_info, ic_range)) = g.arenas[k]
            .metas
            .get(src_slot)
            .map(|s| (s.info, s.ic_range()))
        else {
            return;
        };
        // SAFETY: `src_info` lives in the active arena's slab while `g` is held.
        let src_info = unsafe { &*src_info };
        let site = src_info.addr_of(inc.site_off);
        if let Some(lit_off) = inc.ic_lit_offset() {
            let lit = src_info.addr_of(lit_off);
            let off = inc.site_off;
            let ic_idx = g.arenas[k].ic_pool[ic_range.clone()]
                .iter()
                .position(|x| x.branch_off == off)
                .map(|i| ic_range.start + i);
            let (was_bypassed, disable) = ic_idx.map_or((false, false), |idx| {
                let s = &g.arenas[k].ic_pool[idx];
                (s.bypassed, s.bypassed || s.unpatches >= 1)
            });
            let next_lit = if disable { IC_DISABLED } else { 0u64 };
            // Lock-free IC unpatch order:
            // 1. Update 8-byte literal (`0` for one-time SMC re-patch, or
            //    `IC_DISABLED` for bypassed / repeated SMC churn) so no new reader takes `branch`.
            // 2. Restore `b slow_offset` at `branch` + flush I-cache.
            // 3. If already bypassed, NEVER restore `b ic_miss_stub`; if newly disabled,
            //    promote via `bypass_ic_slot`; otherwise keep `b ic_miss_stub` and record
            //    `repatch_isb_seq`.
            // SAFETY: 8-byte aligned `lit` and 4-byte `site` lie in live `src_slot`.
            unsafe {
                self.host
                    .write_code(lit as *const u8, &next_lit.to_le_bytes());
                fence(Ordering::Release);
                self.host
                    .write_code(site as *const u8, &inc.orig.to_le_bytes());
                self.host.flush_icache(site as *const u8, 4);
            }
            if let Some(idx) = ic_idx {
                let ic_slot = &mut g.arenas[k].ic_pool[idx];
                ic_slot.unpatches = ic_slot.unpatches.saturating_add(1);
                ic_slot.patched_rip = next_lit;
                ic_slot.patched_dst_slot = u32::MAX;
                ic_slot.last_miss_rip = 0;
                ic_slot.poly_misses = 0;
                ic_slot.same_miss_streak = 0;
                if disable {
                    if !was_bypassed {
                        self.bypass_ic_slot(src_info, ic_slot);
                    }
                } else {
                    let slow_site = src_info.addr_of(ic_slot.slow_site_off);
                    let b_miss_stub = ic_slot.b_miss_stub;
                    // SAFETY: `slow_site` is a 4-byte `b` instruction in live `src_slot`.
                    unsafe {
                        self.host
                            .write_code(slow_site as *const u8, &b_miss_stub.to_le_bytes());
                        self.host.flush_icache(slow_site as *const u8, 4);
                    }
                    self.shared.has_reused.store(true, Ordering::SeqCst);
                    ic_slot.repatch_isb_seq =
                        self.shared.pub_seq.fetch_add(1, Ordering::AcqRel) + 1;
                }
            }
        } else {
            // SAFETY: a patchable site in a live region of this epoch.
            unsafe {
                self.host
                    .write_code(site as *const u8, &inc.orig.to_le_bytes());
                self.host.flush_icache(site as *const u8, 4);
            }
        }
    }

    /// Batched §3.3 `unlink(R)` under `CodeLock`: restores all incoming sites
    /// and removes L2 entries first, then broadcasts a single `SeqCst` fence,
    /// L1 invalidation pass, and `W_RAS_EPOCH` bump across live threads.
    fn unlink_batch(&self, g: &mut Inner, slots: &[u32]) -> usize {
        if slots.is_empty() {
            return 0;
        }
        let k = g.active;
        let mut clear_l1: Vec<(u64, u64)> = Vec::new();
        let mut bump_ras = false;
        let mut unlinked = 0usize;
        let mut dead_hot_bytes = 0u64;
        let mut extra: Vec<u32> = Vec::new();
        let mut idx = 0usize;
        while idx < slots.len() + extra.len() {
            let slot = if idx < slots.len() {
                slots[idx]
            } else {
                extra[idx - slots.len()]
            };
            idx += 1;
            let Some(m) = g.arenas[k].metas.get_mut(slot as usize) else {
                continue;
            };
            if m.is_dead() {
                continue;
            }
            let (guest, entry, l1_host, checked, mxcsr_masks, hot_len) = {
                let info = m.info();
                (
                    info.guest,
                    info.entry,
                    info.l1_host(),
                    info.checked(),
                    info.mxcsr_masks,
                    info.end.saturating_sub(info.block()),
                )
            };
            dead_hot_bytes = dead_hot_bytes.saturating_add(hot_len);
            m.mark_dead();
            let mut cur = core::mem::replace(&mut m.incoming_head, NO_INCOMING);
            // 1. Restore incoming sites, in dead sources too (their code stays
            //    mapped until a flush): a thread still running a dead region,
            //    such as this one looping on its own link, leaves at its next
            //    exit instead of running stale code until the loop ends.
            while cur != NO_INCOMING {
                let node = g.arenas[k].incoming_pool[cur as usize];
                g.arenas[k].incoming_pool[cur as usize].next = g.arenas[k].incoming_free;
                g.arenas[k].incoming_free = cur;
                cur = node.next;
                self.unpatch_incoming(g, k, node.inc);
            }
            // 2. L2 (or unmasked side map), only while it still maps to this region.
            //    Batch L2 tombstones without per-entry fences; the single SeqCst
            //    fence after the loop orders all tombstones before L1 clear / insert.
            if mxcsr_masks == MXCSR_ALL_MASKED {
                self.l2().remove_no_fence_masked(guest, entry);
            } else if g.unmasked.get(&(guest, mxcsr_masks)) == Some(&entry) {
                g.unmasked.remove(&(guest, mxcsr_masks));
            }
            // Unmasked regions are never placed in L1; Checked ones only at
            // their inline check, and never on the RAS (no CALL: §4.1).
            if mxcsr_masks == MXCSR_ALL_MASKED
                && let Some(host) = l1_host
            {
                clear_l1.push((guest, host));
                bump_ras |= !checked;
            }
            let guest_pages = g.arenas[k].metas.get(slot as usize).map(|m| {
                let info = m.info();
                region_guest_pages(guest, info.guest_len, info.extra_spans().iter().copied())
            });
            if let Some((pages, npages)) = guest_pages {
                g.remove_by_guest_pages(slot, &pages[..npages]);
            }
            if !g.flag_deps_by_target.is_empty()
                && let Some(deps) = g.flag_deps_by_target.remove(&guest)
            {
                extra.extend(deps);
            }
            unlinked += 1;
        }
        if !clear_l1.is_empty() {
            // 3. Single inval_seq bump + fence, then clear all matching L1 entries
            //    (checking both ways of the 2-way set) and bump RAS epoch in one pass.
            fence(Ordering::SeqCst);
            self.shared.inval_seq.fetch_add(1, Ordering::SeqCst);
            let ras = if bump_ras {
                let ras = self.ras_epoch.fetch_add(1, Ordering::AcqRel) + 1;
                if ras & 0xffff == 0 {
                    self.signal_all(RAS_RESET);
                }
                ras
            } else {
                0
            };
            // SAFETY: registered states (and their L1s) stay valid until a flush after detach.
            self.each_thread(|p| unsafe {
                let l1 = l1_of(p);
                for &(guest, host) in &clear_l1 {
                    let base = l1_set_index(guest) * 2;
                    for w in 0..2 {
                        let e = &l1[base + w];
                        if e.guest.load(Ordering::SeqCst) == guest
                            && e.host.load(Ordering::Relaxed) == host
                        {
                            e.guest.store(EMPTY, Ordering::Release);
                        }
                    }
                }
                if bump_ras {
                    word(p, W_RAS_EPOCH).fetch_max(ras, Ordering::AcqRel);
                }
            });
        } else if unlinked != 0 {
            fence(Ordering::SeqCst);
        }
        if unlinked != 0 {
            self.last_unlink_ns
                .store(self.host.now_ns(), Ordering::Relaxed);
            g.epoch_dead_hot_bytes = g.epoch_dead_hot_bytes.saturating_add(dead_hot_bytes);
            g.epoch_unlinks = g.epoch_unlinks.saturating_add(unlinked as u64);
            let done = self.compactions_done.load(Ordering::Relaxed);
            if done < MAX_COMPACTIONS && self.cfg.arenas >= 2 {
                let min_hot = if done == 0 {
                    self.compact_min_hot_bytes
                } else {
                    self.compact_min_hot_bytes.saturating_mul(2)
                };
                if g.epoch_hot_bytes >= min_hot
                    && g.epoch_dead_hot_bytes.saturating_mul(2) >= g.epoch_hot_bytes
                    && g.epoch_unlinks.saturating_mul(2) >= g.arenas[k].metas.len() as u64
                {
                    self.compact_pending.store(true, Ordering::Release);
                }
            }
            self.stats
                .unlinks
                .fetch_add(unlinked as u64, Ordering::Relaxed);
        }
        unlinked
    }

    // ---- full flush (§3.6) ----

    /// Drop every translation. One flusher at a time (R2·C): a request is
    /// covered by any flush whose epoch bump comes after it; meanwhile the
    /// caller waits, acking its own flushes.
    pub fn flush(&self, t: Option<&mut Thread>) {
        let seen = self.epoch();
        self.flush_st(t.map(|t| &mut *t.state as *mut CpuState), seen)
    }

    /// Full flush from a callback that may already be in simulation without
    /// holding `&mut Thread` (e.g. `FlushInstructionCacheHeavy(NULL, 0)` during
    /// a cross-process work-list drain).
    ///
    /// # Safety
    /// When `Some`, `st` must be the calling thread's registered state.
    pub unsafe fn flush_state(&self, st: Option<*mut CpuState>) {
        let seen = self.epoch();
        self.flush_st(st, seen);
    }

    /// Flush unless the epoch already moved past `seen` (the epoch the
    /// caller saw when it found it needed one).
    fn flush_st(&self, st: Option<*mut CpuState>, seen: u64) {
        let ack = || {
            if let Some(st) = st {
                // SAFETY: callers pass their own registered state.
                unsafe { self.ack_if_flush(st) };
            }
        };
        loop {
            if self.epoch() > seen {
                return;
            }
            if self
                .flush_owner
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if self.epoch() > seen {
                    self.flush_owner.store(false, Ordering::Release);
                    return;
                }
                break;
            }
            while self.flush_owner.load(Ordering::Acquire) && self.epoch() <= seen {
                ack();
                self.host.yield_now();
            }
        }
        // Step 1, under CodeLock.
        let (e, flush_limbo_l2, switched_next) = {
            let mut g = self.lock_code(st);
            let had_st_blocks = g.st_blocks > 0;
            g.st_blocks = 0;
            let had_teb_blocks = g.teb_blocks > 0;
            g.teb_blocks = 0;
            g.epoch_hot_bytes = 0;
            g.epoch_dead_hot_bytes = 0;
            g.epoch_unlinks = 0;
            self.compact_pending.store(false, Ordering::Release);
            let old = g.active;
            g.retired.push(old);
            g.arenas[old].clear_control();
            let old_slab = core::mem::take(&mut g.arenas[old].slab);
            if !old_slab.is_empty() {
                g.limbo_slabs.push(old_slab);
            }
            let next = g.free.pop().unwrap_or(old);
            g.active = next;
            let a = &mut g.arenas[next];
            a.restart(self.cfg.arena_size);
            self.index.arenas[next].restart_windows();
            a.reused = a.ever_used;
            if a.reused {
                self.shared.has_reused.store(true, Ordering::Release);
            }
            a.ever_used = true;
            g.clear_by_guest();
            g.flag_deps_by_target.clear();
            g.ro_deps_by_page.clear();
            g.ro_blocks_by_mod.clear();
            g.ro_blocks_legacy.clear();
            if self.cfg.smc {
                let mut pg = self.pages.lock_with(|| {});
                for rec in pg.values_mut() {
                    rec.code_lines = 0;
                    rec.patched_lines = 0;
                    rec.fresh_buckets = 0;
                    rec.fresh_count = 0;
                }
            }
            g.unmasked.clear();
            g.native_stubs.clear();
            for stub in g.direct_ec_stubs.values_mut() {
                if stub.arena == old as u16 {
                    stub.incoming.clear();
                }
            }
            g.branch_veneers.clear();
            g.mxcsr_veneers.clear();
            // Snapshot every L2 table already retired BEFORE publishing the new
            // epoch and signaling `FLUSH` so step 5 frees ONLY this snapshot and
            // no thread racing on a stale `FLUSH` bit can ack epoch `e` before
            // `shared.l2` already points to `fresh`.
            let mut flush_limbo_l2 = core::mem::take(&mut g.limbo_l2);
            flush_limbo_l2.extend(core::mem::take(&mut g.limbo_l2_pending));
            let fresh = Box::into_raw(Box::new(Table::new(self.cfg.l2_log2)));
            let old_l2 = self.shared.l2.swap(fresh, Ordering::AcqRel);
            flush_limbo_l2.push(old_l2);
            self.has_limbo_l2.store(false, Ordering::Release);
            let e = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
            if had_st_blocks {
                g.retired_st_epoch = e;
            }
            if had_teb_blocks {
                g.retired_teb_epoch = e;
            }
            self.signal_all(FLUSH);
            (e, flush_limbo_l2, (next != old).then_some(next))
        };
        if let Some(next) = switched_next {
            // Advise band 0 of the freshly activated arena before first write.
            self.maybe_advise_huge_code(next, 0);
        }
        if self.cfg.disk_cache {
            let retired = {
                let mut d = self.cold.disk.lock_with(|| {});
                d.reset_loaded_after_flush();
                if !d.has_lazy_exec() {
                    self.has_lazy_exec.store(false, Ordering::Release);
                }
                d.take_retired_lazy()
            };
            if !retired.is_empty() {
                self.drain_retired_bufs(retired, false);
            }
        }
        // Step 2.
        match self.barrier {
            BarrierMode::Membarrier => self.host.process_barrier(),
            BarrierMode::Fence => fence(Ordering::SeqCst),
        }
        // Step 3: ack ourselves, then wait for everyone else in simulation.
        ack();
        loop {
            let mut pending = false;
            // SAFETY: registered states stay valid until a flush after detach.
            self.each_thread(|p| unsafe {
                if Some(p) != st
                    && word(p, W_IN_SIM).load(Ordering::Acquire) != 0
                    && word(p, W_ACK_EPOCH).load(Ordering::Acquire) < e
                {
                    pending = true;
                }
            });
            if !pending {
                break;
            }
            ack();
            self.host.yield_now();
        }
        self.completed_epoch.fetch_max(e, Ordering::Release);
        // Step 5.
        {
            let mut g = self.lock_code(st);
            let mut to_discard = Vec::new();
            for k in core::mem::take(&mut g.retired) {
                if k != g.active {
                    // Chunks stay allocated for the arena's next round; publish
                    // empty index BEFORE freeing `limbo_slabs` below so late
                    // readers see an empty index, never freed memory.
                    self.index.arenas[k].publish(0);
                    let ec_mask = self.island_ec_inited[k].load(Ordering::Acquire);
                    // Preserve `island_inited` bits for islands whose persistent EC
                    // header prefix `[island_start, island_start + PERSIST_EC_BYTES)`
                    // is kept mapped across flushes.
                    self.island_inited[k].fetch_and(ec_mask, Ordering::Release);
                    to_discard.push((k, self.arena_base(k), ec_mask));
                }
            }
            g.limbo_slabs.clear();
            let limbo_threads = core::mem::take(&mut g.limbo_threads);
            // Drop physical pages of retired arenas before handing them back to
            // `g.free`: keeps JIT RSS bounded to one active arena on Linux/Android.
            drop(g);
            for t in flush_limbo_l2 {
                // SAFETY: captured in Step 1 before `signal_all(FLUSH)`, and
                // every thread in simulation has now acked epoch `e`.
                drop(unsafe { Box::from_raw(t) });
            }
            for mut lt in limbo_threads {
                // SAFETY: all threads acked past the flush epoch; `lt` is unreferenced.
                unsafe { lt.free_ras(&self.host) };
            }
            for &(k, base, ec_mask) in &to_discard {
                if let Some(slot) = self.arena_thp_end.get(k) {
                    slot.store(0, Ordering::Release);
                }
                if ec_mask == 0 {
                    // SAFETY: all threads acked past the flush epoch; arena `k` is not
                    // yet in `g.free` so no thread can execute or allocate from it.
                    unsafe {
                        self.host
                            .discard_code(base as *const u8, self.cfg.arena_size)
                    };
                } else {
                    // Skip each EC-initialized island's persistent 256 KiB prefix so
                    // direct EC stubs stay mapped across `W_IN_SIM = 0` and SEH unwind.
                    let mut pos = 0usize;
                    for idx in 0..island_count(self.cfg.arena_size).min(32) {
                        if ec_mask & (1u32 << idx) == 0 {
                            continue;
                        }
                        let (start, _) = island_range(idx, self.cfg.arena_size);
                        if start > pos {
                            // SAFETY: retired arena segment outside persistent EC band.
                            unsafe {
                                self.host
                                    .discard_code((base + pos as u64) as *const u8, start - pos)
                            };
                        }
                        pos = (start + PERSIST_EC_BYTES).min(self.cfg.arena_size);
                    }
                    if pos < self.cfg.arena_size {
                        // SAFETY: trailing retired arena segment outside persistent EC bands.
                        unsafe {
                            self.host.discard_code(
                                (base + pos as u64) as *const u8,
                                self.cfg.arena_size - pos,
                            )
                        };
                    }
                }
            }
            if !to_discard.is_empty() {
                let mut g = self.lock_code(st);
                for (k, _, _) in to_discard {
                    g.free.push(k);
                }
            }
        }
        self.stats.flushes.fetch_add(1, Ordering::Relaxed);
        self.flush_owner.store(false, Ordering::Release);
    }
}

/// Disk-cache loads stop once the active arena is half full, so cached code
/// (up to `MAX_MODULE_CACHE_BYTES` per module) never fills it by itself: the
/// next compile would flush everything just loaded and recompile it. `used`
/// is the arena's hot bump offset, which runs ahead of its cold parts.
fn disk_load_fits(used: usize, need: usize, arena_size: usize) -> bool {
    used.saturating_add(need) <= arena_size / 2
}

/// RAII lock guard returned by [`Cache::quiesce_for_fork`].
///
/// Holds all cache spinlocks across `fork()` in canonical lock order
/// (`disk_io` -> `thread_lock` -> `code` -> `pages` -> `checked_set` -> `disk`).
/// Drop in the parent to release; call [`Self::after_fork_child`] in the child
/// to prune dead parent threads and reset inherited `.armorcache` staging state.
pub struct ForkGuard<'a, H: Host> {
    cache: &'a Cache<H>,
    _disk_io: Guard<'a, ()>,
    _thread_lock: Guard<'a, ()>,
    _code: Guard<'a, Box<Inner>>,
    _pages: Guard<'a, BTreeMap<u64, PageRec>>,
    _checked_set: Guard<'a, BTreeSet<u64>>,
    disk: Guard<'a, crate::diskcache::DiskCacheTable>,
}

impl<H: Host> core::fmt::Debug for ForkGuard<'_, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ForkGuard").finish_non_exhaustive()
    }
}

impl<H: Host> ForkGuard<'_, H> {
    /// Clean up inherited multi-thread and disk-cache state in the child
    /// process immediately after `fork()`, keeping only `keep_st` registered
    /// in [`Cache::threads`] so future flushes never wait on dead parent
    /// threads.
    ///
    /// # Safety
    /// Must only be called in the newly forked child process (single-threaded)
    /// with `keep_st` pointing to the surviving thread's `CpuState`.
    pub unsafe fn after_fork_child(mut self, keep_st: *mut CpuState) {
        self.disk.reset_after_fork();
        let mut hi = 0usize;
        for (idx, slot) in self.cache.threads.iter().enumerate() {
            let p = slot.load(Ordering::Relaxed);
            if p == keep_st {
                hi = idx + 1;
            } else if !p.is_null() {
                slot.store(core::ptr::null_mut(), Ordering::Relaxed);
            }
        }
        self.cache.threads_hi.store(hi, Ordering::Relaxed);
        self.cache.each_thread_readers.store(0, Ordering::Relaxed);
        self.cache.flush_owner.store(false, Ordering::Relaxed);
        self.cache.l2_reclaim_owner.store(false, Ordering::Relaxed);
        for rec in self._pages.values_mut() {
            rec.protect_pending = 0;
            rec.generation += 1;
        }
        self.cache.cold.pending_protects.lock_with(|| {}).clear();
        self.cache
            .has_pending_protects
            .store(false, Ordering::Relaxed);
    }
}

impl<H: Host> Drop for Cache<H> {
    fn drop(&mut self) {
        let mut g = self.code.lock_with(|| {});
        for &t in g.limbo_l2.iter().chain(g.limbo_l2_pending.iter()) {
            // SAFETY: owned tables, no readers left (the cache is going away).
            drop(unsafe { Box::from_raw(t) });
        }
        let limbo_threads = core::mem::take(&mut g.limbo_threads);
        drop(g);
        let free_threads = core::mem::take(&mut *self.cold.free_threads.lock_with(|| {}));
        for mut t in limbo_threads.into_iter().chain(free_threads) {
            // SAFETY: cache is dropping; no readers remain.
            unsafe { t.free_ras(&self.host) };
        }
        // SAFETY: as above.
        drop(unsafe { Box::from_raw(self.shared.l2.load(Ordering::Acquire)) });
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn disk_loads_leave_half_the_arena_for_compiles() {
        let arena = 128 << 20;
        assert!(disk_load_fits(0, 4096, arena));
        assert!(disk_load_fits((64 << 20) - 4096, 4096, arena));
        assert!(!disk_load_fits((64 << 20) - 4095, 4096, arena));
        // A 128 MiB module cache loads at most half of a 128 MiB arena.
        assert!(!disk_load_fits(64 << 20, 1, arena));
        assert!(!disk_load_fits(usize::MAX, 1, arena));
    }

    /// 16-aligned fake block addresses `base + 16 * (i + 1)`.
    fn fake(base: u64, i: usize) -> u64 {
        base + 16 * (i as u64 + 1)
    }

    #[test]
    fn arena_index_allocates_chunks_on_demand() {
        let base = 0x7000_0000_0000;
        let ix = ArenaIndex::new(base, 524_288, 32 << 20);
        assert_eq!(ix.chunks.len(), 32);
        assert_eq!(ix.allocated_chunks(), 0);
        assert_eq!(ix.find(0, base + 100), None);
        ix.store(0, fake(base, 0), core::ptr::null());
        ix.publish(1);
        assert_eq!(ix.allocated_chunks(), 1);
        ix.store(1, fake(base, 1), core::ptr::null());
        ix.publish(2);
        assert_eq!(ix.allocated_chunks(), 1);
        // A fresh cache's unused arena stays empty.
        let c = ArenaIndex::new(base, 16, 32 << 20);
        assert_eq!((c.chunks.len(), c.allocated_chunks()), (1, 0));
    }

    #[test]
    fn arena_index_searches_across_chunk_boundaries() {
        let base = 0x7000_0000_0000;
        let n = 3 * CHUNK_SLOTS + 5;
        let ix = ArenaIndex::new(base, n + 10, 32 << 20);
        for i in 0..n {
            ix.store(i, fake(base, i), core::ptr::null());
        }
        ix.publish(n);
        assert_eq!(ix.allocated_chunks(), 4);
        let len = ix.len.load(Ordering::Acquire);
        let edges = [
            0,
            1,
            CHUNK_SLOTS - 1,
            CHUNK_SLOTS,
            CHUNK_SLOTS + 1,
            2 * CHUNK_SLOTS - 1,
            2 * CHUNK_SLOTS,
            3 * CHUNK_SLOTS - 1,
            3 * CHUNK_SLOTS,
            n - 1,
        ];
        for i in edges {
            assert_eq!(ix.start(i), fake(base, i));
            assert_eq!(ix.find(len, fake(base, i)), Some(i), "exact {i}");
            assert_eq!(ix.find(len, fake(base, i) + 15), Some(i), "inside {i}");
        }
        assert_eq!(ix.find(len, fake(base, 0) - 1), None);
        assert_eq!(ix.find(len, u64::MAX), Some(n - 1));
        // Bounded search (the lock-held path) ignores later slots.
        assert_eq!(ix.find(CHUNK_SLOTS, u64::MAX), Some(CHUNK_SLOTS - 1));
    }

    #[test]
    fn arena_index_flush_reuse_and_drop() {
        let base = 0x7000_0000_0000;
        let ix = ArenaIndex::new(base, 2 * CHUNK_SLOTS, 32 << 20);
        for i in 0..CHUNK_SLOTS + 1 {
            ix.store(i, fake(base, i), core::ptr::null());
        }
        ix.publish(CHUNK_SLOTS + 1);
        assert_eq!(ix.allocated_chunks(), 2);
        // Flush: empty to readers, chunks kept for the next round.
        ix.publish(0);
        assert_eq!(ix.find(ix.len.load(Ordering::Acquire), u64::MAX), None);
        assert_eq!(ix.allocated_chunks(), 2);
        // Reuse overwrites the old entries.
        for i in 0..3 {
            ix.store(i, base + 0x1000 + 32 * i as u64, core::ptr::null());
        }
        ix.publish(3);
        assert_eq!(ix.find(3, base + 0x1000 + 40), Some(1));
        assert_eq!(ix.allocated_chunks(), 2);
        // Drop frees both chunks (checked by Miri/ASan; here: no panic).
        drop(ix);
    }

    #[test]
    fn index_arena_offsets_use_u32() {
        assert_eq!(core::mem::size_of::<AtomicU32>(), 4);
        assert_eq!(CHUNK_SLOTS * 4, 64 << 10);
    }

    /// Per-region metadata stays compact (100k+ live regions in big games).
    #[test]
    fn region_metadata_sizes() {
        use core::mem::size_of;
        assert_eq!(size_of::<RegionInfo>(), 64);
        assert_eq!(size_of::<Meta>(), 24);
        assert_eq!(size_of::<Incoming>(), 16);
        assert_eq!(size_of::<IncomingNode>(), 20);
        assert_eq!(size_of::<Site>(), 8);
        assert_eq!(size_of::<(u16, u16)>(), 4);
        assert_eq!(size_of::<(u32, u32)>(), 8);

        let mut slab = MetaSlab::default();
        let ptr = slab.alloc_region(&RegionSpec {
            guest: 0x1000,
            guest_len: 8,
            entry: 0x100,
            end: 0x200,
            cold: 0x200,
            cold_len: 0,
            pub_seq: 0x12_3456_789a,
            reused: true,
            checked: false,
            inline_check: false,
            has_call: false,
            uses_fp: false,
            pure_x87: false,
            skip_l1_poll: false,
            has_xpwl: true,
            sets_mxcsr: false,
            immutable: true,
            mxcsr_masks: MXCSR_ALL_MASKED,
            entry_flags_live: 0x3f,
            extra_spans: &[],
            guest_bytes: &[],
            pcs: &[(0, 0x1000), (8, 0x1003)],
            faults: &[(8, 16)],
        });
        // SAFETY: `ptr` lives in `slab` until `slab` drops at end of test.
        let info = unsafe { &*ptr };
        assert!(!info.wide_tables());
        assert_eq!(info.inst_count(), 2);
        assert_eq!(info.guest_pc_at(0x100), Some(0x1000));
        assert_eq!(info.guest_pc_at(0x10c), Some(0x1003));
        assert_eq!(info.fault_stub(0x108), Some(0x110));
        assert_eq!(info.fault_stub(0x10c), None);
        assert_eq!(info.pub_seq_reused(), (0x12_3456_789a, true));
    }

    #[test]
    fn tso_checked_slow_path_guest_pc_and_inst_count() {
        use armor_core::policy::{AddrRange, Policy, PolicyHints};
        use armor_core::{Features, Mode, Scratch, translate_with_scratch};

        let pc = 0x1_8000_65e1u64;
        let nu = [AddrRange::new(pc, pc + 0x100)];
        let hints = PolicyHints {
            no_unwind_ranges: &nu,
            ..PolicyHints::EMPTY
        };
        let mut scratch = Scratch::new();

        // (a) Multi-instruction region with a sunk cold arm containing nested
        // `TsoChecked` load (`pc + 4`) and store (`pc + 7`), followed by hot
        // instructions (`pc + 15`, `pc + 18`): every fault point — both fast
        // and out-of-line slow paths — must resolve via `guest_pc_at` to its
        // exact faulting guest PC.
        #[rustfmt::skip]
        let sunk_x64: &[u8] = &[
            0x85, 0xc0,                   // +0:  test eax, eax
            0x75, 0x0b,                   // +2:  jnz +11 -> +15
            0x48, 0x8b, 0x0b,             // +4:  mov rcx, [rbx]  (TsoChecked load in sunk arm)
            0x48, 0x89, 0x0a,             // +7:  mov [rdx], rcx  (TsoChecked store in sunk arm)
            0xe8, 0x00, 0x01, 0x00, 0x00, // +10: call +0x100
            0x83, 0xc0, 0x01,             // +15: add eax, 1
            0xc3,                         // +18: ret
        ];
        // Also test a hot `TsoChecked` load (`pc + 0`) followed by a second
        // instruction (`pc + 3`) so the slow path sits after `pc + 3` in code.
        #[rustfmt::skip]
        let hot_x64: &[u8] = &[
            0x48, 0x8b, 0x03, // +0: mov rax, [rbx] (TsoChecked)
            0x48, 0x89, 0x01, // +3: mov [rcx], rax (TsoChecked)
            0xc3,             // +6: ret
        ];

        let mut slab = MetaSlab::default();
        for (name, bytes, load_pc, store_pc, call_pc, ret_pc, expect_insts) in [
            (
                "sunk_arm",
                sunk_x64,
                pc + 4,
                pc + 7,
                Some(pc + 10),
                pc + 18,
                7usize,
            ),
            ("hot_checked", hot_x64, pc, pc + 3, None, pc + 6, 3usize),
        ] {
            for lse2 in [false, true] {
                let opts = Options {
                    mode: Mode::X64,
                    policy: Policy::Strict,
                    features: Features {
                        lse2,
                        ..Features::MODERN
                    },
                    indirect_ic: true,
                    inline_ras: true,
                    inline_ras_push: true,
                    ..Options::default()
                };
                let c = translate_with_scratch(&mut scratch, bytes, pc, &opts, &|_| false, &hints)
                    .unwrap();
                let hot = c.hot() as u64;
                let cold_len = (c.code.len() - c.hot()) as u32;
                assert!(cold_len > 0, "{name} lse2={lse2}: expected cold code");
                let entry = 0x10_0000u64;
                let cold = entry + 0x4000; // split hot/cold layout
                let ptr = slab.alloc_region(&RegionSpec {
                    guest: pc,
                    guest_len: c.guest_len,
                    entry,
                    end: entry + hot,
                    cold,
                    cold_len,
                    pub_seq: 1,
                    reused: false,
                    checked: false,
                    inline_check: false,
                    has_call: false,
                    uses_fp: false,
                    pure_x87: false,
                    skip_l1_poll: false,
                    has_xpwl: true,
                    sets_mxcsr: false,
                    immutable: true,
                    mxcsr_masks: MXCSR_ALL_MASKED,
                    entry_flags_live: 0x3f,
                    extra_spans: &[],
                    guest_bytes: &[],
                    pcs: &c.pcs,
                    faults: &c.faults,
                });
                // SAFETY: `ptr` lives in `slab` for the duration of the test.
                let info = unsafe { &*ptr };
                assert_eq!(
                    info.inst_count(),
                    expect_insts,
                    "{name} lse2={lse2}: inst_count must count distinct guest instructions"
                );
                let mut load_faults = 0usize;
                let mut store_faults = 0usize;
                let mut cold_load_faults = 0usize;
                let mut cold_store_faults = 0usize;
                for &(at, _) in &c.faults {
                    let i = at as usize;
                    let w = u32::from_le_bytes([
                        c.code[i],
                        c.code[i + 1],
                        c.code[i + 2],
                        c.code[i + 3],
                    ]);
                    let host_pc = info.addr_of(at);
                    let got = info.guest_pc_at(host_pc);
                    let in_cold = u64::from(at) >= hot;
                    if is_pure_load(w) {
                        if got == Some(load_pc) {
                            load_faults += 1;
                            if in_cold {
                                cold_load_faults += 1;
                            }
                        } else {
                            assert_eq!(
                                got,
                                Some(ret_pc),
                                "{name} lse2={lse2}: load fault at off={at:#x} mapped to {got:#x?}, want {load_pc:#x} or {ret_pc:#x}"
                            );
                        }
                    } else if got == Some(store_pc) {
                        store_faults += 1;
                        if in_cold {
                            cold_store_faults += 1;
                        }
                    } else {
                        assert_eq!(
                            got, call_pc,
                            "{name} lse2={lse2}: store fault at off={at:#x} mapped to {got:#x?}, want {store_pc:#x} or {call_pc:#x?}"
                        );
                    }
                }
                // Both `TsoChecked` load and store emit fast + out-of-line slow fault points.
                assert!(
                    load_faults >= 2,
                    "{name} lse2={lse2}: expected fast+slow load faults"
                );
                assert!(
                    store_faults >= 2,
                    "{name} lse2={lse2}: expected fast+slow store faults"
                );
                assert!(
                    cold_load_faults >= 1,
                    "{name} lse2={lse2}: expected cold slow-path load fault"
                );
                assert!(
                    cold_store_faults >= 1,
                    "{name} lse2={lse2}: expected cold slow-path store fault"
                );
            }
        }

        // (b) Single-instruction `TsoChecked` regions: `inst_count()` MUST remain 1
        // (never 2 despite out-of-line slow-path `pcs` entry) and `first_write_before_end`
        // MUST return `None` (never infinite-loop recompiling a Checked single-inst store).
        let single_load: &[u8] = &[0x48, 0x8b, 0x03]; // mov rax, [rbx]
        let single_store: &[u8] = &[0x48, 0x89, 0x01]; // mov [rcx], rax
        let load_then_store: &[u8] = &[0x48, 0x8b, 0x03, 0x48, 0x89, 0x01];
        let store_then_load: &[u8] = &[0x48, 0x89, 0x01, 0x48, 0x8b, 0x03];

        for (name, bytes) in [("single_load", single_load), ("single_store", single_store)] {
            let opts = Options {
                mode: Mode::X64,
                policy: Policy::Strict,
                max_insts: 1,
                ..Options::default()
            };
            let c =
                translate_with_scratch(&mut scratch, bytes, pc, &opts, &|_| false, &hints).unwrap();
            assert_eq!(c.guest_insts, 1);
            assert!(
                c.pcs.len() >= 2,
                "{name}: expected hot + out-of-line slow-path pcs entries"
            );
            assert_eq!(
                first_write_before_end(&c),
                None,
                "{name}: 1-inst region must not trigger first_write_before_end cutoff"
            );
            let hot = c.hot() as u64;
            let ptr = slab.alloc_region(&RegionSpec {
                guest: pc,
                guest_len: c.guest_len,
                entry: 0x20_0000,
                end: 0x20_0000 + hot,
                cold: 0x20_0000 + hot,
                cold_len: (c.code.len() - c.hot()) as u32,
                pub_seq: 2,
                reused: false,
                checked: false,
                inline_check: false,
                has_call: false,
                uses_fp: false,
                pure_x87: false,
                skip_l1_poll: false,
                has_xpwl: true,
                sets_mxcsr: false,
                immutable: true,
                mxcsr_masks: MXCSR_ALL_MASKED,
                entry_flags_live: 0x3f,
                extra_spans: &[],
                guest_bytes: &[],
                pcs: &c.pcs,
                faults: &c.faults,
            });
            // SAFETY: `ptr` lives in `slab` for the duration of the test.
            let info = unsafe { &*ptr };
            assert_eq!(
                info.inst_count(),
                1,
                "{name}: 1-inst region must report inst_count() == 1"
            );
            for &(at, _) in &c.faults {
                assert_eq!(info.guest_pc_at(info.addr_of(at)), Some(pc));
            }
        }

        // Verify `first_write_before_end` on 2-inst `TsoChecked` regions.
        let opts2 = Options {
            mode: Mode::X64,
            policy: Policy::Strict,
            max_insts: 2,
            ..Options::default()
        };
        let c_ls = translate_with_scratch(
            &mut scratch,
            load_then_store,
            pc,
            &opts2,
            &|_| false,
            &hints,
        )
        .unwrap();
        assert_eq!(c_ls.guest_insts, 2);
        assert_eq!(
            first_write_before_end(&c_ls),
            None,
            "store on the last instruction must not be cut"
        );
        let c_sl = translate_with_scratch(
            &mut scratch,
            store_then_load,
            pc,
            &opts2,
            &|_| false,
            &hints,
        )
        .unwrap();
        assert_eq!(c_sl.guest_insts, 2);
        assert_eq!(
            first_write_before_end(&c_sl),
            Some(1),
            "store on instruction 0 of 2 must cut to max_insts=1"
        );
    }

    #[test]
    fn meta_slab_compact_wide_multichunk_and_flush_reclaim() {
        let mut slab = MetaSlab::default();
        let mut ptrs = Vec::new();
        // 1. Compact (u16, u16) region with Checked guest_bytes, including host PC > u16::MAX
        //    when all instruction start offsets still fit in u16.
        let src_bytes = [0x90u8, 0x48, 0x89, 0xd8, 0xc3];
        let p_compact = slab.alloc_region(&RegionSpec {
            guest: 0x40_0000,
            guest_len: 5,
            entry: 0x1_0000,
            end: 0x2_0100,
            // Cold code right after the hot code: offsets past `end` map there.
            cold: 0x2_0100,
            cold_len: 0x2000,
            pub_seq: 1,
            reused: false,
            checked: true,
            inline_check: false,
            has_call: true,
            uses_fp: true,
            pure_x87: false,
            skip_l1_poll: false,
            has_xpwl: true,
            sets_mxcsr: false,
            immutable: true,
            mxcsr_masks: MXCSR_ALL_MASKED,
            entry_flags_live: 0x3f,
            extra_spans: &[],
            guest_bytes: &src_bytes,
            pcs: &[(0, 0x40_0000), (65_532, 0x40_0004)],
            faults: &[(12, 40), (65_532, 65_535)],
        });
        // SAFETY: `p_compact` lives in `slab`.
        let r_compact = unsafe { &*p_compact };
        assert!(!r_compact.wide_tables());
        assert!(r_compact.checked() && r_compact.has_call() && r_compact.uses_fp());
        assert!(!r_compact.sets_mxcsr());
        assert_eq!(r_compact.guest_bytes(), &src_bytes);
        assert_eq!(r_compact.guest_pc_at(0x1_0000), Some(0x40_0000));
        assert_eq!(r_compact.guest_pc_at(0x1_0000 + 65_532), Some(0x40_0004));
        assert_eq!(r_compact.guest_pc_at(0x1_0000 + 70_000), Some(0x40_0004));
        assert_eq!(r_compact.fault_stub(0x1_0000 + 12), Some(0x1_0000 + 40));
        assert_eq!(
            r_compact.fault_stub(0x1_0000 + 65_532),
            Some(0x1_0000 + 65_535)
        );
        assert_eq!(r_compact.fault_stub(0x1_0000 + 70_000), None);
        ptrs.push((p_compact, 0x40_0000u64, false));

        // 2. Wide (u32, u32) fallback region with > 64 KiB host offsets.
        let wide_bytes = [0xccu8; 16];
        let p_wide = slab.alloc_region(&RegionSpec {
            guest: 0x50_0000,
            guest_len: 16,
            entry: 0x2_0000,
            end: 0x3_8000,
            cold: 0x3_8000,
            cold_len: 0,
            pub_seq: 2,
            reused: false,
            checked: true,
            inline_check: false,
            has_call: false,
            uses_fp: false,
            pure_x87: false,
            skip_l1_poll: false,
            has_xpwl: true,
            sets_mxcsr: true,
            immutable: true,
            mxcsr_masks: 0x15,
            entry_flags_live: 0x3f,
            extra_spans: &[],
            guest_bytes: &wide_bytes,
            pcs: &[(0, 0x50_0000), (70_000, 0x50_0008), (90_000, 0x50_000f)],
            faults: &[(70_004, 92_000)],
        });
        // SAFETY: `p_wide` lives in `slab`.
        let r_wide = unsafe { &*p_wide };
        assert!(r_wide.wide_tables());
        assert!(r_wide.sets_mxcsr());
        assert_eq!(r_wide.mxcsr_masks, 0x15);
        assert_eq!(r_wide.guest_bytes(), &wide_bytes);
        assert_eq!(r_wide.guest_pc_at(0x2_0000 + 70_004), Some(0x50_0008));
        assert_eq!(r_wide.guest_pc_at(0x2_0000 + 91_000), Some(0x50_000f));
        assert_eq!(
            r_wide.fault_stub(0x2_0000 + 70_004),
            Some(0x2_0000 + 92_000)
        );
        ptrs.push((p_wide, 0x50_0000u64, true));

        // 3. Multi-chunk growth across 16 KiB -> 64 KiB -> 256 KiB boundaries:
        //    all earlier pointers must remain valid and intact.
        for i in 0..1500u64 {
            let guest = 0x60_0000 + i * 16;
            let pcs = [
                (0, guest),
                (16, guest + 4),
                (32, guest + 8),
                (48, guest + 12),
            ];
            let faults = [(16, 64), (32, 80)];
            let p = slab.alloc_region(&RegionSpec {
                guest,
                guest_len: 16,
                entry: 0x10_0000 + i * 128,
                end: 0x10_0000 + i * 128 + 128,
                cold: 0x10_0000 + i * 128 + 128,
                cold_len: 0,
                pub_seq: i + 3,
                reused: false,
                checked: false,
                inline_check: false,
                has_call: false,
                uses_fp: false,
                pure_x87: false,
                skip_l1_poll: false,
                has_xpwl: true,
                sets_mxcsr: false,
                immutable: true,
                mxcsr_masks: MXCSR_ALL_MASKED,
                entry_flags_live: 0x3f,
                extra_spans: &[],
                guest_bytes: &[],
                pcs: &pcs,
                faults: &faults,
            });
            ptrs.push((p, guest, false));
        }
        assert!(
            slab.chunks.len() >= 3,
            "expected multi-chunk growth, got {} chunks",
            slab.chunks.len()
        );
        for &(p, guest, expect_wide) in &ptrs {
            // SAFETY: every chunk stays alive until `slab` drops.
            let info = unsafe { &*p };
            assert_eq!(info.guest, guest);
            assert_eq!(info.wide_tables(), expect_wide);
            assert_eq!(info.guest_pc_at(info.entry), Some(guest));
        }

        // 4. Bulk drop across Cache::flush and arena reuse.
        let c = clock_cache();
        let code = [0xb8u8, 1, 0, 0, 0, 0xc3];
        for round in 0..3u64 {
            {
                let mut g = c.lock_code(None);
                let k = g.active;
                assert!(g.arenas[k].metas.is_empty());
                assert!(g.arenas[k].slab.is_empty());
                for off in 0..8u64 {
                    let pc = 0x2000 + round * 0x100 + off * 16;
                    let mut tr = armor_core::translate(&code, pc, &Options::default()).unwrap();
                    let place = c
                        .alloc(&mut g, region_bytes(&tr, false, false, true, false))
                        .unwrap();
                    c.publish(
                        &mut g,
                        place,
                        pc,
                        &mut tr,
                        false,
                        true,
                        false,
                        false,
                        false,
                        MXCSR_ALL_MASKED,
                        false,
                        &[],
                        false,
                    );
                }
                assert_eq!(g.arenas[k].metas.len(), 8);
                assert!(!g.arenas[k].slab.is_empty());
            }
            c.flush(None);
            let g = c.lock_code(None);
            assert!(g.limbo_slabs.is_empty());
            assert!(g.arenas[g.active].metas.is_empty());
            assert!(g.arenas[g.active].slab.is_empty());
        }
    }
    use armor_core::backend::a64::{AtOp, Inst, MSz, PReg};

    #[test]
    fn classifies_loads_and_writes_for_checked_pages() {
        let enc = |i: Inst<PReg>| i.encode(0, &|_| 0).unwrap();
        for sz in [MSz::B, MSz::H, MSz::W, MSz::X] {
            for acq in [false, true] {
                assert!(is_pure_load(enc(Inst::Ld {
                    sz,
                    rt: PReg::x(1),
                    rn: PReg::x(2),
                    off: 0,
                    acq,
                })));
                assert!(!is_pure_load(enc(Inst::St {
                    sz,
                    rt: PReg::x(1),
                    rn: PReg::x(2),
                    off: 0,
                    rel: acq,
                })));
            }
            assert!(is_pure_load(enc(Inst::LdAcq {
                sz,
                rt: PReg::x(1),
                rn: PReg::x(2),
                rcpc: true,
            })));
            assert!(is_pure_load(enc(Inst::LdAcq {
                sz,
                rt: PReg::x(1),
                rn: PReg::x(2),
                rcpc: false,
            })));
            assert!(!is_pure_load(enc(Inst::StRel {
                sz,
                rt: PReg::x(1),
                rn: PReg::x(2),
            })));
            assert!(!is_pure_load(enc(Inst::Atomic {
                op: AtOp::Add,
                sz,
                rs: PReg::x(1),
                rt: PReg::x(2),
                rn: PReg::x(3),
            })));
            assert!(!is_pure_load(enc(Inst::Casal {
                sz,
                rs: PReg::x(1),
                rt: PReg::x(2),
                rn: PReg::x(3),
            })));
        }
        assert!(is_pure_load(enc(Inst::LdQ {
            rt: PReg::v(0),
            rn: PReg::x(2),
            off: 0,
        })));
        assert!(!is_pure_load(enc(Inst::StQ {
            rt: PReg::v(0),
            rn: PReg::x(2),
            off: 0,
        })));
        assert!(is_pure_load(enc(Inst::Ldaxp {
            rt: PReg::x(0),
            rt2: PReg::x(1),
            rn: PReg::x(2),
        })));
        assert!(!is_pure_load(enc(Inst::Stlxp {
            rs: PReg::x(3),
            rt: PReg::x(0),
            rt2: PReg::x(1),
            rn: PReg::x(2),
        })));
    }

    #[test]
    fn detects_call_glue_in_compiled_regions() {
        let direct =
            armor_core::translate(&[0xe8, 0, 0, 0, 0], 0x1000, &Options::default()).unwrap();
        let indirect = armor_core::translate(&[0xff, 0xd0], 0x1000, &Options::default()).unwrap();
        let plain =
            armor_core::translate(&[0xb8, 1, 0, 0, 0, 0xc3], 0x1000, &Options::default()).unwrap();
        assert!(has_call_glue(&direct.code));
        assert!(has_call_glue(&indirect.code));
        assert!(!has_call_glue(&plain.code));
    }

    #[test]
    fn classifies_fp_and_integer_regions_for_lazy_fpcr() {
        let int_only = armor_core::translate(
            &[0x48, 0x01, 0xd8, 0x48, 0x89, 0x01, 0xc3],
            0x1000,
            &Options::default(),
        )
        .unwrap();
        let mem_int = armor_core::translate(
            &[0x8b, 0x01, 0x01, 0xd0, 0x89, 0x02, 0xc3],
            0x1000,
            &Options::default(),
        )
        .unwrap();
        // Pure-integer SSE/NEON: pxor, paddd, pshufb, movdqu load+store, movq GPR<->XMM, movq XMM<-XMM, pslld.
        let int_simd = armor_core::translate(
            &[
                0x66, 0x0f, 0xef, 0xc0, // pxor xmm0, xmm0
                0xf3, 0x0f, 0x6f, 0x0e, // movdqu xmm1, [rsi]
                0x66, 0x0f, 0xfe, 0xc1, // paddd xmm0, xmm1
                0x66, 0x0f, 0x38, 0x00, 0xc1, // pshufb xmm0, xmm1
                0x66, 0x0f, 0x72, 0xf0, 0x03, // pslld xmm0, 3
                0x66, 0x48, 0x0f, 0x6e, 0xd0, // movq xmm2, rax
                0x66, 0x48, 0x0f, 0x7e, 0xc0, // movq rax, xmm0
                0xf3, 0x0f, 0x7e, 0xd8, // movq xmm3, xmm0
                0xf3, 0x0f, 0x7f, 0x07, // movdqu [rdi], xmm0
                0xc3,
            ],
            0x1000,
            &Options::default(),
        )
        .unwrap();
        let addss =
            armor_core::translate(&[0xf3, 0x0f, 0x58, 0xc1, 0xc3], 0x1000, &Options::default())
                .unwrap();
        let addps =
            armor_core::translate(&[0x0f, 0x58, 0xc1, 0xc3], 0x1000, &Options::default()).unwrap();
        let sqrtpd =
            armor_core::translate(&[0x66, 0x0f, 0x51, 0xc1, 0xc3], 0x1000, &Options::default())
                .unwrap();
        let cvtps2pd =
            armor_core::translate(&[0x0f, 0x5a, 0xc1, 0xc3], 0x1000, &Options::default()).unwrap();
        let cvtpd2ps =
            armor_core::translate(&[0x66, 0x0f, 0x5a, 0xc1, 0xc3], 0x1000, &Options::default())
                .unwrap();
        let ucomiss =
            armor_core::translate(&[0x0f, 0x2e, 0xc1, 0xc3], 0x1000, &Options::default()).unwrap();
        let cmpss = armor_core::translate(
            &[0xf3, 0x0f, 0xc2, 0xc1, 0x00, 0xc3],
            0x1000,
            &Options::default(),
        )
        .unwrap();
        let cvtsi2sd = armor_core::translate(
            &[0xf2, 0x48, 0x0f, 0x2a, 0xc0, 0xc3],
            0x1000,
            &Options::default(),
        )
        .unwrap();
        let ldmx =
            armor_core::translate(&[0x0f, 0xae, 0x11, 0xc3], 0x1000, &Options::default()).unwrap();
        let stmx =
            armor_core::translate(&[0x0f, 0xae, 0x19, 0xc3], 0x1000, &Options::default()).unwrap();
        let fxr =
            armor_core::translate(&[0x0f, 0xae, 0x09, 0xc3], 0x1000, &Options::default()).unwrap();
        // Hoisted x87 FPU math writes/restores FPCR internally but does NOT set MXCSR.
        let x87_add = armor_core::translate(
            &[0xdd, 0x06, 0xdc, 0x07, 0xdd, 0x1e, 0xc3],
            0x1000,
            &Options::default(),
        )
        .unwrap();
        assert!(!uses_fp_code(&int_only.code));
        assert!(!uses_fp_code(&mem_int.code));
        assert!(!uses_fp_code(&int_simd.code));
        assert!(uses_fp_code(&addss.code));
        assert!(uses_fp_code(&addps.code));
        assert!(uses_fp_code(&sqrtpd.code));
        assert!(uses_fp_code(&cvtps2pd.code));
        assert!(uses_fp_code(&cvtpd2ps.code));
        assert!(uses_fp_code(&ucomiss.code));
        assert!(uses_fp_code(&cmpss.code));
        assert!(uses_fp_code(&cvtsi2sd.code));
        assert!(uses_fp_code(&ldmx.code));
        assert!(uses_fp_code(&stmx.code));
        assert!(uses_fp_code(&fxr.code));
        assert!(uses_fp_code(&x87_add.code));
        assert!(!int_only.sets_mxcsr);
        assert!(!int_simd.sets_mxcsr);
        assert!(!addss.sets_mxcsr);
        assert!(!stmx.sets_mxcsr);
        assert!(!x87_add.sets_mxcsr);
        assert!(ldmx.sets_mxcsr);
        assert!(fxr.sets_mxcsr);
    }

    #[test]
    fn batched_invalidation_bumps_ras_epoch_once_and_tracks_threads_hi() {
        use crate::host::{BarrierMode, CodeMem, Host, HostError, HostFeatures};
        struct DummyHost;
        impl Host for DummyHost {
            fn features(&self) -> crate::HostFeatures {
                HostFeatures::default()
            }
            fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
                let mut v = alloc::vec![0u8; len].into_boxed_slice();
                let p = v.as_mut_ptr();
                core::mem::forget(v);
                Ok(CodeMem {
                    exec: p,
                    write: p,
                    len,
                })
            }
            unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
                // SAFETY: `exec` points to writable memory allocated by `DummyHost::code_mem`.
                unsafe {
                    core::ptr::copy_nonoverlapping(bytes.as_ptr(), exec as *mut u8, bytes.len())
                };
            }
            unsafe fn flush_icache(&self, _exec: *const u8, _len: usize) {}
            fn barrier_mode(&self) -> BarrierMode {
                BarrierMode::Fence
            }
            fn process_barrier(&self) {}
            fn alloc(&self, len: usize, _prot: Prot) -> Result<*mut u8, HostError> {
                let layout =
                    core::alloc::Layout::from_size_align(len, 4096).map_err(|_| HostError(-1))?;
                // SAFETY: valid page-aligned non-zero layout.
                let p = unsafe { alloc::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    Err(HostError(-1))
                } else {
                    Ok(p)
                }
            }
            unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
                if let Ok(layout) = core::alloc::Layout::from_size_align(len, 4096) {
                    // SAFETY: allocated by `DummyHost::alloc` with the same layout.
                    unsafe { alloc::alloc::dealloc(addr, layout) };
                }
            }
            fn protect(&self, _addr: u64, _len: usize, _prot: Prot) -> Result<Prot, HostError> {
                Ok(Prot::ReadExec)
            }
            fn query(&self, _addr: u64) -> Option<crate::host::MemInfo> {
                None
            }
            fn page_size(&self) -> usize {
                4096
            }
            fn yield_now(&self) {
                std::thread::yield_now();
            }
            fn now_ns(&self) -> u64 {
                0
            }
            fn log(&self, _bytes: &[u8]) {}
            fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
                None
            }
        }
        let cfg = Config {
            arena_size: 64 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 32,
            opts: Options::default(),
            smc: false,
            live_fpsr: false,
            ..Config::default()
        };
        let cache = Cache::new(DummyHost, cfg).unwrap();
        // No index chunks exist until a region is published.
        assert!(cache.index.arenas.iter().all(|a| a.allocated_chunks() == 0));
        assert_eq!(cache.threads_hi.load(Ordering::Acquire), 0);
        let t1 = cache.attach().unwrap();
        let t2 = cache.attach().unwrap();
        assert_eq!(cache.threads_hi.load(Ordering::Acquire), 2);
        cache.detach(t2);
        assert_eq!(cache.threads_hi.load(Ordering::Acquire), 1);
        // Publish 3 separate regions inside [0x1000, 0x1030) and invalidate them in one batch.
        let code = [0xb8u8, 1, 0, 0, 0, 0xc3];
        let mut g = cache.lock_code(None);
        for off in [0u64, 16, 32] {
            let mut c = armor_core::translate(&code, 0x1000 + off, &Options::default()).unwrap();
            let place = cache
                .alloc(&mut g, region_bytes(&c, false, false, true, false))
                .unwrap();
            cache.publish(
                &mut g,
                place,
                0x1000 + off,
                &mut c,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            );
        }
        drop(g);
        let ras0 = cache.ras_epoch.load(Ordering::Acquire);
        let inval0 = cache.shared.inval_seq.load(Ordering::Acquire);
        let n = cache.invalidate(None, 0x1000, 0x1040);
        assert_eq!(n, 3);
        assert_eq!(cache.ras_epoch.load(Ordering::Acquire), ras0 + 1);
        assert_eq!(cache.shared.inval_seq.load(Ordering::Acquire), inval0 + 1);
        assert_eq!(t1.state.rt[W_RAS_EPOCH], ras0 + 1);
        cache.detach(t1);
        assert_eq!(cache.threads_hi.load(Ordering::Acquire), 0);
    }

    /// Test host with a settable clock and RWX guest pages whose
    /// protection `protect` records and `query` reports.
    struct ClockHost {
        now: AtomicU64,
        prots: SpinLock<BTreeMap<u64, Prot>>,
        /// The cache's `pages` lock, when a test watches for host calls made
        /// while it is held (`under_lock` counts them).
        pages: AtomicPtr<()>,
        under_lock: AtomicU64,
        /// One-shot pause gate for concurrency tests: when a `protect()` targets
        /// this page base (CAS `page -> 0`), set `protect_entered = true` and spin
        /// until `protect_release == true`.
        pause_on_protect: AtomicU64,
        protect_entered: AtomicBool,
        protect_release: AtomicBool,
        xpwl: bool,
        files: std::sync::Arc<std::sync::Mutex<BTreeMap<alloc::string::String, Vec<u8>>>>,
        pause_read: AtomicBool,
        read_entered: AtomicBool,
        read_release: AtomicBool,
    }
    impl ClockHost {
        fn new() -> Self {
            ClockHost {
                now: AtomicU64::new(0),
                prots: SpinLock::new(BTreeMap::new()),
                pages: AtomicPtr::new(core::ptr::null_mut()),
                under_lock: AtomicU64::new(0),
                pause_on_protect: AtomicU64::new(0),
                protect_entered: AtomicBool::new(false),
                protect_release: AtomicBool::new(false),
                xpwl: true,
                files: Default::default(),
                pause_read: AtomicBool::new(false),
                read_entered: AtomicBool::new(false),
                read_release: AtomicBool::new(false),
            }
        }
        fn no_xpwl() -> Self {
            ClockHost {
                xpwl: false,
                ..Self::new()
            }
        }
        fn note_call(&self) {
            let p = self.pages.load(Ordering::Relaxed) as *const SpinLock<BTreeMap<u64, PageRec>>;
            // SAFETY: the test points it at its cache's `pages`, which outlives every call.
            if !p.is_null() && unsafe { (*p).is_locked() } {
                self.under_lock.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    impl crate::host::Host for ClockHost {
        fn cache_read(&self, name: &str, _max: usize) -> Option<Vec<u8>> {
            let r = self.files.lock().unwrap().get(name).cloned();
            if self.pause_read.swap(false, Ordering::AcqRel) {
                self.read_entered.store(true, Ordering::Release);
                while !self.read_release.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
            r
        }
        fn cache_write_atomic(&self, name: &str, data: &[u8]) -> bool {
            self.files
                .lock()
                .unwrap()
                .insert(name.into(), data.to_vec());
            true
        }
        fn has_xpwl(&self) -> bool {
            self.xpwl
        }
        fn features(&self) -> crate::host::HostFeatures {
            crate::host::HostFeatures::default()
        }
        fn code_mem(&self, len: usize) -> Result<crate::host::CodeMem, crate::host::HostError> {
            let mut v = alloc::vec![0u8; len].into_boxed_slice();
            let p = v.as_mut_ptr();
            core::mem::forget(v);
            Ok(crate::host::CodeMem {
                exec: p,
                write: p,
                len,
            })
        }
        unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
            // SAFETY: `exec` points to writable memory allocated by `code_mem`.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), exec as *mut u8, bytes.len()) };
        }
        unsafe fn flush_icache(&self, _exec: *const u8, _len: usize) {}
        fn barrier_mode(&self) -> crate::host::BarrierMode {
            crate::host::BarrierMode::Fence
        }
        fn process_barrier(&self) {}
        fn alloc(&self, len: usize, _prot: Prot) -> Result<*mut u8, crate::host::HostError> {
            let layout = core::alloc::Layout::from_size_align(len, 4096)
                .map_err(|_| crate::host::HostError(-1))?;
            // SAFETY: valid page-aligned non-zero layout.
            let p = unsafe { alloc::alloc::alloc_zeroed(layout) };
            if p.is_null() {
                Err(crate::host::HostError(-1))
            } else {
                Ok(p)
            }
        }
        unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
            if let Ok(layout) = core::alloc::Layout::from_size_align(len, 4096) {
                // SAFETY: allocated by `ClockHost::alloc` with the same layout.
                unsafe { alloc::alloc::dealloc(addr, layout) };
            }
        }
        fn protect(
            &self,
            addr: u64,
            _len: usize,
            prot: Prot,
        ) -> Result<Prot, crate::host::HostError> {
            self.note_call();
            let page = addr & !0xfff;
            if page != 0
                && self
                    .pause_on_protect
                    .compare_exchange(page, 0, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                self.protect_entered.store(true, Ordering::Release);
                while !self.protect_release.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            }
            let old = self.prots.lock_with(|| {}).insert(page, prot);
            Ok(old.unwrap_or(Prot::ReadWriteExec))
        }
        fn query(&self, addr: u64) -> Option<crate::host::MemInfo> {
            self.note_call();
            let prot = self
                .prots
                .lock_with(|| {})
                .get(&(addr & !0xfff))
                .copied()
                .unwrap_or(Prot::ReadWriteExec);
            Some(crate::host::MemInfo {
                base: addr & !0xfff,
                len: 0x1000,
                prot,
                committed: true,
            })
        }
        fn page_size(&self) -> usize {
            4096
        }
        fn yield_now(&self) {
            std::thread::yield_now();
        }
        fn now_ns(&self) -> u64 {
            self.now.load(Ordering::Relaxed)
        }
        fn log(&self, _bytes: &[u8]) {}
        fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
            None
        }
    }

    /// `ARMOR_STATS` names the process when the host knows it (several
    /// processes share one Wine log), and keeps the old form otherwise.
    #[test]
    fn stats_line_names_the_process() {
        let s = Stats::default();
        s.compiles.store(7, Ordering::Relaxed);
        let named = s.line(Some((1234, "t6zm.exe")));
        assert!(
            named.starts_with("armor: stats proc=t6zm.exe pid=1234 compiles=7 "),
            "{named}"
        );
        assert!(named.ends_with('\n') && named.matches('\n').count() == 1);
        let bare = s.line(None);
        assert!(bare.starts_with("armor: stats compiles=7 "), "{bare}");
    }

    fn clock_cache() -> Cache<ClockHost> {
        let cfg = Config {
            arena_size: 64 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 8,
            opts: Options::default(),
            live_fpsr: false,
            ..Config::default()
        };
        Cache::new(ClockHost::new(), cfg).unwrap()
    }

    const MS: u64 = 1_000_000;

    /// Q7: compiles (`track_pages`) and write faults call `query` and
    /// `protect` with `PageLock` released, under a `busy` claim that
    /// compiles back off from and `prescan` never counts as held.
    #[test]
    fn page_tracker_calls_the_host_outside_page_lock() {
        let c = clock_cache();
        c.host
            .pages
            .store(&c.pages as *const _ as *mut (), Ordering::Relaxed);
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        let p = 0x40_0000u64;
        let prot = |c: &Cache<ClockHost>| c.host.prots.lock_with(|| {}).get(&p).copied();
        // Writable page: query + read-only protect.
        let t1 = c.track_pages(st, p, p + 16).expect("tracked");
        assert_eq!(prot(&c), Some(Prot::ReadExec));
        assert!(!t1.checked);
        // Held page: query only, same generation (fetch #2 may be skipped).
        let t2 = c.track_pages(st, p, p + 16).expect("tracked");
        assert_eq!(t1.pages[0], t2.pages[0]);
        // Write fault: protection given back, generation bumped.
        assert!(c.on_write_fault(p + 8));
        assert_eq!(prot(&c), Some(Prot::ReadWriteExec));
        // A second thread's fault on the same page: already writable.
        assert!(c.on_write_fault(p + 8));
        // A page Armor never held: not its fault.
        assert!(!c.on_write_fault(p + 0x10_0008));
        let t3 = c.track_pages(st, p, p + 16).expect("tracked");
        assert!(t3.pages[0].1 > t1.pages[0].1);
        assert_eq!(c.host.under_lock.load(Ordering::Relaxed), 0);

        // A claim in flight: compiles back off, prescan doesn't count the
        // page as held, and `pages_unchanged` still matches once it clears.
        c.pages.lock_with(|| {}).get_mut(&p).unwrap().busy = true;
        assert!(c.track_pages(st, p, p + 16).is_none());
        let mut buf = [0u8; 16];
        assert_eq!(c.prescan(p, &mut buf).held, [None, None]);
        c.pages.lock_with(|| {}).get_mut(&p).unwrap().busy = false;
        assert!(c.prescan(p, &mut buf).held[0].is_some());
        assert!(c.pages_unchanged(&t3.pages[..t3.len]));
        c.detach(t);
    }

    /// Every SMC notification and patch path (`release_pages`, `begin_protect`,
    /// `begin_commit`, `patch_bytes`, `on_patch_fault`) must release `PageLock`
    /// before calling `Host::protect()` so no host syscall ever runs under
    /// `PageLock` (avoiding Wine `virtual_mutex` AB-BA deadlocks and convoys).
    #[test]
    fn smc_notifications_and_patch_paths_call_host_outside_page_lock() {
        #[repr(C, align(4096))]
        struct AlignedPage([u8; 4096]);

        let c = clock_cache();
        c.host
            .pages
            .store(&c.pages as *const _ as *mut (), Ordering::Relaxed);
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        let prot = |addr: u64| c.host.prots.lock_with(|| {}).get(&addr).copied();
        let is_busy = |addr: u64| c.pages.lock_with(|| {}).get(&addr).is_some_and(|r| r.busy);

        // 1. `begin_protect` restores guest protection outside `PageLock`.
        let p1 = 0x50_0000u64;
        assert!(c.track_pages(st, p1, p1 + 16).is_some());
        assert_eq!(prot(p1), Some(Prot::ReadExec));
        c.begin_protect(p1, p1 + 0x1000, false);
        assert_eq!(prot(p1), Some(Prot::ReadWriteExec));
        assert!(!is_busy(p1));
        c.end_protect(p1, p1 + 0x1000, true, true, false);

        // 2. `begin_commit` restores guest protection outside `PageLock`.
        let p2 = 0x51_0000u64;
        assert!(c.track_pages(st, p2, p2 + 16).is_some());
        assert_eq!(prot(p2), Some(Prot::ReadExec));
        c.begin_commit(p2, p2 + 0x1000);
        assert_eq!(prot(p2), Some(Prot::ReadWriteExec));
        assert!(!is_busy(p2));
        c.end_commit(p2, p2 + 0x1000, true, true, false);

        // 3. `release_pages` restores guest protection outside `PageLock` and evicts.
        let p3 = 0x52_0000u64;
        assert!(c.track_pages(st, p3, p3 + 16).is_some());
        assert_eq!(prot(p3), Some(Prot::ReadExec));
        c.release_pages(p3, p3 + 0x1000);
        assert_eq!(prot(p3), Some(Prot::ReadWriteExec));
        assert!(!c.has_tracked_pages(p3, p3 + 0x1000));

        // 4. `patch_bytes` runs both `protect(RW)` and `protect(RO)` outside `PageLock`.
        let mut backing = alloc::boxed::Box::new(AlignedPage([0x90u8; 4096]));
        let p4 = backing.0.as_mut_ptr() as u64;
        assert!(c.track_pages(st, p4, p4 + 16).is_some());
        assert_eq!(prot(p4), Some(Prot::ReadExec));
        assert!(c.patch_bytes(p4 + 64, &[0x11, 0x22, 0x33, 0x44]));
        assert_eq!(&backing.0[64..68], &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(prot(p4), Some(Prot::ReadExec));
        assert!(!is_busy(p4));

        // 5. `on_patch_fault` runs both `protect(RW)` and `protect(RO)` outside `PageLock`.
        // Publish a live region whose body contains `str w0, [x1]` (`0xb900_0020`,
        // translated from `mov [rcx], eax` -> writer guest range `[p4, p4 + 6)`
        // does not overlap `[p4 + 128, p4 + 132)`).
        let mut tr = armor_core::translate(&[0x89, 0x01, 0xc3], p4, &Options::default()).unwrap();
        let entry = {
            let mut g = c.lock_code(None);
            let pl = c
                .alloc(&mut g, region_bytes(&tr, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                pl,
                p4,
                &mut tr,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            )
        };
        let entry = entry.expect("published entry");
        let reg = c.index().region_at(entry).expect("published region");
        let store_pc = (entry..reg.end)
            .step_by(4)
            // SAFETY: `[entry, reg.end)` is our published code memory.
            .find(|&a| unsafe { crate::patch::decode((a as *const u32).read()) }.is_some())
            .expect("store instruction in translated region");
        // SAFETY: `store_pc` is inside our published code memory.
        let crate::patch::PatchStore::Single(acc) =
            unsafe { crate::patch::decode((store_pc as *const u32).read()) }.unwrap()
        else {
            panic!("expected single store for `mov [rcx], eax`");
        };
        let mut regs = [0u64; 32];
        regs[acc.rn] = (p4 + 128).wrapping_sub(acc.offset as u64);
        regs[acc.rt] = 0xdead_beef;
        // SAFETY: `regs` is a valid register snapshot targeting `[p4 + 128, p4 + 132)`.
        let patched = unsafe { c.on_patch_fault(p4 + 128, store_pc, &mut regs) };
        assert_eq!(patched, Some((p4 + 128)..(p4 + 132)));
        assert_eq!(
            u32::from_le_bytes(backing.0[128..132].try_into().unwrap()),
            0xdead_beef
        );
        assert_eq!(prot(p4), Some(Prot::ReadExec));
        assert!(!is_busy(p4));

        assert_eq!(
            c.host.under_lock.load(Ordering::Relaxed),
            0,
            "Host::protect/query was called while PageLock was held"
        );
        c.detach(t);
    }

    #[test]
    fn quiesce_for_fork_waits_for_busy_page_to_finish() {
        let c = std::sync::Arc::new(clock_cache());
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        let p = 0x54_0000u64;
        assert!(c.track_pages(st, p, p + 16).is_some());
        c.detach(t);

        // Pause Thread 1 inside `begin_protect`'s `Host::protect()` while `rec.busy == true`.
        c.host.pause_on_protect.store(p, Ordering::Release);
        let c1 = std::sync::Arc::clone(&c);
        let th1 = std::thread::spawn(move || {
            c1.begin_protect(p, p + 0x1000, false);
        });
        while !c.host.protect_entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert!(c.pages.lock_with(|| {}).get(&p).is_some_and(|r| r.busy));

        // Thread 2 calls `quiesce_for_fork()`: must wait until `busy` clears rather
        // than copying a `busy=true` page into a forked child.
        let fork_acquired = std::sync::Arc::new(AtomicBool::new(false));
        let c2 = std::sync::Arc::clone(&c);
        let fa2 = std::sync::Arc::clone(&fork_acquired);
        let th2 = std::thread::spawn(move || {
            let fg = c2.quiesce_for_fork();
            assert!(
                fg._pages.values().all(|r| !r.busy),
                "quiesce_for_fork returned while a page was still busy"
            );
            fa2.store(true, Ordering::Release);
            drop(fg);
        });
        for _ in 0..64 {
            std::thread::yield_now();
        }
        assert!(
            !fork_acquired.load(Ordering::Acquire),
            "quiesce_for_fork returned before busy protect finished"
        );

        c.host.protect_release.store(true, Ordering::Release);
        th1.join().unwrap();
        th2.join().unwrap();
        assert!(fork_acquired.load(Ordering::Acquire));
        c.end_protect(p, p + 0x1000, true, true, false);
    }

    #[test]
    fn concurrent_patches_on_same_page_wait_for_busy_without_dropping_page() {
        #[repr(C, align(4096))]
        struct AlignedPage([u8; 4096]);

        let c = std::sync::Arc::new(clock_cache());
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        let mut backing = alloc::boxed::Box::new(AlignedPage([0x90u8; 4096]));
        let p = backing.0.as_mut_ptr() as u64;
        assert!(c.track_pages(st, p, p + 16).is_some());

        // Publish a live region at `[p, p + 3)` containing `mov [rcx], eax`.
        let mut tr = armor_core::translate(&[0x89, 0x01, 0xc3], p, &Options::default()).unwrap();
        let entry = {
            let mut g = c.lock_code(None);
            let pl = c
                .alloc(&mut g, region_bytes(&tr, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                pl,
                p,
                &mut tr,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            )
            .expect("published entry")
        };
        let reg = c.index().region_at(entry).expect("published region");
        let store_pc = (entry..reg.end)
            .step_by(4)
            // SAFETY: `[entry, reg.end)` is our published code memory.
            .find(|&a| unsafe { crate::patch::decode((a as *const u32).read()) }.is_some())
            .expect("store instruction");
        // SAFETY: `store_pc` is inside our published code memory.
        let crate::patch::PatchStore::Single(acc) =
            unsafe { crate::patch::decode((store_pc as *const u32).read()) }.unwrap()
        else {
            panic!("expected single store");
        };
        let (rn, rt, off) = (acc.rn, acc.rt, acc.offset);

        // Pause Thread 1 inside `on_patch_fault`'s `Host::protect()` while `rec.busy == true`.
        c.host.pause_on_protect.store(p, Ordering::Release);
        let c1 = std::sync::Arc::clone(&c);
        let th1 = std::thread::spawn(move || {
            let mut regs = [0u64; 32];
            regs[rn] = (p + 64).wrapping_sub(off as u64);
            regs[rt] = 0x1122_3344;
            // SAFETY: `regs` targets `[p + 64, p + 68)` inside `backing`.
            unsafe { c1.on_patch_fault(p + 64, store_pc, &mut regs) }
        });
        while !c.host.protect_entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert!(c.pages.lock_with(|| {}).get(&p).is_some_and(|r| r.busy));

        // Thread 2 concurrently patches `[p + 128, p + 132)` on the same page: must
        // wait via `lock_pages_quiet` rather than returning `None` to `on_write_fault`.
        let c2 = std::sync::Arc::clone(&c);
        let th2 = std::thread::spawn(move || {
            let mut regs = [0u64; 32];
            regs[rn] = (p + 128).wrapping_sub(off as u64);
            regs[rt] = 0x5566_7788;
            // SAFETY: `regs` targets `[p + 128, p + 132)` inside `backing`.
            unsafe { c2.on_patch_fault(p + 128, store_pc, &mut regs) }
        });
        for _ in 0..64 {
            std::thread::yield_now();
        }
        c.host.protect_release.store(true, Ordering::Release);

        assert_eq!(th1.join().unwrap(), Some((p + 64)..(p + 68)));
        assert_eq!(th2.join().unwrap(), Some((p + 128)..(p + 132)));
        assert_eq!(
            u32::from_le_bytes(backing.0[64..68].try_into().unwrap()),
            0x1122_3344
        );
        assert_eq!(
            u32::from_le_bytes(backing.0[128..132].try_into().unwrap()),
            0x5566_7788
        );
        assert_eq!(c.stats.smc_patches.load(Ordering::Relaxed), 2);
        assert_eq!(c.stats.smc_faults.load(Ordering::Relaxed), 0);
        assert!(c.all_held_smc(p, p + 0x1000));

        // Also verify `patch_bytes` and `all_held_smc` wait for a concurrent `busy` page.
        c.host.protect_entered.store(false, Ordering::Release);
        c.host.protect_release.store(false, Ordering::Release);
        c.host.pause_on_protect.store(p, Ordering::Release);
        let c3 = std::sync::Arc::clone(&c);
        let th3 = std::thread::spawn(move || c3.patch_bytes(p + 192, &[0xaa, 0xbb, 0xcc, 0xdd]));
        while !c.host.protect_entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let c4 = std::sync::Arc::clone(&c);
        let th4 = std::thread::spawn(move || {
            let held = c4.all_held_smc(p, p + 0x1000);
            let ok = c4.patch_bytes(p + 256, &[0xde, 0xad, 0xbe, 0xef]);
            (held, ok)
        });
        for _ in 0..64 {
            std::thread::yield_now();
        }
        c.host.protect_release.store(true, Ordering::Release);
        assert!(th3.join().unwrap());
        assert_eq!(th4.join().unwrap(), (true, true));
        assert_eq!(&backing.0[192..196], &[0xaa, 0xbb, 0xcc, 0xdd]);
        assert_eq!(&backing.0[256..260], &[0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(c.stats.smc_faults.load(Ordering::Relaxed), 0);

        c.detach(t);
    }

    fn set_now(c: &Cache<ClockHost>, ns: u64) {
        c.host.now.store(ns, Ordering::Relaxed);
    }

    fn page_checked(c: &Cache<ClockHost>, p: u64) -> bool {
        c.pages.lock_with(|| {}).get(&p).is_some_and(|r| r.checked)
    }

    /// `CHECKED_FAULTS` write faults on fresh bytes, 1 ns apart from `t`,
    /// promote `p` to Checked. Returns the promotion time.
    fn promote(c: &Cache<ClockHost>, st: *mut CpuState, p: u64, t: u64) -> u64 {
        for dt in 0..u64::from(CHECKED_FAULTS) {
            assert!(!page_checked(c, p), "promoted after {dt} faults");
            set_now(c, t + dt);
            assert!(c.track_pages(st, p, p + 16).is_some());
            assert!(c.on_write_fault(p + 8));
        }
        assert!(page_checked(c, p));
        t + u64::from(CHECKED_FAULTS) - 1
    }

    #[test]
    fn compiling_onto_checked_page_keeps_its_cooldown() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x10_0000u64;
        let since = promote(&c, st, p, 0);
        assert_eq!(c.stats.checked_pages.load(Ordering::Relaxed), 1);

        // A JIT keeps emitting new methods onto the quiet page.
        for at in [40 * MS, 80 * MS, 99 * MS] {
            set_now(&c, at);
            assert!(c.track_pages(st, p + 0x100, p + 0x110).unwrap().checked);
        }
        set_now(&c, since + CHECKED_COOLDOWN_NS - 1);
        c.demote_checked(st, p, p + 1);
        assert!(page_checked(&c, p));

        // A full cooldown after promotion, with no byte change seen: demotes.
        set_now(&c, since + CHECKED_COOLDOWN_NS);
        c.demote_checked(st, p, p + 1);
        assert!(!page_checked(&c, p));
        assert_eq!(c.stats.checked_demotes.load(Ordering::Relaxed), 1);

        // An observed byte change does extend the quiet period.
        let since = promote(&c, st, p, 2 * CHECKED_WINDOW_NS);
        set_now(&c, since + 50 * MS);
        c.note_checked_change(p + 0x100, p + 0x110);
        set_now(&c, since + 2 * CHECKED_COOLDOWN_NS);
        c.demote_checked(st, p, p + 1);
        assert!(page_checked(&c, p), "cooldown 2 runs from the byte change");
        set_now(&c, since + 50 * MS + 2 * CHECKED_COOLDOWN_NS);
        c.demote_checked(st, p, p + 1);
        assert!(!page_checked(&c, p));
        c.detach(t);
    }

    /// A JIT bump allocator writes each new method into fresh bytes of a page
    /// whose earlier methods already ran: fewer than `CHECKED_FAULTS` such
    /// faults in a window keep the page Protected; a sustained stream promotes.
    #[test]
    fn bump_allocator_writes_promote_only_when_sustained() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x70_0000u64;
        let code = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0xc3]);
        let calls = core::cell::Cell::new(0);
        let method = |i: u64| p + i * 0x80;
        let fault = |i: u64, at: u64| {
            set_now(&c, at);
            // Method i-1 runs (its page is held), then method i is written.
            let fetch = fetch_from(method(i - 1), &code, &calls);
            let tgt = c
                .compile(st, method(i - 1), MXCSR_ALL_MASKED, &fetch)
                .unwrap();
            assert!(!tgt.checked, "method {i}");
            // Fresh bytes past method i-1: scores 1 (the page still unlinks).
            assert!(c.on_write_fault(method(i)));
            assert!(c.lookup(method(i - 1)).is_none());
        };
        // 15 faults in one window: still Protected.
        for i in 1..u64::from(CHECKED_FAULTS) {
            fault(i, i * MS);
        }
        assert!(!page_checked(&c, p));
        // The window lapses: the score starts over.
        let mut at = CHECKED_WINDOW_NS + 15 * MS;
        for i in 1..u64::from(CHECKED_FAULTS) {
            assert!(!page_checked(&c, p));
            fault(i, at);
            at += 10 * MS;
        }
        assert!(!page_checked(&c, p));
        assert_eq!(c.stats.checked_pages.load(Ordering::Relaxed), 0);
        // The 16th fault inside the window promotes.
        fault(CHECKED_FAULTS as u64, at);
        assert!(page_checked(&c, p));
        assert_eq!(c.stats.checked_pages.load(Ordering::Relaxed), 1);
        c.detach(t);
    }

    /// An in-place SMC loop rewriting its own translated code promotes after
    /// `CHECKED_FAULTS / CHECKED_OVERWRITE_WEIGHT` = 4 faults.
    #[test]
    fn code_overwrites_promote_after_four_faults() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x80_0000u64;
        let rip = p + 0x40;
        let code = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0xc3]);
        let calls = core::cell::Cell::new(0);
        let fetch = fetch_from(rip, &code, &calls);
        let rounds = CHECKED_FAULTS / CHECKED_OVERWRITE_WEIGHT;
        assert_eq!(rounds, 4);
        for i in 1..=u64::from(rounds) {
            assert!(!page_checked(&c, p), "promoted after {} overwrites", i - 1);
            set_now(&c, i * 10 * MS);
            let tgt = c.compile(st, rip, MXCSR_ALL_MASKED, &fetch).unwrap();
            assert!(!tgt.checked);
            // The guest rewrites the `mov eax` immediate of the live region.
            assert!(c.on_write_fault(rip + 1));
            assert!(c.lookup(rip).is_none(), "overwritten region unlinked");
            code.borrow_mut()[1] = i as u8 + 1;
        }
        assert!(page_checked(&c, p));
        assert_eq!(c.stats.checked_pages.load(Ordering::Relaxed), 1);
        assert_eq!(
            c.stats.smc_faults.load(Ordering::Relaxed),
            u64::from(rounds)
        );
        // From now on the region verifies its bytes instead of faulting.
        let tgt = c.compile(st, rip, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(tgt.checked);
        c.detach(t);
    }

    /// An overwrite whose page changed again before its bonus was scored (here a
    /// re-hold by another compile) does not promote; the next fault does.
    #[test]
    fn overwrite_bonus_never_promotes_a_reheld_page() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x90_0000u64;
        assert!(c.track_pages(st, p, p + 16).is_some());
        assert!(c.on_write_fault(p + 8));
        let generation = c.pages.lock_with(|| {}).get(&p).unwrap().generation;
        // Score up to one bonus short of promotion.
        c.pages.lock_with(|| {}).get_mut(&p).unwrap().fault_count =
            CHECKED_FAULTS - CHECKED_OVERWRITE_WEIGHT + 1;
        // Another thread re-holds the page before the bonus lands.
        assert!(c.track_pages(st, p, p + 16).is_some());
        assert!(!c.score_overwrite_or_heat(p, 4096, generation, 0, true, 1));
        assert!(!page_checked(&c, p));
        // A stale generation is ignored entirely.
        assert!(!c.score_overwrite_or_heat(p, 4096, generation - 1, 0, true, 1));
        assert_eq!(
            c.pages.lock_with(|| {}).get(&p).unwrap().fault_count,
            CHECKED_FAULTS
        );
        // The next fault reaches the threshold and promotes under its PageLock.
        assert!(c.on_write_fault(p + 8));
        assert!(page_checked(&c, p));
        c.detach(t);
    }

    #[test]
    fn repeated_demotions_back_off_the_cooldown() {
        let cool = |d| {
            PageRec {
                demotions: d,
                ..PageRec::default()
            }
            .cooldown_ns()
        };
        assert_eq!(
            [
                cool(0),
                cool(1),
                cool(2),
                cool(3),
                cool(4),
                cool(7),
                cool(9),
                cool(255)
            ],
            [
                100 * MS,
                200 * MS,
                400 * MS,
                800 * MS,
                1600 * MS,
                12800 * MS,
                12800 * MS,
                12800 * MS
            ]
        );

        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x20_0000u64;
        let mut t0 = 0u64;
        for (i, wait) in [100 * MS, 200 * MS, 400 * MS].into_iter().enumerate() {
            let since = promote(&c, st, p, t0);
            // Just short of this round's cooldown: still Checked.
            set_now(&c, since + wait - 1);
            c.demote_checked(st, p, p + 1);
            assert!(page_checked(&c, p), "round {i} demoted early");
            set_now(&c, since + wait);
            c.demote_checked(st, p, p + 1);
            assert!(!page_checked(&c, p), "round {i} did not demote");
            let rec = *c.pages.lock_with(|| {}).get(&p).unwrap();
            assert_eq!(rec.demotions as usize, i + 1);
            assert_eq!(
                c.stats.checked_demotes.load(Ordering::Relaxed),
                i as u64 + 1
            );
            t0 = since + wait + 2 * CHECKED_WINDOW_NS;
        }
        assert_eq!(c.stats.checked_pages.load(Ordering::Relaxed), 3);

        // Freeing the page forgets its history (evicting its PageRec).
        c.release_pages(p, p + 0x1000);
        assert_eq!(
            c.pages.lock_with(|| {}).get(&p).map_or(0, |r| r.demotions),
            0
        );
        promote(&c, st, p, t0);
        c.drop_pages(p, p + 0x1000);
        assert_eq!(
            c.pages.lock_with(|| {}).get(&p).map_or(0, |r| r.demotions),
            0
        );
        c.detach(t);
    }

    #[test]
    fn demotions_decay_after_ten_clean_seconds_in_protected() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x30_0000u64;
        let demotions = |c: &Cache<ClockHost>| c.pages.lock_with(|| {}).get(&p).unwrap().demotions;
        let demote = |c: &Cache<ClockHost>, st, since: u64| -> u64 {
            let at = since + ((100 * MS) << demotions(c).min(4));
            set_now(c, at);
            c.demote_checked(st, p, p + 1);
            assert!(!page_checked(c, p));
            at
        };

        // Round 1: promote, demote.
        let since = promote(&c, st, p, 0);
        let d1 = demote(&c, st, since);
        assert_eq!(demotions(&c), 1);

        // (a) Re-promoted quickly (well under 10 s clean): backoff is kept.
        let since = promote(&c, st, p, d1 + 2 * CHECKED_WINDOW_NS);
        assert_eq!(demotions(&c), 1);
        let d2 = demote(&c, st, since);
        assert_eq!(demotions(&c), 2);
        let since = promote(&c, st, p, d2 + 2 * CHECKED_WINDOW_NS);
        assert_eq!(demotions(&c), 2);
        let d3 = demote(&c, st, since);
        assert_eq!(demotions(&c), 3);

        // Just short of 10 s clean in Protected: the next fault keeps it.
        set_now(&c, d3 + DEMOTION_DECAY_NS - 1);
        assert!(c.track_pages(st, p, p + 16).is_some());
        assert!(c.on_write_fault(p + 8));
        assert_eq!(demotions(&c), 3);

        // (b) >= 10 s clean in Protected: the next fault resets it to 0.
        let d3 = d3 + DEMOTION_DECAY_NS + 2 * CHECKED_WINDOW_NS;
        set_now(&c, d3);
        assert!(c.track_pages(st, p, p + 16).is_some());
        assert!(!page_checked(&c, p));
        assert!(c.on_write_fault(p + 8));
        assert_eq!(demotions(&c), 0);
        let rec = *c.pages.lock_with(|| {}).get(&p).unwrap();
        assert_eq!(rec.cooldown_ns(), 100 * MS);
        c.detach(t);
    }

    /// 600 quiet Checked pages (e.g. .NET/JVM JIT pages after warmup) drain
    /// back to Protected via `serve_poll` in bounded hitch-free batches
    /// (`<= CHECKED_SWEEP_MAX_DEMOTE` per tick, `CHECKED_SWEEP_CONT_NS` apart).
    #[test]
    fn checked_sweep_drains_600_quiet_pages_in_bounded_batches() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let base = 0x100_0000u64;
        const N: usize = 600;
        let mut last_promote = 0u64;
        for i in 0..N {
            let p = base + (i as u64) * 0x1000;
            last_promote = promote(&c, st, p, 0);
        }
        assert_eq!(c.active_checked_pages(), N);
        assert_eq!(c.cold.checked_set.lock_with(|| {}).len(), N);
        assert_eq!(c.stats.checked_demotes.load(Ordering::Relaxed), 0);

        // Before `CHECKED_COOLDOWN_NS`: sweep demotes nothing.
        set_now(&c, last_promote + CHECKED_COOLDOWN_NS - 1);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.active_checked_pages(), N);

        // Past cooldown: each continuation tick demotes <= CHECKED_SWEEP_MAX_DEMOTE
        // pages until all 600 are cleanly back to Protected.
        let mut now = last_promote + CHECKED_COOLDOWN_NS;
        let mut ticks = 0usize;
        while c.active_checked_pages() > 0 {
            let before = c.active_checked_pages();
            set_now(&c, now);
            assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
            let delta = before - c.active_checked_pages();
            assert!(
                delta > 0 && delta <= CHECKED_SWEEP_MAX_DEMOTE,
                "tick {ticks}: expected 1..={CHECKED_SWEEP_MAX_DEMOTE} demotes, got {delta}"
            );
            ticks += 1;
            assert!(ticks <= 20, "sweep did not converge in 20 ticks");
            now += CHECKED_SWEEP_CONT_NS;
        }
        assert_eq!(c.active_checked_pages(), 0);
        assert!(c.cold.checked_set.lock_with(|| {}).is_empty());
        assert_eq!(c.stats.checked_demotes.load(Ordering::Relaxed), N as u64);
        c.detach(t);
    }

    /// Checked FP/x87 regions with all-masked MXCSR emit `cold_arm_fp_stub`
    /// so `Int -> SSE/x87` transitions arm FPCR/FPSR in-register instead of
    /// bouncing to Rust `dispatch`.
    #[test]
    fn checked_fp_region_gets_cold_arm_fp_stub() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x38_0000u64;
        promote(&c, st, p, 0);
        let fp = core::cell::RefCell::new(alloc::vec![0xf3, 0x0f, 0x58, 0xc1, 0xc3]); // addss xmm0, xmm1; ret
        let calls = core::cell::Cell::new(0);
        let rip = p + 0x40;
        let tgt = c
            .compile(st, rip, MXCSR_ALL_MASKED, &fetch_from(rip, &fp, &calls))
            .unwrap();
        assert!(tgt.checked && tgt.uses_fp);
        let info = c.region_of_entry(tgt.entry);
        assert!(info.check_entry().is_some());
        // `fp_entry` (`entry - 8`) is `ldrb w16, [x28, OFF_FP_ARMED]; cbz w16, cold_arm_fp_stub`,
        // where `cold_arm_fp_stub` starts with `bl glue.arm_fp` (0x9400_0000), NOT `slow_stub`.
        // SAFETY: inside published region.
        let word = |a: u64| unsafe { *(a as *const u32) };
        let cbz = word(info.entry - 4);
        assert_eq!(cbz & 0xff00_001f, 0x3400_0010, "cbz w16");
        let rel = ((((cbz >> 5) & 0x7_ffff) as i32) << 13 >> 13) as i64 * 4;
        let target = (info.entry - 4).wrapping_add(rel as u64);
        assert!(
            (info.cold()..info.cold_end()).contains(&target),
            "target must live in cold part"
        );
        assert_eq!(
            word(target) & 0xfc00_0000,
            0x9400_0000,
            "Checked FP region must branch to cold_arm_fp_stub (`bl glue.arm_fp`), not slow_stub"
        );
        c.detach(t);
    }

    /// Host backed by real byte pages for `read_checked` + controllable clock,
    /// with an optional guard flag that panics if `read_checked` touches a guarded page.
    struct MemClockHost {
        inner: ClockHost,
        pages: SpinLock<BTreeMap<u64, alloc::vec::Vec<u8>>>,
        guarded: SpinLock<BTreeSet<u64>>,
        reads: AtomicUsize,
    }

    impl MemClockHost {
        fn new() -> Self {
            MemClockHost {
                inner: ClockHost::new(),
                pages: SpinLock::new(BTreeMap::new()),
                guarded: SpinLock::new(BTreeSet::new()),
                reads: AtomicUsize::new(0),
            }
        }
        fn alloc_page(&self, p: u64, fill: u8) {
            self.pages
                .lock_with(|| {})
                .insert(p, alloc::vec![fill; 4096]);
        }
        fn write_byte(&self, p: u64, off: usize, val: u8) {
            self.pages.lock_with(|| {}).get_mut(&p).unwrap()[off] = val;
        }
        fn set_guarded(&self, p: u64, on: bool) {
            let mut g = self.guarded.lock_with(|| {});
            if on {
                g.insert(p);
            } else {
                g.remove(&p);
            }
        }
    }

    impl Host for MemClockHost {
        fn features(&self) -> crate::HostFeatures {
            self.inner.features()
        }
        fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
            self.inner.code_mem(len)
        }
        unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
            // SAFETY: delegates to `ClockHost`.
            unsafe { self.inner.write_code(exec, bytes) }
        }
        unsafe fn flush_icache(&self, exec: *const u8, len: usize) {
            // SAFETY: delegates to `ClockHost`.
            unsafe { self.inner.flush_icache(exec, len) }
        }
        fn barrier_mode(&self) -> BarrierMode {
            self.inner.barrier_mode()
        }
        fn process_barrier(&self) {
            self.inner.process_barrier()
        }
        fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError> {
            self.inner.alloc(len, prot)
        }
        unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
            // SAFETY: delegates to `ClockHost`.
            unsafe { self.inner.dealloc(addr, len) }
        }
        fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
            self.inner.protect(addr, len, prot)
        }
        fn query(&self, addr: u64) -> Option<MemInfo> {
            self.inner.query(addr)
        }
        fn page_size(&self) -> usize {
            self.inner.page_size()
        }
        fn yield_now(&self) {
            self.inner.yield_now()
        }
        fn now_ns(&self) -> u64 {
            self.inner.now_ns()
        }
        fn log(&self, bytes: &[u8]) {
            self.inner.log(bytes)
        }
        fn env(&self, name: &str, buf: &mut [u8]) -> Option<usize> {
            self.inner.env(name, buf)
        }
        unsafe fn read_checked(&self, addr: u64, dst: &mut [u8]) -> bool {
            let p = addr & !0xfff;
            assert!(
                !self.guarded.lock_with(|| {}).contains(&p),
                "read_checked touched PAGE_GUARD page {p:#x} under PageLock"
            );
            let pages = self.pages.lock_with(|| {});
            let Some(buf) = pages.get(&p) else {
                return false;
            };
            let off = (addr - p) as usize;
            if off + dst.len() > buf.len() {
                return false;
            }
            dst.copy_from_slice(&buf[off..off + dst.len()]);
            self.reads.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    fn promote_mem(c: &Cache<MemClockHost>, st: *mut CpuState, p: u64, t: u64) -> u64 {
        for dt in 0..u64::from(CHECKED_FAULTS) {
            c.host.inner.now.store(t + dt, Ordering::Relaxed);
            assert!(c.track_pages(st, p, p + 16).is_some());
            assert!(c.on_write_fault(p + 8));
        }
        t + u64::from(CHECKED_FAULTS) - 1
    }

    /// P1: Transitioning a Checked page to `RWX | PAGE_GUARD` (`writable_new = false`)
    /// via `end_protect` or `end_commit` clears Checked and removes it from
    /// `checked_set` so `maybe_sweep_checked_pages` never reads a guard page.
    #[test]
    fn page_guard_transition_clears_checked_so_sweep_never_reads_it() {
        let c = Cache::new(
            MemClockHost::new(),
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 6,
                max_threads: 4,
                smc: true,
                ..Config::default()
            },
        )
        .unwrap();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p1 = 0x50_0000u64;
        let p2 = 0x51_0000u64;
        c.host.alloc_page(p1, 0x90);
        c.host.alloc_page(p2, 0x90);
        let t0 = promote_mem(&c, st, p1, 0);
        let t1 = promote_mem(&c, st, p2, t0 + 10);
        assert_eq!(c.active_checked_pages(), 2);

        // `RWX -> RWX | PAGE_GUARD` passes `writable_new = false` on both paths.
        c.begin_protect(p1, p1 + 0x1000, false);
        c.host.set_guarded(p1, true);
        c.end_protect(p1, p1 + 0x1000, true, false, false);
        assert_eq!(c.active_checked_pages(), 1);
        assert!(!c.cold.checked_set.lock_with(|| {}).contains(&p1));

        c.begin_commit(p2, p2 + 0x1000);
        c.host.set_guarded(p2, true);
        c.end_commit(p2, p2 + 0x1000, true, false, false);
        assert_eq!(c.active_checked_pages(), 0);
        assert!(c.cold.checked_set.lock_with(|| {}).is_empty());

        // Advancing past cooldown and running the sweep must never touch `p1` or `p2`.
        let reads0 = c.host.reads.load(Ordering::Relaxed);
        c.host
            .inner
            .now
            .store(t1 + 2 * CHECKED_COOLDOWN_NS, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.host.reads.load(Ordering::Relaxed), reads0);
        c.detach(t);
    }

    /// P2: `ForkGuard` holds `cold.checked_set` in canonical lock order so a
    /// Linux `fork()` never leaves `checked_set` permanently locked in the child.
    #[test]
    fn fork_guard_holds_checked_set_in_lock_order() {
        let c = clock_cache();
        assert!(c.cold.checked_set.try_lock().is_some());
        let guard = c.quiesce_for_fork();
        assert!(
            c.cold.checked_set.try_lock().is_none(),
            "ForkGuard must hold checked_set across fork()"
        );
        drop(guard);
        assert!(
            c.cold.checked_set.try_lock().is_some(),
            "checked_set must be released when ForkGuard drops"
        );
    }

    /// P2: If a Checked page demotes between `prescan` and `track_spans`,
    /// `compile` must discard the `pre_checked` (`no_ras_push`) translation
    /// and retry so the newly Protected region emits full CALL RAS push.
    #[test]
    fn compile_discards_pre_checked_translation_when_page_demotes_mid_compile() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x60_0000u64;
        let rip = p + 0x40;
        let since = promote(&c, st, p, 0);
        set_now(&c, since + CHECKED_COOLDOWN_NS);
        // `call +0; ret`
        let code = [0xe8u8, 0, 0, 0, 0, 0xc3];
        let demoted_once = core::cell::Cell::new(false);
        let fetch = |pc: u64, buf: &mut [u8]| -> usize {
            if !demoted_once.replace(true) {
                // Runs right after `prescan` saw `pre.checked == true`, before `track_spans`.
                c.demote_checked(st, p, p + 1);
                assert!(!page_checked(&c, p));
            }
            if pc < rip || pc >= rip + code.len() as u64 {
                return 0;
            }
            let off = (pc - rip) as usize;
            let n = (code.len() - off).min(buf.len());
            buf[..n].copy_from_slice(&code[off..off + n]);
            n
        };
        let disc0 = c.stats.discarded.load(Ordering::Relaxed);
        let tgt = c.compile(st, rip, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(!tgt.checked, "final published region must be Protected");
        assert!(
            c.stats.discarded.load(Ordering::Relaxed) > disc0,
            "stale pre_checked translation must be discarded"
        );
        // Verify the published Protected CALL region did NOT keep `no_ras_push`:
        // it must contain `W_GLUE_RAS_PUSH` (in its cold stub) or `bl glue.ras_push`.
        let info = c.region_of_entry(tgt.entry);
        // SAFETY: `info.entry..info.end` and `info.cold()..info.cold_end()` lie inside the published arena.
        let hot_bytes = unsafe {
            core::slice::from_raw_parts(info.entry as *const u8, (info.end - info.entry) as usize)
        };
        // SAFETY: as above.
        let cold_bytes = unsafe {
            core::slice::from_raw_parts(info.cold() as *const u8, info.cold_len as usize)
        };
        let has_bl_ras = hot_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&b| (u32::from_le_bytes(b) & 0xfc00_0000) == 0x9400_0000)
            .count()
            >= 2;
        assert!(
            has_bl_ras || has_call_glue(hot_bytes) || has_call_glue(cold_bytes),
            "Protected CALL region must retain RAS push (not no_ras_push)"
        );
        c.detach(t);
    }

    /// P3: Mutating co-located data on a Checked page triggers the CRC-32C
    /// mismatch branch and keeps the page Checked without demoting; once
    /// writes stop for a full cooldown, the sweep demotes it cleanly. Also
    /// verifies >`CHECKED_SWEEP_MAX_HASH` actively-mutating pages back off to
    /// `CHECKED_SWEEP_INTERVAL_NS` rather than ticking every `CHECKED_SWEEP_CONT_NS`.
    #[test]
    fn checked_sweep_keeps_page_checked_when_colocated_data_mutates() {
        let c = Cache::new(
            MemClockHost::new(),
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 6,
                max_threads: 4,
                smc: true,
                ..Config::default()
            },
        )
        .unwrap();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x70_0000u64;
        c.host.alloc_page(p, 0x90);
        let mut now = promote_mem(&c, st, p, 0);
        assert_eq!(c.active_checked_pages(), 1);

        // Mutate a co-located data byte before each cooldown check: must stay Checked.
        for round in 1u8..=4 {
            c.host.write_byte(p, 0xf80, round);
            now += CHECKED_COOLDOWN_NS;
            c.host.inner.now.store(now, Ordering::Relaxed);
            assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
            assert_eq!(c.active_checked_pages(), 1, "round {round} demoted early");
            assert_eq!(c.stats.checked_demotes.load(Ordering::Relaxed), 0);
        }

        // Stop mutating: after one full quiet cooldown, CRC matches and page demotes.
        now += CHECKED_COOLDOWN_NS;
        c.host.inner.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.active_checked_pages(), 0);
        assert_eq!(c.stats.checked_demotes.load(Ordering::Relaxed), 1);

        // >CHECKED_SWEEP_MAX_HASH actively-mutating pages: `demoted_len == 0`
        // must NOT backdate `checked_sweep_ns` for 25 ms fast-continuation.
        let n_mut = CHECKED_SWEEP_MAX_HASH + 16;
        for i in 0..n_mut {
            let q = 0x80_0000u64 + (i as u64) * 0x1000;
            c.host.alloc_page(q, 0x90);
            now = promote_mem(&c, st, q, now + 1);
            c.host.write_byte(q, 0xf80, 1); // dirty relative to promotion CRC
        }
        now += CHECKED_COOLDOWN_NS;
        c.host.inner.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.active_checked_pages(), n_mut);
        assert_eq!(
            c.checked_sweep_ns.load(Ordering::Relaxed),
            now,
            "mutating-only sweep slice must wait full CHECKED_SWEEP_INTERVAL_NS"
        );
        c.detach(t);
    }

    /// `clock_cache` with the optimizations the Wine DLLs turn on, which a
    /// Checked compile must turn off.
    fn jit_cache() -> Cache<ClockHost> {
        let opts = Options {
            in_region_loops: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            ..Options::default()
        };
        Cache::new(
            ClockHost::new(),
            Config {
                arena_size: 64 << 10,
                arenas: 2,
                l2_log2: 8,
                max_threads: 8,
                opts,
                live_fpsr: false,
                ..Config::default()
            },
        )
        .unwrap()
    }

    /// Fetch callback over `bytes` mapped at `base`, counting its calls.
    fn fetch_from<'a>(
        base: u64,
        bytes: &'a core::cell::RefCell<alloc::vec::Vec<u8>>,
        calls: &'a core::cell::Cell<u32>,
    ) -> impl Fn(u64, &mut [u8]) -> usize + 'a {
        move |pc: u64, buf: &mut [u8]| {
            calls.set(calls.get() + 1);
            let b = bytes.borrow();
            let off = pc.saturating_sub(base) as usize;
            if pc < base || off >= b.len() {
                return 0;
            }
            let n = (b.len() - off).min(buf.len());
            buf[..n].copy_from_slice(&b[off..off + n]);
            n
        }
    }

    fn translations(c: &Cache<ClockHost>) -> u64 {
        c.stats.translations.load(Ordering::Relaxed)
    }

    #[test]
    fn checked_page_without_early_store_translates_once() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x30_0000u64;
        promote(&c, st, p, 0);
        // mov eax, 1; add eax, ecx; ret
        let code = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0x01, 0xc8, 0xc3]);
        let calls = core::cell::Cell::new(0);
        let fetch = fetch_from(p + 0x40, &code, &calls);
        let tr0 = translations(&c);
        let tgt = c.compile(st, p + 0x40, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(tgt.checked);
        assert_eq!(
            translations(&c) - tr0,
            1,
            "Checked page must not retranslate"
        );
        // Checked: no fetch #2, bytes are verified at dispatch instead.
        assert_eq!(calls.get(), 1);
        c.detach(t);
    }

    /// A Checked region without a CALL ends its cold part with an inline
    /// byte check (`glue::checked_stub`): L1 maps it there, its guest loads
    /// recover to its trap, and unlinking it clears that L1 entry with one
    /// `inval_seq` bump and no RAS epoch bump (it pushes nothing). One with
    /// a CALL, or with `checked_inline` off, has none.
    #[test]
    fn checked_region_gets_an_inline_check() {
        for inline in [true, false] {
            let c = Cache::new(
                ClockHost::new(),
                Config {
                    checked_inline: inline,
                    ..jit_cache().cfg
                },
            )
            .unwrap();
            let mut t = c.attach().unwrap();
            let st = &mut *t.state as *mut CpuState;
            let p = 0x30_0000u64;
            promote(&c, st, p, 0);
            // mov eax, 1; add eax, ecx; ret  /  call +0; ret
            let code = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0x01, 0xc8, 0xc3]);
            let call = core::cell::RefCell::new(alloc::vec![0xe8, 0, 0, 0, 0, 0xc3]);
            let calls = core::cell::Cell::new(0);
            let (rip, rip2) = (p + 0x40, p + 0x80);
            let tgt = c
                .compile(st, rip, MXCSR_ALL_MASKED, &fetch_from(rip, &code, &calls))
                .unwrap();
            let tgt2 = c
                .compile(st, rip2, MXCSR_ALL_MASKED, &fetch_from(rip2, &call, &calls))
                .unwrap();
            assert!(tgt.checked && tgt2.checked);
            let (info, info2) = (c.region_of_entry(tgt.entry), c.region_of_entry(tgt2.entry));
            if !inline {
                assert!(tgt2.has_call);
                assert_eq!((info2.check_entry(), tgt2.l1_host), (None, None), "CALL");
                assert_eq!((info.check_entry(), tgt.l1_host), (None, None));
                continue;
            }
            // With `checked_inline` on, Checked CALL regions lower with `no_ras_push`
            // so they get `checked_stub`, enter L1, and link without pushing RAS.
            assert!(!tgt2.has_call, "inline Checked CALL must suppress RAS push");
            let s2 = info2.check_entry().expect("inline check on CALL");
            assert_eq!((tgt2.l1_host, info2.l1_host()), (Some(s2), Some(s2)));
            let s = info.check_entry().expect("inline check");
            let fwd = info.check_fwd_entry().expect("inline fwd check");
            assert_eq!(
                fwd,
                s + glue::checked_stub_fwd_offset(info.has_xpwl()) as u64
            );
            assert_eq!((tgt.l1_host, info.l1_host()), (Some(s), Some(s)));
            assert!(info.cold() <= s && s < fwd && fwd < info.cold_end());
            // SAFETY: inside the region's published cold part.
            let word = |a: u64| unsafe { *(a as *const u32) };
            // `check_poll_entry`: `ldr x16, [x28, #W_POLL]` ... `b fp_entry`.
            let poll_off = crate::rt::off(crate::rt::W_POLL);
            assert_eq!(word(s), 0xf940_0000 | (poll_off / 8) << 10 | 28 << 5 | 16);
            let b = word(info.cold_end() - 4);
            assert_eq!(b & 0xfc00_0000, 0x1400_0000);
            let d = (((b & 0x3ff_ffff) << 6) as i32 >> 6) as i64 * 4;
            assert_eq!(
                (info.cold_end() - 4).wrapping_add(d as u64),
                info.fp_entry()
            );
            // 8 bytes: one load, right after `check_fwd_entry`'s `ldr x30, =guest`.
            let load = fwd + 4;
            let trap = c.index().fault_stub(load).expect("load recovers");
            assert!(info.cold() <= trap && trap < s);
            assert_eq!(c.index().fault_stub(s), None);
            assert_eq!(c.index().fault_stub(fwd), None);
            // L1, then unlink.
            c.l1_fill(st, rip, s, c.shared.inval_seq.load(Ordering::Acquire));
            // SAFETY: this thread's L1.
            let e = &unsafe { l1_of(st) }[l1_set_index(rip) * 2];
            assert_eq!(e.host.load(Ordering::Relaxed), s);
            let (ras0, inval0) = (
                c.ras_epoch.load(Ordering::Acquire),
                c.shared.inval_seq.load(Ordering::Acquire),
            );
            assert_eq!(c.invalidate_st(Some(st), rip, rip + 1), 1);
            assert_eq!(e.guest.load(Ordering::Acquire), EMPTY);
            assert_eq!(c.shared.inval_seq.load(Ordering::Acquire), inval0 + 1);
            assert_eq!(c.ras_epoch.load(Ordering::Acquire), ras0);
            c.detach(t);
        }
    }

    /// Zero-header hot stream: a region without FP gets the 20-byte prologue
    /// (8 B without `has_xpwl`), one with FP the 28-byte one (16 B without
    /// `has_xpwl`), `entry` is 8-byte aligned, `RegionInfo` is resolved
    /// lock-free via `CodeIndex`, `poll_entry` starts at `block`, `fp_entry`
    /// is at `entry - 8` branching to the cold 8-byte `cold_arm_fp_stub` right
    /// before `slow_stub` (or `entry` without FP).
    #[test]
    fn compact_and_fp_prologues_find_their_headers() {
        for has_xpwl in [true, false] {
            let host = if has_xpwl {
                ClockHost::new()
            } else {
                ClockHost::no_xpwl()
            };
            let c = Cache::new(host, jit_cache().cfg).unwrap();
            let mut t = c.attach().unwrap();
            let st = &mut *t.state as *mut CpuState;
            let p = 0x50_0000u64;
            // mov eax, 1; ret  /  addss xmm0, xmm1; ret
            let int = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0xc3]);
            let fp = core::cell::RefCell::new(alloc::vec![0xf3, 0x0f, 0x58, 0xc1, 0xc3]);
            let calls = core::cell::Cell::new(0);
            // SAFETY: only called on addresses inside published regions' blocks.
            let word = |a: u64| unsafe { *(a as *const u32) };
            let mut blocks = alloc::vec::Vec::new();
            for (pc, code, uses_fp) in [(p, &int, false), (p + 0x100, &fp, true)] {
                let fetch = fetch_from(pc, code, &calls);
                let tgt = c.compile(st, pc, MXCSR_ALL_MASKED, &fetch).unwrap();
                assert_eq!(tgt.uses_fp, uses_fp);
                let e = c.lookup(pc).unwrap();
                assert_eq!(e, tgt.entry);
                assert_eq!(e % 8, 0);
                let info = c.region_of_entry(e);
                let block = info.block();
                assert_eq!(info.guest, pc);
                assert_eq!(info.uses_fp(), uses_fp);
                assert_eq!(info.has_xpwl(), has_xpwl);
                assert_eq!(block % 4, 0);
                let expect_pro = prologue_len_for(uses_fp, has_xpwl) as u64;
                assert_eq!(e - block, expect_pro);
                assert_eq!(
                    e - block,
                    match (uses_fp, has_xpwl) {
                        (true, true) => 28,
                        (false, true) => 20,
                        (true, false) => 16,
                        (false, false) => 8,
                    }
                );
                assert_eq!(HEADER, 0);
                assert!(core::ptr::eq(c.index().region_at(block).unwrap(), info));
                // `poll_entry` starts directly at `block` (`ldr x16, [x28, W_POLL]`).
                let poll = info.poll_entry();
                assert_eq!(poll, block);
                assert_eq!(word(poll) & 0xffc0_03ff, 0xf940_0000 | (28 << 5) | 16);
                assert_eq!(
                    (word(poll) >> 10) & 0xfff,
                    crate::rt::off(W_POLL) / 8,
                    "poll word"
                );
                assert_eq!(e - poll, expect_pro);
                if uses_fp {
                    // `ldrb w16, [x28, OFF_FP_ARMED]; cbz w16, cold_arm_fp_stub`
                    assert_eq!(info.fp_entry(), e - 8);
                    assert_eq!(word(e - 8) & 0xffc0_03ff, 0x3940_0000 | (28 << 5) | 16);
                    let cbz = word(e - 4);
                    assert_eq!(cbz & 0xff00_001f, 0x3400_0010, "cbz w16");
                    let rel = ((((cbz >> 5) & 0x7_ffff) as i32) << 13 >> 13) as i64 * 4;
                    let cold_arm = (e - 4).wrapping_add(rel as u64);
                    assert!(
                        (info.cold()..info.cold_end()).contains(&cold_arm),
                        "arm_fp_stub must live in cold part"
                    );
                    assert_eq!(
                        cold_arm
                            + glue::COLD_ARM_FP_STUB as u64
                            + glue::SLOW_STUB as u64
                            + COLD_INFO_BYTES as u64,
                        info.cold_end(),
                        "cold_arm_fp_stub sits right before slow_stub + cold info_ptr"
                    );
                    assert_eq!(word(cold_arm) & 0xfc00_0000, 0x9400_0000, "bl glue.arm_fp");
                    assert_eq!(
                        word(cold_arm + 4),
                        glue::branch(cold_arm + 4, e).unwrap(),
                        "b entry"
                    );
                } else {
                    assert_eq!(info.fp_entry(), e);
                    assert_eq!(word(e - 4) & 0xff00_001f, 0xb500_0010, "cbnz x16, slow");
                }
                blocks.push((block, info.end));
            }
            // Dense packing: next block starts within 0 or 4 bytes of previous `end`.
            let (_b0, end0) = blocks[0];
            let (b1, _) = blocks[1];
            assert!(b1 >= end0 && b1 - end0 <= 4, "gap {} > 4 B", b1 - end0);
            c.detach(t);
        }
    }

    #[test]
    fn checked_page_with_early_store_cuts_in_two_passes() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x40_0000u64;
        promote(&c, st, p, 0);
        // mov [rcx], eax; mov eax, 1; ret: the store must end the region.
        let code = core::cell::RefCell::new(alloc::vec![0x89, 0x01, 0xb8, 1, 0, 0, 0, 0xc3]);
        let calls = core::cell::Cell::new(0);
        let fetch = fetch_from(p + 0x80, &code, &calls);
        let tr0 = translations(&c);
        let tgt = c.compile(st, p + 0x80, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(tgt.checked);
        assert_eq!(translations(&c) - tr0, 2, "one pass plus one store cut");
        let e = c.lookup(p + 0x80).unwrap();
        let info = c.region_of_entry(e);
        assert!(info.checked());
        assert_eq!(info.guest_len, 2, "region ends right after the store");
        c.detach(t);
    }

    #[test]
    fn protected_page_skips_refetch_only_while_held() {
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let p = 0x50_0000u64;
        let code = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0xc3]);
        let calls = core::cell::Cell::new(0);
        let fetch = fetch_from(p + 0x10, &code, &calls);
        // First compile: page not yet held, so fetch #2 runs.
        let tgt = c.compile(st, p + 0x10, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(!tgt.checked);
        assert_eq!(calls.get(), 2);
        assert_eq!(c.stats.refetch_skipped.load(Ordering::Relaxed), 0);
        // Second region on the now-held page: fetch #2 is skipped.
        let fetch2 = fetch_from(p + 0x20, &code, &calls);
        c.compile(st, p + 0x20, MXCSR_ALL_MASKED, &fetch2).unwrap();
        assert_eq!(calls.get(), 3);
        assert_eq!(c.stats.refetch_skipped.load(Ordering::Relaxed), 1);
        // Queued cross-process work forces fetch #2.
        static PENDING: AtomicU32 = AtomicU32::new(1);
        let saved = t.state.rt[W_XPWL];
        t.state.rt[W_XPWL] = &PENDING as *const AtomicU32 as u64;
        let fetch3 = fetch_from(p + 0x30, &code, &calls);
        c.compile(st, p + 0x30, MXCSR_ALL_MASKED, &fetch3).unwrap();
        t.state.rt[W_XPWL] = saved;
        assert_eq!(calls.get(), 5);
        assert_eq!(c.stats.refetch_skipped.load(Ordering::Relaxed), 1);
        c.detach(t);
    }

    /// A write (fault) or in-process protect landing between fetch #1 and
    /// `track_pages` on a held page must still discard the stale translation.
    #[test]
    fn protected_page_race_after_fetch_discards() {
        for race in 0..2 {
            let c = jit_cache();
            let mut t = c.attach().unwrap();
            let st = &mut *t.state as *mut CpuState;
            let p = 0x60_0000u64;
            let rip = p + 0x10;
            let code = core::cell::RefCell::new(alloc::vec![0xb8, 1, 0, 0, 0, 0xc3]);
            let calls = core::cell::Cell::new(0);
            // Hold the page read-only first.
            assert!(c.track_pages(st, p, p + 16).is_some());
            assert!(c.pages.lock_with(|| {}).get(&p).unwrap().guest.is_some());
            let fired = core::cell::Cell::new(false);
            let inner = fetch_from(rip, &code, &calls);
            let fetch = |pc: u64, buf: &mut [u8]| {
                let n = inner(pc, buf);
                if !fired.replace(true) {
                    // Another thread rewrites the immediate right after fetch #1.
                    if race == 0 {
                        assert!(c.on_write_fault(rip + 1));
                    } else {
                        c.begin_protect(p, p + 0x1000, false);
                        c.end_protect(p, p + 0x1000, true, true, false);
                    }
                    code.borrow_mut()[1] = 2;
                }
                n
            };
            let disc0 = c.stats.discarded.load(Ordering::Relaxed);
            c.compile(st, rip, MXCSR_ALL_MASKED, &fetch).unwrap();
            assert!(
                c.stats.discarded.load(Ordering::Relaxed) > disc0,
                "race {race}"
            );
            // fetch #1 (stale), fetch #2 (sees the write: discard), then the
            // retry's fetch #1 (fresh) on a page held again: published as is.
            assert_eq!(calls.get(), 3, "race {race}");
            assert_eq!(c.stats.refetch_skipped.load(Ordering::Relaxed), 1);
            assert!(c.lookup(rip).is_some());
            c.detach(t);
        }
    }

    #[test]
    fn unlinked_region_drops_link_and_ic_sites() {
        let c = clock_cache();
        // mov eax, [rcx]; test eax, eax; jz +2; jmp rax; jmp rel32 0
        let code = [
            0x8bu8, 0x01, 0x85, 0xc0, 0x74, 0x02, 0xff, 0xe0, 0xe9, 0, 0, 0, 0,
        ];
        let mut tr = armor_core::translate(&code, 0x1000, &Options::default()).unwrap();
        let mut g = c.lock_code(None);
        let place = c
            .alloc(&mut g, region_bytes(&tr, false, false, true, false))
            .unwrap();
        let block = place.block;
        c.publish(
            &mut g,
            place,
            0x1000,
            &mut tr,
            false,
            true,
            false,
            false,
            false,
            MXCSR_ALL_MASKED,
            false,
            &[],
            false,
        );
        let k = g.active;
        let slot = c.active_slot_exact(&g, block).unwrap();
        assert!(!g.arenas[k].metas[slot].sites_range().is_empty());
        // Default options emit no inline caches; give the region one.
        let ic_start = g.arenas[k].ic_pool.len() as u32;
        g.arenas[k].ic_pool.push(IcSlot {
            branch_off: 0,
            lit_off: 8,
            slow_site_off: 4,
            miss_off: u32::MAX,
            gate_off: u32::MAX,
            orig_branch: 0x1400_0000,
            b_miss_stub: 0x1400_0000,
            patched_rip: 0,
            patched_dst_slot: u32::MAX,
            repatch_isb_seq: 0,
            last_miss_rip: 0,
            unpatches: 0,
            poly_misses: 0,
            same_miss_streak: 0,
            is_call: false,
            bypassed: false,
        });
        g.arenas[k].metas[slot].ic_start = ic_start;
        g.arenas[k].metas[slot].ic_len = 1;
        g.arenas[k].push_incoming(slot, Incoming::direct(slot as u32, 0, 0x1400_0000));
        let pool_len_before = g.arenas[k].incoming_pool.len();
        assert_eq!(c.unlink_batch(&mut g, &[slot as u32]), 1);
        let m = &g.arenas[k].metas[slot];
        assert!(m.is_dead());
        assert!(m.sites_range().is_empty() && m.ic_range().is_empty());
        assert_eq!(m.info().guest, 0x1000);
        // Unlinking returns the IncomingNode to the arena freelist for reuse.
        assert_ne!(g.arenas[k].incoming_free, NO_INCOMING);
        g.arenas[k].push_incoming(slot, Incoming::ic(slot as u32, 4, 0x1400_0000, 0));
        assert_eq!(g.arenas[k].incoming_pool.len(), pool_len_before);
        assert_eq!(Incoming::direct(1, 8, 0).ic_lit_offset(), None);
        assert_eq!(Incoming::ic(1, 8, 0, 0).ic_lit_offset(), Some(0));
        assert_eq!(Incoming::ic(1, 8, 0, 64).ic_lit_offset(), Some(64));
    }

    /// Hot blocks pack up from each window's start (with 8-byte `entry`
    /// alignment) and cold parts down from its end; a region never straddles a
    /// window, so every branch between its parts reaches; regions bigger than
    /// a window go in one piece.
    #[test]
    fn arena_windows_pack_hot_up_and_cold_down_in_branch_range() {
        let size = (5 * WINDOW) / 2; // windows of 1 MiB, 1 MiB, 512 KiB
        let ix = ArenaIndex::new(0x7000_0000_0000, 1 << 16, size);
        let mut a = Arena::default();
        a.restart(size);
        let (pro, hot_code, cold) = (glue::PROLOGUE, 300, 700); // `pro = 28`, `hot_code % 8 == 4`
        let hot = pro + hot_code;
        let mut placed: Vec<(usize, usize)> = Vec::new();
        while let Some((b, c)) = a.take(pro, hot_code, cold, size, &ix) {
            a.metas.push(Meta::new(core::ptr::null(), 0, 0, 0, 0));
            placed.push((b, c));
        }
        assert!(placed.len() > 2 * WINDOW / (hot + cold), "{}", placed.len());
        for (i, &(b, c)) in placed.iter().enumerate() {
            assert!(b.is_multiple_of(4));
            assert!((b + pro).is_multiple_of(8), "entry 8B aligned");
            // Same window, cold above hot, congruent to `entry + hot_code` mod 8.
            assert_eq!(b / WINDOW, c / WINDOW, "region {i}");
            assert!(c >= b + hot && c + cold <= size);
            assert_eq!(c % 8, hot_code % 8);
            // Farthest pair of instructions: block start to cold end, < 1 MiB.
            assert!(c + cold - b <= WINDOW);
            if let Some(&(pb, pc)) = placed.get(i.wrapping_sub(1)) {
                if pb / WINDOW == b / WINDOW {
                    // Dense hot (0 or 4 B pad for 8-byte entry), descending cold (< 8 B gap).
                    assert!(b >= pb + hot && b - (pb + hot) <= 4);
                    assert!(c + cold <= pc && pc - (c + cold) < 8);
                } else {
                    // A fresh window: the first slot in it is recorded.
                    let w = b / WINDOW;
                    assert_eq!(w, pb / WINDOW + 1);
                    assert!(b - w * WINDOW <= 4);
                    assert_eq!(ix.windows[w].load(Ordering::Relaxed) as usize, i);
                }
            }
        }
        let windows: BTreeSet<usize> = placed.iter().map(|p| p.0 / WINDOW).collect();
        assert_eq!(windows.len(), 3);

        // Bigger than a window: one piece from a fresh window; the window it
        // ends in takes the next regions, its first slot the one after.
        a.restart(size);
        ix.restart_windows();
        a.metas.clear();
        let small = a.take(pro, hot_code, cold, size, &ix).unwrap();
        a.metas.push(Meta::new(core::ptr::null(), 0, 0, 0, 0));
        let big = a.take(pro, hot_code, WINDOW, size, &ix).unwrap();
        a.metas.push(Meta::new(core::ptr::null(), 0, 0, 0, 0));
        assert_eq!(small.0, 4); // `pro == 28`, +4 B pad so `entry == 32` (8-aligned)
        assert_eq!(big, (WINDOW + 4, WINDOW + 4 + hot));
        let after = a.take(pro, hot_code, cold, size, &ix).unwrap();
        assert!((after.0 + pro).is_multiple_of(8));
        assert_eq!(after.0 / WINDOW, 2);
        assert_eq!(after.1 / WINDOW, 2);
        assert_eq!(ix.windows[1].load(Ordering::Relaxed), 1);
        assert_eq!(ix.windows[2].load(Ordering::Relaxed), 2);
        // Nothing fits past the arena.
        assert_eq!(a.take(pro, hot_code, WINDOW, size, &ix), None);
    }

    /// Published split regions: every fault point, exit site, IC slot and
    /// relocated branch maps to the right host address, and every address of
    /// either part maps back to its region, lock-free and under the lock.
    #[test]
    fn published_split_regions_map_every_address_across_parts() {
        let opts = Options {
            in_region_loops: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            ..Options::default()
        };
        let size = (5 * WINDOW) / 2;
        let c = Cache::new(
            ClockHost::new(),
            Config {
                arena_size: size,
                arenas: 2,
                l2_log2: 12,
                max_threads: 8,
                opts,
                live_fpsr: false,
                ..Config::default()
            },
        )
        .unwrap();
        // mov rax,[rdi]; add rax,[rdi+8]; jz +3; call rax; mov [rdi],rcx; jmp rax
        let code = [
            0x48, 0x8b, 0x07, 0x48, 0x03, 0x47, 0x08, 0x74, 0x02, 0xff, 0xd0, 0x48, 0x89, 0x0f,
            0xff, 0xe0,
        ];
        let word = |a: u64| {
            // SAFETY: `a` lies in published code inside the cache's code memory.
            unsafe { (a as *const u32).read_unaligned() }
        };
        let disp = |w: u32| -> i64 {
            let sext = |v: u32, bits: u32| ((v << (32 - bits)) as i32 >> (32 - bits)) as i64;
            if w & 0x7c00_0000 == 0x1400_0000 {
                sext(w & 0x03ff_ffff, 26) * 4
            } else if w & 0x9f00_0000 == 0x1000_0000 {
                sext((((w >> 5) & 0x7_ffff) << 2) | ((w >> 29) & 3), 21)
            } else {
                sext((w >> 5) & 0x7_ffff, 19) * 4
            }
        };
        let mut g = c.lock_code(None);
        let k = g.active;
        let mut published = Vec::new();
        for i in 0..3_000u64 {
            let pc = 0x10_0000 + i * 0x20;
            let mut tr = armor_core::translate(&code, pc, &opts).unwrap();
            let Some(place) = c.alloc(&mut g, region_bytes(&tr, true, false, true, false)) else {
                break;
            };
            let orig = tr.clone();
            let entry = c
                .publish(
                    &mut g,
                    place,
                    pc,
                    &mut tr,
                    false,
                    true,
                    false,
                    false,
                    false,
                    MXCSR_ALL_MASKED,
                    false,
                    &[],
                    false,
                )
                .unwrap();
            published.push((orig, entry));
        }
        assert!(published.len() > 1000, "{}", published.len());
        let base = c.arena_base(k);
        let mut windows = BTreeSet::new();
        for (slot, (orig, entry)) in published.iter().enumerate() {
            let info = c.index().region_at(*entry).unwrap();
            assert_eq!(info.entry, *entry);
            let hot = orig.hot() as u64;
            assert!(orig.hot_len > 0, "region {slot} unsplit");
            assert_eq!(info.end, entry + hot);
            // Same window; the cold part above the hot block.
            assert!(info.cold() >= info.end);
            assert_eq!(
                (info.block() - base) / WINDOW as u64,
                (info.cold_end() - 1 - base) / WINDOW as u64
            );
            windows.insert((info.block() - base) / WINDOW as u64);
            // Every byte of both parts maps back to this region.
            for a in [
                info.block(),
                entry + hot - 1,
                info.cold(),
                info.cold_end() - 1,
            ] {
                assert_eq!(c.active_slot_at(&g, a), Some(slot), "{a:#x}");
                assert!(core::ptr::eq(c.index().region_at(a).unwrap(), info));
            }
            // Fault points (hot) recover through stubs in the cold part.
            assert!(!orig.faults.is_empty());
            for &(at, stub) in &orig.faults {
                let s = info.fault_stub(entry + at as u64).unwrap();
                assert_eq!(s, info.addr_of(stub));
                assert!((info.cold()..info.cold_end()).contains(&s));
                // Inside the cold part too (a stub maps to the last guest
                // instruction, as it did placed after the hot code).
                assert!(info.guest_pc_at(entry + at as u64).is_some());
                assert_eq!(info.guest_pc_at(s), info.guest_pc_at(info.end - 4));
            }
            // Relocated branches reach what they reached in one buffer.
            for &at in &orig.relocs {
                let w0 = u32::from_le_bytes(orig.code[at as usize..][..4].try_into().unwrap());
                let target = (at as i64 + disp(w0)) as u32;
                let host = info.addr_of(at);
                assert_eq!(
                    host.wrapping_add(disp(word(host)) as u64),
                    info.addr_of(target),
                    "region {slot} reloc {at:#x}"
                );
            }
            // Unlinked exits: `b`/`bl` into this region's cold part.
            for x in &orig.exits {
                let site = info.addr_of(x.offset);
                let t = site.wrapping_add(disp(word(site)) as u64);
                assert!((info.cold()..info.cold_end()).contains(&t), "exit {x:?}");
            }
            // IC: cold literal, hot branch; `slow + 4` branches to a cold miss stub.
            let m = &g.arenas[k].metas[slot];
            assert_eq!(m.ic_range().len(), orig.ic_sites.len());
            for ic in &g.arenas[k].ic_pool[m.ic_range()] {
                let lit = info.addr_of(ic.lit_off);
                assert!(lit.is_multiple_of(8) && lit >= info.cold());
                assert!(info.addr_of(ic.branch_off) < info.end);
                let slow = info.addr_of(ic.slow_site_off);
                assert_eq!(word(slow), ic.b_miss_stub);
                let stub = slow.wrapping_add(disp(ic.b_miss_stub) as u64);
                assert!((info.cold()..info.cold_end()).contains(&stub));
            }
        }
        assert!(windows.len() >= 2, "{windows:?}");
        // Gaps between parts belong to no region.
        let last = c.index().region_at(published.last().unwrap().1).unwrap();
        assert!(last.end + 16 < last.cold() - 16);
        assert!(c.index().region_at(last.end + 16).is_none());
        assert!(c.index().region_at(last.cold() - 16).is_none());
    }

    #[test]
    fn arena_islands_cover_large_arenas_and_skip_in_take() {
        assert_eq!(island_count(64 << 10), 0);
        assert_eq!(island_count(32 << 20), 0);
        assert_eq!(island_for_off(0, 32 << 20), None);
        for size in [128 << 20, 256 << 20, 512 << 20] {
            let n = island_count(size);
            assert!(n >= 1, "size={size:#x}");
            // Every 4-byte-aligned offset in [0, size) must reach both ends of its island via B/BL.
            for off in (0..size).step_by(WINDOW) {
                let idx = island_for_off(off, size).unwrap();
                let (s, e) = island_range(idx, size);
                assert!(s % WINDOW == 0 && e % WINDOW == 0 && e > s && e <= size);
                assert!(
                    glue::branch(off as u64, s as u64).is_some(),
                    "size={size:#x} off={off:#x} -> start={s:#x}"
                );
                assert!(
                    glue::branch(off as u64, (e - 4) as u64).is_some(),
                    "size={size:#x} off={off:#x} -> end={e:#x}"
                );
            }
        }
        // `Arena::take` skips island windows and keeps `ArenaIndex::windows` monotone.
        let size = 128 << 20;
        let (isl_s, isl_e) = island_range(0, size);
        let mut a = Arena::default();
        let ix = ArenaIndex::new(0x1000_0000, 1024, size);
        a.restart(size);
        // Position `used` right before the island's start window.
        a.used = isl_s - 64;
        a.cold_top = isl_s;
        let p0 = a.take(0, 128, 64, size, &ix).unwrap();
        assert_eq!(
            p0.0, isl_e,
            "must jump past island [{isl_s:#x}, {isl_e:#x})"
        );
        assert!(p0.1 >= isl_e && p0.1 < isl_e + WINDOW);
        // Island windows are empty (`lo == hi`).
        let w_s = isl_s / WINDOW;
        let w_e = isl_e / WINDOW;
        for w in w_s..w_e {
            assert_eq!(
                ix.windows[w].load(Ordering::Relaxed),
                ix.windows[w + 1].load(Ordering::Relaxed)
            );
        }
    }

    #[test]
    fn fork_guard_prunes_dead_threads_and_bloom_filters_data_reads() {
        let c = jit_cache();
        let mut t1 = c.attach().unwrap();
        let mut t2 = c.attach().unwrap();
        let st1 = &mut *t1.state as *mut CpuState;
        let _st2 = &mut *t2.state as *mut CpuState;

        // Data-buffer `release_pages` misses bloom filters and avoids invalidation.
        let inval_before = c.shared.inval_seq.load(Ordering::Relaxed);
        c.release_pages(0x7000_0000, 0x7000_2000);
        assert_eq!(c.shared.inval_seq.load(Ordering::Relaxed), inval_before);

        // Quiesce for fork and prune every thread except `st1` in the simulated child.
        let g = c.quiesce_for_fork();
        // SAFETY: test exercises single-threaded child cleanup keeping only `st1`.
        unsafe { g.after_fork_child(st1) };
        let live: Vec<*mut CpuState> = c
            .threads
            .iter()
            .map(|s| s.load(Ordering::Relaxed))
            .filter(|p| !p.is_null())
            .collect();
        assert_eq!(live, alloc::vec![st1]);
        c.detach(t1);
        // `t2` was pruned as a dead parent thread; drop it directly.
        drop(t2);
    }

    #[test]
    fn fill_l1_native_direct_falls_back_on_small_arena_and_tracks_128b_stubs() {
        // Small arena (< 128 MiB -> 0 islands): `fill_l1_native_direct` falls back
        // seamlessly to installing `fast_exit` in L1.
        let c = jit_cache();
        let mut t = c.attach().unwrap();
        let st = &mut *t.state as *mut CpuState;
        let rip = 0x7ff7_0010_0000u64;
        let fast_exit = 0x7ff8_0000_1234u64;
        // SAFETY: `st` is this thread's registered state (not in simulation).
        unsafe {
            c.fill_l1_native_direct(
                st,
                rip,
                rip,
                rip + 0x100,
                0x7ff8_0000_9999,
                fast_exit,
                0x7ff8_0000_5678,
            );
        }
        let base = l1_set_index(rip) * 2;
        let found = (0..2).any(|w| {
            let e = &t.l1.0[base + w];
            e.guest.load(Ordering::Relaxed) == rip && e.host.load(Ordering::Relaxed) == fast_exit
        });
        assert!(found, "small arena must fall back to fast_exit in L1");
        assert!(!c.is_persistent_ec_stub(fast_exit));
        assert_eq!(c.persistent_ec_stub_guest_rip(fast_exit), None);
        c.detach(t);
    }

    #[test]
    fn by_guest_page_buckets_stay_exact_across_page_boundaries_and_superblocks() {
        let c = clock_cache();
        // 1. Region crossing a 4 KiB boundary: `0x1ff8..0x2006` (14 bytes).
        let cross_code = [
            0x90u8, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // 8 nops (page 0x1000)
            0xb8, 42, 0, 0, 0,    // mov eax, 42 (page 0x2000)
            0xc3, // ret
        ];
        let mut tr_cross = armor_core::translate(&cross_code, 0x1ff8, &Options::default()).unwrap();
        assert_eq!(tr_cross.guest_len, 14);

        // 2. Superblock with Span 0 on `0x3000`, extra span 1 on SAME page `0x3800`,
        //    and extra span 2 crossing `0x5ffc..0x6004` (pages `0x5000` and `0x6000`).
        let mut tr_sb =
            armor_core::translate(&[0xb8, 7, 0, 0, 0, 0xc3], 0x3000, &Options::default()).unwrap();
        tr_sb.extra_spans.push(0x3800, 8);
        tr_sb.extra_spans.push(0x5ffc, 8);

        {
            let mut g = c.lock_code(None);
            let p1 = c
                .alloc(&mut g, region_bytes(&tr_cross, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                p1,
                0x1ff8,
                &mut tr_cross,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            );
            let p2 = c
                .alloc(&mut g, region_bytes(&tr_sb, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                p2,
                0x3000,
                &mut tr_sb,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            );
            assert_eq!(g.by_guest_count(0x1000), Some(1));
            assert_eq!(g.by_guest_count(0x2000), Some(1));
            // Same-page Span 0 + extra span 1 must NOT insert duplicate slots.
            assert_eq!(g.by_guest_count(0x3000), Some(1));
            assert_eq!(g.by_guest_count(0x5000), Some(1));
            assert_eq!(g.by_guest_count(0x6000), Some(1));
        }

        // Invalidating a single byte on the trailing page (`0x2002`) unlinks `0x1ff8`
        // and prunes BOTH `0x1000` and `0x2000` buckets.
        assert_eq!(c.invalidate(None, 0x2002, 0x2003), 1);
        assert!(c.lookup(0x1ff8).is_none());
        {
            let g = c.lock_code(None);
            assert!(!g.by_guest.contains_key(&0x1000));
            assert!(!g.by_guest.contains_key(&0x2000));
            assert_eq!(g.by_guest.len(), 3);
        }

        // Invalidating a byte on the trailing page of extra span 2 (`0x6002`)
        // unlinks the superblock and leaves `by_guest` completely empty.
        assert_eq!(c.invalidate(None, 0x6002, 0x6003), 1);
        assert!(c.lookup(0x3000).is_none());
        assert!(c.lock_code(None).by_guest.is_empty());
    }

    #[test]
    fn bloom_guards_never_miss_tracked_code_or_ro_pages() {
        let mut cfg = Config {
            arena_size: 256 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            smc: true,
            ..Config::default()
        };
        cfg.opts.policy = armor_core::policy::Policy::Proven;
        let c = Cache::new(ClockHost::new(), cfg).unwrap();

        // 1. Untracked data pages take the fast bloom-guard exit while still
        //    bumping `page_mut_seq` and maintaining `pending_protects`.
        let data_lo = 0x0040_0000u64;
        let data_hi = data_lo + 0x1000;
        let seq0 = c.page_mut_seq.load(Ordering::Acquire);
        c.begin_commit(data_lo, data_hi);
        c.end_commit(data_lo, data_hi, true, true, false);
        assert_eq!(c.page_mut_seq.load(Ordering::Acquire), seq0 + 2);
        c.begin_protect(data_lo, data_hi, false);
        assert!(c.is_protect_pending(data_lo));
        c.end_protect(data_lo, data_hi, true, true, false);
        assert!(!c.is_protect_pending(data_lo));
        assert_eq!(c.invalidate_readonly_hints(data_lo, data_hi), 0);

        // 2. Register a PE module with an RO range (including synthetic
        //    `identity.image_base == 0` where only `module.base` is set):
        //    `module_bloom` must NEVER miss it, and `invalidate_readonly_hints`
        //    must still unlink live RO-dependent translations.
        let mod_base = 0x1_2000_0000u64;
        let ro_page = mod_base + 0x2000;
        c.add_pe_hints(crate::hints::ModuleHints {
            base: mod_base,
            end: mod_base + 0x4000,
            readonly_ranges: alloc::vec![armor_core::policy::AddrRange::new(
                ro_page,
                ro_page + 0x1000,
            )],
            ..crate::hints::ModuleHints::default()
        });
        assert!(Cache::<ClockHost>::bloom_may_hit(
            &c.module_bloom,
            ro_page,
            ro_page + 0x1000
        ));
        let mut tr = armor_core::translate(
            &[0xb8, 1, 0, 0, 0, 0xc3],
            mod_base + 0x1000,
            &Options::default(),
        )
        .unwrap();
        tr.ro_ranges
            .push(armor_core::policy::AddrRange::new(ro_page, ro_page + 8));
        {
            let mut g = c.lock_code(None);
            let p = c
                .alloc(&mut g, region_bytes(&tr, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                p,
                mod_base + 0x1000,
                &mut tr,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                true,
                &[],
                false,
            );
        }
        c.cold.hints.lock_with(|| {}).mark_all_ro_cached();
        assert_eq!(c.invalidate_readonly_hints(ro_page, ro_page + 0x1000), 1);
        assert!(c.lookup(mod_base + 0x1000).is_none());

        // 3. Tracked code page: `page_bloom` is marked on insertion, so
        //    `begin_commit`/`end_commit` and `begin_protect`/`end_protect`
        //    NEVER miss it (clearing `known_rx`, bumping `generation`, and
        //    unlinking live translations).
        let code_page = 0x2_3000_0000u64;
        {
            let mut pg = c.pages.lock_with(|| {});
            Cache::<ClockHost>::bloom_mark(&c.page_bloom, code_page, code_page + 0x1000);
            pg.insert(
                code_page,
                PageRec {
                    known_rx: true,
                    generation: 10,
                    ..PageRec::default()
                },
            );
        }
        let mut tr2 =
            armor_core::translate(&[0xb8, 2, 0, 0, 0, 0xc3], code_page, &Options::default())
                .unwrap();
        {
            let mut g = c.lock_code(None);
            let p = c
                .alloc(&mut g, region_bytes(&tr2, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                p,
                code_page,
                &mut tr2,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            );
        }
        c.begin_commit(code_page, code_page + 0x1000);
        c.end_commit(code_page, code_page + 0x1000, true, true, false);
        assert!(c.lookup(code_page).is_none());
        {
            let pg = c.pages.lock_with(|| {});
            let rec = pg.get(&code_page).expect("tracked page");
            assert!(!rec.known_rx);
            assert!(rec.generation >= 12);
        }

        // Same verification for `begin_protect`/`end_protect`.
        let mut tr3 =
            armor_core::translate(&[0xb8, 3, 0, 0, 0, 0xc3], code_page, &Options::default())
                .unwrap();
        {
            let mut g = c.lock_code(None);
            let p = c
                .alloc(&mut g, region_bytes(&tr3, false, false, true, false))
                .unwrap();
            c.publish(
                &mut g,
                p,
                code_page,
                &mut tr3,
                false,
                true,
                false,
                false,
                false,
                MXCSR_ALL_MASKED,
                false,
                &[],
                false,
            );
        }
        c.begin_protect(code_page, code_page + 0x1000, false);
        assert!(c.is_protect_pending(code_page));
        c.end_protect(code_page, code_page + 0x1000, true, true, false);
        assert!(!c.is_protect_pending(code_page));
        assert!(c.lookup(code_page).is_none());
    }

    #[test]
    fn wrgsbase_disables_immutable_teb_and_flushes_relaxed_regions() {
        let mut cfg = Config {
            arena_size: 256 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 2,
            smc: false,
            check_fuel: false,
            ..Config::default()
        };
        cfg.opts.policy = armor_core::policy::Policy::Proven;
        cfg.opts.immutable_teb = true;
        let c = Cache::new(ClockHost::new(), cfg).unwrap();
        assert_eq!(c.teb_state.load(Ordering::Acquire), TEB_IMMUTABLE);

        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        // PC1: `mov rax, gs:[0x30]; ret` — relaxed via PROOF_IMMUTABLE_TEB initially.
        const PC1: u64 = 0x10_0000;
        const TEB_LOAD: [u8; 10] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, 0xc3];
        // PC2: `wrgsbase rcx` — mutates GS base and ends the region.
        const PC2: u64 = 0x10_1000;
        const WRGS: [u8; 5] = [0xf3, 0x48, 0x0f, 0xae, 0xd9];
        let fetch = |pc: u64, buf: &mut [u8]| -> usize {
            let src: &[u8] = match pc {
                PC1 => &TEB_LOAD,
                PC2 => &WRGS,
                _ => return 0,
            };
            let n = src.len().min(buf.len());
            buf[..n].copy_from_slice(&src[..n]);
            n
        };

        // 1. Before WRGSBASE: `gs:[0x30]` compiles with `PROOF_IMMUTABLE_TEB`.
        assert!(c.compile(st, PC1, MXCSR_ALL_MASKED, &fetch).is_ok());
        assert!(c.lookup(PC1).is_some());
        assert_eq!(c.lock_code(None).teb_blocks, 1);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 0);

        // 2. First translated `WRGSBASE` disables `immutable_teb` and flushes PC1.
        assert!(c.compile(st, PC2, MXCSR_ALL_MASKED, &fetch).is_ok());
        assert_eq!(c.teb_state.load(Ordering::Acquire), TEB_DYNAMIC);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 1);
        assert!(
            c.lookup(PC1).is_none(),
            "prior PROOF_IMMUTABLE_TEB region must be flushed on first WRGSBASE"
        );
        assert!(c.lookup(PC2).is_some());

        // 3. Recompiling `gs:[0x30]` after `WRGSBASE` keeps full `Ordering::Tso`.
        assert!(c.compile(st, PC1, MXCSR_ALL_MASKED, &fetch).is_ok());
        assert_eq!(
            c.lock_code(None).teb_blocks,
            0,
            "gs:[0x30] must not relax via PROOF_IMMUTABLE_TEB after WRGSBASE"
        );
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 1);
        c.detach(t);
    }

    #[test]
    fn revoke_wrap_guard_flushes_and_disables_future_folding() {
        let mut cfg = Config {
            arena_size: 256 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 2,
            smc: false,
            check_fuel: false,
            ..Config::default()
        };
        cfg.opts.mode = Mode::X86;
        cfg.opts.policy = armor_core::policy::Policy::Proven;
        cfg.opts.wrap_guard_ends = true;
        let c = Cache::new(ClockHost::new(), cfg).unwrap();
        assert_eq!(c.wrap_guard_state.load(Ordering::Acquire), WG_ACTIVE);

        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const PC: u64 = 0x10_0000;
        // `mov eax, [ebp - 0x10]; mov [ebp - 4], eax; ret`
        const CODE: &[u8] = &[0x8b, 0x45, 0xf0, 0x89, 0x45, 0xfc, 0xc3];
        let fetch = |rip: u64, buf: &mut [u8]| -> usize {
            if rip != PC {
                return 0;
            }
            let n = CODE.len().min(buf.len());
            buf[..n].copy_from_slice(&CODE[..n]);
            n
        };

        assert!(c.compile(st, PC, MXCSR_ALL_MASKED, &fetch).is_ok());
        assert!(c.lookup(PC).is_some());
        let len_with_ends = c.lock_code(None).epoch_hot_bytes;

        c.revoke_wrap_guard(Some(st));
        assert_eq!(c.wrap_guard_state.load(Ordering::Acquire), WG_REVOKED);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 1);
        assert!(c.lookup(PC).is_none());

        // Recompiling after revocation must keep full 32-bit wrap ALU (`sub w` per access).
        assert!(c.compile(st, PC, MXCSR_ALL_MASKED, &fetch).is_ok());
        let len_after_revoke = c.lock_code(None).epoch_hot_bytes;
        assert!(
            len_after_revoke > len_with_ends,
            "recompiled block after revoke must emit 32-bit wrap ALU ({len_after_revoke} vs {len_with_ends})"
        );
        // Second call is an idempotent no-op (no second flush).
        c.revoke_wrap_guard(Some(st));
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 1);
        c.detach(t);
    }

    const DISK_TEB_BASE: u64 = 0x1_8000_0000;
    const DISK_TEB_PC1: u64 = DISK_TEB_BASE + 0x1000;
    const DISK_TEB_PC2: u64 = 0x10_1000;

    fn disk_teb_fetch(pc: u64, buf: &mut [u8]) -> usize {
        let src: &[u8] = match pc {
            DISK_TEB_PC1 => &[0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0, 0, 0, 0xc3],
            DISK_TEB_PC2 => &[0xf3, 0x48, 0x0f, 0xae, 0xd9],
            _ => return 0,
        };
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        n
    }

    fn disk_teb_cache(
        files: &std::sync::Arc<std::sync::Mutex<BTreeMap<alloc::string::String, Vec<u8>>>>,
        verified: bool,
    ) -> Cache<ClockHost> {
        let mut cfg = Config {
            arena_size: 256 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            smc: false,
            check_fuel: false,
            disk_cache: true,
            ..Config::default()
        };
        cfg.opts.policy = armor_core::policy::Policy::Proven;
        cfg.opts.immutable_teb = true;
        let mut h = ClockHost::new();
        h.files = std::sync::Arc::clone(files);
        h.prots
            .lock_with(|| {})
            .insert(DISK_TEB_PC1, Prot::ReadExec);
        let c = Cache::new(h, cfg).unwrap();
        let text = alloc::vec![armor_core::policy::AddrRange::new(
            DISK_TEB_PC1,
            DISK_TEB_PC1 + 0x1000
        )];
        c.add_pe_hints(crate::hints::ModuleHints {
            base: DISK_TEB_BASE,
            end: DISK_TEB_BASE + 0x1_0000,
            identity: crate::hints::PeIdentity {
                image_base: DISK_TEB_BASE,
                time_date_stamp: 1,
                size_of_image: 0x1_0000,
                checksum: 2,
                header_hash: 3,
            },
            exec_ranges: if verified { Vec::new() } else { text.clone() },
            code_ranges: text,
            ..Default::default()
        });
        c
    }

    fn disk_teb_seed(
        verified: bool,
    ) -> std::sync::Arc<std::sync::Mutex<BTreeMap<alloc::string::String, Vec<u8>>>> {
        let files = Default::default();
        let c = disk_teb_cache(&files, verified);
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        assert!(
            c.compile(st, DISK_TEB_PC1, MXCSR_ALL_MASKED, &disk_teb_fetch)
                .is_ok()
        );
        assert_eq!(c.lock_code(None).teb_blocks, 1);
        assert_eq!(c.save_disk_caches(), 1);
        c.detach(t);
        files
    }

    #[test]
    fn verified_disk_teb_block_is_flushed_on_wrgsbase() {
        let files = disk_teb_seed(true);
        let c = disk_teb_cache(&files, true);
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        assert!(
            c.compile(st, DISK_TEB_PC1, MXCSR_ALL_MASKED, &disk_teb_fetch)
                .is_ok()
        );
        assert_eq!(c.stats.disk_verified.load(Ordering::Relaxed), 1);
        assert!(
            c.compile(st, DISK_TEB_PC2, MXCSR_ALL_MASKED, &disk_teb_fetch)
                .is_ok()
        );
        assert_eq!(c.teb_state.load(Ordering::Acquire), TEB_DYNAMIC);
        assert!(
            c.lookup(DISK_TEB_PC1).is_none(),
            "verified .armorcache TEB block must be flushed on first WRGSBASE"
        );
        c.detach(t);
    }

    #[test]
    fn eager_disk_teb_block_is_flushed_on_wrgsbase() {
        let files = disk_teb_seed(false);
        let c = disk_teb_cache(&files, false);
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        assert!(
            c.compile(st, DISK_TEB_PC1, MXCSR_ALL_MASKED, &disk_teb_fetch)
                .is_ok()
        );
        assert_eq!(c.stats.disk_loaded.load(Ordering::Relaxed), 1);
        assert!(
            c.compile(st, DISK_TEB_PC2, MXCSR_ALL_MASKED, &disk_teb_fetch)
                .is_ok()
        );
        assert!(c.lookup(DISK_TEB_PC1).is_none());
        c.detach(t);
    }

    #[test]
    fn inflight_disk_load_does_not_publish_after_teb_dynamic() {
        let files = disk_teb_seed(false);
        let c = std::sync::Arc::new(disk_teb_cache(&files, false));
        c.host.pause_read.store(true, Ordering::Release);
        let c1 = std::sync::Arc::clone(&c);
        let th = std::thread::spawn(move || {
            let mut t = c1.attach().unwrap();
            let st: *mut CpuState = &mut *t.state;
            assert!(
                c1.compile(st, DISK_TEB_PC1, MXCSR_ALL_MASKED, &disk_teb_fetch)
                    .is_ok()
            );
            c1.detach(t);
        });
        while !c.host.read_entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        assert!(
            c.compile(st, DISK_TEB_PC2, MXCSR_ALL_MASKED, &disk_teb_fetch)
                .is_ok()
        );
        assert_eq!(c.teb_state.load(Ordering::Acquire), TEB_DYNAMIC);
        c.host.read_release.store(true, Ordering::Release);
        th.join().unwrap();
        assert_eq!(
            c.stats.disk_loaded.load(Ordering::Relaxed),
            0,
            "in-flight .armorcache load must not publish after TEB_DYNAMIC"
        );
        c.detach(t);
    }

    #[test]
    fn after_fork_child_clears_inherited_protect_pending() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        let p = 0x54_0000u64;
        assert!(c.track_pages(st, p, p + 16).is_some());
        // Another parent thread sits between begin_protect and end_protect (its mprotect).
        c.begin_protect(p, p + 0x1000, false);
        let g = c.quiesce_for_fork();
        // SAFETY: models the child process where only `st` survives.
        unsafe { g.after_fork_child(st) };
        let rec = *c.pages.lock_with(|| {}).get(&p).unwrap();
        assert!(!rec.busy);
        assert_eq!(rec.protect_pending, 0);
        assert!(!c.is_protect_pending(p));
        assert!(
            (0..1000).any(|_| c.track_pages(st, p, p + 16).is_some()),
            "fork child must not stay wedged by inherited protect_pending"
        );
        c.detach(t);
    }

    #[test]
    fn cache_size_stays_under_chkstk_budget() {
        // Callers such as ARM64EC `process_init` / `selftest` construct
        // `Result<Cache<H>, Error>` by value on a 4 KiB `__chkstk`-free stack
        // frame, so `size_of::<Cache<H>>()` must remain well under 1,792 B.
        assert!(
            core::mem::size_of::<Cache<ClockHost>>() <= 1792,
            "Cache<ClockHost> grew to {} bytes (> 1792 B __chkstk budget)",
            core::mem::size_of::<Cache<ClockHost>>(),
        );
    }

    #[test]
    fn limbo_l2_reclaims_without_flushing_code_or_l1() {
        let c = clock_cache();
        let mut t1 = c.attach().unwrap();
        let mut t2 = c.attach().unwrap();
        let st1: *mut CpuState = &mut *t1.state;
        let st2: *mut CpuState = &mut *t2.state;
        let epoch0 = c.epoch();

        // Force an L2 swap into `limbo_l2` without flushing.
        {
            let mut g = c.lock_code(Some(st1));
            let bigger = Box::into_raw(Box::new(c.l2().grown()));
            let old = c.shared.l2.swap(bigger, Ordering::AcqRel);
            g.limbo_l2.push(old);
            c.has_limbo_l2.store(true, Ordering::Release);
            assert_eq!(g.limbo_l2.len(), 1);
        }

        // Case 1: t2 is out of simulation (W_IN_SIM == 0) -> immediate single-call reclaim!
        c.try_reclaim_limbo_l2(Some(st1));
        {
            let g = c.lock_code(Some(st1));
            assert!(g.limbo_l2.is_empty() && g.limbo_l2_pending.is_empty());
        }
        assert_eq!(c.epoch(), epoch0, "must not bump flush epoch");
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 0);

        // Case 2: t2 IS in simulation (W_IN_SIM == 1) -> phase 1 sets L2_QUIESCE,
        // keeps table alive while busy, then phase 2 frees it once t2 polls.
        c.enter_sim(st2);
        {
            let mut g = c.lock_code(Some(st1));
            let bigger = Box::into_raw(Box::new(c.l2().grown()));
            let old = c.shared.l2.swap(bigger, Ordering::AcqRel);
            g.limbo_l2.push(old);
            c.has_limbo_l2.store(true, Ordering::Release);
        }
        c.try_reclaim_limbo_l2(Some(st1));
        {
            let g = c.lock_code(Some(st1));
            assert!(g.limbo_l2.is_empty());
            assert_eq!(g.limbo_l2_pending.len(), 1, "must wait for active t2");
        }
        // SAFETY: `st2` is a live registered thread state.
        let poll1 = unsafe { word(st2, W_POLL).load(Ordering::Acquire) };
        assert_ne!(poll1 & L2_QUIESCE, 0);
        // Second call while t2 still hasn't polled keeps table alive.
        c.try_reclaim_limbo_l2(Some(st1));
        assert_eq!(c.lock_code(Some(st1)).limbo_l2_pending.len(), 1);
        // t2 reaches a guest poll boundary (clears L2_QUIESCE, does NOT clear L1/RAS).
        assert!(c.serve_poll(st2, &mut t2.maint_ticks).is_none());
        // SAFETY: `st2` cleared L2_QUIESCE in `serve_poll`.
        let poll2 = unsafe { word(st2, W_POLL).load(Ordering::Acquire) };
        assert_eq!(poll2 & L2_QUIESCE, 0);
        // Phase 2 now reclaims cleanly with 0 flushes.
        c.try_reclaim_limbo_l2(Some(st1));
        {
            let g = c.lock_code(Some(st1));
            assert!(g.limbo_l2.is_empty() && g.limbo_l2_pending.is_empty());
        }
        assert!(!c.has_limbo_l2.load(Ordering::Acquire));
        assert_eq!(c.epoch(), epoch0);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 0);
        c.leave_sim(st2);
        c.detach(t2);
        c.detach(t1);
    }

    #[test]
    fn flush_does_not_free_l2_retired_after_step1() {
        extern crate std;
        let c = alloc::sync::Arc::new(clock_cache());
        let mut t2 = c.attach().unwrap();
        let mut t3 = c.attach().unwrap();
        let st2: *mut CpuState = &mut *t2.state;
        let st3: *mut CpuState = &mut *t3.state;

        c.enter_sim(st2);
        c.enter_sim(st3);

        // Retire `t_before` into `limbo_l2` BEFORE `flush` starts.
        {
            let mut g = c.lock_code(Some(st2));
            let bigger = Box::into_raw(Box::new(c.l2().grown()));
            let t_before = c.shared.l2.swap(bigger, Ordering::AcqRel);
            g.limbo_l2.push(t_before);
            c.has_limbo_l2.store(true, Ordering::Release);
        }

        // Start `flush` on a background thread; `t3` stays un-acked so `flush`
        // pauses deterministically in step 3 after step 1 + step 2 completed.
        let c_bg = alloc::sync::Arc::clone(&c);
        let flusher = std::thread::spawn(move || {
            c_bg.flush(None);
        });

        // Wait until `t2` observes `FLUSH` (step 1 + step 2 done).
        loop {
            // SAFETY: `st2` is registered and live.
            let p = unsafe { word(st2, W_POLL).load(Ordering::Acquire) };
            if p & FLUSH != 0 {
                break;
            }
            std::thread::yield_now();
        }
        // `t2` acks epoch `e` and resumes simulation on the post-flush L2, then
        // retires `t_after` into `limbo_l2` WHILE `flush` is still in step 3.
        assert!(c.serve_poll(st2, &mut t2.maint_ticks).is_none());
        let t_after = {
            let mut g = c.lock_code(Some(st2));
            let bigger = Box::into_raw(Box::new(c.l2().grown()));
            let old = c.shared.l2.swap(bigger, Ordering::AcqRel);
            g.limbo_l2.push(old);
            c.has_limbo_l2.store(true, Ordering::Release);
            old
        };

        // Release `t3` so `flush` executes step 5 and completes.
        assert!(c.serve_poll(st3, &mut t3.maint_ticks).is_none());
        flusher.join().unwrap();

        // Step 5 MUST NOT have freed `t_after` (which was retired after step 1).
        {
            let g = c.lock_code(Some(st2));
            assert_eq!(g.limbo_l2.len(), 1, "t_after must survive flush step 5");
            assert_eq!(g.limbo_l2[0], t_after);
        }
        assert!(c.has_limbo_l2.load(Ordering::Acquire));
        // SAFETY: `t_after` is still live and owned by `g.limbo_l2`.
        let probe = unsafe { (*t_after).get(0xdead_beef) };
        assert_eq!(probe, None);

        // Next quiesce round cleanly reclaims `t_after`.
        c.leave_sim(st2);
        c.leave_sim(st3);
        c.try_reclaim_limbo_l2(Some(st2));
        {
            let g = c.lock_code(Some(st2));
            assert!(g.limbo_l2.is_empty() && g.limbo_l2_pending.is_empty());
        }
        assert!(!c.has_limbo_l2.load(Ordering::Acquire));
        c.detach(t3);
        c.detach(t2);
    }

    #[test]
    fn huge_code_advise_fires_one_band_ahead_before_first_write() {
        const HUGE: usize = 2 << 20;
        #[derive(Clone, Copy, Debug)]
        enum Ev {
            Advise(usize, usize),
            Write(usize),
        }
        struct ThpOrderHost {
            events: SpinLock<Vec<Ev>>,
        }
        impl crate::host::Host for ThpOrderHost {
            fn features(&self) -> crate::host::HostFeatures {
                crate::host::HostFeatures::default()
            }
            fn code_mem(&self, len: usize) -> Result<crate::host::CodeMem, crate::host::HostError> {
                let layout = core::alloc::Layout::from_size_align(len, HUGE)
                    .map_err(|_| crate::host::HostError(-1))?;
                // SAFETY: valid 2 MiB-aligned non-zero layout; leaked intentionally for test lifetime.
                let p = unsafe { alloc::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    Err(crate::host::HostError(-1))
                } else {
                    Ok(crate::host::CodeMem {
                        exec: p,
                        write: p,
                        len,
                    })
                }
            }
            unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
                self.events.lock_with(|| {}).push(Ev::Write(exec as usize));
                // SAFETY: `exec` points to writable memory from `code_mem`.
                unsafe {
                    core::ptr::copy_nonoverlapping(bytes.as_ptr(), exec as *mut u8, bytes.len())
                };
            }
            fn advise_huge_code(&self, exec: *const u8, len: usize) {
                self.events
                    .lock_with(|| {})
                    .push(Ev::Advise(exec as usize, len));
            }
            unsafe fn flush_icache(&self, _exec: *const u8, _len: usize) {}
            fn barrier_mode(&self) -> crate::host::BarrierMode {
                crate::host::BarrierMode::Fence
            }
            fn process_barrier(&self) {}
            fn alloc(&self, len: usize, _prot: Prot) -> Result<*mut u8, crate::host::HostError> {
                let layout = core::alloc::Layout::from_size_align(len, 4096)
                    .map_err(|_| crate::host::HostError(-1))?;
                // SAFETY: valid page-aligned non-zero layout.
                let p = unsafe { alloc::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    Err(crate::host::HostError(-1))
                } else {
                    Ok(p)
                }
            }
            unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
                if let Ok(layout) = core::alloc::Layout::from_size_align(len, 4096) {
                    // SAFETY: allocated by `alloc` with matching layout.
                    unsafe { alloc::alloc::dealloc(addr, layout) };
                }
            }
            fn protect(
                &self,
                _addr: u64,
                _len: usize,
                _prot: Prot,
            ) -> Result<Prot, crate::host::HostError> {
                Ok(Prot::ReadWriteExec)
            }
            fn query(&self, addr: u64) -> Option<crate::host::MemInfo> {
                Some(crate::host::MemInfo {
                    base: addr & !0xfff,
                    len: 0x1000,
                    prot: Prot::ReadWriteExec,
                    committed: true,
                })
            }
            fn page_size(&self) -> usize {
                4096
            }
            fn yield_now(&self) {}
            fn now_ns(&self) -> u64 {
                0
            }
            fn log(&self, _bytes: &[u8]) {}
            fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
                None
            }
        }

        let host = ThpOrderHost {
            events: SpinLock::new(Vec::new()),
        };
        let cfg = Config {
            arenas: 2,
            arena_size: 6 << 20, // 3 x 2 MiB bands per arena
            smc: false,
            ..Config::default()
        };
        let c = Cache::new(host, cfg).unwrap();
        let base = c.arena_base(0) as usize;
        let first_aligned = (base + HUGE - 1) & !(HUGE - 1);
        assert!(first_aligned + 2 * HUGE <= base + c.cfg.arena_size);

        // Band 0 MUST already have been advised in `Cache::new` before any write into band 0.
        {
            let evs = c.host.events.lock_with(|| {});
            let advised0 = evs
                .iter()
                .position(|&e| matches!(e, Ev::Advise(a, l) if a <= first_aligned && a + l >= first_aligned + HUGE));
            let wrote0 = evs.iter().position(
                |&e| matches!(e, Ev::Write(a) if a >= first_aligned && a < first_aligned + HUGE),
            );
            assert!(
                advised0.is_some(),
                "band 0 must be advised before first write: {evs:?}"
            );
            assert!(
                wrote0.is_none() || advised0.unwrap() < wrote0.unwrap(),
                "band 0 advise must precede first band 0 write: {evs:?}"
            );
        }

        // Write into band 0 (used_end inside band 0): band 1 MUST be advised BEFORE any write into band 1.
        let band0_off = (first_aligned - base) + 64;
        // SAFETY: within arena 0 writable memory.
        unsafe {
            c.host
                .write_code((base + band0_off) as *const u8, &[0u8; 4])
        };
        c.maybe_advise_huge_code(0, band0_off + 4);
        let band1 = first_aligned + HUGE;
        // SAFETY: within arena 0 writable memory.
        unsafe { c.host.write_code(band1 as *const u8, &[0u8; 4]) };
        c.maybe_advise_huge_code(0, (band1 - base) + 4);

        let evs = c.host.events.lock_with(|| {});
        let advised1 = evs
            .iter()
            .position(|&e| matches!(e, Ev::Advise(a, l) if a <= band1 && a + l >= band1 + HUGE))
            .expect("band 1 must be advised");
        let wrote1 = evs
            .iter()
            .position(|&e| matches!(e, Ev::Write(a) if a >= band1 && a < band1 + HUGE))
            .expect("test wrote band 1");
        assert!(
            advised1 < wrote1,
            "band 1 advise ({advised1}) must fire BEFORE first band 1 write ({wrote1}): {evs:?}"
        );
    }

    #[test]
    fn serve_poll_ticks_reclaim_limbo_l2_and_idle_cold_cache_without_compile_miss() {
        static FAKE_VIEW: [u8; 64] = [0u8; 64];
        unsafe fn noop_unmap(_: *const u8, _: usize) {}
        struct MaintHost {
            now: AtomicU64,
            cold_advises: AtomicU64,
        }
        impl crate::host::Host for MaintHost {
            fn features(&self) -> crate::host::HostFeatures {
                crate::host::HostFeatures::default()
            }
            fn code_mem(&self, len: usize) -> Result<crate::host::CodeMem, crate::host::HostError> {
                let mut v = alloc::vec![0u8; len].into_boxed_slice();
                let p = v.as_mut_ptr();
                core::mem::forget(v);
                Ok(crate::host::CodeMem {
                    exec: p,
                    write: p,
                    len,
                })
            }
            unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
                // SAFETY: `exec` points to writable memory from `code_mem`.
                unsafe {
                    core::ptr::copy_nonoverlapping(bytes.as_ptr(), exec as *mut u8, bytes.len())
                };
            }
            fn advise_cold_cache(&self, _ptr: *const u8, _len: usize) {
                self.cold_advises.fetch_add(1, Ordering::Relaxed);
            }
            unsafe fn flush_icache(&self, _exec: *const u8, _len: usize) {}
            fn barrier_mode(&self) -> crate::host::BarrierMode {
                crate::host::BarrierMode::Fence
            }
            fn process_barrier(&self) {}
            fn alloc(&self, len: usize, _prot: Prot) -> Result<*mut u8, crate::host::HostError> {
                let layout = core::alloc::Layout::from_size_align(len, 4096)
                    .map_err(|_| crate::host::HostError(-1))?;
                // SAFETY: valid page-aligned non-zero layout.
                let p = unsafe { alloc::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    Err(crate::host::HostError(-1))
                } else {
                    Ok(p)
                }
            }
            unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
                if let Ok(layout) = core::alloc::Layout::from_size_align(len, 4096) {
                    // SAFETY: allocated by `alloc` with matching layout.
                    unsafe { alloc::alloc::dealloc(addr, layout) };
                }
            }
            fn protect(
                &self,
                _addr: u64,
                _len: usize,
                _prot: Prot,
            ) -> Result<Prot, crate::host::HostError> {
                Ok(Prot::ReadWriteExec)
            }
            fn query(&self, addr: u64) -> Option<crate::host::MemInfo> {
                Some(crate::host::MemInfo {
                    base: addr & !0xfff,
                    len: 0x1000,
                    prot: Prot::ReadWriteExec,
                    committed: true,
                })
            }
            fn page_size(&self) -> usize {
                4096
            }
            fn yield_now(&self) {}
            fn now_ns(&self) -> u64 {
                self.now.load(Ordering::Relaxed)
            }
            fn log(&self, _bytes: &[u8]) {}
            fn env(&self, _name: &str, _buf: &mut [u8]) -> Option<usize> {
                None
            }
        }

        let host = MaintHost {
            now: AtomicU64::new(1_000_000_000),
            cold_advises: AtomicU64::new(0),
        };
        let cfg = Config {
            arenas: 2,
            arena_size: 4 << 20,
            smc: false,
            disk_cache: true,
            ..Config::default()
        };
        let c = Cache::new(host, cfg).unwrap();
        let mut t1 = c.attach().unwrap();
        let st1: *mut CpuState = &mut *t1.state;

        // Install a retired L2 table and a mapped `LazyExec` backing.
        {
            let mut g = c.lock_code(Some(st1));
            let bigger = Box::into_raw(Box::new(c.l2().grown()));
            let old = c.shared.l2.swap(bigger, Ordering::AcqRel);
            g.limbo_l2.push(old);
            c.has_limbo_l2.store(true, Ordering::Release);
        }
        {
            // SAFETY: static slice outlives test, `noop_unmap` is a no-op.
            let buf = unsafe {
                crate::CacheBuf::from_mapped(FAKE_VIEW.as_ptr(), FAKE_VIEW.len(), noop_unmap)
            };
            let id = crate::hints::PeIdentity {
                image_base: 0x2000_0000,
                time_date_stamp: 1,
                size_of_image: 0x10_0000,
                checksum: 2,
                header_hash: 3,
            };
            let mut d = c.cold.disk.lock_with(|| {});
            d.register_module(
                id,
                0x2010_0000,
                alloc::vec![armor_core::policy::AddrRange {
                    start: 0x2000_1000,
                    end: 0x2000_4000,
                }],
            );
            let le = crate::diskcache::LazyExec::from_backing(
                Arc::new(buf),
                alloc::vec![(0x1000, 0)],
                None,
            )
            .unwrap();
            d.finish_load_indexed(
                0x2000_0000,
                Vec::new(),
                Vec::new(),
                0,
                None,
                Some(le),
                Vec::new(),
                None,
                Vec::new(),
            );
            // Record one warm read at t = 1 s.
            let _ = d.lookup_lazy_exec_cluster(0x2000_1000, 1_000_000_000);
        }

        // First `serve_poll` initializes `disk_checkpoint_ns` at t = 1 s.
        assert!(c.serve_poll(st1, &mut t1.maint_ticks).is_none());
        assert_eq!(c.host.cold_advises.load(Ordering::Relaxed), 0);

        // Advance clock to t = 20 s (> 15 s idle) and hit warm `serve_poll` 64 times
        // with ZERO compile misses: must reclaim `limbo_l2` AND advise cold cache!
        c.host.now.store(20_000_000_000, Ordering::Relaxed);
        for _ in 0..64 {
            assert!(c.serve_poll(st1, &mut t1.maint_ticks).is_none());
        }
        assert!(
            !c.has_limbo_l2.load(Ordering::Acquire),
            "warm serve_poll ticks must reclaim limbo_l2"
        );
        assert_eq!(
            c.host.cold_advises.load(Ordering::Relaxed),
            1,
            "warm serve_poll ticks must fire 15 s idle cold-cache pageout"
        );
        c.detach(t1);
    }

    #[test]
    fn after_fork_child_resets_l2_reclaim_owner() {
        let c = clock_cache();
        let mut t1 = c.attach().unwrap();
        let st1: *mut CpuState = &mut *t1.state;
        // Simulate a parent thread holding `l2_reclaim_owner` at `fork()` time.
        c.l2_reclaim_owner.store(true, Ordering::Release);
        {
            let mut g = c.lock_code(Some(st1));
            let bigger = Box::into_raw(Box::new(c.l2().grown()));
            let old = c.shared.l2.swap(bigger, Ordering::AcqRel);
            g.limbo_l2.push(old);
            c.has_limbo_l2.store(true, Ordering::Release);
        }
        let guard = c.quiesce_for_fork();
        // SAFETY: single-threaded test simulating post-fork child cleanup.
        unsafe { guard.after_fork_child(st1) };
        assert!(!c.l2_reclaim_owner.load(Ordering::Acquire));
        // Child must be able to reclaim `limbo_l2` immediately.
        c.try_reclaim_limbo_l2(Some(st1));
        assert!(!c.has_limbo_l2.load(Ordering::Acquire));
        assert!(c.lock_code(Some(st1)).limbo_l2.is_empty());
        c.detach(t1);
    }

    #[test]
    fn flush_bumps_epoch_only_after_l2_swap() {
        extern crate std;
        let c = alloc::sync::Arc::new(clock_cache());
        let mut t_reader = c.attach().unwrap();
        let st_r: *mut CpuState = &mut *t_reader.state;
        c.enter_sim(st_r);

        // Seed some tracked pages so step 1 performs work before the L2 swap,
        // maximizing the window where an early epoch bump would be observed.
        {
            let mut pg = c.pages.lock_with(|| {});
            for k in 0..256u64 {
                pg.insert(0x4000_0000 + (k << 12), PageRec::default());
            }
        }

        let done = alloc::sync::Arc::new(AtomicBool::new(false));
        let c_bg = alloc::sync::Arc::clone(&c);
        let done_bg = alloc::sync::Arc::clone(&done);
        let flusher = std::thread::spawn(move || {
            for _ in 0..120 {
                c_bg.flush(None);
            }
            done_bg.store(true, Ordering::Release);
        });

        let mut last_epoch = c.epoch();
        let mut last_l2 = c.shared.l2.load(Ordering::Acquire);
        let mut observed_advances = 0usize;
        while !done.load(Ordering::Acquire) {
            // Simulate a thread returning with a stale `FLUSH` bit already set:
            // if `epoch` bumped BEFORE `shared.l2.swap`, acking the new epoch
            // would still observe `last_l2` (which step 5 is about to free!).
            // SAFETY: `st_r` is this thread's live registered state.
            unsafe {
                word(st_r, W_POLL).fetch_or(FLUSH, Ordering::AcqRel);
                c.ack_if_flush(st_r);
            }
            // SAFETY: `st_r` is this thread's live registered state.
            let acked = unsafe { word(st_r, W_ACK_EPOCH).load(Ordering::Acquire) };
            let cur_l2 = c.shared.l2.load(Ordering::Acquire);
            if acked > last_epoch {
                assert_ne!(
                    cur_l2, last_l2,
                    "epoch advanced ({last_epoch} -> {acked}) before shared.l2 swapped!"
                );
                // SAFETY: `cur_l2` is the post-swap live table (protected by `W_IN_SIM == 1`).
                let _ = unsafe { (*cur_l2).get(0xdead_beef) };
                last_epoch = acked;
                last_l2 = cur_l2;
                observed_advances += 1;
            }
        }
        c.leave_sim(st_r);
        flusher.join().unwrap();
        assert!(observed_advances > 0, "reader must observe flushes");
        c.detach(t_reader);
    }

    /// #1: Cross-region dead-flag elision fires on SMC-Protected (`!checked()`,
    /// `immutable == false`) targets AND unlinks callers on both full-page write
    /// faults and mid-target cold-lookahead patch faults (`COLD_FLAG_LOOKAHEAD`).
    #[test]
    fn protected_rwx_cross_region_dead_flags_and_smc_invalidation() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const P_CALLER: u64 = 0x10_0000;
        const P_TARGET: u64 = 0x10_1000;
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(P_CALLER, Prot::ReadWriteExec);
            pr.insert(P_TARGET, Prot::ReadWriteExec);
        }
        // Target on Protected RWX page P_TARGET: `xor eax, eax; ret` (entry_flags_live == 0).
        let tgt_dead: &[u8] = &[0x31, 0xc0, 0xc3];
        // Caller on Protected RWX page P_CALLER: `add eax, 1; call P_TARGET; ret`
        // (`CallDirect` always exits the region and queries `target_flags_cb(P_TARGET)`).
        let mut caller = [0u8; 9];
        caller[0..3].copy_from_slice(&[0x83, 0xc0, 0x01]); // add eax, 1
        caller[3] = 0xe8; // call rel32 (next ip = P_CALLER + 8)
        caller[4..8].copy_from_slice(&(0x1000i32 - 8).to_le_bytes());
        caller[8] = 0xc3;

        let fetch_dead = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if pc >= P_CALLER && pc < P_CALLER + caller.len() as u64 {
                &caller[(pc - P_CALLER) as usize..]
            } else if pc >= P_TARGET && pc < P_TARGET + tgt_dead.len() as u64 {
                &tgt_dead[(pc - P_TARGET) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };

        // 1. Compile Protected target (must be non-immutable, non-checked, entry_flags_live == 0).
        let tgt_t = c
            .compile(st, P_TARGET, MXCSR_ALL_MASKED, &fetch_dead)
            .unwrap();
        let tinfo = c.region_of_entry(tgt_t.entry);
        assert!(
            !tinfo.immutable(),
            "Protected RWX target has immutable == false"
        );
        assert!(!tinfo.checked());
        assert_eq!(tinfo.entry_flags_live(), 0);

        // 2. Compile Protected caller: must narrow flags using `P_TARGET` and record
        //    `flag_deps_by_target[P_TARGET]`.
        let caller_t = c
            .compile(st, P_CALLER, MXCSR_ALL_MASKED, &fetch_dead)
            .unwrap();
        let hot_narrow = {
            let info = c.region_of_entry(caller_t.entry);
            info.end - info.entry
        };
        assert!(
            c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&P_TARGET),
            "Protected caller must register flag_deps_by_target[P_TARGET]"
        );

        // 3. SMC write fault on P_TARGET: must immediately unlink BOTH P_TARGET and P_CALLER!
        assert!(c.on_write_fault(P_TARGET));
        assert!(
            c.lookup(P_TARGET).is_none(),
            "P_TARGET unlinked on write fault"
        );
        assert!(
            c.lookup(P_CALLER).is_none(),
            "P_CALLER must be unlinked when Protected flag-dep target changes"
        );
        assert!(
            !c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&P_TARGET),
            "flag_deps_by_target[P_TARGET] must be drained"
        );

        // 4. Recompile target as `pushfq; pop rdx; sbb eax, eax; ret` (reads ALL flags)
        //    -> caller must materialize full flags, strictly larger than `hot_narrow`.
        let tgt_all: &[u8] = &[0x9c, 0x5a, 0x19, 0xc0, 0xc3];
        let fetch_all = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if pc >= P_CALLER && pc < P_CALLER + caller.len() as u64 {
                &caller[(pc - P_CALLER) as usize..]
            } else if pc >= P_TARGET && pc < P_TARGET + tgt_all.len() as u64 {
                &tgt_all[(pc - P_TARGET) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };
        let _ = c
            .compile(st, P_TARGET, MXCSR_ALL_MASKED, &fetch_all)
            .unwrap();
        let caller_all = c
            .compile(st, P_CALLER, MXCSR_ALL_MASKED, &fetch_all)
            .unwrap();
        let hot_with_flags = {
            let info = c.region_of_entry(caller_all.entry);
            info.end - info.entry
        };
        assert!(
            hot_narrow < hot_with_flags,
            "narrowed caller ({hot_narrow} B) must be strictly smaller than flag-live caller ({hot_with_flags} B)"
        );

        // 5. Cold same-page 48-byte lookahead: patch mid-target (`+4` bytes after cold target)
        //    via `invalidate_hit_ex(..., bytes_changed: true)` must unlink the caller!
        const P_SAME: u64 = 0x10_2000;
        const COLD_TGT: u64 = P_SAME + 0x400;
        c.host
            .prots
            .lock_with(|| {})
            .insert(P_SAME, Prot::ReadWriteExec);
        let mut page = [0x90u8; 0x440];
        // P_SAME+0: `add eax, 1; call P_SAME+0x400; ret` (rel32 = 0x400 - 8 = 0x3f8)
        page[0..9].copy_from_slice(&[0x83, 0xc0, 0x01, 0xe8, 0xf8, 0x03, 0x00, 0x00, 0xc3]);
        // P_SAME+0x400: `nop; nop; nop; nop; xor eax, eax; ret` (dead flags after 4 NOPs!)
        page[0x400..0x407].copy_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x31, 0xc0, 0xc3]);
        let fetch_same = |pc: u64, dst: &mut [u8]| -> usize {
            if pc < P_SAME || pc >= P_SAME + page.len() as u64 {
                return 0;
            }
            let src = &page[(pc - P_SAME) as usize..];
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };
        let _ = c
            .compile(st, P_SAME, MXCSR_ALL_MASKED, &fetch_same)
            .unwrap();
        assert!(
            c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&COLD_TGT),
            "same-page cold lookahead must record flag_deps_by_target[COLD_TGT]"
        );
        // Patch 1 byte at COLD_TGT + 4 (where `xor eax, eax` lives, inside 48 B lookahead).
        let (unlinked, _) = c.invalidate_hit_ex(Some(st), COLD_TGT + 4, COLD_TGT + 5, None, true);
        assert!(
            unlinked >= 1,
            "mid-target cold-lookahead patch must unlink caller"
        );
        assert!(
            c.lookup(P_SAME).is_none(),
            "caller P_SAME must be unlinked after mid-target patch at COLD_TGT+4"
        );
        c.detach(t);
    }

    /// #2: Warm PE `.text` (`known_rx: true, guest: None`) pages must build
    /// superblocks in `fetch_span_cb`, AND `mark_single` on page A must NOT
    /// disable superblocks on page B while stopping spans at page A's `single` PC.
    #[test]
    fn superblocks_work_on_warm_known_rx_pages_and_isolate_single_pcs() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const PAGE_A: u64 = 0x20_0000;
        const PAGE_B: u64 = 0x20_1000;
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(PAGE_A, Prot::ReadExec);
            pr.insert(PAGE_B, Prot::ReadExec);
        }
        // Each page has:
        //  +0x00:  `mov eax, 1; ret` (warms the page so `PageRec.known_rx = true, guest = None`)
        //  +0x20:  `add eax, 1; jmp +0x400` (beyond Span 0 `MAX_GUEST` -> calls `fetch_span_cb`!)
        //  +0x400: `add eax, 2; add eax, 3; ret`
        let make_page = || {
            let mut buf = [0x90u8; 0x440];
            buf[0x00..0x06].copy_from_slice(&[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
            // +0x20: add eax, 1 (3 B); jmp rel32 to +0x400 (rel = 0x400 - 0x28 = 0x3d8)
            buf[0x20..0x28].copy_from_slice(&[0x83, 0xc0, 0x01, 0xe9, 0xd8, 0x03, 0x00, 0x00]);
            // +0x400: add eax, 2 (3 B); add eax, 3 (3 B); ret (1 B)
            buf[0x400..0x407].copy_from_slice(&[0x83, 0xc0, 0x02, 0x83, 0xc0, 0x03, 0xc3]);
            buf
        };
        let buf_a = make_page();
        let buf_b = make_page();
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if pc >= PAGE_A && pc < PAGE_A + buf_a.len() as u64 {
                &buf_a[(pc - PAGE_A) as usize..]
            } else if pc >= PAGE_B && pc < PAGE_B + buf_b.len() as u64 {
                &buf_b[(pc - PAGE_B) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };

        // 1. Warm PAGE_A so `PageRec { known_rx: true, guest: None }` sits in `c.pages`.
        let _ = c.compile(st, PAGE_A, MXCSR_ALL_MASKED, &fetch).unwrap();
        {
            let pg = c.pages.lock_with(|| {});
            let r = pg.get(&PAGE_A).expect("PAGE_A tracked");
            assert!(r.known_rx && r.guest.is_none());
        }

        // 2. Compile PAGE_A + 0x20 on the warm `known_rx` page: MUST form a superblock!
        let sb_a = c
            .compile(st, PAGE_A + 0x20, MXCSR_ALL_MASKED, &fetch)
            .unwrap();
        let info_a = c.region_of_entry(sb_a.entry);
        assert!(
            !info_a.extra_spans().is_empty(),
            "warm known_rx PE .text page must chain superblock extra_spans"
        );
        assert!(c.stats.superblocks.load(Ordering::Relaxed) >= 1);

        // 3. Mark PAGE_A + 0x403 (`add eax, 3` inside PAGE_A's target span) as `single`,
        //    and also warm PAGE_B.
        c.mark_single(PAGE_A + 0x403);
        assert_eq!(c.stats.single_marks.load(Ordering::Relaxed), 1);
        let _ = c.compile(st, PAGE_B, MXCSR_ALL_MASKED, &fetch).unwrap();

        // 4. PAGE_B + 0x20 MUST still form a full superblock despite `has_single == true`!
        let sb_b = c
            .compile(st, PAGE_B + 0x20, MXCSR_ALL_MASKED, &fetch)
            .unwrap();
        let info_b = c.region_of_entry(sb_b.entry);
        assert!(
            !info_b.extra_spans().is_empty(),
            "mark_single on PAGE_A must not disable superblocks on PAGE_B"
        );

        // 5. Recompile PAGE_A + 0x20: its superblock must NOT span across PAGE_A + 0x403!
        let sb_a2 = c
            .compile(st, PAGE_A + 0x20, MXCSR_ALL_MASKED, &fetch)
            .unwrap();
        let info_a2 = c.region_of_entry(sb_a2.entry);
        for &(epc, elen) in info_a2.extra_spans() {
            let eend = epc + elen;
            assert!(
                !(epc <= PAGE_A + 0x403 && PAGE_A + 0x403 < eend),
                "superblock on PAGE_A must stop before single PC ({epc:#x}..{eend:#x})"
            );
        }
        // Marking the exact target start PAGE_A + 0x400 prevents chaining into it at all.
        c.mark_single(PAGE_A + 0x400);
        let _ = c.invalidate_hit_ex(Some(st), PAGE_A + 0x20, PAGE_A + 0x28, None, true);
        let sb_a3 = c
            .compile(st, PAGE_A + 0x20, MXCSR_ALL_MASKED, &fetch)
            .unwrap();
        assert!(
            c.region_of_entry(sb_a3.entry).extra_spans().is_empty(),
            "superblock must not chain into a target starting at a single PC"
        );
        c.detach(t);
    }

    #[test]
    fn anon_rwx_and_rx_pages_chain_superblocks_and_stay_sound_on_checked_fallback() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const PAGE_A: u64 = 0x21_0000;
        const PAGE_B: u64 = 0x21_1000; // untracked [anon] RWX
        const PAGE_C: u64 = 0x21_2000; // untracked [anon] RX
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(PAGE_A, Prot::ReadWriteExec);
            pr.insert(PAGE_B, Prot::ReadWriteExec);
            pr.insert(PAGE_C, Prot::ReadExec);
        }
        // PAGE_A + 0x00: `add eax, 1; jmp PAGE_B + 0x00` (rel32 = 0x1000 - 8 = 0xff8)
        // PAGE_A + 0x40: `add eax, 1; jmp PAGE_C + 0x00` (rel32 = 0x2000 - 0x48 = 0x1fb8)
        // PAGE_A + 0x80: `add eax, 1; jmp PAGE_B + 0x20` (rel32 = 0x1020 - 0x88 = 0xf98)
        let mut buf_a = [0x90u8; 0x100];
        buf_a[0x00..0x08].copy_from_slice(&[0x83, 0xc0, 0x01, 0xe9, 0xf8, 0x0f, 0x00, 0x00]);
        buf_a[0x40..0x48].copy_from_slice(&[0x83, 0xc0, 0x01, 0xe9, 0xb8, 0x1f, 0x00, 0x00]);
        buf_a[0x80..0x88].copy_from_slice(&[0x83, 0xc0, 0x01, 0xe9, 0x98, 0x0f, 0x00, 0x00]);
        // PAGE_B + 0x00 and +0x20: `add eax, 2; ret`
        let mut buf_b = [0x90u8; 0x100];
        buf_b[0x00..0x04].copy_from_slice(&[0x83, 0xc0, 0x02, 0xc3]);
        buf_b[0x20..0x24].copy_from_slice(&[0x83, 0xc0, 0x02, 0xc3]);
        // PAGE_C + 0x00: `add eax, 3; ret`
        let mut buf_c = [0x90u8; 0x100];
        buf_c[0x00..0x04].copy_from_slice(&[0x83, 0xc0, 0x03, 0xc3]);

        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if (PAGE_A..PAGE_A + buf_a.len() as u64).contains(&pc) {
                &buf_a[(pc - PAGE_A) as usize..]
            } else if (PAGE_B..PAGE_B + buf_b.len() as u64).contains(&pc) {
                &buf_b[(pc - PAGE_B) as usize..]
            } else if (PAGE_C..PAGE_C + buf_c.len() as u64).contains(&pc) {
                &buf_c[(pc - PAGE_C) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };

        // 1. Untracked [anon] RWX page (PAGE_B) chains into superblock AND gets
        //    write-protected by `track_spans` so future writes trigger SMC faults.
        assert!(!c.pages.lock_with(|| {}).contains_key(&PAGE_B));
        let sb_b = c.compile(st, PAGE_A, MXCSR_ALL_MASKED, &fetch).unwrap();
        let info_b = c.region_of_entry(sb_b.entry);
        assert!(
            !info_b.extra_spans().is_empty(),
            "untracked [anon] RWX page must chain superblock extra_spans"
        );
        {
            let pg = c.pages.lock_with(|| {});
            let rb = pg.get(&PAGE_B).expect("PAGE_B must be tracked after chain");
            assert_eq!(rb.guest, Some(Prot::ReadWriteExec));
            assert!(!rb.checked);
            assert_eq!(
                c.host.prots.lock_with(|| {}).get(&PAGE_B).copied(),
                Some(Prot::ReadExec),
                "RWX extra-span page must be write-protected to ReadExec"
            );
        }

        // 2. Untracked [anon] RX page (PAGE_C) chains into superblock and records `known_rx`.
        assert!(!c.pages.lock_with(|| {}).contains_key(&PAGE_C));
        let sb_c = c
            .compile(st, PAGE_A + 0x40, MXCSR_ALL_MASKED, &fetch)
            .unwrap();
        let info_c = c.region_of_entry(sb_c.entry);
        assert!(
            !info_c.extra_spans().is_empty(),
            "untracked [anon] RX page must chain superblock extra_spans"
        );
        assert!(c.pages.lock_with(|| {}).get(&PAGE_C).unwrap().known_rx);

        // 3. SMC write fault on PAGE_B MUST invalidate PAGE_A's chained superblock,
        //    and once PAGE_B is promoted to `Checked`, chaining into PAGE_B MUST NOT
        //    retain multi-span `extra_spans` (falls back cleanly to single-span).
        assert!(c.on_write_fault(PAGE_B));
        assert!(
            c.lookup(PAGE_A).is_none(),
            "SMC write on chained extra-span PAGE_B must invalidate PAGE_A superblock"
        );
        {
            let mut pg = c.pages.lock_with(|| {});
            let rb = pg.get_mut(&PAGE_B).unwrap();
            c.set_page_checked(PAGE_B, rb, c.host.now_ns());
        }
        let sb_checked = c
            .compile(st, PAGE_A + 0x80, MXCSR_ALL_MASKED, &fetch)
            .unwrap();
        let info_checked = c.region_of_entry(sb_checked.entry);
        assert!(
            info_checked.extra_spans().is_empty(),
            "Checked [anon] page must never be chained into superblock extra_spans"
        );
        c.detach(t);
    }

    /// #3: Post-warmup dead-code arena compaction triggers a single clean flush
    /// once `active_checked == 0`, the quiet window elapses, and dead hot bytes
    /// exceed 50% of `compact_min_hot_bytes` — and does NOT thrash afterwards.
    #[test]
    fn post_warmup_arena_compaction_flushes_once_and_does_not_thrash() {
        let mut c = clock_cache();
        c.compact_min_hot_bytes = 256;
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const P_CHK: u64 = 0x30_0000;
        const P_WORK: u64 = 0x30_1000;
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(P_CHK, Prot::ReadWriteExec);
            pr.insert(P_WORK, Prot::ReadWriteExec);
        }
        let mut now = 1_000_000_000u64;
        c.host.now.store(now, Ordering::Relaxed);

        // Mark P_CHK as Checked so `active_checked == 1`.
        {
            let mut pg = c.pages.lock_with(|| {});
            let rec = pg.entry(P_CHK).or_default();
            c.set_page_checked(P_CHK, rec, now);
        }
        assert_eq!(c.active_checked_pages(), 1);

        // Compile 16 regions on P_WORK (>256 hot bytes) and unlink 12 of them (75% dead).
        let stub: &[u8] = &[0x83, 0xc0, 0x01, 0xc3]; // add eax, 1; ret
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            if !(P_WORK..P_WORK + 0x200).contains(&pc) {
                return 0;
            }
            let off = ((pc - P_WORK) as usize) % 16;
            if off >= stub.len() {
                return 0;
            }
            let src = &stub[off..];
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };
        for i in 0..16u64 {
            let _ = c
                .compile(st, P_WORK + i * 16, MXCSR_ALL_MASKED, &fetch)
                .unwrap();
        }
        let _ = c.invalidate_hit_ex(Some(st), P_WORK, P_WORK + 12 * 16, None, true);
        assert!(
            c.compact_pending.load(Ordering::Acquire),
            "75% dead hot bytes >= 256 B must arm compact_pending"
        );

        // 1. While `active_checked == 1`, `serve_poll` MUST NOT compact.
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.stats.compactions.load(Ordering::Relaxed), 0);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 0);

        // 2. Clear the Checked page (`active_checked -> 0`): immediately after,
        //    quiet window (`COMPACT_QUIET_AFTER_CHECKED_NS`) prevents compaction.
        now += 100 * MS;
        c.host.now.store(now, Ordering::Relaxed);
        {
            let mut pg = c.pages.lock_with(|| {});
            let rec = pg.get_mut(&P_CHK).unwrap();
            c.clear_page_checked(P_CHK, rec);
        }
        assert_eq!(c.active_checked_pages(), 0);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.stats.compactions.load(Ordering::Relaxed), 0);

        // 3. Advance past `COMPACT_QUIET_AFTER_CHECKED_NS`: triggers exactly 1 compaction flush
        //    and resets per-epoch hot/dead/unlink counters to 0.
        now += COMPACT_QUIET_AFTER_CHECKED_NS;
        c.host.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.stats.compactions.load(Ordering::Relaxed), 1);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 1);
        assert!(!c.compact_pending.load(Ordering::Acquire));
        {
            let g = c.lock_code(Some(st));
            assert_eq!(g.epoch_hot_bytes, 0, "flush_st must reset epoch_hot_bytes");
            assert_eq!(
                g.epoch_dead_hot_bytes, 0,
                "flush_st must reset epoch_dead_hot_bytes"
            );
            assert_eq!(g.epoch_unlinks, 0, "flush_st must reset epoch_unlinks");
        }

        // 4. Stage 2 requires >= 2x `compact_min_hot_bytes` (512 B), >= 30s cooldown
        //    since Stage 1, and >= 3s quiet since `last_unlink_ns`.
        //    First, churn with < 2x hot bytes (only 6 regions -> < 512 B) must NOT arm Stage 2.
        for i in 0..6u64 {
            let _ = c
                .compile(st, P_WORK + i * 16, MXCSR_ALL_MASKED, &fetch)
                .unwrap();
        }
        let _ = c.invalidate_hit_ex(Some(st), P_WORK, P_WORK + 4 * 16, None, true);
        assert!(
            !c.compact_pending.load(Ordering::Acquire),
            "Stage 2 must not arm below 2x compact_min_hot_bytes"
        );

        //    Now compile 16 regions (>= 512 B) and unlink 12 (75% dead) -> arms Stage 2.
        for i in 0..16u64 {
            let _ = c
                .compile(st, P_WORK + i * 16, MXCSR_ALL_MASKED, &fetch)
                .unwrap();
        }
        let _ = c.invalidate_hit_ex(Some(st), P_WORK, P_WORK + 12 * 16, None, true);
        assert!(
            c.compact_pending.load(Ordering::Acquire),
            "Stage 2 must arm when >= 2x compact_min_hot_bytes and >= 50% dead"
        );

        //    4a. Before 30s cooldown (even > 3s after last unlink): MUST NOT fire.
        now += 15_000 * MS;
        c.host.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(
            c.stats.compactions.load(Ordering::Relaxed),
            1,
            "Stage 2 must enforce 30s cooldown since Stage 1"
        );

        //    4b. Past 30s cooldown, but with a fresh unlink < 3s ago: MUST NOT fire.
        now += 20_000 * MS; // 35s since Stage 1
        c.host.now.store(now, Ordering::Relaxed);
        let _ = c.invalidate_hit_ex(Some(st), P_WORK + 12 * 16, P_WORK + 13 * 16, None, true);
        now += 2_000 * MS; // only 2s since last unlink (< 3s)
        c.host.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(
            c.stats.compactions.load(Ordering::Relaxed),
            1,
            "Stage 2 must enforce 3s quiet-unlink gate"
        );

        //    4c. Advance past 3s quiet-unlink gate: Stage 2 fires!
        now += 1_500 * MS; // 3.5s since last unlink
        c.host.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.stats.compactions.load(Ordering::Relaxed), 2);
        assert_eq!(c.stats.flushes.load(Ordering::Relaxed), 2);
        assert!(!c.compact_pending.load(Ordering::Acquire));

        // 5. Hard cap at `MAX_COMPACTIONS = 2`: further churn even after 120s
        //    must NEVER arm `compact_pending` or fire a 3rd compaction!
        for i in 0..16u64 {
            let _ = c
                .compile(st, P_WORK + i * 16, MXCSR_ALL_MASKED, &fetch)
                .unwrap();
        }
        let _ = c.invalidate_hit_ex(Some(st), P_WORK, P_WORK + 12 * 16, None, true);
        assert!(
            !c.compact_pending.load(Ordering::Acquire),
            "must not re-arm compact_pending after MAX_COMPACTIONS=2"
        );
        now += 120_000 * MS;
        c.host.now.store(now, Ordering::Relaxed);
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(
            c.stats.compactions.load(Ordering::Relaxed),
            2,
            "compaction must be hard-capped at MAX_COMPACTIONS=2"
        );
        c.detach(t);
    }

    /// Mutant killer #1: `unlink_batch` directly drains `flag_deps_by_target`
    /// (without `invalidate_hit_ex`'s range scan) and cascades unlink to callers.
    #[test]
    fn unlink_batch_drains_flag_deps_by_target_and_unlinks_callers() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const P_CALLER: u64 = 0x40_0000;
        const P_TARGET: u64 = 0x40_1000;
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(P_CALLER, Prot::ReadWriteExec);
            pr.insert(P_TARGET, Prot::ReadWriteExec);
        }
        let tgt: &[u8] = &[0x31, 0xc0, 0xc3]; // xor eax, eax; ret
        let mut caller = [0u8; 9];
        caller[0..3].copy_from_slice(&[0x83, 0xc0, 0x01]);
        caller[3] = 0xe8;
        caller[4..8].copy_from_slice(&(0x1000i32 - 8).to_le_bytes());
        caller[8] = 0xc3;
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if pc >= P_CALLER && pc < P_CALLER + caller.len() as u64 {
                &caller[(pc - P_CALLER) as usize..]
            } else if pc >= P_TARGET && pc < P_TARGET + tgt.len() as u64 {
                &tgt[(pc - P_TARGET) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };
        let tgt_t = c.compile(st, P_TARGET, MXCSR_ALL_MASKED, &fetch).unwrap();
        let _ = c.compile(st, P_CALLER, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(
            c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&P_TARGET)
        );
        // Unlink ONLY `P_TARGET` via `unlink_block` (no `invalidate_hit_ex` range scan!).
        let blk = c.region_of_entry(tgt_t.entry).block();
        c.unlink_block(Some(st), c.epoch(), blk);
        assert!(c.lookup(P_TARGET).is_none());
        assert!(
            c.lookup(P_CALLER).is_none(),
            "unlink_batch must transitively unlink flag-dependent callers"
        );
        assert!(
            !c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&P_TARGET),
            "unlink_batch must drain flag_deps_by_target"
        );
        c.detach(t);
    }

    /// Mutant killer #2: `flag_deps_ok` rejects a target whose `entry_flags_live`
    /// grew concurrently between `target_flags_cb` and `CodeLock`, and rejects
    /// cold same-page lookahead when the page promotes to Checked mid-compile.
    #[test]
    fn flag_deps_ok_rejects_widened_live_flags_and_checked_cold_targets() {
        let c = clock_cache();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const P_CALLER: u64 = 0x41_0000;
        const P_TARGET: u64 = 0x41_1000;
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(P_CALLER, Prot::ReadWriteExec);
            pr.insert(P_TARGET, Prot::ReadWriteExec);
        }
        let tgt_dead: &[u8] = &[0x31, 0xc0, 0xc3];
        let tgt_all: &[u8] = &[0x9c, 0x5a, 0xc3]; // pushfq; pop rdx; ret
        let mut caller = [0u8; 9];
        caller[0..3].copy_from_slice(&[0x83, 0xc0, 0x01]);
        caller[3] = 0xe8;
        caller[4..8].copy_from_slice(&(0x1000i32 - 8).to_le_bytes());
        caller[8] = 0xc3;

        // Compile target with dead flags first (`entry_flags_live == 0`).
        let fetch_dead = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if pc >= P_TARGET && pc < P_TARGET + tgt_dead.len() as u64 {
                &tgt_dead[(pc - P_TARGET) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };
        let _ = c
            .compile(st, P_TARGET, MXCSR_ALL_MASKED, &fetch_dead)
            .unwrap();

        // While compiling `P_CALLER`, inject a concurrent swap of `P_TARGET` to
        // `tgt_all` right after `P_CALLER`'s first fetch (so `target_flags_cb` sees
        // `dead`, then `P_TARGET` is replaced before `flag_deps_ok` under `CodeLock`!).
        // Specifically: call `on_write_fault(P_TARGET)` + recompile `P_TARGET` as `tgt_all`
        // during `fetch` #2 of `P_CALLER` (when `P_CALLER` wasn't held yet).
        let swapped = core::cell::Cell::new(false);
        let fetch_swap = |pc: u64, dst: &mut [u8]| -> usize {
            if pc >= P_CALLER && pc < P_CALLER + caller.len() as u64 {
                let src = &caller[(pc - P_CALLER) as usize..];
                let n = src.len().min(dst.len());
                dst[..n].copy_from_slice(&src[..n]);
                // Second fetch of P_CALLER happens AFTER `translate` (`target_flags_cb`)
                // and BEFORE `CodeLock` (`flag_deps_ok`)!
                if !swapped.get() && c.pages.lock_with(|| {}).contains_key(&P_CALLER) {
                    swapped.set(true);
                    assert!(c.on_write_fault(P_TARGET));
                    let fetch_all = |q: u64, d: &mut [u8]| -> usize {
                        if q >= P_TARGET && q < P_TARGET + tgt_all.len() as u64 {
                            let s = &tgt_all[(q - P_TARGET) as usize..];
                            let m = s.len().min(d.len());
                            d[..m].copy_from_slice(&s[..m]);
                            m
                        } else {
                            0
                        }
                    };
                    let _ = c
                        .compile(st, P_TARGET, MXCSR_ALL_MASKED, &fetch_all)
                        .unwrap();
                }
                return n;
            }
            0
        };
        let disc0 = c.stats.discarded.load(Ordering::Relaxed);
        let _ = c
            .compile(st, P_CALLER, MXCSR_ALL_MASKED, &fetch_swap)
            .unwrap();
        assert!(swapped.get(), "concurrent target swap must have fired");
        assert!(
            c.stats.discarded.load(Ordering::Relaxed) > disc0,
            "flag_deps_ok must discard caller when target entry_flags_live widened"
        );

        // Part B: cross-page target promotes to Checked mid-compile (between
        // `target_flags_cb` and `CodeLock`): `flag_deps_ok` must reject the
        // Checked target via `!info.checked()` and discard the stale compile!
        const P_C2: u64 = 0x41_2000;
        const P_T2: u64 = 0x41_3000;
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(P_C2, Prot::ReadWriteExec);
            pr.insert(P_T2, Prot::ReadWriteExec);
        }
        let mut c2 = [0u8; 9];
        c2[0..3].copy_from_slice(&[0x83, 0xc0, 0x01]);
        c2[3] = 0xe8;
        c2[4..8].copy_from_slice(&(0x1000i32 - 8).to_le_bytes());
        c2[8] = 0xc3;
        let fetch_t2 = |pc: u64, dst: &mut [u8]| -> usize {
            if pc >= P_T2 && pc < P_T2 + tgt_dead.len() as u64 {
                let s = &tgt_dead[(pc - P_T2) as usize..];
                let n = s.len().min(dst.len());
                dst[..n].copy_from_slice(&s[..n]);
                n
            } else {
                0
            }
        };
        // Publish P_T2 as Protected first (`entry_flags_live == 0`).
        let _ = c.compile(st, P_T2, MXCSR_ALL_MASKED, &fetch_t2).unwrap();
        let promoted_t2 = core::cell::Cell::new(false);
        let fetch_c2 = |pc: u64, dst: &mut [u8]| -> usize {
            if pc >= P_C2 && pc < P_C2 + c2.len() as u64 {
                let s = &c2[(pc - P_C2) as usize..];
                let n = s.len().min(dst.len());
                dst[..n].copy_from_slice(&s[..n]);
                // Second fetch of P_C2 runs after `target_flags_cb(P_T2)` and before
                // `flag_deps_ok`: promote P_T2 to Checked and republish it as Checked!
                if !promoted_t2.get() && c.pages.lock_with(|| {}).contains_key(&P_C2) {
                    promoted_t2.set(true);
                    let _ = c.invalidate_hit_ex(Some(st), P_T2, P_T2 + 0x1000, None, true);
                    {
                        let mut pg = c.pages.lock_with(|| {});
                        let rec = pg.entry(P_T2).or_default();
                        c.set_page_checked(P_T2, rec, 1);
                    }
                    let chk_t2 = c.compile(st, P_T2, MXCSR_ALL_MASKED, &fetch_t2).unwrap();
                    assert!(chk_t2.checked);
                }
                n
            } else {
                0
            }
        };
        let disc1 = c.stats.discarded.load(Ordering::Relaxed);
        let _ = c.compile(st, P_C2, MXCSR_ALL_MASKED, &fetch_c2).unwrap();
        assert!(promoted_t2.get());
        assert!(
            c.stats.discarded.load(Ordering::Relaxed) > disc1,
            "flag_deps_ok must reject a target that became Checked mid-compile"
        );
        assert!(
            !c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&P_T2),
            "recompiled caller must not depend on Checked P_T2"
        );

        // Part C: same-page cold target where page promotes to Checked mid-compile:
        // `t.checked` retranslates without `flag_dep_targets` (0 cold deps recorded).
        const P_RACE: u64 = 0x41_4000;
        c.host
            .prots
            .lock_with(|| {})
            .insert(P_RACE, Prot::ReadWriteExec);
        let mut page = [0x90u8; 0x440];
        page[0..9].copy_from_slice(&[0x83, 0xc0, 0x01, 0xe8, 0xf8, 0x03, 0x00, 0x00, 0xc3]);
        page[0x400..0x403].copy_from_slice(&[0x31, 0xc0, 0xc3]);
        let promoted = core::cell::Cell::new(false);
        let fetch_promote = |pc: u64, dst: &mut [u8]| -> usize {
            if !(P_RACE..P_RACE + page.len() as u64).contains(&pc) {
                return 0;
            }
            let src = &page[(pc - P_RACE) as usize..];
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            if pc == P_RACE + 0x400 && !promoted.replace(true) {
                let mut pg = c.pages.lock_with(|| {});
                let rec = pg.entry(P_RACE).or_default();
                c.set_page_checked(P_RACE, rec, 1);
            }
            n
        };
        let tr1 = c.stats.translations.load(Ordering::Relaxed);
        let res = c
            .compile(st, P_RACE, MXCSR_ALL_MASKED, &fetch_promote)
            .unwrap();
        assert!(promoted.get());
        assert!(res.checked, "recompiled region must be Checked");
        assert!(
            c.stats.translations.load(Ordering::Relaxed) >= tr1 + 2,
            "Checked promotion mid-compile must retranslate without cold flag deps"
        );
        assert!(
            !c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&(P_RACE + 0x400)),
            "Checked region must never retain cold same-page flag deps"
        );
        c.detach(t);
    }

    /// Mutant killer #3: `.armorcache` staging skips regions whose `flag_dep_targets`
    /// include a non-immutable (Protected RWX) target so dynamic assumptions are
    /// never persisted to disk.
    #[test]
    fn disk_cache_staging_skips_non_immutable_flag_dep_targets() {
        let cfg = Config {
            arena_size: 64 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: Options::default(),
            live_fpsr: false,
            disk_cache: true,
            ..Config::default()
        };
        let c = Cache::new(ClockHost::new(), cfg).unwrap();
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const MOD_BASE: u64 = 0x5000_0000;
        const P_CALLER: u64 = MOD_BASE + 0x1000; // RX (immutable)
        const P_TARGET: u64 = MOD_BASE + 0x2000; // RWX (Protected, non-immutable!)
        {
            let mut pr = c.host.prots.lock_with(|| {});
            pr.insert(P_CALLER, Prot::ReadExec);
            pr.insert(P_TARGET, Prot::ReadWriteExec);
        }
        let id = crate::hints::PeIdentity {
            image_base: MOD_BASE,
            time_date_stamp: 11,
            size_of_image: 0x1_0000,
            checksum: 22,
            header_hash: 33,
        };
        c.cold.disk.lock_with(|| {}).register_module(
            id,
            MOD_BASE + 0x1_0000,
            alloc::vec![armor_core::policy::AddrRange {
                start: P_CALLER,
                end: P_TARGET + 0x1000,
            }],
        );
        Cache::<ClockHost>::bloom_mark(&c.module_bloom, MOD_BASE, MOD_BASE + 0x1_0000);

        let tgt: &[u8] = &[0x31, 0xc0, 0xc3]; // xor eax, eax; ret
        let mut caller = [0u8; 9];
        caller[0..3].copy_from_slice(&[0x83, 0xc0, 0x01]);
        caller[3] = 0xe8;
        caller[4..8].copy_from_slice(&(0x1000i32 - 8).to_le_bytes());
        caller[8] = 0xc3;
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            let src = if pc >= P_CALLER && pc < P_CALLER + caller.len() as u64 {
                &caller[(pc - P_CALLER) as usize..]
            } else if pc >= P_TARGET && pc < P_TARGET + tgt.len() as u64 {
                &tgt[(pc - P_TARGET) as usize..]
            } else {
                return 0;
            };
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };

        // Compile Protected RWX target (`immutable == false`) and drain any staged
        // record for it first, then compile RX caller (`immutable == true`) depending
        // on the non-immutable `P_TARGET`.
        let t_tgt = c.compile(st, P_TARGET, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(!c.region_of_entry(t_tgt.entry).immutable());
        let _ = c.save_disk_caches();

        let t_call = c.compile(st, P_CALLER, MXCSR_ALL_MASKED, &fetch).unwrap();
        assert!(c.region_of_entry(t_call.entry).immutable());
        assert!(
            c.lock_code(Some(st))
                .flag_deps_by_target
                .contains_key(&P_TARGET),
            "caller narrowed flags against Protected P_TARGET"
        );

        // Save disk caches: the RX caller with a non-immutable `flag_dep_target`
        // must NOT be staged into `.armorcache`!
        let saved = c.save_disk_caches();
        assert_eq!(
            saved, 0,
            "region with non-immutable flag_dep_target must not stage into .armorcache"
        );
        c.detach(t);
    }

    /// Mutant killer #4: arena compaction enforces the >= 50% dead-byte ratio
    /// (both <50% dead stays uncompacted and >=50% dead triggers via `serve_poll`)
    /// and accounts for `epoch_hot_bytes` accurately.
    #[test]
    fn arena_compaction_enforces_dead_byte_ratio_and_epoch_hot_accounting() {
        let mut c = clock_cache();
        c.compact_min_hot_bytes = 256;
        let mut t = c.attach().unwrap();
        let st: *mut CpuState = &mut *t.state;
        const P_WORK: u64 = 0x42_0000;
        c.host
            .prots
            .lock_with(|| {})
            .insert(P_WORK, Prot::ReadWriteExec);
        let stub: &[u8] = &[0x83, 0xc0, 0x01, 0xc3];
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            if !(P_WORK..P_WORK + 0x200).contains(&pc) {
                return 0;
            }
            let off = ((pc - P_WORK) as usize) % 16;
            if off >= stub.len() {
                return 0;
            }
            let src = &stub[off..];
            let n = src.len().min(dst.len());
            dst[..n].copy_from_slice(&src[..n]);
            n
        };
        for i in 0..10u64 {
            let _ = c
                .compile(st, P_WORK + i * 16, MXCSR_ALL_MASKED, &fetch)
                .unwrap();
        }
        // Unlink only 4 of 10 (40% dead < 50%): MUST NOT arm compact_pending or flush!
        let _ = c.invalidate_hit_ex(Some(st), P_WORK, P_WORK + 4 * 16, None, true);
        assert!(
            !c.compact_pending.load(Ordering::Acquire),
            "40% dead hot bytes must not arm compaction"
        );
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.stats.compactions.load(Ordering::Relaxed), 0);

        // Unlink 2 more (6 of 10 = 60% dead >= 50%): arms and triggers compaction via `serve_poll`.
        let _ = c.invalidate_hit_ex(Some(st), P_WORK + 4 * 16, P_WORK + 6 * 16, None, true);
        assert!(c.compact_pending.load(Ordering::Acquire));
        assert!(c.serve_poll(st, &mut t.maint_ticks).is_none());
        assert_eq!(c.stats.compactions.load(Ordering::Relaxed), 1);
        c.detach(t);
    }

    /// Regression for Adversarial P0 (`held_since_fetch_spans` stale-code SMC hole):
    /// 1. Direct unit checks for all 3 failure modes + capture overflow + positive control.
    /// 2. End-to-end deterministic `Cache::compile` reproductions proving Fetch #2 runs
    ///    and publishes fresh `0x2222_2222` (NEVER stale `0x1111_1111`) for:
    ///    (a) two extra spans on one untracked `[anon]` RWX page (`extra_held = [None, Some((PAGE_B, G1))]`),
    ///    (b) untracked Span 0 (`pre.held[0] = None`) + extra span on same `PAGE_A` (`extra_held[0] = Some((PAGE_A, G1))`),
    ///    (c) gen skew (`extra_held = [Some((PAGE_B, G1)), Some((PAGE_B, G2))]`).
    #[test]
    fn held_since_fetch_spans_blocks_stale_smc_across_all_failure_modes() {
        const PS: u64 = 0x1000;
        const PAGE_A: u64 = 0x50_0000;
        const PAGE_B: u64 = 0x50_1000;

        // ---- Part 1: direct `held_since_fetch_spans` unit checks ----
        let mk_tracked = |pages: &[(u64, u64)]| -> TrackedPages {
            let mut tp = [(0u64, 0u64); 6];
            for (i, &p) in pages.iter().enumerate() {
                tp[i] = p;
            }
            TrackedPages {
                pages: tp,
                len: pages.len(),
                checked: false,
                immutable: false,
            }
        };
        let mk_pre = |held0: Option<(u64, u64)>| -> PreScan {
            let mut held = [None; 2];
            held[0] = held0;
            PreScan {
                checked: false,
                held,
                fetched: None,
            }
        };

        let cap2 = [(PAGE_B, 6usize), (PAGE_B + 0x40, 6usize)];
        let spans2 = [(PAGE_B, 6u16), (PAGE_B + 0x40, 6u16)];
        let t_ab = mk_tracked(&[(PAGE_A, 1), (PAGE_B, 1)]);

        // (a) `extra_held = [None, Some((PAGE_B, 1))]` must NOT skip Fetch #2.
        assert!(!Cache::<ClockHost>::held_since_fetch_spans(
            &mk_pre(Some((PAGE_A, 1))),
            &cap2,
            &[None, Some((PAGE_B, 1))],
            2,
            &t_ab,
            PAGE_A,
            PAGE_A + 14,
            &spans2,
            PS,
        ));

        // (b) Untracked Span 0 (`pre.held[0] = None`) + extra span on same `PAGE_A`
        //     (`extra_held[0] = Some((PAGE_A, 1))`) must NOT skip Fetch #2.
        assert!(!Cache::<ClockHost>::held_since_fetch_spans(
            &mk_pre(None),
            &[(PAGE_A + 0x300, 4), (0, 0)],
            &[Some((PAGE_A, 1)), None],
            1,
            &mk_tracked(&[(PAGE_A, 1)]),
            PAGE_A,
            PAGE_A + 10,
            &[(PAGE_A + 0x300, 4)],
            PS,
        ));

        // (c1) Gen skew (`extra_held = [Some((PAGE_B, 1)), Some((PAGE_B, 2))]`) must NOT skip.
        assert!(!Cache::<ClockHost>::held_since_fetch_spans(
            &mk_pre(Some((PAGE_A, 1))),
            &cap2,
            &[Some((PAGE_B, 1)), Some((PAGE_B, 2))],
            2,
            &mk_tracked(&[(PAGE_A, 1), (PAGE_B, 2)]),
            PAGE_A,
            PAGE_A + 14,
            &spans2,
            PS,
        ));

        // (c2) Capture overflow (`extra_captured_len > MAX_EXTRA_SPANS`) must NOT skip.
        assert!(!Cache::<ClockHost>::held_since_fetch_spans(
            &mk_pre(Some((PAGE_A, 1))),
            &cap2,
            &[Some((PAGE_B, 1)), Some((PAGE_B, 1))],
            armor_core::ir::MAX_EXTRA_SPANS + 1,
            &t_ab,
            PAGE_A,
            PAGE_A + 14,
            &spans2,
            PS,
        ));

        // Positive control: Span 0 held at `pre` + every extra span held at exact `t` gen.
        assert!(Cache::<ClockHost>::held_since_fetch_spans(
            &mk_pre(Some((PAGE_A, 1))),
            &cap2,
            &[Some((PAGE_B, 1)), Some((PAGE_B, 1))],
            2,
            &t_ab,
            PAGE_A,
            PAGE_A + 14,
            &spans2,
            PS,
        ));

        // ---- Part 2: End-to-end deterministic `Cache::compile` SMC publication proofs ----
        let c_ref = clock_cache();
        let ref_stale = armor_core::translate(
            &[0xb8, 0x11, 0x11, 0x11, 0x11, 0xc3],
            0x60_0000,
            &c_ref.cfg.opts,
        )
        .unwrap();
        let ref_fresh = armor_core::translate(
            &[0xb8, 0x22, 0x22, 0x22, 0x22, 0xc3],
            0x60_0000,
            &c_ref.cfg.opts,
        )
        .unwrap();
        let words_of = |bytes: &[u8]| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&w| u32::from_le_bytes(w))
                .collect()
        };
        let sw = words_of(&ref_stale.code[..ref_stale.hot()]);
        let fw = words_of(&ref_fresh.code[..ref_fresh.hot()]);
        let stale_only: Vec<u32> = sw.iter().copied().filter(|w| !fw.contains(w)).collect();
        let fresh_only: Vec<u32> = fw.iter().copied().filter(|w| !sw.contains(w)).collect();
        assert!(
            !stale_only.is_empty() && !fresh_only.is_empty(),
            "expected distinct ARM64 immediate words for 0x11111111 vs 0x22222222"
        );
        let assert_published_fresh = |info: &RegionInfo, label: &str| {
            // SAFETY: `info.entry..info.end` lies inside the published arena.
            let hot = unsafe {
                core::slice::from_raw_parts(
                    info.entry as *const u8,
                    (info.end - info.entry) as usize,
                )
            };
            // SAFETY: `info.cold()..info.cold_end()` lies inside the published arena.
            let cold = unsafe {
                core::slice::from_raw_parts(
                    info.cold() as *const u8,
                    (info.cold_end() - info.cold()) as usize,
                )
            };
            let mut all = words_of(hot);
            all.extend(words_of(cold));
            assert!(
                fresh_only.iter().all(|w| all.contains(w)),
                "{label}: published code MUST contain fresh 0x22222222 words ({fresh_only:#x?})"
            );
            assert!(
                stale_only.iter().all(|w| !all.contains(w)),
                "{label}: published code MUST NEVER contain stale 0x11111111 words ({stale_only:#x?})"
            );
        };

        // Case (a): Two extra spans on one untracked `[anon]` RWX page (`extra_held = [None, Some((PAGE_B, G1))]`).
        {
            let c = clock_cache();
            let mut t = c.attach().unwrap();
            let st: *mut CpuState = &mut *t.state;
            const PA: u64 = 0x51_0000;
            const PB: u64 = 0x51_1000;
            {
                let mut pr = c.host.prots.lock_with(|| {});
                pr.insert(PA, Prot::ReadWriteExec);
                pr.insert(PB, Prot::ReadWriteExec);
            }
            // Pre-track `PA` so `pre.held[0] = Some((PA, G0))`, leaving `PB` untracked.
            let _ = c
                .compile(st, PA + 0x200, MXCSR_ALL_MASKED, &|pc, dst| {
                    if pc == PA + 0x200 && !dst.is_empty() {
                        dst[0] = 0xc3;
                        1
                    } else {
                        0
                    }
                })
                .unwrap();
            assert!(!c.pages.lock_with(|| {}).contains_key(&PB));

            let mut buf_a = [0x90u8; 0x40];
            // +0: test eax, eax (2); +2: jz +5 (2 -> +9); +4: jmp PB+0 (5); +9: jmp PB+0x400 (5)
            buf_a[0x00..0x0e].copy_from_slice(&[
                0x85, 0xc0, 0x74, 0x05, 0xe9, 0xf7, 0x0f, 0x00, 0x00, 0xe9, 0xf2, 0x13, 0x00, 0x00,
            ]);
            let buf_b = core::cell::RefCell::new({
                let mut b = [0x90u8; 0x440];
                b[0x00..0x06].copy_from_slice(&[0xb8, 0x11, 0x11, 0x11, 0x11, 0xc3]);
                b[0x400..0x406].copy_from_slice(&[0xb8, 0x33, 0x33, 0x33, 0x33, 0xc3]);
                b
            });
            let raced = core::cell::Cell::new(false);
            let fetch = |pc: u64, dst: &mut [u8]| -> usize {
                if (PA..PA + buf_a.len() as u64).contains(&pc) {
                    let src = &buf_a[(pc - PA) as usize..];
                    let n = src.len().min(dst.len());
                    dst[..n].copy_from_slice(&src[..n]);
                    return n;
                }
                if (PB..PB + 0x440).contains(&pc) {
                    let n = {
                        let b = buf_b.borrow();
                        let src = &b[(pc - PB) as usize..];
                        let n = src.len().min(dst.len());
                        dst[..n].copy_from_slice(&src[..n]);
                        n
                    };
                    if pc == PB && !raced.replace(true) {
                        // Mutate PB+0 to fresh 0x22222222 and simulate another thread
                        // tracking/protecting PB at G1 before PB+0x400 is fetched.
                        buf_b.borrow_mut()[0x00..0x06]
                            .copy_from_slice(&[0xb8, 0x22, 0x22, 0x22, 0x22, 0xc3]);
                        c.host.prots.lock_with(|| {}).insert(PB, Prot::ReadExec);
                        let mut pg = c.pages.lock_with(|| {});
                        pg.insert(
                            PB,
                            PageRec {
                                guest: Some(Prot::ReadWriteExec),
                                generation: 1,
                                ..PageRec::default()
                            },
                        );
                    }
                    return n;
                }
                0
            };
            let tr = c.compile(st, PA, MXCSR_ALL_MASKED, &fetch).unwrap();
            let info = c.region_of_entry(tr.entry);
            assert!(raced.get());
            assert_eq!(info.extra_spans().len(), 2);
            assert!(
                c.stats.discarded.load(Ordering::Relaxed) >= 1,
                "case (a): Fetch #2 must catch stale span 1 and discard pass 1"
            );
            assert_published_fresh(info, "case (a)");
            c.detach(t);
        }

        // Case (b): Untracked Span 0 (`pre.held[0] = None`) + extra span on same `PAGE_A`.
        {
            let c = clock_cache();
            let mut t = c.attach().unwrap();
            let st: *mut CpuState = &mut *t.state;
            const PA: u64 = 0x52_0000;
            c.host
                .prots
                .lock_with(|| {})
                .insert(PA, Prot::ReadWriteExec);
            assert!(!c.pages.lock_with(|| {}).contains_key(&PA));

            let buf_a = core::cell::RefCell::new({
                let mut a = [0x90u8; 0x340];
                // +0: mov eax, 0x11111111 (5); +5: jmp PA+0x300 (rel32 = 0x300 - 10 = 0x2f6)
                a[0x00..0x0a]
                    .copy_from_slice(&[0xb8, 0x11, 0x11, 0x11, 0x11, 0xe9, 0xf6, 0x02, 0x00, 0x00]);
                // +0x300: mov edx, ecx; ret (preserves eax=0x22222222 in canonical RAX reg)
                a[0x300..0x303].copy_from_slice(&[0x89, 0xca, 0xc3]);
                a
            });
            let raced = core::cell::Cell::new(false);
            let fetch = |pc: u64, dst: &mut [u8]| -> usize {
                if !(PA..PA + 0x340).contains(&pc) {
                    return 0;
                }
                let n = {
                    let a = buf_a.borrow();
                    let src = &a[(pc - PA) as usize..];
                    let n = src.len().min(dst.len());
                    dst[..n].copy_from_slice(&src[..n]);
                    n
                };
                if pc == PA && !raced.replace(true) {
                    // Mutate Span 0 to fresh 0x22222222 and track PA at G1 before
                    // extra span PA+0x300 is fetched (so `extra_held[0] = Some((PA, 1))`).
                    buf_a.borrow_mut()[0x00..0x05].copy_from_slice(&[0xb8, 0x22, 0x22, 0x22, 0x22]);
                    c.host.prots.lock_with(|| {}).insert(PA, Prot::ReadExec);
                    let mut pg = c.pages.lock_with(|| {});
                    pg.insert(
                        PA,
                        PageRec {
                            guest: Some(Prot::ReadWriteExec),
                            generation: 1,
                            ..PageRec::default()
                        },
                    );
                }
                n
            };
            let tr = c.compile(st, PA, MXCSR_ALL_MASKED, &fetch).unwrap();
            let info = c.region_of_entry(tr.entry);
            assert!(raced.get());
            assert_eq!(info.extra_spans().len(), 1);
            assert!(
                c.stats.discarded.load(Ordering::Relaxed) >= 1,
                "case (b): Fetch #2 must catch stale Span 0 even when extra_held has PAGE_A"
            );
            assert_published_fresh(info, "case (b)");
            c.detach(t);
        }

        // Case (c): Gen skew (`extra_held = [Some((PAGE_B, G1)), Some((PAGE_B, G2))]`).
        {
            let c = clock_cache();
            let mut t = c.attach().unwrap();
            let st: *mut CpuState = &mut *t.state;
            const PA: u64 = 0x53_0000;
            const PB: u64 = 0x53_1000;
            {
                let mut pr = c.host.prots.lock_with(|| {});
                pr.insert(PA, Prot::ReadWriteExec);
                pr.insert(PB, Prot::ReadWriteExec);
            }
            // Pre-track both `PA` (G0) and `PB` (G1).
            for addr in [PA + 0x200, PB + 0x200] {
                let _ = c
                    .compile(st, addr, MXCSR_ALL_MASKED, &|pc, dst| {
                        if pc == addr && !dst.is_empty() {
                            dst[0] = 0xc3;
                            1
                        } else {
                            0
                        }
                    })
                    .unwrap();
            }
            let g1 = c.pages.lock_with(|| {}).get(&PB).unwrap().generation;

            let mut buf_a = [0x90u8; 0x40];
            buf_a[0x00..0x0e].copy_from_slice(&[
                0x85, 0xc0, 0x74, 0x05, 0xe9, 0xf7, 0x0f, 0x00, 0x00, 0xe9, 0xf2, 0x13, 0x00, 0x00,
            ]);
            let buf_b = core::cell::RefCell::new({
                let mut b = [0x90u8; 0x440];
                b[0x00..0x06].copy_from_slice(&[0xb8, 0x11, 0x11, 0x11, 0x11, 0xc3]);
                b[0x400..0x406].copy_from_slice(&[0xb8, 0x33, 0x33, 0x33, 0x33, 0xc3]);
                b
            });
            let raced = core::cell::Cell::new(false);
            let fetch = |pc: u64, dst: &mut [u8]| -> usize {
                if (PA..PA + buf_a.len() as u64).contains(&pc) {
                    let src = &buf_a[(pc - PA) as usize..];
                    let n = src.len().min(dst.len());
                    dst[..n].copy_from_slice(&src[..n]);
                    return n;
                }
                if (PB..PB + 0x440).contains(&pc) {
                    let n = {
                        let b = buf_b.borrow();
                        let src = &b[(pc - PB) as usize..];
                        let n = src.len().min(dst.len());
                        dst[..n].copy_from_slice(&src[..n]);
                        n
                    };
                    if pc == PB && !raced.replace(true) {
                        // Mutate PB+0 to fresh 0x22222222 and bump PB's generation G1 -> G2
                        // before PB+0x400 is fetched (`extra_held = [Some((PB, G1)), Some((PB, G2))]`).
                        buf_b.borrow_mut()[0x00..0x06]
                            .copy_from_slice(&[0xb8, 0x22, 0x22, 0x22, 0x22, 0xc3]);
                        let mut pg = c.pages.lock_with(|| {});
                        pg.get_mut(&PB).unwrap().generation = g1 + 1;
                    }
                    return n;
                }
                0
            };
            let tr = c.compile(st, PA, MXCSR_ALL_MASKED, &fetch).unwrap();
            let info = c.region_of_entry(tr.entry);
            assert!(raced.get());
            assert_eq!(info.extra_spans().len(), 2);
            assert!(
                c.stats.discarded.load(Ordering::Relaxed) >= 1,
                "case (c): Fetch #2 must catch gen skew between extra spans on PAGE_B"
            );
            assert_published_fresh(info, "case (c)");
            c.detach(t);
        }
    }
}
