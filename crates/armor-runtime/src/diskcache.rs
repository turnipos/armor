//! Persistent per-PE-module on-disk code cache (`.armorcache`).
//!
//! Armor's compiled ARM64 regions (`Compiled.code` before `publish` patches
//! `ic_sites` or `link` patches direct exits) are position-independent: every
//! glue exit goes through `[x28, #W_GLUE_*]`, direct `ExitSite`s start unpatched,
//! and `IcSite` literals start `0`.
//!
//! Each mapped PE64 module gets one `.armorcache` file per Armor
//! configuration, keyed by `(magic, version, build_tag, host_features,
//! opts_bits, pe_timestamp, pe_size_of_image, pe_checksum, pe_header_hash,
//! module_load_base)`. Any Armor rebuild, CPU feature/policy/option change,
//! DLL update, or ASLR rebase misses cleanly. Truncated or corrupt files fail
//! validation and fall back to JIT with zero panics.
//!
//! The file name ([`cache_filename`]) hashes the module identity and the
//! configuration half of the key (`host_features`, `opts_bits`;
//! [`CacheKey::config`]), not `build_tag`: a launch with other switches
//! (`ARMOR_STACK_TSO`, `ARMOR_INLINE_RAS`, a FEX preset) gets its own file,
//! while a new Armor build replaces its predecessor's. (Hashing the identity
//! alone made A/B launches with alternating switches miss on each other's
//! file and then overwrite it, so the next launch missed too.)
//!
//! A file is one or more segments, each a full image (80-byte header with the
//! key, region count, payload length and CRC-32C, then its records and a
//! trailer). A full write (`ProcessTerm` only) leaves one segment; a mid-run
//! checkpoint only ever appends one, so it never re-reads or rewrites the
//! file on the game thread that missed. The first segment must validate; a
//! later one that does not (an append cut short) ends the file.
//!
//! Version 7 trailer, after the records: `u32` tombstone count + `(lo, hi)`
//! RVA ranges, then `u32` unaligned count + ascending RVAs.
//!
//! - A tombstone drops every record of an *earlier* segment overlapping it
//!   (SMC, protect, unaligned mark, load-time rejection). Records in its own
//!   or a later segment were compiled after it and stay.
//! - A later segment's record replaces an earlier one at the same RVA.
//! - Unaligned RVAs (guest instructions whose access crossed 16 bytes, §5.4)
//!   accumulate over segments; a warm load seeds `Cache::mark_unaligned`'s set
//!   with them, so those sites compile with split accesses instead of
//!   faulting again.
//! - A file whose segments hold no region and no unaligned RVA is a miss.
//!
//! Verified records (format 8, `FLAG_VERIFIED`) cover code in a module's
//! writable executable sections (a packed image's RWX `.text`: MH Rise,
//! SteamStub, Denuvo) and pages that left `exec_ranges` mid-run. The bytes
//! there may differ between launches (an unpacker may not have run yet), so
//! each record also carries the exact guest bytes it was compiled from and a
//! fingerprint of the policy hints over them ([`hints_fingerprint`]). A load
//! never publishes them: `DiskCacheTable::verified_candidate` hands one to
//! `Cache::compile` on a miss at its RIP, which uses it in place of a
//! translation only when the live bytes, the hints and the options match,
//! then tracks its pages like any compile.

use crate::cache::{Config, HEADER, MAX_GUEST};
use crate::glue;
use crate::hints::PeIdentity;
use crate::host::{CacheBuf, HostFeatures};
use crate::rt;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use armor_core::backend::{Compiled, ExitSite, IcKind, IcSite};
use armor_core::ir::{ExtraSpans, MAX_EXTRA_SPAN_BYTES, MAX_EXTRA_SPANS, MAX_SUPERBLOCK_DIST};
use armor_core::policy::{AddrRange, Policy};
use armor_core::state;
use core::sync::atomic::{AtomicBool, Ordering};

/// 8-byte file magic (`ARMORCC\0`).
pub const MAGIC: [u8; 8] = *b"ARMORCC\0";
/// On-disk format version (bump whenever the binary schema or proof semantics change).
/// 4: hot/cold split (`hot_len` + cross-part relocations per region).
/// 5: `Mode::X86` keeps x87 slots in `d8..d15` and checks the entry `TOP`.
/// 6: `RAS_SP` is an address in a size-aligned ring (inline RAS code wraps it with `bfxil`).
/// 7: CRC-32C payload checksum; per-segment trailer (tombstones, unaligned
///    RVAs); segments may hold no region; `FLAG_SPLIT` records.
/// 8: `FLAG_VERIFIED` records (hints fingerprint + guest bytes after the code).
/// 9: `entry_flags_live` (+9), `extra_spans_len` (+28), `flags2` (+29) with
///    `FLAG2_USED_EXT_FLAGS`, and variable `extra_spans` (`6 B` each) for
///    guarded non-contiguous superblocks.
pub const FORMAT_VERSION: u32 = 9;
/// Fixed header size in bytes.
pub const HEADER_BYTES: usize = 80;
/// Maximum serialized `.armorcache` size per PE module (256 MiB).
pub const MAX_MODULE_CACHE_BYTES: usize = 256 << 20;
/// Maximum total staged disk-cache payload across all modules in one process (512 MiB).
pub const MAX_TOTAL_CACHE_BYTES: usize = 512 << 20;

const MAX_REGIONS_PER_MODULE: usize = 1_048_576;
const MAX_REGION_CODE_BYTES: usize = 256 << 10;
const MAX_EXITS_PER_REGION: usize = 512;
const MAX_IC_SITES_PER_REGION: usize = 256;
const MAX_PCS_PER_REGION: usize = 512;
const MAX_FAULTS_PER_REGION: usize = 512;
const MAX_RELOCS_PER_REGION: usize = 4096;
/// New regions a module needs before a mid-run checkpoint writes its file
/// again (`ProcessTerm` writes any delta).
const RECHECKPOINT_MIN_DELTA: usize = 64;
/// A module that never goes quiet (a 40-75 s boot compiling all along: MH
/// Rise) is checkpointed anyway once its oldest unsaved region is this old,
/// [`STALE_CHECKPOINT_BYTES`] at a time, so a launch killed mid-boot keeps
/// most of what it compiled.
pub const STALE_NS: u64 = 15_000_000_000;
/// Payload one stale checkpoint writes: a short write on the game thread
/// that missed (the rest waits for the next tick, 5 s later).
pub const STALE_CHECKPOINT_BYTES: usize = 8 << 20;
/// Segments one file may hold: past it, the next checkpoint merges the file
/// into one segment again.
pub const MAX_SEGMENTS: usize = 64;
/// Fixed bytes of a record before its code.
const RECORD_HEADER: usize = 30;
/// Tombstones one segment may hold (more: the checkpoint waits for `ProcessTerm`).
pub const MAX_TOMBSTONES_PER_SEGMENT: usize = 1 << 16;
/// Unaligned RVAs one module keeps on disk.
pub const MAX_UNALIGNED_PER_MODULE: usize = 1 << 16;
/// Immutable exec-record count above which a module loads lazily on demand
/// ([`LazyExec`]) instead of eagerly decoding and publishing every record.
pub const LAZY_EXEC_THRESHOLD: usize = 8_192;
/// Maximum records published under one `CodeLock` hold during eager warm loads.
pub(crate) const EAGER_BATCH_CHUNK: usize = 256;
/// Maximum neighbor records demand-published alongside a missing target in one
/// [`LazyExec`] cluster.
pub(crate) const LAZY_EXEC_CLUSTER_MAX: usize = 32;
/// Guest RVA window size (64 KiB) for [`LazyExec`] neighbor clustering.
pub(crate) const LAZY_EXEC_WINDOW: u32 = 64 << 10;

const FLAG_SETS_MXCSR: u8 = 1 << 0;
const FLAG_USED_RO_HINT: u8 = 1 << 1;
const FLAG_COMPILED_LOOP: u8 = 1 << 2;
/// Compiled with split accesses for its unaligned sites: loads even when it
/// overlaps a known unaligned RIP.
const FLAG_SPLIT: u8 = 1 << 3;
/// Code outside the module's immutable `exec_ranges`: the record ends with
/// its hints fingerprint (`u64`) and its `guest_len` guest bytes, and is used
/// only after both match the live process ([`Verify`]).
const FLAG_VERIFIED: u8 = 1 << 4;
/// Pure x87 region compiled with `Options::x87_fp_armed` (`Compiled::pure_x87`).
const FLAG_PURE_X87: u8 = 1 << 5;
/// Region inspects/mutates `X87_FCW` or `X87_FSW.IE` (`Compiled::x87_sync`).
const FLAG_X87_SYNC: u8 = 1 << 6;
/// Acyclic leaf/backward-direct region safe to enter via `fp_entry()` on L1 (`Compiled::skip_l1_poll`).
const FLAG_SKIP_L1_POLL: u8 = 1 << 7;
const FLAGS_KNOWN: u8 = FLAG_SETS_MXCSR
    | FLAG_USED_RO_HINT
    | FLAG_COMPILED_LOOP
    | FLAG_SPLIT
    | FLAG_VERIFIED
    | FLAG_PURE_X87
    | FLAG_X87_SYNC
    | FLAG_SKIP_L1_POLL;

/// Record narrowed exit flags via cross-region `entry_flags_live` lookup
/// (targets must still lie in immutable `exec_ranges` and `Prot::ReadExec` on load).
pub(crate) const FLAG2_USED_EXT_FLAGS: u8 = 1 << 0;
/// `FLAG2_USES_FP` carries the precomputed `uses_fp` bit (avoids scanning
/// decoded machine code under `CodeLock` during warm `.armorcache` loads).
const FLAG2_HAS_USES_FP: u8 = 1 << 1;
const FLAG2_USES_FP: u8 = 1 << 2;
const FLAGS2_KNOWN: u8 = FLAG2_USED_EXT_FLAGS | FLAG2_HAS_USES_FP | FLAG2_USES_FP;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const fn fnv1a_const(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    h
}

const fn fnv1a_const_u64(h: u64, v: u64) -> u64 {
    fnv1a_const(h, &v.to_le_bytes())
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Monotonic codegen / policy revision mixed into [`DEFAULT_BUILD_TAG`].
/// Bump whenever codegen or `.pdata` analysis changes invalidate old cached
/// machine code without changing ABI offsets or [`FORMAT_VERSION`].
pub const CODEGEN_REV: u64 = 24;

/// Default build tag mixing crate version, format version, [`CODEGEN_REV`],
/// optional `ARMOR_BUILD_TAG`, and runtime/core ABI layout constants.
pub const DEFAULT_BUILD_TAG: u64 = {
    let mut h = FNV_OFFSET;
    h = fnv1a_const(h, env!("CARGO_PKG_VERSION").as_bytes());
    if let Some(tag) = option_env!("ARMOR_BUILD_TAG") {
        h = fnv1a_const(h, tag.as_bytes());
    }
    h = fnv1a_const_u64(h, FORMAT_VERSION as u64);
    h = fnv1a_const_u64(h, CODEGEN_REV);
    h = fnv1a_const_u64(h, state::GPR as u64);
    h = fnv1a_const_u64(h, state::XMM as u64);
    h = fnv1a_const_u64(h, state::YMM_HI as u64);
    h = fnv1a_const_u64(h, state::YMM_CLEAN as u64);
    h = fnv1a_const_u64(h, state::RT as u64);
    h = fnv1a_const_u64(h, glue::PROLOGUE as u64);
    h = fnv1a_const_u64(h, glue::COMPACT_PROLOGUE as u64);
    h = fnv1a_const_u64(h, glue::NO_XPWL_PROLOGUE as u64);
    h = fnv1a_const_u64(h, glue::NO_XPWL_COMPACT_PROLOGUE as u64);
    h = fnv1a_const_u64(h, glue::FRAME_BYTES as u64);
    h = fnv1a_const_u64(h, HEADER as u64);
    h = fnv1a_const_u64(h, rt::W_L1 as u64);
    h = fnv1a_const_u64(h, rt::W_POLL as u64);
    h = fnv1a_const_u64(h, rt::W_RAS_BASE as u64);
    h = fnv1a_const_u64(h, rt::OFF_FP_ARMED as u64);
    h = fnv1a_const_u64(h, rt::OFF_X87_ARMED as u64);
    h
};

/// Full validation key written in every `.armorcache` file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub build_tag: u64,
    pub host_features: u32,
    pub opts_bits: u32,
    pub pe_timestamp: u32,
    pub pe_size_of_image: u32,
    pub pe_checksum: u32,
    pub pe_header_hash: u64,
    pub module_load_base: u64,
}

impl CacheKey {
    /// Construct the cache key for `identity` under `cfg` and `host_features`.
    pub fn for_module(
        build_tag: u64,
        cfg: &Config,
        host_features: HostFeatures,
        identity: PeIdentity,
    ) -> Self {
        let f = cfg.opts.features;
        let afp = f.afp && host_features.afp;
        let aes = f.aes && host_features.aes;
        let pmull = f.pmull && host_features.pmull;
        let sha = f.sha && host_features.sha;
        // `frecpe`/`frsqrte` for RCP*/RSQRT* need both.
        let rpres = afp && f.rpres && host_features.rpres;
        let hw_tso = cfg.opts.hw_tso && host_features.hw_tso && cfg.opts.policy == Policy::Proven;
        let host_bits: u32 = u32::from(f.lse)
            | (u32::from(f.lse2) << 1)
            | (u32::from(f.lrcpc) << 2)
            | (u32::from(f.lrcpc2) << 3)
            | (u32::from(f.lrcpc3) << 4)
            | (u32::from(f.flagm) << 5)
            | (u32::from(f.flagm2) << 6)
            | (u32::from(afp) << 7)
            | (u32::from(cfg.live_fpsr) << 8)
            | (u32::from(cfg.check_fuel) << 9)
            | (u32::from(cfg.smc) << 10)
            | (u32::from(cfg.opts.guest_base != 0) << 11)
            | (u32::from(aes) << 12)
            | (u32::from(pmull) << 13)
            | (u32::from(sha) << 14)
            | (u32::from(cfg.pdata_hints && cfg.pdata_whole) << 15)
            | (u32::from(cfg.opts.wrap_guard && cfg.opts.mode == armor_core::Mode::X86) << 16)
            | (u32::from(cfg.opts.relax_stack_tso) << 17)
            // Bit 18: hardware TSO active (`Policy::Proven` only).
            | (u32::from(hw_tso) << 18)
            // Bit 19: immutable Windows TEB header proof (`Policy::Proven` only).
            | (u32::from(cfg.opts.immutable_teb && cfg.opts.policy == Policy::Proven) << 19)
            // Bit 20: `Options::tso_forward` (it acts under `Proven` only).
            | (u32::from(cfg.opts.tso_forward && cfg.opts.policy == Policy::Proven) << 20)
            | (u32::from(rpres) << 21)
            // Bits 22..=29: guest-visible logical CPU count (1..=255) for CPUID.
            | (u32::from(cfg.opts.cpu_count.max(1)) << 22)
            // Bit 30: two-sided 32-bit ends guard (`Options::wrap_guard_ends`).
            | (u32::from(cfg.opts.wrap_guard_ends && cfg.opts.mode == armor_core::Mode::X86) << 30)
            // Bit 31: stack-bounds-guarded 32-bit `[ebp±k]` `StackRelaxed`.
            | (u32::from(
                cfg.opts.ebp_stack_guard
                    && cfg.opts.mode == armor_core::Mode::X86
                    && cfg.opts.relax_stack_tso
                    && cfg.opts.policy == Policy::Proven,
            ) << 31);
        let policy_bits: u32 = match cfg.opts.policy {
            Policy::Strict => 0,
            Policy::Proven => 1,
            Policy::UnsoundPlain => 2,
        };
        let mode_bit: u32 = match cfg.opts.mode {
            armor_core::Mode::X64 => 0,
            armor_core::Mode::X86 => 1,
        };
        let max_insts = (cfg.opts.max_insts.min(0x7ff)) as u32;
        let opts_bits: u32 = (policy_bits & 0x3)
            | (u32::from(cfg.opts.denormal_flag) << 2)
            | (u32::from(cfg.opts.fuel_poll) << 3)
            | (u32::from(cfg.opts.in_region_loops) << 4)
            | (u32::from(cfg.opts.indirect_ic) << 5)
            | (u32::from(cfg.opts.avx) << 6)
            | (u32::from(cfg.opts.inline_l1_indirect) << 7)
            | ((u32::from(cfg.opts.mxcsr_masks) & 0x3f) << 8)
            | (u32::from(cfg.pdata_hints) << 14)
            | (mode_bit << 15)
            | (max_insts << 16)
            | (u32::from(cfg.opts.inline_ras_push) << 27)
            | (u32::from(cfg.opts.relax_vector_tso) << 28)
            | (u32::from(cfg.opts.relax_memcpy_tso) << 29)
            | (u32::from(cfg.volatile_metadata) << 30)
            | (u32::from(cfg.opts.inline_ras) << 31);
        CacheKey {
            build_tag,
            host_features: host_bits,
            opts_bits,
            pe_timestamp: identity.time_date_stamp,
            pe_size_of_image: identity.size_of_image,
            pe_checksum: identity.checksum,
            pe_header_hash: identity.header_hash,
            module_load_base: identity.image_base,
        }
    }

    /// The configuration half of the key (`host_features`, `opts_bits`):
    /// what [`cache_filename`] mixes in besides the module identity.
    pub fn config(&self) -> u64 {
        (u64::from(self.host_features) << 32) | u64::from(self.opts_bits)
    }
}

/// Deterministic ASCII filename for a PE module under one configuration
/// ([`CacheKey::config`]): `m_<16-hex>.armorcache`.
pub fn cache_filename(id: &PeIdentity, config: u64) -> String {
    let mut buf = [0u8; 36];
    buf[0..4].copy_from_slice(&id.time_date_stamp.to_le_bytes());
    buf[4..8].copy_from_slice(&id.size_of_image.to_le_bytes());
    buf[8..12].copy_from_slice(&id.checksum.to_le_bytes());
    buf[12..20].copy_from_slice(&id.header_hash.to_le_bytes());
    buf[20..28].copy_from_slice(&id.image_base.to_le_bytes());
    buf[28..36].copy_from_slice(&config.to_le_bytes());
    let h = fnv1a64(&buf);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(29);
    s.push_str("m_");
    for sh in (0..16).rev() {
        s.push(HEX[((h >> (sh * 4)) & 0xf) as usize] as char);
    }
    s.push_str(".armorcache");
    s
}

/// Unpatched, position-independent compiled region ready for serialization or
/// warm re-publication through `Cache::publish_cached_batch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskRegion {
    pub rip_rva: u32,
    pub guest_len: u16,
    pub guest_insts: u16,
    pub sets_mxcsr: bool,
    pub pure_x87: bool,
    pub x87_sync: bool,
    pub skip_l1_poll: bool,
    pub used_ro_hint: bool,
    pub compiled_loop: bool,
    /// Compiled with split accesses (`FLAG_SPLIT`).
    pub split: bool,
    pub code: Vec<u8>,
    pub exits: Vec<ExitSite>,
    pub ic_sites: Vec<IcSite>,
    /// `(host_offset, guest_rva)` ascending by `host_offset`.
    pub pcs: Vec<(u32, u32)>,
    /// `(fault_host_offset, recovery_stub_offset)` strictly ascending by `fault_host_offset`.
    pub faults: Vec<(u32, u32)>,
    /// [`Compiled::hot_len`] (`0`: unsplit).
    pub hot_len: u32,
    /// [`Compiled::relocs`], strictly ascending.
    pub relocs: Vec<u32>,
    /// Set for code that may change between launches (`FLAG_VERIFIED`).
    pub verify: Option<Verify>,
    /// 1-hop local status-flag demand at region entry (6-bit `FlagSet` mask).
    pub entry_flags_live: u8,
    /// Non-contiguous extra guest spans `(span_rva, span_len)` chained into this superblock.
    pub extra_spans: [(u32, u16); MAX_EXTRA_SPANS],
    /// Number of valid entries in `extra_spans` (`0..=MAX_EXTRA_SPANS`).
    pub extra_spans_len: u8,
    /// True iff this region narrowed an exit using cross-region `entry_flags_live`.
    pub used_ext_flags: bool,
    /// Precomputed `uses_fp` flag (`None` on legacy v9 records without `FLAG2_HAS_USES_FP`).
    pub uses_fp: Option<bool>,
}

/// What a verified record was compiled from: its exact guest bytes and
/// [`hints_fingerprint`] over them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verify {
    pub hints: u64,
    pub bytes: Vec<u8>,
}

impl Verify {
    /// True when `live` (the bytes fetched at the record's RIP, possibly
    /// longer) starts with the compiled bytes and `hints` matches.
    pub fn matches(&self, live: &[u8], hints: u64) -> bool {
        self.hints == hints && live.get(..self.bytes.len()) == Some(&self.bytes[..])
    }
}

/// Everything besides the guest bytes that decides how `[rip, rip + len)`
/// translates and may differ between launches with the same `CacheKey`:
/// the policy hint ranges over it (clipped, relative to `rip`; the
/// translator only asks whether each guest PC lies in one), the unaligned
/// PCs compiled split, and the pinned x87 `TOP`. The rest of `Options` is
/// fixed by the key and the staging rules (all-masked MXCSR, not Checked,
/// the configured `max_insts`).
pub fn hints_fingerprint(
    rip: u64,
    len: u64,
    lists: [&[AddrRange]; 5],
    split: &[u64],
    x87_top: Option<u8>,
) -> u64 {
    let hi = rip.saturating_add(len);
    let mut h = FNV_OFFSET;
    for (i, list) in lists.into_iter().enumerate() {
        h = fnv1a_const_u64(h, 0xa000 + i as u64);
        let from = list.partition_point(|r| r.end <= rip);
        for r in list[from..].iter().take_while(|r| r.start < hi) {
            let (lo, end) = (r.start.max(rip), r.end.min(hi));
            if lo < end {
                h = fnv1a_const_u64(h, lo - rip);
                h = fnv1a_const_u64(h, end - rip);
            }
        }
    }
    h = fnv1a_const_u64(h, 0xb000);
    for &pc in split.iter().filter(|&&pc| pc >= rip && pc < hi) {
        h = fnv1a_const_u64(h, pc - rip);
    }
    fnv1a_const_u64(h, x87_top.map_or(0x100, u64::from))
}

fn spans_disjoint_and_valid(
    rip_rva: u32,
    guest_len: u16,
    extra: &[(u32, u16)],
    img_size: u32,
) -> bool {
    let s0_hi = match rip_rva.checked_add(u32::from(guest_len)) {
        Some(hi) if hi <= img_size => hi,
        _ => return false,
    };
    for (i, &(srva, slen)) in extra.iter().enumerate() {
        if slen == 0 || usize::from(slen) > MAX_EXTRA_SPAN_BYTES {
            return false;
        }
        let Some(shi) = srva.checked_add(u32::from(slen)) else {
            return false;
        };
        if shi > img_size || u64::from(srva.abs_diff(rip_rva)) > MAX_SUPERBLOCK_DIST {
            return false;
        }
        if srva < s0_hi && rip_rva < shi {
            return false;
        }
        for &(prva, plen) in &extra[..i] {
            let phi = prva + u32::from(plen);
            if srva < phi && prva < shi {
                return false;
            }
        }
    }
    true
}

fn rva_in_spans(rva: u32, rip_rva: u32, guest_len: u16, extra: &[(u32, u16)]) -> bool {
    if rva >= rip_rva && rva < rip_rva + u32::from(guest_len) {
        return true;
    }
    extra
        .iter()
        .any(|&(srva, slen)| rva >= srva && rva < srva + u32::from(slen))
}

fn all_spans_in_ranges(
    ranges: &[AddrRange],
    base: u64,
    rip_rva: u32,
    guest_len: u16,
    extra: &[(u32, u16)],
) -> bool {
    if !span_in_ranges(ranges, base + u64::from(rip_rva), u64::from(guest_len)) {
        return false;
    }
    extra
        .iter()
        .all(|&(srva, slen)| span_in_ranges(ranges, base + u64::from(srva), u64::from(slen)))
}

impl DiskRegion {
    /// Active extra spans `(span_rva, span_len)` for this region.
    pub fn extra_spans_slice(&self) -> &[(u32, u16)] {
        &self.extra_spans[..self.extra_spans_len as usize]
    }

    /// Capture an unmutated `Compiled` region relative to `module_base`.
    /// Returns `None` if any field exceeds on-disk format limits.
    pub fn from_compiled(
        module_base: u64,
        module_size: u32,
        rip: u64,
        c: &Compiled,
        used_ro_hint: bool,
        compiled_loop: bool,
    ) -> Option<Self> {
        let rip_rva = u32::try_from(rip.checked_sub(module_base)?).ok()?;
        let guest_len = u16::try_from(c.guest_len).ok()?;
        let guest_insts = u16::try_from(c.guest_insts).ok()?;
        if guest_len == 0
            || guest_len as u64 > MAX_GUEST
            || guest_insts == 0
            || rip_rva.checked_add(guest_len as u32)? > module_size
        {
            return None;
        }
        if c.code.is_empty()
            || !c.code.len().is_multiple_of(4)
            || c.code.len() > MAX_REGION_CODE_BYTES
            || c.exits.len() > MAX_EXITS_PER_REGION
            || c.ic_sites.len() > MAX_IC_SITES_PER_REGION
            || c.pcs.is_empty()
            || c.pcs.len() > MAX_PCS_PER_REGION
            || c.faults.len() > MAX_FAULTS_PER_REGION
            || c.relocs.len() > MAX_RELOCS_PER_REGION
        {
            return None;
        }
        let mut extra_spans = [(0u32, 0u16); MAX_EXTRA_SPANS];
        let mut extra_spans_len = 0u8;
        for &(epc, elen) in c.extra_spans.as_slice() {
            let erva = u32::try_from(epc.checked_sub(module_base)?).ok()?;
            extra_spans[extra_spans_len as usize] = (erva, elen);
            extra_spans_len += 1;
        }
        let extra_sl = &extra_spans[..extra_spans_len as usize];
        if !spans_disjoint_and_valid(rip_rva, guest_len, extra_sl, module_size) {
            return None;
        }
        let mut pcs = Vec::with_capacity(c.pcs.len());
        for &(off, gpc) in &c.pcs {
            let rva = u32::try_from(gpc.checked_sub(module_base)?).ok()?;
            if !rva_in_spans(rva, rip_rva, guest_len, extra_sl) {
                return None;
            }
            pcs.push((off, rva));
        }
        Some(DiskRegion {
            rip_rva,
            guest_len,
            guest_insts,
            sets_mxcsr: c.sets_mxcsr,
            pure_x87: c.pure_x87,
            x87_sync: c.x87_sync,
            skip_l1_poll: c.skip_l1_poll,
            used_ro_hint,
            compiled_loop,
            split: false,
            code: c.code.clone(),
            exits: c.exits.clone(),
            ic_sites: c.ic_sites.clone(),
            pcs,
            faults: c.faults.clone(),
            hot_len: c.hot_len,
            relocs: c.relocs.clone(),
            verify: None,
            entry_flags_live: c.entry_flags_live & 0x3f,
            extra_spans,
            extra_spans_len,
            used_ext_flags: !c.flag_dep_targets.is_empty(),
            uses_fp: None,
        })
    }

    /// Exact serialized byte length of this record.
    pub fn serialized_size(&self) -> usize {
        RECORD_HEADER
            + self.code.len()
            + self.exits.len() * 12
            + self.ic_sites.len() * 13
            + self.pcs.len() * 8
            + self.faults.len() * 8
            + self.relocs.len() * 4
            + usize::from(self.extra_spans_len) * 6
            + self.verify.as_ref().map_or(0, |v| 8 + v.bytes.len())
    }

    /// Reconstruct a [`Compiled`] suitable for `Cache::publish_cached_batch`.
    pub fn to_compiled(&self, module_base: u64) -> Compiled {
        let mut extra_spans = ExtraSpans::default();
        for &(erva, elen) in self.extra_spans_slice() {
            extra_spans.push(module_base + u64::from(erva), elen);
        }
        Compiled {
            code: self.code.clone(),
            hot_len: self.hot_len,
            relocs: self.relocs.clone(),
            exits: self.exits.clone(),
            ic_sites: self.ic_sites.clone(),
            pcs: self
                .pcs
                .iter()
                .map(|&(off, rva)| (off, module_base + rva as u64))
                .collect(),
            guest_len: self.guest_len as u64,
            guest_insts: self.guest_insts as usize,
            spills: 0,
            relaxed: Vec::new(),
            ro_ranges: Vec::new(),
            faults: self.faults.clone(),
            sets_mxcsr: self.sets_mxcsr,
            writes_gs_base: false,
            counted_chunk: false,
            counted_chunk_exit_flags: false,
            pure_x87: self.pure_x87,
            x87_sync: self.x87_sync,
            skip_l1_poll: self.skip_l1_poll,
            entry_flags_live: self.entry_flags_live & 0x3f,
            flag_dep_targets: Vec::new(),
            extra_spans,
            has_jump_table: false,
            // Warm disk-loaded records do not persist EBP relaxation stats counters.
            has_ebp_guard: false,
            has_ebp_sp_relaxed: false,
        }
    }
}

const PENDING_FLAG_RO_HINT: u8 = 1 << 0;
const PENDING_FLAG_VERIFIED: u8 = 1 << 1;
const PENDING_FLAG_EXT_FLAGS: u8 = 1 << 2;

/// Compact per-entry metadata for a record stored inside [`PendingStore::blob`]
/// or [`PendingBatch::blob`] (zero heap allocations per record).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingMeta {
    pub offset: u32,
    pub len: u32,
    pub guest_len: u16,
    pub flags: u8,
    pub extra_spans_len: u8,
    pub extra_spans: [(u32, u16); MAX_EXTRA_SPANS],
}

impl PendingMeta {
    #[inline]
    pub fn used_ro_hint(&self) -> bool {
        (self.flags & PENDING_FLAG_RO_HINT) != 0
    }

    #[inline]
    pub fn is_verified(&self) -> bool {
        (self.flags & PENDING_FLAG_VERIFIED) != 0
    }

    #[inline]
    pub fn extra_spans_slice(&self) -> &[(u32, u16)] {
        &self.extra_spans[..self.extra_spans_len as usize]
    }

    #[inline]
    pub fn serialized_size(&self) -> usize {
        self.len as usize
    }
}

/// Pre-encoded record built lock-free directly from [`Compiled`] in one flat
/// byte buffer (avoiding [`DiskRegion`]'s 7 separate `Vec` allocations).
#[derive(Debug)]
pub(crate) struct PackedRecord {
    pub rip_rva: u32,
    pub guest_len: u16,
    pub flags: u8,
    pub extra_spans_len: u8,
    pub extra_spans: [(u32, u16); MAX_EXTRA_SPANS],
    pub bytes: Vec<u8>,
}

impl PackedRecord {
    #[inline]
    pub fn used_ro_hint(&self) -> bool {
        (self.flags & PENDING_FLAG_RO_HINT) != 0
    }

    #[inline]
    pub fn is_verified(&self) -> bool {
        (self.flags & PENDING_FLAG_VERIFIED) != 0
    }

    #[inline]
    pub fn used_ext_flags(&self) -> bool {
        (self.flags & PENDING_FLAG_EXT_FLAGS) != 0
    }

    #[inline]
    pub fn extra_spans_slice(&self) -> &[(u32, u16)] {
        &self.extra_spans[..self.extra_spans_len as usize]
    }

    #[inline]
    pub fn serialized_size(&self) -> usize {
        self.bytes.len()
    }

    /// Encode `c` directly into the exact wire format of [`encode_record`]
    /// without cloning intermediate `Vec`s.
    #[allow(clippy::too_many_arguments)]
    pub fn from_compiled(
        module_base: u64,
        module_size: u32,
        rip: u64,
        c: &Compiled,
        used_ro_hint: bool,
        compiled_loop: bool,
        split: bool,
        uses_fp: Option<bool>,
        verify: Option<(u64, &[u8])>,
    ) -> Option<Self> {
        let rip_rva = u32::try_from(rip.checked_sub(module_base)?).ok()?;
        let guest_len = u16::try_from(c.guest_len).ok()?;
        let guest_insts = u16::try_from(c.guest_insts).ok()?;
        if guest_len == 0
            || guest_len as u64 > MAX_GUEST
            || guest_insts == 0
            || rip_rva.checked_add(guest_len as u32)? > module_size
        {
            return None;
        }
        if c.code.is_empty()
            || !c.code.len().is_multiple_of(4)
            || c.code.len() > MAX_REGION_CODE_BYTES
            || c.exits.len() > MAX_EXITS_PER_REGION
            || c.ic_sites.len() > MAX_IC_SITES_PER_REGION
            || c.pcs.is_empty()
            || c.pcs.len() > MAX_PCS_PER_REGION
            || c.faults.len() > MAX_FAULTS_PER_REGION
            || c.relocs.len() > MAX_RELOCS_PER_REGION
        {
            return None;
        }
        if let Some((_, vbytes)) = verify
            && vbytes.len() != usize::from(guest_len)
        {
            return None;
        }
        let mut extra_spans = [(0u32, 0u16); MAX_EXTRA_SPANS];
        let mut extra_spans_len = 0u8;
        for &(epc, elen) in c.extra_spans.as_slice() {
            let erva = u32::try_from(epc.checked_sub(module_base)?).ok()?;
            extra_spans[extra_spans_len as usize] = (erva, elen);
            extra_spans_len += 1;
        }
        let extra_sl = &extra_spans[..extra_spans_len as usize];
        if !spans_disjoint_and_valid(rip_rva, guest_len, extra_sl, module_size) {
            return None;
        }
        for &(_, gpc) in &c.pcs {
            let rva = u32::try_from(gpc.checked_sub(module_base)?).ok()?;
            if !rva_in_spans(rva, rip_rva, guest_len, extra_sl) {
                return None;
            }
        }
        let used_ext_flags = !c.flag_dep_targets.is_empty();
        let total_len = RECORD_HEADER
            + c.code.len()
            + c.exits.len() * 12
            + c.ic_sites.len() * 13
            + c.pcs.len() * 8
            + c.faults.len() * 8
            + c.relocs.len() * 4
            + usize::from(extra_spans_len) * 6
            + verify.map_or(0, |(_, vb)| 8 + vb.len());
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&rip_rva.to_le_bytes());
        out.extend_from_slice(&guest_len.to_le_bytes());
        out.extend_from_slice(&guest_insts.to_le_bytes());
        let rec_flags = (u8::from(c.sets_mxcsr) * FLAG_SETS_MXCSR)
            | (u8::from(used_ro_hint) * FLAG_USED_RO_HINT)
            | (u8::from(compiled_loop) * FLAG_COMPILED_LOOP)
            | (u8::from(split) * FLAG_SPLIT)
            | (u8::from(verify.is_some()) * FLAG_VERIFIED)
            | (u8::from(c.pure_x87) * FLAG_PURE_X87)
            | (u8::from(c.x87_sync) * FLAG_X87_SYNC)
            | (u8::from(c.skip_l1_poll) * FLAG_SKIP_L1_POLL);
        out.push(rec_flags);
        out.push(c.entry_flags_live & 0x3f);
        out.extend_from_slice(&(c.exits.len() as u16).to_le_bytes());
        out.extend_from_slice(&(c.ic_sites.len() as u16).to_le_bytes());
        out.extend_from_slice(&(c.pcs.len() as u16).to_le_bytes());
        out.extend_from_slice(&(c.faults.len() as u16).to_le_bytes());
        out.extend_from_slice(&(c.code.len() as u32).to_le_bytes());
        out.extend_from_slice(&c.hot_len.to_le_bytes());
        out.extend_from_slice(&(c.relocs.len() as u16).to_le_bytes());
        out.push(extra_spans_len);
        let flags2 = (u8::from(used_ext_flags) * FLAG2_USED_EXT_FLAGS)
            | match uses_fp {
                Some(v) => FLAG2_HAS_USES_FP | (u8::from(v) * FLAG2_USES_FP),
                None => 0,
            };
        out.push(flags2);
        out.extend_from_slice(&c.code);
        for x in &c.exits {
            out.extend_from_slice(&x.offset.to_le_bytes());
            out.extend_from_slice(&x.target.to_le_bytes());
        }
        for s in &c.ic_sites {
            out.extend_from_slice(&s.literal_offset.to_le_bytes());
            out.extend_from_slice(&s.branch_offset.to_le_bytes());
            out.extend_from_slice(&s.slow_offset.to_le_bytes());
            out.push(match s.kind {
                IcKind::Jump => 0,
                IcKind::Call => 1,
            });
        }
        for &(off, gpc) in &c.pcs {
            let rva = (gpc - module_base) as u32;
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&rva.to_le_bytes());
        }
        for &(at, stub) in &c.faults {
            out.extend_from_slice(&at.to_le_bytes());
            out.extend_from_slice(&stub.to_le_bytes());
        }
        for &at in &c.relocs {
            out.extend_from_slice(&at.to_le_bytes());
        }
        for &(erva, elen) in extra_sl {
            out.extend_from_slice(&erva.to_le_bytes());
            out.extend_from_slice(&elen.to_le_bytes());
        }
        if let Some((hints, vb)) = verify {
            out.extend_from_slice(&hints.to_le_bytes());
            out.extend_from_slice(vb);
        }
        debug_assert_eq!(out.len(), total_len);
        let flags = (u8::from(used_ro_hint) * PENDING_FLAG_RO_HINT)
            | (u8::from(verify.is_some()) * PENDING_FLAG_VERIFIED)
            | (u8::from(used_ext_flags) * PENDING_FLAG_EXT_FLAGS);
        Some(PackedRecord {
            rip_rva,
            guest_len,
            flags,
            extra_spans_len,
            extra_spans,
            bytes: out,
        })
    }
}

/// Contiguous flat byte store backing a module's unsaved staged records.
/// Replaces `BTreeMap<u32, DiskRegion>` (7 heap `Vec`s per staged region) with
/// one growable `blob` + a flat `PendingMeta` map, cutting cold/semi-warm
/// staging RSS by ~3–4× and turning checkpoint serialization into raw `memcpy`.
#[derive(Debug, Default)]
pub(crate) struct PendingStore {
    blob: Vec<u8>,
    dead_bytes: usize,
    entries: BTreeMap<u32, PendingMeta>,
}

/// Moved-out packed pending delta handed to the lock-free disk writer.
#[derive(Debug, Default)]
pub(crate) struct PendingBatch {
    pub blob: Vec<u8>,
    /// Sorted by `rip_rva`.
    pub entries: Vec<(u32, PendingMeta)>,
}

impl PendingBatch {
    #[cfg(test)]
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn bytes(&self, meta: &PendingMeta) -> &[u8] {
        let start = meta.offset as usize;
        &self.blob[start..start + meta.len as usize]
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.entries.iter().map(|(_, m)| m.len as usize).sum()
    }

    #[cfg(test)]
    pub fn decode_regions(&self, base: u64, img_size: u32) -> Vec<DiskRegion> {
        self.entries
            .iter()
            .filter_map(|(_, meta)| {
                let mut c = Cursor {
                    buf: self.bytes(meta),
                    pos: 0,
                };
                decode_record(&mut c, base, img_size)
            })
            .collect()
    }
}

impl PendingStore {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn contains_key(&self, rva: &u32) -> bool {
        self.entries.contains_key(rva)
    }

    #[inline]
    pub fn first_size(&self) -> usize {
        self.entries
            .values()
            .next()
            .map_or(usize::MAX, PendingMeta::serialized_size)
    }

    #[cfg(test)]
    pub fn blob_capacity(&self) -> usize {
        self.blob.capacity()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.blob = Vec::new();
        self.dead_bytes = 0;
    }

    fn compact(&mut self) {
        if self.entries.is_empty() {
            self.blob = Vec::new();
            self.dead_bytes = 0;
            return;
        }
        let live_bytes: usize = self.entries.values().map(|m| m.len as usize).sum();
        let mut new_blob = Vec::with_capacity(live_bytes);
        for meta in self.entries.values_mut() {
            let old_start = meta.offset as usize;
            let len = meta.len as usize;
            let new_off = new_blob.len() as u32;
            new_blob.extend_from_slice(&self.blob[old_start..old_start + len]);
            meta.offset = new_off;
        }
        self.blob = new_blob;
        self.dead_bytes = 0;
    }

    fn maybe_compact(&mut self) {
        if self.entries.is_empty() {
            self.blob = Vec::new();
            self.dead_bytes = 0;
        } else if self.dead_bytes >= 64 * 1024
            && self.dead_bytes.saturating_mul(3) > self.blob.len()
        {
            self.compact();
        }
    }

    pub fn insert_packed(&mut self, r: PackedRecord) {
        if self.blob.len().saturating_add(r.bytes.len()) > u32::MAX as usize {
            self.compact();
        }
        let Ok(offset) = u32::try_from(self.blob.len()) else {
            return;
        };
        let Ok(len) = u32::try_from(r.bytes.len()) else {
            return;
        };
        self.blob.extend_from_slice(&r.bytes);
        let meta = PendingMeta {
            offset,
            len,
            guest_len: r.guest_len,
            flags: r.flags,
            extra_spans_len: r.extra_spans_len,
            extra_spans: r.extra_spans,
        };
        if let Some(old) = self.entries.insert(r.rip_rva, meta) {
            self.dead_bytes += old.len as usize;
        }
    }

    pub fn insert_raw_if_vacant(&mut self, rva: u32, mut meta: PendingMeta, bytes: &[u8]) -> bool {
        if self.entries.contains_key(&rva) {
            return false;
        }
        if self.blob.len().saturating_add(bytes.len()) > u32::MAX as usize {
            self.compact();
        }
        let Ok(offset) = u32::try_from(self.blob.len()) else {
            return false;
        };
        self.blob.extend_from_slice(bytes);
        meta.offset = offset;
        meta.len = bytes.len() as u32;
        self.entries.insert(rva, meta);
        true
    }

    pub fn remove(&mut self, rva: &u32) -> Option<PendingMeta> {
        let old = self.entries.remove(rva)?;
        self.dead_bytes += old.len as usize;
        self.maybe_compact();
        Some(old)
    }

    pub fn retain_entries(&mut self, mut keep: impl FnMut(u32, &PendingMeta) -> bool) -> usize {
        let mut dropped = 0usize;
        self.entries.retain(|&rva, meta| {
            let k = keep(rva, meta);
            if !k {
                dropped += meta.len as usize;
            }
            k
        });
        if dropped > 0 {
            self.dead_bytes += dropped;
            self.maybe_compact();
        }
        dropped
    }

    /// Move out the leading entries (in RVA order) fitting within `budget`
    /// bytes. When all entries fit and `dead_bytes == 0`, moves `self.blob`
    /// out in O(1) with zero copying.
    pub fn take_upto(&mut self, budget: usize) -> (PendingBatch, usize) {
        let mut taken_bytes = 0usize;
        let cut = self
            .entries
            .iter()
            .find(|(_, m)| {
                taken_bytes += m.len as usize;
                taken_bytes > budget
            })
            .map(|(&rva, m)| {
                taken_bytes -= m.len as usize;
                rva
            });
        match cut {
            None => {
                if self.dead_bytes == 0 {
                    let entries: Vec<(u32, PendingMeta)> =
                        core::mem::take(&mut self.entries).into_iter().collect();
                    let blob = core::mem::take(&mut self.blob);
                    (PendingBatch { blob, entries }, taken_bytes)
                } else {
                    let mut blob = Vec::with_capacity(taken_bytes);
                    let mut entries = Vec::with_capacity(self.entries.len());
                    for (rva, mut meta) in core::mem::take(&mut self.entries) {
                        let start = meta.offset as usize;
                        let len = meta.len as usize;
                        meta.offset = blob.len() as u32;
                        blob.extend_from_slice(&self.blob[start..start + len]);
                        entries.push((rva, meta));
                    }
                    self.blob = Vec::new();
                    self.dead_bytes = 0;
                    (PendingBatch { blob, entries }, taken_bytes)
                }
            }
            Some(cut_rva) => {
                let rest = self.entries.split_off(&cut_rva);
                let taken_map = core::mem::replace(&mut self.entries, rest);
                let mut blob = Vec::with_capacity(taken_bytes);
                let mut entries = Vec::with_capacity(taken_map.len());
                for (rva, mut meta) in taken_map {
                    let start = meta.offset as usize;
                    let len = meta.len as usize;
                    meta.offset = blob.len() as u32;
                    blob.extend_from_slice(&self.blob[start..start + len]);
                    entries.push((rva, meta));
                }
                self.dead_bytes += taken_bytes;
                self.maybe_compact();
                (PendingBatch { blob, entries }, taken_bytes)
            }
        }
    }
}

fn encode_record(out: &mut Vec<u8>, r: &DiskRegion) {
    out.extend_from_slice(&r.rip_rva.to_le_bytes());
    out.extend_from_slice(&r.guest_len.to_le_bytes());
    out.extend_from_slice(&r.guest_insts.to_le_bytes());
    let flags = (u8::from(r.sets_mxcsr) * FLAG_SETS_MXCSR)
        | (u8::from(r.used_ro_hint) * FLAG_USED_RO_HINT)
        | (u8::from(r.compiled_loop) * FLAG_COMPILED_LOOP)
        | (u8::from(r.split) * FLAG_SPLIT)
        | (u8::from(r.verify.is_some()) * FLAG_VERIFIED)
        | (u8::from(r.pure_x87) * FLAG_PURE_X87)
        | (u8::from(r.x87_sync) * FLAG_X87_SYNC)
        | (u8::from(r.skip_l1_poll) * FLAG_SKIP_L1_POLL);
    out.push(flags);
    out.push(r.entry_flags_live & 0x3f);
    out.extend_from_slice(&(r.exits.len() as u16).to_le_bytes());
    out.extend_from_slice(&(r.ic_sites.len() as u16).to_le_bytes());
    out.extend_from_slice(&(r.pcs.len() as u16).to_le_bytes());
    out.extend_from_slice(&(r.faults.len() as u16).to_le_bytes());
    out.extend_from_slice(&(r.code.len() as u32).to_le_bytes());
    out.extend_from_slice(&r.hot_len.to_le_bytes());
    out.extend_from_slice(&(r.relocs.len() as u16).to_le_bytes());
    out.push(r.extra_spans_len);
    let flags2 = (u8::from(r.used_ext_flags) * FLAG2_USED_EXT_FLAGS)
        | match r.uses_fp {
            Some(v) => FLAG2_HAS_USES_FP | (u8::from(v) * FLAG2_USES_FP),
            None => 0,
        };
    out.push(flags2);
    out.extend_from_slice(&r.code);
    for x in &r.exits {
        out.extend_from_slice(&x.offset.to_le_bytes());
        out.extend_from_slice(&x.target.to_le_bytes());
    }
    for s in &r.ic_sites {
        out.extend_from_slice(&s.literal_offset.to_le_bytes());
        out.extend_from_slice(&s.branch_offset.to_le_bytes());
        out.extend_from_slice(&s.slow_offset.to_le_bytes());
        out.push(match s.kind {
            IcKind::Jump => 0,
            IcKind::Call => 1,
        });
    }
    for &(off, rva) in &r.pcs {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&rva.to_le_bytes());
    }
    for &(at, stub) in &r.faults {
        out.extend_from_slice(&at.to_le_bytes());
        out.extend_from_slice(&stub.to_le_bytes());
    }
    for &at in &r.relocs {
        out.extend_from_slice(&at.to_le_bytes());
    }
    for &(erva, elen) in r.extra_spans_slice() {
        out.extend_from_slice(&erva.to_le_bytes());
        out.extend_from_slice(&elen.to_le_bytes());
    }
    if let Some(v) = &r.verify {
        out.extend_from_slice(&v.hints.to_le_bytes());
        out.extend_from_slice(&v.bytes);
    }
}

/// Fill the 80-byte header of `out` (payload already appended after it).
fn finish_header(out: &mut [u8], key: &CacheKey, count: usize) {
    let payload_len = out.len() - HEADER_BYTES;
    let payload_crc = crate::crc32c::crc32c(&out[HEADER_BYTES..]);
    out[0..8].copy_from_slice(&MAGIC);
    out[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&(count as u32).to_le_bytes());
    out[16..24].copy_from_slice(&key.build_tag.to_le_bytes());
    out[24..28].copy_from_slice(&key.host_features.to_le_bytes());
    out[28..32].copy_from_slice(&key.opts_bits.to_le_bytes());
    out[32..36].copy_from_slice(&key.pe_timestamp.to_le_bytes());
    out[36..40].copy_from_slice(&key.pe_size_of_image.to_le_bytes());
    out[40..44].copy_from_slice(&key.pe_checksum.to_le_bytes());
    out[44..48].copy_from_slice(&0u32.to_le_bytes());
    out[48..56].copy_from_slice(&key.pe_header_hash.to_le_bytes());
    out[56..64].copy_from_slice(&key.module_load_base.to_le_bytes());
    out[64..72].copy_from_slice(&(payload_len as u64).to_le_bytes());
    out[72..80].copy_from_slice(&u64::from(payload_crc).to_le_bytes());
}

/// Bytes of a trailer holding `tombs` tombstones and `unaligned` RVAs.
const fn trailer_size(tombs: usize, unaligned: usize) -> usize {
    8 + tombs * 8 + unaligned * 4
}

fn encode_trailer(out: &mut Vec<u8>, tombs: &[(u32, u32)], unaligned: &[u32]) {
    out.extend_from_slice(&(tombs.len() as u32).to_le_bytes());
    for &(lo, hi) in tombs {
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out.extend_from_slice(&(unaligned.len() as u32).to_le_bytes());
    for &r in unaligned {
        out.extend_from_slice(&r.to_le_bytes());
    }
}

/// One segment: `regions`, then the trailer. `tombs` are `lo < hi` ranges and
/// `unaligned` strictly ascending (callers normalize). `None` when it would
/// hold nothing or break a format limit.
fn encode_one(
    key: &CacheKey,
    regions: &[&DiskRegion],
    tombs: &[(u32, u32)],
    unaligned: &[u32],
) -> Option<Vec<u8>> {
    if (regions.is_empty() && tombs.is_empty() && unaligned.is_empty())
        || regions.len() > MAX_REGIONS_PER_MODULE
        || tombs.len() > MAX_TOMBSTONES_PER_SEGMENT
        || unaligned.len() > MAX_UNALIGNED_PER_MODULE
    {
        return None;
    }
    let mut payload_len = trailer_size(tombs.len(), unaligned.len());
    for r in regions {
        payload_len = payload_len.checked_add(r.serialized_size())?;
    }
    let total = HEADER_BYTES.checked_add(payload_len)?;
    if total > MAX_MODULE_CACHE_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    // Reserve header, fill after the payload checksum is computed.
    out.resize(HEADER_BYTES, 0);
    for r in regions {
        encode_record(&mut out, r);
    }
    encode_trailer(&mut out, tombs, unaligned);
    debug_assert_eq!(out.len(), total);
    finish_header(&mut out, key, regions.len());
    Some(out)
}

/// Serialize `key` and `regions` into a one-segment `.armorcache` image (empty
/// trailer). Returns `None` if `regions` is empty or exceeds
/// [`MAX_MODULE_CACHE_BYTES`].
pub fn encode(key: &CacheKey, regions: &[DiskRegion]) -> Option<Vec<u8>> {
    if regions.is_empty() {
        return None;
    }
    let refs: Vec<&DiskRegion> = regions.iter().collect();
    encode_one(key, &refs, &[], &[])
}

/// Result of [`merge_encode`]: the new file image plus the sorted RVAs it holds.
#[derive(Debug)]
pub struct Merged {
    /// Full `.armorcache` image (no region and no unaligned RVA: decodes as a miss).
    pub blob: Vec<u8>,
    /// Sorted, deduplicated `rip_rva`s stored in `blob`.
    pub rvas: Vec<u32>,
    /// Serialized payload bytes in `blob` (excluding the header).
    pub payload_bytes: usize,
    /// Sorted unaligned RVAs stored in `blob`.
    pub unaligned: Vec<u32>,
}

/// One validated segment: `(region count, payload start, payload end)`.
type Segment = (usize, usize, usize);

/// Every valid segment of a `.armorcache` image, in file order, and the
/// length they cover. A full write leaves one segment; a mid-run checkpoint
/// appends one more ([`encode_segment`]). The first segment must be valid;
/// the walk stops at the first later one that is not (an append cut short),
/// so the valid prefix still loads.
fn segments(bytes: &[u8], expected: &CacheKey) -> Option<(Vec<Segment>, usize)> {
    if bytes.len() > MAX_MODULE_CACHE_BYTES {
        return None;
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() && out.len() < MAX_SEGMENTS {
        let Some((n, end)) = check_segment(bytes, pos, expected) else {
            break;
        };
        out.push((n, pos + HEADER_BYTES, end));
        pos = end;
    }
    (!out.is_empty()).then_some((out, pos))
}

/// Keep only the last span per RVA (a later segment's record replaces an
/// earlier one), in file order.
fn latest_per_rva<T>(items: &mut Vec<T>, rva: impl Fn(&T) -> u32) {
    let mut seen = alloc::collections::BTreeSet::new();
    let mut keep: Vec<bool> = items.iter().rev().map(|x| seen.insert(rva(x))).collect();
    keep.reverse();
    let mut i = 0;
    items.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

/// Validate the segment header at `pos` against `expected` (magic, version,
/// key, payload length and CRC-32C). Returns the region count and the
/// payload's end.
fn check_segment(bytes: &[u8], pos: usize, expected: &CacheKey) -> Option<(usize, usize)> {
    let hdr = bytes.get(pos..pos.checked_add(HEADER_BYTES)?)?;
    let mut c = Cursor { buf: hdr, pos: 0 };
    if c.take(8)? != MAGIC {
        return None;
    }
    if c.u32()? != FORMAT_VERSION {
        return None;
    }
    let region_count = c.u32()? as usize;
    if region_count > MAX_REGIONS_PER_MODULE {
        return None;
    }
    let file_key = CacheKey {
        build_tag: c.u64()?,
        host_features: c.u32()?,
        opts_bits: c.u32()?,
        pe_timestamp: c.u32()?,
        pe_size_of_image: c.u32()?,
        pe_checksum: c.u32()?,
        pe_header_hash: {
            if c.u32()? != 0 {
                return None;
            }
            c.u64()?
        },
        module_load_base: c.u64()?,
    };
    if file_key != *expected {
        return None;
    }
    let payload_len = usize::try_from(c.u64()?).ok()?;
    let payload_crc = c.u64()?;
    let start = pos + HEADER_BYTES;
    let end = start.checked_add(payload_len)?;
    if payload_len < trailer_size(0, 0)
        || payload_crc >> 32 != 0
        || u64::from(crate::crc32c::crc32c(bytes.get(start..end)?)) != payload_crc
    {
        return None;
    }
    Some((region_count, end))
}

/// A segment's trailer: tombstones (`lo < hi`) and strictly ascending
/// unaligned RVAs, all inside the image.
#[derive(Debug, Default)]
struct Trailer {
    tombs: Vec<(u32, u32)>,
    unaligned: Vec<u32>,
}

/// Parse the trailer in `bytes[start..end]` (it must end exactly at `end`).
fn parse_trailer(bytes: &[u8], start: usize, end: usize, img_size: u32) -> Option<Trailer> {
    let mut c = Cursor {
        buf: &bytes[..end],
        pos: start,
    };
    let nt = c.u32()? as usize;
    if nt > MAX_TOMBSTONES_PER_SEGMENT {
        return None;
    }
    let mut tombs = Vec::with_capacity(nt.min((end - start) / 8));
    for _ in 0..nt {
        let (lo, hi) = (c.u32()?, c.u32()?);
        if lo >= hi || hi > img_size {
            return None;
        }
        tombs.push((lo, hi));
    }
    let nu = c.u32()? as usize;
    if nu > MAX_UNALIGNED_PER_MODULE {
        return None;
    }
    let mut unaligned: Vec<u32> = Vec::with_capacity(nu.min((end - start) / 4));
    for _ in 0..nu {
        let r = c.u32()?;
        if r >= img_size || unaligned.last().is_some_and(|&p| r <= p) {
            return None;
        }
        unaligned.push(r);
    }
    (c.pos == end).then_some(Trailer { tombs, unaligned })
}

/// A file's tombstones as disjoint `[start, end)` RVA intervals, each with the
/// latest segment whose tombstone covers it. A record of segment `s` is dead
/// when an interval it overlaps has a later segment. Built in O(k log k) for
/// `k` tombstones, queried in O(log k) per record (records are at most
/// `MAX_GUEST` bytes, so they overlap few intervals).
struct TombIndex(Vec<(u32, u32, u32)>);

impl TombIndex {
    /// `raw`: `(lo, hi, segment)` with `lo < hi`.
    fn new(raw: &[(u32, u32, u32)]) -> Self {
        let mut ev: Vec<(u32, bool, u32)> = Vec::with_capacity(raw.len() * 2);
        for &(lo, hi, seg) in raw {
            ev.push((lo, true, seg));
            ev.push((hi, false, seg));
        }
        ev.sort_unstable();
        let mut active: BTreeMap<u32, u32> = BTreeMap::new();
        let mut out: Vec<(u32, u32, u32)> = Vec::new();
        let mut i = 0;
        while i < ev.len() {
            let pos = ev[i].0;
            while let Some(&(p, start, seg)) = ev.get(i)
                && p == pos
            {
                if start {
                    *active.entry(seg).or_insert(0) += 1;
                } else if let Some(n) = active.get_mut(&seg) {
                    *n -= 1;
                    if *n == 0 {
                        active.remove(&seg);
                    }
                }
                i += 1;
            }
            if let (Some((&max, _)), Some(&(next, ..))) = (active.last_key_value(), ev.get(i)) {
                match out.last_mut() {
                    Some(l) if l.1 == pos && l.2 == max => l.1 = next,
                    _ => out.push((pos, next, max)),
                }
            }
        }
        TombIndex(out)
    }

    /// A record of segment `seg` at `[rva, rva + len)` lies under a tombstone
    /// of a later segment.
    fn kills(&self, rva: u32, len: u16, seg: u32) -> bool {
        let hi = rva.saturating_add(u32::from(len.max(1)));
        let mut i = self.0.partition_point(|iv| iv.1 <= rva);
        while let Some(&(start, _, max)) = self.0.get(i) {
            if start >= hi {
                return false;
            }
            if max > seg {
                return true;
            }
            i += 1;
        }
        false
    }
    /// A record of segment `seg` covering `[rva, rva + len)` and `extra` spans
    /// lies under a tombstone of a later segment.
    fn kills_spans(&self, rva: u32, len: u16, extra: &[(u32, u16)], seg: u32) -> bool {
        if self.kills(rva, len, seg) {
            return true;
        }
        extra
            .iter()
            .any(|&(srva, slen)| self.kills(srva, slen, seg))
    }
}

/// A record's structural span inside a file image (for merge/compaction).
#[derive(Clone, Copy)]
struct RawSpan {
    rva: u32,
    len: u16,
    start: usize,
    end: usize,
    verified: bool,
    extra_spans: [(u32, u16); MAX_EXTRA_SPANS],
    extra_spans_len: u8,
}

impl RawSpan {
    fn extra(&self) -> &[(u32, u16)] {
        &self.extra_spans[..self.extra_spans_len as usize]
    }
}

/// Byte spans of every record in the validated segment payload, and where
/// the records end (the trailer starts), or `None` on any structural error.
fn record_spans(bytes: &[u8], (count, start, end): Segment) -> Option<(Vec<RawSpan>, usize)> {
    let mut c = Cursor {
        buf: &bytes[..end],
        pos: start,
    };
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let start = c.pos;
        let rip_rva = c.u32()?;
        let guest_len = c.u16()?;
        c.take(2)?; // guest_insts
        let flags = c.u8()?;
        c.take(1)?; // entry_flags_live
        let exits = c.u16()? as usize;
        let ic = c.u16()? as usize;
        let pcs = c.u16()? as usize;
        let faults = c.u16()? as usize;
        let code = c.u32()? as usize;
        c.take(4)?; // hot_len
        let relocs = c.u16()? as usize;
        let extra_len = c.u8()? as usize;
        let _flags2 = c.u8()?;
        if guest_len == 0
            || code > MAX_REGION_CODE_BYTES
            || exits > MAX_EXITS_PER_REGION
            || ic > MAX_IC_SITES_PER_REGION
            || pcs > MAX_PCS_PER_REGION
            || faults > MAX_FAULTS_PER_REGION
            || relocs > MAX_RELOCS_PER_REGION
            || extra_len > MAX_EXTRA_SPANS
        {
            return None;
        }
        c.take(code + exits * 12 + ic * 13 + pcs * 8 + faults * 8 + relocs * 4)?;
        let mut extra_spans = [(0u32, 0u16); MAX_EXTRA_SPANS];
        for slot in &mut extra_spans[..extra_len] {
            let erva = c.u32()?;
            let elen = c.u16()?;
            *slot = (erva, elen);
        }
        let verify = if flags & FLAG_VERIFIED != 0 {
            8 + guest_len as usize
        } else {
            0
        };
        c.take(verify)?;
        out.push(RawSpan {
            rva: rip_rva,
            len: guest_len,
            start,
            end: c.pos,
            verified: verify != 0,
            extra_spans,
            extra_spans_len: extra_len as u8,
        });
    }
    Some((out, c.pos))
}

/// What an existing file holds for a full merge: record spans that survive
/// its own tombstones and later records, and its unaligned RVAs (sorted, deduped).
type OldFile = (Vec<RawSpan>, Vec<u32>);

fn read_old(bytes: &[u8], key: &CacheKey, invalidated: &[(u32, u32)]) -> Option<OldFile> {
    let (segs, _) = segments(bytes, key)?;
    let mut spans: Vec<(RawSpan, u32)> = Vec::new();
    let mut tombs: Vec<(u32, u32, u32)> = Vec::new();
    let mut unaligned = Vec::new();
    for (i, &seg) in segs.iter().enumerate() {
        let (sp, rec_end) = record_spans(bytes, seg)?;
        let t = parse_trailer(bytes, rec_end, seg.2, key.pe_size_of_image)?;
        let i = i as u32;
        spans.extend(sp.into_iter().map(|s| (s, i)));
        tombs.extend(t.tombs.into_iter().map(|(lo, hi)| (lo, hi, i)));
        unaligned.extend(t.unaligned);
    }
    // This process's invalidations are newer than every record on disk.
    tombs.extend(
        invalidated
            .iter()
            .filter(|&&(lo, hi)| lo < hi)
            .map(|&(lo, hi)| (lo, hi, u32::MAX)),
    );
    if !tombs.is_empty() {
        let idx = TombIndex::new(&tombs);
        spans.retain(|(s, seg)| !idx.kills_spans(s.rva, s.len, s.extra(), *seg));
    }
    if segs.len() > 1 {
        latest_per_rva(&mut spans, |(s, _)| s.rva);
    }
    unaligned.sort_unstable();
    unaligned.dedup();
    Some((spans.into_iter().map(|(s, _)| s).collect(), unaligned))
}

/// Full merge into one segment (`ProcessTerm`; no `DiskRegion` decode of the
/// old file).
///
/// Copies every record of `existing` (segments whose header matches `key`)
/// that survives the file's tombstones and later records, still lies in
/// `exec_ranges` (verified records need not: their bytes are checked at use,
/// and they are only ever staged inside the module's static code sections),
/// overlaps no `invalidated` RVA range and is not superseded by `pending`
/// (sorted by `rip_rva`), then appends `pending`. `pending` is newer than
/// every `invalidated` range (`Cache` stages no region whose compile
/// overlapped an invalidation), so only `exec_ranges` filters it.
/// The file's unaligned RVAs and `unaligned` (sorted) are kept. Respects
/// [`MAX_MODULE_CACHE_BYTES`] and the per-module region cap.
pub fn merge_encode(
    key: &CacheKey,
    existing: Option<&[u8]>,
    exec_ranges: &[AddrRange],
    invalidated: &[(u32, u32)],
    pending: &[DiskRegion],
    unaligned: &[u32],
) -> Merged {
    let base = key.module_load_base;
    let in_exec = |rva: u32, len: u16, extra: &[(u32, u16)], verified: bool| {
        verified || all_spans_in_ranges(exec_ranges, base, rva, len, extra)
    };
    let old = existing.and_then(|b| read_old(b, key, invalidated).map(|o| (b, o)));
    let img = key.pe_size_of_image;
    let mut all_unaligned = merge_sorted(
        old.as_ref().map_or(&[][..], |(_, (_, u))| u),
        unaligned.iter().copied().filter(|&r| r < img),
    );
    all_unaligned.dedup();
    all_unaligned.truncate(MAX_UNALIGNED_PER_MODULE);
    let old_bytes: usize = old
        .as_ref()
        .map_or(0, |(_, (s, _))| s.iter().map(|sp| sp.end - sp.start).sum());
    let new_bytes: usize = pending.iter().map(DiskRegion::serialized_size).sum();
    let tail = trailer_size(0, all_unaligned.len());
    let cap = (HEADER_BYTES + old_bytes + new_bytes + tail).min(MAX_MODULE_CACHE_BYTES);
    let mut out = Vec::with_capacity(cap);
    out.resize(HEADER_BYTES, 0);
    let mut rvas =
        Vec::with_capacity(old.as_ref().map_or(0, |(_, (s, _))| s.len()) + pending.len());
    let fits = |out: &Vec<u8>, n: usize, sz: usize| {
        n < MAX_REGIONS_PER_MODULE && out.len() + sz + tail <= MAX_MODULE_CACHE_BYTES
    };
    if let Some((b, (spans, _))) = &old {
        for sp in spans {
            if !in_exec(sp.rva, sp.len, sp.extra(), sp.verified)
                || pending.binary_search_by_key(&sp.rva, |r| r.rip_rva).is_ok()
                || !fits(&out, rvas.len(), sp.end - sp.start)
            {
                continue;
            }
            out.extend_from_slice(&b[sp.start..sp.end]);
            rvas.push(sp.rva);
        }
    }
    for r in pending {
        if !in_exec(
            r.rip_rva,
            r.guest_len,
            r.extra_spans_slice(),
            r.verify.is_some(),
        ) || !fits(&out, rvas.len(), r.serialized_size())
        {
            continue;
        }
        encode_record(&mut out, r);
        rvas.push(r.rip_rva);
    }
    // No region and no unaligned RVA: an empty segment that `decode` rejects
    // as a clean miss, so stale records of an older file cannot resurrect.
    encode_trailer(&mut out, &[], &all_unaligned);
    finish_header(&mut out, key, rvas.len());
    rvas.sort_unstable();
    rvas.dedup();
    Merged {
        payload_bytes: out.len() - HEADER_BYTES,
        blob: out,
        rvas,
        unaligned: all_unaligned,
    }
}

/// [`merge_encode`] over a pre-encoded [`PendingBatch`] (straight `memcpy` of
/// already-encoded bytes, zero per-region re-encoding).
pub(crate) fn merge_encode_packed(
    key: &CacheKey,
    existing: Option<&[u8]>,
    exec_ranges: &[AddrRange],
    invalidated: &[(u32, u32)],
    pending: &PendingBatch,
    unaligned: &[u32],
) -> Merged {
    let base = key.module_load_base;
    let in_exec = |rva: u32, len: u16, extra: &[(u32, u16)], verified: bool| {
        verified || all_spans_in_ranges(exec_ranges, base, rva, len, extra)
    };
    let old = existing.and_then(|b| read_old(b, key, invalidated).map(|o| (b, o)));
    let img = key.pe_size_of_image;
    let mut all_unaligned = merge_sorted(
        old.as_ref().map_or(&[][..], |(_, (_, u))| u),
        unaligned.iter().copied().filter(|&r| r < img),
    );
    all_unaligned.dedup();
    all_unaligned.truncate(MAX_UNALIGNED_PER_MODULE);
    let old_bytes: usize = old
        .as_ref()
        .map_or(0, |(_, (s, _))| s.iter().map(|sp| sp.end - sp.start).sum());
    let new_bytes: usize = pending.entries.iter().map(|(_, m)| m.len as usize).sum();
    let tail = trailer_size(0, all_unaligned.len());
    let cap = (HEADER_BYTES + old_bytes + new_bytes + tail).min(MAX_MODULE_CACHE_BYTES);
    let mut out = Vec::with_capacity(cap);
    out.resize(HEADER_BYTES, 0);
    let mut rvas =
        Vec::with_capacity(old.as_ref().map_or(0, |(_, (s, _))| s.len()) + pending.entries.len());
    let fits = |out: &Vec<u8>, n: usize, sz: usize| {
        n < MAX_REGIONS_PER_MODULE && out.len() + sz + tail <= MAX_MODULE_CACHE_BYTES
    };
    if let Some((b, (spans, _))) = &old {
        for sp in spans {
            if !in_exec(sp.rva, sp.len, sp.extra(), sp.verified)
                || pending
                    .entries
                    .binary_search_by_key(&sp.rva, |&(rva, _)| rva)
                    .is_ok()
                || !fits(&out, rvas.len(), sp.end - sp.start)
            {
                continue;
            }
            out.extend_from_slice(&b[sp.start..sp.end]);
            rvas.push(sp.rva);
        }
    }
    for &(rva, ref meta) in &pending.entries {
        if !in_exec(
            rva,
            meta.guest_len,
            meta.extra_spans_slice(),
            meta.is_verified(),
        ) || !fits(&out, rvas.len(), meta.len as usize)
        {
            continue;
        }
        out.extend_from_slice(pending.bytes(meta));
        rvas.push(rva);
    }
    encode_trailer(&mut out, &[], &all_unaligned);
    finish_header(&mut out, key, rvas.len());
    rvas.sort_unstable();
    rvas.dedup();
    Merged {
        payload_bytes: out.len() - HEADER_BYTES,
        blob: out,
        rvas,
        unaligned: all_unaligned,
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn span_in_ranges(ranges: &[AddrRange], start: u64, len: u64) -> bool {
    if len == 0 || ranges.is_empty() {
        return false;
    }
    let idx = ranges.partition_point(|r| r.start <= start);
    let Some(r) = idx.checked_sub(1).and_then(|i| ranges.get(i)) else {
        return false;
    };
    r.contains_span(start, len)
}

/// Sort, clip to the image and coalesce RVA ranges (tombstones to write).
pub fn normalize_ranges(ranges: &[(u32, u32)], img_size: u32) -> Vec<(u32, u32)> {
    let mut v: Vec<(u32, u32)> = ranges
        .iter()
        .map(|&(lo, hi)| (lo, hi.min(img_size)))
        .filter(|&(lo, hi)| lo < hi)
        .collect();
    v.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(v.len());
    for (lo, hi) in v {
        match out.last_mut() {
            Some(l) if lo <= l.1 => l.1 = l.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// One segment to append to a module's file at a mid-run checkpoint:
/// `pending` (those still in `exec_ranges`), tombstones for `invalidated`
/// (they drop the overlapping records of every earlier segment) and the new
/// `unaligned` RVAs. O(new data) instead of re-reading, re-hashing and
/// rewriting the whole file. Returns the segment and its region count,
/// `None` when nothing is left to write (or a limit is hit).
pub fn encode_segment(
    key: &CacheKey,
    exec_ranges: &[AddrRange],
    pending: &[DiskRegion],
    invalidated: &[(u32, u32)],
    unaligned: &[u32],
) -> Option<(Vec<u8>, usize)> {
    let base = key.module_load_base;
    let img = key.pe_size_of_image;
    let keep: Vec<&DiskRegion> = pending
        .iter()
        .filter(|r| {
            r.verify.is_some()
                || all_spans_in_ranges(
                    exec_ranges,
                    base,
                    r.rip_rva,
                    r.guest_len,
                    r.extra_spans_slice(),
                )
        })
        .collect();
    let tombs = normalize_ranges(invalidated, img);
    let mut un: Vec<u32> = unaligned.iter().copied().filter(|&r| r < img).collect();
    un.sort_unstable();
    un.dedup();
    encode_one(key, &keep, &tombs, &un).map(|b| (b, keep.len()))
}

/// [`encode_segment`] over a pre-encoded [`PendingBatch`] (zero per-region
/// re-encoding).
pub(crate) fn encode_segment_packed(
    key: &CacheKey,
    exec_ranges: &[AddrRange],
    pending: &PendingBatch,
    invalidated: &[(u32, u32)],
    unaligned: &[u32],
) -> Option<(Vec<u8>, usize)> {
    let base = key.module_load_base;
    let img = key.pe_size_of_image;
    let tombs = normalize_ranges(invalidated, img);
    let mut un: Vec<u32> = unaligned.iter().copied().filter(|&r| r < img).collect();
    un.sort_unstable();
    un.dedup();
    let mut keep_count = 0usize;
    let mut payload_len = trailer_size(tombs.len(), un.len());
    for &(rva, ref meta) in &pending.entries {
        if meta.is_verified()
            || all_spans_in_ranges(
                exec_ranges,
                base,
                rva,
                meta.guest_len,
                meta.extra_spans_slice(),
            )
        {
            keep_count += 1;
            payload_len = payload_len.checked_add(meta.len as usize)?;
        }
    }
    if (keep_count == 0 && tombs.is_empty() && un.is_empty())
        || keep_count > MAX_REGIONS_PER_MODULE
        || tombs.len() > MAX_TOMBSTONES_PER_SEGMENT
        || un.len() > MAX_UNALIGNED_PER_MODULE
    {
        return None;
    }
    let total = HEADER_BYTES.checked_add(payload_len)?;
    if total > MAX_MODULE_CACHE_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    out.resize(HEADER_BYTES, 0);
    for &(rva, ref meta) in &pending.entries {
        if meta.is_verified()
            || all_spans_in_ranges(
                exec_ranges,
                base,
                rva,
                meta.guest_len,
                meta.extra_spans_slice(),
            )
        {
            out.extend_from_slice(pending.bytes(meta));
        }
    }
    encode_trailer(&mut out, &tombs, &un);
    debug_assert_eq!(out.len(), total);
    finish_header(&mut out, key, keep_count);
    Some((out, keep_count))
}

/// What [`decode_with_layout`] found besides the regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Valid segments.
    pub segments: u32,
    /// The file's length when every byte belongs to a valid segment (a new
    /// segment may go right after it); `None` after a cut-short append.
    pub appendable_len: Option<usize>,
}

/// A decoded `.armorcache` file ([`decode_module`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded {
    /// Live records (tombstoned and superseded ones dropped).
    pub regions: Vec<DiskRegion>,
    pub layout: Layout,
    /// Sorted unaligned RVAs of every segment.
    pub unaligned: Vec<u32>,
    /// `[lo, hi)` RVA spans of well-formed records that left the module's
    /// current `exec_ranges` (a page made writable before this load):
    /// skipped, for the next write to drop.
    pub outside: Vec<(u32, u32)>,
}

/// Strictly validate and decode a `.armorcache` image against `expected` and
/// the module's current immutable `exec_ranges`. Any mismatch, truncation, or
/// corruption returns `None` with zero panics.
pub fn decode(
    bytes: &[u8],
    expected: &CacheKey,
    exec_ranges: &[AddrRange],
) -> Option<Vec<DiskRegion>> {
    decode_module(bytes, expected, exec_ranges, exec_ranges).map(|d| d.regions)
}

/// [`decode`], plus the file's segment layout.
pub fn decode_with_layout(
    bytes: &[u8],
    expected: &CacheKey,
    exec_ranges: &[AddrRange],
) -> Option<(Vec<DiskRegion>, Layout)> {
    decode_module(bytes, expected, exec_ranges, exec_ranges).map(|d| (d.regions, d.layout))
}

/// [`decode`], plus the layout and the unaligned RVAs. The first segment must
/// be valid; a later one that is not (an append cut short) ends the file.
/// Tombstones drop earlier segments' records; a later record replaces an
/// earlier one at the same RVA. A well-formed record outside `exec_ranges`
/// is skipped ([`Decoded::outside`]), not a reason to drop the file: pages
/// leave `exec_ranges` whole while a process runs (a protect, an SMC write,
/// `mark_single`) but tombstones cover only the bytes hit, so a file can
/// hold records on such a page, and the next process may see the page go
/// writable before its first miss in the module. Before 2026-12-12 that
/// launch loaded nothing (`disk_loaded=0`) and replaced the file. A verified
/// record (`FLAG_VERIFIED`) must lie in `code_ranges` (the module's
/// executable sections) instead. `None` when nothing (no region, no
/// unaligned RVA) is left.
pub fn decode_module(
    bytes: &[u8],
    expected: &CacheKey,
    exec_ranges: &[AddrRange],
    code_ranges: &[AddrRange],
) -> Option<Decoded> {
    let (segs, valid_len) = segments(bytes, expected)?;
    let total: usize = segs.iter().map(|s| s.0).sum();
    let mut regions = Vec::with_capacity(total.min(4096));
    let mut seg_ends = Vec::with_capacity(segs.len());
    let mut tombs: Vec<(u32, u32, u32)> = Vec::new();
    let mut unaligned = Vec::new();
    let mut outside = Vec::new();
    for (i, &seg) in segs.iter().enumerate() {
        let rec_end = decode_segment(
            bytes,
            seg,
            expected,
            [exec_ranges, code_ranges],
            &mut regions,
            &mut outside,
        )?;
        let t = parse_trailer(bytes, rec_end, seg.2, expected.pe_size_of_image)?;
        seg_ends.push(regions.len());
        tombs.extend(t.tombs.into_iter().map(|(lo, hi)| (lo, hi, i as u32)));
        unaligned.extend(t.unaligned);
    }
    if !tombs.is_empty() {
        let idx = TombIndex::new(&tombs);
        let (mut k, mut seg) = (0usize, 0usize);
        regions.retain(|r| {
            while seg_ends[seg] <= k {
                seg += 1;
            }
            k += 1;
            !idx.kills_spans(r.rip_rva, r.guest_len, r.extra_spans_slice(), seg as u32)
        });
    }
    if segs.len() > 1 {
        latest_per_rva(&mut regions, |r| r.rip_rva);
    }
    unaligned.sort_unstable();
    unaligned.dedup();
    unaligned.truncate(MAX_UNALIGNED_PER_MODULE);
    if regions.is_empty() && unaligned.is_empty() {
        return None;
    }
    Some(Decoded {
        regions,
        layout: Layout {
            segments: segs.len() as u32,
            appendable_len: (valid_len == bytes.len()).then_some(valid_len),
        },
        unaligned,
        outside,
    })
}

/// Decode one segment's records into `regions` (those outside the ranges
/// they must lie in only as spans into `outside`); returns where they end
/// (the trailer starts). `[exec_ranges, code_ranges]`: a record must lie in
/// the first, a verified one in the second.
fn decode_segment(
    bytes: &[u8],
    (region_count, start, end): Segment,
    expected: &CacheKey,
    [exec_ranges, code_ranges]: [&[AddrRange]; 2],
    regions: &mut Vec<DiskRegion>,
    outside: &mut Vec<(u32, u32)>,
) -> Option<usize> {
    let mut c = Cursor {
        buf: &bytes[..end],
        pos: start,
    };
    let base = expected.module_load_base;
    for _ in 0..region_count {
        let r = decode_record(&mut c, base, expected.pe_size_of_image)?;
        let ranges = if r.verify.is_some() {
            code_ranges
        } else {
            exec_ranges
        };
        // Well-formed, but its code may have changed: never load it.
        if !all_spans_in_ranges(ranges, base, r.rip_rva, r.guest_len, r.extra_spans_slice()) {
            outside.push((r.rip_rva, r.rip_rva + r.guest_len as u32));
            for &(srva, slen) in r.extra_spans_slice() {
                outside.push((srva, srva + u32::from(slen)));
            }
            continue;
        }
        regions.push(r);
    }
    Some(c.pos)
}

/// Compact validated record span inside a [`CacheBuf`], built with zero heap
/// `Vec` allocations per record (`index_module`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RecordSpan {
    pub rip_rva: u32,
    pub guest_len: u16,
    pub flags: u8,
    pub flags2: u8,
    pub extra_spans_len: u8,
    pub extra_spans: [(u32, u16); MAX_EXTRA_SPANS],
    pub start: u32,
    pub end: u32,
}

impl RecordSpan {
    #[inline]
    pub fn extra_spans_slice(&self) -> &[(u32, u16)] {
        &self.extra_spans[..self.extra_spans_len as usize]
    }
    #[inline]
    pub fn is_verified(&self) -> bool {
        (self.flags & FLAG_VERIFIED) != 0
    }
    #[inline]
    pub fn is_split(&self) -> bool {
        (self.flags & FLAG_SPLIT) != 0
    }
    #[inline]
    pub fn used_ro_hint(&self) -> bool {
        (self.flags & FLAG_USED_RO_HINT) != 0
    }
    #[inline]
    pub fn used_ext_flags(&self) -> bool {
        (self.flags2 & FLAG2_USED_EXT_FLAGS) != 0
    }
    #[inline]
    pub fn byte_len(&self) -> usize {
        (self.end - self.start) as usize
    }
}

/// Per-record metadata returned alongside a zero-copy decoded [`Compiled`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RecordFlags {
    pub used_ro_hint: bool,
    pub compiled_loop: bool,
    pub used_ext_flags: bool,
    pub uses_fp: Option<bool>,
}

/// Result of zero-copy [`index_module`] over an owned or `mmap`-backed [`CacheBuf`].
#[derive(Debug)]
pub(crate) struct IndexedModule {
    pub buf: CacheBuf,
    pub exec_spans: Vec<RecordSpan>,
    pub verified_spans: Vec<RecordSpan>,
    pub layout: Layout,
    pub unaligned: Vec<u32>,
    pub outside: Vec<(u32, u32)>,
}

/// Parsed and validated fixed 30-byte record header.
struct RecordHeader {
    rec_start: usize,
    rip_rva: u32,
    guest_len: u16,
    guest_insts: u16,
    flags: u8,
    entry_flags_live: u8,
    exits_len: usize,
    ic_sites_len: usize,
    pcs_len: usize,
    faults_len: usize,
    code_len: usize,
    hot_len: u32,
    relocs_len: usize,
    extra_spans_len: usize,
    flags2: u8,
}

/// Parse and strictly validate the fixed 30-byte `.armorcache` record header.
/// Single source of truth shared by `validate_record_span`, `decode_record_into`,
/// and `decode_record`.
#[inline]
fn parse_record_header(c: &mut Cursor<'_>, base: u64, img_size: u32) -> Option<RecordHeader> {
    let rec_start = c.pos;
    let rip_rva = c.u32()?;
    let guest_len = c.u16()?;
    let guest_insts = c.u16()?;
    let flags = c.u8()?;
    let entry_flags_live = c.u8()?;
    let exits_len = c.u16()? as usize;
    let ic_sites_len = c.u16()? as usize;
    let pcs_len = c.u16()? as usize;
    let faults_len = c.u16()? as usize;
    let code_len = c.u32()? as usize;
    let hot_len = c.u32()?;
    let relocs_len = c.u16()? as usize;
    let extra_spans_len = c.u8()? as usize;
    let flags2 = c.u8()?;

    #[allow(clippy::bad_bit_mask)]
    let unknown_flags = (flags & !FLAGS_KNOWN) != 0;
    let verified = (flags & FLAG_VERIFIED) != 0;
    if guest_len == 0
        || guest_len as u64 > MAX_GUEST
        || guest_insts == 0
        || unknown_flags
        || (entry_flags_live & !0x3f) != 0
        || extra_spans_len > MAX_EXTRA_SPANS
        || (flags2 & !FLAGS2_KNOWN) != 0
        || (verified && (extra_spans_len != 0 || (flags2 & FLAG2_USED_EXT_FLAGS) != 0))
        || rip_rva.checked_add(guest_len as u32)? > img_size
        || code_len < 4
        || !code_len.is_multiple_of(4)
        || code_len > MAX_REGION_CODE_BYTES
        || exits_len > MAX_EXITS_PER_REGION
        || ic_sites_len > MAX_IC_SITES_PER_REGION
        || pcs_len == 0
        || pcs_len > MAX_PCS_PER_REGION
        || faults_len > MAX_FAULTS_PER_REGION
        || !hot_len.is_multiple_of(4)
        || hot_len as usize >= code_len
        || relocs_len > MAX_RELOCS_PER_REGION
        || (hot_len == 0 && relocs_len != 0)
        || (verified && flags & FLAG_USED_RO_HINT != 0)
    {
        return None;
    }
    base.checked_add(u64::from(img_size))?;
    Some(RecordHeader {
        rec_start,
        rip_rva,
        guest_len,
        guest_insts,
        flags,
        entry_flags_live,
        exits_len,
        ic_sites_len,
        pcs_len,
        faults_len,
        code_len,
        hot_len,
        relocs_len,
        extra_spans_len,
        flags2,
    })
}

/// Zero-overhead monomorphized sink for [`walk_record_body`].
trait RecordSink {
    fn take_code(&mut self, bytes: &[u8]);
    fn reserve_exits(&mut self, n: usize);
    fn push_exit(&mut self, exit: ExitSite);
    fn reserve_ic_sites(&mut self, n: usize);
    fn push_ic_site(&mut self, site: IcSite);
    fn reserve_pcs(&mut self, n: usize);
    fn push_pc(&mut self, host_off: u32, guest_rva: u32);
    fn reserve_faults(&mut self, n: usize);
    fn push_fault(&mut self, at: u32, stub: u32);
    fn reserve_relocs(&mut self, n: usize);
    fn push_reloc(&mut self, at: u32);
    fn take_verify(&mut self, hints: u64, bytes: &[u8]);
}

/// Single monomorphized record-body walker enforcing every alignment, bounds,
/// monotonicity, and span-disjointness invariant once for validation, scratch
/// decode into [`Compiled`], and owned decode into [`DiskRegion`].
#[inline]
fn walk_record_body<S: RecordSink>(
    c: &mut Cursor<'_>,
    hdr: &RecordHeader,
    img_size: u32,
    sink: &mut S,
) -> Option<[(u32, u16); MAX_EXTRA_SPANS]> {
    sink.take_code(c.take(hdr.code_len)?);
    let code_u32 = hdr.code_len as u32;

    sink.reserve_exits(hdr.exits_len);
    for _ in 0..hdr.exits_len {
        let offset = c.u32()?;
        let target = c.u64()?;
        if !offset.is_multiple_of(4) || offset.checked_add(4)? > code_u32 {
            return None;
        }
        sink.push_exit(ExitSite { offset, target });
    }

    sink.reserve_ic_sites(hdr.ic_sites_len);
    for _ in 0..hdr.ic_sites_len {
        let literal_offset = c.u32()?;
        let branch_offset = c.u32()?;
        let slow_offset = c.u32()?;
        let kind = match c.u8()? {
            0 => IcKind::Jump,
            1 => IcKind::Call,
            _ => return None,
        };
        if !literal_offset.is_multiple_of(8)
            || literal_offset.checked_add(8)? > code_u32
            || !branch_offset.is_multiple_of(4)
            || branch_offset.checked_add(4)? > code_u32
            || !slow_offset.is_multiple_of(4)
            || slow_offset.checked_add(8)? > code_u32
        {
            return None;
        }
        sink.push_ic_site(IcSite {
            literal_offset,
            branch_offset,
            slow_offset,
            kind,
        });
    }

    // Peek `extra_spans` (after pcs/faults/relocs) so `pcs` validates every span in one pass.
    let mut extra_spans = [(0u32, 0u16); MAX_EXTRA_SPANS];
    if hdr.extra_spans_len > 0 {
        let extra_off = c
            .pos
            .checked_add(hdr.pcs_len * 8)?
            .checked_add(hdr.faults_len * 8)?
            .checked_add(hdr.relocs_len * 4)?;
        let mut ec = Cursor {
            buf: c.buf,
            pos: extra_off,
        };
        for slot in &mut extra_spans[..hdr.extra_spans_len] {
            *slot = (ec.u32()?, ec.u16()?);
        }
        if !spans_disjoint_and_valid(
            hdr.rip_rva,
            hdr.guest_len,
            &extra_spans[..hdr.extra_spans_len],
            img_size,
        ) {
            return None;
        }
    }
    let extra_sl = &extra_spans[..hdr.extra_spans_len];

    sink.reserve_pcs(hdr.pcs_len);
    let mut prev_off = 0u32;
    for i in 0..hdr.pcs_len {
        let host_off = c.u32()?;
        let guest_rva = c.u32()?;
        if (i > 0 && host_off < prev_off)
            || !host_off.is_multiple_of(4)
            || host_off > code_u32
            || !rva_in_spans(guest_rva, hdr.rip_rva, hdr.guest_len, extra_sl)
        {
            return None;
        }
        prev_off = host_off;
        sink.push_pc(host_off, guest_rva);
    }

    sink.reserve_faults(hdr.faults_len);
    let mut prev_fault = 0u32;
    for i in 0..hdr.faults_len {
        let at = c.u32()?;
        let stub = c.u32()?;
        if (i > 0 && at <= prev_fault)
            || !at.is_multiple_of(4)
            || at.checked_add(4)? > code_u32
            || !stub.is_multiple_of(4)
            || stub.checked_add(4)? > code_u32
        {
            return None;
        }
        prev_fault = at;
        sink.push_fault(at, stub);
    }

    sink.reserve_relocs(hdr.relocs_len);
    let mut prev_reloc = 0u32;
    for i in 0..hdr.relocs_len {
        let at = c.u32()?;
        if (i > 0 && at <= prev_reloc) || !at.is_multiple_of(4) || at.checked_add(4)? > code_u32 {
            return None;
        }
        prev_reloc = at;
        sink.push_reloc(at);
    }

    c.take(hdr.extra_spans_len * 6)?;
    if (hdr.flags & FLAG_VERIFIED) != 0 {
        let hints = c.u64()?;
        let bytes = c.take(hdr.guest_len as usize)?;
        sink.take_verify(hints, bytes);
    }
    Some(extra_spans)
}

struct ValidateOnly;

impl RecordSink for ValidateOnly {
    #[inline(always)]
    fn take_code(&mut self, _bytes: &[u8]) {}
    #[inline(always)]
    fn reserve_exits(&mut self, _n: usize) {}
    #[inline(always)]
    fn push_exit(&mut self, _exit: ExitSite) {}
    #[inline(always)]
    fn reserve_ic_sites(&mut self, _n: usize) {}
    #[inline(always)]
    fn push_ic_site(&mut self, _site: IcSite) {}
    #[inline(always)]
    fn reserve_pcs(&mut self, _n: usize) {}
    #[inline(always)]
    fn push_pc(&mut self, _host_off: u32, _guest_rva: u32) {}
    #[inline(always)]
    fn reserve_faults(&mut self, _n: usize) {}
    #[inline(always)]
    fn push_fault(&mut self, _at: u32, _stub: u32) {}
    #[inline(always)]
    fn reserve_relocs(&mut self, _n: usize) {}
    #[inline(always)]
    fn push_reloc(&mut self, _at: u32) {}
    #[inline(always)]
    fn take_verify(&mut self, _hints: u64, _bytes: &[u8]) {}
}

struct IntoCompiled<'a> {
    base: u64,
    scratch: &'a mut DecodeScratch,
}

impl RecordSink for IntoCompiled<'_> {
    #[inline(always)]
    fn take_code(&mut self, bytes: &[u8]) {
        self.scratch.code.extend_from_slice(bytes);
    }
    #[inline(always)]
    fn reserve_exits(&mut self, n: usize) {
        self.scratch.exits.reserve(n);
    }
    #[inline(always)]
    fn push_exit(&mut self, exit: ExitSite) {
        self.scratch.exits.push(exit);
    }
    #[inline(always)]
    fn reserve_ic_sites(&mut self, n: usize) {
        self.scratch.ic_sites.reserve(n);
    }
    #[inline(always)]
    fn push_ic_site(&mut self, site: IcSite) {
        self.scratch.ic_sites.push(site);
    }
    #[inline(always)]
    fn reserve_pcs(&mut self, n: usize) {
        self.scratch.pcs.reserve(n);
    }
    #[inline(always)]
    fn push_pc(&mut self, host_off: u32, guest_rva: u32) {
        self.scratch
            .pcs
            .push((host_off, self.base + u64::from(guest_rva)));
    }
    #[inline(always)]
    fn reserve_faults(&mut self, n: usize) {
        self.scratch.faults.reserve(n);
    }
    #[inline(always)]
    fn push_fault(&mut self, at: u32, stub: u32) {
        self.scratch.faults.push((at, stub));
    }
    #[inline(always)]
    fn reserve_relocs(&mut self, n: usize) {
        self.scratch.relocs.reserve(n);
    }
    #[inline(always)]
    fn push_reloc(&mut self, at: u32) {
        self.scratch.relocs.push(at);
    }
    #[inline(always)]
    fn take_verify(&mut self, _hints: u64, _bytes: &[u8]) {}
}

#[derive(Default)]
struct IntoDiskRegion {
    code: Vec<u8>,
    exits: Vec<ExitSite>,
    ic_sites: Vec<IcSite>,
    pcs: Vec<(u32, u32)>,
    faults: Vec<(u32, u32)>,
    relocs: Vec<u32>,
    verify: Option<Verify>,
}

impl RecordSink for IntoDiskRegion {
    #[inline(always)]
    fn take_code(&mut self, bytes: &[u8]) {
        self.code = bytes.to_vec();
    }
    #[inline(always)]
    fn reserve_exits(&mut self, n: usize) {
        self.exits.reserve(n);
    }
    #[inline(always)]
    fn push_exit(&mut self, exit: ExitSite) {
        self.exits.push(exit);
    }
    #[inline(always)]
    fn reserve_ic_sites(&mut self, n: usize) {
        self.ic_sites.reserve(n);
    }
    #[inline(always)]
    fn push_ic_site(&mut self, site: IcSite) {
        self.ic_sites.push(site);
    }
    #[inline(always)]
    fn reserve_pcs(&mut self, n: usize) {
        self.pcs.reserve(n);
    }
    #[inline(always)]
    fn push_pc(&mut self, host_off: u32, guest_rva: u32) {
        self.pcs.push((host_off, guest_rva));
    }
    #[inline(always)]
    fn reserve_faults(&mut self, n: usize) {
        self.faults.reserve(n);
    }
    #[inline(always)]
    fn push_fault(&mut self, at: u32, stub: u32) {
        self.faults.push((at, stub));
    }
    #[inline(always)]
    fn reserve_relocs(&mut self, n: usize) {
        self.relocs.reserve(n);
    }
    #[inline(always)]
    fn push_reloc(&mut self, at: u32) {
        self.relocs.push(at);
    }
    #[inline(always)]
    fn take_verify(&mut self, hints: u64, bytes: &[u8]) {
        self.verify = Some(Verify {
            hints,
            bytes: bytes.to_vec(),
        });
    }
}

/// Cursor-only strict validation of one record starting at `c.pos`, returning
/// its compact [`RecordSpan`] with ZERO heap allocations. Enforces every
/// alignment, bounds, monotonicity, and disjointness check of `decode_record`.
fn validate_record_span(c: &mut Cursor<'_>, base: u64, img_size: u32) -> Option<RecordSpan> {
    let hdr = parse_record_header(c, base, img_size)?;
    let extra_spans = walk_record_body(c, &hdr, img_size, &mut ValidateOnly)?;
    let start = u32::try_from(hdr.rec_start).ok()?;
    let end = u32::try_from(c.pos).ok()?;
    Some(RecordSpan {
        rip_rva: hdr.rip_rva,
        guest_len: hdr.guest_len,
        flags: hdr.flags,
        flags2: hdr.flags2,
        extra_spans_len: hdr.extra_spans_len as u8,
        extra_spans,
        start,
        end,
    })
}

/// Zero-copy check of every direct exit target in a validated record (`buf[start..end]`)
/// without allocating (used for `FLAG2_USED_EXT_FLAGS` verification on warm load).
pub(crate) fn record_all_exits_ok(rec_bytes: &[u8], mut pred: impl FnMut(u64) -> bool) -> bool {
    let mut c = Cursor {
        buf: rec_bytes,
        pos: 0,
    };
    let Some(_) = c.take(10) else {
        return false;
    };
    let Some(exits_len) = c.u16().map(usize::from) else {
        return false;
    };
    let Some(_) = c.take(6) else {
        return false;
    };
    let Some(code_len) = c.u32().map(|v| v as usize) else {
        return false;
    };
    let Some(_) = c.take(8) else {
        return false;
    };
    if c.take(code_len).is_none() {
        return false;
    }
    for _ in 0..exits_len {
        let Some(_) = c.u32() else {
            return false;
        };
        let Some(target) = c.u64() else {
            return false;
        };
        if !pred(target) {
            return false;
        }
    }
    true
}

/// Zero-copy validation & indexing of a `.armorcache` [`CacheBuf`] (no per-record
/// heap allocations and no re-encoding of verified records).
pub(crate) fn index_module(
    buf: CacheBuf,
    expected: &CacheKey,
    exec_ranges: &[AddrRange],
    code_ranges: &[AddrRange],
) -> Option<IndexedModule> {
    let bytes: &[u8] = &buf;
    let (segs, valid_len) = segments(bytes, expected)?;
    let total: usize = segs.iter().map(|s| s.0).sum();
    let mut spans: Vec<RecordSpan> = Vec::with_capacity(total.min(4096));
    let mut seg_ends = Vec::with_capacity(segs.len());
    let mut tombs: Vec<(u32, u32, u32)> = Vec::new();
    let mut unaligned = Vec::new();
    let mut outside = Vec::new();
    let base = expected.module_load_base;
    let img = expected.pe_size_of_image;
    for (i, &(count, start, end)) in segs.iter().enumerate() {
        let mut c = Cursor {
            buf: &bytes[..end],
            pos: start,
        };
        for _ in 0..count {
            let sp = validate_record_span(&mut c, base, img)?;
            let ranges = if sp.is_verified() {
                code_ranges
            } else {
                exec_ranges
            };
            if !all_spans_in_ranges(
                ranges,
                base,
                sp.rip_rva,
                sp.guest_len,
                sp.extra_spans_slice(),
            ) {
                outside.push((sp.rip_rva, sp.rip_rva + u32::from(sp.guest_len)));
                for &(srva, slen) in sp.extra_spans_slice() {
                    outside.push((srva, srva + u32::from(slen)));
                }
                continue;
            }
            spans.push(sp);
        }
        let t = parse_trailer(bytes, c.pos, end, img)?;
        seg_ends.push(spans.len());
        tombs.extend(t.tombs.into_iter().map(|(lo, hi)| (lo, hi, i as u32)));
        unaligned.extend(t.unaligned);
    }
    if !tombs.is_empty() {
        let idx = TombIndex::new(&tombs);
        let (mut k, mut seg) = (0usize, 0usize);
        spans.retain(|sp| {
            while seg_ends[seg] <= k {
                seg += 1;
            }
            k += 1;
            !idx.kills_spans(sp.rip_rva, sp.guest_len, sp.extra_spans_slice(), seg as u32)
        });
    }
    if segs.len() > 1 {
        latest_per_rva(&mut spans, |sp| sp.rip_rva);
    }
    unaligned.sort_unstable();
    unaligned.dedup();
    unaligned.truncate(MAX_UNALIGNED_PER_MODULE);
    if spans.is_empty() && unaligned.is_empty() {
        return None;
    }
    let mut exec_spans = Vec::new();
    let mut verified_spans = Vec::new();
    for sp in spans {
        if sp.is_verified() {
            verified_spans.push(sp);
        } else {
            exec_spans.push(sp);
        }
    }
    let layout = Layout {
        segments: segs.len() as u32,
        appendable_len: (valid_len == bytes.len()).then_some(valid_len),
    };
    Some(IndexedModule {
        buf,
        exec_spans,
        verified_spans,
        layout,
        unaligned,
        outside,
    })
}

/// Reusable decode buffers avoiding per-record heap allocations when decoding
/// `.armorcache` records in `publish_cached_batch` and verified hits.
#[derive(Debug, Default)]
pub(crate) struct DecodeScratch {
    pub code: Vec<u8>,
    pub exits: Vec<ExitSite>,
    pub ic_sites: Vec<IcSite>,
    pub pcs: Vec<(u32, u64)>,
    pub faults: Vec<(u32, u32)>,
    pub relocs: Vec<u32>,
}

impl DecodeScratch {
    #[inline]
    pub fn clear(&mut self) {
        self.code.clear();
        self.exits.clear();
        self.ic_sites.clear();
        self.pcs.clear();
        self.faults.clear();
        self.relocs.clear();
    }

    /// Return the 6 heap buffers of a consumed [`Compiled`] back into this
    /// scratch for reuse on the next record, capping oversized code buffers.
    #[inline]
    pub fn reclaim(&mut self, mut c: Compiled) {
        c.code.clear();
        c.exits.clear();
        c.ic_sites.clear();
        c.pcs.clear();
        c.faults.clear();
        c.relocs.clear();
        if c.code.capacity() <= 8 << 10 {
            self.code = c.code;
        }
        if c.exits.capacity() <= MAX_EXITS_PER_REGION {
            self.exits = c.exits;
        }
        if c.ic_sites.capacity() <= MAX_IC_SITES_PER_REGION {
            self.ic_sites = c.ic_sites;
        }
        if c.pcs.capacity() <= MAX_PCS_PER_REGION {
            self.pcs = c.pcs;
        }
        if c.faults.capacity() <= MAX_FAULTS_PER_REGION {
            self.faults = c.faults;
        }
        if c.relocs.capacity() <= MAX_RELOCS_PER_REGION {
            self.relocs = c.relocs;
        }
    }
}

/// Zero-alloc O(1) header + `extra_spans` parse of a pre-validated record at
/// `backing[off..]` (for demand-paged [`LazyExec`] cluster filtering).
pub(crate) fn record_span_at(backing: &[u8], off: u32) -> Option<RecordSpan> {
    let start = off as usize;
    let hdr = backing.get(start..start.checked_add(RECORD_HEADER)?)?;
    let rip_rva = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let guest_len = u16::from_le_bytes([hdr[4], hdr[5]]);
    let flags = hdr[8];
    let exits_len = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
    let ic_sites_len = u16::from_le_bytes([hdr[12], hdr[13]]) as usize;
    let pcs_len = u16::from_le_bytes([hdr[14], hdr[15]]) as usize;
    let faults_len = u16::from_le_bytes([hdr[16], hdr[17]]) as usize;
    let code_len = u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]) as usize;
    let relocs_len = u16::from_le_bytes([hdr[26], hdr[27]]) as usize;
    let extra_spans_len = hdr[28] as usize;
    let flags2 = hdr[29];
    if extra_spans_len > MAX_EXTRA_SPANS {
        return None;
    }
    let extra_off = start
        .checked_add(RECORD_HEADER)?
        .checked_add(code_len)?
        .checked_add(exits_len * 12)?
        .checked_add(ic_sites_len * 13)?
        .checked_add(pcs_len * 8)?
        .checked_add(faults_len * 8)?
        .checked_add(relocs_len * 4)?;
    let mut extra_spans = [(0u32, 0u16); MAX_EXTRA_SPANS];
    let mut ec = Cursor {
        buf: backing,
        pos: extra_off,
    };
    for slot in &mut extra_spans[..extra_spans_len] {
        *slot = (ec.u32()?, ec.u16()?);
    }
    let verify_len = if flags & FLAG_VERIFIED != 0 {
        8usize.checked_add(guest_len as usize)?
    } else {
        0
    };
    let end = ec.pos.checked_add(verify_len)?;
    if end > backing.len() {
        return None;
    }
    Some(RecordSpan {
        rip_rva,
        guest_len,
        flags,
        flags2,
        extra_spans_len: extra_spans_len as u8,
        extra_spans,
        start: off,
        end: u32::try_from(end).ok()?,
    })
}

/// Zero-alloc extraction of up to 16 distinct in-module direct exit RVAs from
/// a pre-validated record at `backing[off..]` (for [`LazyExec`] clustering).
pub(crate) fn record_direct_exit_rvas(
    backing: &[u8],
    off: u32,
    base: u64,
    img_size: u32,
    out: &mut [u32; 16],
) -> usize {
    let start = off as usize;
    let Some(hdr) = backing.get(start..start.saturating_add(RECORD_HEADER)) else {
        return 0;
    };
    let exits_len = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
    let code_len = u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]) as usize;
    let Some(exits_off) = start
        .checked_add(RECORD_HEADER)
        .and_then(|p| p.checked_add(code_len))
    else {
        return 0;
    };
    let mut c = Cursor {
        buf: backing,
        pos: exits_off,
    };
    let mut len = 0usize;
    for _ in 0..exits_len {
        let Some(_) = c.u32() else {
            break;
        };
        let Some(target) = c.u64() else {
            break;
        };
        if let Some(rva) = target
            .checked_sub(base)
            .and_then(|d| u32::try_from(d).ok())
            .filter(|&r| r < img_size)
            && !out[..len].contains(&rva)
        {
            out[len] = rva;
            len += 1;
            if len == out.len() {
                break;
            }
        }
    }
    len
}

/// Decode one validated record slice directly into [`Compiled`] + [`RecordFlags`],
/// reusing the 6 heap buffers in `scratch` instead of allocating per record.
pub(crate) fn decode_record_into(
    rec_bytes: &[u8],
    base: u64,
    img_size: u32,
    scratch: &mut DecodeScratch,
) -> Option<(Compiled, RecordFlags)> {
    scratch.clear();
    let mut c = Cursor {
        buf: rec_bytes,
        pos: 0,
    };
    let hdr = parse_record_header(&mut c, base, img_size)?;
    let extra_rvas = walk_record_body(&mut c, &hdr, img_size, &mut IntoCompiled { base, scratch })?;
    let mut extra_spans = ExtraSpans::default();
    for &(erva, elen) in &extra_rvas[..hdr.extra_spans_len] {
        extra_spans.push(base + u64::from(erva), elen);
    }
    let compiled = Compiled {
        code: core::mem::take(&mut scratch.code),
        hot_len: hdr.hot_len,
        relocs: core::mem::take(&mut scratch.relocs),
        exits: core::mem::take(&mut scratch.exits),
        ic_sites: core::mem::take(&mut scratch.ic_sites),
        pcs: core::mem::take(&mut scratch.pcs),
        guest_len: u64::from(hdr.guest_len),
        guest_insts: usize::from(hdr.guest_insts),
        spills: 0,
        relaxed: Vec::new(),
        ro_ranges: Vec::new(),
        faults: core::mem::take(&mut scratch.faults),
        sets_mxcsr: (hdr.flags & FLAG_SETS_MXCSR) != 0,
        writes_gs_base: false,
        counted_chunk: false,
        counted_chunk_exit_flags: false,
        pure_x87: (hdr.flags & FLAG_PURE_X87) != 0,
        x87_sync: (hdr.flags & FLAG_X87_SYNC) != 0,
        skip_l1_poll: (hdr.flags & FLAG_SKIP_L1_POLL) != 0,
        entry_flags_live: hdr.entry_flags_live,
        flag_dep_targets: Vec::new(),
        extra_spans,
        has_jump_table: false,
        // Warm disk-loaded records do not persist EBP relaxation stats counters.
        has_ebp_guard: false,
        has_ebp_sp_relaxed: false,
    };
    let rf = RecordFlags {
        used_ro_hint: (hdr.flags & FLAG_USED_RO_HINT) != 0,
        compiled_loop: (hdr.flags & FLAG_COMPILED_LOOP) != 0,
        used_ext_flags: (hdr.flags2 & FLAG2_USED_EXT_FLAGS) != 0,
        uses_fp: ((hdr.flags2 & FLAG2_HAS_USES_FP) != 0)
            .then_some((hdr.flags2 & FLAG2_USES_FP) != 0),
    };
    Some((compiled, rf))
}

/// Lock-free verification and zero-alloc decode of a verified candidate looked
/// up via [`DiskCacheTable::lookup_verified_entry`].
pub(crate) fn verify_and_decode_record(
    backing: &[u8],
    off: u32,
    base: u64,
    img_size: u32,
    live: &[u8],
    hints_for_len: impl FnOnce(u64) -> u64,
    scratch: &mut DecodeScratch,
) -> Option<Compiled> {
    let off = off as usize;
    let hdr = backing.get(off..off.checked_add(RECORD_HEADER)?)?;
    let guest_len = u16::from_le_bytes([hdr[4], hdr[5]]) as usize;
    let flags = hdr[8];
    if guest_len == 0 || guest_len > live.len() || (flags & FLAG_VERIFIED) == 0 {
        return None;
    }
    let exits = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
    let ic = u16::from_le_bytes([hdr[12], hdr[13]]) as usize;
    let pcs = u16::from_le_bytes([hdr[14], hdr[15]]) as usize;
    let faults = u16::from_le_bytes([hdr[16], hdr[17]]) as usize;
    let code_len = u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]) as usize;
    let relocs = u16::from_le_bytes([hdr[26], hdr[27]]) as usize;
    let extra_len = hdr[28] as usize;
    let tail_off = off
        .checked_add(RECORD_HEADER)?
        .checked_add(code_len)?
        .checked_add(exits * 12)?
        .checked_add(ic * 13)?
        .checked_add(pcs * 8)?
        .checked_add(faults * 8)?
        .checked_add(relocs * 4)?
        .checked_add(extra_len * 6)?;
    let stored_hints = u64::from_le_bytes(backing.get(tail_off..tail_off + 8)?.try_into().ok()?);
    let stored_bytes = backing.get(tail_off + 8..tail_off + 8 + guest_len)?;
    if stored_hints != hints_for_len(guest_len as u64) || &live[..guest_len] != stored_bytes {
        return None;
    }
    let rec_end = tail_off + 8 + guest_len;
    decode_record_into(&backing[off..rec_end], base, img_size, scratch).map(|(c, _)| c)
}

/// Decode and validate the record at `c` of a module loaded at `base` with
/// `img_size` bytes.
fn decode_record(c: &mut Cursor<'_>, base: u64, img_size: u32) -> Option<DiskRegion> {
    let hdr = parse_record_header(c, base, img_size)?;
    let mut dst = IntoDiskRegion::default();
    let extra_spans = walk_record_body(c, &hdr, img_size, &mut dst)?;
    Some(DiskRegion {
        rip_rva: hdr.rip_rva,
        guest_len: hdr.guest_len,
        guest_insts: hdr.guest_insts,
        sets_mxcsr: (hdr.flags & FLAG_SETS_MXCSR) != 0,
        pure_x87: (hdr.flags & FLAG_PURE_X87) != 0,
        x87_sync: (hdr.flags & FLAG_X87_SYNC) != 0,
        skip_l1_poll: (hdr.flags & FLAG_SKIP_L1_POLL) != 0,
        used_ro_hint: (hdr.flags & FLAG_USED_RO_HINT) != 0,
        compiled_loop: (hdr.flags & FLAG_COMPILED_LOOP) != 0,
        split: (hdr.flags & FLAG_SPLIT) != 0,
        code: dst.code,
        exits: dst.exits,
        ic_sites: dst.ic_sites,
        pcs: dst.pcs,
        faults: dst.faults,
        hot_len: hdr.hot_len,
        relocs: dst.relocs,
        verify: dst.verify,
        entry_flags_live: hdr.entry_flags_live,
        extra_spans,
        extra_spans_len: hdr.extra_spans_len as u8,
        used_ext_flags: (hdr.flags2 & FLAG2_USED_EXT_FLAGS) != 0,
        uses_fp: ((hdr.flags2 & FLAG2_HAS_USES_FP) != 0)
            .then_some((hdr.flags2 & FLAG2_USES_FP) != 0),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoadState {
    Unloaded,
    Loading,
    Loaded,
}

/// The module's `(identity, file name, exec_ranges, code_ranges, ro_tainted)`.
pub(crate) type LoadClaim = (
    u64,
    LoadState,
    Option<(
        PeIdentity,
        String,
        Arc<[AddrRange]>,
        Vec<AddrRange>,
        Arc<AtomicBool>,
    )>,
);

/// Tombstone offset in [`Lazy::index`] for a record that failed verification.
const LAZY_TOMBSTONE: u32 = u32::MAX;
/// Drop a module's lazy store early after this many verification failures with
/// zero verified hits (e.g. a packed executable whose decrypted bytes shifted).
const LAZY_FAIL_FAST_STREAK: u32 = 64;

/// A module's verified records from its file, waiting for a miss at their
/// RIP ([`DiskCacheTable::lookup_verified_entry`]): backed directly by a
/// shared read-only `mmap` [`Arc<CacheBuf>`] (zero copy, lock-free verify and
/// decode) and a sorted `(rip_rva, offset)` index.
#[derive(Debug)]
pub(crate) struct Lazy {
    backing: Arc<CacheBuf>,
    /// `(rip_rva, offset into backing)`, sorted by RVA (`LAZY_TOMBSTONE` = dropped).
    index: Vec<(u32, u32)>,
    /// Live (non-tombstoned) entries remaining in `index`.
    live: usize,
    /// Candidates handed out minus failures (0 while every candidate failed).
    hits: u32,
    /// Consecutive mismatches with `hits == 0`.
    miss_streak: u32,
    /// Last hit (or the load), for [`DiskCacheTable::release_idle_lazy`] and
    /// idle cold-cache pageout.
    last_use_ns: u64,
    /// Last `advise_cold_cache` timestamp.
    last_advise_ns: u64,
}

impl Lazy {
    pub fn from_backing(backing: Arc<CacheBuf>, mut index: Vec<(u32, u32)>) -> Option<Self> {
        if index.is_empty() {
            return None;
        }
        index.sort_unstable_by_key(|&(rva, _)| rva);
        index.shrink_to_fit();
        let live = index.len();
        Some(Lazy {
            backing,
            index,
            live,
            hits: 0,
            miss_streak: 0,
            last_use_ns: 0,
            last_advise_ns: 0,
        })
    }
}

/// Demand-paged immutable exec records for large `.armorcache` modules
/// (`> LAZY_EXEC_THRESHOLD` records): holds a shared read-only `mmap`
/// [`Arc<CacheBuf>`] and a compact 8 B/record sorted `(rip_rva, rec_off)` index.
#[derive(Debug)]
pub(crate) struct LazyExec {
    backing: Arc<CacheBuf>,
    /// `(rip_rva, offset into backing)` sorted by RVA (`LAZY_TOMBSTONE` = published/invalidated).
    index: Vec<(u32, u32)>,
    /// Remaining live entries in `index`.
    live: usize,
    /// Per-module RO taint flag shared with `ModuleDiskCache.ro_tainted` if any
    /// record used `FLAG_USED_RO_HINT`; flipped only when an actual
    /// `readonly_ranges` page in this module becomes writable/non-readable or
    /// the module unmaps (immune to unrelated DLL unloads and `.text`/`.data` protects).
    ro_tainted: Option<Arc<AtomicBool>>,
    /// Timestamp of the last demand-publish lookup.
    last_use_ns: u64,
    /// Last `advise_cold_cache` timestamp.
    last_advise_ns: u64,
}

impl LazyExec {
    pub fn from_backing(
        backing: Arc<CacheBuf>,
        mut index: Vec<(u32, u32)>,
        ro_tainted: Option<Arc<AtomicBool>>,
    ) -> Option<Self> {
        if index.is_empty() {
            return None;
        }
        index.sort_unstable_by_key(|&(rva, _)| rva);
        index.shrink_to_fit();
        let live = index.len();
        Some(LazyExec {
            backing,
            index,
            live,
            ro_tainted,
            last_use_ns: 0,
            last_advise_ns: 0,
        })
    }
}

/// Lock-free handle returned by [`DiskCacheTable::lookup_verified_entry`].
pub(crate) struct VerifiedLookup {
    pub base: u64,
    pub identity: PeIdentity,
    pub img_size: u32,
    pub rva: u32,
    pub off: u32,
    pub backing: Arc<CacheBuf>,
}

/// Candidate cluster returned by [`DiskCacheTable::lookup_lazy_exec_cluster`].
pub(crate) struct LazyExecCluster {
    pub base: u64,
    pub identity: PeIdentity,
    pub img_size: u32,
    pub target_rva: u32,
    pub target_off: u32,
    pub ro_tainted: Option<Arc<AtomicBool>>,
    pub has_exec_flushed: bool,
    pub backing: Arc<CacheBuf>,
    pub exec_ranges: Arc<[AddrRange]>,
    pub neighbors: [(u32, u32); LAZY_EXEC_CLUSTER_MAX],
    pub neighbors_len: usize,
    pub win_lo: u32,
    pub win_hi: u32,
}

/// Pre-checked staging eligibility returned by [`DiskCacheTable::stage_target`]
/// so `DiskRegion::from_compiled` runs outside both `CodeLock` and `self.disk`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageTarget {
    pub base: u64,
    pub identity: PeIdentity,
    pub needs_verify: bool,
}

/// Per-module `.armorcache` state. Regions already on disk are tracked only by
/// their sorted `rip_rva` (4 bytes each); only `pending` (compiled since the
/// last successful write) keeps full [`DiskRegion`] payloads in RAM.
#[derive(Debug)]
pub(crate) struct ModuleDiskCache {
    pub identity: PeIdentity,
    pub end: u64,
    pub exec_ranges: Arc<[AddrRange]>,
    /// Every executable section, writable or not (static for the module's
    /// life): code outside `exec_ranges` here stages verified records.
    pub code_ranges: Vec<AddrRange>,
    /// Verified records loaded from the file, not yet released.
    pub lazy: Option<Lazy>,
    /// Demand-paged immutable exec records for large modules (`> LAZY_EXEC_THRESHOLD`).
    pub lazy_exec: Option<LazyExec>,
    pub filename: String,
    pub state: LoadState,
    pub dirty: bool,
    pub last_dirty_ns: u64,
    /// When the oldest region in `pending` was staged (0: none).
    pub first_unsaved_ns: u64,
    /// Sorted `rip_rva`s present in the on-disk file (or in an in-flight write).
    pub persisted_rvas: Vec<u32>,
    /// Serialized payload bytes on disk (an upper bound after invalidations).
    pub persisted_bytes: usize,
    /// Reverse index for superblocks (`(span_rva, span_len, owner_rip_rva)`)
    /// so SMC writes into a distant extra span invalidate the owner in `pending`
    /// and `persisted_rvas`. Empty when no superblocks are present.
    pub extra_span_index: Vec<(u32, u16, u32)>,
    /// Regions compiled since the last write, packed into a single contiguous blob.
    pub pending: PendingStore,
    pub pending_bytes: usize,
    /// RVA ranges `[lo, hi)` whose on-disk records must go: tombstones in the
    /// next appended segment, or filtered out by the next full merge (SMC,
    /// protect, unaligned mark or load-time rejection).
    pub invalidated: Vec<(u32, u32)>,
    /// Sorted unaligned RVAs on disk (or in an in-flight write).
    pub unaligned_disk: Vec<u32>,
    /// Sorted unaligned RVAs marked since the last write.
    pub unaligned_new: Vec<u32>,
    /// Length of the file as this process last loaded or wrote it, when every
    /// byte is a valid segment: a checkpoint may append a segment there.
    pub file_len: Option<usize>,
    /// Segments in that file.
    pub segments: u32,
    /// `ProcessTerm` merges the file even with nothing new: a torn tail or
    /// [`MAX_SEGMENTS`] segments would block every mid-run append.
    pub compact: bool,
    /// Set when any `readonly_ranges` page inside this module was invalidated
    /// (`taint_ro_range`) or the module was removed, preventing stale
    /// `used_ro_hint` / static RO jump-table records from being persisted or
    /// demand-published from `LazyExec`.
    pub ro_tainted: Arc<AtomicBool>,
    /// Sorted, coalesced RVA ranges inside this module's `exec_ranges` that
    /// were made writable (`taint_writable_range`) or flushed
    /// (`remove_staged_range`). Replayed onto `LazyExec` at `finish_load_indexed`
    /// and consulted for `used_ext_flags` exit targets so `LazyExec` is 100%
    /// exact per module and immune to process-wide `inval_log` overflow.
    pub exec_flushed: Vec<(u32, u32)>,
}

impl ModuleDiskCache {
    fn bytes(&self) -> usize {
        self.persisted_bytes + self.pending_bytes
    }

    /// Anything on disk a write must keep: a fresh file (no read, no merge)
    /// would lose it.
    fn has_disk_data(&self) -> bool {
        self.state != LoadState::Loaded
            || !self.persisted_rvas.is_empty()
            || !self.invalidated.is_empty()
            || !self.unaligned_disk.is_empty()
    }
}

/// One module's delta handed to the writer: `pending` regions are moved out of
/// the table (never cloned) and merged with the existing file outside the lock.
#[derive(Debug)]
pub(crate) struct DiskSnapshot {
    pub base: u64,
    pub identity: PeIdentity,
    pub filename: String,
    pub exec_ranges: Arc<[AddrRange]>,
    /// Merge with the existing file (false only when it is known to be absent/invalid).
    pub read_existing: bool,
    pub invalidated: Vec<(u32, u32)>,
    pub pending: PendingBatch,
    /// Unaligned RVAs not yet on disk (sorted).
    pub unaligned: Vec<u32>,
    /// Mid-run checkpoint: append `pending`, tombstones and `unaligned` as one
    /// segment if the file is still this long ([`encode_segment`]); `None`:
    /// a fresh file (mid-run, nothing on disk to keep) or the full merge
    /// (`ProcessTerm`).
    pub append_at: Option<usize>,
    /// Taken by a mid-run checkpoint: it never reads, merges or rewrites an
    /// existing file.
    pub mid_run: bool,
}

/// What a finished full write left on disk ([`DiskCacheTable::commit_saved`]).
#[derive(Debug)]
pub(crate) struct Saved {
    pub rvas: Vec<u32>,
    pub payload_bytes: usize,
    pub file_len: usize,
    pub unaligned: Vec<u32>,
}

impl Merged {
    /// [`Merged::into_saved`] without consuming (tests).
    #[cfg(test)]
    pub(crate) fn saved(&self) -> Saved {
        Saved {
            file_len: self.blob.len(),
            rvas: self.rvas.clone(),
            payload_bytes: self.payload_bytes,
            unaligned: self.unaligned.clone(),
        }
    }

    /// The bookkeeping half of a full write, dropping the image.
    pub(crate) fn into_saved(self) -> Saved {
        Saved {
            file_len: self.blob.len(),
            rvas: self.rvas,
            payload_bytes: self.payload_bytes,
            unaligned: self.unaligned,
        }
    }
}

/// Merge two sorted, deduplicated RVA lists.
fn merge_sorted(a: &[u32], b: impl Iterator<Item = u32>) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.size_hint().0);
    let mut i = 0;
    for x in b {
        while i < a.len() && a[i] < x {
            out.push(a[i]);
            i += 1;
        }
        if i < a.len() && a[i] == x {
            i += 1;
        }
        out.push(x);
    }
    out.extend_from_slice(&a[i..]);
    out
}

/// Remove persisted RVAs whose region may overlap `[lo, hi)`; true if any.
fn drop_persisted(rvas: &mut Vec<u32>, lo: u32, hi: u32) -> bool {
    let from = rvas.partition_point(|&r| (r as u64) + MAX_GUEST <= lo as u64);
    let to = rvas.partition_point(|&r| r < hi);
    if from >= to {
        return false;
    }
    rvas.drain(from..to);
    true
}

/// Process-wide per-module staging table for `.armorcache` load/save.
#[derive(Debug, Default)]
pub(crate) struct DiskCacheTable {
    modules: BTreeMap<u64, ModuleDiskCache>,
    total_staged_bytes: usize,
    /// Modules a mid-run checkpoint left for `ProcessTerm` (only a full
    /// rewrite could save them), since the last [`Self::take_deferred`].
    deferred: u64,
    /// [`CacheKey::config`] of this process: part of every file name.
    config: u64,
    /// Page-widened ranges of the last [`INVAL_LOG`] invalidations that
    /// touched a registered module, oldest first, with their sequence number
    /// (see [`Self::note_invalidation`]).
    inval_log: VecDeque<(u64, u64, u64)>,
    /// Bounding range and newest sequence number of every entry evicted from
    /// `inval_log`: a conservative stand-in for them.
    inval_floor: Option<(u64, u64, u64)>,
    /// Retired `Lazy` / `LazyExec` file views queued for lock-free unmapping
    /// outside `Cache::disk` and outside OS memory-notification callbacks.
    retired_lazy: Vec<Arc<CacheBuf>>,
}

/// Invalidations [`DiskCacheTable::invalidated_since`] tracks exactly.
const INVAL_LOG: usize = 64;

impl DiskCacheTable {
    /// An empty table whose files are named for `config` ([`CacheKey::config`]).
    pub fn new(config: u64) -> Self {
        DiskCacheTable {
            config,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub fn register_module(&mut self, identity: PeIdentity, end: u64, exec_ranges: Vec<AddrRange>) {
        self.register_module_code(identity, end, exec_ranges, Vec::new());
    }

    /// [`Self::register_module`] with the module's executable sections
    /// (`code_ranges`, writable ones included): code in them outside
    /// `exec_ranges` persists as verified records.
    pub fn register_module_code(
        &mut self,
        identity: PeIdentity,
        end: u64,
        exec_ranges: Vec<AddrRange>,
        code_ranges: Vec<AddrRange>,
    ) {
        if identity.image_base == 0
            || end <= identity.image_base
            || (exec_ranges.is_empty() && code_ranges.is_empty())
        {
            return;
        }
        // Evict any stale overlapping module entry.
        self.remove_overlap(identity.image_base, end);
        let filename = cache_filename(&identity, self.config);
        self.modules.insert(
            identity.image_base,
            ModuleDiskCache {
                identity,
                end,
                exec_ranges: Arc::from(exec_ranges),
                code_ranges,
                lazy: None,
                lazy_exec: None,
                filename,
                state: LoadState::Unloaded,
                dirty: false,
                last_dirty_ns: 0,
                first_unsaved_ns: 0,
                persisted_rvas: Vec::new(),
                persisted_bytes: 0,
                extra_span_index: Vec::new(),
                pending: PendingStore::default(),
                pending_bytes: 0,
                invalidated: Vec::new(),
                unaligned_disk: Vec::new(),
                unaligned_new: Vec::new(),
                file_len: None,
                segments: 0,
                compact: false,
                ro_tainted: Arc::new(AtomicBool::new(false)),
                exec_flushed: Vec::new(),
            },
        );
    }

    pub fn remove_containing(&mut self, addr: u64) -> Option<(u64, u64)> {
        let found = self
            .modules
            .range(..=addr)
            .next_back()
            .and_then(|(&base, m)| (addr < m.end).then_some(base));
        if let Some(base) = found
            && let Some(mut m) = self.modules.remove(&base)
        {
            let end = m.end;
            m.ro_tainted.store(true, Ordering::Release);
            self.total_staged_bytes = self.total_staged_bytes.saturating_sub(m.bytes());
            if let Some(lazy) = m.lazy.take() {
                self.retired_lazy.push(lazy.backing);
            }
            if let Some(le) = m.lazy_exec.take() {
                self.retired_lazy.push(le.backing);
            }
            return Some((base, end));
        }
        None
    }

    pub fn remove_overlap(&mut self, lo: u64, hi: u64) -> bool {
        if lo >= hi {
            return false;
        }
        let victims: Vec<u64> = self
            .modules
            .iter()
            .filter(|(_, m)| m.end > lo && m.identity.image_base < hi)
            .map(|(&b, _)| b)
            .collect();
        let any = !victims.is_empty();
        for b in victims {
            if let Some(mut m) = self.modules.remove(&b) {
                m.ro_tainted.store(true, Ordering::Release);
                self.total_staged_bytes = self.total_staged_bytes.saturating_sub(m.bytes());
                if let Some(lazy) = m.lazy.take() {
                    self.retired_lazy.push(lazy.backing);
                }
                if let Some(le) = m.lazy_exec.take() {
                    self.retired_lazy.push(le.backing);
                }
            }
        }
        any
    }

    /// Drop any staged regions overlapping `[lo, hi)` and remove those code pages
    /// from the module's immutable `exec_ranges` (called on `VirtualProtect(RW)`,
    /// SMC write fault, `NotifyMemoryDirty`, `NotifyReadFile`, or `mark_single`).
    /// Does NOT taint `ro_tainted` (RO data invalidation goes through
    /// [`Self::taint_ro_range`] only when `readonly_ranges` actually changed),
    /// and ignores non-code pages (`.data`/`.bss`/IAT) so they neither disturb
    /// adjacent `.text` entries nor flood `inval_log`.
    /// True when the range touched executable/code pages of a registered module.
    pub fn taint_writable_range(&mut self, lo: u64, hi: u64) -> bool {
        if lo >= hi || self.modules.is_empty() {
            return false;
        }
        let page_lo = lo & !0xfff;
        let page_hi = hi.saturating_add(0xfff) & !0xfff;
        let mut touched = false;
        for m in self.modules.values_mut() {
            if m.end <= page_lo || m.identity.image_base >= page_hi {
                continue;
            }
            let size = m.identity.size_of_image as u64;
            let page_rva_lo = page_lo.saturating_sub(m.identity.image_base).min(size) as u32;
            let page_rva_hi = page_hi.saturating_sub(m.identity.image_base).min(size) as u32;
            let exec_changed = subtract_range_arc(&mut m.exec_ranges, page_lo, page_hi);
            let in_code = ranges_overlap(&m.code_ranges, page_lo, page_hi);
            let in_flushed = ranges_overlap_rva(&m.exec_flushed, page_rva_lo, page_rva_hi);
            if !exec_changed && !in_code && !in_flushed {
                continue;
            }
            touched = true;
            if exec_changed {
                insert_merged_rva_range(&mut m.exec_flushed, page_rva_lo, page_rva_hi);
            }
            Self::drop_staged_in_module(
                m,
                &mut self.total_staged_bytes,
                &mut self.retired_lazy,
                lo,
                hi,
                true,
            );
        }
        touched
    }

    /// Mark modules overlapping `[lo, hi)` as RO-tainted after an actual
    /// `readonly_ranges` entry was removed/split: drops pending `used_ro_hint`
    /// regions and flips `m.ro_tainted` so `LazyExec` skips only `used_ro_hint`
    /// records while keeping all non-RO cached records live.
    pub fn taint_ro_range(&mut self, lo: u64, hi: u64) -> bool {
        if lo >= hi || self.modules.is_empty() {
            return false;
        }
        let page_lo = lo & !0xfff;
        let page_hi = hi.saturating_add(0xfff) & !0xfff;
        let mut touched = false;
        for m in self.modules.values_mut() {
            if m.end <= page_lo || m.identity.image_base >= page_hi {
                continue;
            }
            touched = true;
            m.ro_tainted.store(true, Ordering::Release);
            let dropped = m.pending.retain_entries(|_, meta| !meta.used_ro_hint());
            if dropped > 0 {
                m.pending_bytes = m.pending_bytes.saturating_sub(dropped);
                self.total_staged_bytes = self.total_staged_bytes.saturating_sub(dropped);
            }
        }
        touched
    }

    /// Drop staged regions overlapping `[lo, hi)` without removing `exec_ranges`
    /// (e.g. benign `FlushInstructionCache` or `RX -> RX` protect). True when
    /// the range touched a registered module.
    /// Log invalidation `seq` (it touched a registered module) of
    /// `[lo, hi)`, so a compile that fetched its bytes before it can tell
    /// whether the invalidation reached its own range.
    pub fn note_invalidation(&mut self, seq: u64, lo: u64, hi: u64) {
        let (lo, hi) = (lo & !0xfff, hi.saturating_add(0xfff) & !0xfff);
        if self.inval_log.len() == INVAL_LOG
            && let Some((s, l, h)) = self.inval_log.pop_front()
        {
            self.inval_floor = Some(match self.inval_floor {
                Some((fs, fl, fh)) => (fs.max(s), fl.min(l), fh.max(h)),
                None => (s, l, h),
            });
        }
        self.inval_log.push_back((seq, lo, hi));
    }

    /// Whether an invalidation newer than `seq` may have dropped a staged
    /// region over `[lo, hi)` (its pages): a region compiled from bytes
    /// fetched at `seq` must not be staged then. Exact for the last
    /// [`INVAL_LOG`] invalidations, conservative for older ones.
    pub fn invalidated_since(&self, seq: u64, lo: u64, hi: u64) -> bool {
        let (lo, hi) = (lo & !0xfff, hi.saturating_add(0xfff) & !0xfff);
        let hits = |&(s, l, h): &(u64, u64, u64)| s > seq && l < hi && lo < h;
        self.inval_floor.as_ref().is_some_and(hits) || self.inval_log.iter().any(hits)
    }

    pub fn remove_staged_range(&mut self, lo: u64, hi: u64) -> bool {
        if lo >= hi || self.modules.is_empty() {
            return false;
        }
        let mut touched = false;
        for m in self.modules.values_mut() {
            if m.end <= lo || m.identity.image_base >= hi {
                continue;
            }
            let size = m.identity.size_of_image as u64;
            let rva_lo = lo.saturating_sub(m.identity.image_base).min(size) as u32;
            let rva_hi = hi.saturating_sub(m.identity.image_base).min(size) as u32;
            let in_exec = ranges_overlap(&m.exec_ranges, lo, hi);
            let in_code = ranges_overlap(&m.code_ranges, lo, hi);
            let in_flushed = ranges_overlap_rva(&m.exec_flushed, rva_lo, rva_hi);
            if !in_exec && !in_code && !in_flushed {
                continue;
            }
            touched = true;
            if in_exec {
                insert_merged_rva_range(&mut m.exec_flushed, rva_lo, rva_hi);
            }
            Self::drop_staged_in_module(
                m,
                &mut self.total_staged_bytes,
                &mut self.retired_lazy,
                lo,
                hi,
                true,
            );
        }
        touched
    }

    fn drop_staged_in_module(
        m: &mut ModuleDiskCache,
        total_staged_bytes: &mut usize,
        retired_lazy: &mut Vec<Arc<CacheBuf>>,
        lo: u64,
        hi: u64,
        drop_pending: bool,
    ) {
        let base = m.identity.image_base;
        let mut removed_bytes = 0usize;
        let mut removed_any = false;
        // Only RVAs in `[lo - MAX_GUEST, hi)` can overlap (a region covers at
        // most `MAX_GUEST` bytes): every SMC write, patch store, protect and
        // unaligned mark lands here under the disk lock, so a module with
        // tens of thousands of staged regions must not be walked whole.
        if drop_pending {
            let end = hi.saturating_sub(base);
            let mut from = lo.saturating_sub(base).saturating_sub(MAX_GUEST);
            while from < end && from <= u32::MAX as u64 {
                let hit = m
                    .pending
                    .entries
                    .range(from as u32..)
                    .take_while(|&(&rva, _)| (rva as u64) < end)
                    .find(|&(&rva, meta)| {
                        let r_lo = base + rva as u64;
                        r_lo + meta.guest_len as u64 > lo && r_lo < hi
                    })
                    .map(|(&rva, _)| rva);
                let Some(rva) = hit else {
                    break;
                };
                if let Some(meta) = m.pending.remove(&rva) {
                    removed_bytes += meta.serialized_size();
                    removed_any = true;
                }
                from = rva as u64 + 1;
            }
        }
        let size = m.identity.size_of_image as u64;
        let rva_lo = lo.saturating_sub(base).min(size) as u32;
        let rva_hi = hi.saturating_sub(base).min(size) as u32;
        let mut hit_persisted = false;
        if rva_lo < rva_hi && !m.extra_span_index.is_empty() {
            let mut owners: Vec<u32> = Vec::new();
            m.extra_span_index.retain(|&(srva, slen, owner)| {
                let shi = srva.saturating_add(u32::from(slen));
                let hit = srva < rva_hi && rva_lo < shi;
                if hit {
                    owners.push(owner);
                }
                !hit || (!drop_pending && m.pending.contains_key(&owner))
            });
            for owner in owners {
                if drop_pending && let Some(r) = m.pending.remove(&owner) {
                    removed_bytes += r.serialized_size();
                    removed_any = true;
                }
                if let Ok(i) = m.persisted_rvas.binary_search(&owner) {
                    m.persisted_rvas.remove(i);
                    hit_persisted = true;
                }
                if let Some(le) = m.lazy_exec.as_mut()
                    && let Ok(j) = le.index.binary_search_by_key(&owner, |&(r, _)| r)
                    && le.index[j].1 != LAZY_TOMBSTONE
                {
                    le.index[j].1 = LAZY_TOMBSTONE;
                    le.live = le.live.saturating_sub(1);
                    hit_persisted = true;
                }
            }
        }
        if removed_any {
            m.pending_bytes = m.pending_bytes.saturating_sub(removed_bytes);
            *total_staged_bytes = total_staged_bytes.saturating_sub(removed_bytes);
            m.dirty = true;
        }
        // On-disk records: forget their RVAs (so a recompile can re-stage),
        // tombstone demand-paged `LazyExec` entries without touching `backing`,
        // and remember the range for the next appended segment or full merge.
        if rva_lo < rva_hi {
            if let Some(le) = m.lazy_exec.as_mut() {
                let le_from = rva_lo.saturating_sub(MAX_GUEST as u32);
                let mut i = le.index.partition_point(|&(r, _)| r < le_from);
                while let Some(&(rva, off)) = le.index.get(i) {
                    if rva >= rva_hi {
                        break;
                    }
                    if off != LAZY_TOMBSTONE {
                        le.index[i].1 = LAZY_TOMBSTONE;
                        le.live = le.live.saturating_sub(1);
                        hit_persisted = true;
                    }
                    i += 1;
                }
                if le.live == 0
                    && let Some(old) = m.lazy_exec.take()
                {
                    retired_lazy.push(old.backing);
                }
            }
            if drop_persisted(&mut m.persisted_rvas, rva_lo, rva_hi) {
                hit_persisted = true;
            }
            if hit_persisted {
                m.invalidated.push((rva_lo, rva_hi));
                m.dirty = true;
            }
        }
    }

    /// The guest instruction at `rip` crossed 16 bytes and faulted
    /// (`Cache::mark_unaligned`): keep its RVA for the module's file, so the
    /// next process compiles it with split accesses from the start. True when
    /// it is new to the module.
    pub fn note_unaligned(&mut self, rip: u64) -> bool {
        let Some((_, m)) = self.modules.range_mut(..=rip).next_back() else {
            return false;
        };
        if rip >= m.end {
            return false;
        }
        let Ok(rva) = u32::try_from(rip - m.identity.image_base) else {
            return false;
        };
        if m.unaligned_disk.binary_search(&rva).is_ok()
            || m.unaligned_disk.len() + m.unaligned_new.len() >= MAX_UNALIGNED_PER_MODULE
        {
            return false;
        }
        let Err(i) = m.unaligned_new.binary_search(&rva) else {
            return false;
        };
        m.unaligned_new.insert(i, rva);
        m.dirty = true;
        true
    }

    /// Remaining immutable `exec_ranges` bytes starting at `pc` (clamped to `want`),
    /// or `0` when `pc` does not lie in any registered module's immutable `exec_ranges`.
    pub fn exec_span_cap(&self, pc: u64, want: usize) -> usize {
        let Some((_, m)) = self.modules.range(..=pc).next_back() else {
            return 0;
        };
        if pc >= m.end {
            return 0;
        }
        let idx = m.exec_ranges.partition_point(|r| r.start <= pc);
        let Some(r) = idx.checked_sub(1).and_then(|i| m.exec_ranges.get(i)) else {
            return 0;
        };
        if pc < r.end {
            ((r.end - pc) as usize).min(want)
        } else {
            0
        }
    }

    /// Look up the module whose immutable `exec_ranges` or `code_ranges`
    /// contain `rip`. Returns `(base, state, Option<(identity, filename,
    /// exec_ranges, code_ranges)>)` and transitions `Unloaded -> Loading`
    /// when claiming a load.
    pub fn begin_load_for_pc(&mut self, rip: u64) -> Option<LoadClaim> {
        let (&base, m) = self.modules.range_mut(..=rip).next_back()?;
        if rip >= m.end
            || !(span_in_ranges(&m.exec_ranges, rip, 1) || span_in_ranges(&m.code_ranges, rip, 1))
        {
            return None;
        }
        match m.state {
            LoadState::Unloaded => {
                m.state = LoadState::Loading;
                Some((
                    base,
                    LoadState::Unloaded,
                    Some((
                        m.identity,
                        m.filename.clone(),
                        Arc::clone(&m.exec_ranges),
                        m.code_ranges.clone(),
                        Arc::clone(&m.ro_tainted),
                    )),
                ))
            }
            other => Some((base, other, None)),
        }
    }

    /// Complete a module load. `loaded` (already published into the code arena)
    /// is reduced to its sorted RVAs and dropped: warm runs keep zero
    /// `DiskRegion` payloads in RAM. Its verified records were not published:
    /// they go to the module's lazy store, encoded, for misses at their RIPs. `rejected` are `[lo, hi)` RVA spans of
    /// on-disk records skipped at load; the next write drops them. Warm
    /// runs with no new compiles stay clean and skip writing on `ProcessTerm`.
    /// `layout`: the file that was read (`None`: none, or it did not decode);
    /// `unaligned`: its unaligned RVAs (sorted).
    pub fn finish_load(
        &mut self,
        base: u64,
        loaded: Vec<DiskRegion>,
        rejected: Vec<(u32, u32)>,
        layout: Option<Layout>,
        unaligned: Vec<u32>,
    ) {
        let mut rvas: Vec<u32> = Vec::with_capacity(loaded.len());
        let mut extra_spans: Vec<(u32, u16, u32)> = Vec::new();
        let mut bytes: usize = 0;
        let mut blob = Vec::new();
        let mut index = Vec::new();
        for r in &loaded {
            rvas.push(r.rip_rva);
            bytes += r.serialized_size();
            for &(erva, elen) in r.extra_spans_slice() {
                extra_spans.push((erva, elen, r.rip_rva));
            }
            if r.verify.is_some()
                && let Ok(off) = u32::try_from(blob.len())
            {
                index.push((r.rip_rva, off));
                encode_record(&mut blob, r);
            }
        }
        drop(loaded);
        let lazy = if !index.is_empty() {
            blob.shrink_to_fit();
            Lazy::from_backing(Arc::new(CacheBuf::from_vec(blob)), index)
        } else {
            None
        };
        self.finish_load_indexed(
            base,
            rvas,
            extra_spans,
            bytes,
            lazy,
            None,
            rejected,
            layout,
            unaligned,
        );
    }

    /// Zero-copy [`Self::finish_load`] from [`index_module`]: keeps the mapped
    /// [`Arc<CacheBuf>`] directly in `m.lazy` / `m.lazy_exec` with zero
    /// re-encoding or heap copies.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_load_indexed(
        &mut self,
        base: u64,
        mut rvas: Vec<u32>,
        extra_spans: Vec<(u32, u16, u32)>,
        bytes: usize,
        lazy: Option<Lazy>,
        lazy_exec: Option<LazyExec>,
        rejected: Vec<(u32, u32)>,
        layout: Option<Layout>,
        unaligned: Vec<u32>,
    ) {
        let Some(m) = self.modules.get_mut(&base) else {
            if let Some(l) = lazy {
                self.retired_lazy.push(l.backing);
            }
            if let Some(le) = lazy_exec {
                self.retired_lazy.push(le.backing);
            }
            return;
        };
        m.file_len = layout.and_then(|l| l.appendable_len);
        m.segments = layout.map_or(0, |l| l.segments);
        // A torn tail or a full segment budget blocks every mid-run append.
        m.compact = layout
            .is_some_and(|l| l.appendable_len.is_none() || l.segments as usize >= MAX_SEGMENTS);
        if let Some(new_lazy) = lazy
            && let Some(old_lazy) = m.lazy.replace(new_lazy)
        {
            self.retired_lazy.push(old_lazy.backing);
        }
        if let Some(new_le) = lazy_exec
            && let Some(old_le) = m.lazy_exec.replace(new_le)
        {
            self.retired_lazy.push(old_le.backing);
        }
        rvas.sort_unstable();
        rvas.dedup();
        m.persisted_rvas = merge_sorted(&m.persisted_rvas, rvas.into_iter());
        m.persisted_bytes += bytes;
        m.extra_span_index.extend(extra_spans);
        self.total_staged_bytes += bytes;
        // Replay any executable-range invalidations that landed before or
        // during `LoadState::Loading` onto the newly installed `lazy_exec`,
        // `extra_span_index`, and `persisted_rvas` without touching `pending`.
        if !m.exec_flushed.is_empty() {
            let flushed = m.exec_flushed.clone();
            for (fl_lo, fl_hi) in flushed {
                Self::drop_staged_in_module(
                    m,
                    &mut self.total_staged_bytes,
                    &mut self.retired_lazy,
                    base + u64::from(fl_lo),
                    base + u64::from(fl_hi),
                    false,
                );
            }
        }
        // Regions another thread compiled while this load ran are on disk already.
        if !m.pending.is_empty() {
            let rv = &m.persisted_rvas;
            let dup_bytes = m
                .pending
                .retain_entries(|rva, _| rv.binary_search(&rva).is_err());
            m.pending_bytes = m.pending_bytes.saturating_sub(dup_bytes);
            self.total_staged_bytes = self.total_staged_bytes.saturating_sub(dup_bytes);
        }
        // Sites marked while this load ran stay new unless the file has them.
        m.unaligned_new
            .retain(|r| unaligned.binary_search(r).is_err());
        m.unaligned_disk = unaligned;
        if !rejected.is_empty() {
            m.invalidated.extend(rejected);
            m.dirty = true;
        }
        m.state = LoadState::Loaded;
    }

    /// Fast eligibility check under `self.disk` before building `DiskRegion`
    /// lock-free outside `CodeLock` and `self.disk`.
    pub fn stage_target(
        &self,
        rip: u64,
        c: &Compiled,
        used_ro_hint: bool,
        disk_seq: u64,
        cur_disk_seq: u64,
    ) -> Option<StageTarget> {
        let (&base, m) = self.modules.range(..=rip).next_back()?;
        let len = c.guest_len.max(1);
        if rip >= m.end {
            return None;
        }
        if cur_disk_seq != disk_seq
            && (self.invalidated_since(disk_seq, rip, rip.saturating_add(len))
                || c.extra_spans.as_slice().iter().any(|&(epc, elen)| {
                    self.invalidated_since(disk_seq, epc, epc.saturating_add(u64::from(elen)))
                })
                || (c.has_jump_table
                    && c.ro_ranges
                        .iter()
                        .any(|r| self.invalidated_since(disk_seq, r.start, r.end)))
                || (!c.flag_dep_targets.is_empty()
                    && c.exits.iter().any(|x| {
                        self.invalidated_since(disk_seq, x.target, x.target.saturating_add(1))
                    })))
        {
            return None;
        }
        if used_ro_hint
            && (m.ro_tainted.load(Ordering::Acquire)
                || !c
                    .ro_ranges
                    .iter()
                    .all(|r| r.start >= base && r.end <= m.end))
        {
            return None;
        }
        if (!c.flag_dep_targets.is_empty() || c.has_jump_table)
            && !c
                .exits
                .iter()
                .all(|x| span_in_ranges(&m.exec_ranges, x.target, 1))
        {
            return None;
        }
        let needs_verify = if span_in_ranges(&m.exec_ranges, rip, len)
            && c.extra_spans
                .as_slice()
                .iter()
                .all(|&(epc, elen)| span_in_ranges(&m.exec_ranges, epc, u64::from(elen)))
        {
            false
        } else if !used_ro_hint
            && c.extra_spans.is_empty()
            && c.flag_dep_targets.is_empty()
            && span_in_ranges(&m.code_ranges, rip, len)
        {
            true
        } else {
            return None;
        };
        let rva = u32::try_from(rip - base).ok()?;
        if m.persisted_rvas.binary_search(&rva).is_ok()
            || m.pending.contains_key(&rva)
            || m.persisted_rvas.len() + m.pending.len() >= MAX_REGIONS_PER_MODULE
            || HEADER_BYTES + m.bytes() >= MAX_MODULE_CACHE_BYTES
            || self.total_staged_bytes >= MAX_TOTAL_CACHE_BYTES
        {
            return None;
        }
        Some(StageTarget {
            base,
            identity: m.identity,
            needs_verify,
        })
    }

    /// Insert a pre-encoded [`PackedRecord`] after `CodeLock` has been released,
    /// re-checking `invalidated_since`, module ranges, duplicates, and caps.
    pub fn insert_staged_packed(
        &mut self,
        base: u64,
        identity: &PeIdentity,
        r: PackedRecord,
        disk_seq: u64,
        cur_disk_seq: u64,
        now_ns: u64,
    ) {
        let rip = base + u64::from(r.rip_rva);
        let len = u64::from(r.guest_len).max(1);
        if cur_disk_seq != disk_seq
            && (self.invalidated_since(disk_seq, rip, rip.saturating_add(len))
                || r.extra_spans_slice().iter().any(|&(erva, elen)| {
                    let epc = base + u64::from(erva);
                    self.invalidated_since(disk_seq, epc, epc.saturating_add(u64::from(elen)))
                })
                || (r.used_ext_flags()
                    && !record_all_exits_ok(&r.bytes, |target| {
                        !self.invalidated_since(disk_seq, target, target.saturating_add(1))
                    })))
        {
            return;
        }
        let total = self.total_staged_bytes;
        let Some(m) = self
            .modules
            .get_mut(&base)
            .filter(|m| m.identity == *identity)
        else {
            return;
        };
        if r.used_ro_hint() && m.ro_tainted.load(Ordering::Acquire) {
            return;
        }
        if r.used_ext_flags()
            && !record_all_exits_ok(&r.bytes, |target| span_in_ranges(&m.exec_ranges, target, 1))
        {
            return;
        }
        let range_ok = if r.is_verified() {
            !r.used_ro_hint()
                && r.extra_spans_len == 0
                && !r.used_ext_flags()
                && span_in_ranges(&m.code_ranges, rip, len)
        } else {
            all_spans_in_ranges(
                &m.exec_ranges,
                base,
                r.rip_rva,
                r.guest_len,
                r.extra_spans_slice(),
            )
        };
        if !range_ok
            || m.persisted_rvas.binary_search(&r.rip_rva).is_ok()
            || m.pending.contains_key(&r.rip_rva)
        {
            return;
        }
        let sz = r.serialized_size();
        if HEADER_BYTES + m.bytes() + sz > MAX_MODULE_CACHE_BYTES
            || total + sz > MAX_TOTAL_CACHE_BYTES
            || m.persisted_rvas.len() + m.pending.len() >= MAX_REGIONS_PER_MODULE
        {
            return;
        }
        m.pending_bytes += sz;
        self.total_staged_bytes = total + sz;
        if m.pending.is_empty() {
            m.first_unsaved_ns = now_ns;
        }
        for &(erva, elen) in r.extra_spans_slice() {
            m.extra_span_index.push((erva, elen, r.rip_rva));
        }
        m.pending.insert_packed(r);
        m.dirty = true;
        m.last_dirty_ns = now_ns;
    }

    /// Stage a freshly compiled cacheable region if `[rip, rip + guest_len)`
    /// lies inside a registered PE module's immutable `exec_ranges` and is not
    /// already on disk or staged. `split`: compiled with split accesses.
    #[cfg(test)]
    pub fn record_compiled(
        &mut self,
        rip: u64,
        c: &Compiled,
        used_ro_hint: bool,
        compiled_loop: bool,
        split: bool,
        now_ns: u64,
    ) {
        self.record_compiled_with(
            rip,
            c,
            used_ro_hint,
            compiled_loop,
            split,
            None,
            now_ns,
            || None,
        );
    }

    /// [`Self::record_compiled`]; a region outside `exec_ranges` but inside the
    /// module's `code_ranges` is staged as a verified record when `verify`
    /// (called under the disk lock, only then) gives its bytes and hints, and
    /// it used no read-only proof (those cover other modules' data too).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_compiled_with(
        &mut self,
        rip: u64,
        c: &Compiled,
        used_ro_hint: bool,
        compiled_loop: bool,
        split: bool,
        uses_fp: Option<bool>,
        now_ns: u64,
        verify: impl FnOnce() -> Option<Verify>,
    ) {
        let Some((_, m)) = self.modules.range_mut(..=rip).next_back() else {
            return;
        };
        let used_ro_hint = used_ro_hint || c.has_jump_table;
        let len = c.guest_len.max(1);
        if rip >= m.end {
            return;
        }
        if used_ro_hint
            && (m.ro_tainted.load(Ordering::Acquire)
                || !c
                    .ro_ranges
                    .iter()
                    .all(|r| r.start >= m.identity.image_base && r.end <= m.end))
        {
            return;
        }
        // Match `load_claimed_module`'s `record_all_exits_ok` check so a staged
        // `FLAG2_USED_EXT_FLAGS` or jump-table record is never rejected on load.
        if (!c.flag_dep_targets.is_empty() || c.has_jump_table)
            && !c
                .exits
                .iter()
                .all(|x| span_in_ranges(&m.exec_ranges, x.target, 1))
        {
            return;
        }
        let verify = if span_in_ranges(&m.exec_ranges, rip, len)
            && c.extra_spans
                .as_slice()
                .iter()
                .all(|&(epc, elen)| span_in_ranges(&m.exec_ranges, epc, u64::from(elen)))
        {
            None
        } else if !used_ro_hint
            && c.extra_spans.is_empty()
            && c.flag_dep_targets.is_empty()
            && span_in_ranges(&m.code_ranges, rip, len)
        {
            match verify() {
                Some(v) if v.bytes.len() as u64 == c.guest_len => Some(v),
                _ => return,
            }
        } else {
            return;
        };
        let Ok(rva) = u32::try_from(rip - m.identity.image_base) else {
            return;
        };
        if m.persisted_rvas.binary_search(&rva).is_ok() || m.pending.contains_key(&rva) {
            return;
        }
        let Some(r) = PackedRecord::from_compiled(
            m.identity.image_base,
            m.identity.size_of_image,
            rip,
            c,
            used_ro_hint,
            compiled_loop,
            split,
            uses_fp,
            verify.as_ref().map(|v| (v.hints, v.bytes.as_slice())),
        ) else {
            return;
        };
        let sz = r.serialized_size();
        if HEADER_BYTES + m.bytes() + sz > MAX_MODULE_CACHE_BYTES
            || self.total_staged_bytes + sz > MAX_TOTAL_CACHE_BYTES
            || m.persisted_rvas.len() + m.pending.len() >= MAX_REGIONS_PER_MODULE
        {
            return;
        }
        m.pending_bytes += sz;
        self.total_staged_bytes += sz;
        if m.pending.is_empty() {
            m.first_unsaved_ns = now_ns;
        }
        for &(erva, elen) in r.extra_spans_slice() {
            m.extra_span_index.push((erva, elen, rva));
        }
        m.pending.insert_packed(r);
        m.dirty = true;
        m.last_dirty_ns = now_ns;
    }

    /// Move `m.pending` and `m.unaligned_new` out (no cloning) and
    /// optimistically mark them as on disk so no thread re-stages them while
    /// the write runs.
    fn take_module(base: u64, m: &mut ModuleDiskCache) -> DiskSnapshot {
        Self::take_module_upto(base, m, usize::MAX, 0)
    }

    /// [`Self::take_module`], moving out only the pending regions (in RVA
    /// order) that fit `budget` payload bytes; the rest stays pending, as
    /// staged at `now_ns`.
    fn take_module_upto(
        base: u64,
        m: &mut ModuleDiskCache,
        budget: usize,
        now_ns: u64,
    ) -> DiskSnapshot {
        let read_existing = m.has_disk_data();
        let (pending, taken_bytes) = m.pending.take_upto(budget);
        m.first_unsaved_ns = if m.pending.is_empty() { 0 } else { now_ns };
        m.persisted_rvas = merge_sorted(
            &m.persisted_rvas,
            pending.entries.iter().map(|&(rva, _)| rva),
        );
        m.persisted_bytes += taken_bytes;
        m.pending_bytes = m.pending_bytes.saturating_sub(taken_bytes);
        let unaligned = core::mem::take(&mut m.unaligned_new);
        m.unaligned_disk = merge_sorted(&m.unaligned_disk, unaligned.iter().copied());
        m.dirty = !m.pending.is_empty();
        m.compact = false;
        DiskSnapshot {
            base,
            identity: m.identity,
            filename: m.filename.clone(),
            exec_ranges: Arc::clone(&m.exec_ranges),
            read_existing,
            invalidated: m.invalidated.clone(),
            pending,
            unaligned,
            append_at: None,
            mid_run: false,
        }
    }

    /// Take up to `max_modules` dirty modules with new regions that have been
    /// quiet (no new staged regions) for at least `quiet_ns` nanoseconds.
    /// Ensures long-running apps that hard-exit via `TerminateProcess(self)`
    /// (bypassing Wine's `ProcessTerm` hook, e.g. `.NET` `Process.Kill()`)
    /// still persist their warm PE caches incrementally without stalling boot.
    /// Already-persisted modules are only re-checkpointed mid-run once they
    /// accumulate at least 64 new regions (avoiding write amplification on warm
    /// runs; `ProcessTerm` still persists smaller deltas on clean exit).
    pub fn take_quiescent_dirty_snapshots(
        &mut self,
        now_ns: u64,
        quiet_ns: u64,
        max_modules: usize,
    ) -> Vec<DiskSnapshot> {
        self.take_checkpoint_snapshots(now_ns, quiet_ns, max_modules, RECHECKPOINT_MIN_DELTA)
    }

    /// [`DiskCacheTable::take_quiescent_dirty_snapshots`] with any minimum delta.
    ///
    /// Strictly append-only: a module whose file this process knows byte for
    /// byte gets one segment (new regions, tombstones, unaligned RVAs) on its
    /// end; a module with nothing on disk to keep gets a fresh file. Anything
    /// else (a torn or replaced file, [`MAX_SEGMENTS`] segments, a size or
    /// tombstone limit) would need the read-merge-rewrite, so it waits for
    /// `ProcessTerm` ([`Self::take_deferred`] counts it).
    pub fn take_checkpoint_snapshots(
        &mut self,
        now_ns: u64,
        quiet_ns: u64,
        max_modules: usize,
        min_delta: usize,
    ) -> Vec<DiskSnapshot> {
        let mut out = Vec::new();
        // Limit synchronous mid-run fresh file writes (`append_at.is_none()`)
        // to 1 module per tick when `quiet_ns > 0`, while keeping up to
        // `max_modules` cheap O(delta) appends.
        let max_fresh = if quiet_ns > 0 { 1usize } else { usize::MAX };
        let mut fresh_taken = 0usize;
        for (&base, m) in self.modules.iter_mut() {
            if out.len() >= max_modules {
                break;
            }
            if !m.dirty || m.pending.is_empty() {
                continue;
            }
            // Never quiet but long unsaved: write the oldest part now.
            let stale = quiet_ns > 0
                && m.first_unsaved_ns != 0
                && now_ns.saturating_sub(m.first_unsaved_ns) >= STALE_NS;
            if now_ns.saturating_sub(m.last_dirty_ns) < quiet_ns && !stale {
                continue;
            }
            if !m.persisted_rvas.is_empty() && m.pending.len() < min_delta {
                continue;
            }
            let mut budget = if stale && now_ns.saturating_sub(m.last_dirty_ns) < quiet_ns {
                STALE_CHECKPOINT_BYTES
            } else {
                usize::MAX
            };
            let overhead = HEADER_BYTES + trailer_size(m.invalidated.len(), m.unaligned_new.len());
            let first_sz = m.pending.first_size();
            let append_at = match m.file_len {
                Some(len)
                    if m.state == LoadState::Loaded
                        && (m.segments as usize) < MAX_SEGMENTS
                        && m.invalidated.len() <= MAX_TOMBSTONES_PER_SEGMENT =>
                {
                    let avail = MAX_MODULE_CACHE_BYTES.saturating_sub(len.saturating_add(overhead));
                    if first_sz <= avail {
                        budget = budget.min(avail);
                        Some(len)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if append_at.is_none() && m.has_disk_data() {
                self.deferred += 1;
                continue;
            }
            if append_at.is_none() {
                if fresh_taken >= max_fresh {
                    continue;
                }
                fresh_taken += 1;
            }
            let mut s = Self::take_module_upto(base, m, budget, now_ns);
            s.append_at = append_at;
            s.mid_run = true;
            out.push(s);
        }
        out
    }

    /// Mid-run deferrals since the last call (`ARMOR_STATS` `ckpt_deferred`).
    pub fn take_deferred(&mut self) -> u64 {
        core::mem::take(&mut self.deferred)
    }

    /// Take every module with anything to persist (new regions, invalidated
    /// on-disk records, unaligned RVAs, or a file to compact) for the full
    /// merge, clearing `dirty` so repeated `ProcessTerm` calls do not rewrite
    /// unchanged caches.
    pub fn take_dirty_snapshots(&mut self) -> Vec<DiskSnapshot> {
        let mut out = Vec::new();
        for (&base, m) in self.modules.iter_mut() {
            let news =
                !m.pending.is_empty() || !m.invalidated.is_empty() || !m.unaligned_new.is_empty();
            if !(m.compact || (m.dirty && news)) {
                m.dirty = false;
                continue;
            }
            out.push(Self::take_module(base, m));
        }
        out
    }

    fn module_for(&mut self, base: u64, identity: &PeIdentity) -> Option<&mut ModuleDiskCache> {
        self.modules
            .get_mut(&base)
            .filter(|m| m.identity == *identity)
    }

    /// Record a finished full write: the file now holds exactly `saved`, and
    /// the first `applied_invalidations` ranges are done. Invalidations that
    /// arrived during the write are re-applied.
    pub fn commit_saved(
        &mut self,
        base: u64,
        identity: &PeIdentity,
        saved: Saved,
        applied_invalidations: usize,
    ) {
        let mut total = self.total_staged_bytes;
        let Some(m) = self.module_for(base, identity) else {
            return;
        };
        total = total.saturating_sub(m.persisted_bytes) + saved.payload_bytes;
        m.persisted_bytes = saved.payload_bytes;
        // An empty file (nothing survived) never decodes: nothing to append to.
        let one = !saved.rvas.is_empty() || !saved.unaligned.is_empty();
        m.file_len = one.then_some(saved.file_len);
        m.segments = u32::from(one);
        m.persisted_rvas = saved.rvas;
        m.unaligned_new
            .retain(|r| saved.unaligned.binary_search(r).is_err());
        m.unaligned_disk = saved.unaligned;
        let n = applied_invalidations.min(m.invalidated.len());
        m.invalidated.drain(..n);
        for &(lo, hi) in &m.invalidated {
            drop_persisted(&mut m.persisted_rvas, lo, hi);
        }
        if !m.invalidated.is_empty() || !m.unaligned_new.is_empty() {
            m.dirty = true;
        }
        self.total_staged_bytes = total;
    }

    /// A segment went on the end of the file, which is now `file_len` bytes
    /// (its regions and unaligned RVAs were marked on disk when the snapshot
    /// was taken), carrying tombstones for the first `applied_invalidations`
    /// ranges.
    pub fn commit_appended(
        &mut self,
        base: u64,
        identity: &PeIdentity,
        file_len: usize,
        applied_invalidations: usize,
    ) {
        let Some(m) = self.module_for(base, identity) else {
            return;
        };
        m.file_len = Some(file_len);
        m.segments += 1;
        let n = applied_invalidations.min(m.invalidated.len());
        m.invalidated.drain(..n);
        if !m.invalidated.is_empty() {
            m.dirty = true;
        }
    }

    /// A write failed: put the moved-out regions and unaligned RVAs back.
    /// `file_changed`: an append found the file not as this process left it,
    /// so only `ProcessTerm`'s full merge may write it now.
    pub fn restore_failed(
        &mut self,
        base: u64,
        identity: &PeIdentity,
        regions: PendingBatch,
        unaligned: Vec<u32>,
        file_changed: bool,
    ) {
        let Some(m) = self.module_for(base, identity) else {
            return;
        };
        let mut superseded = 0usize;
        for &(rva, meta) in &regions.entries {
            let sz = meta.serialized_size();
            m.persisted_bytes = m.persisted_bytes.saturating_sub(sz);
            if let Ok(i) = m.persisted_rvas.binary_search(&rva) {
                m.persisted_rvas.remove(i);
            }
            if m.pending
                .insert_raw_if_vacant(rva, meta, regions.bytes(&meta))
            {
                m.pending_bytes += sz;
            } else {
                superseded += sz;
            }
        }
        m.unaligned_disk
            .retain(|r| unaligned.binary_search(r).is_err());
        m.unaligned_new = merge_sorted(&m.unaligned_new, unaligned.into_iter());
        if file_changed {
            m.file_len = None;
        }
        m.dirty = true;
        self.total_staged_bytes = self.total_staged_bytes.saturating_sub(superseded);
    }

    /// Reset all staged/dirty/in-flight state in a forked child process so it
    /// never duplicates or corrupts parent `.armorcache` appends/checkpoints.
    /// Reset modules marked `Loaded` back to `Unloaded` after a full cache
    /// flush (e.g. ST-TSO -> MT transition) so warm `.armorcache` files can
    /// re-populate the new arena instead of cold-recompiling.
    pub fn reset_loaded_after_flush(&mut self) {
        for m in self.modules.values_mut() {
            if m.state == LoadState::Loaded {
                m.state = LoadState::Unloaded;
            }
            if let Some(le) = m.lazy_exec.take() {
                self.retired_lazy.push(le.backing);
            }
        }
    }

    pub fn reset_after_fork(&mut self) {
        self.total_staged_bytes = 0;
        self.deferred = 0;
        for m in self.modules.values_mut() {
            m.pending.clear();
            m.pending_bytes = 0;
            m.invalidated.clear();
            m.unaligned_new.clear();
            m.dirty = false;
            m.compact = false;
            m.last_dirty_ns = 0;
            m.first_unsaved_ns = 0;
            m.file_len = None;
            if m.state == LoadState::Loading {
                m.state = LoadState::Unloaded;
            }
        }
    }

    /// Queue all `Lazy` and `LazyExec` file views for unmapping outside
    /// `Cache::disk` before a `ProcessTerm` rewrite so Windows never sees an
    /// open section mapping when atomically renaming `.armorcache`.
    pub fn release_all_lazy(&mut self) {
        for m in self.modules.values_mut() {
            if let Some(lazy) = m.lazy.take() {
                self.retired_lazy.push(lazy.backing);
            }
            if let Some(le) = m.lazy_exec.take() {
                self.retired_lazy.push(le.backing);
            }
        }
    }

    /// Take retired `Lazy` / `LazyExec` views so the caller can drop (unmap)
    /// them after releasing `Cache::disk` and outside OS notification callbacks.
    pub fn take_retired_lazy(&mut self) -> Vec<Arc<CacheBuf>> {
        core::mem::take(&mut self.retired_lazy)
    }

    /// Short-lock (~30 ns) binary search + `Arc::clone` for a verified record at
    /// `rip`. Caller releases `self.disk`, runs [`verify_and_decode_record`]
    /// lock-free, and calls [`Self::record_verified_mismatch`] only on mismatch.
    pub fn lookup_verified_entry(&mut self, rip: u64, now_ns: u64) -> Option<VerifiedLookup> {
        let (&base, m) = self.modules.range_mut(..=rip).next_back()?;
        if rip < base {
            return None;
        }
        let lazy = m.lazy.as_mut()?;
        let rva = u32::try_from(rip - base).ok()?;
        let i = lazy.index.binary_search_by_key(&rva, |&(r, _)| r).ok()?;
        let off = lazy.index[i].1;
        if off == LAZY_TOMBSTONE {
            return None;
        }
        lazy.last_use_ns = now_ns.max(1);
        lazy.hits = lazy.hits.saturating_add(1);
        Some(VerifiedLookup {
            base,
            identity: m.identity,
            img_size: m.identity.size_of_image,
            rva,
            off,
            backing: Arc::clone(&lazy.backing),
        })
    }

    /// Record a lock-free verified mismatch for `(base, rva)`: tombstones the
    /// index entry in O(1), drops `rva` from `persisted_rvas`, and applies
    /// [`LAZY_FAIL_FAST_STREAK`] fail-fast retirement. Guarded by `(identity, backing)`
    /// against module unload+reload ABA.
    pub fn record_verified_mismatch(
        &mut self,
        base: u64,
        identity: &PeIdentity,
        backing: &Arc<CacheBuf>,
        rva: u32,
    ) {
        let Some(m) = self
            .modules
            .get_mut(&base)
            .filter(|m| m.identity == *identity)
        else {
            return;
        };
        if let Some(lazy) = m.lazy.as_mut() {
            if !Arc::ptr_eq(&lazy.backing, backing) {
                return;
            }
            lazy.hits = lazy.hits.saturating_sub(1);
            if let Ok(i) = lazy.index.binary_search_by_key(&rva, |&(r, _)| r)
                && lazy.index[i].1 != LAZY_TOMBSTONE
            {
                lazy.index[i].1 = LAZY_TOMBSTONE;
                lazy.live = lazy.live.saturating_sub(1);
            }
            if lazy.hits == 0 {
                lazy.miss_streak = lazy.miss_streak.saturating_add(1);
            } else {
                lazy.miss_streak = 0;
            }
            if (lazy.live == 0 || (lazy.hits == 0 && lazy.miss_streak >= LAZY_FAIL_FAST_STREAK))
                && let Some(old) = m.lazy.take()
            {
                self.retired_lazy.push(old.backing);
            }
        }
        if let Ok(pi) = m.persisted_rvas.binary_search(&rva) {
            m.persisted_rvas.remove(pi);
        }
    }

    /// Short-lock (~50 ns) demand lookup in [`LazyExec`] for `rip`: returns the
    /// target record, `Arc::clone(&backing)`, current `exec_ranges`, and up to
    /// [`LAZY_EXEC_CLUSTER_MAX`] live contiguous neighbors inside the 64 KiB
    /// guest window around `rip` (touching zero bytes of `backing`).
    ///
    /// Exact per-module invalidation is already reflected synchronously in
    /// `le.index` tombstones (via `drop_staged_in_module` / `finish_load_indexed`),
    /// `m.exec_ranges`, `m.ro_tainted`, and `m.exec_flushed`, so `LazyExec` is
    /// completely immune to process-wide `inval_log` overflow from unrelated DLLs.
    pub fn lookup_lazy_exec_cluster(&mut self, rip: u64, now_ns: u64) -> Option<LazyExecCluster> {
        let (&base, m) = self.modules.range_mut(..=rip).next_back()?;
        if rip < base || rip >= m.end {
            return None;
        }
        let le = m.lazy_exec.as_mut()?;
        let rva = u32::try_from(rip - base).ok()?;
        let idx = le.index.binary_search_by_key(&rva, |&(r, _)| r).ok()?;
        let target_off = le.index[idx].1;
        if target_off == LAZY_TOMBSTONE {
            return None;
        }
        le.last_use_ns = now_ns.max(1);
        let half = LAZY_EXEC_WINDOW / 2;
        let win_lo = rva.saturating_sub(half);
        let win_hi = rva.saturating_add(half);
        let mut neighbors = [(0u32, 0u32); LAZY_EXEC_CLUSTER_MAX];
        let mut nlen = 0usize;
        // Prefer forward neighbors first (up to 24), then backward (up to 8), then
        // fill remaining slots up to `LAZY_EXEC_CLUSTER_MAX` inside `[win_lo, win_hi)`.
        const FWD_PREF: usize = 24;
        let mut fwd = idx + 1;
        while fwd < le.index.len() && nlen < FWD_PREF {
            let (nrva, noff) = le.index[fwd];
            if nrva >= win_hi {
                break;
            }
            fwd += 1;
            if noff != LAZY_TOMBSTONE {
                neighbors[nlen] = (nrva, noff);
                nlen += 1;
            }
        }
        let mut bwd = idx;
        while bwd > 0 && nlen < LAZY_EXEC_CLUSTER_MAX {
            bwd -= 1;
            let (nrva, noff) = le.index[bwd];
            if nrva < win_lo {
                break;
            }
            if noff != LAZY_TOMBSTONE {
                neighbors[nlen] = (nrva, noff);
                nlen += 1;
            }
        }
        while fwd < le.index.len() && nlen < LAZY_EXEC_CLUSTER_MAX {
            let (nrva, noff) = le.index[fwd];
            if nrva >= win_hi {
                break;
            }
            fwd += 1;
            if noff != LAZY_TOMBSTONE {
                neighbors[nlen] = (nrva, noff);
                nlen += 1;
            }
        }
        Some(LazyExecCluster {
            base,
            identity: m.identity,
            img_size: m.identity.size_of_image,
            target_rva: rva,
            target_off,
            ro_tainted: le.ro_tainted.as_ref().map(Arc::clone),
            has_exec_flushed: !m.exec_flushed.is_empty(),
            backing: Arc::clone(&le.backing),
            exec_ranges: Arc::clone(&m.exec_ranges),
            neighbors,
            neighbors_len: nlen,
            win_lo,
            win_hi,
        })
    }

    /// Look up additional direct-exit RVAs in `base`'s [`LazyExec`] index,
    /// guarded by `(identity, backing)` against module unload+reload ABA.
    pub fn lookup_lazy_exec_rvas(
        &self,
        base: u64,
        identity: &PeIdentity,
        backing: &Arc<CacheBuf>,
        rvas: &[u32],
        out: &mut [(u32, u32); 16],
    ) -> usize {
        let Some(m) = self.modules.get(&base).filter(|m| m.identity == *identity) else {
            return 0;
        };
        let Some(le) = m
            .lazy_exec
            .as_ref()
            .filter(|le| Arc::ptr_eq(&le.backing, backing))
        else {
            return 0;
        };
        let mut len = 0usize;
        for &rva in rvas {
            if len == out.len() {
                break;
            }
            if let Ok(i) = le.index.binary_search_by_key(&rva, |&(r, _)| r) {
                let off = le.index[i].1;
                if off != LAZY_TOMBSTONE {
                    out[len] = (rva, off);
                    len += 1;
                }
            }
        }
        len
    }

    /// Whether `[target, target + MAX_GUEST)` overlaps any executable range in
    /// `(base, identity)` that was flushed or made writable, or the module is
    /// no longer registered under `(base, identity)`. Used to validate
    /// `used_ext_flags` exit targets in [`LazyExec`] without process-wide
    /// `inval_log` false positives.
    pub fn target_exec_flushed(&self, base: u64, identity: &PeIdentity, target: u64) -> bool {
        let Some(m) = self.modules.get(&base).filter(|m| m.identity == *identity) else {
            return true;
        };
        if m.exec_flushed.is_empty() {
            return false;
        }
        if target < base || target >= m.end {
            return true;
        }
        let rva_lo = (target - base) as u32;
        let rva_hi = rva_lo
            .saturating_add(MAX_GUEST as u32)
            .min(m.identity.size_of_image);
        ranges_overlap_rva(&m.exec_flushed, rva_lo, rva_hi)
    }

    /// Tombstone published / skipped-RO / rejected records in `base`'s
    /// [`LazyExec`] index after a demand cluster finishes, guarded by
    /// `(identity, backing)` against module unload+reload ABA.
    pub fn finish_lazy_exec_cluster(
        &mut self,
        base: u64,
        identity: &PeIdentity,
        backing: &Arc<CacheBuf>,
        tombstone_only: &[u32],
        rejected_rvas: &[u32],
        rejected_spans: &[(u32, u32)],
    ) {
        let Some(m) = self
            .modules
            .get_mut(&base)
            .filter(|m| m.identity == *identity)
        else {
            return;
        };
        let same_backing = m
            .lazy_exec
            .as_ref()
            .is_some_and(|le| Arc::ptr_eq(&le.backing, backing));
        if !same_backing {
            return;
        }
        if let Some(le) = m.lazy_exec.as_mut() {
            for &rva in tombstone_only.iter().chain(rejected_rvas.iter()) {
                if let Ok(i) = le.index.binary_search_by_key(&rva, |&(r, _)| r)
                    && le.index[i].1 != LAZY_TOMBSTONE
                {
                    le.index[i].1 = LAZY_TOMBSTONE;
                    le.live = le.live.saturating_sub(1);
                }
            }
            if le.live == 0
                && let Some(old) = m.lazy_exec.take()
            {
                self.retired_lazy.push(old.backing);
            }
        }
        for &rva in rejected_rvas {
            if let Ok(pi) = m.persisted_rvas.binary_search(&rva) {
                m.persisted_rvas.remove(pi);
            }
        }
        if !rejected_spans.is_empty() {
            m.invalidated.extend_from_slice(rejected_spans);
            m.dirty = true;
        }
    }

    /// Whether any module holds demand-paged [`LazyExec`] records.
    pub fn has_lazy_exec(&self) -> bool {
        self.modules.values().any(|m| m.lazy_exec.is_some())
    }

    /// Whether any retired file views are waiting to be dropped outside locks.
    pub fn has_retired_lazy(&self) -> bool {
        !self.retired_lazy.is_empty()
    }

    /// The verified record for a miss at `rip`, with its module's base, if the
    /// module's lazy store has one. The caller checks it against the live
    /// bytes and hints ([`Verify::matches`]) and reports a mismatch through
    /// [`Self::verify_failed`].
    #[cfg(test)]
    pub fn verified_candidate(&mut self, rip: u64, now_ns: u64) -> Option<(u64, DiskRegion)> {
        let (&base, m) = self.modules.range_mut(..=rip).next_back()?;
        let lazy = m.lazy.as_mut()?;
        let rva = u32::try_from(rip.checked_sub(base)?).ok()?;
        let i = lazy.index.binary_search_by_key(&rva, |&(r, _)| r).ok()?;
        let off = lazy.index[i].1;
        if off == LAZY_TOMBSTONE {
            return None;
        }
        let mut c = Cursor {
            buf: &lazy.backing,
            pos: off as usize,
        };
        let r = decode_record(&mut c, base, m.identity.size_of_image)?;
        lazy.last_use_ns = now_ns.max(1);
        lazy.hits = lazy.hits.saturating_add(1);
        Some((base, r))
    }

    /// A verified record at `rip` did not match this process (other bytes or
    /// hints): tombstone it in O(1) in the lazy store and drop it from the RVAs
    /// known on disk, so the region compiled instead is staged and replaces it.
    /// Drops the module's lazy store immediately if 64 consecutive candidates
    /// fail with zero verified hits (packed executable fail-fast).
    #[cfg(test)]
    pub fn verify_failed(&mut self, rip: u64) {
        let Some((&base, m)) = self.modules.range_mut(..=rip).next_back() else {
            return;
        };
        let Ok(rva) = u32::try_from(rip - base) else {
            return;
        };
        if let Some(lazy) = m.lazy.as_mut()
            && let Ok(i) = lazy.index.binary_search_by_key(&rva, |&(r, _)| r)
            && lazy.index[i].1 != LAZY_TOMBSTONE
        {
            lazy.index[i].1 = LAZY_TOMBSTONE;
            lazy.live = lazy.live.saturating_sub(1);
            lazy.hits = lazy.hits.saturating_sub(1);
            if lazy.hits == 0 {
                lazy.miss_streak = lazy.miss_streak.saturating_add(1);
            } else {
                lazy.miss_streak = 0;
            }
            if lazy.live == 0 || (lazy.hits == 0 && lazy.miss_streak >= LAZY_FAIL_FAST_STREAK) {
                m.lazy = None;
            }
        }
        if let Ok(i) = m.persisted_rvas.binary_search(&rva) {
            m.persisted_rvas.remove(i);
        }
    }

    /// Free the lazy stores no miss has used for `idle_ns` (a game past its
    /// boot keeps no file-sized blob). Queues views in `retired_lazy` for
    /// lock-free unmapping. Returns the bytes freed.
    pub fn release_idle_lazy(&mut self, now_ns: u64, idle_ns: u64) -> usize {
        let mut freed = 0;
        for m in self.modules.values_mut() {
            let Some(l) = m.lazy.as_mut() else {
                continue;
            };
            if l.last_use_ns == 0 {
                // Loaded since the last call: its clock starts now.
                l.last_use_ns = now_ns.max(1);
            } else if now_ns.saturating_sub(l.last_use_ns) >= idle_ns
                && let Some(old) = m.lazy.take()
            {
                freed += old.backing.len();
                self.retired_lazy.push(old.backing);
            }
        }
        freed
    }

    /// Collect mapped `Lazy` / `LazyExec` file views that have been idle for
    /// `>= 15 s` since their last demand read (never during active warm-up),
    /// so the caller can invoke `Host::advise_cold_cache` outside `Cache::disk`.
    /// When `Lazy` and `LazyExec` share one file mapping, uses the later
    /// (`max`) `last_use_ns` across both so an idle `Lazy` never pages out a
    /// backing actively read by `LazyExec` (or vice versa).
    pub fn take_cold_advise_backings(&mut self, now_ns: u64) -> Vec<Arc<CacheBuf>> {
        const COLD_ADVISE_IDLE_NS: u64 = 15_000_000_000;
        let mut out: Vec<Arc<CacheBuf>> = Vec::new();
        let mut push_unique = |b: &Arc<CacheBuf>| {
            if b.is_mapped() && !out.iter().any(|x| Arc::ptr_eq(x, b)) {
                out.push(Arc::clone(b));
            }
        };
        let now = now_ns.max(1);
        for m in self.modules.values_mut() {
            if let Some(l) = m.lazy.as_mut()
                && l.last_use_ns == 0
            {
                l.last_use_ns = now;
            }
            if let Some(le) = m.lazy_exec.as_mut()
                && le.last_use_ns == 0
            {
                le.last_use_ns = now;
            }
            match (m.lazy.as_mut(), m.lazy_exec.as_mut()) {
                (Some(l), Some(le)) if Arc::ptr_eq(&l.backing, &le.backing) => {
                    let latest_use = l.last_use_ns.max(le.last_use_ns);
                    let latest_advise = l.last_advise_ns.max(le.last_advise_ns);
                    if now_ns.saturating_sub(latest_use) >= COLD_ADVISE_IDLE_NS
                        && latest_advise < latest_use
                    {
                        l.last_advise_ns = now;
                        le.last_advise_ns = now;
                        push_unique(&l.backing);
                    }
                }
                (lazy_opt, le_opt) => {
                    if let Some(l) = lazy_opt
                        && now_ns.saturating_sub(l.last_use_ns) >= COLD_ADVISE_IDLE_NS
                        && l.last_advise_ns < l.last_use_ns
                    {
                        l.last_advise_ns = now;
                        push_unique(&l.backing);
                    }
                    if let Some(le) = le_opt
                        && now_ns.saturating_sub(le.last_use_ns) >= COLD_ADVISE_IDLE_NS
                        && le.last_advise_ns < le.last_use_ns
                    {
                        le.last_advise_ns = now;
                        push_unique(&le.backing);
                    }
                }
            }
        }
        out
    }

    /// Whether any module holds verified records waiting for a miss.
    pub fn has_lazy(&self) -> bool {
        self.modules.values().any(|m| m.lazy.is_some())
    }

    /// `(persisted_rvas, pending regions, staged payload bytes)` for `base` (tests).
    #[cfg(test)]
    pub fn module_counts(&self, base: u64) -> Option<(usize, usize, usize)> {
        self.modules
            .get(&base)
            .map(|m| (m.persisted_rvas.len(), m.pending.len(), m.bytes()))
    }

    /// `(unaligned on disk, unaligned new)` for `base` (tests).
    #[cfg(test)]
    pub fn module_unaligned(&self, base: u64) -> Option<(Vec<u32>, Vec<u32>)> {
        self.modules
            .get(&base)
            .map(|m| (m.unaligned_disk.clone(), m.unaligned_new.clone()))
    }
}

fn ranges_overlap(ranges: &[AddrRange], lo: u64, hi: u64) -> bool {
    if ranges.is_empty() || lo >= hi {
        return false;
    }
    let first = ranges.partition_point(|r| r.end <= lo);
    first < ranges.len() && ranges[first].start < hi
}

fn ranges_overlap_rva(ranges: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    if ranges.is_empty() || lo >= hi {
        return false;
    }
    let first = ranges.partition_point(|&(_, end)| end <= lo);
    first < ranges.len() && ranges[first].0 < hi
}

fn insert_merged_rva_range(ranges: &mut Vec<(u32, u32)>, mut lo: u32, mut hi: u32) {
    if lo >= hi {
        return;
    }
    let start = ranges.partition_point(|&(_, end)| end < lo);
    let mut end = start;
    while end < ranges.len() && ranges[end].0 <= hi {
        lo = lo.min(ranges[end].0);
        hi = hi.max(ranges[end].1);
        end += 1;
    }
    ranges.splice(start..end, core::iter::once((lo, hi)));
}

fn subtract_range_arc(ranges: &mut Arc<[AddrRange]>, lo: u64, hi: u64) -> bool {
    if ranges.is_empty() || lo >= hi {
        return false;
    }
    let first = ranges.partition_point(|r| r.end <= lo);
    if first >= ranges.len() || ranges[first].start >= hi {
        return false;
    }
    let mut out = Vec::with_capacity(ranges.len() + 1);
    out.extend_from_slice(&ranges[..first]);
    let mut i = first;
    while i < ranges.len() && ranges[i].start < hi {
        let r = ranges[i];
        if r.start < lo {
            out.push(AddrRange::new(r.start, lo));
        }
        if r.end > hi {
            out.push(AddrRange::new(hi, r.end));
        }
        i += 1;
    }
    out.extend_from_slice(&ranges[i..]);
    *ranges = Arc::from(out);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn invalidated_since_is_per_page_and_conservative_after_eviction() {
        let mut d = DiskCacheTable::new(0);
        let (code, data) = (0x1_0000_0000u64, 0x1_0000_1000u64);
        assert!(!d.invalidated_since(0, code, code + 8));
        // A write to the next page (an unpacker patching handlers) leaves a
        // compile of the code page free to stage; one on the page does not.
        d.note_invalidation(1, data + 0x10, data + 0x14);
        assert!(!d.invalidated_since(0, code + 0x800, code + 0x806));
        assert!(d.invalidated_since(0, data, data + 1));
        assert!(
            !d.invalidated_since(1, data, data + 1),
            "only newer ones count"
        );
        // A region that ends on the page boundary still shares the page.
        assert!(d.invalidated_since(0, code + 0xffc, code + 0x1001));
        // Evicted entries fold into one conservative floor.
        d.note_invalidation(2, code + 0x10, code + 0x11);
        for seq in 3..3 + INVAL_LOG as u64 {
            d.note_invalidation(seq, data, data + 4);
        }
        assert!(
            d.invalidated_since(1, code, code + 4),
            "the evicted code write"
        );
        assert!(!d.invalidated_since(2, code, code + 4));
        assert!(!d.invalidated_since(0, code + 0x2000, code + 0x2004));
    }

    fn sample_id(base: u64) -> PeIdentity {
        PeIdentity {
            image_base: base,
            time_date_stamp: 0x6700_1234,
            size_of_image: 0x10_000,
            checksum: 0xdead_beef,
            header_hash: 0x0123_4567_89ab_cdef,
        }
    }

    fn sample_key(base: u64) -> CacheKey {
        let mut cfg = Config::default();
        cfg.opts.policy = Policy::Proven;
        cfg.opts.avx = true;
        cfg.opts.in_region_loops = true;
        cfg.opts.indirect_ic = true;
        CacheKey::for_module(
            DEFAULT_BUILD_TAG,
            &cfg,
            HostFeatures {
                lse: true,
                lse2: true,
                lrcpc: true,
                lrcpc2: true,
                flagm: true,
                flagm2: true,
                afp: true,
                ..HostFeatures::default()
            },
            sample_id(base),
        )
    }

    fn sample_region(base: u64) -> DiskRegion {
        let c = Compiled {
            hot_len: 0,
            relocs: Vec::new(),
            code: vec![
                0x1f, 0x20, 0x03, 0xd5, // nop (0)
                0x1f, 0x20, 0x03, 0xd5, // nop (4)
                0x1f, 0x20, 0x03, 0xd5, // nop (8)
                0x1f, 0x20, 0x03, 0xd5, // nop (12)
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 8-byte literal at 16
            ],
            exits: vec![ExitSite {
                offset: 4,
                target: base + 0x1040,
            }],
            ic_sites: vec![IcSite {
                literal_offset: 16,
                branch_offset: 8,
                slow_offset: 0,
                kind: IcKind::Call,
            }],
            pcs: vec![(0, base + 0x1000), (8, base + 0x1005)],
            guest_len: 12,
            guest_insts: 2,
            spills: 0,
            relaxed: Vec::new(),
            ro_ranges: Vec::new(),
            has_jump_table: false,
            faults: vec![(0, 12)],
            sets_mxcsr: false,
            writes_gs_base: false,
            counted_chunk: false,
            counted_chunk_exit_flags: false,
            pure_x87: false,
            x87_sync: false,
            skip_l1_poll: false,
            entry_flags_live: 0x3f,
            flag_dep_targets: Vec::new(),
            extra_spans: ExtraSpans::default(),
            has_ebp_guard: false,
            has_ebp_sp_relaxed: false,
        };
        DiskRegion::from_compiled(base, 0x10_000, base + 0x1000, &c, true, true).unwrap()
    }

    #[test]
    fn roundtrip_and_key_mismatches() {
        let base = 0x1_4000_0000u64;
        let key = sample_key(base);
        let exec = [AddrRange::new(base + 0x1000, base + 0x4000)];
        let r = sample_region(base);
        let blob = encode(&key, core::slice::from_ref(&r)).expect("encode");
        let decoded = decode(&blob, &key, &exec).expect("decode");
        assert_eq!(decoded, vec![r]);

        // Every key field mismatch must reject cleanly.
        let mut k = key;
        k.build_tag ^= 1;
        assert!(decode(&blob, &k, &exec).is_none());

        let mut k = key;
        k.host_features ^= 1 << 7; // AFP bit
        assert!(decode(&blob, &k, &exec).is_none());

        let mut k = key;
        k.opts_bits ^= 1 << 6; // AVX bit
        assert!(decode(&blob, &k, &exec).is_none());

        // Strict-vec vs relaxed-vec keys must never collide in `.armorcache`.
        let mut cfg_relaxed = Config::default();
        cfg_relaxed.opts.policy = Policy::Proven;
        cfg_relaxed.opts.avx = true;
        cfg_relaxed.opts.in_region_loops = true;
        cfg_relaxed.opts.indirect_ic = true;
        cfg_relaxed.opts.relax_vector_tso = true;
        let key_relaxed = CacheKey::for_module(
            DEFAULT_BUILD_TAG,
            &cfg_relaxed,
            HostFeatures {
                lse: true,
                lse2: true,
                lrcpc: true,
                lrcpc2: true,
                flagm: true,
                flagm2: true,
                afp: true,
                ..HostFeatures::default()
            },
            sample_id(base),
        );
        assert_eq!(key.opts_bits ^ key_relaxed.opts_bits, 1 << 28);
        assert!(decode(&blob, &key_relaxed, &exec).is_none());

        let mut k = key;
        k.pe_timestamp ^= 1;
        assert!(decode(&blob, &k, &exec).is_none());

        let mut k = key;
        k.pe_size_of_image += 0x1000;
        assert!(decode(&blob, &k, &exec).is_none());

        let mut k = key;
        k.pe_checksum ^= 1;
        assert!(decode(&blob, &k, &exec).is_none());

        let mut k = key;
        k.pe_header_hash ^= 1;
        assert!(decode(&blob, &k, &exec).is_none());

        let mut k = key;
        k.module_load_base += 0x10000;
        assert!(decode(&blob, &k, &exec).is_none());

        // Exec range excluding the region rejects cleanly.
        assert!(decode(&blob, &key, &[AddrRange::new(base + 0x2000, base + 0x4000)]).is_none());
    }

    /// Inline RAS has its own key bit (31): Bet #8 turns it off by default
    /// for 32-bit code, so a 32-bit file written with it on (`478e860` and
    /// earlier, or `ARMOR_INLINE_RAS=1`) is a clean miss, never mixed in,
    /// and the same holds both ways and for 64-bit.
    #[test]
    fn inline_ras_keys_apart_both_ways() {
        let base = 0x40_0000u64;
        let exec = [AddrRange::new(base + 0x1000, base + 0x4000)];
        let host = HostFeatures::default();
        let mk = |mode: armor_core::Mode, ras: bool| {
            let mut cfg = Config::default();
            cfg.opts.mode = mode;
            cfg.opts.inline_ras = ras;
            CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, sample_id(base))
        };
        let r = sample_region(base);
        for mode in [armor_core::Mode::X86, armor_core::Mode::X64] {
            let (on, off) = (mk(mode, true), mk(mode, false));
            assert_eq!(on.opts_bits ^ off.opts_bits, 1 << 31);
            let blob_on = encode(&on, core::slice::from_ref(&r)).expect("encode");
            let blob_off = encode(&off, core::slice::from_ref(&r)).expect("encode");
            assert!(decode(&blob_on, &on, &exec).is_some());
            assert!(decode(&blob_off, &off, &exec).is_some());
            assert!(
                decode(&blob_on, &off, &exec).is_none(),
                "{mode:?} on -> off"
            );
            assert!(
                decode(&blob_off, &on, &exec).is_none(),
                "{mode:?} off -> on"
            );
            // A merge under the new key drops the old file's records.
            let m = merge_encode(&off, Some(&blob_on), &exec, &[], &[], &[]);
            assert!(m.rvas.is_empty() && decode(&m.blob, &off, &exec).is_none());
        }
        assert_ne!(
            mk(armor_core::Mode::X86, false).opts_bits,
            mk(armor_core::Mode::X64, false).opts_bits
        );
    }

    #[test]
    fn memcpy_tso_mismatch_rejects_cache_both_ways() {
        let base = 0x1_4000_0000u64;
        let exec = [AddrRange::new(base + 0x1000, base + 0x4000)];
        let host = HostFeatures {
            lse: true,
            lse2: true,
            lrcpc: true,
            lrcpc2: true,
            flagm: true,
            flagm2: true,
            afp: true,
            ..HostFeatures::default()
        };
        let mk = |memcpy: bool, vector: bool| {
            let mut cfg = Config::default();
            cfg.opts.policy = Policy::Proven;
            cfg.opts.avx = true;
            cfg.opts.relax_memcpy_tso = memcpy;
            cfg.opts.relax_vector_tso = vector;
            CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, sample_id(base))
        };
        let strict = mk(false, false);
        let relaxed = mk(true, false);
        // Own bit: no collision with relax_vector_tso (bit 28) or anything else.
        assert_eq!(strict.opts_bits ^ relaxed.opts_bits, 1 << 29);
        assert_ne!(relaxed.opts_bits, mk(false, true).opts_bits);
        assert_eq!(
            mk(true, true).opts_bits,
            strict.opts_bits | (1 << 28) | (1 << 29)
        );

        // `/volatileMetadata` relaxation has its own bit too: caches built
        // with and without it never mix.
        let mut cfg = Config::default();
        cfg.opts.policy = Policy::Proven;
        cfg.opts.avx = true;
        cfg.volatile_metadata = true;
        let vmeta = CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, sample_id(base));
        assert_eq!(strict.opts_bits ^ vmeta.opts_bits, 1 << 30);

        // `ARMOR_PDATA=whole` proofs key apart from the default model's, and
        // only when `.pdata` proofs are on at all.
        let mut cfg = Config::default();
        cfg.opts.policy = Policy::Proven;
        cfg.opts.avx = true;
        cfg.pdata_hints = true;
        let flow = CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, sample_id(base));
        cfg.pdata_whole = true;
        let whole = CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, sample_id(base));
        assert_eq!(flow.opts_bits, whole.opts_bits);
        assert_eq!(flow.host_features ^ whole.host_features, 1 << 15);
        cfg.pdata_hints = false;
        let off = CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, sample_id(base));
        assert_eq!(off.host_features, strict.host_features);

        let r = sample_region(base);
        let blob_strict = encode(&strict, core::slice::from_ref(&r)).expect("encode");
        let blob_relaxed = encode(&relaxed, core::slice::from_ref(&r)).expect("encode");
        assert!(decode(&blob_strict, &strict, &exec).is_some());
        assert!(decode(&blob_relaxed, &relaxed, &exec).is_some());
        assert!(decode(&blob_strict, &relaxed, &exec).is_none());
        assert!(decode(&blob_relaxed, &strict, &exec).is_none());
    }

    #[test]
    fn crypto_feature_mismatches_reject_cache() {
        let base = 0x1_4000_0000u64;
        let exec = [AddrRange::new(base + 0x1000, base + 0x4000)];
        let id = sample_id(base);
        let r = sample_region(base);

        let mk_key = |host: HostFeatures, opts_crypto: (bool, bool, bool)| {
            let mut cfg = Config::default();
            cfg.opts.features = host.to_core();
            cfg.opts.features.aes = opts_crypto.0;
            cfg.opts.features.pmull = opts_crypto.1;
            cfg.opts.features.sha = opts_crypto.2;
            CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host, id)
        };

        let host_all = HostFeatures {
            lse: true,
            lse2: true,
            lrcpc: true,
            lrcpc2: true,
            flagm: true,
            flagm2: true,
            afp: true,
            aes: true,
            pmull: true,
            sha: true,
            page_size: 4096,
            ..HostFeatures::default()
        };
        let key_all = mk_key(host_all, (true, true, true));
        let blob_all = encode(&key_all, core::slice::from_ref(&r)).expect("encode");
        assert_eq!(decode(&blob_all, &key_all, &exec), Some(vec![r.clone()]));

        // Dropping any single crypto bit on the host or in options must reject.
        let cases: [(HostFeatures, (bool, bool, bool), u32); 6] = [
            (
                HostFeatures {
                    aes: false,
                    ..host_all
                },
                (true, true, true),
                1 << 12,
            ),
            (
                HostFeatures {
                    pmull: false,
                    ..host_all
                },
                (true, true, true),
                1 << 13,
            ),
            (
                HostFeatures {
                    sha: false,
                    ..host_all
                },
                (true, true, true),
                1 << 14,
            ),
            (host_all, (false, true, true), 1 << 12),
            (host_all, (true, false, true), 1 << 13),
            (host_all, (true, true, false), 1 << 14),
        ];
        for (h, oc, bit) in cases {
            let k = mk_key(h, oc);
            assert_eq!(key_all.host_features ^ k.host_features, bit);
            assert!(decode(&blob_all, &k, &exec).is_none());
        }

        // Reverse: cache built without crypto must reject on a crypto-enabled host.
        let host_none = HostFeatures {
            aes: false,
            pmull: false,
            sha: false,
            ..host_all
        };
        let key_none = mk_key(host_none, (false, false, false));
        let blob_none = encode(&key_none, core::slice::from_ref(&r)).expect("encode");
        assert!(decode(&blob_none, &key_all, &exec).is_none());
        assert!(decode(&blob_none, &mk_key(host_all, (true, false, false)), &exec).is_none());
        assert!(decode(&blob_none, &mk_key(host_all, (false, true, false)), &exec).is_none());
        assert!(decode(&blob_none, &mk_key(host_all, (false, false, true)), &exec).is_none());
    }

    #[test]
    fn split_regions_round_trip_and_bad_splits_miss() {
        let base = 0x1_4000_0000u64;
        let key = sample_key(base);
        let exec = [AddrRange::new(base + 0x1000, base + 0x4000)];
        // mov rax,[rbx]; xor rdx,rdx; div rcx (#DE trap: a cold side-exit); ret
        let code = [0x48, 0x8b, 0x03, 0x48, 0x31, 0xd2, 0x48, 0xf7, 0xf1, 0xc3];
        let c =
            armor_core::translate(&code, base + 0x1000, &armor_core::Options::default()).unwrap();
        assert!(c.hot_len > 0 && !c.relocs.is_empty());
        let r = DiskRegion::from_compiled(base, 0x1_0000, base + 0x1000, &c, false, false).unwrap();
        let blob = encode(&key, core::slice::from_ref(&r)).unwrap();
        let back = decode(&blob, &key, &exec).unwrap();
        assert_eq!(back, vec![r.clone()]);
        let c2 = back[0].to_compiled(base);
        assert_eq!(
            (c2.hot_len, &c2.relocs, &c2.code),
            (c.hot_len, &c.relocs, &c.code)
        );
        // Version-3 and version-8 files miss cleanly (no panic, gracefully ignored).
        for old_ver in [3u32, 8u32] {
            let mut old = blob.clone();
            old[8..12].copy_from_slice(&old_ver.to_le_bytes());
            assert!(decode(&old, &key, &exec).is_none());
            assert!(
                index_module(CacheBuf::from_vec(old), &key, &exec, &exec).is_none(),
                "v{old_ver} must miss cleanly in index_module"
            );
        }
        // Inconsistent splits miss, even with a valid hash.
        let forged = |f: &dyn Fn(&mut DiskRegion)| {
            let mut bad = r.clone();
            f(&mut bad);
            decode(&encode(&key, &[bad]).unwrap(), &key, &exec)
        };
        assert!(forged(&|_| {}).is_some());
        assert!(forged(&|b| b.hot_len = b.code.len() as u32).is_none());
        assert!(forged(&|b| b.hot_len += 2).is_none());
        assert!(forged(&|b| b.hot_len = 0).is_none());
        assert!(forged(&|b| b.relocs.push(b.code.len() as u32)).is_none());
        assert!(forged(&|b| b.relocs.insert(0, b.relocs[0])).is_none());
        assert!(forged(&|b| b.relocs[0] |= 2).is_none());
    }

    /// A record whose page left `exec_ranges` (made writable before this
    /// process's first miss in the module) is skipped and reported; the
    /// rest of the file still loads, in a one-segment file and in a cold
    /// run's shape (fresh checkpoint plus an appended segment). Before
    /// 2026-12-12 either file decoded to `None`: `disk_loaded=0`.
    #[test]
    fn records_outside_exec_ranges_are_skipped_not_fatal() {
        let base = 0x1_4000_0000u64;
        let key = sample_key(base);
        let r1 = sample_region(base);
        let mut r2 = r1.clone();
        r2.rip_rva += 0x1000;
        for pc in &mut r2.pcs {
            pc.1 += 0x1000;
        }
        let span2 = (r2.rip_rva, r2.rip_rva + u32::from(r2.guest_len));
        let all = [AddrRange::new(base + 0x1000, base + 0x4000)];
        // Page 0x2000 went writable: `taint_writable_range` cut it out.
        let tainted = [
            AddrRange::new(base + 0x1000, base + 0x2000),
            AddrRange::new(base + 0x3000, base + 0x4000),
        ];
        let one = encode(&key, &[r1.clone(), r2.clone()]).unwrap();
        let (seg, n) = encode_segment(&key, &all, core::slice::from_ref(&r2), &[], &[]).unwrap();
        assert_eq!(n, 1);
        let mut two = encode(&key, core::slice::from_ref(&r1)).unwrap();
        two.extend_from_slice(&seg);
        for blob in [&one, &two] {
            let d = decode_module(blob, &key, &all, &all).unwrap();
            assert_eq!(d.regions, vec![r1.clone(), r2.clone()]);
            assert!(d.outside.is_empty());
            let d = decode_module(blob, &key, &tainted, &tainted).expect("the rest still loads");
            assert_eq!(d.regions, vec![r1.clone()]);
            assert_eq!(d.outside, vec![span2]);
            assert_eq!(d.layout.appendable_len, Some(blob.len()));
        }
        // Nothing left inside: a miss, as before.
        let only_page1 = [AddrRange::new(base + 0x3000, base + 0x4000)];
        assert!(decode_module(&one, &key, &only_page1, &only_page1).is_none());
        // The next full write drops the skipped record.
        let m = merge_encode(&key, Some(&one), &tainted, &[span2], &[], &[]);
        assert_eq!(m.rvas, vec![r1.rip_rva]);
    }

    #[test]
    fn rejects_corrupt_and_truncated_blobs_without_panic() {
        let base = 0x1_4000_0000u64;
        let key = sample_key(base);
        let exec = [AddrRange::new(base + 0x1000, base + 0x4000)];
        let blob = encode(&key, &[sample_region(base)]).expect("encode");

        // Every prefix truncation fails cleanly.
        for cut in 0..blob.len() {
            assert!(decode(&blob[..cut], &key, &exec).is_none());
        }
        // Trailing garbage is a cut-short appended segment: the valid first
        // segment loads, and nothing may be appended after it.
        let mut extra = blob.clone();
        extra.push(0);
        let (r, layout) = decode_with_layout(&extra, &key, &exec).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(layout.appendable_len, None);

        // Single bit flip anywhere in header or payload fails cleanly.
        for i in 0..blob.len() {
            let mut bad = blob.clone();
            bad[i] ^= 0x80;
            assert!(decode(&bad, &key, &exec).is_none(), "byte {i} accepted");
        }

        // Valid hash over malformed payload (out-of-bounds exit offset) still rejected.
        let mut forged = blob.clone();
        // Flip exit offset high byte and recompute payload hash.
        let exit_off_pos = HEADER_BYTES + RECORD_HEADER + 24; // after header + rec hdr + 24-byte code
        forged[exit_off_pos + 3] = 0x7f;
        let h = u64::from(crate::crc32c::crc32c(&forged[HEADER_BYTES..]));
        forged[72..80].copy_from_slice(&h.to_le_bytes());
        assert!(decode(&forged, &key, &exec).is_none());
    }

    #[test]
    fn filename_is_stable_ascii_and_distinct() {
        let id1 = sample_id(0x1_4000_0000);
        let id2 = sample_id(0x1_5000_0000);
        let n1 = cache_filename(&id1, 0);
        let n2 = cache_filename(&id2, 0);
        assert!(n1.starts_with("m_") && n1.ends_with(".armorcache") && n1.len() == 29);
        assert_ne!(n1, n2);
        assert_eq!(n1, cache_filename(&id1, 0));
    }

    /// Two configurations of one module (here `ARMOR_STACK_TSO=1` vs the
    /// default, cache key bit 17) never share a file, so an A/B launch
    /// cannot overwrite the other arm's cache; a rebuild (`build_tag`) keeps
    /// the name and replaces the old build's file.
    #[test]
    fn filename_separates_configurations_but_not_builds() {
        use crate::host::HostFeatures;
        let id = sample_id(0x1_4000_0000);
        let name = |tag: u64, relax: bool| {
            let mut cfg = Config::default();
            cfg.opts.policy = Policy::Proven;
            cfg.opts.relax_stack_tso = relax;
            let key = CacheKey::for_module(tag, &cfg, HostFeatures::default(), id);
            cache_filename(&id, key.config())
        };
        assert_ne!(
            name(DEFAULT_BUILD_TAG, false),
            name(DEFAULT_BUILD_TAG, true)
        );
        assert_eq!(
            name(DEFAULT_BUILD_TAG, true),
            name(DEFAULT_BUILD_TAG ^ 1, true)
        );
        // The table names its modules' files with its own configuration.
        let mut cfg = Config::default();
        cfg.opts.relax_stack_tso = true;
        let key = CacheKey::for_module(1, &cfg, HostFeatures::default(), id);
        let mut tbl = DiskCacheTable::new(key.config());
        tbl.register_module(
            id,
            id.image_base + 0x10_000,
            vec![AddrRange::new(
                id.image_base + 0x1000,
                id.image_base + 0x8000,
            )],
        );
        let claim = tbl.begin_load_for_pc(id.image_base + 0x1000);
        let (_, _, Some((_, fname, _, _, _))) = claim.expect("registered") else {
            panic!("load claim");
        };
        assert_eq!(fname, cache_filename(&id, key.config()));
    }

    #[test]
    fn quiescent_snapshots_only_emit_quiet_dirty_modules() {
        let mut tbl = DiskCacheTable::default();
        let base_a = 0x1_4000_0000u64;
        let base_b = 0x1_5000_0000u64;
        let id_a = sample_id(base_a);
        let id_b = sample_id(base_b);
        tbl.register_module(
            id_a,
            base_a + 0x10_000,
            vec![AddrRange::new(base_a + 0x1000, base_a + 0x8000)],
        );
        tbl.register_module(
            id_b,
            base_b + 0x10_000,
            vec![AddrRange::new(base_b + 0x1000, base_b + 0x8000)],
        );
        // A compile tries the module's file first: both found none.
        tbl.finish_load(base_a, Vec::new(), Vec::new(), None, Vec::new());
        tbl.finish_load(base_b, Vec::new(), Vec::new(), None, Vec::new());

        let comp = |rip: u64| Compiled {
            hot_len: 0,
            relocs: Vec::new(),
            code: vec![0x1f, 0x20, 0x03, 0xd5],
            guest_len: 4,
            guest_insts: 1,
            exits: Vec::new(),
            ic_sites: Vec::new(),
            pcs: vec![(0, rip)],
            faults: Vec::new(),
            sets_mxcsr: false,
            writes_gs_base: false,
            counted_chunk: false,
            counted_chunk_exit_flags: false,
            pure_x87: false,
            x87_sync: false,
            skip_l1_poll: false,
            entry_flags_live: 0x3f,
            flag_dep_targets: Vec::new(),
            extra_spans: ExtraSpans::default(),
            has_jump_table: false,
            has_ebp_guard: false,
            has_ebp_sp_relaxed: false,
            relaxed: Vec::new(),
            ro_ranges: Vec::new(),
            spills: 0,
        };
        tbl.record_compiled(
            base_a + 0x1000,
            &comp(base_a + 0x1000),
            false,
            false,
            false,
            1_000,
        );
        tbl.record_compiled(
            base_b + 0x1000,
            &comp(base_b + 0x1000),
            false,
            false,
            false,
            4_500,
        );

        // At t=5000 with quiet=3000, only module A (age 4000) is quiet; module B (age 500) waits.
        let s1 = tbl.take_quiescent_dirty_snapshots(5_000, 3_000, 8);
        assert_eq!(s1.len(), 1);
        assert_eq!(s1[0].identity.image_base, base_a);

        // Repeated call at t=6000 emits neither (A is clean, B is still < 3000 old).
        assert!(
            tbl.take_quiescent_dirty_snapshots(6_000, 3_000, 8)
                .is_empty()
        );

        // At t=8000, B is now quiet (age 3500) and emitted once.
        let s2 = tbl.take_quiescent_dirty_snapshots(8_000, 3_000, 8);
        assert_eq!(s2.len(), 1);
        assert_eq!(s2[0].identity.image_base, base_b);

        // A small trickle (< 64 new regions) into already-saved A does not trigger
        // mid-run write amplification, but `ProcessTerm` (`take_dirty_snapshots`) saves it.
        tbl.record_compiled(
            base_a + 0x1010,
            &comp(base_a + 0x1010),
            false,
            false,
            false,
            9_000,
        );
        assert!(
            tbl.take_quiescent_dirty_snapshots(20_000, 3_000, 8)
                .is_empty()
        );
        let s3 = tbl.take_dirty_snapshots();
        assert_eq!(s3.len(), 1);
        assert_eq!(s3[0].identity.image_base, base_a);
        // Only the delta moves out; the first region is already persisted.
        assert_eq!(s3[0].pending.len(), 1);
        assert!(s3[0].read_existing);
        assert!(tbl.take_dirty_snapshots().is_empty());
    }

    const MOD_BASE: u64 = 0x1_4000_0000;

    fn exec_of(base: u64) -> Vec<AddrRange> {
        vec![AddrRange::new(base + 0x1000, base + 0x8000)]
    }

    fn nop_compiled(rip: u64) -> Compiled {
        Compiled {
            code: vec![0x1f, 0x20, 0x03, 0xd5],
            hot_len: 0,
            relocs: Vec::new(),
            guest_len: 4,
            guest_insts: 1,
            exits: Vec::new(),
            ic_sites: Vec::new(),
            pcs: vec![(0, rip)],
            faults: Vec::new(),
            sets_mxcsr: false,
            writes_gs_base: false,
            counted_chunk: false,
            counted_chunk_exit_flags: false,
            pure_x87: false,
            x87_sync: false,
            skip_l1_poll: false,
            entry_flags_live: 0x3f,
            flag_dep_targets: Vec::new(),
            extra_spans: ExtraSpans::default(),
            has_jump_table: false,
            has_ebp_guard: false,
            has_ebp_sp_relaxed: false,
            relaxed: Vec::new(),
            ro_ranges: Vec::new(),
            spills: 0,
        }
    }

    fn nop_region(base: u64, rva: u32) -> DiskRegion {
        let rip = base + rva as u64;
        DiskRegion::from_compiled(base, 0x10_000, rip, &nop_compiled(rip), false, false).unwrap()
    }

    fn table_with_module() -> DiskCacheTable {
        let mut tbl = DiskCacheTable::default();
        tbl.register_module(sample_id(MOD_BASE), MOD_BASE + 0x10_000, exec_of(MOD_BASE));
        tbl
    }

    fn rvas_in(blob: &[u8]) -> Vec<u32> {
        let mut v: Vec<u32> = decode(blob, &sample_key(MOD_BASE), &exec_of(MOD_BASE))
            .expect("decode")
            .iter()
            .map(|r| r.rip_rva)
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn finish_load_keeps_zero_payloads_and_blocks_restaging() {
        let mut tbl = table_with_module();
        let loaded: Vec<DiskRegion> = [0x1000, 0x1010, 0x1020]
            .iter()
            .map(|&rva| nop_region(MOD_BASE, rva))
            .collect();
        let bytes: usize = loaded.iter().map(DiskRegion::serialized_size).sum();
        tbl.finish_load(MOD_BASE, loaded, Vec::new(), None, Vec::new());
        // Three RVAs remembered, zero `DiskRegion` payloads in RAM.
        assert_eq!(tbl.module_counts(MOD_BASE), Some((3, 0, bytes)));
        // Recompiling an on-disk region must not stage a duplicate.
        tbl.record_compiled(
            MOD_BASE + 0x1010,
            &nop_compiled(MOD_BASE + 0x1010),
            false,
            false,
            false,
            1,
        );
        assert_eq!(tbl.module_counts(MOD_BASE), Some((3, 0, bytes)));
        // Clean warm run: nothing to write.
        assert!(tbl.take_dirty_snapshots().is_empty());
    }

    #[test]
    fn incremental_checkpoint_merges_delta_and_drops_pending() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let old = encode(
            &key,
            &[nop_region(MOD_BASE, 0x1000), nop_region(MOD_BASE, 0x1010)],
        )
        .unwrap();

        let mut tbl = table_with_module();
        let loaded = decode(&old, &key, &exec).unwrap();
        tbl.finish_load(MOD_BASE, loaded, Vec::new(), None, Vec::new());
        tbl.record_compiled(
            MOD_BASE + 0x1020,
            &nop_compiled(MOD_BASE + 0x1020),
            false,
            false,
            false,
            1,
        );
        tbl.record_compiled(
            MOD_BASE + 0x1030,
            &nop_compiled(MOD_BASE + 0x1030),
            false,
            false,
            false,
            1,
        );
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 2);

        let mut snaps = tbl.take_dirty_snapshots();
        assert_eq!(snaps.len(), 1);
        let snap = snaps.pop().unwrap();
        assert!(snap.read_existing);
        assert_eq!(snap.pending.len(), 2);
        // Pending moved out at once; its RVAs count as persisted during the write.
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().0, 4);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 0);

        let m = merge_encode_packed(
            &key,
            Some(&old),
            &snap.exec_ranges,
            &snap.invalidated,
            &snap.pending,
            &[],
        );
        assert_eq!(m.rvas, vec![0x1000, 0x1010, 0x1020, 0x1030]);
        assert_eq!(rvas_in(&m.blob), m.rvas);
        assert_eq!(m.payload_bytes, m.blob.len() - HEADER_BYTES);
        tbl.commit_saved(MOD_BASE, &snap.identity, m.saved(), 0);
        assert_eq!(tbl.module_counts(MOD_BASE), Some((4, 0, m.payload_bytes)));
        assert!(tbl.take_dirty_snapshots().is_empty());

        // Second warm load of the merged file restores every region.
        let mut tbl2 = table_with_module();
        let warm = decode(&m.blob, &key, &exec).unwrap();
        assert_eq!(warm.len(), 4);
        tbl2.finish_load(MOD_BASE, warm, Vec::new(), None, Vec::new());
        assert_eq!(tbl2.module_counts(MOD_BASE).unwrap().0, 4);

        // Cold module (load found nothing) skips reading the old file.
        let mut cold = table_with_module();
        cold.finish_load(MOD_BASE, Vec::new(), Vec::new(), None, Vec::new());
        cold.record_compiled(
            MOD_BASE + 0x1000,
            &nop_compiled(MOD_BASE + 0x1000),
            false,
            false,
            false,
            1,
        );
        assert!(!cold.take_dirty_snapshots()[0].read_existing);
    }

    /// SMC invalidations drop exactly the staged regions a full scan would
    /// (regions start up to `MAX_GUEST` bytes before the range), looking only
    /// at RVAs that can reach it.
    #[test]
    fn staged_drops_match_a_full_scan() {
        let mut tbl = table_with_module();
        let mut model: Vec<(u32, u32)> = Vec::new();
        for i in 0..200u32 {
            let rva = 0x1000 + 29 * i;
            let len = 1 + (i * 97) % MAX_GUEST as u32;
            if rva + len > 0x8000 {
                continue;
            }
            let rip = MOD_BASE + rva as u64;
            let mut c = nop_compiled(rip);
            c.guest_len = len as u64;
            tbl.record_compiled(rip, &c, false, false, false, 1);
            model.push((rva, len));
        }
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, model.len());
        let ranges: [(u64, u64); 6] = [
            (0x1400, 0x1401), // one byte, inside long regions that start earlier
            (0x0, 0x1000),    // below every region
            (0x1b00, 0x1c40),
            (0x2400, 0x2404),
            (0x7fff, 0x9000), // past the last region's start
            (0x1000, 0x1001),
        ];
        for (lo, hi) in ranges {
            tbl.remove_staged_range(MOD_BASE + lo, MOD_BASE + hi);
            model.retain(|&(rva, len)| !(rva as u64 + len as u64 > lo && (rva as u64) < hi));
            let left: Vec<u32> = tbl.modules[&MOD_BASE]
                .pending
                .entries
                .keys()
                .copied()
                .collect();
            let want: Vec<u32> = model.iter().map(|&(rva, _)| rva).collect();
            assert_eq!(left, want, "after dropping [{lo:#x}, {hi:#x})");
        }
        // Byte accounting follows the drops.
        let bytes: usize = tbl.modules[&MOD_BASE]
            .pending
            .entries
            .values()
            .map(PendingMeta::serialized_size)
            .sum();
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().2, bytes);
        assert_eq!(tbl.total_staged_bytes, bytes);
    }

    #[test]
    fn invalidated_disk_regions_never_resurrect() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let old = encode(
            &key,
            &[nop_region(MOD_BASE, 0x1000), nop_region(MOD_BASE, 0x2000)],
        )
        .unwrap();
        let mut tbl = table_with_module();
        tbl.finish_load(
            MOD_BASE,
            decode(&old, &key, &exec).unwrap(),
            Vec::new(),
            None,
            Vec::new(),
        );

        // SMC write into the region at 0x2000.
        tbl.remove_staged_range(MOD_BASE + 0x2002, MOD_BASE + 0x2003);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().0, 1);
        let snap = tbl
            .take_dirty_snapshots()
            .pop()
            .expect("invalidation dirties");
        assert_eq!(snap.invalidated, vec![(0x2002, 0x2003)]);
        assert!(snap.pending.is_empty());
        let m = merge_encode_packed(
            &key,
            Some(&old),
            &snap.exec_ranges,
            &snap.invalidated,
            &snap.pending,
            &[],
        );
        assert_eq!(rvas_in(&m.blob), vec![0x1000]);
        tbl.commit_saved(MOD_BASE, &snap.identity, m.saved(), snap.invalidated.len());
        assert!(tbl.take_dirty_snapshots().is_empty());

        // A fresh compile of the same RVA after the write is staged and wins.
        tbl.record_compiled(
            MOD_BASE + 0x2000,
            &nop_compiled(MOD_BASE + 0x2000),
            false,
            false,
            false,
            1,
        );
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 1);

        // Tainted pages (now writable) drop on-disk records via `exec_ranges` too.
        let mut t2 = table_with_module();
        t2.finish_load(
            MOD_BASE,
            decode(&old, &key, &exec).unwrap(),
            Vec::new(),
            None,
            Vec::new(),
        );
        t2.taint_writable_range(MOD_BASE + 0x2000, MOD_BASE + 0x2001);
        let snap = t2.take_dirty_snapshots().pop().unwrap();
        let m = merge_encode_packed(&key, Some(&old), &snap.exec_ranges, &[], &snap.pending, &[]);
        assert_eq!(m.rvas, vec![0x1000]);

        // Everything invalidated: header-only image that decodes as a miss.
        let m = merge_encode(&key, Some(&old), &exec, &[(0x1000, 0x3000)], &[], &[]);
        assert!(m.rvas.is_empty());
        assert_eq!(m.blob.len(), HEADER_BYTES + 8);
        assert!(decode(&m.blob, &key, &exec).is_none());
    }

    #[test]
    fn invalidation_during_write_and_failed_write_are_kept() {
        let mut tbl = table_with_module();
        tbl.finish_load(MOD_BASE, Vec::new(), Vec::new(), None, Vec::new());
        tbl.record_compiled(
            MOD_BASE + 0x1000,
            &nop_compiled(MOD_BASE + 0x1000),
            false,
            false,
            false,
            1,
        );
        tbl.record_compiled(
            MOD_BASE + 0x3000,
            &nop_compiled(MOD_BASE + 0x3000),
            false,
            false,
            false,
            1,
        );
        let snap = tbl.take_dirty_snapshots().pop().unwrap();
        // Invalidation lands while the write is in flight.
        tbl.remove_staged_range(MOD_BASE + 0x3000, MOD_BASE + 0x3001);
        let key = sample_key(MOD_BASE);
        let m = merge_encode_packed(
            &key,
            None,
            &snap.exec_ranges,
            &snap.invalidated,
            &snap.pending,
            &[],
        );
        tbl.commit_saved(MOD_BASE, &snap.identity, m.saved(), snap.invalidated.len());
        // The late range survives the commit and forces another rewrite.
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().0, 1);
        let again = tbl
            .take_dirty_snapshots()
            .pop()
            .expect("late invalidation pending");
        assert_eq!(again.invalidated, vec![(0x3000, 0x3001)]);
        let m2 = merge_encode(
            &key,
            Some(&m.blob),
            &again.exec_ranges,
            &again.invalidated,
            &[],
            &[],
        );
        assert_eq!(m2.rvas, vec![0x1000]);

        // Failed write: regions return to `pending` and stay dirty.
        let mut t2 = table_with_module();
        t2.finish_load(MOD_BASE, Vec::new(), Vec::new(), None, Vec::new());
        t2.record_compiled(
            MOD_BASE + 0x1000,
            &nop_compiled(MOD_BASE + 0x1000),
            false,
            false,
            false,
            1,
        );
        let before = t2.module_counts(MOD_BASE).unwrap();
        let snap = t2.take_dirty_snapshots().pop().unwrap();
        t2.restore_failed(MOD_BASE, &snap.identity, snap.pending, Vec::new(), false);
        assert_eq!(t2.module_counts(MOD_BASE), Some((0, 1, before.2)));
        assert_eq!(t2.take_dirty_snapshots().len(), 1);
    }

    /// A region at `rva` whose code differs from [`nop_region`]'s (`brk #n`).
    fn marked_region(base: u64, rva: u32, n: u8) -> DiskRegion {
        let mut r = nop_region(base, rva);
        r.code = vec![n, 0x00, 0x20, 0xd4];
        r
    }

    #[test]
    fn appended_segments_load_and_a_later_record_wins() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let base = encode(
            &key,
            &[nop_region(MOD_BASE, 0x1000), nop_region(MOD_BASE, 0x1010)],
        )
        .unwrap();
        // A segment outside `exec_ranges` keeps only what is inside.
        let (seg, n) = encode_segment(
            &key,
            &exec,
            &[
                marked_region(MOD_BASE, 0x1010, 7),
                nop_region(MOD_BASE, 0x1020),
                nop_region(MOD_BASE, 0x9000),
            ],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(n, 2);
        let mut file = base.clone();
        file.extend_from_slice(&seg);
        let (regions, layout) = decode_with_layout(&file, &key, &exec).unwrap();
        let mut got: Vec<(u32, u8)> = regions.iter().map(|r| (r.rip_rva, r.code[0])).collect();
        got.sort_unstable();
        assert_eq!(got, vec![(0x1000, 0x1f), (0x1010, 7), (0x1020, 0x1f)]);
        assert_eq!(
            layout,
            Layout {
                segments: 2,
                appendable_len: Some(file.len()),
            }
        );
        // The full merge compacts it back into one segment, latest record kept.
        let m = merge_encode(&key, Some(&file), &exec, &[], &[], &[]);
        assert_eq!(m.rvas, vec![0x1000, 0x1010, 0x1020]);
        let (again, l2) = decode_with_layout(&m.blob, &key, &exec).unwrap();
        assert_eq!(l2.segments, 1);
        assert!(again.iter().any(|r| r.rip_rva == 0x1010 && r.code[0] == 7));
        // Nothing left to write: no segment.
        assert!(encode_segment(&key, &exec, &[nop_region(MOD_BASE, 0x9000)], &[], &[]).is_none());
    }

    #[test]
    fn a_cut_short_or_foreign_segment_ends_the_file() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let base = encode(&key, &[nop_region(MOD_BASE, 0x1000)]).unwrap();
        let (seg, _) =
            encode_segment(&key, &exec, &[nop_region(MOD_BASE, 0x1020)], &[], &[]).unwrap();
        for cut in [1, HEADER_BYTES - 1, HEADER_BYTES, seg.len() - 1] {
            let mut file = base.clone();
            file.extend_from_slice(&seg[..cut]);
            let (regions, layout) = decode_with_layout(&file, &key, &exec).unwrap();
            assert_eq!(regions.len(), 1, "cut {cut}");
            assert_eq!(layout.segments, 1);
            assert_eq!(layout.appendable_len, None, "no append after a torn tail");
            // The full merge drops the torn tail.
            let m = merge_encode(&key, Some(&file), &exec, &[], &[], &[]);
            assert_eq!(m.rvas, vec![0x1000]);
        }
        // A segment written under another key (another build) ends the file too.
        let mut other = key;
        other.build_tag ^= 1;
        let mut file = base.clone();
        file.extend_from_slice(&encode(&other, &[nop_region(MOD_BASE, 0x1020)]).unwrap());
        let (regions, layout) = decode_with_layout(&file, &key, &exec).unwrap();
        assert_eq!((regions.len(), layout.appendable_len), (1, None));
        // A bad first segment is a miss, whatever follows.
        let mut bad = base.clone();
        bad[HEADER_BYTES] ^= 1;
        bad.extend_from_slice(&seg);
        assert!(decode(&bad, &key, &exec).is_none());
        assert!(
            merge_encode(&key, Some(&bad), &exec, &[], &[], &[])
                .rvas
                .is_empty()
        );
    }

    #[test]
    fn quiet_checkpoints_append_only_to_a_file_known_byte_for_byte() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let old = encode(&key, &[nop_region(MOD_BASE, 0x1000)]).unwrap();
        let stage = |tbl: &mut DiskCacheTable, from: u32, n: u32| {
            for i in 0..n {
                let rip = MOD_BASE + (from + 0x10 * i) as u64;
                tbl.record_compiled(rip, &nop_compiled(rip), false, false, false, 1);
            }
        };
        let quiet = |tbl: &mut DiskCacheTable| tbl.take_quiescent_dirty_snapshots(10, 5, 8);

        // Loaded whole: the checkpoint appends at the file's end.
        let mut tbl = table_with_module();
        let (loaded, layout) = decode_with_layout(&old, &key, &exec).unwrap();
        tbl.finish_load(MOD_BASE, loaded, Vec::new(), Some(layout), Vec::new());
        stage(&mut tbl, 0x2000, 64);
        let snap = quiet(&mut tbl).pop().unwrap();
        assert_eq!(snap.append_at, Some(old.len()));
        let (seg, n) =
            encode_segment_packed(&key, &snap.exec_ranges, &snap.pending, &[], &[]).unwrap();
        assert_eq!(n, 64);
        tbl.commit_appended(MOD_BASE, &snap.identity, old.len() + seg.len(), 0);
        let mut file = old.clone();
        file.extend_from_slice(&seg);
        assert_eq!(rvas_in(&file).len(), 65);
        // The next one appends after it; `ProcessTerm` never appends.
        stage(&mut tbl, 0x3000, 64);
        assert_eq!(quiet(&mut tbl).pop().unwrap().append_at, Some(file.len()));
        stage(&mut tbl, 0x4000, 1);
        assert_eq!(tbl.take_dirty_snapshots().pop().unwrap().append_at, None);

        // After a torn tail, never rewritten mid-run: deferred to
        // `ProcessTerm`, which compacts it even with nothing new.
        let mut torn = old.clone();
        torn.extend_from_slice(&seg[..10]);
        let mut t2 = table_with_module();
        let (loaded, layout) = decode_with_layout(&torn, &key, &exec).unwrap();
        t2.finish_load(MOD_BASE, loaded, Vec::new(), Some(layout), Vec::new());
        stage(&mut t2, 0x2000, 64);
        assert!(quiet(&mut t2).is_empty());
        assert_eq!(t2.take_deferred(), 1);
        assert_eq!(t2.module_counts(MOD_BASE).unwrap().1, 64, "pending kept");
        let full = t2.take_dirty_snapshots().pop().unwrap();
        assert!(full.read_existing && !full.mid_run && full.append_at.is_none());
        let mut t2b = table_with_module();
        let (loaded, layout) = decode_with_layout(&torn, &key, &exec).unwrap();
        t2b.finish_load(MOD_BASE, loaded, Vec::new(), Some(layout), Vec::new());
        assert_eq!(t2b.take_dirty_snapshots().len(), 1, "torn file compacts");

        // An invalidation rides along as a tombstone: still an append.
        let mut t3 = table_with_module();
        let (loaded, layout) = decode_with_layout(&old, &key, &exec).unwrap();
        t3.finish_load(MOD_BASE, loaded, Vec::new(), Some(layout), Vec::new());
        t3.remove_staged_range(MOD_BASE + 0x1000, MOD_BASE + 0x1001);
        stage(&mut t3, 0x2000, 64);
        let snap = quiet(&mut t3).pop().unwrap();
        assert_eq!(snap.append_at, Some(old.len()));
        assert_eq!(snap.invalidated, vec![(0x1000, 0x1001)]);
        let (seg3, _) = encode_segment_packed(
            &key,
            &snap.exec_ranges,
            &snap.pending,
            &snap.invalidated,
            &snap.unaligned,
        )
        .unwrap();
        t3.commit_appended(
            MOD_BASE,
            &snap.identity,
            old.len() + seg3.len(),
            snap.invalidated.len(),
        );
        let mut f3 = old.clone();
        f3.extend_from_slice(&seg3);
        let got = rvas_in(&f3);
        assert_eq!(got.len(), 64);
        assert!(!got.contains(&0x1000), "tombstoned record loaded");
        // Applied: nothing left for `ProcessTerm`.
        assert!(t3.take_dirty_snapshots().is_empty());

        // No file: a fresh one (nothing on disk to keep).
        let mut t4 = table_with_module();
        t4.finish_load(MOD_BASE, Vec::new(), Vec::new(), None, Vec::new());
        stage(&mut t4, 0x2000, 3);
        let snap = quiet(&mut t4).pop().unwrap();
        assert_eq!(snap.append_at, None);
        assert!(snap.mid_run && !snap.read_existing);
        // After a full write the file is known again (one segment).
        let m = merge_encode_packed(&key, None, &snap.exec_ranges, &[], &snap.pending, &[]);
        t4.commit_saved(MOD_BASE, &snap.identity, m.saved(), 0);
        stage(&mut t4, 0x3000, 64);
        assert_eq!(quiet(&mut t4).pop().unwrap().append_at, Some(m.blob.len()));

        // At `MAX_SEGMENTS` the checkpoint waits; `ProcessTerm` merges.
        let mut t5 = table_with_module();
        let (loaded, mut layout) = decode_with_layout(&old, &key, &exec).unwrap();
        layout.segments = MAX_SEGMENTS as u32;
        t5.finish_load(MOD_BASE, loaded, Vec::new(), Some(layout), Vec::new());
        stage(&mut t5, 0x2000, 64);
        assert!(quiet(&mut t5).is_empty());
        assert_eq!(t5.take_deferred(), 1);
        assert_eq!(t5.take_dirty_snapshots().pop().unwrap().append_at, None);
    }

    /// Tombstones drop only earlier segments' records: a record compiled
    /// after the invalidation (same or later segment) survives, reloads and
    /// survives the `ProcessTerm` compaction, which drops the tombstones.
    #[test]
    fn tombstones_drop_only_earlier_segments_and_compaction_applies_them() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let mut file = encode(
            &key,
            &[
                nop_region(MOD_BASE, 0x1000),
                nop_region(MOD_BASE, 0x1010),
                nop_region(MOD_BASE, 0x1020),
            ],
        )
        .unwrap();
        // Segment 2: 0x1000 invalidated, then recompiled (same segment).
        let (s2, n2) = encode_segment(
            &key,
            &exec,
            &[marked_region(MOD_BASE, 0x1000, 9)],
            &[(0x1000, 0x1001)],
            &[],
        )
        .unwrap();
        assert_eq!(n2, 1);
        file.extend_from_slice(&s2);
        // Segment 3: tombstone only, over 0x1010 (and a range spanning
        // nothing else).
        let (s3, n3) = encode_segment(&key, &exec, &[], &[(0x100c, 0x1012)], &[]).unwrap();
        assert_eq!(n3, 0);
        file.extend_from_slice(&s3);
        let d = decode_module(&file, &key, &exec, &exec).unwrap();
        let mut got: Vec<(u32, u8)> = d.regions.iter().map(|r| (r.rip_rva, r.code[0])).collect();
        got.sort_unstable();
        assert_eq!(got, vec![(0x1000, 9), (0x1020, 0x1f)]);
        assert_eq!(d.layout.segments, 3);
        assert_eq!(d.layout.appendable_len, Some(file.len()));
        // A later segment re-adding 0x1010 brings it back.
        let (s4, _) =
            encode_segment(&key, &exec, &[nop_region(MOD_BASE, 0x1010)], &[], &[]).unwrap();
        let mut f4 = file.clone();
        f4.extend_from_slice(&s4);
        assert_eq!(rvas_in(&f4), vec![0x1000, 0x1010, 0x1020]);
        // Compaction: one segment, same live set, no tombstone left.
        let m = merge_encode(&key, Some(&file), &exec, &[], &[], &[]);
        assert_eq!(m.rvas, vec![0x1000, 0x1020]);
        let c = decode_module(&m.blob, &key, &exec, &exec).unwrap();
        assert_eq!(c.layout.segments, 1);
        assert!(
            c.regions
                .iter()
                .any(|r| r.rip_rva == 0x1000 && r.code[0] == 9)
        );
        assert_eq!(
            m.blob.len(),
            HEADER_BYTES
                + c.regions
                    .iter()
                    .map(DiskRegion::serialized_size)
                    .sum::<usize>()
                + 8
        );
        // Everything tombstoned: a miss.
        let (s5, _) = encode_segment(&key, &exec, &[], &[(0x1000, 0x2000)], &[]).unwrap();
        let mut f5 = file.clone();
        f5.extend_from_slice(&s5);
        assert!(decode_module(&f5, &key, &exec, &exec).is_none());
        // Bad tombstones (empty or past the image) fail the segment, which
        // then ends the file.
        let mut bad = encode(&key, &[nop_region(MOD_BASE, 0x1000)]).unwrap();
        let mut seg = encode_segment(&key, &exec, &[], &[(0x1000, 0x1001)], &[])
            .unwrap()
            .0;
        let at = HEADER_BYTES + 4; // tombstone `lo`
        seg[at..at + 4].copy_from_slice(&0x1001u32.to_le_bytes());
        let crc = u64::from(crate::crc32c::crc32c(&seg[HEADER_BYTES..]));
        seg[72..80].copy_from_slice(&crc.to_le_bytes());
        bad.extend_from_slice(&seg);
        assert!(
            decode_module(&bad, &key, &exec, &exec).is_none(),
            "lo == hi accepted"
        );
    }

    /// Unaligned RVAs: written in segments, merged over them and kept by the
    /// compaction; a file holding only them still loads; `FLAG_SPLIT`
    /// round-trips; the table notes each RVA once and moves it to disk.
    #[test]
    fn unaligned_rvas_round_trip_through_segments_merge_and_table() {
        let key = sample_key(MOD_BASE);
        let exec = exec_of(MOD_BASE);
        let mut split = nop_region(MOD_BASE, 0x1000);
        split.split = true;
        let mut file = encode(&key, core::slice::from_ref(&split)).unwrap();
        let (s2, _) =
            encode_segment(&key, &exec, &[], &[], &[0x1008, 0x1004, 0x1004, 0x2_0000]).unwrap();
        file.extend_from_slice(&s2);
        let (s3, _) = encode_segment(&key, &exec, &[], &[], &[0x1004, 0x3000]).unwrap();
        file.extend_from_slice(&s3);
        let d = decode_module(&file, &key, &exec, &exec).unwrap();
        assert_eq!(
            d.unaligned,
            vec![0x1004, 0x1008, 0x3000],
            "outside the image dropped"
        );
        assert!(d.regions[0].split);
        let m = merge_encode(&key, Some(&file), &exec, &[], &[], &[0x1006, 0x3000]);
        assert_eq!(m.unaligned, vec![0x1004, 0x1006, 0x1008, 0x3000]);
        let c = decode_module(&m.blob, &key, &exec, &exec).unwrap();
        assert_eq!((c.unaligned, c.layout.segments), (m.unaligned.clone(), 1));
        // Only unaligned RVAs survive: the file still loads.
        let m2 = merge_encode(&key, Some(&file), &exec, &[(0x1000, 0x1001)], &[], &[]);
        assert!(m2.rvas.is_empty());
        let only = decode_module(&m2.blob, &key, &exec, &exec).unwrap();
        assert!(only.regions.is_empty());
        assert_eq!(only.unaligned, vec![0x1004, 0x1008, 0x3000]);

        // Table: note once, snapshot, commit, never noted again.
        let mut tbl = table_with_module();
        tbl.finish_load(MOD_BASE, Vec::new(), Vec::new(), None, vec![0x1004]);
        assert!(!tbl.note_unaligned(MOD_BASE + 0x1004), "already on disk");
        assert!(tbl.note_unaligned(MOD_BASE + 0x2004));
        assert!(!tbl.note_unaligned(MOD_BASE + 0x2004), "noted twice");
        assert!(
            !tbl.note_unaligned(MOD_BASE + 0x10_000),
            "outside the module"
        );
        let snap = tbl
            .take_dirty_snapshots()
            .pop()
            .expect("unaligned alone dirties");
        assert_eq!(snap.unaligned, vec![0x2004]);
        assert_eq!(
            tbl.module_unaligned(MOD_BASE).unwrap(),
            (vec![0x1004, 0x2004], vec![])
        );
        // A failed write puts it back.
        tbl.restore_failed(
            MOD_BASE,
            &snap.identity,
            snap.pending,
            snap.unaligned,
            false,
        );
        assert_eq!(
            tbl.module_unaligned(MOD_BASE).unwrap(),
            (vec![0x1004], vec![0x2004])
        );
        let snap = tbl.take_dirty_snapshots().pop().unwrap();
        let m = merge_encode(&key, None, &snap.exec_ranges, &[], &[], &snap.unaligned);
        tbl.commit_saved(MOD_BASE, &snap.identity, m.saved(), 0);
        assert_eq!(
            tbl.module_unaligned(MOD_BASE).unwrap(),
            (vec![0x2004], vec![])
        );
        assert!(tbl.take_dirty_snapshots().is_empty());
    }

    /// `TombIndex` agrees with the naive rule (a later segment's tombstone
    /// overlapping the record) on random inputs.
    #[test]
    fn tomb_index_matches_naive_overlap() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |n: u32| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as u32
        };
        for _ in 0..200 {
            let k = 1 + rnd(12);
            let raw: Vec<(u32, u32, u32)> = (0..k)
                .map(|_| {
                    let lo = rnd(4000);
                    let len = if rnd(4) == 0 {
                        1 + rnd(2000)
                    } else {
                        1 + rnd(8)
                    };
                    (lo, lo + len, rnd(5))
                })
                .collect();
            let idx = TombIndex::new(&raw);
            for _ in 0..200 {
                let (rva, len, seg) = (rnd(4200), rnd(40) as u16, rnd(5));
                let hi = rva + u32::from(len.max(1));
                let naive = raw.iter().any(|&(lo, h, s)| s > seg && lo < hi && h > rva);
                assert_eq!(idx.kills(rva, len, seg), naive, "{raw:?} {rva} {len} {seg}");
            }
        }
    }

    /// A record compiled from code outside `exec_ranges` with its bytes.
    fn verified_region(base: u64, rva: u32, bytes: [u8; 4]) -> DiskRegion {
        let mut r = nop_region(base, rva);
        r.verify = Some(Verify {
            hints: 0x1234,
            bytes: bytes.to_vec(),
        });
        r
    }

    /// Format 8: a verified record round-trips with its bytes and hints, is
    /// kept by both writers outside `exec_ranges`, and loads only inside
    /// `code_ranges`. A verified record claiming a read-only proof is corrupt.
    #[test]
    fn verified_records_round_trip_and_need_code_ranges() {
        let key = sample_key(MOD_BASE);
        let v = verified_region(MOD_BASE, 0x9000, [1, 2, 3, 4]);
        let plain = nop_region(MOD_BASE, 0x2000);
        assert_eq!(v.serialized_size(), plain.serialized_size() + 8 + 4);
        let code = vec![AddrRange::new(MOD_BASE + 0x9000, MOD_BASE + 0xa000)];
        // Full merge and appended segment both keep it outside `exec_ranges`.
        let m = merge_encode(
            &key,
            None,
            &exec_of(MOD_BASE),
            &[],
            &[plain.clone(), v.clone()],
            &[],
        );
        assert_eq!(m.rvas, vec![0x2000, 0x9000]);
        let (seg, n) = encode_segment(
            &key,
            &exec_of(MOD_BASE),
            core::slice::from_ref(&v),
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(n, 1);
        // Copied raw by a later merge too.
        let m2 = merge_encode(&key, Some(&m.blob), &exec_of(MOD_BASE), &[], &[], &[]);
        assert_eq!(m2.rvas, vec![0x2000, 0x9000]);
        for blob in [&m.blob, &m2.blob, &seg] {
            let d = decode_module(blob, &key, &exec_of(MOD_BASE), &code).unwrap();
            assert!(d.regions.contains(&v), "{:?}", d.regions);
            // Outside the code sections: skipped for the next write to drop.
            let d = decode_module(blob, &key, &exec_of(MOD_BASE), &[]).unwrap_or(Decoded {
                regions: Vec::new(),
                layout: Layout {
                    segments: 0,
                    appendable_len: None,
                },
                unaligned: Vec::new(),
                outside: Vec::new(),
            });
            assert!(!d.regions.contains(&v));
        }
        let mut bad = v.clone();
        bad.used_ro_hint = true;
        let blob = encode(&key, &[bad]).unwrap();
        assert!(decode_module(&blob, &key, &exec_of(MOD_BASE), &code).is_none());
    }

    #[test]
    fn verify_matches_bytes_prefix_and_hints() {
        let v = Verify {
            hints: 7,
            bytes: vec![1, 2, 3],
        };
        assert!(v.matches(&[1, 2, 3], 7));
        assert!(v.matches(&[1, 2, 3, 9, 9], 7)); // a longer fetch
        assert!(!v.matches(&[1, 2, 4, 9], 7));
        assert!(!v.matches(&[1, 2], 7)); // fewer bytes readable
        assert!(!v.matches(&[1, 2, 3], 8));
    }

    /// Only what the translator asks about the region's own PCs counts:
    /// ranges clipped to `[rip, rip + len)`, relative to `rip`.
    #[test]
    fn hints_fingerprint_sees_only_the_regions_pcs() {
        let rip = 0x1000;
        let r = |a, b| AddrRange::new(a, b);
        let none: [&[AddrRange]; 5] = [&[], &[], &[], &[], &[]];
        let base = hints_fingerprint(rip, 0x20, none, &[], None);
        // Ranges outside the region, or split PCs outside it: no change.
        let far = [r(0x2000, 0x3000)];
        assert_eq!(
            hints_fingerprint(rip, 0x20, [&far, &far, &far, &far, &far], &[0x1020], None),
            base
        );
        // A frame range starting before the region and covering it equals one
        // that starts at it (the same answer for every PC).
        let a = [r(0x800, 0x1010)];
        let b = [r(0x1000, 0x1010)];
        assert_eq!(
            hints_fingerprint(rip, 0x20, [&a, &[], &[], &[], &[]], &[], None),
            hints_fingerprint(rip, 0x20, [&b, &[], &[], &[], &[]], &[], None)
        );
        assert_ne!(
            hints_fingerprint(rip, 0x20, [&a, &[], &[], &[], &[]], &[], None),
            base
        );
        // Which list a range is in matters, and so do split PCs and x87 TOP.
        assert_ne!(
            hints_fingerprint(rip, 0x20, [&b, &[], &[], &[], &[]], &[], None),
            hints_fingerprint(rip, 0x20, [&[], &[], &[], &[], &b], &[], None)
        );
        assert_ne!(hints_fingerprint(rip, 0x20, none, &[0x1004], None), base);
        assert_ne!(hints_fingerprint(rip, 0x20, none, &[], Some(0)), base);
        assert_ne!(
            hints_fingerprint(rip, 0x20, none, &[], Some(0)),
            hints_fingerprint(rip, 0x20, none, &[], Some(1))
        );
    }

    /// The table side: a load moves verified records into the lazy store
    /// (not published), a miss finds them by RIP, a mismatch drops one so the
    /// region compiled instead stages and replaces it, records stage only in
    /// `code_ranges` with bytes of the right length, and an idle store is freed.
    #[test]
    fn lazy_store_finds_drops_restages_and_releases() {
        let mut tbl = DiskCacheTable::default();
        let code = vec![AddrRange::new(MOD_BASE + 0x9000, MOD_BASE + 0xa000)];
        tbl.register_module_code(
            sample_id(MOD_BASE),
            MOD_BASE + 0x10_000,
            exec_of(MOD_BASE),
            code,
        );
        let claim = tbl
            .begin_load_for_pc(MOD_BASE + 0x9000)
            .expect("code_ranges claim a load");
        assert_eq!(claim.1, LoadState::Unloaded);
        let v = verified_region(MOD_BASE, 0x9000, [1, 2, 3, 4]);
        let w = verified_region(MOD_BASE, 0x9100, [4, 3, 2, 1]);
        tbl.finish_load(
            MOD_BASE,
            vec![nop_region(MOD_BASE, 0x2000), v.clone(), w.clone()],
            Vec::new(),
            None,
            Vec::new(),
        );
        assert!(tbl.has_lazy());
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().0, 3);
        let (base, got) = tbl.verified_candidate(MOD_BASE + 0x9000, 5).unwrap();
        assert_eq!((base, &got), (MOD_BASE, &v));
        assert!(
            tbl.verified_candidate(MOD_BASE + 0x2000, 5).is_none(),
            "published, not lazy"
        );
        assert!(tbl.verified_candidate(MOD_BASE + 0x9004, 5).is_none());

        // Staging: inside `code_ranges` only, and only with bytes for every
        // guest byte; on disk already: nothing.
        let rip = MOD_BASE + 0x9000;
        let vb = || {
            Some(Verify {
                hints: 9,
                bytes: vec![5, 6, 7, 8],
            })
        };
        tbl.record_compiled_with(rip, &nop_compiled(rip), false, false, false, None, 1, vb);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 0);
        // The bytes changed: the record goes, the new region stages.
        tbl.verify_failed(rip);
        assert!(tbl.verified_candidate(rip, 6).is_none());
        tbl.record_compiled_with(rip, &nop_compiled(rip), true, false, false, None, 1, vb);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 0, "read-only proof");
        let short = || {
            Some(Verify {
                hints: 9,
                bytes: vec![5],
            })
        };
        tbl.record_compiled_with(rip, &nop_compiled(rip), false, false, false, None, 1, short);
        assert_eq!(
            tbl.module_counts(MOD_BASE).unwrap().1,
            0,
            "bytes != guest_len"
        );
        tbl.record_compiled_with(rip, &nop_compiled(rip), false, false, false, None, 1, vb);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 1);
        let out = MOD_BASE + 0xb000;
        tbl.record_compiled_with(out, &nop_compiled(out), false, false, false, None, 1, vb);
        assert_eq!(
            tbl.module_counts(MOD_BASE).unwrap().1,
            1,
            "outside every code range"
        );
        let snap = tbl.take_dirty_snapshots().pop().unwrap();
        let decoded = snap.pending.decode_regions(MOD_BASE, 0x10_000);
        assert_eq!(decoded[0].verify, vb());

        // Idle release: last used at 5 above.
        assert_eq!(tbl.release_idle_lazy(30, 60), 0);
        assert_eq!(tbl.verified_candidate(MOD_BASE + 0x9100, 50).unwrap().1, w);
        assert_eq!(tbl.release_idle_lazy(100, 60), 0);
        assert!(tbl.release_idle_lazy(110, 60) > 0);
        assert!(!tbl.has_lazy());
        // Never used: the first tick after the load starts its clock.
        let mut t2 = DiskCacheTable::default();
        t2.register_module_code(
            sample_id(MOD_BASE),
            MOD_BASE + 0x10_000,
            Vec::new(),
            exec_of(MOD_BASE),
        );
        t2.begin_load_for_pc(MOD_BASE + 0x2000).unwrap();
        t2.finish_load(
            MOD_BASE,
            vec![verified_region(MOD_BASE, 0x2000, [1; 4])],
            Vec::new(),
            None,
            Vec::new(),
        );
        assert_eq!(t2.release_idle_lazy(1_000, 60), 0);
        assert_eq!(t2.release_idle_lazy(1_059, 60), 0);
        assert!(t2.release_idle_lazy(1_060, 60) > 0);
        // A mismatch on the last record frees the store at once.
        let mut t3 = DiskCacheTable::default();
        t3.register_module_code(
            sample_id(MOD_BASE),
            MOD_BASE + 0x10_000,
            Vec::new(),
            exec_of(MOD_BASE),
        );
        t3.begin_load_for_pc(MOD_BASE + 0x2000).unwrap();
        t3.finish_load(
            MOD_BASE,
            vec![verified_region(MOD_BASE, 0x2000, [1; 4])],
            Vec::new(),
            None,
            Vec::new(),
        );
        t3.verify_failed(MOD_BASE + 0x2000);
        assert!(!t3.has_lazy());
    }

    /// A module that compiles all along never goes quiet: once its oldest
    /// unsaved region is [`STALE_NS`] old, a checkpoint writes the oldest
    /// [`STALE_CHECKPOINT_BYTES`] of it anyway and keeps the rest pending.
    #[test]
    fn a_never_quiet_module_checkpoints_in_bounded_parts_once_stale() {
        const S: u64 = 1_000_000_000;
        let mut tbl = DiskCacheTable::default();
        tbl.register_module(
            sample_id(MOD_BASE),
            MOD_BASE + 0x100_0000,
            vec![AddrRange::new(MOD_BASE + 0x1000, MOD_BASE + 0x100_0000)],
        );
        tbl.begin_load_for_pc(MOD_BASE + 0x1000).unwrap();
        tbl.finish_load(MOD_BASE, Vec::new(), Vec::new(), None, Vec::new());
        // Big regions so the budget cuts: each nop region padded to 64 KiB.
        let big = |rip: u64| {
            let mut c = nop_compiled(rip);
            c.code = alloc::vec![0x1f; 64 << 10];
            c
        };
        let per = DiskRegion::from_compiled(
            MOD_BASE,
            0x100_0000,
            MOD_BASE + 0x1000,
            &big(MOD_BASE + 0x1000),
            false,
            false,
        )
        .unwrap()
        .serialized_size();
        let n = 2 * STALE_CHECKPOINT_BYTES / per + 2;
        // One region a second... too slow for a test: stage them all at 1 s,
        // then keep the module busy (last staged just now).
        for i in 0..n as u64 {
            let rip = MOD_BASE + 0x1000 + i * 0x10;
            tbl.record_compiled(rip, &big(rip), false, false, false, S);
        }
        let busy = |tbl: &mut DiskCacheTable, now: u64| {
            let rip = MOD_BASE + 0x9000 + now / S;
            tbl.record_compiled(rip, &nop_compiled(rip), false, false, false, now);
        };
        // Busy, not yet stale: nothing.
        busy(&mut tbl, 10 * S);
        assert!(
            tbl.take_quiescent_dirty_snapshots(10 * S, 3 * S, 8)
                .is_empty()
        );
        // Stale (staged at 1 s, now 16 s) but still busy: one bounded part.
        busy(&mut tbl, 16 * S);
        let snaps = tbl.take_quiescent_dirty_snapshots(16 * S, 3 * S, 8);
        assert_eq!(snaps.len(), 1);
        let taken: usize = snaps[0].pending.total_bytes();
        assert!(
            taken <= STALE_CHECKPOINT_BYTES && taken + per > STALE_CHECKPOINT_BYTES,
            "{taken}"
        );
        assert!(snaps[0].mid_run);
        let (_, left, _) = tbl.module_counts(MOD_BASE).unwrap();
        assert_eq!(left + snaps[0].pending.len(), n + 2);
        // The writer's fresh file (`write_disk_snapshots`).
        let key = sample_key(MOD_BASE);
        let m = merge_encode_packed(
            &key,
            None,
            &snaps[0].exec_ranges,
            &[],
            &snaps[0].pending,
            &[],
        );
        tbl.commit_saved(MOD_BASE, &sample_id(MOD_BASE), m.into_saved(), 0);
        // The rest counts as staged now: not stale again until 15 s later.
        busy(&mut tbl, 20 * S);
        assert!(
            tbl.take_quiescent_dirty_snapshots(20 * S, 3 * S, 8)
                .is_empty()
        );
        // Quiet at last: everything left goes in one appended segment.
        let snaps = tbl.take_quiescent_dirty_snapshots(24 * S, 3 * S, 8);
        assert_eq!(snaps.len(), 1);
        assert!(snaps[0].append_at.is_some());
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 0);
    }

    #[test]
    fn reset_after_fork_and_lazy_fail_fast_streak() {
        // 1. `reset_after_fork` clears staged pending regions, dirty flag, and Loading state.
        let mut tbl = table_with_module();
        let _claim = tbl.begin_load_for_pc(MOD_BASE + 0x1000).unwrap();
        tbl.record_compiled(
            MOD_BASE + 0x1000,
            &nop_compiled(MOD_BASE + 0x1000),
            false,
            false,
            false,
            1_000,
        );
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 1);
        tbl.reset_after_fork();
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 0);
        assert!(tbl.take_dirty_snapshots().is_empty());
        // Loading state returned to Unloaded so child can cleanly load if needed.
        assert!(
            tbl.begin_load_for_pc(MOD_BASE + 0x1000)
                .unwrap()
                .2
                .is_some()
        );

        // 2. Lazy verified store tombstones failed candidates in O(1) and drops
        //    the entire lazy blob after 64 consecutive failures with 0 hits.
        let mut t2 = DiskCacheTable::default();
        t2.register_module_code(
            sample_id(MOD_BASE),
            MOD_BASE + 0x40_000,
            Vec::new(),
            vec![AddrRange::new(MOD_BASE + 0x1000, MOD_BASE + 0x40_000)],
        );
        let mut loaded = Vec::new();
        for i in 0..80u32 {
            let mut r = nop_region(MOD_BASE, 0x1000 + i * 0x10);
            r.verify = Some(Verify {
                hints: 42,
                bytes: vec![0x90, 0x90, 0x90, 0xc3],
            });
            loaded.push(r);
        }
        t2.begin_load_for_pc(MOD_BASE + 0x1000).unwrap();
        t2.finish_load(MOD_BASE, loaded, Vec::new(), None, Vec::new());
        assert!(t2.has_lazy());
        for i in 0..LAZY_FAIL_FAST_STREAK {
            let rip = MOD_BASE + 0x1000 + (i * 0x10) as u64;
            assert!(t2.verified_candidate(rip, 100 + i as u64).is_some());
            t2.verify_failed(rip);
            // Tombstoned entry is immediately gone.
            assert!(t2.verified_candidate(rip, 200 + i as u64).is_none());
        }
        assert!(
            !t2.has_lazy(),
            "lazy store must fail-fast after 64 consecutive mismatches with 0 hits"
        );
    }

    #[test]
    fn hw_tso_sets_cache_key_bit_18_under_proven_only() {
        let hf = HostFeatures {
            hw_tso: true,
            ..HostFeatures::default()
        };
        let key = |policy, hw_tso: bool| {
            let mut cfg = Config::default();
            cfg.opts.policy = policy;
            cfg.opts.hw_tso = hw_tso;
            CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, hf, sample_id(MOD_BASE))
        };
        let (off, on) = (key(Policy::Proven, false), key(Policy::Proven, true));
        assert_eq!(off.host_features ^ on.host_features, 1 << 18);
        assert_eq!(
            key(Policy::Strict, false).host_features,
            key(Policy::Strict, true).host_features
        );
    }

    #[test]
    fn retired_lazy_defers_unmap_until_drained() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static UNMAPS: AtomicUsize = AtomicUsize::new(0);
        unsafe fn count_unmap(_ptr: *const u8, _len: usize) {
            UNMAPS.fetch_add(1, Ordering::Relaxed);
        }
        static DUMMY: [u8; 4] = [1, 2, 3, 4];

        UNMAPS.store(0, Ordering::Relaxed);
        let mk_lazy = || {
            // SAFETY: static slice; `count_unmap` only increments a counter.
            let buf = unsafe { CacheBuf::from_mapped(DUMMY.as_ptr(), DUMMY.len(), count_unmap) };
            Lazy::from_backing(Arc::new(buf), vec![(0x1000, 0)]).unwrap()
        };

        let mut tbl = DiskCacheTable::default();
        tbl.register_module_code(
            sample_id(MOD_BASE),
            MOD_BASE + 0x10_000,
            Vec::new(),
            vec![AddrRange::new(MOD_BASE + 0x1000, MOD_BASE + 0x4000)],
        );
        tbl.finish_load_indexed(
            MOD_BASE,
            vec![0x1000],
            Vec::new(),
            4,
            Some(mk_lazy()),
            None,
            Vec::new(),
            None,
            Vec::new(),
        );
        // Removing a module (e.g. from `NotifyUnmapViewOfSection`) must NOT unmap inside `self.disk`.
        tbl.remove_containing(MOD_BASE + 0x1000);
        assert_eq!(UNMAPS.load(Ordering::Relaxed), 0);
        let retired = tbl.take_retired_lazy();
        assert_eq!(retired.len(), 1);
        assert_eq!(UNMAPS.load(Ordering::Relaxed), 0);
        drop(retired);
        assert_eq!(UNMAPS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn checkpoint_clamps_budget_to_file_cap_instead_of_deferring_all_pending() {
        let mut tbl = DiskCacheTable::default();
        tbl.register_module(
            sample_id(MOD_BASE),
            MOD_BASE + 0x10_000,
            vec![AddrRange::new(MOD_BASE + 0x1000, MOD_BASE + 0x8000)],
        );
        let c = nop_compiled(MOD_BASE + 0x1000);
        let rec_sz =
            DiskRegion::from_compiled(MOD_BASE, 0x10_000, MOD_BASE + 0x1000, &c, false, false)
                .unwrap()
                .serialized_size();
        // Simulate a large loaded module whose on-disk `file_len` leaves room for
        // exactly 2 pending records (less than all 4 staged records).
        let overhead = HEADER_BYTES + trailer_size(0, 0);
        let file_len = MAX_MODULE_CACHE_BYTES - overhead - 2 * rec_sz - 4;
        tbl.finish_load_indexed(
            MOD_BASE,
            vec![0x0800],
            Vec::new(),
            rec_sz,
            None,
            None,
            Vec::new(),
            Some(Layout {
                segments: 2,
                appendable_len: Some(file_len),
            }),
            Vec::new(),
        );
        for i in 0..4u64 {
            let rip = MOD_BASE + 0x1000 + i * 16;
            let ci = nop_compiled(rip);
            tbl.record_compiled(rip, &ci, false, false, false, 100);
        }
        let snaps = tbl.take_checkpoint_snapshots(10_000_000_000, 1_000_000_000, 4, 1);
        assert_eq!(
            tbl.take_deferred(),
            0,
            "must append fitting subset instead of deferring"
        );
        assert_eq!(snaps.len(), 1);
        assert_eq!(snaps[0].append_at, Some(file_len));
        assert_eq!(snaps[0].pending.len(), 2);
    }

    #[test]
    fn code_taint_preserves_ro_cache_while_ro_taint_drops_only_ro_records() {
        let mut tbl = table_with_module();
        let (_, _, Some((_, _, _, _, ro_flag))) = tbl.begin_load_for_pc(MOD_BASE + 0x1000).unwrap()
        else {
            panic!("load claim");
        };
        let key = sample_key(MOD_BASE);
        let r_plain = sample_region(MOD_BASE);
        let mut r_ro = sample_region(MOD_BASE);
        r_ro.rip_rva = 0x2000;
        r_ro.used_ro_hint = true;
        let blob = encode(&key, &[r_plain, r_ro]).unwrap();
        let le = LazyExec::from_backing(
            Arc::new(CacheBuf::from_vec(blob)),
            vec![(0x1000, HEADER_BYTES as u32)],
            Some(Arc::clone(&ro_flag)),
        );
        tbl.finish_load_indexed(
            MOD_BASE,
            vec![0x1000, 0x2000],
            Vec::new(),
            0,
            None,
            le,
            Vec::new(),
            None,
            Vec::new(),
        );
        // Stage one non-RO and one RO-hinted region at distinct pages.
        let c_plain = nop_compiled(MOD_BASE + 0x3000);
        let mut c_ro = nop_compiled(MOD_BASE + 0x4000);
        c_ro.ro_ranges
            .push(AddrRange::new(MOD_BASE + 0x9000, MOD_BASE + 0xa000));
        tbl.record_compiled(MOD_BASE + 0x3000, &c_plain, false, false, false, 100);
        tbl.record_compiled(MOD_BASE + 0x4000, &c_ro, true, false, false, 100);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 2);

        // Non-code `.data`/IAT writable taint at 0x9000 must return false
        // (no `inval_log` spam) and leave `ro_tainted`, pending, and LazyExec untouched.
        assert!(!tbl.taint_writable_range(MOD_BASE + 0x9000, MOD_BASE + 0xa000));
        assert!(!ro_flag.load(Ordering::Acquire));

        // Code writable taint at 0x5000 must NOT set ro_tainted, must
        // NOT drop unrelated RO-hinted pending regions, and must NOT kill LazyExec.
        assert!(tbl.taint_writable_range(MOD_BASE + 0x5000, MOD_BASE + 0x6000));
        assert!(!ro_flag.load(Ordering::Acquire));
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 2);
        assert!(tbl.lookup_lazy_exec_cluster(MOD_BASE + 0x1000, 1).is_some());

        // Actual readonly_ranges taint MUST flip ro_tainted, drop only the
        // used_ro_hint pending region, keep the non-RO pending region, and keep
        // LazyExec alive with ro_tainted=true for non-RO warm hits.
        assert!(tbl.taint_ro_range(MOD_BASE + 0x9000, MOD_BASE + 0xa000));
        assert!(ro_flag.load(Ordering::Acquire));
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 1);
        let cl = tbl
            .lookup_lazy_exec_cluster(MOD_BASE + 0x1000, 2)
            .expect("non-RO LazyExec must survive taint_ro_range");
        assert!(cl.ro_tainted.unwrap().load(Ordering::Acquire));

        // Subsequent used_ro_hint staging is rejected; non-RO staging still works.
        let mut c_ro2 = nop_compiled(MOD_BASE + 0x4100);
        c_ro2
            .ro_ranges
            .push(AddrRange::new(MOD_BASE + 0xa000, MOD_BASE + 0xb000));
        tbl.record_compiled(MOD_BASE + 0x4100, &c_ro2, true, false, false, 100);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 1);
        let c_plain2 = nop_compiled(MOD_BASE + 0x3100);
        tbl.record_compiled(MOD_BASE + 0x3100, &c_plain2, false, false, false, 100);
        assert_eq!(tbl.module_counts(MOD_BASE).unwrap().1, 2);
    }

    #[test]
    fn lazy_exec_survives_inval_log_overflow_and_replays_loading_flushes() {
        let mut tbl = table_with_module();
        let (_, _, Some((_, _, _, _, _))) = tbl.begin_load_for_pc(MOD_BASE + 0x1000).unwrap()
        else {
            panic!("load claim");
        };
        let key = sample_key(MOD_BASE);
        let mk = |rva: u32| {
            DiskRegion::from_compiled(
                MOD_BASE,
                0x10_000,
                MOD_BASE + u64::from(rva),
                &nop_compiled(MOD_BASE + u64::from(rva)),
                false,
                false,
            )
            .unwrap()
        };
        let blob = encode(&key, &[mk(0x1000), mk(0x2000), mk(0x3000)]).unwrap();
        let backing = Arc::new(CacheBuf::from_vec(blob));
        // Scan exact record offsets for index.
        let idx = index_module(
            CacheBuf::from_vec(backing.as_ref().to_vec()),
            &key,
            &exec_of(MOD_BASE),
            &[],
        )
        .expect("index_module");
        let le_idx: Vec<(u32, u32)> = idx
            .exec_spans
            .iter()
            .map(|sp| (sp.rip_rva, sp.start))
            .collect();
        assert_eq!(le_idx.len(), 3);

        // Simulate a FlushInstructionCache on 0x3000 DURING `LoadState::Loading`
        // (before `finish_load_indexed` installs `LazyExec`).
        assert!(tbl.remove_staged_range(MOD_BASE + 0x3000, MOD_BASE + 0x3010));
        // Non-code `.data` flush returns false and does not taint `exec_flushed`.
        assert!(!tbl.remove_staged_range(MOD_BASE + 0x9000, MOD_BASE + 0x9100));

        let le = LazyExec::from_backing(Arc::clone(&backing), le_idx, None);
        tbl.finish_load_indexed(
            MOD_BASE,
            vec![0x1000, 0x2000, 0x3000],
            Vec::new(),
            0,
            None,
            le,
            Vec::new(),
            None,
            Vec::new(),
        );

        // 0x3000 must have been tombstoned by the loading-window replay; 0x1000
        // and 0x2000 remain live.
        assert!(tbl.lookup_lazy_exec_cluster(MOD_BASE + 0x3000, 1).is_none());
        assert!(tbl.lookup_lazy_exec_cluster(MOD_BASE + 0x1000, 2).is_some());
        assert!(tbl.target_exec_flushed(MOD_BASE, &sample_id(MOD_BASE), MOD_BASE + 0x3000));
        assert!(!tbl.target_exec_flushed(MOD_BASE, &sample_id(MOD_BASE), MOD_BASE + 0x1000));

        // Overflow `inval_log` with unrelated DLL unloads whose bounding box
        // spans `MOD_BASE`: `inval_floor` now covers `MOD_BASE`, yet `LazyExec`
        // MUST continue hitting 100% of untouched records!
        let lo_dll = MOD_BASE - 0x1000_0000;
        let hi_dll = MOD_BASE + 0x1000_0000;
        for seq in 1..=(INVAL_LOG as u64 * 3) {
            let addr = if seq % 2 == 0 { hi_dll } else { lo_dll };
            tbl.note_invalidation(seq, addr, addr + 0x1000);
        }
        assert!(tbl.invalidated_since(0, MOD_BASE + 0x1000, MOD_BASE + 0x1001));
        let cl = tbl
            .lookup_lazy_exec_cluster(MOD_BASE + 0x1000, 3)
            .expect("LazyExec must survive inval_log overflow");
        assert!(cl.has_exec_flushed);
        let mut out = [(0u32, 0u32); 16];
        let n = tbl.lookup_lazy_exec_rvas(
            MOD_BASE,
            &sample_id(MOD_BASE),
            &cl.backing,
            &[0x2000, 0x3000],
            &mut out,
        );
        assert_eq!(n, 1);
        assert_eq!(out[0].0, 0x2000);

        // Direct invalidation on 0x2000 tombstones 0x2000 immediately while
        // keeping 0x1000 live.
        assert!(tbl.remove_staged_range(MOD_BASE + 0x2000, MOD_BASE + 0x2004));
        assert!(tbl.lookup_lazy_exec_cluster(MOD_BASE + 0x2000, 4).is_none());
        assert!(tbl.lookup_lazy_exec_cluster(MOD_BASE + 0x1000, 5).is_some());
    }

    #[test]
    fn packed_record_matches_encode_record_bit_for_bit() {
        let mut c = nop_compiled(MOD_BASE + 0x1200);
        c.code = vec![0x1f, 0x20, 0x03, 0xd5, 0xc0, 0x03, 0x5f, 0xd6];
        c.hot_len = 4;
        c.exits = vec![ExitSite {
            offset: 0,
            target: MOD_BASE + 0x1300,
        }];
        c.ic_sites = vec![IcSite {
            literal_offset: 0,
            branch_offset: 0,
            slow_offset: 0,
            kind: IcKind::Call,
        }];
        c.pcs = vec![(0, MOD_BASE + 0x1200), (4, MOD_BASE + 0x1204)];
        c.faults = vec![(0, 4)];
        c.relocs = vec![0];
        c.guest_len = 8;
        c.guest_insts = 3;
        c.sets_mxcsr = true;
        c.pure_x87 = false;
        c.x87_sync = true;
        c.skip_l1_poll = true;
        c.entry_flags_live = 0x2b;
        c.flag_dep_targets = vec![(MOD_BASE + 0x1300, 0x01)];
        c.extra_spans.push(MOD_BASE + 0x1400, 12);

        let mut dr =
            DiskRegion::from_compiled(MOD_BASE, 0x10_000, MOD_BASE + 0x1200, &c, true, true)
                .unwrap();
        dr.split = true;
        dr.uses_fp = Some(true);
        let vbytes = [0x90u8; 8];
        dr.verify = Some(Verify {
            hints: 0xdead_beef_cafe_babe,
            bytes: vbytes.to_vec(),
        });
        let mut via_dr = Vec::new();
        encode_record(&mut via_dr, &dr);

        let packed = PackedRecord::from_compiled(
            MOD_BASE,
            0x10_000,
            MOD_BASE + 0x1200,
            &c,
            true,
            true,
            true,
            Some(true),
            Some((0xdead_beef_cafe_babe, &vbytes)),
        )
        .unwrap();
        assert_eq!(packed.bytes, via_dr);
    }

    #[test]
    fn pending_store_compacts_dead_bytes_and_reclaims_blob_on_clear() {
        let mut store = PendingStore::default();
        let mut c = nop_compiled(MOD_BASE + 0x1000);
        c.code = vec![0x1f; 4096];
        for i in 0..64u32 {
            let rip = MOD_BASE + 0x1000 + u64::from(i) * 16;
            c.pcs = vec![(0, rip)];
            let p = PackedRecord::from_compiled(
                MOD_BASE, 0x10_000, rip, &c, false, false, false, None, None,
            )
            .unwrap();
            store.insert_packed(p);
        }
        let peak_cap = store.blob_capacity();
        assert!(peak_cap >= 64 * 4096);
        for i in 0..56u32 {
            assert!(store.remove(&(0x1000 + i * 16)).is_some());
        }
        assert!(
            store.blob_capacity() < peak_cap / 2,
            "expected compaction: peak={peak_cap}, after={}",
            store.blob_capacity()
        );
        let (batch, taken) = store.take_upto(usize::MAX);
        assert_eq!(batch.len(), 8);
        assert!(taken >= 8 * 4096);
        assert_eq!(store.blob_capacity(), 0);
    }

    #[test]
    #[ignore = "benchmarks PendingStore vs DiskRegion heap bytes & encode speed"]
    fn pending_store_ram_and_speed_bench() {
        extern crate std;
        use std::time::Instant;

        const N: usize = 50_000;
        const IMG: u32 = 0x0200_0000;
        let exec = vec![AddrRange::new(MOD_BASE + 0x1000, MOD_BASE + IMG as u64)];
        let key = CacheKey {
            pe_size_of_image: IMG,
            ..sample_key(MOD_BASE)
        };
        // Realistic ~280 B compiled region (32 AArch64 insts, 2 exits, 1 IC, 6 pcs, 2 faults, 1 reloc, 48 B verify).
        let mk_compiled = |rip: u64| {
            let mut c = nop_compiled(rip);
            c.code = vec![0x1f; 128];
            c.hot_len = 96;
            c.exits = vec![
                ExitSite {
                    offset: 16,
                    target: rip + 32,
                },
                ExitSite {
                    offset: 64,
                    target: rip + 64,
                },
            ];
            c.ic_sites = vec![IcSite {
                literal_offset: 96,
                branch_offset: 32,
                slow_offset: 104,
                kind: IcKind::Call,
            }];
            c.pcs = (0..6u32)
                .map(|k| (k * 16, rip + u64::from(k) * 4))
                .collect();
            c.faults = vec![(8, 112), (40, 120)];
            c.relocs = vec![16];
            c.guest_len = 48;
            c.guest_insts = 12;
            c
        };
        let vbytes = [0x90u8; 48];

        // 1. Old representation: BTreeMap<u32, DiskRegion> (7 Vecs per region).
        let t0 = Instant::now();
        let mut old_map: BTreeMap<u32, DiskRegion> = BTreeMap::new();
        let mut old_vec_heap = 0usize;
        let mut old_vec_allocs = 0usize;
        for i in 0..N {
            let rva = 0x1000 + (i as u32) * 64;
            let rip = MOD_BASE + u64::from(rva);
            let c = mk_compiled(rip);
            let mut r = DiskRegion::from_compiled(MOD_BASE, IMG, rip, &c, false, false).unwrap();
            r.verify = Some(Verify {
                hints: 42,
                bytes: vbytes.to_vec(),
            });
            // Measure exact slab-rounded heap usage (32 B min class, next_power_of_two).
            let slab = |b: usize| {
                if b == 0 {
                    0
                } else {
                    b.max(32).next_power_of_two()
                }
            };
            old_vec_heap += slab(r.code.capacity())
                + slab(r.exits.capacity() * core::mem::size_of::<ExitSite>())
                + slab(r.ic_sites.capacity() * core::mem::size_of::<IcSite>())
                + slab(r.pcs.capacity() * 8)
                + slab(r.faults.capacity() * 8)
                + slab(r.relocs.capacity() * 4)
                + slab(r.verify.as_ref().map_or(0, |v| v.bytes.capacity()));
            old_vec_allocs += 7;
            old_map.insert(rva, r);
        }
        let old_stage_ms = t0.elapsed().as_secs_f64() * 1e3;
        let old_struct_bytes = N * (core::mem::size_of::<DiskRegion>() + 16);
        let old_total_bytes = old_struct_bytes + old_vec_heap;
        let old_vec: Vec<DiskRegion> = old_map.into_values().collect();
        let t1 = Instant::now();
        let (old_seg, old_n) = encode_segment(&key, &exec, &old_vec, &[], &[]).unwrap();
        let old_enc_ms = t1.elapsed().as_secs_f64() * 1e3;

        // 2. New representation: PendingStore (1 flat blob + compact PendingMeta).
        let t2 = Instant::now();
        let mut store = PendingStore::default();
        for i in 0..N {
            let rva = 0x1000 + (i as u32) * 64;
            let rip = MOD_BASE + u64::from(rva);
            let c = mk_compiled(rip);
            let p = PackedRecord::from_compiled(
                MOD_BASE,
                IMG,
                rip,
                &c,
                false,
                false,
                false,
                Some(false),
                Some((42, &vbytes)),
            )
            .unwrap();
            store.insert_packed(p);
        }
        let new_stage_ms = t2.elapsed().as_secs_f64() * 1e3;
        let new_meta_bytes = N * (core::mem::size_of::<PendingMeta>() + 16);
        let new_total_bytes = new_meta_bytes + store.blob_capacity();
        let (batch, _) = store.take_upto(usize::MAX);
        let t3 = Instant::now();
        let (new_seg, new_n) = encode_segment_packed(&key, &exec, &batch, &[], &[]).unwrap();
        let new_enc_ms = t3.elapsed().as_secs_f64() * 1e3;

        assert_eq!(old_n, N);
        assert_eq!(new_n, N);
        assert_eq!(old_seg.len(), new_seg.len());
        std::println!(
            "50k staged verified regions ({:.1} MiB wire):\n  Old BTreeMap<DiskRegion>: {:.2} MiB ({} per-region Vec allocs), stage {:.1} ms, encode {:.1} ms\n  New PendingStore:         {:.2} MiB (1 flat blob),            stage {:.1} ms, encode {:.1} ms\n  RAM reduction: -{:.2} MiB (-{:.1}%)",
            new_seg.len() as f64 / (1024.0 * 1024.0),
            old_total_bytes as f64 / (1024.0 * 1024.0),
            old_vec_allocs,
            old_stage_ms,
            old_enc_ms,
            new_total_bytes as f64 / (1024.0 * 1024.0),
            new_stage_ms,
            new_enc_ms,
            (old_total_bytes - new_total_bytes) as f64 / (1024.0 * 1024.0),
            (1.0 - new_total_bytes as f64 / old_total_bytes as f64) * 100.0,
        );
    }

    #[test]
    fn cold_advise_skips_active_warmup_and_fires_only_after_15s_idle() {
        static FAKE_PAGE: [u8; 64] = [0u8; 64];
        unsafe fn noop_unmap(_: *const u8, _: usize) {}
        // SAFETY: static buffer outlives the test and `noop_unmap` is a no-op.
        let buf = unsafe { CacheBuf::from_mapped(FAKE_PAGE.as_ptr(), FAKE_PAGE.len(), noop_unmap) };
        let backing = Arc::new(buf);

        let mut table = DiskCacheTable::default();
        let base = 0x1000_0000u64;
        let id = PeIdentity {
            image_base: base,
            time_date_stamp: 1,
            size_of_image: 0x10_0000,
            checksum: 2,
            header_hash: 3,
        };
        table.register_module(
            id,
            base + 0x10_0000,
            alloc::vec![AddrRange {
                start: base + 0x1000,
                end: base + 0x8000,
            }],
        );
        let idx: Vec<(u32, u32)> = (0..1024u32).map(|i| (0x1000 + i * 16, 0)).collect();
        let le = LazyExec::from_backing(backing, idx, None).unwrap();
        table.finish_load_indexed(
            base,
            Vec::new(),
            Vec::new(),
            0,
            None,
            Some(le),
            Vec::new(),
            None,
            Vec::new(),
        );
        // Active warm-up: 600 lookups spaced 1 s apart (t = 1..600 s) must NEVER page out.
        let mut t = 1_000_000_000u64;
        for i in 0..600u32 {
            let rva = 0x1000 + i * 16;
            let _ = table.lookup_lazy_exec_cluster(base + u64::from(rva), t);
            assert!(
                table.take_cold_advise_backings(t).is_empty(),
                "must not page out during active warm-up at i={i}"
            );
            t += 1_000_000_000;
        }
        let last_read = t - 1_000_000_000;
        // 14 s after last read: still warm, must not page out yet.
        assert!(
            table
                .take_cold_advise_backings(last_read + 14_000_000_000)
                .is_empty()
        );
        // 15 s after last read: fires exactly once.
        let due = table.take_cold_advise_backings(last_read + 15_000_000_000);
        assert_eq!(due.len(), 1);
        // Subsequent ticks while still idle do not re-advise.
        assert!(
            table
                .take_cold_advise_backings(last_read + 30_000_000_000)
                .is_empty()
        );
    }

    #[test]
    fn cold_advise_shared_backing_uses_latest_use_across_lazy_and_lazy_exec() {
        static FAKE_SHARED: [u8; 64] = [0u8; 64];
        unsafe fn noop_unmap(_: *const u8, _: usize) {}
        // SAFETY: static slice outlives test and `noop_unmap` is a no-op.
        let buf =
            unsafe { CacheBuf::from_mapped(FAKE_SHARED.as_ptr(), FAKE_SHARED.len(), noop_unmap) };
        let backing = Arc::new(buf);

        let mut table = DiskCacheTable::default();
        let base = 0x3000_0000u64;
        let id = PeIdentity {
            image_base: base,
            time_date_stamp: 1,
            size_of_image: 0x10_0000,
            checksum: 2,
            header_hash: 3,
        };
        table.register_module(
            id,
            base + 0x10_0000,
            alloc::vec![AddrRange {
                start: base + 0x1000,
                end: base + 0x8000,
            }],
        );
        let lazy = Lazy::from_backing(Arc::clone(&backing), alloc::vec![(0x2000, 0)]).unwrap();
        let le = LazyExec::from_backing(backing, alloc::vec![(0x1000, 0)], None).unwrap();
        table.finish_load_indexed(
            base,
            Vec::new(),
            Vec::new(),
            0,
            Some(lazy),
            Some(le),
            Vec::new(),
            None,
            Vec::new(),
        );
        // Initialize timestamps at t = 1 s.
        assert!(table.take_cold_advise_backings(1_000_000_000).is_empty());
        // Keep `LazyExec` active at t = 10 s and t = 25 s while `Lazy` stays idle since t = 1 s:
        // shared backing MUST NOT page out while `LazyExec` is still actively reading!
        let _ = table.lookup_lazy_exec_cluster(base + 0x1000, 10_000_000_000);
        assert!(table.take_cold_advise_backings(17_000_000_000).is_empty());
        let _ = table.lookup_lazy_exec_cluster(base + 0x1000, 25_000_000_000);
        assert!(table.take_cold_advise_backings(39_000_000_000).is_empty());
        // Once BOTH `Lazy` and `LazyExec` have been idle >= 15 s (t = 40 s), page out once.
        let due = table.take_cold_advise_backings(40_000_000_000);
        assert_eq!(due.len(), 1);
        assert!(table.take_cold_advise_backings(60_000_000_000).is_empty());
    }

    #[test]
    fn cache_key_distinguishes_wrap_guard_ends() {
        let id = PeIdentity {
            image_base: 0x0040_0000,
            time_date_stamp: 1,
            size_of_image: 0x10000,
            checksum: 2,
            header_hash: 3,
        };
        let hf = HostFeatures::default();
        let mut cfg_none = Config::default();
        cfg_none.opts.mode = armor_core::Mode::X86;
        cfg_none.opts.wrap_guard = false;
        cfg_none.opts.wrap_guard_ends = false;
        let mut cfg_ends = cfg_none;
        cfg_ends.opts.wrap_guard_ends = true;
        let mut cfg_full = cfg_none;
        cfg_full.opts.wrap_guard = true;

        let k_none = CacheKey::for_module(1, &cfg_none, hf, id);
        let k_ends = CacheKey::for_module(1, &cfg_ends, hf, id);
        let k_full = CacheKey::for_module(1, &cfg_full, hf, id);
        assert_ne!(k_none.host_features, k_ends.host_features);
        assert_ne!(k_ends.host_features, k_full.host_features);
        assert_ne!(k_none.host_features, k_full.host_features);
        assert_eq!(k_ends.host_features & (1 << 30), 1 << 30);
        assert_eq!(k_none.host_features & (1 << 30), 0);
    }
}
