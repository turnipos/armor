//! Whole-function PE `.pdata` stack-escape proofs for [`armor_core::policy::Policy::Proven`].
//!
//! Windows x64 images list every non-leaf function in `.pdata`
//! (`RUNTIME_FUNCTION [BeginAddress, EndAddress)`). [`escape::analyze`] runs a
//! sound forward dataflow over one function's CFG and returns the guest PCs
//! whose every memory access hits this activation's own, never-escaping
//! frame. [`analyze_image`] does it for a whole module and returns sorted
//! `AddrRange`s for `PolicyHints::{frame_ranges, frame_derived_ranges}`.
//!
//! Soundness model and limits: docs/ARCHITECTURE.md (`.pdata` stack escape).
#![no_std]

extern crate alloc;

pub mod escape;
pub mod i386;
pub mod pe;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use armor_core::policy::AddrRange;
pub use escape::{Bail, Callee, Config, Escape, FnInput, FnReport, Status, analyze};
use iced_x86::{Decoder, DecoderOptions, FlowControl, OpKind};
pub use pe::{Function, Image, PdataIndex, image_base, map_file};

/// Per-module result and census counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleReport {
    /// `.pdata` entries (primaries + chained fragments).
    pub pdata_entries: usize,
    /// Primary functions analysed.
    pub funcs: usize,
    pub private: usize,
    pub escaped: BTreeMap<Escape, usize>,
    pub bailed: BTreeMap<Bail, usize>,
    pub insts: u64,
    pub stack_insts: u64,
    pub frame_insts: u64,
    pub exact_insts: u64,
    pub derived_insts: u64,
    /// `PROOF_FRAME_SLOT` PC ranges (sorted, merged).
    pub frame_ranges: Vec<AddrRange>,
    /// `PROOF_FRAME_DERIVED` PC ranges (sorted, merged).
    pub frame_derived_ranges: Vec<AddrRange>,
}

/// Cached per-function proof ranges ready for [`armor_core::policy::PolicyHints`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnHints {
    pub status: Status,
    /// Primary function VA range `[begin, end)`.
    pub begin: u64,
    pub end: u64,
    /// `PROOF_FRAME_SLOT` PC ranges (sorted, merged). Empty unless `Status::Private`.
    pub frame_ranges: Vec<AddrRange>,
    /// `PROOF_FRAME_DERIVED` PC ranges (sorted, merged). Empty unless `Status::Private`.
    pub frame_derived_ranges: Vec<AddrRange>,
}

/// Zero-overhead lazy per-function `.pdata` stack-escape analyser (`no_std`).
///
/// Module discovery builds only a [`PdataIndex`] (PE headers, section bounds,
/// `.pdata` directory bounds, and non-capturing imports — < 1 ms even on 666k
/// `.pdata` entries, with zero instruction decoding). Each function is analysed
/// once on its first [`LazyModule::analyze_pc`] / [`LazyModule::analyze_pc_slice`]
/// query and cached so subsequent regions in the same function hit in O(1) / O(log C).
#[derive(Clone, Debug)]
pub struct LazyModule {
    index: PdataIndex,
    cfg: Config,
    cache: Vec<FnHints>,
    /// `primary_begin_rva -> cache_idx`.
    by_primary: BTreeMap<u32, usize>,
    /// `range_start_rva -> (range_end_rva, cache_idx)` for primary + chained ranges.
    by_range: BTreeMap<u32, (u32, usize)>,
    /// 1-entry MRU `(start_rva, end_rva, cache_idx)` for O(1) same-function hits.
    last: Option<(u32, u32, usize)>,
}

fn thunk_is_slot_bytes(
    base: u64,
    bytes: &[u8],
    target: u64,
    is_slot: impl Fn(u64) -> bool,
) -> bool {
    let Some(rva) = target.checked_sub(base).and_then(|r| u32::try_from(r).ok()) else {
        return false;
    };
    let Some(code) = bytes.get(rva as usize..) else {
        return false;
    };
    let code = &code[..code.len().min(16)];
    let i = Decoder::with_ip(64, code, target, DecoderOptions::NONE).decode();
    i.flow_control() == FlowControl::IndirectBranch
        && i.op0_kind() == OpKind::Memory
        && i.is_ip_rel_memory_operand()
        && is_slot(i.ip_rel_memory_address())
}

fn thunk_is_slot_reader(
    index: &PdataIndex,
    target: u64,
    read: &dyn Fn(u64, &mut [u8]) -> bool,
    is_slot: impl Fn(u64) -> bool,
) -> bool {
    let Some(rva) = target
        .checked_sub(index.base)
        .and_then(|r| u32::try_from(r).ok())
    else {
        return false;
    };
    if rva >= index.size_of_image {
        return false;
    }
    let mut buf = [0u8; 16];
    let mut len = ((index.size_of_image - rva) as usize).min(buf.len());
    if !read(target, &mut buf[..len]) {
        let page_rem = (4096 - (target & 4095)) as usize;
        len = len.min(page_rem);
        if len < 6 || !read(target, &mut buf[..len]) {
            return false;
        }
    }
    let i = Decoder::with_ip(64, &buf[..len], target, DecoderOptions::NONE).decode();
    i.flow_control() == FlowControl::IndirectBranch
        && i.op0_kind() == OpKind::Memory
        && i.is_ip_rel_memory_operand()
        && is_slot(i.ip_rel_memory_address())
}

impl LazyModule {
    /// Build a lazy module analyser from a mapped image slice (< 1 ms, zero decoding).
    pub fn from_bytes(base: u64, bytes: &[u8], cfg: Config) -> Option<Self> {
        Some(Self::from_index(PdataIndex::parse(base, bytes)?, cfg))
    }

    /// Build a lazy module analyser using a bounds/protection-checked reader callback.
    pub fn from_reader(
        base: u64,
        read: impl Fn(u64, &mut [u8]) -> bool,
        cfg: Config,
    ) -> Option<Self> {
        Some(Self::from_index(
            PdataIndex::parse_with_reader(base, read)?,
            cfg,
        ))
    }

    /// Wrap an existing [`PdataIndex`].
    pub fn from_index(index: PdataIndex, cfg: Config) -> Self {
        Self {
            index,
            cfg,
            cache: Vec::new(),
            by_primary: BTreeMap::new(),
            by_range: BTreeMap::new(),
            last: None,
        }
    }

    pub fn index(&self) -> &PdataIndex {
        &self.index
    }

    pub fn base(&self) -> u64 {
        self.index.base
    }

    pub fn end(&self) -> u64 {
        self.index.end()
    }

    /// Number of primary functions analysed and cached so far.
    pub fn cached_count(&self) -> usize {
        self.cache.len()
    }

    /// Clear cached per-function analyses (keeps the lightweight PE index).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.by_primary.clear();
        self.by_range.clear();
        self.last = None;
    }

    fn lookup_cached_idx(&self, rva: u32) -> Option<(u32, u32, usize)> {
        if let Some((a, b, idx)) = self.last
            && rva >= a
            && rva < b
        {
            return Some((a, b, idx));
        }
        let (&a, &(b, idx)) = self.by_range.range(..=rva).next_back()?;
        (rva < b).then_some((a, b, idx))
    }

    /// Return cached hints for `pc` without performing any memory reads or analysis.
    pub fn get_cached(&self, pc: u64) -> Option<&FnHints> {
        let rva = u32::try_from(pc.checked_sub(self.index.base)?).ok()?;
        let (_, _, idx) = self.lookup_cached_idx(rva)?;
        self.cache.get(idx)
    }

    fn record_ranges(&mut self, idx: usize, ranges: &[(u64, u64)], hit_rva: u32) {
        let base = self.index.base;
        for &(a, b) in ranges {
            if let (Some(ra), Some(rb)) = (
                a.checked_sub(base).and_then(|x| u32::try_from(x).ok()),
                b.checked_sub(base).and_then(|x| u32::try_from(x).ok()),
            ) && ra < rb
            {
                self.by_range.insert(ra, (rb, idx));
                if hit_rva >= ra && hit_rva < rb {
                    self.last = Some((ra, rb, idx));
                }
            }
        }
    }

    /// Resolve and lazily analyse the `.pdata` function containing `pc` using
    /// a safe memory reader `read_mem(va, buf) -> bool`.
    ///
    /// Subsequent queries for any PC inside the same function (or its chained
    /// fragments) hit the cache without calling `read_mem`.
    pub fn analyze_pc(
        &mut self,
        pc: u64,
        read_mem: impl Fn(u64, &mut [u8]) -> bool,
    ) -> Option<&FnHints> {
        let rva = u32::try_from(pc.checked_sub(self.index.base)?).ok()?;
        if let Some((a, b, idx)) = self.lookup_cached_idx(rva) {
            self.last = Some((a, b, idx));
            return self.cache.get(idx);
        }
        let read: &dyn Fn(u64, &mut [u8]) -> bool = &read_mem;
        let f = self.index.resolve_primary_with_reader(rva, read)?;
        if let Some(&idx) = self.by_primary.get(&f.begin) {
            for &(fb, fe) in &f.frags {
                self.by_range.insert(fb, (fe, idx));
                if rva >= fb && rva < fe {
                    self.last = Some((fb, fe, idx));
                }
            }
            return self.cache.get(idx);
        }
        let base = self.index.base;
        let mut init_ranges: Vec<(u64, u64)> = Vec::with_capacity(1 + f.frags.len());
        init_ranges.push((base + f.begin as u64, base + f.end as u64));
        for &(a, b) in &f.frags {
            init_ranges.push((base + a as u64, base + b as u64));
        }

        let (hints, discovered) = if !f.unwind_ok {
            (
                FnHints {
                    status: Status::Bailed(Bail::NoUnwind),
                    begin: base + f.begin as u64,
                    end: base + f.end as u64,
                    frame_ranges: Vec::new(),
                    frame_derived_ranges: Vec::new(),
                },
                init_ranges,
            )
        } else if f.handler {
            (
                FnHints {
                    status: Status::Escaped(Escape::Handler),
                    begin: base + f.begin as u64,
                    end: base + f.end as u64,
                    frame_ranges: Vec::new(),
                    frame_derived_ranges: Vec::new(),
                },
                init_ranges,
            )
        } else {
            let index = &self.index;
            let prim_begin = f.begin;
            let nocap = |c: Callee| match c {
                Callee::Slot(s) => index.is_nocapture_slot(s),
                Callee::Direct(t) => {
                    thunk_is_slot_reader(index, t, read, |s| index.is_nocapture_slot(s))
                }
            };
            let max4 = |c: Callee| match c {
                Callee::Slot(s) => index.is_max4_arg_slot(s),
                Callee::Direct(t) => {
                    thunk_is_slot_reader(index, t, read, |s| index.is_max4_arg_slot(s))
                }
            };
            let find_frag = |va: u64| {
                let trva = u32::try_from(va.checked_sub(base)?).ok()?;
                let (fb, fe) = index.chain_fragment_for_primary(trva, prim_begin, read)?;
                Some((base + fb as u64, base + fe as u64))
            };
            let resolve_callee = |va: u64| index.resolve_local_callee_with_reader(va, read);
            let find_callee_frag = |callee_prim_va: u64, va: u64| {
                let prva = u32::try_from(callee_prim_va.checked_sub(base)?).ok()?;
                let trva = u32::try_from(va.checked_sub(base)?).ok()?;
                let (fb, fe) = index.chain_fragment_for_primary(trva, prva, read)?;
                Some((base + fb as u64, base + fe as u64))
            };
            let inp = FnInput {
                base,
                bytes: &[],
                ranges: &init_ranges,
                entry: base + f.begin as u64,
                frame_reg: f.frame_reg,
                allocs: &f.allocs,
                saves: &f.saves,
                handler: f.handler,
                unwind_ok: f.unwind_ok,
                nocapture: &nocap,
                max4_arg: Some(&max4),
                readonly: &index.readonly,
                read_mem: Some(read),
                find_chain_frag: Some(&find_frag),
            };
            let (rep, disc) = escape::analyze_discovered(
                &inp,
                &self.cfg,
                Some(&resolve_callee),
                Some(&find_callee_frag),
            );
            (
                FnHints {
                    status: rep.status,
                    begin: base + f.begin as u64,
                    end: base + f.end as u64,
                    frame_ranges: to_ranges(&rep.exact),
                    frame_derived_ranges: to_ranges(&rep.derived),
                },
                disc,
            )
        };

        let idx = self.cache.len();
        self.cache.push(hints);
        self.by_primary.insert(f.begin, idx);
        self.record_ranges(idx, &discovered, rva);
        self.cache.get(idx)
    }

    /// Zero-copy fast path of [`LazyModule::analyze_pc`] when the caller holds
    /// the mapped image slice.
    pub fn analyze_pc_slice(&mut self, pc: u64, bytes: &[u8]) -> Option<&FnHints> {
        let rva = u32::try_from(pc.checked_sub(self.index.base)?).ok()?;
        if let Some((a, b, idx)) = self.lookup_cached_idx(rva) {
            self.last = Some((a, b, idx));
            return self.cache.get(idx);
        }
        let f = self.index.resolve_primary(rva, bytes)?;
        if let Some(&idx) = self.by_primary.get(&f.begin) {
            for &(fb, fe) in &f.frags {
                self.by_range.insert(fb, (fe, idx));
                if rva >= fb && rva < fe {
                    self.last = Some((fb, fe, idx));
                }
            }
            return self.cache.get(idx);
        }
        let base = self.index.base;
        let mut init_ranges: Vec<(u64, u64)> = Vec::with_capacity(1 + f.frags.len());
        init_ranges.push((base + f.begin as u64, base + f.end as u64));
        for &(a, b) in &f.frags {
            init_ranges.push((base + a as u64, base + b as u64));
        }

        let (hints, discovered) = if !f.unwind_ok {
            (
                FnHints {
                    status: Status::Bailed(Bail::NoUnwind),
                    begin: base + f.begin as u64,
                    end: base + f.end as u64,
                    frame_ranges: Vec::new(),
                    frame_derived_ranges: Vec::new(),
                },
                init_ranges,
            )
        } else if f.handler {
            (
                FnHints {
                    status: Status::Escaped(Escape::Handler),
                    begin: base + f.begin as u64,
                    end: base + f.end as u64,
                    frame_ranges: Vec::new(),
                    frame_derived_ranges: Vec::new(),
                },
                init_ranges,
            )
        } else {
            let index = &self.index;
            let prim_begin = f.begin;
            let nocap = |c: Callee| match c {
                Callee::Slot(s) => index.is_nocapture_slot(s),
                Callee::Direct(t) => {
                    thunk_is_slot_bytes(base, bytes, t, |s| index.is_nocapture_slot(s))
                }
            };
            let max4 = |c: Callee| match c {
                Callee::Slot(s) => index.is_max4_arg_slot(s),
                Callee::Direct(t) => {
                    thunk_is_slot_bytes(base, bytes, t, |s| index.is_max4_arg_slot(s))
                }
            };
            let slice_reader = |addr: u64, dst: &mut [u8]| {
                let Some(off) = addr.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
                    return false;
                };
                let Some(end) = off.checked_add(dst.len()) else {
                    return false;
                };
                let Some(src) = bytes.get(off..end) else {
                    return false;
                };
                dst.copy_from_slice(src);
                true
            };
            let find_frag = |va: u64| {
                let trva = u32::try_from(va.checked_sub(base)?).ok()?;
                let (fb, fe) = index.chain_fragment_for_primary(trva, prim_begin, &slice_reader)?;
                Some((base + fb as u64, base + fe as u64))
            };
            let resolve_callee = |va: u64| index.resolve_local_callee(va, bytes);
            let find_callee_frag = |callee_prim_va: u64, va: u64| {
                let prva = u32::try_from(callee_prim_va.checked_sub(base)?).ok()?;
                let trva = u32::try_from(va.checked_sub(base)?).ok()?;
                let (fb, fe) = index.chain_fragment_for_primary(trva, prva, &slice_reader)?;
                Some((base + fb as u64, base + fe as u64))
            };
            let inp = FnInput {
                base,
                bytes,
                ranges: &init_ranges,
                entry: base + f.begin as u64,
                frame_reg: f.frame_reg,
                allocs: &f.allocs,
                saves: &f.saves,
                handler: f.handler,
                unwind_ok: f.unwind_ok,
                nocapture: &nocap,
                max4_arg: Some(&max4),
                readonly: &index.readonly,
                read_mem: None,
                find_chain_frag: Some(&find_frag),
            };
            let (rep, disc) = escape::analyze_discovered(
                &inp,
                &self.cfg,
                Some(&resolve_callee),
                Some(&find_callee_frag),
            );
            (
                FnHints {
                    status: rep.status,
                    begin: base + f.begin as u64,
                    end: base + f.end as u64,
                    frame_ranges: to_ranges(&rep.exact),
                    frame_derived_ranges: to_ranges(&rep.derived),
                },
                disc,
            )
        };

        let idx = self.cache.len();
        self.cache.push(hints);
        self.by_primary.insert(f.begin, idx);
        self.record_ranges(idx, &discovered, rva);
        self.cache.get(idx)
    }
}

/// Stateless lazy analysis of the `.pdata` function containing `pc`, given an
/// immutable [`PdataIndex`] and mapped image `bytes`.
///
/// Returns `(primary_begin_rva, primary_end_rva, frame_ranges, frame_derived_ranges)`.
pub fn analyze_va(
    index: &PdataIndex,
    bytes: &[u8],
    pc: u64,
    cfg: &Config,
) -> Option<(u32, u32, Vec<AddrRange>, Vec<AddrRange>)> {
    let rva = u32::try_from(pc.checked_sub(index.base)?).ok()?;
    let f = index.resolve_primary(rva, bytes)?;
    if !f.unwind_ok || f.handler {
        return Some((f.begin, f.end, Vec::new(), Vec::new()));
    }
    let base = index.base;
    let mut init_ranges: Vec<(u64, u64)> = Vec::with_capacity(1 + f.frags.len());
    init_ranges.push((base + f.begin as u64, base + f.end as u64));
    for &(a, b) in &f.frags {
        init_ranges.push((base + a as u64, base + b as u64));
    }
    let prim_begin = f.begin;
    let nocap = |c: Callee| match c {
        Callee::Slot(s) => index.is_nocapture_slot(s),
        Callee::Direct(t) => thunk_is_slot_bytes(base, bytes, t, |s| index.is_nocapture_slot(s)),
    };
    let max4 = |c: Callee| match c {
        Callee::Slot(s) => index.is_max4_arg_slot(s),
        Callee::Direct(t) => thunk_is_slot_bytes(base, bytes, t, |s| index.is_max4_arg_slot(s)),
    };
    let slice_reader = |addr: u64, dst: &mut [u8]| {
        let Some(off) = addr.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
            return false;
        };
        let Some(end) = off.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = bytes.get(off..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    };
    let find_frag = |va: u64| {
        let trva = u32::try_from(va.checked_sub(base)?).ok()?;
        let (fb, fe) = index.chain_fragment_for_primary(trva, prim_begin, &slice_reader)?;
        Some((base + fb as u64, base + fe as u64))
    };
    let resolve_callee = |va: u64| index.resolve_local_callee(va, bytes);
    let find_callee_frag = |callee_prim_va: u64, va: u64| {
        let prva = u32::try_from(callee_prim_va.checked_sub(base)?).ok()?;
        let trva = u32::try_from(va.checked_sub(base)?).ok()?;
        let (fb, fe) = index.chain_fragment_for_primary(trva, prva, &slice_reader)?;
        Some((base + fb as u64, base + fe as u64))
    };
    let inp = FnInput {
        base,
        bytes,
        ranges: &init_ranges,
        entry: base + f.begin as u64,
        frame_reg: f.frame_reg,
        allocs: &f.allocs,
        saves: &f.saves,
        handler: f.handler,
        unwind_ok: f.unwind_ok,
        nocapture: &nocap,
        max4_arg: Some(&max4),
        readonly: &index.readonly,
        read_mem: None,
        find_chain_frag: Some(&find_frag),
    };
    let (rep, _) =
        escape::analyze_discovered(&inp, cfg, Some(&resolve_callee), Some(&find_callee_frag));
    Some((
        f.begin,
        f.end,
        to_ranges(&rep.exact),
        to_ranges(&rep.derived),
    ))
}

/// Stateless lazy analysis of the `.pdata` function containing `pc`, given an
/// immutable [`PdataIndex`] and safe memory reader `read(va, dst) -> bool`.
///
/// Returns `(primary_begin_rva, primary_end_rva, frame_ranges, frame_derived_ranges)`.
pub fn analyze_va_with_reader(
    index: &PdataIndex,
    pc: u64,
    read: escape::MemReader<'_>,
    cfg: &Config,
) -> Option<(u32, u32, Vec<AddrRange>, Vec<AddrRange>)> {
    let rva = u32::try_from(pc.checked_sub(index.base)?).ok()?;
    let f = index.resolve_primary_with_reader(rva, read)?;
    if !f.unwind_ok || f.handler {
        return Some((f.begin, f.end, Vec::new(), Vec::new()));
    }
    let base = index.base;
    let mut init_ranges: Vec<(u64, u64)> = Vec::with_capacity(1 + f.frags.len());
    init_ranges.push((base + f.begin as u64, base + f.end as u64));
    for &(a, b) in &f.frags {
        init_ranges.push((base + a as u64, base + b as u64));
    }
    let prim_begin = f.begin;
    let nocap = |c: Callee| match c {
        Callee::Slot(s) => index.is_nocapture_slot(s),
        Callee::Direct(t) => thunk_is_slot_reader(index, t, read, |s| index.is_nocapture_slot(s)),
    };
    let max4 = |c: Callee| match c {
        Callee::Slot(s) => index.is_max4_arg_slot(s),
        Callee::Direct(t) => thunk_is_slot_reader(index, t, read, |s| index.is_max4_arg_slot(s)),
    };
    let find_frag = |va: u64| {
        let trva = u32::try_from(va.checked_sub(base)?).ok()?;
        let (fb, fe) = index.chain_fragment_for_primary(trva, prim_begin, read)?;
        Some((base + fb as u64, base + fe as u64))
    };
    let resolve_callee = |va: u64| index.resolve_local_callee_with_reader(va, read);
    let find_callee_frag = |callee_prim_va: u64, va: u64| {
        let prva = u32::try_from(callee_prim_va.checked_sub(base)?).ok()?;
        let trva = u32::try_from(va.checked_sub(base)?).ok()?;
        let (fb, fe) = index.chain_fragment_for_primary(trva, prva, read)?;
        Some((base + fb as u64, base + fe as u64))
    };
    let inp = FnInput {
        base,
        bytes: &[],
        ranges: &init_ranges,
        entry: base + f.begin as u64,
        frame_reg: f.frame_reg,
        allocs: &f.allocs,
        saves: &f.saves,
        handler: f.handler,
        unwind_ok: f.unwind_ok,
        nocapture: &nocap,
        max4_arg: Some(&max4),
        readonly: &index.readonly,
        read_mem: Some(read),
        find_chain_frag: Some(&find_frag),
    };
    let (rep, _) =
        escape::analyze_discovered(&inp, cfg, Some(&resolve_callee), Some(&find_callee_frag));
    Some((
        f.begin,
        f.end,
        to_ranges(&rep.exact),
        to_ranges(&rep.derived),
    ))
}

/// Is the direct-call target an import thunk (`jmp [rip+slot]`) for a
/// known non-capturing CRT routine?
fn thunk_is_nocapture(img: &Image<'_>, target: u64) -> bool {
    thunk_is_slot_bytes(img.base, img.bytes, target, |s| img.is_nocapture_slot(s))
}

/// Is the direct-call target an import thunk (`jmp [rip+slot]`) for a
/// known frozen `<= 4`-argument Win64 routine?
fn thunk_is_max4_arg(img: &Image<'_>, target: u64) -> bool {
    thunk_is_slot_bytes(img.base, img.bytes, target, |s| img.is_max4_arg_slot(s))
}

/// Analyse one primary function (and its chained fragments) of `img`.
pub fn analyze_function(img: &Image<'_>, f: &Function, cfg: &Config) -> FnReport {
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(1 + f.frags.len());
    ranges.push((img.base + f.begin as u64, img.base + f.end as u64));
    ranges.extend(
        f.frags
            .iter()
            .map(|&(a, b)| (img.base + a as u64, img.base + b as u64)),
    );
    let nocap = |c: Callee| match c {
        Callee::Slot(s) => img.is_nocapture_slot(s),
        Callee::Direct(t) => thunk_is_nocapture(img, t),
    };
    let max4 = |c: Callee| match c {
        Callee::Slot(s) => img.is_max4_arg_slot(s),
        Callee::Direct(t) => thunk_is_max4_arg(img, t),
    };
    let base = img.base;
    let resolve_callee = |va: u64| img.resolve_local_callee(va);
    let find_callee_frag = |callee_prim_va: u64, va: u64| {
        let prva = u32::try_from(callee_prim_va.checked_sub(base)?).ok()?;
        let trva = u32::try_from(va.checked_sub(base)?).ok()?;
        let (fb, fe) = img.chain_fragment_for_primary(trva, prva)?;
        Some((base + fb as u64, base + fe as u64))
    };
    let inp = FnInput {
        base,
        bytes: img.bytes,
        ranges: &ranges,
        entry: base + f.begin as u64,
        frame_reg: f.frame_reg,
        allocs: &f.allocs,
        saves: &f.saves,
        handler: f.handler,
        unwind_ok: f.unwind_ok,
        nocapture: &nocap,
        max4_arg: Some(&max4),
        readonly: &img.readonly,
        read_mem: None,
        find_chain_frag: None,
    };
    escape::analyze_discovered(&inp, cfg, Some(&resolve_callee), Some(&find_callee_frag)).0
}

/// Merge `(pc, len)` instruction spans into sorted, non-overlapping ranges.
pub fn to_ranges(list: &[(u64, u8)]) -> Vec<AddrRange> {
    let mut v: Vec<(u64, u64)> = list.iter().map(|&(p, l)| (p, p + l as u64)).collect();
    v.sort_unstable();
    let mut out: Vec<AddrRange> = Vec::with_capacity(v.len());
    for (s, e) in v {
        match out.last_mut() {
            Some(r) if s <= r.end => r.end = r.end.max(e),
            _ => out.push(AddrRange::new(s, e)),
        }
    }
    out
}

/// Analyse every `.pdata` function of `img`.
pub fn analyze_image(img: &Image<'_>, cfg: &Config) -> ModuleReport {
    let mut m = ModuleReport {
        pdata_entries: img.pdata_entries,
        ..ModuleReport::default()
    };
    let mut exact = Vec::new();
    let mut derived = Vec::new();
    for f in &img.funcs {
        let r = analyze_function(img, f, cfg);
        m.funcs += 1;
        m.insts += r.insts as u64;
        m.stack_insts += r.stack_insts as u64;
        m.frame_insts += r.frame_insts as u64;
        match r.status {
            Status::Private => m.private += 1,
            Status::Escaped(e) => *m.escaped.entry(e).or_default() += 1,
            Status::Bailed(b) => *m.bailed.entry(b).or_default() += 1,
        }
        m.exact_insts += r.exact.len() as u64;
        m.derived_insts += r.derived.len() as u64;
        exact.extend_from_slice(&r.exact);
        derived.extend_from_slice(&r.derived);
    }
    m.frame_ranges = to_ranges(&exact);
    m.frame_derived_ranges = to_ranges(&derived);
    m
}

#[cfg(test)]
mod tests;
