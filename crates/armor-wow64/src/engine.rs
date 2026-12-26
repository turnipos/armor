//! Where the `Mode::X86` core meets the WoW64 DLL (docs/ARCHITECTURE.md,
//! WoW64).
//!
//! 1. [`x86_options`]: the translator options for 32-bit guest code.
//! 2. [`STATE_CONVENTIONS`]: the 32-bit `CpuState` contract (`armor_core::state`).
//! 3. Guest exits: the bridge is reached through `Stop::Native { rip }` (a
//!    `call` to the bridge page, never translated) or through
//!    `Reason::Wow64Syscall` / `Reason::Wow64UnixCall` (a translated
//!    `int 0x2e` / `int 0x2f`); guest exceptions through `Stop::Fault`
//!    ([`crate::bridge::raise_for`]).

use armor_core::policy::Policy;
use armor_core::{Mode, Options};

/// Runtime switches (`ARMOR_*`, then FEX-compatible `FEX_*` settings), shared
/// with the ARM64EC DLL and armor-linux: `armor_runtime::knobs`.
pub use armor_runtime::knobs::Knobs;

/// An environment variable into a caller buffer (UTF-16 units; `None` when
/// unset or longer than the buffer): what `sim::process_init` may read
/// before Armor's heap exists.
pub type RawGetter<'a> = &'a dyn Fn(&str, &mut [u16; 64]) -> Option<usize>;

/// [`Knobs::wrap_guard`] without allocating. `sim::process_init` reserves the
/// 4 GiB guard before the heap's high reservation (which could land on it)
/// and creates the heap before [`Knobs::from_env`] (its getter builds
/// `String`s: before the heap they hit a null allocator, `handle_alloc_error`,
/// and Wine's unwinder spun on the `brk`, hanging every 32-bit game whenever
/// a `FEX_*`/`ARMOR_*` variable was set).
pub fn wrap_guard_wanted(get: RawGetter<'_>) -> bool {
    let mut b = [0u16; 64];
    !matches!(get("ARMOR_WRAP_GUARD", &mut b), Some(1) if b[0] == u16::from(b'0'))
}

/// Translator options for 32-bit WoW64 guest code. `base` carries the host
/// features. The guest is mapped 1:1 in the low 4 GiB (`guest_base` 0). AVX /
/// AVX2 / FMA3 / BMI2 are opt-in via `ARMOR_WOW64_AVX=1` (default off; when
/// requested, `sim::process_init` intersects with the runtime
/// `WOW64_CONTEXT_XSTATE` probe).
pub fn x86_options(base: Options, k: Knobs) -> Option<Options> {
    let mut features = base.features;
    if k.no_afp {
        features.afp = false;
    }
    Some(Options {
        mode: Mode::X86,
        guest_base: 0,
        policy: if k.strict_tso {
            Policy::Strict
        } else {
            Policy::Proven
        },
        relax_vector_tso: !k.strict_tso && k.relax_vector_tso,
        relax_memcpy_tso: !k.strict_tso && k.relax_memcpy_tso,
        relax_stack_tso: !k.strict_tso && k.relax_stack_tso,
        features,
        fuel_poll: false,
        in_region_loops: k.in_region_loops,
        indirect_ic: k.indirect_ic,
        inline_l1_indirect: k.inline_l1_indirect,
        // Full inline RAS (push+pop) off unless `ARMOR_WOW64_RAS=1` or `ARMOR_INLINE_RAS=1`;
        // compact 4-insn `inline_ras_push` defaults on for `Mode::X86`.
        inline_ras: k.inline_ras_for(Mode::X86),
        inline_ras_push: k.inline_ras_push_for(Mode::X86),
        // `sim::process_init` keeps it only once the 4 GiB guard is reserved.
        wrap_guard: k.wrap_guard,
        // Off unless `ARMOR_WOW64_AVX=1` (and not disabled via `ARMOR_AVX=0`);
        // `sim::process_init` keeps it only once `WOW64_CONTEXT_XSTATE` is verified.
        avx: k.avx && k.wow64_avx,
        tso_forward: k.tso_forward,
        immutable_teb: true,
        ..base
    })
}

/// Total byte budget across simultaneously resident `fp32::Index` tables in
/// `PDATA32`. Typical 32-bit game + system DLL working sets (6–8 DLLs) total
/// ~8 MiB and stay resident with zero rebuild thrashing, while pathological
/// multi-DLL loads still evict LRU indexes cleanly.
pub const PDATA_INDEX_BUDGET_BYTES: usize = 16 << 20;

/// Pick up to `out.len()` least-recently-used built module indices (excluding
/// `skip_idx`) to evict so `sum(resident_bytes) + incoming_bytes <= budget_bytes`.
/// Never allocates (safe inside the `PDATA32` leaf lock).
pub fn select_pdata_evictions<T>(
    items: &[T],
    skip_idx: usize,
    incoming_bytes: usize,
    budget_bytes: usize,
    bytes_and_tick: impl Fn(&T) -> Option<(usize, u64)>,
    out: &mut [usize],
) -> usize {
    let mut total = incoming_bytes;
    for (i, item) in items.iter().enumerate() {
        if i != skip_idx
            && let Some((bytes, _)) = bytes_and_tick(item)
        {
            total = total.saturating_add(bytes);
        }
    }
    let mut n = 0usize;
    while total > budget_bytes && n < out.len() {
        let mut best: Option<(usize, usize, u64)> = None;
        for (i, item) in items.iter().enumerate() {
            if i == skip_idx || out[..n].contains(&i) {
                continue;
            }
            if let Some((bytes, tick)) = bytes_and_tick(item)
                && best.is_none_or(|(_, _, bt)| tick < bt)
            {
                best = Some((i, bytes, tick));
            }
        }
        let Some((vpos, vbytes, _)) = best else {
            break;
        };
        out[n] = vpos;
        n += 1;
        total = total.saturating_sub(vbytes);
    }
    n
}

/// Whether a `Cold` (LRU-evicted) module still has an unanalyzed candidate
/// anchor for `rva` using its preserved `roots` + `verified` tables. Returning
/// `false` avoids rebuilding the full `fp32::Index` when nothing remains to
/// analyze near `rva`.
pub fn pdata_cold_needs_rebuild<T>(
    roots: &[u32],
    verified: &[u32],
    analyzed: &[T],
    entry_of: impl Fn(&T) -> u32,
    failed: &[u32],
    rva: u32,
) -> bool {
    pick_pdata_cands(roots, verified, analyzed, entry_of, failed, rva).1 > 0
}

/// Pick up to 4 nearest unanalyzed candidate anchors `<= rva` (within 64 KiB)
/// from `roots` and `verified`. Stops walking earlier anchors once an already-
/// analyzed function entry is reached (since valid analyzed functions are
/// non-overlapping and `m.analyzed[k - 1]` cannot match an earlier function),
/// while continuing past `failed` anchors in case an interior false root bailed.
pub fn pick_pdata_cands<T>(
    roots: &[u32],
    verified: &[u32],
    analyzed: &[T],
    entry_of: impl Fn(&T) -> u32,
    failed: &[u32],
    rva: u32,
) -> ([u32; 4], usize) {
    const MAX_FN_BYTES: u32 = 64 << 10;
    let mut raw = [0u32; 6];
    let mut n = 0usize;
    let kr = roots.partition_point(|&x| x <= rva);
    for &e in roots[..kr].iter().rev().take(3) {
        if rva - e < MAX_FN_BYTES {
            raw[n] = e;
            n += 1;
        }
    }
    let kv = verified.partition_point(|&x| x <= rva);
    for &e in verified[..kv].iter().rev().take(3) {
        if rva - e < MAX_FN_BYTES {
            raw[n] = e;
            n += 1;
        }
    }
    // Sort descending (at most 6 elements).
    for i in 1..n {
        let v = raw[i];
        let mut j = i;
        while j > 0 && raw[j - 1] < v {
            raw[j] = raw[j - 1];
            j -= 1;
        }
        raw[j] = v;
    }
    let mut out = [0u32; 4];
    let mut m = 0usize;
    let mut prev = u32::MAX;
    for &e in &raw[..n] {
        if e == prev {
            continue;
        }
        prev = e;
        if analyzed.binary_search_by_key(&e, &entry_of).is_ok() {
            break;
        }
        if failed.binary_search(&e).is_ok() {
            continue;
        }
        out[m] = e;
        m += 1;
        if m == out.len() {
            break;
        }
    }
    (out, m)
}

/// What the WoW64 DLL assumes about a 32-bit `CpuState` (checked by the
/// `context` and `bridge` tests, relied on by the simulator).
pub const STATE_CONVENTIONS: &[(&str, &str)] = &[
    (
        "gpr[0..4], gpr[5..8]",
        "EAX ECX EDX EBX, EBP ESI EDI, zero-extended",
    ),
    (
        "gpr[12] (state::X86_ESP)",
        "ESP, zero-extended (CpuState::esp / set_esp)",
    ),
    (
        "gpr[4]",
        "16-byte-aligned host stack (the glue loads it into SP); never guest ESP",
    ),
    ("rip", "EIP, < 2^32; the core wraps EIP arithmetic at 4 GiB"),
    (
        "seg_base[0]",
        "FS base = 32-bit TEB (TEB64 + WowTebOffset); set at every Simulate entry",
    ),
    ("seg_base[1]", "GS base = 0"),
    (
        "nzcv/pf/af/df/eflags_sys",
        "EFLAGS, as armor_runtime::flags packs it; IF reads as 1",
    ),
    (
        "x87_*",
        "the x87 stack in f64 (physical slots), FCW/FSW/FTW; binary80 only at context boundaries",
    ),
    (
        "mxcsr, xmm[0..8], ymm_hi[0..8]",
        "SSE/AVX state (ymm_hi[0..8] bridged via WOW64_CONTEXT_XSTATE when available; xmm/ymm_hi[8..16] unused)",
    ),
    ("rt[W_POLL] low 32 bits", "the CPU area's SuspendDoorbell"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_select_the_32_bit_core() {
        let base = Options {
            features: armor_core::Features::BASELINE,
            ..Options::default()
        };
        let o = x86_options(base, Knobs::default()).unwrap();
        assert_eq!(o.mode, Mode::X86);
        assert_eq!(o.guest_base, 0);
        assert_eq!(o.policy, Policy::Proven);
        assert!(!o.fuel_poll);
        assert!(
            !o.avx,
            "32-bit default: AVX/AVX2 off (opt-in via ARMOR_WOW64_AVX=1)"
        );
        let opt_in_avx = Knobs {
            wow64_avx: true,
            ..Knobs::default()
        };
        assert!(
            x86_options(base, opt_in_avx).unwrap().avx,
            "ARMOR_WOW64_AVX=1 enables AVX (process_init gates on WOW64_CONTEXT_XSTATE)"
        );
        let no_avx = Knobs {
            avx: false,
            wow64_avx: true,
            ..Knobs::default()
        };
        assert!(
            !x86_options(base, no_avx).unwrap().avx,
            "ARMOR_AVX=0 overrides ARMOR_WOW64_AVX=1"
        );
        assert!(o.in_region_loops && o.indirect_ic && o.inline_l1_indirect);
        assert!(
            !o.inline_ras,
            "32-bit default: inline RAS pop off (opt-in via ARMOR_WOW64_RAS=1)"
        );
        assert!(
            o.inline_ras_push,
            "32-bit default: compact inline RAS push on (opt-out via ARMOR_INLINE_RAS=0)"
        );
        let opt_in_ras = Knobs {
            wow64_ras: Some(true),
            ..Knobs::default()
        };
        let opt_in_o = x86_options(base, opt_in_ras).unwrap();
        assert!(
            opt_in_o.inline_ras && opt_in_o.inline_ras_push,
            "ARMOR_WOW64_RAS=1"
        );
        let no_ras = Knobs {
            inline_ras: Some(false),
            ..Knobs::default()
        };
        let no_ras_o = x86_options(base, no_ras).unwrap();
        assert!(
            !no_ras_o.inline_ras && !no_ras_o.inline_ras_push,
            "ARMOR_INLINE_RAS=0"
        );
        assert!(o.tso_forward, "load reuse on by default");
        let no_fwd = Knobs {
            tso_forward: false,
            ..Knobs::default()
        };
        assert!(
            !x86_options(base, no_fwd).unwrap().tso_forward,
            "ARMOR_TSO_FORWARD=0"
        );
        assert!(
            o.wrap_guard,
            "asked for; process_init drops it without the guard"
        );
        assert_eq!(
            o.features,
            armor_core::Features::BASELINE,
            "host features kept"
        );
        let s = x86_options(
            base,
            Knobs {
                strict_tso: true,
                relax_vector_tso: true,
                relax_memcpy_tso: true,
                relax_stack_tso: true,
                in_region_loops: false,
                indirect_ic: false,
                inline_l1_indirect: false,
                inline_ras: Some(false),
                wrap_guard: false,
                ..Knobs::default()
            },
        )
        .unwrap();
        assert_eq!(s.policy, Policy::Strict);
        assert!(
            !s.relax_vector_tso,
            "strict_tso must override relax_vector_tso"
        );
        assert!(
            !s.relax_memcpy_tso,
            "strict_tso must override relax_memcpy_tso"
        );
        assert!(
            !s.relax_stack_tso,
            "strict_tso must override relax_stack_tso"
        );
        assert!(
            !s.in_region_loops
                && !s.indirect_ic
                && !s.inline_l1_indirect
                && !s.inline_ras
                && !s.inline_ras_push
        );
        assert!(!s.wrap_guard);
        assert!(STATE_CONVENTIONS.iter().any(|(k, _)| k.contains("X86_ESP")));
        assert!(Knobs::default().pdata());
        assert!(
            !Knobs {
                strict_tso: true,
                ..Knobs::default()
            }
            .pdata()
        );
        assert!(
            !Knobs {
                pdata_hints: false,
                ..Knobs::default()
            }
            .pdata()
        );
        // armor_core keeps the slots this crate relies on.
        assert_eq!(armor_core::state::X86_ESP, 12);
        assert_eq!(crate::context::gpr::ESP, armor_core::state::X86_ESP);
    }

    #[test]
    fn env_precedence_for_vector_tso_and_no_afp() {
        let parse = |vars: &[(&str, &str)]| {
            Knobs::from_env(&|k: &str| {
                vars.iter()
                    .find(|&&(ek, _)| ek == k)
                    .map(|&(_, v)| alloc::string::String::from(v))
            })
        };
        let opts_for = |vars: &[(&str, &str)]| {
            let base = Options {
                features: armor_core::Features::MODERN,
                ..Options::default()
            };
            x86_options(base, parse(vars)).unwrap()
        };

        // 5. Default (unset): Proven, strict vector TSO (relax_vector_tso = false), AFP kept.
        let o = opts_for(&[]);
        assert_eq!(o.policy, Policy::Proven);
        assert!(!o.relax_vector_tso);
        assert!(o.features.afp);

        // 5b. FEX_VECTORTSOENABLED=1 (compat rungs 1/2): strict vector TSO.
        let o = opts_for(&[("FEX_VECTORTSOENABLED", "1")]);
        assert_eq!(o.policy, Policy::Proven);
        assert!(!o.relax_vector_tso);

        // 4. FEX_VECTORTSOENABLED=0 (a performance preset): relaxed vector TSO.
        let o = opts_for(&[("FEX_VECTORTSOENABLED", "0")]);
        assert_eq!(o.policy, Policy::Proven);
        assert!(o.relax_vector_tso);

        // 3. ARMOR_VECTOR_TSO=0 overrides FEX_VECTORTSOENABLED=1 (and unset).
        assert!(opts_for(&[("ARMOR_VECTOR_TSO", "0")]).relax_vector_tso);
        assert!(
            opts_for(&[("ARMOR_VECTOR_TSO", "0"), ("FEX_VECTORTSOENABLED", "1")]).relax_vector_tso
        );

        // 2. ARMOR_VECTOR_TSO=1 overrides FEX_VECTORTSOENABLED=0.
        let o = opts_for(&[("ARMOR_VECTOR_TSO", "1"), ("FEX_VECTORTSOENABLED", "0")]);
        assert_eq!(o.policy, Policy::Proven);
        assert!(!o.relax_vector_tso);

        // 1. ARMOR_TSO=strict always wins over both ARMOR_VECTOR_TSO=0 and FEX_VECTORTSOENABLED=0.
        let o = opts_for(&[
            ("ARMOR_TSO", "strict"),
            ("ARMOR_VECTOR_TSO", "0"),
            ("FEX_VECTORTSOENABLED", "0"),
        ]);
        assert_eq!(o.policy, Policy::Strict);
        assert!(!o.relax_vector_tso);

        // ARMOR_NO_AFP=1 disables host FEAT_AFP while preserving other features.
        let o = opts_for(&[("ARMOR_NO_AFP", "1")]);
        assert!(!o.features.afp);
        assert!(o.features.flagm2);
        assert!(opts_for(&[("ARMOR_NO_AFP", "0")]).features.afp);
    }

    #[test]
    fn env_precedence_for_memcpy_tso() {
        let parse = |vars: &[(&str, &str)]| {
            Knobs::from_env(&|k: &str| {
                vars.iter()
                    .find(|&&(ek, _)| ek == k)
                    .map(|&(_, v)| alloc::string::String::from(v))
            })
        };
        let opts_for = |vars: &[(&str, &str)]| {
            let base = Options {
                features: armor_core::Features::MODERN,
                ..Options::default()
            };
            x86_options(base, parse(vars)).unwrap()
        };

        // 5. Default (unset): strict.
        assert!(!opts_for(&[]).relax_memcpy_tso);
        // 5b. FEX_MEMCPYSETTSOENABLED=1: strict.
        assert!(!opts_for(&[("FEX_MEMCPYSETTSOENABLED", "1")]).relax_memcpy_tso);
        // 4. FEX_MEMCPYSETTSOENABLED=0 (performance-tso preset): relaxed.
        let o = opts_for(&[("FEX_MEMCPYSETTSOENABLED", "0")]);
        assert_eq!(o.policy, Policy::Proven);
        assert!(o.relax_memcpy_tso);
        // 3. ARMOR_MEMCPY_TSO=0 relaxes, even over FEX_MEMCPYSETTSOENABLED=1.
        assert!(opts_for(&[("ARMOR_MEMCPY_TSO", "0")]).relax_memcpy_tso);
        assert!(
            opts_for(&[("ARMOR_MEMCPY_TSO", "0"), ("FEX_MEMCPYSETTSOENABLED", "1")])
                .relax_memcpy_tso
        );
        // 2. ARMOR_MEMCPY_TSO=1 overrides FEX_MEMCPYSETTSOENABLED=0.
        assert!(
            !opts_for(&[("ARMOR_MEMCPY_TSO", "1"), ("FEX_MEMCPYSETTSOENABLED", "0")])
                .relax_memcpy_tso
        );
        // 1. ARMOR_TSO=strict wins over everything.
        let o = opts_for(&[
            ("ARMOR_TSO", "strict"),
            ("ARMOR_MEMCPY_TSO", "0"),
            ("FEX_MEMCPYSETTSOENABLED", "0"),
        ]);
        assert_eq!(o.policy, Policy::Strict);
        assert!(!o.relax_memcpy_tso);
        // Independent of vector TSO.
        let o = opts_for(&[("FEX_MEMCPYSETTSOENABLED", "0")]);
        assert!(!o.relax_vector_tso);
        let o = opts_for(&[("FEX_VECTORTSOENABLED", "0")]);
        assert!(o.relax_vector_tso && !o.relax_memcpy_tso);
        // Stack relaxation (FEX `IsNonTSOReg` parity) is on by default and
        // independent: ARMOR_STACK_TSO=1 or ARMOR_TSO=strict turn it off.
        let o = opts_for(&[]);
        assert!(o.relax_stack_tso && !o.relax_memcpy_tso && !o.relax_vector_tso);
        assert_eq!(o.policy, Policy::Proven);
        assert!(opts_for(&[("FEX_TSOENABLED", "0")]).relax_stack_tso);
        assert!(opts_for(&[("ARMOR_STACK_TSO", "0")]).relax_stack_tso);
        assert!(!opts_for(&[("ARMOR_STACK_TSO", "1")]).relax_stack_tso);
        assert!(!opts_for(&[("ARMOR_TSO", "strict")]).relax_stack_tso);
    }

    #[test]
    fn pick_pdata_cands_stops_at_analyzed_but_skips_failed() {
        let roots = [0x1000u32, 0x1100, 0x1200, 0x1300];
        let verified = [0x1250u32];
        // 0x1200 is already analyzed (and did not cover 0x1350): do not walk past it to 0x1100/0x1000.
        let analyzed = [0x1200u32];
        // 0x1300 bailed (e.g. false interior root): skip it and still consider 0x1250.
        let failed = [0x1300u32];
        let (cands, n) = pick_pdata_cands(&roots, &verified, &analyzed, |&e| e, &failed, 0x1350);
        assert_eq!(&cands[..n], &[0x1250]);

        // If the nearest anchor itself is already analyzed, return 0 candidates (no wasted walk).
        let analyzed2 = [0x1300u32];
        let (_, n2) = pick_pdata_cands(&roots, &verified, &analyzed2, |&e| e, &[], 0x1350);
        assert_eq!(n2, 0);

        // Dedup between roots and verified and respect the 64 KiB cap.
        let (cands3, n3) = pick_pdata_cands(
            &[0x1000, 0x2_0000],
            &[0x2_0000],
            &[],
            |&e: &u32| e,
            &[],
            0x2_0040,
        );
        assert_eq!(&cands3[..n3], &[0x2_0000]);
    }

    #[test]
    fn pdata_byte_budget_keeps_active_dlls_without_thrash_and_evicts_over_budget() {
        #[derive(Clone)]
        struct Mod {
            bytes: usize,
            built: bool,
            last_use: u64,
        }
        // Realistic 6-DLL 32-bit game working set (~8.4 MiB < 16 MiB budget):
        // t6zm, steamclient, d3d9, ucrtbase, kernelbase, ntdll.
        let mut mods = [
            Mod {
                bytes: 2_800_000,
                built: false,
                last_use: 0,
            },
            Mod {
                bytes: 2_000_000,
                built: false,
                last_use: 0,
            },
            Mod {
                bytes: 1_200_000,
                built: false,
                last_use: 0,
            },
            Mod {
                bytes: 900_000,
                built: false,
                last_use: 0,
            },
            Mod {
                bytes: 800_000,
                built: false,
                last_use: 0,
            },
            Mod {
                bytes: 700_000,
                built: false,
                last_use: 0,
            },
        ];
        let mut clock = 1u64;
        let mut builds = 0usize;
        let mut evictions = 0usize;
        for q in 0..4_000usize {
            let idx = q % mods.len();
            clock += 1;
            if mods[idx].built {
                mods[idx].last_use = clock;
                continue;
            }
            let incoming = mods[idx].bytes;
            let mut victims = [0usize; 16];
            let nv = select_pdata_evictions(
                &mods,
                idx,
                incoming,
                PDATA_INDEX_BUDGET_BYTES,
                |m| m.built.then_some((m.bytes, m.last_use)),
                &mut victims,
            );
            for &v in &victims[..nv] {
                mods[v].built = false;
                evictions += 1;
            }
            mods[idx].built = true;
            mods[idx].last_use = clock;
            builds += 1;
        }
        assert_eq!(builds, 6, ">4 active DLLs under 16 MiB must never thrash");
        assert_eq!(evictions, 0);

        // Now add a pathological 12 MiB DLL (total 20.4 MiB > 16 MiB): must evict
        // the oldest LRU DLLs until resident <= 16 MiB.
        let mut extended = mods.to_vec();
        extended.push(Mod {
            bytes: 12 << 20,
            built: false,
            last_use: 0,
        });
        let pos = extended.len() - 1;
        let mut victims = [0usize; 16];
        let nv = select_pdata_evictions(
            &extended,
            pos,
            extended[pos].bytes,
            PDATA_INDEX_BUDGET_BYTES,
            |m| m.built.then_some((m.bytes, m.last_use)),
            &mut victims,
        );
        assert!(nv >= 2, "must evict oldest DLLs to stay within 16 MiB");
        for &v in &victims[..nv] {
            extended[v].built = false;
        }
        extended[pos].built = true;
        let total: usize = extended.iter().filter(|m| m.built).map(|m| m.bytes).sum();
        assert!(
            total <= PDATA_INDEX_BUDGET_BYTES,
            "resident {total} exceeded budget {PDATA_INDEX_BUDGET_BYTES}"
        );
    }

    #[test]
    fn pdata_cold_module_skips_rebuild_when_no_candidate_remains() {
        let roots = [0x1000u32, 0x1200, 0x1400];
        let verified = [0x1300u32];
        // Both nearby anchors (0x1400 analyzed, 0x1300 failed) already processed:
        // querying 0x1480 while Cold must NOT trigger a full DLL rebuild.
        assert!(!pdata_cold_needs_rebuild(
            &roots,
            &verified,
            &[0x1400u32],
            |&e| e,
            &[0x1300u32],
            0x1480,
        ));
        // Querying 0x1280 where 0x1200 is still unanalyzed DOES need a rebuild.
        assert!(pdata_cold_needs_rebuild(
            &roots,
            &verified,
            &[0x1400u32],
            |&e| e,
            &[0x1300u32],
            0x1280,
        ));
    }
}
