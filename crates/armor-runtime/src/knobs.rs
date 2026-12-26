//! Environment switches every Armor frontend reads (`armor-arm64ec`,
//! `armor-wow64`, `armor-linux`). An explicit `ARMOR_*` value wins; without
//! one, the equivalent FEX-Emu setting (`FEX_*`, as a launcher configured for
//! FEX already writes it) decides, so one per-game setting means the same
//! thing to FEX and to Armor. Unrecognised values fall through to the next
//! rule.
//!
//! | Armor switch | `ARMOR_*` | FEX fallback | Default |
//! |---|---|---|---|
//! | `strict_tso` | `ARMOR_TSO=strict` (`=proven`, `=game` preset) | none: Armor's `Proven` already keeps TSO | off |
//! | `relax_vector_tso` | `ARMOR_VECTOR_TSO=0/1`, or `ARMOR_TSO=game` / `ARMOR_PROFILE=game` | `FEX_VECTORTSOENABLED=0/1`, then `FEX_TSOENABLED=0` | off (`on` in `game` preset) |
//! | `relax_memcpy_tso` | `ARMOR_MEMCPY_TSO=0/1`, or `ARMOR_TSO=game` / `ARMOR_PROFILE=game` | `FEX_MEMCPYSETTSOENABLED=0/1`, then `FEX_TSOENABLED=0` | off (`on` in `game` preset) |
//! | `relax_stack_tso` | `ARMOR_STACK_TSO=0/1` | none (FEX always relaxes RSP accesses, `IsNonTSOReg`) | on |
//! | `volatile_metadata` | `ARMOR_VMETA=1/0` (alias `FLINT_VMETA=1/0`) | `FEX_VOLATILEMETADATA=0` / `FEX_VOLATILEMETADATAFULL=0` off | on (`Proven` only) |
//! | `x87_full` | `ARMOR_X87=full/reduced` | `FEX_X87REDUCEDPRECISION=0` | off |
//! | `avx` | `ARMOR_AVX=0/1` | `FEX_HOSTFEATURES` has `disableavx` | on (64-bit / Linux) |
//! | `wow64_avx` | `ARMOR_WOW64_AVX=1/0` | none | off (opt-in on 32-bit WoW64) |
//! | `no_afp` | `ARMOR_NO_AFP=1/0` | `FEX_HOSTFEATURES` has `disableafp` | off |
//! | `in_region_loops` | `ARMOR_LOOPS=0/1` | `FEX_MULTIBLOCK=0` | on |
//! | `indirect_ic` | `ARMOR_IC=0` | none | on |
//! | `inline_l1_indirect` | `ARMOR_L1_INDIRECT=0` | none | on |
//! | `inline_ras` | `ARMOR_INLINE_RAS=0/1`, `ARMOR_WOW64_RAS=0/1` (32-bit) | none | 64-bit on, 32-bit off ([`Knobs::inline_ras_for`]) |
//! | `patch_smc` | `ARMOR_PATCH_SMC=0` | none | on |
//! | `checked_inline` | `ARMOR_CHECKED_INLINE=0` | none | on |
//! | `wrap_guard` | `ARMOR_WRAP_GUARD=0` | none | on (WoW64: only if the 4 GiB guard is reserved) |
//! | `pdata_hints` | `ARMOR_PDATA=0` | none | on |
//! | `pdata_whole` | `ARMOR_PDATA=whole` (whole-frame escape model, before 2026-12-12) | none | off |
//! | `x87_pin` | `ARMOR_X87_PIN=0/1` | none | on |
//! | `tso_forward` | `ARMOR_TSO_FORWARD=0` | none | on (`Policy::Proven` only) |
//! | `st_tso` | `ARMOR_ST_TSO=0/1` | none | on (`Policy::Proven` only) |
//! | `hw_tso` | `ARMOR_HW_TSO=0/1` | none | on when host supports HW TSO (`Policy::Proven` only) |
//! | `stats` | `ARMOR_STATS=1` | none | off |
//! | `sample_rip` | `ARMOR_SAMPLE_RIP=1` | none | off |
//!
//! `ARMOR_TSO=strict` also turns the relaxations and volatile metadata off.
//! FEX settings with nothing to map: `FEX_TSOENABLED=1` (Armor's default),
//! `FEX_HALFBARRIERTSOENABLED` (Armor always fences accesses that cross 16
//! bytes, the half-barrier form), `FEX_SMCCHECKS` (Armor always tracks
//! self-modifying code by page protection plus checked pages, FEX's `mtrack`;
//! `none` can't turn it off). FEX has no `FEX_DISABLEAVX`/`FEX_DISABLEAFP`:
//! those are `FEX_HOSTFEATURES` tokens.

use alloc::string::String;
use armor_core::Mode;
use armor_core::policy::Policy;

/// Reads one environment variable (`None` when unset or not ASCII).
pub type Getter<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The resolved switches (see the module table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knobs {
    /// `Policy::Strict`: every guest access stays `Tso`.
    pub strict_tso: bool,
    /// `Options::relax_vector_tso`.
    pub relax_vector_tso: bool,
    /// `Options::relax_memcpy_tso`.
    pub relax_memcpy_tso: bool,
    /// `Options::relax_stack_tso`: RSP/ESP-based accesses and
    /// `push`/`pop`/`call`/`ret` plain, as FEX's `IsNonTSOReg`. On by
    /// default (Snapdragon 8 Gen 2, LEGO Star Wars III: 1 % low 29 → 53 FPS,
    /// no glitches); `ARMOR_STACK_TSO=1` or `ARMOR_TSO=strict` keeps the stack
    /// TSO.
    pub relax_stack_tso: bool,
    /// `Config::volatile_metadata`.
    pub volatile_metadata: bool,
    /// Full 80-bit x87 precision was asked for (`ARMOR_X87=full` or
    /// `FEX_X87REDUCEDPRECISION=0`). Armor has only its `f64` model (plus exact `fild`/`fistp m64`
    /// pairs): frontends report the request, nothing else changes yet.
    pub x87_full: bool,
    /// `Options::avx`.
    pub avx: bool,
    /// `ARMOR_WOW64_AVX=1`: opt-in AVX/AVX2/FMA3/BMI2 on 32-bit WoW64 (default
    /// off; 256-bit AVX2 on 128-bit NEON has higher register pressure alongside
    /// pinned x87 homes `v8..v15`).
    pub wow64_avx: bool,
    /// Mask out host FEAT_AFP.
    pub no_afp: bool,
    /// `Options::in_region_loops`.
    pub in_region_loops: bool,
    /// `Options::indirect_ic`.
    pub indirect_ic: bool,
    /// `Options::inline_l1_indirect`.
    pub inline_l1_indirect: bool,
    /// `ARMOR_INLINE_RAS=1/0`, if set: inline return-stack push/pop at direct
    /// CALLs and RETs. [`Knobs::inline_ras_for`] applies the per-mode default.
    pub inline_ras: Option<bool>,
    /// `ARMOR_WOW64_RAS=1/0`, if set: 32-bit (`Mode::X86`) override for inline
    /// return-stack push/pop (default off in `Mode::X86` to protect 64 KiB L1i).
    pub wow64_ras: Option<bool>,
    /// `Config::patch_smc`: finish small stores into protected code pages in
    /// the fault handler and drop only the regions they overwrite.
    pub patch_smc: bool,
    /// `Config::checked_inline`: Checked regions verify their bytes in an
    /// inline check that links, L1 and in-region loops enter, instead of
    /// in the dispatcher on every entry.
    pub checked_inline: bool,
    /// `Options::wrap_guard` (WoW64): i386 `[x + d]` without the 32-bit
    /// wrap, behind a reserved guard at 4 GiB.
    pub wrap_guard: bool,
    /// Frame-escape proofs from `.pdata` (`Config::pdata_hints`), before
    /// [`Knobs::pdata`] applies the policy.
    pub pdata_hints: bool,
    /// `Config::pdata_whole`: any escape drops the whole function's proofs
    /// (`armor_pdata::Config::WHOLE_FRAME`) instead of only the proofs it
    /// can reach, and no save-slot proofs.
    pub pdata_whole: bool,
    /// `Config::x87_pin`: `Mode::X86` x87 slots in `d8..d15`, regions
    /// compiled for their entry `TOP`.
    pub x87_pin: bool,
    /// `Options::tso_forward`: reuse a `Tso` load's or store's value for a
    /// later `Tso` load where x86-TSO can't tell (`ARMOR_TSO_FORWARD=0`
    /// turns it off). `Policy::Proven` only.
    pub tso_forward: bool,
    /// `Config::st_tso`: sound dynamic single-thread TSO bypass while OS
    /// thread count == 1 (`ARMOR_ST_TSO=0` or `ARMOR_TSO=strict` disable it).
    pub st_tso: bool,
    /// `Options::hw_tso`: use host hardware TSO when supported (`ARMOR_HW_TSO=0`
    /// or `ARMOR_TSO=strict` disable it).
    pub hw_tso: bool,
    /// `Config::stats_log`: a stats line (compiles, misses, flushes, cache,
    /// checkpoint and compile stall times) every 5 s while compiling and at
    /// exit.
    pub stats: bool,
    /// [`crate::sampler::enable`]: sample guest RIPs at polls and print the
    /// top modules every 10 s and at exit (Wine frontends).
    pub sample_rip: bool,
}

impl Default for Knobs {
    /// Every variable unset (`Policy::Proven` with sound `/volatileMetadata`
    /// default-on and strict vector/memcpy TSO unless the `game` preset or an
    /// explicit switch relaxes them).
    fn default() -> Self {
        Knobs {
            strict_tso: false,
            relax_vector_tso: false,
            relax_memcpy_tso: false,
            relax_stack_tso: true,
            volatile_metadata: true,
            x87_full: false,
            avx: true,
            wow64_avx: false,
            no_afp: false,
            in_region_loops: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            inline_ras: None,
            wow64_ras: None,
            patch_smc: true,
            checked_inline: true,
            wrap_guard: true,
            pdata_hints: true,
            pdata_whole: false,
            x87_pin: true,
            tso_forward: true,
            st_tso: true,
            hw_tso: true,
            stats: false,
            sample_rip: false,
        }
    }
}

/// `Some(true)` / `Some(false)` when `var` is `on` / `off`, else `None`.
fn flag(get: Getter<'_>, var: &str, on: &str, off: &str) -> Option<bool> {
    match get(var) {
        Some(v) if v == on => Some(true),
        Some(v) if v == off => Some(false),
        _ => None,
    }
}

/// `FEX_HOSTFEATURES` holds `token` (comma or space separated, any case).
fn host_feature(get: Getter<'_>, token: &str) -> bool {
    get("FEX_HOSTFEATURES").is_some_and(|v| {
        v.split(|c: char| c == ',' || c.is_ascii_whitespace())
            .any(|t| t.eq_ignore_ascii_case(token))
    })
}

impl Knobs {
    /// Game-profile preset (`ARMOR_TSO=game` / `ARMOR_PROFILE=game`): `Proven`
    /// with `/volatileMetadata`, stack relaxation, and FEX-parity vector +
    /// memcpy (`MOVS`/`STOS`) TSO relaxation enabled.
    pub fn game_preset() -> Self {
        Knobs {
            relax_vector_tso: true,
            relax_memcpy_tso: true,
            ..Knobs::default()
        }
    }

    /// Resolve every switch from `get` (see the module table).
    pub fn from_env(get: Getter<'_>) -> Knobs {
        let tso_env = get("ARMOR_TSO");
        let strict_tso = tso_env.as_deref() == Some("strict");
        // `ARMOR_TSO=game` or `ARMOR_PROFILE=game` enables FEX-parity default
        // vector + memcpy TSO relaxation; `ARMOR_TSO=proven` explicitly selects
        // strict vector/memcpy defaults even if `ARMOR_PROFILE=game` is set.
        let game_preset = !strict_tso
            && match tso_env.as_deref() {
                Some("game") => true,
                Some("proven") => false,
                _ => get("ARMOR_PROFILE").as_deref() == Some("game"),
            };
        // FEX's TSOEnabled=0 also drops its vector and memcpy TSO.
        let fex_tso_off = flag(get, "FEX_TSOENABLED", "0", "1") == Some(true);
        let relax = |armor: &str, fex: &str| {
            !strict_tso
                && flag(get, armor, "0", "1")
                    .or_else(|| flag(get, fex, "0", "1"))
                    .unwrap_or(game_preset || fex_tso_off)
        };
        // PE `/volatileMetadata` is sound under `Policy::Proven` (MSVC compiler
        // contract; listed volatile accesses stay TSO with load/store fences)
        // and enabled by default. `ARMOR_VMETA=0`, legacy `FLINT_VMETA=0`,
        // `FEX_VOLATILEMETADATA=0`, `FEX_VOLATILEMETADATAFULL=0`, or
        // `ARMOR_TSO=strict` disable it.
        let volatile_metadata = !strict_tso
            && flag(get, "ARMOR_VMETA", "1", "0")
                .or_else(|| flag(get, "FLINT_VMETA", "1", "0"))
                .unwrap_or_else(|| {
                    flag(get, "FEX_VOLATILEMETADATA", "1", "0") != Some(false)
                        && flag(get, "FEX_VOLATILEMETADATAFULL", "1", "0") != Some(false)
                });
        Knobs {
            strict_tso,
            relax_vector_tso: relax("ARMOR_VECTOR_TSO", "FEX_VECTORTSOENABLED"),
            relax_memcpy_tso: relax("ARMOR_MEMCPY_TSO", "FEX_MEMCPYSETTSOENABLED"),
            // On unless ARMOR_STACK_TSO=1: no FEX setting maps (FEX never
            // keeps RSP accesses TSO), so FEX_TSOENABLED leaves it alone.
            relax_stack_tso: !strict_tso && flag(get, "ARMOR_STACK_TSO", "0", "1").unwrap_or(true),
            volatile_metadata,
            x87_full: flag(get, "ARMOR_X87", "full", "reduced")
                .or_else(|| flag(get, "FEX_X87REDUCEDPRECISION", "0", "1"))
                .unwrap_or(false),
            avx: flag(get, "ARMOR_AVX", "1", "0")
                .unwrap_or_else(|| !host_feature(get, "disableavx")),
            wow64_avx: flag(get, "ARMOR_WOW64_AVX", "1", "0").unwrap_or(false),
            no_afp: flag(get, "ARMOR_NO_AFP", "1", "0")
                .unwrap_or_else(|| host_feature(get, "disableafp")),
            in_region_loops: flag(get, "ARMOR_LOOPS", "1", "0")
                .or_else(|| flag(get, "FEX_MULTIBLOCK", "1", "0"))
                .unwrap_or(true),
            indirect_ic: get("ARMOR_IC").as_deref() != Some("0"),
            inline_l1_indirect: get("ARMOR_L1_INDIRECT").as_deref() != Some("0"),
            inline_ras: flag(get, "ARMOR_INLINE_RAS", "1", "0"),
            wow64_ras: flag(get, "ARMOR_WOW64_RAS", "1", "0"),
            patch_smc: get("ARMOR_PATCH_SMC").as_deref() != Some("0"),
            checked_inline: get("ARMOR_CHECKED_INLINE").as_deref() != Some("0"),
            wrap_guard: get("ARMOR_WRAP_GUARD").as_deref() != Some("0"),
            x87_pin: get("ARMOR_X87_PIN").as_deref() != Some("0"),
            tso_forward: get("ARMOR_TSO_FORWARD").as_deref() != Some("0"),
            st_tso: !strict_tso && get("ARMOR_ST_TSO").as_deref() != Some("0"),
            hw_tso: !strict_tso && get("ARMOR_HW_TSO").as_deref() != Some("0"),
            pdata_hints: get("ARMOR_PDATA").as_deref() != Some("0"),
            pdata_whole: get("ARMOR_PDATA").as_deref() == Some("whole"),
            stats: get("ARMOR_STATS").as_deref() == Some("1"),
            sample_rip: get("ARMOR_SAMPLE_RIP").as_deref() == Some("1"),
        }
    }

    /// The memory-ordering policy.
    pub fn policy(&self) -> Policy {
        if self.strict_tso {
            Policy::Strict
        } else {
            Policy::Proven
        }
    }

    /// `Options::inline_ras` (full push+pop) for `mode`:
    /// - 64-bit (`Mode::X64`): `ARMOR_INLINE_RAS` if set, else on (pinned `x23 = RAS_SP`).
    /// - 32-bit (`Mode::X86`): `ARMOR_WOW64_RAS` if set, else `ARMOR_INLINE_RAS`,
    ///   else off by default (protects 64 KiB L1i on 32-bit games; glue still uses
    ///   pinned `x23 = RAS_SP`).
    pub fn inline_ras_for(&self, mode: Mode) -> bool {
        match mode {
            Mode::X64 => self.inline_ras.unwrap_or(true),
            Mode::X86 => self.wow64_ras.or(self.inline_ras).unwrap_or(false),
        }
    }

    /// `Options::inline_ras_push` (compact 4-insn CALL push only) for `mode`:
    /// - 64-bit (`Mode::X64`): matches [`Self::inline_ras_for`].
    /// - 32-bit (`Mode::X86`): `ARMOR_WOW64_RAS` if set, else `ARMOR_INLINE_RAS`,
    ///   else **on** by default (`+12 B` hot / `-8 B` cold per CALL, eliminating
    ///   the `bl glue.ras_push + ret` round-trip while keeping `RET` compact).
    pub fn inline_ras_push_for(&self, mode: Mode) -> bool {
        match mode {
            Mode::X64 => self.inline_ras.unwrap_or(true),
            Mode::X86 => self.wow64_ras.or(self.inline_ras).unwrap_or(true),
        }
    }

    /// `.pdata` frame proofs: on unless `ARMOR_PDATA=0`, and only under
    /// `Policy::Proven` (they only relax accesses).
    pub fn pdata(&self) -> bool {
        self.pdata_hints && !self.strict_tso
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;
    use alloc::vec::Vec;

    fn knobs(pairs: &[(&str, &str)]) -> Knobs {
        let owned: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Knobs::from_env(&|k: &str| owned.iter().find(|p| p.0 == k).map(|p| p.1.clone()))
    }

    #[test]
    fn defaults_with_nothing_set() {
        let k = knobs(&[]);
        assert_eq!(k, Knobs::default());
        assert_eq!(k.policy(), Policy::Proven);
        assert!(k.pdata());
        assert!(k.volatile_metadata && !k.x87_full && k.avx && !k.no_afp);
        assert!(!k.relax_vector_tso && !k.relax_memcpy_tso && k.relax_stack_tso);
        assert!(k.st_tso && k.hw_tso);
        assert!(!knobs(&[("ARMOR_ST_TSO", "0")]).st_tso);
        assert!(!knobs(&[("ARMOR_HW_TSO", "0")]).hw_tso);
        assert!(!knobs(&[("ARMOR_TSO", "strict")]).st_tso);
        assert!(!knobs(&[("ARMOR_TSO", "strict")]).hw_tso);
        assert!(k.x87_pin);
        assert!(!knobs(&[("ARMOR_X87_PIN", "0")]).x87_pin);
        assert!(knobs(&[("ARMOR_X87_PIN", "1")]).x87_pin);
    }

    #[test]
    fn game_preset_enables_fex_parity_vector_and_memcpy_relaxations() {
        for preset in [("ARMOR_TSO", "game"), ("ARMOR_PROFILE", "game")] {
            let k = knobs(&[preset]);
            assert_eq!(k, Knobs::game_preset());
            assert_eq!(k.policy(), Policy::Proven);
            assert!(k.relax_vector_tso && k.relax_memcpy_tso && k.volatile_metadata);
            // Explicit overrides keep vector or memcpy TSO strict inside the preset.
            let kv = knobs(&[preset, ("ARMOR_VECTOR_TSO", "1")]);
            assert!(!kv.relax_vector_tso && kv.relax_memcpy_tso);
            let km = knobs(&[preset, ("FEX_MEMCPYSETTSOENABLED", "1")]);
            assert!(km.relax_vector_tso && !km.relax_memcpy_tso);
        }
        // ARMOR_TSO=strict always beats ARMOR_PROFILE=game.
        let ks = knobs(&[("ARMOR_PROFILE", "game"), ("ARMOR_TSO", "strict")]);
        assert_eq!(ks.policy(), Policy::Strict);
        assert!(!ks.relax_vector_tso && !ks.relax_memcpy_tso && !ks.volatile_metadata);
        // ARMOR_TSO=proven overrides ARMOR_PROFILE=game.
        let kp = knobs(&[("ARMOR_PROFILE", "game"), ("ARMOR_TSO", "proven")]);
        assert_eq!(kp.policy(), Policy::Proven);
        assert!(!kp.relax_vector_tso && !kp.relax_memcpy_tso && kp.volatile_metadata);
    }

    /// The order every relaxation shares: `ARMOR_TSO=strict`, `ARMOR_*`, the
    /// FEX switch, `FEX_TSOENABLED=0`, off.
    #[test]
    fn tso_relaxations_follow_armor_then_fex() {
        type Pick = fn(&Knobs) -> bool;
        let cases: [(&str, &str, Pick); 2] = [
            ("ARMOR_VECTOR_TSO", "FEX_VECTORTSOENABLED", |k| {
                k.relax_vector_tso
            }),
            ("ARMOR_MEMCPY_TSO", "FEX_MEMCPYSETTSOENABLED", |k| {
                k.relax_memcpy_tso
            }),
        ];
        for (armor, fex, pick) in cases {
            assert!(!pick(&knobs(&[])), "{armor} default");
            assert!(pick(&knobs(&[(fex, "0")])), "{fex}=0");
            assert!(!pick(&knobs(&[(fex, "1")])), "{fex}=1");
            assert!(pick(&knobs(&[(armor, "0")])), "{armor}=0");
            assert!(
                pick(&knobs(&[(armor, "0"), (fex, "1")])),
                "{armor}=0 over {fex}=1"
            );
            assert!(
                !pick(&knobs(&[(armor, "1"), (fex, "0")])),
                "{armor}=1 over {fex}=0"
            );
            // FEX's TSOEnabled=0 (performance / denuvo presets) drops its
            // vector and memcpy TSO too, unless they are set explicitly.
            assert!(
                pick(&knobs(&[("FEX_TSOENABLED", "0")])),
                "{fex} via TSOENABLED=0"
            );
            assert!(!pick(&knobs(&[("FEX_TSOENABLED", "0"), (fex, "1")])));
            assert!(!pick(&knobs(&[("FEX_TSOENABLED", "1")])));
            // ARMOR_TSO=strict wins over everything.
            let k = knobs(&[("ARMOR_TSO", "strict"), (armor, "0"), (fex, "0")]);
            assert!(!pick(&k));
            assert_eq!(k.policy(), Policy::Strict);
            assert!(!k.pdata());
            // Unrecognised values fall through.
            assert!(pick(&knobs(&[(armor, "yes"), (fex, "0")])));
            assert!(pick(&knobs(&[("ARMOR_TSO", "Strict"), (armor, "0")])));
        }
        // Independent switches.
        let k = knobs(&[("ARMOR_VECTOR_TSO", "0"), ("FEX_MEMCPYSETTSOENABLED", "1")]);
        assert!(k.relax_vector_tso && !k.relax_memcpy_tso);
        // FEX_TSOENABLED never makes Armor strict or unsound: the policy stays Proven.
        assert_eq!(knobs(&[("FEX_TSOENABLED", "0")]).policy(), Policy::Proven);
        assert_eq!(knobs(&[("FEX_TSOENABLED", "1")]).policy(), Policy::Proven);
    }

    /// The stack is relaxed by default; `ARMOR_STACK_TSO=1` and
    /// `ARMOR_TSO=strict` keep it TSO, FEX settings never change it.
    #[test]
    fn stack_tso_relaxed_by_default() {
        assert!(knobs(&[]).relax_stack_tso);
        assert!(knobs(&[("ARMOR_STACK_TSO", "0")]).relax_stack_tso);
        assert!(!knobs(&[("ARMOR_STACK_TSO", "1")]).relax_stack_tso);
        // Unrecognised values fall through to the default.
        assert!(knobs(&[("ARMOR_STACK_TSO", "off")]).relax_stack_tso);
        assert!(knobs(&[("FEX_TSOENABLED", "0")]).relax_stack_tso);
        assert!(knobs(&[("FEX_TSOENABLED", "1")]).relax_stack_tso);
        assert!(!knobs(&[("ARMOR_TSO", "strict")]).relax_stack_tso);
        assert!(!knobs(&[("ARMOR_TSO", "strict"), ("ARMOR_STACK_TSO", "0")]).relax_stack_tso);
        let k = knobs(&[("ARMOR_STACK_TSO", "0")]);
        assert!(!k.relax_vector_tso && !k.relax_memcpy_tso);
        assert_eq!(k.policy(), Policy::Proven);
    }

    /// Stack relaxation compiles other code: `.armorcache` files built with
    /// and without it never mix (host-feature word, bit 17).
    #[test]
    fn stack_tso_has_its_own_cache_key_bit() {
        use crate::cache::Config;
        use crate::diskcache::{CacheKey, DEFAULT_BUILD_TAG};
        use crate::hints::PeIdentity;
        use crate::host::HostFeatures;
        let id = PeIdentity {
            image_base: 0x1_4000_0000,
            time_date_stamp: 1,
            size_of_image: 0x1_0000,
            checksum: 2,
            header_hash: 3,
        };
        let key = |relax: bool| {
            let mut cfg = Config::default();
            cfg.opts.policy = Policy::Proven;
            cfg.opts.relax_stack_tso = relax;
            CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, HostFeatures::default(), id)
        };
        let (off, on) = (key(false), key(true));
        assert_eq!(off.opts_bits, on.opts_bits);
        assert_eq!(off.host_features ^ on.host_features, 1 << 17);
    }

    /// Load reuse is on unless `ARMOR_TSO_FORWARD=0`, and `.armorcache` files
    /// built with and without it never mix (host-feature word, bit 20; off
    /// under `Policy::Strict`, where it does nothing).
    #[test]
    fn tso_forward_is_on_with_its_own_cache_key_bit() {
        assert!(knobs(&[]).tso_forward);
        assert!(!knobs(&[("ARMOR_TSO_FORWARD", "0")]).tso_forward);
        assert!(knobs(&[("ARMOR_TSO_FORWARD", "1")]).tso_forward);
        use crate::cache::Config;
        use crate::diskcache::{CacheKey, DEFAULT_BUILD_TAG};
        use crate::hints::PeIdentity;
        use crate::host::HostFeatures;
        let key = |policy, fwd: bool| {
            let mut cfg = Config::default();
            cfg.opts.policy = policy;
            cfg.opts.tso_forward = fwd;
            CacheKey::for_module(
                DEFAULT_BUILD_TAG,
                &cfg,
                HostFeatures::default(),
                PeIdentity::default(),
            )
        };
        let (off, on) = (key(Policy::Proven, false), key(Policy::Proven, true));
        assert_eq!(off.opts_bits, on.opts_bits);
        assert_eq!(off.host_features ^ on.host_features, 1 << 20);
        assert_eq!(
            key(Policy::Strict, false).host_features,
            key(Policy::Strict, true).host_features
        );
    }

    #[test]
    fn sample_rip_is_opt_in() {
        assert!(!knobs(&[]).sample_rip);
        assert!(knobs(&[("ARMOR_SAMPLE_RIP", "1")]).sample_rip);
        assert!(!knobs(&[("ARMOR_SAMPLE_RIP", "0")]).sample_rip);
        assert!(!knobs(&[("ARMOR_SAMPLE_RIP", "yes")]).sample_rip);
    }

    /// PE `/volatileMetadata` is on by default under `Policy::Proven`;
    /// `ARMOR_VMETA=0`, `FEX_VOLATILEMETADATA=0`, `FEX_VOLATILEMETADATAFULL=0`,
    /// or `ARMOR_TSO=strict` disable it.
    #[test]
    fn volatile_metadata_defaults_on_under_proven() {
        assert!(knobs(&[]).volatile_metadata);
        assert!(knobs(&[("ARMOR_VMETA", "1")]).volatile_metadata);
        assert!(!knobs(&[("ARMOR_VMETA", "0")]).volatile_metadata);
        // Legacy FLINT_VMETA kill-switch disables /volatileMetadata when ARMOR_VMETA is unset.
        assert!(!knobs(&[("FLINT_VMETA", "0")]).volatile_metadata);
        assert!(knobs(&[("FLINT_VMETA", "1")]).volatile_metadata);
        assert!(
            !knobs(&[("FLINT_VMETA", "0"), ("FEX_VOLATILEMETADATAFULL", "1")]).volatile_metadata
        );
        assert!(knobs(&[("ARMOR_VMETA", "1"), ("FLINT_VMETA", "0")]).volatile_metadata);
        assert!(!knobs(&[("ARMOR_VMETA", "0"), ("FLINT_VMETA", "1")]).volatile_metadata);
        assert!(!knobs(&[("ARMOR_TSO", "strict"), ("FLINT_VMETA", "1")]).volatile_metadata);
        assert!(knobs(&[("FEX_VOLATILEMETADATAFULL", "1")]).volatile_metadata);
        assert!(!knobs(&[("FEX_VOLATILEMETADATAFULL", "0")]).volatile_metadata);
        // FEX's VolatileMetadata=0 turns its metadata off altogether.
        assert!(
            !knobs(&[
                ("FEX_VOLATILEMETADATA", "0"),
                ("FEX_VOLATILEMETADATAFULL", "1")
            ])
            .volatile_metadata
        );
        // ARMOR_VMETA wins both ways.
        assert!(
            !knobs(&[("ARMOR_VMETA", "0"), ("FEX_VOLATILEMETADATAFULL", "1")]).volatile_metadata
        );
        assert!(knobs(&[("ARMOR_VMETA", "1"), ("FEX_VOLATILEMETADATA", "0")]).volatile_metadata);
        // Strict TSO has no relaxations at all.
        assert!(!knobs(&[("ARMOR_TSO", "strict"), ("ARMOR_VMETA", "1")]).volatile_metadata);
        assert!(!knobs(&[("ARMOR_TSO", "strict")]).volatile_metadata);
    }

    /// The crash ladder's x87 step (`FEX_X87REDUCEDPRECISION=0`) and
    /// `ARMOR_X87`; the presets' `1` (and FEX's unset default) stay reduced.
    #[test]
    fn x87_precision_request() {
        assert!(!knobs(&[]).x87_full);
        assert!(!knobs(&[("FEX_X87REDUCEDPRECISION", "1")]).x87_full);
        assert!(knobs(&[("FEX_X87REDUCEDPRECISION", "0")]).x87_full);
        assert!(knobs(&[("ARMOR_X87", "full")]).x87_full);
        assert!(!knobs(&[("ARMOR_X87", "reduced"), ("FEX_X87REDUCEDPRECISION", "0")]).x87_full);
        assert!(knobs(&[("ARMOR_X87", "full"), ("FEX_X87REDUCEDPRECISION", "1")]).x87_full);
    }

    /// `FEX_HOSTFEATURES` tokens and the stability step's `FEX_MULTIBLOCK=0`.
    #[test]
    fn host_features_and_multiblock() {
        let k = knobs(&[("FEX_HOSTFEATURES", "disableavx,disableafp")]);
        assert!(!k.avx && k.no_afp);
        let k = knobs(&[("FEX_HOSTFEATURES", "DisableAFP disablerpres")]);
        assert!(k.avx && k.no_afp);
        // Substrings are not tokens.
        assert!(knobs(&[("FEX_HOSTFEATURES", "disableavx2")]).avx);
        // ARMOR_* wins.
        assert!(knobs(&[("ARMOR_AVX", "1"), ("FEX_HOSTFEATURES", "disableavx")]).avx);
        assert!(!knobs(&[("ARMOR_AVX", "0")]).avx);
        assert!(!knobs(&[("ARMOR_NO_AFP", "0"), ("FEX_HOSTFEATURES", "disableafp")]).no_afp);
        assert!(knobs(&[("ARMOR_NO_AFP", "1")]).no_afp);

        assert!(!knobs(&[("FEX_MULTIBLOCK", "0")]).in_region_loops);
        assert!(knobs(&[("FEX_MULTIBLOCK", "1")]).in_region_loops);
        assert!(knobs(&[("ARMOR_LOOPS", "1"), ("FEX_MULTIBLOCK", "0")]).in_region_loops);
        assert!(!knobs(&[("ARMOR_LOOPS", "0")]).in_region_loops);

        let k = knobs(&[
            ("ARMOR_IC", "0"),
            ("ARMOR_L1_INDIRECT", "0"),
            ("ARMOR_PDATA", "0"),
            ("ARMOR_INLINE_RAS", "0"),
            ("ARMOR_PATCH_SMC", "0"),
            ("ARMOR_WRAP_GUARD", "0"),
            ("ARMOR_CHECKED_INLINE", "0"),
        ]);
        assert!(!k.indirect_ic && !k.inline_l1_indirect && !k.pdata_hints && !k.pdata());
        assert!(!k.inline_ras_for(Mode::X64) && !k.inline_ras_for(Mode::X86));
        assert!(!k.inline_ras_push_for(Mode::X64) && !k.inline_ras_push_for(Mode::X86));
        assert!(!k.patch_smc && !k.wrap_guard && !k.checked_inline);
        let d = knobs(&[]);
        assert!(d.patch_smc && d.wrap_guard && d.pdata() && !d.pdata_whole && d.checked_inline);
        let w = knobs(&[("ARMOR_PDATA", "whole")]);
        assert!(w.pdata() && w.pdata_whole);
    }

    /// Inline RAS: full push+pop is on by default for 64-bit and off for 32-bit
    /// (`Mode::X86`), while compact 4-insn `inline_ras_push` defaults on for
    /// both; `ARMOR_WOW64_RAS=1/0` overrides both on 32-bit, `ARMOR_INLINE_RAS=1/0`
    /// overrides both on both modes (when `ARMOR_WOW64_RAS` is unset).
    #[test]
    fn inline_ras_defaults_per_mode() {
        let d = knobs(&[]);
        assert_eq!(d.inline_ras, None);
        assert_eq!(d.wow64_ras, None);
        assert!(d.inline_ras_for(Mode::X64) && !d.inline_ras_for(Mode::X86));
        assert!(d.inline_ras_push_for(Mode::X64) && d.inline_ras_push_for(Mode::X86));
        let w_on = knobs(&[("ARMOR_WOW64_RAS", "1")]);
        assert!(w_on.inline_ras_for(Mode::X64) && w_on.inline_ras_for(Mode::X86));
        assert!(w_on.inline_ras_push_for(Mode::X64) && w_on.inline_ras_push_for(Mode::X86));
        let w_off = knobs(&[("ARMOR_WOW64_RAS", "0"), ("ARMOR_INLINE_RAS", "1")]);
        assert!(w_off.inline_ras_for(Mode::X64) && !w_off.inline_ras_for(Mode::X86));
        assert!(w_off.inline_ras_push_for(Mode::X64) && !w_off.inline_ras_push_for(Mode::X86));
        let on = knobs(&[("ARMOR_INLINE_RAS", "1")]);
        assert!(on.inline_ras_for(Mode::X64) && on.inline_ras_for(Mode::X86));
        assert!(on.inline_ras_push_for(Mode::X64) && on.inline_ras_push_for(Mode::X86));
        let off = knobs(&[("ARMOR_INLINE_RAS", "0")]);
        assert!(!off.inline_ras_for(Mode::X64) && !off.inline_ras_for(Mode::X86));
        assert!(!off.inline_ras_push_for(Mode::X64) && !off.inline_ras_push_for(Mode::X86));
        let other = knobs(&[("ARMOR_INLINE_RAS", "yes"), ("ARMOR_WOW64_RAS", "yes")]);
        assert!(other.inline_ras_for(Mode::X64) && !other.inline_ras_for(Mode::X86));
        assert!(other.inline_ras_push_for(Mode::X64) && other.inline_ras_push_for(Mode::X86));
    }

    /// 32-bit WoW64 AVX/AVX2/FMA3/BMI2 is strictly opt-in via `ARMOR_WOW64_AVX=1`.
    #[test]
    fn wow64_avx_is_opt_in() {
        assert!(!knobs(&[]).wow64_avx);
        assert!(knobs(&[("ARMOR_WOW64_AVX", "1")]).wow64_avx);
        assert!(!knobs(&[("ARMOR_WOW64_AVX", "0")]).wow64_avx);
        assert!(!knobs(&[("ARMOR_WOW64_AVX", "yes")]).wow64_avx);
    }

    /// Typical launcher FEX presets and fallback steps as Armor sees them.
    #[test]
    fn fex_presets_and_fallback_steps() {
        let performance_tso = [
            ("FEX_TSOENABLED", "1"),
            ("FEX_VECTORTSOENABLED", "0"),
            ("FEX_MEMCPYSETTSOENABLED", "0"),
            ("FEX_HALFBARRIERTSOENABLED", "1"),
            ("FEX_X87REDUCEDPRECISION", "1"),
            ("FEX_MULTIBLOCK", "1"),
        ];
        let k = knobs(&performance_tso);
        assert_eq!(k.policy(), Policy::Proven);
        assert!(k.relax_vector_tso && k.relax_memcpy_tso);
        assert!(!k.x87_full && k.in_region_loops && k.volatile_metadata);

        // Compatibility: vector + memcpy TSO back on, full x87 precision.
        let mut compat = performance_tso;
        compat[1].1 = "1";
        compat[2].1 = "1";
        compat[4].1 = "0";
        let k = knobs(&compat);
        assert!(!k.relax_vector_tso && !k.relax_memcpy_tso && k.x87_full && k.in_region_loops);

        // Stability: also no multiblock (Armor: no in-region loops).
        let mut stability = compat;
        stability[5].1 = "0";
        assert!(!knobs(&stability).in_region_loops);

        // The experiment adds volatile metadata on top of the preset.
        let mut with_vmeta: Vec<(&str, &str)> = performance_tso.to_vec();
        with_vmeta.push(("FEX_VOLATILEMETADATAFULL", "1"));
        assert!(knobs(&with_vmeta).volatile_metadata);
    }
}
