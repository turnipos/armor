use super::a64::tests::disassemble;
use crate::{Options, translate};
use std::string::String;
use std::vec::Vec;

const PC: u64 = 0x80_0000_0000;

/// Translate and disassemble (None when llvm-mc is missing).
pub fn listing(code: &[u8]) -> Option<String> {
    let c =
        translate(code, PC, &Options::default()).unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"));
    let words: Vec<u32> = c
        .code
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    Some(disassemble(&words)?.join("\n"))
}

#[test]
fn compiles_every_family() {
    let cases: &[&[u8]] = &[
        &[0x48, 0x01, 0xd8],
        &[0x48, 0x83, 0xc0, 0x05],
        &[0x48, 0x83, 0xc0, 0xf8],
        &[0x66, 0x01, 0xd8],
        &[0x00, 0xd8],
        &[0x48, 0x11, 0xd8],
        &[0x48, 0x19, 0xd8],
        &[0x48, 0x39, 0xd8],
        &[0x48, 0x85, 0xd8],
        &[0x48, 0x21, 0xd8],
        &[0x48, 0x09, 0xd8],
        &[0x48, 0x31, 0xd8],
        &[0x48, 0xff, 0xc0],
        &[0xfe, 0xc8],
        &[0x48, 0xf7, 0xd8],
        &[0x48, 0xf7, 0xd0],
        &[0x48, 0xc1, 0xe0, 0x05],
        &[0x48, 0xd3, 0xe8],
        &[0xc0, 0xf8, 0x03],
        &[0x48, 0xd1, 0xc0],
        &[0xd3, 0xc8],
        &[0xc0, 0xc0, 0x08],
        &[0x66, 0xd3, 0xc0],
        &[0x48, 0x0f, 0xb6, 0xc3],
        &[0x48, 0x0f, 0xbf, 0xc3],
        &[0x48, 0x63, 0xc3],
        &[0x63, 0xc3],
        &[0x48, 0x8d, 0x44, 0x98, 0x10],
        &[0x48, 0x8b, 0x03],
        &[0x48, 0x89, 0x03],
        &[0x48, 0x01, 0x03],
        &[0x0f, 0x94, 0xc0],
        &[0x0f, 0x9a, 0x03],
        &[0x48, 0x0f, 0x4c, 0xc3],
        &[0x50],
        &[0x58],
        &[0x6a, 0x05],
        &[0x66, 0x50],
        &[0x48, 0x87, 0xd8],
        &[0x48, 0x87, 0x03],
        &[0x48, 0x0f, 0xc8],
        &[0x98, 0x48, 0x99],
        &[0x9f],
        &[0x9e],
        &[0xf8, 0xf5],
        &[0x74, 0x02, 0x90, 0x90],
        &[0x7a, 0x02, 0x90, 0x90],
        &[0x76, 0x02, 0x90, 0x90],
        &[0xff, 0xc0, 0x72, 0x02],
        &[0xeb, 0xfe],
        &[0xff, 0xe0],
        &[0x0f, 0x0b],
    ];
    for c in cases {
        translate(c, PC, &Options::default()).unwrap_or_else(|e| panic!("{c:02x?}: {e:?}"));
    }
}

#[test]
fn add_reuses_the_guest_home() {
    let Some(l) = listing(&[0x48, 0x01, 0xd8]) else {
        return;
    };
    assert!(l.contains("adds x8, x8, x27"), "{l}");
}

/// `ARMOR_X86=4801d8 cargo test -p armor-core dump -- --nocapture` prints a listing.
#[test]
fn dump() {
    let Ok(hex) = std::env::var("ARMOR_X86") else {
        return;
    };
    let in_region_loops = std::env::var_os("ARMOR_LOOP").is_some();
    let fuel_poll = std::env::var_os("ARMOR_NO_FUEL").is_none();
    // `ARMOR_I386=1`: decode as Mode::X86 at 0x401000.
    let i386 = std::env::var_os("ARMOR_I386").is_some();
    for part in hex.split(',') {
        let bytes: Vec<u8> = (0..part.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&part[i..i + 2], 16).unwrap())
            .collect();
        let c = translate(
            &bytes,
            if i386 { 0x0040_1000 } else { PC },
            &Options {
                fuel_poll,
                in_region_loops,
                mode: if i386 {
                    crate::Mode::X86
                } else {
                    crate::Mode::X64
                },
                ..Options::default()
            },
        )
        .unwrap();
        let words: Vec<u32> = c
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        std::println!(
            "== {part} (loop={in_region_loops} fuel={fuel_poll} spills={})\n{}",
            c.spills,
            disassemble(&words).unwrap_or_default().join("\n")
        );
    }
}

fn listing_with(code: &[u8], features: crate::Features) -> Result<String, crate::Error> {
    let opts = Options {
        features,
        ..Options::default()
    };
    let c = translate(code, PC, &opts)?;
    let words: Vec<u32> = c
        .code
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    Ok(disassemble(&words).unwrap_or_default().join("\n"))
}

#[test]
fn features_pick_fallbacks_or_unsupported() {
    use crate::{Error, Features};
    let unsupported = |r: Result<String, Error>| matches!(r, Err(Error::Unsupported { .. }));
    // Below the baseline (no FlagM): nothing translates.
    assert!(unsupported(listing_with(
        &[0x48, 0x01, 0xd8],
        Features::NONE
    )));
    // No LSE: LOCK ops are Unsupported; plain code still translates.
    let no_lse = Features {
        lse: false,
        ..Features::MODERN
    };
    assert!(unsupported(listing_with(&[0xf0, 0x48, 0x01, 0x03], no_lse)));
    // No AFP (Snapdragon 8 Gen 2): SSE float and SSE integer both translate, using
    // explicit lane-0 insertion and compare+select min/max instead of FPCR.AH/NEP.
    assert!(listing_with(&[0xf3, 0x0f, 0x58, 0xc1], Features::BASELINE).is_ok());
    assert!(listing_with(&[0x66, 0x0f, 0xfe, 0xc1], Features::BASELINE).is_ok());
    // A LOCK op after plain integer code without LSE: the region ends before it.
    let c = translate(
        &[0x48, 0x01, 0xd8, 0xf0, 0x48, 0x01, 0x03],
        PC,
        &Options {
            features: no_lse,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c.guest_insts, 1);
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // Non-AFP scalar add preserves upper lanes via lane-0 insert (`mov v.s[0], v.s[0]`).
    let l = listing_with(&[0xf3, 0x0f, 0x58, 0xc1], Features::BASELINE).unwrap();
    assert!(l.contains("fadd s") && l.contains(".s[0]"), "{l}");
    // Non-AFP scalar min/max with live exit flags uses `fcmgt s/d` + `bsl` + lane-0 insert
    // (avoiding `fcmpe`'s `mrs`/`msr nzcv` round-trip while keeping IEEE-754 `#I`/`#D`).
    let l = listing_with(&[0xf3, 0x0f, 0x5d, 0xc1], Features::BASELINE).unwrap();
    assert!(
        l.contains("fcmgt s") && l.contains("bsl v") && !l.contains("fmin") && !l.contains("mrs"),
        "{l}"
    );
    let l = listing_with(&[0xf2, 0x0f, 0x5f, 0xc1], Features::BASELINE).unwrap();
    assert!(
        l.contains("fcmgt d") && l.contains("bsl v") && !l.contains("fmax") && !l.contains("mrs"),
        "{l}"
    );
    // Non-AFP packed min/max uses `fcmgt` + `bif`/`bit`/`bsl` (no `fmin`/`fmax`, 0 extra `mov`).
    let l = listing_with(&[0x0f, 0x5d, 0xc1], Features::BASELINE).unwrap();
    assert!(
        l.contains("fcmgt v") && l.contains("bif v") && !l.contains("fmin"),
        "{l}"
    );
    let l = listing_with(&[0x66, 0x0f, 0x5f, 0xc1], Features::BASELINE).unwrap();
    assert!(
        l.contains("fcmgt v") && l.contains("bif v") && !l.contains("fmax"),
        "{l}"
    );
    // Non-AFP LDMXCSR omits AH|NEP (#6) and FIZ (bit 0) from FPCR.
    let l = listing_with(&[0x0f, 0xae, 0x13], Features::BASELINE).unwrap();
    assert!(
        l.contains("msr fpcr")
            && !l.lines().any(|line| line.ends_with(", #6"))
            && !l.lines().any(|line| line.contains("lsl #0")),
        "{l}"
    );
    // No LRCPC2: `add` + `ldapr`/`stlr`; no LRCPC either: `ldar`.
    let mov_load = [0x48, 0x8b, 0x43, 0x08]; // mov rax, [rbx+8]
    let mov_store = [0x48, 0x89, 0x43, 0x08]; // mov [rbx+8], rax
    let no_rcpc2 = Features {
        lrcpc2: false,
        ..Features::MODERN
    };
    let l = listing_with(&mov_load, no_rcpc2).unwrap();
    assert!(l.contains("ldapr x"), "{l}");
    let l = listing_with(&mov_store, no_rcpc2).unwrap();
    assert!(l.contains("stlr x"), "{l}");
    let no_rcpc = Features {
        lrcpc: false,
        ..no_rcpc2
    };
    let l = listing_with(&mov_load, no_rcpc).unwrap();
    assert!(l.contains("ldar x"), "{l}");
    // No FlagM2: COMISS gets the zero-GPR `b.vc; ccmp; rmif` form of AXFLAG (no `mrs`/`msr`).
    let comiss = [0x0f, 0x2f, 0xc1];
    let no_m2 = Features {
        flagm2: false,
        ..Features::MODERN
    };
    let l = listing_with(&comiss, no_m2).unwrap();
    assert!(
        !l.contains("axflag")
            && !l.to_lowercase().contains("msr nzcv")
            && l.contains("ccmp wzr, #0, #4, vc")
            && l.contains("rmif xzr, #0, #9"),
        "{l}"
    );
    assert!(
        listing_with(&comiss, Features::MODERN)
            .unwrap()
            .contains("axflag")
    );
    // Wave 3 codegen patterns: pmulhrsw -> rshrn/rshrn2, pmovmskb -> ins+umov h[0],
    // constant-AF elision on sub rsp, 0x20, direct-rotated rmif on shr, and
    // !flagm2 shared-exit ucomiss; jp.
    let pmulhrsw = [0x66, 0x0f, 0x38, 0x0b, 0xc1]; // pmulhrsw xmm0, xmm1
    let l = listing_with(&pmulhrsw, Features::MODERN).unwrap();
    assert!(
        l.contains("rshrn v") && l.contains("rshrn2 v") && !l.contains("xtn"),
        "{l}"
    );
    let pmovmskb = [0x66, 0x0f, 0xd7, 0xc0]; // pmovmskb eax, xmm0
    let l = listing_with(&pmovmskb, Features::MODERN).unwrap();
    assert!(l.contains(".h[0]"), "{l}");
    let ucomiss_jp = [0x0f, 0x2e, 0xc1, 0x7a, 0x02, 0x90, 0x90]; // ucomiss xmm0, xmm1; jp +2
    let l = listing_with(&ucomiss_jp, no_m2).unwrap();
    assert!(
        l.contains("ccmp wzr, #0, #4, vc") && !l.to_lowercase().contains("mrs "),
        "{l}"
    );
    // Dead-flag `sbb eax, eax` -> `csetm` (`csinv`) and `cmp eax, -1` -> `cmn`.
    let cmp_sbb = [0x83, 0xf8, 0xff, 0x19, 0xc0, 0x31, 0xdb]; // cmp eax, -1; sbb eax, eax; xor ebx, ebx
    let l = listing_with(&cmp_sbb, Features::MODERN).unwrap();
    assert!(l.contains("cmn w") && l.contains("csetm w"), "{l}");
}

#[test]
fn relaxed_accesses_carry_provenance() {
    use crate::policy::{Policy, Provenance};
    // mov rax, [rbx]; mov [rcx], rax
    let code = [0x48, 0x8b, 0x03, 0x48, 0x89, 0x01];
    let strict = translate(&code, PC, &Options::default()).unwrap();
    assert!(strict.relaxed.is_empty());
    let opts = Options {
        policy: Policy::UnsoundPlain,
        ..Options::default()
    };
    let c = translate(&code, PC, &opts).unwrap();
    let got: Vec<(u64, Provenance)> = c.relaxed.iter().map(|r| (r.pc, r.why)).collect();
    assert_eq!(
        got,
        [(PC, Provenance::Unsound), (PC + 3, Provenance::Unsound)]
    );
}

#[test]
fn psll_preserves_nzcv_and_shufps_b1_uses_rev64() {
    let Some(l) = listing(&[0x66, 0x0f, 0xf2, 0xc1]) else {
        return;
    };
    assert!(!l.contains("nzcv"), "pslld xmm,xmm touched NZCV:\n{l}");
    let l = listing(&[0x0f, 0xc6, 0xc0, 0xb1]).unwrap();
    assert!(l.contains("rev64"), "shufps xmm0,xmm0,0xB1:\n{l}");
}

#[test]
fn xm_encodes_every_6bit_mask_and_non_afp() {
    use crate::Features;
    let ops: &[&[u8]] = &[
        &[0xf3, 0x0f, 0x58, 0xc1],             // addss xmm0, xmm1
        &[0xf2, 0x0f, 0x5e, 0xc1],             // divsd xmm0, xmm1
        &[0xf3, 0x0f, 0x5d, 0xc1],             // minss xmm0, xmm1
        &[0x0f, 0x2f, 0xc1],                   // comiss xmm0, xmm1
        &[0xf3, 0x0f, 0x2d, 0xc0],             // cvtss2si eax, xmm0
        &[0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x00], // roundss xmm0, xmm1, 0
        &[0x0f, 0x58, 0xc1],                   // addps xmm0, xmm1
        &[0x66, 0x0f, 0x5d, 0xc1],             // minpd xmm0, xmm1
        &[0x0f, 0xc2, 0xc1, 0x01],             // cmpps xmm0, xmm1, 1
        &[0x66, 0x0f, 0x5b, 0xc1],             // cvtps2dq xmm0, xmm1
        &[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0xff], // dpps xmm0, xmm1, 0xff
    ];
    for features in [Features::MODERN, Features::BASELINE] {
        for mxcsr_masks in 0..=0x3fu8 {
            let opts = Options {
                features,
                mxcsr_masks,
                ..Options::default()
            };
            for op in ops {
                translate(op, PC, &opts)
                    .unwrap_or_else(|e| panic!("{op:02x?} masks={mxcsr_masks:#x}: {e:?}"));
            }
        }
    }
}

#[test]
fn fxsave_and_fxrstor_compile_with_fault_points() {
    use crate::Features;
    let cases: &[(&[u8], usize)] = &[
        (&[0x0f, 0xae, 0x03], 25),       // fxsave [rbx]
        (&[0x48, 0x0f, 0xae, 0x03], 25), // fxsave64 [rbx]
        (&[0x0f, 0xae, 0x0b], 18),       // fxrstor [rbx]
        (&[0x48, 0x0f, 0xae, 0x0b], 18), // fxrstor64 [rbx]
    ];
    for features in [Features::MODERN, Features::BASELINE] {
        let opts = Options {
            features,
            ..Options::default()
        };
        for &(code, min_faults) in cases {
            let c = translate(code, PC, &opts).unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"));
            assert!(
                c.faults.len() >= min_faults,
                "{code:02x?}: got {} faults, want >= {min_faults}",
                c.faults.len()
            );
        }
    }
}

#[test]
fn xsave_and_xrstor_compile_across_modes_and_avx() {
    use crate::{Features, Mode};
    let x64_cases: &[&[u8]] = &[
        &[0x0f, 0xae, 0x23],       // xsave [rbx]
        &[0x48, 0x0f, 0xae, 0x23], // xsave64 [rbx]
        &[0x0f, 0xae, 0x33],       // xsaveopt [rbx]
        &[0x48, 0x0f, 0xae, 0x33], // xsaveopt64 [rbx]
        &[0x0f, 0xae, 0x2b],       // xrstor [rbx]
        &[0x48, 0x0f, 0xae, 0x2b], // xrstor64 [rbx]
    ];
    let x86_cases: &[&[u8]] = &[
        &[0x0f, 0xae, 0x23], // xsave [ebx]
        &[0x0f, 0xae, 0x33], // xsaveopt [ebx]
        &[0x0f, 0xae, 0x2b], // xrstor [ebx]
    ];
    for avx in [false, true] {
        for features in [Features::MODERN, Features::BASELINE] {
            let opts = Options {
                avx,
                features,
                ..Options::default()
            };
            for &code in x64_cases {
                let c = translate(code, PC, &opts)
                    .unwrap_or_else(|e| panic!("x64 avx={avx} {code:02x?}: {e:?}"));
                assert!(!c.faults.is_empty(), "x64 avx={avx} {code:02x?}: no faults");
            }
            let opts_x86 = Options {
                mode: Mode::X86,
                avx,
                features,
                ..Options::default()
            };
            for &code in x86_cases {
                let c = translate(code, PC, &opts_x86)
                    .unwrap_or_else(|e| panic!("x86 avx={avx} {code:02x?}: {e:?}"));
                assert!(!c.faults.is_empty(), "x86 avx={avx} {code:02x?}: no faults");
            }
        }
    }
}

#[test]
fn x87_compiles_on_modern_and_baseline() {
    use crate::Features;
    let cases: &[&[u8]] = &[
        &[0xd9, 0x79, 0x5c],                   // fnstcw [rcx+0x5c]
        &[0xd9, 0x2b, 0xdf, 0xe0],             // fldcw [rbx]; fnstsw ax
        &[0xd9, 0x03, 0xd8, 0xc1, 0xdd, 0x1b], // fld dword [rbx]; fadd st0, st1; fstp qword [rbx]
        &[0xdb, 0x2b],                         // fld tbyte [rbx]
        &[0xdb, 0x3b],                         // fstp tbyte [rbx]
        &[0xdf, 0x2b, 0xdf, 0x1b],             // fild qword [rbx]; fistp word [rbx]
        &[0xdd, 0x0b],                         // fisttp qword [rbx]
        &[0xd9, 0xfa, 0xd9, 0xfc, 0xd9, 0xe5], // fsqrt; frndint; fxam
        &[0xdb, 0xf1, 0xda, 0xc1],             // fcomi st0, st1; fcmovb st0, st1
        &[0xd9, 0xfb],                         // fsincos
    ];
    for features in [Features::MODERN, Features::BASELINE] {
        let opts = Options {
            features,
            ..Options::default()
        };
        for code in cases {
            translate(code, PC, &opts)
                .unwrap_or_else(|e| panic!("{code:02x?} afp={}: {e:?}", features.afp));
        }
    }
}

#[test]
fn mmx_compiles_on_modern_baseline_and_no_lrcpc2() {
    use crate::Features;
    let cases: &[(&[u8], usize)] = &[
        // Exact ULTRAKILL pattern: movq mm1, [rip+0x1962fa7]; movq [rax], mm1; emms
        (
            &[
                0x0f, 0x6f, 0x0d, 0xa7, 0x2f, 0x96, 0x01, 0x0f, 0x7f, 0x08, 0x0f, 0x77,
            ],
            2,
        ),
        (&[0x0f, 0xf7, 0xc1], 8),             // maskmovq mm0, mm1
        (&[0x0f, 0xe7, 0x03], 1),             // movntq [rbx], mm0
        (&[0x0f, 0x60, 0x03], 1),             // punpcklbw mm0, [rbx]
        (&[0x0f, 0x38, 0x00, 0x03], 1),       // pshufb mm0, [rbx]
        (&[0x0f, 0x3a, 0x0f, 0x03, 0x03], 1), // palignr mm0, [rbx], 3
        (&[0x0f, 0x38, 0x0b, 0x03], 1),       // pmulhrsw mm0, [rbx]
        (&[0x0f, 0x38, 0x08, 0x03], 1),       // psignb mm0, [rbx]
        (&[0x0f, 0x38, 0x1c, 0x03], 1),       // pabsb mm0, [rbx]
        (&[0x66, 0x0f, 0x38, 0x0b, 0xc1], 0), // pmulhrsw xmm0, xmm1
        (&[0x66, 0x0f, 0x38, 0x08, 0xc1], 0), // psignb xmm0, xmm1
        (&[0x66, 0x0f, 0x38, 0x1c, 0xc1], 0), // pabsb xmm0, xmm1
    ];
    let no_lrcpc2 = Features {
        lrcpc2: false,
        ..Features::BASELINE
    };
    for features in [Features::MODERN, Features::BASELINE, no_lrcpc2] {
        let opts = Options {
            features,
            ..Options::default()
        };
        for &(code, min_faults) in cases {
            let c = translate(code, PC, &opts)
                .unwrap_or_else(|e| panic!("{code:02x?} {features:?}: {e:?}"));
            assert!(
                c.faults.len() >= min_faults,
                "{code:02x?}: got {} faults, want >= {min_faults}",
                c.faults.len()
            );
        }
    }
}

#[test]
fn rep_string_and_v128_stores_compile_across_features_and_policies() {
    use crate::policy::Policy;
    use crate::{Features, translate_with};
    let cases: &[(&[u8], usize)] = &[
        // Inline bounded REP MOVS/STOS (all widths)
        (&[0xf3, 0xa4], 2),       // rep movsb
        (&[0x66, 0xf3, 0xa5], 2), // rep movsw
        (&[0xf3, 0xa5], 2),       // rep movsd
        (&[0xf3, 0x48, 0xa5], 2), // rep movsq
        (&[0xf3, 0xaa], 1),       // rep stosb
        (&[0x66, 0xf3, 0xab], 1), // rep stosw
        (&[0xf3, 0xab], 1),       // rep stosd
        (&[0xf3, 0x48, 0xab], 1), // rep stosq
        // V128 stores: aligned, unaligned, negative disp, disp > 247 (off > 247 fallback)
        (&[0x0f, 0x29, 0x03], 1),             // movaps [rbx], xmm0
        (&[0xf3, 0x0f, 0x7f, 0x03], 1),       // movdqu [rbx], xmm0
        (&[0xf3, 0x0f, 0x7f, 0x43, 0xfc], 1), // movdqu [rbx - 4], xmm0
        (&[0xf3, 0x0f, 0x7f, 0x43, 0xf0], 1), // movdqu [rbx - 16], xmm0
        (&[0xf3, 0x0f, 0x7f, 0x83, 0xf8, 0x00, 0x00, 0x00], 1), // movdqu [rbx + 0xf8], xmm0
        (&[0x66, 0x0f, 0xe7, 0x03], 1),       // movntdq [rbx], xmm0
        // V128 loads: aligned, unaligned, negative disp, disp > 247 (off > 247 fallback)
        (&[0x0f, 0x28, 0x03], 1),             // movaps xmm0, [rbx]
        (&[0x66, 0x0f, 0x6f, 0x03], 1),       // movdqa xmm0, [rbx]
        (&[0xf3, 0x0f, 0x6f, 0x03], 1),       // movdqu xmm0, [rbx]
        (&[0xf3, 0x0f, 0x6f, 0x43, 0xfc], 1), // movdqu xmm0, [rbx - 4]
        (&[0xf3, 0x0f, 0x6f, 0x43, 0xf0], 1), // movdqu xmm0, [rbx - 16]
        (&[0xf3, 0x0f, 0x6f, 0x83, 0xf8, 0x00, 0x00, 0x00], 1), // movdqu xmm0, [rbx + 0xf8]
    ];
    let no_lrcpc2 = Features {
        lrcpc2: false,
        ..Features::BASELINE
    };
    let no_lrcpc = Features {
        lrcpc: false,
        lrcpc2: false,
        ..Features::BASELINE
    };
    for features in [Features::MODERN, Features::BASELINE, no_lrcpc2, no_lrcpc] {
        for policy in [Policy::Strict, Policy::Proven, Policy::UnsoundPlain] {
            for split in [false, true] {
                let opts = Options {
                    features,
                    policy,
                    ..Options::default()
                };
                for &(code, min_faults) in cases {
                    let c = translate_with(code, PC, &opts, &|_| split).unwrap_or_else(|e| {
                        panic!("{code:02x?} {features:?} {policy:?} split={split}: {e:?}")
                    });
                    assert!(
                        c.faults.len() >= min_faults,
                        "{code:02x?} split={split}: got {} faults, want >= {min_faults}",
                        c.faults.len()
                    );
                    // Fault offsets must stay strictly ascending for binary search.
                    assert!(
                        c.faults.windows(2).all(|w| w[0].0 < w[1].0),
                        "{code:02x?} {features:?} {policy:?} split={split}: unsorted faults {:?}",
                        c.faults
                    );
                }
            }
        }
    }
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // Strict TSO V128 loads use `ldr q; dmb ishld` (no GPR→NEON transfer or align branch).
    for code in [
        &[0x0f, 0x28, 0x03][..],       // movaps xmm0, [rbx]
        &[0x66, 0x0f, 0x6f, 0x03][..], // movdqa xmm0, [rbx]
        &[0xf3, 0x0f, 0x6f, 0x03][..], // movdqu xmm0, [rbx]
    ] {
        let l = listing(code).unwrap();
        assert!(
            l.contains("ldr q") && l.contains("dmb ishld") && !l.contains("ldapur"),
            "TSO V128 load {code:02x?} must use ldr q + dmb ishld:\n{l}"
        );
    }
    // Plain V128 loads emit bare `ldr q` with zero `dmb ishld`.
    let plain_c = translate(
        &[0x0f, 0x28, 0x03],
        0x1000,
        &Options {
            policy: Policy::UnsoundPlain,
            ..Options::default()
        },
    )
    .unwrap();
    let plain_words: Vec<u32> = plain_c
        .code
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let plain_l = disassemble(&plain_words).unwrap().join("\n");
    assert!(
        plain_l.contains("ldr q") && !plain_l.contains("dmb"),
        "Plain V128 load must omit dmb:\n{plain_l}"
    );
}

#[test]
fn fuel_poll_false_elides_backedge_and_rep_string_fuel_checks() {
    let cases: &[(&str, &[u8])] = &[
        // Counted loop back-edge (`sub rcx, 1; jnz -6`)
        ("jcc backedge", &[0x48, 0x83, 0xe9, 0x01, 0x75, 0xfa]),
        // Unconditional self-branch (`jmp -2`)
        ("jmp backedge", &[0xeb, 0xfe]),
        // Backward direct call (`call -5`)
        ("call backedge", &[0xe8, 0xfb, 0xff, 0xff, 0xff]),
        // Inline bounded REP string (`rep movsb`, `rep stosq`)
        ("rep movsb", &[0xf3, 0xa4]),
        ("rep stosq", &[0xf3, 0x48, 0xab]),
    ];
    let fuel_off = std::format!("[x28, #{}]", crate::state::FUEL);
    for &(name, code) in cases {
        let on = translate(code, PC, &Options::default()).unwrap();
        let on_explicit = translate(
            code,
            PC,
            &Options {
                fuel_poll: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(
            on.code, on_explicit.code,
            "{name}: default != fuel_poll:true"
        );
        let off = translate(
            code,
            PC,
            &Options {
                fuel_poll: false,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(
            off.code.len() < on.code.len(),
            "{name}: expected fuel_poll:false ({}B) < fuel_poll:true ({}B)",
            off.code.len(),
            on.code.len()
        );
        let Some(_) = super::a64::tests::llvm_mc() else {
            continue;
        };
        let dis = |c: &crate::backend::Compiled| {
            let words: Vec<u32> = c
                .code
                .chunks(4)
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect();
            disassemble(&words).unwrap().join("\n")
        };
        let l_on = dis(&on);
        let l_off = dis(&off);
        assert!(
            l_on.contains(&fuel_off),
            "{name}: fuel_poll:true missing {fuel_off}:\n{l_on}"
        );
        assert!(
            !l_off.contains(&fuel_off),
            "{name}: fuel_poll:false still accesses {fuel_off}:\n{l_off}"
        );
    }
}

#[test]
fn atomic_loop_isolates_cold_fault_snapshot_flags() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let dis_hot = |code: &[u8]| -> String {
        let c = translate(code, PC, &Options::default()).unwrap();
        assert_eq!(c.spills, 0);
        // Hot path ends at the first fault stub (or end of code).
        let hot_end = c
            .faults
            .iter()
            .map(|&(_, s)| s as usize)
            .min()
            .unwrap_or(c.code.len());
        let words: Vec<u32> = c.code[..hot_end]
            .chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        disassemble(&words).unwrap().join("\n")
    };
    // 1. `lock inc [rbx]; lock inc [rcx]; sub rdi, 1; jnz -14`
    let lock_inc: [u8; 14] = [
        0xf0, 0x48, 0xff, 0x03, 0xf0, 0x48, 0xff, 0x01, 0x48, 0x83, 0xef, 0x01, 0x75, 0xf2,
    ];
    let hot1 = dis_hot(&lock_inc);
    assert!(
        !hot1.contains("mrs ") && !hot1.contains("adds "),
        "lock inc loop must not emit hot mrs/adds:\n{hot1}"
    );
    // 2. `mov eax, 1; lock xadd [rdi], eax; mov eax, 1; lock xadd [rsi], eax; dec rcx; jnz -23`
    let lock_xadd_loop: [u8; 23] = [
        0xb8, 0x01, 0x00, 0x00, 0x00, 0xf0, 0x0f, 0xc1, 0x07, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xf0,
        0x0f, 0xc1, 0x06, 0x48, 0xff, 0xc9, 0x75, 0xe9,
    ];
    let hot2 = dis_hot(&lock_xadd_loop);
    assert!(
        !hot2.contains("mrs ") && !hot2.contains("adds "),
        "lock xadd loop must not emit hot mrs/adds:\n{hot2}"
    );
    // 3. Cold-only `setcc` + `FlagsSel` in a later fault stub must not lose
    //    entry NZCV or clobber final NZCV (`difffuzz` core seed 20261211).
    let cold_setcc_cases: &[&[u8]] = &[
        // ror dword [r8+r11*4+0x350], cl; setp dil; lock or byte [r8+r11*2+0x3a6], 0x2c; movsxd edi, r10d
        &[
            0x43, 0xd3, 0x8c, 0x98, 0x50, 0x03, 0x00, 0x00, 0x40, 0x0f, 0x9a, 0xc7, 0xf0, 0x43,
            0x80, 0x8c, 0x58, 0xa6, 0x03, 0x00, 0x00, 0x2c, 0x41, 0x63, 0xfa,
        ],
        // setg r9b; rol eax, cl; movsx r13, word [r8+rdi*4-0x31e]; mov r9d, 1
        &[
            0x41, 0x0f, 0x9f, 0xc1, 0xd3, 0xc0, 0x4d, 0x0f, 0xbf, 0xac, 0xb8, 0xe2, 0xfc, 0xff,
            0xff, 0x41, 0xb9, 0x01, 0x00, 0x00, 0x00,
        ],
    ];
    for code in cold_setcc_cases {
        translate(code, PC, &Options::default()).unwrap();
    }
}

#[test]
fn hoisted_x87_switches_fpenv_once_and_caches_stack_in_d_regs() {
    // 14-inst x87 arithmetic loop body (12 x87 ops + sub rcx, 1; jnz)
    #[rustfmt::skip]
    let x87_loop: [u8; 33] = [
        0xd9, 0xc0,                   // fld st(0)
        0xd8, 0xc8,                   // fmul st0, st0
        0xd9, 0xc2,                   // fld st(2)
        0xd8, 0xc8,                   // fmul st0, st0
        0xde, 0xc1,                   // faddp st1, st0
        0xd9, 0xfa,                   // fsqrt
        0xdc, 0x4b, 0x10,             // fmul qword [rbx+0x10]
        0xdc, 0x43, 0x18,             // fadd qword [rbx+0x18]
        0xdd, 0xd2,                   // fst st(2)
        0xde, 0xc1,                   // faddp st1, st0
        0xdc, 0x4b, 0x10,             // fmul qword [rbx+0x10]
        0xd9, 0xc9,                   // fxch st(1)
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xdf,                   // jnz loop
    ];
    let ldmx = translate(&[0x0f, 0xae, 0x11, 0xc3], PC, &Options::default()).unwrap();
    assert!(ldmx.sets_mxcsr, "ldmxcsr must report sets_mxcsr=true");

    for features in [crate::Features::MODERN, crate::Features::BASELINE] {
        let c = translate(
            &x87_loop,
            PC,
            &Options {
                features,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(c.spills, 0, "hoisted x87 loop must have 0 spills");
        assert!(!c.sets_mxcsr, "x87 region must not report sets_mxcsr=true");
        let Some(_) = super::a64::tests::llvm_mc() else {
            continue;
        };
        let hot_end = c
            .faults
            .iter()
            .map(|&(_, s)| s as usize)
            .min()
            .unwrap_or(c.code.len());
        let words: Vec<u32> = c.code[..hot_end]
            .chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let dis = disassemble(&words).unwrap();
        let joined = dis.join("\n");
        assert_eq!(
            dis.iter()
                .filter(|l| l.contains("mrs ") && l.contains("fpcr"))
                .count(),
            1,
            "expected exactly 1 mrs fpcr on hot path:\n{joined}"
        );
        // Entry saves FPSR and lazily clears IOC only when SSE left it set;
        // exit reads it again and skips the `msr` when the x87 run left it
        // unchanged (`mrs; eor; cbz; msr`).
        assert_eq!(
            dis.iter()
                .filter(|l| l.contains("mrs ") && l.contains("fpsr"))
                .count(),
            2,
            "expected 2 mrs fpsr (save, lazy restore) on hot path:\n{joined}"
        );
        let msr: Vec<usize> = (0..dis.len())
            .filter(|&k| dis[k].contains("msr fpsr"))
            .collect();
        assert_eq!(
            msr.len(),
            2,
            "expected 2 guarded msr fpsr (entry IOC clear, exit restore) on hot path:\n{joined}"
        );
        let k_enter = msr[0];
        assert!(
            k_enter >= 2 && dis[k_enter - 2].contains("cbz"),
            "entry msr fpsr must be guarded by cbz:\n{joined}"
        );
        let k_exit = msr[1];
        assert!(
            k_exit >= 3
                && dis[k_exit - 1].contains("cbz")
                && dis[k_exit - 2].contains("eor")
                && dis[k_exit - 3].contains("mrs ")
                && dis[k_exit - 3].contains("fpsr"),
            "exit msr fpsr must sit behind mrs fpsr; eor; cbz:\n{joined}"
        );
        assert!(
            joined.contains("ldr d") && joined.contains("str d"),
            "expected direct NEON d-register loads/stores for x87_st:\n{joined}"
        );
    }
}

#[test]
fn redundant_movaps_alignment_checks_collapse_to_one() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // 4× movaps from [rdi+r10+{0, 0x10, 0x20, 0x30}]: all 4 share alignment mod 16.
    #[rustfmt::skip]
    let vec4_bytes: [u8; 23] = [
        0x42, 0x0f, 0x28, 0x04, 0x17,       // movaps xmm0, [rdi+r10]
        0x42, 0x0f, 0x28, 0x4c, 0x17, 0x10, // movaps xmm1, [rdi+r10+0x10]
        0x42, 0x0f, 0x28, 0x54, 0x17, 0x20, // movaps xmm2, [rdi+r10+0x20]
        0x42, 0x0f, 0x28, 0x5c, 0x17, 0x30, // movaps xmm3, [rdi+r10+0x30]
    ];
    let l = listing(&vec4_bytes).unwrap();
    assert_eq!(
        l.lines().filter(|s| s.starts_with("cbnz ")).count(),
        1,
        "4× movaps at +0/+0x10/+0x20/+0x30 must collapse to 1 align check:\n{l}"
    );
    // Offset +8 after +0 must NOT be elided!
    #[rustfmt::skip]
    let unaligned_pair: [u8; 11] = [
        0x42, 0x0f, 0x28, 0x04, 0x17,       // movaps xmm0, [rdi+r10]
        0x42, 0x0f, 0x28, 0x4c, 0x17, 0x08, // movaps xmm1, [rdi+r10+0x08]
    ];
    let l2 = listing(&unaligned_pair).unwrap();
    assert_eq!(
        l2.lines().filter(|s| s.starts_with("cbnz ")).count(),
        2,
        "+8 offset must retain its own alignment check:\n{l2}"
    );
}

#[test]
fn baseline_upper_zero_elides_ins_lane0_on_scalar_float() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // movss xmm1, [rsi]; mulss xmm1, xmm2; addss xmm1, xmm3; sqrtss xmm1, xmm1;
    // divss xmm1, xmm4; subss xmm1, xmm2; cmpss xmm1, xmm3, 1 (lt); movss [rdi], xmm1
    #[rustfmt::skip]
    let known_zero_s: [u8; 33] = [
        0xf3, 0x0f, 0x10, 0x0e,       // movss xmm1, [rsi]
        0xf3, 0x0f, 0x59, 0xca,       // mulss xmm1, xmm2
        0xf3, 0x0f, 0x58, 0xcb,       // addss xmm1, xmm3
        0xf3, 0x0f, 0x51, 0xc9,       // sqrtss xmm1, xmm1
        0xf3, 0x0f, 0x5e, 0xcc,       // divss xmm1, xmm4
        0xf3, 0x0f, 0x5c, 0xca,       // subss xmm1, xmm2
        0xf3, 0x0f, 0xc2, 0xcb, 0x01, // cmpltss xmm1, xmm3
        0xf3, 0x0f, 0x11, 0x0f,       // movss [rdi], xmm1
    ];
    let ls = listing_with(&known_zero_s, crate::Features::BASELINE).unwrap();
    assert!(
        !ls.contains(".s[0]"),
        "BASELINE scalar f32 chain after movss [mem] must emit 0 .s[0] inserts:\n{ls}"
    );
    // xorps xmm0, xmm0; cvtsi2sd xmm0, eax; addsd xmm0, xmm1; mulsd xmm0, xmm2
    #[rustfmt::skip]
    let known_zero_d: [u8; 15] = [
        0x0f, 0x57, 0xc0,             // xorps xmm0, xmm0
        0xf2, 0x0f, 0x2a, 0xc0,       // cvtsi2sd xmm0, eax
        0xf2, 0x0f, 0x58, 0xc1,       // addsd xmm0, xmm1
        0xf2, 0x0f, 0x59, 0xc2,       // mulsd xmm0, xmm2
    ];
    let ld = listing_with(&known_zero_d, crate::Features::BASELINE).unwrap();
    assert!(
        !ld.contains(".d[0]"),
        "BASELINE scalar f64 chain after xorps must emit 0 .d[0] inserts:\n{ld}"
    );
    // Entry xmm0 has unknown upper lanes: addss xmm0, xmm1 MUST keep .s[0]!
    let unknown = listing_with(&[0xf3, 0x0f, 0x58, 0xc1], crate::Features::BASELINE).unwrap();
    assert!(
        unknown.contains(".s[0]"),
        "BASELINE addss on unknown-upper entry xmm0 must keep .s[0]:\n{unknown}"
    );
}

#[test]
fn fast_rdtsc_uses_umulh_and_no_hot_udiv() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let l = listing(&[0x0f, 0x31]).unwrap();
    let lines: Vec<&str> = l.lines().collect();
    let exit_pos = lines
        .iter()
        .position(|s| s.starts_with("adr "))
        .expect("exit stub");
    let hot = lines[..exit_pos].join("\n");
    let cold = lines[exit_pos..].join("\n");
    assert_eq!(
        hot.lines().filter(|s| s.starts_with("umulh ")).count(),
        1,
        "expected 1 hot umulh fast path (19.2 MHz):\n{hot}"
    );
    assert_eq!(
        cold.lines().filter(|s| s.starts_with("umulh ")).count(),
        1,
        "expected 1 cold umulh fast path (24 MHz):\n{cold}"
    );
    assert!(
        !hot.contains("udiv "),
        "hot rdtsc fast paths must not contain udiv:\n{hot}"
    );
}

#[test]
fn multiblock_diamond_and_dead_flag_lookahead_codegen() {
    // 1. Tight self-loop `add eax, 1; sub rcx, 1; jnz -9`:
    //    backedge target kills all 6 flags -> hot body + backedge must have
    //    0 PF/AF writes and 0 `cfinv` (only the cold fallthrough exit computes them).
    let self_loop = [0x83, 0xc0, 0x01, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf7];
    let c1 = translate(&self_loop, PC, &Options::default()).unwrap();
    assert_eq!(c1.spills, 0);
    assert!(c1.pcs.windows(2).all(|w| w[0].0 <= w[1].0));
    assert!(c1.faults.windows(2).all(|w| w[0].0 < w[1].0));

    // 2. Diamond with memory accesses in both arms + merge + dead flags across merge:
    #[rustfmt::skip]
    let diamond = [
        0x85, 0xc0,                   // test eax, eax
        0x74, 0x08,                   // jz +8 (else)
        0x48, 0x03, 0x1e,             // add rbx, [rsi]
        0x83, 0xc2, 0x01,             // add edx, 1
        0xeb, 0x06,                   // jmp +6 (merge)
        0x48, 0x2b, 0x1f,             // sub rbx, [rdi]
        0x83, 0xea, 0x02,             // sub edx, 2
        0x48, 0x89, 0x1e,             // mov [rsi], rbx
        0x01, 0xd0,                   // add eax, edx (overwrites all flags)
    ];
    let c2 = translate(&diamond, PC, &Options::default()).unwrap();
    assert_eq!(c2.spills, 0, "diamond should compile with 0 spills");
    assert_eq!(c2.guest_len, diamond.len() as u64);
    assert!(c2.pcs.windows(2).all(|w| w[0].0 <= w[1].0));
    assert!(c2.faults.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(
        c2.faults.len(),
        3,
        "expected 3 fault points (then/else/merge)"
    );

    // 3. Multi-block fp32 bounds skip loop on BASELINE (!afp):
    //    `upper_zero` must propagate through the V128 block param at the merge!
    #[rustfmt::skip]
    let fp32_bounds = [
        0xf3, 0x0f, 0x10, 0x06,       // movss xmm0, [rsi]      (upper_zero_s!)
        0xf3, 0x0f, 0x58, 0xc1,       // addss xmm0, xmm1       (upper_zero_s!)
        0x0f, 0x2e, 0xc2,             // ucomiss xmm0, xmm2
        0x76, 0x04,                   // jbe +4 (skip)
        0xf3, 0x0f, 0x5c, 0xc2,       // subss xmm0, xmm2       (upper_zero_s!)
        // skip/merge:
        0xf3, 0x0f, 0x59, 0xc3,       // mulss xmm0, xmm3       (merge param stays upper_zero_s!)
        0xf3, 0x0f, 0x11, 0x06,       // movss [rsi], xmm0
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xe1,                   // jnz loop (-31 -> 0)
    ];
    let c3 = translate(
        &fp32_bounds,
        PC,
        &Options {
            features: crate::Features::BASELINE,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c3.spills, 0, "fp32 bounds loop should have 0 spills");
    assert_eq!(c3.guest_len, fp32_bounds.len() as u64);
    assert!(c3.pcs.windows(2).all(|w| w[0].0 <= w[1].0));
    assert!(c3.faults.windows(2).all(|w| w[0].0 < w[1].0));

    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let dis = |c: &crate::backend::Compiled| {
        let words: Vec<u32> = c
            .code
            .chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        disassemble(&words).unwrap().join("\n")
    };
    // Verify self-loop hot path up to the backedge exit has 0 `cfinv` and 0 `mrs nzcv`.
    let l1 = dis(&c1);
    let backedge_end = c1
        .exits
        .iter()
        .find(|e| e.target == PC)
        .expect("backedge exit")
        .offset as usize
        + 4;
    let words1_hot: Vec<u32> = c1.code[..backedge_end]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let hot1 = disassemble(&words1_hot).unwrap().join("\n");
    assert!(
        !hot1.contains("cfinv") && !hot1.contains("mrs "),
        "self-loop dead-flag lookahead must keep cfinv/mrs out of hot body+backedge:\n{hot1}\nfull:\n{l1}"
    );
    // Verify BASELINE fp32 bounds merge must propagate upper_zero_s (0 .s[0] inserts)!
    let l3 = dis(&c3);
    assert!(
        !l3.contains(".s[0]"),
        "BASELINE fp32 bounds merge must propagate upper_zero_s (0 .s[0] inserts):\n{l3}"
    );
}

#[test]
fn indirect_ic_emits_zero_nzcv_4inst_sites_and_aligned_literals() {
    let cases: &[(&str, &[u8], crate::backend::IcKind)] = &[
        ("jmp_rax", &[0xff, 0xe0], crate::backend::IcKind::Jump),
        ("jmp_mem", &[0xff, 0x23], crate::backend::IcKind::Jump),
        ("call_rax", &[0xff, 0xd0], crate::backend::IcKind::Call),
        ("call_mem", &[0xff, 0x13], crate::backend::IcKind::Call),
    ];

    for &(name, bytes, expected_kind) in cases {
        // Default options (`indirect_ic: false`) must emit 0 IC sites.
        let c_off = translate(bytes, PC, &Options::default()).unwrap();
        assert!(
            c_off.ic_sites.is_empty(),
            "{name}: default options must emit no ic_sites"
        );

        let opts = Options {
            indirect_ic: true,
            ..Options::default()
        };
        let c = translate(bytes, PC, &opts).unwrap();
        assert_eq!(c.spills, 0, "{name}: expected 0 spills");
        assert_eq!(c.ic_sites.len(), 1, "{name}: expected 1 ic_site");
        let site = c.ic_sites[0];
        assert_eq!(site.kind, expected_kind, "{name}: wrong IcKind");
        assert_eq!(
            site.literal_offset % 8,
            0,
            "{name}: literal_offset {} must be 8-byte aligned",
            site.literal_offset
        );
        assert!(
            (site.literal_offset as usize) + 8 <= c.code.len(),
            "{name}: literal out of bounds"
        );
        let init_lit = u64::from_le_bytes(
            c.code[site.literal_offset as usize..site.literal_offset as usize + 8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(init_lit, 0, "{name}: initial literal must be 0");
        assert!(
            site.slow_offset as usize >= c.hot(),
            "{name}: slow_offset ({}) must be outlined into cold part (hot={})",
            site.slow_offset,
            c.hot()
        );
        // Initial branch at `branch_offset` must be an unconditional `b slow_offset`.
        let br_word = u32::from_le_bytes(
            c.code[site.branch_offset as usize..site.branch_offset as usize + 4]
                .try_into()
                .unwrap(),
        );
        let expected_disp =
            ((site.slow_offset as i64 - site.branch_offset as i64) / 4) as u32 & 0x03ff_ffff;
        assert_eq!(
            br_word,
            0x1400_0000 | expected_disp,
            "{name}: initial branch at {} must be `b slow_offset`, got {br_word:#010x}",
            site.branch_offset
        );

        if super::a64::tests::llvm_mc().is_some() {
            if expected_kind == crate::backend::IcKind::Jump {
                assert!(site.branch_offset >= 12, "{name}: branch_offset too small");
                let ic_start = (site.branch_offset - 12) as usize;
                let ic_words: Vec<u32> = c.code[ic_start..site.branch_offset as usize + 4]
                    .chunks(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect();
                let ic_dis = disassemble(&ic_words).unwrap();
                assert_eq!(ic_dis.len(), 4, "{name}: expected 4 IC instructions");
                assert!(
                    ic_dis[0].starts_with("ldr x16,"),
                    "{name}: inst 0 must be `ldr x16, lit`, got {:?}",
                    ic_dis
                );
                assert_eq!(
                    ic_dis[1], "eor x16, x17, x16",
                    "{name}: inst 1 must be zero-NZCV `eor x16, x17, x16`, got {:?}",
                    ic_dis
                );
                assert!(
                    ic_dis[2].starts_with("cbnz x16,"),
                    "{name}: inst 2 must be `cbnz x16, slow`, got {:?}",
                    ic_dis
                );
                assert!(
                    ic_dis[3].starts_with("b "),
                    "{name}: inst 3 must be patchable `b slow`, got {:?}",
                    ic_dis
                );
                // Verify PC-relative `ldr x16` actually points at `site.literal_offset`.
                let ldr_word = ic_words[0];
                assert_eq!(
                    ldr_word & 0xff00_001f,
                    0x5800_0010,
                    "{name}: ldr literal encoding"
                );
                let imm19 = (((ldr_word >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                let target = (ic_start as i64) + (imm19 as i64) * 4;
                assert_eq!(
                    target as u32, site.literal_offset,
                    "{name}: ldr literal target mismatch"
                );
            } else {
                // `CallIndirect`: `bl after_cont; cont: b cont_stub; after_cont: ldr x16, lit;
                // ldr x9, [x28, #RAS_EPOCH]; eor x16, x17, x16; eor x9, x15, x9, lsl #48;
                // stp x9, x30, [x23], #16; cbnz x16, slow; b slow` (9 insns, pinned x23 RAS_SP).
                assert!(
                    site.branch_offset >= 32,
                    "{name}: call IC branch_offset too small ({})",
                    site.branch_offset
                );
                let seq_start = (site.branch_offset - 32) as usize;
                let seq_words: Vec<u32> = c.code[seq_start..site.branch_offset as usize + 4]
                    .chunks(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect();
                let seq_dis = disassemble(&seq_words).unwrap();
                assert_eq!(seq_dis.len(), 9, "{name}: expected 9 call-IC instructions");
                assert!(
                    seq_dis[0].starts_with("bl "),
                    "{name}: inst 0 must be `bl after_cont` to prime HW RSB, got {:?}",
                    seq_dis
                );
                assert!(
                    seq_dis[1].starts_with("b "),
                    "{name}: inst 1 (LR = &cont) must be `b cont_stub`, got {:?}",
                    seq_dis
                );
                assert!(
                    seq_dis[2].starts_with("ldr x16,"),
                    "{name}: inst 2 must be `ldr x16, lit`, got {:?}",
                    seq_dis
                );
                assert_eq!(
                    seq_dis[4], "eor x16, x17, x16",
                    "{name}: inst 4 must be zero-NZCV `eor x16, x17, x16`, got {:?}",
                    seq_dis
                );
                assert_eq!(
                    seq_dis[6], "stp x9, x30, [x23], #16",
                    "{name}: inst 6 must push RAS via pinned x23, got {:?}",
                    seq_dis
                );
                assert!(
                    seq_dis[7].starts_with("cbnz x16,"),
                    "{name}: inst 7 must be `cbnz x16, slow`, got {:?}",
                    seq_dis
                );
                assert!(
                    seq_dis[8].starts_with("b "),
                    "{name}: inst 8 must be patchable `b slow`, got {:?}",
                    seq_dis
                );
                assert!(
                    !seq_dis
                        .iter()
                        .any(|s| s.starts_with("blr ") || s.starts_with("ret")),
                    "{name}: call IC must have 0 blr/ret overhead: {seq_dis:?}"
                );
                // Verify PC-relative `ldr x16` at seq_start + 8 points at `site.literal_offset`.
                let ldr_word = seq_words[2];
                assert_eq!(
                    ldr_word & 0xff00_001f,
                    0x5800_0010,
                    "{name}: ldr literal encoding"
                );
                let imm19 = (((ldr_word >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                let target = ((seq_start + 8) as i64) + (imm19 as i64) * 4;
                assert_eq!(
                    target as u32, site.literal_offset,
                    "{name}: ldr literal target mismatch"
                );
            }
        }
    }
}

#[test]
fn inline_l1_indirect_emits_zero_nzcv_probe_standalone_and_with_ic() {
    let dis = |c: &crate::backend::Compiled| -> String {
        if super::a64::tests::llvm_mc().is_none() {
            return String::new();
        }
        let words: Vec<u32> = c
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        disassemble(&words).unwrap().join("\n")
    };
    let cases: &[(&str, &[u8], crate::backend::IcKind)] = &[
        ("jmp_rax", &[0xff, 0xe0], crate::backend::IcKind::Jump),
        ("jmp_mem", &[0xff, 0x23], crate::backend::IcKind::Jump),
        ("call_rax", &[0xff, 0xd0], crate::backend::IcKind::Call),
        ("call_mem", &[0xff, 0x13], crate::backend::IcKind::Call),
    ];

    for &(name, bytes, expected_kind) in cases {
        // Standalone inline L1 (`indirect_ic: false, inline_l1_indirect: true`):
        // 0 ic_sites, 0 spills, emits 2-way `crc32cx` probe on pinned `x24` + `ldp` + `br x30`, never clobbers NZCV.
        for fuel_poll in [false, true] {
            let c = translate(
                bytes,
                PC,
                &Options {
                    fuel_poll,
                    indirect_ic: false,
                    inline_l1_indirect: true,
                    ..Options::default()
                },
            )
            .unwrap();
            assert_eq!(c.spills, 0, "{name} standalone fp={fuel_poll}: spills");
            assert!(
                c.ic_sites.is_empty(),
                "{name} standalone fp={fuel_poll}: must emit 0 ic_sites"
            );
            let d = dis(&c);
            if !d.is_empty() {
                assert!(
                    d.contains("crc32cx w9, wzr,") && d.contains("add x11, x11, x9"),
                    "{name} standalone fp={fuel_poll}: missing crc32cx L1 probe:\n{d}"
                );
                assert!(
                    d.contains("ldp x9, x30, [x11]") && d.contains("ldp x12, x30, [x11, #16]"),
                    "{name} standalone fp={fuel_poll}: missing 2-way L1 ldp pair:\n{d}"
                );
                assert!(
                    d.contains("br x30"),
                    "{name} standalone fp={fuel_poll}: missing direct br x30:\n{d}"
                );
                assert!(
                    !d.contains("subs ")
                        && !d.contains("adds ")
                        && !d.contains("cmp ")
                        && !d.contains("ands "),
                    "{name} standalone fp={fuel_poll}: must not clobber NZCV:\n{d}"
                );
                if expected_kind == crate::backend::IcKind::Call {
                    assert!(
                        !d.contains("blr ") && !d.contains("ret"),
                        "{name} standalone CallIndirect must inline RAS push (0 blr/ret):\n{d}"
                    );
                }
            }

            // Combined (`indirect_ic: true, inline_l1_indirect: true`):
            // preserves exact `IcSite` contract (`slow_offset == branch_offset + 4`,
            // `mov x16, x17; movz x17, #0` at `slow_offset`, 8B-aligned literal) AND emits inline L1 probe!
            let c_both = translate(
                bytes,
                PC,
                &Options {
                    fuel_poll,
                    indirect_ic: true,
                    inline_l1_indirect: true,
                    ..Options::default()
                },
            )
            .unwrap();
            assert_eq!(c_both.spills, 0, "{name} combined fp={fuel_poll}: spills");
            assert_eq!(c_both.ic_sites.len(), 1, "{name} combined: 1 ic_site");
            let site = c_both.ic_sites[0];
            assert_eq!(site.kind, expected_kind);
            assert_eq!(site.literal_offset % 8, 0);
            assert!(
                site.slow_offset as usize >= c_both.hot(),
                "{name} combined: slow_offset must be cold"
            );
            let slow = site.slow_offset as usize;
            let w0 = u32::from_le_bytes(c_both.code[slow..slow + 4].try_into().unwrap());
            let w1 = u32::from_le_bytes(c_both.code[slow + 4..slow + 8].try_into().unwrap());
            assert_eq!(
                w0, 0xaa11_03f0,
                "{name} combined: slow[0] must be mov x16, x17"
            );
            assert_eq!(
                w1, 0xd280_0011,
                "{name} combined: slow[4] must be movz x17, #0"
            );
            let db = dis(&c_both);
            if !db.is_empty() {
                assert!(
                    db.contains("crc32cx w9, wzr,") && db.contains("add x11, x11, x9"),
                    "{name} combined fp={fuel_poll}: missing crc32cx L1 probe:\n{db}"
                );
                assert!(
                    db.contains("ldp x9, x30, [x11]") && db.contains("ldp x12, x30, [x11, #16]"),
                    "{name} combined fp={fuel_poll}: missing 2-way L1 ldp pair:\n{db}"
                );
                assert!(
                    !db.contains("subs ")
                        && !db.contains("adds ")
                        && !db.contains("cmp ")
                        && !db.contains("ands "),
                    "{name} combined fp={fuel_poll}: must not clobber NZCV:\n{db}"
                );
            }
        }

        // Unmasked MXCSR (`mxcsr_masks != 0x3f`) must suppress inline L1 probe.
        let c_unmasked = translate(
            bytes,
            PC,
            &Options {
                inline_l1_indirect: true,
                mxcsr_masks: 0x3e,
                ..Options::default()
            },
        )
        .unwrap();
        let du = dis(&c_unmasked);
        if !du.is_empty() {
            assert!(
                !du.contains("crc32cx w9, wzr,"),
                "{name} unmasked must suppress inline L1:\n{du}"
            );
        }
    }
}

#[test]
fn in_region_loops_codegen_licm_and_zero_hot_flags() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let dis_slice = |bytes: &[u8]| -> Vec<String> {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        disassemble(&words).unwrap()
    };
    // Find the first backward branch `(src_idx, target_idx)` in `code` (the hot loop back-edge).
    let find_back_branch = |bytes: &[u8]| -> Option<(usize, usize)> {
        for (idx, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let w = u32::from_le_bytes(chunk);
            // `b imm26`: top 6 bits == 0b000101
            if (w >> 26) == 0b000101 {
                let imm26 = ((w & 0x03ff_ffff) as i32) << 6 >> 6;
                if imm26 < 0 {
                    return Some((idx, (idx as isize + imm26 as isize) as usize));
                }
            }
            // `cbz`/`cbnz`: bits [30:25] == 0b011010
            if ((w >> 25) & 0x3f) == 0b011010 {
                let imm19 = (((w >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                if imm19 < 0 {
                    return Some((idx, (idx as isize + imm19 as isize) as usize));
                }
            }
        }
        None
    };

    // 1. `int_list`: starts with faulting load, verifies 0 hot PF/AF/cfinv/mrs on both fuel_poll modes.
    #[rustfmt::skip]
    let int_list = [
        0x8b, 0x03,                   // mov eax, [rbx]
        0x48, 0x01, 0xc1,             // add rcx, rax
        0x48, 0x8b, 0x5b, 0x08,       // mov rbx, [rbx+8]
        0x48, 0x85, 0xdb,             // test rbx, rbx
        0x75, 0xf2,                   // jnz -14 -> 0
    ];
    for fuel_poll in [false, true] {
        for features in [crate::Features::MODERN, crate::Features::BASELINE] {
            let opts = Options {
                features,
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            };
            let c = translate(&int_list, PC, &opts).unwrap();
            assert_eq!(c.spills, 0, "int_list fuel_poll={fuel_poll}: 0 spills");
            assert!(c.pcs.windows(2).all(|w| w[0].0 <= w[1].0));
            assert!(c.faults.windows(2).all(|w| w[0].0 < w[1].0));
            let (back_idx, top_idx) =
                find_back_branch(&c.code).expect("int_list must emit an in-region backward branch");
            let loop_body = dis_slice(&c.code[top_idx * 4..=(back_idx * 4 + 3)]).join("\n");
            assert!(
                !loop_body.contains("strb ")
                    && !loop_body.contains("cfinv")
                    && !loop_body.contains("mrs "),
                "int_list (fuel_poll={fuel_poll}) hot loop must have 0 PF/AF/cfinv/mrs:\n{loop_body}"
            );
            assert!(
                !loop_body.contains("x28"),
                "int_list (fuel_poll={fuel_poll}) hot loop must have 0 CpuState memory ops:\n{loop_body}"
            );
        }
    }

    // 2. `x87_arith`: pure x87 loop hoists FPCR/FPSR switch into preheader!
    #[rustfmt::skip]
    let x87_arith = [
        0xdd, 0x06,                   // fld qword [rsi]
        0xdc, 0x07,                   // fadd qword [rdi]
        0xdd, 0x1a,                   // fstp qword [rdx]
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf4,                   // jnz -12 -> 0
    ];
    for fuel_poll in [false, true] {
        let opts = Options {
            fuel_poll,
            in_region_loops: true,
            ..Options::default()
        };
        let c = translate(&x87_arith, PC, &opts).unwrap();
        assert_eq!(c.spills, 0, "x87_arith fuel_poll={fuel_poll}: 0 spills");
        let (back_idx, top_idx) =
            find_back_branch(&c.code).expect("x87_arith must emit an in-region backward branch");
        let pre = dis_slice(&c.code[..top_idx * 4]).join("\n");
        let body = dis_slice(&c.code[top_idx * 4..=(back_idx * 4 + 3)]).join("\n");
        assert!(
            pre.contains("fpcr"),
            "x87_arith preheader must hoist FPCR switch:\npre:\n{pre}\nbody:\n{body}"
        );
        assert!(
            !body.contains("fpcr") && !body.contains("fpsr"),
            "x87_arith hot loop must have 0 FPCR/FPSR switches:\n{body}"
        );
    }

    // 3. `vec_sum`: 16B movaps alignment check hoisted into preheader!
    #[rustfmt::skip]
    let vec_sum = [
        0x0f, 0x28, 0x0f,             // movaps xmm1, [rdi]
        0x0f, 0x58, 0xc1,             // addps xmm0, xmm1
        0x48, 0x83, 0xc7, 0x10,       // add rdi, 16
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf0,                   // jnz -16 -> 0
    ];
    let c_vec = translate(
        &vec_sum,
        PC,
        &Options {
            fuel_poll: false,
            in_region_loops: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c_vec.spills, 0, "vec_sum: 0 spills");
    let (back_idx, top_idx) =
        find_back_branch(&c_vec.code).expect("vec_sum must emit an in-region backward branch");
    let pre_vec = dis_slice(&c_vec.code[..top_idx * 4]).join("\n");
    let body_vec = dis_slice(&c_vec.code[top_idx * 4..=(back_idx * 4 + 3)]).join("\n");
    assert!(
        pre_vec.contains("#0xf") && pre_vec.contains("cbnz "),
        "vec_sum preheader must hoist movaps 16B align check:\npre:\n{pre_vec}\nbody:\n{body_vec}"
    );
    assert!(
        !body_vec.contains("#0xf"),
        "vec_sum hot loop must have 0 movaps 16B align checks:\n{body_vec}"
    );

    // 4. Multi-block `fp32_particle` + `lz4_match` + `atomic_loop`: 0 spills, in-region back-edge.
    #[rustfmt::skip]
    let fp32_particle = [
        0xf3, 0x0f, 0x10, 0x06,       // movss xmm0, [rsi]
        0xf3, 0x0f, 0x58, 0xc1,       // addss xmm0, xmm1
        0x0f, 0x2e, 0xc2,             // ucomiss xmm0, xmm2
        0x76, 0x04,                   // jbe +4
        0xf3, 0x0f, 0x5c, 0xc2,       // subss xmm0, xmm2
        0x0f, 0x2e, 0xc4,             // ucomiss xmm0, xmm4
        0x73, 0x04,                   // jae +4
        0xf3, 0x0f, 0x58, 0xc2,       // addss xmm0, xmm2
        0xf3, 0x0f, 0x11, 0x06,       // movss [rsi], xmm0
        0x48, 0x83, 0xc6, 0x04,       // add rsi, 4
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xd8,                   // jnz -40 -> 0
    ];
    for fuel_poll in [false, true] {
        let c_fp = translate(
            &fp32_particle,
            PC,
            &Options {
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(
            c_fp.spills, 0,
            "fp32_particle fuel_poll={fuel_poll}: 0 spills"
        );
        assert_eq!(c_fp.guest_len, fp32_particle.len() as u64);
        assert!(
            find_back_branch(&c_fp.code).is_some(),
            "fp32_particle must keep back-edge in-region"
        );
    }

    #[rustfmt::skip]
    let lz4_match = [
        0x8a, 0x04, 0x0e,             // mov al, [rsi+rcx]
        0x3a, 0x04, 0x0f,             // cmp al, [rdi+rcx]
        0x75, 0x09,                   // jne +9 (early exit!)
        0x48, 0x83, 0xc1, 0x01,       // add rcx, 1
        0x48, 0x39, 0xd1,             // cmp rcx, rdx
        0x72, 0xef,                   // jb -17 -> 0
    ];
    for fuel_poll in [false, true] {
        let c_lz = translate(
            &lz4_match,
            PC,
            &Options {
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(c_lz.spills, 0, "lz4_match fuel_poll={fuel_poll}: 0 spills");
        assert_eq!(c_lz.guest_len, lz4_match.len() as u64);
        assert!(
            find_back_branch(&c_lz.code).is_some(),
            "lz4_match must keep back-edge in-region"
        );
    }

    #[rustfmt::skip]
    let atomic_loop = [
        0xf0, 0x48, 0xff, 0x03,       // lock inc qword [rbx]
        0xf0, 0x48, 0xff, 0x01,       // lock inc qword [rcx]
        0x48, 0x83, 0xef, 0x01,       // sub rdi, 1
        0x75, 0xf2,                   // jnz -14 -> 0
    ];
    let c_at = translate(
        &atomic_loop,
        PC,
        &Options {
            fuel_poll: false,
            in_region_loops: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c_at.spills, 0, "atomic_loop: 0 spills");
    let (back_at, top_at) =
        find_back_branch(&c_at.code).expect("atomic_loop must emit an in-region backward branch");
    let body_at = dis_slice(&c_at.code[top_at * 4..=(back_at * 4 + 3)]).join("\n");
    assert!(
        !body_at.contains("strb ") && !body_at.contains("cfinv"),
        "atomic_loop hot loop must have 0 PF/AF/cfinv:\n{body_at}"
    );

    // 5. Hoisted TLS base (`gs:[0x30]`) + large 64-bit constant (`movabs r8, ...; xor rax, r8`).
    #[rustfmt::skip]
    let tls_const_loop = [
        0x65, 0x48, 0x03, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // add rax, gs:[0x30]
        0x49, 0xb8, 0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12, // mov r8, 0x123456789abcdef0
        0x4c, 0x31, 0xc0,                                     // xor rax, r8
        0x48, 0x83, 0xe9, 0x01,                               // sub rcx, 1
        0x75, 0xe4,                                           // jnz -28 -> 0
    ];
    let c_licm = translate(
        &tls_const_loop,
        PC,
        &Options {
            fuel_poll: false,
            in_region_loops: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c_licm.spills, 0, "tls_const_loop: 0 spills");
    let (back_l, top_l) = find_back_branch(&c_licm.code)
        .expect("tls_const_loop must emit an in-region backward branch");
    let pre_l = dis_slice(&c_licm.code[..top_l * 4]).join("\n");
    let body_l = dis_slice(&c_licm.code[top_l * 4..=(back_l * 4 + 3)]).join("\n");
    assert!(
        pre_l.contains("x28") && pre_l.contains("movk "),
        "tls_const_loop must hoist GS base load and 64-bit const to preheader:\npre:\n{pre_l}\nbody:\n{body_l}"
    );
    assert!(
        !body_l.contains("movk "),
        "tls_const_loop hot loop must have 0 movk instructions:\n{body_l}"
    );

    // 6. Loops with net RSP delta != 0 (`push` in loop) or `ldmxcsr` safely fall back to non-loop!
    let push_loop = [0x50, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf9]; // push rax; sub rcx, 1; jnz -7
    let c_push = translate(
        &push_loop,
        PC,
        &Options {
            in_region_loops: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c_push.spills, 0);
    assert!(
        find_back_branch(&c_push.code).is_none(),
        "push-in-loop (net RSP != 0) must fall back to non-loop codegen"
    );

    let ldmxcsr_loop = [0x0f, 0xae, 0x13, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf7]; // ldmxcsr [rbx]; sub rcx, 1; jnz
    let c_mx = translate(
        &ldmxcsr_loop,
        PC,
        &Options {
            in_region_loops: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(c_mx.spills, 0);
    assert!(
        find_back_branch(&c_mx.code).is_none(),
        "ldmxcsr-in-loop must fall back to non-loop codegen"
    );
}

#[test]
fn avx_gating_and_256bit_fma_loop_keeps_ymm_hi_in_neon_with_zero_spills() {
    // 1. `Options.avx == false` (default) MUST reject VEX/AVX/FMA/F16C/BMI1/BMI2.
    let gated_cases: &[(&str, &[u8])] = &[
        ("vaddps ymm0, ymm1, ymm2", &[0xc5, 0xf4, 0x58, 0xc2]),
        (
            "vfmadd231ps ymm0, ymm1, ymm2",
            &[0xc4, 0xe2, 0x75, 0xb8, 0xc2],
        ),
        ("vcvtph2ps ymm0, xmm1", &[0xc4, 0xe2, 0x7d, 0x13, 0xc1]),
        ("andn rax, rbx, rcx", &[0xc4, 0xe2, 0xe0, 0xf2, 0xc1]),
        ("pdep rax, rbx, rcx", &[0xc4, 0xe2, 0xe3, 0xf5, 0xc1]),
        ("vzeroupper", &[0xc5, 0xf8, 0x77]),
    ];
    for &(name, code) in gated_cases {
        assert!(
            matches!(
                translate(code, PC, &Options::default()),
                Err(crate::Error::Unsupported { .. })
            ),
            "{name} must be Unsupported when Options.avx == false"
        );
        for features in [crate::Features::MODERN, crate::Features::BASELINE] {
            let c = translate(
                code,
                PC,
                &Options {
                    avx: true,
                    features,
                    ..Options::default()
                },
            )
            .unwrap_or_else(|e| panic!("{name} ({features:?}): {e:?}"));
            assert_eq!(c.spills, 0, "{name} ({features:?}): unexpected spills");
        }
    }

    // 2. 256-bit AVX2 + FMA3 inner loop (`vmovaps ymm2, [rdi]; vfmadd231ps ymm0, ymm1, ymm2;
    //    add rdi, 32; sub rcx, 1; jnz loop`):
    //    - 0 spills
    //    - `ymm0_hi` (accumulator) & `ymm1_hi` (invariant multiplier) live in NEON v16..v30
    //    - 0 `CpuState.ymm_hi` loads/stores inside the loop body!
    //    - 32-byte alignment check hoisted out of the loop body into the preheader!
    #[rustfmt::skip]
    let fma_loop: [u8; 19] = [
        0xc5, 0xfc, 0x28, 0x17,       // vmovaps ymm2, [rdi]
        0xc4, 0xe2, 0x75, 0xb8, 0xc2, // vfmadd231ps ymm0, ymm1, ymm2
        0x48, 0x83, 0xc7, 0x20,       // add rdi, 32
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xed,                   // jnz -19 -> 0
    ];
    for features in [crate::Features::MODERN, crate::Features::BASELINE] {
        let c = translate(
            &fma_loop,
            PC,
            &Options {
                avx: true,
                fuel_poll: false,
                in_region_loops: true,
                features,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(
            c.spills, 0,
            "AVX2+FMA loop ({features:?}) must have 0 spills"
        );
        let Some(_) = super::a64::tests::llvm_mc() else {
            continue;
        };
        let words: Vec<u32> = c
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        let (back_idx, top_idx) = words
            .iter()
            .enumerate()
            .find_map(|(i, &w)| {
                if (w & 0x7f80_0000) == 0x3580_0000 {
                    let imm = (((w >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                    if imm < 0 {
                        return Some((i, (i as isize + imm as isize) as usize));
                    }
                }
                if w & 0xfc00_0000 == 0x1400_0000 {
                    let imm = ((w & 0x03ff_ffff) as i32) << 6 >> 6;
                    if imm < 0 {
                        return Some((i, (i as isize + imm as isize) as usize));
                    }
                }
                None
            })
            .expect("AVX2+FMA loop must emit an in-region backward branch");
        let pre = disassemble(&words[..top_idx]).unwrap().join("\n");
        let body = disassemble(&words[top_idx..=back_idx]).unwrap().join("\n");
        assert_eq!(
            body.lines().filter(|l| l.contains("fmla")).count(),
            2,
            "256-bit vfmadd231ps must emit exactly 2 NEON fmla in loop body:\n{body}"
        );
        assert!(
            !body.contains("x28"),
            "AVX2+FMA loop body must have ZERO CpuState (ymm_hi/spill) traffic:\npre:\n{pre}\nbody:\n{body}"
        );
        assert!(
            !body.contains("#0x1f") && !body.contains("#31"),
            "32-byte alignment check must be hoisted to preheader:\npre:\n{pre}\nbody:\n{body}"
        );
        assert!(
            pre.contains("x28") && (pre.contains("q16") || pre.contains("q17")),
            "preheader must load ymm_hi into v16..v30:\npre:\n{pre}\nbody:\n{body}"
        );
    }
}

#[test]
fn tb_x87_fp64_and_atomic_loops_compile_with_zero_hot_spills_and_back_cbnz() {
    // Exact hot inner-loop bytes extracted from transbench `tb.exe` (`w_x87` Basel/Newton/Horner,
    // `w_fp64` n-body `j` loop, and `w_atomic` header + CAS retry loops).
    let cases: &[(&str, u64, &[u8], bool)] = &[
        (
            "X87_BASEL",
            0x140012b20,
            &[
                0xd9, 0xc0, 0xd8, 0xc9, 0xd8, 0xfb, 0xde, 0xc2, 0x8d, 0x48, 0xfd, 0x89, 0x4c, 0x24,
                0x38, 0xdb, 0x44, 0x24, 0x38, 0xdc, 0xc8, 0xd8, 0xfb, 0xde, 0xc2, 0x8d, 0x48, 0xfe,
                0x89, 0x4c, 0x24, 0x34, 0xdb, 0x44, 0x24, 0x34, 0xdc, 0xc8, 0xd8, 0xfb, 0xde, 0xc2,
                0x8d, 0x48, 0xff, 0x89, 0x4c, 0x24, 0x30, 0xdb, 0x44, 0x24, 0x30, 0xdc, 0xc8, 0xd8,
                0xfb, 0xde, 0xc2, 0x89, 0x44, 0x24, 0x2c, 0xdb, 0x44, 0x24, 0x2c, 0xdc, 0xc8, 0xd8,
                0xfb, 0xde, 0xc2, 0xd8, 0x05, 0x65, 0xd9, 0x03, 0x00, 0x83, 0xc0, 0x05, 0x3d, 0x45,
                0x42, 0x0f, 0x00, 0x75, 0xa7, 0xdd, 0xd8, 0xdd, 0xd9, 0xd9, 0xc0, 0xdb, 0x7c, 0x24,
                0x68, 0xd8, 0x0d, 0x4f, 0xd9, 0x03, 0x00, 0xdb, 0xbc, 0x24, 0x80, 0x00, 0x00, 0x00,
                0x48, 0x89, 0xf9, 0x4c, 0x89, 0xf2, 0xe8, 0xe5, 0xaa, 0x00, 0x00, 0xdb, 0xac, 0x24,
                0x90, 0x00,
            ],
            true,
        ),
        (
            "X87_NEWTON",
            0x140012bc0,
            &[
                0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9, 0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1,
                0xd8, 0xc9, 0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9, 0xd9, 0xc2, 0xd8, 0xf1,
                0xde, 0xc1, 0xd8, 0xc9, 0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9, 0x83, 0xc0,
                0xfb, 0x75, 0xd3, 0xdd, 0xda, 0xdd, 0xd8, 0xdb, 0x7c, 0x24, 0x3c, 0xb8, 0x40, 0x0d,
                0x03, 0x00, 0xd9, 0xee, 0xd9, 0xc0, 0xd9, 0xc1,
            ],
            true,
        ),
        (
            "X87_HORNER",
            0x140012c10,
            &[
                0xd9, 0xc2, 0xdc, 0x0d, 0xc8, 0xd8, 0x03, 0x00, 0xd9, 0xc0, 0xdc, 0x0d, 0xc8, 0xd8,
                0x03, 0x00, 0xdc, 0x05, 0xca, 0xd8, 0x03, 0x00, 0xd8, 0xc9, 0xdc, 0x05, 0xca, 0xd8,
                0x03, 0x00, 0xd8, 0xc9, 0xdc, 0x05, 0xca, 0xd8, 0x03, 0x00, 0xd8, 0xc9, 0xd9, 0xc9,
                0xdc, 0x05, 0xd0, 0xd8, 0x03, 0x00, 0xd9, 0xc9, 0xdc, 0x05, 0xc0, 0xd8, 0x03, 0x00,
                0xde, 0xf1, 0xde, 0xc2, 0xdc, 0xc2, 0xff, 0xc8, 0x75, 0xbe, 0xdd, 0xda, 0xff, 0xc3,
                0x39, 0xf3, 0xd9, 0xc9, 0xd9, 0xcb, 0xd9, 0xc9, 0x0f, 0x85, 0xac, 0xfe, 0xff, 0xff,
                0xdd, 0xdb, 0xdd, 0xd9, 0xdb, 0x6c, 0x24, 0x68, 0xdd, 0x5c, 0x24, 0x60, 0xf3, 0x0f,
                0x7e, 0x44, 0x24, 0x60, 0x66, 0x48, 0x0f, 0x7e, 0xc0, 0xdd, 0x5c, 0x24, 0x58, 0xf3,
            ],
            true,
        ),
        (
            "FP64_INNER",
            0x140012400,
            &[
                0x66, 0x45, 0x0f, 0x28, 0xf3, 0xf2, 0x44, 0x0f, 0x5c, 0x77, 0xe0, 0xf2, 0x0f, 0x10,
                0x07, 0xf2, 0x45, 0x0f, 0x10, 0x4b, 0x28, 0x66, 0x41, 0x0f, 0x28, 0xde, 0xf2, 0x0f,
                0x59, 0xd8, 0x66, 0x0f, 0x10, 0x67, 0xd0, 0x66, 0x44, 0x0f, 0x28, 0xd5, 0x66, 0x44,
                0x0f, 0x5c, 0xd4, 0x66, 0x41, 0x0f, 0x28, 0xe2, 0x66, 0x41, 0x0f, 0x59, 0xe2, 0x66,
                0x0f, 0x15, 0xe4, 0x66, 0x45, 0x0f, 0x28, 0xfa, 0xf2, 0x45, 0x0f, 0x59, 0xfa, 0xf2,
                0x44, 0x0f, 0x58, 0xfc, 0x66, 0x41, 0x0f, 0x28, 0xe6, 0xf2, 0x41, 0x0f, 0x59, 0xe6,
                0xf2, 0x41, 0x0f, 0x58, 0xe7, 0x45, 0x0f, 0x57, 0xff, 0xf2, 0x44, 0x0f, 0x51, 0xfc,
                0xf2, 0x44, 0x0f, 0x59, 0xfc, 0x66, 0x44, 0x0f, 0x28, 0xc6, 0xf2, 0x45, 0x0f, 0x5e,
                0xc7, 0x66, 0x41, 0x0f, 0x10, 0x63, 0x18, 0x66, 0x0f, 0x14, 0xc0, 0x66, 0x41, 0x0f,
                0x59, 0xc2, 0xf2, 0x41, 0x0f, 0x59, 0xd8, 0xf2, 0x45, 0x0f, 0x59, 0xf4, 0xf2, 0x45,
                0x0f, 0x59, 0xf0, 0x66, 0x45, 0x0f, 0x14, 0xc0, 0x66, 0x41, 0x0f, 0x59, 0xc0, 0x66,
                0x0f, 0x5c, 0xe0, 0x66, 0x41, 0x0f, 0x11, 0x63, 0x18, 0xf2, 0x44, 0x0f, 0x5c, 0xcb,
                0xf2, 0x45, 0x0f, 0x11, 0x4b, 0x28, 0x66, 0x45, 0x0f, 0x59, 0xd5, 0x66, 0x0f, 0x10,
                0x47, 0xe8, 0x66, 0x45, 0x0f, 0x59, 0xd0, 0x66, 0x44, 0x0f, 0x58, 0xd0, 0x66, 0x44,
                0x0f, 0x11, 0x57, 0xe8, 0xf2, 0x44, 0x0f, 0x58, 0x77, 0xf8, 0xf2, 0x44, 0x0f, 0x11,
                0x77, 0xf8, 0x48, 0x83, 0xc7, 0x38, 0x48, 0xff, 0xce, 0x0f, 0x85, 0x1f, 0xff, 0xff,
                0xff, 0xe9, 0xca, 0xfe, 0xff, 0xff, 0x48, 0xb8, 0x25, 0x23, 0x22, 0x84, 0xe4, 0x9c,
                0xf2, 0xcb,
            ],
            false,
        ),
        (
            "ATOMIC_HDR",
            0x1400171c0,
            &[
                0x48, 0xff, 0xc2, 0x48, 0x63, 0x41, 0x08, 0x48, 0x39, 0xc2, 0x7d, 0x36, 0xf0, 0x48,
                0xff, 0x05, 0x6c, 0xca, 0x08, 0x00, 0xf0, 0x48, 0x83, 0x01, 0x03, 0xf6, 0xc2, 0x0f,
                0x75, 0xe2, 0x48, 0x63, 0x41, 0x0c, 0x4c, 0x8d, 0x04, 0x90, 0x48, 0x8b, 0x05, 0x5b,
                0xca, 0x08, 0x00, 0x0f, 0x1f, 0x00, 0x4c, 0x39, 0xc0, 0x73, 0xcb, 0xf0, 0x4c, 0x0f,
                0xb1, 0x05, 0x4a, 0xca, 0x08, 0x00, 0x75, 0xf0, 0xeb, 0xbe, 0x31, 0xc0, 0xc3, 0x66,
                0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
            ],
            false,
        ),
        (
            "ATOMIC_CAS",
            0x1400171f0,
            &[
                0x4c, 0x39, 0xc0, 0x73, 0xcb, 0xf0, 0x4c, 0x0f, 0xb1, 0x05, 0x4a, 0xca, 0x08, 0x00,
                0x75, 0xf0, 0xeb, 0xbe, 0x31, 0xc0, 0xc3, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00,
                0x00, 0x00, 0x00, 0x00,
            ],
            false,
        ),
    ];

    for features in [crate::Features::MODERN, crate::Features::BASELINE] {
        for fuel_poll in [false, true] {
            let copts = crate::backend::CompileOpts {
                fuel_poll,
                in_region_loops: true,
                checked_loop: false,
                indirect_ic: false,
                inline_l1: false,
                inline_ras_push: false,
                inline_ras_ret: false,
                no_ras_push: false,
                wrap_guard: false,
                wrap_guard_ends: false,
                x87_fp_armed: false,
            };
            for &(name, pc, bytes, is_x87) in cases {
                let mut f = crate::frontend::build_full(
                    bytes,
                    pc,
                    64,
                    false,
                    crate::MXCSR_ALL_MASKED,
                    false,
                )
                .unwrap();
                crate::opt::run(&mut f);
                crate::policy::apply(&mut f, crate::policy::Policy::Proven);
                let low =
                    super::lower::lower(&f, &features, copts, &mut |_| {}, &mut Default::default())
                        .unwrap();
                assert!(
                    low.is_loop,
                    "{name} ({features:?}, fuel={fuel_poll}) must be detected as in-region loop"
                );
                let (_, _, hot_spills, _) =
                    super::ra::allocate_loop(&low, &mut Default::default()).unwrap();
                assert_eq!(
                    hot_spills, 0,
                    "{name} ({features:?}, fuel={fuel_poll}) must have 0 hot loop spills"
                );
                let c = super::compile_with_opts(&f, &features, copts).unwrap();
                let words: Vec<u32> = c
                    .code
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b))
                    .collect();
                let (back_idx, top_idx) = words
                    .iter()
                    .enumerate()
                    .find_map(|(i, &w)| {
                        if (w & 0x7f80_0000) == 0x3580_0000 {
                            let imm = (((w >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                            if imm < 0 {
                                return Some((i, (i as isize + imm as isize) as usize));
                            }
                        }
                        None
                    })
                    .unwrap_or_else(|| {
                        panic!("{name} ({features:?}, fuel={fuel_poll}) must emit backward cbnz")
                    });
                if fuel_poll || !features.afp {
                    continue;
                }
                let Some(_) = super::a64::tests::llvm_mc() else {
                    continue;
                };
                let body = disassemble(&words[top_idx..=back_idx]).unwrap().join("\n");
                if name != "ATOMIC_CAS" {
                    assert!(
                        !body.contains("x28"),
                        "{name} hot loop body must have ZERO CpuState traffic (x87_st/FSW/FTW/PF/AF):\n{body}"
                    );
                    assert!(
                        !body.contains("cfinv") && !body.contains("rmif") && !body.contains("mrs"),
                        "{name} hot loop body must have ZERO cfinv/rmif/mrs:\n{body}"
                    );
                } else {
                    let cas_tail = body
                        .split("casal")
                        .nth(1)
                        .expect("ATOMIC_CAS must emit casal");
                    assert!(
                        !cas_tail.contains("x28") && !cas_tail.contains("cfinv"),
                        "ATOMIC_CAS retry tail must have ZERO PF/AF/cfinv:\n{body}"
                    );
                }
                if is_x87 {
                    assert!(
                        !body.contains("fpcr") && !body.contains("fpsr"),
                        "{name} hot loop body must hoist FPCR/FPSR out of the loop:\n{body}"
                    );
                }
            }
        }
    }
}

// ---- Mode::X86 (i386 / WoW64) ----

fn x86_opts() -> Options {
    Options {
        mode: crate::Mode::X86,
        ..Options::default()
    }
}

#[test]
fn x86_mode_defaults_off() {
    assert_eq!(Options::default().mode, crate::Mode::X64);
    assert_eq!(Options::default().guest_base, 0);
}

/// 4-byte-aligned guest ESP lives in `x19`: no instruction reads or writes
/// hardware SP, so an odd ESP never meets ARM64's SP alignment check and the
/// host keeps SP for its own frames.
#[test]
fn x86_esp_lives_in_x19_and_never_touches_hardware_sp() {
    let blocks: &[&[u8]] = &[
        // push ebp; mov ebp, esp; sub esp, 0x14; push esi; push edi; mov eax, [ebp+8]
        &[
            0x55, 0x89, 0xe5, 0x83, 0xec, 0x14, 0x56, 0x57, 0x8b, 0x45, 0x08,
        ],
        // pop edi; pop esi; leave; ret 8
        &[0x5f, 0x5e, 0xc9, 0xc2, 0x08, 0x00],
        // pushad; popad; pushfd; popfd; call [fs:0xc0]
        &[
            0x60, 0x61, 0x9c, 0x9d, 0x64, 0xff, 0x15, 0xc0, 0x00, 0x00, 0x00,
        ],
        // call rel32
        &[0xe8, 0x00, 0x01, 0x00, 0x00],
        // enter 0x20, 0; mov [esp+4], eax
        &[0xc8, 0x20, 0x00, 0x00, 0x89, 0x44, 0x24, 0x04],
    ];
    for code in blocks {
        let c = translate(code, 0x0040_1000, &x86_opts())
            .unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"));
        assert_eq!(c.spills, 0, "{code:02x?}");
        let words: Vec<u32> = c
            .code
            .chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let Some(l) = disassemble(&words) else {
            continue;
        };
        let l = l.join("\n");
        let uses_sp = l.lines().any(|line| {
            line.split(|ch: char| !ch.is_ascii_alphanumeric())
                .any(|tok| tok == "sp" || tok == "wsp")
        });
        assert!(!uses_sp, "{code:02x?}:\n{l}");
        assert!(l.contains("x19") || l.contains("w19"), "{code:02x?}:\n{l}");
    }
}

#[test]
fn x86_compiles_every_family() {
    let cases: &[&[u8]] = &[
        &[0x50, 0x5b],
        &[0x6a, 0x05, 0x58],
        &[0x40, 0x4b, 0x93, 0x99],
        &[0x9f, 0x9e, 0xd6, 0xd7],
        &[0x0f, 0xc7, 0x0e],
        &[0xf0, 0x0f, 0xc7, 0x0e],
        &[0xf7, 0xf3],
        &[0xf7, 0xfb],
        &[0x27, 0x2f, 0x37, 0x3f, 0xd4, 0x0a, 0xd5, 0x0a],
        &[0xce],
        &[0xf3, 0xa5],
        &[0xf3, 0xab],
        &[0xa4, 0xa6, 0xae],
        &[0xe3, 0x00],
        &[0xe2, 0xfe],
        &[0x64, 0xa1, 0x18, 0x00, 0x00, 0x00],
        &[0x64, 0x8b, 0x0d, 0x00, 0x00, 0x00, 0x00],
        &[0xcd, 0x2e, 0xc3],
        &[0xcd, 0x2f],
        &[0xd9, 0x03, 0xdc, 0x0b, 0xdd, 0x1b],
        &[0x0f, 0x6f, 0x03, 0x0f, 0xfe, 0xc1, 0x0f, 0x7f, 0x03],
        &[0x66, 0x0f, 0x6f, 0x03, 0x66, 0x0f, 0xfe, 0xc1],
        &[0xf2, 0x0f, 0x59, 0x03, 0xf2, 0x0f, 0x58, 0xc1],
        &[0x0f, 0xae, 0x03],
        &[0x0f, 0xae, 0x0b],
        &[0x67, 0x8b, 0x00],
    ];
    for c in cases {
        for guest_base in [0, 0x80_0000_0000] {
            let opts = Options {
                guest_base,
                ..x86_opts()
            };
            let r = translate(c, 0x0040_1000, &opts).unwrap_or_else(|e| panic!("{c:02x?}: {e:?}"));
            // FXRSTOR holds every loaded register until its #GP check (as in 64-bit mode).
            if *c != [0x0f, 0xae, 0x0b] {
                assert_eq!(r.spills, 0, "{c:02x?}");
            }
        }
    }
}

#[test]
fn x86_mode_leaves_x64_codegen_alone() {
    // The same bytes in 64-bit mode still sync RSP into hardware SP.
    let push = [0x50];
    let a = translate(&push, PC, &Options::default()).unwrap();
    let b = translate(
        &push,
        PC,
        &Options {
            guest_base: 0x1234_0000,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(a.code, b.code, "guest_base must not affect Mode::X64");
}

#[test]
fn no_afp_dead_upper_lane_bif_and_deferred_align_codegen() {
    use crate::Features;
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    #[rustfmt::skip]
    let vec_xform: &[u8] = &[
        0x46, 0x0f, 0x28, 0x04, 0x01, 0x0f, 0x28, 0x34, 0x11, 0x0f, 0x28, 0x7c, 0x24, 0x20, 0x0f,
        0x59, 0xfe, 0x41, 0x0f, 0x28, 0xe8, 0x0f, 0x59, 0x6c, 0x24, 0x10, 0x0f, 0x58, 0xef, 0x46,
        0x0f, 0x28, 0x0c, 0x11, 0x41, 0x0f, 0x28, 0xf9, 0x41, 0x0f, 0x59, 0xfd, 0x0f, 0x58, 0xfd,
        0x0f, 0x58, 0xf8, 0x0f, 0x29, 0x3c, 0x19, 0x41, 0x0f, 0x28, 0xea, 0x0f, 0x59, 0xee, 0x41,
        0x0f, 0x28, 0xf8, 0x0f, 0x59, 0x7c, 0x24, 0x50, 0x0f, 0x58, 0xfd, 0x41, 0x0f, 0x28, 0xe9,
        0x41, 0x0f, 0x59, 0xee, 0x0f, 0x58, 0xef, 0x0f, 0x58, 0xe9, 0x42, 0x0f, 0x29, 0x2c, 0x31,
        0x41, 0x0f, 0x28, 0xeb, 0x0f, 0x59, 0xee, 0x41, 0x0f, 0x28, 0xf8, 0x0f, 0x59, 0x7c, 0x24,
        0x40, 0x0f, 0x58, 0xfd, 0x41, 0x0f, 0x28, 0xe9, 0x41, 0x0f, 0x59, 0xef, 0x0f, 0x58, 0xef,
        0x0f, 0x58, 0xeb, 0x42, 0x0f, 0x29, 0x2c, 0x39, 0x41, 0x0f, 0x59, 0xf4, 0x44, 0x0f, 0x59,
        0x44, 0x24, 0x30, 0x44, 0x0f, 0x58, 0xc6, 0x44, 0x0f, 0x59, 0xcc, 0x45, 0x0f, 0x58, 0xc8,
        0x44, 0x0f, 0x58, 0xca, 0x46, 0x0f, 0x29, 0x0c, 0x21, 0x48, 0x83, 0xc1, 0x10, 0x48, 0x81,
        0xf9, 0x00, 0x40, 0x00, 0x00, 0x0f, 0x85, 0x50, 0xff, 0xff, 0xff,
    ];
    #[rustfmt::skip]
    let vec_clamp: &[u8] = &[
        0x42, 0x0f, 0x28, 0x0c, 0x21, 0x0f, 0x58, 0xcd, 0x0f, 0x28, 0xc6, 0x0f, 0x5e, 0xc1, 0x0f,
        0x28, 0x0c, 0x19, 0x0f, 0x59, 0xc8, 0x0f, 0x28, 0xd7, 0x0f, 0xc2, 0xd1, 0x05, 0x0f, 0x28,
        0xd9, 0x0f, 0xc2, 0xde, 0x05, 0x0f, 0x28, 0xe1, 0x0f, 0xc2, 0xe6, 0x01, 0x0f, 0x56, 0xe2,
        0x0f, 0x56, 0xda, 0x0f, 0x28, 0xd7, 0x0f, 0x54, 0xd4, 0x0f, 0x55, 0xe6, 0x0f, 0x56, 0xe2,
        0x0f, 0x54, 0xe3, 0x0f, 0x55, 0xd9, 0x0f, 0x56, 0xdc, 0x0f, 0x29, 0x1c, 0x19, 0x42, 0x0f,
        0x59, 0x04, 0x31, 0x0f, 0x28, 0xcf, 0x0f, 0xc2, 0xc8, 0x05, 0x0f, 0x28, 0xd0, 0x0f, 0xc2,
        0xd6, 0x05, 0x0f, 0x28, 0xd8, 0x0f, 0xc2, 0xde, 0x01, 0x0f, 0x56, 0xd9, 0x0f, 0x56, 0xd1,
        0x0f, 0x28, 0xcf, 0x0f, 0x54, 0xcb, 0x0f, 0x55, 0xde, 0x0f, 0x56, 0xd9, 0x0f, 0x54, 0xda,
        0x0f, 0x55, 0xd0, 0x0f, 0x56, 0xd3, 0x42, 0x0f, 0x29, 0x14, 0x31, 0x48, 0x83, 0xc1, 0x10,
        0x48, 0x81, 0xf9, 0x00, 0x40, 0x00, 0x00, 0x0f, 0x85, 0x6c, 0xff, 0xff, 0xff,
    ];
    #[rustfmt::skip]
    let vec_minmax: &[u8] = &[
        0xf3, 0x0f, 0x10, 0x14, 0x19, 0xf3, 0x0f, 0x5d, 0xca, 0xf3, 0x0f, 0x5f, 0xc2, 0xf3, 0x42,
        0x0f, 0x10, 0x14, 0x31, 0xf3, 0x0f, 0x5d, 0xf2, 0xf3, 0x0f, 0x5f, 0xea, 0x48, 0x83, 0xc1,
        0x04, 0x48, 0x81, 0xf9, 0x00, 0x40, 0x00, 0x00, 0x75, 0xd8,
    ];
    #[rustfmt::skip]
    let fp64_inner: &[u8] = &[
        0x66, 0x45, 0x0f, 0x28, 0xf3, 0xf2, 0x44, 0x0f, 0x5c, 0x77, 0xe0, 0xf2, 0x0f, 0x10, 0x07,
        0xf2, 0x45, 0x0f, 0x10, 0x4b, 0x28, 0x66, 0x41, 0x0f, 0x28, 0xde, 0xf2, 0x0f, 0x59, 0xd8,
        0x66, 0x0f, 0x10, 0x67, 0xd0, 0x66, 0x44, 0x0f, 0x28, 0xd5, 0x66, 0x44, 0x0f, 0x5c, 0xd4,
        0x66, 0x41, 0x0f, 0x28, 0xe2, 0x66, 0x41, 0x0f, 0x59, 0xe2, 0x66, 0x0f, 0x15, 0xe4, 0x66,
        0x45, 0x0f, 0x28, 0xfa, 0xf2, 0x45, 0x0f, 0x59, 0xfa, 0xf2, 0x44, 0x0f, 0x58, 0xfc, 0x66,
        0x41, 0x0f, 0x28, 0xe6, 0xf2, 0x41, 0x0f, 0x59, 0xe6, 0xf2, 0x41, 0x0f, 0x58, 0xe7, 0x45,
        0x0f, 0x57, 0xff, 0xf2, 0x44, 0x0f, 0x51, 0xfc, 0xf2, 0x44, 0x0f, 0x59, 0xfc, 0x66, 0x44,
        0x0f, 0x28, 0xc6, 0xf2, 0x45, 0x0f, 0x5e, 0xc7, 0x66, 0x41, 0x0f, 0x10, 0x63, 0x18, 0x66,
        0x0f, 0x14, 0xc0, 0x66, 0x41, 0x0f, 0x59, 0xc2, 0xf2, 0x41, 0x0f, 0x59, 0xd8, 0xf2, 0x45,
        0x0f, 0x59, 0xf4, 0xf2, 0x45, 0x0f, 0x59, 0xf0, 0x66, 0x45, 0x0f, 0x14, 0xc0, 0x66, 0x41,
        0x0f, 0x59, 0xc0, 0x66, 0x0f, 0x5c, 0xe0, 0x66, 0x41, 0x0f, 0x11, 0x63, 0x18, 0xf2, 0x44,
        0x0f, 0x5c, 0xcb, 0xf2, 0x45, 0x0f, 0x11, 0x4b, 0x28, 0x66, 0x45, 0x0f, 0x59, 0xd5, 0x66,
        0x0f, 0x10, 0x47, 0xe8, 0x66, 0x45, 0x0f, 0x59, 0xd0, 0x66, 0x44, 0x0f, 0x58, 0xd0, 0x66,
        0x44, 0x0f, 0x11, 0x57, 0xe8, 0xf2, 0x44, 0x0f, 0x58, 0x77, 0xf8, 0xf2, 0x44, 0x0f, 0x11,
        0x77, 0xf8, 0x48, 0x83, 0xc7, 0x38, 0x48, 0xff, 0xce, 0x0f, 0x85, 0x1f, 0xff, 0xff, 0xff,
    ];
    #[rustfmt::skip]
    let sse_fp: &[u8] = &[
        0x43, 0x0f, 0x28, 0x1c, 0x16, 0x0f, 0x28, 0xf3, 0x0f, 0x28, 0xd3, 0x0f, 0x28, 0xeb, 0x0f,
        0xc6, 0xeb, 0x00, 0x0f, 0x59, 0x2c, 0x24, 0x0f, 0xc6, 0xf3, 0x55, 0x0f, 0x59, 0x74, 0x24,
        0x50, 0x0f, 0x58, 0xf5, 0x0f, 0xc6, 0xd3, 0xaa, 0x43, 0x0f, 0x28, 0x2c, 0x1e, 0x0f, 0x28,
        0xfd, 0x66, 0x0f, 0x3a, 0x40, 0xfd, 0x7f, 0x0f, 0x59, 0xd4, 0x0f, 0x58, 0xd6, 0x0f, 0x51,
        0xf7, 0x41, 0x0f, 0x5f, 0xf7, 0x0f, 0x5e, 0xee, 0x0f, 0x28, 0xf5, 0x41, 0x0f, 0x59, 0xec,
        0x0f, 0x58, 0xeb, 0x0f, 0xc6, 0xdb, 0xff, 0x41, 0x0f, 0x59, 0xd9, 0x0f, 0x58, 0xda, 0x66,
        0x41, 0x0f, 0x3a, 0x40, 0xf0, 0x7f, 0x0f, 0x57, 0xd2, 0x0f, 0x5f, 0xf2, 0x0f, 0x5f, 0xd9,
        0x0f, 0x5d, 0xd8, 0x44, 0x0f, 0x5d, 0xeb, 0x44, 0x0f, 0x5f, 0xf3, 0x41, 0x0f, 0x59, 0xdb,
        0x66, 0x0f, 0x3a, 0x08, 0xd3, 0x08, 0x0f, 0x59, 0xd6, 0x44, 0x0f, 0x58, 0xd2, 0x43, 0x0f,
        0x29, 0x2c, 0x16, 0x49, 0x83, 0xc6, 0x10, 0x49, 0x81, 0xfe, 0x00, 0x80, 0x00, 0x00, 0x0f,
        0x85, 0x65, 0xff, 0xff, 0xff,
    ];

    let body_dis = |bytes: &[u8], feat: Features| -> Vec<String> {
        let opts = Options {
            features: feat,
            policy: crate::policy::Policy::Proven,
            fuel_poll: false,
            in_region_loops: true,
            ..Options::default()
        };
        let c = translate(bytes, 0x140010000, &opts).unwrap();
        assert_eq!(c.spills, 0);
        let words: Vec<u32> = c
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        let (a, b) = words
            .iter()
            .enumerate()
            .find_map(|(i, &w)| {
                let imm = if (w & 0x7f80_0000) == 0x3580_0000 || (w & 0xff00_0010) == 0x5400_0000 {
                    (((w >> 5) & 0x7_ffff) as i32) << 13 >> 13
                } else if (w & 0xfc00_0000) == 0x1400_0000 {
                    ((w & 0x3ff_ffff) as i32) << 6 >> 6
                } else {
                    0
                };
                if imm < 0 {
                    return Some(((i as isize + imm as isize) as usize, i));
                }
                None
            })
            .expect("must compile in-region loop");
        disassemble(&words[a..=b]).unwrap()
    };

    // 1. vec_xform & vec_clamp: 0 alignment checks & 0 `mrs nzcv` inside the hot loop (MODERN & BASELINE).
    for feat in [Features::MODERN, Features::BASELINE] {
        let xf = body_dis(vec_xform, feat);
        assert_eq!(
            xf.len(),
            63,
            "vec_xform ({feat:?}) body:\n{}",
            xf.join("\n")
        );
        assert!(!xf.iter().any(|l| l.contains("#0xf")));

        let cl = body_dis(vec_clamp, feat);
        assert_eq!(
            cl.len(),
            49,
            "vec_clamp ({feat:?}) body:\n{}",
            cl.join("\n")
        );
        assert!(!cl.iter().any(|l| l.contains("#0xf") || l.contains("mrs")));
    }

    // 2. vec_minmax [BASELINE]: 0 `InsLane0` (`.s[0]`) in hot body via SavedLoopXmm preheader save.
    let mm = body_dis(vec_minmax, Features::BASELINE);
    assert_eq!(mm.len(), 18, "vec_minmax [BASE]:\n{}", mm.join("\n"));
    assert!(!mm.iter().any(|l| l.contains(".s[0]")));

    // 3. fp64_inner [BASELINE]: 83 -> 65 -> 64 insns (11 -> 1 `.d[0]` insert, matching 64 MODERN).
    let fp = body_dis(fp64_inner, Features::BASELINE);
    assert_eq!(fp.len(), 64, "fp64_inner [BASE]:\n{}", fp.join("\n"));
    assert_eq!(fp.iter().filter(|l| l.contains(".d[0]")).count(), 1);

    // 4. sse_fp [BASELINE]: 100 -> 92 -> 72 -> 64 -> 60 -> 59 insns (0 align checks, 0 dpps InsLane0,
    //    0 extra movs on minps/maxps; `dpps` uses `ins wzr` + 2x `faddp` and one shared masked input).
    let sf_p = body_dis(sse_fp, Features::MODERN);
    let sf_b = body_dis(sse_fp, Features::BASELINE);
    assert_eq!(sf_p.len(), 53, "sse_fp [MODERN]:\n{}", sf_p.join("\n"));
    assert_eq!(sf_b.len(), 59, "sse_fp [BASE]:\n{}", sf_b.join("\n"));
    assert!(!sf_b.iter().any(|l| l.contains("#0xf")));
    assert_eq!(sf_b.iter().filter(|l| l.starts_with("bif ")).count(), 2);

    // 5. Post-loop `cvtss2sd xmm1, xmm1` (`!in_loop`) must NOT poison `!afp` `saved_scalar_xmm`
    //    or block `PreheaderAlignCheck` `[base+idx]` folding or `CountedChunk` trip elision:
    //    0 `.s[0]` inserts, 0 `add` address ops, 0 `cbnz` loop-counter ops in hot body!
    #[rustfmt::skip]
    let dot_with_post_cvt: &[u8] = &[
        0x41, 0x0f, 0x28, 0x04, 0x04,       // movaps xmm0, [r12 + rax]
        0x41, 0x0f, 0x59, 0x44, 0x05, 0x00, // mulps xmm0, [r13 + rax]
        0x48, 0x83, 0xc0, 0x10,             // add rax, 16
        0xf3, 0x0f, 0x58, 0xc8,             // addss xmm1, xmm0
        0x0f, 0x28, 0xd0,                   // movaps xmm2, xmm0
        0x0f, 0xc6, 0xd0, 0x55,             // shufps xmm2, xmm0, 0x55
        0xf3, 0x0f, 0x58, 0xca,             // addss xmm1, xmm2
        0x0f, 0x28, 0xd0,                   // movaps xmm2, xmm0
        0x0f, 0x15, 0xd0,                   // unpckhps xmm2, xmm0
        0x0f, 0xc6, 0xc0, 0xff,             // shufps xmm0, xmm0, 0xff
        0xf3, 0x0f, 0x58, 0xca,             // addss xmm1, xmm2
        0xf3, 0x0f, 0x58, 0xc8,             // addss xmm1, xmm0
        0x48, 0x3d, 0x00, 0x40, 0x00, 0x00, // cmp rax, 0x4000
        0x75, 0xc8,                         // jne loop_top
        0xf3, 0x0f, 0x5a, 0xc9,             // cvtss2sd xmm1, xmm1 (post-loop!)
        0xc3,                               // ret
    ];
    let dp = body_dis(dot_with_post_cvt, Features::BASELINE);
    assert_eq!(dp.len(), 15, "dot_with_post_cvt [BASE]:\n{}", dp.join("\n"));
    assert!(!dp.iter().any(|l| l.contains(".s[0]")));
    assert!(!dp.iter().any(|l| l.starts_with("cbnz ")));
}

#[test]
fn aes_ni_and_pclmulqdq_gating_and_native_codegen() {
    use crate::{Error, Features};

    // Legacy SSE encodings:
    let aesenc = [0x66, 0x0f, 0x38, 0xdc, 0xc1]; // aesenc xmm0, xmm1
    let aesenclast = [0x66, 0x0f, 0x38, 0xdd, 0xc1]; // aesenclast xmm0, xmm1
    let aesdec = [0x66, 0x0f, 0x38, 0xde, 0xc1]; // aesdec xmm0, xmm1
    let aesdeclast = [0x66, 0x0f, 0x38, 0xdf, 0xc1]; // aesdeclast xmm0, xmm1
    let aesimc = [0x66, 0x0f, 0x38, 0xdb, 0xc1]; // aesimc xmm0, xmm1
    let aeskeygen = [0x66, 0x0f, 0x3a, 0xdf, 0xc1, 0x01]; // aeskeygenassist xmm0, xmm1, 1
    let pclmul00 = [0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x00]; // pclmulqdq xmm0, xmm1, 0x00
    let pclmul11 = [0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x11]; // pclmulqdq xmm0, xmm1, 0x11
    let pclmul01 = [0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x01]; // pclmulqdq xmm0, xmm1, 0x01
    let pclmul10 = [0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x10]; // pclmulqdq xmm0, xmm1, 0x10
    // 128-bit VEX encodings:
    let vaesenc = [0xc4, 0xe2, 0x71, 0xdc, 0xc2]; // vaesenc xmm0, xmm1, xmm2
    let vpclmul00 = [0xc4, 0xe3, 0x71, 0x44, 0xc2, 0x00]; // vpclmulqdq xmm0, xmm1, xmm2, 0
    // 256-bit VEX (VAES / VPCLMULQDQ):
    let vaesenc_ymm = [0xc4, 0xe2, 0x75, 0xdc, 0xc2]; // vaesenc ymm0, ymm1, ymm2
    let vpclmul_ymm = [0xc4, 0xe3, 0x75, 0x44, 0xc2, 0x00]; // vpclmulqdq ymm0, ymm1, ymm2, 0

    let is_unsup = |r: Result<super::Compiled, Error>| matches!(r, Err(Error::Unsupported { .. }));
    let tr = |code: &[u8], features: Features, avx: bool| {
        translate(
            code,
            PC,
            &Options {
                features,
                avx,
                ..Options::default()
            },
        )
    };

    // Default Features::MODERN & BASELINE keep aes=false, pmull=false: every crypto op is Unsupported.
    for feat in [Features::MODERN, Features::BASELINE] {
        assert!(!feat.aes && !feat.pmull);
        for code in [
            &aesenc[..],
            &aesenclast[..],
            &aesdec[..],
            &aesdeclast[..],
            &aesimc[..],
            &aeskeygen[..],
            &pclmul00[..],
        ] {
            assert!(is_unsup(tr(code, feat, false)));
        }
        assert!(is_unsup(tr(&vaesenc, feat, true)));
        assert!(is_unsup(tr(&vpclmul00, feat, true)));
    }

    // Independent gating: aes-only vs pmull-only.
    let aes_only = Features {
        aes: true,
        ..Features::MODERN
    };
    let pmull_only = Features {
        pmull: true,
        ..Features::MODERN
    };
    assert!(tr(&aesenc, aes_only, false).is_ok());
    assert!(tr(&vaesenc, aes_only, true).is_ok());
    assert!(is_unsup(tr(&pclmul00, aes_only, false)));
    assert!(is_unsup(tr(&vpclmul00, aes_only, true)));

    assert!(tr(&pclmul00, pmull_only, false).is_ok());
    assert!(tr(&vpclmul00, pmull_only, true).is_ok());
    assert!(is_unsup(tr(&aesenc, pmull_only, false)));
    assert!(is_unsup(tr(&vaesenc, pmull_only, true)));

    // VEX forms still require Options.avx == true.
    assert!(is_unsup(tr(&vaesenc, Features::MODERN_CRYPTO, false)));
    assert!(is_unsup(tr(&vpclmul00, Features::MODERN_CRYPTO, false)));
    assert!(is_unsup(tr(&vaesenc_ymm, Features::MODERN_CRYPTO, false)));
    assert!(is_unsup(tr(&vpclmul_ymm, Features::MODERN_CRYPTO, false)));
    // 256-bit VAES/VPCLMULQDQ translate when avx + matching feature are enabled.
    assert!(tr(&vaesenc_ymm, aes_only, true).is_ok());
    assert!(is_unsup(tr(&vaesenc_ymm, pmull_only, true)));
    assert!(tr(&vpclmul_ymm, pmull_only, true).is_ok());
    assert!(is_unsup(tr(&vpclmul_ymm, aes_only, true)));
    assert!(tr(&vaesenc_ymm, Features::MODERN_CRYPTO, true).is_ok());
    assert!(tr(&vpclmul_ymm, Features::MODERN_CRYPTO, true).is_ok());

    // A crypto op after plain code when feature is off ends the region cleanly before it.
    let mut seq = std::vec![0x48, 0x01, 0xd8]; // add rax, rbx
    seq.extend_from_slice(&aesenc);
    assert_eq!(tr(&seq, Features::MODERN, false).unwrap().guest_insts, 1);

    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let l = listing_with(&aesenc, Features::MODERN_CRYPTO).unwrap();
    assert!(
        l.contains("aese ") && l.contains("aesmc ") && l.contains("eor "),
        "{l}"
    );
    let l = listing_with(&aesenclast, Features::MODERN_CRYPTO).unwrap();
    assert!(
        l.contains("aese ") && !l.contains("aesmc ") && l.contains("eor "),
        "{l}"
    );
    let l = listing_with(&aesdec, Features::MODERN_CRYPTO).unwrap();
    assert!(
        l.contains("aesd ") && l.contains("aesimc ") && l.contains("eor "),
        "{l}"
    );
    let l = listing_with(&aesdeclast, Features::MODERN_CRYPTO).unwrap();
    assert!(
        l.contains("aesd ") && !l.contains("aesimc ") && l.contains("eor "),
        "{l}"
    );
    let l = listing_with(&aesimc, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("aesimc ") && !l.contains("aesd "), "{l}");
    let l = listing_with(&aeskeygen, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("aese ") && l.contains("tbl "), "{l}");
    let l = listing_with(&pclmul00, Features::MODERN_CRYPTO).unwrap();
    assert!(
        l.contains("pmull ") && !l.contains("pmull2 ") && !l.contains("ext "),
        "{l}"
    );
    let l = listing_with(&pclmul11, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("pmull2 ") && !l.contains("ext "), "{l}");
    let l = listing_with(&pclmul01, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("ext ") && l.contains("pmull "), "{l}");
    let l = listing_with(&pclmul10, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("ext ") && l.contains("pmull "), "{l}");
}

#[test]
fn sha_ni_gating_and_native_codegen() {
    use crate::{Error, Features};

    let sha1rnds4_0 = [0x0f, 0x3a, 0xcc, 0xc1, 0x00]; // sha1rnds4 xmm0, xmm1, 0
    let sha1rnds4_1 = [0x0f, 0x3a, 0xcc, 0xc1, 0x01]; // sha1rnds4 xmm0, xmm1, 1
    let sha1rnds4_2 = [0x0f, 0x3a, 0xcc, 0xc1, 0x02]; // sha1rnds4 xmm0, xmm1, 2
    let sha1rnds4_3 = [0x0f, 0x3a, 0xcc, 0xc1, 0x03]; // sha1rnds4 xmm0, xmm1, 3
    let sha1nexte = [0x0f, 0x38, 0xc8, 0xc1]; // sha1nexte xmm0, xmm1
    let sha1msg1 = [0x0f, 0x38, 0xc9, 0xc1]; // sha1msg1 xmm0, xmm1
    let sha1msg2 = [0x0f, 0x38, 0xca, 0xc1]; // sha1msg2 xmm0, xmm1
    let sha256rnds2 = [0x0f, 0x38, 0xcb, 0xca]; // sha256rnds2 xmm1, xmm2, <xmm0>
    let sha256msg1 = [0x0f, 0x38, 0xcc, 0xc1]; // sha256msg1 xmm0, xmm1
    let sha256msg2 = [0x0f, 0x38, 0xcd, 0xc1]; // sha256msg2 xmm0, xmm1

    let is_unsup = |r: Result<super::Compiled, Error>| matches!(r, Err(Error::Unsupported { .. }));
    let tr = |code: &[u8], features: Features| {
        translate(
            code,
            PC,
            &Options {
                features,
                ..Options::default()
            },
        )
    };

    // Default Features::MODERN & BASELINE keep sha=false: every SHA-NI op is Unsupported.
    for feat in [Features::MODERN, Features::BASELINE] {
        assert!(!feat.sha);
        for code in [
            &sha1rnds4_0[..],
            &sha1nexte[..],
            &sha1msg1[..],
            &sha1msg2[..],
            &sha256rnds2[..],
            &sha256msg1[..],
            &sha256msg2[..],
        ] {
            assert!(is_unsup(tr(code, feat)));
        }
    }

    // Independent gating: sha-only vs aes+pmull without sha.
    let sha_only = Features {
        sha: true,
        ..Features::MODERN
    };
    let no_sha = Features {
        aes: true,
        pmull: true,
        ..Features::MODERN
    };
    for code in [
        &sha1rnds4_0[..],
        &sha1nexte[..],
        &sha1msg1[..],
        &sha1msg2[..],
        &sha256rnds2[..],
        &sha256msg1[..],
        &sha256msg2[..],
    ] {
        assert!(tr(code, sha_only).is_ok());
        assert!(is_unsup(tr(code, no_sha)));
    }

    // A SHA-NI op after plain code when feature is off ends the region cleanly before it.
    let mut seq = std::vec![0x48, 0x01, 0xd8]; // add rax, rbx
    seq.extend_from_slice(&sha256rnds2);
    assert_eq!(tr(&seq, Features::MODERN).unwrap().guest_insts, 1);

    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let l = listing_with(&sha1rnds4_0, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha1c "), "{l}");
    let l = listing_with(&sha1rnds4_1, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha1p "), "{l}");
    let l = listing_with(&sha1rnds4_2, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha1m "), "{l}");
    let l = listing_with(&sha1rnds4_3, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha1p "), "{l}");
    let l = listing_with(&sha1nexte, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha1h "), "{l}");
    let l = listing_with(&sha1msg1, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("ext ") && l.contains("eor "), "{l}");
    let l = listing_with(&sha1msg2, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha1su1 "), "{l}");
    let l = listing_with(&sha256rnds2, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha256h ") && l.contains("sha256h2 "), "{l}");
    let l = listing_with(&sha256msg1, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha256su0 "), "{l}");
    let l = listing_with(&sha256msg2, Features::MODERN_CRYPTO).unwrap();
    assert!(l.contains("sha256su1 "), "{l}");
}

use super::a64::{Inst, PReg};
use std::vec;

/// Byte displacement of PC-relative `w` (`b`/`bl`/`b.cond`/`cbz`/`cbnz`/`adr`/
/// `ldr` literal), or `None` for any other word.
fn pc_rel(w: u32) -> Option<i64> {
    let sext = |v: u32, bits: u32| ((v << (32 - bits)) as i32 >> (32 - bits)) as i64;
    if w & 0x7c00_0000 == 0x1400_0000 {
        Some(sext(w & 0x03ff_ffff, 26) * 4)
    } else if w & 0xff00_0010 == 0x5400_0000
        || w & 0x7e00_0000 == 0x3400_0000
        || w & 0x3b00_0000 == 0x1800_0000
    {
        Some(sext((w >> 5) & 0x7_ffff, 19) * 4)
    } else if w & 0x7e00_0000 == 0x3600_0000 {
        Some(sext((w >> 5) & 0x3fff, 14) * 4)
    } else if w & 0x9f00_0000 == 0x1000_0000 {
        Some(sext((((w >> 5) & 0x7_ffff) << 2) | ((w >> 29) & 3), 21))
    } else {
        None
    }
}

fn word_at(code: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(code[at..at + 4].try_into().unwrap())
}

#[test]
fn retarget_moves_every_pc_relative_form_and_refuses_out_of_range() {
    use super::a64::retarget;
    let enc = |i: Inst<PReg>, at: u32, t: u32| i.encode(at, &|_| t).unwrap();
    let l = super::a64::Label(0);
    let x = PReg::x(3);
    let forms = [
        (Inst::B(l), 1i64 << 27),
        (Inst::Bl(l), 1 << 27),
        (Inst::Bcond(super::a64::Cond::Ne, l), 1 << 20),
        (
            Inst::Cbz {
                nz: true,
                sz: super::a64::Sz::W,
                rt: x,
                target: l,
            },
            1 << 20,
        ),
        (
            Inst::Tbz {
                nz: true,
                rt: x,
                bit: 35,
                target: l,
            },
            1 << 15,
        ),
        (Inst::Adr { rd: x, target: l }, 1 << 20),
        (Inst::LdrLit { rd: x, target: l }, 1 << 20),
    ];
    const AT: u32 = 0x10_0000;
    for (i, range) in forms {
        // At `AT` targeting `AT + 0x100`; moved by `d` it must equal the direct encoding.
        let w = enc(i, AT, AT + 0x100);
        assert_eq!(pc_rel(w), Some(0x100), "{i:?}");
        for d in [4i64, -0x104, 0x4_0000, -0x4_0000] {
            if d.abs() + 0x100 >= range {
                continue;
            }
            let t = (AT as i64 + 0x100 + d) as u32;
            assert_eq!(retarget(w, d), Some(enc(i, AT, t)), "{i:?} by {d:#x}");
        }
        // The last reachable displacement in each direction, and one past it.
        let fwd = range - 4 - 0x100;
        assert_eq!(pc_rel(retarget(w, fwd).unwrap()), Some(range - 4), "{i:?}");
        assert_eq!(retarget(w, fwd + 4), None, "{i:?} past +range");
        let back = -range - 0x100;
        assert_eq!(pc_rel(retarget(w, back).unwrap()), Some(-range), "{i:?}");
        assert_eq!(retarget(w, back - 4), None, "{i:?} past -range");
        // Branch-like forms need 4-byte moves.
        if !matches!(i, Inst::Adr { .. }) {
            assert_eq!(retarget(w, 2), None, "{i:?} misaligned");
        }
    }
    // Not PC-relative: `nop`, `ret`, `adrp`, a data word.
    for w in [0xd503_201f, 0xd65f_03c0, 0x9000_0000, 0] {
        assert_eq!(retarget(w, 8), None, "{w:#x}");
    }
}

/// Regions that exercise every kind of cold code: fault points, side exits,
/// traps, x87 write-back exits, exit stubs, inline caches, in-region loops.
fn split_cases() -> Vec<(&'static str, Vec<u8>, Options)> {
    let prod = Options {
        policy: crate::policy::Policy::Proven,
        fuel_poll: false,
        in_region_loops: true,
        indirect_ic: true,
        inline_l1_indirect: true,
        ..Options::default()
    };
    vec![
        (
            // mov rax,[rbx]; add rax,[rbx+8]; cmp rax,rcx; je +4; mov [rbx+16],rax; ret
            "loads, side exit, store, ret",
            vec![
                0x48, 0x8b, 0x03, 0x48, 0x03, 0x43, 0x08, 0x48, 0x39, 0xc8, 0x74, 0x04, 0x48, 0x89,
                0x43, 0x10, 0xc3,
            ],
            Options::default(),
        ),
        (
            // mov rax,[rdi]; jmp rax (inline cache + L1 probe)
            "indirect jump IC",
            vec![0x48, 0x8b, 0x07, 0xff, 0xe0],
            prod,
        ),
        (
            // mov rax,[rdi]; call rax; ret (call IC)
            "indirect call IC",
            vec![0x48, 0x8b, 0x07, 0xff, 0xd0, 0xc3],
            prod,
        ),
        (
            // loop: mov rax,[rdi]; add rcx,rax; add rdi,8; dec rdx; jnz loop; ret
            "in-region loop",
            vec![
                0x48, 0x8b, 0x07, 0x48, 0x01, 0xc1, 0x48, 0x83, 0xc7, 0x08, 0x48, 0xff, 0xca, 0x75,
                0xf1, 0xc3,
            ],
            prod,
        ),
        (
            // fld qword [rbx]; fadd qword [rbx+8]; fcomp qword [rbx+16]; fnstsw ax;
            // test ah,0x41; jp +2; fld1; fstp qword [rbx+24]; ret
            "x87 compare, branch, stores",
            vec![
                0xdd, 0x03, 0xdc, 0x43, 0x08, 0xdc, 0x5b, 0x10, 0xdf, 0xe0, 0xf6, 0xc4, 0x41, 0x7a,
                0x02, 0xd9, 0xe8, 0xdd, 0x5b, 0x18, 0xc3,
            ],
            Options::default(),
        ),
        (
            // xor edx,edx; div rcx (#DE trap); mov [rbx],rax; ret
            "trap exit",
            vec![0x31, 0xd2, 0x48, 0xf7, 0xf1, 0x48, 0x89, 0x03, 0xc3],
            Options::default(),
        ),
    ]
}

#[test]
fn hot_part_holds_no_cold_stubs() {
    use crate::state::{GLUE_EXIT, GLUE_TRAP};
    let ldr_lr = |off: u32| {
        Inst::Ld {
            sz: super::a64::MSz::X,
            rt: PReg::LR,
            rn: super::STATE,
            off: off as i32,
            acq: false,
        }
        .encode(0, &|_| 0)
        .unwrap()
    };
    let (trap_tail, exit_tail) = (ldr_lr(GLUE_TRAP), ldr_lr(GLUE_EXIT));
    let (mut hot_sum, mut code_sum) = (0usize, 0usize);
    for (name, code, opts) in split_cases() {
        let c = translate(&code, PC, &opts).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let hot = c.hot();
        assert!(c.hot_len > 0 && hot < c.code.len(), "{name}: not split");
        hot_sum += hot;
        code_sum += c.code.len();
        // Fault points are in the main trace, their recovery stubs all cold.
        assert!(!c.faults.is_empty(), "{name}: no fault points");
        for &(at, stub) in &c.faults {
            assert!((at as usize) < hot, "{name}: fault point {at:#x} cold");
            assert!(stub as usize >= hot, "{name}: fault stub {stub:#x} hot");
        }
        // An unlinked direct exit branches to its stub in the cold part.
        for x in &c.exits {
            let at = x.offset as usize;
            let w = word_at(&c.code, at);
            let t = at as i64 + pc_rel(w).unwrap_or_else(|| panic!("{name}: site {w:#x}"));
            assert!(t as usize >= hot, "{name}: exit {at:#x} stub {t:#x} hot");
        }
        // IC literals and slow paths are cold; the patched branch is hot.
        for s in &c.ic_sites {
            assert!(s.literal_offset as usize >= hot, "{name}: IC literal hot");
            assert!((s.branch_offset as usize) < hot && (s.slow_offset as usize) >= hot);
        }
        // No trap tail in hot code; every glue tail there is a direct exit
        // (indirect exits leave through it inline).
        for at in (0..hot).step_by(4) {
            assert_ne!(
                word_at(&c.code, at),
                trap_tail,
                "{name}: trap tail at {at:#x}"
            );
        }
        let hot_exit_tails = (0..hot)
            .step_by(4)
            .filter(|&at| word_at(&c.code, at) == exit_tail)
            .count();
        assert!(
            hot_exit_tails <= 1,
            "{name}: {hot_exit_tails} exit tails hot"
        );
    }
    // Cold stubs are a large share even of these small shapes (the golden
    // corpus: 47%, LEGO loop heads: 65%).
    assert!(
        (code_sum - hot_sum) * 5 > code_sum * 2,
        "cold {} of {code_sum} code bytes",
        code_sum - hot_sum
    );
}

#[test]
fn relocs_list_every_cross_part_branch_and_relocate_moves_them() {
    for (name, code, opts) in split_cases() {
        let c = translate(&code, PC, &opts).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let hot = c.hot() as i64;
        // Every PC-relative word that crosses the split is a reloc, and only those.
        let cross: Vec<u32> = (0..c.code.len())
            .step_by(4)
            .filter(|&at| {
                pc_rel(word_at(&c.code, at))
                    .is_some_and(|d| (at as i64 >= hot) != (at as i64 + d >= hot))
            })
            .map(|at| at as u32)
            .collect();
        // IC literals start zero: a `udf #0` word, never PC-relative.
        assert_eq!(c.relocs, cross, "{name}");
        // IC literals and miss paths, exit stubs and traps are reached by
        // branches; fault stubs only through the fault handler.
        assert_eq!(
            c.relocs.is_empty(),
            c.ic_sites.is_empty() && c.exits.is_empty() && !name.contains("trap"),
            "{name}: {:?}",
            c.relocs
        );
        // Moving the cold part `d` bytes keeps every target: hot words reach
        // `d` further, cold words `d` less far back.
        for d in [0x1_0000i64, 0xf_0000 - c.code.len() as i64, -0x40] {
            let mut m = c.clone();
            m.relocate(d).unwrap();
            for &at in &c.relocs {
                let at = at as usize;
                let (old, new) = (
                    pc_rel(word_at(&c.code, at)).unwrap(),
                    pc_rel(word_at(&m.code, at)).unwrap(),
                );
                let want = if (at as i64) < hot { old + d } else { old - d };
                assert_eq!(new, want, "{name}: reloc at {at:#x} by {d:#x}");
            }
            let same = |a: &[u8], b: &[u8]| {
                (0..a.len())
                    .step_by(4)
                    .filter(|at| !c.relocs.contains(&(*at as u32)))
                    .all(|at| word_at(a, at) == word_at(b, at))
            };
            assert!(same(&c.code, &m.code), "{name}: non-reloc word changed");
        }
        // Past ±1 MiB a `b.cond`/`cbz`/`adr`/`ldr` reloc can't reach: refused,
        // code untouched.
        if c.relocs.iter().any(|&at| {
            let w = word_at(&c.code, at as usize);
            w & 0x7c00_0000 != 0x1400_0000
        }) {
            let mut m = c.clone();
            assert!(m.relocate(1 << 21).is_err(), "{name}");
            assert_eq!(m.code, c.code, "{name}: failed relocate wrote code");
        }
    }
}

/// `Options.inline_ras`: a direct CALL pushes the RAS inline (no `blr` to
/// `GLUE_RAS_PUSH`), a RET pops and compares inline and `ret`s, with its only
/// slow path (`ldr x30, [x28, GLUE_RET]; br x30`) in the cold part. Neither
/// writes `NZCV`; unmasked MXCSR keeps the glue.
#[test]
fn inline_ras_pushes_and_pops_without_glue_or_flags() {
    use crate::state::{FUEL, GLUE_RAS_PUSH, GLUE_RET, POLL, RAS_EPOCH};
    // stp x9, x10, [x23], #16
    const STP_POST: u32 = 0xa881_2ae9;
    // ldp x11, x30, [x23, #-16]
    const LDP_NEG16: u32 = 0xa97f_7aeb;
    // sub x23, x23, #16
    const SUB_X23: u32 = 0xd100_42f7;
    let ldr_x28 = |rt: u32, off: u32| 0xf940_0000 | (off / 8) << 10 | 28 << 5 | rt;
    let words = |b: &[u8]| -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect()
    };
    let split = |c: &crate::backend::Compiled| {
        let hot = if c.hot_len == 0 {
            c.code.len()
        } else {
            c.hot_len as usize
        };
        (words(&c.code[..hot]), words(&c.code[hot..]))
    };
    // Flag-setting forms: adds/subs/ands (imm and reg), ccmp, msr nzcv, cfinv/axflag/rmif.
    let sets_flags = |w: u32| {
        w & 0x2000_0000 != 0 && (w & 0x1f00_0000 == 0x1100_0000 || w & 0x1f00_0000 == 0x0b00_0000)
            || w & 0x7f80_0000 == 0x7200_0000
            || w & 0x7f20_0000 == 0x6a00_0000
            || w & 0xffff_ffe0 == 0xd51b_4200
    };
    let opts = |mode, inline_ras, fuel_poll, mxcsr_masks| Options {
        mode,
        inline_ras,
        fuel_poll,
        mxcsr_masks,
        ..Options::default()
    };
    // The matcher sees subs/adds (imm, shifted, extended), ands and msr nzcv.
    for w in [
        0xf100_0400u32,
        0xab02_0020,
        0x2b22_6020,
        0x7200_0400,
        0xea02_0020,
        0xd51b_4200,
    ] {
        assert!(sets_flags(w), "{w:#x}");
    }
    assert!(!sets_flags(0xd100_0400) && !sets_flags(0x8b02_0020) && !sets_flags(0x9240_0400));
    for mode in [crate::Mode::X64, crate::Mode::X86] {
        for fuel_poll in [false, true] {
            // call rel32 (+0x100): 4-insn pinned-x23 push, then the patchable `bl` site.
            let call = [0xe8, 0x00, 0x01, 0x00, 0x00];
            let c = translate(&call, PC, &opts(mode, true, fuel_poll, 0x3f)).unwrap();
            let (hot, _) = split(&c);
            assert!(
                !hot.iter().any(|&w| w & 0xffff_fc1f == 0xd63f_0000),
                "no blr"
            );
            assert!(!hot.contains(&ldr_x28(16, GLUE_RAS_PUSH)));
            assert!(hot.contains(&ldr_x28(9, RAS_EPOCH)));
            let stp = hot
                .iter()
                .position(|&w| w == STP_POST)
                .expect("stp x9, x10, [x23], #16");
            // `adr x10, cont` points at the word after the `bl` site.
            let adr = hot
                .iter()
                .position(|&w| w & 0x9f00_001f == 0x1000_000a)
                .unwrap();
            let d = hot[adr];
            let delta = (((d >> 5) & 0x7_ffff) << 2 | (d >> 29) & 3) as usize;
            let cont = adr + delta / 4;
            assert_eq!(
                hot[cont - 1] & 0xfc00_0000,
                0x9400_0000,
                "bl site before cont"
            );
            assert_eq!(stp + 1, cont - 1, "stp immediately precedes bl");
            // Four words: ldr RAS_EPOCH, adr cont, eor tag, stp [x23], #16.
            let first = hot
                .iter()
                .position(|&w| w == ldr_x28(9, RAS_EPOCH))
                .unwrap();
            assert_eq!(cont - 1 - first, 4);
            assert!(
                !hot.iter().any(|&w| sets_flags(w)),
                "push must not write NZCV"
            );
            let glue = translate(&call, PC, &opts(mode, false, fuel_poll, 0x3f)).unwrap();
            assert!(split(&glue).0.contains(&ldr_x28(16, GLUE_RAS_PUSH)));
            let unmasked = translate(&call, PC, &opts(mode, true, fuel_poll, 0x3e)).unwrap();
            assert!(split(&unmasked).0.contains(&ldr_x28(16, GLUE_RAS_PUSH)));

            // ret: poll, ldp [x23, #-16], compare, sub x23, `ret x30`; slow path is cold.
            let c = translate(&[0xc3], PC, &opts(mode, true, fuel_poll, 0x3f)).unwrap();
            let (hot, cold) = split(&c);
            assert_eq!(hot.last(), Some(&0xd65f_03c0), "ret x30 ends the hot part");
            assert!(
                hot.contains(&ldr_x28(9, POLL))
                    && hot.contains(&LDP_NEG16)
                    && hot.contains(&SUB_X23),
                "poll + ldp [x23, #-16] + sub x23"
            );
            let poll = hot.iter().position(|&w| w == ldr_x28(9, POLL)).unwrap();
            assert_eq!(
                hot.len() - poll,
                9 + 4 * usize::from(fuel_poll),
                "the fast path, poll to ret (9 insns / 36 B on both X86 and X64)"
            );
            assert_eq!(hot.contains(&ldr_x28(10, FUEL)), fuel_poll);
            assert!(!hot.contains(&0xd61f_03c0) && !hot.contains(&ldr_x28(30, GLUE_RET)));
            let slow = cold
                .iter()
                .position(|&w| w == ldr_x28(30, GLUE_RET))
                .expect("cold glue_ret");
            assert_eq!(cold[slow + 1], 0xd61f_03c0, "br x30");
            assert!(
                !hot.iter().any(|&w| sets_flags(w)),
                "pop must not write NZCV"
            );
            // Every hot branch to the slow path is a cbz/cbnz with a relocation.
            let n_cb = hot
                .iter()
                .filter(|&&w| w & 0x7e00_0000 == 0x3400_0000)
                .count();
            assert_eq!(
                n_cb,
                1 + usize::from(fuel_poll),
                "poll|tag (+ fuel); empty-RAS u64::MAX handled by ret_empty_stub"
            );
            assert_eq!(c.relocs.len(), n_cb);
            let glue = translate(&[0xc3], PC, &opts(mode, false, fuel_poll, 0x3f)).unwrap();
            assert!(split(&glue).0.contains(&ldr_x28(30, GLUE_RET)));
            let unmasked = translate(&[0xc3], PC, &opts(mode, true, fuel_poll, 0x3e)).unwrap();
            assert!(split(&unmasked).0.contains(&ldr_x28(30, GLUE_RET)));
        }
    }
}

// ---- addressing modes (Bet #2a) ----

/// A guest access in `code`'s hot part: base register, byte offset, ordered.
fn guest_accesses(c: &crate::backend::Compiled) -> Vec<(u32, i64, bool)> {
    let mut v = Vec::new();
    for w in c.code[..c.hot()].chunks(4) {
        let w = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        let rn = (w >> 5) & 31;
        let simm9 = (((w >> 12) & 0x1ff) as i64) << 55 >> 55;
        let m = if w & 0x3b00_0000 == 0x3900_0000 {
            // ldr/str (unsigned offset), GPR or SIMD&FP.
            let (size, simd, opc) = (w >> 30, (w >> 26) & 1, (w >> 22) & 3);
            let scale = if simd == 1 && opc >= 2 { 4 } else { size };
            Some((rn, (((w >> 10) & 0xfff) << scale) as i64, false))
        } else if w & 0x3b20_0c00 == 0x3800_0000 {
            Some((rn, simm9, false))
        } else if w & 0x3f20_0c00 == 0x1900_0000 {
            Some((rn, simm9, true))
        } else {
            None
        };
        if let Some(m) = m
            && m.0 != 28
        {
            v.push(m);
        }
    }
    v
}

/// `add`/`sub` (immediate, no flags) words in `code`'s hot part: (32-bit, imm).
fn add_imms(c: &crate::backend::Compiled) -> Vec<(bool, u32)> {
    c.code[..c.hot()]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .filter(|w| w & 0x3f80_0000 == 0x1100_0000)
        .map(|w| (w >> 31 == 0, ((w >> 10) & 0xfff) << (12 * ((w >> 22) & 1))))
        .collect()
}

fn guarded(policy: crate::policy::Policy, guest_base: u64) -> Options {
    Options {
        policy,
        guest_base,
        wrap_guard: true,
        ..x86_opts()
    }
}

/// With [`Options::wrap_guard`], an i386 `[x + d]` takes `[x, #d]` when `x`
/// is below 2³² and `-256 ≤ d`, `d + size ≤ WRAP_GUARD`, and `d` encodes
/// for the access (ordered: ±256; plain: also scaled 12-bit). Without it,
/// every displacement still goes through a wrapping `add w`.
#[test]
fn x86_wrap_guard_folds_displacements_into_the_access() {
    use crate::policy::Policy;
    // mov eax, [esi+0x24]; mov [ebp-8], eax; mov ecx, [esi+eax*4+0x10];
    // mov edx, [esi+0xffffff00]; ret
    let code = [
        0x8b, 0x46, 0x24, 0x89, 0x45, 0xf8, 0x8b, 0x4c, 0x86, 0x10, 0x8b, 0x96, 0x00, 0xff, 0xff,
        0xff, 0xc3,
    ];
    let off = translate(&code, 0x0040_1000, &x86_opts()).unwrap();
    assert!(
        guest_accesses(&off).iter().all(|a| a.1 == 0),
        "{:?}",
        guest_accesses(&off)
    );
    for policy in [Policy::Strict, Policy::Proven, Policy::UnsoundPlain] {
        let c = translate(&code, 0x0040_1000, &guarded(policy, 0)).unwrap();
        let acc = guest_accesses(&c);
        // esi = x25, ebp = x29.
        for want in [(25, 0x24), (29, -8), (25, -256)] {
            assert!(
                acc.iter().any(|a| (a.0, a.1) == want),
                "{policy:?} {want:?}: {acc:?}"
            );
        }
        // `[esi+eax*4+0x10]`: the index wraps in a W add, the 0x10 folds.
        assert!(acc.iter().any(|a| a.0 != 25 && a.1 == 0x10), "{acc:?}");
        let adds = add_imms(&c);
        assert!(
            !adds
                .iter()
                .any(|&(w, i)| w && matches!(i, 0x24 | 8 | 0x10 | 0x100)),
            "{policy:?}: {adds:?}"
        );
        assert!(c.code.len() < off.code.len(), "{policy:?}");
    }
}

/// The fold's edges: `d` below -256, `d + size` past [`crate::WRAP_GUARD`],
/// an ordered offset past ±256, a base that may reach 2³² (`[eax*4 + d]`)
/// keep the wrapping `add w`; the largest plain scaled offset folds.
#[test]
fn x86_wrap_guard_keeps_the_wrap_outside_its_window() {
    use crate::policy::Policy;
    let one = |code: &[u8], policy| {
        let c = translate(code, 0x0040_1000, &guarded(policy, 0)).unwrap();
        (guest_accesses(&c), add_imms(&c))
    };
    // mov eax, [esi-0x100] / [esi-0x101]: ±256 is the signed 9-bit window.
    let (a, _) = one(&[0x8b, 0x86, 0x00, 0xff, 0xff, 0xff, 0xc3], Policy::Strict);
    assert!(a.contains(&(25, -256, true)), "{a:?}");
    let (a, adds) = one(
        &[0x8b, 0x86, 0xff, 0xfe, 0xff, 0xff, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.iter().all(|x| x.1 >= 0), "{a:?}");
    assert!(adds.contains(&(true, 0x101)), "{adds:?}");
    // mov eax, [esi+0xff] folds into `ldapur`; [esi+0x100] can't (no
    // scaled form for ordered accesses) but can as plain.
    let (a, _) = one(&[0x8b, 0x86, 0xff, 0x00, 0x00, 0x00, 0xc3], Policy::Strict);
    assert!(a.contains(&(25, 0xff, true)), "{a:?}");
    let (a, adds) = one(&[0x8b, 0x86, 0x00, 0x01, 0x00, 0x00, 0xc3], Policy::Strict);
    assert!(
        a.iter().all(|x| x.1 == 0) && adds.contains(&(true, 0x100)),
        "{a:?} {adds:?}"
    );
    let (a, _) = one(
        &[0x8b, 0x86, 0x00, 0x01, 0x00, 0x00, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.contains(&(25, 0x100, false)), "{a:?}");
    // movq xmm0, [esi+0x7ff8] (8 bytes, plain): the largest scaled offset.
    let (a, _) = one(
        &[0xf3, 0x0f, 0x7e, 0x86, 0xf8, 0x7f, 0x00, 0x00, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.contains(&(25, 0x7ff8, false)), "{a:?}");
    // movups xmm0, [esi+0xfff0] (16 bytes): d + 16 = WRAP_GUARD, folds;
    // [esi+0x10000] is past the guard.
    let (a, _) = one(
        &[0x0f, 0x10, 0x86, 0xf0, 0xff, 0x00, 0x00, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.contains(&(25, 0xfff0, false)), "{a:?}");
    let (a, _) = one(
        &[0x0f, 0x10, 0x86, 0x00, 0x00, 0x01, 0x00, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.iter().all(|x| x.1 == 0), "{a:?}");
    // mov eax, [ecx*4+0x10]: ecx*4 may reach 2³², so the sum wraps in W.
    let (a, adds) = one(
        &[0x8b, 0x04, 0x8d, 0x10, 0x00, 0x00, 0x00, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.iter().all(|x| x.1 == 0), "{a:?}");
    assert!(adds.contains(&(true, 0x10)), "{adds:?}");
    // mov eax, [esi+0x80000000]: a 2 GiB displacement never folds.
    let (a, _) = one(
        &[0x8b, 0x86, 0x00, 0x00, 0x00, 0x80, 0xc3],
        Policy::UnsoundPlain,
    );
    assert!(a.iter().all(|x| x.1 == 0), "{a:?}");
    // X64 never takes the i386 fold, whatever the option says.
    let x64 = Options {
        wrap_guard: true,
        ..Options::default()
    };
    let a = translate(&[0x8b, 0x46, 0x24, 0xc3], PC, &x64).unwrap();
    let b = translate(&[0x8b, 0x46, 0x24, 0xc3], PC, &Options::default()).unwrap();
    assert_eq!(a.code, b.code);
}

/// With a non-zero `guest_base` the fold adds it to the 64-bit base once:
/// `add xT, x25, x(guest_base)` + `[xT, #d]` instead of `add w; add x`.
#[test]
fn x86_wrap_guard_adds_guest_base_to_the_base() {
    use crate::policy::Policy;
    // mov eax, [esi+0x24]; ret
    let code = [0x8b, 0x46, 0x24, 0xc3];
    let gb = 0x90_0000_0000;
    let on = translate(&code, 0x0040_1000, &guarded(Policy::Strict, gb)).unwrap();
    let off = translate(
        &code,
        0x0040_1000,
        &Options {
            guest_base: gb,
            ..x86_opts()
        },
    )
    .unwrap();
    assert!(
        guest_accesses(&on).iter().any(|a| a.1 == 0x24),
        "{:?}",
        guest_accesses(&on)
    );
    assert!(!add_imms(&on).contains(&(true, 0x24)));
    assert!(add_imms(&off).contains(&(true, 0x24)));
    assert!(on.code.len() < off.code.len());
}

/// A pointer joined from two paths (a block parameter whose every incoming
/// value is a 32-bit register) or carried around an in-region loop folds
/// like an entry register.
#[test]
fn x86_wrap_guard_folds_joined_and_loop_carried_pointers() {
    use crate::policy::Policy;
    // test eax, eax; jz l; mov esi, edi; l: mov eax, [esi+8]; ret
    let join = [0x85, 0xc0, 0x74, 0x02, 0x89, 0xfe, 0x8b, 0x46, 0x08, 0xc3];
    // top: mov eax, [esi+8]; add esi, 4; dec ecx; jnz top; ret
    let looped = [0x8b, 0x46, 0x08, 0x83, 0xc6, 0x04, 0x49, 0x75, 0xf7, 0xc3];
    let opts = Options {
        in_region_loops: true,
        fuel_poll: false,
        max_insts: 64,
        ..guarded(Policy::Strict, 0)
    };
    for code in [&join[..], &looped[..]] {
        let c = translate(code, 0x0040_1000, &opts).unwrap();
        assert!(
            guest_accesses(&c).iter().any(|a| a.1 == 8),
            "{code:02x?}: {:?}",
            guest_accesses(&c)
        );
        assert!(!add_imms(&c).contains(&(true, 8)), "{:?}", add_imms(&c));
        // No `mov wN, w25` (`orr wN, wzr, w25`) re-zero-extends the pointer.
        let movw = c.code[..c.hot()]
            .chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .any(|w| w & 0xffff_ffe0 == 0x2a19_03e0);
        assert!(!movw, "{code:02x?}");
    }
}

/// `Lshr(_, Const(>= 32))` (e.g. `cmpxchg8b` extracting `edx = old64 >> 32`)
/// stays provably below 2³², eliminating the redundant W-register zero-extend
/// `mov w10, w1` (4 bytes) so a following `[edx + disp]` load uses `edx`'s
/// register (`x1`) directly. (Regression for the actual `below_4g_values`
/// win exercised by `fuzz:cx16:68`, which failed `a.0 == 1` on base `5bb8473`.)
#[test]
fn x86_wrap_guard_folds_cmpxchg8b_hi_lshr_below4g() {
    use crate::policy::Policy;
    // `cmpxchg8b [edx+0x20]; mov eax, [edx+0x40]; ret`
    let code = [0x0f, 0xc7, 0x4a, 0x20, 0x8b, 0x42, 0x40, 0xc3];
    let on = translate(&code, 0x0040_1000, &guarded(Policy::Strict, 0)).unwrap();
    let off = translate(&code, 0x0040_1000, &x86_opts()).unwrap();
    assert!(
        guest_accesses(&on).iter().any(|a| a.0 == 1 && a.1 == 0x40),
        "post-cmpxchg8b [edx+0x40] should use edx (x1) directly without mov w,w: {:?}",
        guest_accesses(&on)
    );
    assert!(on.code.len() < off.code.len());
}

/// X64 plain accesses take scaled 12-bit offsets; ordered ones (`ldapur`)
/// keep the `add` past ±256, as do misaligned plain offsets.
#[test]
fn plain_accesses_take_scaled_offsets() {
    use crate::policy::Policy;
    // mov rax, [rcx+0x1a8]; movss xmm0, [rcx+0x200]; movups xmm1, [rcx+0x300];
    // mov rdx, [rcx+0x1a9]; ret
    let code = [
        0x48, 0x8b, 0x81, 0xa8, 0x01, 0x00, 0x00, 0xf3, 0x0f, 0x10, 0x81, 0x00, 0x02, 0x00, 0x00,
        0x0f, 0x10, 0x89, 0x00, 0x03, 0x00, 0x00, 0x48, 0x8b, 0x91, 0xa9, 0x01, 0x00, 0x00, 0xc3,
    ];
    let plain = Options {
        policy: Policy::UnsoundPlain,
        ..Options::default()
    };
    let c = translate(&code, PC, &plain).unwrap();
    let a = guest_accesses(&c);
    for want in [(0, 0x1a8), (0, 0x200), (0, 0x300)] {
        assert!(a.iter().any(|x| (x.0, x.1) == want), "{want:?}: {a:?}");
    }
    assert!(add_imms(&c).contains(&(false, 0x1a9)), "{:?}", add_imms(&c));
    let s = translate(&code, PC, &Options::default()).unwrap();
    let adds = add_imms(&s);
    assert!(
        adds.contains(&(false, 0x1a8)) && adds.contains(&(false, 0x1a9)),
        "{adds:?}"
    );
}

/// A join whose flags only the next load's fault reads (`cmp; jge; inc;
/// L: mov cl, [ebx+esi]; cmp cl, 0x80`, LEGO `0x6a8391`): no PF/AF byte,
/// `cset` or `rmif` on the way to the load; its recovery stub writes them.
#[test]
fn join_flags_only_a_fault_reads_stay_off_the_hot_edges() {
    let words = |b: &[u8]| -> Vec<u32> {
        b.chunks(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    };
    let pf_af = |w: u32| w & 0xffc0_03e0 == 0x3900_0380 && matches!((w >> 10) & 0xfff, 200 | 201);
    let flag_op =
        |w: u32| pf_af(w) || w & 0x7fff_0fe0 == 0x1a9f_07e0 || w & 0xffe0_7c10 == 0xba00_0400;
    let x86 = [
        0x39, 0xd3, 0x7d, 0x01, 0x43, 0x8a, 0x0c, 0x33, 0x80, 0xf9, 0x80,
    ];
    let x64 = [
        0x48, 0x39, 0xd3, 0x7d, 0x03, 0x48, 0xff, 0xc3, 0x8a, 0x0c, 0x33, 0x80, 0xf9, 0x80,
    ];
    for (code, opts) in [(&x86[..], x86_opts()), (&x64[..], Options::default())] {
        let c = translate(code, 0x0040_1000, &opts).unwrap();
        let (fault, stub) = c.faults[0];
        let before = words(&c.code[..fault as usize]);
        assert!(
            !before.iter().any(|&w| flag_op(w)),
            "{code:02x?}: {before:08x?}"
        );
        let stub = words(&c.code[stub as usize..]);
        assert!(
            stub.iter().filter(|&&w| pf_af(w)).count() >= 2,
            "{code:02x?}"
        );
    }
}

/// PAUSE is a spin-wait hint: one `isb` (it used to emit nothing and spin hot).
#[test]
fn pause_lowers_to_isb() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let l = listing(&[0xf3, 0x90]).unwrap(); // pause
    assert_eq!(l.matches("isb").count(), 1, "pause:\n{l}");
    assert!(!l.contains("dmb"), "pause must not fence:\n{l}");
}

/// `vzeroupper`'s exit: `ldrb; cbnz` on `CpuState.ymm_clean`, then (only
/// when not clean) 16 `stp xzr, xzr` and the clean mark; no `str q`.
#[test]
fn vzeroupper_exit_skips_zeroing_when_clean() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let opts = Options {
        avx: true,
        ..Options::default()
    };
    let c = translate(&[0xc5, 0xf8, 0x77], PC, &opts).unwrap(); // vzeroupper
    let words: Vec<u32> = c
        .code
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let l = disassemble(&words).unwrap().join("\n");
    assert!(
        l.contains("ldrb\tw17, [x28, #203]") || l.contains("ldrb w17, [x28, #203]"),
        "{l}"
    );
    assert!(l.contains("cbz\tw17") || l.contains("cbz w17"), "{l}");
    assert_eq!(l.matches("xzr, xzr, [x17").count(), 16, "{l}");
    assert!(!l.contains("str\tq") && !l.contains("str q"), "{l}");
    // Hot part holds only `ldrb; cbz; b exit` (12 B); the 16 `stp` zeroing body lives in cold.
    assert!(
        c.hot() <= 12,
        "vzeroupper hot part too large: {} B",
        c.hot()
    );
}

/// Regression (Wave 3 `x87_homes_mem` `LdpD` on 32-bit `Mode::X86` dynamic-TOP
/// x87 regions): `write_back_regs` places the indirect/ret target RIP in
/// `SCRATCH0` (`x16`) via `ParMove` and reloads `x87_st` afterwards. Reloading
/// via `add x16, x28, #X87_ST` clobbered the return/indirect target RIP.
#[test]
fn x87_homes_mem_preserves_ret_target_in_x16() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let opts = Options {
        mode: crate::Mode::X86,
        x87_top: None, // dynamic TOP => x87_mem == true
        ..Options::default()
    };
    // 32-bit `fldz; ret` (touches x87_st with dynamic TOP and exits via Ret -> x16).
    let c = translate(&[0xd9, 0xee, 0xc3], 0x0040_1000, &opts).unwrap();
    let hot_words: Vec<u32> = c.code[..c.hot_len as usize]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let l = disassemble(&hot_words).unwrap().join("\n");
    // Entry stores use x16; the hot `ret` exit reload must use x17 so x16
    // keeps the popped guest return address.
    assert!(
        l.contains("ldp\td8, d9, [x17]") || l.contains("ldp d8, d9, [x17]"),
        "expected hot exit x87_homes_mem reload via x17:\n{l}"
    );
    assert!(
        !l.contains("ldp\td8, d9, [x16]") && !l.contains("ldp d8, d9, [x16]"),
        "hot exit x87_homes_mem must not clobber x16:\n{l}"
    );
}

#[test]
fn fp_sse_avx_x87_perf_patterns() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // 1. HADDPS / DPPS lower via native `faddp` (no `uzp1`/`uzp2`).
    let l = listing(&[0xf2, 0x0f, 0x7c, 0xc1]).unwrap(); // haddps xmm0, xmm1
    assert!(l.contains("faddp"), "haddps:\n{l}");
    assert!(!l.contains("uzp1"), "haddps:\n{l}");

    let l = listing(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0xf1]).unwrap(); // dpps xmm0, xmm1, 0xf1
    assert_eq!(l.matches("faddp").count(), 2, "dpps 0xf1:\n{l}");

    // 2. FCOMIP + JBE fuses directly into `fcmp; b.cc` without touching X87_FSW.
    let c = translate(
        &[0xdf, 0xf1, 0x76, 0x02, 0x90, 0x90, 0xc3], // fcomip st0, st1; jbe +2; nop; nop; ret
        PC,
        &Options {
            x87_top: Some(0),
            ..Options::default()
        },
    )
    .unwrap();
    let hot: Vec<u32> = c.code[..c.hot_len as usize]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let l = disassemble(&hot).unwrap().join("\n");
    assert!(l.contains("fcmp"), "fcomip:\n{l}");
    assert!(
        !l.contains("#354"),
        "fcomip+jbe should not store X87_FSW:\n{l}"
    );

    // 3. Cortex-X3 (!flagm2): `comiss + je` uses `fcmpe; b.eq; b.vs` (0 mrs/msr before branch).
    let l = listing_with(
        &[0x0f, 0x2f, 0xc1, 0x74, 0x02, 0x31, 0xc0, 0xc3], // comiss xmm0, xmm1; je +2; xor eax, eax; ret
        crate::Features::BASELINE,
    )
    .unwrap();
    let before_beq = l.split("b.eq").next().unwrap();
    assert!(
        before_beq.contains("fcmpe") && !before_beq.contains("mrs") && l.contains("b.vs"),
        "comiss+je !flagm2:\n{l}"
    );

    // 4. Mode::X86 `vzeroall` only zeroes v0..v7, preserving x87 homes v8..v15.
    let c = translate(
        &[0xc5, 0xfc, 0x77, 0xc3], // vzeroall; ret
        0x0040_1000,
        &Options {
            mode: crate::Mode::X86,
            avx: true,
            ..Options::default()
        },
    )
    .unwrap();
    let hot: Vec<u32> = c.code[..c.hot_len as usize]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let l = disassemble(&hot).unwrap().join("\n");
    assert!(l.contains("v0.2d"), "x86 vzeroall:\n{l}");
    assert!(
        !l.contains("v8.2d"),
        "x86 vzeroall must not clobber v8:\n{l}"
    );
}

#[test]
fn int_flags_rep_and_dispatch_perf_patterns() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // 1. `(eax >> 2) & 0xf` followed by flag-clobbering `add ebx, eax` folds into single `ubfx`.
    let l = listing(&[0xc1, 0xe8, 0x02, 0x83, 0xe0, 0x0f, 0x01, 0xc3, 0xc3]).unwrap();
    assert!(l.contains("ubfx"), "ubfx:\n{l}");

    // 2. `cmp eax, -1; jne +2; xor ecx, ecx; add eax, 1; ret` uses `cmn w8, #1`.
    let l = listing(&[
        0x83, 0xf8, 0xff, // cmp eax, -1
        0x75, 0x02, // jne +2
        0x31, 0xc9, // xor ecx, ecx
        0x83, 0xc0, 0x01, // add eax, 1
        0xc3, // ret
    ])
    .unwrap();
    assert!(l.contains("cmn"), "cmp -1 -> cmn:\n{l}");

    // 3. `bt eax, 5; jc +2; xor ecx, ecx; add eax, 1; ret` unpacks FlagOp::Raw to `tbnz`.
    let l = listing(&[
        0x0f, 0xba, 0xe0, 0x05, // bt eax, 5
        0x72, 0x02, // jc +2
        0x31, 0xc9, // xor ecx, ecx
        0x83, 0xc0, 0x01, // add eax, 1
        0xc3, // ret
    ])
    .unwrap();
    assert!(l.contains("tbnz"), "bt+jc -> tbnz:\n{l}");

    // 4. `rep movsb` emits paired `ldp q`/`stp q` in 64B bulk tiers.
    let l = listing(&[0xf3, 0xa4]).unwrap();
    assert!(
        l.contains("ldp q28, q29") && l.contains("stp q28, q29"),
        "rep movsb:\n{l}"
    );

    // 5. Leaf `ret` sets `skip_l1_poll`, while indirect jumps do not.
    let c_ret = translate(&[0x48, 0x01, 0xd8, 0xc3], PC, &Options::default()).unwrap();
    assert!(c_ret.skip_l1_poll);
    let c_ind = translate(&[0xff, 0xe0], PC, &Options::default()).unwrap();
    assert!(!c_ind.skip_l1_poll);

    // 6. Combined `indirect_ic && inline_l1_indirect` keeps only the 16B IC check hot
    // and outlines `slow:` + 2-way L1 probe into cold.
    let c_ic = translate(
        &[0xff, 0xe0],
        PC,
        &Options {
            indirect_ic: true,
            inline_l1_indirect: true,
            ..Options::default()
        },
    )
    .unwrap();
    let hot_words: Vec<u32> = c_ic.code[..c_ic.hot()]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let hl = disassemble(&hot_words).unwrap().join("\n");
    assert!(
        !hl.contains("ldp x9, x30") && hl.contains("ldr x10") && hl.contains("cbnz x16"),
        "hot ic must be compact (no inline L1 probe):\n{hl}"
    );
    let cold_words: Vec<u32> = c_ic.code[c_ic.hot()..]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let cl = disassemble(&cold_words).unwrap().join("\n");
    assert!(
        cl.contains("ldp x9, x30") && cl.contains("br x30"),
        "cold ic L1:\n{cl}"
    );
}

#[test]
fn wave2_simd_ptest_pmulld_store_group_and_rep_cmp_codegen() {
    use crate::Features;
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };

    // 1. PTEST + JZ / JC uses 3-insn `umaxv` + `fmov` + `cbz`/`cbnz` (0 `mrs`, 0 `NZCV`).
    let ptest_jz: &[u8] = &[
        0x66, 0x0f, 0x38, 0x17, 0xc1, // ptest xmm0, xmm1
        0x74, 0x04, // jz +4
        0x48, 0xff, 0xc0, // inc rax
        0xc3, // ret
        0x48, 0xff, 0xc8, // dec rax
        0xc3, // ret
    ];
    let l = listing(ptest_jz).unwrap();
    assert!(
        l.contains("umaxv") && (l.contains("cbz ") || l.contains("cbnz ")),
        "ptest+jz:\n{l}"
    );

    // 2. SSE2 `pmuludq`x2 emulation of `pmulld` fuses into a single `mul v.4s` (0 `umull`).
    #[rustfmt::skip]
    let sse2_pmulld: &[u8] = &[
        0x66, 0x0f, 0x6f, 0xd0,       // movdqa xmm2, xmm0
        0x66, 0x0f, 0x73, 0xd2, 0x20, // psrlq xmm2, 32
        0x66, 0x0f, 0x6f, 0xd9,       // movdqa xmm3, xmm1
        0x66, 0x0f, 0x73, 0xd3, 0x20, // psrlq xmm3, 32
        0x66, 0x0f, 0xf4, 0xc1,       // pmuludq xmm0, xmm1
        0x66, 0x0f, 0xf4, 0xd3,       // pmuludq xmm2, xmm3
        0x66, 0x0f, 0x70, 0xc0, 0x08, // pshufd xmm0, xmm0, 0x08
        0x66, 0x0f, 0x70, 0xd2, 0x08, // pshufd xmm2, xmm2, 0x08
        0x66, 0x0f, 0x62, 0xc2,       // punpckldq xmm0, xmm2
        0x66, 0x0f, 0xef, 0xd2,       // pxor xmm2, xmm2 (temp dead)
        0x66, 0x0f, 0xef, 0xdb,       // pxor xmm3, xmm3 (temp dead)
    ];
    let l = listing(sse2_pmulld).unwrap();
    assert!(
        l.contains("mul v") && l.contains(".4s") && !l.contains("umull"),
        "sse2 pmulld fusion:\n{l}"
    );

    // 3. 4x contiguous unaligned `movups [rdi+0..48]` TSO stores share ONE `#0xf` check.
    #[rustfmt::skip]
    let four_stores: &[u8] = &[
        0x0f, 0x11, 0x07,       // movups [rdi], xmm0
        0x0f, 0x11, 0x4f, 0x10, // movups [rdi+16], xmm1
        0x0f, 0x11, 0x57, 0x20, // movups [rdi+32], xmm2
        0x0f, 0x11, 0x5f, 0x30, // movups [rdi+48], xmm3
    ];
    let l = listing(four_stores).unwrap();
    let align_checks = l.lines().filter(|line| line.contains("#0xf")).count();
    let dmbs = l.lines().filter(|line| line.contains("dmb ishst")).count();
    assert_eq!(align_checks, 1, "expected 1 shared align check:\n{l}");
    assert_eq!(dmbs, 1, "expected 1 shared cold dmb ishst:\n{l}");

    // 4. 3D cross-product `shufps xmm0, xmm0, 0xC9` uses `ext v.16b, v.16b, v.16b, #4` (<= 3 insns).
    let l = listing(&[0x0f, 0xc6, 0xc0, 0xc9]).unwrap();
    assert!(l.contains("ext v"), "shufps 0xC9:\n{l}");

    // 5. `movmskps eax, xmm0; cmp eax, 0xf; je` collapses to `uminv` + `tbz`/`tbnz #31`.
    #[rustfmt::skip]
    let movmsk_all: &[u8] = &[
        0x0f, 0x50, 0xc0,       // movmskps eax, xmm0
        0x83, 0xf8, 0x0f,       // cmp eax, 15
        0x74, 0x07,             // je +7
        0x31, 0xc0,             // xor eax, eax (eax + flags dead)
        0x48, 0x83, 0xc3, 0x01, // add rbx, 1
        0xc3,                   // ret
        0x31, 0xc0,             // xor eax, eax (eax + flags dead)
        0x48, 0x83, 0xeb, 0x01, // sub rbx, 1
        0xc3,                   // ret
    ];
    let l = listing(movmsk_all).unwrap();
    assert!(
        l.contains("uminv") && (l.contains("#0x1f") || l.contains("#31")),
        "movmskps==0xf:\n{l}"
    );

    // 6. `!afp` scalar `minss` across live integer flags uses `fcmgt s` + `bsl` with 0 `mrs nzcv`.
    let minss_live_flags: &[u8] = &[
        0x48, 0x39, 0xd8, // cmp rax, rbx
        0xf3, 0x0f, 0x5d, 0xc1, // minss xmm0, xmm1
        0x74, 0x03, // je +3
        0x48, 0xff, 0xc0, // inc rax
        0xc3, // ret
    ];
    let l = listing_with(minss_live_flags, Features::BASELINE).unwrap();
    assert!(
        l.contains("fcmgt s") && l.contains("bsl v") && !l.contains("mrs"),
        "minss across live flags:\n{l}"
    );

    // 7. `repe cmpsb` and `repne scasb` emit 16B NEON `cmeq` + `uminv`/`umaxv`.
    let l_cmps = listing(&[0xf3, 0xa6]).unwrap();
    assert!(
        l_cmps.contains("cmeq v") && l_cmps.contains("uminv"),
        "repe cmpsb:\n{l_cmps}"
    );
    let l_scas = listing(&[0xf2, 0xae]).unwrap();
    assert!(
        l_scas.contains("cmeq v") && l_scas.contains("umaxv"),
        "repne scasb:\n{l_scas}"
    );
}

#[test]
fn wave3_counted_chunk_countdown_inclusive_and_addr_licm() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let opts = Options {
        fuel_poll: false,
        in_region_loops: true,
        policy: crate::policy::Policy::UnsoundPlain,
        ..Options::default()
    };
    let dis = |code: &[u8]| {
        let c = translate(code, PC, &opts).unwrap();
        let words: Vec<u32> = c.code[..c.hot_len as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        super::a64::tests::disassemble(&words)
            .unwrap_or_default()
            .join("\n")
    };
    // 1. Countdown `dec rcx; jne loop_top` (pure ALU loop, `LoopFlags::Dead`) uses `CountedChunk`.
    #[rustfmt::skip]
    let countdown: &[u8] = &[
        0x48, 0x01, 0xd0,       // add rax, rdx
        0x48, 0x83, 0xc2, 0x08, // add rdx, 8
        0x48, 0xff, 0xc9,       // dec rcx
        0x75, 0xf4,             // jne -12
        0x31, 0xdb,             // xor ebx, ebx (overwrites flags on exit)
        0xc3,                   // ret
    ];
    let l1 = dis(countdown);
    assert!(
        !l1.contains("cbnz w") && l1.contains("b.ne #-"),
        "countdown CountedChunk:\n{l1}"
    );

    // 2. Inclusive `cmp rax, r8; jle loop_top` uses `CountedChunk` (`Sle`).
    #[rustfmt::skip]
    let inclusive: &[u8] = &[
        0x03, 0x1c, 0x82,       // add ebx, [rdx + rax*4]
        0x48, 0xff, 0xc0,       // inc rax
        0x4c, 0x39, 0xc0,       // cmp rax, r8
        0x7e, 0xf5,             // jle -11
        0xc3,                   // ret
    ];
    let l2 = dis(inclusive);
    assert!(
        !l2.contains("cbnz w") && l2.contains("b.le #-"),
        "inclusive CountedChunk:\n{l2}"
    );
}

#[test]
fn wave4_fmul_elem_zero_mask_and_frame_shufb_licm() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // 1. Broadcast-lane `fmul.4s` (`mulps xmm0, shufps(xmm1, 0xaa)`).
    #[rustfmt::skip]
    let fmul_bc: &[u8] = &[
        0x0f, 0xc6, 0xc9, 0xaa, // shufps xmm1, xmm1, 0xaa
        0x0f, 0x59, 0xc1,       // mulps xmm0, xmm1
        0xc3,                   // ret
    ];
    let l_bc = listing(fmul_bc).unwrap();
    assert!(
        l_bc.contains("fmul v") && l_bc.contains(".s[2]"),
        "expected FMulElem:\n{l_bc}"
    );

    // 2. `dpps $0x7f` zeroes lane 3 via `mov v*.s[3], wzr` without `movi #0`.
    let l_dp = listing(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0x7f, 0xc3]).unwrap();
    assert!(
        l_dp.contains(".s[3], wzr") && !l_dp.contains("movi "),
        "dpps $0x7f should use ins wzr without movi:\n{l_dp}"
    );

    // 3. Loop-invariant `PROOF_FRAME_SLOT` `[rsp+0x10]` load + `PROOF_READONLY_PAGE`
    //    `pshufb` mask hoist into the preheader with zero `ldr q` / `movi #0x8f` in body.
    #[rustfmt::skip]
    let loop_code: &[u8] = &[
        0x0f, 0x59, 0x44, 0x24, 0x10,                         // 0x1000: mulps xmm0, [rsp+0x10]
        0x66, 0x0f, 0x38, 0x00, 0x05, 0xf2, 0x0f, 0x00, 0x00, // 0x1005: pshufb xmm0, [rip+0xff2] -> 0x2000
        0x48, 0xff, 0xc9,                                     // 0x100e: dec rcx
        0x75, 0xed,                                           // 0x1011: jne 0x1000
        0xc3,                                                 // 0x1013: ret
    ];
    let ro = [crate::policy::AddrRange {
        start: PC + 0x1000,
        end: PC + 0x1100,
    }];
    let fr = [crate::policy::AddrRange {
        start: PC,
        end: PC + 5,
    }];
    let hints = crate::policy::PolicyHints {
        readonly_ranges: &ro,
        frame_ranges: &fr,
        ..crate::policy::PolicyHints::EMPTY
    };
    let opts = Options {
        fuel_poll: false,
        in_region_loops: true,
        policy: crate::policy::Policy::Proven,
        ..Options::default()
    };
    let c = crate::translate_with_hints(loop_code, PC, &opts, &|_| false, &hints).unwrap();
    let words: Vec<u32> = c.code[..c.hot_len as usize]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect();
    let lines = super::a64::tests::disassemble(&words).unwrap_or_default();
    let back_idx = lines
        .iter()
        .position(|l| l.contains("#-"))
        .unwrap_or_else(|| panic!("backedge branch:\n{}", lines.join("\n")));
    let off_bytes: usize = lines[back_idx]
        .rsplit("#-")
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let body = lines[back_idx - off_bytes / 4..=back_idx].join("\n");
    assert!(
        !body.contains("ldr q") && !body.contains("#0x8f") && body.contains("tbl "),
        "frame load and pshufb mask must hoist out of loop body:\n{body}"
    );
}

#[test]
fn wave5_empty_side_exit_forwarding_sp_coalesce_and_half_nibble_af() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let opts = Options::default();
    let dis_all = |c: &super::Compiled| -> String {
        let words: Vec<u32> = c
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        super::a64::tests::disassemble(&words)
            .unwrap_or_default()
            .join("\n")
    };

    // 1a. Empty same-target direct side exit (`vector push_back` shape): forwarded
    //     directly to the hot main ExitSite (1 ExitSite, no duplicate cold stub).
    #[rustfmt::skip]
    let push_back: &[u8] = &[
        0x8b, 0x41, 0x10,       // mov eax, [rcx+0x10]
        0x3b, 0x41, 0x14,       // cmp eax, [rcx+0x14]
        0x73, 0x0e,             // jae +14 -> end (PC+22)
        0x8d, 0x50, 0x01,       // lea edx, [rax+1]
        0x89, 0x51, 0x10,       // mov [rcx+0x10], edx
        0x48, 0x8b, 0x41, 0x08, // mov rax, [rcx+8]
        0x4c, 0x89, 0x04, 0xd0, // mov [rax+rdx*8], r8
    ];
    let c_pb = crate::translate(push_back, PC, &opts).unwrap();
    assert_eq!(
        c_pb.exits.len(),
        1,
        "expected 1 forwarded ExitSite: {:?}",
        c_pb.exits
    );
    assert_eq!(c_pb.exits[0].target, PC + push_back.len() as u64);
    assert!((c_pb.exits[0].offset as usize) < c_pb.hot());

    // 1b. Non-empty side exit (needs flag materialization in cold arm: `cmp` before
    //     `jae`, and hot arm clobbers flags with `add rax, 1`) must NOT forward.
    #[rustfmt::skip]
    let side_with_flags: &[u8] = &[
        0x48, 0x39, 0xd0,       // cmp rax, rdx
        0x73, 0x04,             // jae +4 -> end (PC+9)
        0x48, 0x83, 0xc0, 0x01, // add rax, 1 (kills cmp flags on fallthrough)
    ];
    let c_fl = crate::translate(side_with_flags, PC, &opts).unwrap();
    assert_eq!(
        c_fl.exits.len(),
        2,
        "side exit with flag work must not forward"
    );

    // 1c. Side exit with a DIFFERENT target must NOT forward.
    #[rustfmt::skip]
    let diff_target: &[u8] = &[
        0x8b, 0x41, 0x10,       // mov eax, [rcx+0x10]
        0x3b, 0x41, 0x14,       // cmp eax, [rcx+0x14]
        0x73, 0x30,             // jae +48 -> different target
        0x8d, 0x50, 0x01,       // lea edx, [rax+1]
        0x89, 0x51, 0x10,       // mov [rcx+0x10], edx
    ];
    let c_dt = crate::translate(diff_target, PC, &opts).unwrap();
    assert_eq!(
        c_dt.exits.len(),
        2,
        "different-target side exit must not forward"
    );

    // 1d. Side exit needing register write-back move (`mov rax, rbx` deferred to
    //     exit ParMove) must NOT forward.
    #[rustfmt::skip]
    let side_with_move: &[u8] = &[
        0x48, 0x89, 0xd8,       // mov rax, rbx
        0x48, 0x39, 0xca,       // cmp rdx, rcx
        0x73, 0x04,             // jae +4 -> end (side exit must move rbx -> rax)
        0x48, 0x89, 0x01,       // mov [rcx], rax
        0x90,                   // nop
    ];
    let c_mv = crate::translate(side_with_move, PC, &opts).unwrap();
    assert_eq!(
        c_mv.exits.len(),
        2,
        "side exit needing register move must not forward"
    );

    // 1e. Side exit needing SP update must NOT forward.
    #[rustfmt::skip]
    let side_with_sp: &[u8] = &[
        0x48, 0x83, 0xec, 0x08, // sub rsp, 8 (no SyncSp yet, SP still Entry)
        0x48, 0x39, 0xd0,       // cmp rax, rdx
        0x73, 0x05,             // jae +5 -> end (must emit `sub sp, sp, #8`!)
        0x53,                   // push rbx
        0x48, 0x89, 0x01,       // mov [rcx], rax
        0x90,                   // nop
    ];
    let c_sp = crate::translate(side_with_sp, PC, &opts).unwrap();
    assert_eq!(
        c_sp.exits.len(),
        2,
        "side exit needing SP update must not forward"
    );

    // 2. Consecutive `push` SyncSp coalescing: 3 pushes -> single `sub sp, sp, #24`.
    #[rustfmt::skip]
    let three_pushes: &[u8] = &[
        0x55,                   // push rbp
        0x53,                   // push rbx
        0x57,                   // push rdi
        0x48, 0x89, 0xc8,       // mov rax, rcx
    ];
    let c_p3 = crate::translate(three_pushes, PC, &opts).unwrap();
    let d_p3 = dis_all(&c_p3);
    let hot_p3 = {
        let words: Vec<u32> = c_p3.code[..c_p3.hot()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        super::a64::tests::disassemble(&words)
            .unwrap_or_default()
            .join("\n")
    };
    assert!(
        hot_p3.contains("sub sp, sp, #24") && !hot_p3.contains("sub sp, sp, #8"),
        "expected coalesced `sub sp, sp, #24`:\n{hot_p3}\nfull:\n{d_p3}"
    );

    // 3. Half-nibble AF identity (`(c & 0xf) == 8`) & `adc`/`sbb` in-place `pre_store`.
    let l_add8 = listing(&[0x48, 0x83, 0xc0, 0x08]).unwrap(); // add rax, 8
    assert!(
        l_add8.contains("adds x8, x8, #8") && l_add8.contains("mvn w"),
        "add rax, 8 half-nibble AF:\n{l_add8}"
    );
    let l_sub8 = listing(&[0x48, 0x83, 0xe8, 0x08]).unwrap(); // sub rax, 8
    assert!(
        l_sub8.contains("subs x8, x8, #8") && l_sub8.contains("lsl w"),
        "sub rax, 8 half-nibble AF:\n{l_sub8}"
    );
    let l_adc = listing(&[0x48, 0x11, 0xd8]).unwrap(); // adc rax, rbx
    assert!(
        l_adc.contains("adcs x8, x8, x27") && !l_adc.contains("mov x8,"),
        "adc rax, rbx pre_store in-place:\n{l_adc}"
    );
    let l_sbb = listing(&[0x48, 0x19, 0xd8]).unwrap(); // sbb rax, rbx
    assert!(
        l_sbb.contains("sbcs x8, x8, x27") && !l_sbb.contains("mov x8,"),
        "sbb rax, rbx pre_store in-place:\n{l_sbb}"
    );
}

#[test]
fn wave5_counted_chunk_x87_ymm_zero_and_inverted_latch() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let opts = Options {
        fuel_poll: false,
        in_region_loops: true,
        avx: true,
        policy: crate::policy::Policy::Proven,
        ..Options::default()
    };
    let dis_parts = |code: &[u8]| -> (String, String) {
        let c = crate::translate(code, PC, &opts).unwrap();
        let to_asm = |bytes: &[u8]| -> String {
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&w| u32::from_le_bytes(w))
                .collect();
            super::a64::tests::disassemble(&words)
                .unwrap_or_default()
                .join("\n")
        };
        let hot = to_asm(&c.code[..c.hot()]);
        let cold = to_asm(&c.code[c.hot()..]);
        (hot, cold)
    };

    // 1. CountedChunk + LoopX87 (deferred FSW/FTW/FIP) with in-loop faulting memory load:
    //    must use CountedChunk (no trip counter `sub w*, #1; cbnz w*`) AND fault stub must
    //    test `cur_iv == iv_init` (`eor` + `cbz`, never `sub w16, ..., #4096`).
    #[rustfmt::skip]
    let x87_loop: &[u8] = &[
        0xdd, 0x04, 0xc2,       // fld qword ptr [rdx + rax*8]
        0xde, 0xc1,             // faddp st(1), st(0)
        0x48, 0xff, 0xc0,       // inc rax
        0x4c, 0x39, 0xc0,       // cmp rax, r8
        0x72, 0xf3,             // jb loop_top
        0xc3,                   // ret
    ];
    let (hot_x87, cold_x87) = dis_parts(x87_loop);
    assert!(
        !hot_x87.contains("cbnz w") && hot_x87.contains("b.lo #-"),
        "LoopX87 should use CountedChunk:\n{hot_x87}"
    );
    assert!(
        !cold_x87.contains("#4096"),
        "LoopX87 CountedChunk fault stub must check iv_init, not trip chunk:\n{cold_x87}"
    );

    // 2. CountedChunk + ymm_zero_mask with faulting load BEFORE VEX.128 write:
    //    fault stub must check `cur_iv == iv_init` (`eor x16, ...`), NEVER `sub w16, w0, #4096`!
    #[rustfmt::skip]
    let ymm_fault_loop: &[u8] = &[
        0x03, 0x1c, 0x82,             // add ebx, [rdx + rax*4] (faults before vaddss!)
        0xc5, 0xfa, 0x58, 0xc1,       // vaddss xmm0, xmm0, xmm1 (zeros ymm_hi[0])
        0x48, 0xff, 0xc0,             // inc rax
        0x4c, 0x39, 0xc0,             // cmp rax, r8
        0x72, 0xf1,                   // jb loop_top
        0xc3,                         // ret
    ];
    let (hot_ymm, cold_ymm) = dis_parts(ymm_fault_loop);
    assert!(
        !hot_ymm.contains("cbnz w") && hot_ymm.contains("b.lo #-"),
        "ymm_zero_mask loop should use CountedChunk:\n{hot_ymm}"
    );
    assert!(
        !cold_ymm.contains("#4096") && cold_ymm.contains("eor x16,"),
        "ymm_zero_mask CountedChunk fault stub must check iv_init, not Reg::V(0):\n{cold_ymm}"
    );

    // 3. CountedChunk + post_unwritten_ymm_zero != 0 (early in-region exit before VEX.128 write).
    #[rustfmt::skip]
    let ymm_early_exit: &[u8] = &[
        0x4d, 0x85, 0xc9,             // 0x00: test r9, r9
        0x74, 0x0d,                   // 0x03: je +13 -> 0x12 (early_exit: ret)
        0xc5, 0xfa, 0x58, 0xc1,       // 0x05: vaddss xmm0, xmm0, xmm1
        0x48, 0xff, 0xc0,             // 0x09: inc rax
        0x4c, 0x39, 0xc0,             // 0x0c: cmp rax, r8
        0x72, 0xef,                   // 0x0f: jb -17 -> 0x00 (loop_top)
        0xc3,                         // 0x11: normal exit: ret
        0xc3,                         // 0x12: early_exit: ret (post_unwritten_ymm_zero != 0)
    ];
    let (hot_ye, cold_ye) = dis_parts(ymm_early_exit);
    assert!(
        !hot_ye.contains("cbnz w") && hot_ye.contains("b.lo #-"),
        "post_unwritten_ymm_zero loop should use CountedChunk:\n{hot_ye}"
    );
    assert!(
        !cold_ye.contains("#4096"),
        "post_unwritten_ymm_zero CountedChunk must check iv_init:\n{cold_ye}"
    );

    // 4a. Inverted-latch CountedChunk (Shape 1: `jge exit; jmp loop_top; exit: ret`).
    #[rustfmt::skip]
    let inv_in_region: &[u8] = &[
        0x03, 0x1c, 0x82,       // 0x00: add ebx, [rdx + rax*4]
        0x48, 0xff, 0xc0,       // 0x03: inc rax
        0x4c, 0x39, 0xc0,       // 0x06: cmp rax, r8
        0x7d, 0x02,             // 0x09: jge +2 -> 0x0d (ret)
        0xeb, 0xf3,             // 0x0b: jmp -13 -> 0x00 (loop_top)
        0xc3,                   // 0x0d: ret
    ];
    let (hot_inv1, _) = dis_parts(inv_in_region);
    assert!(
        !hot_inv1.contains("cbnz w") && hot_inv1.contains("b.lt #-"),
        "inverted-latch Shape 1 should use CountedChunk (`b.lt`):\n{hot_inv1}"
    );

    // 4b. Inverted-latch CountedChunk (Shape 2: `jae out_of_region; jmp loop_top`).
    #[rustfmt::skip]
    let inv_out_region: &[u8] = &[
        0x03, 0x1c, 0x82,       // 0x00: add ebx, [rdx + rax*4]
        0x48, 0xff, 0xc0,       // 0x03: inc rax
        0x4c, 0x39, 0xc0,       // 0x06: cmp rax, r8
        0x73, 0x20,             // 0x09: jae +32 (out of region)
        0xeb, 0xf3,             // 0x0b: jmp -13 -> 0x00 (loop_top)
    ];
    let (hot_inv2, _) = dis_parts(inv_out_region);
    assert!(
        !hot_inv2.contains("cbnz w") && hot_inv2.contains("b.lo #-"),
        "inverted-latch Shape 2 should use CountedChunk (`b.lo`):\n{hot_inv2}"
    );
}

#[test]
fn wave5_addr_anchoring_hi12_lo_and_vfmla_elem() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let dis_hot = |code: &[u8], opts: &Options| -> String {
        let c = crate::translate(code, PC, opts).unwrap();
        let words: Vec<u32> = c.code[..c.hot()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        super::a64::tests::disassemble(&words)
            .unwrap_or_default()
            .join("\n")
    };

    // 1a. 64-bit SSA address anchoring: 3 large-disp TSO loads share one anchor.
    #[rustfmt::skip]
    let anchor64: &[u8] = &[
        0x8b, 0x83, 0x40, 0x12, 0x00, 0x00, // mov eax, [rbx + 0x1240]
        0x03, 0x83, 0x44, 0x12, 0x00, 0x00, // add eax, [rbx + 0x1244]
        0x03, 0x83, 0x48, 0x12, 0x00, 0x00, // add eax, [rbx + 0x1248]
        0xc3,                               // ret
    ];
    let d_a64 = dis_hot(anchor64, &Options::default());
    assert!(
        d_a64.contains("#4]") && d_a64.contains("#8]") && !d_a64.contains("#4676"),
        "64-bit large-disp anchoring should reuse 0x1240 anchor:\n{d_a64}"
    );

    // 1b. 32-bit Mode::X86 static-base anchoring gated on `wrap_guard`.
    #[rustfmt::skip]
    let anchor32: &[u8] = &[
        0x8b, 0x04, 0xb5, 0x00, 0x50, 0x40, 0x00, // mov eax, [esi*4 + 0x405000]
        0x03, 0x04, 0xb5, 0x04, 0x50, 0x40, 0x00, // add eax, [esi*4 + 0x405004]
        0xc3,                                     // ret
    ];
    let opts32_wg = Options {
        mode: crate::Mode::X86,
        guest_base: 0x90_0000_0000,
        wrap_guard: true,
        ..Options::default()
    };
    let opts32_nowg = Options {
        wrap_guard: false,
        ..opts32_wg
    };
    let d_wg = dis_hot(anchor32, &opts32_wg);
    let d_nowg = dis_hot(anchor32, &opts32_nowg);
    assert!(
        d_wg.contains("#4]") && !d_wg.contains("#20484"),
        "x86 wrap_guard anchoring should fold +4 onto 0x405000 anchor:\n{d_wg}"
    );
    assert!(
        !d_nowg.contains("ldapur w9, [x") || d_nowg.contains("#20484"),
        "x86 without wrap_guard must NOT bypass 32-bit wrap (DE-IR-10):\n{d_nowg}"
    );

    // 2. Split `hi12+lo` in `addr_mode`: TSO +/-0x1008, Plain +/-0x12344, and SA0-safe SP.
    #[rustfmt::skip]
    let tso_pos: &[u8] = &[0x8b, 0x83, 0x08, 0x10, 0x00, 0x00, 0xc3]; // mov eax, [rbx+0x1008]; ret
    let d_tp = dis_hot(tso_pos, &Options::default());
    assert!(
        d_tp.contains("add x")
            && d_tp.contains("lsl #12")
            && d_tp.contains("ldapur w8, [x")
            && d_tp.contains("#8]"),
        "TSO +0x1008 should split hi12+lo:\n{d_tp}"
    );

    #[rustfmt::skip]
    let tso_neg: &[u8] = &[0x8b, 0x83, 0xf8, 0xef, 0xff, 0xff, 0xc3]; // mov eax, [rbx-0x1008]; ret
    let d_tn = dis_hot(tso_neg, &Options::default());
    assert!(
        d_tn.contains("sub x")
            && d_tn.contains("lsl #12")
            && d_tn.contains("ldapur w8, [x")
            && d_tn.contains("#-8]"),
        "TSO -0x1008 should split hi12+lo:\n{d_tn}"
    );

    let plain_opts = Options {
        policy: crate::policy::Policy::UnsoundPlain,
        ..Options::default()
    };
    #[rustfmt::skip]
    let plain_pos: &[u8] = &[0x8b, 0x83, 0x44, 0x23, 0x01, 0x00, 0xc3]; // mov eax, [rbx+0x12344]; ret
    let d_pp = dis_hot(plain_pos, &plain_opts);
    assert!(
        d_pp.contains("add x") && d_pp.contains("#18, lsl #12") && d_pp.contains("#836]"),
        "Plain +0x12344 should split hi12+lo (2 insns vs 4):\n{d_pp}"
    );

    #[rustfmt::skip]
    let plain_neg: &[u8] = &[0x8b, 0x83, 0xbc, 0xdc, 0xfe, 0xff, 0xc3]; // mov eax, [rbx-0x12344]; ret
    let d_pn = dis_hot(plain_neg, &plain_opts);
    assert!(
        d_pn.contains("sub x") && d_pn.contains("#19, lsl #12") && d_pn.contains("#3260]"),
        "Plain -0x12344 should split hi12+lo (2 insns vs 4):\n{d_pn}"
    );

    #[rustfmt::skip]
    let sp_pos: &[u8] = &[0x8b, 0x84, 0x24, 0x08, 0x10, 0x00, 0x00, 0xc3]; // mov eax, [rsp+0x1008]; ret
    let d_sp = dis_hot(sp_pos, &Options::default());
    assert!(
        d_sp.contains("add x") && d_sp.contains("sp, #1, lsl #12") && !d_sp.contains("[sp"),
        "SP +0x1008 must compute into GPR xT (SA0-safe) and use [xT, #8]:\n{d_sp}"
    );

    // 3. Broadcast `VFmlaElem` (y broadcast ONLY; x broadcast preserves dual-NaN order).
    let avx_opts = Options {
        avx: true,
        ..Options::default()
    };
    #[rustfmt::skip]
    let fmla_y: &[u8] = &[
        0xc5, 0xf0, 0xc6, 0xc9, 0xaa, // vshufps xmm1, xmm1, xmm1, 0xaa (lane 2)
        0xc4, 0xe2, 0x69, 0xb8, 0xc1, // vfmadd231ps xmm0, xmm2, xmm1 (x=xmm2, y=xmm1, z=xmm0)
        0xc3,                         // ret
    ];
    let d_fy = dis_hot(fmla_y, &avx_opts);
    assert!(
        d_fy.contains("fmla v0.4s, v2.4s, v1.s[2]"),
        "expected VFmlaElem for broadcast y:\n{d_fy}"
    );

    #[rustfmt::skip]
    let fmls_y: &[u8] = &[
        0xc5, 0xf0, 0xc6, 0xc9, 0x55, // vshufps xmm1, xmm1, xmm1, 0x55 (lane 1)
        0xc4, 0xe2, 0x69, 0xbc, 0xc1, // vfnmadd231ps xmm0, xmm2, xmm1
        0xc3,                         // ret
    ];
    let d_fsy = dis_hot(fmls_y, &avx_opts);
    assert!(
        d_fsy.contains("fmls v0.4s, v2.4s, v1.s[1]"),
        "expected VFmlaElem (fmls) for broadcast y:\n{d_fsy}"
    );

    #[rustfmt::skip]
    let fmla_y_ddup: &[u8] = &[
        0xc5, 0xfb, 0x12, 0xc9,       // vmovddup xmm1, xmm1 (broadcast lane 0 f64)
        0xc4, 0xe2, 0xe9, 0xb8, 0xc1, // vfmadd231pd xmm0, xmm2, xmm1
        0xc3,                         // ret
    ];
    let d_fyd = dis_hot(fmla_y_ddup, &avx_opts);
    assert!(
        d_fyd.contains("fmla v0.2d, v2.2d, v1.d[0]"),
        "expected f64 VFmlaElem for vmovddup y:\n{d_fyd}"
    );

    #[rustfmt::skip]
    let fmla_x_bc: &[u8] = &[
        0xc5, 0xe8, 0xc6, 0xd2, 0xaa, // vshufps xmm2, xmm2, xmm2, 0xaa (x broadcast!)
        0xc4, 0xe2, 0x69, 0xb8, 0xc1, // vfmadd231ps xmm0, xmm2, xmm1 (x=xmm2, y=xmm1)
        0xc3,                         // ret
    ];
    let d_fx = dis_hot(fmla_x_bc, &avx_opts);
    assert!(
        d_fx.contains("dup v2.4s, v2.s[2]") && d_fx.contains("fmla v0.4s, v2.4s, v1.4s"),
        "broadcast x must NOT swap operands into VFmlaElem (dual-NaN order):\n{d_fx}"
    );
}

#[test]
fn x86_loop_addr_licm_honors_narrow32_wrap() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    // 32-bit loop reading `[ebp - 0x400]` (`ea_with_delta` emits `Add(GetReg(EBP), 0xfffffc00)`
    // in `Ty::I64` followed by `Trunc.I32 + Zext.I64`, marked `narrow32`). Preheader addr LICM
    // MUST emit a 32-bit W-register add/sub (`sub w.., w29, #1024`) so bits [63:32] stay 0;
    // emitting 64-bit `add x.., x29, xConst` produces `0x1_xxxx_xxxx` and faults in WoW64.
    #[rustfmt::skip]
    let x86_loop: &[u8] = &[
        0x03, 0x85, 0x00, 0xfc, 0xff, 0xff, // add eax, [ebp - 0x400]
        0x49,                               // dec ecx
        0x75, 0xf7,                         // jne loop_top
        0xc3,                               // ret
    ];
    let opts = crate::Options {
        mode: crate::Mode::X86,
        in_region_loops: true,
        wrap_guard: false,
        ..crate::Options::default()
    };
    let compiled = crate::translate(x86_loop, 0x1000, &opts).unwrap();
    let words: Vec<u32> = compiled.code[..compiled.hot()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect();
    let d = super::a64::tests::disassemble(&words)
        .unwrap_or_default()
        .join("\n");
    assert!(
        d.contains("sub w") && d.contains(", w29, #1024"),
        "narrow32 hoisted i386 negative-disp base must use 32-bit `sub w.., w29, #1024`:\n{d}"
    );
    assert!(
        !d.contains("x29"),
        "must not emit 64-bit x29 arithmetic for narrow32 hoisted i386 base:\n{d}"
    );

    // Large non-imm12 negative displacement `[ebp - 0x123456]` must also wrap in 32-bit W regs.
    #[rustfmt::skip]
    let x86_loop_big: &[u8] = &[
        0x03, 0x85, 0xaa, 0xcb, 0xed, 0xff, // add eax, [ebp - 0x123456]
        0x49,                               // dec ecx
        0x75, 0xf7,                         // jne loop_top
        0xc3,                               // ret
    ];
    let c_big = crate::translate(x86_loop_big, 0x2000, &opts).unwrap();
    let words_big: Vec<u32> = c_big.code[..c_big.hot()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect();
    let d_big = super::a64::tests::disassemble(&words_big)
        .unwrap_or_default()
        .join("\n");
    assert!(
        d_big.contains("add w") && d_big.contains(", w29, w") && !d_big.contains("x29"),
        "narrow32 hoisted large-disp i386 base must use 32-bit `add w.., w29, w..`:\n{d_big}"
    );
}

#[test]
fn compact_x86_ras_call_direct_and_ret_shrink_hot_code() {
    use crate::Mode;
    use crate::state::{GLUE_RAS_PUSH, GLUE_RET};
    let ldr_x28 = |rt: u32, off: u32| 0xf940_0000u32 | ((off / 8) << 10) | (28 << 5) | rt;
    let words = |b: &[u8]| -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    };
    let opts = Options {
        mode: Mode::X86,
        inline_ras: false,
        indirect_ic: true,
        fuel_poll: false,
        ..Options::default()
    };

    // CallDirect (`call +0x100`): 12 B hot tail (`bl .Lras_push_stub; bl stub; b cont_stub`),
    // 1 shared cold stub (`ldr x16, [x28, #GLUE_RAS_PUSH]; br x16`).
    let call_code = [0xe8, 0x00, 0x01, 0x00, 0x00];
    let c_call = translate(&call_code, 0x40_0000, &opts).unwrap();
    let hot = words(&c_call.code[..c_call.hot()]);
    let cold = words(&c_call.code[c_call.hot()..]);
    let site_word = (c_call.exits[0].offset / 4) as usize;
    let cont_word = (c_call.exits[1].offset / 4) as usize;
    assert_eq!(cont_word, site_word + 1, "cont immediately follows site");
    assert_eq!(hot.len(), cont_word + 1, "CallDirect ends hot block");
    // Word before `site` is `bl .Lras_push_stub` (0x9400_0000), NOT `ldr + blr`.
    assert_eq!(hot[site_word - 1] & 0xfc00_0000, 0x9400_0000);
    assert_eq!(hot[site_word] & 0xfc00_0000, 0x9400_0000);
    assert_eq!(hot[cont_word] & 0xfc00_0000, 0x1400_0000);
    assert!(
        !hot.contains(&ldr_x28(16, GLUE_RAS_PUSH)),
        "no hot GLUE_RAS_PUSH load"
    );
    let stub = cold
        .iter()
        .position(|&w| w == ldr_x28(16, GLUE_RAS_PUSH))
        .expect("cold ras_push stub");
    assert_eq!(cold[stub + 1], 0xd61f_0200, "tail-call br x16 preserves lr");

    // Ret (`ret`): 4 B hot tail (`b .Lret_stub` in `c.relocs`), cold `ldr lr, [x28, #GLUE_RET]; br lr`.
    let c_ret = translate(&[0xc3], 0x40_0000, &opts).unwrap();
    let hot_r = words(&c_ret.code[..c_ret.hot()]);
    let cold_r = words(&c_ret.code[c_ret.hot()..]);
    let last_off = ((hot_r.len() - 1) * 4) as u32;
    assert_eq!(
        hot_r.last().copied().unwrap() & 0xfc00_0000,
        0x1400_0000,
        "Ret hot tail is a single 4 B `b .Lret_stub`"
    );
    assert!(
        c_ret.relocs.contains(&last_off),
        "b .Lret_stub must be in relocs"
    );
    assert!(
        !hot_r.contains(&ldr_x28(30, GLUE_RET)),
        "no hot GLUE_RET load"
    );
    let rstub = cold_r
        .iter()
        .position(|&w| w == ldr_x28(30, GLUE_RET))
        .expect("cold ret stub");
    assert_eq!(cold_r[rstub + 1], 0xd61f_03c0, "br x30");
}

#[test]
fn static_ro_jump_table_lowers_x86_abs32_x64_abs64_and_rel32() {
    use super::Compiled;
    use crate::policy::{AddrRange, Policy, PolicyHints};
    use crate::{CompileCtx, Mode, Scratch, translate_probed_with};

    let words = |b: &[u8]| -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    };
    let assert_jt_tail = |c: &Compiled, expect_targets: &[u64]| {
        assert!(c.has_jump_table, "expected static RO jump table");
        assert!(c.ic_sites.is_empty(), "jump table must replace IC");
        let hot = words(&c.code[..c.hot()]);
        let n = hot.len();
        assert!(n >= 3);
        // Last 3 hot insns (12 B): `adr x30, .Ljtab; add x30, x30, x16, lsl #2; br x30`.
        let w_adr = hot[n - 3];
        let w_add = hot[n - 2];
        let w_br = hot[n - 1];
        assert_eq!(w_adr & 0x9f00_001f, 0x1000_001e, "adr x30, .Ljtab_cold");
        assert_eq!(
            w_add, 0x8b10_0bde,
            "add x30, x30, x16, lsl #2 (got {w_add:#010x})"
        );
        assert_eq!(w_br, 0xd61f_03c0, "br x30");
        let adr_off = ((n - 3) * 4) as u32;
        assert!(
            c.relocs.contains(&adr_off),
            "adr x30, .Ljtab_cold must be in relocs"
        );
        // Decode `adr` target and verify contiguous 4 B cold `b .Lstub_i` entries.
        let imm = (((w_adr >> 5) & 0x7_ffff) << 2) | ((w_adr >> 29) & 3);
        let disp = (((imm << 11) as i32) >> 11) as i64;
        let jtab_off = (adr_off as i64 + disp) as u32;
        assert!(jtab_off as usize >= c.hot(), ".Ljtab_cold must be in cold");
        for (i, &tgt) in expect_targets.iter().enumerate() {
            let off = jtab_off + (i as u32) * 4;
            assert!(
                c.exits.iter().any(|x| x.offset == off && x.target == tgt),
                "missing jump-table ExitSite[{i}] at {off:#x} -> {tgt:#x} in {:?}",
                c.exits
            );
        }
    };

    // 1. Mode::X86 abs32 (`cmp dl, 3; ja +0x20; movzx edx, dl; jmp dword ptr [tab + edx*4]`)
    //    with non-zero `guest_base`.
    // 1b. Large Mode::X86 switch (>64 cases, <=64 unique targets) deduplicates cold ExitSites.
    {
        let tab_big: u64 = 0x0045_0000;
        let uniq: [u64; 6] = [
            0x0041_1000,
            0x0041_1040,
            0x0041_1080,
            0x0041_10c0,
            0x0041_1100,
            0x0041_1140,
        ];
        let cases = 417usize;
        let mut tab_bytes = vec![0u8; cases * 4];
        for i in 0..cases {
            let t = uniq[i % uniq.len()] as u32;
            tab_bytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
        let mut code = Vec::new();
        // sub eax, 1; cmp eax, 416; ja +0x20; jmp dword ptr [tab_big + eax*4]
        code.extend_from_slice(&[0x83, 0xe8, 0x01]); // sub eax, 1
        code.extend_from_slice(&[0x3d, 0xa0, 0x01, 0x00, 0x00]); // cmp eax, 0x1a0
        code.extend_from_slice(&[0x77, 0x20]); // ja +0x20
        code.extend_from_slice(&[0xff, 0x24, 0x85]); // jmp dword ptr [disp32 + eax*4]
        code.extend_from_slice(&(tab_big as u32).to_le_bytes());
        let read_big = |addr: u64, dst: &mut [u8]| -> bool {
            if addr == tab_big && dst.len() == tab_bytes.len() {
                dst.copy_from_slice(&tab_bytes);
                true
            } else {
                false
            }
        };
        let ro_big = [AddrRange::new(tab_big, tab_big + 0x1000)];
        let hints_big = PolicyHints {
            readonly_ranges: &ro_big,
            ..PolicyHints::EMPTY
        };
        let opts_big = Options {
            mode: Mode::X86,
            guest_base: 0,
            policy: Policy::Proven,
            indirect_ic: true,
            inline_l1_indirect: true,
            fuel_poll: false,
            ..Options::default()
        };
        let ctx_big = CompileCtx {
            read_ro: Some(&read_big),
            ..CompileCtx::default()
        };
        let mut sc = Scratch::new();
        let c = translate_probed_with(
            &mut sc,
            &code,
            0x0041_0000,
            &opts_big,
            &|_| false,
            &hints_big,
            &ctx_big,
            &mut |_| {},
        )
        .unwrap();
        assert!(
            c.has_jump_table,
            "417-case 6-unique switch must lower to jump table"
        );
        assert!(c.ic_sites.is_empty(), "jump table must replace IC");
        // 1 side exit (`ja +0x20`) + 6 deduplicated unique jump-table exits (NOT 417!).
        assert_eq!(c.exits.len(), 1 + uniq.len(), "exits: {:?}", c.exits);
        for &u in &uniq {
            assert!(
                c.exits.iter().any(|x| x.target == u),
                "missing deduplicated ExitSite for {u:#x}"
            );
        }
        // >64 unique targets must stay rejected (IC fallback).
        let mut many_bytes = vec![0u8; 70 * 4];
        for i in 0..70u32 {
            many_bytes[(i as usize) * 4..(i as usize) * 4 + 4]
                .copy_from_slice(&(0x0042_0000 + i * 0x10).to_le_bytes());
        }
        let mut code_many = Vec::new();
        code_many.extend_from_slice(&[0x83, 0xe8, 0x01]); // sub eax, 1
        code_many.extend_from_slice(&[0x83, 0xf8, 69]); // cmp eax, 69
        code_many.extend_from_slice(&[0x77, 0x20]); // ja +0x20
        code_many.extend_from_slice(&[0xff, 0x24, 0x85]);
        code_many.extend_from_slice(&(tab_big as u32).to_le_bytes());
        let read_many = |addr: u64, dst: &mut [u8]| -> bool {
            if addr == tab_big && dst.len() == many_bytes.len() {
                dst.copy_from_slice(&many_bytes);
                true
            } else {
                false
            }
        };
        let ctx_many = CompileCtx {
            read_ro: Some(&read_many),
            ..CompileCtx::default()
        };
        let cm = translate_probed_with(
            &mut sc,
            &code_many,
            0x0041_0000,
            &opts_big,
            &|_| false,
            &hints_big,
            &ctx_many,
            &mut |_| {},
        )
        .unwrap();
        assert!(!cm.has_jump_table, ">64 unique targets must stay rejected");
    }

    // 1. Mode::X86 abs32 (`cmp dl, 3; ja +0x20; movzx edx, dl; jmp dword ptr [tab + edx*4]`)
    //    with non-zero `guest_base`.
    let tab32: u64 = 0x0044_e620;
    let targets32: [u64; 4] = [0x0041_52a6, 0x0041_52b3, 0x0041_52d0, 0x0041_5300];
    let mut tab32_bytes = [0u8; 16];
    for (i, &t) in targets32.iter().enumerate() {
        tab32_bytes[i * 4..i * 4 + 4].copy_from_slice(&(t as u32).to_le_bytes());
    }
    let mut code32 = Vec::new();
    code32.extend_from_slice(&[0x80, 0xfa, 0x03]); // cmp dl, 3
    code32.extend_from_slice(&[0x77, 0x20]); // ja +0x20
    code32.extend_from_slice(&[0x0f, 0xb6, 0xd2]); // movzx edx, dl
    code32.extend_from_slice(&[0xff, 0x24, 0x95]); // jmp dword ptr [disp32 + edx*4]
    code32.extend_from_slice(&(tab32 as u32).to_le_bytes());

    let read32 = |addr: u64, dst: &mut [u8]| -> bool {
        if addr == tab32 && dst.len() == tab32_bytes.len() {
            dst.copy_from_slice(&tab32_bytes);
            true
        } else {
            false
        }
    };
    let ro32 = [AddrRange::new(tab32, tab32 + 0x100)];
    let hints32 = PolicyHints {
        readonly_ranges: &ro32,
        ..PolicyHints::EMPTY
    };
    let opts32 = Options {
        mode: Mode::X86,
        guest_base: 0x10_0000_0000,
        policy: Policy::Proven,
        indirect_ic: true,
        inline_l1_indirect: true,
        fuel_poll: false,
        ..Options::default()
    };
    let mut scratch = Scratch::new();
    let ctx32 = CompileCtx {
        target_flags: &|_| crate::ir::FlagSet::ALL,
        fetch_span: None,
        read_ro: Some(&read32),
        is_compiled: None,
    };
    let c32 = translate_probed_with(
        &mut scratch,
        &code32,
        0x0041_528b,
        &opts32,
        &|_| false,
        &hints32,
        &ctx32,
        &mut |_| {},
    )
    .unwrap();
    assert_jt_tail(&c32, &targets32);
    assert!(c32.ro_ranges.contains(&AddrRange::new(tab32, tab32 + 16)));
    // Dead table load is eliminated completely: zero `ldr w` / `ldapur` in hot code.
    let hot32 = words(&c32.code[..c32.hot()]);
    assert!(
        !hot32.iter().any(|&w| (w & 0xffc0_0000) == 0xb940_0000),
        "dead x86-32 jump-table load must be eliminated from hot code"
    );

    // 2. Mode::X64 abs64 with architectural `RAX` preservation (`mov rax, [rbx + rcx*8]; jmp rax`).
    let pc64: u64 = 0x1_4001_0000;
    let tab64: u64 = 0x1_4005_0000;
    let targets64: [u64; 4] = [0x1_4001_1000, 0x1_4001_1040, 0x1_4001_1080, 0x1_4001_10c0];
    let mut tab64_bytes = [0u8; 32];
    for (i, &t) in targets64.iter().enumerate() {
        tab64_bytes[i * 8..i * 8 + 8].copy_from_slice(&t.to_le_bytes());
    }
    let mut code64 = Vec::new();
    // lea rbx, [rip + disp] (7 B -> next rip = pc64 + 7)
    let disp_lea = (tab64 as i64 - (pc64 as i64 + 7)) as i32;
    code64.extend_from_slice(&[0x48, 0x8d, 0x1d]);
    code64.extend_from_slice(&disp_lea.to_le_bytes());
    code64.extend_from_slice(&[0x83, 0xe1, 0x03]); // and ecx, 3
    code64.extend_from_slice(&[0x48, 0x8b, 0x04, 0xcb]); // mov rax, [rbx + rcx*8]
    code64.extend_from_slice(&[0xff, 0xe0]); // jmp rax

    let read64 = |addr: u64, dst: &mut [u8]| -> bool {
        if addr == tab64 && dst.len() == tab64_bytes.len() {
            dst.copy_from_slice(&tab64_bytes);
            true
        } else {
            false
        }
    };
    let ro64 = [AddrRange::new(tab64, tab64 + 0x100)];
    let hints64 = PolicyHints {
        readonly_ranges: &ro64,
        ..PolicyHints::EMPTY
    };
    let opts64 = Options {
        policy: Policy::Proven,
        indirect_ic: true,
        inline_l1_indirect: true,
        fuel_poll: false,
        ..Options::default()
    };
    let ctx64 = CompileCtx {
        target_flags: &|_| crate::ir::FlagSet::ALL,
        fetch_span: None,
        read_ro: Some(&read64),
        is_compiled: None,
    };
    let c64 = translate_probed_with(
        &mut scratch,
        &code64,
        pc64,
        &opts64,
        &|_| false,
        &hints64,
        &ctx64,
        &mut |_| {},
    )
    .unwrap();
    assert_jt_tail(&c64, &targets64);
    // Because `mov rax, [rbx + rcx*8]` writes architectural `RAX`, the load stays live!
    let hot64 = words(&c64.code[..c64.hot()]);
    assert!(
        hot64
            .iter()
            .any(|&w| (w & 0xffc0_0000) == 0xf940_0000 || (w & 0xffe0_0c00) == 0xf860_0800),
        "architectural RAX load must remain live when jmp rax follows mov rax, [tab+idx*8]"
    );

    // 3. Mode::X64 PIC rel32 (`lea rbx, [rip+tab]; and ecx, 3; movsxd rax, [rbx+rcx*4]; add rax, rbx; jmp rax`)
    let mut rel32_bytes = [0u8; 16];
    for (i, &t) in targets64.iter().enumerate() {
        let rel = (t as i64 - tab64 as i64) as i32;
        rel32_bytes[i * 4..i * 4 + 4].copy_from_slice(&rel.to_le_bytes());
    }
    let mut code_rel = Vec::new();
    code_rel.extend_from_slice(&[0x48, 0x8d, 0x1d]);
    code_rel.extend_from_slice(&disp_lea.to_le_bytes());
    code_rel.extend_from_slice(&[0x83, 0xe1, 0x03]); // and ecx, 3
    code_rel.extend_from_slice(&[0x48, 0x63, 0x04, 0x8b]); // movsxd rax, dword ptr [rbx + rcx*4]
    code_rel.extend_from_slice(&[0x48, 0x01, 0xd8]); // add rax, rbx
    code_rel.extend_from_slice(&[0xff, 0xe0]); // jmp rax

    let read_rel = |addr: u64, dst: &mut [u8]| -> bool {
        if addr == tab64 && dst.len() == rel32_bytes.len() {
            dst.copy_from_slice(&rel32_bytes);
            true
        } else {
            false
        }
    };
    let ctx_rel = CompileCtx {
        target_flags: &|_| crate::ir::FlagSet::ALL,
        fetch_span: None,
        read_ro: Some(&read_rel),
        is_compiled: None,
    };
    let c_rel = translate_probed_with(
        &mut scratch,
        &code_rel,
        pc64,
        &opts64,
        &|_| false,
        &hints64,
        &ctx_rel,
        &mut |_| {},
    )
    .unwrap();
    assert_jt_tail(&c_rel, &targets64);

    // 4. Non-canonical x64 entry must reject jump-table lowering and fall back cleanly to IC.
    let mut bad_bytes = tab64_bytes;
    bad_bytes[8..16].copy_from_slice(&0x0001_0000_0000_0000u64.to_le_bytes());
    let read_bad = |addr: u64, dst: &mut [u8]| -> bool {
        if addr == tab64 && dst.len() == bad_bytes.len() {
            dst.copy_from_slice(&bad_bytes);
            true
        } else {
            false
        }
    };
    let ctx_bad = CompileCtx {
        target_flags: &|_| crate::ir::FlagSet::ALL,
        fetch_span: None,
        read_ro: Some(&read_bad),
        is_compiled: None,
    };
    let c_bad = translate_probed_with(
        &mut scratch,
        &code64,
        pc64,
        &opts64,
        &|_| false,
        &hints64,
        &ctx_bad,
        &mut |_| {},
    )
    .unwrap();
    assert!(!c_bad.has_jump_table);
    assert!(!c_bad.ic_sites.is_empty());
}

#[test]
fn wave6_counted_chunk_countdown_with_live_exit_flags() {
    let Some(_) = super::a64::tests::llvm_mc() else {
        return;
    };
    let opts = Options {
        fuel_poll: false,
        in_region_loops: true,
        checked_loop: true,
        policy: crate::policy::Policy::Proven,
        ..Options::default()
    };
    let dis = |bytes: &[u8]| -> (String, usize) {
        let c = crate::translate(bytes, PC, &opts).unwrap();
        let words: Vec<u32> = c.code[..c.hot()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        (
            super::a64::tests::disassemble(&words)
                .unwrap_or_default()
                .join("\n"),
            c.code.len(),
        )
    };
    // 1. Split countdown loop (`add rax, rcx; test cl, 1; jz 2f; add rax, 0; 2: dec ecx; jnz 1b; ret`):
    //    `exit_bi` (`ret`) reads `dec ecx` flags + constant-0 `CF` from `test cl, 1`:
    //    must lower as a 4-insn `CountedChunk` loop (zero `cbnz` `LoopDec`, zero hot `mov x0, x..`).
    let split: &[u8] = &[
        0x48, 0x01, 0xc8, 0xf6, 0xc1, 0x01, 0x74, 0x04, 0x48, 0x83, 0xc0, 0x00, 0xff, 0xc9, 0x75,
        0xf0, 0xc3,
    ];
    let (asm_split, total_split) = dis(split);
    assert!(
        !asm_split.contains("cbnz w")
            && asm_split.contains("sub w0, w0, #1")
            && asm_split.contains("b.ne #-12"),
        "split countdown must use 4-insn CountedChunk:\n{asm_split}"
    );
    assert!(
        !asm_split.contains("eor w16, w9, w17") && !asm_split.contains("sub w11, w0, wzr"),
        "Const(0) limit must elide redundant zero subtracts/eors:\n{asm_split}"
    );
    assert!(
        total_split <= 140,
        "split countdown must stay compact (got {total_split} bytes):\n{asm_split}"
    );

    // 2. `sub rcx, 16; jne loop; ret` (`FlagOp::Sub` overwrites all 6 flags -> `AF=0, CF=0`).
    #[rustfmt::skip]
    let sub16: &[u8] = &[
        0x48, 0x83, 0xe9, 0x10, // sub rcx, 16
        0x75, 0xfa,             // jne -6
        0xc3,                   // ret
    ];
    let (asm_sub16, _) = dis(sub16);
    assert!(
        !asm_sub16.contains("cbnz w") && asm_sub16.contains("sub x0, x0, #16"),
        "sub rcx, 16; jne; ret must use CountedChunk:\n{asm_sub16}"
    );

    // 3. `add ecx, -1; jne loop; ret` (`FlagOp::Add` with step=-1 -> `CF=1, AF=0x10`).
    #[rustfmt::skip]
    let add_m1: &[u8] = &[
        0x83, 0xc1, 0xff, // add ecx, -1
        0x75, 0xfb,       // jne -5
        0xc3,             // ret
    ];
    let (asm_add_m1, _) = dis(add_m1);
    assert!(
        !asm_add_m1.contains("cbnz w") && asm_add_m1.contains("#16"),
        "add ecx, -1; jne; ret must use CountedChunk with AF=0x10:\n{asm_add_m1}"
    );
}

#[test]
fn no_ras_push_lowers_calls_without_ras_or_glue_call() {
    use crate::state;
    let ldr_x28 = |off: usize| 0xf940_0000u32 | (28 << 5) | (((off / 8) as u32) << 10);
    let w_ras_push = ldr_x28(state::GLUE_RAS_PUSH as usize);
    let w_call = ldr_x28(state::GLUE_CALL as usize);
    let has_ras_or_call_glue = |code: &[u8]| {
        code.as_chunks::<4>().0.iter().any(|&b| {
            let w = u32::from_le_bytes(b) & !0x1f;
            w == w_ras_push || w == w_call
        })
    };
    let has_ras_sp_store = |code: &[u8]| {
        // `stp x9, x30, [x23], #16` (post-index StpX on RAS_SP_REG = x23).
        code.as_chunks::<4>()
            .0
            .iter()
            .any(|&b| (u32::from_le_bytes(b) & 0xffc0_03e0) == 0xa880_02e0)
    };
    for mode in [crate::Mode::X64, crate::Mode::X86] {
        let opts = crate::Options {
            mode,
            no_ras_push: true,
            inline_ras: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            ..crate::Options::default()
        };
        // Direct call (`call +0x100`)
        let direct = crate::translate(&[0xe8, 0x00, 0x01, 0x00, 0x00], 0x1000, &opts).unwrap();
        assert!(!has_ras_or_call_glue(&direct.code), "{mode:?} CallDirect");
        assert!(!has_ras_sp_store(&direct.code), "{mode:?} CallDirect RAS");
        assert_eq!(
            direct.exits.len(),
            1,
            "{mode:?} CallDirect should emit 1 direct exit (no cont_stub)"
        );
        assert_eq!(direct.exits[0].target, 0x1105);
        // Indirect call (`call rax` / `call eax`)
        let indirect = crate::translate(&[0xff, 0xd0], 0x2000, &opts).unwrap();
        assert!(
            !has_ras_or_call_glue(&indirect.code),
            "{mode:?} CallIndirect"
        );
        assert!(
            !has_ras_sp_store(&indirect.code),
            "{mode:?} CallIndirect RAS"
        );
        assert!(
            indirect.exits.is_empty(),
            "{mode:?} CallIndirect with no_ras_push emits no cont_stub"
        );
    }
}

#[test]
fn x86_wrap_guard_ends_folds_negative_dominated_and_anchors_safely() {
    let opts = crate::Options {
        mode: crate::Mode::X86,
        policy: crate::policy::Policy::Proven,
        relax_stack_tso: true,
        in_region_loops: true,
        wrap_guard: false,
        wrap_guard_ends: true,
        ..crate::Options::default()
    };
    let opts_off = crate::Options {
        wrap_guard_ends: false,
        ..opts
    };

    // 1. Negative offsets `[ebp - 4]`, `[ebp - 0x10]`, `[ebp - 0x100]` fold directly
    // into `[x29, #-k]` with ZERO `sub w` ALU, and immediately prove `EBP` safe so
    // subsequent `[ebp + 8]` folds too! (`ebp` home = `x29`.)
    #[rustfmt::skip]
    let neg_then_pos = [
        0x8b, 0x45, 0xf0,                   // mov eax, [ebp - 0x10]
        0x03, 0x45, 0xfc,                   // add eax, [ebp - 4]
        0x89, 0x85, 0x00, 0xff, 0xff, 0xff, // mov [ebp - 0x100], eax
        0x03, 0x45, 0x08,                   // add eax, [ebp + 8]
    ];
    let c_on = translate(&neg_then_pos, 0x1000, &opts).unwrap();
    let c_off = translate(&neg_then_pos, 0x1000, &opts_off).unwrap();
    let acc_on = guest_accesses(&c_on);
    for want in [(29, -0x10), (29, -4), (29, -0x100), (29, 8)] {
        assert!(
            acc_on.iter().any(|&(r, o, _)| (r, o) == want),
            "expected folded {want:?}, got {acc_on:?}"
        );
    }
    assert!(
        !add_imms(&c_on)
            .iter()
            .any(|&(w, i)| w && matches!(i, 0x10 | 4 | 0x100 | 8)),
        "wrap_guard_ends must emit 0 W add/sub wrap ALU: {:?}",
        add_imms(&c_on)
    );
    assert!(
        guest_accesses(&c_off).iter().all(|&(_, o, _)| o == 0),
        "control without wrap_guard_ends must keep 32-bit wrap: {:?}",
        guest_accesses(&c_off)
    );

    // 2. Straddling negative 4-byte `[ebp - 2]` (`d + bytes = +2 > 0`) MUST NOT fold on
    // first access (could touch `4 GiB` if `ebp == 0xFFFF_FFFF`).
    let straddle = [0x8b, 0x45, 0xfe]; // mov eax, [ebp - 2]
    let c_straddle = translate(&straddle, 0x1000, &opts).unwrap();
    assert!(
        guest_accesses(&c_straddle).iter().all(|&(_, o, _)| o == 0),
        "straddling negative [ebp - 2] must NOT fold before base is proven safe: {:?}",
        guest_accesses(&c_straddle)
    );

    // 3. Unproven positive `[esi + 0x10]` keeps `add w` on access #1, then `[esi + 0x14]`
    // folds into `[x25, #0x14]`; bare `[esi]` followed by `[esi + 0x14]` also folds! (`esi` = x25.)
    #[rustfmt::skip]
    let pos_pair = [
        0x8b, 0x46, 0x10, // mov eax, [esi + 0x10]
        0x03, 0x46, 0x14, // add eax, [esi + 0x14]
    ];
    let c_pos = translate(&pos_pair, 0x1000, &opts).unwrap();
    let acc_pos = guest_accesses(&c_pos);
    assert!(
        !acc_pos.iter().any(|&(_, o, _)| o == 0x10)
            && acc_pos.iter().any(|&(r, o, _)| (r, o) == (25, 0x14)),
        "access #1 must wrap [esi+0x10], access #2 must fold [esi+0x14]: {acc_pos:?}"
    );
    #[rustfmt::skip]
    let bare_then_pos = [
        0x8b, 0x06,       // mov eax, [esi]
        0x03, 0x46, 0x14, // add eax, [esi + 0x14]
    ];
    let c_bare = translate(&bare_then_pos, 0x1000, &opts).unwrap();
    assert!(
        guest_accesses(&c_bare)
            .iter()
            .any(|&(r, o, _)| (r, o) == (25, 0x14)),
        "bare [esi] must prove ESI safe for [esi + 0x14]: {:?}",
        guest_accesses(&c_bare)
    );

    // 4. Branch-arm non-leak: `[esi + 0x10]` in taken arm must NOT fold `[esi + 0x14]`
    // in the skipped/merged block!
    #[rustfmt::skip]
    let diamond = [
        0x85, 0xd2,       // test edx, edx
        0x74, 0x03,       // jz +3
        0x8b, 0x46, 0x10, // mov eax, [esi + 0x10]
        0x8b, 0x4e, 0x14, // mov ecx, [esi + 0x14]
    ];
    let c_dia = translate(&diamond, 0x1000, &opts).unwrap();
    assert!(
        !guest_accesses(&c_dia).iter().any(|&(_, o, _)| o == 0x14),
        "arm-only access must NOT leak proven_safe_32 to merge block: {:?}",
        guest_accesses(&c_dia)
    );

    // 5. Same-block `anchor_addresses`: `[ebp - 0x200]`, `[ebp - 0x204]`, `[ebp - 0x208]`
    // emit only 1 `sub w` anchor and fold `-4`, `-8` onto it.
    #[rustfmt::skip]
    let anchored = [
        0x8b, 0x85, 0x00, 0xfe, 0xff, 0xff, // mov eax, [ebp - 0x200]
        0x03, 0x85, 0xfc, 0xfd, 0xff, 0xff, // add eax, [ebp - 0x204]
        0x03, 0x85, 0xf8, 0xfd, 0xff, 0xff, // add eax, [ebp - 0x208]
    ];
    let c_anch = translate(&anchored, 0x1000, &opts).unwrap();
    let acc_anch = guest_accesses(&c_anch);
    assert!(
        acc_anch.iter().any(|&(_, o, _)| o == -4) && acc_anch.iter().any(|&(_, o, _)| o == -8),
        "expected anchor deltas -4 and -8: {acc_anch:?}"
    );
    let w_adds: Vec<_> = add_imms(&c_anch).into_iter().filter(|&(w, _)| w).collect();
    assert_eq!(
        w_adds.len(),
        1,
        "expected exactly 1 W anchor arithmetic instruction, got {w_adds:?}"
    );

    // 6. In-region 32-bit loop with `[ebp - 0x10]`, `[esi + 0x10]`, `[esi + 0x14]`:
    // `[ebp - 0x10]` folds directly, `[esi + 0x10]` hoists into the preheader, and
    // `[esi + 0x14]` folds directly via `proven_safe_32` -> strictly fewer hot bytes
    // than `!wrap_guard_ends`.
    //   loop:
    //     add eax, [ebp - 0x10]
    //     add eax, [esi + 0x10]
    //     add eax, [esi + 0x14]
    //     dec ecx
    //     jnz loop
    #[rustfmt::skip]
    let mono_loop = [
        0x03, 0x45, 0xf0, // add eax, [ebp - 0x10]
        0x03, 0x46, 0x10, // add eax, [esi + 0x10]
        0x03, 0x46, 0x14, // add eax, [esi + 0x14]
        0x49,             // dec ecx
        0x75, 0xf4,       // jnz -12
    ];
    let c_loop_on = translate(&mono_loop, 0x1000, &opts).unwrap();
    let c_loop_off = translate(&mono_loop, 0x1000, &opts_off).unwrap();
    let acc_loop = guest_accesses(&c_loop_on);
    assert!(
        acc_loop.iter().any(|&(r, o, _)| (r, o) == (29, -0x10))
            && acc_loop.iter().any(|&(r, o, _)| (r, o) == (25, 0x14)),
        "expected folded [ebp-0x10] and [esi+0x14] in loop: {acc_loop:?}"
    );
    assert!(
        c_loop_on.hot_len < c_loop_off.hot_len,
        "wrap_guard_ends loop should shrink hot code ({} vs {})",
        c_loop_on.hot_len,
        c_loop_off.hot_len
    );
}

#[test]
fn cold_els_call_sinks_gc_safepoint_out_of_hot_path() {
    // 32-bit JIT GC safepoint pattern (`test [mem], 1; je +7; mov eax, eax; call gc_safepoint; ...`):
    // `els` (`mov eax, eax; call`) must sink into the cold `traps` slab so the hot
    // stream contains ZERO `bl` calls and falls straight through to the continuation.
    #[rustfmt::skip]
    let safepoint: &[u8] = &[
        0xb8, 0x70, 0x00, 0x99, 0x7a,             // mov eax, 0x7a990070
        0xf7, 0x00, 0x01, 0x00, 0x00, 0x00,       // test dword [eax], 1
        0x74, 0x07,                               // je +7 (hot fallthrough)
        0x8b, 0xc0,                               // mov eax, eax
        0xe8, 0xec, 0x1a, 0x93, 0x06,             // call gc_safepoint
        0x83, 0x7d, 0x08, 0x00,                   // cmp dword [ebp+8], 0
        0x0f, 0x84, 0x40, 0x08, 0x00, 0x00,       // je +0x840
        0x8b, 0x45, 0x08,                         // mov eax, [ebp+8]
        0x8b, 0xc8,                               // mov ecx, eax
        0x83, 0xc1, 0x08,                         // add ecx, 8
        0x8b, 0x49, 0x38,                         // mov ecx, [ecx+0x38]
        0xc3,                                     // ret
    ];
    let opts = Options {
        mode: crate::Mode::X86,
        policy: crate::policy::Policy::Proven,
        wrap_guard_ends: true,
        tso_forward: true,
        in_region_loops: true,
        fuel_poll: false,
        indirect_ic: true,
        ..Options::default()
    };
    let c = translate(safepoint, 0x272a_0cc8, &opts).unwrap();
    let hot = c.hot();
    let hot_words: Vec<u32> = c.code[..hot]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let hot_bl = hot_words
        .iter()
        .filter(|&&w| (w & 0xfc00_0000) == 0x9400_0000)
        .count();
    assert_eq!(
        hot_bl, 0,
        "cold GC safepoint `call` must be sunk out of hot code (hot={hot} B)"
    );
    // Also verify `cmp [ebp+8], 0; je; mov eax, [ebp+8]` forwards [ebp+8] under Proven:
    // only 3 TSO loads total (`[0x7a990070]`, `[ebp+8]`, `[ecx+0x38]`, plus `ret`'s `[esp]`).
    let hot_tso_ld = hot_words
        .iter()
        .filter(|&&w| (w & 0x3fe0_0c00) == 0x1940_0000) // ldapur*
        .count();
    assert!(
        hot_tso_ld <= 4,
        "expected forwarded [ebp+8] load (<= 4 hot ldapur), got {hot_tso_ld}"
    );
}

#[test]
fn mono_gc_safepoint_plus_three_bounds_checks_loop_compiles_as_loop_with_cold_calls_sunk() {
    // 17-insn 32-bit Mono-style loop: 1 GC safepoint + 3 array bounds checks
    // (4 cold skipped-`call` arms -> 9 total CFG blocks = 5 regular + 4 cold).
    // Must discover the back-edge (`is_loop == true`) and sink all 4 cold calls.
    #[rustfmt::skip]
    let mono_loop: &[u8] = &[
        // 0x00: GC safepoint
        0xf7, 0x05, 0x70, 0x00, 0x99, 0x7a, 0x01, 0x00, 0x00, 0x00, // test dword [0x7a990070], 1 (10)
        0x74, 0x05,                                                 // je +5 -> 0x11 (2)
        0xe8, 0x00, 0x10, 0x00, 0x00,                               // call gc_safepoint (5)
        // 0x11: bounds check 1
        0x3b, 0x4b, 0x04,                                           // cmp ecx, [ebx+4] (3)
        0x72, 0x07,                                                 // jb +7 -> 0x1d (2)
        0x6a, 0x00,                                                 // push 0 (2)
        0xe8, 0x10, 0x10, 0x00, 0x00,                               // call throw_oob1 (5)
        // 0x1d: bounds check 2
        0x3b, 0x4a, 0x04,                                           // cmp ecx, [edx+4] (3)
        0x72, 0x05,                                                 // jb +5 -> 0x27 (2)
        0xe8, 0x20, 0x10, 0x00, 0x00,                               // call throw_oob2 (5)
        // 0x27: bounds check 3
        0x3b, 0x4e, 0x04,                                           // cmp ecx, [esi+4] (3)
        0x72, 0x05,                                                 // jb +5 -> 0x31 (2)
        0xe8, 0x30, 0x10, 0x00, 0x00,                               // call throw_oob3 (5)
        // 0x31: loop body + back-edge to 0x00
        0x03, 0x44, 0x8b, 0x08,                                     // add eax, [ebx+ecx*4+8] (4)
        0x41,                                                       // inc ecx (1)
        0x39, 0xf9,                                                 // cmp ecx, edi (2)
        0x7c, 0xc6,                                                 // jl -58 -> 0x00 (2) [0x3a - 0x3a = 0x00]
        // 0x3a: post-loop ret
        0xc3,                                                       // ret (1)
    ];
    let opts = Options {
        mode: crate::Mode::X86,
        policy: crate::policy::Policy::Proven,
        wrap_guard_ends: true,
        tso_forward: true,
        in_region_loops: true,
        fuel_poll: false,
        ..Options::default()
    };
    let check_loop = |code: &[u8], pc: u64, label: &str| {
        let mut f = crate::frontend::build_cfg(
            code,
            pc,
            64,
            crate::frontend::Cfg {
                x86: true,
                fuel_poll: false,
                ..Default::default()
            },
        )
        .unwrap();
        crate::opt::run_cfg(
            &mut f,
            &mut Default::default(),
            crate::opt::Cfg {
                tso_forward: true,
                wrap_guard_ends: true,
                ..Default::default()
            },
        );
        crate::policy::apply(&mut f, crate::policy::Policy::Proven);
        let copts = super::CompileOpts {
            in_region_loops: true,
            fuel_poll: false,
            wrap_guard_ends: true,
            ..Default::default()
        };
        let low = super::lower::lower(
            &f,
            &opts.features,
            copts,
            &mut |_| {},
            &mut Default::default(),
        )
        .unwrap();
        assert!(low.is_loop, "{label} must compile as an in-region loop");
        let c = translate(code, pc, &opts).unwrap();
        let hot = c.hot();
        assert!(
            c.exits
                .iter()
                .all(|e| e.offset as usize >= hot || e.target != pc),
            "{label} hot back-edge must be in-region (not an external hot exit)"
        );
        let hot_bl = c.code[..hot]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .filter(|&w| (w & 0xfc00_0000) == 0x9400_0000)
            .count();
        assert_eq!(
            hot_bl, 0,
            "{label}: all cold calls must be sunk out of hot code (hot={hot} B)"
        );
    };
    check_loop(mono_loop, 0x2000_0000, "Mono 1 safepoint + 3 bounds checks");

    // 5 cold-exit arms (exceeding `MAX_COLD_EXIT_ARMS = 4`): must still never
    // fall through into a cold-exit `call` over the hot continuation and must
    // still discover the in-region loop back-edge!
    #[rustfmt::skip]
    let mono_loop_5: &[u8] = &[
        // 0x00: check 1
        0x85, 0xc0, 0x74, 0x05, 0xe8, 0x00, 0x10, 0x00, 0x00,       // test eax, eax; je +5; call (9)
        // 0x09: check 2
        0x3b, 0x4b, 0x04, 0x72, 0x05, 0xe8, 0x10, 0x10, 0x00, 0x00, // cmp ecx,[ebx+4]; jb +5; call (10)
        // 0x13: check 3
        0x3b, 0x4a, 0x04, 0x72, 0x05, 0xe8, 0x20, 0x10, 0x00, 0x00, // cmp ecx,[edx+4]; jb +5; call (10)
        // 0x1d: check 4
        0x3b, 0x4e, 0x04, 0x72, 0x05, 0xe8, 0x30, 0x10, 0x00, 0x00, // cmp ecx,[esi+4]; jb +5; call (10)
        // 0x27: check 5
        0x3b, 0x4d, 0x04, 0x72, 0x05, 0xe8, 0x40, 0x10, 0x00, 0x00, // cmp ecx,[ebp+4]; jb +5; call (10)
        // 0x31: body + back-edge to 0x00
        0x41,                                                       // inc ecx (1)
        0x39, 0xf9,                                                 // cmp ecx, edi (2)
        0x7c, 0xca,                                                 // jl -54 -> 0x00 (2) [0x36 - 0x36 = 0]
        0xc3,                                                       // ret
    ];
    check_loop(
        mono_loop_5,
        0x2000_1000,
        "Mono 5-check loop (> MAX_COLD_EXIT_ARMS)",
    );

    // Merge target (`preds[then] > 1` / split trampoline): a branch skipping over
    // a cold `call` into a shared join target must still sink the cold `call`.
    #[rustfmt::skip]
    let shared_join: &[u8] = &[
        0x85, 0xc0,                               // test eax, eax (2)
        0x74, 0x0b,                               // je .join (+11 -> 0x0f) (2)
        0x3b, 0x4b, 0x04,                         // cmp ecx, [ebx+4] (3)
        0x72, 0x05,                               // jb .join (+5 -> 0x0f) (2)
        0xe8, 0x00, 0x10, 0x00, 0x00,             // call throw_oob (5)
        // 0x0f (.join):
        0x01, 0xc8,                               // add eax, ecx (2)
        0xc3,                                     // ret (1)
    ];
    let cs = translate(shared_join, 0x2000_2000, &opts).unwrap();
    let hots = cs.hot();
    let hots_bl = cs.code[..hots]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .filter(|&w| (w & 0xfc00_0000) == 0x9400_0000)
        .count();
    assert_eq!(
        hots_bl, 0,
        "cold call before shared join target must be sunk out of hot code"
    );
}

/// Regression for Skyrim SE startup crash `Internal("unbalanced trap stub")`:
/// a sunk cold `CallDirect` or `Trap` arm (`lower_cold_els_exit`, outer
/// `TrapBegin..TrapEnd`) containing a `TsoChecked` load/store (e.g. unwindless
/// code or unaligned access, inner `TrapBegin..TrapEnd` + `FaultBegin..FaultEnd`)
/// must compile cleanly on both `Mode::X64` and `Mode::X86`.
#[test]
fn sunk_cold_arm_with_nested_tso_checked_traps_and_faults_compiles() {
    use crate::policy::{AddrRange, Policy, PolicyHints};
    use crate::{Mode, Scratch, translate_with_scratch};

    // 64-bit: `test eax, eax; jnz +12 (hot); mov rcx, [rbx]; mov [rdx], rcx; call +0x100; hot: add eax, 1; ret`
    #[rustfmt::skip]
    let x64_call: &[u8] = &[
        0x85, 0xc0,                         // test eax, eax
        0x75, 0x0b,                         // jnz +11 -> hot (offset 15)
        0x48, 0x8b, 0x0b,                   // mov rcx, [rbx]   (TsoChecked -> nested TrapBegin..TrapEnd + Fault)
        0x48, 0x89, 0x0a,                   // mov [rdx], rcx   (TsoChecked -> nested TrapBegin..TrapEnd + Fault)
        0xe8, 0x00, 0x01, 0x00, 0x00,       // call +0x100      (cold CallDirect exit -> sunk!)
        0x83, 0xc0, 0x01,                   // add eax, 1
        0xc3,                               // ret
    ];
    // 64-bit cold `int3` trap arm with TsoChecked load/store:
    #[rustfmt::skip]
    let x64_trap: &[u8] = &[
        0x85, 0xc0,                         // test eax, eax
        0x75, 0x07,                         // jnz +7 -> hot (offset 11)
        0x48, 0x8b, 0x0b,                   // mov rcx, [rbx]
        0x48, 0x89, 0x0a,                   // mov [rdx], rcx
        0xcc,                               // int3             (cold Trap exit -> sunk!)
        0x83, 0xc0, 0x01,                   // add eax, 1
        0xc3,                               // ret
    ];
    // 32-bit equivalents:
    #[rustfmt::skip]
    let x86_call: &[u8] = &[
        0x85, 0xc0,                         // test eax, eax
        0x75, 0x09,                         // jnz +9 -> hot (offset 13)
        0x8b, 0x0b,                         // mov ecx, [ebx]
        0x89, 0x0a,                         // mov [edx], ecx
        0xe8, 0x00, 0x01, 0x00, 0x00,       // call +0x100
        0x83, 0xc0, 0x01,                   // add eax, 1
        0xc3,                               // ret
    ];
    #[rustfmt::skip]
    let x86_trap: &[u8] = &[
        0x85, 0xc0,                         // test eax, eax
        0x75, 0x05,                         // jnz +5 -> hot (offset 9)
        0x8b, 0x0b,                         // mov ecx, [ebx]
        0x89, 0x0a,                         // mov [edx], ecx
        0xcc,                               // int3
        0x83, 0xc0, 0x01,                   // add eax, 1
        0xc3,                               // ret
    ];

    let pc = 0x1_8000_65e1u64;
    let nu = [AddrRange::new(pc, pc + 0x100)];
    let hints = PolicyHints {
        no_unwind_ranges: &nu,
        ..PolicyHints::EMPTY
    };
    let mut scratch = Scratch::new();
    for (name, mode, code) in [
        ("x64_call", Mode::X64, x64_call),
        ("x64_trap", Mode::X64, x64_trap),
        ("x86_call", Mode::X86, x86_call),
        ("x86_trap", Mode::X86, x86_trap),
    ] {
        for policy in [Policy::Strict, Policy::Proven] {
            for lse2 in [false, true] {
                let opts = Options {
                    mode,
                    policy,
                    features: crate::Features {
                        lse2,
                        ..crate::Features::MODERN
                    },
                    indirect_ic: true,
                    inline_ras: mode == Mode::X64,
                    inline_ras_push: true,
                    ..Options::default()
                };
                let c = translate_with_scratch(&mut scratch, code, pc, &opts, &|_| false, &hints)
                    .unwrap_or_else(|e| {
                        panic!("{name} policy={policy:?} lse2={lse2} failed: {e:?}")
                    });
                assert!(
                    c.hot() < c.code.len(),
                    "{name}: expected hot/cold split with sunk cold arm"
                );
                // Every fault point (both fast path and out-of-line `TsoChecked`
                // slow path, including nested slow paths inside the sunk cold
                // arm) must resolve via `c.pcs` to its exact guest PC (`load`,
                // `store`, `call` push, or `ret` pop).
                let load_pc = pc + 4;
                let store_pc = if mode == Mode::X64 { pc + 7 } else { pc + 6 };
                let call_pc = match name {
                    "x64_call" => Some(pc + 10),
                    "x86_call" => Some(pc + 8),
                    _ => None,
                };
                let ret_pc = pc + code.len() as u64 - 1;
                let mut load_hits = 0usize;
                let mut store_hits = 0usize;
                let mut call_hits = 0usize;
                let mut ret_hits = 0usize;
                for &(at, _) in &c.faults {
                    let i = c.pcs.partition_point(|&(o, _)| o <= at);
                    let got = c
                        .pcs
                        .get(i.checked_sub(1).expect("fault before first pc"))
                        .unwrap()
                        .1;
                    if got == load_pc {
                        load_hits += 1;
                    } else if got == store_pc {
                        store_hits += 1;
                    } else if Some(got) == call_pc {
                        call_hits += 1;
                    } else if got == ret_pc {
                        ret_hits += 1;
                    } else {
                        panic!(
                            "{name} policy={policy:?} lse2={lse2}: fault at {at:#x} mapped to {got:#x}, expected one of load={load_pc:#x}, store={store_pc:#x}, call={call_pc:#x?}, ret={ret_pc:#x}\npcs={:#x?}\nfaults={:#x?}",
                            c.pcs, c.faults
                        );
                    }
                }
                assert!(
                    load_hits >= 2,
                    "{name} policy={policy:?} lse2={lse2}: expected fast+slow load fault mappings"
                );
                assert!(
                    store_hits >= 2,
                    "{name} policy={policy:?} lse2={lse2}: expected fast+slow store fault mappings"
                );
                if call_pc.is_some() {
                    assert!(
                        call_hits >= 1,
                        "{name} policy={policy:?} lse2={lse2}: expected call fault mapping"
                    );
                }
                if mode == Mode::X64 {
                    assert!(
                        ret_hits >= 1,
                        "{name} policy={policy:?} lse2={lse2}: expected ret fault mapping"
                    );
                }
            }
        }
    }
}

#[test]
fn grouped_v128_store_fast_and_slow_faults_map_to_exact_guest_pcs() {
    use crate::policy::{Policy, PolicyHints};
    use crate::{Features, Mode, Options, Scratch, translate_with_scratch};

    #[rustfmt::skip]
    let code: &[u8] = &[
        0x0f, 0x11, 0x00,       // +0: movups [rax], xmm0
        0x0f, 0x11, 0x40, 0x10, // +3: movups [rax+16], xmm0
        0xc3,                   // +7: ret
    ];
    let pc = 0x1000_0000u64;
    let opts = Options {
        mode: Mode::X64,
        policy: Policy::Strict,
        features: Features::MODERN,
        ..Options::default()
    };
    let mut scratch = Scratch::new();
    let c = translate_with_scratch(
        &mut scratch,
        code,
        pc,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let hot = c.hot() as u32;
    let mut fast_pc0 = 0usize;
    let mut slow_pc0 = 0usize;
    let mut fast_pc3 = 0usize;
    let mut slow_pc3 = 0usize;
    let mut ret_hits = 0usize;
    for &(at, _) in &c.faults {
        let i = c.pcs.partition_point(|&(o, _)| o <= at);
        let got = c
            .pcs
            .get(i.checked_sub(1).expect("fault before first pc"))
            .unwrap()
            .1;
        let is_fast = at < hot;
        match got {
            p if p == pc => {
                if is_fast {
                    fast_pc0 += 1;
                } else {
                    slow_pc0 += 1;
                }
            }
            p if p == pc + 3 => {
                if is_fast {
                    fast_pc3 += 1;
                } else {
                    slow_pc3 += 1;
                }
            }
            p if p == pc + 7 => ret_hits += 1,
            other => panic!(
                "unexpected guest PC {other:#x} for fault at {at:#x} (hot={hot:#x})\npcs={:#x?}\nfaults={:#x?}",
                c.pcs, c.faults
            ),
        }
    }
    assert_eq!(
        fast_pc0, 2,
        "movups [rax] fast path must have 2 stlur faults at pc+0\npcs={:#x?}\nfaults={:#x?}",
        c.pcs, c.faults
    );
    assert_eq!(
        slow_pc0, 1,
        "movups [rax] slow path must have 1 stq fault at pc+0\npcs={:#x?}\nfaults={:#x?}",
        c.pcs, c.faults
    );
    assert_eq!(
        fast_pc3, 2,
        "movups [rax+16] fast path must have 2 stlur faults at pc+3 (never pc+0)\npcs={:#x?}\nfaults={:#x?}",
        c.pcs, c.faults
    );
    assert_eq!(
        slow_pc3, 1,
        "movups [rax+16] slow path must have 1 stq fault at pc+3\npcs={:#x?}\nfaults={:#x?}",
        c.pcs, c.faults
    );
    assert!(ret_hits >= 1, "expected ret fault at pc+7");
}

/// Win #3:
/// 1. Chained `Mode::X86` `push`/`pop` coalesces consecutive constant `ESP` updates
///    into one hot `sub`/`add w19` while keeping cold fault stubs exact.
/// 2. Redundant `movaps` alignment checks elide even in x87 regions (`x87_top = Some(0)`).
/// 3. Preheader loop alignment check folds power-of-2 `coeff` (`[esi + 2*edx]`) with a shift,
///    no `mul`.
#[test]
fn x86_coalesced_push_pop_align_elision_and_pow2_preheader_shift() {
    use super::Compiled;
    use crate::policy::{Policy, PolicyHints};
    use crate::{Features, Mode, Options, Scratch, translate_with_scratch};

    let mut sc = Scratch::new();
    let opts = Options {
        mode: Mode::X86,
        policy: Policy::Proven,
        relax_stack_tso: true,
        relax_vector_tso: true,
        wrap_guard: true,
        fuel_poll: false,
        in_region_loops: true,
        x87_top: Some(0),
        x87_fp_armed: true,
        features: Features::BASELINE,
        ..Options::default()
    };

    let hot_dis = |c: &Compiled| -> Vec<String> {
        let words: Vec<u32> = c.code[..c.hot()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&ch| u32::from_le_bytes(ch))
            .collect();
        disassemble(&words).unwrap()
    };

    // 1. 4 chained pushes -> 1 hot `sub w.., w19, #16` (0 chained `sub #4`), 4 folded `stur`.
    #[rustfmt::skip]
    let pushes: &[u8] = &[
        0x50, // push eax
        0x51, // push ecx
        0x52, // push edx
        0x53, // push ebx
        0xc3, // ret
    ];
    let c_push = translate_with_scratch(
        &mut sc,
        pushes,
        0x1000,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let d_push = hot_dis(&c_push);
    let sub4 = d_push
        .iter()
        .filter(|l| l.contains("sub ") && l.contains("#4"))
        .count();
    assert_eq!(
        sub4,
        0,
        "chained pushes should coalesce ESP updates:\n{}",
        d_push.join("\n")
    );

    // 2. Pure-x87 region with 2 `movaps` on same base `[ecx+0x70]` and `[ecx+0x60]` -> 1 `#0xf` check.
    #[rustfmt::skip]
    let x87_movaps: &[u8] = &[
        0xd9, 0xee,                   // fldz
        0x0f, 0x28, 0x41, 0x70,       // movaps xmm0, [ecx+0x70]
        0x0f, 0x28, 0x49, 0x60,       // movaps xmm1, [ecx+0x60]
        0xdd, 0xd8,                   // fstp st(0)
    ];
    let c_al = translate_with_scratch(
        &mut sc,
        x87_movaps,
        0x2000,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let d_al = hot_dis(&c_al);
    let checks = d_al.iter().filter(|l| l.ends_with("#0xf")).count();
    assert_eq!(
        checks,
        1,
        "x87 region movaps on same base mod 16 should emit 1 check:\n{}",
        d_al.join("\n")
    );

    // 3. Loop with `movntps [esi + 2*edx - 0x30], xmm0; add edx, 0x20; dec ecx; jnz`
    //    uses shifted `add` (no `mul`) for preheader align check.
    #[rustfmt::skip]
    let pow2_loop: &[u8] = &[
        0x0f, 0x2b, 0x44, 0x56, 0xd0, // movntps [esi + 2*edx - 0x30], xmm0
        0x83, 0xc2, 0x20,             // add edx, 0x20
        0x49,                         // dec ecx
        0x75, 0xf5,                   // jnz -11
    ];
    let c_lp = translate_with_scratch(
        &mut sc,
        pow2_loop,
        0x3000,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let d_lp = hot_dis(&c_lp);
    assert!(
        !d_lp
            .iter()
            .any(|l| l.contains("mul ") || l.contains("madd ")),
        "power-of-2 preheader align check must use shift, not mul:\n{}",
        d_lp.join("\n")
    );
}

/// Win #4:
/// 1. Multi-block x87 `fcomp; fnstsw ax; test ah, 0x44; jp/jnp` diamond sinks
///    cold-only `fnstsw ax` / `GetX87Ioc` / `test ah` off the hot path (0 hot `mrs`).
/// 2. Mixed SSE-FP + x87 region under `x87_fp_armed` splits cleanly before the
///    transition (0 hot `mrs`/`msr`).
/// 3. Repeated `cmpordps xmm*, xmm0` CSEs `fcmeq(v0, v0)` to one instruction.
/// 4. Outer region hitting `max_insts` mid-loop stops cleanly at the inner loop header.
#[test]
fn win4_x87_diamond_mixed_fp_split_cmpord_cse_and_inner_loop_stop() {
    use super::Compiled;
    use crate::policy::{Policy, PolicyHints};
    use crate::{Features, Mode, Options, Scratch, translate_with_scratch};

    let mut sc = Scratch::new();
    let opts = Options {
        mode: Mode::X86,
        policy: Policy::Proven,
        relax_stack_tso: true,
        relax_vector_tso: true,
        wrap_guard: true,
        fuel_poll: false,
        in_region_loops: true,
        x87_top: Some(0),
        x87_fp_armed: true,
        features: Features::BASELINE,
        ..Options::default()
    };
    let hot_dis = |c: &Compiled| -> Vec<String> {
        let words: Vec<u32> = c.code[..c.hot()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&ch| u32::from_le_bytes(ch))
            .collect();
        disassemble(&words).unwrap()
    };

    // 1. x87 diamond: `fldz; fld st(0); fcomp [edx+0x40]; fnstsw ax; test ah, 0x44; jp skip;
    //    mov eax, [ecx+0xc]; fld st(0); fcomp [eax+0x40]; fnstsw ax; test ah, 0x44; jnp +0x40;
    //    skip: mov eax, [ecx+0xc]; add eax, 0x20; fstp st(0); ret`
    #[rustfmt::skip]
    let x87_diamond: &[u8] = &[
        0xd9, 0xee,             // fldz
        0xd9, 0xc0,             // fld st(0)
        0xd8, 0x5a, 0x40,       // fcomp dword [edx+0x40]
        0xdf, 0xe0,             // fnstsw ax
        0xf6, 0xc4, 0x44,       // test ah, 0x44
        0x7a, 0x0f,             // jp +15 (to skip)
        0x8b, 0x41, 0x0c,       // mov eax, [ecx+0xc]
        0xd9, 0xc0,             // fld st(0)
        0xd8, 0x58, 0x40,       // fcomp dword [eax+0x40]
        0xdf, 0xe0,             // fnstsw ax
        0xf6, 0xc4, 0x44,       // test ah, 0x44
        0x7b, 0x40,             // jnp +0x40 (side exit)
        // skip:
        0x8b, 0x41, 0x0c,       // mov eax, [ecx+0xc]
        0x83, 0xc0, 0x20,       // add eax, 0x20
        0xdd, 0xd8,             // fstp st(0)
        0xc3,                   // ret
    ];
    let c1 = translate_with_scratch(
        &mut sc,
        x87_diamond,
        0x1000,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let d1 = hot_dis(&c1);
    assert!(
        !d1.iter().any(|l| l.contains("mrs ") || l.contains("bfxil")),
        "x87 diamond should sink fnstsw ax / mrs FPSR off hot path:\n{}",
        d1.join("\n")
    );

    // 2. Mixed SSE FP (`divps`) + x87 (`fld dword [esp]`) splits cleanly at `fld` under `x87_fp_armed`.
    #[rustfmt::skip]
    let mixed_fp: &[u8] = &[
        0x0f, 0x5e, 0xc1,       // divps xmm0, xmm1
        0x0f, 0x29, 0x04, 0x24, // movaps [esp], xmm0
        0xd9, 0x04, 0x24,       // fld dword [esp]
        0xd8, 0xc0,             // fadd st(0), st(0)
        0xc3,                   // ret
    ];
    let c2 = translate_with_scratch(
        &mut sc,
        mixed_fp,
        0x2000,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let d2 = hot_dis(&c2);
    assert_eq!(
        c2.guest_insts,
        2,
        "expected clean split before fld:\n{}",
        d2.join("\n")
    );
    assert!(
        !d2.iter().any(|l| l.contains("mrs ") || l.contains("msr ")),
        "split SSE half must emit 0 mrs/msr:\n{}",
        d2.join("\n")
    );

    // 3. Repeated `cmpordps xmm1/2/3, xmm0` emits `fcmeq v*, v0, v0` only once.
    #[rustfmt::skip]
    let cmpord_seq: &[u8] = &[
        0x0f, 0xc2, 0xc8, 0x07, // cmpordps xmm1, xmm0
        0x0f, 0xc2, 0xd0, 0x07, // cmpordps xmm2, xmm0
        0x0f, 0xc2, 0xd8, 0x07, // cmpordps xmm3, xmm0
        0xc3,                   // ret
    ];
    let c3 = translate_with_scratch(
        &mut sc,
        cmpord_seq,
        0x3000,
        &opts,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    let d3 = hot_dis(&c3);
    let v0_self = d3
        .iter()
        .filter(|l| l.contains("fcmeq") && l.ends_with("v0.4s, v0.4s"))
        .count();
    assert_eq!(
        v0_self,
        1,
        "repeated cmpordps against xmm0 must CSE fcmeq(v0, v0):\n{}",
        d3.join("\n")
    );

    // 4. Outer setup hitting `max_insts=8` mid-loop stops cleanly at inner loop header.
    #[rustfmt::skip]
    let outer_loop: &[u8] = &[
        0x40, 0x40, 0x40, 0x40, 0x40, // 5x inc eax (setup)
        // inner loop header at +5 (6 instructions long -> budget 8 cuts mid-loop):
        0x40, 0x40, 0x40, 0x40, // 4x inc eax
        0x49,                   // dec ecx
        0x75, 0xf9,             // jnz -7 (back to +5)
    ];
    let opts4 = Options {
        max_insts: 8,
        ..opts
    };
    let c4 = translate_with_scratch(
        &mut sc,
        outer_loop,
        0x4000,
        &opts4,
        &|_| false,
        &PolicyHints::EMPTY,
    )
    .unwrap();
    assert_eq!(
        c4.guest_insts, 5,
        "outer region should stop cleanly at inner loop header (+5)"
    );
    assert!(
        c4.exits.iter().any(|x| x.target == 0x4005),
        "expected direct exit to inner loop header 0x4005, got {:?}",
        c4.exits
    );
}
