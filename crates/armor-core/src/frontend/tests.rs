use super::build;
use crate::Error;
use crate::ir::verify::verify;
use crate::ir::{ExitKind, Func, Term, TrapKind};
use alloc::format;
use alloc::string::{String, ToString};

const PC: u64 = 0x1000;

fn ir(code: &[u8]) -> Func {
    let f = build(code, PC, 64).unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"));
    verify(&f).unwrap_or_else(|e| panic!("{code:02x?}: {e}\n{f}"));
    f
}

fn text(code: &[u8]) -> String {
    ir(code).to_string()
}

fn last_exit(f: &Func) -> ExitKind {
    match &f.blocks.last().unwrap().term {
        Some(Term::Exit { kind, .. }) => *kind,
        t => panic!("no exit: {t:?}"),
    }
}

#[test]
fn add32_zero_extends_and_sets_lazy_flags() {
    let t = text(&[0x01, 0xd8]); // add eax, ebx
    assert!(t.contains("= add.i32"), "{t}");
    assert!(t.contains("flags.add.i32"), "{t}");
    assert!(t.contains("= zext.i64"), "{t}");
    assert!(t.contains("exit_direct 0x1002 [rax="), "{t}");
}

#[test]
fn byte_writes_insert_and_high_bytes_extract() {
    let t = text(&[0x88, 0xdc]); // mov ah, bl
    assert!(t.contains("insert.i64"), "{t}");
    assert!(t.contains(", 8\n"), "{t}");
    let t = text(&[0x88, 0xe3]); // mov bl, ah
    assert!(t.contains("extract.i8"), "{t}");
}

#[test]
fn every_family_builds_and_verifies() {
    let cases: &[&[u8]] = &[
        &[0x48, 0x01, 0xd8],
        &[0x48, 0x83, 0xc0, 0x05],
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
        &[0x48, 0x0f, 0xb6, 0xc3],
        &[0x48, 0x0f, 0xbf, 0xc3],
        &[0x48, 0x63, 0xc3],
        &[0x63, 0xc3],
        &[0x66, 0x63, 0xc3],
        &[0x48, 0x8d, 0x44, 0x98, 0x10],
        &[0x67, 0x8d, 0x44, 0x98, 0x10],
        &[0x48, 0x8b, 0x03],
        &[0x48, 0x89, 0x03],
        &[0x48, 0x01, 0x03],
        &[0x48, 0x8b, 0x05, 0x10, 0x00, 0x00, 0x00],
        &[0x0f, 0x94, 0xc0],
        &[0x0f, 0x9a, 0x03],
        &[0x48, 0x0f, 0x4c, 0xc3],
        &[0x0f, 0x4a, 0x03],
        &[0x50],
        &[0x58],
        &[0x6a, 0x05],
        &[0x66, 0x50],
        &[0xff, 0x33],
        &[0x8f, 0x03],
        &[0x48, 0x87, 0xd8],
        &[0x48, 0x87, 0x03],
        &[0x86, 0xe0],
        &[0x48, 0x0f, 0xc8],
        &[0x0f, 0xc8],
        &[0x66, 0x98],
        &[0x98],
        &[0x48, 0x98],
        &[0x66, 0x99],
        &[0x99],
        &[0x48, 0x99],
        &[0x9f],
        &[0x9e],
        &[0xf8],
        &[0xf9],
        &[0xf5],
        &[0x90],
        &[0x0f, 0x1f, 0x00],
        &[0x74, 0x02, 0x90, 0x90],
        &[0x0f, 0x8c, 0x00, 0x00, 0x00, 0x00],
        &[0xff, 0xe0],
        &[0xff, 0x23],
    ];
    for c in cases {
        ir(c);
    }
}

#[test]
fn jcc_and_jmp_build_forward_skips_and_end_on_out_of_span_or_backedge() {
    // Out-of-span forward jcc is a side exit; backward jmp ends the region.
    // jz +0x200; nop; jmp $
    let f_far = ir(&[0x0f, 0x84, 0x00, 0x02, 0x00, 0x00, 0x90, 0xeb, 0xfe]);
    assert_eq!(f_far.guest_insts, 3);
    assert!(matches!(f_far.blocks[0].term, Some(Term::BrIf { .. })));
    match &f_far.blocks[1].term {
        Some(Term::Exit {
            kind: ExitKind::Direct { target, backedge },
            ..
        }) => assert_eq!((*target, *backedge), (PC + 6 + 0x200, false)),
        t => panic!("{t:?}"),
    }
    assert_eq!(
        last_exit(&f_far),
        ExitKind::Direct {
            target: PC + 7,
            backedge: true
        }
    );

    // In-span forward jcc builds a multi-block short skip merging into jmp $.
    // jz +2 (0x1004); nop; nop; jmp $ (0x1004)
    let f = ir(&[0x74, 0x02, 0x90, 0x90, 0xeb, 0xfe]);
    assert_eq!(f.guest_insts, 4);
    assert_eq!(f.guest_len, 6);
    assert!(matches!(f.blocks[0].term, Some(Term::BrIf { .. })));
    // Both arms converge onto the internal merge block containing `jmp $`.
    let merge = f.blocks.last().unwrap();
    assert_eq!(
        last_exit(&f),
        ExitKind::Direct {
            target: 0x1004,
            backedge: true
        }
    );
    assert!(
        f.blocks
            .iter()
            .filter(
                |b| matches!(b.term, Some(Term::Br(t, _)) if t.0 as usize == f.blocks.len() - 1)
            )
            .count()
            >= 2,
        "expected both arms to merge into last block ({}):\n{f}",
        merge.params.len()
    );
}

#[test]
fn forward_jmp_chaining_skips_gap_and_tracks_exact_guest_len() {
    // add eax, 1 (3B); jmp +2 (2B -> 0x1007); ud2 (2B, skipped!); add eax, 2 (3B)
    let code = [0x83, 0xc0, 0x01, 0xeb, 0x02, 0x0f, 0x0b, 0x83, 0xc0, 0x02];
    let f = ir(&code);
    assert_eq!(f.guest_insts, 3, "{f}");
    assert_eq!(f.guest_len, code.len() as u64, "{f}");
    assert!(!f.to_string().contains("trap"), "{f}");
    assert_eq!(
        last_exit(&f),
        ExitKind::Direct {
            target: PC + code.len() as u64,
            backedge: false
        }
    );
}

#[test]
fn if_else_diamond_builds_block_params_and_dce_eliminates_dead_flags() {
    #[rustfmt::skip]
    let code = [
        0x85, 0xc0,                   // 0x1000: test eax, eax
        0x74, 0x08,                   // 0x1002: jz +8 -> 0x100c (else)
        0x83, 0xc3, 0x01,             // 0x1004: add ebx, 1
        0x0f, 0x28, 0xc1,             // 0x1007: movaps xmm0, xmm1
        0xeb, 0x06,                   // 0x100a: jmp +6 -> 0x1012 (merge)
        // else (0x100c):
        0x83, 0xeb, 0x02,             // 0x100c: sub ebx, 2
        0x0f, 0x28, 0xc2,             // 0x100f: movaps xmm0, xmm2
        // merge (0x1012):
        0x01, 0xcb,                   // 0x1012: add ebx, ecx (overwrites all flags!)
    ];
    let mut f = ir(&code);
    assert_eq!(f.guest_insts, 8, "{f}");
    assert_eq!(f.guest_len, code.len() as u64, "{f}");
    let merge = f.blocks.last().unwrap();
    // Before DCE: merge has I64 (rbx), V128 (xmm0), and Flags block params.
    assert!(
        merge.params.iter().any(|&v| f.ty(v) == crate::ir::Ty::I64),
        "expected I64 block param:\n{f}"
    );
    assert!(
        merge.params.iter().any(|&v| f.ty(v) == crate::ir::Ty::V128),
        "expected V128 block param:\n{f}"
    );
    assert!(
        merge
            .params
            .iter()
            .any(|&v| f.ty(v) == crate::ir::Ty::Flags),
        "expected Flags block param before DCE:\n{f}"
    );
    crate::opt::dce(&mut f);
    verify(&f).unwrap();
    let merge_after = f.blocks.last().unwrap();
    assert!(
        !merge_after
            .params
            .iter()
            .any(|&v| f.ty(v) == crate::ir::Ty::Flags),
        "expected cross-block DCE to drop dead Flags param:\n{f}"
    );
}

#[test]
fn nested_diamonds_build_verify_and_have_unique_guest_pcs() {
    #[rustfmt::skip]
    let code = [
        0x85, 0xc0,             // 0x1000: test eax, eax
        0x74, 0x0c,             // 0x1002: jz outer_else (0x1010)
        0x85, 0xdb,             // 0x1004: test ebx, ebx
        0x74, 0x05,             // 0x1006: jz inner_else (0x100d)
        0x83, 0xc1, 0x01,       // 0x1008: add ecx, 1
        0xeb, 0x08,             // 0x100b: jmp merge (0x1015)
        // inner_else (0x100d):
        0x83, 0xc1, 0x02,       // 0x100d: add ecx, 2
        // falls through into outer_else? No, put jmp merge:
        // Wait: let's jump cleanly to merge!
    ];
    let _ = code;
    #[rustfmt::skip]
    let nested = [
        0x85, 0xc0,             // 0x1000: test eax, eax
        0x74, 0x0e,             // 0x1002: jz 0x1012 (outer_else)
        0x85, 0xdb,             // 0x1004: test ebx, ebx
        0x74, 0x05,             // 0x1006: jz 0x100d (inner_else)
        0x83, 0xc1, 0x01,       // 0x1008: add ecx, 1
        0xeb, 0x0a,             // 0x100b: jmp 0x1017 (merge)
        0x83, 0xc1, 0x02,       // 0x100d: add ecx, 2
        0xeb, 0x05,             // 0x1010: jmp 0x1017 (merge)
        0x83, 0xc1, 0x03,       // 0x1012: add ecx, 3
        0xeb, 0x00,             // 0x1015: jmp 0x1017 (merge)
        0x83, 0xc1, 0x04,       // 0x1017: add ecx, 4
    ];
    let f = ir(&nested);
    assert_eq!(f.guest_insts, 11, "{f}");
    assert_eq!(f.guest_len, nested.len() as u64, "{f}");
    let mut seen = alloc::collections::BTreeSet::new();
    for b in &f.blocks {
        for &v in &b.insts {
            if let crate::ir::Op::GuestPc(p) = f.op(v) {
                assert!(p >= PC && p < PC + f.guest_len, "pc {p:#x} out of span");
                assert!(seen.insert(p), "duplicate GuestPc {p:#x}\n{f}");
            }
        }
    }
    assert_eq!(seen.len(), f.guest_insts);
}

#[test]
fn x87_flushes_at_internal_block_boundaries() {
    #[rustfmt::skip]
    let code = [
        0xdd, 0x03,             // 0x1000: fld qword [rbx]
        0x85, 0xc0,             // 0x1002: test eax, eax
        0x74, 0x03,             // 0x1004: jz +3 -> 0x1009
        0xdc, 0x43, 0x08,       // 0x1006: fadd qword [rbx+8]
        0xdd, 0x1a,             // 0x1009: fstp qword [rdx]
    ];
    let f = ir(&code);
    assert_eq!(f.guest_insts, 5, "{f}");
    assert_eq!(f.guest_len, code.len() as u64, "{f}");
}

/// x87 stores (`SetX87St` / `SetX87Ctrl`) placed in block `b`.
fn x87_stores(f: &Func, b: usize) -> usize {
    f.blocks[b]
        .insts
        .iter()
        .filter(|&&v| {
            matches!(
                f.op(v),
                crate::ir::Op::SetX87St { .. } | crate::ir::Op::SetX87Ctrl(..)
            )
        })
        .count()
}

#[test]
fn x87_cache_crosses_internal_edges_and_merges_as_params() {
    // MSVC: fcomp; fnstsw ax; test ah, 44h; jp skip; <x87 arm>; skip: fstp
    #[rustfmt::skip]
    let code = [
        0xdd, 0x03,             // 0x1000: fld qword [rbx]
        0xd9, 0xc0,             // 0x1002: fld st(0)
        0xdc, 0x5b, 0x08,       // 0x1004: fcomp qword [rbx+8]
        0xdf, 0xe0,             // 0x1007: fnstsw ax
        0xf6, 0xc4, 0x44,       // 0x1009: test ah, 44h
        0x7a, 0x02,             // 0x100c: jp +2 -> 0x1010
        0xd9, 0xe0,             // 0x100e: fchs
        0xdd, 0x1a,             // 0x1010: fstp qword [rdx]
    ];
    let f = ir(&code);
    assert_eq!(f.guest_insts, 8, "{f}");
    // Nothing is written back before the region's final exit.
    let exit_blocks: alloc::vec::Vec<usize> = (0..f.blocks.len())
        .filter(|&b| matches!(f.blocks[b].term, Some(Term::Exit { .. })))
        .collect();
    for b in 0..f.blocks.len() {
        if !exit_blocks.contains(&b) {
            assert_eq!(x87_stores(&f, b), 0, "b{b} flushes x87 state\n{f}");
        }
    }
    let t = f.to_string();
    // The arms disagree on ST(0): one merge parameter, the `jp` is fused.
    assert!(f.blocks.iter().any(|b| !b.params.is_empty()), "{t}");
    assert!(t.contains("x87.cmp.cond"), "{t}");
}

#[test]
fn x87_side_exit_writes_back_only_in_its_exit() {
    #[rustfmt::skip]
    let code = [
        0xd9, 0xe8,             // 0x1000: fld1
        0xd8, 0x13,             // 0x1002: fcom dword [rbx]
        0xdf, 0xe0,             // 0x1004: fnstsw ax
        0x9e,                   // 0x1006: sahf
        0x0f, 0x87, 0x00, 0x01, 0x00, 0x00, // 0x1007: ja +0x100 (outside the region)
        0xdd, 0x1a,             // 0x100d: fstp qword [rdx]
    ];
    let f = ir(&code);
    assert_eq!(f.x87_exits.len(), 1, "{f}");
    let (b, xs) = &f.x87_exits[0];
    assert!(f.blocks[b.0 as usize].insts.is_empty(), "{f}");
    assert!(
        xs.fsw.is_some() && xs.ftw.is_some() && xs.st.len() == 1,
        "{f}"
    );
    // The branch source keeps the stack in registers.
    let src = f
        .blocks
        .iter()
        .position(|bd| matches!(bd.term, Some(Term::BrIf { then, .. }) if then == *b))
        .unwrap();
    assert_eq!(x87_stores(&f, src), 0, "{f}");
    // `fcom; fnstsw ax; sahf; ja` branches on the compare itself.
    assert!(f.to_string().contains("x87.cmp.cond"), "{f}");
}

#[test]
fn x87_side_exit_flushes_in_block_when_the_region_loops() {
    // A back-edge to the region start keeps the flush-before-branch form.
    #[rustfmt::skip]
    let code = [
        0xd9, 0xe8,             // 0x1000: fld1
        0xde, 0xc1,             // 0x1002: faddp st(1), st
        0x85, 0xc0,             // 0x1004: test eax, eax
        0x0f, 0x84, 0x00, 0x01, 0x00, 0x00, // 0x1006: jz +0x100 (outside)
        0xff, 0xc9,             // 0x100c: dec ecx
        0x75, 0xf0,             // 0x100e: jnz 0x1000
    ];
    let f = ir(&code);
    assert!(f.x87_exits.is_empty(), "{f}");
}

#[test]
fn unsupported_inside_arm_exits_arm_cleanly() {
    #[rustfmt::skip]
    let code = [
        0x85, 0xc0,                   // 0x1000: test eax, eax
        0x74, 0x06,                   // 0x1002: jz +6 -> 0x100a (else)
        0xc5, 0xf4, 0x58, 0xc2,       // 0x1004: vaddps ymm0, ymm1, ymm2 (AVX unsupported)
        0xeb, 0x03,                   // 0x1008: jmp +3 -> 0x100d (merge)
        0x83, 0xc3, 0x01,             // 0x100a: add ebx, 1
        0x83, 0xc1, 0x01,             // 0x100d: add ecx, 1
    ];
    let f = ir(&code);
    assert_eq!(f.guest_insts, 4, "{f}");
    // `then` arm exits cleanly to the unsupported AVX instruction's PC.
    let exits: alloc::vec::Vec<ExitKind> = f
        .blocks
        .iter()
        .filter_map(|b| match b.term {
            Some(Term::Exit { kind, .. }) => Some(kind),
            _ => None,
        })
        .collect();
    assert!(
        exits.contains(&ExitKind::Direct {
            target: PC + 4,
            backedge: false
        }),
        "expected clean exit to unsupported arm PC {:#x}:\n{f}",
        PC + 4
    );
}

#[test]
fn direct_exit_flag_lookahead_respects_i3_and_smc_span() {
    // 1. Self-loop `add eax, 1; sub rcx, 1; jnz -9`: backedge target kills all 6 flags.
    let self_loop = [0x83, 0xc0, 0x01, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf7];
    let f1 = ir(&self_loop);
    let mut saw_dead_backedge = false;
    let mut saw_live_fallthrough = false;
    for b in &f1.blocks {
        if let Some(Term::Exit {
            kind: ExitKind::Direct { backedge, .. },
            state,
        }) = &b.term
        {
            if *backedge {
                assert!(
                    state.flags.is_none(),
                    "backedge should have dead flags:\n{f1}"
                );
                saw_dead_backedge = true;
            } else {
                assert!(
                    state.flags.is_some(),
                    "fallthrough exit outside span must keep live flags:\n{f1}"
                );
                saw_live_fallthrough = true;
            }
        }
    }
    assert!(saw_dead_backedge && saw_live_fallthrough);

    // 2. Multi-inst lookahead: `lea rax, [rax+1]; inc edx; clc; sub rcx, 1; jnz loop`.
    let multi = [
        0x48, 0x8d, 0x40, 0x01, // lea rax, [rax+1] (no mem access, no flags)
        0xff, 0xc2, // inc edx (kills PF/AF/ZF/SF/OF)
        0xf8, // clc (kills CF)
        0x48, 0x83, 0xe9, 0x01, // sub rcx, 1
        0x75, 0xf3, // jnz -13
    ];
    let f2 = ir(&multi);
    assert!(
        f2.blocks.iter().any(|b| matches!(
            &b.term,
            Some(Term::Exit {
                kind: ExitKind::Direct { backedge: true, .. },
                state,
            }) if state.flags.is_none()
        )),
        "lea + inc + clc must kill all 6 flags:\n{f2}"
    );

    // 3. Negative I3 case: faulting load BEFORE flag-overwriting `add` must NOT kill flags!
    let load_first = [
        0x48, 0x8b, 0x16, // mov rdx, [rsi] (can fault!)
        0x83, 0xc0, 0x01, // add eax, 1
        0x48, 0x83, 0xe9, 0x01, // sub rcx, 1
        0x75, 0xf4, // jnz -12
    ];
    let f3 = ir(&load_first);
    assert!(
        f3.blocks.iter().all(|b| match &b.term {
            Some(Term::Exit { state, .. }) => state.flags.is_some(),
            _ => true,
        }),
        "load before add can fault (I3) — must keep exit flags live:\n{f3}"
    );

    // 4. Negative flag-reader case: `adc` reads CF before writing flags -> must NOT kill!
    let adc_first = [0x83, 0xd0, 0x01, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf7];
    let f4 = ir(&adc_first);
    assert!(
        f4.blocks.iter().all(|b| match &b.term {
            Some(Term::Exit { state, .. }) => state.flags.is_some(),
            _ => true,
        }),
        "adc reads CF — must keep exit flags live:\n{f4}"
    );

    // 5. Partial-kill `inc`: when followed by `sub` (kills CF too), flags are dead;
    //    when followed by `adc` (reads CF) or a memory load (can fault with CF live),
    //    flags MUST stay live!
    let inc_then_sub = [0xff, 0xc0, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf8];
    let f5a = ir(&inc_then_sub);
    assert!(
        f5a.blocks.iter().any(|b| matches!(
            &b.term,
            Some(Term::Exit {
                kind: ExitKind::Direct { backedge: true, .. },
                state,
            }) if state.flags.is_none()
        )),
        "inc + sub kills all 6 flags without reading CF or faulting:\n{f5a}"
    );
    let inc_then_adc = [
        0xff, 0xc0, // inc eax (preserves CF)
        0x83, 0xd3, 0x00, // adc ebx, 0 (reads CF!)
        0x48, 0x83, 0xe9, 0x01, // sub rcx, 1
        0x75, 0xf5, // jnz -11
    ];
    let f5b = ir(&inc_then_adc);
    assert!(
        f5b.blocks.iter().all(|b| match &b.term {
            Some(Term::Exit { state, .. }) => state.flags.is_some(),
            _ => true,
        }),
        "inc followed by adc reads preserved CF — must keep exit flags live:\n{f5b}"
    );
    let inc_then_load = [
        0xff, 0xc0, // inc eax (preserves CF)
        0x48, 0x8b, 0x16, // mov rdx, [rsi] (can fault with CF still live!)
        0x48, 0x83, 0xe9, 0x01, // sub rcx, 1
        0x75, 0xf5, // jnz -11
    ];
    let f5c = ir(&inc_then_load);
    assert!(
        f5c.blocks.iter().all(|b| match &b.term {
            Some(Term::Exit { state, .. }) => state.flags.is_some(),
            _ => true,
        }),
        "inc followed by faulting load has live CF at I3 fault — must keep exit flags live:\n{f5c}"
    );
}

#[test]
fn unsupported_first_is_an_error_later_ends_the_region() {
    let vaddps = [0xc5, 0xf4, 0x58, 0xc2]; // AVX: not in our Westmere ISA
    assert!(matches!(
        build(&vaddps, PC, 8),
        Err(Error::Unsupported { pc: PC, .. })
    ));
    // inc eax; vaddps ymm0, ymm1, ymm2: the region stops before the AVX op.
    let f = ir(&[0xff, 0xc0, 0xc5, 0xf4, 0x58, 0xc2]);
    assert_eq!(f.guest_insts, 1);
    assert_eq!(
        last_exit(&f),
        ExitKind::Direct {
            target: PC + 2,
            backedge: false
        }
    );
    // A rejected instruction leaves no trace: enclu (`0f 01 d7`, SGX).
    let f = ir(&[0xff, 0xc0, 0x0f, 0x01, 0xd7]);
    assert_eq!(f.guest_insts, 1);
}

#[test]
fn invalid_and_truncated_code() {
    let f = ir(&[0x06, 0x90, 0x90]); // push es: invalid in 64-bit mode
    assert_eq!(
        last_exit(&f),
        ExitKind::Trap {
            kind: TrapKind::InvalidOpcode,
            pc: PC
        }
    );
    let f = ir(&[0x0f, 0x0b]); // ud2
    assert!(matches!(last_exit(&f), ExitKind::Trap { .. }));
    assert_eq!(build(&[0x48], PC, 8), Err(Error::Truncated { pc: PC }));
    // Region ends at the end of the bytes and at max_insts.
    let f = build(&[0x90, 0x90, 0x90], PC, 2).unwrap();
    assert_eq!((f.guest_insts, f.guest_len), (2, 2));
}

#[test]
fn shift_by_cl_selects_flags_on_zero_count() {
    let t = text(&[0x48, 0xd3, 0xe0]); // shl rax, cl
    assert!(t.contains("flags.sel"), "{t}");
    // shl eax, 0 changes no flags but still writes eax.
    let t = text(&[0xc1, 0xe0, 0x00]);
    assert!(!t.contains("flags."), "{t}");
    assert!(t.contains("rax="), "{t}");
}

#[test]
fn scalar_float_builds_effectful_ops() {
    // addss xmm0, [rbx]: lane 0 from memory, the op is never dead code.
    let t = text(&[0xf3, 0x0f, 0x58, 0x03]);
    assert!(t.contains("v.from_int"), "{t}");
    assert!(t.contains("f.add.f32"), "{t}");
    // ucomisd xmm0, xmm1 sets all flags from a float compare.
    let t = text(&[0x66, 0x0f, 0x2e, 0xc1]);
    assert!(t.contains("flags.ucomi.f64"), "{t}");
    // cvttss2si rax, xmm0
    let t = text(&[0xf3, 0x48, 0x0f, 0x2c, 0xc0]);
    assert!(t.contains("f.to_int_trunc.i64.f32"), "{t}");
    // The software DE check only with the option.
    let code = [0xf2, 0x0f, 0x5e, 0xc1]; // divsd xmm0, xmm1
    assert!(!text(&code).contains("f.denorm"));
    let f = super::build_with(&code, PC, 64, true).unwrap();
    verify(&f).unwrap();
    assert!(f.to_string().contains("f.denorm.div.f64"), "{f}");
    // A dead result stays: it may set MXCSR status flags.
    let mut f = ir(&[0xf3, 0x0f, 0x51, 0xc1, 0x0f, 0x28, 0xc2]); // sqrtss xmm0,xmm1; movaps xmm0,xmm2
    crate::opt::dce(&mut f);
    assert!(f.to_string().contains("f.sqrt.f32"), "{f}");
}

#[test]
fn packed_sse2_builds() {
    let t = text(&[0x0f, 0x59, 0xc1]); // mulps xmm0, xmm1
    assert!(t.contains("f.mul.vf32"), "{t}");
    let t = text(&[0x0f, 0xc6, 0xc1, 0x1b]); // shufps xmm0, xmm1, 0x1b
    assert!(
        t.contains("v.shuffle.2") && t.contains("[3, 2, 5, 4]"),
        "{t}"
    );
    let t = text(&[0x66, 0x0f, 0xd7, 0xc0]); // pmovmskb eax, xmm0
    assert!(t.contains("v.movmask.0"), "{t}");
    let t = text(&[0x66, 0x0f, 0x72, 0xe0, 0x21]); // psrad xmm0, 33
    assert!(t.contains("v.ashr.2") && t.contains(", 33"), "{t}");
    let t = text(&[0xf3, 0x0f, 0xe6, 0x03]); // cvtdq2pd xmm0, [rbx]: 64-bit load
    assert!(
        t.contains("load.i64") && t.contains("f.cvt_v.dqtopd"),
        "{t}"
    );
}

#[test]
fn segment_operands_add_the_fs_or_gs_base_and_lea_ignores_it() {
    // mov rax, gs:[0x30]
    let f = ir(&[0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0, 0, 0]);
    let text = format!("{f}");
    assert!(text.contains("read_host.gsbase"), "{text}");
    // mov rax, fs:[rbx]
    let f = ir(&[0x64, 0x48, 0x8b, 0x03]);
    assert!(format!("{f}").contains("read_host.fsbase"));
    // lea rax, gs:[rbx + 8]: an effective address, no segment.
    let f = ir(&[0x65, 0x48, 0x8d, 0x43, 0x08]);
    assert!(!format!("{f}").contains("read_host"));
}

#[test]
fn div_and_idiv_split_divide_by_zero_and_overflow_traps() {
    let cases: &[&[u8]] = &[
        &[0xf6, 0xf3],       // div bl
        &[0xf6, 0xfb],       // idiv bl
        &[0x66, 0xf7, 0xf3], // div bx
        &[0x66, 0xf7, 0xfb], // idiv bx
        &[0xf7, 0xf3],       // div ebx
        &[0xf7, 0xfb],       // idiv ebx
        &[0x48, 0xf7, 0xf3], // div rbx
        &[0x48, 0xf7, 0xfb], // idiv rbx
    ];
    for c in cases {
        let t = text(c);
        assert!(t.contains("trap divide"), "{c:02x?}:\n{t}");
        assert!(t.contains("trap overflow"), "{c:02x?}:\n{t}");
    }
}

#[test]
fn fxsave_fxrstor_and_ldmxcsr_build_and_verify() {
    for code in [&[0x0f, 0xae, 0x03][..], &[0x48, 0x0f, 0xae, 0x03][..]] {
        let f = ir(code);
        let t = f.to_string();
        assert!(t.contains("trap protection"), "{code:02x?}:\n{t}");
        assert!(t.contains("get_mxcsr"), "{code:02x?}:\n{t}");
        assert!(!f.snapshots.is_empty(), "{code:02x?}: missing snapshot");
    }
    for code in [
        &[0x0f, 0xae, 0x0b, 0x90][..],       // fxrstor [rbx]; nop
        &[0x48, 0x0f, 0xae, 0x0b, 0x90][..], // fxrstor64 [rbx]; nop
        &[0x0f, 0xae, 0x13, 0x90][..],       // ldmxcsr [rbx]; nop
    ] {
        let f = ir(code);
        assert_eq!(f.guest_insts, 1, "must end region: {code:02x?}\n{f}");
        let t = f.to_string();
        assert!(t.contains("trap protection"), "{code:02x?}:\n{t}");
        assert!(t.contains("set_mxcsr"), "{code:02x?}:\n{t}");
        assert!(!f.snapshots.is_empty(), "{code:02x?}: missing snapshot");
    }
}

#[test]
fn xm_emits_checks_only_when_unmasked() {
    // addss xmm0, xmm1
    let addss = [0xf3, 0x0f, 0x58, 0xc1];
    assert!(!text(&addss).contains("f.check_xm"));
    let f = super::build_opts(&addss, PC, 64, false, 0x3e).unwrap();
    verify(&f).unwrap();
    let t = f.to_string();
    assert!(t.contains("f.check_xm.f 0x1"), "{t}");
    assert!(t.contains("trap simdfp"), "{t}");
    // Unmasked DM enables software DE detection even with denormal_flag = false.
    let f = super::build_opts(&addss, PC, 64, false, 0x3d).unwrap();
    verify(&f).unwrap();
    let t = f.to_string();
    assert!(t.contains("f.denorm.two.f32"), "{t}");
    assert!(t.contains("f.check_xm.f 0x2, v"), "{t}");
    // RCPSS raises no exceptions even when all 6 bits are unmasked.
    let rcpss = [0xf3, 0x0f, 0x53, 0xc1];
    let f = super::build_opts(&rcpss, PC, 64, false, 0x00).unwrap();
    verify(&f).unwrap();
    assert!(!f.to_string().contains("f.check_xm"), "{f}");
}

#[test]
fn cet_instructions_translate_as_nops() {
    // rdsspq rax (coreclr.dll), rdsspd eax, rdsspq r15, endbr64, endbr32
    let code = [
        0xf3, 0x48, 0x0f, 0x1e, 0xc8, // rdsspq rax
        0xf3, 0x0f, 0x1e, 0xc8, // rdsspd eax
        0xf3, 0x49, 0x0f, 0x1e, 0xcf, // rdsspq r15
        0xf3, 0x0f, 0x1e, 0xfa, // endbr64
        0xf3, 0x0f, 0x1e, 0xfb, // endbr32
    ];
    let f = ir(&code);
    assert_eq!(f.guest_insts, 5);
    assert_eq!(f.guest_len, code.len() as u64);
    let t = f.to_string();
    assert!(t.contains("exit_direct 0x1016 []"), "{t}");
}

#[test]
fn x87_families_build_verify_and_record_fault_snapshots() {
    let mem_ops: &[&[u8]] = &[
        &[0xd9, 0x79, 0x5c], // fnstcw [rcx+0x5c] (Mono/MSVC setjmp)
        &[0xd9, 0x2b],       // fldcw [rbx]
        &[0xdd, 0x3b],       // fnstsw [rbx]
        &[0xd9, 0x03],       // fld dword [rbx]
        &[0xdd, 0x03],       // fld qword [rbx]
        &[0xdb, 0x2b],       // fld tbyte [rbx]
        &[0xd9, 0x1b],       // fstp dword [rbx]
        &[0xdd, 0x1b],       // fstp qword [rbx]
        &[0xdb, 0x3b],       // fstp tbyte [rbx]
        &[0xdf, 0x03],       // fild word [rbx]
        &[0xdb, 0x03],       // fild dword [rbx]
        &[0xdf, 0x2b],       // fild qword [rbx]
        &[0xdf, 0x1b],       // fistp word [rbx]
        &[0xdb, 0x1b],       // fistp dword [rbx]
        &[0xdf, 0x3b],       // fistp qword [rbx]
        &[0xdf, 0x0b],       // fisttp word [rbx]
        &[0xdb, 0x0b],       // fisttp dword [rbx]
        &[0xdd, 0x0b],       // fisttp qword [rbx]
        &[0xd8, 0x03],       // fadd dword [rbx]
        &[0xdc, 0x03],       // fadd qword [rbx]
        &[0xda, 0x03],       // fiadd dword [rbx]
        &[0xde, 0x13],       // ficom word [rbx]
        &[0xdc, 0x1b],       // fcomp qword [rbx]
    ];
    for code in mem_ops {
        let f = ir(code);
        assert_eq!(f.guest_insts, 1, "{code:02x?}");
        assert!(
            !f.snapshots.is_empty(),
            "{code:02x?}: missing fault snapshot"
        );
    }
    let reg_ops: &[&[u8]] = &[
        &[0x9b, 0xd9, 0xd0, 0xdb, 0xe3, 0xdb, 0xe2, 0xdf, 0xe0], // wait; fnop; fninit; fnclex; fnstsw ax
        &[
            0xd9, 0xee, 0xd9, 0xe8, 0xd9, 0xeb, 0xd9, 0xe9, 0xd9, 0xea, 0xd9, 0xec, 0xd9, 0xed,
        ], // all 7 constants
        &[0xd9, 0xc9, 0xdd, 0xc1, 0xd9, 0xf6, 0xd9, 0xf7], // fxch; ffree st(1); fdecstp; fincstp
        &[
            0xd8, 0xc1, 0xde, 0xc1, 0xd8, 0xe1, 0xdc, 0xe1, 0xde, 0xe1, 0xd8, 0xe9, 0xdc, 0xe9,
            0xde, 0xe9,
        ], // fadd/fsub/fsubr
        &[
            0xd8, 0xc9, 0xde, 0xc9, 0xd8, 0xf1, 0xdc, 0xf1, 0xde, 0xf1, 0xd8, 0xf9, 0xdc, 0xf9,
            0xde, 0xf9,
        ], // fmul/fdiv/fdivr
        &[0xd9, 0xe0, 0xd9, 0xe1, 0xd9, 0xfa, 0xd9, 0xfc], // fchs; fabs; fsqrt; frndint
        &[
            0xd8, 0xd1, 0xd8, 0xd9, 0xde, 0xd9, 0xdd, 0xe1, 0xdd, 0xe9, 0xda, 0xe9,
        ], // fcom*/fucom*
        &[
            0xdb, 0xf1, 0xdf, 0xf1, 0xdb, 0xe9, 0xdf, 0xe9, 0xd9, 0xe4, 0xd9, 0xe5,
        ], // fcomi*/fucomi*; ftst; fxam
        &[
            0xda, 0xc1, 0xda, 0xc9, 0xda, 0xd1, 0xda, 0xd9, 0xdb, 0xc1, 0xdb, 0xc9, 0xdb, 0xd1,
            0xdb, 0xd9,
        ], // all 8 fcmov*
    ];
    for code in reg_ops {
        let f = ir(code);
        assert!(f.guest_insts >= 1, "{code:02x?}");
    }
    let assists: &[&[u8]] = &[
        &[0xd9, 0xfe], // fsin
        &[0xd9, 0xff], // fcos
        &[0xd9, 0xfb], // fsincos
        &[0xd9, 0xf2], // fptan
        &[0xd9, 0xf3], // fpatan
        &[0xd9, 0xf0], // f2xm1
        &[0xd9, 0xf1], // fyl2x
        &[0xd9, 0xf9], // fyl2xp1
        &[0xd9, 0xf8], // fprem
        &[0xd9, 0xf5], // fprem1
        &[0xd9, 0xfd], // fscale
        &[0xd9, 0xf4], // fxtract
    ];
    for code in assists {
        let f = ir(code);
        assert_eq!(f.guest_insts, 1, "{code:02x?}");
        assert!(f.to_string().contains("trap x87assist"), "{f}");
    }
}

#[test]
fn mmx_families_build_verify_and_record_fault_snapshots() {
    let mem_ops: &[&[u8]] = &[
        // Exact ULTRAKILL VP8/Theora bytes: movq mm1, [rip+0x1962fa7]; movq [rax], mm1
        &[0x0f, 0x6f, 0x0d, 0xa7, 0x2f, 0x96, 0x01, 0x0f, 0x7f, 0x08],
        &[0x0f, 0x6e, 0x03],             // movd mm0, [rbx]
        &[0x0f, 0x7e, 0x03],             // movd [rbx], mm0
        &[0x48, 0x0f, 0x6e, 0x03],       // movq mm0, [rbx] (REX.W)
        &[0x48, 0x0f, 0x7e, 0x03],       // movq [rbx], mm0 (REX.W)
        &[0x0f, 0xe7, 0x03],             // movntq [rbx], mm0
        &[0x0f, 0xf7, 0xc1],             // maskmovq mm0, mm1
        &[0x0f, 0xfc, 0x03],             // paddb mm0, [rbx]
        &[0x0f, 0x60, 0x03],             // punpcklbw mm0, [rbx] (m32)
        &[0x0f, 0x68, 0x03],             // punpckhbw mm0, [rbx] (m64)
        &[0x0f, 0x70, 0x03, 0x1b],       // pshufw mm0, [rbx], 0x1b
        &[0x0f, 0xc4, 0x03, 0x02],       // pinsrw mm0, [rbx], 2
        &[0x0f, 0x38, 0x00, 0x03],       // pshufb mm0, [rbx]
        &[0x0f, 0x3a, 0x0f, 0x03, 0x03], // palignr mm0, [rbx], 3
        &[0x0f, 0x38, 0x1c, 0x03],       // pabsb mm0, [rbx]
    ];
    for code in mem_ops {
        let f = ir(code);
        assert!(f.guest_insts >= 1, "{code:02x?}");
        assert!(!f.snapshots.is_empty(), "missing snapshot for {code:02x?}");
    }
    let reg_ops: &[&[u8]] = &[
        &[0x0f, 0x77],                         // emms
        &[0xf3, 0x0f, 0xd6, 0xc1],             // movq2dq xmm0, mm1
        &[0xf2, 0x0f, 0xd6, 0xc1],             // movdq2q mm0, xmm1
        &[0x0f, 0xdb, 0xc1, 0x0f, 0xdf, 0xc1], // pand; pandn
        &[0x0f, 0xeb, 0xc1, 0x0f, 0xef, 0xc1], // por; pxor
        &[0x0f, 0x71, 0xf0, 0x03],             // psllw mm0, 3
        &[0x0f, 0x72, 0xd0, 0x03],             // psrld mm0, 3
        &[0x0f, 0x72, 0xe0, 0x03],             // psrad mm0, 3
        &[0x0f, 0x73, 0xf0, 0x03],             // psllq mm0, 3
        &[0x0f, 0xc5, 0xc1, 0x02],             // pextrw eax, mm1, 2
        &[0x0f, 0xd7, 0xc1],                   // pmovmskb eax, mm1
        &[0x0f, 0x38, 0x01, 0xc1],             // phaddw mm0, mm1
        &[0x0f, 0x38, 0x03, 0xc1],             // phaddsw mm0, mm1
        &[0x0f, 0x38, 0x04, 0xc1],             // pmaddubsw mm0, mm1
        &[0x0f, 0x38, 0x05, 0xc1],             // phsubw mm0, mm1
        &[0x0f, 0x38, 0x07, 0xc1],             // phsubsw mm0, mm1
        &[0x0f, 0x38, 0x08, 0xc1],             // psignb mm0, mm1
        &[0x0f, 0x38, 0x0b, 0xc1],             // pmulhrsw mm0, mm1
    ];
    for code in reg_ops {
        let f = ir(code);
        assert!(f.guest_insts >= 1, "{code:02x?}");
    }
}

// ---- Mode::X86 (i386 / WoW64) ----

const PC32: u64 = 0x0040_1000;

fn cfg32(guest_base: u64) -> super::Cfg {
    super::Cfg {
        mxcsr_masks: crate::MXCSR_ALL_MASKED,
        x86: true,
        guest_base,
        ..super::Cfg::default()
    }
}

fn ir32_at(code: &[u8], pc: u64, guest_base: u64) -> Func {
    let f = super::build_cfg(code, pc, 64, cfg32(guest_base))
        .unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"));
    verify(&f).unwrap_or_else(|e| panic!("{code:02x?}: {e}\n{f}"));
    f
}

fn ir32(code: &[u8]) -> Func {
    ir32_at(code, PC32, 0)
}

fn text32(code: &[u8]) -> String {
    ir32(code).to_string()
}

#[test]
fn x86_stack_ops_use_esp_slot_never_rsp_or_sync_sp() {
    // push eax; push 0x12345678; pop ebx; pushad; popad; pushfd; popfd; leave; enter 8, 0
    let code = [
        0x50, 0x68, 0x78, 0x56, 0x34, 0x12, 0x5b, 0x60, 0x61, 0x9c, 0x9d, 0xc9, 0xc8, 0x08, 0x00,
        0x00,
    ];
    let f = ir32(&code);
    assert_eq!(f.guest_insts, 9);
    let t = f.to_string();
    assert!(!t.contains("sync_sp"), "{t}");
    assert!(!t.contains("rsp"), "{t}");
    assert!(t.contains("r12="), "{t}");
    // 4-byte pushes as 32-bit stores, 32-bit ESP arithmetic.
    assert!(t.contains("sub.i32"), "{t}");
    assert!(!t.contains("store.i64"), "{t}");
}

#[test]
fn x86_call_ret_and_jumps_wrap_to_32_bits() {
    // call rel32 to 0x401000 + 5 + 0x10
    let f = ir32(&[0xe8, 0x10, 0x00, 0x00, 0x00]);
    match last_exit(&f) {
        ExitKind::CallDirect { target, ret_pc, .. } => {
            assert_eq!((target, ret_pc), (0x0040_1015, 0x0040_1005));
        }
        k => panic!("{k:?}"),
    }
    // call rel32 that wraps below 0: from 0x10, call -0x20 → 0xfffffff5
    let f = ir32_at(&[0xe8, 0xe0, 0xff, 0xff, 0xff], 0x10, 0);
    match last_exit(&f) {
        ExitKind::CallDirect { target, .. } => assert_eq!(target, 0xffff_fff5),
        k => panic!("{k:?}"),
    }
    // call dword [eax]; call ecx
    for code in [&[0xff, 0x10][..], &[0xff, 0xd1]] {
        let f = ir32(code);
        assert!(
            matches!(last_exit(&f), ExitKind::CallIndirect { .. }),
            "{f}"
        );
    }
    // ret 8
    let t = text32(&[0xc2, 0x08, 0x00]);
    assert!(t.contains("ret_guest"), "{t}");
    assert!(t.contains("load.i32"), "{t}");
    // jmp rel32 backwards, jmp eax, jmp [eax*4+0x402000]
    let f = ir32(&[0xe9, 0xfb, 0xff, 0xff, 0xff]);
    assert!(
        matches!(
            last_exit(&f),
            ExitKind::Direct {
                target: PC32,
                backedge: true
            }
        ),
        "{f}"
    );
    for code in [
        &[0xff, 0xe0][..],
        &[0xff, 0x24, 0x85, 0x00, 0x20, 0x40, 0x00],
    ] {
        let f = ir32(code);
        assert!(matches!(last_exit(&f), ExitKind::Indirect(_)), "{f}");
    }
    // jecxz +0; loop -2 use ECX
    for code in [&[0xe3, 0x00][..], &[0xe2, 0xfe]] {
        let t = text32(code);
        assert!(t.contains("exit_direct"), "{t}");
    }
    // 67h jcxz and 67h loop/loope/loopne count CX.
    for code in [
        &[0x67, 0xe3, 0x00][..],
        &[0x67, 0xe2, 0x00],
        &[0x67, 0xe1, 0x00],
        &[0x67, 0xe0, 0x00],
    ] {
        let t = text32(code);
        assert!(t.contains("exit_direct"), "{t}");
    }
}

#[test]
fn x86_addresses_wrap_and_fs_reads_add_the_teb_base() {
    // mov eax, fs:[0x18]; mov ecx, fs:[0x30]
    let t = text32(&[
        0x64, 0xa1, 0x18, 0x00, 0x00, 0x00, 0x64, 0x8b, 0x0d, 0x30, 0x00, 0x00, 0x00,
    ]);
    assert!(t.contains("read_host.fsbase"), "{t}");
    assert!(t.contains("trunc.i32"), "{t}");
    // mov eax, [ebx+ecx*4-4]: 32-bit wrap
    let t = text32(&[0x8b, 0x44, 0x8b, 0xfc]);
    assert!(t.contains("trunc.i32"), "{t}");
    // 67h: mov eax, [bx+si] wraps at 64 KiB.
    let t = text32(&[0x67, 0x8b, 0x00]);
    assert!(t.contains("trunc.i16"), "{t}");
    // A guest base is added to every access, not to LEA.
    let t = ir32_at(&[0x8b, 0x03], PC32, 0x80_0000_0000).to_string();
    assert!(t.contains("0x8000000000"), "{t}");
    let t = ir32_at(&[0x8d, 0x03], PC32, 0x80_0000_0000).to_string();
    assert!(!t.contains("0x8000000000"), "{t}");
}

#[test]
fn x86_wow64_bridge_and_breakpoint_traps() {
    for (code, want) in [
        ([0xcd, 0x2e], TrapKind::Wow64Syscall),
        ([0xcd, 0x2f], TrapKind::Wow64UnixCall),
        ([0xcd, 0x03], TrapKind::Breakpoint),
    ] {
        match last_exit(&ir32(&code)) {
            ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (want, PC32 + 2)),
            k => panic!("{k:?}"),
        }
    }
    match last_exit(&ir32(&[0xcc])) {
        ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (TrapKind::Breakpoint, PC32 + 1)),
        k => panic!("{k:?}"),
    }
    // In 64-bit mode `int 0x2e` stays #GP.
    match last_exit(&ir(&[0xcd, 0x2e])) {
        ExitKind::Trap { kind, .. } => assert_eq!(kind, TrapKind::Protection),
        k => panic!("{k:?}"),
    }
    // The published bop bytes decode as the trap followed by `ret`.
    let f = ir32(&crate::state::WOW64_BOP_CODE);
    assert_eq!(f.guest_insts, 1);
}

#[test]
fn x86_rep_strings_inline_without_guest_base_and_step_with_one() {
    // rep movsd
    let f = ir32(&[0xf3, 0xa5]);
    assert!(matches!(last_exit(&f), ExitKind::RepString { .. }), "{f}");
    let f = ir32_at(&[0xf3, 0xa5], PC32, 0x80_0000_0000);
    assert!(!matches!(last_exit(&f), ExitKind::RepString { .. }), "{f}");
    // movsb; stosd; lodsw; cmpsb; scasd; repne scasb
    for code in [
        &[0xa4][..],
        &[0xab],
        &[0x66, 0xad],
        &[0xa6],
        &[0xaf],
        &[0xf2, 0xae],
        &[0xf3, 0xaa],
    ] {
        ir32(code);
        ir32_at(code, PC32, 0x80_0000_0000);
    }
    // 16-bit SI/DI (67h) and FS overrides are not guessed.
    for code in [&[0x67, 0xa4][..], &[0x64, 0xa4]] {
        assert!(matches!(
            super::build_cfg(code, PC32, 64, cfg32(0)),
            Err(Error::Unsupported { .. })
        ));
    }
}

#[test]
fn x86_every_family_builds_and_verifies() {
    let cases: &[&[u8]] = &[
        &[0x40, 0x4b],                                           // inc eax; dec ebx
        &[0x93, 0x99, 0x98, 0x66, 0x98],                         // xchg eax, ebx; cdq; cwde; cbw
        &[0x66, 0x99],                                           // cwd
        &[0x9f, 0x9e],                                           // lahf; sahf
        &[0xd6],                                                 // salc
        &[0xd7],                                                 // xlatb
        &[0x0f, 0xc8],                                           // bswap eax
        &[0x0f, 0xc7, 0x0e],                                     // cmpxchg8b [esi]
        &[0xf0, 0x0f, 0xc7, 0x0e],                               // lock cmpxchg8b [esi]
        &[0x0f, 0xbc, 0xc3, 0x0f, 0xbd, 0xc3],                   // bsf; bsr
        &[0x0f, 0xa3, 0xd8, 0x0f, 0xab, 0x03],                   // bt eax, ebx; bts [ebx], eax
        &[0x0f, 0xa4, 0xd8, 0x04, 0x0f, 0xad, 0xd8],             // shld; shrd cl
        &[0xf7, 0xf3, 0xf7, 0xfb],                               // div ebx; idiv ebx
        &[0xf6, 0xf3, 0x66, 0xf7, 0xfb],                         // div bl; idiv bx
        &[0xf7, 0xe3, 0x0f, 0xaf, 0xc3, 0x6b, 0xc3, 0x07],       // mul; imul r,r; imul r,r,i
        &[0x27, 0x2f, 0x37, 0x3f],                               // daa; das; aaa; aas
        &[0xd4, 0x0a, 0xd5, 0x0a],                               // aam; aad
        &[0xd4, 0x00],                                           // aam 0 → #DE
        &[0xce],                                                 // into
        &[0x66, 0x8c, 0xc8, 0x8c, 0xd8],                         // mov ax, cs; mov eax, ds
        &[0x8e, 0xd8, 0x8e, 0xe0, 0x0e, 0x1e, 0x07], // mov ds, ax; mov fs, ax; push cs; push ds; pop es
        &[0x63, 0xc3],                               // arpl bx, ax
        &[0x66, 0x60, 0x66, 0x61],                   // pushaw; popaw
        &[0xcf],                                     // iretd
        &[0x0f, 0xa2],                               // cpuid
        &[0x0f, 0x31],                               // rdtsc
        &[0xd9, 0x03, 0xdc, 0x0b, 0xdd, 0x1b], // fld dword [ebx]; fmul qword [ebx]; fstp qword [ebx]
        &[0xdb, 0x2b, 0xd9, 0xe8, 0xde, 0xc1], // fld tbyte [ebx]; fld1; faddp
        &[0x0f, 0x6f, 0x03, 0x0f, 0xfe, 0xc1, 0x0f, 0x7f, 0x03], // MMX movq/paddd/movq
        &[0x66, 0x0f, 0x6f, 0x03, 0x66, 0x0f, 0xfe, 0xc1], // SSE2 movdqa; paddd
        &[0xf2, 0x0f, 0x59, 0x03, 0xf2, 0x0f, 0x58, 0xc1], // mulsd xmm0, [ebx]; addsd
        &[0x0f, 0xae, 0x03, 0x0f, 0xae, 0x0b], // fxsave [ebx]; fxrstor [ebx]
        &[0x0f, 0xae, 0x13, 0x0f, 0xae, 0x1b], // ldmxcsr; stmxcsr
        &[0x0f, 0xb1, 0x0b, 0xf0, 0x0f, 0xc1, 0x03], // cmpxchg [ebx], ecx; lock xadd
    ];
    for c in cases {
        let f = ir32(c);
        assert!(f.guest_insts >= 1, "{c:02x?}");
    }
    // Legacy forms Armor doesn't translate fail cleanly.
    for c in [&[0x62, 0x03][..], &[0xc5, 0x03], &[0xc4, 0x03]] {
        assert!(
            matches!(
                super::build_cfg(c, PC32, 64, cfg32(0)),
                Err(Error::Unsupported { .. })
            ),
            "{c:02x?}"
        );
    }
}

#[test]
fn x86_fxsave_touches_only_xmm0_to_7() {
    let f = ir32(&[0x0f, 0xae, 0x03]);
    let stores = f
        .insts
        .iter()
        .filter(|d| matches!(d.op, crate::ir::Op::Store { .. }) && d.ty == crate::ir::Ty::Unit)
        .count();
    let f64 = ir(&[0x0f, 0xae, 0x03]);
    let stores64 = f64
        .insts
        .iter()
        .filter(|d| matches!(d.op, crate::ir::Op::Store { .. }) && d.ty == crate::ir::Ty::Unit)
        .count();
    assert_eq!(stores64 - stores, 8);
}

#[test]
fn x86_cfg_dag_follows_rel32_jumps() {
    // test eax, eax; jz +2; inc eax; inc eax; jmp +0; ret
    let code = [
        0x85, 0xc0, 0x74, 0x01, 0x40, 0x40, 0xe9, 0x00, 0x00, 0x00, 0x00, 0xc3,
    ];
    let f = ir32(&code);
    assert!(f.blocks.len() > 2, "{f}");
    assert!(matches!(last_exit(&f), ExitKind::Ret(_)), "{f}");
}

#[test]
fn x64_syscall_and_x86_linux_syscall_traps() {
    // Mode::X64 `syscall` (`0f 05`) always translates to `TrapKind::Syscall` at `next_ip`,
    // writes RCX = next_ip and R11 = RFLAGS, and terminates the region.
    let f = ir(&[0x0f, 0x05, 0x41, 0x51, 0x9c]);
    assert_eq!(f.guest_insts, 1);
    match last_exit(&f) {
        ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (TrapKind::Syscall, PC + 2)),
        k => panic!("{k:?}"),
    }
    let exit_state = match f.blocks.last().unwrap().term.as_ref().unwrap() {
        Term::Exit { state, .. } => state,
        t => panic!("{t:?}"),
    };
    assert!(exit_state.gpr[1].is_some(), "SYSCALL must write RCX");
    assert!(exit_state.gpr[11].is_some(), "SYSCALL must write R11");
    assert!(exit_state.flags.is_some(), "SYSCALL must materialize flags");

    // Mode::X86 `0f 05` stays unsupported (Intel 32-bit compatibility mode #UD).
    assert!(matches!(
        super::build_cfg(&[0x0f, 0x05], PC32, 64, cfg32(0)),
        Err(Error::Unsupported { .. })
    ));

    // Mode::X86 default (`linux_syscall = false`): `int 0x80` is #GP, `sysenter` unsupported.
    match last_exit(&ir32(&[0xcd, 0x80])) {
        ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (TrapKind::Protection, PC32)),
        k => panic!("{k:?}"),
    }
    assert!(matches!(
        super::build_cfg(&[0x0f, 0x34], PC32, 64, cfg32(0)),
        Err(Error::Unsupported { .. })
    ));

    // Mode::X86 with `linux_syscall = true`: `int 0x80` and `sysenter` translate to Linux traps.
    let mut s = super::Scratch {
        linux_syscall: true,
        ..Default::default()
    };
    for (code, want) in [
        ([0xcd, 0x80], TrapKind::LinuxInt80),
        ([0x0f, 0x34], TrapKind::LinuxSysenter),
    ] {
        let f = super::build_cfg_in(&mut s, &code, PC32, 64, cfg32(0)).unwrap();
        assert_eq!(f.guest_insts, 1);
        match last_exit(&f) {
            ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (want, PC32 + 2)),
            k => panic!("{k:?}"),
        }
    }

    // Mode::X64 with `linux_syscall = true`: `int 0x80` stays #GP, `sysenter` stays unsupported.
    let f = super::build_cfg_in(
        &mut s,
        &[0xcd, 0x80],
        PC,
        64,
        super::Cfg {
            mxcsr_masks: crate::MXCSR_ALL_MASKED,
            ..Default::default()
        },
    )
    .unwrap();
    match last_exit(&f) {
        ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (TrapKind::Protection, PC)),
        k => panic!("{k:?}"),
    }
    assert!(matches!(
        super::build_cfg_in(
            &mut s,
            &[0x0f, 0x34],
            PC,
            64,
            super::Cfg {
                mxcsr_masks: crate::MXCSR_ALL_MASKED,
                ..Default::default()
            },
        ),
        Err(Error::Unsupported { .. })
    ));
}

#[test]
fn seg_query_leavew_and_adx_build_and_verify() {
    // x64 forms: VERR/VERW/LAR/LSL (reg & mem, 16/32/64-bit), LEAVEW, ADCX/ADOX (32/64 reg & mem).
    let x64_cases: &[(&str, &[u8])] = &[
        ("verr ax", &[0x0f, 0x00, 0xe0]),
        ("verr [rbx]", &[0x0f, 0x00, 0x23]),
        ("verw ax", &[0x0f, 0x00, 0xe8]),
        ("verw [rbx]", &[0x0f, 0x00, 0x2b]),
        ("lar ax, cx", &[0x66, 0x0f, 0x02, 0xc1]),
        ("lar eax, ecx", &[0x0f, 0x02, 0xc1]),
        ("lar rax, rcx", &[0x48, 0x0f, 0x02, 0xc1]),
        ("lar rax, [rbx]", &[0x48, 0x0f, 0x02, 0x03]),
        ("lsl ax, cx", &[0x66, 0x0f, 0x03, 0xc1]),
        ("lsl eax, ecx", &[0x0f, 0x03, 0xc1]),
        ("lsl rax, rcx", &[0x48, 0x0f, 0x03, 0xc1]),
        ("lsl eax, [rbx]", &[0x0f, 0x03, 0x03]),
        ("leavew", &[0x66, 0xc9]),
        ("adcx eax, ecx", &[0x66, 0x0f, 0x38, 0xf6, 0xc1]),
        ("adcx rax, rcx", &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1]),
        ("adcx rax, [rbx]", &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0x03]),
        ("adox eax, ecx", &[0xf3, 0x0f, 0x38, 0xf6, 0xc1]),
        ("adox rax, rcx", &[0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc1]),
        ("adox rax, [rbx]", &[0xf3, 0x48, 0x0f, 0x38, 0xf6, 0x03]),
    ];
    for (name, bytes) in x64_cases {
        let f = ir(bytes);
        assert_eq!(f.guest_insts, 1, "{name}");
    }

    // x86 forms.
    let x86_cases: &[(&str, &[u8])] = &[
        ("verr ax", &[0x0f, 0x00, 0xe0]),
        ("verw [ebx]", &[0x0f, 0x00, 0x2b]),
        ("lar ax, cx", &[0x66, 0x0f, 0x02, 0xc1]),
        ("lar eax, ecx", &[0x0f, 0x02, 0xc1]),
        ("lar eax, [ebx]", &[0x0f, 0x02, 0x03]),
        ("lsl ax, [ebx]", &[0x66, 0x0f, 0x03, 0x03]),
        ("lsl eax, ecx", &[0x0f, 0x03, 0xc1]),
        ("leavew", &[0x66, 0xc9]),
        ("adcx eax, ecx", &[0x66, 0x0f, 0x38, 0xf6, 0xc1]),
        ("adcx eax, [ebx]", &[0x66, 0x0f, 0x38, 0xf6, 0x03]),
        ("adox eax, ecx", &[0xf3, 0x0f, 0x38, 0xf6, 0xc1]),
        ("adox eax, [ebx]", &[0xf3, 0x0f, 0x38, 0xf6, 0x03]),
    ];
    for (name, bytes) in x86_cases {
        let f = ir32(bytes);
        assert_eq!(f.guest_insts, 1, "{name}");
    }
}

#[test]
fn linux_x64_sreg_and_iretq_frontend() {
    use crate::ir::{Op, Ty};
    use alloc::{vec, vec::Vec};
    let cfg64 = super::Cfg {
        mxcsr_masks: crate::MXCSR_ALL_MASKED,
        ..Default::default()
    };
    let build_linux = |code: &[u8]| {
        let mut s = super::Scratch {
            linux_syscall: true,
            ..Default::default()
        };
        let f = super::build_cfg_in(&mut s, code, PC, 64, cfg64)?;
        verify(&f).unwrap();
        Ok::<_, Error>(f)
    };

    // 1. Default (`linux_syscall = false`): all segment MOVs and IRETQ build cleanly too.
    for (name, bytes) in [
        ("mov eax, cs", &[0x8c, 0xc8][..]),
        ("mov [rax], cs", &[0x8c, 0x08][..]),
        ("mov ds, eax", &[0x8e, 0xd8][..]),
        ("mov ds, [rax]", &[0x8e, 0x18][..]),
        ("mov fs, eax", &[0x8e, 0xe0][..]),
        ("mov gs, [rax]", &[0x8e, 0x28][..]),
        ("iretq", &[0x48, 0xcf][..]),
    ] {
        let f = super::build_cfg(bytes, PC, 64, cfg64)
            .unwrap_or_else(|e| panic!("{name} should build with default options: {e:?}"));
        verify(&f).unwrap();
    }

    // 2. `linux_syscall = true` in Mode::X64:
    //    - `mov r/m, Sreg` with REX.W to memory still emits a 16-bit Store.
    let f = build_linux(&[0x48, 0x8c, 0x08]).unwrap(); // mov [rax], cs with REX.W
    assert_eq!(f.guest_insts, 1);
    let stores: Vec<_> = f
        .insts
        .iter()
        .filter_map(|d| match d.op {
            Op::Store { v, .. } => Some(f.ty(v)),
            _ => None,
        })
        .collect();
    assert_eq!(stores, vec![Ty::I16]);

    //    - `mov DS/ES/SS, [rax]` emits a 16-bit Load and records an I3 snapshot.
    for bytes in [
        &[0x8e, 0x18][..],       // mov ds, [rax]
        &[0x8e, 0x00][..],       // mov es, [rax]
        &[0x48, 0x8e, 0x10][..], // mov ss, [rax] with REX.W
    ] {
        let f = build_linux(bytes).unwrap();
        assert_eq!(f.guest_insts, 1);
        let loads: Vec<_> = f
            .insts
            .iter()
            .filter(|d| matches!(d.op, Op::Load { .. }))
            .map(|d| d.ty)
            .collect();
        assert_eq!(loads, vec![Ty::I16]);
        assert_eq!(f.snapshots.len(), 1);
    }

    //    - `iretd`, `iretw` in 64-bit mode stay Unsupported.
    for (name, bytes) in [("iretd", &[0xcf][..]), ("iretw", &[0x66, 0xcf][..])] {
        assert!(
            matches!(build_linux(bytes), Err(Error::Unsupported { .. })),
            "{name} should stay unsupported"
        );
    }

    //    - Invalid encodings (`mov cs, eax` = `8e c8`, `mov eax, sreg6` = `8c f0`, `8c f8`)
    //      decode as invalid opcodes -> #UD trap.
    for (name, bytes) in [
        ("mov cs, eax", &[0x8e, 0xc8][..]),
        ("mov eax, sreg6", &[0x8c, 0xf0][..]),
        ("mov eax, sreg7", &[0x8c, 0xf8][..]),
    ] {
        let f = build_linux(bytes).unwrap();
        match last_exit(&f) {
            ExitKind::Trap { kind, pc } => {
                assert_eq!((kind, pc), (TrapKind::InvalidOpcode, PC), "{name}")
            }
            k => panic!("{name}: {k:?}"),
        }
    }

    //    - `iretq` emits 5 I64 loads before SetDf/SetEflagsSys and ends with Indirect exit.
    let f = build_linux(&[0x48, 0xcf, 0x90]).unwrap();
    assert_eq!(f.guest_insts, 1);
    assert!(matches!(last_exit(&f), ExitKind::Indirect(_)), "{f}");
    let load_positions: Vec<usize> = f.blocks[0]
        .insts
        .iter()
        .enumerate()
        .filter(|(_, v)| matches!(f.op(**v), Op::Load { .. }))
        .map(|(idx, v)| {
            assert_eq!(f.ty(*v), Ty::I64);
            idx
        })
        .collect();
    assert_eq!(load_positions.len(), 5, "iretq must load all 5 qwords");
    let first_flag_write = f.blocks[0]
        .insts
        .iter()
        .position(|v| matches!(f.op(*v), Op::SetDf(_) | Op::SetEflagsSys(_)))
        .expect("iretq must write DF and eflags_sys");
    assert!(
        *load_positions.last().unwrap() < first_flag_write,
        "all 5 iretq loads must precede DF/eflags_sys commits"
    );

    //    - `iretq` inside a DAG terminates its arm cleanly (discover_cfg stops at Iretq).
    // test eax, eax; jz +7; mov ds, eax; mov es, eax; iretq; ret
    let dag = [
        0x85, 0xc0, 0x74, 0x06, 0x8e, 0xd8, 0x8e, 0xc0, 0x48, 0xcf, 0xc3,
    ];
    let f = build_linux(&dag).unwrap();
    assert!(f.blocks.len() >= 3, "{f}");
    assert!(
        f.blocks.iter().any(|b| matches!(
            b.term,
            Some(Term::Exit {
                kind: ExitKind::Indirect(_),
                ..
            })
        )),
        "iretq arm should exit indirectly:\n{f}"
    );
    assert!(
        f.blocks.iter().any(|b| matches!(
            b.term,
            Some(Term::Exit {
                kind: ExitKind::Ret(_),
                ..
            })
        )),
        "fast-path arm should exit via Ret:\n{f}"
    );
}

/// `(store value, its defining op)` for every guest `Op::Store` in `f`, in
/// creation order.
fn guest_stores(f: &Func) -> alloc::vec::Vec<(crate::ir::Value, crate::ir::Op)> {
    let mut out = alloc::vec::Vec::new();
    for b in &f.blocks {
        for &v in &b.insts {
            if let crate::ir::Op::Store { v: val, .. } = f.op(v) {
                out.push((val, f.op(val)));
            }
        }
    }
    out
}

/// Every guest `Op::Load` value in `f`, in creation order.
fn guest_loads(f: &Func) -> alloc::vec::Vec<crate::ir::Value> {
    let mut out = alloc::vec::Vec::new();
    for b in &f.blocks {
        for &v in &b.insts {
            if matches!(f.op(v), crate::ir::Op::Load { .. }) {
                out.push(v);
            }
        }
    }
    out
}

fn is_f64_to_i64(op: crate::ir::Op) -> bool {
    matches!(
        op,
        crate::ir::Op::X87Un {
            op: crate::ir::X87UnOp::F64ToI64 { .. },
            ..
        }
    )
}

/// `fild m64` → `fistp m64` stores the loaded integer itself (an `f64` holds
/// only 53 bits): Delphi/FastCode `Move`, GCC i686 `__atomic_load_8`, .NET.
#[test]
fn x87_fild_fistp_m64_stores_the_exact_integer() {
    #[rustfmt::skip]
    let plain = [
        0xdf, 0x2b,             // fild qword [rbx]
        0xdf, 0x7b, 0x08,       // fistp qword [rbx+8]
    ];
    let f = ir(&plain);
    let loads = guest_loads(&f);
    let stores = guest_stores(&f);
    assert_eq!((loads.len(), stores.len()), (1, 1), "{f}");
    assert_eq!(
        stores[0].0, loads[0],
        "fistp m64 must store the fild'd i64\n{f}"
    );

    // fisttp m64 too.
    let f = ir(&[0xdf, 0x2b, 0xdd, 0x4b, 0x08]); // fild qword [rbx]; fisttp qword [rbx+8]
    assert_eq!(guest_stores(&f)[0].0, guest_loads(&f)[0], "{f}");

    // Delphi 9..16-byte Move: two pushes, two pops in LIFO order.
    #[rustfmt::skip]
    let mv = [
        0xdf, 0x2b,             // fild qword [rbx]
        0xdf, 0x6b, 0x08,       // fild qword [rbx+8]
        0xdf, 0x7a, 0x08,       // fistp qword [rdx+8]
        0xdf, 0x3a,             // fistp qword [rdx]
    ];
    let f = ir(&mv);
    let loads = guest_loads(&f);
    let stores = guest_stores(&f);
    assert_eq!(stores[0].0, loads[1], "{f}");
    assert_eq!(stores[1].0, loads[0], "{f}");
}

#[test]
fn x87_int64_shadow_follows_fxch_and_copies() {
    #[rustfmt::skip]
    let swap = [
        0xdf, 0x2b,             // fild qword [rbx]       (a)
        0xdf, 0x6b, 0x10,       // fild qword [rbx+0x10]  (b)
        0xd9, 0xc9,             // fxch st1               st0 = a, st1 = b
        0xdf, 0x7b, 0x08,       // fistp qword [rbx+8]    a
        0xdf, 0x7b, 0x18,       // fistp qword [rbx+0x18] b
    ];
    let f = ir(&swap);
    let loads = guest_loads(&f);
    let stores = guest_stores(&f);
    assert_eq!(stores[0].0, loads[0], "{f}");
    assert_eq!(stores[1].0, loads[1], "{f}");

    // `fld st0` copies the exact value (x87 registers hold 64-bit mantissas).
    #[rustfmt::skip]
    let dup = [
        0xdf, 0x2b,             // fild qword [rbx]
        0xd9, 0xc0,             // fld st0
        0xdf, 0x7b, 0x08,       // fistp qword [rbx+8]
        0xdf, 0x7b, 0x10,       // fistp qword [rbx+0x10]
    ];
    let f = ir(&dup);
    let loads = guest_loads(&f);
    for (v, _) in guest_stores(&f) {
        assert_eq!(v, loads[0], "{f}");
    }
}

/// Anything that computes a new value for the slot drops the shadow: the
/// store converts the (reduced-precision) `f64` again.
#[test]
fn x87_int64_shadow_dies_on_arithmetic_and_memory_round_trips() {
    #[rustfmt::skip]
    let cases: &[&[u8]] = &[
        // fild; fadd st0, st0; fistp
        &[0xdf, 0x2b, 0xd8, 0xc0, 0xdf, 0x7b, 0x08],
        // fild; fadd qword [rbx+0x10]; fistp
        &[0xdf, 0x2b, 0xdc, 0x43, 0x10, 0xdf, 0x7b, 0x08],
        // fild; fchs; fchs; fistp
        &[0xdf, 0x2b, 0xd9, 0xe0, 0xd9, 0xe0, 0xdf, 0x7b, 0x08],
        // fild; frndint; fistp (a new value even though x87 keeps integers)
        &[0xdf, 0x2b, 0xd9, 0xfc, 0xdf, 0x7b, 0x08],
        // fild; fstp qword [rbx+0x10]; fld qword [rbx+0x10]; fistp (m64fp rounds)
        &[0xdf, 0x2b, 0xdd, 0x5b, 0x10, 0xdd, 0x43, 0x10, 0xdf, 0x7b, 0x08],
    ];
    for code in cases {
        let f = ir(code);
        let (val, op) = *guest_stores(&f).last().unwrap();
        assert!(
            is_f64_to_i64(op),
            "{code:02x?}: stale int64 shadow stored {val}\n{f}"
        );
    }

    // Arithmetic on the other slot leaves this one's shadow intact.
    #[rustfmt::skip]
    let other = [
        0xdf, 0x2b,             // fild qword [rbx]       (a)
        0xdf, 0x6b, 0x10,       // fild qword [rbx+0x10]  (b)
        0xd8, 0xc0,             // fadd st0, st0          (2b)
        0xd9, 0xc9,             // fxch st1               st0 = a
        0xdf, 0x7b, 0x08,       // fistp qword [rbx+8]    a: exact
        0xdf, 0x7b, 0x18,       // fistp qword [rbx+0x18] 2b: converted
    ];
    let f = ir(&other);
    let loads = guest_loads(&f);
    let stores = guest_stores(&f);
    assert_eq!(stores[0].0, loads[0], "{f}");
    assert!(is_f64_to_i64(stores[1].1), "{f}");

    // Smaller integer stores still convert (an `f64` holds every m16/m32 exactly).
    let f = ir(&[0xdf, 0x2b, 0xdb, 0x5b, 0x08]); // fild qword [rbx]; fistp dword [rbx+8]
    assert!(
        !guest_stores(&f)
            .iter()
            .any(|&(v, _)| guest_loads(&f).contains(&v)),
        "{f}"
    );
}

// ---- Mode::X86 x87 homes (`Cfg::x87_top`) ----

fn ir32_pinned(code: &[u8], top: u8) -> Func {
    let cfg = super::Cfg {
        x87_top: Some(top),
        ..cfg32(0)
    };
    let f = super::build_cfg(code, PC32, 64, cfg).unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"));
    verify(&f).unwrap_or_else(|e| panic!("{code:02x?}: {e}\n{f}"));
    f
}

fn x87_memory_ops(f: &Func) -> usize {
    f.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|&&v| {
            matches!(
                f.op(v),
                crate::ir::Op::GetX87St(_) | crate::ir::Op::SetX87St { .. }
            )
        })
        .count()
}

#[test]
fn x87_pinned_slots_live_in_homes_by_physical_index() {
    // fld qword [ebx]; fadd st0, st1; fstp qword [edx]
    let code = [0xdd, 0x03, 0xd8, 0xc1, 0xdd, 0x1a];
    let f = ir32_pinned(&code, 3);
    assert_eq!((f.x87_top, f.x87_guard), (Some(3), true), "{f}");
    assert_eq!(x87_memory_ops(&f), 0, "{f}");
    // `ST(1)` at entry is physical slot 3 (`TOP` 3): read from its home.
    let homes: alloc::vec::Vec<u8> = f
        .insts
        .iter()
        .filter_map(|i| match i.op {
            crate::ir::Op::GetX87Home(p) => Some(p),
            _ => None,
        })
        .collect();
    assert_eq!(homes, [3], "{f}");
    // The pushed slot (physical 2) is written back to its home at the exit.
    let Some(Term::Exit { state, .. }) = &f.blocks.last().unwrap().term else {
        panic!("{f}");
    };
    let written: alloc::vec::Vec<usize> = (0..8).filter(|&p| state.x87[p].is_some()).collect();
    assert_eq!(written, [2], "{f}");
    // Without a known `TOP` the same code goes through `CpuState`.
    let g = ir32(&code);
    assert!(g.x87_top.is_none() && x87_memory_ops(&g) > 0, "{g}");
    assert!(
        g.insts
            .iter()
            .all(|i| !matches!(i.op, crate::ir::Op::GetX87Home(_)))
    );
}

#[test]
fn x87_pinned_mmx_and_fninit_need_no_guard() {
    // movq mm0, [eax]; paddd mm0, mm0; movq [eax], mm0; emms
    let mmx = [
        0x0f, 0x6f, 0x00, 0x0f, 0xfe, 0xc0, 0x0f, 0x7f, 0x00, 0x0f, 0x77,
    ];
    let f = ir32_pinned(&mmx, 5);
    assert_eq!(x87_memory_ops(&f), 0, "{f}");
    assert!(!f.x87_guard, "MMX registers are physical slots\n{f}");
    // fninit; fld1; fstp qword [eax]: `TOP` is 0 after `fninit` whatever it was.
    let f = ir32_pinned(&[0xdb, 0xe3, 0xd9, 0xe8, 0xdd, 0x18], 5);
    assert_eq!(x87_memory_ops(&f), 0, "{f}");
}

#[test]
fn x87_pinned_join_of_different_depths_falls_back_to_cpustate() {
    // test eax, eax; jz +2; fld1; fstp... the arms leave different stack depths.
    #[rustfmt::skip]
    let code = [
        0x85, 0xc0,             // test eax, eax
        0x74, 0x02,             // jz +2
        0xd9, 0xe8,             // fld1
        0xd9, 0xee,             // fldz
        0xdd, 0x1a,             // fstp qword [edx]
    ];
    let mut s = super::Scratch::default();
    let cfg = super::Cfg {
        x87_top: Some(0),
        ..cfg32(0)
    };
    let _ = super::build_cfg_in(&mut s, &code, PC32, 64, cfg);
    assert!(s.x87_pin_failed);
    // `translate` retries with a dynamic `TOP` and compiles.
    let opts = crate::Options {
        mode: crate::Mode::X86,
        x87_top: Some(0),
        ..crate::Options::default()
    };
    crate::translate(&code, PC32, &opts).unwrap();
}

#[test]
fn x87_pinned_back_edge_that_moves_top_is_flagged() {
    // L: fld1; dec ecx; jnz L   (one more value per iteration)
    let code = [0xd9, 0xe8, 0x49, 0x75, 0xfb];
    let f = ir32_pinned(&code, 0);
    assert!(f.x87_guard && f.x87_top_moves, "{f}");
    // fld1; fstp st0 keeps the depth: an in-region loop stays possible.
    let f = ir32_pinned(&[0xd9, 0xe8, 0xdd, 0xd8, 0x49, 0x75, 0xf9], 0);
    assert!(!f.x87_top_moves, "{f}");
}

#[test]
fn entry_flags_live_is_one_hop_and_fault_safe() {
    use crate::ir::FlagSet;
    // 1. Overwrites all 6 flags before any read or memory access: `entry_flags_live == 0`.
    let f = ir(&[0x31, 0xc0, 0xc3]); // xor eax, eax; ret
    assert_eq!(f.entry_flags_live, 0);

    // 2. Partial flag write (`inc rax`) preserves CF on exit -> `CF` stays live (`0x01`).
    let f = ir(&[0x48, 0xff, 0xc0, 0xc3]); // inc rax; ret
    assert_eq!(f.entry_flags_live, FlagSet::CF.0);

    // 3. Faulting load before `xor eax, eax` requires full pre-instruction RFLAGS (I3).
    let f = ir(&[0x8b, 0x01, 0x31, 0xc0, 0xc3]); // mov eax, [rcx]; xor eax, eax; ret
    assert_eq!(f.entry_flags_live, FlagSet::ALL.0);

    // 4. 1-hop purity: even when external `target_flags` narrows an exit to `0`,
    //    a region that does NOT overwrite flags itself (`mov eax, 1; jmp target`)
    //    must still report `entry_flags_live == 0x3f` (zero 2-hop transitive chains).
    let mut s = super::Scratch::default();
    let cfg = super::Cfg {
        mxcsr_masks: crate::MXCSR_ALL_MASKED,
        cpu_count: 1,
        ..super::Cfg::default()
    };
    let ctx = super::BuildCtx {
        target_flags: &|_| FlagSet(0),
        fetch_span: None,
        is_compiled: None,
    };
    // mov eax, 1; jmp +0x2000
    let code = [0xb8, 0x01, 0x00, 0x00, 0x00, 0xe9, 0x00, 0x20, 0x00, 0x00];
    let f = super::build_cfg_with_in(&mut s, &code, PC, 64, cfg, &ctx).unwrap();
    assert_eq!(f.entry_flags_live, FlagSet::ALL.0);
    assert_eq!(f.flag_dep_targets, alloc::vec![(PC + 10 + 0x2000, 0)]);
}

#[test]
fn superblock_chains_forward_and_backward_jmps_with_guardrails() {
    use crate::ir::FlagSet;
    let base = 0x1_0000_0000u64;
    let pc0 = base + 0x4000;
    let pc_fwd = base + 0x6000; // +0x2000 (> MAX_FORWARD_SPAN)
    let pc_bwd = base + 0x2000; // -0x2000 (< pc0!)

    // Span 0 at pc0: mov eax, 10; jmp pc_fwd
    let rel1 = (pc_fwd as i64 - (pc0 as i64 + 10)) as i32;
    let mut span0 = alloc::vec![0xb8, 10, 0, 0, 0, 0xe9];
    span0.extend_from_slice(&rel1.to_le_bytes());

    // Span 1 at pc_fwd: add eax, 20; jmp pc_bwd
    let rel2 = (pc_bwd as i64 - (pc_fwd as i64 + 8)) as i32;
    let mut span1 = alloc::vec![0x83, 0xc0, 20, 0xe9];
    span1.extend_from_slice(&rel2.to_le_bytes());

    // Span 2 at pc_bwd: add eax, 12; ret
    let span2 = [0x83u8, 0xc0, 12, 0xc3];

    let fetch = |target: u64, dst: &mut [u8]| -> usize {
        let src: &[u8] = if target == pc_fwd {
            &span1
        } else if target == pc_bwd {
            &span2
        } else {
            return 0;
        };
        let n = src.len().min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
        n
    };
    let mut scratch = crate::Scratch::new();
    let ctx = crate::CompileCtx {
        target_flags: &|_| FlagSet::ALL,
        fetch_span: Some(&fetch),
        read_ro: None,
        is_compiled: None,
    };
    let opts_no_fuel = crate::Options {
        fuel_poll: false,
        ..crate::Options::default()
    };
    let c = crate::translate_probed_with(
        &mut scratch,
        &span0,
        pc0,
        &opts_no_fuel,
        &|_| false,
        &crate::policy::PolicyHints::EMPTY,
        &ctx,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(c.guest_len, span0.len() as u64);
    assert_eq!(c.extra_spans.len, 2);
    assert_eq!(c.extra_spans.as_slice()[0], (pc_fwd, span1.len() as u16));
    assert_eq!(c.extra_spans.as_slice()[1], (pc_bwd, span2.len() as u16));
    assert_eq!(c.guest_insts, 6);
    assert!(!c.skip_l1_poll, "superblocks never set skip_l1_poll");
    assert!(c.pcs.iter().any(|&(_, p)| p == pc_bwd));

    // With `fuel_poll: true`, forward extra spans still chain while backward
    // `JMP`s remain explicit back-edge exits so fuel cannot be bypassed.
    let c_fuel = crate::translate_probed_with(
        &mut scratch,
        &span0,
        pc0,
        &crate::Options::default(),
        &|_| false,
        &crate::policy::PolicyHints::EMPTY,
        &ctx,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(c_fuel.extra_spans.len, 1);
    assert_eq!(
        c_fuel.extra_spans.as_slice()[0],
        (pc_fwd, span1.len() as u16)
    );
}

#[test]
fn superblock_hot_bytes_cap_falls_back_to_span0() {
    use crate::ir::FlagSet;
    let base = 0x1_0000_0000u64;
    let pc0 = base + 0x4000;
    let pc_fwd = base + 0x6000;

    // Span 0: `mov eax, 1; jmp pc_fwd`
    let rel = (pc_fwd as i64 - (pc0 as i64 + 10)) as i32;
    let mut span0 = alloc::vec![0xb8, 1, 0, 0, 0, 0xe9];
    span0.extend_from_slice(&rel.to_le_bytes());

    // Span 1: 45 heavy `div rbx` / `vpermd` / `cmpxchg16b` ops that compile > 2048 hot bytes.
    // `idiv rbx` (`48 f7 fb`, 3 bytes) emits ~14 ARM64 insns (56 B) each: 45 × 56 B > 2048 B.
    let mut span1 = alloc::vec::Vec::new();
    for _ in 0..45 {
        span1.extend_from_slice(&[0x48, 0xf7, 0xfb]);
    }
    span1.push(0xc3);

    let fetch = |target: u64, dst: &mut [u8]| -> usize {
        if target != pc_fwd {
            return 0;
        }
        let n = span1.len().min(dst.len());
        dst[..n].copy_from_slice(&span1[..n]);
        n
    };
    let mut scratch = crate::Scratch::new();
    let ctx = crate::CompileCtx {
        target_flags: &|_| FlagSet::ALL,
        fetch_span: Some(&fetch),
        read_ro: None,
        is_compiled: None,
    };
    let opts = crate::Options {
        fuel_poll: false,
        ..crate::Options::default()
    };
    let c = crate::translate_probed_with(
        &mut scratch,
        &span0,
        pc0,
        &opts,
        &|_| false,
        &crate::policy::PolicyHints::EMPTY,
        &ctx,
        &mut |_| {},
    )
    .unwrap();
    assert!(
        c.extra_spans.is_empty(),
        "superblock exceeding MAX_SUPERBLOCK_HOT_BYTES ({}) must fall back to Span 0 (got hot={})",
        crate::ir::MAX_SUPERBLOCK_HOT_BYTES,
        c.hot()
    );
    assert_eq!(c.guest_insts, 2);
}

#[test]
fn i386_inner_loop_compiles_without_spills_under_cfg_limit_8() {
    // 32-bit inner loop with an internal diamond + scalar RMW (Mode::X86):
    // top: mov ecx, [0x40d060 + edx*4]; test cl, 1; je skip; add ebx, ecx; skip: add edx, 1; cmp edx, 4096; jne top
    #[rustfmt::skip]
    let code = [
        0x8b, 0x0c, 0x95, 0x60, 0xd0, 0x40, 0x00, // mov ecx, [0x40d060 + edx*4]
        0xf6, 0xc1, 0x01,                         // test cl, 1
        0x74, 0x02,                               // je +2
        0x01, 0xcb,                               // add ebx, ecx
        0x83, 0xc2, 0x01,                         // add edx, 1
        0x81, 0xfa, 0x00, 0x10, 0x00, 0x00,       // cmp edx, 4096
        0x75, 0xe7,                               // jne top
        0xc3,                                     // ret
    ];
    let opts = crate::Options {
        mode: crate::Mode::X86,
        policy: crate::policy::Policy::Proven,
        fuel_poll: false,
        in_region_loops: true,
        wrap_guard: true,
        ..crate::Options::default()
    };
    let mut scratch = crate::Scratch::new();
    let c = crate::translate_probed(
        &mut scratch,
        &code,
        0x408200,
        &opts,
        &|_| false,
        &crate::policy::PolicyHints::EMPTY,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(c.spills, 0, "i386 inner loop must have 0 spills");
    assert!(
        c.hot() <= 256,
        "i386 inner loop hot code should stay compact (got {} B)",
        c.hot()
    );
}

#[test]
fn privileged_ops_distinguished_from_user_gp_and_str_clwb_ud() {
    let cfg64 = super::Cfg {
        mxcsr_masks: crate::MXCSR_ALL_MASKED,
        ..Default::default()
    };
    let build64 = |bytes: &[u8]| super::build_cfg(bytes, PC, 64, cfg64).unwrap();

    // Ring-0 privileged instructions -> TrapKind::Privileged (Windows STATUS_PRIVILEGED_INSTRUCTION).
    for (name, bytes) in [
        ("hlt", &[0xf4][..]),
        ("cli", &[0xfa][..]),
        ("sti", &[0xfb][..]),
        ("in al, dx", &[0xec][..]),
        ("out dx, al", &[0xee][..]),
        ("rdmsr", &[0x0f, 0x32][..]),
        ("rdpmc", &[0x0f, 0x33][..]),
        ("mov rax, cr0", &[0x0f, 0x20, 0xc0][..]),
        ("mov rax, dr0", &[0x0f, 0x21, 0xc0][..]),
        ("invlpg [rax]", &[0x0f, 0x01, 0x38][..]),
    ] {
        let f = build64(bytes);
        match last_exit(&f) {
            ExitKind::Trap { kind, pc } => {
                assert_eq!((kind, pc), (TrapKind::Privileged, PC), "{name}")
            }
            k => panic!("{name}: {k:?}"),
        }
    }

    // Undefined opcodes -> TrapKind::InvalidOpcode.
    for (name, bytes) in [
        ("ud2", &[0x0f, 0x0b][..]),
        ("ud1 eax, eax", &[0x0f, 0xb9, 0xc0][..]),
        ("ud0 eax, eax", &[0x0f, 0xff, 0xc0][..]),
    ] {
        let f = build64(bytes);
        match last_exit(&f) {
            ExitKind::Trap { kind, pc } => {
                assert_eq!((kind, pc), (TrapKind::InvalidOpcode, PC), "{name}")
            }
            k => panic!("{name}: {k:?}"),
        }
    }

    // User-mode `int 0x2d` -> TrapKind::Protection (not Privileged).
    match last_exit(&build64(&[0xcd, 0x2d])) {
        ExitKind::Trap { kind, pc } => assert_eq!((kind, pc), (TrapKind::Protection, PC)),
        k => panic!("int 0x2d: {k:?}"),
    }

    // User-mode `str eax` (`0f 00 c8`) and `clwb [rax]` (`66 0f ae 30`) translate cleanly.
    let f_str = build64(&[0x0f, 0x00, 0xc8, 0xc3]);
    assert_eq!(f_str.guest_insts, 2);
    let f_clwb = build64(&[0x66, 0x0f, 0xae, 0x30, 0xc3]);
    assert_eq!(f_clwb.guest_insts, 2);
}

#[test]
fn non_first_invalid_opcode_and_rip_rel_self_mod_store_end_region() {
    let cfg64 = super::Cfg {
        mxcsr_masks: crate::MXCSR_ALL_MASKED,
        ..Default::default()
    };
    // Self-decrypting stub: `xor dword [rip+0], 0x8b07e98f` followed by encrypted
    // bytes starting with `0x1f` (`pop ds`, invalid in 64-bit mode).
    let stub = [
        0x81, 0x35, 0x00, 0x00, 0x00, 0x00, 0x8f, 0xe9, 0x07, 0x8b, // xor [rip+0], imm32
        0x1f, 0x79, 0x08, 0x29, // encrypted `90 90 0f a2`
        0x81, 0x05, 0xf2, 0xff, 0xff, 0xff, 0x8f, 0xe8, 0xf8, 0x86, // add [rip-14], imm32
        0xc3, // ret
    ];
    let f = super::build_cfg(&stub, PC, 64, cfg64).unwrap();
    assert_eq!(f.guest_insts, 1);
    assert_eq!(f.guest_len, 10);
    assert_eq!(
        last_exit(&f),
        ExitKind::Direct {
            target: PC + 10,
            backedge: false,
        }
    );

    // Even when the following bytes decode as valid instructions (`nop; nop; cpuid`),
    // a RIP-relative store targeting ahead in the same stub still ends the region.
    let stub_valid_next = [
        0x81, 0x35, 0x00, 0x00, 0x00, 0x00, 0x8f, 0xe9, 0x07, 0x8b, // xor [rip+0], imm32
        0x90, 0x90, 0x0f, 0xa2, 0xc3,
    ];
    let f2 = super::build_cfg(&stub_valid_next, PC, 64, cfg64).unwrap();
    assert_eq!(f2.guest_insts, 1);
    assert_eq!(f2.guest_len, 10);
    assert_eq!(
        last_exit(&f2),
        ExitKind::Direct {
            target: PC + 10,
            backedge: false,
        }
    );

    // Non-first invalid opcode after an ordinary instruction (`nop; 0x1f`) must
    // defer to a direct exit rather than baking `#UD` into the region.
    let f3 = super::build_cfg(&[0x90, 0x1f], PC, 64, cfg64).unwrap();
    assert_eq!(f3.guest_insts, 1);
    assert_eq!(f3.guest_len, 1);
    assert_eq!(
        last_exit(&f3),
        ExitKind::Direct {
            target: PC + 1,
            backedge: false,
        }
    );
}

#[test]
fn tail_dedup_prunes_non_loop_tails_without_breaking_loops_or_tiny_fallthroughs() {
    use crate::ir::FlagSet;
    let cfg32 = super::Cfg {
        mxcsr_masks: crate::MXCSR_ALL_MASKED,
        x86: true,
        ..Default::default()
    };
    let mut s = super::Scratch::default();

    // (a) Non-loop diamond targeting an already-compiled shared tail `tail_pc`:
    //  0: 85 c0       test eax, eax
    //  2: 74 08       jz 12 (tail_pc)
    //  4: 83 c0 01    add eax, 1
    //  7: 83 c3 02    add ebx, 2
    // 10: 83 c2 03    add edx, 3
    // 13: ... (tail_pc = PC + 13): 8x `add eax, 7` + `ret`
    let mut diamond = alloc::vec![
        0x85, 0xc0, // test eax, eax
        0x74, 0x09, // jz +9 -> 4 + 9 = 13
        0x83, 0xc0, 0x01, // add eax, 1
        0x83, 0xc3, 0x02, // add ebx, 2
        0x83, 0xc2, 0x03, // add edx, 3
    ];
    let tail_off = diamond.len() as u64;
    let tail_pc = PC + tail_off;
    for _ in 0..8 {
        diamond.extend_from_slice(&[0x83, 0xc0, 0x07]);
    }
    diamond.push(0xc3);

    let full =
        super::build_cfg_with_in(&mut s, &diamond, PC, 64, cfg32, &super::BuildCtx::default())
            .unwrap();
    let is_tail = |p: u64| p == tail_pc;
    let ctx = super::BuildCtx {
        target_flags: &|_| FlagSet::ALL,
        fetch_span: None,
        is_compiled: Some(&is_tail),
    };
    let dedup = super::build_cfg_with_in(&mut s, &diamond, PC, 64, cfg32, &ctx).unwrap();
    assert!(
        dedup.guest_insts < full.guest_insts,
        "dedup should drop compiled tail: dedup={} vs full={}",
        dedup.guest_insts,
        full.guest_insts
    );
    assert_eq!(
        dedup.guest_len, tail_off,
        "dedup region must stop right at compiled tail_pc"
    );
    assert!(
        dedup.blocks.iter().any(|b| matches!(
            b.term,
            Some(crate::ir::Term::Exit {
                kind: ExitKind::Direct { target, .. },
                ..
            }) if target == tail_pc
        )),
        "dedup region must emit Direct exit to compiled tail_pc"
    );

    // (b) In-region loop whose interior block `mid_pc` is already compiled:
    // MUST NOT split or break the loop back-edge!
    //  0: 85 c0       test eax, eax
    //  2: 74 03       jz 7 (mid_pc)
    //  4: 83 c0 01    add eax, 1
    //  7: 49          dec ecx      ; mid_pc (already in L2!)
    //  8: 75 f6       jnz 0        ; back-edge to PC!
    // 10: c3          ret
    let loop_code: [u8; 11] = [
        0x85, 0xc0, 0x74, 0x03, 0x83, 0xc0, 0x01, 0x49, 0x75, 0xf6, 0xc3,
    ];
    let mid_pc = PC + 7;
    let is_mid = |p: u64| p == mid_pc;
    let loop_full = super::build_cfg_with_in(
        &mut s,
        &loop_code,
        PC,
        64,
        cfg32,
        &super::BuildCtx::default(),
    )
    .unwrap();
    let loop_dedup = super::build_cfg_with_in(
        &mut s,
        &loop_code,
        PC,
        64,
        cfg32,
        &super::BuildCtx {
            target_flags: &|_| FlagSet::ALL,
            fetch_span: None,
            is_compiled: Some(&is_mid),
        },
    )
    .unwrap();
    assert_eq!(
        loop_dedup.guest_insts, loop_full.guest_insts,
        "in-region loop must never be split by compiled interior block"
    );
    assert_eq!(loop_dedup.guest_len, loop_full.guest_len);

    // (c) Tiny (< 4 insn) straight-line fallthrough is NOT split; >= 4 insn IS split.
    let mut straight = alloc::vec![
        0x83, 0xc0, 0x01, // #1
        0x83, 0xc0, 0x02, // #2
        0x83, 0xc0, 0x03, // #3
        0x83, 0xc0, 0x04, // #4
        0x83, 0xc0, 0x05, // #5 (PC + 12)
        0x83, 0xc0, 0x06, // #6
        0xc3,
    ];
    // Compiled at insn #4 (offset 9, only 3 insns before it): must NOT split.
    let is_3 = |p: u64| p == PC + 9;
    let f_tiny = super::build_cfg_with_in(
        &mut s,
        &straight,
        PC,
        64,
        cfg32,
        &super::BuildCtx {
            target_flags: &|_| FlagSet::ALL,
            fetch_span: None,
            is_compiled: Some(&is_3),
        },
    )
    .unwrap();
    assert_eq!(
        f_tiny.guest_insts, 7,
        "tiny < 4-insn fallthrough must not be split"
    );

    // Compiled at insn #5 (offset 12, 4 insns before it): MUST split and link.
    let is_4 = |p: u64| p == PC + 12;
    let f_split = super::build_cfg_with_in(
        &mut s,
        &straight,
        PC,
        64,
        cfg32,
        &super::BuildCtx {
            target_flags: &|_| FlagSet::ALL,
            fetch_span: None,
            is_compiled: Some(&is_4),
        },
    )
    .unwrap();
    assert_eq!(f_split.guest_insts, 4);
    assert_eq!(f_split.guest_len, 12);
    assert_eq!(
        last_exit(&f_split),
        ExitKind::Direct {
            target: PC + 12,
            backedge: false,
        }
    );
    straight.clear();
}
