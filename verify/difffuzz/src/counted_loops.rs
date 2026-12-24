//! Targeted differential fuzzer for `CountedChunk` countdown loops with live
//! exit flags (`fuel_poll = false`, latches 0–8 hitting `result_exit_flags`,
//! latch 9 hitting `CountedChunk` via explicit `cmp 0`, and latches 10–15
//! exercising `match_iv` fallback including `test` and two-step `sub/lea; add`
//! sequences, plus >4096-iter multi-chunk crossings, early exits, and post-loop
//! fault-state checks).

use crate::Opts;
use crate::generate::{assemble, branch};
use armor_oracle::{CODE_BASE, Case, Executor, MEM_BASE, Outcome, compare};
use iced_x86::{
    Code, Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, MemoryOperand, Register,
};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;

fn mem_disp(base: Register, disp: i64) -> MemoryOperand {
    MemoryOperand::with_base_displ(base, disp)
}

fn i1(c: Code, a: Register) -> Instruction {
    Instruction::with1(c, a).unwrap()
}

macro_rules! i2 {
    ($c:expr, $a:expr, $b:expr $(,)?) => {
        Instruction::with2($c, $a, $b).unwrap()
    };
}

fn dis_bytes(code: &[u8]) -> String {
    let mut f = IntelFormatter::new();
    let mut out = String::new();
    for i in Decoder::with_ip(64, code, CODE_BASE, DecoderOptions::NONE) {
        f.format(&i, &mut out);
        out.push_str("; ");
    }
    out
}

fn push_body(out: &mut Vec<Instruction>, r: &mut ChaCha8Rng, c32: Register, c64: Register) {
    match r.random_range(0..36u32) {
        0 => out.push(i2!(Code::Add_rm64_r64, Register::RAX, c64)),
        1 => out.push(i2!(Code::Add_rm64_imm8, Register::RAX, 1i32)),
        2 => out.push(i2!(Code::Add_rm64_r64, Register::RAX, Register::RDX)),
        3 => out.push(i2!(Code::Sub_rm64_r64, Register::RAX, Register::RDX)),
        4 => out.push(i2!(Code::Test_rm32_imm32, c32, 1u32)),
        5 => out.push(i2!(Code::Cmp_rm64_r64, Register::RAX, c64)),
        6 => out.push(i2!(Code::Cmp_rm64_r64, c64, Register::RDX)),
        7 => out.push(i2!(Code::Xor_rm32_r32, Register::EAX, c32)),
        8 => {
            out.push(Instruction::with(Code::Stc));
            out.push(i2!(Code::Adc_rm64_r64, Register::RAX, Register::RDX));
        }
        9 => {
            out.push(Instruction::with(Code::Clc));
            out.push(i2!(Code::Sbb_rm64_r64, Register::RDX, c64));
        }
        10 => out.push(i2!(Code::Shl_rm32_1, Register::EAX, 1u32)),
        11 => out.push(i2!(Code::Shr_rm64_imm8, Register::RAX, 3u32)),
        12 => out.push(i2!(Code::Lea_r64_m, Register::RSI, mem_disp(c64, 8))),
        13 => out.push(i2!(Code::Mov_rm64_r64, Register::RDI, c64)),
        14 => out.push(i2!(
            Code::Mov_rm32_r32,
            mem_disp(Register::RBX, 16),
            Register::EAX,
        )),
        15 => out.push(i2!(
            Code::Add_r32_rm32,
            Register::EAX,
            mem_disp(Register::RBX, 32),
        )),
        16 => out.push(i2!(Code::Imul_r32_rm32, Register::EAX, Register::EDX)),
        17 => out.push(i1(Code::Setb_rm8, Register::R8L)),
        18 => out.push(i2!(Code::Add_rm32_r32, Register::EAX, c32)),
        19 => {
            out.push(i2!(Code::Xor_rm32_r32, Register::EDX, Register::EDX));
            out.push(i2!(Code::Add_rm32_r32, Register::EDX, c32));
        }
        20 => out.push(i2!(Code::Add_rm16_imm16, Register::AX, 0x7fffu32)),
        21 => out.push(i1(Code::Neg_rm32, Register::EAX)),
        22 => {
            // `test c32, 1; je +1; add rax, 0x7f; add rsi, 3` (split diamond inside loop).
            out.push(i2!(Code::Test_rm32_imm32, c32, 1u32));
            out.push(branch(Code::Je_rel32_64, 1));
            out.push(i2!(Code::Add_rm64_imm8, Register::RAX, 0x7fi32));
            out.push(i2!(Code::Add_rm64_imm8, Register::RSI, 3i32));
        }
        23 => {
            // `cmp rax, rdx; jb +1; sub rax, rdx`
            out.push(i2!(Code::Cmp_rm64_r64, Register::RAX, Register::RDX));
            out.push(branch(Code::Jb_rel32_64, 1));
            out.push(i2!(Code::Sub_rm64_r64, Register::RAX, Register::RDX));
        }
        24 => out.push(i2!(Code::Bt_rm32_imm8, Register::EAX, 3u32)),
        25 => out.push(i2!(Code::Addsd_xmm_xmmm64, Register::XMM0, Register::XMM1)),
        26 => out.push(i2!(Code::Paddd_xmm_xmmm128, Register::XMM2, Register::XMM3)),
        27 => out.push(i2!(
            Code::Ucomisd_xmm_xmmm64,
            Register::XMM0,
            Register::XMM1,
        )),
        28 => {
            out.push(i2!(Code::Movd_xmm_rm32, Register::XMM4, c32));
            out.push(i2!(Code::Paddq_xmm_xmmm128, Register::XMM2, Register::XMM4));
        }
        29 => {
            out.push(i1(Code::Push_r64, c64));
            out.push(i1(Code::Pop_r64, Register::R12));
        }
        30 => out.push(i2!(Code::Rol_rm32_imm8, Register::EAX, 5u32)),
        31 => {
            out.push(i2!(Code::Sub_rm64_r64, Register::RAX, c64));
            out.push(i2!(Code::Sbb_rm64_imm8, Register::RDX, 0i32));
        }
        32 => {
            out.push(i2!(Code::Mov_rm32_r32, Register::R12D, c32));
            out.push(i2!(Code::Shr_rm32_imm8, Register::R12D, 2u32));
        }
        33 => out.push(i2!(Code::Xchg_rm64_r64, Register::RAX, Register::RDX)),
        34 => {
            out.push(i2!(Code::Cmp_rm64_r64, Register::RAX, c64));
            out.push(i2!(Code::Cmovb_r64_rm64, Register::RSI, c64));
        }
        _ => {
            out.push(i2!(Code::Mov_rm64_r64, Register::R10, c64));
            out.push(i2!(Code::Add_rm64_r64, Register::R10, Register::RDX));
        }
    }
}

fn gen_case(r: &mut ChaCha8Rng, latch_sel: Option<u32>) -> Option<(Case, u32)> {
    const CTRS: [(Register, Register, usize); 3] = [
        (Register::ECX, Register::RCX, 1),
        (Register::R9D, Register::R9, 9),
        (Register::EBP, Register::RBP, 5),
    ];
    let (c32, c64, ci) = CTRS[r.random_range(0..CTRS.len())];
    let wide = r.random_bool(0.4);
    const TRIPS: [u64; 11] = [1, 2, 3, 5, 511, 512, 513, 4095, 4096, 4097, 9000];
    let n = TRIPS[r.random_range(0..TRIPS.len())];
    let latch = latch_sel.unwrap_or_else(|| r.random_range(0..16));
    let k: i32 = 1 << r.random_range(0..13);

    let mut ins: Vec<Instruction> = Vec::with_capacity(48);
    if r.random_bool(0.5) {
        ins.push(Instruction::with(Code::Nopd));
    }
    // Region boundary right before the loop header so Block(0) is the loop header.
    ins.push(branch(Code::Jmp_rel32_64, 0));
    let top_idx = ins.len();

    let early = r.random_bool(0.25);
    for _ in 0..r.random_range(1..7) {
        push_body(&mut ins, r, c32, c64);
    }
    let early_br_idx = if early {
        ins.push(
            Instruction::with2(
                Code::Cmp_r32_rm32,
                Register::EAX,
                mem_disp(Register::RBX, 64),
            )
            .unwrap(),
        );
        let idx = ins.len();
        // Placeholder: patched once `out_idx` is known.
        ins.push(branch(
            if r.random_bool(0.5) {
                Code::Je_rel32_64
            } else {
                Code::Jo_rel32_64
            },
            0,
        ));
        if r.random_bool(0.7) {
            push_body(&mut ins, r, c32, c64);
        }
        Some(idx)
    } else {
        None
    };

    let (add_imm, sub_imm, dec_c, inc_c, cmp_imm, test_c, lea_c, creg) = if wide {
        (
            Code::Add_rm64_imm32,
            Code::Sub_rm64_imm32,
            Code::Dec_rm64,
            Code::Inc_rm64,
            Code::Cmp_rm64_imm8,
            Code::Test_rm64_r64,
            Code::Lea_r64_m,
            c64,
        )
    } else {
        (
            Code::Add_rm32_imm32,
            Code::Sub_rm32_imm32,
            Code::Dec_rm32,
            Code::Inc_rm32,
            Code::Cmp_rm32_imm8,
            Code::Test_rm32_r32,
            Code::Lea_r32_m,
            c32,
        )
    };

    let init: i64 = match latch {
        0 | 1 => {
            ins.push(i1(dec_c, creg));
            n as i64
        }
        2 | 3 => {
            ins.push(i2!(sub_imm, creg, k));
            (n as i64).wrapping_mul(k as i64)
        }
        4 | 5 => {
            ins.push(i2!(add_imm, creg, -k));
            (n as i64).wrapping_mul(k as i64)
        }
        6 => {
            ins.push(i1(inc_c, creg));
            -(n as i64)
        }
        7 => {
            ins.push(i2!(add_imm, creg, k));
            -(n as i64).wrapping_mul(k as i64)
        }
        8 => {
            ins.push(i2!(sub_imm, creg, -k));
            -(n as i64).wrapping_mul(k as i64)
        }
        9 => {
            ins.push(i1(dec_c, creg));
            ins.push(i2!(cmp_imm, creg, 0i32));
            n as i64
        }
        10 => {
            ins.push(i1(dec_c, creg));
            ins.push(i2!(test_c, creg, creg));
            n as i64
        }
        // Two-step countdown latches: ADD's own operand decides CF/AF, not the net IV step.
        11 => {
            ins.push(i2!(sub_imm, creg, 17i32));
            ins.push(i2!(add_imm, creg, 16i32));
            n as i64
        }
        12 => {
            ins.push(i1(dec_c, creg));
            ins.push(i2!(add_imm, creg, 0i32));
            n as i64
        }
        13 => {
            ins.push(i2!(lea_c, creg, mem_disp(c64, -17)));
            ins.push(i2!(add_imm, creg, 16i32));
            n as i64
        }
        14 => {
            ins.push(i2!(lea_c, creg, mem_disp(c64, -1)));
            ins.push(i2!(add_imm, creg, 0i32));
            n as i64
        }
        _ => {
            ins.push(i2!(sub_imm, creg, 15i32));
            ins.push(i2!(add_imm, creg, 14i32));
            n as i64
        }
    };
    let jne_idx = ins.len();
    ins.push(branch(
        Code::Jne_rel32_64,
        (top_idx as i64) - (jne_idx as i64 + 1),
    ));

    // Post-loop exit block (exercises live exit flags, memory ops, and fault snapshots).
    match r.random_range(0..8u32) {
        0 => ins.push(i2!(
            Code::Mov_r64_rm64,
            Register::R11,
            mem_disp(Register::RBX, 8),
        )),
        1 => ins.push(i2!(
            Code::Mov_rm64_r64,
            mem_disp(Register::RBX, 40),
            Register::RAX,
        )),
        2 => {
            ins.push(i2!(
                Code::Mov_r64_rm64,
                Register::R11,
                mem_disp(Register::RBX, 8),
            ));
            ins.push(i2!(
                Code::Mov_rm64_r64,
                mem_disp(Register::RBX, 48),
                Register::RAX,
            ));
        }
        3 => {
            ins.push(i1(Code::Setb_rm8, Register::R11L));
            ins.push(i2!(Code::Mov_rm32_r32, Register::R11D, Register::EAX));
        }
        4 => {
            // `r13` is unmapped 40% of the time -> verifies exact post-loop fault state.
            ins.push(i2!(Code::Mov_r32_imm32, Register::R12D, 5u32));
            ins.push(i2!(
                Code::Mov_rm64_r64,
                mem_disp(Register::R13, 0),
                Register::RAX,
            ));
        }
        5 if latch != 10 => ins.push(Instruction::with(Code::Lahf)),
        6 => {
            ins.push(i2!(Code::Mov_rm64_r64, Register::RSI, c64));
            ins.push(i2!(
                Code::Mov_r64_rm64,
                Register::R11,
                mem_disp(Register::R13, 8),
            ));
        }
        _ => ins.push(Instruction::with(Code::Nopd)),
    }

    let out_idx = ins.len();
    if let Some(bi) = early_br_idx {
        let code = ins[bi].code();
        ins[bi] = branch(code, (out_idx as i64) - (bi as i64 + 1));
    }
    ins.push(Instruction::with(Code::Nopd));
    if r.random_bool(0.3) {
        ins.push(i1(Code::Setb_rm8, Register::R11L));
        ins.push(i2!(Code::Adc_rm64_imm8, Register::R14, 0i32));
    }

    let code = assemble(&ins)?;
    let mut init_u64 = init as u64;
    if !wide {
        init_u64 &= 0xffff_ffff;
        if r.random_bool(0.3) && latch != 13 && latch != 14 {
            init_u64 |= 0xdead_0000_0000_0000;
        }
    }
    let mut gpr = [0u64; 16];
    for g in &mut gpr {
        *g = if r.random_bool(0.5) {
            r.next_u64()
        } else {
            r.random_range(0..64)
        };
    }
    gpr[3] = MEM_BASE + 256; // RBX
    gpr[4] = MEM_BASE + 2048; // RSP
    gpr[13] = if r.random_bool(0.4) {
        0x1234_5000
    } else {
        MEM_BASE + 512
    };
    gpr[ci] = init_u64;
    let mut mem = vec![0u8; 4096];
    r.fill_bytes(&mut mem);
    let rflags = 0x202 | (r.next_u64() & 0x8d5);
    let mut xmm = [0u128; 16];
    for v in &mut xmm {
        *v = (r.random_range(0..100) as f64).to_bits() as u128;
    }
    Some((
        Case {
            code,
            code_base: CODE_BASE,
            gpr,
            rflags,
            xmm,
            mxcsr: 0x1f80,
            mem_base: MEM_BASE,
            mem,
        },
        latch,
    ))
}

fn fault_diff(x: &Outcome, y: &Outcome, latch: u32) -> Option<String> {
    match (x, y) {
        (Err(a), Err(b)) => {
            if a.kind != b.kind || a.rip != b.rip {
                return Some(format!("{a} vs {b}"));
            }
            match (&a.state, &b.state) {
                (Some(s), Some(t)) => {
                    // `test` (latch 10) leaves AF (0x10) undefined per Intel SDM.
                    let m = if latch == 10 { 0x8c5u64 } else { 0x8d5u64 };
                    if s.gpr != t.gpr || ((s.rflags ^ t.rflags) & m) != 0 || s.mem != t.mem {
                        Some(format!(
                            "fault state: rflags {:#x} vs {:#x}, gpr_eq={}",
                            s.rflags & m,
                            t.rflags & m,
                            s.gpr == t.gpr
                        ))
                    } else {
                        None
                    }
                }
                (None, None) => None,
                _ => Some("state presence".into()),
            }
        }
        _ => None,
    }
}

pub(crate) fn run(
    o: &Opts,
    make: fn(&str) -> Result<Box<dyn Executor>, String>,
) -> Result<(), String> {
    let n = o.n as usize;
    let mut rng = ChaCha8Rng::seed_from_u64(o.seed);
    let mut ros = make("rosetta-raw")?;
    let mut base = make("armor-baseline-1")?;

    let mut aopts = armor_exec::Options {
        features: armor_core::Features::MODERN_CRYPTO,
        denormal_flag: true,
        avx: true,
        policy: armor_core::policy::Policy::Proven,
        in_region_loops: true,
        fuel_poll: false,
        indirect_ic: true,
        inline_l1_indirect: true,
        inline_ras: true,
        ..armor_exec::Options::default()
    };
    if std::env::var_os("DIFFFUZZ_STRICT_POLICY").is_some() {
        aopts.policy = armor_core::policy::Policy::Strict;
    }
    let mut arm = armor_exec::Armor::with_options(aopts).map_err(|e| format!("armor: {e}"))?;

    let mut cases = Vec::with_capacity(n);
    while cases.len() < n {
        if let Some(c) = gen_case(&mut rng, None) {
            cases.push(c);
        }
    }
    let all_cases: Vec<Case> = cases.iter().map(|(c, _)| c.clone()).collect();
    let ro = ros.run_batch(&all_cases);
    let bo = base.run_batch(&all_cases);

    // latch -> (cases, counted_chunks, result_exit_flags, mismatches)
    let mut by_latch = BTreeMap::<u32, (usize, usize, usize, usize)>::new();
    let mut total_cc = 0usize;
    let mut total_ef = 0usize;
    let mut total_bad = 0usize;
    let mut shown = 0usize;

    for (i, (c, latch)) in cases.iter().enumerate() {
        let cc0 = arm.cache().stats.counted_chunks.load(Relaxed);
        let ef0 = arm.cache().stats.counted_chunk_exit_flags.load(Relaxed);
        let x = arm.run(c);
        let cc_hit = arm.cache().stats.counted_chunks.load(Relaxed) > cc0;
        let ef_hit = arm.cache().stats.counted_chunk_exit_flags.load(Relaxed) > ef0;

        let e = by_latch.entry(*latch).or_default();
        e.0 += 1;
        if cc_hit {
            e.1 += 1;
            total_cc += 1;
        }
        if ef_hit {
            e.2 += 1;
            total_ef += 1;
        }
        let d = compare(c, &ro[i], &x);
        let fd = fault_diff(&bo[i], &x, *latch);
        if (!d.is_empty() && d != [armor_oracle::Diff::Unverifiable]) || fd.is_some() {
            e.3 += 1;
            total_bad += 1;
            if shown < 8 {
                shown += 1;
                eprintln!(
                    "#{i} latch={latch} cc={cc_hit} ef={ef_hit}\n  {}\n  gpr={:x?}\n  rosetta-vs-armor: {d:?}\n  baseline-vs-rosetta: {:?}\n  baseline-vs-armor fault: {fd:?}",
                    dis_bytes(&c.code),
                    c.gpr,
                    compare(c, &ro[i], &bo[i]),
                );
            }
        }
    }

    println!(
        "difffuzz counted-loops (seed {}, {} cases): counted_chunks={}, result_exit_flags={}, mismatches={}",
        o.seed, n, total_cc, total_ef, total_bad
    );
    println!("latch: (cases, counted_chunks, result_exit_flags, mismatches)");
    for (l, v) in &by_latch {
        println!("  {l:2}: {v:?}");
    }
    if o.strict {
        if total_bad > 0 {
            return Err(format!("{total_bad} disagreements in counted-loops"));
        }
        if total_ef == 0 {
            return Err("counted-loops compiled 0 result_exit_flags cases".into());
        }
    }
    Ok(())
}
