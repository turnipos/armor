//! Soundness and precision tests for the escape analysis (code built with
//! iced's assembler, analysed as one `.pdata` function at `BASE`).

extern crate std;

use super::*;
use alloc::vec::Vec;
use iced_x86::code_asm::*;
use iced_x86::{Instruction, Mnemonic, Register};

const BASE: u64 = 0x1000;
const SPAWN: u64 = 0x9000;
const MEMCPY: u64 = 0x9100;
const SQRT: u64 = 0x9200;
const CHKSTK: u64 = 0x9300;

fn asm(f: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
    let mut a = CodeAssembler::new(64).unwrap();
    f(&mut a).unwrap();
    a.assemble(BASE).unwrap()
}

fn run_with(
    code: &[u8],
    allocs: &[u32],
    frame_reg: Option<u8>,
    handler: bool,
    derived: bool,
) -> FnReport {
    let ranges = [(BASE, BASE + code.len() as u64)];
    let nocap = |c: Callee| c == Callee::Direct(MEMCPY);
    let inp = FnInput {
        base: BASE,
        bytes: code,
        ranges: &ranges,
        entry: BASE,
        frame_reg,
        allocs,
        saves: &[],
        handler,
        unwind_ok: true,
        nocapture: &nocap,
        max4_arg: None,
        readonly: &[],
        read_mem: None,
        find_chain_frag: None,
    };
    analyze(
        &inp,
        &Config {
            derived,
            ..Config::default()
        },
    )
}

fn run(code: &[u8]) -> FnReport {
    run_with(code, &[], None, false, true)
}

/// `code` as one function with unwind `saves`, under `cfg`.
fn run_cfg(code: &[u8], saves: &[(i64, u8, u8)], frame_reg: Option<u8>, cfg: &Config) -> FnReport {
    let ranges = [(BASE, BASE + code.len() as u64)];
    let nocap = |c: Callee| c == Callee::Direct(MEMCPY);
    let inp = FnInput {
        base: BASE,
        bytes: code,
        ranges: &ranges,
        entry: BASE,
        frame_reg,
        allocs: &[],
        saves,
        handler: false,
        unwind_ok: true,
        nocapture: &nocap,
        max4_arg: None,
        readonly: &[],
        read_mem: None,
        find_chain_frag: None,
    };
    analyze(&inp, cfg)
}

/// The pre-2026-12-12 whole-frame model.
fn run_whole(code: &[u8]) -> FnReport {
    run_cfg(code, &[], None, &Config::WHOLE_FRAME)
}

fn insts(code: &[u8]) -> Vec<Instruction> {
    Decoder::with_ip(64, code, BASE, DecoderOptions::NONE)
        .into_iter()
        .collect()
}

fn proven(r: &FnReport) -> Vec<u64> {
    let mut v: Vec<u64> = r.exact.iter().chain(&r.derived).map(|e| e.0).collect();
    v.sort_unstable();
    v
}

/// PCs of instructions with a memory operand whose base is `base`.
fn pcs_with_base(code: &[u8], base: Register) -> Vec<u64> {
    insts(code)
        .iter()
        .filter(|i| {
            (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory) && i.memory_base() == base
        })
        .filter(|i| i.mnemonic() != Mnemonic::Lea)
        .map(|i| i.ip())
        .collect()
}

/// `w_fp64` shape from `tb.exe`: `body b[5]` initialised by `memcpy(&b, ...)`,
/// then the n-body loops index it through `[rsp+rsi+0x70]`, `r11` and `rdi`.
fn wfp64() -> Vec<u8> {
    asm(|a| {
        let mut data = a.create_label();
        let mut outer = a.create_label();
        let mut inner = a.create_label();
        let mut skip = a.create_label();
        a.push(rsi)?;
        a.push(rdi)?;
        a.push(rbx)?;
        a.sub(rsp, 0x130)?;
        a.movapd(xmmword_ptr(rsp + 0x120), xmm6)?;
        a.mov(esi, ecx)?;
        a.lea(rdx, ptr(data))?;
        a.lea(rcx, ptr(rsp + 0x70))?;
        a.mov(r8d, 0x118)?;
        a.call(MEMCPY)?;
        a.test(esi, esi)?;
        a.jle(skip)?;
        a.lea(rdx, ptr(rsp + 0xd8))?;
        a.mov(r8d, 4)?;
        a.mov(r9, rdx)?;
        a.xor(r10d, r10d)?;
        a.set_label(&mut outer)?;
        a.imul_3(rsi, r10, 0x38)?;
        a.lea(r11, ptr(rsp + rsi))?;
        a.add(r11, 0x70)?;
        a.movupd(xmm5, xmmword_ptr(rsp + rsi + 0x70))?;
        a.movsd_2(xmm11, qword_ptr(rsp + rsi + 0x80))?;
        a.mov(rsi, r8)?;
        a.mov(rdi, r9)?;
        a.set_label(&mut inner)?;
        a.subsd(xmm14, qword_ptr(rdi - 0x20))?;
        a.movsd_2(xmm0, qword_ptr(rdi))?;
        a.movsd_2(xmm9, qword_ptr(r11 + 0x28))?;
        a.sqrtsd(xmm15, xmm0)?;
        a.movsd_2(qword_ptr(r11 + 0x28), xmm9)?;
        a.movupd(xmmword_ptr(rdi - 0x18), xmm10)?;
        a.add(rdi, 0x38)?;
        a.dec(rsi)?;
        a.jne(inner)?;
        a.inc(r10)?;
        a.add(r9, 0x38)?;
        a.dec(r8)?;
        a.cmp(r10, 4)?;
        a.jne(outer)?;
        a.movapd(xmmword_ptr(rsp + 0x20), xmm10)?;
        a.movupd(xmm3, xmmword_ptr(rsp + 0x88))?;
        a.movupd(xmmword_ptr(rsp + 0xa8), xmm3)?;
        a.set_label(&mut skip)?;
        a.mov(rax, qword_ptr(rsp + 0x70))?;
        a.movapd(xmm6, xmmword_ptr(rsp + 0x120))?;
        a.add(rsp, 0x130)?;
        a.pop(rbx)?;
        a.pop(rdi)?;
        a.pop(rsi)?;
        a.ret()?;
        a.set_label(&mut data)?;
        a.dq(&[0, 0])?;
        Ok(())
    })
}

#[test]
fn wfp64_body_array_is_fully_proven_private() {
    let code = wfp64();
    let code = &code[..code.len() - 16];
    let r = run(code);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let got = proven(&r);
    // Every memory access in the function touches the private frame: all of
    // them (pushes, spills, b[i] via rsp, r11 and rdi; not lea) are proven.
    let all: Vec<u64> = insts(code)
        .iter()
        .filter(|i| {
            i.mnemonic() != Mnemonic::Lea
                && i.mnemonic() != Mnemonic::Call
                && i.mnemonic() != Mnemonic::Ret
                && ((0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory)
                    || matches!(i.mnemonic(), Mnemonic::Push | Mnemonic::Pop))
        })
        .map(|i| i.ip())
        .collect();
    assert_eq!(got, all, "every b[i] / spill access must be proven");
    // r11/rdi/indexed accesses are derived; rsp+const ones exact.
    let derived: Vec<u64> = r.derived.iter().map(|e| e.0).collect();
    for i in insts(code) {
        let mem = (0..i.op_count()).any(|n| i.op_kind(n) == OpKind::Memory);
        if !mem || i.mnemonic() == Mnemonic::Lea {
            continue;
        }
        let want_derived = i.memory_base() != Register::RSP || i.memory_index() != Register::None;
        assert_eq!(
            derived.contains(&i.ip()),
            want_derived,
            "{:#x}: {:?}",
            i.ip(),
            i.code()
        );
    }
    assert_eq!(r.frame_lo, -0x148);

    // Without the provenance assumption only exact rsp+k slots are proven.
    let r2 = run_with(code, &[], None, false, false);
    assert_eq!(r2.status, Status::Private);
    assert!(r2.derived.is_empty());
    assert_eq!(r2.exact, r.exact);
}

#[test]
fn pointer_passed_to_unknown_call_escapes() {
    // lea rcx, [rsp+0x20]; call spawn_thread
    let code = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(SPAWN)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    let r = run(&code);
    assert_eq!(r.status, Status::Escaped(Escape::Call));
    // Flow-sensitive: the store before the call stays private, the load after it does not.
    assert_eq!(proven(&r), [insts(&code)[1].ip()]);
    assert!(proven(&run_whole(&code)).is_empty());
    // The same pointer to memcpy (non-capturing) does not escape.
    let code2 = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(MEMCPY)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    let r2 = run(&code2);
    assert_eq!(r2.status, Status::Private);
    assert_eq!(proven(&r2), [BASE + 4 + 5 + 5]);
    // ... but memcpy's return value (rax = &local) stored to a global escapes.
    let code3 = asm(|a| {
        let mut g = a.create_label();
        a.sub(rsp, 0x48)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(MEMCPY)?;
        a.mov(qword_ptr(g), rax)?;
        a.add(rsp, 0x48)?;
        a.ret()?;
        a.set_label(&mut g)?;
        a.dq(&[0])
    });
    assert_eq!(
        run(&code3[..code3.len() - 8]).status,
        Status::Escaped(Escape::Store)
    );
    // A pointer in any argument register (here r9) at an unknown call escapes.
    let code4 = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(r9, ptr(rsp + 0x30))?;
        a.call(SQRT)?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert_eq!(run(&code4).status, Status::Escaped(Escape::Call));
    // A pointer kept in a callee-saved register is opaque to an ABI callee ...
    let code5 = asm(|a| {
        a.push(rbx)?;
        a.sub(rsp, 0x40)?;
        a.lea(rbx, ptr(rsp + 0x20))?;
        a.call(SQRT)?;
        a.mov(rax, qword_ptr(rbx))?;
        a.add(rsp, 0x40)?;
        a.pop(rbx)?;
        a.ret()
    });
    let r5 = run(&code5);
    assert_eq!(r5.status, Status::Private);
    assert!(proven(&r5).contains(&insts(&code5)[4].ip()));
    // ... but returning with it still in rbx (not restored) escapes.
    let code6 = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(rbx, ptr(rsp + 0x20))?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert_eq!(run(&code6).status, Status::Escaped(Escape::Return));
}

#[test]
fn address_stored_to_global_or_vector_or_returned_escapes() {
    let store = asm(|a| {
        let mut g = a.create_label();
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp + 0x10), rcx)?;
        a.lea(rax, ptr(rsp + 0x10))?;
        a.mov(qword_ptr(g), rax)?;
        a.add(rsp, 0x28)?;
        a.ret()?;
        a.set_label(&mut g)?;
        a.dq(&[0])
    });
    let r = run(&store[..store.len() - 8]);
    assert_eq!(r.status, Status::Escaped(Escape::Store));
    // Only the store before the publishing `mov [g], rax`.
    assert_eq!(proven(&r), [insts(&store)[1].ip()]);
    assert!(proven(&run_whole(&store[..store.len() - 8])).is_empty());

    let vec = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.lea(rax, ptr(rsp + 0x10))?;
        a.movq(xmm0, rax)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&vec).status, Status::Escaped(Escape::NonGpr));

    let ret = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.lea(rax, ptr(rsp + 0x10))?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&ret).status, Status::Escaped(Escape::Return));

    let push_rsp = asm(|a| {
        a.push(rsp)?;
        a.pop(rax)?;
        a.ret()
    });
    assert_eq!(run(&push_rsp).status, Status::Escaped(Escape::Store));

    // Through a derived copy and a loop join it still escapes.
    let derived = asm(|a| {
        let mut l = a.create_label();
        let mut g = a.create_label();
        a.sub(rsp, 0x48)?;
        a.lea(rdx, ptr(rsp + 0x20))?;
        a.set_label(&mut l)?;
        a.add(rdx, 8)?;
        a.dec(ecx)?;
        a.jne(l)?;
        a.mov(r8, rdx)?;
        a.xor(r8, 0x55)?;
        a.mov(qword_ptr(g), r8)?;
        a.add(rsp, 0x48)?;
        a.ret()?;
        a.set_label(&mut g)?;
        a.dq(&[0])
    });
    assert_eq!(
        run(&derived[..derived.len() - 8]).status,
        Status::Escaped(Escape::Store)
    );
}

#[test]
fn atomics_on_frame_escape() {
    let code = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp + 8), rax)?;
        a.lock().add(qword_ptr(rsp + 8), 1)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    let r = run(&code);
    assert_eq!(r.status, Status::Escaped(Escape::Atomic));
    let xchg = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.xchg(qword_ptr(rsp + 8), rax)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&xchg).status, Status::Escaped(Escape::Atomic));
    // MSVC's MemoryBarrier() idiom on the frame is a fence, not an escape;
    // the locked access itself is never proven.
    let fence = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp + 8), rax)?;
        a.lock().or(dword_ptr(rsp), 0)?;
        a.mov(rax, qword_ptr(rsp + 8))?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    let r = run(&fence);
    assert_eq!(r.status, Status::Private);
    let is = insts(&fence);
    assert_eq!(proven(&r), [is[1].ip(), is[3].ip()]);
    // ... unless it adds a value.
    let add1 = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.lock().or(dword_ptr(rsp), 1)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&add1).status, Status::Escaped(Escape::Atomic));
}

#[test]
fn caller_frame_and_return_address_are_never_relaxed() {
    let code = asm(|a| {
        a.mov(rax, qword_ptr(rsp + 0x28))?; // caller's 5th arg (>= entry)
        a.mov(qword_ptr(rsp + 8), rcx)?; // caller's home slot (>= entry)
        a.sub(rsp, 0x38)?;
        a.mov(qword_ptr(rsp + 0x20), rax)?; // -0x18: own frame
        a.mov(rdx, qword_ptr(rsp + 0x60))?; // +0x28 again: caller frame
        a.mov(rdx, qword_ptr(rsp + 0x38))?; // [0, 8): return address
        a.movdqu(xmm0, xmmword_ptr(rsp + 0x30))?; // [-8, +8): straddles entry
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let r = run(&code);
    assert_eq!(r.status, Status::Private);
    let is = insts(&code);
    assert_eq!(proven(&r), [is[3].ip()]);
}

#[test]
fn alloca_bails_but_declared_chkstk_is_tracked() {
    let alloca = asm(|a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.mov(eax, ecx)?;
        a.sub(rsp, rax)?;
        a.mov(qword_ptr(rbp - 8), rcx)?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    let r = run_with(&alloca, &[], Some(5), false, true);
    assert_eq!(r.status, Status::Bailed(Bail::DynamicStack));
    assert!(proven(&r).is_empty());

    let align = asm(|a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.and(rsp, -32)?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    assert_eq!(run(&align).status, Status::Private);

    // A second distinct `and rsp` still bails `DynamicStack`.
    let align2 = asm(|a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.and(rsp, -32)?;
        a.and(rsp, -64)?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    assert_eq!(run(&align2).status, Status::Bailed(Bail::DynamicStack));

    let chk = asm(|a| {
        a.mov(eax, 0x5000)?;
        a.call(CHKSTK)?;
        a.sub(rsp, rax)?;
        a.mov(qword_ptr(rsp + 0x4000), rcx)?;
        a.add(rsp, 0x5000)?;
        a.ret()
    });
    let r = run_with(&chk, &[0x5000], None, false, true);
    assert_eq!(r.status, Status::Private);
    assert_eq!(proven(&r), [insts(&chk)[3].ip()]);
    assert_eq!(r.frame_lo, -0x5000);
    // Without the matching unwind allocation, rax is unknown after the call.
    assert_eq!(
        run_with(&chk, &[0x4000], None, false, true).status,
        Status::Bailed(Bail::DynamicStack)
    );
}

#[test]
fn unrelated_call_keeps_frame_private_but_not_home_area() {
    // sqrt(x) with b[] untouched and no frame pointer live at the call.
    let code = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.movsd_2(qword_ptr(rsp + 0x30), xmm0)?;
        a.movsd_2(qword_ptr(rsp + 0x10), xmm1)?; // inside the callee's home area
        a.call(SQRT)?;
        a.movsd_2(xmm1, qword_ptr(rsp + 0x30))?;
        a.movsd_2(xmm2, qword_ptr(rsp + 0x18))?; // home area again
        a.add(rsp, 0x48)?;
        a.ret()
    });
    let r = run(&code);
    assert_eq!(r.status, Status::Private);
    let is = insts(&code);
    assert_eq!(proven(&r), [is[1].ip(), is[4].ip()]);
}

#[test]
fn indirect_jumps_handlers_and_bad_code_bail() {
    let jt = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp), rcx)?;
        a.jmp(rax)
    });
    assert_eq!(run(&jt).status, Status::Bailed(Bail::IndirectJump));
    let simple = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp), rcx)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&simple).status, Status::Private);
    assert_eq!(
        run_with(&simple, &[], None, true, true).status,
        Status::Escaped(Escape::Handler)
    );
    // Truncated: falls off the end of the function.
    assert_eq!(
        run(&simple[..simple.len() - 1]).status,
        Status::Bailed(Bail::Decode)
    );
    // Unbalanced return.
    let unb = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&unb).status, Status::Bailed(Bail::UnbalancedRet));
    // Tail jump out with a live frame.
    let tail = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.jmp(SPAWN)
    });
    assert_eq!(run(&tail).status, Status::Bailed(Bail::OutOfRange));
}

#[test]
fn gs_cookie_and_pointer_differences_do_not_escape() {
    let code = asm(|a| {
        let mut cookie = a.create_label();
        let mut g = a.create_label();
        a.sub(rsp, 0x58)?;
        a.mov(rax, qword_ptr(cookie))?;
        a.xor(rax, rsp)?;
        a.mov(qword_ptr(rsp + 0x48), rax)?;
        a.lea(rax, ptr(rsp + 0x40))?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.sub(rax, rcx)?;
        a.mov(qword_ptr(g), rax)?;
        a.mov(qword_ptr(rsp + 0x20), rdx)?;
        a.mov(rcx, qword_ptr(rsp + 0x48))?;
        a.xor(rcx, rsp)?;
        a.call(SQRT)?; // __security_check_cookie(rcx)
        a.add(rsp, 0x58)?;
        a.ret()?;
        a.set_label(&mut cookie)?;
        a.dq(&[0])?;
        a.set_label(&mut g)?;
        a.dq(&[0])
    });
    let r = run(&code[..code.len() - 16]);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let is = insts(&code);
    assert_eq!(proven(&r), [is[3].ip(), is[8].ip(), is[9].ip()]);
}

#[test]
fn rbp_frames_and_branches_merge_soundly() {
    // push rbp; mov rbp, rsp; sub rsp, 0x40; if (ecx) [rbp-8] = 1 else [rbp-0x10] = 2; ...
    let code = asm(|a| {
        let mut els = a.create_label();
        let mut join = a.create_label();
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.sub(rsp, 0x40)?;
        a.test(ecx, ecx)?;
        a.je(els)?;
        a.lea(rax, ptr(rbp - 8))?;
        a.jmp(join)?;
        a.set_label(&mut els)?;
        a.lea(rax, ptr(rbp - 0x10))?;
        a.set_label(&mut join)?;
        a.mov(qword_ptr(rax), 1)?; // derived {-0x18, -0x10}
        a.mov(qword_ptr(rbp - 0x20), rdx)?; // exact
        a.call(SQRT)?; // rbp is the declared frame register: not an escape
        a.mov(rdx, qword_ptr(rbp - 0x20))?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    let r = run_with(&code, &[], Some(5), false, true);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let is = insts(&code);
    let at = |m: Mnemonic, k: usize| is.iter().filter(|i| i.mnemonic() == m).nth(k).unwrap().ip();
    assert_eq!(
        r.derived.iter().map(|e| e.0).collect::<Vec<_>>(),
        [at(Mnemonic::Mov, 1)]
    );
    assert!(r.exact.iter().any(|e| e.0 == at(Mnemonic::Mov, 2)));
    assert!(r.exact.iter().any(|e| e.0 == at(Mnemonic::Mov, 3)));
    // rbp is callee-saved: opaque to the callee even without the declaration.
    assert_eq!(
        run_with(&code, &[], None, false, true).status,
        Status::Private
    );
    // pcs_with_base sanity: every rbp-based non-lea access is proven.
    for pc in pcs_with_base(&code, Register::RBP) {
        assert!(proven(&r).contains(&pc), "{pc:#x}");
    }
}

#[test]
fn noreturn_call_padding_at_function_end_is_accepted() {
    // MSVC: `call __report_gsfailure; nop` as the last bytes of the function.
    let code = asm(|a| {
        let mut fail = a.create_label();
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?; // above the home area
        a.test(ecx, ecx)?;
        a.je(fail)?;
        a.add(rsp, 0x28)?;
        a.ret()?;
        a.set_label(&mut fail)?;
        a.call(SPAWN)?;
        a.nop()
    });
    let r = run(&code);
    assert_eq!(r.status, Status::Private, "{r:?}");
    assert_eq!(proven(&r), [insts(&code)[1].ip()]);
    // A plain instruction running off the end is still a decode bail.
    let off = asm(|a| {
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp + 0x10), rcx)
    });
    assert_eq!(run(&off).status, Status::Bailed(Bail::Decode));
}

#[test]
fn frame_joined_with_heap_or_truncated_never_relaxes_and_still_escapes() {
    // Branch 1: rax = &local; Branch 2: rax = rcx (heap pointer).
    // Dereferencing rax at the join MUST NOT be proven private (could hit heap!).
    let join_deref = asm(|a| {
        let mut heap = a.create_label();
        let mut join = a.create_label();
        a.sub(rsp, 0x28)?;
        a.mov(qword_ptr(rsp + 0x10), rdx)?; // exact private slot -> proven
        a.test(edx, edx)?;
        a.je(heap)?;
        a.lea(rax, ptr(rsp + 0x10))?;
        a.jmp(join)?;
        a.set_label(&mut heap)?;
        a.mov(rax, rcx)?;
        a.set_label(&mut join)?;
        a.mov(qword_ptr(rax), 1)?; // MaybeFrame: MUST NOT be proven!
        a.xor(eax, eax)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    let r = run(&join_deref);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let is = insts(&join_deref);
    // Only the direct [rsp+0x10] store is proven; the merged [rax] store stays TSO.
    assert_eq!(proven(&r), [is[1].ip()]);

    // And returning the merged MaybeFrame register MUST still escape!
    let join_esc = asm(|a| {
        let mut heap = a.create_label();
        let mut join = a.create_label();
        a.sub(rsp, 0x28)?;
        a.test(edx, edx)?;
        a.je(heap)?;
        a.lea(rax, ptr(rsp + 0x10))?;
        a.jmp(join)?;
        a.set_label(&mut heap)?;
        a.mov(rax, rcx)?;
        a.set_label(&mut join)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(run(&join_esc).status, Status::Escaped(Escape::Return));

    // `stosq` on a frame pointer advances `rdi` in place; storing `rdi` after
    // `stosq` MUST still escape (string instruction never drops taint on rdi).
    let stos_esc = asm(|a| {
        let mut g = a.create_label();
        a.push(rdi)?;
        a.sub(rsp, 0x20)?;
        a.lea(rdi, ptr(rsp + 8))?;
        a.xor(eax, eax)?;
        a.stosq()?;
        a.mov(qword_ptr(g), rdi)?;
        a.add(rsp, 0x20)?;
        a.pop(rdi)?;
        a.ret()?;
        a.set_label(&mut g)?;
        a.dq(&[0])
    });
    assert_eq!(
        run(&stos_esc[..stos_esc.len() - 8]).status,
        Status::Escaped(Escape::Store)
    );
}

#[test]
fn ranges_merge_adjacent_instructions() {
    let r = to_ranges(&[(0x10, 4), (0x14, 3), (0x20, 5), (0x1, 1)]);
    assert_eq!(
        r,
        [
            AddrRange::new(0x1, 0x2),
            AddrRange::new(0x10, 0x17),
            AddrRange::new(0x20, 0x25)
        ]
    );
}

fn run_ro(code: &[u8], fn_end: usize, readonly: &[(u64, u64)]) -> FnReport {
    run_ro_cfg(code, fn_end, readonly, &Config::default())
}

fn run_ro_cfg(code: &[u8], fn_end: usize, readonly: &[(u64, u64)], cfg: &Config) -> FnReport {
    let ranges = [(BASE, BASE + fn_end as u64)];
    let nocap = |c: Callee| c == Callee::Direct(MEMCPY);
    let inp = FnInput {
        base: BASE,
        bytes: code,
        ranges: &ranges,
        entry: BASE,
        frame_reg: None,
        allocs: &[],
        saves: &[],
        handler: false,
        unwind_ok: true,
        nocapture: &nocap,
        max4_arg: None,
        readonly,
        read_mem: None,
        find_chain_frag: None,
    };
    analyze(&inp, cfg)
}

/// Build a Clang-style RIP-relative 32-bit offset switch table:
///   sub rsp, 0x28
///   add edx, 2; cmp edx, 2; ja default
///   lea rax, [rip + table]; movsxd rdx, [rax + rdx*4]; add rdx, rax; jmp rdx
/// `escape_case1`: if true, case 1 stores `&local` to a global.
/// `corrupt_target`: if true, entry 2 points outside the function.
fn build_clang_switch(escape_case1: bool, corrupt_target: bool) -> (Vec<u8>, usize, u64, usize) {
    let mut a = CodeAssembler::new(64).unwrap();
    let mut tbl = a.create_label();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut c2 = a.create_label();
    let mut def = a.create_label();
    let mut done = a.create_label();
    let mut glob = a.create_label();

    a.sub(rsp, 0x28).unwrap();
    a.mov(qword_ptr(rsp + 0x10), rcx).unwrap();
    a.add(edx, 2).unwrap();
    a.cmp(edx, 2).unwrap();
    a.ja(def).unwrap();
    a.lea(rax, ptr(tbl)).unwrap();
    a.movsxd(rdx, dword_ptr(rax + rdx * 4)).unwrap();
    a.add(rdx, rax).unwrap();
    a.jmp(rdx).unwrap();

    a.set_label(&mut c0).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x10)).unwrap();
    a.jmp(done).unwrap();

    a.set_label(&mut c1).unwrap();
    if escape_case1 {
        a.lea(r8, ptr(rsp + 0x10)).unwrap();
        a.mov(qword_ptr(glob), r8).unwrap();
    } else {
        a.mov(qword_ptr(rsp + 0x18), rcx).unwrap();
    }
    a.jmp(done).unwrap();

    a.set_label(&mut c2).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x18)).unwrap();
    a.jmp(done).unwrap();

    a.set_label(&mut def).unwrap();
    a.xor(eax, eax).unwrap();

    a.set_label(&mut done).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();

    // End of function code; table + global follow in `.rdata`.
    a.set_label(&mut tbl).unwrap();
    a.dd(&[0, 0, 0]).unwrap();
    a.set_label(&mut glob).unwrap();
    a.dq(&[0]).unwrap();

    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let targets = [
        res.label_ip(&c0).unwrap(),
        res.label_ip(&c1).unwrap(),
        if corrupt_target {
            BASE + 0x9000
        } else {
            res.label_ip(&c2).unwrap()
        },
    ];
    let tbl_off = (tbl_va - BASE) as usize;
    for (k, t) in targets.iter().enumerate() {
        let rel = (*t as i64 - tbl_va as i64) as i32;
        bytes[tbl_off + k * 4..tbl_off + (k + 1) * 4].copy_from_slice(&rel.to_le_bytes());
    }
    (bytes, fn_end, tbl_va, 12)
}

#[test]
fn switch_table_clang_32bit_private_proven() {
    let (bytes, fn_end, tbl_va, tbl_len) = build_clang_switch(false, false);
    let ro = [(BASE, tbl_va + tbl_len as u64)];
    let r = run_ro(&bytes, fn_end, &ro);
    assert_eq!(r.status, Status::Private, "{r:?}");
    // All 4 stack slot accesses (initial store + cases 0, 1, 2) must be proven!
    assert_eq!(r.exact.len(), 4, "{r:?}");

    // Same switch table in a writable section (not in `readonly`) MUST bail!
    let r_rw = run_ro(&bytes, fn_end, &[(BASE, tbl_va)]);
    assert_eq!(r_rw.status, Status::Bailed(Bail::IndirectJump));
    assert!(proven(&r_rw).is_empty());
}

#[test]
fn switch_table_one_case_escapes_only_on_its_own_path() {
    let (bytes, fn_end, tbl_va, tbl_len) = build_clang_switch(true, false);
    let ro = [(BASE, tbl_va + tbl_len as u64)];
    let r = run_ro(&bytes, fn_end, &ro);
    assert_eq!(r.status, Status::Escaped(Escape::Store), "{r:?}");
    // The entry store and the case 0 / case 2 loads never follow case 1's
    // publish; nothing after it touches the frame.
    let rsp_pcs = pcs_with_base(&bytes[..fn_end], Register::RSP);
    assert_eq!(rsp_pcs.len(), 3);
    assert_eq!(proven(&r), rsp_pcs);
    let whole = run_ro_cfg(&bytes, fn_end, &ro, &Config::WHOLE_FRAME);
    assert_eq!(whole.status, Status::Escaped(Escape::Store));
    assert!(proven(&whole).is_empty());
}

#[test]
fn switch_table_out_of_function_target_bails() {
    let (bytes, fn_end, tbl_va, tbl_len) = build_clang_switch(false, true);
    let ro = [(BASE, tbl_va + tbl_len as u64)];
    let r = run_ro(&bytes, fn_end, &ro);
    assert_eq!(r.status, Status::Bailed(Bail::IndirectJump), "{r:?}");
    assert!(proven(&r).is_empty());
}

#[test]
fn switch_table_msvc_rva_and_direct_qword_and_2level_byte() {
    // 1. MSVC ImageBase-relative 32-bit RVA table + `cmp; ja; movsxd`.
    let mut a = CodeAssembler::new(64).unwrap();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut def = a.create_label();
    let mut done = a.create_label();
    let mut tbl = a.create_label();
    let mut img_base_lbl = a.create_label();

    a.set_label(&mut img_base_lbl).unwrap();
    a.sub(rsp, 0x28).unwrap();
    a.mov(qword_ptr(rsp + 0x10), rcx).unwrap();
    a.cmp(edx, 1).unwrap();
    a.ja(def).unwrap();
    a.movsxd(rax, edx).unwrap();
    a.lea(rcx, ptr(img_base_lbl)).unwrap();
    // Placeholder disp32 patched below after we know `tbl - img_base_lbl`.
    let mut load_lbl = a.create_label();
    a.set_label(&mut load_lbl).unwrap();
    a.mov(edx, dword_ptr(rcx + rax * 4 + 0x1234)).unwrap();
    a.add(rdx, rcx).unwrap();
    a.jmp(rdx).unwrap();
    a.set_label(&mut c0).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x10)).unwrap();
    a.jmp(done).unwrap();
    a.set_label(&mut c1).unwrap();
    a.mov(qword_ptr(rsp + 0x18), rcx).unwrap();
    a.jmp(done).unwrap();
    a.set_label(&mut def).unwrap();
    a.xor(eax, eax).unwrap();
    a.set_label(&mut done).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    a.set_label(&mut tbl).unwrap();
    a.dd(&[0, 0]).unwrap();

    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let tbl_rva = (tbl_va - BASE) as u32;
    // Patch the disp32 `0x1234` in `mov edx, [rcx + rax*4 + disp32]`.
    let load_off = (res.label_ip(&load_lbl).unwrap() - BASE) as usize;
    let pos = bytes[load_off..load_off + 10]
        .windows(4)
        .position(|w| w == 0x1234u32.to_le_bytes())
        .unwrap();
    bytes[load_off + pos..load_off + pos + 4].copy_from_slice(&tbl_rva.to_le_bytes());
    let tbl_off = tbl_rva as usize;
    for (k, lbl) in [&c0, &c1].iter().enumerate() {
        let rva = (res.label_ip(lbl).unwrap() - BASE) as u32;
        bytes[tbl_off + k * 4..tbl_off + (k + 1) * 4].copy_from_slice(&rva.to_le_bytes());
    }
    let r = run_ro(&bytes, fn_end, &[(BASE, tbl_va + 8)]);
    assert_eq!(r.status, Status::Private, "{r:?}");
    assert_eq!(r.exact.len(), 3, "{r:?}");

    // 2. Direct `jmp qword ptr [base + idx*8]` with `cmp; jbe` (taken edge bounded!).
    let mut a = CodeAssembler::new(64).unwrap();
    let mut sw = a.create_label();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut done = a.create_label();
    let mut tbl = a.create_label();

    a.sub(rsp, 0x28).unwrap();
    a.mov(qword_ptr(rsp + 0x10), rcx).unwrap();
    a.cmp(ecx, 1).unwrap();
    a.jbe(sw).unwrap();
    a.xor(eax, eax).unwrap();
    a.jmp(done).unwrap();
    a.set_label(&mut sw).unwrap();
    a.mov(eax, ecx).unwrap();
    a.lea(rdx, ptr(tbl)).unwrap();
    a.jmp(qword_ptr(rdx + rax * 8)).unwrap();
    a.set_label(&mut c0).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x10)).unwrap();
    a.jmp(done).unwrap();
    a.set_label(&mut c1).unwrap();
    a.mov(qword_ptr(rsp + 0x18), rdx).unwrap();
    a.set_label(&mut done).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    a.set_label(&mut tbl).unwrap();
    a.dq(&[0, 0]).unwrap();

    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let tbl_off = (tbl_va - BASE) as usize;
    for (k, lbl) in [&c0, &c1].iter().enumerate() {
        let va = res.label_ip(lbl).unwrap();
        bytes[tbl_off + k * 8..tbl_off + (k + 1) * 8].copy_from_slice(&va.to_le_bytes());
    }
    let r = run_ro(&bytes, fn_end, &[(BASE, tbl_va + 16)]);
    assert_eq!(r.status, Status::Private, "{r:?}");
    assert_eq!(r.exact.len(), 3, "{r:?}");
}

#[test]
fn unbounded_or_signed_or_clobbered_indirect_jumps_bail() {
    // 1. No bounds check at all (Clang unreachable-default enum switch).
    let mut a = CodeAssembler::new(64).unwrap();
    let mut tbl = a.create_label();
    let mut c0 = a.create_label();
    a.sub(rsp, 0x28).unwrap();
    a.mov(eax, ecx).unwrap();
    a.lea(rdx, ptr(tbl)).unwrap();
    a.movsxd(rax, dword_ptr(rdx + rax * 4)).unwrap();
    a.add(rax, rdx).unwrap();
    a.jmp(rax).unwrap();
    a.set_label(&mut c0).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    a.set_label(&mut tbl).unwrap();
    a.dd(&[0]).unwrap();
    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let rel = (res.label_ip(&c0).unwrap() as i64 - tbl_va as i64) as i32;
    bytes[(tbl_va - BASE) as usize..(tbl_va - BASE) as usize + 4]
        .copy_from_slice(&rel.to_le_bytes());
    assert_eq!(
        run_ro(&bytes, fn_end, &[(BASE, tbl_va + 4)]).status,
        Status::Bailed(Bail::IndirectJump)
    );

    // 2. Signed `jg` instead of unsigned `ja` MUST bail (negative index possible!).
    let mut a = CodeAssembler::new(64).unwrap();
    let mut tbl = a.create_label();
    let mut c0 = a.create_label();
    let mut def = a.create_label();
    a.sub(rsp, 0x28).unwrap();
    a.cmp(ecx, 0).unwrap();
    a.jg(def).unwrap();
    a.mov(eax, ecx).unwrap();
    a.lea(rdx, ptr(tbl)).unwrap();
    a.movsxd(rax, dword_ptr(rdx + rax * 4)).unwrap();
    a.add(rax, rdx).unwrap();
    a.jmp(rax).unwrap();
    a.set_label(&mut c0).unwrap();
    a.nop().unwrap();
    a.set_label(&mut def).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    a.set_label(&mut tbl).unwrap();
    a.dd(&[0]).unwrap();
    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let rel = (res.label_ip(&c0).unwrap() as i64 - tbl_va as i64) as i32;
    bytes[(tbl_va - BASE) as usize..(tbl_va - BASE) as usize + 4]
        .copy_from_slice(&rel.to_le_bytes());
    assert_eq!(
        run_ro(&bytes, fn_end, &[(BASE, tbl_va + 4)]).status,
        Status::Bailed(Bail::IndirectJump)
    );

    // 3. 32-bit `cmp ecx, 0; ja` without zero/sign-extending `rcx` MUST bail
    //    (upper 32 bits of `rcx` could be non-zero!).
    let mut a = CodeAssembler::new(64).unwrap();
    let mut tbl = a.create_label();
    let mut c0 = a.create_label();
    let mut def = a.create_label();
    a.sub(rsp, 0x28).unwrap();
    a.cmp(ecx, 0).unwrap();
    a.ja(def).unwrap();
    a.lea(rdx, ptr(tbl)).unwrap();
    a.movsxd(rax, dword_ptr(rdx + rcx * 4)).unwrap();
    a.add(rax, rdx).unwrap();
    a.jmp(rax).unwrap();
    a.set_label(&mut c0).unwrap();
    a.nop().unwrap();
    a.set_label(&mut def).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    a.set_label(&mut tbl).unwrap();
    a.dd(&[0]).unwrap();
    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let rel = (res.label_ip(&c0).unwrap() as i64 - tbl_va as i64) as i32;
    bytes[(tbl_va - BASE) as usize..(tbl_va - BASE) as usize + 4]
        .copy_from_slice(&rel.to_le_bytes());
    assert_eq!(
        run_ro(&bytes, fn_end, &[(BASE, tbl_va + 4)]).status,
        Status::Bailed(Bail::IndirectJump)
    );

    // 4. Flags clobbered between `cmp` and `ja` MUST bail!
    let mut a = CodeAssembler::new(64).unwrap();
    let mut tbl = a.create_label();
    let mut c0 = a.create_label();
    let mut def = a.create_label();
    a.sub(rsp, 0x28).unwrap();
    a.cmp(ecx, 0).unwrap();
    a.test(edx, edx).unwrap(); // clobbers CF/ZF!
    a.ja(def).unwrap();
    a.mov(eax, ecx).unwrap();
    a.lea(rdx, ptr(tbl)).unwrap();
    a.movsxd(rax, dword_ptr(rdx + rax * 4)).unwrap();
    a.add(rax, rdx).unwrap();
    a.jmp(rax).unwrap();
    a.set_label(&mut c0).unwrap();
    a.nop().unwrap();
    a.set_label(&mut def).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    a.set_label(&mut tbl).unwrap();
    a.dd(&[0]).unwrap();
    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let tbl_va = res.label_ip(&tbl).unwrap();
    let fn_end = (tbl_va - BASE) as usize;
    let rel = (res.label_ip(&c0).unwrap() as i64 - tbl_va as i64) as i32;
    bytes[(tbl_va - BASE) as usize..(tbl_va - BASE) as usize + 4]
        .copy_from_slice(&rel.to_le_bytes());
    assert_eq!(
        run_ro(&bytes, fn_end, &[(BASE, tbl_va + 4)]).status,
        Status::Bailed(Bail::IndirectJump)
    );
}

fn put_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Build a minimal valid mapped PE32+ image with `.text` (RX), `.rdata` (R,
/// containing `UNWIND_INFO` + imports), and `.pdata` (R, containing two primary
/// functions plus one `UNW_FLAG_CHAININFO` cold fragment).
fn synthetic_pe_with_chain(base: u64) -> Vec<u8> {
    let mut img = alloc::vec![0u8; 0x5000];
    img[0] = b'M';
    img[1] = b'Z';
    let lfanew = 0x80usize;
    put_u32(&mut img, 0x3c, lfanew as u32);
    img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    put_u16(&mut img, lfanew + 4, 0x8664); // AMD64
    put_u16(&mut img, lfanew + 6, 3); // 3 sections
    let opt_size = 0xf0usize;
    put_u16(&mut img, lfanew + 20, opt_size as u16);

    let opt = lfanew + 24;
    put_u16(&mut img, opt, 0x20b); // PE32+
    put_u64(&mut img, opt + 24, base); // ImageBase
    put_u32(&mut img, opt + 32, 0x1000); // SectionAlignment
    put_u32(&mut img, opt + 56, 0x5000); // SizeOfImage
    put_u32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

    // Data directories: DIR_IMPORT (1) at 0x2400, DIR_EXCEPTION (3) at 0x3000 (3 entries = 36 B).
    put_u32(&mut img, opt + 112 + 8, 0x2400);
    put_u32(&mut img, opt + 112 + 12, 40);
    put_u32(&mut img, opt + 112 + 3 * 8, 0x3000);
    put_u32(&mut img, opt + 112 + 3 * 8 + 4, 36);

    // Sections: .text (RX 0x1000..0x2000), .rdata (R 0x2000..0x3000), .pdata (R 0x3000..0x4000).
    let sec = opt + opt_size;
    let sections: [(&[u8], u32, u32, u32); 3] = [
        (b".text", 0x1000, 0x1000, 0x6000_0020),
        (b".rdata", 0x2000, 0x1000, 0x4000_0040),
        (b".pdata", 0x3000, 0x1000, 0x4000_0040),
    ];
    for (i, (name, va, vsz, chars)) in sections.iter().enumerate() {
        let o = sec + i * 40;
        img[o..o + name.len()].copy_from_slice(name);
        put_u32(&mut img, o + 8, *vsz);
        put_u32(&mut img, o + 12, *va);
        put_u32(&mut img, o + 16, *vsz);
        put_u32(&mut img, o + 36, *chars);
    }

    // Import table at 0x2400: imports `memchr` at IAT slot 0x2500.
    put_u32(&mut img, 0x2400, 0x2480); // INT
    put_u32(&mut img, 0x2400 + 12, 0x24c0); // DLL name
    put_u32(&mut img, 0x2400 + 16, 0x2500); // IAT
    put_u64(&mut img, 0x2480, 0x2520); // hint/name RVA
    img[0x24c0..0x24cb].copy_from_slice(b"ucrtbase\0\0\0");
    img[0x2522..0x2529].copy_from_slice(b"memchr\0");

    // Primary fn1 at RVA 0x1100: calls `memchr` on `&local` via IAT slot 0x2500,
    // jumps to cold fragment at 0x1300.
    let fn1_va = base + 0x1100;
    let frag_va = base + 0x1300;
    let iat_memchr_va = base + 0x2500;
    let mut a = CodeAssembler::new(64).unwrap();
    let mut call_site = a.create_label();
    a.sub(rsp, 0x38).unwrap();
    a.mov(qword_ptr(rsp + 0x20), rcx).unwrap();
    a.lea(rcx, ptr(rsp + 0x20)).unwrap();
    a.set_label(&mut call_site).unwrap();
    a.db(&[0xff, 0x15, 0, 0, 0, 0]).unwrap(); // call qword ptr [rip + rel32]
    a.test(edx, edx).unwrap();
    a.je(frag_va).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x20)).unwrap();
    a.add(rsp, 0x38).unwrap();
    a.ret().unwrap();
    let res = a
        .assemble_options(
            fn1_va,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut fn1_code = res.inner.code_buffer.clone();
    let call_ip = res.label_ip(&call_site).unwrap();
    let call_off = (call_ip - fn1_va) as usize;
    let rel = (iat_memchr_va as i64 - (call_ip as i64 + 6)) as i32;
    fn1_code[call_off + 2..call_off + 6].copy_from_slice(&rel.to_le_bytes());
    img[0x1100..0x1100 + fn1_code.len()].copy_from_slice(&fn1_code);

    // Primary fn2 at RVA 0x1200: simple escaping function (returns `&local`).
    let fn2_va = base + 0x1200;
    let mut a = CodeAssembler::new(64).unwrap();
    a.sub(rsp, 0x28).unwrap();
    a.lea(rax, ptr(rsp + 0x10)).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    let fn2_code = a.assemble(fn2_va).unwrap();
    img[0x1200..0x1200 + fn2_code.len()].copy_from_slice(&fn2_code);

    // Cold chained fragment of fn1 at RVA 0x1300.
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(qword_ptr(rsp + 0x28), r8).unwrap();
    a.xor(eax, eax).unwrap();
    a.add(rsp, 0x38).unwrap();
    a.ret().unwrap();
    let frag_code = a.assemble(frag_va).unwrap();
    img[0x1300..0x1300 + frag_code.len()].copy_from_slice(&frag_code);

    // UNWIND_INFO in `.rdata`:
    //   0x2100: primary (version 1, flags 0, 0 codes)
    img[0x2100] = 1;
    //   0x2120: chained (version 1, UNW_FLAG_CHAININFO=4 -> 1 | (4 << 3) = 0x21, 0 codes, primary begin = 0x1100)
    img[0x2120] = 1 | (pe::UNW_FLAG_CHAININFO << 3);
    put_u32(&mut img, 0x2124, 0x1100);
    put_u32(&mut img, 0x2128, 0x1100 + fn1_code.len() as u32);
    put_u32(&mut img, 0x212c, 0x2100);

    // `.pdata` sorted by BeginAddress:
    //   [0]: fn1  [0x1100, 0x1100+len) -> 0x2100
    put_u32(&mut img, 0x3000, 0x1100);
    put_u32(&mut img, 0x3004, 0x1100 + fn1_code.len() as u32);
    put_u32(&mut img, 0x3008, 0x2100);
    //   [1]: fn2  [0x1200, 0x1200+len) -> 0x2100
    put_u32(&mut img, 0x300c, 0x1200);
    put_u32(&mut img, 0x3010, 0x1200 + fn2_code.len() as u32);
    put_u32(&mut img, 0x3014, 0x2100);
    //   [2]: frag [0x1300, 0x1300+len) -> 0x2120 (chained to fn1!)
    put_u32(&mut img, 0x3018, 0x1300);
    put_u32(&mut img, 0x301c, 0x1300 + frag_code.len() as u32);
    put_u32(&mut img, 0x3020, 0x2120);

    img
}

#[test]
fn lazy_module_resolves_chained_fragments_caches_and_matches_eager() {
    let base = 0x1_4000_0000u64;
    let img_bytes = synthetic_pe_with_chain(base);

    // Eager reference.
    let eager_img = Image::parse(base, &img_bytes).unwrap();
    let cfg = Config::default();
    let eager_fn1 = analyze_function(
        &eager_img,
        eager_img.function_at(base + 0x1100).unwrap(),
        &cfg,
    );
    assert_eq!(eager_fn1.status, Status::Private, "{eager_fn1:?}");
    // Exact slots: initial store + primary load + cold fragment store = 3!
    assert_eq!(eager_fn1.exact.len(), 3, "{eager_fn1:?}");

    // Lazy via `read_mem` callback (tracks read count to prove cache hits do 0 reads!).
    let reads = core::cell::Cell::new(0usize);
    let read_mem = |addr: u64, dst: &mut [u8]| {
        reads.set(reads.get() + 1);
        let Some(off) = addr.checked_sub(base).map(|o| o as usize) else {
            return false;
        };
        let Some(src) = img_bytes.get(off..off + dst.len()) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    };
    let mut lazy = LazyModule::from_reader(base, read_mem, cfg).unwrap();
    assert_eq!(lazy.cached_count(), 0);
    assert!(lazy.index().is_nocapture_slot(base + 0x2500));

    // Query a PC inside the cold chained fragment FIRST: must resolve to primary fn1,
    // discover both ranges, prove all 3 slots, and cache both primary and fragment!
    let h_frag = lazy.analyze_pc(base + 0x1300, read_mem).unwrap().clone();
    assert_eq!(h_frag.status, Status::Private);
    assert_eq!(h_frag.begin, base + 0x1100);
    assert_eq!(h_frag.frame_ranges, to_ranges(&eager_fn1.exact));
    assert_eq!(h_frag.frame_derived_ranges, to_ranges(&eager_fn1.derived));
    assert_eq!(lazy.cached_count(), 1);

    // Subsequent queries inside primary body OR fragment MUST hit cache with ZERO reads!
    let reads_after_first = reads.get();
    let h_prim = lazy.analyze_pc(base + 0x1108, read_mem).unwrap().clone();
    assert_eq!(h_prim, h_frag);
    let h_frag2 = lazy.analyze_pc(base + 0x1304, read_mem).unwrap().clone();
    assert_eq!(h_frag2, h_frag);
    assert_eq!(reads.get(), reads_after_first, "cache hit must do 0 reads");

    // Query fn2 (escapes): cached as Escaped(Return) with empty ranges.
    let h_fn2 = lazy.analyze_pc(base + 0x1200, read_mem).unwrap().clone();
    assert_eq!(h_fn2.status, Status::Escaped(Escape::Return));
    assert!(h_fn2.frame_ranges.is_empty());
    assert_eq!(lazy.cached_count(), 2);

    // Slice fast path produces identical results.
    let mut lazy_slice = LazyModule::from_bytes(base, &img_bytes, cfg).unwrap();
    let hs = lazy_slice
        .analyze_pc_slice(base + 0x1100, &img_bytes)
        .unwrap()
        .clone();
    assert_eq!(hs, h_frag);
    // Cold fragment was discovered on demand while analysing primary fn1 -> cached!
    assert_eq!(lazy_slice.get_cached(base + 0x1300), Some(&hs));
    // PC outside any `.pdata` function returns None.
    assert!(
        lazy_slice
            .analyze_pc_slice(base + 0x1000, &img_bytes)
            .is_none()
    );
}

#[test]
fn switch_table_msvc_2level_byte_index_table_proven() {
    // MSVC 2-level switch:
    //   cmp r10d, 3; ja def; movsxd rax, r10d
    //   lea r9, [rip + img_base]
    //   movzx eax, byte ptr [r9 + rax + byte_tbl_rva]
    //   mov ecx, dword ptr [r9 + rax*4 + rva_tbl_rva]
    //   add rcx, r9; jmp rcx
    let mut a = CodeAssembler::new(64).unwrap();
    let mut img_base_lbl = a.create_label();
    let mut byte_load = a.create_label();
    let mut rva_load = a.create_label();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut def = a.create_label();
    let mut done = a.create_label();
    let mut byte_tbl = a.create_label();
    let mut rva_tbl = a.create_label();

    a.set_label(&mut img_base_lbl).unwrap();
    a.sub(rsp, 0x28).unwrap();
    a.mov(qword_ptr(rsp + 0x10), rcx).unwrap();
    a.cmp(r10d, 3).unwrap();
    a.ja(def).unwrap();
    a.movsxd(rax, r10d).unwrap();
    a.lea(r9, ptr(img_base_lbl)).unwrap();
    a.set_label(&mut byte_load).unwrap();
    a.movzx(eax, byte_ptr(r9 + rax + 0x1111)).unwrap();
    a.set_label(&mut rva_load).unwrap();
    a.mov(ecx, dword_ptr(r9 + rax * 4 + 0x2222)).unwrap();
    a.add(rcx, r9).unwrap();
    a.jmp(rcx).unwrap();

    a.set_label(&mut c0).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x10)).unwrap();
    a.jmp(done).unwrap();

    a.set_label(&mut c1).unwrap();
    a.mov(qword_ptr(rsp + 0x18), rdx).unwrap();
    a.jmp(done).unwrap();

    a.set_label(&mut def).unwrap();
    a.xor(eax, eax).unwrap();

    a.set_label(&mut done).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();

    a.set_label(&mut byte_tbl).unwrap();
    a.db(&[0, 1, 0, 1]).unwrap(); // 4 entries mapping 0..=3 -> {0, 1}
    a.set_label(&mut rva_tbl).unwrap();
    a.dd(&[0, 0]).unwrap();

    let res = a
        .assemble_options(
            BASE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut bytes = res.inner.code_buffer.clone();
    let byte_tbl_va = res.label_ip(&byte_tbl).unwrap();
    let rva_tbl_va = res.label_ip(&rva_tbl).unwrap();
    let fn_end = (byte_tbl_va - BASE) as usize;
    let byte_tbl_rva = (byte_tbl_va - BASE) as u32;
    let rva_tbl_rva = (rva_tbl_va - BASE) as u32;

    let bl_off = (res.label_ip(&byte_load).unwrap() - BASE) as usize;
    let bpos = bytes[bl_off..bl_off + 12]
        .windows(4)
        .position(|w| w == 0x1111u32.to_le_bytes())
        .unwrap();
    bytes[bl_off + bpos..bl_off + bpos + 4].copy_from_slice(&byte_tbl_rva.to_le_bytes());

    let rl_off = (res.label_ip(&rva_load).unwrap() - BASE) as usize;
    let rpos = bytes[rl_off..rl_off + 12]
        .windows(4)
        .position(|w| w == 0x2222u32.to_le_bytes())
        .unwrap();
    bytes[rl_off + rpos..rl_off + rpos + 4].copy_from_slice(&rva_tbl_rva.to_le_bytes());

    let rva_off = rva_tbl_rva as usize;
    for (k, lbl) in [&c0, &c1].iter().enumerate() {
        let rva = (res.label_ip(lbl).unwrap() - BASE) as u32;
        bytes[rva_off + k * 4..rva_off + (k + 1) * 4].copy_from_slice(&rva.to_le_bytes());
    }

    let r = run_ro(&bytes, fn_end, &[(BASE, rva_tbl_va + 8)]);
    assert_eq!(r.status, Status::Private, "{r:?}");
    assert_eq!(r.exact.len(), 3, "{r:?}");
}

#[test]
fn expanded_nocapture_crt_list_and_return_taint() {
    for name in [
        &b"memchr"[..],
        b"wmemcpy",
        b"wmemmove",
        b"wmemset",
        b"wmemcmp",
        b"wmemchr",
        b"strnlen",
        b"wcslen",
        b"wcsnlen",
        b"strchr",
        b"wcschr",
        b"wcsrchr",
        b"wcsstr",
    ] {
        assert!(
            pe::NOCAPTURE_IMPORTS.contains(&name),
            "missing nocapture import {:?}",
            core::str::from_utf8(name)
        );
    }
    // `strtok` captures pointers into TLS/static state and must NEVER be listed.
    assert!(!pe::NOCAPTURE_IMPORTS.contains(&&b"strtok"[..]));
    assert!(!pe::NOCAPTURE_IMPORTS.contains(&&b"wcstok"[..]));

    // Calling a non-capturing routine with `&local` does not escape by itself,
    // its return value `rax` stays tainted (`MaybeFrame`): dereferencing `[rax]`
    // is NOT relaxed (could be NULL or heap arg), and returning `rax` escapes.
    let deref_ret = asm(|a| {
        a.sub(rsp, 0x38)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(MEMCPY)?; // e.g. memchr/strchr/wcschr returning pointer into buffer or NULL
        a.mov(edx, dword_ptr(rax))?; // MaybeFrame deref: MUST NOT be proven!
        a.xor(eax, eax)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let r = run(&deref_ret);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let is = insts(&deref_ret);
    assert_eq!(proven(&r), [is[1].ip()]);

    let ret_val = asm(|a| {
        a.sub(rsp, 0x38)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(MEMCPY)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&ret_val).status, Status::Escaped(Escape::Return));
}

/// Build a synthetic mapped PE32+ image with `.text` (`0x1000..0x2000`), an
/// optional gap (`0x2000..0x5000` when `sparse`), `.rdata` (`rdata_rva..+0x1000`),
/// and `.pdata` (`pdata_rva..+0x1000`). Contains:
/// - `fn_switch` (`0x1100`): bounded MSVC RVA switch table in `.rdata` + frame accesses +
///   direct call to import thunk (`0x1400`) jumping to `memchr` IAT slot + cold chained
///   fragment at `0x1300`.
/// - `fn_escape` (`0x1200`): escapes via return.
/// - `fn_handler` (`0x1280`): has `UNW_FLAG_EHANDLER`.
/// - `fn_in_hole` (`0x2100`, only when `sparse`): `.pdata` entry pointing into a hole
///   inside an executable section to verify clean bail without panics.
fn synthetic_pe_switch_and_sparse(base: u64, sparse: bool) -> (Vec<u8>, u32, u32) {
    let rdata_rva: u32 = if sparse { 0x5000 } else { 0x2000 };
    let pdata_rva: u32 = if sparse { 0x7000 } else { 0x4000 };
    let img_size: usize = if sparse { 0xa000 } else { 0x5000 };
    let mut img = alloc::vec![0u8; img_size];

    img[0] = b'M';
    img[1] = b'Z';
    let lfanew = 0x80usize;
    put_u32(&mut img, 0x3c, lfanew as u32);
    img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    put_u16(&mut img, lfanew + 4, 0x8664); // AMD64
    let nsec: u16 = if sparse { 4 } else { 3 };
    put_u16(&mut img, lfanew + 6, nsec);
    let opt_size = 0xf0usize;
    put_u16(&mut img, lfanew + 20, opt_size as u16);

    let opt = lfanew + 24;
    put_u16(&mut img, opt, 0x20b); // PE32+
    put_u64(&mut img, opt + 24, base);
    put_u32(&mut img, opt + 32, 0x1000);
    put_u32(&mut img, opt + 56, img_size as u32);
    put_u32(&mut img, opt + 108, 16);

    // Put imports & IAT on the second page of `.rdata` (`+0x1000`) so page 0
    // (holding `UNWIND_INFO` and the switch table) stays in `readonly`.
    let imp_rva = rdata_rva + 0x1400;
    let iat_rva = rdata_rva + 0x1500;
    let pdata_entries: u32 = if sparse { 5 } else { 4 };
    put_u32(&mut img, opt + 112 + 8, imp_rva); // DIR_IMPORT
    put_u32(&mut img, opt + 112 + 12, 40);
    put_u32(&mut img, opt + 112 + 3 * 8, pdata_rva); // DIR_EXCEPTION
    put_u32(&mut img, opt + 112 + 3 * 8 + 4, pdata_entries * 12);
    put_u32(&mut img, opt + 112 + 12 * 8, iat_rva); // DIR_IAT
    put_u32(&mut img, opt + 112 + 12 * 8 + 4, 16);

    let sec = opt + opt_size;
    let mut secs: Vec<(&[u8], u32, u32, u32)> = alloc::vec![
        (b".text", 0x1000, 0x1000, 0x6000_0020),
        (b".rdata", rdata_rva, 0x2000, 0x4000_0040),
        (b".pdata", pdata_rva, 0x1000, 0x4000_0040),
    ];
    if sparse {
        // Extra executable section sitting inside the unreadable hole [0x2000, 0x5000).
        secs.insert(1, (b".holex", 0x2000, 0x3000, 0x6000_0020));
    }
    for (i, (name, va, vsz, chars)) in secs.iter().enumerate() {
        let o = sec + i * 40;
        img[o..o + name.len()].copy_from_slice(name);
        put_u32(&mut img, o + 8, *vsz);
        put_u32(&mut img, o + 12, *va);
        put_u32(&mut img, o + 16, *vsz);
        put_u32(&mut img, o + 36, *chars);
    }

    // Import table: imports `memchr` at `iat_rva`.
    let int_rva = rdata_rva + 0x1480;
    let dll_rva = rdata_rva + 0x14c0;
    let hint_rva = rdata_rva + 0x1520;
    put_u32(&mut img, imp_rva as usize, int_rva);
    put_u32(&mut img, imp_rva as usize + 12, dll_rva);
    put_u32(&mut img, imp_rva as usize + 16, iat_rva);
    put_u64(&mut img, int_rva as usize, hint_rva as u64);
    img[dll_rva as usize..dll_rva as usize + 11].copy_from_slice(b"ucrtbase\0\0\0");
    img[hint_rva as usize + 2..hint_rva as usize + 9].copy_from_slice(b"memchr\0");

    // Import thunk at RVA 0x1400: `jmp qword ptr [rip + rel32]` -> `base + iat_rva`.
    let thunk_va = base + 0x1400;
    let iat_va = base + iat_rva as u64;
    let thunk_rel = (iat_va as i64 - (thunk_va as i64 + 6)) as i32;
    img[0x1400..0x1402].copy_from_slice(&[0xff, 0x25]);
    img[0x1402..0x1406].copy_from_slice(&thunk_rel.to_le_bytes());

    // Switch table in `.rdata` at `rdata_rva + 0x200` (2 x i32 relative to table VA).
    let tbl_rva = rdata_rva + 0x200;
    let tbl_va = base + tbl_rva as u64;

    // `fn_switch` at RVA 0x1100: bounded switch + non-capturing thunk call + cold fragment jump.
    let fn_va = base + 0x1100;
    let frag_va = base + 0x1300;
    let mut a = CodeAssembler::new(64).unwrap();
    let mut lea_tbl = a.create_label();
    let mut c0 = a.create_label();
    let mut c1 = a.create_label();
    let mut def = a.create_label();
    let mut done = a.create_label();
    a.sub(rsp, 0x38).unwrap();
    a.mov(qword_ptr(rsp + 0x20), rcx).unwrap();
    a.lea(rcx, ptr(rsp + 0x20)).unwrap();
    a.call(thunk_va).unwrap();
    a.cmp(edx, 1).unwrap();
    a.ja(def).unwrap();
    a.mov(eax, edx).unwrap();
    a.set_label(&mut lea_tbl).unwrap();
    a.db(&[0x4c, 0x8d, 0x05, 0, 0, 0, 0]).unwrap(); // lea r8, [rip + rel32]
    a.movsxd(rcx, dword_ptr(r8 + rax * 4)).unwrap();
    a.add(rcx, r8).unwrap();
    a.jmp(rcx).unwrap();
    a.set_label(&mut c0).unwrap();
    a.mov(rax, qword_ptr(rsp + 0x20)).unwrap();
    a.jmp(done).unwrap();
    a.set_label(&mut c1).unwrap();
    a.jmp(frag_va).unwrap();
    a.set_label(&mut def).unwrap();
    a.xor(eax, eax).unwrap();
    a.set_label(&mut done).unwrap();
    a.add(rsp, 0x38).unwrap();
    a.ret().unwrap();
    let res = a
        .assemble_options(
            fn_va,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let mut fn_code = res.inner.code_buffer.clone();
    let lea_ip = res.label_ip(&lea_tbl).unwrap();
    let lea_off = (lea_ip - fn_va) as usize;
    let lea_rel = (tbl_va as i64 - (lea_ip as i64 + 7)) as i32;
    fn_code[lea_off + 3..lea_off + 7].copy_from_slice(&lea_rel.to_le_bytes());
    img[0x1100..0x1100 + fn_code.len()].copy_from_slice(&fn_code);

    for (k, lbl) in [&c0, &c1].iter().enumerate() {
        let rel = (res.label_ip(lbl).unwrap() as i64 - tbl_va as i64) as i32;
        put_u32(&mut img, tbl_rva as usize + k * 4, rel as u32);
    }

    // `fn_escape` at RVA 0x1200.
    let mut a = CodeAssembler::new(64).unwrap();
    a.sub(rsp, 0x28).unwrap();
    a.lea(rax, ptr(rsp + 0x10)).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    let fn_esc_code = a.assemble(base + 0x1200).unwrap();
    img[0x1200..0x1200 + fn_esc_code.len()].copy_from_slice(&fn_esc_code);

    // `fn_handler` at RVA 0x1280.
    let mut a = CodeAssembler::new(64).unwrap();
    a.sub(rsp, 0x28).unwrap();
    a.mov(qword_ptr(rsp + 0x10), rcx).unwrap();
    a.add(rsp, 0x28).unwrap();
    a.ret().unwrap();
    let fn_hdl_code = a.assemble(base + 0x1280).unwrap();
    img[0x1280..0x1280 + fn_hdl_code.len()].copy_from_slice(&fn_hdl_code);

    // Cold chained fragment of `fn_switch` at RVA 0x1300.
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(qword_ptr(rsp + 0x28), r9).unwrap();
    a.xor(eax, eax).unwrap();
    a.add(rsp, 0x38).unwrap();
    a.ret().unwrap();
    let frag_code = a.assemble(frag_va).unwrap();
    img[0x1300..0x1300 + frag_code.len()].copy_from_slice(&frag_code);

    // UNWIND_INFO in `.rdata`:
    let uw_prim = rdata_rva + 0x100;
    let uw_hdl = rdata_rva + 0x110;
    let uw_chain = rdata_rva + 0x120;
    img[uw_prim as usize] = 1; // version 1, flags 0
    img[uw_hdl as usize] = 1 | (pe::UNW_FLAG_EHANDLER << 3);
    img[uw_chain as usize] = 1 | (pe::UNW_FLAG_CHAININFO << 3);
    put_u32(&mut img, uw_chain as usize + 4, 0x1100);
    put_u32(
        &mut img,
        uw_chain as usize + 8,
        0x1100 + fn_code.len() as u32,
    );
    put_u32(&mut img, uw_chain as usize + 12, uw_prim);

    // `.pdata` sorted by BeginAddress:
    let mut p = pdata_rva as usize;
    let mut push_entry = |img: &mut [u8], b: u32, e: u32, u: u32| {
        put_u32(img, p, b);
        put_u32(img, p + 4, e);
        put_u32(img, p + 8, u);
        p += 12;
    };
    push_entry(&mut img, 0x1100, 0x1100 + fn_code.len() as u32, uw_prim);
    push_entry(&mut img, 0x1200, 0x1200 + fn_esc_code.len() as u32, uw_prim);
    push_entry(&mut img, 0x1280, 0x1280 + fn_hdl_code.len() as u32, uw_hdl);
    push_entry(&mut img, 0x1300, 0x1300 + frag_code.len() as u32, uw_chain);
    if sparse {
        // Function body inside the unreadable hole [0x2000, 0x5000).
        push_entry(&mut img, 0x2100, 0x2120, uw_prim);
    }
    (img, rdata_rva, pdata_rva)
}

#[test]
fn analyze_va_with_reader_matches_analyze_va_on_normal_and_chained_pe() {
    let base = 0x1_4000_0000u64;
    let img_bytes = synthetic_pe_with_chain(base);
    let cfg = Config::default();

    let slice_reader = |va: u64, dst: &mut [u8]| -> bool {
        let Some(off) = va.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
            return false;
        };
        let Some(end) = off.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = img_bytes.get(off..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    };

    let idx_bytes = PdataIndex::parse(base, &img_bytes).unwrap();
    let idx_reader = PdataIndex::parse_with_reader(base, slice_reader).unwrap();
    assert_eq!(idx_reader, idx_bytes);

    for pc in [
        base + 0x1100, // primary fn1 entry
        base + 0x1108, // primary fn1 middle
        base + 0x1200, // escaping fn2
        base + 0x1300, // cold chained fragment of fn1
        base + 0x1304, // middle of cold chained fragment
        base + 0x1000, // outside any .pdata function
        base - 0x10,   // below image base
        base + 0x9000, // past image end
    ] {
        let want = analyze_va(&idx_bytes, &img_bytes, pc, &cfg);
        let got = analyze_va_with_reader(&idx_reader, pc, &slice_reader, &cfg);
        assert_eq!(got, want, "mismatch at pc={pc:#x}");
    }

    // Primary and cold chained fragment both prove the exact same 3 frame slots.
    let (b, e, fr, fd) =
        analyze_va_with_reader(&idx_reader, base + 0x1100, &slice_reader, &cfg).unwrap();
    assert_eq!(b, 0x1100);
    assert!(e > b);
    assert!(!fr.is_empty());
    assert!(fd.is_empty());
    assert_eq!(
        analyze_va_with_reader(&idx_reader, base + 0x1300, &slice_reader, &cfg).unwrap(),
        (b, e, fr, fd)
    );
}

#[test]
fn analyze_va_with_reader_matches_analyze_va_on_switch_table_pe() {
    let base = 0x1_8000_0000u64;
    let (img_bytes, _, _) = synthetic_pe_switch_and_sparse(base, false);
    let cfg = Config::default();

    let slice_reader = |va: u64, dst: &mut [u8]| -> bool {
        let Some(off) = va.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
            return false;
        };
        let Some(end) = off.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = img_bytes.get(off..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    };

    let idx_bytes = PdataIndex::parse(base, &img_bytes).unwrap();
    let idx_reader = PdataIndex::parse_with_reader(base, slice_reader).unwrap();
    assert_eq!(idx_reader, idx_bytes);

    for pc in [
        base + 0x1100, // switch table + import thunk + chained fragment
        base + 0x1300, // chained fragment entry
        base + 0x1200, // escaping function
        base + 0x1280, // UNW_FLAG_EHANDLER function
        base + 0x1400, // import thunk (not in .pdata)
    ] {
        let want = analyze_va(&idx_bytes, &img_bytes, pc, &cfg);
        let got = analyze_va_with_reader(&idx_reader, pc, &slice_reader, &cfg);
        assert_eq!(got, want, "mismatch at pc={pc:#x}");
    }

    // Verify switch table + thunk + chained fragment actually proved all 3 slots
    // (entry store, case 0 load, cold fragment store).
    let (b, _, fr, _) =
        analyze_va_with_reader(&idx_reader, base + 0x1100, &slice_reader, &cfg).unwrap();
    assert_eq!(b, 0x1100);
    assert_eq!(fr.len(), 3, "expected 3 proven frame slot ranges: {fr:?}");
    // Handler function returns Some with empty ranges.
    let (hb, he, hfr, hfd) =
        analyze_va_with_reader(&idx_reader, base + 0x1280, &slice_reader, &cfg).unwrap();
    assert_eq!(hb, 0x1280);
    assert!(he > hb);
    assert!(hfr.is_empty() && hfd.is_empty());
}

#[test]
fn analyze_va_with_reader_handles_sparse_image_with_unreadable_hole() {
    let base = 0x2_0000_0000u64;
    let (img_bytes, rdata_rva, pdata_rva) = synthetic_pe_switch_and_sparse(base, true);
    let cfg = Config::default();

    // Readable spans: headers + `.text` [0x0000, 0x2000), `.rdata` + `.pdata` [0x5000, 0x8000).
    // Unreadable holes: [0x2000, 0x5000) and [0x8000, 0xa000).
    let readable_spans = [
        (base, base + 0x2000),
        (base + rdata_rva as u64, base + pdata_rva as u64 + 0x1000),
    ];
    let hole_hits = core::cell::Cell::new(0usize);
    let sparse_reader = |va: u64, dst: &mut [u8]| -> bool {
        if dst.is_empty() {
            return true;
        }
        let Some(end) = va.checked_add(dst.len() as u64) else {
            return false;
        };
        let i = readable_spans.partition_point(|&(a, _)| a <= va);
        if i == 0 || end > readable_spans[i - 1].1 {
            hole_hits.set(hole_hits.get() + 1);
            return false;
        }
        let off = (va - base) as usize;
        dst.copy_from_slice(&img_bytes[off..off + dst.len()]);
        true
    };

    let idx_full = PdataIndex::parse(base, &img_bytes).unwrap();
    let idx_sparse = PdataIndex::parse_with_reader(base, sparse_reader).unwrap();
    assert_eq!(idx_sparse, idx_full);
    assert_eq!(
        hole_hits.get(),
        0,
        "PE/index parsing must not touch unreadable holes"
    );

    // Readable functions (primary with switch table + thunk + chained fragment,
    // cold fragment, escaping function, handler) all succeed identically to full slice.
    for pc in [base + 0x1100, base + 0x1300, base + 0x1200, base + 0x1280] {
        let want = analyze_va(&idx_full, &img_bytes, pc, &cfg);
        let got = analyze_va_with_reader(&idx_sparse, pc, &sparse_reader, &cfg);
        assert_eq!(got, want, "sparse mismatch at pc={pc:#x}");
    }
    let (_, _, fr, _) =
        analyze_va_with_reader(&idx_sparse, base + 0x1100, &sparse_reader, &cfg).unwrap();
    assert_eq!(fr.len(), 3, "expected 3 proven frame slot ranges: {fr:?}");
    assert_eq!(
        hole_hits.get(),
        0,
        "analysing readable functions must not read holes"
    );

    // Function whose `.pdata` range lies inside the unreadable hole [0x2000, 0x5000):
    // must bail cleanly with empty proof ranges (no panic, no out-of-bounds).
    let (hb, he, hfr, hfd) =
        analyze_va_with_reader(&idx_sparse, base + 0x2100, &sparse_reader, &cfg).unwrap();
    assert_eq!((hb, he), (0x2100, 0x2120));
    assert!(hfr.is_empty() && hfd.is_empty());
    assert!(hole_hits.get() > 0);

    // PC in the trailing unreadable hole (not in `.pdata`) returns None cleanly.
    assert!(analyze_va_with_reader(&idx_sparse, base + 0x8500, &sparse_reader, &cfg).is_none());
}

// ---------------------------------------------------------------------------
// Win64 local nocapture callee summary tests (positive + adversarial)
// ---------------------------------------------------------------------------

/// Helper for assembling multiple functions into one flat buffer at `BASE`,
/// returning `(buffer, ranges)` where `ranges[0]` is the caller and
/// `ranges[1..]` are local `.pdata` callees (or leaves when `is_leaf[k]`).
fn run_local_callees(
    funcs: &[(&[u8], bool, bool)], // (bytes, has_pdata, has_handler)
    caller_entry_idx: usize,
) -> (FnReport, Vec<(u64, u64)>) {
    let mut buf = Vec::new();
    let mut meta: Vec<(u64, u64, bool, bool)> = Vec::new();
    for &(code, has_pdata, has_handler) in funcs {
        // Align each function to 16 bytes.
        while buf.len() % 16 != 0 {
            buf.push(0xcc);
        }
        let start = BASE + buf.len() as u64;
        buf.extend_from_slice(code);
        let end = BASE + buf.len() as u64;
        meta.push((start, end, has_pdata, has_handler));
    }
    let sec_start = BASE;
    let sec_end = BASE + buf.len() as u64;
    let (c_start, c_end, _, _) = meta[caller_entry_idx];
    let caller_ranges = [(c_start, c_end)];
    let nocap = |c: Callee| c == Callee::Direct(MEMCPY);
    let resolve = |va: u64| -> Option<escape::LocalCallee> {
        for &(s, e, has_pdata, has_handler) in &meta {
            if va >= s && va < e && has_pdata {
                if va != s || has_handler {
                    return None;
                }
                return Some(escape::LocalCallee::Pdata { begin: s, end: e });
            }
        }
        if va >= sec_start && va < sec_end {
            Some(escape::LocalCallee::Leaf { sec_start, sec_end })
        } else {
            None
        }
    };
    let inp = FnInput {
        base: BASE,
        bytes: &buf,
        ranges: &caller_ranges,
        entry: c_start,
        frame_reg: None,
        allocs: &[],
        saves: &[],
        handler: false,
        unwind_ok: true,
        nocapture: &nocap,
        max4_arg: None,
        readonly: &[],
        read_mem: None,
        find_chain_frag: None,
    };
    let rep = escape::analyze_discovered(&inp, &Config::default(), Some(&resolve), None).0;
    let spans: Vec<(u64, u64)> = meta.iter().map(|&(s, e, _, _)| (s, e)).collect();
    (rep, spans)
}

fn asm_at(ip: u64, f: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
    let mut a = CodeAssembler::new(64).unwrap();
    f(&mut a).unwrap();
    a.assemble(ip).unwrap()
}

#[test]
fn local_nocap_leaf_all_arg_regs_and_vec3_normalize() {
    // Place caller at BASE, leaf helper at BASE + 0x100 (no .pdata entry: pure Win64 leaf).
    let helper_va = BASE + 0x100;
    let caller = asm_at(BASE, |a| {
        a.sub(rsp, 0x68)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        a.mov(qword_ptr(rsp + 0x30), rdx)?;
        a.mov(qword_ptr(rsp + 0x40), r8)?;
        a.mov(qword_ptr(rsp + 0x50), r9)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.lea(rdx, ptr(rsp + 0x30))?;
        a.lea(r8, ptr(rsp + 0x40))?;
        a.lea(r9, ptr(rsp + 0x50))?;
        a.call(helper_va)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x68)?;
        a.ret()
    });
    // Leaf helper reads floats from rdx/r8/r9, normalizes, writes back to [rcx], returns int 0.
    let helper = asm_at(helper_va, |a| {
        a.movss(xmm0, dword_ptr(rdx))?;
        a.addss(xmm0, dword_ptr(r8))?;
        a.addss(xmm0, dword_ptr(r9))?;
        a.sqrtss(xmm1, xmm0)?;
        a.divss(xmm0, xmm1)?;
        a.movss(dword_ptr(rcx), xmm0)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    let mut buf = caller.clone();
    buf.resize(0x100, 0xcc);
    buf.extend_from_slice(&helper);
    let caller_ranges = [(BASE, BASE + caller.len() as u64)];
    let sec_end = BASE + buf.len() as u64;
    let nocap = |_: Callee| false;
    let resolve = |va: u64| -> Option<escape::LocalCallee> {
        if va >= BASE && va < BASE + caller.len() as u64 {
            return (va == BASE).then_some(escape::LocalCallee::Pdata {
                begin: BASE,
                end: BASE + caller.len() as u64,
            });
        }
        (va >= BASE && va < sec_end).then_some(escape::LocalCallee::Leaf {
            sec_start: BASE,
            sec_end,
        })
    };
    let inp = FnInput {
        base: BASE,
        bytes: &buf,
        ranges: &caller_ranges,
        entry: BASE,
        frame_reg: None,
        allocs: &[],
        saves: &[],
        handler: false,
        unwind_ok: true,
        nocapture: &nocap,
        max4_arg: None,
        readonly: &[],
        read_mem: None,
        find_chain_frag: None,
    };
    let r = escape::analyze_discovered(&inp, &Config::default(), Some(&resolve), None).0;
    assert_eq!(r.status, Status::Private, "{r:?}");
    assert!(r.exact.len() >= 5, "expected >= 5 proven slots: {r:?}");
}

#[test]
fn local_nocap_depth2_nested_and_static_memcpy_loop_and_r11_epilogue() {
    // Caller -> helper1 (.pdata, uses MSVC shadow-space rbx save + `lea r11` epilogue + calls helper2)
    //        -> helper2 (.pdata, static byte-loop memcpy returning original `dst` in `rax`).
    let h1_va = BASE + 0x100;
    let h2_va = BASE + 0x200;
    let caller = asm_at(BASE, |a| {
        a.sub(rsp, 0x48)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.mov(r8d, 8)?;
        a.call(h1_va)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    let h1 = asm_at(h1_va, |a| {
        // MSVC-style prologue saving non-volatile rbx in shadow space + spilling rcx to own stack
        a.mov(qword_ptr(rsp + 0x08), rbx)?;
        a.sub(rsp, 0x38)?;
        a.mov(rbx, rcx)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        // Also test MSVC MemoryBarrier() idiom on own stack frame.
        a.lock().or(dword_ptr(rsp), 0)?;
        a.mov(rcx, qword_ptr(rsp + 0x20))?;
        a.call(h2_va)?;
        // Ignore h2's returned `rax` (`&local`), return plain int 1.
        a.mov(eax, 1)?;
        a.lea(r11, ptr(rsp + 0x38))?;
        a.mov(rbx, qword_ptr(r11 + 0x08))?;
        a.mov(rsp, r11)?;
        a.ret()
    });
    let h2 = asm_at(h2_va, |a| {
        let mut lp = a.create_label();
        let mut done = a.create_label();
        a.mov(rax, rcx)?;
        a.test(r8, r8)?;
        a.je(done)?;
        a.set_label(&mut lp)?;
        a.mov(r9b, byte_ptr(rdx))?;
        a.mov(byte_ptr(rcx), r9b)?;
        a.inc(rcx)?;
        a.inc(rdx)?;
        a.dec(r8)?;
        a.jne(lp)?;
        a.set_label(&mut done)?;
        a.ret()
    });

    let mut buf = caller.clone();
    buf.resize(0x100, 0xcc);
    buf.extend_from_slice(&h1);
    buf.resize(0x200, 0xcc);
    buf.extend_from_slice(&h2);

    let caller_ranges = [(BASE, BASE + caller.len() as u64)];
    let h1_end = h1_va + h1.len() as u64;
    let h2_end = h2_va + h2.len() as u64;
    let nocap = |_: Callee| false;
    let resolve = |va: u64| -> Option<escape::LocalCallee> {
        if va == h1_va {
            Some(escape::LocalCallee::Pdata {
                begin: h1_va,
                end: h1_end,
            })
        } else if va == h2_va {
            Some(escape::LocalCallee::Pdata {
                begin: h2_va,
                end: h2_end,
            })
        } else {
            None
        }
    };
    let inp = FnInput {
        base: BASE,
        bytes: &buf,
        ranges: &caller_ranges,
        entry: BASE,
        frame_reg: None,
        allocs: &[],
        saves: &[],
        handler: false,
        unwind_ok: true,
        nocapture: &nocap,
        max4_arg: None,
        readonly: &[],
        read_mem: None,
        find_chain_frag: None,
    };
    let r = escape::analyze_discovered(&inp, &Config::default(), Some(&resolve), None).0;
    assert_eq!(r.status, Status::Private, "{r:?}");
    assert_eq!(r.exact.len(), 2, "caller store+load proven: {r:?}");
}

#[test]
fn local_nocap_adversarial_escapes_all_rejected() {
    let helper_va = BASE + 0x100;
    let run_case = |caller: Vec<u8>, helper: Vec<u8>, helper_handler: bool| -> Status {
        let mut buf = caller.clone();
        buf.resize(0x100, 0xcc);
        buf.extend_from_slice(&helper);
        let h_end = helper_va + helper.len() as u64;
        let caller_ranges = [(BASE, BASE + caller.len() as u64)];
        let nocap = |c: Callee| c == Callee::Direct(MEMCPY);
        let resolve = |va: u64| -> Option<escape::LocalCallee> {
            if va == helper_va {
                if helper_handler {
                    return None;
                }
                return Some(escape::LocalCallee::Pdata {
                    begin: helper_va,
                    end: h_end,
                });
            }
            None
        };
        let inp = FnInput {
            base: BASE,
            bytes: &buf,
            ranges: &caller_ranges,
            entry: BASE,
            frame_reg: None,
            allocs: &[],
            saves: &[],
            handler: false,
            unwind_ok: true,
            nocapture: &nocap,
            max4_arg: None,
            readonly: &[],
            read_mem: None,
            find_chain_frag: None,
        };
        escape::analyze_discovered(&inp, &Config::default(), Some(&resolve), None)
            .0
            .status
    };

    let std_caller = || {
        asm_at(BASE, |a| {
            a.sub(rsp, 0x38)?;
            a.mov(qword_ptr(rsp + 0x20), rcx)?;
            a.lea(rcx, ptr(rsp + 0x20))?;
            a.call(helper_va)?;
            a.xor(eax, eax)?;
            a.add(rsp, 0x38)?;
            a.ret()
        })
    };

    // 1. Escape via global store inside callee.
    let h_global_store = asm_at(helper_va, |a| {
        a.mov(qword_ptr(0x7000_0000u64), rcx)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_global_store, false),
        Status::Escaped(Escape::Call)
    );

    // 2. Escape via return in `rax` (callee returns `&local`, caller returns it).
    let caller_ret_rax = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(helper_va)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let h_ret_rcx = asm_at(helper_va, |a| {
        a.mov(rax, rcx)?;
        a.ret()
    });
    assert_eq!(
        run_case(caller_ret_rax, h_ret_rcx, false),
        Status::Escaped(Escape::Return)
    );

    // 3. Escape via storing arg1 (`rcx = &local`) into `*arg2` (`[rdx]`).
    let h_store_arg1_in_arg2 = asm_at(helper_va, |a| {
        a.mov(qword_ptr(rdx), rcx)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_store_arg1_in_arg2, false),
        Status::Escaped(Escape::Call)
    );

    // 4a. Escape via storing into shadow space and returning pointer to shadow space.
    let h_shadow_ret_ptr = asm_at(helper_va, |a| {
        a.mov(qword_ptr(rsp + 0x08), rcx)?;
        a.lea(rax, ptr(rsp + 0x08))?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_shadow_ret_ptr, false),
        Status::Escaped(Escape::Call)
    );

    // 4b. Escape via callee spilling `&local` into shadow space and caller reading shadow space.
    let caller_reads_shadow = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(helper_va)?;
        a.mov(rax, qword_ptr(rsp))?;
        a.mov(qword_ptr(r8), rax)?;
        a.xor(eax, eax)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let h_shadow_spill = asm_at(helper_va, |a| {
        a.mov(qword_ptr(rsp + 0x08), rcx)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    assert_eq!(
        run_case(caller_reads_shadow, h_shadow_spill.clone(), false),
        Status::Escaped(Escape::Store)
    );

    // 4c. Escape via callee spilling `&local` into shadow space and caller doing `mov rdx, rsp; call memcpy`.
    let caller_memcpy_shadow = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(helper_va)?;
        a.mov(rdx, rsp)?;
        a.mov(rcx, r9)?;
        a.mov(r8d, 8)?;
        a.call(MEMCPY)?;
        a.xor(eax, eax)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(
        run_case(caller_memcpy_shadow, h_shadow_spill, false),
        Status::Escaped(Escape::Store)
    );

    // 5a. Escape via `rep movsq` copying frame pointer spilled on callee's stack out to global.
    let h_rep_movsq = asm_at(helper_va, |a| {
        a.push(rsi)?;
        a.push(rdi)?;
        a.sub(rsp, 0x18)?;
        a.mov(qword_ptr(rsp + 0x08), rcx)?;
        a.lea(rsi, ptr(rsp + 0x08))?;
        a.mov(rdi, rdx)?;
        a.mov(ecx, 1)?;
        a.rep().movsq()?;
        a.add(rsp, 0x18)?;
        a.pop(rdi)?;
        a.pop(rsi)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_rep_movsq, false),
        Status::Escaped(Escape::Call)
    );

    // 5b. Escape via `rep stosq` writing `&local` in `rax` to external `[rdi]`.
    let h_rep_stosq = asm_at(helper_va, |a| {
        a.push(rdi)?;
        a.mov(rax, rcx)?;
        a.mov(rdi, rdx)?;
        a.mov(ecx, 1)?;
        a.rep().stosq()?;
        a.pop(rdi)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_rep_stosq, false),
        Status::Escaped(Escape::Call)
    );

    // 5c. Escape via callee spilling `&local` to own stack and passing own stack to `Import::NoCapture` `memcpy`.
    let h_memcpy_own = asm_at(helper_va, |a| {
        a.sub(rsp, 0x38)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        a.mov(rcx, rdx)?; // external dst
        a.lea(rdx, ptr(rsp + 0x20))?; // own stack holding `&local`!
        a.mov(r8d, 8)?;
        a.call(MEMCPY)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_memcpy_own, false),
        Status::Escaped(Escape::Call)
    );

    // 6. Escape via exception handler on callee.
    let h_clean = asm_at(helper_va, |a| {
        a.mov(dword_ptr(rcx), 0)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_clean.clone(), false),
        Status::Private
    );
    assert_eq!(
        run_case(std_caller(), h_clean, true),
        Status::Escaped(Escape::Call)
    );

    // 7. Escape via indirect call inside callee while `&local` is in `rcx`.
    let h_ind_call = asm_at(helper_va, |a| {
        a.sub(rsp, 0x28)?;
        a.call(rax)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_ind_call, false),
        Status::Escaped(Escape::Call)
    );

    // 8. Escape via `syscall` inside callee (even if `rcx` is cleared first).
    let h_syscall = asm_at(helper_va, |a| {
        a.xor(ecx, ecx)?;
        a.syscall()?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_syscall, false),
        Status::Escaped(Escape::Call)
    );

    // 9. Escape via moving `&local` into XMM register.
    let h_xmm = asm_at(helper_va, |a| {
        a.movq(xmm0, rcx)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_xmm, false),
        Status::Escaped(Escape::Call)
    );

    // 10. Escape via atomic RMW on caller local.
    let h_atomic = asm_at(helper_va, |a| {
        a.lock().add(qword_ptr(rcx), 1)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_atomic, false),
        Status::Escaped(Escape::Call)
    );

    // 11. Direct recursion inside callee fails cleanly without stack overflow.
    let h_recurse = asm_at(helper_va, |a| {
        a.sub(rsp, 0x28)?;
        a.call(helper_va)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    assert_eq!(
        run_case(std_caller(), h_recurse, false),
        Status::Escaped(Escape::Call)
    );

    // 12. Helper calling `run_local_callees` smoke check: non-escaping caller with clean helper.
    let (rep, _) = run_local_callees(&[(&std_caller(), true, false)], 0);
    assert_eq!(rep.status, Status::Escaped(Escape::Call));
}

#[test]
fn local_nocap_pe_end_to_end_parity_across_image_lazy_and_reader() {
    // Build a synthetic PE32+ image containing:
    // - `0x1100` (caller1, .pdata): passes `&local` to `0x1200` (.pdata helper -> calls `0x1280` leaf)
    // - `0x1200` (helper1, .pdata): calls `0x1280` (leaf helper, NO .pdata entry!)
    // - `0x1280` (leaf, NO .pdata): writes 0 to `[rcx]` and returns 0
    // - `0x1300` (caller2, .pdata): passes `&local` to `0x1380` (.pdata WITH UNW_FLAG_EHANDLER -> MUST escape!)
    // - `0x1380` (handler_callee, .pdata with UNW_FLAG_EHANDLER): writes 0 to `[rcx]` and returns 0
    let base = 0x1_4000_0000u64;
    let mut img = alloc::vec![0u8; 0x4000];
    img[0] = b'M';
    img[1] = b'Z';
    let lfanew = 0x80usize;
    put_u32(&mut img, 0x3c, lfanew as u32);
    img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    put_u16(&mut img, lfanew + 4, 0x8664);
    put_u16(&mut img, lfanew + 6, 3);
    let opt_size = 0xf0usize;
    put_u16(&mut img, lfanew + 20, opt_size as u16);
    let opt = lfanew + 24;
    put_u16(&mut img, opt, 0x20b);
    put_u64(&mut img, opt + 24, base);
    put_u32(&mut img, opt + 32, 0x1000);
    let img_len = img.len() as u32;
    put_u32(&mut img, opt + 56, img_len);
    put_u32(&mut img, opt + 108, 16);
    put_u32(&mut img, opt + 112 + 3 * 8, 0x3000); // .pdata
    put_u32(&mut img, opt + 112 + 3 * 8 + 4, 4 * 12);

    let sec = opt + opt_size;
    for (i, (name, va, vsz, chars)) in [
        (b".text\0" as &[u8], 0x1000u32, 0x1000u32, 0x6000_0020u32),
        (b".rdata", 0x2000, 0x1000, 0x4000_0040),
        (b".pdata", 0x3000, 0x1000, 0x4000_0040),
    ]
    .iter()
    .enumerate()
    {
        let o = sec + i * 40;
        img[o..o + name.len()].copy_from_slice(name);
        put_u32(&mut img, o + 8, *vsz);
        put_u32(&mut img, o + 12, *va);
        put_u32(&mut img, o + 16, *vsz);
        put_u32(&mut img, o + 36, *chars);
    }

    let c1 = asm_at(base + 0x1100, |a| {
        a.sub(rsp, 0x38)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(base + 0x1200)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let h1 = asm_at(base + 0x1200, |a| {
        a.sub(rsp, 0x28)?;
        a.call(base + 0x1280)?;
        a.add(rsp, 0x28)?;
        a.ret()
    });
    let leaf = asm_at(base + 0x1280, |a| {
        a.mov(dword_ptr(rcx), 42)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    let c2 = asm_at(base + 0x1300, |a| {
        a.sub(rsp, 0x38)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(base + 0x1380)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let h_eh = asm_at(base + 0x1380, |a| {
        a.mov(dword_ptr(rcx), 42)?;
        a.xor(eax, eax)?;
        a.ret()
    });

    img[0x1100..0x1100 + c1.len()].copy_from_slice(&c1);
    img[0x1200..0x1200 + h1.len()].copy_from_slice(&h1);
    img[0x1280..0x1280 + leaf.len()].copy_from_slice(&leaf);
    img[0x1300..0x1300 + c2.len()].copy_from_slice(&c2);
    img[0x1380..0x1380 + h_eh.len()].copy_from_slice(&h_eh);

    // UNWIND_INFO in `.rdata` (0x2100 = clean, 0x2110 = EHANDLER).
    img[0x2100] = 1;
    img[0x2110] = 1 | (pe::UNW_FLAG_EHANDLER << 3);

    // `.pdata` entries (sorted, omitting `0x1280` leaf intentionally).
    let entries = [
        (0x1100u32, 0x1100 + c1.len() as u32, 0x2100u32),
        (0x1200, 0x1200 + h1.len() as u32, 0x2100),
        (0x1300, 0x1300 + c2.len() as u32, 0x2100),
        (0x1380, 0x1380 + h_eh.len() as u32, 0x2110),
    ];
    for (k, &(b, e, u)) in entries.iter().enumerate() {
        let p = 0x3000 + k * 12;
        put_u32(&mut img, p, b);
        put_u32(&mut img, p + 4, e);
        put_u32(&mut img, p + 8, u);
    }

    let reader = |va: u64, dst: &mut [u8]| -> bool {
        let Some(off) = va.checked_sub(base).and_then(|o| usize::try_from(o).ok()) else {
            return false;
        };
        let Some(src) = img.get(off..off.saturating_add(dst.len())) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    };

    let cfg = Config::default();
    let parsed = Image::parse(base, &img).unwrap();
    let idx = PdataIndex::parse(base, &img).unwrap();
    let mut lazy_s = LazyModule::from_bytes(base, &img, cfg).unwrap();
    let mut lazy_r = LazyModule::from_reader(base, reader, cfg).unwrap();

    // `caller1` (`0x1100`): proven Private across all 5 entry points!
    let eager1 = analyze_function(&parsed, &parsed.funcs[0], &cfg);
    assert_eq!(eager1.status, Status::Private, "{eager1:?}");
    assert_eq!(eager1.exact.len(), 2);
    let ls1 = lazy_s
        .analyze_pc_slice(base + 0x1100, &img)
        .unwrap()
        .clone();
    let lr1 = lazy_r.analyze_pc(base + 0x1100, reader).unwrap().clone();
    assert_eq!(ls1, lr1);
    assert_eq!(ls1.status, Status::Private);
    assert_eq!(ls1.frame_ranges, to_ranges(&eager1.exact));
    assert_eq!(
        analyze_va(&idx, &img, base + 0x1100, &cfg),
        analyze_va_with_reader(&idx, base + 0x1100, &reader, &cfg)
    );
    assert_eq!(
        analyze_va(&idx, &img, base + 0x1100, &cfg).unwrap().2,
        ls1.frame_ranges
    );

    // `caller2` (`0x1300`): callee `0x1380` has `UNW_FLAG_EHANDLER`, MUST escape across all 5 paths!
    let eager2 = analyze_function(&parsed, &parsed.funcs[2], &cfg);
    assert_eq!(eager2.status, Status::Escaped(Escape::Call));
    let ls2 = lazy_s
        .analyze_pc_slice(base + 0x1300, &img)
        .unwrap()
        .clone();
    let lr2 = lazy_r.analyze_pc(base + 0x1300, reader).unwrap().clone();
    assert_eq!(ls2, lr2);
    assert_eq!(ls2.status, Status::Escaped(Escape::Call));
    // Only `mov [rsp+0x20], rcx` before the escaping call.
    assert_eq!(eager2.exact.len(), 1);
    assert_eq!(eager2.exact[0].0, base + 0x1304);
    assert_eq!(ls2.frame_ranges, to_ranges(&eager2.exact));
    assert_eq!(
        analyze_va(&idx, &img, base + 0x1300, &cfg),
        analyze_va_with_reader(&idx, base + 0x1300, &reader, &cfg)
    );
    assert_eq!(
        analyze_va(&idx, &img, base + 0x1300, &cfg).unwrap().2,
        ls2.frame_ranges
    );
    let whole = analyze_function(&parsed, &parsed.funcs[2], &Config::WHOLE_FRAME);
    assert_eq!(whole.status, Status::Escaped(Escape::Call));
    assert!(whole.exact.is_empty());
}

#[test]
fn switch_table_cdqe_and_signext32_positive_and_negative() {
    let base = 0x1_4000_0000u64;
    let code_rva = 0x1000u32;
    let tab_rva = 0x2000u32;
    let build_and_run = |kind: u8, escape_case2: bool| -> FnReport {
        let mut buf = alloc::vec![0u8; 0x3000];
        let code_va = base + code_rva as u64;
        let tab_va = base + tab_rva as u64;
        let mut a = CodeAssembler::new(64).unwrap();
        let mut c0 = a.create_label();
        let mut c1 = a.create_label();
        let mut c2 = a.create_label();
        let mut def = a.create_label();
        a.sub(rsp, 0x28).unwrap();
        match kind {
            0 => {
                // Positive: `cmp eax, 2; ja def; cdqe`
                a.mov(eax, dword_ptr(rcx)).unwrap();
                a.cmp(eax, 2).unwrap();
                a.ja(def).unwrap();
                a.cdqe().unwrap();
            }
            1 => {
                // Positive: `movsxd rax, dword ptr [rcx]; cmp eax, 2; ja def`
                a.movsxd(rax, dword_ptr(rcx)).unwrap();
                a.cmp(eax, 2).unwrap();
                a.ja(def).unwrap();
            }
            2 => {
                // Positive: `movsx rax, byte ptr [rcx]; cmp eax, 2; ja def`
                a.movsx(rax, byte_ptr(rcx)).unwrap();
                a.cmp(eax, 2).unwrap();
                a.ja(def).unwrap();
            }
            3 => {
                // Negative: `movsxd rax, edx; cmp al, 2; ja def` (8-bit cmp does NOT bound bits 31..8!)
                a.movsxd(rax, edx).unwrap();
                a.cmp(al, 2).unwrap();
                a.ja(def).unwrap();
            }
            4 => {
                // Negative: `movsxd rax, edx; cmp eax, 2; jg def` (signed jg allows negative eax -> high32 = 0xffff_ffff!)
                a.movsxd(rax, edx).unwrap();
                a.cmp(eax, 2).unwrap();
                a.jg(def).unwrap();
            }
            _ => unreachable!(),
        }
        a.mov(rdx, base).unwrap();
        a.mov(ecx, dword_ptr(rdx + rax * 4 + tab_rva)).unwrap();
        a.add(rcx, rdx).unwrap();
        a.jmp(rcx).unwrap();

        a.set_label(&mut c0).unwrap();
        a.mov(dword_ptr(rsp + 0x20), 1).unwrap();
        a.jmp(def).unwrap();

        a.set_label(&mut c1).unwrap();
        a.mov(dword_ptr(rsp + 0x20), 2).unwrap();
        a.jmp(def).unwrap();

        a.set_label(&mut c2).unwrap();
        if escape_case2 {
            a.lea(rax, ptr(rsp + 0x20)).unwrap();
            a.mov(qword_ptr(r8), rax).unwrap();
        } else {
            a.mov(dword_ptr(rsp + 0x20), 3).unwrap();
        }

        a.set_label(&mut def).unwrap();
        a.mov(eax, dword_ptr(rsp + 0x20)).unwrap();
        a.add(rsp, 0x28).unwrap();
        a.ret().unwrap();

        let res = a
            .assemble_options(
                code_va,
                iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
            )
            .unwrap();
        let code = &res.inner.code_buffer;
        buf[code_rva as usize..code_rva as usize + code.len()].copy_from_slice(code);
        for (k, lbl) in [c0, c1, c2].iter().enumerate() {
            let tva = res.label_ip(lbl).unwrap();
            put_u32(&mut buf, tab_rva as usize + k * 4, (tva - base) as u32);
        }
        let ranges = [(code_va, code_va + code.len() as u64)];
        let ro = [(tab_va, tab_va + 12)];
        let inp = FnInput {
            base,
            bytes: &buf,
            ranges: &ranges,
            entry: code_va,
            frame_reg: None,
            allocs: &[],
            saves: &[],
            handler: false,
            unwind_ok: true,
            nocapture: &|_| false,
            max4_arg: None,
            readonly: &ro,
            read_mem: None,
            find_chain_frag: None,
        };
        analyze(&inp, &Config::default())
    };

    for kind in [0u8, 1, 2] {
        let rep = build_and_run(kind, false);
        assert_eq!(rep.status, Status::Private, "kind={kind} rep={rep:?}");
        assert!(rep.exact.len() >= 4, "kind={kind} exact={:?}", rep.exact);
    }
    // Single escaping case drops the whole function.
    assert_eq!(
        build_and_run(0, true).status,
        Status::Escaped(Escape::Store)
    );
    assert_eq!(
        build_and_run(1, true).status,
        Status::Escaped(Escape::Store)
    );
    // Unsound narrowing (`cmp al` after `movsxd`, signed `jg` after `movsxd`) MUST bail.
    assert_eq!(
        build_and_run(3, false).status,
        Status::Bailed(Bail::IndirectJump)
    );
    assert_eq!(
        build_and_run(4, false).status,
        Status::Bailed(Bail::IndirectJump)
    );
}

#[test]
fn local_nocap_bounded_switch_and_depth3_positive_and_negative() {
    let base = 0x1_4000_0000u64;
    let caller_rva = 0x1000u32;
    let helper_rva = 0x1200u32;
    let tab_rva = 0x2000u32;

    let run_switch_callee =
        |bounded: bool, table_ro: bool, case_escapes: bool, out_target: bool| -> Status {
            let mut buf = alloc::vec![0u8; 0x3000];
            let caller_va = base + caller_rva as u64;
            let helper_va = base + helper_rva as u64;
            let tab_va = base + tab_rva as u64;

            let caller = asm_at(caller_va, |a| {
                a.sub(rsp, 0x38)?;
                a.mov(qword_ptr(rsp + 0x20), 0)?;
                a.lea(rcx, ptr(rsp + 0x20))?;
                a.call(helper_va)?;
                a.mov(rax, qword_ptr(rsp + 0x20))?;
                a.add(rsp, 0x38)?;
                a.ret()
            });
            buf[caller_rva as usize..caller_rva as usize + caller.len()].copy_from_slice(&caller);

            // `memset`-like helper with a 3-entry bounded switch table on `r8`.
            let mut a = CodeAssembler::new(64).unwrap();
            let mut c0 = a.create_label();
            let mut c1 = a.create_label();
            let mut c2 = a.create_label();
            let mut done = a.create_label();
            if bounded {
                a.cmp(r8, 2).unwrap();
                a.ja(done).unwrap();
            }
            a.mov(r9, base).unwrap();
            a.mov(eax, dword_ptr(r9 + r8 * 4 + tab_rva)).unwrap();
            a.add(r9, rax).unwrap();
            a.jmp(r9).unwrap();

            a.set_label(&mut c0).unwrap();
            a.mov(byte_ptr(rcx), 0).unwrap();
            a.jmp(done).unwrap();

            a.set_label(&mut c1).unwrap();
            a.mov(word_ptr(rcx), 0).unwrap();
            a.jmp(done).unwrap();

            a.set_label(&mut c2).unwrap();
            if case_escapes {
                // Leak caller's `&local` (`rcx`) into external `[rdx]`!
                a.mov(qword_ptr(rdx), rcx).unwrap();
            } else {
                a.mov(dword_ptr(rcx), 0).unwrap();
            }

            a.set_label(&mut done).unwrap();
            a.xor(eax, eax).unwrap();
            a.ret().unwrap();

            let res = a
                .assemble_options(
                    helper_va,
                    iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
                )
                .unwrap();
            let hcode = &res.inner.code_buffer;
            buf[helper_rva as usize..helper_rva as usize + hcode.len()].copy_from_slice(hcode);
            for (k, lbl) in [c0, c1, c2].iter().enumerate() {
                let tva = if out_target && k == 2 {
                    caller_va // outside helper `.pdata` range!
                } else {
                    res.label_ip(lbl).unwrap()
                };
                put_u32(&mut buf, tab_rva as usize + k * 4, (tva - base) as u32);
            }

            let ranges = [(caller_va, caller_va + caller.len() as u64)];
            let ro_arr = [(tab_va, tab_va + 12)];
            let ro: &[(u64, u64)] = if table_ro { &ro_arr } else { &[] };
            let h_end = helper_va + hcode.len() as u64;
            let resolve = |va: u64| {
                (va == helper_va).then_some(escape::LocalCallee::Pdata {
                    begin: helper_va,
                    end: h_end,
                })
            };
            let inp = FnInput {
                base,
                bytes: &buf,
                ranges: &ranges,
                entry: caller_va,
                frame_reg: None,
                allocs: &[],
                saves: &[],
                handler: false,
                unwind_ok: true,
                nocapture: &|_| false,
                max4_arg: None,
                readonly: ro,
                read_mem: None,
                find_chain_frag: None,
            };
            escape::analyze_discovered(&inp, &Config::default(), Some(&resolve), None)
                .0
                .status
        };

    // Positive: bounded read-only switch inside callee proves caller Private.
    assert_eq!(run_switch_callee(true, true, false, false), Status::Private);
    // Negative: unbounded switch inside callee MUST escape.
    assert_eq!(
        run_switch_callee(false, true, false, false),
        Status::Escaped(Escape::Call)
    );
    // Negative: writable switch table inside callee MUST escape.
    assert_eq!(
        run_switch_callee(true, false, false, false),
        Status::Escaped(Escape::Call)
    );
    // Negative: one escaping switch case inside callee MUST escape.
    assert_eq!(
        run_switch_callee(true, true, true, false),
        Status::Escaped(Escape::Call)
    );
    // Negative: switch target outside callee `.pdata` range MUST escape.
    assert_eq!(
        run_switch_callee(true, true, false, true),
        Status::Escaped(Escape::Call)
    );

    // Depth-3 chain (`caller -> h1 -> h2 -> h3 -> leaf`) succeeds; depth-4 fails closed.
    let make_chain = |n_wrappers: usize| -> Status {
        let mut fns: Vec<(Vec<u8>, bool, bool)> = Vec::new();
        // `run_local_callees` packs each function on 16-byte boundaries (`0x20` stride works for <= 32B fns).
        let pad_to_32 = |mut b: Vec<u8>| -> Vec<u8> {
            assert!(b.len() <= 32);
            b.resize(32, 0xcc);
            b
        };
        let stride = 32u64;
        let caller = pad_to_32(asm_at(BASE, |a| {
            a.sub(rsp, 0x38)?;
            a.lea(rcx, ptr(rsp + 0x20))?;
            a.call(BASE + stride)?;
            a.mov(rax, qword_ptr(rsp + 0x20))?;
            a.add(rsp, 0x38)?;
            a.ret()
        }));
        fns.push((caller, true, false));
        for k in 1..=n_wrappers {
            let va = BASE + stride * k as u64;
            let next_va = BASE + stride * (k + 1) as u64;
            let wrap = pad_to_32(asm_at(va, |a| {
                a.sub(rsp, 0x28)?;
                a.call(next_va)?;
                a.add(rsp, 0x28)?;
                a.ret()
            }));
            fns.push((wrap, true, false));
        }
        let leaf_va = BASE + stride * (n_wrappers + 1) as u64;
        let leaf = asm_at(leaf_va, |a| {
            a.mov(dword_ptr(rcx), 9)?;
            a.xor(eax, eax)?;
            a.ret()
        });
        fns.push((leaf, false, false));
        let refs: Vec<(&[u8], bool, bool)> =
            fns.iter().map(|(b, p, h)| (b.as_slice(), *p, *h)).collect();
        run_local_callees(&refs, 0).0.status
    };
    assert_eq!(make_chain(3), Status::Private);
    assert_eq!(make_chain(4), Status::Escaped(Escape::Call));
}

#[test]
fn own_frame_pointer_slots_positive_and_negative() {
    // Positive 1: spill & reload frame pointer in own frame `[rsp+0x20]`, deref and clear.
    let spill_reload = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.mov(rcx, qword_ptr(rsp + 0x20))?;
        a.mov(dword_ptr(rcx), 7)?;
        a.mov(eax, dword_ptr(rsp + 0x28))?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let rep = run(&spill_reload);
    assert_eq!(rep.status, Status::Private, "{rep:?}");
    assert_eq!(rep.exact.len(), 4);

    // Positive 2: pass `&local` as 5th stack argument `[rsp+0x20]` to local nocap callee.
    let helper_va = BASE + 0x30;
    let mut caller_5th = asm_at(BASE, |a| {
        a.sub(rsp, 0x48)?;
        a.lea(rax, ptr(rsp + 0x30))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.call(helper_va)?;
        a.mov(eax, dword_ptr(rsp + 0x30))?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert!(caller_5th.len() <= 0x30);
    caller_5th.resize(0x30, 0xcc);
    let helper_5th_clean = asm_at(helper_va, |a| {
        // 5th arg is at `[callee_entry_rsp + 0x28]` (return addr 8 + shadow 32).
        a.mov(rax, qword_ptr(rsp + 0x28))?;
        a.mov(dword_ptr(rax), 123)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    assert_eq!(
        run_local_callees(
            &[
                (&caller_5th, true, false),
                (&helper_5th_clean, false, false)
            ],
            0
        )
        .0
        .status,
        Status::Private
    );

    // Negative 1: 5th stack arg to local callee that captures `[rsp+0x28]` to global `[rcx]`.
    let helper_5th_leak = asm_at(helper_va, |a| {
        a.mov(rax, qword_ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rcx), rax)?;
        a.xor(eax, eax)?;
        a.ret()
    });
    assert_eq!(
        run_local_callees(
            &[(&caller_5th, true, false), (&helper_5th_leak, false, false)],
            0
        )
        .0
        .status,
        Status::Escaped(Escape::Call)
    );

    // Positive 3: clean 8-byte overwrite clears spilled slot before unknown call.
    let cleared_before_call = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.mov(qword_ptr(rsp + 0x20), 0)?;
        a.xor(eax, eax)?;
        a.call(SPAWN)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&cleared_before_call).status, Status::Private);

    // Negative 2: spilled frame pointer still live at unknown call MUST escape.
    let live_at_unknown_call = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.call(SPAWN)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(
        run(&live_at_unknown_call).status,
        Status::Escaped(Escape::Call)
    );

    // Negative 3: partial 4-byte overwrite does NOT clear 8-byte spilled slot.
    let partial_overwrite = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.mov(dword_ptr(rsp + 0x20), 0)?;
        a.xor(eax, eax)?;
        a.call(SPAWN)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(
        run(&partial_overwrite).status,
        Status::Escaped(Escape::Call)
    );

    // Negative 4: spilled frame pointer loaded into XMM MUST escape NonGpr.
    let load_to_xmm = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.movq(xmm0, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&load_to_xmm).status, Status::Escaped(Escape::NonGpr));

    // Negative 5: spilled frame pointer reloaded (even 32-bit `mov eax`) and returned MUST escape Return.
    let reload_return = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.mov(eax, dword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&reload_return).status, Status::Escaped(Escape::Return));

    // Negative 6: spilled frame pointer copied out via `memcpy(global, &rsp+0x20, 8)` MUST escape Call.
    let dirty_memcpy = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.lea(rdx, ptr(rsp + 0x20))?;
        a.mov(r8d, 8)?;
        a.call(MEMCPY)?;
        a.xor(eax, eax)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&dirty_memcpy).status, Status::Escaped(Escape::Call));

    // Negative 7: storing frame pointer into caller's frame (`[rsp+0x40]`, `o >= 0`) MUST escape Store.
    let store_caller_frame = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x20))?;
        a.mov(qword_ptr(rsp + 0x40), rax)?;
        a.xor(eax, eax)?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(
        run(&store_caller_frame).status,
        Status::Escaped(Escape::Store)
    );

    // Negative 8: use-after-unpop (`add rsp` then `sub rsp` then reload) MUST NOT drop spilled slot.
    let unpop_reload = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.add(rsp, 0x28)?;
        a.sub(rsp, 0x28)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&unpop_reload).status, Status::Escaped(Escape::Return));

    // Negative 9: spilled frame pointer live at `syscall` MUST escape Syscall.
    let spill_syscall = asm_at(BASE, |a| {
        a.sub(rsp, 0x38)?;
        a.lea(rax, ptr(rsp + 0x28))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?;
        a.xor(eax, eax)?;
        a.syscall()?;
        a.add(rsp, 0x38)?;
        a.ret()
    });
    assert_eq!(run(&spill_syscall).status, Status::Escaped(Escape::Syscall));
}

#[test]
fn ro_trap_at_pdata_end_and_expanded_nocap_imports() {
    // Pattern seen in Unity/IL2CPP GameAssembly.dll: noreturn call followed by
    // callee-saved register restore ending right at `.pdata` EndAddress, with
    // `int3` (0xcc) or `ud2` (0x0f 0x0b) padding immediately after EndAddress.
    let base = BASE;
    let body = asm_at(base, |a| {
        let mut cold = a.create_label();
        a.sub(rsp, 0x28)?;
        a.test(ecx, ecx)?;
        a.jne(cold)?;
        a.mov(dword_ptr(rsp + 0x20), 1)?;
        a.mov(eax, dword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x28)?;
        a.ret()?;
        a.set_label(&mut cold)?;
        a.mov(qword_ptr(rsp + 0x20), rbx)?;
        a.call(SPAWN)?;
        a.mov(rbx, qword_ptr(rsp + 0x20))?;
        Ok(())
    });
    let fn_end = base + body.len() as u64;
    let run_tail = |tail: &[u8], ro_tail: bool| -> Status {
        let mut buf = body.clone();
        buf.extend_from_slice(tail);
        let ranges = [(base, fn_end)];
        let ro_arr = [(base, base + buf.len() as u64)];
        let ro: &[(u64, u64)] = if ro_tail { &ro_arr } else { &[] };
        let inp = FnInput {
            base,
            bytes: &buf,
            ranges: &ranges,
            entry: base,
            frame_reg: None,
            allocs: &[],
            saves: &[],
            handler: false,
            unwind_ok: true,
            nocapture: &|_| false,
            max4_arg: None,
            readonly: ro,
            read_mem: None,
            find_chain_frag: None,
        };
        analyze(&inp, &Config::default()).status
    };

    // Positive: `int3` or `ud2` in read-only section immediately after `.pdata` end.
    assert_eq!(run_tail(&[0xcc], true), Status::Private);
    assert_eq!(run_tail(&[0x0f, 0x0b], true), Status::Private);
    // Negative: non-trap byte (e.g. start of next function `sub rsp, ...`) MUST bail Decode.
    assert_eq!(
        run_tail(&[0x48, 0x83, 0xec, 0x28], true),
        Status::Bailed(Bail::Decode)
    );
    // Negative: `int3` in writable/non-readonly section MUST bail Decode.
    assert_eq!(run_tail(&[0xcc], false), Status::Bailed(Bail::Decode));

    // Verify expanded Win64 NOCAPTURE_IMPORTS includes safe <= 4-arg routines and
    // excludes capturing / out-ptr / stack-arg routines.
    for name in [
        b"memcpy_s" as &[u8],
        b"strcpy_s",
        b"atoi",
        b"_wtoi",
        b"QueryPerformanceCounter",
        b"GetSystemTimeAsFileTime",
    ] {
        assert!(pe::NOCAPTURE_IMPORTS.contains(&name), "missing {name:?}");
    }
    for bad in [
        b"strtoul" as &[u8],
        b"strtol",
        b"strtod",
        b"WideCharToMultiByte",
        b"MultiByteToWideChar",
        b"strtok",
    ] {
        assert!(
            !pe::NOCAPTURE_IMPORTS.contains(&bad),
            "must exclude {bad:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Flow-sensitive escape and save slots (2026-12-12)
// ---------------------------------------------------------------------------

#[test]
fn escape_drops_only_the_proofs_it_can_reach() {
    // Diamond: case A publishes `&local`, case B does not. The entry store and
    // B's access never follow the publish; the join and A's tail do.
    let diamond = asm(|a| {
        let mut b = a.create_label();
        let mut join = a.create_label();
        a.sub(rsp, 0x48)?;
        a.mov(qword_ptr(rsp + 0x20), rcx)?; // 1: pre-escape
        a.test(edx, edx)?;
        a.je(b)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(SPAWN)?; // escape on path A
        a.mov(qword_ptr(rsp + 0x28), rax)?; // 6: after the escape
        a.jmp(join)?;
        a.set_label(&mut b)?;
        a.mov(qword_ptr(rsp + 0x30), rdx)?; // 8: path B only
        a.set_label(&mut join)?;
        a.mov(rax, qword_ptr(rsp + 0x20))?; // 9: after the join
        a.add(rsp, 0x48)?;
        a.ret()
    });
    let is = insts(&diamond);
    let r = run(&diamond);
    assert_eq!(r.status, Status::Escaped(Escape::Call));
    assert_eq!(proven(&r), [is[1].ip(), is[8].ip()]);

    // Loop: the escape at the bottom reaches the top through the back edge,
    // so nothing in the loop is proven, only the code before it.
    let looped = asm(|a| {
        let mut top = a.create_label();
        a.push(rbx)?;
        a.sub(rsp, 0x40)?;
        a.mov(qword_ptr(rsp + 0x28), 0)?; // 2: before the loop
        a.mov(ebx, 4)?;
        a.set_label(&mut top)?;
        a.mov(rax, qword_ptr(rsp + 0x28))?; // 4: loop head, above the escape
        a.add(rax, 1)?;
        a.mov(qword_ptr(rsp + 0x28), rax)?; // 6
        a.lea(rcx, ptr(rsp + 0x28))?;
        a.call(SPAWN)?;
        a.dec(ebx)?;
        a.jne(top)?;
        a.mov(rax, qword_ptr(rsp + 0x28))?; // 11: after the loop
        a.add(rsp, 0x40)?;
        a.pop(rbx)?;
        a.ret()
    });
    let is = insts(&looped);
    let r = run(&looped);
    assert_eq!(r.status, Status::Escaped(Escape::Call));
    // `push rbx` and the store before the loop; the epilogue `pop rbx` too
    // only once its slot is declared (see the save-slot tests).
    assert_eq!(proven(&r), [is[0].ip(), is[2].ip()]);
    assert!(proven(&run_whole(&looped)).is_empty());
}

#[test]
fn every_escape_kind_is_flow_sensitive_except_atomics_and_handlers() {
    let pre_then = |tail: &dyn Fn(&mut CodeAssembler) -> Result<(), IcedError>| {
        asm(|a| {
            a.sub(rsp, 0x48)?;
            a.mov(qword_ptr(rsp + 0x30), rcx)?;
            tail(a)?;
            a.mov(rax, qword_ptr(rsp + 0x30))?;
            a.add(rsp, 0x48)?;
            a.ret()
        })
    };
    let store = pre_then(&|a| {
        a.lea(rax, ptr(rsp + 0x30))?;
        a.mov(qword_ptr(rdx), rax)
    });
    let vec = pre_then(&|a| {
        a.lea(rax, ptr(rsp + 0x30))?;
        a.movq(xmm0, rax)
    });
    let sys = pre_then(&|a| {
        a.lea(r10, ptr(rsp + 0x30))?;
        a.syscall()
    });
    for (code, kind) in [
        (&store, Escape::Store),
        (&vec, Escape::NonGpr),
        (&sys, Escape::Syscall),
    ] {
        let r = run(code);
        assert_eq!(r.status, Status::Escaped(kind));
        assert_eq!(proven(&r), [insts(code)[1].ip()], "{kind:?}");
    }
    // A locked access to the frame means it was shared out of our sight: the
    // whole function drops, also before it.
    let atomic = pre_then(&|a| a.lock().add(qword_ptr(rsp + 0x38), 1));
    let r = run(&atomic);
    assert_eq!(r.status, Status::Escaped(Escape::Atomic));
    assert!(proven(&r).is_empty());
    // Handlers (funclets share the frame) still drop everything.
    let plain = pre_then(&|a| a.nop());
    assert!(!proven(&run(&plain)).is_empty());
    let h = run_with(&plain, &[], None, true, true);
    assert_eq!(h.status, Status::Escaped(Escape::Handler));
    assert!(proven(&h).is_empty());
}

#[test]
fn after_an_escape_frame_memory_is_not_trusted() {
    // A frame pointer spilled before the escape and reloaded after it may have
    // been overwritten by the thread that got `&local`: its target is unknown.
    let code = asm(|a| {
        a.push(rbp)?;
        a.sub(rsp, 0x40)?;
        a.lea(rax, ptr(rsp + 0x30))?;
        a.mov(qword_ptr(rsp + 0x20), rax)?; // 3: tracked spill (pre-escape)
        a.lea(rcx, ptr(rsp + 0x28))?;
        a.call(SPAWN)?;
        a.mov(rdx, qword_ptr(rsp + 0x20))?; // 6: post-escape reload
        a.mov(qword_ptr(rdx), 1)?; // 7: through it
        a.mov(rbp, qword_ptr(rsp + 0x20))?; // 8: rbp from frame memory
        a.mov(qword_ptr(rbp + 8), 2)?; // 9
        a.add(rsp, 0x40)?;
        a.pop(rbp)?;
        a.ret()
    });
    let is = insts(&code);
    let r = run_cfg(&code, &[(-8, 8, 5)], None, &Config::default());
    assert_eq!(r.status, Status::Escaped(Escape::Call));
    let p = proven(&r);
    for k in [6, 7, 8, 9] {
        assert!(!p.contains(&is[k].ip()), "{k}: {:?}", is[k]);
    }
    assert!(p.contains(&is[3].ip()));
    // The rbp save slot is not a save slot here: `mov rbp, [rsp+0x20]` loads
    // a local, but the slot itself (`push rbp` / `pop rbp`) still is.
    assert!(p.contains(&is[0].ip()) && p.contains(&is[11].ip()));
}

/// `push rbx; push rsi; sub rsp, 0x30; movaps [rsp+0x20], xmm6; ...;
/// lea rcx, [rsp+0x10]; call spawn; ...; restore; ret` with its unwind saves.
fn msvc_saves(tail: &dyn Fn(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
    asm(|a| {
        a.push(rbx)?; // 0
        a.push(rsi)?; // 1
        a.sub(rsp, 0x38)?; // 2
        a.movaps(xmmword_ptr(rsp + 0x20), xmm6)?; // 3
        a.lea(rcx, ptr(rsp + 0x10))?; // 4
        a.call(SPAWN)?; // 5: escape
        a.mov(rax, qword_ptr(rsp + 0x10))?; // 6: the escaped local
        tail(a)?;
        a.movaps(xmm6, xmmword_ptr(rsp + 0x20))?;
        a.add(rsp, 0x38)?;
        a.pop(rsi)?;
        a.pop(rbx)?;
        a.ret()
    })
}

/// Entry-relative slots of `msvc_saves` (`rsp` after the prologue = -0x48).
const MSVC_SAVES: [(i64, u8, u8); 3] = [(-8, 8, 3), (-16, 8, 6), (-0x48 + 0x20, 16, 16 + 6)];

#[test]
fn save_slots_stay_private_after_an_escape() {
    let code = msvc_saves(&|_| Ok(()));
    let is = insts(&code);
    let (restore_x, pop_rsi, pop_rbx) = (is[7].ip(), is[9].ip(), is[10].ip());
    let r = run_cfg(&code, &MSVC_SAVES, None, &Config::default());
    assert_eq!(r.status, Status::Escaped(Escape::Call));
    let p = proven(&r);
    // Prologue saves (pre-escape) and every restore (save slots); never the local.
    for pc in [
        is[0].ip(),
        is[1].ip(),
        is[3].ip(),
        restore_x,
        pop_rsi,
        pop_rbx,
    ] {
        assert!(p.contains(&pc), "{pc:#x}");
    }
    assert!(!p.contains(&is[6].ip()));
    // Without the unwind saves, provenance, or the switch: restores stay TSO.
    for cfg in [
        Config::default(),
        Config {
            derived: false,
            ..Config::default()
        },
        Config {
            save_slots: false,
            ..Config::default()
        },
    ] {
        let saves: &[(i64, u8, u8)] = if cfg == Config::default() {
            &[]
        } else {
            &MSVC_SAVES
        };
        let p = proven(&run_cfg(&code, saves, None, &cfg));
        assert!(!p.contains(&pop_rbx) && !p.contains(&restore_x), "{cfg:?}");
    }
}

#[test]
fn save_slots_in_the_callers_home_area() {
    // MSVC: `mov [rsp+8], rbx; mov [rsp+0x10], rsi` before the allocation.
    let code = asm(|a| {
        a.mov(qword_ptr(rsp + 8), rbx)?; // 0
        a.mov(qword_ptr(rsp + 0x10), rsi)?; // 1
        a.mov(qword_ptr(rsp + 0x18), rcx)?; // 2: a parameter home, not a save
        a.sub(rsp, 0x38)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(SPAWN)?;
        a.mov(rbx, qword_ptr(rsp + 0x40))?; // 6
        a.mov(rsi, qword_ptr(rsp + 0x48))?; // 7
        a.mov(rax, qword_ptr(rsp + 0x50))?; // 8: the parameter home
        a.add(rsp, 0x38)?;
        a.ret()
    });
    let is = insts(&code);
    // UWOP_SAVE_NONVOL offsets 0x40 / 0x48 from the establisher frame (-0x38).
    let saves = [(8, 8, 3), (0x10, 8, 6)];
    let p = proven(&run_cfg(&code, &saves, None, &Config::default()));
    assert_eq!(p, [is[0].ip(), is[1].ip(), is[6].ip(), is[7].ip()]);
    // Without saves, the caller's area (incl. home slots) is never relaxed.
    assert!(proven(&run_cfg(&code, &[], None, &Config::default())).is_empty());
    // A "save slot" on the return address is never trusted.
    let ra = asm(|a| {
        a.mov(qword_ptr(rsp), rbx)?;
        a.ret()
    });
    assert!(proven(&run_cfg(&ra, &[(0, 8, 3)], None, &Config::default())).is_empty());
}

#[test]
fn save_slots_need_their_register_and_no_address() {
    let pop_rbx = |code: &[u8]| insts(code)[insts(code).len() - 2].ip();
    // 1. The slot's address is taken: it is an ordinary local.
    let taken = msvc_saves(&|a| a.lea(rdx, ptr(rsp + 0x40)));
    let p = proven(&run_cfg(&taken, &MSVC_SAVES, None, &Config::default()));
    assert!(!p.contains(&pop_rbx(&taken)));
    // 2. A derived access may land in it.
    let derived = msvc_saves(&|a| {
        a.mov(rdx, rsp)?;
        a.mov(qword_ptr(rdx + r8 + 0x40), 0)
    });
    let p = proven(&run_cfg(&derived, &MSVC_SAVES, None, &Config::default()));
    assert!(!p.contains(&pop_rbx(&derived)));
    // 3. Something other than its register is stored there.
    let clobbered = msvc_saves(&|a| a.mov(qword_ptr(rsp + 0x40), rax));
    let p = proven(&run_cfg(&clobbered, &MSVC_SAVES, None, &Config::default()));
    assert!(!p.contains(&pop_rbx(&clobbered)));
    // 4. Unwind codes naming a slot that never receives its register
    //    (wrong offset or register): not trusted.
    let code = msvc_saves(&|_| Ok(()));
    for bad in [[(-24, 8, 3)], [(-8, 8, 7)]] {
        let p = proven(&run_cfg(&code, &bad, None, &Config::default()));
        assert!(!p.contains(&pop_rbx(&code)), "{bad:?}");
    }
    // Control: the clean shape proves it.
    let p = proven(&run_cfg(&code, &MSVC_SAVES, None, &Config::default()));
    assert!(p.contains(&pop_rbx(&code)));
}

#[test]
fn frame_register_save_slots_and_rbp_frames() {
    // push rbp; push rbx; sub rsp, 0x40; lea rbp, [rsp+0x20]; ... escape ...;
    // the rbp-relative local stays TSO, the save slots are private.
    let code = asm(|a| {
        a.push(rbp)?; // 0
        a.push(rbx)?; // 1
        a.sub(rsp, 0x40)?; // 2
        a.lea(rbp, ptr(rsp + 0x20))?; // 3
        a.mov(qword_ptr(rbp + 8), rcx)?; // 4: pre-escape local
        a.lea(rcx, ptr(rbp + 8))?;
        a.call(SPAWN)?;
        a.mov(rax, qword_ptr(rbp + 8))?; // 7: post-escape local
        a.lea(rsp, ptr(rbp + 0x20))?;
        a.pop(rbx)?; // 9
        a.pop(rbp)?; // 10
        a.ret()
    });
    let is = insts(&code);
    let r = run_cfg(
        &code,
        &[(-8, 8, 5), (-16, 8, 3)],
        Some(5),
        &Config::default(),
    );
    let p = proven(&r);
    assert_eq!(
        p,
        [is[0].ip(), is[1].ip(), is[4].ip(), is[9].ip(), is[10].ip()]
    );
}

#[test]
fn unwind_codes_give_entry_relative_save_slots() {
    // Listed order is the reverse of the prologue.
    // push rbx; push rsi; sub rsp, 0x38; movaps [rsp+0x20], xmm6
    let ops = [(8, 6, 0x20), (2, 6, 0x38), (0, 6, 0), (0, 3, 0)];
    assert_eq!(
        pe::save_slots(&ops),
        [(-8, 8, 3), (-16, 8, 6), (-0x48 + 0x20, 16, 22)]
    );
    // mov [rsp+8], rbx (SAVE_NONVOL 0x40 after sub rsp, 0x38); push rdi
    let ops = [(2, 6, 0x38), (0, 7, 0), (4, 3, 0x48)];
    assert_eq!(pe::save_slots(&ops), [(-8, 8, 7), (8, 8, 3)]);
    // With a frame register, offsets count from where SET_FPREG took RSP:
    // push rbp; sub rsp, 0x40; lea rbp, [rsp+0x20] (SET_FPREG); save rbx at frame+0x50
    let ops = [(4, 3, 0x50), (3, 0, 0), (2, 7, 0x40), (0, 5, 0)];
    assert_eq!(pe::save_slots(&ops), [(-8, 8, 5), (0x50 - 0x48, 8, 3)]);
    // UWOP_PUSH_MACHFRAME or a truncated operand: no slots.
    assert!(pe::save_slots(&[(10, 0, 0), (0, 3, 0)]).is_empty());
    assert!(pe::save_slots(&[(4, 3, u32::MAX)]).is_empty());
}

#[test]
fn x64_two_anchor_dynamic_alignment_positive_and_negative() {
    // 1. Positive: standard AVX aligned frame with Base-anchored locals (`[rbp-8]`),
    //    Al-anchored locals (`[rsp+0x20]`), and Al-anchored derived array access.
    let aligned_ok = asm(|a| {
        a.push(rbp)?; // 0: Base -8
        a.mov(rbp, rsp)?; // 1: rbp = Base -8
        a.sub(rsp, 0x10)?; // 2: rsp = Base -0x18 (o_and = -0x18)
        a.mov(qword_ptr(rbp - 8), rcx)?; // 3: Base -0x10
        a.and(rsp, -32)?; // 4: rsp = Al +0
        a.sub(rsp, 0x40)?; // 5: rsp = Al -0x40
        a.mov(qword_ptr(rsp + 0x20), rdx)?; // 6: Al -0x20
        a.lea(r9, ptr(rsp + 0x10))?; // 7: Al -0x30
        a.mov(rax, qword_ptr(r9 + r8 * 8))?; // 8: derived Al -0x30
        a.add(rax, qword_ptr(rbp - 8))?; // 9: Base -0x10 while rsp is Al -0x40
        a.mov(rsp, rbp)?; // 10: back to Base -8
        a.pop(rbp)?; // 11: Base -8
        a.ret()
    });
    let is = insts(&aligned_ok);
    let r = run_with(&aligned_ok, &[], Some(5), false, true);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let ex: Vec<u64> = r.exact.iter().map(|e| e.0).collect();
    let de: Vec<u64> = r.derived.iter().map(|e| e.0).collect();
    for k in [0, 3, 6, 9, 11] {
        assert!(ex.contains(&is[k].ip()), "expected exact at idx {k}");
    }
    assert_eq!(de, [is[8].ip()]);
    // frame_lo(Base) = -0x18 + (-0x40) - (32 - 1) = -0x77.
    assert_eq!(r.frame_lo, -0x18 - 0x40 - 31);
    // Without `derived`, derived access drops while exact accesses remain.
    let r_noderiv = run_with(&aligned_ok, &[], Some(5), false, false);
    assert_eq!(r_noderiv.status, Status::Private);
    assert!(r_noderiv.derived.is_empty());
    assert_eq!(r_noderiv.exact, r.exact);

    // 2. Positive: boundary alignments `N = 8` and `N = 4096`.
    for n in [-8i32, -4096i32] {
        let code = asm(|a| {
            a.push(rbp)?;
            a.mov(rbp, rsp)?;
            a.and(rsp, n)?;
            a.sub(rsp, 0x20)?;
            a.mov(qword_ptr(rsp + 0x10), rcx)?;
            a.mov(rsp, rbp)?;
            a.pop(rbp)?;
            a.ret()
        });
        let r = run_with(&code, &[], Some(5), false, true);
        assert_eq!(r.status, Status::Private, "n={n}");
        assert!(proven(&r).contains(&insts(&code)[4].ip()), "n={n}");
    }

    // 3. Negative: second `and rsp` while aligned, or distinct `(o_and, N)` across branches.
    let second_same = asm(|a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.and(rsp, -32)?;
        a.and(rsp, -32)?;
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    assert_eq!(run(&second_same).status, Status::Bailed(Bail::DynamicStack));

    let two_distinct = asm(|a| {
        let mut b = a.create_label();
        let mut done = a.create_label();
        a.push(rbp)?;
        a.mov(rbp, rsp)?;
        a.test(ecx, ecx)?;
        a.jz(b)?;
        a.and(rsp, -32)?; // o_and = -8, N = 32
        a.mov(rsp, rbp)?;
        a.jmp(done)?;
        a.set_label(&mut b)?;
        a.sub(rsp, 8)?;
        a.and(rsp, -32)?; // o_and = -16, N = 32 (distinct!)
        a.mov(rsp, rbp)?;
        a.set_label(&mut done)?;
        a.pop(rbp)?;
        a.ret()
    });
    assert_eq!(
        run(&two_distinct).status,
        Status::Bailed(Bail::DynamicStack)
    );

    // 4. Negative: out-of-range / non-power-of-two alignment masks bail DynamicStack.
    for bad in [-4i32, -12, -8192, 32] {
        let code = asm(|a| {
            a.push(rbp)?;
            a.mov(rbp, rsp)?;
            a.and(rsp, bad)?;
            a.mov(rsp, rbp)?;
            a.pop(rbp)?;
            a.ret()
        });
        assert_eq!(
            run(&code).status,
            Status::Bailed(Bail::DynamicStack),
            "bad={bad}"
        );
    }

    // 5. Negative: returning while still on `Anc::Al` bails `UnbalancedRet`.
    let unbal = asm(|a| {
        a.and(rsp, -32)?;
        a.ret()
    });
    assert_eq!(run(&unbal).status, Status::Bailed(Bail::UnbalancedRet));

    // 6. Negative (cross-anchor home overlap): call at `(Al, -0x60)` with `o_and = -8, N = 32`
    //    widens its 32-byte home `(Al, -0x60, -0x40)` to Base `[-0x87, -0x48)`.
    //    `[rbp - 0x48]` (`Base [-0x50, -0x48)`) overlaps and MUST NOT be proven,
    //    while `[rbp - 0x10]` (`Base [-0x18, -0x10)`) is disjoint and IS proven.
    let cross_home = asm(|a| {
        a.push(rbp)?; // 0
        a.mov(rbp, rsp)?; // 1: rbp = Base -8
        a.and(rsp, -32)?; // 2: o_and = -8, N = 32
        a.sub(rsp, 0x60)?; // 3: rsp = Al -0x60
        a.mov(qword_ptr(rbp - 0x48), rcx)?; // 4: Base [-0x50, -0x48) overlaps home!
        a.mov(qword_ptr(rbp - 0x10), rdx)?; // 5: Base [-0x18, -0x10) disjoint!
        a.call(SQRT)?; // 6: home = (Al, -0x60, -0x40) -> Base [-0x87, -0x48)
        a.mov(rax, qword_ptr(rbp - 0x48))?; // 7: overlaps home!
        a.add(rax, qword_ptr(rbp - 0x10))?; // 8: disjoint!
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    let is = insts(&cross_home);
    let r = run_with(&cross_home, &[], Some(5), false, true);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let p = proven(&r);
    assert!(
        !p.contains(&is[4].ip()),
        "cross-anchor home store must stay TSO"
    );
    assert!(
        !p.contains(&is[7].ip()),
        "cross-anchor home load must stay TSO"
    );
    assert!(
        p.contains(&is[5].ip()),
        "disjoint Base store must be proven"
    );
    assert!(p.contains(&is[8].ip()), "disjoint Base load must be proven");

    // 7. Negative (cross-anchor spill overwrite must degrade, never delete):
    //    Spill frame pointer at `[rbp - 0x18]` (`Base [-0x20, -0x18)`), align `and rsp, -32`
    //    (`o_and = -8, N = 32`), `sub rsp, 0x40`, write 0 to `[rsp + 0x20]`
    //    (`Al [-0x20, -0x18)` -> Base `[-0x47, -0x20)` — wait: use `[rsp + 0x28]` ->
    //    Base `[-0x3f, -0x18)` overlapping `[-0x20, -0x18)`!). Reloading `[rbp - 0x18]`
    //    into `rax` and returning MUST still escape `Escape::Return`.
    let cross_spill = asm(|a| {
        a.push(rbp)?;
        a.mov(rbp, rsp)?; // rbp = Base -8
        a.sub(rsp, 0x20)?; // rsp = Base -0x28
        a.lea(rax, ptr(rbp - 0x20))?; // Base -0x28
        a.mov(qword_ptr(rbp - 0x18), rax)?; // spill at Base [-0x20, -0x18)
        a.xor(eax, eax)?;
        a.add(rsp, 0x20)?; // back to Base -8 (slot stays tracked!)
        a.and(rsp, -32)?; // o_and = -8, N = 32
        a.sub(rsp, 0x40)?; // rsp = Al -0x40
        a.mov(qword_ptr(rsp + 0x28), 0)?; // Al [-0x18, -0x10) -> Base [-0x3f, -0x18)
        a.mov(rax, qword_ptr(rbp - 0x18))?; // MUST still be tainted!
        a.mov(rsp, rbp)?;
        a.pop(rbp)?;
        a.ret()
    });
    assert_eq!(
        run_with(&cross_spill, &[], Some(5), false, true).status,
        Status::Escaped(Escape::Return)
    );
}

#[test]
fn msvc_r11_epilogue_save_slots_and_vmovapd_vmovupd() {
    // Unwind saves: rbx at +0x10, rsi at +0x18, rdi at -8, xmm6 at -0x18, xmm7 at -0x28.
    let saves: [(i64, u8, u8); 5] = [
        (0x10, 8, 3),
        (0x18, 8, 6),
        (-8, 8, 7),
        (-0x18, 16, 16 + 6),
        (-0x28, 16, 16 + 7),
    ];
    let build = |mid: &dyn Fn(&mut CodeAssembler) -> Result<(), IcedError>| {
        asm(|a| {
            a.mov(qword_ptr(rsp + 0x10), rbx)?; // 0
            a.mov(qword_ptr(rsp + 0x18), rsi)?; // 1
            a.push(rdi)?; // 2: Base -8
            a.sub(rsp, 0x60)?; // 3: rsp = Base -0x68
            a.vmovapd(xmmword_ptr(rsp + 0x50), xmm6)?; // 4: Base -0x18
            a.vmovupd(xmmword_ptr(rsp + 0x40), xmm7)?; // 5: Base -0x28
            a.lea(rcx, ptr(rsp + 0x20))?; // 6
            a.call(SPAWN)?; // 7: ESCAPE!
            a.mov(rax, qword_ptr(rsp + 0x20))?; // 8: post-escape local (must NOT prove)
            a.lea(r11, ptr(rsp + 0x60))?; // 9: r11 = Base -8 (hits rdi save slot!)
            mid(a)?;
            a.mov(rbx, qword_ptr(r11 + 0x18))?; // restore rbx (Base +0x10)
            a.mov(rsi, qword_ptr(r11 + 0x20))?; // restore rsi (Base +0x18)
            a.vmovapd(xmm6, xmmword_ptr(r11 - 0x10))?; // restore xmm6 (Base -0x18)
            a.vmovupd(xmm7, xmmword_ptr(r11 - 0x20))?; // restore xmm7 (Base -0x28)
            a.mov(rsp, r11)?;
            a.pop(rdi)?;
            a.ret()
        })
    };

    // 1. Positive: clean MSVC `lea r11` epilogue rescues ALL 5 save slots (incl. Vmovapd/Vmovupd).
    let clean = build(&|_| Ok(()));
    let is = insts(&clean);
    let r = run_cfg(&clean, &saves, None, &Config::default());
    assert_eq!(r.status, Status::Escaped(Escape::Call));
    let p = proven(&r);
    for idx in [0, 1, 2, 4, 5, 10, 11, 12, 13, 15] {
        assert!(
            p.contains(&is[idx].ip()),
            "save/restore idx {idx} ({:?}) must be proven",
            is[idx]
        );
    }
    assert!(
        !p.contains(&is[8].ip()),
        "post-escape local must remain TSO"
    );

    // 2. Adversarial negatives: any misuse of `r11` MUST mark rdi's save slot taken
    //    so `pop rdi` is NOT proven.
    let pop_rdi_ip = |code: &[u8]| insts(code)[insts(code).len() - 2].ip();

    // 2a. `r11` escapes to global memory (`mov [r8], r11`).
    let esc_global = build(&|a| a.mov(qword_ptr(r8), r11));
    assert!(
        !proven(&run_cfg(&esc_global, &saves, None, &Config::default()))
            .contains(&pop_rdi_ip(&esc_global))
    );

    // 2b. `r11` live at a call (`call SPAWN`).
    let esc_call = build(&|a| {
        a.call(SPAWN)?;
        a.lea(r11, ptr(rsp + 0x60))
    });
    assert!(
        !proven(&run_cfg(&esc_call, &saves, None, &Config::default()))
            .contains(&pop_rdi_ip(&esc_call))
    );

    // 2c. Non-exact access through `r11` (`mov rdx, [r11 + r8]`).
    let non_exact = build(&|a| a.mov(rdx, qword_ptr(r11 + r8)));
    assert!(
        !proven(&run_cfg(&non_exact, &saves, None, &Config::default()))
            .contains(&pop_rdi_ip(&non_exact))
    );

    // 2d. Non-matching write through `r11` (`mov [r11 - 0x30], rax`).
    let bad_write = build(&|a| a.mov(qword_ptr(r11 - 0x30), rax));
    assert!(
        !proven(&run_cfg(&bad_write, &saves, None, &Config::default()))
            .contains(&pop_rdi_ip(&bad_write))
    );

    // 2e. Derived pointer from `r11` (`lea rdx, [r11 - 0x10]`).
    let bad_lea = build(&|a| a.lea(rdx, ptr(r11 - 0x10)));
    assert!(
        !proven(&run_cfg(&bad_lea, &saves, None, &Config::default()))
            .contains(&pop_rdi_ip(&bad_lea))
    );

    // 2f. `r11` merged with 0 across a branch into `MaybeFrame` then stored to global!
    let join_escape = asm(|a| {
        let mut alt = a.create_label();
        let mut join = a.create_label();
        a.push(rdi)?;
        a.sub(rsp, 0x30)?;
        a.lea(rcx, ptr(rsp + 0x20))?;
        a.call(SPAWN)?;
        a.test(eax, eax)?;
        a.jz(alt)?;
        a.lea(r11, ptr(rsp + 0x30))?; // Base -8 (rdi save slot)
        a.jmp(join)?;
        a.set_label(&mut alt)?;
        a.xor(r11d, r11d)?; // Const(0)
        a.set_label(&mut join)?; // r11 becomes MaybeFrame!
        a.mov(qword_ptr(r8), r11)?;
        a.add(rsp, 0x30)?;
        a.pop(rdi)?;
        a.ret()
    });
    let rj = run_cfg(&join_escape, &[(-8, 8, 7)], None, &Config::default());
    assert!(!proven(&rj).contains(&pop_rdi_ip(&join_escape)));
}

#[test]
fn x64_max4_arg_imports_spill_survival_and_adversarial() {
    const MALLOC_VA: u64 = 0x9400;
    let run_max4 = |code: &[u8]| -> FnReport {
        let ranges = [(BASE, BASE + code.len() as u64)];
        let nocap = |c: Callee| c == Callee::Direct(MEMCPY);
        let max4 = |c: Callee| c == Callee::Direct(MALLOC_VA);
        let inp = FnInput {
            base: BASE,
            bytes: code,
            ranges: &ranges,
            entry: BASE,
            frame_reg: None,
            allocs: &[],
            saves: &[],
            handler: false,
            unwind_ok: true,
            nocapture: &nocap,
            max4_arg: Some(&max4),
            readonly: &[],
            read_mem: None,
            find_chain_frag: None,
        };
        analyze(&inp, &Config::default())
    };

    // 1. Positive: spilled frame pointer at `[rsp+0x28]` (above 32-byte shadow space)
    //    survives a clean `MAX4_ARG_IMPORTS` call; shadow space `[rsp+0x10]` stays TSO.
    let ok = asm(|a| {
        a.sub(rsp, 0x48)?; // 0
        a.lea(rax, ptr(rsp + 0x30))?; // 1
        a.mov(qword_ptr(rsp + 0x28), rax)?; // 2: spill above shadow space
        a.mov(qword_ptr(rsp + 0x10), rcx)?; // 3: inside shadow space (must stay TSO)
        a.mov(ecx, 16)?; // 4: clean arg0
        a.xor(eax, eax)?; // 5
        a.call(MALLOC_VA)?; // 6: MAX4_ARG_IMPORTS
        a.mov(rdx, qword_ptr(rsp + 0x28))?; // 7: reload surviving spill
        a.mov(qword_ptr(rdx), rax)?; // 8: exact/frame write through surviving spill
        a.add(rsp, 0x48)?; // 9
        a.ret()
    });
    let is = insts(&ok);
    let r = run_max4(&ok);
    assert_eq!(r.status, Status::Private, "{r:?}");
    let p = proven(&r);
    assert!(p.contains(&is[2].ip()), "spill store must be proven");
    assert!(!p.contains(&is[3].ip()), "shadow space must stay TSO");
    assert!(
        p.contains(&is[7].ip()),
        "post-call spill reload must be proven"
    );
    assert!(
        p.contains(&is[8].ip()),
        "write through surviving spill must be proven"
    );

    // 2. Negative: same code calling non-max4 `SPAWN` MUST escape `Escape::Call`.
    let unknown = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(rax, ptr(rsp + 0x30))?;
        a.mov(qword_ptr(rsp + 0x28), rax)?;
        a.mov(ecx, 16)?;
        a.xor(eax, eax)?;
        a.call(SPAWN)?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert_eq!(run_max4(&unknown).status, Status::Escaped(Escape::Call));

    // 3. Negative: tainted register arg (`rcx` or `r9`) to `MAX4_ARG_IMPORTS` MUST escape!
    let tainted_rcx = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(rcx, ptr(rsp + 0x30))?;
        a.call(MALLOC_VA)?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert_eq!(
        run_max4(&tainted_rcx).status,
        Status::Escaped(Escape::Call),
        "MAX4_ARG_IMPORTS is strictly NOT NoCapture"
    );

    let tainted_r9 = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(r9, ptr(rsp + 0x30))?;
        a.call(MALLOC_VA)?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert_eq!(run_max4(&tainted_r9).status, Status::Escaped(Escape::Call));

    // 4. Negative: spilled frame pointer in shadow space `[rsp+0x10]` or straddling `[rsp+0x1c]`
    //    MUST escape `Escape::Call`!
    for off in [0x10i32, 0x1ci32] {
        let shadow_spill = asm(|a| {
            a.sub(rsp, 0x48)?;
            a.lea(rax, ptr(rsp + 0x30))?;
            a.mov(qword_ptr(rsp + off), rax)?;
            a.xor(eax, eax)?;
            a.mov(ecx, 16)?;
            a.call(MALLOC_VA)?;
            a.add(rsp, 0x48)?;
            a.ret()
        });
        assert_eq!(
            run_max4(&shadow_spill).status,
            Status::Escaped(Escape::Call),
            "shadow spill at +{off:#x} must escape"
        );
    }

    // 5. Negative: surviving spill reloaded and returned in `rax` MUST still escape `Return`!
    let spill_returned = asm(|a| {
        a.sub(rsp, 0x48)?;
        a.lea(rax, ptr(rsp + 0x30))?;
        a.mov(qword_ptr(rsp + 0x28), rax)?;
        a.xor(eax, eax)?;
        a.mov(ecx, 16)?;
        a.call(MALLOC_VA)?;
        a.mov(rax, qword_ptr(rsp + 0x28))?;
        a.add(rsp, 0x48)?;
        a.ret()
    });
    assert_eq!(
        run_max4(&spill_returned).status,
        Status::Escaped(Escape::Return)
    );

    // 6. Table & PE32+ end-to-end verification: `MAX4_ARG_IMPORTS` entries are orthogonal
    //    to `NOCAPTURE_IMPORTS` and exclude >=5-arg and variadic APIs.
    for sym in [
        b"malloc" as &[u8],
        b"free",
        b"calloc",
        b"realloc",
        b"sinf",
        b"cosf",
        b"sqrtf",
        b"atan2f",
        b"powf",
        b"EnterCriticalSection",
        b"LeaveCriticalSection",
        b"TlsGetValue",
        b"HeapAlloc",
        b"HeapFree",
        b"WaitForSingleObject",
        b"AcquireSRWLockExclusive",
        b"ReleaseSRWLockExclusive",
        b"AcquireSRWLockShared",
        b"ReleaseSRWLockShared",
    ] {
        assert!(pe::MAX4_ARG_IMPORTS.contains(&sym), "missing {sym:?}");
        assert!(
            !pe::NOCAPTURE_IMPORTS.contains(&sym),
            "{sym:?} must NOT be in NOCAPTURE_IMPORTS"
        );
    }
    for bad in [
        b"ReadFile" as &[u8],
        b"WriteFile",
        b"CreateFileW",
        b"CreateThread",
        b"MultiByteToWideChar",
        b"WideCharToMultiByte",
        b"printf",
        b"sprintf",
        b"snprintf",
    ] {
        assert!(
            !pe::MAX4_ARG_IMPORTS.contains(&bad),
            "5+-arg/variadic {bad:?} must NOT be in MAX4_ARG_IMPORTS"
        );
    }

    // End-to-end PE32+ image importing `malloc` and `EnterCriticalSection` via IAT + thunk.
    let base: u64 = 0x1_4000_0000;
    let mut pe_buf = alloc::vec![0u8; 0x4000];
    let pe_w16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let pe_w32 = |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let pe_w64 = |b: &mut [u8], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    pe_buf[0..2].copy_from_slice(b"MZ");
    pe_w32(&mut pe_buf, 0x3c, 0x80);
    let nt = 0x80usize;
    pe_buf[nt..nt + 4].copy_from_slice(b"PE\0\0");
    pe_w16(&mut pe_buf, nt + 4, 0x8664);
    pe_w16(&mut pe_buf, nt + 6, 2); // .text, .rdata
    pe_w16(&mut pe_buf, nt + 20, 0xf0);
    let opt = nt + 24;
    pe_w16(&mut pe_buf, opt, 0x20b);
    pe_w64(&mut pe_buf, opt + 24, base);
    pe_w32(&mut pe_buf, opt + 32, 0x1000);
    pe_w32(&mut pe_buf, opt + 56, 0x4000);
    pe_w32(&mut pe_buf, opt + 60, 0x200);
    pe_w32(&mut pe_buf, opt + 108, 16);
    pe_w32(&mut pe_buf, opt + 112 + 8, 0x2000); // Import dir
    pe_w32(&mut pe_buf, opt + 112 + 12, 0x40);
    pe_w32(&mut pe_buf, opt + 112 + 3 * 8, 0x2400); // Exception dir (.pdata)
    pe_w32(&mut pe_buf, opt + 112 + 3 * 8 + 4, 12);
    let sec = opt + 0xf0;
    pe_buf[sec..sec + 5].copy_from_slice(b".text");
    pe_w32(&mut pe_buf, sec + 8, 0x1000);
    pe_w32(&mut pe_buf, sec + 12, 0x1000);
    pe_w32(&mut pe_buf, sec + 16, 0x1000);
    pe_w32(&mut pe_buf, sec + 20, 0x1000);
    pe_w32(&mut pe_buf, sec + 36, 0x6000_0020);
    pe_buf[sec + 40..sec + 46].copy_from_slice(b".rdata");
    pe_w32(&mut pe_buf, sec + 40 + 8, 0x2000);
    pe_w32(&mut pe_buf, sec + 40 + 12, 0x2000);
    pe_w32(&mut pe_buf, sec + 40 + 16, 0x2000);
    pe_w32(&mut pe_buf, sec + 40 + 20, 0x2000);
    pe_w32(&mut pe_buf, sec + 40 + 36, 0x4000_0040);
    // Import descriptor at 0x2000: INT at 0x2100, name at 0x2200, IAT at 0x2180.
    pe_w32(&mut pe_buf, 0x2000, 0x2100);
    pe_w32(&mut pe_buf, 0x2000 + 12, 0x2200);
    pe_w32(&mut pe_buf, 0x2000 + 16, 0x2180);
    pe_buf[0x2200..0x220c].copy_from_slice(b"ucrtbase.dll");
    pe_buf[0x2222..0x2229].copy_from_slice(b"malloc\0");
    pe_buf[0x2242..0x2257].copy_from_slice(b"EnterCriticalSection\0");
    pe_w64(&mut pe_buf, 0x2100, 0x2220);
    pe_w64(&mut pe_buf, 0x2108, 0x2240);
    pe_w64(&mut pe_buf, 0x2180, 0x2220);
    pe_w64(&mut pe_buf, 0x2188, 0x2240);

    // Function at 0x1000 calls `jmp [rip+iat_malloc]` thunk at 0x1100 and direct `call [rip+iat_ecs]`.
    let fn_va = base + 0x1000;
    let thunk_va = base + 0x1100;
    let iat_malloc_va = base + 0x2180;
    let iat_ecs_va = base + 0x2188;
    let (mut fn_code, call_ip) = {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut lbl = a.create_label();
        a.sub(rsp, 0x48).unwrap();
        a.lea(rax, ptr(rsp + 0x30)).unwrap();
        a.mov(qword_ptr(rsp + 0x28), rax).unwrap();
        a.mov(ecx, 16).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(thunk_va).unwrap(); // thunk -> malloc
        a.mov(rcx, rbx).unwrap(); // clean heap ptr to critical section
        a.set_label(&mut lbl).unwrap();
        a.db(&[0xff, 0x15, 0, 0, 0, 0]).unwrap(); // call qword ptr [rip + rel32]
        a.mov(rdx, qword_ptr(rsp + 0x28)).unwrap();
        a.mov(qword_ptr(rdx), rax).unwrap();
        a.add(rsp, 0x48).unwrap();
        a.ret().unwrap();
        let res = a
            .assemble_options(
                fn_va,
                iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
            )
            .unwrap();
        let ip = res.label_ip(&lbl).unwrap();
        (res.inner.code_buffer, ip)
    };
    let call_off = (call_ip - fn_va) as usize;
    let call_rel = (iat_ecs_va as i64 - (call_ip as i64 + 6)) as i32;
    fn_code[call_off + 2..call_off + 6].copy_from_slice(&call_rel.to_le_bytes());
    let thunk_rel = (iat_malloc_va as i64 - (thunk_va as i64 + 6)) as i32;
    let mut thunk_code = [0xffu8, 0x25, 0, 0, 0, 0];
    thunk_code[2..6].copy_from_slice(&thunk_rel.to_le_bytes());
    pe_buf[0x1000..0x1000 + fn_code.len()].copy_from_slice(&fn_code);
    pe_buf[0x1100..0x1100 + thunk_code.len()].copy_from_slice(&thunk_code);
    // .pdata entry + minimal UNWIND_INFO at 0x2440.
    pe_w32(&mut pe_buf, 0x2400, 0x1000);
    pe_w32(&mut pe_buf, 0x2404, 0x1000 + fn_code.len() as u32);
    pe_w32(&mut pe_buf, 0x2408, 0x2440);
    pe_buf[0x2440] = 1; // version 1, flags 0, 0 codes

    let img = Image::parse(base, &pe_buf).unwrap();
    assert!(img.is_max4_arg_slot(iat_malloc_va));
    assert!(img.is_max4_arg_slot(iat_ecs_va));
    assert!(!img.is_nocapture_slot(iat_malloc_va));
    assert!(!img.is_nocapture_slot(iat_ecs_va));
    let r_eager = analyze_function(&img, &img.funcs[0], &Config::default());
    assert_eq!(r_eager.status, Status::Private, "{r_eager:?}");

    let mut lazy = LazyModule::from_bytes(base, &pe_buf, Config::default()).unwrap();
    let h_lazy = lazy.analyze_pc_slice(fn_va, &pe_buf).unwrap();
    assert_eq!(h_lazy.status, Status::Private);
    assert_eq!(h_lazy.frame_ranges, to_ranges(&r_eager.exact));
}
