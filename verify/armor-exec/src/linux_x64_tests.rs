//! End-to-end execution tests for Linux x86-64 Wine syscall-dispatcher
//! instructions (`Options::linux_syscall` in `Mode::X64`):
//! - `mov r/m, Sreg` (`8C /r`)
//! - `mov DS/ES/SS, r/m` (`8E /r`)
//! - `iretq` (`48 CF`)

use super::*;
use armor_core::{Error, Features, policy::Policy};
use core::sync::atomic::Ordering as AtomicOrd;

const RDX: usize = 2;
const RSP: usize = 4;
const R8: usize = 8;
const R9: usize = 9;

fn linux_opts(policy: Policy, features: Features) -> Options {
    Options {
        policy,
        features,
        linux_syscall: true,
        ..Options::default()
    }
}

fn linux_prod_opts() -> Options {
    Options {
        policy: Policy::Proven,
        relax_vector_tso: true,
        features: Features::MODERN,
        in_region_loops: true,
        indirect_ic: true,
        inline_l1_indirect: true,
        avx: true,
        linux_syscall: true,
        ..Options::default()
    }
}

/// Write a 5-qword `iretq` frame `[rip, cs, rflags, rsp, ss]` into `mem` at `off`.
fn write_iretq_frame(mem: &mut [u8], off: usize, frame: [u64; 5]) {
    for (k, &q) in frame.iter().enumerate() {
        mem[off + 8 * k..off + 8 * k + 8].copy_from_slice(&q.to_le_bytes());
    }
}

#[test]
fn linux_x64_mov_sreg_reg_and_mem() {
    // Segment encoding order: ES=0, CS=1, SS=2, DS=3, FS=4, GS=5.
    let segs: [(u8, u16, &str); 6] = [
        (0, 0x00, "es"),
        (1, 0x33, "cs"),
        (2, 0x2b, "ss"),
        (3, 0x00, "ds"),
        (4, 0x00, "fs"),
        (5, 0x00, "gs"),
    ];
    let init_rax = 0xdead_beef_cafe_babeu64;
    let init_r9 = 0x1122_3344_5566_7788u64;
    // Arbitrary flags (CF|PF|AF|ZF|SF|DF|OF|AC|ID) that must remain untouched.
    let init_flags = 0x24_0cd7u64;

    for (policy, feat) in [
        (Policy::Strict, Features::MODERN),
        (Policy::Proven, Features::BASELINE),
    ] {
        let (_g, mut f) = armor_with(linux_opts(policy, feat));

        for &(sreg, want, name) in &segs {
            let modrm_ax = 0xc0 | (sreg << 3); // reg = sreg, rm = 0 (rax/eax/ax)
            let modrm_r9 = 0xc1 | (sreg << 3); // with REX.B: rm = 9 (r9/r9d/r9w)

            // 16-bit register destinations preserve upper 48 bits.
            let mut c = case(&[0x66, 0x8c, modrm_ax, 0x66, 0x41, 0x8c, modrm_r9]);
            c.gpr[RAX] = init_rax;
            c.gpr[R9] = init_r9;
            c.rflags = init_flags;
            let (stop, st) = run_stop(&mut f, &c);
            assert!(matches!(stop, Stop::Done), "{name} 16-bit reg: {stop:?}");
            assert_eq!(
                st.gpr[RAX],
                (init_rax & !0xffff) | u64::from(want),
                "{name} -> ax"
            );
            assert_eq!(
                st.gpr[R9],
                (init_r9 & !0xffff) | u64::from(want),
                "{name} -> r9w"
            );
            assert_eq!(st.rflags, init_flags, "{name} 16-bit reg clobbered flags");

            // 32-bit register destinations zero-extend to 64 bits.
            let mut c = case(&[0x8c, modrm_ax, 0x41, 0x8c, modrm_r9]);
            c.gpr[RAX] = init_rax;
            c.gpr[R9] = init_r9;
            c.rflags = init_flags;
            let (stop, st) = run_stop(&mut f, &c);
            assert!(matches!(stop, Stop::Done), "{name} 32-bit reg: {stop:?}");
            assert_eq!(st.gpr[RAX], u64::from(want), "{name} -> eax");
            assert_eq!(st.gpr[R9], u64::from(want), "{name} -> r9d");
            assert_eq!(st.rflags, init_flags, "{name} 32-bit reg clobbered flags");

            // 64-bit (REX.W) register destinations zero-extend to 64 bits.
            let mut c = case(&[0x48, 0x8c, modrm_ax, 0x49, 0x8c, modrm_r9]);
            c.gpr[RAX] = init_rax;
            c.gpr[R9] = init_r9;
            c.rflags = init_flags;
            let (stop, st) = run_stop(&mut f, &c);
            assert!(matches!(stop, Stop::Done), "{name} 64-bit reg: {stop:?}");
            assert_eq!(st.gpr[RAX], u64::from(want), "{name} -> rax");
            assert_eq!(st.gpr[R9], u64::from(want), "{name} -> r9");
            assert_eq!(st.rflags, init_flags, "{name} 64-bit reg clobbered flags");

            // Memory destinations: default, 66h, REX.W (48h), and 66h+REX.W MUST
            // ALL store strictly 2 bytes (Intel SDM), leaving bytes +2..+8 untouched.
            let modrm_mem_rax = sreg << 3; // [rax]
            for (label, insn) in [
                ("default", &[0x8c, modrm_mem_rax][..]),
                ("66h", &[0x66, 0x8c, modrm_mem_rax][..]),
                ("REX.W", &[0x48, 0x8c, modrm_mem_rax][..]),
                ("66h+REX.W", &[0x66, 0x48, 0x8c, modrm_mem_rax][..]),
            ] {
                let mut c = case(insn);
                c.gpr[RAX] = MEM_BASE + 0x100;
                c.rflags = init_flags;
                c.mem[0x100..0x108].fill(0xaa);
                let (stop, st) = run_stop(&mut f, &c);
                assert!(matches!(stop, Stop::Done), "{name} mem {label}: {stop:?}");
                let mut want_bytes = [0xaau8; 8];
                want_bytes[0..2].copy_from_slice(&want.to_le_bytes());
                assert_eq!(
                    &st.mem[0x100..0x108],
                    &want_bytes,
                    "{name} mem {label} must write only 2 bytes"
                );
                assert_eq!(st.rflags, init_flags, "{name} mem {label} clobbered flags");
            }
        }

        // RIP-relative, SIB, RSP-relative, and GS-prefixed memory destinations (Wine patterns).
        // Instruction 0 (6 bytes, next_ip = CODE_BASE + 6): mov [rip + disp32], cs -> MEM_BASE + 0x200
        let disp = ((MEM_BASE + 0x200) - (CODE_BASE + 6)) as i32;
        let db = disp.to_le_bytes();
        #[rustfmt::skip]
        let code = [
            0x8c, 0x0d, db[0], db[1], db[2], db[3],     // mov [rip + disp], cs -> MEM+0x200
            0x8c, 0x54, 0x24, 0x08,                     // mov [rsp + 8], ss -> MEM+0x1808
            0x8c, 0x0c, 0x88,                           // mov [rax + rcx*4], cs -> MEM+0x21c
            0x65, 0x8c, 0x14, 0x25, 0x10, 0, 0, 0,      // mov [gs:0x10], ss -> MEM+0x10
        ];
        let mut c = case(&code);
        c.gpr[RAX] = MEM_BASE + 0x210;
        c.gpr[RCX] = 3;
        c.mem[0x200..0x208].fill(0xbb);
        c.mem[0x1808..0x1810].fill(0xcc);
        c.mem[0x21c..0x224].fill(0xdd);
        c.mem[0x10..0x18].fill(0xee);
        let (stop, st) = run_stop(&mut f, &c);
        assert!(matches!(stop, Stop::Done), "addressing modes: {stop:?}");
        assert_eq!(&st.mem[0x200..0x204], &[0x33, 0x00, 0xbb, 0xbb]);
        assert_eq!(&st.mem[0x1808..0x180c], &[0x2b, 0x00, 0xcc, 0xcc]);
        assert_eq!(&st.mem[0x21c..0x220], &[0x33, 0x00, 0xdd, 0xdd]);
        assert_eq!(&st.mem[0x10..0x14], &[0x2b, 0x00, 0xee, 0xee]);

        // Faulting memory destination: exact #PF I3 state after prior instruction.
        // add rbx, 5; mov [rax], cs
        let mut c = case(&[0x48, 0x83, 0xc3, 0x05, 0x8c, 0x08]);
        c.gpr[RAX] = 0x1000; // unmapped
        c.gpr[RBX] = 10;
        let (stop, st) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE + 4,
            }
        );
        assert_eq!(st.gpr[RBX], 15, "I3: prior add committed before #PF");
    }
}

#[test]
fn linux_x64_mov_to_sreg_ds_es_ss_and_faults() {
    let init_flags = 0x24_0cd7u64;

    for (policy, feat) in [
        (Policy::Strict, Features::MODERN),
        (Policy::Proven, Features::BASELINE),
    ] {
        let (_g, mut f) = armor_with(linux_opts(policy, feat));

        // 1. Register forms (16/32/64-bit, including R8) for DS/ES/SS preserve all GPRs & flags.
        #[rustfmt::skip]
        let reg_code = [
            0x8e, 0xd8,             // mov ds, eax
            0x66, 0x8e, 0xc0,       // mov es, ax
            0x48, 0x8e, 0xd0,       // mov ss, rax
            0x41, 0x8e, 0xd8,       // mov ds, r8d
            0x49, 0x8e, 0xc0,       // mov es, r8
        ];
        let mut c = case(&reg_code);
        c.gpr[RAX] = 0x1234_5678_9abc_002b;
        c.gpr[R8] = 0xfedc_ba98_7654_0000;
        c.rflags = init_flags;
        let (stop, st) = run_stop(&mut f, &c);
        assert!(matches!(stop, Stop::Done), "{stop:?}");
        assert_eq!(st.gpr, c.gpr, "mov ds/es/ss, reg must not alter any GPR");
        assert_eq!(
            st.rflags, init_flags,
            "mov ds/es/ss, reg must not alter flags"
        );

        // 2. Valid memory forms (DS, ES, SS, including REX.W) at the last 2 bytes of
        //    mapped memory: proves strictly 16-bit load (a 32/64-bit load would #PF).
        #[rustfmt::skip]
        let mem_code = [
            0x8e, 0x18,             // mov ds, word ptr [rax]
            0x66, 0x8e, 0x00,       // mov es, word ptr [rax]
            0x48, 0x8e, 0x10,       // mov ss, word ptr [rax] (REX.W still loads 16 bits)
            0x8e, 0x14, 0x24,       // mov ss, word ptr [rsp]
        ];
        let mut c = case(&mem_code);
        // Apple Silicon host page size is 16 KiB (0x4000): placing `rax` at the
        // last 2 bytes of a full 16 KiB page ensures `[rax + 2]` is unmapped.
        c.mem = vec![0; 0x4000];
        c.gpr[RAX] = MEM_BASE + c.mem.len() as u64 - 2;
        c.rflags = init_flags;
        let (stop, st) = run_stop(&mut f, &c);
        assert!(
            matches!(stop, Stop::Done),
            "2-byte load at page end must succeed: {stop:?}"
        );
        assert_eq!(st.gpr, c.gpr);
        assert_eq!(st.rflags, init_flags);

        // Straddling the page boundary by 1 byte (`page_end - 1`) must #PF.
        let mut c = case(&[0x8e, 0x18]); // mov ds, word ptr [rax]
        c.mem = vec![0; 0x4000];
        c.gpr[RAX] = MEM_BASE + c.mem.len() as u64 - 1;
        let (stop, _) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE,
            },
            "16-bit load crossing page boundary must #PF ({policy:?})"
        );

        // 3. Faulting memory forms for DS, ES, SS: exact #PF I3 state.
        for (name, mov_bytes) in [
            ("mov ds, [rax]", &[0x8e, 0x18][..]),
            ("mov es, [rax]", &[0x8e, 0x00][..]),
            ("mov ss, [rax]", &[0x8e, 0x10][..]),
            ("mov ds, [rax] REX.W", &[0x48, 0x8e, 0x18][..]),
        ] {
            // add rbx, 7; std; mov <sreg>, [rax]; add rbx, 100
            let mut code = vec![0x48, 0x83, 0xc3, 0x07, 0xfd];
            let fault_off = code.len() as u64;
            code.extend_from_slice(mov_bytes);
            code.extend_from_slice(&[0x48, 0x83, 0xc3, 0x64]);

            let mut c = case(&code);
            c.gpr[RAX] = 0x1000; // unmapped
            c.gpr[RBX] = 10;
            c.rflags = 0x20_0002; // ID=1, DF=0
            let (stop, st) = run_stop(&mut f, &c);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: CODE_BASE + fault_off,
                },
                "{name} ({policy:?})"
            );
            assert_eq!(st.gpr[RBX], 17, "{name}: prior add committed, later didn't");
            assert_ne!(st.rflags & 0x400, 0, "{name}: DF from prior std preserved");
            assert_eq!(
                st.rflags & (1 << 21),
                1 << 21,
                "{name}: ID bit preserved on #PF"
            );
        }

        // 4. FS and GS selector loads update selector without touching FS/GS bases; CS load is #UD.
        for (name, bytes) in [
            ("mov fs, eax", &[0x8e, 0xe0][..]),
            ("mov gs, eax", &[0x8e, 0xe8][..]),
            ("mov fs, [rax]", &[0x8e, 0x20][..]),
            ("mov gs, [rax]", &[0x8e, 0x28][..]),
        ] {
            let mut c = case(bytes);
            c.gpr[RAX] = MEM_BASE + 0x100;
            let (stop, st) = run_stop(&mut f, &c);
            assert!(
                matches!(stop, Stop::Done),
                "{name} must translate and run cleanly: {stop:?}"
            );
            assert_eq!(st.gpr, c.gpr, "{name} must not alter any GPR");
        }
        let c = case(&[0x8e, 0xc8]); // mov cs, eax
        let (stop, _) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::InvalidOpcode,
                rip: CODE_BASE,
            }
        );
    }
}

#[test]
fn linux_x64_iretq_full_restore_chain_and_i3_faults() {
    // 1. Full context restore (rip, rsp, CF/PF/AF/ZF/SF/OF/DF/TF/NT/AC/ID,
    //    ignoring IF/IOPL/RF/VM/reserved bits) + clean JIT chaining into target block.
    // Code layout:
    //   +0x00: 8e d8             mov ds, eax
    //   +0x02: 8e c0             mov es, eax
    //   +0x04: 48 cf             iretq
    //   +0x06: 0f 0b             ud2               (unreachable if iretq jumps cleanly)
    //   +0x08 (target_rip):
    //          9c                pushfq
    //          5a                pop rdx           (captures architectural RFLAGS as seen by target)
    //          48 8d 40 01       lea rax, [rax+1]  (flags-preserving witness that target ran)
    #[rustfmt::skip]
    let restore_code = [
        0x8e, 0xd8,             // 00: mov ds, eax
        0x8e, 0xc0,             // 02: mov es, eax
        0x48, 0xcf,             // 04: iretq
        0x0f, 0x0b,             // 06: ud2
        0x9c,                   // 08: pushfq
        0x5a,                   // 09: pop rdx
        0x48, 0x8d, 0x40, 0x01, // 0a: lea rax, [rax+1]
    ];
    let target_rip = CODE_BASE + 0x08;
    let new_rsp = MEM_BASE + 0x1400;

    // Writable bits in RFLAGS for user-mode iretq:
    //   CF(0) | PF(2) | AF(4) | ZF(6) | SF(7) | TF(8) | DF(10) | OF(11) | NT(14) | AC(18) | ID(21)
    let writable_mask: u64 = 0x0024_4dd5;
    let cases_rflags: &[(u64, u64)] = &[
        // All writable bits but TF set (TF would single-step the target), PLUS non-writable
        // system/reserved bits (IOPL=3, RF=1, VM=1, VIF/VIP, upper 32 bits) and IF=0 (IF must
        // still read as 1 on pushfq!).
        (0x2, !(1u64 << 9 | 1 << 8)),
        // Clear every writable flag starting from all writable bits but TF set.
        (0x2 | writable_mask & !(1 << 8), 0x0),
        // Mixed realistic pattern: CF=1, ZF=1, DF=1, AC=1, IOPL=3 (ignored), IF=1.
        (
            0x2,
            (1 << 0) | (1 << 6) | (1 << 10) | (1 << 18) | (3 << 12) | 0x202,
        ),
        // Another mixed pattern: PF=1, AF=1, SF=1, OF=1, ID=1.
        (0x2, (1 << 2) | (1 << 4) | (1 << 7) | (1 << 11) | (1 << 21)),
    ];

    for opts in [
        linux_opts(Policy::Strict, Features::MODERN),
        linux_opts(Policy::Proven, Features::BASELINE),
        linux_prod_opts(),
    ] {
        let (_g, mut f) = armor_with(opts);
        for &(start_flags, frame_flags) in cases_rflags {
            let mut c = case(&restore_code);
            c.gpr[RAX] = 41;
            c.gpr[RSP] = MEM_BASE + 0x1000;
            c.rflags = start_flags;
            write_iretq_frame(
                &mut c.mem,
                0x1000,
                [target_rip, 0x33, frame_flags, new_rsp, 0x2b],
            );
            let (stop, st) = run_stop(&mut f, &c);
            assert!(
                matches!(stop, Stop::Done),
                "iretq restore (flags={frame_flags:#x}): {stop:?}"
            );
            assert_eq!(st.gpr[RAX], 42, "target block after iretq ran");
            assert_eq!(st.gpr[RSP], new_rsp, "iretq restored RSP");
            let want_pushfq = (frame_flags & writable_mask) | 0x202;
            assert_eq!(
                st.gpr[RDX], want_pushfq,
                "pushfq in target saw exact iretq RFLAGS (frame={frame_flags:#x})"
            );
            // `store_flags` reports bit 1 = 1 (without IF bit 9).
            assert_eq!(
                st.rflags,
                (frame_flags & writable_mask) | 0x2,
                "CpuState RFLAGS after iretq (frame={frame_flags:#x})"
            );
        }
    }

    // 2. Hot loop calling `iretq` repeatedly under full `armor-linux` options
    //    (Policy::Proven + indirect_ic + inline_l1_indirect): verifies `iretq`
    //    patches its indirect IC and stays inside JIT + inline L1 without exiting
    //    for host emulation.
    //
    // Layout:
    //   +0x00 (loop):
    //          48 8d 64 24 d8    lea rsp, [rsp - 40]   ; allocate 5-qword iretq frame
    //          48 89 1c 24       mov [rsp + 0], rbx    ; new_rip = target
    //          48 c7 44 24 08 33 00 00 00  mov qword [rsp + 8], 0x33
    //          48 c7 44 24 10 47 02 00 00  mov qword [rsp + 16], 0x247 (CF|PF|ZF|IF)
    //          48 89 6c 24 18    mov [rsp + 24], rbp   ; new_rsp = rbp
    //          48 c7 44 24 20 2b 00 00 00  mov qword [rsp + 32], 0x2b
    //          8e d8             mov ds, eax
    //          8e c0             mov es, eax
    //          48 cf             iretq
    //   target (+0x2e):
    //          75 0e             jnz fail              ; ZF must be 1 from iretq
    //          73 0c             jnc fail              ; CF must be 1 from iretq
    //          48 83 c0 01       add rax, 1
    //          48 83 e9 01       sub rcx, 1
    //          75 c2             jnz loop (back to +0x00)
    //          eb 02             jmp done (+0x3e)
    //   fail (+0x3c):
    //          0f 0b             ud2
    //   done (+0x3e): (end)
    let mut loop_code = Vec::new();
    loop_code.extend_from_slice(&[0x48, 0x8d, 0x64, 0x24, 0xd8]); // +00 (5)
    loop_code.extend_from_slice(&[0x48, 0x89, 0x1c, 0x24]); // +05 (4)
    loop_code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x08, 0x33, 0, 0, 0]); // +09 (9)
    loop_code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x10, 0x47, 0x02, 0, 0]); // +12 (9)
    loop_code.extend_from_slice(&[0x48, 0x89, 0x6c, 0x24, 0x18]); // +1b (5)
    loop_code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0x2b, 0, 0, 0]); // +20 (9)
    loop_code.extend_from_slice(&[0x8e, 0xd8, 0x8e, 0xc0, 0x48, 0xcf]); // +29 (6)
    let loop_target = CODE_BASE + loop_code.len() as u64; // +0x2f
    let jnz_fail_pos = loop_code.len();
    loop_code.extend_from_slice(&[0x75, 0x00]); // patched below
    let jnc_fail_pos = loop_code.len();
    loop_code.extend_from_slice(&[0x73, 0x00]); // patched below
    loop_code.extend_from_slice(&[0x48, 0x83, 0xc0, 0x01]); // add rax, 1
    loop_code.extend_from_slice(&[0x48, 0x83, 0xe9, 0x01]); // sub rcx, 1
    let jnz_loop_end = loop_code.len() + 2;
    loop_code.extend_from_slice(&[0x75, (-(jnz_loop_end as i8)) as u8]); // jnz +0x00
    loop_code.extend_from_slice(&[0xeb, 0x02]); // jmp done
    let fail_pos = loop_code.len();
    loop_code.extend_from_slice(&[0x0f, 0x0b]); // ud2
    loop_code[jnz_fail_pos + 1] = (fail_pos - (jnz_fail_pos + 2)) as u8;
    loop_code[jnc_fail_pos + 1] = (fail_pos - (jnc_fail_pos + 2)) as u8;

    {
        let (_g, mut f) = armor_with(linux_prod_opts());
        let mut c = case(&loop_code);
        c.gpr[RAX] = 0;
        c.gpr[RCX] = 16;
        c.gpr[RBX] = loop_target;
        c.gpr[5] = MEM_BASE + 0x1800; // rbp = steady rsp
        c.gpr[RSP] = MEM_BASE + 0x1800;
        let (stop, st) = run_stop(&mut f, &c);
        assert!(matches!(stop, Stop::Done), "iretq hot loop: {stop:?}");
        assert_eq!(st.gpr[RAX], 16);
        assert_eq!(st.gpr[RCX], 0);
        assert_eq!(st.gpr[RSP], MEM_BASE + 0x1800);
        assert!(
            f.cache().stats.ic_patched.load(AtomicOrd::Relaxed) >= 1,
            "iretq indirect exit should patch its inline cache"
        );
    }

    // 3. Dirty x87 cache before `iretq` is flushed on exit.
    //    fld1; fld1; faddp; iretq; (target: nop)
    #[rustfmt::skip]
    let x87_code = [
        0xd9, 0xe8,             // 00: fld1
        0xd9, 0xe8,             // 02: fld1
        0xde, 0xc1,             // 04: faddp st(1), st(0) -> ST(0) = 2.0
        0x48, 0xcf,             // 06: iretq
        0x90,                   // 08: nop (target)
    ];
    {
        let (_g, mut f) = armor_with(linux_opts(Policy::Proven, Features::MODERN));
        let mut c = case(&x87_code);
        c.gpr[RSP] = MEM_BASE + 0x1000;
        write_iretq_frame(
            &mut c.mem,
            0x1000,
            [CODE_BASE + 0x08, 0x33, 0x202, MEM_BASE + 0x1400, 0x2b],
        );
        let (stop, _) = run_stop(&mut f, &c);
        assert!(matches!(stop, Stop::Done), "x87 + iretq: {stop:?}");
        let raw = &f.thread.as_ref().unwrap().state;
        let top = ((raw.x87_fsw >> 11) & 7) as usize;
        assert_eq!(top, 7, "x87 TOP flushed across iretq");
        assert_eq!(
            raw.x87_st[top],
            2.0f64.to_bits(),
            "x87 ST(0)=2.0 flushed across iretq"
        );
    }

    // 4. Exact I3 page-fault recovery when ANY of the 5 qwords crosses into an
    //    unmapped page — especially `[rsp+32]` (SS) and `[rsp+8]` (CS), whose
    //    values are discarded but whose loads MUST still fault without modifying
    //    `rsp`, `rflags` (including `DF` and `eflags_sys`), or `rip`!
    // Code: add rbx, 1; std; iretq
    let fault_code = [0x48, 0x83, 0xc3, 0x01, 0xfd, 0x48, 0xcf];
    let iretq_rip = CODE_BASE + 5;

    for policy in [Policy::Strict, Policy::Proven] {
        let (_g, mut f) = armor_with(linux_opts(policy, Features::MODERN));
        // Fault at [rsp+32] (ss unmapped), [rsp+24], [rsp+16], [rsp+8] (cs unmapped), [rsp+0].
        // Use a full 16 KiB page (macOS arm64 page size) so `MEM_BASE + 0x4000` is unmapped.
        for mapped_bytes in [32usize, 24, 16, 8, 0] {
            let mut c = case(&fault_code);
            c.mem = vec![0; 0x4000];
            let mem_end = MEM_BASE + c.mem.len() as u64;
            let pre_rsp = mem_end - mapped_bytes as u64;
            c.gpr[RSP] = pre_rsp;
            c.gpr[RBX] = 99;
            // Distinct initial flags: AC(18)=1, ID(21)=1, DF=0 (then `std` sets DF=1).
            c.rflags = (1 << 18) | (1 << 21) | 0x2;
            // Fill the mapped prefix of the frame with inverted/distinct values so
            // any premature commit of `new_rsp` or `new_rflags` would be caught!
            let frame = [
                CODE_BASE + 0x100,     // new_rip
                0x33,                  // cs
                0x0000_0000_0000_0002, // new_rflags (clears DF, AC, ID, CF, etc.)
                MEM_BASE + 0x400,      // new_rsp (distinct from pre_rsp)
                0x2b,                  // ss
            ];
            let mut raw = [0u8; 40];
            write_iretq_frame(&mut raw, 0, frame);
            let off = c.mem.len() - mapped_bytes;
            c.mem[off..].copy_from_slice(&raw[..mapped_bytes]);

            let (stop, st) = run_stop(&mut f, &c);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: iretq_rip,
                },
                "iretq fault with mapped_bytes={mapped_bytes} ({policy:?})"
            );
            assert_eq!(
                st.gpr[RBX], 100,
                "I3: prior `add rbx, 1` committed (mapped_bytes={mapped_bytes})"
            );
            assert_eq!(
                st.gpr[RSP], pre_rsp,
                "I3: `rsp` untouched on iretq fault (mapped_bytes={mapped_bytes})"
            );
            // `add rbx, 1` (99 -> 100 = 0x64: even parity? 0x64 = 0b0110_0100 -> 3 ones -> PF=0;
            // CF=0, AF=0, ZF=0, SF=0, OF=0), `std` sets DF=1, AC & ID preserved.
            let want_flags = (1 << 10) | (1 << 18) | (1 << 21) | 0x2;
            assert_eq!(
                st.rflags, want_flags,
                "I3: `rflags` (including DF & eflags_sys) untouched on iretq fault (mapped_bytes={mapped_bytes})"
            );
        }

        // 5. `iretd` (CF) and `iretw` (66 CF) remain unsupported in 64-bit mode.
        for (name, bytes) in [("iretd", &[0xcf][..]), ("iretw", &[0x66, 0xcf][..])] {
            let c = case(bytes);
            let (stop, _) = run_stop(&mut f, &c);
            assert!(
                matches!(
                    stop,
                    Stop::Translate {
                        pc,
                        error: Error::Unsupported { .. }
                    } if pc == CODE_BASE
                ),
                "{name} must stay unsupported: {stop:?}"
            );
        }
    }
}

#[test]
fn x64_sreg_and_iretq_work_when_linux_syscall_false() {
    let (_g, mut f) = armor(); // default Options: linux_syscall = false
    for (name, bytes) in [
        ("mov eax, cs", &[0x8c, 0xc8][..]),
        ("mov ax, ss", &[0x66, 0x8c, 0xd0][..]),
        ("mov [rax], cs", &[0x8c, 0x08][..]),
        ("mov ds, eax", &[0x8e, 0xd8][..]),
        ("mov es, [rax]", &[0x8e, 0x00][..]),
        ("mov ss, eax", &[0x8e, 0xd0][..]),
    ] {
        let mut c = case(bytes);
        c.gpr[RAX] = MEM_BASE + 0x100;
        let (stop, _) = run_stop(&mut f, &c);
        assert!(
            matches!(stop, Stop::Done),
            "{name} must run when linux_syscall = false: {stop:?}"
        );
    }
    // iretq with a valid 5-qword frame pointing to the end sentinel.
    let mut c = case(&[0x48, 0xcf]);
    let target = CODE_BASE + 2;
    let new_rsp = MEM_BASE + 0x1900;
    write_iretq_frame(&mut c.mem, 0x1800, [target, 0x33, 0x202, new_rsp, 0x2b]);
    let (stop, st) = run_stop(&mut f, &c);
    assert!(
        matches!(stop, Stop::Done),
        "iretq must run when linux_syscall = false: {stop:?}"
    );
    assert_eq!(st.gpr[RSP], new_rsp);
}
