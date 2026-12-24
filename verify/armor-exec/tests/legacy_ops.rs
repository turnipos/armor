//! End-to-end ARM64 execution tests for the 8 legacy/general x86 instruction
//! groups exposed by FEX's `.asm` corpus:
//!
//! 1. `gap:a32-string`: 32-bit address-size override (`67h`) string ops in 64-bit mode
//! 2. `gap:reservednop`: multi-byte hintable NOPs (`0F 0D`, `0F 18..1F`, `Prefetch*`, `Bnd*`, `Cldemote`)
//! 3. `gap:seg-mov`: `MOV r/m16, Sreg`, `MOV Sreg, r/m16` (incl. `REX.R`), `POP FS/GS`, far `JMP`/`CALL`/`RETF`
//! 4. `gap:enter`: `ENTER imm16, imm8` (`C8`, 64/32/16-bit, nesting levels 0, 1, 2, >2)
//! 5. `gap:iret`: `IRETQ` (64-bit, outside `linux_syscall`) and `IRETD`/`IRETW` (32-bit)
//! 6. `gap:i386-pusha16`: 16-bit `PUSHAW`/`POPAW` in 32-bit mode
//! 7. `gap:i386-arpl`: legacy 32-bit `ARPL` (register & memory, all 16 RPL pairs, ZF-only)
//! 8. `gap:i386-loop16`: 16-bit `CX` `LOOP`/`LOOPE`/`LOOPNE` (`67h`) in 32-bit mode
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::state::{CpuState, Reason};
use armor_core::{Mode, Options};
use armor_exec::host::{MacHost, Mapping};
use armor_exec::{Armor, FUEL, fault, load_flags, store_flags};
use armor_oracle::{CODE_BASE, Case, Executor, FaultKind, MEM_BASE, State};
use armor_runtime::{Cache, Config, Stop, Thread, slice_fetch};
use std::sync::{Mutex, MutexGuard};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RBP: usize = 5;
const RSI: usize = 6;
const RDI: usize = 7;

static SERIAL: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn case64(code: &[u8]) -> Case {
    let mut c = Case {
        code: code.to_vec(),
        code_base: CODE_BASE,
        mem_base: MEM_BASE,
        mem: vec![0; 0x2000],
        gpr: [0; 16],
        rflags: 0x202,
        xmm: [0; 16],
        mxcsr: 0x1f80,
    };
    c.gpr[RSP] = MEM_BASE + 0x1800;
    c
}

fn run64(code: &[u8], init: impl FnOnce(&mut Case)) -> State {
    let _g = lock();
    let mut f = Armor::new().unwrap();
    let mut c = case64(code);
    init(&mut c);
    f.run(&c)
        .unwrap_or_else(|e| panic!("x64 run failed: {e:?}"))
}

/// Low-level 64-bit runner allowing custom `stop_at` PC (used to verify far
/// jump/call targets in the low 4 GiB without mapping macOS `__PAGEZERO`).
fn run64_stop_at(
    code: &[u8],
    stop_at: u64,
    init: impl FnOnce(&mut CpuState, &mut [u8]),
) -> (Stop, CpuState, Vec<u8>) {
    let _g = lock();
    let mem = Mapping::new(MEM_BASE, 0x2000).unwrap();
    let mut cache = Cache::new(
        MacHost::new(),
        Config {
            arena_size: 2 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 4,
            opts: Options::default(),
            smc: false,
            ..Config::default()
        },
    )
    .unwrap();
    fault::install().unwrap();
    let mut t: Thread = cache.attach().unwrap();
    t.state.gpr = [0; 16];
    t.state.gpr[RSP] = MEM_BASE + 0x1800;
    t.state.rip = CODE_BASE;
    t.state.fuel = FUEL;
    t.state.mxcsr = 0x1f80;
    t.state.xmm = [0; 16];
    t.state.reset_x87();
    t.state.seg_base = [0, MEM_BASE];
    load_flags(&mut t.state, 0x202);
    let mut mem_copy = vec![0u8; 0x2000];
    init(&mut t.state, &mut mem_copy);
    // SAFETY: `mem` owns `[MEM_BASE, MEM_BASE + 0x2000)`.
    let mem_slice = unsafe { core::slice::from_raw_parts_mut(mem.base as *mut u8, 0x2000) };
    mem_slice.copy_from_slice(&mem_copy);
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: mem.base,
        mem_hi: mem.base + mem.len as u64,
        smc: &cache,
    });
    let fetch = slice_fetch(CODE_BASE, code);
    let stop = cache.run(&mut t, &fetch, Some(stop_at));
    drop(_armed);
    let out_mem = mem_slice.to_vec();
    let out_st = *t.state;
    cache.detach(t);
    let _ = &mut cache;
    (stop, out_st, out_mem)
}

const GUEST_BASE: u64 = 0x94_0000_0000;
const HOST_STACK: u64 = 0x95_0000_0000;
const HOST_STACK_LEN: usize = 0x4_0000;
const EIP32: u64 = 0x0040_1000;
const MEM32: u32 = 0x0010_0000;
const MEM32_LEN: usize = 0x1_0000;
const ESP32_0: u32 = 0x0010_8000;

struct X86Runner {
    cache: Box<Cache<MacHost>>,
    thread: Option<Thread>,
    mem: Mapping,
    _stack: Mapping,
    host_sp: u64,
}

impl X86Runner {
    fn new() -> Self {
        let cache = Box::new(
            Cache::new(
                MacHost::new(),
                Config {
                    arena_size: 4 << 20,
                    arenas: 2,
                    l2_log2: 10,
                    max_threads: 4,
                    opts: Options {
                        mode: Mode::X86,
                        guest_base: GUEST_BASE,
                        ..Options::default()
                    },
                    smc: false,
                    ..Config::default()
                },
            )
            .unwrap(),
        );
        fault::install().unwrap();
        let thread = Some(cache.attach().unwrap());
        let mem = Mapping::new(GUEST_BASE + u64::from(MEM32), MEM32_LEN).unwrap();
        let stack = Mapping::new(HOST_STACK, HOST_STACK_LEN).unwrap();
        let host_sp = stack.base + HOST_STACK_LEN as u64 - 64;
        Self {
            cache,
            thread,
            mem,
            _stack: stack,
            host_sp,
        }
    }

    fn off(addr: u32) -> usize {
        (addr - MEM32) as usize
    }

    fn put16(&mut self, addr: u32, v: u16) {
        self.mem.bytes_mut()[Self::off(addr)..Self::off(addr) + 2]
            .copy_from_slice(&v.to_le_bytes());
    }

    fn put32(&mut self, addr: u32, v: u32) {
        self.mem.bytes_mut()[Self::off(addr)..Self::off(addr) + 4]
            .copy_from_slice(&v.to_le_bytes());
    }

    fn get16(&self, addr: u32) -> u16 {
        u16::from_le_bytes(
            self.mem.bytes()[Self::off(addr)..Self::off(addr) + 2]
                .try_into()
                .unwrap(),
        )
    }

    fn get32(&self, addr: u32) -> u32 {
        u32::from_le_bytes(
            self.mem.bytes()[Self::off(addr)..Self::off(addr) + 4]
                .try_into()
                .unwrap(),
        )
    }

    fn run(&mut self, code: &[u8], init: impl FnOnce(&mut CpuState)) -> (Stop, CpuState) {
        self.run_stop_at(code, EIP32 + code.len() as u64, init)
    }

    fn run_stop_at(
        &mut self,
        code: &[u8],
        stop_at: u64,
        init: impl FnOnce(&mut CpuState),
    ) -> (Stop, CpuState) {
        let t = self.thread.as_mut().unwrap();
        t.state.gpr = [0; 16];
        t.state.gpr[RSP] = self.host_sp;
        t.state.set_esp(ESP32_0);
        t.state.rip = EIP32;
        t.state.fuel = FUEL;
        t.state.mxcsr = 0x1f80;
        t.state.xmm = [0; 16];
        t.state.reset_x87();
        t.state.seg_base = [0; 2];
        load_flags(&mut t.state, 0x202);
        init(&mut t.state);
        self.cache
            .invalidate(None, EIP32, EIP32 + code.len() as u64 + 16);
        let (jit_lo, jit_hi) = self.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: self.cache.glue().trap,
            index: self.cache.index(),
            mem_lo: self.mem.base,
            mem_hi: self.mem.base + self.mem.len as u64,
            smc: &*self.cache,
        });
        let fetch = slice_fetch(EIP32, code);
        let stop = self.cache.run(t, &fetch, Some(stop_at));
        drop(_armed);
        assert_eq!(t.state.gpr[RSP], self.host_sp, "host SP must be preserved");
        (stop, *t.state)
    }
}

impl Drop for X86Runner {
    fn drop(&mut self) {
        if let Some(t) = self.thread.take() {
            self.cache.detach(t);
        }
    }
}

// =========================================================================
// 1. gap:a32-string: 32-bit address-size override (67h) string ops in x64
// =========================================================================

#[test]
fn gap_a32_string_x64_ir_and_runtime_semantics() {
    // Verify all 5 string families (`MOVS`/`STOS`/`LODS`/`CMPS`/`SCAS`, with &
    // without `REP`/`REPE`/`REPNE`) translate and verify cleanly in 64-bit mode
    // with 67h address-size override, and never take the 64-bit `RepString` fast path.
    let a32_cases: &[(&str, &[u8])] = &[
        ("a32 lodsq", &[0x67, 0x48, 0xad]),
        ("a32 rep lodsq", &[0x67, 0xf3, 0x48, 0xad]),
        ("a32 cmpsb", &[0x67, 0xa6]),
        ("a32 rep cmpsb", &[0x67, 0xf3, 0xa6]),
        ("a32 repne cmpsb", &[0x67, 0xf2, 0xa6]),
        ("a32 scasb", &[0x67, 0xae]),
        ("a32 repne scasb", &[0x67, 0xf2, 0xae]),
        ("a32 movsb", &[0x67, 0xa4]),
        ("a32 rep movsb", &[0x67, 0xf3, 0xa4]),
        ("a32 stosq", &[0x67, 0x48, 0xab]),
        ("a32 rep stosq", &[0x67, 0xf3, 0x48, 0xab]),
    ];
    for (name, bytes) in a32_cases {
        let f = armor_core::frontend::build(bytes, CODE_BASE, 64)
            .unwrap_or_else(|e| panic!("{name} failed to build: {e:?}"));
        armor_core::ir::verify::verify(&f).unwrap_or_else(|e| panic!("{name} IR invalid: {e:?}"));
        let ir_text = f.to_string();
        assert!(
            !ir_text.contains("rep_string"),
            "{name} must not lower to 64-bit RepString:\n{ir_text}"
        );
        assert!(
            ir_text.contains("trunc.i32"),
            "{name} must mask pointers/counters to 32 bits:\n{ir_text}"
        );
    }

    // Runtime execution check 1: `a32 rep ...` with ECX == 0 and non-zero upper
    // 32 bits of RCX must execute 0 iterations (no memory access, RCX untouched).
    for (name, bytes) in [
        ("a32 rep lodsq", &[0x67, 0xf3, 0x48, 0xad][..]),
        ("a32 rep cmpsb", &[0x67, 0xf3, 0xa6][..]),
        ("a32 repne scasb", &[0x67, 0xf2, 0xae][..]),
        ("a32 rep movsb", &[0x67, 0xf3, 0xa4][..]),
        ("a32 rep stosq", &[0x67, 0xf3, 0x48, 0xab][..]),
    ] {
        let st = run64(bytes, |c| {
            c.gpr[RCX] = 0xdead_beef_0000_0000;
            c.gpr[RSI] = 0x5152_5354_1000_0100;
            c.gpr[RDI] = 0x6162_6364_1000_0200;
            c.gpr[RAX] = 0x1234_5678;
        });
        assert_eq!(st.gpr[RCX], 0xdead_beef_0000_0000, "{name} ECX=0 keeps RCX");
        assert_eq!(st.gpr[RSI], 0x5152_5354_1000_0100, "{name} ECX=0 keeps RSI");
        assert_eq!(st.gpr[RDI], 0x6162_6364_1000_0200, "{name} ECX=0 keeps RDI");
    }

    // Runtime execution check 2: verify `a32` actually truncates RSI/RDI to the
    // low 32 bits when forming the memory address (exact fault address on macOS
    // `__PAGEZERO` is `0x1000_0100`, NOT `0x5152_5354_1000_0100`), with I3 state.
    let _g = lock();
    let mut f = Armor::new().unwrap();
    for (name, bytes, want_addr) in [
        ("a32 lodsq", &[0x67, 0x48, 0xad][..], 0x0008_0000u64),
        ("a32 cmpsb", &[0x67, 0xa6][..], 0x0008_0000u64),
        ("a32 scasb", &[0x67, 0xae][..], 0x1000_0100u64),
        ("a32 movsb", &[0x67, 0xa4][..], 0x0008_0000u64),
        ("a32 stosb", &[0x67, 0xaa][..], 0x1000_0100u64),
    ] {
        let mut c = case64(bytes);
        c.gpr[RSI] = 0x5152_5354_0008_0000;
        c.gpr[RDI] = 0x6162_6364_1000_0100;
        let err = f
            .run(&c)
            .expect_err(&format!("{name} should fault on low-4GiB pagezero"));
        assert_eq!(err.kind, FaultKind::Access, "{name}: {err:?}");
        assert_eq!(err.rip, Some(CODE_BASE), "{name}: {err:?}");
        assert_eq!(
            err.addr,
            Some(want_addr),
            "{name} must truncate upper 32 bits of pointer"
        );
        let st = err.state.expect("exact I3 fault state");
        assert_eq!(st.gpr[RSI], 0x5152_5354_0008_0000, "{name} I3 RSI");
        assert_eq!(st.gpr[RDI], 0x6162_6364_1000_0100, "{name} I3 RDI");
    }
}

// =========================================================================
// 2. gap:reservednop: multi-byte hintable NOPs (`0F 0D`, `0F 18..1F`)
// =========================================================================

#[test]
fn gap_reservednop_prefetch_and_0f19_encodings() {
    // Reproduces `prefetch_nop.asm`, `Prefetch.asm`, and `0F_19.asm` in full!
    let mut code = Vec::new();
    // prefetch_nop.asm: `0F 18 CB` (register operand on prefetch t0 -> NOP)
    code.extend_from_slice(&[0x0f, 0x18, 0xcb]);

    // Prefetch.asm: 0F 18 /0..7 and 0F 0D /0..7 with prefixes none, 66, F2, F3
    for &op2 in &[0x18u8, 0x0du8] {
        for &pre in &[None, Some(0x66u8), Some(0xf2u8), Some(0xf3u8)] {
            for reg in 0..8u8 {
                if let Some(p) = pre {
                    code.push(p);
                }
                code.extend_from_slice(&[0x0f, op2, reg << 3]); // [rax]
            }
        }
    }

    // 0F_19.asm: 0F 19..1E modrm 0x02 ([rdx]) with prefixes none, 66, 48
    // plus standard 0F 1F NOP word/dword/qword [rdx]
    code.extend_from_slice(&[0x66, 0x0f, 0x1f, 0x02]); // nop word [rdx]
    code.extend_from_slice(&[0x0f, 0x1f, 0x02]); // nop dword [rdx]
    code.extend_from_slice(&[0x48, 0x0f, 0x1f, 0x02]); // nop qword [rdx]
    for op2 in 0x19u8..=0x1eu8 {
        code.extend_from_slice(&[0x0f, op2, 0x02]);
        code.extend_from_slice(&[0x66, 0x0f, op2, 0x02]);
        code.extend_from_slice(&[0x48, 0x0f, op2, 0x02]);
    }
    // Load [rdx] into XMM0 to prove none of the NOPs modified memory.
    code.extend_from_slice(&[0x0f, 0x28, 0x02]); // movaps xmm0, [rdx]

    let init_flags = 0x24_0cd7u64;
    let st = run64(&code, |c| {
        c.gpr[RAX] = MEM_BASE; // also test with valid addr
        c.gpr[RDX] = MEM_BASE + 0x100;
        c.rflags = init_flags;
        c.mem[0x100..0x108].copy_from_slice(&0x4142_4344_4546_4748u64.to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&0x5152_5354_5556_5758u64.to_le_bytes());
    });
    assert_eq!(
        st.xmm[0],
        (0x5152_5354_5556_5758u128 << 64) | 0x4142_4344_4546_4748u128
    );
    assert_eq!(st.rflags, init_flags, "hintable NOPs must preserve flags");

    // Hintable NOPs must not fault even when their memory operand is unmapped!
    let mut unmapped_code = Vec::new();
    unmapped_code.extend_from_slice(&[0x0f, 0x18, 0xcb]); // register operand
    for op2 in [0x0du8, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f] {
        unmapped_code.extend_from_slice(&[0x0f, op2, 0x20]); // /4 [rax]
    }
    let st = run64(&unmapped_code, |c| {
        c.gpr[RAX] = 0x1000; // unmapped
    });
    assert_eq!(st.gpr[RAX], 0x1000);
}

// =========================================================================
// 3. gap:seg-mov: MOV Sreg, POP FS/GS, far JMP/CALL/RETF (64-bit & 32-bit)
// =========================================================================

#[test]
fn gap_seg_mov_x64_roundtrip_rex_r_pop_and_far_branches() {
    // 1. Primary_8C.asm + Primary_8C_2.asm (with REX.R 0x44):
    //    Write ES=0x4142, SS=0x4143, DS=0x4144 and read back via `mov r16, Sreg`.
    #[rustfmt::skip]
    let code_8c = [
        0x48, 0xc7, 0xc0, 0x42, 0x41, 0x00, 0x00, // mov rax, 0x4142
        0x8e, 0xc0,                               // mov es, ax
        0x48, 0xff, 0xc0,                         // inc rax (0x4143)
        0x8e, 0xd0,                               // mov ss, ax
        0x48, 0xff, 0xc0,                         // inc rax (0x4144)
        0x8e, 0xd8,                               // mov ds, ax
        0x48, 0x31, 0xc0,                         // xor rax, rax
        0x48, 0x31, 0xdb,                         // xor rbx, rbx
        0x48, 0x31, 0xc9,                         // xor rcx, rcx
        0x66, 0x8c, 0xc0,                         // mov ax, es
        0x66, 0x8c, 0xd3,                         // mov bx, ss
        0x66, 0x8c, 0xd9,                         // mov cx, ds
    ];
    let st = run64(&code_8c, |_| {});
    assert_eq!(st.gpr[RAX], 0x4142);
    assert_eq!(st.gpr[RBX], 0x4143);
    assert_eq!(st.gpr[RCX], 0x4144);

    // Same with REX.R (0x44) prefix (`Primary_8C_2.asm`) — REX.R is ignored on Sreg!
    #[rustfmt::skip]
    let code_8c_2 = [
        0x48, 0xc7, 0xc0, 0x42, 0x41, 0x00, 0x00, // mov rax, 0x4142
        0x44, 0x8e, 0xc0,                         // REX.R + mov es, ax
        0x48, 0xff, 0xc0,                         // inc rax
        0x44, 0x8e, 0xd0,                         // REX.R + mov ss, ax
        0x48, 0xff, 0xc0,                         // inc rax
        0x44, 0x8e, 0xd8,                         // REX.R + mov ds, ax
        0x48, 0x31, 0xc0,                         // xor rax, rax
        0x48, 0x31, 0xdb,                         // xor rbx, rbx
        0x48, 0x31, 0xc9,                         // xor rcx, rcx
        0x66, 0x44, 0x8c, 0xc0,                   // 66 + REX.R + mov ax, es
        0x44, 0x66, 0x8c, 0xc2,                   // REX.R before 66 (`db 0x44; mov dx, es`)
        0x44, 0x8c, 0xd3,                         // REX.R + mov ebx, ss (32-bit zext)
        0x4c, 0x8c, 0xd9,                         // REX.WR + mov rcx, ds (64-bit zext)
    ];
    let st = run64(&code_8c_2, |c| {
        c.gpr[RDX] = 0;
        c.gpr[RBX] = u64::MAX;
        c.gpr[RCX] = u64::MAX;
    });
    assert_eq!(st.gpr[RAX], 0x4142);
    assert_eq!(st.gpr[RDX], 0x4142);
    assert_eq!(st.gpr[RBX], 0x4143);
    assert_eq!(st.gpr[RCX], 0x4144);

    // 2. 64-bit `push fs/gs`, `pop fs/gs` (64-bit and 16-bit) preserve GS base.
    #[rustfmt::skip]
    let code_fsgs = [
        0x68, 0x77, 0x12, 0x00, 0x00, // push 0x1277
        0x0f, 0xa1,                   // pop fs
        0x66, 0x68, 0x88, 0x34,       // push word 0x3488
        0x66, 0x0f, 0xa9,             // o16 pop gs
        0x8c, 0xe0,                   // mov eax, fs
        0x8c, 0xeb,                   // mov ebx, gs
        0x65, 0x8b, 0x0c, 0x25, 0x20, 0, 0, 0, // mov ecx, gs:[0x20] (GS base intact!)
    ];
    let st = run64(&code_fsgs, |c| {
        c.mem[0x20..0x24].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    });
    assert_eq!(st.gpr[RAX], 0x1277);
    assert_eq!(st.gpr[RBX], 0x3488);
    assert_eq!(st.gpr[RCX], 0xdead_beef);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x1800);

    // 3. Far JMP (`FF /5`), Far CALL o32/o64 (`FF /3`, `48 FF /3`), and RETF (`CB`/`CA`, `48 CB`/`48 CA`):
    //    `jmp far [rsp]` with 32-bit target `0x0001_2345` + CS `0x33`.
    let (stop, st, _) = run64_stop_at(&[0xff, 0x2c, 0x24], 0x0001_2345, |_, mem| {
        mem[0x1800..0x1804].copy_from_slice(&0x0001_2345u32.to_le_bytes());
        mem[0x1804..0x1806].copy_from_slice(&0x0033u16.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.rip, 0x0001_2345);

    // `call far dword [rsp]` (3 bytes: FF 1C 24): pushes 4B CS + 4B return RIP (RSP -= 8).
    let (stop, st, mem) = run64_stop_at(&[0xff, 0x1c, 0x24], 0x0001_2345, |_, mem| {
        mem[0x1800..0x1804].copy_from_slice(&0x0001_2345u32.to_le_bytes());
        mem[0x1804..0x1806].copy_from_slice(&0x0033u16.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.rip, 0x0001_2345);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x17f8);
    assert_eq!(
        u32::from_le_bytes(mem[0x17f8..0x17fc].try_into().unwrap()),
        (CODE_BASE + 3) as u32
    );
    assert_eq!(
        u32::from_le_bytes(mem[0x17fc..0x1800].try_into().unwrap()),
        0x33
    );

    // `o64 call far [rsp]` (4 bytes: 48 FF 1C 24): reads m16:32 (AMD64/FEX),
    // pushes 8B CS + 8B return RIP (RSP -= 16).
    let (stop, st, mem) = run64_stop_at(&[0x48, 0xff, 0x1c, 0x24], 0x0001_2345, |_, mem| {
        mem[0x1800..0x1804].copy_from_slice(&0x0001_2345u32.to_le_bytes());
        mem[0x1804..0x1806].copy_from_slice(&0x0033u16.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.rip, 0x0001_2345);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x17f0);
    assert_eq!(
        u64::from_le_bytes(mem[0x17f0..0x17f8].try_into().unwrap()),
        CODE_BASE + 4
    );
    assert_eq!(
        u64::from_le_bytes(mem[0x17f8..0x1800].try_into().unwrap()),
        0x33
    );

    // `o32 retf`, `o32 retf 0x1234`, `o64 retf`, `o64 retf 0x8100`.
    let (stop, st, _) = run64_stop_at(&[0xcb], 0x0001_4444, |_, mem| {
        mem[0x1800..0x1804].copy_from_slice(&0x0001_4444u32.to_le_bytes());
        mem[0x1804..0x1808].copy_from_slice(&0x33u32.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.rip, 0x0001_4444);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x1808);

    let (stop, st, _) = run64_stop_at(&[0xca, 0x34, 0x12], 0x0001_4444, |_, mem| {
        mem[0x1800..0x1804].copy_from_slice(&0x0001_4444u32.to_le_bytes());
        mem[0x1804..0x1808].copy_from_slice(&0x33u32.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x1808 + 0x1234);

    let (stop, st, _) = run64_stop_at(&[0x48, 0xcb], CODE_BASE + 2, |_, mem| {
        mem[0x1800..0x1808].copy_from_slice(&(CODE_BASE + 2).to_le_bytes());
        mem[0x1808..0x1810].copy_from_slice(&0x33u64.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x1810);

    let (stop, st, _) = run64_stop_at(&[0x48, 0xca, 0x00, 0x81], CODE_BASE + 4, |_, mem| {
        mem[0x1800..0x1808].copy_from_slice(&(CODE_BASE + 4).to_le_bytes());
        mem[0x1808..0x1810].copy_from_slice(&0x33u64.to_le_bytes());
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x1810 + 0x8100);
}

#[test]
fn gap_seg_mov_i386_primary_8c_and_pop_segments() {
    let _g = lock();
    let mut x = X86Runner::new();

    // 1. 32Bit_ASM/Primary/Primary_8C.asm: write GS/FS/ES = 0x33, store 16-bit to memory.
    let base = MEM32 + 0x200;
    x.put32(base, 0xffff_ffff);
    x.put32(base + 4, 0xffff_ffff);
    x.put32(base + 8, 0xffff_ffff);
    #[rustfmt::skip]
    let code_8c = [
        0xb8, 0x33, 0x00, 0x00, 0x00, // mov eax, 0x33
        0x8e, 0xe8,                   // mov gs, ax
        0x8e, 0xe0,                   // mov fs, ax
        0x8e, 0xc0,                   // mov es, ax
        0x8c, 0x6d, 0x00,             // mov word [ebp+0], gs
        0x8c, 0x65, 0x04,             // mov word [ebp+4], fs
        0x8c, 0x45, 0x08,             // mov word [ebp+8], es
        0x8b, 0x45, 0x00,             // mov eax, [ebp+0]
        0x8b, 0x5d, 0x04,             // mov ebx, [ebp+4]
        0x8b, 0x4d, 0x08,             // mov ecx, [ebp+8]
    ];
    let (stop, st) = x.run(&code_8c, |s| s.gpr[RBP] = u64::from(base));
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 0xffff_0033);
    assert_eq!(st.gpr[RBX], 0xffff_0033);
    assert_eq!(st.gpr[RCX], 0xffff_0033);

    // 2. 32Bit_ASM/Primary/Primary_8C_2.asm: 16-bit insert vs 32-bit zext.
    #[rustfmt::skip]
    let code_8c_2 = [
        0xb8, 0x33, 0x00, 0x00, 0x00, // mov eax, 0x33
        0x8e, 0xe8,                   // mov gs, ax
        0x8e, 0xe0,                   // mov fs, ax
        0x8e, 0xc0,                   // mov es, ax
        0xb8, 0xff, 0xff, 0xff, 0xff, // mov eax, -1
        0xbb, 0xff, 0xff, 0xff, 0xff, // mov ebx, -1
        0xb9, 0xff, 0xff, 0xff, 0xff, // mov ecx, -1
        0x66, 0x8c, 0xe8,             // mov ax, gs  (16-bit insert -> 0xFFFF0033)
        0x8c, 0xe3,                   // mov ebx, fs (32-bit zext   -> 0x00000033)
        0x8c, 0xc1,                   // mov ecx, es (32-bit zext   -> 0x00000033)
    ];
    let (stop, st) = x.run(&code_8c_2, |_| {});
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 0xffff_0033);
    assert_eq!(st.gpr[RBX], 0x33);
    assert_eq!(st.gpr[RCX], 0x33);

    // 3. 32Bit_ASM/Primary/Pop_Segments.asm: pop ss/ds/es/fs/gs in both 32-bit and 16-bit.
    #[rustfmt::skip]
    let code_pop = [
        0x31, 0xc0,                   // xor eax, eax
        0x50, 0x50, 0x50, 0x50, 0x50, // 5 × push eax (20 bytes)
        0x66, 0x50, 0x66, 0x50, 0x66, 0x50, 0x66, 0x50, 0x66, 0x50, // 5 × push ax (10 bytes)
        0x17, 0x1f, 0x07, 0x0f, 0xa1, 0x0f, 0xa9, // pop ss; pop ds; pop es; pop fs; pop gs
        0x66, 0x17, 0x66, 0x1f, 0x66, 0x07, 0x66, 0x0f, 0xa1, 0x66, 0x0f, 0xa9, // o16 pops
    ];
    let (stop, st) = x.run(&code_pop, |_| {});
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.esp(), ESP32_0);

    // 4. 32-bit `call far dword [ebp]` + `retf 4` round-trip.
    let fp = MEM32 + 0x400;
    let fn_eip = (EIP32 + 0x10) as u32;
    x.put32(fp, fn_eip);
    x.put16(fp + 4, 0x0023);
    // +00: 6a 00           push 0 (4B arg popped by retf 4)
    // +02: ff 5d 00        call far dword [ebp] -> jumps to +0x10
    // +05: eb 0f           jmp +0x0f -> +0x16 (done)
    // +07..+10: 9 × nop
    // +10: b8 2a 00 00 00  mov eax, 42
    // +15: ca 04 00        retf 4 -> returns to +0x05, pops 4 extra bytes!
    // +18: (end; wait +05 + 2 + 0x11 = +0x18)
    #[rustfmt::skip]
    let code_far32 = [
        0x6a, 0x00,
        0xff, 0x5d, 0x00,
        0xeb, 0x11,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0xb8, 0x2a, 0x00, 0x00, 0x00,
        0xca, 0x04, 0x00,
    ];
    let (stop, st) = x.run(&code_far32, |s| s.gpr[RBP] = u64::from(fp));
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 42);
    assert_eq!(st.esp(), ESP32_0);
}

// =========================================================================
// 4. gap:enter: ENTER imm16, imm8 (64/32/16-bit, nesting levels 0, 1, 2, 3)
// =========================================================================

#[test]
fn gap_enter_x64_and_i386_all_levels_and_o16() {
    // 1. x64 `enter 0x10, 0` (`Primary_C8.asm`)
    let st = run64(&[0xc8, 0x10, 0x00, 0x00], |c| {
        c.gpr[RSP] = MEM_BASE + 0x1000;
        c.gpr[RBP] = MEM_BASE + 0x1000;
    });
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x0fe8);
    assert_eq!(st.gpr[RBP], MEM_BASE + 0x0ff8);
    assert_eq!(
        u64::from_le_bytes(st.mem[0x0ff8..0x1000].try_into().unwrap()),
        MEM_BASE + 0x1000
    );

    // 2. x64 `enter 0x10, 1` (level 1 pushes old RBP then FrameTemp)
    let st = run64(&[0xc8, 0x10, 0x00, 0x01], |c| {
        c.gpr[RSP] = MEM_BASE + 0x1000;
        c.gpr[RBP] = MEM_BASE + 0x1400;
    });
    assert_eq!(st.gpr[RBP], MEM_BASE + 0x0ff8);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x0fe0);
    assert_eq!(
        u64::from_le_bytes(st.mem[0x0ff8..0x1000].try_into().unwrap()),
        MEM_BASE + 0x1400
    );
    assert_eq!(
        u64::from_le_bytes(st.mem[0x0ff0..0x0ff8].try_into().unwrap()),
        MEM_BASE + 0x0ff8
    );

    // 3. x64 `enter 0x10, 2` (`Primary_C8_2.asm`)
    #[rustfmt::skip]
    let code_c8_2 = [
        0xc8, 0x10, 0x00, 0x02,       // enter 0x10, 2
        0x48, 0x8b, 0x44, 0x24, 0x18, // mov rax, [rsp + 0x18]
    ];
    let st = run64(&code_c8_2, |c| {
        c.gpr[RSP] = MEM_BASE + 0x1000;
        c.gpr[RBP] = MEM_BASE + 0x1800;
        c.mem[0x17f8..0x1800].copy_from_slice(&0x4142_4344_4546_4748u64.to_le_bytes());
    });
    assert_eq!(st.gpr[RAX], 0x4142_4344_4546_4748);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x0fd8);
    assert_eq!(st.gpr[RBP], MEM_BASE + 0x0ff8);

    // 4. x64 `enter 0x8, 3` (nesting > 2, copies 2 display pointers + FrameTemp)
    let st = run64(&[0xc8, 0x08, 0x00, 0x03], |c| {
        c.gpr[RSP] = MEM_BASE + 0x1000;
        c.gpr[RBP] = MEM_BASE + 0x1800;
        c.mem[0x17f8..0x1800].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        c.mem[0x17f0..0x17f8].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());
    });
    assert_eq!(st.gpr[RBP], MEM_BASE + 0x0ff8);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x0fd8);
    assert_eq!(
        u64::from_le_bytes(st.mem[0x0ff0..0x0ff8].try_into().unwrap()),
        0x1111_2222_3333_4444
    );
    assert_eq!(
        u64::from_le_bytes(st.mem[0x0fe8..0x0ff0].try_into().unwrap()),
        0x5555_6666_7777_8888
    );
    assert_eq!(
        u64::from_le_bytes(st.mem[0x0fe0..0x0fe8].try_into().unwrap()),
        MEM_BASE + 0x0ff8
    );

    // 5. x64 `db 0x66; enter 0x10, 0` (`Primary_C8_o16.asm`)
    let st = run64(&[0x66, 0xc8, 0x10, 0x00, 0x00], |c| {
        c.gpr[RSP] = MEM_BASE + 0x1000;
        c.gpr[RBP] = MEM_BASE + 0x1000;
    });
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x0fee);
    assert_eq!(st.gpr[RBP], MEM_BASE + 0x0ffe);

    // 6. i386 `enter 0x10, 2` (32-bit) and `o16 enter 0x10, 2` (16-bit)
    let _g = lock();
    let mut x = X86Runner::new();
    let old_ebp = MEM32 + 0x9000;
    x.put32(old_ebp - 4, 0xfeed_face);
    let (stop, st) = x.run(&[0xc8, 0x10, 0x00, 0x02], |s| {
        s.set_esp(ESP32_0);
        s.gpr[RBP] = u64::from(old_ebp);
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RBP], u64::from(ESP32_0 - 4));
    assert_eq!(st.esp(), ESP32_0 - 12 - 0x10);
    assert_eq!(x.get32(ESP32_0 - 4), old_ebp);
    assert_eq!(x.get32(ESP32_0 - 8), 0xfeed_face);
    assert_eq!(x.get32(ESP32_0 - 12), ESP32_0 - 4);

    // i386 `o16 enter 0x10, 2`: 2-byte pushes, upper 16 bits of EBP preserved!
    x.put16(old_ebp - 2, 0xbeef);
    let (stop, st) = x.run(&[0x66, 0xc8, 0x10, 0x00, 0x02], |s| {
        s.set_esp(ESP32_0);
        s.gpr[RBP] = u64::from(old_ebp);
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.esp(), ESP32_0 - 6 - 0x10);
    assert_eq!(
        st.gpr[RBP],
        u64::from((old_ebp & 0xffff_0000) | ((ESP32_0 - 2) & 0xffff))
    );
    assert_eq!(x.get16(ESP32_0 - 2), old_ebp as u16);
    assert_eq!(x.get16(ESP32_0 - 4), 0xbeef);
    assert_eq!(x.get16(ESP32_0 - 6), (ESP32_0 - 2) as u16);
}

// =========================================================================
// 5. gap:iret: IRETQ (64-bit, default options) & IRETD/IRETW (32-bit)
// =========================================================================

#[test]
fn gap_iret_x64_iretq_and_i386_iretd_iretw() {
    // 1. x64 `Primary_CF.asm` (outside `linux_syscall`!):
    //    Push SS, RSP, RFLAGS, CS, RIP; `mov eax, -1; iretq`; `.end: mov eax, 1`.
    //    Layout:
    //    +00: 48 8d 1d 22 00 00 00   lea rbx, [rip + 0x22] (-> +0x29)
    //    +07: 48 c7 c1 33 00 00 00   mov rcx, 0x33
    //    +0e: 48 89 e2               mov rdx, rsp
    //    +11: b8 2b 00 00 00         mov eax, 0x2b
    //    +16: 50                     push rax (SS)
    //    +17: 52                     push rdx (RSP)
    //    +18: b8 47 06 00 00         mov eax, 0x647 (CF|PF|ZF|DF|IF)
    //    +1d: 50                     push rax (RFLAGS)
    //    +1e: 51                     push rcx (CS)
    //    +1f: 53                     push rbx (RIP)
    //    +20: b8 ff ff ff ff         mov eax, -1
    //    +25: 48 cf                  iretq
    //    +27: 0f 0b                  ud2 (unreachable)
    //    +29: b8 01 00 00 00         mov eax, 1
    #[rustfmt::skip]
    let code64 = [
        0x48, 0x8d, 0x1d, 0x22, 0x00, 0x00, 0x00,
        0x48, 0xc7, 0xc1, 0x33, 0x00, 0x00, 0x00,
        0x48, 0x89, 0xe2,
        0xb8, 0x2b, 0x00, 0x00, 0x00,
        0x50,
        0x52,
        0xb8, 0x47, 0x06, 0x00, 0x00,
        0x50,
        0x51,
        0x53,
        0xb8, 0xff, 0xff, 0xff, 0xff,
        0x48, 0xcf,
        0x0f, 0x0b,
        0xb8, 0x01, 0x00, 0x00, 0x00,
    ];
    let st = run64(&code64, |_| {});
    assert_eq!(st.gpr[RAX], 1);
    assert_eq!(st.gpr[RSP], MEM_BASE + 0x1800);
    // `store_flags` omits the fixed user-mode IF bit (0x200); `pushfq` includes it.
    assert_eq!(st.rflags, 0x447);

    // 2. i386 `Primary_CF.asm`: `iretd` pops [EIP, CS, EFLAGS] and restores ESP & flags.
    let _g = lock();
    let mut x = X86Runner::new();
    let target32 = (EIP32 + 0x1e) as u32;
    let tb = target32.to_le_bytes();
    // +00: bb <target32>     mov ebx, .end
    // +05: b8 47 06 00 00    mov eax, 0x647 (CF|PF|ZF|DF|IF)
    // +0a: 50                push eax (EFLAGS)
    // +0b: 6a 33             push 0x33 (CS)
    // +0d: 53                push ebx (EIP)
    // +0e: b8 ff ff ff ff    mov eax, -1
    // +13: cf                iretd
    // +14: b8 02 00 00 00    mov eax, 2 (unreachable)
    // +19: 0f 0b             ud2
    // +1b: 90 90 90          padding -> .end at +0x1e
    // +1e: b8 01 00 00 00    mov eax, 1
    #[rustfmt::skip]
    let code32 = [
        0xbb, tb[0], tb[1], tb[2], tb[3],
        0xb8, 0x47, 0x06, 0x00, 0x00,
        0x50,
        0x6a, 0x33,
        0x53,
        0xb8, 0xff, 0xff, 0xff, 0xff,
        0xcf,
        0xb8, 0x02, 0x00, 0x00, 0x00,
        0x0f, 0x0b,
        0x90, 0x90, 0x90,
        0xb8, 0x01, 0x00, 0x00, 0x00,
    ];
    let (stop, st) = x.run(&code32, |_| {});
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 1);
    assert_eq!(st.esp(), ESP32_0);
    assert_eq!(store_flags(&st), 0x447);

    // 3. i386 `iretd` I3 fault check: stack straddles end of mapped memory (only 8 of 12 bytes mapped).
    let (stop, st) = x.run(&[0xcf], |s| {
        s.set_esp(MEM32 + MEM32_LEN as u32 - 8);
        load_flags(s, 0x202);
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: EIP32,
        }
    );
    assert_eq!(st.esp(), MEM32 + MEM32_LEN as u32 - 8, "I3: ESP untouched");
    assert_eq!(store_flags(&st), 0x002, "I3: EFLAGS untouched");

    // 4. i386 `iretw` (`66 cf`): pops 6 bytes [IP, CS, FLAGS] and updates low 16 bits of EFLAGS.
    x.put16(ESP32_0 - 6, 0x1234); // IP
    x.put16(ESP32_0 - 4, 0x0023); // CS
    x.put16(ESP32_0 - 2, 0x0647); // FLAGS
    let (stop, st) = x.run_stop_at(&[0x66, 0xcf], 0x1234, |s| {
        s.set_esp(ESP32_0 - 6);
        load_flags(s, 0x20_0202); // ID bit set in upper 16 bits
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.rip, 0x1234);
    assert_eq!(st.esp(), ESP32_0);
    assert_eq!(store_flags(&st), 0x20_0447, "iretw keeps upper EFLAGS bits");
}

// =========================================================================
// 6. gap:i386-pusha16: 16-bit PUSHAW / POPAW in 32-bit mode
// =========================================================================

#[test]
fn gap_i386_pushaw_and_popaw() {
    let _g = lock();
    let mut x = X86Runner::new();

    // 1. 32Bit_ASM/Primary/Primary_60_2.asm: `db 0x66; pusha` pushes 8 × 16-bit regs.
    #[rustfmt::skip]
    let code_pusha = [
        0x66, 0x60,                         // pushaw (ESP -= 16)
        0x66, 0x8b, 0x04, 0x24,             // mov ax, [esp + 0]  (DI = 6)
        0x66, 0x8b, 0x4c, 0x24, 0x02,       // mov cx, [esp + 2]  (SI = 5)
        0x66, 0x8b, 0x54, 0x24, 0x04,       // mov dx, [esp + 4]  (BP = 4)
        0x66, 0x8b, 0x5c, 0x24, 0x08,       // mov bx, [esp + 8]  (BX = 3)
        0x66, 0x8b, 0x6c, 0x24, 0x0a,       // mov bp, [esp + 10] (DX = 2)
        0x66, 0x8b, 0x74, 0x24, 0x0c,       // mov si, [esp + 12] (CX = 1)
        0x66, 0x8b, 0x7c, 0x24, 0x0e,       // mov di, [esp + 14] (AX = 0)
        0x66, 0x8b, 0x64, 0x24, 0x06,       // mov sp, [esp + 6]  (old SP)
    ];
    let (stop, st) = x.run(&code_pusha, |s| {
        s.set_esp(ESP32_0);
        s.gpr[RAX] = 0;
        s.gpr[RCX] = 1;
        s.gpr[RDX] = 2;
        s.gpr[RBX] = 3;
        s.gpr[RBP] = 4;
        s.gpr[RSI] = 5;
        s.gpr[RDI] = 6;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 6);
    assert_eq!(st.gpr[RCX], 5);
    assert_eq!(st.gpr[RDX], 4);
    assert_eq!(st.gpr[RBX], 3);
    assert_eq!(st.gpr[RBP], 2);
    assert_eq!(st.gpr[RSI], 1);
    assert_eq!(st.gpr[RDI], 0);
    assert_eq!(st.esp(), ESP32_0);

    // 2. 32Bit_ASM/Primary/Primary_61_2.asm: `db 0x66; popa` preserves upper 16 bits!
    #[rustfmt::skip]
    let code_popa = [
        0x66, 0x6a, 0x06,       // push word 6 (AX)
        0x66, 0x6a, 0x05,       // push word 5 (CX)
        0x66, 0x6a, 0x04,       // push word 4 (DX)
        0x66, 0x6a, 0x03,       // push word 3 (BX)
        0x66, 0x68, 0x42, 0x41, // push word 0x4142 (SP - skipped!)
        0x66, 0x6a, 0x02,       // push word 2 (BP)
        0x66, 0x6a, 0x01,       // push word 1 (SI)
        0x66, 0x6a, 0x00,       // push word 0 (DI)
        0x66, 0x61,             // popaw
    ];
    let (stop, st) = x.run(&code_popa, |s| {
        s.set_esp(ESP32_0);
        s.gpr[RAX] = 0x00ff_0000;
        s.gpr[RCX] = 0xff;
        s.gpr[RDX] = 0xff;
        s.gpr[RBX] = 0xff;
        s.gpr[RBP] = 0xff;
        s.gpr[RSI] = 0xff;
        s.gpr[RDI] = 0xff;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 0x00ff_0006);
    assert_eq!(st.gpr[RCX], 5);
    assert_eq!(st.gpr[RDX], 4);
    assert_eq!(st.gpr[RBX], 3);
    assert_eq!(st.gpr[RBP], 2);
    assert_eq!(st.gpr[RSI], 1);
    assert_eq!(st.gpr[RDI], 0);
    assert_eq!(st.esp(), ESP32_0);
}

// =========================================================================
// 7. gap:i386-arpl: legacy 32-bit ARPL (register & memory, ZF-only)
// =========================================================================

#[test]
fn gap_i386_arpl_all_rpl_pairs_flags_and_memory() {
    let _g = lock();
    let mut x = X86Runner::new();

    // 1. All 16 (dst.RPL, src.RPL) pairs (`32Bit_ASM/arpl.asm`):
    //    Check exact ZF bitmask (0x119c) and that ONLY ZF changes (CF/PF/AF/SF/OF intact).
    let mut zf_mask = 0u32;
    for i in 0..4u32 {
        for j in 0..4u32 {
            // sub edi, 1 (sets CF|PF|AF|SF, clears ZF|OF -> 0x297 via pushfd); arpl ax, bx; pushfd; pop esi
            #[rustfmt::skip]
            let code = [
                0x83, 0xef, 0x01, // sub edi, 1
                0x63, 0xd8,       // arpl ax, bx (Arpl_r32m16_r32)
                0x9c,             // pushfd
                0x5e,             // pop esi
            ];
            let (stop, st) = x.run(&code, |s| {
                s.gpr[RDI] = 0;
                s.gpr[RAX] = u64::from(0xffff_0000 + j);
                s.gpr[RBX] = u64::from(0xffff_0000 + i);
            });
            assert_eq!(stop, Stop::Done);
            let want_zf = j < i;
            let want_eax = if want_zf {
                0xffff_0000 + i
            } else {
                0xffff_0000 + j
            };
            assert_eq!(st.gpr[RAX], u64::from(want_eax), "i={i} j={j}");
            assert_eq!(st.gpr[RBX], u64::from(0xffff_0000 + i), "i={i} j={j}");
            let want_pushfd: u32 = if want_zf { 0x297 | 0x40 } else { 0x297 };
            assert_eq!(
                st.gpr[RSI],
                u64::from(want_pushfd),
                "ARPL must only modify ZF (i={i} j={j})"
            );
            zf_mask |= u32::from(want_zf);
            zf_mask <<= 1;
        }
    }
    assert_eq!(zf_mask, 0x119c);

    // 2. `32Bit_ASM/arpl_2.asm`: preserves upper 16 bits & bits [15:2].
    #[rustfmt::skip]
    let code_2 = [
        0x63, 0xd8,       // arpl ax, bx (0x01FC < 0x0201 -> 0x01FD)
        0x63, 0xf3,       // arpl bx, si (1 == 1 -> unchanged)
        0x63, 0xf1,       // arpl cx, si (2 > 1 -> unchanged)
    ];
    let (stop, st) = x.run(&code_2, |s| {
        s.gpr[RAX] = 0xffff_01fc;
        s.gpr[RBX] = 0xffff_0201;
        s.gpr[RCX] = 0xffff_03fe;
        s.gpr[RDX] = 0xffff_04ff;
        s.gpr[RSI] = 0xffff_0501;
        s.gpr[RDI] = 0xffff_06fc;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 0xffff_01fd);
    assert_eq!(st.gpr[RBX], 0xffff_0201);
    assert_eq!(st.gpr[RCX], 0xffff_03fe);
    assert_eq!(st.gpr[RDX], 0xffff_04ff);
    assert_eq!(st.gpr[RSI], 0xffff_0501);
    assert_eq!(st.gpr[RDI], 0xffff_06fc);

    // 3. Memory destination `arpl [ebp], bx` + 16-bit prefix `66 63 d8` (`Arpl_rm16_r16`).
    let slot = MEM32 + 0x300;
    x.put32(slot, 0xaabb_1230); // low word = 0x1230 (RPL 0), high word = 0xaabb
    let (stop, st) = x.run(&[0x63, 0x5d, 0x00], |s| {
        s.gpr[RBP] = u64::from(slot);
        s.gpr[RBX] = 0x0003;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(x.get32(slot), 0xaabb_1233, "arpl m16 writes only 2 bytes");
    assert_ne!(store_flags(&st) & 0x40, 0, "ZF=1 when dst.RPL < src.RPL");
}

// =========================================================================
// 8. gap:i386-loop16: 16-bit CX LOOP/LOOPE/LOOPNE (67h) in 32-bit mode
// =========================================================================

#[test]
fn gap_i386_loop16_cx_address_size_override() {
    let _g = lock();
    let mut x = X86Runner::new();

    // 1. `32Bit_ASM/FEX_bugs/LoopAddressSizeCheck.asm`:
    //    `a16 loop` uses CX (runs 1 iter when ECX=0x0001_0001, keeping ECX=0x0001_0000);
    //    `a32 loop` uses ECX (runs 0x10001 iters).
    #[rustfmt::skip]
    let code = [
        0x40,                   // .test: inc eax
        0x67, 0xe2, 0xfc,       // a16 loop .test (-4: 1 + 3 = 4)
        0x89, 0xca,             // mov edx, ecx (capture ECX after a16 loop: 0x0001_0000!)
        0xb9, 0x01, 0x00, 0x01, 0x00, // mov ecx, 0x0001_0001
        0x43,                   // .test2: inc ebx
        0xe2, 0xfd,             // a32 loop .test2 (-3: 1 + 2 = 3)
    ];
    let (stop, st) = x.run(&code, |s| {
        s.gpr[RAX] = 0;
        s.gpr[RBX] = 0;
        s.gpr[RCX] = 0x0001_0001;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 1);
    assert_eq!(st.gpr[RDX], 0x0001_0000, "a16 loop preserves ECX[31:16]");
    assert_eq!(st.gpr[RBX], 0x0001_0001);
    assert_eq!(st.gpr[RCX], 0);

    // 2. `a16 loope` (`67 e1`) and `a16 loopne` (`67 e0`) with upper 16 bits set in ECX.
    //    `cmp eax, 3` -> ZF=0 for eax=1,2, ZF=1 for eax=3 -> loopne runs 3 times!
    #[rustfmt::skip]
    let code_loopne = [
        0x40,             // .l: inc eax
        0x83, 0xf8, 0x03, // cmp eax, 3
        0x67, 0xe0, 0xf9, // a16 loopne .l (-7)
    ];
    let (stop, st) = x.run(&code_loopne, |s| {
        s.gpr[RAX] = 0;
        s.gpr[RCX] = 0xabcd_000a;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 3);
    assert_eq!(st.gpr[RCX], 0xabcd_0007, "a16 loopne decrements CX only");

    // `a16 loope`: runs while ZF=1 and CX!=0; stops when CX wraps 2->1->0 (2 iters).
    #[rustfmt::skip]
    let code_loope = [
        0x40,             // .l: inc eax (does not touch ZF? No, inc touches ZF=0!)
        0x39, 0xd2,       // cmp edx, edx (sets ZF=1)
        0x67, 0xe1, 0xfa, // a16 loope .l (-6)
    ];
    let (stop, st) = x.run(&code_loope, |s| {
        s.gpr[RAX] = 0;
        s.gpr[RCX] = 0x5678_0002;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 2);
    assert_eq!(st.gpr[RCX], 0x5678_0000, "a16 loope decrements CX only");
}

// =========================================================================
// 9. CLWB, SERIALIZE, RDPID, CLZERO, and FSGSBASE
// =========================================================================

#[test]
fn clwb_serialize_rdpid_and_clzero_match_architectural_semantics() {
    // 1. CLWB [rdx], SERIALIZE, RDPID ebx (64-bit mode):
    //    CLWB touches valid memory without fault, SERIALIZE preserves regs/flags,
    //    RDPID writes IA32_TSC_AUX = 0 (zero-extending EBX -> RBX = 0).
    #[rustfmt::skip]
    let code = [
        0x66, 0x0f, 0xae, 0x32, // clwb [rdx]
        0x0f, 0x01, 0xe8,       // serialize
        0xf3, 0x0f, 0xc7, 0xfb, // rdpid rbx
        0xf3, 0x0f, 0xc7, 0xf9, // rdpid rcx
    ];
    let st = run64(&code, |c| {
        c.gpr[RDX] = MEM_BASE + 0x100;
        c.gpr[RBX] = 0x4142_4344_4546_4748;
        c.gpr[RCX] = 0xdead_beef_cafe_babe;
        c.rflags = 0x202 | 0x41; // CF | ZF
    });
    assert_eq!(st.gpr[RBX], 0);
    assert_eq!(st.gpr[RCX], 0);
    assert_eq!(
        st.rflags & 0x8d5,
        0x41,
        "flags preserved across CLWB/SERIALIZE/RDPID"
    );

    // 2. CLZERO (64-bit): mid-cacheline pointer zeroes only the 64-byte aligned line.
    let (stop, st, mem) = run64_stop_at(&[0x0f, 0x01, 0xfc], CODE_BASE + 3, |s, m| {
        m[0x100..0x1c0].fill(0x5a);
        // Point inside middle of cache line [0x140..0x180).
        s.gpr[RAX] = MEM_BASE + 0x168;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], MEM_BASE + 0x168, "CLZERO preserves RAX");
    assert!(
        mem[0x100..0x140].iter().all(|&b| b == 0x5a),
        "line 0 untouched"
    );
    assert!(
        mem[0x140..0x180].iter().all(|&b| b == 0x00),
        "line 1 zeroed"
    );
    assert!(
        mem[0x180..0x1c0].iter().all(|&b| b == 0x5a),
        "line 2 untouched"
    );

    // 3. `a32 clzero` (`67 0F 01 FC`, 64-bit mode): truncates address to 32-bit EAX,
    //    ignoring non-zero upper 32 bits of RAX (faults at low32 `0x1000`, never
    //    at `0xdead_beef_0000_1000`), and `fs:[eax]` (`64 67 0F 01 FC`) adds FS base
    //    to zero-extended EAX cleanly.
    let (stop, st, _) = run64_stop_at(&[0x67, 0x0f, 0x01, 0xfc], CODE_BASE + 4, |s, _| {
        s.gpr[RAX] = 0xdead_beef_0000_1000;
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE,
        },
        "a32 clzero must truncate RAX to unmapped 32-bit EAX"
    );
    assert_eq!(
        st.rt[armor_runtime::rt::W_FAULT_ADDR],
        0x1000,
        "a32 clzero fault address must ignore upper 32 bits of RAX"
    );

    let (stop, st, mem) = run64_stop_at(&[0x64, 0x67, 0x0f, 0x01, 0xfc], CODE_BASE + 5, |s, m| {
        m[0x100..0x1c0].fill(0x5a);
        s.seg_base[0] = MEM_BASE + 0x100;
        s.gpr[RAX] = 0xdead_beef_0000_0068; // EAX=0x68 -> fs+0x68 -> line [0x140..0x180)
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 0xdead_beef_0000_0068);
    assert!(mem[0x100..0x140].iter().all(|&b| b == 0x5a));
    assert!(mem[0x140..0x180].iter().all(|&b| b == 0x00));
    assert!(mem[0x180..0x1c0].iter().all(|&b| b == 0x5a));

    // 4. CLZERO (32-bit mode): mid-cacheline EAX zeroes only the 64-byte aligned line.
    let _g = lock();
    let mut x = X86Runner::new();
    for off in (0x100u32..0x1c0).step_by(4) {
        x.put32(MEM32 + off, 0x5a5a_5a5a);
    }
    let (stop, st) = x.run(&[0x0f, 0x01, 0xfc], |s| {
        s.gpr[RAX] = u64::from(MEM32 + 0x16c);
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], u64::from(MEM32 + 0x16c));
    for off in (0x100u32..0x140).step_by(4) {
        assert_eq!(x.get32(MEM32 + off), 0x5a5a_5a5a);
    }
    for off in (0x140u32..0x180).step_by(4) {
        assert_eq!(x.get32(MEM32 + off), 0);
    }
    for off in (0x180u32..0x1c0).step_by(4) {
        assert_eq!(x.get32(MEM32 + off), 0x5a5a_5a5a);
    }

    // 5. `a16 clzero` (`67 0F 01 FC`, 32-bit mode): uses 16-bit AX only, ignoring
    //    upper 16 bits of EAX (`fs:[ax]`).
    for off in (0x100u32..0x1c0).step_by(4) {
        x.put32(MEM32 + off, 0x5a5a_5a5a);
    }
    let (stop, st) = x.run(&[0x64, 0x67, 0x0f, 0x01, 0xfc], |s| {
        s.seg_base[0] = u64::from(MEM32 + 0x100);
        s.gpr[RAX] = 0xdead_006c; // AX=0x6c -> fs+0x6c -> line [0x140..0x180)
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(st.gpr[RAX], 0xdead_006c);
    for off in (0x100u32..0x140).step_by(4) {
        assert_eq!(x.get32(MEM32 + off), 0x5a5a_5a5a);
    }
    for off in (0x140u32..0x180).step_by(4) {
        assert_eq!(x.get32(MEM32 + off), 0);
    }
    for off in (0x180u32..0x1c0).step_by(4) {
        assert_eq!(x.get32(MEM32 + off), 0x5a5a_5a5a);
    }
}

#[test]
fn fsgsbase_reads_writes_and_validates_canonical_addresses() {
    // 1. WRFSBASE/RDFSBASE + WRGSBASE/RDGSBASE (64-bit & 32-bit zero-extend)
    //    and immediate `[fs:0]` / `[gs:8]` memory loads see updated bases.
    #[rustfmt::skip]
    let code = [
        0xf3, 0x48, 0x0f, 0xae, 0xd0,             // wrfsbase rax
        0xf3, 0x48, 0x0f, 0xae, 0xd9,             // wrgsbase rcx
        0x64, 0x4c, 0x8b, 0x04, 0x25, 0, 0, 0, 0, // mov r8, [fs:0]
        0x65, 0x4c, 0x8b, 0x0c, 0x25, 8, 0, 0, 0, // mov r9, [gs:8]
        0xf3, 0x0f, 0xae, 0xc2,                   // rdfsbase edx (32-bit zext)
        0xf3, 0x48, 0x0f, 0xae, 0xc3,             // rdfsbase rbx (64-bit)
        0xf3, 0x0f, 0xae, 0xd7,                   // wrfsbase edi (32-bit zext)
        0xf3, 0x48, 0x0f, 0xae, 0xc6,             // rdfsbase rsi (64-bit)
    ];
    let (stop, st, _) = run64_stop_at(&code, CODE_BASE + code.len() as u64, |s, m| {
        m[0x200..0x208].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        m[0x248..0x250].copy_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes());
        s.gpr[RAX] = MEM_BASE + 0x200;
        s.gpr[RCX] = MEM_BASE + 0x240;
        s.gpr[RDX] = u64::MAX;
        s.gpr[RBX] = u64::MAX;
        s.gpr[RDI] = 0xffff_ffff_1234_5678;
        s.gpr[RSI] = u64::MAX;
    });
    assert_eq!(stop, Stop::Done);
    assert_eq!(
        st.gpr[8], 0x1122_3344_5566_7788,
        "[fs:0] saw updated FS base"
    );
    assert_eq!(
        st.gpr[9], 0x8877_6655_4433_2211,
        "[gs:8] saw updated GS base"
    );
    assert_eq!(st.gpr[RDX], (MEM_BASE + 0x200) & 0xffff_ffff);
    assert_eq!(st.gpr[RBX], MEM_BASE + 0x200);
    assert_eq!(st.gpr[RSI], 0x1234_5678, "32-bit wrfsbase zero-extends");
    assert_eq!(st.seg_base[0], 0x1234_5678);
    assert_eq!(st.seg_base[1], MEM_BASE + 0x240);

    // 2. Non-canonical 64-bit WRFSBASE raises #GP(0) (`Reason::Protection`) without mutating seg_base.
    let (stop, st, _) = run64_stop_at(&[0xf3, 0x48, 0x0f, 0xae, 0xd0], CODE_BASE + 5, |s, _| {
        s.seg_base[0] = 0x0000_1234_0000_0000;
        s.gpr[RAX] = 0x0001_0000_0000_0000; // non-canonical (bit 48 != bit 47)
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Protection,
            rip: CODE_BASE,
        }
    );
    assert_eq!(st.seg_base[0], 0x0000_1234_0000_0000);

    // 3. FSGSBASE is invalid (#UD) in 32-bit mode.
    let _g = lock();
    let mut x = X86Runner::new();
    let (stop, _) = x.run(&[0xf3, 0x0f, 0xae, 0xc0], |_| {});
    assert!(
        matches!(
            stop,
            Stop::Fault {
                reason: Reason::InvalidOpcode,
                ..
            }
        ),
        "rdfsbase must raise #UD in 32-bit mode, got {stop:?}"
    );
}

#[test]
fn counted_chunk_countdown_preserves_exact_exit_flags_across_chunks() {
    // Verify all 6 RFLAGS bits (CF=0x1, PF=0x4, AF=0x10, ZF=0x40, SF=0x80, OF=0x800)
    // for countdown `CountedChunk` loops whose `ret` exit keeps flags live,
    // across both single-chunk (`n <= 512`) and multi-chunk (`n > 512`) trips.
    let run_loop = |code: &[u8], rcx: u64, rax: u64, rflags: u64| -> (u64, u64, u64) {
        let _g = lock();
        let mem = Mapping::new(MEM_BASE, 0x2000).unwrap();
        let cache = Cache::new(
            MacHost::new(),
            Config {
                arena_size: 2 << 20,
                arenas: 2,
                l2_log2: 10,
                max_threads: 4,
                opts: Options {
                    in_region_loops: true,
                    checked_loop: true,
                    fuel_poll: false,
                    policy: armor_core::policy::Policy::Proven,
                    ..Options::default()
                },
                smc: false,
                check_fuel: false,
                ..Config::default()
            },
        )
        .unwrap();
        fault::install().unwrap();
        let mut t = cache.attach().unwrap();
        let stop_pc = CODE_BASE + 0x400;
        // SAFETY: `mem` owns `[MEM_BASE, MEM_BASE + 0x2000)`.
        unsafe {
            ((MEM_BASE + 0x1800) as *mut u64).write(stop_pc);
        }
        t.state.gpr[RSP] = MEM_BASE + 0x1800;
        t.state.gpr[RAX] = rax;
        t.state.gpr[RCX] = rcx;
        t.state.rip = CODE_BASE;
        t.state.fuel = FUEL;
        t.state.mxcsr = 0x1f80;
        load_flags(&mut t.state, rflags);
        let (jit_lo, jit_hi) = cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: cache.glue().trap,
            index: cache.index(),
            mem_lo: mem.base,
            mem_hi: mem.base + mem.len as u64,
            smc: &cache,
        });
        let fetch = slice_fetch(CODE_BASE, code);
        assert_eq!(cache.run(&mut t, &fetch, Some(stop_pc)), Stop::Done);
        drop(_armed);
        let out = (
            t.state.gpr[RAX],
            t.state.gpr[RCX],
            store_flags(&t.state) & 0x8d5,
        );
        cache.detach(t);
        out
    };

    const CF: u64 = 0x001;
    const PF: u64 = 0x004;
    const AF: u64 = 0x010;
    const ZF: u64 = 0x040;

    // 1. Split countdown (`dec ecx` preserves CF=0 from `test cl, 1`; ZF=1, PF=1, AF=0, SF=0, OF=0).
    let split: &[u8] = &[
        0x48, 0x01, 0xc8, 0xf6, 0xc1, 0x01, 0x74, 0x04, 0x48, 0x83, 0xc0, 0x00, 0xff, 0xc9, 0x75,
        0xf0, 0xc3,
    ];
    for n in [1u64, 512, 513, 1200] {
        let (rax, rcx, fl) = run_loop(split, n, 0, 0x202 | CF | AF);
        assert_eq!(rax, n * (n + 1) / 2, "split sum n={n}");
        assert_eq!(rcx, 0);
        assert_eq!(fl, ZF | PF, "split exit flags n={n}: got {fl:#x}");
    }

    // 2. `sub rcx, 16; jne; ret`: 16 - 16 = 0 => CF=0, PF=1, AF=0, ZF=1, SF=0, OF=0.
    let sub16: &[u8] = &[0x48, 0x83, 0xe9, 0x10, 0x75, 0xfa, 0xc3];
    for n in [16u64, 16 * 512, 16 * 600] {
        let (_, rcx, fl) = run_loop(sub16, n, 0, 0x202 | CF | AF);
        assert_eq!(rcx, 0);
        assert_eq!(fl, ZF | PF, "sub16 exit flags n={n}: got {fl:#x}");
    }

    // 3. `add ecx, -1; jne; ret`: 1 + (-1) = 0 => CF=1, PF=1, AF=1, ZF=1, SF=0, OF=0.
    let add_m1: &[u8] = &[0x83, 0xc1, 0xff, 0x75, 0xfb, 0xc3];
    for n in [1u64, 512, 600] {
        let (_, rcx, fl) = run_loop(add_m1, n, 0, 0x202);
        assert_eq!(rcx, 0);
        assert_eq!(
            fl,
            CF | PF | AF | ZF,
            "add -1 exit flags n={n}: got {fl:#x}"
        );
    }

    // 4. `add ecx, -16; jne; ret`: 16 + (-16) = 0 => CF=1, PF=1, AF=0, ZF=1, SF=0, OF=0.
    let add_m16: &[u8] = &[0x83, 0xc1, 0xf0, 0x75, 0xfb, 0xc3];
    for n in [16u64, 16 * 512, 16 * 600] {
        let (_, rcx, fl) = run_loop(add_m16, n, 0, 0x202 | AF);
        assert_eq!(rcx, 0);
        assert_eq!(fl, CF | PF | ZF, "add -16 exit flags n={n}: got {fl:#x}");
    }

    // 5. `add rax, rcx; dec ecx; jnz; ret` with nonzero upper RCX on iter 0 (`0x1_0000_0001`):
    //    `add rax, rcx` adds full 64-bit `0x1_0000_0001` and sets CF=1 when `rax` wraps!
    let loop1: &[u8] = &[0x48, 0x01, 0xc8, 0xff, 0xc9, 0x75, 0xf9, 0xc3];
    let (rax, rcx, fl) = run_loop(loop1, 0x0000_0001_0000_0001, 0xffff_ffff_0000_0000, 0x202);
    assert_eq!(rax, 1);
    assert_eq!(rcx, 0);
    assert_eq!(fl, CF | PF | ZF, "loop1 iter-0 carry must be preserved");

    // 6. `add rax, 1; dec ecx; jnz; ret`: CF comes from `add rax, 1` while SF/ZF/PF/AF/OF
    //    come from `dec ecx` (`0` at exit). Computing CF via `rmif_patch` clobbers NZCV
    //    before `ensure_nzcv(fl_src)` — must preserve exact ZF=1, SF=0, OF=0, PF=1, AF=0
    //    AND exact CF (both 0 and 1)!
    let add1_dec: &[u8] = &[0x48, 0x83, 0xc0, 0x01, 0xff, 0xc9, 0x75, 0xf8, 0xc3];
    for (n, rax0, want_cf) in [
        (1u64, 0u64, 0u64),
        (513, 0, 0),
        (1, u64::MAX, CF),
        (2, u64::MAX - 1, CF),
        (513, u64::MAX - 512, CF),
        (513, u64::MAX - 511, 0),
    ] {
        let (rax, rcx, fl) = run_loop(add1_dec, n, rax0, 0x202 | AF);
        assert_eq!(rax, rax0.wrapping_add(n), "add1_dec sum n={n}");
        assert_eq!(rcx, 0);
        assert_eq!(
            fl,
            want_cf | PF | ZF,
            "add1_dec exit flags n={n} rax0={rax0:#x}: got {fl:#x}"
        );
    }

    // 7. Two-step countdown latches where ADD's own operand differs from net IV step:
    //    - `sub ecx, 17; add ecx, 16; jnz; ret`: net step = -1, ADD b = 16 => CF=1, AF=0!
    //    - `dec ecx; add ecx, 0; jnz; ret`:      net step = -1, ADD b = 0  => CF=0, AF=0!
    //    - `sub ecx, 15; add ecx, 14; jnz; ret`: net step = -1, ADD b = 14 => CF=1, AF=1!
    let sub17_add16: &[u8] = &[0x83, 0xe9, 0x11, 0x83, 0xc1, 0x10, 0x75, 0xf8, 0xc3];
    let dec_add0: &[u8] = &[0xff, 0xc9, 0x83, 0xc1, 0x00, 0x75, 0xf9, 0xc3];
    let sub15_add14: &[u8] = &[0x83, 0xe9, 0x0f, 0x83, 0xc1, 0x0e, 0x75, 0xf8, 0xc3];
    for n in [1u64, 513] {
        let (_, rcx, fl) = run_loop(sub17_add16, n, 0, 0x202 | AF);
        assert_eq!(rcx, 0);
        assert_eq!(fl, CF | PF | ZF, "sub17_add16 n={n}: got {fl:#x}");

        let (_, rcx, fl) = run_loop(dec_add0, n, 0, 0x202 | CF | AF);
        assert_eq!(rcx, 0);
        assert_eq!(fl, PF | ZF, "dec_add0 n={n}: got {fl:#x}");

        let (_, rcx, fl) = run_loop(sub15_add14, n, 0, 0x202);
        assert_eq!(rcx, 0);
        assert_eq!(fl, CF | PF | AF | ZF, "sub15_add14 n={n}: got {fl:#x}");
    }
}
