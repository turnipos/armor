//! Litmus on Armor. Each thread's x86 code is translated by Armor and runs on
//! its own OS thread, natively on a weakly ordered arm64 core, litmus7-style:
//! a per-chunk atomic spin start, then `chunk` unrolled iterations over fresh
//! locations (location `l` of iteration `i` at `locs + (l * stride + i) * SLOT`).
//!
//! The negative control ([`Policy::UnsoundPlain`]) must show forbidden
//! outcomes; otherwise the harness can't race enough to mean anything.

use crate::{Histogram, Op, Runner, Test};
use armor_core::Mode;
use armor_core::policy::{AddrRange, Policy};
use armor_core::state::CpuState;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop, slice_fetch};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// Apple Silicon P-cluster vs E-cluster QoS hints (macOS `<sys/qos.h>`).
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
const QOS_CLASS_BACKGROUND: u32 = 0x09;

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

/// Guest address thread `k`'s code is translated at (never executed there).
const CODE_BASE: u64 = 0x1000_0000;
const CODE_STRIDE: u64 = 0x10_0000;
/// Bytes per location slot (vector ops move 16; 128 separates Apple Silicon
/// cache lines so consecutive iterations don't false-share).
const SLOT: u32 = 128;

/// Sense-reversing atomic spin barrier for tight per-chunk starts without
/// OS futex jitter. Returns `false` if another thread aborted.
struct SpinBarrier {
    total: usize,
    arrived: AtomicUsize,
    sense: AtomicUsize,
    aborted: AtomicBool,
}

impl SpinBarrier {
    fn new(total: usize) -> Self {
        SpinBarrier {
            total,
            arrived: AtomicUsize::new(0),
            sense: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
        }
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    /// Wait for all threads. Returns `Some(is_last)` on success (`is_last` is
    /// true for the thread that released the barrier), or `None` if aborted.
    fn wait(&self, local: &mut usize) -> Option<bool> {
        let next = *local + 1;
        let is_last = if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
            self.arrived.store(0, Ordering::Relaxed);
            self.sense.store(next, Ordering::Release);
            true
        } else {
            let mut spins = 0u32;
            while self.sense.load(Ordering::Acquire) != next {
                if self.aborted.load(Ordering::Acquire) {
                    return None;
                }
                if spins < 256 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            false
        };
        *local = next;
        (!self.aborted.load(Ordering::Acquire)).then_some(is_last)
    }
}

/// i386 registers holding [`Op::LoadKeep`] values 0..4: `eax`, `ebx`, `edx`,
/// `ebp` (`ecx` counts, `esi`/`edi` point; don't mix with [`Op::Load`], which
/// uses `eax`). x64 uses `r8`..`r11`.
const KEPT_X86: [u8; 4] = [0, 3, 2, 5];

/// Registers [`Op::LoadKeep`], [`Op::Copy`] and [`Op::Const`] write, ascending:
/// each goes to its output slot after the thread's last op.
fn kept_regs(ops: &[Op]) -> Vec<u8> {
    let mut r: Vec<u8> = ops
        .iter()
        .filter(|op| matches!(op, Op::LoadKeep { .. } | Op::Copy { .. } | Op::Const { .. }))
        .filter_map(Op::reg)
        .collect();
    r.sort_unstable();
    r.dedup();
    assert!(r.iter().all(|&k| k < 4), "kept registers 0..4");
    r
}

/// x86 for one thread: `rcx` iterations; rdi = locations, rsi = registers
/// (`nregs` per iteration). `stride` is the allocated slots per location.
pub fn encode_unrolled(ops: &[Op], stride: u32, nregs: u32) -> Vec<u8> {
    encode_unrolled_listed(ops, stride, nregs).0
}

/// [`encode_unrolled`], also returning the offsets of the instructions
/// `/volatileMetadata` lists ([`Op::VolStore`], [`Op::VolLoad`]).
pub fn encode_unrolled_listed(ops: &[Op], stride: u32, nregs: u32) -> (Vec<u8>, Vec<u32>) {
    let mut c = Vec::new();
    let mut listed = Vec::new();
    let disp = |loc: u8| (loc as u32 * stride * SLOT).to_le_bytes();
    let out = |c: &mut Vec<u8>, reg: u8| {
        c.extend_from_slice(&[0x48, 0x89, 0x86]); // mov [rsi+disp32], rax
        c.extend_from_slice(&(reg as u32 * 8).to_le_bytes());
    };
    for op in ops {
        if matches!(op, Op::VolStore { .. } | Op::VolLoad { .. }) {
            listed.push(c.len() as u32);
        }
        match *op {
            Op::Store { loc, val } | Op::VolStore { loc, val } => {
                c.extend_from_slice(&[0x48, 0xc7, 0x87]); // mov qword [rdi+disp32], imm32
                c.extend_from_slice(&disp(loc));
                c.extend_from_slice(&val.to_le_bytes());
            }
            Op::Load { loc, reg } | Op::VolLoad { loc, reg } => {
                c.extend_from_slice(&[0x48, 0x8b, 0x87]); // mov rax, [rdi+disp32]
                c.extend_from_slice(&disp(loc));
                out(&mut c, reg);
            }
            Op::Fence => c.extend_from_slice(&[0x0f, 0xae, 0xf0]),
            Op::VStore { loc, val } => {
                c.push(0xb8); // mov eax, imm32
                c.extend_from_slice(&val.to_le_bytes());
                c.extend_from_slice(&[0x66, 0x48, 0x0f, 0x6e, 0xc0]); // movq xmm0, rax
                c.extend_from_slice(&[0xf3, 0x0f, 0x7f, 0x87]); // movdqu [rdi+disp32], xmm0
                c.extend_from_slice(&disp(loc));
            }
            Op::VLoad { loc, reg } => {
                c.extend_from_slice(&[0xf3, 0x0f, 0x6f, 0x87]); // movdqu xmm0, [rdi+disp32]
                c.extend_from_slice(&disp(loc));
                c.extend_from_slice(&[0x66, 0x48, 0x0f, 0x7e, 0xc0]); // movq rax, xmm0
                out(&mut c, reg);
            }
            Op::LockAdd { loc } => {
                c.extend_from_slice(&[0xf0, 0x48, 0x83, 0x87]); // lock add qword [rdi+disp32], 0
                c.extend_from_slice(&disp(loc));
                c.push(0);
            }
            Op::LoadKeep { loc, reg } => {
                c.extend_from_slice(&[0x4c, 0x8b, 0x87 | reg << 3]); // mov r8+reg, [rdi+disp32]
                c.extend_from_slice(&disp(loc));
            }
            Op::Copy { from, to } => {
                c.extend_from_slice(&[0x4d, 0x89, 0xc0 | from << 3 | to]); // mov r8+to, r8+from
            }
            Op::Const { reg, val } => {
                c.extend_from_slice(&[0x41, 0xb8 + reg]); // mov r8d+reg, imm32
                c.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    for reg in kept_regs(ops) {
        c.extend_from_slice(&[0x4c, 0x89, 0x86 | reg << 3]); // mov [rsi+disp32], r8+reg
        c.extend_from_slice(&(reg as u32 * 8).to_le_bytes());
    }
    c.extend_from_slice(&[0x48, 0x81, 0xc7]); // add rdi, imm32
    c.extend_from_slice(&SLOT.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x81, 0xc6]); // add rsi, nregs*8
    c.extend_from_slice(&(nregs * 8).to_le_bytes());
    c.extend_from_slice(&[0xff, 0xc9]); // dec ecx
    let back = -(c.len() as i32 + 6);
    c.extend_from_slice(&[0x0f, 0x85]); // jnz top
    c.extend_from_slice(&back.to_le_bytes());
    (c, listed)
}

/// 32-bit i386 (`Mode::X86`) twin of [`encode_unrolled`]: `ecx` iterations,
/// `edi` = locations, `esi` = registers (`nregs` per iteration, 8 bytes each;
/// only the low dword is written, the output buffer is zeroed up front so the
/// `u64` rows match). No REX prefixes; every address is a 32-bit guest offset.
pub fn encode_unrolled_x86(ops: &[Op], stride: u32, nregs: u32) -> Vec<u8> {
    let mut c = Vec::new();
    let disp = |loc: u8| (loc as u32 * stride * SLOT).to_le_bytes();
    let out = |c: &mut Vec<u8>, reg: u8| {
        c.extend_from_slice(&[0x89, 0x86]); // mov [esi+disp32], eax
        c.extend_from_slice(&(reg as u32 * 8).to_le_bytes());
    };
    for op in ops {
        match *op {
            Op::Store { loc, val } | Op::VolStore { loc, val } => {
                c.extend_from_slice(&[0xc7, 0x87]); // mov dword [edi+disp32], imm32
                c.extend_from_slice(&disp(loc));
                c.extend_from_slice(&val.to_le_bytes());
            }
            Op::Load { loc, reg } | Op::VolLoad { loc, reg } => {
                c.extend_from_slice(&[0x8b, 0x87]); // mov eax, [edi+disp32]
                c.extend_from_slice(&disp(loc));
                out(&mut c, reg);
            }
            Op::Fence => c.extend_from_slice(&[0x0f, 0xae, 0xf0]),
            Op::VStore { loc, val } => {
                c.push(0xb8); // mov eax, imm32
                c.extend_from_slice(&val.to_le_bytes());
                c.extend_from_slice(&[0x66, 0x0f, 0x6e, 0xc0]); // movd xmm0, eax
                c.extend_from_slice(&[0xf3, 0x0f, 0x7f, 0x87]); // movdqu [edi+disp32], xmm0
                c.extend_from_slice(&disp(loc));
            }
            Op::VLoad { loc, reg } => {
                c.extend_from_slice(&[0xf3, 0x0f, 0x6f, 0x87]); // movdqu xmm0, [edi+disp32]
                c.extend_from_slice(&disp(loc));
                c.extend_from_slice(&[0x66, 0x0f, 0x7e, 0xc0]); // movd eax, xmm0
                out(&mut c, reg);
            }
            Op::LockAdd { loc } => {
                c.extend_from_slice(&[0xf0, 0x83, 0x87]); // lock add dword [edi+disp32], 0
                c.extend_from_slice(&disp(loc));
                c.push(0);
            }
            Op::LoadKeep { loc, reg } => {
                c.extend_from_slice(&[0x8b, 0x87 | KEPT_X86[reg as usize] << 3]); // mov r32, [edi+disp32]
                c.extend_from_slice(&disp(loc));
            }
            Op::Copy { from, to } => {
                let (f, t) = (KEPT_X86[from as usize], KEPT_X86[to as usize]);
                c.extend_from_slice(&[0x89, 0xc0 | f << 3 | t]); // mov r32, r32
            }
            Op::Const { reg, val } => {
                c.push(0xb8 + KEPT_X86[reg as usize]); // mov r32, imm32
                c.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    for reg in kept_regs(ops) {
        c.extend_from_slice(&[0x89, 0x86 | KEPT_X86[reg as usize] << 3]); // mov [esi+disp32], r32
        c.extend_from_slice(&(reg as u32 * 8).to_le_bytes());
    }
    c.extend_from_slice(&[0x81, 0xc7]); // add edi, imm32
    c.extend_from_slice(&SLOT.to_le_bytes());
    c.extend_from_slice(&[0x81, 0xc6]); // add esi, nregs*8
    c.extend_from_slice(&(nregs * 8).to_le_bytes());
    c.extend_from_slice(&[0xff, 0xc9]); // dec ecx
    let back = -(c.len() as i32 + 6);
    c.extend_from_slice(&[0x0f, 0x85]); // jnz top
    c.extend_from_slice(&back.to_le_bytes());
    c
}

/// The loop of [`encode_unrolled`] as a Win64 function whose locations live
/// in its own stack frame: `sub rsp, d + 64; lea rdi, [rsp + 64]` (so
/// `rdi = entry_rsp - d`), the loop, `add rsp, d + 64; ret`. The harness
/// enters with `rsp = locations + d`, so every thread's frame *is* the shared
/// location buffer (`rdi` is cleared before `ret`). With `escape` the function first publishes `&frame`
/// (`mov [r8], rdi`), which must stop `armor-pdata` from proving anything;
/// without it the analysis (by its model: frames never overlap without an
/// escape) proves the frame private while the harness secretly shares it,
/// the negative control.
pub fn encode_frame(ops: &[Op], stride: u32, nregs: u32, d: u32, escape: bool) -> Vec<u8> {
    let frame = d + 64;
    let mut c = vec![0x48, 0x81, 0xec]; // sub rsp, imm32
    c.extend_from_slice(&frame.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8d, 0x7c, 0x24, 0x40]); // lea rdi, [rsp + 64]
    if escape {
        c.extend_from_slice(&[0x49, 0x89, 0x38]); // mov [r8], rdi
    }
    c.extend_from_slice(&encode_unrolled(ops, stride, nregs));
    // rdi is callee-saved: returning it as `&frame` would itself escape.
    c.extend_from_slice(&[0x31, 0xff]); // xor edi, edi
    c.extend_from_slice(&[0x48, 0x81, 0xc4]); // add rsp, imm32
    c.extend_from_slice(&frame.to_le_bytes());
    c.push(0xc3); // ret (the stop address)
    c
}

/// Like [`encode_frame`], with a dynamically aligned (`and rsp, -32`) Win64
/// frame: `mov rbp, rsp; and rsp, -32; sub rsp, d + 64; lea rdi, [rsp + 64]`,
/// the loop, `xor edi, edi; mov rsp, rbp; xor ebp, ebp; ret`. Requires `d`
/// and `locations` to be 32-byte aligned so `entry_rsp & -32 == entry_rsp`.
pub fn encode_aligned_frame(ops: &[Op], stride: u32, nregs: u32, d: u32, escape: bool) -> Vec<u8> {
    let frame = d + 64;
    let mut c = vec![0x48, 0x89, 0xe5]; // mov rbp, rsp
    c.extend_from_slice(&[0x48, 0x83, 0xe4, 0xe0]); // and rsp, -32
    c.extend_from_slice(&[0x48, 0x81, 0xec]); // sub rsp, imm32
    c.extend_from_slice(&frame.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8d, 0x7c, 0x24, 0x40]); // lea rdi, [rsp + 64]
    if escape {
        c.extend_from_slice(&[0x49, 0x89, 0x38]); // mov [r8], rdi
    }
    c.extend_from_slice(&encode_unrolled(ops, stride, nregs));
    c.extend_from_slice(&[0x31, 0xff]); // xor edi, edi
    c.extend_from_slice(&[0x48, 0x89, 0xec]); // mov rsp, rbp
    c.extend_from_slice(&[0x31, 0xed]); // xor ebp, ebp
    c.push(0xc3); // ret (the stop address)
    c
}

/// 32-bit i386 (`Mode::X86`) twin of [`encode_frame`]: `sub esp, d + 64;
/// lea edi, [esp + 64]`, optional `mov [publish_va], edi` escape, the loop,
/// `xor edi, edi; add esp, d + 64; ret`.
pub fn encode_frame_x86(
    ops: &[Op],
    stride: u32,
    nregs: u32,
    d: u32,
    publish_va: u32,
    escape: bool,
) -> Vec<u8> {
    let frame = d + 64;
    let mut c = vec![0x81, 0xec]; // sub esp, imm32
    c.extend_from_slice(&frame.to_le_bytes());
    c.extend_from_slice(&[0x8d, 0x7c, 0x24, 0x40]); // lea edi, [esp + 64]
    if escape {
        c.extend_from_slice(&[0x89, 0x3d]); // mov [disp32], edi
        c.extend_from_slice(&publish_va.to_le_bytes());
    }
    c.extend_from_slice(&encode_unrolled_x86(ops, stride, nregs));
    c.extend_from_slice(&[0x31, 0xff]); // xor edi, edi
    c.extend_from_slice(&[0x81, 0xc4]); // add esp, imm32
    c.extend_from_slice(&frame.to_le_bytes());
    c.push(0xc3); // ret (the stop address)
    c
}

/// Wrap 32-bit `code` in a minimal fixed-base PE32 image at `base` (entry RVA
/// `0x1000`) so `armor_pdata::i386` analyses it through its real PE32 path.
fn build_pe32_for_litmus(base: u32, code: &[u8]) -> Vec<u8> {
    let text_size = (code.len() + 0x1000).next_multiple_of(0x1000) as u32;
    let size_of_image = 0x1000 + text_size;
    let mut img = vec![0u8; size_of_image as usize];
    let w16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let w32 = |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    img[0..2].copy_from_slice(b"MZ");
    w32(&mut img, 0x3c, 0x80);
    let nt = 0x80usize;
    img[nt..nt + 4].copy_from_slice(b"PE\0\0");
    w16(&mut img, nt + 4, 0x014c); // IMAGE_FILE_MACHINE_I386
    w16(&mut img, nt + 6, 1); // 1 section (.text)
    w16(&mut img, nt + 20, 224); // optional header size
    w16(&mut img, nt + 22, 0x0103); // RELOCS_STRIPPED | EXECUTABLE_IMAGE | 32BIT
    let opt = nt + 24;
    w16(&mut img, opt, 0x010b); // PE32
    w32(&mut img, opt + 16, 0x1000); // AddressOfEntryPoint
    w32(&mut img, opt + 28, base); // ImageBase
    w32(&mut img, opt + 32, 0x1000); // SectionAlignment
    w32(&mut img, opt + 36, 0x200); // FileAlignment
    w32(&mut img, opt + 56, size_of_image);
    w32(&mut img, opt + 60, 0x200); // SizeOfHeaders
    w32(&mut img, opt + 92, 16); // NumberOfRvaAndSizes
    let sec = opt + 224;
    img[sec..sec + 5].copy_from_slice(b".text");
    w32(&mut img, sec + 8, text_size);
    w32(&mut img, sec + 12, 0x1000);
    w32(&mut img, sec + 16, text_size);
    w32(&mut img, sec + 20, 0x1000);
    w32(&mut img, sec + 36, 0x6000_0020); // CNT_CODE | MEM_EXECUTE | MEM_READ
    img[0x1000..size_of_image as usize].fill(0xcc);
    img[0x1000..0x1000 + code.len()].copy_from_slice(code);
    img
}

/// Where each thread's locations live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    /// Heap locations (`encode_unrolled`).
    Off,
    /// Locations in an escaped stack frame, `armor-pdata` hints on.
    Escaped,
    /// Locations in a never-escaping frame the harness shares anyway
    /// (negative control: must show forbidden outcomes).
    Unsound,
}

/// PE `/volatileMetadata` for the translated code ([`crate::vmeta_tests`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VMeta {
    /// No metadata: every access follows the policy.
    Off,
    /// Each thread's code is one metadata range, [`Op::VolStore`] /
    /// [`Op::VolLoad`] listed: unlisted accesses relax, listed ones keep TSO
    /// with their fences (`Config::volatile_metadata`).
    Fenced,
    /// Like `Fenced` without the fences: listed accesses only keep
    /// `ldapr`/`stlr` (FEX before patch 0002; negative control).
    Unfenced,
}

/// Runs litmus tests through Armor-translated code.
#[derive(Debug, Clone, Copy)]
pub struct ArmorRunner {
    pub policy: Policy,
    /// Iterations per spin-barrier chunk.
    pub chunk: u32,
    pub frame: Frame,
    /// Use [`encode_aligned_frame`] (`and rsp, -32`) for x64 frame tests.
    pub aligned: bool,
    /// Instructions `armor-pdata` proved (exact + derived) in the last run.
    pub proven: usize,
    /// Guest instruction set: [`Mode::X64`] or 32-bit [`Mode::X86`].
    pub mode: Mode,
    /// `Options::in_region_loops` for the translated code.
    pub in_region_loops: bool,
    /// PE `/volatileMetadata` hints (X64 heap locations only).
    pub vmeta: VMeta,
    /// `Options::relax_stack_tso` (`ARMOR_STACK_TSO=0`, FEX `IsNonTSOReg`).
    pub relax_stack_tso: bool,
    /// Mark every guest instruction unaligned before the run
    /// (`Cache::mark_unaligned`): with LSE2 every access is `TsoChecked`.
    pub split: bool,
}

impl ArmorRunner {
    pub fn new(policy: Policy) -> ArmorRunner {
        // Short 4-iteration chunks resync before threads drift or prefetchers
        // pull ahead, maximizing head-on races.
        ArmorRunner {
            policy,
            chunk: 4,
            frame: Frame::Off,
            aligned: false,
            proven: 0,
            mode: Mode::X64,
            in_region_loops: false,
            vmeta: VMeta::Off,
            relax_stack_tso: false,
            split: false,
        }
    }

    /// [`ArmorRunner::new`] with every guest instruction marked unaligned,
    /// as after a 16-byte-crossing fault at each (`policy::split`).
    pub fn split(policy: Policy) -> ArmorRunner {
        ArmorRunner {
            split: true,
            ..ArmorRunner::new(policy)
        }
    }

    /// `Policy::Proven` with every thread's code inside a PE
    /// `/volatileMetadata` range ([`VMeta`]).
    pub fn vmeta(vmeta: VMeta) -> ArmorRunner {
        ArmorRunner {
            vmeta,
            ..ArmorRunner::new(Policy::Proven)
        }
    }

    /// 32-bit i386 runner: one contiguous arena, guest addresses are offsets
    /// from `Options::guest_base`, so every pointer fits in 32 bits.
    pub fn x86(policy: Policy, in_region_loops: bool) -> ArmorRunner {
        ArmorRunner {
            mode: Mode::X86,
            in_region_loops,
            ..ArmorRunner::new(policy)
        }
    }

    /// `Policy::Proven` with locations in a stack frame and `armor-pdata`
    /// frame proofs fed through `PolicyHints`.
    pub fn frame(frame: Frame) -> ArmorRunner {
        ArmorRunner {
            frame,
            ..ArmorRunner::new(Policy::Proven)
        }
    }

    /// `Policy::Proven` with locations in a dynamically aligned (`and rsp, -32`)
    /// x64 stack frame and `armor-pdata` frame proofs fed through `PolicyHints`.
    pub fn aligned_frame(frame: Frame) -> ArmorRunner {
        ArmorRunner {
            frame,
            aligned: true,
            ..ArmorRunner::new(Policy::Proven)
        }
    }

    /// 32-bit `Mode::X86` `Policy::Proven` runner with locations in a stack
    /// frame and `armor-pdata::i386` frame proofs fed through `PolicyHints`.
    pub fn x86_frame(frame: Frame) -> ArmorRunner {
        ArmorRunner {
            mode: Mode::X86,
            frame,
            ..ArmorRunner::new(Policy::Proven)
        }
    }
}

/// Shared state across worker threads during one [`ArmorRunner::run`].
struct Shared<'a> {
    cache: &'a Cache<MacHost>,
    bar: &'a SpinBarrier,
    test: &'a Test,
    nregs: &'a [u32],
    nlocs: u32,
    stride: u32,
    iterations: u32,
    locs_ptr: usize,
    locs_len: usize,
    out_ptrs: &'a [usize],
    hist: &'a Mutex<Histogram>,
    /// Frame variant: entry `rsp = rdi + d`, publish slot for `r8`.
    frame_d: Option<u64>,
    publish: usize,
    /// [`Mode::X86`]: host address of guest linear address 0 (0 for X64).
    gbase: u64,
    x86: bool,
}

/// One worker thread: translate and warm up once, then run every chunk behind
/// a spin barrier. Thread 0 harvests each chunk's outcomes and zeroes `locs`
/// between barriers (no other thread accesses `locs` or `outs` there).
fn worker(
    sh: &Shared<'_>,
    k: usize,
    code: Vec<u8>,
    (scratch, scratch_out): (usize, usize),
) -> Result<(), String> {
    // Split threads across P-core and E-core clusters so accesses cross L2
    // caches (same-L2 P-cores mask store-buffer reordering on Apple Silicon).
    let qos = if k.is_multiple_of(2) {
        QOS_CLASS_USER_INTERACTIVE
    } else {
        QOS_CLASS_BACKGROUND
    };
    // SAFETY: standard macOS libc call setting only the current thread's QoS.
    unsafe {
        let _ = pthread_set_qos_class_self_np(qos, 0);
    }
    let base = CODE_BASE
        + k as u64 * CODE_STRIDE
        + if sh.x86 && sh.frame_d.is_some() {
            0x1000
        } else {
            0
        };
    let stop = base + code.len() as u64 - u64::from(sh.frame_d.is_some());
    // The frame variant stops at its final `ret` (never translated).
    let fetch = slice_fetch(
        base,
        &code[..code.len() - usize::from(sh.frame_d.is_some())],
    );
    let mut t = match sh.cache.attach() {
        Ok(t) => t,
        Err(e) => {
            sh.bar.abort();
            return Err(format!("{e:?}"));
        }
    };
    let mut stack = vec![0u64; 64];
    let mut go = |rdi: usize, rsi: usize, n: u32| {
        let st: &mut CpuState = &mut t.state;
        st.gpr[1] = n as u64;
        // Always a valid 16-byte-aligned host stack (in X86 mode the glue
        // loads gpr[4] into SP; guest ESP lives in gpr[12]).
        st.gpr[4] = (stack.as_mut_ptr() as u64 + 256) & !15;
        st.gpr[6] = rsi as u64 - sh.gbase;
        st.gpr[7] = rdi as u64 - sh.gbase;
        if sh.x86 {
            // Guest ESP: inside the shared frame (frame mode) or unused scratch area.
            let esp = match sh.frame_d {
                Some(d) => (rdi as u64 - sh.gbase + d) as u32,
                None => (scratch_out as u64 - sh.gbase + 256) as u32,
            };
            st.set_esp(esp);
        } else if let Some(d) = sh.frame_d {
            st.gpr[4] = rdi as u64 + d;
            st.gpr[8] = sh.publish as u64;
        }
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        match sh.cache.run(&mut t, &fetch, Some(stop)) {
            Stop::Done => Ok(()),
            s => Err(format!("{s:?}")),
        }
    };
    let mut sense = 0usize;
    let mut res = go(scratch, scratch_out, 2);
    if res.is_err() {
        sh.bar.abort();
    } else {
        let mut left = sh.iterations;
        let mut round = 0usize;
        let out_ptr = sh.out_ptrs[k];
        let words_per_slot = (SLOT / 8) as usize;
        let loc_words = sh.stride as usize * words_per_slot;
        while left > 0 {
            let n = left.min(sh.stride);
            left -= n;
            // Partition zeroing across locations and rotate each round so each
            // core starts holding a different subset of locations in its L1
            // (so stores miss while loads hit on alternating rounds).
            let nt = sh.test.threads.len();
            for l in 0..sh.nlocs as usize {
                if (l + round) % nt == k {
                    // SAFETY: all threads are synced between chunks, and each
                    // location slice `l` is disjoint and owned by one thread here.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            (sh.locs_ptr as *mut u64).add(l * loc_words),
                            loc_words,
                        )
                        .fill(0);
                    }
                }
            }
            let Some(is_last) = sh.bar.wait(&mut sense) else {
                break;
            };
            // Sweep a small post-barrier spin on the releasing thread so it
            // cancels cross-core wake latency and threads collide on iteration 0.
            if is_last {
                for _ in 0..(round & 15) {
                    std::hint::spin_loop();
                }
            }
            if let Err(e) = go(sh.locs_ptr, out_ptr, n) {
                sh.bar.abort();
                res = Err(e);
                break;
            }
            if sh.bar.wait(&mut sense).is_none() {
                break;
            }
            if k == 0 {
                let mut h = sh.hist.lock().unwrap();
                // SAFETY: every thread finished `go` before the barrier above,
                // and none will touch `locs` or `outs` until the next barrier.
                let locs =
                    unsafe { std::slice::from_raw_parts(sh.locs_ptr as *const u64, sh.locs_len) };
                for i in 0..n as usize {
                    let mut row = Vec::new();
                    for (tk, &nr) in sh.nregs.iter().enumerate() {
                        if nr == 0 {
                            continue;
                        }
                        let base = sh.out_ptrs[tk] as *const u64;
                        // SAFETY: worker `tk` has finished writing its output
                        // buffer of `stride * nr` elements before the barrier.
                        let slice = unsafe {
                            std::slice::from_raw_parts(base.add(i * nr as usize), nr as usize)
                        };
                        row.extend_from_slice(slice);
                    }
                    for &l in &sh.test.finals {
                        row.push(locs[(l as usize * sh.stride as usize + i) * words_per_slot]);
                    }
                    *h.entry(row).or_default() += 1;
                }
            }
            // Wait for thread 0 to finish reading before the next round zeroes `locs`.
            if sh.bar.wait(&mut sense).is_none() {
                break;
            }
            round += 1;
        }
    }
    sh.cache.detach(t);
    res
}

impl Runner for ArmorRunner {
    fn name(&self) -> &str {
        match (self.frame, self.policy) {
            (Frame::Escaped, _) if self.mode == Mode::X86 => "armor-x86-frame",
            (Frame::Unsound, _) if self.mode == Mode::X86 => "armor-x86-frame-unsound",
            _ if self.mode == Mode::X86 => match self.policy {
                Policy::Strict => "armor-x86-strict",
                Policy::Proven => "armor-x86-proven",
                Policy::UnsoundPlain => "armor-x86-unsound",
            },
            (Frame::Escaped, _) if self.aligned => "armor-frame-aligned",
            (Frame::Unsound, _) if self.aligned => "armor-frame-aligned-unsound",
            (Frame::Escaped, _) => "armor-frame",
            (Frame::Unsound, _) => "armor-frame-unsound",
            _ if self.vmeta == VMeta::Fenced => "armor-vmeta",
            _ if self.vmeta == VMeta::Unfenced => "armor-vmeta-unfenced",
            (_, Policy::Strict) => "armor",
            (_, Policy::Proven) => "armor-proven",
            (_, Policy::UnsoundPlain) => "armor-plain",
        }
    }

    fn run(&mut self, t: &Test, iterations: u32) -> Result<Histogram, String> {
        let nregs = t.nregs();
        let nlocs = t.nlocs();
        let stride = iterations.min(self.chunk).max(2);
        let locs_len = (nlocs * stride * SLOT / 8) as usize;
        let x86 = self.mode == Mode::X86;
        let nt = t.threads.len();
        let scratch_words = locs_len + 64;
        // X64: separate heap buffers. X86: ONE contiguous 64 KiB-aligned arena
        // (locs, per-thread outs, per-thread scratch) so every guest pointer
        // is a small 32-bit offset from `guest_base`.
        let mut arena: Vec<u64> = Vec::new();
        let mut locs: Vec<u64> = Vec::new();
        let mut outs: Vec<Vec<u64>> = Vec::new();
        let mut scratch: Vec<Vec<u64>> = Vec::new();
        let (locs_ptr, out_ptrs, scratch_ptrs, gbase, x86_publish_va): (
            usize,
            Vec<usize>,
            Vec<usize>,
            u64,
            u32,
        ) = if x86 {
            let out_words: Vec<usize> = nregs
                .iter()
                .map(|&n| (n.max(1) * stride) as usize)
                .collect();
            // Leading 4 KiB guard before `locs` and before each `scratch` so `sub esp, d + 64`
            // never underflows `guest_base`. Publish slot sits at guest offset 512.
            let guard_words = 512usize;
            let total = guard_words
                + locs_len
                + out_words.iter().sum::<usize>()
                + nt * (guard_words + scratch_words);
            // 64 KiB of slack covers the alignment padding.
            arena = vec![0u64; total + 8192];
            let base = (arena.as_mut_ptr() as usize).next_multiple_of(1 << 16);
            let mut off = base + guard_words * 8;
            let lp = off;
            off += locs_len * 8;
            let ops_: Vec<usize> = out_words
                .iter()
                .map(|w| {
                    let p = off;
                    off += w * 8;
                    p
                })
                .collect();
            let sps: Vec<usize> = (0..nt)
                .map(|_| {
                    off += guard_words * 8;
                    let p = off;
                    off += scratch_words * 8;
                    p
                })
                .collect();
            assert!(off - base < 1 << 32, "arena exceeds 32-bit guest space");
            (lp, ops_, sps, base as u64, 512)
        } else {
            // Pad by 8 u64s so `locs_ptr` and each `scratch` pointer are 32-byte aligned
            // for `encode_aligned_frame` (`and rsp, -32`).
            locs = vec![0u64; locs_len + 8];
            outs = nregs
                .iter()
                .map(|&n| vec![0u64; (n.max(1) * stride) as usize])
                .collect();
            // Per thread: a location buffer like `locs`, then room for 2 iterations of registers.
            scratch = (0..nt).map(|_| vec![0u64; scratch_words + 8]).collect();
            (
                (locs.as_mut_ptr() as usize).next_multiple_of(32),
                outs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect(),
                scratch
                    .iter_mut()
                    .map(|v| (v.as_mut_ptr() as usize).next_multiple_of(32))
                    .collect(),
                0,
                0,
            )
        };
        let cfg = Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 8,
            opts: armor_core::Options {
                policy: self.policy,
                mode: self.mode,
                guest_base: if x86 { gbase } else { 0 },
                in_region_loops: self.in_region_loops,
                relax_stack_tso: self.relax_stack_tso,
                ..Default::default()
            },
            smc: false,
            volatile_metadata: self.vmeta != VMeta::Off,
            ..Config::default()
        };
        let cache = Cache::new(MacHost::new(), cfg).map_err(|e| format!("{e:?}"))?;
        // Frame variant: entry rsp sits `d` bytes above the locations (32-byte aligned).
        let frame_d =
            (self.frame != Frame::Off).then(|| (locs_len as u64 * 8 + 64).next_multiple_of(32));
        let codes: Vec<Vec<u8>> = t
            .threads
            .iter()
            .enumerate()
            .map(|(k, ops)| match frame_d {
                None if x86 => encode_unrolled_x86(ops, stride, nregs[k]),
                None => encode_unrolled(ops, stride, nregs[k]),
                Some(d) if x86 => encode_frame_x86(
                    ops,
                    stride,
                    nregs[k],
                    d as u32,
                    x86_publish_va,
                    self.frame == Frame::Escaped,
                ),
                Some(d) if self.aligned => encode_aligned_frame(
                    ops,
                    stride,
                    nregs[k],
                    d as u32,
                    self.frame == Frame::Escaped,
                ),
                Some(d) => encode_frame(
                    ops,
                    stride,
                    nregs[k],
                    d as u32,
                    self.frame == Frame::Escaped,
                ),
            })
            .collect();
        if self.split {
            for (k, code) in codes.iter().enumerate() {
                let base = CODE_BASE
                    + k as u64 * CODE_STRIDE
                    + if x86 && frame_d.is_some() { 0x1000 } else { 0 };
                for off in 0..code.len() as u64 {
                    cache.mark_unaligned(base + off);
                }
            }
        }
        if self.vmeta != VMeta::Off {
            if x86 || frame_d.is_some() {
                return Err("vmeta runs X64 heap locations only".into());
            }
            let mut hints = armor_runtime::hints::ModuleHints {
                base: CODE_BASE,
                end: CODE_BASE + CODE_STRIDE * t.threads.len() as u64,
                ..Default::default()
            };
            for (k, ops) in t.threads.iter().enumerate() {
                let base = CODE_BASE + k as u64 * CODE_STRIDE;
                let (code, listed) = encode_unrolled_listed(ops, stride, nregs[k]);
                // The code range minus one-byte holes at the listed
                // instructions, as `hints::parse_volatile_metadata` builds it.
                let mut cur = base;
                for &off in &listed {
                    let pc = base + u64::from(off);
                    hints.metadata_ranges.push(AddrRange::new(cur, pc));
                    if self.vmeta == VMeta::Fenced {
                        hints.volatile_ranges.push(AddrRange::new(pc, pc + 1));
                    }
                    cur = pc + 1;
                }
                hints
                    .metadata_ranges
                    .push(AddrRange::new(cur, base + code.len() as u64));
            }
            cache.add_pe_hints(hints);
        }
        self.proven = 0;
        if frame_d.is_some() {
            // (proof counts reported after the loop)
            let mut hints = armor_runtime::hints::ModuleHints {
                base: CODE_BASE,
                end: CODE_BASE + CODE_STRIDE * codes.len() as u64,
                ..Default::default()
            };
            for (k, code) in codes.iter().enumerate() {
                let base = CODE_BASE + k as u64 * CODE_STRIDE;
                if x86 {
                    let pe = build_pe32_for_litmus(base as u32, code);
                    let ix = armor_pdata::i386::Index::parse(base, &pe)
                        .ok_or_else(|| "i386 Index::parse failed on litmus PE32".to_string())?;
                    let r = armor_pdata::i386::analyze_fn(
                        &ix,
                        &pe,
                        0x1000,
                        None,
                        &armor_pdata::Config::default(),
                    );
                    if std::env::var_os("LITMUS_VERBOSE").is_some() {
                        eprintln!("{} x86 thread {k}: {:?}", t.name, r.status);
                    }
                    self.proven += r.exact.len() + r.derived.len();
                    let (fr, fd) = r.ranges(base);
                    hints.frame_ranges.extend(fr);
                    hints.frame_derived_ranges.extend(fd);
                } else {
                    let ranges = [(base, base + code.len() as u64)];
                    let inp = armor_pdata::FnInput {
                        base,
                        bytes: code,
                        ranges: &ranges,
                        entry: base,
                        frame_reg: self.aligned.then_some(5),
                        allocs: &[],
                        saves: &[],
                        handler: false,
                        unwind_ok: true,
                        nocapture: &|_| false,
                        max4_arg: None,
                        readonly: &[],
                        read_mem: None,
                        find_chain_frag: None,
                    };
                    let r = armor_pdata::analyze(&inp, &armor_pdata::Config::default());
                    if std::env::var_os("LITMUS_VERBOSE").is_some() {
                        eprintln!("{} thread {k}: {:?}", t.name, r.status);
                    }
                    self.proven += r.exact.len() + r.derived.len();
                    hints.frame_ranges.extend(armor_pdata::to_ranges(&r.exact));
                    hints
                        .frame_derived_ranges
                        .extend(armor_pdata::to_ranges(&r.derived));
                }
            }
            cache.add_pe_hints(hints);
            if std::env::var_os("LITMUS_VERBOSE").is_some() {
                eprintln!(
                    "{}: armor-pdata proved {} instructions",
                    t.name, self.proven
                );
            }
        }
        let mut publish = vec![0u64; 8];
        let bar = SpinBarrier::new(t.threads.len());
        let hist = Mutex::new(Histogram::new());
        let sh = Shared {
            cache: &cache,
            bar: &bar,
            test: t,
            nregs: &nregs,
            nlocs,
            stride,
            iterations,
            locs_ptr,
            locs_len,
            out_ptrs: &out_ptrs,
            hist: &hist,
            frame_d,
            publish: publish.as_mut_ptr() as usize,
            gbase,
            x86,
        };
        std::thread::scope(|sc| -> Result<(), String> {
            let handles: Vec<_> = t
                .threads
                .iter()
                .enumerate()
                .map(|(k, _)| {
                    let code = codes[k].clone();
                    let sp = scratch_ptrs[k];
                    let warm = (sp, sp + 8 * (scratch_words - 64));
                    let sh = &sh;
                    sc.spawn(move || worker(sh, k, code, warm))
                })
                .collect();
            let mut first_err = None;
            for hd in handles {
                match hd.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) if first_err.is_none() => first_err = Some(e),
                    Err(_) if first_err.is_none() => {
                        first_err = Some("litmus thread panicked".into())
                    }
                    _ => {}
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })?;
        drop(scratch);
        drop(publish);
        drop(outs);
        drop(locs);
        drop(arena);
        Ok(hist.into_inner().unwrap())
    }
}

/// Result of [`cmpxchg8b_torn_reads`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cmpxchg8bReport {
    /// 64-bit reads the reader thread performed.
    pub reads: u64,
    /// Reads that were neither written value (a torn 64-bit result).
    pub torn: u64,
}

pub const CX8_A: u64 = 0xAAAA_AAAA_5555_5555;
pub const CX8_B: u64 = 0x1111_1111_EEEE_EEEE;

/// 32-bit `lock cmpxchg8b [edi]` atomicity: two `Mode::X86` writer threads
/// race to store [`CX8_A`] vs [`CX8_B`] while a reader thread reads the cell
/// with `lock cmpxchg8b [edi]` (compare 0, never matches, so it just loads
/// `edx:eax` atomically) `reads` times. A read that is neither value is torn.
pub fn cmpxchg8b_torn_reads(reads: u32) -> Result<Cmpxchg8bReport, String> {
    // Writer: `lock cmpxchg8b [edi]` (ecx:ebx = new, edx:eax = expected; a
    // failure refreshes edx:eax so the retry lands), `ebp` iterations.
    let writer: Vec<u8> = {
        let mut c = vec![0xf0, 0x0f, 0xc7, 0x0f]; // top: lock cmpxchg8b [edi]
        c.extend_from_slice(&[0xff, 0xcd]); // dec ebp
        let back = -(c.len() as i32 + 6);
        c.extend_from_slice(&[0x0f, 0x85]); // jnz top
        c.extend_from_slice(&back.to_le_bytes());
        c
    };
    // Reader: edx:eax = 0 never equals the cell (always A or B), so the
    // instruction just loads the cell into edx:eax; log it at [esi].
    let reader: Vec<u8> = {
        let mut c = vec![0x31, 0xc0, 0x31, 0xd2]; // top: xor eax,eax; xor edx,edx
        c.extend_from_slice(&[0xf0, 0x0f, 0xc7, 0x0f]); // lock cmpxchg8b [edi]
        c.extend_from_slice(&[0x89, 0x06]); // mov [esi], eax
        c.extend_from_slice(&[0x89, 0x56, 0x04]); // mov [esi+4], edx
        c.extend_from_slice(&[0x83, 0xc6, 0x08]); // add esi, 8
        c.extend_from_slice(&[0xff, 0xcd]); // dec ebp
        let back = -(c.len() as i32 + 6);
        c.extend_from_slice(&[0x0f, 0x85]); // jnz top
        c.extend_from_slice(&back.to_le_bytes());
        c
    };
    let codes = [writer.clone(), writer, reader];
    let writer_iters = u64::from(reads) * 8;

    // One contiguous arena: [cell (128 B)][reader log][3 x scratch (host-stack
    // is separate; guest ESP points into scratch)].
    let log_words = reads as usize;
    let mut arena = vec![0u64; 16 + log_words + 3 * 64 + 8192];
    let base = (arena.as_mut_ptr() as usize).next_multiple_of(1 << 16);
    let cell = base;
    let log = base + 128;
    let esp_area = log + log_words * 8;
    // SAFETY: `cell` is inside `arena`, aligned, and no thread runs yet.
    unsafe { (cell as *mut u64).write(CX8_A) };

    let cfg = Config {
        arena_size: 1 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 8,
        opts: armor_core::Options {
            mode: Mode::X86,
            guest_base: base as u64,
            ..Default::default()
        },
        smc: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::new(), cfg).map_err(|e| format!("{e:?}"))?;
    let bar = SpinBarrier::new(3);
    let gbase = base as u64;
    std::thread::scope(|sc| -> Result<(), String> {
        let hs: Vec<_> = (0..3usize)
            .map(|k| {
                let (cache, bar) = (&cache, &bar);
                let code = &codes[k];
                sc.spawn(move || -> Result<(), String> {
                    let pc = CODE_BASE + k as u64 * CODE_STRIDE;
                    let stop = pc + code.len() as u64;
                    let fetch = slice_fetch(pc, code);
                    let mut t = cache.attach().map_err(|e| format!("{e:?}"))?;
                    let mut stack = vec![0u64; 64];
                    let st: &mut CpuState = &mut t.state;
                    st.gpr = [0; 16];
                    st.gpr[4] = (stack.as_mut_ptr() as u64 + 256) & !15;
                    st.set_esp((esp_area as u64 - gbase + 256 * k as u64 + 256) as u32);
                    st.gpr[7] = cell as u64 - gbase; // edi
                    match k {
                        0 => {
                            // writes A, expects B first
                            st.gpr[0] = CX8_B & 0xffff_ffff;
                            st.gpr[2] = CX8_B >> 32;
                            st.gpr[3] = CX8_A & 0xffff_ffff;
                            st.gpr[1] = CX8_A >> 32;
                            st.gpr[5] = writer_iters;
                        }
                        1 => {
                            st.gpr[0] = CX8_A & 0xffff_ffff;
                            st.gpr[2] = CX8_A >> 32;
                            st.gpr[3] = CX8_B & 0xffff_ffff;
                            st.gpr[1] = CX8_B >> 32;
                            st.gpr[5] = writer_iters;
                        }
                        _ => {
                            st.gpr[6] = log as u64 - gbase; // esi
                            st.gpr[5] = u64::from(reads);
                        }
                    }
                    st.rip = pc;
                    st.mxcsr = 0x1f80;
                    st.fuel = u64::MAX / 2;
                    if bar.wait(&mut 0).is_none() {
                        return Err("barrier aborted".into());
                    }
                    match cache.run(&mut t, &fetch, Some(stop)) {
                        Stop::Done => {}
                        s => {
                            bar.abort();
                            cache.detach(t);
                            return Err(format!("thread {k}: {s:?}"));
                        }
                    }
                    cache.detach(t);
                    Ok(())
                })
            })
            .collect();
        let mut first = None;
        for h in hs {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => first = first.or(Some(e)),
                Err(_) => first = first.or(Some("cmpxchg8b thread panicked".into())),
            }
        }
        first.map_or(Ok(()), Err)
    })?;
    // SAFETY: all threads joined; `log` holds `reads` u64s inside `arena`.
    let rows = unsafe { std::slice::from_raw_parts(log as *const u64, log_words) };
    let torn = rows.iter().filter(|&&v| v != CX8_A && v != CX8_B).count() as u64;
    drop(arena);
    Ok(Cmpxchg8bReport {
        reads: rows.len() as u64,
        torn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, tests};

    #[test]
    fn armor_is_tso() {
        let mut r = ArmorRunner::new(Policy::Strict);
        for t in tests() {
            let h = r.run(&t, 20_000).unwrap();
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, 20_000, "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
    }

    #[test]
    fn armor_frame_escape_is_tso_and_unsound_frame_is_proven() {
        let mut r = ArmorRunner::frame(Frame::Escaped);
        for t in tests() {
            let h = r.run(&t, 20_000).unwrap();
            assert_eq!(r.proven, 0, "{}: escaped frame must not be proven", t.name);
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, 20_000, "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
        // Without the escape the analysis proves the (secretly shared) frame.
        let mut u = ArmorRunner::frame(Frame::Unsound);
        let mp = tests().into_iter().find(|t| t.name == "MP").unwrap();
        u.run(&mp, 1_000).unwrap();
        assert!(u.proven > 0);
    }

    #[test]
    fn armor_aligned_frame_escape_is_tso_and_unsound_is_proven() {
        let mut r = ArmorRunner::aligned_frame(Frame::Escaped);
        assert_eq!(r.name(), "armor-frame-aligned");
        for t in tests() {
            let h = r.run(&t, 20_000).unwrap();
            assert_eq!(
                r.proven, 0,
                "{}: escaped aligned frame must not be proven",
                t.name
            );
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, 20_000, "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
        // Positive control: without the escape, two-anchor `and rsp, -32` proves
        // the (secretly shared) aligned frame and relaxes accesses so forbidden
        // outcomes are observed.
        let mut u = ArmorRunner::aligned_frame(Frame::Unsound);
        assert_eq!(u.name(), "armor-frame-aligned-unsound");
        let mut forbidden = 0;
        let mut proven = 0;
        for t in tests() {
            if !["MP", "SB+mfences", "MP+vec", "SB+lock"].contains(&t.name) {
                continue;
            }
            for _ in 0..5 {
                let h = u.run(&t, 50_000).unwrap();
                proven += u.proven;
                forbidden += check(&t, &h).forbidden;
            }
        }
        assert!(proven > 0, "aligned unsound frame must prove instructions");
        assert!(
            forbidden > 0,
            "aligned unsound frame control showed no forbidden outcome"
        );
    }

    #[test]
    fn armor_x86_frame_escape_is_tso_and_unsound_is_proven() {
        let mut r = ArmorRunner::x86_frame(Frame::Escaped);
        assert_eq!(r.name(), "armor-x86-frame");
        for t in tests() {
            let h = r.run(&t, X86_ITERS).unwrap();
            assert_eq!(
                r.proven, 0,
                "{}: escaped i386 frame must not be proven",
                t.name
            );
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, u64::from(X86_ITERS), "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
        // Positive control: without the escape, `armor-pdata::i386` proves the
        // (secretly shared) frame and relaxes accesses so forbidden outcomes appear.
        let mut u = ArmorRunner::x86_frame(Frame::Unsound);
        assert_eq!(u.name(), "armor-x86-frame-unsound");
        let mut forbidden = 0;
        let mut proven = 0;
        for t in tests() {
            if !["MP", "SB+mfences", "MP+vec", "SB+lock"].contains(&t.name) {
                continue;
            }
            for _ in 0..5 {
                let h = u.run(&t, 50_000).unwrap();
                proven += u.proven;
                forbidden += check(&t, &h).forbidden;
            }
        }
        assert!(proven > 0, "x86 unsound frame must prove instructions");
        assert!(
            forbidden > 0,
            "x86 unsound frame control showed no forbidden outcome"
        );
    }

    /// `ARMOR_STACK_TSO=0` relaxes only RSP/ESP-addressed accesses: heap
    /// locations, and a frame reached through `rdi = rsp + 64` (FEX keeps
    /// that TSO too: the base register is not RSP), stay TSO.
    #[test]
    fn stack_relax_keeps_heap_and_copied_rsp_frames_tso() {
        for frame in [Frame::Off, Frame::Escaped] {
            let mut r = ArmorRunner {
                relax_stack_tso: true,
                ..ArmorRunner::frame(frame)
            };
            for t in tests() {
                let h = r.run(&t, 10_000).unwrap();
                let rep = check(&t, &h);
                assert_eq!(rep.iterations, 10_000, "{frame:?} {}", t.name);
                assert_eq!(rep.forbidden, 0, "{frame:?} {}: {h:?}", t.name);
            }
        }
        let mut x = ArmorRunner {
            relax_stack_tso: true,
            ..ArmorRunner::x86(Policy::Proven, false)
        };
        for t in tests() {
            let h = x.run(&t, X86_ITERS).unwrap();
            assert_eq!(check(&t, &h).forbidden, 0, "x86 {}: {h:?}", t.name);
        }
    }

    /// Iterations per shape for the (fast) `cargo test` budget.
    const X86_ITERS: u32 = 10_000;

    #[test]
    fn x86_encoder_has_no_rex_prefixes() {
        for t in tests() {
            for (k, ops) in t.threads.iter().enumerate() {
                let c = encode_unrolled_x86(ops, 4, t.nregs()[k]);
                // Loop tail: add edi / add esi / dec ecx / jnz rel32, no REX.
                let n = c.len();
                assert_eq!(&c[n - 6..n - 4], &[0x0f, 0x85], "{}", t.name);
                assert_eq!(&c[n - 8..n - 6], &[0xff, 0xc9], "{}", t.name);
                assert_eq!(&c[n - 14..n - 12], &[0x81, 0xc6], "{}", t.name);
                assert_eq!(&c[n - 20..n - 18], &[0x81, 0xc7], "{}", t.name);
            }
        }
        let c = encode_unrolled_x86(&[Op::Store { loc: 1, val: 7 }], 4, 0);
        assert_eq!(&c[..2], &[0xc7, 0x87]);
        assert_eq!(c[2..6], (512u32).to_le_bytes());
        assert_eq!(c[6..10], 7u32.to_le_bytes());
    }

    #[test]
    fn x86_strict_is_tso() {
        let mut r = ArmorRunner::x86(Policy::Strict, false);
        assert_eq!(r.name(), "armor-x86-strict");
        for t in tests() {
            let h = r.run(&t, X86_ITERS).unwrap();
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, u64::from(X86_ITERS), "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
    }

    #[test]
    fn x86_proven_is_tso() {
        let mut r = ArmorRunner::x86(Policy::Proven, true);
        assert_eq!(r.name(), "armor-x86-proven");
        for t in tests() {
            let h = r.run(&t, X86_ITERS).unwrap();
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, u64::from(X86_ITERS), "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
    }

    /// Negative control: plain (unordered) arm64 accesses must show forbidden
    /// outcomes, otherwise the `Mode::X86` harness doesn't race.
    #[test]
    fn x86_unsound_fires_forbidden_outcomes() {
        let mut r = ArmorRunner::x86(Policy::UnsoundPlain, false);
        assert_eq!(r.name(), "armor-x86-unsound");
        let mut forbidden = 0;
        for t in tests() {
            if !["MP", "SB+mfences", "MP+vec", "SB+lock"].contains(&t.name) {
                continue;
            }
            for _ in 0..5 {
                let h = r.run(&t, 50_000).unwrap();
                forbidden += check(&t, &h).forbidden;
            }
        }
        assert!(
            forbidden > 0,
            "negative control showed no forbidden outcome"
        );
    }

    #[test]
    fn x86_unsound_shows_store_buffering() {
        let mut r = ArmorRunner::x86(Policy::UnsoundPlain, false);
        let sb = tests().into_iter().find(|t| t.name == "SB").unwrap();
        let mut relaxed = 0;
        for _ in 0..5 {
            relaxed += check(&sb, &r.run(&sb, 50_000).unwrap()).relaxed;
            if relaxed > 0 {
                break;
            }
        }
        assert!(relaxed > 0, "SB (0,0) never observed: harness not racing");
    }

    #[test]
    fn x86_cmpxchg8b_is_atomic() {
        let rep = cmpxchg8b_torn_reads(50_000).unwrap();
        assert_eq!(rep.reads, 50_000);
        assert_eq!(rep.torn, 0, "torn 64-bit lock cmpxchg8b reads");
    }

    /// PE `/volatileMetadata` on: unlisted accesses relax, listed ones keep
    /// TSO plus their fences, and no seqlock half tears.
    #[test]
    fn vmeta_fenced_keeps_seqlocks_whole() {
        let mut r = ArmorRunner::vmeta(VMeta::Fenced);
        assert_eq!(r.name(), "armor-vmeta");
        for t in crate::vmeta_tests() {
            for _ in 0..3 {
                let h = r.run(&t, 50_000).unwrap();
                let rep = check(&t, &h);
                assert_eq!(rep.iterations, 50_000, "{}", t.name);
                assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
            }
        }
    }

    /// Negative control (Armor before the fences, FEX before patch 0002):
    /// `ldapr`/`stlr` alone let the relaxed accesses around them reorder, so
    /// a seqlock tears, otherwise the harness isn't racing.
    #[test]
    fn vmeta_unfenced_tears_seqlocks() {
        let mut r = ArmorRunner::vmeta(VMeta::Unfenced);
        // The reader-side shapes tear ~0.4 % of iterations on an idle M4, far
        // less while the other tests hold the cores: retry for up to 30 s.
        let t0 = std::time::Instant::now();
        let mut forbidden = 0;
        while forbidden == 0 && t0.elapsed() < std::time::Duration::from_secs(30) {
            for t in crate::vmeta_tests() {
                forbidden += check(&t, &r.run(&t, 50_000).unwrap()).forbidden;
            }
        }
        assert!(forbidden > 0, "unfenced volatile metadata never tore");
    }

    #[test]
    fn armor_proven_is_tso() {
        let mut r = ArmorRunner::new(Policy::Proven);
        for t in tests() {
            let h = r.run(&t, 20_000).unwrap();
            let rep = check(&t, &h);
            assert_eq!(rep.iterations, 20_000, "{}", t.name);
            assert_eq!(rep.forbidden, 0, "{}: {h:?}", t.name);
        }
    }
}
