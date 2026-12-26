//! Code-size snapshots. Each guest instruction is translated alone; the
//! snapshot records the host instructions before its exit branch (the
//! per-instruction cost, flag write-back included) and their disassembly.
//! `ARMOR_BLESS=1 cargo test -p armor-codegen` rewrites `snapshots.txt`.

use armor_core::{Options, translate};
use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};
use std::io::Write;
use std::process::{Command, Stdio};

pub const PC: u64 = 0x80_0000_0000;

/// `llvm-mc`, if installed (`ARMOR_LLVM_MC` overrides the Homebrew path).
pub fn llvm_mc() -> Option<String> {
    let p = std::env::var("ARMOR_LLVM_MC")
        .unwrap_or_else(|_| "/opt/homebrew/opt/llvm/bin/llvm-mc".into());
    std::path::Path::new(&p).exists().then_some(p)
}

/// Disassemble ARM64 words, one normalised line each.
pub fn disassemble(words: &[u32]) -> Option<Vec<String>> {
    let mut child = Command::new(llvm_mc()?)
        .args([
            "--disassemble",
            "-triple=aarch64",
            "-mattr=+v8.7a,+rcpc-immo,+flagm,+altnzcv,+fptoint,+lse",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    let input: String = words
        .iter()
        .map(|w| {
            w.to_le_bytes()
                .iter()
                .map(|b| format!("0x{b:02x} "))
                .collect::<String>()
                + "\n"
        })
        .collect();
    child.stdin.take()?.write_all(input.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    Some(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('.'))
            .map(|l| {
                l.split("//")
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect(),
    )
}

/// Intel syntax of `code`, instructions joined by "; ".
pub fn x86_text(code: &[u8]) -> String {
    let mut f = IntelFormatter::new();
    let mut s = String::new();
    for i in Decoder::with_ip(64, code, PC, DecoderOptions::NONE) {
        if !s.is_empty() {
            s += "; ";
        }
        f.format(&i, &mut s);
    }
    s
}

/// Host words on the main path (before the final exit branch).
pub fn main_path(code: &[u8]) -> Result<Vec<u32>, String> {
    let c = translate(code, PC, &Options::default()).map_err(|e| format!("{e:?}"))?;
    let end = c.exits.last().map_or(c.code.len(), |e| e.offset as usize);
    Ok(c.code[..end]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

/// The snapshot text for `cases`.
pub fn snapshot(cases: &[&[u8]]) -> String {
    let mut s = String::from(
        "# Code-size snapshot: host instructions per guest instruction, translated alone.\n\
         # Count = instructions before the exit branch (flags written back to the edge format).\n\n",
    );
    let mut total = 0;
    for c in cases {
        let text = x86_text(c);
        match main_path(c) {
            Ok(words) => {
                total += words.len();
                s += &format!(
                    "{text} | {} insts | {} bytes\n",
                    words.len(),
                    words.len() * 4
                );
                if let Some(lines) = disassemble(&words) {
                    for l in lines {
                        s += &format!("    {l}\n");
                    }
                }
            }
            Err(e) => s += &format!("{text} | error {e}\n"),
        }
    }
    s += &format!(
        "\ntotal {total} insts over {} guest instructions\n",
        cases.len()
    );
    s
}

/// Common single instructions for the code-size snapshot (`snapshots.txt`).
pub const CASES: &[&[u8]] = &[
    &[0x48, 0x89, 0xd8],                         // mov rax, rbx
    &[0x89, 0xd8],                               // mov eax, ebx
    &[0x88, 0xd8],                               // mov al, bl
    &[0x48, 0xc7, 0xc0, 0x05, 0x00, 0x00, 0x00], // mov rax, 5
    &[0x48, 0x8b, 0x03],                         // mov rax, [rbx]
    &[0x48, 0x8b, 0x43, 0x08],                   // mov rax, [rbx+8]
    &[0x48, 0x89, 0x43, 0x08],                   // mov [rbx+8], rax
    &[0x8b, 0x04, 0x8b],                         // mov eax, [rbx+rcx*4]
    &[0x48, 0x0f, 0xb6, 0xc3],                   // movzx rax, bl
    &[0x48, 0x0f, 0xbf, 0xc3],                   // movsx rax, bx
    &[0x48, 0x63, 0xc3],                         // movsxd rax, ebx
    &[0x48, 0x8d, 0x44, 0x98, 0x10],             // lea rax, [rax+rbx*4+0x10]
    &[0x48, 0x01, 0xd8],                         // add rax, rbx
    &[0x01, 0xd8],                               // add eax, ebx
    &[0x48, 0x83, 0xc0, 0x08],                   // add rax, 8
    &[0x48, 0x83, 0xe8, 0x08],                   // sub rax, 8
    &[0x48, 0x29, 0xd8],                         // sub rax, rbx
    &[0x48, 0x01, 0x03],                         // add [rbx], rax
    &[0x48, 0x11, 0xd8],                         // adc rax, rbx
    &[0x48, 0x19, 0xd8],                         // sbb rax, rbx
    &[0x48, 0x39, 0xd8, 0x48, 0x11, 0xd1],       // cmp rax, rbx; adc rcx, rdx
    &[0x48, 0x21, 0xd8],                         // and rax, rbx
    &[0x48, 0x31, 0xc0],                         // xor rax, rax
    &[0x31, 0xc0],                               // xor eax, eax
    &[0x48, 0x39, 0xd8],                         // cmp rax, rbx
    &[0x48, 0x85, 0xc0],                         // test rax, rax
    &[0x48, 0xff, 0xc0],                         // inc rax
    &[0x48, 0xf7, 0xd8],                         // neg rax
    &[0x48, 0xc1, 0xe0, 0x05],                   // shl rax, 5
    &[0x48, 0xc1, 0xe8, 0x05],                   // shr rax, 5
    &[0x48, 0xd3, 0xe0],                         // shl rax, cl
    &[0x48, 0xd3, 0xc8],                         // ror rax, cl
    &[0x48, 0xc1, 0xc0, 0x05],                   // rol rax, 5
    &[0x0f, 0x94, 0xc0],                         // sete al
    &[0x48, 0x0f, 0x44, 0xc3],                   // cmove rax, rbx
    &[0x48, 0x0f, 0x4c, 0xc3],                   // cmovl rax, rbx
    &[0x50],                                     // push rax
    &[0x58],                                     // pop rax
    &[0x48, 0x39, 0xd8, 0x74, 0x00],             // cmp rax, rbx; je (side exit)
    &[0xf0, 0x48, 0x01, 0x03],                   // lock add [rbx], rax
    &[0xf0, 0x48, 0xff, 0x03],                   // lock inc qword [rbx]
    &[0xf0, 0x83, 0x0c, 0x24, 0x00],             // lock or dword [rsp], 0
    &[0x48, 0x87, 0x03],                         // xchg [rbx], rax
    &[0xf0, 0x48, 0x0f, 0xc1, 0x03],             // lock xadd [rbx], rax
    &[0xf0, 0x48, 0x0f, 0xb1, 0x0b],             // lock cmpxchg [rbx], rcx
    &[0x0f, 0xae, 0xf0],                         // mfence
    &[0xf3, 0x0f, 0x58, 0xc1],                   // addss xmm0, xmm1
    &[0xf2, 0x0f, 0x58, 0xc1],                   // addsd xmm0, xmm1
    &[0xf2, 0x0f, 0x5e, 0x03],                   // divsd xmm0, [rbx]
    &[0xf2, 0x0f, 0x5d, 0xc1],                   // minsd xmm0, xmm1
    &[0xf3, 0x0f, 0x51, 0xc1],                   // sqrtss xmm0, xmm1
    &[0xf3, 0x0f, 0x5a, 0xc1],                   // cvtss2sd xmm0, xmm1
    &[0xf2, 0x48, 0x0f, 0x2a, 0xc0],             // cvtsi2sd xmm0, rax
    &[0xf2, 0x0f, 0x2c, 0xc0],                   // cvttsd2si eax, xmm0
    &[0x0f, 0x2f, 0xc1],                         // comiss xmm0, xmm1
    &[0x66, 0x0f, 0x2e, 0xc1, 0x7a, 0x00],       // ucomisd xmm0, xmm1; jp
    &[0xf3, 0x0f, 0xc2, 0xc1, 0x01],             // cmpltss xmm0, xmm1
    &[0xf3, 0x0f, 0xc2, 0xc1, 0x05],             // cmpnltss xmm0, xmm1
    &[0x0f, 0x59, 0xc1],                         // mulps xmm0, xmm1
    &[0x66, 0x0f, 0xc2, 0xc1, 0x03],             // cmpunordpd xmm0, xmm1
    &[0x66, 0x0f, 0x5b, 0xc1],                   // cvtps2dq xmm0, xmm1
    &[0xf3, 0x0f, 0xe6, 0xc1],                   // cvtdq2pd xmm0, xmm1
    &[0x0f, 0xc6, 0xc1, 0x1b],                   // shufps xmm0, xmm1, 0x1b
    &[0x66, 0x0f, 0x70, 0xc1, 0x4e],             // pshufd xmm0, xmm1, 0x4e
    &[0x66, 0x0f, 0x60, 0xc1],                   // punpcklbw xmm0, xmm1
    &[0x66, 0x0f, 0x63, 0xc1],                   // packsswb xmm0, xmm1
    &[0x66, 0x0f, 0xf5, 0xc1],                   // pmaddwd xmm0, xmm1
    &[0x66, 0x0f, 0xe5, 0xc1],                   // pmulhw xmm0, xmm1
    &[0x66, 0x0f, 0x72, 0xf0, 0x05],             // pslld xmm0, 5
    &[0x66, 0x0f, 0xf2, 0xc1],                   // pslld xmm0, xmm1
    &[0x66, 0x0f, 0x73, 0xf8, 0x04],             // pslldq xmm0, 4
    &[0x66, 0x0f, 0xd7, 0xc0],                   // pmovmskb eax, xmm0
    &[0x0f, 0x12, 0xc1],                         // movhlps xmm0, xmm1
];

/// A realistic block: a name and its x86 bytes (translated from the first byte).
pub type Block = (&'static str, &'static [u8]);

/// Hot shapes from game code (census modules, `verify/isa-census`).
/// Calls and returns end a region before them until `call_guest` lands.
pub const BLOCKS: &[Block] = &[
    // add eax,[rcx+rdx*4]; inc rdx; cmp rdx,r8; jl top
    (
        "sum loop body",
        &[
            0x03, 0x04, 0x91, 0x48, 0xff, 0xc2, 0x4c, 0x39, 0xc2, 0x7c, 0xf5,
        ],
    ),
    // mov [rsp+8],rbx; mov [rsp+10h],rsi; push rdi; sub rsp,30h; mov rdi,rcx; mov rsi,rdx; call
    (
        "MSVC prologue",
        &[
            0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xec,
            0x30, 0x48, 0x89, 0xcf, 0x48, 0x89, 0xd6, 0xe8, 0x00, 0x10, 0x00, 0x00,
        ],
    ),
    // mov rbx,[rsp+40h]; mov rsi,[rsp+48h]; add rsp,30h; pop rdi; ret
    (
        "MSVC epilogue",
        &[
            0x48, 0x8b, 0x5c, 0x24, 0x40, 0x48, 0x8b, 0x74, 0x24, 0x48, 0x48, 0x83, 0xc4, 0x30,
            0x5f, 0xc3,
        ],
    ),
    // cmp ecx,7; ja default; mov eax,ecx; lea rdx,[rip+1000h];
    // mov ecx,[rdx+rax*4+2000h]; add rcx,rdx; jmp rcx
    (
        "switch jump table",
        &[
            0x83, 0xf9, 0x07, 0x77, 0x15, 0x89, 0xc8, 0x48, 0x8d, 0x15, 0x00, 0x10, 0x00, 0x00,
            0x8b, 0x8c, 0x82, 0x00, 0x20, 0x00, 0x00, 0x48, 0x01, 0xd1, 0xff, 0xe1,
        ],
    ),
    // movdqu xmm0,[rdx+rax]; movdqu [rcx+rax],xmm0; add rax,10h; cmp rax,r8; jb top
    (
        "memcpy loop",
        &[
            0xf3, 0x0f, 0x6f, 0x04, 0x02, 0xf3, 0x0f, 0x7f, 0x04, 0x01, 0x48, 0x83, 0xc0, 0x10,
            0x4c, 0x39, 0xc0, 0x72, 0xed,
        ],
    ),
    // mov rax,[rcx]; mov rdx,rbx; mov r8d,1; mov rax,[rax+18h]; call rax
    (
        "vtable call setup",
        &[
            0x48, 0x8b, 0x01, 0x48, 0x89, 0xda, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x48, 0x8b,
            0x40, 0x18, 0xff, 0xd0,
        ],
    ),
    // movaps xmm0,[rcx]; mulps xmm0,[rdx]; (movaps xmm1,xmm0; shufps xmm1,xmm0,k;
    // addps xmm0,xmm1) × 2; movss [r8],xmm0
    (
        "SSE dot product",
        &[
            0x0f, 0x28, 0x01, 0x0f, 0x59, 0x02, 0x0f, 0x28, 0xc8, 0x0f, 0xc6, 0xc8, 0x4e, 0x0f,
            0x58, 0xc1, 0x0f, 0x28, 0xc8, 0x0f, 0xc6, 0xc8, 0xb1, 0x0f, 0x58, 0xc1, 0xf3, 0x41,
            0x0f, 0x11, 0x00,
        ],
    ),
    // cvtsi2ss xmm0,eax; mulss xmm0,[rip+100h]; addss xmm0,xmm1; comiss xmm0,xmm2; jbe
    (
        "scalar float compare",
        &[
            0xf3, 0x0f, 0x2a, 0xc0, 0xf3, 0x0f, 0x59, 0x05, 0x00, 0x01, 0x00, 0x00, 0xf3, 0x0f,
            0x58, 0xc1, 0x0f, 0x2f, 0xc2, 0x76, 0x00,
        ],
    ),
    // movzx eax,byte [rcx+rdx]; inc rdx; test al,al; jne top
    (
        "strlen loop",
        &[
            0x0f, 0xb6, 0x04, 0x11, 0x48, 0xff, 0xc2, 0x84, 0xc0, 0x75, 0xf5,
        ],
    ),
    // mov eax,[rcx+10h]; cmp eax,[rcx+14h]; jae full; lea edx,[rax+1];
    // mov [rcx+10h],edx; mov rax,[rcx+8]; mov [rax+rdx*8],r8
    (
        "vector push_back",
        &[
            0x8b, 0x41, 0x10, 0x3b, 0x41, 0x14, 0x73, 0x0e, 0x8d, 0x50, 0x01, 0x89, 0x51, 0x10,
            0x48, 0x8b, 0x41, 0x08, 0x4c, 0x89, 0x04, 0xd0,
        ],
    ),
    // mov eax,-1; lock xadd [rcx+8],eax; cmp eax,1; jne
    (
        "refcount release",
        &[
            0xb8, 0xff, 0xff, 0xff, 0xff, 0xf0, 0x0f, 0xc1, 0x41, 0x08, 0x83, 0xf8, 0x01, 0x75,
            0x00,
        ],
    ),
];

/// Snapshot text for the realistic blocks and their total host instructions
/// (main path, side exits and exit stubs; fault-recovery stubs are listed
/// but not counted: they only run when an access faults).
pub fn blocks_snapshot(blocks: &[Block]) -> (String, usize) {
    blocks_snapshot_with_target_flags(blocks, &|_| armor_core::ir::FlagSet::ALL)
}

/// [`blocks_snapshot`], supplying a cross-region `entry_flags_live` callback
/// (`target_flags`) for direct exits outside the block's own bytes.
pub fn blocks_snapshot_with_target_flags(
    blocks: &[Block],
    target_flags: &dyn Fn(u64) -> armor_core::ir::FlagSet,
) -> (String, usize) {
    let mut s = String::from(
        "# Realistic blocks: whole regions (exit stubs included, fault stubs counted apart), default Options.\n\
         # Budget in budget.txt; it may only go down.\n\n",
    );
    let mut scratch = armor_core::Scratch::new();
    let ctx = armor_core::CompileCtx {
        target_flags,
        fetch_span: None,
        read_ro: None,
        is_compiled: None,
    };
    let mut total = 0;
    for (name, code) in blocks {
        match armor_core::translate_probed_with(
            &mut scratch,
            code,
            PC,
            &Options::default(),
            &|_| false,
            &armor_core::policy::PolicyHints::EMPTY,
            &ctx,
            &mut |_| {},
        ) {
            Ok(c) => {
                // Fault-recovery stubs are cold and come last.
                let hot = c.faults.iter().map(|f| f.1 as usize).min();
                let hot = hot.unwrap_or(c.code.len());
                let words: Vec<u32> = c.code[..hot]
                    .chunks(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect();
                total += words.len();
                s += &format!(
                    "{name}: {} | {} guest → {} host insts (+{} in fault stubs) | {} spill accesses\n",
                    x86_text(&code[..c.guest_len as usize]),
                    c.guest_insts,
                    words.len(),
                    (c.code.len() - hot) / 4,
                    c.spills
                );
                if let Some(lines) = disassemble(&words) {
                    for l in lines {
                        s += &format!("    {l}\n");
                    }
                }
            }
            Err(e) => s += &format!("{name}: error {e:?}\n"),
        }
    }
    s += &format!("\ntotal {total} host insts over {} blocks\n", blocks.len());
    (s, total)
}
