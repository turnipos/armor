//! Compile-throughput corpus for `armor_core::translate` (docs/BENCHMARKS.md).
//!
//! Inputs come from four places: hand-written game shapes (`data/hand.txt`),
//! the code-size corpora (`armor_codegen::{CASES, BLOCKS}`), and difffuzz
//! cases (`data/fuzz.txt`, `difffuzz corpus`). Each input belongs to one
//! bench mix. The golden test (`tests/golden.rs`) translates every input
//! under several [`configs`] and pins a hash of the whole `Compiled` (or the
//! error), so compile-speed work can prove it emits bit-identical code.

use armor_core::policy::{AddrRange, Policy, PolicyHints};
use armor_core::{Features, Mode, Options};
use iced_x86::{Decoder, DecoderOptions, FlowControl};

pub const PC: u64 = 0x80_0000_0000;

/// Bench mix an input belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Mix {
    /// 1–4 guest instructions (JIT stubs, thunks, `transbench jit`).
    TinyJit,
    /// 10–64 instructions with branches, calls, loads, stores.
    MediumBranch,
    /// Self-loop regions starting at the loop top.
    InnerLoop,
    /// SSE/AVX2/FMA/x87-heavy blocks.
    AvxFp,
}

impl Mix {
    pub const ALL: [Mix; 4] = [Mix::TinyJit, Mix::MediumBranch, Mix::InnerLoop, Mix::AvxFp];

    pub fn name(self) -> &'static str {
        match self {
            Mix::TinyJit => "tiny_jit",
            Mix::MediumBranch => "medium_branch",
            Mix::InnerLoop => "inner_loop",
            Mix::AvxFp => "avx_fp",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Input {
    pub id: String,
    pub code: Vec<u8>,
    pub mix: Mix,
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

/// Byte length of the first `n` instructions of `code`.
fn prefix_len(code: &[u8], n: usize) -> usize {
    Decoder::with_ip(64, code, PC, DecoderOptions::NONE)
        .into_iter()
        .take(n)
        .map(|i| i.len())
        .sum()
}

/// Offset of the target of the first backward branch in `code` (a loop top).
fn loop_top(code: &[u8]) -> Option<usize> {
    Decoder::with_ip(64, code, PC, DecoderOptions::NONE)
        .into_iter()
        .find(|i| {
            i.flow_control() == FlowControl::ConditionalBranch && i.near_branch_target() <= i.ip()
        })
        .map(|i| (i.near_branch_target() - PC) as usize)
        .filter(|&o| o < code.len())
}

/// Every corpus input, in a fixed order.
pub fn corpus() -> Vec<Input> {
    let mut v = Vec::new();
    for l in include_str!("../data/hand.txt").lines() {
        if l.starts_with('#') || l.is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split('|').collect();
        let mix = match f[0] {
            "tiny" => Mix::TinyJit,
            "loop" => Mix::InnerLoop,
            "fp" => Mix::AvxFp,
            k => panic!("hand.txt: unknown kind {k}"),
        };
        v.push(Input {
            id: format!("hand:{}", f[1]),
            code: unhex(f[3]),
            mix,
        });
    }
    for (i, c) in armor_codegen::CASES.iter().enumerate() {
        v.push(Input {
            id: format!("case:{i}"),
            code: c.to_vec(),
            mix: Mix::TinyJit,
        });
    }
    for (name, c) in armor_codegen::BLOCKS {
        let mix = if loop_top(c) == Some(0) {
            Mix::InnerLoop
        } else {
            Mix::MediumBranch
        };
        v.push(Input {
            id: format!("block:{name}"),
            code: c.to_vec(),
            mix,
        });
    }
    for l in include_str!("../data/fuzz.txt").lines() {
        let f: Vec<&str> = l.split(' ').collect();
        let (set, idx, code) = (f[0], f[1], unhex(f[2]));
        let mix = match set {
            "float-scalar" | "float-packed" | "sse-int" | "sse2-int" | "sse4" | "sse42" | "rcp"
            | "round" | "mxcsr" => Mix::AvxFp,
            _ => Mix::MediumBranch,
        };
        let id = format!("fuzz:{set}:{idx}");
        if let Some(top) = loop_top(&code).filter(|&t| t > 0) {
            v.push(Input {
                id: format!("{id}:top"),
                code: code[top..].to_vec(),
                mix: Mix::InnerLoop,
            });
        }
        // Tiny prefixes of the long cases: 1-4 instructions.
        if idx.parse::<u64>().unwrap() >= 1000 {
            let n = 1 + idx.parse::<usize>().unwrap() % 4;
            let len = prefix_len(&code, n);
            v.push(Input {
                id: format!("{id}:tiny{n}"),
                code: code[..len].to_vec(),
                mix: Mix::TinyJit,
            });
        }
        v.push(Input { id, code, mix });
    }
    v
}

/// Read-only data and metadata ranges the production config passes to `Policy::Proven`.
pub static READONLY: [AddrRange; 1] = [AddrRange::new(PC, PC + 0x10000)];
pub static METADATA: [AddrRange; 1] = [AddrRange::new(PC + 0x10, PC + 0x30)];

pub fn hints() -> PolicyHints<'static> {
    PolicyHints {
        readonly_ranges: &READONLY,
        metadata_ranges: &METADATA,
        ..PolicyHints::EMPTY
    }
}

/// What `armor-arm64ec` ships: Proven TSO, in-region loops, inline caches,
/// AVX, no fuel polling.
pub fn production() -> Options {
    Options {
        policy: Policy::Proven,
        fuel_poll: false,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    }
}

/// A golden configuration: options, hints and whether every third pc is split.
#[derive(Debug)]
pub struct Config {
    pub name: &'static str,
    pub opts: Options,
    pub hints: bool,
    pub split: bool,
}

/// The option sets the golden test translates every input under.
pub fn configs() -> Vec<Config> {
    let prod = production();
    vec![
        Config {
            name: "default",
            opts: Options::default(),
            hints: false,
            split: false,
        },
        Config {
            name: "production",
            opts: prod,
            hints: true,
            split: false,
        },
        Config {
            name: "strict-loops",
            opts: Options {
                policy: Policy::Strict,
                fuel_poll: true,
                ..prod
            },
            hints: false,
            split: false,
        },
        Config {
            name: "baseline-denormal-split",
            opts: Options {
                features: Features::BASELINE,
                denormal_flag: true,
                mxcsr_masks: 0x3d,
                avx: true,
                ..Options::default()
            },
            hints: false,
            split: true,
        },
        Config {
            name: "short-unsound",
            opts: Options {
                max_insts: 3,
                policy: Policy::UnsoundPlain,
                ..prod
            },
            hints: false,
            split: false,
        },
        Config {
            name: "i386",
            opts: Options {
                mode: Mode::X86,
                ..Options::default()
            },
            hints: false,
            split: false,
        },
        // What the runtime compiles: x87 slots pinned in `v8..v15` for a
        // known entry `TOP` (7: one value pushed after `fninit`).
        Config {
            name: "i386-pinned",
            opts: Options {
                mode: Mode::X86,
                x87_top: Some(7),
                in_region_loops: true,
                ..prod
            },
            hints: false,
            split: false,
        },
    ]
}

/// Translate `code` at [`PC`] under `c`, in `scratch`'s buffers if given.
pub fn translate(
    code: &[u8],
    c: &Config,
    scratch: Option<&mut armor_core::Scratch>,
) -> Result<armor_core::backend::Compiled, armor_core::Error> {
    let split = |pc: u64| c.split && (pc - PC).is_multiple_of(3);
    let h = if c.hints { hints() } else { PolicyHints::EMPTY };
    match scratch {
        Some(s) => armor_core::translate_with_scratch(s, code, PC, &c.opts, &split, &h),
        None => armor_core::translate_with_hints(code, PC, &c.opts, &split, &h),
    }
}

/// FNV-1a over the full `Debug` text of a translation result: every field
/// of `Compiled` (code bytes, exits, IC sites, pcs, faults, relaxed, spills…)
/// or the error.
pub fn fingerprint<T: std::fmt::Debug>(r: &T) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in format!("{r:?}").bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Guest bytes handed to one PE region translation.
pub const MAX_GUEST: usize = 1024;

/// A PE image mapped at its RVAs (`--pe`, `examples/hotcold.rs`).
#[derive(Debug)]
pub struct Pe {
    pub base: u64,
    pub image: Vec<u8>,
    pub pe64: bool,
    /// Executable sections, image offsets.
    pub text: Vec<(usize, usize)>,
}

fn u16_at(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}

fn u32_at(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize
}

/// Map the PE at `path` (headers and sections at their RVAs).
pub fn load_pe(path: &str) -> Pe {
    let f = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let pe = u32_at(&f, 0x3c);
    let nsec = u16_at(&f, pe + 6);
    let opt = pe + 24;
    let pe64 = u16_at(&f, opt) == 0x20b;
    let base = if pe64 {
        u64::from_le_bytes(f[opt + 24..opt + 32].try_into().unwrap())
    } else {
        u32_at(&f, opt + 28) as u64
    };
    let mut image = vec![0u8; u32_at(&f, opt + 56)];
    // Headers too, as the loader maps them (`armor-pdata` parses them).
    let hdr = u32_at(&f, opt + 60).min(image.len()).min(f.len());
    image[..hdr].copy_from_slice(&f[..hdr]);
    let sec = opt + u16_at(&f, pe + 20);
    let mut text = Vec::new();
    for k in 0..nsec {
        let s = sec + 40 * k;
        let (vsize, rva, rsize, raw) = (
            u32_at(&f, s + 8),
            u32_at(&f, s + 12),
            u32_at(&f, s + 16),
            u32_at(&f, s + 20),
        );
        let n = rsize.min(vsize.max(rsize)).min(f.len().saturating_sub(raw));
        let n = n.min(image.len().saturating_sub(rva));
        image[rva..rva + n].copy_from_slice(&f[raw..raw + n]);
        if u32_at(&f, s + 36) & 0x2000_0000 != 0 {
            text.push((rva, rva + vsize.max(rsize).min(image.len() - rva)));
        }
    }
    Pe {
        base,
        image,
        pe64,
        text,
    }
}

/// (loop heads, other branch targets) inside the executable sections:
/// region starts a game compiles on a cold run.
pub fn pe_starts(pe: &Pe) -> (Vec<usize>, Vec<usize>) {
    let bits = if pe.pe64 { 64 } else { 32 };
    let in_text = |a: u64| {
        a.checked_sub(pe.base)
            .map(|o| o as usize)
            .filter(|&o| pe.text.iter().any(|&(lo, hi)| (lo..hi).contains(&o)))
    };
    let (mut loops, mut other) = (Vec::new(), Vec::new());
    for &(lo, hi) in &pe.text {
        let mut d = Decoder::with_ip(
            bits,
            &pe.image[lo..hi],
            pe.base + lo as u64,
            DecoderOptions::NONE,
        );
        for i in &mut d {
            let fc = i.flow_control();
            if !matches!(
                fc,
                FlowControl::ConditionalBranch
                    | FlowControl::UnconditionalBranch
                    | FlowControl::Call
            ) {
                continue;
            }
            let Some(t) = in_text(i.near_branch_target()) else {
                continue;
            };
            if fc == FlowControl::ConditionalBranch && i.near_branch_target() <= i.ip() {
                loops.push(t);
            } else {
                other.push(t);
            }
        }
    }
    for v in [&mut loops, &mut other] {
        v.sort_unstable();
        v.dedup();
    }
    other.retain(|t| loops.binary_search(t).is_err());
    (loops, other)
}

/// What the WoW64 DLL compiles 32-bit code with on a baseline host
/// (`armor-wow64` `engine::x86_options`): `Features::BASELINE` (no AFP), Proven TSO, relaxed vector TSO,
/// loops, IC, inline L1, the 4 GiB wrap guard, no inline RAS, and x87 slots
/// pinned for an empty stack (`TOP` 0).
pub fn baseline_wow64() -> Options {
    Options {
        mode: Mode::X86,
        features: Features::BASELINE,
        relax_vector_tso: true,
        inline_l1_indirect: true,
        wrap_guard: true,
        x87_top: Some(0),
        avx: false,
        ..production()
    }
}

/// The ARM64EC DLL's 64-bit options (`production` + inline L1 + inline RAS).
pub fn arm64ec() -> Options {
    Options {
        inline_l1_indirect: true,
        inline_ras: true,
        ..production()
    }
}
