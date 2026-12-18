//! Whole-function `.pdata` frame proofs (`armor-pdata`) on the real
//! `tb.exe` `w_fp64` (n-body, `body b[5]` on the stack): correctness under
//! every policy and the Strict / Proven / Proven + frame-proof benchmark.
//!
//! Skips (passes) unless `ARMOR_TB_DIR` holds the transbench `win-x86_64/tb.exe`.

use super::*;
use armor_core::policy::{AddrRange, Policy, PolicyHints};
use armor_runtime::hints::{ModuleHints, parse_pe_hints};
use std::time::Instant;

const W_FP64: u64 = 0x1_4001_2150;
const W_FP64_INNER: u64 = 0x1_4001_2400;
const MEMCPY_THUNK: u64 = 0x1_4004_efb0;
/// Header slack for the guest `memcpy` stub and the return sentinel.
const STUB: u64 = 0x1_4000_0800;
const END: u64 = 0x1_4000_0900;
const STACK: usize = 1 << 20;
const RAX: usize = 0;

/// `w_fp64` from `tools/bench/transbench/src/w_fp.c`, natively (same op order;
/// constants verbatim from the C source).
#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn w_fp64_native(n: i32) -> u64 {
    let pi = 3.141592653589793f64;
    let sm = 4.0 * pi * pi;
    let dpy = 365.24;
    #[rustfmt::skip]
    let mut b: [[f64; 7]; 5] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sm],
        [4.84143144246472090e+00, -1.16032004402742839e+00, -1.03622044471123109e-01, 1.66007664274403694e-03 * dpy,
         7.69901118419740425e-03 * dpy, -6.90460016972063023e-05 * dpy, 9.54791938424326609e-04 * sm],
        [8.34336671824457987e+00, 4.12479856412430479e+00, -4.03523417114321381e-01, -2.76742510726862411e-03 * dpy,
         4.99852801234917238e-03 * dpy, 2.30417297573763929e-05 * dpy, 2.85885980666130812e-04 * sm],
        [1.28943695621391310e+01, -1.51111514016986312e+01, -2.23307578892655734e-01, 2.96460137564761618e-03 * dpy,
         2.37847173959480950e-03 * dpy, -2.96589568540237556e-05 * dpy, 4.36624404335156298e-05 * sm],
        [1.53796971148509165e+01, -2.59193146099879641e+01, 1.79258772950371181e-01, 2.68067772490389322e-03 * dpy,
         1.62824170038242295e-03 * dpy, -9.51592254519715870e-05 * dpy, 5.15138902046611451e-05 * sm],
    ];
    let dt = 0.01;
    for _ in 0..(n.wrapping_mul(1_000_000)) {
        for i in 0..5 {
            for j in i + 1..5 {
                let (dx, dy, dz) = (b[i][0] - b[j][0], b[i][1] - b[j][1], b[i][2] - b[j][2]);
                let d2 = dx * dx + dy * dy + dz * dz;
                let mag = dt / (d2 * d2.sqrt());
                let (mi, mj) = (b[i][6], b[j][6]);
                b[i][3] -= dx * mj * mag;
                b[i][4] -= dy * mj * mag;
                b[i][5] -= dz * mj * mag;
                b[j][3] += dx * mi * mag;
                b[j][4] += dy * mi * mag;
                b[j][5] += dz * mi * mag;
            }
        }
        for body in &mut b {
            body[0] += dt * body[3];
            body[1] += dt * body[4];
            body[2] += dt * body[5];
        }
    }
    let mix = |mut h: u64, v: u64| {
        for k in 0..8 {
            h ^= (v >> (k * 8)) & 0xff;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for body in &b {
        h = mix(h, body[0].to_bits());
        h = mix(h, body[5].to_bits());
    }
    h
}

/// Guest x86 `memcpy(rcx, rdx, r8) -> rax` (Win64; `rdi`/`rsi` preserved).
#[rustfmt::skip]
const MEMCPY_STUB: [u8; 19] = [
    0x57, 0x56,             // push rdi; push rsi
    0x48, 0x89, 0xc8,       // mov rax, rcx
    0x48, 0x89, 0xcf,       // mov rdi, rcx
    0x48, 0x89, 0xd6,       // mov rsi, rdx
    0x4c, 0x89, 0xc1,       // mov rcx, r8
    0xf3, 0xa4,             // rep movsb
    0x5e, 0x5f, 0xc3,       // pop rsi; pop rdi; ret
];

/// (ldapur-family, stlur-family, `dmb`) words in `code`.
fn tso_census(code: &[u8]) -> (usize, usize, usize) {
    let mut n = (0, 0, 0);
    for w in code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
    {
        if w & 0x3f20_0c00 == 0x1900_0000 {
            match (w >> 22) & 3 {
                0 => n.1 += 1,
                1 => n.0 += 1,
                _ => {}
            }
        }
        // ldapr / ldar / stlr / ldaxr families (acquire-release exclusive class).
        if w & 0x3f00_0000 == 0x0800_0000 && (w >> 15) & 1 == 1 {
            if (w >> 22) & 1 == 1 {
                n.0 += 1;
            } else {
                n.1 += 1;
            }
        }
        // ldapr (RCpc load).
        n.0 += usize::from(w & 0x3fff_fc00 == 0x38bf_c000);
        n.2 += usize::from(w & 0xffff_f0ff == 0xd503_30bf);
    }
    n
}

#[test]
fn pdata_wfp64_frame_proofs_correct_and_bench() {
    use core::sync::atomic::Ordering::Relaxed;
    let Some(dir) = std::env::var_os("ARMOR_TB_DIR") else {
        eprintln!("skip: set ARMOR_TB_DIR to the transbench bin dir");
        return;
    };
    let tb_exe = std::path::Path::new(&dir).join("win-x86_64/tb.exe");
    let Ok(file) = std::fs::read(&tb_exe) else {
        eprintln!("skip: {} missing", tb_exe.display());
        return;
    };
    let base = armor_pdata::image_base(&file).unwrap();
    assert_eq!(base, 0x1_4000_0000);
    let mut image = armor_pdata::map_file(&file).unwrap();

    // 1. Analyse w_fp64 (and time it) on the pristine image.
    let img = armor_pdata::Image::parse(base, &image).unwrap();
    let f = img.function_at(W_FP64).unwrap().clone();
    let cfg = armor_pdata::Config::default();
    let t0 = Instant::now();
    let rep = armor_pdata::analyze_function(&img, &f, &cfg);
    let analyze_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(rep.status, armor_pdata::Status::Private, "{rep:?}");
    let frame_ranges = armor_pdata::to_ranges(&rep.exact);
    let derived_ranges = armor_pdata::to_ranges(&rep.derived);
    // The whole inner j-loop (b[j] via rdi, b[i] via r11) is proven.
    for pc in [
        0x1_4001_2405u64,
        0x1_4001_240b,
        0x1_4001_240f,
        0x1_4001_249d,
        0x1_4001_24c2,
        0x1_4001_24ce,
    ] {
        assert!(derived_ranges.iter().any(|r| r.contains(pc)), "{pc:#x}");
    }
    eprintln!(
        "w_fp64 .pdata analysis: {:?}, {} insts, {} exact + {} derived proven of {} frame insts, frame {:#x} B, {analyze_us:.1} µs",
        rep.status,
        rep.insts,
        rep.exact.len(),
        rep.derived.len(),
        rep.frame_insts,
        -rep.frame_lo
    );
    drop(img);

    // 2. Guest image at its preferred base, with an x86 memcpy behind the
    //    import thunk, and a stack above it.
    let stub_off = (STUB - base) as usize;
    image[stub_off..stub_off + MEMCPY_STUB.len()].copy_from_slice(&MEMCPY_STUB);
    let thunk = (MEMCPY_THUNK - base) as usize;
    let rel = (STUB as i64 - (MEMCPY_THUNK as i64 + 5)) as i32;
    image[thunk] = 0xe9;
    image[thunk + 1..thunk + 5].copy_from_slice(&rel.to_le_bytes());
    let img_len = image.len();
    let ro = {
        let read = |a: u64, buf: &mut [u8]| {
            let Some(off) = a.checked_sub(base).map(|o| o as usize) else {
                return false;
            };
            match image.get(off..off + buf.len()) {
                Some(s) => {
                    buf.copy_from_slice(s);
                    true
                }
                None => false,
            }
        };
        parse_pe_hints(base, read).unwrap().readonly_ranges
    };

    let _g = lock();
    let mut mapping = match host::Mapping::new(base, img_len + STACK) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("skip: {e}");
            return;
        }
    };
    mapping.bytes_mut()[..img_len].copy_from_slice(&image);
    let (mem_lo, mem_hi) = (mapping.base, mapping.base + mapping.len as u64);
    let stack_top = (mem_hi - 0x100) & !0xf;
    let fetch = slice_fetch(base, &image);

    #[derive(Clone, Copy, PartialEq)]
    enum Hints {
        None,
        ReadOnly,
        FrameExact,
        FrameAll,
    }
    let run_cfg = |policy: Policy, hints: Hints, n: u64, reps: usize| -> (u64, f64, u64) {
        let opts = Options {
            policy,
            in_region_loops: true,
            fuel_poll: false,
            ..Options::default()
        };
        let mut fl = Armor::with_options(opts).unwrap();
        if hints != Hints::None {
            fl.cache.add_pe_hints(ModuleHints {
                base,
                end: base + img_len as u64,
                readonly_ranges: ro.clone(),
                frame_ranges: if hints == Hints::ReadOnly {
                    vec![]
                } else {
                    frame_ranges.clone()
                },
                frame_derived_ranges: if hints == Hints::FrameAll {
                    derived_ranges.clone()
                } else {
                    vec![]
                },
                ..ModuleHints::default()
            });
        }
        let (jit_lo, jit_hi) = fl.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: fl.cache.glue().trap,
            index: fl.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*fl.cache,
        });
        let mut once = || -> (u64, f64) {
            let t = fl.thread.as_mut().unwrap();
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[1] = n; // rcx = N
            st.gpr[4] = stack_top - 8;
            // SAFETY: `stack_top - 8` lies inside `mapping`, which we own.
            unsafe { ((stack_top - 8) as *mut u64).write(END) };
            st.rip = W_FP64;
            st.fuel = u64::MAX / 2;
            st.mxcsr = 0x1f80;
            st.xmm = [0; 16];
            st.reset_x87();
            st.seg_base = [0, 0];
            load_flags(st, 0x202);
            let t0 = Instant::now();
            let stop = fl.cache.run(t, &fetch, Some(END));
            let dt = t0.elapsed().as_secs_f64();
            assert_eq!(stop, Stop::Done);
            assert_eq!(t.state.gpr[4], stack_top, "balanced stack");
            (t.state.gpr[RAX], dt)
        };
        let (h, _) = once();
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let (h2, dt) = once();
            assert_eq!(h2, h);
            best = best.min(dt);
        }
        (h, best, fl.cache.stats.loops_compiled.load(Relaxed))
    };

    // 3. Correctness: every policy matches the native result.
    let want1 = w_fp64_native(1);
    let configs = [
        ("Strict", Policy::Strict, Hints::None),
        (
            "Proven (region proofs + .rdata)",
            Policy::Proven,
            Hints::ReadOnly,
        ),
        (
            "Proven + .pdata frame slots",
            Policy::Proven,
            Hints::FrameExact,
        ),
        (
            "Proven + .pdata frame slots + derived",
            Policy::Proven,
            Hints::FrameAll,
        ),
    ];
    let (n, reps) = if cfg!(debug_assertions) {
        (1, 1)
    } else {
        (2, 5)
    };
    let want = if n == 1 {
        want1
    } else {
        w_fp64_native(n as i32)
    };
    let mut rows = Vec::new();
    for &(name, p, h) in &configs {
        let (got, secs, loops) = run_cfg(p, h, n, reps);
        assert_eq!(got, want, "{name}: w_fp64 hash");
        rows.push((name, secs, loops));
    }

    // 4. TSO ops in the hot inner-loop region per policy.
    let inner = (W_FP64_INNER - base) as usize;
    let census = |p: Policy, h: Hints| {
        let opts = Options {
            policy: p,
            in_region_loops: true,
            fuel_poll: false,
            ..Options::default()
        };
        let none: &[AddrRange] = &[];
        let hints = PolicyHints {
            readonly_ranges: if h == Hints::None { none } else { &ro },
            frame_ranges: if matches!(h, Hints::FrameExact | Hints::FrameAll) {
                &frame_ranges
            } else {
                none
            },
            frame_derived_ranges: if h == Hints::FrameAll {
                &derived_ranges
            } else {
                none
            },
            ..PolicyHints::EMPTY
        };
        let c = armor_core::translate_with_hints(
            &image[inner..inner + 0x400],
            W_FP64_INNER,
            &opts,
            &|_| false,
            &hints,
        )
        .unwrap();
        (tso_census(&c.code), c.relaxed.len(), c.code.len() / 4)
    };
    let base_secs = rows[0].1;
    eprintln!(
        "| Policy | w_fp64(N={n}) best of {reps} | vs Strict | vs Proven | loops | inner region: ldapur/ldapr, stlur/stlr, dmb | relaxed | words |"
    );
    eprintln!("|---|---:|---:|---:|---:|---|---:|---:|");
    for (k, &(name, secs, loops)) in rows.iter().enumerate() {
        let ((ld, st, dmb), relaxed, words) = census(configs[k].1, configs[k].2);
        eprintln!(
            "| {name} | {:.1} ms | {:.2}× | {:.2}× | {loops} | {ld} / {st} / {dmb} | {relaxed} | {words} |",
            secs * 1e3,
            base_secs / secs,
            rows[1].1 / secs,
        );
    }
    let t0 = Instant::now();
    let native = w_fp64_native(std::hint::black_box(n as i32));
    eprintln!(
        "native arm64 Rust replica: {:.1} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(native, want);
    // The frame proofs must remove every ordered access from the hot loop.
    let ((ld, st, _), _, _) = census(Policy::Proven, Hints::FrameAll);
    assert_eq!((ld, st), (0, 0), "hot n-body loop must be fully relaxed");
}
