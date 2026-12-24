//! Hot loops on byte-checked (Checked, §4.1) pages: the `hooked_ntdll` /
//! packer pattern. A driver rewrites the immediate of a small function on
//! an RW page before every call (`memcpy(code + 1, &n, 4)`), then calls it;
//! the function sums `n..1` in a tight loop. The writes promote the page to
//! Checked after a few faults; from then on every pass of the inner loop
//! must still see the newest immediate and never run stale code.
//!
//! `cargo test --release -p armor-exec --test checked_loop -- --nocapture`
//! prints ns per inner iteration and the cache counters.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop};
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

/// macOS arm64 pages.
const PS: usize = 16 << 10;
const STOP: u64 = 0x7_0000;

/// A private RW mapping, unmapped on drop.
struct Mem {
    base: u64,
    len: usize,
}

impl Mem {
    fn new(len: usize) -> Mem {
        // SAFETY: a fresh private anonymous mapping.
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(p as isize, -1);
        Mem {
            base: p as u64,
            len,
        }
    }

    fn put(&self, off: u64, bytes: &[u8]) {
        assert!(off as usize + bytes.len() <= self.len);
        // SAFETY: inside the mapping, still writable (nothing translated yet).
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.base + off) as *mut u8,
                bytes.len(),
            )
        };
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: the mapping from `new`; nothing runs from it any more.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

// Page 0: the rewritten function(s). Page 1: drivers. Page 2: data.
const SUM: u64 = 0;
const SUM2: u64 = 0x100;
const DRIVER: u64 = PS as u64;
const SPIN: u64 = PS as u64 + 0x100;
const PATCHER: u64 = PS as u64 + 0x200;
const FLAG: u64 = 2 * PS as u64;

/// `mov ecx, imm32; xor eax, eax; 1: add rax, rcx; dec ecx; jnz 1b; ret`:
/// n(n+1)/2 for the immediate n (`hooked_ntdll`'s loop).
const LOOP: [u8; 15] = [
    0xb9, 0, 0, 0, 0, 0x31, 0xc0, 0x48, 0x01, 0xc8, 0xff, 0xc9, 0x75, 0xf9, 0xc3,
];

/// The same sum with the loop body split by a forward branch, so it spans
/// two regions (no in-region loop): `mov ecx, imm32; xor eax, eax;
/// 1: add rax, rcx; test cl, 1; jz 2f; add rax, 0; 2: dec ecx; jnz 1b; ret`.
const LOOP2: [u8; 24] = [
    0xb9, 0, 0, 0, 0, // mov ecx, imm32
    0x31, 0xc0, // xor eax, eax
    0x48, 0x01, 0xc8, // 1: add rax, rcx
    0xf6, 0xc1, 0x01, // test cl, 1
    0x74, 0x04, // jz 2f
    0x48, 0x83, 0xc0, 0x00, // add rax, 0
    0xff, 0xc9, // 2: dec ecx
    0x75, 0xf0, // jnz 1b
    0xc3, // ret
];

/// `outer: mov [rdi + 1], esi; call rdi; add r8, rax; add esi, 7;
/// dec r9d; jnz outer; ret`: rewrite the callee's immediate, call it, sum.
const DRIVE: [u8; 17] = [
    0x89, 0x77, 0x01, // mov [rdi + 1], esi
    0xff, 0xd7, // call rdi
    0x49, 0x01, 0xc0, // add r8, rax
    0x83, 0xc6, 0x07, // add esi, 7
    0x41, 0xff, 0xc9, // dec r9d
    0x75, 0xf0, // jnz outer
    0xc3, // ret
];

fn fetcher(m: &Mem) -> impl Fn(u64, &mut [u8]) -> usize + Sync + '_ {
    move |pc: u64, buf: &mut [u8]| {
        let (lo, hi) = (m.base, m.base + 2 * PS as u64);
        if pc < lo || pc >= hi {
            return 0;
        }
        let n = (hi - pc).min(buf.len() as u64) as usize;
        // SAFETY: [pc, pc + n) lies inside the mapping, which stays readable.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
        n
    }
}

fn arm(cache: &Cache<MacHost>, m: &Mem) -> fault::Armed {
    fault::install().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: m.base,
        mem_hi: m.base + m.len as u64,
        smc: cache,
    })
}

/// Production options; `checked_inline` as given. The page path for the
/// driver's stores (as `hooked_ntdll`'s native `memcpy`), so the page
/// promotes to Checked after a few calls.
fn config(checked_inline: bool) -> Config {
    Config {
        arena_size: 4 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 8,
        opts: armor_core::Options {
            policy: armor_core::policy::Policy::Proven,
            in_region_loops: true,
            fuel_poll: false,
            inline_ras: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            ..armor_core::Options::default()
        },
        smc: true,
        patch_smc: false,
        check_fuel: false,
        checked_inline,
        ..Config::default()
    }
}

/// `mov ecx, 0x7fffffff; xor eax, eax; 1: inc rax; dec ecx; jnz 1b; ret`:
/// returns its passes; rewriting `dec ecx` (at +10) into `xor ecx, ecx`
/// ends it early.
const COUNT_SPIN: [u8; 15] = [
    0xb9, 0xff, 0xff, 0xff, 0x7f, 0x31, 0xc0, 0x48, 0xff, 0xc0, 0xff, 0xc9, 0x75, 0xf9, 0xc3,
];
const COUNT_SPIN_DEC: u64 = 10;
const FULL: u64 = 0x7fff_ffff;

fn sum_to(n: u64) -> u64 {
    n * (n + 1) / 2
}

/// Run `calls` rewrites + calls of the function at `func` (each sums from
/// `n0 + 7k`). Returns (ns per inner iteration, the cache's stats line).
fn drive(cache: &Cache<MacHost>, m: &Mem, func: u64, calls: u32, n0: u32) -> (f64, String) {
    let fetch = fetcher(m);
    let _armed = arm(cache, m);
    let mut t = cache.attach().unwrap();
    let mut stack = vec![0u64; 512];
    let top = stack.len() - 8;
    stack[top] = STOP;
    t.state.rip = m.base + DRIVER;
    t.state.gpr[4] = &stack[top] as *const u64 as u64;
    t.state.gpr[6] = n0 as u64; // esi
    t.state.gpr[7] = m.base + func; // rdi
    t.state.gpr[8] = 0; // r8
    t.state.gpr[9] = calls as u64; // r9
    t.state.fuel = u64::MAX / 2;
    t.state.mxcsr = 0x1f80;
    let t0 = Instant::now();
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
    let dt = t0.elapsed();
    let want: u64 = (0..calls as u64).map(|k| sum_to(n0 as u64 + 7 * k)).sum();
    assert_eq!(t.state.gpr[8], want, "a call ran a stale immediate");
    let iters: u64 = (0..calls as u64).map(|k| n0 as u64 + 7 * k).sum();
    cache.detach(t);
    (
        dt.as_nanos() as f64 / iters as f64,
        format!("{:?}", cache.stats),
    )
}

fn bench(func: u64, bytes: &[u8], checked_inline: bool, calls: u32, n0: u32) -> (f64, u64, u64) {
    bench_with(func, bytes, config(checked_inline), calls, n0)
}

fn bench_with(func: u64, bytes: &[u8], cfg: Config, calls: u32, n0: u32) -> (f64, u64, u64) {
    let checked_inline = cfg.checked_inline;
    let m = Mem::new(3 * PS);
    m.put(func, bytes);
    m.put(DRIVER, &DRIVE);
    let cache = Cache::new(MacHost::new(), cfg).unwrap();
    let (ns, stats) = drive(&cache, &m, func, calls, n0);
    let checked = cache.stats.checked_pages.load(Relaxed);
    let disp = cache.stats.checked_dispatches.load(Relaxed);
    eprintln!(
        "func={func:#x} checked_inline={checked_inline}: {ns:.2} ns/iter, checked_pages={checked} checked_dispatches={disp}\n  {stats}"
    );
    cache.release_pages(m.base, m.base + m.len as u64);
    (ns, checked, disp)
}

#[test]
fn hot_loop_on_a_checked_page_stays_in_translated_code() {
    let (calls, n0) = (40, 50_000);
    for func in [SUM, SUM2] {
        let bytes: &[u8] = if func == SUM { &LOOP } else { &LOOP2 };
        let (fast, checked, disp) = bench(func, bytes, true, calls, n0);
        assert!(checked >= 1, "the page never went Checked");
        // ~2M inner iterations: only region entries from the dispatcher
        // (calls, mismatches, budget expiries) verify in Rust.
        assert!(disp < 20_000, "{disp} checked dispatches");
        let (slow, _, disp_old) = bench(func, bytes, false, calls, n0);
        assert!(disp_old > 1_000_000, "{disp_old}");
        eprintln!("func={func:#x}: {slow:.2} → {fast:.2} ns/iter");
    }
}

/// `cargo test --release -p armor-exec --test checked_loop -- --ignored --nocapture`:
/// ns per inner iteration, best of 5, for the dispatcher-only Checked path,
/// the inline check without in-region loops (links and L1 only), the
/// default, and the page kept Protected by patch stores (each call's store
/// drops only the `mov ecx` region: the FEX-like baseline).
#[test]
#[ignore]
fn checked_loop_bench() {
    let (calls, n0) = (40, 200_000);
    let best = |f: &dyn Fn() -> f64| (0..5).map(|_| f()).fold(f64::MAX, f64::min);
    println!("| loop | dispatcher only | inline, no loops | inline (default) | Protected |");
    println!("|---|---:|---:|---:|---:|");
    for (func, bytes, name) in [
        (SUM, &LOOP[..], "self-loop"),
        (SUM2, &LOOP2[..], "two blocks"),
    ] {
        let old = best(&|| bench(func, bytes, false, calls, n0).0);
        let no_loops = best(&|| {
            let mut c = config(true);
            c.opts.in_region_loops = false;
            bench_with(func, bytes, c, calls, n0).0
        });
        let new = best(&|| bench(func, bytes, true, calls, n0).0);
        let prot = best(&|| {
            let mut c = config(true);
            c.patch_smc = true;
            c.patch_burst = u32::MAX;
            bench_with(func, bytes, c, calls, n0).0
        });
        println!("| {name} | {old:.2} ns | {no_loops:.2} ns | {new:.2} ns | {prot:.2} ns |");
    }
}

/// A runner hot-rewrites `SUM` until its page is Checked, then calls a
/// loop on the same page that would spin for 2^31 iterations; another guest
/// thread rewrites the loop's `dec ecx` into `xor ecx, ecx`. The runner must
/// see the new bytes from inside its linked / L1 / looped translated code.
#[test]
fn cross_thread_rewrite_reaches_a_checked_spinner() {
    const SPINFN: u64 = 0x200;
    let m = Mem::new(3 * PS);
    m.put(SUM, &LOOP);
    m.put(SPINFN, &COUNT_SPIN);
    // outer: mov [rdi + 1], esi; call rdi; dec r9d; jnz outer; mov byte [rdx], 1;
    //        call rbx; ret
    m.put(
        SPIN,
        &[
            0x89, 0x77, 0x01, // mov [rdi + 1], esi
            0xff, 0xd7, // call rdi
            0x41, 0xff, 0xc9, // dec r9d
            0x75, 0xf6, // jnz outer
            0xc6, 0x02, 0x01, // mov byte [rdx], 1
            0xff, 0xd3, // call rbx
            0xc3, // ret
        ],
    );
    // Patcher: `mov [rdi], si; ret`.
    m.put(PATCHER, &[0x66, 0x89, 0x37, 0xc3]);
    let cache = Cache::new(MacHost::new(), config(true)).unwrap();
    let fetch = fetcher(&m);
    std::thread::scope(|sc| {
        let runner = sc.spawn(|| {
            let _armed = arm(&cache, &m);
            let mut t = cache.attach().unwrap();
            let mut stack = vec![0u64; 512];
            let top = stack.len() - 8;
            stack[top] = STOP;
            t.state.rip = m.base + SPIN;
            t.state.gpr[4] = &stack[top] as *const u64 as u64;
            t.state.gpr[2] = m.base + FLAG; // rdx
            t.state.gpr[3] = m.base + SPINFN; // rbx
            t.state.gpr[6] = 3_000; // esi
            t.state.gpr[7] = m.base + SUM; // rdi
            t.state.gpr[9] = 40; // r9
            t.state.fuel = u64::MAX / 2;
            t.state.mxcsr = 0x1f80;
            let r = cache.run(&mut t, &fetch, Some(STOP));
            let passes = t.state.gpr[0];
            cache.detach(t);
            (r, passes)
        });
        // SAFETY: `FLAG` lies in the mapping; the runner sets it with a guest store.
        let flag = || unsafe { ((m.base + FLAG) as *const u8).read_volatile() };
        let t0 = Instant::now();
        while flag() == 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "runner never reached the spin"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(cache.stats.checked_pages.load(Relaxed) >= 1);
        // Let it settle into the loop (linked, looped or L1).
        std::thread::sleep(Duration::from_millis(50));
        assert!(!runner.is_finished(), "the spin ended before the rewrite");
        let _armed = arm(&cache, &m);
        let mut t = cache.attach().unwrap();
        let mut stack = vec![0u64; 512];
        let top = stack.len() - 8;
        stack[top] = STOP;
        t.state.rip = m.base + PATCHER;
        t.state.gpr[4] = &stack[top] as *const u64 as u64;
        t.state.gpr[6] = 0xc931; // si: xor ecx, ecx
        t.state.gpr[7] = m.base + SPINFN + COUNT_SPIN_DEC; // rdi: `dec ecx`
        t.state.fuel = 1 << 40;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
        cache.detach(t);
        let t1 = Instant::now();
        while !runner.is_finished() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let (r, passes) = runner.join().unwrap();
        assert_eq!(r, Stop::Done);
        assert!(passes < FULL, "ran all {passes} passes: stale code");
        eprintln!("rewrite seen after {:?}, {passes} passes", t1.elapsed());
    });
    eprintln!("{:?}", cache.stats);
    cache.release_pages(m.base, m.base + m.len as u64);
}

/// The Checked page goes unreadable under a thread spinning in its
/// inline-checked loop, with no notification reaching the cache (as for a
/// stale link): the check's load faults, and its trap reports
/// `Reason::Access` at the loop's first instruction instead of crashing.
#[test]
fn an_unreadable_checked_page_faults_at_the_region() {
    const SPINFN: u64 = 0x200;
    let m = Mem::new(3 * PS);
    m.put(SUM, &LOOP);
    // mov ecx, 0x7fffffff; 1: dec ecx; jnz 1b; ret (`dec; jnz` stays inside 16 bytes)
    m.put(
        SPINFN,
        &[0xb9, 0xff, 0xff, 0xff, 0x7f, 0xff, 0xc9, 0x75, 0xfc, 0xc3],
    );
    m.put(
        SPIN,
        &[
            0x89, 0x77, 0x01, // mov [rdi + 1], esi
            0xff, 0xd7, // call rdi
            0x41, 0xff, 0xc9, // dec r9d
            0x75, 0xf6, // jnz outer
            0xc6, 0x02, 0x01, // mov byte [rdx], 1
            0xff, 0xd3, // call rbx
            0xc3, // ret
        ],
    );
    let cache = Cache::new(MacHost::new(), config(true)).unwrap();
    let fetch = fetcher(&m);
    std::thread::scope(|sc| {
        let runner = sc.spawn(|| {
            let _armed = arm(&cache, &m);
            let mut t = cache.attach().unwrap();
            let mut stack = vec![0u64; 512];
            let top = stack.len() - 8;
            stack[top] = STOP;
            t.state.rip = m.base + SPIN;
            t.state.gpr[4] = &stack[top] as *const u64 as u64;
            t.state.gpr[2] = m.base + FLAG; // rdx
            t.state.gpr[3] = m.base + SPINFN; // rbx
            t.state.gpr[6] = 3_000; // esi
            t.state.gpr[7] = m.base + SUM; // rdi
            t.state.gpr[9] = 40; // r9
            t.state.fuel = u64::MAX / 2;
            t.state.mxcsr = 0x1f80;
            let r = cache.run(&mut t, &fetch, Some(STOP));
            cache.detach(t);
            r
        });
        // SAFETY: `FLAG` lies in the mapping; the runner sets it with a guest store.
        let flag = || unsafe { ((m.base + FLAG) as *const u8).read_volatile() };
        let t0 = Instant::now();
        while flag() == 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "runner never reached the spin"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert!(!runner.is_finished());
        // SAFETY: page 0 of our mapping; only the runner's check reads it now.
        let none = unsafe { libc::mprotect(m.base as *mut _, PS, libc::PROT_NONE) };
        assert_eq!(none, 0);
        let t1 = Instant::now();
        while !runner.is_finished() {
            assert!(
                t1.elapsed() < Duration::from_secs(10),
                "the check never faulted"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            runner.join().unwrap(),
            Stop::Fault {
                reason: armor_core::state::Reason::Access,
                rip: m.base + SPINFN + 5,
            }
        );
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: as above.
        assert_eq!(unsafe { libc::mprotect(m.base as *mut _, PS, rw) }, 0);
    });
    cache.release_pages(m.base, m.base + m.len as u64);
}

/// The same spin on a page that never went Checked (Protected, its loop
/// linked to itself or compiled in-region): another guest thread's rewrite
/// (a patch store, or the page path) must still reach it. Unlinking the
/// loop's region restores its own back-edge link, though the region is
/// dead by then, so the spinner leaves at its next pass.
#[test]
fn cross_thread_rewrite_reaches_a_protected_spinner() {
    const SPINFN: u64 = 0x200;
    for patch_smc in [true, false] {
        for loops in [true, false] {
            let m = Mem::new(3 * PS);
            m.put(SPINFN, &COUNT_SPIN);
            // mov byte [rdx], 1; call rbx; ret
            m.put(SPIN, &[0xc6, 0x02, 0x01, 0xff, 0xd3, 0xc3]);
            m.put(PATCHER, &[0x66, 0x89, 0x37, 0xc3]);
            let mut cfg = config(true);
            cfg.patch_smc = patch_smc;
            cfg.opts.in_region_loops = loops;
            let cache = Cache::new(MacHost::new(), cfg).unwrap();
            let fetch = fetcher(&m);
            std::thread::scope(|sc| {
                let runner = sc.spawn(|| {
                    let _armed = arm(&cache, &m);
                    let mut t = cache.attach().unwrap();
                    let mut stack = vec![0u64; 512];
                    let top = stack.len() - 8;
                    stack[top] = STOP;
                    t.state.rip = m.base + SPIN;
                    t.state.gpr[4] = &stack[top] as *const u64 as u64;
                    t.state.gpr[2] = m.base + FLAG; // rdx
                    t.state.gpr[3] = m.base + SPINFN; // rbx
                    t.state.fuel = u64::MAX / 2;
                    t.state.mxcsr = 0x1f80;
                    let r = cache.run(&mut t, &fetch, Some(STOP));
                    let passes = t.state.gpr[0];
                    cache.detach(t);
                    (r, passes)
                });
                // SAFETY: `FLAG` lies in the mapping; the runner sets it with a guest store.
                let flag = || unsafe { ((m.base + FLAG) as *const u8).read_volatile() };
                while flag() == 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(50));
                assert!(!runner.is_finished(), "the spin ended before the rewrite");
                assert_eq!(cache.stats.checked_pages.load(Relaxed), 0);
                let _armed = arm(&cache, &m);
                let mut t = cache.attach().unwrap();
                let mut stack = vec![0u64; 512];
                let top = stack.len() - 8;
                stack[top] = STOP;
                t.state.rip = m.base + PATCHER;
                t.state.gpr[4] = &stack[top] as *const u64 as u64;
                t.state.gpr[6] = 0xc931; // si: xor ecx, ecx
                t.state.gpr[7] = m.base + SPINFN + COUNT_SPIN_DEC; // rdi: `dec ecx`
                t.state.fuel = 1 << 40;
                t.state.mxcsr = 0x1f80;
                assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
                cache.detach(t);
                while !runner.is_finished() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let (r, passes) = runner.join().unwrap();
                assert_eq!(r, Stop::Done);
                assert!(
                    passes < FULL,
                    "patch_smc={patch_smc} loops={loops}: ran all {passes} passes: stale code"
                );
            });
            cache.release_pages(m.base, m.base + m.len as u64);
        }
    }
}

/// Real-hardware test of the 128/256-bit NEON `checked_stub` path (`len >= 64`):
/// runs a 73-byte Checked loop body carrying live `CF = 1` across the back-edge
/// and distinct non-zero patterns in all 16 `XMM0..XMM15` registers, then flips
/// single bytes in pair 0 (`[0..32)`), pair 1 (`[32..64)`), and the trailing
/// overlapping 16-byte chunk (`[len-16..len)`), verifying zero XMM/NZCV clobber
/// and immediate detection of every single-byte rewrite.
#[test]
fn neon_checked_stub_verifies_wide_region_preserves_xmm_and_nzcv() {
    const WIDE: u64 = 0x300;
    // Build the 81-byte function (`L1` loop body at +8..+81 = 73 bytes).
    let mut wide = Vec::with_capacity(81);
    wide.extend_from_slice(&[0xb9, 0, 0, 0, 0]); // +0:  mov ecx, imm32
    wide.extend_from_slice(&[0x31, 0xc0]); // +5:  xor eax, eax
    wide.push(0xf9); // +7:  stc (CF=1 on iter 1)
    let loop_head = wide.len(); // +8
    wide.extend_from_slice(&[0x48, 0x83, 0xd0, 0x00]); // +8:  adc rax, 0 (reads live CF!)
    wide.extend_from_slice(&[0x48, 0x01, 0xc8]); // +12: add rax, rcx
    for _ in 0..14 {
        wide.extend_from_slice(&[0x4d, 0x8d, 0x52, 0x01]); // +15..+71: lea r10, [r10 + 1]
    }
    wide.extend_from_slice(&[0x49, 0x83, 0xc3, 0x01]); // +71: add r11, 1 (imm8 at +74)
    wide.push(0xf9); // +75: stc (sets CF=1 before dec/jnz)
    wide.extend_from_slice(&[0xff, 0xc9]); // +76: dec ecx (preserves CF=1)
    let jnz_next = wide.len() + 2; // +80
    let rel8 = (loop_head as isize - jnz_next as isize) as i8 as u8;
    wide.extend_from_slice(&[0x75, rel8]); // +78: jnz L1 (-72 = 0xb8)
    wide.push(0xc3); // +80: ret
    assert_eq!(wide.len(), 81);
    assert_eq!(wide.len() - loop_head, 73);

    // Driver to rewrite 1 byte at `[rdi]` to `sil` and call `WIDE` (in `rbx`).
    // `mov [rdi], sil; call rbx; ret`
    const WIDE_DRIVE: u64 = PS as u64 + 0x300;
    const PATCH_AND_CALL: [u8; 6] = [0x40, 0x88, 0x37, 0xff, 0xd3, 0xc3];

    for in_region_loops in [false, true] {
        let m = Mem::new(3 * PS);
        m.put(SUM, &LOOP);
        m.put(WIDE, &wide);
        m.put(DRIVER, &DRIVE);
        m.put(WIDE_DRIVE, &PATCH_AND_CALL);
        let mut cfg = config(true);
        cfg.opts.in_region_loops = in_region_loops;
        let cache = Cache::new(MacHost::new(), cfg).unwrap();
        let fetch = fetcher(&m);
        let _armed = arm(&cache, &m);

        // First promote page 0 to Checked using `DRIVE` over `SUM`.
        let mut t = cache.attach().unwrap();
        let mut stack = vec![0u64; 512];
        let top = stack.len() - 8;
        stack[top] = STOP;
        t.state.rip = m.base + DRIVER;
        t.state.gpr[4] = &stack[top] as *const u64 as u64;
        t.state.gpr[6] = 200;
        t.state.gpr[7] = m.base + SUM;
        t.state.gpr[8] = 0;
        t.state.gpr[9] = 10;
        t.state.fuel = u64::MAX / 2;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
        assert!(cache.stats.checked_pages.load(Relaxed) >= 1);

        // Set `WIDE`'s loop count `n = 40_000` (exceeds `CHECK_BUDGET = 16384` twice
        // so both countdown refills and inline NEON checks execute).
        let n = 40_000u32;
        m.put(WIDE + 1, &n.to_le_bytes());

        // Preload distinct non-zero 128-bit bit patterns into all 16 XMM registers.
        let xmm_init: [u128; 16] = core::array::from_fn(|i| {
            let lo = 0x1122_3344_5566_7700u64 ^ (i as u64 + 1).wrapping_mul(0x0101_0101_0101_0101);
            let hi = 0xfeed_face_cafe_be00u64 ^ (i as u64 + 17).wrapping_mul(0x1020_3040_5060_7080);
            (u128::from(hi) << 64) | u128::from(lo)
        });

        let mut run_patch = |patch_off: u64, new_byte: u8| -> (u64, u64, u64) {
            stack[top] = STOP;
            t.state.rip = m.base + WIDE_DRIVE;
            t.state.gpr[4] = &stack[top] as *const u64 as u64;
            t.state.gpr[3] = m.base + WIDE; // rbx
            t.state.gpr[7] = m.base + WIDE + patch_off; // rdi
            t.state.gpr[6] = u64::from(new_byte); // sil
            t.state.gpr[10] = 0; // r10
            t.state.gpr[11] = 0; // r11
            t.state.xmm = xmm_init;
            t.state.fuel = u64::MAX / 2;
            t.state.mxcsr = 0x1f80;
            assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
            // NEON `checked_stub` must NEVER clobber any of XMM0..XMM15.
            assert_eq!(
                t.state.xmm, xmm_init,
                "in_region_loops={in_region_loops} patch_off={patch_off}: XMM clobbered"
            );
            (t.state.gpr[0], t.state.gpr[10], t.state.gpr[11])
        };

        let n64 = u64::from(n);
        let want_rax = sum_to(n64) + n64; // `+ n64` proves live `CF = 1` survived every iter!

        // 1. Baseline run (no-op rewrite of `+74` to `1`).
        let (rax, r10, r11) = run_patch(74, 1);
        assert_eq!((rax, r10, r11), (want_rax, 14 * n64, n64));
        // Confirm the loop head compiled as a Checked region with `guest_bytes.len() >= 64`.
        let head_entry = cache
            .lookup(m.base + WIDE + loop_head as u64)
            .expect("wide loop head compiled");
        let head_info = cache.index().region_at(head_entry).expect("head info");
        assert!(head_info.checked() && head_info.check_entry().is_some());
        assert!(
            head_info.guest_bytes().len() >= 64,
            "expected >= 64-byte NEON checked_stub, got {}",
            head_info.guest_bytes().len()
        );

        // 2. Flip byte in trailing overlapping 16B chunk (`+74`: `add r11, 1` -> `add r11, 2`).
        let (rax, r10, r11) = run_patch(74, 2);
        assert_eq!((rax, r10, r11), (want_rax, 14 * n64, 2 * n64));

        // 3. Flip byte in pair 0 (`+18`: first `lea r10, [r10 + 1]` -> `[r10 + 2]`).
        let (rax, r10, r11) = run_patch(18, 2);
        assert_eq!((rax, r10, r11), (want_rax, 15 * n64, 2 * n64));

        // 4. Flip byte in pair 1 (`+50`: 9th `lea r10, [r10 + 1]` -> `[r10 + 2]`).
        let (rax, r10, r11) = run_patch(50, 2);
        assert_eq!((rax, r10, r11), (want_rax, 16 * n64, 2 * n64));

        cache.detach(t);
        cache.release_pages(m.base, m.base + m.len as u64);
    }
}
