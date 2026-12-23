//! Patch stores (spec §4.2a) on the dev host: a guest store of at most 8
//! bytes into a code page the SMC tracker holds read-only is finished in
//! the fault handler (`Cache::on_patch_fault`). The page stays protected,
//! only the regions over the written bytes drop, and the write never scores
//! toward `Checked`. Everything else keeps the page path.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop, Thread};
use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};

/// macOS arm64 pages.
const PS: usize = 16 << 10;
/// Synthetic driver code (never mapped, so never tracked): the "JIT
/// runtime" that patches the page.
const DRIVER: u64 = 0x40_0000;

/// A private RW mapping of `len` bytes, unmapped on drop.
struct Page {
    base: u64,
    len: usize,
}

impl Page {
    fn new(len: usize) -> Page {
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
        Page {
            base: p as u64,
            len,
        }
    }

    fn put(&self, off: u64, bytes: &[u8]) {
        assert!(off as usize + bytes.len() <= self.len);
        // SAFETY: inside the mapping, which is still writable (no code yet).
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.base + off) as *mut u8,
                bytes.len(),
            )
        };
    }

    fn read_u32(&self, off: u64) -> u32 {
        // SAFETY: inside the mapping, which stays readable.
        unsafe { ((self.base + off) as *const u32).read_unaligned() }
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        // SAFETY: the mapping from `new`; nothing runs from it any more.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

fn make_cache(patch_smc: bool) -> Cache<MacHost> {
    make_cache_burst(patch_smc, Config::default().patch_burst)
}

fn make_cache_burst(patch_smc: bool, patch_burst: u32) -> Cache<MacHost> {
    Cache::new(
        MacHost::new(),
        Config {
            arena_size: 4 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 8,
            opts: armor_core::Options {
                inline_ras: true,
                indirect_ic: true,
                inline_l1_indirect: true,
                ..armor_core::Options::default()
            },
            smc: true,
            patch_smc,
            patch_burst,
            ..Config::default()
        },
    )
    .unwrap()
}

/// Guest bytes: `driver` at `at` (each driver gets its own address: Armor
/// can't see changes to untracked bytes), else the live bytes of `page`.
fn fetcher<'a>(page: &'a Page, at: u64, driver: &'a [u8]) -> impl Fn(u64, &mut [u8]) -> usize + 'a {
    move |pc: u64, buf: &mut [u8]| {
        if (at..at + driver.len() as u64).contains(&pc) {
            let off = (pc - at) as usize;
            let n = (driver.len() - off).min(buf.len());
            buf[..n].copy_from_slice(&driver[off..off + n]);
            return n;
        }
        if pc < page.base || pc >= page.base + page.len as u64 {
            return 0;
        }
        let n = (page.base + page.len as u64 - pc).min(buf.len() as u64) as usize;
        // SAFETY: [pc, pc + n) lies inside the mapping, which stays readable.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
        n
    }
}

/// Install the handler for this thread and arm it for `cache`.
fn arm(cache: &Cache<MacHost>, page: &Page) -> fault::Armed {
    fault::install().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: page.base,
        mem_hi: page.base + page.len as u64,
        smc: cache,
    })
}

/// A guest stack whose top slot returns to [`STOP`].
struct Stack(Vec<u64>);
const STOP: u64 = 0x7_0000;

impl Stack {
    fn new() -> Stack {
        Stack(vec![0; 2048])
    }
    /// RSP with `STOP` pushed.
    fn top(&mut self) -> u64 {
        let i = self.0.len() - 16;
        self.0[i] = STOP;
        &self.0[i] as *const u64 as u64
    }
}

/// Run from `rip` until the guest returns to [`STOP`].
fn call(
    cache: &Cache<MacHost>,
    t: &mut Thread,
    fetch: &dyn Fn(u64, &mut [u8]) -> usize,
    stack: &mut Stack,
    rip: u64,
) {
    t.state.rip = rip;
    t.state.gpr[4] = stack.top();
    t.state.fuel = 1 << 40;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(t, fetch, Some(STOP)), Stop::Done, "from {rip:#x}");
}

/// `mov eax, imm32; ret` at `off` (imm at `off + 1`).
fn ret_imm32(page: &Page, off: u64, v: u32) {
    let mut b = vec![0xb8];
    b.extend_from_slice(&v.to_le_bytes());
    b.push(0xc3);
    page.put(off, &b);
}

/// `mov rax, imm64; ret` at `off` (imm at `off + 2`).
fn ret_imm64(page: &Page, off: u64, v: u64) {
    let mut b = vec![0x48, 0xb8];
    b.extend_from_slice(&v.to_le_bytes());
    b.push(0xc3);
    page.put(off, &b);
}

#[test]
fn every_patch_store_form_runs_in_software_and_keeps_the_page() {
    let page = Page::new(PS);
    let (s32, s32u, s64, nb) = (0x103u64, 0x161u64, 0x186u64, 0x200u64);
    ret_imm32(&page, s32, 0x1111_1111); // imm at +0x104 (4-aligned)
    ret_imm32(&page, s32u, 0x2222_2222); // imm at +0x162 (inside one 8-byte word)
    ret_imm64(&page, s64, 0x3333_3333_3333_3333); // imm at +0x188 (8-aligned)
    ret_imm32(&page, nb, 7); // a neighbour that must survive every patch
    let cache = make_cache(true);
    let _armed = arm(&cache, &page);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    // (driver: <store>; jmp rcx, target stub, rdi, rsi, rax in, expected rax out, expected rsi out)
    struct Case {
        name: &'static str,
        store: &'static [u8],
        stub: u64,
        at: u64,
        rsi: u64,
        rax: u64,
        out: u64,
        rsi_out: Option<u64>,
    }
    let cases = [
        Case {
            name: "mov dword (stlur, aligned)",
            store: &[0x89, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0xa1a1_a1a1,
            rax: 0,
            out: 0xa1a1_a1a1,
            rsi_out: None,
        },
        Case {
            name: "mov dword (inside a word)",
            store: &[0x89, 0x37],
            stub: s32u,
            at: 0x162,
            rsi: 0xb2b2_b2b2,
            rax: 0,
            out: 0xb2b2_b2b2,
            rsi_out: None,
        },
        Case {
            name: "xchg dword (swpal)",
            store: &[0x87, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0xc3c3_c3c3,
            rax: 0,
            out: 0xc3c3_c3c3,
            rsi_out: Some(0xa1a1_a1a1),
        },
        Case {
            name: "xchg qword (swpal)",
            store: &[0x48, 0x87, 0x37],
            stub: s64,
            at: 0x188,
            rsi: 0x0123_4567_89ab_cdef,
            rax: 0,
            out: 0x0123_4567_89ab_cdef,
            rsi_out: Some(0x3333_3333_3333_3333),
        },
        Case {
            name: "lock cmpxchg hit (casal)",
            store: &[0xf0, 0x0f, 0xb1, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0xd4d4_d4d4,
            rax: 0xc3c3_c3c3,
            out: 0xd4d4_d4d4,
            rsi_out: None,
        },
        Case {
            name: "lock cmpxchg miss (casal)",
            store: &[0xf0, 0x0f, 0xb1, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0xeeee_eeee,
            rax: 0x5555_5555,
            out: 0xd4d4_d4d4,
            rsi_out: None,
        },
        Case {
            name: "lock xadd (ldaddal)",
            store: &[0xf0, 0x0f, 0xc1, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0x0101_0101,
            rax: 0,
            out: 0xd5d5_d5d5,
            rsi_out: Some(0xd4d4_d4d4),
        },
        Case {
            name: "lock or",
            store: &[0xf0, 0x09, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0x0a00_0000,
            rax: 0,
            out: 0xdfd5_d5d5,
            rsi_out: None,
        },
        Case {
            name: "lock and",
            store: &[0xf0, 0x21, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0xffff_00ff,
            rax: 0,
            out: 0xdfd5_00d5,
            rsi_out: None,
        },
        Case {
            name: "lock xor",
            store: &[0xf0, 0x31, 0x37],
            stub: s32,
            at: 0x104,
            rsi: 0x0000_ff00,
            rax: 0,
            out: 0xdfd5_ffd5,
            rsi_out: None,
        },
        Case {
            name: "mov byte",
            store: &[0x40, 0x88, 0x37],
            stub: s32,
            at: 0x105,
            rsi: 0x42,
            rax: 0,
            out: 0xdfd5_42d5,
            rsi_out: None,
        },
        Case {
            name: "mov word (inside a word)",
            store: &[0x66, 0x89, 0x37],
            stub: s32u,
            at: 0x163,
            rsi: 0x9988,
            rax: 0,
            out: 0xb299_88b2,
            rsi_out: None,
        },
        Case {
            name: "mov qword",
            store: &[0x48, 0x89, 0x37],
            stub: s64,
            at: 0x188,
            rsi: 0x7766_5544_3322_1100,
            rax: 0,
            out: 0x7766_5544_3322_1100,
            rsi_out: None,
        },
    ];
    // Translate the stubs and the neighbour first, so the page is held read-only.
    for stub in [s32, s32u, s64, nb] {
        let f = fetcher(&page, DRIVER, &[]);
        call(&cache, &mut t, &f, &mut stack, page.base + stub);
    }
    let nb_entry = cache.lookup(page.base + nb).expect("neighbour translated");
    for (k, c) in cases.iter().enumerate() {
        let mut driver = c.store.to_vec();
        driver.extend_from_slice(&[0xff, 0xe1]); // jmp rcx
        let at = DRIVER + 0x1000 * k as u64;
        let f = fetcher(&page, at, &driver);
        let compiles = cache.stats.compiles.load(Relaxed);
        t.state.gpr[1] = page.base + c.stub; // rcx
        t.state.gpr[6] = c.rsi;
        t.state.gpr[7] = page.base + c.at; // rdi
        t.state.gpr[0] = c.rax;
        call(&cache, &mut t, &f, &mut stack, at);
        let mask = if c.stub == s64 { u64::MAX } else { 0xffff_ffff };
        assert_eq!(t.state.gpr[0] & mask, c.out, "{}: stub result", c.name);
        if let Some(v) = c.rsi_out {
            assert_eq!(t.state.gpr[6], v, "{}: old value in rsi", c.name);
        }
        assert_eq!(
            cache.stats.smc_patches.load(Relaxed),
            k as u64 + 1,
            "{}",
            c.name
        );
        // The driver plus at most the patched stub: never the whole page.
        assert!(
            cache.stats.compiles.load(Relaxed) - compiles <= 2,
            "{}",
            c.name
        );
    }
    let s = &cache.stats;
    assert_eq!(s.smc_faults.load(Relaxed), 0, "no store took the page path");
    assert_eq!(
        s.checked_pages.load(Relaxed),
        0,
        "the page never went Checked"
    );
    assert_eq!(s.smc_patch_races.load(Relaxed), 0);
    assert_eq!(
        cache.lookup(page.base + nb),
        Some(nb_entry),
        "neighbour kept"
    );
    assert_eq!(page.read_u32(nb + 1), 7);
    cache.detach(t);
    cache.release_pages(page.base, page.base + PS as u64);
}

#[test]
fn unsupported_patch_stores_take_the_page_path() {
    let page = Page::new(2 * PS);
    let cache = make_cache(true);
    let _armed = arm(&cache, &page);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let mut faults = 0u64;
    // (store, rdi offset, stub to translate first): each must fall back.
    let cases: [(&str, &[u8], u64, u64); 4] = [
        // A 4-byte xchg that is not 4-aligned (the host atomic would raise an alignment fault).
        ("unaligned xchg", &[0x87, 0x37], 0x162, 0x161),
        // A 4-byte store across an 8-byte word.
        ("mov across a word", &[0x89, 0x37], 0x1a6, 0x1a5),
        // An 8-byte store across the page boundary (and a word).
        (
            "mov across the page",
            &[0x48, 0x89, 0x37],
            PS as u64 - 4,
            PS as u64 - 10,
        ),
        // A 16-byte `lock cmpxchg16b` (`ldaxp`/`stlxp`).
        ("cmpxchg16b", &[0xf0, 0x48, 0x0f, 0xc7, 0x0f], 0x1c0, 0x1bf),
    ];
    ret_imm32(&page, 0x161, 1);
    ret_imm32(&page, 0x1a5, 2);
    ret_imm32(&page, PS as u64 - 10, 3);
    ret_imm32(&page, 0x1bf, 4);
    // `mov byte [rdi], cl; mov eax, 0x12345600; ret` (register-indirect store
    // into its own region so `rip_rel_self_modifies_ahead` keeps both
    // instructions in one region and exercises `writer.overlaps_guest`).
    let inl = [0x88u8, 0x0f, 0xb8, 0x00, 0x56, 0x34, 0x12, 0xc3];
    page.put(0x300, &inl);
    for (k, (name, store, at, stub)) in cases.into_iter().enumerate() {
        // Translate the stub: holds its page(s) read-only.
        let f = fetcher(&page, DRIVER, &[]);
        call(&cache, &mut t, &f, &mut stack, page.base + stub);
        let mut driver = store.to_vec();
        driver.push(0xc3);
        let d = DRIVER + 0x1000 * k as u64;
        let f = fetcher(&page, d, &driver);
        t.state.gpr[6] = 0x5a5a_5a5a_5a5a_5a5a;
        t.state.gpr[7] = page.base + at;
        // cmpxchg16b: rdx:rax = the 16 bytes there, rcx:rbx = the new ones.
        t.state.gpr[0] = 0x0000_00c3_0000_0004;
        t.state.gpr[2] = 0;
        (t.state.gpr[1], t.state.gpr[3]) = (0x5a5a_5a5a_5a5a_5a5a, 0x5a5a_5a5a_5a5a_5a5a);
        call(&cache, &mut t, &f, &mut stack, d);
        assert_eq!(cache.stats.smc_patches.load(Relaxed), 0, "{name}");
        assert!(
            cache.stats.smc_faults.load(Relaxed) > faults,
            "{name}: page path"
        );
        faults = cache.stats.smc_faults.load(Relaxed);
        assert_eq!(page.read_u32(at), 0x5a5a_5a5a, "{name}: the store landed");
    }
    // A store into its own region (inline SMC) is never a patch: the page
    // path takes it (the Wine hosts then resume at the store's recovery stub
    // and rerun it alone, `mark_single`; this harness only retries it).
    let f = fetcher(&page, DRIVER, &[]);
    t.state.gpr[1] = 1;
    t.state.gpr[7] = page.base + 0x303;
    call(&cache, &mut t, &f, &mut stack, page.base + 0x300);
    assert!(cache.stats.smc_faults.load(Relaxed) > faults, "inline SMC");
    assert_eq!(
        page.read_u32(0x303) & 0xff,
        1,
        "inline SMC: the store landed"
    );
    assert_eq!(
        cache.stats.smc_patches.load(Relaxed),
        0,
        "inline SMC never patched"
    );
    cache.detach(t);
    cache.release_pages(page.base, page.base + 2 * PS as u64);

    // `ARMOR_PATCH_SMC=0`: even a clean patch store takes the page path.
    let page = Page::new(PS);
    ret_imm32(&page, 0x103, 1);
    let cache = make_cache(false);
    let _armed = arm(&cache, &page);
    let mut t = cache.attach().unwrap();
    let f = fetcher(&page, DRIVER, &[]);
    call(&cache, &mut t, &f, &mut stack, page.base + 0x103);
    let f = fetcher(&page, DRIVER, &[0x87, 0x37, 0xff, 0xe1]);
    t.state.gpr[1] = page.base + 0x103;
    t.state.gpr[6] = 9;
    t.state.gpr[7] = page.base + 0x104;
    call(&cache, &mut t, &f, &mut stack, DRIVER);
    assert_eq!(t.state.gpr[0], 9);
    assert_eq!(cache.stats.smc_patches.load(Relaxed), 0);
    assert_eq!(cache.stats.smc_faults.load(Relaxed), 1);
    cache.detach(t);
    cache.release_pages(page.base, page.base + PS as u64);
}

/// Mono-style lazy call resolution on one JIT page: `M` call sites in a hot
/// loop first reach per-site trampolines, each of which patches its call
/// site's `rel32` with `xchg dword [rdi], esi` (the patcher in
/// `mono-2.0-bdwgc.dll`) and jumps on to the
/// method. Returns (stats, seconds).
fn mono_callsites(patch_smc: bool, m: usize, iters: u32) -> ([u64; 6], f64) {
    let page = Page::new(PS);
    let mut code: Vec<u8> = vec![0xb9];
    code.extend_from_slice(&iters.to_le_bytes()); // mov ecx, iters
    let top = code.len();
    let mut sites = Vec::new();
    for _ in 0..m {
        while !(code.len() + 1).is_multiple_of(4) {
            code.push(0x90);
        }
        sites.push(code.len());
        code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    }
    code.extend_from_slice(&[0xff, 0xc9, 0x0f, 0x85]); // dec ecx; jnz top
    let jnz_end = code.len() + 4;
    code.extend_from_slice(&((top as i32) - jnz_end as i32).to_le_bytes());
    code.push(0xc3);
    // The method: inc rax; ret.
    let method = code.len();
    code.extend_from_slice(&[0x48, 0xff, 0xc0, 0xc3]);
    for &site in &sites {
        let tramp = code.len();
        // call site -> trampoline
        let rel = tramp as i32 - (site as i32 + 5);
        code[site + 1..site + 5].copy_from_slice(&rel.to_le_bytes());
        // lea rdi, [rip + site+1]; mov esi, rel(method); xchg [rdi], esi; jmp method
        let lea_end = tramp + 7;
        code.extend_from_slice(&[0x48, 0x8d, 0x3d]);
        code.extend_from_slice(&((site as i32 + 1) - lea_end as i32).to_le_bytes());
        code.push(0xbe);
        code.extend_from_slice(&(method as i32 - (site as i32 + 5)).to_le_bytes());
        code.extend_from_slice(&[0x87, 0x37, 0xe9]);
        let jmp_end = code.len() + 4;
        code.extend_from_slice(&(method as i32 - jmp_end as i32).to_le_bytes());
    }
    assert!(code.len() < PS);
    page.put(0, &code);
    let cache = make_cache(patch_smc);
    let _armed = arm(&cache, &page);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let f = fetcher(&page, DRIVER, &[]);
    let t0 = std::time::Instant::now();
    call(&cache, &mut t, &f, &mut stack, page.base);
    let dt = t0.elapsed().as_secs_f64();
    assert_eq!(t.state.gpr[0], m as u64 * iters as u64);
    let s = &cache.stats;
    let out = [
        s.smc_patches.load(Relaxed),
        s.smc_faults.load(Relaxed),
        s.checked_pages.load(Relaxed),
        s.checked_dispatches.load(Relaxed),
        s.compiles.load(Relaxed),
        s.unlinks.load(Relaxed),
    ];
    cache.detach(t);
    cache.release_pages(page.base, page.base + PS as u64);
    (out, dt)
}

#[test]
fn mono_callsite_patching_keeps_its_page_protected() {
    let (m, iters) = (32, 20_000);
    let (on, t_on) = mono_callsites(true, m, iters);
    let (off, t_off) = mono_callsites(false, m, iters);
    println!(
        "| `patch_smc` | patches | page faults | Checked pages | checked dispatches | compiles | unlinks | s |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, s, dt) in [("off", off, t_off), ("on", on, t_on)] {
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {dt:.4} |",
            s[0], s[1], s[2], s[3], s[4], s[5]
        );
    }
    assert_eq!(on[0], m as u64, "one patch per call site");
    assert_eq!(
        (on[1], on[2], on[3]),
        (0, 0, 0),
        "no page faults, no Checked page"
    );
    assert!(
        off[2] >= 1 && off[3] > 0,
        "the page path promotes and checks: {off:?}"
    );
}

/// The SMC race (spec §4.2a step 3): three threads on one code page.
/// - The writer (driver code off the page) patches `f` (a region the
///   readers run) and `g` (a disjoint region) with `xchg dword`, then
///   publishes the step in a flag.
/// - Reader A enters `f` from the dispatcher after reading the flag: it
///   must never see a torn immediate or one older than the flag (once the
///   patch store is visible, no new entry reaches the old translation).
/// - Reader B runs a hot guest loop calling `f` and `g` through linked
///   code and counts torn immediates.
///
/// A watchdog aborts the process if anything deadlocks.
fn race(patch_smc: bool, steps: u32) {
    let page = Page::new(PS);
    let (fo, go, loop_at) = (0x103u64, 0x203u64, 0x300u64);
    ret_imm32(&page, fo, 0);
    ret_imm32(&page, go, 0);
    // L: call f; <torn check>; call g; <torn check>; dec rcx; jnz L; ret
    // torn check: mov edx, eax; shr edx, 16; cmp dx, ax; je +3; inc r8
    let mut lp = Vec::new();
    for target in [fo, go] {
        let at = loop_at + lp.len() as u64 + 5;
        lp.push(0xe8);
        lp.extend_from_slice(&((target as i64 - at as i64) as i32).to_le_bytes());
        lp.extend_from_slice(&[
            0x89, 0xc2, 0xc1, 0xea, 0x10, 0x66, 0x39, 0xc2, 0x74, 0x03, 0x49, 0xff, 0xc0,
        ]);
    }
    lp.extend_from_slice(&[0x48, 0xff, 0xc9, 0x0f, 0x85]);
    let jnz_end = lp.len() as i32 + 4;
    lp.extend_from_slice(&(-jnz_end).to_le_bytes());
    lp.push(0xc3);
    page.put(loop_at, &lp);
    let flag_page = Page::new(PS);
    // SAFETY: an aligned u32 in a mapping that outlives the threads.
    let flag = unsafe { AtomicU32::from_ptr(flag_page.base as *mut u32) };
    // xchg [rdi], esi; xchg [rdx], eax; mov [rbx], ecx; ret
    let driver = [0x87u8, 0x37, 0x87, 0x02, 0x89, 0x0b, 0xc3];
    // No burst limit: every step patches (the limit has its own test).
    let cache = make_cache_burst(patch_smc, u32::MAX);
    let v = |s: u32| s & 0xffff | s << 16;
    let torn_a = AtomicU64::new(0);
    let stale_a = AtomicU64::new(0);
    let torn_b = AtomicU64::new(0);
    let entries_a = AtomicU64::new(0);
    let loops_b = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    let finished = AtomicBool::new(false);
    std::thread::scope(|sc| {
        sc.spawn(|| {
            for _ in 0..600 {
                if finished.load(Acquire) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            eprintln!("patch race (patch_smc={patch_smc}): no progress for 60 s: deadlock");
            std::process::abort();
        });
        let writer = sc.spawn(|| {
            let _armed = arm(&cache, &page);
            let mut t = cache.attach().unwrap();
            let mut stack = Stack::new();
            let f = fetcher(&page, DRIVER, &driver);
            while entries_a.load(Acquire) == 0 {
                std::thread::yield_now();
            }
            for s in 1..=steps {
                t.state.gpr[7] = page.base + fo + 1; // rdi = &f.imm
                t.state.gpr[6] = v(s) as u64; // esi
                t.state.gpr[2] = page.base + go + 1; // rdx = &g.imm
                t.state.gpr[0] = v(s) as u64; // eax
                t.state.gpr[3] = flag_page.base; // rbx = &flag
                t.state.gpr[1] = s as u64; // ecx
                call(&cache, &mut t, &f, &mut stack, DRIVER);
                // Let reader A in between steps now and then (each patch
                // discards compiles in flight on the page), at most 1 ms.
                let (seen, t0) = (entries_a.load(Relaxed), std::time::Instant::now());
                while s % 4 == 0
                    && entries_a.load(Relaxed) == seen
                    && t0.elapsed() < std::time::Duration::from_millis(1)
                {
                    std::hint::spin_loop();
                }
            }
            cache.detach(t);
            done.store(true, std::sync::atomic::Ordering::Release);
        });
        let reader_a = sc.spawn(|| {
            let _armed = arm(&cache, &page);
            let mut t = cache.attach().unwrap();
            let mut stack = Stack::new();
            let f = fetcher(&page, DRIVER, &[]);
            while !done.load(Acquire) {
                let s = flag.load(Acquire);
                call(&cache, &mut t, &f, &mut stack, page.base + fo);
                let r = t.state.gpr[0] as u32;
                if r >> 16 != r & 0xffff {
                    torn_a.fetch_add(1, Relaxed);
                } else if r & 0xffff < s & 0xffff {
                    stale_a.fetch_add(1, Relaxed);
                }
                entries_a.fetch_add(1, Relaxed);
            }
            cache.detach(t);
        });
        let reader_b = sc.spawn(|| {
            let _armed = arm(&cache, &page);
            let mut t = cache.attach().unwrap();
            let mut stack = Stack::new();
            let f = fetcher(&page, DRIVER, &[]);
            while !done.load(Acquire) {
                t.state.gpr[1] = 2_000; // rcx
                t.state.gpr[8] = 0; // r8: torn count
                call(&cache, &mut t, &f, &mut stack, page.base + loop_at);
                torn_b.fetch_add(t.state.gpr[8], Relaxed);
                loops_b.fetch_add(1, Relaxed);
            }
            cache.detach(t);
        });
        let joined = [writer.join(), reader_a.join(), reader_b.join()];
        finished.store(true, std::sync::atomic::Ordering::Release);
        for j in joined {
            j.unwrap();
        }
    });
    // Both functions converge on the last step.
    let _armed = arm(&cache, &page);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let f = fetcher(&page, DRIVER, &[]);
    for at in [fo, go] {
        call(&cache, &mut t, &f, &mut stack, page.base + at);
        assert_eq!(t.state.gpr[0] as u32, v(steps), "final {at:#x}");
    }
    cache.detach(t);
    let s = &cache.stats;
    println!(
        "patch race patch_smc={patch_smc}: {steps} steps, A {} entries, B {} loops; torn A {} B {}, stale A {}; patches {} races {} faults {} checked {} compiles {}",
        entries_a.load(Relaxed),
        loops_b.load(Relaxed),
        torn_a.load(Relaxed),
        torn_b.load(Relaxed),
        stale_a.load(Relaxed),
        s.smc_patches.load(Relaxed),
        s.smc_patch_races.load(Relaxed),
        s.smc_faults.load(Relaxed),
        s.checked_pages.load(Relaxed),
        s.compiles.load(Relaxed),
    );
    assert_eq!(torn_a.load(Relaxed), 0, "reader A ran a torn immediate");
    assert_eq!(torn_b.load(Relaxed), 0, "reader B ran a torn immediate");
    assert_eq!(
        stale_a.load(Relaxed),
        0,
        "reader A entered a stale translation"
    );
    assert!(entries_a.load(Relaxed) > 0 && loops_b.load(Relaxed) > 0);
    if patch_smc {
        // Every store was a patch: 2 per step, no page path, no Checked page.
        assert_eq!(s.smc_patches.load(Relaxed), 2 * steps as u64);
        assert_eq!(s.smc_faults.load(Relaxed), 0);
        assert_eq!(s.checked_pages.load(Relaxed), 0);
        // Only f and g recompile (the loop's regions and the driver stay).
        assert!(
            s.compiles.load(Relaxed) <= 2 * steps as u64 + 64,
            "patches dropped more than their regions: {} compiles",
            s.compiles.load(Relaxed)
        );
    }
    cache.release_pages(page.base, page.base + PS as u64);
}

#[test]
fn concurrent_patches_never_run_torn_or_stale_code() {
    let steps = std::env::var("ARMOR_PATCH_RACE_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3_000);
    race(true, steps);
}

#[test]
fn concurrent_page_path_writes_converge() {
    race(false, 1_000);
}

/// A stub rewritten in a loop is hot SMC, not call-site patching: past
/// `Config::patch_burst` patches in 250 ms its writes take the page path,
/// which promotes the page to `Checked` (no fault per write from then on).
#[test]
fn hot_patching_falls_back_to_checked() {
    let page = Page::new(PS);
    ret_imm32(&page, 0x103, 0);
    let cache = make_cache(true);
    let burst = Config::default().patch_burst as u64;
    let _armed = arm(&cache, &page);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    // xchg [rdi], esi; jmp rcx
    let f = fetcher(&page, DRIVER, &[0x87, 0x37, 0xff, 0xe1]);
    for i in 1..=4 * burst {
        t.state.gpr[1] = page.base + 0x103;
        t.state.gpr[6] = i;
        t.state.gpr[7] = page.base + 0x104;
        call(&cache, &mut t, &f, &mut stack, DRIVER);
        assert_eq!(t.state.gpr[0], i, "round {i}");
    }
    let s = &cache.stats;
    assert_eq!(s.smc_patches.load(Relaxed), burst);
    assert_eq!(s.checked_pages.load(Relaxed), 1);
    assert!(s.smc_faults.load(Relaxed) <= 8, "{s:?}");
    cache.detach(t);
    cache.release_pages(page.base, page.base + PS as u64);
}

/// Jurassic World Evolution 2's Denuvo rewrites its own code byte by byte
/// (`mov [r14], r8b`, `+0x1065AC4E`), an SMC write fault per store, from code
/// no `.pdata` covers. There the store runs with SP `UNWINDLESS_SP_GAP` (8 KiB)
/// below RSP, so Wine's frames for the fault land below the data such code
/// keeps just below RSP (before: the frames clobbered it and the unwind of
/// the access violation that followed exhausted the thread's stack).
#[test]
fn unwindless_patch_store_faults_below_the_sp_gap() {
    use armor_runtime::hints::ModuleHints;
    for module in [true, false] {
        let page = Page::new(PS);
        let s32 = 0x103u64;
        ret_imm32(&page, s32, 0x1111_1111);
        let cache = make_cache(true);
        let _armed = arm(&cache, &page);
        if module {
            cache.add_pe_hints(ModuleHints {
                base: DRIVER,
                end: DRIVER + 0x1_0000,
                unwind_ranges: Some(Vec::new().into()),
                ..ModuleHints::default()
            });
        }
        let mut t = cache.attach().unwrap();
        let mut stack = Stack::new();
        // Translate the stub first, so the page is held read-only.
        let f = fetcher(&page, DRIVER, &[]);
        call(&cache, &mut t, &f, &mut stack, page.base + s32);
        let driver = [0x40, 0x88, 0x37, 0xff, 0xe1]; // mov [rdi], sil; jmp rcx
        let f = fetcher(&page, DRIVER, &driver);
        t.state.gpr[1] = page.base + s32; // rcx
        t.state.gpr[6] = 0x42; // rsi
        t.state.gpr[7] = page.base + 0x105; // rdi: the imm's second byte
        let rsp = stack.top();
        call(&cache, &mut t, &f, &mut stack, DRIVER);
        assert_eq!(t.state.gpr[0], 0x1111_4211, "module={module}");
        assert_eq!(cache.stats.smc_patches.load(Relaxed), 1, "module={module}");
        let sp = fault::last_fault_sp_here();
        let want = if module { rsp - 0x2000 } else { rsp };
        assert_eq!(sp, want, "fault SP, module={module}");
        cache.detach(t);
    }
}
