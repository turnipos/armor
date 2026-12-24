//! End-to-end execution tests for the persistent `.armorcache` disk code cache
//! on real ARM64 hardware (`MacHost`): cold compile -> save -> warm load with
//! `compiles == 0`, direct `ExitSite`s, indirect `IcSite`s, in-region loops,
//! AVX2 instructions, fault recovery stubs, key mismatch invalidation, and
//! corrupt/truncated file graceful fallback.

use crate::fault;
use crate::host::MacHost;
use armor_core::Options;
use armor_core::policy::Policy;
use armor_core::state::Reason;
use armor_runtime::hints::{ModuleHints, parse_pe_hints};
use armor_runtime::{Cache, Config, Host, Stop, slice_fetch};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("armor-diskcache-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp cache dir");
        TempDir(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn put_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// Build a synthetic mapped PE64 image (`0x4000` bytes) with:
/// - `.text`  at RVA `0x1000..0x2000` (RX, immutable)
/// - `.rdata` at RVA `0x2000..0x3000` (R, immutable)
/// - `.data`  at RVA `0x3000..0x4000` (RW)
fn build_pe64(base: u64, timestamp: u32, text: &[u8]) -> (Vec<u8>, ModuleHints) {
    build_pe64_text(base, timestamp, text, 0x6000_0020)
}

/// [`build_pe64`] with `.text` characteristics `text_chars` (`0xe000_0020`:
/// a packed image's RWX code section).
fn build_pe64_text(
    base: u64,
    timestamp: u32,
    text: &[u8],
    text_chars: u32,
) -> (Vec<u8>, ModuleHints) {
    let mut img = vec![0u8; 0x4000];
    img[0] = b'M';
    img[1] = b'Z';
    let lfanew = 0x80usize;
    put_u32(&mut img, 0x3c, lfanew as u32);
    img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    put_u16(&mut img, lfanew + 4, 0x8664); // AMD64
    put_u16(&mut img, lfanew + 6, 3); // 3 sections
    put_u32(&mut img, lfanew + 8, timestamp);
    put_u16(&mut img, lfanew + 20, 0xf0); // SizeOfOptionalHeader

    let opt = lfanew + 24;
    put_u16(&mut img, opt, 0x20b); // PE32+
    put_u32(&mut img, opt + 32, 0x1000); // SectionAlignment
    put_u32(&mut img, opt + 56, 0x4000); // SizeOfImage
    put_u32(&mut img, opt + 64, 0x1357_2468); // CheckSum
    put_u32(&mut img, opt + 108, 16); // NumberOfRvaAndSizes

    let sec = opt + 0xf0;
    // .text (RX)
    img[sec..sec + 5].copy_from_slice(b".text");
    put_u32(&mut img, sec + 8, 0x1000);
    put_u32(&mut img, sec + 12, 0x1000);
    put_u32(&mut img, sec + 16, 0x1000);
    put_u32(&mut img, sec + 36, text_chars); // CODE | EXECUTE | READ (| WRITE)
    // .rdata (R)
    let s1 = sec + 40;
    img[s1..s1 + 6].copy_from_slice(b".rdata");
    put_u32(&mut img, s1 + 8, 0x1000);
    put_u32(&mut img, s1 + 12, 0x2000);
    put_u32(&mut img, s1 + 16, 0x1000);
    put_u32(&mut img, s1 + 36, 0x4000_0040); // INITIALIZED | READ
    // .data (RW)
    let s2 = sec + 80;
    img[s2..s2 + 5].copy_from_slice(b".data");
    put_u32(&mut img, s2 + 8, 0x1000);
    put_u32(&mut img, s2 + 12, 0x3000);
    put_u32(&mut img, s2 + 16, 0x1000);
    put_u32(&mut img, s2 + 36, 0xc000_0040); // INITIALIZED | READ | WRITE

    img[0x1000..0x1000 + text.len()].copy_from_slice(text);
    let hints = parse_pe_hints(base, |addr, dst| {
        let Some(off) = addr.checked_sub(base) else {
            return false;
        };
        let off = off as usize;
        if off + dst.len() > img.len() {
            return false;
        }
        dst.copy_from_slice(&img[off..off + dst.len()]);
        true
    })
    .expect("valid synthetic PE64");
    (img, hints)
}

/// Guest program in `.text` (starts at `BASE + 0x1000`) exercising:
/// 1. Direct `call` (`+0x00`) to `loop_fn` (`+0x10`) -> tests direct `ExitSite` pre-linking
/// 2. Tight in-region loop (`loop_fn` at `+0x10`): `add rax, 7; sub rcx, 1; jnz -10; ret`
/// 3. Indirect calls (`+0x05`): `lea rdx, [rip + helper]; call rdx; call rdx` -> tests `IcSite`
/// 4. AVX2 256-bit `vpaddd ymm0, ymm0, ymm1` inside `helper` (`+0x40`) + `ret`
/// 5. Faulting memory read (`+0x60`): `mov r8, [r9]; add rax, r8; ret`
fn sample_program() -> (Vec<u8>, u64, u64, u64) {
    let mut code = vec![0x90u8; 0x80];
    // +0x00 (entry):
    //   e8 0b 00 00 00        call +0x10             (next = 0x05, rel32 = 0x0b -> 0x10)
    //   48 8d 15 34 00 00 00  lea rdx, [rip + 0x34]  (next = 0x0c -> 0x40)
    //   ff d2                 call rdx               (IcSite #1)
    //   ff d2                 call rdx               (IcSite #2)
    //   eb 4e                 jmp +0x60              (next = 0x12? wait: 0x0c+2=0x0e, +2=0x10 -> put loop at 0x20!)
    let entry: &[u8] = &[
        0xe8, 0x1b, 0x00, 0x00, 0x00, // call +0x20 (next = 0x05, rel32 = 0x1b -> 0x20)
        0x48, 0x8d, 0x15, 0x34, 0x00, 0x00,
        0x00, // lea rdx, [rip + 0x34] (next = 0x0c -> 0x40)
        0xff, 0xd2, // call rdx (IcSite #1, at 0x0c)
        0xff, 0xd2, // call rdx (IcSite #2, at 0x0e)
        0xeb, 0x4e, // jmp +0x60 (next = 0x12, rel8 = 0x4e -> 0x60)
    ];
    code[..entry.len()].copy_from_slice(entry);

    // +0x20 (loop_fn): tight single-block in-region loop
    //   48 83 c0 07       add rax, 7
    //   48 83 e9 01       sub rcx, 1
    //   75 f6             jnz +0x20
    //   c3                ret
    let loop_fn: &[u8] = &[
        0x48, 0x83, 0xc0, 0x07, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf6, 0xc3,
    ];
    code[0x20..0x20 + loop_fn.len()].copy_from_slice(loop_fn);

    // +0x40 (helper): vpaddd ymm0, ymm0, ymm1; add rax, 11; ret
    //   c5 fd fe c1       vpaddd ymm0, ymm0, ymm1
    //   48 83 c0 0b       add rax, 11
    //   c3                ret
    let helper: &[u8] = &[0xc5, 0xfd, 0xfe, 0xc1, 0x48, 0x83, 0xc0, 0x0b, 0xc3];
    code[0x40..0x40 + helper.len()].copy_from_slice(helper);

    // +0x60 (mem_op): mov r8, [r9]; add rax, r8; ret (returns to stop_addr on stack)
    //   4d 8b 01          mov r8, [r9]    (faulting instruction at +0x60)
    //   4c 01 c0          add rax, r8     (+0x63)
    //   c3                ret             (+0x66)
    let mem_op: &[u8] = &[0x4d, 0x8b, 0x01, 0x4c, 0x01, 0xc0, 0xc3];
    code[0x60..0x60 + mem_op.len()].copy_from_slice(mem_op);

    (code, 0x00, 0x60, 0x78)
}

fn cache_cfg(opts: Options, build_tag: u64) -> Config {
    Config {
        arena_size: 4 << 20,
        arenas: 2,
        l2_log2: 12,
        max_threads: 4,
        opts,
        smc: false,
        disk_cache: true,
        build_tag,
        ..Config::default()
    }
}

fn run_prog(
    cache: &Cache<MacHost>,
    base: u64,
    img: &[u8],
    entry_off: u64,
    stop_off: u64,
    stack_top: u64,
    r9_addr: u64,
) -> (Stop, u64, u128, u128) {
    let stop_addr = base + 0x1000 + stop_off;
    // Push return address `stop_addr` at `[stack_top]` so `mem_op`'s `ret` lands on `stop_addr`.
    // SAFETY: `stack_top` points inside caller's writable `mem` buffer.
    unsafe { *(stack_top as *mut u64) = stop_addr };
    let mut t = cache.attach().expect("attach");
    t.state.rip = base + 0x1000 + entry_off;
    t.state.gpr[0] = 5; // rax
    t.state.gpr[1] = 100; // rcx (loop iterations)
    t.state.gpr[4] = stack_top; // rsp
    t.state.gpr[9] = r9_addr; // r9
    t.state.xmm[0] = 0x0000_0001_0000_0002_0000_0003_0000_0004u128;
    t.state.ymm_hi[0] = 0x0000_0010_0000_0020_0000_0030_0000_0040u128;
    t.state.xmm[1] = 0x0000_0001_0000_0001_0000_0001_0000_0001u128;
    t.state.ymm_hi[1] = 0x0000_0005_0000_0005_0000_0005_0000_0005u128;
    t.state.fuel = 1_000_000;
    t.state.mxcsr = 0x1f80;
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: 0,
        mem_hi: 0,
        smc: core::ptr::null(),
    });
    let fetch = slice_fetch(base, img);
    let stop = cache.run(&mut t, &fetch, Some(stop_addr));
    let out = (stop, t.state.gpr[0], t.state.xmm[0], t.state.ymm_hi[0]);
    cache.detach(t);
    out
}

#[test]
fn cold_save_warm_load_zero_compiles_with_exits_ic_loops_avx_and_faults() {
    fault::install().expect("install fault handler");
    let dir = TempDir::new("warm");
    let base = 0x1_4000_0000u64;
    let (prog, entry_off, fault_off, stop_off) = sample_program();
    let (img, hints) = build_pe64(base, 0x6700_0001, &prog);

    // Allocate guest stack + readable data buffer for the normal path.
    let mut mem = vec![0u64; 0x1000];
    mem[0] = 1000u64;
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;

    let opts = Options {
        policy: Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    };

    // 1. Cold run: compile, execute normal + faulting paths, save `.armorcache`.
    let c1 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("cold cache");
    c1.add_pe_hints(hints.clone());

    let (s_ok1, rax1, xmm1, ymm_hi1) =
        run_prog(&c1, base, &img, entry_off, stop_off, stack_top, valid_r9);
    assert_eq!(s_ok1, Stop::Done);
    // Expected rax: 5 + 100*7 + 2*11 + 1000 = 1727
    assert_eq!(rax1, 1727);
    // Expected ymm0 = ymm0 + 2*ymm1 (both low and high 128-bit lanes)
    assert_eq!(xmm1, 0x0000_0003_0000_0004_0000_0005_0000_0006u128);
    assert_eq!(ymm_hi1, 0x0000_001a_0000_002a_0000_003a_0000_004au128);
    let cold_compiles = c1.stats.compiles.load(Ordering::Relaxed);
    assert!(
        cold_compiles >= 4,
        "expected >=4 cold regions, got {cold_compiles}"
    );
    assert!(c1.stats.loops_compiled.load(Ordering::Relaxed) >= 1);

    let saved = c1.save_disk_caches();
    assert_eq!(saved as u64, cold_compiles);
    assert_eq!(c1.stats.disk_files_saved.load(Ordering::Relaxed), 1);
    let cache_path = dir.0.join(c1.disk_file_name(&hints.identity));
    assert!(
        cache_path.is_file(),
        "missing cache file {}",
        cache_path.display()
    );

    // 2. Warm run on a brand-new Cache: MUST execute with ZERO compiles!
    let c2 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("warm cache");
    c2.add_pe_hints(hints.clone());

    let (s_ok2, rax2, xmm2, ymm_hi2) =
        run_prog(&c2, base, &img, entry_off, stop_off, stack_top, valid_r9);
    assert_eq!(s_ok2, Stop::Done);
    assert_eq!((rax2, xmm2, ymm_hi2), (rax1, xmm1, ymm_hi1));
    assert_eq!(
        c2.stats.compiles.load(Ordering::Relaxed),
        0,
        "warm load must perform 0 JIT compiles"
    );
    assert_eq!(c2.stats.disk_loaded.load(Ordering::Relaxed), cold_compiles);
    assert_eq!(c2.stats.disk_files_loaded.load(Ordering::Relaxed), 1);
    // Warm-loaded regions are laid out split, exactly like fresh ones: the
    // same hot and cold bytes (cold stubs relocated into the cold windows).
    assert!(c1.stats.cold_bytes.load(Ordering::Relaxed) > 0);
    assert_eq!(
        (
            c2.stats.hot_bytes.load(Ordering::Relaxed),
            c2.stats.cold_bytes.load(Ordering::Relaxed)
        ),
        (
            c1.stats.hot_bytes.load(Ordering::Relaxed),
            c1.stats.cold_bytes.load(Ordering::Relaxed)
        )
    );
    assert!(
        c2.stats.ic_patched.load(Ordering::Relaxed) >= 1,
        "IcSite must still patch on warm-loaded regions"
    );
    assert!(
        c2.stats.loops_compiled.load(Ordering::Relaxed) >= 1,
        "loop counter preserved on warm load"
    );
    // Unchanged warm cache must not rewrite disk on save.
    assert_eq!(c2.save_disk_caches(), 0);

    // 3. Fault recovery stub on warm-loaded region (`r9 = 0x1000` unmapped):
    //    must report exact `Reason::Access` at `base + 0x1000 + fault_off` with
    //    exact pre-fault registers (`rax = 5 + 700 + 22 = 727`) and STILL 0 compiles!
    let (s_flt, rax_flt, xmm_flt, ymm_flt) =
        run_prog(&c2, base, &img, entry_off, stop_off, stack_top, 0x1000);
    assert_eq!(
        s_flt,
        Stop::Fault {
            reason: Reason::Access,
            rip: base + 0x1000 + fault_off,
        }
    );
    assert_eq!(rax_flt, 727);
    assert_eq!((xmm_flt, ymm_flt), (xmm1, ymm_hi1));
    assert_eq!(c2.stats.compiles.load(Ordering::Relaxed), 0);
}

#[test]
fn invalidates_on_version_feature_opts_base_and_pe_mismatch() {
    let dir = TempDir::new("inval");
    let base = 0x1_4000_0000u64;
    let (prog, entry_off, _, stop_off) = sample_program();
    let (img, hints) = build_pe64(base, 0x6700_0002, &prog);
    let mut mem = vec![0u64; 0x1000];
    mem[0] = 1000u64;
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;

    let opts = Options {
        policy: Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    };

    // Populate with the actual FP capabilities, never synthetic AFP.
    let host = MacHost::with_cache_dir(&dir.0);
    let opts = Options {
        features: crate::afp::for_host(opts.features, host.features()),
        ..opts
    };
    let c0 = Cache::new(
        host,
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("cold");
    c0.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(&c0, base, &img, entry_off, stop_off, stack_top, valid_r9).0,
        Stop::Done
    );
    assert!(c0.save_disk_caches() > 0);

    // 1. Build tag mismatch -> misses disk cache, falls back to JIT.
    let c_ver = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG ^ 0xdead),
    )
    .expect("ver");
    c_ver.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(&c_ver, base, &img, entry_off, stop_off, stack_top, valid_r9).1,
        1727
    );
    assert_eq!(c_ver.stats.disk_loaded.load(Ordering::Relaxed), 0);
    assert!(c_ver.stats.compiles.load(Ordering::Relaxed) > 0);

    // 2. Disable AFP, or FlagM2 if AFP is already off. Never turn on a
    // feature the host lacks just to force a different cache key.
    let mut h_no_afp = MacHost::with_afp(false);
    h_no_afp.cache_dir = Some(dir.0.clone());
    let mut contrast = opts;
    contrast.features = crate::afp::for_host(opts.features, h_no_afp.features());
    if contrast.features == opts.features {
        contrast.features.flagm2 = false;
    }
    let c_feat = Cache::new(
        h_no_afp,
        cache_cfg(contrast, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("feat");
    assert_ne!(
        c0.disk_file_name(&hints.identity),
        c_feat.disk_file_name(&hints.identity),
        "feature profiles must key apart: {:?} vs {:?}",
        opts.features,
        contrast.features
    );
    c_feat.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(
            &c_feat, base, &img, entry_off, stop_off, stack_top, valid_r9
        )
        .1,
        1727
    );
    assert_eq!(c_feat.stats.disk_loaded.load(Ordering::Relaxed), 0);
    assert!(c_feat.stats.compiles.load(Ordering::Relaxed) > 0);

    // 3. Policy mismatch (`Strict` vs `Proven`) -> misses disk cache.
    let c_pol = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(
            Options {
                policy: Policy::Strict,
                ..opts
            },
            armor_runtime::diskcache::DEFAULT_BUILD_TAG,
        ),
    )
    .expect("pol");
    c_pol.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(&c_pol, base, &img, entry_off, stop_off, stack_top, valid_r9).1,
        1727
    );
    assert_eq!(c_pol.stats.disk_loaded.load(Ordering::Relaxed), 0);

    // 4. Updated PE timestamp/header -> misses disk cache.
    let (img_new, hints_new) = build_pe64(base, 0x6700_9999, &prog);
    let c_pe = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("pe");
    c_pe.add_pe_hints(hints_new);
    assert_eq!(
        run_prog(
            &c_pe, base, &img_new, entry_off, stop_off, stack_top, valid_r9
        )
        .1,
        1727
    );
    assert_eq!(c_pe.stats.disk_loaded.load(Ordering::Relaxed), 0);

    // 5. Rebased module load base -> misses disk cache.
    let base2 = base + 0x10_0000;
    let (img_reb, hints_reb) = build_pe64(base2, 0x6700_0002, &prog);
    let c_reb = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("rebased");
    c_reb.add_pe_hints(hints_reb);
    assert_eq!(
        run_prog(
            &c_reb, base2, &img_reb, entry_off, stop_off, stack_top, valid_r9
        )
        .1,
        1727
    );
    assert_eq!(c_reb.stats.disk_loaded.load(Ordering::Relaxed), 0);
}

#[test]
fn corrupt_and_truncated_cache_falls_back_gracefully() {
    let dir = TempDir::new("corrupt");
    let base = 0x1_4000_0000u64;
    let (prog, entry_off, _, stop_off) = sample_program();
    let (img, hints) = build_pe64(base, 0x6700_0003, &prog);
    let mut mem = vec![0u64; 0x1000];
    mem[0] = 1000u64;
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;

    let opts = Options {
        policy: Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    };

    let c0 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("cold");
    c0.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(&c0, base, &img, entry_off, stop_off, stack_top, valid_r9).1,
        1727
    );
    assert!(c0.save_disk_caches() > 0);

    let path = dir.0.join(c0.disk_file_name(&hints.identity));
    let orig = std::fs::read(&path).expect("read cache");

    // 1. Truncated file (half size).
    std::fs::write(&path, &orig[..orig.len() / 2]).expect("write trunc");
    let c1 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("trunc");
    c1.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(&c1, base, &img, entry_off, stop_off, stack_top, valid_r9).1,
        1727
    );
    assert_eq!(c1.stats.disk_loaded.load(Ordering::Relaxed), 0);
    assert!(c1.stats.compiles.load(Ordering::Relaxed) > 0);

    // 2. Single flipped bit in payload.
    let mut bad = orig.clone();
    let mid = bad.len() - 7;
    bad[mid] ^= 0x01;
    std::fs::write(&path, &bad).expect("write flip");
    let c2 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("flip");
    c2.add_pe_hints(hints.clone());
    assert_eq!(
        run_prog(&c2, base, &img, entry_off, stop_off, stack_top, valid_r9).1,
        1727
    );
    assert_eq!(c2.stats.disk_loaded.load(Ordering::Relaxed), 0);
    assert!(c2.stats.compiles.load(Ordering::Relaxed) > 0);

    // 3. Complete garbage bytes.
    std::fs::write(&path, b"not an armorcache file at all").expect("write junk");
    let c3 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("junk");
    c3.add_pe_hints(hints);
    assert_eq!(
        run_prog(&c3, base, &img, entry_off, stop_off, stack_top, valid_r9).1,
        1727
    );
    assert_eq!(c3.stats.disk_loaded.load(Ordering::Relaxed), 0);
    assert!(c3.stats.compiles.load(Ordering::Relaxed) > 0);
}

/// Incremental (delta) checkpoint: a warm process that compiles new regions
/// merges them into the existing `.armorcache`, a third process loads all of
/// them with 0 compiles, and an SMC invalidation filters the stale region out
/// of the next rewrite so it never resurrects from disk.
#[test]
fn delta_checkpoint_merges_and_smc_invalidation_filters() {
    fault::install().expect("install fault handler");
    let dir = TempDir::new("delta");
    let base = 0x1_4000_0000u64;
    let (prog, entry_off, _, stop_off) = sample_program();
    let (img, hints) = build_pe64(base, 0x6700_0004, &prog);
    let mut mem = vec![0u64; 0x1000];
    mem[0] = 1000u64;
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;
    let opts = Options {
        policy: Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    };
    let new_cache = || {
        let c = Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
        )
        .expect("cache");
        c.add_pe_hints(hints.clone());
        c
    };
    const LOOP_OFF: u64 = 0x20;

    // 1. Cold: only `loop_fn` (`+0x20`, returns straight to the stop address).
    let c1 = new_cache();
    let (s1, ..) = run_prog(&c1, base, &img, LOOP_OFF, stop_off, stack_top, valid_r9);
    assert_eq!(s1, Stop::Done);
    let n1 = c1.stats.compiles.load(Ordering::Relaxed);
    assert!(n1 >= 1);
    assert_eq!(c1.save_disk_caches() as u64, n1);

    // 2. Warm: loads `loop_fn`, compiles the rest of the program, merges the delta.
    let c2 = new_cache();
    let (s2, rax2, ..) = run_prog(&c2, base, &img, entry_off, stop_off, stack_top, valid_r9);
    assert_eq!((s2, rax2), (Stop::Done, 1727));
    assert_eq!(c2.stats.disk_loaded.load(Ordering::Relaxed), n1);
    let n2 = c2.stats.compiles.load(Ordering::Relaxed);
    assert!(n2 >= 3, "expected new regions, got {n2}");
    // The file now holds the old regions plus the delta.
    assert_eq!(c2.save_disk_caches() as u64, n1 + n2);
    // The delta was dropped after the write: nothing left to save.
    assert_eq!(c2.save_disk_caches(), 0);

    // 3. Second warm load: every region, zero compiles.
    let c3 = new_cache();
    let (s3, rax3, ..) = run_prog(&c3, base, &img, entry_off, stop_off, stack_top, valid_r9);
    assert_eq!((s3, rax3), (Stop::Done, 1727));
    assert_eq!(c3.stats.compiles.load(Ordering::Relaxed), 0);
    assert_eq!(c3.stats.disk_loaded.load(Ordering::Relaxed), n1 + n2);
    assert_eq!(c3.save_disk_caches(), 0);

    // 4. SMC invalidation of `loop_fn`'s bytes: the rewrite filters it out.
    let lo = base + 0x1000 + LOOP_OFF;
    c3.invalidate(None, lo, lo + 1);
    let kept = c3.save_disk_caches() as u64;
    assert!(kept >= 1 && kept < n1 + n2, "kept {kept} of {}", n1 + n2);

    // 5. Next warm run loads only the survivors and recompiles `loop_fn`.
    let c4 = new_cache();
    let (s4, rax4, ..) = run_prog(&c4, base, &img, entry_off, stop_off, stack_top, valid_r9);
    assert_eq!((s4, rax4), (Stop::Done, 1727));
    assert_eq!(c4.stats.disk_loaded.load(Ordering::Relaxed), kept);
    assert_eq!(c4.stats.compiles.load(Ordering::Relaxed), n1 + n2 - kept);
}

/// A mid-run checkpoint of a module this process loaded appends one segment
/// holding only its new regions: the old bytes stay as they were, and the
/// next process loads both segments with zero compiles. When another writer
/// changed the file first, the checkpoint leaves it alone (strictly
/// append-only mid-run) and `ProcessTerm` merges it.
#[test]
fn checkpoint_appends_a_segment_and_defers_when_the_file_changed() {
    fault::install().expect("install fault handler");
    let base = 0x1_4000_0000u64;
    let (prog, entry_off, _, stop_off) = sample_program();
    let (img, hints) = build_pe64(base, 0x6700_0005, &prog);
    let mut mem = vec![0u64; 0x1000];
    mem[0] = 1000u64;
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;
    let opts = Options {
        policy: Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    };
    const LOOP_OFF: u64 = 0x20;
    for other_writer in [false, true] {
        let dir = TempDir::new("append");
        let new_cache = || {
            let c = Cache::new(
                MacHost::with_cache_dir(&dir.0),
                cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
            )
            .expect("cache");
            c.add_pe_hints(hints.clone());
            c
        };
        // 1. Cold: only `loop_fn`, saved as one segment.
        let c1 = new_cache();
        let path = dir.0.join(c1.disk_file_name(&hints.identity));
        let (s1, ..) = run_prog(&c1, base, &img, LOOP_OFF, stop_off, stack_top, valid_r9);
        assert_eq!(s1, Stop::Done);
        let n1 = c1.stats.compiles.load(Ordering::Relaxed);
        assert_eq!(c1.save_disk_caches() as u64, n1);

        // 2. Warm: loads `loop_fn`, compiles the rest, checkpoints mid-run.
        let c2 = new_cache();
        let (s2, rax2, ..) = run_prog(&c2, base, &img, entry_off, stop_off, stack_top, valid_r9);
        assert_eq!((s2, rax2), (Stop::Done, 1727));
        assert_eq!(c2.stats.disk_loaded.load(Ordering::Relaxed), n1);
        let n2 = c2.stats.compiles.load(Ordering::Relaxed);
        assert!(n2 >= 3);
        let mut before = std::fs::read(&path).expect("cache file");
        if other_writer {
            before.extend_from_slice(b"garbage");
            std::fs::write(&path, &before).unwrap();
        }
        let written = c2.checkpoint_disk_caches_now() as u64;
        let after = std::fs::read(&path).expect("cache file");
        let appends = c2.stats.disk_appends.load(Ordering::Relaxed);
        let rewrites = c2.stats.disk_rewrites.load(Ordering::Relaxed);
        if other_writer {
            // Not the file it loaded: untouched, the delta waits for `ProcessTerm`.
            assert_eq!((written, appends, rewrites), (0, 0, 0));
            assert_eq!(after, before);
            assert_eq!(c2.stats.disk_ckpt_deferred.load(Ordering::Relaxed), 1);
            // Later checkpoints don't retry it either.
            assert_eq!(c2.checkpoint_disk_caches_now(), 0);
            assert_eq!(c2.save_disk_caches() as u64, n1 + n2);
            assert_eq!(c2.stats.disk_rewrites.load(Ordering::Relaxed), 1);
        } else {
            assert_eq!((written, appends, rewrites), (n2, 1, 0));
            assert!(after.len() > before.len());
            assert_eq!(&after[..before.len()], &before[..], "old bytes rewritten");
        }
        assert_eq!(c2.save_disk_caches(), 0, "nothing left for ProcessTerm");

        // 3. Next process: every region from disk, zero compiles.
        let c3 = new_cache();
        let (s3, rax3, ..) = run_prog(&c3, base, &img, entry_off, stop_off, stack_top, valid_r9);
        assert_eq!((s3, rax3), (Stop::Done, 1727));
        assert_eq!(c3.stats.compiles.load(Ordering::Relaxed), 0);
        assert_eq!(c3.stats.disk_loaded.load(Ordering::Relaxed), n1 + n2);

        // 4. `ProcessTerm` after an invalidation folds the segments into one
        //    that still loads.
        let lo = base + 0x1000 + LOOP_OFF;
        c3.invalidate(None, lo, lo + 1);
        let kept = c3.save_disk_caches() as u64;
        assert!(kept >= 1 && kept < n1 + n2);
        let c4 = new_cache();
        let (s4, rax4, ..) = run_prog(&c4, base, &img, entry_off, stop_off, stack_top, valid_r9);
        assert_eq!((s4, rax4), (Stop::Done, 1727));
        assert_eq!(c4.stats.disk_loaded.load(Ordering::Relaxed), kept);
    }
}

/// Shared setup for the tombstone and unaligned tests: the sample program's
/// image, a stack and data buffer, and a cache factory on `dir`.
struct Rig {
    base: u64,
    img: Vec<u8>,
    hints: ModuleHints,
    entry_off: u64,
    stop_off: u64,
    stack_top: u64,
    r9: u64,
    _mem: Vec<u64>,
    opts: Options,
}

impl Rig {
    fn new(timestamp: u32) -> Rig {
        let base = 0x1_4000_0000u64;
        let (prog, entry_off, _, stop_off) = sample_program();
        let (img, hints) = build_pe64(base, timestamp, &prog);
        let mut mem = vec![0u64; 0x1000];
        mem[0] = 1000u64;
        let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
        let r9 = mem.as_ptr() as u64;
        Rig {
            base,
            img,
            hints,
            entry_off,
            stop_off,
            stack_top,
            r9,
            _mem: mem,
            opts: Options {
                policy: Policy::Proven,
                in_region_loops: true,
                indirect_ic: true,
                avx: true,
                ..Options::default()
            },
        }
    }
    fn cache(&self, dir: &TempDir) -> Cache<MacHost> {
        let c = Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(self.opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
        )
        .expect("cache");
        c.add_pe_hints(self.hints.clone());
        c
    }
    /// Run from `entry` (offset in `.text`); returns rax.
    fn run(&self, c: &Cache<MacHost>, entry: u64) -> u64 {
        let (s, rax, ..) = run_prog(
            c,
            self.base,
            &self.img,
            entry,
            self.stop_off,
            self.stack_top,
            self.r9,
        );
        assert_eq!(s, Stop::Done);
        rax
    }
}

fn stat(a: &AtomicU64) -> u64 {
    a.load(Ordering::Relaxed)
}

/// Q3: an invalidation of an on-disk region no longer forces a mid-run full
/// rewrite. The checkpoint appends one segment carrying the new regions and
/// a tombstone (old bytes untouched); the next process skips the tombstoned
/// region. If the region was retranslated before the checkpoint, the new
/// record sits in the same segment, outlives the tombstone and loads warm.
/// `ProcessTerm` then compacts the segments into one.
#[test]
fn mid_run_checkpoints_append_tombstones_and_never_rewrite() {
    fault::install().expect("install fault handler");
    const LOOP_OFF: u64 = 0x20;
    for retranslate in [false, true] {
        let rig = Rig::new(0x6700_0010);
        let dir = TempDir::new("tomb");
        // 1. Cold: only `loop_fn`, saved as one segment.
        let c1 = rig.cache(&dir);
        let path = dir.0.join(c1.disk_file_name(&rig.hints.identity));
        rig.run(&c1, LOOP_OFF);
        let n1 = stat(&c1.stats.compiles);
        assert_eq!(c1.save_disk_caches() as u64, n1);

        // 2. Warm: loads `loop_fn`, compiles the rest, then SMC hits
        //    `loop_fn`'s bytes (unlinked; its record must go).
        let c2 = rig.cache(&dir);
        assert_eq!(rig.run(&c2, rig.entry_off), 1727);
        let n2 = stat(&c2.stats.compiles);
        assert_eq!(stat(&c2.stats.disk_loaded), n1);
        let lo = rig.base + 0x1000 + LOOP_OFF;
        c2.invalidate(None, lo, lo + 1);
        if retranslate {
            // `loop_fn` and every region whose guest span covers it (the
            // `jmp` at +0x10 runs on to +0x60) recompile.
            assert_eq!(rig.run(&c2, rig.entry_off), 1727);
            assert!(stat(&c2.stats.compiles) > n2, "loop_fn recompiled");
        }
        let before = std::fs::read(&path).expect("cache file");
        let written = c2.checkpoint_disk_caches_now() as u64;
        let after = std::fs::read(&path).expect("cache file");
        if retranslate {
            assert_eq!(written, n1 + n2, "every region, newer than the tombstone");
        } else {
            assert!(written >= 1 && written < n2, "written {written} of {n2}");
        }
        assert_eq!(stat(&c2.stats.disk_appends), 1);
        assert_eq!(stat(&c2.stats.disk_tombstones), 1);
        assert_eq!(stat(&c2.stats.disk_rewrites), 0, "mid-run full rewrite");
        assert_eq!(stat(&c2.stats.disk_ckpt_deferred), 0);
        assert_eq!(&after[..before.len()], &before[..], "old bytes rewritten");
        // The tombstone is applied: nothing left for `ProcessTerm`.
        assert_eq!(c2.save_disk_caches(), 0);

        // 3. Next process: two segments; `loop_fn` comes back from disk only
        //    if it was retranslated before the checkpoint.
        let c3 = rig.cache(&dir);
        assert_eq!(rig.run(&c3, rig.entry_off), 1727);
        assert_eq!(stat(&c3.stats.disk_segments_loaded), 2);
        assert_eq!(stat(&c3.stats.disk_loaded), written);
        assert_eq!(
            stat(&c3.stats.disk_loaded) + stat(&c3.stats.compiles),
            n1 + n2
        );
        if retranslate {
            assert_eq!(stat(&c3.stats.compiles), 0);
        } else {
            assert!(c3.lookup(lo).is_some() && stat(&c3.stats.compiles) >= 1);
        }

        // 4. `ProcessTerm` folds the segments (and the recompiles) into one.
        let saved = c3.save_disk_caches() as u64;
        if retranslate {
            assert_eq!(saved, 0, "clean warm run writes nothing");
        } else {
            assert_eq!(saved, n1 + n2);
            assert_eq!(stat(&c3.stats.disk_rewrites), 1);
            let c4 = rig.cache(&dir);
            assert_eq!(rig.run(&c4, rig.entry_off), 1727);
            assert_eq!(stat(&c4.stats.compiles), 0);
            assert_eq!(stat(&c4.stats.disk_segments_loaded), 1);
            assert_eq!(stat(&c4.stats.disk_loaded), n1 + n2);
        }
    }
}

/// A/B launches alternating a switch (default, then
/// `ARMOR_STACK_TSO` flipped, then default again) each found the other
/// arm's file under the one per-module name, missed (`disk_loaded=0`),
/// and replaced it, first at a mid-run checkpoint and again at
/// `ProcessTerm`, so the launch after missed too. Each configuration now
/// keeps its own file: the second launch of either arm loads warm.
#[test]
fn alternating_switches_keep_each_configs_cache() {
    fault::install().expect("install fault handler");
    let rig = Rig::new(0x6700_0020);
    let dir = TempDir::new("arms");
    let cache = |relax_stack_tso: bool| {
        let c = Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(
                Options {
                    relax_stack_tso,
                    ..rig.opts
                },
                armor_runtime::diskcache::DEFAULT_BUILD_TAG,
            ),
        )
        .expect("cache");
        c.add_pe_hints(rig.hints.clone());
        c
    };
    // A process the way a game exits: a mid-run checkpoint, then `ProcessTerm`.
    let launch = |relax: bool| {
        let c = cache(relax);
        assert_eq!(rig.run(&c, rig.entry_off), 1727);
        c.checkpoint_disk_caches_now();
        c.save_disk_caches();
        (
            stat(&c.stats.disk_loaded),
            stat(&c.stats.compiles),
            c.disk_file_name(&rig.hints.identity),
        )
    };

    // 1. Cold default.
    let (loaded, n, name_a) = launch(false);
    assert_eq!(loaded, 0);
    assert!(n >= 4);
    // 2. The other arm: a different key, so a miss, written to its own file.
    let (loaded, compiles, name_b) = launch(true);
    assert_eq!((loaded, compiles), (0, n));
    // 3. Default again: its file survived the other arm (was disk_loaded=0).
    let (loaded, compiles, _) = launch(false);
    assert_eq!((loaded, compiles), (n, 0));
    // 4. And the other arm's file survived the default.
    let (loaded, compiles, _) = launch(true);
    assert_eq!((loaded, compiles), (n, 0));
    assert_ne!(name_a, name_b);
    assert!(dir.0.join(&name_a).is_file() && dir.0.join(&name_b).is_file());
}

/// 1st launch -> 2nd launch with a code page made writable before the 2nd
/// launch's first miss in the module (a protect, an SMC write). Before
/// 2026-12-12 the one record on that page made the whole file decode to
/// `None`: the 2nd launch loaded nothing, wrote a fresh file, and only the
/// 3rd launch loaded. Now the 2nd launch skips that record and loads the
/// rest; its `ProcessTerm` drops the record, and the 3rd launch loads the
/// survivors and recompiles only the tainted page's code.
#[test]
fn second_launch_loads_when_a_code_page_went_writable() {
    fault::install().expect("install fault handler");
    let dir = TempDir::new("taint");
    let base = 0x1_4000_0000u64;
    // .text page 1: call page 2, add rax, 1, ret. Page 2: add rax, 7, ret.
    let page1: &[u8] = &[
        0xe8, 0xfb, 0x0f, 0x00, 0x00, // call +0x1000 (next 0x05)
        0x48, 0x83, 0xc0, 0x01, // add rax, 1
        0xc3, // ret
    ];
    let mut text = vec![0x90u8; 0x80];
    text[..page1.len()].copy_from_slice(page1);
    let (mut img, mut hints) = build_pe64(base, 0x6700_0030, &text);
    img[0x2000..0x2005].copy_from_slice(&[0x48, 0x83, 0xc0, 0x07, 0xc3]);
    // Both pages hold code (`build_pe64`'s second one is `.rdata`).
    hints.exec_ranges = vec![armor_core::policy::AddrRange::new(
        base + 0x1000,
        base + 0x3000,
    )];
    hints.readonly_ranges.clear();
    let mut mem = vec![0u64; 0x1000];
    let stack_top = (mem.as_mut_ptr() as u64 + 0x4000) & !15;
    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let launch = |taint_page2: bool| {
        let c = Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
        )
        .expect("cache");
        c.add_pe_hints(hints.clone());
        if taint_page2 {
            // `NotifyMemoryProtect` to RW before the first miss.
            c.invalidate_readonly_hints(base + 0x2000, base + 0x2001);
        }
        let (stop, rax, ..) = run_prog(&c, base, &img, 0, 0x78, stack_top, 0);
        assert_eq!((stop, rax), (Stop::Done, 5 + 7 + 1));
        c.save_disk_caches();
        (stat(&c.stats.disk_loaded), stat(&c.stats.compiles))
    };
    // 1st launch: cold.
    let (loaded, n) = launch(false);
    assert_eq!(loaded, 0);
    assert!(n >= 3, "page 1 entry, page 2, the return site: {n}");
    // 2nd launch: everything but page 2 loads (was disk_loaded=0).
    let (loaded, compiles) = launch(true);
    assert_eq!((loaded, compiles), (n - 1, 1));
    // 3rd launch (page 2 untouched): the survivors load, page 2 recompiles.
    let (loaded, compiles) = launch(false);
    assert_eq!((loaded, compiles), (n - 1, 1));
    drop(mem);
}

/// Q3: unaligned sites persist. A site marked unaligned (as the SIGBUS
/// handler does) is noted for the module's file; its region recompiles
/// split and is cached with `FLAG_SPLIT`. The next process seeds the site
/// (no fault needed: `unaligned_loaded`, `unaligned` stays 0), loads the
/// split region warm with zero compiles, and computes the same result.
#[test]
fn unaligned_sites_and_split_regions_persist_across_runs() {
    fault::install().expect("install fault handler");
    let rig = Rig::new(0x6700_0011);
    let dir = TempDir::new("unaligned");
    const MEM_OP: u64 = 0x60; // `mov r8, [r9]`

    // 1. Cold run, then a 16-byte-crossing fault at `mem_op`'s load.
    let c1 = rig.cache(&dir);
    assert_eq!(rig.run(&c1, rig.entry_off), 1727);
    let n1 = stat(&c1.stats.compiles);
    let rip = rig.base + 0x1000 + MEM_OP;
    c1.mark_unaligned(rip);
    assert_eq!(stat(&c1.stats.unaligned), 1);
    // The region holding it recompiles with split accesses.
    assert_eq!(rig.run(&c1, rig.entry_off), 1727);
    assert_eq!(stat(&c1.stats.compiles), n1 + 1);
    assert_eq!(c1.save_disk_caches() as u64, n1);

    // 2. Warm: the site is known before anything runs; every region,
    //    the split one included, loads from disk.
    let c2 = rig.cache(&dir);
    assert_eq!(rig.run(&c2, rig.entry_off), 1727);
    assert_eq!(stat(&c2.stats.compiles), 0);
    assert_eq!(stat(&c2.stats.disk_loaded), n1);
    assert_eq!(stat(&c2.stats.unaligned_loaded), 1);
    assert_eq!(stat(&c2.stats.unaligned), 0);
    // Nothing new: no write.
    assert_eq!(c2.save_disk_caches(), 0);
}

/// Warm `.armorcache` load followed by `VirtualProtect(.rdata, RW)` (e.g. CoreCLR
/// `EEStartup`): only `used_ro_hint` regions are unlinked, non-RO warm regions
/// stay live, and `flushes == 0`.
#[test]
fn disk_cache_selective_ro_unlink_preserves_warm_regions() {
    fault::install().expect("install fault handler");
    let dir = TempDir::new("ro_selective");
    // Use high VA outside macOS's low/shared regions and distinct from oracle's 0x80_0000_0000.
    let base = 0x81_0000_0000u64;
    let mut text = vec![0x90u8; 0x80];
    // +0x00 (non-RO): add rax, 7; ret
    let plain: &[u8] = &[0x48, 0x83, 0xc0, 0x07, 0xc3];
    text[0x00..plain.len()].copy_from_slice(plain);
    // +0x20 (RO-hint): mov rax, [rip + (0x1000 - 0x27)]; ret -> reads base + 0x2000 (.rdata)
    let disp = (0x1000i32 - 0x27).to_le_bytes();
    let ro_fn: [u8; 8] = [0x48, 0x8b, 0x05, disp[0], disp[1], disp[2], disp[3], 0xc3];
    text[0x20..0x20 + ro_fn.len()].copy_from_slice(&ro_fn);

    let (mut img, hints) = build_pe64(base, 0x6700_0005, &text);
    // Map a 16 KiB (macOS page-aligned) backing image at `base` so `.rdata` at `base + 0x2000` is readable.
    let mut ro_map = crate::host::Mapping::new(base, 1).expect("map image");
    ro_map.bytes_mut()[0x2000..0x2008].copy_from_slice(&0x55aa_1234_9988_7766u64.to_le_bytes());
    img[0x2000..0x2008].copy_from_slice(&0x55aa_1234_9988_7766u64.to_le_bytes());

    let mem = vec![0u64; 0x1000];
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;
    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let new_cache = || {
        let c = Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
        )
        .expect("cache");
        c.add_pe_hints(hints.clone());
        c
    };

    // 1. Cold run: compile both `plain` and `ro_fn`, then save `.armorcache`.
    let c1 = new_cache();
    assert_eq!(
        run_prog(&c1, base, &img, 0x00, 0x70, stack_top, valid_r9).1,
        12
    );
    assert_eq!(
        run_prog(&c1, base, &img, 0x20, 0x70, stack_top, valid_r9).1,
        0x55aa_1234_9988_7766
    );
    assert_eq!(c1.save_disk_caches(), 2);

    // 2. Warm run: `.armorcache` loads both regions (0 compiles).
    let c2 = new_cache();
    assert_eq!(
        run_prog(&c2, base, &img, 0x00, 0x70, stack_top, valid_r9).1,
        12
    );
    assert_eq!(c2.stats.compiles.load(Ordering::Relaxed), 0);
    assert_eq!(c2.stats.disk_loaded.load(Ordering::Relaxed), 2);
    let plain_entry = c2.lookup(base + 0x1000).expect("plain loaded from disk");
    let ro_entry = c2.lookup(base + 0x1020).expect("ro_fn loaded from disk");
    assert_ne!(plain_entry, ro_entry);

    // 3. `VirtualProtect(.rdata, 8, RW)`: unlinks ONLY `ro_fn`, preserves `plain`, 0 flushes!
    assert_eq!(
        c2.invalidate_readonly_hints(base + 0x2000, base + 0x2008),
        1
    );
    assert_eq!(c2.stats.flushes.load(Ordering::Relaxed), 0);
    assert_eq!(c2.lookup(base + 0x1000), Some(plain_entry));
    assert!(c2.lookup(base + 0x1020).is_none());
    // Re-running `plain` hits L2 (0 compiles); re-running `ro_fn` recompiles just `ro_fn`.
    assert_eq!(
        run_prog(&c2, base, &img, 0x00, 0x70, stack_top, valid_r9).1,
        12
    );
    assert_eq!(c2.stats.compiles.load(Ordering::Relaxed), 0);
    assert_eq!(
        run_prog(&c2, base, &img, 0x20, 0x70, stack_top, valid_r9).1,
        0x55aa_1234_9988_7766
    );
    assert_eq!(c2.stats.compiles.load(Ordering::Relaxed), 1);
    assert_eq!(c2.stats.flushes.load(Ordering::Relaxed), 0);
}

/// Cost of one mid-run checkpoint on the thread that runs it: the full merge
/// (read the module's file, re-hash it, copy every record, write it all) vs
/// one appended segment. Synthetic regions sized like LEGO/Unity's (~1 KiB).
///
/// `cargo test --release -p armor-exec checkpoint_cost_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn checkpoint_cost_bench() {
    use armor_runtime::Host;
    use armor_runtime::diskcache::{DiskRegion, encode, encode_segment, merge_encode};
    use std::time::Instant;
    let (key, exec) = bench_module();
    let region = |i: u32| bench_region(key.module_load_base, i);
    println!("| file | new regions | full merge ms (read + hash + copy + write) | append ms | x |");
    println!("|---:|---:|---:|---:|---:|");
    for mb in [8usize, 32, 64] {
        let n_old = (mb << 20) / region(0).serialized_size();
        let old: Vec<DiskRegion> = (0..n_old as u32).map(region).collect();
        let blob = encode(&key, &old).expect("encode");
        drop(old);
        let t = Instant::now();
        let n = armor_runtime::diskcache::decode(&blob, &key, &exec).map_or(0, |r| r.len());
        assert_eq!(n, n_old);
        println!(
            "<!-- warm-load decode of {mb} MiB ({n_old} regions): {:.1} ms -->",
            t.elapsed().as_secs_f64() * 1e3
        );
        for delta in [64u32, 512] {
            let pending: Vec<DiskRegion> = (0..delta).map(|i| region(n_old as u32 + i)).collect();
            let dir = TempDir::new("ckpt");
            let host = MacHost::with_cache_dir(&dir.0);
            let name = "bench.armorcache";
            let (mut full, mut app) = (Vec::new(), Vec::new());
            for _ in 0..5 {
                assert!(host.cache_write_atomic(name, &blob));
                let t = Instant::now();
                let existing = host.cache_read(name, 128 << 20);
                let m = merge_encode(&key, existing.as_deref(), &exec, &[], &pending, &[]);
                assert!(host.cache_write_atomic(name, &m.blob));
                full.push(t.elapsed().as_secs_f64() * 1e3);
                assert!(host.cache_write_atomic(name, &blob));
                let t = Instant::now();
                let (seg, _) = encode_segment(&key, &exec, &pending, &[], &[]).expect("segment");
                assert!(host.cache_append(name, blob.len(), &seg));
                app.push(t.elapsed().as_secs_f64() * 1e3);
            }
            full.sort_by(f64::total_cmp);
            app.sort_by(f64::total_cmp);
            println!(
                "| {} MiB | {delta} | {:.1} | {:.2} | {:.0}x |",
                mb,
                full[2],
                app[2],
                full[2] / app[2]
            );
        }
    }
}

/// The synthetic module both cache benches use: a 1 GiB image and its key.
fn bench_module() -> (
    armor_runtime::diskcache::CacheKey,
    Vec<armor_core::policy::AddrRange>,
) {
    let base = 0x1_4000_0000u64;
    let size = 0x4000_0000u32;
    let id = armor_runtime::hints::PeIdentity {
        image_base: base,
        time_date_stamp: 0x6700_1234,
        size_of_image: size,
        checksum: 1,
        header_hash: 2,
    };
    let key = armor_runtime::diskcache::CacheKey::for_module(
        armor_runtime::diskcache::DEFAULT_BUILD_TAG,
        &Config::default(),
        armor_runtime::host::HostFeatures::default(),
        id,
    );
    let exec = vec![armor_core::policy::AddrRange::new(base, base + size as u64)];
    (key, exec)
}

/// Region `i` of [`bench_module`]: ~1 KiB, sized like LEGO's and Unity's.
fn bench_region(base: u64, i: u32) -> armor_runtime::diskcache::DiskRegion {
    use armor_core::backend::ExitSite;
    let rva = 0x1000 + i * 0x40;
    armor_runtime::diskcache::DiskRegion {
        rip_rva: rva,
        guest_len: 0x30,
        guest_insts: 10,
        sets_mxcsr: false,
        pure_x87: false,
        x87_sync: false,
        skip_l1_poll: false,
        used_ro_hint: false,
        compiled_loop: false,
        split: false,
        code: vec![0x1fu8; 1024],
        exits: (0..3)
            .map(|k| ExitSite {
                offset: 600 + 4 * k,
                target: base + rva as u64 + 0x30,
            })
            .collect(),
        ic_sites: Vec::new(),
        pcs: (0..10).map(|k| (40 * k, rva + 4 * k)).collect(),
        faults: (0..6).map(|k| (40 + 40 * k, 800 + 4 * k)).collect(),
        hot_len: 640,
        relocs: (0..6).map(|k| 100 + 4 * k).collect(),
        verify: None,
        entry_flags_live: 0x3f,
        extra_spans: [(0, 0); armor_core::ir::MAX_EXTRA_SPANS],
        extra_spans_len: 0,
        used_ext_flags: false,
        uses_fp: None,
    }
}

/// Warm load of the same regions as one segment vs split over 2, 8 and 64
/// appended segments (the most a file gets before a full merge), and the
/// `ProcessTerm` compaction of the 64-segment file. Answers whether a
/// multi-segment `.armorcache` loads slower (Bet #8, Muck R7).
///
/// `cargo test --release -p armor-exec segment_load_cost_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn segment_load_cost_bench() {
    use armor_runtime::diskcache::{DiskRegion, decode_with_layout, encode, merge_encode};
    use std::time::Instant;
    let (key, exec) = bench_module();
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!("| file | segments | load ms | vs 1 segment |");
    println!("|---:|---:|---:|---:|");
    for mb in [8usize, 32, 64] {
        let one = bench_region(key.module_load_base, 0).serialized_size();
        let n = (mb << 20) / one;
        let all: Vec<DiskRegion> = (0..n as u32)
            .map(|i| bench_region(key.module_load_base, i))
            .collect();
        let mut base_ms = 0.0;
        for segs in [1usize, 2, 8, 64] {
            let mut blob = Vec::new();
            for chunk in all.chunks(n.div_ceil(segs)) {
                blob.extend(encode(&key, chunk).expect("encode"));
            }
            let mut t = Vec::new();
            for _ in 0..5 {
                let s = Instant::now();
                let (r, l) = decode_with_layout(&blob, &key, &exec).expect("decode");
                t.push(s.elapsed().as_secs_f64() * 1e3);
                assert_eq!((r.len(), l.segments as usize), (n, segs));
                assert_eq!(l.appendable_len, Some(blob.len()));
            }
            let ms = median(t);
            if segs == 1 {
                base_ms = ms;
            }
            println!(
                "| {mb} MiB | {segs} | {ms:.1} | {:+.0} % |",
                (ms / base_ms - 1.0) * 100.0
            );
            if segs == 64 {
                let mut t = Vec::new();
                for _ in 0..5 {
                    let s = Instant::now();
                    let m = merge_encode(&key, Some(&blob), &exec, &[], &[], &[]);
                    t.push(s.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(m.rvas.len(), n);
                }
                println!(
                    "<!-- {mb} MiB, 64 segments: compaction (merge, no I/O) {:.1} ms -->",
                    median(t)
                );
            }
        }
    }
}

/// A packed image's code (MH Rise: every section RWX but SteamStub's `.bind`)
/// persists as byte-verified records: `.text` is RWX, so nothing is immutable
/// (`exec_ranges` empty) and before format 8 nothing was cached. A warm
/// launch over the same bytes runs with zero translations; a launch whose
/// bytes differ in one function translates that function (the record does
/// not match) and runs the new code, and its file then holds the new record.
/// `ARMOR_CACHE=0` (`disk_cache: false`) neither loads nor saves.
#[test]
fn rwx_text_persists_verified_records_and_rechecks_bytes() {
    fault::install().expect("install fault handler");
    let dir = TempDir::new("rwx");
    let base = 0x1_4000_0000u64;
    let (prog, entry_off, _, stop_off) = sample_program();
    let (img, hints) = build_pe64_text(base, 0x6700_0040, &prog, 0xe000_0020);
    assert!(hints.exec_ranges.is_empty(), "RWX .text is not immutable");
    assert_eq!(
        hints.code_ranges,
        vec![armor_core::policy::AddrRange::new(
            base + 0x1000,
            base + 0x2000
        )]
    );
    // The same image with `helper`'s `add rax, 11` turned into `add rax, 13`.
    let mut patched = img.clone();
    assert_eq!(patched[0x1000 + 0x47], 11);
    patched[0x1000 + 0x47] = 13;

    let mut mem = vec![0u64; 0x1000];
    mem[0] = 1000u64;
    let stack_top = (mem.as_ptr() as u64 + 0x4000) & !15;
    let valid_r9 = mem.as_ptr() as u64;
    let opts = Options {
        policy: Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        avx: true,
        ..Options::default()
    };
    struct Launch {
        rax: u64,
        translations: u64,
        verified: u64,
        misses: u64,
        loaded: u64,
        saved: usize,
    }
    let launch = |image: &[u8], disk: bool| {
        let mut cfg = cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG);
        cfg.disk_cache = disk;
        let c = Cache::new(MacHost::with_cache_dir(&dir.0), cfg).expect("cache");
        c.add_pe_hints(hints.clone());
        let (stop, rax, ..) = run_prog(&c, base, image, entry_off, stop_off, stack_top, valid_r9);
        assert_eq!(stop, Stop::Done);
        let saved = c.save_disk_caches();
        Launch {
            rax,
            translations: stat(&c.stats.translations),
            verified: stat(&c.stats.disk_verified),
            misses: stat(&c.stats.disk_verify_misses),
            loaded: stat(&c.stats.disk_verified_loaded),
            saved,
        }
    };
    let file = dir.0.join(
        Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
        )
        .unwrap()
        .disk_file_name(&hints.identity),
    );

    // `ARMOR_CACHE=0`: no file.
    let off = launch(&img, false);
    assert_eq!((off.rax, off.saved, off.loaded), (1727, 0, 0));
    assert!(!file.exists());

    // Cold: every region translated and staged as a verified record.
    let cold = launch(&img, true);
    assert_eq!(cold.rax, 1727); // 5 + 100*7 + 2*11 + 1000
    assert!(cold.translations >= 4, "{}", cold.translations);
    assert_eq!(cold.saved as u64, cold.translations);
    assert_eq!((cold.verified, cold.loaded), (0, 0));
    let bytes1 = std::fs::read(&file).expect("cache file");

    // Warm, same bytes: every miss takes its record, nothing translates,
    // and the file is not rewritten.
    let warm = launch(&img, true);
    assert_eq!(warm.rax, 1727);
    assert_eq!(warm.loaded, cold.translations);
    assert_eq!(
        (warm.translations, warm.verified, warm.misses, warm.saved),
        (0, cold.translations, 0, 0)
    );
    assert_eq!(std::fs::read(&file).unwrap(), bytes1);

    // `helper` changed: the records over its bytes miss and translate
    // (`helper` itself and the region at +0x10, whose `jmp +0x60` spans it);
    // the result is the new code's (5 + 700 + 2*13 + 1000), never 1727.
    let changed = launch(&patched, true);
    assert_eq!(changed.rax, 1731);
    assert_eq!((changed.misses, changed.translations), (2, 2));
    assert_eq!(changed.verified, cold.translations - 2);
    // The rewrite holds as many records: the 2 new ones replaced the old.
    assert_eq!(changed.saved as u64, cold.translations);

    // The file now holds the new regions: patched bytes hit everywhere, and
    // the original bytes miss on them again (no stale record resurrects).
    let again = launch(&patched, true);
    assert_eq!((again.rax, again.translations, again.misses), (1731, 0, 0));
    let back = launch(&img, true);
    assert_eq!((back.rax, back.misses, back.translations), (1727, 2, 2));
    drop(mem);
}

/// What a verified record saves: `n` functions in an RWX code section, each
/// run once per launch (a boot's cold code). Cold translates every one;
/// warm takes each from its record (bytes compared, then published);
/// `changed` has every function's bytes changed (all miss and translate).
/// `cargo test --release -p armor-exec verified_record_cost_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn verified_record_cost_bench() {
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::PeIdentity;
    fault::install().expect("install fault handler");
    let dir = TempDir::new("vbench");
    let base = 0x1_4000_0000u64;
    const STRIDE: usize = 64;
    let n = 20_000usize;
    let size = 0x1000 + n * STRIDE + 0x1000;
    // Each function: 10 instructions of ALU, a load, a branch and a ret.
    let func = |k: u32, salt: u32| -> Vec<u8> {
        let imm = k.wrapping_mul(7919) ^ salt;
        let mut f = vec![0x8d, 0x81]; // lea eax, [rcx + imm32]
        f.extend_from_slice(&imm.to_le_bytes());
        f.extend_from_slice(&[0x6b, 0xc0, 0x07]); // imul eax, eax, 7
        f.extend_from_slice(&[0x31, 0xd0]); // xor eax, edx
        f.extend_from_slice(&[0x48, 0x01, 0xc8]); // add rax, rcx
        f.extend_from_slice(&[0x48, 0x8b, 0x14, 0x24]); // mov rdx, [rsp]
        f.extend_from_slice(&[0xc1, 0xe0, 0x03]); // shl eax, 3
        f.extend_from_slice(&[0x3d]); // cmp eax, imm32
        f.extend_from_slice(&imm.rotate_left(7).to_le_bytes());
        f.extend_from_slice(&[0x74, 0x03]); // je +3
        f.extend_from_slice(&[0x48, 0xff, 0xc0]); // inc rax
        f.extend_from_slice(&[0x0f, 0xaf, 0xc1]); // imul eax, ecx
        f.push(0xc3); // ret
        assert!(f.len() <= STRIDE);
        f
    };
    let image = |salt: u32| {
        let mut img = vec![0xccu8; size];
        for k in 0..n as u32 {
            let off = 0x1000 + k as usize * STRIDE;
            let f = func(k, salt);
            img[off..off + f.len()].copy_from_slice(&f);
        }
        img
    };
    let hints = ModuleHints {
        base,
        end: base + size as u64,
        identity: PeIdentity {
            image_base: base,
            time_date_stamp: 0x6700_0050,
            size_of_image: size as u32,
            checksum: 0,
            header_hash: 0x7277_7862_656e,
        },
        code_ranges: vec![AddrRange::new(base + 0x1000, base + size as u64)],
        ..ModuleHints::default()
    };
    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let mut mem = vec![0u64; 0x1000];
    let stack_top = (mem.as_mut_ptr() as u64 + 0x4000) & !15;
    let launch = |img: &[u8]| {
        let mut cfg = cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG);
        cfg.arena_size = 64 << 20;
        let c = Cache::new(MacHost::with_cache_dir(&dir.0), cfg).expect("cache");
        c.add_pe_hints(hints.clone());
        let stop = base + 0x800;
        let fetch = slice_fetch(base, img);
        let mut t = c.attach().expect("attach");
        let t0 = std::time::Instant::now();
        for k in 0..n as u64 {
            // SAFETY: `stack_top` lies in `mem`.
            unsafe { *(stack_top as *mut u64) = stop };
            t.state.rip = base + 0x1000 + k * STRIDE as u64;
            t.state.gpr[1] = k;
            t.state.gpr[4] = stack_top;
            t.state.fuel = 1_000_000;
            t.state.mxcsr = 0x1f80;
            assert_eq!(c.run(&mut t, &fetch, Some(stop)), Stop::Done);
        }
        let run_ms = t0.elapsed().as_secs_f64() * 1e3;
        c.detach(t);
        let t1 = std::time::Instant::now();
        let saved = c.save_disk_caches();
        let save_ms = t1.elapsed().as_secs_f64() * 1e3;
        let s = &c.stats;
        println!(
            "| {run_ms:.0} | {:.0} | {} | {} | {} | {:.1} | {save_ms:.0} | {saved} |",
            stat(&s.compile_ns) as f64 / 1e6,
            stat(&s.translations),
            stat(&s.disk_verified),
            stat(&s.disk_verify_misses),
            stat(&s.disk_load_ns) as f64 / 1e6,
        );
    };
    println!("{n} functions, one call each");
    println!(
        "| run ms | compile ms | translations | verified hits | verify misses | load ms | save ms | file records |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    let (a, b) = (image(0), image(0x55));
    launch(&a); // cold
    launch(&a); // warm
    launch(&b); // every function changed
    let file = dir.0.join(
        Cache::new(
            MacHost::with_cache_dir(&dir.0),
            cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
        )
        .unwrap()
        .disk_file_name(&hints.identity),
    );
    println!(
        "file: {} KiB",
        std::fs::metadata(&file).map_or(0, |m| m.len() >> 10)
    );
    drop(mem);
}

/// End-to-end B4 verification on `MacHost`:
/// 1. Cross-region `entry_flags_live` propagates from Target B (`xor eax,eax`)
///    into Region A (`sub rcx, 1; jmp B`), shrinking Region A; SMC invalidating
///    Target B atomically unlinks Region A via `flag_deps_by_page` so recompiling
///    Target B with `adc` produces exact RFLAGS!
/// 2. Forward + backward non-contiguous superblock executes with exact
///    backward `guest_pc_at`, invalidates when its distant extra span is
///    invalidated, round-trips through `.armorcache` v9 via zero-copy `mmap`,
///    and cleanly ignores stale v8 files.
#[test]
fn b4_v9_mmap_entry_flags_live_and_superblock_smc() {
    use armor_core::Options;
    use armor_core::policy::{AddrRange, Policy};
    use armor_runtime::hints::{ModuleHints, PeIdentity};
    use armor_runtime::{Cache, Host, Stop, slice_fetch};

    let dir = TempDir::new("b4_v9_e2e");
    let base = 0x1_4200_0000u64;
    let size = 0x10_000usize;
    let pc_a = base + 0x2000;
    let pc_b = base + 0x5000;
    let pc_sb = base + 0x6000;
    let pc_fwd = base + 0x8000;
    let pc_bwd = base + 0x3000;
    let stop = base + 0x0800;

    let mut img = vec![0xccu8; size];
    // Region A at pc_a: `sub rcx, 1; call pc_b; ret` (sets CF when rcx == 0;
    // `CallDirect` stays a separate region so cross-region `entry_flags_live`
    // + `flag_deps_by_page` are exercised directly).
    let rel_ab = (pc_b as i64 - (pc_a as i64 + 9)) as i32;
    img[0x2000..0x2004].copy_from_slice(&[0x48, 0x83, 0xe9, 0x01]);
    img[0x2004] = 0xe8;
    img[0x2005..0x2009].copy_from_slice(&rel_ab.to_le_bytes());
    img[0x2009] = 0xc3;

    // Target B v1 at pc_b: `xor eax, eax; add eax, 7; ret` (`entry_flags_live == 0`).
    img[0x5000..0x5006].copy_from_slice(&[0x31, 0xc0, 0x83, 0xc0, 0x07, 0xc3]);

    // Superblock at pc_sb: `mov eax, 10; jmp pc_fwd` -> `add eax, 20; jmp pc_bwd` -> `add eax, 12; ret`.
    let rel1 = (pc_fwd as i64 - (pc_sb as i64 + 10)) as i32;
    img[0x6000..0x6006].copy_from_slice(&[0xb8, 10, 0, 0, 0, 0xe9]);
    img[0x6006..0x600a].copy_from_slice(&rel1.to_le_bytes());
    let rel2 = (pc_bwd as i64 - (pc_fwd as i64 + 8)) as i32;
    img[0x8000..0x8004].copy_from_slice(&[0x83, 0xc0, 20, 0xe9]);
    img[0x8004..0x8008].copy_from_slice(&rel2.to_le_bytes());
    img[0x3000..0x3004].copy_from_slice(&[0x83, 0xc0, 12, 0xc3]);

    let hints = ModuleHints {
        base,
        end: base + size as u64,
        identity: PeIdentity {
            image_base: base,
            time_date_stamp: 0x6700_b409,
            size_of_image: size as u32,
            checksum: 0x9999,
            header_hash: 0xb409_cafe_beef_0001,
        },
        exec_ranges: vec![AddrRange::new(base + 0x1000, base + size as u64)],
        code_ranges: vec![AddrRange::new(base + 0x1000, base + size as u64)],
        ..ModuleHints::default()
    };
    let opts = Options {
        policy: Policy::Proven,
        fuel_poll: false,
        ..Options::default()
    };
    let mut mem = vec![0u64; 0x1000];
    let stack_top = (mem.as_mut_ptr() as u64 + 0x4000) & !15;
    let run_fn =
        |c: &Cache<MacHost>, t: &mut armor_runtime::Thread, img: &[u8], rip: u64, rcx: u64| {
            // SAFETY: `stack_top` lies inside `mem`.
            unsafe { *(stack_top as *mut u64) = stop };
            t.state.rip = rip;
            t.state.gpr[0] = 0;
            t.state.gpr[1] = rcx;
            t.state.gpr[4] = stack_top;
            t.state.fuel = 1_000_000;
            t.state.mxcsr = 0x1f80;
            let fetch = slice_fetch(base, img);
            assert_eq!(c.run(t, &fetch, Some(stop)), Stop::Done);
            t.state.gpr[0]
        };

    // --- Part 1: Cold compile, cross-region entry_flags_live, superblock, save v9 ---
    let cfg = cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG);
    let c = Cache::new(MacHost::with_cache_dir(&dir.0), cfg).expect("cache");
    c.add_pe_hints(hints.clone());
    let mut t = c.attach().expect("attach");
    // Compile Target B first so `entry_flags_live == 0` is visible to Region A.
    assert_eq!(run_fn(&c, &mut t, &img, pc_b, 0), 7);
    let b_entry = c.lookup(pc_b).expect("B compiled");
    let b_info = c.index().region_at(b_entry).expect("B info");
    assert_eq!(b_info.entry_flags_live(), 0);

    // Compile Region A: uses B's `entry_flags_live == 0`.
    assert_eq!(run_fn(&c, &mut t, &img, pc_a, 0), 7);
    let a_entry_v1 = c.lookup(pc_a).expect("A compiled");
    let a_len_v1 = {
        let ai = c.index().region_at(a_entry_v1).unwrap();
        ai.end - ai.entry
    };

    // Compile & run forward+backward superblock.
    assert_eq!(run_fn(&c, &mut t, &img, pc_sb, 0), 42);
    let sb_entry = c.lookup(pc_sb).expect("superblock compiled");
    let sb_info = c.index().region_at(sb_entry).expect("sb info");
    assert_eq!(sb_info.extra_spans().len(), 2);
    assert_eq!(sb_info.extra_spans()[0], (pc_fwd, 8));
    assert_eq!(sb_info.extra_spans()[1], (pc_bwd, 4));
    assert!(sb_info.overlaps_guest(pc_bwd + 1, pc_bwd + 2));
    // Verify backward extra span `guest_pc_at` returns exact PC (not +4 GiB).
    let mut found_bwd_pc = false;
    let mut p = sb_info.entry;
    while p < sb_info.end {
        if sb_info.guest_pc_at(p) == Some(pc_bwd) {
            found_bwd_pc = true;
            break;
        }
        p += 4;
    }
    assert!(
        found_bwd_pc,
        "backward extra span PC must round-trip via signed i32 pcs"
    );

    c.detach(t);
    let saved = c.save_disk_caches();
    assert!(saved >= 3, "saved {saved}");

    // --- Part 2: Verify `MacHost::cache_map` returns an OS-mapped zero-copy view ---
    let fname = c.disk_file_name(&hints.identity);
    let mapped = MacHost::with_cache_dir(&dir.0)
        .cache_map(&fname, armor_runtime::diskcache::MAX_MODULE_CACHE_BYTES)
        .expect("mapped v9 file");
    assert!(mapped.is_mapped(), "MacHost::cache_map must use mmap");
    drop(mapped);

    // --- Part 3: Warm load from v9 mmap (0 compiles!), then test SMC reverse invalidation ---
    let c2 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("cache2");
    c2.add_pe_hints(hints.clone());
    let mut t2 = c2.attach().expect("attach2");
    assert_eq!(run_fn(&c2, &mut t2, &img, pc_sb, 0), 42);
    assert_eq!(run_fn(&c2, &mut t2, &img, pc_a, 0), 7);
    assert_eq!(
        stat(&c2.stats.translations),
        0,
        "warm v9 mmap load must do 0 compiles"
    );
    assert!(stat(&c2.stats.disk_loaded) >= 3);

    // Mutate Target B to `mov eax, 10; adc eax, 0; ret` (now READS CF from Region A's `sub rcx, 1`!).
    // Invalidate Target B -> `flag_deps_by_page` must atomically unlink Region A!
    img[0x5000..0x5009].copy_from_slice(&[0xb8, 10, 0, 0, 0, 0x83, 0xd0, 0x00, 0xc3]);
    c2.invalidate(Some(&mut t2), pc_b, pc_b + 9);
    assert!(
        c2.lookup(pc_a).is_none(),
        "invalidating Target B must unlink flag-dependent Region A via flag_deps_by_page"
    );
    // Running A with rcx=0 -> `sub 0, 1` sets CF=1 -> B computes `10 + CF = 11`!
    assert_eq!(run_fn(&c2, &mut t2, &img, pc_a, 0), 11);
    let a_entry_v2 = c2.lookup(pc_a).expect("A recompiled");
    let a_len_v2 = {
        let ai = c2.index().region_at(a_entry_v2).unwrap();
        ai.end - ai.entry
    };
    assert!(
        a_len_v1 < a_len_v2,
        "dead-flag A ({a_len_v1} B) must be smaller than live-CF A ({a_len_v2} B)"
    );

    // Mutating the distant backward extra span of the superblock must invalidate `pc_sb`!
    img[0x3000..0x3004].copy_from_slice(&[0x83, 0xc0, 50, 0xc3]); // +50 instead of +12
    c2.invalidate(Some(&mut t2), pc_bwd, pc_bwd + 4);
    assert!(
        c2.lookup(pc_sb).is_none(),
        "invalidating extra span must unlink superblock"
    );
    assert_eq!(run_fn(&c2, &mut t2, &img, pc_sb, 0), 80); // 10 + 20 + 50
    c2.detach(t2);

    // --- Part 4: Tamper header version 9 -> 8 and confirm graceful miss & JIT fallback ---
    let path = dir.0.join(&fname);
    let mut raw = std::fs::read(&path).unwrap();
    raw[8..12].copy_from_slice(&8u32.to_le_bytes());
    std::fs::write(&path, &raw).unwrap();
    let c3 = Cache::new(
        MacHost::with_cache_dir(&dir.0),
        cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG),
    )
    .expect("cache3");
    c3.add_pe_hints(hints);
    let mut t3 = c3.attach().expect("attach3");
    assert_eq!(run_fn(&c3, &mut t3, &img, pc_sb, 0), 80);
    assert_eq!(
        stat(&c3.stats.disk_loaded),
        0,
        "v8 file must be cleanly ignored"
    );
    assert!(stat(&c3.stats.translations) >= 1);
    c3.detach(t3);

    // --- Part 5: Multi-page target SMC on trailing page must unlink flag-dependent caller ---
    // Place Target M starting 2 bytes before page boundary (`base + 0x9ffe`), spanning onto
    // `base + 0xa000`: initially `xor eax, eax; ret` (`entry_flags_live = 0`, 3 bytes: 2B on
    // page 0x9000, 1B on page 0xa000). Caller C at `base + 0x8000` does `sub rcx, 1; jmp M`.
    // Mutating ONLY page `0xa000` (leaving `0x9000` untouched!) must still unlink Caller C.
    let mut img2 = vec![0xccu8; 0x1_0000];
    let pc_c = base + 0x8000;
    let pc_m = base + 0x9ffe;
    let rel_cm = (pc_m as i64 - (pc_c as i64 + 9)) as i32;
    img2[0x8000..0x8004].copy_from_slice(&[0x48, 0x83, 0xe9, 0x01]); // sub rcx, 1
    img2[0x8004] = 0xe9;
    img2[0x8005..0x8009].copy_from_slice(&rel_cm.to_le_bytes());
    // Target M at 0x9ffe: `90 90` on page 0x9000, then `31 c0 c3` (`xor eax, eax; ret`) on page 0xa000.
    img2[0x9ffe..0xa003].copy_from_slice(&[0x90, 0x90, 0x31, 0xc0, 0xc3]);

    let c4 = Cache::new(
        MacHost::new(),
        Config {
            arena_size: 4 << 20,
            arenas: 2,
            l2_log2: 12,
            max_threads: 4,
            opts,
            smc: false,
            ..Config::default()
        },
    )
    .expect("cache4");
    let mut t4 = c4.attach().expect("attach4");
    // Prime Target M first (`entry_flags_live = 0`), then Caller C (narrows flags to 0).
    assert_eq!(run_fn(&c4, &mut t4, &img2, pc_m, 0), 0);
    assert_eq!(run_fn(&c4, &mut t4, &img2, pc_c, 0), 0);
    assert!(c4.lookup(pc_c).is_some());

    // Mutate ONLY page `base + 0xa000` (`mov eax, 10; adc eax, 0; ret`, now reads CF!).
    img2[0xa000..0xa009].copy_from_slice(&[0xb8, 10, 0, 0, 0, 0x83, 0xd0, 0x00, 0xc3]);
    c4.invalidate(Some(&mut t4), base + 0xa000, base + 0xa009);
    assert!(
        c4.lookup(pc_c).is_none(),
        "mutating trailing page of multi-page target M must unlink flag-dependent caller C"
    );
    // Running C with rcx=0 -> `sub 0, 1` sets CF=1 -> M returns `10 + 1 = 11`!
    assert_eq!(run_fn(&c4, &mut t4, &img2, pc_c, 0), 11);
    c4.detach(t4);
    drop(mem);
}

/// End-to-end B5 verification on `MacHost` (2 × 128 MiB demand-paged arenas):
/// 1. `link_native_direct` emits a 160-byte persistent stub in the island's
///    non-discarded 256 KiB band and patches the source direct exit site.
/// 2. `is_persistent_ec_stub` distinguishes persistent stubs from regular JIT code.
/// 3. Full cache flushes keep the persistent stub mapped (not discarded by
///    `discard_code`) and reuse the exact same slot when the arena becomes active again.
/// 4. Non-overlapping `invalidate_native_range` skips `CodeLock` via the 64 KiB
///    bloom filter; overlapping `invalidate_native_range` on `entry_thunk_pc`
///    patches stub `+0` from `nop -> b .Lfallback` and restores the source exit site.
/// 5. `patch_ic_native_direct` + `invalidate_all_native` retires the stub and
///    unpatches the `IcSite`.
#[test]
fn b5_direct_ec_stub_persist_and_invalidate() {
    use armor_core::Options;
    use armor_runtime::{Cache, Config, Stop, slice_fetch};

    let base = 0x1_5000_0000u64;
    let ec_target = 0x7ff7_1234_0000u64;
    let entry_thunk = 0x7ff7_1234_2000u64;
    let ec_target2 = 0x7ff7_2234_0000u64;
    let entry_thunk2 = 0x7ff7_2234_2000u64;
    let x64_ret = 0x7ff7_9999_0000u64;
    let fast_exit = 0x7ff7_aaaa_0000u64;
    let ec_late = 0x7ff7_bbbb_0000u64;

    let mut img = vec![0xccu8; 0x4000];
    // Region 1 at base + 0x1000: `jmp base + 0x10000` (direct exit targeting
    // outside `img`, matching a real jump into an ARM64EC native DLL).
    let ec_rip1 = base + 0x1_0000;
    let ec_rip2 = base + 0x2_0000;
    let rel = (ec_rip1 as i64 - (base as i64 + 0x1005)) as i32;
    img[0x1000] = 0xe9;
    img[0x1001..0x1005].copy_from_slice(&rel.to_le_bytes());
    // Region 2 at base + 0x3000: `jmp rax` (indirect exit with an IcSite).
    img[0x3000..0x3002].copy_from_slice(&[0xff, 0xe0]);

    let cfg = Config {
        arena_size: 128 << 20,
        arenas: 2,
        l2_log2: 12,
        max_threads: 4,
        opts: Options {
            indirect_ic: true,
            ..Options::default()
        },
        smc: false,
        ..Config::default()
    };
    let c = Cache::new(MacHost::new(), cfg).expect("128 MiB cache");
    let mut t = c.attach().expect("attach");
    let st_ptr = &mut *t.state as *mut armor_core::state::CpuState;

    // Compile Region 1 by running until `stop = ec_rip1`.
    let fetch = slice_fetch(base, &img);
    t.state.rip = base + 0x1000;
    t.state.fuel = 10_000;
    t.state.mxcsr = 0x1f80;
    assert_eq!(c.run(&mut t, &fetch, Some(ec_rip1)), Stop::Done);
    let r1_entry = c.lookup(base + 0x1000).expect("Region 1 compiled");
    assert!(!c.is_persistent_ec_stub(r1_entry));

    // Find Region 1's direct exit `site` (recorded in `t.state.exit_site` on exit!).
    let site1 = t.state.exit_site;
    assert_ne!(site1, 0, "direct exit must populate exit_site");
    // SAFETY: `site1` is a 4-byte branch instruction in live Region 1.
    let orig_word = unsafe { (site1 as *const u32).read() };

    // 1. Link Region 1's direct exit to a persistent direct EC stub.
    // SAFETY: `st_ptr` is this thread's registered state (outside simulation).
    unsafe {
        c.link_native_direct(
            st_ptr,
            site1,
            ec_rip1,
            ec_target,
            entry_thunk,
            x64_ret,
            fast_exit,
            ec_late,
        );
    }
    // SAFETY: `site1` now holds `b stub_addr`.
    let patched_word = unsafe { (site1 as *const u32).read() };
    assert_ne!(patched_word, orig_word, "direct site must be patched");
    assert_eq!(
        patched_word >> 26,
        0b000101,
        "patched direct exit must be `b`"
    );
    let imm26 = ((patched_word & 0x03ff_ffff) as i32) << 6 >> 6;
    let stub1 = site1.wrapping_add((imm26 as i64 * 4) as u64);
    assert!(
        c.is_persistent_ec_stub(stub1),
        "stub1 must lie in persistent EC band"
    );
    // SAFETY: `stub1` is mapped in our arena's persistent EC band.
    let w_stub1 = unsafe { (stub1 as *const u32).read() };
    assert_eq!(w_stub1, 0xd503_201f, "+0 must be nop");

    // 2. Two full flushes cycle Arena 0 -> Arena 1 -> Arena 0: `stub1` must NOT
    //    be discarded (still `nop`) and must be reused on Arena 0!
    c.flush(Some(&mut t));
    c.flush(Some(&mut t));
    // SAFETY: `stub1` is persistent and never discarded by `flush_st`.
    let w_after_flush = unsafe { (stub1 as *const u32).read() };
    assert_eq!(
        w_after_flush, 0xd503_201f,
        "persistent stub must survive arena flush + discard_code"
    );

    // Recompile Region 1 in Arena 0 and re-link: must reuse `stub1`!
    t.state.rip = base + 0x1000;
    t.state.fuel = 10_000;
    assert_eq!(c.run(&mut t, &fetch, Some(ec_rip1)), Stop::Done);
    let site1b = t.state.exit_site;
    // SAFETY: `site1b` is a live branch instruction in Region 1.
    let orig_word_b = unsafe { (site1b as *const u32).read() };
    // SAFETY: `st_ptr` is this thread's registered state.
    unsafe {
        c.link_native_direct(
            st_ptr,
            site1b,
            ec_rip1,
            ec_target,
            entry_thunk,
            x64_ret,
            fast_exit,
            ec_late,
        );
    }
    // SAFETY: `site1b` now holds `b stub`.
    let patched_b = unsafe { (site1b as *const u32).read() };
    let imm26_b = ((patched_b & 0x03ff_ffff) as i32) << 6 >> 6;
    let stub1_reused = site1b.wrapping_add((imm26_b as i64 * 4) as u64);
    assert_eq!(
        stub1_reused, stub1,
        "persistent stub must be reused in Arena 0"
    );

    // 3. Non-overlapping `invalidate_native_range` misses bloom and keeps `stub1` live.
    c.invalidate_native_range(0x0000_0002_0000_0000, 0x0000_0002_0001_0000);
    // SAFETY: `stub1` is mapped.
    let w_bloom_miss = unsafe { (stub1 as *const u32).read() };
    assert_eq!(w_bloom_miss, 0xd503_201f);

    // 4. Invalidating `entry_thunk` patches `stub1 + 0` to `b .Lfallback` AND
    //    restores `site1b` back to `orig_word_b`!
    c.invalidate_native_range(entry_thunk, entry_thunk + 4);
    // SAFETY: `stub1` and `site1b` are mapped.
    let (w_stub1_inval, w_site1b_restored) =
        unsafe { ((stub1 as *const u32).read(), (site1b as *const u32).read()) };
    assert_eq!(
        w_stub1_inval,
        armor_runtime::glue::DIRECT_EC_FALLBACK_PATCH,
        "invalidated stub +0 must be patched to b .Lfallback"
    );
    assert_eq!(
        w_site1b_restored, orig_word_b,
        "incoming direct exit site must be restored on stub invalidation"
    );

    // 5. Indirect IC path (`patch_ic_native_direct`) + `invalidate_all_native`.
    t.state.rip = base + 0x3000;
    t.state.gpr[0] = ec_rip2; // stop target
    t.state.fuel = 10_000;
    assert_eq!(c.run(&mut t, &fetch, Some(ec_rip2)), Stop::Done);
    let ic_site = t.state.exit_site;
    assert_ne!(
        ic_site & 1,
        0,
        "indirect exit must report IC site with bit 0 set"
    );
    let ic_branch = ic_site & !1;
    // SAFETY: `ic_branch` is a live branch instruction in Region 2.
    let orig_ic_branch = unsafe { (ic_branch as *const u32).read() };
    // SAFETY: `st_ptr` is this thread's registered state.
    unsafe {
        c.patch_ic_native_direct(
            st_ptr,
            ic_branch,
            ec_rip2,
            ec_target2,
            entry_thunk2,
            x64_ret,
            fast_exit,
            ec_late,
        );
    }
    // SAFETY: `ic_branch` now holds `b stub2`.
    let patched_ic = unsafe { (ic_branch as *const u32).read() };
    assert_ne!(patched_ic, orig_ic_branch);
    let imm26_ic = ((patched_ic & 0x03ff_ffff) as i32) << 6 >> 6;
    let stub2 = ic_branch.wrapping_add((imm26_ic as i64 * 4) as u64);
    assert!(c.is_persistent_ec_stub(stub2));
    assert_ne!(stub2, stub1, "invalidated stub1 slot must never be reused");
    c.invalidate_all_native();
    // SAFETY: `stub2` and `ic_branch` are mapped.
    let (w_stub2_inval, w_ic_restored) = unsafe {
        (
            (stub2 as *const u32).read(),
            (ic_branch as *const u32).read(),
        )
    };
    assert_eq!(w_stub2_inval, armor_runtime::glue::DIRECT_EC_FALLBACK_PATCH);
    assert_eq!(
        w_ic_restored, orig_ic_branch,
        "IC branch must be restored on invalidate_all_native"
    );

    c.detach(t);
}

/// Regression test for hybrid ARM64EC PE `.text` superblock chaining (`ucrtbase.dll`):
/// An x86-64 fast-forward export thunk (`jmp rel32` < 1 MiB) sharing `.text`
/// (`exec_ranges`) with a host-native ARM64EC page (`Host::is_native == true`,
/// containing `sub sp, sp, #0x20; stp x29, x30, [sp, #0x10]` = `ff 83 00 d1 fd 7b 01 a9`,
/// which decodes as x86-64 `inc dword ptr [rbx + 0x7bfdd100]`) MUST stop with
/// `Stop::Native { rip: native_target }` instead of chaining native bytes into a
/// superblock — both on cold compile (`disk_cache: true`) and on warm `.armorcache v9`
/// reload!
#[test]
fn hybrid_arm64ec_superblock_never_chains_native_page() {
    use armor_core::Options;
    use armor_core::policy::Policy;
    use armor_runtime::{Cache, Prot, Stop, slice_fetch};

    fault::install().expect("install fault handler");
    let dir = TempDir::new("hybrid-ec-sb");
    // Map a 64 KiB backing PE64 image at a 16 KiB-aligned base so `smc: true`
    // exercises the exact `self.disk.exec_span_cap` path on macOS 16 KiB pages:
    // - `.text` spans `0x4000..0xc000` (32 KiB, RX immutable)
    // - `0x4000` (x64 FFS thunk): `nop * 5; jmp +0x4000` -> `base + 0x8000`
    // - `0x8000` (host-native ARM64EC page inside `.text`):
    //     `sub sp, sp, #0x20; stp x29, x30, [sp, #0x10]` (`ff 83 00 d1 fd 7b 01 a9`),
    //     which decodes as x86-64 `inc dword ptr [rbx + 0x7bfdd100]`.
    let base = 0x83_0000_0000u64;
    let mut map = crate::host::Mapping::new(base, 0x1_0000).expect("map hybrid image");
    let img = map.bytes_mut();
    img[0] = b'M';
    img[1] = b'Z';
    let lfanew = 0x80usize;
    put_u32(img, 0x3c, lfanew as u32);
    img[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    put_u16(img, lfanew + 4, 0x8664);
    put_u16(img, lfanew + 6, 1);
    put_u32(img, lfanew + 8, 0x6700_ec01);
    put_u16(img, lfanew + 20, 0xf0);
    let opt = lfanew + 24;
    put_u16(img, opt, 0x20b);
    put_u32(img, opt + 32, 0x1000);
    put_u32(img, opt + 56, 0x1_0000);
    put_u32(img, opt + 64, 0x2468_1357);
    put_u32(img, opt + 108, 16);
    let sec = opt + 0xf0;
    img[sec..sec + 5].copy_from_slice(b".text");
    put_u32(img, sec + 8, 0x8000);
    put_u32(img, sec + 12, 0x4000);
    put_u32(img, sec + 16, 0x8000);
    put_u32(img, sec + 36, 0x6000_0020); // CODE | EXECUTE | READ

    let thunk_rip = base + 0x4000;
    let native_rip = base + 0x8000;
    let rel = (native_rip as i64 - (thunk_rip as i64 + 10)) as i32;
    img[0x4000..0x4005].copy_from_slice(&[0x90, 0x90, 0x90, 0x90, 0x90]);
    img[0x4005] = 0xe9;
    img[0x4006..0x400a].copy_from_slice(&rel.to_le_bytes());
    img[0x8000..0x8008].copy_from_slice(&[0xff, 0x83, 0x00, 0xd1, 0xfd, 0x7b, 0x01, 0xa9]);

    let img_snap = img.to_vec();
    let hints = parse_pe_hints(base, |addr, dst| {
        let Some(off) = addr.checked_sub(base) else {
            return false;
        };
        let off = off as usize;
        if off + dst.len() > img_snap.len() {
            return false;
        }
        dst.copy_from_slice(&img_snap[off..off + dst.len()]);
        true
    })
    .expect("valid hybrid PE64");

    // Protect `.text` (`0x4000..0xc000`) as RX so `smc: true` verifies ReadExec pages.
    MacHost::new()
        .protect(base + 0x4000, 0x8000, Prot::ReadExec)
        .expect("protect .text RX");

    let opts = Options {
        policy: Policy::Proven,
        fuel_poll: false,
        ..Options::default()
    };
    let mk_host = || {
        let mut h = MacHost::with_cache_dir(&dir.0);
        h.native_range = Some((native_rip, base + 0xc000));
        h
    };
    let fetch = slice_fetch(base, &img_snap);

    for smc in [true, false] {
        let mut cfg = cache_cfg(opts, armor_runtime::diskcache::DEFAULT_BUILD_TAG);
        cfg.smc = smc;

        // 1. Cold run with `disk_cache: true`: must stop at `Stop::Native { rip: native_rip }`
        //    with ZERO extra superblock spans, then persist `.armorcache v9`.
        let c1 = Cache::new(mk_host(), cfg).expect("cold cache");
        c1.add_pe_hints(hints.clone());
        let mut t1 = c1.attach().expect("attach1");
        t1.state.rip = thunk_rip;
        t1.state.gpr[3] = 0; // rbx = 0
        t1.state.fuel = 100_000;
        t1.state.mxcsr = 0x1f80;
        let (jit_lo, jit_hi) = c1.code_range();
        let _armed1 = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: c1.glue().trap,
            index: c1.index(),
            mem_lo: 0,
            mem_hi: 0,
            smc: core::ptr::null(),
        });
        assert_eq!(
            c1.run(&mut t1, &fetch, None),
            Stop::Native { rip: native_rip },
            "smc={smc}: x64 FFS thunk jumping to native ARM64EC page must exit with Stop::Native"
        );
        let e1 = c1.lookup(thunk_rip).expect("thunk compiled");
        let info1 = c1.index().region_at(e1).expect("thunk info");
        assert!(
            info1.extra_spans().is_empty(),
            "smc={smc}: superblock must never chain into host-native page"
        );
        drop(_armed1);
        c1.detach(t1);
        assert!(c1.save_disk_caches() >= 1);

        // 2. Warm v9 mmap reload: 0 compiles, still exits cleanly with `Stop::Native`.
        let c2 = Cache::new(mk_host(), cfg).expect("warm cache");
        c2.add_pe_hints(hints.clone());
        let mut t2 = c2.attach().expect("attach2");
        t2.state.rip = thunk_rip;
        t2.state.gpr[3] = 0;
        t2.state.fuel = 100_000;
        t2.state.mxcsr = 0x1f80;
        let (jit_lo2, jit_hi2) = c2.code_range();
        let _armed2 = fault::arm(fault::Ctx {
            jit_lo: jit_lo2,
            jit_hi: jit_hi2,
            trap_glue: c2.glue().trap,
            index: c2.index(),
            mem_lo: 0,
            mem_hi: 0,
            smc: core::ptr::null(),
        });
        assert_eq!(
            c2.run(&mut t2, &fetch, None),
            Stop::Native { rip: native_rip },
            "smc={smc}: warm-loaded FFS thunk must still exit with Stop::Native"
        );
        assert_eq!(c2.stats.compiles.load(Ordering::Relaxed), 0);
        assert!(c2.stats.disk_loaded.load(Ordering::Relaxed) >= 1);
        drop(_armed2);
        c2.detach(t2);
    }
    drop(map);
}

#[test]
fn superblock_never_chains_into_unwindless_or_volatile_span() {
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::ModuleHints;
    use armor_runtime::slice_fetch;
    use std::sync::Arc;

    let ps = MacHost::new().page_size();
    let base = 0x84_0000_0000u64;
    let mut map = crate::host::Mapping::new(base, 2 * ps).expect("guest mem");
    let span0_rip = base + 0x10;
    let span1_rip = base + ps as u64 + 0x20;
    let rel = (span1_rip as i64 - (span0_rip as i64 + 5)) as i32;
    let mut code0 = [0u8; 5];
    code0[0] = 0xe9; // jmp rel32 -> span1_rip
    code0[1..5].copy_from_slice(&rel.to_le_bytes());
    let code1: &[u8] = &[
        0x8b, 0x07, // mov eax, [rdi]
        0xc3, // ret
    ];
    map.bytes_mut()[0x10..0x15].copy_from_slice(&code0);
    map.bytes_mut()[ps + 0x20..ps + 0x20 + code1.len()].copy_from_slice(code1);
    map.bytes_mut()[0x100] = 0xf4; // hlt
    let img_snap = map.bytes().to_vec();
    let data = Box::new(0x1234_5678u32);
    let mut stack = [0u64; 16];
    let ret_pc = base + 0x100;
    stack[8] = ret_pc;

    // 1. Span 1 in an unwindless hole (`unwind_ranges` covers Span 0 only):
    //    must NOT chain Span 1 into Span 0's superblock.
    // 2. Span 1 listed in `/volatileMetadata` (`volatile_ranges` covers Span 1):
    //    must NOT chain Span 1 into Span 0's superblock.
    for case in ["unwindless", "volatile"] {
        let cfg = Config {
            arena_size: 4 << 20,
            smc: false,
            disk_cache: false,
            volatile_metadata: true,
            opts: armor_core::Options {
                policy: armor_core::policy::Policy::Proven,
                ..armor_core::Options::default()
            },
            ..Config::default()
        };
        let c = Cache::new(MacHost::new(), cfg).expect("cache");
        let hints = ModuleHints {
            base,
            end: base + 2 * ps as u64,
            exec_ranges: vec![AddrRange::new(base, base + 2 * ps as u64)],
            code_ranges: vec![AddrRange::new(base, base + 2 * ps as u64)],
            volatile_ranges: if case == "volatile" {
                vec![AddrRange::new(span1_rip, span1_rip + 4)]
            } else {
                Vec::new()
            },
            unwind_ranges: Some(Arc::from(if case == "unwindless" {
                vec![AddrRange::new(base, base + ps as u64)]
            } else {
                vec![AddrRange::new(base, base + 2 * ps as u64)]
            })),
            ..ModuleHints::default()
        };
        c.add_pe_hints(hints);
        let mut t = c.attach().expect("attach");
        t.state.rip = span0_rip;
        t.state.gpr[4] = stack.as_ptr() as u64 + 64;
        t.state.gpr[7] = &*data as *const u32 as u64;
        t.state.fuel = 100_000;
        t.state.mxcsr = 0x1f80;
        let fetch = slice_fetch(base, &img_snap);
        let _ = c.run(&mut t, &fetch, None);
        assert_eq!(t.state.gpr[0] as u32, 0x1234_5678, "{case}");
        let e0 = c.lookup(span0_rip).expect("span0 compiled");
        let info0 = c.index().region_at(e0).expect("span0 info");
        assert!(
            info0.extra_spans().is_empty(),
            "{case}: superblock must not chain into {case} span"
        );
        c.detach(t);
    }
    drop(map);
}

/// Wave 3 `LazyExec` end-to-end test (> 8,192 immutable exec records):
/// 1. Encodes 8,500 real translated functions (`> LAZY_EXEC_THRESHOLD = 8_192`)
///    into a v9 `.armorcache` file, including a direct-call edge (`fn_0 -> fn_1200`,
///    19.2 KiB away inside the same 64 KiB window).
/// 2. First warm miss loads the file lazily (`disk_files_loaded == 1`, `compiles == 0`)
///    and demand-publishes only a tight cluster (`<= 33` records, NOT all 8,500!),
///    pulling the in-window direct callee into the cluster and pre-linking it.
/// 3. Warm hits inside the cluster hit L2 directly (`compiles == 0`, `disk_loaded` flat).
/// 4. Missing in a distant 64 KiB window demand-publishes a second tight cluster
///    (`compiles == 0`, `disk_files_loaded` still `1`).
/// 5. SMC invalidation on an unpublished `LazyExec` record tombstones it so executing
///    the mutated guest bytes compiles fresh (`compiles == 1`, returns new value),
///    while an untouched page still demand-publishes from `LazyExec` with 0 compiles.
/// 6. `ProcessTerm` (`save_disk_caches`) drains all `Arc<CacheBuf>` views and cleanly
///    renames the updated `.armorcache`; a third warm run loads the updated record with
///    0 compiles, and a clean warm exit writes 0 bytes.
#[test]
fn lazy_exec_demand_cluster_warm_hits_smc_invalidation_and_clean_rename() {
    use armor_core::policy::AddrRange;
    use armor_runtime::diskcache::{
        CacheKey, DEFAULT_BUILD_TAG, DiskRegion, LAZY_EXEC_THRESHOLD, encode,
    };
    use armor_runtime::hints::{ModuleHints, PeIdentity};

    fault::install().expect("install fault handler");
    let dir = TempDir::new("lazy_exec");
    let base = 0x1_4800_0000u64;
    const N: usize = LAZY_EXEC_THRESHOLD + 308; // 8,500 records (> 8,192)
    const STRIDE: usize = 16;
    const CALLEE_IDX: usize = 1_200; // 19.2 KiB after fn_0 (same 64 KiB window)
    const FAR_IDX: usize = 6_000; // 96 KiB after fn_0 (different 64 KiB window)
    const CROSS_IDX: usize = 6_500; // another distant cluster jumping back into cluster 1 (`fn_1`)
    const SMC_IDX: usize = 4_000; // unpublished when invalidated
    const CLEAN_IDX: usize = 7_500; // clean page after SMC invalidation

    let size = (0x1000 + N * STRIDE + 0x2000).next_multiple_of(0x1000);
    let mut img = vec![0xccu8; size];

    // fn_0: `jmp fn_{CALLEE_IDX}` (direct tail-jump exit 19.2 KiB away, inside 64 KiB window).
    let pc0 = base + 0x1000;
    let pc_callee = base + 0x1000 + (CALLEE_IDX * STRIDE) as u64;
    let rel = (pc_callee as i64 - (pc0 as i64 + 5)) as i32;
    img[0x1000] = 0xe9;
    img[0x1001..0x1005].copy_from_slice(&rel.to_le_bytes());
    img[0x1005] = 0x90;

    // fn_k (k >= 1): `mov eax, (k + 100); ret` (6 bytes), except CROSS_IDX which
    // tail-jumps back to `fn_1` (already live in cluster 1) to test DC-3 cross-cluster pre-linking.
    for k in 1..N {
        let off = 0x1000 + k * STRIDE;
        if k == CROSS_IDX {
            let pc_cross = base + off as u64;
            let pc_fn1 = base + 0x1000 + STRIDE as u64;
            let rel_cross = (pc_fn1 as i64 - (pc_cross as i64 + 5)) as i32;
            img[off] = 0xe9;
            img[off + 1..off + 5].copy_from_slice(&rel_cross.to_le_bytes());
            img[off + 5] = 0x90;
        } else {
            img[off] = 0xb8;
            img[off + 1..off + 5].copy_from_slice(&((k as u32) + 100).to_le_bytes());
            img[off + 5] = 0xc3;
        }
    }

    let id = PeIdentity {
        image_base: base,
        time_date_stamp: 0x6700_a101,
        size_of_image: size as u32,
        checksum: 0x5555_aaaa,
        header_hash: 0x1a2e_e8ec_0000_0001,
    };
    let hints = ModuleHints {
        base,
        end: base + size as u64,
        identity: id,
        exec_ranges: vec![AddrRange::new(base + 0x1000, base + size as u64)],
        code_ranges: vec![AddrRange::new(base + 0x1000, base + size as u64)],
        ..ModuleHints::default()
    };
    let opts = Options {
        policy: Policy::Proven,
        fuel_poll: false,
        ..Options::default()
    };
    let mut cfg = cache_cfg(opts, DEFAULT_BUILD_TAG);
    cfg.arena_size = 16 << 20;

    // Pre-populate a valid v9 `.armorcache` file with all 8,500 real translated records.
    let host = MacHost::with_cache_dir(&dir.0);
    let key = CacheKey::for_module(DEFAULT_BUILD_TAG, &cfg, host.features(), id);
    let mut regions = Vec::with_capacity(N);
    let mut scratch = armor_core::Scratch::new();
    let policy_hints = armor_core::policy::PolicyHints::EMPTY;
    for k in 0..N {
        let off = 0x1000 + k * STRIDE;
        let rip = base + off as u64;
        let c = armor_core::translate_with_scratch(
            &mut scratch,
            &img[off..off + 6],
            rip,
            &opts,
            &|_| false,
            &policy_hints,
        )
        .expect("translate fn");
        let r = DiskRegion::from_compiled(base, size as u32, rip, &c, false, false)
            .expect("disk region");
        regions.push(r);
    }
    let blob = encode(&key, &regions).expect("encode 8500-region v9 cache");
    let fname = armor_runtime::diskcache::cache_filename(&id, key.config());
    assert!(host.cache_write_atomic(&fname, &blob));

    let mut mem = vec![0u64; 0x1000];
    let stack_top = (mem.as_mut_ptr() as u64 + 0x4000) & !15;
    let stop = base + 0x800;
    let run_fn = |c: &Cache<MacHost>, t: &mut armor_runtime::Thread, image: &[u8], idx: usize| {
        // SAFETY: `stack_top` lies inside `mem`.
        unsafe { *(stack_top as *mut u64) = stop };
        t.state.rip = base + 0x1000 + (idx * STRIDE) as u64;
        t.state.gpr[0] = 0;
        t.state.gpr[4] = stack_top;
        t.state.fuel = 1_000_000;
        t.state.mxcsr = 0x1f80;
        let fetch = slice_fetch(base, image);
        assert_eq!(c.run(t, &fetch, Some(stop)), Stop::Done);
        t.state.gpr[0]
    };

    // --- Run 1: Demand-paged LazyExec load + tight cluster + warm hits + SMC + rename ---
    let c1 = Cache::new(MacHost::with_cache_dir(&dir.0), cfg).expect("cache1");
    c1.add_pe_hints(hints.clone());
    let mut t1 = c1.attach().expect("attach1");

    // 1. First miss at fn_0 calls fn_{CALLEE_IDX} (19.2 KiB away, inside 64 KiB window).
    assert_eq!(run_fn(&c1, &mut t1, &img, 0), (CALLEE_IDX as u64) + 100);
    assert_eq!(stat(&c1.stats.compiles), 0, "first miss must hit LazyExec");
    assert_eq!(stat(&c1.stats.disk_files_loaded), 1);
    let loaded_after_1 = stat(&c1.stats.disk_loaded);
    assert!(
        (2..=33).contains(&loaded_after_1),
        "expected tight demand cluster (2..=33), got {loaded_after_1}"
    );
    assert!(
        c1.lookup(pc_callee).is_some(),
        "in-window direct-exit callee must be clustered and published with fn_0"
    );
    assert!(
        stat(&c1.stats.links) >= 1,
        "intra-cluster direct edge fn_0 -> fn_callee must be pre-linked"
    );
    assert!(
        stat(&c1.stats.l2_grows) <= 1,
        "LazyExec load must pre-size L2 in at most 1 grow (got {})",
        stat(&c1.stats.l2_grows)
    );

    // 2. Warm hits on contiguous neighbors already in cluster 1: 0 compiles, 0 new disk_loaded.
    for k in 1..=8 {
        assert_eq!(run_fn(&c1, &mut t1, &img, k), (k as u64) + 100);
    }
    assert_eq!(stat(&c1.stats.compiles), 0);
    assert_eq!(stat(&c1.stats.disk_loaded), loaded_after_1);

    // 2b. Cross-cluster direct exit (`CROSS_IDX` -> `fn_1` already live in cluster 1):
    //     DC-3 pre-links the cross-cluster branch inside `publish_cached_batch` before icache flush.
    let links_before_cross = stat(&c1.stats.links);
    assert_eq!(run_fn(&c1, &mut t1, &img, CROSS_IDX), 101);
    assert_eq!(stat(&c1.stats.compiles), 0);
    assert_eq!(
        stat(&c1.stats.links),
        links_before_cross + 1,
        "cross-cluster edge CROSS_IDX -> fn_1 must pre-link once (zero runtime link fallback)"
    );
    assert!(
        stat(&c1.stats.l2_grows) <= 1,
        "subsequent clusters must not trigger extra L2 grows"
    );

    // 3. Miss in a distant 64 KiB window: demand-publishes cluster 3, still 0 compiles!
    let loaded_before_far = stat(&c1.stats.disk_loaded);
    assert_eq!(run_fn(&c1, &mut t1, &img, FAR_IDX), (FAR_IDX as u64) + 100);
    assert_eq!(stat(&c1.stats.compiles), 0);
    assert_eq!(stat(&c1.stats.disk_files_loaded), 1);
    let loaded_after_2 = stat(&c1.stats.disk_loaded);
    assert!(
        loaded_after_2 > loaded_before_far && loaded_after_2 <= loaded_before_far + 33,
        "far cluster grew disk_loaded from {loaded_before_far} to {loaded_after_2}"
    );

    // 4. SMC invalidation on UNPUBLISHED LazyExec record `SMC_IDX`: mutate bytes,
    //    invalidate, and verify fresh compile produces the updated value (never stale!).
    let smc_off = 0x1000 + SMC_IDX * STRIDE;
    let smc_pc = base + smc_off as u64;
    assert!(
        c1.lookup(smc_pc).is_none(),
        "SMC_IDX must start unpublished"
    );
    img[smc_off + 1..smc_off + 5].copy_from_slice(&999_999u32.to_le_bytes());
    c1.invalidate(Some(&mut t1), smc_pc, smc_pc + 6);
    assert_eq!(run_fn(&c1, &mut t1, &img, SMC_IDX), 999_999);
    assert_eq!(
        stat(&c1.stats.compiles),
        1,
        "invalidated LazyExec record must cold-compile fresh bytes"
    );

    // An untouched distant page must STILL demand-publish cleanly from LazyExec (0 new compiles).
    assert_eq!(
        run_fn(&c1, &mut t1, &img, CLEAN_IDX),
        (CLEAN_IDX as u64) + 100
    );
    assert_eq!(stat(&c1.stats.compiles), 1);

    c1.detach(t1);

    // 5. `ProcessTerm` save: drains LazyExec `Arc<CacheBuf>` views before atomic rename!
    let saved = c1.save_disk_caches();
    assert_eq!(
        saved, N,
        "all {N} records (including updated SMC_IDX) saved"
    );
    assert_eq!(stat(&c1.stats.disk_rewrites), 1);

    // --- Run 2: Fresh Cache over renamed `.armorcache` loads updated SMC_IDX with 0 compiles ---
    let c2 = Cache::new(MacHost::with_cache_dir(&dir.0), cfg).expect("cache2");
    c2.add_pe_hints(hints);
    let mut t2 = c2.attach().expect("attach2");
    assert_eq!(run_fn(&c2, &mut t2, &img, SMC_IDX), 999_999);
    assert_eq!(run_fn(&c2, &mut t2, &img, 0), (CALLEE_IDX as u64) + 100);
    assert_eq!(
        stat(&c2.stats.compiles),
        0,
        "warm run after ProcessTerm rename must hit LazyExec with 0 compiles"
    );
    assert_eq!(stat(&c2.stats.disk_files_loaded), 1);
    assert!(stat(&c2.stats.disk_loaded) <= 66);
    c2.detach(t2);
    // Clean warm exit writes nothing and drains all Arc<CacheBuf> views cleanly.
    assert_eq!(c2.save_disk_caches(), 0);
    drop(mem);
}

/// Wave 3 `PageRec::known_rx` + `track_spans` fast-path & `DE-RT-4` invalidation:
/// 1. First compile on a committed `Prot::ReadExec` page queries the host once and
///    caches `known_rx = true`; subsequent compiles on the same page issue 0 `query()` calls.
/// 2. `begin_commit` / `end_commit` (`VirtualAlloc(MEM_COMMIT)`, `DE-RT-4`) clears
///    `known_rx` so the next compile re-queries the host, catches a newly writable
///    page, protects it read-only (`rec.guest = Some(...)`), and executes updated bytes.
/// 3. `begin_protect` / `end_protect` (`VirtualProtect`) clears `known_rx` as well,
///    and once Armor holds a writable page read-only (`rec.guest.is_some()`), further
///    compiles on that page also take the `track_spans` fast path with 0 `query()` calls.
#[test]
fn known_rx_fast_path_and_invalidation_on_end_commit_and_begin_protect() {
    use armor_runtime::{BarrierMode, CodeMem, HostError, HostFeatures, MemInfo, Prot};

    struct QueryCountingHost {
        inner: MacHost,
        queries: AtomicU64,
    }
    impl QueryCountingHost {
        fn new() -> Self {
            Self {
                inner: MacHost::new(),
                queries: AtomicU64::new(0),
            }
        }
        fn query_count(&self) -> u64 {
            self.queries.load(Ordering::Relaxed)
        }
    }
    impl Host for QueryCountingHost {
        fn features(&self) -> HostFeatures {
            self.inner.features()
        }
        fn code_mem(&self, len: usize) -> Result<CodeMem, HostError> {
            self.inner.code_mem(len)
        }
        unsafe fn write_code(&self, exec: *const u8, bytes: &[u8]) {
            // SAFETY: delegates directly to `MacHost::write_code`.
            unsafe { self.inner.write_code(exec, bytes) }
        }
        unsafe fn flush_icache(&self, exec: *const u8, len: usize) {
            // SAFETY: delegates directly to `MacHost::flush_icache`.
            unsafe { self.inner.flush_icache(exec, len) }
        }
        fn barrier_mode(&self) -> BarrierMode {
            self.inner.barrier_mode()
        }
        fn process_barrier(&self) {
            self.inner.process_barrier()
        }
        fn alloc(&self, len: usize, prot: Prot) -> Result<*mut u8, HostError> {
            self.inner.alloc(len, prot)
        }
        unsafe fn dealloc(&self, addr: *mut u8, len: usize) {
            // SAFETY: delegates directly to `MacHost::dealloc`.
            unsafe { self.inner.dealloc(addr, len) }
        }
        fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<Prot, HostError> {
            self.inner.protect(addr, len, prot)
        }
        fn query(&self, addr: u64) -> Option<MemInfo> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            self.inner.query(addr)
        }
        fn page_size(&self) -> usize {
            self.inner.page_size()
        }
        fn yield_now(&self) {
            self.inner.yield_now()
        }
        fn now_ns(&self) -> u64 {
            self.inner.now_ns()
        }
        fn log(&self, bytes: &[u8]) {
            self.inner.log(bytes)
        }
        fn env(&self, name: &str, buf: &mut [u8]) -> Option<usize> {
            self.inner.env(name, buf)
        }
    }

    fault::install().expect("install fault handler");
    let host = QueryCountingHost::new();
    let ps = host.page_size();
    let base = 0x85_0000_0000u64;
    let mut map = crate::host::Mapping::new(base, ps).expect("map guest page");
    // Place 8 distinct 6-byte functions (`mov eax, imm32; ret`) at 0x20-byte offsets.
    let write_fn = |m: &mut crate::host::Mapping, idx: usize, val: u32| {
        let off = idx * 0x20;
        let b = m.bytes_mut();
        b[off] = 0xb8;
        b[off + 1..off + 5].copy_from_slice(&val.to_le_bytes());
        b[off + 5] = 0xc3;
    };
    for i in 0..8 {
        write_fn(&mut map, i, (i as u32) + 1);
    }
    let rx = libc::PROT_READ | libc::PROT_EXEC;
    let rw = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: `base..base+ps` is our private mapping; make it RX before first compile.
    assert_eq!(unsafe { libc::mprotect(base as *mut _, ps, rx) }, 0);

    let cfg = Config {
        arena_size: 2 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 4,
        opts: Options {
            policy: Policy::Proven,
            fuel_poll: false,
            ..Options::default()
        },
        smc: true,
        disk_cache: false,
        ..Config::default()
    };
    let c = Cache::new(host, cfg).expect("cache");
    let mut t = c.attach().expect("attach");
    let mut stack = [0u64; 32];
    let stack_top = (&mut stack[16] as *mut u64) as u64;
    let stop = base + (ps as u64) - 0x20;
    let fetch = |pc: u64, dst: &mut [u8]| -> usize {
        if pc < base || pc >= base + ps as u64 {
            return 0;
        }
        let n = ((base + ps as u64 - pc) as usize).min(dst.len());
        // SAFETY: `base..base+ps` stays mapped readable throughout the test.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, dst.as_mut_ptr(), n) };
        n
    };
    let run_slot = |c: &Cache<QueryCountingHost>, t: &mut armor_runtime::Thread, idx: usize| {
        // SAFETY: `stack_top` lies in `stack`.
        unsafe { *(stack_top as *mut u64) = stop };
        t.state.rip = base + (idx * 0x20) as u64;
        t.state.gpr[0] = 0;
        t.state.gpr[4] = stack_top;
        t.state.fuel = 100_000;
        t.state.mxcsr = 0x1f80;
        assert_eq!(c.run(t, &fetch, Some(stop)), Stop::Done);
        t.state.gpr[0]
    };

    // 1. First compile on RX page queries the host once and sets `known_rx`.
    let q0 = c.host.query_count();
    assert_eq!(run_slot(&c, &mut t, 0), 1);
    let q1 = c.host.query_count();
    assert_eq!(q1, q0 + 1, "first RX compile must query once");

    // Subsequent compiles on the same RX page hit `known_rx` fast-path: 0 `query()` calls!
    assert_eq!(run_slot(&c, &mut t, 1), 2);
    assert_eq!(run_slot(&c, &mut t, 2), 3);
    assert_eq!(
        c.host.query_count(),
        q1,
        "known_rx fast-path must skip host.query on subsequent compiles"
    );

    // 2. `DE-RT-4`: `VirtualAlloc(MEM_COMMIT, RW)` clears `known_rx`; next compile
    //    must re-query, see RW, hold the page RO (`Prot::Read`), and run new code.
    c.begin_commit(base, base + ps as u64);
    // SAFETY: our private mapping.
    assert_eq!(unsafe { libc::mprotect(base as *mut _, ps, rw) }, 0);
    write_fn(&mut map, 3, 333);
    c.end_commit(base, base + ps as u64, true, true, false);
    assert_eq!(run_slot(&c, &mut t, 3), 333);
    let q2 = c.host.query_count();
    assert!(
        q2 > q1,
        "end_commit must clear known_rx and force host.query on next compile"
    );
    assert_eq!(
        MacHost::new().query(base).map(|m| m.prot),
        Some(Prot::Read),
        "newly writable page after end_commit must be protected read-only by Armor"
    );

    // Next compile on the Armor-held writable page (`rec.guest.is_some()`) also skips `query()`!
    assert_eq!(run_slot(&c, &mut t, 4), 5);
    assert_eq!(
        c.host.query_count(),
        q2,
        "held rec.guest.is_some() fast-path must skip host.query"
    );

    // 3. Re-commit back to RX -> sets `known_rx`, then `begin_protect`/`end_protect` to RW
    //    must clear `known_rx` and force re-query + RO hold.
    c.begin_commit(base, base + ps as u64);
    // SAFETY: our private mapping.
    assert_eq!(unsafe { libc::mprotect(base as *mut _, ps, rx) }, 0);
    c.end_commit(base, base + ps as u64, true, false, false);
    assert_eq!(run_slot(&c, &mut t, 5), 6);
    let q3 = c.host.query_count();
    assert!(q3 > q2, "first compile after RX commit re-verifies RX");
    assert_eq!(run_slot(&c, &mut t, 6), 7);
    assert_eq!(
        c.host.query_count(),
        q3,
        "re-cached known_rx skips host.query again"
    );

    c.begin_protect(base, base + ps as u64, false);
    // SAFETY: our private mapping.
    assert_eq!(unsafe { libc::mprotect(base as *mut _, ps, rw) }, 0);
    write_fn(&mut map, 7, 777);
    c.end_protect(base, base + ps as u64, true, true, false);
    assert_eq!(run_slot(&c, &mut t, 7), 777);
    assert!(
        c.host.query_count() > q3,
        "begin_protect/end_protect must clear known_rx and force host.query"
    );
    assert_eq!(
        MacHost::new().query(base).map(|m| m.prot),
        Some(Prot::Read),
        "page made writable via protect must be re-protected read-only by Armor"
    );

    c.detach(t);
    // Restore RW so `Mapping::drop` cleans up cleanly.
    // SAFETY: our private mapping.
    let _ = unsafe { libc::mprotect(base as *mut _, ps, rw) };
    drop(map);
}
