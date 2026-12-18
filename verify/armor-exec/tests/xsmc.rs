//! Cross-thread self-modifying code with the production dispatch shortcuts
//! on (indirect ICs, the inline L1 probe, inline RAS): one guest thread
//! spins through polymorphic `jmp rbx` exits into two handlers while a
//! second guest thread rewrites one handler's immediate, round after round.
//! Each round must reach the spinning thread: a stale translation that
//! survives an SMC invalidation (an L1 entry, an IC literal, a link) keeps
//! it on the old code forever, the livelock packed games showed on a
//! Snapdragon 8 Gen 2.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::state::CpuState;
use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop};
use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::{Duration, Instant};

/// macOS arm64 pages.
const PS: usize = 16 << 10;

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

    /// An aligned word another thread writes (volatile: polled).
    fn read_u32(&self, off: u64) -> u32 {
        // SAFETY: inside the mapping, which stays readable.
        unsafe { core::ptr::read_volatile((self.base + off) as *const u32) }
    }

    /// Any 4 bytes (an instruction's immediate).
    fn read_imm32(&self, off: u64) -> u32 {
        // SAFETY: inside the mapping, which stays readable.
        unsafe { ((self.base + off) as *const u32).read_unaligned() }
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: the mapping from `new`; nothing runs from it any more.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

// Page 0: the runner loop at 0 and the patcher at 0x800. Page 1: the
// handlers. Page 2: the runner's published value. Page 3: stacks.
const RUNNER: u64 = 0;
const PATCHER: u64 = 0x800;
const H0: u64 = PS as u64 + 0x100;
const H1: u64 = PS as u64 + 0x200;
const OUT: u64 = 2 * PS as u64;
const STOP: u64 = 0x7_0000;

fn program(m: &Mem) {
    // loop: lea rcx, [rip + 2]; jmp rbx
    // back: mov [rdi], eax; xchg rbp, rbx; cmp eax, esi; jne loop; ret
    m.put(
        RUNNER,
        &[
            0x48, 0x8d, 0x0d, 0x02, 0, 0, 0, // lea rcx, [rip + 2]
            0xff, 0xe3, // jmp rbx
            0x89, 0x07, // mov [rdi], eax
            0x48, 0x87, 0xdd, // xchg rbp, rbx
            0x39, 0xf0, // cmp eax, esi
            0x0f, 0x85, 0xea, 0xff, 0xff, 0xff, // jne loop
            0xc3, // ret
        ],
    );
    // mov [rdi], esi; ret
    m.put(PATCHER, &[0x89, 0x37, 0xc3]);
    // mov eax, imm32; jmp rcx
    m.put(H0, &[0xb8, 0x11, 0x11, 0x11, 0x11, 0xff, 0xe1]);
    m.put(H1, &[0xb8, 0x00, 0x00, 0x00, 0x00, 0xff, 0xe1]);
}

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

/// Production dispatch: ICs, the inline L1 probe and inline RAS on.
fn config(patch_smc: bool, inline_l1: bool) -> Config {
    Config {
        arena_size: 4 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 8,
        opts: armor_core::Options {
            in_region_loops: true,
            inline_ras: true,
            indirect_ic: true,
            inline_l1_indirect: inline_l1,
            ..armor_core::Options::default()
        },
        smc: true,
        patch_smc,
        // Far above any real JIT's burst: every round stays a patch store.
        patch_burst: 1 << 20,
        ..Config::default()
    }
}

/// `rounds` rewrites of H1's immediate by a second guest thread; each must
/// reach the spinning thread within `wait`. Returns how many timed out.
fn cross_thread_rounds(cfg: Config, rounds: u32, wait: Duration) -> u32 {
    let m = Mem::new(4 * PS);
    program(&m);
    let stuck = Arc::new(AtomicBool::new(false));
    let mut host = MacHost::new();
    let final_v = rounds + 1;
    {
        let stuck = stuck.clone();
        // A runner stuck on old code: end its loop from outside.
        host.on_doorbell = Some(Box::new(move |st: &mut CpuState| {
            if stuck.load(Acquire) {
                st.gpr[6] = st.gpr[0];
            }
        }));
    }
    let cache = Cache::new(host, cfg).unwrap();
    let fetch = fetcher(&m);
    let started = AtomicBool::new(false);
    let runner_state = AtomicU64::new(0);
    let mut timeouts = 0u32;
    std::thread::scope(|sc| {
        let runner = sc.spawn(|| {
            let _armed = arm(&cache, &m);
            let mut t = cache.attach().unwrap();
            runner_state.store(&*t.state as *const CpuState as u64, Release);
            let mut stack = vec![0u64; 512];
            let top = stack.len() - 8;
            stack[top] = STOP;
            t.state.rip = m.base + RUNNER;
            t.state.gpr[4] = &stack[top] as *const u64 as u64;
            t.state.gpr[3] = m.base + H0; // rbx
            t.state.gpr[5] = m.base + H1; // rbp
            t.state.gpr[6] = final_v as u64; // esi: the last round's value
            t.state.gpr[7] = m.base + OUT; // rdi
            t.state.fuel = u64::MAX / 2;
            t.state.mxcsr = 0x1f80;
            started.store(true, Release);
            let r = cache.run(&mut t, &fetch, Some(STOP));
            cache.detach(t);
            r
        });
        while !started.load(Acquire) {
            std::thread::yield_now();
        }
        let _armed = arm(&cache, &m);
        let mut t = cache.attach().unwrap();
        let mut stack = vec![0u64; 512];
        let top = stack.len() - 8;
        for v in 1..=final_v {
            stack[top] = STOP;
            t.state.rip = m.base + PATCHER;
            t.state.gpr[4] = &stack[top] as *const u64 as u64;
            t.state.gpr[6] = v as u64; // esi
            t.state.gpr[7] = m.base + H1 + 1; // rdi: H1's immediate
            t.state.fuel = 1 << 40;
            t.state.mxcsr = 0x1f80;
            assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
            if v == final_v {
                break;
            }
            let t0 = Instant::now();
            while m.read_u32(OUT) != v {
                if t0.elapsed() > wait {
                    timeouts += 1;
                    eprintln!(
                        "round {v}: runner still publishes {:#x} after {wait:?}",
                        m.read_u32(OUT)
                    );
                    break;
                }
                std::thread::yield_now();
            }
            if timeouts > 3 {
                break;
            }
        }
        cache.detach(t);
        // The last round ends the runner; a stuck one gets a nudge.
        let t0 = Instant::now();
        while !runner.is_finished() {
            if t0.elapsed() > wait {
                stuck.store(true, Release);
                let p = runner_state.load(Acquire) as *mut CpuState;
                // SAFETY: the runner's state stays registered until it detaches.
                unsafe {
                    armor_runtime::rt::word(p, armor_runtime::rt::W_POLL)
                        .fetch_or(armor_runtime::rt::DOORBELL, Release);
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(runner.join().unwrap(), Stop::Done);
        if stuck.load(Relaxed) {
            timeouts += 1;
        }
    });
    eprintln!("{:?}", cache.stats);
    timeouts
}

#[test]
fn cross_thread_patch_stores_reach_an_inline_l1_spinner() {
    assert_eq!(
        cross_thread_rounds(config(true, true), 300, Duration::from_secs(2)),
        0
    );
}

#[test]
fn cross_thread_page_path_writes_reach_an_inline_l1_spinner() {
    assert_eq!(
        cross_thread_rounds(config(false, true), 300, Duration::from_secs(2)),
        0
    );
}

#[test]
fn cross_thread_patch_stores_reach_a_glue_l1_spinner() {
    assert_eq!(
        cross_thread_rounds(config(true, false), 300, Duration::from_secs(2)),
        0
    );
}

// ---- churn: several runners, a code patcher and a data writer on one page ----

const CH_RUN: u64 = 0; // page 0: runner loop
const CH_PATCH: u64 = 0x800; // page 0: `mov [rdi], esi; ret`
const CH_WRITE: u64 = 0xa00; // page 0: data-writer loop
const CH_H: u64 = PS as u64; // page 1: 8 handlers, 0x40 apart
const CH_DATA: u64 = PS as u64 + 0x3000; // page 1: a data word next to the handlers
const CH_TABLE: u64 = 2 * PS as u64; // page 2: handler table (8 × u64)
const CH_FLAG: u64 = 2 * PS as u64 + 0x100; // page 2: stop flag
const CH_OUT: u64 = 2 * PS as u64 + 0x200; // page 2: runner k publishes at OUT + 0x40 k

fn churn_program(m: &Mem) {
    // loop: mov rax, [rbx + r8*8]; lea rcx, [rip + 2]; jmp rax
    // back: mov [rdi + r8*4], eax; inc r8; and r8, 7; cmp dword [rsi], 0; je loop; ret
    m.put(
        CH_RUN,
        &[
            0x4a, 0x8b, 0x04, 0xc3, // mov rax, [rbx + r8*8]
            0x48, 0x8d, 0x0d, 0x02, 0, 0, 0, // lea rcx, [rip + 2]
            0xff, 0xe0, // jmp rax
            0x42, 0x89, 0x04, 0x87, // mov [rdi + r8*4], eax
            0x49, 0xff, 0xc0, // inc r8
            0x49, 0x83, 0xe0, 0x07, // and r8, 7
            0x83, 0x3e, 0x00, // cmp dword [rsi], 0
            0x74, 0xe3, // je loop
            0xc3, // ret
        ],
    );
    m.put(CH_PATCH, &[0x89, 0x37, 0xc3]);
    // l: mov [rdi], ecx; dec ecx; jnz l; ret
    m.put(CH_WRITE, &[0x89, 0x0f, 0xff, 0xc9, 0x75, 0xfa, 0xc3]);
    for k in 0..8u64 {
        let mut h = vec![0xb8];
        h.extend_from_slice(&((k as u32) << 24).to_le_bytes());
        h.extend_from_slice(&[0xff, 0xe1]); // jmp rcx
        m.put(CH_H + 0x40 * k, &h);
        m.put(CH_TABLE + 8 * k, &(m.base + CH_H + 0x40 * k).to_le_bytes());
    }
}

fn run_guest(
    cache: &Cache<MacHost>,
    t: &mut armor_runtime::Thread,
    fetch: &(dyn Fn(u64, &mut [u8]) -> usize + Sync),
    stack: &mut [u64],
    rip: u64,
    regs: &[(usize, u64)],
) {
    let top = stack.len() - 8;
    stack[top] = STOP;
    t.state.rip = rip;
    t.state.gpr[4] = &stack[top] as *const u64 as u64;
    for &(r, v) in regs {
        t.state.gpr[r] = v;
    }
    t.state.fuel = u64::MAX / 2;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(t, fetch, Some(STOP)), Stop::Done, "from {rip:#x}");
}

/// Three runners cycle through eight handlers by `jmp rax`; a patcher
/// rewrites one handler per round and waits until every runner returned
/// the new value from it; a data writer keeps storing next to the handlers
/// (patch stores, then the page path, Checked promotion and demotion).
fn churn(cfg: Config, rounds: u32, wait: Duration) -> u32 {
    let m = Mem::new(4 * PS);
    churn_program(&m);
    let cache = Cache::new(MacHost::new(), cfg).unwrap();
    let timeouts = churn_on(&cache, &m, rounds, wait);
    eprintln!("{:?}", cache.stats);
    timeouts
}

fn churn_on(cache: &Cache<MacHost>, m: &Mem, rounds: u32, wait: Duration) -> u32 {
    const RUNNERS: u64 = 3;
    let fetch = fetcher(m);
    let ready = AtomicU64::new(0);
    let writer_stop = AtomicBool::new(false);
    let mut timeouts = 0u32;
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for r in 0..RUNNERS {
            let (fetch, ready) = (&fetch, &ready);
            hs.push(sc.spawn(move || {
                let _armed = arm(cache, m);
                let mut t = cache.attach().unwrap();
                let mut stack = vec![0u64; 512];
                ready.fetch_add(1, Release);
                run_guest(
                    cache,
                    &mut t,
                    fetch,
                    &mut stack,
                    m.base + CH_RUN,
                    &[
                        (3, m.base + CH_TABLE),          // rbx
                        (6, m.base + CH_FLAG),           // rsi
                        (7, m.base + CH_OUT + 0x40 * r), // rdi
                        (8, r % 8),                      // r8
                    ],
                );
                cache.detach(t);
            }));
        }
        {
            let (fetch, writer_stop) = (&fetch, &writer_stop);
            hs.push(sc.spawn(move || {
                let _armed = arm(cache, m);
                let mut t = cache.attach().unwrap();
                let mut stack = vec![0u64; 512];
                while !writer_stop.load(Acquire) {
                    run_guest(
                        cache,
                        &mut t,
                        fetch,
                        &mut stack,
                        m.base + CH_WRITE,
                        &[(1, 200), (7, m.base + CH_DATA)],
                    );
                    std::thread::sleep(Duration::from_micros(200));
                }
                cache.detach(t);
            }));
        }
        while ready.load(Acquire) < RUNNERS {
            std::thread::yield_now();
        }
        let _armed = arm(cache, m);
        let mut t = cache.attach().unwrap();
        let mut stack = vec![0u64; 512];
        for v in 1..=rounds {
            let k = (v % 8) as u64;
            let val = (k as u32) << 24 | v;
            run_guest(
                cache,
                &mut t,
                &fetch,
                &mut stack,
                m.base + PATCHER_OF_CHURN,
                &[(6, val as u64), (7, m.base + CH_H + 0x40 * k + 1)],
            );
            let t0 = Instant::now();
            for r in 0..RUNNERS {
                while m.read_u32(CH_OUT + 0x40 * r + 4 * k) != val {
                    if t0.elapsed() > wait {
                        timeouts += 1;
                        eprintln!(
                            "round {v}: runner {r} still returns {:#x} from handler {k}",
                            m.read_u32(CH_OUT + 0x40 * r + 4 * k)
                        );
                        break;
                    }
                    std::thread::yield_now();
                }
            }
            if timeouts > 3 {
                break;
            }
        }
        cache.detach(t);
        writer_stop.store(true, Release);
        // SAFETY: the flag word lies in the mapping; runners read it each lap.
        unsafe { core::ptr::write_volatile((m.base + CH_FLAG) as *mut u32, 1) };
        for h in hs {
            h.join().unwrap();
        }
    });
    timeouts
}

const PATCHER_OF_CHURN: u64 = CH_PATCH;

#[test]
fn churning_code_page_converges_with_production_dispatch() {
    let mut cfg = config(true, true);
    cfg.patch_burst = Config::default().patch_burst;
    assert_eq!(churn(cfg, 400, Duration::from_secs(3)), 0);
}

#[test]
fn churning_code_page_converges_without_patch_stores() {
    assert_eq!(churn(config(false, true), 400, Duration::from_secs(3)), 0);
}

/// `ARMOR_CACHE=1` over the same churn: the code pages are a module's
/// immutable code as far as `.armorcache` knows (a packed image's RWX
/// sections), so every SMC write must drop staged regions and taint the
/// pages. The file saved afterwards must not bring any patched handler back:
/// a fresh cache over the same (now RX) pages returns each handler's
/// current immediate, and still loads the untouched runner code.
#[test]
fn churning_code_page_with_armorcache_never_resurrects_old_code() {
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::{ModuleHints, PeIdentity};
    let dir = std::env::temp_dir().join(format!("armor-xsmc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let m = Mem::new(4 * PS);
    churn_program(&m);
    let hints = || ModuleHints {
        base: m.base,
        end: m.base + 4 * PS as u64,
        identity: PeIdentity {
            image_base: m.base,
            time_date_stamp: 0x5eed,
            size_of_image: 4 * PS as u32,
            checksum: 0,
            header_hash: 0x6d68_7269_7365,
        },
        exec_ranges: vec![AddrRange::new(m.base, m.base + 2 * PS as u64)],
        ..ModuleHints::default()
    };
    let mut cfg = config(true, true);
    cfg.patch_burst = Config::default().patch_burst;
    cfg.disk_cache = true;
    {
        let cache = Cache::new(MacHost::with_cache_dir(&dir), cfg).unwrap();
        cache.add_pe_hints(hints());
        assert_eq!(churn_on(&cache, &m, 200, Duration::from_secs(3)), 0);
        cache.save_disk_caches();
        // A slow run (a loaded machine) may have written the records at a
        // mid-run checkpoint (quiet module, 5 s in) before this save.
        assert!(
            cache.stats.disk_saved.load(Relaxed) > 0,
            "nothing was staged: the test lost its point: {:?}",
            cache.stats
        );
        cache.release_pages(m.base, m.base + 2 * PS as u64);
        eprintln!("{:?}", cache.stats);
    }
    // An image's code pages: read + execute.
    // SAFETY: our mapping; nothing runs from it right now.
    let rc = unsafe { libc::mprotect(m.base as *mut _, 2 * PS, libc::PROT_READ | libc::PROT_EXEC) };
    assert_eq!(rc, 0);
    let cache = Cache::new(MacHost::with_cache_dir(&dir), cfg).unwrap();
    cache.add_pe_hints(hints());
    let fetch = fetcher(&m);
    let _armed = arm(&cache, &m);
    let mut t = cache.attach().unwrap();
    let mut stack = vec![0u64; 512];
    // SAFETY: the flag word lies in the RW data page: one lap per run.
    unsafe { core::ptr::write_volatile((m.base + CH_FLAG) as *mut u32, 1) };
    for k in 0..8u64 {
        run_guest(
            &cache,
            &mut t,
            &fetch,
            &mut stack,
            m.base + CH_RUN,
            &[
                (3, m.base + CH_TABLE),
                (6, m.base + CH_FLAG),
                (7, m.base + CH_OUT),
                (8, k),
            ],
        );
        let want = m.read_imm32(CH_H + 0x40 * k + 1);
        assert_eq!(
            m.read_u32(CH_OUT + 4 * k),
            want,
            "handler {k} came back stale"
        );
    }
    cache.detach(t);
    assert!(
        cache.stats.disk_loaded.load(Relaxed) > 0,
        "the runner's regions should load: {:?}",
        cache.stats
    );
    drop(_armed);
    // SAFETY: restore RW so `Mem`'s drop and later tests see plain memory.
    unsafe { libc::mprotect(m.base as *mut _, 2 * PS, libc::PROT_READ | libc::PROT_WRITE) };
    let _ = std::fs::remove_dir_all(&dir);
}

/// The same churn over a packed image's RWX code section (`code_ranges`
/// only, nothing immutable): regions there persist as byte-verified records
/// (the churned handlers' page goes Checked, so theirs never stage). The
/// next process runs over the same pages, still writable, after each
/// handler's immediate and the patcher routine were rewritten (a different
/// unpack): no handler may come back stale, the runner's untouched code
/// must come from its record, and the patcher's record must miss.
#[test]
fn churning_rwx_section_with_verified_armorcache_never_runs_stale_code() {
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::{ModuleHints, PeIdentity};
    let dir = std::env::temp_dir().join(format!("armor-xsmc-rwx-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let m = Mem::new(4 * PS);
    churn_program(&m);
    let hints = || ModuleHints {
        base: m.base,
        end: m.base + 4 * PS as u64,
        identity: PeIdentity {
            image_base: m.base,
            time_date_stamp: 0x5eed,
            size_of_image: 4 * PS as u32,
            checksum: 0,
            header_hash: 0x7277_7873_6563,
        },
        code_ranges: vec![AddrRange::new(m.base, m.base + 2 * PS as u64)],
        ..ModuleHints::default()
    };
    let mut cfg = config(true, true);
    cfg.patch_burst = Config::default().patch_burst;
    cfg.disk_cache = true;
    {
        let cache = Cache::new(MacHost::with_cache_dir(&dir), cfg).unwrap();
        cache.add_pe_hints(hints());
        assert_eq!(churn_on(&cache, &m, 200, Duration::from_secs(3)), 0);
        cache.save_disk_caches();
        // A slow run (a loaded machine) may have written the records at a
        // mid-run checkpoint (quiet module, 5 s in) before this save.
        assert!(
            cache.stats.disk_saved.load(Relaxed) > 0,
            "nothing was staged: the test lost its point: {:?}",
            cache.stats
        );
        cache.release_pages(m.base, m.base + 2 * PS as u64);
        eprintln!("{:?}", cache.stats);
    }
    // Another unpack: every handler returns another value, and the patcher
    // becomes `mov eax, 0x1234; ret`.
    for k in 0..8u64 {
        let v = 0x5a00_0000u32 | k as u32;
        m.put(CH_H + 0x40 * k + 1, &v.to_le_bytes());
    }
    m.put(CH_PATCH, &[0xb8, 0x34, 0x12, 0, 0, 0xc3]);
    let cache = Cache::new(MacHost::with_cache_dir(&dir), cfg).unwrap();
    cache.add_pe_hints(hints());
    let fetch = fetcher(&m);
    let _armed = arm(&cache, &m);
    let mut t = cache.attach().unwrap();
    let mut stack = vec![0u64; 512];
    // SAFETY: the flag word lies in the RW data page: one lap per run.
    unsafe { core::ptr::write_volatile((m.base + CH_FLAG) as *mut u32, 1) };
    for k in 0..8u64 {
        run_guest(
            &cache,
            &mut t,
            &fetch,
            &mut stack,
            m.base + CH_RUN,
            &[
                (3, m.base + CH_TABLE),
                (6, m.base + CH_FLAG),
                (7, m.base + CH_OUT),
                (8, k),
            ],
        );
        assert_eq!(
            m.read_u32(CH_OUT + 4 * k),
            0x5a00_0000 | k as u32,
            "handler {k} came back stale"
        );
    }
    run_guest(&cache, &mut t, &fetch, &mut stack, m.base + CH_PATCH, &[]);
    assert_eq!(t.state.gpr[0], 0x1234, "the old patcher ran");
    cache.detach(t);
    let s = &cache.stats;
    eprintln!("{s:?}");
    assert!(
        s.disk_verified.load(Relaxed) > 0,
        "the runner's regions should come from their records: {s:?}"
    );
    assert_eq!(
        s.disk_verify_misses.load(Relaxed),
        1,
        "the rewritten patcher must miss: {s:?}"
    );
    drop(_armed);
    let _ = std::fs::remove_dir_all(&dir);
}
