//! Self-modifying code on the dev host: the SMC page tracker (spec §4)
//! holds the guest's writable code page read-only, the guest's own store
//! faults, and the next run sees the new code.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Host, Prot, Stop};
use std::sync::atomic::Ordering::Relaxed;

#[test]
fn a_store_into_translated_code_retranslates_it() {
    let host = MacHost::new();
    let ps = 16 << 10;
    // SAFETY: a fresh private RW mapping, unmapped at the end.
    let page = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    } as *mut u8;
    assert_ne!(page as isize, -1);
    let base = page as u64;
    // mov eax, 1; mov byte [rip-11], 2 (the immediate above); then stop.
    let code = [0xb8, 1, 0, 0, 0, 0xc6, 0x05, 0xf5, 0xff, 0xff, 0xff, 2];
    // SAFETY: inside the mapping.
    unsafe { core::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
    let end = base + code.len() as u64;
    let cache = Cache::new(
        host,
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 2,
            opts: armor_core::Options::default(),
            smc: true,
            ..Config::default()
        },
    )
    .unwrap();
    fault::install().unwrap();
    let mut t = cache.attach().unwrap();
    let fetch = |pc: u64, buf: &mut [u8]| {
        // Up to `end`, so regions stop where the runs do.
        let n = end.saturating_sub(pc).min(buf.len() as u64) as usize;
        // SAFETY: [pc, pc + n) lies in the mapping, which stays readable.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
        n
    };
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: base,
        mem_hi: base + ps as u64,
        smc: &cache,
    });
    let mut run = || {
        t.state.rip = base;
        t.state.fuel = 1 << 20;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
        t.state.gpr[0]
    };
    assert_eq!(run(), 1);
    assert_eq!(cache.stats.smc_faults.load(Relaxed), 1);
    assert_eq!(run(), 2, "the second run must see the patched immediate");
    drop(_armed);
    cache.release_pages(base, base + ps as u64);
    // SAFETY: the mapping from above; nothing runs from it any more.
    unsafe { libc::munmap(page.cast(), ps) };
}

#[test]
fn pure_spin_drains_when_xpwl_becomes_nonzero() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, OnceLock};
    // Remote process sets ONLY `*W_XPWL = 1` without calling our in-process
    // `invalidate` first. The linked self-loop must poll `*W_XPWL` in
    // `poll_entry` so `serve_poll` runs `host.drain()`, invalidating the page.
    let xpwl = Arc::new(AtomicU32::new(0));
    let drained = Arc::new(AtomicBool::new(false));
    let patched = Arc::new(AtomicBool::new(false));
    let cache_cell: Arc<OnceLock<Arc<Cache<MacHost>>>> = Arc::new(OnceLock::new());
    const BASE: u64 = 0x40_0000;
    const END: u64 = BASE + 7;
    let xpwl_d = xpwl.clone();
    let drained_d = drained.clone();
    let cell_d = cache_cell.clone();
    let mut host = MacHost::new();
    host.xpwl = Some(xpwl.clone());
    host.on_drain = Some(Box::new(move || {
        if xpwl_d.swap(0, Ordering::AcqRel) != 0 {
            if let Some(c) = cell_d.get() {
                c.invalidate(None, BASE, END);
            }
            drained_d.store(true, Ordering::Release);
        }
    }));
    let cache = Arc::new(
        Cache::new(
            host,
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: armor_core::Options {
                    max_insts: 2,
                    ..armor_core::Options::default()
                },
                smc: false,
                ..Config::default()
            },
        )
        .unwrap(),
    );
    let _ = cache_cell.set(cache.clone());
    let spin: [u8; 7] = [0xb8, 1, 0, 0, 0, 0xeb, 0xf9];
    let done: [u8; 7] = [0xb8, 7, 0, 0, 0, 0x90, 0x90];
    let c2 = cache.clone();
    let p2 = patched.clone();
    let d2 = drained.clone();
    let h = std::thread::spawn(move || {
        let start = std::time::Instant::now();
        while c2.stats.links.load(Ordering::Relaxed) == 0 {
            if start.elapsed() >= std::time::Duration::from_secs(5) {
                p2.store(true, Ordering::Release);
                c2.invalidate(None, BASE, BASE + 0x1000);
                panic!("timed out waiting for self-loop link");
            }
            std::thread::yield_now();
        }
        p2.store(true, Ordering::Release);
        xpwl.store(1, Ordering::Release);
        let start = std::time::Instant::now();
        while !d2.load(Ordering::Acquire) {
            if start.elapsed() >= std::time::Duration::from_secs(5) {
                c2.invalidate(None, BASE, BASE + 0x1000);
                panic!("timed out waiting for pure-spin XPWL drain");
            }
            std::thread::yield_now();
        }
    });
    let mut t = cache.attach().unwrap();
    t.state.rip = BASE;
    t.state.fuel = u64::MAX / 2;
    t.state.mxcsr = 0x1f80;
    let fetch = |pc: u64, buf: &mut [u8]| {
        let src = if patched.load(Ordering::Acquire) {
            &done[..]
        } else {
            &spin[..]
        };
        let off = pc.saturating_sub(BASE) as usize;
        if off >= src.len() {
            return 0;
        }
        let n = (src.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&src[off..off + n]);
        n
    };
    assert_eq!(cache.run(&mut t, &fetch, Some(END)), Stop::Done);
    assert_eq!(t.state.gpr[0], 7);
    assert!(drained.load(Ordering::Acquire));
    h.join().unwrap();
}

#[test]
fn hot_smc_promotes_to_checked_and_handles_inline_and_ret_smc() {
    let host = MacHost::new();
    let ps = 16 << 10;
    // SAFETY: a fresh private RW mapping for hot-written code, plus a stack.
    let page = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    } as *mut u8;
    assert_ne!(page as isize, -1);
    let base = page as u64;
    let mut stack = vec![0u8; 4096];
    let sp0 = stack.as_mut_ptr() as u64 + 3840;
    let cache = Cache::new(
        host,
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 2,
            opts: armor_core::Options::default(),
            smc: true,
            // The page path: patch stores would keep the page Protected (see patch_smc.rs).
            patch_smc: false,
            ..Config::default()
        },
    )
    .unwrap();
    fault::install().unwrap();
    let mut t = cache.attach().unwrap();
    let end = base + 512;
    // 1) Hot rewrite loop on `base`: guest code on a synthetic driver address
    // patches `stub` (`mov eax, imm32; ret`) 40 times. The first 8 writes fault
    // and promote `page` to Checked; the remaining 32 run with zero extra faults.
    let stub = base;
    let init_stub = [0xb8u8, 0, 0, 0, 0, 0xc3];
    // SAFETY: `page` is freshly mapped RW.
    unsafe { core::ptr::copy_nonoverlapping(init_stub.as_ptr(), stub as *mut u8, init_stub.len()) };
    // Driver (synthetic RO code): `mov dword ptr [rdi], esi; jmp rcx` (89 37 ff e1).
    let driver_bytes = [0x89u8, 0x37, 0xff, 0xe1];
    const DRIVER: u64 = 0x40_0000;
    let ret_stop = end;
    let fetch = |pc: u64, buf: &mut [u8]| {
        if pc >= DRIVER && pc < DRIVER + driver_bytes.len() as u64 {
            let off = (pc - DRIVER) as usize;
            let n = (driver_bytes.len() - off).min(buf.len());
            buf[..n].copy_from_slice(&driver_bytes[off..off + n]);
            return n;
        }
        if pc < base || pc >= base + ps as u64 {
            return 0;
        }
        let n = (base + ps as u64 - pc).min(buf.len() as u64) as usize;
        // SAFETY: [pc, pc + n) lies inside `page`.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
        n
    };
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: base,
        mem_hi: base + ps as u64,
        smc: &cache,
    });
    for i in 1u32..=40 {
        // Push `ret_stop` on the guest stack so `ret` stops at `end`.
        // SAFETY: aligned slot inside `stack`.
        unsafe { (sp0 as *mut u64).write(ret_stop) };
        t.state.rip = DRIVER;
        t.state.gpr[1] = stub; // rcx = jump target
        t.state.gpr[6] = i as u64; // rsi = new imm32
        t.state.gpr[7] = stub + 1; // rdi = &imm32
        t.state.gpr[4] = sp0;
        t.state.fuel = 1 << 20;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(ret_stop)), Stop::Done);
        assert_eq!(t.state.gpr[0], i as u64, "iter {i}");
    }
    let faults_after_hot = cache.stats.smc_faults.load(Relaxed);
    assert!(
        faults_after_hot <= 10,
        "expected Checked promotion after 8 faults, got {faults_after_hot}"
    );
    assert_eq!(cache.stats.checked_pages.load(Relaxed), 1);

    // 2) Inline SMC on the already-Checked page (like ntcontinue_cache.smc_inline):
    // `mov byte ptr [rip + 1], cl; mov eax, 0x12345600; ret`
    let inl_addr = base + 128;
    let inl = [
        0x88u8, 0x0d, 0x01, 0, 0, 0, 0xb8, 0x00, 0x56, 0x34, 0x12, 0xc3,
    ];
    // SAFETY: inside `page`.
    unsafe { core::ptr::copy_nonoverlapping(inl.as_ptr(), inl_addr as *mut u8, inl.len()) };
    for i in 0u64..20 {
        // SAFETY: aligned slot inside `stack`.
        unsafe { (sp0 as *mut u64).write(ret_stop) };
        t.state.rip = inl_addr;
        t.state.gpr[1] = i; // rcx
        t.state.gpr[4] = sp0;
        t.state.fuel = 1 << 20;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(ret_stop)), Stop::Done);
        assert_eq!(t.state.gpr[0], 0x1234_5600 | (i & 0xff), "inline iter {i}");
    }

    // 3) Return-after-SMC on the already-Checked page (like ret_after_smc):
    // caller at `base + 256`: `call callee; mov eax, imm32; ret`
    // callee at `base + 320`: `mov byte ptr [rcx], dl; ret` (patches caller's imm32!)
    let caller = base + 256;
    let callee = base + 320;
    let rel = (callee as i64 - (caller as i64 + 5)) as i32;
    let mut c_bytes = [0u8; 11];
    c_bytes[0] = 0xe8;
    c_bytes[1..5].copy_from_slice(&rel.to_le_bytes());
    c_bytes[5] = 0xb8;
    c_bytes[10] = 0xc3;
    let callee_bytes = [0x88u8, 0x11, 0xc3]; // mov [rcx], dl; ret
    // SAFETY: inside `page`.
    unsafe {
        core::ptr::copy_nonoverlapping(c_bytes.as_ptr(), caller as *mut u8, c_bytes.len());
        core::ptr::copy_nonoverlapping(
            callee_bytes.as_ptr(),
            callee as *mut u8,
            callee_bytes.len(),
        );
    }
    for i in 1u64..=20 {
        // SAFETY: aligned slot inside `stack`.
        unsafe { (sp0 as *mut u64).write(ret_stop) };
        t.state.rip = caller;
        t.state.gpr[1] = caller + 6; // rcx = &imm32
        t.state.gpr[2] = i; // rdx = new byte
        t.state.gpr[4] = sp0;
        t.state.fuel = 1 << 20;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(ret_stop)), Stop::Done);
        assert_eq!(t.state.gpr[0], i & 0xff, "ret_after_smc iter {i}");
    }
    // Zero additional write faults after Checked promotion!
    assert_eq!(cache.stats.smc_faults.load(Relaxed), faults_after_hot);

    // 4) Cooldown demotion: once a Checked page stops changing (e.g. a CoreCLR
    // or Mono JIT code page after method emission finishes), hot quiet execution
    // past CHECKED_COOLDOWN_NS demotes it back to Protected so direct links,
    // L1, and RAS resume at full speed, while future SMC writes still fault.
    let loop_addr = base + 384;
    let loop_bytes = [0x48u8, 0xff, 0xc9, 0x75, 0xfb, 0xc3]; // dec rcx; jnz -5; ret
    // SAFETY: inside `page`.
    unsafe {
        core::ptr::copy_nonoverlapping(loop_bytes.as_ptr(), loop_addr as *mut u8, loop_bytes.len());
    }
    // Compile the loop first: compiling onto a Checked page restarts its
    // quiet period, so the cooldown must elapse after the compile.
    // SAFETY: aligned slot inside `stack`.
    unsafe { (sp0 as *mut u64).write(ret_stop) };
    t.state.rip = loop_addr;
    t.state.gpr[1] = 1;
    t.state.gpr[4] = sp0;
    t.state.fuel = 1 << 20;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(&mut t, &fetch, Some(ret_stop)), Stop::Done);
    std::thread::sleep(std::time::Duration::from_millis(520));
    let links_before = cache.stats.links.load(Relaxed);
    // SAFETY: aligned slot inside `stack`.
    unsafe { (sp0 as *mut u64).write(ret_stop) };
    t.state.rip = loop_addr;
    t.state.gpr[1] = 200; // rcx = 200 (> CHECKED_DEMOTE_HITS)
    t.state.gpr[4] = sp0;
    t.state.fuel = 1 << 20;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(&mut t, &fetch, Some(ret_stop)), Stop::Done);
    assert_eq!(t.state.gpr[1], 0);
    assert!(
        cache.stats.links.load(Relaxed) > links_before,
        "expected cooled-down Checked page to demote and link back-edge"
    );
    // Subsequent write to the demoted page faults cleanly and updates guest code.
    // SAFETY: aligned slot inside `stack`.
    unsafe { (sp0 as *mut u64).write(ret_stop) };
    t.state.rip = DRIVER;
    t.state.gpr[1] = stub;
    t.state.gpr[6] = 0x7777;
    t.state.gpr[7] = stub + 1;
    t.state.gpr[4] = sp0;
    t.state.fuel = 1 << 20;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(&mut t, &fetch, Some(ret_stop)), Stop::Done);
    assert_eq!(t.state.gpr[0], 0x7777);
    assert_eq!(cache.stats.smc_faults.load(Relaxed), faults_after_hot + 1);

    drop(_armed);
    cache.release_pages(base, base + ps as u64);
    // SAFETY: the mapping from above; nothing runs from it any more.
    unsafe { libc::munmap(page.cast(), ps) };
}

/// V8 on Windows flips its JIT pages W^X with `VirtualAlloc(MEM_COMMIT,
/// prot)` over committed pages, rewrites them while writable and never
/// flushes the x64 icache. Wine reports such a commit only through
/// `NotifyMemoryAlloc` (`Cache::begin_commit` / `end_commit`). The kernel's
/// commit also replaces any read-only hold Armor had on the page, so a later
/// guest store doesn't fault: only these calls can drop the stale code.
#[test]
fn a_commit_over_translated_code_retranslates_it() {
    let host = MacHost::new();
    let ps = 16 << 10;
    // SAFETY: a fresh private RW mapping, unmapped at the end.
    let page = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    } as *mut u8;
    assert_ne!(page as isize, -1);
    let base = page as u64;
    let end = base + 5;
    // `mov eax, imm32`; the run stops at `end`.
    let write = |imm: u8| {
        // SAFETY: inside the mapping, which the caller made writable.
        unsafe { core::ptr::copy_nonoverlapping([0xb8, imm, 0, 0, 0].as_ptr(), page, 5) };
    };
    let cache = Cache::new(
        host,
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 2,
            opts: armor_core::Options::default(),
            smc: true,
            ..Config::default()
        },
    )
    .unwrap();
    fault::install().unwrap();
    let mut t = cache.attach().unwrap();
    let fetch = |pc: u64, buf: &mut [u8]| {
        let n = end.saturating_sub(pc).min(buf.len() as u64) as usize;
        // SAFETY: [pc, pc + n) lies in the mapping, which stays readable.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
        n
    };
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: base,
        mem_hi: base + ps as u64,
        smc: &cache,
    });
    let mut run = || {
        t.state.rip = base;
        t.state.fuel = 1 << 20;
        t.state.mxcsr = 0x1f80;
        assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
        t.state.gpr[0]
    };
    let (rw, rx) = (
        libc::PROT_READ | libc::PROT_WRITE,
        libc::PROT_READ | libc::PROT_EXEC,
    );
    // `VirtualAlloc(base, MEM_COMMIT, prot)` as Wine runs it: `NotifyMemoryAlloc`
    // before, the kernel setting the protection (Armor's hold or not), after.
    let commit = |prot: libc::c_int| {
        cache.begin_commit(base, base + ps as u64);
        // SAFETY: the mapping from above.
        assert_eq!(unsafe { libc::mprotect(page.cast(), ps, prot) }, 0);
        let writable = prot & libc::PROT_WRITE != 0;
        cache.end_commit(base, base + ps as u64, true, writable, false);
    };

    // 1. V8's cycle: code written while RW, committed RX, run; committed RW,
    //    rewritten, committed RX, run.
    write(1);
    commit(rx);
    assert_eq!(run(), 1);
    commit(rw);
    write(2);
    commit(rx);
    assert_eq!(run(), 2, "code rewritten between W^X commits");

    // 2. Code translated from a writable page: Armor holds it read-only. A
    //    commit replaces that hold, so Armor must forget it: giving it back
    //    later (a free, a file read) must not put RW over the guest's RX.
    let prot = || MacHost::new().query(base).map(|m| m.prot);
    commit(rw);
    write(3);
    assert_eq!(run(), 3);
    assert_eq!(prot(), Some(Prot::Read), "translated writable code is held");
    commit(rx);
    cache.release_pages(base, base + ps as u64);
    assert_eq!(
        prot(),
        Some(Prot::ReadExec),
        "no stale hold restored over the commit"
    );
    commit(rw);
    write(4);
    assert_eq!(
        run(),
        4,
        "code rewritten after a commit replaced Armor's hold"
    );

    drop(_armed);
    cache.release_pages(base, base + ps as u64);
    // SAFETY: the mapping from above; nothing runs from it any more.
    unsafe { libc::munmap(page.cast(), ps) };
}

#[test]
fn self_decrypting_rip_relative_stub_retranslates_and_loops() {
    // 25-byte self-decrypting / self-re-encrypting CPUID stub:
    //   +0:  xor dword [rip+0], 0x8b07e98f   (decrypts 0x2908791f -> 0xa20f9090 = nop; nop; cpuid)
    //   +10: 1f 79 08 29                     (0x1f is #UD in 64-bit mode while encrypted)
    //   +14: add dword [rip-14], 0x86f8e88f  (0xa20f9090 + 0x86f8e88f = 0x2908791f, re-encrypts)
    //   +24: ret
    const STUB: [u8; 25] = [
        0x81, 0x35, 0x00, 0x00, 0x00, 0x00, 0x8f, 0xe9, 0x07, 0x8b, 0x1f, 0x79, 0x08, 0x29, 0x81,
        0x05, 0xf2, 0xff, 0xff, 0xff, 0x8f, 0xe8, 0xf8, 0x86, 0xc3,
    ];
    let ps = 16 << 10;
    fault::install().unwrap();
    for patch_smc in [true, false] {
        let host = MacHost::new();
        // SAFETY: fresh private RW mapping, unmapped before returning.
        let page = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                ps,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        } as *mut u8;
        assert_ne!(page as isize, -1);
        let base = page as u64;
        // SAFETY: inside the freshly mapped page.
        unsafe { core::ptr::copy_nonoverlapping(STUB.as_ptr(), page, STUB.len()) };
        let done_pc = base + 0x100;
        let cache = Cache::new(
            host,
            Config {
                arena_size: 2 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 2,
                opts: armor_core::Options::default(),
                smc: true,
                patch_smc,
                ..Config::default()
            },
        )
        .unwrap();
        let mut t = cache.attach().unwrap();
        let fetch = |pc: u64, buf: &mut [u8]| {
            let lim = base + STUB.len() as u64;
            if pc < base || pc >= lim {
                return 0;
            }
            let n = (lim - pc).min(buf.len() as u64) as usize;
            // SAFETY: `[pc, pc + n)` lies in the mapped page.
            unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
            n
        };
        let (jit_lo, jit_hi) = cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: cache.glue().trap,
            index: cache.index(),
            mem_lo: base,
            mem_hi: base + ps as u64,
            smc: &cache,
        });
        let mut stack = [0u64; 16];
        // Execute 24 consecutive invocations (crossing Protected -> Checked threshold too!)
        // cycling through CPUID leaf 0 and brand leaves 0x80000002..=0x80000004.
        let leaves = [0u64, 0x8000_0002, 0x8000_0003, 0x8000_0004];
        for iter in 0..24usize {
            let leaf = leaves[iter % leaves.len()];
            stack[8] = done_pc;
            t.state.rip = base;
            t.state.gpr[0] = leaf;
            t.state.gpr[1] = 0;
            t.state.gpr[2] = 0;
            t.state.gpr[3] = 0;
            t.state.gpr[4] = stack.as_ptr() as u64 + 64;
            t.state.fuel = 1 << 20;
            t.state.mxcsr = 0x1f80;
            assert_eq!(
                cache.run(&mut t, &fetch, Some(done_pc)),
                Stop::Done,
                "patch_smc={patch_smc} iter={iter} leaf={leaf:#x}: must decrypt, run cpuid, and re-encrypt without #UD"
            );
            if leaf == 0 {
                assert_ne!(t.state.gpr[0] as u32, 0, "cpuid leaf 0 eax");
                assert_ne!(t.state.gpr[3] as u32, 0, "cpuid leaf 0 ebx");
            }
            // SAFETY: `page` is readable for `ps` bytes.
            let enc = unsafe { (page.add(10) as *const [u8; 4]).read_unaligned() };
            assert_eq!(
                enc,
                [0x1f, 0x79, 0x08, 0x29],
                "patch_smc={patch_smc} iter={iter}: stub must restore encrypted bytes"
            );
        }
        drop(_armed);
        cache.release_pages(base, base + ps as u64);
        // SAFETY: unmapping our test page after disarming.
        unsafe { libc::munmap(page.cast(), ps) };
    }
}

#[test]
fn two_region_backward_loop_drains_when_xpwl_becomes_nonzero() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, OnceLock};
    // Two-region cycle `A -> B -> A` (where `dst_guest < src_guest`) must
    // observe `*W_XPWL != 0` and drain without any direct in-process invalidate.
    let xpwl = Arc::new(AtomicU32::new(0));
    let drained = Arc::new(AtomicBool::new(false));
    let patched = Arc::new(AtomicBool::new(false));
    let cache_cell: Arc<OnceLock<Arc<Cache<MacHost>>>> = Arc::new(OnceLock::new());
    const BASE_A: u64 = 0x41_0000;
    const BASE_B: u64 = 0x42_0000;
    const END_A: u64 = BASE_A + 10;
    let xpwl_d = xpwl.clone();
    let drained_d = drained.clone();
    let cell_d = cache_cell.clone();
    let mut host = MacHost::new();
    host.xpwl = Some(xpwl.clone());
    host.on_drain = Some(Box::new(move || {
        if xpwl_d.swap(0, Ordering::AcqRel) != 0 {
            if let Some(c) = cell_d.get() {
                c.invalidate(None, BASE_A, BASE_A + 0x1000);
            }
            drained_d.store(true, Ordering::Release);
        }
    }));
    let cache = Arc::new(
        Cache::new(
            host,
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: armor_core::Options {
                    max_insts: 2,
                    ..armor_core::Options::default()
                },
                smc: false,
                ..Config::default()
            },
        )
        .unwrap(),
    );
    let _ = cache_cell.set(cache.clone());
    let spin_a: [u8; 10] = [0xb8, 1, 0, 0, 0, 0xe9, 0xf6, 0xff, 0x00, 0x00];
    let done_a: [u8; 10] = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90];
    let spin_b: [u8; 10] = [0xb9, 2, 0, 0, 0, 0xe9, 0xf6, 0xff, 0xfe, 0xff];
    let c2 = cache.clone();
    let p2 = patched.clone();
    let d2 = drained.clone();
    let h = std::thread::spawn(move || {
        let start = std::time::Instant::now();
        while c2.stats.links.load(Ordering::Relaxed) < 2 {
            if start.elapsed() >= std::time::Duration::from_secs(5) {
                p2.store(true, Ordering::Release);
                c2.invalidate(None, BASE_A, BASE_A + 0x1000);
                panic!("timed out waiting for A->B->A links");
            }
            std::thread::yield_now();
        }
        p2.store(true, Ordering::Release);
        xpwl.store(1, Ordering::Release);
        let start = std::time::Instant::now();
        while !d2.load(Ordering::Acquire) {
            if start.elapsed() >= std::time::Duration::from_secs(5) {
                c2.invalidate(None, BASE_A, BASE_A + 0x1000);
                panic!("timed out waiting for two-region XPWL drain");
            }
            std::thread::yield_now();
        }
    });
    let mut t = cache.attach().unwrap();
    t.state.rip = BASE_A;
    t.state.fuel = u64::MAX / 2;
    t.state.mxcsr = 0x1f80;
    let fetch = |pc: u64, buf: &mut [u8]| {
        let (base, src): (u64, &[u8]) = if pc >= BASE_B {
            (BASE_B, &spin_b[..])
        } else if patched.load(Ordering::Acquire) {
            (BASE_A, &done_a[..])
        } else {
            (BASE_A, &spin_a[..])
        };
        let off = pc.saturating_sub(base) as usize;
        if off >= src.len() {
            return 0;
        }
        let n = (src.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&src[off..off + n]);
        n
    };
    assert_eq!(cache.run(&mut t, &fetch, Some(END_A)), Stop::Done);
    assert_eq!(t.state.gpr[0], 7);
    assert!(drained.load(Ordering::Acquire));
    h.join().unwrap();
}

#[test]
fn polymorphic_indirect_loop_drains_when_xpwl_becomes_nonzero() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, OnceLock};
    // Polymorphic indirect loop (`A` bounces between `B` and `C` via `jmp rdx`,
    // bypassing monomorphic IC onto inline L1 probe) must still observe
    // `*W_XPWL != 0` and drain without any direct in-process invalidate.
    let xpwl = Arc::new(AtomicU32::new(0));
    let drained = Arc::new(AtomicBool::new(false));
    let patched = Arc::new(AtomicBool::new(false));
    let cache_cell: Arc<OnceLock<Arc<Cache<MacHost>>>> = Arc::new(OnceLock::new());
    const BASE_A: u64 = 0x41_0000;
    const BASE_B: u64 = 0x42_0000;
    const BASE_C: u64 = 0x43_0000;
    const END_A: u64 = BASE_A + 8;
    let xpwl_d = xpwl.clone();
    let drained_d = drained.clone();
    let cell_d = cache_cell.clone();
    let mut host = MacHost::new();
    host.xpwl = Some(xpwl.clone());
    host.on_drain = Some(Box::new(move || {
        if xpwl_d.swap(0, Ordering::AcqRel) != 0 {
            if let Some(c) = cell_d.get() {
                c.invalidate(None, BASE_A, BASE_A + 0x1000);
            }
            drained_d.store(true, Ordering::Release);
        }
    }));
    let cache = Arc::new(
        Cache::new(
            host,
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: armor_core::Options {
                    inline_l1_indirect: true,
                    ..armor_core::Options::default()
                },
                smc: false,
                ..Config::default()
            },
        )
        .unwrap(),
    );
    let _ = cache_cell.set(cache.clone());
    // A: `xor rdx, rcx; jmp rdx` (alternates rdx between BASE_B and BASE_C when rcx = BASE_B ^ BASE_C)
    //    48 31 ca  ff e2  90 90 90
    let spin_a: [u8; 8] = [0x48, 0x31, 0xca, 0xff, 0xe2, 0x90, 0x90, 0x90];
    // Done A: `mov eax, 7; nop*3`
    let done_a: [u8; 8] = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90];
    // B and C: `jmp rbx` (rbx == BASE_A): ff e3
    let jump_rbx: [u8; 2] = [0xff, 0xe3];
    let c2 = cache.clone();
    let p2 = patched.clone();
    let d2 = drained.clone();
    let h = std::thread::spawn(move || {
        let start = std::time::Instant::now();
        while c2.stats.compiles.load(Ordering::Relaxed) < 3 {
            if start.elapsed() >= std::time::Duration::from_secs(5) {
                p2.store(true, Ordering::Release);
                c2.invalidate(None, BASE_A, BASE_A + 0x1000);
                panic!("timed out waiting for polymorphic A/B/C compiles");
            }
            std::thread::yield_now();
        }
        // Let the polymorphic IC promote to bypassed inline L1 before signaling.
        std::thread::sleep(std::time::Duration::from_millis(5));
        p2.store(true, Ordering::Release);
        xpwl.store(1, Ordering::Release);
        let start = std::time::Instant::now();
        while !d2.load(Ordering::Acquire) {
            if start.elapsed() >= std::time::Duration::from_secs(5) {
                c2.invalidate(None, BASE_A, BASE_A + 0x1000);
                panic!("timed out waiting for polymorphic indirect XPWL drain");
            }
            std::thread::yield_now();
        }
    });
    let mut t = cache.attach().unwrap();
    t.state.rip = BASE_A;
    t.state.gpr[3] = BASE_A; // rbx
    t.state.gpr[1] = BASE_B ^ BASE_C; // rcx
    t.state.gpr[2] = BASE_B; // rdx
    t.state.fuel = u64::MAX / 2;
    t.state.mxcsr = 0x1f80;
    let fetch = |pc: u64, buf: &mut [u8]| {
        let (base, src): (u64, &[u8]) = if pc >= BASE_C {
            (BASE_C, &jump_rbx[..])
        } else if pc >= BASE_B {
            (BASE_B, &jump_rbx[..])
        } else if patched.load(Ordering::Acquire) {
            (BASE_A, &done_a[..])
        } else {
            (BASE_A, &spin_a[..])
        };
        let off = pc.saturating_sub(base) as usize;
        if off >= src.len() {
            return 0;
        }
        let n = (src.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&src[off..off + n]);
        n
    };
    assert_eq!(cache.run(&mut t, &fetch, Some(END_A)), Stop::Done);
    assert_eq!(t.state.gpr[0], 7);
    assert!(drained.load(Ordering::Acquire));
    h.join().unwrap();
}
