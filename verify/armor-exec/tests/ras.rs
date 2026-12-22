//! Return address stack (RAS, spec §3.4) tests on the dev host:
//! direct and indirect CALL/RET pairing, flag preservation, mismatched RET,
//! deep recursion past the 1024-entry ring, SMC at the return site, and
//! `RAS_RESET`.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::rt::{RAS_RESET, W_RAS_BASE, W_RAS_EPOCH, W_RAS_SP};
use armor_runtime::thread::RAS_INIT_OFF;
use armor_runtime::{Cache, Config, Stop};
use std::sync::atomic::Ordering::Relaxed;

/// `inline`: the production return path (`Options::inline_ras`, with the
/// indirect IC and inline L1) instead of `glue::ras_push`/`glue::ret`.
fn make_cache(smc: bool, inline: bool) -> Cache<MacHost> {
    Cache::new(
        MacHost::new(),
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: armor_core::Options {
                inline_ras: inline,
                indirect_ic: inline,
                inline_l1_indirect: inline,
                ..armor_core::Options::default()
            },
            smc,
            ..Config::default()
        },
    )
    .unwrap()
}

/// Run each test body with the glue return stack and with the inline one.
macro_rules! both {
    ($($name:ident),*) => {
        mod inline_ras {
            $(#[test]
            fn $name() {
                super::$name(true);
            })*
        }
        mod glue_ras {
            $(#[test]
            fn $name() {
                super::$name(false);
            })*
        }
    };
}
both!(
    direct_and_indirect_calls_link_and_preserve_flags,
    mismatched_ret_does_not_pop_outer_frame,
    deep_recursion_past_ras_ring_is_exact,
    smc_at_return_site_invalidates_ras_epoch,
    poll_and_ras_reset_during_inline_returns_stay_exact
);

fn run_buf(
    cache: &Cache<MacHost>,
    code: &[u8],
    base: u64,
    end: u64,
    stack: u64,
    setup: impl FnOnce(&mut armor_runtime::Thread),
) -> armor_runtime::Thread {
    fault::install().unwrap();
    let mut t = cache.attach().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: t.state.glue_trap,
        index: cache.index(),
        mem_lo: 0,
        mem_hi: 0,
        smc: core::ptr::null(),
    });
    t.state.rip = base;
    t.state.gpr[4] = stack;
    t.state.fuel = 1 << 22;
    t.state.mxcsr = 0x1f80;
    setup(&mut t);
    let fetch = |pc: u64, buf: &mut [u8]| {
        let off = pc.saturating_sub(base) as usize;
        if off >= code.len() {
            return 0;
        }
        let n = (code.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&code[off..off + n]);
        n
    };
    assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
    t
}

fn direct_and_indirect_calls_link_and_preserve_flags(inline: bool) {
    let cache = make_cache(false, inline);
    let mut stack = vec![0u8; 0x4000];
    let sp0 = stack.as_mut_ptr() as u64 + 0x3800;
    const BASE: u64 = 0x40_0000;
    // Loop 200 times calling both a direct callee (adds 3, preserves flags) and
    // an indirect callee via rbx (adds 5, preserves flags). Carry is set by
    // `stc` before each call and consumed by `adc eax, 0` after each return to
    // prove ras_push / glue_call / glue_ret never clobber NZCV.
    //
    // 0:  b9 c8 00 00 00       mov ecx, 200
    // 5:  f9                   stc
    // 6:  e8 14 00 00 00       call 31 (direct_fn)
    // 11: 83 d0 00             adc eax, 0        ; +1 from CF surviving call+ret
    // 14: f9                   stc
    // 15: ff d3                call rbx          ; indirect_fn at BASE+35
    // 17: 83 d0 00             adc eax, 0        ; +1 from CF surviving call+ret
    // 20: ff c9                dec ecx
    // 22: 75 ed                jnz 5
    // 24: eb 0d                jmp 39 (end)
    // 26..31: 5x nop
    // 31: 8d 40 03             lea eax, [rax+3]  ; flag-free!
    // 34: c3                   ret
    // 35: 8d 40 05             lea eax, [rax+5]  ; flag-free!
    // 38: c3                   ret
    let code: [u8; 39] = [
        0xb9, 0xc8, 0x00, 0x00, 0x00, 0xf9, 0xe8, 0x14, 0x00, 0x00, 0x00, 0x83, 0xd0, 0x00, 0xf9,
        0xff, 0xd3, 0x83, 0xd0, 0x00, 0xff, 0xc9, 0x75, 0xed, 0xeb, 0x0d, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x8d, 0x40, 0x03, 0xc3, 0x8d, 0x40, 0x05, 0xc3,
    ];
    let t = run_buf(&cache, &code, BASE, BASE + code.len() as u64, sp0, |t| {
        t.state.gpr[3] = BASE + 35; // rbx = indirect_fn
    });
    // Per iteration: +3 (direct) + 1 (CF) + 5 (indirect) + 1 (CF) = +10.
    assert_eq!(t.state.gpr[0], 200 * 10);
    assert_eq!(t.state.gpr[4], sp0);
    assert_eq!(
        t.state.rt[W_RAS_SP],
        t.state.rt[W_RAS_BASE] + RAS_INIT_OFF,
        "balanced calls leave RAS_SP at W_RAS_BASE + 16"
    );
    // Direct call site, direct cont, indirect cont, and loop back-edge should all link.
    assert!(
        cache.stats.links.load(Relaxed) >= 4,
        "expected >=4 links (call site + 2 conts + loop), got {}",
        cache.stats.links.load(Relaxed)
    );
    cache.detach(t);
}

fn mismatched_ret_does_not_pop_outer_frame(inline: bool) {
    let cache = make_cache(false, inline);
    let mut stack = vec![0u8; 0x4000];
    let sp0 = stack.as_mut_ptr() as u64 + 0x3800;
    const BASE: u64 = 0x50_0000;
    // Outer calls mid; mid pushes trampoline target (BASE+27) and executes a
    // mismatched `ret` to it; trampoline adds 10 and returns back to outer's
    // return address (which is still on the guest stack AND on top of RAS!).
    //
    // 0:  e8 0b 00 00 00       call 16 (mid)
    // 5:  83 c0 01             add eax, 1
    // 8:  eb 16                jmp 32 (end)
    // 10..16: 6x nop
    // 16: 48 8d 15 04 00 00 00 lea rdx, [rip+4]  ; 23 + 4 = 27 (tramp)
    // 23: 52                   push rdx
    // 24: c3                   ret               ; mismatched: jumps to tramp (27)
    // 25..27: 2x nop
    // 27: 83 c0 0a             add eax, 10
    // 30: c3                   ret               ; matches outer's RAS entry (5)!
    // 31: 90                   nop
    let code: [u8; 32] = [
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xeb, 0x16, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x48, 0x8d, 0x15, 0x04, 0x00, 0x00, 0x00, 0x52, 0xc3, 0x90, 0x90, 0x83, 0xc0, 0x0a,
        0xc3, 0x90,
    ];
    let t = run_buf(&cache, &code, BASE, BASE + code.len() as u64, sp0, |_| {});
    assert_eq!(t.state.gpr[0], 11);
    assert_eq!(t.state.gpr[4], sp0);
    // The mismatched ret left outer's frame on RAS, and tramp's ret consumed it.
    assert_eq!(t.state.rt[W_RAS_SP], t.state.rt[W_RAS_BASE] + RAS_INIT_OFF);
    cache.detach(t);
}

fn deep_recursion_past_ras_ring_is_exact(inline: bool) {
    let cache = make_cache(false, inline);
    let mut stack = vec![0u8; 0x20000];
    let sp0 = stack.as_mut_ptr() as u64 + 0x1f000;
    const BASE: u64 = 0x60_0000;
    // sum(rcx): if rcx == 0 return 0; else return rcx + sum(rcx - 1).
    // Depth 1500 exceeds RAS_ENTRIES (1024), wrapping the ring on push and
    // falling back to L1 once the 1024 cached frames are popped.
    //
    // 0:  e8 02 00 00 00       call 7 (rec)
    // 5:  eb 16                jmp 29 (end)
    // 7:  48 85 c9             test rcx, rcx
    // 10: 75 01                jnz 13
    // 12: c3                   ret
    // 13: 51                   push rcx
    // 14: 48 ff c9             dec rcx
    // 17: e8 f1 ff ff ff       call 7 (rec)
    // 22: 59                   pop rcx
    // 23: 48 01 c8             add rax, rcx
    // 26: c3                   ret
    // 27..29: 2x nop
    let code: [u8; 29] = [
        0xe8, 0x02, 0x00, 0x00, 0x00, 0xeb, 0x16, 0x48, 0x85, 0xc9, 0x75, 0x01, 0xc3, 0x51, 0x48,
        0xff, 0xc9, 0xe8, 0xf1, 0xff, 0xff, 0xff, 0x59, 0x48, 0x01, 0xc8, 0xc3, 0x90, 0x90,
    ];
    let n = 1500u64;
    let t = run_buf(&cache, &code, BASE, BASE + code.len() as u64, sp0, |t| {
        t.state.gpr[1] = n; // rcx = 1500
    });
    assert_eq!(t.state.gpr[0], n * (n + 1) / 2);
    assert_eq!(t.state.gpr[4], sp0);
    cache.detach(t);
}

fn smc_at_return_site_invalidates_ras_epoch(inline: bool) {
    let cache = make_cache(true, inline);
    let ps = 16 << 10;
    // SAFETY: fresh private RW mapping, unmapped at the end.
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
    // Loop twice:
    //   0:  e8 07 00 00 00       call 12 (callee)
    //   5:  b8 01 00 00 00       mov eax, 1       ; callee patches imm byte at +6 to 0x2a!
    //   10: eb 0a                jmp 22 (end)
    //   12: 48 8b 0c 24          mov rcx, [rsp]   ; rcx = ret_pc (base+5)
    //   16: c6 41 01 2a          mov byte [rcx+1], 0x2a
    //   20: c3                   ret              ; must NOT hit stale cont for old mov eax,1
    //   21: 90                   nop
    let code: [u8; 22] = [
        0xe8, 0x07, 0x00, 0x00, 0x00, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0x48, 0x8b, 0x0c,
        0x24, 0xc6, 0x41, 0x01, 0x2a, 0xc3, 0x90,
    ];
    // SAFETY: inside the mapping.
    unsafe { core::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
    let end = base + code.len() as u64;
    let mut stack = vec![0u8; 0x4000];
    let sp0 = stack.as_mut_ptr() as u64 + 0x3800;
    fault::install().unwrap();
    let mut t = cache.attach().unwrap();
    let fetch = |pc: u64, buf: &mut [u8]| {
        let n = end.saturating_sub(pc).min(buf.len() as u64) as usize;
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
    // First prime the return-site region (`base+5`) by running from `base+5`,
    // so `cont` and L2 already hold the unpatched `mov eax, 1`.
    t.state.rip = base + 5;
    t.state.gpr[4] = sp0;
    t.state.fuel = 1 << 20;
    t.state.mxcsr = 0x1f80;
    assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
    assert_eq!(t.state.gpr[0], 1);

    let ras_before = t.state.rt[W_RAS_EPOCH];
    t.state.rip = base;
    t.state.gpr[0] = 0;
    t.state.gpr[4] = sp0;
    t.state.fuel = 1 << 20;
    assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
    assert_eq!(
        t.state.gpr[0], 0x2a,
        "ret must see patched instruction, not stale RAS target"
    );
    assert!(
        t.state.rt[W_RAS_EPOCH] > ras_before,
        "unlink must bump W_RAS_EPOCH"
    );

    // Also verify RAS_RESET clears the thread's RAS cleanly on the next run.
    cache.signal_all(RAS_RESET);
    t.state.rip = base;
    t.state.gpr[0] = 0;
    t.state.gpr[4] = sp0;
    t.state.fuel = 1 << 20;
    assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
    assert_eq!(t.state.gpr[0], 0x2a);

    drop(_armed);
    cache.detach(t);
    cache.release_pages(base, base + ps as u64);
    // SAFETY: mapping from above.
    unsafe { libc::munmap(page.cast(), ps) };
}

/// Doorbells, `RAS_RESET`s, unlinks and flushes land while a thread runs a
/// hot two-deep direct call/ret loop. Every doorbell (served wherever the
/// thread polls: region entries, or a RET whose fast path saw `POLL` set)
/// sees exact guest state, and the run ends with the model's result: a RET
/// never commits a pop or returns into dropped code once the poll word or
/// the RAS epoch says so.
fn poll_and_ras_reset_during_inline_returns_stay_exact(inline: bool) {
    use armor_core::state::CpuState;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    const BASE: u64 = 0x70_0000;
    const N: u64 = 3_000_000;
    //  0: mov ecx, N;  5: call 20;  10: dec ecx;  12: jnz 5;  14: jmp 35
    // 20: call 30;  25: inc rax;  28: ret
    // 30: lea rax, [rax+2];  34: ret
    let mut code = vec![0xb9];
    code.extend_from_slice(&(N as u32).to_le_bytes());
    code.extend_from_slice(&[0xe8, 10, 0, 0, 0, 0xff, 0xc9, 0x75, 0xf7, 0xeb, 0x13]);
    code.extend_from_slice(&[0x90; 4]);
    code.extend_from_slice(&[0xe8, 5, 0, 0, 0, 0x48, 0xff, 0xc0, 0xc3, 0x90]);
    code.extend_from_slice(&[0x48, 0x8d, 0x40, 0x02, 0xc3]);
    assert_eq!(code.len(), 35);
    let end = BASE + 35;
    let mut stack = vec![0u8; 0x4000];
    let sp0 = stack.as_mut_ptr() as u64 + 0x3800;
    let bad = Arc::new(AtomicU64::new(0));
    let mut host = MacHost::new();
    {
        let bad = bad.clone();
        host.on_doorbell = Some(Box::new(move |st: &mut CpuState| {
            let k = N - (st.gpr[1] & 0xffff_ffff);
            let (rax, rsp) = (st.gpr[0], st.gpr[4]);
            let ok = match st.rip - BASE {
                0 => rax == 0,
                5 => rax == 3 * k && rsp == sp0,
                20 => rax == 3 * k && rsp == sp0 - 8,
                30 => rax == 3 * k && rsp == sp0 - 16,
                25 => rax == 3 * k + 2 && rsp == sp0 - 8,
                10 => rax == 3 * k + 3 && rsp == sp0,
                14 | 35 => rax == 3 * N && rsp == sp0,
                _ => false,
            };
            if !ok {
                bad.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    let cache = Cache::new(
        host,
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: armor_core::Options {
                inline_ras: inline,
                indirect_ic: inline,
                inline_l1_indirect: inline,
                ..armor_core::Options::default()
            },
            smc: false,
            ..Config::default()
        },
    )
    .unwrap();
    let fetch = armor_runtime::slice_fetch(BASE, &code);
    std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            let mut t = cache.attach().unwrap();
            t.state.rip = BASE;
            t.state.gpr[4] = sp0;
            t.state.fuel = u64::MAX / 2;
            t.state.mxcsr = 0x1f80;
            let r = cache.run(&mut t, &fetch, Some(end));
            let out = (r, t.state.gpr[0], t.state.gpr[1], t.state.gpr[4]);
            cache.detach(t);
            out
        });
        let mut i = 0u64;
        while !h.is_finished() {
            cache.signal_all(armor_runtime::rt::DOORBELL);
            match i % 7 {
                1 => cache.signal_all(RAS_RESET),
                3 => {
                    // Drop the callees: their RAS continuations go stale.
                    cache.invalidate(None, BASE + 20, BASE + 21);
                    cache.invalidate(None, BASE + 30, BASE + 31);
                }
                5 if i % 35 == 5 => cache.flush(None),
                _ => {}
            }
            i += 1;
            std::thread::sleep(std::time::Duration::from_micros(30));
        }
        // A RET that misses (reset, stale epoch, poll) never pops, so
        // `RAS_SP` may end anywhere in the ring here.
        let (r, rax, rcx, rsp) = h.join().unwrap();
        assert_eq!((r, rax, rcx, rsp), (Stop::Done, 3 * N, 0, sp0));
        assert!(i > 20, "too few disturbances: {i}");
    });
    assert!(
        cache.host.doorbells.load(Relaxed) > 10,
        "too few doorbells landed"
    );
    assert_eq!(bad.load(Relaxed), 0, "inexact state at a doorbell");
    drop(stack);
}

/// Guest accesses targeting the thread's RAS `guard_hi` page must NOT spoof
/// `handle_ras_guard_fault` (only `rn == 23` RAS instructions qualify), while
/// legitimate RAS pushes past slot 1023 slide cleanly and return exact results.
#[test]
fn ras_guard_page_rejects_guest_spoof() {
    use armor_core::state::Reason;
    use armor_runtime::thread::RAS_BYTES;
    let cache = make_cache(false, true);
    fault::install().unwrap();
    let mut t = cache.attach().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: t.state.glue_trap,
        index: cache.index(),
        mem_lo: 0,
        mem_hi: 0,
        smc: core::ptr::null(),
    });
    let guard_hi = t.state.rt[W_RAS_BASE] + RAS_BYTES as u64;
    // mov [rdi], rax; ret — wild guest store to the RAS guard_hi page.
    let code: [u8; 4] = [0x48, 0x89, 0x07, 0xc3];
    const BASE: u64 = 0x80_0000;
    t.state.rip = BASE;
    t.state.gpr[7] = guard_hi; // rdi = guard_hi
    t.state.fuel = 1 << 16;
    t.state.mxcsr = 0x1f80;
    let fetch = armor_runtime::slice_fetch(BASE, &code);
    let stop = cache.run(&mut t, &fetch, Some(BASE + code.len() as u64));
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: BASE,
        },
        "guest store to RAS guard_hi must raise Reason::Access, not spoof RAS slide"
    );
    cache.detach(t);
}
