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

/// C2: returning to non-canonical `u64::MAX` when `W_RAS_EPOCH == 0` on an
/// empty RAS matches slot 0's `RAS_EMPTY` tag; `ret_empty_stub` must restore
/// `x23` (`W_RAS_SP == W_RAS_BASE + 16`) and bail cleanly to `Stop::Fault`
/// without hitting L1 (`EMPTY == u64::MAX`) or crashing (both inline & glue RAS).
#[test]
fn ret_to_u64_max_at_epoch_zero_uses_ret_empty_stub() {
    use armor_core::state::Reason;
    for inline in [true, false] {
        let cache = make_cache(false, inline);
        let mut stack = vec![0u8; 0x4000];
        let sp0 = stack.as_mut_ptr() as u64 + 0x3800;
        // Write `u64::MAX` onto the guest stack so `ret` pops `u64::MAX`.
        // SAFETY: `sp0` lies inside `stack`.
        unsafe { (sp0 as *mut u64).write(u64::MAX) };
        let code: [u8; 1] = [0xc3]; // ret
        const BASE: u64 = 0x81_0000;
        let mut t = cache.attach().unwrap();
        t.state.rip = BASE;
        t.state.gpr[4] = sp0;
        t.state.fuel = 1 << 16;
        t.state.mxcsr = 0x1f80;
        // Force `W_RAS_EPOCH == 0` (models 16-bit epoch wrap) on an empty RAS.
        t.state.rt[W_RAS_EPOCH] = 0;
        let fetch = armor_runtime::slice_fetch(BASE, &code);
        let stop = cache.run(&mut t, &fetch, Some(BASE + 1));
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: u64::MAX,
            },
            "inline={inline}: returning to u64::MAX at epoch 0 must fault cleanly"
        );
        assert_eq!(t.state.gpr[4], sp0 + 8, "inline={inline}: ret popped RSP");
        assert_eq!(
            t.state.rt[W_RAS_SP],
            t.state.rt[W_RAS_BASE] + RAS_INIT_OFF,
            "inline={inline}: ret_empty_stub must restore W_RAS_SP to empty sentinel"
        );
        cache.detach(t);
    }
}

/// C1: 32-bit `Mode::X86` compact `!inline_ras && indirect_ic` execution:
/// verifies RAS hit, mismatched-RET miss, `Checked` SMC fallback (tail-call
/// cold stub routing through `noop_ret` without pushing RAS), and `.armorcache`
/// v9 warm reload patching both `CallDirect` and `Ret` cleanly.
#[test]
fn compact_x86_patch_direct_ras_hit_miss_checked_and_diskcache() {
    use armor_core::Mode;
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::{ModuleHints, PeIdentity};

    // 1. Execution + RAS hit + mismatched RET miss + direct patching in Mode::X86.
    let mut mem = vec![0u8; 0x8000];
    let guest_base = mem.as_mut_ptr() as u64;
    let stack_esp: u32 = 0x7000;
    let mut host_stack = vec![0u8; 0x4000];
    let host_sp = host_stack.as_mut_ptr() as u64 + 0x3800;
    // 32-bit guest code at guest VA 0x1000:
    //  0: b9 32 00 00 00       mov ecx, 50
    //  5: e8 10 00 00 00       call 26 (callee: add eax, 3; ret)
    // 10: 49                   dec ecx
    // 11: 75 f8                jnz 5
    // 13: e8 11 00 00 00       call 35 (mismatch: push 44; ret)
    // 18: 83 c0 01             add eax, 1
    // 21: eb 19                jmp 48 (end)
    // 23..26: 3x nop
    // 26: 83 c0 03             add eax, 3
    // 29: c3                   ret
    // 30..35: 5x nop
    // 35: 68 2c 10 00 00       push 0x102c (44: tramp)
    // 40: c3                   ret          ; mismatched!
    // 41..44: 3x nop
    // 44: 83 c0 0a             add eax, 10
    // 47: c3                   ret          ; pops outer frame (0x1012)!
    // 48: 90                   nop
    #[rustfmt::skip]
    let x86_code: [u8; 49] = [
        0xb9, 0x32, 0x00, 0x00, 0x00,
        0xe8, 0x10, 0x00, 0x00, 0x00,
        0x49, 0x75, 0xf8,
        0xe8, 0x11, 0x00, 0x00, 0x00,
        0x83, 0xc0, 0x01,
        0xeb, 0x19,
        0x90, 0x90, 0x90,
        0x83, 0xc0, 0x03, 0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90,
        0x68, 0x2c, 0x10, 0x40, 0x00, 0xc3,
        0x90, 0x90, 0x90,
        0x83, 0xc0, 0x0a, 0xc3,
        0x90,
    ];
    let gbase: u64 = 0x40_1000;
    let gend: u64 = gbase + x86_code.len() as u64;
    let make_x86_cache = |dir: Option<std::path::PathBuf>| {
        let mut h = MacHost::new();
        h.cache_dir = dir;
        Cache::new(
            h,
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: armor_core::Options {
                    mode: Mode::X86,
                    guest_base,
                    inline_ras: false,
                    indirect_ic: true,
                    inline_l1_indirect: true,
                    fuel_poll: false,
                    ..armor_core::Options::default()
                },
                smc: false,
                check_fuel: false,
                disk_cache: true,
                ..Config::default()
            },
        )
        .unwrap()
    };
    let dir = std::env::temp_dir().join(format!("armor-c1-ras-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let hints = ModuleHints {
        base: 0x40_0000,
        end: 0x40_2000,
        identity: PeIdentity {
            image_base: 0x40_0000,
            size_of_image: 0x2000,
            time_date_stamp: 0x1122_3344,
            checksum: 0x5566_7788,
            header_hash: 0x99aa_bbcc_ddee_ff01,
        },
        exec_ranges: vec![AddrRange::new(0x40_1000, 0x40_2000)],
        code_ranges: vec![AddrRange::new(0x40_1000, 0x40_2000)],
        ..ModuleHints::default()
    };
    let fetch = armor_runtime::slice_fetch(gbase, &x86_code);

    // Cold run: compile, patch compact CallDirect/Ret directly to glue, save `.armorcache`.
    let c1 = make_x86_cache(Some(dir.clone()));
    c1.add_pe_hints(hints.clone());
    let mut t1 = c1.attach().unwrap();
    t1.state.rip = gbase;
    t1.state.gpr[4] = host_sp;
    t1.state.set_esp(stack_esp);
    t1.state.mxcsr = 0x1f80;
    assert_eq!(c1.run(&mut t1, &fetch, Some(gend)), Stop::Done);
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 50 * 3 + 10 + 1);
    assert_eq!(t1.state.esp(), stack_esp);
    assert_eq!(
        t1.state.rt[W_RAS_SP],
        t1.state.rt[W_RAS_BASE] + RAS_INIT_OFF
    );
    // Verify the compiled `callee` region's hot `Ret` was patched directly to `b glue.ret`
    // and caller's `CallDirect` `bl .Lras_push_stub` was patched directly to `bl glue.ras_push`.
    let callee_reg = c1
        .index()
        .region_at(c1.lookup(gbase + 26).unwrap())
        .unwrap();
    // SAFETY: `callee_reg.end - 4` is the last hot instruction in the live code cache.
    let ret_word = unsafe { *((callee_reg.end - 4) as *const u32) };
    let expected_b_ret = armor_runtime::glue::branch(callee_reg.end - 4, c1.glue().ret).unwrap();
    assert_eq!(
        ret_word, expected_b_ret,
        "hot Ret must be patched to b glue.ret"
    );
    let caller_reg = c1.index().region_at(c1.lookup(gbase).unwrap()).unwrap();
    // Hot CallDirect tail is 12 B (`bl glue.ras_push; bl site; b cont`) at `end - 12..end`.
    // SAFETY: `caller_reg.end - 12` lies inside the live hot region.
    let bl_push_word = unsafe { *((caller_reg.end - 12) as *const u32) };
    let expected_bl_push =
        armor_runtime::glue::branch_like(0x9400_0000, caller_reg.end - 12, c1.glue().ras_push)
            .unwrap();
    assert_eq!(
        bl_push_word, expected_bl_push,
        "hot CallDirect must be patched to 1-insn bl glue.ras_push"
    );
    assert!(c1.save_disk_caches() >= 3);
    c1.detach(t1);

    // Warm reload from `.armorcache` v9: compiles == 0, `patch_direct_ras` still patches both.
    let c2 = make_x86_cache(Some(dir.clone()));
    c2.add_pe_hints(hints);
    let mut t2 = c2.attach().unwrap();
    t2.state.rip = gbase;
    t2.state.gpr[4] = host_sp;
    t2.state.set_esp(stack_esp);
    t2.state.mxcsr = 0x1f80;
    assert_eq!(c2.run(&mut t2, &fetch, Some(gend)), Stop::Done);
    assert_eq!(t2.state.gpr[0] & 0xffff_ffff, 50 * 3 + 10 + 1);
    assert_eq!(
        c2.stats.compiles.load(Relaxed),
        0,
        "warm reload must hit .armorcache"
    );
    assert!(c2.stats.disk_loaded.load(Relaxed) >= 3);
    let callee_reg2 = c2
        .index()
        .region_at(c2.lookup(gbase + 26).unwrap())
        .unwrap();
    // SAFETY: `callee_reg2.end - 4` is the last hot instruction in the live code cache.
    let ret_word2 = unsafe { *((callee_reg2.end - 4) as *const u32) };
    let expected_b_ret2 = armor_runtime::glue::branch(callee_reg2.end - 4, c2.glue().ret).unwrap();
    assert_eq!(
        ret_word2, expected_b_ret2,
        "warm-loaded hot Ret must be patched to b glue.ret"
    );
    let caller_reg2 = c2.index().region_at(c2.lookup(gbase).unwrap()).unwrap();
    // SAFETY: `caller_reg2.end - 12` lies inside the live hot region.
    let bl_push_word2 = unsafe { *((caller_reg2.end - 12) as *const u32) };
    let expected_bl_push2 =
        armor_runtime::glue::branch_like(0x9400_0000, caller_reg2.end - 12, c2.glue().ras_push)
            .unwrap();
    assert_eq!(
        bl_push_word2, expected_bl_push2,
        "warm-loaded hot CallDirect must be patched to bl glue.ras_push"
    );
    c2.detach(t2);
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Checked / unpatched fallback (unmasked MXCSR or Checked page): compact
    // `bl .Lras_push_stub` must tail-call `[x28, #GLUE_RAS_PUSH]` (`noop_ret`)
    // preserving `lr = &site` so CALL/RET still execute accurately with zero RAS push.
    let c3 = make_x86_cache(None);
    let mut t3 = c3.attach().unwrap();
    t3.state.rip = gbase;
    t3.state.gpr[4] = host_sp;
    t3.state.set_esp(stack_esp);
    // Unmask IM (bit 7 = 0) so `saved_glue` routes `GLUE_RAS_PUSH -> noop_ret` and skips `patch_direct_ras`.
    t3.state.mxcsr = 0x1f00;
    assert_eq!(c3.run(&mut t3, &fetch, Some(gend)), Stop::Done);
    assert_eq!(t3.state.gpr[0] & 0xffff_ffff, 50 * 3 + 10 + 1);
    assert_eq!(t3.state.esp(), stack_esp);
    assert_eq!(
        t3.state.rt[W_RAS_SP],
        t3.state.rt[W_RAS_BASE] + RAS_INIT_OFF
    );
    c3.detach(t3);
}

#[test]
fn asymmetric_x86_inline_ras_push_with_glue_ret_and_diskcache() {
    use armor_core::Mode;
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::{ModuleHints, PeIdentity};

    let mut mem = vec![0u8; 0x8000];
    let guest_base = mem.as_mut_ptr() as u64;
    let stack_esp: u32 = 0x7000;
    let mut host_stack = vec![0u8; 0x4000];
    let host_sp = host_stack.as_mut_ptr() as u64 + 0x3800;
    // 32-bit guest code at guest VA 0x40_1000:
    //  0: b9 32 00 00 00       mov ecx, 50
    //  5: f9                   stc
    //  6: e8 12 00 00 00       call 29 (callee: lea eax, [eax+3]; ret)
    // 11: 83 d0 00             adc eax, 0    ; CF survives inline push + glue.ret
    // 14: 49                   dec ecx
    // 15: 75 f4                jnz 5
    // 17: e8 11 00 00 00       call 39 (mismatch: push 0x401030; ret)
    // 22: 83 c0 01             add eax, 1
    // 25: eb 19                jmp 52 (end)
    // 27..29: 2x nop
    // 29: 8d 40 03             lea eax, [eax+3]
    // 32: c3                   ret
    // 33..39: 6x nop
    // 39: 68 30 10 40 00       push 0x401030 (48: tramp)
    // 44: c3                   ret
    // 45..48: 3x nop
    // 48: 83 c0 0a             add eax, 10
    // 51: c3                   ret
    // 52: 90                   nop
    #[rustfmt::skip]
    let x86_code: [u8; 53] = [
        0xb9, 0x32, 0x00, 0x00, 0x00,
        0xf9,
        0xe8, 0x12, 0x00, 0x00, 0x00,
        0x83, 0xd0, 0x00,
        0x49, 0x75, 0xf4,
        0xe8, 0x11, 0x00, 0x00, 0x00,
        0x83, 0xc0, 0x01,
        0xeb, 0x19,
        0x90, 0x90,
        0x8d, 0x40, 0x03, 0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x68, 0x30, 0x10, 0x40, 0x00, 0xc3,
        0x90, 0x90, 0x90,
        0x83, 0xc0, 0x0a, 0xc3,
        0x90,
    ];
    let gbase: u64 = 0x40_1000;
    let gend: u64 = gbase + x86_code.len() as u64;
    let make_cache_asym = |dir: Option<std::path::PathBuf>| {
        let mut h = MacHost::new();
        h.cache_dir = dir;
        Cache::new(
            h,
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: armor_core::Options {
                    mode: Mode::X86,
                    guest_base,
                    inline_ras: false,
                    inline_ras_push: true,
                    indirect_ic: true,
                    inline_l1_indirect: true,
                    fuel_poll: false,
                    ..armor_core::Options::default()
                },
                smc: false,
                check_fuel: false,
                disk_cache: true,
                ..Config::default()
            },
        )
        .unwrap()
    };
    let dir = std::env::temp_dir().join(format!("armor-asym-ras-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let hints = ModuleHints {
        base: 0x40_0000,
        end: 0x40_2000,
        identity: PeIdentity {
            image_base: 0x40_0000,
            size_of_image: 0x2000,
            time_date_stamp: 0x2233_4455,
            checksum: 0x6677_8899,
            header_hash: 0x1122_3344_5566_7788,
        },
        exec_ranges: vec![AddrRange::new(0x40_1000, 0x40_2000)],
        code_ranges: vec![AddrRange::new(0x40_1000, 0x40_2000)],
        ..ModuleHints::default()
    };
    let fetch = armor_runtime::slice_fetch(gbase, &x86_code);

    let c1 = make_cache_asym(Some(dir.clone()));
    c1.add_pe_hints(hints.clone());
    let mut t1 = c1.attach().unwrap();
    t1.state.rip = gbase;
    t1.state.gpr[4] = host_sp;
    t1.state.set_esp(stack_esp);
    t1.state.mxcsr = 0x1f80;
    assert_eq!(c1.run(&mut t1, &fetch, Some(gend)), Stop::Done);
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 50 * 4 + 10 + 1);
    assert_eq!(t1.state.esp(), stack_esp);
    assert_eq!(
        t1.state.rt[W_RAS_SP],
        t1.state.rt[W_RAS_BASE] + RAS_INIT_OFF
    );

    // Callee RET must still be patched directly to `b glue.ret` (`inline_ras == false`).
    let callee_reg = c1
        .index()
        .region_at(c1.lookup(gbase + 29).unwrap())
        .unwrap();
    // SAFETY: `callee_reg.end - 4` is the last hot instruction in the live code cache.
    let ret_word = unsafe { *((callee_reg.end - 4) as *const u32) };
    let expected_b_ret = armor_runtime::glue::branch(callee_reg.end - 4, c1.glue().ret).unwrap();
    assert_eq!(
        ret_word, expected_b_ret,
        "asymmetric mode must keep RET compact via b glue.ret"
    );

    // Caller CallDirect must use inline `stp x9, x10, [x23], #16` right before `bl site; b cont`,
    // NOT `bl glue.ras_push`.
    let caller_reg = c1.index().region_at(c1.lookup(gbase).unwrap()).unwrap();
    // SAFETY: `caller_reg.end - 12` lies inside the live hot region.
    let pre_bl_word = unsafe { *((caller_reg.end - 12) as *const u32) };
    assert_ne!(
        pre_bl_word & 0xfc00_0000,
        0x9400_0000,
        "inline_ras_push must not emit bl glue.ras_push"
    );
    // `stp x9, x10, [x23], #16` has opcode bits [31:22] == 0xa880_0000 >> 22 (post-index STP 64-bit).
    assert_eq!(
        pre_bl_word & 0xffc0_0000,
        0xa880_0000,
        "inline_ras_push must emit post-index stp right before CallDirect bl: {pre_bl_word:#x}"
    );

    assert!(c1.save_disk_caches() >= 3);
    c1.detach(t1);

    // Warm reload from `.armorcache`: compiles == 0, executes identically.
    let c2 = make_cache_asym(Some(dir.clone()));
    c2.add_pe_hints(hints);
    let mut t2 = c2.attach().unwrap();
    t2.state.rip = gbase;
    t2.state.gpr[4] = host_sp;
    t2.state.set_esp(stack_esp);
    t2.state.mxcsr = 0x1f80;
    assert_eq!(c2.run(&mut t2, &fetch, Some(gend)), Stop::Done);
    assert_eq!(t2.state.gpr[0] & 0xffff_ffff, 50 * 4 + 10 + 1);
    assert_eq!(c2.stats.compiles.load(Relaxed), 0);
    c2.detach(t2);
    let _ = std::fs::remove_dir_all(&dir);

    // Unmasked MXCSR disables inline_ras_push cleanly.
    let c3 = make_cache_asym(None);
    let mut t3 = c3.attach().unwrap();
    t3.state.rip = gbase;
    t3.state.gpr[4] = host_sp;
    t3.state.set_esp(stack_esp);
    t3.state.mxcsr = 0x1f00;
    assert_eq!(c3.run(&mut t3, &fetch, Some(gend)), Stop::Done);
    assert_eq!(t3.state.gpr[0] & 0xffff_ffff, 50 * 4 + 10 + 1);
    c3.detach(t3);
}

#[test]
fn backward_call_direct_skips_poll_only_for_acyclic_leaf() {
    use armor_core::Mode;
    use armor_runtime::rt::DOORBELL;

    let mut mem = vec![0u8; 0x8000];
    let guest_base = mem.as_mut_ptr() as u64;
    let stack_esp: u32 = 0x7000;
    let mut host_stack = vec![0u8; 0x4000];
    let host_sp = host_stack.as_mut_ptr() as u64 + 0x3800;
    let make_x86 = || {
        Cache::new(
            MacHost::new(),
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: armor_core::Options {
                    mode: Mode::X86,
                    guest_base,
                    inline_ras: false,
                    inline_ras_push: true,
                    indirect_ic: true,
                    inline_l1_indirect: true,
                    in_region_loops: false,
                    fuel_poll: false,
                    ..armor_core::Options::default()
                },
                smc: false,
                check_fuel: false,
                ..Config::default()
            },
        )
        .unwrap()
    };
    let decode_b_target = |site: u64, word: u32| -> u64 {
        let imm26 = ((word & 0x03ff_ffff) as i32) << 6 >> 6;
        (site as i64 + (imm26 as i64) * 4) as u64
    };

    // (a) Backward CallDirect into an acyclic `skip_l1_poll` leaf at LOWER address:
    //  0: 83 c0 03             add eax, 3          ; leaf at gbase+0 (skip_l1_poll == true)
    //  3: c3                   ret
    //  4..16: nop
    // 16: b9 14 00 00 00       mov ecx, 20         ; caller at gbase+16
    // 21: e8 e6 ff ff ff       call 0              ; backward CallDirect to leaf (0 < 21)!
    // 26: 49                   dec ecx
    // 27: 75 f8                jnz 21
    // 29: 90                   nop (end)
    let gbase: u64 = 0x40_2000;
    #[rustfmt::skip]
    let leaf_code: [u8; 30] = [
        0x83, 0xc0, 0x03, 0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0xb9, 0x14, 0x00, 0x00, 0x00,
        0xe8, 0xe6, 0xff, 0xff, 0xff,
        0x49, 0x75, 0xf8,
        0x90,
    ];
    let c1 = make_x86();
    let mut t1 = c1.attach().unwrap();
    t1.state.rip = gbase + 16;
    t1.state.gpr[4] = host_sp;
    t1.state.set_esp(stack_esp);
    t1.state.mxcsr = 0x1f80;
    assert_eq!(
        c1.run(
            &mut t1,
            &armor_runtime::slice_fetch(gbase, &leaf_code),
            Some(gbase + leaf_code.len() as u64)
        ),
        Stop::Done
    );
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 60);
    let leaf_reg = c1.index().region_at(c1.lookup(gbase).unwrap()).unwrap();
    assert!(
        leaf_reg.skip_l1_poll(),
        "acyclic add+ret leaf must set skip_l1_poll"
    );
    assert_ne!(
        leaf_reg.poll_entry(),
        leaf_reg.fp_entry(),
        "leaf still has a poll_entry distinct from fp_entry"
    );
    // Caller loop body at gbase+21 ends with `bl <leaf>; b <cont>`.
    let call_reg = c1
        .index()
        .region_at(c1.lookup(gbase + 21).unwrap())
        .unwrap();
    let bl_site = call_reg.end - 8;
    // SAFETY: `bl_site` is inside the live hot region.
    let bl_word = unsafe { *(bl_site as *const u32) };
    assert_eq!(bl_word & 0xfc00_0000, 0x9400_0000, "expected patched bl");
    assert_eq!(
        decode_b_target(bl_site, bl_word),
        leaf_reg.fp_entry(),
        "backward CallDirect into acyclic leaf must skip poll_entry and enter fp_entry"
    );
    c1.detach(t1);

    // (b) Mutual recursion A <-> B (`skip_l1_poll == false`): backward CallDirect
    // MUST land on `poll_entry`, and DOORBELL yields cleanly.
    //  0: 85 c9                test ecx, ecx       ; A at gbase+0
    //  2: 74 06                jz 10
    //  4: 49                   dec ecx
    //  5: e8 06 00 00 00       call 16 (B)
    // 10: c3                   ret
    // 11..16: nop
    // 16: 85 c9                test ecx, ecx       ; B at gbase+16
    // 18: 74 06                jz 26
    // 20: 49                   dec ecx
    // 21: e8 e6 ff ff ff       call 0 (A)          ; backward CallDirect to non-leaf A!
    // 26: c3                   ret
    // 27..32: nop
    // 32: e8 db ff ff ff       call 0 (A)          ; entry at gbase+32
    // 37: 90                   nop (end)
    #[rustfmt::skip]
    let rec_code: [u8; 38] = [
        0x85, 0xc9, 0x74, 0x06, 0x49, 0xe8, 0x06, 0x00, 0x00, 0x00, 0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90,
        0x85, 0xc9, 0x74, 0x06, 0x49, 0xe8, 0xe6, 0xff, 0xff, 0xff, 0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90,
        0xe8, 0xdb, 0xff, 0xff, 0xff,
        0x90,
    ];
    let c2 = make_x86();
    let mut t2 = c2.attach().unwrap();
    t2.state.rip = gbase + 32;
    t2.state.gpr[1] = 20; // ecx = 20
    t2.state.gpr[4] = host_sp;
    t2.state.set_esp(stack_esp);
    t2.state.mxcsr = 0x1f80;
    assert_eq!(
        c2.run(
            &mut t2,
            &armor_runtime::slice_fetch(gbase, &rec_code),
            Some(gbase + rec_code.len() as u64)
        ),
        Stop::Done
    );
    assert_eq!(t2.state.gpr[1] & 0xffff_ffff, 0);
    let a_reg = c2.index().region_at(c2.lookup(gbase).unwrap()).unwrap();
    assert!(
        !a_reg.skip_l1_poll(),
        "recursive A calling B must NOT set skip_l1_poll"
    );
    let b_reg = c2
        .index()
        .region_at(c2.lookup(gbase + 16).unwrap())
        .unwrap();
    let (b_bl_site, b_bl_word) = (b_reg.entry..b_reg.end)
        .step_by(4)
        .chain((b_reg.cold()..b_reg.cold_end()).step_by(4))
        .find_map(|addr| {
            // SAFETY: `addr` lies inside the live hot or cold region.
            let w = unsafe { *(addr as *const u32) };
            ((w & 0xfc00_0000) == 0x9400_0000).then_some((addr, w))
        })
        .expect("expected patched bl in B");
    assert_eq!(
        decode_b_target(b_bl_site, b_bl_word),
        a_reg.poll_entry(),
        "backward CallDirect into non-leaf A must still enter poll_entry"
    );
    // Verify DOORBELL is served during mutual recursion cleanly.
    let rec_doorbells = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let rd = std::sync::Arc::clone(&rec_doorbells);
    let mut h2b = MacHost::new();
    h2b.on_doorbell = Some(Box::new(move |_| {
        rd.fetch_add(1, Relaxed);
    }));
    let c2b = Cache::new(
        h2b,
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: armor_core::Options {
                mode: Mode::X86,
                guest_base,
                inline_ras: false,
                inline_ras_push: true,
                indirect_ic: true,
                inline_l1_indirect: true,
                in_region_loops: false,
                fuel_poll: false,
                ..armor_core::Options::default()
            },
            smc: false,
            check_fuel: false,
            ..Config::default()
        },
    )
    .unwrap();
    let mut t2b = c2b.attach().unwrap();
    t2b.state.rip = gbase + 32;
    t2b.state.gpr[1] = 100;
    t2b.state.gpr[4] = host_sp;
    t2b.state.set_esp(stack_esp);
    t2b.state.mxcsr = 0x1f80;
    c2b.signal_all(DOORBELL);
    assert_eq!(
        c2b.run(
            &mut t2b,
            &armor_runtime::slice_fetch(gbase, &rec_code),
            Some(gbase + rec_code.len() as u64)
        ),
        Stop::Done
    );
    assert!(
        rec_doorbells.load(Relaxed) >= 1,
        "mutual recursion must serve DOORBELL"
    );
    c2b.detach(t2b);
    c2.detach(t2);

    // (c) Backward `ExitKind::Direct` (`jmp`) MUST still land on `poll_entry`
    // (never skip poll on backward Direct!), and DOORBELL breaks an infinite
    // backward Direct loop by steering RIP to `gbase + 3`.
    //  0: 40                   inc eax             ; region at gbase+0
    //  1: eb fd                jmp 0               ; self backward Direct -> poll_entry!
    //  3: 90                   nop                 ; stop target
    let loop_code: [u8; 4] = [0x40, 0xeb, 0xfd, 0x90];
    let loop_doorbells = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let ld = std::sync::Arc::clone(&loop_doorbells);
    let mut h3 = MacHost::new();
    h3.on_doorbell = Some(Box::new(move |st| {
        ld.fetch_add(1, Relaxed);
        st.rip = gbase + 3;
    }));
    let c3 = Cache::new(
        h3,
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: armor_core::Options {
                mode: Mode::X86,
                guest_base,
                inline_ras: false,
                inline_ras_push: true,
                indirect_ic: true,
                inline_l1_indirect: true,
                in_region_loops: false,
                fuel_poll: false,
                ..armor_core::Options::default()
            },
            smc: false,
            check_fuel: false,
            ..Config::default()
        },
    )
    .unwrap();
    let mut t3 = c3.attach().unwrap();
    t3.state.rip = gbase;
    t3.state.gpr[4] = host_sp;
    t3.state.set_esp(stack_esp);
    t3.state.mxcsr = 0x1f80;
    let c3_ref = &c3;
    std::thread::scope(|s| {
        s.spawn(|| {
            while c3_ref.stats.links.load(Relaxed) == 0 {
                std::thread::yield_now();
            }
            c3_ref.signal_all(DOORBELL);
        });
        let stop = c3_ref.run(
            &mut t3,
            &armor_runtime::slice_fetch(gbase, &loop_code),
            Some(gbase + 3),
        );
        assert_eq!(stop, Stop::Done, "backward Direct loop must poll DOORBELL");
    });
    assert!(
        loop_doorbells.load(Relaxed) >= 1,
        "backward Direct loop must serve DOORBELL"
    );
    let loop_reg = c3.index().region_at(c3.lookup(gbase).unwrap()).unwrap();
    let b_site = loop_reg.end - 4;
    // SAFETY: `b_site` is inside the live hot region.
    let b_word = unsafe { *(b_site as *const u32) };
    assert_eq!(b_word & 0xfc00_0000, 0x1400_0000, "expected patched b");
    assert_eq!(
        decode_b_target(b_site, b_word),
        loop_reg.poll_entry(),
        "backward Direct must ALWAYS target poll_entry"
    );
    c3.detach(t3);
}
