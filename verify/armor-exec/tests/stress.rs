//! Code-cache stress (spec §8 "Flush"): 8 guest threads share one small
//! cache while other threads unlink regions, flush the whole cache and
//! ring doorbells. Every doorbell checks the thread's guest state is exact
//! at that boundary; every thread's final state must match a model.
//!
//! `ARMOR_STRESS_STEPS` sets the guest steps per thread (default 60k; the
//! gate runs debug builds).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::state::CpuState;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop, slice_fetch};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const BASE: u64 = 0x4000_0000;
const BLOCK: u64 = 32;
const N: u64 = 1500;
const DONE: u64 = BASE + N * BLOCK;

fn imm(i: u64) -> u32 {
    (i.wrapping_mul(2_654_435_761) >> 7) as u32 & 0x7fff_ffff
}

/// Full period over the N blocks (Hull–Dobell: 61 - 1 is divisible by 2,
/// 3, 5 and 4; 7 is coprime to 1500).
fn next(i: u64) -> u64 {
    (i * 61 + 7) % N
}

/// Block i: `add rax, imm; dec rcx; jz done; jmp next` (every 5th block
/// jumps through rdx: an indirect exit).
fn program() -> Vec<u8> {
    let mut c = Vec::new();
    for i in 0..N {
        let at = BASE + i * BLOCK;
        let start = c.len();
        c.extend_from_slice(&[0x48, 0x05]);
        c.extend_from_slice(&imm(i).to_le_bytes());
        c.extend_from_slice(&[0x48, 0xff, 0xc9]);
        let jz_end = at + (c.len() - start) as u64 + 6;
        c.extend_from_slice(&[0x0f, 0x84]);
        c.extend_from_slice(&((DONE as i64 - jz_end as i64) as i32).to_le_bytes());
        let t = BASE + next(i) * BLOCK;
        if i.is_multiple_of(5) {
            c.extend_from_slice(&[0x48, 0xba]);
            c.extend_from_slice(&t.to_le_bytes());
            c.extend_from_slice(&[0xff, 0xe2]);
        } else {
            let end = at + (c.len() - start) as u64 + 5;
            c.push(0xe9);
            c.extend_from_slice(&((t as i64 - end as i64) as i32).to_le_bytes());
        }
        c.resize(start + BLOCK as usize, 0x90);
    }
    c.push(0x90);
    c
}

/// (rax, block) after `k` steps from block `b0`. The walk is one cycle of
/// length N, so whole laps add the sum of every block's immediate.
fn model(b0: u64, k: u64) -> (u64, u64) {
    let lap: u64 = (0..N).map(|i| imm(i) as u64).sum();
    let (mut rax, mut b) = ((k / N).wrapping_mul(lap), b0);
    for _ in 0..k % N {
        rax = rax.wrapping_add(imm(b) as u64);
        b = next(b);
    }
    (rax, b)
}

#[test]
fn eight_threads_share_a_flushing_cache() {
    let steps: u64 = std::env::var("ARMOR_STRESS_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60_000);
    let code = program();
    // Exact-state check at every doorbell: rip is the block reached after
    // `steps - rcx` steps and rax its prefix sum.
    let bad = Arc::new(AtomicU64::new(0));
    let mut host = MacHost::new();
    {
        let (bad, steps_c) = (bad.clone(), steps);
        host.on_doorbell = Some(Box::new(move |st: &mut CpuState| {
            let k = steps_c - st.gpr[1];
            let b0 = st.gpr[15]; // r15: the start block (the program never writes it)
            let (rax, b) = model(b0, k);
            let ok = st.gpr[0] == rax && (st.rip == BASE + b * BLOCK || st.rip == DONE);
            if !ok {
                bad.fetch_add(1, Ordering::Relaxed);
            }
            if k.is_multiple_of(3) {
                std::thread::yield_now(); // a parked thread
            }
        }));
    }
    let cfg = Config {
        arena_size: 96 << 10,
        arenas: 3,
        l2_log2: 10,
        max_threads: 16,
        opts: armor_core::Options {
            in_region_loops: true,
            indirect_ic: true,
            ..armor_core::Options::default()
        },
        smc: false,
        ..Config::default()
    };
    let cache = Cache::new(host, cfg).unwrap();
    let stop = AtomicBool::new(false);
    let fetch = slice_fetch(BASE, &code);
    std::thread::scope(|sc| {
        let mut runners = Vec::new();
        let mut handles = Vec::new();
        for k in 0..8u64 {
            let (cache, fetch) = (&cache, &fetch);
            let (tx, rx) = std::sync::mpsc::channel();
            runners.push(rx);
            handles.push(sc.spawn(move || {
                let mut t = cache.attach().unwrap();
                tx.send(&*t.state as *const CpuState as usize).unwrap();
                let b0 = (k * 97) % N;
                let st = &mut t.state;
                st.gpr[0] = 0;
                st.gpr[1] = steps;
                st.gpr[15] = b0;
                st.rip = BASE + b0 * BLOCK;
                st.fuel = u64::MAX / 2;
                let r = cache.run(&mut t, fetch, Some(DONE));
                let out = (r, t.state.gpr[0], t.state.gpr[1], t.state.rip);
                // Return `t` still attached so `ringer` never writes to a
                // detached `CpuState` reclaimed from `limbo_threads` on flush.
                (b0, t, out)
            }));
        }
        let ptrs: Vec<usize> = runners.iter().map(|r| r.recv().unwrap()).collect();
        // Chaos: unlink random ranges, flush from outside, ring doorbells.
        let chaos = sc.spawn(|| {
            let mut x = 0x9e37_79b9u64;
            let mut n = 0u64;
            while !stop.load(Ordering::Relaxed) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let b = x % N;
                cache.invalidate(None, BASE + b * BLOCK, BASE + (b + 3) * BLOCK);
                if n.is_multiple_of(500) {
                    cache.flush(None);
                }
                n += 1;
                std::thread::yield_now();
            }
            n
        });
        let stop_r = &stop;
        let ringer = sc.spawn(move || {
            let stop = stop_r;
            let mut i = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let p = ptrs[i % ptrs.len()] as *mut CpuState;
                // SAFETY: every runner keeps its attached `Thread` alive until
                // after `ringer.join()`, so every `p` stays valid here.
                unsafe {
                    armor_runtime::rt::word(p, armor_runtime::rt::W_POLL)
                        .fetch_or(armor_runtime::rt::DOORBELL, Ordering::AcqRel);
                }
                i += 1;
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            i
        });
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        stop.store(true, Ordering::Relaxed);
        let chaos_rounds = chaos.join().unwrap();
        let rings = ringer.join().unwrap();
        for (b0, t, (r, rax, rcx, rip)) in results {
            cache.detach(t);
            assert_eq!(r, Stop::Done, "thread from block {b0}");
            assert_eq!((rcx, rip), (0, DONE));
            assert_eq!(rax, model(b0, steps).0, "thread from block {b0}");
        }
        let s = &cache.stats;
        eprintln!(
            "stress: steps/thread {steps}, chaos rounds {chaos_rounds}, rings {rings}, {:?}",
            s
        );
        assert!(s.flushes.load(Ordering::Relaxed) >= 2);
        assert!(s.links.load(Ordering::Relaxed) > 0);
        assert!(s.ic_patched.load(Ordering::Relaxed) > 0);
        assert!(s.unlinks.load(Ordering::Relaxed) > 0);
        assert!(cache.host.doorbells.load(Ordering::Relaxed) > 0);
    });
    assert_eq!(
        bad.load(Ordering::Relaxed),
        0,
        "inexact state at a doorbell"
    );
}

/// A thread in a hot self-linked loop must ack every flush (the flusher
/// waits for it) and keep counting while arenas are reused. A doorbell
/// then ends the loop from outside, the way Wine suspends a thread.
#[test]
fn hot_loop_acks_every_flush() {
    // l: add rax, 1; dec rcx; jnz l
    let code = [0x48, 0x83, 0xc0, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xf7];
    let end = BASE + code.len() as u64;
    let cfg = Config {
        arena_size: 64 << 10,
        arenas: 2,
        l2_log2: 8,
        max_threads: 4,
        opts: armor_core::Options {
            in_region_loops: true,
            indirect_ic: true,
            ..armor_core::Options::default()
        },
        smc: false,
        ..Config::default()
    };
    let mut host = MacHost::new();
    let done = std::sync::Arc::new(AtomicBool::new(false));
    let d = done.clone();
    // Stopping: rax counts iterations, so rax + rcx stays n; set rcx to 1.
    host.on_doorbell = Some(Box::new(move |st: &mut CpuState| {
        if d.load(Ordering::Acquire) && st.gpr[1] > 1 {
            st.gpr[1] = 1;
        }
    }));
    let cache = Cache::new(host, cfg).unwrap();
    let fetch = slice_fetch(BASE, &code);
    let n: u64 = 1 << 50;
    std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            let mut t = cache.attach().unwrap();
            t.state.gpr[1] = n;
            t.state.rip = BASE;
            t.state.fuel = u64::MAX / 2;
            let r = cache.run(&mut t, &fetch, Some(end));
            let out = (r, t.state.gpr[0], t.state.gpr[1], t.state.rip);
            cache.detach(t);
            out
        });
        for _ in 0..40 {
            cache.flush(None);
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        done.store(true, Ordering::Release);
        while !h.is_finished() {
            cache.signal_all(armor_runtime::rt::DOORBELL);
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        let (r, rax, rcx, rip) = h.join().unwrap();
        assert_eq!((r, rcx, rip), (Stop::Done, 0, end));
        assert!(rax > 1000, "the loop barely ran: {rax}");
    });
    eprintln!("hot loop: {:?}", cache.stats);
    let s = &cache.stats;
    assert!(s.flushes.load(Ordering::Relaxed) >= 40);
    assert!(
        s.loops_compiled.load(Ordering::Relaxed) >= 20,
        "the loop did not compile in-region"
    );
    assert!(
        s.links.load(Ordering::Relaxed) >= 20,
        "the loop rarely relinked"
    );
}
