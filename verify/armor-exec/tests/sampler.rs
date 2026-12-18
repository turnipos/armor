//! `ARMOR_SAMPLE_RIP=1` background sampler on tight zero-syscall guest loops:
//! verifies that a guest thread spinning purely in JIT code (never calling
//! syscalls, native code, or `sampler::at_stop`) produces non-zero samples
//! attributed to the exact looping guest RIP, both with in-region loops on
//! (`LOOP_CHUNK` yields to `poll_entry`) and off (linked back-edges).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_exec::host::MacHost;
use armor_runtime::sampler::{self, Region};
use armor_runtime::{Cache, Config, Stop};
use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::time::{Duration, Instant};

const PS: usize = 16 << 10;
const STOP: u64 = 0x7_0000;

struct Mem {
    base: u64,
    len: usize,
}

impl Mem {
    fn new(len: usize) -> Mem {
        // SAFETY: fresh private anonymous RW mapping.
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
        // SAFETY: inside the mapping.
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
        // SAFETY: mapping from `new`; no thread touches it after drop.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

fn run_tight_loop_case(in_region_loops: bool, loop_off: u64) {
    assert!(sampler::enable(), "CNTVCT_EL0 must be readable on arm64");
    let m = Mem::new(2 * PS);
    let loop_rip = m.base + loop_off;
    // loop: mov eax, [rdi]; test eax, eax; jz loop; ret  (zero syscalls!)
    m.put(loop_off, &[0x8b, 0x07, 0x85, 0xc0, 0x74, 0xfa, 0xc3]);

    let stack_top = m.base + (2 * PS) as u64 - 0x100;
    // Push STOP return address onto guest stack.
    // SAFETY: `stack_top` lies inside the RW mapping.
    unsafe { (stack_top as *mut u64).write(STOP) };

    let flag = AtomicU32::new(0);
    let flag_addr = &flag as *const AtomicU32 as u64;

    let cfg = Config {
        arena_size: 4 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 4,
        opts: armor_core::Options {
            in_region_loops,
            fuel_poll: false,
            ..armor_core::Options::default()
        },
        smc: false,
        check_fuel: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::new(), cfg).unwrap();
    let fetch = |pc: u64, buf: &mut [u8]| -> usize {
        let (lo, hi) = (m.base, m.base + PS as u64);
        if pc < lo || pc >= hi {
            return 0;
        }
        let n = (hi - pc).min(buf.len() as u64) as usize;
        // SAFETY: `[pc, pc + n)` lies inside the mapping.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
        n
    };

    let done = AtomicBool::new(false);
    let total_before = sampler::total_samples();

    std::thread::scope(|sc| {
        let guest = sc.spawn(|| {
            let mut t = cache.attach().unwrap();
            t.state.rip = loop_rip;
            t.state.gpr[4] = stack_top; // rsp
            t.state.gpr[7] = flag_addr; // rdi
            let stop = cache.run(&mut t, &fetch, Some(STOP));
            assert_eq!(stop, Stop::Done);
            cache.detach(t);
            done.store(true, Release);
        });

        // Background sampler loop: never calls `sampler::at_stop`, only `tick_in_sim`.
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut saw_in_sim = 0usize;
        while Instant::now() < deadline {
            saw_in_sim += sampler::tick_in_sim(&cache);
            let hits = sampler::top_rips(32)
                .into_iter()
                .find(|&(r, _)| r == loop_rip)
                .map_or(0, |(_, c)| c);
            if hits >= 10 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        flag.store(1, Release);
        guest.join().unwrap();
        assert!(done.load(Acquire));
        assert!(
            saw_in_sim > 0,
            "expected spinning guest thread in simulation"
        );
    });

    let total_after = sampler::total_samples();
    assert!(
        total_after >= total_before + 10,
        "expected >=10 samples on tight zero-syscall loop (in_region_loops={in_region_loops}), got {}",
        total_after - total_before
    );
    let top = sampler::top_rips(32);
    let loop_hits = top
        .iter()
        .find(|&&(r, _)| r == loop_rip)
        .map_or(0, |&(_, c)| c);
    assert!(
        loop_hits >= 10,
        "expected exact looping RIP {loop_rip:#x} in top_rips (got {top:#x?})"
    );

    let sum = sampler::summary(
        |a| {
            (m.base..m.base + PS as u64).contains(&a).then_some(Region {
                start: m.base,
                end: m.base + PS as u64,
                alloc: m.base,
            })
        },
        |alloc| (alloc == m.base).then(|| String::from("spin.exe")),
    );
    assert!(
        sum.modules
            .iter()
            .any(|(name, n)| name == "spin.exe" && *n >= 10),
        "expected spin.exe in summary: {sum:?}"
    );
    let line = sampler::rip_line(
        &[(loop_rip, loop_hits)],
        loop_hits,
        Some((1, "spin.exe")),
        |a| {
            (m.base..m.base + PS as u64).contains(&a).then_some(Region {
                start: m.base,
                end: m.base + PS as u64,
                alloc: m.base,
            })
        },
        |alloc| (alloc == m.base).then(|| String::from("spin.exe")),
    );
    assert!(
        line.contains(&format!("spin.exe+{loop_off:#x}({loop_rip:#x})=100.0%")),
        "unexpected rip_line: {line}"
    );
}

#[test]
fn background_sampler_catches_tight_zero_syscall_guest_loops() {
    run_tight_loop_case(true, 0x100);
    run_tight_loop_case(false, 0x200);
}
