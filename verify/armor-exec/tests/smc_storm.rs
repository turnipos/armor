//! Regression tests for SMC recompile storms on dense code+data pages,
//! exact-target flag dependencies, lazy RX <-> RWX transitions, leaky-bucket
//! Checked promotion with CRC-32C demotion guard, and per-page RO hints.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::Options;
use armor_core::policy::{AddrRange, Policy};
use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::hints::ModuleHints;
use armor_runtime::{Cache, Config, Stop, Thread};
use std::sync::atomic::Ordering::Relaxed;

const PS: usize = 16 << 10;
const DRIVER: u64 = 0x40_0000;
const STOP: u64 = 0x7_0000;

struct Mapping {
    base: u64,
    len: usize,
}

impl Mapping {
    fn new(len: usize) -> Self {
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
        Self {
            base: p as u64,
            len,
        }
    }

    fn put(&self, off: u64, bytes: &[u8]) {
        assert!(off as usize + bytes.len() <= self.len);
        // SAFETY: caller ensures mapping is writable and in-bounds.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.base + off) as *mut u8,
                bytes.len(),
            );
        }
    }

    fn protect(&self, off: u64, len: usize, prot: libc::c_int) {
        // SAFETY: range lies inside our mapping.
        let rc = unsafe { libc::mprotect((self.base + off) as *mut libc::c_void, len, prot) };
        assert_eq!(rc, 0);
    }

    fn read_u32(&self, off: u64) -> u32 {
        // SAFETY: mapping stays readable.
        unsafe { ((self.base + off) as *const u32).read_unaligned() }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: our mapping.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

struct Stack(Vec<u64>);
impl Stack {
    fn new() -> Self {
        Self(vec![0; 2048])
    }
    fn top(&mut self) -> u64 {
        let i = self.0.len() - 16;
        self.0[i] = STOP;
        &self.0[i] as *const u64 as u64
    }
}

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

fn arm(cache: &Cache<MacHost>, lo: u64, hi: u64) -> fault::Armed {
    fault::install().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: lo,
        mem_hi: hi,
        smc: cache,
    })
}

fn make_cache(patch_smc: bool, policy: Policy) -> Cache<MacHost> {
    Cache::new(
        MacHost::new(),
        Config {
            arena_size: 4 << 20,
            arenas: 2,
            l2_log2: 12,
            max_threads: 4,
            opts: Options {
                policy,
                inline_ras: true,
                indirect_ic: true,
                inline_l1_indirect: true,
                ..Options::default()
            },
            smc: true,
            patch_smc,
            ..Config::default()
        },
    )
    .unwrap()
}

/// Pillar 1 + Pillar 2:
/// One RWX page holds 64 compiled functions + a co-located data counter at
/// `+0x3F00`; another RX page holds 128 callers targeting those 64 functions
/// via `CallDirect`. Writing the co-located counter 32 times (both plain `mov`
/// and register-offset `[rdi + rsi*4]`) must stay on `on_patch_fault` with
/// 0 `smc_faults`, 0 unlinks, and 0 recompiles of either functions or callers.
#[test]
fn colocated_data_writes_and_rwx_callers_cause_zero_recompiles() {
    let rwx_page = Mapping::new(PS);
    let rx_page = Mapping::new(PS);
    // 64 functions on rwx_page: `xor eax, eax; add eax, (i+1); ret` (`entry_flags_live == 0`).
    for i in 0..64u64 {
        let mut fn_code = [0x31u8, 0xc0, 0x83, 0xc0, (i + 1) as u8, 0xc3];
        if i == 0 {
            fn_code[4] = 1;
        }
        rwx_page.put(i * 16, &fn_code);
    }
    // 128 callers on rx_page: `sub rcx, 1; call rwx_fn[i % 64]; ret`.
    for i in 0..128u64 {
        let caller_pc = rx_page.base + i * 16;
        let target_pc = rwx_page.base + (i % 64) * 16;
        let rel = (target_pc as i64 - (caller_pc as i64 + 9)) as i32;
        let mut c = [0u8; 10];
        c[0..4].copy_from_slice(&[0x48, 0x83, 0xe9, 0x01]);
        c[4] = 0xe8;
        c[5..9].copy_from_slice(&rel.to_le_bytes());
        c[9] = 0xc3;
        rx_page.put(i * 16, &c);
    }
    rx_page.protect(0, PS, libc::PROT_READ | libc::PROT_EXEC);

    // Driver 1: `mov [rdi], eax; ret`
    let drv_plain = [0x89u8, 0x07, 0xc3];
    // Driver 2: `mov [rdi + rsi*4], eax; ret` (exercises reg-offset `str` in `patch::decode`)
    let drv_regoff = [0x89u8, 0x04, 0xb7, 0xc3];

    let cache = make_cache(true, Policy::Proven);
    let _armed = arm(&cache, rwx_page.base, rwx_page.base + PS as u64);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let fetch = |pc: u64, buf: &mut [u8]| -> usize {
        if (DRIVER..DRIVER + drv_plain.len() as u64).contains(&pc) {
            let o = (pc - DRIVER) as usize;
            let n = (drv_plain.len() - o).min(buf.len());
            buf[..n].copy_from_slice(&drv_plain[o..o + n]);
            return n;
        }
        if (DRIVER + 0x100..DRIVER + 0x100 + drv_regoff.len() as u64).contains(&pc) {
            let o = (pc - (DRIVER + 0x100)) as usize;
            let n = (drv_regoff.len() - o).min(buf.len());
            buf[..n].copy_from_slice(&drv_regoff[o..o + n]);
            return n;
        }
        for m in [&rwx_page, &rx_page] {
            if pc >= m.base && pc < m.base + m.len as u64 {
                let n = (m.base + m.len as u64 - pc).min(buf.len() as u64) as usize;
                // SAFETY: inside readable mapping.
                unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
                return n;
            }
        }
        0
    };

    // Warm all 64 RWX functions + 128 RX callers + both drivers.
    for i in 0..64u64 {
        call(&cache, &mut t, &fetch, &mut stack, rwx_page.base + i * 16);
        assert_eq!(t.state.gpr[0] as u32, (i + 1) as u32);
    }
    for i in 0..128u64 {
        t.state.gpr[1] = 10;
        call(&cache, &mut t, &fetch, &mut stack, rx_page.base + i * 16);
        assert_eq!(t.state.gpr[0] as u32, ((i % 64) + 1) as u32);
    }
    // Warm both drivers on an unrelated stack slot first so driver compiles aren't counted.
    let mut scratch = 0u64;
    t.state.gpr[7] = &mut scratch as *mut u64 as u64;
    t.state.gpr[6] = 0;
    t.state.gpr[0] = 1;
    call(&cache, &mut t, &fetch, &mut stack, DRIVER);
    call(&cache, &mut t, &fetch, &mut stack, DRIVER + 0x100);

    let compiles_before = cache.stats.compiles.load(Relaxed);
    let unlinks_before = cache.stats.unlinks.load(Relaxed);
    let faults_before = cache.stats.smc_faults.load(Relaxed);

    // 32 co-located data writes alternating plain & reg-offset stores at +0x3F00.
    // Sleep 2 ms between bursts only if needed; here 16 plain + 16 regoff stay under burst.
    for step in 1..=32u32 {
        t.state.gpr[0] = step as u64;
        if step % 2 == 1 {
            t.state.gpr[7] = rwx_page.base + 0x3f00;
            call(&cache, &mut t, &fetch, &mut stack, DRIVER);
        } else {
            t.state.gpr[7] = rwx_page.base + 0x3ef0;
            t.state.gpr[6] = 4; // +16 -> +0x3f00
            call(&cache, &mut t, &fetch, &mut stack, DRIVER + 0x100);
        }
        assert_eq!(rwx_page.read_u32(0x3f00), step);
        // Re-call a sample caller to confirm zero recompiles.
        call(
            &cache,
            &mut t,
            &fetch,
            &mut stack,
            rx_page.base + (step as u64 % 128) * 16,
        );
        // Space ticks past FRESH_WRITE_WINDOW_NS (10 ms) every 8 writes to mimic periodic ticks.
        if step % 8 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(12));
        }
    }

    assert_eq!(
        cache.stats.smc_faults.load(Relaxed) - faults_before,
        0,
        "co-located data stores must stay on patch path"
    );
    assert_eq!(
        cache.stats.smc_patches.load(Relaxed),
        32,
        "all 32 plain + reg-offset stores must run via on_patch_fault"
    );
    assert_eq!(
        cache.stats.unlinks.load(Relaxed) - unlinks_before,
        0,
        "non-code data writes must unlink 0 regions"
    );
    assert_eq!(
        cache.stats.compiles.load(Relaxed) - compiles_before,
        0,
        "0 recompiles across all 64 RWX functions and 128 RX callers"
    );

    cache.detach(t);
    cache.release_pages(rwx_page.base, rwx_page.base + PS as u64);
    cache.release_pages(rx_page.base, rx_page.base + PS as u64);
}

/// Pillar 1 (exact-target flag_deps) + Pillar 3 (`upgrade_ro_to_rwx` / `downgrade_rwx_to_rx`):
/// 1. 32 cycles of `RX -> RWX -> RX` scan (0 writes) invalidate 0 regions and
///    trigger 0 recompiles.
/// 2. Patching 1 function out of 64 during `RX -> RWX -> RX` invalidates ONLY
///    that function + its exact callers (0 sibling functions, 0 sibling callers).
#[test]
fn lazy_rx_rwx_scan_zero_recompiles_and_exact_target_flag_deps() {
    let code_page = Mapping::new(PS);
    let caller_page = Mapping::new(PS);
    // 64 immutable RX functions: `xor eax, eax; add eax, (i+1); ret` (`entry_flags_live == 0`).
    for i in 0..64u64 {
        code_page.put(i * 16, &[0x31, 0xc0, 0x83, 0xc0, (i + 1) as u8, 0xc3]);
    }
    // 64 callers on caller_page: caller i does `sub rcx, 1; call fn[i]; ret`.
    for i in 0..64u64 {
        let cpc = caller_page.base + i * 16;
        let tpc = code_page.base + i * 16;
        let rel = (tpc as i64 - (cpc as i64 + 9)) as i32;
        let mut c = [0u8; 10];
        c[0..4].copy_from_slice(&[0x48, 0x83, 0xe9, 0x01]);
        c[4] = 0xe8;
        c[5..9].copy_from_slice(&rel.to_le_bytes());
        c[9] = 0xc3;
        caller_page.put(i * 16, &c);
    }
    code_page.protect(0, PS, libc::PROT_READ | libc::PROT_EXEC);
    caller_page.protect(0, PS, libc::PROT_READ | libc::PROT_EXEC);

    let cache = make_cache(true, Policy::Proven);
    let _armed = arm(&cache, code_page.base, code_page.base + PS as u64);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let fetch = |pc: u64, buf: &mut [u8]| -> usize {
        for m in [&code_page, &caller_page] {
            if pc >= m.base && pc < m.base + m.len as u64 {
                let n = (m.base + m.len as u64 - pc).min(buf.len() as u64) as usize;
                // SAFETY: inside readable mapping.
                unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
                return n;
            }
        }
        0
    };

    // Warm all 64 immutable functions first, then all 64 callers (so callers
    // record exact-target `flag_deps_by_target[fn_i]`).
    for i in 0..64u64 {
        call(&cache, &mut t, &fetch, &mut stack, code_page.base + i * 16);
    }
    for i in 0..64u64 {
        t.state.gpr[1] = 0;
        call(
            &cache,
            &mut t,
            &fetch,
            &mut stack,
            caller_page.base + i * 16,
        );
        assert_eq!(t.state.gpr[0] as u32, (i + 1) as u32);
    }

    let compiles0 = cache.stats.compiles.load(Relaxed);
    let unlinks0 = cache.stats.unlinks.load(Relaxed);

    // 32 cycles of RX -> RWX -> RX without writing: 0 host mprotects on live page, 0 unlinks!
    for _ in 0..32 {
        let mut host_ops = 0usize;
        assert!(
            cache.upgrade_ro_to_rwx(code_page.base, code_page.base + PS as u64, |runs| {
                host_ops += runs.len();
                true
            })
        );
        assert_eq!(host_ops, 0, "live RX page stays RO on host during lazy RWX");
        assert!(
            cache.downgrade_rwx_to_rx(code_page.base, code_page.base + PS as u64, |runs| {
                host_ops += runs.len();
                true
            })
        );
        assert_eq!(
            host_ops, 0,
            "untouched SMC-held page needs 0 host mprotects on RWX->RX"
        );
        call(&cache, &mut t, &fetch, &mut stack, caller_page.base);
    }
    assert_eq!(cache.stats.unlinks.load(Relaxed), unlinks0);
    assert_eq!(cache.stats.compiles.load(Relaxed), compiles0);

    // Now patch ONLY function #0 via `patch_bytes` (to `mov eax, 10; adc eax, 0; ret`,
    // which READS CF from caller #0's `sub rcx, 1`!): must unlink ONLY fn #0 + caller #0,
    // leaving fn #1..#63 and caller #1..#63 untouched!
    assert!(cache.upgrade_ro_to_rwx(code_page.base, code_page.base + PS as u64, |_| true));
    let patched = [0xb8u8, 10, 0, 0, 0, 0x83, 0xd0, 0x00, 0xc3];
    assert!(cache.patch_bytes(code_page.base, &patched));
    assert!(cache.downgrade_rwx_to_rx(code_page.base, code_page.base + PS as u64, |_| true));

    assert!(cache.lookup(code_page.base).is_none(), "fn #0 unlinked");
    assert!(
        cache.lookup(caller_page.base).is_none(),
        "caller #0 unlinked via exact flag_dep"
    );
    for i in 1..64u64 {
        assert!(
            cache.lookup(code_page.base + i * 16).is_some(),
            "sibling fn #{i} must survive"
        );
        assert!(
            cache.lookup(caller_page.base + i * 16).is_some(),
            "sibling caller #{i} must survive"
        );
    }
    // Caller #0 with rcx=0 -> `sub 0, 1` sets CF=1 -> patched fn #0 computes 10 + 1 = 11!
    t.state.gpr[1] = 0;
    call(&cache, &mut t, &fetch, &mut stack, caller_page.base);
    assert_eq!(t.state.gpr[0] as u32, 11);

    cache.detach(t);
    cache.release_pages(code_page.base, code_page.base + PS as u64);
    cache.release_pages(caller_page.base, caller_page.base + PS as u64);
}

/// Pillar 4: Dense page (64 live regions) written periodically by an unpatchable
/// store (`patch_smc = false`) slower than `CHECKED_WINDOW_NS` promotes via the
/// leaky-bucket heat score (`recompiles_heat`) instead of looping forever.
#[test]
fn periodic_slow_unpatchable_writer_promotes_via_heat_bucket() {
    let rwx_page = Mapping::new(PS);
    for i in 0..64u64 {
        rwx_page.put(i * 16, &[0xb8, (i + 1) as u8, 0, 0, 0, 0xc3]);
    }
    // Disable patch_smc so every write takes `on_write_fault`, simulating unpatchable
    // SIMD / cross-word stores occurring >250 ms apart.
    let cache = make_cache(false, Policy::Proven);
    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let fetch = |pc: u64, buf: &mut [u8]| -> usize {
        if pc >= rwx_page.base && pc < rwx_page.base + PS as u64 {
            let n = (rwx_page.base + PS as u64 - pc).min(buf.len() as u64) as usize;
            // SAFETY: inside readable mapping.
            unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
            return n;
        }
        0
    };

    for round in 0..6u32 {
        for i in 0..64u64 {
            call(&cache, &mut t, &fetch, &mut stack, rwx_page.base + i * 16);
        }
        if cache.stats.checked_pages.load(Relaxed) >= 1 {
            break;
        }
        // Wait 260 ms (> CHECKED_WINDOW_NS = 250 ms!) so the old tumbling
        // window would ALWAYS reset to 1 and NEVER promote.
        if round > 0 {
            std::thread::sleep(std::time::Duration::from_millis(260));
        }
        assert!(cache.on_write_fault(rwx_page.base + 0x3f00));
    }

    assert_eq!(
        cache.stats.checked_pages.load(Relaxed),
        1,
        "dense page must promote via leaky-bucket heat despite >250 ms intervals"
    );
    assert!(
        cache.stats.smc_faults.load(Relaxed) <= 5,
        "expected promotion within 4-5 faults, got {}",
        cache.stats.smc_faults.load(Relaxed)
    );
    cache.detach(t);
    cache.release_pages(rwx_page.base, rwx_page.base + PS as u64);
}

/// Pillar 5: `invalidate_readonly_hints` on an unrelated RO mapping B unlinks
/// 0 blocks that proved `PROOF_READONLY_PAGE` against RO mapping A, while
/// making mapping A writable unlinks the exact dependent blocks.
#[test]
fn per_page_ro_deps_ignore_unrelated_ro_unmaps() {
    let ro_a = Mapping::new(PS);
    let ro_b = Mapping::new(PS);
    ro_a.put(0, &0x1234_5678u32.to_le_bytes());
    ro_b.put(0, &0xdead_beefu32.to_le_bytes());
    ro_a.protect(0, PS, libc::PROT_READ);
    ro_b.protect(0, PS, libc::PROT_READ);

    let code_page = Mapping::new(PS);
    // 16 blocks reading a constant from `ro_a.base`:
    // `mov rax, ro_a.base; mov eax, [rax]; add eax, i; ret`
    for i in 0..16u64 {
        let mut b = Vec::new();
        b.extend_from_slice(&[0x48, 0xb8]);
        b.extend_from_slice(&ro_a.base.to_le_bytes());
        b.extend_from_slice(&[0x8b, 0x00, 0x83, 0xc0, i as u8, 0xc3]);
        code_page.put(i * 32, &b);
    }
    code_page.protect(0, PS, libc::PROT_READ | libc::PROT_EXEC);

    let cache = make_cache(true, Policy::Proven);
    cache.add_pe_hints(ModuleHints {
        base: ro_a.base,
        end: ro_a.base + PS as u64,
        readonly_ranges: vec![AddrRange::new(ro_a.base, ro_a.base + PS as u64)],
        ..ModuleHints::default()
    });
    cache.add_pe_hints(ModuleHints {
        base: ro_b.base,
        end: ro_b.base + PS as u64,
        readonly_ranges: vec![AddrRange::new(ro_b.base, ro_b.base + PS as u64)],
        ..ModuleHints::default()
    });

    let mut t = cache.attach().unwrap();
    let mut stack = Stack::new();
    let fetch = |pc: u64, buf: &mut [u8]| -> usize {
        if pc >= code_page.base && pc < code_page.base + PS as u64 {
            let n = (code_page.base + PS as u64 - pc).min(buf.len() as u64) as usize;
            // SAFETY: inside readable mapping.
            unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, buf.as_mut_ptr(), n) };
            return n;
        }
        0
    };

    for i in 0..16u64 {
        call(&cache, &mut t, &fetch, &mut stack, code_page.base + i * 32);
        assert_eq!(t.state.gpr[0] as u32, 0x1234_5678 + i as u32);
    }

    // Invalidating unrelated `ro_b` must unlink 0 of the 16 `ro_a` blocks!
    let unlinked_b = cache.invalidate_readonly_hints(ro_b.base, ro_b.base + PS as u64);
    assert_eq!(unlinked_b, 0, "unrelated RO page must unlink 0 blocks");
    for i in 0..16u64 {
        assert!(cache.lookup(code_page.base + i * 32).is_some());
    }

    // Invalidating `ro_a` itself MUST unlink all 16 dependent blocks!
    let unlinked_a = cache.invalidate_readonly_hints(ro_a.base, ro_a.base + PS as u64);
    assert_eq!(unlinked_a, 16, "matching RO page must unlink all 16 blocks");
    for i in 0..16u64 {
        assert!(cache.lookup(code_page.base + i * 32).is_none());
    }

    cache.detach(t);
    cache.release_pages(code_page.base, code_page.base + PS as u64);
}
