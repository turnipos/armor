//! End-to-end execution tests for:
//! 1. Protected RWX cross-region dead-flag elision + live SMC invalidation when
//!    the target's entry flag demand changes (`xor eax, eax` -> `sbb eax, eax`).
//! 2. Warm `known_rx` superblocks and per-span `mark_single` isolation.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use armor_core::Options;
use armor_exec::fault;
use armor_exec::host::MacHost;
use armor_runtime::{Cache, Config, Stop};
use std::sync::atomic::Ordering::Relaxed;

const PS: usize = 16 << 10;
const RAX: usize = 0;
const RCX: usize = 1;
const RSP: usize = 4;
const RDI: usize = 7;

struct Mem {
    base: u64,
    len: usize,
}

impl Mem {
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
        // SAFETY: inside our private RW mapping.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.base + off) as *mut u8,
                bytes.len(),
            );
        }
    }

    fn put64(&self, off: u64, v: u64) {
        self.put(off, &v.to_le_bytes());
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: mapping created by `Mem::new`.
        unsafe { libc::munmap(self.base as *mut _, self.len) };
    }
}

/// End-to-end SMC correctness test for cross-region dead-flag elision on
/// Protected RWX pages:
/// - Page 0 (`CALLER`): `add eax, ecx; jmp TARGET` (overflows when eax=0xffff_ffff, ecx=1 -> CF=1).
/// - Page 1 (`TARGET`): initially `xor eax, eax; ret` (`entry_flags_live == 0`, so `CALLER`
///   elides all status flags across the `jmp`!).
/// - Page 2 (`PATCHER`): guest store rewrites `TARGET` bytes to `sbb eax, eax; ret` (reads `CF`!).
/// - Running `CALLER` after the guest SMC patch MUST observe `EAX == 0xffff_ffff` (CF=1)
///   and `EAX == 0` (CF=0), proving `CALLER` was immediately unlinked and recompiled!
#[test]
fn protected_rwx_dead_flag_elision_survives_live_smc_patch() {
    let m = Mem::new(3 * PS);
    let stack = Mem::new(4 * PS);
    let p_caller = m.base;
    let p_target = m.base + PS as u64;
    let p_patcher = m.base + 2 * PS as u64;
    const STOP: u64 = 0x7_0000;

    // CALLER: `add eax, ecx; call p_target; ret` (`CallDirect` always stays cross-region
    // and queries `target_flags_cb(p_target)` without superblock inlining).
    let rel = (p_target as i64 - (p_caller as i64 + 7)) as i32;
    let mut caller = vec![0x01, 0xc8, 0xe8]; // add eax, ecx; call rel32
    caller.extend_from_slice(&rel.to_le_bytes());
    caller.push(0xc3); // ret
    m.put(0, &caller);

    // TARGET initially: `xor eax, eax; ret` (entry_flags_live == 0)
    m.put(PS as u64, &[0x31, 0xc0, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90]);

    // PATCHER: rewrites TARGET to `pushfq; pop rdx; sbb eax, eax; ret` (reads ALL flags!)
    let mut patcher = vec![0x48, 0xb8]; // mov rax, imm64
    patcher.extend_from_slice(&[0x9c, 0x5a, 0x19, 0xc0, 0xc3, 0x90, 0x90, 0x90]);
    patcher.extend_from_slice(&[0x48, 0x89, 0x07, 0xc3]); // mov [rdi], rax; ret
    m.put(2 * PS as u64, &patcher);

    let cfg = Config {
        arena_size: 1 << 20,
        arenas: 2,
        l2_log2: 10,
        max_threads: 2,
        opts: Options {
            fuel_poll: false,
            in_region_loops: false,
            ..Options::default()
        },
        smc: true,
        live_fpsr: true,
        check_fuel: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::new(), cfg).unwrap();
    fault::install().unwrap();
    let (jit_lo, jit_hi) = cache.code_range();
    let _f = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: m.base,
        mem_hi: m.base + m.len as u64,
        smc: &cache,
    });
    let mut t = cache.attach().unwrap();
    let fetch = |pc: u64, dst: &mut [u8]| -> usize {
        if pc < m.base || pc >= m.base + m.len as u64 {
            return 0;
        }
        let avail = (m.base + m.len as u64 - pc) as usize;
        let n = avail.min(dst.len());
        // SAFETY: readable slice inside `m`.
        unsafe { core::ptr::copy_nonoverlapping(pc as *const u8, dst.as_mut_ptr(), n) };
        n
    };
    let sp0 = stack.base + (4 * PS) as u64 - 64;

    // 1. Pre-compile `p_target` (`entry_flags_live == 0`) and `p_caller + 7` (`ret`)
    //    so `hot_before` / `hot_after` measure ONLY `p_caller` (`add eax, ecx; call p_target`).
    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_target;
    t.state.gpr[RAX] = 42;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
    assert_eq!(t.state.gpr[RAX], 0);

    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_caller + 7;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);

    let hb0 = cache.stats.hot_bytes.load(Relaxed);
    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_caller;
    t.state.gpr[RAX] = 0xffff_ffff;
    t.state.gpr[RCX] = 1;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
    assert_eq!(t.state.gpr[RAX], 0);
    let hot_before = cache.stats.hot_bytes.load(Relaxed) - hb0;

    // 2. Patch TARGET in-place from guest code (`xor eax, eax` -> `sbb eax, eax`, reading CF!).
    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_patcher;
    t.state.gpr[RDI] = p_target;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
    assert!(
        cache.stats.smc_faults.load(Relaxed) + cache.stats.smc_patches.load(Relaxed) >= 1,
        "patch must go through SMC"
    );

    // 3. Re-compile TARGET first (`sbb eax, eax; ret`, reads CF!), then re-run CALLER
    //    with CF=1 (`0xffff_ffff + 1`) and CF=0 (`1 + 1`): MUST see exact CF!
    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_target;
    t.state.gpr[RAX] = 0;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);

    let hb1 = cache.stats.hot_bytes.load(Relaxed);
    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_caller;
    t.state.gpr[RAX] = 0xffff_ffff;
    t.state.gpr[RCX] = 1;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
    assert_eq!(
        t.state.gpr[RAX], 0xffff_ffff,
        "after SMC patch to `sbb eax, eax`, CF=1 must yield 0xffff_ffff (stale dead-flag elision would give 0!)"
    );
    let hot_after = cache.stats.hot_bytes.load(Relaxed) - hb1;

    stack.put64((4 * PS - 64) as u64, STOP);
    t.state.rip = p_caller;
    t.state.gpr[RAX] = 1;
    t.state.gpr[RCX] = 1;
    t.state.gpr[RSP] = sp0;
    assert_eq!(cache.run(&mut t, &fetch, Some(STOP)), Stop::Done);
    assert_eq!(t.state.gpr[RAX], 0, "CF=0 must yield 0");

    eprintln!(
        "protected_rwx_dead_flag_elision: caller hot bytes dead={hot_before} B vs ALL-live={hot_after} B (-{} B / -{} insts)",
        hot_after.saturating_sub(hot_before),
        hot_after.saturating_sub(hot_before) / 4,
    );
    assert!(
        hot_before < hot_after,
        "Protected RWX dead-flag elision must shrink hot code ({hot_before} B vs {hot_after} B)"
    );
    cache.detach(t);
}
