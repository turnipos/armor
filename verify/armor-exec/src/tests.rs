use super::*;
use armor_oracle::{CODE_BASE, MEM_BASE};
use std::sync::{Mutex, MutexGuard};

#[path = "avx_tests.rs"]
mod avx_tests;
#[path = "crypto_tests.rs"]
mod crypto_tests;
#[path = "i386_tests.rs"]
mod i386_tests;
#[path = "isa_gap_tests.rs"]
mod isa_gap_tests;
#[path = "linux_x64_tests.rs"]
mod linux_x64_tests;
#[path = "pdata_tests.rs"]
mod pdata_tests;
#[cfg(feature = "unicorn")]
#[path = "pdata_uc_tests.rs"]
mod pdata_uc_tests;
#[path = "sha_tests.rs"]
mod sha_tests;
#[path = "tb_bench.rs"]
mod tb_bench;
#[path = "xsave_tests.rs"]
mod xsave_tests;

/// Guest memory sits at fixed addresses: one executor per process at a time.
fn lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn armor() -> (MutexGuard<'static, ()>, Armor) {
    (lock(), Armor::new().unwrap())
}

fn armor_with(opts: Options) -> (MutexGuard<'static, ()>, Armor) {
    (lock(), Armor::with_options(opts).unwrap())
}

/// Run a case and return the raw runtime `Stop` and guest `State` (so tests
/// can distinguish `Reason::Divide` vs `Reason::Overflow`, `#GP` vs `#PF`,
/// and `Reason::SimdFp` directly).
fn run_stop(f: &mut Armor, c: &Case) -> (Stop, State) {
    let mem = ensure(&mut f.mem, c.mem_base, c.mem.len()).unwrap();
    mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
    let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
    let code = ensure(&mut f.code, c.code_base, c.code.len().max(1)).unwrap();
    code.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
    let t = f.thread.as_mut().unwrap();
    let st: &mut CpuState = &mut t.state;
    st.gpr = c.gpr;
    st.rip = c.code_base;
    st.fuel = FUEL;
    st.mxcsr = c.mxcsr;
    st.xmm = c.xmm;
    st.reset_x87();
    st.seg_base = [0, c.mem_base];
    load_flags(st, c.rflags);
    let end = c.code_base + c.code.len() as u64;
    f.cache.invalidate(None, c.code_base, end + 16);
    let (jit_lo, jit_hi) = f.cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: f.cache.glue().trap,
        index: f.cache.index(),
        mem_lo,
        mem_hi,
        smc: &*f.cache,
    });
    let fetch = slice_fetch(c.code_base, &c.code);
    let stop = f.cache.run(t, &fetch, Some(end));
    drop(_armed);
    let st: &CpuState = &t.state;
    let state = State {
        gpr: st.gpr,
        rflags: store_flags(st),
        xmm: st.xmm,
        mxcsr: st.mxcsr,
        mem: f
            .mem
            .as_ref()
            .map_or_else(Vec::new, |m| m.bytes()[..c.mem.len()].to_vec()),
    };
    (stop, state)
}

fn case(code: &[u8]) -> Case {
    let mut gpr = [0u64; 16];
    gpr[4] = MEM_BASE + 0x1800;
    Case {
        code: code.to_vec(),
        code_base: CODE_BASE,
        gpr,
        rflags: 2,
        xmm: [0; 16],
        mxcsr: 0x1f80,
        mem_base: MEM_BASE,
        mem: vec![0; 0x2000],
    }
}

const RAX: usize = 0;
const RCX: usize = 1;
const RBX: usize = 3;

#[test]
fn add_sets_result_and_flags() {
    let (_g, mut f) = armor();
    let mut c = case(&[0x48, 0x01, 0xd8]); // add rax, rbx
    c.gpr[RAX] = u64::MAX;
    c.gpr[RBX] = 1;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RAX], 0);
    // CF, PF, AF, ZF set; SF, OF clear.
    assert_eq!(s.rflags & 0x8d5, 0x55);
}

#[test]
fn loops_link_regions_and_count_down() {
    let (_g, mut f) = armor();
    // mov ecx, 10; l: add eax, 3; dec ecx; jnz l
    let c = case(&[
        0xb9, 0x0a, 0, 0, 0, 0x83, 0xc0, 0x03, 0xff, 0xc9, 0x75, 0xf9,
    ]);
    let s = f.run(&c).unwrap();
    assert_eq!((s.gpr[RAX], s.gpr[RCX]), (30, 0));
}

#[test]
fn indirect_self_jump_times_out() {
    let (_g, mut f) = armor();
    let mut c = case(&[0xff, 0xe0]); // jmp rax
    c.gpr[RAX] = CODE_BASE;
    assert_eq!(f.run(&c).unwrap_err().kind, FaultKind::Timeout);
}

#[test]
fn locked_ops_update_memory_and_flags() {
    let (_g, mut f) = armor();
    // lock add [rbx], rax; lock xadd [rbx], rcx; lock cmpxchg [rbx], rcx (rax = 9 matches)
    let mut c = case(&[
        0xf0, 0x48, 0x01, 0x03, 0xf0, 0x48, 0x0f, 0xc1, 0x0b, 0xf0, 0x48, 0x0f, 0xb1, 0x0b,
    ]);
    c.gpr[RAX] = 4;
    c.gpr[RCX] = 5;
    c.gpr[RBX] = MEM_BASE + 8;
    c.mem[8] = 1;
    // [rbx] = 1 + 4 = 5; xadd: [rbx] = 10, rcx = 5; cmpxchg: rax (4) != 10 → rax = 10.
    let s = f.run(&c).unwrap();
    assert_eq!((s.gpr[RAX], s.gpr[RCX], s.mem[8]), (10, 5, 10));
    assert_eq!(s.rflags & 0x40, 0); // ZF clear: no match
}

#[test]
fn cmpxchg_r32_follows_hardware() {
    let (_g, mut f) = armor();
    // cmpxchg ecx, edx: fail (eax != ecx): eax = zext(ecx), RCX keeps its upper 32 bits.
    let mut c = case(&[0x0f, 0xb1, 0xd1]);
    c.gpr[RAX] = 0xffff_ffff_0000_0005;
    c.gpr[RCX] = 0xffff_ffff_0000_0002;
    c.gpr[2] = 0xaaaa_bbbb_0000_0007;
    let s = f.run(&c).unwrap();
    assert_eq!((s.gpr[RAX], s.gpr[RCX]), (2, 0xffff_ffff_0000_0002));
    assert_eq!(s.rflags & 0x8d5, 0x4); // 5 - 2 = 3: PF only
    // Success (eax == ecx): ecx = zext(edx), RAX keeps its upper 32 bits.
    c.gpr[RAX] = 0xffff_ffff_0000_0002;
    let s = f.run(&c).unwrap();
    assert_eq!((s.gpr[RAX], s.gpr[RCX]), (0xffff_ffff_0000_0002, 7));
    assert_eq!(s.rflags & 0x40, 0x40);
    // Self-destination cmpxchg eax, edx: always matches, RAX = zext(edx).
    let mut c_self = case(&[0x0f, 0xb1, 0xd0]);
    c_self.gpr[RAX] = 0xffff_ffff_0000_0002;
    c_self.gpr[2] = 0xaaaa_bbbb_0000_0007;
    let s = f.run(&c_self).unwrap();
    assert_eq!(s.gpr[RAX], 7);
    assert_eq!(s.rflags & 0x40, 0x40);
}

#[test]
fn endless_loop_times_out() {
    let (_g, mut f) = armor();
    let r = f.run(&case(&[0xeb, 0xfe])).unwrap_err();
    assert_eq!(r.kind, FaultKind::Timeout);
}

#[test]
fn unaligned_crossing_accesses_are_emulated() {
    let (_g, mut f) = armor();
    // mov [rbx+13], rax; mov rcx, [rbx+13]; xchg [rbx+29], rcx
    let mut c = case(&[
        0x48, 0x89, 0x43, 0x0d, 0x48, 0x8b, 0x4b, 0x0d, 0x48, 0x87, 0x4b, 0x1d,
    ]);
    c.gpr[RAX] = 0x1122_3344_5566_7788;
    c.gpr[RBX] = MEM_BASE;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RCX], 0);
    assert_eq!(&s.mem[13..21], &0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(&s.mem[29..37], &0x1122_3344_5566_7788u64.to_le_bytes());
}

#[test]
fn marked_unaligned_instructions_retranslate_without_faulting() {
    use core::sync::atomic::Ordering::Relaxed;
    let (_g, mut f) = armor();
    // mov [rbx+13], rax; mov rcx, [rbx+13]
    let mut c = case(&[0x48, 0x89, 0x43, 0x0d, 0x48, 0x8b, 0x4b, 0x0d]);
    c.gpr[RAX] = 0x1122_3344_5566_7788;
    c.gpr[RBX] = MEM_BASE;
    let n0 = fault::EMULATED.load(Relaxed);
    assert_eq!(f.run(&c).unwrap().gpr[RCX], c.gpr[RAX]);
    let n1 = fault::EMULATED.load(Relaxed);
    assert_eq!(n1 - n0, 2);
    f.cache().mark_unaligned(CODE_BASE);
    f.cache().mark_unaligned(CODE_BASE + 4);
    f.cache().mark_unaligned(CODE_BASE + 4);
    assert_eq!(f.run(&c).unwrap().gpr[RCX], c.gpr[RAX]);
    assert_eq!(fault::EMULATED.load(Relaxed), n1);
    assert_eq!(f.cache().stats.unaligned.load(Relaxed), 2);
}

/// LSE2 hosts compile marked sites `TsoChecked`: `stlur`/`ldapur` while the
/// access stays inside a 16-byte granule, `dmb; stur` / `ldur; dmb` when it
/// crosses. Every offset and size must give the right value and never fault
/// (a wrong crossing test would fault here and be emulated).
#[test]
fn marked_sites_take_no_fault_at_any_offset() {
    use core::sync::atomic::Ordering::Relaxed;
    // mov [rbx], {ax,eax,rax}; mov {cx,ecx,rcx}, [rbx]
    for (bytes, code) in [
        (2usize, &[0x66, 0x89, 0x03, 0x66, 0x8b, 0x0b][..]),
        (4, &[0x89, 0x03, 0x8b, 0x0b][..]),
        (8, &[0x48, 0x89, 0x03, 0x48, 0x8b, 0x0b][..]),
    ] {
        let (_g, mut f) = armor();
        f.cache().mark_unaligned(CODE_BASE);
        f.cache().mark_unaligned(CODE_BASE + code.len() as u64 / 2);
        let n0 = fault::EMULATED.load(Relaxed);
        for off in 0..48u64 {
            let mut c = case(code);
            c.gpr[RAX] = 0x8877_6655_4433_2211 ^ off.wrapping_mul(0x0101_0101_0101_0101);
            c.gpr[RBX] = MEM_BASE + 0x40 + off;
            let s = f.run(&c).unwrap();
            let mask = if bytes == 8 {
                u64::MAX
            } else {
                (1 << (8 * bytes)) - 1
            };
            assert_eq!(s.gpr[RCX] & mask, c.gpr[RAX] & mask, "{bytes} B at +{off}");
            let at = 0x40 + off as usize;
            assert_eq!(&s.mem[at..at + bytes], &c.gpr[RAX].to_le_bytes()[..bytes]);
        }
        assert_eq!(
            fault::EMULATED.load(Relaxed),
            n0,
            "{bytes} B: no alignment fault"
        );
    }
}

/// A 16-byte-crossing plain store/load into mapped memory the host doesn't
/// vouch for reruns split instead of faulting: For The King's
/// `UnityPlayer.dll+0x739718` `mov [rcx], rax` (`stlur`) into a native Vulkan
/// buffer Wine doesn't track, on a 39-bit-VA emulator (rcx = buffer + 0x41c).
#[test]
fn unaligned_access_to_untracked_mapping_reruns_split() {
    use core::sync::atomic::Ordering::Relaxed;
    const RDX: usize = 2;
    let (_g, mut f) = armor();
    // SAFETY: a fresh anonymous mapping outside the case memory, unmapped below.
    let buf = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            0x8000,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(buf, libc::MAP_FAILED);
    let buf = buf as u64;
    // mov [rcx], rax; mov rdx, [rcx]
    let mut c = case(&[0x48, 0x89, 0x01, 0x48, 0x8b, 0x11]);
    c.gpr[RAX] = 0x1122_3344_5566_7788;
    c.gpr[RCX] = buf + 0x41c;
    let (n0, r0) = (
        fault::EMULATED.load(Relaxed),
        f.cache().stats.unaligned.load(Relaxed),
    );
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RDX], c.gpr[RAX]);
    // SAFETY: inside the mapping above.
    let stored = unsafe { ((buf + 0x41c) as *const u64).read_unaligned() };
    assert_eq!(stored, c.gpr[RAX]);
    assert_eq!(
        fault::EMULATED.load(Relaxed),
        n0,
        "reran split, not emulated"
    );
    assert_eq!(f.cache().stats.unaligned.load(Relaxed) - r0, 2);
    // Split from now on: no fault, no new marks.
    c.gpr[RAX] = 0x99;
    assert_eq!(f.run(&c).unwrap().gpr[RDX], 0x99);
    assert_eq!(f.cache().stats.unaligned.load(Relaxed) - r0, 2);
    // Unmapped: still the guest's access fault, at the access.
    // SAFETY: the mapping above, no longer used.
    assert_eq!(unsafe { libc::munmap(buf as *mut _, 0x8000) }, 0);
    let mut c = case(&[0x48, 0x89, 0x43, 0x1c]); // mov [rbx+0x1c], rax
    c.gpr[RBX] = buf + 0x400;
    let e = f.run(&c).unwrap_err();
    assert_eq!(
        (e.kind, e.rip, e.addr),
        (FaultKind::Access, Some(CODE_BASE), Some(buf + 0x41c))
    );
}

/// Regression for the 39-bit VA boundary invariant (commit `7ff14ae`, For The
/// King on 39-bit-VA Android): native mappings below `2^39` sit well below
/// Wine's 47-bit/48-bit fallback threshold (`0x7fff_ffff_0000`). Plain
/// 16-byte-crossing loads/stores must rerun split so the hardware enforces
/// real page permissions, while RMWs keep the fault path:
/// - RW untracked 39-bit VA: store + load rerun split and succeed.
/// - RO untracked 39-bit VA: load succeeds via split; store reruns split and
///   takes the real hardware `FaultKind::Access` at exact RIP and address.
/// - Page-straddling store (page 0 RW, page 1 `PROT_NONE`): reruns split and
///   faults cleanly on the unreadable second page.
/// - 16-byte-crossing `lock xadd` RMW on untracked 39-bit VA: never retries
///   split and reports `FaultKind::Access` at exact RIP.
#[test]
fn va_39bit_untracked_mapping_split_and_fault_invariants() {
    use core::sync::atomic::Ordering::Relaxed;
    const RDX: usize = 2;
    const VA_39BIT_LIMIT: u64 = 1u64 << 39;
    const UPPER_NATIVE_VA_MIN: u64 = 0x0000_7fff_ffff_0000;

    struct MappedGuard {
        ptr: *mut libc::c_void,
        len: usize,
    }
    impl Drop for MappedGuard {
        fn drop(&mut self) {
            // SAFETY: owns the anonymous mapping allocated below.
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }

    // SAFETY: sysconf(_SC_PAGESIZE) is a plain query returning positive host page size.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    assert!(page >= 4096 && page.is_power_of_two());
    let map_len = page * 2;
    // Hint in the 39-bit VA range (matches For The King's 0x74_04b6_041c).
    let hint = 0x0000_0074_04b6_0000usize as *mut libc::c_void;
    // SAFETY: fresh anonymous mapping outside guest case memory, released by MappedGuard.
    let raw = unsafe {
        libc::mmap(
            hint,
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(raw, libc::MAP_FAILED);
    let _guard = MappedGuard {
        ptr: raw,
        len: map_len,
    };
    let buf = raw as u64;
    assert!(
        buf + map_len as u64 <= VA_39BIT_LIMIT && buf < UPPER_NATIVE_VA_MIN,
        "expected mapping in 39-bit VA range (< 2^39), got {buf:#x}"
    );

    let (_g, mut f) = armor();
    let target = buf + 0x41c; // 8-byte access crosses 16-byte line at +0x420

    // 1. RW 39-bit VA: plain store + load rerun split without software emulation.
    let n0 = fault::EMULATED.load(Relaxed);
    let mut c = case(&[0x48, 0x89, 0x01, 0x48, 0x8b, 0x11]); // mov [rcx], rax; mov rdx, [rcx]
    c.gpr[RAX] = 0xfeed_face_cafe_beef;
    c.gpr[RCX] = target;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RDX], 0xfeed_face_cafe_beef);
    assert_eq!(
        fault::EMULATED.load(Relaxed),
        n0,
        "reran split, not emulated"
    );

    // 2. RO 39-bit VA: plain load succeeds via split; plain store faults on hardware.
    // SAFETY: `buf` is page-aligned and owned by `_guard`.
    assert_eq!(unsafe { libc::mprotect(raw, map_len, libc::PROT_READ) }, 0);
    // Fresh instruction site for RO load: mov rdx, [rcx]
    let mut c_load = case(&[0x90, 0x48, 0x8b, 0x11]);
    c_load.gpr[RCX] = target;
    let s = f.run(&c_load).unwrap();
    assert_eq!(s.gpr[RDX], 0xfeed_face_cafe_beef);

    // Fresh instruction site for RO store: mov [rcx], rax
    let mut c_store = case(&[0x90, 0x90, 0x48, 0x89, 0x01]);
    c_store.gpr[RAX] = 0x1234_5678_9abc_def0;
    c_store.gpr[RCX] = target;
    let e = f.run(&c_store).unwrap_err();
    assert_eq!(
        (e.kind, e.rip, e.addr),
        (FaultKind::Access, Some(CODE_BASE + 2), Some(target)),
        "split store to RO 39-bit VA must take real hardware write fault"
    );
    // SAFETY: `target` is still readable (`PROT_READ`) and untouched.
    let kept = unsafe { (target as *const u64).read_unaligned() };
    assert_eq!(kept, 0xfeed_face_cafe_beef);

    // 3. Page-straddling store: page 0 RW, page 1 PROT_NONE. First page is mapped
    //    so retry_split triggers, and the split store faults on page 1.
    // SAFETY: both pages are owned by `_guard`.
    unsafe {
        assert_eq!(
            libc::mprotect(raw, page, libc::PROT_READ | libc::PROT_WRITE),
            0
        );
        assert_eq!(
            libc::mprotect(
                (buf + page as u64) as *mut libc::c_void,
                page,
                libc::PROT_NONE
            ),
            0
        );
    }
    let straddle = buf + page as u64 - 4;
    let mut c_straddle = case(&[0x90, 0x90, 0x90, 0x48, 0x89, 0x01]); // 3x nop; mov [rcx], rax
    c_straddle.gpr[RAX] = 0x55aa_55aa_55aa_55aa;
    c_straddle.gpr[RCX] = straddle;
    let e = f.run(&c_straddle).unwrap_err();
    assert_eq!(e.kind, FaultKind::Access);
    assert_eq!(e.rip, Some(CODE_BASE + 3));
    let fa = e.addr.expect("fault address reported");
    assert!(
        (straddle..straddle + 8).contains(&fa),
        "expected fault address in straddling range [{straddle:#x}, {:#x}), got {fa:#x}",
        straddle + 8
    );

    // 4. 16-byte-crossing RMW (`lock xadd [rcx], rax`) on untracked 39-bit VA
    //    must NOT retry split (keeps the fault path).
    // SAFETY: restore RW on the first page.
    let mut c_rmw = case(&[0xf0, 0x48, 0x0f, 0xc1, 0x01]); // lock xadd [rcx], rax
    c_rmw.gpr[RAX] = 1;
    c_rmw.gpr[RCX] = target;
    let r_before = f.cache().stats.unaligned.load(Relaxed);
    let e = f.run(&c_rmw).unwrap_err();
    assert_eq!(e.kind, FaultKind::Access);
    assert_eq!(e.rip, Some(CODE_BASE));
    assert_eq!(
        f.cache().stats.unaligned.load(Relaxed),
        r_before,
        "RMW on untracked 39-bit VA must not mark_unaligned / retry split"
    );
}

/// Jurassic World Evolution 2's Denuvo keeps a key at `[rsp-0x548]` across
/// `mov rbx, [rip-0x910176]`, an 8-byte RIP-relative load across a 16-byte
/// line (`JWE2.exe+0x945D988`). That load used to take an alignment fault on
/// its first run; in ARM64EC Wine builds the fault's exception frames on the
/// guest stack (SP = guest RSP), wiping the key. RIP-relative accesses have a
/// constant address, and RSP-relative ones a known offset from an 8-aligned
/// RSP, so they run split from the start: no fault at all (this
/// host's handler runs on a sigaltstack, so the key survives either way; the
/// fault counters are what the old code fails).
#[test]
fn misaligned_rip_relative_accesses_take_no_fault() {
    use core::sync::atomic::Ordering::Relaxed;
    let (_g, mut f) = armor();
    let disp =
        |at: u64, next: u64| ((MEM_BASE + at).wrapping_sub(CODE_BASE + next) as u32).to_le_bytes();
    let mut code = vec![0x48, 0x89, 0x84, 0x24, 0xb8, 0xfa, 0xff, 0xff]; // mov [rsp-0x548], rax
    code.extend([0x48, 0x8b, 0x1d]); // mov rbx, [rip+d]: mem+0x19, across 0x20
    code.extend(disp(0x19, 15));
    code.extend([0x48, 0x8b, 0x8c, 0x24, 0xb8, 0xfa, 0xff, 0xff]); // mov rcx, [rsp-0x548]
    code.extend([0x48, 0x89, 0x1d]); // mov [rip+d], rbx: mem+0x2d, across 0x30
    code.extend(disp(0x2d, 30));
    // Strict (this executor's policy) keeps stack accesses Tso:
    // mov rdx, [rsp-0x5d4] reads mem+0x122c, across 0x1230.
    code.extend([0x48, 0x8b, 0x94, 0x24, 0x2c, 0xfa, 0xff, 0xff]);
    let mut c = case(&code);
    c.gpr[RAX] = 0x44bd_5f09;
    let v = 0xa20f_6162_6364_6566u64;
    c.mem[0x19..0x21].copy_from_slice(&v.to_le_bytes());
    c.mem[0x122c..0x1234].copy_from_slice(&(!v).to_le_bytes());
    let (n0, u0) = (
        fault::EMULATED.load(Relaxed),
        f.cache().stats.unaligned.load(Relaxed),
    );
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RBX], v);
    assert_eq!(s.gpr[RCX], c.gpr[RAX]);
    assert_eq!(&s.mem[0x2d..0x35], &v.to_le_bytes());
    assert_eq!(s.gpr[2], !v);
    assert_eq!(
        fault::EMULATED.load(Relaxed),
        n0,
        "no alignment fault taken"
    );
    assert_eq!(f.cache().stats.unaligned.load(Relaxed), u0);
}

/// Jurassic World Evolution 2 (Denuvo) under `e4d79bf`: a misaligned
/// register-addressed access in code no `.pdata` covers took an alignment
/// fault, Wine wrote its frames below RSP, Denuvo loaded a clobbered pointer
/// (`+0x8C59321 or rbp, [rsi+0x10]`) and the unwind of the access violation
/// recursed until the stack ran out. With the module's `.pdata` covering
/// none of the code, the same accesses (`stosq` to `rsp - r10`, a crossing
/// load and store through registers) run without a fault, the key below RSP
/// survives, and without the module they fault as before.
#[test]
fn unwindless_code_takes_no_alignment_fault() {
    use armor_runtime::hints::ModuleHints;
    use core::sync::atomic::Ordering::Relaxed;
    #[rustfmt::skip]
    let code = [
        0x48, 0x89, 0x84, 0x24, 0xb8, 0xfa, 0xff, 0xff, // mov [rsp-0x548], rax
        0x48, 0x89, 0xe7,                               // mov rdi, rsp
        0x4c, 0x29, 0xd7,                               // sub rdi, r10
        0x48, 0xab,                                     // stosq: rsp-0x5d4, across 16 bytes
        0x48, 0x8b, 0x19,                               // mov rbx, [rcx]: mem+0x19, across 0x20
        0x48, 0x89, 0x1a,                               // mov [rdx], rbx: mem+0x2d, across 0x30
        0x4c, 0x8b, 0x84, 0x24, 0xb8, 0xfa, 0xff, 0xff, // mov r8, [rsp-0x548]
    ];
    let v = 0xa20f_6162_6364_6566u64;
    let run = |module: bool| {
        let (_g, mut f) = armor();
        if module {
            f.cache.add_pe_hints(ModuleHints {
                base: CODE_BASE,
                end: CODE_BASE + 0x8000,
                unwind_ranges: Some(Vec::new().into()),
                ..ModuleHints::default()
            });
        }
        let mut c = case(&code);
        c.gpr[RAX] = 0x44bd_5f09;
        c.gpr[RCX] = MEM_BASE + 0x19;
        c.gpr[2] = MEM_BASE + 0x2d;
        c.gpr[10] = 0x5d4;
        c.mem[0x19..0x21].copy_from_slice(&v.to_le_bytes());
        let n0 = fault::EMULATED.load(Relaxed);
        let s = f.run(&c).unwrap();
        assert_eq!(s.gpr[RBX], v);
        assert_eq!(&s.mem[0x2d..0x35], &v.to_le_bytes());
        assert_eq!(&s.mem[0x122c..0x1234], &c.gpr[RAX].to_le_bytes(), "stosq");
        assert_eq!(s.gpr[8], c.gpr[RAX], "key below RSP");
        fault::EMULATED.load(Relaxed) - n0
    };
    assert_eq!(
        run(true),
        0,
        "no alignment fault in code without unwind data"
    );
    assert_eq!(run(false), 3, "the same accesses fault without the module");
}

/// Jurassic World Evolution 2's Denuvo VM, `+0x13BD843A`:
/// `xchg [rax-0x574], rcx` with `rax = rsp | k`, an 8-byte swap across 16
/// bytes on stack data below RSP. No fault-free LSE form exists, so in code
/// without unwind info SP drops by `UNWINDLESS_SP_GAP` around it: the fault
/// (finished under the split lock) is taken with SP 8 KiB below RSP, where
/// Wine's frames can't reach the slot it swaps.
#[test]
fn unwindless_atomic_faults_below_the_sp_gap() {
    use armor_runtime::hints::ModuleHints;
    use core::sync::atomic::Ordering::Relaxed;
    // mov rax, rsp; xchg [rax-0x574], rcx
    let code = [0x48, 0x89, 0xe0, 0x48, 0x87, 0x88, 0x8c, 0xfa, 0xff, 0xff];
    let run = |module: bool| {
        let (_g, mut f) = armor();
        if module {
            f.cache.add_pe_hints(ModuleHints {
                base: CODE_BASE,
                end: CODE_BASE + 0x8000,
                unwind_ranges: Some(Vec::new().into()),
                ..ModuleHints::default()
            });
        }
        let mut c = case(&code);
        let rsp = c.gpr[4];
        c.gpr[RCX] = 0x1122_3344_5566_7788;
        let slot = (rsp - 0x574 - MEM_BASE) as usize;
        c.mem[slot..slot + 8].copy_from_slice(&0xa20f_6162_6364_6566u64.to_le_bytes());
        let n0 = fault::EMULATED.load(Relaxed);
        let s = f.run(&c).unwrap();
        assert_eq!(s.gpr[RCX], 0xa20f_6162_6364_6566);
        assert_eq!(
            &s.mem[slot..slot + 8],
            &0x1122_3344_5566_7788u64.to_le_bytes()
        );
        assert_eq!(fault::EMULATED.load(Relaxed) - n0, 1, "the swap faulted");
        (rsp, fault::last_fault_sp_here())
    };
    let (rsp, sp) = run(true);
    assert_eq!(sp, rsp - 0x2000, "fault taken below the gap");
    let (rsp, sp) = run(false);
    assert_eq!(sp, rsp, "without the module the fault is taken at RSP");
}

/// Wave 5 regression: coalescing `UNWINDLESS_SP_GAP` across a guest `RSP`
/// change (`sub rsp, imm` or `mov rsp, reg`) skipped `sync_sp_for_snap` on the
/// second gapped op, leaving hardware `SP` at `old_rsp - 0x2000` (above or
/// inside the new frame) when the second op faulted.
#[test]
fn unwindless_gapped_coalescing_tracks_rsp_changes() {
    use armor_runtime::hints::ModuleHints;
    use core::sync::atomic::Ordering::Relaxed;
    // Two unwindless gapped ops separated by `sub rsp, 0x1000` (pure ALU, no SyncSp):
    //   mov [rdx], al               (gapped store #1 at RSP = R0)
    //   sub rsp, 0x1000             (RSP = R0 - 0x1000)
    //   xchg [rax - 0x574], rcx     (gapped misaligned atomic #2 -> faults!)
    #[rustfmt::skip]
    let code_sub = [
        0x88, 0x02,                                     // mov [rdx], al
        0x48, 0x81, 0xec, 0x00, 0x10, 0x00, 0x00,       // sub rsp, 0x1000
        0x48, 0x87, 0x88, 0x8c, 0xfa, 0xff, 0xff,       // xchg [rax-0x574], rcx
    ];
    // Same with `mov rsp, rbx` (pure reg move, no IR op at all):
    #[rustfmt::skip]
    let code_mov = [
        0x88, 0x02,                                     // mov [rdx], al
        0x48, 0x89, 0xdc,                               // mov rsp, rbx
        0x48, 0x87, 0x88, 0x8c, 0xfa, 0xff, 0xff,       // xchg [rax-0x574], rcx
    ];
    for (name, code, expected_delta) in [
        ("sub_rsp", &code_sub[..], 0x1000u64),
        ("mov_rsp", &code_mov[..], 0x1800u64),
    ] {
        let (_g, mut f) = armor();
        f.cache.add_pe_hints(ModuleHints {
            base: CODE_BASE,
            end: CODE_BASE + 0x8000,
            unwind_ranges: Some(Vec::new().into()),
            ..ModuleHints::default()
        });
        let mut c = case(code);
        let r0 = c.gpr[4];
        let new_rsp = r0 - expected_delta;
        c.gpr[RAX] = r0;
        c.gpr[RBX] = new_rsp;
        c.gpr[2] = MEM_BASE + 0x40;
        c.gpr[RCX] = 0x1122_3344_5566_7788;
        let slot = (r0 - 0x574 - MEM_BASE) as usize;
        c.mem[slot..slot + 8].copy_from_slice(&0xaa55_6677_8899_aabb_u64.to_le_bytes());
        let n0 = fault::EMULATED.load(Relaxed);
        let s = f.run(&c).unwrap();
        assert_eq!(s.gpr[4], new_rsp, "{name}: final RSP");
        assert_eq!(s.gpr[RCX], 0xaa55_6677_8899_aabb, "{name}: xchg result");
        assert_eq!(fault::EMULATED.load(Relaxed) - n0, 1, "{name}: faulted");
        assert_eq!(
            fault::last_fault_sp_here(),
            new_rsp - 0x2000,
            "{name}: fault SP must track updated RSP - UNWINDLESS_SP_GAP"
        );
    }
}

/// In unwindless code (Denuvo), relaxed vector/256-bit stores (`flint-vector-memcpy-tso`:
/// `relax_vector_tso=1, relax_memcpy_tso=1`) and `rep stosq` must still take faults
/// below `UNWINDLESS_SP_GAP` so Wine's SMC/AV exception frames cannot clobber live
/// scratch data below `RSP`.
#[test]
fn unwindless_relaxed_vector_and_rep_stores_fault_below_sp_gap() {
    use armor_core::policy::Policy;
    use armor_runtime::hints::ModuleHints;
    let opts = Options {
        policy: Policy::Proven,
        relax_vector_tso: true,
        relax_memcpy_tso: true,
        avx: true,
        ..Options::default()
    };
    let cases: &[(&str, &[u8])] = &[
        ("movups", &[0x0f, 0x11, 0x02]),           // movups [rdx], xmm0
        ("vmovdqu256", &[0xc5, 0xfe, 0x7f, 0x02]), // vmovdqu [rdx], ymm0
        ("rep_stosq", &[0xf3, 0x48, 0xab]),        // rep stosq ([rdi])
    ];
    for &(name, code) in cases {
        let (_g, mut f) = armor_with(opts);
        f.cache.add_pe_hints(ModuleHints {
            base: CODE_BASE,
            end: CODE_BASE + 0x8000,
            unwind_ranges: Some(Vec::new().into()),
            ..ModuleHints::default()
        });
        let mut c = case(code);
        let rsp = c.gpr[4];
        // Unmapped address so the store faults cleanly via recovery stub.
        c.gpr[2] = 0x10;
        c.gpr[7] = 0x10; // RDI
        c.gpr[RCX] = 4;
        let (stop, st) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE,
            },
            "{name}: expected guest fault"
        );
        assert_eq!(st.gpr[4], rsp, "{name}: recovery stub restored RSP");
        assert_eq!(
            fault::last_fault_sp_here(),
            rsp - 0x2000,
            "{name}: fault must be taken at RSP - UNWINDLESS_SP_GAP"
        );
    }
}

/// Unwindless code (Denuvo) may run with an unaligned `RSP` (e.g. 4 mod 8) and
/// execute `rep movsq` on unaligned pointers: neither may take alignment faults.
#[test]
fn unwindless_unaligned_rsp_and_rep_movsq_take_no_alignment_fault() {
    use armor_runtime::hints::ModuleHints;
    use core::sync::atomic::Ordering::Relaxed;
    let (_g, mut f) = armor();
    f.cache.add_pe_hints(ModuleHints {
        base: CODE_BASE,
        end: CODE_BASE + 0x8000,
        unwind_ranges: Some(Vec::new().into()),
        ..ModuleHints::default()
    });
    // mov rax, [rsp]; rep movsq
    #[rustfmt::skip]
    let code = [
        0x48, 0x8b, 0x04, 0x24, // mov rax, [rsp] (with RSP % 16 == 12 -> crosses 16B!)
        0xf3, 0x48, 0xa5,       // rep movsq (with unaligned RSI/RDI crossing 16B!)
    ];
    let mut c = case(&code);
    // Point RSP to MEM_BASE + 0x100c (4 mod 8, 12 mod 16 -> 8B load crosses 16B boundary).
    c.gpr[4] = MEM_BASE + 0x100c;
    c.mem[0x100c..0x1014].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    // Unaligned rep movsq across 16B boundary (3 qwords = 24 bytes, hits scalar/bridge path).
    c.gpr[6] = MEM_BASE + 0x0fd; // RSI
    c.gpr[7] = MEM_BASE + 0x2fd; // RDI
    c.gpr[RCX] = 3;
    for i in 0..24 {
        c.mem[0x0fd + i] = (0x30 + i) as u8;
    }
    let n0 = fault::EMULATED.load(Relaxed);
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RAX], 0x1122_3344_5566_7788);
    assert_eq!(&s.mem[0x2fd..0x2fd + 24], &c.mem[0x0fd..0x0fd + 24]);
    assert_eq!(
        fault::EMULATED.load(Relaxed) - n0,
        0,
        "unwindless [rsp] (with 4-mod-8 RSP) and unaligned rep movsq must take 0 alignment faults"
    );
}

/// SGDT/SIDT/SMSW/SLDT, which Denuvo (Jurassic World Evolution 2,
/// `JWE2.exe+0xC3D3DB1`) runs during start-up: FEX's dummy values
/// (`OpcodeDispatcher.cpp:3084-3197`) instead of `#UD`.
#[test]
fn descriptor_table_and_machine_status_stores_match_fex() {
    let (_g, mut f) = armor();
    #[rustfmt::skip]
    let code = [
        0x0f, 0x01, 0x03,             // sgdt [rbx]
        0x0f, 0x01, 0x4b, 0x10,       // sidt [rbx+0x10]
        0x0f, 0x01, 0x63, 0x20,       // smsw [rbx+0x20]
        0x0f, 0x00, 0x43, 0x28,       // sldt [rbx+0x28]
        0x0f, 0x01, 0xe0,             // smsw eax
        0x66, 0x0f, 0x01, 0xe1,       // smsw cx
        0x48, 0x0f, 0x01, 0xe2,       // smsw rdx
        0x0f, 0x00, 0xc6,             // sldt esi
    ];
    let mut c = case(&code);
    c.gpr[RBX] = MEM_BASE;
    for r in [RAX, RCX, 2, 6] {
        c.gpr[r] = 0x1111_2222_3333_4444;
    }
    c.mem[..0x30].fill(0xee);
    let s = f.run(&c).unwrap();
    assert_eq!(&s.mem[0..2], &[0, 0]);
    assert_eq!(&s.mem[2..10], &0xffff_ffff_fffe_0000u64.to_le_bytes());
    assert_eq!(&s.mem[0x10..0x12], &0xfffu16.to_le_bytes());
    assert_eq!(&s.mem[0x12..0x1a], &0xffff_fe00_0000_0000u64.to_le_bytes());
    assert_eq!(&s.mem[0x20..0x23], &[0x33, 0x00, 0xee], "16 bits only");
    assert_eq!(&s.mem[0x28..0x2b], &[0, 0, 0xee]);
    assert_eq!(s.gpr[RAX], 0x1111_2222_8005_0033);
    assert_eq!(s.gpr[RCX], 0x1111_2222_3333_0033);
    assert_eq!(s.gpr[2], 0x8005_0033);
    assert_eq!(s.gpr[6], 0x1111_2222_0000_0000);
}

#[test]
fn guest_faults_report_class_and_rip() {
    let (_g, mut f) = armor();
    // nop; mov rax, [0]
    let e = f
        .run(&case(&[0x90, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0]))
        .unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE + 1)));
    let e = f.run(&case(&[0x90, 0x0f, 0x0b])).unwrap_err();
    assert_eq!(
        (e.kind, e.rip),
        (FaultKind::InvalidOpcode, Some(CODE_BASE + 1))
    );
    // The executor keeps working after a fault.
    assert!(f.run(&case(&[0x90])).is_ok());
}

/// TF (EFLAGS bit 8) single-step, the classic anti-debug probe
/// (`pushfq; or [rsp], 0x100; popfq; <insn>` under SEH, expecting
/// `EXCEPTION_SINGLE_STEP` right after `<insn>`): #DB follows the instruction
/// after the POPF that set TF, never the POPF itself. INT1 (`F1`) is a #DB
/// trap too; a state entered with TF set traps after its first instruction.
#[test]
fn trap_flag_and_int1_raise_single_step_after_the_instruction() {
    use armor_core::state::Reason;
    let (_g, mut f) = armor();
    #[rustfmt::skip]
    let code = [
        0x9c,                                           // 00: pushfq
        0x48, 0x81, 0x0c, 0x24, 0x00, 0x01, 0x00, 0x00, // 01: or qword [rsp], 0x100
        0x9d,                                           // 09: popfq (TF on)
        0x48, 0xff, 0xc0,                               // 0a: inc rax  -> #DB after
        0x48, 0xff, 0xc3,                               // 0d: inc rbx
    ];
    let (stop, st) = run_stop(&mut f, &case(&code));
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::SingleStep,
            rip: CODE_BASE + 0x0d
        }
    );
    assert_eq!((st.gpr[RAX], st.gpr[RBX]), (1, 0));
    assert_ne!(st.rflags & 0x100, 0, "TF stays set for the host");

    // POPF that leaves TF clear runs straight through (no exit, no #DB).
    let mut quiet = code;
    quiet[6] = 0x00; // or qword [rsp], 0
    let (stop, st) = run_stop(&mut f, &case(&quiet));
    assert_eq!(stop, Stop::Done);
    assert_eq!((st.gpr[RAX], st.gpr[RBX]), (1, 1));

    // INT1 / ICEBP: #DB with rip after it.
    let (stop, _) = run_stop(&mut f, &case(&[0x90, 0xf1, 0x90]));
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::SingleStep,
            rip: CODE_BASE + 2
        }
    );

    // Entered with TF set (a context with TF, e.g. NtContinue): #DB after
    // the first instruction.
    let mut c = case(&[0x48, 0xff, 0xc0, 0x48, 0xff, 0xc0]);
    c.rflags = 0x102;
    let (stop, st) = run_stop(&mut f, &c);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::SingleStep,
            rip: CODE_BASE + 3
        }
    );
    assert_eq!(st.gpr[RAX], 1);

    // A fault in a stepped instruction wins over #DB: state before it.
    let mut c = case(&[0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0]);
    c.rflags = 0x102;
    let (stop, _) = run_stop(&mut f, &c);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == CODE_BASE),
        "{stop:?}"
    );
}

#[test]
fn push_pop_round_trip() {
    let (_g, mut f) = armor();
    // push rax; push 5; pop rcx; pop rbx
    let mut c = case(&[0x50, 0x6a, 0x05, 0x59, 0x5b]);
    c.gpr[RAX] = 0xdead_beef;
    let s = f.run(&c).unwrap();
    assert_eq!(
        (s.gpr[RCX], s.gpr[RBX], s.gpr[4]),
        (5, 0xdead_beef, MEM_BASE + 0x1800)
    );
}

/// An access that faults after its instruction already loaded and
/// computed (a store to a read-only page in `add [m], r`) reports the state
/// from before the instruction: registers, all six flags and memory.
#[test]
fn store_fault_after_load_reports_the_state_before_the_instruction() {
    let (_g, mut f) = armor();
    let ro = MEM_BASE + 0x20000;
    let mut page = host::Mapping::new(ro, 1).unwrap();
    page.bytes_mut()[..8].copy_from_slice(&1u64.to_le_bytes());
    let len = page.bytes().len();
    // SAFETY: our own mapping; read-only from here on.
    let rc = unsafe { libc::mprotect(ro as *mut libc::c_void, len, libc::PROT_READ) };
    assert_eq!(rc, 0);
    const RDX: usize = 2;
    for (code, at, rflags, want_rax, want_flags) in [
        // add rax, rbx (0x0f + 1: AF, PF clear); add [rcx], rdx (would set PF, clear AF)
        (&[0x48, 0x01, 0xd8, 0x48, 0x01, 0x11][..], 3, 2, 0x10, 0x12),
        // add [rcx], rdx first: the entry flags (AF, CF set) survive
        (&[0x48, 0x01, 0x11][..], 0, 0x13, 0x0f, 0x13),
    ] {
        let mut c = case(code);
        c.gpr[RAX] = 0x0f;
        c.gpr[RBX] = 1;
        c.gpr[RCX] = ro;
        c.gpr[RDX] = 2;
        c.rflags = rflags;
        let e = f.run(&c).unwrap_err();
        assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE + at)));
        assert_eq!(e.addr, Some(ro));
        let s = e.state.expect("exact state at the fault");
        assert_eq!(s.gpr[RAX], want_rax);
        assert_eq!((s.gpr[RCX], s.gpr[RDX]), (ro, 2));
        assert_eq!(
            s.rflags & 0x8d5,
            want_flags & 0x8d5,
            "flags {:#x}",
            s.rflags
        );
        assert_eq!(page.bytes()[0], 1);
    }
}

#[test]
fn calls_push_the_next_rip_and_rets_pop_it() {
    let (_g, mut f) = armor();
    let mut c = case(&[
        0xe8, 0x07, 0, 0, 0, // 0: call 12
        0x48, 0x83, 0xc0, 0x01, // 5: add rax, 1
        0xeb, 0x0b, // 9: jmp 22 (end)
        0x90, // 11
        0x48, 0x8b, 0x14, 0x24, // 12: mov rdx, [rsp]
        0xff, 0xd1, // 16: call rcx (21)
        0xc2, 0x08, 0x00, // 18: ret 8
        0xc3, // 21: ret
    ]);
    c.gpr[RCX] = CODE_BASE + 21;
    let rsp0 = c.gpr[4];
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RAX], 1);
    assert_eq!(s.gpr[2], CODE_BASE + 5);
    // ret 8 released the return address and 8 more bytes.
    assert_eq!(s.gpr[4], rsp0 + 8);
    let slot = |a: u64| {
        let o = (a - MEM_BASE) as usize;
        u64::from_le_bytes(s.mem[o..o + 8].try_into().unwrap())
    };
    assert_eq!(slot(rsp0 - 8), CODE_BASE + 5);
    assert_eq!(slot(rsp0 - 16), CODE_BASE + 18);
}

#[test]
fn gs_operands_read_from_the_gs_base_and_fs_from_zero() {
    let (_g, mut f) = armor();
    let mut c = case(&[
        0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0, 0, 0, // mov rax, gs:[0x30]
        0x64, 0x48, 0x8b, 0x19, // mov rbx, fs:[rcx]
        0x65, 0x48, 0x8d, 0x51, 0x08, // lea rdx, gs:[rcx + 8]
    ]);
    c.mem[0x30..0x38].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    c.mem[0x40..0x48].copy_from_slice(&0x99u64.to_le_bytes());
    c.gpr[RCX] = MEM_BASE + 0x40;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RAX], 0x1122_3344_5566_7788);
    assert_eq!(s.gpr[RBX], 0x99);
    assert_eq!(s.gpr[2], MEM_BASE + 0x48);
}

/// CMPXCHG16B's exclusive pair faults inside a recovery stub too: unmapped
/// memory faults at the load, a read-only page at the store.
#[test]
fn cmpxchg16b_faults_report_the_state_before_the_instruction() {
    let (_g, mut f) = armor();
    let ro = MEM_BASE + 0x20000;
    let page = host::Mapping::new(ro, 1).unwrap();
    let len = page.bytes().len();
    // SAFETY: our own mapping; read-only from here on.
    let rc = unsafe { libc::mprotect(ro as *mut libc::c_void, len, libc::PROT_READ) };
    assert_eq!(rc, 0);
    // nop; lock cmpxchg16b [rcx]
    let code = [0x90, 0xf0, 0x48, 0x0f, 0xc7, 0x09];
    for at in [0, ro] {
        let mut c = case(&code);
        c.gpr[RAX] = 7;
        c.gpr[RCX] = at;
        c.gpr[RBX] = 5;
        let e = f.run(&c).unwrap_err();
        assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE + 1)));
        let s = e.state.expect("exact state at the fault");
        assert_eq!((s.gpr[RAX], s.gpr[RCX], s.gpr[RBX]), (7, at, 5));
    }
    assert_eq!(page.bytes()[..16], [0; 16]);
}

#[test]
fn non_lrcpc2_crossing_accesses_are_emulated() {
    use core::sync::atomic::Ordering::Relaxed;
    let (_guard, f) = armor();
    drop(f);
    for lrcpc in [true, false] {
        let mut opts = armor_core::Options::default();
        opts.features.lrcpc2 = false;
        opts.features.lrcpc = lrcpc;
        let mut f = Armor::with_options(opts).unwrap();
        // mov [rbx+13], rax; mov rcx, [rbx+13] (8-byte crossing 16-byte boundary -> stlr + ldapr/ldar)
        let mut c = case(&[0x48, 0x89, 0x43, 0x0d, 0x48, 0x8b, 0x4b, 0x0d]);
        c.gpr[RAX] = 0x1122_3344_5566_7788;
        c.gpr[RBX] = MEM_BASE;
        let n0 = fault::EMULATED.load(Relaxed);
        let s = f.run(&c).unwrap();
        let n1 = fault::EMULATED.load(Relaxed);
        assert_eq!(s.gpr[RCX], c.gpr[RAX], "lrcpc={lrcpc}");
        assert_eq!(&s.mem[13..21], &c.gpr[RAX].to_le_bytes(), "lrcpc={lrcpc}");
        assert_eq!(
            n1 - n0,
            2,
            "expected 2 emulated SIGBUS traps for lrcpc={lrcpc}"
        );
        // Unmapped load and store must also attach recovery stubs (exact fault state).
        for (code, at) in [
            (&[0x90, 0x48, 0x8b, 0x03][..], 1u64), // nop; mov rax, [rbx]
            (&[0x90, 0x48, 0x89, 0x03][..], 1u64), // nop; mov [rbx], rax
        ] {
            let mut fc = case(code);
            fc.gpr[RAX] = 0x55;
            fc.gpr[RBX] = 0;
            let e = f.run(&fc).unwrap_err();
            assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE + at)));
            let st = e.state.expect("exact fault state for non-LRCPC2 access");
            assert_eq!((st.gpr[RAX], st.gpr[RBX]), (0x55, 0));
        }
    }
}

#[test]
fn lazy_fpcr_arms_when_int_region_links_to_fp_region() {
    let (_g, mut f) = armor();
    // Region 1 (pure integer): `add eax, 1; jmp +0` (ends region 1, links forward to region 2)
    // Region 2 (FP): `divss xmm0, xmm1` (1.0f / 3.0f depends on MXCSR rounding mode and sets PE)
    let code = [0x83, 0xc0, 0x01, 0xeb, 0x00, 0xf3, 0x0f, 0x5e, 0xc1];
    for (mxcsr, want_bits, want_mxcsr) in [
        (0x3f80u32, 0x3eaa_aaaa_u32, 0x3fa0u32), // RC=down -> 0x3eaaaaaa, PE set
        (0x5f80u32, 0x3eaa_aaab_u32, 0x5fa0u32), // RC=up   -> 0x3eaaaaab, PE set
        (0x3f80u32, 0x3eaa_aaaa_u32, 0x3fa0u32), // repeat after forward link is patched!
    ] {
        let mut c = case(&code);
        c.mxcsr = mxcsr;
        c.xmm[0] = 1.0f32.to_bits() as u128;
        c.xmm[1] = 3.0f32.to_bits() as u128;
        let s = f.run(&c).unwrap();
        assert_eq!(s.gpr[RAX], 1);
        assert_eq!(s.xmm[0] as u32, want_bits, "mxcsr={mxcsr:#x}");
        assert_eq!(s.mxcsr, want_mxcsr, "mxcsr={mxcsr:#x}");
    }
}

#[test]
fn live_fpsr_arms_in_register_and_bounces_unmasked_xm() {
    use armor_runtime::{Cache, Config, Stop, slice_fetch};
    let cfg = Config {
        arena_size: 1 << 20,
        arenas: 2,
        l2_log2: 8,
        max_threads: 2,
        opts: armor_core::Options::default(),
        smc: false,
        live_fpsr: true,
        ..Config::default()
    };
    let cache = Cache::new(crate::MacHost::new(), cfg).unwrap();
    let mut t = cache.attach().unwrap();
    // Region 1 (int): `add eax, 1; jmp +0` -> Region 2 (FP): `divss xmm0, xmm1`
    let code = [0x83, 0xc0, 0x01, 0xeb, 0x00, 0xf3, 0x0f, 0x5e, 0xc1];
    const BASE: u64 = 0x1_0000;
    let end = BASE + code.len() as u64;
    let fetch = slice_fetch(BASE, &code);
    for (mxcsr, want_bits, want_mxcsr) in [
        (0x3f80u32, 0x3eaa_aaaa_u32, 0x3fa0u32), // RC=down, PE set
        (0x5f80u32, 0x3eaa_aaab_u32, 0x5fa0u32), // RC=up, PE set (via glue.arm_fp)
        (0x3f80u32, 0x3eaa_aaaa_u32, 0x3fa0u32), // linked repeat through glue.arm_fp
    ] {
        // Clear host FPSR before each independent case (as Wine's BeginSimulation does).
        #[cfg(target_arch = "aarch64")]
        // SAFETY: FPSR is writable at EL0.
        unsafe {
            core::arch::asm!("msr fpsr, xzr", options(nomem, nostack));
        }
        t.state.gpr[RAX] = 0;
        t.state.rip = BASE;
        t.state.fuel = 10_000;
        t.state.mxcsr = mxcsr;
        t.state.xmm[0] = 1.0f32.to_bits() as u128;
        t.state.xmm[1] = 3.0f32.to_bits() as u128;
        assert_eq!(cache.run(&mut t, &fetch, Some(end)), Stop::Done);
        assert_eq!(t.state.gpr[RAX], 1);
        assert_eq!(t.state.xmm[0] as u32, want_bits, "mxcsr={mxcsr:#x}");
        assert_eq!(t.state.mxcsr, want_mxcsr, "mxcsr={mxcsr:#x}");
    }
    // Unmasked ZM (bit 9 cleared) + 1.0 / 0.0 must bounce out of arm_fp_slow to #XM.
    #[cfg(target_arch = "aarch64")]
    // SAFETY: FPSR is writable at EL0.
    unsafe {
        core::arch::asm!("msr fpsr, xzr", options(nomem, nostack));
    }
    t.state.gpr[RAX] = 0;
    t.state.rip = BASE;
    t.state.fuel = 10_000;
    t.state.mxcsr = 0x1f80 & !(1 << 9);
    t.state.xmm[0] = 1.0f32.to_bits() as u128;
    t.state.xmm[1] = 0.0f32.to_bits() as u128;
    assert_eq!(
        cache.run(&mut t, &fetch, Some(end)),
        Stop::Fault {
            reason: Reason::SimdFp,
            rip: BASE + 5,
        }
    );
    cache.detach(t);
}

#[test]
fn div_overflow_splits_reason_from_divide_by_zero() {
    let (_g, mut f) = armor();
    const RDX: usize = 2;
    let cases: &[(&[u8], u64, u64, u64, Reason)] = &[
        // 8-bit: div bl (0/0 -> Divide; 0x100/1 -> Overflow), idiv bl (-128/-1 -> Overflow)
        (&[0xf6, 0xf3], 0x10, 0, 0, Reason::Divide),
        (&[0xf6, 0xf3], 0x100, 0, 1, Reason::Overflow),
        (&[0xf6, 0xfb], 0xff80, 0, 0xff, Reason::Overflow),
        // 16-bit: div bx, idiv bx (-32768 / -1)
        (&[0x66, 0xf7, 0xf3], 1, 0, 0, Reason::Divide),
        (&[0x66, 0xf7, 0xf3], 0, 1, 1, Reason::Overflow),
        (
            &[0x66, 0xf7, 0xfb],
            0x8000,
            0xffff,
            0xffff,
            Reason::Overflow,
        ),
        // 32-bit: idiv ebx (INT32_MIN / -1, Wine vehresume.idiv32_overflow)
        (&[0xf7, 0xfb], 0x8000_0000, 0xffff_ffff, 0, Reason::Divide),
        (
            &[0xf7, 0xfb],
            0x8000_0000,
            0xffff_ffff,
            0xffff_ffff,
            Reason::Overflow,
        ),
        (&[0xf7, 0xf3], 0, 1, 1, Reason::Overflow),
        // 64-bit: idiv rbx (INT64_MIN / -1) and div rbx overflow
        (&[0x48, 0xf7, 0xfb], 1, 0, 0, Reason::Divide),
        (
            &[0x48, 0xf7, 0xfb],
            i64::MIN as u64,
            u64::MAX,
            u64::MAX,
            Reason::Overflow,
        ),
        (&[0x48, 0xf7, 0xf3], 0, 1, 1, Reason::Overflow),
    ];
    for &(code, rax, rdx, rbx, want) in cases {
        let mut c = case(code);
        c.gpr[RAX] = rax;
        c.gpr[RDX] = rdx;
        c.gpr[RBX] = rbx;
        let (stop, st) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: want,
                rip: CODE_BASE
            },
            "{code:02x?} rax={rax:#x} rdx={rdx:#x} rbx={rbx:#x}"
        );
        assert_eq!((st.gpr[RAX], st.gpr[RDX], st.gpr[RBX]), (rax, rdx, rbx));
    }
}

#[test]
fn fxsave_and_fxrstor_round_trip_and_faults() {
    let (_g, mut f) = armor();
    let xmms: [u128; 16] = core::array::from_fn(|i| {
        let k = i as u128 + 1;
        (k << 96) | (0x1122_3344u128 << 64) | (0x5566_7788u128 << 32) | (k * 0x0101_0101)
    });
    for (save, rstor) in [
        (&[0x0f, 0xae, 0x03][..], &[0x0f, 0xae, 0x0b][..]),
        (&[0x48, 0x0f, 0xae, 0x03][..], &[0x48, 0x0f, 0xae, 0x0b][..]),
    ] {
        // Round-trip XMM0-15 and MXCSR, checking exact SDM header and tail preservation.
        let mut c = case(save);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mxcsr = 0x3f85; // RC=down (1<<13), all masked, IE|ZE set
        c.xmm = xmms;
        c.mem[0x100..0x300].fill(0x5a);
        let s = f.run(&c).unwrap();
        let area = &s.mem[0x100..0x300];
        assert_eq!(u16::from_le_bytes(area[0..2].try_into().unwrap()), 0x037f);
        assert!(area[2..24].iter().all(|&b| b == 0));
        assert_eq!(u32::from_le_bytes(area[24..28].try_into().unwrap()), 0x3f85);
        assert_eq!(u32::from_le_bytes(area[28..32].try_into().unwrap()), 0xffff);
        assert!(area[32..160].iter().all(|&b| b == 0));
        for i in 0..16 {
            let got = u128::from_le_bytes(area[160 + 16 * i..176 + 16 * i].try_into().unwrap());
            assert_eq!(got, xmms[i], "xmm{i}");
        }
        // Bytes 416..512 (software-available region) stay untouched.
        assert!(area[416..512].iter().all(|&b| b == 0x5a));

        // Restore into clobbered XMMs + default MXCSR, then verify restored rounding mode (down).
        let mut code = rstor.to_vec();
        code.extend_from_slice(&[0xf3, 0x0f, 0x58, 0xc1]); // addss xmm0, xmm1
        let mut c2 = case(&code);
        c2.gpr[RBX] = MEM_BASE + 0x100;
        c2.mem[0x100..0x300].copy_from_slice(area);
        // Set lane 0 of xmm0 = 1.0f, xmm1 = -1.0f in the saved image:
        // in round-down (RC=01), (+1.0) + (-1.0) = -0.0 (0x8000_0000)!
        let mut img_x0 = xmms[0];
        img_x0 = (img_x0 & !0xffff_ffff) | (1.0f32.to_bits() as u128);
        let mut img_x1 = xmms[1];
        img_x1 = (img_x1 & !0xffff_ffff) | ((-1.0f32).to_bits() as u128);
        c2.mem[0x100 + 160..0x100 + 176].copy_from_slice(&img_x0.to_le_bytes());
        c2.mem[0x100 + 176..0x100 + 192].copy_from_slice(&img_x1.to_le_bytes());
        c2.xmm = [0xdead_beef; 16];
        c2.mxcsr = 0x1f80;
        let s2 = f.run(&c2).unwrap();
        assert_eq!(s2.mxcsr, 0x3f85);
        assert_eq!(s2.xmm[0] as u32, (-0.0f32).to_bits());
        assert_eq!(s2.xmm[0] >> 32, img_x0 >> 32);
        for (i, &want) in xmms.iter().enumerate().skip(2) {
            assert_eq!(s2.xmm[i], want, "restored xmm{i}");
        }

        // Misaligned pointer -> #GP (Reason::Protection), no state/memory mutation.
        for off in [1u64, 4, 8, 12] {
            let mut cm = case(save);
            cm.gpr[RBX] = MEM_BASE + 0x100 + off;
            cm.xmm = xmms;
            cm.mem[0x100..0x320].fill(0xaa);
            let (stop, st) = run_stop(&mut f, &cm);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Protection,
                    rip: CODE_BASE
                }
            );
            assert!(st.mem[0x100..0x320].iter().all(|&b| b == 0xaa));

            let mut cr = case(rstor);
            cr.gpr[RBX] = MEM_BASE + 0x100 + off;
            cr.xmm = [0x1234; 16];
            cr.mxcsr = 0x1f80;
            let (stop, st) = run_stop(&mut f, &cr);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Protection,
                    rip: CODE_BASE
                }
            );
            assert_eq!(st.xmm, [0x1234; 16]);
            assert_eq!(st.mxcsr, 0x1f80);
        }

        // Reserved MXCSR bits in FXRSTOR image -> #GP, XMMs and MXCSR untouched.
        for bad_mxcsr in [0x0001_1f80u32, 0x8000_1f80] {
            let mut cr = case(rstor);
            cr.gpr[RBX] = MEM_BASE + 0x100;
            cr.mem[0x100..0x300].copy_from_slice(area);
            cr.mem[0x100 + 24..0x100 + 28].copy_from_slice(&bad_mxcsr.to_le_bytes());
            cr.xmm = [0x7777; 16];
            cr.mxcsr = 0x1f80;
            let (stop, st) = run_stop(&mut f, &cr);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Protection,
                    rip: CODE_BASE
                }
            );
            assert_eq!(st.xmm, [0x7777; 16]);
            assert_eq!(st.mxcsr, 0x1f80);
        }
    }

    // Access faults: unmapped, read-only, and straddling a mapped/unmapped page edge.
    let ro = MEM_BASE + 0x30000;
    let ro_page = host::Mapping::new(ro, 1).unwrap();
    let len = ro_page.bytes().len();
    // SAFETY: our own mapping; read-only from here on.
    let rc = unsafe { libc::mprotect(ro as *mut libc::c_void, len, libc::PROT_READ) };
    assert_eq!(rc, 0);
    for (code, addr) in [
        (&[0x0f, 0xae, 0x03][..], 0u64),                  // fxsave [0]
        (&[0x0f, 0xae, 0x03][..], ro),                    // fxsave [ro]
        (&[0x0f, 0xae, 0x0b][..], 0u64),                  // fxrstor [0]
        (&[0x0f, 0xae, 0x0b][..], ro + len as u64 - 256), // fxrstor straddling into unmapped
    ] {
        let mut c = case(code);
        c.gpr[RBX] = addr;
        c.xmm = xmms;
        c.mxcsr = 0x1f80;
        let (stop, st) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE
            },
            "code={code:02x?} addr={addr:#x}"
        );
        assert_eq!(st.xmm, xmms);
        assert_eq!(st.mxcsr, 0x1f80);
    }
    assert!(ro_page.bytes()[..64].iter().all(|&b| b == 0));
}

#[test]
fn baseline_non_afp_sse_float_semantics() {
    let opts = Options {
        features: armor_core::Features::BASELINE,
        ..Options::default()
    };
    let (_g, mut f) = armor_with(opts);
    let hi32: u128 = 0xdead_beef_cafe_babe_1234_5678u128 << 32;
    let hi64: u128 = 0xdead_beef_cafe_babeu128 << 64;
    let f32x = |v: f32| v.to_bits() as u128;
    let f64x = |v: f64| v.to_bits() as u128;

    // Scalar ops must preserve upper lanes without FPCR.NEP.
    let scalar_f32: &[(&[u8], u128, u128, u32)] = &[
        (
            &[0xf3, 0x0f, 0x58, 0xc1],
            hi32 | f32x(1.5),
            f32x(2.25),
            3.75f32.to_bits(),
        ),
        (
            &[0xf3, 0x0f, 0x5c, 0xc1],
            hi32 | f32x(5.0),
            f32x(1.5),
            3.5f32.to_bits(),
        ),
        (
            &[0xf3, 0x0f, 0x59, 0xc1],
            hi32 | f32x(3.0),
            f32x(4.0),
            12.0f32.to_bits(),
        ),
        (
            &[0xf3, 0x0f, 0x5e, 0xc1],
            hi32 | f32x(9.0),
            f32x(2.0),
            4.5f32.to_bits(),
        ),
        (
            &[0xf3, 0x0f, 0x51, 0xc1],
            hi32,
            f32x(16.0),
            4.0f32.to_bits(),
        ),
        (&[0xf2, 0x0f, 0x5a, 0xc1], hi32, f64x(3.5), 3.5f32.to_bits()), // cvtsd2ss
        (
            &[0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x01],
            hi32,
            f32x(2.9),
            2.0f32.to_bits(),
        ), // roundss floor
    ];
    for &(code, x0, x1, want_lo) in scalar_f32 {
        let mut c = case(code);
        c.xmm[0] = x0;
        c.xmm[1] = x1;
        let s = f.run(&c).unwrap();
        assert_eq!(s.xmm[0] as u32, want_lo, "{code:02x?}");
        assert_eq!(
            s.xmm[0] & !0xffff_ffffu128,
            hi32,
            "upper lanes clobbered {code:02x?}"
        );
    }
    // cvtsi2ss / cvtsi2sd / cvtss2sd / sqrtsd / subsd preserve upper lanes.
    let mut c = case(&[0xf3, 0x0f, 0x2a, 0xc0]); // cvtsi2ss xmm0, eax
    c.xmm[0] = hi32;
    c.gpr[RAX] = 7;
    let s = f.run(&c).unwrap();
    assert_eq!(s.xmm[0], hi32 | f32x(7.0));

    let mut c = case(&[0xf3, 0x0f, 0x5a, 0xc1]); // cvtss2sd xmm0, xmm1
    c.xmm[0] = hi64;
    c.xmm[1] = f32x(6.25);
    let s = f.run(&c).unwrap();
    assert_eq!(s.xmm[0], hi64 | f64x(6.25));

    // cmpss / cmpsd all 8 predicates preserve upper lanes.
    for pred in 0..8u8 {
        let mut c = case(&[0xf3, 0x0f, 0xc2, 0xc1, pred]);
        c.xmm[0] = hi32 | f32x(1.0);
        c.xmm[1] = f32x(2.0);
        let s = f.run(&c).unwrap();
        let want_mask = match pred {
            1 | 2 | 4 | 7 => 0xffff_ffffu32,
            _ => 0,
        };
        assert_eq!(s.xmm[0], hi32 | want_mask as u128, "cmpss pred={pred}");
    }

    // Exact x86 min/max without FPCR.AH: ±0 tie returns 2nd operand, NaN returns 2nd operand
    // verbatim (unquieted SNaN) and sets IE on both QNaN and SNaN.
    let pzero = 0.0f32.to_bits();
    let nzero = (-0.0f32).to_bits();
    let qnan = 0x7fc0_1234u32;
    let snan = 0x7f80_0001u32;
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    for &(op, a, b, want, want_ie) in &[
        (0x5du8, nzero, pzero, pzero, false), // min(-0, +0) = +0
        (0x5d, pzero, nzero, nzero, false),   // min(+0, -0) = -0
        (0x5f, nzero, pzero, pzero, false),   // max(-0, +0) = +0
        (0x5f, pzero, nzero, nzero, false),   // max(+0, -0) = -0
        (0x5d, one, qnan, qnan, true),        // min(1, qnan) = qnan + IE
        (0x5d, qnan, one, one, true),         // min(qnan, 1) = 1 + IE
        (0x5d, one, snan, snan, true),        // min(1, snan) = snan UNQUIETED + IE
        (0x5f, snan, two, two, true),         // max(snan, 2) = 2 + IE
        (0x5f, two, snan, snan, true),        // max(2, snan) = snan UNQUIETED + IE
    ] {
        // Scalar minss/maxss
        let mut c = case(&[0xf3, 0x0f, op, 0xc1]);
        c.xmm[0] = hi32 | a as u128;
        c.xmm[1] = b as u128;
        let s = f.run(&c).unwrap();
        assert_eq!(
            s.xmm[0],
            hi32 | want as u128,
            "scalar op={op:#x} {a:#x} {b:#x}"
        );
        assert_eq!(
            s.mxcsr & 1 != 0,
            want_ie,
            "scalar IE op={op:#x} {a:#x} {b:#x}"
        );
        // Packed minps/maxps
        let mut cp = case(&[0x0f, op, 0xc1]);
        cp.xmm[0] = (a as u128) | ((one as u128) << 32);
        cp.xmm[1] = (b as u128) | ((two as u128) << 32);
        let sp = f.run(&cp).unwrap();
        let lane1_want = if op == 0x5d { one } else { two };
        assert_eq!(sp.xmm[0] as u32, want, "packed op={op:#x} {a:#x} {b:#x}");
        assert_eq!((sp.xmm[0] >> 32) as u32, lane1_want);
        assert_eq!(
            sp.mxcsr & 1 != 0,
            want_ie,
            "packed IE op={op:#x} {a:#x} {b:#x}"
        );
    }

    // cvttss2si on NaN/overflow -> INT_MIN + IE; comiss vs ucomiss on QNaN.
    let mut c = case(&[0xf3, 0x0f, 0x2c, 0xc0]); // cvttss2si eax, xmm0
    c.xmm[0] = qnan as u128;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RAX], 0x8000_0000);
    assert_eq!(s.mxcsr & 1, 1);

    let mut c = case(&[0x0f, 0x2e, 0xc1]); // ucomiss xmm0, xmm1
    c.xmm[0] = qnan as u128;
    c.xmm[1] = one as u128;
    let s = f.run(&c).unwrap();
    assert_eq!(s.rflags & 0x8d5, 0x45); // ZF|PF|CF
    assert_eq!(s.mxcsr & 1, 0);

    let mut c = case(&[0x0f, 0x2f, 0xc1]); // comiss xmm0, xmm1
    c.xmm[0] = qnan as u128;
    c.xmm[1] = one as u128;
    let s = f.run(&c).unwrap();
    assert_eq!(s.rflags & 0x8d5, 0x45);
    assert_eq!(s.mxcsr & 1, 1);
}

#[test]
fn xm_unmasked_sse_exceptions() {
    use armor_core::{Features, mxcsr_masks_of};
    let f32x = |v: f32| v.to_bits() as u128;
    let denorm: u128 = 0x0000_0001; // smallest positive f32 subnormal
    let qnan: u128 = 0x7fc0_0001;
    let snan: u128 = 0x7f80_0001;
    let guard_hi: u128 = 0x1122_3344_5566_7788_99aa_bbccu128 << 32;

    for features in [Features::MODERN, Features::BASELINE] {
        let run_xm = |code: &[u8], mxcsr: u32, x0: u128, x1: u128, rax: u64, rflags: u64| {
            let opts = Options {
                features,
                mxcsr_masks: mxcsr_masks_of(mxcsr),
                ..Options::default()
            };
            let (_g, mut f) = armor_with(opts);
            let mut c = case(code);
            c.mxcsr = mxcsr;
            c.xmm[0] = x0;
            c.xmm[1] = x1;
            c.gpr[RAX] = rax;
            c.rflags = rflags;
            run_stop(&mut f, &c)
        };

        // 1. IE unmasked (IM=0, mxcsr=0x1f00): divss 0/0, sqrtss -1, minss 1/QNaN, cvtss2si NaN.
        for &(code, x0, x1) in &[
            (
                &[0xf3, 0x0f, 0x5e, 0xc1][..],
                guard_hi | f32x(0.0),
                f32x(0.0),
            ),
            (
                &[0xf3, 0x0f, 0x51, 0xc1][..],
                guard_hi | f32x(7.0),
                f32x(-1.0),
            ),
            (&[0xf3, 0x0f, 0x5d, 0xc1][..], guard_hi | f32x(1.0), qnan),
        ] {
            let (stop, st) = run_xm(code, 0x1f00, x0, x1, 0, 2);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::SimdFp,
                    rip: CODE_BASE
                },
                "{features:?} IE {code:02x?}"
            );
            assert_eq!(st.mxcsr & 0x3f, 0x01, "IE flag");
            assert_eq!(st.xmm[0], x0, "xmm0 must be unchanged on #XM");
        }
        // cvtss2si eax, xmm0 on NaN with IM=0 -> GPR untouched.
        let (stop, st) = run_xm(&[0xf3, 0x0f, 0x2d, 0xc0], 0x1f00, qnan, 0, 0x1234_5678, 2);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x01);
        assert_eq!(st.gpr[RAX], 0x1234_5678);

        // 2. DE unmasked (DM=0, mxcsr=0x1e80): addss denorm, 1.0 traps with DE only (PE suppressed).
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x58, 0xc1],
            0x1e80,
            guard_hi | denorm,
            f32x(1.0),
            0,
            2,
        );
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(
            st.mxcsr & 0x3f,
            0x02,
            "DE only (PE suppressed by pre-comp fault)"
        );
        assert_eq!(st.xmm[0], guard_hi | denorm);
        // With DAZ=1 (mxcsr=0x1ec0), DM=0 does NOT trap.
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x58, 0xc1],
            0x1ec0,
            guard_hi | denorm,
            f32x(1.0),
            0,
            2,
        );
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.mxcsr & 0x02, 0);

        // 3. ZM=0 (0x1d80): divss 1.0, 0.0 -> ZE, xmm0 untouched.
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x5e, 0xc1],
            0x1d80,
            guard_hi | f32x(1.0),
            f32x(0.0),
            0,
            2,
        );
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x04);
        assert_eq!(st.xmm[0], guard_hi | f32x(1.0));

        // 4. OM=0 (0x1b80): mulss MAX, 2.0 -> OE (PE suppressed on scalar), xmm0 untouched.
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x59, 0xc1],
            0x1b80,
            guard_hi | f32x(f32::MAX),
            f32x(2.0),
            0,
            2,
        );
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x08);
        assert_eq!(st.xmm[0], guard_hi | f32x(f32::MAX));

        // 5. UM=0 (0x1780): mulss 1e-30, 1e-30 -> UE (PE suppressed on scalar), xmm0 untouched.
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x59, 0xc1],
            0x1780,
            guard_hi | f32x(1e-30),
            f32x(1e-30),
            0,
            2,
        );
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x10);
        assert_eq!(st.xmm[0], guard_hi | f32x(1e-30));

        // 6. PM=0 (0x0f80): divss 1/3 -> PE; pre-existing PE with exact 1+2 does NOT trap!
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x5e, 0xc1],
            0x0f80,
            guard_hi | f32x(1.0),
            f32x(3.0),
            0,
            2,
        );
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x20);
        assert_eq!(st.xmm[0], guard_hi | f32x(1.0));

        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x58, 0xc1],
            0x0fa0, // PM=0, PE=1 already sticky before the op
            guard_hi | f32x(1.0),
            f32x(2.0),
            0,
            2,
        );
        assert_eq!(stop, Stop::Done, "sticky PE must not cause spurious #XM");
        assert_eq!(st.xmm[0], guard_hi | f32x(3.0));

        // Masked PE in inst 1 followed by exact inst 2 with ZM=0 (0x1d80): no trap, PE recorded.
        let (stop, st) = run_xm(
            &[0xf3, 0x0f, 0x5e, 0xc1, 0xf3, 0x0f, 0x58, 0xc1], // divss; addss
            0x1d80,
            f32x(1.0),
            f32x(3.0),
            0,
            2,
        );
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.mxcsr & 0x3f, 0x20);

        // ROUNDSS with suppress-PE bit (imm=8) does not trap when PM=0; imm=0 does.
        let (stop, st) = run_xm(
            &[0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x08],
            0x0f80,
            guard_hi,
            f32x(1.5),
            0,
            2,
        );
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.xmm[0], guard_hi | f32x(2.0));
        assert_eq!(st.mxcsr & 0x20, 0);

        let (stop, st) = run_xm(
            &[0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x00],
            0x0f80,
            guard_hi,
            f32x(1.5),
            0,
            2,
        );
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x20);
        assert_eq!(st.xmm[0], guard_hi);

        // RCPSS/RSQRTSS never raise #XM even with all 6 exceptions unmasked (0x0000).
        let (stop, st) = run_xm(&[0xf3, 0x0f, 0x53, 0xc1], 0x0000, guard_hi, f32x(0.0), 0, 2);
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.mxcsr & 0x3f, 0);

        // COMISS / UCOMISS with IM=0: preserve pre-instruction RFLAGS on trap.
        // ucomiss QNaN is quiet (no trap); ucomiss SNaN traps and keeps entry flags (AF|CF = 0x13).
        let (stop, st) = run_xm(&[0x0f, 0x2e, 0xc1], 0x1f00, qnan, f32x(1.0), 0, 0x13);
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.rflags & 0x8d5, 0x45);
        let (stop, st) = run_xm(&[0x0f, 0x2e, 0xc1], 0x1f00, snan, f32x(1.0), 0, 0x13);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(
            st.rflags & 0x8d5,
            0x13 & 0x8d5,
            "RFLAGS must be untouched on #XM"
        );
        let (stop, st) = run_xm(&[0x0f, 0x2f, 0xc1], 0x1f00, qnan, f32x(1.0), 0, 0x85);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.rflags & 0x8d5, 0x85 & 0x8d5);

        // Packed DIVPS with lane 1 dividing by zero (ZM=0): all 4 lanes untouched.
        let p0 = f32x(1.0) | (f32x(2.0) << 32) | (f32x(3.0) << 64) | (f32x(4.0) << 96);
        let p1 = f32x(2.0) | (f32x(0.0) << 32) | (f32x(1.0) << 64) | (f32x(2.0) << 96);
        let (stop, st) = run_xm(&[0x0f, 0x5e, 0xc1], 0x1d80, p0, p1, 0, 2);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x04);
        assert_eq!(st.xmm[0], p0);

        // DPPS: inactive lane with SNaN does not trap; active lane with 0*Inf traps with xmm0 intact.
        let d0 = f32x(2.0) | (f32x(0.0) << 32);
        let d1 = f32x(3.0) | (f32x(f32::INFINITY) << 32);
        let (stop, st) = run_xm(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0x1f], 0x1f00, d0, d1, 0, 2);
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.xmm[0] as u32, 6.0f32.to_bits());
        let (stop, st) = run_xm(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0xff], 0x1f00, d0, d1, 0, 2);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE
            }
        );
        assert_eq!(st.mxcsr & 0x3f, 0x01);
        assert_eq!(st.xmm[0], d0);
    }
}

#[test]
fn cache_switches_mxcsr_masks_dynamically_across_ldmxcsr() {
    use armor_core::Features;
    // One shared Cache with default Options (mxcsr_masks = 0x3f):
    // 0: ldmxcsr [rdi]       (0f ae 17)
    // 3: call +4 (to divfn)  (e8 04 00 00 00)
    // 8: nop; jmp end (+6)   (90 eb 06)
    // 11: nop                (90)
    // 12 (divfn): divss xmm0, xmm1 (f3 0f 5e c1); ret (c3)
    // 17 (end)
    let code: [u8; 17] = [
        0x0f, 0xae, 0x13, // ldmxcsr [rbx]
        0xe8, 0x04, 0x00, 0x00, 0x00, // call divfn (12)
        0x90, 0xeb, 0x06, 0x90, // nop; jmp end (17); nop
        0xf3, 0x0f, 0x5e, 0xc1, 0xc3, // divss xmm0, xmm1; ret
    ];
    let f32x = |v: f32| v.to_bits() as u128;
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        let run_once = |f: &mut Armor, mx_mem: u32, init_mx: u32| {
            let mut c = case(&code);
            c.mxcsr = init_mx;
            c.gpr[RBX] = MEM_BASE + 0x200;
            c.mem[0x200..0x204].copy_from_slice(&mx_mem.to_le_bytes());
            c.xmm[0] = f32x(1.0);
            c.xmm[1] = f32x(0.0);
            run_stop(f, &c)
        };
        // 1. All masked (0x1f80): compiles & caches divfn in L2/L1/RAS, produces +Inf + ZE.
        let (stop, st) = run_once(&mut f, 0x1f80, 0x1f80);
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.xmm[0] as u32, f32::INFINITY.to_bits());
        assert_eq!(st.mxcsr & 0x3f, 0x04);
        // Run a second time so all masked sites (call/ret/jmp) are warmed and linked.
        let (stop, st) = run_once(&mut f, 0x1f80, 0x1f80);
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.xmm[0] as u32, f32::INFINITY.to_bits());

        // 2. Unmask ZM (0x1d80) via LDMXCSR inside the SAME Cache: must NOT follow a
        //    direct link / L1 / RAS into the 0x3f region, must trap #XM at divfn!
        let (stop, st) = run_once(&mut f, 0x1d80, 0x1f80);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::SimdFp,
                rip: CODE_BASE + 12,
            },
            "{features:?}"
        );
        assert_eq!(st.mxcsr & 0x3f, 0x04);
        assert_eq!(st.xmm[0], f32x(1.0), "xmm0 must stay untouched on #XM");

        // 3. Re-mask via LDMXCSR (0x1f80) starting from unmasked state: returns to fast path.
        let (stop, st) = run_once(&mut f, 0x1f80, 0x1d80);
        assert_eq!(stop, Stop::Done);
        assert_eq!(st.xmm[0] as u32, f32::INFINITY.to_bits());
        assert_eq!(st.mxcsr & 0x3f, 0x04);
    }
}

/// `runtime.md` §1 I2: hardware `SP` at every faulting instruction (both
/// `SIGSEGV` and resumable `SIGBUS`) must be `<= guest RSP` so values written
/// below the entry `SP` (pushed regs, stack locals, GS cookies) sit above
/// hardware `SP` and cannot be clobbered by a zero-redzone exception frame.
#[test]
fn hardware_sp_is_materialised_before_faults_after_stack_alloc() {
    use core::sync::atomic::Ordering::Relaxed;
    let (_g, mut f) = armor();
    const RDX: usize = 2;
    const RSI: usize = 6;
    const RSP: usize = 4;

    // 1. Unmapped read right after `push rbx; sub rsp, 0x80; mov [rsp], rax; mov [rsp+0x78], rdx`
    //    in the SAME region: hardware SP at the fault PC must be <= guest RSP (rsp0 - 0x88).
    let code_segv = [
        0x53, // push rbx
        0x48, 0x81, 0xec, 0x80, 0x00, 0x00, 0x00, // sub rsp, 0x80
        0x48, 0x89, 0x04, 0x24, // mov [rsp], rax
        0x48, 0x89, 0x54, 0x24, 0x78, // mov [rsp+0x78], rdx
        0x48, 0x8b, 0x0c, 0x25, 0x00, 0x00, 0x00, 0x00, // mov rcx, [0] (faults!)
    ];
    let mut c = case(&code_segv);
    let rsp0 = c.gpr[RSP];
    let want_rsp = rsp0 - 0x88;
    c.gpr[RAX] = 0x1111_2222_3333_4444;
    c.gpr[RBX] = 0x5555_6666_7777_8888;
    c.gpr[RDX] = 0x9999_aaaa_bbbb_cccc;
    fault::LAST_FAULT_SP.store(0, Relaxed);
    let e = f.run(&c).unwrap_err();
    let hw_sp = fault::LAST_FAULT_SP.load(Relaxed);
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE + 17)));
    let st = e.state.expect("exact fault state");
    assert_eq!(st.gpr[RSP], want_rsp);
    assert!(
        hw_sp != 0 && hw_sp <= want_rsp,
        "I2 violated on SIGSEGV: hw_sp={hw_sp:#x} > guest_rsp={want_rsp:#x}"
    );
    let read64 = |mem: &[u8], addr: u64| {
        let o = (addr - MEM_BASE) as usize;
        u64::from_le_bytes(mem[o..o + 8].try_into().unwrap())
    };
    assert_eq!(read64(&st.mem, want_rsp), c.gpr[RAX]);
    assert_eq!(read64(&st.mem, want_rsp + 0x78), c.gpr[RDX]);
    assert_eq!(read64(&st.mem, rsp0 - 8), c.gpr[RBX]);

    // 2. Resumable SIGBUS (16B-crossing load) right after `push rbx; sub rsp, 0x80`
    //    (the DOGWALK / Hero's Hour crash pattern): hw SP must be <= guest RSP.
    let code_sigbus = [
        0x53, // push rbx
        0x48, 0x81, 0xec, 0x80, 0x00, 0x00, 0x00, // sub rsp, 0x80
        0x48, 0x89, 0x04, 0x24, // mov [rsp], rax
        0x48, 0x89, 0x54, 0x24, 0x78, // mov [rsp+0x78], rdx
        0x48, 0x8b, 0x4e, 0x0d, // mov rcx, [rsi+13] (SIGBUS)
    ];
    let mut c2 = case(&code_sigbus);
    c2.gpr[RAX] = 0xaaaa_bbbb_cccc_dddd;
    c2.gpr[RBX] = 0x1234_5678_9abc_def0;
    c2.gpr[RDX] = 0xfedc_ba98_7654_3210;
    c2.gpr[RSI] = MEM_BASE;
    c2.mem[13..21].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
    fault::LAST_FAULT_SP.store(0, Relaxed);
    let n0 = fault::EMULATED.load(Relaxed);
    let s2 = f.run(&c2).unwrap();
    let hw_sp = fault::LAST_FAULT_SP.load(Relaxed);
    assert_eq!(fault::EMULATED.load(Relaxed), n0 + 1);
    assert_eq!(s2.gpr[RCX], 0x0102_0304_0506_0708);
    assert_eq!(s2.gpr[RSP], want_rsp);
    assert!(
        hw_sp != 0 && hw_sp <= want_rsp,
        "I2 violated on SIGBUS: hw_sp={hw_sp:#x} > guest_rsp={want_rsp:#x}"
    );
    assert_eq!(read64(&s2.mem, want_rsp), c2.gpr[RAX]);
    assert_eq!(read64(&s2.mem, want_rsp + 0x78), c2.gpr[RDX]);
    assert_eq!(read64(&s2.mem, rsp0 - 8), c2.gpr[RBX]);

    // 3. `and rsp, -16`, `mov rsp, rdx`, and large `add rsp, 0x2000` (> 4 KiB lag)
    //    must all resync hardware SP before a subsequent fault.
    for (code, setup_rsp, want_guest_rsp) in [
        // and rsp, -16; mov rcx, [0]
        (
            &[0x48, 0x83, 0xe4, 0xf0, 0x48, 0x8b, 0x0c, 0x25, 0, 0, 0, 0][..],
            MEM_BASE + 0x1808,
            MEM_BASE + 0x1800,
        ),
        // mov rsp, rdx; mov rcx, [0]
        (
            &[0x48, 0x89, 0xd4, 0x48, 0x8b, 0x0c, 0x25, 0, 0, 0, 0][..],
            MEM_BASE + 0x1800,
            MEM_BASE + 0x1400,
        ),
        // add rsp, 0x2000; mov rcx, [0] (increment > 4 KiB must resync)
        (
            &[
                0x48, 0x81, 0xc4, 0x00, 0x20, 0x00, 0x00, 0x48, 0x8b, 0x0c, 0x25, 0, 0, 0, 0,
            ][..],
            MEM_BASE + 0x1000,
            MEM_BASE + 0x3000,
        ),
    ] {
        let mut c3 = case(code);
        c3.gpr[RSP] = setup_rsp;
        c3.gpr[RDX] = MEM_BASE + 0x1400;
        fault::LAST_FAULT_SP.store(0, Relaxed);
        let e3 = f.run(&c3).unwrap_err();
        let hw_sp = fault::LAST_FAULT_SP.load(Relaxed);
        assert_eq!(e3.kind, FaultKind::Access);
        assert_eq!(e3.state.as_ref().unwrap().gpr[RSP], want_guest_rsp);
        assert_eq!(hw_sp, want_guest_rsp, "code={code:02x?}");
    }

    // 4. `push rbx` faulting on an unmapped stack: hw SP was lowered before the
    //    store, and the recovery stub restores exact pre-instruction RSP!
    let mut c4 = case(&[0x53]); // push rbx
    c4.gpr[RSP] = 0x1000; // unmapped
    fault::LAST_FAULT_SP.store(0, Relaxed);
    let e4 = f.run(&c4).unwrap_err();
    assert_eq!(fault::LAST_FAULT_SP.load(Relaxed), 0x0ff8);
    assert_eq!((e4.kind, e4.rip), (FaultKind::Access, Some(CODE_BASE)));
    assert_eq!(e4.state.expect("exact fault state").gpr[RSP], 0x1000);
}

#[test]
fn cet_rdssp_and_endbr_execute_as_nops() {
    let (_g, mut f) = armor();
    // rdsspq rax (Stardew Valley coreclr.dll+0x1d622d), rdsspd eax, endbr64, endbr32
    let code = [
        0xf3, 0x48, 0x0f, 0x1e, 0xc8, // rdsspq rax
        0xf3, 0x0f, 0x1e, 0xc8, // rdsspd eax (must NOT zero-extend rax!)
        0xf3, 0x0f, 0x1e, 0xfa, // endbr64
        0xf3, 0x0f, 0x1e, 0xfb, // endbr32
    ];
    let mut c = case(&code);
    c.gpr[RAX] = 0xdead_beef_cafe_babe;
    c.rflags = 0x855;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RAX], 0xdead_beef_cafe_babe);
    assert_eq!(s.rflags & 0x8d5, 0x855 & 0x8d5);
}

fn read_u16(mem: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(mem[off..off + 2].try_into().unwrap())
}

fn read_u32(mem: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(mem[off..off + 4].try_into().unwrap())
}

fn read_u64(mem: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(mem[off..off + 8].try_into().unwrap())
}

fn read_f64(mem: &[u8], off: usize) -> f64 {
    f64::from_bits(read_u64(mem, off))
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a == 0.0 && b == 0.0 {
        return if a.to_bits() == b.to_bits() { 0 } else { 1 };
    }
    if a.is_sign_negative() != b.is_sign_negative() {
        return u64::MAX;
    }
    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn x87_control_and_status_words() {
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. Exact Mono/MSVC setjmp sequence: `fnstcw [rcx+0x5c]` (d9 79 5c)
    let mut c = case(&[0xd9, 0x79, 0x5c]);
    c.gpr[RCX] = MEM_BASE + 0x100;
    let s = f.run(&c).unwrap();
    assert_eq!(read_u16(&s.mem, 0x15c), 0x037f);

    // 2. fldcw -> fnstcw -> fld1 -> fnstsw ax -> fstsw [rbx+4] -> fnclex -> fninit -> fnstcw/fnstsw
    //    Includes `wait` (9b) and `fnop` (d9 d0).
    let code = [
        0xdb, 0xe3, // fninit
        0x9b, // wait
        0xd9, 0xd0, // fnop
        0xd9, 0x2b, // fldcw [rbx] (load 0x0f7f)
        0xd9, 0x7b, 0x02, // fnstcw [rbx+2]
        0xd9, 0xe8, // fld1 (TOP -> 7)
        0xd9, 0xe4, // ftst (C3=0,C2=0,C0=0 for 1.0 > 0)
        0xdf, 0xe0, // fnstsw ax (must preserve upper 48 bits of rax!)
        0x9b, 0xdd, 0x7b, 0x04, // fstsw [rbx+4]
        0x9b, 0xdb, 0xe2, // fclex
        0xdd, 0x7b, 0x06, // fnstsw [rbx+6] (TOP & C-bits kept)
        0x9b, 0xdb, 0xe3, // finit
        0xd9, 0x7b, 0x08, // fnstcw [rbx+8] (back to 0x037f)
        0xdd, 0x7b, 0x0a, // fnstsw [rbx+10] (back to 0x0000)
    ];
    let mut c = case(&code);
    c.gpr[RAX] = 0x1234_5678_9abc_ffff;
    c.gpr[RBX] = MEM_BASE + 0x200;
    c.mem[0x200..0x202].copy_from_slice(&0x0f7fu16.to_le_bytes());
    let sf = f.run(&c).unwrap();
    let sr = ros.run(&c).unwrap();
    assert_eq!(sf.gpr[RAX], sr.gpr[RAX]);
    assert_eq!(sf.gpr[RAX] >> 16, 0x1234_5678_9abc);
    assert_eq!(read_u16(&sf.mem, 0x202), 0x0f7f);
    assert_eq!(read_u16(&sf.mem, 0x204), read_u16(&sr.mem, 0x204));
    assert_eq!(read_u16(&sf.mem, 0x206), read_u16(&sr.mem, 0x206));
    assert_eq!(read_u16(&sf.mem, 0x208), 0x037f);
    assert_eq!(read_u16(&sf.mem, 0x20a), 0x0000);
}

#[test]
fn x87_loads_stores_and_binary80_roundtrips() {
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // Test m32fp, m64fp, m80fp round-trips (including McOsu's `fld qword; fstp tbyte`),
    // `fld st(i)`, `fst st(i)`, `fstp st(0)`, and special values (-0, subnormals, Inf, NaN).
    let vals: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -42.375,
        core::f64::consts::PI,
        1e-310, // subnormal
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0001),
    ];
    let code = [
        0xdb, 0xe3, // fninit
        0xdd, 0x03, // fld qword [rbx]
        0xd9, 0xc0, // fld st(0) (duplicate)
        0xdb, 0x7b, 0x10, // fstp tbyte [rbx+0x10] (McOsu pattern)
        0xd9, 0x5b, 0x20, // fstp dword [rbx+0x20]
        0xdb, 0x6b, 0x10, // fld tbyte [rbx+0x10] (reload m80fp via X87Assist)
        0xdd, 0x5b, 0x28, // fstp qword [rbx+0x28]
        0xd9, 0x43, 0x20, // fld dword [rbx+0x20]
        0xdd, 0xd1, // fst st(1)
        0xdd, 0xd8, // fstp st(0)
        0xdd, 0x5b, 0x30, // fstp qword [rbx+0x30]
    ];
    for &v in vals {
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&v.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_eq!(
            &sf.mem[0x110..0x11a],
            &sr.mem[0x110..0x11a],
            "m80fp bytes mismatch for {v:e} ({:#018x})",
            v.to_bits()
        );
        assert_eq!(
            read_u32(&sf.mem, 0x120),
            read_u32(&sr.mem, 0x120),
            "m32fp mismatch for {v:e}"
        );
        assert_eq!(
            read_u64(&sf.mem, 0x128),
            read_u64(&sr.mem, 0x128),
            "m80->m64 roundtrip mismatch for {v:e}"
        );
        assert_eq!(
            read_u64(&sf.mem, 0x130),
            read_u64(&sr.mem, 0x130),
            "m32->m64 mismatch for {v:e}"
        );
    }

    // DOGWALK pattern: `fld dword [rsp+0xc]; fsincos; fstp qword [rbx]; fstp qword [rbx+8]`
    let dogwalk = [
        0xdb, 0xe3, // fninit
        0xd9, 0x44, 0x24, 0x0c, // fld dword [rsp+0xc]
        0xd9, 0xfb, // fsincos (ST(0)=cos, ST(1)=sin)
        0xdd, 0x1b, // fstp qword [rbx] (cos)
        0xdd, 0x5b, 0x08, // fstp qword [rbx+8] (sin)
    ];
    let mut c = case(&dogwalk);
    c.gpr[RBX] = MEM_BASE + 0x100;
    let rsp_off = (c.gpr[4] - MEM_BASE) as usize;
    c.mem[rsp_off + 0xc..rsp_off + 0x10].copy_from_slice(&1.25f32.to_bits().to_le_bytes());
    let sf = f.run(&c).unwrap();
    let sr = ros.run(&c).unwrap();
    assert!(ulp_diff_f64(read_f64(&sf.mem, 0x100), read_f64(&sr.mem, 0x100)) <= 2);
    assert!(ulp_diff_f64(read_f64(&sf.mem, 0x108), read_f64(&sr.mem, 0x108)) <= 2);
}

#[test]
fn x87_integers_and_rounding_modes_preserve_mxcsr() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // Run on BOTH MODERN (afp: true) and BASELINE (afp: false)!
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        // 1. fild m16/m32/m64 -> fstp qword
        let code_fild = [
            0xdb, 0xe3, // fninit
            0xdf, 0x03, // fild word [rbx]
            0xdd, 0x5b, 0x20, // fstp qword [rbx+0x20]
            0xdb, 0x43, 0x04, // fild dword [rbx+4]
            0xdd, 0x5b, 0x28, // fstp qword [rbx+0x28]
            0xdf, 0x6b, 0x08, // fild qword [rbx+8]
            0xdd, 0x5b, 0x30, // fstp qword [rbx+0x30]
        ];
        let mut c = case(&code_fild);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x102].copy_from_slice(&(-12345i16).to_le_bytes());
        c.mem[0x104..0x108].copy_from_slice(&(-1_234_567_890i32).to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&(-9_007_199_254_740_991i64).to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_eq!(&sf.mem[0x120..0x138], &sr.mem[0x120..0x138]);

        // 2. fist / fistp / fisttp (m16, m32, m64) across all 4 FCW rounding modes
        //    with MXCSR set to FTZ|DAZ|RC=RZ (0xdf80) and 0 status flags:
        //    x87 must obey FCW.RC (not MXCSR.RC), handle subnormals, and NEVER pollute MXCSR!
        let code_fist = [
            0xdb, 0xe3, // fninit
            0xd9, 0x2b, // fldcw [rbx] (sets FCW.RC)
            0xdd, 0x43, 0x08, // fld qword [rbx+8]
            0xdf, 0x53, 0x10, // fist word [rbx+0x10]
            0xdb, 0x53, 0x14, // fist dword [rbx+0x14]
            0xdf, 0x7b, 0x18, // fistp qword [rbx+0x18]
            0xdd, 0x43, 0x08, // fld qword [rbx+8]
            0xdf, 0x4b, 0x20, // fisttp word [rbx+0x20]
            0xdd, 0x43, 0x08, // fld qword [rbx+8]
            0xdb, 0x4b, 0x24, // fisttp dword [rbx+0x24]
            0xdd, 0x43, 0x08, // fld qword [rbx+8]
            0xdd, 0x4b, 0x28, // fisttp qword [rbx+0x28]
            // Also run inexact division + subnormal addition to prove MXCSR stays clean:
            0xd9, 0xe8, // fld1
            0xdc, 0x73, 0x30, // fdiv qword [rbx+0x30] (1.0 / 3.0 -> PE in FPSR if unisolated)
            0xdc, 0x43, 0x38, // fadd qword [rbx+0x38] (+ subnormal -> DE if unisolated)
            0xdd, 0x5b, 0x40, // fstp qword [rbx+0x40]
        ];
        let inputs: &[f64] = &[1.5, 2.5, -1.5, -2.5, 40000.0, -40000.0, 1e20, f64::NAN];
        for rc in 0u16..4 {
            let fcw = 0x037f | (rc << 10);
            for &x in inputs {
                let mut c = case(&code_fist);
                c.mxcsr = 0xdf80; // FTZ|DAZ|RC=RZ, sticky flags = 0
                c.gpr[RBX] = MEM_BASE + 0x100;
                c.mem[0x100..0x102].copy_from_slice(&fcw.to_le_bytes());
                c.mem[0x108..0x110].copy_from_slice(&x.to_bits().to_le_bytes());
                c.mem[0x130..0x138].copy_from_slice(&3.0f64.to_bits().to_le_bytes());
                c.mem[0x138..0x140].copy_from_slice(&1e-310f64.to_bits().to_le_bytes());
                let sf = f.run(&c).unwrap();
                let sr = ros.run(&c).unwrap();
                assert_eq!(
                    sf.mxcsr, 0xdf80,
                    "x87 polluted MXCSR! afp={} rc={rc} x={x}",
                    features.afp
                );
                assert_eq!(
                    read_u16(&sf.mem, 0x110),
                    read_u16(&sr.mem, 0x110),
                    "fist m16 mismatch afp={} rc={rc} x={x}",
                    features.afp
                );
                assert_eq!(
                    read_u32(&sf.mem, 0x114),
                    read_u32(&sr.mem, 0x114),
                    "fist m32 mismatch afp={} rc={rc} x={x}",
                    features.afp
                );
                assert_eq!(
                    read_u64(&sf.mem, 0x118),
                    read_u64(&sr.mem, 0x118),
                    "fistp m64 mismatch afp={} rc={rc} x={x}",
                    features.afp
                );
                assert_eq!(
                    read_u16(&sf.mem, 0x120),
                    read_u16(&sr.mem, 0x120),
                    "fisttp m16 mismatch afp={} rc={rc} x={x}",
                    features.afp
                );
                assert_eq!(
                    read_u32(&sf.mem, 0x124),
                    read_u32(&sr.mem, 0x124),
                    "fisttp m32 mismatch afp={} rc={rc} x={x}",
                    features.afp
                );
                assert_eq!(
                    read_u64(&sf.mem, 0x128),
                    read_u64(&sr.mem, 0x128),
                    "fisttp m64 mismatch afp={} rc={rc} x={x}",
                    features.afp
                );
            }
        }
    }
}

/// `fild m64` → `fistp m64` keeps all 64 bits (x87 registers hold 64-bit
/// mantissas; Armor's `f64` slots only 53): Inno Setup / FastCode `Move`,
/// GCC i686 `__atomic_*_8`, .NET 64-bit volatile reads on x86.
#[test]
fn x87_fild_fistp_m64_is_lossless_like_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let (_g, mut f) = armor();
    let values: [i64; 6] = [
        i64::MAX,
        i64::MIN,
        0x1234_5678_9abc_def1,
        -0x1234_5678_9abc_def1,
        (1 << 53) + 1,
        -1,
    ];
    #[rustfmt::skip]
    let code = [
        0xdb, 0xe3,             // fninit
        0xdf, 0x2b,             // fild qword [rbx]          a
        0xdf, 0x7b, 0x40,       // fistp qword [rbx+0x40]    a
        0xdf, 0x2b,             // fild qword [rbx]          a
        0xdf, 0x6b, 0x08,       // fild qword [rbx+8]        b
        0xd9, 0xc9,             // fxch st1                  st0 = a, st1 = b
        0xdf, 0x7b, 0x48,       // fistp qword [rbx+0x48]    a
        0xdf, 0x7b, 0x50,       // fistp qword [rbx+0x50]    b
        0xdf, 0x2b,             // fild qword [rbx]          a
        0xd9, 0xc0,             // fld st0                   a, a
        0xdd, 0x4b, 0x58,       // fisttp qword [rbx+0x58]   a
        0xdf, 0x7b, 0x60,       // fistp qword [rbx+0x60]    a
        // Delphi 9..16-byte Move: fild; fild; fistp; fistp (LIFO).
        0xdf, 0x2b,             // fild qword [rbx]
        0xdf, 0x6b, 0x08,       // fild qword [rbx+8]
        0xdf, 0x7b, 0x70,       // fistp qword [rbx+0x70]    b
        0xdf, 0x7b, 0x68,       // fistp qword [rbx+0x68]    a
    ];
    for (k, &a) in values.iter().enumerate() {
        let b = values[(k + 1) % values.len()];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&a.to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&b.to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        let got = |s: &State, off: usize| read_u64(&s.mem, 0x100 + off) as i64;
        for (off, want) in [
            (0x40, a),
            (0x48, a),
            (0x50, b),
            (0x58, a),
            (0x60, a),
            (0x68, a),
            (0x70, b),
        ] {
            assert_eq!(got(&sr, off), want, "rosetta +{off:#x} a={a:#x} b={b:#x}");
            assert_eq!(got(&sf, off), want, "armor +{off:#x} a={a:#x} b={b:#x}");
        }
    }
}

/// The shadow dies once the slot gets a new value: Armor then stores its
/// reduced-precision result (never the stale integer).
#[test]
fn x87_int64_shadow_is_dropped_by_arithmetic_and_m64fp_round_trips() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let (_g, mut f) = armor();
    let a: i64 = (1 << 62) + 1; // rounds to 2^62 in an f64
    #[rustfmt::skip]
    let code = [
        0xdb, 0xe3,             // fninit
        0xdf, 0x2b,             // fild qword [rbx]          a
        0xdc, 0x43, 0x10,       // fadd qword [rbx+0x10]     a + 1.0
        0xdf, 0x7b, 0x40,       // fistp qword [rbx+0x40]
        0xdf, 0x2b,             // fild qword [rbx]          a
        0xdd, 0x5b, 0x18,       // fstp qword [rbx+0x18]     (double)a
        0xdd, 0x43, 0x18,       // fld qword [rbx+0x18]
        0xdf, 0x7b, 0x48,       // fistp qword [rbx+0x48]    (int64)(double)a
    ];
    let mut c = case(&code);
    c.gpr[RBX] = MEM_BASE + 0x100;
    c.mem[0x100..0x108].copy_from_slice(&a.to_le_bytes());
    c.mem[0x110..0x118].copy_from_slice(&1.0f64.to_bits().to_le_bytes());
    let sf = f.run(&c).unwrap();
    let sr = ros.run(&c).unwrap();
    // Reduced precision: (a as f64 + 1.0) == 2^62; never the stale a.
    assert_eq!(read_u64(&sf.mem, 0x140) as i64, 1 << 62);
    // A double round trip rounds on real x87 too: both agree.
    assert_eq!(read_u64(&sr.mem, 0x148) as i64, 1 << 62);
    assert_eq!(read_u64(&sf.mem, 0x148), read_u64(&sr.mem, 0x148));
}

#[test]
fn x87_constants_stack_and_arithmetic_match_rosetta() {
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. All 7 constants + fxch + fchs + fabs + fsqrt + frndint + fdecstp/fincstp/ffree
    let code_const = [
        0xdb, 0xe3, // fninit
        0xd9, 0xee, 0xdd, 0x5b, 0x00, // fldz; fstp [rbx+0x00]
        0xd9, 0xe8, 0xdd, 0x5b, 0x08, // fld1; fstp [rbx+0x08]
        0xd9, 0xeb, 0xdd, 0x5b, 0x10, // fldpi; fstp [rbx+0x10]
        0xd9, 0xe9, 0xdd, 0x5b, 0x18, // fldl2t; fstp [rbx+0x18]
        0xd9, 0xea, 0xdd, 0x5b, 0x20, // fldl2e; fstp [rbx+0x20]
        0xd9, 0xec, 0xdd, 0x5b, 0x28, // fldlg2; fstp [rbx+0x28]
        0xd9, 0xed, 0xdd, 0x5b, 0x30, // fldln2; fstp [rbx+0x30]
        // fxch, fchs, fabs, fsqrt, frndint:
        0xd9, 0xeb, // fldpi
        0xd9, 0xe0, // fchs (-pi)
        0xd9, 0xfc, // frndint (-3.0)
        0xd9, 0xe1, // fabs (+3.0)
        0xd9, 0xfa, // fsqrt (sqrt(3))
        0xd9, 0xe8, // fld1 (ST0=1, ST1=sqrt(3))
        0xd9, 0xc9, // fxch st(1) (ST0=sqrt(3), ST1=1)
        0xdd, 0x5b, 0x38, // fstp [rbx+0x38] (sqrt(3))
        0xdd, 0x5b, 0x40, // fstp [rbx+0x40] (1.0)
        // fdecstp / fincstp / ffree:
        0xd9, 0xe8, // fld1 (TOP=7)
        0xd9, 0xf6, // fdecstp (TOP=6)
        0xd9, 0xf7, // fincstp (TOP=7)
        0xdd, 0xc1, // ffree st(1)
        0xdf, 0xe0, // fnstsw ax
        0xdd, 0x5b, 0x48, // fstp [rbx+0x48] (1.0)
    ];
    let mut c = case(&code_const);
    c.gpr[RBX] = MEM_BASE + 0x100;
    let sf = f.run(&c).unwrap();
    let sr = ros.run(&c).unwrap();
    for k in 0..10usize {
        let vf = read_f64(&sf.mem, 0x100 + 8 * k);
        let vr = read_f64(&sr.mem, 0x100 + 8 * k);
        assert!(
            ulp_diff_f64(vf, vr) <= 1,
            "const/unary slot {k}: armor={vf:e} rosetta={vr:e}"
        );
    }
    assert_eq!(sf.gpr[RAX] & 0x3800, sr.gpr[RAX] & 0x3800);

    // 2. Verify ALL 6 encodings of FSUB/FSUBR and ALL 6 encodings of FDIV/FDIVR
    //    (Intel vs AT&T trap!) directly against Rosetta with asymmetric operands 10.0 & 4.0.
    //    Each pushes 10.0 (ST1) then 4.0 (ST0), runs the 2-byte op, and stores ST(0) and ST(1).
    let sub_div_ops: &[(&str, [u8; 2], bool)] = &[
        ("D8 E1 fsub st0, st1", [0xd8, 0xe1], false),
        ("D8 E9 fsubr st0, st1", [0xd8, 0xe9], false),
        ("DC E1 fsubr st1, st0", [0xdc, 0xe1], false),
        ("DC E9 fsub st1, st0", [0xdc, 0xe9], false),
        ("DE E1 fsubrp st1, st0", [0xde, 0xe1], true),
        ("DE E9 fsubp st1, st0", [0xde, 0xe9], true),
        ("D8 F1 fdiv st0, st1", [0xd8, 0xf1], false),
        ("D8 F9 fdivr st0, st1", [0xd8, 0xf9], false),
        ("DC F1 fdivr st1, st0", [0xdc, 0xf1], false),
        ("DC F9 fdiv st1, st0", [0xdc, 0xf9], false),
        ("DE F1 fdivrp st1, st0", [0xde, 0xf1], true),
        ("DE F9 fdivp st1, st0", [0xde, 0xf9], true),
        ("D8 C1 fadd st0, st1", [0xd8, 0xc1], false),
        ("DC C1 fadd st1, st0", [0xdc, 0xc1], false),
        ("DE C1 faddp st1, st0", [0xde, 0xc1], true),
        ("D8 C9 fmul st0, st1", [0xd8, 0xc9], false),
        ("DC C9 fmul st1, st0", [0xdc, 0xc9], false),
        ("DE C9 fmulp st1, st0", [0xde, 0xc9], true),
    ];
    for &(name, op, pops) in sub_div_ops {
        let mut code = vec![
            0xdb, 0xe3, // fninit
            0xdd, 0x03, // fld qword [rbx] (10.0 -> ST1)
            0xdd, 0x43, 0x08, // fld qword [rbx+8] (4.0 -> ST0)
            op[0], op[1], 0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10]
        ];
        if !pops {
            code.extend_from_slice(&[0xdd, 0x5b, 0x18]); // fstp qword [rbx+0x18]
        }
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&10.0f64.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&4.0f64.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_eq!(
            read_u64(&sf.mem, 0x110),
            read_u64(&sr.mem, 0x110),
            "{name} ST(0): armor={} rosetta={}",
            read_f64(&sf.mem, 0x110),
            read_f64(&sr.mem, 0x110)
        );
        if !pops {
            assert_eq!(
                read_u64(&sf.mem, 0x118),
                read_u64(&sr.mem, 0x118),
                "{name} ST(1): armor={} rosetta={}",
                read_f64(&sf.mem, 0x118),
                read_f64(&sr.mem, 0x118)
            );
        }
    }

    // 3. Integer-memory arithmetic: fiadd, fisub, fisubr, fimul, fidiv, fidivr
    let code_fi = [
        0xdb, 0xe3, // fninit
        0xdd, 0x03, // fld qword [rbx] (20.0)
        0xda, 0x43, 0x08, // fiadd dword [rbx+8] (+ 5 = 25.0)
        0xda, 0x63, 0x08, // fisub dword [rbx+8] (- 5 = 20.0)
        0xda, 0x6b, 0x0c, // fisubr dword [rbx+12] (100 - 20 = 80.0)
        0xde, 0x4b, 0x10, // fimul word [rbx+16] (* 3 = 240.0)
        0xde, 0x73, 0x12, // fidiv word [rbx+18] (/ 12 = 20.0)
        0xde, 0x7b, 0x14, // fidivr word [rbx+20] (100 / 20 = 5.0)
        0xdd, 0x5b, 0x20, // fstp qword [rbx+0x20]
    ];
    let mut c = case(&code_fi);
    c.gpr[RBX] = MEM_BASE + 0x100;
    c.mem[0x100..0x108].copy_from_slice(&20.0f64.to_bits().to_le_bytes());
    c.mem[0x108..0x10c].copy_from_slice(&5i32.to_le_bytes());
    c.mem[0x10c..0x110].copy_from_slice(&100i32.to_le_bytes());
    c.mem[0x110..0x112].copy_from_slice(&3i16.to_le_bytes());
    c.mem[0x112..0x114].copy_from_slice(&12i16.to_le_bytes());
    c.mem[0x114..0x116].copy_from_slice(&100i16.to_le_bytes());
    let sf = f.run(&c).unwrap();
    let sr = ros.run(&c).unwrap();
    assert_eq!(read_u64(&sf.mem, 0x120), read_u64(&sr.mem, 0x120));
    assert_eq!(read_f64(&sf.mem, 0x120), 5.0);
}

#[test]
fn x87_compares_fxam_and_fcmov_match_rosetta() {
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. fcom / fcomp / fcompp / fucom / fcomi / fucomip on >, <, ==, -0==+0, NaN
    let pairs: &[(f64, f64)] = &[
        (3.0, 2.0),
        (2.0, 3.0),
        (2.5, 2.5),
        (-0.0, 0.0),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
    ];
    let code_cmp = [
        0xdb, 0xe3, // fninit
        0xdd, 0x43, 0x08, // fld qword [rbx+8] (b -> ST1)
        0xdd, 0x03, // fld qword [rbx] (a -> ST0)
        0xd8, 0xd1, // fcom st(1)
        0xdd, 0x7b, 0x10, // fnstsw [rbx+0x10]
        0xdb, 0xf1, // fcomi st(0), st(1)
        0x9c, // pushfq
        0x58, // pop rax
        0x48, 0x89, 0x43, 0x18, // mov [rbx+0x18], rax
        0xdd, 0xe1, // fucom st(1)
        0xdd, 0x7b, 0x12, // fnstsw [rbx+0x12]
        0xdf, 0xe9, // fucomip st(0), st(1)
        0x9c, // pushfq
        0x5a, // pop rdx
        0x48, 0x89, 0x53, 0x20, // mov [rbx+0x20], rdx
        0xdd, 0xd8, // fstp st(0)
    ];
    for &(a, b) in pairs {
        let mut c = case(&code_cmp);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&a.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&b.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        // Compare C3, C2, C1, C0 + TOP (mask 0x7f00; ignore exception bits in 0..7).
        assert_eq!(
            read_u16(&sf.mem, 0x110) & 0x7f00,
            read_u16(&sr.mem, 0x110) & 0x7f00,
            "fcom FSW mismatch for ({a}, {b})"
        );
        assert_eq!(
            read_u16(&sf.mem, 0x112) & 0x7f00,
            read_u16(&sr.mem, 0x112) & 0x7f00,
            "fucom FSW mismatch for ({a}, {b})"
        );
        // RFLAGS arithmetic flags (OF, SF, ZF, AF, PF, CF = 0x8d5):
        assert_eq!(
            read_u64(&sf.mem, 0x118) & 0x8d5,
            read_u64(&sr.mem, 0x118) & 0x8d5,
            "fcomi RFLAGS mismatch for ({a}, {b})"
        );
        assert_eq!(
            read_u64(&sf.mem, 0x120) & 0x8d5,
            read_u64(&sr.mem, 0x120) & 0x8d5,
            "fucomip RFLAGS mismatch for ({a}, {b})"
        );
    }

    // 2. FXAM across all classes (normal, ±0, ±Inf, NaN, empty ±sign; plus f64 subnormals)
    let fxam_vals: &[f64] = &[
        3.5,
        -3.5,
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0001),
    ];
    for &v in fxam_vals {
        let code = [0xdb, 0xe3, 0xdd, 0x03, 0xd9, 0xe5, 0xdf, 0xe0]; // fninit; fld qword [rbx]; fxam; fnstsw ax
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&v.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_eq!(
            sf.gpr[RAX] & 0x4700,
            sr.gpr[RAX] & 0x4700,
            "fxam mismatch for {v:e}: armor={:#x} rosetta={:#x}",
            sf.gpr[RAX] & 0x4700,
            sr.gpr[RAX] & 0x4700
        );
    }
    // f64 subnormals classify as Denormal (0x4400 | sign) in reduced-precision mode:
    for (v, want) in [(1e-310f64, 0x4400u64), (-1e-310f64, 0x4600u64)] {
        let code = [0xdb, 0xe3, 0xdd, 0x03, 0xd9, 0xe5, 0xdf, 0xe0];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&v.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        assert_eq!(sf.gpr[RAX] & 0x4700, want, "fxam subnormal {v:e}");
    }
    // Empty slot via `ffree st(0)` after loading +1.0 and -1.0 (deterministic C1 sign):
    for v in [1.0f64, -1.0f64] {
        let code = [0xdb, 0xe3, 0xdd, 0x03, 0xdd, 0xc0, 0xd9, 0xe5, 0xdf, 0xe0]; // fninit; fld [rbx]; ffree st0; fxam; fnstsw ax
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&v.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_eq!(
            sf.gpr[RAX] & 0x4700,
            sr.gpr[RAX] & 0x4700,
            "fxam empty ({v}) mismatch: armor={:#x} rosetta={:#x}",
            sf.gpr[RAX] & 0x4700,
            sr.gpr[RAX] & 0x4700
        );
    }

    // 3. All 8 FCMOV* instructions for both taken and not-taken RFLAGS combinations
    let fcmov_ops: &[[u8; 2]] = &[
        [0xda, 0xc1], // fcmovb
        [0xda, 0xc9], // fcmove
        [0xda, 0xd1], // fcmovbe
        [0xda, 0xd9], // fcmovu
        [0xdb, 0xc1], // fcmovnb
        [0xdb, 0xc9], // fcmovne
        [0xdb, 0xd1], // fcmovnbe
        [0xdb, 0xd9], // fcmovnu
    ];
    for &op in fcmov_ops {
        for rflags in [0x02u64, 0x03, 0x42, 0x06, 0x47] {
            let code = [
                0xdb, 0xe3, // fninit
                0xdd, 0x43, 0x08, // fld qword [rbx+8] (99.0 -> ST1)
                0xdd, 0x03, // fld qword [rbx] (11.0 -> ST0)
                op[0], op[1], // fcmovcc st0, st1
                0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10]
                0xdd, 0xd8, // fstp st(0)
            ];
            let mut c = case(&code);
            c.rflags = rflags;
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.mem[0x100..0x108].copy_from_slice(&11.0f64.to_bits().to_le_bytes());
            c.mem[0x108..0x110].copy_from_slice(&99.0f64.to_bits().to_le_bytes());
            let sf = f.run(&c).unwrap();
            let sr = ros.run(&c).unwrap();
            assert_eq!(
                read_u64(&sf.mem, 0x110),
                read_u64(&sr.mem, 0x110),
                "fcmov {op:02x?} rflags={rflags:#x}"
            );
        }
    }

    // 4. `fcom` between integer `cmp` and `jz` must NOT clobber integer flags!
    let code_live_flags = [
        0xdb, 0xe3, // fninit
        0xd9, 0xe8, // fld1
        0xd9, 0xee, // fldz
        0x39, 0xd8, // cmp eax, ebx (equal -> ZF=1)
        0xd8, 0xd1, // fcom st(1) (0.0 < 1.0 -> ARM64 fcmp runs!)
        0x74, 0x05, // jz +5 (must take!)
        0xb9, 0x01, 0x00, 0x00, 0x00, // mov ecx, 1 (skipped)
        0xdd, 0xd8, 0xdd, 0xd8, // fstp st0; fstp st0
    ];
    let mut c = case(&code_live_flags);
    c.gpr[RAX] = 42;
    c.gpr[RBX] = 42;
    c.gpr[RCX] = 77;
    let s = f.run(&c).unwrap();
    assert_eq!(s.gpr[RCX], 77, "fcom clobbered integer cmp flags!");
}

/// x87 state from a 108-byte `fnsave` image at `mem[off..]`: `(fsw, ftw, st)`
/// with `st` indexed by physical register (`(TOP + i) & 7`), as `f64` bits.
fn x87_fnsave_image(mem: &[u8], off: usize) -> (u16, u16, [u64; 8]) {
    let fsw = read_u16(mem, off + 4);
    let ftw = read_u16(mem, off + 8);
    let top = usize::from((fsw >> 11) & 7);
    let mut st = [0u64; 8];
    for i in 0..8 {
        let p = off + 28 + 10 * i;
        st[(top + i) & 7] = armor_core::x87::f80_to_f64(read_u64(mem, p), read_u16(mem, p + 8), 0);
    }
    (fsw, ftw, st)
}

/// Same `f64` (both NaN counts as equal: NaN payloads are not the point here).
fn same_f64(a: u64, b: u64) -> bool {
    a == b || (f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan())
}

/// Armor's x87 state at a fault (`CpuState`) against a Rosetta `fnsave` image of
/// the same point: `TOP`, `C3/C2/C0`, which registers are empty, their values.
fn assert_x87_matches_fnsave(st: &CpuState, ros: &[u8], off: usize, what: &str) {
    let (fsw, ftw, regs) = x87_fnsave_image(ros, off);
    // C1 after inexact arithmetic is Rosetta's round-up bit (not modelled).
    assert_eq!(
        st.x87_fsw & 0x7d00,
        fsw & 0x7d00,
        "{what}: FSW (TOP/C3/C2/C0)"
    );
    for (p, (&got, &want)) in st.x87_st.iter().zip(&regs).enumerate() {
        let empty = (ftw >> (2 * p)) & 3 == 3;
        assert_eq!(
            (st.x87_ftw >> (2 * p)) & 3 == 3,
            empty,
            "{what}: tag of R{p}"
        );
        if !empty {
            assert!(
                same_f64(got, want),
                "{what}: R{p} armor={got:#x} rosetta={want:#x}"
            );
        }
    }
}

/// MSVC `/arch:IA32` compare-and-branch: `fcom*`/`ftst` + `fnstsw ax` + `test
/// ah, imm` or `sahf` + `jcc` over an x87 block (an internal DAG merge), on
/// `<`, `==`, `>` and unordered, with flags read or killed after the merge.
/// Armor (MODERN and BASELINE) matches Rosetta's `AX`, flags, `MXCSR` (x87
/// inexact results never reach SSE's sticky bits) and `fnsave` image, and a
/// fault at the merge or inside the block leaves exactly Rosetta's x87 state
/// at that point (I3) although the x87 stack is still cached in registers.
#[test]
fn x87_compare_branch_dags_match_rosetta_and_fault_exactly() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let pairs: &[(f64, f64)] = &[
        (3.0, 2.0),
        (2.0, 3.0),
        (2.5, 2.5),
        (-0.0, 0.0),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
    ];
    // Compare `a` (ST0) with `b`, leaving the stack as `a, b, c`.
    let cmps: &[(&str, &[u8])] = &[
        ("fcomp st(2)", &[0xd9, 0xc0, 0xd8, 0xda]),
        ("fucomp st(2)", &[0xd9, 0xc0, 0xdd, 0xea]),
        ("fcomp m64", &[0xd9, 0xc0, 0xdc, 0x5b, 0x08]),
        ("fcompp", &[0xd9, 0xc1, 0xd9, 0xc1, 0xde, 0xd9]),
        ("ftst", &[0xd9, 0xc0, 0xd9, 0xe4, 0xdd, 0xd8]),
    ];
    let mut tests: Vec<(String, Vec<u8>, u8)> = Vec::new();
    for imm in [0x44u8, 0x41, 0x05, 0x01, 0x40, 0x45] {
        for (j, name) in [(0x74u8, "je"), (0x75, "jne"), (0x7a, "jp"), (0x7b, "jnp")] {
            tests.push((
                format!("test ah,{imm:#x}; {name}"),
                vec![0xf6, 0xc4, imm],
                j,
            ));
        }
    }
    for (j, name) in [
        (0x77u8, "ja"),
        (0x73, "jae"),
        (0x72, "jb"),
        (0x76, "jbe"),
        (0x74, "je"),
        (0x75, "jne"),
        (0x7a, "jp"),
        (0x7b, "jnp"),
    ] {
        tests.push((format!("sahf; {name}"), vec![0x9e], j));
    }
    // Skippable block; its first instruction is fault point P2 (`[rsi]`).
    #[rustfmt::skip]
    let block: &[u8] = &[
        0xdc, 0x06,       // fadd qword [rsi]   (0.1: inexact)
        0xd9, 0xc9,       // fxch st(1)
        0xd9, 0xe8,       // fld1
        0xde, 0xc2,       // faddp st(2), st
    ];
    let p2_save: &[u8] = &[0xdd, 0x73, 0x80, 0xd9, 0xc9, 0xd9, 0xe8, 0xde, 0xc2]; // fnsave [rbx-0x80]; rest
    let mut runs = 0;
    for &(a, b) in pairs {
        for (cname, cmp) in cmps {
            for (tname, test, jcc) in &tests {
                for (live, exit) in [(true, false), (false, false), (true, true), (false, true)] {
                    // `exit`: the `jcc` leaves the region backwards to `fnsave` (a
                    // side exit whose cached x87 state is written back in its stub).
                    let build = |blk: &[u8], tail: &[u8]| {
                        #[rustfmt::skip]
                        let mut code = vec![
                            0xdb, 0xe3,       // fninit
                            0xd9, 0x6b, 0x30, // fldcw [rbx+0x30] (PC=53)
                            0xdd, 0x43, 0x10, // fld qword [rbx+0x10] (c)
                            0xdd, 0x43, 0x08, // fld qword [rbx+8]    (b)
                            0xdd, 0x03,       // fld qword [rbx]      (a)
                        ];
                        code.extend_from_slice(cmp);
                        code.extend_from_slice(&[0xdf, 0xe0]); // fnstsw ax
                        code.extend_from_slice(test);
                        if exit {
                            // jmp START; L2: fnsave [rbx+0x40]; jmp END; START: ...; jcc L2
                            let mut pre = vec![0xeb, 0x05, 0xdd, 0x73, 0x40, 0xeb, 0x00];
                            let jcc_at = pre.len() + code.len();
                            pre.extend_from_slice(&code);
                            pre.extend_from_slice(&[
                                *jcc,
                                (2i32 - (jcc_at as i32 + 2)) as i8 as u8,
                            ]);
                            code = pre;
                        } else {
                            code.extend_from_slice(&[*jcc, blk.len() as u8]);
                        }
                        code.extend_from_slice(blk);
                        // Merge: flags read (pushfq; pop rdx) or killed (xor edx, edx).
                        code.extend_from_slice(if live { &[0x9c, 0x5a] } else { &[0x31, 0xd2] });
                        code.extend_from_slice(tail); // P1
                        if exit {
                            code[6] = (code.len() - 7) as u8;
                        }
                        code
                    };
                    let save = [0xdd, 0x73, 0x40]; // fnsave [rbx+0x40]
                    let fault_p1 = [0xdd, 0x01]; // fld qword [rcx]
                    let mk = |code: Vec<u8>, rcx: u64, rsi: u64| {
                        let mut c = case(&code);
                        c.gpr[RBX] = MEM_BASE + 0x100;
                        c.gpr[RCX] = rcx;
                        c.gpr[6] = rsi;
                        c.gpr[RAX] = 0x1234_5678_9abc_def0;
                        c.mxcsr = if runs % 2 == 0 { 0x1f80 } else { 0x9fc0 };
                        c.mem[0x100..0x108].copy_from_slice(&a.to_bits().to_le_bytes());
                        c.mem[0x108..0x110].copy_from_slice(&b.to_bits().to_le_bytes());
                        c.mem[0x110..0x118].copy_from_slice(&0.75f64.to_bits().to_le_bytes());
                        c.mem[0x118..0x120].copy_from_slice(&0.1f64.to_bits().to_le_bytes());
                        c.mem[0x130..0x132].copy_from_slice(&0x027fu16.to_le_bytes());
                        c.mem[0x80..0xf0].fill(0xee);
                        c.mem[0x140..0x1b0].fill(0xee);
                        c
                    };
                    let what =
                        format!("{cname}; fnstsw ax; {tname} ({a}, {b}) live={live} exit={exit}");
                    let v = mk(build(block, &save), MEM_BASE + 0x118, MEM_BASE + 0x118);
                    let v2 = mk(build(p2_save, &save), MEM_BASE + 0x118, MEM_BASE + 0x118);
                    let sr = ros.run(&v).unwrap();
                    let sr2 = ros.run(&v2).unwrap();
                    let p2_ran = sr2.mem[0x80] != 0xee || sr2.mem[0x84] != 0xee;
                    let flags_mask = if test.len() == 3 { 0x8c5 } else { 0x8d5 }; // test: AF undefined
                    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
                        let (_g, mut f) = armor_with(Options {
                            features,
                            ..Options::default()
                        });
                        let sf = f.run(&v).unwrap();
                        let w = format!("{what} {features:?}");
                        assert_eq!(sf.gpr[RAX] & !0xff, sr.gpr[RAX] & !0xff, "{w}: AX = FSW");
                        if live {
                            assert_eq!(
                                sf.gpr[2] & flags_mask,
                                sr.gpr[2] & flags_mask,
                                "{w}: flags"
                            );
                        }
                        assert_eq!(sf.rflags & 0x8d5, sr.rflags & 0x8d5, "{w}: final flags");
                        assert_eq!(sf.mxcsr, sr.mxcsr, "{w}: MXCSR");
                        let (fsw_f, ftw_f, st_f) = x87_fnsave_image(&sf.mem, 0x140);
                        let (fsw_r, ftw_r, st_r) = x87_fnsave_image(&sr.mem, 0x140);
                        assert_eq!(fsw_f & 0x7d00, fsw_r & 0x7d00, "{w}: fnsave FSW");
                        assert_eq!(ftw_f, ftw_r, "{w}: fnsave FTW");
                        for p in 0..8 {
                            if (ftw_r >> (2 * p)) & 3 != 3 {
                                assert!(same_f64(st_f[p], st_r[p]), "{w}: fnsave R{p}");
                            }
                        }
                        // P1: fault at the merge (a taken side exit never gets there).
                        let (stop, s1) =
                            run_stop(&mut f, &mk(build(block, &fault_p1), 0, MEM_BASE + 0x118));
                        if exit && !p2_ran {
                            assert!(matches!(stop, Stop::Done), "{w}: P1 after exit {stop:?}");
                        } else {
                            assert!(
                                matches!(
                                    stop,
                                    Stop::Fault {
                                        reason: Reason::Access,
                                        ..
                                    }
                                ),
                                "{w}: P1 {stop:?}"
                            );
                            let st = f.thread.as_ref().unwrap().state.clone();
                            assert_x87_matches_fnsave(&st, &sr.mem, 0x140, &format!("{w}: P1"));
                            assert_eq!(s1.gpr[RAX] & !0xff, sr.gpr[RAX] & !0xff, "{w}: P1 AX");
                            assert_eq!(s1.rflags & 0x8d5, sr.rflags & 0x8d5, "{w}: P1 flags");
                            assert_eq!(s1.mxcsr, sr.mxcsr, "{w}: P1 MXCSR");
                        }
                        // P2: fault inside the block (only when the branch falls through).
                        let (stop, s2) =
                            run_stop(&mut f, &mk(build(block, &save), MEM_BASE + 0x118, 0));
                        if p2_ran {
                            assert!(
                                matches!(
                                    stop,
                                    Stop::Fault {
                                        reason: Reason::Access,
                                        ..
                                    }
                                ),
                                "{w}: P2 {stop:?}"
                            );
                            let st = f.thread.as_ref().unwrap().state.clone();
                            assert_x87_matches_fnsave(&st, &sr2.mem, 0x80, &format!("{w}: P2"));
                            assert_eq!(s2.gpr[RAX] & !0xff, sr.gpr[RAX] & !0xff, "{w}: P2 AX");
                            assert_eq!(s2.mxcsr & 0x3f, v.mxcsr & 0x3f, "{w}: P2 MXCSR");
                        } else {
                            assert!(matches!(stop, Stop::Done), "{w}: P2 not reached {stop:?}");
                        }
                    }
                    runs += 1;
                }
            }
        }
    }
    assert_eq!(runs, 6 * 5 * 32 * 4);
}

/// Multi-block x87 in-region loops: per
/// element `d2 = x² + y²`, then `C` MSVC compare-and-branch diamonds (`fcom`;
/// `fnstsw ax`; `test ah, imm` / `sahf`; `jcc` over `fadd st(1), st`) and a
/// counted back-edge (`C = 13` is more than 64 instructions per iteration). Under the WoW64 region options the
/// x87 cache stays in registers across the diamonds; Armor (MODERN and
/// BASELINE) matches Rosetta's `AX`, `MXCSR` and `fnsave` image, and a fault
/// at the top of iteration `k + 1` leaves exactly Rosetta's x87 state after
/// `k + 1` iterations (I3), with `RSI`/`RCX` at that iteration.
#[test]
fn x87_multiblock_loops_match_rosetta_and_fault_exactly() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    const N: u32 = 6;
    let elems: [(f64, f64); N as usize] = [
        (1.0, 0.5),
        (-0.0, 0.0),
        (2.0, 1.5),
        (f64::NAN, 1.0),
        (0.75, -1.25),
        (1.5, 1.5),
    ];
    // (bytes after `fnstsw ax`, jcc) skipping the `fadd` when the test holds.
    let idioms: [(&[u8], u8); 4] = [
        (&[0xf6, 0xc4, 0x05], 0x7a), // test ah,5; jp   (>= or unordered)
        (&[0xf6, 0xc4, 0x41], 0x75), // test ah,41h; jne (<= or unordered)
        (&[0x9e], 0x73),             // sahf; jae
        (&[0xf6, 0xc4, 0x44], 0x7b), // test ah,44h; jnp (ordered and ==)
    ];
    for compares in [1usize, 3, 11, 13] {
        for fault_at in [None, Some(0u32), Some(2), Some(4)] {
            // fninit; fldcw [rbx+0x30]; fldz; lea rsi,[rbx+0x200]; mov ecx,N
            #[rustfmt::skip]
            let mut code = vec![
                0xdb, 0xe3,
                0xd9, 0x6b, 0x30,
                0xd9, 0xee,
                0x48, 0x8d, 0xb3, 0x00, 0x02, 0x00, 0x00,
                0xb9, 0, 0, 0, 0,
            ];
            let count_at = code.len() - 4;
            let top = code.len();
            if fault_at.is_some() {
                code.extend_from_slice(&[0x48, 0x8b, 0x3f]); // mov rdi, [rdi]
            }
            #[rustfmt::skip]
            code.extend_from_slice(&[
                0xdd, 0x06,       // fld qword [rsi]
                0xd8, 0xc8,       // fmul st0, st0
                0xdd, 0x46, 0x08, // fld qword [rsi+8]
                0xd8, 0xc8,       // fmul st0, st0
                0xde, 0xc1,       // faddp st1, st0 (d2, acc)
            ]);
            for k in 0..compares {
                let (test, jcc) = idioms[k % idioms.len()];
                let d = (0x100 + 8 * k as u32).to_le_bytes();
                code.extend_from_slice(&[0xdc, 0x93, d[0], d[1], d[2], d[3]]); // fcom qword [rbx+d]
                code.extend_from_slice(&[0xdf, 0xe0]); // fnstsw ax
                code.extend_from_slice(test);
                code.extend_from_slice(&[jcc, 0x02, 0xdc, 0xc1]); // jcc +2; fadd st(1), st0
            }
            // fstp st0; add rsi,16; dec ecx; jnz top (rel32); fnsave [rbx+0x40]
            code.extend_from_slice(&[0xdd, 0xd8, 0x48, 0x83, 0xc6, 0x10, 0xff, 0xc9, 0x0f, 0x85]);
            let rel = top as i32 - (code.len() as i32 + 4);
            code.extend_from_slice(&rel.to_le_bytes());
            code.extend_from_slice(&[0xdd, 0x73, 0x40]);
            let mk = |code: &[u8], count: u32, chain: Option<u32>| {
                let mut code = code.to_vec();
                code[count_at..count_at + 4].copy_from_slice(&count.to_le_bytes());
                let mut c = case(&code);
                let base = MEM_BASE + 0x100;
                c.gpr[RBX] = base;
                c.gpr[RAX] = 0x1234_5678_9abc_def0;
                c.mem[0x130..0x132].copy_from_slice(&0x027fu16.to_le_bytes());
                for k in 0..compares {
                    let t = 0.5 + 0.4 * k as f64;
                    let o = 0x200 + 8 * k;
                    c.mem[o..o + 8].copy_from_slice(&t.to_bits().to_le_bytes());
                }
                for (i, (x, y)) in elems.iter().enumerate() {
                    let o = 0x300 + 16 * i;
                    c.mem[o..o + 8].copy_from_slice(&x.to_bits().to_le_bytes());
                    c.mem[o + 8..o + 16].copy_from_slice(&y.to_bits().to_le_bytes());
                }
                // Pointer chain: node i -> node i + 1; node `k` holds 0, so the
                // load at the top of iteration `k + 1` faults.
                if let Some(k) = chain {
                    for i in 0..N as usize {
                        let next = if i as u32 == k {
                            0
                        } else {
                            base + 0x700 + 8 * (i as u64 + 1)
                        };
                        let o = 0x800 + 8 * i;
                        c.mem[o..o + 8].copy_from_slice(&next.to_le_bytes());
                    }
                    c.gpr[7] = base + 0x700;
                }
                c.mem[0x140..0x1b0].fill(0xee);
                c
            };
            let what = format!("{compares} compares, fault {fault_at:?}");
            // Rosetta reference: the whole loop, or exactly `k + 1` iterations.
            let iters = fault_at.map_or(N, |k| k + 1);
            let plain: Vec<u8> = if fault_at.is_some() {
                let mut p = code[..top].to_vec();
                p.extend_from_slice(&code[top + 3..]);
                let n = p.len();
                let r = &mut p[n - 7..n - 3];
                let rel = i32::from_le_bytes(r.try_into().unwrap()) + 3;
                r.copy_from_slice(&rel.to_le_bytes());
                p
            } else {
                code.clone()
            };
            let sr = ros.run(&mk(&plain, iters, None)).unwrap();
            for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
                let opts = Options {
                    features,
                    in_region_loops: true,
                    fuel_poll: false,
                    indirect_ic: true,
                    inline_l1_indirect: true,
                    ..Options::default()
                };
                let w = format!("{what} {features:?}");
                // The loop body is one in-region loop (> 64 instructions at C = 11).
                let c = armor_core::translate(&code[top..], CODE_BASE + top as u64, &opts).unwrap();
                let body = 9 + 5 * compares + usize::from(fault_at.is_some());
                if body <= 64 {
                    assert!(
                        c.exits.iter().any(|e| e.target == CODE_BASE + top as u64),
                        "{w}: back-edge"
                    );
                }
                // 11 compares fill exactly 64 instructions; 13 need the
                // loop-closing extension (kept only if it compiles as a loop).
                if compares == 13 && c.guest_insts > 64 {
                    eprintln!("{w}: extended to {} guest insts", c.guest_insts);
                }
                let (_g, mut f) = armor_with(opts);
                let (stop, sf) = run_stop(&mut f, &mk(&code, N, fault_at));
                match fault_at {
                    None => {
                        assert!(matches!(stop, Stop::Done), "{w}: {stop:?}");
                        assert_eq!(sf.gpr[RAX] & !0xff, sr.gpr[RAX] & !0xff, "{w}: AX");
                        assert_eq!(sf.mxcsr, sr.mxcsr, "{w}: MXCSR");
                        let (fsw_f, ftw_f, st_f) = x87_fnsave_image(&sf.mem, 0x140);
                        let (fsw_r, ftw_r, st_r) = x87_fnsave_image(&sr.mem, 0x140);
                        assert_eq!(fsw_f & 0x7d00, fsw_r & 0x7d00, "{w}: fnsave FSW");
                        assert_eq!(ftw_f, ftw_r, "{w}: fnsave FTW");
                        for p in 0..8 {
                            if (ftw_r >> (2 * p)) & 3 != 3 {
                                assert!(same_f64(st_f[p], st_r[p]), "{w}: fnsave R{p}");
                            }
                        }
                    }
                    Some(k) => {
                        assert!(
                            matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == CODE_BASE + top as u64),
                            "{w}: {stop:?}"
                        );
                        let st = f.thread.as_ref().unwrap().state.clone();
                        assert_x87_matches_fnsave(&st, &sr.mem, 0x140, &w);
                        assert_eq!(
                            sf.gpr[6],
                            MEM_BASE + 0x300 + 16 * u64::from(k + 1),
                            "{w}: RSI"
                        );
                        assert_eq!(sf.gpr[RCX] as u32, N - (k + 1), "{w}: ECX");
                        assert_eq!(sf.gpr[RAX] & !0xff, sr.gpr[RAX] & !0xff, "{w}: AX");
                    }
                }
            }
        }
    }
}

#[test]
fn x87_transcendentals_and_scaling_match_rosetta() {
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. Unary transcendentals: fsin, fcos, f2xm1
    let unary_cases: &[(&str, [u8; 2], &[f64])] = &[
        ("fsin", [0xd9, 0xfe], &[0.0, 0.5, -1.2, 100.0]),
        ("fcos", [0xd9, 0xff], &[0.0, 0.5, -1.2, 100.0]),
        (
            "f2xm1",
            [0xd9, 0xf0],
            &[-1.0, -0.5, -0.15, 0.0, 0.25, 0.75, 1.0],
        ),
    ];
    for &(name, op, xs) in unary_cases {
        let code = [
            0xdb, 0xe3, // fninit
            0xdd, 0x03, // fld qword [rbx]
            op[0], op[1], 0xdd, 0x5b, 0x08, // fstp qword [rbx+8]
            0xdf, 0xe0, // fnstsw ax
        ];
        for &x in xs {
            let mut c = case(&code);
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.mem[0x100..0x108].copy_from_slice(&x.to_bits().to_le_bytes());
            let sf = f.run(&c).unwrap();
            let sr = ros.run(&c).unwrap();
            let vf = read_f64(&sf.mem, 0x108);
            let vr = read_f64(&sr.mem, 0x108);
            assert!(
                ulp_diff_f64(vf, vr) <= 4,
                "{name}({x}): armor={vf:.17e} rosetta={vr:.17e} ulp={}",
                ulp_diff_f64(vf, vr)
            );
            assert_eq!(sf.gpr[RAX] & 0x0400, sr.gpr[RAX] & 0x0400, "{name} C2");
        }
    }
    // Large-argument fsin/fcos (1e10): Payne-Hanek matches true IEEE-754 `f64::sin`/`cos`
    // within 2 ULP (more accurate than x86's legacy 66-bit π table).
    for (op, want) in [
        ([0xd9, 0xfe], (1e10f64).sin()),
        ([0xd9, 0xff], (1e10f64).cos()),
    ] {
        let code = [0xdb, 0xe3, 0xdd, 0x03, op[0], op[1], 0xdd, 0x5b, 0x08];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&1e10f64.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        assert!(ulp_diff_f64(read_f64(&sf.mem, 0x108), want) <= 2);
    }

    // 2. Out-of-range |x| >= 2^63 sets C2=1 and leaves ST(0) untouched
    for op in [[0xd9, 0xfe], [0xd9, 0xff], [0xd9, 0xfb], [0xd9, 0xf2]] {
        let code = [
            0xdb, 0xe3, // fninit
            0xdd, 0x03, // fld qword [rbx]
            op[0], op[1], 0xdf, 0xe0, // fnstsw ax
            0xdd, 0x5b, 0x08, // fstp qword [rbx+8]
        ];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        let big = 1.0e20f64;
        c.mem[0x100..0x108].copy_from_slice(&big.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_ne!(sf.gpr[RAX] & 0x0400, 0, "C2 must be set for |x|>=2^63");
        assert_eq!(sf.gpr[RAX] & 0x0400, sr.gpr[RAX] & 0x0400);
        assert_eq!(read_u64(&sf.mem, 0x108), big.to_bits());
    }

    // 3. Push-2 transcendentals: fsincos, fptan, fxtract
    let push_cases: &[(&str, [u8; 2], f64)] = &[
        ("fsincos", [0xd9, 0xfb], 2.345),
        ("fptan", [0xd9, 0xf2], 0.75),
        ("fxtract", [0xd9, 0xf4], -12.5),
    ];
    for &(name, op, x) in push_cases {
        let code = [
            0xdb, 0xe3, // fninit
            0xdd, 0x03, // fld qword [rbx]
            op[0], op[1], 0xdd, 0x5b, 0x08, // fstp qword [rbx+8] (ST0)
            0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10] (ST1)
        ];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&x.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert!(
            ulp_diff_f64(read_f64(&sf.mem, 0x108), read_f64(&sr.mem, 0x108)) <= 4,
            "{name} ST0 mismatch"
        );
        assert!(
            ulp_diff_f64(read_f64(&sf.mem, 0x110), read_f64(&sr.mem, 0x110)) <= 4,
            "{name} ST1 mismatch"
        );
    }

    // 4. Binary popping transcendentals: fpatan, fyl2x, fyl2xp1
    let pop_cases: &[(&str, [u8; 2], f64, f64)] = &[
        ("fpatan", [0xd9, 0xf3], 3.0, -4.0),
        ("fpatan q3", [0xd9, 0xf3], -3.0, -4.0),
        ("fyl2x", [0xd9, 0xf1], 2.5, 10.0),
        ("fyl2xp1", [0xd9, 0xf9], 3.0, 0.125),
    ];
    for &(name, op, st1_y, st0_x) in pop_cases {
        let code = [
            0xdb, 0xe3, // fninit
            0xdd, 0x03, // fld qword [rbx] (y -> ST1)
            0xdd, 0x43, 0x08, // fld qword [rbx+8] (x -> ST0)
            op[0], op[1], 0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10]
        ];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&st1_y.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&st0_x.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        let vf = read_f64(&sf.mem, 0x110);
        let vr = read_f64(&sr.mem, 0x110);
        assert!(
            ulp_diff_f64(vf, vr) <= 4,
            "{name}({st1_y}, {st0_x}): armor={vf:.17e} rosetta={vr:.17e} ulp={}",
            ulp_diff_f64(vf, vr)
        );
    }

    // 5. Binary non-popping ops: fprem, fprem1 (incl. quotient C0/C3/C1 bits!), fscale
    let bin_cases: &[(&str, [u8; 2], f64, f64, bool)] = &[
        ("fprem +/+", [0xd9, 0xf8], 3.0, 17.5, true),
        ("fprem -/+", [0xd9, 0xf8], 3.0, -17.5, true),
        ("fprem1 half-even", [0xd9, 0xf5], 2.0, 5.0, true),
        ("fprem1 17.5/3", [0xd9, 0xf5], 3.0, 17.5, true),
        ("fscale +", [0xd9, 0xfd], 4.9, 1.5, false),
        ("fscale -", [0xd9, 0xfd], -3.9, 6.0, false),
    ];
    for &(name, op, st1, st0, check_fsw) in bin_cases {
        let code = [
            0xdb, 0xe3, // fninit
            0xdd, 0x03, // fld qword [rbx] (ST1)
            0xdd, 0x43, 0x08, // fld qword [rbx+8] (ST0)
            op[0], op[1], 0xdf, 0xe0, // fnstsw ax
            0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10]
            0xdd, 0xd8, // fstp st(0)
        ];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&st1.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&st0.to_bits().to_le_bytes());
        let sf = f.run(&c).unwrap();
        let sr = ros.run(&c).unwrap();
        assert_eq!(
            read_u64(&sf.mem, 0x110),
            read_u64(&sr.mem, 0x110),
            "{name} result: armor={} rosetta={}",
            read_f64(&sf.mem, 0x110),
            read_f64(&sr.mem, 0x110)
        );
        if check_fsw {
            assert_eq!(
                sf.gpr[RAX] & 0x4700,
                sr.gpr[RAX] & 0x4700,
                "{name} FSW C0..C3: armor={:#x} rosetta={:#x}",
                sf.gpr[RAX] & 0x4700,
                sr.gpr[RAX] & 0x4700
            );
        }
    }
}

/// `(x, y)` pairs for `FPREM`: every edge of the inline fast path (exponent
/// differences around 0 and 11, `y` exponents around 53 and 0x7f3), partial
/// reductions, zeros, subnormals, infinities, NaNs, exact multiples and
/// pseudo-random significands.
pub(crate) fn fprem_pairs() -> Vec<(f64, f64)> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mk = |sign: u64, exp: u64, frac: u64| {
        f64::from_bits(sign << 63 | exp << 52 | frac & ((1 << 52) - 1))
    };
    let mut v = Vec::new();
    for ey in [
        1u64, 2, 51, 52, 53, 54, 1000, 1023, 1024, 0x7f2, 0x7f3, 0x7f4, 0x7fe,
    ] {
        for d in [
            -60i64, -2, -1, 0, 1, 2, 3, 10, 11, 12, 13, 31, 63, 64, 65, 200,
        ] {
            let ex = ey as i64 + d;
            if !(0..=0x7fe).contains(&ex) {
                continue;
            }
            for (fx, fy) in [
                (0, 0),
                (0, (1 << 52) - 1),
                ((1 << 52) - 1, 0),
                (1, 0),
                (0, 1),
                (rnd(), rnd()),
                (rnd(), rnd()),
            ] {
                let r = rnd();
                v.push((mk(r & 1, ex as u64, fx), mk(r >> 1 & 1, ey, fy)));
            }
        }
    }
    let special = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        1.0,
        -3.0,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for x in special {
        for y in special {
            v.push((x, y));
        }
    }
    // Small integers and angle wrapping: what programs call `fmod` with.
    for k in 0..200 {
        v.push((f64::from(k) - 100.0, f64::from(k % 7 + 1)));
        v.push((
            (f64::from(k) - 100.0) * 0.37,
            core::f64::consts::TAU / f64::from(k % 3 + 1),
        ));
    }
    v
}

/// The fast path's own condition, so tests know which path must run.
pub(crate) fn fprem_is_inline(x: f64, y: f64) -> bool {
    let e = |v: f64| (v.to_bits() >> 52 & 0x7ff) as i64;
    (53..=0x7f3).contains(&e(y)) && e(x) - e(y) <= 11
}

/// `FPREM`: the inline integer path and its side exit to the assist give the
/// reference function's remainder and `C0`-`C3`, and Rosetta's wherever the
/// reduction is complete; `ST(1)`, `TOP` and the slot below stay intact.
#[test]
fn x87_fprem_inline_and_assist_match_rosetta() {
    use armor_core::x87::{assist_op, fprem_f64};
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    #[rustfmt::skip]
    let code = [
        0xdb, 0xe3,       // fninit
        0xd9, 0xeb,       // fldpi
        0xdd, 0x03,       // fld qword [rbx]      (y)
        0xdd, 0x43, 0x08, // fld qword [rbx+8]    (x)
        0xd9, 0xf8,       // fprem
        0xdf, 0xe0,       // fnstsw ax
        0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10]
        0xdd, 0x5b, 0x18, // fstp qword [rbx+0x18]
        0xdd, 0x5b, 0x20, // fstp qword [rbx+0x20]
    ];
    let (mut inline, mut assisted) = (0, 0);
    for (x, y) in fprem_pairs() {
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&y.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&x.to_bits().to_le_bytes());
        f.thread.as_mut().unwrap().state.x87_assist_op = 0;
        let sf = f.run(&c).unwrap();
        let w = format!("fprem({x:e} {:#x}, {y:e} {:#x})", x.to_bits(), y.to_bits());

        let op = f.thread.as_ref().unwrap().state.x87_assist_op;
        if fprem_is_inline(x, y) {
            assert_eq!(op, 0, "{w}: must stay inline");
            inline += 1;
        } else {
            assert_eq!(op, assist_op::FPREM, "{w}: must take the assist");
            assisted += 1;
        }

        let (rem, q, partial) = fprem_f64(x, y, false);
        let cc = u64::from(q & 4) << 6 | u64::from(q & 2) << 13 | u64::from(q & 1) << 9;
        let cc = if partial { 0x0400 } else { cc };
        assert_eq!(read_u64(&sf.mem, 0x110), rem.to_bits(), "{w}: remainder");
        assert_eq!(sf.gpr[RAX] & 0x7f00, cc | 5 << 11, "{w}: C0-C3 and TOP");
        assert_eq!(read_u64(&sf.mem, 0x118), y.to_bits(), "{w}: ST(1)");
        assert_eq!(
            read_f64(&sf.mem, 0x120),
            core::f64::consts::PI,
            "{w}: ST(2)"
        );

        if x.is_finite() && y.is_finite() && y != 0.0 && !partial {
            // All of FSW but DE (bit 1), which `fld` of a subnormal sets on
            // x86 and Armor's x87 never models.
            let sr = ros.run(&c).unwrap();
            assert_eq!(
                read_u64(&sf.mem, 0x110),
                read_u64(&sr.mem, 0x110),
                "{w}: Rosetta"
            );
            assert_eq!(
                sf.gpr[RAX] & 0x7ffd,
                sr.gpr[RAX] & 0x7ffd,
                "{w}: Rosetta FSW"
            );
        }
    }
    assert!(inline > 500 && assisted > 500, "{inline} / {assisted}");
}

/// `fmod` as C libraries write it: loop on `fprem` while `C2` is set. The first
/// passes of a large quotient go through the assist, the last one inline.
#[test]
fn x87_fmod_loop_matches_rust_remainder() {
    for loops in [false, true] {
        let (_g, mut f) = armor_with(Options {
            in_region_loops: loops,
            ..Options::default()
        });
        #[rustfmt::skip]
        let code = [
            0xdd, 0x03,       // fld qword [rbx]
            0xdd, 0x43, 0x08, // fld qword [rbx+8]
            0xd9, 0xf8,       // 1: fprem
            0xdf, 0xe0,       // fnstsw ax
            0xf6, 0xc4, 0x04, // test ah, 4
            0x75, 0xf7,       // jne 1b
            0xdd, 0xd9,       // fstp st(1)
            0xdd, 0x5b, 0x10, // fstp qword [rbx+0x10]
        ];
        for (x, y) in fprem_pairs() {
            if !x.is_finite() || !y.is_finite() || y == 0.0 {
                continue;
            }
            let mut c = case(&code);
            c.gpr[RBX] = MEM_BASE + 0x100;
            c.mem[0x100..0x108].copy_from_slice(&y.to_bits().to_le_bytes());
            c.mem[0x108..0x110].copy_from_slice(&x.to_bits().to_le_bytes());
            let sf = f.run(&c).unwrap();
            assert_eq!(
                read_u64(&sf.mem, 0x110),
                (x % y).to_bits(),
                "fmod({x:e}, {y:e}) loops={loops}"
            );
        }
    }
}

#[test]
fn x87_fxsave_and_fxrstor_round_trip() {
    let (_g, mut f) = armor();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // Set FCW=0x0b7f, push 3 values (TOP=5, 3 valid + 5 empty), set FSW C-flags via ftst,
    // FXSAVE to [rbx], clobber with FNINIT, FXRSTOR from [rbx], then read back FCW, FSW,
    // ST(0..2) and FXAM on ST(3) (empty!).
    let code = [
        0xdb, 0xe3, // fninit
        0xd9, 0x6b, 0x00, // fldcw [rbx+0] (0x0b7f)
        0xdd, 0x43, 0x08, // fld qword [rbx+0x08] (1.5)
        0xdd, 0x43, 0x10, // fld qword [rbx+0x10] (-42.25)
        0xdd, 0x43, 0x18, // fld qword [rbx+0x18] (0.125)
        0xd9, 0xe4, // ftst (0.125 > 0)
        0x0f, 0xae, 0x43, 0x40, // fxsave [rbx+0x40] (64-byte aligned!)
        0xdb, 0xe3, // fninit (clobber everything!)
        0x0f, 0xae, 0x4b, 0x40, // fxrstor [rbx+0x40]
        0xd9, 0x7b, 0x20, // fnstcw [rbx+0x20]
        0xdd, 0x7b, 0x22, // fnstsw [rbx+0x22]
        0xdd, 0x5b, 0x28, // fstp qword [rbx+0x28] (0.125)
        0xdd, 0x5b, 0x30, // fstp qword [rbx+0x30] (-42.25)
        0xdd, 0x5b, 0x38, // fstp qword [rbx+0x38] (1.5)
        0xd9, 0xe5, // fxam (now TOP=0, empty!)
        0xdf, 0xe0, // fnstsw ax
    ];
    let mut c = case(&code);
    c.gpr[RBX] = MEM_BASE + 0x100; // 0x140 is 64-byte aligned
    c.mem[0x100..0x102].copy_from_slice(&0x0b7fu16.to_le_bytes());
    c.mem[0x108..0x110].copy_from_slice(&1.5f64.to_bits().to_le_bytes());
    c.mem[0x110..0x118].copy_from_slice(&(-42.25f64).to_bits().to_le_bytes());
    c.mem[0x118..0x120].copy_from_slice(&0.125f64.to_bits().to_le_bytes());
    let sf = f.run(&c).unwrap();
    let sr = ros.run(&c).unwrap();
    // Header FCW (+0), FSW (+2), abridged FTW (+4):
    assert_eq!(read_u16(&sf.mem, 0x140), read_u16(&sr.mem, 0x140));
    assert_eq!(
        read_u16(&sf.mem, 0x142) & 0x7f00,
        read_u16(&sr.mem, 0x142) & 0x7f00
    );
    assert_eq!(sf.mem[0x144], sr.mem[0x144], "FXSAVE abridged FTW byte");
    // ST0..ST2 binary80 bytes in FXSAVE area:
    for k in 0..3usize {
        let off = 0x140 + 32 + 16 * k;
        assert_eq!(
            &sf.mem[off..off + 10],
            &sr.mem[off..off + 10],
            "FXSAVE ST({k}) bytes"
        );
    }
    // Restored FCW, FSW, ST0..ST2, and empty-slot FXAM:
    assert_eq!(read_u16(&sf.mem, 0x120), 0x0b7f);
    assert_eq!(
        read_u16(&sf.mem, 0x122) & 0x7f00,
        read_u16(&sr.mem, 0x122) & 0x7f00
    );
    assert_eq!(read_f64(&sf.mem, 0x128), 0.125);
    assert_eq!(read_f64(&sf.mem, 0x130), -42.25);
    assert_eq!(read_f64(&sf.mem, 0x138), 1.5);
    assert_eq!(sf.gpr[RAX] & 0x4700, 0x4100, "restored empty slot FXAM");
}

#[test]
fn x87_memory_faults_are_exact() {
    let (_g, mut f) = armor();
    // 1. fnstcw [0] -> exact Access fault at CODE_BASE
    let mut c = case(&[0xd9, 0x39]); // fnstcw [rcx]
    c.gpr[RCX] = 0;
    let e = f.run(&c).unwrap_err();
    assert_eq!((e.kind, e.rip), (FaultKind::Access, Some(CODE_BASE)));

    // 2. fld tbyte [MEM_BASE + 0x3ff8] straddles the 16 KiB macOS page boundary
    //    (low 8 bytes mapped, upper 2 bytes unmapped): must report exact fault PC
    //    and leave x87 TOP/FTW/ST intact (I3).
    let code_fld80 = [
        0xd9, 0xe8, // fld1 (TOP=7, ST0=1.0)
        0xdb, 0x2b, // fld tbyte [rbx] (faults at [rbx+8])
    ];
    let mut c2 = case(&code_fld80);
    c2.gpr[RBX] = MEM_BASE + 0x3ff8;
    let (stop, _) = run_stop(&mut f, &c2);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 2
        }
    );
    let st = &f.thread.as_ref().unwrap().state;
    assert_eq!((st.x87_fsw >> 11) & 7, 7, "fld m80 fault must not push");
    assert_eq!(f64::from_bits(st.x87_st[7]), 1.0);

    // 3. fstp tbyte [MEM_BASE + 0x3ff8] faults on +8: must NOT pop ST(0) (I3)!
    let code_fstp80 = [
        0xd9, 0xe8, // fld1 (TOP=7, ST0=1.0)
        0xdb, 0x3b, // fstp tbyte [rbx] (faults at [rbx+8])
    ];
    let mut c3 = case(&code_fstp80);
    c3.gpr[RBX] = MEM_BASE + 0x3ff8;
    let (stop3, _) = run_stop(&mut f, &c3);
    assert_eq!(
        stop3,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 2
        }
    );
    let st3 = &f.thread.as_ref().unwrap().state;
    assert_eq!((st3.x87_fsw >> 11) & 7, 7, "fstp m80 fault must not pop");
    assert_eq!(st3.x87_ftw, 0x3fff, "ST(0) tag must stay valid on fault");
    assert_eq!(f64::from_bits(st3.x87_st[7]), 1.0);

    // 4. fldcw [0] and fadd qword [0]: exact fault, FCW/ST(0) untouched.
    let mut c4 = case(&[0xd9, 0xe8, 0xd9, 0x2b]); // fld1; fldcw [rbx]
    c4.gpr[RBX] = 0;
    let (stop4, _) = run_stop(&mut f, &c4);
    assert_eq!(
        stop4,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 2
        }
    );
    assert_eq!(f.thread.as_ref().unwrap().state.x87_fcw, 0x037f);

    let mut c5 = case(&[0xd9, 0xe8, 0xdc, 0x03]); // fld1; fadd qword [rbx]
    c5.gpr[RBX] = 0;
    let (stop5, _) = run_stop(&mut f, &c5);
    assert_eq!(
        stop5,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 2
        }
    );
    assert_eq!(
        f64::from_bits(f.thread.as_ref().unwrap().state.x87_st[7]),
        1.0
    );
}

#[test]
fn x87_transbench_loop_matches_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // Realistic transbench x87 kernel (16 iterations):
    //   acc = 0.25; step = 0.37; modv = 1.75
    //   for ecx = 16 down to 1:
    //     s, c = fsincos(acc)
    //     t = fsqrt(c*c + s*s + acc*acc)
    //     a = fpatan(t, acc)
    //     r = fprem1(a + step, modv)
    //     if r > 0.0 (fcomip + ja): acc = r else acc = -r + 0.5
    //     out[i] = acc
    #[rustfmt::skip]
    let code = [
        0xdb, 0xe3,                         // fninit
        0xb9, 0x10, 0x00, 0x00, 0x00,       // mov ecx, 16
        0xdd, 0x03,                         // fld qword [rbx]       ; ST0 = acc (0.25)
        // loop (offset 9):
        0xd9, 0xc0,                         // fld st(0)             ; dup acc
        0xd9, 0xfb,                         // fsincos               ; ST0=cos, ST1=sin, ST2=acc
        0xd8, 0xc8,                         // fmul st0, st0         ; cos^2
        0xd9, 0xc9,                         // fxch st(1)            ; ST0=sin, ST1=cos^2
        0xd8, 0xc8,                         // fmul st0, st0         ; sin^2
        0xde, 0xc1,                         // faddp st1, st0        ; ST0=sin^2+cos^2, ST1=acc
        0xd9, 0xc1,                         // fld st(1)             ; ST0=acc
        0xd8, 0xc8,                         // fmul st0, st0         ; acc^2
        0xde, 0xc1,                         // faddp st1, st0        ; 1 + acc^2
        0xd9, 0xfa,                         // fsqrt                 ; t = sqrt(1+acc^2)
        0xd9, 0xc9,                         // fxch st(1)            ; ST0=acc, ST1=t
        0xd9, 0xf3,                         // fpatan                ; atan2(t, acc)
        0xdc, 0x43, 0x08,                   // fadd qword [rbx+8]    ; + step
        0xdd, 0x43, 0x10,                   // fld qword [rbx+0x10]  ; ST0=modv, ST1=a+step
        0xd9, 0xc9,                         // fxch st(1)            ; ST0=a+step, ST1=modv
        0xd9, 0xf5,                         // fprem1                ; ST0=rem, ST1=modv
        0xdd, 0xd9,                         // fstp st(1)            ; ST0=rem (drop modv)
        0xd9, 0xee,                         // fldz                  ; ST0=0, ST1=rem
        0xdf, 0xf1,                         // fcomip st0, st1       ; compare 0 vs rem, pop 0
        0x72, 0x05,                         // jb +5 (if 0 < rem, keep rem)
        0xd9, 0xe0,                         // fchs                  ; -rem
        0xdc, 0x43, 0x18,                   // fadd qword [rbx+0x18] ; + 0.5
        0xdd, 0x12,                         // fst qword [rdx]       ; store out[i] (keep acc in ST0)
        0x48, 0x83, 0xc2, 0x08,             // add rdx, 8
        0xff, 0xc9,                         // dec ecx
        0x75, 0xc7,                         // jnz loop (-57 -> offset 9)
        0xdd, 0xd8,                         // fstp st(0)
    ];
    let mut c = case(&code);
    c.gpr[RBX] = MEM_BASE + 0x100;
    c.gpr[2] = MEM_BASE + 0x200; // rdx = out
    c.mem[0x100..0x108].copy_from_slice(&0.25f64.to_bits().to_le_bytes());
    c.mem[0x108..0x110].copy_from_slice(&0.37f64.to_bits().to_le_bytes());
    c.mem[0x110..0x118].copy_from_slice(&1.75f64.to_bits().to_le_bytes());
    c.mem[0x118..0x120].copy_from_slice(&0.5f64.to_bits().to_le_bytes());
    let sr = ros.run(&c).unwrap();
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        let sf = f.run(&c).unwrap();
        assert_eq!(sf.gpr[RCX], 0);
        for i in 0..16usize {
            let vf = read_f64(&sf.mem, 0x200 + 8 * i);
            let vr = read_f64(&sr.mem, 0x200 + 8 * i);
            let err = (vf - vr).abs();
            assert!(
                err < 1e-13,
                "transbench iter {i} afp={}: armor={vf:.17e} rosetta={vr:.17e} err={err:e}",
                features.afp
            );
        }
    }
}

/// Compare `c` against Rosetta 2 on both `MODERN` and `BASELINE`, checking GPRs,
/// XMMs, and `mem[0..mem_check_len]` bit-for-bit.
fn assert_matches_rosetta_both(
    ros: &mut armor_oracle::process::Process,
    c: &Case,
    mem_check_len: usize,
) {
    let sr = ros.run(c).unwrap();
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        let sf = f.run(c).unwrap();
        assert_eq!(sf.gpr, sr.gpr, "GPR mismatch (afp={})", features.afp);
        assert_eq!(sf.xmm, sr.xmm, "XMM mismatch (afp={})", features.afp);
        assert_eq!(
            &sf.mem[..mem_check_len],
            &sr.mem[..mem_check_len],
            "mem mismatch (afp={})",
            features.afp
        );
    }
}

/// SSE<->MMX conversions (`cvt(t)ps2pi`, `cvt(t)pd2pi`, `cvtpi2ps/pd`, the
/// UnityPlayer.dll+0x14753 `0f 2c c0 0f 2c c9` + `packssdw` sequence) and
/// 64-bit-mode PUSHFW/POPFW, bit-exact against Rosetta 2 under all four
/// MXCSR rounding modes, MODERN and BASELINE.
#[test]
fn mmx_sse_conversions_and_pushfw_popfw_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    #[rustfmt::skip]
    let code = [
        0x0f, 0x10, 0x06,                   // movups xmm0, [rsi]
        0x0f, 0x10, 0x4e, 0x10,             // movups xmm1, [rsi+16]
        0x66, 0x0f, 0x28, 0x56, 0x20,       // movapd xmm2, [rsi+32]
        0x0f, 0x2c, 0xc0,                   // cvttps2pi mm0, xmm0
        0x0f, 0x2c, 0xc9,                   // cvttps2pi mm1, xmm1
        0x0f, 0x6b, 0xc1,                   // packssdw mm0, mm1
        0x0f, 0x7f, 0x07,                   // movq [rdi], mm0
        0x0f, 0x2d, 0xd8,                   // cvtps2pi mm3, xmm0
        0x0f, 0x7f, 0x5f, 0x08,             // movq [rdi+8], mm3
        0x0f, 0x2d, 0x5e, 0x10,             // cvtps2pi mm3, [rsi+16]
        0x0f, 0x7f, 0x5f, 0x10,             // movq [rdi+16], mm3
        0x66, 0x0f, 0x2c, 0xe2,             // cvttpd2pi mm4, xmm2
        0x0f, 0x7f, 0x67, 0x18,             // movq [rdi+24], mm4
        0x66, 0x0f, 0x2d, 0x66, 0x20,       // cvtpd2pi mm4, [rsi+32]
        0x0f, 0x7f, 0x67, 0x20,             // movq [rdi+32], mm4
        0x0f, 0x10, 0x5e, 0x30,             // movups xmm3, [rsi+48]
        0x0f, 0x2a, 0xd8,                   // cvtpi2ps xmm3, mm0 (upper half kept)
        0x0f, 0x2a, 0x66, 0x40,             // cvtpi2ps xmm4, [rsi+64]
        0x66, 0x0f, 0x2a, 0xeb,             // cvtpi2pd xmm5, mm3
        0x66, 0x0f, 0x2a, 0x76, 0x40,       // cvtpi2pd xmm6, [rsi+64]
        0x0f, 0xae, 0x5f, 0x30,             // stmxcsr [rdi+48]
        0x0f, 0x77,                         // emms
        0xf9, 0x66, 0x9c,                   // stc; pushfw
        0xf8, 0x66, 0x9d,                   // clc; popfw (CF back)
        0x66, 0x9c, 0x66, 0x58,             // pushfw; pop ax
        0x66, 0x89, 0x47, 0x28,             // mov [rdi+40], ax
        0x9c, 0x5a,                         // pushfq; pop rdx
    ];
    let mut c = case(&code);
    c.gpr[6] = MEM_BASE + 0x100;
    c.gpr[7] = MEM_BASE + 0x200;
    let f32s: [f32; 12] = [
        1.9,
        -2.7,
        f32::NAN,
        7e9,
        3e9,
        -0.5,
        2.5,
        -1.5,
        11.0,
        12.0,
        13.0,
        14.0,
    ];
    for (k, v) in f32s.iter().enumerate() {
        let o = if k < 8 {
            0x100 + 4 * k
        } else {
            0x130 + 4 * (k - 8)
        };
        c.mem[o..o + 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    for (k, v) in [2.5f64, -7.9].iter().enumerate() {
        c.mem[0x120 + 8 * k..0x128 + 8 * k].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    c.mem[0x140..0x144].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
    c.mem[0x144..0x148].copy_from_slice(&(-3i32).to_le_bytes());
    for rc in 0..4u32 {
        c.mxcsr = 0x1f80 | (rc << 13);
        assert_matches_rosetta_both(&mut ros, &c, 0x240);
    }
    // Large and invalid doubles: cvtpd2pi gives 0x80000000 under every RC.
    for (k, v) in [3e9f64, -2147483648.6].iter().enumerate() {
        c.mem[0x120 + 8 * k..0x128 + 8 * k].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    for rc in 0..4u32 {
        c.mxcsr = 0x1f80 | (rc << 13);
        assert_matches_rosetta_both(&mut ros, &c, 0x240);
    }
}

#[test]
fn mmx_ultrakill_vp8_and_moves_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // 1. Exact ULTRAKILL UnityPlayer.dll+0x5252 pattern:
    //    movq mm1, [rip+disp]; movq [rax+0x10], mm1; emms
    //    followed by a jump over an embedded 8-byte constant at rip+disp.
    #[rustfmt::skip]
    let code_uk = [
        0x0f, 0x6f, 0x0d, 0x09, 0x00, 0x00, 0x00, // movq mm1, [rip+9] (at offset 16)
        0x0f, 0x7f, 0x48, 0x10,                   // movq [rax+0x10], mm1
        0x0f, 0x77,                               // emms
        0xeb, 0x09,                               // jmp short +9 (over nop + 8B constant -> offset 24)
        0x90,                                     // nop (offset 15)
        // Embedded 8-byte constant at offset 16:
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
        // Continue at offset 24:
        0x48, 0x8b, 0x50, 0x10,                   // mov rdx, [rax+0x10]
    ];
    let mut c = case(&code_uk);
    c.gpr[RAX] = MEM_BASE + 0x100;
    assert_matches_rosetta_both(&mut ros, &c, 0x200);

    // 2. Moves, transfers, movq2dq, movdq2q, movntq, maskmovq:
    #[rustfmt::skip]
    let code_moves = [
        0x48, 0x0f, 0x6e, 0xc0,             // movq mm0, rax
        0x0f, 0x6e, 0xcb,                   // movd mm1, ebx
        0x0f, 0x6e, 0x56, 0x08,             // movd mm2, [rsi+8]
        0x0f, 0x6f, 0x1e,                   // movq mm3, [rsi]
        0x48, 0x0f, 0x7e, 0xc2,             // movq rdx, mm0
        0x0f, 0x7e, 0xc9,                   // movd ecx, mm1
        0x0f, 0x7e, 0x56, 0x20,             // movd [rsi+0x20], mm2
        0x48, 0x0f, 0x7e, 0x5e, 0x28,       // movq [rsi+0x28], mm3
        0xf3, 0x0f, 0xd6, 0xc3,             // movq2dq xmm0, mm3
        0xf2, 0x0f, 0xd6, 0xe1,             // movdq2q mm4, xmm1
        0x0f, 0xe7, 0x66, 0x30,             // movntq [rsi+0x30], mm4
        0x0f, 0x6f, 0x6e, 0x10,             // movq mm5, [rsi+0x10] (mask)
        0x0f, 0xf7, 0xc5,                   // maskmovq mm0, mm5 -> [rdi]
        0x0f, 0xef, 0xed,                   // pxor mm5, mm5 (all-zero mask)
        0x0f, 0xf7, 0xd5,                   // maskmovq mm2, mm5 -> [rdi] (must not write)
        0x0f, 0x77,                         // emms
    ];
    let mut c2 = case(&code_moves);
    c2.gpr[RAX] = 0xfeed_face_cafe_babe;
    c2.gpr[RBX] = 0x1234_5678_9abc_def0;
    c2.gpr[1] = 0xffff_ffff_ffff_ffff; // RCX high bits must clear on movd ecx, mm1
    c2.gpr[6] = MEM_BASE + 0x100; // RSI
    c2.gpr[7] = MEM_BASE + 0x180; // RDI
    c2.xmm[1] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    c2.mem[0x100..0x108].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
    c2.mem[0x108..0x10c].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    c2.mem[0x110..0x118].copy_from_slice(&[0x80, 0x00, 0xff, 0x7f, 0x81, 0x01, 0xfe, 0x00]);
    c2.mem[0x180..0x188].copy_from_slice(&[0xaa; 8]);
    assert_matches_rosetta_both(&mut ros, &c2, 0x200);

    // 3. VP8/Theora-style 8-byte pixel filter kernel: unpack u8->i16, multiply-add,
    //    rounding shift, saturate pack back to u8, pavgb, psadbw, emms.
    #[rustfmt::skip]
    let code_vp8 = [
        0x0f, 0x6f, 0x06,                   // movq mm0, [rsi]    (8 src pixels)
        0x0f, 0x6f, 0x4e, 0x08,             // movq mm1, [rsi+8]  (8 ref pixels)
        0x0f, 0x6f, 0x56, 0x10,             // movq mm2, [rsi+16] (4 i16 weights)
        0x0f, 0xef, 0xff,                   // pxor mm7, mm7
        0x0f, 0x6f, 0xd8,                   // movq mm3, mm0
        0x0f, 0x60, 0xdf,                   // punpcklbw mm3, mm7
        0x0f, 0x6f, 0xe0,                   // movq mm4, mm0
        0x0f, 0x68, 0xe7,                   // punpckhbw mm4, mm7
        0x0f, 0xd5, 0xda,                   // pmullw mm3, mm2
        0x0f, 0xd5, 0xe2,                   // pmullw mm4, mm2
        0x0f, 0x71, 0xe3, 0x04,             // psraw mm3, 4
        0x0f, 0x71, 0xe4, 0x04,             // psraw mm4, 4
        0x0f, 0x67, 0xdc,                   // packuswb mm3, mm4
        0x0f, 0xe0, 0xd9,                   // pavgb mm3, mm1
        0x0f, 0x7f, 0x1f,                   // movq [rdi], mm3
        0x0f, 0xf6, 0xd8,                   // psadbw mm3, mm0
        0x0f, 0x7f, 0x5f, 0x08,             // movq [rdi+8], mm3
        0x0f, 0x77,                         // emms
    ];
    let mut c3 = case(&code_vp8);
    c3.gpr[6] = MEM_BASE + 0x100;
    c3.gpr[7] = MEM_BASE + 0x180;
    c3.mem[0x100..0x108].copy_from_slice(&[12, 45, 128, 200, 255, 3, 99, 170]);
    c3.mem[0x108..0x110].copy_from_slice(&[20, 40, 120, 210, 240, 10, 100, 160]);
    c3.mem[0x110..0x118].copy_from_slice(&[18u16, 14, 20, 12].map(u16::to_le_bytes).concat());
    assert_matches_rosetta_both(&mut ros, &c3, 0x200);
}

#[test]
fn mmx_arith_pack_unpack_shift_shuffle_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // Exercises every MMX ALU, sat, cmp, mul, avg, sad, min/max, shift (imm & reg),
    // pack, unpack, pshufw, pinsrw, pextrw, and pmovmskb op, storing every result.
    #[rustfmt::skip]
    let code = [
        // Load inputs mm0=[rsi+0], mm1=[rsi+8], mm7=[rsi+16] (shift count)
        0x0f, 0x6f, 0x06,                   // movq mm0, [rsi]
        0x0f, 0x6f, 0x4e, 0x08,             // movq mm1, [rsi+8]
        0x0f, 0x6f, 0x7e, 0x10,             // movq mm7, [rsi+16]
        // Bitwise: pand, pandn, por, pxor
        0x0f, 0x6f, 0xd0, 0x0f, 0xdb, 0xd1, 0x0f, 0x7f, 0x17,             // pand  -> [rdi+0]
        0x0f, 0x6f, 0xd0, 0x0f, 0xdf, 0xd1, 0x0f, 0x7f, 0x57, 0x08,       // pandn -> [rdi+8]
        0x0f, 0x6f, 0xd0, 0x0f, 0xeb, 0xd1, 0x0f, 0x7f, 0x57, 0x10,       // por   -> [rdi+16]
        0x0f, 0x6f, 0xd0, 0x0f, 0xef, 0xd1, 0x0f, 0x7f, 0x57, 0x18,       // pxor  -> [rdi+24]
        // Add/Sub wrap + sat
        0x0f, 0x6f, 0xd0, 0x0f, 0xfc, 0xd1, 0x0f, 0x7f, 0x57, 0x20,       // paddb
        0x0f, 0x6f, 0xd0, 0x0f, 0xfd, 0xd1, 0x0f, 0x7f, 0x57, 0x28,       // paddw
        0x0f, 0x6f, 0xd0, 0x0f, 0xfe, 0xd1, 0x0f, 0x7f, 0x57, 0x30,       // paddd
        0x0f, 0x6f, 0xd0, 0x0f, 0xd4, 0xd1, 0x0f, 0x7f, 0x57, 0x38,       // paddq
        0x0f, 0x6f, 0xd0, 0x0f, 0xec, 0xd1, 0x0f, 0x7f, 0x57, 0x40,       // paddsb
        0x0f, 0x6f, 0xd0, 0x0f, 0xed, 0xd1, 0x0f, 0x7f, 0x57, 0x48,       // paddsw
        0x0f, 0x6f, 0xd0, 0x0f, 0xdc, 0xd1, 0x0f, 0x7f, 0x57, 0x50,       // paddusb
        0x0f, 0x6f, 0xd0, 0x0f, 0xdd, 0xd1, 0x0f, 0x7f, 0x57, 0x58,       // paddusw
        0x0f, 0x6f, 0xd0, 0x0f, 0xf8, 0xd1, 0x0f, 0x7f, 0x57, 0x60,       // psubb
        0x0f, 0x6f, 0xd0, 0x0f, 0xf9, 0xd1, 0x0f, 0x7f, 0x57, 0x68,       // psubw
        0x0f, 0x6f, 0xd0, 0x0f, 0xfa, 0xd1, 0x0f, 0x7f, 0x57, 0x70,       // psubd
        0x0f, 0x6f, 0xd0, 0x0f, 0xfb, 0xd1, 0x0f, 0x7f, 0x57, 0x78,       // psubq
        0x48, 0x81, 0xc7, 0x80, 0x00, 0x00, 0x00,                         // add rdi, 0x80
        0x0f, 0x6f, 0xd0, 0x0f, 0xe8, 0xd1, 0x0f, 0x7f, 0x17,             // psubsb
        0x0f, 0x6f, 0xd0, 0x0f, 0xe9, 0xd1, 0x0f, 0x7f, 0x57, 0x08,       // psubsw
        0x0f, 0x6f, 0xd0, 0x0f, 0xd8, 0xd1, 0x0f, 0x7f, 0x57, 0x10,       // psubusb
        0x0f, 0x6f, 0xd0, 0x0f, 0xd9, 0xd1, 0x0f, 0x7f, 0x57, 0x18,       // psubusw
        // Mul, avg, sad, min/max, cmp
        0x0f, 0x6f, 0xd0, 0x0f, 0xd5, 0xd1, 0x0f, 0x7f, 0x57, 0x20,       // pmullw
        0x0f, 0x6f, 0xd0, 0x0f, 0xe5, 0xd1, 0x0f, 0x7f, 0x57, 0x28,       // pmulhw
        0x0f, 0x6f, 0xd0, 0x0f, 0xe4, 0xd1, 0x0f, 0x7f, 0x57, 0x30,       // pmulhuw
        0x0f, 0x6f, 0xd0, 0x0f, 0xf4, 0xd1, 0x0f, 0x7f, 0x57, 0x38,       // pmuludq
        0x0f, 0x6f, 0xd0, 0x0f, 0xf5, 0xd1, 0x0f, 0x7f, 0x57, 0x40,       // pmaddwd
        0x0f, 0x6f, 0xd0, 0x0f, 0xe0, 0xd1, 0x0f, 0x7f, 0x57, 0x48,       // pavgb
        0x0f, 0x6f, 0xd0, 0x0f, 0xe3, 0xd1, 0x0f, 0x7f, 0x57, 0x50,       // pavgw
        0x0f, 0x6f, 0xd0, 0x0f, 0xf6, 0xd1, 0x0f, 0x7f, 0x57, 0x58,       // psadbw
        0x0f, 0x6f, 0xd0, 0x0f, 0xda, 0xd1, 0x0f, 0x7f, 0x57, 0x60,       // pminub
        0x0f, 0x6f, 0xd0, 0x0f, 0xde, 0xd1, 0x0f, 0x7f, 0x57, 0x68,       // pmaxub
        0x0f, 0x6f, 0xd0, 0x0f, 0xea, 0xd1, 0x0f, 0x7f, 0x57, 0x70,       // pminsw
        0x0f, 0x6f, 0xd0, 0x0f, 0xee, 0xd1, 0x0f, 0x7f, 0x57, 0x78,       // pmaxsw
        0x48, 0x81, 0xc7, 0x80, 0x00, 0x00, 0x00,                         // add rdi, 0x80
        0x0f, 0x6f, 0xd0, 0x0f, 0x74, 0xd1, 0x0f, 0x7f, 0x17,             // pcmpeqb
        0x0f, 0x6f, 0xd0, 0x0f, 0x75, 0xd1, 0x0f, 0x7f, 0x57, 0x08,       // pcmpeqw
        0x0f, 0x6f, 0xd0, 0x0f, 0x76, 0xd1, 0x0f, 0x7f, 0x57, 0x10,       // pcmpeqd
        0x0f, 0x6f, 0xd0, 0x0f, 0x64, 0xd1, 0x0f, 0x7f, 0x57, 0x18,       // pcmpgtb
        0x0f, 0x6f, 0xd0, 0x0f, 0x65, 0xd1, 0x0f, 0x7f, 0x57, 0x20,       // pcmpgtw
        0x0f, 0x6f, 0xd0, 0x0f, 0x66, 0xd1, 0x0f, 0x7f, 0x57, 0x28,       // pcmpgtd
        // Shifts (imm8 & reg, incl. saturating counts)
        0x0f, 0x6f, 0xd0, 0x0f, 0x71, 0xf2, 0x05, 0x0f, 0x7f, 0x57, 0x30, // psllw 5
        0x0f, 0x6f, 0xd0, 0x0f, 0x72, 0xd2, 0x07, 0x0f, 0x7f, 0x57, 0x38, // psrld 7
        0x0f, 0x6f, 0xd0, 0x0f, 0x73, 0xf2, 0x13, 0x0f, 0x7f, 0x57, 0x40, // psllq 19
        0x0f, 0x6f, 0xd0, 0x0f, 0x73, 0xd2, 0x40, 0x0f, 0x7f, 0x57, 0x48, // psrlq 64 -> 0
        0x0f, 0x6f, 0xd0, 0x0f, 0x71, 0xe2, 0x0f, 0x0f, 0x7f, 0x57, 0x50, // psraw 15
        0x0f, 0x6f, 0xd0, 0x0f, 0x72, 0xe2, 0x25, 0x0f, 0x7f, 0x57, 0x58, // psrad 37 -> sign
        0x0f, 0x6f, 0xd0, 0x0f, 0xf1, 0xd7, 0x0f, 0x7f, 0x57, 0x60,       // psllw mm2, mm7
        0x0f, 0x6f, 0xd0, 0x0f, 0xd2, 0xd7, 0x0f, 0x7f, 0x57, 0x68,       // psrld mm2, mm7
        0x0f, 0x6f, 0xd0, 0x0f, 0xd3, 0xd7, 0x0f, 0x7f, 0x57, 0x70,       // psrlq mm2, mm7
        0x0f, 0x6f, 0xd0, 0x0f, 0xe1, 0xd7, 0x0f, 0x7f, 0x57, 0x78,       // psraw mm2, mm7
        0x48, 0x81, 0xc7, 0x80, 0x00, 0x00, 0x00,                         // add rdi, 0x80
        0x0f, 0x6f, 0xd0, 0x0f, 0xe2, 0xd7, 0x0f, 0x7f, 0x17,             // psrad mm2, mm7
        // Pack / Unpack / Pshufw / Pinsrw / Pextrw / Pmovmskb
        0x0f, 0x6f, 0xd0, 0x0f, 0x63, 0xd1, 0x0f, 0x7f, 0x57, 0x08,       // packsswb
        0x0f, 0x6f, 0xd0, 0x0f, 0x6b, 0xd1, 0x0f, 0x7f, 0x57, 0x10,       // packssdw
        0x0f, 0x6f, 0xd0, 0x0f, 0x67, 0xd1, 0x0f, 0x7f, 0x57, 0x18,       // packuswb
        0x0f, 0x6f, 0xd0, 0x0f, 0x60, 0xd1, 0x0f, 0x7f, 0x57, 0x20,       // punpcklbw
        0x0f, 0x6f, 0xd0, 0x0f, 0x61, 0xd1, 0x0f, 0x7f, 0x57, 0x28,       // punpcklwd
        0x0f, 0x6f, 0xd0, 0x0f, 0x62, 0xd1, 0x0f, 0x7f, 0x57, 0x30,       // punpckldq
        0x0f, 0x6f, 0xd0, 0x0f, 0x68, 0xd1, 0x0f, 0x7f, 0x57, 0x38,       // punpckhbw
        0x0f, 0x6f, 0xd0, 0x0f, 0x69, 0xd1, 0x0f, 0x7f, 0x57, 0x40,       // punpckhwd
        0x0f, 0x6f, 0xd0, 0x0f, 0x6a, 0xd1, 0x0f, 0x7f, 0x57, 0x48,       // punpckhdq
        0x0f, 0x70, 0xd0, 0x1b, 0x0f, 0x7f, 0x57, 0x50,                   // pshufw mm2, mm0, 0x1b
        0x0f, 0x6f, 0xd0, 0x0f, 0xc4, 0xd0, 0x06, 0x0f, 0x7f, 0x57, 0x58, // pinsrw mm2, eax, 6 (&3=2)
        0x0f, 0x6f, 0xd0, 0x0f, 0xc4, 0x56, 0x18, 0x05, 0x0f, 0x7f, 0x57, 0x60, // pinsrw mm2, [rsi+24], 5
        0x0f, 0xc5, 0xc8, 0x07,                                           // pextrw ecx, mm0, 7 (&3=3)
        0x48, 0x0f, 0xc5, 0xd0, 0x02,                                     // pextrw rdx, mm0, 2
        0x0f, 0xd7, 0xd8,                                                 // pmovmskb ebx, mm0
        0x4c, 0x0f, 0xd7, 0xc1,                                           // pmovmskb r8, mm1
        0x0f, 0x77,                                                       // emms
    ];
    let mut c = case(&code);
    c.gpr[RAX] = 0xabcd_4321;
    c.gpr[RCX] = u64::MAX;
    c.gpr[2] = u64::MAX; // RDX
    c.gpr[RBX] = u64::MAX;
    c.gpr[8] = u64::MAX; // R8
    c.gpr[6] = MEM_BASE + 0x080; // RSI
    c.gpr[7] = MEM_BASE + 0x100; // RDI
    c.mem[0x080..0x088].copy_from_slice(&0x807f_ff01_8000_7fffu64.to_le_bytes());
    c.mem[0x088..0x090].copy_from_slice(&0x7f80_01fe_7fff_8001u64.to_le_bytes());
    c.mem[0x090..0x098].copy_from_slice(&3u64.to_le_bytes());
    c.mem[0x098..0x09a].copy_from_slice(&0xbeefu16.to_le_bytes());
    assert_matches_rosetta_both(&mut ros, &c, 0x300);
}

#[test]
fn mmx_and_xmm_ssse3_ops_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    #[rustfmt::skip]
    let code = [
        0x0f, 0x6f, 0x06,                         // movq mm0, [rsi]
        0x0f, 0x6f, 0x4e, 0x08,                   // movq mm1, [rsi+8]
        // PSHUFB MMX (tests bit 3..6 ignored mod-8 AND bit 7 zeroing!)
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x00, 0xd1, 0x0f, 0x7f, 0x17,             // pshufb -> [rdi+0]
        // PALIGNR MMX with imm = 0, 3, 8, 12, 16, 20
        0x0f, 0x6f, 0xd0, 0x0f, 0x3a, 0x0f, 0xd1, 0x00, 0x0f, 0x7f, 0x57, 0x08,
        0x0f, 0x6f, 0xd0, 0x0f, 0x3a, 0x0f, 0xd1, 0x03, 0x0f, 0x7f, 0x57, 0x10,
        0x0f, 0x6f, 0xd0, 0x0f, 0x3a, 0x0f, 0xd1, 0x08, 0x0f, 0x7f, 0x57, 0x18,
        0x0f, 0x6f, 0xd0, 0x0f, 0x3a, 0x0f, 0xd1, 0x0c, 0x0f, 0x7f, 0x57, 0x20,
        0x0f, 0x6f, 0xd0, 0x0f, 0x3a, 0x0f, 0xd1, 0x10, 0x0f, 0x7f, 0x57, 0x28,
        0x0f, 0x6f, 0xd0, 0x0f, 0x3a, 0x0f, 0xd1, 0x14, 0x0f, 0x7f, 0x57, 0x30,
        // PHADDW/D/SW, PHSUBW/D/SW MMX
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x01, 0xd1, 0x0f, 0x7f, 0x57, 0x38,       // phaddw
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x02, 0xd1, 0x0f, 0x7f, 0x57, 0x40,       // phaddd
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x03, 0xd1, 0x0f, 0x7f, 0x57, 0x48,       // phaddsw
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x05, 0xd1, 0x0f, 0x7f, 0x57, 0x50,       // phsubw
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x06, 0xd1, 0x0f, 0x7f, 0x57, 0x58,       // phsubd
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x07, 0xd1, 0x0f, 0x7f, 0x57, 0x60,       // phsubsw
        // PABSB/W/D, PSIGNB/W/D, PMADDUBSW, PMULHRSW MMX (incl. -32768 * -32768)
        0x0f, 0x38, 0x1c, 0xd0, 0x0f, 0x7f, 0x57, 0x68,                         // pabsb
        0x0f, 0x38, 0x1d, 0xd0, 0x0f, 0x7f, 0x57, 0x70,                         // pabsw
        0x0f, 0x38, 0x1e, 0xd0, 0x0f, 0x7f, 0x57, 0x78,                         // pabsd
        0x48, 0x81, 0xc7, 0x80, 0x00, 0x00, 0x00,                               // add rdi, 0x80
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x08, 0xd1, 0x0f, 0x7f, 0x17,             // psignb
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x09, 0xd1, 0x0f, 0x7f, 0x57, 0x08,       // psignw
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x0a, 0xd1, 0x0f, 0x7f, 0x57, 0x10,       // psignd
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x04, 0xd1, 0x0f, 0x7f, 0x57, 0x18,       // pmaddubsw
        0x0f, 0x6f, 0xd0, 0x0f, 0x38, 0x0b, 0xd1, 0x0f, 0x7f, 0x57, 0x20,       // pmulhrsw
        // Also check new XMM SSSE3 forms (pabs*, psign*, phaddsw/phsubsw, pmulhrsw)
        0x66, 0x0f, 0x38, 0x1c, 0xd0,                                           // pabsb xmm2, xmm0
        0x66, 0x0f, 0x38, 0x1d, 0xd8,                                           // pabsw xmm3, xmm0
        0x66, 0x0f, 0x38, 0x1e, 0xe0,                                           // pabsd xmm4, xmm0
        0x66, 0x0f, 0x6f, 0xe8, 0x66, 0x0f, 0x38, 0x08, 0xe9,                   // psignb xmm5, xmm1
        0x66, 0x0f, 0x6f, 0xf0, 0x66, 0x0f, 0x38, 0x09, 0xf1,                   // psignw xmm6, xmm1
        0x66, 0x0f, 0x6f, 0xf8, 0x66, 0x0f, 0x38, 0x0a, 0xf9,                   // psignd xmm7, xmm1
        0x66, 0x44, 0x0f, 0x6f, 0xc0, 0x66, 0x44, 0x0f, 0x38, 0x03, 0xc1,       // phaddsw xmm8, xmm1
        0x66, 0x44, 0x0f, 0x6f, 0xc8, 0x66, 0x44, 0x0f, 0x38, 0x07, 0xc9,       // phsubsw xmm9, xmm1
        0x66, 0x44, 0x0f, 0x6f, 0xd0, 0x66, 0x44, 0x0f, 0x38, 0x0b, 0xd1,       // pmulhrsw xmm10, xmm1
        0x0f, 0x77,                                                             // emms
    ];
    let mut c = case(&code);
    c.gpr[6] = MEM_BASE + 0x080; // RSI
    c.gpr[7] = MEM_BASE + 0x100; // RDI
    // Includes 0x8000 (-32768) * 0x8000 (-32768) in lane 0, 0x80 (INT8_MIN), 0x00, 0x7fff.
    c.mem[0x080..0x088].copy_from_slice(&0x8000_7fff_8001_8000u64.to_le_bytes());
    // Includes indices 0x09 (mod 8 = 1!), 0x85 (bit 7 -> 0), 0x00 (sign=0), 0x8000 (-32768).
    c.mem[0x088..0x090].copy_from_slice(&0x8509_00ff_7f00_8000u64.to_le_bytes());
    c.xmm[0] = 0x8000_0000_8000_7fff_807f_0001_8000_8000u128;
    c.xmm[1] = 0xffff_ffff_0000_8000_8000_0000_0001_8000u128;
    assert_matches_rosetta_both(&mut ros, &c, 0x200);
}

#[test]
fn mmx_x87_tag_word_and_top_interaction_matches_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // 1. fninit; fld1; fld1 (TOP=6, 2 valid)
    // 2. movq mm0, rax -> TOP=0, FTW=0x0000 (fxsave abridged FTW = 0xff)
    // 3. fnstsw bx; fxsave [rdi]
    // 4. emms -> TOP=0, FTW=0xffff (fxsave abridged FTW = 0x00)
    // 5. fnstsw cx; fxsave [rdi+0x200]
    // 6. fld1; fstp qword [rdi+0x400] (x87 works cleanly after emms)
    #[rustfmt::skip]
    let code = [
        0xdb, 0xe3,                               // fninit
        0xd9, 0xe8,                               // fld1 (TOP=7)
        0xd9, 0xe8,                               // fld1 (TOP=6)
        0x48, 0x0f, 0x6e, 0xc0,                   // movq mm0, rax
        0xdf, 0xe0,                               // fnstsw ax
        0x0f, 0xb7, 0xd8,                         // movzx ebx, ax
        0x0f, 0xae, 0x07,                         // fxsave [rdi]
        0x0f, 0x77,                               // emms
        0xdf, 0xe0,                               // fnstsw ax
        0x0f, 0xb7, 0xc8,                         // movzx ecx, ax
        0x0f, 0xae, 0x87, 0x00, 0x02, 0x00, 0x00, // fxsave [rdi+0x200]
        0xd9, 0xe8,                               // fld1
        0xdd, 0x9f, 0x00, 0x04, 0x00, 0x00,       // fstp qword [rdi+0x400]
    ];
    let mut c = case(&code);
    c.gpr[RAX] = 0x1122_3344_5566_7788;
    c.gpr[7] = MEM_BASE + 0x100; // RDI (16B aligned)
    let sr = ros.run(&c).unwrap();
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        let sf = f.run(&c).unwrap();
        // Per Intel SDM Vol. 1 Table 9-1, MMX writes clear x87 TOP to 0 and set
        // FTW = 0x0000 (FXSAVE abridged FTW byte +4 = 0xff); EMMS sets FTW = 0xffff
        // (abridged 0x00) and TOP = 0. (Note: Rosetta 2 leaves TOP/FTW untouched on
        // movq mm, r64, but matches on EMMS and subsequent x87 execution.)
        assert_eq!((sf.gpr[RBX] >> 11) & 7, 0);
        assert_eq!((sf.gpr[RCX] >> 11) & 7, 0);
        assert_eq!(sf.mem[0x104], 0xff);
        assert_eq!(sf.mem[0x304], 0x00);
        assert_eq!(sf.mem[0x304], sr.mem[0x304]);
        // x87 fld1/fstp after emms produces exact 1.0.
        assert_eq!(sf.mem[0x500..0x508], sr.mem[0x500..0x508]);
    }
}

#[test]
fn mmx_fault_recovery_and_punpckl_m32_boundary() {
    let (_g, mut f) = armor();

    // 1. movq mm1, [0] faults BEFORE mutating mm1, TOP, or FTW (I3).
    let mut c = case(&[
        0xdb, 0xe3, // fninit (FTW=0xffff, TOP=0)
        0xd9, 0xe8, // fld1   (TOP=7, FTW=0x3fff, st[7]=1.0)
        0x0f, 0x6f, 0x0b, // movq mm1, [rbx] (rbx=0 -> #PF)
    ]);
    c.gpr[RBX] = 0;
    let (stop, _) = run_stop(&mut f, &c);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 4,
        }
    );
    let st = &f.thread.as_ref().unwrap().state;
    assert_eq!(
        (st.x87_fsw >> 11) & 7,
        7,
        "faulting movq load must keep TOP"
    );
    assert_eq!(st.x87_ftw, 0x3fff, "faulting movq load must keep FTW");
    assert_eq!(st.x87_st[1], 0, "faulting movq load must not touch mm1");

    // 2. movq [0], mm1 faults BEFORE clearing TOP (I3).
    let mut c2 = case(&[
        0xdb, 0xe3, // fninit
        0xd9, 0xe8, // fld1 (TOP=7)
        0x0f, 0x7f, 0x0b, // movq [rbx], mm1 (rbx=0 -> #PF)
    ]);
    c2.gpr[RBX] = 0;
    let (stop2, _) = run_stop(&mut f, &c2);
    assert_eq!(
        stop2,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 4,
        }
    );
    assert_eq!(
        (f.thread.as_ref().unwrap().state.x87_fsw >> 11) & 7,
        7,
        "faulting movq store must keep TOP"
    );

    // 3. paddw mm0, [MEM_BASE + 0x3ffc] straddles 16 KiB macOS page boundary -> #PF, mm0 intact.
    let mut c3 = case(&[
        0x48, 0x0f, 0x6e, 0xc0, // movq mm0, rax
        0x0f, 0xfd, 0x03, // paddw mm0, [rbx] (8-byte load straddles page)
    ]);
    c3.gpr[RAX] = 0x1122_3344_5566_7788;
    c3.gpr[RBX] = MEM_BASE + 0x3ffc;
    let (stop3, _) = run_stop(&mut f, &c3);
    assert_eq!(
        stop3,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 4,
        }
    );
    assert_eq!(
        f.thread.as_ref().unwrap().state.x87_st[0],
        0x1122_3344_5566_7788
    );

    // 4. punpcklbw mm0, [MEM_BASE + 0x3ffc] reads ONLY 4 bytes (m32) -> MUST SUCCEED!
    let mut c4 = case(&[
        0x48, 0x0f, 0x6e, 0xc0, // movq mm0, rax
        0x0f, 0x60, 0x03, // punpcklbw mm0, [rbx] (m32!)
        0x48, 0x0f, 0x7e, 0xc2, // movq rdx, mm0
        0x0f, 0x77, // emms
    ]);
    c4.mem = vec![0; 0x4000];
    c4.mem[0x3ffc..0x4000].copy_from_slice(&[0xa1, 0xa2, 0xa3, 0xa4]);
    c4.gpr[RAX] = 0x0807_0605_0403_0201;
    c4.gpr[RBX] = MEM_BASE + 0x3ffc;
    let s4 = f.run(&c4).unwrap();
    assert_eq!(s4.gpr[2], 0xa404_a303_a202_a101);

    // 5. maskmovq to unmapped [rdi] with non-zero mask faults with exact RIP and preserves TOP.
    let mut c5 = case(&[
        0x48, 0x0f, 0x6e, 0xc0, // movq mm0, rax
        0x48, 0x0f, 0x6e, 0xcb, // movq mm1, rbx (mask bit 7 set in byte 2)
        0x0f, 0xf7, 0xc1, // maskmovq mm0, mm1 -> [rdi=0]
    ]);
    c5.gpr[RAX] = 0x1122_3344_5566_7788;
    c5.gpr[RBX] = 0x0000_0000_0080_0000;
    c5.gpr[7] = 0; // RDI = 0
    let (stop5, _) = run_stop(&mut f, &c5);
    assert_eq!(
        stop5,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE + 8,
        }
    );
}

#[test]
fn stream_kernel_matches_rosetta_and_times() {
    // Exact `tb.exe` `w_stream` Loop 1 (triad: a[i] = b[i] * k + c[i]) and
    // Loop 2 (RMW sweep: c[i] = a[i] ^ (b[i] >> 1)) with N elements in r11.
    // Registers: rsi = a, rdi = b, rbx = c, r11 = count (multiple of 16), r8d = k.
    #[rustfmt::skip]
    let code = [
        // Prepare k broadcast in xmm0/xmm1 (matches w_stream+0x180):
        0x66, 0x41, 0x0f, 0x6e, 0xc0,             // movd xmm0, r8d
        0x66, 0x0f, 0x70, 0xc0, 0x00,             // pshufd xmm0, xmm0, 0x00
        0x66, 0x0f, 0x70, 0xc8, 0xf5,             // pshufd xmm1, xmm0, 0xf5
        0x45, 0x31, 0xd2,                         // xor r10d, r10d
        // Loop 1 (offset 18): 8 int32s / iter
        0xf3, 0x42, 0x0f, 0x6f, 0x14, 0x97,       // movdqu xmm2, [rdi+r10*4]
        0xf3, 0x42, 0x0f, 0x6f, 0x5c, 0x97, 0x10, // movdqu xmm3, [rdi+r10*4+0x10]
        0x66, 0x0f, 0x70, 0xe2, 0xf5,             // pshufd xmm4, xmm2, 0xf5
        0x66, 0x0f, 0xf4, 0xd0,                   // pmuludq xmm2, xmm0
        0x66, 0x0f, 0x70, 0xd2, 0xe8,             // pshufd xmm2, xmm2, 0xe8
        0x66, 0x0f, 0xf4, 0xe1,                   // pmuludq xmm4, xmm1
        0x66, 0x0f, 0x70, 0xe4, 0xe8,             // pshufd xmm4, xmm4, 0xe8
        0x66, 0x0f, 0x62, 0xd4,                   // punpckldq xmm2, xmm4
        0x66, 0x0f, 0x70, 0xe3, 0xf5,             // pshufd xmm4, xmm3, 0xf5
        0x66, 0x0f, 0xf4, 0xd8,                   // pmuludq xmm3, xmm0
        0x66, 0x0f, 0x70, 0xdb, 0xe8,             // pshufd xmm3, xmm3, 0xe8
        0x66, 0x0f, 0xf4, 0xe1,                   // pmuludq xmm4, xmm1
        0x66, 0x0f, 0x70, 0xe4, 0xe8,             // pshufd xmm4, xmm4, 0xe8
        0x66, 0x0f, 0x62, 0xdc,                   // punpckldq xmm3, xmm4
        0xf3, 0x42, 0x0f, 0x6f, 0x24, 0x93,       // movdqu xmm4, [rbx+r10*4]
        0x66, 0x0f, 0xfe, 0xe2,                   // paddd xmm4, xmm2
        0xf3, 0x42, 0x0f, 0x6f, 0x54, 0x93, 0x10, // movdqu xmm2, [rbx+r10*4+0x10]
        0x66, 0x0f, 0xfe, 0xd3,                   // paddd xmm2, xmm3
        0xf3, 0x42, 0x0f, 0x7f, 0x24, 0x96,       // movdqu [rsi+r10*4], xmm4
        0xf3, 0x42, 0x0f, 0x7f, 0x54, 0x96, 0x10, // movdqu [rsi+r10*4+0x10], xmm2
        0x49, 0x83, 0xc2, 0x08,                   // add r10, 8
        0x4d, 0x39, 0xda,                         // cmp r10, r11
        0x75, 0x92,                               // jne Loop 1 (-110 -> offset 18)
        0x45, 0x31, 0xd2,                         // xor r10d, r10d
        // Loop 2 (offset 131): 16 int32s / iter
        0xf3, 0x42, 0x0f, 0x6f, 0x04, 0x96,       // movdqu xmm0, [rsi+r10*4]
        0xf3, 0x42, 0x0f, 0x6f, 0x4c, 0x96, 0x10, // movdqu xmm1, [rsi+r10*4+0x10]
        0xf3, 0x42, 0x0f, 0x6f, 0x14, 0x97,       // movdqu xmm2, [rdi+r10*4]
        0xf3, 0x42, 0x0f, 0x6f, 0x5c, 0x97, 0x10, // movdqu xmm3, [rdi+r10*4+0x10]
        0x66, 0x0f, 0x72, 0xe2, 0x01,             // psrad xmm2, 1
        0x66, 0x0f, 0xef, 0xd0,                   // pxor xmm2, xmm0
        0x66, 0x0f, 0x72, 0xe3, 0x01,             // psrad xmm3, 1
        0x66, 0x0f, 0xef, 0xd9,                   // pxor xmm3, xmm1
        0xf3, 0x42, 0x0f, 0x7f, 0x14, 0x93,       // movdqu [rbx+r10*4], xmm2
        0xf3, 0x42, 0x0f, 0x7f, 0x5c, 0x93, 0x10, // movdqu [rbx+r10*4+0x10], xmm3
        0xf3, 0x42, 0x0f, 0x6f, 0x44, 0x96, 0x20, // movdqu xmm0, [rsi+r10*4+0x20]
        0xf3, 0x42, 0x0f, 0x6f, 0x4c, 0x96, 0x30, // movdqu xmm1, [rsi+r10*4+0x30]
        0xf3, 0x42, 0x0f, 0x6f, 0x54, 0x97, 0x20, // movdqu xmm2, [rdi+r10*4+0x20]
        0xf3, 0x42, 0x0f, 0x6f, 0x5c, 0x97, 0x30, // movdqu xmm3, [rdi+r10*4+0x30]
        0x66, 0x0f, 0x72, 0xe2, 0x01,             // psrad xmm2, 1
        0x66, 0x0f, 0xef, 0xd0,                   // pxor xmm2, xmm0
        0x66, 0x0f, 0x72, 0xe3, 0x01,             // psrad xmm3, 1
        0x66, 0x0f, 0xef, 0xd9,                   // pxor xmm3, xmm1
        0xf3, 0x42, 0x0f, 0x7f, 0x54, 0x93, 0x20, // movdqu [rbx+r10*4+0x20], xmm2
        0xf3, 0x42, 0x0f, 0x7f, 0x5c, 0x93, 0x30, // movdqu [rbx+r10*4+0x30], xmm3
        0x49, 0x83, 0xc2, 0x10,                   // add r10, 16
        0x4d, 0x39, 0xda,                         // cmp r10, r11
        0x0f, 0x85, 0x7e, 0xff, 0xff, 0xff,       // jne Loop 2 (-130 -> offset 131)
    ];

    // 1. Correctness vs Rosetta 2 on both aligned (offset 0) and unaligned (+4) arrays.
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    for misalign in [0usize, 4usize] {
        let mut c = case(&code);
        let elems = 64usize; // 256 bytes per array
        let a_off = 0x100 + misalign;
        let b_off = 0x300 + misalign;
        let c_off = 0x500 + misalign;
        for i in 0..elems {
            c.mem[b_off + 4 * i..b_off + 4 * i + 4].copy_from_slice(&(i as i32).to_le_bytes());
            c.mem[c_off + 4 * i..c_off + 4 * i + 4]
                .copy_from_slice(&((elems - i) as i32).to_le_bytes());
        }
        c.gpr[6] = MEM_BASE + a_off as u64; // rsi = a
        c.gpr[7] = MEM_BASE + b_off as u64; // rdi = b
        c.gpr[RBX] = MEM_BASE + c_off as u64; // rbx = c
        c.gpr[8] = 7; // r8d = k
        c.gpr[11] = elems as u64; // r11 = count
        assert_matches_rosetta_both(&mut ros, &c, 0x800);
    }

    // 2. Host microbenchmark: 3 × 8 MB arrays, 5 passes (exact `tb.exe stream` scale / 10).
    let (_g, mut f) = armor();
    let elems = 2usize << 20; // 2M int32 = 8 MB per array (24 MB total)
    let mut a = vec![0i32; elems];
    let mut b: Vec<i32> = (0..elems as i32).collect();
    let mut c: Vec<i32> = (0..elems as i32).map(|i| elems as i32 - i).collect();
    let base = CODE_BASE;
    let end = base + code.len() as u64;
    let fetch = slice_fetch(base, &code);
    f.cache.invalidate(None, base, end + 16);
    let t = f.thread.as_mut().unwrap();
    let passes = 5;
    let t0 = std::time::Instant::now();
    for it in 0..passes {
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[6] = a.as_mut_ptr() as u64;
        st.gpr[7] = b.as_mut_ptr() as u64;
        st.gpr[RBX] = c.as_mut_ptr() as u64;
        st.gpr[8] = (it + 3) as u64;
        st.gpr[11] = elems as u64;
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        assert_eq!(f.cache.run(t, &fetch, Some(end)), Stop::Done);
    }
    let dt = t0.elapsed();
    let scaled_50 = dt.as_secs_f64() * (50.0 / passes as f64);
    std::eprintln!(
        "stream_kernel: {passes}×24MB in {:.4} s (scaled 50 passes ≈ {:.4} s), c[7]={}",
        dt.as_secs_f64(),
        scaled_50,
        c[7]
    );

    // 3. Unaligned V128 store I3 fault atomicity & offset edge cases:
    //    - `movdqu [MEM_BASE + 0x3ff8], xmm0` and `+0x3ffc` straddle the 16 KiB page
    //      boundary: must fault with #PF and leave `[0x3ff8..0x4000]` completely untouched!
    //    - `movdqu [rbx - 4], xmm0` and `movdqu [rbx + 0xf8], xmm0` match Rosetta 2.
    for off in [0x3ff8u64, 0x3ffcu64] {
        let mut cf = case(&[0xf3, 0x0f, 0x7f, 0x03]); // movdqu [rbx], xmm0
        cf.mem = vec![0x55; 0x4000];
        cf.gpr[RBX] = MEM_BASE + off;
        cf.xmm[0] = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00;
        let (stop, st) = run_stop(&mut f, &cf);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE,
            },
            "straddling movdqu at +{off:#x} must fault"
        );
        assert!(
            st.mem[0x3ff0..0x4000].iter().all(|&b| b == 0x55),
            "straddling movdqu at +{off:#x} must not partially write before faulting (I3)"
        );
    }
    drop(f);
    drop(_g);
    #[rustfmt::skip]
    let disp_code = [
        0xf3, 0x0f, 0x7f, 0x43, 0xfc,                   // movdqu [rbx - 4], xmm0
        0xf3, 0x0f, 0x7f, 0x43, 0xf0,                   // movdqu [rbx - 16], xmm1
        0xf3, 0x0f, 0x7f, 0x83, 0xf8, 0x00, 0x00, 0x00, // movdqu [rbx + 0xf8], xmm2
        0x0f, 0x29, 0x1b,                               // movaps [rbx], xmm3
    ];
    let mut cd = case(&disp_code);
    cd.gpr[RBX] = MEM_BASE + 0x100;
    cd.xmm[0] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
    cd.xmm[1] = 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20;
    cd.xmm[2] = 0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30;
    cd.xmm[3] = 0x3132_3334_3536_3738_393a_3b3c_3d3e_3f40;
    assert_matches_rosetta_both(&mut ros, &cd, 0x240);
}

#[test]
fn rep_movs_stos_matches_rosetta_faults_and_times() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // 1. Correctness vs Rosetta 2 across all widths (b/w/d/q), DF=0 and DF=1,
    //    RCX=0, unaligned, aligned, overlapping (rdi = rsi + 1 byte fill!).
    type RepCase = (&'static str, &'static [u8], u64, u64, u64, u64, u64);
    #[rustfmt::skip]
    let cases: &[RepCase] = &[
        // (name, code, rflags(DF), rax, rcx, rsi_off, rdi_off)
        ("rep stosb aligned", &[0xf3, 0xaa], 2, 0x5a, 300, 0x100, 0x200),
        ("rep stosb unaligned", &[0xf3, 0xaa], 2, 0xa5, 300, 0x100, 0x203),
        ("rep stosb tail", &[0xf3, 0xaa], 2, 0x77, 13, 0x100, 0x200),
        ("rep stosb rcx=0", &[0xf3, 0xaa], 2, 0x99, 0, 0x100, 0x200),
        ("rep stosb DF=1", &[0xf3, 0xaa], 2 | 0x400, 0x3c, 270, 0x100, 0x400),
        ("rep stosw", &[0x66, 0xf3, 0xab], 2, 0x1234, 150, 0x100, 0x202),
        ("rep stosd", &[0xf3, 0xab], 2, 0xdead_beef, 130, 0x100, 0x204),
        ("rep stosq", &[0xf3, 0x48, 0xab], 2, 0x0123_4567_89ab_cdef, 80, 0x100, 0x200),
        ("rep movsb fwd", &[0xf3, 0xa4], 2, 0, 300, 0x100, 0x300),
        ("rep movsb overlap", &[0xf3, 0xa4], 2, 0, 64, 0x100, 0x101),
        ("rep movsb DF=1", &[0xf3, 0xa4], 2 | 0x400, 0, 270, 0x2ff, 0x5ff),
        ("rep movsb rcx=0", &[0xf3, 0xa4], 2, 0, 0, 0x100, 0x300),
        ("rep movsw", &[0x66, 0xf3, 0xa5], 2, 0, 140, 0x102, 0x302),
        ("rep movsd", &[0xf3, 0xa5], 2, 0, 120, 0x104, 0x304),
        ("rep movsq", &[0xf3, 0x48, 0xa5], 2, 0, 70, 0x100, 0x300),
        // Exact CHUNK=256 and qloop 256×8=2048 boundary cases:
        ("rep stosb 256", &[0xf3, 0xaa], 2, 0x41, 256, 0x100, 0x200),
        ("rep stosb 257", &[0xf3, 0xaa], 2, 0x42, 257, 0x100, 0x200),
        ("rep stosb 2048", &[0xf3, 0xaa], 2, 0x43, 2048, 0x100, 0x200),
        ("rep stosb 2051", &[0xf3, 0xaa], 2, 0x44, 2051, 0x100, 0x200),
        ("rep movsb 2048", &[0xf3, 0xa4], 2, 0, 2048, 0x100, 0x980),
        ("rep movsb 2051", &[0xf3, 0xa4], 2, 0, 2051, 0x100, 0x980),
        ("rep movsb 256 DF=1", &[0xf3, 0xa4], 2 | 0x400, 0, 256, 0x2ff, 0x6ff),
        ("rep movsb 257 DF=1", &[0xf3, 0xa4], 2 | 0x400, 0, 257, 0x2ff, 0x6ff),
        ("rep movsq 256", &[0xf3, 0x48, 0xa5], 2, 0, 256, 0x100, 0x980),
        ("rep movsq 257", &[0xf3, 0x48, 0xa5], 2, 0, 257, 0x100, 0x980),
    ];
    for &(name, code, rflags, rax, rcx, rsi_off, rdi_off) in cases {
        let mut c = case(code);
        c.mem = vec![0; 0x2000];
        for (idx, b) in c.mem[0x100..0x920].iter_mut().enumerate() {
            *b = (idx.wrapping_mul(37).wrapping_add(11)) as u8;
        }
        c.rflags = rflags;
        c.gpr[RAX] = rax;
        c.gpr[RCX] = rcx;
        c.gpr[6] = MEM_BASE + rsi_off;
        c.gpr[7] = MEM_BASE + rdi_off;
        let sr = ros.run(&c).unwrap();
        let (_g, mut f) = armor();
        let sf = f.run(&c).unwrap();
        assert_eq!(sf.gpr, sr.gpr, "{name}: GPR mismatch");
        assert_eq!(
            sf.rflags & 0xcdd,
            sr.rflags & 0xcdd,
            "{name}: RFLAGS mismatch"
        );
        assert_eq!(sf.mem[..0x1800], sr.mem[..0x1800], "{name}: mem mismatch");
    }

    // 1b. Bounded chunk poll: RCX = u64::MAX must hit Stop::Timeout cleanly (no hang)
    //     and preserve exact partial progress.
    let (_g, mut f) = armor();
    {
        let code = [0xf3, 0xaa]; // rep stosb
        let mut buf = vec![0u8; 1 << 17]; // room for 5 chunks of 256 x 64 B
        let base = CODE_BASE;
        let end = base + code.len() as u64;
        let fetch = slice_fetch(base, &code);
        f.cache.invalidate(None, base, end + 16);
        let t = f.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[RAX] = 0x7e;
        st.gpr[RCX] = u64::MAX;
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[7] = buf.as_mut_ptr() as u64;
        st.df = 0;
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = 4; // 5 chunks of at most 256 × 64 B before timeout
        let stop = f.cache.run(t, &fetch, Some(end));
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Timeout,
                rip: base,
            }
        );
        assert_eq!(t.state.rip, base);
        let written = (t.state.gpr[7] - buf.as_ptr() as u64) as usize;
        assert!(
            written > 0 && written <= 5 * 256 * 64 && written.is_multiple_of(256),
            "unexpected chunked timeout progress: {written}"
        );
        assert_eq!(t.state.gpr[RCX], u64::MAX - written as u64);
        assert!(buf[..written].iter().all(|&b| b == 0x7e));
        assert_eq!(buf[written], 0);
    }

    // 2. Exact mid-loop I3 fault recovery: rep movsb & rep stosb crossing the
    //    16 KiB macOS page boundary must stop at the exact failing element with
    //    exact RSI, RDI, RCX, and already-copied prefix bytes.
    // 2a. rep stosb aligned across 16 KiB page boundary (writes 24 bytes, faults at +0x4000).
    let mut cf = case(&[0xf3, 0xaa]);
    cf.mem = vec![0; 0x4000];
    cf.gpr[RAX] = 0xcc;
    cf.gpr[RCX] = 40;
    cf.gpr[7] = MEM_BASE + 0x3fe8; // 24 bytes before unmapped 0x4000 (8B aligned!)
    let (stop, st) = run_stop(&mut f, &cf);
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE
        }
    );
    assert_eq!(st.gpr[7], MEM_BASE + 0x4000, "exact RDI at fault");
    assert_eq!(st.gpr[RCX], 16, "exact RCX at fault");
    assert!(st.mem[0x3fe8..0x4000].iter().all(|&b| b == 0xcc));

    // 2b. rep movsb faulting mid-copy on dst page boundary (writes 19 bytes, faults at +0x4000).
    let mut cf2 = case(&[0xf3, 0xa4]);
    cf2.mem = vec![0; 0x4000];
    for (k, b) in cf2.mem[0x100..0x140].iter_mut().enumerate() {
        *b = (k + 1) as u8;
    }
    cf2.gpr[RCX] = 32;
    cf2.gpr[6] = MEM_BASE + 0x100;
    cf2.gpr[7] = MEM_BASE + 0x3fed; // 19 bytes before unmapped 0x4000
    let (stop2, st2) = run_stop(&mut f, &cf2);
    assert_eq!(
        stop2,
        Stop::Fault {
            reason: Reason::Access,
            rip: CODE_BASE
        }
    );
    assert_eq!(st2.gpr[6], MEM_BASE + 0x113, "exact RSI at fault");
    assert_eq!(st2.gpr[7], MEM_BASE + 0x4000, "exact RDI at fault");
    assert_eq!(st2.gpr[RCX], 13, "exact RCX at fault");
    assert_eq!(&st2.mem[0x3fed..0x4000], &cf2.mem[0x100..0x113]);

    // 3. Microbenchmark: 1 MiB rep movsb + 1 MiB rep stosb (aligned) + 1 MiB rep movsq.
    let len = 1usize << 20;
    let src = vec![0x42u8; len];
    let mut dst = vec![0u8; len];
    let run_bench = |f: &mut Armor, code: &[u8], rcx: u64, rsi: u64, rdi: u64| {
        let base = CODE_BASE;
        let end = base + code.len() as u64;
        let fetch = slice_fetch(base, code);
        f.cache.invalidate(None, base, end + 16);
        let t = f.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[RAX] = 0x5a5a_5a5a_5a5a_5a5a;
        st.gpr[RCX] = rcx;
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[6] = rsi;
        st.gpr[7] = rdi;
        st.df = 0;
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        let t0 = std::time::Instant::now();
        assert_eq!(f.cache.run(t, &fetch, Some(end)), Stop::Done);
        t0.elapsed().as_secs_f64() * 1000.0
    };
    let ms_movsb = run_bench(
        &mut f,
        &[0xf3, 0xa4],
        len as u64,
        src.as_ptr() as u64,
        dst.as_mut_ptr() as u64,
    );
    assert_eq!(dst[len - 1], 0x42);
    let ms_stosb = run_bench(
        &mut f,
        &[0xf3, 0xaa],
        len as u64,
        0,
        dst.as_mut_ptr() as u64,
    );
    assert_eq!(dst[len - 1], 0x5a);
    let ms_movsq = run_bench(
        &mut f,
        &[0xf3, 0x48, 0xa5],
        (len / 8) as u64,
        src.as_ptr() as u64,
        dst.as_mut_ptr() as u64,
    );
    assert_eq!(dst[len - 1], 0x42);
    std::eprintln!(
        "rep_string 1MiB: movsb={ms_movsb:.3} ms, stosb={ms_stosb:.3} ms, movsq={ms_movsq:.3} ms"
    );
}

/// `rep movs{b,w,d,q}` / `rep stos{b,w,d,q}`: (name, code, element size, is_movs).
const REP_FORMS: [(&str, &[u8], u64, bool); 8] = [
    ("rep movsb", &[0xf3, 0xa4], 1, true),
    ("rep movsw", &[0x66, 0xf3, 0xa5], 2, true),
    ("rep movsd", &[0xf3, 0xa5], 4, true),
    ("rep movsq", &[0xf3, 0x48, 0xa5], 8, true),
    ("rep stosb", &[0xf3, 0xaa], 1, false),
    ("rep stosw", &[0x66, 0xf3, 0xab], 2, false),
    ("rep stosd", &[0xf3, 0xab], 4, false),
    ("rep stosq", &[0xf3, 0x48, 0xab], 8, false),
];

/// Deterministic non-zero fill so a stray write or a missed copy shows up.
fn rep_pattern(i: usize) -> u8 {
    (i.wrapping_mul(131).wrapping_add(i >> 8).wrapping_add(7)) as u8
}

/// `rep movs`/`rep stos` over every width, alignment tier (64 B, 16 B, 8 B,
/// unaligned), page-edge, self/forward/backward overlap and `DF = 1` against
/// Rosetta 2, under both the `MODERN` (lrcpc2) and `BASELINE` feature sets.
#[test]
fn rep_string_erms_alignment_overlap_matrix_matches_rosetta() {
    use std::hash::{DefaultHasher, Hash, Hasher};
    const MEM: usize = 0x8000;
    // (name, DF, rsi offset, rdi offset) into the 32 KiB test memory.
    #[rustfmt::skip]
    let scenarios: &[(&str, bool, u64, u64)] = &[
        ("64B aligned",           false, 0x400,  0x4000),
        ("16B aligned only",      false, 0x410,  0x4030),
        ("8B aligned",            false, 0x408,  0x4008),
        ("unaligned",             false, 0x401,  0x4003),
        ("src 64B, dst 8B",       false, 0x400,  0x4008),
        ("src 16B, dst 64B",      false, 0x410,  0x4000),
        ("page-edge 64B",         false, 0x1fc0, 0x5fc0),
        ("self overlap",          false, 0x400,  0x400),
        ("self overlap 16B",      false, 0x410,  0x410),
        ("fwd overlap +1",        false, 0x400,  0x401),
        ("fwd overlap +4",        false, 0x400,  0x404),
        ("fwd overlap +8",        false, 0x400,  0x408),
        ("fwd overlap +16",       false, 0x400,  0x410),
        ("fwd overlap +48",       false, 0x400,  0x430),
        ("fwd overlap +64",       false, 0x400,  0x440),
        ("fwd overlap +128",      false, 0x400,  0x480),
        ("bwd overlap -8",        false, 0x408,  0x400),
        ("bwd overlap -16",       false, 0x410,  0x400),
        ("bwd overlap -64",       false, 0x440,  0x400),
        ("DF=1 64B aligned",      true,  0x2000, 0x6000),
        ("DF=1 unaligned",        true,  0x2007, 0x6003),
        ("DF=1 fwd overlap +8",   true,  0x2000, 0x2008),
        ("DF=1 bwd overlap -8",   true,  0x2008, 0x2000),
        ("DF=1 self overlap",     true,  0x2000, 0x2000),
    ];
    let counts: &[u64] = &[
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 300,
    ];
    let mut cases = Vec::new();
    for &(fname, code, _size, _movs) in &REP_FORMS {
        for &(sname, df, rsi, rdi) in scenarios {
            for &n in counts {
                let mut c = case(code);
                c.mem = (0..MEM).map(rep_pattern).collect();
                c.rflags = if df { 2 | 0x400 } else { 2 };
                c.gpr[RAX] = 0x0123_4567_89ab_cdef;
                c.gpr[RCX] = n;
                c.gpr[6] = MEM_BASE + rsi;
                c.gpr[7] = MEM_BASE + rdi;
                cases.push((format!("{fname} / {sname} / n={n}"), c));
            }
        }
    }
    let digest = |s: &armor_oracle::State| {
        let mut h = DefaultHasher::new();
        s.mem.hash(&mut h);
        (s.gpr, s.rflags & 0xcdd, h.finish())
    };
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let want: Vec<_> = cases
        .iter()
        .map(|(name, c)| {
            digest(
                &ros.run(c)
                    .unwrap_or_else(|e| panic!("{name}: rosetta {e:?}")),
            )
        })
        .collect();
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        for ((name, c), want) in cases.iter().zip(&want) {
            let got = digest(&f.run(c).unwrap_or_else(|e| panic!("{name}: armor {e:?}")));
            assert_eq!(got.0, want.0, "{name}: GPR mismatch (afp={})", features.afp);
            assert_eq!(got.1, want.1, "{name}: RFLAGS mismatch");
            assert_eq!(
                got.2, want.2,
                "{name}: memory mismatch (afp={})",
                features.afp
            );
        }
    }
}

/// Exact `I3` recovery: an unmapped page directly after the mapped memory.
/// The faulting 64 B / 16 B chunk must leave RSI/RDI/RCX at the last whole
/// element before the page edge, with zero bytes written past it.
#[test]
fn rep_string_erms_faults_leave_exact_state_at_the_page_edge() {
    const END: u64 = 0x4000;
    let (_g, mut f) = armor();
    // Distances before the unmapped page, as (bytes, label).
    let dists: &[u64] = &[128, 64, 48, 40, 32, 24, 16, 8];
    for &(fname, code, size, movs) in &REP_FORMS {
        for &k in dists {
            // Destination edge: `rdi` starts `k` bytes before the unmapped page.
            let rdi = END - k;
            let n = k / size + 50;
            let mut c = case(code);
            c.mem = vec![0; END as usize];
            for (i, b) in c.mem[0x100..0x100 + 0x400].iter_mut().enumerate() {
                *b = rep_pattern(i + 1);
            }
            c.gpr[RAX] = 0x1122_3344_5566_7788;
            c.gpr[RCX] = n;
            c.gpr[6] = MEM_BASE + 0x100;
            c.gpr[7] = MEM_BASE + rdi;
            let (stop, st) = run_stop(&mut f, &c);
            let what = format!("{fname}, dst edge -{k}");
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: CODE_BASE
                },
                "{what}"
            );
            let done = k / size;
            assert_eq!(st.gpr[7], MEM_BASE + END, "{what}: RDI");
            assert_eq!(st.gpr[RCX], n - done, "{what}: RCX");
            if movs {
                assert_eq!(st.gpr[6], MEM_BASE + 0x100 + k, "{what}: RSI");
                assert_eq!(
                    &st.mem[rdi as usize..END as usize],
                    &c.mem[0x100..0x100 + k as usize],
                    "{what}: copied prefix"
                );
            } else {
                let rax = c.gpr[RAX].to_le_bytes();
                for (i, &b) in st.mem[rdi as usize..END as usize].iter().enumerate() {
                    assert_eq!(b, rax[i % size as usize], "{what}: fill byte {i}");
                }
            }
        }
        if !movs {
            continue;
        }
        // Source edge: `rsi` starts `k` bytes before the unmapped page; the
        // destination shares its alignment class so the bulk tiers engage.
        for &k in dists {
            let rsi = END - k;
            let rdi = 0x1000 + (rsi & 63);
            let n = k / size + 50;
            let mut c = case(code);
            c.mem = vec![0; END as usize];
            for (i, b) in c.mem[rsi as usize..END as usize].iter_mut().enumerate() {
                *b = rep_pattern(i + 9);
            }
            c.gpr[RCX] = n;
            c.gpr[6] = MEM_BASE + rsi;
            c.gpr[7] = MEM_BASE + rdi;
            let (stop, st) = run_stop(&mut f, &c);
            let what = format!("{fname}, src edge -{k}");
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: CODE_BASE
                },
                "{what}"
            );
            assert_eq!(st.gpr[6], MEM_BASE + END, "{what}: RSI");
            assert_eq!(st.gpr[7], MEM_BASE + rdi + k, "{what}: RDI");
            assert_eq!(st.gpr[RCX], n - k / size, "{what}: RCX");
            assert_eq!(
                &st.mem[rdi as usize..(rdi + k) as usize],
                &c.mem[rsi as usize..END as usize],
                "{what}: copied prefix"
            );
            assert!(
                st.mem[(rdi + k) as usize..(rdi + k) as usize + 256]
                    .iter()
                    .all(|&b| b == 0),
                "{what}: bytes written past the fault"
            );
        }
    }
}

/// Fuel polling still bounds `rep` on every tier: with a tiny fuel budget and
/// an enormous RCX the run stops with `Timeout`, RSI/RDI/RCX agree on how much
/// was copied, and nothing past that was written.
#[test]
fn rep_string_erms_chunks_poll_fuel_on_every_tier() {
    let (_g, mut f) = armor();
    // (code, element size, rdi offset into the 1 MiB buffer): 64 B tier, 16 B
    // tier, scalar tier.
    let forms: &[(&[u8], usize)] = &[
        (&[0xf3, 0xaa], 1),
        (&[0xf3, 0xab], 4),
        (&[0xf3, 0x48, 0xab], 8),
    ];
    let mut raw = vec![0u8; (1 << 20) + 128];
    let base = ((raw.as_mut_ptr() as usize + 63) & !63) as u64;
    for &(code, size) in forms {
        // Element-aligned starts only: an unaligned `stlur` over 16 B needs the fault
        // handler, which this host-memory test does not arm.
        for off in [0u64, 16, 8, size as u64] {
            raw.fill(0);
            let b = CODE_BASE;
            let end = b + code.len() as u64;
            let fetch = slice_fetch(b, code);
            f.cache.invalidate(None, b, end + 16);
            let t = f.thread.as_mut().unwrap();
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[RAX] = 0x7e7e_7e7e_7e7e_7e7e;
            st.gpr[RCX] = (1 << 20) / size as u64 - 1;
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[7] = base + off;
            st.df = 0;
            st.rip = b;
            st.mxcsr = 0x1f80;
            st.fuel = 2;
            let stop = f.cache.run(t, &fetch, Some(end));
            let what = format!("{code:02x?} +{off}");
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Timeout,
                    rip: b
                },
                "{what}"
            );
            let written = (t.state.gpr[7] - (base + off)) as usize;
            assert!(written > 0, "{what}: no progress");
            assert!(written.is_multiple_of(size), "{what}: partial element");
            assert_eq!(
                t.state.gpr[RCX],
                (1 << 20) / size as u64 - 1 - (written / size) as u64,
                "{what}: RCX"
            );
            let lo = (base - raw.as_ptr() as u64) as usize + off as usize;
            assert!(raw[lo..lo + written].iter().all(|&x| x == 0x7e), "{what}");
            assert!(
                raw[lo + written..].iter().all(|&x| x == 0),
                "{what}: overrun"
            );
        }
    }
}

/// Count `dmb ish` (`0xd503_3bbf`) and `dmb ishst` (`0xd503_3abf`) words in translated code.
fn count_dmb(code: &[u8]) -> (usize, usize) {
    let mut ish = 0;
    let mut ishst = 0;
    for w in code.as_chunks::<4>().0 {
        match u32::from_le_bytes(*w) {
            0xd503_3bbf => ish += 1,
            0xd503_3abf => ishst += 1,
            _ => {}
        }
    }
    (ish, ishst)
}

/// Every `rep` form compiles with zero spills in x64 and `Mode::X86`
/// (`guest_base == 0`), the bulk tiers use plain `ldr q`/`str q` under one
/// `dmb ish` per entry and one exit barrier (`dmb ish` for `movs`, `dmb ishst`
/// for `stos`; no per-iteration barrier), and they need no `LRCPC2`.
#[test]
fn rep_string_erms_codegen_is_barrier_bracketed_in_both_modes() {
    use armor_core::Mode;
    for mode in [Mode::X64, Mode::X86] {
        for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
            let mut counts = Vec::new();
            for &(name, code, size, _) in &REP_FORMS {
                if mode == Mode::X86 && size == 8 {
                    continue; // REX.W is `dec eax` in 32-bit code: no `q` forms
                }
                let c = armor_core::translate(
                    code,
                    0x40_1000,
                    &Options {
                        mode,
                        guest_base: 0,
                        features,
                        ..Options::default()
                    },
                )
                .unwrap();
                assert_eq!(c.spills, 0, "{name} {mode:?}");
                counts.push((name, count_dmb(&c.code)));
            }
            for (name, (ish, ishst)) in counts {
                // Hot path: entry barriers (`dmb ishst` on all 4 store-only `stos`
                // fast entries, `dmb ish` for `movs`) + 3 exit barriers (`dmb ishst`
                // for `stos`, `dmb ish` for `movs`); the cold fault stub adds 1 `dmb ish`.
                let expected = if name.contains("stos") {
                    (1, 7)
                } else {
                    (8, 0)
                };
                assert_eq!(
                    (ish, ishst),
                    expected,
                    "{name} {mode:?} afp={}: (dmb ish, dmb ishst) count",
                    features.afp
                );
            }
        }
    }
}

/// Throughput of 64 KiB `rep movs`/`rep stos` looped inside the guest, on
/// 64 B-aligned and on only-8 B-aligned buffers (scalar tier).
#[test]
fn rep_string_erms_throughput_64kib() {
    const LEN: usize = 64 << 10;
    const ITERS: u32 = 20_000;
    let (_g, mut f) = armor();
    let mut raw_s = vec![0x42u8; LEN + 128];
    let mut raw_d = vec![0u8; LEN + 128];
    let src0 = ((raw_s.as_mut_ptr() as usize + 63) & !63) as u64;
    let dst0 = ((raw_d.as_mut_ptr() as usize + 63) & !63) as u64;
    for (tier, off) in [("64B-aligned", 0u64), ("8B-aligned", 8)] {
        let mut line = format!("rep_string 64KiB {tier} GB/s:");
        for (name, op, size) in [
            ("movsb", [0xf3u8, 0xa4], 1u32),
            ("movsd", [0xf3, 0xa5], 4),
            ("stosb", [0xf3, 0xaa], 1),
            ("stosd", [0xf3, 0xab], 4),
        ] {
            #[rustfmt::skip]
            let mut code = [
                0x48, 0x89, 0xde,                     // mov rsi, rbx
                0x4c, 0x89, 0xcf,                     // mov rdi, r9
                0xb9, 0, 0, 0, 0,                     // mov ecx, count
                op[0], op[1],                         // rep movs/stos
                0x49, 0xff, 0xcf,                     // dec r15
                0x75, 0xee,                           // jnz top (-18)
            ];
            code[7..11].copy_from_slice(&((LEN as u32 - 64) / size).to_le_bytes());
            raw_d.fill(0);
            let b = CODE_BASE;
            let end = b + code.len() as u64;
            let fetch = slice_fetch(b, &code);
            f.cache.invalidate(None, b, end + 16);
            let t = f.thread.as_mut().unwrap();
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[RAX] = 0x5a5a_5a5a_5a5a_5a5a;
            st.gpr[3] = src0 + off;
            st.gpr[9] = dst0 + off;
            st.gpr[15] = u64::from(ITERS);
            st.gpr[4] = MEM_BASE + 0x1800;
            st.df = 0;
            st.rip = b;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            let t0 = std::time::Instant::now();
            assert_eq!(f.cache.run(t, &fetch, Some(end)), Stop::Done, "{name}");
            let secs = t0.elapsed().as_secs_f64();
            let bytes = (LEN - 64) as f64;
            line.push_str(&format!(
                " {name}={:.1}",
                f64::from(ITERS) * bytes / secs / 1e9
            ));
            let at = (dst0 - raw_d.as_ptr() as u64 + off) as usize + LEN - 65;
            let want = if name.starts_with("movs") { 0x42 } else { 0x5a };
            assert_eq!(raw_d[at], want, "{name} {tier}");
        }
        std::eprintln!("{line}");
    }
}

#[test]
fn v128_load_matches_rosetta_faults_and_bench() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. Correctness vs Rosetta 2 across aligned & unaligned movdqu / movaps / movdqa loads,
    //    negative/large displacements, and multiple live XMM registers.
    #[rustfmt::skip]
    let load_code = [
        0xf3, 0x0f, 0x6f, 0x43, 0xfc,                   // movdqu xmm0, [rbx - 4]
        0xf3, 0x0f, 0x6f, 0x4b, 0xf0,                   // movdqu xmm1, [rbx - 16]
        0xf3, 0x0f, 0x6f, 0x93, 0xf8, 0x00, 0x00, 0x00, // movdqu xmm2, [rbx + 0xf8]
        0x0f, 0x28, 0x1b,                               // movaps xmm3, [rbx]
        0x66, 0x0f, 0x6f, 0x63, 0x10,                   // movdqa xmm4, [rbx + 16]
        0xf3, 0x0f, 0x6f, 0x6b, 0x10,                   // movdqu xmm5, [rbx + 16] (proven aligned!)
    ];
    let mut c = case(&load_code);
    for (i, b) in c.mem[0x0e0..0x240].iter_mut().enumerate() {
        *b = (i.wrapping_mul(29).wrapping_add(7)) as u8;
    }
    c.gpr[RBX] = MEM_BASE + 0x100;
    assert_matches_rosetta_both(&mut ros, &c, 0x240);

    // 2. Straddling 16 KiB page boundary movdqu loads must fault with exact RIP and
    //    leave destination XMM completely untouched (I3).
    let (_g, mut f) = armor();
    let sentinel: u128 = 0xfeed_face_cafe_babe_0123_4567_89ab_cdef;
    for off in [0x3ff8u64, 0x3ffcu64] {
        let mut cf = case(&[0xf3, 0x0f, 0x6f, 0x03]); // movdqu xmm0, [rbx]
        cf.mem = vec![0xaa; 0x4000];
        cf.gpr[RBX] = MEM_BASE + off;
        cf.xmm[0] = sentinel;
        let (stop, st) = run_stop(&mut f, &cf);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE,
            },
            "straddling movdqu load at +{off:#x} must fault"
        );
        assert_eq!(
            st.xmm[0], sentinel,
            "straddling movdqu load at +{off:#x} must leave xmm0 untouched (I3)"
        );
    }

    // 3. Read-heavy aligned SSE vector-load loop (L1-resident 32 KiB × 4,000 passes = 128 MB):
    //    movaps xmm0..xmm3 accumulate from [rdi + r10], comparing Strict (`ldr q; dmb ishld`)
    //    against `Policy::UnsoundPlain` (`ldr q`).
    #[rustfmt::skip]
    let vec_sum = [
        0x66, 0x0f, 0xef, 0xc0,                   // pxor xmm0, xmm0
        0x66, 0x0f, 0xef, 0xc9,                   // pxor xmm1, xmm1
        0x45, 0x31, 0xd2,                         // xor r10d, r10d
        // loop (offset 11): 64 bytes/iter via 4× movaps loads
        0x0f, 0x28, 0x14, 0x17,                   // movaps xmm2, [rdi+r10]
        0x66, 0x0f, 0xfe, 0xc2,                   // paddd xmm0, xmm2
        0x0f, 0x28, 0x5c, 0x17, 0x10,             // movaps xmm3, [rdi+r10+0x10]
        0x66, 0x0f, 0xfe, 0xcb,                   // paddd xmm1, xmm3
        0x0f, 0x28, 0x54, 0x17, 0x20,             // movaps xmm2, [rdi+r10+0x20]
        0x66, 0x0f, 0xfe, 0xc2,                   // paddd xmm0, xmm2
        0x0f, 0x28, 0x5c, 0x17, 0x30,             // movaps xmm3, [rdi+r10+0x30]
        0x66, 0x0f, 0xfe, 0xcb,                   // paddd xmm1, xmm3
        0x49, 0x83, 0xc2, 0x40,                   // add r10, 0x40
        0x4d, 0x39, 0xda,                         // cmp r10, r11
        0x75, 0xd4,                               // jne loop (-44 -> offset 11)
        0x66, 0x0f, 0xfe, 0xc1,                   // paddd xmm0, xmm1
    ];
    // Verify correctness vs Rosetta 2 first.
    let mut cv = case(&vec_sum);
    for i in 0..64usize {
        cv.mem[0x100 + 4 * i..0x100 + 4 * i + 4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
    }
    cv.gpr[7] = MEM_BASE + 0x100;
    cv.gpr[11] = 256;
    drop(f);
    drop(_g);
    assert_matches_rosetta_both(&mut ros, &cv, 0x300);

    // Measure L1-resident throughput: `Strict` (fast 2×ldapur) vs `ldr q; dmb ishld` (!lrcpc2).
    let buf: Vec<u128> = (0..2048u128).map(|i| i | (i << 64)).collect(); // 32 KiB, 16B-aligned
    let bytes = (buf.len() * 16) as u64;
    let passes = 4000usize;
    let run_mode = |opts: Options| -> (f64, u128) {
        let (_g, mut fl) = armor_with(opts);
        let base = CODE_BASE;
        let end = base + vec_sum.len() as u64;
        let fetch = slice_fetch(base, &vec_sum);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        let mut acc = 0u128;
        let t0 = std::time::Instant::now();
        for _ in 0..passes {
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[7] = buf.as_ptr() as u64;
            st.gpr[11] = bytes;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
            acc ^= t.state.xmm[0];
        }
        (t0.elapsed().as_secs_f64() * 1000.0, acc)
    };
    let (ms_dmb, acc_dmb) = run_mode(Options {
        features: armor_core::Features {
            lrcpc2: false,
            ..armor_core::Features::MODERN
        },
        ..Options::default()
    });
    let (ms_fast, acc_fast) = run_mode(Options::default());
    let (ms_plain, acc_plain) = run_mode(Options {
        policy: armor_core::policy::Policy::UnsoundPlain,
        ..Options::default()
    });
    assert_eq!(acc_fast, acc_dmb);
    assert_eq!(acc_plain, acc_dmb);
    std::eprintln!(
        "v128_load_sum (128 MiB L1): strict_tso={ms_fast:.2} ms, no_lrcpc2={ms_dmb:.2} ms, plain_ldrq={ms_plain:.2} ms ({:.2}x)",
        ms_fast / ms_plain
    );
}

#[test]
fn policy_proven_matches_rosetta_with_local_stack_and_forwarding() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // Fresh stack frame + local spills/reloads (forwarded under Proven) + escape +
    // post-escape access + caller-frame read.
    #[rustfmt::skip]
    let code = [
        0x48, 0x83, 0xec, 0x20,             // sub rsp, 0x20
        0x48, 0x89, 0x44, 0x24, 0x08,       // mov [rsp+8], rax
        0x48, 0x89, 0x5c, 0x24, 0x10,       // mov [rsp+0x10], rbx
        0x48, 0x8b, 0x4c, 0x24, 0x08,       // mov rcx, [rsp+8]   (forwarded!)
        0x48, 0x8b, 0x54, 0x24, 0x10,       // mov rdx, [rsp+0x10] (forwarded!)
        0x48, 0x01, 0xd1,                   // add rcx, rdx
        0x48, 0x8d, 0x74, 0x24, 0x08,       // lea rsi, [rsp+8]
        0x48, 0x89, 0x37,                   // mov [rdi], rsi     (escapes rsp!)
        0x48, 0x89, 0x4c, 0x24, 0x18,       // mov [rsp+0x18], rcx (post-escape TSO)
        0x4c, 0x8b, 0x44, 0x24, 0x18,       // mov r8, [rsp+0x18]
        0x48, 0x83, 0xc4, 0x20,             // add rsp, 0x20
    ];
    let mut c = case(&code);
    c.gpr[RAX] = 0x1122_3344_5566_7788;
    c.gpr[RBX] = 0x0102_0304_0506_0708;
    c.gpr[7] = MEM_BASE + 0x200; // rdi
    let sr = ros.run(&c).unwrap();
    let (_g, mut fp) = armor_with(Options {
        policy: armor_core::policy::Policy::Proven,
        ..Options::default()
    });
    let sf = fp.run(&c).unwrap();
    assert_eq!(sf.gpr, sr.gpr);
    assert_eq!(sf.rflags & 0x8d5, sr.rflags & 0x8d5);
    assert_eq!(sf.mem[..0x1800], sr.mem[..0x1800]);
}

#[test]
fn microbenchmarks_and_rosetta_checks() {
    use armor_core::Features;
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. x87 inline arithmetic loop (transbench x87-style inner loop, no assists):
    //    8+ consecutive x87 ops per iteration with memory operands + stack ops.
    //    rbx -> [0]=0.25, [8]=0.37, [16]=1.0001, [24]=0.9999
    #[rustfmt::skip]
    let x87_arith: [u8; 42] = [
        0xdb, 0xe3,                   // fninit
        0xdd, 0x03,                   // fld qword [rbx]       ; ST0 = x (0.25)
        0xdd, 0x43, 0x08,             // fld qword [rbx+8]     ; ST0 = y (0.37), ST1 = x
        // loop (offset 7):
        0xd9, 0xc0,                   // fld st(0)             ; ST0=y, ST1=y, ST2=x
        0xd8, 0xc8,                   // fmul st0, st0         ; y^2
        0xd9, 0xc2,                   // fld st(2)             ; ST0=x, ST1=y^2, ST2=y, ST3=x
        0xd8, 0xc8,                   // fmul st0, st0         ; x^2
        0xde, 0xc1,                   // faddp st1, st0        ; x^2 + y^2
        0xd9, 0xfa,                   // fsqrt                 ; r = sqrt(x^2 + y^2)
        0xdc, 0x4b, 0x10,             // fmul qword [rbx+0x10] ; r * 0.5
        0xdc, 0x43, 0x18,             // fadd qword [rbx+0x18] ; + 0.125
        0xdd, 0xd2,                   // fst st(2)             ; update x' = new_r
        0xde, 0xc1,                   // faddp st1, st0        ; y' = y + new_r
        0xdc, 0x4b, 0x10,             // fmul qword [rbx+0x10] ; y' *= 0.5
        0xd9, 0xc9,                   // fxch st(1)            ; swap x', y'
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xdf,                   // jnz loop (-33 -> offset 7)
        0xdd, 0x1a,                   // fstp qword [rdx]      ; store final ST0
    ];
    let mut cx = case(&x87_arith);
    cx.gpr[RCX] = 32;
    cx.gpr[RBX] = MEM_BASE + 0x100;
    cx.gpr[2] = MEM_BASE + 0x200;
    cx.mem[0x100..0x108].copy_from_slice(&0.25f64.to_bits().to_le_bytes());
    cx.mem[0x108..0x110].copy_from_slice(&0.37f64.to_bits().to_le_bytes());
    cx.mem[0x110..0x118].copy_from_slice(&0.5f64.to_bits().to_le_bytes());
    cx.mem[0x118..0x120].copy_from_slice(&0.125f64.to_bits().to_le_bytes());
    let srx = ros.run(&cx).unwrap();
    let want_x87 = read_f64(&srx.mem, 0x200);
    for features in [Features::MODERN, Features::BASELINE] {
        let (_g, mut fl) = armor_with(Options {
            features,
            ..Options::default()
        });
        let sf = fl.run(&cx).unwrap();
        let got = read_f64(&sf.mem, 0x200);
        assert!(
            (got - want_x87).abs() < 1e-12,
            "x87_arith afp={}: got={got:.17e} want={want_x87:.17e}",
            features.afp
        );
    }

    // Time x87_arith (200,000 iterations) on MODERN and BASELINE.
    let mut x87_mem = [0.25f64, 0.37, 0.5, 0.125, 0.0];
    let mut run_x87 = |features: Features, iters: u64| -> (f64, f64) {
        let (_g, mut fl) = armor_with(Options {
            features,
            ..Options::default()
        });
        let base = CODE_BASE;
        let end = base + x87_arith.len() as u64;
        let fetch = slice_fetch(base, &x87_arith);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        // Warm up JIT cache.
        {
            let base_ptr = x87_mem.as_ptr() as u64;
            let out_ptr = (&mut x87_mem[4] as *mut f64) as u64;
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RCX] = 4;
            st.gpr[RBX] = base_ptr;
            st.gpr[2] = out_ptr;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            st.reset_x87();
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        }
        let t0 = std::time::Instant::now();
        {
            let base_ptr = x87_mem.as_ptr() as u64;
            let out_ptr = (&mut x87_mem[4] as *mut f64) as u64;
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RCX] = iters;
            st.gpr[RBX] = base_ptr;
            st.gpr[2] = out_ptr;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            st.reset_x87();
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        }
        (t0.elapsed().as_secs_f64() * 1000.0, x87_mem[4])
    };
    let (x87_p_ms, x87_p_val) = run_x87(Features::MODERN, 200_000);
    let (x87_b_ms, x87_b_val) = run_x87(Features::BASELINE, 200_000);
    assert_eq!(x87_p_val.to_bits(), x87_b_val.to_bits());

    // 2. fp32 scalar loop (movss + mulss + addss + sqrtss + divss + subss + movss):
    //    exercises upper_zero_s eliding InsLane0 on Features::BASELINE (!afp).
    #[rustfmt::skip]
    let fp32_loop: [u8; 40] = [
        // loop (offset 0):
        0xf3, 0x0f, 0x10, 0x0e,       // movss xmm1, [rsi]
        0xf3, 0x0f, 0x59, 0xca,       // mulss xmm1, xmm2
        0xf3, 0x0f, 0x58, 0xcb,       // addss xmm1, xmm3
        0xf3, 0x0f, 0x51, 0xc9,       // sqrtss xmm1, xmm1
        0xf3, 0x0f, 0x5e, 0xcc,       // divss xmm1, xmm4
        0xf3, 0x0f, 0x5c, 0xca,       // subss xmm1, xmm2
        0xf3, 0x0f, 0x58, 0xcb,       // addss xmm1, xmm3
        0xf3, 0x0f, 0x11, 0x0f,       // movss [rdi], xmm1
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xda,                   // jnz loop (-38 -> offset 0)
        0x90, 0x90,                   // nop; nop
    ];
    let mut cf = case(&fp32_loop);
    cf.gpr[RCX] = 8;
    cf.gpr[6] = MEM_BASE + 0x100; // rsi
    cf.gpr[7] = MEM_BASE + 0x100; // rdi (in-place feedback)
    cf.mem[0x100..0x104].copy_from_slice(&1.5f32.to_bits().to_le_bytes());
    cf.xmm[2] = 0.75f32.to_bits() as u128;
    cf.xmm[3] = 1.25f32.to_bits() as u128;
    cf.xmm[4] = 1.5f32.to_bits() as u128;
    assert_matches_rosetta_both(&mut ros, &cf, 0x110);

    let run_fp32 = |features: Features, iters: u64| -> (f64, u32) {
        let mut slot = [1.5f32; 2];
        let (_g, mut fl) = armor_with(Options {
            features,
            ..Options::default()
        });
        let base = CODE_BASE;
        let end = base + fp32_loop.len() as u64;
        let fetch = slice_fetch(base, &fp32_loop);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        let mut exec = |n: u64| {
            slot[0] = 1.5;
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RCX] = n;
            st.gpr[6] = slot.as_ptr() as u64;
            st.gpr[7] = slot.as_mut_ptr() as u64;
            st.xmm = [0; 16];
            st.xmm[2] = 0.75f32.to_bits() as u128;
            st.xmm[3] = 1.25f32.to_bits() as u128;
            st.xmm[4] = 1.5f32.to_bits() as u128;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        };
        exec(4);
        let t0 = std::time::Instant::now();
        exec(iters);
        (t0.elapsed().as_secs_f64() * 1000.0, slot[0].to_bits())
    };
    let (fp32_p_ms, fp32_p_bits) = run_fp32(Features::MODERN, 500_000);
    let (fp32_b_ms, fp32_b_bits) = run_fp32(Features::BASELINE, 500_000);
    assert_eq!(fp32_p_bits, fp32_b_bits);

    // 3. rdtsc tight loop (500,000 iters).
    #[rustfmt::skip]
    let rdtsc_loop: [u8; 11] = [
        0x0f, 0x31,                   // rdtsc
        0x49, 0x01, 0xc0,             // add r8, rax
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf5,                   // jnz -11
    ];
    let rdtsc_ms = {
        let (_g, mut fl) = armor_with(Options::default());
        let base = CODE_BASE;
        let end = base + rdtsc_loop.len() as u64;
        let fetch = slice_fetch(base, &rdtsc_loop);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        let mut exec = |n: u64| {
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RCX] = n;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        };
        exec(10);
        let t0 = std::time::Instant::now();
        exec(500_000);
        t0.elapsed().as_secs_f64() * 1000.0
    };

    std::eprintln!(
        "microbench: x87_arith(200k) modern={x87_p_ms:.2}ms baseline={x87_b_ms:.2}ms | \
         fp32(500k) modern={fp32_p_ms:.2}ms baseline={fp32_b_ms:.2}ms | \
         rdtsc(500k)={rdtsc_ms:.2}ms"
    );
}

fn assert_matches_rosetta_full(
    ros: &mut armor_oracle::process::Process,
    c: &Case,
    mem_check_len: usize,
    expect_single_region: bool,
) {
    let sr = ros.run(c).unwrap();
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut f) = armor_with(Options {
            features,
            ..Options::default()
        });
        let sf = f.run(c).unwrap();
        assert_eq!(sf.gpr, sr.gpr, "GPR mismatch (afp={})", features.afp);
        assert_eq!(sf.xmm, sr.xmm, "XMM mismatch (afp={})", features.afp);
        assert_eq!(
            sf.rflags & 0x8d5,
            sr.rflags & 0x8d5,
            "RFLAGS mismatch (afp={}): armor={:#x} rosetta={:#x}",
            features.afp,
            sf.rflags & 0x8d5,
            sr.rflags & 0x8d5
        );
        assert_eq!(
            &sf.mem[..mem_check_len],
            &sr.mem[..mem_check_len],
            "mem mismatch (afp={})",
            features.afp
        );
        if expect_single_region {
            assert_eq!(
                f.cache
                    .stats
                    .compiles
                    .load(core::sync::atomic::Ordering::Relaxed),
                1,
                "expected 1 compiled region for multi-block DAG (afp={})",
                features.afp
            );
        }
    }
}

#[test]
fn multiblock_dag_shapes_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. if-then short skip (live GPRs, XMMs, flags carried across skip & read via adc + setp).
    #[rustfmt::skip]
    let if_then = [
        0x85, 0xc0,                   // 0x00: test eax, eax
        0x74, 0x0c,                   // 0x02: jz +12 -> 0x10 (skip)
        0x48, 0x01, 0xd3,             // 0x04: add rbx, rdx
        0xf3, 0x0f, 0x58, 0xc1,       // 0x07: addss xmm0, xmm1
        0x48, 0x83, 0xc3, 0x07,       // 0x0b: add rbx, 7 (sets CF/PF/AF/ZF/SF/OF)
        0x90,                         // 0x0f: nop
        // merge (0x10):
        0x49, 0x11, 0xd8,             // 0x10: adc r8, rbx (reads CF across merge!)
        0x0f, 0x9a, 0xc1,             // 0x13: setp cl     (reads PF across merge!)
        0xf3, 0x0f, 0x59, 0xc2,       // 0x16: mulss xmm0, xmm2
    ];
    for eax in [0u64, 1] {
        for rflags in [0x02u64, 0x8d5, 0x05, 0x11] {
            let mut c = case(&if_then);
            c.gpr[RAX] = eax;
            c.gpr[RBX] = 0xffff_ffff_ffff_fffc;
            c.gpr[2] = 9; // rdx
            c.gpr[8] = 0x1234_5678;
            c.rflags = rflags;
            c.xmm[0] = 0xdead_beef_0000_0000_0000_0000_3fc0_0000u128; // 1.5f32 + nonzero upper
            c.xmm[1] = 2.25f32.to_bits() as u128;
            c.xmm[2] = 0.5f32.to_bits() as u128;
            assert_matches_rosetta_full(&mut ros, &c, 0x100, true);
        }
    }

    // 2. if-then-else diamond with live GPRs, XMMs, flags, AND asymmetric stack ops.
    #[rustfmt::skip]
    let diamond = [
        0x48, 0x85, 0xc0,             // 0x00: test rax, rax
        0x74, 0x16,                   // 0x03: jz +22 -> 0x1b (else)
        // then (0x05):
        0x53,                         // 0x05: push rbx
        0x48, 0x83, 0xec, 0x10,       // 0x06: sub rsp, 0x10
        0x48, 0x89, 0x14, 0x24,       // 0x0a: mov [rsp], rdx
        0x48, 0x01, 0xd3,             // 0x0e: add rbx, rdx
        0x66, 0x0f, 0xfe, 0xc1,       // 0x11: paddd xmm0, xmm1
        0x48, 0x83, 0xc4, 0x18,       // 0x15: add rsp, 0x18
        0xeb, 0x15,                   // 0x19: jmp +21 -> 0x30 (merge)
        // else (0x1b):
        0x52,                         // 0x1b: push rdx
        0x48, 0x83, 0xec, 0x20,       // 0x1c: sub rsp, 0x20
        0x48, 0x89, 0x1c, 0x24,       // 0x20: mov [rsp], rbx
        0x48, 0x29, 0xd3,             // 0x24: sub rbx, rdx
        0x66, 0x0f, 0xfa, 0xc2,       // 0x27: psubd xmm0, xmm2
        0x48, 0x83, 0xc4, 0x28,       // 0x2b: add rsp, 0x28
        0x90,                         // 0x2f: nop
        // merge (0x30):
        0x49, 0x11, 0xd8,             // 0x30: adc r8, rbx
        0x49, 0x0f, 0x4f, 0xc8,       // 0x33: cmovg r9, r8
        0x66, 0x0f, 0xef, 0xc3,       // 0x37: pxor xmm0, xmm3
    ];
    for eax in [0u64, 1] {
        let mut c = case(&diamond);
        c.gpr[RAX] = eax;
        c.gpr[RBX] = 0x1122_3344_5566_7788;
        c.gpr[2] = 0x0000_0000_fedc_ba98; // rdx
        c.gpr[8] = 0x5555_aaaa;
        c.gpr[9] = 0x9999_1111;
        c.xmm[0] = 0x0001_0002_0003_0004_0005_0006_0007_0008;
        c.xmm[1] = 0x0000_0001_0000_0002_0000_0003_0000_0004;
        c.xmm[2] = 0x0000_0010_0000_0020_0000_0030_0000_0040;
        c.xmm[3] = 0x0f0f_0f0f_f0f0_f0f0_aaaa_5555_1234_5678;
        assert_matches_rosetta_full(&mut ros, &c, 0x1800, true);
    }

    // 3. Nested diamonds (all 4 branch outcomes) with live GPR, XMM, and flags across 2 levels.
    #[rustfmt::skip]
    let nested_code = [
        0x85, 0xc0,                   // 0x00: test eax, eax
        0x74, 0x19,                   // 0x02: jz +25 -> 0x1d (outer_else)
        0x85, 0xdb,                   // 0x04: test ebx, ebx
        0x74, 0x0a,                   // 0x06: jz +10 -> 0x12 (inner_else)
        // (1, 1) at 0x08:
        0x48, 0x83, 0xc1, 0x0b,       // 0x08: add rcx, 11
        0x66, 0x0f, 0xfe, 0xc1,       // 0x0c: paddd xmm0, xmm1
        0xeb, 0x28,                   // 0x10: jmp +40 -> 0x3a (merge)
        // (1, 0) at 0x12:
        0x48, 0x83, 0xe9, 0x13,       // 0x12: sub rcx, 19
        0x66, 0x0f, 0xfa, 0xc2,       // 0x16: psubd xmm0, xmm2
        0xeb, 0x1e,                   // 0x1a: jmp +30 -> 0x3a (merge)
        0x90,                         // 0x1c: pad (unreachable)
        // outer_else (0x1d):
        0x85, 0xdb,                   // 0x1d: test ebx, ebx
        0x74, 0x0a,                   // 0x1f: jz +10 -> 0x2b (outer_else_inner_else)
        // (0, 1) at 0x21:
        0x48, 0x83, 0xc1, 0x25,       // 0x21: add rcx, 37
        0x66, 0x0f, 0xeb, 0xc1,       // 0x25: por xmm0, xmm1
        0xeb, 0x0f,                   // 0x29: jmp +15 -> 0x3a (merge)
        // (0, 0) at 0x2b:
        0x48, 0x83, 0xe9, 0x29,       // 0x2b: sub rcx, 41
        0x66, 0x0f, 0xef, 0xc2,       // 0x2f: pxor xmm0, xmm2
        0x48, 0x01, 0xd1,             // 0x33: add rcx, rdx
        0x48, 0x01, 0xca,             // 0x36: add rdx, rcx
        0x90,                         // 0x39: nop
        // merge (0x3a):
        0x49, 0x11, 0xc8,             // 0x3a: adc r8, rcx
        0x0f, 0x98, 0xc0,             // 0x3d: sets al
        0x66, 0x0f, 0xfe, 0xc3,       // 0x40: paddd xmm0, xmm3
    ];
    for eax in [0u64, 1] {
        for ebx in [0u64, 1] {
            let mut c = case(&nested_code);
            c.gpr[RAX] = eax;
            c.gpr[RBX] = ebx;
            c.gpr[RCX] = 100;
            c.gpr[2] = 0x7fff_ffff_ffff_fffe; // rdx
            c.gpr[8] = 5;
            c.xmm[0] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
            c.xmm[1] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
            c.xmm[2] = 0xf0e0_d0c0_b0a0_9080_7060_5040_3020_1000;
            c.xmm[3] = 0x0000_0001_0000_0001_0000_0001_0000_0001;
            assert_matches_rosetta_full(&mut ros, &c, 0x100, true);
        }
    }

    // 4. Chained forward `jmp`s skipping invalid/ud2 bytes in the gaps!
    #[rustfmt::skip]
    let jmp_chain = [
        0x48, 0x83, 0xc0, 0x03,       // 0x00: add rax, 3
        0xeb, 0x04,                   // 0x04: jmp +4 -> 0x0a
        0x0f, 0x0b, 0x06, 0xff,       // 0x06: ud2; invalid; junk (skipped!)
        0x48, 0x01, 0xd8,             // 0x0a: add rax, rbx
        0xeb, 0x02,                   // 0x0d: jmp +2 -> 0x11
        0x0f, 0x0b,                   // 0x0f: ud2 (skipped!)
        0x48, 0x29, 0xc8,             // 0x11: sub rax, rcx
    ];
    let mut cj = case(&jmp_chain);
    cj.gpr[RAX] = 10;
    cj.gpr[RBX] = 0x1000;
    cj.gpr[RCX] = 0x2000;
    assert_matches_rosetta_full(&mut ros, &cj, 0x100, true);

    // 5. x87 across internal branch boundary (flush before branch, reload in arm/merge).
    #[rustfmt::skip]
    let x87_branch = [
        0xdb, 0xe3,                   // fninit
        0xdd, 0x03,                   // fld qword [rbx]
        0x85, 0xc0,                   // test eax, eax
        0x74, 0x03,                   // jz +3 (skip)
        0xdc, 0x43, 0x08,             // fadd qword [rbx+8]
        0xdd, 0x1a,                   // fstp qword [rdx]
    ];
    for eax in [0u64, 1] {
        let mut cx = case(&x87_branch);
        cx.gpr[RAX] = eax;
        cx.gpr[RBX] = MEM_BASE + 0x100;
        cx.gpr[2] = MEM_BASE + 0x200;
        cx.mem[0x100..0x108].copy_from_slice(&3.5f64.to_bits().to_le_bytes());
        cx.mem[0x108..0x110].copy_from_slice(&1.25f64.to_bits().to_le_bytes());
        let sr = ros.run(&cx).unwrap();
        let want = read_f64(&sr.mem, 0x200);
        for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
            let (_g, mut f) = armor_with(Options {
                features,
                ..Options::default()
            });
            let sf = f.run(&cx).unwrap();
            assert_eq!(read_f64(&sf.mem, 0x200).to_bits(), want.to_bits());
            assert_eq!(
                f.cache
                    .stats
                    .compiles
                    .load(core::sync::atomic::Ordering::Relaxed),
                1
            );
        }
    }
}

#[test]
fn multiblock_fault_recovery_and_i2_sp_in_then_else_and_merge() {
    use core::sync::atomic::Ordering::Relaxed;
    const RDX: usize = 2;
    const RSP: usize = 4;
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // Single multi-block diamond with asymmetric stack allocation in `then` vs `else`,
    // live GPRs/XMMs/flags, and 3 distinct memory accesses (in `then`, `else`, and `merge`)
    // that we can individually point to unmapped 0 or a 16B-crossing address (SIGBUS)!
    //   rax != 0 -> then: push r12; sub rsp, 0x20; mov [rsp], rbx; add rbx, 0x11;
    //                     paddd xmm0, xmm1; mov r11, [r8]; jmp merge
    //   rax == 0 -> else: push r13; sub rsp, 0x40; mov [rsp], rdx; sub rbx, 0x22;
    //                     psubd xmm0, xmm2; mov r11, [r9]
    //   merge:            mov r14, [r10]; adc r14, rbx
    #[rustfmt::skip]
    let code = [
        0x48, 0x85, 0xc0,             // 0x00: test rax, rax
        0x74, 0x19,                   // 0x03: jz +25 -> 0x1e (else)
        // then (0x05):
        0x41, 0x54,                   // 0x05: push r12
        0x48, 0x83, 0xec, 0x20,       // 0x07: sub rsp, 0x20       (rsp = rsp0 - 0x28)
        0x48, 0x89, 0x1c, 0x24,       // 0x0b: mov [rsp], rbx
        0x48, 0x83, 0xc3, 0x11,       // 0x0f: add rbx, 0x11       (sets flags)
        0x66, 0x0f, 0xfe, 0xc1,       // 0x13: paddd xmm0, xmm1
        0x4d, 0x8b, 0x18,             // 0x17: mov r11, [r8]       <- THEN FAULT PC = +0x17
        0xeb, 0x19,                   // 0x1a: jmp +25 -> 0x35 (merge)
        0x90, 0x90,                   // 0x1c: pad
        // else (0x1e):
        0x41, 0x55,                   // 0x1e: push r13
        0x48, 0x83, 0xec, 0x40,       // 0x20: sub rsp, 0x40       (rsp = rsp0 - 0x48)
        0x48, 0x89, 0x14, 0x24,       // 0x24: mov [rsp], rdx
        0x48, 0x83, 0xeb, 0x22,       // 0x28: sub rbx, 0x22       (sets flags)
        0x66, 0x0f, 0xfa, 0xc2,       // 0x2c: psubd xmm0, xmm2
        0x4d, 0x8b, 0x19,             // 0x30: mov r11, [r9]       <- ELSE FAULT PC = +0x30
        0x90, 0x90,                   // 0x33: nop; nop
        // merge (0x35):
        0x4d, 0x8b, 0x32,             // 0x35: mov r14, [r10]      <- MERGE FAULT PC = +0x35
        0x49, 0x11, 0xde,             // 0x38: adc r14, rbx
    ];

    let make_case = |rax: u64, r8: u64, r9: u64, r10: u64| {
        let mut c = case(&code);
        c.gpr[RAX] = rax;
        c.gpr[RBX] = 0x0000_0000_0000_000f; // 0x0f + 0x11 = 0x20 (AF=1), 0x0f - 0x22 = -0x13 (CF=1,SF=1,AF=1)
        c.gpr[RDX] = 0xaaaa_bbbb_cccc_dddd;
        c.gpr[8] = r8;
        c.gpr[9] = r9;
        c.gpr[10] = r10;
        c.gpr[12] = 0x1212_3434_5656_7878;
        c.gpr[13] = 0x9a9a_bcbc_dede_f0f0;
        c.xmm[0] = 0x0000_000a_0000_000b_0000_000c_0000_000d;
        c.xmm[1] = 0x0000_0001_0000_0002_0000_0003_0000_0004;
        c.xmm[2] = 0x0000_0002_0000_0003_0000_0004_0000_0005;
        c.mem[0x100..0x108].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());
        c.mem[0x110..0x118].copy_from_slice(&0x9999_aaaa_bbbb_ccccu64.to_le_bytes());
        c
    };
    let good = MEM_BASE + 0x100;

    // 1. SIGSEGV in `then` (0x17), `else` (0x30), `merge` via `then` (0x35), and `merge` via `else` (0x35).
    for (label, rax, r8, r9, r10, want_off, want_rsp_delta) in [
        ("then", 1, 0, good, good, 0x17u64, 0x28u64),
        ("else", 0, good, 0, good, 0x30u64, 0x48u64),
        ("merge_from_then", 1, good, good, 0, 0x35u64, 0x28u64),
        ("merge_from_else", 0, good, good, 0, 0x35u64, 0x48u64),
    ] {
        let c = make_case(rax, r8, r9, r10);
        let rsp0 = c.gpr[RSP];
        let want_rsp = rsp0 - want_rsp_delta;
        let er = ros.run(&c).unwrap_err();
        assert_eq!(er.kind, FaultKind::Access, "{label}: rosetta fault kind");
        let sr = er.state.expect("rosetta fault state");

        for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
            let (_g, mut f) = armor_with(Options {
                features,
                ..Options::default()
            });
            fault::LAST_FAULT_SP.store(0, Relaxed);
            let ef = f.run(&c).unwrap_err();
            let hw_sp = fault::LAST_FAULT_SP.load(Relaxed);
            assert_eq!(
                (ef.kind, ef.rip),
                (FaultKind::Access, Some(CODE_BASE + want_off)),
                "{label} (afp={})",
                features.afp
            );
            let sf = ef.state.expect("armor exact fault state");
            assert_eq!(
                sf.gpr, sr.gpr,
                "{label} GPR mismatch (afp={})",
                features.afp
            );
            assert_eq!(
                sf.xmm, sr.xmm,
                "{label} XMM mismatch (afp={})",
                features.afp
            );
            assert_eq!(
                sf.rflags & 0x8d5,
                sr.rflags & 0x8d5,
                "{label} RFLAGS mismatch (afp={}): armor={:#x} rosetta={:#x}",
                features.afp,
                sf.rflags & 0x8d5,
                sr.rflags & 0x8d5
            );
            assert_eq!(sf.gpr[RSP], want_rsp, "{label}: guest RSP");
            assert!(
                hw_sp != 0 && hw_sp <= want_rsp,
                "{label} (afp={}): I2 violated: hw_sp={hw_sp:#x} > guest_rsp={want_rsp:#x}",
                features.afp
            );
            assert_eq!(
                f.cache.stats.compiles.load(Relaxed),
                1,
                "{label}: expected 1 multi-block region"
            );
        }
    }

    // 2. Resumable SIGBUS (16B-crossing load) inside `then`, `else`, and `merge` (from both arms).
    let cross = MEM_BASE + 13;
    for (label, rax, r8, r9, r10, want_rsp_delta) in [
        ("sigbus_then", 1, cross, good, good, 0x28u64),
        ("sigbus_else", 0, good, cross, good, 0x48u64),
        ("sigbus_merge_from_then", 1, good, good, cross, 0x28u64),
        ("sigbus_merge_from_else", 0, good, good, cross, 0x48u64),
    ] {
        let mut c = make_case(rax, r8, r9, r10);
        c.mem[13..21].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        let want_rsp = c.gpr[RSP] - want_rsp_delta;
        let sr = ros.run(&c).unwrap();
        let (_g, mut f) = armor();
        fault::LAST_FAULT_SP.store(0, Relaxed);
        let n0 = fault::EMULATED.load(Relaxed);
        let sf = f.run(&c).unwrap();
        let hw_sp = fault::LAST_FAULT_SP.load(Relaxed);
        assert_eq!(fault::EMULATED.load(Relaxed), n0 + 1, "{label}");
        assert_eq!(sf.gpr, sr.gpr, "{label} GPR");
        assert_eq!(sf.xmm, sr.xmm, "{label} XMM");
        assert_eq!(sf.rflags & 0x8d5, sr.rflags & 0x8d5, "{label} RFLAGS");
        assert!(
            hw_sp != 0 && hw_sp <= want_rsp,
            "{label}: I2 violated on SIGBUS: hw_sp={hw_sp:#x} > guest_rsp={want_rsp:#x}"
        );
    }
}

#[test]
fn multiblock_microbenchmarks_and_rosetta_checks() {
    use armor_core::Features;
    use core::sync::atomic::Ordering::Relaxed;
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. fp32-style 3-branch particle bounds loop:
    //    pos += vel;
    //    if pos < 0.0   { pos = 0.0; vel = -vel; }
    //    if pos > max   { pos = max; vel = -vel; }
    //    if vel < -lim  { vel *= damp; }
    //    (xmm0=pos, xmm1=vel, xmm2=0.0, xmm3=max, xmm4=-lim, xmm5=damp, xmm6=sign_mask)
    #[rustfmt::skip]
    let fp32_particle: [u8; 52] = [
        // loop (0x00):
        0xf3, 0x0f, 0x58, 0xc1,       // 0x00: addss xmm0, xmm1
        0x0f, 0x2e, 0xc2,             // 0x04: ucomiss xmm0, xmm2   (pos vs 0.0)
        0x73, 0x07,                   // 0x07: jae +7 -> 0x10
        0x0f, 0x28, 0xc2,             // 0x09: movaps xmm0, xmm2
        0x0f, 0x57, 0xce,             // 0x0c: xorps xmm1, xmm6     (vel = -vel)
        0x90,                         // 0x0f: nop
        // branch 2 (0x10):
        0x0f, 0x2e, 0xc3,             // 0x10: ucomiss xmm0, xmm3   (pos vs max)
        0x76, 0x07,                   // 0x13: jbe +7 -> 0x1c
        0x0f, 0x28, 0xc3,             // 0x15: movaps xmm0, xmm3
        0x0f, 0x57, 0xce,             // 0x18: xorps xmm1, xmm6     (vel = -vel)
        0x90,                         // 0x1b: nop
        // branch 3 (0x1c):
        0x0f, 0x2e, 0xcc,             // 0x1c: ucomiss xmm1, xmm4   (vel vs -lim)
        0x73, 0x04,                   // 0x1f: jae +4 -> 0x25
        0xf3, 0x0f, 0x59, 0xcd,       // 0x21: mulss xmm1, xmm5     (vel *= damp)
        // store + loop tail (0x25):
        0xf3, 0x0f, 0x11, 0x07,       // 0x25: movss [rdi], xmm0
        0xf3, 0x0f, 0x11, 0x4f, 0x04, // 0x29: movss [rdi+4], xmm1
        0x48, 0x83, 0xe9, 0x01,       // 0x2e: sub rcx, 1
        0x75, 0xcc,                   // 0x32: jnz loop (-52 -> 0x00)
    ];
    let mut cp = case(&fp32_particle);
    cp.gpr[RCX] = 64;
    cp.gpr[7] = MEM_BASE + 0x100; // rdi
    cp.xmm[0] = 0.5f32.to_bits() as u128;
    cp.xmm[1] = 0.37f32.to_bits() as u128;
    cp.xmm[2] = 0.0f32.to_bits() as u128;
    cp.xmm[3] = 1.0f32.to_bits() as u128;
    cp.xmm[4] = (-0.25f32).to_bits() as u128;
    cp.xmm[5] = 0.99f32.to_bits() as u128;
    cp.xmm[6] = 0x8000_0000u128;
    assert_matches_rosetta_full(&mut ros, &cp, 0x110, false);

    // 2. lz4-style short-branch token/match decoder loop:
    //    token = buf[rsi & 0xff];
    //    lit = token >> 4;   if lit == 15 { lit += buf[(rsi+1) & 0xff]; }
    //    mlen = token & 15;  if mlen == 15 { mlen += buf[(rsi+2) & 0xff]; }
    //    acc += (lit << 3) ^ mlen; rsi++; loop rcx times.
    #[rustfmt::skip]
    let lz4_buf: [u8; 62] = [
        // loop (0x00):
        0x48, 0x89, 0xf2,             // 0x00: mov rdx, rsi
        0x81, 0xe2, 0xff, 0x00, 0x00, 0x00, // 0x03: and edx, 0xff
        0x0f, 0xb6, 0x04, 0x17,       // 0x09: movzx eax, byte [rdi+rdx]
        0x89, 0xc3,                   // 0x0d: mov ebx, eax
        0xc1, 0xeb, 0x04,             // 0x0f: shr ebx, 4         (lit)
        0x83, 0xfb, 0x0f,             // 0x12: cmp ebx, 15
        0x75, 0x07,                   // 0x15: jne +7 -> 0x1e
        0x0f, 0xb6, 0x6c, 0x17, 0x01, // 0x17: movzx ebp, byte [rdi+rdx+1]
        0x01, 0xeb,                   // 0x1c: add ebx, ebp
        // merge1 (0x1e):
        0x83, 0xe0, 0x0f,             // 0x1e: and eax, 15        (mlen)
        0x83, 0xf8, 0x0f,             // 0x21: cmp eax, 15
        0x75, 0x07,                   // 0x24: jne +7 -> 0x2d
        0x0f, 0xb6, 0x6c, 0x17, 0x02, // 0x26: movzx ebp, byte [rdi+rdx+2]
        0x01, 0xe8,                   // 0x2b: add eax, ebp
        // merge2 (0x2d):
        0xc1, 0xe3, 0x03,             // 0x2d: shl ebx, 3
        0x31, 0xc3,                   // 0x30: xor ebx, eax
        0x49, 0x01, 0xd8,             // 0x32: add r8, rbx
        0x48, 0xff, 0xc6,             // 0x35: inc rsi
        0x48, 0x83, 0xe9, 0x01,       // 0x38: sub rcx, 1
        0x75, 0xc2,                   // 0x3c: jnz loop (-62 -> 0x00)
    ];
    let mut cl = case(&lz4_buf);
    cl.gpr[RCX] = 128;
    cl.gpr[6] = 0; // rsi
    cl.gpr[7] = MEM_BASE + 0x100; // rdi
    for i in 0..260usize {
        // Mix normal tokens and 0xf*/0x*f extended-length tokens.
        cl.mem[0x100 + i] = match i % 5 {
            0 => 0xf3,
            1 => 0x4f,
            2 => 0xff,
            _ => ((i * 37 + 11) & 0xff) as u8,
        };
    }
    assert_matches_rosetta_full(&mut ros, &cl, 0x100, false);

    // 3. Tight self-loop with dead-flag lookahead:
    //    add rax, rdx; xor r8, rax; sub rcx, 1; jnz loop
    #[rustfmt::skip]
    let tight_loop: [u8; 12] = [
        0x48, 0x01, 0xd0,             // 0x00: add rax, rdx
        0x49, 0x31, 0xc0,             // 0x03: xor r8, rax
        0x48, 0x83, 0xe9, 0x01,       // 0x06: sub rcx, 1
        0x75, 0xf4,                   // 0x0a: jnz -12 -> 0x00
    ];
    let mut ct = case(&tight_loop);
    ct.gpr[RAX] = 1;
    ct.gpr[2] = 0x9e37_79b9_7f4a_7c15; // rdx
    ct.gpr[RCX] = 64;
    assert_matches_rosetta_full(&mut ros, &ct, 0x100, false);

    // Measure region compile count, host insts of loop body, and wall time.
    let c_fp32 = armor_core::translate(&fp32_particle, CODE_BASE, &Options::default()).unwrap();
    let c_lz4 = armor_core::translate(&lz4_buf, CODE_BASE, &Options::default()).unwrap();
    let c_tight = armor_core::translate(&tight_loop, CODE_BASE, &Options::default()).unwrap();
    assert_eq!(c_fp32.spills, 0);
    assert_eq!(c_lz4.spills, 0);
    assert_eq!(c_tight.spills, 0);

    let bench_fp32 = |features: Features, iters: u64| -> (f64, u64, u32) {
        let mut out = [0.0f32; 2];
        let (_g, mut fl) = armor_with(Options {
            features,
            ..Options::default()
        });
        let base = CODE_BASE;
        let end = base + fp32_particle.len() as u64;
        let fetch = slice_fetch(base, &fp32_particle);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        let mut exec = |n: u64| {
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RCX] = n;
            st.gpr[7] = out.as_mut_ptr() as u64;
            st.xmm = [0; 16];
            st.xmm[0] = 0.5f32.to_bits() as u128;
            st.xmm[1] = 0.37f32.to_bits() as u128;
            st.xmm[2] = 0.0f32.to_bits() as u128;
            st.xmm[3] = 1.0f32.to_bits() as u128;
            st.xmm[4] = (-0.25f32).to_bits() as u128;
            st.xmm[5] = 0.99f32.to_bits() as u128;
            st.xmm[6] = 0x8000_0000u128;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        };
        exec(64);
        let compiles = fl.cache.stats.compiles.load(Relaxed);
        let t0 = std::time::Instant::now();
        exec(iters);
        (
            t0.elapsed().as_secs_f64() * 1000.0,
            compiles,
            out[0].to_bits(),
        )
    };
    let (fp32_p_ms, fp32_regions, fp32_p_bits) = bench_fp32(Features::MODERN, 500_000);
    let (fp32_b_ms, _, fp32_b_bits) = bench_fp32(Features::BASELINE, 500_000);
    assert_eq!(fp32_p_bits, fp32_b_bits);
    assert_eq!(
        fp32_regions, 1,
        "fp32 3-branch particle loop must compile as 1 region!"
    );

    let (lz4_ms, lz4_regions, _lz4_acc) = {
        let mut table = [0u8; 260];
        for (i, b) in table.iter_mut().enumerate() {
            *b = match i % 5 {
                0 => 0xf3,
                1 => 0x4f,
                2 => 0xff,
                _ => ((i * 37 + 11) & 0xff) as u8,
            };
        }
        let (_g, mut fl) = armor_with(Options::default());
        let base = CODE_BASE;
        let end = base + lz4_buf.len() as u64;
        let fetch = slice_fetch(base, &lz4_buf);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        let mut exec = |n: u64| -> u64 {
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RCX] = n;
            st.gpr[7] = table.as_ptr() as u64;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
            t.state.gpr[8]
        };
        exec(64);
        let compiles = fl.cache.stats.compiles.load(Relaxed);
        let t0 = std::time::Instant::now();
        let acc = exec(500_000);
        (t0.elapsed().as_secs_f64() * 1000.0, compiles, acc)
    };
    assert_eq!(
        lz4_regions, 1,
        "lz4 2-branch loop must compile as 1 region!"
    );

    let (tight_ms, tight_regions) = {
        let (_g, mut fl) = armor_with(Options::default());
        let base = CODE_BASE;
        let end = base + tight_loop.len() as u64;
        let fetch = slice_fetch(base, &tight_loop);
        fl.cache.invalidate(None, base, end + 16);
        let t = fl.thread.as_mut().unwrap();
        let mut exec = |n: u64| {
            let st = &mut t.state;
            st.gpr = [0; 16];
            st.gpr[4] = MEM_BASE + 0x1800;
            st.gpr[RAX] = 1;
            st.gpr[2] = 0x9e37_79b9_7f4a_7c15;
            st.gpr[RCX] = n;
            st.rip = base;
            st.mxcsr = 0x1f80;
            st.fuel = u64::MAX / 2;
            assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        };
        exec(64);
        let compiles = fl.cache.stats.compiles.load(Relaxed);
        let t0 = std::time::Instant::now();
        exec(2_000_000);
        (t0.elapsed().as_secs_f64() * 1000.0, compiles)
    };
    assert_eq!(tight_regions, 1);

    std::eprintln!(
        "multiblock_bench: fp32_particle(500k) regions={fp32_regions} host={}i modern={fp32_p_ms:.2}ms baseline={fp32_b_ms:.2}ms | \
         lz4_match(500k) regions={lz4_regions} host={}i time={lz4_ms:.2}ms | \
         tight_deadflag(2M) regions={tight_regions} host={}i time={tight_ms:.2}ms",
        c_fp32.code.len() / 4,
        c_lz4.code.len() / 4,
        c_tight.code.len() / 4,
    );
}

#[test]
fn multiblock_random_diamonds_match_rosetta() {
    // Deterministic randomized diamond / nested-diamond / high-pressure RA stress test
    // comparing GPRs, XMMs, RFLAGS, and memory bit-for-bit against Rosetta 2.
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let mut rng: u64 = 0x2026_1211_f31d_a9c7;
    fn next(rng: &mut u64) -> u64 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng
    }
    fn emit_ops(rng: &mut u64, dst: &mut Vec<u8>, pool: &[&[u8]], lo: usize, hi: usize) {
        let k = lo + (next(rng) as usize % (hi - lo + 1));
        for _ in 0..k {
            let op = pool[next(rng) as usize % pool.len()];
            dst.extend_from_slice(op);
        }
    }

    // Safe non-faulting x86-64 snippets operating on GPRs (rax..r15 except rsp=4, rdi=7 mem base)
    // and XMM0..XMM7, exercising arithmetic, shifts, flag readers (adc/sbb/cmov/setcc),
    // scalar/packed SSE, register swaps (parallel-move cycles!), and stack ops.
    let arm_ops: &[&[u8]] = &[
        &[0x48, 0x01, 0xd8],             // add rax, rbx
        &[0x48, 0x29, 0xcb],             // sub rbx, rcx
        &[0x48, 0x31, 0xd1],             // xor rcx, rdx
        &[0x49, 0x01, 0xc0],             // add r8, rax
        &[0x4d, 0x29, 0xc1],             // sub r9, r8
        &[0x4d, 0x31, 0xca],             // xor r10, r9
        &[0x4d, 0x01, 0xd3],             // add r11, r10
        &[0x4d, 0x29, 0xdc],             // sub r12, r11
        &[0x4d, 0x01, 0xe5],             // add r13, r12
        &[0x4d, 0x31, 0xee],             // xor r14, r13
        &[0x4d, 0x01, 0xf7],             // add r15, r14
        &[0x48, 0x87, 0xc3],             // xchg rax, rbx (cycle!)
        &[0x48, 0x87, 0xca],             // xchg rcx, rdx (cycle!)
        &[0x4d, 0x87, 0xc1],             // xchg r8, r9   (cycle!)
        &[0x4d, 0x87, 0xd3],             // xchg r10, r11 (cycle!)
        &[0x48, 0x11, 0xd0],             // adc rax, rdx
        &[0x48, 0x19, 0xc3],             // sbb rbx, rax
        &[0x48, 0x0f, 0x4c, 0xc3],       // cmovl rax, rbx
        &[0x4c, 0x0f, 0x45, 0xc1],       // cmovne r8, rcx
        &[0x0f, 0x9a, 0xc6],             // setp sil
        &[0x48, 0xff, 0xc5],             // inc rbp
        &[0x48, 0xff, 0xce],             // dec rsi
        &[0x48, 0x8b, 0x07],             // mov rax, [rdi]
        &[0x48, 0x89, 0x5f, 0x08],       // mov [rdi+8], rbx
        &[0x4c, 0x01, 0x47, 0x10],       // add [rdi+0x10], r8
        &[0x66, 0x0f, 0xfe, 0xc1],       // paddd xmm0, xmm1
        &[0x66, 0x0f, 0xfa, 0xca],       // psubd xmm1, xmm2
        &[0x66, 0x0f, 0xef, 0xd3],       // pxor xmm2, xmm3
        &[0x0f, 0x28, 0xdc],             // movaps xmm3, xmm4
        &[0xf3, 0x0f, 0x58, 0xc5],       // addss xmm0, xmm5
        &[0xf3, 0x0f, 0x59, 0xce],       // mulss xmm1, xmm6
        &[0x0f, 0x2e, 0xc1],             // ucomiss xmm0, xmm1
        &[0x50, 0x58],                   // push rax; pop rax
        &[0x53, 0x48, 0x83, 0xc4, 0x08], // push rbx; add rsp, 8
    ];
    let merge_ops: &[&[u8]] = &[
        &[0x48, 0x11, 0xd8],       // adc rax, rbx (reads CF across merge)
        &[0x48, 0x19, 0xca],       // sbb rdx, rcx (reads CF across merge)
        &[0x0f, 0x9a, 0xc0],       // setp al      (reads PF across merge)
        &[0x49, 0x0f, 0x4f, 0xc0], // cmovg rax, r8
        &[0x4c, 0x01, 0xc8],       // add rax, r9  (kills all flags!)
        &[0x4d, 0x31, 0xd3],       // xor r11, r10 (kills all flags!)
        &[0x66, 0x0f, 0xfe, 0xc2], // paddd xmm0, xmm2
        &[0xf3, 0x0f, 0x58, 0xc9], // addss xmm1, xmm1
        &[0x48, 0x89, 0x47, 0x18], // mov [rdi+0x18], rax
    ];
    let jcc_ops: &[u8] = &[
        0x74, 0x75, 0x72, 0x73, 0x78, 0x79, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0x7f,
    ];

    let mut cases = Vec::with_capacity(160);
    for idx in 0..80usize {
        let mut code = Vec::new();

        // Preamble: set initial flags cleanly (avoiding undefined AF reads by using add/sub/cmp).
        code.extend_from_slice(&[0x48, 0x39, 0xd8]); // cmp rax, rbx
        let shape = idx % 3;
        if shape == 0 {
            // Simple if-then-else diamond.
            let mut then_arm = Vec::new();
            emit_ops(&mut rng, &mut then_arm, arm_ops, 2, 6);
            let mut else_arm = Vec::new();
            emit_ops(&mut rng, &mut else_arm, arm_ops, 2, 6);
            let jcc = jcc_ops[next(&mut rng) as usize % jcc_ops.len()];
            // jcc else (rel8 = then_arm.len() + 2 for jmp)
            code.push(jcc);
            code.push((then_arm.len() + 2) as u8);
            code.extend_from_slice(&then_arm);
            code.push(0xeb); // jmp merge
            code.push(else_arm.len() as u8);
            code.extend_from_slice(&else_arm);
            emit_ops(&mut rng, &mut code, merge_ops, 1, 3);
        } else if shape == 1 {
            // Two back-to-back short skips + forward jmp chain.
            for _ in 0..2 {
                let mut skip_arm = Vec::new();
                emit_ops(&mut rng, &mut skip_arm, arm_ops, 1, 4);
                let jcc = jcc_ops[next(&mut rng) as usize % jcc_ops.len()];
                code.push(jcc);
                code.push(skip_arm.len() as u8);
                code.extend_from_slice(&skip_arm);
                emit_ops(&mut rng, &mut code, merge_ops, 1, 2);
            }
            code.extend_from_slice(&[0xeb, 0x02, 0x0f, 0x0b]); // jmp +2 over ud2
            emit_ops(&mut rng, &mut code, merge_ops, 1, 2);
        } else {
            // Nested if-else inside then arm, merging into a single tail.
            let mut arm_tt = Vec::new();
            emit_ops(&mut rng, &mut arm_tt, arm_ops, 2, 4);
            let mut arm_tf = Vec::new();
            emit_ops(&mut rng, &mut arm_tf, arm_ops, 2, 4);
            let mut arm_f = Vec::new();
            emit_ops(&mut rng, &mut arm_f, arm_ops, 2, 4);

            let jcc1 = jcc_ops[next(&mut rng) as usize % jcc_ops.len()];
            let jcc2 = jcc_ops[next(&mut rng) as usize % jcc_ops.len()];
            // Inner block: cmp rcx, rdx (3B) + jcc2 arm_tf (2B) + arm_tt + jmp merge (2B) + arm_tf + jmp merge (2B)
            let inner_len = 3 + 2 + arm_tt.len() + 2 + arm_tf.len() + 2;
            code.push(jcc1);
            code.push(inner_len as u8);
            code.extend_from_slice(&[0x48, 0x39, 0xd1]); // cmp rcx, rdx
            code.push(jcc2);
            code.push((arm_tt.len() + 2) as u8);
            code.extend_from_slice(&arm_tt);
            code.push(0xeb);
            code.push((arm_tf.len() + 2 + arm_f.len()) as u8);
            code.extend_from_slice(&arm_tf);
            code.push(0xeb);
            code.push(arm_f.len() as u8);
            code.extend_from_slice(&arm_f);
            emit_ops(&mut rng, &mut code, merge_ops, 1, 3);
        }

        // Run each generated DAG with 2 different initial states (to hit multiple arms).
        for variant in 0..2 {
            let mut c = case(&code);
            for r in 0..16 {
                if r != 4 && r != 7 {
                    c.gpr[r] = next(&mut rng);
                }
            }
            c.gpr[7] = MEM_BASE + 0x100; // rdi
            if variant == 1 {
                c.gpr[RAX] = c.gpr[RBX]; // force Z=1 / different branch
            }
            for x in 0..8 {
                let f = ((next(&mut rng) % 200) as f32 - 100.0) * 0.25;
                c.xmm[x] = (next(&mut rng) as u128) << 64 | (f.to_bits() as u128);
            }
            c.rflags = (next(&mut rng) & 0x8d5) | 2;
            for b in &mut c.mem[0x100..0x140] {
                *b = next(&mut rng) as u8;
            }
            let sr = ros.run(&c).unwrap();
            cases.push((idx, variant, c, sr));
        }
    }

    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let (_g, mut fl) = armor_with(Options {
            features,
            ..Options::default()
        });
        for (idx, variant, c, sr) in &cases {
            if !features.afp && idx % 4 != 0 {
                continue;
            }
            let sf = fl.run(c).unwrap();
            assert_eq!(
                sf.gpr, sr.gpr,
                "case {idx}.{variant} afp={} GPR mismatch",
                features.afp
            );
            assert_eq!(
                sf.xmm, sr.xmm,
                "case {idx}.{variant} afp={} XMM mismatch",
                features.afp
            );
            assert_eq!(
                sf.rflags & 0x8c5, // ignore AF which is SDM-undefined after xor/and/or
                sr.rflags & 0x8c5,
                "case {idx}.{variant} afp={} RFLAGS mismatch: armor={:#x} rosetta={:#x}",
                features.afp,
                sf.rflags & 0x8d5,
                sr.rflags & 0x8d5
            );
            assert_eq!(
                &sf.mem[0x100..0x140],
                &sr.mem[0x100..0x140],
                "case {idx}.{variant} afp={} mem mismatch",
                features.afp
            );
        }
    }
}

/// Run a case with explicit starting `fuel` and return `(Stop, State, final_fuel)`.
/// When `invalidate` is false, reuses already-linked translations in `f.cache`.
fn run_stop_with_fuel_opt(
    f: &mut Armor,
    c: &Case,
    fuel: u64,
    invalidate: bool,
) -> (Stop, State, u64) {
    let mem = ensure(&mut f.mem, c.mem_base, c.mem.len()).unwrap();
    mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
    let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
    let code = ensure(&mut f.code, c.code_base, c.code.len().max(1)).unwrap();
    code.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
    let t = f.thread.as_mut().unwrap();
    let st: &mut CpuState = &mut t.state;
    st.gpr = c.gpr;
    st.rip = c.code_base;
    st.fuel = fuel;
    st.mxcsr = c.mxcsr;
    st.xmm = c.xmm;
    st.reset_x87();
    st.seg_base = [0, c.mem_base];
    load_flags(st, c.rflags);
    let end = c.code_base + c.code.len() as u64;
    if invalidate {
        f.cache.invalidate(None, c.code_base, end + 16);
    }
    let (jit_lo, jit_hi) = f.cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: f.cache.glue().trap,
        index: f.cache.index(),
        mem_lo,
        mem_hi,
        smc: &*f.cache,
    });
    let fetch = slice_fetch(c.code_base, &c.code);
    let stop = f.cache.run(t, &fetch, Some(end));
    drop(_armed);
    let st: &CpuState = &t.state;
    let final_fuel = st.fuel;
    let state = State {
        gpr: st.gpr,
        rflags: store_flags(st),
        xmm: st.xmm,
        mxcsr: st.mxcsr,
        mem: f
            .mem
            .as_ref()
            .map_or_else(Vec::new, |m| m.bytes()[..c.mem.len()].to_vec()),
    };
    (stop, state, final_fuel)
}

fn run_stop_with_fuel(f: &mut Armor, c: &Case, fuel: u64) -> (Stop, State, u64) {
    run_stop_with_fuel_opt(f, c, fuel, true)
}

#[test]
fn in_region_loops_match_rosetta_and_fault_exact() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. `int_list` pointer-chasing loop (200 nodes, > 3 LOOP_CHUNK yields).
    #[rustfmt::skip]
    let int_list = [
        0x8b, 0x03,                   // mov eax, [rbx]
        0x48, 0x01, 0xc1,             // add rcx, rax
        0x48, 0x8b, 0x5b, 0x08,       // mov rbx, [rbx+8]
        0x48, 0x85, 0xdb,             // test rbx, rbx
        0x75, 0xf2,                   // jnz -14 -> 0
    ];
    let build_list_case = |nodes: usize, bad_at: Option<(usize, u64)>, init_flags: u64| -> Case {
        let mut c = case(&int_list);
        c.mem = vec![0u8; 0x4000];
        c.gpr[4] = MEM_BASE + 0x3800;
        let base_off = 0x100usize;
        for i in 0..nodes {
            let off = base_off + i * 16;
            let val = ((i as u32).wrapping_mul(37).wrapping_add(11)) as u64;
            let next = if i + 1 < nodes {
                MEM_BASE + (base_off + (i + 1) * 16) as u64
            } else {
                0
            };
            c.mem[off..off + 8].copy_from_slice(&val.to_le_bytes());
            c.mem[off + 8..off + 16].copy_from_slice(&next.to_le_bytes());
        }
        c.gpr[RBX] = MEM_BASE + base_off as u64;
        c.gpr[RCX] = 0x1234_5678;
        c.rflags = init_flags;
        if let Some((k, bad_ptr)) = bad_at {
            if k == 0 {
                c.gpr[RBX] = bad_ptr;
            } else {
                let prev = base_off + (k - 1) * 16;
                c.mem[prev + 8..prev + 16].copy_from_slice(&bad_ptr.to_le_bytes());
            }
        }
        c
    };

    let c_list_ok = build_list_case(200, None, 0x8d7);
    let r_list_ok = ros.run(&c_list_ok).unwrap();

    // Mid-iteration faults on `mov eax, [rbx]` at iter 0, 1, 37, 64, 65 (tests iter-0 caller
    // flags AND iter > 0 deferred cold PF/NZCV reconstruction + exact fuel).
    let list_fault_cases: Vec<(usize, Case, armor_oracle::Fault)> = [0usize, 1, 37, 64, 65]
        .into_iter()
        .map(|k| {
            let c = build_list_case(
                100,
                Some((k, 0xdead_0000)),
                if k == 0 { 0x8d7 } else { 0x46 },
            );
            let r = ros.run(&c).unwrap_err();
            (k, c, r)
        })
        .collect();

    // Fault on the SECOND load (`mov rbx, [rbx+8]`) by placing node at end of mapped sandbox!
    let list_fault2_cases: Vec<(usize, Case, armor_oracle::Fault)> = [0usize, 1, 65]
        .into_iter()
        .map(|k| {
            // Node starts at `MEM_BASE + 0x3ffc`: `[rbx]` (4B) is mapped, `[rbx+8]` faults!
            let bad_edge = MEM_BASE + 0x3ffc;
            let mut c = build_list_case(100, Some((k, bad_edge)), 0x206);
            c.mem[0x3ffc..0x4000].copy_from_slice(&0x55aa_1234u32.to_le_bytes());
            let r = ros.run(&c).unwrap_err();
            (k, c, r)
        })
        .collect();

    // 2. Multi-block `fp32_particle` (3-branch forward DAG loop with in-region back-edge).
    #[rustfmt::skip]
    let fp32_particle = [
        0xf3, 0x0f, 0x10, 0x06,       // movss xmm0, [rsi]
        0xf3, 0x0f, 0x58, 0xc1,       // addss xmm0, xmm1
        0x0f, 0x2e, 0xc2,             // ucomiss xmm0, xmm2
        0x76, 0x04,                   // jbe +4
        0xf3, 0x0f, 0x5c, 0xc2,       // subss xmm0, xmm2
        0x0f, 0x2e, 0xc4,             // ucomiss xmm0, xmm4
        0x73, 0x04,                   // jae +4
        0xf3, 0x0f, 0x58, 0xc2,       // addss xmm0, xmm2
        0xf3, 0x0f, 0x11, 0x06,       // movss [rsi], xmm0
        0x48, 0x83, 0xc6, 0x04,       // add rsi, 4
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xd8,                   // jnz -40 -> 0
    ];
    let mut c_fp32 = case(&fp32_particle);
    c_fp32.gpr[6] = MEM_BASE + 0x100; // rsi
    c_fp32.gpr[RCX] = 150;
    c_fp32.xmm[1] = 0.375f32.to_bits() as u128; // dt
    c_fp32.xmm[2] = 10.0f32.to_bits() as u128; // hi
    c_fp32.xmm[4] = (-5.0f32).to_bits() as u128; // lo
    for i in 0..150usize {
        let v = ((i as f32) * 0.25) - 10.0;
        c_fp32.mem[0x100 + i * 4..0x104 + i * 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    let r_fp32 = ros.run(&c_fp32).unwrap();

    // 3. Multi-block `lz4_match` (2-branch loop with early mismatch exit + full match exit).
    #[rustfmt::skip]
    let lz4_match = [
        0x8a, 0x04, 0x0e,             // mov al, [rsi+rcx]
        0x3a, 0x04, 0x0f,             // cmp al, [rdi+rcx]
        0x75, 0x09,                   // jne +9 (early exit)
        0x48, 0x83, 0xc1, 0x01,       // add rcx, 1
        0x48, 0x39, 0xd1,             // cmp rcx, rdx
        0x72, 0xef,                   // jb -17 -> 0
    ];
    let lz4_cases: Vec<(usize, Case, State)> = [0usize, 1, 63, 64, 65, 150, 160]
        .into_iter()
        .map(|mismatch_at| {
            let mut c = case(&lz4_match);
            c.gpr[6] = MEM_BASE + 0x100; // rsi
            c.gpr[7] = MEM_BASE + 0x300; // rdi
            c.gpr[RCX] = 0;
            c.gpr[2] = 155; // rdx (max len)
            for i in 0..160usize {
                let b = (i.wrapping_mul(29).wrapping_add(7) & 0xff) as u8;
                c.mem[0x100 + i] = b;
                c.mem[0x300 + i] = if i == mismatch_at { b ^ 0x55 } else { b };
            }
            let r = ros.run(&c).unwrap();
            (mismatch_at, c, r)
        })
        .collect();

    // 4. `vec_sum` (aligned 150×4 f32 + misaligned #GP at iter 0!).
    #[rustfmt::skip]
    let vec_sum = [
        0x0f, 0x28, 0x0f,             // movaps xmm1, [rdi]
        0x0f, 0x58, 0xc1,             // addps xmm0, xmm1
        0x48, 0x83, 0xc7, 0x10,       // add rdi, 16
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf0,                   // jnz -16 -> 0
    ];
    let mut c_vec = case(&vec_sum);
    c_vec.gpr[7] = MEM_BASE + 0x100; // 16B aligned
    c_vec.gpr[RCX] = 150;
    for i in 0..600usize {
        let v = ((i as f32) - 200.0) * 0.125;
        c_vec.mem[0x100 + i * 4..0x104 + i * 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    let r_vec = ros.run(&c_vec).unwrap();

    let mut c_vec_misaligned = c_vec.clone();
    c_vec_misaligned.gpr[7] = MEM_BASE + 0x104; // misaligned -> #GP at iter 0!
    c_vec_misaligned.rflags = 0x8d7;

    // 5. `atomic_loop` + mid-loop faults on both `lock inc` instructions (testing CF-only fixup!).
    #[rustfmt::skip]
    let atomic_loop = [
        0xf0, 0x48, 0xff, 0x03,       // lock inc qword [rbx]
        0xf0, 0x48, 0xff, 0x01,       // lock inc qword [rcx]
        0x48, 0x83, 0xef, 0x01,       // sub rdi, 1
        0x75, 0xf2,                   // jnz -14 -> 0
    ];
    let mut c_atomic = case(&atomic_loop);
    c_atomic.gpr[RBX] = MEM_BASE + 0x100;
    c_atomic.gpr[RCX] = MEM_BASE + 0x108;
    c_atomic.gpr[7] = 150; // rdi
    c_atomic.mem[0x100..0x108].copy_from_slice(&10u64.to_le_bytes());
    c_atomic.mem[0x108..0x110].copy_from_slice(&20u64.to_le_bytes());
    let r_atomic = ros.run(&c_atomic).unwrap();

    // Fault on `lock inc [rcx]` at iter 0 with CF=1 and CF=0 (verifies `FaultStub 1` preserves CF;
    // Rosetta's SIGSEGV signal context drops back-to-back `lock inc` flags, so check exact SDM RFLAGS
    // and compare GPR/XMM/mem/RIP against Rosetta).
    let mut c_atomic_fault1_cf1 = c_atomic.clone();
    c_atomic_fault1_cf1.gpr[RCX] = 0xdead_0000;
    c_atomic_fault1_cf1.rflags = 0x8d7; // CF=1; [rbx] 10 -> 11 (odd parity -> PF=0, AF=0, ZF=0, SF=0, OF=0 -> 0x001)
    let r_atomic_fault1_cf1 = ros.run(&c_atomic_fault1_cf1).unwrap_err();

    let mut c_atomic_fault1_cf0 = c_atomic_fault1_cf1.clone();
    c_atomic_fault1_cf0.rflags = 0x8d6; // CF=0 -> exact SDM RFLAGS == 0x000
    let r_atomic_fault1_cf0 = ros.run(&c_atomic_fault1_cf0).unwrap_err();

    // Fault on `lock inc [rcx]` at iter 5 (iter > 0! Tests `FaultStub 1` CF-only `cfinv` fixup
    // after `sub rdi, 1` left NZCV in Form::Sub):
    // - `rdi = 100`: iter 4's `sub 96, 1` leaves CF=0; iter 5's `lock inc` takes [rbx] 5 -> 6 (PF=1 -> 0x004).
    // - `rdi = 4` (with `sub rdi, 5` -> wait, `sub rdi, 1` wraps at `0 -> -1` setting CF=1 on iter 4!):
    //   start `rdi = 4`: iter0: 4->3 (CF=0), iter1: 3->2, iter2: 2->1, iter3: 1->0? That exits on jnz!
    //   Instead `rdi = 0`: iter0: 0->-1 (CF=1, jnz!), iter1: -1->-2 (CF=0)... so fault on iter 1 (`-8`)!
    #[rustfmt::skip]
    let atomic_walk = [
        0xf0, 0x48, 0xff, 0x03,       // lock inc qword [rbx]
        0xf0, 0x48, 0xff, 0x01,       // lock inc qword [rcx]
        0x48, 0x83, 0xc1, 0x08,       // add rcx, 8
        0x48, 0x83, 0xef, 0x01,       // sub rdi, 1
        0x75, 0xee,                   // jnz -18 -> 0
    ];
    let mut c_atomic_walk = case(&atomic_walk);
    c_atomic_walk.mem = vec![0u8; 0x4000];
    c_atomic_walk.gpr[4] = MEM_BASE + 0x3800;
    c_atomic_walk.gpr[RBX] = MEM_BASE + 0x100;
    c_atomic_walk.gpr[RCX] = MEM_BASE + 0x4000 - 40; // faults at 16KiB page edge on iter 5 (CF=0 from sub)!
    c_atomic_walk.gpr[7] = 100;
    c_atomic_walk.rflags = 0x8d7;
    let r_atomic_walk = ros.run(&c_atomic_walk).unwrap_err();

    let mut c_atomic_walk_cf1 = c_atomic_walk.clone();
    c_atomic_walk_cf1.gpr[RCX] = MEM_BASE + 0x4000 - 8; // faults on iter 1 right after `sub 0, 1` (CF=1!)
    c_atomic_walk_cf1.gpr[7] = 0; // iter 0: 0 - 1 = -1 -> CF=1, jnz! iter 1: lock inc [rbx] (1 -> 2, PF=0, CF=1 -> 0x001)!
    c_atomic_walk_cf1.rflags = 0x002; // initial CF=0! So CF=1 at iter 1 PROVES Form::Sub -> cfinv worked!
    let r_atomic_walk_cf1 = ros.run(&c_atomic_walk_cf1).unwrap_err();

    // 6. `x87_arith` loop (verifies hoisted FPCR/FPSR + normal completion + mid-loop fault!).
    #[rustfmt::skip]
    let x87_loop = [
        0xdd, 0x06,                   // fld qword [rsi]
        0xdc, 0x07,                   // fadd qword [rdi]
        0xdd, 0x1a,                   // fstp qword [rdx]
        0x48, 0x83, 0xc6, 0x08,       // add rsi, 8
        0x48, 0x83, 0xc7, 0x08,       // add rdi, 8
        0x48, 0x83, 0xc2, 0x08,       // add rdx, 8
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xe8,                   // jnz -24 -> 0
    ];
    let mut c_x87 = case(&x87_loop);
    c_x87.gpr[6] = MEM_BASE + 0x100; // rsi
    c_x87.gpr[7] = MEM_BASE + 0x600; // rdi
    c_x87.gpr[2] = MEM_BASE + 0xb00; // rdx
    c_x87.gpr[RCX] = 150;
    for i in 0..150usize {
        let a = (i as f64) * 1.25 + 0.5;
        let b = (i as f64) * (-0.75) + 3.0;
        c_x87.mem[0x100 + i * 8..0x108 + i * 8].copy_from_slice(&a.to_bits().to_le_bytes());
        c_x87.mem[0x600 + i * 8..0x608 + i * 8].copy_from_slice(&b.to_bits().to_le_bytes());
    }
    let r_x87 = ros.run(&c_x87).unwrap();

    // Fault on `fadd qword [rdi]` at iter 5!
    let mut c_x87_fault = c_x87.clone();
    c_x87_fault.mem.resize(0x4000, 0);
    c_x87_fault.gpr[4] = MEM_BASE + 0x3800;
    c_x87_fault.gpr[7] = MEM_BASE + 0x4000 - 40;
    let r_x87_fault = ros.run(&c_x87_fault).unwrap_err();

    // 7. `fp64` scalar loop (`movsd`, `mulsd`, `addsd`).
    #[rustfmt::skip]
    let fp64_loop = [
        0xf2, 0x0f, 0x10, 0x0e,       // movsd xmm1, [rsi]
        0xf2, 0x0f, 0x59, 0xca,       // mulsd xmm1, xmm2
        0xf2, 0x0f, 0x58, 0xc1,       // addsd xmm0, xmm1
        0x48, 0x83, 0xc6, 0x08,       // add rsi, 8
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xea,                   // jnz -22 -> 0
    ];
    let mut c_fp64 = case(&fp64_loop);
    c_fp64.gpr[6] = MEM_BASE + 0x100;
    c_fp64.gpr[RCX] = 150;
    c_fp64.xmm[0] = 1.0f64.to_bits() as u128;
    c_fp64.xmm[2] = 0.5f64.to_bits() as u128;
    for i in 0..150usize {
        let v = (i as f64) * 0.25 + 1.0;
        c_fp64.mem[0x100 + i * 8..0x108 + i * 8].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    let r_fp64 = ros.run(&c_fp64).unwrap();

    // 8. Loop modifying `RSP` net != 0 (`push rax; sub rcx, 1; jnz`) safely falls back (I2!).
    let push_loop = [0x50, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf9];
    let mut c_push = case(&push_loop);
    c_push.gpr[RAX] = 0x1122_3344_5566_7788;
    c_push.gpr[RCX] = 20;
    let r_push = ros.run(&c_push).unwrap();

    // 9. Loop with net-0 `push`/`pop` + mid-loop fault (verifies `I2` SP <= guest RSP!).
    #[rustfmt::skip]
    let push_pop_loop = [
        0x50,                         // push rax
        0x48, 0x03, 0x03,             // add rax, [rbx]
        0x5a,                         // pop rdx
        0x48, 0x83, 0xc3, 0x08,       // add rbx, 8
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf1,                   // jnz -15 -> 0
    ];
    let mut c_pp = case(&push_pop_loop);
    c_pp.gpr[RAX] = 1;
    c_pp.gpr[RBX] = MEM_BASE + 0x100;
    c_pp.gpr[RCX] = 80;
    for i in 0..80usize {
        c_pp.mem[0x100 + i * 8..0x108 + i * 8].copy_from_slice(&((i as u64) + 1).to_le_bytes());
    }
    let r_pp = ros.run(&c_pp).unwrap();

    let mut c_pp_fault = c_pp.clone();
    c_pp_fault.mem.resize(0x4000, 0);
    c_pp_fault.gpr[4] = MEM_BASE + 0x3800;
    c_pp_fault.gpr[RBX] = MEM_BASE + 0x4000 - 40; // faults on `add rax, [rbx]` at iter 5 while RSP is pushed -8!
    let r_pp_fault = ros.run(&c_pp_fault).unwrap_err();

    let assert_state_eq = |name: &str, sf: &State, sr: &State, flags_mask: u64| {
        assert_eq!(sf.gpr, sr.gpr, "{name}: GPR mismatch");
        assert_eq!(sf.xmm, sr.xmm, "{name}: XMM mismatch");
        assert_eq!(
            sf.rflags & flags_mask,
            sr.rflags & flags_mask,
            "{name}: RFLAGS mismatch armor={:#x} rosetta={:#x}",
            sf.rflags & 0x8d5,
            sr.rflags & 0x8d5
        );
        assert_eq!(sf.mem, sr.mem, "{name}: memory mismatch");
    };

    for fuel_poll in [true, false] {
        for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
            let tag = format!("fuel_poll={fuel_poll} afp={}", features.afp);
            let (_g, mut fl) = armor_with(Options {
                features,
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            });

            // 1. int_list ok + faults
            let sf = fl.run(&c_list_ok).unwrap();
            assert_state_eq(&format!("int_list_ok ({tag})"), &sf, &r_list_ok, 0x8c5);
            for (k, c, rf) in &list_fault_cases {
                let ff = fl.run(c).unwrap_err();
                assert_eq!(ff.kind, rf.kind, "int_list fault@{k} ({tag}) kind");
                assert_eq!(ff.rip, rf.rip, "int_list fault@{k} ({tag}) rip");
                assert_eq!(ff.addr, rf.addr, "int_list fault@{k} ({tag}) addr");
                // Mask 0x8c5 for k>0 (test rbx leaves AF undefined), 0x8d5 for k==0 (exact caller flags!).
                let mask = if *k == 0 { 0x8d5 } else { 0x8c5 };
                assert_state_eq(
                    &format!("int_list fault@{k} ({tag})"),
                    ff.state.as_ref().unwrap(),
                    rf.state.as_ref().unwrap(),
                    mask,
                );
            }
            for (k, c, rf) in &list_fault2_cases {
                let ff = fl.run(c).unwrap_err();
                assert_eq!(ff.kind, rf.kind, "int_list fault2@{k} ({tag}) kind");
                assert_eq!(ff.rip, rf.rip, "int_list fault2@{k} ({tag}) rip");
                assert_state_eq(
                    &format!("int_list fault2@{k} ({tag})"),
                    ff.state.as_ref().unwrap(),
                    rf.state.as_ref().unwrap(),
                    0x8d5, // `add rcx, rax` defines ALL 6 flags incl. AF & PF!
                );
            }

            // 2. fp32_particle
            let sf = fl.run(&c_fp32).unwrap();
            assert_state_eq(&format!("fp32_particle ({tag})"), &sf, &r_fp32, 0x8d5);

            // 3. lz4_match
            for (at, c, sr) in &lz4_cases {
                let sf = fl.run(c).unwrap();
                assert_state_eq(&format!("lz4_match@{at} ({tag})"), &sf, sr, 0x8d5);
            }

            // 4. vec_sum + misaligned #GP
            let sf = fl.run(&c_vec).unwrap();
            assert_state_eq(&format!("vec_sum ({tag})"), &sf, &r_vec, 0x8d5);
            let (stop, st_gp, fuel_after) = run_stop_with_fuel(&mut fl, &c_vec_misaligned, 500);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Protection,
                    rip: CODE_BASE,
                },
                "vec_sum misaligned ({tag})"
            );
            assert_eq!(
                fuel_after, 499,
                "vec_sum preheader #GP must leave fuel untouched after entry dispatch ({tag})"
            );
            assert_eq!(st_gp.gpr, c_vec_misaligned.gpr, "vec_sum_gp ({tag}): GPR");
            assert_eq!(st_gp.xmm, c_vec_misaligned.xmm, "vec_sum_gp ({tag}): XMM");
            assert_eq!(
                st_gp.rflags & 0x8d5,
                c_vec_misaligned.rflags & 0x8d5,
                "vec_sum_gp ({tag}): RFLAGS"
            );

            // 5. atomic_loop + faults (verify exact SDM RFLAGS + GPR/XMM/mem/RIP vs Rosetta)
            let sf = fl.run(&c_atomic).unwrap();
            assert_state_eq(&format!("atomic_loop ({tag})"), &sf, &r_atomic, 0x8d5);
            for (label, c, rf, want_flags) in [
                (
                    "atomic_fault1_cf1",
                    &c_atomic_fault1_cf1,
                    &r_atomic_fault1_cf1,
                    0x001u64,
                ),
                (
                    "atomic_fault1_cf0",
                    &c_atomic_fault1_cf0,
                    &r_atomic_fault1_cf0,
                    0x000u64,
                ),
                ("atomic_walk_cf0", &c_atomic_walk, &r_atomic_walk, 0x004u64),
                (
                    "atomic_walk_cf1",
                    &c_atomic_walk_cf1,
                    &r_atomic_walk_cf1,
                    0x001u64,
                ),
            ] {
                let ff = fl.run(c).unwrap_err();
                assert_eq!(ff.rip, rf.rip, "{label} rip ({tag})");
                let fs = ff.state.as_ref().unwrap();
                let rs = rf.state.as_ref().unwrap();
                assert_eq!(fs.gpr, rs.gpr, "{label} GPR ({tag})");
                assert_eq!(fs.xmm, rs.xmm, "{label} XMM ({tag})");
                assert_eq!(fs.mem, rs.mem, "{label} mem ({tag})");
                assert_eq!(
                    fs.rflags & 0x8d5,
                    want_flags,
                    "{label} SDM RFLAGS ({tag}): got={:#x} want={want_flags:#x}",
                    fs.rflags & 0x8d5
                );
            }

            // 6. x87_arith + fault
            let sf = fl.run(&c_x87).unwrap();
            assert_state_eq(&format!("x87_loop ({tag})"), &sf, &r_x87, 0x8d5);
            let ffx = fl.run(&c_x87_fault).unwrap_err();
            assert_eq!(ffx.rip, r_x87_fault.rip, "x87 fault rip ({tag})");
            assert_state_eq(
                &format!("x87_fault ({tag})"),
                ffx.state.as_ref().unwrap(),
                r_x87_fault.state.as_ref().unwrap(),
                0x8d5,
            );

            // 7. fp64_loop
            let sf = fl.run(&c_fp64).unwrap();
            assert_state_eq(&format!("fp64_loop ({tag})"), &sf, &r_fp64, 0x8d5);

            // 8. push_loop (fallback, net RSP != 0)
            let sf = fl.run(&c_push).unwrap();
            assert_state_eq(&format!("push_loop ({tag})"), &sf, &r_push, 0x8d5);

            // 9. push_pop_loop (net-0 RSP) + mid-loop fault I2 check
            let sf = fl.run(&c_pp).unwrap();
            assert_state_eq(&format!("push_pop_loop ({tag})"), &sf, &r_pp, 0x8d5);
            fault::LAST_FAULT_SP.store(0, std::sync::atomic::Ordering::Relaxed);
            let ffpp = fl.run(&c_pp_fault).unwrap_err();
            let hw_sp = fault::LAST_FAULT_SP.load(std::sync::atomic::Ordering::Relaxed);
            let guest_rsp = ffpp.state.as_ref().unwrap().gpr[4];
            assert!(
                hw_sp != 0 && hw_sp <= guest_rsp,
                "I2 violated in push_pop_loop ({tag}): hw_sp={hw_sp:#x} > guest_rsp={guest_rsp:#x}"
            );
            assert_state_eq(
                &format!("push_pop_fault ({tag})"),
                ffpp.state.as_ref().unwrap(),
                r_pp_fault.state.as_ref().unwrap(),
                0x8d5,
            );
        }
    }
}

#[test]
fn in_region_loops_exact_fuel_timeout() {
    let _g = lock();
    // Tight counting loop: `add rax, 3; sub rcx, 1; jnz loop`
    let loop_code = [0x48, 0x83, 0xc0, 0x03, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xf6];
    let fuels = [0u64, 1, 2, 5, 63, 64, 65, 127, 128, 129, 200];

    let mut c_one = case(&loop_code);
    c_one.gpr[RCX] = 1;
    let mut c_ten = case(&loop_code);
    c_ten.gpr[RCX] = 10;

    #[rustfmt::skip]
    let walk_code = [
        0x8b, 0x03,                   // mov eax, [rbx]
        0x48, 0x01, 0xc1,             // add rcx, rax
        0x48, 0x83, 0xc3, 0x08,       // add rbx, 8
        0x48, 0x83, 0xea, 0x01,       // sub rdx, 1
        0x75, 0xf1,                   // jnz -15 -> 0
    ];
    let mut c_fault = case(&walk_code);
    c_fault.mem = vec![0u8; 0x4000];
    c_fault.gpr[4] = MEM_BASE + 0x3800;
    c_fault.gpr[RBX] = MEM_BASE + 0x4000 - 37 * 8; // faults on iter 37 at 16KiB page edge!
    c_fault.gpr[2] = 100;

    let mut c_warm_walk = c_fault.clone();
    c_warm_walk.gpr[RBX] = MEM_BASE + 0x100;
    c_warm_walk.gpr[2] = 70; // warms yield/backedge link cleanly without faulting

    // Collect exact linked baseline (`in_region_loops: false`) results first, then drop so fixed
    // guest mappings can be claimed by the `in_region_loops: true` instance.
    let run_suite = |in_region_loops: bool| {
        let mut fl = Armor::with_options(Options {
            fuel_poll: true,
            in_region_loops,
            ..Options::default()
        })
        .unwrap();
        // Warmup so back-edge / yield direct links are patched (eliminating 1-time link dispatch).
        let mut c_warm = case(&loop_code);
        c_warm.gpr[RCX] = 150;
        let (st_w, _, _) = run_stop_with_fuel_opt(&mut fl, &c_warm, 1000, true);
        assert_eq!(st_w, Stop::Done);

        let timeouts: Vec<_> = fuels
            .iter()
            .map(|&fuel| {
                let mut c = case(&loop_code);
                c.gpr[RCX] = 500;
                (fuel, run_stop_with_fuel_opt(&mut fl, &c, fuel, false))
            })
            .collect();
        let one = run_stop_with_fuel_opt(&mut fl, &c_one, 1, false);
        let ten = run_stop_with_fuel_opt(&mut fl, &c_ten, 200, false);

        // Warmup walk_code, then fault at iter 37 with fuel=200.
        let (st_ww, _, _) = run_stop_with_fuel_opt(&mut fl, &c_warm_walk, 1000, true);
        assert_eq!(st_ww, Stop::Done);
        let fault = run_stop_with_fuel_opt(&mut fl, &c_fault, 200, false);
        (timeouts, one, ten, fault)
    };

    let (ref_timeouts, ref_one, ref_ten, ref_fault) = run_suite(false);
    let (loop_timeouts, loop_one, loop_ten, loop_fault) = run_suite(true);

    for ((fuel, (stop_r, st_r, f_r)), (_, (stop_l, st_l, f_l))) in
        ref_timeouts.into_iter().zip(loop_timeouts)
    {
        assert_eq!(stop_l, stop_r, "fuel={fuel}: Stop mismatch");
        assert_eq!(
            stop_l,
            Stop::Fault {
                reason: Reason::Timeout,
                rip: CODE_BASE,
            },
            "fuel={fuel}: expected Timeout at loop_pc"
        );
        assert_eq!(f_l, 0, "fuel={fuel}: final fuel must be 0");
        assert_eq!(f_l, f_r, "fuel={fuel}: final fuel mismatch");
        assert_eq!(st_l.gpr, st_r.gpr, "fuel={fuel}: GPR mismatch");
        assert_eq!(
            st_l.gpr[RAX],
            3 * fuel,
            "fuel={fuel}: exact iteration count"
        );
        assert_eq!(
            st_l.rflags & 0x8d5,
            st_r.rflags & 0x8d5,
            "fuel={fuel}: RFLAGS mismatch"
        );
    }

    // 1-iteration exiting loop with `fuel = 1` (0 after entry dispatch): must finish `Stop::Done`!
    assert_eq!(loop_one.0, Stop::Done);
    assert_eq!(loop_one.2, 0);
    assert_eq!(
        (loop_one.0, loop_one.1.gpr, loop_one.2),
        (ref_one.0, ref_one.1.gpr, ref_one.2)
    );

    // Normal 10-iteration exit with `fuel = 200`: 1 entry + 9 back-edges -> fuel == 190.
    assert_eq!(loop_ten.0, Stop::Done);
    assert_eq!(loop_ten.2, 190);
    assert_eq!(
        (loop_ten.0, loop_ten.1.gpr, loop_ten.2),
        (ref_ten.0, ref_ten.1.gpr, ref_ten.2)
    );

    // Mid-loop fault on iter 37 with `fuel = 200`: 1 entry + 37 back-edges -> fuel == 162.
    assert_eq!(loop_fault.0, ref_fault.0, "fault@37 Stop mismatch");
    assert_eq!(loop_fault.2, 162, "fault@37 exact fuel");
    assert_eq!(loop_fault.2, ref_fault.2, "fault@37 fuel vs ref");
    assert_eq!(loop_fault.1.gpr, ref_fault.1.gpr, "fault@37 GPR vs ref");
    assert_eq!(
        loop_fault.1.rflags & 0x8d5,
        ref_fault.1.rflags & 0x8d5,
        "fault@37 RFLAGS vs ref"
    );
}

#[test]
fn indirect_ic_unpatched_patched_hit_and_miss() {
    let _g = lock();
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let host = MacHost::new();
    let patcher = host.patcher();
    let opts = Options {
        indirect_ic: true,
        ..Options::default()
    };
    let cache = Box::new(
        Cache::new(
            host,
            Config {
                opts,
                ..oracle_config()
            },
        )
        .unwrap(),
    );
    let mut thread = cache.attach().unwrap();
    fault::install().unwrap();
    let mut mem_map = Mapping::new(MEM_BASE, 0x2000).unwrap();
    let mut code_map = Mapping::new(CODE_BASE, 0x1000).unwrap();

    // Helper: run `guest_code` in `cache` WITHOUT invalidating translations (so patched ICs stay live!).
    let run_cached = |cache: &Cache<MacHost>,
                      thread: &mut Thread,
                      mem_map: &mut Mapping,
                      code_map: &mut Mapping,
                      c: &Case|
     -> State {
        mem_map.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        code_map.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let st = &mut thread.state;
        st.gpr = c.gpr;
        st.rip = c.code_base;
        st.fuel = FUEL;
        st.mxcsr = c.mxcsr;
        st.xmm = c.xmm;
        st.reset_x87();
        st.seg_base = [0, c.mem_base];
        load_flags(st, c.rflags);
        let (jit_lo, jit_hi) = cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: cache.glue().trap,
            index: cache.index(),
            mem_lo: mem_map.base,
            mem_hi: mem_map.base + mem_map.len as u64,
            smc: cache,
        });
        let end = c.code_base + c.code.len() as u64;
        let fetch = slice_fetch(c.code_base, &c.code);
        let stop = cache.run(thread, &fetch, Some(end));
        drop(_armed);
        assert_eq!(stop, Stop::Done, "cached IC run failed: {stop:?}");
        State {
            gpr: thread.state.gpr,
            rflags: store_flags(&thread.state),
            xmm: thread.state.xmm,
            mxcsr: thread.state.mxcsr,
            mem: mem_map.bytes()[..c.mem.len()].to_vec(),
        }
    };

    // Helper to patch one `IcSite` atomically: `b dst_entry` first, then publish `dst_rip`.
    // The literal may sit in the region's cold part, away from `src_entry`.
    let index = cache.index();
    let patch_ic =
        |src_entry: u64, dst_entry: u64, dst_rip: u64, site: armor_core::backend::IcSite| {
            let src = index.region_at(src_entry).expect("src region");
            assert_eq!(src.entry, src_entry);
            let branch_addr = src.addr_of(site.branch_offset);
            let disp = (dst_entry as i64) - (branch_addr as i64);
            assert!(disp % 4 == 0 && (-0x800_0000..0x800_0000).contains(&disp));
            let b_inst: u32 = 0x1400_0000 | (((disp >> 2) as u32) & 0x03ff_ffff);
            let lit_addr = src.addr_of(site.literal_offset);
            assert_eq!(
                lit_addr % 8,
                0,
                "IC literal must be 8-byte aligned in memory"
            );
            // SAFETY: `branch_addr` and `lit_addr` are valid sites in `host`'s code memory.
            unsafe {
                patcher.write_and_flush(branch_addr, &b_inst.to_le_bytes());
                patcher.write_and_flush(lit_addr, &dst_rip.to_le_bytes());
            }
        };

    // --- Test 1: `jmp rax` (ExitKind::Indirect) ---
    // Layout:
    //   0x00: jmp rax (2B) -> jumps to 0x10 (target A) or 0x20 (target B)
    //   0x10: pushfq; pop rdx; adc r8, r9; mov eax, 0x1111; jmp +14 -> end (0x30)
    //   0x20: pushfq; pop rdx; sbb r8, r9; mov eax, 0x2222; nop ... -> end (0x30)
    let mut jmp_code = vec![0x90u8; 0x30];
    jmp_code[0x00..0x02].copy_from_slice(&[0xff, 0xe0]); // jmp rax
    // Target A at +0x10: captures exact entry RFLAGS into rdx, uses CF via adc, sets eax=0x1111, jumps to 0x30
    #[rustfmt::skip]
    let tgt_a = [
        0x9c,                         // pushfq
        0x5a,                         // pop rdx
        0x4d, 0x11, 0xc8,             // adc r8, r9
        0xb8, 0x11, 0x11, 0x00, 0x00, // mov eax, 0x1111
        0xeb, 0x14,                   // jmp +20 -> 0x30
    ];
    jmp_code[0x10..0x10 + tgt_a.len()].copy_from_slice(&tgt_a);
    // Target B at +0x20: captures exact entry RFLAGS into rdx, uses CF via sbb, sets eax=0x2222
    #[rustfmt::skip]
    let tgt_b = [
        0x9c,                         // pushfq
        0x5a,                         // pop rdx
        0x4d, 0x19, 0xc8,             // sbb r8, r9
        0xb8, 0x22, 0x22, 0x00, 0x00, // mov eax, 0x2222
    ];
    jmp_code[0x20..0x20 + tgt_b.len()].copy_from_slice(&tgt_b);

    let src_pc = CODE_BASE;
    let tgt_a_pc = CODE_BASE + 0x10;
    let tgt_b_pc = CODE_BASE + 0x20;

    let compiled_jmp = armor_core::translate(&jmp_code, src_pc, &opts).unwrap();
    assert_eq!(compiled_jmp.ic_sites.len(), 1);
    assert_eq!(
        compiled_jmp.ic_sites[0].kind,
        armor_core::backend::IcKind::Jump
    );

    let make_jmp_case = |target: u64, rflags: u64| -> Case {
        let mut c = case(&jmp_code);
        c.gpr[RAX] = target;
        c.gpr[8] = 0x100;
        c.gpr[9] = 0x55;
        c.xmm[0] = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        c.rflags = rflags;
        c
    };

    // 1a. Unpatched IC miss -> translates src and tgt_a.
    let c_miss = make_jmp_case(tgt_a_pc, 0x8d7);
    let r_a1 = ros.run(&c_miss).unwrap();
    let s_a1 = run_cached(&cache, &mut thread, &mut mem_map, &mut code_map, &c_miss);
    assert_eq!(s_a1.gpr, r_a1.gpr, "jmp IC unpatched GPR");
    assert_eq!(s_a1.xmm, r_a1.xmm, "jmp IC unpatched XMM");
    assert_eq!(
        s_a1.rflags & 0x8d5,
        r_a1.rflags & 0x8d5,
        "jmp IC unpatched RFLAGS"
    );

    // 1b. Patch IC to target A and run with distinct NZCV patterns (verifies zero NZCV clobber on IC hit!).
    let src_entry = cache.lookup(src_pc).expect("src translated");
    let dst_entry = cache.lookup(tgt_a_pc).expect("tgt_a translated");
    patch_ic(src_entry, dst_entry, tgt_a_pc, compiled_jmp.ic_sites[0]);

    for &flags in &[0x8d7u64, 0x002, 0x043, 0x882, 0x017] {
        let c_hit = make_jmp_case(tgt_a_pc, flags);
        let r_hit = ros.run(&c_hit).unwrap();
        let s_hit = run_cached(&cache, &mut thread, &mut mem_map, &mut code_map, &c_hit);
        assert_eq!(s_hit.gpr, r_hit.gpr, "jmp IC hit (flags={flags:#x}) GPR");
        assert_eq!(s_hit.xmm, r_hit.xmm, "jmp IC hit (flags={flags:#x}) XMM");
        assert_eq!(
            s_hit.rflags & 0x8d5,
            r_hit.rflags & 0x8d5,
            "jmp IC hit (flags={flags:#x}) RFLAGS"
        );
    }

    // 1c. Patched IC miss (target B != cached target A) -> falls through `cbnz` to L1 slow path!
    let c_miss2 = make_jmp_case(tgt_b_pc, 0x883);
    let r_b = ros.run(&c_miss2).unwrap();
    let s_b = run_cached(&cache, &mut thread, &mut mem_map, &mut code_map, &c_miss2);
    assert_eq!(s_b.gpr, r_b.gpr, "jmp IC patched-miss GPR");
    assert_eq!(s_b.xmm, r_b.xmm, "jmp IC patched-miss XMM");
    assert_eq!(
        s_b.rflags & 0x8d5,
        r_b.rflags & 0x8d5,
        "jmp IC patched-miss RFLAGS"
    );

    // --- Test 2: `call [rbx]` + `ret` (ExitKind::CallIndirect) ---
    cache.invalidate(Some(&mut thread), CODE_BASE, CODE_BASE + 0x1000);
    let mut call_code = vec![0x90u8; 0x40];
    // 0x00: call [rbx] (2B); add r10, 7 (4B); jmp +0x28 -> 0x30 (end at 0x40)
    call_code[0x00..0x08].copy_from_slice(&[
        0xff, 0x13, // call [rbx]
        0x49, 0x83, 0xc2, 0x07, // add r10, 7
        0xeb, 0x38, // jmp +56 -> 0x40
    ]);
    // Callee A at 0x10: pushfq; pop rdx; adc r8, r9; mov eax, 0xaaaa; ret
    #[rustfmt::skip]
    let cal_a = [
        0x9c,                         // pushfq
        0x5a,                         // pop rdx
        0x4d, 0x11, 0xc8,             // adc r8, r9
        0xb8, 0xaa, 0xaa, 0x00, 0x00, // mov eax, 0xaaaa
        0xc3,                         // ret
    ];
    call_code[0x10..0x10 + cal_a.len()].copy_from_slice(&cal_a);
    // Callee B at 0x20: pushfq; pop rdx; sbb r8, r9; mov eax, 0xbbbb; ret
    #[rustfmt::skip]
    let cal_b = [
        0x9c,                         // pushfq
        0x5a,                         // pop rdx
        0x4d, 0x19, 0xc8,             // sbb r8, r9
        0xb8, 0xbb, 0xbb, 0x00, 0x00, // mov eax, 0xbbbb
        0xc3,                         // ret
    ];
    call_code[0x20..0x20 + cal_b.len()].copy_from_slice(&cal_b);

    let compiled_call = armor_core::translate(&call_code, src_pc, &opts).unwrap();
    assert_eq!(compiled_call.ic_sites.len(), 1);
    assert_eq!(
        compiled_call.ic_sites[0].kind,
        armor_core::backend::IcKind::Call
    );

    let make_call_case = |target: u64, rflags: u64| -> Case {
        let mut c = case(&call_code);
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.mem[0x100..0x108].copy_from_slice(&target.to_le_bytes());
        c.gpr[8] = 0x200;
        c.gpr[9] = 0x33;
        c.gpr[10] = 100;
        c.xmm[1] = 0xdead_beef_cafe_babe_0123_4567_89ab_cdef;
        c.rflags = rflags;
        c
    };

    // 2a. Unpatched call IC miss -> translates caller and callee A.
    let c_cmiss = make_call_case(tgt_a_pc, 0x8d7);
    let r_ca1 = ros.run(&c_cmiss).unwrap();
    let s_ca1 = run_cached(&cache, &mut thread, &mut mem_map, &mut code_map, &c_cmiss);
    assert_eq!(s_ca1.gpr, r_ca1.gpr, "call IC unpatched GPR");
    assert_eq!(s_ca1.xmm, r_ca1.xmm, "call IC unpatched XMM");
    assert_eq!(
        s_ca1.rflags & 0x8d5,
        r_ca1.rflags & 0x8d5,
        "call IC unpatched RFLAGS"
    );

    // 2b. Patch call IC to callee A and run with distinct NZCV patterns (hit + RAS ret!).
    let call_src_entry = cache.lookup(src_pc).expect("call src translated");
    let call_dst_entry = cache.lookup(tgt_a_pc).expect("cal_a translated");
    patch_ic(
        call_src_entry,
        call_dst_entry,
        tgt_a_pc,
        compiled_call.ic_sites[0],
    );

    for &flags in &[0x8d7u64, 0x002, 0x043, 0x882] {
        let c_chit = make_call_case(tgt_a_pc, flags);
        let r_chit = ros.run(&c_chit).unwrap();
        let s_chit = run_cached(&cache, &mut thread, &mut mem_map, &mut code_map, &c_chit);
        assert_eq!(s_chit.gpr, r_chit.gpr, "call IC hit (flags={flags:#x}) GPR");
        assert_eq!(s_chit.xmm, r_chit.xmm, "call IC hit (flags={flags:#x}) XMM");
        assert_eq!(
            s_chit.rflags & 0x8d5,
            r_chit.rflags & 0x8d5,
            "call IC hit (flags={flags:#x}) RFLAGS"
        );
    }

    // 2c. Patched call IC miss (callee B != callee A) -> falls into slow_l1 without double RAS push!
    let c_cmiss2 = make_call_case(tgt_b_pc, 0x883);
    let r_cb = ros.run(&c_cmiss2).unwrap();
    let s_cb = run_cached(&cache, &mut thread, &mut mem_map, &mut code_map, &c_cmiss2);
    assert_eq!(s_cb.gpr, r_cb.gpr, "call IC patched-miss GPR");
    assert_eq!(s_cb.xmm, r_cb.xmm, "call IC patched-miss XMM");
    assert_eq!(
        s_cb.rflags & 0x8d5,
        r_cb.rflags & 0x8d5,
        "call IC patched-miss RFLAGS"
    );

    cache.detach(thread);
}

#[test]
fn bench_in_region_loops_before_after() {
    use std::time::Instant;

    let iters: usize = if cfg!(debug_assertions) {
        10_000
    } else {
        500_000
    };
    let reps: usize = if cfg!(debug_assertions) { 1 } else { 5 };

    // 1. int_list (circular/linear walk of `n` nodes in sandbox)
    #[rustfmt::skip]
    let int_list = [
        0x8b, 0x03,                   // mov eax, [rbx]
        0x48, 0x01, 0xc1,             // add rcx, rax
        0x48, 0x8b, 0x5b, 0x08,       // mov rbx, [rbx+8]
        0x48, 0x85, 0xdb,             // test rbx, rbx
        0x75, 0xf2,                   // jnz -14 -> 0
    ];
    let list_nodes = iters.min(200_000);
    let mut c_list = case(&int_list);
    c_list.mem = vec![0u8; list_nodes * 16 + 0x2000];
    c_list.gpr[4] = MEM_BASE + (list_nodes * 16 + 0x1800) as u64;
    for i in 0..list_nodes {
        let off = 0x100 + i * 16;
        let next = if i + 1 < list_nodes {
            MEM_BASE + (0x100 + (i + 1) * 16) as u64
        } else {
            0
        };
        c_list.mem[off..off + 8].copy_from_slice(&((i as u64) + 1).to_le_bytes());
        c_list.mem[off + 8..off + 16].copy_from_slice(&next.to_le_bytes());
    }
    c_list.gpr[RBX] = MEM_BASE + 0x100;

    // 2. fp32_particle (array walk of particles, matching real transbench — no same-slot STLF stall)
    #[rustfmt::skip]
    let fp32_particle = [
        0xf3, 0x0f, 0x10, 0x06,       // movss xmm0, [rsi]
        0xf3, 0x0f, 0x58, 0xc1,       // addss xmm0, xmm1
        0x0f, 0x2e, 0xc2,             // ucomiss xmm0, xmm2
        0x76, 0x04,                   // jbe +4
        0xf3, 0x0f, 0x5c, 0xc2,       // subss xmm0, xmm2
        0x0f, 0x2e, 0xc4,             // ucomiss xmm0, xmm4
        0x73, 0x04,                   // jae +4
        0xf3, 0x0f, 0x58, 0xc2,       // addss xmm0, xmm2
        0xf3, 0x0f, 0x11, 0x06,       // movss [rsi], xmm0
        0x48, 0x83, 0xc6, 0x04,       // add rsi, 4
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xd8,                   // jnz -40 -> 0
    ];
    let fp_n = iters.min(200_000);
    let mut c_fp32 = case(&fp32_particle);
    c_fp32.mem = vec![0u8; fp_n * 4 + 0x2000];
    c_fp32.gpr[4] = MEM_BASE + (fp_n * 4 + 0x1800) as u64;
    c_fp32.gpr[6] = MEM_BASE + 0x100;
    c_fp32.gpr[RCX] = fp_n as u64;
    c_fp32.xmm[1] = 0.375f32.to_bits() as u128;
    c_fp32.xmm[2] = 10.0f32.to_bits() as u128;
    c_fp32.xmm[4] = (-5.0f32).to_bits() as u128;
    for i in 0..fp_n {
        let v = ((i & 31) as f32) * 0.5 - 6.0;
        c_fp32.mem[0x100 + i * 4..0x104 + i * 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }

    // 3. lz4_match
    #[rustfmt::skip]
    let lz4_match = [
        0x8a, 0x04, 0x0e,             // mov al, [rsi+rcx]
        0x3a, 0x04, 0x0f,             // cmp al, [rdi+rcx]
        0x75, 0x09,                   // jne +9
        0x48, 0x83, 0xc1, 0x01,       // add rcx, 1
        0x48, 0x39, 0xd1,             // cmp rcx, rdx
        0x72, 0xef,                   // jb -17 -> 0
    ];
    let lz_n = iters.min(200_000);
    let mut c_lz4 = case(&lz4_match);
    c_lz4.mem = vec![0x5au8; lz_n * 2 + 0x2000];
    c_lz4.gpr[4] = MEM_BASE + (lz_n * 2 + 0x1800) as u64;
    c_lz4.gpr[6] = MEM_BASE + 0x100;
    c_lz4.gpr[7] = MEM_BASE + 0x100 + lz_n as u64;
    c_lz4.gpr[RCX] = 0;
    c_lz4.gpr[2] = lz_n as u64;

    // 4. vec_sum (16B aligned movaps array walk)
    #[rustfmt::skip]
    let vec_sum = [
        0x0f, 0x28, 0x0f,             // movaps xmm1, [rdi]
        0x0f, 0x58, 0xc1,             // addps xmm0, xmm1
        0x48, 0x83, 0xc7, 0x10,       // add rdi, 16
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf0,                   // jnz -16 -> 0
    ];
    let vec_n = iters.min(100_000);
    let mut c_vec = case(&vec_sum);
    c_vec.mem = vec![0u8; vec_n * 16 + 0x2000];
    c_vec.gpr[4] = MEM_BASE + (vec_n * 16 + 0x1800) as u64;
    c_vec.gpr[7] = MEM_BASE + 0x100;
    c_vec.gpr[RCX] = vec_n as u64;
    for lane in 0..(vec_n * 4) {
        let v = ((lane & 15) as f32) * 0.25;
        c_vec.mem[0x100 + lane * 4..0x104 + lane * 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }

    // 5. atomic_loop
    #[rustfmt::skip]
    let atomic_loop = [
        0xf0, 0x48, 0xff, 0x03,       // lock inc qword [rbx]
        0xf0, 0x48, 0xff, 0x01,       // lock inc qword [rcx]
        0x48, 0x83, 0xef, 0x01,       // sub rdi, 1
        0x75, 0xf2,                   // jnz -14 -> 0
    ];
    let mut c_atomic = case(&atomic_loop);
    c_atomic.gpr[RBX] = MEM_BASE + 0x100;
    c_atomic.gpr[RCX] = MEM_BASE + 0x108;
    c_atomic.gpr[7] = iters as u64;

    // 6. x87_arith
    #[rustfmt::skip]
    let x87_arith = [
        0xdd, 0x06,                   // fld qword [rsi]
        0xdc, 0x07,                   // fadd qword [rdi]
        0xdd, 0x1a,                   // fstp qword [rdx]
        0x48, 0x83, 0xe9, 0x01,       // sub rcx, 1
        0x75, 0xf4,                   // jnz -12 -> 0
    ];
    let mut c_x87 = case(&x87_arith);
    c_x87.gpr[6] = MEM_BASE + 0x100;
    c_x87.gpr[7] = MEM_BASE + 0x108;
    c_x87.gpr[2] = MEM_BASE + 0x100;
    c_x87.gpr[RCX] = iters as u64;
    c_x87.mem[0x100..0x108].copy_from_slice(&1.0f64.to_bits().to_le_bytes());
    c_x87.mem[0x108..0x110].copy_from_slice(&0.5f64.to_bits().to_le_bytes());

    let benches: &[(&str, usize, &Case)] = &[
        ("int_list", list_nodes, &c_list),
        ("fp32_particle", fp_n, &c_fp32),
        ("lz4_match", lz_n, &c_lz4),
        ("vec_sum", vec_n, &c_vec),
        ("atomic_loop", iters, &c_atomic),
        ("x87_arith", iters, &c_x87),
    ];

    let _g = lock();
    let time_case = |opts: Options, c: &Case, n: usize| -> (f64, [u64; 16], [u128; 16]) {
        let mut fl = Armor::with_options(opts).unwrap();
        let mem = ensure(&mut fl.mem, c.mem_base, c.mem.len()).unwrap();
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let code = ensure(&mut fl.code, c.code_base, c.code.len().max(1)).unwrap();
        code.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let end = c.code_base + c.code.len() as u64;
        let fetch = slice_fetch(c.code_base, &c.code);
        let (jit_lo, jit_hi) = fl.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: fl.cache.glue().trap,
            index: fl.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*fl.cache,
        });
        let t = fl.thread.as_mut().unwrap();
        let mut run_once = || -> std::time::Duration {
            fl.mem.as_mut().unwrap().bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
            let st = &mut t.state;
            st.gpr = c.gpr;
            st.rip = c.code_base;
            st.fuel = u64::MAX / 2;
            st.mxcsr = c.mxcsr;
            st.xmm = c.xmm;
            st.reset_x87();
            st.seg_base = [0, c.mem_base];
            load_flags(st, c.rflags);
            let t0 = Instant::now();
            let stop = fl.cache.run(t, &fetch, Some(end));
            let dt = t0.elapsed();
            assert_eq!(stop, Stop::Done);
            dt
        };
        // Warmup (translates + links regions).
        let _ = run_once();
        let mut best_ns = f64::INFINITY;
        for _ in 0..reps {
            let dt = run_once();
            let ns = dt.as_nanos() as f64 / n as f64;
            if ns < best_ns {
                best_ns = ns;
            }
        }
        (best_ns, t.state.gpr, t.state.xmm)
    };

    eprintln!(
        "{:<14} | {:>11} | {:>11} | {:>7} | {:>11} | {:>11} | {:>7}",
        "bench", "off(fp=0)", "on(fp=0)", "speedup", "off(fp=1)", "on(fp=1)", "speedup"
    );
    for &(name, n, c) in benches {
        let (off0, g0, x0) = time_case(
            Options {
                fuel_poll: false,
                in_region_loops: false,
                ..Options::default()
            },
            c,
            n,
        );
        let (on0, g1, x1) = time_case(
            Options {
                fuel_poll: false,
                in_region_loops: true,
                ..Options::default()
            },
            c,
            n,
        );
        let (off1, g2, x2) = time_case(
            Options {
                fuel_poll: true,
                in_region_loops: false,
                ..Options::default()
            },
            c,
            n,
        );
        let (on1, g3, x3) = time_case(
            Options {
                fuel_poll: true,
                in_region_loops: true,
                ..Options::default()
            },
            c,
            n,
        );
        assert_eq!((g1, x1), (g0, x0), "{name}: fp=0 output mismatch");
        assert_eq!((g2, x2), (g0, x0), "{name}: fp=1 off output mismatch");
        assert_eq!((g3, x3), (g0, x0), "{name}: fp=1 on output mismatch");
        eprintln!(
            "{name:<14} | {:>8.2} ns | {:>8.2} ns | {:>6.2}x | {:>8.2} ns | {:>8.2} ns | {:>6.2}x",
            off0,
            on0,
            off0 / on0,
            off1,
            on1,
            off1 / on1
        );
    }
}

#[test]
fn in_region_loops_random_matches_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let mut rng: u64 = 0x2026_1211_feed_cafe;
    let next = |s: &mut u64| -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    };

    // Safe loop-body ops (never clobbering rcx=counter, rdi=mem_base, or rsp net != 0).
    let body_ops: &[&[u8]] = &[
        &[0x48, 0x01, 0xd8],                                           // add rax, rbx
        &[0x48, 0x29, 0xd0],                                           // sub rax, rdx
        &[0x48, 0x31, 0xd3],                                           // xor rbx, rdx
        &[0x4c, 0x01, 0xc0],                                           // add rax, r8
        &[0x4d, 0x31, 0xcb],                                           // xor r11, r9
        &[0x4d, 0x87, 0xd3],                                           // xchg r10, r11
        &[0x48, 0x11, 0xd0],                                           // adc rax, rdx
        &[0x48, 0x19, 0xc3],                                           // sbb rbx, rax
        &[0x48, 0x0f, 0x4c, 0xc3],                                     // cmovl rax, rbx
        &[0x0f, 0x9a, 0xc6],                                           // setp sil
        &[0x48, 0xff, 0xc5],                                           // inc rbp
        &[0x48, 0x03, 0x07],                                           // add rax, [rdi]
        &[0x48, 0x89, 0x47, 0x08],                                     // mov [rdi+8], rax
        &[0x66, 0x0f, 0xfe, 0xc1],                                     // paddd xmm0, xmm1
        &[0xf3, 0x0f, 0x58, 0xc2],                                     // addss xmm0, xmm2
        &[0x50, 0x58], // push rax; pop rax (net RSP 0)
        &[0x49, 0xba, 0x78, 0x56, 0x34, 0x12, 0xef, 0xcd, 0xab, 0x90], // mov r10, imm64 (LICM!)
        &[0x48, 0x03, 0x47, 0x10], // add rax, [rdi+0x10]
    ];

    // Different loop latch patterns: sub+jnz (DeferredCold), dec+jnz (preserves CF -> Full!),
    // test+jnz (Logic), cmp+jb (ArithRegs).
    let mut cases = Vec::new();
    for idx in 0..40usize {
        let mut code = Vec::new();
        let kind = idx % 4;
        // Optional diamond inside the loop body on odd cases!
        if idx % 2 == 1 {
            let mut arm1 = Vec::new();
            let mut arm2 = Vec::new();
            for _ in 0..(1 + (next(&mut rng) as usize % 3)) {
                arm1.extend_from_slice(body_ops[next(&mut rng) as usize % body_ops.len()]);
            }
            for _ in 0..(1 + (next(&mut rng) as usize % 3)) {
                arm2.extend_from_slice(body_ops[next(&mut rng) as usize % body_ops.len()]);
            }
            code.extend_from_slice(&[0x48, 0x85, 0xc0]); // test rax, rax
            code.push(0x74); // jz arm2
            code.push((arm1.len() + 2) as u8);
            code.extend_from_slice(&arm1);
            code.push(0xeb); // jmp merge
            code.push(arm2.len() as u8);
            code.extend_from_slice(&arm2);
        }
        // Straight loop body ops.
        for _ in 0..(1 + (next(&mut rng) as usize % 4)) {
            code.extend_from_slice(body_ops[next(&mut rng) as usize % body_ops.len()]);
        }
        // Latch back to offset 0 (keep total < 120 bytes so rel8 fits).
        match kind {
            0 => {
                code.extend_from_slice(&[0x48, 0x83, 0xe9, 0x01]); // sub rcx, 1
                let disp = -((code.len() + 2) as i8);
                code.extend_from_slice(&[0x75, disp as u8]); // jnz 0
            }
            1 => {
                // `dec rcx; jnz 0` preserves CF across iterations!
                code.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
                let disp = -((code.len() + 2) as i8);
                code.extend_from_slice(&[0x75, disp as u8]); // jnz 0
            }
            2 => {
                code.extend_from_slice(&[0x48, 0x83, 0xe9, 0x01, 0x48, 0x85, 0xc9]); // sub rcx, 1; test rcx, rcx
                let disp = -((code.len() + 2) as i8);
                code.extend_from_slice(&[0x75, disp as u8]); // jnz 0
            }
            _ => {
                code.extend_from_slice(&[0x48, 0x83, 0xc1, 0x01, 0x4c, 0x39, 0xe1]); // add rcx, 1; cmp rcx, r12
                let disp = -((code.len() + 2) as i8);
                code.extend_from_slice(&[0x72, disp as u8]); // jb 0
            }
        }

        let mut c = case(&code);
        for r in 0..16 {
            if r != 4 && r != 7 {
                c.gpr[r] = next(&mut rng);
            }
        }
        c.gpr[7] = MEM_BASE + 0x100; // rdi
        let iters = match idx % 5 {
            0 => 1u64,
            1 => 2,
            2 => 64,
            3 => 65,
            _ => 135,
        };
        if kind == 3 {
            c.gpr[RCX] = 0;
            c.gpr[12] = iters;
        } else {
            c.gpr[RCX] = iters;
        }
        for x in 0..4 {
            let f = ((next(&mut rng) % 100) as f32 - 50.0) * 0.25;
            c.xmm[x] = (next(&mut rng) as u128) << 64 | (f.to_bits() as u128);
        }
        c.rflags = (next(&mut rng) & 0x8d5) | 2;
        for b in &mut c.mem[0x00..0x140] {
            *b = next(&mut rng) as u8;
        }
        let sr = ros.run(&c).unwrap();
        cases.push((idx, kind, c, sr));
    }

    for fuel_poll in [true, false] {
        for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
            let (_g, mut fl) = armor_with(Options {
                features,
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            });
            for (idx, kind, c, sr) in &cases {
                let sf = fl.run(c).unwrap();
                assert_eq!(
                    sf.gpr, sr.gpr,
                    "rand_loop {idx} kind={kind} fp={fuel_poll} afp={} code={:02x?} GPR",
                    features.afp, c.code
                );
                assert_eq!(
                    sf.xmm, sr.xmm,
                    "rand_loop {idx} kind={kind} fp={fuel_poll} afp={} XMM",
                    features.afp
                );
                // Mask 0x8c5: `test` (kind=2) and `xor` leave AF undefined per SDM.
                assert_eq!(
                    sf.rflags & 0x8c5,
                    sr.rflags & 0x8c5,
                    "rand_loop {idx} kind={kind} fp={fuel_poll} afp={} RFLAGS armor={:#x} ros={:#x}",
                    features.afp,
                    sf.rflags & 0x8d5,
                    sr.rflags & 0x8d5
                );
                assert_eq!(
                    &sf.mem[0x100..0x140],
                    &sr.mem[0x100..0x140],
                    "rand_loop {idx} kind={kind} fp={fuel_poll} afp={} mem",
                    features.afp
                );
            }
        }
    }

    // Also verify hoisted TLS (`gs:[0x10]`) loop matches non-loop Armor bit-for-bit!
    #[rustfmt::skip]
    let gs_loop = [
        0x65, 0x48, 0x03, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00, // add rax, gs:[0x10]
        0x48, 0x19, 0xc3,                                     // sbb rbx, rax
        0x48, 0x83, 0xe9, 0x01,                               // sub rcx, 1
        0x75, 0xee,                                           // jnz -18 -> 0
    ];
    let mut c_gs = case(&gs_loop);
    c_gs.gpr[RAX] = 0x1234;
    c_gs.gpr[RBX] = 0x5678;
    c_gs.gpr[RCX] = 150;
    c_gs.mem[0x10..0x18].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    let s_gs_ref = {
        let (_g, mut fl) = armor_with(Options {
            in_region_loops: false,
            ..Options::default()
        });
        fl.run(&c_gs).unwrap()
    };
    let s_gs_loop = {
        let (_g, mut fl) = armor_with(Options {
            in_region_loops: true,
            ..Options::default()
        });
        fl.run(&c_gs).unwrap()
    };
    assert_eq!(s_gs_loop.gpr, s_gs_ref.gpr, "gs TLS loop GPR");
    assert_eq!(
        s_gs_loop.rflags & 0x8d5,
        s_gs_ref.rflags & 0x8d5,
        "gs TLS loop RFLAGS"
    );
}

#[test]
fn x87_hoisted_loop_direct_links_without_fuel_poll() {
    use core::sync::atomic::Ordering::Relaxed;
    // fld qword [rsi]; fadd qword [rdi]; fstp qword [rsi]; sub rcx, 1; jnz -12
    #[rustfmt::skip]
    let x87_loop: [u8; 12] = [
        0xdd, 0x06,             // fld qword [rsi]
        0xdc, 0x07,             // fadd qword [rdi]
        0xdd, 0x1e,             // fstp qword [rsi]
        0x48, 0x83, 0xe9, 0x01, // sub rcx, 1
        0x75, 0xf4,             // jnz -12
    ];
    let opts = Options {
        fuel_poll: false,
        ..Options::default()
    };
    let compiled_with_poll =
        armor_core::translate(&x87_loop, CODE_BASE, &Options::default()).unwrap();
    let compiled = armor_core::translate(&x87_loop, CODE_BASE, &opts).unwrap();
    assert!(
        compiled.code.len() < compiled_with_poll.code.len(),
        "fuel_poll: false should shrink back-edge code ({} vs {})",
        compiled.code.len(),
        compiled_with_poll.code.len()
    );
    assert!(
        !compiled.sets_mxcsr,
        "hoisted x87 FPU loop must not set Compiled.sets_mxcsr"
    );
    let (_g, mut fl) = armor_with(opts);
    let base = CODE_BASE;
    let end = base + x87_loop.len() as u64;
    let fetch = slice_fetch(base, &x87_loop);
    fl.cache.invalidate(None, base, end + 16);
    let mut acc = [0.0f64, 1.25f64];
    let t = fl.thread.as_mut().unwrap();
    let st = &mut t.state;
    st.gpr = [0; 16];
    st.gpr[4] = MEM_BASE + 0x1800;
    st.gpr[RCX] = 1000;
    st.gpr[6] = (&raw mut acc[0]) as u64; // rsi = &acc[0]
    st.gpr[7] = (&raw const acc[1]) as u64; // rdi = &acc[1]
    st.rip = base;
    st.mxcsr = 0x1f80;
    // With `fuel_poll: false`, 1000 iterations finish without exhausting fuel=10
    // (only the initial unlinked entries via `glue::poll` consume fuel).
    st.fuel = 10;
    let links_before = fl.cache.stats.links.load(Relaxed);
    assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
    let links_after = fl.cache.stats.links.load(Relaxed);
    assert!(
        links_after > links_before,
        "hoisted x87 loop back-edge should direct-link (before={links_before}, after={links_after})"
    );
    assert!(
        t.state.fuel >= 5,
        "back-edges must not decrement fuel (left={})",
        t.state.fuel
    );
    assert_eq!(acc[0], 1250.0);
}

#[test]
fn policy_proven_uses_pe_hints_and_invalidates_on_make_writable() {
    use armor_core::policy::{AddrRange, Policy};
    use armor_runtime::hints::ModuleHints;

    // Count `ldapur` (load-acquire RCpc) instructions in a published region's machine code.
    let count_ldapur = |entry: u64, end: u64| -> usize {
        let len = (end - entry) as usize;
        // SAFETY: `[entry, end)` is published code in `fl.cache`'s code mapping.
        let bytes = unsafe { std::slice::from_raw_parts(entry as *const u8, len) };
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&b| {
                let w = u32::from_le_bytes(b);
                w & 0x3f20_0c00 == 0x1900_0000 && ((w >> 22) & 3) == 1
            })
            .count()
    };

    // Region at CODE_BASE:
    //   0: mov rax, [rip + 0x4000 - 7]  -> loads 8B from CODE_BASE + 0x4000 (.rdata)
    //   7: mov rdx, [rbx]               -> non-volatile heap load (inside metadata range)
    //  10: mov rcx, [rbx + 8]           -> volatile heap load (punched out of metadata range)
    #[rustfmt::skip]
    let code: [u8; 14] = [
        0x48, 0x8b, 0x05, 0xf9, 0x3f, 0x00, 0x00, // 0..7:  mov rax, [rip + 0x3ff9] (addr = CODE_BASE + 0x4000)
        0x48, 0x8b, 0x13,                         // 7..10: mov rdx, [rbx]
        0x48, 0x8b, 0x4b, 0x08,                   // 10..14: mov rcx, [rbx + 8]
    ];
    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let (_g, mut fl) = (
        lock(),
        Armor::with_config(opts, |c| c.volatile_metadata = true).unwrap(),
    );
    // Map a page at CODE_BASE + 0x4000 (16 KiB aligned on macOS) holding our constant value.
    let ro_addr = CODE_BASE + 0x4000;
    let mut ro_page = host::Mapping::new(ro_addr, 1).unwrap();
    ro_page.bytes_mut()[..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

    // Register PE hints: .rdata at [ro_addr, ro_addr + 0x1000), metadata_ranges covering
    // ONLY pc 7..10 (so pc 0 relies strictly on `.rdata` and pc 10 is volatile -> TSO!).
    fl.cache.add_pe_hints(ModuleHints {
        base: CODE_BASE,
        end: CODE_BASE + 0x8000,
        readonly_ranges: vec![AddrRange::new(ro_addr, ro_addr + 0x1000)],
        metadata_ranges: vec![AddrRange::new(CODE_BASE + 7, CODE_BASE + 10)],
        ..ModuleHints::default()
    });
    assert_eq!(fl.cache.hints_counts(), (1, 1, 1));

    let base = CODE_BASE;
    let end = base + code.len() as u64;
    let fetch = slice_fetch(base, &code);
    let mut heap = [0xaabb_ccdd_u64, 0xeeff_0011_u64];
    let run_once = |fl: &mut Armor, heap: &[u64; 2]| {
        let t = fl.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[RBX] = heap.as_ptr() as u64;
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        (t.state.gpr[RAX], t.state.gpr[2], t.state.gpr[RCX])
    };
    let flush_cache = |fl: &mut Armor| {
        let t = fl.thread.take().unwrap();
        fl.cache.detach(t);
        fl.cache.flush(None);
        fl.thread = Some(fl.cache.attach().unwrap());
    };

    assert_eq!(
        run_once(&mut fl, &heap),
        (0x1122_3344_5566_7788, 0xaabb_ccdd, 0xeeff_0011)
    );
    let entry1 = fl.cache.lookup(base).expect("compiled region");
    let info1 = fl.cache.index().region_at(entry1).unwrap();
    // Only the volatile load at pc+10 should emit `ldapur` (pc 0 via .rdata, pc 7 via metadata).
    assert_eq!(count_ldapur(info1.entry, info1.end), 1);

    // Making `.rdata` writable (`NotifyMemoryProtect`) selectively unlinks the
    // `PROOF_READONLY_PAGE` region without flushing the cache -> pc 0 becomes TSO.
    assert_eq!(fl.cache.invalidate_readonly_hints(ro_addr, ro_addr + 16), 1);
    assert_eq!(fl.cache.hints_counts(), (1, 0, 1));
    assert_eq!(
        fl.cache
            .stats
            .flushes
            .load(core::sync::atomic::Ordering::Relaxed),
        0
    );
    assert!(fl.cache.lookup(base).is_none());
    assert_eq!(
        run_once(&mut fl, &heap),
        (0x1122_3344_5566_7788, 0xaabb_ccdd, 0xeeff_0011)
    );
    let entry2 = fl.cache.lookup(base).expect("recompiled after protect");
    assert_ne!(entry2, entry1);
    let info2 = fl.cache.index().region_at(entry2).unwrap();
    assert_eq!(count_ldapur(info2.entry, info2.end), 2);
    assert_eq!(
        fl.cache
            .stats
            .flushes
            .load(core::sync::atomic::Ordering::Relaxed),
        0
    );

    // Unmapping the module drops metadata_ranges too -> all 3 loads emit `ldapur`.
    assert!(fl.cache.remove_pe_hints_at(base).is_some());
    assert_eq!(fl.cache.hints_counts(), (0, 0, 0));
    flush_cache(&mut fl);
    heap[0] = 0x1234;
    assert_eq!(
        run_once(&mut fl, &heap),
        (0x1122_3344_5566_7788, 0x1234, 0xeeff_0011)
    );
    let entry3 = fl.cache.lookup(base).expect("recompiled after unmap");
    let info3 = fl.cache.index().region_at(entry3).unwrap();
    assert_eq!(count_ldapur(info3.entry, info3.end), 3);
}

/// `/volatileMetadata` is off by default: registered metadata relaxes nothing.
#[test]
fn volatile_metadata_is_dropped_unless_configured() {
    use armor_core::policy::{AddrRange, Policy};
    use armor_runtime::hints::ModuleHints;
    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let hints = || ModuleHints {
        base: CODE_BASE,
        end: CODE_BASE + 0x8000,
        metadata_ranges: vec![AddrRange::new(CODE_BASE, CODE_BASE + 0x100)],
        volatile_ranges: vec![AddrRange::new(CODE_BASE + 0x40, CODE_BASE + 0x41)],
        ..ModuleHints::default()
    };
    // One lock for both runtimes: each unmaps CODE_BASE before the next maps it.
    let _g = lock();
    let fl = Armor::with_options(opts).unwrap();
    fl.cache.add_pe_hints(hints());
    assert_eq!(fl.cache.hints_counts(), (1, 0, 0));
    drop(fl);
    let fl = Armor::with_config(opts, |c| c.volatile_metadata = true).unwrap();
    fl.cache.add_pe_hints(hints());
    assert_eq!(fl.cache.hints_counts(), (1, 0, 1));
}

/// A cross-process `WriteProcessMemory` changes guest bytes with no protect
/// and no write fault; the writer's `FlushInstructionCache` (or Wine's
/// `NotifyMemoryDirty`) is all Armor sees. Proofs derived from the old bytes
/// must go with the translations: `/volatileMetadata` over patched code and
/// `.rdata` read-only proofs over patched data.
#[test]
fn flush_icache_range_and_dirty_pages_drop_stale_static_proofs() {
    use armor_core::policy::{AddrRange, Policy};
    use armor_runtime::hints::ModuleHints;

    let count_ldapur = |entry: u64, end: u64| -> usize {
        let len = (end - entry) as usize;
        // SAFETY: `[entry, end)` is published code in `fl.cache`'s code mapping.
        let bytes = unsafe { std::slice::from_raw_parts(entry as *const u8, len) };
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&b| {
                let w = u32::from_le_bytes(b);
                w & 0x3f20_0c00 == 0x1900_0000 && ((w >> 22) & 3) == 1
            })
            .count()
    };
    #[rustfmt::skip]
    let code: [u8; 14] = [
        0x48, 0x8b, 0x05, 0xf9, 0x3f, 0x00, 0x00, // 0..7:  mov rax, [rip + 0x3ff9]  (.rdata)
        0x48, 0x8b, 0x13,                         // 7..10: mov rdx, [rbx]          (metadata)
        0x48, 0x8b, 0x4b, 0x08,                   // 10..14: mov rcx, [rbx + 8]     (listed)
    ];
    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let (_g, mut fl) = (
        lock(),
        Armor::with_config(opts, |c| c.volatile_metadata = true).unwrap(),
    );
    let ro_addr = CODE_BASE + 0x4000;
    let mut ro_page = host::Mapping::new(ro_addr, 1).unwrap();
    ro_page.bytes_mut()[..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    fl.cache.add_pe_hints(ModuleHints {
        base: CODE_BASE,
        end: CODE_BASE + 0x8000,
        readonly_ranges: vec![AddrRange::new(ro_addr, ro_addr + 0x1000)],
        metadata_ranges: vec![AddrRange::new(CODE_BASE + 7, CODE_BASE + 10)],
        volatile_ranges: vec![AddrRange::new(CODE_BASE + 10, CODE_BASE + 11)],
        ..ModuleHints::default()
    });
    assert_eq!(fl.cache.hints_counts(), (1, 1, 1));

    let base = CODE_BASE;
    let end = base + code.len() as u64;
    let fetch = slice_fetch(base, &code);
    let heap = [0xaabb_ccdd_u64, 0xeeff_0011_u64];
    let run_once = |fl: &mut Armor| -> usize {
        let t = fl.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[RBX] = heap.as_ptr() as u64;
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        assert_eq!(
            (t.state.gpr[RAX], t.state.gpr[2], t.state.gpr[RCX]),
            (0x1122_3344_5566_7788, 0xaabb_ccdd, 0xeeff_0011)
        );
        let entry = fl.cache.lookup(base).expect("compiled region");
        let info = fl.cache.index().region_at(entry).unwrap();
        count_ldapur(info.entry, info.end)
    };
    // .rdata and metadata proofs hold: only the listed load is TSO.
    assert_eq!(run_once(&mut fl), 1);

    // Another process patched the code and flushed it: no metadata survives
    // over the patched page, so the new bytes run TSO.
    fl.cache.flush_icache_range(CODE_BASE + 7, CODE_BASE + 10);
    assert_eq!(
        fl.cache.hints_counts(),
        (1, 1, 0),
        "stale /volatileMetadata"
    );
    assert!(fl.cache.lookup(base).is_none());
    assert_eq!(run_once(&mut fl), 2);

    // Another process wrote into .rdata (NotifyMemoryDirty): no read-only
    // proof survives either, and regions that used it are unlinked.
    fl.cache.release_pages(ro_addr, ro_addr + 8);
    assert_eq!(fl.cache.hints_counts(), (1, 0, 0), "stale .rdata proof");
    assert!(fl.cache.lookup(base).is_none());
    assert_eq!(run_once(&mut fl), 3);
}

#[test]
fn selective_ro_hint_unlink_preserves_non_ro_regions_with_zero_flushes() {
    use armor_core::policy::{AddrRange, Policy};
    use armor_runtime::hints::ModuleHints;
    use core::sync::atomic::Ordering::Relaxed;

    let count_ldapur = |entry: u64, end: u64| -> usize {
        let len = (end - entry) as usize;
        // SAFETY: `[entry, end)` is published code in `fl.cache`'s code mapping.
        let bytes = unsafe { std::slice::from_raw_parts(entry as *const u8, len) };
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&b| {
                let w = u32::from_le_bytes(b);
                w & 0x3f20_0c00 == 0x1900_0000 && ((w >> 22) & 3) == 1
            })
            .count()
    };

    // Region A (CODE_BASE + 0x00): mov rdx, [rbx]; call +0x18 (-> Region C); ret
    // Region C (CODE_BASE + 0x20): add rdx, 1; ret
    // Region B (CODE_BASE + 0x40): mov rax, [rip + (0x4000 - 0x47)]; ret (uses `.rdata`)
    let mut code = [0x90u8; 0x80];
    let reg_a: &[u8] = &[0x48, 0x8b, 0x13, 0xe8, 0x18, 0x00, 0x00, 0x00, 0xc3];
    code[0x00..reg_a.len()].copy_from_slice(reg_a);
    let reg_c: &[u8] = &[0x48, 0x83, 0xc2, 0x01, 0xc3];
    code[0x20..0x20 + reg_c.len()].copy_from_slice(reg_c);
    let disp = (0x4000i32 - 0x47).to_le_bytes();
    let reg_b: [u8; 8] = [0x48, 0x8b, 0x05, disp[0], disp[1], disp[2], disp[3], 0xc3];
    code[0x40..0x40 + reg_b.len()].copy_from_slice(&reg_b);

    let opts = Options {
        policy: Policy::Proven,
        ..Options::default()
    };
    let (_g, mut fl) = armor_with(opts);
    let ro_addr = CODE_BASE + 0x4000;
    let mut ro_page = host::Mapping::new(ro_addr, 1).unwrap();
    ro_page.bytes_mut()[..8].copy_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());

    fl.cache.add_pe_hints(ModuleHints {
        base: CODE_BASE,
        end: CODE_BASE + 0x8000,
        readonly_ranges: vec![
            AddrRange::new(ro_addr, ro_addr + 0x1000),
            AddrRange::new(ro_addr + 0x1000, ro_addr + 0x2000),
        ],
        ..ModuleHints::default()
    });

    let fetch = slice_fetch(CODE_BASE, &code);
    let heap = [41u64];
    let stop_addr = CODE_BASE + 0x70;
    let run_fn = |fl: &mut Armor, start: u64| {
        let rsp = MEM_BASE + 0x1800;
        // SAFETY: `MEM_BASE + 0x1800` is writable guest stack memory mapped by `armor_with`.
        unsafe { *(rsp as *mut u64) = stop_addr };
        let t = fl.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = rsp;
        st.gpr[RBX] = heap.as_ptr() as u64;
        st.rip = start;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        assert_eq!(fl.cache.run(t, &fetch, Some(stop_addr)), Stop::Done);
        (t.state.gpr[RAX], t.state.gpr[2])
    };

    // Run A -> C twice so A links directly to C, and run B so B uses PROOF_READONLY_PAGE.
    assert_eq!(run_fn(&mut fl, CODE_BASE).1, 42);
    assert_eq!(run_fn(&mut fl, CODE_BASE).1, 42);
    assert_eq!(run_fn(&mut fl, CODE_BASE + 0x40).0, 0xdead_beef_cafe_babe);

    let entry_a = fl.cache.lookup(CODE_BASE).expect("Region A live");
    let entry_c = fl.cache.lookup(CODE_BASE + 0x20).expect("Region C live");
    let entry_b1 = fl.cache.lookup(CODE_BASE + 0x40).expect("Region B live");
    let info_b1 = fl.cache.index().region_at(entry_b1).unwrap();
    // Only `ret`'s stack pop emits `ldapur`; the `.rdata` load is relaxed via PROOF_READONLY_PAGE.
    assert_eq!(count_ldapur(info_b1.entry, info_b1.end), 1);
    let links_before = fl.cache.stats.links.load(Relaxed);
    assert!(links_before >= 1, "expected A -> C direct link");

    // VirtualProtect(RW) on `.rdata` page 0: selectively unlinks ONLY Region B, 0 flushes!
    assert_eq!(fl.cache.invalidate_readonly_hints(ro_addr, ro_addr + 8), 1);
    assert_eq!(fl.cache.stats.flushes.load(Relaxed), 0);
    // Non-RO regions A and C survive intact at their exact original entries!
    assert_eq!(fl.cache.lookup(CODE_BASE), Some(entry_a));
    assert_eq!(fl.cache.lookup(CODE_BASE + 0x20), Some(entry_c));
    // RO region B was unlinked.
    assert!(fl.cache.lookup(CODE_BASE + 0x40).is_none());

    // A second VirtualProtect(RW) on `.rdata` page 1 sees 0 live RO regions -> 0 unlinks, 0 flushes!
    assert_eq!(
        fl.cache
            .invalidate_readonly_hints(ro_addr + 0x1000, ro_addr + 0x1008),
        0
    );
    assert_eq!(fl.cache.stats.flushes.load(Relaxed), 0);

    // Re-running A -> C uses the surviving linked regions with 0 new compiles/links.
    let compiles_before = fl.cache.stats.compiles.load(Relaxed);
    assert_eq!(run_fn(&mut fl, CODE_BASE).1, 42);
    assert_eq!(fl.cache.stats.compiles.load(Relaxed), compiles_before);
    assert_eq!(fl.cache.stats.links.load(Relaxed), links_before);

    // Re-running B recompiles it with TSO (`ldapur == 1`) while flushes stays 0.
    assert_eq!(run_fn(&mut fl, CODE_BASE + 0x40).0, 0xdead_beef_cafe_babe);
    let entry_b2 = fl
        .cache
        .lookup(CODE_BASE + 0x40)
        .expect("Region B recompiled");
    assert_ne!(entry_b2, entry_b1);
    let info_b2 = fl.cache.index().region_at(entry_b2).unwrap();
    // Both the now-TSO `.rdata` load and `ret`'s stack pop emit `ldapur`.
    assert_eq!(count_ldapur(info_b2.entry, info_b2.end), 2);
    assert_eq!(fl.cache.stats.flushes.load(Relaxed), 0);
}

#[test]
fn runtime_ic_patches_hits_misses_and_unpatches_on_smc() {
    use core::sync::atomic::Ordering::Relaxed;

    let opts = Options {
        indirect_ic: true,
        ..Options::default()
    };
    let (_g, mut fl) = armor_with(opts);
    let base = CODE_BASE;

    // --- Part 1: monomorphic `jmp rax` -> auto-patch, hit (zero NZCV clobber), polymorphic miss, SMC unpatch & re-patch ---
    let mut code = vec![0x90u8; 0x40];
    code[0x00..0x02].copy_from_slice(&[0xff, 0xe0]); // jmp rax
    // Target A at +0x10: adc r8, r9; mov eax, 0x1111; jmp +0x24 -> +0x40
    #[rustfmt::skip]
    let tgt_a_v1: [u8; 10] = [
        0x4d, 0x11, 0xc8,             // adc r8, r9
        0xb8, 0x11, 0x11, 0x00, 0x00, // mov eax, 0x1111
        0xeb, 0x26,                   // jmp +0x26 -> 0x40
    ];
    code[0x10..0x10 + tgt_a_v1.len()].copy_from_slice(&tgt_a_v1);
    // Target B at +0x28: sbb r8, r9; mov eax, 0x2222; jmp +0x0e -> +0x40
    #[rustfmt::skip]
    let tgt_b: [u8; 10] = [
        0x4d, 0x19, 0xc8,             // sbb r8, r9
        0xb8, 0x22, 0x22, 0x00, 0x00, // mov eax, 0x2222
        0xeb, 0x0e,                   // jmp +0x0e -> 0x40
    ];
    code[0x28..0x28 + tgt_b.len()].copy_from_slice(&tgt_b);

    let tgt_a_pc = base + 0x10;
    let tgt_b_pc = base + 0x28;
    let end = base + code.len() as u64;
    let compiled_jmp = armor_core::translate(&code, base, &opts).unwrap();
    assert_eq!(compiled_jmp.ic_sites.len(), 1);
    let ic = compiled_jmp.ic_sites[0];

    let run_jmp = |fl: &mut Armor, buf: &[u8], target: u64, rflags: u64| -> (u64, u64, u64) {
        let fetch = slice_fetch(base, buf);
        let t = fl.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[RAX] = target;
        st.gpr[8] = 0x100;
        st.gpr[9] = 0x55;
        st.rip = base;
        st.mxcsr = 0x1f80;
        st.fuel = 100;
        load_flags(st, rflags);
        assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        (t.state.gpr[RAX], t.state.gpr[8], t.state.fuel)
    };

    // 1a. First call misses cold IC and auto-patches `src -> tgt_a_v1` in runtime.
    let ic0 = fl.cache.stats.ic_patched.load(Relaxed);
    let (rax, r8, _) = run_jmp(&mut fl, &code, tgt_a_pc, 0x003); // CF=1
    assert_eq!((rax, r8), (0x1111, 0x156));
    assert_eq!(fl.cache.stats.ic_patched.load(Relaxed), ic0 + 1);
    let src_entry = fl.cache.lookup(base).expect("src translated");
    // The literal and slow path live in the region's cold part, the branch in its hot code.
    let src_info = fl.cache.index().region_at(src_entry).expect("src region");
    let (lit_addr, branch_addr, slow_addr) = (
        src_info.addr_of(ic.literal_offset),
        src_info.addr_of(ic.branch_offset),
        src_info.addr_of(ic.slow_offset),
    );
    let orig_branch =
        armor_runtime::glue::branch(branch_addr, slow_addr).expect("relocated b slow_offset");
    assert!(lit_addr >= src_info.end && slow_addr >= src_info.end && branch_addr < src_info.end);
    // SAFETY: `lit_addr` is a live 8-byte aligned literal in cache code.
    let lit_val = unsafe { *(lit_addr as *const u64) };
    assert_eq!(
        lit_val, tgt_a_pc,
        "runtime must publish target RIP into IC literal"
    );

    // 1b. Subsequent hits take patched IC directly without spending indirect L1/dispatcher fuel
    //     and preserve CF=0 vs CF=1 cleanly.
    let (rax0, r8_0, fuel0) = run_jmp(&mut fl, &code, tgt_a_pc, 0x002); // CF=0
    assert_eq!((rax0, r8_0), (0x1111, 0x155));
    assert_eq!(
        fuel0, 99,
        "patched IC hit must not consume extra indirect fuel"
    );
    let (rax1, r8_1, fuel1) = run_jmp(&mut fl, &code, tgt_a_pc, 0x003); // CF=1
    assert_eq!((rax1, r8_1), (0x1111, 0x156));
    assert_eq!(fuel1, 99);

    // 1c. Polymorphic miss to target B falls back through `.poly -> L1` with exact NZCV and no re-patch.
    let (raxb, r8b, _) = run_jmp(&mut fl, &code, tgt_b_pc, 0x003); // CF=1 -> 0x100 - 0x55 - 1 = 0xaa
    assert_eq!((raxb, r8b), (0x2222, 0xaa));
    assert_eq!(fl.cache.stats.ic_patched.load(Relaxed), ic0 + 1);

    // 1d. SMC rewrite of target A + invalidate -> runtime unpatches literal -> 0 and branch -> orig_branch.
    #[rustfmt::skip]
    let tgt_a_v2: [u8; 10] = [
        0x4d, 0x11, 0xc8,             // adc r8, r9
        0xb8, 0x33, 0x33, 0x00, 0x00, // mov eax, 0x3333
        0xeb, 0x26,                   // jmp +0x26 -> 0x40
    ];
    code[0x10..0x10 + tgt_a_v2.len()].copy_from_slice(&tgt_a_v2);
    fl.cache
        .invalidate(fl.thread.as_mut(), tgt_a_pc, tgt_a_pc + 16);
    // SAFETY: `src` is still live; its IC slot was unpatched by `unlink_batch`.
    let (unpatched_lit, unpatched_br) =
        unsafe { (*(lit_addr as *const u64), *(branch_addr as *const u32)) };
    assert_eq!(unpatched_lit, 0, "SMC unlink must zero IC literal");
    assert_eq!(
        unpatched_br, orig_branch,
        "SMC unlink must restore `b slow_offset`"
    );

    // 1e. Re-running target A executes v2 and cleanly re-patches the IC (after self-isb).
    let (rax2, r8_2, _) = run_jmp(&mut fl, &code, tgt_a_pc, 0x002);
    assert_eq!((rax2, r8_2), (0x3333, 0x155));
    assert_eq!(fl.cache.stats.ic_patched.load(Relaxed), ic0 + 2);
    let (rax3, r8_3, fuel3) = run_jmp(&mut fl, &code, tgt_a_pc, 0x003);
    assert_eq!((rax3, r8_3), (0x3333, 0x156));
    assert_eq!(
        fuel3, 99,
        "re-patched IC hit after SMC must execute directly"
    );

    // 1f. Second SMC rewrite on the same site locks it into L1-only (`u64::MAX`) to prevent JIT thrashing.
    #[rustfmt::skip]
    let tgt_a_v3: [u8; 10] = [
        0x4d, 0x11, 0xc8,             // adc r8, r9
        0xb8, 0x44, 0x44, 0x00, 0x00, // mov eax, 0x4444
        0xeb, 0x26,                   // jmp +0x26 -> 0x40
    ];
    code[0x10..0x10 + tgt_a_v3.len()].copy_from_slice(&tgt_a_v3);
    fl.cache
        .invalidate(fl.thread.as_mut(), tgt_a_pc, tgt_a_pc + 16);
    // SAFETY: `src` is live; 2nd unpatch marks literal `u64::MAX` (`IC_DISABLED`) and restores `orig_branch`.
    let (disabled_lit, disabled_br) =
        unsafe { (*(lit_addr as *const u64), *(branch_addr as *const u32)) };
    assert_eq!(
        disabled_lit,
        u64::MAX,
        "2nd SMC unlink must disable hot-SMC IC site"
    );
    assert_eq!(disabled_br, orig_branch);
    let (rax4, r8_4, _) = run_jmp(&mut fl, &code, tgt_a_pc, 0x002);
    assert_eq!((rax4, r8_4), (0x4444, 0x155));
    assert_eq!(
        fl.cache.stats.ic_patched.load(Relaxed),
        ic0 + 2,
        "disabled hot-SMC IC site must not re-patch"
    );

    // --- Part 2: monomorphic `call [rbx]` loop with RAS return ---
    fl.cache.invalidate(fl.thread.as_mut(), base, end);
    let mut call_code = vec![0x90u8; 0x40];
    // 0x00: call [rbx] (2B); dec rcx (3B); jnz -5 (2B); jmp +0x37 -> 0x40
    call_code[0x00..0x09].copy_from_slice(&[
        0xff, 0x13, // call [rbx]
        0x48, 0xff, 0xc9, // dec rcx
        0x75, 0xf9, // jnz 0x00
        0xeb, 0x35, // jmp 0x40
    ]);
    // 0x20: add rax, 3 (4B); ret (1B)
    call_code[0x20..0x25].copy_from_slice(&[0x48, 0x83, 0xc0, 0x03, 0xc3]);
    let callee_pc = base + 0x20;
    let mut fn_ptr = callee_pc;
    let ic_before_call = fl.cache.stats.ic_patched.load(Relaxed);
    let fetch_call = slice_fetch(base, &call_code);
    let t = fl.thread.as_mut().unwrap();
    let st = &mut t.state;
    st.gpr = [0; 16];
    st.gpr[4] = MEM_BASE + 0x1800;
    st.gpr[RBX] = (&mut fn_ptr as *mut u64) as u64;
    st.gpr[RCX] = 500;
    st.rip = base;
    st.mxcsr = 0x1f80;
    // With patched `call [rbx]` IC + RAS ret + direct loop back-edge, 500 calls
    // spend 1 fuel on `ret` + 1 on `jnz` (~1000 total), whereas unpatched
    // indirect L1 exits would spend ~1500 and time out at fuel=1200.
    st.fuel = 1200;
    assert_eq!(fl.cache.run(t, &fetch_call, Some(end)), Stop::Done);
    assert_eq!(t.state.gpr[RAX], 1500);
    assert_eq!(t.state.gpr[RCX], 0);
    assert!(
        t.state.fuel >= 150,
        "patched call IC must not pay indirect-L1 fuel (left={})",
        t.state.fuel
    );
    assert!(
        fl.cache.stats.ic_patched.load(Relaxed) > ic_before_call,
        "call [rbx] must auto-patch its IC"
    );
}

#[test]
fn in_region_loops_disabled_on_checked_smc_pages() {
    use core::sync::atomic::Ordering::Relaxed;
    let _g = lock();

    let opts = Options {
        in_region_loops: true,
        indirect_ic: true,
        ..Options::default()
    };
    let host = MacHost::new();
    let cache = Box::new(
        Cache::new(
            host,
            Config {
                opts,
                smc: true,
                ..oracle_config()
            },
        )
        .unwrap(),
    );
    let mut thread = cache.attach().unwrap();
    fault::install().unwrap();

    // 1. Protected page: tight loop compiles in-region (`loops_compiled` increments).
    //    Trailing `int3` (0xcc) bounds the multi-block region right at `end`.
    let mut page = Mapping::new(CODE_BASE, 0x1000).unwrap();
    // loop: add rax, 1; dec rcx; jnz loop; int3
    let plain_loop = [0x48u8, 0x83, 0xc0, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xf7, 0xcc];
    page.bytes_mut()[..plain_loop.len()].copy_from_slice(&plain_loop);
    let page_base = page.base;
    let page_len = page.len;
    let fetch = |pc: u64, dst: &mut [u8]| -> usize {
        if pc < page_base || pc >= page_base + page_len as u64 {
            return 0;
        }
        let off = (pc - page_base) as usize;
        let n = dst.len().min(page_len - off);
        // SAFETY: `page` stays mapped for the whole test; reads live guest bytes.
        unsafe {
            std::ptr::copy_nonoverlapping((page_base as *const u8).add(off), dst.as_mut_ptr(), n);
        }
        n
    };
    let (jit_lo, jit_hi) = cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: cache.glue().trap,
        index: cache.index(),
        mem_lo: page.base,
        mem_hi: page.base + page.len as u64,
        smc: &*cache,
    });
    let st = &mut thread.state;
    st.gpr = [0; 16];
    st.gpr[4] = MEM_BASE + 0x1800;
    st.gpr[RCX] = 200;
    st.rip = page.base;
    st.mxcsr = 0x1f80;
    st.fuel = u64::MAX / 2;
    assert_eq!(
        cache.run(&mut thread, &fetch, None),
        Stop::Fault {
            reason: armor_core::state::Reason::Breakpoint,
            rip: page.base + 10,
        }
    );
    assert_eq!(thread.state.gpr[RAX], 200);
    assert!(
        cache.stats.loops_compiled.load(Relaxed) >= 1,
        "Protected page loop must compile in-region"
    );

    // 2. Promote `page` to Checked (4 write faults overwriting the live
    //    `plain_loop` translation on the Protected page), then run an inline-SMC loop that mutates the immediate
    //    byte of `add eax, imm8` on every iteration:
    //      0x00: inc byte [rdi]          (fe 07)   -- patches byte at 0x04 (`imm8`)
    //      0x02: add eax, 0              (83 c0 00)
    //      0x05: dec ecx                 (ff c9)
    //      0x07: jnz -9 -> 0x00          (75 f7)
    //      0x09: int3                    (cc)
    //    `compile()` must disable `in_region_loops` for a looping region that stores
    //    and cut at `first_write_before_end` on Checked pages so stale imm8 bytes are
    //    never executed: sum(1..=20) = 210.
    let smc_base = page.base + 0x100;
    #[rustfmt::skip]
    let smc_loop: [u8; 10] = [
        0xfe, 0x07,       // inc byte [rdi]
        0x83, 0xc0, 0x00, // add eax, 0 (byte at +4 mutated inline!)
        0xff, 0xc9,       // dec ecx
        0x75, 0xf7,       // jnz -9 -> 0x00
        0xcc,             // int3
    ];
    // Each fault overwrites the live `plain_loop` region; re-running it
    // recompiles the region and re-protects `page`. Fault 4 -> Checked.
    for n in 1..=4 {
        assert_eq!(cache.stats.checked_pages.load(Relaxed), 0, "fault {n}");
        assert!(cache.on_write_fault(page.base + 1));
        let st = &mut thread.state;
        st.gpr = [0; 16];
        st.gpr[4] = MEM_BASE + 0x1800;
        st.gpr[RCX] = 5;
        st.rip = page.base;
        st.mxcsr = 0x1f80;
        st.fuel = u64::MAX / 2;
        assert_eq!(
            cache.run(&mut thread, &fetch, None),
            Stop::Fault {
                reason: armor_core::state::Reason::Breakpoint,
                rip: page.base + 10,
            }
        );
    }
    assert_eq!(
        cache.stats.checked_pages.load(Relaxed),
        1,
        "page must promote to Checked after 4 code-overwrite faults"
    );
    let loops_before = cache.stats.loops_compiled.load(Relaxed);
    page.bytes_mut()[0x100..0x100 + smc_loop.len()].copy_from_slice(&smc_loop);
    let st = &mut thread.state;
    st.gpr = [0; 16];
    st.gpr[4] = MEM_BASE + 0x1800;
    st.gpr[RCX] = 20;
    st.gpr[7] = smc_base + 4; // rdi = &imm8
    st.rip = smc_base;
    st.mxcsr = 0x1f80;
    st.fuel = u64::MAX / 2;
    assert_eq!(
        cache.run(&mut thread, &fetch, None),
        Stop::Fault {
            reason: armor_core::state::Reason::Breakpoint,
            rip: smc_base + 10,
        }
    );
    assert_eq!(
        thread.state.gpr[RAX], 210,
        "inline-SMC loop on Checked page must observe every written immediate (sum 1..=20)"
    );
    assert_eq!(
        cache.stats.loops_compiled.load(Relaxed),
        loops_before,
        "a storing loop on a Checked page must not compile in-region"
    );
    drop(_armed);
    cache.detach(thread);
}

#[test]
fn tb_w_x87_fp64_atomic_loops_rosetta_faults_and_bench() {
    use core::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. `w_x87_basel`: exact 5-way unrolled Basel `1/(k*k)` inner loop shape from `tb.exe`
    //    (ST0=k_f64, ST1=sum, ST2=1.0; [rbx]=5.0f32; eax=4, edx=4+5*iters).
    //    Setup: fld qword [rsi+16] (1.0); fld qword [rsi+8] (sum=0.0); fld qword [rsi] (k=1.0)
    //    Loop at +9 (84 bytes): 5 terms + `fadd dword [rbx]; add eax, 5; cmp eax, edx; jne loop`
    //    Epilogue: `fstp qword [rdi]; fstp qword [rdi+8]; fstp qword [rdi+16]`
    #[rustfmt::skip]
    let x87_basel_body: [u8; 82] = [
        0xd9, 0xc0,                   // fld st(0)
        0xd8, 0xc9,                   // fmul st(0), st(1)
        0xd8, 0xfb,                   // fdivr st(0), st(3)
        0xde, 0xc2,                   // faddp st(2), st(0)
        0x8d, 0x48, 0xfd,             // lea ecx, [rax-3]
        0x89, 0x4c, 0x24, 0x38,       // mov [rsp+0x38], ecx
        0xdb, 0x44, 0x24, 0x38,       // fild dword [rsp+0x38]
        0xdc, 0xc8,                   // fmul st(0), st(0)
        0xd8, 0xfb,                   // fdivr st(0), st(3)
        0xde, 0xc2,                   // faddp st(2), st(0)
        0x8d, 0x48, 0xfe,             // lea ecx, [rax-2]
        0x89, 0x4c, 0x24, 0x34,       // mov [rsp+0x34], ecx
        0xdb, 0x44, 0x24, 0x34,       // fild dword [rsp+0x34]
        0xdc, 0xc8,                   // fmul st(0), st(0)
        0xd8, 0xfb,                   // fdivr st(0), st(3)
        0xde, 0xc2,                   // faddp st(2), st(0)
        0x8d, 0x48, 0xff,             // lea ecx, [rax-1]
        0x89, 0x4c, 0x24, 0x30,       // mov [rsp+0x30], ecx
        0xdb, 0x44, 0x24, 0x30,       // fild dword [rsp+0x30]
        0xdc, 0xc8,                   // fmul st(0), st(0)
        0xd8, 0xfb,                   // fdivr st(0), st(3)
        0xde, 0xc2,                   // faddp st(2), st(0)
        0x89, 0x44, 0x24, 0x2c,       // mov [rsp+0x2c], eax
        0xdb, 0x44, 0x24, 0x2c,       // fild dword [rsp+0x2c]
        0xdc, 0xc8,                   // fmul st(0), st(0)
        0xd8, 0xfb,                   // fdivr st(0), st(3)
        0xde, 0xc2,                   // faddp st(2), st(0)
        0xd8, 0x03,                   // fadd dword [rbx]
        0x83, 0xc0, 0x05,             // add eax, 5
        0x39, 0xd0,                   // cmp eax, edx
        0x75, 0xae,                   // jne -82 -> 0
    ];
    let mut x87_basel_code = Vec::new();
    x87_basel_code.extend_from_slice(&[
        0xdb, 0xe3, // fninit
        0xdd, 0x46, 0x10, // fld qword [rsi+16] (1.0 -> ST2)
        0xdd, 0x46, 0x08, // fld qword [rsi+8]  (0.0 -> ST1)
        0xdd, 0x06, // fld qword [rsi]    (1.0 -> ST0)
    ]);
    x87_basel_code.extend_from_slice(&x87_basel_body);
    x87_basel_code.extend_from_slice(&[
        0xdd, 0x1f, // fstp qword [rdi]
        0xdd, 0x5f, 0x08, // fstp qword [rdi+8]
        0xdd, 0x5f, 0x10, // fstp qword [rdi+16]
    ]);
    let mk_basel = |iters: u32, rbx: u64| -> Case {
        let mut c = case(&x87_basel_code);
        c.gpr[RAX] = 4;
        c.gpr[2] = 4 + 5 * iters as u64; // rdx
        c.gpr[RBX] = rbx;
        c.gpr[6] = MEM_BASE + 0x100; // rsi
        c.gpr[7] = MEM_BASE + 0x200; // rdi
        c.mem[0x100..0x108].copy_from_slice(&1.0f64.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&0.0f64.to_bits().to_le_bytes());
        c.mem[0x110..0x118].copy_from_slice(&1.0f64.to_bits().to_le_bytes());
        c.mem[0x120..0x124].copy_from_slice(&5.0f32.to_bits().to_le_bytes());
        c
    };
    let c_basel = mk_basel(200, MEM_BASE + 0x120);
    let r_basel = ros.run(&c_basel).unwrap();

    // Basel fault test (`fadd dword [rbx]; add rbx, 4`) at iter 0 AND iter 7!
    #[rustfmt::skip]
    let mut basel_fault_body = x87_basel_body[..75].to_vec();
    basel_fault_body.extend_from_slice(&[
        0x48, 0x83, 0xc3, 0x04, // add rbx, 4
        0x83, 0xc0, 0x05, // add eax, 5
        0x39, 0xd0, // cmp eax, edx
        0x75, 0xaa, // jne -86 -> 0
    ]);
    let mut basel_fault_code = vec![0xdb, 0xe3, 0xdd, 0x46, 0x10, 0xdd, 0x46, 0x08, 0xdd, 0x06];
    basel_fault_code.extend_from_slice(&basel_fault_body);
    let mk_basel_fault = |fault_iter: usize| -> Case {
        let mut c = case(&basel_fault_code);
        c.mem = vec![0u8; 0x4000];
        c.gpr[4] = MEM_BASE + 0x3800;
        c.gpr[RAX] = 4;
        c.gpr[2] = 4 + 5 * 200;
        c.gpr[6] = MEM_BASE + 0x100;
        c.gpr[RBX] = MEM_BASE + 0x4000 - (fault_iter as u64) * 4;
        c.rflags = 0x246;
        c.mem[0x100..0x108].copy_from_slice(&1.0f64.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&0.0f64.to_bits().to_le_bytes());
        c.mem[0x110..0x118].copy_from_slice(&1.0f64.to_bits().to_le_bytes());
        for i in 0..fault_iter {
            let off = 0x4000 - (fault_iter - i) * 4;
            c.mem[off..off + 4].copy_from_slice(&5.0f32.to_bits().to_le_bytes());
        }
        c
    };
    let c_basel_f0 = mk_basel_fault(0);
    let r_basel_f0 = ros.run(&c_basel_f0).unwrap_err();
    let c_basel_f7 = mk_basel_fault(7);
    let r_basel_f7 = ros.run(&c_basel_f7).unwrap_err();

    // 2. `w_x87_newton`: exact 5-way unrolled Newton `sqrt` inner loop from `tb.exe`.
    //    ST0=x, ST1=0.5, ST2=S; 5x (`fld st(2); fdiv st(0), st(1); faddp st(1), st(0); fmul st(0), st(1)`),
    //    `add eax, -5; jne loop`.
    #[rustfmt::skip]
    let x87_newton_body: [u8; 45] = [
        0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9,
        0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9,
        0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9,
        0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9,
        0xd9, 0xc2, 0xd8, 0xf1, 0xde, 0xc1, 0xd8, 0xc9,
        0x83, 0xc0, 0xfb, // add eax, -5
        0x75, 0xd3,       // jne -45 -> 0
    ];
    let mut x87_newton_code = vec![
        0xdb, 0xe3, // fninit
        0xdd, 0x46, 0x10, // fld qword [rsi+16] (S = 2.0 -> ST2)
        0xdd, 0x46, 0x08, // fld qword [rsi+8]  (0.5   -> ST1)
        0xdd, 0x06, // fld qword [rsi]    (x=1.5 -> ST0)
    ];
    x87_newton_code.extend_from_slice(&x87_newton_body);
    x87_newton_code.extend_from_slice(&[0xdd, 0x1f, 0xdd, 0x5f, 0x08, 0xdd, 0x5f, 0x10]);
    let mk_newton = |iters: u32| -> Case {
        let mut c = case(&x87_newton_code);
        c.gpr[RAX] = 5 * iters as u64;
        c.gpr[6] = MEM_BASE + 0x100;
        c.gpr[7] = MEM_BASE + 0x200;
        c.mem[0x100..0x108].copy_from_slice(&1.5f64.to_bits().to_le_bytes());
        c.mem[0x108..0x110].copy_from_slice(&0.5f64.to_bits().to_le_bytes());
        c.mem[0x110..0x118].copy_from_slice(&2.0f64.to_bits().to_le_bytes());
        c
    };
    let c_newton = mk_newton(200);
    let r_newton = ros.run(&c_newton).unwrap();

    // 3. `w_x87_horner`: exact Horner polynomial + `dec eax; jne` (`FlagsMerge` + `EntryCf`!).
    //    ST0=step, ST1=acc, ST2=x; [rbx+0..56] = coefficients c0..c6.
    #[rustfmt::skip]
    let x87_horner_body: [u8; 49] = [
        0xd9, 0xc2,                   // fld st(2)              (x)
        0xdc, 0x0b,                   // fmul qword [rbx]       (x * c0)
        0xd9, 0xc0,                   // fld st(0)
        0xdc, 0x4b, 0x08,             // fmul qword [rbx+8]
        0xdc, 0x43, 0x10,             // fadd qword [rbx+16]
        0xd8, 0xc9,                   // fmul st(0), st(1)
        0xdc, 0x43, 0x18,             // fadd qword [rbx+24]
        0xd8, 0xc9,                   // fmul st(0), st(1)
        0xdc, 0x43, 0x20,             // fadd qword [rbx+32]
        0xd8, 0xc9,                   // fmul st(0), st(1)
        0xd9, 0xc9,                   // fxch st(1)
        0xdc, 0x43, 0x28,             // fadd qword [rbx+40]
        0xd9, 0xc9,                   // fxch st(1)
        0xdc, 0x43, 0x30,             // fadd qword [rbx+48]
        0xde, 0xf1,                   // fdivp st(1), st(0)
        0xde, 0xc2,                   // faddp st(2), st(0)
        0xdc, 0xc2,                   // fadd st(2), st(0)
        0xff, 0xc8,                   // dec eax  (preserves CF -> EntryCf!)
        0x75, 0xd4,                   // jne -44 -> wait: compute exact rel8 below!
        0x90, 0x90, 0x90, 0x90, 0x90,
    ];
    let mut x87_horner_loop = x87_horner_body[..44].to_vec();
    let hlen = x87_horner_loop.len();
    x87_horner_loop[hlen - 1] = (-(hlen as i8)) as u8;
    let mut x87_horner_code = vec![
        0xdb, 0xe3, // fninit
        0xdd, 0x46, 0x10, // fld qword [rsi+16] (x=0.1 -> ST2)
        0xdd, 0x46, 0x08, // fld qword [rsi+8]  (acc=0.0 -> ST1)
        0xdd, 0x06, // fld qword [rsi]    (step=0.001 -> ST0)
    ];
    x87_horner_code.extend_from_slice(&x87_horner_loop);
    x87_horner_code.extend_from_slice(&[0xdd, 0x1f, 0xdd, 0x5f, 0x08, 0xdd, 0x5f, 0x10]);
    let init_horner_mem = |mem: &mut [u8]| {
        mem[0x100..0x108].copy_from_slice(&0.001f64.to_bits().to_le_bytes());
        mem[0x108..0x110].copy_from_slice(&0.0f64.to_bits().to_le_bytes());
        mem[0x110..0x118].copy_from_slice(&0.1f64.to_bits().to_le_bytes());
        let coeffs = [0.5f64, 0.25, 0.75, 0.125, 0.375, 1.5, 0.625];
        for (i, &v) in coeffs.iter().enumerate() {
            mem[0x120 + i * 8..0x128 + i * 8].copy_from_slice(&v.to_bits().to_le_bytes());
        }
    };
    let mk_horner = |iters: u32, rflags: u64| -> Case {
        let mut c = case(&x87_horner_code);
        c.gpr[RAX] = iters as u64;
        c.gpr[RBX] = MEM_BASE + 0x120;
        c.gpr[6] = MEM_BASE + 0x100;
        c.gpr[7] = MEM_BASE + 0x200;
        c.rflags = rflags;
        init_horner_mem(&mut c.mem);
        c
    };
    let c_horner_cf0 = mk_horner(200, 0x002); // CF = 0
    let r_horner_cf0 = ros.run(&c_horner_cf0).unwrap();
    let c_horner_cf1 = mk_horner(200, 0x003); // CF = 1
    let r_horner_cf1 = ros.run(&c_horner_cf1).unwrap();

    // Horner fault at iter 0 and iter 5 (with BOTH CF=0 and CF=1) via `add rdx, 8; fadd qword [rdx]`!
    #[rustfmt::skip]
    let mut horner_fault_loop: Vec<u8> = vec![
        0xd9, 0xc2,             // fld st(2)
        0xdc, 0x02,             // fmul qword [rdx]  (faults at page edge on iter k!)
        0xde, 0xc2,             // faddp st(2), st(0)
        0xdc, 0xc2,             // fadd st(2), st(0)
        0x48, 0x83, 0xc2, 0x08, // add rdx, 8 (wait: place BEFORE dec eax? No, after fmul so CF comes from add or place lea!)
        // Use `lea rdx, [rdx+8]` so `dec eax` preserves entry CF (EntryCf)!
    ];
    horner_fault_loop.truncate(8);
    horner_fault_loop.extend_from_slice(&[
        0x48, 0x8d, 0x52, 0x08, // lea rdx, [rdx+8]  (0 flags modified!)
        0xff, 0xc8, // dec eax           (preserves CF -> EntryCf!)
        0x75, 0xf0, // jne -16 -> 0
    ]);
    let mut horner_fault_code = vec![0xdb, 0xe3, 0xdd, 0x46, 0x10, 0xdd, 0x46, 0x08, 0xdd, 0x06];
    horner_fault_code.extend_from_slice(&horner_fault_loop);
    let mk_horner_fault = |fault_iter: usize, rflags: u64| -> Case {
        let mut c = case(&horner_fault_code);
        c.mem = vec![0u8; 0x4000];
        c.gpr[4] = MEM_BASE + 0x3800;
        c.gpr[RAX] = 200;
        c.gpr[6] = MEM_BASE + 0x100;
        c.gpr[2] = MEM_BASE + 0x4000 - (fault_iter as u64) * 8;
        c.rflags = rflags;
        init_horner_mem(&mut c.mem);
        for i in 0..fault_iter {
            let off = 0x4000 - (fault_iter - i) * 8;
            let v = 0.5 + (i as f64) * 0.125;
            c.mem[off..off + 8].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        c
    };
    let c_hf_0_cf0 = mk_horner_fault(0, 0x002);
    let r_hf_0_cf0 = ros.run(&c_hf_0_cf0).unwrap_err();
    let c_hf_5_cf0 = mk_horner_fault(5, 0x002);
    let r_hf_5_cf0 = ros.run(&c_hf_5_cf0).unwrap_err();
    let c_hf_5_cf1 = mk_horner_fault(5, 0x003);
    let r_hf_5_cf1 = ros.run(&c_hf_5_cf1).unwrap_err();

    // 4. `w_fp64_nbody`: exact `FP64_INNER` bytes from `tb.exe` (`add rdi, 56; dec rsi; jne`).
    //    Body struct = 56 bytes (x, y, z, vx, vy, vz, mass): r11 = &body[i], rdi = &body[j].mass (base+48).
    #[rustfmt::skip]
    let fp64_inner_bytes: [u8; 226] = [
        0x66, 0x45, 0x0f, 0x28, 0xf3, 0xf2, 0x44, 0x0f, 0x5c, 0x77, 0xe0, 0xf2, 0x0f, 0x10, 0x07,
        0xf2, 0x45, 0x0f, 0x10, 0x4b, 0x28, 0x66, 0x41, 0x0f, 0x28, 0xde, 0xf2, 0x0f, 0x59, 0xd8,
        0x66, 0x0f, 0x10, 0x67, 0xd0, 0x66, 0x44, 0x0f, 0x28, 0xd5, 0x66, 0x44, 0x0f, 0x5c, 0xd4,
        0x66, 0x41, 0x0f, 0x28, 0xe2, 0x66, 0x41, 0x0f, 0x59, 0xe2, 0x66, 0x0f, 0x15, 0xe4, 0x66,
        0x45, 0x0f, 0x28, 0xfa, 0xf2, 0x45, 0x0f, 0x59, 0xfa, 0xf2, 0x44, 0x0f, 0x58, 0xfc, 0x66,
        0x41, 0x0f, 0x28, 0xe6, 0xf2, 0x41, 0x0f, 0x59, 0xe6, 0xf2, 0x41, 0x0f, 0x58, 0xe7, 0x45,
        0x0f, 0x57, 0xff, 0xf2, 0x44, 0x0f, 0x51, 0xfc, 0xf2, 0x44, 0x0f, 0x59, 0xfc, 0x66, 0x44,
        0x0f, 0x28, 0xc6, 0xf2, 0x45, 0x0f, 0x5e, 0xc7, 0x66, 0x41, 0x0f, 0x10, 0x63, 0x18, 0x66,
        0x0f, 0x14, 0xc0, 0x66, 0x41, 0x0f, 0x59, 0xc2, 0xf2, 0x41, 0x0f, 0x59, 0xd8, 0xf2, 0x45,
        0x0f, 0x59, 0xf4, 0xf2, 0x45, 0x0f, 0x59, 0xf0, 0x66, 0x45, 0x0f, 0x14, 0xc0, 0x66, 0x41,
        0x0f, 0x59, 0xc0, 0x66, 0x0f, 0x5c, 0xe0, 0x66, 0x41, 0x0f, 0x11, 0x63, 0x18, 0xf2, 0x44,
        0x0f, 0x5c, 0xcb, 0xf2, 0x45, 0x0f, 0x11, 0x4b, 0x28, 0x66, 0x45, 0x0f, 0x59, 0xd5, 0x66,
        0x0f, 0x10, 0x47, 0xe8, 0x66, 0x45, 0x0f, 0x59, 0xd0, 0x66, 0x44, 0x0f, 0x58, 0xd0, 0x66,
        0x44, 0x0f, 0x11, 0x57, 0xe8, 0xf2, 0x44, 0x0f, 0x58, 0x77, 0xf8, 0xf2, 0x44, 0x0f, 0x11,
        0x77, 0xf8, 0x48, 0x83, 0xc7, 0x38, 0x48, 0xff, 0xce, 0x0f, 0x85, 0x1e, 0xff, 0xff, 0xff,
        0x90,
    ];
    let mut fp64_code = fp64_inner_bytes[..225].to_vec();
    let rel32 = -(fp64_code.len() as i32);
    fp64_code[221..225].copy_from_slice(&rel32.to_le_bytes());
    let mk_fp64 = |n_bodies: usize, fault_at: Option<usize>| -> Case {
        let mut c = case(&fp64_code);
        let mem_len = if fault_at.is_some() || n_bodies * 56 + 0x400 <= 0x3400 {
            0x4000
        } else {
            (n_bodies * 56 + 0x2000).next_multiple_of(0x4000)
        };
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + (mem_len - 0x800) as u64;
        // body[0] at 0x100 (r11)
        let write_body = |mem: &mut [u8], off: usize, k: usize| {
            let vals = [
                1.0 + (k as f64) * 0.75,
                -0.5 + (k as f64) * 0.5,
                0.25 + (k as f64) * 0.25,
                0.01 * (k as f64),
                -0.02 * (k as f64),
                0.03 * (k as f64),
                0.5 + (k as f64) * 0.1,
            ];
            for (j, &v) in vals.iter().enumerate() {
                mem[off + j * 8..off + j * 8 + 8].copy_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        write_body(&mut c.mem, 0x100, 0);
        c.gpr[11] = MEM_BASE + 0x100; // r11 = &body[0]
        // xmm5 = (x0, y0), xmm11 = z0, xmm6 = dt (0.01), xmm12 = mass0, xmm13 = (mass0, mass0)
        let x0 = 1.0f64.to_bits() as u128;
        let y0 = (-0.5f64).to_bits() as u128;
        let m0 = 0.5f64.to_bits() as u128;
        c.xmm[5] = x0 | (y0 << 64);
        c.xmm[11] = 0.25f64.to_bits() as u128;
        c.xmm[6] = 0.01f64.to_bits() as u128;
        c.xmm[12] = m0;
        c.xmm[13] = m0 | (m0 << 64);
        c.gpr[6] = n_bodies as u64; // rsi = count
        if let Some(fi) = fault_at {
            // Place body[0..fi] right before 0x4000 so body[fi] faults on `[rdi-0x20]`!
            let start = 0x4000 - fi * 56;
            for k in 0..fi {
                write_body(&mut c.mem, start + k * 56, k + 1);
            }
            c.gpr[7] = MEM_BASE + (start + 48) as u64;
        } else {
            let start = 0x200;
            for k in 0..n_bodies {
                write_body(&mut c.mem, start + k * 56, k + 1);
            }
            c.gpr[7] = MEM_BASE + (start + 48) as u64;
        }
        c.rflags = 0x246;
        c
    };
    let c_fp64 = mk_fp64(160, None);
    let r_fp64 = ros.run(&c_fp64).unwrap();
    let c_fp64_f0 = mk_fp64(160, Some(0));
    let r_fp64_f0 = ros.run(&c_fp64_f0).unwrap_err();
    let c_fp64_f3 = mk_fp64(160, Some(3));
    let r_fp64_f3 = ros.run(&c_fp64_f3).unwrap_err();

    // 5. `w_atomic_hdr`: exact `ATOMIC_HDR` 3-backedge loop shape (`NzcvOnly`!).
    //    rcx = &arg { sum: i64, limit: i32, bias: i32 }, r9 = &shared_ctr, r10 = &shared_max, rdx = i.
    #[rustfmt::skip]
    let atomic_hdr_code: [u8; 51] = [
        // 0x00:
        0x48, 0xff, 0xc2,             // inc rdx
        0x48, 0x63, 0x41, 0x08,       // movsxd rax, dword [rcx+8]
        0x48, 0x39, 0xc2,             // cmp rdx, rax
        0x7d, 0x27,                   // jge +39 -> 0x33 (end)
        // 0x0c:
        0xf0, 0x49, 0xff, 0x01,       // lock inc qword [r9]
        0xf0, 0x48, 0x83, 0x01, 0x03, // lock add qword [rcx], 3
        0xf6, 0xc2, 0x0f,             // test dl, 0xf
        0x75, 0xe6,                   // jne -26 -> 0x00
        // 0x1a:
        0x48, 0x63, 0x41, 0x0c,       // movsxd rax, dword [rcx+12]
        0x4c, 0x8d, 0x04, 0x90,       // lea r8, [rax + rdx*4]
        0x49, 0x8b, 0x02,             // mov rax, [r10]
        // 0x25 (cas retry):
        0x4c, 0x39, 0xc0,             // cmp rax, r8
        0x73, 0xd6,                   // jae -42 -> 0x00
        0xf0, 0x4d, 0x0f, 0xb1, 0x02, // lock cmpxchg [r10], r8
        0x75, 0xf4,                   // jne -12 -> 0x25
        0xeb, 0xcd,                   // jmp -51 -> 0x00
    ];
    let atomic_hdr = &atomic_hdr_code[..];
    let mk_atomic = |limit: i32, rcx_off: u64, rflags: u64| -> Case {
        let mut c = case(atomic_hdr);
        c.mem = vec![0u8; 0x4000];
        c.gpr[4] = MEM_BASE + 0x3800;
        c.gpr[RCX] = MEM_BASE + rcx_off;
        c.gpr[2] = 0; // rdx = 0
        c.gpr[9] = MEM_BASE + 0x200; // shared_ctr
        c.gpr[10] = MEM_BASE + 0x208; // shared_max
        c.rflags = rflags;
        if rcx_off + 16 <= 0x4000 {
            let o = rcx_off as usize;
            c.mem[o + 8..o + 12].copy_from_slice(&limit.to_le_bytes());
            c.mem[o + 12..o + 16].copy_from_slice(&7i32.to_le_bytes());
        }
        c
    };
    let c_atomic = mk_atomic(200, 0x100, 0x003);
    let r_atomic = ros.run(&c_atomic).unwrap();
    // Fault on `movsxd rax, [rcx+8]` at iter 0 (rcx = 0x4000 - 8): tests entry CF preservation!
    let c_atomic_f0_cf0 = mk_atomic(200, 0x4000 - 8, 0x002);
    let r_atomic_f0_cf0 = ros.run(&c_atomic_f0_cf0).unwrap_err();
    let c_atomic_f0_cf1 = mk_atomic(200, 0x4000 - 8, 0x003);
    let r_atomic_f0_cf1 = ros.run(&c_atomic_f0_cf1).unwrap_err();
    // Fault at iter 17 (after BOTH back-edge 1 `testb` AND back-edge 2 `cmp; jae`!) by using
    // `add rcx, 0`? Instead, advance `r9` on `lock inc [r9]`? Better: fault at iter 17 via
    // a tiny variant with `lea r11, [r11+8]; mov rax, [r11]`? No, fault on `[rcx+8]` by
    // stepping `rcx` doesn't change `NzcvOnly`, so let's make a 2-line stepping variant that
    // faults on iter 17 (right after back-edge 2 `cmp; jae` on iter 16 -> CF=0 from jae!).
    #[rustfmt::skip]
    let atomic_hdr_fault_iter17: [u8; 50] = [
        0x48, 0xff, 0xc2,             // inc rdx
        0x48, 0x63, 0x41, 0x08,       // movsxd rax, dword [rcx+8]
        0x48, 0x39, 0xc2,             // cmp rdx, rax
        0x7d, 0x26,                   // jge +38 -> 0x32
        0x48, 0x8d, 0x49, 0x10,       // lea rcx, [rcx+16]  (steps struct; faults at iter 17!)
        0xf0, 0x49, 0xff, 0x01,       // lock inc qword [r9]
        0xf6, 0xc2, 0x0f,             // test dl, 0xf
        0x75, 0xe7,                   // jne -25 -> 0x00
        0x48, 0x63, 0x41, 0xfc,       // movsxd rax, dword [rcx-4]
        0x4c, 0x8d, 0x04, 0x90,       // lea r8, [rax + rdx*4]
        0x49, 0x8b, 0x02,             // mov rax, [r10]
        0x4c, 0x39, 0xc0,             // cmp rax, r8
        0x73, 0xd7,                   // jae -41 -> 0x00
        0xf0, 0x4d, 0x0f, 0xb1, 0x02, // lock cmpxchg [r10], r8
        0x75, 0xf4,                   // jne -12 -> cas
        0xeb, 0xce,                   // jmp -50 -> 0x00
    ];
    let atomic_f17_code = &atomic_hdr_fault_iter17[..];
    let mut c_atomic_f17 = case(atomic_f17_code);
    c_atomic_f17.mem = vec![0u8; 0x4000];
    c_atomic_f17.gpr[4] = MEM_BASE + 0x3800;
    let start_rcx = 0x4000 - 17 * 16;
    c_atomic_f17.gpr[RCX] = MEM_BASE + start_rcx as u64;
    c_atomic_f17.gpr[9] = MEM_BASE + 0x200;
    c_atomic_f17.gpr[10] = MEM_BASE + 0x208;
    // Put huge `shared_max` so iter 16 takes Back-edge 2 (`cmp rax, r8; jae`, Form::Sub -> cfinv)!
    c_atomic_f17.mem[0x208..0x210].copy_from_slice(&1_000_000u64.to_le_bytes());
    for i in 0..17usize {
        let o = start_rcx + i * 16;
        c_atomic_f17.mem[o + 8..o + 12].copy_from_slice(&200i32.to_le_bytes());
        c_atomic_f17.mem[o + 12..o + 16].copy_from_slice(&7i32.to_le_bytes());
    }
    c_atomic_f17.rflags = 0x003; // initial CF=1, iter 16 `jae` sets CF=0!
    let r_atomic_f17 = ros.run(&c_atomic_f17).unwrap_err();

    let assert_f64_near = |label: &str, got: &[u8], want: &[u8], off: usize| {
        let a = read_f64(got, off);
        let b = read_f64(want, off);
        let tol = b.abs().max(1.0) * 1e-12;
        assert!(
            (a - b).abs() <= tol,
            "{label} @+{off:#x}: got={a:.17e} want={b:.17e}"
        );
    };

    let assert_state_eq =
        |label: &str, got: &armor_oracle::State, want: &armor_oracle::State, fmask: u64| {
            assert_eq!(got.gpr, want.gpr, "{label}: GPR");
            assert_eq!(got.xmm, want.xmm, "{label}: XMM");
            assert_eq!(
                got.rflags & fmask,
                want.rflags & fmask,
                "{label}: RFLAGS got={:#x} want={:#x}",
                got.rflags & fmask,
                want.rflags & fmask
            );
            assert_eq!(got.mem, want.mem, "{label}: mem");
        };

    // --- Part A: Rosetta differential + I3 fault-exactness + `loops_compiled > 0` ---
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        for fuel_poll in [false, true] {
            let tag = format!("afp={} fp={}", features.afp, fuel_poll);
            let opts = Options {
                features,
                policy: armor_core::policy::Policy::Proven,
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            };
            let (_g, mut fl) = armor_with(opts);

            // 1. Basel completion + `loops_compiled > 0` + iter 0 & iter 7 faults
            let l0 = fl.cache.stats.loops_compiled.load(Relaxed);
            let sf = fl.run(&c_basel).unwrap();
            assert!(
                fl.cache.stats.loops_compiled.load(Relaxed) > l0,
                "w_x87_basel ({tag}) must compile in-region loop"
            );
            assert_eq!(sf.gpr, r_basel.gpr, "basel GPR ({tag})");
            assert_eq!(
                sf.rflags & 0x8d5,
                r_basel.rflags & 0x8d5,
                "basel flags ({tag})"
            );
            for off in [0x200, 0x208, 0x210] {
                assert_f64_near(&format!("basel ({tag})"), &sf.mem, &r_basel.mem, off);
            }
            for (flbl, cf, rf) in [
                ("basel_f0", &c_basel_f0, &r_basel_f0),
                ("basel_f7", &c_basel_f7, &r_basel_f7),
            ] {
                let ff = fl.run(cf).unwrap_err();
                assert_eq!(ff.rip, rf.rip, "{flbl} rip ({tag})");
                assert_state_eq(
                    &format!("{flbl} ({tag})"),
                    ff.state.as_ref().unwrap(),
                    rf.state.as_ref().unwrap(),
                    0x8d5,
                );
            }

            // 2. Newton completion + `loops_compiled > 0`
            let l0 = fl.cache.stats.loops_compiled.load(Relaxed);
            let sf = fl.run(&c_newton).unwrap();
            assert!(
                fl.cache.stats.loops_compiled.load(Relaxed) > l0,
                "w_x87_newton ({tag}) must compile in-region loop"
            );
            assert_eq!(sf.gpr, r_newton.gpr, "newton GPR ({tag})");
            assert_eq!(
                sf.rflags & 0x8d5,
                r_newton.rflags & 0x8d5,
                "newton flags ({tag})"
            );
            for off in [0x200, 0x208, 0x210] {
                assert_f64_near(&format!("newton ({tag})"), &sf.mem, &r_newton.mem, off);
            }

            // 3. Horner completion (CF=0 & CF=1) + `loops_compiled > 0` + iter 0/5 faults (CF=0 & CF=1)
            let l0 = fl.cache.stats.loops_compiled.load(Relaxed);
            for (hlbl, ch, rh) in [
                ("horner_cf0", &c_horner_cf0, &r_horner_cf0),
                ("horner_cf1", &c_horner_cf1, &r_horner_cf1),
            ] {
                let sf = fl.run(ch).unwrap();
                assert_eq!(sf.gpr, rh.gpr, "{hlbl} GPR ({tag})");
                assert_eq!(sf.rflags & 0x8d5, rh.rflags & 0x8d5, "{hlbl} flags ({tag})");
                for off in [0x200, 0x208, 0x210] {
                    assert_f64_near(&format!("{hlbl} ({tag})"), &sf.mem, &rh.mem, off);
                }
            }
            assert!(
                fl.cache.stats.loops_compiled.load(Relaxed) > l0,
                "w_x87_horner ({tag}) must compile in-region loop"
            );
            for (flbl, cf, rf) in [
                ("horner_f0_cf0", &c_hf_0_cf0, &r_hf_0_cf0),
                ("horner_f5_cf0", &c_hf_5_cf0, &r_hf_5_cf0),
                ("horner_f5_cf1", &c_hf_5_cf1, &r_hf_5_cf1),
            ] {
                let ff = fl.run(cf).unwrap_err();
                assert_eq!(ff.rip, rf.rip, "{flbl} rip ({tag})");
                assert_state_eq(
                    &format!("{flbl} ({tag})"),
                    ff.state.as_ref().unwrap(),
                    rf.state.as_ref().unwrap(),
                    0x8d5,
                );
            }

            // 4. `w_fp64_nbody` completion + `loops_compiled > 0` + iter 0 & iter 3 faults
            let l0 = fl.cache.stats.loops_compiled.load(Relaxed);
            let sf = fl.run(&c_fp64).unwrap();
            assert!(
                fl.cache.stats.loops_compiled.load(Relaxed) > l0,
                "w_fp64_nbody ({tag}) must compile in-region loop"
            );
            assert_state_eq(&format!("fp64_nbody ({tag})"), &sf, &r_fp64, 0x8d5);
            for (flbl, cf, rf) in [
                ("fp64_f0", &c_fp64_f0, &r_fp64_f0),
                ("fp64_f3", &c_fp64_f3, &r_fp64_f3),
            ] {
                let ff = fl.run(cf).unwrap_err();
                assert_eq!(ff.rip, rf.rip, "{flbl} rip ({tag})");
                assert_state_eq(
                    &format!("{flbl} ({tag})"),
                    ff.state.as_ref().unwrap(),
                    rf.state.as_ref().unwrap(),
                    0x8d5,
                );
            }

            // 5. `w_atomic_hdr` completion + `loops_compiled > 0` + iter 0 & iter 17 faults
            let l0 = fl.cache.stats.loops_compiled.load(Relaxed);
            let sf = fl.run(&c_atomic).unwrap();
            assert!(
                fl.cache.stats.loops_compiled.load(Relaxed) > l0,
                "w_atomic_hdr ({tag}) must compile in-region loop"
            );
            assert_state_eq(&format!("atomic_hdr ({tag})"), &sf, &r_atomic, 0x8d5);
            for (flbl, cf, rf, want_sdm_flags) in [
                (
                    "atomic_f0_cf0",
                    &c_atomic_f0_cf0,
                    &r_atomic_f0_cf0,
                    0x000u64,
                ),
                (
                    "atomic_f0_cf1",
                    &c_atomic_f0_cf1,
                    &r_atomic_f0_cf1,
                    0x001u64,
                ),
                // Iter 17 (`rdx: 17 -> 18 = 0x12`): even parity (PF=1), AF=0, CF=0 -> 0x004.
                // (Rosetta's SIGSEGV handler drops post-loop `inc` flags, so check exact SDM RFLAGS
                // plus GPR/XMM/mem/RIP against Rosetta, matching `atomic_fault1_*` above.)
                ("atomic_f17", &c_atomic_f17, &r_atomic_f17, 0x004u64),
            ] {
                let ff = fl.run(cf).unwrap_err();
                assert_eq!(ff.rip, rf.rip, "{flbl} rip ({tag})");
                let fs = ff.state.as_ref().unwrap();
                let rs = rf.state.as_ref().unwrap();
                assert_eq!(fs.gpr, rs.gpr, "{flbl} GPR ({tag})");
                assert_eq!(fs.xmm, rs.xmm, "{flbl} XMM ({tag})");
                assert_eq!(fs.mem, rs.mem, "{flbl} mem ({tag})");
                assert_eq!(
                    fs.rflags & 0x8d5,
                    want_sdm_flags,
                    "{flbl} SDM RFLAGS ({tag}): got={:#x} want={want_sdm_flags:#x}",
                    fs.rflags & 0x8d5
                );
            }
        }
    }

    // --- Part B: Release/debug microbenchmark before vs after (`in_region_loops: false` vs `true`) ---
    let iters: u32 = if cfg!(debug_assertions) {
        4_000
    } else {
        200_000
    };
    let fp64_iters: usize = if cfg!(debug_assertions) { 200 } else { 1_024 };
    let reps: usize = if cfg!(debug_assertions) { 1 } else { 5 };

    let b_basel = mk_basel(iters, MEM_BASE + 0x120);
    let b_newton = mk_newton(iters);
    let b_horner = mk_horner(iters, 0x002);
    // Keep `b_fp64` L1d-hot (1,024 bodies = 56 KiB) and repeat 200x inside `run_once`?
    // Even cleaner: run 1,024 bodies x 100 reps (all in L1d) so cache misses don't mask CPU time.
    let b_fp64 = mk_fp64(fp64_iters, None);
    let b_atomic = mk_atomic(iters as i32, 0x100, 0x002);

    let benches: &[(&str, usize, &Case)] = &[
        ("w_x87_basel", iters as usize, &b_basel),
        ("w_x87_newton", iters as usize, &b_newton),
        ("w_x87_horner", iters as usize, &b_horner),
        ("w_fp64_nbody", fp64_iters, &b_fp64),
        ("w_atomic_hdr", iters as usize, &b_atomic),
    ];

    let _g = lock();
    let time_case = |opts: Options, c: &Case, n: usize| -> (f64, u64, usize) {
        let mut fl = Armor::with_options(opts).unwrap();
        let mem = ensure(&mut fl.mem, c.mem_base, c.mem.len()).unwrap();
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let code = ensure(&mut fl.code, c.code_base, c.code.len().max(1)).unwrap();
        code.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let end = c.code_base + c.code.len() as u64;
        let fetch = slice_fetch(c.code_base, &c.code);
        let (jit_lo, jit_hi) = fl.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: fl.cache.glue().trap,
            index: fl.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*fl.cache,
        });
        let loop_pc = if c.code.starts_with(&[0xdb, 0xe3, 0xdd, 0x46, 0x10]) {
            c.code_base + 10
        } else {
            c.code_base
        };
        let loop_off = (loop_pc - c.code_base) as usize;
        let compiled = armor_core::translate(&c.code[loop_off..], loop_pc, &opts).unwrap();
        let words: Vec<u32> = compiled
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        let hot_body_insns = if opts.in_region_loops {
            words
                .iter()
                .enumerate()
                .find_map(|(i, &w)| {
                    if (w & 0x7f80_0000) == 0x3580_0000 {
                        let imm = (((w >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                        if imm < 0 {
                            let top = (i as isize + imm as isize) as usize;
                            return Some(i - top + 1);
                        }
                    }
                    None
                })
                .unwrap_or(words.len())
        } else {
            compiled
                .exits
                .iter()
                .find(|x| x.target == loop_pc)
                .map_or(words.len(), |x| (x.offset as usize / 4) + 1)
        };
        let t = fl.thread.as_mut().unwrap();
        let inner_reps = if n < 10_000 && !cfg!(debug_assertions) {
            50
        } else {
            1
        };
        let mut run_once = || -> std::time::Duration {
            fl.mem.as_mut().unwrap().bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
            let t0 = Instant::now();
            for _ in 0..inner_reps {
                let st = &mut t.state;
                st.gpr = c.gpr;
                st.rip = c.code_base;
                st.fuel = u64::MAX / 2;
                st.mxcsr = c.mxcsr;
                st.xmm = c.xmm;
                st.reset_x87();
                st.seg_base = [0, c.mem_base];
                load_flags(st, c.rflags);
                let stop = fl.cache.run(t, &fetch, Some(end));
                assert_eq!(stop, Stop::Done);
            }
            t0.elapsed()
        };
        let _ = run_once();
        let loops = fl.cache.stats.loops_compiled.load(Relaxed);
        let mut best_ns = f64::INFINITY;
        for _ in 0..reps {
            let ns = run_once().as_nanos() as f64 / (n * inner_reps) as f64;
            if ns < best_ns {
                best_ns = ns;
            }
        }
        (best_ns, loops, hot_body_insns)
    };

    eprintln!(
        "{:<14} | {:>5} | {:>10} | {:>10} | {:>7} | {:>10} | {:>10} | {:>7} | {:>5}",
        "tb_loop",
        "loops",
        "off(fp=0)",
        "on(fp=0)",
        "speedup",
        "off(fp=1)",
        "on(fp=1)",
        "speedup",
        "insns"
    );
    for &(name, n, c) in benches {
        let (off0, _, ins_off) = time_case(
            Options {
                policy: armor_core::policy::Policy::Proven,
                fuel_poll: false,
                in_region_loops: false,
                ..Options::default()
            },
            c,
            n,
        );
        let (on0, loops0, ins_on) = time_case(
            Options {
                policy: armor_core::policy::Policy::Proven,
                fuel_poll: false,
                in_region_loops: true,
                ..Options::default()
            },
            c,
            n,
        );
        let (off1, _, _) = time_case(
            Options {
                policy: armor_core::policy::Policy::Proven,
                fuel_poll: true,
                in_region_loops: false,
                ..Options::default()
            },
            c,
            n,
        );
        let (on1, loops1, _) = time_case(
            Options {
                policy: armor_core::policy::Policy::Proven,
                fuel_poll: true,
                in_region_loops: true,
                ..Options::default()
            },
            c,
            n,
        );
        assert!(
            loops0 > 0 && loops1 > 0,
            "{name}: loops_compiled must be > 0"
        );
        eprintln!(
            "{name:<14} | {:>5} | {:>7.2} ns | {:>7.2} ns | {:>6.2}x | {:>7.2} ns | {:>7.2} ns | {:>6.2}x | {ins_off}->{ins_on}",
            loops0,
            off0,
            on0,
            off0 / on0,
            off1,
            on1,
            off1 / on1
        );
    }
}

#[test]
fn bench_call_indirect_ic_polymorphic_and_monomorphic() {
    use core::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // Shared 8-target callee table (matching `w_virt.cpp` C0..C7 arithmetic) at offsets 0x80..0x180:
    // Each callee takes `rax` (acc) and `rdx` (arg), updates `rax`, and executes `ret`.
    let mut code = vec![0x90u8; 0x180];
    let callees: [&[u8]; 8] = [
        &[0x48, 0x01, 0xd0, 0xc3],                         // C0: add rax, rdx; ret
        &[0x48, 0x31, 0xd0, 0xc3],                         // C1: xor rax, rdx; ret
        &[0x48, 0x8d, 0x04, 0x40, 0x48, 0x01, 0xd0, 0xc3], // C2: lea rax, [rax+rax*2]; add rax, rdx; ret
        &[0x48, 0xd1, 0xe8, 0x48, 0x01, 0xd0, 0xc3],       // C3: shr rax, 1; add rax, rdx; ret
        &[0x48, 0x29, 0xd0, 0x48, 0x83, 0xc0, 0x07, 0xc3], // C4: sub rax, rdx; add rax, 7; ret
        &[0x48, 0x31, 0xd0, 0x48, 0x8d, 0x04, 0xc0, 0xc3], // C5: xor rax, rdx; lea rax, [rax+rax*8]; ret
        &[0x48, 0x01, 0xd0, 0x48, 0x83, 0xc0, 0x0b, 0xc3], // C6: add rax, rdx; add rax, 11; ret
        &[0x48, 0xc1, 0xe0, 0x02, 0x48, 0x31, 0xd0, 0xc3], // C7: shl rax, 2; xor rax, rdx; ret
    ];
    let mut callee_pcs = [0u64; 8];
    for (i, body) in callees.iter().enumerate() {
        let off = 0x80 + i * 0x20;
        code[off..off + body.len()].copy_from_slice(body);
        callee_pcs[i] = CODE_BASE + off as u64;
    }

    // 1. Monomorphic `call [rbx]` loop (`w_clock`-style IAT call) at 0x00:
    //    `call [rbx]; add rdx, 1; dec rcx; jnz 0x00; jmp 0x180`
    #[rustfmt::skip]
    let mono_loop: [u8; 16] = [
        0xff, 0x13,                   // call [rbx]
        0x48, 0x83, 0xc2, 0x01,       // add rdx, 1
        0x48, 0xff, 0xc9,             // dec rcx
        0x75, 0xf5,                   // jnz -11 -> 0x00
        0xe9, 0x70, 0x01, 0x00, 0x00, // jmp 0x180 (end)
    ];
    code[0x00..0x10].copy_from_slice(&mono_loop);

    // 2. Polymorphic 8-target `call [rsi]` loop (`w_virt`-style vtable array walk) at 0x20:
    //    `mov r8, [rsi + r9*8]; call [r8]; inc r9; and r9, 0xfff; add rdx, 1; dec rcx; jnz 0x20; jmp 0x180`
    #[rustfmt::skip]
    let poly_loop: [u8; 32] = [
        0x4e, 0x8b, 0x04, 0xce,                   // mov r8, [rsi + r9*8]   (obj ptr -> vtable ptr)
        0x41, 0xff, 0x10,                         // call [r8]              (indirect vtable call!)
        0x49, 0xff, 0xc1,                         // inc r9
        0x49, 0x81, 0xe1, 0xff, 0x0f, 0x00, 0x00, // and r9, 0xfff
        0x48, 0x83, 0xc2, 0x01,                   // add rdx, 1
        0x48, 0xff, 0xc9,                         // dec rcx
        0x75, 0xe6,                               // jnz -26 -> 0x20
        0xe9, 0x41, 0x01, 0x00, 0x00,             // jmp 0x180 (end)
        0x90,
    ];
    code[0x20..0x40].copy_from_slice(&poly_loop);

    let end = CODE_BASE + code.len() as u64;
    let m_objs = 4096usize;
    let mem_len = 0x10000usize; // vtables at 0x100..0x140, 4096 obj ptrs at 0x1000..0x9000

    let build_case = |entry_off: u64, n_calls: u64, shuffled: bool| -> Case {
        let mut c = case(&code);
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + (mem_len - 0x800) as u64;
        // Write 8 vtable slots at MEM_BASE + 0x100 + i*8
        for (i, &pc) in callee_pcs.iter().enumerate() {
            let off = 0x100 + i * 8;
            c.mem[off..off + 8].copy_from_slice(&pc.to_le_bytes());
        }
        // Populate 4096-entry object array at MEM_BASE + 0x1000
        let mut s = 13u64;
        for i in 0..m_objs {
            let idx = if shuffled {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s & 7) as usize
            } else {
                i & 7
            };
            let vt_ptr = MEM_BASE + 0x100 + (idx as u64) * 8;
            let off = 0x1000 + i * 8;
            c.mem[off..off + 8].copy_from_slice(&vt_ptr.to_le_bytes());
        }
        c.gpr[RAX] = 0x1234_5678;
        c.gpr[RBX] = MEM_BASE + 0x100; // mono fn ptr -> C0
        c.gpr[6] = MEM_BASE + 0x1000; // rsi = obj array
        c.gpr[RCX] = n_calls;
        c.gpr[2] = 1; // rdx
        c.gpr[9] = 0; // r9 = index
        // Start execution at `CODE_BASE + entry_off` by placing a jump or slicing:
        let _ = entry_off;
        c
    };

    // Correctness vs Rosetta for mono, round-robin poly, and shuffled poly (small N).
    let run_entry = |c: &Case, entry_off: u64, opts: Options| -> (u64, u64, u64) {
        let mut fl = Armor::with_options(opts).unwrap();
        let mem = ensure(&mut fl.mem, c.mem_base, c.mem.len()).unwrap();
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let code_m = ensure(&mut fl.code, c.code_base, c.code.len().max(1)).unwrap();
        code_m.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let fetch = slice_fetch(c.code_base, &c.code);
        let (jit_lo, jit_hi) = fl.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: fl.cache.glue().trap,
            index: fl.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*fl.cache,
        });
        let t = fl.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = c.gpr;
        st.rip = c.code_base + entry_off;
        st.fuel = u64::MAX / 2;
        st.mxcsr = c.mxcsr;
        st.xmm = c.xmm;
        st.reset_x87();
        load_flags(st, c.rflags);
        assert_eq!(fl.cache.run(t, &fetch, Some(end)), Stop::Done);
        (
            t.state.gpr[RAX],
            t.state.gpr[RCX],
            fl.cache.stats.ic_patched.load(Relaxed),
        )
    };

    // Verify mono + poly against Rosetta!
    let c_mono_chk = build_case(0x00, 256, false);
    let r_mono = ros.run(&c_mono_chk).unwrap();
    let mut c_poly_rr_chk = build_case(0x20, 256, false);
    c_poly_rr_chk.code[0x00..0x02].copy_from_slice(&[0xeb, 0x1e]); // jmp +0x1e -> 0x20
    let r_poly_rr = ros.run(&c_poly_rr_chk).unwrap();
    let mut c_poly_shuf_chk = build_case(0x20, 256, true);
    c_poly_shuf_chk.code[0x00..0x02].copy_from_slice(&[0xeb, 0x1e]);
    let r_poly_shuf = ros.run(&c_poly_shuf_chk).unwrap();

    let _g = lock();
    for indirect_ic in [false, true] {
        for fuel_poll in [false, true] {
            let opts = Options {
                fuel_poll,
                indirect_ic,
                ..Options::default()
            };
            let (rax, rcx, ic) = run_entry(&c_mono_chk, 0x00, opts);
            assert_eq!(
                (rax, rcx),
                (r_mono.gpr[RAX], 0),
                "mono ic={indirect_ic} fp={fuel_poll}"
            );
            if indirect_ic {
                assert!(ic > 0, "mono call [rbx] must auto-patch IC");
            }
            let (rax, rcx, _) = run_entry(&c_poly_rr_chk, 0x20, opts);
            assert_eq!(
                (rax, rcx),
                (r_poly_rr.gpr[RAX], 0),
                "poly_rr ic={indirect_ic} fp={fuel_poll}"
            );
            let (rax, rcx, _) = run_entry(&c_poly_shuf_chk, 0x20, opts);
            assert_eq!(
                (rax, rcx),
                (r_poly_shuf.gpr[RAX], 0),
                "poly_shuf ic={indirect_ic} fp={fuel_poll}"
            );
        }
    }

    // Release/debug timing benchmark: `indirect_ic: false` vs `true`!
    let n_calls: u64 = if cfg!(debug_assertions) {
        10_000
    } else {
        500_000
    };
    let reps: usize = if cfg!(debug_assertions) { 1 } else { 5 };
    let b_mono = build_case(0x00, n_calls, false);
    let b_poly_rr = build_case(0x20, n_calls, false);
    let b_poly_shuf = build_case(0x20, n_calls, true);

    let time_ic = |c: &Case, entry_off: u64, opts: Options| -> (f64, u64) {
        let mut fl = Armor::with_options(opts).unwrap();
        let mem = ensure(&mut fl.mem, c.mem_base, c.mem.len()).unwrap();
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let code_m = ensure(&mut fl.code, c.code_base, c.code.len().max(1)).unwrap();
        code_m.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let fetch = slice_fetch(c.code_base, &c.code);
        let (jit_lo, jit_hi) = fl.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: fl.cache.glue().trap,
            index: fl.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*fl.cache,
        });
        let t = fl.thread.as_mut().unwrap();
        let mut run_once = || -> std::time::Duration {
            let st = &mut t.state;
            st.gpr = c.gpr;
            st.rip = c.code_base + entry_off;
            st.fuel = u64::MAX / 2;
            st.mxcsr = c.mxcsr;
            st.xmm = c.xmm;
            st.reset_x87();
            load_flags(st, c.rflags);
            let t0 = Instant::now();
            let stop = fl.cache.run(t, &fetch, Some(end));
            let dt = t0.elapsed();
            assert_eq!(stop, Stop::Done);
            dt
        };
        let _ = run_once();
        let patched = fl.cache.stats.ic_patched.load(Relaxed);
        let mut best_ns = f64::INFINITY;
        for _ in 0..reps {
            let ns = run_once().as_nanos() as f64 / n_calls as f64;
            if ns < best_ns {
                best_ns = ns;
            }
        }
        (best_ns, patched)
    };

    eprintln!(
        "{:<16} | {:>10} | {:>10} | {:>7} | {:>10} | {:>10} | {:>7}",
        "call_ic_bench", "off(fp=0)", "on(fp=0)", "speedup", "off(fp=1)", "on(fp=1)", "speedup"
    );
    for &(name, entry_off, c) in &[
        ("call_mono_iat", 0x00u64, &b_mono),
        ("call_poly_rr8", 0x20u64, &b_poly_rr),
        ("call_poly_rand8", 0x20u64, &b_poly_shuf),
    ] {
        let (off0, _) = time_ic(
            c,
            entry_off,
            Options {
                fuel_poll: false,
                indirect_ic: false,
                ..Options::default()
            },
        );
        let (on0, ic0) = time_ic(
            c,
            entry_off,
            Options {
                fuel_poll: false,
                indirect_ic: true,
                ..Options::default()
            },
        );
        let (off1, _) = time_ic(
            c,
            entry_off,
            Options {
                fuel_poll: true,
                indirect_ic: false,
                ..Options::default()
            },
        );
        let (on1, _) = time_ic(
            c,
            entry_off,
            Options {
                fuel_poll: true,
                indirect_ic: true,
                ..Options::default()
            },
        );
        assert!(ic0 > 0, "{name}: must patch IC site");
        eprintln!(
            "{name:<16} | {:>7.2} ns | {:>7.2} ns | {:>6.2}x | {:>7.2} ns | {:>7.2} ns | {:>6.2}x",
            off0,
            on0,
            off0 / on0,
            off1,
            on1,
            off1 / on1
        );
    }
}

#[test]
fn bench_inline_l1_indirect_dispatch() {
    use core::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // ---- 1. `interp`-style 256-entry bytecode switch table (`jmp [r10 + rdx*8]`) ----
    // Layout:
    //   0x0000: dispatch loop
    //   0x0040: done (end of code via `jmp end`)
    //   0x0100 + op * 0x10 (op = 0..256): 256 distinct handler RIPs -> `jmp 0x0000`
    //   0x1100: end
    const INTERP_HANDLERS: usize = 256;
    const INTERP_END_OFF: usize = 0x100 + INTERP_HANDLERS * 0x10;
    let mut interp_code = vec![0x90u8; INTERP_END_OFF];
    // 0x00:
    //   48 85 c9                test rcx, rcx
    //   74 17                   jz +23 -> 0x1c (jmp end)
    //   48 ff c9                dec rcx
    //   43 0f b6 14 08          movzx edx, byte ptr [r8 + r9]
    //   49 ff c1                inc r9
    //   49 81 e1 ff 0f 00 00    and r9, 0xfff
    //   41 ff 24 d2             jmp qword ptr [r10 + rdx*8]
    // 0x1c:
    //   e9 <rel32 to INTERP_END_OFF>
    #[rustfmt::skip]
    let dispatch: [u8; 28] = [
        0x48, 0x85, 0xc9,                         // 0x00: test rcx, rcx
        0x74, 0x17,                               // 0x03: jz 0x1c
        0x48, 0xff, 0xc9,                         // 0x05: dec rcx
        0x43, 0x0f, 0xb6, 0x14, 0x08,             // 0x08: movzx edx, byte [r8 + r9]
        0x49, 0xff, 0xc1,                         // 0x0d: inc r9
        0x49, 0x81, 0xe1, 0xff, 0x0f, 0x00, 0x00, // 0x10: and r9, 0xfff
        0x41, 0xff, 0x24, 0xd2,                   // 0x17: jmp [r10 + rdx*8]
        0x90,                                     // 0x1b: pad
    ];
    interp_code[0x00..0x1c].copy_from_slice(&dispatch);
    let end_rel = (INTERP_END_OFF as i32) - (0x1c + 5);
    interp_code[0x1c] = 0xe9;
    interp_code[0x1d..0x21].copy_from_slice(&end_rel.to_le_bytes());

    let mut handler_pcs = [0u64; INTERP_HANDLERS];
    for (op, pc_slot) in handler_pcs.iter_mut().enumerate() {
        let off = 0x100 + op * 0x10;
        *pc_slot = CODE_BASE + off as u64;
        let k = ((op as u8).wrapping_mul(37).wrapping_add(13)) | 1;
        // 4 distinct 3-byte arithmetic flavors + 3-byte xor/add + 5-byte `jmp 0x00`:
        let body: [u8; 6] = match op & 3 {
            0 => [0x48, 0x83, 0xc0, k, 0x48, 0x31], // patched below
            1 => [0x48, 0x83, 0xe8, k, 0x48, 0x01],
            2 => [0x48, 0x83, 0xf0, k, 0x48, 0x01],
            _ => [0x48, 0xc1, 0xc0, (op as u8 & 7) + 1, 0x48, 0x31],
        };
        // Full 7-byte body: 4-byte imm op on rax + 3-byte `xor/add rax, rbx` + 5-byte `jmp 0x00`.
        interp_code[off..off + 6].copy_from_slice(&body);
        interp_code[off + 6] = 0xd8; // modrm: rax, rbx
        let back_rel = -(off as i32 + 7 + 5);
        interp_code[off + 7] = 0xe9;
        interp_code[off + 8..off + 12].copy_from_slice(&back_rel.to_le_bytes());
    }

    let build_interp = |steps: u64, pattern: bool| -> Case {
        let mut c = case(&interp_code);
        let mem_len = 0x4000usize;
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + (mem_len - 0x400) as u64;
        // Jump table at MEM_BASE + 0x0000 (256 * 8 = 0x800 bytes)
        for (i, &pc) in handler_pcs.iter().enumerate() {
            c.mem[i * 8..i * 8 + 8].copy_from_slice(&pc.to_le_bytes());
        }
        // Bytecode stream at MEM_BASE + 0x1000 (4096 bytes)
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..4096usize {
            let op = if pattern {
                // Repeating 16-op bytecode loop hitting 16 distinct handlers in order.
                ((i & 15) * 17) as u8
            } else {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s & 0xff) as u8
            };
            c.mem[0x1000 + i] = op;
        }
        c.gpr[RAX] = 0x1234_5678_9abc_def0;
        c.gpr[RBX] = 0x0102_0304_0506_0708;
        c.gpr[RCX] = steps;
        c.gpr[8] = MEM_BASE + 0x1000; // r8 = bytecode
        c.gpr[9] = 0; // r9 = index
        c.gpr[10] = MEM_BASE; // r10 = jump table
        c
    };

    // ---- 2. `virt`-style 16-way polymorphic `call [r8]` + monomorphic `call [rbx]` ----
    let mut virt_code = vec![0x90u8; 0x300];
    let v_callees: [&[u8]; 16] = [
        &[0x48, 0x01, 0xd0, 0xc3],                         // C0: add rax, rdx; ret
        &[0x48, 0x31, 0xd0, 0xc3],                         // C1: xor rax, rdx; ret
        &[0x48, 0x8d, 0x04, 0x40, 0x48, 0x01, 0xd0, 0xc3], // C2: lea rax, [rax+rax*2]; add rax, rdx; ret
        &[0x48, 0xd1, 0xe8, 0x48, 0x01, 0xd0, 0xc3],       // C3: shr rax, 1; add rax, rdx; ret
        &[0x48, 0x29, 0xd0, 0x48, 0x83, 0xc0, 0x07, 0xc3], // C4: sub rax, rdx; add rax, 7; ret
        &[0x48, 0x31, 0xd0, 0x48, 0x8d, 0x04, 0xc0, 0xc3], // C5: xor rax, rdx; lea rax, [rax+rax*8]; ret
        &[0x48, 0x01, 0xd0, 0x48, 0x83, 0xc0, 0x0b, 0xc3], // C6: add rax, rdx; add rax, 11; ret
        &[0x48, 0xc1, 0xe0, 0x02, 0x48, 0x31, 0xd0, 0xc3], // C7: shl rax, 2; xor rax, rdx; ret
        &[0x48, 0x83, 0xc0, 0x13, 0x48, 0x31, 0xd0, 0xc3], // C8: add rax, 19; xor rax, rdx; ret
        &[0x48, 0x83, 0xe8, 0x17, 0x48, 0x01, 0xd0, 0xc3], // C9: sub rax, 23; add rax, rdx; ret
        &[0x48, 0xc1, 0xe8, 0x03, 0x48, 0x01, 0xd0, 0xc3], // C10: shr rax, 3; add rax, rdx; ret
        &[0x48, 0x8d, 0x04, 0x80, 0x48, 0x31, 0xd0, 0xc3], // C11: lea rax, [rax+rax*4]; xor rax, rdx; ret
        &[0x48, 0x01, 0xd0, 0x48, 0x83, 0xf0, 0x29, 0xc3], // C12: add rax, rdx; xor rax, 41; ret
        &[0x48, 0x29, 0xd0, 0x48, 0xd1, 0xe0, 0xc3],       // C13: sub rax, rdx; shl rax, 1; ret
        &[0x48, 0x31, 0xd0, 0x48, 0x83, 0xc0, 0x3b, 0xc3], // C14: xor rax, rdx; add rax, 59; ret
        &[0x48, 0x01, 0xd0, 0x48, 0xc1, 0xc8, 0x05, 0xc3], // C15: add rax, rdx; ror rax, 5; ret
    ];
    let mut v_pcs = [0u64; 16];
    for (i, body) in v_callees.iter().enumerate() {
        let off = 0x100 + i * 0x20;
        virt_code[off..off + body.len()].copy_from_slice(body);
        v_pcs[i] = CODE_BASE + off as u64;
    }
    // 0x00: monomorphic `call [rbx]` loop
    #[rustfmt::skip]
    let v_mono: [u8; 16] = [
        0xff, 0x13,                   // call [rbx]
        0x48, 0x83, 0xc2, 0x01,       // add rdx, 1
        0x48, 0xff, 0xc9,             // dec rcx
        0x75, 0xf5,                   // jnz 0x00
        0xe9, 0xf0, 0x02, 0x00, 0x00, // jmp 0x300 (end)
    ];
    virt_code[0x00..0x10].copy_from_slice(&v_mono);
    // 0x20: 16-way polymorphic `call [r8]` loop
    #[rustfmt::skip]
    let v_poly: [u8; 32] = [
        0x4e, 0x8b, 0x04, 0xce,                   // mov r8, [rsi + r9*8]
        0x41, 0xff, 0x10,                         // call [r8]
        0x49, 0xff, 0xc1,                         // inc r9
        0x49, 0x81, 0xe1, 0xff, 0x0f, 0x00, 0x00, // and r9, 0xfff
        0x48, 0x83, 0xc2, 0x01,                   // add rdx, 1
        0x48, 0xff, 0xc9,                         // dec rcx
        0x75, 0xe6,                               // jnz 0x20
        0xe9, 0xc1, 0x02, 0x00, 0x00,             // jmp 0x300 (end)
        0x90,
    ];
    virt_code[0x20..0x40].copy_from_slice(&v_poly);

    let build_virt = |n_calls: u64, shuffled: bool| -> Case {
        let mut c = case(&virt_code);
        let mem_len = 0x10000usize;
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + (mem_len - 0x800) as u64;
        for (i, &pc) in v_pcs.iter().enumerate() {
            let off = 0x100 + i * 8;
            c.mem[off..off + 8].copy_from_slice(&pc.to_le_bytes());
        }
        let mut s = 13u64;
        for i in 0..4096usize {
            let idx = if shuffled {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s & 15) as usize
            } else {
                i & 15
            };
            let vt_ptr = MEM_BASE + 0x100 + (idx as u64) * 8;
            let off = 0x1000 + i * 8;
            c.mem[off..off + 8].copy_from_slice(&vt_ptr.to_le_bytes());
        }
        c.gpr[RAX] = 0x1234_5678;
        c.gpr[RBX] = MEM_BASE + 0x100;
        c.gpr[6] = MEM_BASE + 0x1000;
        c.gpr[RCX] = n_calls;
        c.gpr[2] = 1;
        c.gpr[9] = 0;
        c
    };

    // ---- 3. Rosetta correctness check across all 4 (indirect_ic, inline_l1_indirect) modes ----
    let c_ir_chk = build_interp(1024, false);
    let r_ir = ros.run(&c_ir_chk).unwrap();
    let c_ip_chk = build_interp(1024, true);
    let r_ip = ros.run(&c_ip_chk).unwrap();
    let c_vm_chk = build_virt(512, false);
    let r_vm = ros.run(&c_vm_chk).unwrap();
    let mut c_vrr_chk = build_virt(512, false);
    c_vrr_chk.code[0x00..0x02].copy_from_slice(&[0xeb, 0x1e]);
    let r_vrr = ros.run(&c_vrr_chk).unwrap();
    let mut c_vsh_chk = build_virt(512, true);
    c_vsh_chk.code[0x00..0x02].copy_from_slice(&[0xeb, 0x1e]);
    let r_vsh = ros.run(&c_vsh_chk).unwrap();

    // Also check NZCV preservation across indirect `jmp rax` + `call [rbx]` with inline L1!
    // 0x00: mov rbx, [rsi]; cmp eax, ecx; jmp rdx (flags must survive into target!)
    // 0x10: adc r8, 0; sbb r9, 0; cmove r10, r11; jmp end
    #[rustfmt::skip]
    let mut flag_code = vec![0x90u8; 0x30];
    flag_code[0x00..0x04].copy_from_slice(&[0x39, 0xc8, 0xff, 0xe2]); // cmp eax, ecx; jmp rdx
    flag_code[0x10..0x1c].copy_from_slice(&[
        0x49, 0x83, 0xd0, 0x00, // adc r8, 0  (reads CF)
        0x49, 0x0f, 0x44, 0xd3, // cmove rdx, r11 (reads ZF)
        0x49, 0x0f, 0x4c, 0xcb, // cmovl rcx, r11 (reads SF^OF)
    ]);
    let mut c_flags = case(&flag_code);
    c_flags.gpr[RAX] = 5;
    c_flags.gpr[RCX] = 10; // 5 - 10 -> CF=1, SF=1, ZF=0, OF=0
    c_flags.gpr[2] = CODE_BASE + 0x10;
    c_flags.gpr[11] = 0xfeed_face;
    let r_flags = ros.run(&c_flags).unwrap();

    let run_case = |c: &Case, entry_off: u64, opts: Options, fuel: u64| -> (Stop, u64, u64, u64) {
        let mut fl = Armor::with_options(opts).unwrap();
        let mem = ensure(&mut fl.mem, c.mem_base, c.mem.len()).unwrap();
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let code_m = ensure(&mut fl.code, c.code_base, c.code.len().max(1)).unwrap();
        code_m.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let fetch = slice_fetch(c.code_base, &c.code);
        let (jit_lo, jit_hi) = fl.cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: fl.cache.glue().trap,
            index: fl.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*fl.cache,
        });
        let end = c.code_base + c.code.len() as u64;
        let t = fl.thread.as_mut().unwrap();
        let st = &mut t.state;
        st.gpr = c.gpr;
        st.rip = c.code_base + entry_off;
        st.fuel = fuel;
        st.mxcsr = c.mxcsr;
        st.xmm = c.xmm;
        st.reset_x87();
        load_flags(st, c.rflags);
        let stop = fl.cache.run(t, &fetch, Some(end));
        (
            stop,
            t.state.gpr[RAX],
            t.state.gpr[8],
            fl.cache.stats.ic_patched.load(Relaxed),
        )
    };

    let combos = [
        ("base", false, false),
        ("ic_only", true, false),
        ("ic+l1", true, true),
        ("l1_only", false, true),
    ];

    let _g = lock();
    for &(label, indirect_ic, inline_l1_indirect) in &combos {
        for fuel_poll in [false, true] {
            let opts = Options {
                fuel_poll,
                indirect_ic,
                inline_l1_indirect,
                ..Options::default()
            };
            let (st, rax, _, ic) = run_case(&c_ir_chk, 0x00, opts, u64::MAX / 2);
            assert_eq!(st, Stop::Done, "interp_rand {label} fp={fuel_poll}");
            assert_eq!(rax, r_ir.gpr[RAX], "interp_rand {label} fp={fuel_poll}");
            if indirect_ic {
                assert!(ic > 0, "interp_rand {label} fp={fuel_poll}: must patch IC");
            }
            let (st, rax, _, _) = run_case(&c_ip_chk, 0x00, opts, u64::MAX / 2);
            assert_eq!(st, Stop::Done, "interp_pat {label} fp={fuel_poll}");
            assert_eq!(rax, r_ip.gpr[RAX], "interp_pat {label} fp={fuel_poll}");

            let (st, rax, _, ic) = run_case(&c_vm_chk, 0x00, opts, u64::MAX / 2);
            assert_eq!(st, Stop::Done, "virt_mono {label} fp={fuel_poll}");
            assert_eq!(rax, r_vm.gpr[RAX], "virt_mono {label} fp={fuel_poll}");
            if indirect_ic {
                assert!(ic > 0, "virt_mono {label} fp={fuel_poll}: must patch IC");
            }
            let (st, rax, _, _) = run_case(&c_vrr_chk, 0x20, opts, u64::MAX / 2);
            assert_eq!(st, Stop::Done, "virt_rr16 {label} fp={fuel_poll}");
            assert_eq!(rax, r_vrr.gpr[RAX], "virt_rr16 {label} fp={fuel_poll}");
            let (st, rax, _, _) = run_case(&c_vsh_chk, 0x20, opts, u64::MAX / 2);
            assert_eq!(st, Stop::Done, "virt_rand16 {label} fp={fuel_poll}");
            assert_eq!(rax, r_vsh.gpr[RAX], "virt_rand16 {label} fp={fuel_poll}");

            // Flags live across indirect jump!
            let (st, _, r8, _) = run_case(&c_flags, 0x00, opts, u64::MAX / 2);
            assert_eq!(st, Stop::Done, "flags {label} fp={fuel_poll}");
            assert_eq!(r8, r_flags.gpr[8], "flags CF {label} fp={fuel_poll}");
        }
        // Fuel timeout on 2-target polymorphic indirect loop (`0x00: xchg rax, rbx; jmp rax`
        // alternating between `0x10: jmp 0x00` and `0x20: jmp 0x00`) with `fuel_poll: true`:
        // misses the 1-slot IC on every other trip, hits inline L1 probe, and must terminate
        // with `Reason::Timeout` when fuel runs out.
        let mut alt_jmp = vec![0x90u8; 0x30];
        alt_jmp[0x00..0x04].copy_from_slice(&[0x48, 0x93, 0xff, 0xe0]); // xchg rax, rbx; jmp rax
        alt_jmp[0x10..0x12].copy_from_slice(&[0xeb, 0xee]); // jmp 0x00 (-18)
        alt_jmp[0x20..0x22].copy_from_slice(&[0xeb, 0xde]); // jmp 0x00 (-34)
        let mut c_loop = case(&alt_jmp);
        c_loop.gpr[RAX] = CODE_BASE + 0x10;
        c_loop.gpr[RBX] = CODE_BASE + 0x20;
        let (st, _, _, _) = run_case(
            &c_loop,
            0x00,
            Options {
                fuel_poll: true,
                indirect_ic,
                inline_l1_indirect,
                ..Options::default()
            },
            200,
        );
        assert!(
            matches!(
                st,
                Stop::Fault {
                    reason: armor_core::state::Reason::Timeout,
                    ..
                }
            ),
            "fuel timeout failed for {label}: {st:?}"
        );
    }

    // ---- 4. Timing matrix on real ARM64 hardware ----
    let n_iters: u64 = if cfg!(debug_assertions) {
        10_000
    } else {
        500_000
    };
    let reps: usize = if cfg!(debug_assertions) { 1 } else { 5 };

    let b_ir = build_interp(n_iters, false);
    let b_ip = build_interp(n_iters, true);
    let b_vm = build_virt(n_iters, false);
    let b_vrr = build_virt(n_iters, false);
    let b_vsh = build_virt(n_iters, true);

    let time_one = |c: &Case, entry_off: u64, opts: Options| -> f64 {
        let cfg = Config {
            opts,
            check_fuel: opts.fuel_poll,
            ..oracle_config()
        };
        let host = if opts.features.afp {
            MacHost::new()
        } else {
            MacHost::with_afp(false)
        };
        let cache = Box::new(Cache::new(host, cfg).unwrap());
        let mut t = cache.attach().unwrap();
        let mem = Mapping::new(c.mem_base, c.mem.len()).unwrap();
        let mut mem = mem;
        mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
        let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
        let mut code_m = Mapping::new(c.code_base, c.code.len().max(1)).unwrap();
        code_m.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
        let fetch = slice_fetch(c.code_base, &c.code);
        let (jit_lo, jit_hi) = cache.code_range();
        let _armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: cache.glue().trap,
            index: cache.index(),
            mem_lo,
            mem_hi,
            smc: &*cache,
        });
        let end = c.code_base + c.code.len() as u64;
        let mut run_once = || -> std::time::Duration {
            let st = &mut t.state;
            st.gpr = c.gpr;
            st.rip = c.code_base + entry_off;
            st.fuel = u64::MAX / 2;
            st.mxcsr = c.mxcsr;
            st.xmm = c.xmm;
            st.reset_x87();
            load_flags(st, c.rflags);
            let t0 = Instant::now();
            let stop = cache.run(&mut t, &fetch, Some(end));
            let dt = t0.elapsed();
            assert_eq!(stop, Stop::Done);
            dt
        };
        let _ = run_once(); // warm up code cache, L1, and IC
        let mut best_ns = f64::INFINITY;
        for _ in 0..reps {
            let ns = run_once().as_nanos() as f64 / n_iters as f64;
            if ns < best_ns {
                best_ns = ns;
            }
        }
        drop(_armed);
        cache.detach(t);
        best_ns
    };

    for fuel_poll in [false, true] {
        eprintln!("\n=== Inline L1 Indirect Dispatch Matrix (fuel_poll={fuel_poll}) ===");
        eprintln!(
            "{:<16} | {:>10} | {:>10} | {:>10} | {:>10}",
            "workload", "base", "ic_only", "ic+l1", "l1_only"
        );
        for &(name, entry_off, c) in &[
            ("interp_256_rand", 0x00u64, &b_ir),
            ("interp_256_pat", 0x00u64, &b_ip),
            ("virt_16_rr", 0x20u64, &b_vrr),
            ("virt_16_rand", 0x20u64, &b_vsh),
            ("call_mono_iat", 0x00u64, &b_vm),
        ] {
            let mut res = [0.0f64; 4];
            for (k, &(_, indirect_ic, inline_l1_indirect)) in combos.iter().enumerate() {
                res[k] = time_one(
                    c,
                    entry_off,
                    Options {
                        fuel_poll,
                        indirect_ic,
                        inline_l1_indirect,
                        ..Options::default()
                    },
                );
            }
            eprintln!(
                "{name:<16} | {:>7.2} ns | {:>7.2} ns | {:>7.2} ns | {:>7.2} ns",
                res[0], res[1], res[2], res[3]
            );
        }
    }
}

#[test]
fn x87_fnstenv_fldenv_fnsave_frstor_matches_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let (_g, mut f) = armor();

    // 1. 28-byte FNSTENV + FLDENV + 108-byte FNSAVE + FRSTOR round-trip (x86-64).
    //    Verifies FCW masking after FNSTENV, FNINIT reset after FNSAVE, and ST(0..2)
    //    + FCW/FSW/FTW restoration against Rosetta 2!
    #[rustfmt::skip]
    let code = [
        0xd9, 0x2e,             // fldcw [rsi]         (0x0240)
        0xd9, 0xe8,             // fld1
        0xd9, 0xeb,             // fldpi
        0xdd, 0x46, 0x10,       // fld qword [rsi+16]  (-42.625)
        0xd9, 0x37,             // fnstenv [rdi]       (28B; masks FCW |= 0x3f -> 0x027f)
        0xd9, 0x7e, 0x04,       // fnstcw [rsi+4]      (post-fnstenv FCW = 0x027f)
        0xd9, 0x27,             // fldenv [rdi]        (restores FCW = 0x0240)
        0xdd, 0x77, 0x40,       // fnsave [rdi+0x40]   (108B; resets FPU to FNINIT!)
        0xd9, 0x7e, 0x08,       // fnstcw [rsi+8]      (post-fnsave FCW = 0x037f)
        0xdf, 0xe0,             // fnstsw ax           (post-fnsave FSW = 0x0000)
        0xd9, 0xee,             // fldz                (dirty stack)
        0xdd, 0x67, 0x40,       // frstor [rdi+0x40]   (restores FCW=0x0240, FSW, FTW, ST0..2)
        0xd9, 0x7e, 0x0c,       // fnstcw [rsi+12]     (0x0240)
        0xdd, 0x1b,             // fstp qword [rbx]    (-42.625)
        0xdd, 0x5b, 0x08,       // fstp qword [rbx+8]  (pi)
        0xdd, 0x5b, 0x10,       // fstp qword [rbx+16] (1.0)
    ];
    let mut c = case(&code);
    c.mem[0x000..0x002].copy_from_slice(&0x0240u16.to_le_bytes());
    c.mem[0x010..0x018].copy_from_slice(&(-42.625f64).to_bits().to_le_bytes());
    c.gpr[6] = MEM_BASE; // rsi
    c.gpr[7] = MEM_BASE + 0x100; // rdi
    c.gpr[RBX] = MEM_BASE + 0x300; // rbx
    let r = ros.run(&c).unwrap();
    let fl = f.run(&c).unwrap();
    assert_eq!(fl.gpr[RAX] & 0xffff, r.gpr[RAX] & 0xffff, "post-fnsave FSW");
    // Intel SDM Vol. 2A FNSTENV masks FCW[5:0] = 0x3f after storing (Rosetta 2 omits this mask).
    assert_eq!(
        fl.mem[0x004..0x006],
        0x027fu16.to_le_bytes(),
        "SDM post-fnstenv FCW mask"
    );
    assert_eq!(fl.mem[0x008..0x00a], r.mem[0x008..0x00a], "post-fnsave FCW");
    assert_eq!(fl.mem[0x00c..0x00e], r.mem[0x00c..0x00e], "post-frstor FCW");
    for off in [0x100usize, 0x104, 0x108, 0x140, 0x144, 0x148] {
        assert_eq!(
            fl.mem[off..off + 2],
            r.mem[off..off + 2],
            "env word at {off:#x}"
        );
    }
    for k in 0..3usize {
        let off = 0x300 + 8 * k;
        let g = f64::from_bits(u64::from_le_bytes(fl.mem[off..off + 8].try_into().unwrap()));
        let w = f64::from_bits(u64::from_le_bytes(r.mem[off..off + 8].try_into().unwrap()));
        assert!(ulp_diff_f64(g, w) <= 1, "ST({k}): armor={g} vs rosetta={w}");
    }
}

#[test]
fn no_afp_and_vec_microbenchmarks() {
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // Exact hot loop bytes extracted from `tb.exe`:
    #[rustfmt::skip]
    let vec_xform: [u8; 176] = [
        0x46, 0x0f, 0x28, 0x04, 0x01, 0x0f, 0x28, 0x34, 0x11, 0x0f, 0x28, 0x7c, 0x24, 0x20, 0x0f,
        0x59, 0xfe, 0x41, 0x0f, 0x28, 0xe8, 0x0f, 0x59, 0x6c, 0x24, 0x10, 0x0f, 0x58, 0xef, 0x46,
        0x0f, 0x28, 0x0c, 0x11, 0x41, 0x0f, 0x28, 0xf9, 0x41, 0x0f, 0x59, 0xfd, 0x0f, 0x58, 0xfd,
        0x0f, 0x58, 0xf8, 0x0f, 0x29, 0x3c, 0x19, 0x41, 0x0f, 0x28, 0xea, 0x0f, 0x59, 0xee, 0x41,
        0x0f, 0x28, 0xf8, 0x0f, 0x59, 0x7c, 0x24, 0x50, 0x0f, 0x58, 0xfd, 0x41, 0x0f, 0x28, 0xe9,
        0x41, 0x0f, 0x59, 0xee, 0x0f, 0x58, 0xef, 0x0f, 0x58, 0xe9, 0x42, 0x0f, 0x29, 0x2c, 0x31,
        0x41, 0x0f, 0x28, 0xeb, 0x0f, 0x59, 0xee, 0x41, 0x0f, 0x28, 0xf8, 0x0f, 0x59, 0x7c, 0x24,
        0x40, 0x0f, 0x58, 0xfd, 0x41, 0x0f, 0x28, 0xe9, 0x41, 0x0f, 0x59, 0xef, 0x0f, 0x58, 0xef,
        0x0f, 0x58, 0xeb, 0x42, 0x0f, 0x29, 0x2c, 0x39, 0x41, 0x0f, 0x59, 0xf4, 0x44, 0x0f, 0x59,
        0x44, 0x24, 0x30, 0x44, 0x0f, 0x58, 0xc6, 0x44, 0x0f, 0x59, 0xcc, 0x45, 0x0f, 0x58, 0xc8,
        0x44, 0x0f, 0x58, 0xca, 0x46, 0x0f, 0x29, 0x0c, 0x21, 0x48, 0x83, 0xc1, 0x10, 0x48, 0x81,
        0xf9, 0x00, 0x40, 0x00, 0x00, 0x0f, 0x85, 0x50, 0xff, 0xff, 0xff,
    ];
    #[rustfmt::skip]
    let vec_clamp: [u8; 148] = [
        0x42, 0x0f, 0x28, 0x0c, 0x21, 0x0f, 0x58, 0xcd, 0x0f, 0x28, 0xc6, 0x0f, 0x5e, 0xc1, 0x0f,
        0x28, 0x0c, 0x19, 0x0f, 0x59, 0xc8, 0x0f, 0x28, 0xd7, 0x0f, 0xc2, 0xd1, 0x05, 0x0f, 0x28,
        0xd9, 0x0f, 0xc2, 0xde, 0x05, 0x0f, 0x28, 0xe1, 0x0f, 0xc2, 0xe6, 0x01, 0x0f, 0x56, 0xe2,
        0x0f, 0x56, 0xda, 0x0f, 0x28, 0xd7, 0x0f, 0x54, 0xd4, 0x0f, 0x55, 0xe6, 0x0f, 0x56, 0xe2,
        0x0f, 0x54, 0xe3, 0x0f, 0x55, 0xd9, 0x0f, 0x56, 0xdc, 0x0f, 0x29, 0x1c, 0x19, 0x42, 0x0f,
        0x59, 0x04, 0x31, 0x0f, 0x28, 0xcf, 0x0f, 0xc2, 0xc8, 0x05, 0x0f, 0x28, 0xd0, 0x0f, 0xc2,
        0xd6, 0x05, 0x0f, 0x28, 0xd8, 0x0f, 0xc2, 0xde, 0x01, 0x0f, 0x56, 0xd9, 0x0f, 0x56, 0xd1,
        0x0f, 0x28, 0xcf, 0x0f, 0x54, 0xcb, 0x0f, 0x55, 0xde, 0x0f, 0x56, 0xd9, 0x0f, 0x54, 0xda,
        0x0f, 0x55, 0xd0, 0x0f, 0x56, 0xd3, 0x42, 0x0f, 0x29, 0x14, 0x31, 0x48, 0x83, 0xc1, 0x10,
        0x48, 0x81, 0xf9, 0x00, 0x40, 0x00, 0x00, 0x0f, 0x85, 0x6c, 0xff, 0xff, 0xff,
    ];
    #[rustfmt::skip]
    let vec_minmax: [u8; 40] = [
        0xf3, 0x0f, 0x10, 0x14, 0x19, 0xf3, 0x0f, 0x5d, 0xca, 0xf3, 0x0f, 0x5f, 0xc2, 0xf3, 0x42,
        0x0f, 0x10, 0x14, 0x31, 0xf3, 0x0f, 0x5d, 0xf2, 0xf3, 0x0f, 0x5f, 0xea, 0x48, 0x83, 0xc1,
        0x04, 0x48, 0x81, 0xf9, 0x00, 0x40, 0x00, 0x00, 0x75, 0xd8,
    ];
    #[rustfmt::skip]
    let fp64_inner: [u8; 225] = [
        0x66, 0x45, 0x0f, 0x28, 0xf3, 0xf2, 0x44, 0x0f, 0x5c, 0x77, 0xe0, 0xf2, 0x0f, 0x10, 0x07,
        0xf2, 0x45, 0x0f, 0x10, 0x4b, 0x28, 0x66, 0x41, 0x0f, 0x28, 0xde, 0xf2, 0x0f, 0x59, 0xd8,
        0x66, 0x0f, 0x10, 0x67, 0xd0, 0x66, 0x44, 0x0f, 0x28, 0xd5, 0x66, 0x44, 0x0f, 0x5c, 0xd4,
        0x66, 0x41, 0x0f, 0x28, 0xe2, 0x66, 0x41, 0x0f, 0x59, 0xe2, 0x66, 0x0f, 0x15, 0xe4, 0x66,
        0x45, 0x0f, 0x28, 0xfa, 0xf2, 0x45, 0x0f, 0x59, 0xfa, 0xf2, 0x44, 0x0f, 0x58, 0xfc, 0x66,
        0x41, 0x0f, 0x28, 0xe6, 0xf2, 0x41, 0x0f, 0x59, 0xe6, 0xf2, 0x41, 0x0f, 0x58, 0xe7, 0x45,
        0x0f, 0x57, 0xff, 0xf2, 0x44, 0x0f, 0x51, 0xfc, 0xf2, 0x44, 0x0f, 0x59, 0xfc, 0x66, 0x44,
        0x0f, 0x28, 0xc6, 0xf2, 0x45, 0x0f, 0x5e, 0xc7, 0x66, 0x41, 0x0f, 0x10, 0x63, 0x18, 0x66,
        0x0f, 0x14, 0xc0, 0x66, 0x41, 0x0f, 0x59, 0xc2, 0xf2, 0x41, 0x0f, 0x59, 0xd8, 0xf2, 0x45,
        0x0f, 0x59, 0xf4, 0xf2, 0x45, 0x0f, 0x59, 0xf0, 0x66, 0x45, 0x0f, 0x14, 0xc0, 0x66, 0x41,
        0x0f, 0x59, 0xc0, 0x66, 0x0f, 0x5c, 0xe0, 0x66, 0x41, 0x0f, 0x11, 0x63, 0x18, 0xf2, 0x44,
        0x0f, 0x5c, 0xcb, 0xf2, 0x45, 0x0f, 0x11, 0x4b, 0x28, 0x66, 0x45, 0x0f, 0x59, 0xd5, 0x66,
        0x0f, 0x10, 0x47, 0xe8, 0x66, 0x45, 0x0f, 0x59, 0xd0, 0x66, 0x44, 0x0f, 0x58, 0xd0, 0x66,
        0x44, 0x0f, 0x11, 0x57, 0xe8, 0xf2, 0x44, 0x0f, 0x58, 0x77, 0xf8, 0xf2, 0x44, 0x0f, 0x11,
        0x77, 0xf8, 0x48, 0x83, 0xc7, 0x38, 0x48, 0xff, 0xce, 0x0f, 0x85, 0x1f, 0xff, 0xff, 0xff,
    ];
    // `fp32_step` (`0x1400128c0`): replace `74 e3` (je -29) with `0f 84 <rel32>` to end of buffer
    // so the loop exits cleanly past the end, keeping every inner instruction & relative jump identical.
    #[rustfmt::skip]
    let fp32_step: Vec<u8> = {
        let mut v = vec![
            0x49, 0x83, 0xc2, 0x04, 0x49, 0x81, 0xfa, 0x00, 0x20, 0x00, 0x00,
            0x0f, 0x84, 0xf9, 0x00, 0x00, 0x00, // je +249 -> end (266)
            0xf3, 0x45, 0x0f, 0x10, 0x0c, 0x32, 0xf3, 0x44, 0x0f, 0x58, 0xc8, 0xf3, 0x47, 0x0f,
            0x10, 0x14, 0x0a, 0xf3, 0x44, 0x0f, 0x59, 0xd1, 0xf3, 0x47, 0x0f, 0x11, 0x14, 0x0a,
            0xf3, 0x44, 0x0f, 0x59, 0xc9, 0xf3, 0x45, 0x0f, 0x11, 0x0c, 0x32, 0x45, 0x0f, 0x28,
            0xda, 0xf3, 0x44, 0x0f, 0x59, 0xda, 0xf3, 0x45, 0x0f, 0x58, 0x1c, 0x0a, 0x45, 0x0f,
            0x28, 0xe1, 0xf3, 0x44, 0x0f, 0x59, 0xe2, 0xf3, 0x47, 0x0f, 0x58, 0x24, 0x02, 0xf3,
            0x45, 0x0f, 0x11, 0x1c, 0x0a, 0xf3, 0x47, 0x0f, 0x11, 0x24, 0x02, 0x41, 0x0f, 0x2e,
            0xdc, 0x76, 0x15, 0x44, 0x0f, 0x57, 0xe4, 0xf3, 0x47, 0x0f, 0x11, 0x24, 0x02, 0xf3,
            0x44, 0x0f, 0x59, 0xcd, 0xf3, 0x45, 0x0f, 0x11, 0x0c, 0x32, 0x41, 0x0f, 0x2e, 0xdb,
            0x77, 0x06, 0x45, 0x0f, 0x2e, 0xd8, 0x76, 0x33, 0x44, 0x0f, 0x57, 0xd4, 0xf3, 0x47,
            0x0f, 0x11, 0x14, 0x0a, 0x45, 0x0f, 0x28, 0xe3, 0x44, 0x0f, 0x57, 0xe4, 0x44, 0x0f,
            0x28, 0xee, 0xf3, 0x45, 0x0f, 0x5c, 0xeb, 0xf3, 0x45, 0x0f, 0xc2, 0xdc, 0x01, 0x45,
            0x0f, 0x54, 0xe3, 0x45, 0x0f, 0x55, 0xdd, 0x45, 0x0f, 0x56, 0xdc, 0xf3, 0x45, 0x0f,
            0x11, 0x1c, 0x0a, 0x45, 0x0f, 0x28, 0xd9, 0xf3, 0x45, 0x0f, 0x59, 0xd9, 0x45, 0x0f,
            0x28, 0xe2, 0xf3, 0x45, 0x0f, 0x59, 0xe2, 0xf3, 0x45, 0x0f, 0x58, 0xe3, 0x45, 0x0f,
            0x57, 0xdb, 0xf3, 0x45, 0x0f, 0x51, 0xdc, 0x44, 0x0f, 0x2e, 0xdf,
            0x0f, 0x86, 0x1a, 0xff, 0xff, 0xff, // jbe back to 0 (-230)
            0x44, 0x0f, 0x28, 0xe7, 0xf3, 0x45, 0x0f, 0x5e, 0xe3, 0xf3, 0x45, 0x0f, 0x59, 0xd4,
            0xf3, 0x47, 0x0f, 0x11, 0x14, 0x0a, 0xf3, 0x45, 0x0f, 0x59, 0xcc, 0xf3, 0x45, 0x0f,
            0x11, 0x0c, 0x32,
            0xe9, 0xf6, 0xfe, 0xff, 0xff, // jmp back to 0 (-266)
        ];
        // Patch relative targets carefully:
        let len = v.len();
        let je_rel = (len as i32) - 17;
        v[13..17].copy_from_slice(&je_rel.to_le_bytes());
        let jbe_end = len - 36; // right after 6-byte jbe
        let jbe_rel = -(jbe_end as i32);
        v[jbe_end - 4..jbe_end].copy_from_slice(&jbe_rel.to_le_bytes());
        let jmp_rel = -(len as i32);
        v[len - 4..len].copy_from_slice(&jmp_rel.to_le_bytes());
        v
    };
    #[rustfmt::skip]
    let sse_fp: [u8; 155] = [
        0x43, 0x0f, 0x28, 0x1c, 0x16, 0x0f, 0x28, 0xf3, 0x0f, 0x28, 0xd3, 0x0f, 0x28, 0xeb, 0x0f,
        0xc6, 0xeb, 0x00, 0x0f, 0x59, 0x2c, 0x24, 0x0f, 0xc6, 0xf3, 0x55, 0x0f, 0x59, 0x74, 0x24,
        0x50, 0x0f, 0x58, 0xf5, 0x0f, 0xc6, 0xd3, 0xaa, 0x43, 0x0f, 0x28, 0x2c, 0x1e, 0x0f, 0x28,
        0xfd, 0x66, 0x0f, 0x3a, 0x40, 0xfd, 0x7f, 0x0f, 0x59, 0xd4, 0x0f, 0x58, 0xd6, 0x0f, 0x51,
        0xf7, 0x41, 0x0f, 0x5f, 0xf7, 0x0f, 0x5e, 0xee, 0x0f, 0x28, 0xf5, 0x41, 0x0f, 0x59, 0xec,
        0x0f, 0x58, 0xeb, 0x0f, 0xc6, 0xdb, 0xff, 0x41, 0x0f, 0x59, 0xd9, 0x0f, 0x58, 0xda, 0x66,
        0x41, 0x0f, 0x3a, 0x40, 0xf0, 0x7f, 0x0f, 0x57, 0xd2, 0x0f, 0x5f, 0xf2, 0x0f, 0x5f, 0xd9,
        0x0f, 0x5d, 0xd8, 0x44, 0x0f, 0x5d, 0xeb, 0x44, 0x0f, 0x5f, 0xf3, 0x41, 0x0f, 0x59, 0xdb,
        0x66, 0x0f, 0x3a, 0x08, 0xd3, 0x08, 0x0f, 0x59, 0xd6, 0x44, 0x0f, 0x58, 0xd2, 0x43, 0x0f,
        0x29, 0x2c, 0x16, 0x49, 0x83, 0xc6, 0x10, 0x49, 0x81, 0xfe, 0x00, 0x80, 0x00, 0x00, 0x0f,
        0x85, 0x65, 0xff, 0xff, 0xff,
    ];

    let splat_f32 = |x: f32| -> u128 {
        let b = x.to_bits() as u128;
        b | (b << 32) | (b << 64) | (b << 96)
    };
    let write_f32_arr = |mem: &mut [u8], off: usize, n: usize, seed: f32| {
        for i in 0..n {
            let v = seed + ((i as i32 % 17) - 8) as f32 * 0.125;
            mem[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
    };

    // 1. vec_xform (7 arrays × 16 KiB + 4 KiB stack = 128 KiB)
    let mk_vec_xform = |misalign_rdx: u64, fault_r8_page: bool| -> Case {
        let mut c = case(&vec_xform);
        c.mem = vec![0u8; 0x20000];
        let rsp = MEM_BASE + 0x1e000;
        c.gpr[4] = rsp;
        c.gpr[RCX] = 0;
        c.gpr[8] = if fault_r8_page {
            MEM_BASE + 0x20000 // unmapped page: #PF on first movaps [rcx+r8]!
        } else {
            MEM_BASE
        };
        c.gpr[2] = MEM_BASE + 0x4000 + misalign_rdx; // rdx
        c.gpr[10] = MEM_BASE + 0x8000; // r10
        c.gpr[RBX] = MEM_BASE + 0xc000;
        c.gpr[14] = MEM_BASE + 0x10000;
        c.gpr[15] = MEM_BASE + 0x14000;
        c.gpr[12] = MEM_BASE + 0x18000;
        for (a, s) in [(0x0000, 0.5f32), (0x4000, -0.25), (0x8000, 1.25)] {
            write_f32_arr(&mut c.mem, a, 4096, s);
        }
        for k in 0..6usize {
            let v = splat_f32(0.1 * (k as f32 + 1.0)).to_le_bytes();
            c.mem[0x1e000 + k * 16..0x1e000 + k * 16 + 16].copy_from_slice(&v);
        }
        for i in 0..16 {
            c.xmm[i] = splat_f32(0.25 + 0.05 * i as f32);
        }
        c.rflags = 0x246;
        c
    };

    // 2. vec_clamp (3 arrays × 16 KiB = 64 KiB)
    let mk_vec_clamp = |misalign_r14: u64| -> Case {
        let mut c = case(&vec_clamp);
        c.mem = vec![0u8; 0x10000];
        c.gpr[4] = MEM_BASE + 0xf800;
        c.gpr[RCX] = 0;
        c.gpr[12] = MEM_BASE; // r12 (w)
        c.gpr[RBX] = MEM_BASE + 0x4000; // rbx (x)
        c.gpr[14] = MEM_BASE + 0x8000 + misalign_r14; // r14 (y)
        write_f32_arr(&mut c.mem, 0x0000, 4096, 2.5);
        write_f32_arr(&mut c.mem, 0x4000, 4096, 0.3);
        write_f32_arr(&mut c.mem, 0x8000, 4096, -0.4);
        c.xmm[5] = splat_f32(1.0);
        c.xmm[6] = splat_f32(1.0);
        c.xmm[7] = splat_f32(-1.0);
        c.rflags = 0x246;
        c
    };

    // 3. vec_minmax (2 arrays × 16 KiB = 48 KiB; NON-ZERO upper lanes in xmm0/1/5/6!)
    let mk_vec_minmax = |fault_iter: Option<usize>| -> Case {
        let mut c = case(&vec_minmax);
        let mem_len = if fault_iter.is_some() {
            0x20000
        } else {
            0xc000
        };
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + 0xb800;
        c.gpr[RCX] = 0;
        c.gpr[RBX] = MEM_BASE;
        c.gpr[14] = if let Some(fi) = fault_iter {
            MEM_BASE + (mem_len - fi * 4) as u64
        } else {
            MEM_BASE + 0x4000
        };
        write_f32_arr(&mut c.mem, 0x0000, 4096, 0.2);
        write_f32_arr(&mut c.mem, 0x4000, 4096, -0.3);
        // Distinct non-zero upper 96 bits in xmm0, xmm1, xmm5, xmm6 to test I3 upper-lane preservation!
        c.xmm[0] = (0xdead_beef_cafe_babe_1234_5678u128 << 32) | ((-1e3f32).to_bits() as u128);
        c.xmm[1] = (0xfeed_face_0102_0304_0506_0708u128 << 32) | ((1e3f32).to_bits() as u128);
        c.xmm[5] = (0x1122_3344_5566_7788_99aa_bbccu128 << 32) | ((-1e3f32).to_bits() as u128);
        c.xmm[6] = (0xaa55_aa55_f00d_baad_c0de_f00du128 << 32) | ((1e3f32).to_bits() as u128);
        c.rflags = 0x247; // CF=1 to test flag preservation across fcmpe/fcmgt fault!
        c
    };

    // 4. fp64_inner (1,024 bodies; NON-ZERO upper lanes in xmm11/6/12!)
    let mk_fp64 = |n_bodies: usize, fault_at: Option<usize>| -> Case {
        let mut c = case(&fp64_inner);
        let mem_len = if fault_at.is_some() {
            0x20000
        } else {
            (n_bodies * 56 + 0x2000).next_multiple_of(0x4000)
        };
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + 0x3800;
        let write_body = |mem: &mut [u8], off: usize, k: usize| {
            let vals = [
                1.0 + (k as f64) * 0.75,
                -0.5 + (k as f64) * 0.5,
                0.25 + (k as f64) * 0.25,
                0.01 * (k as f64),
                -0.02 * (k as f64),
                0.03 * (k as f64),
                0.5 + (k as f64) * 0.1,
            ];
            for (j, &v) in vals.iter().enumerate() {
                mem[off + j * 8..off + j * 8 + 8].copy_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        write_body(&mut c.mem, 0x100, 0);
        c.gpr[11] = MEM_BASE + 0x100;
        let x0 = 1.0f64.to_bits() as u128;
        let y0 = (-0.5f64).to_bits() as u128;
        let m0 = 0.5f64.to_bits() as u128;
        c.xmm[5] = x0 | (y0 << 64);
        // Deliberate non-zero upper 64 bits on xmm11, xmm6, xmm12!
        c.xmm[11] = (0xdead_beef_cafe_1111u128 << 64) | (0.25f64.to_bits() as u128);
        c.xmm[6] = (0xfeed_face_2222_3333u128 << 64) | (0.01f64.to_bits() as u128);
        c.xmm[12] = (0x1234_5678_9abc_def0u128 << 64) | m0;
        c.xmm[13] = m0 | (m0 << 64);
        c.gpr[6] = n_bodies as u64;
        if let Some(fi) = fault_at {
            let start = mem_len - fi * 56;
            for k in 0..fi {
                write_body(&mut c.mem, start + k * 56, k + 1);
            }
            c.gpr[7] = MEM_BASE + (start + 48) as u64;
        } else {
            let start = 0x200;
            for k in 0..n_bodies {
                write_body(&mut c.mem, start + k * 56, k + 1);
            }
            c.gpr[7] = MEM_BASE + (start + 48) as u64;
        }
        c.rflags = 0x246;
        c
    };

    // 5. fp32_step (4 arrays × 8 KiB = 48 KiB)
    let mk_fp32 = |fault_iter: Option<usize>| -> Case {
        let mut c = case(&fp32_step);
        let mem_len = if fault_iter.is_some() {
            0x20000
        } else {
            0xc000
        };
        c.mem = vec![0u8; mem_len];
        c.gpr[4] = MEM_BASE + 0xb800;
        c.gpr[10] = u64::MAX - 3; // r10 = -4 so first `add r10, 4` hits 0!
        c.gpr[6] = MEM_BASE; // rsi (vy)
        c.gpr[9] = MEM_BASE + 0x2000; // r9 (vx)
        c.gpr[RCX] = MEM_BASE + 0x4000; // rcx (x)
        c.gpr[8] = if let Some(fi) = fault_iter {
            MEM_BASE + (mem_len - fi * 4) as u64
        } else {
            MEM_BASE + 0x6000
        };
        write_f32_arr(&mut c.mem, 0x0000, 2048, -0.5);
        write_f32_arr(&mut c.mem, 0x2000, 2048, 1.5);
        write_f32_arr(&mut c.mem, 0x4000, 2048, 0.5);
        write_f32_arr(&mut c.mem, 0x6000, 2048, 0.25);
        c.xmm[0] = (-9.8f32 * 0.016).to_bits() as u128; // gravity
        c.xmm[1] = 0.999f32.to_bits() as u128; // damp
        c.xmm[2] = 0.016f32.to_bits() as u128; // dt
        c.xmm[3] = 0.0f32.to_bits() as u128; // min_y
        c.xmm[4] = (0x8000_0000u32 as u128) | (0xabcd_ef01u128 << 32); // sign mask + non-zero upper!
        c.xmm[5] = (-0.8f32).to_bits() as u128; // bounce
        c.xmm[6] = (0x5555_6666u128 << 32) | (2.0f32.to_bits() as u128); // 2*max_x + non-zero upper!
        c.xmm[7] = 1.0f32.to_bits() as u128; // max_speed
        c.xmm[8] = 1.0f32.to_bits() as u128; // max_x
        c.rflags = 0x246;
        c
    };

    // 6. sse_fp (2 arrays × 32 KiB + stack = 80 KiB)
    let mk_sse_fp = |misalign_r11: u64| -> Case {
        let mut c = case(&sse_fp);
        c.mem = vec![0u8; 0x14000];
        c.gpr[4] = MEM_BASE + 0x12000;
        c.gpr[14] = 0; // r14 = 0..0x8000
        c.gpr[10] = MEM_BASE; // r10 (pos)
        c.gpr[11] = MEM_BASE + 0x8000 + misalign_r11; // r11 (vel)
        write_f32_arr(&mut c.mem, 0x0000, 8192, 0.75);
        write_f32_arr(&mut c.mem, 0x8000, 8192, 0.5);
        for k in 0..6usize {
            let v = splat_f32(0.2 + 0.05 * k as f32).to_le_bytes();
            c.mem[0x12000 + k * 16..0x12000 + k * 16 + 16].copy_from_slice(&v);
        }
        c.xmm[0] = splat_f32(10.0);
        c.xmm[1] = splat_f32(-10.0);
        for i in [4, 8, 9, 10, 11, 12, 13, 14, 15] {
            c.xmm[i] = splat_f32(0.1 * (i as f32));
        }
        c.xmm[13] = splat_f32(1e3);
        c.xmm[14] = splat_f32(-1e3);
        c.xmm[15] = splat_f32(1e-6);
        c.rflags = 0x246;
        c
    };

    let assert_state_eq = |label: &str, got: &armor_oracle::State, want: &armor_oracle::State| {
        assert_eq!(got.gpr, want.gpr, "{label}: GPR");
        assert_eq!(got.xmm, want.xmm, "{label}: XMM");
        assert_eq!(
            got.rflags & 0x8d5,
            want.rflags & 0x8d5,
            "{label}: RFLAGS got={:#x} want={:#x}",
            got.rflags & 0x8d5,
            want.rflags & 0x8d5
        );
        assert_eq!(got.mem, want.mem, "{label}: mem");
    };

    // Part A: Rosetta differential + I3 fault tests on MODERN & BASELINE.
    let c_xform = mk_vec_xform(0, false);
    let c_xform_gp = mk_vec_xform(4, false); // misaligned [rcx+rdx] -> #GP at 2nd movaps!
    let c_xform_pf_before_gp = mk_vec_xform(4, true); // #PF at 1st movaps MUST beat #GP at 2nd!
    let c_clamp = mk_vec_clamp(0);
    let c_clamp_gp = mk_vec_clamp(4);
    let c_minmax = mk_vec_minmax(None);
    let c_minmax_f0 = mk_vec_minmax(Some(0));
    let c_minmax_f5 = mk_vec_minmax(Some(5));
    let c_fp64 = mk_fp64(160, None);
    let c_fp64_f3 = mk_fp64(160, Some(3));
    let c_fp32 = mk_fp32(None);
    let c_fp32_f5 = mk_fp32(Some(5));
    let c_sse = mk_sse_fp(0);
    let c_sse_gp = mk_sse_fp(4);

    let r_xform = ros.run(&c_xform).unwrap();
    let r_xform_pf = ros.run(&c_xform_pf_before_gp).unwrap_err();
    let r_clamp = ros.run(&c_clamp).unwrap();
    let r_minmax = ros.run(&c_minmax).unwrap();
    let r_minmax_f0 = ros.run(&c_minmax_f0).unwrap_err();
    let r_minmax_f5 = ros.run(&c_minmax_f5).unwrap_err();
    let r_fp64 = ros.run(&c_fp64).unwrap();
    let r_fp64_f3 = ros.run(&c_fp64_f3).unwrap_err();
    let r_fp32 = ros.run(&c_fp32).unwrap();
    let r_fp32_f5 = ros.run(&c_fp32_f5).unwrap_err();
    let r_sse = ros.run(&c_sse).unwrap();
    // Rosetta 2 omits `movaps` #GP checks, so check misaligned `#GP` against Armor single-step (`max_insts=1`).
    let (r_xform_gp, r_clamp_gp, r_sse_gp) = {
        let (_g1, mut fl_ref) = armor_with(Options {
            max_insts: 1,
            in_region_loops: false,
            ..Options::default()
        });
        (
            fl_ref.run(&c_xform_gp).unwrap_err(),
            fl_ref.run(&c_clamp_gp).unwrap_err(),
            fl_ref.run(&c_sse_gp).unwrap_err(),
        )
    };
    assert_eq!(
        r_xform_gp.rip,
        Some(CODE_BASE + 5),
        "vec_xform_gp at 2nd movaps"
    );
    assert_eq!(
        r_clamp_gp.rip,
        Some(CODE_BASE + 0x49),
        "vec_clamp_gp at mulps [rcx+r14]"
    );
    assert_eq!(
        r_sse_gp.rip,
        Some(CODE_BASE + 0x26),
        "sse_fp_gp at movaps [r14+r11]"
    );

    for (fname, features) in [
        ("MODERN", armor_core::Features::MODERN),
        ("BASELINE", armor_core::Features::BASELINE),
    ] {
        for fuel_poll in [false, true] {
            let tag = format!("{fname}/fp={}", usize::from(fuel_poll));
            let opts = Options {
                features,
                policy: armor_core::policy::Policy::Proven,
                fuel_poll,
                in_region_loops: true,
                ..Options::default()
            };
            let (_g, mut fl) = armor_with(opts);
            for (kname, c, r) in [
                ("vec_xform", &c_xform, &r_xform),
                ("vec_clamp", &c_clamp, &r_clamp),
                ("vec_minmax", &c_minmax, &r_minmax),
                ("fp64_inner", &c_fp64, &r_fp64),
                ("fp32_step", &c_fp32, &r_fp32),
                ("sse_fp", &c_sse, &r_sse),
            ] {
                let l0 = fl.cache.stats.loops_compiled.load(Relaxed);
                let got = fl.run(c).unwrap();
                assert!(
                    fl.cache.stats.loops_compiled.load(Relaxed) > l0,
                    "{kname} ({tag}) must compile in-region loop"
                );
                assert_state_eq(&format!("{kname} ({tag})"), &got, r);
            }
            for (kname, c, r) in [
                ("vec_xform_gp", &c_xform_gp, &r_xform_gp),
                ("vec_xform_pf_before_gp", &c_xform_pf_before_gp, &r_xform_pf),
                ("vec_clamp_gp", &c_clamp_gp, &r_clamp_gp),
                ("vec_minmax_f0", &c_minmax_f0, &r_minmax_f0),
                ("vec_minmax_f5", &c_minmax_f5, &r_minmax_f5),
                ("fp64_inner_f3", &c_fp64_f3, &r_fp64_f3),
                ("fp32_step_f5", &c_fp32_f5, &r_fp32_f5),
                ("sse_fp_gp", &c_sse_gp, &r_sse_gp),
            ] {
                let got = fl.run(c).unwrap_err();
                assert_eq!(got.rip, r.rip, "{kname} ({tag}) fault RIP");
                assert_state_eq(
                    &format!("{kname} ({tag})"),
                    got.state.as_ref().unwrap(),
                    r.state.as_ref().unwrap(),
                );
            }
        }
    }

    // Part B: Instruction counts + M4 Pro ns/iter (median of 5 runs in --release).
    let b_fp64 = mk_fp64(1024, None);
    let reps = if cfg!(debug_assertions) { 1usize } else { 5 };
    let inner_mult = if cfg!(debug_assertions) { 1usize } else { 1000 };
    let kernels: &[(&str, &[u8], usize, &Case)] = &[
        ("vec_xform", &vec_xform, 1024, &c_xform),
        ("vec_clamp", &vec_clamp, 1024, &c_clamp),
        ("vec_minmax", &vec_minmax, 4096, &c_minmax),
        ("fp64_inner", &fp64_inner, 1024, &b_fp64),
        ("fp32_step", &fp32_step, 2048, &c_fp32),
        ("sse_fp", &sse_fp, 2048, &c_sse),
    ];

    eprintln!(
        "\n{:<12} | {:>11} | {:>11} | {:>10} | {:>10} | {:>7}",
        "kernel", "MODERN body", "BASE body", "MODERN ns", "BASE ns", "B/P"
    );
    eprintln!("{}", "-".repeat(74));
    for &(name, code, iters, c) in kernels {
        let mut body_cnt = [0usize; 2];
        let mut med_ns = [0.0f64; 2];
        for (fi, feat) in [armor_core::Features::MODERN, armor_core::Features::BASELINE]
            .into_iter()
            .enumerate()
        {
            let opts = Options {
                features: feat,
                policy: armor_core::policy::Policy::Proven,
                fuel_poll: false,
                in_region_loops: true,
                ..Options::default()
            };
            let compiled = armor_core::translate(code, CODE_BASE, &opts).unwrap();
            assert_eq!(compiled.spills, 0, "{name} spills");
            let words: Vec<u32> = compiled
                .code
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            body_cnt[fi] = words
                .iter()
                .enumerate()
                .find_map(|(i, &w)| {
                    if (w & 0x7f80_0000) == 0x3580_0000 {
                        let imm = (((w >> 5) & 0x7_ffff) as i32) << 13 >> 13;
                        if imm < 0 {
                            return Some(i - (i as isize + imm as isize) as usize + 1);
                        }
                    }
                    None
                })
                .unwrap_or(words.len());

            let (_g, mut fl) = armor_with(opts);
            let mem = ensure(&mut fl.mem, c.mem_base, c.mem.len()).unwrap();
            mem.bytes_mut()[..c.mem.len()].copy_from_slice(&c.mem);
            let (mem_lo, mem_hi) = (mem.base, mem.base + mem.len as u64);
            let code_map = ensure(&mut fl.code, c.code_base, c.code.len().max(1)).unwrap();
            code_map.bytes_mut()[..c.code.len()].copy_from_slice(&c.code);
            let end = c.code_base + c.code.len() as u64;
            let fetch = slice_fetch(c.code_base, &c.code);
            let (jit_lo, jit_hi) = fl.cache.code_range();
            let _armed = fault::arm(fault::Ctx {
                jit_lo,
                jit_hi,
                trap_glue: fl.cache.glue().trap,
                index: fl.cache.index(),
                mem_lo,
                mem_hi,
                smc: &*fl.cache,
            });
            let t = fl.thread.as_mut().unwrap();
            let mut run_once = || {
                let st: &mut CpuState = &mut t.state;
                st.gpr = c.gpr;
                st.rip = c.code_base;
                st.fuel = u64::MAX;
                st.mxcsr = c.mxcsr;
                st.xmm = c.xmm;
                st.seg_base = [0, c.mem_base];
                load_flags(st, c.rflags);
                let stop = fl.cache.run(t, &fetch, Some(end));
                assert!(matches!(stop, armor_runtime::cache::Stop::Done));
            };
            // Warm up code cache.
            run_once();
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                for _ in 0..inner_mult {
                    run_once();
                }
                let ns = t0.elapsed().as_nanos() as f64 / (iters * inner_mult) as f64;
                times.push(ns);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            med_ns[fi] = times[reps / 2];
        }
        eprintln!(
            "{name:<12} | {:>11} | {:>11} | {:>10.2} | {:>10.2} | {:>6.2}x",
            body_cnt[0],
            body_cnt[1],
            med_ns[0],
            med_ns[1],
            med_ns[1] / med_ns[0]
        );
    }
}

#[test]
fn bt_mem_reg_16_32_64_and_locked_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    // All 7 memory-operand register-offset variants across 16/32/64-bit:
    // base in RBX, bit offset in AX/EAX/RAX, followed by `setc dl; setz dh`
    // so CF and ZF preservation are compared bit-for-bit against Rosetta.
    const CAPTURE_CF_ZF: [u8; 6] = [0x0f, 0x92, 0xc2, 0x0f, 0x94, 0xc6];
    let ops: &[(&str, usize, &[u8])] = &[
        // 16-bit: [rbx], ax
        ("bt16", 16, &[0x66, 0x0f, 0xa3, 0x03]),
        ("bts16", 16, &[0x66, 0x0f, 0xab, 0x03]),
        ("btr16", 16, &[0x66, 0x0f, 0xb3, 0x03]),
        ("btc16", 16, &[0x66, 0x0f, 0xbb, 0x03]),
        ("lock bts16", 16, &[0xf0, 0x66, 0x0f, 0xab, 0x03]),
        ("lock btr16", 16, &[0xf0, 0x66, 0x0f, 0xb3, 0x03]),
        ("lock btc16", 16, &[0xf0, 0x66, 0x0f, 0xbb, 0x03]),
        // 32-bit: [rbx], eax
        ("bt32", 32, &[0x0f, 0xa3, 0x03]),
        ("bts32", 32, &[0x0f, 0xab, 0x03]),
        ("btr32", 32, &[0x0f, 0xb3, 0x03]),
        ("btc32", 32, &[0x0f, 0xbb, 0x03]),
        ("lock bts32", 32, &[0xf0, 0x0f, 0xab, 0x03]),
        ("lock btr32", 32, &[0xf0, 0x0f, 0xb3, 0x03]),
        ("lock btc32", 32, &[0xf0, 0x0f, 0xbb, 0x03]),
        // 64-bit: [rbx], rax
        ("bt64", 64, &[0x48, 0x0f, 0xa3, 0x03]),
        ("bts64", 64, &[0x48, 0x0f, 0xab, 0x03]),
        ("btr64", 64, &[0x48, 0x0f, 0xb3, 0x03]),
        ("btc64", 64, &[0x48, 0x0f, 0xbb, 0x03]),
        ("lock bts64", 64, &[0xf0, 0x48, 0x0f, 0xab, 0x03]),
        ("lock btr64", 64, &[0xf0, 0x48, 0x0f, 0xb3, 0x03]),
        ("lock btc64", 64, &[0xf0, 0x48, 0x0f, 0xbb, 0x03]),
    ];
    let offsets: &[i64] = &[0, 15, 16, 31, 32, 65, -1, -16, -17, -32, -33, -65];
    let pattern: Vec<u8> = (0..0x2000).map(|i| ((i * 37) ^ 0xa5) as u8).collect();

    for &(name, width, insn) in ops {
        let mut code = insn.to_vec();
        code.extend_from_slice(&CAPTURE_CF_ZF);
        for (idx, &off) in offsets.iter().enumerate() {
            let mut c = case(&code);
            c.mem = pattern.clone();
            c.gpr[RBX] = MEM_BASE + 0x1000;
            // Populate dirty upper bits for 16/32-bit forms to ensure operand-width sext.
            c.gpr[RAX] = match width {
                16 => 0xdead_beef_cafe_0000 | u64::from(off as i16 as u16),
                32 => 0xdead_beef_0000_0000 | u64::from(off as i32 as u32),
                _ => off as u64,
            };
            // Alternate initial ZF/CF (0 vs 1) to verify ZF preservation and CF update.
            c.rflags = if idx & 1 == 0 { 2 } else { 0x43 };
            assert_matches_rosetta_both(&mut ros, &c, 0x2000);
            let _ = name;
        }
    }

    // Extreme signed offsets:
    // 1. i16::MIN (-32768 -> byte_delta = -0x1000, bit 0) and i16::MAX (32767 -> +0x0ffe, bit 15).
    for &(insn, off, expected_byte_off) in &[
        (&[0x66u8, 0x0f, 0xab, 0x03][..], i16::MIN, 0x0000usize),
        (&[0x66u8, 0x0f, 0xb3, 0x03][..], i16::MIN, 0x0000usize),
        (&[0x66u8, 0x0f, 0xbb, 0x03][..], i16::MAX, 0x1ffeusize),
        (&[0xf0u8, 0x66, 0x0f, 0xab, 0x03][..], i16::MIN, 0x0000usize),
    ] {
        let mut code = insn.to_vec();
        code.extend_from_slice(&CAPTURE_CF_ZF);
        let mut c = case(&code);
        c.mem = (0..0x2000).map(|i| ((i * 53) ^ 0x5a) as u8).collect();
        c.gpr[RBX] = MEM_BASE + 0x1000;
        c.gpr[RAX] = 0xfeed_face_cafe_0000 | u64::from(off as u16);
        c.rflags = 0x42; // ZF=1, CF=0
        let _ = expected_byte_off;
        assert_matches_rosetta_both(&mut ros, &c, 0x2000);
    }

    // 2. i32::MIN (-2^31 -> byte_delta = -0x1000_0000, bit 0) with base shifted by +0x1000_0000
    //    so effective address lands back on MEM_BASE + 0x1000.
    for insn in [
        &[0x0fu8, 0xa3, 0x03][..],
        &[0x0fu8, 0xab, 0x03][..],
        &[0x0fu8, 0xb3, 0x03][..],
        &[0x0fu8, 0xbb, 0x03][..],
        &[0xf0u8, 0x0f, 0xbb, 0x03][..],
    ] {
        let mut code = insn.to_vec();
        code.extend_from_slice(&CAPTURE_CF_ZF);
        let mut c = case(&code);
        c.mem = pattern.clone();
        c.gpr[RBX] = (MEM_BASE + 0x1000).wrapping_add(0x1000_0000);
        c.gpr[RAX] = 0x1234_5678_8000_0000;
        c.rflags = 0x43;
        assert_matches_rosetta_both(&mut ros, &c, 0x2000);
    }

    // 3. i64::MIN (-2^63 -> byte_delta = -0x1000_0000_0000_0000, bit 0) with base shifted
    //    so effective address lands back on MEM_BASE + 0x1000.
    for insn in [
        &[0x48u8, 0x0f, 0xa3, 0x03][..],
        &[0x48u8, 0x0f, 0xbb, 0x03][..],
        &[0xf0u8, 0x48, 0x0f, 0xab, 0x03][..],
    ] {
        let mut code = insn.to_vec();
        code.extend_from_slice(&CAPTURE_CF_ZF);
        let mut c = case(&code);
        c.mem = pattern.clone();
        c.gpr[RBX] = (MEM_BASE + 0x1000).wrapping_add(0x1000_0000_0000_0000);
        c.gpr[RAX] = i64::MIN as u64;
        c.rflags = 0x42;
        assert_matches_rosetta_both(&mut ros, &c, 0x2000);
    }

    // 4. x64 faulting eff_addr preserves pre-instruction I3 state (CF/ZF/RIP/GPRs).
    {
        let (_g, mut f) = armor();
        // bts qword [rbx], rax; mov rcx, 0x99
        let code = [0x48, 0x0f, 0xab, 0x03, 0x48, 0xc7, 0xc1, 0x99, 0, 0, 0];
        let mut c = case(&code);
        c.gpr[RBX] = MEM_BASE + 0x1000;
        // Offset +0x4000 bytes (+0x20000 bits) lands on unmapped page MEM_BASE + 0x5000.
        c.gpr[RAX] = 0x2_0000;
        c.gpr[RCX] = 0x1122_3344;
        c.rflags = 0x43; // ZF=1, CF=1
        let (stop, st) = run_stop(&mut f, &c);
        assert!(
            matches!(
                stop,
                armor_runtime::cache::Stop::Fault {
                    reason: armor_core::state::Reason::Access,
                    rip
                } if rip == CODE_BASE
            ),
            "{stop:?}"
        );
        assert_eq!(st.gpr[RCX], 0x1122_3344);
        assert_eq!(st.rflags & 0x41, 0x41, "CF and ZF must survive fault");
    }
}

/// SSE3 ADDSUBPS/ADDSUBPD (reg and m128) against Rosetta 2, MODERN and
/// BASELINE: even lanes subtract, odd lanes add; NaN signs, signed zeros, the
/// four rounding modes, MXCSR flags, the 16-byte alignment fault and unmasked
/// #XM (state unchanged) all match.
#[test]
fn addsub_sse3_matches_rosetta() {
    use armor_core::{Features, mxcsr_masks_of};
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let f32_pool: [u32; 16] = [
        0x0000_0000,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x0000_0001,
        0x8000_0001,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0xffc0_0002,
        0x7f80_0003,
        0xff80_0004,
        0x3eaa_aaab,
        0x0080_0000,
    ];
    let f64_pool: [u64; 16] = [
        0,
        1 << 63,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        1,
        (1 << 63) | 1,
        0x7fef_ffff_ffff_ffff,
        0xffef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0xfff8_0000_0000_0002,
        0x7ff0_0000_0000_0003,
        0xfff0_0000_0000_0004,
        0x3fd5_5555_5555_5555,
        0x0010_0000_0000_0000,
    ];
    // (name, code, esz)
    let ops: [(&str, &[u8], u8); 4] = [
        ("addsubps xmm0,xmm1", &[0xf2, 0x0f, 0xd0, 0xc1], 2),
        ("addsubpd xmm0,xmm1", &[0x66, 0x0f, 0xd0, 0xc1], 3),
        ("addsubps xmm0,[rsi]", &[0xf2, 0x0f, 0xd0, 0x06], 2),
        ("addsubpd xmm0,[rsi]", &[0x66, 0x0f, 0xd0, 0x06], 3),
    ];
    let lanes = |esz: u8, next: &mut dyn FnMut() -> u64, edge: bool| -> u128 {
        let mut v = 0u128;
        for k in 0..(16 >> esz) {
            let bits = if esz == 2 {
                if edge {
                    f32_pool[(next() as usize) % 16] as u64
                } else {
                    next() as u32 as u64
                }
            } else if edge {
                f64_pool[(next() as usize) % 16]
            } else {
                next()
            };
            v |= (bits as u128) << (k * (8 << esz));
        }
        v
    };
    // Without AFP (BASELINE, Snapdragon 8 Gen 2) ARM differs from x86 in three
    // documented ways: +QNaN as the default NaN, SNaN-first two-NaN order,
    // and DAZ/FTZ. The inputs below avoid the last two; the first is normalized here.
    let outcome_eq =
        |what: &str, esz: u8, afp: bool, fl: &Result<State, Fault>, rs: &Result<State, Fault>| {
            match (fl, rs) {
                (Ok(a), Ok(b)) => {
                    let mut x = a.xmm;
                    if !afp {
                        let (w, dn) = if esz == 2 {
                            (32u32, 0x7fc0_0000u128)
                        } else {
                            (64, 0x7ff8_0000_0000_0000)
                        };
                        for v in x.iter_mut() {
                            for k in 0..(128 / w) {
                                let m = ((1u128 << w) - 1) << (k * w);
                                if *v & m == dn << (k * w) {
                                    *v |= 1u128 << (k * w + w - 1);
                                }
                            }
                        }
                    }
                    assert_eq!(x, b.xmm, "{what}: xmm");
                    assert_eq!(a.mxcsr, b.mxcsr, "{what}: mxcsr");
                    assert_eq!(a.gpr, b.gpr, "{what}: gpr");
                }
                (Err(a), Err(b)) => assert_eq!(a.kind, b.kind, "{what}: fault kind"),
                _ => panic!("{what}: armor={fl:?} rosetta={rs:?}"),
            }
        };
    // BASELINE only: replace a lane of `b` that pairs two NaNs with 1.0.
    let no_qnan_snan = |esz: u8, a: u128, b: u128| -> u128 {
        let w = 8u32 << esz;
        let frac = if esz == 2 {
            0x007f_ffffu128
        } else {
            0x000f_ffff_ffff_ffffu128
        };
        let exp = if esz == 2 {
            0x7f80_0000u128
        } else {
            0x7ff0_0000_0000_0000u128
        };
        let nan = |v: u128| v & exp == exp && v & frac != 0;
        let mut out = b;
        for k in 0..(16 >> esz) {
            let sh = k * w;
            let m = (1u128 << w) - 1;
            let (x, y) = ((a >> sh) & m, (b >> sh) & m);
            if nan(x) && nan(y) {
                let one = if esz == 2 {
                    0x3f80_0000u128
                } else {
                    0x3ff0_0000_0000_0000
                };
                out = (out & !(m << sh)) | (one << sh);
            }
        }
        out
    };
    let host_features = MacHost::new().features();
    for features in [Features::MODERN, Features::BASELINE] {
        let eff_afp = crate::afp::for_host(features, host_features).afp;
        for &(name, code, esz) in &ops {
            let mem_form = code[code.len() - 1] == 0x06;
            for iter in 0..64usize {
                // RC cycles; masked exceptions except for the #XM rounds below.
                let mxcsr = 0x1f80
                    | (((iter & 3) as u32) << 13)
                    | if iter & 4 != 0 && eff_afp { 0x8040 } else { 0 };
                let mut c = case(code);
                c.mxcsr = mxcsr;
                c.gpr[6] = MEM_BASE + 0x100;
                let edge = iter < 40;
                c.xmm[0] = lanes(esz, &mut next, edge);
                let mut src = lanes(esz, &mut next, edge);
                if !eff_afp {
                    src = no_qnan_snan(esz, c.xmm[0], src);
                }
                c.xmm[1] = src;
                c.mem[0x100..0x110].copy_from_slice(&src.to_le_bytes());
                let opts = Options {
                    features,
                    mxcsr_masks: mxcsr_masks_of(mxcsr),
                    denormal_flag: true,
                    ..Options::default()
                };
                let (_g, mut f) = armor_with(opts);
                let fl = f.run(&c);
                let rs = ros.run(&c);
                outcome_eq(
                    &format!(
                        "{name} iter {iter} afp={} (req={}) mxcsr={mxcsr:#x} a={:#034x} b={:#034x}",
                        eff_afp, features.afp, c.xmm[0], c.xmm[1]
                    ),
                    esz,
                    eff_afp,
                    &fl,
                    &rs,
                );
                assert!(fl.is_ok(), "{name} iter {iter}: unexpected fault {fl:?}");
                let _ = mem_form;
            }
            if mem_form {
                // Misaligned m128: #GP on legacy SSE. Rosetta 2 skips this check
                // (known erratum), so only Armor is checked: Access fault at the
                // instruction, xmm0 untouched.
                let mut c = case(code);
                c.gpr[6] = MEM_BASE + 0x104;
                c.xmm[0] = lanes(esz, &mut next, true);
                let (_g, mut f) = armor_with(Options {
                    features,
                    denormal_flag: true,
                    ..Options::default()
                });
                let e = f.run(&c).unwrap_err();
                assert_eq!(
                    (e.kind, e.rip),
                    (FaultKind::Access, Some(CODE_BASE)),
                    "{name}"
                );
                assert_eq!(e.state.expect("exact state").xmm[0], c.xmm[0], "{name}");
            }
        }

        // VEX m128 operands may be unaligned: vaddsubps/pd xmm0, xmm1, [rsi+4] match Rosetta.
        for &(name, code, esz) in &[
            ("vaddsubps xmm,[m]", &[0xc5u8, 0xf3, 0xd0, 0x06][..], 2u8),
            ("vaddsubpd xmm,[m]", &[0xc5, 0xf1, 0xd0, 0x06][..], 3),
        ] {
            for iter in 0..16usize {
                let mut c = case(code);
                c.mxcsr = 0x1f80 | (((iter & 3) as u32) << 13);
                c.gpr[6] = MEM_BASE + 0x104;
                c.xmm[1] = lanes(esz, &mut next, true);
                let mut src = lanes(esz, &mut next, true);
                if !features.afp {
                    src = no_qnan_snan(esz, c.xmm[1], src);
                }
                c.mem[0x104..0x114].copy_from_slice(&src.to_le_bytes());
                let (_g, mut f) = armor_with(Options {
                    features,
                    denormal_flag: true,
                    avx: true,
                    mxcsr_masks: mxcsr_masks_of(c.mxcsr),
                    ..Options::default()
                });
                let fl = f.run(&c);
                assert!(fl.is_ok(), "{name} iter {iter}: {fl:?}");
                outcome_eq(
                    &format!("{name} iter {iter}"),
                    esz,
                    features.afp,
                    &fl,
                    &ros.run(&c),
                );
            }
        }

        // Unmasked #XM: inf - inf (even lane) raises IE; xmm unchanged.
        for &(name, code, esz) in &ops[..2] {
            let mut c = case(code);
            c.mxcsr = 0x1f80 & !(1 << 7); // IM = 0
            let inf: u128 = if esz == 2 {
                0x7f80_0000
            } else {
                0x7ff0_0000_0000_0000
            };
            let one: u128 = if esz == 2 {
                0x3f80_0000
            } else {
                0x3ff0_0000_0000_0000
            };
            // lane 0: inf - inf (invalid); other lanes ordinary.
            c.xmm[0] = inf | (one << (8 << esz));
            c.xmm[1] = inf | (one << (8 << esz));
            let (g1, mut f) = armor_with(Options {
                features,
                mxcsr_masks: mxcsr_masks_of(c.mxcsr),
                denormal_flag: true,
                ..Options::default()
            });
            // Rosetta 2 does not deliver unmasked #XM, so only Armor is checked.
            let e = f.run(&c).unwrap_err();
            assert_eq!(
                (e.kind, e.rip),
                (FaultKind::SimdFloat, Some(CODE_BASE)),
                "{name}"
            );
            let st = e.state.expect("exact state at #XM");
            assert_eq!(st.xmm[0], c.xmm[0], "{name}: xmm0 unchanged on #XM");
            assert_eq!(st.mxcsr & 0x3f, 0x01, "{name}: IE only");
            drop(f);
            drop(g1);
            // The unused odd lane must not raise: inf + 1 = inf is exact; and a
            // masked even-lane-only overflow must not leak from the add side.
            let mut c2 = case(code);
            c2.mxcsr = 0x1f80;
            let max: u128 = if esz == 2 {
                0x7f7f_ffff
            } else {
                0x7fef_ffff_ffff_ffff
            };
            // even lane: max - (-max) would overflow if added... but it is a sub of max - max = 0 -> exact.
            c2.xmm[0] = max | (one << (8 << esz));
            c2.xmm[1] = max | (one << (8 << esz));
            let (_g2, mut f2) = armor_with(Options {
                features,
                denormal_flag: true,
                ..Options::default()
            });
            outcome_eq(name, esz, features.afp, &f2.run(&c2), &ros.run(&c2));
            let s = f2.run(&c2).unwrap();
            assert_eq!(
                s.mxcsr & 0x3f,
                0,
                "{name}: no spurious flag from the unused op"
            );
        }
    }
}

#[test]
fn x64_syscall_register_contract_x87_flush_and_brawlhalla_resume() {
    let (_g, mut f) = armor();

    // 1. Brawlhalla `DnaManager.dll` direct syscall sequence (`0f 05 41 51 9c ...`):
    //    mov r10, rcx; mov eax, 0x18; syscall; push r9; pushfq; pop rdx; pop r12
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x49, 0x89, 0xca,                   // 00: mov r10, rcx
        0xb8, 0x18, 0x00, 0x00, 0x00,       // 03: mov eax, 0x18
        0x0f, 0x05,                         // 08: syscall (next_ip = +0x0a)
        0x41, 0x51,                         // 0a: push r9
        0x9c,                               // 0c: pushfq
        0x5a,                               // 0d: pop rdx
        0x41, 0x5c,                         // 0e: pop r12
    ];
    let mut c = case(code);
    let rsp0 = MEM_BASE + 0x400;
    c.gpr[0] = 0xfeed_face_0000_0000; // rax (overwritten to 0x18)
    c.gpr[1] = 0x1111_2222_3333_4444; // rcx (copied to r10, then overwritten with next_rip)
    c.gpr[2] = 0x2222_3333_4444_5555; // rdx
    c.gpr[3] = 0x3333_4444_5555_6666; // rbx
    c.gpr[4] = rsp0; // rsp
    c.gpr[5] = 0x5555_6666_7777_8888; // rbp
    c.gpr[6] = 0x6666_7777_8888_9999; // rsi
    c.gpr[7] = 0x7777_8888_9999_aaaa; // rdi
    c.gpr[8] = 0x8888_9999_aaaa_bbbb; // r8
    c.gpr[9] = 0x9999_aaaa_bbbb_cccc; // r9
    c.gpr[10] = 0xaaaa_bbbb_cccc_dddd; // r10 (overwritten from rcx)
    c.gpr[11] = 0xdead_beef_cafe_babe; // r11 (overwritten with RFLAGS)
    c.gpr[12] = 0xcccc_dddd_eeee_ffff; // r12
    // CF(0) | bit1(1) | PF(2) | ZF(6) | SF(7) | DF(10) | NT(14) | ID(21)
    let init_rflags = 0x20_44c7;
    c.rflags = init_rflags;

    let (stop, st) = run_stop(&mut f, &c);
    let next_ip = CODE_BASE + 0x0a;
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Syscall, rip } if rip == next_ip),
        "{stop:?}"
    );
    let expected_rflags = init_rflags | 0x202;
    assert_eq!(st.gpr[0], 0x18, "rax");
    assert_eq!(st.gpr[1], next_ip, "rcx = next_rip");
    assert_eq!(st.gpr[11], expected_rflags, "r11 = packed RFLAGS");
    assert_eq!(st.rflags | 0x200, expected_rflags, "CpuState RFLAGS");
    assert_eq!(st.gpr[10], c.gpr[1], "r10 = original rcx");
    for r in [2, 3, 4, 5, 6, 7, 8, 9, 12] {
        assert_eq!(st.gpr[r], c.gpr[r], "gpr[{r}] preserved");
    }

    // Simulate syscall handler returning STATUS_SUCCESS in rax and resuming at rip (`41 51 9c ...`).
    let end = CODE_BASE + code.len() as u64;
    let fetch = slice_fetch(CODE_BASE, code);
    let (mem_lo, mem_hi) = {
        let m = f.mem.as_ref().unwrap();
        (m.base, m.base + m.len as u64)
    };
    let (jit_lo, jit_hi) = f.cache.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: f.cache.glue().trap,
        index: f.cache.index(),
        mem_lo,
        mem_hi,
        smc: &*f.cache,
    });
    let t = f.thread.as_mut().unwrap();
    assert_eq!(t.state.rip, next_ip);
    t.state.gpr[0] = 0; // NTSTATUS = STATUS_SUCCESS
    t.state.fuel = FUEL;
    let stop2 = f.cache.run(t, &fetch, Some(end));
    drop(_armed);
    assert!(matches!(stop2, Stop::Done), "{stop2:?}");
    let t = f.thread.as_ref().unwrap();
    assert_eq!(t.state.gpr[0], 0, "syscall return value in rax");
    assert_eq!(t.state.gpr[4], rsp0, "rsp balanced after push/pop");
    assert_eq!(t.state.gpr[2], expected_rflags, "pushfq matched r11");
    assert_eq!(t.state.gpr[12], c.gpr[9], "push r9 / pop r12");
    // Verify the two pushes actually wrote to the guest stack slots.
    let mem = f.mem.as_ref().unwrap().bytes();
    let pushed_r9 = u64::from_le_bytes(mem[0x3f8..0x400].try_into().unwrap());
    let pushed_fl = u64::from_le_bytes(mem[0x3f0..0x3f8].try_into().unwrap());
    assert_eq!(pushed_r9, c.gpr[9]);
    assert_eq!(pushed_fl, expected_rflags);

    // 2. Live flags computed inside the region + DF + x87 cache flush before SYSCALL,
    //    including inside a forward conditional branch (DAG).
    #[rustfmt::skip]
    let code2: &[u8] = &[
        0x48, 0x85, 0xc0,                   // 00: test rax, rax
        0x74, 0x02,                         // 03: jz +2 (to 0x07)
        0x90, 0x90,                         // 05: nop; nop
        0xd9, 0xe8,                         // 07: fld1
        0xd9, 0xe8,                         // 09: fld1
        0xde, 0xc1,                         // 0b: faddp st(1), st(0) -> ST(0) = 2.0
        0xfd,                               // 0d: std (DF = 1)
        0x48, 0x83, 0xe8, 0x01,             // 0e: sub rax, 1 (0 - 1 = -1: CF=1,PF=1,AF=1,SF=1,ZF=0,OF=0)
        0x0f, 0x05,                         // 12: syscall (next_ip = +0x14)
        0x90,                               // 14: nop
    ];
    let mut c2 = case(code2);
    c2.gpr[0] = 0;
    c2.rflags = 0x20_0002; // ID=1, bit1=1, DF=0
    let (stop, st) = run_stop(&mut f, &c2);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Syscall, rip } if rip == CODE_BASE + 0x14),
        "{stop:?}"
    );
    // Expected flags: CF(0)=1, bit1=1, PF(2)=1, AF(4)=1, SF(7)=1, IF(9)=1, DF(10)=1, ID(21)=1.
    let want_rflags =
        (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 21);
    assert_eq!(st.gpr[0], u64::MAX);
    assert_eq!(st.gpr[1], CODE_BASE + 0x14, "rcx = next_rip");
    assert_eq!(st.gpr[11], want_rflags, "r11 = live RFLAGS after sub + std");
    assert_eq!(st.rflags | 0x200, want_rflags, "CpuState flags match r11");
    // Verify x87 cache was flushed before trapping: TOP = 7, ST(0) = 2.0.
    let raw = &f.thread.as_ref().unwrap().state;
    let top = ((raw.x87_fsw >> 11) & 7) as usize;
    assert_eq!(top, 7, "x87 TOP flushed");
    assert_eq!(raw.x87_st[top], 2.0f64.to_bits(), "x87 ST(0) = 2.0 flushed");
}

/// `relax_vector_tso` (x87/SSE scalar data as `ldr s/d`/`str s/d`) and
/// `relax_memcpy_tso` (plain `rep movs`/`stos`) change ordering only: results
/// match `Strict` bit for bit (NaN payloads, -0, subnormals), and a fault on a
/// relaxed FP access stays exact (`I3`: x87 stack and XMM as before it).
#[test]
fn relaxed_fp_and_rep_string_match_strict_and_fault_exactly() {
    use armor_core::policy::Policy;
    let opts = |relax: bool| Options {
        policy: if relax {
            Policy::Proven
        } else {
            Policy::Strict
        },
        relax_vector_tso: relax,
        relax_memcpy_tso: relax,
        ..Options::default()
    };
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xdb, 0xe3,                   // fninit
        0xdd, 0x03,                   // fld qword [rbx]
        0xdc, 0x4b, 0x08,             // fmul qword [rbx+8]
        0xd8, 0x43, 0x10,             // fadd dword [rbx+0x10]
        0xdd, 0x53, 0x20,             // fst qword [rbx+0x20]
        0xd9, 0x5b, 0x28,             // fstp dword [rbx+0x28]
        0xd9, 0x43, 0x14,             // fld dword [rbx+0x14]
        0xdd, 0x5b, 0x48,             // fstp qword [rbx+0x48]
        0xf3, 0x0f, 0x10, 0x43, 0x10, // movss xmm0, [rbx+0x10]
        0xf3, 0x0f, 0x59, 0x43, 0x14, // mulss xmm0, [rbx+0x14]
        0xf3, 0x0f, 0x11, 0x43, 0x30, // movss [rbx+0x30], xmm0
        0xf2, 0x0f, 0x10, 0x0b,       // movsd xmm1, [rbx]
        0xf2, 0x0f, 0x58, 0x4b, 0x08, // addsd xmm1, [rbx+8]
        0xf2, 0x0f, 0x11, 0x4b, 0x38, // movsd [rbx+0x38], xmm1
        0x66, 0x0f, 0xd6, 0x4b, 0x40, // movq [rbx+0x40], xmm1
        0x48, 0x89, 0xde,             // mov rsi, rbx
        0x48, 0x8d, 0xbb, 0x00, 0x01, 0x00, 0x00, // lea rdi, [rbx+0x100]
        0xb9, 0x53, 0x00, 0x00, 0x00, // mov ecx, 0x53
        0xf3, 0xa4,                   // rep movsb
        0x48, 0x8d, 0xbb, 0x00, 0x02, 0x00, 0x00, // lea rdi, [rbx+0x200]
        0xb9, 0x21, 0x00, 0x00, 0x00, // mov ecx, 0x21
        0xf3, 0x48, 0xab,             // rep stosq
    ];
    let vals: &[(f64, f64, f32, f32)] = &[
        (1.5, -2.25, 0.125, 3.0),
        (-0.0, 1e-310, f32::from_bits(1), -0.0),
        (
            f64::from_bits(0x7ff8_0000_0000_1234),
            f64::INFINITY,
            f32::NAN,
            1e-40,
        ),
        (f64::MAX, 2.0, f32::MAX, 2.0),
    ];
    let run = |relax: bool, c: &Case| {
        let (_g, mut f) = armor_with(opts(relax));
        let (stop, st) = run_stop(&mut f, c);
        let raw = &f.thread.as_ref().unwrap().state;
        (stop, st, raw.x87_fsw, raw.x87_st)
    };
    for &(a, b, x, y) in vals {
        let mut c = case(code);
        c.gpr[RBX] = MEM_BASE + 0x400;
        c.gpr[RAX] = 0x0123_4567_89ab_cdef;
        c.mem[0x400..0x408].copy_from_slice(&a.to_bits().to_le_bytes());
        c.mem[0x408..0x410].copy_from_slice(&b.to_bits().to_le_bytes());
        c.mem[0x410..0x414].copy_from_slice(&x.to_bits().to_le_bytes());
        c.mem[0x414..0x418].copy_from_slice(&y.to_bits().to_le_bytes());
        let strict = run(false, &c);
        let relaxed = run(true, &c);
        assert_eq!(strict.0, Stop::Done);
        assert_eq!(strict, relaxed, "inputs {a:e} {b:e} {x:e} {y:e}");
        assert_eq!(&relaxed.1.mem[0x500..0x553], &relaxed.1.mem[0x400..0x453]);
    }

    // Faulting relaxed FP accesses (rcx = unmapped page 0): exact rip, nothing committed.
    #[rustfmt::skip]
    let faults: &[(&[u8], u64)] = &[
        (&[0xdb, 0xe3, 0xdd, 0x03, 0xdd, 0x19], 4),             // fninit; fld qword [rbx]; fstp qword [rcx]
        (&[0xdb, 0xe3, 0xdd, 0x03, 0xd9, 0x19], 4),             // ...; fstp dword [rcx]
        (&[0xdb, 0xe3, 0xdd, 0x03, 0xdc, 0x01], 4),             // ...; fadd qword [rcx]
        (&[0xdb, 0xe3, 0xdd, 0x03, 0xd8, 0x01], 4),             // ...; fadd dword [rcx]
        (&[0xf3, 0x0f, 0x10, 0x03, 0xf3, 0x0f, 0x10, 0x09], 4), // movss xmm0, [rbx]; movss xmm1, [rcx]
        (&[0xf3, 0x0f, 0x10, 0x03, 0xf3, 0x0f, 0x11, 0x01], 4), // movss xmm0, [rbx]; movss [rcx], xmm0
        (&[0xf2, 0x0f, 0x10, 0x03, 0xf2, 0x0f, 0x59, 0x01], 4), // movsd xmm0, [rbx]; mulsd xmm0, [rcx]
    ];
    for &(code, at) in faults {
        let mut c = case(code);
        c.gpr[RBX] = MEM_BASE + 0x400;
        c.gpr[RCX] = 0x10;
        c.xmm[1] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        c.mem[0x400..0x408].copy_from_slice(&3.5f64.to_bits().to_le_bytes());
        let strict = run(false, &c);
        let relaxed = run(true, &c);
        assert_eq!(
            relaxed.0,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE + at,
            },
            "{code:02x?}"
        );
        assert_eq!(strict, relaxed, "{code:02x?}");
    }
}

/// `relax_stack_tso` (`ARMOR_STACK_TSO=0`: RSP-based operands and
/// `push`/`pop`/`call`/`ret` as plain `ldr`/`str`) changes ordering only:
/// results match `Strict` exactly, and a fault on a relaxed stack access
/// stays exact (`I3`: RSP and memory as before the instruction).
#[test]
fn relaxed_stack_matches_strict_and_faults_exactly() {
    use armor_core::policy::Policy;
    let opts = |relax: bool| Options {
        policy: if relax {
            Policy::Proven
        } else {
            Policy::Strict
        },
        relax_stack_tso: relax,
        ..Options::default()
    };
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x50,                               // 0x00: push rax
        0x53,                               // 0x01: push rbx
        0x48, 0x8b, 0x4c, 0x24, 0x08,       // 0x02: mov rcx, [rsp+8]
        0x48, 0x89, 0x0c, 0x24,             // 0x07: mov [rsp], rcx
        0x48, 0x83, 0x44, 0x24, 0x08, 0x05, // 0x0b: add qword [rsp+8], 5
        0xe8, 0x04, 0x00, 0x00, 0x00,       // 0x11: call 0x1a
        0x5a,                               // 0x16: pop rdx
        0x5e,                               // 0x17: pop rsi
        0xeb, 0x04,                         // 0x18: jmp 0x1e
        0x48, 0x89, 0x23,                   // 0x1a: mov [rbx], rsp
        0xc3,                               // 0x1d: ret
        0x48, 0x89, 0x53, 0x08,             // 0x1e: mov [rbx+8], rdx
        0x48, 0x89, 0x73, 0x10,             // 0x22: mov [rbx+16], rsi
        0xf0, 0x48, 0x83, 0x04, 0x24, 0x07, // 0x26: lock add qword [rsp], 7
    ];
    let run = |relax: bool, c: &Case| {
        let (_g, mut f) = armor_with(opts(relax));
        run_stop(&mut f, c)
    };
    let mut c = case(code);
    c.gpr[RBX] = MEM_BASE + 0x400;
    c.gpr[RAX] = 0x0123_4567_89ab_cdef;
    let strict = run(false, &c);
    let relaxed = run(true, &c);
    assert_eq!(strict.0, Stop::Done);
    assert_eq!(strict, relaxed);
    assert_eq!(
        relaxed.1.gpr[2], 0x0123_4567_89ab_cdef,
        "rdx: the copied rax slot"
    );
    assert_eq!(relaxed.1.gpr[6], 0x0123_4567_89ab_cdef + 5, "rsi: rax + 5");

    // A faulting relaxed push/pop/call: exact rip, RSP untouched.
    for (code, at) in [
        (&[0x90, 0x50][..], 1u64),                      // nop; push rax
        (&[0x90, 0x5a][..], 1),                         // nop; pop rdx
        (&[0x90, 0xe8, 0x00, 0x00, 0x00, 0x00][..], 1), // nop; call +0
        (&[0x90, 0x48, 0x8b, 0x44, 0x24, 0x08][..], 1), // nop; mov rax, [rsp+8]
    ] {
        let mut c = case(code);
        c.gpr[4] = 0x18;
        let strict = run(false, &c);
        let relaxed = run(true, &c);
        assert_eq!(
            relaxed.0,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE + at,
            },
            "{code:02x?}"
        );
        assert_eq!(relaxed.1.gpr[4], 0x18, "{code:02x?}");
        assert_eq!(strict, relaxed, "{code:02x?}");
    }
}

/// `ARMOR_SAMPLE_RIP`: a `rt::SAMPLE` poll bit is served at the next poll
/// with the exact guest RIP (its page lands in the sampler table) and
/// cleared, and the guest result does not change.
#[test]
fn sample_poll_bit_records_the_guest_page_and_clears() {
    use armor_runtime::sampler;
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xb9, 0x40, 0x00, 0x00, 0x00, // mov ecx, 64
        0x48, 0xff, 0xc0,             // inc rax
        0xff, 0xc9,                   // dec ecx
        0x75, 0xf9,                   // jnz inc   (back-edge: polls)
    ];
    let (_g, mut f) = armor();
    let c = case(code);
    let st: *mut CpuState = &mut *f.thread.as_mut().unwrap().state;
    // SAFETY: this executor's registered thread state.
    unsafe { rt::word(st, rt::W_POLL).fetch_or(rt::SAMPLE, std::sync::atomic::Ordering::AcqRel) };
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    assert_eq!(s.gpr[RAX], 64);
    // SAFETY: as above.
    let poll = unsafe { rt::word(st, rt::W_POLL).load(std::sync::atomic::Ordering::Acquire) };
    assert_eq!(poll & rt::SAMPLE, 0, "served and cleared");
    let page = CODE_BASE & !0xfff;
    let sum = sampler::summary(
        |a| {
            Some(sampler::Region {
                start: a & !0xfff,
                end: (a & !0xfff) + 0x1000,
                alloc: a & !0xfff,
            })
        },
        |b| Some(format!("{b:#x}")),
    );
    let here = format!("{page:#x}");
    assert!(
        sum.modules.iter().any(|m| m.0 == here && m.1 >= 1),
        "{sum:?}"
    );
}

/// `bug:x87-fxch-tag`: `FXCH` with empty operand(s) must replace empty slot(s)
/// with QNaN indefinite, mark both slots valid, and set `FSW.IE | FSW.SF` (`0x0041`)
/// with `C1 = 0` (`ASM/FEX_bugs/fxch_tag_word.asm`).
#[test]
fn x87_fxch_empty_slot_marks_valid_qnan_and_ie() {
    const RDI: usize = 7;
    const QNAN_F80: (u64, u16) = (0xc000_0000_0000_0000, 0xffff);
    let fx_st = |mem: &[u8], off: usize, k: usize| -> (u64, u16) {
        let base = off + 32 + 16 * k;
        let lo = u64::from_le_bytes(mem[base..base + 8].try_into().unwrap());
        let hi = u16::from_le_bytes(mem[base + 8..base + 10].try_into().unwrap());
        (lo, hi)
    };
    let (_g, mut f) = armor();

    // Case 1: both ST(0) and ST(1) empty -> fxsave abridged FTW == 0x03.
    #[rustfmt::skip]
    let both_empty: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xc9,       // fxch st1
        0x0f, 0xae, 0x07, // fxsave [rdi]
        0xdf, 0xe0,       // fnstsw ax
    ];
    let mut c = case(both_empty);
    c.gpr[RDI] = MEM_BASE + 0x400;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    assert_eq!(s.mem[0x404], 0x03, "both slots must become valid");
    assert_eq!(s.gpr[RAX] & 0x0241, 0x0041, "IE=1, SF=1, C1=0");
    assert_eq!(fx_st(&s.mem, 0x400, 0), QNAN_F80);
    assert_eq!(fx_st(&s.mem, 0x400, 1), QNAN_F80);

    // Case 2: ST(0) valid (phys 7 = 1.0), ST(1) empty (phys 0) -> abridged FTW == 0x81.
    #[rustfmt::skip]
    let one_empty: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xe8,       // fld1       (TOP=7, ST(0)=1.0)
        0xd9, 0xc9,       // fxch st1   (ST(0)=QNaN, ST(1)=1.0)
        0x0f, 0xae, 0x07, // fxsave [rdi]
        0xdf, 0xe0,       // fnstsw ax
    ];
    let mut c = case(one_empty);
    c.gpr[RDI] = MEM_BASE + 0x400;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    assert_eq!(s.mem[0x404], 0x81, "phys 7 and phys 0 must both be valid");
    assert_eq!(s.gpr[RAX] & 0x0241, 0x0041, "IE=1, SF=1, C1=0");
    assert_eq!(fx_st(&s.mem, 0x400, 0), QNAN_F80);
    assert_eq!(fx_st(&s.mem, 0x400, 1), (0x8000_0000_0000_0000, 0x3fff));

    // Case 3: `fxch st0` when empty -> phys 0 valid with QNaN and IE|SF set.
    #[rustfmt::skip]
    let self_empty: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xc8,       // fxch st0
        0x0f, 0xae, 0x07, // fxsave [rdi]
        0xdf, 0xe0,       // fnstsw ax
    ];
    let mut c = case(self_empty);
    c.gpr[RDI] = MEM_BASE + 0x400;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    assert_eq!(s.mem[0x404], 0x01);
    assert_eq!(s.gpr[RAX] & 0x0241, 0x0041);
    assert_eq!(fx_st(&s.mem, 0x400, 0), QNAN_F80);

    // Case 4: both slots valid -> normal swap, IE=0, SF=0.
    #[rustfmt::skip]
    let both_valid: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xe8,       // fld1 (ST(1) after fldz)
        0xd9, 0xee,       // fldz (ST(0) before fxch)
        0xd9, 0xc9,       // fxch st1 -> ST(0)=1.0, ST(1)=0.0
        0x0f, 0xae, 0x07, // fxsave [rdi]
        0xdf, 0xe0,       // fnstsw ax
    ];
    let mut c = case(both_valid);
    c.gpr[RDI] = MEM_BASE + 0x400;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    assert_eq!(s.gpr[RAX] & 0x0041, 0);
    assert_eq!(fx_st(&s.mem, 0x400, 0), (0x8000_0000_0000_0000, 0x3fff));
    assert_eq!(fx_st(&s.mem, 0x400, 1), (0, 0));
}

/// `bug:x87-ie-flag`: sticky `FSW.IE` (bit 0) across invalid x87 arithmetic,
/// transcendentals, `FIST*` overflow/NaN, signaling vs quiet compares,
/// sticky preservation across non-clearing ops, and SSE/x87 `FPSR.IOC` isolation.
#[test]
fn x87_fsw_ie_invalid_ops_sticky_and_sse_isolation() {
    const RDX: usize = 2;
    const RSI: usize = 6;
    const RDI: usize = 7;
    for opts in [
        Options::default(),
        Options {
            features: armor_core::Features::BASELINE,
            ..Options::default()
        },
    ] {
        let (_g, mut f) = armor_with(opts);

        // Arithmetic & transcendental invalid ops: each leaves `RAX & 1 == 1`.
        let invalid_cases: &[(&str, &[u8])] = &[
            (
                "0/0",
                &[0xdb, 0xe3, 0xd9, 0xee, 0xd9, 0xee, 0xde, 0xf9, 0xdf, 0xe0],
            ),
            (
                "inf-inf",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xc0, 0xde, 0xe9, 0xdf,
                    0xe0,
                ],
            ),
            (
                "inf+(-inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xc0, 0xd9, 0xe0, 0xde,
                    0xc1, 0xdf, 0xe0,
                ],
            ),
            (
                "0*inf",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xee, 0xde, 0xc9, 0xdf,
                    0xe0,
                ],
            ),
            (
                "sqrt(-1)",
                &[0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xe0, 0xd9, 0xfa, 0xdf, 0xe0],
            ),
            (
                "fscale(0,+inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xee, 0xd9, 0xfd, 0xdf,
                    0xe0,
                ],
            ),
            (
                "fscale(+inf,-inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xe0, 0xd9, 0xc0, 0xd9,
                    0xe0, 0xd9, 0xfd, 0xdf, 0xe0,
                ],
            ),
            (
                "fsin(+inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xfe, 0xdf, 0xe0,
                ],
            ),
            (
                "fsin(-inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xe0, 0xd9, 0xfe, 0xdf,
                    0xe0,
                ],
            ),
            (
                "fcos(+inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xff, 0xdf, 0xe0,
                ],
            ),
            (
                "fsincos(+inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xfb, 0xdf, 0xe0,
                ],
            ),
            (
                "fptan(+inf)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0xf2, 0xdf, 0xe0,
                ],
            ),
            (
                "fprem(1,0)",
                &[0xdb, 0xe3, 0xd9, 0xee, 0xd9, 0xe8, 0xd9, 0xf8, 0xdf, 0xe0],
            ),
            (
                "fprem1(1,0)",
                &[0xdb, 0xe3, 0xd9, 0xee, 0xd9, 0xe8, 0xd9, 0xf5, 0xdf, 0xe0],
            ),
            (
                "fyl2x(1,-1)",
                &[
                    0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xe8, 0xd9, 0xe0, 0xd9, 0xf1, 0xdf, 0xe0,
                ],
            ),
        ];
        for (name, code) in invalid_cases {
            let (stop, s) = run_stop(&mut f, &case(code));
            assert_eq!(stop, Stop::Done, "{name}");
            assert_eq!(s.gpr[RAX] & 1, 1, "{name}: FSW.IE must be 1");
        }

        // FISTP 16/32/64-bit overflow & NaN + in-range boundary checks.
        let fist_cases: &[(&str, f64, &[u8], u64, u64)] = &[
            (
                "fistp16_ovf",
                (1u64 << 30) as f64,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdf, 0x1f, 0xdf, 0xe0],
                0x8000,
                1,
            ),
            (
                "fistp16_nan",
                f64::NAN,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdf, 0x1f, 0xdf, 0xe0],
                0x8000,
                1,
            ),
            (
                "fistp16_max",
                32767.0,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdf, 0x1f, 0xdf, 0xe0],
                32767,
                0,
            ),
            (
                "fistp16_min",
                -32768.0,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdf, 0x1f, 0xdf, 0xe0],
                0x8000,
                0,
            ),
            (
                "fistp32_ovf",
                (1u64 << 50) as f64,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdb, 0x1f, 0xdf, 0xe0],
                0x8000_0000,
                1,
            ),
            (
                "fistp32_nan",
                f64::NAN,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdb, 0x1f, 0xdf, 0xe0],
                0x8000_0000,
                1,
            ),
            (
                "fistp64_ovf",
                2.0f64.powi(75),
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdf, 0x3f, 0xdf, 0xe0],
                0x8000_0000_0000_0000,
                1,
            ),
            (
                "fistp64_nan",
                f64::NAN,
                &[0xdb, 0xe3, 0xdd, 0x06, 0xdf, 0x3f, 0xdf, 0xe0],
                0x8000_0000_0000_0000,
                1,
            ),
        ];
        for (name, val, code, want_mem, want_ie) in fist_cases {
            let mut c = case(code);
            c.gpr[RSI] = MEM_BASE + 0x200;
            c.gpr[RDI] = MEM_BASE + 0x300;
            c.mem[0x200..0x208].copy_from_slice(&val.to_bits().to_le_bytes());
            let (stop, s) = run_stop(&mut f, &c);
            assert_eq!(stop, Stop::Done, "{name}");
            assert_eq!(s.gpr[RAX] & 1, *want_ie, "{name}: FSW.IE");
            let got_mem = if name.starts_with("fistp16") {
                u64::from(u16::from_le_bytes(s.mem[0x300..0x302].try_into().unwrap()))
            } else if name.starts_with("fistp32") {
                u64::from(u32::from_le_bytes(s.mem[0x300..0x304].try_into().unwrap()))
            } else {
                u64::from_le_bytes(s.mem[0x300..0x308].try_into().unwrap())
            };
            assert_eq!(got_mem, *want_mem, "{name}: stored integer");
        }

        // Signaling (`fcom`, `fcomi`, `ftst`) vs quiet (`fucom`, `fucomi`) compares on QNaN.
        let cmp_cases: &[(&str, &[u8], u64)] = &[
            (
                "fcom_qnan",
                &[0xdb, 0xe3, 0xd9, 0xe8, 0xdd, 0x06, 0xd8, 0xd1, 0xdf, 0xe0],
                1,
            ),
            (
                "fcomi_qnan",
                &[0xdb, 0xe3, 0xd9, 0xe8, 0xdd, 0x06, 0xdb, 0xf1, 0xdf, 0xe0],
                1,
            ),
            (
                "ftst_qnan",
                &[0xdb, 0xe3, 0xdd, 0x06, 0xd9, 0xe4, 0xdf, 0xe0],
                1,
            ),
            (
                "fucom_qnan",
                &[0xdb, 0xe3, 0xd9, 0xe8, 0xdd, 0x06, 0xdd, 0xe1, 0xdf, 0xe0],
                0,
            ),
            (
                "fucomi_qnan",
                &[0xdb, 0xe3, 0xd9, 0xe8, 0xdd, 0x06, 0xdb, 0xe9, 0xdf, 0xe0],
                0,
            ),
        ];
        for (name, code, want_ie) in cmp_cases {
            let mut c = case(code);
            c.gpr[RSI] = MEM_BASE + 0x200;
            c.mem[0x200..0x208].copy_from_slice(&0x7ff8_0000_0000_0000u64.to_le_bytes());
            let (stop, s) = run_stop(&mut f, &c);
            assert_eq!(stop, Stop::Done, "{name}");
            assert_eq!(s.gpr[RAX] & 1, *want_ie, "{name}: FSW.IE");
        }

        // Sticky FSW.IE across fcomi, ftst, fist, cleared only by fnclex (`x87_IE_sticky.asm` + `DB_E2.asm`).
        #[rustfmt::skip]
        let sticky: &[u8] = &[
            0xdb, 0xe3,             // fninit
            0xd9, 0xee, 0xd9, 0xee, // fldz; fldz
            0xd8, 0xf1,             // fdiv st0, st1 (IE=1)
            0xd9, 0xee, 0xd9, 0xe8, // fldz; fld1
            0xdb, 0xf1,             // fcomi st1     (valid compare; IE stays 1)
            0xdf, 0xe0,             // fnstsw ax
            0x48, 0x89, 0xc3,       // mov rbx, rax
            0xd9, 0xe4,             // ftst          (valid test; IE stays 1)
            0xdf, 0xe0,             // fnstsw ax
            0x48, 0x89, 0xc1,       // mov rcx, rax
            0xdf, 0x17,             // fist word [rdi] (valid store; IE stays 1)
            0xdf, 0xe0,             // fnstsw ax
            0x48, 0x89, 0xc2,       // mov rdx, rax
            0xdb, 0xe2,             // fnclex        (clears IE)
            0xdf, 0xe0,             // fnstsw ax
        ];
        let mut c = case(sticky);
        c.gpr[RDI] = MEM_BASE + 0x300;
        let (stop, s) = run_stop(&mut f, &c);
        assert_eq!(stop, Stop::Done);
        assert_eq!(s.gpr[RBX] & 1, 1, "IE sticky across fcomi");
        assert_eq!(s.gpr[RCX] & 1, 1, "IE sticky across ftst");
        assert_eq!(s.gpr[RDX] & 1, 1, "IE sticky across fist");
        assert_eq!(s.gpr[RAX] & 1, 0, "fnclex clears IE");

        // SSE/x87 IOC isolation:
        // 1) SSE 0/0 -> valid x87 -> MXCSR.IE=1, FSW.IE=0.
        #[rustfmt::skip]
        let sse_then_ok_x87: &[u8] = &[
            0x66, 0x0f, 0xef, 0xc0, // pxor xmm0, xmm0
            0xf2, 0x0f, 0x5e, 0xc0, // divsd xmm0, xmm0 (MXCSR.IE=1)
            0xdb, 0xe3,             // fninit
            0xd9, 0xe8, 0xd9, 0xe8, // fld1; fld1
            0xde, 0xc1,             // faddp
            0xdf, 0xe0,             // fnstsw ax
            0x0f, 0xae, 0x1f,       // stmxcsr [rdi]
        ];
        let mut c = case(sse_then_ok_x87);
        c.gpr[RDI] = MEM_BASE + 0x300;
        let (stop, s) = run_stop(&mut f, &c);
        assert_eq!(stop, Stop::Done);
        let mxcsr = u32::from_le_bytes(s.mem[0x300..0x304].try_into().unwrap());
        assert_eq!(s.gpr[RAX] & 1, 0, "SSE IOC must not leak into FSW.IE");
        assert_eq!(mxcsr & 1, 1, "MXCSR.IE must survive x87 sequence");

        // 2) Invalid x87 -> valid SSE -> FSW.IE=1, MXCSR.IE=0.
        #[rustfmt::skip]
        let bad_x87_then_ok_sse: &[u8] = &[
            0xdb, 0xe3,             // fninit
            0xd9, 0xee, 0xd9, 0xee, // fldz; fldz
            0xde, 0xf9,             // fdivp (FSW.IE=1)
            0xf2, 0x0f, 0x58, 0xc1, // addsd xmm0, xmm1 (valid SSE)
            0x0f, 0xae, 0x1f,       // stmxcsr [rdi]
            0xdf, 0xe0,             // fnstsw ax
        ];
        let mut c = case(bad_x87_then_ok_sse);
        c.gpr[RDI] = MEM_BASE + 0x300;
        let (stop, s) = run_stop(&mut f, &c);
        assert_eq!(stop, Stop::Done);
        let mxcsr = u32::from_le_bytes(s.mem[0x300..0x304].try_into().unwrap());
        assert_eq!(s.gpr[RAX] & 1, 1, "FSW.IE must survive valid SSE");
        assert_eq!(mxcsr & 1, 0, "x87 IOC must not leak into MXCSR.IE");

        // 3) Invalid SSE -> invalid x87 -> BOTH MXCSR.IE=1 and FSW.IE=1.
        #[rustfmt::skip]
        let both_bad: &[u8] = &[
            0x66, 0x0f, 0xef, 0xc0, // pxor xmm0, xmm0
            0xf2, 0x0f, 0x5e, 0xc0, // divsd xmm0, xmm0 (MXCSR.IE=1)
            0xdb, 0xe3,             // fninit
            0xd9, 0xee, 0xd9, 0xee, // fldz; fldz
            0xde, 0xf9,             // fdivp (FSW.IE=1)
            0xdf, 0xe0,             // fnstsw ax
            0x0f, 0xae, 0x1f,       // stmxcsr [rdi]
        ];
        let mut c = case(both_bad);
        c.gpr[RDI] = MEM_BASE + 0x300;
        let (stop, s) = run_stop(&mut f, &c);
        assert_eq!(stop, Stop::Done);
        let mxcsr = u32::from_le_bytes(s.mem[0x300..0x304].try_into().unwrap());
        assert_eq!(s.gpr[RAX] & 1, 1, "FSW.IE must be 1");
        assert_eq!(mxcsr & 1, 1, "MXCSR.IE must remain 1");
    }
}

/// `bug:x87-mmx-tag`: MMX write sets all tags valid (`FTW = 0x0000`) and stores
/// `0xFFFF` in the upper 16 bits of 80-bit slots on `FNSAVE`/`FXSAVE`, while reading
/// an x87-written slot through MMX yields its 80-bit significand (`X87MMXInteraction.asm`).
#[test]
fn x87_mmx_interaction_fnsave_fxsave_tags_and_upper16() {
    const RSI: usize = 6;
    const RDI: usize = 7;
    let (_g, mut f) = armor();

    // `finit; fld1; fldpi; movq mm5, mm7; fnsave [rdi]`
    // Note: in Armor's 64-bit f64 model, `fldpi` has f64->f80 significand `pi_lo`.
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x9b, 0xdb, 0xe3, // finit
        0xd9, 0xe8,       // fld1  -> phys 7 = 1.0
        0xd9, 0xeb,       // fldpi -> phys 6 = pi (TOP=6)
        0x0f, 0x6f, 0xef, // movq mm5, mm7 -> TOP=0, FTW=0x0000, mm5 = f80_lo(phys 7 = 1.0)
        0xdd, 0x37,       // fnsave [rdi]
    ];
    let mut c = case(code);
    c.gpr[RDI] = MEM_BASE + 0x400;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    let fsw = u16::from_le_bytes(s.mem[0x404..0x406].try_into().unwrap());
    let ftw = u16::from_le_bytes(s.mem[0x408..0x40a].try_into().unwrap());
    assert_eq!((fsw >> 11) & 7, 0, "MMX write zeroes TOP");
    assert_eq!(
        ftw, 0x0000,
        "MMX write makes all FNSAVE tags valid (0x0000)"
    );
    let slot = |k: usize| -> (u64, u16) {
        let base = 0x400 + 28 + 10 * k;
        let lo = u64::from_le_bytes(s.mem[base..base + 8].try_into().unwrap());
        let hi = u16::from_le_bytes(s.mem[base + 8..base + 10].try_into().unwrap());
        (lo, hi)
    };
    let (pi_lo, pi_hi) = armor_core::x87::f64_to_f80(core::f64::consts::PI.to_bits());
    assert_eq!(slot(7), (0x8000_0000_0000_0000, 0x3fff), "st7 = 1.0");
    assert_eq!(slot(6), (pi_lo, pi_hi), "st6 = pi");
    assert_eq!(
        slot(5),
        (0x8000_0000_0000_0000, 0xffff),
        "mm5 copied st7 significand and FNSAVE stored upper-16 = 0xFFFF"
    );

    // Same with `movq mm5, mm6` (pi significand) + `fxsave [rdi]`, then `emms; fxsave [rsi]`.
    #[rustfmt::skip]
    let fx_code: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xe8,       // fld1  -> phys 7
        0xd9, 0xeb,       // fldpi -> phys 6
        0x0f, 0x6f, 0xee, // movq mm5, mm6
        0x0f, 0xae, 0x07, // fxsave [rdi]
        0x0f, 0x77,       // emms
        0x0f, 0xae, 0x06, // fxsave [rsi]
    ];
    let mut c = case(fx_code);
    c.gpr[RDI] = MEM_BASE + 0x400;
    c.gpr[RSI] = MEM_BASE + 0x600;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    assert_eq!(
        s.mem[0x404], 0xff,
        "FXSAVE abridged FTW all-valid after MMX"
    );
    let mm5_lo = u64::from_le_bytes(
        s.mem[0x400 + 32 + 5 * 16..0x400 + 40 + 5 * 16]
            .try_into()
            .unwrap(),
    );
    let mm5_hi = u16::from_le_bytes(
        s.mem[0x400 + 40 + 5 * 16..0x400 + 42 + 5 * 16]
            .try_into()
            .unwrap(),
    );
    assert_eq!((mm5_lo, mm5_hi), (pi_lo, 0xffff));
    assert_eq!(s.mem[0x604], 0x00, "EMMS resets all tags to empty");
}

/// `bug:x87-fip`: 64-bit `FIP` tracks non-control x87 ops, ignores control ops,
/// and round-trips 64-bit FIP through `FXSAVE64`/`FXRSTOR64`.
#[test]
fn x87_fip_tracks_ops_and_roundtrips_fxsave64() {
    const RSI: usize = 6;
    const RDI: usize = 7;
    let (_g, mut f) = armor();
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xdb, 0xe3,             // 0x00: fninit
        0xd9, 0xe8,             // 0x02: fld1
        0xd8, 0xc0,             // 0x04: fadd st0, st0  <-- FIP must record CODE_BASE + 4
        0x9b,                   // 0x06: fwait          (control: must NOT overwrite FIP)
        0xdf, 0xe0,             // 0x07: fnstsw ax      (control: must NOT overwrite FIP)
        0x48, 0x0f, 0xae, 0x07, // 0x09: fxsave64 [rdi]
    ];
    let mut c = case(code);
    c.gpr[RDI] = MEM_BASE + 0x400;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    let saved_fip = u64::from_le_bytes(s.mem[0x408..0x410].try_into().unwrap());
    assert_eq!(saved_fip, CODE_BASE + 4);

    // Patch FIP in FXSAVE64 image, restore with FXRSTOR64, re-save to [rsi].
    #[rustfmt::skip]
    let roundtrip: &[u8] = &[
        0x48, 0x0f, 0xae, 0x07, // fxsave64 [rdi]
        0x48, 0x89, 0x47, 0x08, // mov [rdi+8], rax
        0x48, 0x0f, 0xae, 0x0f, // fxrstor64 [rdi]
        0x48, 0x0f, 0xae, 0x06, // fxsave64 [rsi]
    ];
    let mut c = case(roundtrip);
    c.gpr[RDI] = MEM_BASE + 0x400;
    c.gpr[RSI] = MEM_BASE + 0x600;
    c.gpr[RAX] = 0x0000_1234_5678_9abc;
    let (stop, s) = run_stop(&mut f, &c);
    assert_eq!(stop, Stop::Done);
    let restored_fip = u64::from_le_bytes(s.mem[0x608..0x610].try_into().unwrap());
    assert_eq!(restored_fip, 0x0000_1234_5678_9abc);
}

/// B3 `ST-TSO` verification:
/// 1. Upfront multi-thread detection (`os_thread_count() == Some(2)`) starts in
///    `MT_READY` with 0 ST-TSO compiles and 0 transition flushes (anti-stutter).
/// 2. Single-thread (`os_thread_count() == Some(1)`) compiles `ST-TSO` blocks,
///    never persists them into `.armorcache`, and synchronously flushes them the
///    instant a 2nd thread calls `attach()` while Thread 1 is spinning in an
///    ST-TSO loop — with 0 race failures and 0 mid-run re-flushes.
#[test]
fn st_tso_upfront_mt_and_concurrent_transition_with_disk_exclusion() {
    use armor_core::policy::Policy;
    use armor_runtime::{Cache, Config, Stop, slice_fetch};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AOrd};

    // 1. Upfront MT process (`os_thread_count() == 2`): 0 ST compiles, 0 flushes.
    {
        let os_threads = Arc::new(AtomicUsize::new(2));
        let host = MacHost::with_os_threads(Arc::clone(&os_threads));
        let mut cfg = Config {
            arena_size: 256 << 10,
            arenas: 2,
            l2_log2: 8,
            max_threads: 8,
            smc: false,
            st_tso: true,
            ..Config::default()
        };
        cfg.opts.policy = Policy::Proven;
        cfg.opts.features = armor_runtime::Host::features(&host).to_core();
        let cache = Cache::new(host, cfg).unwrap();
        assert!(!cache.is_single_threaded());
        let mut t = cache.attach().unwrap();
        let code = [0x48, 0x89, 0x03, 0x48, 0x8b, 0x03, 0x90]; // mov [rbx], rax; mov rax, [rbx]; nop
        let mut slot = 0u64;
        t.state.rip = 0x10_0000;
        t.state.gpr[3] = &mut slot as *mut u64 as u64;
        t.state.gpr[0] = 0x55aa;
        t.state.fuel = 10_000;
        let stop = cache.run(&mut t, &slice_fetch(0x10_0000, &code), Some(0x10_0007));
        assert_eq!(stop, Stop::Done);
        assert_eq!(slot, 0x55aa);
        assert_eq!(cache.stats.st_tso_compiles.load(AOrd::Relaxed), 0);
        assert_eq!(cache.stats.st_tso_flushes.load(AOrd::Relaxed), 0);
        cache.detach(t);
    }

    // 2. 1T -> concurrent 2nd thread attach + disk-cache exclusion + monotonic MT.
    let tmp = std::env::temp_dir().join(format!("armor-st-tso-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let os_threads = Arc::new(AtomicUsize::new(1));
    let mut host = MacHost::with_os_threads(Arc::clone(&os_threads));
    host.cache_dir = Some(tmp.clone());
    let mut cfg = Config {
        arena_size: 256 << 10,
        arenas: 2,
        l2_log2: 8,
        max_threads: 8,
        smc: false,
        disk_cache: true,
        st_tso: true,
        ..Config::default()
    };
    cfg.opts.policy = Policy::Proven;
    cfg.opts.in_region_loops = true;
    cfg.opts.features = armor_runtime::Host::features(&host).to_core();
    let cache = Arc::new(Cache::new(host, cfg).unwrap());
    assert!(cache.is_single_threaded());

    // Register a synthetic PE module so `.armorcache` would stage if allowed.
    const MOD_BASE: u64 = 0x20_0000;
    cache.add_pe_hints(armor_runtime::hints::ModuleHints {
        base: MOD_BASE,
        end: MOD_BASE + 0x4000,
        exec_ranges: vec![armor_core::policy::AddrRange::new(
            MOD_BASE,
            MOD_BASE + 0x4000,
        )],
        identity: armor_runtime::hints::PeIdentity {
            image_base: MOD_BASE,
            time_date_stamp: 1,
            size_of_image: 0x4000,
            checksum: 2,
            header_hash: 3,
        },
        ..armor_runtime::hints::ModuleHints::default()
    });

    // Spin loop: mov eax, [rbx]; test eax, eax; jz -7; ret (stop at +7)
    //   8b 03 | 85 c0 | 74 fa | 90
    let spin_code: [u8; 7] = [0x8b, 0x03, 0x85, 0xc0, 0x74, 0xfa, 0x90];
    let flag = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let t1_entered = Arc::new(AtomicBool::new(false));

    let mut t1 = cache.attach().unwrap();
    assert!(cache.is_single_threaded());
    // Compile & run 16 distinct ST-TSO blocks first so we flush a real batch.
    for i in 0..16u64 {
        let pc = MOD_BASE + 0x100 + i * 0x10;
        let blk = [0x48, 0x89, 0x03, 0x48, 0x8b, 0x03];
        let mut cell = 0u64;
        t1.state.rip = pc;
        t1.state.gpr[3] = &mut cell as *mut u64 as u64;
        t1.state.gpr[0] = i + 1;
        t1.state.fuel = 10_000;
        assert_eq!(
            cache.run(&mut t1, &slice_fetch(pc, &blk), Some(pc + 6)),
            Stop::Done
        );
        assert_eq!(cell, i + 1);
    }
    assert!(cache.stats.st_tso_compiles.load(AOrd::Relaxed) >= 16);
    // Verify NEVER persisted to `.armorcache` while ST-TSO!
    cache.save_disk_caches();
    assert_eq!(
        cache.stats.disk_saved.load(AOrd::Relaxed),
        0,
        "ST-TSO blocks must never persist to .armorcache"
    );

    // Now Thread 1 spins in an ST-TSO loop while Thread 2 attaches concurrently!
    let c1 = Arc::clone(&cache);
    let f1 = Arc::clone(&flag);
    let e1 = Arc::clone(&t1_entered);
    let h1 = std::thread::spawn(move || {
        t1.state.rip = MOD_BASE + 0x400;
        t1.state.gpr[3] = Arc::as_ptr(&f1) as u64;
        t1.state.fuel = u64::MAX / 2;
        e1.store(true, AOrd::Release);
        let stop = c1.run(
            &mut t1,
            &slice_fetch(MOD_BASE + 0x400, &spin_code),
            Some(MOD_BASE + 0x407),
        );
        assert_eq!(stop, Stop::Done);
        assert_eq!(t1.state.gpr[0] as u32, 42);
        c1.detach(t1);
    });

    while !t1_entered.load(AOrd::Acquire) {
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(2));
    os_threads.store(2, AOrd::Release);

    // 2nd thread attaches: MUST synchronously flush ST-TSO before returning!
    let mut t2 = cache.attach().unwrap();
    assert!(!cache.is_single_threaded());
    assert_eq!(cache.stats.st_tso_flushes.load(AOrd::Relaxed), 1);
    assert!(cache.stats.st_tso_flushed_blocks.load(AOrd::Relaxed) >= 16);
    let flush_us = cache.stats.st_tso_flush_ns.load(AOrd::Relaxed) / 1_000;
    assert!(
        flush_us < 100_000,
        "ST-TSO transition flush unexpectedly slow: {flush_us} us"
    );

    // Thread 2 runs translated code storing 42 into `flag` to release Thread 1.
    let release_code = [0xc7, 0x03, 42, 0, 0, 0]; // mov dword [rbx], 42
    t2.state.rip = MOD_BASE + 0x500;
    t2.state.gpr[3] = Arc::as_ptr(&flag) as u64;
    t2.state.fuel = 10_000;
    assert_eq!(
        cache.run(
            &mut t2,
            &slice_fetch(MOD_BASE + 0x500, &release_code),
            Some(MOD_BASE + 0x506),
        ),
        Stop::Done
    );
    h1.join().unwrap();
    cache.detach(t2);

    // 3rd thread attach/detach must NOT re-flush (sticky MT_READY).
    let t3 = cache.attach().unwrap();
    assert!(!cache.is_single_threaded());
    assert_eq!(cache.stats.st_tso_flushes.load(AOrd::Relaxed), 1);
    cache.detach(t3);

    // MT-compiled block (`MOD_BASE + 0x500`) CAN now persist to `.armorcache`.
    cache.save_disk_caches();
    assert!(cache.stats.disk_saved.load(AOrd::Relaxed) >= 1);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn counted_chunk_loops_exact_across_boundaries_and_wraparound() {
    let _g = lock();
    // Tests `CountedChunk` preheader clamping (`Ne`, `Ult`, `Ugt`, `Slt`, `Sgt`, 32-bit & 64-bit)
    // across chunk boundaries (`4095`, `4096`, `4097`, `8192`), `rem=0`, non-multiple `rem`,
    // unsigned/signed wraparound boundaries, and post-exit flag preservation!
    let mut opts = Options {
        policy: armor_core::policy::Policy::Proven,
        fuel_poll: false,
        in_region_loops: true,
        ..Options::default()
    };
    opts.features = armor_core::Features::BASELINE;

    let run = |code: &[u8], rcx: u64, rdx: u64, rax: u64| -> (u64, u64, u64) {
        let mut fl = Armor::with_options(opts).unwrap();
        let t = fl.thread.as_mut().unwrap();
        t.state.gpr = [0; 16];
        t.state.gpr[RAX] = rax;
        t.state.gpr[RCX] = rcx;
        t.state.gpr[2] = rdx;
        t.state.gpr[4] = MEM_BASE + 0x1800;
        t.state.rip = CODE_BASE;
        t.state.fuel = u64::MAX / 2;
        let end = CODE_BASE + code.len() as u64;
        assert_eq!(
            fl.cache.run(t, &slice_fetch(CODE_BASE, code), Some(end)),
            Stop::Done
        );
        (t.state.gpr[RAX], t.state.gpr[RCX], t.state.nzcv)
    };

    // 1. 64-bit `Ne` with step +4 (`add rax, rcx; add rcx, 4; cmp rdx, rcx; jne top`)
    #[rustfmt::skip]
    let ne_u64 = [
        0x48, 0x01, 0xc8, // add rax, rcx
        0x48, 0x83, 0xc1, 0x04, // add rcx, 4
        0x48, 0x39, 0xca, // cmp rdx, rcx
        0x75, 0xf4,       // jne top
    ];
    for &(start, steps) in &[
        (0u64, 1u64),
        (0, 4095),
        (0, 4096),
        (0, 4097),
        (0, 8193),
        (u64::MAX - 15, 6), // wraps across 0!
    ] {
        let limit = start.wrapping_add(steps.wrapping_mul(4));
        let (got_a, got_c, got_f) = run(&ne_u64, start, limit, 0);
        let mut exp_a = 0u64;
        let mut c = start;
        for _ in 0..steps {
            exp_a = exp_a.wrapping_add(c);
            c = c.wrapping_add(4);
        }
        assert_eq!(
            (got_a, got_c),
            (exp_a, c),
            "ne_u64 start={start:#x} steps={steps}"
        );
        assert_ne!(got_f & (1 << 30), 0, "ZF must be 1 on Ne exit");
    }

    // 2. 32-bit `Ult` with step +1 (`add eax, 1; add ecx, 1; cmp ecx, edx; jb top`)
    #[rustfmt::skip]
    let ult_u32 = [
        0x83, 0xc0, 0x01, // add eax, 1
        0x83, 0xc1, 0x01, // add ecx, 1
        0x39, 0xd1,       // cmp ecx, edx
        0x72, 0xf6,       // jb top
    ];
    for &(start, lim, exp_iters) in &[
        (0u64, 1u64, 1u64),
        (0, 4096, 4096),
        (0, 4097, 4097),
        (0, 5000, 5000),
        (100, 50, 1), // already >= lim: runs 1 do-while iter
        (u32::MAX as u64 - 3, u32::MAX as u64, 3), // near u32::MAX wrap boundary
        (u32::MAX as u64, 5, 6), // wraps across 0 on iter 1 and continues to 5!
    ] {
        let (got_a, got_c, got_f) = run(&ult_u32, start, lim, 0);
        assert_eq!(
            (got_a as u32, got_c as u32),
            (
                exp_iters as u32,
                (start as u32).wrapping_add(exp_iters as u32)
            ),
            "ult_u32 start={start:#x} lim={lim:#x}"
        );
        assert_eq!(got_f & (1 << 29), 0, "CF must be 0 on jb exit");
    }

    // 3. 32-bit `Slt` with step +1 (`add eax, 1; add ecx, 1; cmp ecx, edx; jl top`)
    #[rustfmt::skip]
    let slt_i32 = [
        0x83, 0xc0, 0x01, // add eax, 1
        0x83, 0xc1, 0x01, // add ecx, 1
        0x39, 0xd1,       // cmp ecx, edx
        0x7c, 0xf6,       // jl top
    ];
    for &(start, lim, exp_iters) in &[
        ((-5i32) as u32 as u64, 5u64, 10u64),
        (0, 4097, 4097),
        ((i32::MAX - 2) as u32 as u64, i32::MAX as u32 as u64, 2),
        (i32::MAX as u32 as u64, (i32::MIN + 3) as u32 as u64, 4), // signed wrap on iter 1!
    ] {
        let (got_a, got_c, _) = run(&slt_i32, start, lim, 0);
        assert_eq!(
            (got_a as u32, got_c as u32),
            (
                exp_iters as u32,
                (start as u32).wrapping_add(exp_iters as u32)
            ),
            "slt_i32 start={start:#x} lim={lim:#x}"
        );
    }

    // 4. 32-bit `Ugt` countdown with step -2 (`add eax, 1; sub ecx, 2; cmp ecx, edx; ja top`)
    #[rustfmt::skip]
    let ugt_u32 = [
        0x83, 0xc0, 0x01, // add eax, 1
        0x83, 0xe9, 0x02, // sub ecx, 2
        0x39, 0xd1,       // cmp ecx, edx
        0x77, 0xf6,       // ja top
    ];
    for &(start, lim, exp_iters) in &[
        (10u64, 0u64, 5u64),
        (10000, 0, 5000),
        (3, 1, 1),
        (2, u32::MAX as u64 - 4, 1), // underflow check
    ] {
        let (got_a, got_c, _) = run(&ugt_u32, start, lim, 0);
        assert_eq!(
            (got_a as u32, got_c as u32),
            (
                exp_iters as u32,
                (start as u32).wrapping_sub((exp_iters * 2) as u32)
            ),
            "ugt_u32 start={start:#x} lim={lim:#x}"
        );
    }
}

#[test]
fn repe_repne_cmpsb_scasb_matrix_and_faults_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();
    let ops: &[(&str, &[u8], bool, bool)] = &[
        ("repe cmpsb", &[0xf3, 0xa6], true, false),
        ("repne cmpsb", &[0xf2, 0xa6], true, true),
        ("repe scasb", &[0xf3, 0xae], false, false),
        ("repne scasb", &[0xf2, 0xae], false, true),
    ];

    // 1. Exhaustive Rosetta comparison across counts, stop offsets (including page
    //    boundaries), alignments, full exhaustion, RCX=0, and both DF=0 / DF=1.
    for &(name, code, is_cmps, repne) in ops {
        let stop_offsets: &[Option<usize>] = &[
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(14),
            Some(15),
            Some(16),
            Some(17),
            Some(31),
            Some(32),
            Some(33),
            Some(4095),
            Some(4096),
            Some(4097),
        ];
        for &df in &[false, true] {
            for &rcx in &[0u64, 1, 2, 15, 16, 17, 32, 64, 4100] {
                for &stop_at in stop_offsets {
                    if let Some(pos) = stop_at
                        && pos as u64 >= rcx
                    {
                        continue;
                    }
                    // Keep DF=1 within the 0x3000 buffer without crossing below 0.
                    if df && rcx > 64 {
                        continue;
                    }
                    let mut c = case(code);
                    c.mem = vec![0x42u8; 0x3000];
                    let rsi_off = if df { 0x0400u64 } else { 0x0003u64 };
                    let rdi_off = if df { 0x1800u64 } else { 0x1005u64 };
                    // Initialize arrays so every byte continues the loop unless overridden at `stop_at`.
                    if is_cmps {
                        if repne {
                            // REPNE CMPSB continues while mem[rsi] != mem[rdi].
                            for b in &mut c.mem[0x0000..0x1000] {
                                *b = 0x31;
                            }
                            for b in &mut c.mem[0x1000..0x3000] {
                                *b = 0x79;
                            }
                        } else {
                            // REPE CMPSB continues while mem[rsi] == mem[rdi].
                            for i in 0usize..0x1000 {
                                let v = (i.wrapping_mul(17) ^ 0x55) as u8;
                                c.mem[i] = v;
                                c.mem[0x1000 + i] = v;
                            }
                            if !df {
                                // Copy exact pattern to misaligned offsets.
                                for k in 0..rcx.min(4100) as usize {
                                    let v = (k.wrapping_mul(29).wrapping_add(7)) as u8;
                                    c.mem[rsi_off as usize + k] = v;
                                    c.mem[rdi_off as usize + k] = v;
                                }
                            }
                        }
                    } else {
                        c.gpr[RAX] = 0x5a;
                        let fill = if repne { 0x13 } else { 0x5a };
                        c.mem.fill(fill);
                    }
                    if let Some(pos) = stop_at {
                        let di = if df {
                            rdi_off as usize - pos
                        } else {
                            rdi_off as usize + pos
                        };
                        let si = if df {
                            rsi_off as usize - pos
                        } else {
                            rsi_off as usize + pos
                        };
                        if is_cmps {
                            if repne {
                                c.mem[di] = c.mem[si]; // make equal -> stop
                            } else {
                                c.mem[di] = c.mem[si].wrapping_add(0x41); // make unequal -> stop
                            }
                        } else if repne {
                            c.mem[di] = 0x5a; // equal AL -> stop
                        } else {
                            c.mem[di] = 0x99; // unequal AL -> stop
                        }
                    }
                    // Seed non-trivial entry status flags so RCX=0 preservation is checked!
                    c.rflags = 0x897 | if df { 0x400 } else { 0 };
                    c.gpr[RCX] = rcx;
                    c.gpr[6] = MEM_BASE + rsi_off;
                    c.gpr[7] = MEM_BASE + rdi_off;
                    let sr = ros.run(&c).unwrap();
                    let (_g, mut f) = armor();
                    let sf = f.run(&c).unwrap();
                    assert_eq!(
                        sf.gpr, sr.gpr,
                        "{name} df={df} rcx={rcx} stop={stop_at:?}: GPR mismatch"
                    );
                    assert_eq!(
                        sf.rflags & 0xcdd,
                        sr.rflags & 0xcdd,
                        "{name} df={df} rcx={rcx} stop={stop_at:?}: RFLAGS mismatch (got={:#x} want={:#x})",
                        sf.rflags & 0xcdd,
                        sr.rflags & 0xcdd
                    );
                }
            }
        }
    }

    // 2. Exact I3 faults:
    //    (a) Fault at byte 0 preserves entry RFLAGS + exact RSI/RDI/RCX.
    //    (b) Fault at byte `k > 0` (k = 1, 16, 17, 35) sets RFLAGS to the exact
    //        comparison flags of byte `k - 1` and exact advanced RSI/RDI/RCX!
    for &(name, code, is_cmps, repne) in ops {
        let (_g, mut f) = armor();
        for &k in &[0usize, 1, 16, 17, 35] {
            let mut c = case(code);
            c.mem = vec![0x42u8; 0x4000];
            if is_cmps {
                if repne {
                    // Continue while mem[rsi] != mem[rdi]: byte k-1 has 0x20 - 0x70 (CF=1,SF=1,OF=0,ZF=0,AF=0,PF=0)
                    c.mem[0x100..0x200].fill(0x20);
                    c.mem[0x3f80..0x4000].fill(0x70);
                } else {
                    c.mem[0x100..0x200].fill(0x55);
                    c.mem[0x3f80..0x4000].fill(0x55);
                }
            } else {
                c.gpr[RAX] = 0x5a;
                c.mem[0x3f80..0x4000].fill(if repne { 0x13 } else { 0x5a });
            }
            let init_flags = 0x897u64; // CF|PF|AF|SF|OF set, ZF=0
            c.rflags = init_flags;
            c.gpr[RCX] = 64;
            c.gpr[6] = MEM_BASE + 0x100;
            c.gpr[7] = MEM_BASE + (0x4000 - k) as u64; // faults at byte `k` (MEM_BASE + 0x4000 unmapped!)
            let (stop, st) = run_stop(&mut f, &c);
            assert_eq!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    rip: CODE_BASE
                },
                "{name} fault at k={k}"
            );
            assert_eq!(st.gpr[RCX], 64 - k as u64, "{name} k={k} RCX");
            assert_eq!(st.gpr[7], MEM_BASE + 0x4000, "{name} k={k} RDI");
            if is_cmps {
                assert_eq!(st.gpr[6], MEM_BASE + 0x100 + k as u64, "{name} k={k} RSI");
            }
            if k == 0 {
                assert_eq!(
                    st.rflags & 0x8d5,
                    init_flags & 0x8d5,
                    "{name} k=0 must preserve entry RFLAGS (got={:#x} want={:#x})",
                    st.rflags & 0x8d5,
                    init_flags & 0x8d5
                );
            } else {
                // Compare against Rosetta running exactly `k` iterations (no fault).
                let mut ck = c.clone();
                ck.gpr[RCX] = k as u64;
                let sr = ros.run(&ck).unwrap();
                assert_eq!(
                    st.rflags & 0x8d5,
                    sr.rflags & 0x8d5,
                    "{name} k={k} fault RFLAGS must match byte k-1 (got={:#x} want={:#x})",
                    st.rflags & 0x8d5,
                    sr.rflags & 0x8d5
                );
            }
        }
    }
}

#[test]
fn ptest_pmulld_store_group_and_minss_match_rosetta() {
    let mut ros = armor_oracle::process::Process::rosetta().unwrap();

    // 1. PTEST / VPTEST (128 & 256, including self `a == b`): verify ALL 6 flags
    //    (especially PF=0, AF=0, OF=0, SF=0, ZF, CF) + conditional branches!
    #[rustfmt::skip]
    let ptest_flags: &[u8] = &[
        0x66, 0x0f, 0x38, 0x17, 0xc1, // ptest xmm0, xmm1
        0x9c,                         // pushfq
        0x58,                         // pop rax
        0x66, 0x0f, 0x38, 0x17, 0xd2, // ptest xmm2, xmm2 (a == b -> CF=0!)
        0x9c,                         // pushfq
        0x5b,                         // pop rbx
        0x66, 0x0f, 0x38, 0x17, 0xc1, // ptest xmm0, xmm1
        0x0f, 0x94, 0xc1,             // sete cl
        0x0f, 0x92, 0xc2,             // setb dl
    ];
    for &(x0, x1, x2) in &[
        (0u128, 0u128, 0u128),
        (0u128, 0xffff_ffff_ffff_ffff_u128, 1u128),
        (
            0x1234_5678u128,
            0x1234_5678u128,
            0x8000_0000_0000_0000_0000_0000_0000_0000u128,
        ),
        (
            0x00ff_00ff_0000_0000_0000_0000_1111_2222u128,
            0x00ff_0000_0000_0000_0000_0000_0000_0001u128,
            0u128,
        ),
        (
            0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffffu128,
            0x0000_0000_0000_0000_0000_0000_0000_0000u128,
            0xffu128,
        ),
    ] {
        let mut c = case(ptest_flags);
        c.mem = vec![0; 0x2000];
        c.gpr[4] = MEM_BASE + 0x1000;
        c.rflags = 0x8d5; // start with ALL flags set to verify PTEST clears OF/SF/AF/PF!
        c.xmm[0] = x0;
        c.xmm[1] = x1;
        c.xmm[2] = x2;
        let (_g, mut f) = armor();
        let sf = f.run(&c).unwrap();
        // Verify exact Intel SDM PTEST semantics directly (Rosetta 2 has a known erratum
        // leaving OF/SF/AF/PF uncleared on PTEST; see difffuzz/src/errata.rs).
        let want_zf = u64::from((x0 & x1) == 0);
        let want_cf = u64::from((x1 & !x0) == 0);
        let want_fl = (want_zf << 6) | want_cf;
        let want_self = u64::from(x2 == 0) << 6 | 1; // x2 & !x2 == 0 => CF=1!
        assert_eq!(
            sf.gpr[RAX] & 0x8d5,
            want_fl,
            "ptest rflags x0={x0:#x} x1={x1:#x}"
        );
        assert_eq!(sf.gpr[3] & 0x8d5, want_self, "ptest self rflags x2={x2:#x}");
        assert_eq!(sf.gpr[RCX] & 0xff, want_zf, "ptest sete");
        assert_eq!(sf.gpr[2] & 0xff, want_cf, "ptest setb");
        assert_eq!(sf.rflags & 0x8d5, want_fl, "ptest exit rflags");
    }

    // 2. SSE2 `pmuludq`x2 -> `mul v.4s` fusion across signed/unsigned/overflow lanes.
    #[rustfmt::skip]
    let sse2_pmulld: &[u8] = &[
        0x66, 0x0f, 0x6f, 0xd0,       // movdqa xmm2, xmm0
        0x66, 0x0f, 0x73, 0xd2, 0x20, // psrlq xmm2, 32
        0x66, 0x0f, 0x6f, 0xd9,       // movdqa xmm3, xmm1
        0x66, 0x0f, 0x73, 0xd3, 0x20, // psrlq xmm3, 32
        0x66, 0x0f, 0xf4, 0xc1,       // pmuludq xmm0, xmm1
        0x66, 0x0f, 0xf4, 0xd3,       // pmuludq xmm2, xmm3
        0x66, 0x0f, 0x70, 0xc0, 0x08, // pshufd xmm0, xmm0, 0x08
        0x66, 0x0f, 0x70, 0xd2, 0x08, // pshufd xmm2, xmm2, 0x08
        0x66, 0x0f, 0x62, 0xc2,       // punpckldq xmm0, xmm2
    ];
    let mut c = case(sse2_pmulld);
    c.xmm[0] = u128::from_le_bytes([
        0xff, 0xff, 0xff, 0x7f, 0x01, 0x00, 0x00, 0x80, 0x34, 0x12, 0xcd, 0xab, 0x00, 0x00, 0x00,
        0x00,
    ]);
    c.xmm[1] = u128::from_le_bytes([
        0x03, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x78, 0x56, 0x34, 0x12, 0xef, 0xbe, 0xad,
        0xde,
    ]);
    let sr = ros.run(&c).unwrap();
    let sf = {
        let (_g, mut f) = armor();
        f.run(&c).unwrap()
    };
    assert_eq!(sf.xmm[0], sr.xmm[0], "sse2 pmulld fusion mismatch");

    // 3. Contiguous 4x unaligned `movups` store-align dedup: aligned, unaligned, AND
    //    exact I3 fault on store #2 (at MEM_BASE + 0x4000)!
    #[rustfmt::skip]
    let four_stores: &[u8] = &[
        0x0f, 0x11, 0x07,       // +0: movups [rdi], xmm0
        0x0f, 0x11, 0x4f, 0x10, // +3: movups [rdi+16], xmm1
        0x0f, 0x11, 0x57, 0x20, // +7: movups [rdi+32], xmm2
        0x0f, 0x11, 0x5f, 0x30, // +11: movups [rdi+48], xmm3
    ];
    for &off in &[0x200u64, 0x205u64] {
        let mut c = case(four_stores);
        c.mem = vec![0; 0x1000];
        c.gpr[7] = MEM_BASE + off;
        c.xmm[0] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        c.xmm[1] = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000;
        c.xmm[2] = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        c.xmm[3] = 0xdead_beef_cafe_babe_1337_c0de_baad_f00d;
        let sr = ros.run(&c).unwrap();
        let (_g, mut f) = armor();
        let sf = f.run(&c).unwrap();
        assert_eq!(sf.mem, sr.mem, "four_stores off={off:#x}");
    }
    // Fault on store #2: aligned 0x3fe0 (+32 = 0x4000) and unaligned 0x3fd5 (+32 = 0x3ff5..0x4005).
    for &off in &[0x3fe0u64, 0x3fd5u64] {
        let (_g, mut f) = armor();
        let mut c = case(four_stores);
        c.mem = vec![0; 0x4000];
        c.gpr[7] = MEM_BASE + off;
        c.xmm[0] = 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00;
        c.xmm[1] = 0xaabb_ccdd_eeff_0011_2233_4455_6677_8899;
        c.xmm[2] = 0x5555_5555_5555_5555_5555_5555_5555_5555;
        let (stop, st) = run_stop(&mut f, &c);
        assert_eq!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                rip: CODE_BASE + 7
            },
            "four_stores fault off={off:#x} must blame store #2"
        );
        let o = off as usize;
        assert_eq!(
            u128::from_le_bytes(st.mem[o..o + 16].try_into().unwrap()),
            c.xmm[0]
        );
        assert_eq!(
            u128::from_le_bytes(st.mem[o + 16..o + 32].try_into().unwrap()),
            c.xmm[1]
        );
    }

    // 4. `!afp` (`Features::BASELINE`) scalar `minss`/`maxss` across live integer flags
    //    matches Rosetta on NaN, -0.0/+0.0, normals, and preserves upper 96 bits & flags!
    #[rustfmt::skip]
    let min_max_live_flags: &[u8] = &[
        0x48, 0x39, 0xd8,       // cmp rax, rbx
        0xf3, 0x0f, 0x5d, 0xc1, // minss xmm0, xmm1
        0xf3, 0x0f, 0x5f, 0xd3, // maxss xmm2, xmm3
        0x0f, 0x9c, 0xc1,       // setl cl
    ];
    let vals: &[f32] = &[
        0.0,
        -0.0,
        1.5,
        -2.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let (_g, mut f_base) = armor_with(Options {
        features: armor_core::Features::BASELINE,
        ..Options::default()
    });
    for &a in vals {
        for &b in vals {
            let mut c = case(min_max_live_flags);
            c.gpr[RAX] = 3;
            c.gpr[3] = 7;
            c.xmm[0] = (0xdead_beef_cafe_babe_1234_5678u128 << 32) | a.to_bits() as u128;
            c.xmm[1] = (0xaaaa_bbbb_cccc_dddd_eeee_ffffu128 << 32) | b.to_bits() as u128;
            c.xmm[2] = (0x1111_2222_3333_4444_5555_6666u128 << 32) | a.to_bits() as u128;
            c.xmm[3] = (0x9999_8888_7777_6666_5555_4444u128 << 32) | b.to_bits() as u128;
            let sr = ros.run(&c).unwrap();
            let sf = f_base.run(&c).unwrap();
            assert_eq!(sf.xmm[0], sr.xmm[0], "minss({a:?}, {b:?}) mismatch");
            assert_eq!(sf.xmm[2], sr.xmm[2], "maxss({a:?}, {b:?}) mismatch");
            assert_eq!(
                sf.gpr[RCX] & 0xff,
                sr.gpr[RCX] & 0xff,
                "live flags clobbered"
            );
            assert_eq!(sf.rflags & 0x8d5, sr.rflags & 0x8d5, "exit rflags");
            assert_eq!(sf.mxcsr & 0x3f, sr.mxcsr & 0x3f, "mxcsr({a:?}, {b:?})");
        }
    }
}

#[test]
fn tight_self_loop_eb_fe_yields_to_doorbell_and_resumes_at_redirected_rip() {
    use armor_runtime::rt::DOORBELL;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let _g = lock();
    // Tight 2-byte `jmp $` (`EB FE`) parking stub + redirected stub + original code:
    //   +0x00: eb fe                 (park1: jmp $)
    //   +0x02: 48 83 c0 2a eb fe     (injected: add rax, 42; park2: jmp $)
    //   +0x08: 48 83 c0 07           (orig: add rax, 7)
    //   +0x0c: end
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xeb, 0xfe,                         // +0x00: jmp $
        0x48, 0x83, 0xc0, 0x2a, 0xeb, 0xfe, // +0x02: add rax, 42; jmp $
        0x48, 0x83, 0xc0, 0x07,             // +0x08: add rax, 7
    ];
    let stage = Arc::new(AtomicUsize::new(0));
    let stage_cb = Arc::clone(&stage);
    let mut host = MacHost::new();
    host.on_doorbell = Some(Box::new(move |st| {
        let s = stage_cb.fetch_add(1, Ordering::AcqRel);
        if s == 0 {
            assert_eq!(
                st.rip, CODE_BASE,
                "first suspend must land at park1 (EB FE)"
            );
            st.rip = CODE_BASE + 2; // redirect to injected stub
        } else if s == 1 {
            assert_eq!(
                st.rip,
                CODE_BASE + 6,
                "second suspend must land at park2 (EB FE) after add rax, 42"
            );
            assert_eq!(st.gpr[RAX], 142);
            st.rip = CODE_BASE + 8; // restore original RIP
        }
    }));
    let cfg = armor_runtime::Config {
        opts: Options {
            in_region_loops: true,
            fuel_poll: false,
            ..Options::default()
        },
        check_fuel: false,
        ..armor_runtime::Config::default()
    };
    let cache = Arc::new(armor_runtime::Cache::new(host, cfg).expect("cache"));
    let mut t = cache.attach().expect("attach");
    t.state.rip = CODE_BASE;
    t.state.gpr[RAX] = 100;
    t.state.fuel = u64::MAX;
    t.state.mxcsr = 0x1f80;
    let cache_bg = Arc::clone(&cache);
    let stage_bg = Arc::clone(&stage);
    let ringer = std::thread::spawn(move || {
        // Ring doorbell twice as the guest thread enters park1 and park2.
        for want in [1usize, 2usize] {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while stage_bg.load(Ordering::Acquire) < want {
                assert!(
                    std::time::Instant::now() < deadline,
                    "EB FE tight self-loop failed to honor suspend doorbell at stage {want}"
                );
                cache_bg.signal_in_sim(DOORBELL);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    });
    let fetch = slice_fetch(CODE_BASE, code);
    let stop = cache.run(&mut t, &fetch, Some(CODE_BASE + code.len() as u64));
    ringer.join().expect("ringer");
    assert_eq!(stop, Stop::Done);
    assert_eq!(t.state.rip, CODE_BASE + code.len() as u64);
    assert_eq!(t.state.gpr[RAX], 149);
    assert_eq!(stage.load(Ordering::Acquire), 2);
}

/// A1: Adaptive self-bypassing monomorphic IC + delay-load recovery:
/// (1) monomorphic IC stays patched with untouched `.Lgate` / `.Lmiss`,
/// (2) delay-load `T0 -> T1 × 4` unpatches `T0` and re-monomorphizes to `T1`,
/// (3) polymorphic 4-way and 16-way promote to bypassed L1/L2 (Jump & Call),
/// (4) SMC unpatching a bypassed site writes `u64::MAX`, restores `orig_branch`,
///     and NEVER restores `b ic_miss_stub`,
/// (5) `.armorcache` v9 warm reload preserves all A1 transitions with `compiles == 0`.
#[test]
fn adaptive_ic_monomorphic_delay_load_polymorphic_smc_and_diskcache() {
    use armor_runtime::hints::{ModuleHints, PeIdentity};
    use core::sync::atomic::Ordering::Relaxed;
    let _g = lock();

    let opts = Options {
        indirect_ic: true,
        inline_l1_indirect: true,
        inline_ras: true,
        fuel_poll: false,
        ..Options::default()
    };

    // Layout inside a 0x1000-byte `.text` region at `MOD_BASE + 0x1000`:
    //   +0x000: indirect jump site: `jmp rcx` (2 B)
    //   +0x010: indirect call site: `call rcx; add rax, 1000; jmp +0x04 -> end` (12 B)
    //   +0x020: end sentinel
    //   +0x100 + 16*i (i = 0..16):
    //     jump targets: `add rax, (i+1); jmp end`
    //   +0x200 + 16*i (i = 0..16):
    //     call targets: `add rax, (i+1); ret`
    const MOD_BASE: u64 = 0x70_0000;
    const TEXT_BASE: u64 = MOD_BASE + 0x1000;
    let mut text = vec![0x90u8; 0x1000];
    // +0x000: jmp rcx
    text[0x000..0x002].copy_from_slice(&[0xff, 0xe1]);
    // +0x010: call rcx; add eax, 1000; jmp rel32 to end_pc (0x1000)
    //   0x10: ff d1             (2 B) call rcx
    //   0x12: 05 e8 03 00 00    (5 B) add eax, 1000
    //   0x17: e9 e4 0f 00 00    (5 B) jmp rel32 -> 0x1000 (end_pc, outside fetch!)
    text[0x010..0x01c].copy_from_slice(&[
        0xff, 0xd1, 0x05, 0xe8, 0x03, 0x00, 0x00, 0xe9, 0xe4, 0x0f, 0x00, 0x00,
    ]);
    let end_pc = TEXT_BASE + text.len() as u64;
    let jmp_target = |i: usize| TEXT_BASE + 0x100 + (i * 16) as u64;
    let call_target = |i: usize| TEXT_BASE + 0x200 + (i * 16) as u64;
    for i in 0..16usize {
        let joff = 0x100 + i * 16;
        // add eax, (i+1); jmp rel32 to end_pc (0x1000)
        text[joff] = 0x83;
        text[joff + 1] = 0xc0;
        text[joff + 2] = (i + 1) as u8;
        text[joff + 3] = 0xe9;
        let rel = (text.len() as i32) - ((joff + 8) as i32);
        text[joff + 4..joff + 8].copy_from_slice(&rel.to_le_bytes());

        let coff = 0x200 + i * 16;
        // add eax, (i+1); ret
        text[coff] = 0x83;
        text[coff + 1] = 0xc0;
        text[coff + 2] = (i + 1) as u8;
        text[coff + 3] = 0xc3;
    }

    let c_jmp_ref = armor_core::translate(&text[0x000..0x004], TEXT_BASE, &opts).unwrap();
    let c_call_ref = armor_core::translate(&text[0x010..0x019], TEXT_BASE + 0x10, &opts).unwrap();
    assert_eq!(c_jmp_ref.ic_sites.len(), 1);
    assert_eq!(c_call_ref.ic_sites.len(), 1);
    let jmp_ic = c_jmp_ref.ic_sites[0];
    let call_ic = c_call_ref.ic_sites[0];
    // Verify CallIndirect hot size stays 9 insns / 36 B (`branch - gate == 32`).
    assert!(call_ic.branch_offset >= 32);
    assert_eq!(
        u32::from_le_bytes(
            c_call_ref.code
                [call_ic.branch_offset as usize - 32..call_ic.branch_offset as usize - 28]
                .try_into()
                .unwrap()
        ),
        0x9400_0002,
        "CallIndirect gate at branch - 32 must be `bl +8`"
    );
    // Verify Indirect Jump hot gate is `nop` at `branch - 16`.
    assert!(jmp_ic.branch_offset >= 16);
    assert_eq!(
        u32::from_le_bytes(
            c_jmp_ref.code[jmp_ic.branch_offset as usize - 16..jmp_ic.branch_offset as usize - 12]
                .try_into()
                .unwrap()
        ),
        0xd503_201f,
        "Indirect gate at branch - 16 must be `nop`"
    );

    let dir = std::env::temp_dir().join(format!("armor-a1-ic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let hints = ModuleHints {
        base: MOD_BASE,
        end: MOD_BASE + 0x2000,
        identity: PeIdentity {
            image_base: MOD_BASE,
            size_of_image: 0x2000,
            time_date_stamp: 0x2233_4455,
            checksum: 0x6677_8899,
            header_hash: 0xaabb_ccdd_eeff_1122,
        },
        exec_ranges: vec![armor_core::policy::AddrRange::new(
            TEXT_BASE,
            TEXT_BASE + 0x1000,
        )],
        code_ranges: vec![armor_core::policy::AddrRange::new(
            TEXT_BASE,
            TEXT_BASE + 0x1000,
        )],
        ..ModuleHints::default()
    };

    let make_cache = |cache_dir: Option<std::path::PathBuf>| {
        let mut h = MacHost::new();
        h.cache_dir = cache_dir;
        armor_runtime::Cache::new(
            h,
            armor_runtime::Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 10,
                max_threads: 4,
                opts,
                smc: false,
                check_fuel: false,
                disk_cache: true,
                ..armor_runtime::Config::default()
            },
        )
        .unwrap()
    };

    let mut stack = vec![0u8; 0x4000];
    let sp0 = stack.as_mut_ptr() as u64 + 0x3800;

    let run_once = |cache: &armor_runtime::Cache<MacHost>,
                    t: &mut armor_runtime::Thread,
                    buf: &[u8],
                    start: u64,
                    target: u64|
     -> u64 {
        let fetch = slice_fetch(TEXT_BASE, buf);
        t.state.gpr = [0; 16];
        t.state.gpr[4] = sp0;
        t.state.gpr[RCX] = target;
        t.state.rip = start;
        t.state.mxcsr = 0x1f80;
        t.state.fuel = u64::MAX / 2;
        load_flags(&mut t.state, 0x202);
        assert_eq!(cache.run(t, &fetch, Some(end_pc)), Stop::Done);
        assert_eq!(t.state.gpr[4], sp0);
        t.state.gpr[RAX]
    };

    // --- Part 1 & 2: Monomorphic stays patched, then delay-load `T0 -> T1 x 4` re-monomorphizes ---
    for is_call in [false, true] {
        let cache = make_cache(None);
        let mut t = cache.attach().unwrap();
        let site_pc = if is_call { TEXT_BASE + 0x10 } else { TEXT_BASE };
        let ic = if is_call { call_ic } else { jmp_ic };
        let tgt = |i: usize| {
            if is_call {
                call_target(i)
            } else {
                jmp_target(i)
            }
        };
        let bonus = if is_call { 1000u64 } else { 0u64 };

        // Call 1 (T0): monomorphic patch to T0.
        assert_eq!(run_once(&cache, &mut t, &text, site_pc, tgt(0)), 1 + bonus);
        assert_eq!(cache.stats.ic_patched.load(Relaxed), 1);
        let src_info = cache
            .index()
            .region_at(cache.lookup(site_pc).unwrap())
            .unwrap();
        let lit_addr = src_info.addr_of(ic.literal_offset);
        let gate_addr = src_info.addr_of(ic.branch_offset - if is_call { 32 } else { 16 });
        let slow_site = src_info.addr_of(ic.slow_offset + 4);
        // SAFETY: live region addresses inside code cache.
        unsafe {
            assert_eq!(*(lit_addr as *const u64), tgt(0));
            assert_eq!(
                *(gate_addr as *const u32),
                if is_call { 0x9400_0002 } else { 0xd503_201f },
                "monomorphic site must leave gate unbypassed"
            );
        }
        // Repeated hits to T0 stay monomorphic (0 additional patches).
        for _ in 0..8 {
            assert_eq!(run_once(&cache, &mut t, &text, site_pc, tgt(0)), 1 + bonus);
        }
        assert_eq!(cache.stats.ic_patched.load(Relaxed), 1);

        // Delay-load transition: T1 × 3 triggers unpatch (`lit == 0`); 4th T1 re-patches to T1!
        for k in 0..3 {
            assert_eq!(run_once(&cache, &mut t, &text, site_pc, tgt(1)), 2 + bonus);
            // SAFETY: `lit_addr` is a live literal slot inside the code cache.
            let lit_now = unsafe { *(lit_addr as *const u64) };
            if k < 2 {
                assert_eq!(lit_now, tgt(0), "still T0 on miss {}", k + 1);
            } else {
                assert_eq!(lit_now, 0, "3rd consecutive T1 miss must unpatch T0");
            }
        }
        assert_eq!(cache.stats.ic_patched.load(Relaxed), 1);
        // 4th call to T1 re-monomorphizes to T1!
        assert_eq!(run_once(&cache, &mut t, &text, site_pc, tgt(1)), 2 + bonus);
        assert_eq!(cache.stats.ic_patched.load(Relaxed), 2);
        // SAFETY: live region addresses inside code cache.
        unsafe {
            assert_eq!(*(lit_addr as *const u64), tgt(1), "re-monomorphized to T1");
            assert_eq!(
                *(gate_addr as *const u32),
                if is_call { 0x9400_0002 } else { 0xd503_201f },
                "re-monomorphized site stays unbypassed"
            );
            assert_ne!(
                *(slow_site as *const u32),
                armor_runtime::glue::branch(slow_site, cache.glue().l2_probe).unwrap(),
                "monomorphic site keeps ic_miss_stub"
            );
        }
        // Subsequent T1 calls hit monomorphically with zero misses.
        for _ in 0..8 {
            assert_eq!(run_once(&cache, &mut t, &text, site_pc, tgt(1)), 2 + bonus);
        }
        assert_eq!(cache.stats.ic_patched.load(Relaxed), 2);
        cache.detach(t);
    }

    // --- Part 3 & 4: Polymorphic 4-way & 16-way self-bypass + SMC on bypassed site ---
    for is_call in [false, true] {
        let cache = make_cache(None);
        let mut t = cache.attach().unwrap();
        let site_pc = if is_call { TEXT_BASE + 0x10 } else { TEXT_BASE };
        let ic = if is_call { call_ic } else { jmp_ic };
        let tgt = |i: usize| {
            if is_call {
                call_target(i)
            } else {
                jmp_target(i)
            }
        };
        let bonus = if is_call { 1000u64 } else { 0u64 };

        // Prime T0, then alternate 4 distinct targets (T1, T2, T3, T1) -> 4 poly misses -> bypass!
        assert_eq!(run_once(&cache, &mut t, &text, site_pc, tgt(0)), 1 + bonus);
        let src_info = cache
            .index()
            .region_at(cache.lookup(site_pc).unwrap())
            .unwrap();
        let lit_addr = src_info.addr_of(ic.literal_offset);
        let branch_addr = src_info.addr_of(ic.branch_offset);
        let slow_addr = src_info.addr_of(ic.slow_offset);
        let slow_site = src_info.addr_of(ic.slow_offset + 4);
        let gate_addr = src_info.addr_of(ic.branch_offset - if is_call { 32 } else { 16 });
        let orig_branch = armor_runtime::glue::branch(branch_addr, slow_addr).unwrap();
        let b_l2_probe = armor_runtime::glue::branch(slow_site, cache.glue().l2_probe).unwrap();
        // SAFETY: `slow_site` is a live branch instruction inside the code cache.
        let b_miss_stub_before = unsafe { *(slow_site as *const u32) };
        assert_ne!(b_miss_stub_before, b_l2_probe);

        for &i in &[1usize, 2, 3, 1] {
            assert_eq!(
                run_once(&cache, &mut t, &text, site_pc, tgt(i)),
                (i as u64 + 1) + bonus
            );
        }
        // Gate MUST now be patched (`b .Ll1_fast` for Jump, `bl .Lcold_call_poly` for Call)
        // and `slow_site` MUST be patched to `b glue.l2_probe`.
        // SAFETY: live region addresses inside code cache.
        unsafe {
            let gate_w = *(gate_addr as *const u32);
            if is_call {
                assert_eq!(gate_w & 0xfc00_0000, 0x9400_0000, "Call gate stays BL");
                assert_ne!(gate_w, 0x9400_0002, "Call gate patched away from bl +8");
            } else {
                assert_eq!(
                    gate_w & 0xfc00_0000,
                    0x1400_0000,
                    "Jump gate patched NOP->B"
                );
            }
            assert_eq!(
                *(slow_site as *const u32),
                b_l2_probe,
                "bypassed site must route slow_site to glue.l2_probe"
            );
        }
        // Run all 16 targets repeatedly through the bypassed L1/L2 path; RAS stays balanced.
        for round in 0..4 {
            for i in 0..16usize {
                let idx = (i + round * 3) % 16;
                assert_eq!(
                    run_once(&cache, &mut t, &text, site_pc, tgt(idx)),
                    (idx as u64 + 1) + bonus
                );
            }
        }
        assert_eq!(
            t.state.rt[armor_runtime::rt::W_RAS_SP],
            t.state.rt[armor_runtime::rt::W_RAS_BASE] + armor_runtime::thread::RAS_INIT_OFF,
            "bypassed CallIndirect must keep RAS perfectly balanced"
        );
        // SMC invalidation of T0 on an ALREADY-BYPASSED site:
        // must write `lit = u64::MAX`, restore `branch = orig_branch`, and NEVER restore `b ic_miss_stub`!
        let mut text_v2 = text.clone();
        let patch_off = if is_call { 0x202 } else { 0x102 };
        text_v2[patch_off] = 42; // T0 now adds 42 instead of 1
        cache.invalidate(Some(&mut t), tgt(0), tgt(0) + 16);
        // SAFETY: live region addresses inside code cache.
        unsafe {
            assert_eq!(
                *(lit_addr as *const u64),
                u64::MAX,
                "SMC on bypassed IC must write IC_DISABLED"
            );
            assert_eq!(
                *(branch_addr as *const u32),
                orig_branch,
                "SMC on bypassed IC must restore orig_branch"
            );
            assert_eq!(
                *(slow_site as *const u32),
                b_l2_probe,
                "SMC on bypassed IC must NEVER restore b ic_miss_stub"
            );
        }
        assert_eq!(
            run_once(&cache, &mut t, &text_v2, site_pc, tgt(0)),
            42 + bonus,
            "bypassed site must see SMC-updated T0"
        );
        assert_eq!(
            run_once(&cache, &mut t, &text_v2, site_pc, tgt(5)),
            6 + bonus
        );
        assert_eq!(
            cache.stats.ic_patched.load(Relaxed),
            1,
            "bypassed site must never re-patch"
        );
        cache.detach(t);
    }

    // --- Part 5: `.armorcache` v9 warm reload preserves A1 metadata and bypass ---
    {
        let c1 = make_cache(Some(dir.clone()));
        c1.add_pe_hints(hints.clone());
        let mut t1 = c1.attach().unwrap();
        assert_eq!(run_once(&c1, &mut t1, &text, TEXT_BASE, jmp_target(0)), 1);
        assert_eq!(
            run_once(&c1, &mut t1, &text, TEXT_BASE + 0x10, call_target(0)),
            1001
        );
        assert!(c1.save_disk_caches() >= 4);
        c1.detach(t1);

        let c2 = make_cache(Some(dir.clone()));
        c2.add_pe_hints(hints);
        let mut t2 = c2.attach().unwrap();
        // Warm-loaded Jump site: T0 -> T1 -> T2 -> T3 -> T1 promotes cleanly with 0 compiles!
        for &i in &[0usize, 1, 2, 3, 1, 2, 3] {
            assert_eq!(
                run_once(&c2, &mut t2, &text, TEXT_BASE, jmp_target(i)),
                i as u64 + 1
            );
        }
        // Warm-loaded Call site: delay-load T0 -> T1 × 4 re-monomorphizes cleanly!
        assert_eq!(
            run_once(&c2, &mut t2, &text, TEXT_BASE + 0x10, call_target(0)),
            1001
        );
        for _ in 0..4 {
            assert_eq!(
                run_once(&c2, &mut t2, &text, TEXT_BASE + 0x10, call_target(1)),
                1002
            );
        }
        assert!(c2.stats.disk_loaded.load(Relaxed) >= 4);
        let j_info = c2.index().region_at(c2.lookup(TEXT_BASE).unwrap()).unwrap();
        let j_gate = j_info.addr_of(jmp_ic.branch_offset - 16);
        let c_info = c2
            .index()
            .region_at(c2.lookup(TEXT_BASE + 0x10).unwrap())
            .unwrap();
        let c_lit = c_info.addr_of(call_ic.literal_offset);
        // SAFETY: live region addresses inside warm-loaded cache.
        unsafe {
            assert_eq!(
                *(j_gate as *const u32) & 0xfc00_0000,
                0x1400_0000,
                "warm-loaded Jump site must promote gate NOP -> B"
            );
            assert_eq!(
                *(c_lit as *const u64),
                call_target(1),
                "warm-loaded Call site must delay-load re-monomorphize to T1"
            );
        }
        c2.detach(t2);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn static_ro_jump_table_exec_x86_x64_mprotect_and_diskcache() {
    use armor_core::policy::{AddrRange, Policy};
    use armor_core::{Mode, Options};
    use armor_runtime::hints::{ModuleHints, PeIdentity};
    use armor_runtime::{Cache, Config, Stop};
    use core::sync::atomic::Ordering::Relaxed;
    use host::{MacHost, Mapping};

    fault::install().expect("install fault handler");
    let host = MacHost::new();
    let ps = host.page_size();
    let dir = std::env::temp_dir().join(format!(
        "armor_b1a_jtab_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // --- Part 1: x86-32 abs32 switch (`cmp dl, 7; ja default; movzx edx, dl; jmp [tab + edx*4]`) ---
    {
        let guest_base: u64 = 0x8c_0000_0000;
        let mod_base: u64 = 0x0040_0000;
        let text_va: u64 = mod_base + 0x1000;
        let rdata_va: u64 = mod_base + ps as u64;
        let mut text_map = Mapping::new(guest_base + mod_base, ps * 2).unwrap();
        let ro_host = guest_base + rdata_va;
        let end_pc: u64 = text_va + 0x400;
        let default_pc: u64 = text_va + 0x300;
        let case_pc = |i: usize| text_va + 0x100 + (i as u64) * 0x10;

        // Place switch at `text_va`:
        //   cmp dl, 7; ja default_pc; movzx edx, dl; jmp dword ptr [rdata_va + edx*4]
        let mut sw = Vec::new();
        sw.extend_from_slice(&[0x80, 0xfa, 0x07]); // cmp dl, 7
        let rel_def = (default_pc as i64 - (text_va as i64 + 3 + 6)) as i32;
        sw.extend_from_slice(&[0x0f, 0x87]); // ja rel32
        sw.extend_from_slice(&rel_def.to_le_bytes());
        sw.extend_from_slice(&[0x0f, 0xb6, 0xd2]); // movzx edx, dl
        sw.extend_from_slice(&[0xff, 0x24, 0x95]); // jmp dword ptr [disp32 + edx*4]
        sw.extend_from_slice(&(rdata_va as u32).to_le_bytes());
        text_map.bytes_mut()[0x1000..0x1000 + sw.len()].copy_from_slice(&sw);

        // 8 case handlers: `mov eax, (i+1)*11; jmp end_pc`
        for i in 0..8usize {
            let off = 0x1000 + 0x100 + i * 0x10;
            let pc = case_pc(i);
            let mut h = Vec::new();
            h.push(0xb8);
            h.extend_from_slice(&(((i as u32) + 1) * 11).to_le_bytes());
            let rel_end = (end_pc as i64 - (pc as i64 + 5 + 5)) as i32;
            h.push(0xe9);
            h.extend_from_slice(&rel_end.to_le_bytes());
            text_map.bytes_mut()[off..off + h.len()].copy_from_slice(&h);
            // Table entry at `rdata_va + i*4`
            let toff = ps + i * 4;
            text_map.bytes_mut()[toff..toff + 4].copy_from_slice(&(pc as u32).to_le_bytes());
        }
        // Default handler at `default_pc`: `mov eax, 0x999; jmp end_pc`
        {
            let off = 0x1000 + 0x300;
            let mut h = Vec::new();
            h.push(0xb8);
            h.extend_from_slice(&0x999u32.to_le_bytes());
            let rel_end = (end_pc as i64 - (default_pc as i64 + 10)) as i32;
            h.push(0xe9);
            h.extend_from_slice(&rel_end.to_le_bytes());
            text_map.bytes_mut()[off..off + h.len()].copy_from_slice(&h);
        }
        // Protect `.rdata` page strictly read-only (`PROT_READ`).
        // SAFETY: `ro_host..ro_host+ps` is page-aligned inside `text_map`.
        unsafe {
            assert_eq!(
                libc::mprotect(ro_host as *mut libc::c_void, ps, libc::PROT_READ),
                0
            );
        }

        let opts = Options {
            mode: Mode::X86,
            guest_base,
            policy: Policy::Proven,
            features: host.features().to_core(),
            indirect_ic: true,
            inline_l1_indirect: true,
            inline_ras: false,
            fuel_poll: false,
            ..Options::default()
        };
        let cfg = Config {
            arena_size: 2 << 20,
            arenas: 2,
            l2_log2: 10,
            max_threads: 4,
            opts,
            smc: true,
            check_fuel: false,
            ..Config::default()
        };
        let cache = Cache::new(MacHost::new(), cfg).unwrap();
        cache.add_pe_hints(ModuleHints {
            base: mod_base,
            end: mod_base + (ps * 2) as u64,
            readonly_ranges: vec![AddrRange::new(rdata_va, rdata_va + ps as u64)],
            exec_ranges: vec![AddrRange::new(text_va, text_va + 0x400)],
            ..Default::default()
        });
        let mut t = cache.attach().unwrap();
        let mut stack_map = Mapping::new(guest_base + 0x0010_0000, ps).unwrap();
        let _ = stack_map.bytes_mut()[0];
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            if pc < text_va || pc >= end_pc {
                return 0;
            }
            let off = (pc - mod_base) as usize;
            let avail = ((end_pc - pc) as usize).min(dst.len());
            // SAFETY: `text_map` covers `[mod_base, mod_base + ps)`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (guest_base + mod_base + off as u64) as *const u8,
                    dst.as_mut_ptr(),
                    avail,
                );
            }
            avail
        };
        for round in 0..2 {
            for idx in 0..=9u64 {
                t.state.gpr = [0; 16];
                t.state.gpr[armor_core::state::X86_ESP] = 0x0010_0800;
                t.state.gpr[2] = idx; // EDX
                t.state.rip = text_va;
                t.state.mxcsr = 0x1f80;
                t.state.fuel = u64::MAX / 2;
                load_flags(&mut t.state, 0x202);
                assert_eq!(
                    cache.run(&mut t, &fetch, Some(end_pc)),
                    Stop::Done,
                    "x86-32 switch round={round} idx={idx}"
                );
                let expect = if idx < 8 { (idx + 1) * 11 } else { 0x999 };
                assert_eq!(t.state.gpr[RAX], expect);
            }
        }
        assert_eq!(
            cache.stats.ic_patched.load(Relaxed),
            0,
            "x86-32 static jump table must bypass IC completely"
        );
        assert!(
            cache.stats.links.load(Relaxed) >= 8,
            "all 8 x86-32 jump-table cases must link directly (got {})",
            cache.stats.links.load(Relaxed)
        );
        cache.detach(t);
    }

    // --- Part 2, 3, 4: x64 abs64 (`mov rax, [tab+idx*8]; jmp rax`) + rel32 + mprotect(RW) + `.armorcache` v9 ---
    {
        let mod_base: u64 = 0x8d_0000_0000;
        let text_va: u64 = mod_base + 0x1000;
        let abs_sw_va: u64 = text_va;
        let rel_sw_va: u64 = text_va + 0x40;
        let end_pc: u64 = text_va + 0x500;
        let rdata_va: u64 = mod_base + ps as u64;
        let tab64_va: u64 = rdata_va;
        let tab_rel_va: u64 = rdata_va + 0x100;
        let case_pc = |i: usize| text_va + 0x100 + (i as u64) * 0x20;
        let mut img = Mapping::new(mod_base, ps * 2).unwrap();

        // abs64 switch at `abs_sw_va`:
        //   lea rbx, [rip + tab64_va]; and ecx, 3; mov rax, [rbx + rcx*8]; jmp rax
        {
            let mut sw = Vec::new();
            let disp = (tab64_va as i64 - (abs_sw_va as i64 + 7)) as i32;
            sw.extend_from_slice(&[0x48, 0x8d, 0x1d]);
            sw.extend_from_slice(&disp.to_le_bytes());
            sw.extend_from_slice(&[0x83, 0xe1, 0x03]); // and ecx, 3
            sw.extend_from_slice(&[0x48, 0x8b, 0x04, 0xcb]); // mov rax, [rbx + rcx*8]
            sw.extend_from_slice(&[0xff, 0xe0]); // jmp rax
            img.bytes_mut()[0x1000..0x1000 + sw.len()].copy_from_slice(&sw);
        }
        // rel32 switch at `rel_sw_va`:
        //   lea rbx, [rip + tab_rel_va]; and ecx, 3; movsxd rax, [rbx + rcx*4]; add rax, rbx; jmp rax
        {
            let mut sw = Vec::new();
            let disp = (tab_rel_va as i64 - (rel_sw_va as i64 + 7)) as i32;
            sw.extend_from_slice(&[0x48, 0x8d, 0x1d]);
            sw.extend_from_slice(&disp.to_le_bytes());
            sw.extend_from_slice(&[0x83, 0xe1, 0x03]); // and ecx, 3
            sw.extend_from_slice(&[0x48, 0x63, 0x04, 0x8b]); // movsxd rax, dword ptr [rbx + rcx*4]
            sw.extend_from_slice(&[0x48, 0x01, 0xd8]); // add rax, rbx
            sw.extend_from_slice(&[0xff, 0xe0]); // jmp rax
            img.bytes_mut()[0x1040..0x1040 + sw.len()].copy_from_slice(&sw);
        }
        // 4 case handlers: `mov rdx, (i+1)*100; jmp end_pc` (preserves architectural `RAX`!)
        for i in 0..4usize {
            let pc = case_pc(i);
            let off = (pc - mod_base) as usize;
            let mut h = Vec::new();
            h.push(0xba); // mov edx, imm32
            h.extend_from_slice(&(((i as u32) + 1) * 100).to_le_bytes());
            let rel_end = (end_pc as i64 - (pc as i64 + 10)) as i32;
            h.push(0xe9);
            h.extend_from_slice(&rel_end.to_le_bytes());
            img.bytes_mut()[off..off + h.len()].copy_from_slice(&h);

            // abs64 entry
            let aoff = ps + i * 8;
            img.bytes_mut()[aoff..aoff + 8].copy_from_slice(&pc.to_le_bytes());
            // rel32 entry (relative to `tab_rel_va`)
            let roff = ps + 0x100 + i * 4;
            let rel = (pc as i64 - tab_rel_va as i64) as i32;
            img.bytes_mut()[roff..roff + 4].copy_from_slice(&rel.to_le_bytes());
        }
        // Protect `.text` RX (`PROT_READ | PROT_EXEC`) and `.rdata` R (`PROT_READ`).
        // SAFETY: `mod_base..mod_base+2*ps` is page-aligned inside `img`.
        unsafe {
            assert_eq!(
                libc::mprotect(
                    mod_base as *mut libc::c_void,
                    ps,
                    libc::PROT_READ | libc::PROT_EXEC
                ),
                0
            );
            assert_eq!(
                libc::mprotect(rdata_va as *mut libc::c_void, ps, libc::PROT_READ),
                0
            );
        }

        let make_hints = || ModuleHints {
            base: mod_base,
            end: mod_base + (ps * 2) as u64,
            readonly_ranges: vec![AddrRange::new(rdata_va, rdata_va + ps as u64)],
            exec_ranges: vec![AddrRange::new(text_va, end_pc)],
            identity: PeIdentity {
                time_date_stamp: 0x5555_6666,
                size_of_image: (ps * 2) as u32,
                checksum: 0x7777_8888,
                image_base: mod_base,
                header_hash: 0x9999_aaaa_bbbb_cccc,
            },
            ..Default::default()
        };
        let make_cache = |disk_dir: Option<std::path::PathBuf>| {
            let opts = Options {
                policy: Policy::Proven,
                features: host.features().to_core(),
                indirect_ic: true,
                inline_l1_indirect: true,
                inline_ras: true,
                fuel_poll: false,
                ..Options::default()
            };
            let cfg = Config {
                arena_size: 2 << 20,
                arenas: 2,
                l2_log2: 10,
                max_threads: 4,
                opts,
                smc: true,
                check_fuel: false,
                disk_cache: disk_dir.is_some(),
                ..Config::default()
            };
            let h = match disk_dir {
                Some(d) => MacHost::with_cache_dir(d),
                None => MacHost::new(),
            };
            Cache::new(h, cfg).unwrap()
        };
        let mut stack = vec![0u8; 0x4000];
        let sp0 = stack.as_mut_ptr() as u64 + 0x3800;
        let fetch = |pc: u64, dst: &mut [u8]| -> usize {
            if pc < text_va || pc >= end_pc {
                return 0;
            }
            let avail = ((end_pc - pc) as usize).min(dst.len());
            // SAFETY: `img` covers `[mod_base, mod_base + ps)`.
            unsafe {
                core::ptr::copy_nonoverlapping(pc as *const u8, dst.as_mut_ptr(), avail);
            }
            avail
        };
        let run_sw =
            |cache: &Cache<MacHost>, t: &mut armor_runtime::Thread, entry: u64, idx: u64| {
                t.state.gpr = [0; 16];
                t.state.gpr[4] = sp0;
                t.state.gpr[RCX] = idx;
                t.state.rip = entry;
                t.state.mxcsr = 0x1f80;
                t.state.fuel = u64::MAX / 2;
                load_flags(&mut t.state, 0x202);
                assert_eq!(cache.run(t, &fetch, Some(end_pc)), Stop::Done);
                (t.state.gpr[RAX], t.state.gpr[2]) // (RAX = target pc, RDX = handler result)
            };

        // Cold run + save `.armorcache` v9.
        let c1 = make_cache(Some(dir.clone()));
        c1.add_pe_hints(make_hints());
        let mut t1 = c1.attach().unwrap();
        for sw in [abs_sw_va, rel_sw_va] {
            for round in 0..2 {
                for i in 0..4usize {
                    let (rax, rdx) = run_sw(&c1, &mut t1, sw, i as u64);
                    assert_eq!(
                        rax,
                        case_pc(i),
                        "architectural RAX must hold exact target pc (sw={sw:#x} round={round} i={i})"
                    );
                    assert_eq!(rdx, ((i as u64) + 1) * 100);
                }
            }
        }
        assert_eq!(c1.stats.ic_patched.load(Relaxed), 0);
        assert!(c1.stats.links.load(Relaxed) >= 8);
        assert!(c1.save_disk_caches() >= 6);

        // Warm reload from `.armorcache` v9: 0 compiles, exact execution & pre-linked cases!
        let c2 = make_cache(Some(dir.clone()));
        c2.add_pe_hints(make_hints());
        let mut t2 = c2.attach().unwrap();
        for sw in [abs_sw_va, rel_sw_va] {
            for i in 0..4usize {
                let (rax, rdx) = run_sw(&c2, &mut t2, sw, i as u64);
                assert_eq!(rax, case_pc(i));
                assert_eq!(rdx, ((i as u64) + 1) * 100);
            }
        }
        assert_eq!(
            c2.stats.compiles.load(Relaxed),
            0,
            "warm `.armorcache` jump-table reload must incur 0 compiles"
        );
        assert!(c2.stats.disk_loaded.load(Relaxed) >= 6);
        assert_eq!(c2.stats.ic_patched.load(Relaxed), 0);

        // NotifyMemoryProtect(RW) invalidates both live (`c1`) and disk-loaded (`c2`) jump tables!
        // SAFETY: `rdata_va..rdata_va+ps` is page-aligned inside `img`.
        unsafe {
            assert_eq!(
                libc::mprotect(
                    rdata_va as *mut libc::c_void,
                    ps,
                    libc::PROT_READ | libc::PROT_WRITE
                ),
                0
            );
            // Mutate abs64 entry[2] to point to case 0 (`case_pc(0)`).
            let entry2 = (tab64_va + 16) as *mut u64;
            *entry2 = case_pc(0);
        }
        assert!(c1.invalidate_readonly_hints(rdata_va, rdata_va + ps as u64) >= 1);
        assert!(c2.invalidate_readonly_hints(rdata_va, rdata_va + ps as u64) >= 1);
        assert!(
            c1.stats.unlinks.load(Relaxed) >= 1,
            "live jump table unlinked on RW"
        );
        assert!(
            c2.stats.unlinks.load(Relaxed) >= 1,
            "disk-loaded jump table unlinked on RW"
        );
        assert_eq!(run_sw(&c1, &mut t1, abs_sw_va, 2), (case_pc(0), 100));
        assert_eq!(run_sw(&c2, &mut t2, abs_sw_va, 2), (case_pc(0), 100));
        c1.detach(t1);
        c2.detach(t2);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[repr(C)]
#[derive(Default)]
struct EcThunkCapture {
    args: [u64; 8],
    entry_sp: u64,
    entry_x4: u64,
    final_sp: u64,
    final_lr: u64,
    ret_rax: u64,
}

// AArch64 execution harness that expands `armor_runtime::ec_call_prepare_asm!`
// (the exact entry-thunk preparation sequence assembled into `armor_ec_call` in
// `crates/armor-arm64ec/src/ec.rs`) and branches into a real ARM64EC entry thunk
// with a signed relative offset at `[target - 4]`. Runs on real guest stack
// memory while preserving the host thread's stack and callee-saved registers.
core::arch::global_asm!(
    ".balign 16",
    "_test_armor_ec_call_bridge:",
    "  stp x29, x30, [sp, #-64]!",
    "  mov x29, sp",
    "  stp x19, x20, [sp, #16]",
    "  stp x21, x22, [sp, #32]",
    "  stp x23, x24, [sp, #48]",
    "  mov x19, sp",           // save host SP
    "  mov x20, x2",           // capture: *mut EcThunkCapture
    "  mov x21, x1",           // x64_ret: u64 (ARMOR_X64_RET)
    "  mov x22, x4",           // arity: u64 (5, 6, or 8)
    "  mov sp, x0",            // switch to guest SP (8-mod-16 or 0-mod-16)
    "  ldp x0, x1, [x3]",      // RCX, RDX
    "  ldp x2, x3, [x3, #16]", // R8, R9
    "  adr x9, L_test_ec_target",
    armor_runtime::ec_call_prepare_asm!("  mov lr, x21"),
    "  br x16",
    "",
    ".balign 4",
    ".4byte L_test_ec_entry_thunk - L_test_ec_target",
    "L_test_ec_target:",
    "  brk #0",
    "",
    ".balign 16",
    "L_test_ec_entry_thunk:",
    // Real ARM64EC entry thunk prologue on the guest stack: faults under
    // hardware SCTLR_EL1.SA0 if `sp` is not 16-byte aligned.
    "  stp x29, x30, [sp, #-16]!",
    "  add x10, sp, #16",
    "  str x10, [x20, #64]", // entry_sp
    "  str x4,  [x20, #72]", // entry_x4
    // Capture register args 1..4 (x0..x3) and stack args 5..8 ([x4, #0x20..#0x38]).
    "  stp x0, x1, [x20, #0]",
    "  stp x2, x3, [x20, #16]",
    "  ldr x10, [x4, #0x20]",
    "  ldr x11, [x4, #0x28]",
    "  ldr x12, [x4, #0x30]",
    "  ldr x13, [x4, #0x38]",
    "  stp x10, x11, [x20, #32]",
    "  stp x12, x13, [x20, #48]",
    // Weighted checksum of the first `arity` (x22) args into x8 (RAX).
    "  mov x8, #0",
    "  mov x14, #0",
    "5:",
    "  cmp x14, x22",
    "  b.hs 6f",
    "  ldr x15, [x20, x14, lsl #3]",
    "  add x10, x14, #1",
    "  madd x8, x15, x10, x8",
    "  add x14, x14, #1",
    "  b 5b",
    "6:",
    // Epilogue restores guest SP and LR, then hands off as `RetToEntryThunk`.
    "  ldp x29, x30, [sp], #16",
    "  mov x10, sp",
    "  str x10, [x20, #80]", // final_sp
    "  str x30, [x20, #88]", // final_lr
    "  str x8,  [x20, #96]", // ret_rax
    "  mov sp, x19",         // restore host SP
    "  ldp x23, x24, [sp, #48]",
    "  ldp x21, x22, [sp, #32]",
    "  ldp x19, x20, [sp, #16]",
    "  ldp x29, x30, [sp], #64",
    "  ret",
);

unsafe extern "C" {
    fn test_armor_ec_call_bridge(
        guest_sp: u64,
        x64_ret: u64,
        capture: *mut EcThunkCapture,
        reg_args: *const [u64; 4],
        arity: u64,
    );
}

/// Regression test for misaligned x64→ARM64EC entry-thunk calls (5, 6, and 8
/// arguments, both aligned `sp % 16 == 8` and misaligned `sp % 16 == 0` at
/// thunk entry): executes real translated x86-64 callers via `armor-runtime`,
/// dispatches into a real AArch64 ARM64EC entry thunk through the shared
/// `armor_runtime::ec_call_prepare_asm!` sequence used by `armor_ec_call`,
/// verifies every stack argument `[x4, #0x20..#0x38]` and 16-byte thunk SP
/// alignment, and completes misaligned returns through a real translated
/// `ARMOR_X64_RET` (`0xc3` `ret`) page back into the x86-64 caller.
#[test]
fn arm64ec_entry_thunk_5_6_8_args_aligned_and_misaligned_rsp() {
    use armor_core::Options;
    use armor_runtime::{Cache, Config, Stop};

    const CODE_VA: u64 = 0x2_0000_0000;
    const X64_RET_VA: u64 = 0x2_0001_0000;
    const EC_TARGET_VA: u64 = 0x2_0002_0000;

    fn emit_mov_r64_imm64(code: &mut Vec<u8>, reg: u8, imm: u64) {
        let rex = 0x48 | ((reg >> 3) & 1);
        code.push(rex);
        code.push(0xb8 | (reg & 7));
        code.extend_from_slice(&imm.to_le_bytes());
    }

    fn emit_store_rsp_disp8_rax(code: &mut Vec<u8>, disp: u8) {
        // mov [rsp + disp], rax
        code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, disp]);
    }

    let cfg = Config {
        arena_size: 4 << 20,
        arenas: 2,
        l2_log2: 12,
        max_threads: 4,
        opts: Options::default(),
        smc: false,
        ..Config::default()
    };
    let cache = Cache::new(MacHost::new(), cfg).expect("cache");
    let mut thread = cache.attach().expect("attach");
    let mut stack = vec![0u8; 0x8000];
    let stack_top = (stack.as_mut_ptr() as u64 + 0x4000) & !15;
    let x64_ret_page = [0xc3u8]; // ARMOR_X64_RET: single x64 `ret`

    for arity in [5usize, 6, 8] {
        for misaligned in [false, true] {
            let args: [u64; 8] = core::array::from_fn(|i| {
                0x1100_0000_0000_0000u64
                    | ((arity as u64) << 40)
                    | (u64::from(misaligned) << 32)
                    | ((i as u64 + 1) * 0x0101_0101)
            });

            let mut code = Vec::new();
            // Allocate 64 bytes (32B home space + 4 stack arg slots), plus an
            // extra 8 bytes when `misaligned` so pre-CALL RSP is 8 mod 16 and
            // post-CALL SP at thunk entry is 16-byte aligned (`sp % 16 == 0`).
            let frame_sub: u8 = if misaligned { 0x48 } else { 0x40 };
            code.extend_from_slice(&[0x48, 0x83, 0xec, frame_sub]); // sub rsp, frame_sub

            // Poison the 32-byte x64 home space [rsp+0x00..0x20) so any off-by-8
            // shift in `x4` reads a poison value instead of stack argument 5.
            for slot in 0..4u8 {
                emit_mov_r64_imm64(&mut code, 0, 0xdead_beef_cafe_0000 | u64::from(slot));
                emit_store_rsp_disp8_rax(&mut code, slot * 8);
            }
            // Write stack arguments 5..8 into [rsp+0x20..0x38].
            for (i, &arg) in args.iter().enumerate().skip(4) {
                let v = if i < arity {
                    arg
                } else {
                    0xbad0_0000_0000_0000 | i as u64
                };
                emit_mov_r64_imm64(&mut code, 0, v);
                emit_store_rsp_disp8_rax(&mut code, 0x20 + ((i - 4) as u8) * 8);
            }
            // Load register arguments 1..4 (RCX=1, RDX=2, R8=8, R9=9).
            emit_mov_r64_imm64(&mut code, 1, args[0]);
            emit_mov_r64_imm64(&mut code, 2, args[1]);
            emit_mov_r64_imm64(&mut code, 8, args[2]);
            emit_mov_r64_imm64(&mut code, 9, args[3]);

            // call EC_TARGET_VA
            let call_next_va = CODE_VA + code.len() as u64 + 5;
            let rel = (EC_TARGET_VA as i64 - call_next_va as i64) as i32;
            code.push(0xe8);
            code.extend_from_slice(&rel.to_le_bytes());

            // Post-CALL continuation: capture restored RSP into R12, mix a
            // post-return marker into RAX, tear down frame, and reach `end_va`.
            code.extend_from_slice(&[0x49, 0x89, 0xe4]); // mov r12, rsp
            code.extend_from_slice(&[0x48, 0x83, 0xc0, 0x77]); // add rax, 0x77
            code.extend_from_slice(&[0x48, 0x83, 0xc4, frame_sub]); // add rsp, frame_sub
            let end_va = CODE_VA + code.len() as u64;

            cache.invalidate(None, CODE_VA, CODE_VA + 0x1000);
            let fetch = |pc: u64, dst: &mut [u8]| -> usize {
                if pc >= CODE_VA && pc < end_va {
                    let off = (pc - CODE_VA) as usize;
                    let n = (code.len() - off).min(dst.len());
                    dst[..n].copy_from_slice(&code[off..off + n]);
                    n
                } else if pc == X64_RET_VA {
                    dst[0] = x64_ret_page[0];
                    1
                } else {
                    0
                }
            };

            let pre_call_rsp = stack_top - u64::from(frame_sub);
            thread.state.gpr = [0; 16];
            thread.state.gpr[4] = stack_top;
            thread.state.rip = CODE_VA;
            thread.state.mxcsr = 0x1f80;
            thread.state.fuel = 100_000;
            load_flags(&mut thread.state, 0x202);

            // Step 1: x86-64 caller sets up args and calls EC_TARGET_VA.
            assert_eq!(
                cache.run(&mut thread, &fetch, Some(EC_TARGET_VA)),
                Stop::Done,
                "caller must reach EC_TARGET_VA (arity={arity} misaligned={misaligned})"
            );
            let call_entry_sp = thread.state.gpr[4];
            assert_eq!(
                call_entry_sp,
                pre_call_rsp - 8,
                "CALL must push 8-byte return address"
            );
            assert_eq!(
                call_entry_sp & 15,
                if misaligned { 0 } else { 8 },
                "SP alignment at thunk entry"
            );

            // Step 2: execute the shared `ec_call_prepare_asm!` sequence + real AArch64 entry thunk.
            let reg_args = [
                thread.state.gpr[1], // RCX
                thread.state.gpr[2], // RDX
                thread.state.gpr[8], // R8
                thread.state.gpr[9], // R9
            ];
            let mut cap = EcThunkCapture::default();
            // SAFETY: `call_entry_sp` lies inside our aligned `stack` buffer with
            // plenty of headroom below for the thunk's 16-byte frame; `cap` and
            // `reg_args` are valid locals.
            unsafe {
                test_armor_ec_call_bridge(
                    call_entry_sp,
                    X64_RET_VA,
                    &mut cap,
                    &reg_args,
                    arity as u64,
                );
            }

            assert_eq!(
                cap.entry_sp & 15,
                0,
                "entry thunk must see 16B-aligned SP (arity={arity} misaligned={misaligned})"
            );
            assert_eq!(
                cap.entry_x4, pre_call_rsp,
                "x4 must point to 32B home space above return address (arity={arity} misaligned={misaligned})"
            );
            for (i, &want) in args[..arity].iter().enumerate() {
                assert_eq!(
                    cap.args[i],
                    want,
                    "arg {} mismatch (arity={arity} misaligned={misaligned})",
                    i + 1
                );
            }
            if misaligned {
                assert_eq!(
                    cap.final_lr, X64_RET_VA,
                    "misaligned call must return via ARMOR_X64_RET"
                );
                assert_eq!(cap.final_sp, call_entry_sp);
            } else {
                assert_eq!(cap.final_lr, call_next_va);
                assert_eq!(cap.final_sp, pre_call_rsp);
            }

            // Step 3: resume x86-64 at `final_lr` (direct `call_next_va` when aligned,
            // or translated `ARMOR_X64_RET` `0xc3` popping `[final_sp]` when misaligned).
            thread.state.rip = cap.final_lr;
            thread.state.gpr[4] = cap.final_sp;
            thread.state.gpr[0] = cap.ret_rax;
            thread.state.fuel = 100_000;
            assert_eq!(
                cache.run(&mut thread, &fetch, Some(end_va)),
                Stop::Done,
                "x64 caller must resume cleanly through {} (arity={arity} misaligned={misaligned})",
                if misaligned {
                    "ARMOR_X64_RET"
                } else {
                    "direct LR"
                }
            );

            let expected_sum: u64 = args[..arity].iter().enumerate().fold(0u64, |acc, (i, &v)| {
                acc.wrapping_add(v.wrapping_mul(i as u64 + 1))
            });
            assert_eq!(
                thread.state.gpr[0],
                expected_sum.wrapping_add(0x77),
                "return value + post-CALL continuation (arity={arity} misaligned={misaligned})"
            );
            assert_eq!(
                thread.state.gpr[12], pre_call_rsp,
                "post-CALL RSP must match pre-CALL RSP (arity={arity} misaligned={misaligned})"
            );
            assert_eq!(
                thread.state.gpr[4], stack_top,
                "final caller RSP after epilogue (arity={arity} misaligned={misaligned})"
            );
        }
    }

    cache.detach(thread);
}

/// Swing #3: deduplicating overlapping non-loop CFG tails against compiled L2
/// entries shrinks emitted hot code on overlapping prefixes, preserves in-region
/// loops whose interior is already in L2, and round-trips cleanly via `.armorcache`.
#[test]
fn tail_dedup_runtime_links_shrinks_icache_preserves_loops_and_diskcache() {
    use armor_core::policy::AddrRange;
    use armor_runtime::hints::{ModuleHints, PeIdentity};
    use core::sync::atomic::Ordering::Relaxed;
    let _g = lock();

    let mut mem = vec![0u8; 0x8000];
    let guest_base = mem.as_mut_ptr() as u64;
    let stack_esp: u32 = 0x7000;
    let mut host_stack = vec![0u8; 0x4000];
    let host_sp = host_stack.as_mut_ptr() as u64 + 0x3800;

    // Guest layout at 0x40_1000:
    //   Prefix P (0x00..0x0d): test eax, eax; jz tail; add eax, 1; add ebx, 2; add edx, 3
    //   Shared Tail T (0x0d..0x29): 9x `add eax, 5`; `jmp end` (0x40)
    //   Loop L (0x2c..0x38): test eax, eax; jz mid; add eax, 1; mid: dec ecx; jnz L; jmp end
    //   end (0x40): nop
    let mut code = vec![0x90u8; 0x40];
    let p_bytes: [u8; 13] = [
        0x85, 0xc0, // test eax, eax
        0x74, 0x09, // jz 0x0d
        0x83, 0xc0, 0x01, // add eax, 1
        0x83, 0xc3, 0x02, // add ebx, 2
        0x83, 0xc2, 0x03, // add edx, 3
    ];
    code[0x00..0x0d].copy_from_slice(&p_bytes);
    let mut off = 0x0d;
    for _ in 0..9 {
        code[off..off + 3].copy_from_slice(&[0x83, 0xc0, 0x05]);
        off += 3;
    }
    let rel_end = (0x40isize - (off as isize + 2)) as i8;
    code[off..off + 2].copy_from_slice(&[0xeb, rel_end as u8]);
    let l_bytes: [u8; 12] = [
        0x85, 0xc0, 0x74, 0x03, 0x83, 0xc0, 0x01, 0x49, 0x75, 0xf6, 0xeb, 0x08,
    ];
    code[0x2c..0x38].copy_from_slice(&l_bytes);

    let gbase: u64 = 0x40_1000;
    let p_pc = gbase;
    let t_pc = gbase + 0x0d;
    let l_pc = gbase + 0x2c;
    let mid_pc = gbase + 0x33;
    let end_pc = gbase + 0x40;
    let fetch = slice_fetch(gbase, &code);

    let make_cache = |dir: Option<std::path::PathBuf>| {
        let mut h = MacHost::new();
        h.cache_dir = dir;
        Cache::new(
            h,
            Config {
                arena_size: 1 << 20,
                arenas: 2,
                l2_log2: 8,
                max_threads: 4,
                opts: Options {
                    mode: armor_core::Mode::X86,
                    guest_base,
                    in_region_loops: true,
                    indirect_ic: true,
                    inline_l1_indirect: true,
                    fuel_poll: false,
                    ..Options::default()
                },
                smc: false,
                check_fuel: false,
                disk_cache: true,
                ..Config::default()
            },
        )
        .unwrap()
    };

    // Baseline: compile P cold (before T is in L2) -> duplicates T inside P.
    let c_cold = make_cache(None);
    let mut t_cold = c_cold.attach().unwrap();
    t_cold.state.rip = p_pc;
    t_cold.state.gpr[0] = 1;
    t_cold.state.gpr[4] = host_sp;
    t_cold.state.set_esp(stack_esp);
    t_cold.state.mxcsr = 0x1f80;
    assert_eq!(c_cold.run(&mut t_cold, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t_cold.state.gpr[0] & 0xffff_ffff, 47);
    let p_cold_reg = c_cold
        .index()
        .region_at(c_cold.lookup(p_pc).unwrap())
        .unwrap();
    let p_cold_hot = p_cold_reg.end - p_cold_reg.entry;
    c_cold.detach(t_cold);

    // Dedup cache: compile T first, then P (both taken & fallthrough), then prime
    // `mid_pc` before compiling loop L, then save and warm-reload `.armorcache`.
    let dir = std::env::temp_dir().join(format!("armor-tail-dedup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let hints = ModuleHints {
        base: 0x40_0000,
        end: 0x40_2000,
        identity: PeIdentity {
            image_base: 0x40_0000,
            size_of_image: 0x2000,
            time_date_stamp: 0x3344_5566,
            checksum: 0x7788_99aa,
            header_hash: 0xaabb_ccdd_eeff_0011,
        },
        exec_ranges: vec![AddrRange::new(0x40_1000, 0x40_2000)],
        code_ranges: vec![AddrRange::new(0x40_1000, 0x40_2000)],
        ..ModuleHints::default()
    };

    let c1 = make_cache(Some(dir.clone()));
    c1.add_pe_hints(hints.clone());
    let mut t1 = c1.attach().unwrap();
    t1.state.gpr[4] = host_sp;
    t1.state.set_esp(stack_esp);
    t1.state.mxcsr = 0x1f80;
    // 1. Prime T in L2.
    t1.state.rip = t_pc;
    t1.state.gpr[0] = 0;
    assert_eq!(c1.run(&mut t1, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 45);
    // 2. Compile P while T is in L2: both non-zero (fallthrough) and zero (jz) paths exact.
    t1.state.rip = p_pc;
    t1.state.gpr[0] = 1;
    assert_eq!(c1.run(&mut t1, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 47);
    t1.state.rip = p_pc;
    t1.state.gpr[0] = 0;
    assert_eq!(c1.run(&mut t1, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 45);
    let p_dedup_reg = c1.index().region_at(c1.lookup(p_pc).unwrap()).unwrap();
    let p_dedup_hot = p_dedup_reg.end - p_dedup_reg.entry;
    assert_eq!(
        p_dedup_reg.guest_len, 0x0d,
        "P must stop right at compiled tail T instead of duplicating T"
    );
    assert!(
        p_dedup_hot < p_cold_hot,
        "dedup P hot bytes ({p_dedup_hot}) must be strictly smaller than cold P ({p_cold_hot})"
    );
    // 3. Prime interior `mid_pc` in L2, then compile loop L -> L must stay a full loop!
    t1.state.rip = mid_pc;
    t1.state.gpr[0] = 1;
    t1.state.gpr[1] = 1;
    assert_eq!(c1.run(&mut t1, &fetch, Some(end_pc)), Stop::Done);
    assert!(c1.lookup(mid_pc).is_some());
    t1.state.rip = l_pc;
    t1.state.gpr[0] = 1;
    t1.state.gpr[1] = 10;
    assert_eq!(c1.run(&mut t1, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t1.state.gpr[0] & 0xffff_ffff, 11);
    let l_reg = c1.index().region_at(c1.lookup(l_pc).unwrap()).unwrap();
    assert_eq!(
        l_reg.guest_len, 12,
        "loop L must include its full body + back-edge even when mid_pc is in L2"
    );
    assert!(c1.save_disk_caches() >= 3);
    c1.detach(t1);

    // 4. Warm reload from `.armorcache`: 0 compiles, exact execution on P, T, L!
    let c2 = make_cache(Some(dir.clone()));
    c2.add_pe_hints(hints);
    let mut t2 = c2.attach().unwrap();
    t2.state.gpr[4] = host_sp;
    t2.state.set_esp(stack_esp);
    t2.state.mxcsr = 0x1f80;
    t2.state.rip = p_pc;
    t2.state.gpr[0] = 1;
    assert_eq!(c2.run(&mut t2, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t2.state.gpr[0] & 0xffff_ffff, 47);
    t2.state.rip = l_pc;
    t2.state.gpr[0] = 1;
    t2.state.gpr[1] = 10;
    assert_eq!(c2.run(&mut t2, &fetch, Some(end_pc)), Stop::Done);
    assert_eq!(t2.state.gpr[0] & 0xffff_ffff, 11);
    assert_eq!(c2.stats.compiles.load(Relaxed), 0);
    c2.detach(t2);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression for Skyrim SE startup crash `Internal("unbalanced trap stub")`:
/// end-to-end execution on both `Mode::X64` and `Mode::X86` of sunk cold
/// `CallDirect` and `Trap` (`int3`) arms containing `TsoChecked` (unwindless)
/// loads and stores — exercising the hot skip path, the unaligned 16B-crossing
/// inner `TrapBegin..TrapEnd` slow path, the inner `FaultBegin..FaultEnd` fault
/// path, and the cold `int3` breakpoint trap path.
#[test]
fn sunk_cold_call_and_trap_arms_with_tso_checked_execute_and_fault_exact() {
    use armor_runtime::hints::ModuleHints;
    let _g = lock();

    // 1. 64-bit (`Mode::X64`) with unwindless `no_unwind_ranges` (`TsoChecked`!):
    //  0: 85 c0              test eax, eax
    //  2: 75 0b              jnz 15 (hot)
    //  4: 48 8b 0b           mov rcx, [rbx]    ; TsoChecked (nested Trap + Fault)
    //  7: 48 89 0a           mov [rdx], rcx    ; TsoChecked (nested Trap + Fault)
    // 10: e8 07 00 00 00     call 22 (callee)  ; cold CallDirect -> sunk!
    // 15: 83 c0 01           add eax, 1        ; hot fallthrough
    // 18: eb 0a              jmp 30 (end)
    // 20..22: nop
    // 22: 48 83 c0 0a        add rax, 10       ; callee
    // 26: c3                 ret
    // 27..30: nop
    #[rustfmt::skip]
    let x64_call: [u8; 30] = [
        0x85, 0xc0, 0x75, 0x0b, 0x48, 0x8b, 0x0b, 0x48, 0x89, 0x0a,
        0xe8, 0x07, 0x00, 0x00, 0x00,
        0x83, 0xc0, 0x01, 0xeb, 0x0a, 0x90, 0x90,
        0x48, 0x83, 0xc0, 0x0a, 0xc3, 0x90, 0x90, 0x90,
    ];
    // 64-bit cold `int3` trap arm:
    //  0: 85 c0              test eax, eax
    //  2: 75 07              jnz 11 (hot)
    //  4: 48 8b 0b           mov rcx, [rbx]
    //  7: 48 89 0a           mov [rdx], rcx
    // 10: cc                 int3              ; cold Trap -> sunk!
    // 11: 83 c0 01           add eax, 1
    // 14: 90                 nop
    #[rustfmt::skip]
    let x64_trap: [u8; 15] = [
        0x85, 0xc0, 0x75, 0x07, 0x48, 0x8b, 0x0b, 0x48, 0x89, 0x0a, 0xcc,
        0x83, 0xc0, 0x01, 0x90,
    ];
    let base64 = 0x1_8000_65e0u64;
    let hints64 = ModuleHints {
        base: 0x1_8000_0000,
        end: 0x1_8001_0000,
        unwind_ranges: Some(Vec::new().into()),
        ..ModuleHints::default()
    };
    let cache64 = Cache::new(
        MacHost::new(),
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: Options {
                mode: armor_core::Mode::X64,
                policy: armor_core::policy::Policy::Proven,
                indirect_ic: true,
                inline_ras: true,
                inline_ras_push: true,
                fuel_poll: false,
                ..Options::default()
            },
            smc: false,
            check_fuel: false,
            ..Config::default()
        },
    )
    .unwrap();
    cache64.add_pe_hints(hints64);
    let mut stack64 = vec![0u8; 0x8000];
    let sp64 = (stack64.as_mut_ptr() as u64 + 0x6000) & !15;
    // 64-byte buffer with 16-byte-crossing unaligned offsets (+13 and +29)!
    let mut buf64 = vec![0u8; 64];
    let bptr = ((buf64.as_mut_ptr() as u64) + 15) & !15;
    let src_unaligned = bptr + 13; // 8B crosses 16B boundary!
    let dst_unaligned = bptr + 29; // 8B crosses 16B boundary!
    // SAFETY: `src_unaligned..src_unaligned+8` lies inside `buf64`.
    unsafe { (src_unaligned as *mut u64).write_unaligned(0x1122_3344_5566_7788) };

    fault::install().unwrap();
    let mut t64 = cache64.attach().unwrap();
    let (jit_lo, jit_hi) = cache64.code_range();
    let _armed = fault::arm(fault::Ctx {
        jit_lo,
        jit_hi,
        trap_glue: t64.state.glue_trap,
        index: cache64.index(),
        mem_lo: 0,
        mem_hi: 0,
        smc: core::ptr::null(),
    });
    let f_call64 = slice_fetch(base64, &x64_call);
    // (a) Hot skip path (`eax = 5 != 0`).
    t64.state.rip = base64;
    t64.state.gpr[0] = 5;
    t64.state.gpr[4] = sp64;
    t64.state.mxcsr = 0x1f80;
    assert_eq!(
        cache64.run(&mut t64, &f_call64, Some(base64 + 30)),
        Stop::Done
    );
    assert_eq!(t64.state.gpr[0], 6);

    // (b) Cold CallDirect arm with 16B-crossing unaligned TsoChecked load & store!
    t64.state.rip = base64;
    t64.state.gpr[0] = 0;
    t64.state.gpr[3] = src_unaligned;
    t64.state.gpr[2] = dst_unaligned;
    t64.state.gpr[4] = sp64;
    assert_eq!(
        cache64.run(&mut t64, &f_call64, Some(base64 + 30)),
        Stop::Done
    );
    assert_eq!(t64.state.gpr[0], 11); // callee +10, then hot +1
    assert_eq!(t64.state.gpr[1], 0x1122_3344_5566_7788);
    assert_eq!(
        // SAFETY: `dst_unaligned..dst_unaligned+8` lies inside `buf64`.
        unsafe { (dst_unaligned as *const u64).read_unaligned() },
        0x1122_3344_5566_7788
    );

    // (c) Aligned & unaligned faults inside sunk cold CallDirect arm (`rbx = 0`
    //     hits `fl_fast`, `rbx = 15` takes nested `TrapBegin..TrapEnd` slow path
    //     and hits `fl_slow`) -> both must recover exact `Access` Fault!
    for bad_addr in [0u64, 15u64] {
        t64.state.rip = base64;
        t64.state.gpr[0] = 0;
        t64.state.gpr[1] = 0xaaaa;
        t64.state.gpr[3] = bad_addr;
        t64.state.gpr[2] = dst_unaligned;
        t64.state.gpr[4] = sp64;
        assert_eq!(
            cache64.run(&mut t64, &f_call64, Some(base64 + 30)),
            Stop::Fault {
                reason: armor_core::state::Reason::Access,
                rip: base64 + 4,
            }
        );
        assert_eq!(t64.state.gpr[1], 0xaaaa, "pre-fault rcx must be exact");
    }

    // (d) Cold `int3` Trap arm with unaligned TsoChecked load & store!
    let base64_t = base64 + 0x100;
    let f_trap64 = slice_fetch(base64_t, &x64_trap);
    // SAFETY: inside `buf64`.
    unsafe { (dst_unaligned as *mut u64).write_unaligned(0) };
    t64.state.rip = base64_t;
    t64.state.gpr[0] = 0;
    t64.state.gpr[3] = src_unaligned;
    t64.state.gpr[2] = dst_unaligned;
    t64.state.gpr[4] = sp64;
    assert_eq!(
        cache64.run(&mut t64, &f_trap64, Some(base64_t + 15)),
        Stop::Fault {
            reason: armor_core::state::Reason::Breakpoint,
            rip: base64_t + 11,
        }
    );
    assert_eq!(t64.state.gpr[1], 0x1122_3344_5566_7788);
    assert_eq!(
        // SAFETY: `dst_unaligned..dst_unaligned+8` lies inside `buf64`.
        unsafe { (dst_unaligned as *const u64).read_unaligned() },
        0x1122_3344_5566_7788
    );
    drop(_armed);
    cache64.detach(t64);

    // 2. 32-bit (`Mode::X86`) with unwindless `no_unwind_ranges`:
    #[rustfmt::skip]
    let x86_call: [u8; 27] = [
        0x85, 0xc0, 0x75, 0x09, 0x8b, 0x0b, 0x89, 0x0a,
        0xe8, 0x07, 0x00, 0x00, 0x00,
        0x83, 0xc0, 0x01, 0xeb, 0x09, 0x90, 0x90,
        0x83, 0xc0, 0x0a, 0xc3, 0x90, 0x90, 0x90,
    ];
    let mut mem32 = vec![0u8; 0x8000];
    let guest_base = mem32.as_mut_ptr() as u64;
    let base32 = 0x40_1000u64;
    let hints32 = ModuleHints {
        base: 0x40_0000,
        end: 0x40_2000,
        unwind_ranges: Some(Vec::new().into()),
        ..ModuleHints::default()
    };
    let cache32 = Cache::new(
        MacHost::new(),
        Config {
            arena_size: 1 << 20,
            arenas: 2,
            l2_log2: 8,
            max_threads: 4,
            opts: Options {
                mode: armor_core::Mode::X86,
                guest_base,
                policy: armor_core::policy::Policy::Proven,
                indirect_ic: true,
                inline_ras: false,
                inline_ras_push: true,
                fuel_poll: false,
                ..Options::default()
            },
            smc: false,
            check_fuel: false,
            ..Config::default()
        },
    )
    .unwrap();
    cache32.add_pe_hints(hints32);
    let mut t32 = cache32.attach().unwrap();
    // Write unaligned 4B crossing 16B boundary inside `mem32`.
    let src32 = 0x100du32;
    let dst32 = 0x101du32;
    mem32[src32 as usize..src32 as usize + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    let f_call32 = slice_fetch(base32, &x86_call);
    t32.state.rip = base32;
    t32.state.gpr[0] = 0;
    t32.state.gpr[3] = u64::from(src32);
    t32.state.gpr[2] = u64::from(dst32);
    t32.state.gpr[4] = sp64;
    t32.state.set_esp(0x7000);
    t32.state.mxcsr = 0x1f80;
    assert_eq!(
        cache32.run(&mut t32, &f_call32, Some(base32 + 27)),
        Stop::Done
    );
    assert_eq!(t32.state.gpr[0] & 0xffff_ffff, 11);
    assert_eq!(t32.state.gpr[1] & 0xffff_ffff, 0xdead_beef);
    assert_eq!(
        u32::from_le_bytes(
            mem32[dst32 as usize..dst32 as usize + 4]
                .try_into()
                .unwrap()
        ),
        0xdead_beef
    );
    cache32.detach(t32);
}
