//! Page protection classifiers, guest memory access validation, 39-bit / 48-bit
//! VA untracked-mapping fallback, and native misaligned atomic emulation logic.

use crate::context::STATUS_GUARD_PAGE_VIOLATION;
use crate::vm_cache::{
    MEM_COMMIT, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
    PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
};
use armor_runtime::Prot;
use armor_runtime::unaligned::{Kind, decode, emulate};

/// Minimum address for Wine's upper 48-bit native Linux mapping fallback
/// (Mesa/Vulkan/GL mappings outside Wine's 47-bit virtual table on 48-bit-VA hosts).
pub const UPPER_NATIVE_VA_MIN: u64 = 0x0000_7fff_ffff_0000;

/// Access Violation NTSTATUS.
pub const STATUS_ACCESS_VIOLATION: u64 = 0xC000_0005;

/// A Windows `PAGE_*` value as a [`Prot`] (write-copy counts as writable).
pub fn win_prot(p: u32) -> Option<Prot> {
    Some(match p & 0xff {
        PAGE_NOACCESS => Prot::None,
        PAGE_READONLY => Prot::Read,
        PAGE_READWRITE | PAGE_WRITECOPY => Prot::ReadWrite,
        PAGE_EXECUTE | PAGE_EXECUTE_READ => Prot::ReadExec,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => Prot::ReadWriteExec,
        _ => return None,
    })
}

/// True iff `protect` allows reading and is not a `PAGE_GUARD`.
pub fn is_readable_prot(protect: u32) -> bool {
    (protect & PAGE_GUARD) == 0
        && matches!(
            protect & 0xff,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY
        )
}

/// True iff `protect` allows writing (including write-copy).
pub fn is_writable_prot(protect: u32) -> bool {
    matches!(
        protect & 0xff,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

/// True iff `protect` allows writing and is not a `PAGE_GUARD`: used as
/// `writable_new` for `Cache::end_protect` / `end_commit` so `RWX | PAGE_GUARD`
/// clears Checked and prevents the sweep from reading a guard page under `PageLock`.
pub fn is_writable_non_guard_prot(protect: u32) -> bool {
    (protect & PAGE_GUARD) == 0 && is_writable_prot(protect)
}

/// True iff `protect` allows instruction execution and is not a `PAGE_GUARD`.
pub fn is_exec_prot(protect: u32) -> bool {
    (protect & PAGE_GUARD) == 0
        && matches!(
            protect & 0xff,
            PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

/// `MEM_COMMIT` sets the pages' protection; `MEM_RESET` / `MEM_RESET_UNDO`
/// ignore the protection argument.
pub fn commit_sets_protection(ty: u32) -> bool {
    const MEM_RESET: u32 = 0x8_0000;
    const MEM_RESET_UNDO: u32 = 0x100_0000;
    ty & MEM_COMMIT != 0 && ty & (MEM_RESET | MEM_RESET_UNDO) == 0
}

/// True iff `addr` lies in the upper 48-bit user VA range above Wine's 47-bit
/// limit (`[0x7fff_ffff_0000, 2^48)`).
pub fn is_upper_48bit_native_va(addr: u64) -> bool {
    addr >= UPPER_NATIVE_VA_MIN && (addr >> 48) == 0
}

/// Check every page of `[lo, hi)` is committed, non-guard, readable and (if
/// `write`) writable. On failure returns `(NTSTATUS, faulting_addr)`; calls
/// `clear_guard(page, new_protect)` to clear one-shot `PAGE_GUARD` if that
/// caused the fault.
///
/// On 48-bit-VA hosts, native Linux driver mappings at `>= 0x7fff_ffff_0000`
/// (outside Wine's 47-bit virtual table) are accepted when `linux_mapped`
/// confirms the page is mapped. On 39-bit-VA kernels, native mappings sit
/// below `0x7fff_ffff_0000` so this returns `Err((STATUS_ACCESS_VIOLATION, at))`
/// and [`should_retry_split`] handles plain loads/stores.
pub fn check_access_with(
    lo: u64,
    hi: u64,
    write: bool,
    query: impl Fn(u64) -> Option<(u64, u64, u32, u32)>,
    clear_guard: impl Fn(u64, u32),
    linux_mapped: impl Fn(u64) -> bool,
) -> Result<(), (u64, u64)> {
    let mut at = lo;
    while at < hi {
        let Some((base, size, state, protect)) = query(at) else {
            if is_upper_48bit_native_va(at) && linux_mapped(at & !0xfff) {
                at = (at & !0xfff).saturating_add(4096);
                continue;
            }
            return Err((STATUS_ACCESS_VIOLATION, at));
        };
        if state != MEM_COMMIT {
            return Err((STATUS_ACCESS_VIOLATION, at));
        }
        if protect & PAGE_GUARD != 0 {
            clear_guard(at & !0xfff, protect & !PAGE_GUARD);
            return Err((STATUS_GUARD_PAGE_VIOLATION, at));
        }
        let prot = protect & 0xff;
        let ok = if write {
            is_writable_prot(prot)
        } else {
            !matches!(prot, 0 | PAGE_NOACCESS | PAGE_EXECUTE)
        };
        if !ok {
            return Err((STATUS_ACCESS_VIOLATION, at));
        }
        let next = base.saturating_add(size);
        if next <= at {
            return Err((STATUS_ACCESS_VIOLATION, at));
        }
        at = next;
    }
    Ok(())
}

/// Wine has no committed view at `addr`, yet Linux maps its page: a native
/// mapping (Mesa/Vulkan/GL buffers) or a reservation, whose access only the
/// hardware knows.
pub fn untracked_mapped_with(
    addr: u64,
    query: impl Fn(u64) -> Option<(u64, u64, u32, u32)>,
    linux_mapped: impl Fn(u64) -> bool,
) -> bool {
    query(addr).is_none_or(|(_, _, state, _)| state != MEM_COMMIT) && linux_mapped(addr & !0xfff)
}

/// Decide whether a failed `check_access_with` on a translated unaligned access
/// should be retried split via `mark_unaligned` + recovery stub (commit `7ff14ae`).
///
/// Only plain `Load` / `Store` that failed with `STATUS_ACCESS_VIOLATION` on a
/// page Wine has no committed view for (yet Linux maps) qualify. RMWs (`Swap`,
/// `Rmw`, `Cas`), `PAGE_GUARD` faults, and committed pages Wine explicitly
/// denies (e.g. `PAGE_READONLY` store) keep the fault path.
pub fn should_retry_split(
    kind: Kind,
    fault_code: u64,
    fault_addr: u64,
    query: impl Fn(u64) -> Option<(u64, u64, u32, u32)>,
    linux_mapped: impl Fn(u64) -> bool,
) -> bool {
    kind.is_plain()
        && fault_code == STATUS_ACCESS_VIOLATION
        && untracked_mapped_with(fault_addr, query, linux_mapped)
}

/// Emulate a native EC misaligned acquire/release or LSE atomic instruction
/// (`native_unaligned` core logic): decode `insn`, bounds-check `[at, end)`
/// against `check_access_with`, and emulate into `regs` if permitted.
///
/// Returns `true` when the instruction was decoded, passed access checks, and
/// was emulated (caller advances PC by 4). Returns `false` to pass the
/// exception on untouched.
///
/// # Safety
/// Every address range for which `query` / `linux_mapped` reports valid access
/// must be actually readable (and writable when `write == true`) in this
/// process's address space.
pub unsafe fn try_emulate_native_unaligned(
    insn: u32,
    regs: &mut [u64; 32],
    query: impl Fn(u64) -> Option<(u64, u64, u32, u32)>,
    clear_guard: impl Fn(u64, u32),
    linux_mapped: impl Fn(u64) -> bool,
) -> bool {
    let Some(acc) = decode(insn) else {
        return false;
    };
    let at = regs[acc.rn].wrapping_add(acc.offset as u64);
    let Some(end) = at.checked_add(1 << acc.size) else {
        return false;
    };
    if check_access_with(
        at,
        end,
        !acc.kind.is_load(),
        query,
        clear_guard,
        linux_mapped,
    )
    .is_err()
    {
        return false;
    }
    // SAFETY: `check_access_with` verified `[at, end)` is committed with the required access.
    unsafe { emulate(acc, regs) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    #[test]
    fn protection_classifiers_match_windows_constants() {
        assert_eq!(win_prot(PAGE_NOACCESS), Some(Prot::None));
        assert_eq!(win_prot(PAGE_READONLY), Some(Prot::Read));
        assert_eq!(win_prot(PAGE_READWRITE), Some(Prot::ReadWrite));
        assert_eq!(win_prot(PAGE_WRITECOPY), Some(Prot::ReadWrite));
        assert_eq!(win_prot(PAGE_EXECUTE), Some(Prot::ReadExec));
        assert_eq!(win_prot(PAGE_EXECUTE_READ), Some(Prot::ReadExec));
        assert_eq!(win_prot(PAGE_EXECUTE_READWRITE), Some(Prot::ReadWriteExec));
        assert_eq!(win_prot(PAGE_EXECUTE_WRITECOPY), Some(Prot::ReadWriteExec));
        assert_eq!(win_prot(0), None);
        assert_eq!(win_prot(0x99), None);

        assert!(is_readable_prot(PAGE_READONLY));
        assert!(is_readable_prot(PAGE_EXECUTE_READ));
        assert!(!is_readable_prot(PAGE_EXECUTE));
        assert!(!is_readable_prot(PAGE_NOACCESS));
        assert!(!is_readable_prot(PAGE_READWRITE | PAGE_GUARD));

        assert!(is_writable_prot(PAGE_READWRITE));
        assert!(is_writable_prot(PAGE_WRITECOPY));
        assert!(is_writable_prot(PAGE_EXECUTE_READWRITE));
        assert!(is_writable_prot(PAGE_EXECUTE_WRITECOPY));
        assert!(!is_writable_prot(PAGE_READONLY));
        assert!(!is_writable_prot(PAGE_EXECUTE_READ));
        assert!(is_writable_non_guard_prot(PAGE_EXECUTE_READWRITE));
        assert!(!is_writable_non_guard_prot(
            PAGE_EXECUTE_READWRITE | PAGE_GUARD
        ));
        assert!(!is_writable_non_guard_prot(PAGE_READWRITE | PAGE_GUARD));

        assert!(is_exec_prot(PAGE_EXECUTE));
        assert!(is_exec_prot(PAGE_EXECUTE_READ));
        assert!(is_exec_prot(PAGE_EXECUTE_READWRITE));
        assert!(!is_exec_prot(PAGE_READWRITE));
        assert!(!is_exec_prot(PAGE_EXECUTE_READ | PAGE_GUARD));
    }

    #[test]
    fn commit_sets_protection_ignores_mem_reset() {
        assert!(commit_sets_protection(MEM_COMMIT));
        assert!(commit_sets_protection(
            MEM_COMMIT | 0x2000 /* MEM_RESERVE */
        ));
        assert!(!commit_sets_protection(0x2000));
        assert!(!commit_sets_protection(
            MEM_COMMIT | 0x8_0000 /* MEM_RESET */
        ));
        assert!(!commit_sets_protection(
            MEM_COMMIT | 0x100_0000 /* MEM_RESET_UNDO */
        ));
    }

    #[test]
    fn check_access_handles_guard_ro_noaccess_and_multipage_spans() {
        let cleared = RefCell::new(Vec::<(u64, u32)>::new());
        let regions = [
            (0x1_0000u64, 0x1000u64, MEM_COMMIT, PAGE_READWRITE),
            (0x1_1000, 0x1000, MEM_COMMIT, PAGE_READONLY),
            (0x1_2000, 0x1000, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD),
            (0x1_3000, 0x1000, MEM_COMMIT, PAGE_EXECUTE),
            (
                0x1_4000,
                0x1000,
                0x2000, /* MEM_RESERVE */
                PAGE_READWRITE,
            ),
        ];
        let q = |a: u64| {
            regions
                .iter()
                .find(|&&(b, s, _, _)| a >= b && a < b + s)
                .copied()
        };
        let cg = |p: u64, np: u32| cleared.borrow_mut().push((p, np));
        let never = |_: u64| false;

        // Read straddling RW + RO succeeds
        assert_eq!(
            check_access_with(0x1_0ffc, 0x1_1004, false, q, cg, never),
            Ok(())
        );
        // Write straddling RW + RO fails at exact second page
        assert_eq!(
            check_access_with(0x1_0ffc, 0x1_1004, true, q, cg, never),
            Err((STATUS_ACCESS_VIOLATION, 0x1_1000))
        );
        // Guard page returns STATUS_GUARD_PAGE_VIOLATION and clears PAGE_GUARD once
        assert_eq!(
            check_access_with(0x1_2008, 0x1_2010, false, q, cg, never),
            Err((STATUS_GUARD_PAGE_VIOLATION, 0x1_2008))
        );
        assert_eq!(*cleared.borrow(), vec![(0x1_2000, PAGE_READWRITE)]);
        // Execute-only page fails both read and write
        assert_eq!(
            check_access_with(0x1_3000, 0x1_3008, false, q, cg, never),
            Err((STATUS_ACCESS_VIOLATION, 0x1_3000))
        );
        // Reserved (not committed) page fails
        assert_eq!(
            check_access_with(0x1_4000, 0x1_4008, false, q, cg, never),
            Err((STATUS_ACCESS_VIOLATION, 0x1_4000))
        );
    }

    #[test]
    fn va_39bit_vs_48bit_untracked_mapping_and_split_retry_rules() {
        let no_wine = |_: u64| None;
        let no_guard = |_: u64, _: u32| {};

        // 48-bit-VA host: native Vulkan/GL mapping above 0x7fff_ffff_0000 passes check_access directly
        let va48 = 0x0000_7fff_ffff_041cu64;
        assert!(is_upper_48bit_native_va(va48));
        assert_eq!(
            check_access_with(va48, va48 + 8, true, no_wine, no_guard, |p| p
                == 0x7fff_ffff_0000),
            Ok(())
        );
        // Non-canonical >= 2^48 is NEVER accepted as a native mapping
        let va_noncanon = 0x0001_0000_0000_041cu64;
        assert!(!is_upper_48bit_native_va(va_noncanon));
        assert_eq!(
            check_access_with(
                va_noncanon,
                va_noncanon + 8,
                true,
                no_wine,
                no_guard,
                |_| true
            ),
            Err((STATUS_ACCESS_VIOLATION, va_noncanon))
        );

        // 39-bit-VA host (For The King crash, commit 7ff14ae): native buffer at 0x74_04b6_041c
        // sits below Wine's 47-bit limit, so check_access returns AV, and should_retry_split
        // approves split retry for plain Load/Store (NOT for RMW/Swap/Cas!).
        let va39 = 0x0000_0074_04b6_041cu64;
        assert!(!is_upper_48bit_native_va(va39));
        let linux_has_va39 = |p: u64| p == (va39 & !0xfff);
        let err =
            check_access_with(va39, va39 + 8, true, no_wine, no_guard, linux_has_va39).unwrap_err();
        assert_eq!(err, (STATUS_ACCESS_VIOLATION, va39));

        assert!(should_retry_split(
            Kind::Store,
            err.0,
            err.1,
            no_wine,
            linux_has_va39
        ));
        assert!(should_retry_split(
            Kind::Load,
            err.0,
            err.1,
            no_wine,
            linux_has_va39
        ));
        assert!(!should_retry_split(
            Kind::Cas { rs: 1 },
            err.0,
            err.1,
            no_wine,
            linux_has_va39
        ));
        assert!(!should_retry_split(
            Kind::Swap { rs: 1 },
            err.0,
            err.1,
            no_wine,
            linux_has_va39
        ));
        assert!(!should_retry_split(
            Kind::Rmw { rs: 1, op: 0 },
            err.0,
            err.1,
            no_wine,
            linux_has_va39
        ));

        // If Linux does NOT map the page, must NOT retry split (real unmapped AV)
        assert!(!should_retry_split(
            Kind::Store,
            err.0,
            err.1,
            no_wine,
            |_| false
        ));

        // If Wine HAS a committed RO view of the page, must NOT retry split (real write AV)
        let wine_ro = |a: u64| Some((a & !0xfff, 0x1000, MEM_COMMIT, PAGE_READONLY));
        assert!(!should_retry_split(
            Kind::Store,
            STATUS_ACCESS_VIOLATION,
            va39,
            wine_ro,
            |_| true
        ));

        // Reserved (non-committed) Wine view that Linux maps DOES qualify for retry_split
        let wine_reserved = |a: u64| {
            Some((
                a & !0xfff,
                0x1000,
                0x2000, /* MEM_RESERVE */
                PAGE_NOACCESS,
            ))
        };
        assert!(should_retry_split(
            Kind::Store,
            STATUS_ACCESS_VIOLATION,
            va39,
            wine_reserved,
            linux_has_va39
        ));

        // PAGE_GUARD fault must NOT retry split
        assert!(!should_retry_split(
            Kind::Store,
            STATUS_GUARD_PAGE_VIOLATION,
            va39,
            no_wine,
            linux_has_va39
        ));
    }

    #[test]
    fn native_unaligned_decodes_and_emulates_misaligned_casal_ldaddal_swpal_stlur() {
        // 64-byte aligned buffer; access at +12 crosses the 16-byte boundary!
        #[repr(align(16))]
        struct Buf([u8; 64]);
        let mut buf = Buf([0; 64]);
        let base = buf.0.as_mut_ptr() as u64;
        let ptr = base + 12; // crosses 16-byte line at +16

        let rw_buf =
            |a: u64| (a >= base && a < base + 64).then_some((base, 64, MEM_COMMIT, PAGE_READWRITE));
        let ro_buf =
            |a: u64| (a >= base && a < base + 64).then_some((base, 64, MEM_COMMIT, PAGE_READONLY));
        let no_guard = |_: u64, _: u32| {};
        let never = |_: u64| false;

        // 1. stlur x1, [x0, #12]: size=3 (64-bit), opc=0, imm9=12, rn=0, rt=1
        let stlur = (3u32 << 30) | 0x1900_0000 | (12 << 12) | 1;
        let mut regs = [0u64; 32];
        regs[0] = base;
        regs[1] = 0x1122_3344_5566_7788;
        // SAFETY: `rw_buf` describes our live stack `buf`.
        assert!(unsafe { try_emulate_native_unaligned(stlur, &mut regs, rw_buf, no_guard, never) });
        assert_eq!(
            u64::from_le_bytes(buf.0[12..20].try_into().unwrap()),
            0x1122_3344_5566_7788
        );

        // 2. ldapur x2, [x0, #12] on RO buffer succeeds
        let ldapur = (3u32 << 30) | 0x1940_0000 | (12 << 12) | 2;
        // SAFETY: `ro_buf` describes our live stack `buf`.
        assert!(unsafe {
            try_emulate_native_unaligned(ldapur, &mut regs, ro_buf, no_guard, never)
        });
        assert_eq!(regs[2], 0x1122_3344_5566_7788);

        // 3. casal x1, x2, [x0] (size=3, rs=1 expected, rt=2 new, rn=0): match & mismatch
        // casal: size(3)<<30 | 0x08e0_fc00 | (rs<<16) | (rn<<5) | rt
        let casal = (3u32 << 30) | 0x08e0_fc00 | (1 << 16) | 2;
        regs[0] = ptr;
        regs[1] = 0x1122_3344_5566_7788; // expected matches
        regs[2] = 0xdead_beef_cafe_babe; // new value
        // SAFETY: `rw_buf` describes `buf`.
        assert!(unsafe { try_emulate_native_unaligned(casal, &mut regs, rw_buf, no_guard, never) });
        assert_eq!(regs[1], 0x1122_3344_5566_7788); // old returned in rs
        assert_eq!(
            u64::from_le_bytes(buf.0[12..20].try_into().unwrap()),
            0xdead_beef_cafe_babe
        );
        // Mismatch: expected=0 != memory -> leaves memory intact, returns current value in rs
        regs[1] = 0;
        regs[2] = 0x9999;
        // SAFETY: `rw_buf` describes `buf`.
        assert!(unsafe { try_emulate_native_unaligned(casal, &mut regs, rw_buf, no_guard, never) });
        assert_eq!(regs[1], 0xdead_beef_cafe_babe);
        assert_eq!(
            u64::from_le_bytes(buf.0[12..20].try_into().unwrap()),
            0xdead_beef_cafe_babe
        );

        // 4. ldaddal x1, x2, [x0] (size=3, rs=1 addend, rt=2 old, rn=0)
        // ldaddal: size(3)<<30 | 0x38e0_0000 | (rs<<16) | (0<<12) | (rn<<5) | rt
        let ldaddal = (3u32 << 30) | 0x38e0_0000 | (1 << 16) | 2;
        regs[0] = ptr;
        regs[1] = 0x10;
        regs[2] = 0;
        // SAFETY: `rw_buf` describes `buf`.
        assert!(unsafe {
            try_emulate_native_unaligned(ldaddal, &mut regs, rw_buf, no_guard, never)
        });
        assert_eq!(regs[2], 0xdead_beef_cafe_babe);
        assert_eq!(
            u64::from_le_bytes(buf.0[12..20].try_into().unwrap()),
            0xdead_beef_cafe_babe + 0x10
        );

        // 5. swpal w1, w2, [x0] (size=2 = 32-bit, rs=1 new, rt=2 old, rn=0)
        let swpal32 = (2u32 << 30) | 0x38e0_8000 | (1 << 16) | 2;
        regs[0] = base + 14; // 4 bytes crossing +16
        regs[1] = 0xaabb_ccdd;
        regs[2] = u64::MAX; // upper 32 bits must be zero-extended on 32-bit load
        // SAFETY: `rw_buf` describes `buf`.
        assert!(unsafe {
            try_emulate_native_unaligned(swpal32, &mut regs, rw_buf, no_guard, never)
        });
        assert_eq!(regs[2] >> 32, 0);
        assert_eq!(
            u32::from_le_bytes(buf.0[14..18].try_into().unwrap()),
            0xaabb_ccdd
        );

        // 6. Write atomic on RO memory must be rejected without touching memory
        regs[0] = ptr;
        regs[1] = 1;
        // SAFETY: `ro_buf` rejects writes before `emulate` is called.
        assert!(!unsafe {
            try_emulate_native_unaligned(ldaddal, &mut regs, ro_buf, no_guard, never)
        });

        // 7. Unknown instruction (NOP = 0xd503201f) rejected
        // SAFETY: returns false before touching memory.
        assert!(!unsafe {
            try_emulate_native_unaligned(0xd503_201f, &mut regs, rw_buf, no_guard, never)
        });

        // 8. Address wrapping past u64::MAX rejected safely
        regs[0] = u64::MAX - 2;
        // SAFETY: returns false on `checked_add` overflow before touching memory.
        assert!(!unsafe {
            try_emulate_native_unaligned(ldaddal, &mut regs, rw_buf, no_guard, never)
        });
    }
}
