//! The guest/host address-space split (`docs/linux-elf.md` §2).
//!
//! Guest and Armor share one address space and guest pointers are host
//! pointers (no offset, no translation). x86-64 user code only ever sees
//! canonical lower-half addresses, `[0, 2^47)`, so on a 48-bit aarch64 host
//! the guest owns the low half and Armor (its binary, code cache, heap,
//! threads' stacks) lives in `[2^47, 2^48)`. A 39-bit host can't hold a
//! 64-bit guest window next to the host (Android kernels default to 39
//! bits), so [`Layout::new`] refuses it for 64-bit guests.

use crate::elf::Class;

/// Guest and host page size (4 KiB on Android and most aarch64 Linux kernels; 16 KiB hosts
/// would need 4 KiB guest-page emulation and are refused).
pub const PAGE: u64 = 4096;

/// First address Linux lets user space map (`vm.mmap_min_addr` default).
pub const MMAP_MIN: u64 = 0x1_0000;

/// End of x86-64 user space (`TASK_SIZE_MAX` = 2^47 - one page).
pub const GUEST_TOP_64: u64 = (1 << 47) - PAGE;
/// End of i386 user space under a 64-bit kernel (`TASK_SIZE` of a compat task).
pub const GUEST_TOP_32: u64 = 0xffff_e000;

/// x86-64 `MAP_32BIT` window: Linux places such mappings in `[1 GiB, 2 GiB)`
/// (arch/x86/kernel/sys_x86_64.c `find_start_end`), not anywhere below 4 GiB.
pub const MAP_32BIT_LO: u64 = 0x4000_0000;
pub const MAP_32BIT_HI: u64 = 0x8000_0000;

/// Where an x86-64 `ET_DYN` main program goes: x86-64's `ELF_ET_DYN_BASE`
/// (`DEFAULT_MAP_WINDOW / 3 * 2`, page-aligned) with ASLR off, so guest
/// addresses match what the same binary sees on an x86-64 kernel.
pub const PIE_BASE_64: u64 = (((1u64 << 47) - PAGE) / 3 * 2) & !(PAGE - 1);
/// i386 `ET_DYN` main program base (the familiar `0x56555000`).
pub const PIE_BASE_32: u64 = 0x5655_5000;

/// Initial guest stack top (x86-64 `STACK_TOP` with ASLR off).
pub const STACK_TOP_64: u64 = GUEST_TOP_64;
pub const STACK_TOP_32: u64 = GUEST_TOP_32;
/// Address space kept free below the stack so it can grow (Linux keeps at
/// least 128 MiB between `mmap_base` and the stack).
pub const STACK_GAP: u64 = 256 << 20;
/// Initial committed stack (grows on demand later, `RLIMIT_STACK` 8 MiB).
pub const STACK_SIZE: u64 = 8 << 20;
/// Reserved span for the emulated `brk` heap after the main program.
pub const BRK_MAX: u64 = 1 << 30;

/// Start of Armor's own half on a 48-bit host (code cache hint).
pub const HOST_LO_48: u64 = 1 << 47;
/// Code-cache placement hint: just above the guest window.
pub const CODE_CACHE_HINT: u64 = HOST_LO_48 + (1 << 40);

/// A host this frontend can't run the given guest on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// 64-bit guests need a 48-bit (or larger) host VA.
    VaBits(u32),
    /// Host pages other than 4 KiB.
    PageSize(u64),
}

/// The guest windows for one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub class: Class,
    /// Guest `mmap` without a hint allocates top-down in `[mmap_lo, mmap_hi)`.
    pub mmap_lo: u64,
    pub mmap_hi: u64,
    pub stack_top: u64,
    pub pie_base: u64,
}

impl Layout {
    pub fn new(class: Class, host_va_bits: u32, host_page: u64) -> Result<Layout, LayoutError> {
        if host_page != PAGE {
            return Err(LayoutError::PageSize(host_page));
        }
        match class {
            Class::Elf64 if host_va_bits < 48 => Err(LayoutError::VaBits(host_va_bits)),
            Class::Elf64 => Ok(Layout {
                class,
                mmap_lo: MMAP_MIN,
                mmap_hi: STACK_TOP_64 - STACK_GAP,
                stack_top: STACK_TOP_64,
                pie_base: PIE_BASE_64,
            }),
            Class::Elf32 => Ok(Layout {
                class,
                mmap_lo: MMAP_MIN,
                mmap_hi: STACK_TOP_32 - STACK_GAP,
                stack_top: STACK_TOP_32,
                pie_base: PIE_BASE_32,
            }),
        }
    }

    /// Address space kept for `brk` growth (see `linux/loader.rs`).
    pub fn brk_reserve(&self) -> u64 {
        match self.class {
            Class::Elf64 => BRK_MAX,
            Class::Elf32 => 0,
        }
    }

    /// Highest address + 1 any guest mapping may use.
    pub fn guest_top(&self) -> u64 {
        match self.class {
            Class::Elf64 => GUEST_TOP_64,
            Class::Elf32 => GUEST_TOP_32,
        }
    }
}

pub const fn page_down(x: u64) -> u64 {
    x & !(PAGE - 1)
}

pub const fn page_up(x: u64) -> u64 {
    (x + PAGE - 1) & !(PAGE - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pie_base_matches_x86_64_elf_et_dyn_base() {
        assert_eq!(PIE_BASE_64, 0x5555_5555_4000);
        assert_eq!(GUEST_TOP_64, 0x7fff_ffff_f000);
    }

    #[test]
    fn guest_and_host_halves_do_not_overlap() {
        let l = Layout::new(Class::Elf64, 48, PAGE).unwrap();
        assert!(l.mmap_hi < l.stack_top - STACK_SIZE);
        assert!(l.guest_top() < HOST_LO_48);
        const { assert!(CODE_CACHE_HINT >= HOST_LO_48 && MAP_32BIT_HI <= 1 << 32) };
        assert!(l.mmap_lo < MAP_32BIT_LO);
    }

    #[test]
    fn refuses_39_bit_for_64_bit_guests_only() {
        assert_eq!(
            Layout::new(Class::Elf64, 39, PAGE),
            Err(LayoutError::VaBits(39))
        );
        let l = Layout::new(Class::Elf32, 39, PAGE).unwrap();
        assert_eq!(l.guest_top(), 0xffff_e000);
        // Every i386 guest address (mmap window, stack, brk, PIE base) stays
        // below 4 GiB.
        assert!(l.mmap_hi < l.stack_top && l.stack_top < 1 << 32);
        assert!(l.pie_base + BRK_MAX < l.mmap_hi);
        assert_eq!(l.brk_reserve(), 0, "i386 brk takes what the kernel would");
        assert_eq!(
            Layout::new(Class::Elf64, 48, PAGE).unwrap().brk_reserve(),
            BRK_MAX
        );
        assert_eq!(
            Layout::new(Class::Elf32, 48, 16384),
            Err(LayoutError::PageSize(16384))
        );
    }

    #[test]
    fn page_rounding() {
        assert_eq!(page_down(0x1fff), 0x1000);
        assert_eq!(page_up(0x1001), 0x2000);
        assert_eq!(page_up(0x2000), 0x2000);
    }
}
