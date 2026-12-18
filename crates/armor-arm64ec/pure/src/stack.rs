//! When a guest thread's stack is reported as running out (`armor: guest stack low`, `ec.rs`), and which exception
//! began the nest that is eating it.

/// A stack smaller than this is never reported (a fiber's or a helper thread's).
pub const REPORT_MIN: u64 = 256 << 10;
/// The report's line never sits lower than this much left (MH Rise's 8 MiB main thread: 1 MiB left).
pub const LOW_MAX: u64 = 1 << 20;

/// Whether `left` bytes of a `size`-byte stack are under its report line: a quarter of the stack, at most
/// [`LOW_MAX`]. Windows' default 1 MiB main-thread stack is reported with 256 KiB left (Far Cry 4's 1 MiB main
/// thread overflowed in its loader, and a 2 MiB minimum would have said nothing).
pub fn low(size: u64, left: u64) -> bool {
    size >= REPORT_MIN && left < (size / 4).min(LOW_MAX)
}

/// Whether an exception at guest stack pointer `sp` begins a new nest on its thread, the last exception there having
/// been at `prev_sp` (0: none yet). Stacks grow down: a nested exception (one raised while dispatching or handling
/// the last) is deeper, below `prev_sp`; one at or above it is not inside the last one's dispatch. A non-nested
/// exception raised deeper than the last counts as nested too: the report names its nest start as a guess.
pub fn starts_nest(prev_sp: u64, sp: u64) -> bool {
    prev_sp == 0 || sp >= prev_sp
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;

    #[test]
    fn eight_mib_keeps_its_one_mib_line() {
        assert!(!low(8 * MIB, MIB));
        assert!(low(8 * MIB, MIB - 1));
    }

    #[test]
    fn windows_default_one_mib_stack_is_reported() {
        // Far Cry 4's main thread: 0x20000-0x120000, overflowing 2736 bytes at a time
        assert!(!low(MIB, 256 * KIB));
        assert!(low(MIB, 256 * KIB - 1));
        assert!(low(MIB, 2736));
    }

    #[test]
    fn two_mib_reports_at_a_quarter() {
        assert!(!low(2 * MIB, 512 * KIB));
        assert!(low(2 * MIB, 512 * KIB - 1));
    }

    #[test]
    fn small_stacks_never() {
        assert!(!low(REPORT_MIN - 1, 0));
        assert!(low(REPORT_MIN, 0));
        assert!(!low(0, 0));
    }

    #[test]
    fn nests() {
        assert!(starts_nest(0, 0x11_f000));
        assert!(!starts_nest(0x11_f000, 0x11_e500)); // deeper: nested in the last one
        assert!(starts_nest(0x11_e500, 0x11_e500)); // the same depth: a new one
        assert!(starts_nest(0x11_e500, 0x11_f800)); // shallower: the last nest has unwound
    }
}
