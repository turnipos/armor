//! `ARMOR_SAMPLE_RIP=1`: which guest modules the emulated CPU time goes to
//! (is 32-bit DXVK's `d3d9.dll` or the game's own exe the cost?).
//!
//! Off (the default) adds nothing to translated code. The Wine frontends
//! test one static flag ([`on`]) on their slow paths (syscall, unix-call and
//! native-call stops), and the runtime looks at [`rt::SAMPLE`] only while
//! serving a poll word that is already non-zero.
//!
//! On, sampling works at poll safepoints:
//! 1. At most every [`TICK_US`] µs, one frontend slow path ([`at_stop`])
//!    sets [`rt::SAMPLE`] in every registered thread's poll word.
//! 2. A thread running guest code takes it at its next poll (a region entry
//!    or loop back-edge, so at most one region later), with exact guest
//!    state, and [`record`]s the 4 KiB page of its RIP in a fixed lock-free
//!    table ([`Table`]).
//! 3. A thread outside guest code (in a syscall, a unix call, native code)
//!    drops the pending bit when it comes back ([`discard`]): blocked threads
//!    count nothing.
//! 4. Pages become modules only when a line is printed ([`summarize`], every
//!    [`REPORT_S`] s and at process exit), through the frontend's
//!    `NtQueryVirtualMemory` lookups: one per memory region and one file
//!    name per allocation.
//!
//! Percentages are of emulated time only: time in native code, syscalls and
//! unix calls (the GPU driver) counts nothing. A sample lands up to one
//! region late, and needs some thread to stop now and then (games make
//! thousands of syscalls and unix calls a second).

use crate::rt::{self, W_POLL};
use alloc::string::String;
use alloc::vec::Vec;
use armor_core::state::CpuState;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Sampling period (slow-path driven fallback when no background sampler runs).
pub const TICK_US: u64 = 1_000;
/// Seconds between two summary lines in slow-path mode (and one at exit).
pub const REPORT_S: u64 = 10;
/// Background sampler tick period (milliseconds): samples zero-syscall guest loops.
pub const BG_TICK_MS: u64 = 10;
/// Background sampler periodic report period (milliseconds): flushes logs even
/// if the process is killed before exit (e.g. `devctl quit`).
pub const BG_REPORT_MS: u64 = 2_000;
/// Table slots (distinct 4 KiB code pages / distinct exact RIPs); overflow counts as dropped.
pub const SLOTS: usize = 4096;
/// Modules or RIPs named in a line before `other=`.
pub const TOP: usize = 8;
const PAGE_SHIFT: u32 = 12;
/// Slots tried per key before a sample counts as dropped.
const PROBES: usize = 64;

/// Address (shifted right by `SHIFT`) → sample count, lock-free (open addressing, keys never removed).
pub struct Table<const N: usize, const SHIFT: u32 = PAGE_SHIFT> {
    /// `(rip >> SHIFT) + 1` (0 = free).
    keys: [AtomicU64; N],
    counts: [AtomicU64; N],
    dropped: AtomicU64,
}

impl<const N: usize, const SHIFT: u32> core::fmt::Debug for Table<N, SHIFT> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("sampler::Table")
            .field("slots", &N)
            .field("shift", &SHIFT)
            .field("dropped", &self.dropped())
            .finish()
    }
}

impl<const N: usize, const SHIFT: u32> Default for Table<N, SHIFT> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, const SHIFT: u32> Table<N, SHIFT> {
    pub const fn new() -> Self {
        assert!(N.is_power_of_two());
        Table {
            keys: [const { AtomicU64::new(0) }; N],
            counts: [const { AtomicU64::new(0) }; N],
            dropped: AtomicU64::new(0),
        }
    }

    /// Count one sample at guest `rip`.
    pub fn record(&self, rip: u64) {
        let key = (rip >> SHIFT).wrapping_add(1);
        if key == 0 {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let mut i = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & (N - 1);
        for _ in 0..PROBES.min(N) {
            let k = match self.keys[i].load(Ordering::Relaxed) {
                0 => match self.keys[i].compare_exchange(
                    0,
                    key,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => key,
                    Err(k) => k,
                },
                k => k,
            };
            if k == key {
                self.counts[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
            i = (i + 1) & (N - 1);
        }
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// `(address, samples)` of every sampled bucket, ascending.
    pub fn entries(&self) -> Vec<(u64, u64)> {
        let mut v: Vec<(u64, u64)> = (0..N)
            .filter_map(|i| {
                let k = self.keys[i].load(Ordering::Relaxed);
                let n = self.counts[i].load(Ordering::Relaxed);
                (k != 0 && n != 0).then(|| ((k - 1) << SHIFT, n))
            })
            .collect();
        v.sort_unstable();
        v
    }

    /// `(page address, samples)` of every sampled page, ascending.
    pub fn pages(&self) -> Vec<(u64, u64)> {
        self.entries()
    }

    /// Top `max` `(address, samples)` buckets, most frequent first.
    pub fn top(&self, max: usize) -> Vec<(u64, u64)> {
        let mut v = self.entries();
        // Unstable: stable sort's 4 KiB stack buffer needs `__chkstk` in the DLLs.
        v.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        v.truncate(max);
        v
    }

    /// Samples that found no free slot.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// One memory region as the frontend sees it (`MEMORY_BASIC_INFORMATION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    /// Allocation base: the image base for a mapped module.
    pub alloc: u64,
}

/// Samples per module, most first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    /// Recorded samples (excluding `dropped`).
    pub total: u64,
    pub dropped: u64,
    pub modules: Vec<(String, u64)>,
}

/// Name for memory with no mapped file (JIT output, heap code).
pub const ANON: &str = "[anon]";

/// Group `pages` (ascending, from [`Table::pages`]) by module: `region`
/// finds the memory region holding an address (called once per region, not
/// per page), `name` the file mapped at an allocation base (once per
/// allocation; `None` = [`ANON`]).
pub fn summarize(
    pages: &[(u64, u64)],
    dropped: u64,
    mut region: impl FnMut(u64) -> Option<Region>,
    mut name: impl FnMut(u64) -> Option<String>,
) -> Summary {
    let mut names: Vec<(u64, usize)> = Vec::new();
    let mut s = Summary {
        dropped,
        ..Summary::default()
    };
    let mut cur: Option<(Region, usize)> = None;
    for &(page, n) in pages {
        s.total += n;
        let m = match cur {
            Some((r, m)) if page >= r.start && page < r.end => m,
            _ => {
                let (r, alloc) = match region(page) {
                    Some(r) if r.start <= page && page < r.end => (r, Some(r.alloc)),
                    _ => (
                        Region {
                            start: page,
                            end: page + (1 << PAGE_SHIFT),
                            alloc: 0,
                        },
                        None,
                    ),
                };
                let m = match alloc.and_then(|a| names.iter().find(|e| e.0 == a)) {
                    Some(&(_, m)) => m,
                    None => {
                        let label = alloc.and_then(&mut name);
                        let label = label.as_deref().unwrap_or(ANON);
                        let m = match s.modules.iter().position(|e| e.0 == label) {
                            Some(m) => m,
                            None => {
                                s.modules.push((String::from(label), 0));
                                s.modules.len() - 1
                            }
                        };
                        if let Some(a) = alloc {
                            names.push((a, m));
                        }
                        m
                    }
                };
                cur = Some((r, m));
                m
            }
        };
        s.modules[m].1 += n;
    }
    // Unstable: the stable sort's 4 KiB stack buffer needs `__chkstk` in the DLLs.
    s.modules
        .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    s
}

/// The last path component of a UTF-16 NT path (`\??\Z:\game\t6zm.exe`).
pub fn basename(path: &[u16]) -> String {
    let start = path
        .iter()
        .rposition(|&c| c == u16::from(b'\\') || c == u16::from(b'/'))
        .map_or(0, |i| i + 1);
    String::from_utf16_lossy(&path[start..])
}

/// `armor: rip_samples=N dropped=D proc=… pid=… top_modules: a=41.0% … other=x%`.
pub fn line(s: &Summary, process: Option<(u64, &str)>) -> String {
    let who = match process {
        Some((pid, name)) => alloc::format!(" proc={name} pid={pid}"),
        None => String::new(),
    };
    let pct = |n: u64| {
        let t = (n * 1000 + s.total / 2) / s.total.max(1);
        alloc::format!("{}.{}%", t / 10, t % 10)
    };
    let mut out = alloc::format!(
        "armor: rip_samples={} dropped={}{who} top_modules:",
        s.total,
        s.dropped
    );
    for (name, n) in s.modules.iter().take(TOP) {
        out.push_str(&alloc::format!(" {name}={}", pct(*n)));
    }
    let rest: u64 = s.modules.iter().skip(TOP).map(|m| m.1).sum();
    if rest > 0 {
        out.push_str(&alloc::format!(" other={}", pct(rest)));
    }
    out.push('\n');
    out
}

/// `armor: rip_top=N proc=… pid=… top_rips: mod+0xoff(0xrip)=50.0% …`.
pub fn rip_line(
    rips: &[(u64, u64)],
    total: u64,
    process: Option<(u64, &str)>,
    mut region: impl FnMut(u64) -> Option<Region>,
    mut name: impl FnMut(u64) -> Option<String>,
) -> String {
    let who = match process {
        Some((pid, pname)) => alloc::format!(" proc={pname} pid={pid}"),
        None => String::new(),
    };
    let pct = |n: u64| {
        let t = (n * 1000 + total / 2) / total.max(1);
        alloc::format!("{}.{}%", t / 10, t % 10)
    };
    let mut out = alloc::format!("armor: rip_top={total}{who} top_rips:");
    for &(rip, n) in rips.iter().take(TOP) {
        let label = match region(rip) {
            Some(r) if r.start <= rip && rip < r.end => match name(r.alloc) {
                Some(m) => alloc::format!("{m}+{:#x}({rip:#x})", rip - r.alloc),
                None => alloc::format!("{ANON}@{rip:#x}"),
            },
            _ => alloc::format!("{ANON}@{rip:#x}"),
        };
        out.push_str(&alloc::format!(" {label}={}", pct(n)));
    }
    out.push('\n');
    out
}

static ON: AtomicBool = AtomicBool::new(false);
static BG_ACTIVE: AtomicBool = AtomicBool::new(false);
static TOTAL: AtomicU64 = AtomicU64::new(0);
static TABLE: Table<SLOTS> = Table::new();
static RIP_TABLE: Table<SLOTS, 0> = Table::new();
/// Counter ticks per sample / per summary line.
static TICK: AtomicU64 = AtomicU64::new(u64::MAX);
static REPORT: AtomicU64 = AtomicU64::new(u64::MAX);
/// Counter value of the next sample / summary line.
static NEXT_TICK: AtomicU64 = AtomicU64::new(u64::MAX);
static NEXT_REPORT: AtomicU64 = AtomicU64::new(u64::MAX);

/// The generic timer is readable here: `aarch64` (WoW64 DLL, Linux, macOS)
/// and `arm64ec` (the 64-bit DLL; Rust names it a separate arch). The Wine
/// DLLs assert it at compile time, so sampling can't silently go dead again
/// (before 2026-12-12 `libarm64ecarmor.dll` printed no `rip_samples=` line).
pub const SUPPORTED: bool = cfg!(any(target_arch = "aarch64", target_arch = "arm64ec"));

/// `(CNTVCT_EL0, CNTFRQ_EL0)`; `(0, 0)` without the timer (never ticks).
fn counter() -> (u64, u64) {
    #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
    {
        let (cnt, frq): (u64, u64);
        // SAFETY: the generic timer is readable at EL0 (Linux, macOS, Windows).
        unsafe {
            core::arch::asm!("mrs {}, CNTVCT_EL0", out(reg) cnt, options(nomem, nostack));
            core::arch::asm!("mrs {}, CNTFRQ_EL0", out(reg) frq, options(nomem, nostack));
        }
        (cnt, frq)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
    {
        (0, 0)
    }
}

/// Start sampling (`ARMOR_SAMPLE_RIP=1`, from the frontend's process init).
/// False when there is no timer to sample with (sampling stays off).
#[must_use]
pub fn enable() -> bool {
    let (now, frq) = counter();
    if frq == 0 {
        return false;
    }
    let tick = (frq * TICK_US / 1_000_000).max(1);
    TICK.store(tick, Ordering::Relaxed);
    REPORT.store(frq * REPORT_S, Ordering::Relaxed);
    NEXT_TICK.store(now + tick, Ordering::Relaxed);
    NEXT_REPORT.store(now + frq * REPORT_S, Ordering::Relaxed);
    ON.store(true, Ordering::Release);
    true
}

/// Sampling is on: the only test the frontends' slow paths make when off.
#[inline(always)]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Advance `next` by `step` if it is due at `now`; true for the one caller that did.
fn due(next: &AtomicU64, step: u64, now: u64) -> bool {
    let n = next.load(Ordering::Relaxed);
    now >= n
        && next
            .compare_exchange(
                n,
                now.saturating_add(step),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
}

/// Mark whether a dedicated background sampler thread is driving ticks and
/// periodic reports (so [`at_stop`] only drops stale `rt::SAMPLE` bits).
pub fn set_bg_active(active: bool) {
    BG_ACTIVE.store(active, Ordering::Release);
}

/// Whether a background sampler thread is active.
#[inline(always)]
pub fn bg_active() -> bool {
    BG_ACTIVE.load(Ordering::Acquire)
}

/// Total samples recorded across all threads (lock-free, monotonic).
#[inline(always)]
pub fn total_samples() -> u64 {
    TOTAL.load(Ordering::Relaxed)
}

/// Background sampler tick: set [`rt::SAMPLE`] in every thread currently inside
/// guest simulation (`W_IN_SIM != 0`), so even zero-syscall tight guest spin-loops
/// sample at their next poll safepoint (region entry or in-region loop chunk).
/// Returns the number of threads currently in simulation.
pub fn tick_in_sim<H: crate::Host>(cache: &crate::Cache<H>) -> usize {
    cache.signal_in_sim(rt::SAMPLE)
}

/// A frontend slow path, on the thread about to (re-)enter guest code `st`:
/// set [`rt::SAMPLE`] everywhere when a tick is due, then drop this thread's
/// own pending sample (it was outside guest code). True when a summary line
/// is due: print [`summary`] with the frontend's lookups.
///
/// When a background sampler thread is active ([`set_bg_active`]), slow paths
/// only drop any pending sample left over from before the thread exited guest
/// code; the background thread drives ticks and periodic reports.
///
/// # Safety
/// `st` is the calling thread's registered state.
pub unsafe fn at_stop<H: crate::Host>(cache: &crate::Cache<H>, st: *mut CpuState) -> bool {
    if BG_ACTIVE.load(Ordering::Relaxed) {
        // SAFETY: the caller's registered state.
        unsafe { discard(st) };
        return false;
    }
    let (now, _) = counter();
    if due(&NEXT_TICK, TICK.load(Ordering::Relaxed), now) {
        cache.signal_all(rt::SAMPLE);
    }
    // SAFETY: the caller's registered state.
    unsafe { discard(st) };
    due(&NEXT_REPORT, REPORT.load(Ordering::Relaxed), now)
}

/// Drop `st`'s pending sample.
///
/// # Safety
/// `st` is a registered thread's live state.
pub unsafe fn discard(st: *mut CpuState) {
    // SAFETY: as above.
    unsafe { rt::word(st, W_POLL).fetch_and(!rt::SAMPLE, Ordering::AcqRel) };
}

/// [`rt::SAMPLE`] served at a poll with exact guest state.
pub fn record(rip: u64) {
    TOTAL.fetch_add(1, Ordering::Relaxed);
    TABLE.record(rip);
    RIP_TABLE.record(rip);
}

/// Top `max` exact guest `(rip, count)` pairs sampled so far, most frequent first.
pub fn top_rips(max: usize) -> Vec<(u64, u64)> {
    RIP_TABLE.top(max)
}

/// Everything sampled so far, by module (see [`summarize`]).
pub fn summary(
    region: impl FnMut(u64) -> Option<Region>,
    name: impl FnMut(u64) -> Option<String>,
) -> Summary {
    summarize(&TABLE.pages(), TABLE.dropped(), region, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn table_coalesces_pages_and_counts_drops() {
        let t: Table<64> = Table::new();
        for rip in [0x40_1000u64, 0x40_1004, 0x40_1fff, 0x40_2000, 0x1000_0000] {
            t.record(rip);
        }
        t.record(0x40_1800);
        assert_eq!(
            t.pages(),
            vec![(0x40_1000, 4), (0x40_2000, 1), (0x1000_0000, 1)]
        );
        assert_eq!(t.dropped(), 0);
        // A full table drops new pages but keeps counting known ones.
        let f: Table<4> = Table::new();
        for p in 0..6u64 {
            f.record(p << 12);
        }
        assert_eq!(f.pages().len(), 4);
        assert_eq!(f.dropped(), 2);
        let known = f.pages()[0].0;
        f.record(known + 8);
        assert_eq!(f.dropped(), 2);
        assert_eq!(f.pages().iter().map(|p| p.1).sum::<u64>(), 5);
    }

    #[test]
    fn table_is_lock_free_across_threads() {
        extern crate std;
        let t: &'static Table<256> = alloc::boxed::Box::leak(alloc::boxed::Box::new(Table::new()));
        let hs: Vec<_> = (0..4u64)
            .map(|k| {
                std::thread::spawn(move || {
                    for i in 0..10_000u64 {
                        t.record(((i + k) % 16) << 12);
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        let p = t.pages();
        assert_eq!(p.len(), 16);
        assert_eq!(p.iter().map(|e| e.1).sum::<u64>(), 40_000);
        assert_eq!(t.dropped(), 0);
    }

    /// Pages group by module through one region query per region and one
    /// name query per allocation; unnamed memory is `[anon]`.
    #[test]
    fn summarize_buckets_pages_by_module() {
        let pages = [
            (0x40_1000u64, 30), // t6zm.exe .text
            (0x40_5000, 11),    // t6zm.exe .text
            (0x48_0000, 1),     // t6zm.exe, another section
            (0x6000_1000, 34),  // d3d9.dll
            (0x6000_2000, 6),   // d3d9.dll
            (0x7000_0000, 10),  // JIT buffer
            (0x7100_0000, 8),   // second d3d9.dll region
        ];
        let regions = [
            Region {
                start: 0x40_1000,
                end: 0x47_0000,
                alloc: 0x40_0000,
            },
            Region {
                start: 0x47_0000,
                end: 0x49_0000,
                alloc: 0x40_0000,
            },
            Region {
                start: 0x6000_1000,
                end: 0x6010_0000,
                alloc: 0x6000_0000,
            },
            Region {
                start: 0x7000_0000,
                end: 0x7001_0000,
                alloc: 0x7000_0000,
            },
            Region {
                start: 0x7100_0000,
                end: 0x7101_0000,
                alloc: 0x7100_0000,
            },
        ];
        let mut region_calls = 0;
        let mut name_calls = 0;
        let s = summarize(
            &pages,
            3,
            |a| {
                region_calls += 1;
                regions.iter().copied().find(|r| r.start <= a && a < r.end)
            },
            |base| {
                name_calls += 1;
                match base {
                    0x40_0000 => Some(String::from("t6zm.exe")),
                    0x6000_0000 | 0x7100_0000 => Some(String::from("d3d9.dll")),
                    _ => None,
                }
            },
        );
        assert_eq!(region_calls, 5);
        assert_eq!(name_calls, 4);
        assert_eq!(s.total, 100);
        assert_eq!(s.dropped, 3);
        assert_eq!(
            s.modules,
            vec![
                (String::from("d3d9.dll"), 48),
                (String::from("t6zm.exe"), 42),
                (String::from(ANON), 10),
            ]
        );
        assert_eq!(
            line(&s, Some((42, "t6zm.exe"))),
            "armor: rip_samples=100 dropped=3 proc=t6zm.exe pid=42 top_modules: \
             d3d9.dll=48.0% t6zm.exe=42.0% [anon]=10.0%\n"
        );
        // A failed region query still counts the page, as [anon].
        let s = summarize(&[(0x1000, 2)], 0, |_| None, |_| unreachable!());
        assert_eq!(s.modules, vec![(String::from(ANON), 2)]);
    }

    #[test]
    fn line_folds_the_tail_into_other() {
        let s = Summary {
            total: 1000,
            dropped: 0,
            modules: (0..10u64)
                .map(|k| (alloc::format!("m{k}.dll"), 100))
                .collect(),
        };
        let l = line(&s, None);
        assert!(l.starts_with("armor: rip_samples=1000 dropped=0 top_modules: m0.dll=10.0%"));
        assert!(l.ends_with(" m7.dll=10.0% other=20.0%\n"), "{l}");
        assert_eq!(
            line(&Summary::default(), None),
            "armor: rip_samples=0 dropped=0 top_modules:\n"
        );
    }

    #[test]
    fn basename_takes_the_last_path_component() {
        let w = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        assert_eq!(basename(&w("\\??\\Z:\\games\\BO2\\t6zm.exe")), "t6zm.exe");
        assert_eq!(
            basename(&w("\\Device\\HarddiskVolume1\\windows\\syswow64\\d3d9.dll")),
            "d3d9.dll"
        );
        assert_eq!(basename(&w("/home/user/LEGO.exe")), "LEGO.exe");
        assert_eq!(basename(&w("plain.dll")), "plain.dll");
    }

    /// Off (the default): no tick is ever due and nothing is armed.
    #[test]
    fn off_by_default_and_due_fires_once_per_period() {
        assert!(!on());
        assert_eq!(NEXT_TICK.load(Ordering::Relaxed), u64::MAX);
        let next = AtomicU64::new(100);
        assert!(!due(&next, 10, 99));
        assert!(due(&next, 10, 100));
        assert!(!due(&next, 10, 105), "one winner per period");
        assert_eq!(next.load(Ordering::Relaxed), 110);
        assert!(due(&next, 10, 500));
        assert_eq!(next.load(Ordering::Relaxed), 510, "no catch-up burst");
        // The disabled schedule never fires.
        assert!(!due(&AtomicU64::new(u64::MAX), u64::MAX, u64::MAX - 1));
    }

    /// Every arch [`SUPPORTED`] names reads a running timer: `enable` can
    /// arm. (The `arm64ec` DLL asserts `SUPPORTED` at compile time; the
    /// `aarch64`-only gate left its `counter` at `(0, 0)` and `enable` a
    /// silent no-op.)
    #[test]
    fn counter_runs_wherever_sampling_is_supported() {
        let (a, frq) = counter();
        assert_eq!(frq != 0, SUPPORTED);
        if SUPPORTED {
            let (b, _) = counter();
            assert!(b >= a, "monotonic");
            assert!(
                frq * TICK_US / 1_000_000 >= 1,
                "a tick is at least one count"
            );
        }
    }

    #[test]
    fn exact_rip_table_and_rip_line_format_hot_addresses() {
        let t: Table<64, 0> = Table::new();
        for _ in 0..75 {
            t.record(0x1_4000_1234);
        }
        for _ in 0..25 {
            t.record(0x7000_0080);
        }
        let top = t.top(4);
        assert_eq!(top, vec![(0x1_4000_1234, 75), (0x7000_0080, 25)]);
        let l = rip_line(
            &top,
            100,
            Some((99, "game.exe")),
            |a| {
                (0x1_4000_1000..0x1_4010_0000)
                    .contains(&a)
                    .then_some(Region {
                        start: 0x1_4000_1000,
                        end: 0x1_4010_0000,
                        alloc: 0x1_4000_0000,
                    })
            },
            |base| (base == 0x1_4000_0000).then(|| String::from("game.exe")),
        );
        assert_eq!(
            l,
            "armor: rip_top=100 proc=game.exe pid=99 top_rips: \
             game.exe+0x1234(0x140001234)=75.0% [anon]@0x70000080=25.0%\n"
        );
    }
}
