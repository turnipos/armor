//! `sim::process_init` allocates nothing before Armor's heap exists. A
//! regression read `FEX_*`/`ARMOR_*` through `Knobs::from_env` (a `String`
//! per set variable) before `RtlCreateHeap`: a null heap, `handle_alloc_error`,
//! and every 32-bit game hung whenever a launcher set a FEX variable.

use libwow64armor::engine::{Knobs, wrap_guard_wanted};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local!(static ALLOCS: Cell<usize> = const { Cell::new(0) });

struct Counting;

// SAFETY: forwards to the system allocator; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        // SAFETY: the caller's layout, unchanged.
        unsafe { System.alloc(l) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: a block `alloc` returned with this layout.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn put(v: &str, out: &mut [u16; 64]) -> Option<usize> {
    for (d, b) in out.iter_mut().zip(v.bytes()) {
        *d = u16::from(b);
    }
    Some(v.len())
}

#[test]
fn wrap_guard_is_read_without_the_heap_and_agrees_with_knobs() {
    for guard in [None, Some("0"), Some("1"), Some("00")] {
        // Launcher presets set these (the hang needed just one).
        let value = |name: &str| match name {
            "ARMOR_WRAP_GUARD" => guard,
            "FEX_TSOENABLED" | "FEX_VECTORTSOENABLED" | "FEX_X87REDUCEDPRECISION" => Some("1"),
            "FEX_HOSTFEATURES" => Some("disableafp"),
            _ => None,
        };
        let raw = |name: &str, out: &mut [u16; 64]| value(name).and_then(|v| put(v, out));
        let before = ALLOCS.with(Cell::get);
        let want = wrap_guard_wanted(&raw);
        assert_eq!(
            ALLOCS.with(Cell::get),
            before,
            "{guard:?}: allocated before the heap"
        );
        // After the heap, the knobs table reads the same answer.
        let knobs = Knobs::from_env(&|name| value(name).map(String::from));
        assert_eq!(want, knobs.wrap_guard, "{guard:?}");
    }
}

/// The order in the DLL itself (a Windows-only module): the heap comes
/// before the first allocating environment read.
#[test]
fn process_init_creates_the_heap_before_reading_knobs() {
    let src = include_str!("../src/dll/sim.rs");
    let body = &src[src.find("pub fn process_init()").unwrap()..];
    let body = &body[..body.find("\n}\n").unwrap()];
    let heap = body
        .find("HEAP.init()")
        .expect("HEAP.init() in process_init");
    let first_string = body.find("env_string").expect("knobs read in process_init");
    assert!(heap < first_string, "Knobs::from_env before HEAP.init()");
    assert!(!body[..heap].contains("from_env") && !body[..heap].contains("String"));
}
