//! Armor runtime: the code cache and dispatcher, linking, flushes and polls,
//! self-modifying-code tracking (Protected and Checked pages, patch stores),
//! exact fault recovery, unaligned-access emulation, the `.armorcache` disk
//! cache and the `ARMOR_*` switches (design: `docs/runtime.md`,
//! `docs/ARCHITECTURE.md`).
//!
//! `no_std` and OS-free: it talks to the OS only through [`Host`]
//! (`WineHost` in `armor-arm64ec`, `Wow64Host` in `armor-wow64`, `LinuxHost`
//! in `armor-linux`, `MacHost` in `verify/armor-exec`).
#![no_std]
extern crate alloc;

pub mod cache;
pub mod crc32c;
pub mod diskcache;
pub mod flags;
pub mod glue;
pub mod hints;
pub mod host;
pub mod knobs;
pub mod l2;
pub mod patch;
pub mod rt;
pub mod sampler;
pub mod slab;
pub mod sync;
pub mod thread;
pub mod unaligned;
pub mod vm_cache;
pub mod xstate;

pub use cache::{Cache, CodeIndex, Config, ForkGuard, RegionInfo, Stop};
pub use host::{BarrierMode, CacheBuf, CodeMem, Host, HostError, HostFeatures, MemInfo, Prot};
pub use thread::Thread;

/// A guest-code source over a byte slice at `base` (tests, litmus, oracle).
pub fn slice_fetch(base: u64, bytes: &[u8]) -> impl Fn(u64, &mut [u8]) -> usize + '_ {
    move |pc, buf| {
        let Some(off) = pc.checked_sub(base) else {
            return 0;
        };
        let Some(src) = bytes.get(off as usize..) else {
            return 0;
        };
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        n
    }
}
