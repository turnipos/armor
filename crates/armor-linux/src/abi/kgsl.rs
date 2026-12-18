//! Qualcomm KGSL (`/dev/kgsl-3d0`) ioctls for an i386 guest: what Mesa
//! Turnip's KGSL backend (`src/freedreno/vulkan/tu_knl_kgsl.cc`) issues,
//! with the structs from KGSL's uapi (`msm_kgsl.h`, as Mesa carries it).
//!
//! x86-64 needs nothing: x86-64 and aarch64 are both LP64 with the same
//! alignment rules, so every KGSL struct, and so every request number, is
//! the same and the ioctl passes through. An i386 guest calls a 64-bit
//! kernel path from a 64-bit host process (the kernel's own compat path is
//! for aarch32 tasks and would not apply): its `long`s, pointers and
//! `size_t`s are 4 bytes and its `u64`s 4-byte aligned, so Armor converts.
//!
//! | ioctl (nr) | i386 / 64-bit size | Armor |
//! |---|---|---|
//! | `DEVICE_GETPROPERTY` (0x02) | 12 / 24 | converted; `KGSL_PROP_DEVICE_INFO`'s `kgsl_devinfo` 24 / 40 too |
//! | `TIMESTAMP_EVENT` (0x33) | 20 / 32 | converted (`priv` → `kgsl_timestamp_event_fence`, same both) |
//! | `GPUMEM_ALLOC_ID` (0x34) | 28 / 48 | converted |
//! | `GPUMEM_GET_INFO` (0x36) | 40 / 72 | converted |
//! | `GPUOBJ_FREE` (0x46), `GPUOBJ_INFO` (0x47) | 28 / 32, 44 / 48 | same fields: the request number and tail padding |
//! | `WAITTIMESTAMP_CTXTID` 0x07, `DRAWCTXT_CREATE` 0x13, `DRAWCTXT_DESTROY` 0x14, `READTIMESTAMP_CTXTID` 0x16, `GPUMEM_FREE_ID` 0x35, `GPUOBJ_ALLOC` 0x45, `GPUOBJ_IMPORT` 0x48, `GPU_COMMAND` 0x4a, `GPUMEM_BIND_RANGES` 0x56, `GPU_AUX_COMMAND` 0x57, `READ_CALIBRATED_TIMESTAMPS` 0x60 | equal | pass |
//!
//! `GPU_COMMAND`'s object and syncpoint lists carry their element size
//! (`objsize`, `syncsize`): KGSL copies each element with
//! `kgsl_copy_struct_from_user` by that stride, so i386's 20-byte
//! `kgsl_command_syncpoint` (64-bit: 24, same fields) works unchanged.
//!
//! GPU addresses KGSL hands a 64-bit process can be above 4 GiB; the
//! i386 views of `GPUMEM_ALLOC_ID`/`GET_INFO` (`unsigned long gpuaddr`)
//! truncate them as the struct must. Turnip allocates with `GPUOBJ_ALLOC`
//! and reads `GPUOBJ_INFO`, whose `u64 gpuaddr` is whole.

/// `_IOC` encoding (asm-generic, x86 and arm64 alike).
pub const fn ioc(dir: u32, ty: u32, nr: u32, size: u32) -> u32 {
    (dir << 30) | (size << 16) | (ty << 8) | nr
}
pub const W: u32 = 1;
pub const R: u32 = 2;
pub const RW: u32 = 3;
pub const TYPE: u32 = 0x09;

const fn rw(nr: u32, size: u32) -> u32 {
    ioc(RW, TYPE, nr, size)
}

/// Requests (`(i386, host)`) of the ioctls that need Armor.
pub mod req {
    use super::{TYPE, W, ioc, rw};
    pub const GETPROPERTY: (u32, u32) = (rw(0x02, 12), rw(0x02, 24));
    pub const TIMESTAMP_EVENT: (u32, u32) = (rw(0x33, 20), rw(0x33, 32));
    pub const GPUMEM_ALLOC_ID: (u32, u32) = (rw(0x34, 28), rw(0x34, 48));
    pub const GPUMEM_GET_INFO: (u32, u32) = (rw(0x36, 40), rw(0x36, 72));
    pub const GPUOBJ_FREE: (u32, u32) = (ioc(W, TYPE, 0x46, 28), ioc(W, TYPE, 0x46, 32));
    pub const GPUOBJ_INFO: (u32, u32) = (rw(0x47, 44), rw(0x47, 48));
}

/// `KGSL_PROP_DEVICE_INFO`.
pub const PROP_DEVICE_INFO: u32 = 1;
pub const DEVINFO_32: usize = 24;
pub const DEVINFO_64: usize = 40;

/// What to do with an i386 ioctl.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv {
    /// Not one of these: pass it on as it is.
    Pass,
    GetProperty,
    TimestampEvent,
    AllocId,
    GetInfo,
    /// The same fields at the same offsets: issue `host` with the struct
    /// padded from `guest` to `host_size` bytes.
    Pad {
        host: u32,
        guest_size: usize,
        host_size: usize,
    },
}

pub fn classify_i386(cmd: u32) -> Conv {
    let pad = |r: (u32, u32), g: usize, h: usize| Conv::Pad {
        host: r.1,
        guest_size: g,
        host_size: h,
    };
    match cmd {
        c if c == req::GETPROPERTY.0 => Conv::GetProperty,
        c if c == req::TIMESTAMP_EVENT.0 => Conv::TimestampEvent,
        c if c == req::GPUMEM_ALLOC_ID.0 => Conv::AllocId,
        c if c == req::GPUMEM_GET_INFO.0 => Conv::GetInfo,
        c if c == req::GPUOBJ_FREE.0 => pad(req::GPUOBJ_FREE, 28, 32),
        c if c == req::GPUOBJ_INFO.0 => pad(req::GPUOBJ_INFO, 44, 48),
        _ => Conv::Pass,
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(w)
}
fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

/// `kgsl_device_getproperty` {type, value*, sizebytes}: (type, value, size).
pub fn getprop_from_32(g: &[u8; 12]) -> (u32, u64, u64) {
    (
        u32_at(g, 0),
        u64::from(u32_at(g, 4)),
        u64::from(u32_at(g, 8)),
    )
}

pub fn getprop_64(ty: u32, value: u64, size: u64) -> [u8; 24] {
    let mut h = [0u8; 24];
    put32(&mut h, 0, ty);
    put64(&mut h, 8, value);
    put64(&mut h, 16, size);
    h
}

/// `kgsl_devinfo` {device_id, chip_id, mmu_enabled, ulong
/// gmem_gpubaseaddr, gpu_id, size_t gmem_sizebytes}, 64-bit → i386.
pub fn devinfo_to_32(h: &[u8; DEVINFO_64]) -> [u8; DEVINFO_32] {
    let mut g = [0u8; DEVINFO_32];
    put32(&mut g, 0, u32_at(h, 0));
    put32(&mut g, 4, u32_at(h, 4));
    put32(&mut g, 8, u32_at(h, 8));
    put32(&mut g, 12, u64_at(h, 16) as u32);
    put32(&mut g, 16, u32_at(h, 24));
    put32(&mut g, 20, u64_at(h, 32) as u32);
    g
}

/// `kgsl_timestamp_event` {int type, timestamp, context_id, priv*, size_t len}.
pub fn timestamp_event_64(g: &[u8; 20]) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[..12].copy_from_slice(&g[..12]);
    put64(&mut h, 16, u64::from(u32_at(g, 12)));
    put64(&mut h, 24, u64::from(u32_at(g, 16)));
    h
}

/// `kgsl_gpumem_alloc_id` {id, flags, size_t size, mmapsize, ulong gpuaddr,
/// ulong pad\[2\]}.
pub fn alloc_id_64(g: &[u8; 28]) -> [u8; 48] {
    let mut h = [0u8; 48];
    h[..8].copy_from_slice(&g[..8]);
    put64(&mut h, 8, u64::from(u32_at(g, 8)));
    put64(&mut h, 16, u64::from(u32_at(g, 12)));
    put64(&mut h, 24, u64::from(u32_at(g, 16)));
    h
}

pub fn alloc_id_32(h: &[u8; 48]) -> [u8; 28] {
    let mut g = [0u8; 28];
    g[..8].copy_from_slice(&h[..8]);
    put32(&mut g, 8, u64_at(h, 8) as u32);
    put32(&mut g, 12, u64_at(h, 16) as u32);
    put32(&mut g, 16, u64_at(h, 24) as u32);
    g
}

/// `kgsl_gpumem_get_info` {ulong gpuaddr, id, flags, size_t size,
/// mmapsize, ulong useraddr, ulong pad\[4\]}.
pub fn get_info_64(g: &[u8; 40]) -> [u8; 72] {
    let mut h = [0u8; 72];
    put64(&mut h, 0, u64::from(u32_at(g, 0)));
    h[8..16].copy_from_slice(&g[4..12]);
    put64(&mut h, 16, u64::from(u32_at(g, 12)));
    put64(&mut h, 24, u64::from(u32_at(g, 16)));
    put64(&mut h, 32, u64::from(u32_at(g, 20)));
    h
}

pub fn get_info_32(h: &[u8; 72]) -> [u8; 40] {
    let mut g = [0u8; 40];
    put32(&mut g, 0, u64_at(h, 0) as u32);
    g[4..12].copy_from_slice(&h[8..16]);
    put32(&mut g, 12, u64_at(h, 16) as u32);
    put32(&mut g, 16, u64_at(h, 24) as u32);
    put32(&mut g, 20, u64_at(h, 32) as u32);
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_numbers() {
        // 64-bit values as Turnip's x86-64 and aarch64 builds compute them.
        assert_eq!(req::GETPROPERTY, (0xc00c_0902, 0xc018_0902));
        assert_eq!(req::TIMESTAMP_EVENT, (0xc014_0933, 0xc020_0933));
        assert_eq!(req::GPUMEM_ALLOC_ID, (0xc01c_0934, 0xc030_0934));
        assert_eq!(req::GPUMEM_GET_INFO, (0xc028_0936, 0xc048_0936));
        assert_eq!(req::GPUOBJ_FREE, (0x401c_0946, 0x4020_0946));
        assert_eq!(req::GPUOBJ_INFO, (0xc02c_0947, 0xc030_0947));
        // Equal on both: these pass.
        for same in [
            rw(0x13, 8),  // DRAWCTXT_CREATE
            rw(0x45, 48), // GPUOBJ_ALLOC
            rw(0x48, 32), // GPUOBJ_IMPORT
            rw(0x4a, 64), // GPU_COMMAND
            rw(0x56, 32), // GPUMEM_BIND_RANGES
            rw(0x57, 48), // GPU_AUX_COMMAND
            rw(0x60, 32), // READ_CALIBRATED_TIMESTAMPS
            ioc(W, TYPE, 0x07, 12),
        ] {
            assert_eq!(classify_i386(same), Conv::Pass, "{same:#x}");
        }
        assert_eq!(
            classify_i386(req::GPUOBJ_INFO.0),
            Conv::Pad {
                host: 0xc030_0947,
                guest_size: 44,
                host_size: 48
            }
        );
        // The host numbers never arrive from an i386 guest as these.
        assert_eq!(classify_i386(req::GETPROPERTY.1), Conv::Pass);
    }

    #[test]
    fn getproperty_and_devinfo() {
        let mut g = [0u8; 12];
        g[..4].copy_from_slice(&PROP_DEVICE_INFO.to_le_bytes());
        g[4..8].copy_from_slice(&0x0804_a000u32.to_le_bytes());
        g[8..12].copy_from_slice(&24u32.to_le_bytes());
        let (ty, v, n) = getprop_from_32(&g);
        assert_eq!((ty, v, n), (1, 0x0804_a000, 24));
        let h = getprop_64(ty, 0x7000_0000, DEVINFO_64 as u64);
        assert_eq!(u64_at(&h, 8), 0x7000_0000);
        assert_eq!(u64_at(&h, 16), 40);
        let mut d = [0u8; DEVINFO_64];
        put32(&mut d, 0, 3); // device_id
        put32(&mut d, 4, 0x0702_0000); // chip_id
        put32(&mut d, 8, 1);
        put64(&mut d, 16, 0x0010_0000); // gmem_gpubaseaddr
        put32(&mut d, 24, 740); // gpu_id
        put64(&mut d, 32, 0x0020_0000); // gmem_sizebytes
        let s = devinfo_to_32(&d);
        assert_eq!(
            [
                u32_at(&s, 0),
                u32_at(&s, 4),
                u32_at(&s, 8),
                u32_at(&s, 12),
                u32_at(&s, 16),
                u32_at(&s, 20)
            ],
            [3, 0x0702_0000, 1, 0x0010_0000, 740, 0x0020_0000]
        );
    }

    #[test]
    fn memory_and_event_structs() {
        // gpumem_alloc_id: id 0, flags, size 64 KiB in; id 9, gpuaddr out.
        let mut g = [0u8; 28];
        put32(&mut g, 4, 0x10);
        put32(&mut g, 8, 0x1_0000);
        let h = alloc_id_64(&g);
        assert_eq!((u32_at(&h, 4), u64_at(&h, 8)), (0x10, 0x1_0000));
        let mut h = h;
        put32(&mut h, 0, 9);
        put64(&mut h, 16, 0x1_0000); // mmapsize
        put64(&mut h, 24, 0xfc00_1000);
        let back = alloc_id_32(&h);
        assert_eq!(
            (u32_at(&back, 0), u32_at(&back, 12), u32_at(&back, 16)),
            (9, 0x1_0000, 0xfc00_1000)
        );

        let mut gi = [0u8; 40];
        put32(&mut gi, 4, 9); // id in
        let h = get_info_64(&gi);
        assert_eq!(u32_at(&h, 8), 9);
        let mut h = h;
        put64(&mut h, 0, 0xfc00_1000);
        put64(&mut h, 24, 0x2000);
        put64(&mut h, 32, 0xe000_0000);
        let back = get_info_32(&h);
        assert_eq!(
            (
                u32_at(&back, 0),
                u32_at(&back, 4),
                u32_at(&back, 16),
                u32_at(&back, 20)
            ),
            (0xfc00_1000, 9, 0x2000, 0xe000_0000)
        );

        // timestamp_event: type FENCE, ts 7, ctx 2, priv, len 4.
        let mut te = [0u8; 20];
        put32(&mut te, 0, 2);
        put32(&mut te, 4, 7);
        put32(&mut te, 8, 2);
        put32(&mut te, 12, 0x0806_0000);
        put32(&mut te, 16, 4);
        let h = timestamp_event_64(&te);
        assert_eq!(
            (u32_at(&h, 4), u64_at(&h, 16), u64_at(&h, 24)),
            (7, 0x0806_0000, 4)
        );
    }
}
