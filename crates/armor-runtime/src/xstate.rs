//! Bounds-checked Windows AMD64 & WoW64 `CONTEXT_EX` / `XSTATE` (AVX `YMM_Hi128`)
//! helpers and ARM64EC `CONTEXT_ARM64_FEX_YMMSTATE` constants.
//!
//! Used by `armor-arm64ec` and `armor-wow64` when moving guest `CpuState.ymm_hi`
//! across context boundaries without `std` or syscalls.

/// Size of a legacy AMD64 `CONTEXT` struct (`sizeof(CONTEXT)`).
pub const CTX_AMD64_SIZE: usize = 0x4d0;
/// Byte offset of `ContextFlags` inside an AMD64 `CONTEXT`.
pub const CTX_AMD64_FLAGS_OFF: usize = 0x30;
/// `CONTEXT_AMD64` flag architecture bit.
pub const CONTEXT_AMD64: u32 = 0x0010_0000;
/// `CONTEXT_AMD64 | CONTEXT_XSTATE` (`0x0010_0040`).
pub const CONTEXT_AMD64_XSTATE: u32 = CONTEXT_AMD64 | 0x40;

/// Size of a legacy WoW64 (`WOW64_CONTEXT`, i386 `CONTEXT`) struct (`0x2cc` bytes).
pub const CTX_WOW64_SIZE: usize = 0x2cc;
/// Byte offset of `ContextFlags` inside a `WOW64_CONTEXT`.
pub const CTX_WOW64_FLAGS_OFF: usize = 0;
/// `WOW64_CONTEXT_i386` flag architecture bit.
pub const CONTEXT_WOW64: u32 = 0x0001_0000;
/// `WOW64_CONTEXT_i386 | WOW64_CONTEXT_XSTATE` (`0x0001_0040`).
pub const CONTEXT_WOW64_XSTATE: u32 = CONTEXT_WOW64 | 0x40;
/// Number of 32-bit guest YMM registers (`YMM0..YMM7`).
pub const WOW64_YMM_HI_COUNT: usize = 8;
/// Minimum `YMM_Hi128` payload bytes for WoW64 (`8 * 16 = 128` bytes).
pub const WOW64_YMM_HI_SIZE: usize = WOW64_YMM_HI_COUNT * 16;

/// `CONTEXT_ARM64` flag architecture bit.
pub const CONTEXT_ARM64: u32 = 0x0040_0000;
/// `CONTEXT_ARM64_FULL` (`CONTROL | INTEGER | FLOATING_POINT`).
pub const CONTEXT_ARM64_FULL: u32 = CONTEXT_ARM64 | 0x7;
/// Wine/FEX ARM64EC extension bit: `ARM64_NT_CONTEXT.V[16..31]` holds guest `YMM0..YMM15[255:128]`.
pub const CONTEXT_ARM64_FEX_YMMSTATE: u32 = CONTEXT_ARM64 | 0x40;
/// Byte offset of `V[16]` inside `ARM64_NT_CONTEXT` (`V[0]` at `0x110`, 16 bytes each).
pub const ARM_V16_OFF: usize = 0x210;

/// XSAVE / XSTATE feature bit 2 (`XSTATE_AVX` = `YMM_Hi128`).
pub const XSTATE_AVX_BIT: u64 = 1 << 2;
/// `XSAVE_AREA_HEADER.CompactionMask` bit 63: compacted XSAVE format.
pub const XSTATE_COMPACTED_BIT: u64 = 1 << 63;
/// Size of `XSAVE_AREA_HEADER` (`Mask`, `CompactionMask`, `Reserved[6]`).
pub const XSTATE_HEADER_SIZE: usize = 0x40;
/// Size of `YMM_Hi128` (`16 * 16` bytes for `YMM0..YMM15[255:128]`).
pub const YMM_HI_SIZE: usize = 16 * 16;

/// Upper sanity bound on `CONTEXT_EX.All.Length` (prevents bogus offsets/sizes).
const MAX_CONTEXT_EX_ALL: u32 = 65_536;

#[repr(C)]
#[derive(Clone, Copy)]
struct ContextChunk {
    offset: i32,
    length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ContextEx {
    all: ContextChunk,
    legacy: ContextChunk,
    xstate: ContextChunk,
}

/// Validate `CONTEXT_EX` after `ctx` for either AMD64 or WoW64 and return
/// `(xstate_header_ptr, xstate_length)` when `xstate_flag` is set and the
/// `XState` chunk is well-formed and large enough for `XSTATE_HEADER_SIZE + min_ymm_bytes`.
///
/// # Safety
/// `ctx` must point to a readable `ctx_size`-byte `CONTEXT`; when `xstate_flag`
/// is set in `ContextFlags`, a `CONTEXT_EX` and its described `All` buffer must
/// be readable immediately following `ctx`.
unsafe fn locate_xstate_header_for(
    ctx: *const u8,
    ctx_size: usize,
    flags_off: usize,
    xstate_flag: u32,
    min_ymm_bytes: usize,
    require_legacy_match: bool,
) -> Option<(*const u8, u32)> {
    if ctx.is_null() {
        return None;
    }
    // SAFETY: caller guarantees `ctx` points to a `ctx_size`-byte `CONTEXT`.
    let flags = unsafe { (ctx.add(flags_off) as *const u32).read_unaligned() };
    if (flags & xstate_flag) != xstate_flag {
        return None;
    }
    // SAFETY: `xstate_flag` implies `CONTEXT_EX` immediately follows `CONTEXT`.
    let ex_ptr = unsafe { ctx.add(ctx_size) };
    // SAFETY: `ex_ptr` points to the `CONTEXT_EX` header directly after `CONTEXT`
    // (4-byte aligned on WoW64 because `0x2cc % 8 == 4`, so unaligned read is required).
    let ex = unsafe { (ex_ptr as *const ContextEx).read_unaligned() };
    if require_legacy_match
        && (ex.legacy.offset != -(ctx_size as i32) || ex.legacy.length < ctx_size as u32)
    {
        return None;
    }
    let min_xstate = (XSTATE_HEADER_SIZE + min_ymm_bytes) as u32;
    if ex.xstate.length < min_xstate
        || ex.all.length < ex.xstate.length
        || ex.all.length > MAX_CONTEXT_EX_ALL
    {
        return None;
    }
    let ex_size = core::mem::size_of::<ContextEx>() as i32;
    if ex.xstate.offset < ex_size {
        return None;
    }
    let rel = (ex.xstate.offset as i64).checked_sub(ex.all.offset as i64)?;
    if rel < 0 {
        return None;
    }
    let end = (rel as u64).checked_add(ex.xstate.length as u64)?;
    if end > ex.all.length as u64 {
        return None;
    }
    // SAFETY: `ex.xstate.offset >= size_of::<ContextEx>()` and lies inside `ex.all`.
    Some((
        unsafe { ex_ptr.add(ex.xstate.offset as usize) },
        ex.xstate.length,
    ))
}

unsafe fn locate_xstate_header(ctx: *const u8) -> Option<*const u8> {
    // SAFETY: forwarded to `locate_xstate_header_for`.
    unsafe {
        locate_xstate_header_for(
            ctx,
            CTX_AMD64_SIZE,
            CTX_AMD64_FLAGS_OFF,
            CONTEXT_AMD64_XSTATE,
            YMM_HI_SIZE,
            false,
        )
    }
    .map(|(p, _)| p)
}

/// Validate a WoW64 (`WOW64_CONTEXT`) `CONTEXT_EX` + `XSTATE` chunk and return
/// `(xstate_header_ptr, xstate_length)` when `WOW64_CONTEXT_XSTATE` is set,
/// `Legacy` matches `-0x2cc`, `XState` holds at least the 64-byte header +
/// 128-byte `YMM0..7` upper halves, and `CompactionMask` permits AVX.
///
/// # Safety
/// `ctx` must point to a readable `WOW64_CONTEXT`; when `CONTEXT_WOW64_XSTATE`
/// is set and `KUSER_SHARED_DATA.XState` is enabled, a `CONTEXT_EX` and its
/// `All` buffer must be readable immediately following `ctx`.
pub unsafe fn locate_wow64_xstate_header(ctx: *const u8) -> Option<(*const u8, u32)> {
    // SAFETY: forwarded to `locate_xstate_header_for`.
    let (xs, len) = unsafe {
        locate_xstate_header_for(
            ctx,
            CTX_WOW64_SIZE,
            CTX_WOW64_FLAGS_OFF,
            CONTEXT_WOW64_XSTATE,
            WOW64_YMM_HI_SIZE,
            true,
        )?
    };
    // SAFETY: verified `len >= XSTATE_HEADER_SIZE + WOW64_YMM_HI_SIZE`.
    let compaction = unsafe { (xs.add(8) as *const u64).read_unaligned() };
    if (compaction & XSTATE_COMPACTED_BIT) != 0 && (compaction & XSTATE_AVX_BIT) == 0 {
        return None;
    }
    Some((xs, len))
}

/// Returns `true` when `ctx` carries a valid WoW64 `CONTEXT_EX` + AVX-capable `XSTATE`.
///
/// # Safety
/// Same requirements as [`locate_wow64_xstate_header`].
pub unsafe fn has_wow64_xstate(ctx: *const u8) -> bool {
    // SAFETY: forwarded to `locate_wow64_xstate_header`.
    unsafe { locate_wow64_xstate_header(ctx) }.is_some()
}

/// Load `YMM0..YMM7[255:128]` from a `WOW64_CONTEXT`'s `XSTATE` chunk (zeroing
/// when AVX is disabled, `WOW64_CONTEXT_XSTATE` is absent/invalid, or
/// `XSTATE_AVX` is clear).
///
/// # Safety
/// Same requirements as [`locate_wow64_xstate_header`].
pub unsafe fn load_wow64_xstate_ymm_hi(ctx: *const u8, avx_enabled: bool) -> [u128; 8] {
    let mut out = [0u128; 8];
    if !avx_enabled {
        return out;
    }
    // SAFETY: forwarded to `locate_wow64_xstate_header`.
    let Some((xs, _)) = (unsafe { locate_wow64_xstate_header(ctx) }) else {
        return out;
    };
    // SAFETY: `locate_wow64_xstate_header` verified at least `XSTATE_HEADER_SIZE + 128` bytes.
    let mask = unsafe { (xs as *const u64).read_unaligned() };
    if (mask & XSTATE_AVX_BIT) == 0 {
        return out;
    }
    // SAFETY: verified payload has at least `8 * 16` readable bytes.
    let payload = unsafe { xs.add(XSTATE_HEADER_SIZE) };
    for (i, slot) in out.iter_mut().enumerate() {
        // SAFETY: `i < 8`, inside verified `WOW64_YMM_HI_SIZE`.
        *slot = unsafe { (payload.add(16 * i) as *const u128).read_unaligned() };
    }
    out
}

/// Write `YMM0..YMM7[255:128]` into a `WOW64_CONTEXT`'s `XSTATE` chunk if
/// present and valid, setting `XSTATE_AVX_BIT` in `XSAVE_AREA_HEADER.Mask` and
/// zeroing `YMM8..YMM15` when the chunk provides full 256-byte `YMM_Hi128` storage.
///
/// # Safety
/// `ctx` must point to a writable `WOW64_CONTEXT` (plus `CONTEXT_EX`/`XSTATE`
/// when `CONTEXT_WOW64_XSTATE` is set in `ContextFlags`).
pub unsafe fn store_wow64_xstate_ymm_hi(ctx: *mut u8, ymm_hi: &[u128; 8]) -> bool {
    // SAFETY: `ctx` is writable and meets `locate_wow64_xstate_header` requirements.
    let Some((xs, len)) = (unsafe { locate_wow64_xstate_header(ctx as *const u8) }) else {
        return false;
    };
    let xs = xs as *mut u8;
    // SAFETY: writable `XSTATE` header and verified `YMM_Hi128` payload.
    unsafe {
        let mask_ptr = xs as *mut u64;
        let mask = mask_ptr.read_unaligned();
        mask_ptr.write_unaligned(mask | XSTATE_AVX_BIT);
        let payload = xs.add(XSTATE_HEADER_SIZE);
        for (i, &val) in ymm_hi.iter().enumerate() {
            (payload.add(16 * i) as *mut u128).write_unaligned(val);
        }
        if len >= (XSTATE_HEADER_SIZE + YMM_HI_SIZE) as u32 {
            for i in WOW64_YMM_HI_COUNT..16 {
                (payload.add(16 * i) as *mut u128).write_unaligned(0);
            }
        }
    }
    true
}

/// Locate the 256-byte `YMM_Hi128` array inside an AMD64 `CONTEXT`'s `XSTATE`
/// chunk, returning `None` when `CONTEXT_XSTATE` is absent, malformed, truncated,
/// or `XSTATE_AVX` is clear (architectural init/zero state).
///
/// # Safety
/// Same requirements as `locate_xstate_header`.
pub unsafe fn locate_xstate_avx(ctx: *const u8) -> Option<*const u8> {
    // SAFETY: forwarded to `locate_xstate_header`.
    let xs = unsafe { locate_xstate_header(ctx)? };
    // SAFETY: `locate_xstate_header` verified at least `XSTATE_HEADER_SIZE + YMM_HI_SIZE` bytes.
    let mask = unsafe { (xs as *const u64).read_unaligned() };
    // SAFETY: `xs + 8` is `XSAVE_AREA_HEADER.CompactionMask` inside the 64-byte header.
    let compaction = unsafe { (xs.add(8) as *const u64).read_unaligned() };
    if (mask & XSTATE_AVX_BIT) == 0 {
        return None;
    }
    if (compaction & XSTATE_COMPACTED_BIT) != 0 && (compaction & XSTATE_AVX_BIT) == 0 {
        return None;
    }
    // In both standard and compacted XSTATE, feature 2 (AVX) is the first extended
    // feature after the 64-byte header (features 0/1 live in legacy `CONTEXT.FltSave`).
    // SAFETY: verified `length >= XSTATE_HEADER_SIZE + YMM_HI_SIZE`.
    Some(unsafe { xs.add(XSTATE_HEADER_SIZE) })
}

/// Load `CpuState.ymm_hi[0..16]` from an AMD64 `CONTEXT` (zeroing when AVX is
/// disabled, `CONTEXT_XSTATE` is absent/invalid, or `XSTATE_AVX` is clear).
///
/// # Safety
/// Same requirements as `locate_xstate_header`.
pub unsafe fn load_xstate_ymm_hi(ctx: *const u8, avx_enabled: bool) -> [u128; 16] {
    let mut out = [0u128; 16];
    if !avx_enabled {
        return out;
    }
    // SAFETY: forwarded to `locate_xstate_avx`.
    if let Some(p) = unsafe { locate_xstate_avx(ctx) } {
        for (i, slot) in out.iter_mut().enumerate() {
            // SAFETY: `p` has at least `16 * 16` readable bytes.
            *slot = unsafe { (p.add(16 * i) as *const u128).read_unaligned() };
        }
    }
    out
}

/// Write `ymm_hi[0..16]` into an AMD64 `CONTEXT`'s `XSTATE` chunk if present and
/// valid, setting `XSTATE_AVX_BIT` in `XSAVE_AREA_HEADER.Mask`. Returns `true`
/// when written.
///
/// # Safety
/// `ctx` must point to a writable AMD64 `CONTEXT` (plus `CONTEXT_EX`/`XSTATE`
/// when `CONTEXT_AMD64_XSTATE` is set in `ContextFlags`).
pub unsafe fn store_xstate_ymm_hi(ctx: *mut u8, ymm_hi: &[u128; 16]) -> bool {
    // SAFETY: `ctx` is writable and meets `locate_xstate_header` requirements.
    let Some(xs) = (unsafe { locate_xstate_header(ctx as *const u8) }) else {
        return false;
    };
    let xs = xs as *mut u8;
    // SAFETY: `locate_xstate_header` verified at least `XSTATE_HEADER_SIZE + YMM_HI_SIZE` bytes.
    let compaction = unsafe { (xs.add(8) as *const u64).read_unaligned() };
    if (compaction & XSTATE_COMPACTED_BIT) != 0 && (compaction & XSTATE_AVX_BIT) == 0 {
        return false;
    }
    // SAFETY: writable `XSTATE` header and 256-byte `YMM_Hi128` payload.
    unsafe {
        let mask_ptr = xs as *mut u64;
        let mask = mask_ptr.read_unaligned();
        mask_ptr.write_unaligned(mask | XSTATE_AVX_BIT);
        let payload = xs.add(XSTATE_HEADER_SIZE);
        for (i, &val) in ymm_hi.iter().enumerate() {
            (payload.add(16 * i) as *mut u128).write_unaligned(val);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(64))]
    struct FullXStateBuf {
        ctx: [u8; CTX_AMD64_SIZE],
        ex: ContextEx,
        _pad: [u8; 0x30 - core::mem::size_of::<ContextEx>()],
        xstate: [u8; XSTATE_HEADER_SIZE + YMM_HI_SIZE],
    }

    fn make_buf(flags: u32, mask: u64, compaction: u64) -> FullXStateBuf {
        let mut b = FullXStateBuf {
            ctx: [0; CTX_AMD64_SIZE],
            ex: ContextEx {
                all: ContextChunk {
                    offset: -(CTX_AMD64_SIZE as i32),
                    length: (CTX_AMD64_SIZE + 0x30 + XSTATE_HEADER_SIZE + YMM_HI_SIZE) as u32,
                },
                legacy: ContextChunk {
                    offset: -(CTX_AMD64_SIZE as i32),
                    length: CTX_AMD64_SIZE as u32,
                },
                xstate: ContextChunk {
                    offset: 0x30,
                    length: (XSTATE_HEADER_SIZE + YMM_HI_SIZE) as u32,
                },
            },
            _pad: [0; 0x30 - core::mem::size_of::<ContextEx>()],
            xstate: [0; XSTATE_HEADER_SIZE + YMM_HI_SIZE],
        };
        b.ctx[CTX_AMD64_FLAGS_OFF..CTX_AMD64_FLAGS_OFF + 4].copy_from_slice(&flags.to_le_bytes());
        b.xstate[0..8].copy_from_slice(&mask.to_le_bytes());
        b.xstate[8..16].copy_from_slice(&compaction.to_le_bytes());
        b
    }

    fn sample_ymm() -> [u128; 16] {
        let mut v = [0u128; 16];
        for (i, slot) in v.iter_mut().enumerate() {
            let k = (i as u128) + 1;
            *slot = (k << 96) | ((k * 0x1111_2222) << 32) | (0xdead_beef ^ k);
        }
        v
    }

    #[test]
    fn roundtrip_standard_and_compacted() {
        let ymm = sample_ymm();
        let mut buf = make_buf(CONTEXT_AMD64 | 0x1f | 0x40, 0x3, 0);
        // Before AVX bit is set, load returns zeros.
        // SAFETY: `buf` is a complete `FullXStateBuf`.
        let got = unsafe { load_xstate_ymm_hi(buf.ctx.as_ptr(), true) };
        assert_eq!(got, [0u128; 16]);
        // Store sets AVX bit and writes all 16 upper halves.
        // SAFETY: `buf` is a valid writable `FullXStateBuf`.
        assert!(unsafe { store_xstate_ymm_hi(buf.ctx.as_mut_ptr(), &ymm) });
        let mask = u64::from_le_bytes(buf.xstate[0..8].try_into().unwrap());
        assert_eq!(mask, 0x7);
        // SAFETY: `buf` is a complete `FullXStateBuf`.
        assert_eq!(unsafe { load_xstate_ymm_hi(buf.ctx.as_ptr(), true) }, ymm);
        // When avx_enabled == false, load returns zeros.
        // SAFETY: `buf` is a complete `FullXStateBuf`.
        let got_off = unsafe { load_xstate_ymm_hi(buf.ctx.as_ptr(), false) };
        assert_eq!(got_off, [0u128; 16]);

        // Compacted format with AVX bit in CompactionMask works identically.
        let mut cbuf = make_buf(
            CONTEXT_AMD64_XSTATE,
            0x3,
            XSTATE_COMPACTED_BIT | XSTATE_AVX_BIT | 0x3,
        );
        // SAFETY: `cbuf` is a valid writable `FullXStateBuf`.
        assert!(unsafe { store_xstate_ymm_hi(cbuf.ctx.as_mut_ptr(), &ymm) });
        // SAFETY: `cbuf` is a complete `FullXStateBuf`.
        assert_eq!(unsafe { load_xstate_ymm_hi(cbuf.ctx.as_ptr(), true) }, ymm);

        // Compacted format WITHOUT AVX bit in CompactionMask rejects store & load.
        let mut cbuf_no_avx = make_buf(CONTEXT_AMD64_XSTATE, 0x7, XSTATE_COMPACTED_BIT | 0x3);
        // SAFETY: `cbuf_no_avx` is a valid writable `FullXStateBuf`.
        assert!(!unsafe { store_xstate_ymm_hi(cbuf_no_avx.ctx.as_mut_ptr(), &ymm) });
        // SAFETY: `cbuf_no_avx` is a complete `FullXStateBuf`.
        let got_no_avx = unsafe { load_xstate_ymm_hi(cbuf_no_avx.ctx.as_ptr(), true) };
        assert_eq!(got_no_avx, [0u128; 16]);
    }

    #[test]
    fn rejects_missing_flag_and_malformed_bounds() {
        let ymm = sample_ymm();
        // Missing CONTEXT_XSTATE flag.
        let mut no_flag = make_buf(CONTEXT_AMD64 | 0x1f, 0x7, 0);
        // SAFETY: `no_flag` is a valid writable `FullXStateBuf`.
        assert!(!unsafe { store_xstate_ymm_hi(no_flag.ctx.as_mut_ptr(), &ymm) });
        // SAFETY: `no_flag` is a complete `FullXStateBuf`.
        let got_nf = unsafe { load_xstate_ymm_hi(no_flag.ctx.as_ptr(), true) };
        assert_eq!(got_nf, [0u128; 16]);

        // Truncated XState.Length (< 0x140).
        let mut trunc = make_buf(CONTEXT_AMD64_XSTATE, 0x7, 0);
        trunc.ex.xstate.length = (XSTATE_HEADER_SIZE + YMM_HI_SIZE - 1) as u32;
        // SAFETY: `trunc` has readable `CONTEXT` + `CONTEXT_EX`.
        assert!(unsafe { locate_xstate_avx(trunc.ctx.as_ptr()) }.is_none());

        // Overlapping/negative XState.Offset (< sizeof(ContextEx)).
        let mut neg = make_buf(CONTEXT_AMD64_XSTATE, 0x7, 0);
        neg.ex.xstate.offset = 8;
        // SAFETY: `neg` has readable `CONTEXT` + `CONTEXT_EX`.
        assert!(unsafe { locate_xstate_avx(neg.ctx.as_ptr()) }.is_none());

        // XState extends past All.Length.
        let mut oob = make_buf(CONTEXT_AMD64_XSTATE, 0x7, 0);
        oob.ex.all.length = 0x500;
        // SAFETY: `oob` has readable `CONTEXT` + `CONTEXT_EX`.
        assert!(unsafe { locate_xstate_avx(oob.ctx.as_ptr()) }.is_none());

        // Huge All.Length rejected.
        let mut huge = make_buf(CONTEXT_AMD64_XSTATE, 0x7, 0);
        huge.ex.all.length = MAX_CONTEXT_EX_ALL + 1;
        // SAFETY: `huge` has readable `CONTEXT` + `CONTEXT_EX`.
        assert!(unsafe { locate_xstate_avx(huge.ctx.as_ptr()) }.is_none());

        // Null context pointer safely returns zeros.
        // SAFETY: `load_xstate_ymm_hi` explicitly handles null pointers.
        let got_null = unsafe { load_xstate_ymm_hi(core::ptr::null(), true) };
        assert_eq!(got_null, [0u128; 16]);
    }

    #[test]
    fn wow64_xstate_handles_4byte_alignment_24_and_32_byte_ex_and_bounds() {
        // Mirrors Wine's `WOW64_CPURESERVED` (4 B) + `WOW64_CONTEXT` (0x2cc, 4 B aligned!)
        // + `CONTEXT_EX` (24 B or 32 B) + 64-byte-aligned `XSTATE` (0x140 or 0xc0).
        let ymm8: [u128; 8] = core::array::from_fn(|i| {
            let k = (i as u128) + 0x10;
            (k << 96) | ((k * 0x3333_4444) << 32) | (0xcafe_babe ^ k)
        });

        for &(xs_off, xs_len) in &[
            (24usize, (XSTATE_HEADER_SIZE + WOW64_YMM_HI_SIZE) as u32), // 24-byte CONTEXT_EX, 8 YMMs
            (0x34usize, (XSTATE_HEADER_SIZE + YMM_HI_SIZE) as u32), // 32-byte CONTEXT_EX + align64 pad, 16-slot XSTATE
        ] {
            // Allocate with intentional +4 byte offset so `ctx` is 4-byte (not 8-byte) aligned.
            let mut raw = [0u8; 4 + CTX_WOW64_SIZE + 0x80 + XSTATE_HEADER_SIZE + YMM_HI_SIZE];
            // SAFETY: `+4` stays well within `raw`.
            let ctx = unsafe { raw.as_mut_ptr().add(4) };
            let flags = CONTEXT_WOW64 | 0x3f | 0x40;
            // SAFETY: `ctx` has full `WOW64_CONTEXT + CONTEXT_EX + XSTATE` backing inside `raw`.
            unsafe {
                (ctx as *mut u32).write_unaligned(flags);
                let ex_ptr = ctx.add(CTX_WOW64_SIZE);
                let ex = ContextEx {
                    all: ContextChunk {
                        offset: -(CTX_WOW64_SIZE as i32),
                        length: (CTX_WOW64_SIZE + xs_off + xs_len as usize) as u32,
                    },
                    legacy: ContextChunk {
                        offset: -(CTX_WOW64_SIZE as i32),
                        length: CTX_WOW64_SIZE as u32,
                    },
                    xstate: ContextChunk {
                        offset: xs_off as i32,
                        length: xs_len,
                    },
                };
                (ex_ptr as *mut ContextEx).write_unaligned(ex);
                let xs = ex_ptr.add(xs_off);
                (xs as *mut u64).write_unaligned(0x3);
                (xs.add(8) as *mut u64).write_unaligned(0);
                // Dirty YMM8..15 when full 0x140 XSTATE is present.
                if xs_len as usize >= XSTATE_HEADER_SIZE + YMM_HI_SIZE {
                    for i in 8..16 {
                        (xs.add(XSTATE_HEADER_SIZE + 16 * i) as *mut u128)
                            .write_unaligned(u128::MAX);
                    }
                }

                assert!(has_wow64_xstate(ctx as *const u8));
                // AVX bit initially clear -> returns zeros.
                assert_eq!(load_wow64_xstate_ymm_hi(ctx as *const u8, true), [0u128; 8]);
                // Store sets AVX bit, writes YMM0..7, zeroes YMM8..15 if space permits.
                assert!(store_wow64_xstate_ymm_hi(ctx, &ymm8));
                assert_eq!((xs as *const u64).read_unaligned(), 0x7);
                assert_eq!(load_wow64_xstate_ymm_hi(ctx as *const u8, true), ymm8);
                assert_eq!(
                    load_wow64_xstate_ymm_hi(ctx as *const u8, false),
                    [0u128; 8]
                );
                if xs_len as usize >= XSTATE_HEADER_SIZE + YMM_HI_SIZE {
                    for i in 8..16 {
                        assert_eq!(
                            (xs.add(XSTATE_HEADER_SIZE + 16 * i) as *const u128).read_unaligned(),
                            0,
                            "YMM{i} hi must be zeroed on WoW64"
                        );
                    }
                }
                // Bad Legacy.Offset rejected.
                let mut bad = ex;
                bad.legacy.offset = -0x200;
                (ex_ptr as *mut ContextEx).write_unaligned(bad);
                assert!(!has_wow64_xstate(ctx as *const u8));
                assert!(!store_wow64_xstate_ymm_hi(ctx, &ymm8));
                // Compacted without AVX bit rejected.
                (ex_ptr as *mut ContextEx).write_unaligned(ex);
                (xs.add(8) as *mut u64).write_unaligned(XSTATE_COMPACTED_BIT | 0x3);
                assert!(!has_wow64_xstate(ctx as *const u8));
                assert_eq!(load_wow64_xstate_ymm_hi(ctx as *const u8, true), [0u128; 8]);
                // Truncated (< 0x40 + 128) rejected.
                (xs.add(8) as *mut u64).write_unaligned(0);
                let mut trunc = ex;
                trunc.xstate.length = (XSTATE_HEADER_SIZE + WOW64_YMM_HI_SIZE - 1) as u32;
                (ex_ptr as *mut ContextEx).write_unaligned(trunc);
                assert!(!has_wow64_xstate(ctx as *const u8));
                // Missing XSTATE flag rejected.
                (ex_ptr as *mut ContextEx).write_unaligned(ex);
                (ctx as *mut u32).write_unaligned(CONTEXT_WOW64 | 0x3f);
                assert!(!has_wow64_xstate(ctx as *const u8));
            }
        }
    }
}
