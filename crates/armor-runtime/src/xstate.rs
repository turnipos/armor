//! Bounds-checked Windows AMD64 `CONTEXT_EX` / `XSTATE` (AVX `YMM_Hi128`) helpers
//! and ARM64EC `CONTEXT_ARM64_FEX_YMMSTATE` constants.
//!
//! Used by `armor-arm64ec` when moving guest `CpuState.ymm_hi[0..16]` across
//! `BeginSimulation`, `NtRaiseException`, `NtContinue`, and `ResetToConsistentState`
//! without `std` or syscalls.

/// Size of a legacy AMD64 `CONTEXT` struct (`sizeof(CONTEXT)`).
pub const CTX_AMD64_SIZE: usize = 0x4d0;
/// Byte offset of `ContextFlags` inside an AMD64 `CONTEXT`.
pub const CTX_AMD64_FLAGS_OFF: usize = 0x30;
/// `CONTEXT_AMD64` flag architecture bit.
pub const CONTEXT_AMD64: u32 = 0x0010_0000;
/// `CONTEXT_AMD64 | CONTEXT_XSTATE` (`0x0010_0040`).
pub const CONTEXT_AMD64_XSTATE: u32 = CONTEXT_AMD64 | 0x40;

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

/// Validate `CONTEXT_EX` after `ctx` and return the `XSTATE` header pointer if
/// `CONTEXT_AMD64_XSTATE` is set and the `XState` chunk is well-formed and large
/// enough for the 64-byte header + 256-byte `YMM_Hi128` area.
///
/// # Safety
/// `ctx` must point to a readable `CTX_AMD64_SIZE`-byte AMD64 `CONTEXT`; when
/// `CONTEXT_AMD64_XSTATE` is set in `ContextFlags`, a `CONTEXT_EX` and its
/// described `All` buffer must be readable immediately following `ctx`.
unsafe fn locate_xstate_header(ctx: *const u8) -> Option<*const u8> {
    if ctx.is_null() {
        return None;
    }
    // SAFETY: caller guarantees `ctx` points to an AMD64 `CONTEXT`.
    let flags = unsafe { (ctx.add(CTX_AMD64_FLAGS_OFF) as *const u32).read_unaligned() };
    if (flags & CONTEXT_AMD64_XSTATE) != CONTEXT_AMD64_XSTATE {
        return None;
    }
    // SAFETY: `CONTEXT_AMD64_XSTATE` implies `CONTEXT_EX` immediately follows `CONTEXT`.
    let ex_ptr = unsafe { ctx.add(CTX_AMD64_SIZE) };
    // SAFETY: `ex_ptr` points to the `CONTEXT_EX` header directly after `CONTEXT`.
    let ex = unsafe { (ex_ptr as *const ContextEx).read_unaligned() };
    let min_xstate = (XSTATE_HEADER_SIZE + YMM_HI_SIZE) as u32;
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
    Some(unsafe { ex_ptr.add(ex.xstate.offset as usize) })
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
}
