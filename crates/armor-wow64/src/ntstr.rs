//! `ANSI_STRING` names for ntdll's loader calls.
//!
//! Wine's `LdrGetProcedureAddress` reads the export name as a C string, not
//! `len` bytes, so the buffer must end in NUL. A name without it fails the
//! lookup silently (`__wine_dbg_write` did, so GUI games lost all `armor:`
//! lines).

/// `(len, max)` of an `ANSI_STRING` over `name`, which must end in exactly
/// one NUL. Panics (at compile time when used in a `const`) otherwise.
pub const fn ansi_lens(name: &[u8]) -> (u16, u16) {
    let n = name.len();
    assert!(n >= 2 && n <= u16::MAX as usize, "bad ANSI_STRING length");
    assert!(name[n - 1] == 0, "ANSI_STRING name must end in NUL");
    assert!(
        name[n - 2] != 0,
        "ANSI_STRING name is empty or doubly NUL-terminated"
    );
    ((n - 1) as u16, n as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_exclude_the_nul_from_len_only() {
        assert_eq!(ansi_lens(b"__wine_dbg_write\0"), (16, 17));
        assert_eq!(ansi_lens(b"__wine_unix_call_dispatcher\0"), (27, 28));
    }

    #[test]
    #[should_panic(expected = "must end in NUL")]
    fn rejects_a_name_without_nul() {
        ansi_lens(b"__wine_dbg_write");
    }

    #[test]
    #[should_panic(expected = "doubly")]
    fn rejects_a_doubly_terminated_name() {
        ansi_lens(b"x\0\0");
    }
}
