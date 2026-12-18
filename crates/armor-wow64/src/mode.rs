//! `ARMOR_WOW64`: which engine runs the 32-bit guest.
//!
//! | Value | Mode |
//! |---|---|
//! | `proxy` | load `libwow64fex.dll` and forward all 23 exports (escape hatch) |
//! | `armor` | Armor's `Mode::X86` core; falls back to `proxy` when it can't start |
//! | unset / other | [`DEFAULT`]: `proxy`, or `armor` when built with `--features default-armor` |
//!
//! Without the `proxy` feature (`build.sh --standalone`) there is no FEX: `DEFAULT` is `armor`,
//! and `proxy`/`fex` or an Armor start failure ends the process with a stderr line.
//!
//! `ARMOR_WOW64_TARGET` overrides the proxied DLL's file name.
//! `ARMOR_WOW64_QUIET=1|0` forces quiet or chatty stderr; unset, a
//! `default-armor` build with `ARMOR_WOW64` unset is quiet (like
//! `libarm64ecarmor.dll`), everything else logs. Failures always log.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Proxy,
    Armor,
}

pub const DEFAULT: Mode = if cfg!(feature = "default-armor") || !cfg!(feature = "proxy") {
    Mode::Armor
} else {
    Mode::Proxy
};

/// The proxied DLL, from the native system directory (like Wine's
/// `load_64bit_module`, `dlls/wow64/syscall.c:894-911`).
#[cfg(feature = "proxy")]
pub const PROXY_DIR: &str = "C:\\windows\\system32\\";
#[cfg(feature = "proxy")]
pub const PROXY_TARGET: &str = "libwow64fex.dll";

fn eq(v: &[u16], s: &str) -> bool {
    v.len() == s.len()
        && v.iter()
            .zip(s.bytes())
            .all(|(&a, b)| a == b as u16 || a == b.to_ascii_uppercase() as u16)
}

/// The mode for an `ARMOR_WOW64` value (UTF-16, as `RtlQueryEnvironmentVariable_U` returns it).
pub fn parse(v: Option<&[u16]>) -> Mode {
    match v {
        Some(v) if eq(v, "proxy") || eq(v, "fex") => Mode::Proxy,
        Some(v) if eq(v, "armor") => Mode::Armor,
        _ => DEFAULT,
    }
}

/// Whether informational log lines are dropped.
pub fn quiet(quiet_env: Option<&[u16]>, mode_env_set: bool) -> bool {
    match quiet_env {
        Some(v) if eq(v, "1") => true,
        Some(v) if eq(v, "0") => false,
        _ => cfg!(feature = "default-armor") && !mode_env_set,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> alloc::vec::Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn parses_env_values() {
        assert_eq!(parse(Some(&w("proxy"))), Mode::Proxy);
        assert_eq!(parse(Some(&w("FEX"))), Mode::Proxy);
        assert_eq!(parse(Some(&w("armor"))), Mode::Armor);
        assert_eq!(parse(Some(&w("Armor"))), Mode::Armor);
        assert_eq!(parse(Some(&w("bogus"))), DEFAULT);
        assert_eq!(parse(None), DEFAULT);
        assert!(quiet(Some(&w("1")), true));
        assert!(!quiet(Some(&w("0")), false));
        assert!(!quiet(None, true), "an explicit ARMOR_WOW64 is chatty");
        assert_eq!(quiet(None, false), cfg!(feature = "default-armor"));
        assert_eq!(
            DEFAULT,
            if cfg!(feature = "default-armor") || !cfg!(feature = "proxy") {
                Mode::Armor
            } else {
                Mode::Proxy
            }
        );
    }
}
