//! `execve` planning (`docs/linux-elf.md` §6.4). A guest `execve` of an x86
//! program re-executes Armor itself (`/proc/self/exe`) with the same flags,
//! so the new image starts in a fresh translator; host-native programs run
//! directly; `#!` scripts run their (usually x86) interpreter under Armor.

use crate::cli::Options;
use crate::elf::{Class, EM_386, EM_X86_64, identify};

/// What `execve(path)` should become.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecKind {
    Guest(Class),
    /// An ELF for another machine (aarch64 host tools): exec it as is.
    Native,
    /// `#!interp [arg]` (Linux `binfmt_script`).
    Script {
        interp: String,
        arg: Option<String>,
    },
    /// Not executable (`ENOEXEC`).
    Unknown,
}

/// Linux reads at most this many bytes of a `#!` line (`BINPRM_BUF_SIZE`).
pub const BINPRM_BUF_SIZE: usize = 256;

pub fn classify(head: &[u8]) -> ExecKind {
    if let Some((class, m)) = identify(head) {
        return match (class, m) {
            (Class::Elf64, EM_X86_64) | (Class::Elf32, EM_386) => ExecKind::Guest(class),
            _ => ExecKind::Native,
        };
    }
    match parse_shebang(head) {
        Some((interp, arg)) => ExecKind::Script { interp, arg },
        None => ExecKind::Unknown,
    }
}

/// `#!` line → interpreter and its single optional argument (everything
/// after the first run of blanks, trailing blanks trimmed), like Linux.
pub fn parse_shebang(head: &[u8]) -> Option<(String, Option<String>)> {
    let rest = head.strip_prefix(b"#!")?;
    let rest = &rest[..rest.len().min(BINPRM_BUF_SIZE - 2)];
    let line = &rest[..rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len())];
    let line = std::str::from_utf8(line).ok()?;
    let line = line.trim_matches([' ', '\t', '\r']);
    if line.is_empty() {
        return None;
    }
    let (interp, arg) = match line.find([' ', '\t']) {
        Some(i) => (&line[..i], Some(line[i..].trim_matches([' ', '\t']))),
        None => (line, None),
    };
    Some((interp.into(), arg.filter(|a| !a.is_empty()).map(Into::into)))
}

/// The host `argv` for a guest `execve(path, argv)` that runs under Armor.
/// `self_flags` are Armor's own flags ([`Options::armor_flags`]).
pub fn reexec_argv(
    self_flags: &[String],
    kind: &ExecKind,
    path: &str,
    argv: &[String],
) -> Vec<String> {
    let mut v = vec!["armor-linux".to_string()];
    v.extend(self_flags.iter().cloned());
    match kind {
        ExecKind::Script { interp, arg } => {
            // binfmt_script: interp [arg] path argv[1..] (argv[0] dropped).
            v.push("--".into());
            v.push(interp.clone());
            v.extend(arg.iter().cloned());
            v.push(path.into());
            v.extend(argv.iter().skip(1).cloned());
        }
        _ => {
            if let Some(a0) = argv.first().filter(|a| a.as_str() != path) {
                v.push("--argv0".into());
                v.push(a0.clone());
            }
            v.push("--".into());
            v.push(path.into());
            v.extend(argv.iter().skip(1).cloned());
        }
    }
    v
}

/// Round-trip check: the re-exec argv parses back to the same guest argv.
pub fn reparse(argv: &[String]) -> Result<Options, String> {
    crate::cli::parse(argv.iter().skip(1).cloned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn classifies_elf_and_scripts() {
        let e = crate::elf::tests::pie64();
        assert_eq!(classify(&e), ExecKind::Guest(Class::Elf64));
        let mut a = e.clone();
        a[18..20].copy_from_slice(&crate::elf::EM_AARCH64.to_le_bytes());
        assert_eq!(classify(&a), ExecKind::Native);
        assert_eq!(
            classify(b"#!/bin/sh\necho"),
            ExecKind::Script {
                interp: "/bin/sh".into(),
                arg: None
            }
        );
        assert_eq!(classify(b"plain text"), ExecKind::Unknown);
    }

    #[test]
    fn shebang_like_linux() {
        assert_eq!(
            parse_shebang(b"#! /usr/bin/env  python3 -u \r\nx"),
            Some(("/usr/bin/env".into(), Some("python3 -u".into())))
        );
        assert_eq!(
            parse_shebang(b"#!/bin/bash"),
            Some(("/bin/bash".into(), None))
        );
        assert_eq!(parse_shebang(b"#!   \n"), None);
        assert_eq!(parse_shebang(b"#/bin/sh"), None);
    }

    #[test]
    fn reexec_keeps_flags_argv0_and_args() {
        let flags = s(&["--rootfs", "/r", "--strace"]);
        let v = reexec_argv(
            &flags,
            &ExecKind::Guest(Class::Elf64),
            "/usr/bin/steam",
            &s(&["steam", "-silent"]),
        );
        assert_eq!(
            v,
            s(&[
                "armor-linux",
                "--rootfs",
                "/r",
                "--strace",
                "--argv0",
                "steam",
                "--",
                "/usr/bin/steam",
                "-silent"
            ])
        );
        let o = reparse(&v).unwrap();
        assert_eq!(o.guest_argv(), s(&["steam", "-silent"]));
        assert_eq!(o.program, "/usr/bin/steam");
        assert_eq!(o.rootfs.as_deref(), Some("/r"));
    }

    #[test]
    fn reexec_scripts_through_their_interpreter() {
        let k = ExecKind::Script {
            interp: "/bin/sh".into(),
            arg: Some("-e".into()),
        };
        let v = reexec_argv(&[], &k, "/opt/run.sh", &s(&["run", "a", "b"]));
        assert_eq!(
            v,
            s(&[
                "armor-linux",
                "--",
                "/bin/sh",
                "-e",
                "/opt/run.sh",
                "a",
                "b"
            ])
        );
        let o = reparse(&v).unwrap();
        assert_eq!(
            o.guest_argv(),
            s(&["/bin/sh", "-e", "/opt/run.sh", "a", "b"])
        );
    }
}
