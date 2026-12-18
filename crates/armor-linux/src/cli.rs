//! `armor-linux [--rootfs DIR] [--strace] [--argv0 NAME] [--] <elf> [args...]`

/// Parsed command line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub rootfs: Option<String>,
    pub strace: bool,
    /// `argv[0]` for the guest when it differs from the path (`execve`).
    pub argv0: Option<String>,
    pub program: String,
    pub args: Vec<String>,
    /// `execve` re-exec: an fd holding the guest's seccomp filters
    /// (`seccomp::serialize`), read once at start.
    pub seccomp_fd: Option<i32>,
}

impl Options {
    /// The guest's `argv`.
    pub fn guest_argv(&self) -> Vec<String> {
        let mut v = vec![self.argv0.clone().unwrap_or_else(|| self.program.clone())];
        v.extend(self.args.iter().cloned());
        v
    }

    /// Armor's own flags, to repeat on a re-exec.
    pub fn armor_flags(&self) -> Vec<String> {
        let mut v = Vec::new();
        if let Some(r) = &self.rootfs {
            v.push("--rootfs".into());
            v.push(r.clone());
        }
        if self.strace {
            v.push("--strace".into());
        }
        v
    }
}

pub const USAGE: &str =
    "usage: armor-linux [--rootfs DIR] [--strace] [--argv0 NAME] [--] <elf> [args...]";

/// Armor's flags end at the first non-flag (the guest program); everything
/// after belongs to the guest, flags included.
pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Options, String> {
    let mut it = args.into_iter();
    let mut o = Options::default();
    loop {
        let Some(a) = it.next() else {
            return Err(USAGE.into());
        };
        match a.as_str() {
            "--rootfs" => o.rootfs = Some(it.next().ok_or("--rootfs needs DIR")?),
            "--argv0" => o.argv0 = Some(it.next().ok_or("--argv0 needs NAME")?),
            "--strace" => o.strace = true,
            "--seccomp-fd" => {
                let n = it.next().ok_or("--seccomp-fd needs FD")?;
                o.seccomp_fd = Some(n.parse().map_err(|_| "--seccomp-fd needs FD")?);
            }
            "-h" | "--help" => return Err(USAGE.into()),
            "--" => {
                o.program = it.next().ok_or(USAGE)?;
                break;
            }
            s if s.starts_with("--rootfs=") => o.rootfs = Some(s["--rootfs=".len()..].into()),
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown flag {s}\n{USAGE}"));
            }
            _ => {
                o.program = a;
                break;
            }
        }
    }
    o.args = it.collect();
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(v: &[&str]) -> Result<Options, String> {
        parse(v.iter().map(|s| s.to_string()))
    }

    #[test]
    fn parses_flags_then_guest_argv() {
        let o = p(&["--rootfs", "/r", "--strace", "/bin/ls", "-l", "--strace"]).unwrap();
        assert_eq!(o.rootfs.as_deref(), Some("/r"));
        assert!(o.strace);
        assert_eq!(o.program, "/bin/ls");
        assert_eq!(o.args, vec!["-l", "--strace"]);
        assert_eq!(o.guest_argv(), vec!["/bin/ls", "-l", "--strace"]);
        assert_eq!(o.armor_flags(), vec!["--rootfs", "/r", "--strace"]);
    }

    #[test]
    fn argv0_double_dash_and_errors() {
        let o = p(&["--argv0", "bash", "--", "--weird-name"]).unwrap();
        assert_eq!(o.program, "--weird-name");
        assert_eq!(o.guest_argv(), vec!["bash"]);
        assert_eq!(
            p(&["--rootfs=/x", "a"]).unwrap().rootfs.as_deref(),
            Some("/x")
        );
        assert!(p(&[]).is_err());
        assert!(p(&["--rootfs"]).is_err());
        assert!(p(&["--bogus", "a"]).is_err());
        assert!(p(&["--strace"]).is_err());
        assert_eq!(
            p(&["--seccomp-fd", "1001", "a"]).unwrap().seccomp_fd,
            Some(1001)
        );
        assert!(p(&["--seccomp-fd", "x", "a"]).is_err());
    }
}
