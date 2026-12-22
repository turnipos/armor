//! Chroot-less RootFS overlay (`docs/linux-elf.md` §5).
//!
//! The guest sees one filesystem: x86-64 libraries and tools from the
//! RootFS (`--rootfs DIR`, e.g. Debian x86-64 or the Steam Linux Runtime)
//! laid over the host's. Live host trees (`/proc`, `/dev`, `/tmp`, the
//! user's home, game data) always pass through, so pids, devices, sockets
//! and saves are the real ones. A few files that must describe an x86 CPU
//! or the guest program are virtual.
//!
//! Rule per path (after making it absolute and lexically normal):
//! 1. a virtual file (`/proc/self/exe`, `/proc/<pid>/exe`, `/proc/cpuinfo`) → [`Resolved::Virtual`];
//! 2. under a passthrough prefix → the host path;
//! 3. present in the RootFS → the RootFS path;
//! 4. otherwise → the host path (so creating new files outside the RootFS works).
//!
//! Rule 3 walks the path one component at a time and follows RootFS
//! symlinks itself, so absolute links inside the RootFS (Debian's
//! `/lib64/ld-linux-x86-64.so.2 -> /lib/x86_64-linux-gnu/…`, merged-usr
//! `/bin -> usr/bin`) stay inside it: the host kernel would follow them to
//! the host's own `/lib`. The returned RootFS path holds no symlink the
//! kernel still has to follow (the last component only when the call
//! doesn't follow it: `lstat`, `readlink`, `unlink`, `O_NOFOLLOW`).

use std::path::{Path, PathBuf};

/// Host-live trees, never redirected into the RootFS.
pub const PASSTHROUGH: &[&str] = &[
    "/proc", "/sys", "/dev", "/tmp", "/run", "/home", "/data", "/media",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualFile {
    /// `readlink("/proc/self/exe")` → the guest program, not Armor.
    SelfExe,
    /// An x86-64 `/proc/cpuinfo` matching Armor's CPUID.
    CpuInfo,
    /// The guest's own `/proc/self/maps` (`crate::maps`), without Armor.
    Maps,
    /// `/proc/self/smaps` and `smaps_rollup` of the guest (`crate::procfs`).
    Smaps,
    SmapsRollup,
    /// `/proc/self/status` with the guest's name, size and no tracer.
    Status,
    /// Another process's `/proc/<pid>/exe`: its guest exe when it is a
    /// Armor process (`linux/ptrace.rs` `remote_exe`), else the host's.
    PidExe(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolved {
    Host(PathBuf),
    RootFs(PathBuf),
    Virtual(VirtualFile),
}

impl Resolved {
    /// The host path to hand to the kernel, if this is a real file.
    pub fn host_path(&self) -> Option<&Path> {
        match self {
            Resolved::Host(p) | Resolved::RootFs(p) => Some(p),
            Resolved::Virtual(_) => None,
        }
    }
}

/// What resolution needs to know about host files (tests pass a fake).
pub trait View {
    /// `lstat`: `None` if `p` is missing, `Some(true)` for a symlink.
    fn lstat(&self, p: &Path) -> Option<bool>;
    fn readlink(&self, p: &Path) -> Option<String>;
}

/// The real filesystem.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostView;

impl View for HostView {
    fn lstat(&self, p: &Path) -> Option<bool> {
        std::fs::symlink_metadata(p)
            .ok()
            .map(|m| m.file_type().is_symlink())
    }

    fn readlink(&self, p: &Path) -> Option<String> {
        std::fs::read_link(p)
            .ok()
            .and_then(|t| t.to_str().map(String::from))
    }
}

/// Symlinks followed before giving up (Linux `MAXSYMLINKS`).
const MAX_LINKS: u32 = 40;

#[derive(Clone, Debug)]
pub struct RootFs {
    root: Option<PathBuf>,
    passthrough: Vec<String>,
    /// Our own pid, so `/proc/<pid>/exe` is virtual too; 0 = ask the host
    /// each time (a forked child is a new pid: Wine's wineserver resolves
    /// `/proc/self/exe` after it daemonizes).
    pid: u32,
}

/// Make `path` absolute against `cwd` and remove `.`, `..` and repeated
/// slashes lexically (`..` at `/` stays at `/`).
pub fn normalize(path: &str, cwd: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let joined;
    let full = if path.starts_with('/') {
        path
    } else {
        joined = format!("{cwd}/{path}");
        &joined
    };
    for c in full.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            c => parts.push(c),
        }
    }
    let mut s = String::with_capacity(full.len());
    for p in &parts {
        s.push('/');
        s.push_str(p);
    }
    if s.is_empty() {
        s.push('/');
    }
    s
}

/// `path` is `prefix` or below it (component boundary: `/procfs` is not
/// under `/proc`).
fn under(path: &str, prefix: &str) -> bool {
    path.strip_prefix(prefix)
        .is_some_and(|r| r.is_empty() || r.starts_with('/'))
}

impl RootFs {
    /// `root = None` runs without a RootFS (static guests, host x86 libs).
    pub fn new(root: Option<PathBuf>, pid: u32) -> RootFs {
        RootFs {
            root,
            passthrough: PASSTHROUGH.iter().map(|s| s.to_string()).collect(),
            pid,
        }
    }

    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    pub fn add_passthrough(&mut self, prefix: &str) {
        self.passthrough.push(normalize(prefix, "/"));
    }

    fn virtual_file(&self, p: &str) -> Option<VirtualFile> {
        if p == "/proc/cpuinfo" {
            return Some(VirtualFile::CpuInfo);
        }
        let rest = p.strip_prefix("/proc/")?;
        let (who, file) = rest.split_once('/')?;
        let pid = if self.pid != 0 {
            self.pid
        } else {
            std::process::id()
        };
        let me = who == "self" || who == "thread-self" || who.parse::<u32>() == Ok(pid);
        match file {
            "exe" if me => Some(VirtualFile::SelfExe),
            "exe" => who.parse().ok().map(VirtualFile::PidExe),
            "maps" if me => Some(VirtualFile::Maps),
            "smaps" if me => Some(VirtualFile::Smaps),
            "smaps_rollup" if me => Some(VirtualFile::SmapsRollup),
            "status" if me => Some(VirtualFile::Status),
            // /proc/self/task/<tid>/maps: every thread shares the map.
            f if me && f.starts_with("task/") && f.ends_with("/maps") => Some(VirtualFile::Maps),
            _ => None,
        }
    }

    /// Resolve a guest path. `follow_last`: whether the call follows a
    /// symlink in the last component (`open`, `stat`: yes; `lstat`,
    /// `readlink`, `unlink`: no).
    pub fn resolve(&self, guest: &str, cwd: &str, follow_last: bool, view: &impl View) -> Resolved {
        self.resolve_in(normalize(guest, cwd), follow_last, view, 0)
    }

    fn resolve_in(&self, p: String, follow_last: bool, view: &impl View, links: u32) -> Resolved {
        if let Some(v) = self.virtual_file(&p) {
            return Resolved::Virtual(v);
        }
        let Some(root) = &self.root else {
            return Resolved::Host(PathBuf::from(p));
        };
        if self.passthrough.iter().any(|pre| under(&p, pre)) {
            return self.resolve_host(p, follow_last, view, links);
        }
        let inside = |g: &str| {
            if g == "/" || g.is_empty() {
                root.clone()
            } else {
                root.join(g.trim_start_matches('/'))
            }
        };
        if links > MAX_LINKS {
            // Let the kernel report ELOOP on the unresolved path.
            return Resolved::RootFs(inside(&p));
        }
        let comps: Vec<&str> = p.split('/').filter(|c| !c.is_empty()).collect();
        let mut cur = String::new();
        for (i, c) in comps.iter().enumerate() {
            let cand = format!("{cur}/{c}");
            let host = inside(&cand);
            let last = i + 1 == comps.len();
            match view.lstat(&host) {
                // Missing in the RootFS: rule 4.
                None => return Resolved::Host(PathBuf::from(p)),
                Some(true) if !last || follow_last => {
                    let Some(t) = view.readlink(&host) else {
                        return Resolved::RootFs(inside(&p));
                    };
                    let dir = if cur.is_empty() { "/" } else { cur.as_str() };
                    let target = normalize(&t, dir);
                    let rest = comps[i + 1..].join("/");
                    let next = if rest.is_empty() {
                        target
                    } else {
                        normalize(&rest, &target)
                    };
                    return self.resolve_in(next, follow_last, view, links + 1);
                }
                _ => cur = cand,
            }
        }
        Resolved::RootFs(inside(&p))
    }

    /// A passthrough path: the host's, except that a symlink on it with an
    /// absolute target means a guest path (Wine's `dosdevices/z:` -> `/` is
    /// the guest's root, the RootFS, not the host's). Kernel trees (`/proc`,
    /// `/sys`, `/dev`) keep the host's own links (`/proc/self/fd/N`).
    fn resolve_host(&self, p: String, follow_last: bool, view: &impl View, links: u32) -> Resolved {
        const KERNEL: [&str; 3] = ["/proc", "/sys", "/dev"];
        if links > MAX_LINKS || KERNEL.iter().any(|k| under(&p, k)) {
            return Resolved::Host(PathBuf::from(p));
        }
        let comps: Vec<&str> = p.split('/').filter(|c| !c.is_empty()).collect();
        let mut cur = String::new();
        for (i, c) in comps.iter().enumerate() {
            let cand = format!("{cur}/{c}");
            let last = i + 1 == comps.len();
            match view.lstat(Path::new(&cand)) {
                None => break,
                Some(true) if !last || follow_last => {
                    let Some(t) = view.readlink(Path::new(&cand)) else {
                        break;
                    };
                    if !t.starts_with('/') {
                        // Relative: the host resolves it the same way.
                        cur = cand;
                        continue;
                    }
                    let rest = comps[i + 1..].join("/");
                    let next = if rest.is_empty() {
                        normalize(&t, "/")
                    } else {
                        normalize(&rest, &t)
                    };
                    return self.resolve_in(next, follow_last, view, links + 1);
                }
                _ => cur = cand,
            }
        }
        Resolved::Host(PathBuf::from(p))
    }

    /// The guest path of a host path Armor got back from the kernel
    /// (`getcwd`, `readlink` of `/proc/self/fd/N`): strip the RootFS prefix.
    pub fn to_guest(&self, host: &str) -> String {
        if let Some(root) = self.root.as_ref().and_then(|r| r.to_str()) {
            let root = root.trim_end_matches('/');
            if let Some(rest) = host.strip_prefix(root)
                && (rest.is_empty() || rest.starts_with('/'))
            {
                return if rest.is_empty() {
                    "/".into()
                } else {
                    rest.into()
                };
            }
        }
        host.into()
    }
}

/// An x86-64 `/proc/cpuinfo` for `ncpu` CPUs from Armor's CPUID (vendor,
/// brand, the feature leaves glibc and games parse for `flags`).
pub fn cpuinfo(ncpu: usize) -> String {
    cpuinfo_with(ncpu, false, false, false, false)
}

/// [`cpuinfo`] parameterized with the active AVX and host crypto feature bits.
pub fn cpuinfo_with(ncpu: usize, avx: bool, aes: bool, pmull: bool, sha: bool) -> String {
    let n = ncpu.max(1);
    let flags = cpu_flags(n, avx, aes, pmull, sha);
    let mut s = String::new();
    for i in 0..n {
        s.push_str(&format!(
            "processor\t: {i}\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 44\n\
             model name\t: Armor x86-64 SSE4.2 @ 1.00GHz\nstepping\t: 2\ncpu MHz\t\t: 1000.000\n\
             cache size\t: 4096 KB\nphysical id\t: 0\nsiblings\t: {n}\ncore id\t\t: {i}\n\
             cpu cores\t: {n}\napicid\t\t: {i}\nfpu\t\t: yes\nfpu_exception\t: yes\n\
             cpuid level\t: 22\nwp\t\t: yes\nflags\t\t: {flags}\nbogomips\t: 2000.00\n\
             clflush size\t: 64\ncache_alignment\t: 64\n\
             address sizes\t: 40 bits physical, 48 bits virtual\npower management:\n\n",
        ));
    }
    s
}

/// Linux `flags` names for the CPUID leaf 1 / 7 / 0x80000001 bits Armor
/// reports (`arch/x86/include/asm/cpufeatures.h` names).
fn cpu_flags(ncpu: usize, avx: bool, aes: bool, pmull: bool, sha: bool) -> String {
    use armor_core::cpuid;
    let count = ncpu.clamp(1, 255) as u8;
    let l1 = cpuid::query_full(1, 0, avx, aes, pmull, sha, count);
    let l7 = cpuid::query_full(7, 0, avx, aes, pmull, sha, count);
    let ext = cpuid::query_full(0x8000_0001, 0, avx, aes, pmull, sha, count);
    let edx1 = l1[3];
    let ecx1 = l1[2];
    let ebx7 = l7[1];
    const EDX1: &[(u32, &str)] = &[
        (0, "fpu"),
        (1, "vme"),
        (2, "de"),
        (3, "pse"),
        (4, "tsc"),
        (5, "msr"),
        (6, "pae"),
        (7, "mce"),
        (8, "cx8"),
        (9, "apic"),
        (11, "sep"),
        (12, "mtrr"),
        (13, "pge"),
        (14, "mca"),
        (15, "cmov"),
        (16, "pat"),
        (17, "pse36"),
        (19, "clflush"),
        (23, "mmx"),
        (24, "fxsr"),
        (25, "sse"),
        (26, "sse2"),
        (28, "ht"),
    ];
    const ECX1: &[(u32, &str)] = &[
        (0, "pni"),
        (1, "pclmulqdq"),
        (9, "ssse3"),
        (12, "fma"),
        (13, "cx16"),
        (19, "sse4_1"),
        (20, "sse4_2"),
        (22, "movbe"),
        (23, "popcnt"),
        (25, "aes"),
        (26, "xsave"),
        (28, "avx"),
        (29, "f16c"),
        (30, "rdrand"),
    ];
    const EBX7: &[(u32, &str)] = &[
        (0, "fsgsbase"),
        (3, "bmi1"),
        (5, "avx2"),
        (8, "bmi2"),
        (9, "erms"),
        (19, "adx"),
        (29, "sha_ni"),
    ];
    const EXT_EDX: &[(u32, &str)] = &[(11, "syscall"), (20, "nx"), (27, "rdtscp"), (29, "lm")];
    const EXT_ECX: &[(u32, &str)] = &[(0, "lahf_lm"), (5, "abm"), (8, "3dnowprefetch")];
    let mut out: Vec<&str> = Vec::new();
    for (word, table) in [
        (edx1, EDX1),
        (ecx1, ECX1),
        (ebx7, EBX7),
        (ext[3], EXT_EDX),
        (ext[2], EXT_ECX),
    ] {
        out.extend(
            table
                .iter()
                .filter(|&&(b, _)| word & (1 << b) != 0)
                .map(|&(_, n)| n),
        );
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fs() -> RootFs {
        RootFs::new(Some(PathBuf::from("/opt/rootfs-x86")), 4242)
    }

    /// A fake RootFS: `files` exist, `links` are symlinks; `all` makes
    /// every other path exist as a plain file.
    struct Fake {
        files: &'static [&'static str],
        links: &'static [(&'static str, &'static str)],
        all: bool,
    }

    impl View for Fake {
        fn lstat(&self, p: &Path) -> Option<bool> {
            let s = p.to_str().unwrap();
            if self.links.iter().any(|l| l.0 == s) {
                Some(true)
            } else {
                (self.all || self.files.contains(&s)).then_some(false)
            }
        }

        fn readlink(&self, p: &Path) -> Option<String> {
            let s = p.to_str().unwrap();
            self.links
                .iter()
                .find(|l| l.0 == s)
                .map(|l| l.1.to_string())
        }
    }

    const ANY: Fake = Fake {
        files: &[],
        links: &[],
        all: true,
    };

    /// A Debian-like merged-usr RootFS.
    const DEB: Fake = Fake {
        files: &[
            "/opt/rootfs-x86",
            "/opt/rootfs-x86/lib",
            "/opt/rootfs-x86/lib/x86_64-linux-gnu",
            "/opt/rootfs-x86/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
            "/opt/rootfs-x86/lib/x86_64-linux-gnu/libc.so.6",
            "/opt/rootfs-x86/lib64",
            "/opt/rootfs-x86/usr",
            "/opt/rootfs-x86/usr/bin",
            "/opt/rootfs-x86/usr/bin/ls",
            "/opt/rootfs-x86/etc",
            "/opt/rootfs-x86/etc/ld.so.cache",
            "/opt/rootfs-x86/var",
        ],
        links: &[
            (
                "/opt/rootfs-x86/lib64/ld-linux-x86-64.so.2",
                "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
            ),
            ("/opt/rootfs-x86/bin", "usr/bin"),
            ("/opt/rootfs-x86/var/run", "/run"),
            ("/opt/rootfs-x86/loop", "/loop"),
            ("/opt/rootfs-x86/usr/bin/sh", "dash"),
        ],
        all: false,
    };

    #[test]
    fn normalizes_lexically() {
        assert_eq!(normalize("/a//b/./c/../d", "/"), "/a/b/d");
        assert_eq!(normalize("x/../../y", "/home/user"), "/home/y");
        assert_eq!(normalize("../../..", "/a"), "/");
        assert_eq!(normalize("", "/tmp"), "/tmp");
        assert_eq!(normalize("/", "/x"), "/");
    }

    #[test]
    fn rootfs_files_win_over_host_files() {
        let r = fs();
        assert_eq!(
            r.resolve("../etc/ld.so.cache", "/usr", true, &DEB),
            Resolved::RootFs("/opt/rootfs-x86/etc/ld.so.cache".into())
        );
        // Missing in the RootFS: the host path (new files, host-only files).
        assert_eq!(
            r.resolve("/etc/hostname", "/", true, &DEB),
            Resolved::Host("/etc/hostname".into())
        );
        assert_eq!(
            r.resolve("/", "/", true, &DEB),
            Resolved::RootFs("/opt/rootfs-x86".into())
        );
    }

    #[test]
    fn rootfs_symlinks_resolve_inside_the_rootfs() {
        let r = fs();
        // Absolute link: stays in the RootFS, not the host's /lib.
        assert_eq!(
            r.resolve("/lib64/ld-linux-x86-64.so.2", "/", true, &DEB),
            Resolved::RootFs("/opt/rootfs-x86/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2".into())
        );
        // lstat/readlink see the link itself.
        assert_eq!(
            r.resolve("/lib64/ld-linux-x86-64.so.2", "/", false, &DEB),
            Resolved::RootFs("/opt/rootfs-x86/lib64/ld-linux-x86-64.so.2".into())
        );
        // Relative directory link mid-path (merged usr), then a file link.
        assert_eq!(
            r.resolve("/bin/ls", "/", true, &DEB),
            Resolved::RootFs("/opt/rootfs-x86/usr/bin/ls".into())
        );
        assert_eq!(
            r.resolve("/bin/sh", "/tmp", true, &DEB),
            Resolved::Host("/usr/bin/dash".into()),
            "sh -> dash, missing dash falls back to the host path"
        );
        // A RootFS link into a passthrough tree lands on the host.
        assert_eq!(
            r.resolve("/var/run/dbus/socket", "/", true, &DEB),
            Resolved::Host("/run/dbus/socket".into())
        );
        // Loops end (the kernel reports ELOOP).
        assert_eq!(
            r.resolve("/loop", "/", true, &DEB),
            Resolved::RootFs("/opt/rootfs-x86/loop".into())
        );
    }

    #[test]
    fn live_trees_pass_through() {
        let r = fs();
        let any = ANY; // even if the RootFS has its own copy
        for p in [
            "/proc/self/limits",
            "/proc",
            "/sys/devices/system/cpu/online",
            "/dev/null",
            "/dev/dri/renderD128",
            "/tmp/.X11-unix/X0",
            "/run/user/1000/wayland-0",
            "/home/user/.steam",
            "/data/media/0",
            "/media",
            "/media/sd/7B5F-F5ED/PCGames/game.exe",
        ] {
            assert_eq!(
                r.resolve(p, "/", true, &any),
                Resolved::Host(p.into()),
                "{p}"
            );
        }
        // Component boundary: not a passthrough prefix.
        assert_eq!(
            r.resolve("/procfs/x", "/", true, &any),
            Resolved::RootFs("/opt/rootfs-x86/procfs/x".into())
        );
        assert_eq!(
            r.resolve("/media2/x", "/", true, &any),
            Resolved::RootFs("/opt/rootfs-x86/media2/x".into())
        );
        assert_eq!(
            r.resolve("/var/lib/dpkg/status", "/", true, &any),
            Resolved::RootFs("/opt/rootfs-x86/var/lib/dpkg/status".into())
        );
        // `..` can't climb out of a passthrough into the RootFS by accident.
        assert_eq!(
            r.resolve("/tmp/../etc/ld.so.cache", "/", true, &DEB),
            Resolved::RootFs("/opt/rootfs-x86/etc/ld.so.cache".into())
        );
    }

    #[test]
    fn virtual_files() {
        let r = fs();
        let any = ANY;
        assert_eq!(
            r.resolve("/proc/self/exe", "/", true, &any),
            Resolved::Virtual(VirtualFile::SelfExe)
        );
        assert_eq!(
            r.resolve("/proc/4242/exe", "/", true, &any),
            Resolved::Virtual(VirtualFile::SelfExe)
        );
        assert_eq!(
            r.resolve("/proc/thread-self/exe", "/", true, &any),
            Resolved::Virtual(VirtualFile::SelfExe)
        );
        assert_eq!(
            r.resolve("exe", "/proc/self", true, &any),
            Resolved::Virtual(VirtualFile::SelfExe)
        );
        assert_eq!(
            r.resolve("/proc/cpuinfo", "/", true, &any),
            Resolved::Virtual(VirtualFile::CpuInfo)
        );
        assert_eq!(
            r.resolve("/proc/self/maps", "/", true, &any),
            Resolved::Virtual(VirtualFile::Maps)
        );
        assert_eq!(
            r.resolve("/proc/4242/maps", "/", true, &any),
            Resolved::Virtual(VirtualFile::Maps)
        );
        assert_eq!(
            r.resolve("/proc/self/task/4243/maps", "/", true, &any),
            Resolved::Virtual(VirtualFile::Maps)
        );
        assert_eq!(
            r.resolve("/proc/1/maps", "/", true, &any),
            Resolved::Host("/proc/1/maps".into())
        );
        assert_eq!(
            r.resolve("/proc/self/smaps", "/", true, &any),
            Resolved::Virtual(VirtualFile::Smaps)
        );
        assert_eq!(
            r.resolve("/proc/4242/smaps_rollup", "/", true, &any),
            Resolved::Virtual(VirtualFile::SmapsRollup)
        );
        assert_eq!(
            r.resolve("/proc/thread-self/status", "/", true, &any),
            Resolved::Virtual(VirtualFile::Status)
        );
        assert_eq!(
            r.resolve("/proc/self/pagemap", "/", true, &any),
            Resolved::Host("/proc/self/pagemap".into())
        );
        // Another process's exe: its guest exe if it runs under Armor.
        assert_eq!(
            r.resolve("/proc/1/exe", "/", true, &any),
            Resolved::Virtual(VirtualFile::PidExe(1))
        );
        // Virtual even without a RootFS.
        let bare = RootFs::new(None, 7);
        assert_eq!(
            bare.resolve("/proc/7/exe", "/", true, &any),
            Resolved::Virtual(VirtualFile::SelfExe)
        );
        assert_eq!(
            bare.resolve("/lib/x", "/", true, &any),
            Resolved::Host("/lib/x".into())
        ); // pid 0 follows the live pid (a forked child is a new one).
        let live = RootFs::new(None, 0);
        let me = format!("/proc/{}/exe", std::process::id());
        assert_eq!(
            live.resolve(&me, "/", true, &any),
            Resolved::Virtual(VirtualFile::SelfExe)
        );
        let other = std::process::id() + 1;
        assert_eq!(
            live.resolve(&format!("/proc/{other}/exe"), "/", true, &any),
            Resolved::Virtual(VirtualFile::PidExe(other))
        );
    }

    #[test]
    fn absolute_links_on_passthrough_paths_are_guest_paths() {
        // Wine's prefix in /tmp: dosdevices/z: -> / (the guest root) and
        // c: -> ../drive_c (relative: left to the host).
        let v = Fake {
            files: &[
                "/tmp/pfx",
                "/tmp/pfx/dosdevices",
                "/tmp/pfx/drive_c",
                "/opt/rootfs-x86/usr",
                "/opt/rootfs-x86/usr/lib",
                "/opt/rootfs-x86/usr/lib/k.dll",
                "/tmp",
            ],
            links: &[
                ("/tmp/pfx/dosdevices/z:", "/"),
                ("/tmp/pfx/dosdevices/c:", "../drive_c"),
            ],
            all: false,
        };
        let r = fs();
        assert_eq!(
            r.resolve("/tmp/pfx/dosdevices/z:/usr/lib/k.dll", "/", true, &v),
            Resolved::RootFs("/opt/rootfs-x86/usr/lib/k.dll".into())
        );
        assert_eq!(
            r.resolve("/tmp/pfx/dosdevices/z:", "/", true, &v),
            Resolved::RootFs("/opt/rootfs-x86".into())
        );
        // lstat/readlink of the link itself: the host's.
        assert_eq!(
            r.resolve("/tmp/pfx/dosdevices/z:", "/", false, &v),
            Resolved::Host("/tmp/pfx/dosdevices/z:".into())
        );
        // Out of the RootFS through z: (a host-only tree such as /w).
        assert_eq!(
            r.resolve("/tmp/pfx/dosdevices/z:/w/game/a.exe", "/", true, &v),
            Resolved::Host("/w/game/a.exe".into())
        );
        assert_eq!(
            r.resolve("/tmp/pfx/dosdevices/c:/windows", "/", true, &v),
            Resolved::Host("/tmp/pfx/dosdevices/c:/windows".into())
        );
        // Kernel trees keep their own links.
        assert_eq!(
            r.resolve("/proc/self/fd/3", "/", true, &v),
            Resolved::Host("/proc/self/fd/3".into())
        );
    }

    #[test]
    fn extra_passthrough_and_reverse_mapping() {
        let mut r = fs();
        r.add_passthrough("/mnt/sdcard/");
        assert_eq!(
            r.resolve("/mnt/sdcard/games", "/", true, &ANY),
            Resolved::Host("/mnt/sdcard/games".into())
        );
        assert_eq!(r.to_guest("/opt/rootfs-x86/usr/bin"), "/usr/bin");
        assert_eq!(r.to_guest("/opt/rootfs-x86"), "/");
        assert_eq!(
            r.to_guest("/opt/rootfs-x86-other/a"),
            "/opt/rootfs-x86-other/a"
        );
        assert_eq!(r.to_guest("/home/user"), "/home/user");
    }

    #[test]
    fn cpuinfo_describes_armors_cpu() {
        let c = cpuinfo(2);
        assert!(c.contains("processor\t: 1\n"));
        assert!(c.contains("vendor_id\t: GenuineIntel"));
        let flags = c.lines().find(|l| l.starts_with("flags")).unwrap();
        for f in [
            " sse2", " ssse3", " sse4_2", " cx16", " lm", " syscall", " popcnt",
        ] {
            assert!(flags.contains(f), "{f} in {flags}");
        }
        assert!(!flags.contains("avx512"));
    }
}
