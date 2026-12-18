//! Guest views of `/proc/self/{smaps,smaps_rollup,status}` (`docs/linux-elf.md`
//! §2.5): built from the guest's map table (`crate::maps`), so Armor's
//! static-PIE image, code cache, heap and thread stacks stay hidden, with
//! the memory counters (Rss, Pss, Swap, ...) taken from the host's own
//! `smaps` for the same address ranges. Anti-cheat scanners, Wine and
//! `pthread_getattr_np`-style readers see one x86-64 process.
//!
//! Formatting follows `fs/proc/task_mmu.c` (`show_smap`, `__show_smap`,
//! `show_smap_vma_flags`) and `fs/proc/array.c`.

use crate::abi::flags::mmap::{PROT_EXEC, PROT_READ, PROT_WRITE};
use crate::maps::{Mapping, Maps, Name};
use std::collections::BTreeMap;
use std::fmt::Write;

/// The counters `show_smap` prints, in order (all in kB).
pub const FIELDS: &[&str] = &[
    "Rss",
    "Pss",
    "Pss_Dirty",
    "Shared_Clean",
    "Shared_Dirty",
    "Private_Clean",
    "Private_Dirty",
    "Referenced",
    "Anonymous",
    "KSM",
    "LazyFree",
    "AnonHugePages",
    "ShmemPmdMapped",
    "FilePmdMapped",
    "Shared_Hugetlb",
    "Private_Hugetlb",
    "Swap",
    "SwapPss",
    "Locked",
];

/// One host `smaps` entry: its range and its kB counters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostEntry {
    pub start: u64,
    pub end: u64,
    pub kb: BTreeMap<String, u64>,
}

/// Parse the host's `/proc/self/smaps`.
pub fn parse_host_smaps(text: &str) -> Vec<HostEntry> {
    let mut out: Vec<HostEntry> = Vec::new();
    for line in text.lines() {
        let first = line.split_whitespace().next().unwrap_or("");
        if let Some((a, b)) = first.split_once('-')
            && let (Ok(s), Ok(e)) = (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16))
        {
            out.push(HostEntry {
                start: s,
                end: e,
                kb: BTreeMap::new(),
            });
            continue;
        }
        if let (Some(cur), Some((k, v))) = (out.last_mut(), line.split_once(':'))
            && let Some(n) = v
                .trim()
                .strip_suffix("kB")
                .and_then(|n| n.trim().parse().ok())
        {
            cur.kb.insert(k.to_string(), n);
        }
    }
    out
}

/// A guest range's counters: the host entries it overlaps, prorated by the
/// overlapping fraction (guest and host ranges usually coincide).
pub fn counters(host: &[HostEntry], start: u64, end: u64) -> BTreeMap<&'static str, u64> {
    let mut c: BTreeMap<&'static str, u64> = FIELDS.iter().map(|&f| (f, 0)).collect();
    for h in host.iter().filter(|h| h.start < end && start < h.end) {
        let ov = end.min(h.end) - start.max(h.start);
        let total = h.end - h.start;
        for &f in FIELDS {
            if let Some(&v) = h.kb.get(f) {
                *c.get_mut(f).unwrap_or(&mut 0) +=
                    (u128::from(v) * u128::from(ov) / u128::from(total.max(1))) as u64;
            }
        }
    }
    c
}

/// `VmFlags` mnemonics for a guest mapping (`show_smap_vma_flags`).
pub fn vm_flags(m: &Mapping) -> String {
    let mut f: Vec<&str> = Vec::new();
    if m.prot & PROT_READ != 0 {
        f.push("rd");
    }
    if m.prot & PROT_WRITE != 0 {
        f.push("wr");
    }
    if m.prot & PROT_EXEC != 0 {
        f.push("ex");
    }
    if m.shared {
        f.push("sh");
    }
    f.extend(["mr", "mw", "me"]);
    if m.shared {
        f.push("ms");
    }
    if m.name == Name::Stack {
        f.push("gd");
    }
    if !m.shared && m.prot & PROT_WRITE != 0 {
        f.push("ac");
    }
    if m.name == Name::Vdso {
        f.push("de");
    }
    f.push("sd");
    f.join(" ")
}

fn kb_line(s: &mut String, label: &str, v: u64) {
    let _ = writeln!(s, "{:<16}{v:>8} kB", format!("{label}:"));
}

/// `/proc/self/smaps` for the guest.
pub fn render_smaps(maps: &Maps, host: &[HostEntry]) -> String {
    let mut s = String::new();
    for m in maps.merged() {
        let mut one = Maps::new();
        one.map(m.clone());
        s.push_str(&one.render());
        kb_line(&mut s, "Size", (m.end - m.start) >> 10);
        kb_line(&mut s, "KernelPageSize", 4);
        kb_line(&mut s, "MMUPageSize", 4);
        let c = counters(host, m.start, m.end);
        for &f in FIELDS {
            kb_line(&mut s, f, c[f]);
        }
        let _ = writeln!(s, "THPeligible:    {:>8}", 0);
        let _ = writeln!(s, "VmFlags: {}", vm_flags(&m));
    }
    s
}

/// `/proc/self/smaps_rollup` for the guest.
pub fn render_smaps_rollup(maps: &Maps, host: &[HostEntry]) -> String {
    let merged = maps.merged();
    let (Some(first), Some(last)) = (merged.first(), merged.last()) else {
        return String::new();
    };
    let mut s = String::new();
    let head = format!("{:08x}-{:08x} ---p 00000000 00:00 0", first.start, last.end);
    let _ = writeln!(s, "{head:<72} [rollup]");
    let mut sum: BTreeMap<&str, u64> = FIELDS.iter().map(|&f| (f, 0)).collect();
    for m in &merged {
        for (k, v) in counters(host, m.start, m.end) {
            *sum.get_mut(k).unwrap_or(&mut 0) += v;
        }
    }
    for &f in FIELDS {
        kb_line(&mut s, f, sum[f]);
    }
    s
}

/// `/proc/self/status` for the guest: the host's, with `Name` (the guest
/// program, 15 bytes like `comm`), `VmPeak`/`VmSize` (the guest's mappings)
/// and `Seccomp`/`Seccomp_filters` (the guest's mode and filter count,
/// which Armor runs). `TracerPid` stays the host's: a guest tracer traces
/// through the host's ptrace (`linux/ptrace.rs`).
pub fn rewrite_status(host: &str, name: &str, vm_size_kb: u64, seccomp: (u8, usize)) -> String {
    let comm: String = name.chars().take(15).collect();
    let mut out = String::with_capacity(host.len());
    for line in host.lines() {
        let key = line.split(':').next().unwrap_or("");
        match key {
            "Name" => {
                let _ = writeln!(out, "Name:\t{comm}");
            }
            // Guest seccomp runs in Armor; the host has none for the guest.
            "Seccomp" => {
                let _ = writeln!(out, "Seccomp:\t{}", seccomp.0);
            }
            "Seccomp_filters" => {
                let _ = writeln!(out, "Seccomp_filters:\t{}", seccomp.1);
            }
            "VmPeak" | "VmSize" => {
                let _ = writeln!(out, "{key}:\t{vm_size_kb:>8} kB");
            }
            _ => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out
}

/// Total size of the guest's mappings in kB.
pub fn guest_vm_kb(maps: &Maps) -> u64 {
    maps.iter().map(|m| (m.end - m.start) >> 10).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOST: &str = "\
555555554000-555555556000 r--p 00000000 00:25 2834909                    /usr/bin/cat
Size:                  8 kB
Rss:                   8 kB
Pss:                   4 kB
Shared_Clean:          8 kB
Private_Dirty:         0 kB
Swap:                  0 kB
VmFlags: rd mr mw me sd
7fffff7ff000-7ffffffff000 rw-p 00000000 00:00 0
Size:               8192 kB
Rss:                  24 kB
Pss:                  24 kB
Private_Dirty:        24 kB
Anonymous:            24 kB
VmFlags: rd wr mr mw me ac sd
aaaaaaaa0000-aaaaab000000 r-xp 00000000 00:25 99                         /w/armor-linux
Size:              18000 kB
Rss:               12000 kB
";

    fn guest() -> Maps {
        let mut m = Maps::new();
        m.map(Mapping {
            start: 0x5555_5555_4000,
            end: 0x5555_5555_6000,
            prot: PROT_READ,
            shared: false,
            offset: 0,
            dev: (0, 0x25),
            inode: 2_834_909,
            name: Name::File("/usr/bin/cat".into()),
        });
        m.map(Mapping::anon(
            0x7fff_ff7f_f000,
            0x7fff_ffff_f000,
            PROT_READ | PROT_WRITE,
            Name::Stack,
        ));
        m
    }

    #[test]
    fn host_smaps_parse() {
        let h = parse_host_smaps(HOST);
        assert_eq!(h.len(), 3);
        assert_eq!(h[1].kb["Rss"], 24);
        assert_eq!(h[2].start, 0xaaaa_aaaa_0000);
    }

    #[test]
    fn smaps_shows_only_guest_mappings_with_host_counters() {
        let h = parse_host_smaps(HOST);
        let s = render_smaps(&guest(), &h);
        assert!(!s.contains("armor-linux"), "Armor's image stays hidden");
        assert!(s.contains("/usr/bin/cat\nSize:                  8 kB\n"));
        assert!(s.contains("KernelPageSize:        4 kB\n"));
        assert!(
            s.contains("Rss:                  24 kB\n"),
            "stack Rss from the host"
        );
        assert!(s.contains("VmFlags: rd wr mr mw me gd ac sd\n"), "{s}");
        assert!(s.contains("THPeligible:           0\n"));
        assert_eq!(s.matches("VmFlags:").count(), 2);
        let r = render_smaps_rollup(&guest(), &h);
        assert!(r.starts_with("555555554000-7ffffffff000 ---p 00000000 00:00 0"));
        assert!(r.contains("[rollup]\n"));
        assert!(
            r.contains("Rss:                  32 kB\n"),
            "8 + 24, not Armor's 12000"
        );
    }

    #[test]
    fn counters_prorate_partial_overlaps() {
        let h = vec![HostEntry {
            start: 0x1000,
            end: 0x5000,
            kb: [("Rss".to_string(), 16)].into_iter().collect(),
        }];
        assert_eq!(counters(&h, 0x1000, 0x3000)["Rss"], 8);
        assert_eq!(counters(&h, 0x6000, 0x7000)["Rss"], 0);
    }

    #[test]
    fn status_rewrite() {
        let host = "Name:\tarmor-linux\nUmask:\t0022\nState:\tR (running)\nTracerPid:\t4242\nSeccomp:\t0\nSeccomp_filters:\t0\nVmPeak:\t 9000000 kB\nVmSize:\t 8999999 kB\nVmRSS:\t   12345 kB\n";
        let s = rewrite_status(host, "wineserver64-long-name", 8200, (2, 3));
        assert!(
            s.starts_with("Name:\twineserver64-lo\n"),
            "comm is 15 bytes"
        );
        // A guest tracer is a host tracer (ptrace runs on the host).
        assert!(s.contains("TracerPid:\t4242\n"));
        assert!(s.contains("Seccomp:\t2\nSeccomp_filters:\t3\n"));
        assert!(s.contains("VmSize:\t    8200 kB\n"));
        assert!(s.contains("VmPeak:\t    8200 kB\n"));
        assert!(s.contains("Umask:\t0022\n") && s.contains("VmRSS:\t   12345 kB\n"));
        assert_eq!(guest_vm_kb(&guest()), 8 + 8192);
    }
}
