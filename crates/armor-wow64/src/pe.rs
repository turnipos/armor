//! A small PE32+ reader for verifying the built DLL on the build host
//! (`examples/pecheck.rs`, `build.sh`): machine, Wine builtin marker,
//! sections, export names, imports.

use alloc::string::String;
use alloc::vec::Vec;

pub const IMAGE_FILE_MACHINE_ARM64: u16 = 0xaa64;
pub const IMAGE_FILE_DLL: u16 = 0x2000;
/// What Wine's builtin PE DLLs carry at file offset 0x40.
pub const WINE_BUILTIN_MARK: &[u8; 16] = b"Wine builtin DLL";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub rva: u32,
    pub vsize: u32,
    pub raw: u32,
    pub raw_size: u32,
    pub characteristics: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Import {
    pub dll: String,
    pub names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeInfo {
    pub machine: u16,
    pub characteristics: u16,
    pub wine_builtin: bool,
    pub dll_name: String,
    pub exports: Vec<String>,
    /// Exports whose address points inside the export directory (forwarders).
    pub forwarders: Vec<String>,
    pub imports: Vec<Import>,
    pub sections: Vec<Section>,
    pub entry_rva: u32,
}

fn u16_at(b: &[u8], o: usize) -> Result<u16, &'static str> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or("truncated")
}
fn u32_at(b: &[u8], o: usize) -> Result<u32, &'static str> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or("truncated")
}
fn u64_at(b: &[u8], o: usize) -> Result<u64, &'static str> {
    Ok(u32_at(b, o)? as u64 | (u32_at(b, o + 4)? as u64) << 32)
}

fn cstr(b: &[u8], o: usize) -> Result<String, &'static str> {
    let s = b.get(o..).ok_or("bad string offset")?;
    let n = s
        .iter()
        .position(|&c| c == 0)
        .ok_or("unterminated string")?;
    core::str::from_utf8(&s[..n])
        .map(String::from)
        .map_err(|_| "non-UTF-8 name")
}

fn file_off(secs: &[Section], rva: u32) -> Result<usize, &'static str> {
    for s in secs {
        let size = s.vsize.max(s.raw_size);
        if rva >= s.rva && rva < s.rva + size {
            return Ok((rva - s.rva + s.raw) as usize);
        }
    }
    Err("RVA outside every section")
}

/// Parse a PE32+ image file.
pub fn parse(b: &[u8]) -> Result<PeInfo, &'static str> {
    if b.get(..2) != Some(b"MZ") {
        return Err("no MZ header");
    }
    let wine_builtin = b.get(0x40..0x50) == Some(&WINE_BUILTIN_MARK[..]);
    let nt = u32_at(b, 0x3c)? as usize;
    if b.get(nt..nt + 4) != Some(b"PE\0\0") {
        return Err("no PE signature");
    }
    let fh = nt + 4;
    let machine = u16_at(b, fh)?;
    let nsec = u16_at(b, fh + 2)? as usize;
    let opt_size = u16_at(b, fh + 16)? as usize;
    let characteristics = u16_at(b, fh + 18)?;
    let opt = fh + 20;
    if u16_at(b, opt)? != 0x20b {
        return Err("not PE32+");
    }
    let entry_rva = u32_at(b, opt + 16)?;
    let ndirs = u32_at(b, opt + 108)? as usize;
    let dir = |i: usize| -> Result<(u32, u32), &'static str> {
        if i >= ndirs {
            return Ok((0, 0));
        }
        Ok((u32_at(b, opt + 112 + 8 * i)?, u32_at(b, opt + 116 + 8 * i)?))
    };
    let mut sections = Vec::new();
    for i in 0..nsec {
        let s = opt + opt_size + 40 * i;
        let raw_name = b.get(s..s + 8).ok_or("truncated section table")?;
        let n = raw_name.iter().position(|&c| c == 0).unwrap_or(8);
        sections.push(Section {
            name: String::from_utf8_lossy(&raw_name[..n]).into_owned(),
            vsize: u32_at(b, s + 8)?,
            rva: u32_at(b, s + 12)?,
            raw_size: u32_at(b, s + 16)?,
            raw: u32_at(b, s + 20)?,
            characteristics: u32_at(b, s + 36)?,
        });
    }

    let mut exports = Vec::new();
    let mut forwarders = Vec::new();
    let mut dll_name = String::new();
    let (erva, esize) = dir(0)?;
    if erva != 0 {
        let ed = file_off(&sections, erva)?;
        dll_name = cstr(b, file_off(&sections, u32_at(b, ed + 12)?)?)?;
        let nnames = u32_at(b, ed + 24)? as usize;
        let funcs = file_off(&sections, u32_at(b, ed + 28)?)?;
        let names = file_off(&sections, u32_at(b, ed + 32)?)?;
        let ords = file_off(&sections, u32_at(b, ed + 36)?)?;
        for i in 0..nnames {
            let name = cstr(b, file_off(&sections, u32_at(b, names + 4 * i)?)?)?;
            let ord = u16_at(b, ords + 2 * i)? as usize;
            let f = u32_at(b, funcs + 4 * ord)?;
            if f >= erva && f < erva + esize {
                forwarders.push(name.clone());
            }
            exports.push(name);
        }
    }

    let mut imports = Vec::new();
    let (irva, _) = dir(1)?;
    if irva != 0 {
        let mut d = file_off(&sections, irva)?;
        loop {
            let ilt = u32_at(b, d)?;
            let name = u32_at(b, d + 12)?;
            let iat = u32_at(b, d + 16)?;
            if name == 0 && ilt == 0 && iat == 0 {
                break;
            }
            let dll = cstr(b, file_off(&sections, name)?)?;
            let mut names = Vec::new();
            let mut t = file_off(&sections, if ilt != 0 { ilt } else { iat })?;
            loop {
                let e = u64_at(b, t)?;
                if e == 0 {
                    break;
                }
                if e >> 63 == 1 {
                    names.push(alloc::format!("#{}", e & 0xffff));
                } else {
                    names.push(cstr(b, file_off(&sections, e as u32)? + 2)?);
                }
                t += 8;
            }
            imports.push(Import { dll, names });
            d += 20;
        }
    }
    // Delay-load imports would bring a loader helper; refuse to hide them.
    if dir(13)?.0 != 0 {
        return Err("has delay-load imports");
    }

    Ok(PeInfo {
        machine,
        characteristics,
        wine_builtin,
        dll_name,
        exports,
        forwarders,
        imports,
        sections,
        entry_rva,
    })
}

/// Every problem with `info` as Wine's WoW64 CPU DLL (empty = good).
pub fn check_wow64_dll(
    info: &PeInfo,
    want_exports: &[&str],
    allowed_imports: &[&str],
) -> Vec<String> {
    let mut bad = Vec::new();
    if info.machine != IMAGE_FILE_MACHINE_ARM64 {
        bad.push(alloc::format!(
            "machine {:#x}, want {:#x} (ARM64)",
            info.machine,
            IMAGE_FILE_MACHINE_ARM64
        ));
    }
    if info.characteristics & IMAGE_FILE_DLL == 0 {
        bad.push("not a DLL".into());
    }
    if info.wine_builtin {
        bad.push("carries the Wine builtin marker at 0x40".into());
    }
    if info.entry_rva != 0 {
        bad.push(alloc::format!(
            "has an entry point (rva {:#x}); want /NOENTRY",
            info.entry_rva
        ));
    }
    for w in want_exports {
        if !info.exports.iter().any(|e| e == w) {
            bad.push(alloc::format!("missing export {w}"));
        }
    }
    for e in &info.exports {
        if !want_exports.contains(&e.as_str()) {
            bad.push(alloc::format!("unexpected export {e}"));
        }
    }
    for f in &info.forwarders {
        bad.push(alloc::format!("export {f} is a forwarder"));
    }
    for i in &info.imports {
        if !allowed_imports
            .iter()
            .any(|a| a.eq_ignore_ascii_case(&i.dll))
        {
            bad.push(alloc::format!("imports {}", i.dll));
        }
        for n in &i.names {
            if n.contains("chkstk") {
                bad.push(alloc::format!("imports {n} from {}", i.dll));
            }
        }
    }
    bad
}

/// Occurrences of `needle` anywhere in the file (symbol names that survived).
pub fn count_bytes(hay: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() {
        return 0;
    }
    hay.windows(needle.len()).filter(|w| *w == needle).count()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use alloc::vec;

    /// A minimal PE32+ DLL: one section at RVA 0x1000 holding an export
    /// directory (2 names, one forwarder) and an import of `ntdll.dll`.
    pub fn tiny_dll(machine: u16, builtin: bool) -> Vec<u8> {
        let mut f = vec![0u8; 0x400];
        f[..2].copy_from_slice(b"MZ");
        if builtin {
            f[0x40..0x50].copy_from_slice(WINE_BUILTIN_MARK);
        }
        f[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        f[0x80..0x84].copy_from_slice(b"PE\0\0");
        let fh = 0x84;
        f[fh..fh + 2].copy_from_slice(&machine.to_le_bytes());
        f[fh + 2..fh + 4].copy_from_slice(&1u16.to_le_bytes());
        f[fh + 16..fh + 18].copy_from_slice(&240u16.to_le_bytes());
        f[fh + 18..fh + 20].copy_from_slice(&(IMAGE_FILE_DLL | 0x22).to_le_bytes());
        let opt = fh + 20;
        f[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        f[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        let put = |f: &mut Vec<u8>, o: usize, v: u32| f[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put(&mut f, opt + 112, 0x1000); // export dir
        put(&mut f, opt + 116, 0x100);
        put(&mut f, opt + 120, 0x1100); // import dir
        put(&mut f, opt + 124, 40);
        let sh = opt + 240;
        f[sh..sh + 5].copy_from_slice(b".data");
        put(&mut f, sh + 8, 0x200);
        put(&mut f, sh + 12, 0x1000);
        put(&mut f, sh + 16, 0x200);
        put(&mut f, sh + 20, 0x200);
        // Section bytes at file 0x200 = RVA 0x1000.
        let s = |rva: u32| (rva - 0x1000 + 0x200) as usize;
        let ed = s(0x1000);
        put(&mut f, ed + 12, 0x1080); // name
        put(&mut f, ed + 20, 2); // functions
        put(&mut f, ed + 24, 2); // names
        put(&mut f, ed + 28, 0x1040);
        put(&mut f, ed + 32, 0x1050);
        put(&mut f, ed + 36, 0x1060);
        put(&mut f, s(0x1040), 0x2000);
        put(&mut f, s(0x1044), 0x1090); // inside the export dir: a forwarder
        put(&mut f, s(0x1050), 0x10a0);
        put(&mut f, s(0x1054), 0x10b0);
        f[s(0x1062)] = 1;
        f[s(0x1080)..s(0x1080) + 9].copy_from_slice(b"tiny.dll\0");
        f[s(0x1090)..s(0x1090) + 6].copy_from_slice(b"x.y\0\0\0");
        f[s(0x10a0)..s(0x10a0) + 4].copy_from_slice(b"Bar\0");
        f[s(0x10b0)..s(0x10b0) + 4].copy_from_slice(b"Fwd\0");
        // Import descriptor -> ILT at 0x1140 -> hint/name at 0x1160; dll name at 0x1180.
        let id = s(0x1100);
        put(&mut f, id, 0x1140);
        put(&mut f, id + 12, 0x1180);
        put(&mut f, id + 16, 0x1140);
        put(&mut f, s(0x1140), 0x1160);
        f[s(0x1162)..s(0x1162) + 12].copy_from_slice(b"NtContinue\0\0");
        f[s(0x1180)..s(0x1180) + 10].copy_from_slice(b"ntdll.dll\0");
        f
    }

    #[test]
    fn reads_a_tiny_dll() {
        let info = parse(&tiny_dll(IMAGE_FILE_MACHINE_ARM64, false)).unwrap();
        assert_eq!(info.machine, IMAGE_FILE_MACHINE_ARM64);
        assert!(!info.wine_builtin);
        assert_eq!(info.dll_name, "tiny.dll");
        assert_eq!(info.exports, ["Bar", "Fwd"]);
        assert_eq!(info.forwarders, ["Fwd"]);
        assert_eq!(
            info.imports,
            [Import {
                dll: "ntdll.dll".into(),
                names: vec!["NtContinue".into()]
            }]
        );
        let bad = check_wow64_dll(&info, &["Bar", "Fwd", "Baz"], &["ntdll.dll"]);
        assert_eq!(bad, ["missing export Baz", "export Fwd is a forwarder"]);
    }

    #[test]
    fn flags_wrong_machine_marker_and_imports() {
        let info = parse(&tiny_dll(0xa641, true)).unwrap();
        let bad = check_wow64_dll(&info, &["Bar"], &["wow64.dll"]);
        assert!(bad.iter().any(|b| b.starts_with("machine 0xa641")));
        assert!(bad.iter().any(|b| b.contains("builtin marker")));
        assert!(bad.iter().any(|b| b == "imports ntdll.dll"));
        assert!(bad.iter().any(|b| b == "unexpected export Fwd"));
        assert!(parse(b"MZ").is_err());
        assert_eq!(count_bytes(b"a__chkstkb__chkstk", b"__chkstk"), 2);
    }
}
