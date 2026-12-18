//! Just enough PE32/PE32+ parsing for the census: sections, exports,
//! `.pdata` (PE32+), base relocations and `.NET` detection.

use std::fmt;

#[derive(Debug)]
pub struct Section {
    pub rva: u32,
    /// Raw bytes, zero-padded to the virtual size.
    pub data: Vec<u8>,
    pub exec: bool,
}

#[derive(Debug)]
pub struct Pe {
    /// `true` = PE32+ (`0x8664`, `Mode::X64`); `false` = PE32 (`0x014c`, `Mode::X86`).
    pub is64: bool,
    pub image_base: u64,
    pub entry: u32,
    pub sections: Vec<Section>,
    /// `.pdata` function ranges `[begin, end)` (RVAs). Empty for PE32.
    pub functions: Vec<(u32, u32)>,
    /// Exported code RVAs (forwarders dropped).
    pub exports: Vec<u32>,
    /// Base-relocated pointers that point into code (RVAs): vtables,
    /// function-pointer tables, `push offset fn`. Extra seeds, mostly for PE32.
    pub reloc_code: Vec<u32>,
    /// Pure `.NET` assembly (CLR header with `ILONLY`): its `.text` is IL, not x86.
    pub managed: bool,
}

#[derive(Debug)]
pub struct PeError(pub String);

impl fmt::Display for PeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(s: &str) -> Result<T, PeError> {
    Err(PeError(s.to_string()))
}

fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn u64_at(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
}

impl Pe {
    pub fn parse(b: &[u8]) -> Result<Pe, PeError> {
        let bad = || PeError("truncated PE".into());
        if b.get(0..2) != Some(b"MZ") {
            return err("no MZ header");
        }
        let pe = u32_at(b, 0x3c).ok_or_else(bad)? as usize;
        if b.get(pe..pe + 4) != Some(b"PE\0\0") {
            return err("no PE signature");
        }
        let coff = pe + 4;
        let is64 = match u16_at(b, coff).ok_or_else(bad)? {
            0x8664 => true,
            0x014c => false,
            0xaa64 | 0xa641 => return err("ARM64 / ARM64EC binary"),
            m => return Err(PeError(format!("machine {m:#x} is not x86 or x86-64"))),
        };
        let nsec = u16_at(b, coff + 2).ok_or_else(bad)? as usize;
        let opt_size = u16_at(b, coff + 16).ok_or_else(bad)? as usize;
        let opt = coff + 20;
        let magic = u16_at(b, opt).ok_or_else(bad)?;
        if magic != if is64 { 0x20b } else { 0x10b } {
            return err("optional header does not match the machine");
        }
        let entry = u32_at(b, opt + 16).ok_or_else(bad)?;
        // PE32 has BaseOfData at +24, so ImageBase is a u32 at +28;
        // PE32+ has a u64 at +24. Data directories follow at +96 / +112.
        let (image_base, ndirs_at, dirs_at) = if is64 {
            (u64_at(b, opt + 24).ok_or_else(bad)?, opt + 108, opt + 112)
        } else {
            (
                u64::from(u32_at(b, opt + 28).ok_or_else(bad)?),
                opt + 92,
                opt + 96,
            )
        };
        let ndirs = u32_at(b, ndirs_at).ok_or_else(bad)? as usize;
        let dir = |i: usize| -> (u32, u32) {
            if i >= ndirs {
                return (0, 0);
            }
            let o = dirs_at + i * 8;
            (u32_at(b, o).unwrap_or(0), u32_at(b, o + 4).unwrap_or(0))
        };
        let mut sections = Vec::new();
        for s in 0..nsec {
            let h = opt + opt_size + s * 40;
            let raw = b.get(h..h + 40).ok_or_else(bad)?;
            let vsize = u32_at(raw, 8).unwrap_or(0) as usize;
            let rva = u32_at(raw, 12).unwrap_or(0);
            let rsize = u32_at(raw, 16).unwrap_or(0) as usize;
            let rptr = u32_at(raw, 20).unwrap_or(0) as usize;
            let chars = u32_at(raw, 36).unwrap_or(0);
            // IMAGE_SCN_MEM_EXECUTE or IMAGE_SCN_CNT_CODE.
            let exec = chars & 0x2000_0020 != 0;
            let mut len = if vsize == 0 { rsize } else { vsize };
            // Huge zero-fill data sections (`.bss`) are never decoded: keep the raw bytes only.
            if !exec && len > 1 << 26 {
                len = rsize;
            }
            // A corrupt header must not make us allocate gigabytes.
            if len > 1 << 29 {
                return err("section too large");
            }
            let mut data = vec![0u8; len];
            let n = rsize.min(len).min(b.len().saturating_sub(rptr));
            if n > 0 {
                data[..n].copy_from_slice(&b[rptr..rptr + n]);
            }
            sections.push(Section { rva, data, exec });
        }
        let mut pe = Pe {
            is64,
            image_base,
            entry,
            sections,
            functions: Vec::new(),
            exports: Vec::new(),
            reloc_code: Vec::new(),
            managed: false,
        };
        pe.read_exports(dir(0));
        if is64 {
            pe.read_pdata(dir(3));
        }
        pe.read_relocs(dir(5));
        // COR20 header flags: COMIMAGE_FLAGS_ILONLY (mixed-mode C++/CLI keeps native code).
        let clr = dir(14).0;
        pe.managed = clr != 0 && pe.u32(clr + 16).is_some_and(|f| f & 1 != 0);
        Ok(pe)
    }

    /// The section holding `rva` and the offset into it.
    pub fn at(&self, rva: u32) -> Option<(usize, usize)> {
        self.sections.iter().enumerate().find_map(|(i, s)| {
            let off = rva.checked_sub(s.rva)? as usize;
            (off < s.data.len()).then_some((i, off))
        })
    }

    pub fn bytes(&self, rva: u32, len: usize) -> Option<&[u8]> {
        let (s, o) = self.at(rva)?;
        self.sections[s].data.get(o..o + len)
    }

    pub fn u32(&self, rva: u32) -> Option<u32> {
        u32_at(self.bytes(rva, 4)?, 0)
    }

    pub fn is_code(&self, rva: u32) -> bool {
        self.at(rva).is_some_and(|(s, _)| self.sections[s].exec)
    }

    fn read_exports(&mut self, (rva, size): (u32, u32)) {
        if rva == 0 {
            return;
        }
        let (Some(n), Some(table)) = (self.u32(rva + 20), self.u32(rva + 28)) else {
            return;
        };
        for k in 0..n.min(1 << 20) {
            let Some(f) = self.u32(table + 4 * k) else {
                break;
            };
            // Forwarders point into the export directory.
            let fwd = f >= rva && f < rva + size;
            if f != 0 && !fwd && self.is_code(f) {
                self.exports.push(f);
            }
        }
    }

    fn read_pdata(&mut self, (rva, size): (u32, u32)) {
        for k in 0..size / 12 {
            let e = rva + 12 * k;
            let (Some(b), Some(en)) = (self.u32(e), self.u32(e + 4)) else {
                break;
            };
            if b < en && self.is_code(b) {
                self.functions.push((b, en));
            }
        }
        self.functions.sort_unstable();
    }

    /// `HIGHLOW` (PE32) / `DIR64` (PE32+) relocations whose value lands in code.
    fn read_relocs(&mut self, (rva, size): (u32, u32)) {
        if rva == 0 {
            return;
        }
        let mut out = Vec::new();
        let mut at = 0u32;
        while at + 8 <= size {
            let (Some(page), Some(len)) = (self.u32(rva + at), self.u32(rva + at + 4)) else {
                break;
            };
            if len < 8 {
                break;
            }
            for k in 0..(len - 8) / 2 {
                let Some(raw) = self.bytes(rva + at + 8 + 2 * k, 2) else {
                    break;
                };
                let e = u16::from_le_bytes([raw[0], raw[1]]);
                let (ty, off) = (e >> 12, u32::from(e & 0xfff));
                let slot = page.wrapping_add(off);
                let value = match (ty, self.is64) {
                    (3, false) => self.u32(slot).map(u64::from),
                    (10, true) => self.bytes(slot, 8).and_then(|b| u64_at(b, 0)),
                    _ => None,
                };
                let target = value
                    .and_then(|v| v.checked_sub(self.image_base))
                    .and_then(|v| u32::try_from(v).ok());
                if let Some(t) = target.filter(|&t| self.is_code(t)) {
                    out.push(t);
                }
            }
            at += len;
        }
        out.sort_unstable();
        out.dedup();
        self.reloc_code = out;
    }

    /// MSVC / Clang 32-bit function prologues in executable sections
    /// (`push ebp; mov ebp, esp` and its hot-patch form), for PE32 files
    /// that have neither `.pdata` nor relocations.
    pub fn prologues(&self) -> Vec<u32> {
        const P: [&[u8]; 2] = [&[0x55, 0x8b, 0xec], &[0x8b, 0xff, 0x55, 0x8b, 0xec]];
        let mut out = Vec::new();
        for s in self.sections.iter().filter(|s| s.exec) {
            for (o, w) in s.data.windows(5).enumerate() {
                if w.starts_with(P[1]) || w.starts_with(P[0]) {
                    out.push(s.rva + o as u32);
                }
            }
        }
        out
    }
}
