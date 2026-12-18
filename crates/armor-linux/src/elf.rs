//! ELF32/ELF64 program-header parsing, load planning and the initial guest
//! stack (`docs/linux-elf.md` §3). Pure: works on byte slices, never maps.
//!
//! Field offsets follow the System V gABI (`include/uapi/linux/elf.h`). The
//! stack layout follows Linux `fs/binfmt_elf.c` `create_elf_tables`.

use crate::layout::{PAGE, page_down, page_up};

pub const EM_386: u16 = 3;
pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;

pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_INTERP: u32 = 3;
pub const PT_PHDR: u32 = 6;
pub const PT_TLS: u32 = 7;
pub const PT_GNU_STACK: u32 = 0x6474_e551;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

/// Auxiliary vector tags (`include/uapi/linux/auxvec.h`, same on every arch).
pub mod at {
    pub const NULL: u64 = 0;
    pub const PHDR: u64 = 3;
    pub const PHENT: u64 = 4;
    pub const PHNUM: u64 = 5;
    pub const PAGESZ: u64 = 6;
    pub const BASE: u64 = 7;
    pub const FLAGS: u64 = 8;
    pub const ENTRY: u64 = 9;
    pub const UID: u64 = 11;
    pub const EUID: u64 = 12;
    pub const GID: u64 = 13;
    pub const EGID: u64 = 14;
    pub const PLATFORM: u64 = 15;
    pub const HWCAP: u64 = 16;
    pub const CLKTCK: u64 = 17;
    pub const SECURE: u64 = 23;
    pub const RANDOM: u64 = 25;
    pub const HWCAP2: u64 = 26;
    pub const EXECFN: u64 = 31;
    pub const SYSINFO: u64 = 32;
    pub const SYSINFO_EHDR: u64 = 33;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Elf32,
    Elf64,
}

impl Class {
    /// Bytes per pointer / auxv word in the guest.
    pub fn word(self) -> u64 {
        match self {
            Class::Elf32 => 4,
            Class::Elf64 => 8,
        }
    }

    /// `sizeof(ElfN_Phdr)`.
    pub fn phent(self) -> u16 {
        match self {
            Class::Elf32 => 32,
            Class::Elf64 => 56,
        }
    }

    /// `AT_PLATFORM` string.
    pub fn platform(self) -> &'static [u8] {
        match self {
            Class::Elf32 => b"i686",
            Class::Elf64 => b"x86_64",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfError {
    TooShort,
    BadMagic,
    BadClass(u8),
    /// Not little-endian.
    BadData(u8),
    BadVersion,
    BadType(u16),
    /// A machine other than x86-64 (ELF64) or i386 (ELF32).
    BadMachine(u16),
    BadPhent(u16),
    /// `PN_XNUM` or more program headers than fit the file.
    BadPhnum,
    SegmentOutOfFile,
    /// `p_filesz > p_memsz` or an address that overflows.
    BadSegment,
    /// `p_vaddr` and `p_offset` differ modulo the page size.
    Misaligned {
        vaddr: u64,
        offset: u64,
    },
    /// `PT_LOAD`s not in ascending `p_vaddr` order (gABI requires it).
    Unsorted,
    NoLoad,
    BadInterp,
}

/// One `PT_LOAD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub vaddr: u64,
    pub offset: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
    /// `PF_*` bits.
    pub flags: u32,
}

/// `PT_TLS` (the initial TLS image; the guest's libc sets it up).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tls {
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

/// What the loader needs from an ELF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Elf {
    pub class: Class,
    pub machine: u16,
    pub kind: u16,
    pub entry: u64,
    pub phoff: u64,
    pub phnum: u16,
    pub loads: Vec<Segment>,
    /// `PT_INTERP` path without its NUL (`/lib64/ld-linux-x86-64.so.2`).
    pub interp: Option<String>,
    /// `PT_PHDR` `p_vaddr` (unbiased).
    pub phdr: Option<u64>,
    /// `PT_GNU_STACK` flags; `None` when absent (x86 then implies an
    /// executable stack, which only matters for guest `PROT_EXEC` bookkeeping).
    pub gnu_stack: Option<u32>,
    pub tls: Option<Tls>,
    pub dynamic: bool,
}

fn u16_at(b: &[u8], o: usize) -> Result<u16, ElfError> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or(ElfError::TooShort)
}

fn u32_at(b: &[u8], o: usize) -> Result<u32, ElfError> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(ElfError::TooShort)
}

fn u64_at(b: &[u8], o: usize) -> Result<u64, ElfError> {
    let mut a = [0u8; 8];
    a.copy_from_slice(b.get(o..o + 8).ok_or(ElfError::TooShort)?);
    Ok(u64::from_le_bytes(a))
}

/// Class and machine of a file that starts with an ELF header, if it does.
pub fn identify(head: &[u8]) -> Option<(Class, u16)> {
    if head.len() < 20 || head[..4] != *b"\x7fELF" || head[5] != 1 {
        return None;
    }
    let class = match head[4] {
        1 => Class::Elf32,
        2 => Class::Elf64,
        _ => return None,
    };
    Some((class, u16::from_le_bytes([head[18], head[19]])))
}

/// Parse an x86-64 ELF64 or i386 ELF32 executable or shared object.
pub fn parse(b: &[u8]) -> Result<Elf, ElfError> {
    if b.len() < 52 {
        return Err(ElfError::TooShort);
    }
    if b[..4] != *b"\x7fELF" {
        return Err(ElfError::BadMagic);
    }
    let class = match b[4] {
        1 => Class::Elf32,
        2 => Class::Elf64,
        c => return Err(ElfError::BadClass(c)),
    };
    if b[5] != 1 {
        return Err(ElfError::BadData(b[5]));
    }
    if b[6] != 1 || u32_at(b, 20)? != 1 {
        return Err(ElfError::BadVersion);
    }
    let kind = u16_at(b, 16)?;
    if kind != ET_EXEC && kind != ET_DYN {
        return Err(ElfError::BadType(kind));
    }
    let machine = u16_at(b, 18)?;
    match (class, machine) {
        (Class::Elf64, EM_X86_64) | (Class::Elf32, EM_386) => {}
        _ => return Err(ElfError::BadMachine(machine)),
    }
    let (entry, phoff, phentsize, phnum) = match class {
        Class::Elf64 => {
            if b.len() < 64 {
                return Err(ElfError::TooShort);
            }
            (
                u64_at(b, 24)?,
                u64_at(b, 32)?,
                u16_at(b, 54)?,
                u16_at(b, 56)?,
            )
        }
        Class::Elf32 => (
            u64::from(u32_at(b, 24)?),
            u64::from(u32_at(b, 28)?),
            u16_at(b, 42)?,
            u16_at(b, 44)?,
        ),
    };
    if phentsize != class.phent() {
        return Err(ElfError::BadPhent(phentsize));
    }
    if phnum == 0xffff {
        return Err(ElfError::BadPhnum);
    }
    let ph_end = phoff
        .checked_add(u64::from(phnum) * u64::from(phentsize))
        .ok_or(ElfError::BadPhnum)?;
    if ph_end > b.len() as u64 {
        return Err(ElfError::BadPhnum);
    }
    let mut elf = Elf {
        class,
        machine,
        kind,
        entry,
        phoff,
        phnum,
        loads: Vec::new(),
        interp: None,
        phdr: None,
        gnu_stack: None,
        tls: None,
        dynamic: false,
    };
    for i in 0..usize::from(phnum) {
        let o = phoff as usize + i * usize::from(phentsize);
        // (type, flags, offset, vaddr, filesz, memsz, align)
        let p = match class {
            Class::Elf64 => (
                u32_at(b, o)?,
                u32_at(b, o + 4)?,
                u64_at(b, o + 8)?,
                u64_at(b, o + 16)?,
                u64_at(b, o + 32)?,
                u64_at(b, o + 40)?,
                u64_at(b, o + 48)?,
            ),
            Class::Elf32 => (
                u32_at(b, o)?,
                u32_at(b, o + 24)?,
                u64::from(u32_at(b, o + 4)?),
                u64::from(u32_at(b, o + 8)?),
                u64::from(u32_at(b, o + 16)?),
                u64::from(u32_at(b, o + 20)?),
                u64::from(u32_at(b, o + 28)?),
            ),
        };
        let (ty, flags, offset, vaddr, filesz, memsz, align) = p;
        match ty {
            PT_LOAD => {
                if filesz > memsz || vaddr.checked_add(memsz).is_none() {
                    return Err(ElfError::BadSegment);
                }
                if offset
                    .checked_add(filesz)
                    .is_none_or(|e| e > b.len() as u64)
                {
                    return Err(ElfError::SegmentOutOfFile);
                }
                if vaddr % PAGE != offset % PAGE {
                    return Err(ElfError::Misaligned { vaddr, offset });
                }
                if elf.loads.last().is_some_and(|l: &Segment| l.vaddr > vaddr) {
                    return Err(ElfError::Unsorted);
                }
                elf.loads.push(Segment {
                    vaddr,
                    offset,
                    filesz,
                    memsz,
                    align,
                    flags,
                });
            }
            PT_INTERP => {
                let s = b
                    .get(offset as usize..offset.saturating_add(filesz) as usize)
                    .ok_or(ElfError::BadInterp)?;
                let s = s.strip_suffix(&[0]).ok_or(ElfError::BadInterp)?;
                if s.is_empty() || s.contains(&0) {
                    return Err(ElfError::BadInterp);
                }
                elf.interp = Some(String::from_utf8(s.to_vec()).map_err(|_| ElfError::BadInterp)?);
            }
            PT_PHDR => elf.phdr = Some(vaddr),
            PT_GNU_STACK => elf.gnu_stack = Some(flags),
            PT_TLS => {
                elf.tls = Some(Tls {
                    vaddr,
                    filesz,
                    memsz,
                    align,
                })
            }
            PT_DYNAMIC => elf.dynamic = true,
            _ => {}
        }
    }
    if elf.loads.is_empty() {
        return Err(ElfError::NoLoad);
    }
    Ok(elf)
}

/// One page-aligned mapping of a `PT_LOAD`. Memory `[addr, end)` holds
/// file bytes `[file_off, file_off + file_len)` at `[addr, addr + file_len)`
/// and zeros after (the `.bss` tail of the last file page included).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapStep {
    pub addr: u64,
    pub end: u64,
    pub file_off: u64,
    pub file_len: u64,
    /// `PF_*` bits.
    pub prot: u32,
}

impl Elf {
    /// Page-aligned `[lo, hi)` the `PT_LOAD`s cover, unbiased.
    pub fn span(&self) -> (u64, u64) {
        let lo = page_down(self.loads[0].vaddr);
        let hi = self
            .loads
            .iter()
            .map(|s| page_up(s.vaddr + s.memsz))
            .max()
            .unwrap_or(lo);
        (lo, hi)
    }

    pub fn is_pie(&self) -> bool {
        self.kind == ET_DYN
    }

    /// Bias added to every `p_vaddr` when the image's lowest page lands at
    /// `base` (`ET_DYN`); `ET_EXEC` images load where they say.
    pub fn bias_for(&self, base: u64) -> u64 {
        if self.is_pie() {
            page_down(base).wrapping_sub(self.span().0)
        } else {
            0
        }
    }

    /// Guest address of the program headers (`AT_PHDR`): `PT_PHDR`, else the
    /// `PT_LOAD` whose file bytes hold `e_phoff` (as `binfmt_elf` does).
    pub fn phdr_addr(&self, bias: u64) -> u64 {
        if let Some(p) = self.phdr {
            return p.wrapping_add(bias);
        }
        self.loads
            .iter()
            .find(|s| self.phoff >= s.offset && self.phoff < s.offset + s.filesz)
            .map(|s| s.vaddr + (self.phoff - s.offset))
            .unwrap_or(self.span().0 + self.phoff)
            .wrapping_add(bias)
    }

    pub fn entry_addr(&self, bias: u64) -> u64 {
        self.entry.wrapping_add(bias)
    }

    /// End of the last segment's memory: the initial `brk` (page-aligned up).
    pub fn brk_start(&self, bias: u64) -> u64 {
        self.span().1.wrapping_add(bias)
    }

    /// The mappings for this image at `bias`.
    pub fn map_plan(&self, bias: u64) -> Vec<MapStep> {
        self.loads
            .iter()
            .map(|s| {
                let v = s.vaddr.wrapping_add(bias);
                let addr = page_down(v);
                let lead = v - addr;
                MapStep {
                    addr,
                    end: page_up(v + s.memsz),
                    file_off: s.offset - lead,
                    file_len: lead + s.filesz,
                    prot: s.flags & (PF_R | PF_W | PF_X),
                }
            })
            .collect()
    }
}

/// Final per-page protection of a plan: pages two segments share (no
/// `-z separate-code`) get the union of both, so neither loses access.
pub fn page_prots(plan: &[MapStep]) -> Vec<(u64, u64, u32)> {
    let mut cuts: Vec<u64> = plan.iter().flat_map(|m| [m.addr, m.end]).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut out: Vec<(u64, u64, u32)> = Vec::new();
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let prot = plan
            .iter()
            .filter(|m| m.addr < b && a < m.end)
            .fold(None, |acc: Option<u32>, m| Some(acc.unwrap_or(0) | m.prot));
        let Some(prot) = prot else { continue };
        match out.last_mut() {
            Some(l) if l.1 == a && l.2 == prot => l.1 = b,
            _ => out.push((a, b, prot)),
        }
    }
    out
}

/// Inputs to [`build_stack`].
#[derive(Clone, Debug)]
pub struct StackSpec<'a> {
    pub class: Class,
    pub argv: &'a [&'a [u8]],
    pub envp: &'a [&'a [u8]],
    /// `AT_EXECFN` (the path passed to `execve`).
    pub execfn: &'a [u8],
    /// `AT_RANDOM` bytes (glibc's stack protector and pointer guard).
    pub random: [u8; 16],
    /// Every auxv entry except `AT_RANDOM`, `AT_EXECFN`, `AT_PLATFORM` and
    /// `AT_NULL`, which [`build_stack`] adds.
    pub auxv: &'a [(u64, u64)],
}

/// The guest's initial stack: `bytes` is memory `[sp, top)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackImage {
    pub sp: u64,
    pub bytes: Vec<u8>,
}

impl StackImage {
    /// Read the guest word at `addr` (tests, `--strace`).
    pub fn word(&self, class: Class, addr: u64) -> u64 {
        let o = (addr - self.sp) as usize;
        match class {
            Class::Elf64 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(&self.bytes[o..o + 8]);
                u64::from_le_bytes(a)
            }
            Class::Elf32 => {
                let mut a = [0u8; 4];
                a.copy_from_slice(&self.bytes[o..o + 4]);
                u64::from(u32::from_le_bytes(a))
            }
        }
    }

    /// The NUL-terminated string at `addr`.
    pub fn c_str(&self, addr: u64) -> &[u8] {
        let o = (addr - self.sp) as usize;
        let s = &self.bytes[o..];
        &s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())]
    }
}

/// Build the initial stack under `top` (16-byte aligned), like Linux:
/// a NULL word at the very top, then `execfn`, the env strings, the arg
/// strings; then the platform string and `AT_RANDOM` bytes; then, 16-byte
/// aligned at `sp`: `argc`, `argv[]`, NULL, `envp[]`, NULL, auxv pairs,
/// `AT_NULL`.
pub fn build_stack(spec: &StackSpec<'_>, top: u64) -> StackImage {
    assert!(top.is_multiple_of(16), "stack top must be 16-byte aligned");
    let w = spec.class.word();
    // Strings, written downward into a scratch area; addresses are final.
    let mut strings: Vec<(u64, &[u8])> = Vec::new();
    let mut p = top - w; // end marker word (zero)
    let put = |p: &mut u64, s: &[u8]| -> u64 {
        *p -= s.len() as u64 + 1;
        *p
    };
    let execfn = put(&mut p, spec.execfn);
    strings.push((execfn, spec.execfn));
    let mut env_addrs = Vec::with_capacity(spec.envp.len());
    for e in spec.envp.iter().rev() {
        let a = put(&mut p, e);
        strings.push((a, e));
        env_addrs.push(a);
    }
    env_addrs.reverse();
    let mut arg_addrs = Vec::with_capacity(spec.argv.len());
    for a in spec.argv.iter().rev() {
        let addr = put(&mut p, a);
        strings.push((addr, a));
        arg_addrs.push(addr);
    }
    arg_addrs.reverse();
    let platform = spec.class.platform();
    let plat = put(&mut p, platform);
    strings.push((plat, platform));
    p = (p - 16) & !15;
    let random = p;

    let mut auxv: Vec<(u64, u64)> = spec.auxv.to_vec();
    auxv.push((at::PLATFORM, plat));
    auxv.push((at::RANDOM, random));
    auxv.push((at::EXECFN, execfn));
    auxv.push((at::NULL, 0));
    let words = 1 + (arg_addrs.len() + 1) + (env_addrs.len() + 1) + 2 * auxv.len();
    let sp = (p - words as u64 * w) & !15;

    let mut bytes = vec![0u8; (top - sp) as usize];
    let mut poke = |addr: u64, v: u64| {
        let o = (addr - sp) as usize;
        match spec.class {
            Class::Elf64 => bytes[o..o + 8].copy_from_slice(&v.to_le_bytes()),
            Class::Elf32 => bytes[o..o + 4].copy_from_slice(&(v as u32).to_le_bytes()),
        }
    };
    let mut q = sp;
    let mut push = |v: u64| {
        poke(q, v);
        q += w;
    };
    push(arg_addrs.len() as u64);
    arg_addrs.iter().for_each(|&a| push(a));
    push(0);
    env_addrs.iter().for_each(|&a| push(a));
    push(0);
    for &(k, v) in &auxv {
        push(k);
        push(v);
    }
    for (a, s) in strings {
        let o = (a - sp) as usize;
        bytes[o..o + s.len()].copy_from_slice(s);
        bytes[o + s.len()] = 0;
    }
    let o = (random - sp) as usize;
    bytes[o..o + 16].copy_from_slice(&spec.random);
    StackImage { sp, bytes }
}

/// Identity of the guest process for its auxv.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ids {
    pub uid: u32,
    pub euid: u32,
    pub gid: u32,
    pub egid: u32,
}

/// The loader-dependent auxv entries for `main` at `bias`, with the
/// interpreter (if any) at `interp_base`.
pub fn auxv(
    main: &Elf,
    bias: u64,
    interp_base: Option<u64>,
    ids: Ids,
    hwcap: u64,
) -> Vec<(u64, u64)> {
    vec![
        (at::PHDR, main.phdr_addr(bias)),
        (at::PHENT, u64::from(main.class.phent())),
        (at::PHNUM, u64::from(main.phnum)),
        (at::PAGESZ, PAGE),
        (at::BASE, interp_base.unwrap_or(0)),
        (at::FLAGS, 0),
        (at::ENTRY, main.entry_addr(bias)),
        (at::UID, u64::from(ids.uid)),
        (at::EUID, u64::from(ids.euid)),
        (at::GID, u64::from(ids.gid)),
        (at::EGID, u64::from(ids.egid)),
        (at::HWCAP, hwcap),
        (at::CLKTCK, 100),
        (at::SECURE, 0),
        (at::HWCAP2, 0),
    ]
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A minimal ELF image builder for tests: header + phdrs + payload.
    pub(crate) fn build(
        class: Class,
        kind: u16,
        machine: u16,
        entry: u64,
        phdrs: &[(u32, u32, u64, u64, u64, u64, u64)],
        size: usize,
    ) -> Vec<u8> {
        let mut b = vec![0u8; size];
        b[..4].copy_from_slice(b"\x7fELF");
        b[4] = if class == Class::Elf64 { 2 } else { 1 };
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&kind.to_le_bytes());
        b[18..20].copy_from_slice(&machine.to_le_bytes());
        b[20..24].copy_from_slice(&1u32.to_le_bytes());
        let phent = class.phent();
        let n = phdrs.len() as u16;
        match class {
            Class::Elf64 => {
                b[24..32].copy_from_slice(&entry.to_le_bytes());
                b[32..40].copy_from_slice(&64u64.to_le_bytes());
                b[52..54].copy_from_slice(&64u16.to_le_bytes());
                b[54..56].copy_from_slice(&phent.to_le_bytes());
                b[56..58].copy_from_slice(&n.to_le_bytes());
            }
            Class::Elf32 => {
                b[24..28].copy_from_slice(&(entry as u32).to_le_bytes());
                b[28..32].copy_from_slice(&52u32.to_le_bytes());
                b[40..42].copy_from_slice(&52u16.to_le_bytes());
                b[42..44].copy_from_slice(&phent.to_le_bytes());
                b[44..46].copy_from_slice(&n.to_le_bytes());
            }
        }
        let phoff = if class == Class::Elf64 { 64 } else { 52 };
        for (i, &(ty, fl, off, va, fs, ms, al)) in phdrs.iter().enumerate() {
            let o = phoff + i * usize::from(phent);
            match class {
                Class::Elf64 => {
                    b[o..o + 4].copy_from_slice(&ty.to_le_bytes());
                    b[o + 4..o + 8].copy_from_slice(&fl.to_le_bytes());
                    b[o + 8..o + 16].copy_from_slice(&off.to_le_bytes());
                    b[o + 16..o + 24].copy_from_slice(&va.to_le_bytes());
                    b[o + 24..o + 32].copy_from_slice(&va.to_le_bytes());
                    b[o + 32..o + 40].copy_from_slice(&fs.to_le_bytes());
                    b[o + 40..o + 48].copy_from_slice(&ms.to_le_bytes());
                    b[o + 48..o + 56].copy_from_slice(&al.to_le_bytes());
                }
                Class::Elf32 => {
                    b[o..o + 4].copy_from_slice(&ty.to_le_bytes());
                    b[o + 4..o + 8].copy_from_slice(&(off as u32).to_le_bytes());
                    b[o + 8..o + 12].copy_from_slice(&(va as u32).to_le_bytes());
                    b[o + 12..o + 16].copy_from_slice(&(va as u32).to_le_bytes());
                    b[o + 16..o + 20].copy_from_slice(&(fs as u32).to_le_bytes());
                    b[o + 20..o + 24].copy_from_slice(&(ms as u32).to_le_bytes());
                    b[o + 24..o + 28].copy_from_slice(&fl.to_le_bytes());
                    b[o + 28..o + 32].copy_from_slice(&(al as u32).to_le_bytes());
                }
            }
        }
        b
    }

    const INTERP: &[u8] = b"/lib64/ld-linux-x86-64.so.2\0";

    /// A PIE like gcc emits: PHDR, INTERP, R, RX, RW(+bss), GNU_STACK, TLS.
    pub(crate) fn pie64() -> Vec<u8> {
        let mut b = build(
            Class::Elf64,
            ET_DYN,
            EM_X86_64,
            0x1040,
            &[
                (PT_PHDR, PF_R, 64, 64, 7 * 56, 7 * 56, 8),
                (
                    PT_INTERP,
                    PF_R,
                    0x300,
                    0x300,
                    INTERP.len() as u64,
                    INTERP.len() as u64,
                    1,
                ),
                (PT_LOAD, PF_R, 0, 0, 0x400, 0x400, 0x1000),
                (PT_LOAD, PF_R | PF_X, 0x1000, 0x1000, 0x200, 0x200, 0x1000),
                (PT_LOAD, PF_R | PF_W, 0x2e10, 0x3e10, 0x220, 0x1230, 0x1000),
                (PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 16),
                (PT_TLS, PF_R, 0x2e10, 0x3e10, 0x10, 0x18, 8),
            ],
            0x3100,
        );
        b[0x300..0x300 + INTERP.len()].copy_from_slice(INTERP);
        b
    }

    #[test]
    fn parses_a_pie_with_interp_tls_and_bss() {
        let e = parse(&pie64()).unwrap();
        assert_eq!(e.class, Class::Elf64);
        assert!(e.is_pie());
        assert_eq!(e.interp.as_deref(), Some("/lib64/ld-linux-x86-64.so.2"));
        assert_eq!(e.loads.len(), 3);
        assert_eq!(e.phdr, Some(64));
        assert_eq!(e.gnu_stack, Some(PF_R | PF_W));
        assert_eq!(
            e.tls,
            Some(Tls {
                vaddr: 0x3e10,
                filesz: 0x10,
                memsz: 0x18,
                align: 8
            })
        );
        assert_eq!(e.span(), (0, 0x6000));
    }

    #[test]
    fn pie_bias_and_map_plan() {
        let e = parse(&pie64()).unwrap();
        let bias = e.bias_for(crate::layout::PIE_BASE_64);
        assert_eq!(bias, 0x5555_5555_4000);
        assert_eq!(e.entry_addr(bias), 0x5555_5555_5040);
        assert_eq!(e.phdr_addr(bias), 0x5555_5555_4040);
        assert_eq!(e.brk_start(bias), 0x5555_5555_a000);
        let plan = e.map_plan(bias);
        // RW segment: vaddr 0x3e10 -> page 0x3000, file 0x2000.., 0xe10 lead.
        assert_eq!(
            plan[2],
            MapStep {
                addr: bias + 0x3000,
                end: bias + 0x6000,
                file_off: 0x2000,
                file_len: 0xe10 + 0x220,
                prot: PF_R | PF_W,
            }
        );
        assert_eq!(plan[0].end, bias + 0x1000);
        assert_eq!(plan[1].prot, PF_R | PF_X);
    }

    #[test]
    fn exec_images_load_unbiased_and_find_phdrs_in_a_load() {
        let b = build(
            Class::Elf64,
            ET_EXEC,
            EM_X86_64,
            0x401000,
            &[(PT_LOAD, PF_R | PF_X, 0, 0x400000, 0x1100, 0x1100, 0x1000)],
            0x1100,
        );
        let e = parse(&b).unwrap();
        assert_eq!(e.bias_for(0x5555_0000_0000), 0);
        assert_eq!(e.phdr_addr(0), 0x400040);
        assert!(e.interp.is_none());
    }

    #[test]
    fn parses_elf32_i386() {
        let b = build(
            Class::Elf32,
            ET_DYN,
            EM_386,
            0x1080,
            &[
                (PT_LOAD, PF_R | PF_X, 0, 0, 0x1200, 0x1200, 0x1000),
                (PT_LOAD, PF_R | PF_W, 0x1ef4, 0x2ef4, 0x10c, 0x120, 0x1000),
            ],
            0x2000,
        );
        let e = parse(&b).unwrap();
        assert_eq!(e.class, Class::Elf32);
        assert_eq!(e.machine, EM_386);
        assert_eq!(e.span(), (0, 0x4000));
        let bias = e.bias_for(crate::layout::PIE_BASE_32);
        assert_eq!(e.entry_addr(bias), 0x5655_6080);
        assert_eq!(e.phdr_addr(bias), 0x5655_5034);
    }

    #[test]
    fn rejects_bad_files() {
        assert_eq!(parse(b"\x7fELF"), Err(ElfError::TooShort));
        let mut b = pie64();
        b[0] = 0;
        assert_eq!(parse(&b), Err(ElfError::BadMagic));
        let mut b = pie64();
        b[18] = EM_AARCH64 as u8;
        assert_eq!(parse(&b), Err(ElfError::BadMachine(EM_AARCH64)));
        let mut b = pie64();
        b[5] = 2;
        assert_eq!(parse(&b), Err(ElfError::BadData(2)));
        // vaddr/offset not congruent mod page.
        let b = build(
            Class::Elf64,
            ET_EXEC,
            EM_X86_64,
            0,
            &[(PT_LOAD, PF_R, 0x10, 0x400000, 0x10, 0x10, 0x1000)],
            0x100,
        );
        assert_eq!(
            parse(&b),
            Err(ElfError::Misaligned {
                vaddr: 0x400000,
                offset: 0x10
            })
        );
        let b = build(
            Class::Elf64,
            ET_EXEC,
            EM_X86_64,
            0,
            &[(PT_LOAD, PF_R, 0, 0x400000, 0x200, 0x100, 0x1000)],
            0x200,
        );
        assert_eq!(parse(&b), Err(ElfError::BadSegment));
        let b = build(
            Class::Elf64,
            ET_EXEC,
            EM_X86_64,
            0,
            &[(PT_LOAD, PF_R, 0, 0x400000, 0x2000, 0x2000, 0x1000)],
            0x200,
        );
        assert_eq!(parse(&b), Err(ElfError::SegmentOutOfFile));
        assert_eq!(identify(&pie64()), Some((Class::Elf64, EM_X86_64)));
        assert_eq!(identify(b"#!/bin/sh\n"), None);
    }

    #[test]
    fn shared_pages_get_the_union_of_protections() {
        let plan = [
            MapStep {
                addr: 0x1000,
                end: 0x3000,
                file_off: 0,
                file_len: 0x1800,
                prot: PF_R | PF_X,
            },
            MapStep {
                addr: 0x2000,
                end: 0x4000,
                file_off: 0x1000,
                file_len: 0x100,
                prot: PF_R | PF_W,
            },
        ];
        assert_eq!(
            page_prots(&plan),
            vec![
                (0x1000, 0x2000, PF_R | PF_X),
                (0x2000, 0x3000, PF_R | PF_W | PF_X),
                (0x3000, 0x4000, PF_R | PF_W),
            ]
        );
    }

    #[test]
    fn stack_layout_matches_linux() {
        let e = parse(&pie64()).unwrap();
        let bias = e.bias_for(crate::layout::PIE_BASE_64);
        let aux = auxv(
            &e,
            bias,
            Some(0x7fff_f7fc_0000),
            Ids::default(),
            0x078b_fbff,
        );
        let argv: [&[u8]; 2] = [b"/bin/hello", b"-v"];
        let envp: [&[u8]; 1] = [b"HOME=/home/user"];
        let top = 0x7fff_ffff_f000;
        let img = build_stack(
            &StackSpec {
                class: Class::Elf64,
                argv: &argv,
                envp: &envp,
                execfn: b"/bin/hello",
                random: [7; 16],
                auxv: &aux,
            },
            top,
        );
        let c = Class::Elf64;
        assert_eq!(img.sp % 16, 0);
        assert_eq!(img.sp + img.bytes.len() as u64, top);
        assert_eq!(img.word(c, img.sp), 2);
        assert_eq!(img.c_str(img.word(c, img.sp + 8)), b"/bin/hello");
        assert_eq!(img.c_str(img.word(c, img.sp + 16)), b"-v");
        assert_eq!(img.word(c, img.sp + 24), 0);
        assert_eq!(img.c_str(img.word(c, img.sp + 32)), b"HOME=/home/user");
        assert_eq!(img.word(c, img.sp + 40), 0);
        // auxv pairs until AT_NULL.
        let mut a = img.sp + 48;
        let mut seen = std::collections::BTreeMap::new();
        loop {
            let (k, v) = (img.word(c, a), img.word(c, a + 8));
            a += 16;
            if k == at::NULL {
                break;
            }
            seen.insert(k, v);
        }
        assert_eq!(seen[&at::PHDR], 0x5555_5555_4040);
        assert_eq!(seen[&at::PHENT], 56);
        assert_eq!(seen[&at::PHNUM], 7);
        assert_eq!(seen[&at::PAGESZ], 4096);
        assert_eq!(seen[&at::BASE], 0x7fff_f7fc_0000);
        assert_eq!(seen[&at::ENTRY], 0x5555_5555_5040);
        assert_eq!(seen[&at::HWCAP], 0x078b_fbff);
        for k in [at::UID, at::EUID, at::GID, at::EGID] {
            assert_eq!(seen[&k], 0);
        }
        let r = seen[&at::RANDOM];
        assert_eq!(r % 16, 0);
        assert_eq!(&img.bytes[(r - img.sp) as usize..][..16], &[7; 16]);
        assert_eq!(img.c_str(seen[&at::EXECFN]), b"/bin/hello");
        assert_eq!(img.c_str(seen[&at::PLATFORM]), b"x86_64");
        // The top word is the NULL end marker; execfn sits right below it.
        assert_eq!(img.word(c, top - 8), 0);
        assert_eq!(seen[&at::EXECFN], top - 8 - 11);
    }

    #[test]
    fn elf32_stack_uses_4_byte_words() {
        let argv: [&[u8]; 1] = [b"a"];
        let img = build_stack(
            &StackSpec {
                class: Class::Elf32,
                argv: &argv,
                envp: &[],
                execfn: b"a",
                random: [1; 16],
                auxv: &[(at::PAGESZ, 4096)],
            },
            0xffff_e000,
        );
        let c = Class::Elf32;
        assert_eq!(img.sp % 16, 0);
        assert_eq!(img.word(c, img.sp), 1);
        assert_eq!(img.c_str(img.word(c, img.sp + 4)), b"a");
        assert_eq!(img.word(c, img.sp + 8), 0); // argv NULL
        assert_eq!(img.word(c, img.sp + 12), 0); // envp NULL
        assert_eq!(img.word(c, img.sp + 16), at::PAGESZ);
        assert_eq!(img.word(c, img.sp + 20), 4096);
        assert_eq!(img.c_str(img.word(c, img.sp + 28)), b"i686"); // AT_PLATFORM value
    }
}
