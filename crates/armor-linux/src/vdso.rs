//! The guest vDSO images (`AT_SYSINFO_EHDR`, `docs/linux-elf.md` §3.1): one
//! page each, an `ET_DYN` with `PT_LOAD` + `PT_DYNAMIC`, a SysV `DT_HASH`,
//! `.dynsym`/`.dynstr`, and symbol versions (`DT_VERSYM`, `DT_VERDEF`:
//! `linux-vdso.so.1` / `linux-gate.so.1` base, `LINUX_2.5`, `LINUX_2.6`),
//! which is what glibc's `setup_vdso`/`dl_vdso_vsym` and musl's `vdsosym`
//! look up.
//!
//! Every function is a real syscall stub: the guest gets the vDSO ABI glibc
//! expects and Armor's syscall path answers.
//! - x86-64: `__vdso_clock_gettime` & co. are `mov eax, NR; syscall; ret`.
//! - i386: `__kernel_vsyscall` (`AT_SYSINFO`; glibc routes every syscall
//!   through it) is `int $0x80; ret`; the `__vdso_*` functions are cdecl, so
//!   they load their stack arguments into `ebx`/`ecx` (keeping `ebx`).

use crate::abi::i386::nr as n32;
use crate::abi::x86_64::nr as n64;

pub const SIZE: usize = 4096;
pub const VERSION: &str = "LINUX_2.6";

/// One exported function: name, version index (2 = first after base), code.
struct Func {
    name: &'static str,
    version: u16,
    code: Vec<u8>,
}

fn stub64(nr: u64) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend_from_slice(&(nr as u32).to_le_bytes());
    c.extend_from_slice(&[0x0f, 0x05, 0xc3]);
    c
}

/// cdecl `f(a, b)`: `push %ebx; mov 8(%esp),%ebx; [mov 12(%esp),%ecx;]
/// mov $nr,%eax; int $0x80; pop %ebx; ret`.
fn stub32(nr: u64, args: usize) -> Vec<u8> {
    let mut c = vec![0x53, 0x8b, 0x5c, 0x24, 0x08];
    if args > 1 {
        c.extend_from_slice(&[0x8b, 0x4c, 0x24, 0x0c]);
    }
    c.push(0xb8);
    c.extend_from_slice(&(nr as u32).to_le_bytes());
    c.extend_from_slice(&[0xcd, 0x80, 0x5b, 0xc3]);
    c
}

/// x86-64 exports: `(name, syscall)`.
pub const FUNCS: &[(&str, u64)] = &[
    ("__vdso_clock_gettime", n64::CLOCK_GETTIME),
    ("__vdso_gettimeofday", n64::GETTIMEOFDAY),
    ("__vdso_time", n64::TIME),
    ("__vdso_getcpu", n64::GETCPU),
    ("__vdso_clock_getres", n64::CLOCK_GETRES),
];

/// i386 exports beyond `__kernel_vsyscall`: `(name, syscall, args)`.
pub const FUNCS32: &[(&str, u64, usize)] = &[
    ("__vdso_clock_gettime", n32::CLOCK_GETTIME, 2),
    ("__vdso_clock_gettime64", n32::CLOCK_GETTIME64, 2),
    ("__vdso_gettimeofday", n32::GETTIMEOFDAY, 2),
    ("__vdso_time", n32::TIME, 1),
    ("__vdso_clock_getres", n32::CLOCK_GETRES, 2),
];

// Fixed layout inside the page (offsets = vaddrs, linked at 0).
const PHDRS: usize = 64;
const DYNSYM: usize = 0x100;
const DYNSTR: usize = 0x200;
const HASH: usize = 0x300;
const VERSYM: usize = 0x380;
const VERDEF: usize = 0x3c0;
const DYNAMIC: usize = 0x440;
const TEXT: usize = 0x600;
const STUB: usize = 32;

const DT_NULL: u64 = 0;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;
const DT_VERSYM: u64 = 0x6fff_fff0;
const DT_VERDEF: u64 = 0x6fff_fffc;
const DT_VERDEFNUM: u64 = 0x6fff_fffd;

/// SysV ELF hash (`elf_hash`, gABI).
pub fn elf_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &c in name {
        h = (h << 4).wrapping_add(u32::from(c));
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

fn put(b: &mut [u8], off: usize, v: &[u8]) {
    b[off..off + v.len()].copy_from_slice(v);
}

/// Build a vDSO page for `wide` (ELF64) or i386 (ELF32).
fn build(wide: bool, soname: &str, versions: &[&str], funcs: &[Func]) -> Vec<u8> {
    let mut b = vec![0u8; SIZE];
    let (w, phent, syment, dynent) = if wide {
        (8usize, 56usize, 24usize, 16usize)
    } else {
        (4, 32, 16, 8)
    };
    // ELF header.
    put(
        &mut b,
        0,
        &[0x7f, b'E', b'L', b'F', if wide { 2 } else { 1 }, 1, 1],
    );
    put(&mut b, 16, &3u16.to_le_bytes()); // ET_DYN
    put(&mut b, 18, &(if wide { 62u16 } else { 3 }).to_le_bytes());
    put(&mut b, 20, &1u32.to_le_bytes());
    let word = |b: &mut [u8], o: usize, v: u64| {
        if wide {
            put(b, o, &v.to_le_bytes());
        } else {
            put(b, o, &(v as u32).to_le_bytes());
        }
    };
    // e_phoff right after the header.
    let (phoff_at, eh_at) = if wide { (32, 52) } else { (28, 40) };
    word(&mut b, phoff_at, PHDRS as u64);
    put(
        &mut b,
        eh_at,
        &(if wide { 64u16 } else { 52 }).to_le_bytes(),
    );
    put(&mut b, eh_at + 2, &(phent as u16).to_le_bytes());
    put(&mut b, eh_at + 4, &2u16.to_le_bytes());
    put(
        &mut b,
        eh_at + 6,
        &(if wide { 64u16 } else { 40 }).to_le_bytes(),
    );
    let ph = |b: &mut [u8], i: usize, ty: u32, fl: u32, off: u64, sz: u64, al: u64| {
        let o = PHDRS + phent * i;
        put(b, o, &ty.to_le_bytes());
        if wide {
            put(b, o + 4, &fl.to_le_bytes());
            for (k, v) in [off, off, off, sz, sz, al].into_iter().enumerate() {
                put(b, o + 8 + 8 * k, &v.to_le_bytes());
            }
        } else {
            for (k, v) in [off, off, off, sz, sz].into_iter().enumerate() {
                put(b, o + 4 + 4 * k, &(v as u32).to_le_bytes());
            }
            put(b, o + 24, &fl.to_le_bytes());
            put(b, o + 28, &(al as u32).to_le_bytes());
        }
    };
    ph(&mut b, 0, 1, 5, 0, SIZE as u64, 4096);
    ph(
        &mut b,
        1,
        2,
        4,
        DYNAMIC as u64,
        (dynent * 10) as u64,
        w as u64,
    );

    // .dynstr
    let mut strtab = vec![0u8];
    let mut add = |s: &str| {
        let o = strtab.len() as u32;
        strtab.extend_from_slice(s.as_bytes());
        strtab.push(0);
        o
    };
    let soname_at = add(soname);
    let ver_at: Vec<u32> = versions.iter().map(|v| add(v)).collect();
    let names: Vec<u32> = funcs.iter().map(|f| add(f.name)).collect();
    let strsz = strtab.len() as u64;
    put(&mut b, DYNSTR, &strtab);

    // .dynsym (null + one STT_FUNC per stub) and the stubs.
    for (i, (f, &name)) in funcs.iter().zip(&names).enumerate() {
        let o = DYNSYM + syment * (i + 1);
        let addr = (TEXT + STUB * i) as u64;
        put(&mut b, o, &name.to_le_bytes());
        if wide {
            b[o + 4] = 0x12; // STB_GLOBAL | STT_FUNC
            put(&mut b, o + 6, &1u16.to_le_bytes()); // a defined section
            put(&mut b, o + 8, &addr.to_le_bytes());
            put(&mut b, o + 16, &(f.code.len() as u64).to_le_bytes());
        } else {
            put(&mut b, o + 4, &(addr as u32).to_le_bytes());
            put(&mut b, o + 8, &(f.code.len() as u32).to_le_bytes());
            b[o + 12] = 0x12;
            put(&mut b, o + 14, &1u16.to_le_bytes());
        }
        put(&mut b, addr as usize, &f.code);
    }
    let nsym = funcs.len() + 1;

    // DT_HASH: nbucket = nsym.
    let nbucket = nsym as u32;
    put(&mut b, HASH, &nbucket.to_le_bytes());
    put(&mut b, HASH + 4, &(nsym as u32).to_le_bytes());
    let mut bucket = vec![0u32; nsym];
    let mut chain = vec![0u32; nsym];
    for (i, f) in funcs.iter().enumerate() {
        let sym = (i + 1) as u32;
        let h = (elf_hash(f.name.as_bytes()) % nbucket) as usize;
        chain[sym as usize] = bucket[h];
        bucket[h] = sym;
    }
    for (i, v) in bucket.iter().chain(chain.iter()).enumerate() {
        put(&mut b, HASH + 8 + 4 * i, &v.to_le_bytes());
    }

    // DT_VERSYM: 0 for the null symbol, each function's version index.
    for (i, f) in funcs.iter().enumerate() {
        put(&mut b, VERSYM + 2 * (i + 1), &f.version.to_le_bytes());
    }
    // DT_VERDEF: [1] base (soname, VER_FLG_BASE), [2..] the versions.
    let all: Vec<(&str, u32)> = std::iter::once((soname, soname_at))
        .chain(versions.iter().copied().zip(ver_at.iter().copied()))
        .collect();
    for (i, &(name, at)) in all.iter().enumerate() {
        let o = VERDEF + 28 * i;
        put(&mut b, o, &1u16.to_le_bytes()); // vd_version
        put(&mut b, o + 2, &u16::from(i == 0).to_le_bytes()); // VER_FLG_BASE
        put(&mut b, o + 4, &((i + 1) as u16).to_le_bytes()); // vd_ndx
        put(&mut b, o + 6, &1u16.to_le_bytes()); // vd_cnt
        put(&mut b, o + 8, &elf_hash(name.as_bytes()).to_le_bytes());
        put(&mut b, o + 12, &20u32.to_le_bytes()); // vd_aux
        let next = if i + 1 < all.len() { 28u32 } else { 0 };
        put(&mut b, o + 16, &next.to_le_bytes());
        put(&mut b, o + 20, &at.to_le_bytes()); // vda_name
    }

    let dyns: [(u64, u64); 10] = [
        (DT_HASH, HASH as u64),
        (DT_STRTAB, DYNSTR as u64),
        (DT_SYMTAB, DYNSYM as u64),
        (DT_STRSZ, strsz),
        (DT_SYMENT, syment as u64),
        (DT_SONAME, u64::from(soname_at)),
        (DT_VERSYM, VERSYM as u64),
        (DT_VERDEF, VERDEF as u64),
        (DT_VERDEFNUM, all.len() as u64),
        (DT_NULL, 0),
    ];
    for (i, (t, v)) in dyns.iter().enumerate() {
        word(&mut b, DYNAMIC + dynent * i, *t);
        word(&mut b, DYNAMIC + dynent * i + w, *v);
    }
    b
}

/// The x86-64 vDSO page.
pub fn image() -> Vec<u8> {
    let funcs: Vec<Func> = FUNCS
        .iter()
        .map(|&(name, nr)| Func {
            name,
            version: 2,
            code: stub64(nr),
        })
        .collect();
    build(true, "linux-vdso.so.1", &[VERSION], &funcs)
}

/// Offset of x86-64 vDSO exports inside [`image`].
pub const X64_CLOCK_GETTIME: u64 = TEXT as u64;
pub const X64_GETTIMEOFDAY: u64 = (TEXT + STUB) as u64;
pub const X64_TIME: u64 = (TEXT + STUB * 2) as u64;

/// Offset of `__kernel_vsyscall` in [`image32`] (`AT_SYSINFO` = base + it).
pub const KERNEL_VSYSCALL: u64 = TEXT as u64;
/// Offset of i386 `__vdso_clock_gettime` and `__vdso_clock_gettime64` in [`image32`].
pub const I386_CLOCK_GETTIME: u64 = (TEXT + STUB) as u64;
pub const I386_CLOCK_GETTIME64: u64 = (TEXT + STUB * 2) as u64;

/// Offset of `__kernel_rt_sigreturn` in [`image32`]: where an i386 signal
/// handler without `SA_RESTORER` returns (Linux `ia32_setup_rt_frame`;
/// glibc sets no restorer when a vDSO is present). The frame's own
/// `retcode` is on the stack, which is not executable.
pub const KERNEL_RT_SIGRETURN: u64 = (TEXT + STUB * (2 + FUNCS32.len())) as u64;

/// The i386 vDSO page.
pub fn image32() -> Vec<u8> {
    let mut funcs = vec![Func {
        name: "__kernel_vsyscall",
        version: 2, // LINUX_2.5
        code: vec![0xcd, 0x80, 0xc3],
    }];
    funcs.extend(FUNCS32.iter().map(|&(name, nr, args)| Func {
        name,
        version: 3, // LINUX_2.6
        code: stub32(nr, args),
    }));
    // Linux `arch/x86/entry/vdso/vdso32/sigreturn.S`.
    funcs.push(Func {
        name: "__kernel_sigreturn",
        version: 2,
        // pop %eax; mov $__NR_sigreturn, %eax; int $0x80
        code: vec![0x58, 0xb8, n32::SIGRETURN as u8, 0, 0, 0, 0xcd, 0x80],
    });
    funcs.push(Func {
        name: "__kernel_rt_sigreturn",
        version: 2,
        // mov $__NR_rt_sigreturn, %eax; int $0x80
        code: vec![0xb8, n32::RT_SIGRETURN as u8, 0, 0, 0, 0xcd, 0x80],
    });
    build(false, "linux-gate.so.1", &["LINUX_2.5", VERSION], &funcs)
}

/// Look `name` up the way a dynamic linker does (`DT_HASH` chain, then the
/// version index), returning `(value, version name)`. Reads only the
/// image; handles both classes (tests).
pub fn lookup(img: &[u8], name: &str) -> Option<(u64, String)> {
    let wide = img[4] == 2;
    let u16_at = |o: usize| u16::from_le_bytes([img[o], img[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes(img[o..o + 4].try_into().unwrap_or([0; 4]));
    let word = |o: usize| {
        if wide {
            u64::from_le_bytes(img[o..o + 8].try_into().unwrap_or([0; 8]))
        } else {
            u64::from(u32_at(o))
        }
    };
    let (phoff, phent, phnum) = if wide {
        (word(32) as usize, 56, usize::from(u16_at(56)))
    } else {
        (word(28) as usize, 32, usize::from(u16_at(44)))
    };
    let dynamic = (0..phnum)
        .map(|i| phoff + phent * i)
        .find(|&o| u32_at(o) == 2)
        .map(|o| word(o + if wide { 16 } else { 8 }) as usize)?;
    let (w, syment) = if wide { (8, 24) } else { (4, 16) };
    let mut tags = std::collections::BTreeMap::new();
    let mut o = dynamic;
    loop {
        let (t, v) = (word(o), word(o + w));
        if t == DT_NULL {
            break;
        }
        tags.insert(t, v as usize);
        o += 2 * w;
    }
    let (hash, symtab, strtab) = (tags[&DT_HASH], tags[&DT_SYMTAB], tags[&DT_STRTAB]);
    let cstr = |o: usize| {
        let s = &img[strtab + o..];
        String::from_utf8_lossy(&s[..s.iter().position(|&c| c == 0).unwrap_or(0)]).into_owned()
    };
    let nbucket = u32_at(hash) as usize;
    let mut i = u32_at(hash + 8 + 4 * (elf_hash(name.as_bytes()) as usize % nbucket)) as usize;
    while i != 0 {
        let s = symtab + syment * i;
        let (shndx, value) = if wide {
            (u16_at(s + 6), word(s + 8))
        } else {
            (u16_at(s + 14), word(s + 4))
        };
        if cstr(u32_at(s) as usize) == name && shndx != 0 {
            let ver = u16_at(tags[&DT_VERSYM] + 2 * i) & 0x7fff;
            let mut d = tags[&DT_VERDEF];
            loop {
                if u16_at(d + 4) == ver {
                    let aux = d + u32_at(d + 12) as usize;
                    return Some((value, cstr(u32_at(aux) as usize)));
                }
                let next = u32_at(d + 16) as usize;
                if next == 0 {
                    return None;
                }
                d += next;
            }
        }
        i = u32_at(hash + 8 + 4 * nbucket + 4 * i) as usize;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_matches_glibc_constants() {
        // glibc: `_dl_vdso_vsym` hashes LINUX_2.6 to 0x3ae75f6; LINUX_2.5 is 0x3ae75f5.
        assert_eq!(elf_hash(b"LINUX_2.6"), 0x3ae_75f6);
        assert_eq!(elf_hash(b"LINUX_2.5"), 0x3ae_75f5);
        assert_eq!(elf_hash(b""), 0);
    }

    #[test]
    fn image_is_a_loadable_x86_64_dso() {
        let img = image();
        assert_eq!(img.len(), SIZE);
        let e = crate::elf::parse(&img).expect("our ELF parser accepts it");
        assert!(e.is_pie());
        assert_eq!(e.machine, crate::elf::EM_X86_64);
        assert!(e.dynamic);
        assert_eq!(e.loads.len(), 1);
        assert_eq!(e.loads[0].flags, crate::elf::PF_R | crate::elf::PF_X);
        assert_eq!(e.span(), (0, 4096));
        const {
            assert!(DYNSYM + 24 * 7 <= DYNSTR);
            assert!(VERDEF + 3 * 28 <= DYNAMIC);
            assert!(DYNAMIC + 16 * 10 <= TEXT);
            assert!(TEXT + STUB * 8 <= SIZE);
            assert!(DYNSYM + 16 * 9 <= DYNSTR);
        }
    }

    #[test]
    fn every_function_resolves_with_linux_2_6_and_is_a_syscall_stub() {
        let img = image();
        for (i, &(name, nr)) in FUNCS.iter().enumerate() {
            let (addr, ver) = lookup(&img, name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(ver, VERSION);
            assert_eq!(addr as usize, TEXT + STUB * i);
            let a = addr as usize;
            assert_eq!(img[a], 0xb8);
            assert_eq!(
                u32::from_le_bytes(img[a + 1..a + 5].try_into().unwrap()),
                nr as u32
            );
            assert_eq!(&img[a + 5..a + 8], &[0x0f, 0x05, 0xc3]);
        }
        assert!(lookup(&img, "__vdso_nope").is_none());
        assert!(lookup(&img, "clock_gettime").is_none());
    }

    #[test]
    fn i386_image_has_kernel_vsyscall_and_cdecl_stubs() {
        let img = image32();
        let e = crate::elf::parse(&img).expect("an ELF32 i386 DSO");
        assert_eq!(e.class, crate::elf::Class::Elf32);
        assert_eq!(e.machine, crate::elf::EM_386);
        assert!(e.dynamic);
        let (vs, ver) = lookup(&img, "__kernel_vsyscall").unwrap();
        assert_eq!((vs, ver.as_str()), (KERNEL_VSYSCALL, "LINUX_2.5"));
        assert_eq!(&img[vs as usize..vs as usize + 3], &[0xcd, 0x80, 0xc3]);
        let (cg, ver) = lookup(&img, "__vdso_clock_gettime").unwrap();
        assert_eq!(ver, VERSION);
        let c = cg as usize;
        // push %ebx; mov 8(%esp),%ebx; mov 12(%esp),%ecx; mov $265,%eax; int $0x80; pop %ebx; ret
        assert_eq!(
            &img[c..c + 18],
            &[
                0x53, 0x8b, 0x5c, 0x24, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0xb8, 0x09, 0x01, 0, 0, 0xcd,
                0x80, 0x5b, 0xc3
            ]
        );
        let (t, _) = lookup(&img, "__vdso_time").unwrap();
        assert_eq!(img[t as usize + 5], 0xb8, "one argument: no ecx load");
        assert!(lookup(&img, "__vdso_clock_gettime64").is_some());
        let (rt, ver) = lookup(&img, "__kernel_rt_sigreturn").unwrap();
        assert_eq!((rt, ver.as_str()), (KERNEL_RT_SIGRETURN, "LINUX_2.5"));
        assert_eq!(
            &img[rt as usize..rt as usize + 7],
            &[0xb8, 173, 0, 0, 0, 0xcd, 0x80]
        );
        let (sr, _) = lookup(&img, "__kernel_sigreturn").unwrap();
        assert_eq!(
            &img[sr as usize..sr as usize + 8],
            &[0x58, 0xb8, 119, 0, 0, 0, 0xcd, 0x80]
        );
    }
}
