//! Runs real `transbench` workloads (`w_int`, `w_fp64`, ...) from the
//! win-i686 and win-x86_64 `tb.exe` builds inside the runtime: the PE image
//! is mapped at its preferred base, imports (`memcpy`, `malloc`, ...) are
//! bound to small x86 stubs, and the workload is called with `N` and a
//! sentinel return address. X86 and X64 run the same C source, so their
//! ratio isolates the cost of 32-bit translation.
//!
//! `ARMOR_TB_DIR=... TB_N=2 TB_WL=int,fp64 cargo test --release -p armor-exec
//! tb_bench -- --ignored --nocapture`

use super::*;
use armor_core::Mode;
use armor_core::policy::Policy;
use std::time::Instant;

/// Host address of i386 guest address 0 (macOS keeps the low 4 GiB).
const GUEST_BASE: u64 = 0x90_0000_0000;
/// i386 layout (guest addresses): stack top, stub page, heap.
const X86_STACK_TOP: u64 = 0x0030_0000;
const X86_STUBS: u64 = 0x0030_0000;
const X86_HEAP: u64 = 0x0100_0000;
const X86_LOW_LEN: usize = 0x0800_0000;
/// x86-64 layout (host = guest addresses): stack, stubs, heap above the image.
const X64_AREA: u64 = 0x92_0000_0000;
const X64_STACK_TOP: u64 = X64_AREA + 0x10_0000;
const X64_STUBS: u64 = X64_AREA + 0x10_0000;
const X64_HEAP: u64 = X64_AREA + 0x20_0000;
const X64_AREA_LEN: usize = 0x0800_0000;
const HOST_STACK: u64 = 0x91_0010_0000;
const HOST_STACK_LEN: usize = 0x4_0000;

struct Pe {
    base: u64,
    image: Vec<u8>,
    pe64: bool,
    syms: Vec<(String, u64)>,
    imports: Vec<(String, u64)>,
    /// (start, end, characteristics) of each section, absolute addresses.
    sections: Vec<(u64, u64, u32)>,
}

fn u16_at(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn cstr(b: &[u8], o: usize) -> String {
    let n = b[o..].iter().position(|&c| c == 0).unwrap_or(0);
    String::from_utf8_lossy(&b[o..o + n]).into_owned()
}

/// Map sections, read the COFF symbol table and the import thunks.
fn load(path: &str) -> Option<Pe> {
    let f = std::fs::read(path).ok()?;
    let pe = u32_at(&f, 0x3c) as usize;
    let nsec = u16_at(&f, pe + 6);
    let symtab = u32_at(&f, pe + 12) as usize;
    let nsyms = u32_at(&f, pe + 16) as usize;
    let opt = pe + 24;
    let pe64 = u16_at(&f, opt) == 0x20b;
    let base = if pe64 {
        u64::from_le_bytes(f[opt + 24..opt + 32].try_into().unwrap())
    } else {
        u64::from(u32_at(&f, opt + 28))
    };
    let size = u32_at(&f, opt + 56) as usize;
    let dirs = opt + if pe64 { 112 } else { 96 };
    let mut image = vec![0u8; size];
    // Headers too (as the loader maps them): `armor_pdata::i386` parses them.
    let hdr = (u32_at(&f, opt + 60) as usize).min(size).min(f.len());
    image[..hdr].copy_from_slice(&f[..hdr]);
    let sec = opt + u16_at(&f, pe + 20);
    let mut text_rva = 0;
    let mut sections = Vec::new();
    for k in 0..nsec {
        let s = sec + 40 * k;
        let rva = u32_at(&f, s + 12) as usize;
        let vsize = u64::from(u32_at(&f, s + 8));
        sections.push((
            base + rva as u64,
            base + rva as u64 + vsize,
            u32_at(&f, s + 36),
        ));
        let raw_len = u32_at(&f, s + 16) as usize;
        let raw = u32_at(&f, s + 20) as usize;
        if k == 0 {
            text_rva = rva as u64;
        }
        let n = raw_len.min(size.saturating_sub(rva)).min(f.len() - raw);
        image[rva..rva + n].copy_from_slice(&f[raw..raw + n]);
    }
    // COFF symbols: functions in section 1 (.text).
    let strtab = symtab + 18 * nsyms;
    let mut syms = Vec::new();
    let mut k = 0;
    while k < nsyms {
        let s = symtab + 18 * k;
        let name = if u32_at(&f, s) == 0 {
            cstr(&f, strtab + u32_at(&f, s + 4) as usize)
        } else {
            let raw = &f[s..s + 8];
            let n = raw.iter().position(|&c| c == 0).unwrap_or(8);
            String::from_utf8_lossy(&raw[..n]).into_owned()
        };
        if u16_at(&f, s + 12) == 1 {
            syms.push((name, base + text_rva + u64::from(u32_at(&f, s + 8))));
        }
        k += 1 + f[s + 17] as usize;
    }
    // Imports: (name, IAT slot address).
    let mut imports = Vec::new();
    let mut d = u32_at(&f, dirs + 8) as usize;
    let tsz = if pe64 { 8 } else { 4 };
    while d != 0 && u32_at(&image, d + 12) != 0 {
        let ilt = match u32_at(&image, d) as usize {
            0 => u32_at(&image, d + 16) as usize,
            x => x,
        };
        let iat = u32_at(&image, d + 16) as usize;
        let mut j = 0;
        loop {
            let e = u32_at(&image, ilt + j * tsz) as usize;
            let hi = if pe64 {
                image[ilt + j * tsz + 7] & 0x80 != 0
            } else {
                e & 0x8000_0000 != 0
            };
            if e == 0 && (!pe64 || u32_at(&image, ilt + j * tsz + 4) == 0) {
                break;
            }
            if !hi {
                imports.push((cstr(&image, e + 2), base + (iat + j * tsz) as u64));
            }
            j += 1;
        }
        d += 20;
    }
    Some(Pe {
        base,
        image,
        pe64,
        syms,
        imports,
        sections,
    })
}

/// Import stubs: (name, code); `heap_var` is the heap pointer's address.
fn stubs(pe64: bool, heap_var: u64) -> Vec<(&'static str, Vec<u8>)> {
    let mut v: Vec<(&str, Vec<u8>)> = Vec::new();
    if !pe64 {
        let hv = (heap_var as u32).to_le_bytes();
        let alloc = |pre: &[u8]| {
            let mut c = pre.to_vec();
            c.extend_from_slice(&[0xa1]); // mov eax, [hv]
            c.extend_from_slice(&hv);
            c.extend_from_slice(&[0x83, 0xc1, 0x0f, 0x83, 0xe1, 0xf0]); // add ecx,15; and ecx,-16
            c.extend_from_slice(&[0x01, 0x0d]); // add [hv], ecx
            c.extend_from_slice(&hv);
            c.push(0xc3);
            c
        };
        v.push((
            "memcpy",
            vec![
                0x57, 0x56, 0x8b, 0x7c, 0x24, 0x0c, 0x8b, 0x74, 0x24, 0x10, 0x8b, 0x4c, 0x24, 0x14,
                0x89, 0xf8, 0xf3, 0xa4, 0x5e, 0x5f, 0xc3,
            ],
        ));
        v.push((
            "memset",
            vec![
                0x57, 0x8b, 0x7c, 0x24, 0x08, 0x8b, 0x44, 0x24, 0x0c, 0x8b, 0x4c, 0x24, 0x10, 0x57,
                0xf3, 0xaa, 0x58, 0x5f, 0xc3,
            ],
        ));
        v.push((
            "strlen",
            vec![
                0x8b, 0x4c, 0x24, 0x04, 0x31, 0xc0, 0x80, 0x3c, 0x01, 0x00, 0x74, 0x03, 0x40, 0xeb,
                0xf7, 0xc3,
            ],
        ));
        v.push((
            "memcmp",
            vec![
                0x56, 0x57, 0x8b, 0x74, 0x24, 0x0c, 0x8b, 0x7c, 0x24, 0x10, 0x8b, 0x4c, 0x24, 0x14,
                0x31, 0xc0, 0xf3, 0xa6, 0x74, 0x0a, 0x0f, 0xb6, 0x46, 0xff, 0x0f, 0xb6, 0x57, 0xff,
                0x29, 0xd0, 0x5f, 0x5e, 0xc3,
            ],
        ));
        v.push(("malloc", alloc(&[0x8b, 0x4c, 0x24, 0x04])));
        v.push((
            "calloc",
            alloc(&[0x8b, 0x4c, 0x24, 0x04, 0x0f, 0xaf, 0x4c, 0x24, 0x08]),
        ));
        v.push(("free", vec![0xc3]));
        v.push((
            "memmove",
            vec![
                0x57, 0x56, 0x8b, 0x7c, 0x24, 0x0c, 0x8b, 0x74, 0x24, 0x10, 0x8b, 0x4c, 0x24, 0x14,
                0x89, 0xf8, 0x39, 0xf7, 0x76, 0x0e, 0x8d, 0x74, 0x0e, 0xff, 0x8d, 0x7c, 0x0f, 0xff,
                0xfd, 0xf3, 0xa4, 0xfc, 0xeb, 0x02, 0xf3, 0xa4, 0x5e, 0x5f, 0xc3,
            ],
        ));
    } else {
        let alloc = |pre: &[u8]| {
            let mut c = pre.to_vec();
            c.extend_from_slice(&[0x49, 0xb9]); // mov r9, hv
            c.extend_from_slice(&heap_var.to_le_bytes());
            c.extend_from_slice(&[
                0x49, 0x8b, 0x01, // mov rax, [r9]
                0x48, 0x8d, 0x49, 0x0f, // lea rcx, [rcx+15]
                0x48, 0x83, 0xe1, 0xf0, // and rcx, -16
                0x49, 0x01, 0x09, // add [r9], rcx
                0xc3,
            ]);
            c
        };
        v.push((
            "memcpy",
            vec![
                0x57, 0x56, 0x48, 0x89, 0xcf, 0x48, 0x89, 0xd6, 0x4c, 0x89, 0xc1, 0x48, 0x89, 0xf8,
                0xf3, 0xa4, 0x5e, 0x5f, 0xc3,
            ],
        ));
        v.push((
            "memset",
            vec![
                0x57, 0x48, 0x89, 0xcf, 0x49, 0x89, 0xc9, 0x89, 0xd0, 0x4c, 0x89, 0xc1, 0xf3, 0xaa,
                0x4c, 0x89, 0xc8, 0x5f, 0xc3,
            ],
        ));
        v.push((
            "strlen",
            vec![
                0x31, 0xc0, 0x80, 0x3c, 0x01, 0x00, 0x74, 0x05, 0x48, 0xff, 0xc0, 0xeb, 0xf5, 0xc3,
            ],
        ));
        v.push((
            "memcmp",
            vec![
                0x56, 0x57, 0x48, 0x89, 0xce, 0x48, 0x89, 0xd7, 0x4c, 0x89, 0xc1, 0x31, 0xc0, 0xf3,
                0xa6, 0x74, 0x0a, 0x0f, 0xb6, 0x46, 0xff, 0x0f, 0xb6, 0x57, 0xff, 0x29, 0xd0, 0x5f,
                0x5e, 0xc3,
            ],
        ));
        v.push(("malloc", alloc(&[])));
        v.push(("calloc", alloc(&[0x48, 0x0f, 0xaf, 0xca])));
        v.push(("free", vec![0xc3]));
        v.push((
            "memmove",
            vec![
                0x57, 0x56, 0x48, 0x89, 0xcf, 0x48, 0x89, 0xd6, 0x4c, 0x89, 0xc1, 0x48, 0x89, 0xf8,
                0x48, 0x39, 0xf7, 0x76, 0x10, 0x48, 0x8d, 0x74, 0x0e, 0xff, 0x48, 0x8d, 0x7c, 0x0f,
                0xff, 0xfd, 0xf3, 0xa4, 0xfc, 0xeb, 0x02, 0xf3, 0xa4, 0x5e, 0x5f, 0xc3,
            ],
        ));
    }
    v
}

/// One loaded executable plus its runtime.
struct Bench {
    pe: Pe,
    mode: Mode,
    cache: Box<Cache<host::MacHost>>,
    thread: Option<Thread>,
    _maps: Vec<Mapping>,
    /// Host address of guest 0 (`GUEST_BASE` for i386, 0 for x86-64).
    hbase: u64,
    fetch_img: Vec<u8>,
    stub_bytes: Vec<u8>,
    stub_base: u64,
    host_sp: u64,
}

impl Bench {
    fn new(path: &str, opts: Options) -> Result<Bench, String> {
        let pe = load(path).ok_or(format!("read {path}"))?;
        let mode = if pe.pe64 { Mode::X64 } else { Mode::X86 };
        let hbase = if pe.pe64 { 0 } else { GUEST_BASE };
        let mut maps = Vec::new();
        let mut img = Mapping::new(hbase + pe.base, pe.image.len())?;
        img.bytes_mut()[..pe.image.len()].copy_from_slice(&pe.image);
        // One low mapping holds the stack (top at `*_STACK_TOP`), the stub
        // page and, for x86-64, the heap; i386 maps its heap separately.
        let (low_base, low_len, stubs_at, heap) = if pe.pe64 {
            (X64_AREA, X64_AREA_LEN, X64_STUBS, X64_HEAP)
        } else {
            (
                0x10_0000,
                (X86_STUBS - 0x10_0000) as usize + 0x1000,
                X86_STUBS,
                X86_HEAP,
            )
        };
        let mut low = Mapping::new(hbase + low_base, low_len)?;
        let heap_map = if pe.pe64 {
            None
        } else {
            Some(Mapping::new(hbase + X86_HEAP, X86_LOW_LEN)?)
        };
        // Stub page: the heap pointer (8 bytes), then 16-byte-aligned stubs.
        let mut stub_bytes = vec![0u8; 16];
        stub_bytes[..8].copy_from_slice(&(heap + 0x1000).to_le_bytes());
        let mut addrs = Vec::new();
        for (name, code) in stubs(pe.pe64, stubs_at) {
            addrs.push((name, stubs_at + stub_bytes.len() as u64));
            stub_bytes.extend_from_slice(&code);
            while !stub_bytes.len().is_multiple_of(16) {
                stub_bytes.push(0xcc);
            }
        }
        let off = (stubs_at - low_base) as usize;
        low.bytes_mut()[off..off + stub_bytes.len()].copy_from_slice(&stub_bytes);
        for (name, slot) in &pe.imports {
            // Other imports keep their name RVA: calling one faults.
            let Some(&(_, a)) = addrs.iter().find(|(n, _)| n == name) else {
                continue;
            };
            let o = (slot - pe.base) as usize;
            let w = if pe.pe64 { 8 } else { 4 };
            img.bytes_mut()[o..o + w].copy_from_slice(&a.to_le_bytes()[..w]);
        }
        let fetch_img = img.bytes()[..pe.image.len()].to_vec();
        let hstack = Mapping::new(HOST_STACK, HOST_STACK_LEN)?;
        let host_sp = HOST_STACK + HOST_STACK_LEN as u64 - 64;
        // `Options::wrap_guard` (i386, the WoW64 DLL's default; `TB_GUARD=0`
        // off): the guards it promises at `GUEST_BASE + 4 GiB` and below it.
        if !pe.pe64 && opts.wrap_guard {
            let g = armor_core::WRAP_GUARD;
            maps.push(Mapping::guard(hbase + (1 << 32), g as usize)?);
            maps.push(Mapping::guard(hbase - g, g as usize)?);
        }
        maps.push(img);
        maps.push(low);
        maps.extend(heap_map);
        maps.push(hstack);
        let ras_knobs = armor_runtime::knobs::Knobs {
            inline_ras: std::env::var("TB_RAS").ok().and_then(|v| match v.as_str() {
                "1" => Some(true),
                "0" => Some(false),
                _ => None,
            }),
            ..Default::default()
        };
        let opts = Options {
            mode,
            guest_base: hbase,
            // `TB_RAS=1/0` as `ARMOR_INLINE_RAS`; unset: the shipping default
            // for the mode (`Knobs::inline_ras_for` / `inline_ras_push_for`).
            inline_ras: ras_knobs.inline_ras_for(mode),
            inline_ras_push: ras_knobs.inline_ras_push_for(mode),
            ..opts
        };
        let cfg = Config {
            opts,
            smc: false,
            check_fuel: false,
            max_threads: 8,
            // The `all` relax mode's whole-section metadata ranges (off by default).
            volatile_metadata: true,
            ..Config::default()
        };
        let host = if opts.features.afp {
            host::MacHost::new()
        } else {
            host::MacHost::with_afp(false)
        };
        let cache = Box::new(Cache::new(host, cfg).map_err(|e| format!("{e:?}"))?);
        // `TB_RELAX=ro`: PE read-only data sections as `PROOF_READONLY_PAGE`
        // ranges (sound; the i386 runtime doesn't wire them yet).
        // `TB_RELAX=all`: also every `.text` pc as metadata (relaxes every
        // access: the no-TSO bound, not sound).
        let relax = std::env::var("TB_RELAX").unwrap_or_default();
        // `TB_PDATA=1` (or `exact`): i386 frame-escape proofs from
        // `armor_pdata::i386` (`PROOF_FRAME_SLOT` / `_DERIVED`), the same
        // analysis libwow64armor.dll runs lazily.
        let (fr, fd) = if pe.pe64 {
            (Vec::new(), Vec::new())
        } else {
            i386_frame_hints(&pe)
        };
        // One `ModuleHints` per module: a second `add_pe_hints` for the same
        // base replaces the first.
        let mut mh = armor_runtime::hints::ModuleHints {
            base: pe.base,
            end: pe.base + pe.image.len() as u64,
            frame_ranges: fr,
            frame_derived_ranges: fd,
            ..Default::default()
        };
        if relax == "ro" || relax == "all" {
            use armor_core::policy::AddrRange;
            mh.readonly_ranges = pe
                .sections
                .iter()
                .filter(|s| {
                    s.2 & 0xa000_0000 == 0 && s.2 & 0x4000_0000 != 0 && s.2 & 0x0200_0000 == 0
                })
                .map(|s| AddrRange::new(s.0, s.1))
                .collect();
            if relax == "all" {
                mh.metadata_ranges = pe
                    .sections
                    .iter()
                    .filter(|s| s.2 & 0x2000_0000 != 0)
                    .map(|s| AddrRange::new(s.0, s.1))
                    .collect();
            }
        }
        if !mh.frame_ranges.is_empty()
            || !mh.frame_derived_ranges.is_empty()
            || !mh.readonly_ranges.is_empty()
            || !mh.metadata_ranges.is_empty()
        {
            cache.add_pe_hints(mh);
        }
        let thread = Some(cache.attach().map_err(|e| format!("{e:?}"))?);
        fault::install()?;
        Ok(Bench {
            pe,
            mode,
            cache,
            thread,
            _maps: maps,
            hbase,
            fetch_img,
            stub_bytes,
            stub_base: stubs_at,
            host_sp,
        })
    }

    fn sym(&self, name: &str) -> Option<u64> {
        let want = if self.pe.pe64 {
            name.to_string()
        } else {
            format!("_{name}")
        };
        self.pe
            .syms
            .iter()
            .find(|(n, _)| *n == want)
            .map(|&(_, a)| a)
    }

    /// Call `w_<name>(n)`; returns (checksum, seconds).
    fn call(&mut self, name: &str, n: u64) -> (u64, f64) {
        let entry = self.sym(&format!("w_{name}")).expect("workload symbol");
        let ret = self.stub_base + 8; // never executed: the run stops there
        let t = self.thread.as_mut().unwrap();
        let st: &mut CpuState = &mut t.state;
        st.gpr = [0; 16];
        st.rip = entry;
        st.fuel = u64::MAX / 2;
        st.mxcsr = 0x1f80;
        st.xmm = [0; 16];
        st.reset_x87();
        load_flags(st, 2);
        let hb = self.hbase;
        let w = |a: u64, v: u64, len: usize| {
            // SAFETY: `a` is inside the stack mapping this bench owns.
            unsafe {
                core::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), (hb + a) as *mut u8, len)
            }
        };
        if self.mode == Mode::X86 {
            let esp = X86_STACK_TOP - 0x100;
            w(esp, ret, 4);
            w(esp + 4, n, 4);
            st.gpr[4] = self.host_sp;
            st.set_esp(esp as u32);
            st.seg_base = [0, 0];
        } else {
            let rsp = X64_STACK_TOP - 0x108;
            w(rsp, ret, 8);
            st.gpr[4] = rsp;
            st.gpr[1] = n;
            st.seg_base = [0, 0];
        }
        let (jit_lo, jit_hi) = self.cache.code_range();
        let (mem_lo, mem_hi) = if self.mode == Mode::X86 {
            (GUEST_BASE, GUEST_BASE + (1 << 32))
        } else {
            (self.pe.base.min(X64_AREA), X64_AREA + X64_AREA_LEN as u64)
        };
        let armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: self.cache.glue().trap,
            index: self.cache.index(),
            mem_lo,
            mem_hi,
            smc: &*self.cache,
        });
        let (img, sb, sbase, base) = (
            &self.fetch_img,
            &self.stub_bytes,
            self.stub_base,
            self.pe.base,
        );
        let fetch = move |pc: u64, buf: &mut [u8]| -> usize {
            let (src, off) = if (sbase..sbase + sb.len() as u64).contains(&pc) {
                (sb.as_slice(), pc - sbase)
            } else if pc >= base {
                (img.as_slice(), pc - base)
            } else {
                return 0;
            };
            let Some(s) = src.get(off as usize..) else {
                return 0;
            };
            let k = s.len().min(buf.len());
            buf[..k].copy_from_slice(&s[..k]);
            k
        };
        let t0 = Instant::now();
        let stop = self.cache.run(t, &fetch, Some(ret));
        let dt = t0.elapsed().as_secs_f64();
        drop(armed);
        assert!(
            matches!(stop, Stop::Done),
            "w_{name}: {stop:?} at {:#x} addr {:#x} rcx {:#x} rdi {:#x} rsp {:#x}",
            t.state.rip,
            t.state.rt[rt::W_FAULT_ADDR],
            t.state.gpr[1],
            t.state.gpr[7],
            t.state.gpr[4]
        );
        let st = &t.state;
        let sum = if self.mode == Mode::X86 {
            (st.gpr[0] & 0xffff_ffff) | (st.gpr[2] << 32)
        } else {
            st.gpr[0]
        };
        (sum, dt)
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        if let Some(t) = self.thread.take() {
            self.cache.detach(t);
        }
    }
}

/// `TB_PDATA`: whole-module `armor_pdata::i386` analysis from the verified
/// roots, following direct calls (what the lazy DLL path reaches as code runs).
fn i386_frame_hints(
    pe: &Pe,
) -> (
    Vec<armor_core::policy::AddrRange>,
    Vec<armor_core::policy::AddrRange>,
) {
    use armor_pdata::i386;
    let mode = std::env::var("TB_PDATA").unwrap_or_default();
    if mode.is_empty() || mode == "0" {
        return (Vec::new(), Vec::new());
    }
    // `TB_PDATA=whole`: the whole-frame escape model (before 2026-12-12).
    let base = if mode == "whole" {
        armor_pdata::Config::WHOLE_FRAME
    } else {
        armor_pdata::Config::default()
    };
    let cfg = armor_pdata::Config {
        derived: mode != "exact",
        max_insts: 8_192,
        ..base
    };
    let t0 = Instant::now();
    let Some(ix) = i386::Index::parse(pe.base, &pe.image) else {
        println!("<!-- TB_PDATA: not an indexable PE32 -->");
        return (Vec::new(), Vec::new());
    };
    let t_ix = t0.elapsed();
    let mut seen = std::collections::BTreeSet::new();
    let mut queue = ix.roots.clone();
    let (mut fr, mut fd) = (Vec::new(), Vec::new());
    let mut private = 0;
    while let Some(e) = queue.pop() {
        if !seen.insert(e) {
            continue;
        }
        let r = i386::analyze_fn(&ix, &pe.image, e, None, &cfg);
        private += usize::from(r.status == i386::Status::Private);
        queue.extend(r.calls.iter().copied());
        let (a, b) = r.ranges(pe.base);
        fr.extend(a);
        fd.extend(b);
    }
    let norm = |v: &mut Vec<armor_core::policy::AddrRange>| {
        v.sort_unstable_by_key(|r| r.start);
        v.dedup();
    };
    norm(&mut fr);
    norm(&mut fd);
    // An instruction proven exact by one anchor and derived by another stays exact only.
    fd.retain(|r| fr.binary_search_by_key(&r.start, |x| x.start).is_err());
    println!(
        "<!-- TB_PDATA={mode}: index {:.2} ms, {} fns ({private} private), {} exact + {} derived pcs, {:.1} ms -->",
        t_ix.as_secs_f64() * 1e3,
        seen.len(),
        fr.len(),
        fd.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    (fr, fd)
}

/// The same i386 call in Unicorn (an independent x86 emulator): the
/// reference checksum for workloads whose 32- and 64-bit builds differ.
#[cfg(feature = "unicorn")]
fn unicorn_x86(b: &Bench, name: &str, n: u64) -> u64 {
    use unicorn_engine::unicorn_const::{Arch, Mode as UcMode, Prot};
    use unicorn_engine::{RegisterX86, Unicorn};
    let mut uc = Unicorn::new(Arch::X86, UcMode::MODE_32).unwrap();
    let img_len = (b.pe.image.len() as u64).div_ceil(0x1000) * 0x1000;
    uc.mem_map(b.pe.base, img_len, Prot::ALL).unwrap();
    // SAFETY: the bench's image mapping holds the patched image bytes.
    let img = unsafe {
        core::slice::from_raw_parts((GUEST_BASE + b.pe.base) as *const u8, b.pe.image.len())
    };
    uc.mem_write(b.pe.base, img).unwrap();
    uc.mem_map(0x10_0000, 0x21_0000, Prot::ALL).unwrap();
    uc.mem_write(X86_STUBS, &b.stub_bytes).unwrap();
    uc.mem_map(X86_HEAP, X86_LOW_LEN as u64, Prot::ALL).unwrap();
    let entry = b.sym(&format!("w_{name}")).unwrap();
    let ret = X86_STUBS + 8;
    let esp = X86_STACK_TOP - 0x100;
    uc.mem_write(esp, &(ret as u32).to_le_bytes()).unwrap();
    uc.mem_write(esp + 4, &(n as u32).to_le_bytes()).unwrap();
    uc.reg_write(RegisterX86::ESP, esp).unwrap();
    uc.emu_start(entry, ret, 0, 0).unwrap();
    let eax = uc.reg_read(RegisterX86::EAX).unwrap();
    let edx = uc.reg_read(RegisterX86::EDX).unwrap();
    (eax & 0xffff_ffff) | (edx & 0xffff_ffff) << 32
}

/// `TB_PROF=1`: SIGPROF samples of the host pc (1 kHz of CPU time), mapped
/// to guest instructions after the run.
mod prof {
    use std::sync::atomic::{AtomicUsize, Ordering};
    pub const CAP: usize = 1 << 20;
    pub static mut PCS: [u64; CAP] = [0; CAP];
    pub static N: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn on_prof(_: libc::c_int, _: *mut libc::siginfo_t, uc: *mut libc::c_void) {
        // SAFETY: the kernel's ucontext; same layout as `fault::handler`.
        let pc = unsafe {
            let ss = (*(uc.cast::<u8>().add(48) as *const *mut u8)).add(16) as *const u64;
            *ss.add(32)
        };
        let k = N.fetch_add(1, Ordering::Relaxed);
        if k < CAP {
            // SAFETY: each slot is written once, by this handler.
            unsafe { (*core::ptr::addr_of_mut!(PCS))[k] = pc };
        }
    }

    pub fn start() {
        N.store(0, Ordering::Relaxed);
        // SAFETY: plain sigaction + setitimer setup.
        unsafe {
            let mut sa: libc::sigaction = core::mem::zeroed();
            sa.sa_sigaction = on_prof as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_RESTART;
            libc::sigaction(libc::SIGPROF, &sa, core::ptr::null_mut());
            let t = libc::itimerval {
                it_interval: libc::timeval {
                    tv_sec: 0,
                    tv_usec: 1000,
                },
                it_value: libc::timeval {
                    tv_sec: 0,
                    tv_usec: 1000,
                },
            };
            libc::setitimer(libc::ITIMER_PROF, &t, core::ptr::null_mut());
        }
    }

    pub fn stop() -> Vec<u64> {
        // SAFETY: disarm the timer.
        unsafe {
            let t: libc::itimerval = core::mem::zeroed();
            libc::setitimer(libc::ITIMER_PROF, &t, core::ptr::null_mut());
        }
        let n = N.load(Ordering::Relaxed).min(CAP);
        // SAFETY: the timer is off; no more writes.
        unsafe { (&(*core::ptr::addr_of!(PCS)))[..n].to_vec() }
    }
}

/// Print the hottest guest instructions of one profiled run.
fn profile(b: &mut Bench, name: &str, n: u64) {
    prof::start();
    b.call(name, n);
    let pcs = prof::stop();
    let mut by_guest = std::collections::BTreeMap::<u64, usize>::new();
    let mut outside = 0;
    for pc in &pcs {
        match b.cache.index().guest_pc_at(*pc) {
            Some(g) => *by_guest.entry(g).or_default() += 1,
            None => outside += 1,
        }
    }
    let mut v: Vec<_> = by_guest.into_iter().collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1));
    println!(
        "<!-- w_{name} {:?}: {} samples, {outside} outside translated code -->",
        b.mode,
        pcs.len()
    );
    // Where the samples outside guest instructions land: the glue, region
    // prologues (incl. the landing of links/L1/RAS branches), exit tails and
    // cold stubs, or the host (dispatcher, compiler).
    let g = b.cache.glue();
    let (mut glue, mut prologue, mut tails, mut host) = (0, 0, 0, 0);
    for pc in &pcs {
        if b.cache.index().guest_pc_at(*pc).is_some() {
            continue;
        }
        if (g.enter..g.enter + g.len as u64).contains(pc) {
            glue += 1;
        } else if let Some(r) = b.cache.index().region_at(*pc) {
            if *pc < r.entry {
                prologue += 1;
            } else {
                tails += 1;
            }
        } else {
            host += 1;
        }
    }
    println!(
        "<!--   outside: glue {glue}, prologues {prologue}, exit tails/cold {tails}, host {host} -->"
    );
    for (g, c) in v.iter().take(40) {
        println!(
            "<!--   {g:#x} {c} ({:.1}%) -->",
            100.0 * *c as f64 / pcs.len() as f64
        );
    }
    // `TB_PROF=host`: also by (region guest start, code offset; cold code
    // has offsets past the hot part, as in `Compiled`).
    if std::env::var("TB_PROF").is_ok_and(|v| v == "host") {
        let mut by_host = std::collections::BTreeMap::<(u64, u64, u64), usize>::new();
        for pc in &pcs {
            if let Some(r) = b.cache.index().region_at(*pc) {
                *by_host
                    .entry((
                        r.guest,
                        r.entry % 64,
                        r.offset_of(*pc, 1)
                            .map_or(pc.wrapping_sub(r.entry), u64::from),
                    ))
                    .or_default() += 1;
            }
        }
        let mut v: Vec<_> = by_host.into_iter().collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.1));
        for ((g, al, off), c) in v.iter().take(30) {
            println!("<!--   region {g:#x} (entry%64={al}) +{off:#x} {c} -->");
        }
    }
}

fn wow64_opts(strict: bool, loops: bool) -> Options {
    Options {
        policy: if strict {
            Policy::Strict
        } else {
            Policy::Proven
        },
        fuel_poll: false,
        in_region_loops: loops,
        // `TB_IC=0` / `TB_L1=0`: no inline cache / no inline L1 probe at indirect exits.
        indirect_ic: std::env::var("TB_IC").map_or(true, |v| v != "0"),
        inline_l1_indirect: std::env::var("TB_L1").map_or(true, |v| v != "0"),
        // `TB_FEATURES=baseline`: Snapdragon 8 Gen 2 (`!afp`, no FlagM2).
        features: if std::env::var("TB_FEATURES").is_ok_and(|v| v == "baseline") {
            armor_core::Features::BASELINE
        } else {
            armor_core::Features::MODERN
        },
        // `TB_VTSO=0`: `FEX_VECTORTSOENABLED=0` (relaxed vector accesses).
        relax_vector_tso: !strict && std::env::var("TB_VTSO").is_ok_and(|v| v == "0"),
        // `TB_MEMCPYTSO=0`: `FEX_MEMCPYSETTSOENABLED=0` (relaxed `rep movs`/`rep stos`).
        relax_memcpy_tso: !strict && std::env::var("TB_MEMCPYTSO").is_ok_and(|v| v == "0"),
        wrap_guard: std::env::var("TB_GUARD").map_or(true, |v| v != "0"),
        ..Options::default()
    }
}

#[test]
#[ignore = "benchmark: needs the transbench tb.exe builds"]
fn tb_bench() {
    let _g = lock();
    fault::MARK_UNALIGNED.store(true, std::sync::atomic::Ordering::Relaxed);
    let dir = || {
        std::env::var("ARMOR_TB_DIR")
            .expect("set TB_I686/TB_X64 or ARMOR_TB_DIR (transbench bin dir)")
    };
    let i686 = std::env::var("TB_I686").unwrap_or_else(|_| format!("{}/win-i686/tb.exe", dir()));
    let x64 = std::env::var("TB_X64").unwrap_or_else(|_| format!("{}/win-x86_64/tb.exe", dir()));
    let n: u64 = std::env::var("TB_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let wls = std::env::var("TB_WL").unwrap_or("int,fp64,fp32,sse,vec,stores,lz4".into());
    let strict = std::env::var("TB_STRICT").is_ok();
    let loops = std::env::var("TB_LOOPS").map_or(true, |v| v != "0");
    let reps: usize = std::env::var("TB_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let only = std::env::var("TB_ONLY").unwrap_or_default();
    println!(
        "| workload | N | X86 cold s | X86 warm s | X64 cold s | X64 warm s | X86/X64 warm | sums equal |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---|");
    let (mut g86, mut g64, mut gn) = (0.0f64, 0.0f64, 0u32);
    for wl in wls.split(',') {
        let mut res = Vec::new();
        for path in [&i686, &x64] {
            let is32 = path == &i686;
            if (only == "x86" && !is32) || (only == "x64" && is32) {
                res.push((0, f64::NAN, f64::NAN));
                continue;
            }
            let mut b = Bench::new(path, wow64_opts(strict, loops))
                .unwrap_or_else(|e| panic!("load {path}: {e}"));
            let (sum, cold) = b.call(wl, n);
            // `interp` XORs a static table each call, so its checksum
            // alternates between two values: accept the cold one or the next.
            let mut warm_sum = None;
            #[cfg(feature = "unicorn")]
            if is32 && std::env::var("TB_UNICORN").is_ok() {
                // Unicorn starts from the memory the cold call left behind.
                let u = unicorn_x86(&b, wl, n);
                let (s2, _) = b.call(wl, n);
                println!("<!-- w_{wl} i386: unicorn {u:016x}, armor {s2:016x} -->");
                assert_eq!(u, s2, "w_{wl}: Mode::X86 disagrees with Unicorn");
                warm_sum = Some(s2);
            }
            if std::env::var("TB_PROF").is_ok() {
                profile(&mut b, wl, n);
            }
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let (s2, dt) = b.call(wl, n);
                let w = *warm_sum.get_or_insert(s2);
                if w == sum {
                    warm_sum = Some(s2);
                }
                assert!(
                    s2 == sum || s2 == warm_sum.unwrap_or(w),
                    "w_{wl} checksum changed between runs: {s2:016x}"
                );
                best = best.min(dt);
            }
            // Translated code the run left in the arena (hot and cold parts).
            let st = &b.cache.stats;
            println!(
                "<!-- w_{wl} {}: sum {sum:016x}, {} regions, hot {} B, cold {} B -->",
                if is32 { "X86" } else { "X64" },
                st.compiles.load(std::sync::atomic::Ordering::Relaxed),
                st.hot_bytes.load(std::sync::atomic::Ordering::Relaxed),
                st.cold_bytes.load(std::sync::atomic::Ordering::Relaxed),
            );
            res.push((sum, cold, best));
        }
        println!(
            "| `{wl}` | {n} | {:.4} | {:.4} | {:.4} | {:.4} | {:.2}× | {} `{:016x}` |",
            res[0].1,
            res[0].2,
            res[1].1,
            res[1].2,
            res[0].2 / res[1].2,
            if res[0].0 == res[1].0 { "✓" } else { "✗" },
            res[0].0,
        );
        if res[0].2.is_finite() {
            g86 += res[0].2.ln();
        }
        if res[1].2.is_finite() {
            g64 += res[1].2.ln();
        }
        gn += 1;
    }
    if gn > 0 {
        let (a, b) = ((g86 / gn as f64).exp(), (g64 / gn as f64).exp());
        println!("| **geomean** | | | {a:.4} | | {b:.4} | {:.2}× | |", a / b);
    }
    fault::MARK_UNALIGNED.store(false, std::sync::atomic::Ordering::Relaxed);
}
