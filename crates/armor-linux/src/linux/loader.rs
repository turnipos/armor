//! Maps an x86 ELF (and its `PT_INTERP`, `ld-linux-x86-64.so.2`) and the
//! initial guest stack, like Linux `load_elf_binary` (`docs/linux-elf.md`
//! §3). Segments are private file mappings (page cache shared with other
//! processes, real names in `/proc/self/maps`); images whose segments share
//! a page (no `-z separate-code`) are copied instead. Also maps the guest
//! vDSO (`AT_SYSINFO_EHDR`, `crate::vdso`) and records every mapping in the
//! guest's map table.

use super::diskcache::FileId;
use super::host::errno;
use super::mem::poke;
use crate::abi::flags::mmap::{PROT_EXEC, PROT_READ, PROT_WRITE};
use crate::cli::Options;
use crate::elf::{self, Class, Elf, ElfError, Ids, PF_R, PF_W, PF_X, StackSpec};
use crate::layout::{Layout, LayoutError, PAGE, STACK_GAP, STACK_SIZE};
use crate::maps::{Mapping, Maps, Name, dev_split};
use crate::rootfs::{Resolved, RootFs, VirtualFile, normalize};
use crate::vma::Vma;
use armor_core::state::CpuState;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum LoadError {
    Io(PathBuf, std::io::Error),
    Elf(PathBuf, ElfError),
    Layout(LayoutError),
    /// `mmap`/`mprotect` failed at an address (positive errno).
    Map(u64, i64),
    /// The interpreter's class differs from the program's.
    InterpClass,
    NotFound(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            LoadError::Elf(p, e) => write!(f, "{}: bad ELF: {e:?}", p.display()),
            LoadError::Layout(e) => write!(f, "host can't hold this guest: {e:?}"),
            LoadError::Map(a, e) if *e == libc::EEXIST as i64 => write!(
                f,
                "mapping at {a:#x} failed: the host already maps it (Armor's own image? \
                 docs/linux-elf.md §2.2)"
            ),
            LoadError::Map(a, e) => write!(f, "mapping at {a:#x} failed: errno {e}"),
            LoadError::InterpClass => write!(f, "interpreter class differs from the program"),
            LoadError::NotFound(p) => write!(f, "{p}: not found"),
        }
    }
}

/// One mapped image.
#[derive(Clone, Debug)]
pub struct Image {
    pub elf: Elf,
    pub bias: u64,
    pub host_path: PathBuf,
}

/// The loaded process, ready to enter.
#[derive(Debug)]
pub struct Loaded {
    pub layout: Layout,
    pub main: Image,
    pub interp: Option<Image>,
    /// Guest path of the program (`/proc/self/exe`, `AT_EXECFN`).
    pub exe: String,
    pub entry: u64,
    pub sp: u64,
    pub brk: u64,
    /// The guest's map table so far (images, stack, vDSO).
    pub maps: Maps,
    /// Executable file mappings `(file, offset, base, len)` for the disk cache.
    pub exec: Vec<(FileId, u64, u64, u64)>,
    /// Private read-only ranges `(lo, hi)` (`PF_R && !PF_W && !PF_X`) for
    /// `PROOF_READONLY_PAGE` under `Policy::Proven`.
    pub readonly: Vec<(u64, u64)>,
    /// `AT_SYSINFO_EHDR` (0: vDSO off, `ARMOR_VDSO=0`).
    pub vdso: u64,
    /// `READ_IMPLIES_EXEC`: every readable guest mapping is also executable
    /// (x86 Linux `elf_read_implies_exec`: an i386 program without
    /// `PT_GNU_STACK`).
    pub read_implies_exec: bool,
}

impl Loaded {
    /// The guest registers at the first instruction (x86-64 psABI §3.4.1:
    /// `rsp` at `argc`, `rdx` = atexit pointer, 0 from the kernel).
    pub fn initial_state(&self) -> CpuState {
        let mut st = CpuState {
            rip: self.entry,
            mxcsr: 0x1f80,
            ..CpuState::default()
        };
        st.reset_x87();
        match self.layout.class {
            Class::Elf64 => st.gpr[crate::abi::x86_64::reg::RSP] = self.sp,
            Class::Elf32 => st.set_esp(self.sp as u32),
        }
        st
    }
}

fn host_cwd() -> String {
    std::env::current_dir()
        .ok()
        .and_then(|p| p.to_str().map(String::from))
        .unwrap_or_else(|| "/".into())
}

/// Resolve a guest path to a host file to read.
pub fn resolve_file(fs: &RootFs, guest: &str, exe_host: Option<&Path>) -> Option<PathBuf> {
    let cwd = fs.to_guest(&host_cwd());
    match fs.resolve(guest, &cwd, true, &crate::rootfs::HostView) {
        Resolved::Virtual(VirtualFile::SelfExe) => exe_host.map(Path::to_path_buf),
        r => r.host_path().map(Path::to_path_buf),
    }
}

fn prot_of(pf: u32) -> i32 {
    let g = (if pf & PF_R != 0 { 1 } else { 0 })
        | (if pf & PF_W != 0 { 2 } else { 0 })
        | (if pf & PF_X != 0 { 4 } else { 0 });
    crate::abi::flags::mmap::host_prot(g) as i32
}

fn map_fixed_anon(addr: u64, len: u64, prot: i32) -> Result<(), LoadError> {
    // SAFETY: NOREPLACE only creates a fresh mapping where nothing exists.
    let p = unsafe {
        libc::mmap(
            addr as *mut libc::c_void,
            len as usize,
            prot,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(LoadError::Map(addr, errno()));
    }
    if p as u64 != addr {
        // A kernel without NOREPLACE treated it as a hint.
        // SAFETY: we just created `p`.
        unsafe { libc::munmap(p, len as usize) };
        return Err(LoadError::Map(addr, libc::EEXIST as i64));
    }
    Ok(())
}

/// Guest `PROT_*` of a segment; `rie` is `READ_IMPLIES_EXEC`.
fn guest_prot(pf: u32, rie: bool) -> u32 {
    (if pf & PF_R != 0 { PROT_READ } else { 0 })
        | (if pf & PF_W != 0 { PROT_WRITE } else { 0 })
        | (if pf & PF_X != 0 || (rie && pf & PF_R != 0) {
            PROT_EXEC
        } else {
            0
        })
}

fn protect(addr: u64, len: u64, prot: i32) -> Result<(), LoadError> {
    // SAFETY: a range inside the image span we mapped.
    if unsafe { libc::mprotect(addr as *mut libc::c_void, len as usize, prot) } != 0 {
        return Err(LoadError::Map(addr, errno()));
    }
    Ok(())
}

/// One mapped image's bookkeeping.
struct Mapped {
    maps: Vec<Mapping>,
    exec: Vec<(FileId, u64, u64, u64)>,
    readonly: Vec<(u64, u64)>,
}

/// Map `elf` (file `path`, bytes `bytes`) at `bias`. The span is reserved
/// `PROT_NONE` first (gaps between segments stay that way), then each
/// `PT_LOAD` becomes a private file mapping plus anonymous `.bss` pages.
fn map_image(
    elf: &Elf,
    path: &Path,
    guest_name: &str,
    bytes: &[u8],
    bias: u64,
    vma: &mut Vma,
    rie: bool,
) -> Result<Mapped, LoadError> {
    let (lo, hi) = elf.span();
    let (lo, hi) = (lo.wrapping_add(bias), hi.wrapping_add(bias));
    map_fixed_anon(lo, hi - lo, libc::PROT_NONE)?;
    vma.reserve(lo, hi - lo);
    let plan = elf.map_plan(bias);
    let file = std::fs::File::open(path).map_err(|e| LoadError::Io(path.into(), e))?;
    let id = FileId::of_fd(file.as_raw_fd());
    let shares_pages = plan.windows(2).any(|w| w[0].end > w[1].addr) || !can_mmap(&file);
    let mut out = Mapped {
        maps: Vec::new(),
        exec: Vec::new(),
        readonly: Vec::new(),
    };
    let file_map = |m: &crate::elf::MapStep, start: u64, end: u64| Mapping {
        start,
        end,
        prot: guest_prot(m.prot, rie),
        shared: false,
        offset: m.file_off + (start - m.addr),
        dev: id.map_or((0, 0), |i| dev_split(i.dev)),
        inode: id.map_or(0, |i| i.ino),
        name: Name::File(guest_name.into()),
    };
    if shares_pages || id.is_none() {
        // Copy: one RW span, file bytes in, then the union protections.
        protect(lo, hi - lo, libc::PROT_READ | libc::PROT_WRITE)?;
        for m in &plan {
            let src = &bytes[m.file_off as usize..(m.file_off + m.file_len) as usize];
            // SAFETY: `[m.addr, m.addr+file_len)` lies in the span, now RW.
            unsafe { poke(m.addr, src) };
        }
        protect(lo, hi - lo, libc::PROT_NONE)?;
        for (a, b, pf) in elf::page_prots(&plan) {
            protect(a, b - a, prot_of(pf))?;
            if pf == PF_R {
                out.readonly.push((a, b));
            }
        }
        for m in &plan {
            out.maps.push(Mapping {
                prot: guest_prot(m.prot, rie),
                ..Mapping::anon(m.addr, m.end, 0, Name::Anon)
            });
        }
        return Ok(out);
    }
    for m in &plan {
        let file_end = crate::layout::page_up(m.addr + m.file_len);
        if m.file_len > 0 {
            // SAFETY: MAP_FIXED over our own PROT_NONE reservation.
            let p = unsafe {
                libc::mmap(
                    m.addr as *mut libc::c_void,
                    (file_end - m.addr) as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_FIXED,
                    file.as_raw_fd(),
                    m.file_off as libc::off_t,
                )
            };
            if p == libc::MAP_FAILED {
                return Err(LoadError::Map(m.addr, errno()));
            }
            // The last file page past `p_filesz` is `.bss`: zero it.
            let tail = m.addr + m.file_len;
            if file_end > tail && m.end > tail {
                // SAFETY: inside the private file mapping just made RW.
                unsafe { core::ptr::write_bytes(tail as *mut u8, 0, (file_end - tail) as usize) };
            }
            out.maps.push(file_map(m, m.addr, file_end.min(m.end)));
            if m.prot & PF_X != 0
                && m.prot & PF_W == 0
                && let Some(i) = id
            {
                out.exec.push((i, m.file_off, m.addr, file_end - m.addr));
            }
        }
        if m.end > file_end {
            protect(
                file_end,
                m.end - file_end,
                libc::PROT_READ | libc::PROT_WRITE,
            )?;
            out.maps.push(Mapping::anon(
                file_end,
                m.end,
                guest_prot(m.prot, rie),
                Name::Anon,
            ));
        }
        protect(m.addr, m.end - m.addr, prot_of(m.prot))?;
        if m.prot == PF_R && m.end > m.addr {
            out.readonly.push((m.addr, m.end));
        }
    }
    Ok(out)
}

/// Whether the file system lets us map this file (some FUSE/9p mounts
/// don't); if not, the image is copied.
fn can_mmap(file: &std::fs::File) -> bool {
    // SAFETY: a throwaway read-only mapping we unmap at once.
    unsafe {
        let p = libc::mmap(
            core::ptr::null_mut(),
            4096,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        );
        if p == libc::MAP_FAILED {
            return false;
        }
        libc::munmap(p, 4096);
        true
    }
}

/// Map the guest vDSO page top-down in the guest window.
fn map_vdso(layout: &Layout, vma: &mut Vma) -> Result<u64, LoadError> {
    let img = match layout.class {
        Class::Elf64 => crate::vdso::image(),
        Class::Elf32 => crate::vdso::image32(),
    };
    let len = img.len() as u64;
    let at = vma
        .find_top_down(layout.mmap_lo, layout.mmap_hi, len, PAGE)
        .ok_or(LoadError::Map(0, libc::ENOMEM as i64))?;
    map_fixed_anon(at, len, libc::PROT_READ | libc::PROT_WRITE)?;
    // SAFETY: the page we just mapped RW.
    unsafe { poke(at, &img) };
    // Guest r-x (the map table), host r--: Armor only reads it.
    protect(at, len, libc::PROT_READ)?;
    vma.reserve(at, len);
    Ok(at)
}

fn read_elf(path: &Path) -> Result<(Vec<u8>, Elf), LoadError> {
    let bytes = std::fs::read(path).map_err(|e| LoadError::Io(path.into(), e))?;
    let elf = elf::parse(&bytes).map_err(|e| LoadError::Elf(path.into(), e))?;
    Ok((bytes, elf))
}

/// Load `opts.program` with its interpreter and stack.
pub fn load(
    opts: &Options,
    fs: &RootFs,
    vma: &mut Vma,
    va_bits: u32,
    env: &[Vec<u8>],
) -> Result<Loaded, LoadError> {
    let cwd = fs.to_guest(&host_cwd());
    let exe = normalize(&opts.program, &cwd);
    let main_path = resolve_file(fs, &exe, None).ok_or_else(|| LoadError::NotFound(exe.clone()))?;
    let (bytes, main) = read_elf(&main_path)?;
    let layout = Layout::new(main.class, va_bits, PAGE).map_err(LoadError::Layout)?;

    // Keep the stack and its growth gap out of reach of every guest mmap.
    vma.reserve(layout.stack_top - STACK_GAP, STACK_GAP);

    // `load_elf_binary`: a PIE program (ET_DYN with PT_INTERP) goes at
    // ELF_ET_DYN_BASE; an ET_DYN without one is a loader (ld.so run
    // directly, a static PIE such as Wine's `wine64-preloader`) and goes in
    // the mmap region, top-down, its brk moved to ELF_ET_DYN_BASE. Wine's
    // seccomp filter lets only syscalls from above 0x7000_0000_0000 through
    // without trapping, which the preloader's code then is.
    let loader = main.is_pie() && main.interp.is_none();
    let base = if loader {
        let (lo, hi) = main.span();
        vma.find_top_down(layout.mmap_lo, layout.mmap_hi, hi - lo, PAGE)
            .ok_or(LoadError::Map(0, libc::ENOMEM as i64))?
    } else if main.is_pie() {
        layout.pie_base
    } else {
        main.span().0
    };
    let bias = main.bias_for(base);
    let rie = main.class == Class::Elf32 && main.gnu_stack.is_none();
    let mut maps = Maps::new();
    let mut exec = Vec::new();
    let mut readonly = Vec::new();
    let mapped = map_image(
        &main,
        &main_path,
        &fs.to_guest(&main_path.to_string_lossy()),
        &bytes,
        bias,
        vma,
        rie,
    )?;
    mapped.maps.into_iter().for_each(|m| maps.map(m));
    exec.extend(mapped.exec);
    readonly.extend(mapped.readonly);
    let brk = if loader {
        layout.pie_base
    } else {
        main.brk_start(bias)
    };
    // Keep guest mmaps off the brk area. Not for i386: 1 GiB is a quarter of
    // its space, and i386 Wine reserves nearly all the rest, leaving glibc
    // the gaps next to its preloader (0x7d4xxxxx..0x7f000000). Linux keeps
    // nothing for brk either; Armor's brk grows with MAP_FIXED_NOREPLACE and
    // stops at the first mapping, as the kernel's does.
    if layout.brk_reserve() > 0 {
        vma.reserve(brk, layout.brk_reserve());
    }

    let interp = match &main.interp {
        None => None,
        Some(ip) => {
            let p = resolve_file(fs, ip, None).ok_or_else(|| LoadError::NotFound(ip.clone()))?;
            let (ib, ie) = read_elf(&p)?;
            if ie.class != main.class {
                return Err(LoadError::InterpClass);
            }
            let (lo, hi) = ie.span();
            let at = vma
                .find_top_down(layout.mmap_lo, layout.mmap_hi, hi - lo, PAGE)
                .ok_or(LoadError::Map(0, libc::ENOMEM as i64))?;
            let ibias = ie.bias_for(at);
            let guest = fs.to_guest(&p.to_string_lossy());
            let mapped = map_image(&ie, &p, &guest, &ib, ibias, vma, rie)?;
            mapped.maps.into_iter().for_each(|m| maps.map(m));
            exec.extend(mapped.exec);
            readonly.extend(mapped.readonly);
            Some(Image {
                elf: ie,
                bias: ibias,
                host_path: p,
            })
        }
    };

    // Stack: STACK_SIZE committed under the top (inside the reserved gap).
    let stack_lo = layout.stack_top - STACK_SIZE;
    map_fixed_anon(stack_lo, STACK_SIZE, libc::PROT_READ | libc::PROT_WRITE)?;
    // `PT_GNU_STACK` with `PF_X` (or `READ_IMPLIES_EXEC`): an executable
    // stack for the guest, still plain RW on the host.
    let exec_stack = rie || main.gnu_stack.is_some_and(|f| f & PF_X != 0);
    maps.map(Mapping::anon(
        stack_lo,
        layout.stack_top,
        PROT_READ | PROT_WRITE | if exec_stack { PROT_EXEC } else { 0 },
        Name::Stack,
    ));
    let vdso = if std::env::var("ARMOR_VDSO").is_ok_and(|v| v == "0") {
        0
    } else {
        let at = map_vdso(&layout, vma)?;
        maps.map(Mapping::anon(
            at,
            at + crate::vdso::SIZE as u64,
            PROT_READ | PROT_EXEC,
            Name::Vdso,
        ));
        at
    };
    let mut random = [0u8; 16];
    // SAFETY: fills our 16-byte buffer.
    unsafe { libc::getrandom(random.as_mut_ptr().cast(), 16, 0) };
    // SAFETY: id getters take no arguments.
    let ids = unsafe {
        Ids {
            uid: libc::getuid(),
            euid: libc::geteuid(),
            gid: libc::getgid(),
            egid: libc::getegid(),
        }
    };
    let hwcap = armor_core::cpuid::EDX1
        | if super::syscall::online_cpus() > 1 {
            armor_core::cpuid::edx1::HTT
        } else {
            0
        };
    let mut aux = elf::auxv(
        &main,
        bias,
        interp.as_ref().map(|i| i.elf.span().0.wrapping_add(i.bias)),
        ids,
        u64::from(hwcap),
    );
    if vdso != 0 {
        aux.push((elf::at::SYSINFO_EHDR, vdso));
        if main.class == Class::Elf32 {
            // glibc i386 calls every syscall through `__kernel_vsyscall`.
            aux.push((elf::at::SYSINFO, vdso + crate::vdso::KERNEL_VSYSCALL));
        }
    }
    let argv_owned = opts.guest_argv();
    let argv: Vec<&[u8]> = argv_owned.iter().map(|s| s.as_bytes()).collect();
    let envp: Vec<&[u8]> = env.iter().map(|s| s.as_slice()).collect();
    let img = elf::build_stack(
        &StackSpec {
            class: main.class,
            argv: &argv,
            envp: &envp,
            execfn: exe.as_bytes(),
            random,
            auxv: &aux,
        },
        layout.stack_top,
    );
    if img.sp < stack_lo {
        return Err(LoadError::Map(img.sp, libc::E2BIG as i64));
    }
    // SAFETY: `[sp, stack_top)` lies in the stack mapped RW above.
    unsafe { poke(img.sp, &img.bytes) };

    let entry = match &interp {
        Some(i) => i.elf.entry_addr(i.bias),
        None => main.entry_addr(bias),
    };
    Ok(Loaded {
        layout,
        main: Image {
            elf: main,
            bias,
            host_path: main_path,
        },
        interp,
        exe,
        entry,
        sp: img.sp,
        brk,
        maps,
        exec,
        readonly,
        vdso,
        read_implies_exec: rie,
    })
}
