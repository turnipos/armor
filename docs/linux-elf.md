# Linux ELF frontend (`armor-linux`)

Run x86-64 and i386 **Linux** programs on aarch64 Linux with Armor, as one static-PIE `aarch64-unknown-linux-musl` binary. It also implements the Linux features x86 anti-cheat runtimes use inside Linux-native Proton (`clone3`, Syscall User Dispatch, seccomp, `ptrace`), since they load x86 Linux `.so`s into the game's process.

| | |
|---|---|
| Crate | `crates/armor-linux` (lib + `armor-linux` bin) |
| Depends on | `armor-core`, `armor-runtime`, `libc` (aarch64 Linux only) |
| Runs | Static, static-PIE and dynamic glibc programs, pthreads, `fork`/`execve`, signals, SMC, coreutils, Debian's `wine64` 10 (`wineboot --init`, `cmd.exe`, `reg.exe`), a public GE-Proton in both bitnesses, i386 guests, `clone3`, Syscall User Dispatch, guest seccomp and guest `ptrace` (smoke checks: §9). Games with anti-cheat are not supported |
| Build | `crates/armor-linux/build.sh [OUT]` (static-PIE, stripped, byte-reproducible, checked; §2.2) · smoke: `crates/armor-linux/tools/docker-smoke.sh` · Wine: `crates/armor-linux/tools/docker-wine.sh` · Proton: `crates/armor-linux/tools/docker-proton.sh` |
| Debug | `--strace` (with path strings) · `ARMOR_STATS=1` (compiles, disk-cache hits, SMC, unaligned, doorbells at exit) · `ARMOR_SAMPLE=SECS` (every SECS each guest thread logs its RIP and each host thread its PC/LR, image-relative for `gdb info symbol`) · `ARMOR_VDSO=0` · Armor's own log goes to a private copy of the original stderr (fd ≥ 1000), so guests that close fd 2 don't hide it |
| Usage | `armor-linux [--rootfs DIR] [--strace] [--argv0 NAME] [--] <elf> [args...]` |

## 1. Shape

```
guest x86-64 ELF ─▶ loader.rs (PT_LOAD, PT_INTERP, stack/auxv) ─▶ CpuState{rip,rsp}
                                   │
armor-runtime Cache::run ◀─────────┘   (LinuxHost: code cache, icache, membarrier, SMC faults)
   │  Stop at `syscall`
   ▼
syscall.rs ── pass ──────▶ host syscall (number remapped)
           ── path ──────▶ rootfs.rs overlay ─▶ host *at syscall
           ── translated ▶ flags/structs (abi/), mmap (vma.rs + maps.rs), signals, clone, execve
   │  Stop::Fault (guest fault) ─▶ signals.rs ─▶ x86-64 rt_sigframe on the guest stack
   │  doorbell (host signal)    ─▶ signals.rs ─▶ same
```

| Module | Host | Job |
|---|---|---|
| `elf.rs` | any | ELF32/64 parse, map plan, page protections, stack + auxv |
| `layout.rs` | any | address-space constants and the per-guest window |
| `vma.rs` | any | guest address-space bookkeeping (top-down, `MAP_32BIT` window) |
| `abi/` | any | syscall numbers + names, register contract, RFLAGS, open/mmap flags, `stat`/`epoll_event`/`flock`, signal frame structs; `abi/i386.rs`: the i386 table, `SAME_AS_X64`, i386 structs, GDT TLS slots, `socketcall`; `abi/kgsl.rs`: i386 KGSL (Adreno) ioctl structs (§6.12) |
| `procfs.rs` | any | guest `/proc/self/smaps`, `smaps_rollup`, `status` text |
| `seccomp.rs` | any | classic BPF checker + interpreter over the x86 `seccomp_data`, filter lists, actions |
| `ptrace.rs` | any | guest-ptrace model: register page layout, x86-64/i386 `user_regs_struct` views, stop statuses |
| `rootfs.rs` | any | RootFS overlay resolver, virtual `/proc` files, `/proc/cpuinfo` |
| `signal.rs` | any | `rt_sigframe` build/restore (GPRs, RFLAGS, FXSAVE + YMM), delivery plan, faults → signals, `SA_RESTART` rules |
| `maps.rs` | any | the guest's map table and `/proc/self/maps` text |
| `vdso.rs` | any | the guest vDSO image |
| `exec.rs`, `cli.rs` | any | `execve` planning (re-exec, `#!`), command line |
| `linux/host.rs` | aarch64 Linux | `LinuxHost: armor_runtime::Host` |
| `linux/fault.rs` | aarch64 Linux | `SIGSEGV`/`SIGBUS`: SMC, unaligned atomics, recovery stubs |
| `linux/signals.rs` | aarch64 Linux | host handler + doorbell, delivery, `rt_sigreturn`, `rt_sigsuspend`, masks |
| `linux/diskcache.rs` | aarch64 Linux | ELF mappings as `.armorcache` modules |
| `linux/loader.rs` | aarch64 Linux | maps images + stack, returns the first `CpuState` |
| `linux/syscall.rs` | aarch64 Linux | the translator |
| `linux/syscall32.rs` | aarch64 Linux | the i386 translator (§6.6) |
| `linux/ptrace.rs` | aarch64 Linux | tracee register slots and self-raised stops, tracer requests, the wait filter (§6.11) |
| `linux/mod.rs` | aarch64 Linux | per-thread run loop, `Reason::Syscall` gate, translation options |
| `emulate.rs` | any | host-emulated instructions `armor-core` lacks (§6.5) |
| `build.sh`, `tools/`, `guest/` | macOS + Docker | static-PIE build + check, linker wrapper, Docker smoke, Docker Wine run, x86-64 test programs |

## 2. Address space

[`Layout::new`](../crates/armor-linux/src/layout.rs#L73-L94) rejects host pages other than 4 KiB. x86-64 requires at least 48-bit virtual addresses. An i386 guest fits a 39-bit host. Linux [reads the CPU feature flags](../crates/armor-linux/src/linux/host.rs#L319-L336) but [does not run the Wine baseline check](../crates/armor-linux/src/linux/mod.rs#L559-L563). Use a host with the [required features](runtime.md#62-features); startup alone does not establish CPU compatibility.

Guest pointers are host pointers: no offset, no translation, `fs:`/`gs:` bases in `CpuState.seg_base`.

### 2.1 Map on a 48-bit host

| Range | Owner | What |
|---|---|---|
| `0` – `0x1_0000` | — | `mmap_min_addr` |
| `0x40_0000` … | guest | non-PIE x86-64 `ET_EXEC` (typical `0x400000`) |
| `0x4000_0000` – `0x8000_0000` | guest | `MAP_32BIT` window (Linux: `[1 GiB, 2 GiB)`, `find_start_end`, not all of `<4 GiB`) |
| `0x5555_5555_4000` | guest | PIE main program (x86-64 `ELF_ET_DYN_BASE`, ASLR off) |
| `…brk` + 1 GiB | guest | emulated `brk` (reserved, mapped on demand) |
| top-down from `0x7fff_efff_f000` | guest | `ld-linux-x86-64.so.2`, libraries, guest `mmap` |
| `0x7fff_efff_f000` – `0x7fff_ffff_f000` | guest | stack gap (256 MiB) + 8 MiB stack, top `0x7fff_ffff_f000` |
| `0x8000_0000_0000` (2^47) | — | end of x86-64 user space; start of Armor's half |
| `0x8100_0000_0000` | Armor | code cache (`CODE_CACHE_HINT`, RWX, `MAP_NORESERVE`): 2 × 512 MiB arenas, 2¹⁷-slot L2, like the ARM64EC DLL (was 4 × 32 MiB: Wine/Proton working sets flushed it over and over). `live_fpsr`: guest MXCSR flags stay in FPSR across region exits; `run_thread` and the doorbell clear FPSR after host code (`t14_fpflags`) |
| `~0xaaaa_xxxx_xxxx` | Armor | Armor's own image once it's static-pie (§2.2), its `brk` heap |
| top-down below the host stack | Armor | musl `malloc` `mmap`s, thread stacks |

i386 guests: the whole guest lives in `[0x1_0000, 0xffff_e000)`, PIE base `0x5655_5000`, stack top `0xffff_e000`.

### 2.2 Armor's own image: static-PIE

A plain `cargo build --target aarch64-unknown-linux-musl` makes a **non-PIE** static `ET_EXEC` at `0x200000–~0x460000`, on top of where non-PIE x86 guests load (`0x400000`); rebasing it (`--image-base`) fails to link because musl's `crt1.o` reaches `_DYNAMIC` with a ±4 GiB `ADR`. The musl target spec has no static-PIE output kind, so `build.sh` links through `tools/static-pie-ld.sh`: rust-lld with musl's self-relocating `rcrt1.o`, `crtbeginS.o`/`crtendS.o` and `-static -pie --no-dynamic-linker` (`-C relocation-model=pic -C linker-flavor=ld.lld`). `build.sh` checks the result: `ET_DYN`, `EM_AARCH64`, no `PT_INTERP`, lowest `PT_LOAD` at 0. Linux loads it at arm64 `ELF_ET_DYN_BASE` (2/3 of the VA, `0xaaaa…` on 48 bits), far above the guest window; non-PIE x86 guests at `0x400000` now load (§10). The loader still maps with `MAP_FIXED_NOREPLACE`, so any other collision is a clear `EEXIST` error, never an overwrite.

**Stripped and reproducible.** `build.sh` gives the same bytes from any checkout directory:

- **Paths:** `--remap-path-prefix` maps the checkout, `CARGO_HOME` and the rustup sysroot to `/armor`, `/cargo`, `/rustc`.
- **Crate metadata:** `RUSTC_WRAPPER=tools/repro-rustc.sh` replaces cargo's path-derived `-C metadata` with a hash of the normalized rustc arguments, as the DLL builds do.
- **Linker:** `-C link-arg=--build-id=none`.
- **Stripping:** `-C strip=symbols`. `ARMOR_LINUX_SYMBOLS=1` keeps the symbol table (`-C strip=debuginfo`) for `ARMOR_SAMPLE` + gdb `info symbol`.

It prints the binary's size and SHA-256. Four checkouts on two filesystems built `cmp`-identical (§9). The binary holds no host path. `build.sh` uses physical paths (`pwd -P`): macOS `/tmp` is `/private/tmp`, and cargo hands rustc the canonical path.

### 2.3 Guest `mmap` placement

The kernel hands non-fixed mappings out top-down from near 2^48, above every x86-64 address. So every guest `mmap`/`mremap` without `MAP_FIXED` picks its range in `vma.rs` (top-down inside the guest window, or the `MAP_32BIT` window) and maps it with `MAP_FIXED_NOREPLACE`; `EEXIST` means a host mapping sits there, which is recorded and skipped. `mremap(MAYMOVE)` claims its target with a `PROT_NONE` placeholder first, then `MREMAP_FIXED` over it. FEX does the opposite (steals the upper half so the kernel only finds low addresses, `Source/Tools/FEXInterpreter/FEXInterpreter.cpp:154-160` `Setup48BitAllocatorIfExists` / `StealMemoryRegion`); ours needs no allocator hooks in Armor's own code.

### 2.4 39-bit hosts

Android kernels default to 39-bit layouts; 64-bit guests need a 48-bit host (a kernel built with 48-bit VA, as most aarch64 desktop distributions use). `Layout::new` refuses 64-bit guests below 48 bits; i386 guests fit in 39 bits.

### 2.5 The guest's memory map

`maps.rs` keeps every guest mapping: ELF segments (private file mappings named by their guest path, with device, inode and offset), the stack (`[stack]`), the `brk` area (`[heap]`), the vDSO (`[vdso]`), guest `mmap`s (files by `/proc/self/fd/N` → guest path), SysV shared memory (`/SYSV… (deleted)`). `mmap`, `munmap`, `mprotect` (guest protection, not the host's), `mremap`, `brk`, `shmat`/`shmdt` keep it current; ranges split and merge like kernel VMAs. `/proc/self/maps`, `/proc/thread-self/maps`, `/proc/<ourpid>/maps` and `/proc/self/task/<tid>/maps` are rendered from it (a memfd on open) in the kernel's exact format (`show_vma_header_prefix`: `%08x-%08x perms %08x MM:mm inode`, name at column 73, a trailing space on unnamed lines). Armor's own image, code cache, heap and thread stacks never appear. `smaps`, `smaps_rollup` and `status` are guest views too (§6.9); `pagemap` and other processes' views of us still show the host (with ptrace).

The main stack is an 8 MiB fixed mapping inside a 256 MiB reserved gap. Guest `MAP_GROWSDOWN` mappings pass through to the host, which grows them; the table keeps their mapped length.

## 3. Loading

| Step | Rule (Linux `fs/binfmt_elf.c`) |
|---|---|
| Accept | `ELFCLASS64` + `EM_X86_64` or `ELFCLASS32` + `EM_386`; `ET_EXEC`/`ET_DYN`; LE; `p_vaddr ≡ p_offset (mod 4096)`; `PT_LOAD`s ascending |
| Base | `ET_EXEC`: as linked. `ET_DYN` main with `PT_INTERP`: `PIE_BASE`. `ET_DYN` without one (a "loader": `ld.so` run directly, a static PIE such as Wine's `wine64-preloader`): top-down in the mmap region, `brk` at `PIE_BASE`, as Linux 6.x does. Interpreter: top-down in the guest window |
| Segments | the span is reserved `PROT_NONE` (gaps stay so); each `PT_LOAD` is a `MAP_PRIVATE` file mapping from `p_offset & ~4095`, the `.bss` part of its last file page zeroed, anonymous pages after it. Images whose segments share a page (no `-z separate-code`), or files the file system can't `mmap`, are copied instead (one RW span, then the union protections, `page_prots`) |
| Host protection | the guest's read/write bits, readable where the guest has `PROT_EXEC`, never host `PROT_EXEC` (`host_prot`): Android refuses it on noexec file mappings with `EACCES`. The guest's `x` lives in the guest map table (`GUEST_MAPS`): `LinuxHost::query` adds it to the host's read/write view (the SMC tracker and `.armorcache` loader still see `ReadExec`), `/proc/self/maps` shows it, code fetch enforces it (NX: `SEGV_ACCERR`, error code P\|U\|I/D). `READ_IMPLIES_EXEC` for i386 programs without `PT_GNU_STACK`; `PT_GNU_STACK` `PF_X` makes the stack guest-executable |
| `AT_PHDR` | `PT_PHDR`, else the `PT_LOAD` holding `e_phoff` |
| `brk` | page after the main image; 1 GiB kept free of guest mmaps for x86-64 guests, nothing for i386 (as Linux: `brk` grows until it meets a mapping) |
| Stack top → `sp` | NULL word · `execfn` · env strings · arg strings · `"x86_64"` · 16 `AT_RANDOM` bytes · (16-align) · `argc`, `argv[]`, 0, `envp[]`, 0, auxv pairs, `AT_NULL`; `sp % 16 == 0` |
| auxv | `PHDR PHENT PHNUM PAGESZ BASE FLAGS ENTRY UID EUID GID EGID HWCAP CLKTCK SECURE HWCAP2 PLATFORM RANDOM EXECFN NULL`; `AT_HWCAP` = Armor's CPUID.1:EDX (`armor_core::cpuid::EDX1`); `AT_SYSINFO_EHDR` = the guest vDSO (§3.1; `ARMOR_VDSO=0` leaves it out); i386 adds `AT_SYSINFO` = `__kernel_vsyscall` (glibc i386 makes every syscall through it) |
| Entry | interpreter entry if `PT_INTERP`, else program entry; `rsp` = `sp`, `rdx` = 0 |

### 3.1 vDSO

`vdso.rs` builds one page: an x86-64 `ET_DYN` with `PT_LOAD` (r-x) and `PT_DYNAMIC` (`DT_HASH`, `DT_SYMTAB`, `DT_STRTAB`, `DT_SONAME` `linux-vdso.so.1`, `DT_VERSYM`, `DT_VERDEF`: base + `LINUX_2.6`, hash `0x3ae75f6`), exporting `__vdso_clock_gettime`, `__vdso_gettimeofday`, `__vdso_time`, `__vdso_getcpu`, `__vdso_clock_getres`. Each is `mov eax, NR; syscall; ret`: glibc's and musl's vDSO lookups succeed and every call lands in Armor's syscall path. An i386 guest gets `linux-gate.so.1` (ELF32, the same builder): `__kernel_vsyscall` (`int 0x80; ret`, version `LINUX_2.5`, at `KERNEL_VSYSCALL` = 0x600) and cdecl `__vdso_clock_gettime`, `__vdso_clock_gettime64`, `__vdso_gettimeofday`, `__vdso_time`, `__vdso_clock_getres` (`LINUX_2.6`) that load their stack arguments into `ebx`/`ecx` and `int 0x80`. The loader maps it read-only top-down in the guest window (`[vdso]`, guest `r-x`). `clock_gettime` and `gettimeofday(tv, NULL)` are then served from the host vDSO (musl) inside `dispatch`, after SUD, tracer stops and seccomp, with the clock checked before the pointer (`EINVAL` before `EFAULT`): 196 → 64 ns per call (`t15_clock`, M4 container). A timezone argument still goes to the kernel. A shared clock page (no exit per call) is a later speed step.

## 4. ABI hazard matrix (x86-64 guest ↔ aarch64 host)

| Area | x86-64 | aarch64 | Armor | Test |
|---|---|---|---|---|
| Syscall numbers | `syscall_64.tbl` | asm-generic | `PASS` table remaps; 254 numbers cross-checked with FEX's `x64/SyscallsNames.inl` | `numbers_and_names` |
| Legacy calls | `open stat lstat access pipe dup2 poll mkdir unlink rmdir rename readlink creat time getpgrp epoll_create eventfd inotify_init fork vfork` | absent | rewritten to the `*at`/`2`/`1` forms | — |
| Syscall registers | `rax`; `rdi rsi rdx r10 r8 r9`; `rcx`←RIP, `r11`←RFLAGS | `x8`; `x0–x5` | `Call::read`, `complete` | `syscall_gate_sets_rcx_r11_and_reads_r10` |
| `int 0x80` from 64-bit | i386 numbers; `ebx ecx edx esi edi ebp`; rcx/r11 kept; r8–r11 preserved (≥ 4.17) | — | `Gate::Int80` decoded; from a 64-bit guest it gets `SIGILL` (i386 guests: §6.6) | `int80_uses_i386_registers_and_keeps_rcx_r11` |
| `open` flags | `O_DIRECT 040000`, `O_LARGEFILE 0100000`, `O_DIRECTORY 0200000`, `O_NOFOLLOW 0400000` | `O_DIRECTORY 040000`, `O_NOFOLLOW 0100000`, `O_DIRECT 0200000`, `O_LARGEFILE 0400000` | 4-bit permutation both ways, also `F_GETFL`/`F_SETFL`; `O_TMPFILE` carries its `O_DIRECTORY` (FEX: `LinuxSyscalls/Syscalls.h:499-510`) | `the_four_moved_bits_translate_both_ways` |
| `mmap` flags | adds `MAP_32BIT 0x40`, `MAP_ABOVE4G 0x80` | — | stripped, placement in `vma.rs` (FEX: `LinuxAllocator.h:10`, `LinuxAllocator.cpp:171`) | `mmap_flag_split` |
| `struct stat` | 144 B: `st_nlink` u64 @16, `st_mode` @24, `st_blksize` i64 | 128 B: `st_mode` @16, `st_nlink` u32 @20, `st_blksize` i32 | field-wise (FEX: `x64/Types.h:112`, `:193`) | `x86_64_stat_layout`, `aarch64_stat_layout`, `stat_conversion_moves_every_field` |
| i386 `stat64` | 96 B, packed(4) | — | struct + narrowing (§6.6) | `i386_stat64_layout`, `stat_conversion_moves_every_field` |
| `struct epoll_event` | 12 B packed, `data` @4 (`EPOLL_PACKED`) | 16 B, `data` @8 | `epoll_ctl`, `epoll_wait`, `epoll_pwait` (FEX: `LinuxSyscalls/Types.h:56`, `x64/EPoll.cpp:31`) | `epoll_event_is_12_bytes_packed_on_x86_64` |
| `struct flock` | 32 B | 32 B | pass; i386 `flock64` is 24 B packed, `flock` 16 B (`fcntl32`, §6.6) | `flock_layouts` |
| `struct statfs` | 120 B | 120 B (`__statfs_word` = `long`) | pass | `statfs_msghdr_cmsghdr_layouts` |
| `struct msghdr` / `cmsghdr` (`SCM_RIGHTS`) | 56 B / 16 B, `CMSG_ALIGN` 8 | same | pass; i386's 28-byte `msghdr` and 12-byte `cmsghdr` (4-byte alignment) are rewritten both ways (§6.6) | `statfs_msghdr_cmsghdr_layouts` |
| `struct open_how` (`openat2`) | 24 B | 24 B | `flags` translated | — |
| `statx`, `statfs`, `timespec`, `rlimit64`, `rusage`, `pollfd`, `sockaddr`, `utsname`, `linux_dirent64`, `robust_list_head` | same | same | pass | — |
| `clone` order | `(flags, sp, ptid, ctid, tls)` | `(flags, sp, ptid, tls, ctid)` (`CLONE_BACKWARDS`) | `CloneArgs` (FEX: `x64/Thread.cpp:248`) | `clone_tls_and_child_tid_swap_on_aarch64` |
| `clone3` | `struct clone_args` same | same | `ENOSYS` (glibc falls back) | — |
| `struct sigaction` (kernel) | 32 B, `SA_RESTORER` required | 32 B | stored per process; never handed to the host | `sigaction_layout` |
| `ucontext_t` / `sigcontext` | `uc_mcontext` @40 (256 B, `gregs` order R8…CR2), `uc_sigmask` @296, kernel size 304 | x0–x30 + 4 KiB records | written and read by Armor (§8) | `ucontext_layout`, `sigcontext_layout`, `gregs_map_to_cpustate_gprs`, `frame_layout_and_handler_entry` |
| `fpstate` | 512 B FXSAVE, `_fpx_sw_bytes` @464, then XSAVE header + YMM_Hi128, `FP_XSTATE_MAGIC2` @832; 64-aligned | FPSIMD record | `encode_fpstate`/`decode_fpstate` (x87 as binary80 via `armor_core::x87`) | `fpstate_layout`, `rt_sigreturn_round_trip_restores_everything` |
| `rt_sigframe` | `pretcode` @0, `uc` @8, `info` @312; `rsp+8 ≡ 0 (16)` after red zone 128 | — | `signal::build` | `rt_sigframe_placement`, `altstack_switch_only_when_enabled_and_not_on_it` |
| `rt_sigreturn` | `mov $15,%eax; syscall` via `sa_restorer` | — | `signal::restore` + `decode_fpstate` | `rt_sigreturn_round_trip_restores_everything`, `handler_edits_to_the_ucontext_take_effect` |
| Signals / `siginfo` / `stack_t` / sigset / errno / `AT_*` / `RLIMIT_*` / `TCGETS` | generic numbering | same | pass | — |
| `arch_prctl` | `ARCH_SET_FS/GS` | — | `CpuState.seg_base` | — |
| `set_tid_address`, `set_robust_list` | | the host slot belongs to musl | emulated per thread; Armor clears + wakes `ctid` at guest thread exit | — |
| `uname` | `machine = "x86_64"` | `aarch64` | rewritten | — |
| `/proc/self/exe`, `/proc/cpuinfo` | the program, an x86 CPU | Armor, an ARM CPU | virtual (§5) | `virtual_files`, `cpuinfo_describes_armors_cpu` |

## 5. RootFS overlay

No chroot: guest paths resolve per call (`rootfs.rs`), so host tools, sockets and Android's `/data` stay reachable.

1. `/proc/self/exe`, `/proc/thread-self/exe`, `/proc/<ourpid>/exe` → the guest program (`<ourpid>` is the live pid, so a forked child, such as wineserver after it daemonizes, sees its own); `/proc/cpuinfo` → generated from Armor's CPUID (a memfd on open).
2. Under `/proc /sys /dev /tmp /run /home /data /media` (component boundary; `ARMOR_LINUX_PASSTHROUGH=/a:/b` adds more) → host path.
3. Exists in the RootFS → RootFS path, resolved one component at a time with RootFS symlinks followed by Armor (≤ 40), so absolute links stay inside the RootFS (Debian's `/lib64/ld-linux-x86-64.so.2 -> /lib/x86_64-linux-gnu/…`, merged-usr `/bin -> usr/bin`); a link into a passthrough tree (`/var/run -> /run`) lands on the host. The last component is followed only when the call does (not for `lstat`, `readlink`, `unlink`, `O_NOFOLLOW`, `AT_SYMLINK_NOFOLLOW`).
4. Else → host path (new files, host-only files).

Paths relative to a real dirfd pass through untouched. On a passthrough path (not `/proc`, `/sys`, `/dev`), a symlink with an absolute target is a guest path and resolves through these rules again: Wine's `dosdevices/z:` → `/` is the guest's root, so `Z:\usr\lib\…` reaches the RootFS and `Z:\w\game` the host's `/w`, and `stat` of `z:` and of `/` agree, which Wine needs to map Unix paths to drives (it matches ancestors' `(st_dev, st_ino)` with each drive's target; without it `/w/game` became a `\\?\unix\…` path EAC's bootstrapper couldn't open `Settings.json` through). Relative links stay the host's.

## 6. Syscalls

### 6.1 The gate

`armor-core` ends a region at x86-64 `syscall` (`0F 05`) with `Reason::Syscall = 12`: it writes `rcx = next_ip` and `r11` = the RFLAGS image, `rip = next_ip`, everything else exact. `linux/mod.rs` runs the call on `Stop::Fault { reason: Reason::Syscall, rip }` and writes only `rax`; no failed compile per call. `armor-linux` sets `Options.linux_syscall = true`, which makes `Mode::X86` end regions at `int 0x80` (`Reason::LinuxInt80 = 13`) and `sysenter` (`Reason::LinuxSysenter = 14`); i386 guests run their calls from those (§6.6); a gate of the other bitness raises `SIGILL`.

### 6.2 Translation options

The same switches as the ARM64EC and WoW64 DLLs, resolved by the same function (`armor_runtime::knobs`, table in [ENVIRONMENT.md](ENVIRONMENT.md)): `Policy::Proven` (`ARMOR_TSO=strict` for `Strict`), in-region loops, indirect inline caches, inline L1 probes and AVX on, stack relaxation on by default (`ARMOR_STACK_TSO=1` disables it), vector and `REP` relaxation off unless requested, no fuel polling, Linux syscalls on.

Vector TSO is strict by default, as in both DLLs; `ARMOR_VECTOR_TSO=0` (or `FEX_VECTORTSOENABLED=0`) relaxes it.

### 6.3 First wave

| Kind | Syscalls |
|---|---|
| Pass (number remapped, 116) | `read write close lseek ioctl pread64 pwrite64 readv writev preadv pwritev preadv2 pwritev2 sched_yield madvise msync mincore dup dup3 pipe2 nanosleep getitimer setitimer getpid gettid getppid getuid geteuid getgid getegid getresuid getresgid getgroups setpgid getpgid getsid setsid sendfile socket connect accept accept4 sendto recvfrom sendmsg recvmsg sendmmsg recvmmsg shutdown bind listen getsockname getpeername socketpair setsockopt getsockopt wait4 waitid kill tkill tgkill flock fsync fdatasync ftruncate fchdir fchmod fchown umask gettimeofday getrusage sysinfo times fstatfs getpriority setpriority sched_* (get/set param, scheduler, affinity, priority min/max) prctl capget futex getdents64 fadvise64 clock_gettime clock_getres clock_nanosleep timer_create/settime/gettime/delete pselect6 ppoll splice timerfd_* eventfd2 epoll_create1 inotify_init1 inotify_rm_watch fallocate prlimit64 getcpu getrandom memfd_create membarrier copy_file_range pidfd_open pidfd_send_signal pidfd_getfd close_range` |
| Path (RootFS, legacy → `*at`; legacy calls zero the `*at` form's extra arguments) | `statx mkdirat mkdir unlinkat unlink rmdir fchmodat chmod fchownat utimensat faccessat faccessat2 access mknodat chdir truncate statfs inotify_add_watch getxattr lgetxattr listxattr setxattr rename renameat renameat2` |
| More (audited) | pass: `getrlimit setrlimit personality process_vm_readv process_vm_writev shmget shmctl semget semop semctl msgget msgsnd msgrcv msgctl signalfd4 rt_sigtimedwait rt_sigqueueinfo rt_tgsigqueueinfo sync syncfs readahead fgetxattr fsetxattr flistxattr fremovexattr tee vmsplice sync_file_range ioprio_set ioprio_get mlock munlock mlockall munlockall mlock2 setuid setgid setreuid setregid setresuid setresgid setgroups setfsuid setfsgid capset unshare setns kcmp sched_setparam sched_rr_get_interval sched_setattr sched_getattr futex_waitv`; path: `chown mknod symlinkat llistxattr lsetxattr removexattr lremovexattr`; translated: `link linkat symlink lchown openat2 alarm select signalfd epoll_pwait2 shmat shmdt prctl rt_sigreturn rt_sigsuspend pause rt_sigpending`; refused: `PR_SET_MM`, `PR_GET_AUXV` (`EINVAL`), `modify_ldt io_uring_* rseq` (`ENOSYS`); `clone3` (§6.7), `PR_SET_SYSCALL_USER_DISPATCH` (§6.8), `seccomp`/`PR_SET_SECCOMP` (§6.10), `ptrace`, `wait4`, `waitid` (§6.11) |
| Already covered for Wine | `socketpair sendmsg recvmsg` (`SCM_RIGHTS` passes: same `cmsghdr`), `memfd_create eventfd2 timerfd_* ppoll pselect6 inotify_* flock ftruncate fallocate utimensat statfs fstatfs prlimit64 sched_*affinity sched_yield nanosleep clock_nanosleep getrandom` |
| Translated | `read pread64` (retry after giving back SMC-held pages: the kernel returns `EFAULT` there instead of faulting) · `open creat openat` (flags, virtual files) · `fstat stat lstat newfstatat` (`stat` 128→144) · `readlink readlinkat` (`/proc/self/exe`, RootFS prefix) · `getcwd` · `fcntl` (`F_GETFL/F_SETFL`) · `pipe dup2 poll epoll_create eventfd inotify_init getpgrp time` · `epoll_ctl epoll_wait epoll_pwait` (12↔16 B) · `uname` · `mmap munmap mprotect mremap brk` (§2.3; `mprotect` inside `Cache::begin_protect`/`end_protect`, `munmap`, fixed `mmap`, `mremap` and `brk` shrink through `Cache::release_pages`, so a W^X JIT's RW → patch → RX cycle drops stale translations) · `rt_sigaction rt_sigprocmask sigaltstack` (stored; host-owned SEGV/BUS/ILL/FPE/TRAP never blocked; delivery) · `arch_prctl` (FS/GS) · `set_tid_address set_robust_list get_robust_list` · `rseq` (`ENOSYS`) · `clone3` (§6.7) · `exit exit_group` · `clone fork vfork` · `execve` |
| Everything else | `-ENOSYS`, visible with `--strace` |

### 6.4 Threads, processes, `execve`

| Call | Implementation |
|---|---|
| `clone(CLONE_VM\|CLONE_THREAD)` | a host thread (`std::thread`, 8 MiB) attaches to the shared `Cache`, starts after the `syscall` with `rax = 0`, `rsp = newsp`, FS = `tls` (`CLONE_SETTLS`), the parent's signal mask and no alternate stack; `PARENT_SETTID`/`CHILD_SETTID` written before it runs; `CHILD_CLEARTID` emulated at its `exit` |
| `fork`, `vfork`, other `clone` | host `fork()`; the child continues in the same loop on `newsp` with `CLONE_SETTLS`/`CHILD_SETTID`/`CHILD_CLEARTID` applied. With `CLONE_VFORK` (glibc `posix_spawn`) the parent waits, as Linux does, until the child execs or exits (a close-on-exec pipe end in the child). Memory isn't shared, so `posix_spawn`'s in-memory error word stays 0 and an exec failure shows as the child's exit 127 |
| `execve` x86 ELF / `#!` | `execve("/proc/self/exe", ["armor-linux", --rootfs…, --strace, --argv0 A0, --, path, args…])`; scripts as `binfmt_script` (`interp [arg] path argv[1..]`). FEX passes its own fd instead (`FEXInterpreter.cpp:374-394`, `FEX_EXECVEFD`) |
| `execve` aarch64 ELF | runs directly |
| `exit` on the main thread | host `SYS_exit` (the group lives while other threads run) |

### 6.5 Host-emulated instructions

`emulate.rs`: valid x86 instructions `armor-core` doesn't translate for Linux guests. A region ends before an unsupported instruction, so the next dispatch stops with `Stop::Translate` exactly at it; the run loop reads its bytes, emulates it on `CpuState`, steps over it and continues (one failed compile per execution, fine for rare ones).

`armor-core` translates Wine's x86-64 `mov r/m, Sreg` (CS 0x33, SS 0x2b, others 0), `mov DS/ES/SS, r/m` and `iretq` itself when `Options::linux_syscall` is on (armor-linux always sets it), so no host emulation is needed for them; `core_translates_wines_x64_segment_ops` checks the core keeps translating Wine's byte sequences with the option and refusing them without. What's left:

| Instruction | Who | Emulation |
|---|---|---|
| i386 `mov %ax, %gs` / `%fs` (`8E`), `mov %gs, r/m` (`8C`), absolute `disp32` operands | glibc i386 loads its TLS selector after `set_thread_area`; i386 Wine loads `%fs` for its TEB | `try_emulate32`: the selector picks a GDT TLS slot (12–14, `idx*8+3`) of the thread's table; FS/GS base = the slot base; reads give CS 0x23, DS/ES/SS 0x2b, FS/GS the loaded selector. `armor-core` itself answers `mov %fs/%gs, r` with WoW64's 0x53 / 0x2b, so: `set_thread_area` entry 10 (0x53) is backed by a free TLS slot (`Tls::fs_alias`, Wine's TEB), and loading 0x2b into `%gs` keeps the thread's real GS (code restoring a `%gs` it saved through the core) |
| i386 `iret` (`CF`) | Wine's i386 syscall dispatcher returns to user code with it | pops EIP, CS, EFLAGS (same privilege; user-writable flags) |

### 6.6 i386 guests

| Piece | How |
|---|---|
| Mode | an `ELFCLASS32` + `EM_386` main image runs in `Mode::X86` with `linux_syscall`; `Reason::LinuxInt80` / `LinuxSysenter` end the region, `rip` = next. Guest ESP lives in `gpr[X86_ESP]`; `gpr[4]` is a 256 KiB host stack per thread for the glue (as `armor-wow64` does) |
| Address space | `[0x1_0000, 0xffff_e000)`: stack top `0xffff_e000`, PIE base `0x5655_5000`, `brk` 1 GiB, every `mmap` top-down below the stack gap; `MAP_32BIT`/`MAP_ABOVE4G` are ignored like the kernel's compat path |
| Loader | 4-byte stack words, `"i686"` platform, `AT_SYSINFO`, the 32-bit vDSO (§3.1); `ld-linux.so.2` through the RootFS |
| Gates | `int 0x80`: `eax` = number, `ebx ecx edx esi edi ebp`. `sysenter` (a guest's own; Armor's `__kernel_vsyscall` uses `int 0x80`): the same, with the 6th argument at `[ebp]`, and it returns through the vDSO landing pad as Linux does (`pop ebp; pop edx; pop ecx; ret`), never to the instruction after it. The result goes to `eax` (32-bit) |
| Table | `abi/i386.rs` `nr::*` (FEX's x32 table agrees on all 189 shared numbers) |
| Same as x86-64 | `SAME_AS_X64` (137 calls, with `seccomp` and `ptrace`, which read their structs by the guest's bitness): identical after zero-extending the arguments (fd/flag/size calls, `*at` paths, `statx`, `getrandom`, `*_time64` calls, which take 64-bit structs, …). They run through the x86-64 translator. Never a call with a `siginfo_t` (its compat union starts at 12) |
| Translated (`linux/syscall32.rs`) | `stat64 lstat64 fstat64 fstatat64` (96 B) · `_llseek lseek` · `mmap2` (page offset) and old `mmap` (arg block) · `readv writev` (8-byte iovecs) · `pread64 pwrite64 truncate64 ftruncate64 fallocate` (register pairs) · `set_thread_area get_thread_area` (GDT slots 12–14, `user_desc`) · `set_robust_list` (12-byte head) · `clone` (i386 argument order, `CLONE_SETTLS` = a `user_desc`), `clone3`, `fork vfork execve` (32-bit `argv`/`envp`) · `waitpid wait4 waitid` (i386 `rusage`, compat `siginfo`) · `rt_sigaction` (20-byte `sigaction`) `sigaltstack rt_sigreturn sigreturn rt_sigtimedwait(_time64)` · `gettimeofday time clock_gettime clock_getres nanosleep clock_nanosleep futex` (32-bit `timespec`) · `ugetrlimit` · `fcntl fcntl64` (`flock`/`flock64` locks) · `_newselect pselect6(_time64) ppoll` · `socketcall` (demultiplexed) · `sendmsg recvmsg` (`msghdr`/`cmsghdr`) · `statfs(64) fstatfs(64) sysinfo times getitimer setitimer utimensat` |
| Refused | `getdents` (old dirent), `modify_ldt`, `rt_sigqueueinfo` (`ENOSYS`); `arch_prctl` (`EINVAL`, as on i386); SysV IPC (`ipc` and the direct calls: i386 `*_ds` structs) and everything else unlisted: `ENOSYS` with `--strace` |
| Signals | `signal::build32`: the kernel's `rt_sigframe_ia32` (`pretcode`, `sig`, `&info`, `&uc`, compat `siginfo`, `ucontext_ia32`, `retcode` `mov $173, %eax; int $0x80`), `esp` ≡ 12 (mod 16) at entry, `eax`/`edx`/`ecx` = signo/info/uc for `regparm(3)` handlers. `rt_sigreturn` and `sigreturn` (`esp - 8`, glibc's `__restore` for non-`SA_SIGINFO` handlers) restore GPRs, EIP, EFLAGS, `%gs` and the mask. Armor builds rt frames only. FP state: the frame's `fpstate` points at a `_fpstate_32` above it (`get_sigframe`'s place, FXSAVE part 64-byte aligned): the FSAVE view (cw, sw, full tag word from `twd_fxsr_to_i387`, ST(0..7) as 10-byte values, magic 0 = FXSR) then FXSAVE with MXCSR and XMM0–7; the handler starts with a clean FPU (FCW 0x37f, MXCSR 0x1f80, XMM 0); `sigreturn` loads the FXSAVE part, then the FSAVE view's x87 words and registers on top (`convert_to_fxsr`: a handler that edits the FSAVE view wins). XMM8–15 and the YMM upper halves aren't part of an i386 context and are left alone; no XSAVE extension (`uc_flags` without `FP_XSTATE`) |
| Threads | `clone` with `CLONE_SETTLS` fills a GDT slot in the child's table; children inherit the table and selectors. glibc fills `user_desc.entry_number` from `mov %gs, r >> 3`, and `armor-core` answers selector reads with WoW64's flat constants (GS reads 0x2b), so entry 5 means the thread's loaded GS slot (`clone_tls_entry`) until the core reports Linux selectors |
| Memory calls | i386 `mmap2`/`mmap`/`mprotect`/`munmap`/`brk` refresh `LinuxHost`'s cached host map like the x86-64 ones (the shared `Process::mmap`/`munmap`/`mprotect` update it in place, `invalidate_after` drops it for the rest); without it new code pages were never write-protected and self-modifying code ran stale |

### 6.7 `clone3` (x86-64 and i386)

`CloneArgs::from_clone3` reads `struct clone_args` (`CLONE_ARGS_SIZE_VER0` 64 … 88 bytes; smaller → `EINVAL`, a larger one with non-zero tail bytes → `E2BIG`), takes `newsp = stack + stack_size`, and then runs the same path as `clone`. `CLONE_PIDFD`, `CLONE_INTO_CGROUP` and `set_tid` give `ENOSYS`, so glibc falls back to `clone`; `CLONE_CLEAR_SIGHAND` resets every handled signal of the new process to `SIG_DFL` (ignored ones stay ignored, `flush_signal_handlers`), guest table and host disposition; with `CLONE_SIGHAND` it is `EINVAL`, and the bit never reaches a host `clone`. glibc ≥ 2.34 creates every pthread with `clone3`: `t4_pthread` covers the thread form live, `t10_sud.c` the fork form.

### 6.8 Syscall User Dispatch (`PR_SET_SYSCALL_USER_DISPATCH`)

Wine and Proton turn it on so Windows code's direct `syscall`s raise `SIGSYS`. Armor keeps the state per thread (`signal::Sud`) and checks it at the x86-64 `Reason::Syscall` entry, before the call runs, in the kernel's order:

| Step | Rule (`kernel/entry/syscall_user_dispatch.c`) |
|---|---|
| `on_dispatch` | the first syscall after a dispatched `SIGSYS` (the handler's `rt_sigreturn`) always runs |
| Exempt range | return address in `[offset, offset + len)` → runs |
| Selector | none (NULL) → blocks; byte 0 → runs; 1 → blocks; other → `SIGSYS` kills; unreadable → `SIGSEGV` kills |
| Block | `SIGSYS` through the guest frame: `si_code` 2 (`SYS_USER_DISPATCH`), `si_call_addr` = return address, `si_syscall`, `si_arch` `AUDIT_ARCH_X86_64`; `rax` still the number, `rip` after the `syscall`; the handler's `rax` becomes the result |
| `prctl` | `ON` needs `offset + len` not to wrap; `OFF` needs zero arguments; not inherited by threads or forks |

i386 guests go through the same check at `int 0x80` and `sysenter` (the kernel checks every syscall entry), with `si_arch` `AUDIT_ARCH_I386`; a blocked `sysenter` returns through the vDSO landing pad before the `SIGSYS` frame is built. Like Linux, the return address of a call through `__kernel_vsyscall` is inside the vDSO, so glibc's own calls are blocked too unless the selector allows them or the range covers the vDSO.

### 6.9 Guest `/proc/self/smaps`, `smaps_rollup`, `status`

`procfs.rs` renders them from the guest map table (§2.5) and the host's own `smaps`: each guest mapping gets the counters (`Rss`, `Pss`, `Private_*`, `Swap`, …) of the host ranges under it, prorated where a host range only partly overlaps, in the kernel's format (`%-16s%8lu kB`, `THPeligible`, `VmFlags` from the guest protection and flags). `smaps_rollup` sums them under `[rollup]`. `status` is the host's with the guest's `Name`, `VmPeak`/`VmSize` from guest mappings and `Seccomp`/`Seccomp_filters` from the guest's filters; `TracerPid` stays the host's, since a guest tracer traces through the host's ptrace (§6.11). Served for `/proc/self`, `/proc/thread-self` and `/proc/<ourpid>`; other `/proc` files stay the host's.

### 6.10 Guest seccomp (`seccomp.rs`)

A guest filter is classic BPF over the x86 `seccomp_data` (x86 numbers, `AUDIT_ARCH_X86_64`/`AUDIT_ARCH_I386`). Installed on the host it would filter Armor's own syscalls, so Armor runs it at each guest syscall, after SUD and a tracer's entry stop (`syscall_trace_enter`'s order).

| Piece | How (`kernel/seccomp.c`) |
|---|---|
| Install | `seccomp(SET_MODE_FILTER)` and `prctl(PR_SET_SECCOMP, 2)`; `sock_fprog` read by the guest's bitness (16 or 8 bytes); needs `no_new_privs` or root (`EACCES`); `seccomp_check_filter` rules: aligned `LD\|W\|ABS` inside the 64-byte data, no `IND`/`H`/`B` loads, jumps in range, `M[0..15]`, no constant division by 0, final `RET`; `LD\|W\|LEN` becomes an immediate 64; at most 4096 instructions per filter and 32 768 over the list |
| Run | every filter in the list, newest first; the lowest `ACTION_ONLY` (as `s32`) wins, ties to the newest |
| Actions | `ALLOW`, `LOG` run; `ERRNO` skips the call (data capped at 4095); `TRAP` skips it and delivers `SIGSYS` (`si_code` `SYS_SECCOMP`, `si_errno` = data, `call_addr`, `syscall`, `arch`; `rax` keeps the number, the handler's `rax` is the result); `KILL_THREAD` ends the thread (the process when it is the last); `KILL_PROCESS` and unknown actions kill with `SIGSYS`; `TRACE`, `USER_NOTIF` → `ENOSYS` (no listener) |
| Strict mode | `SET_MODE_STRICT` / `PR_SET_SECCOMP, 1`: only `read write exit rt_sigreturn` (i386 `read write exit sigreturn`), else `SIGKILL` |
| Lists | per thread (`ThreadCtx.seccomp`, shared `Arc` nodes like the kernel's); new threads and forks inherit; `TSYNC` publishes the caller's list, which every thread adopts at its next syscall; `execve` passes the list to the new Armor on an fd (`--seccomp-fd`, `seccomp::serialize`), so filters survive exec; a native (aarch64) exec drops them |
| Queries | `PR_GET_SECCOMP`; `SECCOMP_GET_ACTION_AVAIL`; `SECCOMP_GET_NOTIF_SIZES`; `/proc/self/status` `Seccomp`/`Seccomp_filters` |
| Unsupported | `NEW_LISTENER` (`EINVAL`); `TSYNC` doesn't check the other threads' lists are ancestors; precompiling the code a `SIGSYS` handler resumes at (a speed step) |

### 6.11 Guest `ptrace` (`ptrace.rs`, `linux/ptrace.rs`)

A guest tracer and its tracee are both Armor processes, and the host kernel's ptrace stays the base: attach, `TRACEME`, stops, signals, `PEEKDATA`/`POKEDATA` (guest addresses are host addresses), events. Armor fixes what the host can't know: the tracee's x86 registers, x86 syscall and exec stops, and its own signals.

| Piece | How |
|---|---|
| Register page | each Armor maps a 128 KiB page at `PAGE_ADDR` (2^47 + 2^39, Armor's half of a 48-bit host): a 4 KiB header (magic `ARMORPT2`, the guest exe path, a flush range), then 248 slots of 512 bytes, one per guest thread (tid, flags, control word, marker, x86-64 `user_regs_struct`, `CpuState` address, a guest signal). At every guest syscall the thread writes its registers there (`orig_rax` = number, `rax` = `-ENOSYS`, as Linux shows at entry). The tracer reads and writes slots with `process_vm_readv`/`writev` (it remembers each tracee's slot and finds a new one with one vectored read of the tid words); a written slot is marked dirty and loaded before the tracee goes on |
| Dumpable | `process_vm_readv`/`writev` need the tracee's host process dumpable, where Linux's `GETREGS`/`PTRACE_SYSCALL` don't. An Armor that calls `PTRACE_TRACEME` makes its host process dumpable, and `PR_SET_DUMPABLE 0` leaves the host dumpable while a tracer is attached (`TracerPid`); `PR_GET_DUMPABLE` returns the guest's own value. The child EAC's launcher forks is non-dumpable when it calls `TRACEME` |
| `/proc/<pid>/exe` | another Armor process's link reads as its guest exe (from its page header; `open`/`stat` follow it to that file), as for an x86 process; non-Armor processes keep the host's |
| Code a tracer writes | `POKETEXT`/`POKEDATA` and the guest's `process_vm_writev` into an Armor process widen a flush range in its header; the tracee drops those translations (`Cache::flush_icache_range`) after each of its stops and at each syscall entry, so breakpoints and restored bytes run as written |
| Guest signal stops | a guest signal from a guest instruction (`int3`, `ud2`, a fault: the run loop's `Stop::Fault`) on a thread a tracer has resumed raises its signal-delivery stop itself (`marker::SIGNAL`): the tracer sees `WSTOPSIG` = the signal, `orig_rax` -1, `GETSIGINFO` the guest's code and address, and the signal it resumes with (0, the same, another) is what gets delivered |
| Views | `GETREGS`/`SETREGS`, `PEEKUSER`/`POKEUSER` in the **tracer's** ABI (27 × 8 or 17 × 4, each i386 slot the low half; `orig_eax` sign-extends); `GETREGSET`/`SETREGSET NT_PRSTATUS` in the **tracee's** (`task_user_regset_view(child)`: a 32-bit tracer of a 64-bit tracee gets 216 bytes), the iovec in the tracer's word size |
| FP registers | each slot also holds the address and size of the thread's `CpuState`; while the tracee is stopped the tracer reads it (`process_vm_readv`, only when the size matches its own Armor's) and writes it back. `GETFPREGS`/`SETFPREGS`: FXSAVE (x86-64 tracer) or the FSAVE `user_i387_struct` (i386 tracer); `GETFPXREGS`/`SETFPXREGS` (i386): FXSAVE with XMM0–7; regsets in the tracee's view: `NT_PRFPREG` (512 or 108 bytes), `NT_PRXFPREG` (i386), `NT_X86_XSTATE` (x86-64, read-only use: FXSAVE + XSAVE header + YMM_Hi128) |
| `PTRACE_GET_SYSCALL_INFO` | `struct ptrace_syscall_info` from the slot's registers: `ENTRY` at a syscall-entry stop (`nr`, six arguments of the tracee's ABI; returns 80), `EXIT` at an exit stop (`rval` sign-extended for i386, `is_error`; returns 33), `NONE` at other stops (returns 24); `arch`, `instruction_pointer`, `stack_pointer` always; at most `addr` bytes are written |
| Words | `PEEKDATA`/`PEEKTEXT` give an i386 tracer 4 bytes; `POKE*` read-modify-write the host's 8-byte word |
| Armor's own stops | a traced Armor stops on the host for its SMC `SIGSEGV` and unaligned-atomic `SIGBUS` (kernel `si_code` > 0). The tracer's `wait4`/`waitpid`/`waitid` resume those with the same signal and wait again . This is only done for tracees whose register page is mapped; native tracees are left alone |
| Syscall stops | `PTRACE_SYSCALL` sets the slot's control bit and continues the host tracee; at the next guest syscall entry (and its exit, if the entry stopped and the tracer used `PTRACE_SYSCALL` again) the tracee publishes its registers with a marker and raises `SIGTRAP` on itself. The tracer reports `SIGTRAP` (`\| 0x80` with `TRACESYSGOOD`), synthesizes `GETSIGINFO`, never delivers that `SIGTRAP`, and lets the tracer change the call (`orig_rax`; -1 skips it with `rax` as the result) or the result |
| Exec stop | at the host's exec stop of a tracee running the same Armor binary (`/proc/<pid>/exe`), the tracer pokes `ARMOR_PTRACE_EXEC_STOP` in the new image (at its `AT_ENTRY` offset), keeps the event message and resumes it silently; the new image raises the stop before its first guest instruction with Linux's state there (entry, stack, `orig_rax` = `execve`, the rest 0). The tracer reports `SIGTRAP \| PTRACE_EVENT_EXEC << 8` with `TRACEEXEC`, else a plain `SIGTRAP`; a restart signal at that stop is dropped (EAC resumes it with `SIGTRAP`); `PTRACE_SYSCALL` from it gives `execve`'s exit stop |
| Passed through | `TRACEME ATTACH SEIZE DETACH KILL INTERRUPT LISTEN SETOPTIONS GETEVENTMSG SETSIGINFO` (64-bit); `GETSIGINFO` in compat layout for an i386 tracer |
| Unsupported | `SINGLESTEP`, `SYSEMU` (`EIO`); `PTRACE_SYSCALL_INFO_SECCOMP` (no `RET_TRACE` stops); debug registers; FP writes go to the tracee's `CpuState` directly (no dirty flag like GPRs); SUD/seccomp `SIGSYS` don't stop for a tracer; code poked while the tracee runs or sits in a host stop (`raise(SIGSTOP)`) is dropped at its next syscall entry or stop, not at once; `/proc/<pid>/maps` of another Armor process is the host's (guest code shows `r--p`); a guest's `raise(SIGSTOP)` shows `rax` = `-ENOSYS` instead of 0; tracees of other host processes than Armor see no x86 registers |

### 6.12 GPU ioctls: KGSL, dma-buf, sync_file (Turnip on Adreno)

Without Vulkan thunks, a RootFS can ship x86-64 and i386 Mesa Turnip (`freedreno_icd.x86_64.json`, `freedreno_icd.i686.json`) talking to `/dev/kgsl-3d0` directly. That needs the guest's `ioctl`s to reach KGSL correctly.

| Guest | KGSL / dma-buf / sync_file / dma-heap | Why |
|---|---|---|
| x86-64 | pass (`PASS` table) | x86-64 and aarch64 are both LP64 with the same alignment, so every struct and `_IOC` request number is the same |
| i386 | `abi/kgsl.rs` | a 64-bit host process calls KGSL's native (64-bit) path: the kernel's compat path is for aarch32 tasks. Upstream FEX passes unknown x32 ioctl types (KGSL's 0x09) through raw too (`Source/Tools/LinuxEmulation/LinuxSyscalls/x32/IoctlEmulation.cpp:39-44`, dispatch by `_IOC_TYPE` at `ioctl32`) |

The 17 ioctls Turnip's KGSL backend issues (`src/freedreno/vulkan/tu_knl_kgsl.cc`, structs from its `msm_kgsl.h`):

| Kind | ioctls | i386 handling |
|---|---|---|
| `long`/pointer/`size_t` fields | `DEVICE_GETPROPERTY` (12 vs 24 bytes; `KGSL_PROP_DEVICE_INFO`'s `kgsl_devinfo` 24 vs 40), `TIMESTAMP_EVENT` (20 vs 32), `GPUMEM_ALLOC_ID` (28 vs 48), `GPUMEM_GET_INFO` (40 vs 72) | converted |
| same fields, i386's 4-byte `u64` alignment changes the tail padding | `GPUOBJ_FREE` (28 vs 32), `GPUOBJ_INFO` (44 vs 48) | 64-bit request number, padded struct |
| equal | `WAITTIMESTAMP_CTXTID`, `DRAWCTXT_CREATE`/`DESTROY`, `READTIMESTAMP_CTXTID`, `GPUMEM_FREE_ID`, `GPUOBJ_ALLOC`/`IMPORT`, `GPU_COMMAND`, `GPUMEM_BIND_RANGES`, `GPU_AUX_COMMAND`, `READ_CALIBRATED_TIMESTAMPS` | pass. `GPU_COMMAND`'s object/syncpoint lists carry their element size and KGSL copies each element by it, so i386's 20-byte `kgsl_command_syncpoint` (24 on 64-bit) needs nothing |

The other buffer and fence ioctls are equal on both sides and pass: `dma_buf_sync`, the `sync_file` merge and info calls, and `DMA_HEAP_IOCTL_ALLOC`. `DMA_BUF_SET_NAME` (a `char *` in the request size) differs, but Turnip doesn't use it.

`mmap` of the KGSL fd (`id << 12` offsets) goes through `mmap2`'s page offset. The i386 views of `GPUMEM_ALLOC_ID`/`GET_INFO` hold `unsigned long gpuaddr`, so GPU addresses KGSL hands a 64-bit process above 4 GiB truncate there. Turnip allocates with `GPUOBJ_ALLOC` and reads `GPUOBJ_INFO`, whose `u64` addresses are whole. Unit-tested: request numbers both ways and each conversion. Not tested on Adreno hardware.

## 7. `LinuxHost`

| `Host` method | Linux |
|---|---|
| `features` | `AT_HWCAP` ATOMICS/USCAT/LRCPC/ILRCPC/FLAGM, `AT_HWCAP2` FLAGM2/AFP/LRCPC3 |
| `code_mem` | one RWX anonymous `MAP_NORESERVE` mapping at `CODE_CACHE_HINT` (NOREPLACE), else anywhere; `exec == write`. A memfd dual map is the fallback if SELinux denies `execmem` in the container |
| `write_code` | 4/8-byte aligned patches as release atomics, else `memcpy` |
| `flush_icache` | `dc cvau` (skipped if CTR_EL0.IDC) · `dsb ish` · `ic ivau` (skipped if DIC) · `dsb ish` · `isb` |
| `barrier_mode` / `process_barrier` | `membarrier(REGISTER_PRIVATE_EXPEDITED)` at start → `Membarrier` + `PRIVATE_EXPEDITED`; else `Fence` |
| `alloc` / `protect` / `query` | `mmap` / `mprotect` / a cached parse of `/proc/self/maps`: `protect` (the SMC hot path) and guest `mmap`/`munmap`/`mprotect` update it in place (`host_maps_changed`, splicing only the entries they touch; since 2026-12-14). `mremap`/`brk`/`shm*`, a failed `mprotect` or `MAP_FIXED` and Armor's own allocations invalidate it; lookups binary-search. `ARMOR_MAPS_CHECK=1` rereads `/proc/self/maps` after each in-place update and aborts on a difference within a page of the range (`ARMOR_MAPS_CHECK=1 tools/docker-smoke.sh`). Rereading the file per query made Wine processes (thousands of mappings) crawl |
| `now_ns`, `yield_now`, `log`, `env` | `CLOCK_MONOTONIC`, `sched_yield`, stderr, `std::env` |
| `doorbell` | guest signal delivery at a region boundary (§8) |
| `cache_read` / `cache_write_atomic` | `.armorcache` files in `ARMOR_LINUX_CACHE` (§7.1) |
| `SIGSEGV`/`SIGBUS` (`linux/fault.rs`) | `SA_SIGINFO\|SA_ONSTACK`; every guest thread gets a 64 KiB `sigaltstack` (translated code runs with SP = guest RSP). First, a fault in `mem`'s guest copy loop (syscall arguments, code fetch, the SUD selector byte: plain loads/stores since 2026-12-14, no `process_vm_readv` per access) resumes at its fixup and the syscall gets `EFAULT`; addresses at or above 2^48 (incl. top-byte-tagged ones) are `EFAULT` without an access. Then steps from `signal::host_fault_steps`: `SIGSEGV` → SMC write fault (`Cache::on_write_fault`) → recovery stub in the code cache (exact state, `Reason::Access`, the guest's `SIGSEGV`) or the default action outside it; `SIGBUS` → unaligned LSE2 emulation (`armor_runtime::unaligned`, `Cache::mark_unaligned`, resume at `pc + 4`) → recovery stub, **never the SMC step**. A fault repeating 50 000 times at one PC is logged once ("fault storm") |

### 7.1 ELF disk cache (`ARMOR_LINUX_CACHE=DIR`)

`armor-runtime`'s `.armorcache` needs nothing new: it keys a file on a `PeIdentity` + the module's executable ranges given to `Cache::add_pe_hints`, and reads/writes through `Host::cache_read`/`cache_write_atomic`. `linux/diskcache.rs` registers every private, executable, non-writable file mapping (the program's and `ld.so`'s text from the loader, each library's text from guest `mmap`) with an identity from the file (device, inode, size, mtime, offset, length, tagged so it never meets a PE key) and its load address; `LinuxHost` stores the files in `DIR` (write to a temp, rename). A private file mapping that `mprotect` turns RX (Wine maps PE images RW, relocates, then protects each section; ELF text relocations do the same) is registered then too (since 2026-12-14). Its bytes may differ from the file's, so its identity hashes the bytes (CRC32C per 64 KiB) with the file, offset, length and address: different bytes never share a file (`t16_rxcache`: warm compiles 2000 → 2, a re-patched mapping recompiles). Modules are dropped on `munmap`, `mremap`, a fixed `mmap` over them, or `mprotect` adding `PROT_WRITE`. Caches are saved at `exit_group`, before `execve` and before a fatal signal. Off by default; live: 98.7 % of regions load from disk on a warm `/bin/true` (67 → 9 ms), `ls -la` of a large directory 154 → 23 ms, `wineboot --init` 10.9 → 6.4 s, `cmd.exe` 1.20 → 0.65 s. The runtime keeps rewriting `ld.so`'s file on warm runs: regions it loads and later splits for unaligned atomics are invalidated and saved again (a runtime-side follow-up). Turn on by default once a device run confirms the gains.

## 8. Signals

| Piece | How |
|---|---|
| Guest actions | `rt_sigaction` stores the guest's `struct sigaction` per process; the host gets Armor's handler for handled signals (`SA_SIGINFO\|SA_ONSTACK`, all signals blocked while it runs, **no** `SA_RESTART` so blocking syscalls return `EINTR`), `SIG_DFL`/`SIG_IGN` otherwise. `SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE`/`SIGTRAP` stay Armor's on the host (`HOST_OWNED`) |
| Masks | `ThreadCtx.sigmask` is the guest's; the host thread mirrors it minus `HOST_OWNED`. New threads inherit it; a re-executed Armor takes the inherited host mask and `SIG_IGN` dispositions as the guest's (Linux keeps both across `execve`) |
| Host signal arrives | Armor's handler copies `siginfo`, sets the thread's pending bit and rings the thread's doorbell (`W_POLL`). Delivery happens with exact state: (1) at the next region entry via `Host::doorbell` (in-region loops poll every 64 iterations), (2) after every syscall, (3) after `rt_sigprocmask`/`rt_sigreturn` unblock it |
| Guest fault | `Stop::Fault` → `SIGSEGV` (`Access`, `si_addr` = `W_FAULT_ADDR`, trapno 14; `#GP` → `SI_KERNEL`, trapno 13), `SIGFPE` (`#DE` `FPE_INTDIV`, `INTO` `FPE_INTOVF`, `#XM` by MXCSR flag), `SIGILL` (`#UD`, `ILL_ILLOPN`), `SIGTRAP` (`int3`, RIP after it). Blocked or ignored → the process dies of it (`force_sig`) |
| Frame | `get_sigframe`: red zone (128) or the alternate stack top (`SA_ONSTACK`, not already on it), FP area 64-aligned, frame with `rsp + 8 ≡ 0 (16)`. `pretcode` = `sa_restorer`; `uc_flags` = `FP_XSTATE\|SIGCONTEXT_SS\|STRICT_RESTORE_SS`; `uc_stack` = altstack with `SS_ONSTACK`/`SS_DISABLE`; `sigcontext` GPRs, RIP, RFLAGS (`rflags_image`), `cs`/`ss`, `err`, `trapno`, `oldmask`, `cr2`, `fpstate`; FXSAVE (FCW, FSW, abridged tag, MXCSR, ST0–7 as binary80, XMM0–15) + XSAVE header + YMM upper halves |
| Handler entry | `rdi` = signo, `rsi` = &info, `rdx` = &uc, `rax` = 0, `rsp` = frame, DF/TF clear, FP state reset to init (FCW 0x37f, MXCSR 0x1f80, XMM/YMM 0), mask = old \| `sa_mask` \| signo (not with `SA_NODEFER`); `SA_RESETHAND` reverts the action; the interrupted exit site is never linked to the handler (`exit_site = 0`) |
| `rt_sigreturn` | `uc` at `rsp`: GPRs, RIP, the user RFLAGS bits (CF PF AF ZF SF DF OF, AC/TF), the FP area at `sigcontext.fpstate` (YMM only with the XSAVE magic), the mask, the alternate stack; returns the restored `rax` |
| `SA_RESTART` | a syscall interrupted (`-EINTR`) by a handler with `SA_RESTART` is rewound (`rip -= 2`, `rax` = number) and runs again after the handler, except the calls Linux never restarts (`poll`, `select`, `epoll_wait`, `nanosleep`, `rt_sigsuspend`, `rt_sigtimedwait`, SysV IPC waits, …: `signal::restartable`) |
| i386 | §6.6: `rt_sigframe_ia32` with `_fpstate_32`, compat `siginfo`, `sigreturn` |
| `SIGSYS` | Syscall User Dispatch (§6.8), seccomp `RET_TRAP` (§6.10) |
| Others | `sigaltstack` (`SS_DISABLE`, `SS_ONSTACK`, `SS_AUTODISARM` accepted, `EPERM` while on it, `MINSIGSTKSZ` 2048), `rt_sigsuspend`/`pause` (the frame keeps the pre-suspend mask), `rt_sigpending`, `rt_sigtimedwait`/`rt_sigqueueinfo`/`rt_tgsigqueueinfo`/`signalfd`/`signalfd4` (pass) |

Unsupported: `SIGSTOP`/job-control fidelity, real-time signal queueing (one pending instance per signal, like standard signals), `SA_SIGINFO` details for signals from `sigqueue` beyond the copied `siginfo`, delivery while a thread sits in Armor's compiler (it waits for the next boundary).

## 9. Verification

`crates/armor-linux/tools/docker-smoke.sh` builds the guests in `crates/armor-linux/guest/*.c` with an x86-64 cross compiler in one arm64 Linux container (`--memory 4g --cpus 4`, 48-bit VA, image `armor-qemu-oracle`) and runs every check from scratch; `tools/gate-full.sh` runs it with `ARMOR_MAPS_CHECK=1`. It checks:

| Milestone | Guest | Result |
|---|---|---|
| Raw syscalls | `t1_raw` (non-PIE `0x400000`, `write` + `exit_group(7)`) | ✅ prints, exits 7 |
| Static glibc | `t2_static` (non-PIE): `printf`, `malloc`/`sbrk`, 64 MiB `malloc` (`mmap`), `mmap` < 2^47, `MAP_32BIT` in `[1, 2) GiB`, `open`/`fstat`/`read` of `/proc/self/exe`, `readlink` (guest path, not Armor), `O_DIRECTORY` on a file fails, `uname` = `x86_64`, `clock_gettime`, `getpid` = `gettid` | ✅ PASS |
| Static-PIE glibc | `t2_spie` at `0x5555_5555_4000` | ✅ PASS |
| Dynamic glibc | `t2_dyn` through `ld-linux-x86-64.so.2` from `--rootfs` | ✅ PASS |
| Dynamic: dlopen, epoll, fork + execve | `t3_dyn`: `dlopen("libm.so.6")` + `dlsym(cos)`, `stat`, `pipe` + `epoll_ctl`/`epoll_wait` (12-byte events), `fork` + `execv("/bin/echo")` (re-exec of Armor) + `waitpid` | ✅ PASS |
| Debian amd64 binaries | `/bin/echo`, `/bin/ls -la`, `/bin/sh -c '… $((6*7)); uname -m'` (dash, pipelines, fork/exec) | ✅ |
| Coreutils sweep | 20 commands (`sha256sum`/`md5sum`/`cksum` of 20 MB, `sha512sum`, `sort`, `wc`, `stat`, `date`, `seq`, `expr`, `factor`, `base64`, `env -i`, a 10-fork `dash` loop, `ls -R`, `id`, `tr`, `du`, `split`, a 3-stage pipe) vs the container's arm64 coreutils 9.7 | ✅ 20/20 byte-identical output and exit codes |
| pthreads | `t4_static`, `t4_dyn`: 4 threads, condvar start, 800 000 mutex-guarded adds, `__thread` counters (FS via `arch_prctl`), join values | ✅ PASS |
| SMC | `t5_smc`: RWX page rewritten and called 1 000 times with data on the same page; W^X `RX → RW → patch → RX` | ✅ PASS |
| Repeat | `t2_dyn t3_dyn t4_static t4_dyn t5_smc` × 10 | ✅ 50/50 |
| Compute | `t6_bench` (integer FNV, float dot, integer vector loop), checksums equal | Armor **0.143 s** · native arm64 0.139 s · qemu-x86_64 0.692 s; `ARMOR_TSO=strict` 0.148 s |

Four checkouts on two filesystems built `cmp`-identical binaries: `build.sh` uses physical paths (`pwd -P`, since cargo hands rustc canonical paths such as macOS's `/private/tmp`) and `tools/repro-rustc.sh` strips them.

## 10. Sources

| Topic | Where |
|---|---|
| x86 numbers, structs | Linux `arch/x86/entry/syscalls/syscall_64.tbl`, `arch/x86/include/uapi/asm/{stat,sigcontext,mman,prctl}.h`, `include/uapi/linux/eventpoll.h` |
| aarch64 structs, flags | `include/uapi/asm-generic/{stat,fcntl,mman-common}.h`, `arch/arm64/include/uapi/asm/{fcntl,hwcap}.h` |
| Loader, stack | `fs/binfmt_elf.c` (`load_elf_binary`, `create_elf_tables`), `fs/binfmt_script.c` |
| Signal frame | `arch/x86/kernel/signal.c` (`get_sigframe`), `arch/x86/include/asm/sigframe.h` |
| FEX (study only, no code copied) | `Source/Tools/LinuxEmulation/LinuxSyscalls/Syscalls.h:499-510`; `x64/Types.h:112,193`; `Types.h:56`; `x64/EPoll.cpp:31-45`; `x64/Thread.cpp:248`; `LinuxAllocator.h:10`; `LinuxAllocator.cpp:171`; `FileManagement.cpp:48,234,306`; `SignalDelegator.cpp:391`; `Source/Tools/FEXInterpreter/ELFCodeLoader.h:135-200,636-641`; `FEXInterpreter.cpp:154-160,374-394` |
| i386 | Linux `arch/x86/entry/syscalls/syscall_32.tbl`, `arch/x86/include/asm/{ia32,sigframe}.h`, `arch/x86/kernel/tls.c`, `kernel/entry/syscall_user_dispatch.c`, `fs/proc/task_mmu.c` (smaps); FEX (study only) `LinuxSyscalls/x32/` (number cross-check) |
| seccomp, ptrace | Linux `kernel/seccomp.c`, `net/core/filter.c` (`bpf_check_classic`), `include/uapi/linux/{seccomp,filter,bpf_common,ptrace}.h`, `kernel/ptrace.c`, `arch/x86/kernel/ptrace.c` (`getreg32`/`putreg32`, regset views), `kernel/signal.c` (`ptrace_stop`) |
