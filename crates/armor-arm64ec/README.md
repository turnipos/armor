# armor-arm64ec

`libarm64ecarmor.dll`: Armor as Wine's ARM64EC emulator for x64 Windows programs. A `no_std` Rust `cdylib` for `arm64ec-pc-windows-msvc`: no CRT, `ntdll.dll` its only import, 0 `__chkstk`, byte-reproducible. Design: [docs/runtime.md](../../docs/runtime.md), [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md).

It is its own Cargo workspace (the target needs its own linker setup); the OS-independent parts live in [`pure/`](pure/) and are tested on any host by `tools/gate.sh`.

## Build

```sh
rustup target add arm64ec-pc-windows-msvc       # once
./build.sh                                      # needs a clang that targets arm64ec:
                                                # clang --target=arm64ec-pc-windows-msvc -x c -c /dev/null -o /dev/null
```

| Output | What |
|---|---|
| `out/libarm64ecarmor.dll` (+ `.sha256`) | The drop-in: `default-armor`, no FEX code. `tools/build-armor-dll.sh` checks its exact import table (`ntdll.dll` only) and 0 `__chkstk` |
| `out/armorprobe.dll` | No `default-armor`: `ARMOR_SHIM=armor` or `probe` picks the mode |
| `--proxy`: `out/armorshim.dll`, `out/armorfwd.dll`, `out/libarm64ecarmor-proxy.dll` | Dev builds that statically import `libarm64ecfex.dll` and can forward to it (call counting, A/B against FEX) |

## Install in a Wine prefix

Copy the DLL into the prefix's `system32` and select it (64-bit registry view, unnamed `REG_SZ`):

```sh
cp out/libarm64ecarmor.dll "$WINEPREFIX/drive_c/windows/system32/"
wine reg add 'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d libarm64ecarmor.dll /f /reg:64
```

Wine builds `C:\windows\system32\<value>` in a 64-WCHAR buffer, so the DLL must sit in `system32` and its name must stay short. Switches: [docs/ENVIRONMENT.md](../../docs/ENVIRONMENT.md).

## Layout

| Path | What |
|---|---|
| `src/lib.rs` | Exports, the four DATA code labels (`global_asm!`), mode selection, logging, optional FEX proxy |
| `src/ec.rs` | Simulation loop, EC/x64 boundary, exceptions and contexts, suspend, notifications |
| `src/armor.rs` | `WineHost`, host feature probes, boot self-test |
| `src/syscall.rs`, `src/diskio.rs` | Direct NT syscalls; `.armorcache` file I/O |
| `pure/` | Context layout, CPU answers, access checks, VM query cache, NT paths, `.pdata` helpers |
| `asm/loadcfg.S` | `_load_config_used`, `__chpe_metadata`, `__os_arm64x_*` slots (from mingw-w64, public domain) |
| `build.rs`, `.cargo/config.toml`, `tools/link.sh` | Assemble the load config, link flags, linker wrapper (`/Brepro`, no PDB) |
| `test/ectraffic.c` | x64 program with a known number of x64 ↔ EC crossings per phase (build: `x86_64-w64-mingw32-clang -O2 ectraffic.c -o ectraffic.exe`) |

## What the link needs

| Need | Why |
|---|---|
| `asm/loadcfg.S` on the link line | Defines `_load_config_used`, `__chpe_metadata`, the `__os_arm64x_*` slots and `__icall_helper_arm64ec`; lld fills in the code map, redirection table and x64 export thunks |
| `/NOENTRY /NODEFAULTLIB` | No CRT; Wine never runs an emulator's entry point |
| A linker wrapper that drops `softintrin.lib` | rustc passes it explicitly and `/NODEFAULTLIB` doesn't remove it (`tools/link.sh`) |
| Own `memcpy`/`memmove`/`memset`/`memcmp` | Without a CRT the EC symbols are undefined; volatile byte loops keep LLVM from turning them back into calls |
| `/EXPORT:Name,DATA` for the four code labels | They are `global_asm!` labels, not functions: no entry or export thunk, the address is the code itself |

lld gives every exported Rust function an x64 export thunk (`.hexpthk`) and a redirection entry (`.a64xrm`); Wine resolves them through `arm64ec_redirect_ptr`.

## What Wine accepts

Wine's order: map the emulator and its imports (no `DllMain`), read the four DATA labels, call `ProcessInit`, then 64 `BTCpu64IsProcessorFeaturePresent` queries, then `ThreadInit`.

| Approach | Accepted? |
|---|---|
| Loading another emulator DLL with `LdrLoadDll` inside `ProcessInit` | No: `LdrLoadDll` runs that DLL's `DllMain`, an x64 export thunk, before any emulator exists |
| A static import of another emulator DLL (proxy builds) | Yes: Wine maps it like the emulator itself, imports resolved, no `DllMain` |
| The four code labels as PE forwarders | No: `RtlFindExportedRoutineByName` returns NULL for forwarders, so the first EC → x64 jump goes to 0 |
| The four code labels as `global_asm!` trampolines | Yes |
| Overwriting ntdll's CHPE dispatch slots inside `ProcessInit` | Yes: they are the globals Wine copies into every later module |
| `BTCpu64NotifyNonImageViews` as an exported `ULONG` | Yes; Wine builds with the non-image-view patch ([runtime.md](../../docs/runtime.md)) read it on every map |
| The DLL's own `__os_arm64x_*` slots | Left alone: Wine patches them at map time; indirect calls work during `ProcessInit` |

Rules that follow: export the four labels as DATA, never as forwarders, valid as soon as the DLL is mapped; don't load DLLs with x64 entry points during `ProcessInit`; log through ntdll's `__wine_dbg_write` (GUI children of Proton's `steam.exe` inherit unusable std handles, and Unity redirects them).

## Boundary traffic

Measured with the proxy build's call counters (`ectraffic` and whole programs). For a D3D11 game, almost all traffic is x64 code calling into ARM64EC DLLs (DXVK, kernel32, ucrt): about 200,000 `RetToEntryThunk` per second at an idle menu.

| Operation | Calls |
|---|---|
| x64 calls an EC function | 1 `RetToEntryThunk` |
| EC calls back into x64 (comparator, thread proc) | 1 `ExitToX64` |
| New thread from x64 | 1 `BeginSimulation`, 1 `ThreadInit`, 1 `ThreadTerm` |
| Access violation handled by the program | 1 `ResetToConsistentState` |
