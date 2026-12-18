# Testing

[PR CI](../.github/workflows/ci.yml) runs full Linux ARM64 workspace tests, pure tests, code-size checks, the FEX assembly corpus (`FEX_ASM_REQUIRE=1`), license checks (`cargo-deny`), macOS non-Rosetta workspace + AFP capability tests, and reproducible build comparisons. Rosetta differential suites (`armor-exec` Rosetta tests and `difffuzz smoke --strict`) require an AFP-capable (`FEAT_AFP=1`) Apple Silicon Mac with Rosetta 2 and Docker (`armor-qemu-oracle` tie-breaker) and are not run on GitHub's hosted M1 `macos-15` VMs ([macOS notes](macos-ci.md)). Wine integration, the Linux Docker smoke suite and long litmus runs also require separate hosts or fixtures. [`tools/gate.sh`](../tools/gate.sh) skips unrequested host-unavailable suites unless enforced (`--require-fex`, `--require-difffuzz`, `--require-dlls`, `--require-all`, or setting `FEX_UNITTESTS_DIR`). Check the job and step results for the revision under review.

## Suites

| Suite | What it catches | Command |
|---|---|---|
| Rust workspace + `armor-arm64ec-pure` | Decode, IR, lowering, runtime (code cache, SMC, `.armorcache`, faults), `.pdata` proofs, WoW64 and Linux frontends, ARM64EC pure logic. On macOS arm64, `verify/armor-exec` runs translated code natively against Rosetta 2 | `cargo test --workspace` and `cargo test --manifest-path crates/armor-arm64ec/pure/Cargo.toml` |
| `check-arm64ec-cfg` | Host or OS `cfg(...)` assumptions leaking into `no_std` and ARM64EC code | `tools/check-arm64ec-cfg.py` |
| FEX-Emu `.asm` corpus | 64-bit and 32-bit ISA regressions, flags, x87/MMX, SSE, AVX/AVX2 against FEX-Emu's public `unittests/ASM` and `unittests/32Bit_ASM` (not vendored) | `FEX_UNITTESTS_DIR=…/FEX/unittests verify/fex-asm/run.sh` |
| `difffuzz` | 4,500 scheduled cases in 14 sets. Compare selected state with Rosetta 2; QEMU is a [tie-breaker](../verify/difffuzz/src/main.rs#L80-L104), not a second run of every case | `cargo run --release -p difffuzz -- smoke --strict` (macOS arm64) |
| `armor-litmus` | Memory-ordering bugs: MP, SB, LB, IRIW, 2+2W, R, S, seqlocks, `cmpxchg8b`, stack relaxation | `cargo test -p armor-litmus`; soak: `cargo run --release -p armor-litmus -- 1000000 armor` |
| `armor-codegen` | Code-size regressions: host instruction count against a recorded budget ([`budget.txt`](../verify/codegen/budget.txt)) | `cargo test -p armor-codegen` |
| `armor-compile-bench` | [32-bit fingerprints](../verify/compile-bench/tests/golden.rs) of translation results, including errors, for 3,470 inputs under 7 option sets; compile throughput | `cargo test -p armor-compile-bench`; `cargo run --release -p armor-compile-bench` |
| Wine (`verify/wine`) | SEH/VEH, single-step, unwind, suspend, SMC, cross-process writes, `.armorcache`, WoW64: 29 x64 test programs and one i686 test program under Wine ([README](../verify/wine/README.md)) | `cd verify/wine && ./run.sh up && ./run.sh init && ./build.sh && ./run-all.sh armor` |
| `armor-linux` Docker smoke | 64-bit and 32-bit Linux ELFs: glibc, pthreads, TLS, signals, seccomp, `ptrace`, SMC, coreutils, `noexec` RootFS, warm ELF cache | `tools/gate-full.sh --skip-gate --require-docker` |
| DLL checks | Standalone imports: `ntdll.dll` for ARM64EC, `ntdll.dll` and `wow64.dll` for WoW64. CI also compares builds from two paths and checks for `__chkstk` | `tools/gate.sh`, `tools/check-pe-imports.sh` |

Reproducing an ISA bug: `difffuzz run` greedily reduces disagreements and writes up to `--keep` examples per category (default 3) to `verify/corpus/disagreements/<category>/`. `cargo run --release -p difffuzz -- replay FILE` reruns one; `show --seed S --index I` regenerates a generated case.

```sh
cargo run --release -p difffuzz -- run --a rosetta --b armor --set core --n 100000 --seed 1 --out /tmp/fuzz
cargo run --release -p difffuzz -- run --a rosetta --b armor --set all --fault-at-each --n 2000
cargo run --release -p difffuzz -- replay verify/corpus/disagreements/*/*.json
cargo run --release -p difffuzz -- show --seed 1 --index 42
cargo run --release -p armor-litmus -- 100000
```

Executors: `rosetta` (x86-64 helper under Rosetta 2, macOS arm64), `armor` (Armor on the macOS host), `armor-modern` (Armor in a second process, `--features` sets the host feature set), `qemu` (QEMU 10 user mode in an arm64 Linux container: `docker build -t armor-qemu-oracle -f verify/oracle/qemu.Dockerfile verify/oracle/helper`). `unicorn` / `unicorn-inproc` need `--features unicorn`.

## FEX corpus result

Linux arm64 CI job (`v0.1.0`), using the [pinned test sources](https://github.com/FEX-Emu/FEX/tree/5f8b5d670949c0e45f1ceefbeb8f5b5a5eed3b94/unittests):

| Found | Ran | Passed | Expected failures | Unexpected failures | Unexpected passes | Skipped |
|---:|---:|---:|---:|---:|---:|---:|
| 2,551 | 2,451 | 2,388 | 63 | 0 | 0 | 100 |

All 63 expected failures were recorded as register mismatches. The [list](../verify/fex-asm/xfail.txt) attributes them to reduced x87 precision. Skips include disabled tests, unsupported features and one missing host AFP feature. The [corpus runner](../verify/fex-asm/src/runner.rs#L564-L580) uses strict defaults with AVX enabled in both modes, unlike [WoW64](../crates/armor-wow64/src/engine.rs#L35-L65). These are results for that job, not a full CI pass, a game compatibility rate or a timed FEX run.

## What a case checks

A default x64 case is a block of x86-64 code at `0x80_0000_0000` plus GPRs, RFLAGS, XMM0–15, MXCSR and an 8 KB sandbox at `0x80_0010_0000` (data half + stack half). 512 GiB is free in both the Rosetta helper and native arm64 processes (macOS 27 reserves 8–48 GiB natively for the shared region; Rosetta refuses 64 and 128 GiB). Corpus files keep their own bases (older ones use 12 GiB). The [comparator](../verify/oracle/src/compare.rs#L100-L140) handles faults separately from completed runs:

| State | Compared | Not compared |
|---|---|---|
| GPRs | all 16, bit-exact | – |
| RFLAGS | CF PF AF ZF SF OF DF | flags undefined after the code (below); IF, TF, AC, ID… (OS-owned) |
| XMM0–15 | [Direct comparison](../verify/oracle/src/compare.rs#L194-L232) | No direct upper-half comparison; the [VEX epilogue](../verify/difffuzz/src/generate_ext.rs#L1340-L1358) spills eight active YMM registers to the sandbox |
| MXCSR | Unmasked bits | [Executor and case limits](../verify/difffuzz/src/main.rs#L433-L445) can exclude DE or all six status bits |
| x87 | [Masked environment fields and remaining stack entries stored as `f64`](../verify/difffuzz/src/generate_ext.rs#L2000-L2023) | Full 80-bit register images |
| Sandbox | every byte | – |
| Fault | Class and faulting RIP when both executors report it | Full post-fault state; `--fault-at-each` tests prefix state separately |

**Undefined-flag mask.** Source: the Intel SDM Vol. 2 "Flags Affected" sections as encoded in `iced-x86`'s `InstructionInfo` tables (`rflags_undefined/written/cleared/set/read`). `oracle::flags` runs a forward dataflow over the block, plus one rule iced lacks: a shift/rotate whose count may be 0 (CL form, or immediate masked to 0) leaves flags unchanged, so it can't *define* a previously undefined flag. A case that reads an undefined flag (e.g. `mul` then `setz`) is `Unverifiable`; the generator never makes one.

## Executors and their known limits

Neither reference is real hardware. A disagreement says "look here", not who is wrong; the categories below were judged against the SDM by hand.

| Executor | How | Known limits (measured unless marked ❓) |
|---|---|---|
| `rosetta` | x86-64 C/asm helper (`verify/oracle/helper/`, built with `clang -arch x86_64` by `build.rs`, no Rust x86 target needed). Trampoline loads state, runs the code, stores state; SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGTRAP and a CPU-time timer (`ITIMER_VIRTUAL`, 1 s: a wall-clock timer fired at load ~30) become `Fault`s by redirecting the signal context to a recovery stub. Pipelined over stdin/stdout, respawned if it dies; a wall-clock watchdog (30× the case timeout, ≥ 30 s) TERMs then KILLs a child that stops answering (a blocked guest never uses its CPU-time budget) | Errata below (MOVSXD, CMPXCHG flags, SAHF after DIV8, no #GP on misaligned m128). **MOVSXD without REX.W** (`63 /r` with 16/32-bit operand size) sign-extends to 64 bits; SDM: 32-bit form zero-extends, 16-bit form writes only the low word. Compilers emit only the REX.W form. Can't map `0x10_0000_0000` or `0x20_0000_0000`. Runs on Apple hardware TSO, so ordering results say nothing about weak-memory hosts. The x87-64 and AVX sets use the sandbox checks above |
| `unicorn` | Opt-in (`--features unicorn`: GPL-2.0 `unicorn-engine`, never in a default build). Unicorn 2.1.5 (QEMU 5.0 TCG), out of process (`difffuzz serve-unicorn`) because it aborts the process on some inputs | Never sets MXCSR status flags (31 % of cases differ on PE/IE/…; declared as `Limits`); ignores FTZ and DAZ; wrong x86 NaN propagation (SDM: SSE returns the first source NaN, quieted); `#UD` on reserved encodings (TEST `F6/F7 /1`, CMPPS/PD/SS/SD imm8 > 7); aborts (SIGILL) on ~1 % of long blocks; some reduce to 2 instructions (`adc rax,imm; rcr ch,5`) |
| `qemu` | the same helper, built static for x86-64 Linux, under QEMU 10 user mode (`-cpu max`) in a Debian 13 arm64 container (`verify/oracle/qemu.Dockerfile`; `docker build -t armor-qemu-oracle -f verify/oracle/qemu.Dockerfile verify/oracle/helper`). The tie-breaker for Rosetta errata | Never sets MXCSR.DE. `CMPXCHG r32, r32` that fails doesn't write the destination back (SDM: written, zero-extended; Rosetta agrees). `BSWAP r16` (SDM-undefined) acts as a 32-bit swap (Rosetta, Unicorn, Intel clear the low word). Linux signal numbers are translated to the wire's macOS ones in the helper. Agrees with Rosetta on FTZ, DAZ, NaN propagation, default NaN, CVTT overflow; with the SDM on CMPXCHG flags/accumulator and misaligned-m128 #GP |
| `armor` | `verify/armor-exec`: Armor's runtime on a macOS `MAP_JIT` host, guest memory at the case addresses, SIGSEGV/SIGBUS handler for guest faults and unaligned acquire/release accesses; `difffuzz` turns on `Options::denormal_flag` (software MXCSR.DE) | none declared (`Limits` stays empty) |

## Generator

Every legacy-encoded 64-bit `iced_x86::Code` whose mnemonic is whitelisted is a template (640 templates over 231 mnemonics): integer ALU, flag ops, shifts/rotates incl. SHLD/SHRD, MUL/IMUL/DIV/IDIV, CMOVcc/SETcc, BT*, LEA, PUSH/POP, SSE/SSE2 scalar and packed moves, arithmetic, compares, conversions, shuffles and integer SIMD. Invariants:

- two reserved GPRs (base, index) and RSP are never written (RSP only by push/pop); explicit memory is `[base + index*s + disp]` inside the data half, except 5 % on an unmapped page (`MEM_BASE + 0x4000`: 16 KiB past the sandbox, since macOS hosts map 16 KiB pages); push/pop stay within ±0x700 bytes of the start RSP;
- no flag read that is undefined on any path to it (`oracle::flags` is a dataflow over the block's branches, and so is the end-of-case mask); 90 % of m128 operands 16-byte aligned (legacy SSE #GPs otherwise); 90 % of DIV/IDIV get an `or src,1` + zero/sign-extend prologue so they mostly don't fault;
- 30 % of cases get one or two forward Jcc/JMP (rel32, skipping 0–3 instructions) and 15 % one counted loop (`mov ctr, 1..3; body ≤ 6, no push/pop; dec ctr; jnz`). Branches keep a relative target, so the reducer can still delete instructions;
- 30 % of lockable memory forms get LOCK (not NEG, not BT* with a register offset); XADD and CMPXCHG in register and memory forms;
- outside this legacy template set: reserved/undocumented encodings, SAL (`/6` alias of SHL), RCPPS/RSQRTPS (approximate by spec), BT* with a register bit offset into memory (address escapes the sandbox), PUSHF/POPF, string ops, x87, AVX, RIP-relative operands. The [smoke plan](../verify/difffuzz/src/main.rs) includes separate string, x87-64, AVX, AVX2, FMA, BMI and RIP-relative sets.

Seeds are deterministic per case (`seed`, `index`). A disagreement is reduced by deleting one instruction at a time while the first diff's class stays, then zeroing the sandbox if possible; up to `--keep` reduced cases per category go to `verify/corpus/disagreements/<category>/`.

## Result: Rosetta vs Unicorn, 10,000 cases (seed 20261210, ≤ 12 instructions, `--features unicorn`)

| Metric | Value |
|---|---:|
| Agree, strict | 6,877 (68.8 %) |
| Agree, minus Unicorn's declared MXCSR-flags limit | 9,823 (98.2 %) |
| Disagree | 177 (1.8 %) |
| Both fault (#DE), same RIP | 48 |
| Wall time | 5–31 s (machine load) |

| Category | Cases | Who is wrong (SDM) |
|---|---:|---|
| `movsxd` without REX.W | 150 | Rosetta |
| FTZ not applied to denormal results | 12 (+6 with DAZ) | Unicorn |
| DAZ not applied to denormal inputs (MIN/MAX/CVT) | 7 | Unicorn |
| NaN propagation (first-source rule, SNaN quieting) | 2 | Unicorn |

Full table: `verify/corpus/summary-rosetta-unicorn-seed20261210.md`. A 5,000-case run with 32-instruction blocks (seed 7) adds one class: 46 Unicorn aborts, contained as `Harness` faults.

## Rosetta errata, adjudicated

`difffuzz` wraps `rosetta` so a case that hits a known Rosetta erratum runs with the instruction replaced by an SDM-equivalent encoding of the same length (`verify/difffuzz/src/errata.rs`); the other side is still compared bit for bit, and the summary counts adjudicated cases. `rosetta-raw` is the unwrapped helper.

| Erratum | SDM behaviour | Rewrite |
|---|---|---|
| `MOVSXD r16/r32, r/m` without REX.W sign-extends to 64 bits | plain move (32-bit form zero-extends) | `63 /r` → `8B /r` |
| legacy SSE op with a misaligned 16-byte memory operand runs (Unicorn too) | #GP, except MOVUPS/MOVUPD/MOVDQU/LDDQU | `3E… F4` (HLT: #GP in user mode at the same RIP) |
| CMPXCHG sets CF/PF/AF/SF/OF from `DEST - acc`, and zero-extends a 32-bit accumulator on success (Unicorn too) | flags from `acc - DEST` ("compares the accumulator with the destination"); the accumulator is written only on failure. QEMU 10 agrees | none: the case runs on QEMU (tie-breaker) |
| SAHF after an 8-bit DIV/IDIV loads a stale CF (2 cases, `rosetta-erratum_*`) | CF = bit 0 of AH (QEMU, Unicorn agree) | none: the case runs on QEMU |
| CMPSS/SD/PS/PD UNORD (3) or ORD (7) set DE when a lane pairs a NaN with a denormal (+IE for an SNaN); its EQ/NEQ/LT/LE/NLT/NLE and (U)COMISS don't (3 cases, `rosetta-erratum_cmp-unord-de`) | an SNaN or QNaN operand takes precedence over DE (Vol. 1 §4.9.2) | none, and QEMU never sets DE: MXCSR.DE is not compared for cases with such a compare; `errata::tests::cmp_unord_ord_de_follows_the_sdm` pins Armor's |

Tie-breaker cases never contain SSE float (QEMU never sets DE) or BSWAP r16; the generator regenerates such cases. `CMPXCHG r32, r32` is not generated at all (Rosetta reverses its flags, QEMU skips the failure write-back); `armor-exec`'s `cmpxchg_r32_follows_the_sdm` test covers it. A tie-breaker harness failure is "no verdict" in the summary, never agreement.

Undefined-by-SDM results Armor matches to Rosetta and Unicorn (both agree): `BSWAP r16` clears the low word; `BSF`/`BSR r32` of 0 keeps all 64 destination bits (AMD's rule; QEMU and, per the Linux kernel, Intel clear the upper half), so tie cases never contain them.

| Rosetta erratum (core-isa) | SDM behaviour | Handling |
|---|---|---|
| `PTEST` keeps AF/PF/SF/OF | cleared | the case runs on QEMU (`errata::needs_tie`) |
| `LDMXCSR` with a reserved bit (31:16) set loads without #GP | #GP | generator never sets one; `tests/machine.rs` pins Armor's #GP |
| `0F 1F /0` (NOP) with a register operand, `0F 18` with a register operand: #UD | NOP | generator uses memory forms only (all compilers emit) |
| `0F 0D /2../7` (reserved PREFETCH): #UD or helper death | NOP | generator uses `PREFETCHW` (`/1`) only |
| `INT 5` traps, `INT 7Fh` is #UD (macOS gates) | #GP (Windows too) | generator avoids 4, 5, 7Fh, 80h–83h |
| `POPFQ` drops NT (bit 14) | NT is writable at CPL 3 (POPF pseudocode); QEMU 10 keeps it, like Armor (probe: `push 4000h; popfq; pushfq` → 0x4202; AC, ID kept, IOPL ignored too) | generator never sets NT; `tests/machine.rs` pins Armor's |
| `POPFQ` with AC set: later misaligned accesses raise #AC (Rosetta enforces alignment checks) | #AC needs CR0.AM too, which the OS decides | generator never sets AC; Armor keeps AC without checks (`tests/machine.rs`) |
| `POPFQ` with IOPL, VIF or reserved bits set kills the helper | ignored at CPL 3 | generator pops only writable bits |
| Unmasked SSE exceptions: Rosetta sets every MXCSR mask back (entered with 0x1d80, `divss` by 0 ends with 0x1f84, no #XM) | #XM before the destination is written | not generated; no reference for #XM (QEMU 10 raises none either: 0x1d80 + `divss` by 0 ends with 0x1d84) |

CPUID, RDTSC(P), XGETBV and INT3/INT n have no bit-exact reference (Rosetta reports Apple's CPU and TSC): `verify/difffuzz/tests/machine.rs` checks them against Armor's table (`armor_core::cpuid`).

The SAHF erratum's first case (`or dil,1; cbw; idiv dil; sahf; sbb …; imul dh`) and a second (`mov ah,0; div r15b; sahf; sbb r11d,r15d`) pin the rule to "SAHF after an 8-bit DIV/IDIV".

## Instruction sets

Every set runs the same way. A mismatch is a bug unless an erratum above explains it.

```sh
cargo run --release -p difffuzz -- run --a rosetta --b armor --set <set> --n 100000 --seed 20261210 [--max-insts 1]
```

A regular x64 `difffuzz run` is exploratory by default. Append `--strict` to require a nonempty run with the full requested case count, no disagreements after the declared limits and no missing verdicts. Strict runs write a JSON counts file beside the Markdown report before returning a failing status. Two harness failures or timeouts are not agreement; neither is a missing QEMU tie-breaker verdict.

`--max-insts N` caps Armor's regions so they split and link. About 10 % of cases end in an Access fault (fault page or #GP), 0.7 % in #DE.

`--set bits` = BSF/BSR/TZCNT/LZCNT/POPCNT/MOVBE + `int`; `--set sys` = INT3/INT n/PAUSE/PREFETCH*/NOP m/MOVNT* + `int` + `sse-int`; `--set sse4` = SSE3/SSSE3/SSE4.1 lane, blend, widen, shuffle ops + `sse-int`; `--set string` = MOVS/STOS/LODS/CMPS/SCAS snippets (`lea rsi/rdi`, `mov ecx, 0..12`, maybe STD) + `core` + CLD/STD, with RCX/RSI/RDI kept for them; `--set mxcsr` = LDMXCSR (masked values, pinned in the sandbox)/STMXCSR snippets + the float sets. A REP CMPS/SCAS may compare nothing, so `oracle::flags` doesn't let it define an undefined flag.

`--set cx16` = CMPXCHG16B (+ `mov rax/rdx` snippets so it succeeds) + `core`; `--set rcp` = RCPPS/RCPSS/RSQRTPS/RSQRTSS + `sse-int`, every case on QEMU (approximate by spec; Armor's fallback and QEMU compute `1/x` and `1/sqrt(x)` exactly), plus `tests/machine.rs` against Rust f32. The RPRES form (`--features modern,+rpres`) is checked against `rosetta-raw`, which it matches bit for bit, and in `tests/machine.rs` against the SDM bound and special cases; `--set round` = ROUND*, HADD/HSUB + `float-packed` + `sse-int`; `--set sse42` = PCMP[IE]STR[IM] + `sse-int` (exempt from the misaligned-m128 rewrite: the SDM allows unaligned operands); `--set loop` = `core` with half the forward branches LOOP/LOOPE/LOOPNE/JRCXZ (rel8).

`--set core` = integer whitelist minus MUL/IMUL/DIV/IDIV, BT*, RCL/RCR, SHLD/SHRD, XADD, CMPXCHG; `--set int` adds them; `--set sse-int` adds SSE2 moves (`movd/movq/movss/movsd/mov[au]p[sd]/movdq[au]`) and bitwise/integer ops (`and[n]p[sd]`, `orp[sd]`, `xorp[sd]`, `pand[n]`, `por`, `pxor`, `padd*`, `psub*`); `--set float-scalar` = scalar SSE float (`add/sub/mul/div/min/max/sqrt ss/sd`, `cmpss/sd`, `(u)comiss/sd`, `cvt*`) + the `sse-int` SSE ops + flag readers (SETcc, CMOVcc, ADC, SBB, LAHF, MOV); `--set float-packed` = packed float arithmetic, `cmpps/pd`, `cvt{dq2ps,ps2dq,tps2dq,dq2pd,pd2dq,tpd2dq,ps2pd,pd2ps}` + the `sse-int` SSE ops; `--set sse2-int` = saturating add/sub, `pcmpeq/gt*`, `pmul*`, `pmaddwd`, `psadbw`, `pavg*`, `pmin/pmax*`, shifts (imm and xmm), `pslldq/psrldq`, `shufps/pd`, `pshufd/lw/hw`, `unpck*`, `punpck*`, `pack*`, `pmovmskb`, `movmskps/pd`, `movhlps/movlhps/movlps/movhps/movlpd/movhpd` + the `sse-int` SSE ops. 40 % of cases get a random MXCSR (rounding, FTZ, DAZ; exceptions masked).

The tie-breaker container starts only when a case needs it (`errata::Adjudicated`), with `--memory 4g` and `--init`: without an init the helper is PID 1, ignores the watchdog's forwarded TERM, and a hung case left its container running after the KILL.

RCL/RCR with a count that is a multiple of width + 1 (8/16-bit) leave OF unchanged on Rosetta, as the SDM loop implies; Armor matches.

## Exact fault state: `--fault-at-each`

`difffuzz run --a rosetta --b armor --fault-at-each` turns every generated case into one case per instruction boundary: the instructions before it, then one that always faults. The faulting instruction rotates through #PF on the fault page (`mov` load/store, `add m,r`, `lock xadd`, `xchg`, `cmp`, `push m`, `pop m`, `inc m32`, `movups` load/store), #DE (`div` by a zeroed qword at sandbox `0x1f00`) and #GP (misaligned `movdqa`). Branches past the boundary are retargeted onto the faulting instruction.

`DIFFFUZZ_UNWINDLESS=1` registers the cases' code as a module no `.pdata` covers, so every access takes the fault-free forms (`TsoChecked`, the SP gap: [runtime §5.4](runtime.md#54-unaligned-and-split-lock-accesses)).

The reference is not a signal context. The state at the fault must equal the state `--a` reaches running the prefix alone, compared in full: GPRs, RFLAGS (masked by what is undefined after the prefix), XMM, MXCSR and the sandbox memory. When the prefix faults first, only class and RIP are compared (an earlier boundary checks that state).

Why not compare signal contexts: Rosetta's x86 `ucontext` at a fault has wrong RFLAGS (ZF and SF both set after `inc`, OF set after `and`) and a stale AH after `div r/m8`, while the same prefix run to completion agrees with Armor. Unicorn reports wrong flags after a faulting `rcl m, cl` (`xor al, 0x46` with AL = 0xd6 gives SF; Unicorn says ZF) and never raises #GP for misaligned `movdqa`. Both executors still deliver their fault state over the wire (`Fault.state`; helper `save_state`, `has_state` in the response), but plain `compare` ignores it: comparing those contexts gave 774 false disagreements in 20,000 `int` cases (flags and AH).

Armor delivers exact state through per-access recovery stubs ([runtime §5.3](runtime.md)). `armor-exec` reports an access fault without a stub as `Harness`, so a missing stub can't pass. The unit test `store_fault_after_load_reports_the_state_before_the_instruction` covers what the fuzzer can't reach: a store to a read-only page after its instruction's load succeeded.

## Litmus on Rosetta (100,000 iterations each)

| Test | TSO-forbidden seen | TSO-only outcome seen |
|---|---:|---:|
| MP | 0 | – |
| SB | 0 | 5 (`[0,0]`, store buffering) |
| SB+mfences | 0 | – |
| LB | 0 | – |
| IRIW | 0 | – |

Threads start each iteration after a spin barrier, so races are rare (SB relaxed 5 / 100k). Rosetta runs on hardware TSO, so this proves nothing about Armor's mapping.

## Litmus on Armor (`litmus N armor`, native arm64, weakly ordered)

Each thread's x86 is translated by Armor and runs on its own OS thread, litmus7-style: a sense-reversing per-chunk spin barrier with a short post-barrier stagger on the releasing thread, 4-iteration chunks over fresh locations (128-byte cache-line-separated slots, zeroing partitioned across threads and rotated each round), and alternating P/E-cluster QoS hints so accesses cross L2 caches on Apple Silicon. Shapes: MP, SB, SB+mfences, LB, IRIW, 2+2W, R+mfence, S (final values observed), MP+vec (16-byte stores/loads), SB+lock (`lock add` as the fence).

| Run | Iterations per shape | Forbidden | SB TSO-only `[0, 0]` |
|---|---:|---:|---:|
| `armor` (Strict, [vector paths](ARCHITECTURE.md#memory-ordering-tso-provenance)) | 1,000,000 | 0 on all 10 | 114,647 (11.5 %) |
| `armor-plain` (negative control: every access `Plain`, fences kept) | 200,000 | 93,699 across 6 shapes: MP 27,868, IRIW 197, 2+2W 16,809, R+mfence 529, S 15,309, MP+vec 32,987 (must be > 0; exit 1 otherwise) | 109,853 (54.9 %) |

Under `Strict`, SB's TSO-only `[0, 0]` now appears on every run (10/10 at 200k: 19k–46k), while `SB+mfences` and `SB+lock` stay at 0 forbidden despite 249k / 493k `[1, 1]` collisions over 1M iterations.

Load reuse (`Options::tso_forward`): `reuse_tests` (`MP+reload`, `MP+storefwd`, `CoRR+reload`, `CoWR+fwd`) keep loaded values in registers (`LoadKeep`, written out after the last op) so no output store sits between the loads. Every Armor runner also runs `reuse_controls`, the same shapes with the reuse written into the guest code (`Copy`/`Const`), and exits 1 unless they show forbidden outcomes.

difffuzz policy switches: `DIFFFUZZ_PROVEN=1` (x64 `armor`, `--mode x86-rosetta`) runs `Policy::Proven`, `DIFFFUZZ_RELAX=1` adds the vector/`REP` relaxations (x64), `DIFFFUZZ_FORWARD=0` turns `tso_forward` off. `x86-sdm` always runs `Strict` and `Proven`.

## The `Executor` contract Armor implements

```rust
pub trait Executor {
    fn name(&self) -> &str;
    fn run(&mut self, case: &Case) -> Result<State, Fault>;
    fn run_batch(&mut self, cases: &[Case]) -> Vec<Result<State, Fault>>; // default: loop over run
    fn limits(&self) -> Limits;                                             // default: none; Armor keeps it
}
```

Map `code` at `code_base` and `mem` at `mem_base`; load GPRs, RFLAGS, XMM, MXCSR; start at `code_base`; stop when RIP reaches `code_base + code.len()`; return the final state or the first guest fault (class + RIP, and `state` at the faulting instruction when exact). Never panic on guest behaviour. A runner in another process can instead speak `oracle::wire` and use `process::Process::spawn`.
