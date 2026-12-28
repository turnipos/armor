//! [`armor_core::Mode::X86`] (i386 / WoW64) on the macOS dev host. macOS
//! reserves the low 4 GiB (`__PAGEZERO`), so guest memory sits at
//! `GUEST_BASE + addr` ([`Options::guest_base`]); code is fetched from a
//! slice. Guest ESP lives in `gpr[X86_ESP]` (`x19`); `gpr[4]` holds a
//! 16-byte-aligned host stack the glue puts in SP, and every test checks it
//! comes back untouched.

use super::*;
use armor_core::Mode;
use armor_core::state::{Reason, X86_ESP};

/// Host address of guest linear address 0.
const GUEST_BASE: u64 = 0x90_0000_0000;
/// Host stack the glue loads into SP (never the guest's ESP).
const HOST_STACK: u64 = 0x91_0000_0000;
const HOST_STACK_LEN: usize = 0x4_0000;
/// Guest EIP of every snippet (fetched from the slice, not mapped).
const EIP: u64 = 0x0040_1000;
/// Guest data: `[MEM, MEM + MEM_LEN)`; the page after it is unmapped.
const MEM: u32 = 0x0010_0000;
const MEM_LEN: usize = 0x1_0000;
/// 4-byte aligned, deliberately not 16-byte aligned.
const ESP0: u32 = 0x0010_7ff4;
const TEB: u32 = 0x0010_c000;
const PEB: u32 = 0x0010_d000;

const EAX: usize = 0;
const ECX: usize = 1;
const EDX: usize = 2;
const EBX: usize = 3;
const EBP: usize = 5;
const ESI: usize = 6;
const EDI: usize = 7;

struct X86 {
    f: Armor,
    mem: Mapping,
    _stack: Mapping,
    host_sp: u64,
}

fn x86() -> (MutexGuard<'static, ()>, X86) {
    x86_with(Options::default())
}

/// [`x86`] with other knobs from `base` (mode and guest base forced).
fn x86_with(base: Options) -> (MutexGuard<'static, ()>, X86) {
    x86_at(base, GUEST_BASE, HOST_STACK)
}

/// [`x86_with`] with guest memory at `gb + MEM` and the host stack at `stack`.
fn x86_at(base: Options, gb: u64, stack: u64) -> (MutexGuard<'static, ()>, X86) {
    let g = lock();
    let f = Armor::with_options(Options {
        mode: Mode::X86,
        guest_base: gb,
        ..base
    })
    .unwrap();
    let mem = Mapping::new(gb + u64::from(MEM), MEM_LEN).unwrap();
    let stack = Mapping::new(stack, HOST_STACK_LEN).unwrap();
    let host_sp = stack.base + HOST_STACK_LEN as u64 - 64;
    (
        g,
        X86 {
            f,
            mem,
            _stack: stack,
            host_sp,
        },
    )
}

fn off(addr: u32) -> usize {
    (addr - MEM) as usize
}

impl X86 {
    fn put32(&mut self, addr: u32, v: u32) {
        self.mem.bytes_mut()[off(addr)..off(addr) + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put64(&mut self, addr: u32, v: u64) {
        self.mem.bytes_mut()[off(addr)..off(addr) + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn get32(&self, addr: u32) -> u32 {
        u32::from_le_bytes(
            self.mem.bytes()[off(addr)..off(addr) + 4]
                .try_into()
                .unwrap(),
        )
    }

    fn get64(&self, addr: u32) -> u64 {
        u64::from_le_bytes(
            self.mem.bytes()[off(addr)..off(addr) + 8]
                .try_into()
                .unwrap(),
        )
    }

    /// Run `code` at [`EIP`] from a fresh state that `init` adjusts.
    fn run(&mut self, code: &[u8], init: &dyn Fn(&mut CpuState)) -> (Stop, Box<CpuState>) {
        let end = EIP + code.len() as u64;
        self.f.cache.invalidate(None, EIP, end + 16);
        self.rerun(code, init)
    }

    /// [`X86::run`], keeping the regions earlier runs compiled.
    fn rerun(&mut self, code: &[u8], init: &dyn Fn(&mut CpuState)) -> (Stop, Box<CpuState>) {
        let host_sp = self.host_sp;
        let t = self.f.thread.as_mut().unwrap();
        let st: &mut CpuState = &mut t.state;
        st.gpr = [0; 16];
        st.gpr[4] = host_sp;
        st.set_esp(ESP0);
        st.rip = EIP;
        st.fuel = FUEL;
        st.mxcsr = 0x1f80;
        st.xmm = [0; 16];
        st.reset_x87();
        // FS = the 32-bit TEB (a guest address), as under WoW64.
        st.seg_base = [u64::from(TEB), 0];
        load_flags(st, 2);
        init(st);
        self.go(code)
    }

    /// Continue from the current state (after a bridge trap).
    fn go(&mut self, code: &[u8]) -> (Stop, Box<CpuState>) {
        let end = EIP + code.len() as u64;
        let t = self.f.thread.as_mut().unwrap();
        let (jit_lo, jit_hi) = self.f.cache.code_range();
        let armed = fault::arm(fault::Ctx {
            jit_lo,
            jit_hi,
            trap_glue: self.f.cache.glue().trap,
            index: self.f.cache.index(),
            mem_lo: self.mem.base,
            mem_hi: self.mem.base + self.mem.len as u64,
            smc: &*self.f.cache,
        });
        let fetch = slice_fetch(EIP, code);
        let stop = self.f.cache.run(t, &fetch, Some(end));
        drop(armed);
        let st = Box::new(*t.state);
        // Hardware SP came back as the host stack, and every GPR is 32-bit.
        assert_eq!(st.gpr[4], self.host_sp, "hardware SP clobbered");
        for (r, &v) in st.gpr.iter().enumerate().take(8) {
            if r != 4 {
                assert_eq!(v >> 32, 0, "gpr[{r}] = {v:#x}");
            }
        }
        assert_eq!(st.gpr[X86_ESP] >> 32, 0);
        (stop, st)
    }
}

fn done(stop: &Stop) {
    assert!(matches!(stop, Stop::Done), "{stop:?}");
}

#[test]
fn i386_stack_calls_and_ret_imm16_keep_host_sp() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0x55,                         // 00: push ebp
        0x89, 0xe5,                   // 01: mov ebp, esp
        0x68, 0x44, 0x33, 0x22, 0x11, // 03: push 0x11223344
        0x6a, 0x02,                   // 08: push 2
        0xe8, 0x05, 0, 0, 0,          // 0a: call 0x14
        0x89, 0xc3,                   // 0f: mov ebx, eax
        0xc9,                         // 11: leave
        0xeb, 0x0b,                   // 12: jmp end
        0x8b, 0x44, 0x24, 0x04,       // 14: mov eax, [esp+4]
        0x03, 0x44, 0x24, 0x08,       // 18: add eax, [esp+8]
        0xc2, 0x08, 0x00,             // 1c: ret 8
    ];
    let (stop, st) = x.run(&code, &|st| st.gpr[EBP] = 0xdead_beef);
    done(&stop);
    assert_eq!(st.gpr[EBX], 0x1122_3346);
    assert_eq!(st.gpr[EBP], 0xdead_beef);
    assert_eq!(st.esp(), ESP0);
    // Frame: saved EBP, 0x11223344, 2, return EIP, all 4-byte slots.
    assert_eq!(x.get32(ESP0 - 4), 0xdead_beef);
    assert_eq!(x.get32(ESP0 - 8), 0x1122_3344);
    assert_eq!(x.get32(ESP0 - 12), 2);
    assert_eq!(x.get32(ESP0 - 16), EIP as u32 + 0x0f);
}

#[test]
fn i386_pushad_popad_pushfd_popfd_round_trip() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0x60,             // pushad
        0x31, 0xc0, 0x31, 0xc9, 0x31, 0xd2, 0x31, 0xdb, // xor eax..ebx
        0x31, 0xed, 0x31, 0xf6, 0x31, 0xff,             // xor ebp, esi, edi
        0x61,             // popad
        0xf9,             // stc
        0x9c,             // pushfd
        0xf8,             // clc
        0x9d,             // popfd (CF back on)
    ];
    let (stop, st) = x.run(&code, &|st| {
        for (r, v) in [
            (EAX, 1),
            (ECX, 2),
            (EDX, 3),
            (EBX, 4),
            (EBP, 6),
            (ESI, 7),
            (EDI, 8),
        ] {
            st.gpr[r] = v;
        }
    });
    done(&stop);
    for (r, v) in [
        (EAX, 1),
        (ECX, 2),
        (EDX, 3),
        (EBX, 4),
        (EBP, 6),
        (ESI, 7),
        (EDI, 8),
    ] {
        assert_eq!(st.gpr[r], v, "gpr[{r}]");
    }
    assert_eq!(st.esp(), ESP0);
    // PUSHAD order: EAX at the top (since overwritten by PUSHFD), ECX next,
    // the original ESP in the 5th slot, EDI last.
    assert_eq!(x.get32(ESP0 - 8), 2);
    assert_eq!(x.get32(ESP0 - 20), ESP0);
    assert_eq!(x.get32(ESP0 - 32), 8);
    // PUSHFD image: CF, bit 1 and IF; POPFD brought CF back.
    assert_eq!(x.get32(ESP0 - 4) & 0x203, 0x203);
    assert_eq!(store_flags(&st) & 1, 1);
}

#[test]
fn i386_teb_reads_through_fs() {
    let (_g, mut x) = x86();
    x.put32(TEB, 0x0010_0800); // fs:[0] SEH chain
    x.put32(TEB + 0x18, TEB); // fs:[0x18] TEB self pointer
    x.put32(TEB + 0x30, PEB); // fs:[0x30] PEB
    x.put32(PEB + 2, 0x0000_0100); // PEB.BeingDebugged etc.
    #[rustfmt::skip]
    let code = [
        0x64, 0xa1, 0x18, 0, 0, 0,          // mov eax, fs:[0x18]
        0x64, 0x8b, 0x0d, 0x30, 0, 0, 0,    // mov ecx, fs:[0x30]
        0x8b, 0x50, 0x30,                   // mov edx, [eax+0x30]
        0x64, 0x8b, 0x1d, 0, 0, 0, 0,       // mov ebx, fs:[0]
        0x0f, 0xb6, 0x71, 0x02,             // movzx esi, byte [ecx+2]
        0x66, 0x8c, 0xcf,                   // mov di, cs
        0x66, 0x8c, 0xe5,                   // mov bp, fs
    ];
    let (stop, st) = x.run(&code, &|_| {});
    done(&stop);
    assert_eq!(st.gpr[EAX], u64::from(TEB));
    assert_eq!(st.gpr[ECX], u64::from(PEB));
    assert_eq!(st.gpr[EDX], u64::from(PEB));
    assert_eq!(st.gpr[EBX], 0x0010_0800);
    assert_eq!(st.gpr[ESI], 0);
    assert_eq!(st.gpr[EDI] & 0xffff, 0x23);
    assert_eq!(st.gpr[EBP] & 0xffff, 0x53);
}

/// i386 SGDT/SIDT store a 2-byte limit and a 4-byte base (FEX's values,
/// low halves); SMSW r32 writes the whole register.
#[test]
fn i386_sgdt_sidt_smsw() {
    let (_g, mut x) = x86();
    let at = MEM + 0x200;
    x.put64(at, u64::MAX);
    x.put64(at + 8, u64::MAX);
    #[rustfmt::skip]
    let code = [
        0x0f, 0x01, 0x06,       // sgdt [esi]
        0x0f, 0x01, 0x4e, 0x08, // sidt [esi+8]
        0x0f, 0x01, 0xe0,       // smsw eax
    ];
    let (stop, st) = x.run(&code, &|s| s.gpr[ESI] = u64::from(at));
    done(&stop);
    assert_eq!(x.get64(at), 0xffff_fffe_0000_0000);
    assert_eq!(x.get64(at + 8), 0xffff_0000_0000_0fff);
    assert_eq!(st.gpr[EAX], 0x8005_0033);
}

#[test]
fn i386_cmpxchg8b_success_and_failure() {
    let (_g, mut x) = x86();
    let slot = MEM + 0x100;
    let code = [0xf0, 0x0f, 0xc7, 0x0e]; // lock cmpxchg8b [esi]
    x.put64(slot, 0x1111_2222_3333_4444);
    let init = |st: &mut CpuState| {
        st.gpr[ESI] = u64::from(MEM + 0x100);
        st.gpr[EDX] = 0x1111_2222;
        st.gpr[EAX] = 0x3333_4444;
        st.gpr[ECX] = 0x5555_6666;
        st.gpr[EBX] = 0x7777_8888;
    };
    let (stop, st) = x.run(&code, &init);
    done(&stop);
    assert_eq!(x.get64(slot), 0x5555_6666_7777_8888);
    assert_ne!(store_flags(&st) & 0x40, 0, "ZF on success");
    assert_eq!((st.gpr[EDX], st.gpr[EAX]), (0x1111_2222, 0x3333_4444));
    // Memory changed: the same compare now fails and loads EDX:EAX.
    let (stop, st) = x.run(&code, &init);
    done(&stop);
    assert_eq!(x.get64(slot), 0x5555_6666_7777_8888);
    assert_eq!(store_flags(&st) & 0x40, 0, "ZF clear on failure");
    assert_eq!((st.gpr[EDX], st.gpr[EAX]), (0x5555_6666, 0x7777_8888));
}

#[test]
fn i386_div32_negative_quotient_overflow_and_zero() {
    let (_g, mut x) = x86();
    // idiv ecx: -7 / 2 = -3 rem -1.
    let (stop, st) = x.run(&[0xf7, 0xf9], &|st| {
        st.gpr[EDX] = 0xffff_ffff;
        st.gpr[EAX] = 0xffff_fff9;
        st.gpr[ECX] = 2;
    });
    done(&stop);
    assert_eq!((st.gpr[EAX], st.gpr[EDX]), (0xffff_fffd, 0xffff_ffff));
    // INT32_MIN / -1: #DE as quotient overflow, state before the instruction.
    let (stop, st) = x.run(&[0x40, 0xf7, 0xf9], &|st| {
        st.gpr[EDX] = 0xffff_ffff;
        st.gpr[EAX] = 0x7fff_ffff;
        st.gpr[ECX] = 0xffff_ffff;
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Overflow, rip } if rip == EIP + 1),
        "{stop:?}"
    );
    assert_eq!(st.gpr[EAX], 0x8000_0000);
    // div ecx by 0.
    let (stop, _) = x.run(&[0xf7, 0xf1], &|st| st.gpr[EAX] = 5);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Divide, rip } if rip == EIP),
        "{stop:?}"
    );
    // aam 0 is #DE too.
    let (stop, _) = x.run(&[0xd4, 0x00], &|_| {});
    assert!(
        matches!(
            stop,
            Stop::Fault {
                reason: Reason::Divide,
                ..
            }
        ),
        "{stop:?}"
    );
}

#[test]
fn i386_rep_movsd_and_stosb() {
    let (_g, mut x) = x86();
    for k in 0..16u32 {
        x.put32(MEM + 4 * k, 0x0101_0101 * (k + 1));
    }
    #[rustfmt::skip]
    let code = [
        0xf3, 0xa5,                         // rep movsd
        0xbf, 0x00, 0x04, 0x10, 0x00,       // mov edi, 0x100400
        0xb0, 0xab,                         // mov al, 0xab
        0xb9, 0x21, 0x00, 0x00, 0x00,       // mov ecx, 33
        0xf3, 0xaa,                         // rep stosb
    ];
    let (stop, st) = x.run(&code, &|st| {
        st.gpr[ESI] = u64::from(MEM);
        st.gpr[EDI] = u64::from(MEM + 0x200);
        st.gpr[ECX] = 16;
    });
    done(&stop);
    for k in 0..16u32 {
        assert_eq!(x.get32(MEM + 0x200 + 4 * k), 0x0101_0101 * (k + 1));
    }
    assert_eq!(st.gpr[ESI], u64::from(MEM + 64));
    assert_eq!(st.gpr[ECX], 0);
    assert_eq!(st.gpr[EDI], u64::from(MEM + 0x400 + 33));
    let b = x.mem.bytes();
    assert!(
        b[off(MEM + 0x400)..off(MEM + 0x400 + 33)]
            .iter()
            .all(|&v| v == 0xab)
    );
    assert_eq!(b[off(MEM + 0x400 + 33)], 0);
    // DF = 1: std; rep movsb copies downwards.
    let (stop, st) = x.run(&[0xfd, 0xf3, 0xa4, 0xfc], &|st| {
        st.gpr[ESI] = u64::from(MEM + 3);
        st.gpr[EDI] = u64::from(MEM + 0x603);
        st.gpr[ECX] = 4;
    });
    done(&stop);
    assert_eq!(x.get32(MEM + 0x600), x.get32(MEM));
    assert_eq!(st.gpr[ESI], u64::from(MEM - 1));
}

#[test]
fn i386_x87_basel_loop() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0xd9, 0xee,                         // fldz
        0xb9, 0xe8, 0x03, 0x00, 0x00,       // mov ecx, 1000
        0x89, 0x0d, 0x10, 0x00, 0x10, 0x00, // L: mov [0x100010], ecx
        0xdb, 0x05, 0x10, 0x00, 0x10, 0x00, // fild dword [0x100010]
        0xd8, 0xc8,                         // fmul st0, st0
        0xd9, 0xe8,                         // fld1
        0xde, 0xf1,                         // fdivrp st1, st0
        0xde, 0xc1,                         // faddp st1, st0
        0xe2, 0xea,                         // loop L
        0xdd, 0x1d, 0x20, 0x00, 0x10, 0x00, // fstp qword [0x100020]
    ];
    let (stop, st) = x.run(&code, &|_| {});
    done(&stop);
    let mut want = 0.0f64;
    for k in (1..=1000u32).rev() {
        let k = f64::from(k);
        want += 1.0 / (k * k);
    }
    let got = f64::from_bits(x.get64(MEM + 0x20));
    assert!(ulp_diff_f64(got, want) <= 2, "{got} vs {want}");
    assert_eq!(st.gpr[ECX], 0);
}

/// GCC i686 `__atomic_load_8` / `__atomic_store_8` (`fildll`/`fistpll`
/// through the stack) and .NET's 64-bit volatile reads keep all 64 bits.
#[test]
fn i386_x87_fild_fistp_m64_atomic_8_is_lossless() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0xdf, 0x28,                         // fild qword [eax]        (__atomic_load_8)
        0xdf, 0x3c, 0x24,                   // fistp qword [esp]
        0x8b, 0x14, 0x24,                   // mov edx, [esp]
        0x8b, 0x4c, 0x24, 0x04,             // mov ecx, [esp+4]
        0xdf, 0x2c, 0x24,                   // fild qword [esp]        (__atomic_store_8)
        0xdf, 0x3b,                         // fistp qword [ebx]
    ];
    for v in [i64::MAX, i64::MIN, 0x1234_5678_9abc_def1, (1 << 53) + 1] {
        x.put64(MEM + 0x10, v as u64);
        x.put64(MEM + 0x20, 0);
        let (stop, st) = x.run(&code, &|st| {
            st.gpr[EAX] = u64::from(MEM + 0x10);
            st.gpr[EBX] = u64::from(MEM + 0x20);
        });
        done(&stop);
        assert_eq!(st.gpr[EDX] as u32, v as u32, "{v:#x} lo");
        assert_eq!(st.gpr[ECX] as u32, (v as u64 >> 32) as u32, "{v:#x} hi");
        assert_eq!(x.get64(MEM + 0x20), v as u64, "{v:#x}");
    }
}

#[test]
fn i386_sse2_dot_product() {
    let (_g, mut x) = x86();
    let a: [f64; 8] = [1.5, -2.0, 3.25, 4.0, 0.5, 6.0, -7.5, 8.0];
    let b: [f64; 8] = [2.0, 3.0, -1.0, 0.25, 8.0, 0.5, 2.0, -1.5];
    for k in 0..8 {
        x.put64(MEM + 0x100 + 8 * k as u32, a[k].to_bits());
        x.put64(MEM + 0x200 + 8 * k as u32, b[k].to_bits());
    }
    #[rustfmt::skip]
    let code = [
        0xbe, 0x00, 0x01, 0x10, 0x00,       // mov esi, 0x100100
        0xbf, 0x00, 0x02, 0x10, 0x00,       // mov edi, 0x100200
        0xb9, 0x04, 0x00, 0x00, 0x00,       // mov ecx, 4
        0x66, 0x0f, 0x57, 0xc0,             // xorpd xmm0, xmm0
        0x66, 0x0f, 0x10, 0x0e,             // L: movupd xmm1, [esi]
        0x66, 0x0f, 0x59, 0x0f,             // mulpd xmm1, [edi]
        0x66, 0x0f, 0x58, 0xc1,             // addpd xmm0, xmm1
        0x83, 0xc6, 0x10,                   // add esi, 16
        0x83, 0xc7, 0x10,                   // add edi, 16
        0x49,                               // dec ecx
        0x75, 0xeb,                         // jnz L
        0x66, 0x0f, 0x28, 0xc8,             // movapd xmm1, xmm0
        0x66, 0x0f, 0x15, 0xc9,             // unpckhpd xmm1, xmm1
        0xf2, 0x0f, 0x58, 0xc1,             // addsd xmm0, xmm1
        0xf2, 0x0f, 0x11, 0x05, 0x00, 0x03, 0x10, 0x00, // movsd [0x100300], xmm0
    ];
    let (stop, _) = x.run(&code, &|_| {});
    done(&stop);
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    for k in 0..4 {
        lo += a[2 * k] * b[2 * k];
        hi += a[2 * k + 1] * b[2 * k + 1];
    }
    assert_eq!(f64::from_bits(x.get64(MEM + 0x300)), lo + hi);
}

#[test]
fn i386_page_faults_keep_exact_state_and_host_sp() {
    let (_g, mut x) = x86();
    let unmapped = MEM + MEM_LEN as u32;
    #[rustfmt::skip]
    let code = [
        0xb8, 0x01, 0x00, 0x00, 0x00,       // mov eax, 1
        0x50,                               // push eax
        0x8b, 0x1d, 0, 0, 0, 0,             // mov ebx, [unmapped]
        0xb9, 0x05, 0x00, 0x00, 0x00,       // mov ecx, 5
    ];
    let mut code = code;
    code[8..12].copy_from_slice(&unmapped.to_le_bytes());
    let (stop, st) = x.run(&code, &|st| st.gpr[ECX] = 9);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 6),
        "{stop:?}"
    );
    assert_eq!((st.gpr[EAX], st.gpr[ECX], st.gpr[EBX]), (1, 9, 0));
    assert_eq!(st.esp(), ESP0 - 4);
    assert_eq!(st.rt[rt::W_FAULT_ADDR], GUEST_BASE + u64::from(unmapped));
    // The signal arrived with hardware SP on the host stack, not at ESP.
    let sp = fault::LAST_FAULT_SP.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(sp, x.host_sp);
    // A push below the stack faults with ESP unchanged.
    let (stop, st) = x.run(&[0x50], &|st| st.set_esp(MEM));
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP),
        "{stop:?}"
    );
    assert_eq!(st.esp(), MEM);
    // 32-bit effective addresses wrap: [ebx+0x10] with EBX = -8 is guest 8.
    let (stop, st) = x.run(&[0x8b, 0x43, 0x10], &|st| st.gpr[EBX] = 0xffff_fff8);
    assert!(
        matches!(
            stop,
            Stop::Fault {
                reason: Reason::Access,
                ..
            }
        ),
        "{stop:?}"
    );
    assert_eq!(st.rt[rt::W_FAULT_ADDR], GUEST_BASE + 8);
}

#[test]
fn i386_wow64_bridge_traps_stop_after_the_bop_and_resume() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0xb8, 0x55, 0x00, 0x00, 0x00,       // 00: mov eax, 0x55
        0xe8, 0x07, 0x00, 0x00, 0x00,       // 05: call bop (0x11)
        0xbb, 0x07, 0x00, 0x00, 0x00,       // 0a: mov ebx, 7
        0xeb, 0x03,                         // 0f: jmp end
        0xcd, 0x2e,                         // 11: int 0x2e
        0xc3,                               // 13: ret
    ];
    let (stop, st) = x.run(&code, &|_| {});
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Wow64Syscall, rip } if rip == EIP + 0x13),
        "{stop:?}"
    );
    assert_eq!(st.gpr[EAX], 0x55);
    assert_eq!(st.esp(), ESP0 - 4);
    assert_eq!(x.get32(ESP0 - 4), EIP as u32 + 0x0a);
    // The runtime handles the call (here: returns 0) and resumes at the `ret`.
    {
        let t = x.f.thread.as_mut().unwrap();
        t.state.gpr[EAX] = 0;
        t.state.fuel = FUEL;
    }
    let (stop, st) = x.go(&code);
    done(&stop);
    assert_eq!((st.gpr[EAX], st.gpr[EBX]), (0, 7));
    assert_eq!(st.esp(), ESP0);
    // The unix-call opcode and INT3.
    let (stop, _) = x.run(&[0x90, 0xcd, 0x2f, 0xc3], &|_| {});
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Wow64UnixCall, rip } if rip == EIP + 3),
        "{stop:?}"
    );
    let (stop, _) = x.run(&[0xcc], &|_| {});
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Breakpoint, rip } if rip == EIP + 1),
        "{stop:?}"
    );
}

/// WoW64 (Ubisoft Connect's `upc.exe` protector checks this): `pushfd; or [esp], 0x100;
/// popfd` must raise #DB after the next instruction, again after each
/// instruction while TF stays set, once more after the POPFD that clears TF,
/// then run freely. ICEBP (`F1`) is #DB with EIP after it.
#[test]
fn i386_trap_flag_single_steps_each_instruction_until_cleared() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0x9c,                                     // 00: pushfd
        0x81, 0x0c, 0x24, 0x00, 0x01, 0x00, 0x00, // 01: or dword [esp], 0x100
        0x9d,                                     // 08: popfd (TF on, no #DB yet)
        0x40,                                     // 09: inc eax   -> #DB at 0a
        0x43,                                     // 0a: inc ebx   -> #DB at 0b
        0x9c,                                     // 0b: pushfd    -> #DB at 0c
        0x81, 0x24, 0x24, 0xff, 0xfe, 0xff, 0xff, // 0c: and dword [esp], ~0x100 -> #DB at 13
        0x9d,                                     // 13: popfd (TF off) -> #DB at 14
        0x41,                                     // 14: inc ecx (free)
    ];
    let step = |stop: &Stop, at: u64| {
        assert!(
            matches!(stop, Stop::Fault { reason: Reason::SingleStep, rip } if *rip == EIP + at),
            "want #DB at {at:#x}: {stop:?}"
        );
    };
    let (stop, st) = x.run(&code, &|_| {});
    step(&stop, 0x0a);
    assert_eq!((st.gpr[EAX], st.gpr[EBX]), (1, 0));
    assert_ne!(st.eflags_sys & 0x100, 0);
    for at in [0x0b, 0x0c, 0x13] {
        let (stop, _) = x.go(&code);
        step(&stop, at);
    }
    let (stop, st) = x.go(&code);
    step(&stop, 0x14);
    assert_eq!(st.eflags_sys & 0x100, 0, "POPFD cleared TF");
    let (stop, st) = x.go(&code);
    done(&stop);
    assert_eq!((st.gpr[EAX], st.gpr[EBX], st.gpr[ECX]), (1, 1, 1));
    assert_eq!(st.esp(), ESP0);

    // The same code compiled with TF clear first still steps later: the
    // stepped regions are keyed apart from the normal ones.
    let (stop, _) = x.rerun(&code, &|_| {});
    step(&stop, 0x0a);

    let (stop, _) = x.run(&[0x90, 0xf1, 0x90], &|_| {});
    step(&stop, 2);
}

#[test]
fn i386_legacy_bcd_salc_xlat_and_mmx() {
    let (_g, mut x) = x86();
    for k in 0..256u32 {
        x.mem.bytes_mut()[off(MEM + 0x800) + k as usize] = (255 - k) as u8;
    }
    x.put64(MEM, 0x0004_0003_0002_0001);
    x.put64(MEM + 8, 0x0010_0010_0010_0010);
    #[rustfmt::skip]
    let code = [
        0xb0, 0x15, 0x04, 0x27, 0x27,       // mov al, 0x15; add al, 0x27; daa  → 0x42
        0x88, 0xc7,                         // mov bh, al
        0xb0, 0x0f, 0xd4, 0x0a,             // mov al, 15; aam → AH=1, AL=5
        0x89, 0xc6,                         // mov esi, eax
        0xf9, 0xd6,                         // stc; salc → AL = 0xff
        0x88, 0xc3,                         // mov bl, al
        0xbb, 0x00, 0x08, 0x10, 0x00,       // mov ebx, 0x100800 (clobbers bl: redo below)
        0xb0, 0x10, 0xd7,                   // mov al, 0x10; xlatb → 0xef
        0x0f, 0x6f, 0x05, 0x00, 0x00, 0x10, 0x00, // movq mm0, [0x100000]
        0x0f, 0xfd, 0x05, 0x08, 0x00, 0x10, 0x00, // paddw mm0, [0x100008]
        0x0f, 0x7f, 0x05, 0x10, 0x00, 0x10, 0x00, // movq [0x100010], mm0
        0x0f, 0x77,                         // emms
    ];
    let (stop, st) = x.run(&code, &|_| {});
    done(&stop);
    assert_eq!(st.gpr[ESI] & 0xffff, 0x0105);
    assert_eq!(st.gpr[EAX] & 0xff, 0xef);
    assert_eq!(x.get64(MEM + 0x10), 0x0014_0013_0012_0011);
    // DAA result kept in BH before EBX was reloaded: check via a second run.
    let (stop, st) = x.run(&code[..7], &|_| {});
    done(&stop);
    assert_eq!((st.gpr[EBX] >> 8) & 0xff, 0x42);
    let (stop, st) = x.run(&code[13..17], &|_| {});
    done(&stop);
    assert_eq!(st.gpr[EBX] & 0xff, 0xff);
}

/// In-region loops, the indirect-call IC, inline L1 and `Policy::Proven`
/// (`PROOF_LOCAL_STACK` on `X86_ESP`) all compose cleanly in `Mode::X86`.
#[test]
fn i386_loops_ic_and_proven_policy() {
    let (_g, mut x) = x86_with(Options {
        in_region_loops: true,
        indirect_ic: true,
        inline_l1_indirect: true,
        policy: armor_core::policy::Policy::Proven,
        ..Options::default()
    });
    #[rustfmt::skip]
    let code = [
        0x31, 0xc0,                         // xor eax, eax
        0xb9, 0x64, 0x00, 0x00, 0x00,       // mov ecx, 100
        0x51,                               // L: push ecx
        0x03, 0x04, 0x24,                   // add eax, [esp]
        0x59,                               // pop ecx
        0xe2, 0xf9,                         // loop L
        0xbb, 0x18, 0x10, 0x40, 0x00,       // mov ebx, f
        0xff, 0xd3,                         // call ebx
        0xeb, 0x04,                         // jmp end
        0x8d, 0x40, 0x01,                   // f: lea eax, [eax+1]
        0xc3,                               // ret
    ];
    // f sits at EIP + 0x17.
    let mut code = code;
    code[15..19].copy_from_slice(&(EIP as u32 + 0x17).to_le_bytes());
    for _ in 0..3 {
        let (stop, st) = x.run(&code, &|_| {});
        done(&stop);
        assert_eq!(st.gpr[EAX], 5050 + 1);
        assert_eq!(st.esp(), ESP0);
    }
}

#[test]
fn i386_proven_local_stack_relaxes_non_escaping_and_keeps_escapes_tso() {
    use armor_core::policy::{PROOF_LOCAL_STACK, Policy, Provenance};

    let proven_opts = Options {
        mode: Mode::X86,
        guest_base: GUEST_BASE,
        policy: Policy::Proven,
        ..Options::default()
    };

    // 1. Non-escaping Win32 frame: local stack accesses relax to Plain; caller arg stays Tso.
    #[rustfmt::skip]
    let local_code = [
        0x55,                   // 00: push ebp          (Plain)
        0x89, 0xe5,             // 01: mov ebp, esp
        0x83, 0xec, 0x10,       // 03: sub esp, 0x10
        0x89, 0x45, 0xfc,       // 06: mov [ebp-4], eax  (Plain)
        0x89, 0x5c, 0x24, 0x04, // 09: mov [esp+4], ebx  (Plain)
        0x56,                   // 0d: push esi          (Plain)
        0x5f,                   // 0e: pop edi           (Plain)
        0x03, 0x45, 0xfc,       // 0f: add eax, [ebp-4]  (Plain)
        0x03, 0x44, 0x24, 0x04, // 12: add eax, [esp+4]  (Plain)
        0x03, 0x45, 0x08,       // 16: add eax, [ebp+8]  (Tso: caller arg!)
        0xc9,                   // 19: leave             (Plain)
    ];
    let c = armor_core::translate(&local_code, EIP, &proven_opts).unwrap();
    // `0x0e: pop edi` is store-to-load forwarded in registers by `opt` thanks to
    // `PROOF_LOCAL_STACK`, so 7 surviving local accesses are relaxed and caller
    // arg `0x16: add eax, [ebp+8]` stays strictly `Tso`.
    let relaxed_pcs: Vec<u64> = c.relaxed.iter().map(|r| r.pc - EIP).collect();
    assert_eq!(relaxed_pcs, [0x00, 0x06, 0x09, 0x0d, 0x0f, 0x12, 0x19]);
    assert!(
        c.relaxed
            .iter()
            .all(|r| r.why == Provenance::Proof(PROOF_LOCAL_STACK))
    );

    // 2. Escaped stack address: store before escape is Plain; escape store and all after stay Tso.
    #[rustfmt::skip]
    let escape_code = [
        0x83, 0xec, 0x10,       // 00: sub esp, 0x10
        0x89, 0x44, 0x24, 0x04, // 03: mov [esp+4], eax  (Plain)
        0x8d, 0x54, 0x24, 0x04, // 07: lea edx, [esp+4]
        0x89, 0x11,             // 0b: mov [ecx], edx    (Tso: escape!)
        0x89, 0x5c, 0x24, 0x08, // 0d: mov [esp+8], ebx  (Tso: post-escape)
        0x8b, 0x44, 0x24, 0x08, // 11: mov eax, [esp+8]  (Tso: post-escape)
        0x83, 0xc4, 0x10,       // 15: add esp, 0x10
    ];
    let c_esc = armor_core::translate(&escape_code, EIP, &proven_opts).unwrap();
    let esc_pcs: Vec<u64> = c_esc.relaxed.iter().map(|r| r.pc - EIP).collect();
    assert_eq!(esc_pcs, [0x03]);

    // Execute both snippets under Policy::Proven and verify exact architectural results.
    let (_g, mut x) = x86_with(Options {
        policy: armor_core::policy::Policy::Proven,
        ..Options::default()
    });
    x.put32(ESP0 + 4, 100); // [ebp+8] = [ESP0 - 4 + 8] = [ESP0 + 4]
    let (stop, st) = x.run(&local_code, &|st| {
        st.gpr[EAX] = 10;
        st.gpr[EBX] = 25;
        st.gpr[ESI] = 0x1234_5678;
        st.gpr[EBP] = 0xcafe_babe;
    });
    done(&stop);
    assert_eq!(st.gpr[EAX], 10 + 10 + 25 + 100);
    assert_eq!(st.gpr[EDI], 0x1234_5678);
    assert_eq!(st.gpr[EBP], 0xcafe_babe);
    assert_eq!(st.esp(), ESP0);

    let (stop, st) = x.run(&escape_code, &|st| {
        st.gpr[EAX] = 0xaaaa_1111;
        st.gpr[EBX] = 0xbbbb_2222;
        st.gpr[ECX] = u64::from(MEM + 0x200);
    });
    done(&stop);
    assert_eq!(st.gpr[EAX], 0xbbbb_2222);
    assert_eq!(x.get32(MEM + 0x200), ESP0 - 0x10 + 4);
    assert_eq!(st.esp(), ESP0);
}

#[test]
fn i386_x87_fnstenv_fldenv_fnsave_frstor_round_trip_and_faults() {
    let (_g, mut x) = x86();
    let env_buf = MEM + 0x200;
    let save_buf = MEM + 0x300;
    let env14_buf = MEM + 0x400;
    let save94_buf = MEM + 0x500;
    let out_f64 = MEM + 0x600;
    let cw_slot = MEM + 0x640;

    // 1. 32-bit 28-byte FNSTENV / FLDENV:
    //    Set custom FCW = 0x0240 (unmasked exceptions!), push 1.0 & pi,
    //    FNSTENV -> stores original FCW (0x0240) & masks FCW bits [5:0] (0x027f),
    //    clobber FCW to 0x0f7f, FLDENV -> restores FCW = 0x0240 & keeps ST(0..1)!
    x.put32(cw_slot, 0x0240);
    x.put32(cw_slot + 4, 0x0f7f);
    #[rustfmt::skip]
    let env_code = [
        0xd9, 0x2e,             // fldcw [esi]        (FCW = 0x0240)
        0xd9, 0xe8,             // fld1               (ST1 = 1.0)
        0xd9, 0xeb,             // fldpi              (ST0 = pi)
        0xd9, 0x37,             // fnstenv [edi]      (28B; masks FCW |= 0x3f -> 0x027f)
        0x9b, 0xd9, 0x7e, 0x08, // fstcw [esi+8]      (reads post-fnstenv FCW = 0x027f)
        0xd9, 0x6e, 0x04,       // fldcw [esi+4]      (clobber FCW = 0x0f7f)
        0xd9, 0x27,             // fldenv [edi]       (restores FCW = 0x0240, FSW, FTW)
        0xdd, 0x1b,             // fstp qword [ebx]   (pi)
        0xdd, 0x5b, 0x08,       // fstp qword [ebx+8] (1.0)
    ];
    let (stop, st) = x.run(&env_code, &|st| {
        st.gpr[ESI] = u64::from(cw_slot);
        st.gpr[EDI] = u64::from(env_buf);
        st.gpr[EBX] = u64::from(out_f64);
    });
    done(&stop);
    assert_eq!(x.get32(env_buf) & 0xffff, 0x0240, "saved FCW before mask");
    assert_eq!(
        x.get32(cw_slot + 8) & 0xffff,
        0x027f,
        "FCW masked after fnstenv"
    );
    assert_eq!(st.x87_fcw, 0x0240, "fldenv restored FCW");
    assert_eq!(f64::from_bits(x.get64(out_f64)), core::f64::consts::PI);
    assert_eq!(f64::from_bits(x.get64(out_f64 + 8)), 1.0);

    // 2. 32-bit 108-byte FNSAVE / FRSTOR round-trip (verifies FNINIT reset after FNSAVE!):
    x.put64(out_f64 + 0x20, (-42.625f64).to_bits());
    #[rustfmt::skip]
    let save_code = [
        0xd9, 0x2e,             // fldcw [esi]        (FCW = 0x0240)
        0xd9, 0xe8,             // fld1               (ST2 = 1.0)
        0xd9, 0xeb,             // fldpi              (ST1 = pi)
        0xdd, 0x43, 0x20,       // fld qword [ebx+32] (ST0 = -42.625)
        0xdd, 0x37,             // fnsave [edi]       (108B; resets FPU to FNINIT!)
        0xd9, 0x7e, 0x0c,       // fnstcw [esi+12]    (must be 0x037f!)
        0xdf, 0xe0,             // fnstsw ax          (must be 0x0000!)
        0xd9, 0xee,             // fldz               (dirty the stack before frstor)
        0xdd, 0x27,             // frstor [edi]       (restores FCW/FSW/FTW/ST0..2!)
        0xdd, 0x1b,             // fstp qword [ebx]   (-42.625)
        0xdd, 0x5b, 0x08,       // fstp qword [ebx+8] (pi)
        0xdd, 0x5b, 0x10,       // fstp qword [ebx+16](1.0)
    ];
    let (stop, st) = x.run(&save_code, &|st| {
        st.gpr[ESI] = u64::from(cw_slot);
        st.gpr[EDI] = u64::from(save_buf);
        st.gpr[EBX] = u64::from(out_f64);
    });
    done(&stop);
    assert_eq!(x.get32(save_buf) & 0xffff, 0x0240, "fnsave saved FCW");
    assert_eq!((x.get32(save_buf + 4) >> 11) & 7, 5, "fnsave saved TOP=5");
    assert_eq!(
        x.get32(cw_slot + 12) & 0xffff,
        0x037f,
        "fnsave must re-init FCW to 0x037f"
    );
    assert_eq!(st.gpr[EAX] & 0xffff, 0, "fnsave must re-init FSW to 0");
    assert_eq!(st.x87_fcw, 0x0240, "frstor restored FCW");
    assert_eq!(f64::from_bits(x.get64(out_f64)), -42.625);
    assert_eq!(f64::from_bits(x.get64(out_f64 + 8)), core::f64::consts::PI);
    assert_eq!(f64::from_bits(x.get64(out_f64 + 16)), 1.0);

    // 3. 16-bit (66h) 14-byte FNSTENV/FLDENV and 94-byte FNSAVE/FRSTOR round-trip:
    #[rustfmt::skip]
    let env14_save94_code = [
        0xd9, 0x2e,             // fldcw [esi]        (0x0240)
        0xd9, 0xe8,             // fld1
        0xd9, 0xeb,             // fldpi
        0x66, 0xd9, 0x37,       // fnstenv [edi]      (14B; masks FCW -> 0x027f)
        0x66, 0xd9, 0x27,       // fldenv [edi]       (14B; restores FCW = 0x0240)
        0x66, 0xdd, 0x31,       // fnsave [ecx]       (94B; resets FPU)
        0x66, 0xdd, 0x21,       // frstor [ecx]       (94B; restores ST0..1 + FCW)
        0xdd, 0x1b,             // fstp qword [ebx]   (pi)
        0xdd, 0x5b, 0x08,       // fstp qword [ebx+8] (1.0)
    ];
    let (stop, st) = x.run(&env14_save94_code, &|st| {
        st.gpr[ESI] = u64::from(cw_slot);
        st.gpr[EDI] = u64::from(env14_buf);
        st.gpr[ECX] = u64::from(save94_buf);
        st.gpr[EBX] = u64::from(out_f64);
    });
    done(&stop);
    assert_eq!(st.x87_fcw, 0x0240);
    assert_eq!(f64::from_bits(x.get64(out_f64)), core::f64::consts::PI);
    assert_eq!(f64::from_bits(x.get64(out_f64 + 8)), 1.0);

    // 4. I3 fault recovery: FNSAVE / FRSTOR / FLDENV straddling into unmapped page
    //    must fault with pre-instruction x87 state intact (FNSAVE must NOT have reset FPU!).
    let unmapped = MEM + MEM_LEN as u32;
    #[rustfmt::skip]
    let fnsave_fault = [
        0xd9, 0x2e, // fldcw [esi] (0x0240)
        0xd9, 0xe8, // fld1        (TOP=7, ST0=1.0)
        0xdd, 0x37, // fnsave [edi] -> faults at unmapped!
    ];
    let (stop, st) = x.run(&fnsave_fault, &|st| {
        st.gpr[ESI] = u64::from(cw_slot);
        st.gpr[EDI] = u64::from(unmapped - 64);
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 4),
        "{stop:?}"
    );
    assert_eq!(st.x87_fcw, 0x0240, "faulting fnsave must not reset FCW");
    assert_eq!((st.x87_fsw >> 11) & 7, 7, "faulting fnsave must keep TOP=7");
    assert_eq!(f64::from_bits(st.x87_st[7]), 1.0);

    #[rustfmt::skip]
    let frstor_fault = [
        0xd9, 0x2e, // fldcw [esi] (0x0240)
        0xd9, 0xe8, // fld1        (TOP=7, ST0=1.0)
        0xdd, 0x27, // frstor [edi] -> faults at unmapped!
    ];
    let (stop, st) = x.run(&frstor_fault, &|st| {
        st.gpr[ESI] = u64::from(cw_slot);
        st.gpr[EDI] = u64::from(unmapped - 64);
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 4),
        "{stop:?}"
    );
    assert_eq!(st.x87_fcw, 0x0240, "faulting frstor must keep FCW");
    assert_eq!((st.x87_fsw >> 11) & 7, 7, "faulting frstor must keep TOP=7");
    assert_eq!(f64::from_bits(st.x87_st[7]), 1.0);
}

#[test]
fn i386_push_pop_16bit_and_rep_string_edge_cases() {
    let (_g, mut x) = x86();
    // 1. 66h 16-bit push/pop + push/pop segment registers + pop word [esp]:
    #[rustfmt::skip]
    let push16_code = [
        0x66, 0x50,             // push ax          (ESP -= 2; [ESP] = 0x5678)
        0x66, 0x6a, 0xfb,       // pushw -5         (ESP -= 2; [ESP] = 0xfffb)
        0x66, 0x68, 0x34, 0x12, // pushw 0x1234     (ESP -= 2; [ESP] = 0x1234)
        0x66, 0x5b,             // pop bx           (BX = 0x1234; upper EBX kept!)
        0x66, 0x8f, 0x04, 0x24, // pop word [esp]   (pops 0xfffb, ESP += 2, writes [new_ESP] = 0xfffb!)
        0x66, 0x5a,             // pop dx           (DX = 0xfffb; ESP back to ESP0!)
        0x66, 0x1e,             // pushw ds         (ESP -= 2; [ESP] = 0x002b)
        0x66, 0x59,             // pop cx           (CX = 0x002b)
        0x1e,                   // push ds          (ESP -= 4; [ESP] = 0x0000002b)
        0x1f,                   // pop ds           (ESP += 4; flat no-op)
    ];
    let (stop, st) = x.run(&push16_code, &|st| {
        st.gpr[EAX] = 0x1122_5678;
        st.gpr[EBX] = 0xdead_0000;
        st.gpr[EDX] = 0xbeef_0000;
        st.gpr[ECX] = 0xaaaa_0000;
    });
    done(&stop);
    assert_eq!(st.esp(), ESP0);
    assert_eq!(st.gpr[EBX], 0xdead_1234);
    assert_eq!(st.gpr[EDX], 0xbeef_fffb);
    assert_eq!(st.gpr[ECX], 0xaaaa_002b);

    // 2. REP MOVSW / REP STOSW / REPE CMPSB / REPNE SCASB:
    for k in 0..8u32 {
        x.put32(MEM + 0x100 + 4 * k, 0x0002_0001 + k * 0x0002_0002);
    }
    x.mem.bytes_mut()[off(MEM + 0x300)..off(MEM + 0x305)].copy_from_slice(b"hello");
    x.mem.bytes_mut()[off(MEM + 0x310)..off(MEM + 0x315)].copy_from_slice(b"helXo");
    #[rustfmt::skip]
    let str_code = [
        0x66, 0xf3, 0xa5, // rep movsw (8 words = 16 bytes)
        0xf3, 0xa6,       // repe cmpsb (stops at index 3: 'l' != 'X')
    ];
    let (stop, st) = x.run(&str_code, &|st| {
        st.gpr[ESI] = u64::from(MEM + 0x100);
        st.gpr[EDI] = u64::from(MEM + 0x200);
        st.gpr[ECX] = 8;
    });
    done(&stop);
    for k in 0..4u32 {
        assert_eq!(x.get32(MEM + 0x200 + 4 * k), x.get32(MEM + 0x100 + 4 * k));
    }
    assert_eq!(st.gpr[ECX], 0);

    // REPE CMPSB mismatch at byte 3:
    let (stop, st) = x.run(&[0xf3, 0xa6], &|st| {
        st.gpr[ESI] = u64::from(MEM + 0x300);
        st.gpr[EDI] = u64::from(MEM + 0x310);
        st.gpr[ECX] = 5;
    });
    done(&stop);
    assert_eq!(st.gpr[ECX], 1, "stopped after byte 3 mismatch");
    assert_eq!(store_flags(&st) & 0x40, 0, "ZF clear on mismatch");

    // REPNE SCASB finds 'X' at byte 3:
    let (stop, st) = x.run(&[0xf2, 0xae], &|st| {
        st.gpr[EAX] = u64::from(b'X');
        st.gpr[EDI] = u64::from(MEM + 0x310);
        st.gpr[ECX] = 5;
    });
    done(&stop);
    assert_eq!(st.gpr[ECX], 1, "found 'X' at index 3");
    assert_ne!(store_flags(&st) & 0x40, 0, "ZF set when found");

    // 3. Mode::X86 with guest_base == 0 (WoW64 1:1 mapping): `rep movsb`/`rep stosd`
    //    must compile cleanly via inline `ExitKind::RepString` with 0 spills!
    for bytes in [
        &[0xf3u8, 0xa4][..],
        &[0xf3u8, 0xab][..],
        &[0x66u8, 0xf3, 0xa5][..],
    ] {
        let c = armor_core::translate(
            bytes,
            EIP,
            &Options {
                mode: Mode::X86,
                guest_base: 0,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(c.spills, 0, "rep {bytes:02x?} with guest_base=0 spills");
    }
}

#[test]
fn i386_fnstenv_fnsave_classify_zero_and_special_ftw_tags() {
    let (_g, mut x) = x86();
    // Reproducer A (Zero = 0b01): fninit; fldz; fnstenv [ebx]; mov eax, [ebx+8] -> ax = 0x7fff
    let code_zero = [0xdb, 0xe3, 0xd9, 0xee, 0xd9, 0x33, 0x8b, 0x43, 0x08];
    let (stop, st) = x.run(&code_zero, &|st| {
        st.gpr[EBX] = u64::from(MEM + 0x100);
    });
    done(&stop);
    assert_eq!(st.gpr[EAX] & 0xffff, 0x7fff, "Zero slot must tag as 0b01");

    // Reproducer B (Special +Inf = 0b10): fninit; fld1; fldz; fdivp; fnstenv [ebx]; mov eax, [ebx+8] -> ax = 0xbfff
    let code_inf = [
        0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xd9, 0x33, 0x8b, 0x43, 0x08,
    ];
    let (stop, st) = x.run(&code_inf, &|st| {
        st.gpr[EBX] = u64::from(MEM + 0x200);
    });
    done(&stop);
    assert_eq!(
        st.gpr[EAX] & 0xffff,
        0xbfff,
        "+Inf slot must tag as 0b10 Special"
    );

    // FNSAVE with Valid (1.0) in phys 7, Zero (0.0) in phys 6, Special (+Inf) in phys 5:
    // fninit; fld1; fldz; fld1; fldz; fdivp; fnsave [ebx]; mov eax, [ebx+8]
    // phys 7=0b00, phys 6=0b01, phys 5=0b10, phys 4..0=0b11 => 0b00_01_10_11_1111_1111 = 0x1bff
    let code_save = [
        0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xee, 0xd9, 0xe8, 0xd9, 0xee, 0xde, 0xf9, 0xdd, 0x33, 0x8b,
        0x43, 0x08,
    ];
    let (stop, st) = x.run(&code_save, &|st| {
        st.gpr[EBX] = u64::from(MEM + 0x300);
    });
    done(&stop);
    assert_eq!(
        st.gpr[EAX] & 0xffff,
        0x1bff,
        "FNSAVE FTW must classify Valid/Zero/Special/Empty per physical slot"
    );
}

#[test]
fn i386_bt_mem_reg_l4d2_negative_wrap_and_fault_recovery() {
    let (_g, mut x) = x86();

    // 1. Left 4 Dead 2 (filesystem_stdio.dll + 0x425CD) exact encodings:
    //    `0f ab 04 24` = `bts dword [esp], eax`
    //    `0f a3 04 24` = `bt dword [esp], eax`
    //    plus `btr`/`btc` and `lock bts`/`btr`/`btc` across positive and negative offsets.
    let base = ESP0; // 0x0010_7ff4 (inside [MEM, MEM + MEM_LEN))
    for off in [0i32, 15, 16, 31, 32, 65, -1, -16, -17, -32, -33, -65] {
        let word_addr = base.wrapping_add(((off >> 5) << 2) as u32);
        let bit_mask = 1u32 << ((off & 31) as u32);

        // Clear target word and neighbor words, then test BTS -> BT -> BTC -> BTR -> LOCK BTS.
        x.put32(word_addr, 0);

        // BTS [esp], eax (0f ab 04 24): old bit = 0 -> CF=0, ZF preserved (=1), bit becomes 1.
        let (stop, st) = x.run(&[0x0f, 0xab, 0x04, 0x24], &|st| {
            st.gpr[EAX] = u64::from(off as u32);
            load_flags(st, 0x43); // ZF=1, CF=1
        });
        done(&stop);
        assert_eq!(store_flags(&st) & 0x41, 0x40, "bts off={off}: CF=0, ZF=1");
        assert_eq!(x.get32(word_addr), bit_mask, "bts off={off}");

        // BT [esp], eax (0f a3 04 24): bit is now 1 -> CF=1, ZF preserved (=0), mem unchanged.
        let (stop, st) = x.run(&[0x0f, 0xa3, 0x04, 0x24], &|st| {
            st.gpr[EAX] = u64::from(off as u32);
            load_flags(st, 2); // ZF=0, CF=0
        });
        done(&stop);
        assert_eq!(store_flags(&st) & 0x41, 0x01, "bt off={off}: CF=1, ZF=0");
        assert_eq!(x.get32(word_addr), bit_mask, "bt must not modify mem");

        // BTC [esp], eax (0f bb 04 24): toggles 1 -> 0, CF=1, ZF preserved (=1).
        let (stop, st) = x.run(&[0x0f, 0xbb, 0x04, 0x24], &|st| {
            st.gpr[EAX] = u64::from(off as u32);
            load_flags(st, 0x42); // ZF=1, CF=0
        });
        done(&stop);
        assert_eq!(store_flags(&st) & 0x41, 0x41, "btc off={off}: CF=1, ZF=1");
        assert_eq!(x.get32(word_addr), 0, "btc off={off} cleared bit");

        // LOCK BTS [esp], eax (f0 0f ab 04 24): sets 0 -> 1, CF=0, ZF preserved (=1).
        let (stop, st) = x.run(&[0xf0, 0x0f, 0xab, 0x04, 0x24], &|st| {
            st.gpr[EAX] = u64::from(off as u32);
            load_flags(st, 0x43); // ZF=1, CF=1
        });
        done(&stop);
        assert_eq!(
            store_flags(&st) & 0x41,
            0x40,
            "lock bts off={off}: CF=0, ZF=1"
        );
        assert_eq!(x.get32(word_addr), bit_mask, "lock bts off={off}");

        // BTR [esp], eax (0f b3 04 24): clears 1 -> 0, CF=1, ZF preserved (=0).
        let (stop, st) = x.run(&[0x0f, 0xb3, 0x04, 0x24], &|st| {
            st.gpr[EAX] = u64::from(off as u32);
            load_flags(st, 2); // ZF=0, CF=0
        });
        done(&stop);
        assert_eq!(store_flags(&st) & 0x41, 0x01, "btr off={off}: CF=1, ZF=0");
        assert_eq!(x.get32(word_addr), 0, "btr off={off}");
    }

    // 2. 16-bit operand size in Mode::X86 (`66 0f ab 03` `bts word [ebx], ax`):
    //    ax = 0xffff (-1) -> byte_delta = -2, bit_idx = 15 (ignoring upper 16 bits of eax).
    //    ax = 0x8000 (i16::MIN = -32768) -> byte_delta = -0x1000, bit_idx = 0.
    let base16 = MEM + 0x4000;
    x.put32(base16 - 4, 0);
    let (stop, st) = x.run(&[0x66, 0x0f, 0xab, 0x03], &|st| {
        st.gpr[EBX] = u64::from(base16);
        st.gpr[EAX] = 0x1234_ffff;
    });
    done(&stop);
    assert_eq!(store_flags(&st) & 1, 0);
    assert_eq!(
        x.get32(base16 - 4),
        0x8000_0000,
        "16-bit -1 sets bit 15 of word at base-2"
    );

    x.put32(base16 - 0x1000, 0);
    let (stop, st) = x.run(&[0xf0, 0x66, 0x0f, 0xab, 0x03], &|st| {
        st.gpr[EBX] = u64::from(base16);
        st.gpr[EAX] = 0x5678_8000;
    });
    done(&stop);
    assert_eq!(store_flags(&st) & 1, 0);
    assert_eq!(
        x.get32(base16 - 0x1000),
        1,
        "16-bit i16::MIN sets bit 0 at base-0x1000"
    );

    // 3. 32-bit guest address wrap BEFORE guest_base:
    //    a) i32::MIN (-2^31 -> byte_delta = -0x1000_0000) with ebx = (MEM + 0x1000) + 0x1000_0000
    //       lands on MEM + 0x1000 bit 0.
    let target32 = MEM + 0x1000;
    x.put32(target32, 0);
    let (stop, st) = x.run(&[0x0f, 0xab, 0x03], &|st| {
        st.gpr[EBX] = u64::from(target32.wrapping_add(0x1000_0000));
        st.gpr[EAX] = 0x8000_0000;
    });
    done(&stop);
    assert_eq!(store_flags(&st) & 1, 0);
    assert_eq!(x.get32(target32), 1, "i32::MIN wrapped to target32 bit 0");

    //    b) Negative offset below guest address 0 wraps to 0xffff_fffc inside
    //       [GUEST_BASE, GUEST_BASE + 4 GiB), NEVER escaping below GUEST_BASE.
    let (stop, st) = x.run(&[0x0f, 0xa3, 0x03], &|st| {
        st.gpr[EBX] = 0;
        st.gpr[EAX] = (-32i32) as u32 as u64;
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP),
        "{stop:?}"
    );
    assert_eq!(
        st.rt[rt::W_FAULT_ADDR],
        GUEST_BASE + 0xffff_fffc,
        "negative offset past 0 must wrap in 32-bit guest space before guest_base"
    );

    // 4. Faulting eff_addr I3 state recovery (unlocked BTS and LOCK BTS):
    //    mov ecx, 0x12345678; bts [esp], eax (faults at MEM + MEM_LEN); mov edx, 0x99
    let unmapped = MEM + MEM_LEN as u32;
    for insn in [
        &[0x0fu8, 0xab, 0x04, 0x24][..],
        &[0xf0, 0x0f, 0xab, 0x04, 0x24],
    ] {
        let mut code = vec![0xb9, 0x78, 0x56, 0x34, 0x12]; // mov ecx, 0x12345678
        code.extend_from_slice(insn);
        code.extend_from_slice(&[0xba, 0x99, 0x00, 0x00, 0x00]); // mov edx, 0x99
        let (stop, st) = x.run(&code, &|st| {
            st.set_esp(unmapped - 4);
            st.gpr[EAX] = 32; // +4 bytes -> unmapped
            st.gpr[EDX] = 0xaaaa;
            load_flags(st, 0x43); // ZF=1, CF=1
        });
        assert!(
            matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 5),
            "{insn:02x?}: {stop:?}"
        );
        assert_eq!(st.gpr[ECX], 0x1234_5678);
        assert_eq!(st.gpr[EDX], 0xaaaa, "post-fault instruction must not run");
        assert_eq!(
            store_flags(&st) & 0x41,
            0x41,
            "CF and ZF must be recovered at FaultPoint"
        );
        assert_eq!(st.rt[rt::W_FAULT_ADDR], GUEST_BASE + u64::from(unmapped));
    }

    // 5. LOCK BT [esp], eax is still #UD per SDM.
    let (stop, _) = x.run(&[0xf0, 0x0f, 0xa3, 0x04, 0x24], &|_| {});
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::InvalidOpcode, rip } if rip == EIP),
        "LOCK BT must trap #UD: {stop:?}"
    );
}

/// BASS_FX.dll+0x1203B (`petite`): `66 9c 60` = PUSHFW; PUSHAD. PUSHFW and
/// POPFW move ESP by 2, POPFW keeps EFLAGS[31:16] (AC), and both fault with
/// ESP and EFLAGS untouched.
#[test]
fn i386_pushfw_popfw_bass_fx_petite_and_faults() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0xf9,                               // 00: stc
        0x66, 0x9c, 0x60,                   // 01: pushfw; pushad
        0xf8,                               // 04: clc
        0x61, 0x66, 0x9d,                   // 05: popad; popfw (CF back)
        0x68, 0x02, 0x02, 0x04, 0x00, 0x9d, // 08: push 0x40202; popfd (AC on)
        0x66, 0x6a, 0x01, 0x66, 0x9d,       // 0e: push word 1; popfw (CF on, AC kept)
        0x9c, 0x58,                         // 13: pushfd; pop eax
    ];
    let (stop, st) = x.run(&code, &|st| st.gpr[ESI] = 0x1234);
    done(&stop);
    assert_eq!(st.esp(), ESP0);
    assert_eq!(st.gpr[ESI], 0x1234);
    // PUSHAD ran 2 bytes below ESP0 and saw ESP0 - 2.
    assert_eq!(x.get32(ESP0 - 2 - 20), ESP0 - 2, "PUSHAD saw ESP - 2");
    assert_eq!(st.gpr[EAX] & 0x4_0203, 0x4_0203, "{:#x}", st.gpr[EAX]);
    assert_eq!(store_flags(&st) & 1, 1);

    // POPFW straddling the end of guest memory: #PF, nothing changes.
    let top = MEM + MEM_LEN as u32 - 1;
    let (stop, st) = x.run(&[0xf9, 0x66, 0x9d], &|st| st.set_esp(top));
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 1),
        "{stop:?}"
    );
    assert_eq!(st.esp(), top);
    assert_eq!(store_flags(&st) & 1, 1);
    // PUSHFW below guest memory: #PF with ESP unchanged.
    let (stop, st) = x.run(&[0x66, 0x9c], &|st| st.set_esp(MEM));
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP),
        "{stop:?}"
    );
    assert_eq!(st.esp(), MEM);
}

fn xmm_f32(v: [f32; 4]) -> u128 {
    v.iter()
        .enumerate()
        .fold(0, |a, (k, f)| a | u128::from(f.to_bits()) << (32 * k))
}

fn xmm_f64(v: [f64; 2]) -> u128 {
    u128::from(v[0].to_bits()) | u128::from(v[1].to_bits()) << 64
}

fn pi(lo: i32, hi: i32) -> u64 {
    u64::from(lo as u32) | u64::from(hi as u32) << 32
}

/// UnityPlayer.dll+0x14753: `cvttps2pi mm0, xmm0; cvttps2pi mm1, xmm1;
/// packssdw mm0, mm1`, then every other SSE<->MMX conversion: MXCSR.RC,
/// the `0x80000000` invalid result, lanes 2-3 ignored, MMX TOP/FTW, and
/// exact state on #PF, #GP (misaligned m128) and unmasked #XM.
#[test]
fn i386_unity_cvttps2pi_and_sse_mmx_conversions() {
    let (_g, mut x) = x86();
    let out = MEM + 0x10;
    let mut code = vec![
        0x0f, 0x2c, 0xc0, // cvttps2pi mm0, xmm0
        0x0f, 0x2c, 0xc9, // cvttps2pi mm1, xmm1
        0x0f, 0x6b, 0xc1, // packssdw mm0, mm1
        0x0f, 0x7f, 0x05, // movq [out], mm0
    ];
    code.extend_from_slice(&out.to_le_bytes());
    let (stop, st) = x.run(&code, &|st| {
        st.xmm[0] = xmm_f32([1.9, -2.7, f32::NAN, 7e9]);
        st.xmm[1] = xmm_f32([3e9, -0.5, 0.0, 0.0]);
    });
    done(&stop);
    assert_eq!(x.get64(out), 0x0000_8000_fffe_0001);
    assert_eq!(st.x87_st[1], pi(i32::MIN, 0));
    assert_eq!((st.x87_ftw, st.x87_fsw & 0x3800), (0, 0));
    assert_eq!(st.mxcsr & 0x3f, 0x21, "IE (3e9) + PE");
    // NaN and 7e9 in lanes 2-3 raise nothing.
    let (stop, st) = x.run(&[0x0f, 0x2c, 0xd2], &|st| {
        st.xmm[2] = xmm_f32([1.0, 2.0, f32::NAN, 7e9]);
    });
    done(&stop);
    assert_eq!((st.x87_st[2], st.mxcsr), (pi(1, 2), 0x1f80));

    // cvtps2pi mm2, xmm2 follows MXCSR.RC.
    for (rc, want) in [
        (0, pi(2, -2)),
        (1, pi(2, -3)),
        (2, pi(3, -2)),
        (3, pi(2, -2)),
    ] {
        let (stop, st) = x.run(&[0x0f, 0x2d, 0xd2], &|st| {
            st.mxcsr = 0x1f80 | rc << 13;
            st.xmm[2] = xmm_f32([2.5, -2.5, 0.0, 0.0]);
        });
        done(&stop);
        assert_eq!(st.x87_st[2], want, "rc {rc}");
    }

    // cvttpd2pi mm3, [m128]; cvtpd2pi mm4, xmm4; misaligned m128 is #GP.
    let pd = MEM + 0x20;
    x.put64(pd, 2.5f64.to_bits());
    x.put64(pd + 8, (-7.9f64).to_bits());
    let mut code = vec![0x66, 0x0f, 0x2c, 0x1d];
    code.extend_from_slice(&pd.to_le_bytes());
    code.extend_from_slice(&[0x66, 0x0f, 0x2d, 0xe4]);
    let (stop, st) = x.run(&code, &|st| st.xmm[4] = xmm_f64([1e10, -3.5]));
    done(&stop);
    assert_eq!(st.x87_st[3], pi(2, -7));
    assert_eq!(st.x87_st[4], pi(i32::MIN, -4));
    let mut code = vec![0x66, 0x0f, 0x2c, 0x1d];
    code.extend_from_slice(&(pd + 8).to_le_bytes());
    let (stop, st) = x.run(&code, &|st| st.x87_st[3] = 0x77);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Protection, rip } if rip == EIP),
        "{stop:?}"
    );
    assert_eq!((st.x87_st[3], st.x87_ftw), (0x77, 0xffff));

    // cvtpi2ps xmm0, mm1 keeps xmm0[127:64]; cvtpi2ps xmm5, [m64]; cvtpi2pd xmm6, mm1.
    let src = MEM + 0x30;
    x.put64(src, pi(5, -6));
    let mut code = vec![0x0f, 0x2a, 0xc1, 0x0f, 0x2a, 0x2d];
    code.extend_from_slice(&src.to_le_bytes());
    code.extend_from_slice(&[0x66, 0x0f, 0x2a, 0xf1]);
    let (stop, st) = x.run(&code, &|st| {
        st.x87_st[1] = pi(i32::MAX, -3);
        st.xmm[0] = u128::MAX;
    });
    done(&stop);
    assert_eq!(st.xmm[0] >> 64, u128::from(u64::MAX));
    assert_eq!(
        st.xmm[0] as u64,
        xmm_f32([2147483648.0, -3.0, 0.0, 0.0]) as u64
    );
    assert_eq!(st.xmm[5], xmm_f32([5.0, -6.0, 0.0, 0.0]));
    assert_eq!(st.xmm[6], xmm_f64([2147483647.0, -3.0]));
    assert_eq!(st.mxcsr & 0x3f, 0x20, "PE from 0x7fffffff -> f32");
    assert_eq!(st.x87_fsw & 0x3800, 0);

    // #PF on the memory source: the MMX register, FTW and XMM stay.
    let bad = MEM + MEM_LEN as u32;
    let mut code = vec![0x90, 0x0f, 0x2c, 0x05];
    code.extend_from_slice(&bad.to_le_bytes());
    let (stop, st) = x.run(&code, &|st| st.x87_st[0] = 0x1234);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 1),
        "{stop:?}"
    );
    assert_eq!((st.x87_st[0], st.x87_ftw), (0x1234, 0xffff));
    let mut code = vec![0x0f, 0x2a, 0x05];
    code.extend_from_slice(&bad.to_le_bytes());
    let (stop, st) = x.run(&code, &|st| st.xmm[0] = 0x55);
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP),
        "{stop:?}"
    );
    assert_eq!(st.xmm[0], 0x55);
    // Unmasked IM: #XM before the MMX write.
    let (stop, st) = x.run(&[0x90, 0x0f, 0x2c, 0xc0], &|st| {
        st.mxcsr = 0x1f80 & !(1 << 7);
        st.xmm[0] = xmm_f32([f32::NAN, 0.0, 0.0, 0.0]);
        st.x87_st[0] = 0x99;
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::SimdFp, rip } if rip == EIP + 1),
        "{stop:?}"
    );
    assert_eq!((st.x87_st[0], st.x87_ftw), (0x99, 0xffff));
}

/// LEGO Star Wars III-style x87 loops: per vec3,
/// `d2 = x² + y² + z²`, then MSVC's `fcom; fnstsw ax; test ah, 5; jp` and
/// `acc += d2` when `d2` is below a threshold. `loop`: one compare, an
/// in-region loop. `split`: 11 compares, a 67-instruction body that the
/// 64-instruction region cap splits in two (as in `LEGOCloneWars.exe`), so
/// every iteration runs two linked regions. Exact against an `f64` model
/// under the WoW64 options on MODERN and BASELINE (`!afp`); prints wall time
/// and the first region's host instructions and `mrs`/`msr FPCR|FPSR`.
#[test]
fn i386_x87_compare_branch_bench() {
    const N: u32 = 3000;
    const THR: u32 = 0x10_0040; // f32 thresholds
    let mut seed = 0x2468_ace1u32;
    let mut vals = Vec::with_capacity(3 * N as usize);
    for _ in 0..3 * N {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        vals.push((seed >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0);
    }
    let fp_sys = |w: &u32| {
        matches!(
            w & 0xffff_ffe0,
            0xd51b_4400 | 0xd53b_4400 | 0xd51b_4420 | 0xd53b_4420
        )
    };
    for (name, compares, passes) in [("loop", 1u32, 300u32), ("split", 11, 60)] {
        let thr: Vec<f32> = (0..compares).map(|k| 0.5 * (k + 1) as f32 + 2.0).collect();
        #[rustfmt::skip]
        let mut code = vec![
            0xbf, passes as u8, (passes >> 8) as u8, 0, 0, // mov edi, passes
            0xd9, 0xee,                         // fldz (acc)
            0xbe, 0x00, 0x01, 0x10, 0x00,       // O: mov esi, 0x100100
            0xb9, N as u8, (N >> 8) as u8, 0, 0, // mov ecx, N
            0xd9, 0x06,                         // L: fld dword [esi]
            0xd8, 0xc8,                         // fmul st0, st0
            0xd9, 0x46, 0x04,                   // fld dword [esi+4]
            0xd8, 0xc8,                         // fmul st0, st0
            0xde, 0xc1,                         // faddp st1, st0
            0xd9, 0x46, 0x08,                   // fld dword [esi+8]
            0xd8, 0xc8,                         // fmul st0, st0
            0xde, 0xc1,                         // faddp st1, st0 (d2, acc)
        ];
        let (o, l) = (7usize, 17usize);
        for k in 0..compares {
            let a = (THR + 4 * k).to_le_bytes();
            #[rustfmt::skip]
            code.extend_from_slice(&[
                0xd8, 0x15, a[0], a[1], a[2], a[3], // fcom dword [thr_k]
                0xdf, 0xe0,                         // fnstsw ax
                0xf6, 0xc4, 0x05,                   // test ah, 5
                0x7a, 0x02,                         // jp +2 (d2 >= thr or unordered)
                0xdc, 0xc1,                         // fadd st(1), st0
            ]);
        }
        // fstp st0; add esi, 12; dec ecx; jnz L (rel32); dec edi; jnz O (rel32)
        let jnz = |code: &mut Vec<u8>, to: usize| {
            code.extend_from_slice(&[0x0f, 0x85]);
            let rel = to as i32 - (code.len() as i32 + 4);
            code.extend_from_slice(&rel.to_le_bytes());
        };
        code.extend_from_slice(&[0xdd, 0xd8, 0x83, 0xc6, 0x0c, 0x49]);
        jnz(&mut code, l);
        code.push(0x4f);
        jnz(&mut code, o);
        code.extend_from_slice(&[0xdd, 0x1d, 0x08, 0x00, 0x10, 0x00]); // fstp qword [0x100008]
        let mut want = 0.0f64;
        for _ in 0..passes {
            for v in vals.chunks(3) {
                let (x, y, z) = (f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                let d2 = x * x + y * y + z * z;
                for &t in &thr {
                    if d2 < f64::from(t) {
                        want += d2;
                    }
                }
            }
        }
        for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
            let opts = Options {
                features,
                policy: armor_core::policy::Policy::Proven,
                fuel_poll: false,
                in_region_loops: true,
                ..Options::default()
            };
            let (_g, mut x) = x86_with(opts);
            for (k, t) in thr.iter().enumerate() {
                x.put32(THR + 4 * k as u32, t.to_bits());
            }
            for (k, v) in vals.iter().enumerate() {
                x.put32(MEM + 0x100 + 4 * k as u32, v.to_bits());
            }
            let t0 = std::time::Instant::now();
            let (stop, st) = x.run(&code, &|_| {});
            let dt = t0.elapsed();
            done(&stop);
            assert_eq!(st.gpr[ECX], 0);
            assert_eq!(
                f64::from_bits(x.get64(MEM + 8)),
                want,
                "{name} {features:?}"
            );
            // As the runtime compiles it: entered with the accumulator pushed.
            let c = armor_core::translate(
                &code[l..],
                EIP + l as u64,
                &Options {
                    mode: Mode::X86,
                    guest_base: GUEST_BASE,
                    x87_top: Some(7),
                    ..opts
                },
            )
            .unwrap();
            let words: Vec<u32> = c
                .code
                .chunks(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            let iters = u64::from(N * passes);
            eprintln!(
                "x87 compare-branch bench {name} afp={}: {:.2} ms, {:.2} ns/element, first region {} guest / {} host insts, {} mrs/msr FPCR|FPSR",
                features.afp,
                dt.as_secs_f64() * 1e3,
                dt.as_secs_f64() * 1e9 / iters as f64,
                c.guest_insts,
                words.len(),
                words.iter().filter(|w| fp_sys(w)).count(),
            );
        }
    }
}

/// WoW64 region options: a counted 32-bit loop
/// whose body is 111 instructions (12 groups of `add eax,[esi+4j]; xor;
/// rol; lea; imul; add; sub; movd; paddd`) compiles as one in-region loop
/// (the loop-closing extension past the 64-instruction cap), using the
/// homes of the absent `r8–r11`/`r13–r15`/`xmm8–15` as scratch. Every GPR,
/// `ESP` and `xmm0–7` match a model at the end and at a `#PF` in group `J`
/// of iteration `K` (I3: the first instruction of the group, exact state).
#[test]
fn i386_long_loop_uses_free_homes_and_faults_exactly() {
    const N: u32 = 9;
    const G: usize = 12;
    const END: u32 = MEM + MEM_LEN as u32;
    let mut code = vec![0xb9, N as u8, 0, 0, 0]; // mov ecx, N
    let top = code.len();
    let mut group_at = Vec::new();
    for j in 0..G {
        group_at.push(code.len());
        let (x, y) = (j as u8 % 8, (j as u8 + 1) % 8);
        #[rustfmt::skip]
        code.extend_from_slice(&[
            0x03, 0x46, 4 * j as u8,              // add eax, [esi+4j]
            0x31, 0xc3,                           // xor ebx, eax
            0xc1, 0xc3, 0x05,                     // rol ebx, 5
            0x8d, 0x54, 0x43, j as u8,            // lea edx, [ebx+eax*2+j]
            0x69, 0xd2, 0x37, 0x9e, 0x00, 0x00,   // imul edx, edx, 0x9e37
            0x01, 0xd7,                           // add edi, edx
            0x29, 0xd5,                           // sub ebp, edx
            0x66, 0x0f, 0x6e, 0xc2 | (x << 3),    // movd xmm{x}, edx
            0x66, 0x0f, 0xfe, 0xc0 | (y << 3) | x, // paddd xmm{y}, xmm{x}
        ]);
    }
    // add esi, 48; dec ecx; jnz top
    code.extend_from_slice(&[0x83, 0xc6, 0x30, 0x49, 0x0f, 0x85]);
    let rel = top as i32 - (code.len() as i32 + 4);
    code.extend_from_slice(&rel.to_le_bytes());

    #[derive(Clone, Copy, PartialEq, Debug)]
    struct M {
        r: [u32; 8],
        x: [[u32; 4]; 8],
    }
    let word = |a: u32| a.wrapping_mul(0x9e37_79b9).rotate_left(7) ^ 0x5bd1_e995;
    let init = |esi: u32| {
        let mut r = [0u32; 8];
        r[EAX] = 0x1234_5678;
        r[EBX] = 0x0bad_f00d;
        r[EDX] = 7;
        r[EBP] = 0xdead_beef;
        r[ESI] = esi;
        r[EDI] = 0x0101_0101;
        r[4] = ESP0;
        let mut x = [[0u32; 4]; 8];
        for (k, l) in x.iter_mut().enumerate() {
            *l = [k as u32, 0x10 + k as u32, 0x20 + k as u32, 0x30 + k as u32];
        }
        M { r, x }
    };
    // `groups` whole groups from `init`, `G` per iteration (+ loop tail).
    let model = |mut m: M, groups: usize| {
        let mut done = 0;
        'it: loop {
            for j in 0..G {
                if done == groups {
                    break 'it;
                }
                let (x, y) = (j % 8, (j + 1) % 8);
                m.r[EAX] = m.r[EAX].wrapping_add(word(m.r[ESI] + 4 * j as u32));
                m.r[EBX] = (m.r[EBX] ^ m.r[EAX]).rotate_left(5);
                m.r[EDX] = m.r[EBX]
                    .wrapping_add(m.r[EAX].wrapping_mul(2))
                    .wrapping_add(j as u32);
                m.r[EDX] = m.r[EDX].wrapping_mul(0x9e37);
                m.r[EDI] = m.r[EDI].wrapping_add(m.r[EDX]);
                m.r[EBP] = m.r[EBP].wrapping_sub(m.r[EDX]);
                m.x[x] = [m.r[EDX], 0, 0, 0];
                for l in 0..4 {
                    m.x[y][l] = m.x[y][l].wrapping_add(m.x[x][l]);
                }
                done += 1;
            }
            m.r[ESI] = m.r[ESI].wrapping_add(48);
            m.r[ECX] = m.r[ECX].wrapping_sub(1);
            if m.r[ECX] == 0 {
                break;
            }
        }
        m
    };
    let xmm = |l: [u32; 4]| {
        u128::from(l[0]) | u128::from(l[1]) << 32 | u128::from(l[2]) << 64 | u128::from(l[3]) << 96
    };
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let opts = Options {
            features,
            policy: armor_core::policy::Policy::Proven,
            fuel_poll: false,
            in_region_loops: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            ..Options::default()
        };
        let c = armor_core::translate(
            &code[top..],
            EIP + top as u64,
            &Options {
                mode: Mode::X86,
                guest_base: GUEST_BASE,
                ..opts
            },
        )
        .unwrap();
        assert_eq!(c.guest_insts, 9 * G + 3, "one region per iteration");
        assert!(c.exits.iter().any(|e| e.target == EIP + top as u64));
        let (_g, mut x) = x86_with(opts);
        for a in (MEM + 0x8000..END).step_by(4) {
            x.put32(a, word(a));
        }
        // (fault iteration K, group J) or a full run.
        for fault in [None, Some((0u32, 0usize)), Some((3, 5)), Some((8, 11))] {
            let esi = match fault {
                None => MEM + 0x8000,
                Some((k, j)) => END - 48 * k - 4 * j as u32,
            };
            let m0 = M {
                r: {
                    let mut r = init(esi).r;
                    r[ECX] = N;
                    r
                },
                ..init(esi)
            };
            let want = match fault {
                None => model(m0, usize::MAX),
                Some((k, j)) => model(m0, k as usize * G + j),
            };
            let i0 = init(esi);
            let (stop, st) = x.run(&code, &|st| {
                for r in [EAX, EBX, EDX, EBP, ESI, EDI] {
                    st.gpr[r] = u64::from(i0.r[r]);
                }
                for (k, l) in i0.x.iter().enumerate() {
                    st.xmm[k] = xmm(*l);
                }
            });
            let w = format!("{features:?} fault {fault:?}");
            match fault {
                None => done(&stop),
                Some((_, j)) => assert!(
                    matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + group_at[j] as u64),
                    "{w}: {stop:?}"
                ),
            }
            for r in [EAX, ECX, EDX, EBX, EBP, ESI, EDI] {
                assert_eq!(st.gpr[r] as u32, want.r[r], "{w}: gpr[{r}]");
            }
            assert_eq!(st.esp(), ESP0, "{w}: ESP");
            for k in 0..8 {
                assert_eq!(st.xmm[k], xmm(want.x[k]), "{w}: xmm{k}");
            }
        }
    }
}

/// The LEGO-shaped x87 loop of `i386_x87_compare_branch_bench` (`loop`:
/// one diamond per element) under the WoW64 region options, with the x87
/// stack cached across the diamond: a `#PF` at the top of element `k`
/// (`mov edi, [edi]` walks a pointer chain that ends after `k` hops) leaves `ST0`
/// = the exact sum of the first `k` elements, `TOP` = 7, one valid tag.
#[test]
fn i386_x87_cached_loop_faults_exactly() {
    const N: u32 = 40;
    let vals: Vec<f32> = (0..3 * N).map(|i| (i as f32 * 0.37).sin() * 1.5).collect();
    #[rustfmt::skip]
    let mut code = vec![
        0xd9, 0xee,                         // fldz (acc)
        0xbe, 0x00, 0x01, 0x10, 0x00,       // mov esi, 0x100100
        0xb9, N as u8, 0, 0, 0,             // mov ecx, N
    ];
    let l = code.len();
    #[rustfmt::skip]
    code.extend_from_slice(&[
        0x8b, 0x3f,                         // L: mov edi, [edi]
        0xd9, 0x06, 0xd8, 0xc8,             // fld dword [esi]; fmul st0, st0
        0xd9, 0x46, 0x04, 0xd8, 0xc8,       // fld dword [esi+4]; fmul
        0xde, 0xc1,                         // faddp
        0xd9, 0x46, 0x08, 0xd8, 0xc8,       // fld dword [esi+8]; fmul
        0xde, 0xc1,                         // faddp (d2, acc)
        0xd8, 0x15, 0x40, 0x00, 0x10, 0x00, // fcom dword [0x100040]
        0xdf, 0xe0, 0xf6, 0xc4, 0x05,       // fnstsw ax; test ah, 5
        0x7a, 0x02, 0xdc, 0xc1,             // jp +2; fadd st(1), st0
        0xdd, 0xd8, 0x83, 0xc6, 0x0c, 0x49, // fstp st0; add esi, 12; dec ecx
        0x0f, 0x85,
    ]);
    let rel = l as i32 - (code.len() as i32 + 4);
    code.extend_from_slice(&rel.to_le_bytes());
    let thr = 2.0f32;
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let opts = Options {
            features,
            policy: armor_core::policy::Policy::Proven,
            fuel_poll: false,
            in_region_loops: true,
            indirect_ic: true,
            inline_l1_indirect: true,
            ..Options::default()
        };
        let (_g, mut x) = x86_with(opts);
        x.put32(MEM + 0x40, thr.to_bits());
        for (k, v) in vals.iter().enumerate() {
            x.put32(MEM + 0x100 + 4 * k as u32, v.to_bits());
        }
        for k in [1u32, 7, 39] {
            // Element `e` loads the word at `MEM + 0xffc + 4e` (a chain of
            // pointers to the next word); the one element `k - 1` loads is 0,
            // so the load at the top of element `k` faults.
            for e in 0..N {
                let a = MEM + 0xffc + 4 * e;
                x.put32(a, if e == k - 1 { 0 } else { a + 4 });
            }
            let mut acc = 0.0f64;
            for v in vals.chunks(3).take(k as usize) {
                let (a, b, c) = (f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                let d2 = a * a + b * b + c * c;
                if d2 < f64::from(thr) {
                    acc += d2;
                }
            }
            let (stop, st) = x.run(&code, &|st| st.gpr[EDI] = u64::from(MEM + 0xffc));
            let w = format!("{features:?} k={k}");
            assert!(
                matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + l as u64),
                "{w}: {stop:?}"
            );
            assert_eq!(st.gpr[ECX] as u32, N - k, "{w}: ECX");
            assert_eq!(st.gpr[ESI] as u32, 0x100100 + 12 * k, "{w}: ESI");
            assert_eq!((st.x87_fsw >> 11) & 7, 7, "{w}: TOP");
            assert_eq!(f64::from_bits(st.x87_st[7]), acc, "{w}: ST0");
            for p in 0..7 {
                assert_eq!((st.x87_ftw >> (2 * p)) & 3, 3, "{w}: R{p} empty");
            }
            assert_ne!((st.x87_ftw >> 14) & 3, 3, "{w}: R7 valid");
        }
    }
}
/// Stores after `fld` with the x87 stack dirty in registers: every store's
/// fault stub writes the same state back, so the backend keeps one body and
/// the others only set their `EIP` (`backend/stubs.rs`). A `#PF` at each
/// store still reports that store, the stores before it done, and the cached
/// x87 stack (`ST0` = `[esi+4]`, `ST1` = `[esi]`, `TOP` = 6).
#[test]
fn i386_shared_x87_fault_stubs_fault_exactly() {
    #[rustfmt::skip]
    let code = [
        0xd9, 0x06,                         // fld dword [esi]
        0xd9, 0x46, 0x04,                   // fld dword [esi+4]
        0x89, 0x08,                         // mov [eax], ecx
        0x89, 0x0b,                         // mov [ebx], ecx
        0x89, 0x0a,                         // mov [edx], ecx
        0x89, 0x0f,                         // mov [edi], ecx
        0xdd, 0xd8, 0xdd, 0xd8,             // fstp st0; fstp st0
    ];
    let stores = [5u64, 7, 9, 11];
    for features in [armor_core::Features::MODERN, armor_core::Features::BASELINE] {
        let opts = Options {
            features,
            policy: armor_core::policy::Policy::Proven,
            fuel_poll: false,
            in_region_loops: true,
            ..Options::default()
        };
        let (_g, mut x) = x86_with(opts);
        x.put32(MEM + 0x10, 1.25f32.to_bits());
        x.put32(MEM + 0x14, (-3.5f32).to_bits());
        for (k, &at) in stores.iter().enumerate() {
            for j in 0..4 {
                x.put32(MEM + 0x100 + 4 * j, 0);
            }
            let (stop, st) = x.run(&code, &|st| {
                st.gpr[ESI] = u64::from(MEM + 0x10);
                st.gpr[ECX] = 0x1234_5678;
                // Store `k` writes to the unmapped page at 0.
                for (j, r) in [EAX, EBX, EDX, EDI].into_iter().enumerate() {
                    st.gpr[r] = if j == k {
                        0
                    } else {
                        u64::from(MEM + 0x100 + 4 * j as u32)
                    };
                }
            });
            let w = format!("{features:?} store {k}");
            assert!(
                matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + at),
                "{w}: {stop:?}"
            );
            for j in 0..4u32 {
                let want = if (j as usize) < k { 0x1234_5678 } else { 0 };
                assert_eq!(x.get32(MEM + 0x100 + 4 * j), want, "{w}: store {j}");
            }
            assert_eq!((st.x87_fsw >> 11) & 7, 6, "{w}: TOP");
            assert_eq!(f64::from_bits(st.x87_st[6]), -3.5, "{w}: ST0");
            assert_eq!(f64::from_bits(st.x87_st[7]), 1.25, "{w}: ST1");
            assert_eq!(st.x87_ftw & 0xfff, 0xfff, "{w}: R0-R5 empty");
            assert_eq!((st.x87_ftw >> 12) & 3, 0, "{w}: R6 valid");
            assert_eq!((st.x87_ftw >> 14) & 3, 0, "{w}: R7 valid");
        }
    }
}

// ------------------------------------------------------------------
// The ISA-sweep gaps (`isa_gap_tests.rs`) in `Mode::X86`.
// Software models stand in for Rosetta, which only runs x86-64 code.
// ------------------------------------------------------------------

fn fault_at_eip(stop: &Stop, reason: Reason) {
    assert!(
        matches!(stop, Stop::Fault { reason: r, rip } if *r == reason && *rip == EIP),
        "{stop:?}"
    );
}

fn put_bytes(x: &mut X86, addr: u32, b: &[u8]) {
    x.mem.bytes_mut()[off(addr)..off(addr) + b.len()].copy_from_slice(b);
}

fn get_bytes(x: &X86, addr: u32, n: usize) -> Vec<u8> {
    x.mem.bytes()[off(addr)..off(addr) + n].to_vec()
}

#[test]
fn i386_crc32_matches_the_castagnoli_model_and_faults_cleanly() {
    use super::isa_gap_tests::crc32c;
    let (_g, mut x) = x86();
    let data: [u8; 8] = [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0];
    let src = MEM + 0x40;
    put_bytes(&mut x, src, &data);
    let forms: [(&[u8], usize, bool); 6] = [
        (&[0xf2, 0x0f, 0x38, 0xf0, 0xc1], 1, true), // crc32 eax, cl
        (&[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1], 2, true), // crc32 eax, cx
        (&[0xf2, 0x0f, 0x38, 0xf1, 0xc1], 4, true), // crc32 eax, ecx
        (&[0xf2, 0x0f, 0x38, 0xf0, 0x03], 1, false), // crc32 eax, [ebx]
        (&[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0x03], 2, false),
        (&[0xf2, 0x0f, 0x38, 0xf1, 0x03], 4, false),
    ];
    for (code, n, reg) in forms {
        let (stop, st) = x.run(code, &|st| {
            st.gpr[EAX] = 0xdead_beef;
            st.gpr[ECX] = 0x9abc_def0;
            st.gpr[EBX] = u64::from(src);
        });
        done(&stop);
        let bytes: Vec<u8> = if reg {
            0x9abc_def0u32.to_le_bytes()[..n].to_vec()
        } else {
            data[..n].to_vec()
        };
        assert_eq!(
            st.gpr[EAX],
            u64::from(crc32c(0xdead_beef, &bytes)),
            "crc32 n={n} reg={reg}"
        );
        assert_eq!(st.gpr[ECX], 0x9abc_def0);
    }
    // Source on the unmapped page right after the buffer: #PF, destination untouched.
    let (stop, st) = x.run(&[0xf2, 0x0f, 0x38, 0xf1, 0x03], &|st| {
        st.gpr[EAX] = 0x1234_5678;
        st.gpr[EBX] = u64::from(MEM + MEM_LEN as u32);
    });
    fault_at_eip(&stop, Reason::Access);
    assert_eq!(st.gpr[EAX], 0x1234_5678);
}

#[test]
fn i386_phminposuw_mpsadbw_and_alignment() {
    use super::isa_gap_tests::{mpsadbw_model, pack_u16, phminposuw_model};
    let (_g, mut x) = x86();
    let lanes = [9u16, 3, 3, 7, 3, 8, 1, 1];
    let v = pack_u16(lanes);
    let m = MEM + 0x40;
    put_bytes(&mut x, m, &v.to_le_bytes());
    for (code, reg) in [
        (&[0x66, 0x0f, 0x38, 0x41, 0xc1][..], true), // phminposuw xmm0, xmm1
        (&[0x66, 0x0f, 0x38, 0x41, 0x03][..], false), // phminposuw xmm0, [ebx]
    ] {
        let (stop, st) = x.run(code, &|st| {
            st.xmm[0] = !0;
            st.xmm[1] = v;
            st.gpr[EBX] = u64::from(m);
        });
        done(&stop);
        assert_eq!(st.xmm[0], phminposuw_model(lanes), "phminposuw reg={reg}");
        assert_eq!(st.xmm[0], 1 | 6 << 16);
    }
    // Misaligned legacy m128: #GP.
    let (stop, st) = x.run(&[0x66, 0x0f, 0x38, 0x41, 0x03], &|st| {
        st.xmm[0] = 7;
        st.gpr[EBX] = u64::from(m + 8);
    });
    fault_at_eip(&stop, Reason::Protection);
    assert_eq!(st.xmm[0], 7);

    let a: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
    let b: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(91).wrapping_add(200));
    put_bytes(&mut x, m + 0x20, &b);
    for imm in 0..=255u8 {
        for code in [
            vec![0x66, 0x0f, 0x3a, 0x42, 0xc1, imm], // mpsadbw xmm0, xmm1, imm
            vec![0x66, 0x0f, 0x3a, 0x42, 0x03, imm], // mpsadbw xmm0, [ebx], imm
        ] {
            let mem_form = code[4] == 0x03;
            let (stop, st) = x.run(&code, &|st| {
                st.xmm[0] = u128::from_le_bytes(a);
                st.xmm[1] = u128::from_le_bytes(b);
                st.gpr[EBX] = u64::from(m + 0x20);
            });
            done(&stop);
            assert_eq!(
                st.xmm[0],
                pack_u16(mpsadbw_model(a, b, imm)),
                "mpsadbw imm={imm:#x} mem={mem_form}"
            );
        }
    }
}

#[test]
fn i386_maskmovdqu_fs_override_and_page_edge() {
    let (_g, mut x) = x86();
    let data = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
    // maskmovdqu xmm0, xmm1 -> [edi]; only the even bytes.
    let mask = 0x0080_0080_0080_0080_0080_0080_0080_0080u128;
    let at = MEM + 0x100;
    let (stop, _) = x.run(&[0x66, 0x0f, 0xf7, 0xc1], &|st| {
        st.xmm[0] = data;
        st.xmm[1] = mask;
        st.gpr[EDI] = u64::from(at);
    });
    done(&stop);
    let got = get_bytes(&x, at, 16);
    let want: Vec<u8> = (0..16u8).map(|k| if k % 2 == 0 { k } else { 0 }).collect();
    assert_eq!(got, want);
    // FS override: the TEB base plus EDI.
    let (stop, _) = x.run(&[0x64, 0x66, 0x0f, 0xf7, 0xc1], &|st| {
        st.xmm[0] = data;
        st.xmm[1] = 0x80;
        st.gpr[EDI] = 0x20;
    });
    done(&stop);
    assert_eq!(x.mem.bytes()[off(TEB + 0x20)], 0);
    let (stop, _) = x.run(&[0x64, 0x66, 0x0f, 0xf7, 0xc1], &|st| {
        st.xmm[0] = 0x77;
        st.xmm[1] = 0x80;
        st.gpr[EDI] = 0x20;
    });
    done(&stop);
    assert_eq!(x.mem.bytes()[off(TEB + 0x20)], 0x77);
    // Page edge: masked-off bytes on the unmapped page do not fault; an active one does.
    let edge = MEM + MEM_LEN as u32 - 8;
    let (stop, _) = x.run(&[0x66, 0x0f, 0xf7, 0xc1], &|st| {
        st.xmm[0] = data;
        st.xmm[1] = 0x8080_8080_8080_8080;
        st.gpr[EDI] = u64::from(edge);
    });
    done(&stop);
    assert_eq!(get_bytes(&x, edge, 8), [0, 1, 2, 3, 4, 5, 6, 7]);
    let (stop, _) = x.run(&[0x66, 0x0f, 0xf7, 0xc1], &|st| {
        st.xmm[0] = data;
        st.xmm[1] = 0x80u128 << 64;
        st.gpr[EDI] = u64::from(edge);
    });
    fault_at_eip(&stop, Reason::Access);
}

#[test]
fn i386_fbld_fbstp_clflush_jcxz_and_lock_neg() {
    use super::isa_gap_tests::{bcd_bytes, fbld_model, fbstp_model};
    let (_g, mut x) = x86();
    let m = MEM + 0x40;
    // fld qword [ebx]; fbstp [ebx+0x20]
    for rc in 0..4u8 {
        for v in [
            0.0,
            -0.0,
            2.5,
            -2.5,
            0.3,
            -0.7,
            123456789.5,
            1e18,
            f64::NAN,
            -1e17,
        ] {
            put_bytes(&mut x, m, &f64::to_le_bytes(v));
            let (stop, st) = x.run(&[0xdd, 0x03, 0xdf, 0x73, 0x20], &|st| {
                st.gpr[EBX] = u64::from(m);
                st.x87_fcw = 0x037f | u16::from(rc) << 10;
            });
            done(&stop);
            assert_eq!(
                get_bytes(&x, m + 0x20, 10),
                fbstp_model(v, rc),
                "fbstp {v:e} rc={rc}"
            );
            assert_eq!(st.x87_ftw, 0xffff, "fbstp pops");
        }
    }
    // fbld [ebx]; fstp qword [ebx+0x20]
    for (n, neg) in [
        (0u64, false),
        (0, true),
        (42, true),
        (999_999_999_999_999_999, false),
    ] {
        let b = bcd_bytes(n, neg);
        put_bytes(&mut x, m, &b);
        let (stop, st) = x.run(&[0xdf, 0x23, 0xdd, 0x5b, 0x20], &|st| {
            st.gpr[EBX] = u64::from(m);
        });
        done(&stop);
        let got = f64::from_le_bytes(get_bytes(&x, m + 0x20, 8).try_into().unwrap());
        assert_eq!(got.to_bits(), fbld_model(b, 0).to_bits(), "fbld {n} {neg}");
        assert_eq!(st.x87_ftw, 0xffff);
    }
    // Faults leave the stack alone.
    let bad = MEM + MEM_LEN as u32;
    let (stop, st) = x.run(&[0xdf, 0x23], &|st| st.gpr[EBX] = u64::from(bad));
    fault_at_eip(&stop, Reason::Access);
    assert_eq!(st.x87_ftw, 0xffff);
    let (stop, st) = x.run(&[0xd9, 0xe8, 0xdf, 0x33], &|st| {
        st.gpr[EBX] = u64::from(bad)
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 2),
        "{stop:?}"
    );
    assert_eq!(st.x87_ftw, 0x3fff);

    // clflush [ebx]: reads its byte, faults on an unmapped page.
    let (stop, _) = x.run(&[0x0f, 0xae, 0x3b], &|st| st.gpr[EBX] = u64::from(m));
    done(&stop);
    let (stop, _) = x.run(&[0x0f, 0xae, 0x3b], &|st| st.gpr[EBX] = u64::from(bad));
    fault_at_eip(&stop, Reason::Access);

    // 67h jcxz over `inc eax`: only CX counts.
    let jcxz = [0x67, 0xe3, 0x01, 0x40, 0x43];
    for (ecx, taken) in [
        (0u64, true),
        (0x1234_0000, true),
        (1, false),
        (0x0001_8000, false),
    ] {
        let (stop, st) = x.run(&jcxz, &|st| st.gpr[ECX] = ecx);
        done(&stop);
        assert_eq!(
            (st.gpr[EAX], st.gpr[EBX]),
            (u64::from(!taken), 1),
            "ecx={ecx:#x}"
        );
    }

    // lock neg: value, flags (CF ZF SF OF), width.
    for (code, n) in [
        (&[0xf0, 0xf6, 0x1b][..], 1usize),
        (&[0xf0, 0x66, 0xf7, 0x1b][..], 2),
        (&[0xf0, 0xf7, 0x1b][..], 4),
    ] {
        for v in [
            0u32,
            1,
            0x7f,
            0x80,
            0x7fff,
            0x8000,
            0xffff,
            0x8000_0000,
            0xdead_beef,
        ] {
            put_bytes(&mut x, m, &0xaaaa_aaaau32.to_le_bytes());
            put_bytes(&mut x, m, &v.to_le_bytes()[..n]);
            let (stop, st) = x.run(code, &|st| st.gpr[EBX] = u64::from(m));
            done(&stop);
            let mask = if n == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * n)) - 1
            };
            let v = v & mask;
            let r = v.wrapping_neg() & mask;
            let sign = 1u32 << (8 * n - 1);
            let mut want_mem = 0xaaaa_aaaau32.to_le_bytes();
            want_mem[..n].copy_from_slice(&r.to_le_bytes()[..n]);
            assert_eq!(get_bytes(&x, m, 4), want_mem, "lock neg n={n} v={v:#x}");
            let flags = store_flags(&st);
            assert_eq!(flags & 1 != 0, v != 0, "CF n={n} v={v:#x}");
            assert_eq!(flags & 0x40 != 0, r == 0, "ZF n={n} v={v:#x}");
            assert_eq!(flags & 0x80 != 0, r & sign != 0, "SF n={n} v={v:#x}");
            assert_eq!(flags & 0x800 != 0, v == sign, "OF n={n} v={v:#x}");
        }
    }
    let (stop, _) = x.run(&[0xf0, 0xf7, 0x1b], &|st| st.gpr[EBX] = u64::from(bad));
    fault_at_eip(&stop, Reason::Access);
}

#[test]
fn i386_linux_syscall_traps_and_default_wow64_behavior() {
    // 1. Default (`linux_syscall: false`, Windows WoW64):
    //    `int 0x80` raises #GP (`Reason::Protection` at EIP); `sysenter` is untranslated.
    {
        let (_g, mut x) = x86();
        let (stop, _) = x.run(&[0xcd, 0x80], &|_| {});
        fault_at_eip(&stop, Reason::Protection);
        let (stop, _) = x.run(&[0x0f, 0x34], &|_| {});
        assert!(
            matches!(
                stop,
                Stop::Translate {
                    pc,
                    error: armor_core::Error::Unsupported { .. }
                } if pc == EIP
            ),
            "{stop:?}"
        );
    }

    // 2. `linux_syscall: true`: `int 0x80` -> `Reason::LinuxInt80` and
    //    `sysenter` -> `Reason::LinuxSysenter`, both at `next_ip`, with exact
    //    32-bit GPRs, ESP, flags, and x87 flushed, and clean resume at `rip`.
    let (_g, mut x) = x86_with(Options {
        linux_syscall: true,
        ..Options::default()
    });

    // int 0x80: mov eax, 4; mov ebx, 1; sub ecx, 1; int 0x80; add eax, ebx
    #[rustfmt::skip]
    let int80_code = [
        0xb8, 0x04, 0x00, 0x00, 0x00,       // 00: mov eax, 4 (SYS_write)
        0xbb, 0x01, 0x00, 0x00, 0x00,       // 05: mov ebx, 1
        0x83, 0xe9, 0x01,                   // 0a: sub ecx, 1 (0 -> -1: CF,PF,AF,SF)
        0xfd,                               // 0d: std (DF = 1)
        0xcd, 0x80,                         // 0e: int 0x80 (next_ip = +0x10)
        0x01, 0xd8,                         // 10: add eax, ebx
    ];
    let (stop, st) = x.run(&int80_code, &|st| {
        st.gpr[ECX] = 0;
        st.gpr[EDX] = 0x1234_5678;
        st.gpr[ESI] = 0x2345_6789;
        st.gpr[EDI] = 0x3456_789a;
        st.gpr[EBP] = 0x4567_89ab;
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::LinuxInt80, rip } if rip == EIP + 0x10),
        "{stop:?}"
    );
    assert_eq!(st.gpr[EAX], 4);
    assert_eq!(st.gpr[EBX], 1);
    assert_eq!(st.gpr[ECX], 0xffff_ffff);
    assert_eq!(st.gpr[EDX], 0x1234_5678);
    assert_eq!(st.gpr[ESI], 0x2345_6789);
    assert_eq!(st.gpr[EDI], 0x3456_789a);
    assert_eq!(st.gpr[EBP], 0x4567_89ab);
    assert_eq!(st.esp(), ESP0);
    // CF(0) | bit1(1) | PF(2) | AF(4) | SF(7) | DF(10)
    assert_eq!(
        store_flags(&st),
        (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 7) | (1 << 10)
    );
    // Simulate kernel return value in EAX and resume at `rip`.
    {
        let t = x.f.thread.as_mut().unwrap();
        t.state.gpr[EAX] = 42;
        t.state.fuel = FUEL;
    }
    let (stop, st) = x.go(&int80_code);
    done(&stop);
    assert_eq!(st.gpr[EAX], 43);
    assert_eq!(st.esp(), ESP0);

    // sysenter: push ebp; mov ebp, esp; sysenter; pop ebp
    #[rustfmt::skip]
    let sysenter_code = [
        0x55,                               // 00: push ebp
        0x89, 0xe5,                         // 01: mov ebp, esp
        0xb8, 0xfc, 0x00, 0x00, 0x00,       // 03: mov eax, 252 (SYS_exit_group)
        0x0f, 0x34,                         // 08: sysenter (next_ip = +0x0a)
        0x5d,                               // 0a: pop ebp
    ];
    let (stop, st) = x.run(&sysenter_code, &|st| {
        st.gpr[EBX] = 0x11;
        st.gpr[ECX] = 0x22;
        st.gpr[EDX] = 0x33;
        st.gpr[ESI] = 0x44;
        st.gpr[EDI] = 0x55;
        st.gpr[EBP] = 0xdead_beef;
        load_flags(st, 0x847); // CF|bit1|PF|ZF|OF
    });
    assert!(
        matches!(stop, Stop::Fault { reason: Reason::LinuxSysenter, rip } if rip == EIP + 0x0a),
        "{stop:?}"
    );
    assert_eq!(st.gpr[EAX], 252);
    assert_eq!(st.gpr[EBX], 0x11);
    assert_eq!(st.gpr[ECX], 0x22);
    assert_eq!(st.gpr[EDX], 0x33);
    assert_eq!(st.gpr[ESI], 0x44);
    assert_eq!(st.gpr[EDI], 0x55);
    assert_eq!(st.gpr[EBP], u64::from(ESP0 - 4));
    assert_eq!(st.esp(), ESP0 - 4);
    assert_eq!(x.get32(ESP0 - 4), 0xdead_beef);
    assert_eq!(store_flags(&st), 0x847);
    {
        let t = x.f.thread.as_mut().unwrap();
        t.state.gpr[EAX] = 0;
        t.state.fuel = FUEL;
    }
    let (stop, st) = x.go(&sysenter_code);
    done(&stop);
    assert_eq!(st.gpr[EAX], 0);
    assert_eq!(st.gpr[EBP], 0xdead_beef);
    assert_eq!(st.esp(), ESP0);
}

#[test]
fn verr_verw_lar_lsl_leavew_and_adx_x86() {
    const ZF: u64 = 1 << 6;
    const CF: u64 = 1 << 0;
    const OF: u64 = 1 << 11;
    const STATUS: u64 = 0x8d5;

    let (_g, mut x) = x86();

    // 1. VERR / VERW / LAR / LSL in Mode::X86 (reg & mem, 16-bit & 32-bit dests, #PF I3).
    let sels: &[(u16, bool, bool, u32, u32)] = &[
        (0x0023, true, false, 0x00cf_fb00, 0xffff_ffff),
        (0x002b, true, true, 0x00cf_f300, 0xffff_ffff),
        (0x0033, true, false, 0x00af_fb00, 0xffff_ffff),
        (0x0053, true, true, 0x00cf_f300, 0xffff_ffff),
        (0x0000, false, false, 0, 0),
        (0x0008, false, false, 0, 0),
        (0x0028, false, false, 0, 0),
        (0xffff, false, false, 0, 0),
    ];
    for &(sel, rd, wr, ar, lim) in sels {
        x.put32(MEM + 0x40, u32::from(sel));
        // verr [ebx]
        let (stop, st) = x.run(&[0x0f, 0x00, 0x23], &|st| {
            st.gpr[EBX] = u64::from(MEM + 0x40);
            load_flags(st, 0x202 | (STATUS & !ZF));
        });
        done(&stop);
        assert_eq!(
            store_flags(&st) & STATUS,
            (STATUS & !ZF) | if rd { ZF } else { 0 },
            "verr {sel:#06x}"
        );
        // verw cx
        let (stop, st) = x.run(&[0x0f, 0x00, 0xe9], &|st| {
            st.gpr[ECX] = 0xabcd_0000 | u64::from(sel);
            load_flags(st, 0x202 | ZF);
        });
        done(&stop);
        assert_eq!(
            store_flags(&st) & STATUS,
            if wr { ZF } else { 0 },
            "verw {sel:#06x}"
        );
        // lar eax, [ebx]
        let (stop, st) = x.run(&[0x0f, 0x02, 0x03], &|st| {
            st.gpr[EAX] = 0x1234_5678;
            st.gpr[EBX] = u64::from(MEM + 0x40);
            load_flags(st, 0x202 | (STATUS & !ZF));
        });
        done(&stop);
        assert_eq!(
            st.gpr[EAX],
            if rd { u64::from(ar) } else { 0x1234_5678 },
            "lar32 {sel:#06x}"
        );
        assert_eq!(
            store_flags(&st) & STATUS,
            (STATUS & !ZF) | if rd { ZF } else { 0 }
        );
        // lar ax, cx (16-bit preserves EAX[31:16])
        let (stop, st) = x.run(&[0x66, 0x0f, 0x02, 0xc1], &|st| {
            st.gpr[EAX] = 0x1234_5678;
            st.gpr[ECX] = u64::from(sel);
            load_flags(st, 0x202 | ZF);
        });
        done(&stop);
        assert_eq!(
            st.gpr[EAX],
            if rd {
                0x1234_0000 | u64::from(ar as u16)
            } else {
                0x1234_5678
            },
            "lar16 {sel:#06x}"
        );
        // lsl eax, ecx
        let (stop, st) = x.run(&[0x0f, 0x03, 0xc1], &|st| {
            st.gpr[EAX] = 0x8765_4321;
            st.gpr[ECX] = u64::from(sel);
            load_flags(st, 0x202);
        });
        done(&stop);
        assert_eq!(
            st.gpr[EAX],
            if rd { u64::from(lim) } else { 0x8765_4321 },
            "lsl32 {sel:#06x}"
        );
        assert_eq!(store_flags(&st) & ZF, if rd { ZF } else { 0 });
    }
    // #PF I3 fault on `lar eax, [ebx]` with unmapped address.
    let (stop, st) = x.run(&[0x0f, 0x02, 0x03], &|st| {
        st.gpr[EAX] = 0x1234_5678;
        st.gpr[EBX] = 0x10;
        load_flags(st, 0x202 | STATUS);
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: EIP
        }
    );
    assert_eq!(st.gpr[EAX], 0x1234_5678);
    assert_eq!(store_flags(&st) & STATUS, STATUS);

    // 2. LEAVEW (`66 C9`) in Mode::X86: ESP := EBP + 2, BP := [EBP] (EBP[31:16] kept).
    let frame = MEM + 0x200;
    x.put32(frame, 0x9999_beef);
    let (stop, st) = x.run(&[0x66, 0xc9], &|st| {
        st.gpr[EBP] = u64::from(frame);
        st.gpr[X86_ESP] = u64::from(ESP0);
        load_flags(st, 0x202 | STATUS);
    });
    done(&stop);
    assert_eq!(st.esp(), frame + 2);
    assert_eq!(st.gpr[EBP], u64::from((frame & !0xffff) | 0xbeef));
    assert_eq!(store_flags(&st) & STATUS, STATUS);
    // LEAVEW #PF I3 fault leaves ESP and EBP untouched.
    let (stop, st) = x.run(&[0x66, 0xc9], &|st| {
        st.gpr[EBP] = 0x10;
        st.gpr[X86_ESP] = u64::from(ESP0);
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: EIP
        }
    );
    assert_eq!(st.gpr[EBP], 0x10);
    assert_eq!(st.esp(), ESP0);

    // 3. ADX (`ADCX` / `ADOX`) in Mode::X86: interleaved reg & mem + #PF I3 fault.
    x.put32(MEM + 0x80, 1);
    x.put32(MEM + 0x84, 0xffff_ffff);
    #[rustfmt::skip]
    let adx_code = [
        0x66, 0x0f, 0x38, 0xf6, 0x03,       // adcx eax, [ebx]      (CF chain)
        0xf3, 0x0f, 0x38, 0xf6, 0x4b, 0x04, // adox ecx, [ebx+4]    (OF chain)
        0x66, 0x0f, 0x38, 0xf6, 0xd6,       // adcx edx, esi        (reads CF from first adcx)
        0xf3, 0x0f, 0x38, 0xf6, 0xff,       // adox edi, edi        (reads OF from first adox)
    ];
    let (stop, st) = x.run(&adx_code, &|st| {
        st.gpr[EBX] = u64::from(MEM + 0x80);
        st.gpr[EAX] = 0xffff_fffe; // + 1 + CF(1) = 0, CF=1
        st.gpr[ECX] = 1; // + 0xffff_ffff + OF(0) = 0, OF=1
        st.gpr[EDX] = 10; // + 20 + CF(1) = 31, CF=0
        st.gpr[ESI] = 20;
        st.gpr[EDI] = 0x8000_0000; // + 0x8000_0000 + OF(1) = 1, OF=1
        // Initial flags: CF=1, PF=1, AF=1, ZF=1, SF=1, OF=0 (0x0d5)
        load_flags(st, 0x202 | (STATUS & !OF));
    });
    done(&stop);
    assert_eq!(st.gpr[EAX], 0);
    assert_eq!(st.gpr[ECX], 0);
    assert_eq!(st.gpr[EDX], 31);
    assert_eq!(st.gpr[EDI], 1);
    // PF/AF/ZF/SF preserved (all 1), CF became 0, OF became 1.
    assert_eq!(store_flags(&st) & STATUS, (STATUS & !CF) | OF);

    // #PF I3 fault on `adox eax, [ebx]` leaves EAX and flags untouched.
    let (stop, st) = x.run(&[0xf3, 0x0f, 0x38, 0xf6, 0x03], &|st| {
        st.gpr[EAX] = 0x1357_9bdf;
        st.gpr[EBX] = 0x10;
        load_flags(st, 0x202 | STATUS);
    });
    assert_eq!(
        stop,
        Stop::Fault {
            reason: Reason::Access,
            rip: EIP
        }
    );
    assert_eq!(st.gpr[EAX], 0x1357_9bdf);
    assert_eq!(store_flags(&st) & STATUS, STATUS);
}

/// `ST(0)` = phys `top`, `ST(1)` = phys `top + 1` (both valid), the rest empty.
fn x87_two(top: u8, st0: f64, st1: f64) -> impl Fn(&mut CpuState) {
    move |st: &mut CpuState| {
        let (p0, p1) = (usize::from(top), usize::from((top + 1) & 7));
        for (p, v) in st.x87_st.iter_mut().enumerate() {
            *v = 0x7ff0_dead_0000_0000 | p as u64; // garbage in empty slots stays put
        }
        st.x87_st[p0] = st0.to_bits();
        st.x87_st[p1] = st1.to_bits();
        st.x87_fsw = u16::from(top) << 11;
        st.x87_ftw = !(3 << (2 * p0)) & !(3 << (2 * p1));
    }
}

/// The runtime compiles a region for the x87 `TOP` it is entered with
/// (`Options::x87_top`: slots pinned in `d8..d15`). Entered with another
/// `TOP` it traps (`X87TopMiss`) and recompiles; from the second miss on it
/// compiles for a dynamic `TOP`. Every entry stays exact.
#[test]
fn i386_x87_top_miss_recompiles_and_stays_exact() {
    let (_g, mut x) = x86();
    #[rustfmt::skip]
    let code = [
        0xd8, 0xc1,                         // fadd st0, st1
        0xdd, 0x15, 0x20, 0x00, 0x10, 0x00, // fst qword [0x100020]
        0xd9, 0xc9,                         // fxch st1
    ];
    let misses = |x: &X86| {
        x.f.cache
            .stats
            .x87_top_misses
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    for (k, (top, want_misses)) in [(7u8, 0), (3, 1), (5, 2), (7, 2), (0, 2), (5, 2)]
        .into_iter()
        .enumerate()
    {
        let (a, b) = (1.5 + f64::from(top), 10.0 * f64::from(top) + 0.25);
        let init = x87_two(top, a, b);
        let (stop, st) = if k == 0 {
            x.run(&code, &init)
        } else {
            x.rerun(&code, &init)
        };
        done(&stop);
        let (p0, p1) = (usize::from(top), usize::from((top + 1) & 7));
        assert_eq!(f64::from_bits(x.get64(MEM + 0x20)), a + b, "top {top}");
        assert_eq!(
            (st.x87_st[p0], st.x87_st[p1]),
            (b.to_bits(), (a + b).to_bits())
        );
        for p in (0..8).filter(|&p| p != p0 && p != p1) {
            assert_eq!(
                st.x87_st[p],
                0x7ff0_dead_0000_0000 | p as u64,
                "top {top} slot {p}"
            );
        }
        assert_eq!(st.x87_fsw >> 11 & 7, u16::from(top));
        assert_eq!(misses(&x), want_misses, "top {top}");
    }
}

/// x87 slots cross every region boundary in their homes: the same code cut
/// into 1-, 2- and 3-instruction regions (direct links, the dispatcher)
/// ends with the same memory, `x87_st`, `FSW` and `FTW` as one region.
#[test]
fn i386_x87_homes_cross_region_boundaries_exactly() {
    #[rustfmt::skip]
    let code = [
        0xdd, 0x05, 0x10, 0x00, 0x10, 0x00, // fld qword [0x100010]   x
        0xd9, 0xe8,                         // fld1
        0xd8, 0xc9,                         // fmul st0, st1          x, x
        0xdc, 0x05, 0x18, 0x00, 0x10, 0x00, // fadd qword [0x100018]  x + c
        0xd8, 0xc9,                         // fmul st0, st1
        0xdc, 0x05, 0x18, 0x00, 0x10, 0x00, // fadd qword [0x100018]
        0xd9, 0xc9,                         // fxch st1
        0xdd, 0xd8,                         // fstp st0               pop x
        0xd8, 0xc1,                         // fadd st0, st1          + entry ST(0)
        0xdd, 0x15, 0x20, 0x00, 0x10, 0x00, // fst qword [0x100020]
        0xd9, 0xc0,                         // fld st0
        0xde, 0xc9,                         // fmulp st1, st0
        0xdd, 0x1d, 0x28, 0x00, 0x10, 0x00, // fstp qword [0x100028]
        0xdf, 0xe0,                         // fnstsw ax
    ];
    let mut want: Option<(u64, u64, [u64; 8], u16, u16, u64)> = None;
    for top in [6u8, 1] {
        for (max, loops) in [(64, false), (64, true), (1, false), (2, true), (3, false)] {
            let (_g, mut x) = x86_with(Options {
                max_insts: max,
                in_region_loops: loops,
                ..Options::default()
            });
            x.put64(MEM + 0x10, 1.25f64.to_bits());
            x.put64(MEM + 0x18, (-0.375f64).to_bits());
            let (stop, st) = x.run(&code, &x87_two(top, 3.0, -7.5));
            done(&stop);
            let got = (
                x.get64(MEM + 0x20),
                x.get64(MEM + 0x28),
                st.x87_st,
                st.x87_fsw,
                st.x87_ftw,
                st.gpr[EAX],
            );
            let w = *want.get_or_insert(got);
            if max == 64 && !loops {
                let p = ((1.25 - 0.375) * 1.25 - 0.375) + 3.0;
                assert_eq!(f64::from_bits(got.0), p, "top {top}");
                assert_eq!(f64::from_bits(got.1), p * p, "top {top}");
            }
            if top == 6 {
                assert_eq!(got, w, "max {max}, loops {loops}");
            }
            assert_eq!(st.x87_fsw >> 11 & 7, u16::from(top), "max {max}");
        }
        want = None;
    }
}

/// A loop that pushes a value per iteration enters its start with a new
/// `TOP` every time: it must not run one `TOP`'s code for the next
/// iteration (no in-region loop), and every slot lands where x87 puts it.
#[test]
fn i386_x87_loop_that_moves_top_stays_exact() {
    #[rustfmt::skip]
    let code = [
        0xb9, 0x05, 0x00, 0x00, 0x00, // mov ecx, 5
        0xd9, 0xe8,                   // L: fld1
        0xd8, 0xc0,                   // fadd st0, st0
        0x49,                         // dec ecx
        0x75, 0xf9,                   // jnz L
    ];
    for loops in [false, true] {
        let (_g, mut x) = x86_with(Options {
            in_region_loops: loops,
            ..Options::default()
        });
        let (stop, st) = x.run(&code, &|st| st.x87_st = [0x55; 8]);
        done(&stop);
        assert_eq!(st.x87_fsw >> 11 & 7, 3, "loops {loops}");
        for p in 0..8 {
            let want = if (3..8).contains(&p) {
                2.0f64.to_bits()
            } else {
                0x55
            };
            assert_eq!(st.x87_st[p], want, "loops {loops} slot {p}");
        }
        assert_eq!(st.x87_ftw, 0x003f, "loops {loops}");
    }
}

/// A loop head entered with several `TOP`s compiles for a dynamic one: its
/// x87 slots go through `CpuState`, the homes are stored on entry and loaded
/// back at every exit and fuel yield, and it still runs as an in-region loop.
/// Every run ends bit-identical, with the untouched slots intact.
#[test]
fn i386_x87_dynamic_top_loop_stays_exact() {
    let (_g, mut x) = x86_with(Options {
        in_region_loops: true,
        ..Options::default()
    });
    #[rustfmt::skip]
    let code = [
        0xd9, 0xee,                         // fldz
        0xb9, 0xe8, 0x03, 0x00, 0x00,       // mov ecx, 1000
        0x89, 0x0d, 0x10, 0x00, 0x10, 0x00, // L: mov [0x100010], ecx
        0xdb, 0x05, 0x10, 0x00, 0x10, 0x00, // fild dword [0x100010]
        0xd8, 0xc8,                         // fmul st0, st0
        0xd9, 0xe8,                         // fld1
        0xde, 0xf1,                         // fdivrp st1, st0
        0xde, 0xc1,                         // faddp st1, st0
        0xe2, 0xea,                         // loop L
        0xdd, 0x1d, 0x20, 0x00, 0x10, 0x00, // fstp qword [0x100020]
    ];
    let mut first = None;
    for (k, top) in [0u8, 3, 5, 6, 3].into_iter().enumerate() {
        let init = move |st: &mut CpuState| {
            for (p, v) in st.x87_st.iter_mut().enumerate() {
                *v = 0x7ff0_beef_0000_0000 | p as u64;
            }
            st.x87_fsw = u16::from(top) << 11;
        };
        let (stop, st) = if k == 0 {
            x.run(&code, &init)
        } else {
            x.rerun(&code, &init)
        };
        done(&stop);
        let got = x.get64(MEM + 0x20);
        assert_eq!(*first.get_or_insert(got), got, "top {top}");
        assert_eq!(st.x87_fsw >> 11 & 7, u16::from(top));
        // Slots `top - 1` (the sum), `top - 2` and `top - 3` (scratch)
        // changed; the rest kept.
        for p in 0..8u8 {
            if ![7, 6, 5].contains(&(p.wrapping_sub(top) & 7)) {
                assert_eq!(
                    st.x87_st[usize::from(p)],
                    0x7ff0_beef_0000_0000 | u64::from(p),
                    "top {top} slot {p}"
                );
            }
        }
    }
    let mut want = 0.0f64;
    for k in (1..=1000u32).rev() {
        let k = f64::from(k);
        want += 1.0 / (k * k);
    }
    assert!(ulp_diff_f64(f64::from_bits(first.unwrap()), want) <= 2);
    let s = &x.f.cache.stats;
    assert!(s.x87_top_misses.load(std::sync::atomic::Ordering::Relaxed) >= 2);
    assert!(s.loops_compiled.load(std::sync::atomic::Ordering::Relaxed) >= 2);
}

/// [`Options::wrap_guard`] on a host that keeps its promise: guards at
/// `gb + 4 GiB` and just below `gb`, nothing else near. Every folded
/// `[x + d]` reads and writes what the wrapping one does, and one whose
/// 32-bit sum wraps faults exactly: state before the instruction, fault
/// address `W_FAULT_ADDR - gb` mod 2³² the x86 one.
#[test]
fn i386_wrap_guard_matches_the_wrap_and_faults_at_the_x86_address() {
    const GB: u64 = 0xa0_0000_0000;
    const STACK: u64 = 0xa8_0000_0000;
    let g = armor_core::WRAP_GUARD as usize;
    #[rustfmt::skip]
    let body = [
        0x8b, 0x46, 0x24,             // mov eax, [esi+0x24]
        0x89, 0x45, 0xf8,             // mov [ebp-8], eax
        0x8b, 0x4c, 0x86, 0x10,       // mov ecx, [esi+eax*4+0x10]
        0x66, 0x89, 0x8e, 0xff, 0x00, 0x00, 0x00, // mov [esi+0xff], cx
        0x8b, 0x96, 0x00, 0xff, 0xff, 0xff, // mov edx, [esi-0x100]
        0x0f, 0x10, 0x86, 0x00, 0x01, 0x00, 0x00, // movups xmm0, [esi+0x100]
        0x8b, 0x7c, 0x24, 0x08,       // mov edi, [esp+8]
    ];
    let base = MEM + 0x400;
    let fill = |x: &mut X86| {
        for k in (0..0x800).step_by(4) {
            x.put32(MEM + k, 0x1000_0000 + k);
        }
        x.put32(base + 0x24, 3);
    };
    let init = |st: &mut CpuState| {
        st.gpr[ESI] = u64::from(base);
        st.gpr[EBP] = u64::from(base + 0x200);
        st.set_esp(base + 0x300);
    };
    let mut want = None;
    for guard in [false, true] {
        let opts = Options {
            wrap_guard: guard,
            ..Options::default()
        };
        let (_g, mut x) = x86_at(opts, GB, STACK);
        let _hi = Mapping::guard(GB + (1 << 32), g).unwrap();
        let _lo = Mapping::guard(GB - g as u64, g).unwrap();
        fill(&mut x);
        let (stop, st) = x.run(&body, &init);
        done(&stop);
        let got = (
            [st.gpr[EAX], st.gpr[ECX], st.gpr[EDX], st.gpr[EDI]],
            st.xmm[0],
            x.mem.bytes()[..0x800].to_vec(),
        );
        assert_eq!(got.0[0], 3);
        assert_eq!(got.0[1], 0x1000_0000 + 0x400 + 12 + 0x10);
        match &want {
            None => want = Some(got),
            Some(w) => assert_eq!(&got, w, "guarded run differs"),
        }

        // Each wraps 4 GiB: (code, esi, esp, x86 fault address).
        #[rustfmt::skip]
        let wraps: [(&[u8], u32, u32, u32); 6] = [
            (&[0x8b, 0x46, 0x20], 0xffff_fff0, ESP0, 0x10),             // mov eax, [esi+0x20]
            (&[0x89, 0x4e, 0x20], 0xffff_fff0, ESP0, 0x10),             // mov [esi+0x20], ecx
            (&[0x8b, 0x46, 0xf0], 8, ESP0, 0xffff_fff8),                // mov eax, [esi-0x10]
            (&[0x8b, 0x46, 0x0e], 0xffff_fff0, ESP0, 0xffff_fffe),      // mov eax, [esi+0xe]: straddles
            (&[0x8b, 0x44, 0x24, 0x08], 0, 0xffff_fffc, 4),             // mov eax, [esp+8]
            (&[0x0f, 0x10, 0x86, 0xf0, 0xff, 0x00, 0x00], 0x20, ESP0, 0x1_0010), // movups xmm0, [esi+0xfff0]: no wrap, unmapped
        ];
        for (code, esi, esp, addr) in wraps {
            let (stop, st) = x.run(code, &|st| {
                st.gpr[EAX] = 0x1111;
                st.gpr[ECX] = 0x2222;
                st.gpr[ESI] = u64::from(esi);
                st.set_esp(esp);
            });
            assert!(
                matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP),
                "{guard} {code:02x?}: {stop:?}"
            );
            assert_eq!(
                st.rt[rt::W_FAULT_ADDR].wrapping_sub(GB) as u32,
                addr,
                "{guard} {code:02x?}"
            );
            assert_eq!((st.gpr[EAX], st.gpr[ECX]), (0x1111, 0x2222));
            assert_eq!((st.gpr[ESI], st.esp()), (u64::from(esi), esp));
        }
    }
}

/// [`Options::wrap_guard_ends`] when `GB + 4 GiB` IS mapped read-only (matching
/// Wine ARM64 WoW64's `PAGE_READONLY` page at `0x1_0000_0000` on RP6):
/// negative displacements, dominated positive displacements, and anchored large
/// offsets execute bit-identically to exact 32-bit wrapping, while wrapping
/// loads (positive wrap, straddling negative, underflow, branch-arm non-leak)
/// still fault at the exact 32-bit x86 address and NEVER silently read the
/// mapped page at `GB + 4 GiB`.
#[test]
fn i386_wrap_guard_ends_with_readonly_4g_page_matches_exact_wrap_and_faults() {
    const GB: u64 = 0xa0_0000_0000;
    const STACK: u64 = 0xa8_0000_0000;
    let g = armor_core::WRAP_GUARD as usize;
    #[rustfmt::skip]
    let body = [
        0x8b, 0x45, 0xf0,                   // mov eax, [ebp - 0x10]
        0x89, 0x45, 0xf8,                   // mov [ebp - 8], eax
        0x03, 0x45, 0x08,                   // add eax, [ebp + 8]
        0x03, 0x85, 0x00, 0xfe, 0xff, 0xff, // add eax, [ebp - 0x200]
        0x03, 0x85, 0xfc, 0xfd, 0xff, 0xff, // add eax, [ebp - 0x204]
        0x8b, 0x4e, 0x10,                   // mov ecx, [esi + 0x10]
        0x03, 0x4e, 0x14,                   // add ecx, [esi + 0x14]
        0x89, 0x4e, 0x18,                   // mov [esi + 0x18], ecx
        0x8b, 0x54, 0x24, 0x04,             // mov edx, [esp + 4]
        0x03, 0x54, 0x24, 0x08,             // add edx, [esp + 8]
    ];
    let base = MEM + 0x400;
    let fill = |x: &mut X86| {
        for k in (0..0x800).step_by(4) {
            x.put32(MEM + k, 0x2000_0000 + k);
        }
    };
    let init = |st: &mut CpuState| {
        st.gpr[ESI] = u64::from(base);
        st.gpr[EBP] = u64::from(base + 0x240);
        st.set_esp(base + 0x300);
    };
    let mut want = None;
    for ends in [false, true] {
        let opts = Options {
            policy: armor_core::policy::Policy::Proven,
            relax_stack_tso: true,
            wrap_guard: false,
            wrap_guard_ends: ends,
            ..Options::default()
        };
        let (_g, mut x) = x86_at(opts, GB, STACK);
        // Simulate Wine ARM64 WoW64: `GB + 4 GiB` is MAPPED READABLE/WRITABLE (non-faulting!),
        // while `[GB - 64K, GB)` is guarded and guest `[0, 64K)` / `[4G - 64K, 4G)` unmapped.
        let mut live_4g = Mapping::new(GB + (1 << 32), g).unwrap();
        live_4g.bytes_mut().fill(0x5a);
        let _lo = Mapping::guard(GB - g as u64, g).unwrap();
        fill(&mut x);
        let (stop, st) = x.run(&body, &init);
        done(&stop);
        let got = (
            [st.gpr[EAX], st.gpr[ECX], st.gpr[EDX]],
            x.mem.bytes()[..0x800].to_vec(),
        );
        match &want {
            None => want = Some(got),
            Some(w) => assert_eq!(&got, w, "wrap_guard_ends run differs"),
        }

        // Wrapping loads MUST fault at the exact 32-bit x86 address even with
        // `ro_4g` mapped readable at `GB + 4 GiB`!
        #[rustfmt::skip]
        let wraps: [(&[u8], u32, u32, u32, u32); 5] = [
            // Positive wrap load: `0xffff_fff0 + 0x20` wraps to `0x10` (must NOT read `ro_4g`).
            (&[0x8b, 0x46, 0x20], 0xffff_fff0, 0, ESP0, 0x10),
            // Straddling negative 4-byte load: `0xffff_ffff - 2` -> `0xffff_fffd` (must NOT touch `ro_4g`).
            (&[0x8b, 0x46, 0xfe], 0xffff_ffff, 0, ESP0, 0xffff_fffd),
            // Negative underflow load: `8 - 0x10` -> `0xffff_fff8`.
            (&[0x8b, 0x46, 0xf0], 8, 0, ESP0, 0xffff_fff8),
            // Positive wrap on ESP: `0xffff_fffc + 8` -> `4`.
            (&[0x8b, 0x44, 0x24, 0x08], 0, 0, 0xffff_fffc, 4),
            // Branch-arm non-leak: skipped `then` arm must NOT mark `esi` safe for merge `[esi + 0x20]`.
            (&[0x85, 0xd2, 0x74, 0x03, 0x8b, 0x46, 0x04, 0x8b, 0x46, 0x20], 0xffff_fff0, 0, ESP0, 0x10),
        ];
        for (code, esi, edx, esp, addr) in wraps {
            let (stop, st) = x.run(code, &|st| {
                st.gpr[EAX] = 0x1111;
                st.gpr[EDX] = u64::from(edx);
                st.gpr[ESI] = u64::from(esi);
                st.set_esp(esp);
            });
            assert!(
                matches!(
                    stop,
                    Stop::Fault {
                        reason: Reason::Access,
                        ..
                    }
                ),
                "ends={ends} {code:02x?}: expected Access fault, got {stop:?} (eax={:#x})",
                st.gpr[EAX]
            );
            assert_eq!(
                st.rt[rt::W_FAULT_ADDR].wrapping_sub(GB) as u32,
                addr,
                "ends={ends} {code:02x?}"
            );
            assert_eq!(st.gpr[EAX], 0x1111);
        }
    }
}

/// x86 status flags of `a - b` (32-bit): CF PF AF ZF SF OF in RFLAGS layout.
fn sub32_flags(a: u32, b: u32) -> u64 {
    let r = a.wrapping_sub(b);
    let cf = u64::from(a < b);
    let of = u64::from(((a ^ b) & (a ^ r)) >> 31 == 1);
    arith_flags(a, b, r) | cf | of << 11
}

/// `a + b` (32-bit).
fn add32_flags(a: u32, b: u32) -> u64 {
    let r = a.wrapping_add(b);
    let cf = u64::from(r < a);
    let of = u64::from((!(a ^ b) & (a ^ r)) >> 31 == 1);
    arith_flags(a, b, r) | cf | of << 11
}

/// PF, AF, ZF, SF of an add/sub with result `r`.
fn arith_flags(a: u32, b: u32, r: u32) -> u64 {
    let pf = u64::from((r as u8).count_ones().is_multiple_of(2));
    let af = u64::from((a ^ b ^ r) >> 4 & 1 == 1);
    pf << 2 | af << 4 | u64::from(r == 0) << 6 | u64::from(r >> 31) << 7
}

/// `inc a` after flags `old`: CF kept, the rest as `a + 1`.
fn inc32_flags(a: u32, old: u64) -> u64 {
    add32_flags(a, 1) & !1 | old & 1
}

/// Joins whose flags only the next load's fault reads (`cmp; jge; inc; L:
/// mov cl, [ebx+esi]`): the edges pass a selector instead of building them,
/// and the recovery stub must still report each path's exact EFLAGS.
#[test]
fn i386_join_flags_reach_a_fault_on_every_path() {
    const STATUS: u64 = 0x8d5;
    let (_g, mut x) = x86();
    let unmapped = MEM + MEM_LEN as u32;
    #[rustfmt::skip]
    let two = [
        0x39, 0xd3,             // 00: cmp ebx, edx
        0x7d, 0x01,             // 02: jge 05
        0x43,                   // 04: inc ebx
        0x8a, 0x0c, 0x33,       // 05: mov cl, [ebx+esi]
        0x80, 0xf9, 0x80,       // 08: cmp cl, 0x80
    ];
    let pairs: [(u32, u32); 6] = [
        (1, 9),
        (9, 1),
        (0x7fff_ffff, 0x8000_0000),
        (0x8000_0000, 0x7fff_ffff),
        (0xffff_ffff, 0x0000_000f),
        (0x0000_000f, 0x0000_0010),
    ];
    for (ebx, edx) in pairs {
        let (stop, st) = x.run(&two, &|st| {
            st.gpr[EBX] = u64::from(ebx);
            st.gpr[EDX] = u64::from(edx);
            st.gpr[ESI] = u64::from(unmapped).wrapping_sub(u64::from(ebx)) & 0xffff_ffff;
            st.gpr[ECX] = 0x1234;
        });
        let cmp = sub32_flags(ebx, edx);
        let (want_ebx, want) = if (ebx as i32) >= (edx as i32) {
            (ebx, cmp)
        } else {
            (ebx.wrapping_add(1), inc32_flags(ebx, cmp))
        };
        // The faulting address: EBX after the join plus ESI.
        let st = match stop {
            Stop::Fault {
                reason: Reason::Access,
                rip,
            } if rip == EIP + 5 => st,
            // `inc` moved EBX one past the unmapped page's start: still unmapped.
            other => panic!("{ebx:#x} {edx:#x}: {other:?}"),
        };
        assert_eq!(st.gpr[EBX], u64::from(want_ebx), "{ebx:#x} {edx:#x}");
        assert_eq!(st.gpr[ECX], 0x1234);
        assert_eq!(
            store_flags(&st) & STATUS,
            want,
            "{ebx:#x} {edx:#x}: flags {:#x}",
            store_flags(&st)
        );
    }

    // Three ways in, one arm reading memory (its flags need the loaded value).
    #[rustfmt::skip]
    let three = [
        0x83, 0xf8, 0x01,       // 00: cmp eax, 1
        0x74, 0x09,             // 03: je 0e
        0x83, 0xf8, 0x02,       // 05: cmp eax, 2
        0x74, 0x08,             // 08: je 12
        0x2b, 0x1f,             // 0a: sub ebx, [edi]
        0xeb, 0x05,             // 0c: jmp 13
        0x01, 0xcb,             // 0e: add ebx, ecx
        0xeb, 0x01,             // 10: jmp 13
        0x43,                   // 12: inc ebx
        0x8a, 0x16,             // 13: mov dl, [esi]
        0x80, 0xfa, 0x01,       // 15: cmp dl, 1
    ];
    for (eax, ebx, ecx, m) in [
        (1u32, 0x0fu32, 0x01u32, 0u32),
        (1, 0xffff_ffff, 1, 0),
        (2, 0x7fff_ffff, 0, 0),
        (2, 0x0f, 0, 0),
        (3, 0x10, 0, 0x11),
        (3, 0x8000_0000, 0, 1),
    ] {
        x.put32(MEM + 0x40, m);
        let (stop, st) = x.run(&three, &|st| {
            st.gpr[EAX] = u64::from(eax);
            st.gpr[EBX] = u64::from(ebx);
            st.gpr[ECX] = u64::from(ecx);
            st.gpr[EDI] = u64::from(MEM + 0x40);
            st.gpr[ESI] = u64::from(unmapped);
        });
        assert!(
            matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 0x13),
            "{eax} {ebx:#x}: {stop:?}"
        );
        let (want_ebx, want) = match eax {
            1 => (ebx.wrapping_add(ecx), add32_flags(ebx, ecx)),
            2 => (ebx.wrapping_add(1), inc32_flags(ebx, sub32_flags(eax, 2))),
            _ => (ebx.wrapping_sub(m), sub32_flags(ebx, m)),
        };
        assert_eq!(st.gpr[EBX], u64::from(want_ebx), "{eax} {ebx:#x}");
        assert_eq!(
            store_flags(&st) & STATUS,
            want,
            "{eax} {ebx:#x}: flags {:#x}",
            store_flags(&st)
        );
    }

    // One way in keeps the region's entry flags, whose PF/AF live in the
    // `CpuState` bytes the other way's rebuild writes (difffuzz case 11250).
    #[rustfmt::skip]
    let entry = [
        0x78, 0x02,             // 00: js 04
        0x29, 0xc1,             // 02: sub ecx, eax
        0x8a, 0x16,             // 04: mov dl, [esi]
        0x80, 0xfa, 0x01,       // 06: cmp dl, 1
    ];
    for rflags in [0x82u64, 0x92, 0x96, 0x44, 0x845, 0x10] {
        let (eax, ecx) = (0x13u32, 0x105u32);
        let (stop, st) = x.run(&entry, &|st| {
            load_flags(st, rflags);
            st.gpr[EAX] = u64::from(eax);
            st.gpr[ECX] = u64::from(ecx);
            st.gpr[ESI] = u64::from(unmapped);
        });
        assert!(
            matches!(stop, Stop::Fault { reason: Reason::Access, rip } if rip == EIP + 4),
            "{rflags:#x}: {stop:?}"
        );
        let want = if rflags & 0x80 != 0 {
            rflags & STATUS
        } else {
            sub32_flags(ecx, eax)
        };
        assert_eq!(
            store_flags(&st) & STATUS,
            want,
            "{rflags:#x}: flags {:#x}",
            store_flags(&st)
        );
    }
}

/// `bug:x87-fip`: 32-bit `FSAVE`/`FRSTOR`/`FXSAVE`/`FXRSTOR` round-trip `FIP`
/// (`fsave_rstore_ip`, `fxsave_rstore_ip`) and non-control x87 ops record exact
/// instruction IP while control ops preserve it (`x87_FIP`).
#[test]
fn i386_x87_fip_tracks_alu_and_roundtrips_fsave_fxsave() {
    let (_g, mut x) = x86();
    let buf1 = MEM + 0x200;
    let buf2 = MEM + 0x400;
    let tmp = MEM + 0x600;

    // 1) `fsave_rstore_ip.asm`: patch FSAVE+0xc -> FRSTOR -> FSAVE reads back 0x61626364.
    #[rustfmt::skip]
    let fsave_rt: &[u8] = &[
        0x9b, 0xdd, 0x37,                         // fsave [edi]
        0xc7, 0x47, 0x0c, 0x64, 0x63, 0x62, 0x61, // mov dword [edi+0xc], 0x61626364
        0xdd, 0x27,                               // frstor [edi]
        0x9b, 0xdd, 0x36,                         // fsave [esi]
    ];
    let (stop, _) = x.run(fsave_rt, &|st| {
        st.gpr[EDI] = u64::from(buf1);
        st.gpr[ESI] = u64::from(buf2);
    });
    done(&stop);
    assert_eq!(x.get32(buf2 + 0xc), 0x6162_6364);

    // 2) `fxsave_rstore_ip.asm`: patch FXSAVE+0x8 -> FXRSTOR -> FSAVE reads back 0x61626364.
    #[rustfmt::skip]
    let fxsave_rt: &[u8] = &[
        0x0f, 0xae, 0x07,                         // fxsave [edi]
        0xc7, 0x47, 0x08, 0x64, 0x63, 0x62, 0x61, // mov dword [edi+0x8], 0x61626364
        0x0f, 0xae, 0x0f,                         // fxrstor [edi]
        0x9b, 0xdd, 0x36,                         // fsave [esi]
    ];
    let (stop, _) = x.run(fxsave_rt, &|st| {
        st.gpr[EDI] = u64::from(buf1);
        st.gpr[ESI] = u64::from(buf2);
    });
    done(&stop);
    assert_eq!(x.get32(buf2 + 0xc), 0x6162_6364);

    // 3) `x87_FIP` matrix: non-control ops set FIP to op's IP; control ops leave FIP == 0.
    // Every sequence starts with `fninit; fld1; fld1` (6 bytes, unless setup is empty).
    let non_ctrl: &[(&str, bool, &[u8])] = &[
        ("fnop", false, &[0xd9, 0xd0]),
        ("fld1", false, &[0xd9, 0xe8]),
        ("fldz", false, &[0xd9, 0xee]),
        ("faddp", true, &[0xde, 0xc1]),
        ("fmulp", true, &[0xde, 0xc9]),
        ("fdivp", true, &[0xde, 0xf9]),
        ("fchs", true, &[0xd9, 0xe0]),
        ("fabs", true, &[0xd9, 0xe1]),
        ("fsqrt", true, &[0xd9, 0xfa]),
        ("frndint", true, &[0xd9, 0xfc]),
        ("fxch", true, &[0xd9, 0xc9]),
        ("fcom", true, &[0xd8, 0xd1]),
        ("fucom", true, &[0xdd, 0xe1]),
        ("fcomip", true, &[0xdf, 0xf1]),
        ("ftst", true, &[0xd9, 0xe4]),
        ("fxam", true, &[0xd9, 0xe5]),
        ("fcmove", true, &[0xda, 0xc9]),
        ("fincstp", true, &[0xd9, 0xf7]),
        ("fdecstp", true, &[0xd9, 0xf6]),
        ("ffree", true, &[0xdd, 0xc0]),
        ("fstp_m32", true, &[0xd9, 0x1b]),
        ("fistp_m32", true, &[0xdb, 0x1b]),
        ("fsin", true, &[0xd9, 0xfe]),
        ("fcos", true, &[0xd9, 0xff]),
        ("fprem", true, &[0xd9, 0xf8]),
        ("fscale", true, &[0xd9, 0xfd]),
        ("fbld", false, &[0xdf, 0x23]),
        ("fbstp", true, &[0xdf, 0x33]),
    ];
    x.put64(tmp, 0);
    x.put64(tmp + 8, 0);
    for (name, load_ones, op_bytes) in non_ctrl {
        let mut seq = Vec::new();
        seq.extend_from_slice(&[0xdb, 0xe3]); // fninit
        if *load_ones {
            seq.extend_from_slice(&[0xd9, 0xe8, 0xd9, 0xe8]); // fld1; fld1
        }
        let op_off = seq.len() as u32;
        seq.extend_from_slice(op_bytes);
        seq.extend_from_slice(&[0x9b, 0xdd, 0x37]); // fsave [edi]
        let (stop, _) = x.run(&seq, &|st| {
            st.gpr[EDI] = u64::from(buf1);
            st.gpr[EBX] = u64::from(tmp);
        });
        done(&stop);
        assert_eq!(
            x.get32(buf1 + 0xc),
            EIP as u32 + op_off,
            "{name}: FSAVE FIP must equal instruction IP"
        );
    }

    // Control ops after `fninit` must leave FIP == 0, and `fnsave` itself resets FIP to 0.
    let ctrl_ops: &[(&str, &[u8])] = &[
        ("fwait", &[0x9b]),
        ("fnstcw", &[0xd9, 0x3b]),
        ("fldcw", &[0xd9, 0x2b]),
        ("fnstsw_ax", &[0xdf, 0xe0]),
        ("fnclex", &[0xdb, 0xe2]),
        ("fnstenv", &[0xd9, 0x33]),
        ("fldenv", &[0xd9, 0x23]),
    ];
    for (name, op_bytes) in ctrl_ops {
        // Zero tmp so fldcw/fldenv load clean 0 FIP.
        for off in (0..32u32).step_by(4) {
            x.put32(tmp + off, 0);
        }
        let mut seq = vec![0xdb, 0xe3]; // fninit (FIP = 0)
        seq.extend_from_slice(op_bytes);
        seq.extend_from_slice(&[0x9b, 0xdd, 0x37]); // fsave [edi]
        let (stop, _) = x.run(&seq, &|st| {
            st.gpr[EDI] = u64::from(buf1);
            st.gpr[EBX] = u64::from(tmp);
        });
        done(&stop);
        assert_eq!(
            x.get32(buf1 + 0xc),
            0,
            "{name}: control op must not set FIP"
        );
    }

    // `fnsave` resets FIP to 0 for a subsequent `fnsave`.
    #[rustfmt::skip]
    let fnsave_resets: &[u8] = &[
        0xdb, 0xe3, // fninit
        0xd9, 0xe8, // fld1 (FIP = EIP + 2)
        0xdd, 0x37, // fnsave [edi] (saves EIP + 2, resets FIP = 0)
        0xdd, 0x36, // fnsave [esi] (saves 0)
    ];
    let (stop, _) = x.run(fnsave_resets, &|st| {
        st.gpr[EDI] = u64::from(buf1);
        st.gpr[ESI] = u64::from(buf2);
    });
    done(&stop);
    assert_eq!(x.get32(buf1 + 0xc), EIP as u32 + 2);
    assert_eq!(x.get32(buf2 + 0xc), 0);
}

/// `FPREM` with pinned x87 homes (and with a dynamic `TOP`): inline path and
/// assist side exit, with dirty slots below, pending condition codes and x87
/// arithmetic on both sides in the same region.
#[test]
fn i386_x87_fprem_keeps_the_region_and_neighbour_slots() {
    use armor_core::x87::fprem_f64;
    let (_g, mut x) = x86();
    let mem = MEM + 0x200;
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xd9, 0xe8,       // fld1
        0xd8, 0xc0,       // fadd st, st(0)      (2.0, dirty)
        0xdd, 0x03,       // fld qword [ebx]     (y)
        0xdd, 0x43, 0x08, // fld qword [ebx+8]   (x)
        0xd9, 0xe4,       // ftst                (condition codes FPREM replaces)
        0xd9, 0xf8,       // fprem
        0xdf, 0xe0,       // fnstsw ax
        0xd9, 0xca,       // fxch st(2)
        0xd8, 0xc0,       // fadd st, st(0)      (4.0)
        0xdd, 0x5b, 0x18, // fstp qword [ebx+0x18]
        0xdd, 0x5b, 0x20, // fstp qword [ebx+0x20] (y)
        0xdd, 0x5b, 0x10, // fstp qword [ebx+0x10] (remainder)
    ];
    for (a, b) in super::tests::fprem_pairs() {
        // `ftst` raises IE on a NaN; the reference below has no such flag.
        if a.is_nan() || b.is_nan() {
            continue;
        }
        x.put64(mem, b.to_bits());
        x.put64(mem + 8, a.to_bits());
        let (stop, st) = x.run(code, &|st| {
            st.gpr[EBX] = u64::from(mem);
        });
        done(&stop);
        let w = format!("fprem({a:e}, {b:e})");
        let get = |o: u32| u64::from(x.get32(mem + o)) | u64::from(x.get32(mem + o + 4)) << 32;
        let (rem, q, partial) = fprem_f64(a, b, false);
        let cc = u64::from(q & 4) << 6 | u64::from(q & 2) << 13 | u64::from(q & 1) << 9;
        let cc = if partial { 0x0400 } else { cc };
        assert_eq!(get(0x10), rem.to_bits(), "{w}: remainder");
        assert_eq!(st.gpr[EAX] & 0x7f00, cc | 5 << 11, "{w}: C0-C3 and TOP");
        assert_eq!(f64::from_bits(get(0x18)), 4.0, "{w}: slot below");
        assert_eq!(get(0x20), b.to_bits(), "{w}: ST(1)");
        assert_eq!(st.x87_ftw, 0xffff, "{w}: tags");
    }
}

/// `bug:x87-ie-flag` in 32-bit mode: memory `FSUB qword` on `+Inf - +Inf` and `DB_E2` (`FNCLEX`).
#[test]
fn i386_x87_ie_invalid_ops_and_memory_fsub() {
    let (_g, mut x) = x86();
    let mem = MEM + 0x200;
    x.put64(mem, f64::INFINITY.to_bits());

    // `32Bit_ASM/X87/invalid_infinity_fsub_memory.asm`
    #[rustfmt::skip]
    let fsub_mem: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xe8,       // fld1
        0xd9, 0xee,       // fldz
        0xde, 0xf9,       // fdivp -> +Inf
        0xdc, 0x23,       // fsub qword [ebx] -> +Inf - +Inf (IE=1)
        0xdf, 0xe0,       // fnstsw ax
        0x83, 0xe0, 0x01, // and eax, 1
    ];
    let (stop, st) = x.run(fsub_mem, &|st| {
        st.gpr[EBX] = u64::from(mem);
    });
    done(&stop);
    assert_eq!(st.gpr[EAX], 1);

    // `32Bit_ASM/X87/DB_E2.asm`
    #[rustfmt::skip]
    let db_e2: &[u8] = &[
        0xdb, 0xe3,       // fninit
        0xd9, 0xee,       // fldz
        0xd9, 0xee,       // fldz
        0xd8, 0xf1,       // fdiv st0, st1 (IE=1)
        0xdf, 0xe0,       // fnstsw ax
        0x83, 0xe0, 0x01, // and eax, 1
        0x89, 0xc3,       // mov ebx, eax
        0xdb, 0xe2,       // fnclex
        0xdf, 0xe0,       // fnstsw ax
        0x83, 0xe0, 0x01, // and eax, 1
    ];
    let (stop, st) = x.run(db_e2, &|_| {});
    done(&stop);
    assert_eq!(st.gpr[EBX], 1);
    assert_eq!(st.gpr[EAX], 0);
}

#[test]
fn i386_in_register_arm_x87_sse_ping_pong_and_pinned_fs() {
    let (_g, mut x) = x86_with(Options {
        x87_fp_armed: true,
        in_region_loops: false,
        ..Options::default()
    });
    let mem = MEM + 0x200;
    x.put64(mem, 1.5f64.to_bits());
    x.put64(mem + 8, 2.5f64.to_bits());
    x.put64(mem + 16, 0.0f64.to_bits());
    x.put32(TEB + 0x18, TEB);
    x.put32(TEB + 0x30, PEB);

    // Three separate functions called in a loop to force Int -> x87 -> SSE -> x87 -> SSE
    // transitions across regions via in-register `arm_x87` / `arm_fp` (zero JIT exits):
    //  +0x00: main loop (32x): read fs:[0x18], call +0x100, call +0x120, read fs:[0x30], dec ecx, jne +0, jmp +0x140 (end)
    //  +0x100: pure x87 (fld qword [ebx]; fadd qword [ebx+8]; fstp qword [ebx+16]; ret)
    //  +0x120: SSE2     (movsd xmm0, [ebx+16]; addsd xmm0, [ebx]; movsd [ebx+16], xmm0; ret)
    //  +0x140: end
    let mut code = vec![0x90u8; 0x140];
    #[rustfmt::skip]
    let main: &[u8] = &[
        0x64, 0xa1, 0x18, 0x00, 0x00, 0x00,       // +0:  mov eax, fs:[0x18]
        0xe8, 0xf5, 0x00, 0x00, 0x00,             // +6:  call +0x100 (11 + 0xf5 = 0x100)
        0xe8, 0x10, 0x01, 0x00, 0x00,             // +11: call +0x120 (16 + 0x110 = 0x120)
        0x64, 0x8b, 0x15, 0x30, 0x00, 0x00, 0x00, // +16: mov edx, fs:[0x30]
        0x49,                                     // +23: dec ecx
        0x75, 0xe6,                               // +24: jne +0 (26 - 26 = 0)
        0xe9, 0x21, 0x01, 0x00, 0x00,             // +26: jmp +0x140 (31 + 0x121 = 0x140)
    ];
    #[rustfmt::skip]
    let func_x87: &[u8] = &[
        0xdd, 0x03,             // fld qword [ebx]
        0xdc, 0x43, 0x08,       // fadd qword [ebx+8]
        0xdd, 0x5b, 0x10,       // fstp qword [ebx+16]
        0xc3,                   // ret
    ];
    #[rustfmt::skip]
    let func_sse: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x43, 0x10, // movsd xmm0, [ebx+16]
        0xf2, 0x0f, 0x58, 0x03,       // addsd xmm0, [ebx]
        0xf2, 0x0f, 0x11, 0x43, 0x10, // movsd [ebx+16], xmm0
        0xc3,                         // ret
    ];
    code[0..main.len()].copy_from_slice(main);
    code[0x100..0x100 + func_x87.len()].copy_from_slice(func_x87);
    code[0x120..0x120 + func_sse.len()].copy_from_slice(func_sse);

    let (stop, st) = x.run(&code, &|st| {
        st.gpr[EBX] = u64::from(mem);
        st.gpr[ECX] = 32;
        st.mxcsr = 0x1f80;
    });
    done(&stop);
    assert_eq!(st.gpr[EAX], u64::from(TEB));
    assert_eq!(st.gpr[EDX], u64::from(PEB));
    assert_eq!(st.gpr[ECX], 0);
    assert_eq!(f64::from_bits(x.get64(mem + 16)), 5.5);
}

/// Differential matrix near both 32-bit ends: `wrap_guard_ends=false` vs `true`
/// with `[guest_base + 4 GiB, +64 KiB)` mapped writable, verifying identical
/// stop reason, mod-2³² fault address, registers, memory checksum, and zero
/// touches to the 4 GiB page across dominated two-access sequences.
#[test]
fn i386_wrap_guard_ends_differential_matrix() {
    const GB: u64 = 0xa0_0000_0000;
    const STACK: u64 = 0xa8_0000_0000;
    let g = armor_core::WRAP_GUARD as usize;
    let xs: [u32; 17] = [
        0,
        4,
        8,
        15,
        16,
        0xff,
        0x100,
        0xffff_0000,
        0xffff_00ff,
        0xffff_0100,
        0xffff_ff00,
        0xffff_fff0,
        0xffff_fff8,
        0xffff_fffc,
        0xffff_ffff,
        MEM + 0x400,
        MEM + 0x401,
    ];
    let ds: [i32; 10] = [-256, -32, -16, -8, -4, -2, 4, 0x20, 0x7f, 0xfc];
    let ops: [(&str, &[u8]); 7] = [
        ("mov r32", &[0x8b, 0x86]),
        ("mov m32", &[0x89, 0x86]),
        ("mov r8", &[0x8a, 0x86]),
        ("movups r", &[0x0f, 0x10, 0x86]),
        ("movups m", &[0x0f, 0x11, 0x86]),
        ("movsd r", &[0xf2, 0x0f, 0x10, 0x86]),
        ("lock xadd", &[0xf0, 0x0f, 0xc1, 0x86]),
    ];
    type Outcome = (bool, u32, u64, u64, u64);
    let mut results: [Vec<Outcome>; 2] = [Vec::new(), Vec::new()];
    for (idx, ends) in [false, true].into_iter().enumerate() {
        let opts = Options {
            policy: armor_core::policy::Policy::Proven,
            relax_stack_tso: true,
            wrap_guard: false,
            wrap_guard_ends: ends,
            ..Options::default()
        };
        let (_g, mut x) = x86_at(opts, GB, STACK);
        let mut live = Mapping::new(GB + (1 << 32), g).unwrap();
        live.bytes_mut().fill(0x5a);
        let _lo = Mapping::guard(GB - g as u64, g).unwrap();
        for (_name, op) in ops {
            for d in ds {
                for d2 in [d.wrapping_add(4), -256, 0xf0] {
                    let mut code = op.to_vec();
                    code.extend_from_slice(&d.to_le_bytes());
                    code.extend_from_slice(&[0x8b, 0x8e]);
                    code.extend_from_slice(&d2.to_le_bytes());
                    for b in xs {
                        for k in (0..0x800).step_by(4) {
                            x.put32(MEM + k, 0x2000_0000 + k);
                        }
                        let (stop, st) = x.run(&code, &|st| {
                            st.gpr[ESI] = b.into();
                            st.gpr[EAX] = 0x11;
                            st.gpr[ECX] = 0x22;
                        });
                        let fault = matches!(stop, Stop::Fault { .. });
                        let fa = if fault {
                            st.rt[rt::W_FAULT_ADDR].wrapping_sub(GB) as u32
                        } else {
                            0
                        };
                        let sum = x.mem.bytes()[..0x800]
                            .iter()
                            .fold(0u64, |h, &v| h.wrapping_mul(31).wrapping_add(v.into()));
                        results[idx].push((fault, fa, st.gpr[EAX], st.gpr[ECX], sum));
                    }
                }
            }
        }
        assert!(
            live.bytes_mut().iter().all(|&v| v == 0x5a),
            "4 GiB page was modified (ends={ends})"
        );
    }
    assert_eq!(results[0], results[1]);
}

#[test]
fn cold_els_gc_safepoint_executes_both_hot_and_cold_paths() {
    // 32-bit loop with Mono's exact GC safepoint (`test [esi], 1; je +7; mov eax, eax;
    // call safepoint`) + a second cold `push edx; call helper` arm so both zero-mem
    // and memory-storing cold `els` blocks execute live on AArch64.
    let (_g, mut x) = x86_with(Options {
        policy: armor_core::policy::Policy::Proven,
        in_region_loops: true,
        indirect_ic: true,
        ..Options::default()
    });
    let flag_addr = MEM + 0x100;
    let cnt_addr = MEM + 0x104;
    // Code layout starting at EIP:
    //   0x00: f7 06 01 00 00 00   test dword [esi], 1
    //   0x06: 74 07               je +7 (-> 0x0f)
    //   0x08: 8b c0               mov eax, eax
    //   0x0a: e8 14 00 00 00      call +20 (-> 0x23 safepoint)
    //   0x0f: 83 fa 03            cmp edx, 3
    //   0x12: 75 06               jne +6 (-> 0x1a)
    //   0x14: 52                  push edx
    //   0x15: e8 19 00 00 00      call +25 (-> 0x33 add_arg)
    //   0x1a: 83 c2 01            add edx, 1
    //   0x1d: 49                  dec ecx
    //   0x1e: 75 e0               jnz -32 (-> 0x00)
    //   0x20: f4                  hlt
    //   0x21: 90 90               nop; nop
    //   0x23 (safepoint):
    //         ff 07               inc dword [edi]
    //         c7 06 00 00 00 00   mov dword [esi], 0
    //         c3                  ret
    //   0x2c..0x32: 7x 90
    //   0x33 (add_arg, stdcall ret 4):
    //         8b 44 24 04         mov eax, [esp+4]
    //         01 47 04            add [edi+4], eax
    //         c2 04 00            ret 4
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xf7, 0x06, 0x01, 0x00, 0x00, 0x00,
        0x74, 0x07,
        0x8b, 0xc0,
        0xe8, 0x14, 0x00, 0x00, 0x00,
        0x83, 0xfa, 0x03,
        0x75, 0x06,
        0x52,
        0xe8, 0x19, 0x00, 0x00, 0x00,
        0x83, 0xc2, 0x01,
        0x49,
        0x75, 0xe0,
        0xeb, 0x1b, 0x90, // jmp end (+0x1b -> 0x3d == code.len()); nop
        // 0x23: safepoint
        0xff, 0x07,
        0xc7, 0x06, 0x00, 0x00, 0x00, 0x00,
        0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        // 0x33: add_arg (ret 4)
        0x8b, 0x44, 0x24, 0x04,
        0x01, 0x47, 0x04,
        0xc2, 0x04, 0x00,
    ];
    // Case 1: safepoint not triggered ([flag_addr] = 0), push+call arm triggers once at edx==3.
    x.put32(flag_addr, 0);
    x.put32(cnt_addr, 0);
    x.put32(cnt_addr + 4, 0);
    let (stop, st) = x.run(code, &|st| {
        st.gpr[ESI] = u64::from(flag_addr);
        st.gpr[EDI] = u64::from(cnt_addr);
        st.gpr[ECX] = 10;
        st.gpr[EDX] = 0;
    });
    done(&stop);
    assert_eq!(st.gpr[EDX], 10);
    assert_eq!(st.gpr[ECX], 0);
    assert_eq!(x.get32(cnt_addr), 0);
    assert_eq!(x.get32(cnt_addr + 4), 3);

    // Case 2: safepoint triggered on iteration 0 ([flag_addr] = 1) -> cold call runs,
    // clears flag, returns via RAS, then remaining iterations stay on hot fallthrough.
    x.put32(flag_addr, 1);
    x.put32(cnt_addr, 0);
    x.put32(cnt_addr + 4, 0);
    let (stop, st) = x.run(code, &|st| {
        st.gpr[ESI] = u64::from(flag_addr);
        st.gpr[EDI] = u64::from(cnt_addr);
        st.gpr[ECX] = 10;
        st.gpr[EDX] = 0;
    });
    done(&stop);
    assert_eq!(st.gpr[EDX], 10);
    assert_eq!(st.gpr[ECX], 0);
    assert_eq!(x.get32(flag_addr), 0);
    assert_eq!(x.get32(cnt_addr), 1);
    assert_eq!(x.get32(cnt_addr + 4), 3);
}

/// Regression for P0-2 (`lower_dag` `is_cold_els` inside loops on non-AFP/AVX hosts):
/// sinking a cold `els` exit arm inside a loop with deferred upper-XMM/YMM restores
/// (`post_restore_upper` / `post_unwritten_ymm` / `post_unwritten_ymm_zero`) skipped
/// `leave_loop_to_post` and corrupted upper XMM/YMM lanes. Replays the exact failing
/// loops against `in_region_loops: false` across `afp ∈ {false, true}` and `avx ∈ {false, true}`.
#[test]
fn cold_els_in_loop_preserves_non_afp_xmm_and_ymm_upper_lanes() {
    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self, m: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 20) as u32) % m
        }
    }

    let cases: &[(&str, bool)] = &[
        (
            "0fb6ea83f905720d01d20fb6ea8b5e30e8350000008d5c05170f11772019c0c5cc58f683f9027408895100e81a000000c5fa107e3089d289c383e90175c2e911000000014740ff4744c38b44240431474831d2c3",
            true,
        ),
        (
            "89472c8b4630d8c183c2b1f30f2ae00fbae5107105e82800000001d20f28ff11ed4a7f05e812000000f30f2afdd8c089d883e90175d0e911000000014740ff4744c38b44240431474831d2c3",
            false,
        ),
        (
            "01d383f85a7b0a89470419c0e83e0000000f28c9c5fc28d801d501da39dd720701c3e82100000011d20f28fef30f2acb83fba4760719dbe813000000f30f2ad34975bfe911000000014740ff4744c38b44240431474831d2c3",
            true,
        ),
    ];

    for &(hex, needs_avx) in cases {
        let code: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        for afp in [false, true] {
            for avx in [false, true] {
                if needs_avx && !avx {
                    continue;
                }
                let mk = |loops: bool| Options {
                    features: armor_core::Features {
                        afp,
                        ..armor_core::Features::MODERN
                    },
                    avx,
                    policy: armor_core::policy::Policy::Proven,
                    in_region_loops: loops,
                    indirect_ic: true,
                    tso_forward: true,
                    fuel_poll: false,
                    ..Options::default()
                };
                let (_g, mut x_ref) = x86_with(mk(false));
                let mut ref_outs = Vec::new();
                for seed in 1..=32u64 {
                    let mut q = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                    for w in 0..0x100 {
                        x_ref.put32(MEM + 4 * w, q.next_u32(u32::MAX));
                    }
                    let g: Vec<u32> = (0..5)
                        .map(|_| {
                            if q.next_u32(2) == 0 {
                                q.next_u32(8)
                            } else {
                                q.next_u32(u32::MAX)
                            }
                        })
                        .collect();
                    let xm: Vec<u128> = (0..16)
                        .map(|_| {
                            (0..4).fold(0u128, |a, _| {
                                a << 32 | u128::from((q.next_u32(200) as f32 - 100.0).to_bits())
                            })
                        })
                        .collect();
                    let (stop, st) = x_ref.run(&code, &|s| {
                        for (k, v) in [(EAX, 0), (EDX, 1), (EBX, 2), (EBP, 3)] {
                            s.gpr[k] = u64::from(g[v]);
                        }
                        s.gpr[ESI] = u64::from(MEM + 0x100);
                        s.gpr[EDI] = u64::from(MEM + 0x300);
                        s.gpr[ECX] = 1 + u64::from(g[4] % 12);
                        s.fuel = 400;
                        for k in 0..8 {
                            s.xmm[k] = xm[k];
                            if avx {
                                s.ymm_hi[k] = xm[k + 8];
                            }
                        }
                        if avx {
                            s.ymm_dirty();
                        }
                        s.x87_ftw = 0x0fff;
                        s.x87_fsw = 6 << 11;
                        s.x87_st[6] = 1.5f64.to_bits();
                    });
                    ref_outs.push((
                        format!("{stop:?}"),
                        st.gpr[..8].to_vec(),
                        st.gpr[X86_ESP],
                        st.rip,
                        st.xmm,
                        st.ymm_hi,
                    ));
                }
                drop((x_ref, _g));

                let (_g, mut x_loop) = x86_with(mk(true));
                for (idx, expected) in ref_outs.iter().enumerate() {
                    let seed = idx as u64 + 1;
                    let mut q = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                    for w in 0..0x100 {
                        x_loop.put32(MEM + 4 * w, q.next_u32(u32::MAX));
                    }
                    let g: Vec<u32> = (0..5)
                        .map(|_| {
                            if q.next_u32(2) == 0 {
                                q.next_u32(8)
                            } else {
                                q.next_u32(u32::MAX)
                            }
                        })
                        .collect();
                    let xm: Vec<u128> = (0..16)
                        .map(|_| {
                            (0..4).fold(0u128, |a, _| {
                                a << 32 | u128::from((q.next_u32(200) as f32 - 100.0).to_bits())
                            })
                        })
                        .collect();
                    let (stop, st) = x_loop.run(&code, &|s| {
                        for (k, v) in [(EAX, 0), (EDX, 1), (EBX, 2), (EBP, 3)] {
                            s.gpr[k] = u64::from(g[v]);
                        }
                        s.gpr[ESI] = u64::from(MEM + 0x100);
                        s.gpr[EDI] = u64::from(MEM + 0x300);
                        s.gpr[ECX] = 1 + u64::from(g[4] % 12);
                        s.fuel = 400;
                        for k in 0..8 {
                            s.xmm[k] = xm[k];
                            if avx {
                                s.ymm_hi[k] = xm[k + 8];
                            }
                        }
                        if avx {
                            s.ymm_dirty();
                        }
                        s.x87_ftw = 0x0fff;
                        s.x87_fsw = 6 << 11;
                        s.x87_st[6] = 1.5f64.to_bits();
                    });
                    let got = (
                        format!("{stop:?}"),
                        st.gpr[..8].to_vec(),
                        st.gpr[X86_ESP],
                        st.rip,
                        st.xmm,
                        st.ymm_hi,
                    );
                    assert_eq!(
                        &got, expected,
                        "P0-2 mismatch afp={afp} avx={avx} seed={seed}"
                    );
                }
            }
        }
    }
}

/// Regression for `!afp` + `in_region_loops` `SavedLoopXmm` upper-lane corruption:
/// when a loop-carried scalar XMM (`loop_saved[x]`) is the `base` of a scalar op
/// whose own result is read at wider width inside the loop (`addps`, `addsd`,
/// `movups`, cross-register `vmovaps + cvtsi2ss`, or via a diamond block param),
/// `GetXmm(x)` holds zeroed/stale upper lanes on iteration 2+, so `deferred_upper`
/// must map `GetXmm(x)` (and `root == (0, x)` block params) to `SavedLoopXmm(x)`.
#[test]
fn i386_non_afp_loop_saved_scalar_xmm_wide_consumer_preserves_upper_lanes() {
    use armor_core::policy::Policy;

    let pack = |a: [f32; 4]| {
        a.iter()
            .rev()
            .fold(0u128, |acc, f| (acc << 32) | u128::from(f.to_bits()))
    };

    // 1. Exact minimal repro: cvtsi2ss xmm7, ebx; addps xmm5, xmm7; mulss xmm7, xmm3; dec ecx; jnz -14
    let repro_addps: &[u8] = &[
        0xf3, 0x0f, 0x2a, 0xfb, // cvtsi2ss xmm7, ebx
        0x0f, 0x58, 0xef, // addps xmm5, xmm7
        0xf3, 0x0f, 0x59, 0xfb, // mulss xmm7, xmm3
        0x49, // dec ecx
        0x75, 0xf2, // jnz -14
    ];
    for afp in [false, true] {
        for loops in [false, true] {
            for policy in [Policy::Strict, Policy::Proven] {
                let (_g, mut x) = x86_with(Options {
                    features: armor_core::Features {
                        afp,
                        ..armor_core::Features::MODERN
                    },
                    in_region_loops: loops,
                    policy,
                    fuel_poll: false,
                    ..Options::default()
                });
                for n in [1u64, 2, 5] {
                    let (stop, st) = x.run(repro_addps, &|s| {
                        s.gpr[EBX] = 3;
                        s.gpr[ECX] = n;
                        s.fuel = 400;
                        s.xmm[5] = pack([0.0; 4]);
                        s.xmm[7] = pack([9.0, 10.0, 20.0, 30.0]);
                        s.xmm[3] = pack([2.0, 77.0, 88.0, 99.0]);
                    });
                    done(&stop);
                    let want5 = pack([
                        3.0 * n as f32,
                        10.0 * n as f32,
                        20.0 * n as f32,
                        30.0 * n as f32,
                    ]);
                    let want7 = pack([6.0, 10.0, 20.0, 30.0]);
                    assert_eq!(
                        st.xmm[5], want5,
                        "repro_addps xmm5 afp={afp} loops={loops} policy={policy:?} n={n}"
                    );
                    assert_eq!(
                        st.xmm[7], want7,
                        "repro_addps xmm7 afp={afp} loops={loops} policy={policy:?} n={n}"
                    );
                }
            }
        }
    }

    // 2-5. Additional wide-consumer shapes compared loops=true vs loops=false at afp=false:
    //   - `addsd` reading 64-bit LANE_D of a 32-bit `mulss` chain
    //   - `movups [edi], xmm7` storing all 128 bits before `mulss` back-edge
    //   - AVX `vmovaps ymm1, ymm7; cvtsi2ss xmm1, eax; addss xmm7, xmm7`
    //   - Diamond CFG passing `GetXmm(7)` across a `V128` block param into `cvtsi2ss` + `addps`
    let cases: &[(&str, bool, &[u8])] = &[
        (
            "addsd_reads_mulss",
            false,
            &[
                0xf3, 0x0f, 0x59, 0xc9, // mulss xmm1, xmm1
                0xf2, 0x0f, 0x58, 0xe9, // addsd xmm5, xmm1
                0xf3, 0x0f, 0x58, 0xcf, // addss xmm1, xmm7
                0x49, // dec ecx
                0x75, 0xf1, // jnz -15
            ],
        ),
        (
            "movups_store_before_mulss",
            false,
            &[
                0xf3, 0x0f, 0x58, 0xfe, // addss xmm7, xmm6
                0x0f, 0x11, 0x7f, 0x00, // movups [edi], xmm7
                0xf3, 0x0f, 0x59, 0xfb, // mulss xmm7, xmm3
                0x49, // dec ecx
                0x75, 0xf1, // jnz -15
            ],
        ),
        (
            "avx_cross_reg_vmovaps_cvtsi2ss",
            true,
            &[
                0xc5, 0xfc, 0x28, 0xcf, // vmovaps ymm1, ymm7
                0xf3, 0x0f, 0x2a, 0xc8, // cvtsi2ss xmm1, eax
                0xf3, 0x0f, 0x58, 0xff, // addss xmm7, xmm7
                0x49, // dec ecx
                0x75, 0xf1, // jnz -15
            ],
        ),
        (
            "diamond_param_getxmm_cvtsi2ss_addps",
            false,
            &[
                0x85, 0xc0, // test eax, eax
                0x74, 0x04, // jz +4
                0x83, 0xc3, 0x01, // add ebx, 1
                0x90, // nop
                0xf3, 0x0f, 0x2a, 0xfb, // cvtsi2ss xmm7, ebx
                0x0f, 0x58, 0xef, // addps xmm5, xmm7
                0xf3, 0x0f, 0x59, 0xfb, // mulss xmm7, xmm3
                0x49, // dec ecx
                0x75, 0xea, // jnz -22
            ],
        ),
    ];

    let init = |s: &mut CpuState, n: u64, avx: bool| {
        s.gpr[EAX] = 7;
        s.gpr[EBX] = 3;
        s.gpr[ECX] = n;
        s.gpr[EDI] = u64::from(MEM + 0x200);
        s.fuel = 400;
        s.xmm[1] = pack([1.5, 2.5, 3.5, 4.5]);
        s.xmm[3] = pack([2.0, 77.0, 88.0, 99.0]);
        s.xmm[5] = pack([0.25, 0.5, 0.75, 1.0]);
        s.xmm[6] = pack([1.25, -2.0, 3.0, -4.0]);
        s.xmm[7] = pack([9.0, 10.0, 20.0, 30.0]);
        if avx {
            s.ymm_hi[7] = pack([11.0, 12.0, 13.0, 14.0]);
            s.ymm_dirty();
        }
    };

    for &(name, avx, code) in cases {
        let mk = |loops: bool| Options {
            features: armor_core::Features {
                afp: false,
                ..armor_core::Features::MODERN
            },
            avx,
            in_region_loops: loops,
            policy: Policy::Proven,
            fuel_poll: false,
            ..Options::default()
        };
        let mut ref_outs = Vec::new();
        {
            let (_g0, mut x_ref) = x86_with(mk(false));
            for n in [1u64, 2, 5] {
                for off in 0..4u32 {
                    x_ref.put32(MEM + 0x200 + 4 * off, 0xdead_beef);
                }
                let (s0, st0) = x_ref.run(code, &|s| init(s, n, avx));
                done(&s0);
                let mem: [u32; 4] =
                    core::array::from_fn(|off| x_ref.get32(MEM + 0x200 + 4 * off as u32));
                ref_outs.push((n, st0.xmm, st0.ymm_hi, mem));
            }
        }
        {
            let (_g1, mut x_loop) = x86_with(mk(true));
            for (n, want_xmm, want_ymm, want_mem) in ref_outs {
                for off in 0..4u32 {
                    x_loop.put32(MEM + 0x200 + 4 * off, 0xdead_beef);
                }
                let (s1, st1) = x_loop.run(code, &|s| init(s, n, avx));
                done(&s1);
                assert_eq!(st1.xmm, want_xmm, "{name} xmm n={n}");
                assert_eq!(st1.ymm_hi, want_ymm, "{name} ymm_hi n={n}");
                for (off, want_w) in want_mem.into_iter().enumerate() {
                    assert_eq!(
                        x_loop.get32(MEM + 0x200 + 4 * off as u32),
                        want_w,
                        "{name} mem+{:#x} n={n}",
                        4 * off
                    );
                }
            }
        }
    }
}

/// Regression for `!afp` `Op::VInsLow` lane demand (`lower.rs:2640`): `movsd xmm0, xmm3`
/// reading a deferred scalar-single result (`maxss xmm3, xmm2`) must demand all of
/// `esz` (`LANE_D`, lanes 0..1) from `xmm3`, not `d.min(e)`, so lane 1 of `xmm3` is
/// never lost on non-AFP hosts.
#[test]
fn i386_non_afp_vinslow_preserves_lane1_from_deferred_scalar_single() {
    use armor_core::policy::Policy;

    let pack = |a: [f32; 4]| {
        a.iter()
            .rev()
            .fold(0u128, |acc, f| (acc << 32) | u128::from(f.to_bits()))
    };

    // Exact minimal repro:
    //   movaps   xmm4, xmm0
    //   movsd    xmm4, xmm2
    //   maxss    xmm3, xmm2
    //   movsd    xmm0, xmm3
    //   cvtsi2ss xmm3, eax
    let straight: &[u8] = &[
        0x0f, 0x28, 0xe0, // movaps xmm4, xmm0
        0xf2, 0x0f, 0x10, 0xe2, // movsd xmm4, xmm2
        0xf3, 0x0f, 0x5f, 0xda, // maxss xmm3, xmm2
        0xf2, 0x0f, 0x10, 0xc3, // movsd xmm0, xmm3
        0xf3, 0x0f, 0x2a, 0xd8, // cvtsi2ss xmm3, eax
    ];
    let mut looped = straight.to_vec();
    looped.extend_from_slice(&[
        0x49, // dec ecx
        0x75, 0xea, // jnz -22 (back to start)
    ]);

    for (name, code, iters) in [
        ("straight", straight, 1u64),
        ("loop_1", looped.as_slice(), 1),
        ("loop_4", looped.as_slice(), 4),
    ] {
        let (_g0, mut ref_x) = x86_with(Options {
            features: armor_core::Features {
                afp: true,
                ..armor_core::Features::MODERN
            },
            in_region_loops: false,
            policy: Policy::Strict,
            fuel_poll: false,
            ..Options::default()
        });
        let init = |s: &mut armor_core::state::CpuState| {
            s.gpr[EAX] = 42;
            s.gpr[ECX] = iters;
            s.fuel = 400;
            s.xmm[0] = pack([1.0, 2.0, 3.0, 4.0]);
            s.xmm[2] = pack([5.0, 6.0, 7.0, 8.0]);
            s.xmm[3] = pack([2.5, 11.0, 12.0, 13.0]);
            s.xmm[4] = pack([99.0, 98.0, 97.0, 96.0]);
        };
        let (stop_ref, st_ref) = ref_x.run(code, &init);
        done(&stop_ref);
        drop(ref_x);
        drop(_g0);
        assert_eq!(
            (st_ref.xmm[0] >> 32) as u32,
            11.0f32.to_bits(),
            "{name}: reference xmm0 lane 1 must equal xmm3 lane 1 (11.0)"
        );

        for afp in [false, true] {
            for loops in [false, true] {
                let (_g, mut x) = x86_with(Options {
                    features: armor_core::Features {
                        afp,
                        ..armor_core::Features::MODERN
                    },
                    in_region_loops: loops,
                    policy: Policy::Proven,
                    fuel_poll: false,
                    ..Options::default()
                });
                let (stop, st) = x.run(code, &init);
                done(&stop);
                for reg in [0usize, 2, 3, 4] {
                    assert_eq!(
                        st.xmm[reg], st_ref.xmm[reg],
                        "{name} xmm{reg} mismatch afp={afp} loops={loops}"
                    );
                }
            }
        }
    }
}

/// Adversarial test for `Mode::X86` stack-bounds-guarded `[ebp±k]` `StackRelaxed`:
/// - Valid stack `EBP` inside `[ESP, TEB32.StackBase)` with `ESP >= TEB32.StackLimit`
///   executes plain `ldr`/`str` with zero traps and preserves live entry `EFLAGS`.
/// - Out-of-bounds / FPO `EBP` (above `StackBase`, below `ESP`, custom coroutine stack
///   `ESP < TEB32.StackLimit`, fiber `ESP > StackBase`, null `TEB32`, and 32-bit wrap
///   edges near `0` and `0xFFFF_FFF0`) traps ONCE via `Reason::EbpNotStack`, recompiles
///   permanently with `EBP` kept `Ordering::Tso`, never re-traps, and preserves exact
///   guest registers and live `EFLAGS`.
/// - Prologues (`push ebp; mov ebp, esp`), epilogues (`leave; ret`), `lea` regions,
///   Linux `!immutable_teb`, and `hot #5` (`add ebp, 4` loops) obey exact stats & semantics.
#[test]
fn i386_ebp_stack_guard_relaxes_stack_and_recompiles_fpo_traps() {
    use armor_core::policy::Policy;
    use core::sync::atomic::Ordering::Relaxed;

    // Region with 2 invariant `[ebp±k]` accesses + live entry CF read (`adc eax, 0`):
    //   mov eax, [ebp+8]
    //   adc eax, 0
    //   mov [ebp-4], eax
    //   add eax, [ebp-4]
    let code: &[u8] = &[
        0x8b, 0x45, 0x08, // mov eax, [ebp+8]
        0x83, 0xd0, 0x00, // adc eax, 0 (reads incoming CF!)
        0x89, 0x45, 0xfc, // mov [ebp-4], eax
        0x03, 0x45, 0xfc, // add eax, [ebp-4]
    ];

    // 1. Valid stack frame with `immutable_teb = true` (`TEB32.StackLimit <= ESP <= EBP < StackBase`)
    //    sets `ebp_guarded == 1` and `ebp_not_stack == 0`; `immutable_teb = false` (Linux) emits
    //    no guard (`ebp_guarded == 0`).
    for use_teb in [true, false] {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: use_teb,
            ..Options::default()
        });
        let teb = MEM + 0x100;
        let stack_limit = MEM + 0x200;
        let esp = MEM + 0x400;
        let ebp = MEM + 0x480;
        let stack_base = MEM + 0x800;
        x.put32(teb + 4, stack_base);
        x.put32(teb + 8, stack_limit);
        x.put32(ebp + 8, 20);
        x.put32(ebp - 4, 0);
        let (stop, st) = x.run(code, &|s| {
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb), 0];
            load_flags(s, 0x203); // CF = 1
        });
        done(&stop);
        assert_eq!(st.gpr[EAX], 42, "use_teb={use_teb}: (20 + CF=1) * 2");
        assert_eq!(x.get32(ebp - 4), 21, "use_teb={use_teb}");
        assert_eq!(x.f.cache.stats.compiles.load(Relaxed), 1);
        assert_eq!(
            x.f.cache.stats.ebp_guarded.load(Relaxed),
            u64::from(use_teb),
            "use_teb={use_teb}: ebp_guarded counter"
        );
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 0);
    }

    // 2. FPO / out-of-bounds / coroutine-stack cases: each must trap ONCE to
    //    `EbpNotStack`, recompile with `ebp_stack_guard = false`, preserve incoming
    //    CF=1, and never re-trap.
    let teb = MEM + 0x100;
    let fpo_cases: &[(&str, u32, u32, u32, u32, u32)] = &[
        // (name, teb_base, stack_limit, stack_base, esp, ebp)
        (
            "above_stack_base",
            teb,
            MEM + 0x200,
            MEM + 0x500,
            MEM + 0x400,
            MEM + 0x700,
        ),
        (
            "below_esp",
            teb,
            MEM + 0x200,
            MEM + 0x800,
            MEM + 0x600,
            MEM + 0x480,
        ),
        (
            "ebp_eq_esp_neg_off",
            teb,
            MEM + 0x200,
            MEM + 0x800,
            MEM + 0x480,
            MEM + 0x480,
        ),
        (
            "fiber_esp_gt_stack_base",
            teb,
            MEM + 0x200,
            MEM + 0x300,
            MEM + 0x600,
            MEM + 0x480,
        ),
        // Custom coroutine stack below a heap object sitting below `TEB32.StackBase`:
        // `ESP < TEB32.StackLimit <= EBP < TEB32.StackBase` MUST trap!
        (
            "esp_below_stack_limit",
            teb,
            MEM + 0x500,
            MEM + 0x800,
            MEM + 0x400,
            MEM + 0x600,
        ),
        ("null_teb", 0, 0, MEM + 0x800, MEM + 0x400, MEM + 0x480),
    ];
    for &(name, teb_addr, stack_limit, stack_base, esp, ebp) in fpo_cases {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            ..Options::default()
        });
        if teb_addr != 0 {
            x.put32(teb_addr + 4, stack_base);
            x.put32(teb_addr + 8, stack_limit);
        }
        x.put32(ebp + 8, 30);
        x.put32(ebp - 4, 0);
        let (stop, st) = x.run(code, &|s| {
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb_addr), 0];
            load_flags(s, 0x203); // CF = 1
        });
        done(&stop);
        assert_eq!(st.gpr[EAX], 62, "{name}: (30 + CF=1) * 2");
        assert_eq!(x.get32(ebp - 4), 31, "{name}");
        assert_eq!(
            x.f.cache.stats.compiles.load(Relaxed),
            2,
            "{name}: expected exactly 1 guarded compile + 1 TSO recompile"
        );
        assert_eq!(
            x.f.cache.stats.ebp_not_stack.load(Relaxed),
            1,
            "{name}: expected exactly 1 EbpNotStack trap"
        );
        // Second execution with same FPO EBP must hit cached TSO region (0 new compiles).
        x.put32(ebp + 8, 50);
        let (stop2, st2) = x.rerun(code, &|s| {
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb_addr), 0];
            load_flags(s, 0x203); // CF = 1
        });
        done(&stop2);
        assert_eq!(st2.gpr[EAX], 102, "{name} rerun");
        assert_eq!(
            x.f.cache.stats.compiles.load(Relaxed),
            2,
            "{name}: must never re-trap after TSO recompile"
        );
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 1);
        // Even after cache invalidation, `ebp_not_stack` persists (1 compile, 0 traps).
        let (stop3, st3) = x.run(code, &|s| {
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb_addr), 0];
            load_flags(s, 0x203); // CF = 1
        });
        done(&stop3);
        assert_eq!(st3.gpr[EAX], 102, "{name} run after inval");
        assert_eq!(
            x.f.cache.stats.compiles.load(Relaxed),
            3,
            "{name}: ebp_not_stack must persist across invalidation"
        );
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 1);
    }

    // 3. 32-bit wraparound edges near `0x0` and `0xFFFF_FFF0` (faulting guest mem,
    //    verifying guard rejects wraparound BEFORE executing relaxed loads):
    for (name, esp, ebp, stack_limit, stack_base) in [
        ("wrap_near_zero", 0u32, 2u32, 0u32, 0x1000u32),
        (
            "wrap_near_u32_max",
            0xffff_ffe0u32,
            0xffff_fff8u32,
            0xffff_f000u32,
            0xffff_ffffu32,
        ),
    ] {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            ..Options::default()
        });
        x.put32(teb + 4, stack_base);
        x.put32(teb + 8, stack_limit);
        let (stop, _) = x.run(code, &|s| {
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb), 0];
        });
        assert!(
            matches!(
                stop,
                Stop::Fault {
                    reason: Reason::Access,
                    ..
                }
            ),
            "{name}: expected guest Access fault after TSO recompile, got {stop:?}"
        );
        assert_eq!(
            x.f.cache.stats.compiles.load(Relaxed),
            2,
            "{name}: wrap edge must trap guard and recompile to TSO before faulting"
        );
    }

    // 4. Prologue (`push ebp; mov ebp, esp; sub esp, 0x20; mov [ebp-4], eax; mov ecx, [ebp+8]`):
    //    zero runtime guard (`ebp_guarded == 0`, `ebp_sp_relaxed == 1`), works even with null TEB!
    {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            ..Options::default()
        });
        let prologue: &[u8] = &[
            0x55, // push ebp
            0x89, 0xe5, // mov ebp, esp
            0x83, 0xec, 0x20, // sub esp, 0x20
            0x89, 0x45, 0xfc, // mov [ebp-4], eax
            0x8b, 0x4d, 0x08, // mov ecx, [ebp+8]
        ];
        let esp0 = MEM + 0x500;
        x.put32(esp0 + 4, 0x1234_5678); // [ebp+8] after `push ebp; mov ebp, esp`
        let (stop, st) = x.run(prologue, &|s| {
            s.gpr[EAX] = 0xdead_beef;
            s.gpr[X86_ESP] = u64::from(esp0);
            s.gpr[EBP] = 0; // FPO/zero entry EBP must NOT trap!
            s.seg_base = [0, 0];
        });
        done(&stop);
        assert_eq!(st.gpr[ECX], 0x1234_5678);
        assert_eq!(x.get32(esp0 - 8), 0xdead_beef);
        assert_eq!(x.f.cache.stats.ebp_guarded.load(Relaxed), 0);
        assert_eq!(x.f.cache.stats.ebp_sp_relaxed.load(Relaxed), 1);
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 0);
    }

    // 5. Epilogue (`mov eax, [ebp-4]; mov [ebp-8], eax; leave`) + `lea` region:
    //    both execute cleanly with `ebp_guarded == 1` and 0 traps on a valid TEB32 stack.
    {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            ..Options::default()
        });
        let epilogue: &[u8] = &[
            0x8b, 0x45, 0xfc, // mov eax, [ebp-4]
            0x89, 0x45, 0xf8, // mov [ebp-8], eax
            0xc9, // leave
        ];
        let esp = MEM + 0x400;
        let ebp = MEM + 0x480;
        x.put32(teb + 4, MEM + 0x800);
        x.put32(teb + 8, MEM + 0x200);
        x.put32(ebp - 4, 77);
        x.put32(ebp, 0x5555_6666); // saved caller ebp popped by `leave`
        let (stop, st) = x.run(epilogue, &|s| {
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb), 0];
        });
        done(&stop);
        assert_eq!(st.gpr[EAX], 77);
        assert_eq!(st.gpr[EBP], 0x5555_6666);
        assert_eq!(st.gpr[X86_ESP], u64::from(ebp + 4));
        assert_eq!(x.get32(ebp - 8), 77);
        assert_eq!(x.f.cache.stats.ebp_guarded.load(Relaxed), 1);
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 0);
    }
    {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            ..Options::default()
        });
        let lea_code: &[u8] = &[
            0x8d, 0x45, 0xf0, // lea eax, [ebp-0x10]
            0x89, 0x08, // mov [eax], ecx
            0x8b, 0x55, 0xec, // mov edx, [ebp-0x14]
            0x89, 0x55, 0xe8, // mov [ebp-0x18], edx
        ];
        let esp = MEM + 0x400;
        let ebp = MEM + 0x480;
        x.put32(teb + 4, MEM + 0x800);
        x.put32(teb + 8, MEM + 0x200);
        x.put32(ebp - 0x14, 99);
        let (stop, st) = x.run(lea_code, &|s| {
            s.gpr[ECX] = 123;
            s.gpr[X86_ESP] = u64::from(esp);
            s.gpr[EBP] = u64::from(ebp);
            s.seg_base = [u64::from(teb), 0];
        });
        done(&stop);
        assert_eq!(st.gpr[EDX], 99);
        assert_eq!(x.get32(ebp - 0x10), 123);
        assert_eq!(x.get32(ebp - 0x18), 99);
        assert_eq!(x.f.cache.stats.ebp_guarded.load(Relaxed), 1);
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 0);
    }

    // 6. `hot #5` (`add ebp, 4; add eax, [ebp]; dec ecx; jnz -9`): loop mutates EBP,
    //    so it must NOT emit a guard (`ebp_guarded == 0`, `ebp_not_stack == 0`) even on heap EBP.
    {
        let (_g, mut x) = x86_with(Options {
            policy: Policy::Proven,
            relax_stack_tso: true,
            ebp_stack_guard: true,
            immutable_teb: true,
            in_region_loops: true,
            ..Options::default()
        });
        let hot5: &[u8] = &[
            0x83, 0xc5, 0x04, // add ebp, 4
            0x03, 0x45, 0x00, // add eax, [ebp]
            0x49, // dec ecx
            0x75, 0xf7, // jnz -9
        ];
        let arr = MEM + 0x600;
        for i in 1..=4u32 {
            x.put32(arr + i * 4, i * 10);
        }
        x.put32(teb + 4, MEM + 0x500);
        x.put32(teb + 8, MEM + 0x200);
        let (stop, st) = x.run(hot5, &|s| {
            s.gpr[EAX] = 0;
            s.gpr[ECX] = 4;
            s.gpr[X86_ESP] = u64::from(MEM + 0x400);
            s.gpr[EBP] = u64::from(arr); // heap pointer > StackBase!
            s.seg_base = [u64::from(teb), 0];
        });
        done(&stop);
        assert_eq!(st.gpr[EAX], 100);
        assert_eq!(x.f.cache.stats.ebp_guarded.load(Relaxed), 0);
        assert_eq!(x.f.cache.stats.ebp_not_stack.load(Relaxed), 0);
    }
}

#[test]
fn defer_cold_x87_joins_preserves_fsw_ie_when_ax_overwritten() {
    // Opus P2 regression: `fld; fcom; fnstsw ax; jne` then both diamond arms do
    // `fcom [NaN]; fnstsw ax; test ah, 5` followed by `mov eax, 7` in the join.
    // Even though `AX` is dead at the join, the NaN `fcom` in each arm sets
    // `FSW.IE` (bit 0) and must NOT be sunk off the hot path!
    let (_g, mut x) = x86_with(Options {
        policy: armor_core::policy::Policy::Proven,
        ..Options::default()
    });
    let nan_addr = MEM + 0x200;
    let one_addr = MEM + 0x208;
    x.put64(nan_addr, 0x7ff8_0000_0000_0000u64); // QNaN f64
    x.put64(one_addr, 1.0f64.to_bits());
    let code: &[u8] = &[
        0xdd, 0x06, // fld qword [esi] (1.0)
        0xd8, 0xd1, // fcom st(1)
        0xdf, 0xe0, // fnstsw ax
        0x85, 0xc9, // test ecx, ecx
        0x75, 0x09, // jnz +9 (arm2)
        // arm1: fcom qword [edi] (NaN); fnstsw ax; test ah, 5; jmp +7
        0xdc, 0x17, // fcom qword [edi]
        0xdf, 0xe0, // fnstsw ax
        0xf6, 0xc4, 0x05, // test ah, 5
        0xeb, 0x07, // jmp +7 (join)
        // arm2: fcom qword [edi] (NaN); fnstsw ax; test ah, 5
        0xdc, 0x17, // fcom qword [edi]
        0xdf, 0xe0, // fnstsw ax
        0xf6, 0xc4, 0x05, // test ah, 5
        // join: mov eax, 7
        0xb8, 0x07, 0x00, 0x00, 0x00,
    ];
    for ecx in [0u64, 1u64] {
        let (stop, st) = x.run(code, &|s| {
            s.gpr[ESI] = u64::from(one_addr);
            s.gpr[EDI] = u64::from(nan_addr);
            s.gpr[ECX] = ecx;
            s.x87_fsw = 0;
            s.x87_ftw = 0xffff;
        });
        done(&stop);
        assert_eq!(st.gpr[EAX], 7);
        assert_ne!(
            st.x87_fsw & 1,
            0,
            "ecx={ecx}: FSW.IE must be set after fcom [NaN] (got fsw={:#06x})",
            st.x87_fsw
        );
    }

    // Head-NaN diamond + straight-line dead-AX `fcom [NaN]; fnstsw ax; fcom [2.0]; fnstsw ax; test ah, 5; mov eax, 7`:
    // Even after `Extract(Insert)` / DCE makes the first `X87Cmp` value unused,
    // its sticky `FSW.IE` (bit 0) must still be set!
    let two_addr = MEM + 0x210;
    x.put64(two_addr, 2.0f64.to_bits());
    let head_nan_diamond: &[u8] = &[
        0xdd, 0x06, // fld qword [esi] (1.0)
        0xdc, 0x17, // fcom qword [edi] (NaN) -> must set FSW.IE!
        0xdf, 0xe0, // fnstsw ax
        0x85, 0xc9, // test ecx, ecx
        0x75, 0x09, // jnz +9
        0xdc, 0x12, // fcom qword [edx] (2.0)
        0xdf, 0xe0, // fnstsw ax
        0xf6, 0xc4, 0x05, // test ah, 5
        0xeb, 0x07, // jmp +7
        0xdc, 0x12, // fcom qword [edx] (2.0)
        0xdf, 0xe0, // fnstsw ax
        0xf6, 0xc4, 0x05, // test ah, 5
        0xb8, 0x07, 0x00, 0x00, 0x00, // mov eax, 7
    ];
    for ecx in [0u64, 1u64] {
        let (stop, st) = x.run(head_nan_diamond, &|s| {
            s.gpr[ESI] = u64::from(one_addr);
            s.gpr[EDI] = u64::from(nan_addr);
            s.gpr[EDX] = u64::from(two_addr);
            s.gpr[ECX] = ecx;
            s.x87_fsw = 0;
            s.x87_ftw = 0xffff;
        });
        done(&stop);
        assert_eq!(st.gpr[EAX], 7);
        assert_ne!(
            st.x87_fsw & 1,
            0,
            "head_nan_diamond ecx={ecx}: FSW.IE lost (got fsw={:#06x})",
            st.x87_fsw
        );
    }

    let straight_line: &[u8] = &[
        0xdd, 0x06, // fld qword [esi] (1.0)
        0xdc, 0x17, // fcom qword [edi] (NaN) -> must set FSW.IE!
        0xdf, 0xe0, // fnstsw ax
        0xdc, 0x12, // fcom qword [edx] (2.0)
        0xdf, 0xe0, // fnstsw ax
        0xf6, 0xc4, 0x05, // test ah, 5
        0xb8, 0x07, 0x00, 0x00, 0x00, // mov eax, 7
    ];
    let (stop, st) = x.run(straight_line, &|s| {
        s.gpr[ESI] = u64::from(one_addr);
        s.gpr[EDI] = u64::from(nan_addr);
        s.gpr[EDX] = u64::from(two_addr);
        s.x87_fsw = 0;
        s.x87_ftw = 0xffff;
    });
    done(&stop);
    assert_eq!(st.gpr[EAX], 7);
    assert_ne!(
        st.x87_fsw & 1,
        0,
        "straight_line: FSW.IE lost (got fsw={:#06x})",
        st.x87_fsw
    );

    // LoopX87: dead `fcomi st(1)` inside an in-region x87 loop must still set
    // `FSW.IE` when `st(1)` is NaN (`recompute_loop_x87_hot_live`).
    drop(x);
    drop(_g);
    let loop_x87: &[u8] = &[
        0xdc, 0x06, // fadd qword [esi]
        0xdb, 0xf1, // fcomi st, st(1)
        0xdc, 0x06, // fadd qword [esi]
        0x49, // dec ecx
        0x83, 0xf9, 0x00, // cmp ecx, 0
        0x75, 0xf4, // jnz -12 (back to fadd)
    ];
    let (_gl, mut xl) = x86_with(Options {
        policy: armor_core::policy::Policy::Proven,
        in_region_loops: true,
        ..Options::default()
    });
    xl.put64(one_addr, 1.0f64.to_bits());
    let (stop, st) = xl.run(loop_x87, &|s| {
        s.gpr[ESI] = u64::from(one_addr);
        s.gpr[ECX] = 3;
        s.x87_st[0] = 1.0f64.to_bits();
        s.x87_st[1] = 0x7ff8_0000_0000_0000u64; // QNaN
        s.x87_fsw = 0; // TOP=0
        s.x87_ftw = 0xfff0; // ST(0), ST(1) valid
    });
    done(&stop);
    assert_eq!(st.gpr[ECX], 0);
    assert_ne!(
        st.x87_fsw & 1,
        0,
        "loop_x87: FSW.IE lost on dead fcomi in LoopX87 (got fsw={:#06x})",
        st.x87_fsw
    );
}
