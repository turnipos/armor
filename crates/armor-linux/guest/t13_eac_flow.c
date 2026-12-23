// Phase 5e-prep guest (x86-64 and i386 builds): what an EAC bootstrapper
// and Proton's Wine lean on beyond t9-t12.
// - FP state across a signal handler: XMM0, MXCSR, the x87 control word and
//   ST(0) survive a handler that starts clean and clobbers them, and the
//   handler's ucontext shows the interrupted values (i386: _fpstate_32).
// - PTRACE_GETFPREGS / SETFPREGS (i386 also GETFPXREGS) on a stopped child.
// - PTRACE_GET_SYSCALL_INFO at syscall entry and exit stops.
// - clone3(CLONE_CLEAR_SIGHAND): handled signals reset, ignored ones kept.
// - Syscall User Dispatch on this bitness's own syscall instruction.
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#if defined(__x86_64__)
#define ARCH 0xc000003eu
#define REG_RES REG_RAX
#else
#define ARCH 0x40000003u
#define REG_RES REG_EAX
#endif

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static const unsigned char PATTERN[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
static const unsigned char PATTERN2[16] = {0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
                                           0xa8, 0xa9, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf};

// tgkill(pid, tid, sig) by this bitness's own syscall instruction, with
// XMM0, MXCSR, FCW and ST(0) = pi live across it; what they hold after it
// comes back in `o`. Then MXCSR/FCW go back to their defaults. One pointer
// in, one out: i386 has few registers left around `int $0x80`.
struct fp_in { unsigned char xmm0[16]; unsigned mxcsr; unsigned short fcw, pad; unsigned def_mxcsr; unsigned short def_fcw, pad2; };
struct fp_out { unsigned char xmm0[16]; unsigned mxcsr; unsigned short fcw, pad; double st0; };
_Static_assert(offsetof(struct fp_in, mxcsr) == 16 && offsetof(struct fp_in, fcw) == 20, "fp_in");
_Static_assert(offsetof(struct fp_in, def_mxcsr) == 24 && offsetof(struct fp_in, def_fcw) == 28, "fp_in");
_Static_assert(offsetof(struct fp_out, mxcsr) == 16 && offsetof(struct fp_out, fcw) == 20, "fp_out");
_Static_assert(offsetof(struct fp_out, st0) == 24, "fp_out");
#define FP_BEFORE "movdqu (%[in]), %%xmm0\n ldmxcsr 16(%[in])\n fldcw 20(%[in])\n fldpi\n"
#define FP_AFTER "movdqu %%xmm0, (%[o])\n stmxcsr 16(%[o])\n fnstcw 20(%[o])\n fstpl 24(%[o])\n" \
                 "ldmxcsr 24(%[in])\n fldcw 28(%[in])\n"

static void fp_across_tgkill(int pid, int tid, int sig, const unsigned char *xmm, unsigned mxcsr,
                             unsigned short fcw, struct fp_out *o) {
  struct fp_in in = {.mxcsr = mxcsr, .fcw = fcw, .def_mxcsr = 0x1f80, .def_fcw = 0x37f};
  memcpy(in.xmm0, xmm, 16);
  long r;
#if defined(__x86_64__)
  __asm__ volatile(FP_BEFORE "syscall\n" FP_AFTER
                   : "=a"(r)
                   : "a"((long)SYS_tgkill), "D"((long)pid), "S"((long)tid), "d"((long)sig), [in] "r"(&in),
                     [o] "r"(o)
                   : "rcx", "r11", "xmm0", "memory", "st");
#else
  __asm__ volatile(FP_BEFORE "int $0x80\n" FP_AFTER
                   : "=a"(r)
                   : "a"((long)SYS_tgkill), "b"((long)pid), "c"((long)tid), "d"((long)sig), [in] "S"(&in),
                     [o] "D"(o)
                   : "xmm0", "memory", "st");
#endif
  (void)r;
}

static volatile sig_atomic_t h_clean, h_saw;
static void on_usr1(int s, siginfo_t *i, void *v) {
  (void)s; (void)i;
  ucontext_t *uc = v;
  unsigned m;
  __asm__ volatile("stmxcsr %0" : "=m"(m));
  unsigned short cw;
  __asm__ volatile("fnstcw %0" : "=m"(cw));
  h_clean = m == 0x1f80 && cw == 0x37f;
#if defined(__x86_64__)
  struct _libc_fpstate *f = uc->uc_mcontext.fpregs;
  h_saw = f && f->mxcsr == 0x7f80 && f->cwd == 0x27f && !memcmp(&f->_xmm[0], PATTERN, 16);
#else
  // _fpstate_32: the FSAVE view, then FXSAVE at +112 (magic 0 at +110).
  const unsigned char *f = (const unsigned char *)uc->uc_mcontext.fpregs;
  unsigned short magic, fcw;
  unsigned fxmxcsr;
  if (f) {
    memcpy(&magic, f + 110, 2);
    memcpy(&fcw, f, 2);
    memcpy(&fxmxcsr, f + 112 + 24, 4);
  }
  h_saw = f && magic == 0 && fcw == 0x27f && fxmxcsr == 0x7f80 && !memcmp(f + 112 + 160, PATTERN, 16);
#endif
  // Clobber what the interrupted code had.
  unsigned zero[4] = {0}, m2 = 0x1f80 | 0x6000;
  unsigned short cw2 = 0x7f;
  __asm__ volatile("movdqu (%0), %%xmm0\n ldmxcsr %1\n fldcw %2\n fldz\n fstp %%st(0)" ::"r"(zero), "m"(m2),
                   "m"(cw2) : "xmm0", "memory");
}

static void test_signal_fp(void) {
  struct sigaction sa = {0};
  sa.sa_sigaction = on_usr1;
  sa.sa_flags = SA_SIGINFO;
  CHECK(sigaction(SIGUSR1, &sa, NULL) == 0);
  struct fp_out o;
  fp_across_tgkill(getpid(), gettid(), SIGUSR1, PATTERN, 0x7f80, 0x27f, &o);
  CHECK(h_clean && h_saw);
  CHECK(!memcmp(o.xmm0, PATTERN, 16) && o.mxcsr == 0x7f80 && o.fcw == 0x27f && o.st0 == M_PI);
  signal(SIGUSR1, SIG_DFL);
}

static void test_ptrace_fp(void) {
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    struct fp_out o;
    fp_across_tgkill(getpid(), gettid(), SIGSTOP, PATTERN, 0x7f80, 0x27f, &o);
    // The tracer replaced XMM0 and MXCSR while we were stopped.
    _exit(!memcmp(o.xmm0, PATTERN2, 16) && o.mxcsr == 0x3f80 ? 0 : 1);
  }
  int ws;
  CHECK(waitpid(c, &ws, 0) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGSTOP);
#if defined(__x86_64__)
  struct user_fpregs_struct fp;
  CHECK(ptrace(PTRACE_GETFPREGS, c, 0, &fp) == 0);
  CHECK(fp.mxcsr == 0x7f80 && fp.cwd == 0x27f && !memcmp(fp.xmm_space, PATTERN, 16));
  memcpy(fp.xmm_space, PATTERN2, 16);
  fp.mxcsr = 0x3f80;
  CHECK(ptrace(PTRACE_SETFPREGS, c, 0, &fp) == 0);
#else
  struct user_fpregs_struct fs;
  CHECK(ptrace(PTRACE_GETFPREGS, c, 0, &fs) == 0);
  CHECK((fs.cwd & 0xffff) == 0x27f);
  struct user_fpxregs_struct fx;
  CHECK(ptrace(PTRACE_GETFPXREGS, c, 0, &fx) == 0);
  CHECK(fx.mxcsr == 0x7f80 && !memcmp(fx.xmm_space, PATTERN, 16));
  memcpy(fx.xmm_space, PATTERN2, 16);
  fx.mxcsr = 0x3f80;
  CHECK(ptrace(PTRACE_SETFPXREGS, c, 0, &fx) == 0);
#endif
  // NT_PRFPREG has the tracee's layout: 512 (x86-64) or 108 (i386) bytes.
  unsigned char raw[512];
  struct iovec iov = {.iov_base = raw, .iov_len = sizeof raw};
  CHECK(ptrace(PTRACE_GETREGSET, c, 2 /* NT_PRFPREG */, &iov) == 0);
#if defined(__x86_64__)
  CHECK(iov.iov_len == 512);
#else
  CHECK(iov.iov_len == 108);
#endif
  CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
}

// struct ptrace_syscall_info, spelled out (header versions differ).
struct sc_info {
  uint8_t op, pad[3];
  uint32_t arch;
  uint64_t ip, sp;
  union {
    struct { uint64_t nr, args[6]; } entry;
    struct { int64_t rval; uint8_t is_error; } exit;
  };
};

static void test_syscall_info(void) {
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    raise(SIGSTOP);
    syscall(SYS_getppid);
    _exit(0);
  }
  int ws;
  CHECK(waitpid(c, &ws, 0) == c && WIFSTOPPED(ws));
  CHECK(ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACESYSGOOD) == 0);
  struct sc_info si;
  // At a signal stop: op NONE, the size of the common part.
  CHECK(ptrace(0x420e, c, sizeof si, &si) == 24 && si.op == 0 && si.arch == ARCH);
  int entry_ok = 0, exit_ok = 0, in_call = 0;
  for (int n = 0; n < 200; n++) {
    CHECK(ptrace(PTRACE_SYSCALL, c, 0, 0) == 0);
    if (waitpid(c, &ws, 0) != c || !WIFSTOPPED(ws)) break;
    in_call = !in_call;
    memset(&si, 0, sizeof si);
    long size = ptrace(0x420e, c, sizeof si, &si);
    if (in_call) {
      if (si.op == 1 && size == 80 && si.entry.nr == SYS_getppid && si.arch == ARCH && si.ip && si.sp) entry_ok = 1;
    } else if (si.op == 2 && size == 33 && entry_ok && !exit_ok) {
      exit_ok = si.exit.rval == getpid() && si.exit.is_error == 0;
    }
  }
  CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
  CHECK(entry_ok && exit_ok);
}

static void on_usr2(int s) { (void)s; }
static void test_clear_sighand(void) {
  signal(SIGUSR1, on_usr2);
  signal(SIGUSR2, SIG_IGN);
  struct { uint64_t flags, pidfd, child_tid, parent_tid, exit_signal, stack, stack_size, tls; } ca = {0};
  ca.flags = 0x100000000ULL; // CLONE_CLEAR_SIGHAND
  ca.exit_signal = SIGCHLD;
  long c = syscall(435, &ca, sizeof ca);
  if (c == 0) {
    struct sigaction a1, a2;
    sigaction(SIGUSR1, NULL, &a1);
    sigaction(SIGUSR2, NULL, &a2);
    _exit(a1.sa_handler == SIG_DFL && a2.sa_handler == SIG_IGN ? 0 : 1);
  }
  CHECK(c > 0);
  int ws;
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
  // The parent keeps its handler; CLONE_SIGHAND can't come with it.
  struct sigaction a;
  CHECK(sigaction(SIGUSR1, NULL, &a) == 0 && a.sa_handler == on_usr2);
  ca.flags = 0x100000000ULL | 0x800 | 0x100; // | CLONE_SIGHAND | CLONE_VM
  CHECK(syscall(435, &ca, sizeof ca) == -1 && errno == EINVAL);
  signal(SIGUSR1, SIG_DFL);
  signal(SIGUSR2, SIG_DFL);
}

// Syscall User Dispatch on this bitness's syscall instruction.
static volatile char selector;
static volatile sig_atomic_t sud_ok, sud_hits;
static void on_sys(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  selector = 0;
  sud_hits++;
  sud_ok = s == SIGSYS && i->si_code == 2 && i->si_syscall == SYS_getppid && i->si_arch == ARCH &&
           uc->uc_mcontext.gregs[REG_RES] == SYS_getppid;
  uc->uc_mcontext.gregs[REG_RES] = 4242;
  selector = 1;
}

static long raw_getppid(void) {
  long r;
#if defined(__x86_64__)
  __asm__ volatile("syscall" : "=a"(r) : "a"((long)SYS_getppid) : "rcx", "r11", "memory");
#else
  __asm__ volatile("int $0x80" : "=a"(r) : "a"((long)SYS_getppid) : "memory");
#endif
  return r;
}

static void test_sud(void) {
  struct sigaction sa = {0};
  sa.sa_sigaction = on_sys;
  sa.sa_flags = SA_SIGINFO;
  CHECK(sigaction(SIGSYS, &sa, NULL) == 0);
  pid_t pp = getppid();
  selector = 0;
  CHECK(prctl(59 /* PR_SET_SYSCALL_USER_DISPATCH */, 1, 0, 0, &selector) == 0);
  CHECK(raw_getppid() == pp);
  selector = 1;
  CHECK(raw_getppid() == 4242 && sud_hits == 1 && sud_ok);
  selector = 0;
  CHECK(prctl(59, 0, 0, 0, 0) == 0);
}

// Instruction straddling from an RX page into a PROT_NONE page must deliver
// a recoverable execute SIGSEGV with si_addr/cr2 at next_page and RIP/EIP at
// the straddling instruction start (never fatal SIGILL).
static volatile uintptr_t straddle_expect_pc;
static volatile uintptr_t straddle_expect_page;
static volatile sig_atomic_t straddle_hits, straddle_ok;

static void on_straddle_segv(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  straddle_hits++;
#if defined(__x86_64__)
  uintptr_t rip = (uintptr_t)uc->uc_mcontext.gregs[REG_RIP];
  unsigned long err = (unsigned long)uc->uc_mcontext.gregs[REG_ERR];
#else
  uintptr_t rip = (uintptr_t)uc->uc_mcontext.gregs[REG_EIP];
  unsigned long err = (unsigned long)uc->uc_mcontext.gregs[REG_ERR];
#endif
  // Execute fault on a present NX page: SEGV_ACCERR + P|U|I/D (0x15).
  straddle_ok = s == SIGSEGV && i->si_code == SEGV_ACCERR &&
                (uintptr_t)i->si_addr == straddle_expect_page &&
                rip == straddle_expect_pc && (err & 0x15) == 0x15;
  // Unlock the second page so returning from the handler resumes at `rip`.
  mprotect((void *)straddle_expect_page, 4096, PROT_READ | PROT_EXEC);
}

static void test_straddling_fetch_fault(void) {
  unsigned char *mem =
      mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(mem != MAP_FAILED);
  if (mem == MAP_FAILED) return;

  struct sigaction sa = {0}, old = {0};
  sa.sa_sigaction = on_straddle_segv;
  sa.sa_flags = SA_SIGINFO;
  CHECK(sigaction(SIGSEGV, &sa, &old) == 0);

  // Place a multi-byte instruction at page0 + 4094 so it straddles into page1:
  // x86-64: `c5 f8 57 c0` (2-byte VEX `vxorps xmm0, xmm0, xmm0`) + `mov eax, 42; ret`
  // i386:   `66 0f ef c0` (SSE2 `pxor xmm0, xmm0`) + `mov eax, 42; ret`
  unsigned char *entry = mem + 4094;
#if defined(__x86_64__)
  static const unsigned char stub[] = {
      0xc5, 0xf8, 0x57, 0xc0,       // vxorps xmm0, xmm0, xmm0 (2B on page0, 2B on page1)
      0xb8, 0x2a, 0x00, 0x00, 0x00, // mov eax, 42
      0xc3,                         // ret
  };
#else
  static const unsigned char stub[] = {
      0x66, 0x0f, 0xef, 0xc0,       // pxor xmm0, xmm0 (2B on page0, 2B on page1)
      0xb8, 0x2a, 0x00, 0x00, 0x00, // mov eax, 42
      0xc3,                         // ret
  };
#endif
  memcpy(entry, stub, sizeof stub);
  CHECK(mprotect(mem, 4096, PROT_READ | PROT_EXEC) == 0);
  CHECK(mprotect(mem + 4096, 4096, PROT_NONE) == 0);

  straddle_expect_pc = (uintptr_t)entry;
  straddle_expect_page = (uintptr_t)(mem + 4096);
  straddle_hits = 0;
  straddle_ok = 0;

  int (*fn)(void) = (int (*)(void))entry;
  int res = fn();
  CHECK(res == 42);
  CHECK(straddle_hits == 1);
  CHECK(straddle_ok == 1);

  sigaction(SIGSEGV, &old, NULL);
  munmap(mem, 8192);
}

int main(void) {
  test_signal_fp();
  test_ptrace_fp();
  test_syscall_info();
  test_clear_sighand();
  test_sud();
  test_straddling_fetch_fault();
  printf(fails ? "t13_eac_flow FAIL (%d)\n" : "t13_eac_flow PASS\n", fails);
  return fails != 0;
}
