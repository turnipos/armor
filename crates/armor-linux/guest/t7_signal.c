// Phase 5c signal delivery: SIGUSR1 + siginfo, SIGSEGV/SIGFPE/SIGILL/SIGTRAP
// recovery by editing the ucontext (RIP, RAX), sigaltstack, SA_RESETHAND,
// SA_RESTART vs EINTR, and XMM/MXCSR/x87 state preserved across rt_sigreturn.
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

// Faulting instructions with known resume points.
long fault_load(long *p);
int fault_div(int a, int b);
void fault_ud2(void);
extern char load_insn[], load_resume[], div_insn[], div_resume[], ud2_insn[], ud2_resume[];
__asm__(".text\n"
        ".globl fault_load\nfault_load:\n mov $0x42, %eax\n"
        ".globl load_insn\nload_insn:\n mov (%rdi), %rax\n"
        ".globl load_resume\nload_resume:\n ret\n"
        ".globl fault_div\nfault_div:\n mov %edi, %eax\n cltd\n mov %esi, %ecx\n"
        ".globl div_insn\ndiv_insn:\n idivl %ecx\n"
        ".globl div_resume\ndiv_resume:\n ret\n"
        ".globl fault_ud2\nfault_ud2:\n"
        ".globl ud2_insn\nud2_insn:\n ud2\n"
        ".globl ud2_resume\nud2_resume:\n ret\n");

static volatile sig_atomic_t usr1, usr1_code, segv_ok, fpe_ok, ill_ok, trap_hits, alrm, alt_ok, reset_hits;
static char *alt_base;

static void on_usr1(int s, siginfo_t *i, void *u) { (void)u; usr1 = s; usr1_code = i->si_code; }

static void on_segv(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  if (s == SIGSEGV && i->si_addr == (void *)0x10 && uc->uc_mcontext.gregs[REG_RIP] == (greg_t)load_insn) segv_ok = 1;
  uc->uc_mcontext.gregs[REG_RIP] = (greg_t)load_resume;
  uc->uc_mcontext.gregs[REG_RAX] = 0x99;
}

static void on_fpe(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  if (s == SIGFPE && i->si_code == FPE_INTDIV && uc->uc_mcontext.gregs[REG_RIP] == (greg_t)div_insn) fpe_ok = 1;
  uc->uc_mcontext.gregs[REG_RIP] = (greg_t)div_resume;
  uc->uc_mcontext.gregs[REG_RAX] = -7;
}

static void on_ill(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  if (s == SIGILL && uc->uc_mcontext.gregs[REG_RIP] == (greg_t)ud2_insn) ill_ok = 1;
  uc->uc_mcontext.gregs[REG_RIP] = (greg_t)ud2_resume;
  (void)i;
}

static void on_trap(int s) { (void)s; trap_hits++; }
static void on_alrm(int s) { (void)s; alrm++; }

static void on_alt(int s) {
  char here;
  (void)s;
  alt_ok = &here > alt_base && &here < alt_base + SIGSTKSZ * 4;
}

static void on_reset(int s) { (void)s; reset_hits++; }

// Clobber vector/FP state inside the handler; rt_sigreturn must undo it.
static void on_clobber(int s) {
  (void)s;
  unsigned m = 0x7f80; // round-to-zero... different from the main code's
  __asm__ volatile("pcmpeqd %%xmm7, %%xmm7\n\tpxor %%xmm0, %%xmm0\n\tldmxcsr %0\n\tfninit" ::"m"(m) : "xmm0", "xmm7");
}

static void install(int s, void *fn, int flags) {
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = fn;
  sa.sa_flags = flags;
  sigemptyset(&sa.sa_mask);
  CHECK(sigaction(s, &sa, NULL) == 0);
}

int main(void) {
  // 1. SIGUSR1 via raise (tgkill): SA_SIGINFO, si_code SI_TKILL.
  install(SIGUSR1, on_usr1, SA_SIGINFO);
  raise(SIGUSR1);
  CHECK(usr1 == SIGUSR1 && usr1_code == SI_TKILL);

  // 2. Faults recovered by editing the ucontext.
  install(SIGSEGV, on_segv, SA_SIGINFO);
  CHECK(fault_load((long *)0x10) == 0x99 && segv_ok);
  install(SIGFPE, on_fpe, SA_SIGINFO);
  CHECK(fault_div(5, 0) == -7 && fpe_ok);
  install(SIGILL, on_ill, SA_SIGINFO);
  fault_ud2();
  CHECK(ill_ok);
  install(SIGTRAP, on_trap, 0);
  __asm__ volatile("int3");
  CHECK(trap_hits == 1);

  // 3. sigaltstack + SA_ONSTACK.
  stack_t ss = {.ss_sp = alt_base = malloc(SIGSTKSZ * 4), .ss_size = SIGSTKSZ * 4, .ss_flags = 0};
  CHECK(sigaltstack(&ss, NULL) == 0);
  install(SIGUSR2, on_alt, SA_ONSTACK);
  raise(SIGUSR2);
  CHECK(alt_ok);
  stack_t cur;
  CHECK(sigaltstack(NULL, &cur) == 0 && cur.ss_sp == alt_base && !(cur.ss_flags & SS_ONSTACK));

  // 4. SA_RESETHAND: the second delivery takes the default (ignored for SIGWINCH).
  install(SIGWINCH, on_reset, SA_RESETHAND);
  raise(SIGWINCH);
  struct sigaction q;
  CHECK(sigaction(SIGWINCH, NULL, &q) == 0 && q.sa_handler == SIG_DFL);
  raise(SIGWINCH);
  CHECK(reset_hits == 1);

  // 5. SA_RESTART vs EINTR on a blocking pipe read interrupted by SIGALRM.
  for (int restart = 0; restart < 2; restart++) {
    int p[2];
    CHECK(pipe(p) == 0);
    pid_t c = fork();
    if (c == 0) { usleep(300 * 1000); write(p[1], "x", 1); _exit(0); }
    install(SIGALRM, on_alrm, restart ? SA_RESTART : 0);
    struct itimerval it = {.it_value = {.tv_usec = 50 * 1000}};
    alrm = 0;
    setitimer(ITIMER_REAL, &it, NULL);
    char b;
    ssize_t n = read(p[0], &b, 1);
    int e = errno;
    CHECK(alrm == 1);
    if (restart) CHECK(n == 1 && b == 'x');
    else CHECK(n == -1 && e == EINTR);
    waitpid(c, NULL, 0);
    close(p[0]);
    close(p[1]);
  }

  // 6. XMM7 / MXCSR / x87 control word survive a handler that clobbers them.
  install(SIGUSR2, on_clobber, 0);
  uint64_t in[2] = {0x0123456789abcdefull, 0xfedcba9876543210ull}, out[2];
  unsigned mx_in = 0x1f80 | (1u << 13), mx_out; // round down
  unsigned short cw_in = 0x027f, cw_out;         // 53-bit precision
  long tid = syscall(SYS_gettid);
  __asm__ volatile(
      "movdqu (%[in]), %%xmm7\n\t"
      "ldmxcsr %[mxi]\n\t"
      "fldcw %[cwi]\n\t"
      "mov $234, %%eax\n\t" // tgkill(pid, tid, SIGUSR2)
      "mov %[pid], %%edi\n\t"
      "mov %[tid], %%esi\n\t"
      "mov %[sig], %%edx\n\t"
      "syscall\n\t"
      "movdqu %%xmm7, (%[out])\n\t"
      "stmxcsr %[mxo]\n\t"
      "fnstcw %[cwo]\n\t"
      : [mxo] "=m"(mx_out), [cwo] "=m"(cw_out)
      : [in] "r"(in), [out] "r"(out), [mxi] "m"(mx_in), [cwi] "m"(cw_in), [pid] "r"((int)getpid()),
        [tid] "r"((int)tid), [sig] "r"(SIGUSR2)
      : "rax", "rcx", "r11", "rdi", "rsi", "rdx", "xmm7", "memory");
  CHECK(out[0] == in[0] && out[1] == in[1]);
  CHECK(mx_out == mx_in);
  CHECK(cw_out == cw_in);
  unsigned mx_def = 0x1f80;
  __asm__ volatile("ldmxcsr %0" ::"m"(mx_def));

  printf("signals: usr1 segv fpe ill trap altstack resethand restart xmm %s\n", fails ? "FAILED" : "PASS");
  return fails;
}
