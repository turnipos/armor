// Phase 5d-2 ptrace guest (x86-64 and i386 builds): PTRACE_TRACEME and a
// signal stop, GETREGS / GETREGSET(NT_PRSTATUS) / PEEKUSER, PEEKDATA /
// POKEDATA, wait filtering of Armor's own stops (unaligned atomics, SMC),
// PTRACE_SYSCALL stops with TRACESYSGOOD and a changed result, and
// the exec stop (PTRACE_EVENT_EXEC) at the new image's entry, resumed with
// SIGTRAP like EAC's bootstrapper; the same for the child of a non-dumpable
// tracer (EAC's launcher), which Linux still lets its tracer trace; the
// tracee's /proc/<pid>/exe, an int3 stop the tracer suppresses and code it
// pokes (EAC's breakpoint at the program entry). T12_OTHER=<binary> makes the exec'd
// tracee another program (a 64-bit one under an i386 tracer: NT_PRSTATUS
// then has the tracee's 216-byte layout).
#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <signal.h>
#include <stddef.h>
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
#include <unistd.h>

#if defined(__x86_64__)
#define IP(r) (r).rip
#define SP(r) (r).rsp
#define ORIG(r) (r).orig_rax
#define RES(r) (r).rax
#define CS(r) (r).cs
#define WANT_CS 0x33
#define NR_EXECVE 59
#else
#define IP(r) (r).eip
#define SP(r) (r).esp
#define ORIG(r) (r).orig_eax
#define RES(r) (r).eax
#define CS(r) (r).xcs
#define WANT_CS 0x23
#define NR_EXECVE 11
#endif

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static volatile long shared_var = 11;
static char abuf[64] __attribute__((aligned(64)));

// Work that makes Armor take host signals in the tracee: atomics that
// straddle 16 bytes (LSE2 alignment faults) and code that rewrites itself
// (SMC write faults).
static int armor_noise(void) {
  int *p = (int *)(abuf + 14);
  for (int i = 0; i < 100; i++) __atomic_fetch_add(p, 1, __ATOMIC_SEQ_CST);
  unsigned char *code = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (code == MAP_FAILED) return -1;
  int sum = 0;
  for (int k = 1; k <= 3; k++) {
    // mov eax, k; ret
    code[0] = 0xb8; memcpy(code + 1, &k, 4); code[5] = 0xc3;
    __builtin___clear_cache((char *)code, (char *)code + 6);
    sum += ((int (*)(void))code)();
  }
  return *p == 100 && sum == 6 ? 0 : -1;
}

// Wait for the child's next stop or exit; Armor's own signals must never
// show up as stops.
static int wait_child(pid_t c, int *ws) {
  int r = waitpid(c, ws, __WALL);
  if (r == c && WIFSTOPPED(*ws)) {
    int s = WSTOPSIG(*ws);
    CHECK(s != SIGBUS && s != SIGSEGV && s != SIGILL && s != SIGFPE);
  }
  return r;
}

static void test_regs_and_memory(void) {
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    raise(SIGSTOP);
    if (armor_noise() != 0) _exit(90);
    _exit((int)shared_var);
  }
  int ws;
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGSTOP);
  // The child runs this program: its exe link is ours (the x86 one).
  char me[512] = {0}, it[512] = {0}, path[64];
  snprintf(path, sizeof path, "/proc/%d/exe", c);
  CHECK(readlink("/proc/self/exe", me, sizeof me - 1) > 0 && readlink(path, it, sizeof it - 1) > 0);
  CHECK(!strcmp(me, it));
  struct user_regs_struct r, r2;
  CHECK(ptrace(PTRACE_GETREGS, c, 0, &r) == 0);
  CHECK(ORIG(r) == SYS_tgkill && IP(r) != 0 && SP(r) != 0 && CS(r) == WANT_CS);
  struct iovec iov = {.iov_base = &r2, .iov_len = sizeof r2};
  CHECK(ptrace(PTRACE_GETREGSET, c, NT_PRSTATUS, &iov) == 0);
  CHECK(iov.iov_len == sizeof r2 && IP(r2) == IP(r) && SP(r2) == SP(r));
  errno = 0;
  long ip = ptrace(PTRACE_PEEKUSER, c, offsetof(struct user, regs) + offsetof(struct user_regs_struct,
#if defined(__x86_64__)
                                                                                 rip
#else
                                                                                 eip
#endif
                                                                                 ), 0);
  CHECK(errno == 0 && (unsigned long)ip == (unsigned long)IP(r));
  errno = 0;
  CHECK(ptrace(PTRACE_PEEKDATA, c, &shared_var, 0) == 11 && errno == 0);
  CHECK(ptrace(PTRACE_POKEDATA, c, &shared_var, 42) == 0);
  CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
  // Only the exit may come back: Armor's SIGBUS/SIGSEGV stops are hidden.
  CHECK(wait_child(c, &ws) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 42);
}

static void test_syscall_stops(void) {
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    raise(SIGSTOP);
    long r = syscall(SYS_getppid);
    _exit(r == 777 ? 0 : 1);
  }
  int ws;
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGSTOP);
  CHECK(ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACESYSGOOD) == 0);
  int in_call = 0, saw_entry = 0, saw_exit = 0;
  for (int n = 0; n < 200; n++) {
    CHECK(ptrace(PTRACE_SYSCALL, c, 0, 0) == 0);
    if (wait_child(c, &ws) != c || !WIFSTOPPED(ws)) break;
    CHECK(WSTOPSIG(ws) == (SIGTRAP | 0x80));
    struct user_regs_struct r;
    CHECK(ptrace(PTRACE_GETREGS, c, 0, &r) == 0);
    in_call = !in_call;
    if (ORIG(r) == SYS_getppid) {
      if (in_call) {
        saw_entry = RES(r) == -ENOSYS;
      } else {
        saw_exit = RES(r) == getpid();
        RES(r) = 777;
        CHECK(ptrace(PTRACE_SETREGS, c, 0, &r) == 0);
        CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
        CHECK(wait_child(c, &ws) == c);
        break;
      }
    }
  }
  CHECK(saw_entry && saw_exit);
  CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
}

// EAC's launcher: non-dumpable, forks, the child calls PTRACE_TRACEME and
// is traced with PTRACE_SYSCALL before it execs. Linux gives its tracer
// every syscall stop and register, and the child still reads 0.
static void test_nondumpable_tracer(void) {
  CHECK(prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0 && prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) == 0);
  errno = 0;
  CHECK(prctl(PR_SET_DUMPABLE, 2, 0, 0, 0) == -1 && errno == EINVAL);
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    raise(SIGSTOP);
    int bad = prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) != 0 || armor_noise() != 0;
    long r = syscall(SYS_getppid);
    _exit(bad ? 2 : r == 777 ? 0 : 1);
  }
  int ws;
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGSTOP);
  CHECK(ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACESYSGOOD) == 0);
  int in_call = 0, stops = 0, saw_exit = 0;
  for (int n = 0; n < 400; n++) {
    CHECK(ptrace(PTRACE_SYSCALL, c, 0, 0) == 0);
    if (wait_child(c, &ws) != c || !WIFSTOPPED(ws)) break;
    CHECK(WSTOPSIG(ws) == (SIGTRAP | 0x80));
    stops++;
    struct user_regs_struct r;
    CHECK(ptrace(PTRACE_GETREGS, c, 0, &r) == 0);
    in_call = !in_call;
    if (ORIG(r) == SYS_getppid && !in_call) {
      saw_exit = RES(r) == getpid();
      RES(r) = 777;
      CHECK(ptrace(PTRACE_SETREGS, c, 0, &r) == 0);
      CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
      CHECK(wait_child(c, &ws) == c);
      break;
    }
  }
  // prctl, mmap and getppid at least.
  CHECK(stops >= 6 && saw_exit);
  CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
  CHECK(prctl(PR_SET_DUMPABLE, 1, 0, 0, 0) == 0 && prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) == 1);
}

// The child hits int3 (no SIGTRAP handler: delivering it would kill it),
// then runs code the tracer patched while it was stopped.
static void test_int3_and_poke(void) {
  unsigned char *code = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(code != MAP_FAILED);
  // mov eax, 1; ret
  memcpy(code, "\xb8\x01\x00\x00\x00\xc3", 6);
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    int a = ((int (*)(void))code)();  // translated before the stop
    raise(SIGSTOP);
    __asm__ volatile("int3");
    int b = ((int (*)(void))code)();
    _exit(a == 1 && b == 7 ? 0 : 10 + b);
  }
  int ws;
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGSTOP);
  // mov eax, 7: the immediate's low byte, in the tracer's word size.
  errno = 0;
  long w = ptrace(PTRACE_PEEKTEXT, c, code, 0);
  CHECK(errno == 0);
  w = (w & ~0xff00L) | 0x0700L;
  CHECK(ptrace(PTRACE_POKETEXT, c, code, (void *)w) == 0);
  CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGTRAP);
  struct user_regs_struct r;
  CHECK(ptrace(PTRACE_GETREGS, c, 0, &r) == 0);
  siginfo_t si;
  CHECK(ptrace(PTRACE_GETSIGINFO, c, 0, &si) == 0 && si.si_signo == SIGTRAP && si.si_code == SI_KERNEL);
  // ip is past the int3; resuming with 0 drops the signal.
  CHECK((ptrace(PTRACE_PEEKTEXT, c, IP(r) - 1, 0) & 0xff) == 0xcc);
  CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
  CHECK(wait_child(c, &ws) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
  munmap(code, 4096);
}

static void test_exec_stop(char *self) {
  const char *other = getenv("T12_OTHER");
  pid_t c = fork();
  if (c == 0) {
    ptrace(PTRACE_TRACEME, 0, 0, 0);
    raise(SIGSTOP);
    const char *prog = other ? other : self;
    execl(prog, prog, "exec-child", (char *)NULL);
    _exit(99);
  }
  int ws;
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && WSTOPSIG(ws) == SIGSTOP);
  CHECK(ptrace(PTRACE_SETOPTIONS, c, 0, PTRACE_O_TRACEEXEC) == 0);
  CHECK(ptrace(PTRACE_CONT, c, 0, 0) == 0);
  CHECK(wait_child(c, &ws) == c && WIFSTOPPED(ws) && (ws >> 8) == (SIGTRAP | (PTRACE_EVENT_EXEC << 8)));
  unsigned long msg = 0;
  CHECK(ptrace(PTRACE_GETEVENTMSG, c, 0, &msg) == 0 && msg == (unsigned long)c);
  // NT_PRSTATUS follows the tracee: 216 bytes for a 64-bit one.
  unsigned char raw[256];
  struct iovec iov = {.iov_base = raw, .iov_len = sizeof raw};
  CHECK(ptrace(PTRACE_GETREGSET, c, NT_PRSTATUS, &iov) == 0);
  size_t want = other ? 216 : sizeof(struct user_regs_struct);
  CHECK(iov.iov_len == want);
  if (!other) {
    struct user_regs_struct r;
    CHECK(ptrace(PTRACE_GETREGS, c, 0, &r) == 0);
    // Linux at the exec stop: entry, stack, orig = execve, rax 0.
    CHECK(IP(r) != 0 && SP(r) != 0 && RES(r) == 0 && ORIG(r) == NR_EXECVE && CS(r) == WANT_CS);
  }
  // EAC resumes the exec stop with SIGTRAP: Linux drops it at event stops.
  CHECK(ptrace(PTRACE_CONT, c, 0, SIGTRAP) == 0);
  CHECK(wait_child(c, &ws) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 3);
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "exec-child")) return 3;
  test_regs_and_memory();
  test_syscall_stops();
  test_nondumpable_tracer();
  test_int3_and_poke();
  test_exec_stop(argv[0]);
  printf(fails ? "t12_ptrace FAIL (%d)\n" : "t12_ptrace PASS\n", fails);
  return fails != 0;
}
