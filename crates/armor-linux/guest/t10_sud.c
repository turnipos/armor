// Phase 5d x86-64 guest: Syscall User Dispatch (selector block/allow,
// SIGSYS siginfo, RAX from the handler, exempt range), clone3 as a fork,
// and the guest /proc/self/smaps, smaps_rollup and status.
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#ifndef PR_SET_SYSCALL_USER_DISPATCH
#define PR_SET_SYSCALL_USER_DISPATCH 59
#endif
#define DISPATCH_ON 1
#define DISPATCH_OFF 0
#define FILTER_ALLOW 0
#define FILTER_BLOCK 1
#define SYS_USER_DISPATCH_CODE 2
#define AUDIT_X86_64 0xc000003eu

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static volatile char selector = FILTER_ALLOW;
static volatile sig_atomic_t sys_hits, sys_ok;

// A raw syscall with a known return address for the exempt-range test.
long raw_getppid(void);
extern char raw_after[], raw_end[];
__asm__(".text\n.globl raw_getppid\nraw_getppid:\n mov $110, %eax\n syscall\n"
        ".globl raw_after\nraw_after:\n ret\n.globl raw_end\nraw_end:\n");

static void on_sys(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  selector = FILTER_ALLOW;
  sys_hits++;
  if (s == SIGSYS && i->si_code == SYS_USER_DISPATCH_CODE && i->si_syscall == SYS_getppid &&
      i->si_arch == AUDIT_X86_64 && uc->uc_mcontext.gregs[REG_RAX] == SYS_getppid &&
      (char *)i->si_call_addr == (char *)uc->uc_mcontext.gregs[REG_RIP])
    sys_ok = 1;
  uc->uc_mcontext.gregs[REG_RAX] = 4242;
  selector = FILTER_BLOCK;
}

static int has(const char *path, const char *needle) {
  FILE *f = fopen(path, "r");
  if (!f) return 0;
  static char buf[1 << 20];
  size_t n = fread(buf, 1, sizeof buf - 1, f);
  fclose(f);
  buf[n] = 0;
  return strstr(buf, needle) != NULL;
}

int main(void) {
  // SUD.
  struct sigaction sa = {0};
  sa.sa_sigaction = on_sys;
  sa.sa_flags = SA_SIGINFO;
  CHECK(sigaction(SIGSYS, &sa, NULL) == 0);
  pid_t pp = getppid();
  CHECK(prctl(PR_SET_SYSCALL_USER_DISPATCH, DISPATCH_ON, 0, 0, &selector) == 0);
  CHECK(raw_getppid() == pp); // selector ALLOW
  selector = FILTER_BLOCK;
  CHECK(raw_getppid() == 4242);
  CHECK(sys_hits == 1 && sys_ok);
  CHECK(raw_getppid() == 4242 && sys_hits == 2);
  selector = FILTER_ALLOW;
  CHECK(prctl(PR_SET_SYSCALL_USER_DISPATCH, DISPATCH_OFF, 0, 0, 0) == 0);
  // Exempt range: a syscall returning inside [raw_after, raw_end) always runs.
  selector = FILTER_BLOCK;
  CHECK(prctl(PR_SET_SYSCALL_USER_DISPATCH, DISPATCH_ON, (unsigned long)raw_after,
              (unsigned long)(raw_end - raw_after), &selector) == 0);
  CHECK(raw_getppid() == pp && sys_hits == 2);
  selector = FILTER_ALLOW;
  CHECK(prctl(PR_SET_SYSCALL_USER_DISPATCH, DISPATCH_OFF, 0, 0, 0) == 0);
  CHECK(prctl(PR_SET_SYSCALL_USER_DISPATCH, DISPATCH_OFF, 1, 0, 0) == -1 && errno == EINVAL);

  // clone3 as a fork (glibc's pthread_create covers the thread form).
  struct { uint64_t flags, pidfd, child_tid, parent_tid, exit_signal, stack, stack_size, tls; } ca = {0};
  ca.exit_signal = SIGCHLD;
  long c = syscall(435, &ca, sizeof ca);
  if (c == 0) _exit(9);
  CHECK(c > 0);
  int ws = 0;
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 9);
  CHECK(syscall(435, &ca, 8) == -1 && errno == EINVAL);

  // Guest procfs: smaps lists the guest's own mappings with counters.
  CHECK(has("/proc/self/smaps", "[stack]"));
  CHECK(has("/proc/self/smaps", "Rss:"));
  CHECK(has("/proc/self/smaps", "VmFlags:"));
  CHECK(!has("/proc/self/smaps", "armor-linux"));
  CHECK(has("/proc/self/smaps_rollup", "[rollup]"));
  CHECK(has("/proc/self/status", "TracerPid:\t0\n"));
  CHECK(has("/proc/self/status", "VmSize:"));

  printf(fails ? "t10_sud FAIL (%d)\n" : "t10_sud PASS\n", fails);
  return fails != 0;
}
