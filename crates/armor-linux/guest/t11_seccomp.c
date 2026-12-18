// Phase 5d-2 seccomp guest (x86-64 and i386 builds): strict mode, BPF
// filters with RET_ERRNO, RET_TRAP (SIGSYS siginfo, result from the
// handler), RET_KILL_PROCESS, TSYNC into a running thread, inheritance by
// threads, fork and execve, PR_GET_SECCOMP, /proc/self/status and
// SECCOMP_GET_ACTION_AVAIL.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#if defined(__x86_64__)
#define ARCH AUDIT_ARCH_X86_64
#define REG_RES REG_RAX
#else
#define ARCH AUDIT_ARCH_I386
#define REG_RES REG_EAX
#endif

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static volatile sig_atomic_t trap_ok, trap_hits;
static void on_sys(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  trap_hits++;
  if (s == SIGSYS && i->si_code == 1 /* SYS_SECCOMP */ && i->si_errno == 7 && i->si_syscall == SYS_getpgrp &&
      i->si_arch == ARCH && uc->uc_mcontext.gregs[REG_RES] == SYS_getpgrp)
    trap_ok = 1;
  uc->uc_mcontext.gregs[REG_RES] = 4242;
}

static int install(struct sock_filter *f, unsigned short n, unsigned flags) {
  struct sock_fprog p = {.len = n, .filter = f};
  return syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, flags, &p);
}

// arch check, then getppid → ERRNO 42, getpgrp → TRAP 7, else ALLOW.
static struct sock_filter base[] = {
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, ARCH, 1, 0),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getppid, 0, 1),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | 42),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getpgrp, 0, 1),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP | 7),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
};

// getpriority → ERRNO 77 (installed with TSYNC).
static struct sock_filter prio[] = {
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getpriority, 0, 1),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | 77),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
};

// getuid (and getuid32 on i386) → KILL_PROCESS.
static struct sock_filter killer[] = {
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getuid, 1, 0),
#ifdef SYS_getuid32
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getuid32, 0, 1),
#else
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getuid, 0, 1),
#endif
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
};

static int pipefd[2];
static void *tsync_thread(void *a) {
  (void)a;
  char c;
  if (read(pipefd[0], &c, 1) != 1) return (void *)0;
  errno = 0;
  long r = syscall(SYS_getpriority, PRIO_PROCESS, 0);
  return (void *)(intptr_t)(r == -1 && errno == 77);
}

static void *inherit_thread(void *a) {
  (void)a;
  long r = syscall(SYS_getppid);
  return (void *)(intptr_t)(r == -1 && errno == 42);
}

static int has_status(const char *needle) {
  FILE *f = fopen("/proc/self/status", "r");
  char line[256];
  int ok = 0;
  while (f && fgets(line, sizeof line, f)) ok |= !strcmp(line, needle);
  if (f) fclose(f);
  return ok;
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "exec-check")) {
    // After execve the filters are still there.
    errno = 0;
    long r = syscall(SYS_getppid);
    return (r == -1 && errno == 42 && prctl(PR_GET_SECCOMP) == 2) ? 0 : 1;
  }

  CHECK(prctl(PR_GET_SECCOMP) == 0);
  // Strict mode, in children: exit is allowed, anything else is SIGKILL.
  int ws = 0;
  pid_t c = fork();
  if (c == 0) {
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT) != 0) syscall(SYS_exit, 90);
    syscall(SYS_write, 1, "", 0);
    syscall(SYS_exit, 3);
  }
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 3);
  c = fork();
  if (c == 0) {
    if (syscall(SYS_seccomp, SECCOMP_SET_MODE_STRICT, 0, NULL) != 0) syscall(SYS_exit, 90);
    syscall(SYS_getpid);
    syscall(SYS_exit, 4);
  }
  CHECK(waitpid(c, &ws, 0) == c && WIFSIGNALED(ws) && WTERMSIG(ws) == SIGKILL);

  // Filters need no_new_privs (or CAP_SYS_ADMIN).
  CHECK(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0);
  unsigned act = SECCOMP_RET_LOG;
  CHECK(syscall(SYS_seccomp, SECCOMP_GET_ACTION_AVAIL, 0, &act) == 0);
  struct sock_filter bad[] = {BPF_STMT(BPF_LD | BPF_W | BPF_ABS, 2), BPF_STMT(BPF_RET | BPF_K, 0)};
  CHECK(install(bad, 2, 0) == -1 && errno == EINVAL);

  struct sigaction sa = {0};
  sa.sa_sigaction = on_sys;
  sa.sa_flags = SA_SIGINFO;
  CHECK(sigaction(SIGSYS, &sa, NULL) == 0);

  CHECK(pipe(pipefd) == 0);
  pthread_t early;
  CHECK(pthread_create(&early, NULL, tsync_thread, NULL) == 0);

  pid_t pp = getppid();
  CHECK(install(base, sizeof base / sizeof base[0], 0) == 0);
  CHECK(prctl(PR_GET_SECCOMP) == 2);
  errno = 0;
  CHECK(syscall(SYS_getppid) == -1 && errno == 42);
  CHECK(syscall(SYS_getpgrp) == 4242 && trap_hits == 1 && trap_ok);
  CHECK(getpid() > 0 && pp > 0);
  CHECK(has_status("Seccomp:\t2\n") && has_status("Seccomp_filters:\t1\n"));

  // TSYNC: the thread started before any filter gets the new list.
  CHECK(install(prio, sizeof prio / sizeof prio[0], SECCOMP_FILTER_FLAG_TSYNC) == 0);
  CHECK(write(pipefd[1], "g", 1) == 1);
  void *ok = 0;
  pthread_join(early, &ok);
  CHECK(ok == (void *)1);
  // The caller has it too.
  errno = 0;
  CHECK(syscall(SYS_getpriority, PRIO_PROCESS, 0) == -1 && errno == 77);

  // New threads and forks inherit.
  pthread_t t;
  CHECK(pthread_create(&t, NULL, inherit_thread, NULL) == 0);
  pthread_join(t, &ok);
  CHECK(ok == (void *)1);
  c = fork();
  if (c == 0) {
    errno = 0;
    long r = syscall(SYS_getppid);
    _exit(r == -1 && errno == 42 ? 5 : 6);
  }
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 5);

  // RET_KILL_PROCESS: the child dies of SIGSYS.
  c = fork();
  if (c == 0) {
    install(killer, sizeof killer / sizeof killer[0], 0);
    syscall(SYS_getuid);
    _exit(8);
  }
  CHECK(waitpid(c, &ws, 0) == c && WIFSIGNALED(ws) && WTERMSIG(ws) == SIGSYS);

  // execve keeps the filters.
  c = fork();
  if (c == 0) {
    execl(argv[0], argv[0], "exec-check", (char *)NULL);
    _exit(99);
  }
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 0);

  printf(fails ? "t11_seccomp FAIL (%d)\n" : "t11_seccomp PASS\n", fails);
  return fails != 0;
}
