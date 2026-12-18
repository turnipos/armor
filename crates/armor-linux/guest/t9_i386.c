// Phase 5d i386 guest (build with i686-linux-gnu-gcc, static and dynamic):
// raw int $0x80 and glibc's __kernel_vsyscall path, AT_SYSINFO, stat64 /
// _llseek on a 5 GiB sparse file, mmap below 4 GiB, self-modifying code, pthreads with %gs TLS,
// SA_SIGINFO + SIGSEGV recovery through the i386 ucontext, socketpair
// SCM_RIGHTS (12-byte cmsghdr), clock_gettime, fork/waitpid, execve and
// the guest /proc/self/status.
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

int fault_load(int *p);
extern char load_insn[], load_resume[];
__asm__(".text\n"
        ".globl fault_load\nfault_load:\n mov 4(%esp), %ecx\n mov $0x42, %eax\n"
        ".globl load_insn\nload_insn:\n mov (%ecx), %eax\n"
        ".globl load_resume\nload_resume:\n ret\n");

// Raw sysenter the way __kernel_vsyscall does it: Linux returns through the
// vDSO landing pad (pop ebp, edx, ecx; ret), never to the ud2.
long sysenter_getpid(void);
__asm__(".text\n.globl sysenter_getpid\nsysenter_getpid:\n"
        " push %ecx\n push %edx\n push %ebp\n mov %esp, %ebp\n mov $20, %eax\n sysenter\n ud2\n");

static long int80(long nr, long a, long b, long c) {
  long r;
  __asm__ volatile("int $0x80" : "=a"(r) : "a"(nr), "b"(a), "c"(b), "d"(c) : "memory");
  return r;
}

static volatile sig_atomic_t usr1, usr1_code, segv_ok;
static void on_usr1(int s, siginfo_t *i, void *u) { (void)u; usr1 = s; usr1_code = i->si_code; }
static void on_segv(int s, siginfo_t *i, void *v) {
  ucontext_t *uc = v;
  if (s == SIGSEGV && i->si_addr == (void *)0x10 && uc->uc_mcontext.gregs[REG_EIP] == (greg_t)load_insn) segv_ok = 1;
  uc->uc_mcontext.gregs[REG_EIP] = (greg_t)load_resume;
  uc->uc_mcontext.gregs[REG_EAX] = 0x99;
}

static __thread int tv = -1;
static int shared;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static void *worker(void *arg) {
  int id = (int)(intptr_t)arg;
  tv = id * 10;
  for (int i = 0; i < 10000; i++) {
    pthread_mutex_lock(&mu);
    shared++;
    pthread_mutex_unlock(&mu);
    if (i % 1000 == 0) sched_yield();
  }
  return (void *)(intptr_t)(tv == id * 10);
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "child")) return 5;
  CHECK(sizeof(void *) == 4);

  // Syscall gates.
  CHECK(int80(SYS_getpid, 0, 0, 0) == getpid());
  CHECK(sysenter_getpid() == getpid());
  {
    long (*vsys)(void) = (long (*)(void))getauxval(AT_SYSINFO);
    long r;
    __asm__ volatile("call *%1" : "=a"(r) : "r"(vsys), "a"(SYS_getppid) : "memory", "ecx", "edx");
    CHECK(r == getppid());
  }
  CHECK(getauxval(AT_SYSINFO) != 0);
  CHECK(getauxval(AT_SYSINFO_EHDR) != 0);
  CHECK(getauxval(AT_SYSINFO) - getauxval(AT_SYSINFO_EHDR) < 4096);

  // stat64 / _llseek / ftruncate64 on a sparse 5 GiB file.
  char path[] = "/tmp/t9.XXXXXX";
  int fd = mkstemp(path);
  CHECK(fd >= 0);
  CHECK(ftruncate(fd, 5LL << 30) == 0);
  unsigned char st[96];
  CHECK(int80(SYS_stat64, (long)path, (long)st, 0) == 0);
  long long sz;
  memcpy(&sz, st + 44, 8);
  CHECK(sz == 5LL << 30);
  CHECK(int80(SYS_fstat64, fd, (long)st, 0) == 0);
  memcpy(&sz, st + 44, 8);
  CHECK(sz == 5LL << 30);
  CHECK(lseek(fd, (5LL << 30) - 3, SEEK_SET) == (5LL << 30) - 3);
  CHECK(write(fd, "abc", 3) == 3);
  struct stat sb;
  CHECK(stat(path, &sb) == 0 && sb.st_size == (5LL << 30));
  char buf[4] = {0};
  CHECK(pread(fd, buf, 3, (5LL << 30) - 3) == 3 && !memcmp(buf, "abc", 3));
  unlink(path);
  close(fd);

  // mmap below 4 GiB (pointers are 32-bit: the call must not fail or truncate).
  for (int i = 0; i < 8; i++) {
    unsigned char *m = mmap(NULL, 16 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(m != MAP_FAILED);
    if (m == MAP_FAILED) break;
    m[0] = 1; m[(16 << 20) - 1] = 2;
    CHECK(m[0] + m[(16 << 20) - 1] == 3);
    munmap(m, 16 << 20);
  }

  // Self-modifying code: i386 mmap/mprotect must keep Armor's host map
  // current, or rewritten code pages are never write-protected.
  {
    unsigned char *code = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(code != MAP_FAILED);
    int sum = 0;
    for (int k = 1; code != MAP_FAILED && k <= 3; k++) {
      code[0] = 0xb8; memcpy(code + 1, &k, 4); code[5] = 0xc3;
      sum += ((int (*)(void))code)();
    }
    CHECK(sum == 6);
  }

  // pthreads: clone + set_thread_area, %gs TLS per thread.
  pthread_t t[4];
  tv = 7;
  for (int i = 0; i < 4; i++) CHECK(pthread_create(&t[i], NULL, worker, (void *)(intptr_t)(i + 1)) == 0);
  for (int i = 0; i < 4; i++) { void *ok; pthread_join(t[i], &ok); CHECK(ok == (void *)1); }
  CHECK(shared == 40000 && tv == 7);

  // Signals.
  struct sigaction sa = {0};
  sa.sa_sigaction = on_usr1;
  sa.sa_flags = SA_SIGINFO;
  CHECK(sigaction(SIGUSR1, &sa, NULL) == 0);
  raise(SIGUSR1);
  CHECK(usr1 == SIGUSR1 && usr1_code == SI_TKILL);
  sa.sa_sigaction = on_segv;
  CHECK(sigaction(SIGSEGV, &sa, NULL) == 0);
  CHECK(fault_load((int *)0x10) == 0x99 && segv_ok);

  // socketpair + SCM_RIGHTS (i386 cmsghdr is 12 bytes).
  int sv[2], p[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
  CHECK(pipe(p) == 0);
  char cbuf[CMSG_SPACE(sizeof(int))] = {0};
  struct iovec io = {.iov_base = "x", .iov_len = 1};
  struct msghdr mh = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = cbuf, .msg_controllen = sizeof cbuf};
  struct cmsghdr *cm = CMSG_FIRSTHDR(&mh);
  cm->cmsg_level = SOL_SOCKET; cm->cmsg_type = SCM_RIGHTS; cm->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(cm), &p[0], sizeof(int));
  CHECK(sendmsg(sv[0], &mh, 0) == 1);
  char rb[1], rc[CMSG_SPACE(sizeof(int))] = {0};
  struct iovec ri = {.iov_base = rb, .iov_len = 1};
  struct msghdr rm = {.msg_iov = &ri, .msg_iovlen = 1, .msg_control = rc, .msg_controllen = sizeof rc};
  CHECK(recvmsg(sv[1], &rm, 0) == 1);
  cm = CMSG_FIRSTHDR(&rm);
  CHECK(cm && cm->cmsg_type == SCM_RIGHTS && cm->cmsg_len == CMSG_LEN(sizeof(int)));
  if (cm) {
    int got; memcpy(&got, CMSG_DATA(cm), sizeof(int));
    CHECK(write(p[1], "q", 1) == 1);
    char q = 0;
    CHECK(read(got, &q, 1) == 1 && q == 'q');
  }

  // Time: clock_gettime (vDSO or time64 syscall), monotonic.
  struct timespec a, b;
  CHECK(clock_gettime(CLOCK_MONOTONIC, &a) == 0);
  struct timespec ns = {0, 2000000};
  nanosleep(&ns, NULL);
  CHECK(clock_gettime(CLOCK_MONOTONIC, &b) == 0);
  CHECK(b.tv_sec > a.tv_sec || (b.tv_sec == a.tv_sec && b.tv_nsec - a.tv_nsec >= 2000000));
  struct timespec r;
  CHECK(clock_gettime(CLOCK_REALTIME, &r) == 0);
  CHECK(llabs((long long)time(NULL) - (long long)r.tv_sec) <= 1);

  // fork, waitpid, execve.
  pid_t c = fork();
  if (c == 0) _exit(7);
  int ws = 0;
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 7);
  c = fork();
  if (c == 0) { execl(argv[0], argv[0], "child", (char *)NULL); _exit(99); }
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 5);

  // Guest procfs.
  FILE *f = fopen("/proc/self/status", "r");
  CHECK(f != NULL);
  int tracer = 0, vmsize = 0;
  char line[256];
  while (f && fgets(line, sizeof line, f)) {
    if (!strcmp(line, "TracerPid:\t0\n")) tracer = 1;
    if (!strncmp(line, "VmSize:", 7)) vmsize = 1;
  }
  if (f) fclose(f);
  CHECK(tracer && vmsize);

  printf(fails ? "t9_i386 FAIL (%d)\n" : "t9_i386 PASS\n", fails);
  return fails != 0;
}
