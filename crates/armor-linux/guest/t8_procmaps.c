// Phase 5c memory map fidelity + Wine-style IPC: a guest-only
// /proc/self/maps ([stack], [heap], [vdso], the program, no Armor, nothing
// above 2^47), a MAP_PRIVATE file mapping, SCM_RIGHTS fd passing between
// processes over a socketpair, the vDSO's clock_gettime, and guest NX:
// code shows r-xp although Armor maps it without host PROT_EXEC, and a jump
// into a non-executable page faults like x86 (SEGV_ACCERR, err P|U|I/D).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <setjmp.h>
#include <signal.h>
#include <ucontext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static char maps[1 << 16];

static sigjmp_buf nx_jmp;
static volatile long nx_code, nx_addr, nx_err, nx_trapno;

static void on_segv(int sig, siginfo_t *si, void *ucv) {
  ucontext_t *uc = ucv;
  (void)sig;
  nx_code = si->si_code;
  nx_addr = (long)si->si_addr;
  nx_err = uc->uc_mcontext.gregs[REG_ERR];
  nx_trapno = uc->uc_mcontext.gregs[REG_TRAPNO];
  siglongjmp(nx_jmp, 1);
}

/// Whether `/proc/self/maps` has a line containing `addr` with these perms.
static int maps_perms(unsigned long addr, const char *perms) {
  for (char *l = maps; *l; l = strchr(l, '\n') + 1) {
    unsigned long lo, hi;
    char p[5];
    if (sscanf(l, "%lx-%lx %4s", &lo, &hi, p) == 3 && lo <= addr && addr < hi) return !strcmp(p, perms);
    if (!strchr(l, '\n')) break;
  }
  return 0;
}

static void read_maps(void) {
  int fd = open("/proc/self/maps", O_RDONLY);
  CHECK(fd >= 0);
  ssize_t n = read(fd, maps, sizeof maps - 1);
  CHECK(n > 0);
  maps[n > 0 ? n : 0] = 0;
  close(fd);
}

int main(int argc, char **argv) {
  (void)argc;
  // Heap through brk.
  void *b = sbrk(0);
  CHECK(sbrk(1 << 16) == b);

  // A private file mapping: the program itself.
  int fd = open("/proc/self/exe", O_RDONLY);
  CHECK(fd >= 0);
  char *m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  CHECK(m != MAP_FAILED && !memcmp(m, "\177ELF", 4));
  m[0] = 'X'; // private: the file stays intact
  char hdr[4];
  CHECK(pread(fd, hdr, 4, 0) == 4 && !memcmp(hdr, "\177ELF", 4));
  close(fd);

  read_maps();
  char exe[512] = {0};
  CHECK(readlink("/proc/self/exe", exe, sizeof exe - 1) > 0);
  CHECK(strstr(maps, "[stack]") != NULL);
  CHECK(strstr(maps, "[heap]") != NULL);
  CHECK(strstr(maps, "[vdso]") != NULL);
  CHECK(strstr(maps, exe) != NULL);
  CHECK(strstr(maps, "armor") == NULL);
  // Every line lies below 2^47 and the main stack holds our stack pointer.
  int lines = 0, stack_ok = 0;
  for (char *l = maps; *l; l = strchr(l, '\n') + 1) {
    unsigned long lo, hi;
    if (sscanf(l, "%lx-%lx", &lo, &hi) == 2) {
      lines++;
      CHECK(hi <= (1ul << 47));
      if (strstr(l, "[stack]") && strstr(l, "[stack]") < strchr(l, '\n') && (unsigned long)&lo >= lo &&
          (unsigned long)&lo < hi)
        stack_ok = 1;
    }
    if (!strchr(l, '\n')) break;
  }
  CHECK(lines >= 6 && stack_ok);
  // The private file mapping shows the file with its offset.
  char want[64];
  snprintf(want, sizeof want, "%lx-", (unsigned long)m);
  char *ml = strstr(maps, want);
  CHECK(ml && strstr(ml, exe) && strstr(ml, exe) < strchr(ml, '\n') && strstr(ml, " rw-p 00000000 "));
  munmap(m, 4096);
  read_maps();
  CHECK(strstr(maps, want) == NULL);

  // SCM_RIGHTS: the parent sends a pipe's read end; the child reads it.
  int sv[2], p[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0 && pipe(p) == 0);
  pid_t c = fork();
  if (c == 0) {
    char buf[CMSG_SPACE(sizeof(int))], one;
    struct iovec iov = {&one, 1};
    struct msghdr mh = {.msg_iov = &iov, .msg_iovlen = 1, .msg_control = buf, .msg_controllen = sizeof buf};
    if (recvmsg(sv[1], &mh, 0) != 1) _exit(2);
    struct cmsghdr *cm = CMSG_FIRSTHDR(&mh);
    if (!cm || cm->cmsg_type != SCM_RIGHTS) _exit(3);
    int got;
    memcpy(&got, CMSG_DATA(cm), sizeof got);
    char msg[8] = {0};
    if (read(got, msg, 5) != 5 || strcmp(msg, "hello")) _exit(4);
    _exit(0);
  }
  char buf[CMSG_SPACE(sizeof(int))] = {0}, one = '!';
  struct iovec iov = {&one, 1};
  struct msghdr mh = {.msg_iov = &iov, .msg_iovlen = 1, .msg_control = buf, .msg_controllen = sizeof buf};
  struct cmsghdr *cm = CMSG_FIRSTHDR(&mh);
  cm->cmsg_level = SOL_SOCKET;
  cm->cmsg_type = SCM_RIGHTS;
  cm->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(cm), &p[0], sizeof(int));
  CHECK(sendmsg(sv[0], &mh, 0) == 1);
  CHECK(write(p[1], "hello", 5) == 5);
  int ws;
  CHECK(waitpid(c, &ws, 0) == c && WIFEXITED(ws) && WEXITSTATUS(ws) == 0);

  // The vDSO: present in auxv, an ELF, and its clock_gettime works.
  unsigned long vd = getauxval(AT_SYSINFO_EHDR);
  CHECK(vd && !memcmp((void *)vd, "\177ELF", 4));
  void *h = dlopen("linux-vdso.so.1", RTLD_NOW | RTLD_NOLOAD);
  int (*vgt)(clockid_t, struct timespec *) = h ? (int (*)(clockid_t, struct timespec *))dlsym(h, "__vdso_clock_gettime") : NULL;
  CHECK(vgt != NULL);
  struct timespec a = {0}, z = {0};
  CHECK(vgt && vgt(CLOCK_MONOTONIC, &a) == 0 && clock_gettime(CLOCK_MONOTONIC, &z) == 0);
  CHECK(a.tv_sec > 0 && (z.tv_sec > a.tv_sec || (z.tv_sec == a.tv_sec && z.tv_nsec >= a.tv_nsec)));

  // Guest code keeps its x in the guest's maps (the host has none).
  read_maps();
  CHECK(maps_perms((unsigned long)&main, "r-xp"));
  CHECK(maps_perms(vd, "r-xp"));
  // NX: a ret on a rw- page faults at the page, then runs once r-x.
  unsigned char *code = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(code != MAP_FAILED);
  code[0] = 0xb8, code[1] = 42, code[2] = code[3] = code[4] = 0, code[5] = 0xc3; // mov eax, 42; ret
  struct sigaction sa = {0}, old;
  sa.sa_sigaction = on_segv;
  sa.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &sa, &old);
  int (*fn)(void) = (int (*)(void))code;
  int nx_faulted = 0;
  if (sigsetjmp(nx_jmp, 1) == 0)
    fn();
  else
    nx_faulted = 1;
  CHECK(nx_faulted && nx_code == SEGV_ACCERR && nx_addr == (long)code);
  CHECK(nx_trapno == 14 && nx_err == 0x15);
  CHECK(mprotect(code, 4096, PROT_READ | PROT_EXEC) == 0);
  read_maps();
  CHECK(maps_perms((unsigned long)code, "r-xp"));
  CHECK(fn() == 42);
  sigaction(SIGSEGV, &old, NULL);
  munmap(code, 4096);

  printf("procmaps: %d lines, private file map, SCM_RIGHTS, vdso, NX %s\n", lines, fails ? "FAILED" : "PASS");
  (void)argv;
  return fails;
}
