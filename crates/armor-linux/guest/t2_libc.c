#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/syscall.h>
static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
int main(int argc, char **argv) {
  printf("hello from x86-64 %s argc=%d main=%p\n", argv[0], argc, (void *)main);
  char *small = malloc(100); CHECK(small); strcpy(small, "brk");
  void *b0 = sbrk(0); CHECK(sbrk(1 << 20) == b0); CHECK(sbrk(0) == (char *)b0 + (1 << 20));
  ((char *)b0)[(1 << 20) - 1] = 1;
  char *big = malloc(64 << 20); CHECK(big); memset(big, 0x5a, 64 << 20); CHECK(big[(64 << 20) - 1] == 0x5a); free(big);
  char *m = mmap(0, 1 << 16, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(m != MAP_FAILED && (unsigned long)m < (1ul << 47)); m[0] = 1; CHECK(munmap(m, 1 << 16) == 0);
  char *lo = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
  CHECK(lo != MAP_FAILED && (unsigned long)lo >= 0x40000000ul && (unsigned long)lo < 0x80000000ul);
  int fd = open("/proc/self/exe", O_RDONLY); CHECK(fd >= 0);
  struct stat st; CHECK(fstat(fd, &st) == 0 && st.st_size > 0 && S_ISREG(st.st_mode));
  char hdr[20]; CHECK(read(fd, hdr, 20) == 20 && !memcmp(hdr, "\177ELF", 4) && hdr[18] == 62); close(fd);
  char link[256]; ssize_t n = readlink("/proc/self/exe", link, sizeof link - 1); CHECK(n > 0); if (n > 0) link[n] = 0;
  CHECK(n > 0 && strstr(link, "armor-linux") == NULL);
  struct stat d; CHECK(stat("/", &d) == 0 && S_ISDIR(d.st_mode));
  int dfd = open("/proc", O_RDONLY | O_DIRECTORY); CHECK(dfd >= 0); close(dfd);
  CHECK(open("/proc/self/exe", O_RDONLY | O_DIRECTORY) < 0);
  struct utsname u; CHECK(uname(&u) == 0 && !strcmp(u.machine, "x86_64"));
  struct timespec t0, t1; CHECK(clock_gettime(CLOCK_MONOTONIC, &t0) == 0);
  CHECK(clock_gettime(CLOCK_MONOTONIC, &t1) == 0 && (t1.tv_sec > t0.tv_sec || t1.tv_nsec >= t0.tv_nsec));
  CHECK(getpid() > 0 && syscall(SYS_gettid) == getpid());
  printf("uname=%s exe=%s pid=%d %s\n", u.machine, link, getpid(), fails ? "FAILED" : "PASS");
  return fails;
}
