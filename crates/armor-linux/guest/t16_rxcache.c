// A private file mapping made RX by mprotect, as Wine maps PE images
// (x86-64): N functions `mov eax, imm32; ret` are written to a file, mapped
// RW at a fixed address, patched with `delta` (like relocations), made RX
// and all called. With ARMOR_LINUX_CACHE a second run with the same delta
// loads them from .armorcache; a run with another delta must not run the
// cached code (the patched bytes differ from the file's).
//   t16_rxcache DELTA     prints "t16_rxcache PASS" when every call returns i + DELTA
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define N 2000
#define STRIDE 16
#define BASE ((void *)0x300000000000ull)

int main(int argc, char **argv) {
  int delta = argc > 1 ? atoi(argv[1]) : 0;
  size_t len = (N * STRIDE + 4095) & ~4095ul;
  static unsigned char code[N * STRIDE + 4096];
  memset(code, 0xcc, sizeof code);
  for (int i = 0; i < N; i++) {
    unsigned char *f = code + i * STRIDE;
    f[0] = 0xb8;  // mov eax, imm32
    memcpy(f + 1, &i, 4);
    f[5] = 0xc3;  // ret
  }
  const char *path = "/tmp/t16_rxcache.bin";
  int fd = open(path, O_RDWR | O_CREAT, 0644);
  if (fd < 0 || pwrite(fd, code, len, 0) != (ssize_t)len) return 2;
  unsigned char *m = mmap(BASE, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, fd, 0);
  if (m == MAP_FAILED) return 3;
  for (int i = 0; i < N; i++) {
    int v;
    memcpy(&v, m + i * STRIDE + 1, 4);
    v += delta;
    memcpy(m + i * STRIDE + 1, &v, 4);
  }
  if (mprotect(m, len, PROT_READ | PROT_EXEC) != 0) return 4;
  long bad = 0;
  for (int round = 0; round < 3; round++)
    for (int i = 0; i < N; i++) {
      int (*fn)(void) = (int (*)(void))(m + i * STRIDE);
      bad += fn() != i + delta;
    }
  printf("t16_rxcache %s (%ld bad calls, delta %d)\n", bad ? "FAIL" : "PASS", bad, delta);
  return bad != 0;
}
