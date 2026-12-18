#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
typedef int (*fn)(void);
static void emit(unsigned char *p, int v) { unsigned char c[] = { 0xb8, v, v >> 8, v >> 16, v >> 24, 0xc3 }; memcpy(p, c, 6); }
int main(void) {
  int fails = 0;
  unsigned char *p = mmap(0, 8192, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  volatile long *data = (long *)(p + 2048);  /* data on the same page as code */
  long sum = 0;
  for (int i = 1; i <= 1000; i++) {
    emit(p, i);
    int r = ((fn)p)();
    if (r != i) { if (fails++ < 5) printf("iter %d got %d\n", i, r); }
    *data = i; sum += r;
  }
  /* W^X style: RX page re-protected RW, patched, then RX again. */
  unsigned char *q = p + 4096; emit(q, 41); mprotect(q, 4096, PROT_READ | PROT_EXEC);
  int a = ((fn)q)(); mprotect(q, 4096, PROT_READ | PROT_WRITE); emit(q, 42); mprotect(q, 4096, PROT_READ | PROT_EXEC);
  int b = ((fn)q)();
  if (a != 41 || b != 42) fails++;
  printf("smc rewrites=1000 sum=%ld (want 500500) wx=%d,%d %s\n", sum, a, b, fails || sum != 500500 ? "FAILED" : "PASS");
  return fails || sum != 500500;
}
