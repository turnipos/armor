// splitlock: atomicity of locked RMW at misaligned addresses (spec §5.4, R5, R1·6). 4 threads x N ops each;
// the final value must be exact. Offsets in a 64-byte-aligned buffer:
//   aligned  0x00 (8 B)          mis16  0x21 (inside one 16 B window)
//   cross16  0x4c (crosses 0x50, same cache line)      cross64  0x7c (crosses the 0x80 cache line: split lock)
// Ops: lock xadd, lock inc, lock cmpxchg loop, xchg spinlock guarding a plain counter, aligned cmpxchg16b.
// Per case: PASS = exact count. Timings are INFO (split locks are slow natively too).
#include "common.h"

#define THREADS 4
#define N 100000
static __attribute__((aligned(64))) volatile unsigned char buf[256];
static volatile LONG start_flag;
static int cur_op;
static size_t cur_off;
static volatile uint64_t plain_counter;

static void op_xadd(volatile uint64_t *p) { uint64_t one = 1; __asm__ volatile("lock xaddq %0,%1" : "+r"(one), "+m"(*p)::"memory", "cc"); }
static void op_inc(volatile uint64_t *p) { __asm__ volatile("lock incq %0" : "+m"(*p)::"memory", "cc"); }
static void op_cas(volatile uint64_t *p) {
  uint64_t old = *p, nw;
  do { nw = old + 1; } while (!({ unsigned char ok; __asm__ volatile("lock cmpxchgq %3,%1; sete %2" : "+a"(old), "+m"(*p), "=q"(ok) : "r"(nw) : "memory", "cc"); ok; }));
}
static void op_xchglock(volatile uint64_t *p) {
  uint64_t v;
  do { v = 1; __asm__ volatile("xchgq %0,%1" : "+r"(v), "+m"(*p)::"memory"); } while (v);
  plain_counter++;
  v = 0;
  __asm__ volatile("xchgq %0,%1" : "+r"(v), "+m"(*p)::"memory");
}

static DWORD WINAPI worker(void *x) {
  volatile uint64_t *p = (volatile uint64_t *)(buf + cur_off);
  while (!start_flag) {}
  for (int i = 0; i < N; i++) {
    switch (cur_op) {
      case 0: op_xadd(p); break;
      case 1: op_inc(p); break;
      case 2: op_cas(p); break;
      case 3: op_xchglock(p); break;
    }
  }
  return 0;
}

static __attribute__((aligned(16))) volatile uint64_t c16[2];
static DWORD WINAPI worker16(void *x) {
  while (!start_flag) {}
  for (int i = 0; i < N; i++) {
    uint64_t lo = c16[0], hi = c16[1];
    for (;;) {
      uint64_t nlo = lo + 1, nhi = hi + 1;
      unsigned char ok;
      __asm__ volatile("lock cmpxchg16b %1; sete %0" : "=q"(ok), "+m"(*(volatile __int128 *)c16), "+a"(lo), "+d"(hi)
                       : "b"(nlo), "c"(nhi) : "memory", "cc");
      if (ok) break;
    }
  }
  return 0;
}

static double run(LPTHREAD_START_ROUTINE fn) {
  HANDLE h[THREADS];
  start_flag = 0;
  for (int i = 0; i < THREADS; i++) h[i] = CreateThread(NULL, 0, fn, NULL, 0, NULL);
  Sleep(10);
  double t0 = t_now();
  start_flag = 1;
  WaitForMultipleObjects(THREADS, h, TRUE, INFINITE);
  for (int i = 0; i < THREADS; i++) CloseHandle(h[i]);
  return t_now() - t0;
}

int main(void) {
  t_begin("splitlock", 300000);
  static const struct { const char *n; size_t off; } offs[] = {{"aligned", 0x00}, {"mis16", 0x21}, {"cross16", 0x4c}, {"cross64", 0x7c}};
  static const char *ops[] = {"xadd", "inc", "cmpxchg", "xchglock"};
  for (int o = 0; o < 4; o++)
    for (int f = 0; f < 4; f++) {
      char nm[48];
      snprintf(nm, sizeof nm, "%s.%s", ops[o], offs[f].n);
      PHASE(nm);
      memset((void *)buf, 0, sizeof buf);
      plain_counter = 0;
      cur_op = o;
      cur_off = offs[f].off;
      double dt = run(worker);
      uint64_t got = o == 3 ? plain_counter : *(volatile uint64_t *)(buf + cur_off);
      uint64_t lockword = *(volatile uint64_t *)(buf + cur_off);
      int ok = got == (uint64_t)THREADS * N && (o != 3 || lockword == 0);
      CHECK(nm, ok, "got=%llu want=%llu %.0f ns/op", (unsigned long long)got, (unsigned long long)THREADS * N,
            dt * 1e9 / (THREADS * N));
      t_mix(got);
    }
  PHASE("cmpxchg16b");
  c16[0] = c16[1] = 0;
  double dt = run(worker16);
  CHECK("cmpxchg16b.aligned", c16[0] == (uint64_t)THREADS * N && c16[1] == c16[0], "lo=%llu hi=%llu %.0f ns/op",
        (unsigned long long)c16[0], (unsigned long long)c16[1], dt * 1e9 / (THREADS * N));
  t_mix(c16[0]);
  return t_end();
}
