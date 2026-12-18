// MXCSR status flags (x86-64 and i386 -msse2 builds). With live FPSR
// (`Config::live_fpsr`) hardware FPSR carries the guest's flags between
// region exits, so host code and signal delivery must not leak them:
// - flags set by guest SSE math read back exactly;
// - a cleared MXCSR stays clear across thousands of syscalls;
// - a handler (synchronous `raise` and an async timer signal) starts with
//   MXCSR 0x1f80, and its own flags don't survive `sigreturn`.
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static unsigned get_mxcsr(void) {
  unsigned m;
  __asm__ volatile("stmxcsr %0" : "=m"(m));
  return m;
}
static void set_mxcsr(unsigned m) { __asm__ volatile("ldmxcsr %0" ::"m"(m)); }

static volatile float one = 1.0f, three = 3.0f, zero = 0.0f;
static float divss(float a, float b) {
  __asm__ volatile("divss %1, %0" : "+x"(a) : "x"(b));
  return a;
}

static volatile unsigned h_entry, h_seen;
static void handler(int sig) {
  (void)sig;
  h_entry = get_mxcsr();
  // 0/0: invalid (IE) inside the handler only.
  (void)divss(zero, zero);
  h_seen++;
}

int main(void) {
  // 1. PE from 1/3, then cleared.
  set_mxcsr(0x1f80);
  (void)divss(one, three);
  CHECK((get_mxcsr() & 0x3f) == 0x20);
  set_mxcsr(0x1f80);
  CHECK(get_mxcsr() == 0x1f80);

  // 2. Clear flags survive syscalls (host code runs between regions).
  for (int i = 0; i < 5000; i++) syscall(SYS_getpid);
  CHECK(get_mxcsr() == 0x1f80);

  // 3. Synchronous signal: PE pending in the interrupted code.
  struct sigaction sa = {0};
  sa.sa_handler = handler;
  sigemptyset(&sa.sa_mask);
  CHECK(sigaction(SIGUSR1, &sa, NULL) == 0);
  CHECK(sigaction(SIGALRM, &sa, NULL) == 0);
  set_mxcsr(0x1f80);
  (void)divss(one, three);
  h_entry = 0;
  raise(SIGUSR1);
  CHECK(h_seen == 1);
  CHECK(h_entry == 0x1f80);
  CHECK((get_mxcsr() & 0x3f) == 0x20);

  // 4. Async signal while SSE code runs (delivered at a region boundary).
  set_mxcsr(0x1f80);
  (void)divss(one, three);
  struct itimerval it = {{0, 0}, {0, 2000}};
  h_entry = 0;
  CHECK(setitimer(ITIMER_REAL, &it, NULL) == 0);
  volatile float acc = 1.0f;
  for (long i = 0; h_seen < 2 && i < 2000000000L; i++) acc = divss(acc, 1.0f);
  CHECK(h_seen == 2);
  CHECK(h_entry == 0x1f80);
  CHECK((get_mxcsr() & 0x3f) == 0x20);

  printf("t14_fpflags %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
  return fails != 0;
}
