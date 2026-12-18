// clock_gettime / gettimeofday as raw syscalls and through the vDSO
// (x86-64): every clock, EINVAL before EFAULT, NULL and bad pointers, a
// timezone pointer, agreement between the calls, and ns per call.
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static long raw_cgt(long clk, void *ts) { return syscall(SYS_clock_gettime, clk, ts); }

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(void) {
  struct timespec ts;
  const clockid_t clocks[] = {CLOCK_REALTIME, CLOCK_MONOTONIC, CLOCK_PROCESS_CPUTIME_ID,
                              CLOCK_THREAD_CPUTIME_ID, CLOCK_MONOTONIC_RAW, CLOCK_REALTIME_COARSE,
                              CLOCK_MONOTONIC_COARSE, CLOCK_BOOTTIME};
  for (unsigned i = 0; i < sizeof clocks / sizeof *clocks; i++) {
    ts.tv_sec = -1;
    ts.tv_nsec = -1;
    CHECK(raw_cgt(clocks[i], &ts) == 0);
    CHECK(ts.tv_sec >= 0 && ts.tv_nsec >= 0 && ts.tv_nsec < 1000000000);
  }
  // Errors: bad clock first, then the pointer.
  errno = 0;
  CHECK(raw_cgt(12345, &ts) == -1 && errno == EINVAL);
  errno = 0;
  CHECK(raw_cgt(12345, NULL) == -1 && errno == EINVAL);
  errno = 0;
  CHECK(raw_cgt(CLOCK_MONOTONIC, NULL) == -1 && errno == EFAULT);
  errno = 0;
  CHECK(raw_cgt(CLOCK_MONOTONIC, (void *)8) == -1 && errno == EFAULT);
  // gettimeofday: NULL tv, a timezone (kernel path), agreement with REALTIME.
  CHECK(syscall(SYS_gettimeofday, NULL, NULL) == 0);
  errno = 0;
  CHECK(syscall(SYS_gettimeofday, (void *)8, NULL) == -1 && errno == EFAULT);
  struct timeval tv;
  struct timezone tz = {-1, -1};
  CHECK(syscall(SYS_gettimeofday, &tv, &tz) == 0 && tz.tz_minuteswest != -1);
  CHECK(syscall(SYS_gettimeofday, &tv, NULL) == 0 && tv.tv_usec >= 0 && tv.tv_usec < 1000000);
  CHECK(raw_cgt(CLOCK_REALTIME, &ts) == 0);
  CHECK(ts.tv_sec - tv.tv_sec >= 0 && ts.tv_sec - tv.tv_sec <= 1);
  // Monotonic through the vDSO never goes back.
  struct timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (int i = 0; i < 100000; i++) {
    clock_gettime(CLOCK_MONOTONIC, &b);
    CHECK(b.tv_sec > a.tv_sec || (b.tv_sec == a.tv_sec && b.tv_nsec >= a.tv_nsec));
    a = b;
    if (fails) break;
  }
  const int n = 1000000;
  double t0 = now();
  for (int i = 0; i < n; i++) clock_gettime(CLOCK_MONOTONIC, &ts);
  double t1 = now();
  for (int i = 0; i < n; i++) gettimeofday(&tv, NULL);
  double t2 = now();
  printf("t15_clock %s (%d failures) clock_gettime %.0f ns gettimeofday %.0f ns\n", fails ? "FAIL" : "PASS",
         fails, (t1 - t0) * 1e9 / n, (t2 - t1) * 1e9 / n);
  return fails != 0;
}
