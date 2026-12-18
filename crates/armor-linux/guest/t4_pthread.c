#include <pthread.h>
#include <stdio.h>
#define N 4
#define ITERS 200000
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static long total; static int ready;
static __thread long tls_count;
static void *work(void *arg) {
  long id = (long)arg;
  pthread_mutex_lock(&mu); while (!ready) pthread_cond_wait(&cv, &mu); pthread_mutex_unlock(&mu);
  for (int i = 0; i < ITERS; i++) { tls_count++; pthread_mutex_lock(&mu); total += id + 1; pthread_mutex_unlock(&mu); }
  return (void *)(tls_count * 10 + id);
}
int main(void) {
  pthread_t t[N];
  for (long i = 0; i < N; i++) if (pthread_create(&t[i], 0, work, (void *)i)) { puts("create FAIL"); return 1; }
  pthread_mutex_lock(&mu); ready = 1; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu);
  int fails = 0;
  for (long i = 0; i < N; i++) { void *r; pthread_join(t[i], &r); if ((long)r != ITERS * 10L + i) { printf("thread %ld returned %ld\n", i, (long)r); fails++; } }
  long want = (long)ITERS * (1 + 2 + 3 + 4);
  if (total != want || tls_count != 0) fails++;
  printf("threads=%d total=%ld want=%ld main_tls=%ld %s\n", N, total, want, tls_count, fails ? "FAILED" : "PASS");
  return fails;
}
