#include <stdio.h>
#include <stdint.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define N 4096
static float a[N], b[N]; static uint32_t v[N];
int main(void) {
  for (int i = 0; i < N; i++) { a[i] = i * 0.5f; b[i] = 1.0f / (i + 1); v[i] = i * 2654435761u; }
  double t = now(); uint64_t h = 1469598103934665603ull;
  for (int r = 0; r < 20000; r++) for (int i = 0; i < N; i++) { h ^= v[i] + r; h *= 1099511628211ull; }
  double ti = now() - t; t = now(); double dot = 0;
  for (int r = 0; r < 20000; r++) { float s = 0; for (int i = 0; i < N; i++) s += a[i] * b[i]; dot += s; }
  double tf = now() - t; t = now(); uint32_t acc = 0;
  for (int r = 0; r < 20000; r++) for (int i = 0; i < N; i++) { v[i] = (v[i] ^ (v[i] >> 3)) + 0x9e3779b9u; acc += v[i]; }
  double tv = now() - t;
  printf("int %.3fs fp %.3fs vec %.3fs total %.3fs check %llx %.3f %u\n", ti, tf, tv, ti + tf + tv, (unsigned long long)h, dot, acc);
  return 0;
}
