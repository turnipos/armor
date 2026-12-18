// checked_loop: hot loops on a page the emulator verifies byte by byte (Armor's Checked pages; FEX re-protects and
// faults instead). The packer / `hooked_ntdll` pattern: before every call, `memcpy` rewrites the immediate of a small
// RWX function, which then sums n..1 in a tight loop. Armor before the inline check returned to its dispatcher on
// every loop pass there (~20x FEX). INFO lines give ns per loop pass, to compare engines; PASS needs only exact sums.
//   self    : `mov ecx, imm32; xor eax, eax; 1: add rax, rcx; dec ecx; jnz 1b; ret` (one-region loop)
//   split   : the same loop body split by a forward branch (two regions on the page)
//   xthread : the page is hot-rewritten (Checked), then a loop on it spins ~2^31 passes until another thread
//             rewrites its `dec ecx` into `xor ecx, ecx`; the spinner must leave early (no stale code)
//   xthread_prot : the same on a page never rewritten before (Armor holds it read-only: the write faults).
//             Armor bab8f88 and FEX ran all 2^31 passes of the old loop
#include "common.h"

static const unsigned char SELF[] = {0xb9, 0, 0, 0, 0, 0x31, 0xc0, 0x48, 0x01, 0xc8, 0xff, 0xc9, 0x75, 0xf9, 0xc3};
static const unsigned char SPLIT[] = {
    0xb9, 0, 0, 0, 0,        // mov ecx, imm32
    0x31, 0xc0,              // xor eax, eax
    0x48, 0x01, 0xc8,        // 1: add rax, rcx
    0xf6, 0xc1, 0x01,        // test cl, 1
    0x74, 0x04,              // jz 2f
    0x48, 0x83, 0xc0, 0x00,  // add rax, 0
    0xff, 0xc9,              // 2: dec ecx
    0x75, 0xf0,              // jnz 1b
    0xc3,                    // ret
};
// mov ecx, 0x7fffffff; xor eax, eax; 1: inc rax; dec ecx; jnz 1b; ret  (`dec ecx` at +10)
static const unsigned char SPIN[] = {0xb9, 0xff, 0xff, 0xff, 0x7f, 0x31, 0xc0, 0x48, 0xff, 0xc0,
                                     0xff, 0xc9, 0x75, 0xf9, 0xc3};

typedef uint64_t (*fn_t)(void);

// `calls` rewrites + calls of `code` (sums from n0 + 7k); returns ns per loop pass, or -1 on a wrong sum.
static double sums(unsigned char *code, int calls, uint32_t n0, uint64_t *iters) {
  double t0 = t_now();
  *iters = 0;
  for (int k = 0; k < calls; k++) {
    uint32_t n = n0 + 7u * (uint32_t)k;
    memcpy(code + 1, &n, 4);  // native (EC) store: the page path, as a packer's memcpy
    uint64_t r = ((fn_t)code)();
    T_STEP = k;
    if (r != (uint64_t)n * (n + 1) / 2) {
      INFO("sum", "call %d: n=%u got %llu", k, n, (unsigned long long)r);
      return -1;
    }
    *iters += n;
  }
  return (t_now() - t0) * 1e9 / (double)*iters;
}

static void loop_case(const char *name, const unsigned char *bytes, size_t len) {
  PHASE(name);
  unsigned char *code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  if (!code) {
    CHECK(name, 0, "VirtualAlloc failed");
    return;
  }
  memcpy(code, bytes, len);
  uint64_t warm_iters, iters;
  sums(code, 40, 1000, &warm_iters);  // hot rewrites: the page goes Checked in Armor
  double ns = sums(code, 200, 200000, &iters);
  CHECK(name, ns >= 0, "200 calls, %llu loop passes, all sums exact", (unsigned long long)iters);
  INFO(name, "ns_per_pass=%.3f", ns);
  t_mix(iters);
  VirtualFree(code, 0, MEM_RELEASE);
}

typedef struct { unsigned char *at; volatile LONG go; } patch_t;

static DWORD WINAPI patcher(void *p) {
  patch_t *x = p;
  while (!x->go) Sleep(1);
  Sleep(20);  // let the spinner settle into its loop
  const unsigned char xor_ecx[2] = {0x31, 0xc9};
  memcpy(x->at, xor_ecx, 2);
  return 0;
}

static void xthread_case(const char *name, int hot) {
  PHASE(name);
  unsigned char *code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  if (!code) {
    CHECK(name, 0, "VirtualAlloc failed");
    return;
  }
  memcpy(code, SELF, sizeof SELF);
  memcpy(code + 0x100, SPIN, sizeof SPIN);
  uint64_t iters;
  if (hot) sums(code, 40, 1000, &iters);  // the page goes Checked in Armor
  patch_t x = {code + 0x100 + 10, 0};
  HANDLE th = CreateThread(NULL, 0, patcher, &x, 0, NULL);
  x.go = 1;
  double t0 = t_now();
  uint64_t passes = ((fn_t)(code + 0x100))();
  double dt = t_now() - t0;
  WaitForSingleObject(th, INFINITE);
  CloseHandle(th);
  CHECK(name, passes < 0x7fffffffull, "left after %llu of %u passes (%.0f ms)", (unsigned long long)passes,
        0x7fffffffu, dt * 1e3);
  t_mix(passes < 0x7fffffffull);
  VirtualFree(code, 0, MEM_RELEASE);
}

int main(void) {
  t_begin("checked_loop", 200000);
  loop_case("self", SELF, sizeof SELF);
  loop_case("split", SPLIT, sizeof SPLIT);
  xthread_case("xthread", 1);
  xthread_case("xthread_prot", 0);
  return t_end();
}
