// luajit_pattern: JIT memory life cycles (spec §4.3 Before/After rules, R1·4, R1·11; §8 luajit_pattern.c).
//   rw_rx_cycle     : RW → write → RX → call; back to RW, patch, RX, call; 500 cycles (W^X JIT)
//   free_realloc    : RX code, VirtualFree(MEM_RELEASE), VirtualAlloc the same address RW, new code, RX, call
//   decommit        : MEM_DECOMMIT + MEM_COMMIT the page, new code, call
//   size0_release   : free with size 0 + MEM_RELEASE of a 64 KiB region with code on its 2nd page (Before sees 0)
//   trace_link      : 64 chained traces (add eax, k; jmp next); patch jump targets RW→RX like LuaJIT exit
//                     patching, 300 random relinks, sum must follow
//   rwx_partial     : 2-page RWX region; protect only page 2 RX→RW→RX and patch it while page 1 runs
#include "common.h"

static DWORD old;
static void prot(void *p, SIZE_T n, DWORD pr) { VirtualProtect(p, n, pr, &old); }

int main(void) {
  t_begin("luajit_pattern", 120000);

  PHASE("rw_rx_cycle");
  unsigned char *p = t_alloc(65536, PAGE_READWRITE);
  int bad = 0;
  for (uint32_t i = 0; i < 500; i++) {
    prot(p, 4096, PAGE_READWRITE);
    emit_mov_eax_ret(p + (i % 7) * 16, i * 3);
    prot(p, 4096, PAGE_EXECUTE_READ);
    uint32_t r = ((fn_u32)(p + (i % 7) * 16))();
    if (r != i * 3) bad++;
    t_mix(r);
  }
  CHECK("rw_rx_cycle", !bad, "cycles=500 bad=%d", bad);
  VirtualFree(p, 0, MEM_RELEASE);

  PHASE("free_realloc");
  int same = 0;
  bad = 0;
  unsigned char *base = VirtualAlloc(NULL, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  for (uint32_t i = 0; i < 300; i++) {
    emit_mov_eax_ret(base, 1000 + i);
    prot(base, 4096, PAGE_EXECUTE_READ);
    if (((fn_u32)base)() != 1000 + i) bad++;
    VirtualFree(base, 0, MEM_RELEASE);
    unsigned char *again = VirtualAlloc(base, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (again == base) same++;
    else if (!again) again = VirtualAlloc(NULL, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    base = again;
  }
  emit_mov_eax_ret(base, 7777);
  prot(base, 4096, PAGE_EXECUTE_READ);
  uint32_t last = ((fn_u32)base)();
  CHECK("free_realloc", !bad && last == 7777 && same > 250, "cycles=300 same_address=%d bad=%d last=%u", same, bad, last);
  t_mix(last);
  VirtualFree(base, 0, MEM_RELEASE);

  PHASE("decommit");
  unsigned char *d = VirtualAlloc(NULL, 65536, MEM_RESERVE, PAGE_NOACCESS);
  bad = 0;
  for (uint32_t i = 0; i < 300; i++) {
    VirtualAlloc(d, 4096, MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    emit_mov_eax_ret(d + 32, i ^ 0x5555);
    if (((fn_u32)(d + 32))() != (i ^ 0x5555)) bad++;
    VirtualFree(d, 4096, MEM_DECOMMIT);
  }
  CHECK("decommit", !bad, "cycles=300 bad=%d", bad);
  VirtualFree(d, 0, MEM_RELEASE);

  PHASE("size0_release");
  bad = 0;
  same = 0;
  unsigned char *r0 = VirtualAlloc(NULL, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
  for (uint32_t i = 0; i < 200; i++) {
    emit_mov_eax_ret(r0 + 4096 + 64, 0x100 + i);
    if (((fn_u32)(r0 + 4096 + 64))() != 0x100 + i) bad++;
    VirtualFree(r0, 0, MEM_RELEASE);
    unsigned char *n = VirtualAlloc(r0, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    if (n == r0) same++;
    else n = VirtualAlloc(NULL, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    r0 = n;
  }
  CHECK("size0_release", !bad && same > 150, "cycles=200 same_address=%d bad=%d", same, bad);
  VirtualFree(r0, 0, MEM_RELEASE);

  PHASE("trace_link");
  // trace k at T+32k: 05 imm32 (add eax,imm32) ; e9 rel32 (jmp next) ; trace 64 = c3 (ret)
  unsigned char *T = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  int next[65];
  for (int k = 0; k < 64; k++) next[k] = k + 1;
  T[64 * 32] = 0xc3;
  for (int k = 0; k < 64; k++) {
    unsigned char *t = T + 32 * k;
    t[0] = 0x05; uint32_t v = (uint32_t)(k * k + 1); memcpy(t + 1, &v, 4);
    t[5] = 0xe9; int32_t rel = (int32_t)(32 * next[k] - (32 * k + 10)); memcpy(t + 6, &rel, 4);
  }
  prot(T, 8192, PAGE_EXECUTE_READ);
  uint64_t rng = 12345;
  bad = 0;
  for (int it = 0; it < 300; it++) {
    // expected: follow the chain from 0
    uint32_t want = 0;
    for (int k = 0; k < 64; k = next[k]) want += (uint32_t)(k * k + 1);
    uint32_t r;
    __asm__ volatile("xor %%eax,%%eax\n call *%1" : "=&a"(r) : "r"(T) : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    if (r != want && !bad++) INFO("trace_link", "first mismatch at relink %d: got=%u want=%u", it, r, want);
    t_mix(r);
    // relink a random trace to a random later one (LuaJIT exit patch: RW, write rel32, RX)
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    int k = (int)((rng >> 33) % 63), tgt = k + 1 + (int)((rng >> 13) % (64 - k));
    next[k] = tgt;
    prot(T, 8192, PAGE_READWRITE);
    int32_t rel = (int32_t)(32 * tgt - (32 * k + 10));
    memcpy(T + 32 * k + 6, &rel, 4);
    prot(T, 8192, PAGE_EXECUTE_READ);
  }
  CHECK("trace_link", !bad, "relinks=300 bad=%d", bad);
  VirtualFree(T, 0, MEM_RELEASE);

  PHASE("rwx_partial");
  unsigned char *q = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
  emit_mov_eax_ret(q, 11);
  bad = 0;
  for (uint32_t i = 0; i < 300; i++) {
    prot(q + 4096, 4096, PAGE_READWRITE);
    emit_mov_eax_ret(q + 4096, i);
    prot(q + 4096, 4096, PAGE_EXECUTE_READ);
    if (((fn_u32)q)() != 11 || ((fn_u32)(q + 4096))() != i) bad++;
  }
  CHECK("rwx_partial", !bad, "cycles=300 bad=%d", bad);
  return t_end();
}
