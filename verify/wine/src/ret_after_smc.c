// ret_after_smc: code after a call site is rewritten by the callee; the return must run the new bytes
// (spec §3.4 RAS, §8 Lookups "ret_after_smc.c"; R1·7).
//   callee_patch  : A = call C ; mov eax,imm32 ; ret. C rewrites A's imm32. 2 000 rounds, new value each time
//   callee_jmp    : C replaces A's tail with a jmp to a different tail (structure change, not just an imm)
//   deep_patch    : 8-deep call chain; the innermost callee patches every caller's tail
//   other_thread  : another thread patches A's tail while A's callee waits on an event
#include "common.h"

static unsigned char *page;
static volatile uint32_t next_val;

// A = sub $0x28,%rsp ; mov rax,<C> ; call rax ; add $0x28,%rsp ; mov eax,imm32 ; ret   (imm32 at +21)
#define A_IMM 21
#define A_TAIL 20
static void patch_imm(void) { memcpy(page + A_IMM, (const void *)&next_val, 4); }
static unsigned char *alt_tail;
static void patch_jmp(void) {  // replace "b8 imm32" with "e9 rel32" to alt_tail
  int32_t rel = (int32_t)(alt_tail - (page + A_TAIL + 5));
  page[A_TAIL] = 0xe9;
  memcpy(page + A_IMM, &rel, 4);
}
static void emit_A(unsigned char *a, void (*callee)(void), uint32_t imm) {
  a[0] = 0x48; a[1] = 0x83; a[2] = 0xec; a[3] = 0x28;      // sub $0x28,%rsp (shadow space, keeps alignment)
  a[4] = 0x48; a[5] = 0xb8; memcpy(a + 6, &callee, 8);     // mov rax, imm64
  a[14] = 0xff; a[15] = 0xd0;                              // call rax
  a[16] = 0x48; a[17] = 0x83; a[18] = 0xc4; a[19] = 0x28;  // add $0x28,%rsp
  a[20] = 0xb8; memcpy(a + 21, &imm, 4);                    // mov eax, imm32
  a[25] = 0xc3;                                             // ret
}

static unsigned char *chain[8];
static void inner_patch(void) {
  for (int i = 0; i < 8; i++) memcpy(chain[i] + A_IMM, (const void *)&next_val, 4);
}

static HANDLE ev_in, ev_go;
static void wait_patch(void) { SetEvent(ev_in); WaitForSingleObject(ev_go, INFINITE); }
static DWORD WINAPI patcher(void *p) {
  for (int i = 0; i < 300; i++) {
    WaitForSingleObject(ev_in, INFINITE);
    uint32_t v = 0x9000 + i;
    memcpy(page + A_IMM, &v, 4);
    SetEvent(ev_go);
  }
  return 0;
}

// call generated code with an aligned stack + shadow space
static uint32_t callgen(void *f) {
  uint32_t r;
  __asm__ volatile("sub $0x28,%%rsp\n call *%1\n add $0x28,%%rsp" : "=&a"(r) : "r"(f) : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
  return r;
}

int main(void) {
  t_begin("ret_after_smc", 120000);
  page = t_alloc(8192, PAGE_EXECUTE_READWRITE);

  PHASE("callee_patch");
  emit_A(page, patch_imm, 0);
  int bad = 0;
  for (uint32_t i = 1; i <= 2000; i++) {
    next_val = i * 7;
    uint32_t r = callgen(page);
    if (r != i * 7) bad++;
    t_mix(r);
  }
  CHECK("callee_patch", !bad, "rounds=2000 bad=%d", bad);

  PHASE("callee_jmp");
  alt_tail = page + 4096;
  emit_mov_eax_ret(alt_tail, 0xa17);
  bad = 0;
  for (int i = 0; i < 500; i++) {
    emit_A(page, patch_jmp, 1);
    uint32_t r = callgen(page);
    if (r != 0xa17) bad++;
  }
  CHECK("callee_jmp", !bad, "rounds=500 bad=%d", bad);

  PHASE("deep_patch");
  // chain[i] = mov rax, chain[i+1] (or inner_patch) ; call rax ; mov eax, imm ; ret
  for (int i = 0; i < 8; i++) chain[i] = page + 1024 + 32 * i;
  for (int i = 7; i >= 0; i--) emit_A(chain[i], i == 7 ? inner_patch : (void (*)(void))chain[i + 1], 0);
  bad = 0;
  for (uint32_t i = 1; i <= 500; i++) {
    next_val = 0x100 + i;
    if (callgen(chain[0]) != 0x100 + i) bad++;
  }
  CHECK("deep_patch", !bad, "rounds=500 bad=%d", bad);

  PHASE("other_thread");
  emit_A(page, wait_patch, 0);
  ev_in = CreateEventA(NULL, FALSE, FALSE, NULL);
  ev_go = CreateEventA(NULL, FALSE, FALSE, NULL);
  HANDLE t = CreateThread(NULL, 0, patcher, NULL, 0, NULL);
  bad = 0;
  for (int i = 0; i < 300; i++) if (callgen(page) != (uint32_t)(0x9000 + i)) bad++;
  WaitForSingleObject(t, INFINITE);
  CHECK("other_thread", !bad, "rounds=300 bad=%d", bad);
  return t_end();
}
