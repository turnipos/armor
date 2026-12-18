// guard_code: PAGE_GUARD on code and data pages touched by code (spec §5.8 PAGE_GUARD, R1·12; §8 vehguard.c).
// Layout: 2 RWX pages P: g() at +0 and h() ending exactly at the end of page 1. Block Q: f() = 16 NOPs at the end
// of page 1 falling through into page 2 (mov eax,5; ret). Each case runs in a child.
//   no_readahead   : guard on page 2, call g() and h(): no exception (no fetch past ret / page end)
//   fallthrough    : guard on page 2, call f(): one STATUS_GUARD_PAGE_VIOLATION at Rip = page 2 start; continue
//                    re-executes and f() returns 5; a second call raises nothing (guard is one-shot)
//   straddle       : a 5-byte mov eax,imm32 starts 3 bytes before page 2: guard fault reported at the
//                    instruction start (Rip = page2-3), info[1] in page 2; continue → returns the imm
//   data_read      : a load from a guarded data page: fault at that instruction, then the read succeeds
//   data_read_folded : same, but the base register is written by the instruction just before the load
//                    (mov %rcx,%rax ; mov 8(%rax),%rax): the context's rax must already hold the new base
//   fxrstor        : fxrstor from a guarded page (a helper-style instruction): fault at its Rip, then succeeds
//   rep_movsb      : rep movsb whose source crosses into a guarded page: fault, continue, copy completes
//   added_after    : f() already translated (guard-free), then guard added on page 2: the next call must fault
#include "common.h"

static volatile LONG hits;
static volatile ULONG_PTR seen_rip, seen_info0, seen_info1;
static volatile DWORD seen_code;
static volatile ULONG_PTR seen_rax, seen_rcx;
static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != STATUS_GUARD_PAGE_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
  hits++;
  seen_code = e->ExceptionRecord->ExceptionCode;
  seen_rip = e->ContextRecord->Rip;
  seen_info0 = e->ExceptionRecord->ExceptionInformation[0];
  seen_info1 = e->ExceptionRecord->ExceptionInformation[1];
  seen_rax = e->ContextRecord->Rax;
  seen_rcx = e->ContextRecord->Rcx;
  return EXCEPTION_CONTINUE_EXECUTION;  // guard already cleared by the system: the instruction re-executes
}

static unsigned char *P;
static DWORD old;
static void guard2(void) { VirtualProtect(P + 4096, 4096, PAGE_EXECUTE_READWRITE | PAGE_GUARD, &old); }
// guarded loads: plain (base rdx) and "folded" (mov %rcx,%rax ; mov 8(%rax),%rax — the base is written by the
// instruction right before the faulting one)
__asm__(".globl gl_plain\ngl_plain:\n  mov %rcx,%rdx\n  mov 8(%rdx),%rax\n  ret\n"
        ".globl gl_folded\ngl_folded:\n  mov %rcx,%rax\n  mov 8(%rax),%rax\n  ret\n");
extern uint64_t gl_plain(void *), gl_folded(void *);

static int report(const char *cs, int ok, const char *fmt_extra) {
  printf("INFO guard_code.%s hits=%ld code=%#lx rip=%#llx info=%llu/%#llx %s\n", cs, (long)hits, (unsigned long)seen_code,
         (unsigned long long)seen_rip, (unsigned long long)seen_info0, (unsigned long long)seen_info1, fmt_extra);
  return ok ? 0 : 11;
}

static int child(const char *cs) {
  t_child_init("guard_code");
  AddVectoredExceptionHandler(1, veh);
  // P: page 1 = g at +0 and h ending at the page end; page 2 guarded in no_readahead
  P = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
  if (!P) return 9;
  emit_mov_eax_ret(P, 9);
  emit_mov_eax_ret(P + 4096 - 6, 7);
  char extra[96] = "";
  if (!strcmp(cs, "no_readahead")) {
    guard2();
    uint32_t a = ((fn_u32)P)(), b = ((fn_u32)(P + 4096 - 6))();
    snprintf(extra, sizeof extra, "g=%u h=%u", a, b);
    return report(cs, hits == 0 && a == 9 && b == 7, extra);
  }
  // fall-through block: Q page 1 ends with 16 NOPs, page 2 starts with mov eax,5; ret
  unsigned char *Q = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
  memset(Q + 4096 - 16, 0x90, 16);
  emit_mov_eax_ret(Q + 4096, 5);
  if (!strcmp(cs, "fallthrough")) {
    VirtualProtect(Q + 4096, 4096, PAGE_EXECUTE_READWRITE | PAGE_GUARD, &old);
    uint32_t a = ((fn_u32)(Q + 4096 - 16))();
    LONG h1 = hits;
    ULONG_PTR r1 = seen_rip;
    uint32_t b = ((fn_u32)(Q + 4096 - 16))();
    snprintf(extra, sizeof extra, "first=%u second=%u hits_after_second=%ld", a, b, (long)hits);
    return report(cs, h1 == 1 && r1 == (ULONG_PTR)(Q + 4096) && seen_info1 >= (ULONG_PTR)(Q + 4096) && a == 5 && b == 5 && hits == 1, extra);
  }
  if (!strcmp(cs, "added_after")) {
    uint32_t a = ((fn_u32)(Q + 4096 - 16))();  // translate without guard
    VirtualProtect(Q + 4096, 4096, PAGE_EXECUTE_READWRITE | PAGE_GUARD, &old);
    uint32_t b = ((fn_u32)(Q + 4096 - 16))();
    snprintf(extra, sizeof extra, "before=%u after=%u", a, b);
    return report(cs, a == 5 && b == 5 && hits == 1 && seen_rip == (ULONG_PTR)(Q + 4096), extra);
  }
  if (!strcmp(cs, "straddle")) {
    unsigned char *S = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    unsigned char *at = S + 4096 - 3;
    emit_mov_eax_ret(at, 0x5a5a);  // b8 5a 5a 00 00 c3: 3 bytes on page 1, 3 on page 2
    VirtualProtect(S + 4096, 4096, PAGE_EXECUTE_READWRITE | PAGE_GUARD, &old);
    uint32_t a = ((fn_u32)at)();
    snprintf(extra, sizeof extra, "ret=%#x want rip=%p", a, at);
    return report(cs, a == 0x5a5a && hits == 1 && seen_rip == (ULONG_PTR)at && seen_info1 >= (ULONG_PTR)(S + 4096), extra);
  }
  unsigned char *D = VirtualAlloc(NULL, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  for (int i = 0; i < 8192; i++) D[i] = (unsigned char)i;
  if (!strcmp(cs, "data_read") || !strcmp(cs, "data_read_folded")) {
    int folded = !strcmp(cs, "data_read_folded");
    VirtualProtect(D + 4096, 4096, PAGE_READWRITE | PAGE_GUARD, &old);
    uint64_t v = folded ? gl_folded(D + 4096) : gl_plain(D + 4096);
    snprintf(extra, sizeof extra, "value=%#llx%s", (unsigned long long)v,
             folded && seen_rax != seen_rcx ? " (context rax != rcx: stale base register at the fault)" : "");
    return report(cs, hits == 1 && v == 0x0f0e0d0c0b0a0908ull && (!folded || seen_rax == (ULONG_PTR)(D + 4096)), extra);
  }
  if (!strcmp(cs, "fxrstor")) {
    unsigned char *F = D + 4096;  // 16-aligned
    unsigned char save[512] __attribute__((aligned(16)));
    __asm__ volatile("fxsave %0" : "=m"(save));
    memcpy(F, save, 512);
    VirtualProtect(D + 4096, 4096, PAGE_READWRITE | PAGE_GUARD, &old);
    __asm__ volatile("fxrstor (%0)" ::"r"(F) : "memory");
    unsigned mx;
    __asm__ volatile("stmxcsr %0" : "=m"(mx));
    snprintf(extra, sizeof extra, "mxcsr_after=%#x", mx);
    return report(cs, hits == 1 && (mx & 0xffc0) == (*(unsigned *)(save + 24) & 0xffc0), extra);
  }
  if (!strcmp(cs, "rep_movsb")) {
    unsigned char dst[64];
    VirtualProtect(D + 4096, 4096, PAGE_READWRITE | PAGE_GUARD, &old);
    void *s = D + 4096 - 32, *d = dst;
    size_t n = 64;
    __asm__ volatile("rep movsb" : "+S"(s), "+D"(d), "+c"(n)::"memory");
    int ok = 1;
    for (int i = 0; i < 64; i++) ok &= dst[i] == (unsigned char)(4096 - 32 + i);
    snprintf(extra, sizeof extra, "copy_ok=%d rcx_left=%zu", ok, n);
    return report(cs, hits == 1 && ok && n == 0, extra);
  }
  return 8;
}

int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "child")) return child(argv[2]);
  t_begin("guard_code", 200000);
  static const char *cases[] = {"no_readahead", "fallthrough", "added_after", "straddle", "data_read", "data_read_folded", "fxrstor", "rep_movsb"};
  t_run_cases(cases, sizeof cases / sizeof *cases, 20000);
  return t_end();
}
