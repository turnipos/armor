// ntcontinue_cache: paths where the emulator resumes translated code with NtContinue (spec §8 "EC cache", R1·1).
//   smc_rewrite  : rewrite + call a function in RWX memory, no FlushInstructionCache (write fault → resume)
//   smc_inline   : a function that stores into its own next instruction (inline SMC, §4.2 step 4)
//   ras_deep     : recursion 50 000 deep, far past a 64 KiB return-address stack
//   ras_mismatch : call/pop, push+ret, return-address edits (RAS tag misses)
//   ras_longjmp  : __builtin_longjmp out of deep recursion, 2 000 times (stale RAS entries)
//   misaligned   : lock xadd / loads / stores at addr%16 == 1 and across 16 B (FEX: SIGBUS backpatch + resume)
//   veh_resume   : 20 000 AVs, VEH edits rax/rip and continues
//   late_window  : 2 000 Suspend/GetThreadContext/Resume against a thread doing x64<->EC calls
#include "common.h"

// --- RAS mismatch helper: returns 4 if every return lands where x86 says.
__asm__(".globl ras_mix\nras_mix:\n"
        "  xor %eax,%eax\n"
        "  call 1f\n"
        "1: pop %rcx\n"
        "  inc %eax\n"
        "  lea 2f(%rip),%rcx\n"
        "  push %rcx\n"
        "  ret\n"                 // ret with no matching call
        "2: inc %eax\n"
        "  call 3f\n"
        "  .byte 0xeb, 0xfe\n"    // jmp $ : a predicted return lands here and spins (watchdog → HANG)
        "  inc %eax\n"
        "  ret\n"
        "3: addq $2,(%rsp)\n"     // skip the 2-byte jmp $
        "  inc %eax\n"
        "  ret\n");
extern uint32_t ras_mix(void);

static volatile uint64_t sink;
__attribute__((noinline)) static uint64_t rec(uint64_t n) {
  if (!n) return 0;
  uint64_t r = rec(n - 1);
  __asm__ volatile("" ::: "memory");
  return r * 31 + n;
}

// Minimal setjmp/longjmp with no unwinding (mingw's longjmp unwinds through SEH; we want stale RAS entries).
__asm__(".globl my_setjmp\nmy_setjmp:\n"
        "  mov (%rsp),%rax\n  mov %rax,0(%rcx)\n  lea 8(%rsp),%rax\n  mov %rax,8(%rcx)\n"
        "  mov %rbx,16(%rcx)\n  mov %rbp,24(%rcx)\n  mov %rsi,32(%rcx)\n  mov %rdi,40(%rcx)\n"
        "  mov %r12,48(%rcx)\n  mov %r13,56(%rcx)\n  mov %r14,64(%rcx)\n  mov %r15,72(%rcx)\n"
        "  xor %eax,%eax\n  ret\n"
        ".globl my_longjmp\nmy_longjmp:\n"
        "  mov 16(%rcx),%rbx\n  mov 24(%rcx),%rbp\n  mov 32(%rcx),%rsi\n  mov 40(%rcx),%rdi\n"
        "  mov 48(%rcx),%r12\n  mov 56(%rcx),%r13\n  mov 64(%rcx),%r14\n  mov 72(%rcx),%r15\n"
        "  mov 8(%rcx),%rsp\n  mov $1,%eax\n  jmp *0(%rcx)\n");
extern int __attribute__((returns_twice)) my_setjmp(void *);
extern void __attribute__((noreturn)) my_longjmp(void *);
static uint64_t jb[10];
__attribute__((noinline)) static void rec_jump(int n) {
  if (!n) my_longjmp(jb);
  rec_jump(n - 1);
  sink++;
}

static DWORD WINAPI deep_thread(void *p) {
  uint64_t ref = 0;
  for (uint64_t i = 1; i <= 50000; i++) ref = ref * 31 + i;
  uint64_t got = rec(50000);
  CHECK("ras_deep", got == ref, "depth=50000 got=%016llx", (unsigned long long)got);
  t_mix(got);
  int bad = 0;
  for (int i = 0; i < 100000; i++) if (ras_mix() != 4) bad++;
  CHECK("ras_mismatch", bad == 0, "iters=100000 bad=%d", bad);
  volatile int jumps = 0;
  for (volatile int i = 0; i < 2000; i++) {
    if (my_setjmp(jb) == 0) rec_jump(100 + i % 50);
    else jumps++;
    if (rec(10) != 0) {}  // reuse the stale stack region with fresh calls
  }
  CHECK("ras_longjmp", jumps == 2000, "jumps=%d", jumps);
  return 0;
}

static volatile LONG veh_hits;
static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
  if (e->ContextRecord->Rcx != 0) return EXCEPTION_CONTINUE_SEARCH;
  veh_hits++;
  e->ContextRecord->Rax += 7;
  e->ContextRecord->Rip += 3;  // mov %eax,0x0(%rcx) = 89 41 00
  return EXCEPTION_CONTINUE_EXECUTION;
}

static volatile LONG stop_worker;
static volatile LONG64 worker_iters, worker_bad;
static int cmpint(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static DWORD WINAPI worker(void *p) {
  DWORD tid = GetCurrentThreadId();
  int v[16];
  while (!stop_worker) {
    if (GetCurrentThreadId() != tid) worker_bad++;
    for (int i = 0; i < 16; i++) v[i] = 15 - i;
    qsort(v, 16, sizeof *v, cmpint);
    if (v[0] != 0 || v[15] != 15) worker_bad++;
    worker_iters++;
  }
  return 0;
}

int main(void) {
  t_begin("ntcontinue_cache", 120000);

  PHASE("smc_rewrite");
  unsigned char *code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  uint64_t s = 0;
  for (uint32_t i = 0; i < 2000; i++) { emit_mov_eax_ret(code, i * 3 + 1); s += ((fn_u32)code)(); }
  CHECK("smc_rewrite", s == 2000ull * 1999 / 2 * 3 + 2000, "sum=%llu", (unsigned long long)s);
  t_mix(s);

  PHASE("smc_inline");
  // mov %cl,1(%rip)   (88 0d 01 00 00 00) ; mov $0x12345600,%eax (b8 00 56 34 12) ; ret
  unsigned char *f = code + 256;
  static const unsigned char inl[] = {0x88, 0x0d, 0x01, 0, 0, 0, 0xb8, 0x00, 0x56, 0x34, 0x12, 0xc3};
  memcpy(f, inl, sizeof inl);
  int bad = 0;
  for (uint64_t i = 0; i < 1000; i++) {
    uint32_t r = ((uint32_t(*)(uint64_t))f)(i);
    if (r != (0x12345600u | (uint32_t)(i & 0xff))) bad++;
    t_mix(r);
  }
  CHECK("smc_inline", bad == 0, "iters=1000 bad=%d", bad);

  PHASE("ras");
  HANDLE h = CreateThread(NULL, 16 << 20, deep_thread, NULL, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
  WaitForSingleObject(h, INFINITE);
  CloseHandle(h);

  PHASE("misaligned");
  static __attribute__((aligned(64))) unsigned char buf[128];
  memset(buf, 0, sizeof buf);
  uint64_t *p1 = (uint64_t *)(buf + 1);    // addr%16 == 1, inside one 16 B window
  uint64_t *p15 = (uint64_t *)(buf + 13);  // crosses 16 B (13..20)
  for (uint64_t i = 1; i <= 10000; i++) {
    uint64_t add = i;
    __asm__ volatile("lock xaddq %0,%1" : "+r"(add), "+m"(*p1)::"memory");
    __asm__ volatile("movq %1,%0" : "=m"(*p15) : "r"(*p1 ^ i) : "memory");
  }
  uint64_t want1 = 10000ull * 10001 / 2;
  CHECK("misaligned", *p1 == want1 && *p15 == (want1 ^ 10000), "p1=%llu p15=%llx", (unsigned long long)*p1,
        (unsigned long long)*p15);
  t_mix(*p1);

  PHASE("veh_resume");
  void *vh = AddVectoredExceptionHandler(1, veh);
  uint64_t acc = 0;
  for (uint64_t i = 0; i < 20000; i++) {
    uint64_t a = i;
    __asm__ volatile(".byte 0x89, 0x41, 0x00" : "+a"(a) : "c"(0) : "memory");
    acc += a;
  }
  RemoveVectoredExceptionHandler(vh);
  CHECK("veh_resume", veh_hits == 20000 && acc == 20000ull * 19999 / 2 + 7 * 20000, "hits=%ld acc=%llu",
        (long)veh_hits, (unsigned long long)acc);
  t_mix(acc);

  PHASE("late_window");
  DWORD wtid;
  HANDLE w = CreateThread(NULL, 0, worker, NULL, 0, &wtid);
  NT_TIB *tib = NULL;
  int ctx_bad = 0, ok_ctx = 0;
  Sleep(20);
  for (int i = 0; i < 2000; i++) {
    if (SuspendThread(w) == (DWORD)-1) { ctx_bad++; continue; }
    CONTEXT c = {.ContextFlags = CONTEXT_FULL};
    if (!GetThreadContext(w, &c)) ctx_bad++;
    else if (c.Rip == 0 || c.Rsp == 0 || (c.Rsp & 7)) ctx_bad++;
    else ok_ctx++;
    ResumeThread(w);
    if (i % 64 == 0) Sleep(0);
  }
  (void)tib;
  stop_worker = 1;
  WaitForSingleObject(w, INFINITE);
  CloseHandle(w);
  CHECK("late_window", ctx_bad == 0 && worker_bad == 0 && worker_iters > 0, "suspends=2000 ok=%d bad_ctx=%d iters=%lld bad=%lld",
        ok_ctx, ctx_bad, (long long)worker_iters, (long long)worker_bad);

  return t_end();
}
