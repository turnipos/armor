// suspendctx: SuspendThread / GetThreadContext / SetThreadContext against threads in every interesting state
// (spec §5.5, R1 suspend/flush hangs; §8 suspend_in_handler.c + vehblock.c). Any hang → watchdog HANG.
// Each phase runs in its own child process (one hang can't hide the others; the child's HANG line names the call).
//   susp_hot, susp_fault, susp_protect, susp_ec : one worker each (pure-register hot loop / AV+VEH loop /
//                 VirtualProtect storm executing its page / x64<->EC calls); 750 suspend + GetThreadContext +
//                 resume; contexts must be sane (Rip != 0, Rsp in the thread's stack) and the worker's checks hold
//   setctx      : a register-only spin loop (no memory, no calls) is suspended and SetThreadContext changes rbx,
//                 which makes it exit; repeated 200 times (state at the poll point must be writable)
//   smc_suspend : a thread rewriting + calling RWX code (write fault per store) is suspended 2 000 times
//   vehblock    : thread A holds a critical section and waits; B faults, its VEH waits on that lock; main
//                 suspends A, then GetThreadContext(B) must return (B is inside Wine's dispatcher, not simulating)
//   mxcsr_keep  : a thread with MXCSR FTZ|DAZ|RZ (yielding each loop) is suspended + Get/SetThreadContext 500
//                 times; GetThreadContext must report its MXCSR control bits and the thread's MXCSR must stay
#include "common.h"

typedef struct { uintptr_t lo, hi; } stack_t2;
static stack_t2 stk[8];
static void note_stack(int i) {
  unsigned char *teb = (unsigned char *)NtCurrentTeb();
  stk[i].hi = *(uintptr_t *)(teb + 0x8);
  stk[i].lo = *(uintptr_t *)(teb + 0x1478);
}

static volatile LONG stop;
static volatile LONG64 iters[8], bad[8];

static DWORD WINAPI w_hot(void *p) {
  note_stack(0);
  uint64_t x = 88172645463325252ull, s = 0;
  while (!stop) { for (int i = 0; i < 1000; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; s += x; } iters[0]++; }
  return (DWORD)s;
}

static LONG CALLBACK av_veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || e->ContextRecord->Rcx != 0) return EXCEPTION_CONTINUE_SEARCH;
  e->ContextRecord->Rax = 42;
  e->ContextRecord->Rip += 3;
  return EXCEPTION_CONTINUE_EXECUTION;
}
static DWORD WINAPI w_fault(void *p) {
  note_stack(1);
  while (!stop) {
    uint64_t a = 0;
    __asm__ volatile(".byte 0x89, 0x41, 0x00" : "+a"(a) : "c"(0) : "memory");
    if (a != 42) bad[1]++;
    iters[1]++;
  }
  return 0;
}

static DWORD WINAPI w_protect(void *p) {
  note_stack(2);
  unsigned char *c = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  DWORD old;
  for (uint32_t i = 0; !stop; i++) {
    VirtualProtect(c, 4096, PAGE_READWRITE, &old);
    emit_mov_eax_ret(c, i);
    VirtualProtect(c, 4096, PAGE_EXECUTE_READ, &old);
    if (((fn_u32)c)() != i) bad[2]++;
    iters[2]++;
  }
  return 0;
}

static int cmpint(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static DWORD WINAPI w_ec(void *p) {
  note_stack(3);
  int v[32];
  while (!stop) {
    for (int i = 0; i < 32; i++) v[i] = 31 - i;
    qsort(v, 32, sizeof *v, cmpint);
    if (v[0] != 0 || v[31] != 31) bad[3]++;
    if (GetCurrentThreadId() == 0) bad[3]++;
    iters[3]++;
  }
  return 0;
}

// rbx-only spin; sets spin_started, then loops until rbx != 0 and returns it
volatile LONG spin_started;
__asm__(".globl reg_spin\nreg_spin:\n  push %rbx\n  xor %ebx,%ebx\n  movl $1,spin_started(%rip)\n"
        "1:\n  test %rbx,%rbx\n  jz 1b\n  mov %rbx,%rax\n  pop %rbx\n  ret\n");
extern uint64_t reg_spin(void);
static volatile uint64_t spin_result;
static DWORD WINAPI w_spin(void *p) { spin_result = reg_spin(); return 0; }

static unsigned char *smc_code;
static DWORD WINAPI w_smc(void *p) {
  note_stack(4);
  for (uint32_t i = 0; !stop; i++) {
    emit_mov_eax_ret(smc_code, i);
    if (((fn_u32)smc_code)() != i) bad[4]++;
    iters[4]++;
  }
  return 0;
}

static CRITICAL_SECTION cs;
static volatile LONG a_has_lock, a_release, b_in_veh, b_done;
// A holds the lock and waits in a syscall (a pure spin can't be suspended under FEX at all: see susp_hot)
static HANDLE a_go;
static DWORD WINAPI vb_a(void *p) {
  EnterCriticalSection(&cs);
  a_has_lock = 1;
  WaitForSingleObject(a_go, INFINITE);
  LeaveCriticalSection(&cs);
  return 0;
}
static LONG CALLBACK vb_veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || e->ContextRecord->Rcx != 0x77) return EXCEPTION_CONTINUE_SEARCH;
  b_in_veh = 1;
  EnterCriticalSection(&cs);
  LeaveCriticalSection(&cs);
  e->ContextRecord->Rip += 3;
  return EXCEPTION_CONTINUE_EXECUTION;
}
static DWORD WINAPI vb_b(void *p) {
  __asm__ volatile(".byte 0x89, 0x41, 0x00" ::"c"(0x77), "a"(0) : "memory");
  b_done = 1;
  return 0;
}

static volatile LONG mx_bad;
static DWORD WINAPI w_mxcsr(void *p) {
  unsigned m = 0xffc0;  // FTZ | RZ | DAZ | all masks
  __asm__ volatile("ldmxcsr %0" ::"m"(m));
  while (!stop) {
    unsigned now;
    __asm__ volatile("stmxcsr %0" : "=m"(now));
    if ((now & 0xffc0) != 0xffc0) { mx_bad++; __asm__ volatile("ldmxcsr %0" ::"m"(m)); }
    iters[5]++;
    SwitchToThread();  // a suspend point (pure loops can't be suspended under FEX: see susp_hot)
  }
  return 0;
}

static int susp(int i) {
  static const char *nm[4] = {"susp_hot", "susp_fault", "susp_protect", "susp_ec"};
  LPTHREAD_START_ROUTINE fns[4] = {w_hot, w_fault, w_protect, w_ec};
  void *vh = AddVectoredExceptionHandler(1, av_veh);
  HANDLE h = CreateThread(NULL, 0, fns[i], NULL, 0, NULL);
  while (!iters[i]) Sleep(1);
  int ctx_bad = 0, ctx_ok = 0;
  char why[160] = "";
  for (int n = 0; n < 750; n++) {
    T_STEP = n;
    PHASE("SuspendThread");
    if (SuspendThread(h) == (DWORD)-1) { ctx_bad++; continue; }
    PHASE("GetThreadContext");
    CONTEXT c = {.ContextFlags = CONTEXT_FULL};
    BOOL ok = GetThreadContext(h, &c);
    PHASE("ResumeThread");
    ResumeThread(h);
    if (!ok || !c.Rip || c.Rsp < stk[i].lo || c.Rsp > stk[i].hi) {
      if (!ctx_bad) snprintf(why, sizeof why, " first: ok=%d rip=%#llx rsp=%#llx stack=[%#llx,%#llx]", ok,
                             (unsigned long long)c.Rip, (unsigned long long)c.Rsp, (unsigned long long)stk[i].lo,
                             (unsigned long long)stk[i].hi);
      ctx_bad++;
    } else ctx_ok++;
    if (n % 8 == 0) Sleep(1);
  }
  PHASE("join");
  stop = 1;
  WaitForSingleObject(h, INFINITE);
  RemoveVectoredExceptionHandler(vh);
  CHECK(nm[i], ctx_bad == 0 && !bad[i] && iters[i], "ok=%d bad_ctx=%d iters=%lld worker_bad=%lld%s", ctx_ok, ctx_bad,
        (long long)iters[i], (long long)bad[i], why);
  return t_end();
}

static int setctx(void) {
  int set_ok = 0;
  for (int n = 0; n < 200; n++) {
    spin_result = 0;
    spin_started = 0;
    HANDLE t = CreateThread(NULL, 0, w_spin, NULL, 0, NULL);
    while (!spin_started) Sleep(0);
    Sleep(n % 3);
    T_STEP = n;
    PHASE("SuspendThread");
    SuspendThread(t);
    CONTEXT c = {.ContextFlags = CONTEXT_FULL};
    PHASE("GetThreadContext");
    GetThreadContext(t, &c);
    PHASE("SetThreadContext");
    c.Rbx = 0x1000 + n;
    SetThreadContext(t, &c);
    PHASE("ResumeThread+wait");
    ResumeThread(t);
    if (WaitForSingleObject(t, 5000) == WAIT_OBJECT_0 && spin_result == (uint64_t)(0x1000 + n)) set_ok++;
    else break;  // the thread still spins; TerminateThread on it is its own question, don't mix it in
    CloseHandle(t);
  }
  CHECK("setctx", set_ok == 200, "ok=%d/200", set_ok);
  t_mix(set_ok);
  return t_end();
}

static int smc_suspend(void) {
  PHASE("smc_suspend");
  stop = 0;
  smc_code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  HANDLE s = CreateThread(NULL, 0, w_smc, NULL, 0, NULL);
  Sleep(20);
  int sbad = 0;
  for (int n = 0; n < 2000; n++) {
    if (SuspendThread(s) == (DWORD)-1) sbad++;
    CONTEXT c = {.ContextFlags = CONTEXT_FULL};
    if (!GetThreadContext(s, &c) || !c.Rip) sbad++;
    ResumeThread(s);
  }
  stop = 1;
  WaitForSingleObject(s, INFINITE);
  CHECK("smc_suspend", sbad == 0 && bad[4] == 0 && iters[4] > 0, "bad_ctx=%d iters=%lld wrong=%lld", sbad,
        (long long)iters[4], (long long)bad[4]);

  return t_end();
}

static int vehblock(void) {
  PHASE("vehblock");
  InitializeCriticalSection(&cs);
  void *vh = AddVectoredExceptionHandler(1, vb_veh);
  int vb_ok = 0;
  for (int n = 0; n < 20; n++) {
    a_has_lock = a_release = b_in_veh = b_done = 0;
    T_STEP = n;
    PHASE("vehblock:setup");
    a_go = CreateEventA(NULL, FALSE, FALSE, NULL);
    HANDLE ta = CreateThread(NULL, 0, vb_a, NULL, 0, NULL);
    while (!a_has_lock) Sleep(0);
    HANDLE tb = CreateThread(NULL, 0, vb_b, NULL, 0, NULL);
    while (!b_in_veh) Sleep(0);
    Sleep(5);
    PHASE("vehblock:SuspendThread(A)");
    SuspendThread(ta);
    CONTEXT c = {.ContextFlags = CONTEXT_FULL};
    BOOL ok1 = GetThreadContext(ta, &c);
    PHASE("vehblock:SuspendThread(B in VEH)");
    SuspendThread(tb);
    CONTEXT cb = {.ContextFlags = CONTEXT_FULL};
    PHASE("vehblock:GetThreadContext(B in VEH)");
    BOOL ok2 = GetThreadContext(tb, &cb);
    ResumeThread(tb);
    PHASE("vehblock:release");
    SetEvent(a_go);
    ResumeThread(ta);
    WaitForSingleObject(ta, INFINITE);
    WaitForSingleObject(tb, INFINITE);
    if (ok1 && ok2 && b_done) vb_ok++;
    CloseHandle(ta);
    CloseHandle(tb);
  }
  RemoveVectoredExceptionHandler(vh);
  CHECK("vehblock", vb_ok == 20, "ok=%d/20", vb_ok);

  return t_end();
}

static int mxcsr_keep(void) {
  PHASE("mxcsr_keep");
  stop = 0;
  HANDLE m = CreateThread(NULL, 0, w_mxcsr, NULL, 0, NULL);
  Sleep(20);
  int mxs = 0;
  uint64_t mx_seen = 0;
  for (int n = 0; n < 500; n++) {
    T_STEP = n;
    PHASE("mxcsr_keep:SuspendThread");
    SuspendThread(m);
    CONTEXT c = {.ContextFlags = CONTEXT_FULL | CONTEXT_FLOATING_POINT};
    if (GetThreadContext(m, &c) && (c.MxCsr & 0xffc0) == 0xffc0) mxs++;
    else if (!mx_seen) mx_seen = c.MxCsr | (uint64_t)c.FltSave.MxCsr << 32 | 1ull << 63;
    if (n % 2) SetThreadContext(m, &c);
    ResumeThread(m);
  }
  stop = 1;
  WaitForSingleObject(m, INFINITE);
  CHECK("mxcsr_keep", mx_bad == 0 && mxs == 500, "thread_saw_change=%ld context_had_ffc0=%d/500 first_other: MxCsr=%#x FltSave.MxCsr=%#x", (long)mx_bad, mxs,
        (unsigned)(mx_seen & 0xffffffff), (unsigned)((mx_seen >> 32) & 0x7fffffff));
  return t_end();
}

int main(int argc, char **argv) {
  static const char *phases[] = {"susp_hot", "susp_fault", "susp_protect", "susp_ec", "setctx", "smc_suspend", "vehblock", "mxcsr_keep"};
  if (argc == 3 && !strcmp(argv[1], "child")) {
    t_begin("suspendctx", 50000);
    T_SUB = 1;
    const char *p = argv[2];
    for (int i = 0; i < 4; i++) if (!strcmp(p, phases[i])) return susp(i);
    if (!strcmp(p, "setctx")) return setctx();
    if (!strcmp(p, "smc_suspend")) return smc_suspend();
    if (!strcmp(p, "vehblock")) return vehblock();
    if (!strcmp(p, "mxcsr_keep")) return mxcsr_keep();
    return 8;
  }
  t_begin("suspendctx", 600000);
  int hung = 0, died = 0, failed = 0;
  for (size_t i = 0; i < sizeof phases / sizeof *phases; i++) {
    char a[64];
    snprintf(a, sizeof a, "child %s", phases[i]);
    PHASE(phases[i]);
    DWORD rc = t_child(a, 60000);  // child prints its own PASS/FAIL or HANG line
    if (rc == 3 || rc == 0x103) hung++, printf("INFO suspendctx.%s child HANG (exit %#lx)\n", phases[i], (unsigned long)rc);
    else if (rc == 1) failed++;
    else if (rc != 0) died++, printf("FAIL suspendctx.%s child died exit=%#lx\n", phases[i], (unsigned long)rc);
    if (rc != 0) T_FAIL++; else T_PASS++;
    t_mix(rc);
  }
  INFO("summary", "phases=%d hung=%d failed=%d died=%d", (int)(sizeof phases / sizeof *phases), hung, failed, died);
  return t_end();
}
