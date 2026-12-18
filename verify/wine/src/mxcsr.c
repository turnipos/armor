// mxcsr: MXCSR through exception round trips and thread contexts, plus FTZ/DAZ/RC semantics (spec §5b, R1·9, R7).
// Wine carries DAZ in FPCR bit 19 (FZ16) across contexts (UW:81-120); an emulator that drops it loses Unity's
// FTZ|DAZ after every GC suspend or handled exception.
//   veh_roundtrip.<v> : set MXCSR=v, take a handled AV; ContextRecord->MxCsr == v and MXCSR after resume == v
//   veh_set           : the VEH writes a new MXCSR into the context; it must be live after resume
//   setctx            : SetThreadContext with a new MXCSR on a waiting thread; the thread must see it
//   sem_daz/ftz/rc    : DAZ flushes denormal inputs, FTZ flushes denormal results, RC rounds cvtsd2si
#include "common.h"

static unsigned get_mx(void) { unsigned m; __asm__ volatile("stmxcsr %0" : "=m"(m)); return m; }
static void set_mx(unsigned m) { __asm__ volatile("ldmxcsr %0" ::"m"(m)); }
#define MXMASK 0xffc0u  // control bits only (ignore sticky flags)

static volatile unsigned seen_ctx, new_mx;
static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || e->ContextRecord->Rcx != 0) return EXCEPTION_CONTINUE_SEARCH;
  seen_ctx = e->ContextRecord->MxCsr;
  if (new_mx) { e->ContextRecord->MxCsr = new_mx; e->ContextRecord->FltSave.MxCsr = new_mx; }
  e->ContextRecord->Rip += 3;
  return EXCEPTION_CONTINUE_EXECUTION;
}
static void fault(void) { __asm__ volatile(".byte 0x89, 0x41, 0x00" ::"c"(0), "a"(0) : "memory"); }

static HANDLE go, done;
static volatile unsigned thread_mx;
static DWORD WINAPI waiter(void *p) {
  set_mx(0x1f80);
  WaitForSingleObject(go, INFINITE);
  thread_mx = get_mx();
  SetEvent(done);
  return 0;
}

int main(void) {
  t_begin("mxcsr", 60000);
  void *vh = AddVectoredExceptionHandler(1, veh);
  static const unsigned vals[] = {0x1f80, 0x9fc0, 0x1fc0, 0x9f80, 0x3f80, 0x5f80, 0x7f80, 0xffc0};
  static const char *names[] = {"default", "ftz_daz", "daz", "ftz", "rc_down", "rc_up", "rc_zero", "all"};
  PHASE("veh_roundtrip");
  for (int i = 0; i < 8; i++) {
    set_mx(vals[i]);
    new_mx = 0;
    fault();
    unsigned after = get_mx();
    set_mx(0x1f80);
    char nm[48];
    snprintf(nm, sizeof nm, "veh_roundtrip.%s", names[i]);
    CHECK(nm, (seen_ctx & MXMASK) == (vals[i] & MXMASK) && (after & MXMASK) == (vals[i] & MXMASK),
          "set=%#x context=%#x after=%#x", vals[i], seen_ctx, after);
    t_mix(seen_ctx & MXMASK); t_mix(after & MXMASK);
  }

  PHASE("veh_set");
  set_mx(0x1f80);
  new_mx = 0x9fc0;
  fault();
  unsigned after = get_mx();
  set_mx(0x1f80);
  new_mx = 0;
  CHECK("veh_set", (after & MXMASK) == 0x9fc0, "context_write=0x9fc0 after=%#x", after);

  PHASE("setctx");
  go = CreateEventA(NULL, FALSE, FALSE, NULL);
  done = CreateEventA(NULL, FALSE, FALSE, NULL);
  HANDLE t = CreateThread(NULL, 0, waiter, NULL, 0, NULL);
  Sleep(50);
  SuspendThread(t);
  CONTEXT c = {.ContextFlags = CONTEXT_FULL | CONTEXT_FLOATING_POINT};
  GetThreadContext(t, &c);
  c.MxCsr = c.FltSave.MxCsr = 0x7fc0;  // RZ + DAZ
  SetThreadContext(t, &c);
  ResumeThread(t);
  SetEvent(go);
  WaitForSingleObject(done, 5000);
  CHECK("setctx", (thread_mx & MXMASK) == 0x7fc0, "set=0x7fc0 thread_saw=%#x", thread_mx);

  PHASE("semantics");
  volatile float denorm = 1e-40f, one = 1.0f, tiny = 1e-30f, tiny2 = 1e-10f;
  set_mx(0x1fc0);  // DAZ
  float r1 = denorm * one;
  set_mx(0x9f80);  // FTZ
  float r2 = tiny * tiny2;
  set_mx(0x1f80);
  float r3 = denorm * one, r4 = tiny * tiny2;
  CHECK("sem_daz", r1 == 0.0f && r3 != 0.0f, "daz=%g off=%g", r1, r3);
  CHECK("sem_ftz", r2 == 0.0f && r4 != 0.0f, "ftz=%g off=%g", r2, r4);
  static const unsigned rc[4] = {0x1f80, 0x3f80, 0x5f80, 0x7f80};
  static const int want_p[4] = {2, 2, 3, 2}, want_n[4] = {-2, -3, -2, -2};
  int rcbad = 0;
  char got[64] = "";
  for (int i = 0; i < 4; i++) {
    volatile double p = 2.5, n = -2.5;
    int a, b;
    set_mx(rc[i]);
    __asm__ volatile("cvtsd2si %1,%0" : "=r"(a) : "x"(p));
    __asm__ volatile("cvtsd2si %1,%0" : "=r"(b) : "x"(n));
    set_mx(0x1f80);
    if (a != want_p[i] || b != want_n[i]) rcbad++;
    sprintf(got + strlen(got), " %d/%d", a, b);
    t_mix((uint64_t)(uint32_t)a << 32 | (uint32_t)b);
  }
  CHECK("sem_rc", !rcbad, "nearest/down/up/zero of +-2.5:%s", got);
  RemoveVectoredExceptionHandler(vh);
  return t_end();
}
