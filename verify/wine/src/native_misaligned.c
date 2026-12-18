// Native ARM64EC code doing an atomic on a guest pointer that crosses 16 bytes (Wine's ntdll SRW locks, run-once,
// critical sections: casal / ldaddal / swpal / ldar / stlr). x86 takes these at any alignment; ARM64 LSE2 raises an
// alignment fault. The emulator must finish them as FEX does (`FEXCore/Source/Utils/ArchHelpers/Arm64.cpp`
// `HandleUnalignedAccess`, `!IsJIT`); passed on, the guest sees EXCEPTION_DATATYPE_MISALIGNMENT from inside an API
// (Jurassic World Evolution 2 under Armor `e4d79bf`). Each case runs in a child with a VEH that fails it on any
// misalignment exception.
#include "common.h"

static volatile LONG g_misaligned;
static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode == EXCEPTION_DATATYPE_MISALIGNMENT) {
    InterlockedIncrement(&g_misaligned);
    printf("INFO native_misaligned.veh code=%08lx at=%p\n", (unsigned long)e->ExceptionRecord->ExceptionCode,
           e->ExceptionRecord->ExceptionAddress);
    ExitProcess(11);
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

// 64 bytes, 64-aligned: `at(n)` is n bytes in.
static __attribute__((aligned(64))) unsigned char g_buf[256];
static void *at(size_t n) { return g_buf + n; }

static BOOL CALLBACK once_cb(PINIT_ONCE o, void *p, void **ctx) {
  (void)o; (void)ctx;
  ++*(int *)p;
  return TRUE;
}

static DWORD WINAPI srw_worker(void *p) {
  SRWLOCK *l = p;
  for (int i = 0; i < 20000; i++) {
    AcquireSRWLockExclusive(l);
    ++*(volatile long *)at(128);
    ReleaseSRWLockExclusive(l);
  }
  return 0;
}

static int run_case(const char *c) {
  AddVectoredExceptionHandler(1, veh);
  memset(g_buf, 0, sizeof g_buf);
  if (!strcmp(c, "srw_cross16")) {  // 8-byte lock word at 12 mod 16: every casal/ldar crosses 16
    SRWLOCK *l = at(12);
    AcquireSRWLockExclusive(l);
    ReleaseSRWLockExclusive(l);
    AcquireSRWLockShared(l);
    AcquireSRWLockShared(l);
    ReleaseSRWLockShared(l);
    ReleaseSRWLockShared(l);
    if (!TryAcquireSRWLockExclusive(l)) return 11;
    ReleaseSRWLockExclusive(l);
    if (*(uint64_t *)l != 0) return 12;
    HANDLE h[2];
    for (int i = 0; i < 2; i++) h[i] = CreateThread(NULL, 0, srw_worker, l, 0, NULL);
    WaitForMultipleObjects(2, h, TRUE, INFINITE);
    long n = *(volatile long *)at(128);
    t_mix(n);
    return n == 40000 ? 0 : 12;
  }
  if (!strcmp(c, "initonce_cross16")) {  // RtlRunOnceExecuteOnce: casal on an 8-byte word at 12 mod 16
    INIT_ONCE *o = at(44);
    int calls = 0;
    for (int i = 0; i < 3; i++)
      if (!InitOnceExecuteOnce(o, once_cb, &calls, NULL)) return 11;
    return calls == 1 ? 0 : 12;
  }
  if (!strcmp(c, "cs_cross16")) {  // LockCount (+8, 4 bytes) at 14 mod 16: ldaddal/casal cross 16
    CRITICAL_SECTION *cs = at(70);
    InitializeCriticalSection(cs);
    for (int i = 0; i < 3; i++) EnterCriticalSection(cs);
    if (!TryEnterCriticalSection(cs)) return 11;
    for (int i = 0; i < 4; i++) LeaveCriticalSection(cs);
    LONG lc = cs->LockCount;
    DeleteCriticalSection(cs);
    t_mix((uint64_t)lc);
    return lc == -1 ? 0 : 12;
  }
  return 9;
}

int main(int argc, char **argv) {
  if (argc >= 3 && !strcmp(argv[1], "child")) {
    t_child_init("native_misaligned");
    T_SUB = 1;
    int rc = run_case(argv[2]);
    return g_misaligned ? 11 : rc;
  }
  t_begin("native_misaligned", 60000);
  static const char *const cases[] = {"srw_cross16", "initonce_cross16", "cs_cross16"};
  t_run_cases(cases, sizeof cases / sizeof *cases, 20000);
  return t_end();
}
