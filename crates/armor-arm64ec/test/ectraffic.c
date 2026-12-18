// ectraffic: small x64 Windows test for the emulator shim. Each phase does a known number of operations so the shim's
// counters can be read per operation:
//   calls N    : N x64 -> EC calls (kernel32 GetCurrentThreadId, an ARM64EC export in Wine)
//   callback N : N EC -> x64 callbacks (qsort from the EC CRT calling an x64 comparator)
//   threads N  : N CreateThread + join
//   faults N   : N access violations recovered by a vectored handler (skips the faulting 3-byte store)
//   smc N      : N rewrites of a tiny x64 function in RWX memory, each followed by a call
// Prints "ectraffic <phase> n=N result=X" per phase; exit 0 when every phase checks out.
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile LONG faults_seen;
static LONG CALLBACK on_fault(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
  faults_seen++;
  e->ContextRecord->Rip += 3;  // the faulting instruction: mov %eax,(%rcx) is 2 bytes; we emit a 3-byte form below
  return EXCEPTION_CONTINUE_EXECUTION;
}

static DWORD WINAPI worker(void *p) { return (DWORD)(ULONG_PTR)p + 1; }

static int cmp(const void *a, const void *b) {
  int x = *(const int *)a, y = *(const int *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv) {
  long n = argc > 1 ? atol(argv[1]) : 1000;
  int ok = 1;
  setvbuf(stdout, NULL, _IONBF, 0);

  // x64 -> EC
  DWORD acc = 0;
  for (long i = 0; i < n; i++) acc += GetCurrentThreadId() & 1;
  printf("ectraffic calls n=%ld result=%lu\n", n, (unsigned long)acc);

  // EC -> x64: qsort of 64 ints calls cmp ~ a few hundred times; count them
  int v[64];
  long rounds = n / 100 > 0 ? n / 100 : 1;
  for (long r = 0; r < rounds; r++) {
    for (int i = 0; i < 64; i++) v[i] = (int)((i * 7919 + r) % 64);
    qsort(v, 64, sizeof *v, cmp);
    for (int i = 1; i < 64; i++) if (v[i - 1] > v[i]) ok = 0;
  }
  printf("ectraffic callback n=%ld result=%s\n", rounds, ok ? "sorted" : "BAD");

  // threads
  long tn = n / 10 > 0 ? n / 10 : 1, tsum = 0;
  for (long i = 0; i < tn; i++) {
    HANDLE h = CreateThread(NULL, 0, worker, (void *)(ULONG_PTR)i, 0, NULL);
    WaitForSingleObject(h, INFINITE);
    DWORD rc; GetExitCodeThread(h, &rc); tsum += rc; CloseHandle(h);
  }
  if (tsum != tn * (tn - 1) / 2 + tn) ok = 0;
  printf("ectraffic threads n=%ld result=%ld\n", tn, tsum);

  // faults: store to a NULL pointer via a fixed 3-byte encoding (mov %eax,0x0(%rcx) = 89 41 00)
  void *h = AddVectoredExceptionHandler(1, on_fault);
  long fn = n / 10 > 0 ? n / 10 : 1;
  for (long i = 0; i < fn; i++) __asm__ volatile(".byte 0x89, 0x41, 0x00" ::"c"(0), "a"(i) : "memory");
  RemoveVectoredExceptionHandler(h);
  if (faults_seen != fn) ok = 0;
  printf("ectraffic faults n=%ld result=%ld\n", fn, (long)faults_seen);

  // smc: mov eax, imm32 ; ret
  unsigned char *code = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
  long sn = n / 10 > 0 ? n / 10 : 1, ssum = 0;
  for (long i = 0; i < sn; i++) {
    code[0] = 0xb8; memcpy(code + 1, &i, 4); code[5] = 0xc3;
    FlushInstructionCache(GetCurrentProcess(), code, 6);
    ssum += ((int (*)(void))code)();
  }
  if (ssum != sn * (sn - 1) / 2) ok = 0;
  printf("ectraffic smc n=%ld result=%ld\n", sn, ssum);

  printf("ectraffic %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
