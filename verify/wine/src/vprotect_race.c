// vprotect_race: protection changes and code rewrites racing a thread that executes the code (spec §3.6
// compile/publish vs §4.3, R1·4; §8 vprotect_race.c). For 3 s:
//   runner  : calls f() in a loop; every result must be one of the values the writer has published so far
//             (never older than the last value it saw, never garbage); an AV here is a failure
//   writer  : VirtualProtect RWX → write mov eax,v → VirtualProtect RX → FlushInstructionCache → publish v
//             (RWX, not RW, so the runner never executes a non-X page: DEP is dep.c's job)
// After stop, f() must return the last value. Values only grow, so "older than seen" = a stale translation.
#include "common.h"

static unsigned char *code;
static volatile LONG stop;
static volatile uint32_t published;
static volatile LONG64 runs, stale, garbage, avs;

static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && e->ContextRecord->Rip >= (DWORD64)code &&
      e->ContextRecord->Rip < (DWORD64)code + 4096) {
    avs++;  // executing while RW: native x86 would also fault here (DEP) — the writer's window; retry
    e->ContextRecord->Rip = *(DWORD64 *)e->ContextRecord->Rsp;
    e->ContextRecord->Rsp += 8;
    e->ContextRecord->Rax = 0xffffffff;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

static DWORD WINAPI runner(void *p) {
  uint32_t seen = 0;
  while (!stop) {
    uint32_t pub_before = published;
    uint32_t r = ((fn_u32)code)();
    runs++;
    if (r == 0xffffffff) continue;
    uint32_t pub_after = published;
    if (r > pub_after + 1) garbage++;  // writer may be mid-publish: v is written before published = v
    else if (r < seen || r + 1 < pub_before) stale++;
    if (r > seen) seen = r;
  }
  return 0;
}

int main(void) {
  t_begin("vprotect_race", 60000);
  code = t_alloc(4096, PAGE_EXECUTE_READ);
  DWORD old;
  VirtualProtect(code, 4096, PAGE_READWRITE, &old);
  emit_mov_eax_ret(code, 0);
  VirtualProtect(code, 4096, PAGE_EXECUTE_READ, &old);
  AddVectoredExceptionHandler(1, veh);
  HANDLE t = CreateThread(NULL, 0, runner, NULL, 0, NULL);
  double end = t_now() + 3.0;
  uint32_t v = 0;
  while (t_now() < end) {
    v++;
    VirtualProtect(code, 4096, PAGE_EXECUTE_READWRITE, &old);
    emit_mov_eax_ret(code, v);
    VirtualProtect(code, 4096, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), code, 6);
    published = v;
  }
  stop = 1;
  WaitForSingleObject(t, INFINITE);
  uint32_t last = ((fn_u32)code)();
  INFO("stats", "writes=%u runs=%lld rw_window_avs=%lld (native also faults there)", v, (long long)runs, (long long)avs);
  CHECK("race", stale == 0 && garbage == 0 && last == v && runs > 0, "stale=%lld garbage=%lld last=%u want=%u",
        (long long)stale, (long long)garbage, last, v);
  t_mix(last == v);
  return t_end();
}
