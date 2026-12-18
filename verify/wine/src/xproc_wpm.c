// xproc_wpm: another process writes into this process's translated code (spec §4.4 cross-process work list,
// R1·5; §8 xproc.c). Launchers, trainers and anti-cheat do this. A child allocates RWX code (mov eax,1; ret),
// runs it, and obeys commands through shared memory; the parent writes with WriteProcessMemory.
//   wpm_rwx        : WriteProcessMemory, no explicit flush → child calls f(): new value
//   wpm_flush      : WriteProcessMemory + FlushInstructionCache(child)
//   wpm_rx         : child made the page RX; WriteProcessMemory must still succeed and the child sees it
//   protectex_old  : VirtualProtectEx(child page, RWX) must report old = PAGE_EXECUTE_READ (child's own RX)
//   flood          : 3 000 one-byte WriteProcessMemory calls back to back (work list overflow), then f()
//   live_pure      : child spins calling f() with no syscalls; parent writes mid-spin: the child must see the
//                    new code within 3 s (native: yes, coherent instruction fetch)
//   live_yield     : same, with SwitchToThread() in the spin
#include "common.h"

typedef struct {
  volatile uint64_t code;
  volatile LONG cmd, seq, done_seq;
  volatile uint32_t result, timed_out;
} shm_t;

static shm_t *map_shm(DWORD pid, int create) {
  char nm[64];
  snprintf(nm, sizeof nm, "fwt-xp-%lu", pid);
  HANDLE h = create ? CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, 4096, nm)
                    : OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, nm);
  return h ? (shm_t *)MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, 4096) : NULL;
}

static uint64_t tsc(void) { return __builtin_ia32_rdtsc(); }

static int child(DWORD ppid) {
  shm_t *s = map_shm(ppid, 0);
  if (!s) return 9;
  unsigned char *code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  emit_mov_eax_ret(code, 1);
  ((fn_u32)code)();
  s->code = (uint64_t)code;
  LONG last = 0;
  for (;;) {
    while (s->seq == last) Sleep(1);
    last = s->seq;
    DWORD old;
    switch (s->cmd) {
      case 1: s->result = ((fn_u32)code)(); break;
      case 2: VirtualProtect(code, 4096, PAGE_EXECUTE_READ, &old); s->result = old; break;
      case 3: case 4: {
        uint32_t first = ((fn_u32)code)(), r = first;
        s->done_seq = -last;  // "spinning" marker for the parent
        uint64_t t0 = tsc(), limit = 3ull * 1536000000ull;  // ~3 s at the TSC rate cpuid reports (INFO there)
        while (r == first && tsc() - t0 < limit) {
          r = ((fn_u32)code)();
          if (s->cmd == 4) SwitchToThread();
        }
        s->result = r;
        s->timed_out = r == first;
        break;
      }
      case 9: return 0;
    }
    s->done_seq = last;
  }
}

static shm_t *S;
static HANDLE child_proc;
static int xsend(LONG cmd, DWORD timeout_ms) {
  S->cmd = cmd;
  LONG q = ++S->seq;
  DWORD t0 = GetTickCount();
  while (S->done_seq != q) {
    if (GetTickCount() - t0 > timeout_ms || WaitForSingleObject(child_proc, 0) == WAIT_OBJECT_0) return 0;
    Sleep(1);
  }
  return 1;
}
static BOOL wpm(uint32_t v, int flush) {
  unsigned char b[6];
  emit_mov_eax_ret(b, v);
  SIZE_T n = 0;
  BOOL ok = WriteProcessMemory(child_proc, (void *)S->code, b, 6, &n) && n == 6;
  if (flush) FlushInstructionCache(child_proc, (void *)S->code, 6);
  return ok;
}

int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "child")) return child((DWORD)strtoul(argv[2], NULL, 0));
  t_begin("xproc_wpm", 120000);
  S = map_shm(GetCurrentProcessId(), 1);
  char exe[MAX_PATH], cmd[MAX_PATH + 64];
  GetModuleFileNameA(NULL, exe, sizeof exe);
  snprintf(cmd, sizeof cmd, "\"%s\" child %lu", exe, GetCurrentProcessId());
  STARTUPINFOA si = {sizeof si};
  PROCESS_INFORMATION pi;
  if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) { CHECK("spawn", 0, "CreateProcess failed"); return t_end(); }
  child_proc = pi.hProcess;
  for (int i = 0; i < 5000 && !S->code; i++) Sleep(1);
  if (!S->code) { CHECK("spawn", 0, "child never published its code"); return t_end(); }

  PHASE("wpm_rwx");
  BOOL ok = wpm(2, 0);
  int r = xsend(1, 5000);
  CHECK("wpm_rwx", ok && r && S->result == 2, "wpm=%d replied=%d result=%u", ok, r, S->result);
  t_mix(S->result);

  PHASE("wpm_flush");
  ok = wpm(3, 1);
  r = xsend(1, 5000);
  CHECK("wpm_flush", ok && r && S->result == 3, "wpm=%d replied=%d result=%u", ok, r, S->result);
  t_mix(S->result);

  PHASE("wpm_rx");
  xsend(2, 5000);
  ok = wpm(4, 1);
  r = xsend(1, 5000);
  CHECK("wpm_rx", ok && r && S->result == 4, "wpm=%d replied=%d result=%u", ok, r, S->result);
  t_mix(S->result);

  PHASE("protectex_old");
  DWORD old = 0, tmp;
  ok = VirtualProtectEx(child_proc, (void *)S->code, 4096, PAGE_EXECUTE_READWRITE, &old);
  CHECK("protectex_old", ok && old == PAGE_EXECUTE_READ, "ok=%d old=%#lx", ok, old);
  (void)tmp;

  PHASE("flood");
  uint32_t v = 0;
  for (int i = 0; i < 3000; i++) {
    v = 0x10000 + i;
    unsigned char b = (unsigned char)v;
    WriteProcessMemory(child_proc, (void *)(S->code + 1), &b, 1, NULL);
  }
  FlushInstructionCache(child_proc, (void *)S->code, 6);
  r = xsend(1, 5000);
  uint32_t want = (4u & ~0xffu) | (v & 0xff);  // only the low imm byte was rewritten (imm was 4)
  CHECK("flood", r && S->result == want, "replied=%d result=%#x want=%#x", r, S->result, want);
  t_mix(S->result);

  static const char *live[2] = {"live_pure", "live_yield"};
  for (int k = 0; k < 2; k++) {
    PHASE(live[k]);
    wpm(0x50 + k, 1);
    xsend(1, 5000);
    S->cmd = 3 + k;
    LONG q = ++S->seq;
    for (int i = 0; i < 5000 && S->done_seq != -q; i++) Sleep(1);
    Sleep(300);
    wpm(0x70 + k, 1);
    DWORD t0 = GetTickCount();
    while (S->done_seq != q && GetTickCount() - t0 < 8000) Sleep(5);
    CHECK(live[k], S->done_seq == q && S->result == (uint32_t)(0x70 + k) && !S->timed_out, "replied=%d result=%#x timed_out=%u",
          S->done_seq == q, S->result, S->timed_out);
    t_mix(S->result);
  }
  xsend(9, 2000);
  WaitForSingleObject(child_proc, 5000);
  return t_end();
}
