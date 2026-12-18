// commit_wx: W^X JIT pages flipped with VirtualAlloc(MEM_COMMIT) over committed pages, as V8 does on Windows
// (OS::SetPermissions; x64 needs no icache flush, so V8 never calls FlushInstructionCache). Wine reports these
// protection changes only through NotifyMemoryAlloc. Electron's launcher (Paradox Launcher, Epic Muscovy) crashed
// in V8 JIT code without it ("invalid frame" from Wine's unwinder, 2026-12-13).
//   commit_flip   : RW → write → commit RX → call; commit RW, rewrite the same bytes, commit RX, call; 500 cycles
//   commit_query  : after each commit RX, VirtualQuery reports PAGE_EXECUTE_READ
//   rwx_recommit  : RWX code run (translator holds the page), re-committed RWX, rewritten with no fault, run;
//                   then a plain rewrite (no commit) must still be seen
#include "common.h"

static void commit(void *p, SIZE_T n, DWORD pr) { VirtualAlloc(p, n, MEM_COMMIT, pr); }

int main(void) {
  t_begin("commit_wx", 120000);

  PHASE("commit_flip");
  unsigned char *p = t_alloc(65536, PAGE_READWRITE);
  int bad = 0, badq = 0;
  for (uint32_t i = 0; i < 500; i++) {
    commit(p, 4096, PAGE_READWRITE);
    emit_mov_eax_ret(p + (i % 7) * 16, i * 5 + 1);
    commit(p, 4096, PAGE_EXECUTE_READ);
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(p, &mbi, sizeof mbi) || mbi.Protect != PAGE_EXECUTE_READ) badq++;
    uint32_t r = ((fn_u32)(p + (i % 7) * 16))();
    if (r != i * 5 + 1) bad++;
    t_mix(r);
  }
  CHECK("commit_flip", !bad, "cycles=500 bad=%d", bad);
  CHECK("commit_query", !badq, "cycles=500 bad=%d", badq);
  VirtualFree(p, 0, MEM_RELEASE);

  PHASE("rwx_recommit");
  unsigned char *q = t_alloc(65536, PAGE_EXECUTE_READWRITE);
  bad = 0;
  for (uint32_t i = 0; i < 300; i++) {
    emit_mov_eax_ret(q, i);
    if (((fn_u32)q)() != i) bad++;
    commit(q, 4096, PAGE_EXECUTE_READWRITE);
    emit_mov_eax_ret(q, i + 7000);
    if (((fn_u32)q)() != i + 7000) bad++;
  }
  CHECK("rwx_recommit", !bad, "cycles=300 bad=%d", bad);
  VirtualFree(q, 0, MEM_RELEASE);
  return t_end();
}
