// vprotect_restore: VirtualProtect must report the guest's own old protection on pages the emulator protected
// (spec §4.3 NotifyMemoryProtect Before, R1·11 / R8; §8 vprotect_restore.c).
//   old_rwx       : RWX page with executed code; VirtualProtect(RW) must return old = PAGE_EXECUTE_READWRITE
//   harmony       : BepInEx/Harmony pattern on that page: VirtualProtect(RWX,&old) → patch → VirtualProtect(old)
//                   → a later guest write must not fault (old must not have been RX) and the patch must run
//   query_rwx     : VirtualQuery of the executed RWX page (INFO only: spec R8 accepts RX here for Phase 2)
//   image_text    : VirtualProtect on this exe's .text returns PAGE_EXECUTE_READ, and back
//   guard_old     : PAGE_EXECUTE_READ|PAGE_GUARD set, then VirtualProtect again reports the guard bit
//   alloc_rx_old  : VirtualAlloc RX, execute, VirtualProtect(RWX) → old = PAGE_EXECUTE_READ
#include "common.h"

static volatile LONG avs;
static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) avs++;
  return EXCEPTION_CONTINUE_SEARCH;  // a real AV here would kill the process: that is the failure
}

int main(void) {
  t_begin("vprotect_restore", 60000);
  AddVectoredExceptionHandler(1, veh);
  DWORD old = 0, tmp;

  PHASE("old_rwx");
  unsigned char *p = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  emit_mov_eax_ret(p, 1);
  ((fn_u32)p)();
  VirtualProtect(p, 4096, PAGE_READWRITE, &old);
  CHECK("old_rwx", old == PAGE_EXECUTE_READWRITE, "old=%#lx", old);
  t_mix(old);
  VirtualProtect(p, 4096, PAGE_EXECUTE_READWRITE, &tmp);

  PHASE("harmony");
  emit_mov_eax_ret(p, 2);
  ((fn_u32)p)();
  VirtualProtect(p, 4096, PAGE_EXECUTE_READWRITE, &old);
  emit_mov_eax_ret(p, 3);
  VirtualProtect(p, 4096, old, &tmp);
  uint32_t r1 = ((fn_u32)p)();
  emit_mov_eax_ret(p + 64, 4);  // later plain write, as Mono does to its RWX code pages
  uint32_t r2 = ((fn_u32)(p + 64))();
  CHECK("harmony", old == PAGE_EXECUTE_READWRITE && r1 == 3 && r2 == 4 && avs == 0, "old=%#lx r1=%u r2=%u avs=%ld", old, r1, r2, (long)avs);

  PHASE("query_rwx");
  MEMORY_BASIC_INFORMATION mi;
  ((fn_u32)p)();
  VirtualQuery(p, &mi, sizeof mi);
  INFO("query_rwx", "Protect=%#lx (native %#x; RX is the accepted Phase 2 divergence R8)", mi.Protect, PAGE_EXECUTE_READWRITE);

  PHASE("image_text");
  void *text = (void *)&main;
  BOOL ok = VirtualProtect(text, 1, PAGE_EXECUTE_READWRITE, &old);
  DWORD back = 0;
  VirtualProtect(text, 1, old, &back);
  CHECK("image_text", ok && old == PAGE_EXECUTE_READ && (back == PAGE_EXECUTE_READWRITE || back == PAGE_EXECUTE_WRITECOPY),
        "old=%#lx back=%#lx", old, back);
  t_mix(old);

  PHASE("guard_old");
  unsigned char *g = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  emit_mov_eax_ret(g, 5);
  ((fn_u32)g)();
  VirtualProtect(g, 4096, PAGE_EXECUTE_READ | PAGE_GUARD, &old);
  VirtualProtect(g, 4096, PAGE_EXECUTE_READWRITE, &tmp);
  CHECK("guard_old", old == PAGE_EXECUTE_READWRITE && tmp == (PAGE_EXECUTE_READ | PAGE_GUARD), "old=%#lx then=%#lx", old, tmp);

  PHASE("alloc_rx_old");
  unsigned char *x = t_alloc(4096, PAGE_READWRITE);
  emit_mov_eax_ret(x, 6);
  VirtualProtect(x, 4096, PAGE_EXECUTE_READ, &tmp);
  ((fn_u32)x)();
  VirtualProtect(x, 4096, PAGE_EXECUTE_READWRITE, &old);
  CHECK("alloc_rx_old", old == PAGE_EXECUTE_READ, "old=%#lx", old);
  return t_end();
}
