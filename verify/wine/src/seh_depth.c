// seh_depth: guest stack used per nested exception (MH Rise's 8 MB main-thread overflow under FEX and Armor).
// A vectored handler raises the next exception from inside itself, 300 levels deep, then every level returns
// CONTINUE_EXECUTION. Each level's handler records the address of a local; the mean step between levels is what one
// nested dispatch costs on the guest stack. Native x64 Windows spends ~1.5-2 KiB per level (CONTEXT 0x4d0 + record +
// machine frame + the dispatcher's frames); Wine's ARM64EC path also builds an ARM64 context on that stack.
// A game that nests exceptions N deep before unwinding (a protector's exception-driven VM) fits 8 MB on Windows but
// can overflow under ARM64EC when the per-level cost is several times larger.
//   raise : RaiseException from the handler (RtlRaiseException path)
//   av    : a NULL write from the handler (hardware fault path)
//   int3  : int3 from the handler
//   deep  : 2 200 nested AVs on an 8 MiB thread stack (MH Rise's main thread): ~7.4 MiB, under 1 MiB left, so
//           Armor logs `armor: guest stack low …` (its recent exceptions and the code addresses on the stack)
// PASS = every level ran and returned (the costs are INFO lines for the report).
#include "common.h"

#define LEVELS 300
#define DEEP 2200
static volatile int depth, mode, levels = LEVELS;
static volatile uintptr_t sp_at[DEEP + 1];

__asm__(".globl av_null\nav_null:\n  xor %eax,%eax\nav_insn:\n  movl %eax,(%rax)\n  ret\n"
        ".globl bp_here\nbp_here:\nbp_insn:\n  int3\n  ret\n");
extern void av_null(void);
extern void bp_here(void);
extern char av_insn[], bp_insn[];

static void trigger(void) {
  if (mode == 0) RaiseException(0xE0005EED, 0, 0, NULL);
  else if (mode == 1) av_null();
  else bp_here();
}

static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  DWORD c = e->ExceptionRecord->ExceptionCode;
  int mine = (mode == 0 && c == 0xE0005EED) || (mode == 1 && c == EXCEPTION_ACCESS_VIOLATION &&
                                                 e->ContextRecord->Rip == (DWORD64)av_insn) ||
             (mode == 2 && c == EXCEPTION_BREAKPOINT);
  if (!mine) return EXCEPTION_CONTINUE_SEARCH;
  volatile char here;
  int d = depth++;
  if (d <= levels) sp_at[d] = (uintptr_t)&here;
  if (d < levels) trigger();  // nested: this handler's frame stays on the stack
  if (mode == 1) e->ContextRecord->Rip += 2;  // skip `movl %eax,(%rax)`
  if (mode == 2 && e->ContextRecord->Rip == (DWORD64)bp_insn) e->ContextRecord->Rip += 1;
  return EXCEPTION_CONTINUE_EXECUTION;
}

static void run(const char *name, int m, int n) {
  PHASE(name);
  mode = m;
  levels = n;
  depth = 0;
  memset((void *)sp_at, 0, sizeof sp_at);
  trigger();
  uintptr_t top = sp_at[0], bot = sp_at[n];
  CHECK(name, depth == n + 1 && bot && bot < top, "levels=%d", depth);
  if (bot && bot < top) {
    double per = (double)(top - bot) / n;
    INFO(name, "%.0f bytes per nested exception (%d levels = %llu KiB; 8 MiB holds %.0f)", per, n,
         (unsigned long long)((top - bot) >> 10), 8.0 * 1024 * 1024 / per);
  }
}

static DWORD WINAPI deep_thread(void *p) {
  (void)p;
  run("deep", 1, DEEP);
  return 0;
}

int main(void) {
  t_begin("seh_depth", 120000);
  void *h = AddVectoredExceptionHandler(1, veh);
  run("raise", 0, LEVELS);
  run("av", 1, LEVELS);
  run("int3", 2, LEVELS);
  HANDLE th = CreateThread(NULL, 8 << 20, deep_thread, NULL, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
  WaitForSingleObject(th, INFINITE);
  CloseHandle(th);
  RemoveVectoredExceptionHandler(h);
  return t_end();
}
