// fiber_smc: SMC write faults taken with little stack below the guest RSP (spec §8 Stack, D2, I2, R1·13).
// Natively an SMC store needs no stack. Under an emulator, the write fault on a protected code page puts Wine's
// signal/exception frame and the handler below RSP (W/signal_arm64ec.c:1369, WU/signal_arm64.c:870). On a small
// fiber stack near its limit that can overflow where native x86 wouldn't.
// For each headroom H, a child process converts to a fiber, moves RSP to DeallocationStack + 2 pages + H, i.e.
// H bytes above the stack's guard page (Wine layout: +0 no-access, +0x1000 guard, then committed; FIBER_LAYOUT=1
// prints it), touching pages downward first, then rewrites + calls a translated
// function 200 times. PASS = right sum and clean exit; anything else is reported with the child's exit code.
// The smallest passing H is the number to beat (native: every H passes).
#include "common.h"

static unsigned char *code;
static volatile uint64_t result;

__attribute__((noinline)) static void smc_work(void) {
  uint64_t s = 0;
  for (uint32_t i = 0; i < 200; i++) {
    code[0] = 0xb8; *(volatile uint32_t *)(code + 1) = i; code[5] = 0xc3;
    s += ((fn_u32)code)();
  }
  result = s;
}

// call fn with RSP = sp (16-byte aligned, 32 B shadow space below the caller's return slot)
__asm__(".globl call_on_stack\ncall_on_stack:\n"  // rcx=fn rdx=sp
        "  push %rbp\n  mov %rsp,%rbp\n"
        "  mov %rdx,%rsp\n  sub $0x20,%rsp\n"
        "  call *%rcx\n"
        "  mov %rbp,%rsp\n  pop %rbp\n  ret\n");
extern void call_on_stack(void (*fn)(void), void *sp);

static uint64_t headroom;
static void *main_fiber;
static VOID CALLBACK fiber_proc(void *p) {
  unsigned char *teb = (unsigned char *)NtCurrentTeb();
  unsigned char *bottom = *(unsigned char **)(teb + 0x1478);  // DeallocationStack
  unsigned char *target = (unsigned char *)(((uintptr_t)(bottom + 2 * 4096 + headroom)) & ~(uintptr_t)15);
  volatile unsigned char probe;
  for (unsigned char *q = (unsigned char *)&probe - 256; q > target; q -= 1024) *(volatile unsigned char *)q = 0;
  if (getenv("FIBER_LAYOUT")) {
    MEMORY_BASIC_INFORMATION mi;
    for (unsigned char *q = bottom; q < bottom + 65536; q += mi.RegionSize) {
      if (!VirtualQuery(q, &mi, sizeof mi)) break;
      printf("INFO fiber_smc.layout +%#llx size=%#llx state=%#lx prot=%#lx\n", (unsigned long long)(q - bottom),
             (unsigned long long)mi.RegionSize, (unsigned long)mi.State, (unsigned long)mi.Protect);
    }
  }
  call_on_stack(smc_work, target);
  SwitchToFiber(main_fiber);
}

static int child(uint64_t h) {
  T_NAME = "fiber_smc";
  setvbuf(stdout, NULL, _IONBF, 0);
  headroom = h;
  code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  emit_mov_eax_ret(code, 1);
  if (((fn_u32)code)() != 1) return 2;  // translate it first so the page is write-protected under an emulator
  main_fiber = ConvertThreadToFiber(NULL);
  void *f = CreateFiberEx(16384, 65536, 0, fiber_proc, NULL);
  if (!f) return 4;
  SwitchToFiber(f);
  return result == 200ull * 199 / 2 ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "child")) return child(strtoull(argv[2], NULL, 0));
  t_begin("fiber_smc", 120000);
  static const uint64_t hs[] = {16384, 8192, 4096, 2048, 1024, 512, 256};
  uint64_t min_ok = 0;
  int broke = 0;
  for (size_t i = 0; i < sizeof hs / sizeof *hs; i++) {
    char a[64], nm[32];
    snprintf(a, sizeof a, "child %llu", (unsigned long long)hs[i]);
    snprintf(nm, sizeof nm, "h%llu", (unsigned long long)hs[i]);
    PHASE(nm);
    DWORD rc = t_child(a, 20000);
    CHECK(nm, rc == 0, "headroom=%llu child_exit=%#lx%s", (unsigned long long)hs[i], (unsigned long)rc,
          rc == 0x103 ? " (child hung)" : "");
    t_mix(rc);
    if (rc == 0 && !broke) min_ok = hs[i];
    if (rc != 0) broke = 1;
  }
  INFO("summary", "smallest headroom passing (descending, before the first failure) = %llu bytes; native = all",
       (unsigned long long)min_ok);
  return t_end();
}
