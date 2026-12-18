// dep: executing non-executable memory must raise an execute fault at the target (spec §5.8 DEP, R1·12, R1·2b).
// Each case runs in a child. The child calls the target; a VEH checks ExceptionCode == ACCESS_VIOLATION,
// Rip == ExceptionAddress == target, ExceptionInformation = {8 (execute), target}, Rsp on the thread's stack with
// the return address at [Rsp]; then it "returns" (Rip = [Rsp], Rsp += 8, Rax = 0xdead). Child exit: 0 = exact
// fault, 11 = no fault (the code ran), 12 = fault with wrong details (printed), other = died / hung (0x103).
//   exec_rw         : call into a PAGE_READWRITE page
//   exec_after_nx   : RWX code executed (translated), then VirtualProtect RW, call again: stale translation must not run
//   exec_readonly   : PAGE_READONLY
//   exec_noaccess   : PAGE_NOACCESS (info[0] may be 0 or 8 natively: only Rip/addr are checked)
//   run_off_end     : RX page ending in NOPs falls through into an RW page: fault at the RW page start
//   call_null       : call through a NULL pointer
//   call_unmapped   : call to a reserved, uncommitted address
#include "common.h"

static ULONG_PTR want_rip, want_ret;
static int info_any;
static volatile LONG hits, detail_bad;
static char detail[200];
static uintptr_t st_lo, st_hi;

static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  EXCEPTION_RECORD *r = e->ExceptionRecord;
  CONTEXT *c = e->ContextRecord;
  if (hits++) return EXCEPTION_CONTINUE_SEARCH;
  int bad = 0;
  bad |= r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION;
  bad |= c->Rip != want_rip || (ULONG_PTR)r->ExceptionAddress != want_rip;
  bad |= r->NumberParameters < 2 || r->ExceptionInformation[1] != want_rip || (!info_any && r->ExceptionInformation[0] != 8);
  bad |= c->Rsp < st_lo || c->Rsp > st_hi;
  ULONG_PTR ret = (c->Rsp >= st_lo && c->Rsp <= st_hi) ? *(ULONG_PTR *)c->Rsp : 0;
  bad |= ret != want_ret;
  snprintf(detail, sizeof detail, "code=%#lx rip=%#llx addr=%p info=%llu/%#llx rsp=%#llx [rsp]=%#llx want rip=%#llx ret=%#llx",
           r->ExceptionCode, (unsigned long long)c->Rip, r->ExceptionAddress,
           (unsigned long long)r->ExceptionInformation[0], (unsigned long long)r->ExceptionInformation[1],
           (unsigned long long)c->Rsp, (unsigned long long)ret, (unsigned long long)want_rip, (unsigned long long)want_ret);
  detail_bad = bad;
  if (!ret) return EXCEPTION_CONTINUE_SEARCH;  // can't recover: let it die (reported as "died")
  c->Rip = ret;
  c->Rsp += 8;
  c->Rax = 0xdead;
  return EXCEPTION_CONTINUE_EXECUTION;
}

// call target in rcx; the return address is call_ret
__asm__(".globl call_target\ncall_target:\n  mov $0x1111,%eax\n  call *%rcx\n.globl call_ret\ncall_ret:\n  ret\n");
extern uint32_t call_target(void *);
extern char call_ret[];

static int run(const char *cs, void *target) {
  want_rip = (ULONG_PTR)target;
  want_ret = (ULONG_PTR)call_ret;
  hits = 0;
  uint32_t r = call_target(target);
  if (!hits) { printf("INFO dep.%s no fault, returned %#x\n", cs, r); return 11; }
  printf("INFO dep.%s %s\n", cs, detail);
  return (!detail_bad && r == 0xdead) ? 0 : 12;
}

static int child(const char *cs) {
  T_NAME = "dep";
  setvbuf(stdout, NULL, _IONBF, 0);
  unsigned char *teb = (unsigned char *)NtCurrentTeb();
  st_hi = *(uintptr_t *)(teb + 8);
  st_lo = *(uintptr_t *)(teb + 0x1478);
  AddVectoredExceptionHandler(1, veh);
  DWORD old;
  if (!strcmp(cs, "exec_rw")) {
    unsigned char *p = t_alloc(4096, PAGE_READWRITE);
    emit_mov_eax_ret(p, 1);
    return run(cs, p);
  }
  if (!strcmp(cs, "exec_after_nx")) {
    unsigned char *p = t_alloc(4096, PAGE_EXECUTE_READWRITE);
    emit_mov_eax_ret(p, 2);
    if (((fn_u32)p)() != 2) return 9;
    VirtualProtect(p, 4096, PAGE_READWRITE, &old);
    return run(cs, p);
  }
  if (!strcmp(cs, "exec_readonly")) {
    unsigned char *p = t_alloc(4096, PAGE_READWRITE);
    emit_mov_eax_ret(p, 3);
    VirtualProtect(p, 4096, PAGE_READONLY, &old);
    return run(cs, p);
  }
  if (!strcmp(cs, "exec_noaccess")) {
    unsigned char *p = t_alloc(4096, PAGE_READWRITE);
    emit_mov_eax_ret(p, 4);
    VirtualProtect(p, 4096, PAGE_NOACCESS, &old);
    info_any = 1;
    return run(cs, p);
  }
  if (!strcmp(cs, "run_off_end")) {
    unsigned char *p = t_alloc(8192, PAGE_READWRITE);
    memset(p + 4096 - 16, 0x90, 16);
    emit_mov_eax_ret(p + 4096, 5);
    VirtualProtect(p, 4096, PAGE_EXECUTE_READ, &old);
    want_ret = (ULONG_PTR)call_ret;
    hits = 0;
    want_rip = (ULONG_PTR)(p + 4096);
    uint32_t r = call_target(p + 4096 - 16);
    if (!hits) { printf("INFO dep.%s no fault, returned %#x\n", cs, r); return 11; }
    printf("INFO dep.%s %s\n", cs, detail);
    return (!detail_bad && r == 0xdead) ? 0 : 12;
  }
  if (!strcmp(cs, "call_null")) { info_any = 0; return run(cs, NULL); }
  if (!strcmp(cs, "call_unmapped")) {
    unsigned char *p = VirtualAlloc(NULL, 65536, MEM_RESERVE, PAGE_NOACCESS);
    info_any = 1;
    return run(cs, p + 4096);
  }
  return 8;
}

int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "child")) return child(argv[2]);
  t_begin("dep", 200000);
  static const char *cases[] = {"exec_rw", "exec_after_nx", "exec_readonly", "exec_noaccess", "run_off_end", "call_null", "call_unmapped"};
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
    char a[64];
    snprintf(a, sizeof a, "child %s", cases[i]);
    PHASE(cases[i]);
    DWORD rc = t_child(a, 20000);
    const char *what = rc == 0 ? "exact fault" : rc == 11 ? "NO FAULT (code ran)" : rc == 12 ? "fault with wrong details"
                     : rc == 0x103 ? "child HUNG" : "child died";
    CHECK(cases[i], rc == 0, "child_exit=%#lx (%s)", (unsigned long)rc, what);
    t_mix(rc);
  }
  return t_end();
}
