// vehresume: precise guest state at a fault, and VEH edits honoured on resume (spec §5.3 state maps, R2, §8).
// veh_run loads all 15 GPRs (not rsp), EFLAGS (CF PF AF ZF SF OF) and xmm0-15 from random values, executes one
// faulting instruction, then stores everything. The VEH checks ContextRecord == loaded values (capture), checks
// Rip/ExceptionCode/ExceptionInformation, XORs every GPR and XMM with a pattern, flips CF/ZF/SF/OF/PF/AF, and
// skips the instruction. After resume the stored values must equal the edited ones (resume).
// Kinds: read AV, write AV, ud2, int3, div-by-zero, hlt (privileged), read AV without the flags edit. 300 random
// rounds each. div_semantics: div/idiv by zero and INT_MIN/-1 must raise (Windows: INT_DIVIDE_BY_ZERO /
// INT_OVERFLOW for the idiv overflow). fault_after_*: the faulting access's base register was written by the
// previous instruction (mov / add); the context must show the written value.
#include "common.h"

uint64_t vr_out, vr_rsp, vr_jump, vr_rcx;
uint32_t vr_zero;

#define XMM_LOAD(i) "  movdqu " #i "*16+128(%rcx),%xmm" #i "\n"
#define XMM_STORE(i) "  movdqu %xmm" #i "," #i "*16+128(%rcx)\n"
__asm__(".globl veh_run\nveh_run:\n"  // rcx=in, rdx=out, r8=target
        "  push %rbx\n  push %rbp\n  push %rsi\n  push %rdi\n  push %r12\n  push %r13\n  push %r14\n  push %r15\n"
        "  sub $0xa8,%rsp\n"
        "  movdqu %xmm6,0x00(%rsp)\n  movdqu %xmm7,0x10(%rsp)\n  movdqu %xmm8,0x20(%rsp)\n  movdqu %xmm9,0x30(%rsp)\n"
        "  movdqu %xmm10,0x40(%rsp)\n  movdqu %xmm11,0x50(%rsp)\n  movdqu %xmm12,0x60(%rsp)\n  movdqu %xmm13,0x70(%rsp)\n"
        "  movdqu %xmm14,0x80(%rsp)\n  movdqu %xmm15,0x90(%rsp)\n"
        "  mov %rdx,vr_out(%rip)\n  mov %rsp,vr_rsp(%rip)\n  mov %r8,vr_jump(%rip)\n"
        XMM_LOAD(0) XMM_LOAD(1) XMM_LOAD(2) XMM_LOAD(3) XMM_LOAD(4) XMM_LOAD(5) XMM_LOAD(6) XMM_LOAD(7)
        XMM_LOAD(8) XMM_LOAD(9) XMM_LOAD(10) XMM_LOAD(11) XMM_LOAD(12) XMM_LOAD(13) XMM_LOAD(14) XMM_LOAD(15)
        "  pushq 120(%rcx)\n"
        "  mov 0(%rcx),%rax\n  mov 8(%rcx),%rbx\n  mov 24(%rcx),%rdx\n  mov 32(%rcx),%rsi\n  mov 40(%rcx),%rdi\n"
        "  mov 48(%rcx),%rbp\n  mov 56(%rcx),%r8\n  mov 64(%rcx),%r9\n  mov 72(%rcx),%r10\n  mov 80(%rcx),%r11\n"
        "  mov 88(%rcx),%r12\n  mov 96(%rcx),%r13\n  mov 104(%rcx),%r14\n  mov 112(%rcx),%r15\n"
        "  mov 16(%rcx),%rcx\n"
        "  popfq\n"
        "  jmp *vr_jump(%rip)\n"
        ".globl vr_k_read\nvr_k_read:\n  .byte 0x8b,0x04,0x25,0x10,0,0,0\n  jmp vr_done\n"   // mov 0x10,%eax
        ".globl vr_k_write\nvr_k_write:\n  .byte 0x89,0x04,0x25,0x10,0,0,0\n  jmp vr_done\n" // mov %eax,0x10
        ".globl vr_k_ud2\nvr_k_ud2:\n  ud2\n  jmp vr_done\n"
        ".globl vr_k_int3\nvr_k_int3:\n  int3\n  jmp vr_done\n"
        ".globl vr_k_div\nvr_k_div:\n  divl vr_zero(%rip)\n  jmp vr_done\n"
        ".globl vr_k_hlt\nvr_k_hlt:\n  hlt\n  jmp vr_done\n"
        "vr_done:\n"
        "  pushfq\n"
        "  mov %rcx,vr_rcx(%rip)\n  mov vr_out(%rip),%rcx\n"
        "  mov %rax,0(%rcx)\n  mov %rbx,8(%rcx)\n  mov %rdx,24(%rcx)\n  mov %rsi,32(%rcx)\n  mov %rdi,40(%rcx)\n"
        "  mov %rbp,48(%rcx)\n  mov %r8,56(%rcx)\n  mov %r9,64(%rcx)\n  mov %r10,72(%rcx)\n  mov %r11,80(%rcx)\n"
        "  mov %r12,88(%rcx)\n  mov %r13,96(%rcx)\n  mov %r14,104(%rcx)\n  mov %r15,112(%rcx)\n"
        "  popq 120(%rcx)\n"
        "  mov vr_rcx(%rip),%rax\n  mov %rax,16(%rcx)\n"
        XMM_STORE(0) XMM_STORE(1) XMM_STORE(2) XMM_STORE(3) XMM_STORE(4) XMM_STORE(5) XMM_STORE(6) XMM_STORE(7)
        XMM_STORE(8) XMM_STORE(9) XMM_STORE(10) XMM_STORE(11) XMM_STORE(12) XMM_STORE(13) XMM_STORE(14) XMM_STORE(15)
        "  mov vr_rsp(%rip),%rsp\n"
        "  movdqu 0x00(%rsp),%xmm6\n  movdqu 0x10(%rsp),%xmm7\n  movdqu 0x20(%rsp),%xmm8\n  movdqu 0x30(%rsp),%xmm9\n"
        "  movdqu 0x40(%rsp),%xmm10\n  movdqu 0x50(%rsp),%xmm11\n  movdqu 0x60(%rsp),%xmm12\n  movdqu 0x70(%rsp),%xmm13\n"
        "  movdqu 0x80(%rsp),%xmm14\n  movdqu 0x90(%rsp),%xmm15\n"
        "  add $0xa8,%rsp\n"
        "  pop %r15\n  pop %r14\n  pop %r13\n  pop %r12\n  pop %rdi\n  pop %rsi\n  pop %rbp\n  pop %rbx\n  ret\n");
extern void veh_run(uint64_t *in, uint64_t *out, void *target);
extern char vr_k_read[], vr_k_write[], vr_k_ud2[], vr_k_int3[], vr_k_div[], vr_k_hlt[];

typedef struct { uint64_t g[15], flags, xmm[32]; } regs_t;  // g: rax rbx rcx rdx rsi rdi rbp r8..r15
static const char *gname[15] = {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"};
#define FLAGMASK 0x8d5ull  // CF PF AF ZF SF OF
static uint64_t FLIP = 0x8d5ull;  // flags the VEH flips (0 for the keep-flags variant)

static regs_t in, out;
static struct { const char *name; char *at; DWORD code; int len; } kinds[] = {
    {"read_av", vr_k_read, EXCEPTION_ACCESS_VIOLATION, 7}, {"write_av", vr_k_write, EXCEPTION_ACCESS_VIOLATION, 7},
    {"ud2", vr_k_ud2, EXCEPTION_ILLEGAL_INSTRUCTION, 2},  {"int3", vr_k_int3, EXCEPTION_BREAKPOINT, 1},
    {"div0", vr_k_div, EXCEPTION_INT_DIVIDE_BY_ZERO, 6},  {"hlt", vr_k_hlt, EXCEPTION_PRIV_INSTRUCTION, 1},
    {"read_av_keepflags", vr_k_read, EXCEPTION_ACCESS_VIOLATION, 7},  // VEH leaves EFLAGS alone
};
static int cur;
static volatile LONG hits;
static char cap_err[256];
static int cap_bad;

static uint64_t pat(int i) { return 0x0101010101010101ull * (uint64_t)(i + 1) ^ 0x8000000000000001ull; }

static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  CONTEXT *c = e->ContextRecord;
  EXCEPTION_RECORD *r = e->ExceptionRecord;
  if (c->Rip != (DWORD64)kinds[cur].at) return EXCEPTION_CONTINUE_SEARCH;
  hits++;
  uint64_t *cg = &c->Rax;  // Rax Rcx Rdx Rbx Rsp Rbp Rsi Rdi R8..R15 (CONTEXT order)
  static const int map[15] = {0, 3, 1, 2, 6, 7, 5, 8, 9, 10, 11, 12, 13, 14, 15};  // our order → CONTEXT index
  char *w = cap_err + strlen(cap_err);
  int bad = 0;
  if (r->ExceptionCode != kinds[cur].code) bad++, w += sprintf(w, " code=%#lx", r->ExceptionCode);
  if ((DWORD64)r->ExceptionAddress != c->Rip) bad++, w += sprintf(w, " addr!=rip");
  if (kinds[cur].code == EXCEPTION_ACCESS_VIOLATION &&
      (r->NumberParameters < 2 || r->ExceptionInformation[1] != 0x10 ||
       r->ExceptionInformation[0] != (kinds[cur].at == vr_k_write ? 1u : 0u)))
    bad++, w += sprintf(w, " avinfo=%llu/%#llx", (unsigned long long)r->ExceptionInformation[0],
                        (unsigned long long)r->ExceptionInformation[1]);
  for (int i = 0; i < 15; i++)
    if (cg[map[i]] != in.g[i]) { if (bad < 4) w += sprintf(w, " %s", gname[i]); bad++; }
  if ((c->EFlags & FLAGMASK) != (in.flags & FLAGMASK)) bad++, w += sprintf(w, " eflags=%#lx/%#llx", c->EFlags, (unsigned long long)in.flags);
  if (c->Rsp != vr_rsp) bad++, w += sprintf(w, " rsp");
  M128A *x = &c->Xmm0;
  for (int i = 0; i < 16; i++)
    if ((uint64_t)x[i].Low != in.xmm[2 * i] || (uint64_t)x[i].High != in.xmm[2 * i + 1]) { if (bad < 4) w += sprintf(w, " xmm%d", i); bad++; }
  if (bad) { cap_bad++; if (strlen(cap_err) > 180) cap_err[180] = 0; }
  for (int i = 0; i < 15; i++) cg[map[i]] ^= pat(i);
  for (int i = 0; i < 16; i++) { x[i].Low ^= pat(i + 15); x[i].High ^= pat(i + 31); }
  c->EFlags ^= FLIP;
  c->Rip += kinds[cur].len;
  return EXCEPTION_CONTINUE_EXECUTION;
}

// Divide-error probes: each sets up operands itself; the VEH records the code and skips the 2-3 byte divide.
__asm__(".globl dp_div32\ndp_div32:\n  mov $5,%eax\n  xor %edx,%edx\n  xor %ecx,%ecx\n.globl dp_div32_at\ndp_div32_at:\n  div %ecx\n  ret\n"
        ".globl dp_div64\ndp_div64:\n  mov $5,%eax\n  xor %edx,%edx\n  xor %ecx,%ecx\n.globl dp_div64_at\ndp_div64_at:\n  div %rcx\n  ret\n"
        ".globl dp_idiv_ovf\ndp_idiv_ovf:\n  mov $0x80000000,%eax\n  cltd\n  mov $-1,%ecx\n.globl dp_idiv_ovf_at\ndp_idiv_ovf_at:\n  idiv %ecx\n  ret\n"
        ".globl dp_div8\ndp_div8:\n  mov $0x1234,%eax\n  xor %ecx,%ecx\n.globl dp_div8_at\ndp_div8_at:\n  div %cl\n  ret\n");
extern uint32_t dp_div32(void), dp_div64(void), dp_idiv_ovf(void), dp_div8(void);
extern char dp_div32_at[], dp_div64_at[], dp_idiv_ovf_at[], dp_div8_at[];
static volatile DWORD dp_code;
static volatile ULONG_PTR dp_at;
static volatile int dp_len;
static LONG CALLBACK dp_veh(EXCEPTION_POINTERS *e) {
  if (e->ContextRecord->Rip != dp_at) return EXCEPTION_CONTINUE_SEARCH;
  dp_code = e->ExceptionRecord->ExceptionCode;
  e->ContextRecord->Rip += dp_len;
  return EXCEPTION_CONTINUE_EXECUTION;
}
static void div_probe(const char *nm, uint32_t (*f)(void), char *at, int len, DWORD want) {
  dp_code = 0; dp_at = (ULONG_PTR)at; dp_len = len;
  uint32_t r = f();
  CHECK(nm, dp_code == want, "exception=%#lx (want %#lx) eax_after=%#x", (unsigned long)dp_code, (unsigned long)want, r);
  t_mix(dp_code);
}

// Fault right after a register move that feeds the faulting address: ContextRecord->Rax must hold the moved value.
__asm__(".globl fm_load\nfm_load:\n  mov $1,%eax\n  mov %rcx,%rax\n.globl fm_load_at\nfm_load_at:\n  mov 8(%rax),%rax\n  ret\n"
        ".globl fm_store\nfm_store:\n  mov $1,%eax\n  mov %rcx,%rax\n.globl fm_store_at\nfm_store_at:\n  mov %rdx,8(%rax)\n  ret\n"
        ".globl fm_add\nfm_add:\n  mov %rcx,%rax\n  add $0x40,%rax\n.globl fm_add_at\nfm_add_at:\n  mov (%rax),%rax\n  ret\n");
extern uint64_t fm_load(uint64_t), fm_store(uint64_t, uint64_t), fm_add(uint64_t);
extern char fm_load_at[], fm_store_at[], fm_add_at[];
static volatile ULONG_PTR fm_at, fm_rax;
static volatile int fm_len;
static LONG CALLBACK fm_veh(EXCEPTION_POINTERS *e) {
  if (e->ContextRecord->Rip != fm_at) return EXCEPTION_CONTINUE_SEARCH;
  fm_rax = e->ContextRecord->Rax;
  e->ContextRecord->Rip += fm_len;
  return EXCEPTION_CONTINUE_EXECUTION;
}
static void fm_probe(const char *nm, char *at, int len, uint64_t want_rax, uint64_t (*f)(void)) {
  fm_at = (ULONG_PTR)at; fm_len = len; fm_rax = 0;
  f();
  CHECK(nm, fm_rax == want_rax, "context rax=%#llx want %#llx", (unsigned long long)fm_rax, (unsigned long long)want_rax);
  t_mix(fm_rax);
}
static uint64_t fm1(void) { return fm_load(0x1000); }
static uint64_t fm2(void) { return fm_store(0x1000, 5); }
static uint64_t fm3(void) { return fm_add(0x1000); }

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

int main(void) {
  t_begin("vehresume", 120000);
  void *vh = AddVectoredExceptionHandler(1, veh);
  for (cur = 0; cur < (int)(sizeof kinds / sizeof *kinds); cur++) {
    PHASE(kinds[cur].name);
    FLIP = strcmp(kinds[cur].name, "read_av_keepflags") ? 0x8d5ull : 0;
    int res_bad = 0, rounds = 300;
    char res_err[256] = "";
    cap_bad = 0; cap_err[0] = 0; hits = 0;
    for (int n = 0; n < rounds; n++) {
      for (int i = 0; i < 15; i++) in.g[i] = next();
      in.flags = (next() & FLAGMASK) | 0x202;
      for (int i = 0; i < 32; i++) in.xmm[i] = next();
      veh_run(&in.g[0], &out.g[0], kinds[cur].at);
      int bad = 0;
      char *w = res_err + strlen(res_err);
      for (int i = 0; i < 15; i++)
        if (out.g[i] != (in.g[i] ^ pat(i))) { if (!res_err[0] || bad < 3) w += sprintf(w, " %s", gname[i]); bad++; }
      if ((out.flags & FLAGMASK) != ((in.flags ^ FLIP) & FLAGMASK)) w += sprintf(w, " flags=%#llx/%#llx", (unsigned long long)out.flags, (unsigned long long)((in.flags ^ FLIP) & FLAGMASK)), bad++;
      for (int i = 0; i < 16; i++)
        if (out.xmm[2 * i] != (in.xmm[2 * i] ^ pat(i + 15)) || out.xmm[2 * i + 1] != (in.xmm[2 * i + 1] ^ pat(i + 31))) { if (bad < 3) w += sprintf(w, " xmm%d", i); bad++; }
      if (bad) res_bad++;
      if (strlen(res_err) > 180) res_err[180] = 0;
      for (int i = 0; i < 15; i++) t_mix(out.g[i]);
      t_mix(out.flags & FLAGMASK);
    }
    char nm[48];
    snprintf(nm, sizeof nm, "%s.capture", kinds[cur].name);
    CHECK(nm, hits == rounds && cap_bad == 0, "hits=%ld bad_rounds=%d%s%s", (long)hits, cap_bad, cap_bad ? " first:" : "", cap_err);
    snprintf(nm, sizeof nm, "%s.resume", kinds[cur].name);
    CHECK(nm, res_bad == 0, "bad_rounds=%d%s%s", res_bad, res_bad ? " first:" : "", res_err);
  }
  RemoveVectoredExceptionHandler(vh);
  PHASE("div_semantics");
  vh = AddVectoredExceptionHandler(1, dp_veh);
  div_probe("div32_by_zero", dp_div32, dp_div32_at, 2, EXCEPTION_INT_DIVIDE_BY_ZERO);
  div_probe("div64_by_zero", dp_div64, dp_div64_at, 3, EXCEPTION_INT_DIVIDE_BY_ZERO);
  div_probe("div8_by_zero", dp_div8, dp_div8_at, 2, EXCEPTION_INT_DIVIDE_BY_ZERO);
  div_probe("idiv32_overflow", dp_idiv_ovf, dp_idiv_ovf_at, 2, EXCEPTION_INT_OVERFLOW);
  RemoveVectoredExceptionHandler(vh);
  PHASE("fault_after_mov");
  vh = AddVectoredExceptionHandler(1, fm_veh);
  fm_probe("fault_after_mov.load", fm_load_at, 4, 0x1000, fm1);
  fm_probe("fault_after_mov.store", fm_store_at, 4, 0x1000, fm2);
  fm_probe("fault_after_add.load", fm_add_at, 3, 0x1040, fm3);
  RemoveVectoredExceptionHandler(vh);
  return t_end();
}
