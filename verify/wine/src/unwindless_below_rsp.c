// unwindless_below_rsp: code with NO .pdata keeping live scratch data below RSP (like Denuvo/JWE2,
// commit 289f014) while taking misaligned scalar accesses, misaligned atomics, byte-wise SMC writes,
// and AV + VEH resume.
//
// Tests BOTH:
//   - img_*: in-image unwindless code (raw asm in .text with no .seh_proc -> RtlLookupFunctionEntry == NULL)
//   - rwx_*: nameless VirtualAlloc RWX / JIT code (outside any PE image -> RtlLookupFunctionEntry == NULL)
//
// On real x86-64 (and FEX), misaligned loads/stores, misaligned atomics, and SMC writes NEVER fault on
// the guest stack, so live data at [RSP - 0x600 .. RSP - 0x500) and [RSP - 0x200 .. RSP - 0x180) must
// never be clobbered. In ARM64EC, guest RSP is hardware SP, so any emulator-internal fault taken without
// an SP gap lets Wine write ~3 KiB of exception frames below RSP and clobber that live scratch data.
#include "common.h"

typedef uint64_t (*probe_fn)(void *arg, uint64_t mode, uint64_t *first_off);

extern uint64_t ul_probe_start(void *arg, uint64_t mode, uint64_t *first_off);
extern char ul_probe_av_at[];
extern char ul_probe_end[];

// Position-independent x64 routine with NO .seh_proc (no .pdata entry).
// rcx = target addr, rdx = mode (0=misaligned rw, 1=misaligned atomic, 2=smc byte write, 3=read AV),
// r8  = out pointer for first clobbered negative offset (0 if none).
// Returns number of clobbered 8-byte slots in [rsp-0x600..rsp-0x500) U [rsp-0x200..rsp-0x180).
// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".text\n"
  ".p2align 4\n"
  ".globl ul_probe_start\n"
  "ul_probe_start:\n"
  "  push rdi\n"
  "  push rsi\n"
  "  mov r11, 0xa55a123400000000\n"
  // Fill [rsp - 0x600 .. rsp - 0x500) (32 qwords)
  "  mov r9, 0x600\n"
  "1:\n"
  "  mov rax, r11\n"
  "  or rax, r9\n"
  "  mov rsi, rsp\n"
  "  sub rsi, r9\n"
  "  mov [rsi], rax\n"
  "  sub r9, 8\n"
  "  cmp r9, 0x500\n"
  "  ja 1b\n"
  // Fill [rsp - 0x200 .. rsp - 0x180) (16 qwords)
  "  mov r9, 0x200\n"
  "2:\n"
  "  mov rax, r11\n"
  "  or rax, r9\n"
  "  mov rsi, rsp\n"
  "  sub rsi, r9\n"
  "  mov [rsi], rax\n"
  "  sub r9, 8\n"
  "  cmp r9, 0x180\n"
  "  ja 2b\n"

  // Dispatch mode
  "  cmp rdx, 0\n"
  "  je 10f\n"
  "  cmp rdx, 1\n"
  "  je 11f\n"
  "  cmp rdx, 2\n"
  "  je 12f\n"
  "  jmp 13f\n"

  // Mode 0: misaligned scalar load + store + stosq (crosses 16-byte boundary via register)
  "10:\n"
  "  mov rax, [rcx]\n"
  "  add rax, 0x101\n"
  "  mov [rcx], rax\n"
  "  mov rdi, rcx\n"
  "  add rax, 0x202\n"
  "  stosq\n"
  "  jmp 20f\n"

  // Mode 1: misaligned atomic xchg + lock xadd (crosses 16-byte boundary)
  "11:\n"
  "  mov rax, 0x1122334455667788\n"
  "  xchg [rcx], rax\n"
  "  mov rax, 0x33\n"
  "  lock xadd [rcx], rax\n"
  "  jmp 20f\n"

  // Mode 2: byte-wise SMC write into an already-translated RWX page
  "12:\n"
  "  mov byte ptr [rcx], 0x42\n"
  "  mov byte ptr [rcx+1], 0x24\n"
  "  jmp 20f\n"

  // Mode 3: guest read AV (2-byte mov eax, [rcx]) handled and skipped by VEH.
  // Save our exact RSP in [r8] before faulting (if r8 != 0) or compare via rdx/rax?
  // Store exact RSP in r12? Keep ABI clean: save in [rsp - 0x3800] (below Wine's VEH frame).
  "13:\n"
  "  mov [rsp - 0x3800], rsp\n"
  ".globl ul_probe_av_at\n"
  "ul_probe_av_at:\n"
  "  .byte 0x8b, 0x01\n"   // mov eax, [rcx]
  "  mov rax, [rsp - 0x3800]\n"
  "  cmp rax, rsp\n"
  "  je 20f\n"
  "  mov rax, 0xdead\n"
  "  pop rsi\n"
  "  pop rdi\n"
  "  ret\n"

  // Verify canaries
  "20:\n"
  "  xor eax, eax\n"       // clobber count
  "  xor r10d, r10d\n"     // first clobbered offset
  "  mov r9, 0x600\n"
  "21:\n"
  "  mov rdx, r11\n"
  "  or rdx, r9\n"
  "  mov rsi, rsp\n"
  "  sub rsi, r9\n"
  "  cmp [rsi], rdx\n"
  "  je 22f\n"
  "  inc rax\n"
  "  test r10, r10\n"
  "  jnz 22f\n"
  "  mov r10, r9\n"
  "22:\n"
  "  sub r9, 8\n"
  "  cmp r9, 0x500\n"
  "  ja 21b\n"

  "  mov r9, 0x200\n"
  "23:\n"
  "  mov rdx, r11\n"
  "  or rdx, r9\n"
  "  mov rsi, rsp\n"
  "  sub rsi, r9\n"
  "  cmp [rsi], rdx\n"
  "  je 24f\n"
  "  inc rax\n"
  "  test r10, r10\n"
  "  jnz 24f\n"
  "  mov r10, r9\n"
  "24:\n"
  "  sub r9, 8\n"
  "  cmp r9, 0x180\n"
  "  ja 23b\n"

  "  test r8, r8\n"
  "  jz 25f\n"
  "  mov [r8], r10\n"
  "25:\n"
  "  pop rsi\n"
  "  pop rdi\n"
  "  ret\n"
  ".globl ul_probe_end\n"
  "ul_probe_end:\n"
  ".att_syntax prefix\n"
);
// clang-format on

// Pre-commit stack pages below RSP so we never hit a stack guard page when writing RSP - 0x600..0x3000.
__attribute__((noinline)) static void precommit_stack(void) {
  volatile unsigned char buf[32768];
  for (size_t i = 0; i < sizeof buf; i += 4096) buf[i] = (unsigned char)i;
}

static volatile ULONG_PTR g_av_expected_rip;
static volatile ULONG_PTR g_av_seen_rsp;
static volatile LONG g_av_hits;

static LONG CALLBACK av_veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
      e->ContextRecord->Rip == g_av_expected_rip) {
    InterlockedIncrement(&g_av_hits);
    g_av_seen_rsp = (ULONG_PTR)e->ContextRecord->Rsp;
    e->ContextRecord->Rip += 2;  // skip 2-byte `mov eax, [rcx]`
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

static probe_fn clone_to_rwx(size_t *out_av_off) {
  size_t len = (size_t)(ul_probe_end - (char *)ul_probe_start);
  unsigned char *p = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  if (!p) return NULL;
  memcpy(p, (const void *)ul_probe_start, len);
  if (out_av_off) *out_av_off = (size_t)(ul_probe_av_at - (char *)ul_probe_start);
  return (probe_fn)p;
}

static int verify_no_pdata(void *fn, const char *label) {
  DWORD64 img = 0;
  PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry((DWORD64)fn, &img, NULL);
  if (rf != NULL) {
    printf("INFO unwindless_below_rsp.%s unexpectedly has .pdata rf=%p\n", label, (void *)rf);
    return 0;
  }
  return 1;
}

static __attribute__((aligned(64))) unsigned char g_heap_buf[128];

static int run_one(probe_fn fn, size_t av_off, int is_rwx, uint64_t mode, const char *label) {
  if (!verify_no_pdata((void *)fn, label)) return 9;
  precommit_stack();

  if (mode == 0) {  // misaligned scalar load/store/stosq across 16 B
    memset(g_heap_buf, 0, sizeof g_heap_buf);
    uint64_t *unaligned = (uint64_t *)(g_heap_buf + 13);
    *unaligned = 0x1000;
    for (int i = 0; i < 64; i++) {
      uint64_t first = 0;
      uint64_t clob = fn(unaligned, 0, &first);
      if (clob != 0) {
        printf("INFO unwindless_below_rsp.%s iter=%d clobbered=%llu first_off=-0x%llx (%s)\n", label, i,
               (unsigned long long)clob, (unsigned long long)first, is_rwx ? "rwx" : "img");
        return 11;
      }
    }
    uint64_t want = 0x1000 + 64ull * (0x101 + 0x202);
    if (*unaligned != want) {
      printf("INFO unwindless_below_rsp.%s val=%#llx want=%#llx\n", label, (unsigned long long)*unaligned,
             (unsigned long long)want);
      return 12;
    }
    return 0;
  }

  if (mode == 1) {  // misaligned atomic xchg + lock xadd across 16 B
    memset(g_heap_buf, 0, sizeof g_heap_buf);
    uint64_t *unaligned = (uint64_t *)(g_heap_buf + 13);
    for (int i = 0; i < 64; i++) {
      *unaligned = 0;
      uint64_t first = 0;
      uint64_t clob = fn(unaligned, 1, &first);
      if (clob != 0) {
        printf("INFO unwindless_below_rsp.%s iter=%d clobbered=%llu first_off=-0x%llx (%s)\n", label, i,
               (unsigned long long)clob, (unsigned long long)first, is_rwx ? "rwx" : "img");
        return 11;
      }
      if (*unaligned != 0x1122334455667788ull + 0x33ull) {
        printf("INFO unwindless_below_rsp.%s iter=%d val=%#llx\n", label, i, (unsigned long long)*unaligned);
        return 12;
      }
    }
    return 0;
  }

  if (mode == 2) {  // byte-wise SMC write into an already-translated RWX page
    unsigned char *tgt = t_alloc(4096, PAGE_EXECUTE_READWRITE);
    if (!tgt) return 9;
    for (int i = 0; i < 32; i++) {
      emit_mov_eax_ret(tgt, 0x11110000u + (uint32_t)i);
      uint32_t before = ((fn_u32)tgt)();  // translate & write-protect page
      if (before != 0x11110000u + (uint32_t)i) return 12;
      uint64_t first = 0;
      // tgt + 1 is the low 2 bytes of the mov eax, imm32 immediate -> byte-wise SMC!
      uint64_t clob = fn(tgt + 1, 2, &first);
      uint32_t after = ((fn_u32)tgt)();
      if (clob != 0) {
        printf("INFO unwindless_below_rsp.%s iter=%d clobbered=%llu first_off=-0x%llx after=%#x (%s)\n", label, i,
               (unsigned long long)clob, (unsigned long long)first, after, is_rwx ? "rwx" : "img");
        VirtualFree(tgt, 0, MEM_RELEASE);
        return 11;
      }
      if (after != 0x11112442u) {
        printf("INFO unwindless_below_rsp.%s iter=%d stale after=%#x want=0x11112442\n", label, i, after);
        VirtualFree(tgt, 0, MEM_RELEASE);
        return 12;
      }
    }
    VirtualFree(tgt, 0, MEM_RELEASE);
    return 0;
  }

  if (mode == 3) {  // guest AV + VEH resume in unwindless code
    g_av_hits = 0;
    g_av_seen_rsp = 0;
    g_av_expected_rip = (ULONG_PTR)((const char *)fn + av_off);
    void *vh = AddVectoredExceptionHandler(1, av_veh);
    uint64_t first = 0;
    uint64_t clob = fn(NULL, 3, &first);
    RemoveVectoredExceptionHandler(vh);
    printf("INFO unwindless_below_rsp.%s hits=%ld veh_rsp=%p clob=%llu first_off=-0x%llx\n", label, (long)g_av_hits,
           (void *)g_av_seen_rsp, (unsigned long long)clob, (unsigned long long)first);
    if (g_av_hits != 1 || g_av_seen_rsp == 0 || clob == 0xdead) return 11;
    return 0;
  }
  return 9;
}

static int run_case(const char *c) {
  size_t av_off = (size_t)(ul_probe_av_at - (char *)ul_probe_start);
  if (!strcmp(c, "img_misaligned_rw")) return run_one(ul_probe_start, av_off, 0, 0, c);
  if (!strcmp(c, "img_misaligned_atomic")) return run_one(ul_probe_start, av_off, 0, 1, c);
  if (!strcmp(c, "img_smc_write")) return run_one(ul_probe_start, av_off, 0, 2, c);
  if (!strcmp(c, "img_veh_av")) return run_one(ul_probe_start, av_off, 0, 3, c);

  size_t rwx_av_off = 0;
  probe_fn rwx = clone_to_rwx(&rwx_av_off);
  if (!rwx) return 9;
  int rc = 9;
  if (!strcmp(c, "rwx_misaligned_rw")) rc = run_one(rwx, rwx_av_off, 1, 0, c);
  else if (!strcmp(c, "rwx_misaligned_atomic")) rc = run_one(rwx, rwx_av_off, 1, 1, c);
  else if (!strcmp(c, "rwx_smc_write")) rc = run_one(rwx, rwx_av_off, 1, 2, c);
  else if (!strcmp(c, "rwx_veh_av")) rc = run_one(rwx, rwx_av_off, 1, 3, c);
  VirtualFree((void *)rwx, 0, MEM_RELEASE);
  return rc;
}

int main(int argc, char **argv) {
  static const char *const cases[] = {
      "img_misaligned_rw", "img_misaligned_atomic", "img_smc_write", "img_veh_av",
      "rwx_misaligned_rw", "rwx_misaligned_atomic", "rwx_smc_write", "rwx_veh_av",
  };
  if (argc >= 3 && !strcmp(argv[1], "child")) {
    t_child_init("unwindless_below_rsp");
    T_SUB = 1;
    return run_case(argv[2]);
  }
  t_begin("unwindless_below_rsp", 120000);
  t_run_cases(cases, sizeof cases / sizeof *cases, 30000);
  return t_end();
}
