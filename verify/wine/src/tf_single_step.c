// tf_single_step: TF (0x100) / #DB / INT1 (ICEBP) single-stepping and VEH re-entry/nesting.
// Regression test for the Far Cry 4 / Ubisoft Connect bug class (commits 973ce6d, 202d745):
//   - POPFQ setting TF=1 must step one instruction and raise EXCEPTION_SINGLE_STEP at the next RIP.
//   - TF must be cleared in both the delivered CONTEXT and the live ARM64EC state before invoking
//     x64 handlers (otherwise the VEH itself is single-stepped -> infinite #DB recursion / stack overflow).
//   - VEH re-arming TF in ContextRecord->EFlags steps through a multi-instruction chain cleanly.
//   - INT1 (0xF1) raises EXCEPTION_SINGLE_STEP at the following instruction with TF clear.
//   - Nested exception inside a #DB VEH and arming TF from an AV VEH both work cleanly.
//   - A fault on a TF-stepped instruction wins over #DB (fault delivered at faulting RIP, not #DB).
//
// Each case runs in a child process so a stack overflow or hang cannot hide other cases.
#include "common.h"

extern void tf_step_one(uint64_t *out_rax);
extern char tf_step_one_after[];

extern uint64_t tf_chain_fn(uint64_t x);
extern char tf_c0[], tf_c1[], tf_c2[], tf_c3[], tf_c4[], tf_c5[], tf_c6[], tf_c7[], tf_c8[], tf_c9[];

extern uint32_t tf_int1_fn(void);
extern char tf_int1_after[];

extern void tf_nested_int3_fn(void);
extern char tf_nested_int3_at[];

extern uint32_t tf_av_arm_fn(void *bad_ptr);
extern char tf_av_arm_at[], tf_av_arm_step[], tf_av_arm_after[];

extern uint32_t tf_fp_fn(void *bad_ptr);
extern char tf_fp_av_at[];

// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".text\n"

  ".globl tf_step_one\n"
  "tf_step_one:\n"
  "  xor eax, eax\n"
  "  pushfq\n"
  "  or qword ptr [rsp], 0x100\n"
  "  popfq\n"
  "  mov eax, 0x12345678\n"
  ".globl tf_step_one_after\n"
  "tf_step_one_after:\n"
  "  nop\n"
  "  mov [rcx], rax\n"
  "  ret\n"

  ".globl tf_chain_fn\n"
  "tf_chain_fn:\n"
  "  mov rax, rcx\n"
  "  pushfq\n"
  "  or qword ptr [rsp], 0x100\n"
  "  popfq\n"
  ".globl tf_c0\n"
  "tf_c0: add rax, 0x11\n"
  ".globl tf_c1\n"
  "tf_c1: xor rax, 0x22\n"
  ".globl tf_c2\n"
  "tf_c2: shl rax, 1\n"
  ".globl tf_c3\n"
  "tf_c3: add rax, 3\n"
  ".globl tf_c4\n"
  "tf_c4: lea rax, [rax + rax*2]\n"
  ".globl tf_c5\n"
  "tf_c5: cmp rax, 0\n"
  ".globl tf_c6\n"
  "tf_c6: je tf_c8\n"
  ".globl tf_c7\n"
  "tf_c7: add rax, 7\n"
  ".globl tf_c8\n"
  "tf_c8: nop\n"
  ".globl tf_c9\n"
  "tf_c9: ret\n"

  ".globl tf_int1_fn\n"
  "tf_int1_fn:\n"
  "  mov eax, 0x11223344\n"
  "  .byte 0xf1\n"
  ".globl tf_int1_after\n"
  "tf_int1_after:\n"
  "  xor eax, 0x55667788\n"
  "  ret\n"

  ".globl tf_nested_int3_fn\n"
  "tf_nested_int3_fn:\n"
  ".globl tf_nested_int3_at\n"
  "tf_nested_int3_at:\n"
  "  int3\n"
  "  ret\n"

  ".globl tf_av_arm_fn\n"
  "tf_av_arm_fn:\n"
  "  xor eax, eax\n"
  ".globl tf_av_arm_at\n"
  "tf_av_arm_at:\n"
  "  mov eax, [rcx]\n"      // 2 bytes: 8b 01
  ".globl tf_av_arm_step\n"
  "tf_av_arm_step:\n"
  "  add eax, 0x23\n"
  ".globl tf_av_arm_after\n"
  "tf_av_arm_after:\n"
  "  nop\n"
  "  ret\n"

  ".globl tf_fp_fn\n"
  "tf_fp_fn:\n"
  "  xor eax, eax\n"
  "  pushfq\n"
  "  or qword ptr [rsp], 0x100\n"
  "  popfq\n"
  ".globl tf_fp_av_at\n"
  "tf_fp_av_at:\n"
  "  mov eax, [rcx]\n"      // 2 bytes: 8b 01 -> faults before completing
  "  nop\n"
  "  ret\n"

  ".att_syntax prefix\n"
);
// clang-format on

static volatile LONG g_depth, g_max_depth;
static volatile LONG g_db_hits, g_av_hits, g_bp_hits;
static volatile ULONG_PTR g_last_rip;
static volatile uint64_t g_last_rax;
static volatile DWORD g_last_eflags;
static volatile int g_tf_leaked;
static volatile uint64_t g_edit_xor;

static void depth_enter(void) {
  LONG d = InterlockedIncrement(&g_depth);
  LONG m = g_max_depth;
  while (d > m) {
    LONG prev = InterlockedCompareExchange(&g_max_depth, d, m);
    if (prev == m) break;
    m = prev;
  }
}
static void depth_leave(void) { InterlockedDecrement(&g_depth); }

// --- Case 1: popfq_tf_step ---
static LONG CALLBACK veh_one(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
  depth_enter();
  if (g_depth > 8) ExitProcess(11);
  CONTEXT *c = e->ContextRecord;
  if (c->EFlags & 0x100) g_tf_leaked++;
  g_last_rip = (ULONG_PTR)c->Rip;
  g_last_rax = c->Rax;
  g_last_eflags = c->EFlags;
  c->Rax ^= g_edit_xor;
  InterlockedIncrement(&g_db_hits);
  depth_leave();
  return EXCEPTION_CONTINUE_EXECUTION;
}

// --- Case 2: multi_step_chain ---
#define MAX_CHAIN 32
static ULONG_PTR g_chain_rips[MAX_CHAIN];
static volatile LONG g_chain_n;
static LONG CALLBACK veh_chain(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
  depth_enter();
  if (g_depth > 8) ExitProcess(11);
  CONTEXT *c = e->ContextRecord;
  if (c->EFlags & 0x100) g_tf_leaked++;
  LONG idx = InterlockedIncrement(&g_chain_n) - 1;
  if (idx < MAX_CHAIN) g_chain_rips[idx] = (ULONG_PTR)c->Rip;
  if (c->Rip != (DWORD64)tf_c8 && idx < 16) c->EFlags |= 0x100;
  depth_leave();
  return EXCEPTION_CONTINUE_EXECUTION;
}

// --- Case 4: veh_nested_exception ---
static volatile int g_do_nested;
static LONG CALLBACK veh_nested(EXCEPTION_POINTERS *e) {
  DWORD code = e->ExceptionRecord->ExceptionCode;
  CONTEXT *c = e->ContextRecord;
  if (code == EXCEPTION_BREAKPOINT && c->Rip == (DWORD64)tf_nested_int3_at) {
    depth_enter();
    if (c->EFlags & 0x100) g_tf_leaked++;
    InterlockedIncrement(&g_bp_hits);
    c->Rip += 1;
    depth_leave();
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  if (code == EXCEPTION_ACCESS_VIOLATION && c->Rip == (DWORD64)tf_av_arm_at) {
    depth_enter();
    InterlockedIncrement(&g_av_hits);
    c->Rax = 0x100;
    c->Rip = (DWORD64)tf_av_arm_step;
    c->EFlags |= 0x100;  // arm TF to single-step the resumed instruction
    depth_leave();
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  if (code == EXCEPTION_SINGLE_STEP) {
    depth_enter();
    if (g_depth > 8) ExitProcess(11);
    if (c->EFlags & 0x100) g_tf_leaked++;
    InterlockedIncrement(&g_db_hits);
    g_last_rip = (ULONG_PTR)c->Rip;
    g_last_rax = c->Rax;
    if (g_do_nested) {
      g_do_nested = 0;
      tf_nested_int3_fn();  // triggers depth-2 EXCEPTION_BREAKPOINT inside depth-1 #DB VEH
      c->Rax ^= 0x5a5a;
    }
    depth_leave();
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

// --- Case 5: tf_fault_priority ---
static volatile LONG g_order_first;  // 1 = AV first, 2 = DB first
static LONG CALLBACK veh_fp(EXCEPTION_POINTERS *e) {
  DWORD code = e->ExceptionRecord->ExceptionCode;
  CONTEXT *c = e->ContextRecord;
  if (code == EXCEPTION_ACCESS_VIOLATION && c->Rip == (DWORD64)tf_fp_av_at) {
    if (!g_order_first) g_order_first = 1;
    InterlockedIncrement(&g_av_hits);
    c->Rax = 0x7777;
    c->Rip += 2;
    c->EFlags &= ~0x100u;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  if (code == EXCEPTION_SINGLE_STEP) {
    if (!g_order_first) g_order_first = 2;
    g_last_rip = (ULONG_PTR)c->Rip;
    InterlockedIncrement(&g_db_hits);
    c->EFlags &= ~0x100u;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

static void reset_counters(void) {
  g_depth = g_max_depth = 0;
  g_db_hits = g_av_hits = g_bp_hits = 0;
  g_last_rip = 0;
  g_last_rax = 0;
  g_last_eflags = 0;
  g_tf_leaked = 0;
  g_edit_xor = 0;
  g_chain_n = 0;
  g_do_nested = 0;
  g_order_first = 0;
}

static uint64_t chain_ref(uint64_t x) {
  x += 0x11;
  x ^= 0x22;
  x <<= 1;
  x += 3;
  x *= 3;
  if (x != 0) x += 7;
  return x;
}

static int run_case(const char *c) {
  reset_counters();
  if (!strcmp(c, "popfq_tf_step")) {
    void *vh = AddVectoredExceptionHandler(1, veh_one);
    uint64_t out = 0;
    tf_step_one(&out);
    RemoveVectoredExceptionHandler(vh);
    if (g_db_hits != 1 || g_max_depth != 1 || g_tf_leaked || g_last_rip != (ULONG_PTR)tf_step_one_after ||
        g_last_rax != 0x12345678 || out != 0x12345678) {
      printf("INFO tf_single_step.popfq_tf_step hits=%ld maxd=%ld leaked=%d rip=%p want=%p rax=%#llx out=%#llx\n",
             (long)g_db_hits, (long)g_max_depth, g_tf_leaked, (void *)g_last_rip, (void *)tf_step_one_after,
             (unsigned long long)g_last_rax, (unsigned long long)out);
      return 11;
    }
    return 0;
  }
  if (!strcmp(c, "multi_step_chain")) {
    void *vh = AddVectoredExceptionHandler(1, veh_chain);
    uint64_t got = tf_chain_fn(0x100);
    RemoveVectoredExceptionHandler(vh);
    uint64_t want = chain_ref(0x100);
    ULONG_PTR exp[8] = {(ULONG_PTR)tf_c1, (ULONG_PTR)tf_c2, (ULONG_PTR)tf_c3, (ULONG_PTR)tf_c4,
                        (ULONG_PTR)tf_c5, (ULONG_PTR)tf_c6, (ULONG_PTR)tf_c7, (ULONG_PTR)tf_c8};
    int rip_bad = 0;
    for (int i = 0; i < 8; i++)
      if (i >= g_chain_n || g_chain_rips[i] != exp[i]) rip_bad++;
    if (g_chain_n != 8 || rip_bad || g_max_depth != 1 || g_tf_leaked || got != want) {
      printf("INFO tf_single_step.multi_step_chain n=%ld rip_bad=%d maxd=%ld leaked=%d got=%#llx want=%#llx\n",
             (long)g_chain_n, rip_bad, (long)g_max_depth, g_tf_leaked, (unsigned long long)got,
             (unsigned long long)want);
      for (int i = 0; i < g_chain_n && i < 12; i++)
        printf("INFO tf_single_step.chain[%d] got=%p exp=%p\n", i, (void *)g_chain_rips[i],
               i < 8 ? (void *)exp[i] : NULL);
      return 11;
    }
    return 0;
  }
  if (!strcmp(c, "int1_icebp")) {
    void *vh = AddVectoredExceptionHandler(1, veh_one);
    uint32_t r = tf_int1_fn();
    RemoveVectoredExceptionHandler(vh);
    uint32_t want = 0x11223344u ^ 0x55667788u;
    if (g_db_hits != 1 || g_max_depth != 1 || g_tf_leaked || g_last_rip != (ULONG_PTR)tf_int1_after ||
        g_last_rax != 0x11223344 || r != want) {
      printf("INFO tf_single_step.int1_icebp hits=%ld maxd=%ld leaked=%d rip=%p want=%p rax=%#llx r=%#x want=%#x\n",
             (long)g_db_hits, (long)g_max_depth, g_tf_leaked, (void *)g_last_rip, (void *)tf_int1_after,
             (unsigned long long)g_last_rax, r, want);
      return 11;
    }
    return 0;
  }
  if (!strcmp(c, "veh_nested_exception")) {
    void *vh = AddVectoredExceptionHandler(1, veh_nested);
    // Part A: nested INT3 inside #DB VEH
    g_do_nested = 1;
    uint64_t out = 0;
    tf_step_one(&out);
    if (g_db_hits != 1 || g_bp_hits != 1 || g_max_depth != 2 || g_tf_leaked || out != (0x12345678u ^ 0x5a5au)) {
      printf("INFO tf_single_step.nested_A db=%ld bp=%ld maxd=%ld leaked=%d out=%#llx\n", (long)g_db_hits,
             (long)g_bp_hits, (long)g_max_depth, g_tf_leaked, (unsigned long long)out);
      RemoveVectoredExceptionHandler(vh);
      return 11;
    }
    // Part B: AV VEH arms TF to single-step resumed instruction
    g_db_hits = g_av_hits = g_max_depth = 0;
    g_last_rip = 0;
    g_last_rax = 0;
    uint32_t r = tf_av_arm_fn(NULL);
    RemoveVectoredExceptionHandler(vh);
    if (g_av_hits != 1 || g_db_hits != 1 || g_max_depth != 1 || g_tf_leaked ||
        g_last_rip != (ULONG_PTR)tf_av_arm_after || g_last_rax != 0x123 || r != 0x123) {
      printf("INFO tf_single_step.nested_B av=%ld db=%ld maxd=%ld leaked=%d rip=%p want=%p rax=%#llx r=%#x\n",
             (long)g_av_hits, (long)g_db_hits, (long)g_max_depth, g_tf_leaked, (void *)g_last_rip,
             (void *)tf_av_arm_after, (unsigned long long)g_last_rax, r);
      return 11;
    }
    return 0;
  }
  if (!strcmp(c, "tf_fault_priority")) {
    void *vh = AddVectoredExceptionHandler(1, veh_fp);
    uint32_t r = tf_fp_fn(NULL);
    RemoveVectoredExceptionHandler(vh);
    if (g_order_first != 1 || g_av_hits != 1 || g_db_hits != 0 || r != 0x7777) {
      printf("INFO tf_single_step.tf_fault_priority first=%ld av=%ld db=%ld db_rip=%p av_at=%p r=%#x\n",
             (long)g_order_first, (long)g_av_hits, (long)g_db_hits, (void *)g_last_rip, (void *)tf_fp_av_at, r);
      return 11;
    }
    return 0;
  }
  if (!strcmp(c, "tf_stress")) {
    void *vh = AddVectoredExceptionHandler(1, veh_one);
    for (uint32_t i = 0; i < 500; i++) {
      g_db_hits = 0;
      g_edit_xor = (uint64_t)(i + 1);
      uint64_t out = 0;
      tf_step_one(&out);
      if (g_db_hits != 1 || out != (0x12345678ull ^ (i + 1)) || g_max_depth != 1 || g_tf_leaked) {
        printf("INFO tf_single_step.tf_stress step_one fail i=%u hits=%ld out=%#llx\n", i, (long)g_db_hits,
               (unsigned long long)out);
        RemoveVectoredExceptionHandler(vh);
        return 11;
      }
      g_db_hits = 0;
      g_edit_xor = 0;
      uint32_t r = tf_int1_fn();
      if (g_db_hits != 1 || r != (0x11223344u ^ 0x55667788u) || g_max_depth != 1 || g_tf_leaked) {
        printf("INFO tf_single_step.tf_stress int1 fail i=%u hits=%ld r=%#x\n", i, (long)g_db_hits, r);
        RemoveVectoredExceptionHandler(vh);
        return 11;
      }
    }
    RemoveVectoredExceptionHandler(vh);
    void *vh2 = AddVectoredExceptionHandler(1, veh_chain);
    for (uint32_t i = 0; i < 200; i++) {
      g_chain_n = 0;
      uint64_t got = tf_chain_fn(i + 1);
      if (g_chain_n != 8 || got != chain_ref(i + 1) || g_max_depth != 1 || g_tf_leaked) {
        printf("INFO tf_single_step.tf_stress chain fail i=%u n=%ld got=%#llx\n", i, (long)g_chain_n,
               (unsigned long long)got);
        RemoveVectoredExceptionHandler(vh2);
        return 11;
      }
    }
    RemoveVectoredExceptionHandler(vh2);
    return 0;
  }
  return 9;
}

int main(int argc, char **argv) {
  static const char *const cases[] = {"popfq_tf_step",        "multi_step_chain", "int1_icebp",
                                      "veh_nested_exception", "tf_fault_priority", "tf_stress"};
  if (argc >= 3 && !strcmp(argv[1], "child")) {
    t_child_init("tf_single_step");
    T_SUB = 1;
    return run_case(argv[2]);
  }
  t_begin("tf_single_step", 120000);
  t_run_cases(cases, sizeof cases / sizeof *cases, 30000);
  return t_end();
}
