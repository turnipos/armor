// wow64_smoke: 32-bit x86 (i686) WoW64 smoke test exercising libwow64armor.dll / libwow64fex.dll under Wine.
// Built with i686-w64-mingw32-clang (build.sh compiles wow64_*.c as 32-bit PE).
//
// Cases:
//   wow64_env         : sizeof(void*)==4, IsWow64Process==TRUE, heap, pipe I/O, qsort callback
//   smc_rwx           : 500x RWX code rewrites without FlushInstructionCache + inline SMC
//   commit_wx         : W^X flips with VirtualAlloc(MEM_COMMIT) over committed pages + RWX recommit
//   veh_resume        : read AV, int3, ud2, div-by-zero via 32-bit VEH with context check & edit
//   tf_single_step    : 32-bit pushfd/or 0x100/popfd single-step + INT1 (0xF1) (Ubisoft upc.exe class)
//   misaligned_atomic : 2 threads x 20k lock xadd crossing a 16-byte boundary (offset 14 mod 16)
//   suspend_df        : SuspendThread / GetThreadContext / ResumeThread vs worker with DF=1 and syscalls
#include "common.h"

#ifdef _WIN64
#error "wow64_smoke.c must be compiled as 32-bit i686 (i686-w64-mingw32-clang)"
#endif

static int cmp_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

// --- VEH probes (32-bit cdecl) ---
extern uint32_t __cdecl w32_av_fn(void *bad_ptr);
extern char w32_av_at[];
extern uint32_t __cdecl w32_int3_fn(void);
extern char w32_int3_at[];
extern uint32_t __cdecl w32_ud2_fn(void);
extern char w32_ud2_at[];
extern uint32_t __cdecl w32_div0_fn(void);
extern char w32_div0_at[];
extern uint32_t __cdecl w32_tf_step_fn(void);
extern char w32_tf_step_after[];
extern uint32_t __cdecl w32_int1_fn(void);
extern char w32_int1_after[];

// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".text\n"

  ".globl _w32_av_fn\n"
  "_w32_av_fn:\n"
  "  push ebx\n  push esi\n  push edi\n"
  "  mov ecx, [esp+16]\n"
  "  mov eax, 0x11112222\n"
  "  mov ebx, 0x33334444\n"
  "  mov edx, 0x55556666\n"
  "  mov esi, 0x77778888\n"
  "  mov edi, 0x9999aaaa\n"
  ".globl _w32_av_at\n"
  "_w32_av_at:\n"
  "  .byte 0x8b, 0x01\n"   // mov eax, [ecx]
  "  xor eax, ebx\n"
  "  pop edi\n  pop esi\n  pop ebx\n"
  "  ret\n"

  ".globl _w32_int3_fn\n"
  "_w32_int3_fn:\n"
  "  mov eax, 0x100\n"
  ".globl _w32_int3_at\n"
  "_w32_int3_at:\n"
  "  int3\n"
  "  add eax, 0x20\n"
  "  ret\n"

  ".globl _w32_ud2_fn\n"
  "_w32_ud2_fn:\n"
  "  mov eax, 0x200\n"
  ".globl _w32_ud2_at\n"
  "_w32_ud2_at:\n"
  "  ud2\n"
  "  add eax, 0x30\n"
  "  ret\n"

  ".globl _w32_div0_fn\n"
  "_w32_div0_fn:\n"
  "  mov eax, 42\n"
  "  xor edx, edx\n"
  "  xor ecx, ecx\n"
  ".globl _w32_div0_at\n"
  "_w32_div0_at:\n"
  "  div ecx\n"            // 2 bytes: f7 f1
  "  add eax, 1\n"
  "  ret\n"

  ".globl _w32_tf_step_fn\n"
  "_w32_tf_step_fn:\n"
  "  xor eax, eax\n"
  "  pushfd\n"
  "  or dword ptr [esp], 0x100\n"
  "  popfd\n"
  "  mov eax, 0x12345678\n"
  ".globl _w32_tf_step_after\n"
  "_w32_tf_step_after:\n"
  "  nop\n"
  "  ret\n"

  ".globl _w32_int1_fn\n"
  "_w32_int1_fn:\n"
  "  mov eax, 0x22334455\n"
  "  .byte 0xf1\n"
  ".globl _w32_int1_after\n"
  "_w32_int1_after:\n"
  "  xor eax, 0x11223344\n"
  "  ret\n"

  ".att_syntax prefix\n"
);
// clang-format on

static volatile LONG g_veh_hits, g_veh_bad, g_tf_depth, g_tf_max_depth, g_tf_leaked;
static volatile DWORD g_last_eip, g_last_eax;

static LONG CALLBACK w32_veh(EXCEPTION_POINTERS *e) {
  DWORD code = e->ExceptionRecord->ExceptionCode;
  CONTEXT *c = e->ContextRecord;
  if (code == EXCEPTION_ACCESS_VIOLATION && c->Eip == (DWORD)(ULONG_PTR)w32_av_at) {
    InterlockedIncrement(&g_veh_hits);
    if (c->Eax != 0x11112222u || c->Ebx != 0x33334444u || c->Edx != 0x55556666u || c->Esi != 0x77778888u ||
        c->Edi != 0x9999aaaau)
      InterlockedIncrement(&g_veh_bad);
    c->Eax = 0xabcdef01u;
    c->Eip += 2;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  if (code == EXCEPTION_BREAKPOINT && c->Eip == (DWORD)(ULONG_PTR)w32_int3_at) {
    InterlockedIncrement(&g_veh_hits);
    c->Eax = 0x500;
    c->Eip += 1;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  if (code == EXCEPTION_ILLEGAL_INSTRUCTION && c->Eip == (DWORD)(ULONG_PTR)w32_ud2_at) {
    InterlockedIncrement(&g_veh_hits);
    c->Eax = 0x600;
    c->Eip += 2;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  if (code == EXCEPTION_INT_DIVIDE_BY_ZERO && c->Eip == (DWORD)(ULONG_PTR)w32_div0_at) {
    InterlockedIncrement(&g_veh_hits);
    c->Eax = 0x700;
    c->Eip += 2;
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

static LONG CALLBACK w32_tf_veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
  LONG d = InterlockedIncrement(&g_tf_depth);
  if (d > g_tf_max_depth) g_tf_max_depth = d;
  if (d > 8) ExitProcess(11);
  CONTEXT *c = e->ContextRecord;
  if (c->EFlags & 0x100) InterlockedIncrement(&g_tf_leaked);
  g_last_eip = c->Eip;
  g_last_eax = c->Eax;
  InterlockedIncrement(&g_veh_hits);
  InterlockedDecrement(&g_tf_depth);
  return EXCEPTION_CONTINUE_EXECUTION;
}

// --- Misaligned atomic workers ---
static __attribute__((aligned(64))) unsigned char g_atom_buf[64];
static DWORD WINAPI atom_worker(void *p) {
  uint32_t *target = (uint32_t *)p;
  for (int i = 0; i < 20000; i++) {
    uint32_t one = 1;
    __asm__ volatile("lock xaddl %0, %1" : "+r"(one), "+m"(*target) : : "memory");
  }
  return 0;
}

// --- Suspend + DF worker ---
static volatile LONG g_stop;
static volatile LONG g_df_bad, g_df_iters;
static DWORD WINAPI df_worker(void *p) {
  (void)p;
  while (!g_stop) {
    uint32_t bad = 0;
    __asm__ volatile("std\n mov $4000, %%ecx\n"
                     "1: pushfd\n pop %%eax\n bt $10, %%eax\n jc 2f\n inc %0\n"
                     "2: dec %%ecx\n jnz 1b\n cld\n"
                     : "+r"(bad)
                     :
                     : "eax", "ecx", "cc", "memory");
    if (bad) InterlockedExchangeAdd(&g_df_bad, (LONG)bad);
    InterlockedIncrement(&g_df_iters);
    SwitchToThread();
  }
  return 0;
}

static int run_case(const char *c) {
  if (!strcmp(c, "wow64_env")) {
    BOOL is_w64 = FALSE;
    if (sizeof(void *) != 4) return 11;
    if (!IsWow64Process(GetCurrentProcess(), &is_w64) || !is_w64) {
      printf("INFO wow64_smoke.wow64_env IsWow64Process=%d\n", (int)is_w64);
      return 11;
    }
    uint32_t arr[32];
    for (uint32_t i = 0; i < 32; i++) arr[i] = 31 - i;
    qsort(arr, 32, sizeof *arr, cmp_u32);
    for (uint32_t i = 0; i < 32; i++)
      if (arr[i] != i) return 12;
    HANDLE pr, pw;
    if (!CreatePipe(&pr, &pw, NULL, 4096)) return 9;
    char msg[16] = "wow64-ok-12345!", got[16] = {0};
    DWORD nw = 0, nr = 0;
    BOOL ok = WriteFile(pw, msg, 15, &nw, NULL) && ReadFile(pr, got, 15, &nr, NULL);
    CloseHandle(pr);
    CloseHandle(pw);
    return (ok && nw == 15 && nr == 15 && !memcmp(msg, got, 15)) ? 0 : 12;
  }

  if (!strcmp(c, "smc_rwx")) {
    unsigned char *code = t_alloc(4096, PAGE_EXECUTE_READWRITE);
    if (!code) return 9;
    int bad = 0;
    for (uint32_t i = 0; i < 500; i++) {
      emit_mov_eax_ret(code, i * 7 + 3);
      if (((fn_u32)code)() != i * 7 + 3) bad++;
    }
    // Inline SMC (32-bit): mov al, byte [esp+4]; mov byte [imm32], al; mov eax, 0x12345600; ret
    unsigned char *inl = code + 256;
    uint32_t patch_addr = (uint32_t)(ULONG_PTR)(inl + 10);
    unsigned char seq[] = {
        0x8a, 0x44, 0x24, 0x04,                    // mov al, [esp+4]
        0xa2, 0,    0,    0,    0,                 // mov [patch_addr], al
        0xb8, 0x00, 0x56, 0x34, 0x12,              // mov eax, 0x12345600
        0xc3,                                      // ret
    };
    memcpy(seq + 5, &patch_addr, 4);
    memcpy(inl, seq, sizeof seq);
    typedef uint32_t(__cdecl * fn_inl)(uint32_t);
    int inl_bad = 0;
    for (uint32_t i = 0; i < 200; i++) {
      uint32_t r = ((fn_inl)inl)(i & 0xff);
      if (r != (0x12345600u | (i & 0xff))) inl_bad++;
    }
    VirtualFree(code, 0, MEM_RELEASE);
    if (bad || inl_bad) {
      printf("INFO wow64_smoke.smc_rwx bad=%d inl_bad=%d\n", bad, inl_bad);
      return 11;
    }
    return 0;
  }

  if (!strcmp(c, "commit_wx")) {
    unsigned char *p = t_alloc(65536, PAGE_READWRITE);
    if (!p) return 9;
    int bad = 0;
    for (uint32_t i = 0; i < 200; i++) {
      VirtualAlloc(p, 4096, MEM_COMMIT, PAGE_READWRITE);
      emit_mov_eax_ret(p + (i % 7) * 16, i * 11 + 5);
      VirtualAlloc(p, 4096, MEM_COMMIT, PAGE_EXECUTE_READ);
      if (((fn_u32)(p + (i % 7) * 16))() != i * 11 + 5) bad++;
    }
    VirtualFree(p, 0, MEM_RELEASE);
    unsigned char *q = t_alloc(65536, PAGE_EXECUTE_READWRITE);
    if (!q) return 9;
    for (uint32_t i = 0; i < 150; i++) {
      emit_mov_eax_ret(q, i);
      if (((fn_u32)q)() != i) bad++;
      VirtualAlloc(q, 4096, MEM_COMMIT, PAGE_EXECUTE_READWRITE);
      emit_mov_eax_ret(q, i + 9000);
      if (((fn_u32)q)() != i + 9000) bad++;
    }
    VirtualFree(q, 0, MEM_RELEASE);
    if (bad) printf("INFO wow64_smoke.commit_wx bad=%d\n", bad);
    return bad ? 11 : 0;
  }

  if (!strcmp(c, "veh_resume")) {
    g_veh_hits = g_veh_bad = 0;
    void *vh = AddVectoredExceptionHandler(1, w32_veh);
    uint32_t r_av = w32_av_fn(NULL);
    uint32_t r_bp = w32_int3_fn();
    uint32_t r_ud = w32_ud2_fn();
    uint32_t r_dv = w32_div0_fn();
    RemoveVectoredExceptionHandler(vh);
    int ok = (g_veh_hits == 4 && g_veh_bad == 0 && r_av == (0xabcdef01u ^ 0x33334444u) && r_bp == 0x520 &&
              r_ud == 0x630 && r_dv == 0x701);
    if (!ok)
      printf("INFO wow64_smoke.veh_resume hits=%ld bad=%ld av=%#x bp=%#x ud=%#x div=%#x\n", (long)g_veh_hits,
             (long)g_veh_bad, r_av, r_bp, r_ud, r_dv);
    return ok ? 0 : 11;
  }

  if (!strcmp(c, "tf_single_step")) {
    g_veh_hits = g_tf_depth = g_tf_max_depth = g_tf_leaked = 0;
    void *vh = AddVectoredExceptionHandler(1, w32_tf_veh);
    uint32_t r1 = w32_tf_step_fn();
    int ok1 = (g_veh_hits == 1 && g_tf_max_depth == 1 && !g_tf_leaked &&
               g_last_eip == (DWORD)(ULONG_PTR)w32_tf_step_after && g_last_eax == 0x12345678u && r1 == 0x12345678u);
    if (!ok1)
      printf("INFO wow64_smoke.tf_step hits=%ld maxd=%ld leaked=%ld eip=%#lx want=%#lx eax=%#lx r1=%#x\n",
             (long)g_veh_hits, (long)g_tf_max_depth, (long)g_tf_leaked, (unsigned long)g_last_eip,
             (unsigned long)(ULONG_PTR)w32_tf_step_after, (unsigned long)g_last_eax, r1);
    g_veh_hits = 0;
    g_last_eip = g_last_eax = 0;
    uint32_t r2 = w32_int1_fn();
    int ok2 = (g_veh_hits == 1 && g_tf_max_depth == 1 && !g_tf_leaked &&
               g_last_eip == (DWORD)(ULONG_PTR)w32_int1_after && g_last_eax == 0x22334455u &&
               r2 == (0x22334455u ^ 0x11223344u));
    if (!ok2)
      printf("INFO wow64_smoke.int1 hits=%ld maxd=%ld leaked=%ld eip=%#lx want=%#lx eax=%#lx r2=%#x\n",
             (long)g_veh_hits, (long)g_tf_max_depth, (long)g_tf_leaked, (unsigned long)g_last_eip,
             (unsigned long)(ULONG_PTR)w32_int1_after, (unsigned long)g_last_eax, r2);
    RemoveVectoredExceptionHandler(vh);
    return (ok1 && ok2) ? 0 : 11;
  }

  if (!strcmp(c, "misaligned_atomic")) {
    memset(g_atom_buf, 0, sizeof g_atom_buf);
    uint32_t *target = (uint32_t *)(g_atom_buf + 14);  // crosses 16-byte boundary (14..17)
    HANDLE h[2];
    for (int i = 0; i < 2; i++) h[i] = CreateThread(NULL, 0, atom_worker, target, 0, NULL);
    WaitForMultipleObjects(2, h, TRUE, INFINITE);
    CloseHandle(h[0]);
    CloseHandle(h[1]);
    if (*target != 40000u) {
      printf("INFO wow64_smoke.misaligned_atomic got=%u want=40000\n", *target);
      return 11;
    }
    return 0;
  }

  if (!strcmp(c, "suspend_df")) {
    g_stop = g_df_bad = g_df_iters = 0;
    HANDLE w = CreateThread(NULL, 0, df_worker, NULL, 0, NULL);
    Sleep(20);
    int bad_ctx = 0, ok_ctx = 0;
    for (int i = 0; i < 200; i++) {
      if (SuspendThread(w) == (DWORD)-1) { bad_ctx++; continue; }
      CONTEXT ctx;
      memset(&ctx, 0, sizeof ctx);
      ctx.ContextFlags = CONTEXT_FULL;
      if (!GetThreadContext(w, &ctx) || ctx.Eip == 0 || ctx.Esp == 0) bad_ctx++;
      else ok_ctx++;
      if (ResumeThread(w) == (DWORD)-1) bad_ctx++;
      Sleep(2);
    }
    g_stop = 1;
    WaitForSingleObject(w, 5000);
    CloseHandle(w);
    if (bad_ctx || g_df_bad || g_df_iters == 0) {
      printf("INFO wow64_smoke.suspend_df ok=%d bad_ctx=%d iters=%ld df_bad=%ld\n", ok_ctx, bad_ctx, (long)g_df_iters,
             (long)g_df_bad);
      return 11;
    }
    return 0;
  }
  return 9;
}

int main(int argc, char **argv) {
  static const char *const cases[] = {"wow64_env", "smc_rwx",           "commit_wx", "veh_resume",
                                      "tf_single_step", "misaligned_atomic", "suspend_df"};
  if (argc >= 3 && !strcmp(argv[1], "child")) {
    t_child_init("wow64_smoke");
    T_SUB = 1;
    return run_case(argv[2]);
  }
  t_begin("wow64_smoke", 120000);
  t_run_cases(cases, sizeof cases / sizeof *cases, 30000);
  return t_end();
}
