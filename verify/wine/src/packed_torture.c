// packed_torture: P1 combined hostile-packed-exe stress test under Wine ARM64EC.
// Combines the real-world failure modes of packed/DRM Windows x64 games:
//   1. mt_byte_smc_indirect     : dynamically allocated RWX region (no .pdata), multi-threaded byte-wise SMC +
//                                 polymorphic indirect jump dispatch + concurrent same-page data writer
//   2. dyn_rtl_unwind_ex        : RtlUnwindEx unwinding through dynamically-emitted RWX frames (with a
//                                 dynamically-registered language handler + nameless RWX tail-jump frame)
//   3. rwx_suspend_flags_regs   : concurrent SuspendThread / GetThreadContext / ResumeThread against a nameless
//                                 RWX victim checking DF, PF, AF, callee-saved GPRs and XMM6-15
//   4. armorcache_smc_roundtrip : two-process .armorcache save + reload round-trip over an image .text page
//                                 patched byte-wise via VirtualProtect RWX (patched code must never come back stale)
//   5. combined_torture         : all of the above running together in a nameless RWX region keeping live scratch
//                                 data below RSP (RSP - 0x600) while taking byte-wise SMC, misaligned atomics,
//                                 indirect jump dispatch, RtlUnwindEx, concurrent SuspendThread, and .armorcache
//                                 save + reload across two child processes.
#include "common.h"

// ============================================================================
// Image .text target on its own 4 KiB page for .armorcache + SMC round-trip
// ============================================================================
extern uint32_t pt_cache_target(void);
extern uint32_t pt_cache_clean(void);

// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".section .text$pt_cache,\"xr\"\n"
  ".p2align 12\n"
  ".globl pt_cache_target\n"
  "pt_cache_target:\n"
  "  mov eax, 0x10101010\n"
  "  ret\n"
  ".space 4090, 0x90\n"
  ".p2align 12\n"
  ".globl pt_cache_clean\n"
  "pt_cache_clean:\n"
  "  mov eax, 0x778899aa\n"
  "  ret\n"
  ".space 4090, 0x90\n"
  ".text\n"
  ".att_syntax prefix\n"
);
// clang-format on

// ============================================================================
// Helpers: emit x64 code & Windows x64 UNWIND_INFO
// ============================================================================
static unsigned char *emit_u8(unsigned char *p, uint8_t b) { *p++ = b; return p; }
static unsigned char *emit_u32(unsigned char *p, uint32_t v) { memcpy(p, &v, 4); return p + 4; }
static unsigned char *emit_u64(unsigned char *p, uint64_t v) { memcpy(p, &v, 8); return p + 8; }
static unsigned char *emit_bytes(unsigned char *p, const void *src, size_t n) {
  memcpy(p, src, n);
  return p + n;
}

typedef struct {
  uint8_t version_flags;
  uint8_t prolog_size;
  uint8_t code_count;
  uint8_t frame_reg_off;
  uint16_t codes[40];
} unwind_info_buf_t;

static uint16_t uw_code(uint8_t off, uint8_t op, uint8_t info) {
  return (uint16_t)off | ((uint16_t)((op & 0xf) | ((info & 0xf) << 4)) << 8);
}

// Pre-commit 32 KiB below RSP so live below-RSP scratch never hits a stack guard page.
__attribute__((noinline)) static void precommit_stack(void) {
  volatile unsigned char buf[32768];
  for (size_t i = 0; i < sizeof buf; i += 4096) buf[i] = (unsigned char)i;
}

// ============================================================================
// Case 1: mt_byte_smc_indirect
// ============================================================================
#define N_HANDLERS 8
#define SMC_ROUNDS 160

typedef uint32_t (*dispatch_fn)(void **table, uint64_t idx);

typedef struct {
  dispatch_fn disp;
  void *table[N_HANDLERS];
  unsigned char *handlers[N_HANDLERS];
  volatile uint32_t *data_word;
  volatile LONG gen;
  volatile LONG seen[2];
  volatile LONG stop;
  volatile LONG bad;
  volatile LONG64 calls;
} smc_ctx_t;

typedef struct { smc_ctx_t *sc; int id; } smc_runner_arg_t;

static DWORD WINAPI smc_runner_thread(void *p) {
  smc_runner_arg_t *ra = (smc_runner_arg_t *)p;
  smc_ctx_t *sc = ra->sc;
  int id = ra->id;
  while (!sc->stop) {
    LONG g = sc->gen;
    int all_match = 1;
    for (int h = 0; h < N_HANDLERS; h++) {
      uint32_t r = sc->disp(sc->table, (uint64_t)h);
      InterlockedIncrement64(&sc->calls);
      uint32_t want = 0x5a000000u | ((uint32_t)h << 16) | ((uint32_t)(g & 0xff) << 8) | (uint32_t)(g & 0xff);
      if (r != want) all_match = 0;
    }
    if (all_match) InterlockedExchange(&sc->seen[id], g);
  }
  return 0;
}

static DWORD WINAPI smc_data_writer(void *p) {
  smc_ctx_t *sc = (smc_ctx_t *)p;
  uint32_t x = 1;
  while (!sc->stop) {
    *sc->data_word = x++;
  }
  return 0;
}

static int run_mt_byte_smc_indirect(void) {
  unsigned char *mem = t_alloc(16384, PAGE_EXECUTE_READWRITE);
  if (!mem) return 9;
  DWORD64 img = 0;
  if (RtlLookupFunctionEntry((DWORD64)mem, &img, NULL) != NULL) return 9;

  smc_ctx_t sc;
  memset(&sc, 0, sizeof sc);
  // Page 0: 8 handlers at offsets 0, 64, ..., 448; data word at offset 1024 (same 4 KiB page!).
  for (int h = 0; h < N_HANDLERS; h++) {
    sc.handlers[h] = mem + h * 64;
    sc.table[h] = sc.handlers[h];
    emit_mov_eax_ret(sc.handlers[h], 0x5a000000u | ((uint32_t)h << 16));
  }
  sc.data_word = (volatile uint32_t *)(mem + 1024);

  // Page 1: polymorphic indirect jump dispatcher: `mov rax, [rcx + rdx*8]; jmp rax`
  unsigned char *d = mem + 4096;
  static const unsigned char disp_code[] = {0x48, 0x8b, 0x04, 0xd1, 0xff, 0xe0};
  memcpy(d, disp_code, sizeof disp_code);
  sc.disp = (dispatch_fn)d;

  // Warm up all handlers first so they're translated and indirect ICs / L1 are populated.
  for (int h = 0; h < N_HANDLERS; h++) {
    if (sc.disp(sc.table, (uint64_t)h) != (0x5a000000u | ((uint32_t)h << 16))) {
      VirtualFree(mem, 0, MEM_RELEASE);
      return 11;
    }
  }

  smc_runner_arg_t ra[2] = {{&sc, 0}, {&sc, 1}};
  HANDLE th[3];
  th[0] = CreateThread(NULL, 0, smc_runner_thread, &ra[0], 0, NULL);
  th[1] = CreateThread(NULL, 0, smc_runner_thread, &ra[1], 0, NULL);
  th[2] = CreateThread(NULL, 0, smc_data_writer, &sc, 0, NULL);

  int stalled = 0;
  for (LONG g = 1; g <= SMC_ROUNDS; g++) {
    uint8_t b = (uint8_t)(g & 0xff);
    // Byte-wise SMC: patch low two immediate bytes of every handler one byte at a time!
    for (int h = 0; h < N_HANDLERS; h++) {
      volatile uint8_t *imm = (volatile uint8_t *)(sc.handlers[h] + 1);
      imm[0] = b;
      imm[1] = b;
    }
    MemoryBarrier();
    InterlockedExchange(&sc.gen, g);
    DWORD t0 = GetTickCount();
    while (sc.seen[0] < g || sc.seen[1] < g) {
      if (GetTickCount() - t0 > 5000) {
        stalled = 1;
        printf("INFO packed_torture.mt_byte_smc_indirect STALL at gen=%ld seen0=%ld seen1=%ld calls=%lld\n", (long)g,
               (long)sc.seen[0], (long)sc.seen[1], (long long)sc.calls);
        break;
      }
      SwitchToThread();
    }
    if (stalled) break;
  }

  sc.stop = 1;
  WaitForMultipleObjects(3, th, TRUE, 5000);
  for (int i = 0; i < 3; i++) CloseHandle(th[i]);
  VirtualFree(mem, 0, MEM_RELEASE);
  return stalled ? 11 : 0;
}

// ============================================================================
// Case 2: dyn_rtl_unwind_ex
// ============================================================================
typedef struct {
  uint64_t gpr[10];  // rax rbx rbp rsi rdi r12 r13 r14 r15 rsp
  uint8_t xmm[10][16];
  uint64_t body_rsp;
} unw_regs_t;

static volatile LONG g_pt_handler_calls;
static EXCEPTION_DISPOSITION pt_unwind_handler(EXCEPTION_RECORD *rec, void *frame, CONTEXT *ctx, void *dc) {
  (void)frame; (void)ctx; (void)dc;
  if (rec->ExceptionFlags & EXCEPTION_UNWINDING) InterlockedIncrement(&g_pt_handler_calls);
  return ExceptionContinueSearch;
}

static const uint8_t g_xmm_pat[10][16] = {
    {0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x6f},
    {0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0x7f},
    {0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f},
    {0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b, 0x9c, 0x9d, 0x9e, 0x9f},
    {0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf},
    {0xb0, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf},
    {0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf},
    {0xd0, 0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xdb, 0xdc, 0xdd, 0xde, 0xdf},
    {0xe0, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xeb, 0xec, 0xed, 0xee, 0xef},
    {0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff},
};

// Emit the prologue shared by dyn_outer and dyn_do_unwind:
//   push rbp, rbx, rsi, rdi, r12, r13, r14, r15 ; sub rsp, alloc_sz ; movaps [rsp+0x30+16*k], xmm(6+k)
// Fills `uw` with exact Windows x64 UNWIND_INFO.
static unsigned char *emit_full_prologue(unsigned char *start, uint32_t alloc_sz, unwind_info_buf_t *uw,
                                         uint8_t flags, uint32_t handler_rva) {
  unsigned char *p = start;
  static const uint8_t pushes[] = {0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57};
  p = emit_bytes(p, pushes, sizeof pushes);
  // sub rsp, imm32 (48 81 ec <imm32>)
  p = emit_u8(p, 0x48); p = emit_u8(p, 0x81); p = emit_u8(p, 0xec); p = emit_u32(p, alloc_sz);
  uint8_t off_sub = (uint8_t)(p - start);
  uint8_t xmm_off[10];
  for (int k = 0; k < 10; k++) {
    int reg = 6 + k;
    uint32_t disp = 0x30u + (uint32_t)k * 16u;
    // movaps [rsp+disp32], xmm(reg): [44] 0f 29 <modrm> 24 <disp32>
    if (reg >= 8) p = emit_u8(p, 0x44);
    p = emit_u8(p, 0x0f); p = emit_u8(p, 0x29);
    p = emit_u8(p, (uint8_t)(0x84 | ((reg & 7) << 3)));
    p = emit_u8(p, 0x24);
    p = emit_u32(p, disp);
    xmm_off[k] = (uint8_t)(p - start);
  }
  uint8_t prolog_sz = (uint8_t)(p - start);

  memset(uw, 0, sizeof *uw);
  uw->version_flags = (uint8_t)(1 | ((flags & 0x1f) << 3));
  uw->prolog_size = prolog_sz;
  int nc = 0;
  // Reverse order: xmm15..xmm6
  for (int k = 9; k >= 0; k--) {
    uw->codes[nc++] = uw_code(xmm_off[k], 8 /*UWOP_SAVE_XMM128*/, (uint8_t)(6 + k));
    uw->codes[nc++] = (uint16_t)((0x30u + (uint32_t)k * 16u) / 16u);
  }
  // sub rsp, alloc_sz -> UWOP_ALLOC_LARGE (op=1, info=0, 1 slot = alloc_sz/8)
  uw->codes[nc++] = uw_code(off_sub, 1, 0);
  uw->codes[nc++] = (uint16_t)(alloc_sz / 8u);
  // pushes in reverse order: r15..rbp
  static const struct { uint8_t off, reg; } pr[8] = {
      {12, 15}, {10, 14}, {8, 13}, {6, 12}, {4, 7}, {3, 6}, {2, 3}, {1, 5},
  };
  for (int i = 0; i < 8; i++) uw->codes[nc++] = uw_code(pr[i].off, 0 /*UWOP_PUSH_NONVOL*/, pr[i].reg);
  uw->code_count = (uint8_t)nc;
  if (flags) {
    if (nc & 1) uw->codes[nc++] = 0;
    memcpy(&uw->codes[nc], &handler_rva, 4);
  }
  return p;
}

typedef struct {
  unsigned char *rwx_base;
  unsigned char *leaf_base;
  RUNTIME_FUNCTION rfs[3];
  void (*dyn_outer)(unw_regs_t *out, void *mid, void *do_unw);
  void *dyn_mid;
  void *dyn_do_unwind;
  void *dyn_leaf_tail;
} dyn_unw_env_t;

static int build_dyn_unwind_env(dyn_unw_env_t *e) {
  memset(e, 0, sizeof *e);
  unsigned char *base = t_alloc(16384, PAGE_EXECUTE_READWRITE);
  unsigned char *leaf = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  if (!base || !leaf) return 0;
  e->rwx_base = base;
  e->leaf_base = leaf;

  // Offset 0x2000: handler trampoline `jmp [rip+0]; dq pt_unwind_handler`
  unsigned char *tramp = base + 0x2000;
  emit_jmp_abs(tramp, (const void *)pt_unwind_handler);

  // Offset 0x2100: UNWIND_INFO structs
  unwind_info_buf_t *uw_outer = (unwind_info_buf_t *)(base + 0x2100);
  unwind_info_buf_t *uw_mid = (unwind_info_buf_t *)(base + 0x2200);
  unwind_info_buf_t *uw_do = (unwind_info_buf_t *)(base + 0x2300);

  // --- Function 0: dyn_outer(rcx=out, rdx=mid, r8=do_unw) at base + 0x000 ---
  unsigned char *f0 = base + 0x000;
  unsigned char *p = emit_full_prologue(f0, 0xd8, uw_outer, 0, 0);
  // mov [rsp+0xd0], rcx ; mov [rcx+0xf0], rsp
  static const uint8_t save_out[] = {0x48, 0x89, 0x8c, 0x24, 0xd0, 0x00, 0x00, 0x00,
                                     0x48, 0x89, 0xa1, 0xf0, 0x00, 0x00, 0x00};
  p = emit_bytes(p, save_out, sizeof save_out);
  // Load sentinel values into rbx, rbp, rsi, rdi, r12..r15
  static const struct { uint8_t rex, op; uint64_t val; } ginit[8] = {
      {0x48, 0xbb, 0x1111111111111111ull}, {0x48, 0xbd, 0x2222222222222222ull},
      {0x48, 0xbe, 0x3333333333333333ull}, {0x48, 0xbf, 0x4444444444444444ull},
      {0x49, 0xbc, 0x5555555555555555ull}, {0x49, 0xbd, 0x6666666666666666ull},
      {0x49, 0xbe, 0x7777777777777777ull}, {0x49, 0xbf, 0x0123456789abcdefull},
  };
  for (int i = 0; i < 8; i++) { p = emit_u8(p, ginit[i].rex); p = emit_u8(p, ginit[i].op); p = emit_u64(p, ginit[i].val); }
  // mov rax, g_xmm_pat ; load xmm6..xmm15 from [rax + k*16]
  p = emit_u8(p, 0x48); p = emit_u8(p, 0xb8); p = emit_u64(p, (uint64_t)(ULONG_PTR)g_xmm_pat);
  for (int k = 0; k < 10; k++) {
    int reg = 6 + k;
    p = emit_u8(p, 0xf3);
    if (reg >= 8) p = emit_u8(p, 0x44);
    p = emit_u8(p, 0x0f); p = emit_u8(p, 0x6f);
    p = emit_u8(p, (uint8_t)(0x80 | ((reg & 7) << 3)));
    p = emit_u32(p, (uint32_t)k * 16u);
  }
  // mov rax, rdx ; mov rcx, rsp ; lea rdx, [rip + target_off] ; call rax ; ud2
  p = emit_bytes(p, "\x48\x89\xd0\x48\x89\xe1", 6);
  p = emit_bytes(p, "\x48\x8d\x15", 3);
  unsigned char *lea_disp = p;
  p = emit_u32(p, 0);
  p = emit_bytes(p, "\xff\xd0\x0f\x0b", 4);
  unsigned char *target_lbl = p;
  uint32_t disp = (uint32_t)(target_lbl - (lea_disp + 4));
  memcpy(lea_disp, &disp, 4);
  // target_lbl: mov r11, [rsp+0xd0] ; store rax, rbx, rbp, rsi, rdi, r12..r15, rsp
  static const uint8_t store_gprs[] = {
      0x4c, 0x8b, 0x9c, 0x24, 0xd0, 0x00, 0x00, 0x00,  // mov r11, [rsp+0xd0]
      0x49, 0x89, 0x43, 0x00,                          // mov [r11+0x00], rax
      0x49, 0x89, 0x5b, 0x08,                          // mov [r11+0x08], rbx
      0x49, 0x89, 0x6b, 0x10,                          // mov [r11+0x10], rbp
      0x49, 0x89, 0x73, 0x18,                          // mov [r11+0x18], rsi
      0x49, 0x89, 0x7b, 0x20,                          // mov [r11+0x20], rdi
      0x4d, 0x89, 0x63, 0x28,                          // mov [r11+0x28], r12
      0x4d, 0x89, 0x6b, 0x30,                          // mov [r11+0x30], r13
      0x4d, 0x89, 0x73, 0x38,                          // mov [r11+0x38], r14
      0x4d, 0x89, 0x7b, 0x40,                          // mov [r11+0x40], r15
      0x49, 0x89, 0x63, 0x48,                          // mov [r11+0x48], rsp
  };
  p = emit_bytes(p, store_gprs, sizeof store_gprs);
  // Store xmm6..xmm15 into [r11 + 0x50 + k*16]
  for (int k = 0; k < 10; k++) {
    int reg = 6 + k;
    p = emit_u8(p, 0x0f);  // Wait: movups [r11+disp32], xmm(reg) needs REX before 0f!
    p--;  // redo cleanly:
    p = emit_u8(p, (uint8_t)(0x41 | (reg >= 8 ? 0x04 : 0x00)));
    p = emit_u8(p, 0x0f); p = emit_u8(p, 0x11);
    p = emit_u8(p, (uint8_t)(0x83 | ((reg & 7) << 3)));
    p = emit_u32(p, 0x50u + (uint32_t)k * 16u);
  }
  // Restore xmm6..xmm15 from [rsp+0x30+k*16]
  for (int k = 0; k < 10; k++) {
    int reg = 6 + k;
    if (reg >= 8) p = emit_u8(p, 0x44);
    p = emit_u8(p, 0x0f); p = emit_u8(p, 0x28);
    p = emit_u8(p, (uint8_t)(0x84 | ((reg & 7) << 3)));
    p = emit_u8(p, 0x24);
    p = emit_u32(p, 0x30u + (uint32_t)k * 16u);
  }
  // Epilogue: add rsp, 0xd8 ; pop r15..rbp ; ret
  p = emit_u8(p, 0x48); p = emit_u8(p, 0x81); p = emit_u8(p, 0xc4); p = emit_u32(p, 0xd8);
  static const uint8_t pops[] = {0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5b, 0x5d, 0xc3};
  p = emit_bytes(p, pops, sizeof pops);
  uint32_t f0_end = (uint32_t)(p - base);

  // --- Function 1: dyn_mid(rcx=frame, rdx=target, r8=do_unw) at base + 0x500 ---
  // Registered with UNW_FLAG_UHANDLER -> tramp (RVA 0x2000). Calls dyn_leaf_tail!
  unsigned char *f1 = base + 0x500;
  p = f1;
  // push rbx (1) ; push r12 (2) ; sub rsp, 0x28 (4) -> prolog 7 B
  p = emit_bytes(p, "\x53\x41\x54\x48\x83\xec\x28", 7);
  // clobber rbx, r12
  p = emit_u8(p, 0x48); p = emit_u8(p, 0xbb); p = emit_u64(p, 0x0badc0de0badc0deull);
  p = emit_u8(p, 0x49); p = emit_u8(p, 0xbc); p = emit_u64(p, 0x0badc0de0badc0deull);
  // mov rax, leaf_base ; call rax ; nop ; add rsp, 0x28 ; pop r12 ; pop rbx ; ret
  p = emit_u8(p, 0x48); p = emit_u8(p, 0xb8); p = emit_u64(p, (uint64_t)(ULONG_PTR)leaf);
  p = emit_bytes(p, "\xff\xd0\x90\x48\x83\xc4\x28\x41\x5c\x5b\xc3", 11);
  uint32_t f1_end = (uint32_t)(p - base);

  memset(uw_mid, 0, sizeof *uw_mid);
  uw_mid->version_flags = (uint8_t)(1 | (2 /*UNW_FLAG_UHANDLER*/ << 3));
  uw_mid->prolog_size = 7;
  uw_mid->code_count = 3;
  uw_mid->codes[0] = uw_code(7, 2 /*UWOP_ALLOC_SMALL*/, 4 /*(0x28-8)/8*/);
  uw_mid->codes[1] = uw_code(3, 0 /*UWOP_PUSH_NONVOL*/, 12);
  uw_mid->codes[2] = uw_code(1, 0 /*UWOP_PUSH_NONVOL*/, 3);
  uw_mid->codes[3] = 0;  // pad to even
  uint32_t h_rva = 0x2000u;
  memcpy(&uw_mid->codes[4], &h_rva, 4);

  // --- Function 2: dyn_do_unwind(rcx=frame, rdx=target) at base + 0x700 ---
  unsigned char *f2 = base + 0x700;
  p = emit_full_prologue(f2, 0x5a8, uw_do, 0, 0);
  // Clobber all nonvolatiles + xmm6..xmm15
  static const uint8_t clob_g[] = {
      0x48, 0xc7, 0xc3, 0xff, 0xff, 0xff, 0xff,  // mov rbx, -1
      0x48, 0xc7, 0xc5, 0xfe, 0xff, 0xff, 0xff,  // mov rbp, -2
      0x48, 0xc7, 0xc6, 0xfd, 0xff, 0xff, 0xff,  // mov rsi, -3
      0x48, 0xc7, 0xc7, 0xfc, 0xff, 0xff, 0xff,  // mov rdi, -4
      0x49, 0xc7, 0xc4, 0xfb, 0xff, 0xff, 0xff,  // mov r12, -5
      0x49, 0xc7, 0xc5, 0xfa, 0xff, 0xff, 0xff,  // mov r13, -6
      0x49, 0xc7, 0xc6, 0xf9, 0xff, 0xff, 0xff,  // mov r14, -7
      0x49, 0xc7, 0xc7, 0xf8, 0xff, 0xff, 0xff,  // mov r15, -8
  };
  p = emit_bytes(p, clob_g, sizeof clob_g);
  for (int k = 0; k < 10; k++) {
    int reg = 6 + k;
    // pcmpeqd xmm(reg), xmm(reg)
    p = emit_u8(p, 0x66);
    if (reg >= 8) p = emit_u8(p, 0x45);
    p = emit_u8(p, 0x0f); p = emit_u8(p, 0x76);
    p = emit_u8(p, (uint8_t)(0xc0 | ((reg & 7) << 3) | (reg & 7)));
  }
  // RtlUnwindEx(rcx=frame, rdx=target, r8=NULL, r9=0x5150cafe, [rsp+0x20]=&ctx, [rsp+0x28]=NULL)
  p = emit_bytes(p, "\x45\x31\xc0", 3);                                // xor r8d, r8d
  p = emit_u8(p, 0x49); p = emit_u8(p, 0xc7); p = emit_u8(p, 0xc1); p = emit_u32(p, 0x5150cafeu);  // mov r9, 0x5150cafe
  p = emit_bytes(p, "\x48\x8d\x84\x24\xd0\x00\x00\x00", 8);            // lea rax, [rsp+0xd0]
  p = emit_bytes(p, "\x48\x89\x44\x24\x20", 5);                        // mov [rsp+0x20], rax
  p = emit_bytes(p, "\x48\xc7\x44\x24\x28\x00\x00\x00\x00", 9);        // mov qword ptr [rsp+0x28], 0
  p = emit_u8(p, 0x48); p = emit_u8(p, 0xb8); p = emit_u64(p, (uint64_t)(ULONG_PTR)RtlUnwindEx);
  p = emit_bytes(p, "\xff\xd0\x0f\x0b", 4);                            // call rax ; ud2
  uint32_t f2_end = (uint32_t)(p - base);

  // --- Nameless RWX leaf frame (NO .pdata): tail-jumps to r8 (dyn_do_unwind) ---
  // `jmp r8` (41 ff e0)
  leaf[0] = 0x41; leaf[1] = 0xff; leaf[2] = 0xe0;

  e->rfs[0].BeginAddress = 0x000;
  e->rfs[0].EndAddress = f0_end;
  e->rfs[0].UnwindData = 0x2100;
  e->rfs[1].BeginAddress = 0x500;
  e->rfs[1].EndAddress = f1_end;
  e->rfs[1].UnwindData = 0x2200;
  e->rfs[2].BeginAddress = 0x700;
  e->rfs[2].EndAddress = f2_end;
  e->rfs[2].UnwindData = 0x2300;
  if (!RtlAddFunctionTable(e->rfs, 3, (DWORD64)(ULONG_PTR)base)) return 0;

  e->dyn_outer = (void (*)(unw_regs_t *, void *, void *))f0;
  e->dyn_mid = f1;
  e->dyn_do_unwind = f2;
  e->dyn_leaf_tail = leaf;
  return 1;
}

static void free_dyn_unwind_env(dyn_unw_env_t *e) {
  if (e->rwx_base) {
    RtlDeleteFunctionTable(e->rfs);
    VirtualFree(e->rwx_base, 0, MEM_RELEASE);
  }
  if (e->leaf_base) VirtualFree(e->leaf_base, 0, MEM_RELEASE);
}

static int check_dyn_unwind_once(dyn_unw_env_t *e, int verbose) {
  static const uint64_t want[9] = {0x5150cafeull,       0x1111111111111111ull, 0x2222222222222222ull,
                                   0x3333333333333333ull, 0x4444444444444444ull, 0x5555555555555555ull,
                                   0x6666666666666666ull, 0x7777777777777777ull, 0x0123456789abcdefull};
  unw_regs_t r;
  memset(&r, 0xcc, sizeof r);
  e->dyn_outer(&r, e->dyn_mid, e->dyn_do_unwind);
  int bad = 0;
  for (int i = 0; i < 9; i++) {
    if (r.gpr[i] != want[i]) {
      bad++;
      if (verbose) printf("INFO packed_torture.dyn_unw gpr[%d]=%#llx want=%#llx\n", i,
                          (unsigned long long)r.gpr[i], (unsigned long long)want[i]);
    }
  }
  if (r.gpr[9] != r.body_rsp) {
    bad++;
    if (verbose) printf("INFO packed_torture.dyn_unw rsp=%#llx want=%#llx\n", (unsigned long long)r.gpr[9],
                        (unsigned long long)r.body_rsp);
  }
  for (int k = 0; k < 10; k++) {
    if (memcmp(r.xmm[k], g_xmm_pat[k], 16) != 0) {
      bad++;
      if (verbose) printf("INFO packed_torture.dyn_unw xmm%d mismatch\n", 6 + k);
    }
  }
  return bad;
}

static int run_dyn_rtl_unwind_ex(void) {
  dyn_unw_env_t env;
  if (!build_dyn_unwind_env(&env)) return 9;
  g_pt_handler_calls = 0;
  int bad = 0;
  for (int i = 0; i < 200; i++) {
    if (check_dyn_unwind_once(&env, i < 3)) { bad++; break; }
  }
  free_dyn_unwind_env(&env);
  if (bad || g_pt_handler_calls != 200) {
    printf("INFO packed_torture.dyn_rtl_unwind_ex bad=%d handler_calls=%ld want=200\n", bad, (long)g_pt_handler_calls);
    return 11;
  }
  return 0;
}

// ============================================================================
// Case 3: rwx_suspend_flags_regs (nameless RWX checking DF/PF/AF + callee-saved)
// ============================================================================
extern uint64_t pt_flags_regs_start(uint64_t seed, uint64_t *flag_losses);
extern char pt_flags_regs_end[];

// Position-independent x64 routine (NO .seh_proc) cloned into nameless RWX memory.
// Sets callee-saved GPRs + XMM6-15 to seed-derived values, sets DF=1 (0x400), AF=1 (0x10), PF=1 (0x04),
// loops 8000 times checking that all three flags stay set across suspend points, clears DF,
// and returns a bitmask of any corrupted callee-saved GPR/XMM (0 = perfect).
// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".text\n"
  ".p2align 4\n"
  ".globl pt_flags_regs_start\n"
  "pt_flags_regs_start:\n"
  "  push rbx\n  push rbp\n  push rsi\n  push rdi\n"
  "  push r12\n  push r13\n  push r14\n  push r15\n"
  "  sub rsp, 0xb8\n"
  "  movdqu [rsp+0x00], xmm6\n  movdqu [rsp+0x10], xmm7\n"
  "  movdqu [rsp+0x20], xmm8\n  movdqu [rsp+0x30], xmm9\n"
  "  movdqu [rsp+0x40], xmm10\n movdqu [rsp+0x50], xmm11\n"
  "  movdqu [rsp+0x60], xmm12\n movdqu [rsp+0x70], xmm13\n"
  "  movdqu [rsp+0x80], xmm14\n movdqu [rsp+0x90], xmm15\n"
  "  mov [rsp+0xa0], rcx\n"  // seed
  "  mov [rsp+0xa8], rdx\n"  // flag_losses ptr

  "  mov rbx, rcx\n  xor rbx, 1\n"
  "  mov rbp, rcx\n  xor rbp, 2\n"
  "  mov rsi, rcx\n  xor rsi, 3\n"
  "  mov rdi, rcx\n  xor rdi, 4\n"
  "  mov r12, rcx\n  xor r12, 5\n"
  "  mov r13, rcx\n  xor r13, 6\n"
  "  mov r14, rcx\n  xor r14, 7\n"
  "  mov r15, rcx\n  xor r15, 8\n"

  "  mov rax, rcx\n  xor rax, 9\n   movq xmm6, rax\n  punpcklqdq xmm6, xmm6\n"
  "  mov rax, rcx\n  xor rax, 10\n  movq xmm7, rax\n  punpcklqdq xmm7, xmm7\n"
  "  mov rax, rcx\n  xor rax, 11\n  movq xmm8, rax\n  punpcklqdq xmm8, xmm8\n"
  "  mov rax, rcx\n  xor rax, 12\n  movq xmm9, rax\n  punpcklqdq xmm9, xmm9\n"
  "  mov rax, rcx\n  xor rax, 13\n  movq xmm10, rax\n punpcklqdq xmm10, xmm10\n"
  "  mov rax, rcx\n  xor rax, 14\n  movq xmm11, rax\n punpcklqdq xmm11, xmm11\n"
  "  mov rax, rcx\n  xor rax, 15\n  movq xmm12, rax\n punpcklqdq xmm12, xmm12\n"
  "  mov rax, rcx\n  xor rax, 16\n  movq xmm13, rax\n punpcklqdq xmm13, xmm13\n"
  "  mov rax, rcx\n  xor rax, 17\n  movq xmm14, rax\n punpcklqdq xmm14, xmm14\n"
  "  mov rax, rcx\n  xor rax, 18\n  movq xmm15, rax\n punpcklqdq xmm15, xmm15\n"

  // Loop 8000 iterations checking DF (0x400), AF (0x10), PF (0x04) survive suspends.
  // Use LEA (preserves ALL flags!) for loop counter so PF/AF/DF stay live across every back-edge!
  "  xor r8d, r8d\n"          // flag loss count
  "  mov r9d, 8000\n"
  "  pushfq\n"
  "  or qword ptr [rsp], 0x414\n"   // DF | AF | PF
  "  popfq\n"
  "1:\n"
  "  pushfq\n"
  "  pop rax\n"
  "  mov r10, rax\n"
  "  and r10d, 0x414\n"
  // Re-check via lea/jecxz-free trick? Compare touches PF/AF! So restore flags right after checking:
  "  cmp r10d, 0x414\n"
  "  je 2f\n"
  "  inc r8\n"
  "2:\n"
  "  pushfq\n"
  "  or qword ptr [rsp], 0x414\n"
  "  popfq\n"
  // Inner pure-flag-preserving spin (16x nop + lea) so suspend lands inside while DF/AF/PF are live!
  "  nop\n nop\n nop\n nop\n nop\n nop\n nop\n nop\n"
  "  lea r9, [r9 - 1]\n"
  // Save flags across the loop test!
  "  pushfq\n"
  "  test r9, r9\n"
  "  popfq\n"                // popfq restores DF|AF|PF before conditional jump? No, test sets ZF!
  // Instead: keep loop exit check using JRCXZ (never reads/writes flags)!
  "  mov rcx, r9\n"
  "  jrcxz 3f\n"
  "  jmp 1b\n"
  "3:\n"
  "  cld\n"

  "  mov r10, [rsp+0xa8]\n"
  "  add [r10], r8\n"

  // Verify callee-saved GPRs and XMM6-15
  "  xor r9d, r9d\n"
  "  mov rcx, [rsp+0xa0]\n"
  "  mov r11, rcx\n xor r11, 1\n cmp rbx, r11\n je 10f\n bts r9, 0\n 10:\n"
  "  mov r11, rcx\n xor r11, 2\n cmp rbp, r11\n je 11f\n bts r9, 1\n 11:\n"
  "  mov r11, rcx\n xor r11, 3\n cmp rsi, r11\n je 12f\n bts r9, 2\n 12:\n"
  "  mov r11, rcx\n xor r11, 4\n cmp rdi, r11\n je 13f\n bts r9, 3\n 13:\n"
  "  mov r11, rcx\n xor r11, 5\n cmp r12, r11\n je 14f\n bts r9, 4\n 14:\n"
  "  mov r11, rcx\n xor r11, 6\n cmp r13, r11\n je 15f\n bts r9, 5\n 15:\n"
  "  mov r11, rcx\n xor r11, 7\n cmp r14, r11\n je 16f\n bts r9, 6\n 16:\n"
  "  mov r11, rcx\n xor r11, 8\n cmp r15, r11\n je 17f\n bts r9, 7\n 17:\n"

  "  mov r11, rcx\n xor r11, 9\n  movq rax, xmm6\n  cmp rax, r11\n je 20f\n bts r9, 8\n  20:\n"
  "  mov r11, rcx\n xor r11, 10\n movq rax, xmm7\n  cmp rax, r11\n je 21f\n bts r9, 9\n  21:\n"
  "  mov r11, rcx\n xor r11, 11\n movq rax, xmm8\n  cmp rax, r11\n je 22f\n bts r9, 10\n 22:\n"
  "  mov r11, rcx\n xor r11, 12\n movq rax, xmm9\n  cmp rax, r11\n je 23f\n bts r9, 11\n 23:\n"
  "  mov r11, rcx\n xor r11, 13\n movq rax, xmm10\n cmp rax, r11\n je 24f\n bts r9, 12\n 24:\n"
  "  mov r11, rcx\n xor r11, 14\n movq rax, xmm11\n cmp rax, r11\n je 25f\n bts r9, 13\n 25:\n"
  "  mov r11, rcx\n xor r11, 15\n movq rax, xmm12\n cmp rax, r11\n je 26f\n bts r9, 14\n 26:\n"
  "  mov r11, rcx\n xor r11, 16\n movq rax, xmm13\n cmp rax, r11\n je 27f\n bts r9, 15\n 27:\n"
  "  mov r11, rcx\n xor r11, 17\n movq rax, xmm14\n cmp rax, r11\n je 28f\n bts r9, 16\n 28:\n"
  "  mov r11, rcx\n xor r11, 18\n movq rax, xmm15\n cmp rax, r11\n je 29f\n bts r9, 17\n 29:\n"

  "  mov rax, r9\n"
  "  movdqu xmm6,  [rsp+0x00]\n movdqu xmm7,  [rsp+0x10]\n"
  "  movdqu xmm8,  [rsp+0x20]\n movdqu xmm9,  [rsp+0x30]\n"
  "  movdqu xmm10, [rsp+0x40]\n movdqu xmm11, [rsp+0x50]\n"
  "  movdqu xmm12, [rsp+0x60]\n movdqu xmm13, [rsp+0x70]\n"
  "  movdqu xmm14, [rsp+0x80]\n movdqu xmm15, [rsp+0x90]\n"
  "  add rsp, 0xb8\n"
  "  pop r15\n pop r14\n pop r13\n pop r12\n"
  "  pop rdi\n pop rsi\n pop rbp\n pop rbx\n"
  "  ret\n"
  ".globl pt_flags_regs_end\n"
  "pt_flags_regs_end:\n"
  ".att_syntax prefix\n"
);
// clang-format on

typedef uint64_t (*flags_regs_fn)(uint64_t seed, uint64_t *flag_losses);

typedef struct {
  flags_regs_fn fn;
  volatile LONG stop;
  volatile LONG64 iters;
  volatile uint64_t flag_losses;
  volatile uint64_t bad_mask;
  HANDLE victim;
  volatile LONG64 samples;
  volatile LONG64 sample_fail;
} susp_ctx_t;

static DWORD WINAPI susp_victim(void *p) {
  susp_ctx_t *sc = (susp_ctx_t *)p;
  uint64_t seed = 0x1357246800000000ull;
  while (!sc->stop) {
    seed += 0x10000;
    uint64_t fl = 0;
    uint64_t m = sc->fn(seed, &fl);
    if (fl) InterlockedAdd64((volatile LONG64 *)&sc->flag_losses, (LONG64)fl);
    if (m) sc->bad_mask |= m;
    InterlockedIncrement64(&sc->iters);
    SwitchToThread();  // also allows FEX to suspend cleanly while keeping ~95% time in the RWX loop
  }
  return 0;
}

static DWORD WINAPI susp_sampler(void *p) {
  susp_ctx_t *sc = (susp_ctx_t *)p;
  CONTEXT ctx;
  while (!sc->stop) {
    if (SuspendThread(sc->victim) == (DWORD)-1) { InterlockedIncrement64(&sc->sample_fail); continue; }
    memset(&ctx, 0, sizeof ctx);
    ctx.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(sc->victim, &ctx) || ctx.Rip == 0 || ctx.Rsp == 0)
      InterlockedIncrement64(&sc->sample_fail);
    if (ResumeThread(sc->victim) == (DWORD)-1) InterlockedIncrement64(&sc->sample_fail);
    InterlockedIncrement64(&sc->samples);
    Sleep(1);
  }
  return 0;
}

static int run_rwx_suspend_flags_regs(void) {
  size_t len = (size_t)(pt_flags_regs_end - (char *)pt_flags_regs_start);
  unsigned char *rwx = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  if (!rwx) return 9;
  memcpy(rwx, (const void *)pt_flags_regs_start, len);

  susp_ctx_t sc;
  memset(&sc, 0, sizeof sc);
  sc.fn = (flags_regs_fn)rwx;
  sc.victim = CreateThread(NULL, 0, susp_victim, &sc, 0, NULL);
  Sleep(20);
  HANDLE samp = CreateThread(NULL, 0, susp_sampler, &sc, 0, NULL);
  Sleep(1500);
  sc.stop = 1;
  WaitForSingleObject(samp, 5000);
  WaitForSingleObject(sc.victim, 5000);
  CloseHandle(samp);
  CloseHandle(sc.victim);
  VirtualFree(rwx, 0, MEM_RELEASE);

  if (sc.iters == 0 || sc.samples == 0 || sc.sample_fail || sc.flag_losses || sc.bad_mask) {
    printf("INFO packed_torture.rwx_suspend_flags_regs iters=%lld samples=%lld fail=%lld fl_lost=%llu reg_mask=%#llx\n",
           (long long)sc.iters, (long long)sc.samples, (long long)sc.sample_fail,
           (unsigned long long)sc.flag_losses, (unsigned long long)sc.bad_mask);
    return 11;
  }
  return 0;
}

// ============================================================================
// Case 4: armorcache_smc_roundtrip (two-process .armorcache save + reload)
// ============================================================================
static int run_fc_phase1(void) {
  uint32_t v0 = pt_cache_target();
  uint32_t c0 = pt_cache_clean();
  if (v0 != 0x10101010u || c0 != 0x778899aau) {
    printf("INFO packed_torture.fc_phase1 initial v0=%#x c0=%#x\n", v0, c0);
    return 11;
  }
  DWORD old = 0;
  if (!VirtualProtect((void *)pt_cache_target, 4096, PAGE_EXECUTE_READWRITE, &old)) return 9;
  // Byte-wise patch mov eax, 0x10101010 -> mov eax, 0x20202020
  volatile uint8_t *imm = (volatile uint8_t *)((unsigned char *)pt_cache_target + 1);
  for (int i = 0; i < 4; i++) imm[i] = 0x20;
  uint32_t v1 = pt_cache_target();
  VirtualProtect((void *)pt_cache_target, 4096, PAGE_EXECUTE_READ, &old);
  uint32_t v2 = pt_cache_target();
  if (v1 != 0x20202020u || v2 != 0x20202020u) {
    printf("INFO packed_torture.fc_phase1 patched v1=%#x v2=%#x want=0x20202020\n", v1, v2);
    return 11;
  }
  return 0;
}

static int run_fc_phase2(void) {
  // Fresh process with the SAME ARMOR_CACHE_DIR: on-disk PE has 0x10101010.
  // If .armorcache saved stale patched code (0x20202020), v0 will be wrong!
  uint32_t v0 = pt_cache_target();
  uint32_t c0 = pt_cache_clean();
  if (v0 != 0x10101010u || c0 != 0x778899aau) {
    printf("INFO packed_torture.fc_phase2 STALE reload v0=%#x (want 0x10101010) c0=%#x\n", v0, c0);
    return 11;
  }
  // Now patch to a third distinct value 0x30303030: cached translation must NOT stay stale!
  DWORD old = 0;
  if (!VirtualProtect((void *)pt_cache_target, 4096, PAGE_EXECUTE_READWRITE, &old)) return 9;
  volatile uint8_t *imm = (volatile uint8_t *)((unsigned char *)pt_cache_target + 1);
  for (int i = 0; i < 4; i++) imm[i] = 0x30;
  uint32_t v1 = pt_cache_target();
  if (v1 != 0x30303030u) {
    printf("INFO packed_torture.fc_phase2 post-patch STALE v1=%#x want=0x30303030\n", v1);
    return 11;
  }
  return 0;
}

static int count_armorcache_files(const char *dir) {
  char pat[MAX_PATH];
  snprintf(pat, sizeof pat, "%s\\*.armorcache", dir);
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA(pat, &fd);
  if (h == INVALID_HANDLE_VALUE) return 0;
  int n = 0;
  do { n++; } while (FindNextFileA(h, &fd));
  FindClose(h);
  return n;
}

static void cleanup_dir(const char *dir) {
  char pat[MAX_PATH], path[MAX_PATH];
  snprintf(pat, sizeof pat, "%s\\*", dir);
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA(pat, &fd);
  if (h != INVALID_HANDLE_VALUE) {
    do {
      if (!strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, "..")) continue;
      snprintf(path, sizeof path, "%s\\%s", dir, fd.cFileName);
      DeleteFileA(path);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
  }
  RemoveDirectoryA(dir);
}

static int run_armorcache_roundtrip(void) {
  char dir[MAX_PATH];
  snprintf(dir, sizeof dir, "C:\\windows\\temp\\pt_fc_%lu", (unsigned long)GetCurrentProcessId());
  CreateDirectoryA(dir, NULL);
  SetEnvironmentVariableA("ARMOR_CACHE", "1");
  SetEnvironmentVariableA("ARMOR_CACHE_DIR", dir);

  DWORD rc1 = t_child("child fc_phase1", 20000);
  int files = count_armorcache_files(dir);
  printf("INFO packed_torture.armorcache_smc_roundtrip phase1_rc=%#lx cache_files=%d\n", (unsigned long)rc1, files);
  DWORD rc2 = (rc1 == 0) ? t_child("child fc_phase2", 20000) : rc1;
  cleanup_dir(dir);
  if (rc1 != 0) return (int)rc1;
  if (rc2 != 0) return (int)rc2;
  return 0;
}

// ============================================================================
// Case 5: combined_torture (ALL hostile mechanisms simultaneously!)
// ============================================================================
// Nameless RWX scratch-below-RSP probe performing byte-wise SMC + misaligned atomic while keeping
// 16 canary qwords live at [RSP - 0x600 .. RSP - 0x580).
extern uint64_t pt_below_rsp_start(void *smc_byte_ptr, uint64_t byte_val, void *unaligned_atomic);
extern char pt_below_rsp_end[];

// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".text\n"
  ".p2align 4\n"
  ".globl pt_below_rsp_start\n"
  "pt_below_rsp_start:\n"
  "  mov r11, 0xc0ffee0000000000\n"
  "  mov r9, 0x600\n"
  "1:\n"
  "  mov rax, r11\n"
  "  or rax, r9\n"
  "  mov r10, rsp\n"
  "  sub r10, r9\n"
  "  mov [r10], rax\n"
  "  sub r9, 8\n"
  "  cmp r9, 0x580\n"
  "  ja 1b\n"

  // Byte-wise SMC write into an already-translated RWX handler!
  "  mov [rcx], dl\n"
  // Misaligned 8-byte atomic across 16-byte boundary!
  "  mov rax, 1\n"
  "  lock xadd [r8], rax\n"

  // Verify live scratch data at [rsp - 0x600 .. rsp - 0x580)
  "  xor eax, eax\n"
  "  mov r9, 0x600\n"
  "2:\n"
  "  mov rdx, r11\n"
  "  or rdx, r9\n"
  "  mov r10, rsp\n"
  "  sub r10, r9\n"
  "  cmp [r10], rdx\n"
  "  je 3f\n"
  "  inc rax\n"
  "3:\n"
  "  sub r9, 8\n"
  "  cmp r9, 0x580\n"
  "  ja 2b\n"
  "  ret\n"
  ".globl pt_below_rsp_end\n"
  "pt_below_rsp_end:\n"
  ".att_syntax prefix\n"
);
// clang-format on

typedef uint64_t (*below_rsp_fn)(void *smc_byte_ptr, uint64_t byte_val, void *unaligned_atomic);

static __attribute__((aligned(64))) unsigned char g_comb_atom_buf[64];

typedef struct {
  volatile LONG stop;
  volatile LONG failed;
  volatile LONG64 below_rsp_clob;
  volatile LONG64 unw_bad;
  volatile LONG64 smc_bad;
  volatile LONG64 flag_losses;
  volatile uint64_t reg_mask;
  volatile LONG64 samples;
  volatile LONG64 sample_fail;
  HANDLE main_worker;
  HANDLE done_ev;
  HANDLE exit_ev;
  below_rsp_fn below_fn;
  flags_regs_fn flags_fn;
  dispatch_fn disp;
  void *table[4];
  unsigned char *handlers[4];
  dyn_unw_env_t unw;
} comb_ctx_t;

static DWORD WINAPI comb_main_worker(void *p) {
  comb_ctx_t *c = (comb_ctx_t *)p;
  precommit_stack();
  uint64_t *unaligned = (uint64_t *)(g_comb_atom_buf + 13);
  uint64_t seed = 0x9988776600000000ull;

  for (uint32_t iter = 0; iter < 40 && !c->stop; iter++) {
    // 1. Nameless RWX below-RSP scratch + byte-wise SMC + misaligned atomic + indirect dispatch
    uint8_t b = (uint8_t)((iter + 1) & 0xff);
    for (int h = 0; h < 4; h++) {
      uint64_t clob = c->below_fn(c->handlers[h] + 1, b, unaligned);
      if (clob) InterlockedAdd64(&c->below_rsp_clob, (LONG64)clob);
      uint32_t got = c->disp(c->table, (uint64_t)h);
      uint32_t want = 0x7e000000u | ((uint32_t)h << 16) | b;
      if (got != want) InterlockedIncrement64(&c->smc_bad);
    }
    // 2. Dynamic RtlUnwindEx through dynamically-emitted RWX frames
    if (check_dyn_unwind_once(&c->unw, iter == 0)) InterlockedIncrement64(&c->unw_bad);
    // 3. Nameless RWX DF/PF/AF + callee-saved registers under concurrent SuspendThread
    uint64_t fl = 0;
    seed += 0x10000;
    uint64_t m = c->flags_fn(seed, &fl);
    if (fl) InterlockedAdd64(&c->flag_losses, (LONG64)fl);
    if (m) c->reg_mask |= m;
    SwitchToThread();
  }
  // Keep this thread alive until comb_sampler has stopped so SuspendThread never races with exit.
  SetEvent(c->done_ev);
  WaitForSingleObject(c->exit_ev, 5000);
  return 0;
}

static DWORD WINAPI comb_runner2(void *p) {
  comb_ctx_t *c = (comb_ctx_t *)p;
  while (!c->stop) {
    for (int h = 0; h < 4; h++) {
      uint32_t got = c->disp(c->table, (uint64_t)h);
      if ((got & 0xffff0000u) != (0x7e000000u | ((uint32_t)h << 16))) InterlockedIncrement64(&c->smc_bad);
    }
  }
  return 0;
}

static DWORD WINAPI comb_sampler(void *p) {
  comb_ctx_t *c = (comb_ctx_t *)p;
  CONTEXT ctx;
  while (!c->stop) {
    if (SuspendThread(c->main_worker) == (DWORD)-1) { InterlockedIncrement64(&c->sample_fail); continue; }
    memset(&ctx, 0, sizeof ctx);
    ctx.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(c->main_worker, &ctx) || ctx.Rip == 0 || ctx.Rsp == 0)
      InterlockedIncrement64(&c->sample_fail);
    if (ResumeThread(c->main_worker) == (DWORD)-1) InterlockedIncrement64(&c->sample_fail);
    InterlockedIncrement64(&c->samples);
    Sleep(2);
  }
  return 0;
}

static int run_combined_child(int phase) {
  // Exercise .armorcache image target alongside combined RWX torture!
  uint32_t v0 = pt_cache_target();
  if (v0 != 0x10101010u) {
    printf("INFO packed_torture.combined_p%d STALE image code v0=%#x want=0x10101010\n", phase, v0);
    return 11;
  }
  DWORD old = 0;
  if (!VirtualProtect((void *)pt_cache_target, 4096, PAGE_EXECUTE_READWRITE, &old)) return 9;
  volatile uint8_t *imm = (volatile uint8_t *)((unsigned char *)pt_cache_target + 1);
  uint8_t patch_b = (phase == 1) ? 0x44 : 0x55;
  for (int i = 0; i < 4; i++) imm[i] = patch_b;
  uint32_t want_v = (phase == 1) ? 0x44444444u : 0x55555555u;
  if (pt_cache_target() != want_v) {
    printf("INFO packed_torture.combined_p%d patched image code stale\n", phase);
    return 11;
  }

  unsigned char *rwx = t_alloc(16384, PAGE_EXECUTE_READWRITE);
  if (!rwx) return 9;
  comb_ctx_t c;
  memset(&c, 0, sizeof c);
  memset(g_comb_atom_buf, 0, sizeof g_comb_atom_buf);
  if (!build_dyn_unwind_env(&c.unw)) { VirtualFree(rwx, 0, MEM_RELEASE); return 9; }

  // Page 0: 4 RWX handlers
  for (int h = 0; h < 4; h++) {
    c.handlers[h] = rwx + h * 64;
    c.table[h] = c.handlers[h];
    emit_mov_eax_ret(c.handlers[h], 0x7e000000u | ((uint32_t)h << 16));
  }
  // Page 1: indirect jump dispatcher
  static const unsigned char disp_code[] = {0x48, 0x8b, 0x04, 0xd1, 0xff, 0xe0};
  memcpy(rwx + 4096, disp_code, sizeof disp_code);
  c.disp = (dispatch_fn)(rwx + 4096);
  // Warm up handlers so they are translated & SMC write-protected
  for (int h = 0; h < 4; h++) (void)c.disp(c.table, (uint64_t)h);

  // Page 2: nameless RWX below-RSP SMC+atomic helper
  memcpy(rwx + 8192, (const void *)pt_below_rsp_start, (size_t)(pt_below_rsp_end - (char *)pt_below_rsp_start));
  c.below_fn = (below_rsp_fn)(rwx + 8192);
  // Page 3: nameless RWX flags/regs helper
  memcpy(rwx + 12288, (const void *)pt_flags_regs_start, (size_t)(pt_flags_regs_end - (char *)pt_flags_regs_start));
  c.flags_fn = (flags_regs_fn)(rwx + 12288);

  g_pt_handler_calls = 0;
  c.done_ev = CreateEventA(NULL, TRUE, FALSE, NULL);
  c.exit_ev = CreateEventA(NULL, TRUE, FALSE, NULL);
  if (!c.done_ev || !c.exit_ev) {
    if (c.done_ev) CloseHandle(c.done_ev);
    if (c.exit_ev) CloseHandle(c.exit_ev);
    free_dyn_unwind_env(&c.unw);
    VirtualFree(rwx, 0, MEM_RELEASE);
    return 9;
  }
  c.main_worker = CreateThread(NULL, 0, comb_main_worker, &c, 0, NULL);
  HANDLE r2 = CreateThread(NULL, 0, comb_runner2, &c, 0, NULL);
  HANDLE samp = CreateThread(NULL, 0, comb_sampler, &c, 0, NULL);

  WaitForSingleObject(c.done_ev, 25000);
  InterlockedExchange(&c.stop, 1);
  WaitForSingleObject(r2, 5000);
  WaitForSingleObject(samp, 5000);
  SetEvent(c.exit_ev);
  WaitForSingleObject(c.main_worker, 5000);
  CloseHandle(c.main_worker);
  CloseHandle(r2);
  CloseHandle(samp);
  CloseHandle(c.done_ev);
  CloseHandle(c.exit_ev);
  free_dyn_unwind_env(&c.unw);
  VirtualFree(rwx, 0, MEM_RELEASE);

  uint64_t atom_got = *(uint64_t *)(g_comb_atom_buf + 13);
  int bad = (c.below_rsp_clob != 0 || c.unw_bad != 0 || c.smc_bad != 0 || c.flag_losses != 0 || c.reg_mask != 0 ||
             c.sample_fail != 0 || atom_got != 40 * 4 || g_pt_handler_calls != 40);
  if (bad) {
    printf("INFO packed_torture.combined_p%d clob=%lld unw_bad=%lld smc_bad=%lld fl_lost=%lld reg_mask=%#llx "
           "samples=%lld sfail=%lld atom=%llu hcalls=%ld\n",
           phase, (long long)c.below_rsp_clob, (long long)c.unw_bad, (long long)c.smc_bad, (long long)c.flag_losses,
           (unsigned long long)c.reg_mask, (long long)c.samples, (long long)c.sample_fail,
           (unsigned long long)atom_got, (long)g_pt_handler_calls);
    return 11;
  }
  return 0;
}

static int run_combined_torture(void) {
  char dir[MAX_PATH];
  snprintf(dir, sizeof dir, "C:\\windows\\temp\\pt_comb_%lu", (unsigned long)GetCurrentProcessId());
  CreateDirectoryA(dir, NULL);
  SetEnvironmentVariableA("ARMOR_CACHE", "1");
  SetEnvironmentVariableA("ARMOR_CACHE_DIR", dir);

  DWORD rc1 = t_child("child combined_p1", 30000);
  DWORD rc2 = (rc1 == 0) ? t_child("child combined_p2", 30000) : rc1;
  cleanup_dir(dir);
  if (rc1 != 0) return (int)rc1;
  if (rc2 != 0) return (int)rc2;
  return 0;
}

static int run_case(const char *c) {
  if (!strcmp(c, "mt_byte_smc_indirect")) return run_mt_byte_smc_indirect();
  if (!strcmp(c, "dyn_rtl_unwind_ex")) return run_dyn_rtl_unwind_ex();
  if (!strcmp(c, "rwx_suspend_flags_regs")) return run_rwx_suspend_flags_regs();
  if (!strcmp(c, "armorcache_smc_roundtrip")) return run_armorcache_roundtrip();
  if (!strcmp(c, "combined_torture")) return run_combined_torture();
  if (!strcmp(c, "fc_phase1")) return run_fc_phase1();
  if (!strcmp(c, "fc_phase2")) return run_fc_phase2();
  if (!strcmp(c, "combined_p1")) return run_combined_child(1);
  if (!strcmp(c, "combined_p2")) return run_combined_child(2);
  return 9;
}

int main(int argc, char **argv) {
  static const char *const cases[] = {
      "mt_byte_smc_indirect",
      "dyn_rtl_unwind_ex",
      "rwx_suspend_flags_regs",
      "armorcache_smc_roundtrip",
      "combined_torture",
  };
  if (argc >= 3 && !strcmp(argv[1], "child")) {
    t_child_init("packed_torture");
    T_SUB = 1;
    return run_case(argv[2]);
  }
  t_begin("packed_torture", 180000);
  t_run_cases(cases, sizeof cases / sizeof *cases, 45000);
  return t_end();
}
