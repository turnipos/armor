// Direct RtlUnwind / RtlUnwindEx calls from x64 code (no exception dispatched first), as packed games and
// vcruntime's `_local_unwind` make them: the unwind starts in ntdll's EC code, crosses the entry thunk Armor
// entered, unwinds the x64 frames and resumes at a target inside an outer x64 frame through NtContinue.
// The target must see that frame's x64 nonvolatile registers exactly: rbx, rbp, rsi, rdi, r12-r15, rsp,
// xmm6-xmm15, and rax = the return value. The frames in between save and clobber every one of them.
//
// Cases (each in a child process):
//   unwind        G calls RtlUnwind(frame, target, NULL, retval)
//   unwindex      G calls RtlUnwindEx(frame, target, NULL, retval, &ctx, NULL) (stack args through x4)
//   handler       F -> H -> G -> RtlUnwind: H has a language handler Wine must call while unwinding
//   loop          `unwind` and `handler` 2000 times each (the game repeated one unwind ~60 times)
#include "common.h"

typedef struct {
  uint64_t gpr[10];  // rax rbx rbp rsi rdi r12 r13 r14 r15 rsp
  uint8_t xmm[10][16];
  uint64_t body_rsp;
} regs_t;

void unwind_f(regs_t *out, void *next, uint64_t mode);
void unwind_g(void *frame, void *target, uint64_t mode);
void unwind_h(void *frame, void *target, uint64_t mode);
static volatile LONG handler_calls;

EXCEPTION_DISPOSITION unwind_lang_handler(EXCEPTION_RECORD *rec, void *frame, CONTEXT *ctx, void *dc) {
  (void)frame; (void)ctx; (void)dc;
  if (rec->ExceptionFlags & EXCEPTION_UNWINDING) InterlockedIncrement(&handler_calls);
  return ExceptionContinueSearch;
}

// clang-format off
__asm__(
  ".intel_syntax noprefix\n"
  ".section .rdata,\"dr\"\n"
  ".p2align 4\n"
  "unwind_xmm_pat:\n"
  "  .byte 0x60,0x61,0x62,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x6b,0x6c,0x6d,0x6e,0x6f\n"
  "  .byte 0x70,0x71,0x72,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x7b,0x7c,0x7d,0x7e,0x7f\n"
  "  .byte 0x80,0x81,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x8b,0x8c,0x8d,0x8e,0x8f\n"
  "  .byte 0x90,0x91,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0x9b,0x9c,0x9d,0x9e,0x9f\n"
  "  .byte 0xa0,0xa1,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,0xab,0xac,0xad,0xae,0xaf\n"
  "  .byte 0xb0,0xb1,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xbb,0xbc,0xbd,0xbe,0xbf\n"
  "  .byte 0xc0,0xc1,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xcb,0xcc,0xcd,0xce,0xcf\n"
  "  .byte 0xd0,0xd1,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xdb,0xdc,0xdd,0xde,0xdf\n"
  "  .byte 0xe0,0xe1,0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xeb,0xec,0xed,0xee,0xef\n"
  "  .byte 0xf0,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa,0xfb,0xfc,0xfd,0xfe,0xff\n"
  ".text\n"

  // unwind_f(out, next, mode): the target frame. 8 pushes + 0xd8 = 16-byte aligned body.
  ".globl unwind_f\n"
  ".def unwind_f; .scl 2; .type 32; .endef\n"
  ".seh_proc unwind_f\n"
  "unwind_f:\n"
  "  push rbp\n  .seh_pushreg rbp\n"
  "  push rbx\n  .seh_pushreg rbx\n"
  "  push rsi\n  .seh_pushreg rsi\n"
  "  push rdi\n  .seh_pushreg rdi\n"
  "  push r12\n  .seh_pushreg r12\n"
  "  push r13\n  .seh_pushreg r13\n"
  "  push r14\n  .seh_pushreg r14\n"
  "  push r15\n  .seh_pushreg r15\n"
  "  sub rsp, 0xd8\n  .seh_stackalloc 0xd8\n"
  "  movaps [rsp+0x30], xmm6\n  .seh_savexmm xmm6, 0x30\n"
  "  movaps [rsp+0x40], xmm7\n  .seh_savexmm xmm7, 0x40\n"
  "  movaps [rsp+0x50], xmm8\n  .seh_savexmm xmm8, 0x50\n"
  "  movaps [rsp+0x60], xmm9\n  .seh_savexmm xmm9, 0x60\n"
  "  movaps [rsp+0x70], xmm10\n  .seh_savexmm xmm10, 0x70\n"
  "  movaps [rsp+0x80], xmm11\n  .seh_savexmm xmm11, 0x80\n"
  "  movaps [rsp+0x90], xmm12\n  .seh_savexmm xmm12, 0x90\n"
  "  movaps [rsp+0xa0], xmm13\n  .seh_savexmm xmm13, 0xa0\n"
  "  movaps [rsp+0xb0], xmm14\n  .seh_savexmm xmm14, 0xb0\n"
  "  movaps [rsp+0xc0], xmm15\n  .seh_savexmm xmm15, 0xc0\n"
  "  .seh_endprologue\n"
  "  mov [rsp+0xd0], rcx\n"
  "  mov [rcx+0xf0], rsp\n"  // out->body_rsp
  "  mov rbx, 0x1111111111111111\n"
  "  mov rbp, 0x2222222222222222\n"
  "  mov rsi, 0x3333333333333333\n"
  "  mov rdi, 0x4444444444444444\n"
  "  mov r12, 0x5555555555555555\n"
  "  mov r13, 0x6666666666666666\n"
  "  mov r14, 0x7777777777777777\n"
  "  mov r15, 0x0123456789abcdef\n"
  "  movaps xmm6, [rip+unwind_xmm_pat+0x00]\n"
  "  movaps xmm7, [rip+unwind_xmm_pat+0x10]\n"
  "  movaps xmm8, [rip+unwind_xmm_pat+0x20]\n"
  "  movaps xmm9, [rip+unwind_xmm_pat+0x30]\n"
  "  movaps xmm10, [rip+unwind_xmm_pat+0x40]\n"
  "  movaps xmm11, [rip+unwind_xmm_pat+0x50]\n"
  "  movaps xmm12, [rip+unwind_xmm_pat+0x60]\n"
  "  movaps xmm13, [rip+unwind_xmm_pat+0x70]\n"
  "  movaps xmm14, [rip+unwind_xmm_pat+0x80]\n"
  "  movaps xmm15, [rip+unwind_xmm_pat+0x90]\n"
  "  mov rax, rdx\n"
  "  mov rcx, rsp\n"  // TargetFrame: this frame's establisher frame (no frame register)
  "  lea rdx, [rip+unwind_f_target]\n"
  "  call rax\n"
  "  ud2\n"
  "unwind_f_target:\n"
  "  mov r11, [rsp+0xd0]\n"
  "  mov [r11+0x00], rax\n"
  "  mov [r11+0x08], rbx\n"
  "  mov [r11+0x10], rbp\n"
  "  mov [r11+0x18], rsi\n"
  "  mov [r11+0x20], rdi\n"
  "  mov [r11+0x28], r12\n"
  "  mov [r11+0x30], r13\n"
  "  mov [r11+0x38], r14\n"
  "  mov [r11+0x40], r15\n"
  "  mov [r11+0x48], rsp\n"
  "  movups [r11+0x50], xmm6\n"
  "  movups [r11+0x60], xmm7\n"
  "  movups [r11+0x70], xmm8\n"
  "  movups [r11+0x80], xmm9\n"
  "  movups [r11+0x90], xmm10\n"
  "  movups [r11+0xa0], xmm11\n"
  "  movups [r11+0xb0], xmm12\n"
  "  movups [r11+0xc0], xmm13\n"
  "  movups [r11+0xd0], xmm14\n"
  "  movups [r11+0xe0], xmm15\n"
  "  movaps xmm6, [rsp+0x30]\n"
  "  movaps xmm7, [rsp+0x40]\n"
  "  movaps xmm8, [rsp+0x50]\n"
  "  movaps xmm9, [rsp+0x60]\n"
  "  movaps xmm10, [rsp+0x70]\n"
  "  movaps xmm11, [rsp+0x80]\n"
  "  movaps xmm12, [rsp+0x90]\n"
  "  movaps xmm13, [rsp+0xa0]\n"
  "  movaps xmm14, [rsp+0xb0]\n"
  "  movaps xmm15, [rsp+0xc0]\n"
  "  add rsp, 0xd8\n"
  "  pop r15\n  pop r14\n  pop r13\n  pop r12\n  pop rdi\n  pop rsi\n  pop rbx\n  pop rbp\n"
  "  ret\n"
  ".seh_endproc\n"

  // unwind_g(frame, target, mode): saves and clobbers every nonvolatile, then unwinds. Body layout:
  // [0, 0x20) home, 0x20 arg5, 0x28 arg6, [0x30, 0xd0) xmm saves, [0xd0, 0x5a0) CONTEXT.
  ".globl unwind_g\n"
  ".def unwind_g; .scl 2; .type 32; .endef\n"
  ".seh_proc unwind_g\n"
  "unwind_g:\n"
  "  push rbp\n  .seh_pushreg rbp\n"
  "  push rbx\n  .seh_pushreg rbx\n"
  "  push rsi\n  .seh_pushreg rsi\n"
  "  push rdi\n  .seh_pushreg rdi\n"
  "  push r12\n  .seh_pushreg r12\n"
  "  push r13\n  .seh_pushreg r13\n"
  "  push r14\n  .seh_pushreg r14\n"
  "  push r15\n  .seh_pushreg r15\n"
  "  sub rsp, 0x5a8\n  .seh_stackalloc 0x5a8\n"
  "  movaps [rsp+0x30], xmm6\n  .seh_savexmm xmm6, 0x30\n"
  "  movaps [rsp+0x40], xmm7\n  .seh_savexmm xmm7, 0x40\n"
  "  movaps [rsp+0x50], xmm8\n  .seh_savexmm xmm8, 0x50\n"
  "  movaps [rsp+0x60], xmm9\n  .seh_savexmm xmm9, 0x60\n"
  "  movaps [rsp+0x70], xmm10\n  .seh_savexmm xmm10, 0x70\n"
  "  movaps [rsp+0x80], xmm11\n  .seh_savexmm xmm11, 0x80\n"
  "  movaps [rsp+0x90], xmm12\n  .seh_savexmm xmm12, 0x90\n"
  "  movaps [rsp+0xa0], xmm13\n  .seh_savexmm xmm13, 0xa0\n"
  "  movaps [rsp+0xb0], xmm14\n  .seh_savexmm xmm14, 0xb0\n"
  "  movaps [rsp+0xc0], xmm15\n  .seh_savexmm xmm15, 0xc0\n"
  "  .seh_endprologue\n"
  "  mov rbx, -1\n  mov rbp, -2\n  mov rsi, -3\n  mov rdi, -4\n"
  "  mov r12, -5\n  mov r13, -6\n  mov r14, -7\n  mov r15, -8\n"
  "  pcmpeqd xmm6, xmm6\n  pcmpeqd xmm7, xmm7\n  pcmpeqd xmm8, xmm8\n  pcmpeqd xmm9, xmm9\n"
  "  pcmpeqd xmm10, xmm10\n  pcmpeqd xmm11, xmm11\n  pcmpeqd xmm12, xmm12\n  pcmpeqd xmm13, xmm13\n"
  "  pcmpeqd xmm14, xmm14\n  pcmpeqd xmm15, xmm15\n"
  "  mov r9, 0x5150\n"  // ReturnValue
  "  cmp r8, 1\n"
  "  je unwind_g_ex\n"
  "  xor r8d, r8d\n"  // no EXCEPTION_RECORD: STATUS_UNWIND
  "  call qword ptr [rip+__imp_RtlUnwind]\n"
  "  ud2\n"
  "unwind_g_ex:\n"
  "  xor r8d, r8d\n"
  "  lea rax, [rsp+0xd0]\n"
  "  mov [rsp+0x20], rax\n"
  "  mov qword ptr [rsp+0x28], 0\n"
  "  call qword ptr [rip+__imp_RtlUnwindEx]\n"
  "  ud2\n"
  ".seh_endproc\n"

  // unwind_h(frame, target, mode): an intermediate frame with a language handler, then unwind_g.
  ".globl unwind_h\n"
  ".def unwind_h; .scl 2; .type 32; .endef\n"
  ".seh_proc unwind_h\n"
  "unwind_h:\n"
  "  push rbx\n  .seh_pushreg rbx\n"
  "  push r12\n  .seh_pushreg r12\n"
  "  sub rsp, 0x28\n  .seh_stackalloc 0x28\n"
  "  .seh_handler unwind_lang_handler, @unwind\n"
  "  .seh_endprologue\n"
  "  mov rbx, 0x0badc0de0badc0de\n"
  "  mov r12, rbx\n"
  "  xor r8d, r8d\n"
  "  call unwind_g\n"
  "  nop\n"
  "  add rsp, 0x28\n"
  "  pop r12\n  pop rbx\n"
  "  ret\n"
  ".seh_endproc\n"
  ".att_syntax prefix\n");
// clang-format on

static const uint64_t want_gpr[9] = {0x5150, 0x1111111111111111ull, 0x2222222222222222ull, 0x3333333333333333ull,
                                     0x4444444444444444ull, 0x5555555555555555ull, 0x6666666666666666ull,
                                     0x7777777777777777ull, 0x0123456789abcdefull};
static const char *const gpr_name[10] = {"rax", "rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15", "rsp"};

// One unwind through `next` (unwind_g or unwind_h). 0 when every register is exact.
static int check_once(void *next, uint64_t mode, int verbose) {
  regs_t r;
  memset(&r, 0xcc, sizeof r);
  unwind_f(&r, next, mode);
  int bad = 0;
  for (int i = 0; i < 9; i++)
    if (r.gpr[i] != want_gpr[i]) {
      bad++;
      if (verbose) printf("INFO rtl_unwind.%s %s=%016llx want %016llx\n", T_PHASE, gpr_name[i],
                          (unsigned long long)r.gpr[i], (unsigned long long)want_gpr[i]);
    }
  if (r.gpr[9] != r.body_rsp) {
    bad++;
    if (verbose) printf("INFO rtl_unwind.%s rsp=%016llx want %016llx\n", T_PHASE, (unsigned long long)r.gpr[9],
                        (unsigned long long)r.body_rsp);
  }
  for (int k = 0; k < 10; k++)
    for (int b = 0; b < 16; b++)
      if (r.xmm[k][b] != (uint8_t)(0x60 + 16 * k + b)) {
        bad++;
        if (verbose) printf("INFO rtl_unwind.%s xmm%d[%d]=%02x\n", T_PHASE, 6 + k, b, r.xmm[k][b]);
        break;
      }
  return bad;
}

static int run_case(const char *c) {
  T_PHASE = c;
  if (!strcmp(c, "unwind")) return check_once((void *)unwind_g, 0, 1) ? 11 : 0;
  if (!strcmp(c, "unwindex")) return check_once((void *)unwind_g, 1, 1) ? 11 : 0;
  if (!strcmp(c, "handler")) {
    handler_calls = 0;
    int bad = check_once((void *)unwind_h, 0, 1);
    if (handler_calls != 1) printf("INFO rtl_unwind.handler handler_calls=%ld want 1\n", (long)handler_calls);
    return bad || handler_calls != 1 ? 11 : 0;
  }
  if (!strcmp(c, "loop")) {
    handler_calls = 0;
    for (int i = 0; i < 2000; i++) {
      T_STEP = i;
      if (check_once((void *)unwind_g, i & 1, i < 3) || check_once((void *)unwind_h, 0, i < 3)) {
        printf("INFO rtl_unwind.loop failed at iteration %d\n", i);
        return 11;
      }
    }
    return handler_calls == 2000 ? 0 : 12;
  }
  return 9;
}

int main(int argc, char **argv) {
  static const char *const cases[] = {"unwind", "unwindex", "handler", "loop"};
  if (argc >= 3 && !strcmp(argv[1], "child")) {
    t_child_init("rtl_unwind");
    T_SUB = 1;
    return run_case(argv[2]);
  }
  t_begin("rtl_unwind", 120000);
  t_run_cases(cases, sizeof cases / sizeof *cases, 60000);
  return t_end();
}
