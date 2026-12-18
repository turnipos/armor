// kiued_hook: anti-cheat/Detours-style hook on ntdll's x64 KiUserExceptionDispatcher (spec §5.6, §8 Machine row).
// Wine ARM64EC: when the x64 thunk's first 16 bytes differ from boot, prepare_exception_arm64ec calls it through
// dispatch_call_no_redirect (W/signal_arm64ec.c:1318-1320, 1335-1341) with the x64 CONTEXT at rsp+8. The hook
// takes the context offset from the thunk's lea, finds the EXCEPTION_RECORD by scanning, and validates both.
//   probe        : the thunk starts with cld; mov pWow64PrepareForException(%rip),%rax (fc 48 8b 05) — else SKIP
//   observe      : 200 AVs, hook sees each (code + Rip), returns; VEH handles
//   hook_handles : 200 AVs, hook fixes the context and NtContinue()s itself; VEH never runs
//   int3, raise  : breakpoint and RaiseException pass through the hook
//   unhook       : bytes restored → hook no longer called
#include "common.h"

NTSYSAPI NTSTATUS NTAPI NtContinue(PCONTEXT, BOOLEAN);

static volatile LONG hook_hits, hook_valid, veh_hits, mode;
static volatile DWORD expect_code;
static volatile ULONG_PTR expect_rip;

// The record pointer the thunk computes is wrong on Proton 11-14.2 (it passes ctx+0x880; the record is at
// ctx+0xa20). The hook finds the record by scanning from the context on the first hit and reports both.
static volatile ULONG_PTR found_off;
static volatile LONG thunk_rec_ok, thunk_rec_bad;
void hook_c(EXCEPTION_RECORD *thunk_rec, CONTEXT *ctx) {
  hook_hits++;
  if (!found_off && ctx->Rip == expect_rip && expect_rip)
    for (unsigned char *q = (unsigned char *)ctx + 0x400; q < (unsigned char *)ctx + 0x3000; q += 8) {
      EXCEPTION_RECORD *r = (EXCEPTION_RECORD *)q;
      if (r->ExceptionCode == expect_code && (ULONG_PTR)r->ExceptionAddress == expect_rip) { found_off = q - (unsigned char *)ctx; break; }
    }
  if (!found_off) return;
  EXCEPTION_RECORD *rec = (EXCEPTION_RECORD *)((unsigned char *)ctx + found_off);
  if (thunk_rec == rec) thunk_rec_ok++; else thunk_rec_bad++;
  if (rec->ExceptionCode == expect_code && ctx->Rip == expect_rip && (ULONG_PTR)rec->ExceptionAddress == expect_rip)
    hook_valid++;
  if (mode == 2 && rec->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && ctx->Rip == expect_rip) {
    ctx->Rip += 3;
    ctx->Rax = 0x5eed;
    NtContinue(ctx, FALSE);
  }
}

// Offsets from rsp at hook entry, parsed from the thunk's own lea instructions (they differ between Wine builds).
uint64_t rec_off, ctx_off;
__asm__(".globl kiued_hook\nkiued_hook:\n"
        "  mov ctx_off(%rip),%rdx\n  add %rsp,%rdx\n"
        "  mov rec_off(%rip),%rcx\n  add %rsp,%rcx\n"
        "  sub $0x28,%rsp\n"
        "  call hook_c\n"
        "  add $0x28,%rsp\n"
        "  ret\n");
extern void kiued_hook(void);

static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  DWORD c = e->ExceptionRecord->ExceptionCode;
  if (c == EXCEPTION_ACCESS_VIOLATION && e->ContextRecord->Rcx == 0) { veh_hits++; e->ContextRecord->Rip += 3; e->ContextRecord->Rax = 0x7e4; return EXCEPTION_CONTINUE_EXECUTION; }
  if (c == EXCEPTION_BREAKPOINT) { veh_hits++; e->ContextRecord->Rip += 1; return EXCEPTION_CONTINUE_EXECUTION; }
  if (c == 0xE0001234) { veh_hits++; return EXCEPTION_CONTINUE_EXECUTION; }
  return EXCEPTION_CONTINUE_SEARCH;
}

// Fault sites with known addresses.
__asm__(".globl av_site\nav_site:\n  xor %ecx,%ecx\n  xor %eax,%eax\nav_insn:\n  .byte 0x89,0x41,0x00\n  ret\n"
        ".globl bp_site\nbp_site:\nbp_insn:\n  int3\n  ret\n");
extern uint32_t av_site(void);
extern void bp_site(void);
extern char av_insn[], bp_insn[];

static void patch(void *at, const void *bytes, size_t n) {
  DWORD old;
  VirtualProtect(at, n, PAGE_EXECUTE_READWRITE, &old);
  memcpy(at, bytes, n);
  VirtualProtect(at, n, old, &old);
  FlushInstructionCache(GetCurrentProcess(), at, n);
}

int main(void) {
  t_begin("kiued_hook", 60000);
  unsigned char *ki = (unsigned char *)GetProcAddress(GetModuleHandleA("ntdll.dll"), "KiUserExceptionDispatcher");
  PHASE("probe");
  if (!ki || ki[0] != 0xfc || ki[1] != 0x48 || ki[2] != 0x8b || ki[3] != 0x05) {
    SKIP("probe", "unexpected thunk at %p: %02x %02x %02x %02x", ki, ki ? ki[0] : 0, ki ? ki[1] : 0, ki ? ki[2] : 0,
         ki ? ki[3] : 0);
    return t_end();
  }
  // ... test rax,rax ; jz ; sub $0x28,%rsp (48 83 ec 28) ; lea D32(%rsp),%rcx (48 8d 8c 24) ; lea D8(%rsp),%rdx (48 8d 54 24)
  unsigned char *q = ki + 4;
  while (q < ki + 32 && !(q[0] == 0x48 && q[1] == 0x83 && q[2] == 0xec)) q++;
  if (q >= ki + 32 || memcmp(q + 4, "\x48\x8d\x8c\x24", 4) || memcmp(q + 12, "\x48\x8d\x54\x24", 4)) {
    SKIP("probe", "thunk layout not recognised at %p", ki);
    return t_end();
  }
  int32_t d32; memcpy(&d32, q + 8, 4);
  rec_off = (uint64_t)(d32 - q[3]); ctx_off = (uint64_t)(q[16] - q[3]);
  INFO("probe", "thunk=%p rec=rsp+%#llx ctx=rsp+%#llx", ki, (unsigned long long)rec_off, (unsigned long long)ctx_off);
  unsigned char orig[14], jmp[14];
  memcpy(orig, ki, 14);
  emit_jmp_abs(jmp, (void *)kiued_hook);
  void *vh = AddVectoredExceptionHandler(1, veh);
  patch(ki, jmp, 14);

  PHASE("observe");
  mode = 1; expect_code = EXCEPTION_ACCESS_VIOLATION; expect_rip = (ULONG_PTR)av_insn;
  int badr = 0;
  for (int i = 0; i < 200; i++) if (av_site() != 0x7e4) badr++;
  CHECK("observe", hook_hits == 200 && hook_valid == 200 && veh_hits == 200 && !badr, "hook=%ld valid=%ld veh=%ld badret=%d",
        (long)hook_hits, (long)hook_valid, (long)veh_hits, badr);
  t_mix(hook_hits * 1000 + hook_valid);
  INFO("observe", "record at ctx+%#llx; thunk-computed record pointer right=%ld wrong=%ld (Wine thunk layout, not emulator)",
       (unsigned long long)found_off, (long)thunk_rec_ok, (long)thunk_rec_bad);

  PHASE("hook_handles");
  hook_hits = hook_valid = veh_hits = 0; mode = 2;
  badr = 0;
  for (int i = 0; i < 200; i++) if (av_site() != 0x5eed) badr++;
  CHECK("hook_handles", hook_hits == 200 && veh_hits == 0 && !badr, "hook=%ld veh=%ld badret=%d", (long)hook_hits,
        (long)veh_hits, badr);
  t_mix(hook_hits * 1000 + veh_hits);

  PHASE("int3");
  hook_hits = hook_valid = veh_hits = 0; mode = 1; expect_code = EXCEPTION_BREAKPOINT; expect_rip = (ULONG_PTR)bp_insn;
  for (int i = 0; i < 50; i++) bp_site();
  CHECK("int3", hook_hits == 50 && hook_valid == 50 && veh_hits == 50, "hook=%ld valid=%ld veh=%ld", (long)hook_hits,
        (long)hook_valid, (long)veh_hits);

  PHASE("raise");
  hook_hits = veh_hits = 0; expect_code = 0xE0001234; expect_rip = 0;
  for (int i = 0; i < 50; i++) RaiseException(0xE0001234, 0, 0, NULL);
  // Wine's RtlRaiseException dispatches in user mode without KiUserExceptionDispatcher, so the hook count is
  // informational (native Windows behaviour depends on the build); VEH must still see all 50.
  CHECK("raise", veh_hits == 50, "veh=%ld", (long)veh_hits);
  INFO("raise", "hook_hits=%ld (informational)", (long)hook_hits);

  PHASE("unhook");
  patch(ki, orig, 14);
  hook_hits = veh_hits = 0; mode = 1;
  for (int i = 0; i < 50; i++) av_site();
  CHECK("unhook", hook_hits == 0 && veh_hits == 50, "hook=%ld veh=%ld", (long)hook_hits, (long)veh_hits);
  RemoveVectoredExceptionHandler(vh);
  return t_end();
}
