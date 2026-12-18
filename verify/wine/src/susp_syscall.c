// susp_syscall: a sampling profiler's SuspendThread / GetThreadContext / ResumeThread loop, as Chromium's stack
// profiler (--start-stack-profiler) samples every CEF process. A victim that spends its time in syscalls keeps its
// callee-saved GPRs (rbx rbp rsi rdi r12-r15), XMM6-15, its syscalls' return values and its overlapped pipe reads
// (Mojo's channel). A victim inside STD ... CLD keeps DF: Armor's cooperative suspend resumes through an ARM64
// context, which carries no DF, so a backward rep movs/memmove would run forward after a sample.
#include "common.h"

// regcheck(fn, arg, seed): rbx rbp rsi rdi r12-r15 = seed ^ 1..8 and xmm6-15 = (seed ^ 9..18) in both halves, then
// fn(arg); returns a bitmask of the registers that changed (bit 0-7 GPRs, bit 8-17 XMM6-15) and leaves fn's rax in
// regcheck_ret.
uint64_t regcheck_ret;
uint64_t regcheck(void *fn, void *arg, uint64_t seed);
#define XSET(n, k) "mov %r8, %rax\n xor $" #k ", %rax\n movq %rax, %xmm" #n "\n punpcklqdq %xmm" #n ", %xmm" #n "\n"
#define XCHK(n, k, bit)                                                                                        \
  "mov 208(%rsp), %r11\n xor $" #k ", %r11\n movq %xmm" #n ", %r10\n cmp %r11, %r10\n je 1f\n bts $" #bit     \
  ", %r9\n1:\n movdqa %xmm" #n ", %xmm0\n psrldq $8, %xmm0\n movq %xmm0, %r10\n cmp %r11, %r10\n je 1f\n bts $" \
  #bit ", %r9\n1:\n"
#define GCHK(reg, k, bit) "mov 208(%rsp), %r11\n xor $" #k ", %r11\n cmp %r11, " reg "\n je 1f\n bts $" #bit ", %r9\n1:\n"
__asm__(
    ".text\n .globl regcheck\n regcheck:\n"
    "push %rbx\n push %rbp\n push %rsi\n push %rdi\n push %r12\n push %r13\n push %r14\n push %r15\n"
    "sub $216, %rsp\n"
    "movdqu %xmm6, 32(%rsp)\n movdqu %xmm7, 48(%rsp)\n movdqu %xmm8, 64(%rsp)\n movdqu %xmm9, 80(%rsp)\n"
    "movdqu %xmm10, 96(%rsp)\n movdqu %xmm11, 112(%rsp)\n movdqu %xmm12, 128(%rsp)\n movdqu %xmm13, 144(%rsp)\n"
    "movdqu %xmm14, 160(%rsp)\n movdqu %xmm15, 176(%rsp)\n"
    "mov %rcx, 192(%rsp)\n mov %rdx, 200(%rsp)\n mov %r8, 208(%rsp)\n"
    "mov %r8, %rbx\n xor $1, %rbx\n mov %r8, %rbp\n xor $2, %rbp\n mov %r8, %rsi\n xor $3, %rsi\n"
    "mov %r8, %rdi\n xor $4, %rdi\n mov %r8, %r12\n xor $5, %r12\n mov %r8, %r13\n xor $6, %r13\n"
    "mov %r8, %r14\n xor $7, %r14\n mov %r8, %r15\n xor $8, %r15\n"
    XSET(6, 9) XSET(7, 10) XSET(8, 11) XSET(9, 12) XSET(10, 13) XSET(11, 14) XSET(12, 15) XSET(13, 16) XSET(14, 17)
    XSET(15, 18)
    "mov 200(%rsp), %rcx\n xor %edx, %edx\n call *192(%rsp)\n"
    "mov %rax, regcheck_ret(%rip)\n xor %r9, %r9\n"
    GCHK("%rbx", 1, 0) GCHK("%rbp", 2, 1) GCHK("%rsi", 3, 2) GCHK("%rdi", 4, 3) GCHK("%r12", 5, 4)
    GCHK("%r13", 6, 5) GCHK("%r14", 7, 6) GCHK("%r15", 8, 7)
    XCHK(6, 9, 8) XCHK(7, 10, 9) XCHK(8, 11, 10) XCHK(9, 12, 11) XCHK(10, 13, 12) XCHK(11, 14, 13) XCHK(12, 15, 14)
    XCHK(13, 16, 15) XCHK(14, 17, 16) XCHK(15, 18, 17)
    "mov %r9, %rax\n"
    "movdqu 32(%rsp), %xmm6\n movdqu 48(%rsp), %xmm7\n movdqu 64(%rsp), %xmm8\n movdqu 80(%rsp), %xmm9\n"
    "movdqu 96(%rsp), %xmm10\n movdqu 112(%rsp), %xmm11\n movdqu 128(%rsp), %xmm12\n movdqu 144(%rsp), %xmm13\n"
    "movdqu 160(%rsp), %xmm14\n movdqu 176(%rsp), %xmm15\n"
    "add $216, %rsp\n"
    "pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rdi\n pop %rsi\n pop %rbp\n pop %rbx\n ret\n");

static volatile LONG stop, sampling;
static volatile LONG64 samples, sample_fail;
static HANDLE victim;

// The profiler: suspend, read the context (as base::SamplingProfiler's ScopedSuspendThread + GetThreadContext), resume.
static DWORD WINAPI sampler(void *p) {
  CONTEXT c;
  while (!stop) {
    if (!sampling) { Sleep(1); continue; }
    if (SuspendThread(victim) == (DWORD)-1) { InterlockedIncrement64(&sample_fail); continue; }
    c.ContextFlags = CONTEXT_FULL;
    if (!GetThreadContext(victim, &c)) InterlockedIncrement64(&sample_fail);
    if (ResumeThread(victim) == (DWORD)-1) InterlockedIncrement64(&sample_fail);
    InterlockedIncrement64(&samples);
    for (volatile int i = 0; i < (int)(ULONG_PTR)p; i++) {}
  }
  return 0;
}

static HANDLE ev_set, ev_unset;
static uint64_t WINAPI wait_set(void *h) { return WaitForSingleObject(h, 0); }        // 0 (WAIT_OBJECT_0)
static uint64_t WINAPI wait_block(void *h) { return WaitForSingleObject(h, 1); }      // 0x102 after ~1 ms blocked
static uint64_t WINAPI sleep_ex(void *h) { return SleepEx(0, TRUE); }                 // 0
static uint64_t WINAPI yield_ret(void *h) { return (uint64_t)SwitchToThread() | 2; }  // 2 or 3

typedef struct { const char *name; uint64_t (WINAPI *fn)(void *); void *arg; uint64_t want, alt; } call_case;
static call_case calls[4];
static volatile LONG64 reg_bad, ret_bad, reg_iters;
static volatile uint64_t first_mask, first_ret;
static volatile const char *first_case;

static DWORD WINAPI v_regs(void *p) {
  uint64_t seed = 0x5a5a000000000000ull;
  while (!stop) {
    for (int i = 0; i < 4; i++) {
      call_case *k = &calls[i];
      seed += 0x10000;
      uint64_t m = regcheck((void *)k->fn, k->arg, seed);
      uint64_t r = regcheck_ret;
      if (m && InterlockedIncrement64(&reg_bad) == 1) { first_mask = m; first_case = k->name; }
      if (r != k->want && r != k->alt && InterlockedIncrement64(&ret_bad) == 1) { first_ret = r; first_case = k->name; }
      InterlockedIncrement64(&reg_iters);
    }
  }
  return 0;
}

// DF set by STD across a polled loop (a back-edge is a suspend point): every PUSHFQ inside must still show it.
static volatile LONG64 df_bad, df_iters;
static DWORD WINAPI v_df(void *p) {
  while (!stop) {
    uint64_t bad = 0;
    __asm__ volatile("std\n mov $20000, %%ecx\n"
                     "1: pushfq\n pop %%rax\n bt $10, %%rax\n jc 2f\n inc %0\n"
                     "2: dec %%ecx\n jnz 1b\n cld\n"
                     : "+r"(bad)
                     :
                     : "rax", "rcx", "cc", "memory");
    if (bad) InterlockedAdd64(&df_bad, (LONG64)bad);
    InterlockedIncrement64(&df_iters);
  }
  return 0;
}

// Overlapped pipe reads completed through an I/O completion port: Mojo's channel on Windows.
#define REC 64
static HANDLE pipe_r, pipe_w, iocp;
static volatile LONG64 io_bad, io_recs;
static volatile char io_first[160];
static DWORD WINAPI writer(void *p) {
  unsigned char rec[REC];
  for (uint32_t seq = 0; !stop; seq++) {
    for (int i = 0; i < REC; i++) rec[i] = (unsigned char)(seq * 31 + i);
    memcpy(rec, &seq, 4);
    DWORD n;
    if (!WriteFile(pipe_w, rec, REC, &n, NULL) || n != REC) break;
  }
  return 0;
}
static DWORD WINAPI v_io(void *p) {
  unsigned char buf[REC];
  OVERLAPPED ov;
  for (uint32_t seq = 0; !stop; seq++) {
    memset(&ov, 0, sizeof ov);
    memset(buf, 0xcc, sizeof buf);
    DWORD n = 0;
    BOOL ok = ReadFile(pipe_r, buf, REC, NULL, &ov);
    DWORD e = ok ? 0 : GetLastError();
    if (!ok && e != ERROR_IO_PENDING) {
      if (InterlockedIncrement64(&io_bad) == 1) snprintf((char *)io_first, sizeof io_first, "ReadFile err=%lu seq=%u", e, seq);
      break;
    }
    ULONG_PTR key = 0;
    OVERLAPPED *got = NULL;
    ok = GetQueuedCompletionStatus(iocp, &n, &key, &got, 5000);
    uint32_t s;
    memcpy(&s, buf, 4);
    int body = 1;
    for (int i = 4; i < REC; i++) body &= buf[i] == (unsigned char)(seq * 31 + i);
    if (!ok || n != REC || key != 0x55 || got != &ov || s != seq || !body) {
      if (InterlockedIncrement64(&io_bad) == 1)
        snprintf((char *)io_first, sizeof io_first, "ok=%d err=%lu n=%lu key=%llx ov_ok=%d seq=%u got=%u body=%d", ok,
                 ok ? 0 : GetLastError(), n, (unsigned long long)key, got == &ov, seq, s, body);
      if (!ok || s != seq) break;
    }
    InterlockedIncrement64(&io_recs);
  }
  return 0;
}

static void run(const char *name, LPTHREAD_START_ROUTINE fn, DWORD ms, int spin) {
  PHASE(name);
  stop = 0;
  samples = sample_fail = 0;
  victim = CreateThread(NULL, 0, fn, NULL, 0, NULL);
  HANDLE s = CreateThread(NULL, 0, sampler, (void *)(ULONG_PTR)spin, 0, NULL);
  sampling = 1;
  Sleep(ms);
  sampling = 0;
  stop = 1;
  WaitForSingleObject(s, 5000);
  if (WaitForSingleObject(victim, 6000) != WAIT_OBJECT_0) INFO(name, "victim still running");
  CloseHandle(s);
  CloseHandle(victim);
}

int main(int argc, char **argv) {
  t_begin("susp_syscall", 60000);
  DWORD ms = 3000;
  char b[16];
  if (GetEnvironmentVariableA("SUSP_MS", b, sizeof b)) ms = (DWORD)atol(b);

  ev_set = CreateEventA(NULL, TRUE, TRUE, NULL);
  ev_unset = CreateEventA(NULL, TRUE, FALSE, NULL);
  calls[0] = (call_case){"wait_set", wait_set, ev_set, 0, 0};
  calls[1] = (call_case){"wait_block", wait_block, ev_unset, 0x102, 0x102};
  calls[2] = (call_case){"sleep_ex", sleep_ex, NULL, 0, 0};
  calls[3] = (call_case){"yield", yield_ret, NULL, 2, 3};

  // Baseline without the sampler: the check itself must hold.
  reg_bad = ret_bad = reg_iters = 0;
  victim = CreateThread(NULL, 0, v_regs, NULL, 0, NULL);
  Sleep(300);
  stop = 1;
  WaitForSingleObject(victim, 5000);
  CloseHandle(victim);
  CHECK("regs_nosample", reg_iters > 0 && !reg_bad && !ret_bad, "iters=%lld reg_bad=%lld ret_bad=%lld mask=%llx ret=%llx case=%s",
        reg_iters, reg_bad, ret_bad, (unsigned long long)first_mask, (unsigned long long)first_ret,
        first_case ? (const char *)first_case : "-");

  for (int spin = 0; spin <= 2000; spin += 2000) {
    reg_bad = ret_bad = reg_iters = 0;
    first_mask = first_ret = 0;
    first_case = NULL;
    run(spin ? "regs_sampled_slow" : "regs_sampled", v_regs, ms, spin);
    CHECK(spin ? "regs_sampled_slow" : "regs_sampled", reg_iters > 0 && !reg_bad && !ret_bad && !sample_fail,
          "iters=%lld samples=%lld sample_fail=%lld reg_bad=%lld ret_bad=%lld mask=%llx ret=%llx case=%s", reg_iters,
          samples, sample_fail, reg_bad, ret_bad, (unsigned long long)first_mask, (unsigned long long)first_ret,
          first_case ? (const char *)first_case : "-");
    t_mix(reg_bad);
    t_mix(ret_bad);
  }

  df_bad = df_iters = 0;
  run("df_sampled", v_df, ms, 0);
  CHECK("df_sampled", df_iters > 0 && !df_bad && !sample_fail, "loops=%lld samples=%lld sample_fail=%lld df_lost=%lld",
        df_iters, samples, sample_fail, df_bad);
  t_mix(df_bad);

  char pname[64];
  snprintf(pname, sizeof pname, "\\\\.\\pipe\\susp_syscall_%lu", GetCurrentProcessId());
  pipe_r = CreateNamedPipeA(pname, PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE | PIPE_WAIT, 1, 1 << 16,
                            1 << 16, 0, NULL);
  pipe_w = CreateFileA(pname, GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
  iocp = CreateIoCompletionPort(pipe_r, NULL, 0x55, 1);
  if (pipe_r == INVALID_HANDLE_VALUE || pipe_w == INVALID_HANDLE_VALUE || !iocp) {
    SKIP("io_sampled", "pipe/iocp setup failed err=%lu", GetLastError());
  } else {
    HANDLE w = CreateThread(NULL, 0, writer, NULL, 0, NULL);
    run("io_sampled", v_io, ms, 0);
    CloseHandle(pipe_w);
    WaitForSingleObject(w, 5000);
    CHECK("io_sampled", io_recs > 0 && !io_bad && !sample_fail, "recs=%lld samples=%lld sample_fail=%lld bad=%lld first=[%s]",
          io_recs, samples, sample_fail, io_bad, io_bad ? (const char *)io_first : "-");
    t_mix(io_bad);
  }
  return t_end();
}
