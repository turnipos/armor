// Shared helpers for the Armor Phase 2 Wine tests (x86-64 Windows, llvm-mingw).
// Output contract, one line each:
//   PASS <test>.<case> <detail>     FAIL <test>.<case> <detail>     INFO <test>.<case> <detail>
//   SKIP <test>.<case> <why>        HANG <test> phase=<case>        (watchdog fired; exit code 3)
//   RESULT <test> PASS|FAIL pass=N fail=M sum=<checksum>          (exit 0 = PASS, 1 = FAIL)
// Every test has an in-process watchdog (TEST_TIMEOUT_MS env, default per test) and run-all.sh adds an outer
// `timeout`, so a hang shows up as HANG even if the watchdog thread itself is stuck.
#pragma once
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *T_NAME = "?";
static volatile const char *T_PHASE = "start";
static volatile LONG T_PASS, T_FAIL;
static volatile long T_STEP;  // optional progress counter, shown on HANG
static uint64_t T_SUM = 1469598103934665603ull;  // FNV-1a over every checked value

static void t_mix(uint64_t v) {
  for (int i = 0; i < 8; i++) { T_SUM ^= (v >> (i * 8)) & 0xff; T_SUM *= 1099511628211ull; }
}

#define PHASE(p) (T_PHASE = (p))
#define CHECK(name, cond, ...)                                                              \
  do {                                                                                      \
    int c_ = !!(cond);                                                                      \
    printf("%s %s.%s ", c_ ? "PASS" : "FAIL", T_NAME, name);                                \
    printf(__VA_ARGS__);                                                                    \
    printf("\n");                                                                           \
    if (c_) InterlockedIncrement(&T_PASS); else InterlockedIncrement(&T_FAIL);              \
  } while (0)
#define INFO(name, ...) do { printf("INFO %s.%s ", T_NAME, name); printf(__VA_ARGS__); printf("\n"); } while (0)
#define SKIP(name, ...) do { printf("SKIP %s.%s ", T_NAME, name); printf(__VA_ARGS__); printf("\n"); } while (0)

static DWORD WINAPI t_watchdog(void *p) {
  Sleep((DWORD)(ULONG_PTR)p);
  printf("HANG %s phase=%s step=%ld\n", T_NAME, (const char *)T_PHASE, T_STEP);
  fflush(stdout);
  TerminateProcess(GetCurrentProcess(), 3);
  return 0;
}

static void t_begin(const char *name, DWORD default_ms) {
  T_NAME = name;
  setvbuf(stdout, NULL, _IONBF, 0);
  char buf[32];
  DWORD ms = default_ms;
  if (GetEnvironmentVariableA("TEST_TIMEOUT_MS", buf, sizeof buf)) ms = (DWORD)atol(buf);
  CloseHandle(CreateThread(NULL, 0, t_watchdog, (void *)(ULONG_PTR)ms, 0, NULL));
}

static int T_SUB;  // set in child processes: their summary line is SUBRESULT, so run-all reads only the parent's
static int t_end(void) {
  printf("%s %s %s pass=%ld fail=%ld sum=%016llx\n", T_SUB ? "SUBRESULT" : "RESULT", T_NAME, T_FAIL ? "FAIL" : "PASS", (long)T_PASS,
         (long)T_FAIL, (unsigned long long)T_SUM);
  fflush(stdout);
  return T_FAIL ? 1 : 0;
}

// Run this exe again as a child with extra args; returns the exit code, or 0x103 (STILL_ACTIVE) on timeout
// (child killed). The child inherits stdout so its lines interleave with ours.
static DWORD t_child(const char *args, DWORD timeout_ms) {
  char exe[MAX_PATH], cmd[MAX_PATH + 256];
  GetModuleFileNameA(NULL, exe, sizeof exe);
  snprintf(cmd, sizeof cmd, "\"%s\" %s", exe, args);
  STARTUPINFOA si = {sizeof si};
  PROCESS_INFORMATION pi;
  if (!CreateProcessA(NULL, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) return 0xdead;
  DWORD rc = 0x103;
  if (WaitForSingleObject(pi.hProcess, timeout_ms) == WAIT_OBJECT_0) GetExitCodeProcess(pi.hProcess, &rc);
  else TerminateProcess(pi.hProcess, 0x103);
  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);
  return rc;
}

// Tiny x64 emitters for generated code.
static unsigned char *emit_mov_eax_ret(unsigned char *p, uint32_t v) {  // mov eax, imm32 ; ret
  *p++ = 0xb8; memcpy(p, &v, 4); p += 4; *p++ = 0xc3; return p;
}
#ifdef _WIN64
static unsigned char *emit_jmp_abs(unsigned char *p, const void *to) {  // jmp [rip+0] ; dq to
  *p++ = 0xff; *p++ = 0x25; memset(p, 0, 4); p += 4; memcpy(p, &to, 8); return p + 8;
}
#endif
typedef uint32_t (*fn_u32)(void);
typedef uint64_t (*fn_u64_u64)(uint64_t);

static void *t_alloc(SIZE_T n, DWORD prot) { return VirtualAlloc(NULL, n, MEM_COMMIT | MEM_RESERVE, prot); }

static double t_now(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

// Generic per-case child runner. Child exit codes: 0 PASS, 11 wrong behaviour, 12 right event but wrong details,
// 9 setup failed, 0x103 hung (killed), anything else = the child died (exception code).
static const char *t_rc_text(DWORD rc) {
  switch (rc) {
    case 0: return "ok";
    case 11: return "wrong behaviour";
    case 12: return "wrong details";
    case 9: return "setup failed";
    case 0x103: return "child HUNG";
    default: return "child died";
  }
}
static void t_run_cases(const char *const *cases, size_t n, DWORD timeout_ms) {
  for (size_t i = 0; i < n; i++) {
    char a[96];
    snprintf(a, sizeof a, "child %s", cases[i]);
    PHASE(cases[i]);
    DWORD rc = t_child(a, timeout_ms);
    CHECK(cases[i], rc == 0, "child_exit=%#lx (%s)", (unsigned long)rc, t_rc_text(rc));
    t_mix(rc);
  }
}
static void t_child_init(const char *name) { T_NAME = name; setvbuf(stdout, NULL, _IONBF, 0); }
