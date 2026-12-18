// hooked_ntdll: a game hooks the ntdll exports the emulator itself calls (MH Rise hooks NtQueryVirtualMemory), then
// spins in anonymous RWX code with ARMOR_SAMPLE_RIP=1 for > 6 s, so the sampler thread sleeps, reports every 2 s
// and looks up regions and file names while the hooks are live.
//
// The hooks are `mov r11, imm64 ; jmp r11` over the export's first 13 bytes: Wine's ARM64EC call checker follows
// only intact syscall stubs, fast-forward sequences and `jmp [rip]`, so EC code that calls the export through its
// import now takes the exit thunk. In the emulator DLL that thunk calls a NULL `__os_arm64x_dispatch_call_no_redirect`
// (Wine fills it before ExitToX64 exists): Armor b63d6da crashed calling address 0 from its sampler's
// NtQueryVirtualMemory (`libarm64ecarmor+0x15318c`). Each hook counts its calls and passes through: syscall stubs
// to a copy of the original stub (a raw syscall), fast-forward sequences to their EC body.
//   parent : runs `child` with ARMOR_SAMPLE_RIP=1 in its environment; PASS = the child exits 0
//   child  : hooks, spins (SMC'd RWX loop on 2 threads; one exits early so ThreadTerm runs hooked), checks results,
//            exits with the hooks still in place (ProcessTerm: stats, samples, disk cache)
#include "common.h"

static const char *const NAMES[] = {
  "NtQueryVirtualMemory", "NtDelayExecution", "NtWriteFile", "NtYieldExecution", "NtFlushProcessWriteBuffers",
  "NtClose", "NtAllocateVirtualMemory", "NtFreeVirtualMemory", "NtProtectVirtualMemory", "NtQueryInformationThread",
  "NtGetContextThread", "NtSuspendThread", "NtCreateFile", "NtReadFile", "NtQueryInformationFile",
  "NtSetInformationFile", "NtQueryInformationProcess", "RtlAllocateHeap", "RtlFreeHeap",
};
#define N_HOOKS (sizeof NAMES / sizeof NAMES[0])
static volatile uint64_t hits[N_HOOKS];

static void patch(void *at, const void *bytes, size_t n) {
  DWORD old;
  VirtualProtect(at, n, PAGE_EXECUTE_READWRITE, &old);
  memcpy(at, bytes, n);
  VirtualProtect(at, n, old, &old);
  FlushInstructionCache(GetCurrentProcess(), at, n);
}

static unsigned char *mov_r11(unsigned char *p, const volatile void *v) {  // mov r11, imm64
  *p++ = 0x49; *p++ = 0xbb; memcpy(p, (const void *)&v, 8); return p + 8;
}

// Hook `name`: export → hook stub (count, jmp tramp) → trampoline (original behaviour). 0 = not hooked.
static const char *hook(unsigned char *page, size_t i) {
  unsigned char *fn = (unsigned char *)GetProcAddress(GetModuleHandleA("ntdll.dll"), NAMES[i]);
  if (!fn) return NULL;
  unsigned char *stub = page + i * 64, *tramp = stub + 32, *p = stub;
  const char *kind;
  if (!memcmp(fn, "\x4c\x8b\xd1\xb8", 4)) {  // mov r10, rcx ; mov eax, id ; … syscall ; ret
    memcpy(tramp, fn, 32);
    kind = "syscall";
  } else if (!memcmp(fn, "\x48\x8b\xc4\x48\x89\x58\x20\x55\x5d\xe9", 10)) {  // fast-forward: … ; jmp ec_body
    int32_t rel;
    memcpy(&rel, fn + 10, 4);
    memcpy(tramp, fn, 9);
    emit_jmp_abs(tramp + 9, fn + 14 + rel);
    kind = "ffs";
  } else {
    return NULL;
  }
  p = mov_r11(p, &hits[i]);
  *p++ = 0xf0; *p++ = 0x49; *p++ = 0xff; *p++ = 0x03;  // lock inc qword [r11]
  p = mov_r11(p, tramp);
  *p++ = 0x41; *p++ = 0xff; *p++ = 0xe3;               // jmp r11
  unsigned char jmp[13], *q = mov_r11(jmp, stub);
  *q++ = 0x41; *q++ = 0xff; *q++ = 0xe3;
  patch(fn, jmp, sizeof jmp);
  return kind;
}

// mov ecx, imm32 ; xor eax, eax ; 1: add rax, rcx ; dec ecx ; jnz 1b ; ret  →  n(n+1)/2 (imm32 rewritten: SMC)
static const unsigned char LOOP[] = {0xb9, 0, 0, 0, 0, 0x31, 0xc0, 0x48, 0x01, 0xc8, 0xff, 0xc9, 0x75, 0xf9, 0xc3};

typedef struct { unsigned char *code; DWORD ms; volatile LONG bad, runs; } spin_t;

static void spin(spin_t *s) {
  ULONGLONG end = GetTickCount64() + s->ms;
  uint32_t n = 3000000;
  while (GetTickCount64() < end) {
    n = n % 4000000 + 1000003;
    memcpy(s->code + 1, &n, 4);  // SMC on the RWX page between calls
    uint64_t r = ((uint64_t (*)(void))s->code)();
    if (r != (uint64_t)n * (n + 1) / 2) s->bad++;
    s->runs++;
    MEMORY_BASIC_INFORMATION mbi;  // the game's own calls go through the hooks too
    if (!VirtualQuery(s->code, &mbi, sizeof mbi) || mbi.Type != MEM_PRIVATE) s->bad++;
    if (s->runs % 16 == 0) Sleep(1);
  }
}

static DWORD WINAPI spin_thread(void *p) {
  spin((spin_t *)p);
  return 0;
}

static int child(int only_n, char **only) {
  T_SUB = 1;
  t_begin("hooked_ntdll", 60000);
  char env[8] = "";
  GetEnvironmentVariableA("ARMOR_SAMPLE_RIP", env, sizeof env);
  INFO("env", "ARMOR_SAMPLE_RIP=%s", env);
  PHASE("hook");
  unsigned char *page = t_alloc(N_HOOKS * 64, PAGE_EXECUTE_READWRITE);
  spin_t a = {t_alloc(4096, PAGE_EXECUTE_READWRITE), 6500}, b = {t_alloc(4096, PAGE_EXECUTE_READWRITE), 2500};
  if (!page || !a.code || !b.code) return 9;
  memcpy(a.code, LOOP, sizeof LOOP);
  memcpy(b.code, LOOP, sizeof LOOP);
  int hooked = 0;
  for (size_t i = 0; i < N_HOOKS; i++) {
    int want = !only_n;
    for (int k = 0; k < only_n; k++) want |= !strcmp(only[k], NAMES[i]);
    const char *kind = want ? hook(page, i) : NULL;
    if (kind) hooked++;
    INFO("hook", "%s %s", NAMES[i], kind ? kind : "not hooked (unknown prologue)");
  }
  CHECK("hooked", hooked >= (only_n ? only_n : 10), "%d/%d exports hooked", hooked, (int)N_HOOKS);

  PHASE("spin");
  ULONGLONG t0 = GetTickCount64();
  HANDLE th = CreateThread(NULL, 0, spin_thread, &b, 0, NULL);
  spin(&a);
  WaitForSingleObject(th, INFINITE);  // exited 4 s ago: ThreadTerm ran with the hooks live
  CloseHandle(th);
  ULONGLONG dt = GetTickCount64() - t0;
  CHECK("spin", a.bad == 0 && b.bad == 0 && a.runs > 0 && b.runs > 0 && dt >= 6000,
        "main runs=%ld bad=%ld, thread runs=%ld bad=%ld, %llu ms", (long)a.runs, (long)a.bad, (long)b.runs, (long)b.bad,
        (unsigned long long)dt);
  t_mix(a.bad + b.bad);

  PHASE("counts");
  CHECK("hooks_live", only_n || (hits[0] > 0 && hits[1] > 0), "NtQueryVirtualMemory=%llu NtDelayExecution=%llu",
        (unsigned long long)hits[0], (unsigned long long)hits[1]);
  for (size_t i = 0; i < N_HOOKS; i++) INFO("counts", "%s=%llu", NAMES[i], (unsigned long long)hits[i]);
  return t_end();  // exits hooked: ProcessTerm prints stats/samples and saves the disk cache through Armor's own calls
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "child")) return child(argc - 2, argv + 2);  // `child NAME…`: hook only these
  t_begin("hooked_ntdll", 100000);
  PHASE("child");
  SetEnvironmentVariableA("ARMOR_SAMPLE_RIP", "1");
  DWORD rc = t_child("child", 60000);
  CHECK("child", rc == 0, "child_exit=%#lx (%s)", (unsigned long)rc, t_rc_text(rc));
  t_mix(rc);
  return t_end();
}
