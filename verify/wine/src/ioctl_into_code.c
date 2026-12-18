// ioctl_into_code: non-ReadFile syscalls whose output lands in a page holding translated code (spec §4.4 row
// "Kernel copies", R2·H, R4). Each Wine path copies differently:
//   pipe_peek  : DeviceIoControl(FSCTL_PIPE_PEEK) → server ioctl, virtual_locked_server_call → check_write_access
//                refuses a non-writable page (needs Wine check_write_access fix)
//   reg_query, reg_enum : RegQueryValueExA / RegEnumValueA. kernelbase bounces through its own buffer and memcpy's
//                (EC code store → ordinary SMC fault), so these are controls
//   nt_query_value, nt_enum_value : NtQueryValueKey / NtEnumerateValueKey with the info in the code page. Plain
//                wine_server_call: the reply is read() straight into the buffer; EFAULT there is
//                server_protocol_perror → abort_thread (no retry; needs read_reply_data handling too)
//   rpm_cross  : ReadProcessMemory from another process → virtual_check_buffer_for_write touches the page first
//                (user-space write inside the syscall → unix SEGV unprotect path), then a plain server call
//   rpm_self   : ReadProcessMemory(GetCurrentProcess()) → memmove in the unix side (unix SEGV unprotect path)
//   rw_control : pipe_peek into a never-executed RW page (must always pass)
#include "io_common.h"
#include <winternl.h>
#ifndef FSCTL_PIPE_PEEK
#define FSCTL_PIPE_PEEK 0x0011400C  // CTL_CODE(FILE_DEVICE_NAMED_PIPE, 3, METHOD_BUFFERED, FILE_READ_DATA)
#endif

static const unsigned char k_payload[6] = {0xb8, 0x42, 0x42, 0, 0, 0xc3};  // = io_payload, but in .rdata

static int pipe_peek(unsigned char *dst, const char *cs) {
  char name[64];
  snprintf(name, sizeof name, "\\\\.\\pipe\\fwt-io-%lu", GetCurrentProcessId());
  HANDLE srv = CreateNamedPipeA(name, PIPE_ACCESS_DUPLEX, PIPE_TYPE_BYTE | PIPE_WAIT, 1, 4096, 4096, 0, NULL);
  HANDLE cl = CreateFileA(name, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
  DWORD n = 0;
  WriteFile(cl, io_payload, 6, &n, NULL);
  // FILE_PIPE_PEEK_BUFFER header is 16 bytes; place it so Data lands on dst
  unsigned char *out = dst - 16;
  DWORD got = 0;
  BOOL ok = DeviceIoControl(srv, FSCTL_PIPE_PEEK, NULL, 0, out, 16 + 6, &got, NULL);
  DWORD err = GetLastError();
  if (dst != io_page + IO_NEW_CODE_OFF) {
    printf("INFO ioctl_into_code.%s ok=%d got=%lu err=%lu\n", cs, ok, got, err);
    return ok && got == 22 && !memcmp(dst, io_payload, 6) ? 0 : 11;
  }
  return io_verify(cs, ok && got == 22, "DeviceIoControl(FSCTL_PIPE_PEEK)", ok ? got : err);
}

static HKEY reg_key(void) {
  HKEY k;
  char sub[64];
  snprintf(sub, sizeof sub, "Software\\armor-wt-%lu", GetCurrentProcessId());
  RegCreateKeyExA(HKEY_CURRENT_USER, sub, 0, NULL, REG_OPTION_VOLATILE, KEY_ALL_ACCESS, NULL, &k, NULL);
  RegSetValueExA(k, "code", 0, REG_BINARY, io_payload, 6);
  return k;
}

static int reg_query(unsigned char *dst) {
  HKEY k = reg_key();
  DWORD type, len = 6;
  LONG r = RegQueryValueExA(k, "code", NULL, &type, dst, &len);
  return io_verify("reg_query", r == ERROR_SUCCESS && len == 6, "RegQueryValueExA", r ? (unsigned long)r : len);
}

static int reg_enum(unsigned char *dst) {
  HKEY k = reg_key();
  char nm[16];
  DWORD nl = sizeof nm, type, len = 6;
  LONG r = RegEnumValueA(k, 0, nm, &nl, NULL, &type, dst, &len);
  return io_verify("reg_enum", r == ERROR_SUCCESS && len == 6, "RegEnumValueA", r ? (unsigned long)r : len);
}

// Direct NT calls: the server reply goes straight into the caller's buffer (no kernelbase bounce buffer).
typedef LONG(NTAPI *nqvk_t)(HANDLE, UNICODE_STRING *, int, void *, ULONG, ULONG *);
typedef LONG(NTAPI *nevk_t)(HANDLE, ULONG, int, void *, ULONG, ULONG *);
static int nt_value(unsigned char *dst, int enumerate) {
  const char *cs = enumerate ? "nt_enum_value" : "nt_query_value";
  HKEY k = reg_key();
  HMODULE nt = GetModuleHandleA("ntdll.dll");
  // KEY_VALUE_PARTIAL_INFORMATION { ULONG TitleIndex, Type, DataLength; UCHAR Data[]; } → Data at +12
  unsigned char *info = dst - 12;
  ULONG len = 0;
  LONG st;
  if (enumerate) st = ((nevk_t)GetProcAddress(nt, "NtEnumerateValueKey"))(k, 0, 2, info, 12 + 6, &len);
  else {
    UNICODE_STRING n = {8, 10, L"code"};
    st = ((nqvk_t)GetProcAddress(nt, "NtQueryValueKey"))(k, &n, 2, info, 12 + 6, &len);
  }
  return io_verify(cs, st == 0 && len == 18, enumerate ? "NtEnumerateValueKey" : "NtQueryValueKey",
                   st ? (unsigned long)st : len);
}

static int holder(const char *ev) {
  HANDLE e = OpenEventA(EVENT_MODIFY_STATE, FALSE, ev);
  volatile unsigned char x = k_payload[0];  // keep it
  (void)x;
  SetEvent(e);
  Sleep(30000);
  return 0;
}

static int rpm(unsigned char *dst, int cross) {
  const char *cs = cross ? "rpm_cross" : "rpm_self";
  HANDLE proc = GetCurrentProcess(), child = NULL;
  const void *src = k_payload;
  if (cross) {
    char ev[64], exe[MAX_PATH], cmd[MAX_PATH + 96];
    snprintf(ev, sizeof ev, "fwt-ready-%lu", GetCurrentProcessId());
    HANDLE e = CreateEventA(NULL, TRUE, FALSE, ev);
    GetModuleFileNameA(NULL, exe, sizeof exe);
    snprintf(cmd, sizeof cmd, "\"%s\" holder %s", exe, ev);
    STARTUPINFOA si = {sizeof si};
    PROCESS_INFORMATION pi;
    if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) return 9;
    if (WaitForSingleObject(e, 10000) != WAIT_OBJECT_0) return 9;
    child = proc = pi.hProcess;
    // same image; find its base through the PEB (ImageBaseAddress at +0x10)
    typedef LONG(NTAPI * qip_t)(HANDLE, int, void *, ULONG, ULONG *);
    qip_t qip = (qip_t)GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtQueryInformationProcess");
    PROCESS_BASIC_INFORMATION pbi;
    qip(proc, 0, &pbi, sizeof pbi, NULL);
    uintptr_t base = 0;
    SIZE_T n = 0;
    ReadProcessMemory(proc, (char *)pbi.PebBaseAddress + 0x10, &base, 8, &n);
    src = (const char *)base + ((const char *)k_payload - (const char *)GetModuleHandleA(NULL));
  }
  SIZE_T got = 0;
  BOOL ok = ReadProcessMemory(proc, src, dst, 6, &got);
  DWORD err = GetLastError();
  if (child) TerminateProcess(child, 0);
  return io_verify(cs, ok && got == 6, "ReadProcessMemory", ok ? (unsigned long)got : err);
}

// Child cases end with TerminateProcess: a late writer thread or pending I/O made process exit hang now and then
// (seen once under each engine), which is not what these tests measure.
static int child_case(const char *c) {
  setvbuf(stdout, NULL, _IONBF, 0);
  unsigned char *dst = io_setup();
  if (!strcmp(c, "pipe_peek")) return pipe_peek(dst, c);
  if (!strcmp(c, "reg_query")) return reg_query(dst);
  if (!strcmp(c, "reg_enum")) return reg_enum(dst);
  if (!strcmp(c, "nt_query_value")) return nt_value(dst, 0);
  if (!strcmp(c, "nt_enum_value")) return nt_value(dst, 1);
  if (!strcmp(c, "rpm_cross")) return rpm(dst, 1);
  if (!strcmp(c, "rpm_self")) return rpm(dst, 0);
  if (!strcmp(c, "rw_control")) return pipe_peek((unsigned char *)t_alloc(4096, PAGE_READWRITE) + 256, c);
  return 8;
}

int main(int argc, char **argv) {
  T_NAME = "ioctl_into_code";
  if (argc == 3 && !strcmp(argv[1], "holder")) return holder(argv[2]);
  if (argc == 3 && !strcmp(argv[1], "child")) TerminateProcess(GetCurrentProcess(), child_case(argv[2]));
  t_begin("ioctl_into_code", 180000);
  static const char *const cases[] = {"pipe_peek", "reg_query", "reg_enum", "nt_query_value", "nt_enum_value", "rpm_cross", "rpm_self", "rw_control"};
  io_run_cases(cases, sizeof cases / sizeof *cases);
  return t_end();
}
