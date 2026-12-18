// readfile_code: ReadFile of fresh x64 code into a page that already holds translated code (spec §4.3
// BTCpu64NotifyReadFile, §8 SMC row "readfile_code.c incl. overlapped"). NtReadFile is the one kernel-copy path
// with an emulator hook, so this is the control for recv_into_code / ioctl_into_code.
//   file_sync       : synchronous ReadFile from a disk file
//   file_overlapped : FILE_FLAG_OVERLAPPED ReadFile + GetOverlappedResult
//   pipe_ready      : anonymous pipe, data written before the read
//   pipe_pending    : named pipe, overlapped read issued first (STATUS_PENDING), data written 200 ms later
//   pipe_pending_reprotect : same, but the page's code runs while the read is pending (re-protect); the
//                     completion's read() (virtual_locked_read) then hits EFAULT → check_write_access refuses
//   rw_control      : same pipe read into a never-executed RW page (must always pass)
#include "io_common.h"

static int file_case(int overlapped) {
  char dir[MAX_PATH], path[MAX_PATH];
  GetTempPathA(sizeof dir, dir);
  GetTempFileNameA(dir, "fwt", 0, path);
  HANDLE w = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
  DWORD n = 0;
  WriteFile(w, io_payload, 6, &n, NULL);
  CloseHandle(w);
  HANDLE r = CreateFileA(path, GENERIC_READ, 0, NULL, OPEN_EXISTING,
                         FILE_FLAG_DELETE_ON_CLOSE | (overlapped ? FILE_FLAG_OVERLAPPED : 0), NULL);
  unsigned char *dst = io_page + IO_NEW_CODE_OFF;
  BOOL ok;
  n = 0;
  if (overlapped) {
    OVERLAPPED ov = {0};
    ov.hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
    ok = ReadFile(r, dst, 6, NULL, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(r, &ov, &n, TRUE);
    else if (ok) GetOverlappedResult(r, &ov, &n, TRUE);
  } else ok = ReadFile(r, dst, 6, &n, NULL);
  DWORD err = GetLastError();
  CloseHandle(r);
  return io_verify(overlapped ? "file_overlapped" : "file_sync", ok && n == 6, "ReadFile", ok ? n : err);
}

static int pipe_ready(void) {
  HANDLE rd, wr;
  CreatePipe(&rd, &wr, NULL, 0);
  DWORD n = 0;
  WriteFile(wr, io_payload, 6, &n, NULL);
  BOOL ok = ReadFile(rd, io_page + IO_NEW_CODE_OFF, 6, &n, NULL);
  return io_verify("pipe_ready", ok && n == 6, "ReadFile(pipe)", ok ? n : GetLastError());
}

static HANDLE pw;
static DWORD WINAPI late_writer(void *p) {
  Sleep(200);
  DWORD n;
  WriteFile(pw, io_payload, 6, &n, NULL);
  return 0;
}

static int reprotect;
static int pipe_pending(unsigned char *dst, const char *cs) {
  char name[64];
  snprintf(name, sizeof name, "\\\\.\\pipe\\fwt-%lu-%s", GetCurrentProcessId(), cs);
  HANDLE srv = CreateNamedPipeA(name, PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE | PIPE_WAIT, 1, 4096,
                                4096, 0, NULL);
  pw = CreateFileA(name, GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
  OVERLAPPED ov = {0};
  ov.hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
  DWORD n = 0;
  BOOL ok = ReadFile(srv, dst, 6, NULL, &ov);
  DWORD e0 = GetLastError();
  if (reprotect) { ((fn_u32)io_page)(); ((fn_u32)(io_page + IO_NEW_CODE_OFF))(); }
  CloseHandle(CreateThread(NULL, 0, late_writer, NULL, 0, NULL));
  if (!ok && e0 == ERROR_IO_PENDING) ok = GetOverlappedResult(srv, &ov, &n, TRUE);
  else if (ok) GetOverlappedResult(srv, &ov, &n, TRUE);
  printf("INFO readfile_code.%s first ReadFile %s (err=%lu)\n", cs, e0 == ERROR_IO_PENDING ? "pending" : "immediate", e0);
  if (dst != io_page + IO_NEW_CODE_OFF) return ok && n == 6 && !memcmp(dst, io_payload, 6) ? 0 : 11;
  return io_verify(cs, ok && n == 6, "ReadFile(named pipe, overlapped)", ok ? n : GetLastError());
}

// Child cases end with TerminateProcess: a late writer thread or pending I/O made process exit hang now and then
// (seen once under each engine), which is not what these tests measure.
static int child_case(const char *c) {
  setvbuf(stdout, NULL, _IONBF, 0);
  io_setup();
  if (!strcmp(c, "file_sync")) return file_case(0);
  if (!strcmp(c, "file_overlapped")) return file_case(1);
  if (!strcmp(c, "pipe_ready")) return pipe_ready();
  if (!strcmp(c, "pipe_pending")) return pipe_pending(io_page + IO_NEW_CODE_OFF, c);
  if (!strcmp(c, "pipe_pending_reprotect")) { reprotect = 1; return pipe_pending(io_page + IO_NEW_CODE_OFF, c); }
  if (!strcmp(c, "rw_control")) return pipe_pending((unsigned char *)t_alloc(4096, PAGE_READWRITE), c);
  return 8;
}

int main(int argc, char **argv) {
  T_NAME = "readfile_code";
  if (argc == 3 && !strcmp(argv[1], "child")) TerminateProcess(GetCurrentProcess(), child_case(argv[2]));
  t_begin("readfile_code", 150000);
  static const char *const cases[] = {"file_sync", "file_overlapped", "pipe_ready", "pipe_pending", "pipe_pending_reprotect", "rw_control"};
  io_run_cases(cases, sizeof cases / sizeof *cases);
  return t_end();
}
