// recv_into_code: socket receives into a page holding translated code (spec §4.4 row "Kernel copies", R2·H, R4).
// Spec R2·H expected recvmsg() EFAULT here. Wine's sock_recv first pre-touches every iov with
// virtual_check_buffer_for_write (W/unix/socket.c:931): a user-space write inside the syscall, so Wine's unix-side
// SEGV unprotect + dirty-page queue handles it before recvmsg runs. Expected: passes with those patches
// (docs/runtime.md), fails with STATUS_ACCESS_VIOLATION on upstream Wine.
//   recv_ready     : data queued before recv()
//   recv_blocking  : recv() first, data sent 200 ms later
//   wsarecv_async  : overlapped WSARecv pending, data sent later
//   wsarecv_reprotect : same, but the page's code runs again while the receive is pending, so the emulator
//                    re-protects it; the completion's recvmsg (async_recv_proc → virtual_locked_recvmsg) then hits
//                    EFAULT → check_write_access refuses (needs Wine check_write_access fix)
//   rw_control     : recv_blocking into a never-executed RW page (must always pass)
#include <winsock2.h>
#include "io_common.h"

static SOCKET a, b;
static void pair(void) {
  WSADATA w;
  WSAStartup(MAKEWORD(2, 2), &w);
  SOCKET l = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in sa = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  int len = sizeof sa;
  bind(l, (struct sockaddr *)&sa, sizeof sa);
  listen(l, 1);
  getsockname(l, (struct sockaddr *)&sa, &len);
  a = WSASocketA(AF_INET, SOCK_STREAM, 0, NULL, 0, WSA_FLAG_OVERLAPPED);
  connect(a, (struct sockaddr *)&sa, sizeof sa);
  b = accept(l, NULL, NULL);
  closesocket(l);
  if (a == INVALID_SOCKET || b == INVALID_SOCKET) ExitProcess(9);
}

static DWORD WINAPI late_send(void *p) {
  Sleep(200);
  send(b, (const char *)io_payload, 6, 0);
  return 0;
}

static int reprotect;  // run code in the page after the receive is pending (re-translates → re-protects it)
static int do_recv(unsigned char *dst, const char *cs, int early, int overlapped) {
  if (early) send(b, (const char *)io_payload, 6, 0);
  else CloseHandle(CreateThread(NULL, 0, late_send, NULL, 0, NULL));
  int n;
  DWORD err = 0;
  if (overlapped) {
    WSABUF wb = {6, (char *)dst};
    WSAOVERLAPPED ov = {0};
    ov.hEvent = WSACreateEvent();
    DWORD got = 0, flags = 0;
    int r = WSARecv(a, &wb, 1, NULL, &flags, &ov, NULL);
    err = r ? (DWORD)WSAGetLastError() : 0;
    if (reprotect) { ((fn_u32)io_page)(); ((fn_u32)(io_page + IO_NEW_CODE_OFF))(); }
    printf("INFO recv_into_code.%s WSARecv %s (err=%lu)\n", cs, err == WSA_IO_PENDING ? "pending" : "immediate", err);
    if (r == 0 || err == WSA_IO_PENDING) {
      if (WSAGetOverlappedResult(a, &ov, &got, TRUE, &flags)) n = (int)got, err = 0;
      else n = -1, err = WSAGetLastError();
    } else n = -1;
  } else {
    n = 0;
    while (n < 6) {  // TCP may split
      int r = recv(a, (char *)dst + n, 6 - n, 0);
      if (r <= 0) { n = -1; err = WSAGetLastError(); break; }
      n += r;
    }
  }
  if (dst != io_page + IO_NEW_CODE_OFF) {
    printf("INFO recv_into_code.%s n=%d err=%lu\n", cs, n, err);
    return n == 6 && !memcmp(dst, io_payload, 6) ? 0 : 11;
  }
  return io_verify(cs, n == 6, overlapped ? "WSARecv" : "recv", n == 6 ? 6 : err);
}

// Child cases end with TerminateProcess: a late writer thread or pending I/O made process exit hang now and then
// (seen once under each engine), which is not what these tests measure.
static int child_case(const char *c) {
  setvbuf(stdout, NULL, _IONBF, 0);
  unsigned char *dst = io_setup();
  pair();
  if (!strcmp(c, "recv_ready")) return do_recv(dst, c, 1, 0);
  if (!strcmp(c, "recv_blocking")) return do_recv(dst, c, 0, 0);
  if (!strcmp(c, "wsarecv_async")) return do_recv(dst, c, 0, 1);
  if (!strcmp(c, "wsarecv_reprotect")) { reprotect = 1; return do_recv(dst, c, 0, 1); }
  if (!strcmp(c, "rw_control")) return do_recv(t_alloc(4096, PAGE_READWRITE), c, 0, 0);
  return 8;
}

int main(int argc, char **argv) {
  T_NAME = "recv_into_code";
  if (argc == 3 && !strcmp(argv[1], "child")) TerminateProcess(GetCurrentProcess(), child_case(argv[2]));
  t_begin("recv_into_code", 120000);
  static const char *const cases[] = {"recv_ready", "recv_blocking", "wsarecv_async", "wsarecv_reprotect", "rw_control"};
  io_run_cases(cases, sizeof cases / sizeof *cases);
  return t_end();
}
