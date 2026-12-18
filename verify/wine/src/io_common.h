// Shared by readfile_code / recv_into_code / ioctl_into_code: an RWX page whose first bytes are translated code
// (so an emulator has write-protected the page), with an I/O target inside the same page.
// Each case runs in its own child process because some Wine paths kill the thread on EFAULT
// (server.c read_reply_data → server_protocol_perror). Child exit codes:
//   0 data landed and the new code ran        11 the I/O call failed cleanly (error code printed)
//   12 data landed but stale code ran          other: the child died (crash, or Wine's abort_thread after
//                                                 "wine client error: read: Bad address") or hung (0x103)
#pragma once
#include "common.h"

#define IO_NEW_CODE_OFF 0x100  // the I/O writes fresh code here
#define IO_NEW_VALUE 0x4242u

static unsigned char io_payload[6];  // mov eax, IO_NEW_VALUE ; ret
static unsigned char *io_page;

static unsigned char *io_setup(void) {
  emit_mov_eax_ret(io_payload, IO_NEW_VALUE);
  io_page = t_alloc(4096, PAGE_EXECUTE_READWRITE);
  emit_mov_eax_ret(io_page, 1);
  emit_mov_eax_ret(io_page + IO_NEW_CODE_OFF, 7);  // old code at the target, translated too
  if (((fn_u32)io_page)() != 1 || ((fn_u32)(io_page + IO_NEW_CODE_OFF))() != 7) ExitProcess(9);
  return io_page + IO_NEW_CODE_OFF;
}

// After the I/O reported `ok` (bytes written == 6): check the bytes and run them.
static int io_verify(const char *cs, int ok, const char *how, unsigned long err) {
  if (!ok) {
    printf("INFO %s.%s io failed: %s err=%#lx\n", T_NAME, cs, how, err);
    return 11;
  }
  int bytes = !memcmp(io_page + IO_NEW_CODE_OFF, io_payload, 6);
  uint32_t r = ((fn_u32)(io_page + IO_NEW_CODE_OFF))();
  uint32_t r0 = ((fn_u32)io_page)();
  printf("INFO %s.%s io ok (%s) bytes=%s ran=%#x first=%#x\n", T_NAME, cs, how, bytes ? "new" : "OLD", r, r0);
  return (bytes && r == IO_NEW_VALUE && r0 == 1) ? 0 : 12;
}

static const char *io_rc_text(DWORD rc) {
  switch (rc) {
    case 0: return "new code ran";
    case 11: return "I/O failed with an error";
    case 12: return "STALE code ran";
    case 0x103: return "child HUNG";
    case 9: return "setup failed";
    default: return "child died (crash or Wine abort_thread)";
  }
}

// Parent side: run each case in a child, one CHECK per case.
static void io_run_cases(const char *const *cases, size_t n) {
  for (size_t i = 0; i < n; i++) {
    char a[96];
    snprintf(a, sizeof a, "child %s", cases[i]);
    PHASE(cases[i]);
    DWORD rc = t_child(a, 20000);
    CHECK(cases[i], rc == 0, "child_exit=%#lx (%s)", (unsigned long)rc, io_rc_text(rc));
    t_mix(rc);
  }
}
