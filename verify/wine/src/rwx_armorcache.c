// rwx_armorcache: a packed image's RWX code section through `.armorcache` (format 8 verified records).
//
// MH Rise (SteamStub + packer) has every section RWX except `.bind`; before format 8 `.armorcache` kept only
// code in immutable sections, so its ~1.25M regions recompiled every launch. This exe has a writable executable
// section `.vcode` with N small functions (`lea eax, [rcx + imm32]; ret`, 16 bytes apart). Each case is a child
// process sharing one ARMOR_CACHE_DIR; the parent reads the exe's `.armorcache` between them:
//   cold    : run all N; the file holds a verified record (flag 0x10, guest bytes) for each function
//   warm    : same bytes: right results, and the verified records are unchanged (a record that did not match
//             would have been replaced: Armor drops it and stages the recompiled region)
//   patched : the child rewrites every 3rd function's imm32 before calling it (another unpack): the new values,
//             never the cached ones, and the file now holds records with the new bytes for exactly those
//   back    : a fresh process has the original bytes again: original values (no patched record runs), and the
//             file has the original bytes again
// Under FEX (no `.armorcache`) every case still checks results; the file checks SKIP.
#include "common.h"

#define N 3000
#define STRIDE 16
#define IMM(k) ((uint32_t)(k) * 7919u + 1u)
#define PATCHED(k) (IMM(k) + 5u)

extern unsigned char vc_start[];
// clang-format off
__asm__(
  ".section .vcode,\"xw\"\n"
  ".globl vc_start\n"
  ".p2align 4\n"
  "vc_start:\n"
  ".set vck, 0\n"
  ".rept 3000\n"
  "  .byte 0x8d, 0x81\n"            // lea eax, [rcx + imm32]
  "  .long vck * 7919 + 1\n"
  "  .byte 0xc3\n"                  // ret
  "  .p2align 4, 0xcc\n"
  "  .set vck, vck + 1\n"
  ".endr\n"
  ".text\n");
// clang-format on

typedef uint32_t (*fn_lea)(uint32_t);

static int call_all(int patched) {
  int bad = 0;
  for (uint32_t k = 0; k < N; k++) {
    fn_lea f = (fn_lea)(vc_start + STRIDE * k);
    uint32_t want = (patched && k % 3 == 0 ? PATCHED(k) : IMM(k)) + k;
    if (f(k) != want) {
      if (bad++ < 5) printf("INFO rwx_armorcache.call k=%u got=%#x want=%#x\n", k, f(k), want);
    }
  }
  return bad;
}

static int child(const char *c) {
  t_child_init("rwx_armorcache");
  T_SUB = 1;
  if (!strcmp(c, "run")) return call_all(0) ? 11 : 0;
  if (!strcmp(c, "patch")) {
    for (uint32_t k = 0; k < N; k += 3) {
      uint32_t v = PATCHED(k);
      memcpy(vc_start + STRIDE * k + 2, &v, 4);  // the section is RWX: no VirtualProtect, no notification
    }
    return call_all(1) ? 11 : 0;
  }
  return 9;
}

// ---- `.armorcache` reader (crates/armor-runtime/src/diskcache.rs, format 8) ----

static uint64_t rd(const unsigned char *p, int n) {
  uint64_t v = 0;
  for (int i = n - 1; i >= 0; i--) v = (v << 8) | p[i];
  return v;
}

// Per function k: the imm32 in its verified record's guest bytes, or 0 (no verified record).
static uint32_t rec_imm[N];

// Parse `path`; returns 1 if it is this exe's file (load base and image size match), filling rec_imm.
static int read_cache(const char *path, uint64_t base, uint32_t size, uint32_t vcode_rva) {
  FILE *f = fopen(path, "rb");
  if (!f) return 0;
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  unsigned char *b = malloc(len > 0 ? len : 1);
  if (!b || fread(b, 1, len, f) != (size_t)len) { fclose(f); free(b); return 0; }
  fclose(f);
  int mine = 0;
  long pos = 0;
  while (pos + 80 <= len && !memcmp(b + pos, "ARMORCC\0", 8)) {
    uint32_t ver = (uint32_t)rd(b + pos + 8, 4), count = (uint32_t)rd(b + pos + 12, 4);
    uint32_t img = (uint32_t)rd(b + pos + 36, 4);
    uint64_t load = rd(b + pos + 56, 8), payload = rd(b + pos + 64, 8);
    if (ver != 8 || load != base || img != size) break;
    if (pos == 0) memset(rec_imm, 0, sizeof rec_imm);
    mine = 1;
    long p = pos + 80, end = pos + 80 + (long)payload;
    for (uint32_t i = 0; i < count && p + 30 <= end; i++) {
      const unsigned char *r = b + p;
      uint32_t rva = (uint32_t)rd(r, 4);
      uint32_t glen = (uint32_t)rd(r + 4, 2), flags = r[8];
      uint32_t exits = (uint32_t)rd(r + 10, 2), ic = (uint32_t)rd(r + 12, 2), pcs = (uint32_t)rd(r + 14, 2);
      uint32_t faults = (uint32_t)rd(r + 16, 2), code = (uint32_t)rd(r + 18, 4), relocs = (uint32_t)rd(r + 26, 2);
      long body = 30 + code + exits * 12 + ic * 13 + pcs * 8 + faults * 8 + relocs * 4;
      if (flags & 0x10) {
        const unsigned char *g = r + body + 8;  // after the hints fingerprint
        if (rva >= vcode_rva && (rva - vcode_rva) % STRIDE == 0 && (rva - vcode_rva) / STRIDE < N && glen >= 6 &&
            g[0] == 0x8d && g[1] == 0x81)
          rec_imm[(rva - vcode_rva) / STRIDE] = (uint32_t)rd(g + 2, 4);  // a later segment's record wins
        body += 8 + glen;
      }
      p += body;
    }
    pos = end;
  }
  free(b);
  return mine;
}

// Find and read the exe's file in `dir`. Returns -1: no `.armorcache` file at all, 0: none is this exe's.
static int read_exe_cache(const char *dir) {
  HMODULE m = GetModuleHandleA(NULL);
  IMAGE_NT_HEADERS64 *nt = (IMAGE_NT_HEADERS64 *)((char *)m + ((IMAGE_DOS_HEADER *)m)->e_lfanew);
  uint32_t vcode_rva = (uint32_t)(vc_start - (unsigned char *)m);
  char pat[MAX_PATH], path[MAX_PATH];
  snprintf(pat, sizeof pat, "%s\\*.armorcache", dir);
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA(pat, &fd);
  if (h == INVALID_HANDLE_VALUE) return -1;
  int found = 0;
  do {
    snprintf(path, sizeof path, "%s\\%s", dir, fd.cFileName);
    if (read_cache(path, (uint64_t)m, nt->OptionalHeader.SizeOfImage, vcode_rva)) found = 1;
  } while (!found && FindNextFileA(h, &fd));
  FindClose(h);
  return found;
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

// Counts of functions whose record holds the original imm, the patched one, or none.
static void tally(int *orig, int *patched, int *none) {
  *orig = *patched = *none = 0;
  for (uint32_t k = 0; k < N; k++) {
    if (!rec_imm[k]) ++*none;
    else if (rec_imm[k] == IMM(k)) ++*orig;
    else if (rec_imm[k] == PATCHED(k)) ++*patched;
  }
}

static double run_case(const char *name, const char *args) {
  PHASE(name);
  double t0 = t_now();
  DWORD rc = t_child(args, 60000);
  double ms = (t_now() - t0) * 1e3;
  CHECK(name, rc == 0, "child_exit=%#lx (%s) %.0f ms", (unsigned long)rc, t_rc_text(rc), ms);
  t_mix(rc);
  return ms;
}

int main(int argc, char **argv) {
  if (argc >= 3 && !strcmp(argv[1], "child")) return child(argv[2]);
  t_begin("rwx_armorcache", 200000);

  char dir[MAX_PATH];
  snprintf(dir, sizeof dir, "C:\\windows\\temp\\rwx_fc_%lu", (unsigned long)GetCurrentProcessId());
  cleanup_dir(dir);
  CreateDirectoryA(dir, NULL);
  SetEnvironmentVariableA("ARMOR_CACHE", "1");
  SetEnvironmentVariableA("ARMOR_CACHE_DIR", dir);
  SetEnvironmentVariableA("ARMOR_STATS", "1");

  int o, p, n;
  double cold = run_case("cold", "child run");
  int got = read_exe_cache(dir);
  if (got < 0) {
    SKIP("files", "no .armorcache written (not Armor): result checks only");
    run_case("warm", "child run");
    run_case("patched", "child patch");
    run_case("back", "child run");
    cleanup_dir(dir);
    return t_end();
  }
  tally(&o, &p, &n);
  CHECK("cold_records", got == 1 && o == N, "exe_file=%d verified_original=%d patched=%d none=%d", got, o, p, n);
  uint32_t first[N];
  memcpy(first, rec_imm, sizeof first);

  double warm = run_case("warm", "child run");
  got = read_exe_cache(dir);
  CHECK("warm_records_kept", got == 1 && !memcmp(first, rec_imm, sizeof first), "exe_file=%d", got);
  INFO("timing", "cold=%.0f ms warm=%.0f ms (whole child process, %d functions)", cold, warm, N);

  run_case("patched", "child patch");
  got = read_exe_cache(dir);
  tally(&o, &p, &n);
  int want_p = (N + 2) / 3;
  CHECK("patched_records_replaced", got == 1 && p == want_p && o == N - want_p,
        "verified_original=%d patched=%d (want %d) none=%d", o, p, want_p, n);

  run_case("back", "child run");
  got = read_exe_cache(dir);
  tally(&o, &p, &n);
  CHECK("back_records_replaced", got == 1 && o == N && p == 0, "verified_original=%d patched=%d none=%d", o, p, n);

  cleanup_dir(dir);
  return t_end();
}
