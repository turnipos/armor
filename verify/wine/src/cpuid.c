// cpuid: one consistent guest CPU model (spec §5.8, R1·12). CPUID vs IsProcessorFeaturePresent vs XGETBV vs
// GetEnabledXStateFeatures; advertised instructions execute and unadvertised AVX raises #UD; RDTSC rate.
// The feature checksum (INFO) differs by design between engines; the PASS/FAIL lines are consistency checks.
#include "common.h"
#include <cpuid.h>

static void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) { __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]); }

static volatile LONG ud_hits;
static LONG CALLBACK veh(EXCEPTION_POINTERS *e) {
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION) return EXCEPTION_CONTINUE_SEARCH;
  ud_hits++;
  e->ContextRecord->Rip += 4;  // vaddps %ymm0,%ymm0,%ymm0 = c5 fc 58 c0
  return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
  t_begin("cpuid", 60000);
  unsigned l0[4], l1[4], l7[4] = {0}, e1[4], e7[4] = {0};
  cpuid(0, 0, l0);
  cpuid(1, 0, l1);
  if (l0[0] >= 7) cpuid(7, 0, l7);
  cpuid(0x80000000, 0, e1);
  unsigned maxe = e1[0];
  cpuid(0x80000001, 0, e1);
  if (maxe >= 0x80000007) cpuid(0x80000007, 0, e7);
  char vendor[13];
  memcpy(vendor, &l0[1], 4); memcpy(vendor + 4, &l0[3], 4); memcpy(vendor + 8, &l0[2], 4); vendor[12] = 0;
  INFO("model", "vendor=%s max=%#x ext_max=%#x l1.ecx=%08x l1.edx=%08x l7.ebx=%08x l7.ecx=%08x", vendor, l0[0], maxe, l1[2], l1[3], l7[1], l7[2]);
  t_mix(l1[2]); t_mix(l1[3]); t_mix(l7[1]);

  struct { const char *n; DWORD pf; int bit; } m[] = {
      {"sse2", PF_XMMI64_INSTRUCTIONS_AVAILABLE, (l1[3] >> 26) & 1}, {"sse3", PF_SSE3_INSTRUCTIONS_AVAILABLE, l1[2] & 1},
      {"ssse3", 36, (l1[2] >> 9) & 1},  {"sse41", 37, (l1[2] >> 19) & 1}, {"sse42", 38, (l1[2] >> 20) & 1},
      {"avx", 39, (l1[2] >> 28) & 1},   {"avx2", 40, (l7[1] >> 5) & 1},  {"avx512f", 41, (l7[1] >> 16) & 1},
      {"cx16", PF_COMPARE_EXCHANGE128, (l1[2] >> 13) & 1}, {"rdrand", PF_RDRAND_INSTRUCTION_AVAILABLE, (l1[2] >> 30) & 1},
      {"xsave", PF_XSAVE_ENABLED, (l1[2] >> 26) & 1}, {"fsgsbase", PF_RDWRFSGSBASE_AVAILABLE, l7[1] & 1},
  };
  int mism = 0;
  char list[256] = "";
  for (size_t i = 0; i < sizeof m / sizeof *m; i++) {
    int pf = IsProcessorFeaturePresent(m[i].pf) ? 1 : 0;
    if (pf != m[i].bit) { mism++; sprintf(list + strlen(list), " %s(cpuid=%d,pf=%d)", m[i].n, m[i].bit, pf); }
  }
  CHECK("pf_vs_cpuid", mism == 0, "mismatches=%d%s", mism, list);

  int osxsave = (l1[2] >> 27) & 1, avx = (l1[2] >> 28) & 1;
  unsigned long long xcr0 = 0;
  if (osxsave) { unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); xcr0 = (unsigned long long)hi << 32 | lo; }
  DWORD64 xs = GetEnabledXStateFeatures();
  INFO("xstate", "osxsave=%d xcr0=%#llx GetEnabledXStateFeatures=%#llx", osxsave, xcr0, (unsigned long long)xs);
  CHECK("avx_vs_xcr0", !avx || (osxsave && (xcr0 & 6) == 6), "avx=%d osxsave=%d xcr0=%#llx", avx, osxsave, xcr0);
  CHECK("xcr0_vs_xstate", !osxsave || (xcr0 & 7) == (xs & 7), "xcr0=%#llx xstate=%#llx", xcr0, (unsigned long long)xs);

  AddVectoredExceptionHandler(1, veh);
  __asm__ volatile(".byte 0xc5,0xfc,0x58,0xc0" ::: "xmm0");  // vaddps %ymm0,%ymm0,%ymm0
  int usable = avx && osxsave && (xcr0 & 6) == 6;
  CHECK("avx_exec_matches", usable ? ud_hits == 0 : ud_hits == 1, "advertised_usable=%d ud=%ld", usable, (long)ud_hits);

  int has_rdtscp = (e1[3] >> 27) & 1;
  unsigned aux = 0;
  if (has_rdtscp) { unsigned lo, hi; __asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux)); }
  uint64_t t0 = __builtin_ia32_rdtsc();
  double q0 = t_now();
  Sleep(300);
  uint64_t t1 = __builtin_ia32_rdtsc();
  double q1 = t_now();
  double mhz = (double)(t1 - t0) / (q1 - q0) / 1e6;
  int mono = 1;
  uint64_t prev = __builtin_ia32_rdtsc();
  for (int i = 0; i < 100000; i++) { uint64_t n = __builtin_ia32_rdtsc(); if (n < prev) mono = 0; prev = n; }
  INFO("tsc", "rate=%.1f MHz invariant=%d rdtscp=%d tsc_aux=%u leaf15=%s", mhz, (e7[3] >> 8) & 1, has_rdtscp, aux,
       l0[0] >= 0x15 ? "yes" : "no");
  if (l0[0] >= 0x15) {
    unsigned r15[4], r16[4] = {0};
    cpuid(0x15, 0, r15);
    if (l0[0] >= 0x16) cpuid(0x16, 0, r16);
    double c15 = r15[0] ? (double)r15[2] * r15[1] / r15[0] / 1e6 : 0;
    INFO("tsc", "cpuid15: den=%u num=%u crystal=%u → %.1f MHz; cpuid16 base=%u MHz", r15[0], r15[1], r15[2], c15, r16[0]);
  }
  CHECK("tsc_monotonic", mono && mhz > 1, "rate=%.1f MHz monotonic=%d", mhz, mono);
  return t_end();
}
