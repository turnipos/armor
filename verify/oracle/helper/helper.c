// Armor oracle helper: an x86-64 process that runs oracle cases natively
// (under Rosetta on Apple Silicon). Protocol: little-endian binary records on
// stdin/stdout, one response per request, in order. See src/wire.rs.
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#ifdef __linux__
#define _GNU_SOURCE /* REG_RIP, MAP_FIXED_NOREPLACE */
#endif
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/ucontext.h>
#include <unistd.h>

#define MAGIC_CASE 0x31434c46u   /* "FLC1" */
#define MAGIC_LITMUS 0x314c4c46u /* "FLL1" */
#define MAX_LEN (1u << 24)

struct case_req {
    uint32_t magic, code_len, mem_len, timeout_ms;
    uint64_t code_base, mem_base;
    uint64_t gpr[16];
    uint64_t rflags;
    uint8_t xmm[256];
    uint32_t mxcsr, pad;
};

struct case_resp {
    uint32_t status; /* 0 ok, 1 fault, 2 setup error */
    int32_t signo, si_code;
    uint32_t mem_len;
    uint64_t fault_addr, fault_rip;
    uint64_t gpr[16];
    uint64_t rflags;
    uint8_t xmm[256];
    uint32_t mxcsr, pad;
};

_Static_assert(sizeof(struct case_req) == 432, "req layout");
_Static_assert(sizeof(struct case_resp) == 432, "resp layout");

/* enter.S names its symbols with Mach-O's leading underscore on every OS. */
#define SYM(n) __asm__("_" #n)
extern uint64_t g_in_gpr[16] SYM(g_in_gpr), g_in_rflags SYM(g_in_rflags);
extern uint64_t g_out_gpr[16] SYM(g_out_gpr), g_out_rflags SYM(g_out_rflags);
extern uint64_t g_code_entry SYM(g_code_entry);
extern uint8_t g_in_xmm[256] SYM(g_in_xmm), g_out_xmm[256] SYM(g_out_xmm);
extern uint32_t g_in_mxcsr[2] SYM(g_in_mxcsr), g_out_mxcsr[2] SYM(g_out_mxcsr);
extern uint64_t armor_enter(void) SYM(armor_enter);
extern char armor_exit[] SYM(armor_exit), armor_fault_return[] SYM(armor_fault_return);

#ifdef __APPLE__
#define UC_RIP(uc) ((uc)->uc_mcontext->__ss.__rip)
#define MAP_EXACT 0
#else
#define UC_RIP(uc) ((uc)->uc_mcontext.gregs[REG_RIP])
#define MAP_EXACT MAP_FIXED_NOREPLACE
#endif

static volatile sig_atomic_t in_guest;
static volatile int f_signo, f_code;
static volatile uint64_t f_addr, f_rip;
/* Guest state at the faulting instruction (not for timeouts). */
static int f_has_state;
static uint64_t f_gpr[16], f_rflags;
static uint8_t f_xmm[256];
static uint32_t f_mxcsr;

static void save_state(int sig, ucontext_t *uc) {
    f_has_state = sig != SIGVTALRM;
    if (!f_has_state) return;
#ifdef __APPLE__
    const _STRUCT_X86_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
    const _STRUCT_X86_FLOAT_STATE64 *fs = &uc->uc_mcontext->__fs;
    const uint64_t g[16] = {ss->__rax, ss->__rcx, ss->__rdx, ss->__rbx, ss->__rsp, ss->__rbp,
                            ss->__rsi, ss->__rdi, ss->__r8,  ss->__r9,  ss->__r10, ss->__r11,
                            ss->__r12, ss->__r13, ss->__r14, ss->__r15};
    f_rflags = ss->__rflags;
    f_mxcsr = fs->__fpu_mxcsr;
    memcpy(f_xmm, &fs->__fpu_xmm0, 256); /* xmm0..15 are consecutive */
#else
    const greg_t *r = uc->uc_mcontext.gregs;
    const uint64_t g[16] = {r[REG_RAX], r[REG_RCX], r[REG_RDX], r[REG_RBX], r[REG_RSP], r[REG_RBP],
                            r[REG_RSI], r[REG_RDI], r[REG_R8],  r[REG_R9],  r[REG_R10], r[REG_R11],
                            r[REG_R12], r[REG_R13], r[REG_R14], r[REG_R15]};
    f_rflags = (uint64_t)r[REG_EFL];
    f_mxcsr = uc->uc_mcontext.fpregs->mxcsr;
    memcpy(f_xmm, uc->uc_mcontext.fpregs->_xmm, 256);
#endif
    memcpy(f_gpr, g, sizeof g);
}

static void on_signal(int sig, siginfo_t *si, void *ctx) {
    ucontext_t *uc = ctx;
    if (!in_guest) {
        if (sig == SIGVTALRM) return; /* timer raced the guest exit */
        signal(sig, SIG_DFL);       /* a real helper bug: die loudly */
        return;
    }
    in_guest = 0;
    /* The timeout counts CPU time (load on a shared Mac must not fire it);
     * the wire still calls it SIGALRM. */
    f_signo = sig == SIGVTALRM ? SIGALRM : sig;
    f_code = si ? si->si_code : 0;
    f_addr = si ? (uint64_t)si->si_addr : 0;
    f_rip = UC_RIP(uc);
    save_state(sig, uc);
    /* Resume in armor_fault_return, which restores the host frame. Returning
     * from the handler (instead of siglongjmp) lets the kernel leave the
     * alternate signal stack cleanly. */
    UC_RIP(uc) = (uint64_t)armor_fault_return;
}

struct region { uint64_t base; size_t len; uint8_t *p; };
static struct region code_r, mem_r;

static int ensure(struct region *r, uint64_t base, size_t len, int prot) {
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    size_t want = (len + pg - 1) & ~(pg - 1);
    if (want == 0) want = pg;
    if (r->p && r->base == base && r->len >= want) return 0;
    if (r->p) munmap(r->p, r->len);
    r->p = NULL;
    if (base & (pg - 1)) return -1;
    void *p = mmap((void *)base, want, prot, MAP_PRIVATE | MAP_ANON | MAP_EXACT, -1, 0);
    if (p == MAP_FAILED) return -1;
    if ((uint64_t)p != base) { munmap(p, want); return -1; }
    r->base = base; r->len = want; r->p = p;
    return 0;
}

static int read_full(void *buf, size_t n) {
    uint8_t *b = buf;
    while (n) {
        ssize_t k = read(0, b, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        b += k; n -= (size_t)k;
    }
    return 0;
}

static int write_full(const void *buf, size_t n) {
    const uint8_t *b = buf;
    while (n) {
        ssize_t k = write(1, b, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        b += k; n -= (size_t)k;
    }
    return 0;
}

static uint8_t *scratch;
static size_t scratch_len;
static uint8_t *grow(size_t n) {
    if (n > scratch_len) {
        free(scratch);
        scratch = malloc(n);
        scratch_len = n;
        if (!scratch) { perror("malloc"); exit(3); }
    }
    return scratch;
}

static void run_case(const struct case_req *q) {
    struct case_resp r;
    memset(&r, 0, sizeof r);
    size_t code_len = q->code_len, mem_len = q->mem_len;
    uint8_t *in = grow(code_len + mem_len);
    if (read_full(in, code_len + mem_len)) exit(0);

    if (ensure(&code_r, q->code_base, code_len + 16, PROT_READ | PROT_WRITE | PROT_EXEC) ||
        (mem_len && ensure(&mem_r, q->mem_base, mem_len, PROT_READ | PROT_WRITE))) {
        r.status = 2;
        write_full(&r, sizeof r);
        return;
    }
    /* code, then `jmp qword [rip+0]; .quad armor_exit` */
    memcpy(code_r.p, in, code_len);
    uint8_t stub[14] = {0xff, 0x25, 0, 0, 0, 0};
    uint64_t exit_addr = (uint64_t)armor_exit;
    memcpy(stub + 6, &exit_addr, 8);
    memcpy(code_r.p + code_len, stub, sizeof stub);
    if (mem_len) memcpy(mem_r.p, in + code_len, mem_len);

    memcpy(g_in_gpr, q->gpr, sizeof q->gpr);
    g_in_rflags = q->rflags;
    memcpy(g_in_xmm, q->xmm, 256);
    g_in_mxcsr[0] = q->mxcsr;
    g_code_entry = q->code_base;

    struct itimerval it = {{0, 0}, {q->timeout_ms / 1000, (q->timeout_ms % 1000) * 1000}};
    struct itimerval off = {{0, 0}, {0, 0}};
    setitimer(ITIMER_VIRTUAL, &it, NULL);
    in_guest = 1;
    uint64_t faulted = armor_enter();
    in_guest = 0;
    setitimer(ITIMER_VIRTUAL, &off, NULL);

    if (faulted) {
        r.status = 1;
        r.signo = f_signo;
        r.si_code = f_code;
#ifdef __linux__
        /* The wire uses macOS numbers (SIGBUS 10; FPE_FLTDIV 1 … FPE_INTDIV 7). */
        if (f_signo == SIGBUS) r.signo = 10;
        if (f_signo == SIGFPE) {
            static const int fpe[] = {0, 7, 8, 1, 2, 3, 4, 5, 6}; /* Linux FPE_* → macOS */
            r.si_code = f_code > 0 && f_code < 9 ? fpe[f_code] : f_code;
        }
#endif
        r.fault_addr = f_addr;
        r.fault_rip = f_rip;
        if (f_has_state) {
            memcpy(r.gpr, f_gpr, sizeof r.gpr);
            r.rflags = f_rflags;
            memcpy(r.xmm, f_xmm, 256);
            r.mxcsr = f_mxcsr;
            r.mem_len = (uint32_t)mem_len;
            r.pad = 1; /* has_state */
        }
        write_full(&r, sizeof r);
        if (f_has_state && mem_len) write_full(mem_r.p, mem_len);
        return;
    }
    memcpy(r.gpr, g_out_gpr, sizeof r.gpr);
    r.rflags = g_out_rflags;
    memcpy(r.xmm, g_out_xmm, 256);
    r.mxcsr = g_out_mxcsr[0];
    r.mem_len = (uint32_t)mem_len;
    write_full(&r, sizeof r);
    if (mem_len) write_full(mem_r.p, mem_len);
}

/* ---- litmus: N threads run their own code blob per iteration ---- */
struct litmus_req {
    uint32_t magic, nthreads, iterations, nlocs;
    uint32_t nregs[4], code_len[4];
};
_Static_assert(sizeof(struct litmus_req) == 48, "litmus layout");

static _Atomic uint32_t bar_count, bar_gen;
static void barrier(uint32_t n) {
    uint32_t g = atomic_load(&bar_gen);
    if (atomic_fetch_add(&bar_count, 1) == n - 1) {
        atomic_store(&bar_count, 0);
        atomic_fetch_add(&bar_gen, 1);
    } else {
        while (atomic_load(&bar_gen) == g) __builtin_ia32_pause();
    }
}

struct worker {
    uint32_t tid, nthreads, iterations, nregs, stride;
    void (*fn)(uint64_t *locs, uint64_t *out);
    uint64_t *locs, *out;
    size_t locs_len;
};

static void *worker_main(void *arg) {
    struct worker *w = arg;
    for (uint32_t i = 0; i < w->iterations; i++) {
        barrier(w->nthreads);
        w->fn(w->locs, w->out + (size_t)i * w->stride);
        barrier(w->nthreads);
        if (w->tid == 0) memset(w->locs, 0, w->locs_len);
    }
    return NULL;
}

static void run_litmus(const struct litmus_req *q) {
    uint32_t n = q->nthreads;
    if (n == 0 || n > 4) exit(4);
    struct worker w[4];
    size_t locs_len = (size_t)q->nlocs * 64;
    uint64_t *locs = aligned_alloc(64, (locs_len + 63) & ~(size_t)63);
    memset(locs, 0, locs_len);
    uint32_t stride = 0;
    for (uint32_t t = 0; t < n; t++) stride += q->nregs[t];
    uint64_t *out = calloc((size_t)q->iterations * stride + 1, 8);
    uint32_t off = 0;
    for (uint32_t t = 0; t < n; t++) {
        uint8_t *code = mmap(NULL, q->code_len[t] + 1, PROT_READ | PROT_WRITE | PROT_EXEC,
                             MAP_PRIVATE | MAP_ANON, -1, 0);
        if (code == MAP_FAILED || read_full(code, q->code_len[t])) exit(4);
        w[t] = (struct worker){t, n, q->iterations, q->nregs[t], stride, (void *)code,
                               locs, out + off, locs_len};
        off += q->nregs[t];
    }
    pthread_t th[4];
    for (uint32_t t = 1; t < n; t++) pthread_create(&th[t], NULL, worker_main, &w[t]);
    worker_main(&w[0]);
    for (uint32_t t = 1; t < n; t++) pthread_join(th[t], NULL);
    uint32_t magic = MAGIC_LITMUS;
    write_full(&magic, 4);
    write_full(out, (size_t)q->iterations * stride * 8);
    for (uint32_t t = 0; t < n; t++) munmap((void *)w[t].fn, q->code_len[t] + 1);
    free(out);
    free(locs);
}

int main(void) {
    static uint8_t altstack[1 << 16];
    stack_t ss = {.ss_sp = altstack, .ss_size = sizeof altstack, .ss_flags = 0};
    sigaltstack(&ss, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_signal;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGVTALRM};
    for (size_t i = 0; i < sizeof sigs / sizeof *sigs; i++) sigaction(sigs[i], &sa, NULL);

    for (;;) {
        uint32_t magic;
        if (read_full(&magic, 4)) return 0;
        if (magic == MAGIC_CASE) {
            struct case_req q;
            q.magic = magic;
            if (read_full((uint8_t *)&q + 4, sizeof q - 4)) return 0;
            if (q.code_len > MAX_LEN || q.mem_len > MAX_LEN) return 5;
            run_case(&q);
        } else if (magic == MAGIC_LITMUS) {
            struct litmus_req q;
            q.magic = magic;
            if (read_full((uint8_t *)&q + 4, sizeof q - 4)) return 0;
            run_litmus(&q);
        } else {
            fprintf(stderr, "armor-oracle-helper: bad magic %#x\n", magic);
            return 5;
        }
    }
}
