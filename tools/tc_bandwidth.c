/* tc-bandwidth — measure the memory bandwidth every roofline ceiling divides by.
 *
 * tc-inspect's ceilings are bandwidth / model_bytes. Until this tool existed the
 * bandwidth was Apple's spec figure for the M1 — LPDDR4X-4266 on a 128-bit bus,
 * 68.26 GB/s — and had never been measured on this machine.
 *
 * Three kernels over arrays far larger than every cache. STREAM's rule is each
 * array at least 4x the sum of the last-level caches; the M1 has 12 MiB P-L2,
 * 4 MiB E-L2 and 8 MiB SLC, so the 128 MiB default clears it five times over.
 *
 *   read    s += c[i]              8 B/elem   what decode does to its weights
 *   copy    b[i] = a[i]           16 B/elem   STREAM copy
 *   triad   a[i] = b[i] + q*c[i]  24 B/elem   STREAM triad
 *
 * Byte counts follow STREAM: a write counts once, although a cache that
 * allocates on write reads the line first. read is the headline number,
 * because decode reads weights and writes almost nothing.
 *
 * Controls:
 *   - every page is written and mlock()ed before timing, so neither first-touch
 *     faults nor the memory compressor (this is an 8 GB machine that swaps)
 *     land inside a timed pass. The fill is pseudo-random for the same reason;
 *   - threads persist across reps behind a spin barrier, so thread creation
 *     and wake-up stay outside the timed window, which runs from the first
 *     thread's start to the last thread's finish;
 *   - P vs E cores: macOS has no affinity API, so threads are steered by QoS
 *     class — user-interactive for P, background for E — and each thread
 *     records the CPU it started and ended on, so the label is checked rather
 *     than assumed. Two things measured here (2026-09-11) shape this. A thread
 *     blocked in pthread_join lends its QoS to the thread it waits on, which
 *     lifted a background worker onto a P core (3.2 G dependent adds/s instead
 *     of 0.7), so the main thread polls rather than joins. And background QoS
 *     is also clocked down, so an E row is a floor for background work, not
 *     the E cluster's peak;
 *   - every result is checked afterwards. A benchmark that does not check its
 *     output may be timing a loop the compiler deleted.
 *
 * Reported: best and median of N timed reps after one warm-up, in GB/s =
 * 1e9 B/s, the unit the spec uses. The best is the ceiling; the median is what
 * a single run can expect.
 *
 *   tc-bandwidth                sweep P, E and all cores
 *   tc-bandwidth --mib=256      per-array size in MiB (default 128)
 *   tc-bandwidth --reps=20      timed repetitions per point (default 10)
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TC_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define TC_SANITIZED 1
#endif
#endif

#define DIM   "\033[2m"
#define BOLD  "\033[1m"
#define RST   "\033[0m"

static bool g_color = true;
static const char *dim(void)  { return g_color ? DIM  : ""; }
static const char *bold(void) { return g_color ? BOLD : ""; }
static const char *rst(void)  { return g_color ? RST  : ""; }

#define SPEC_M1_GBS  68.26   /* 4266 MT/s x 16 B; the figure this replaces */
#define MAX_THREADS  64
#define LINE_ELEMS   16      /* 128-byte M1 cache line, in doubles */
#define Q            3.0     /* integer-valued data keeps every triad exact */
#define CPU_UNKNOWN  SIZE_MAX

typedef enum { K_READ, K_COPY, K_TRIAD, K_COUNT } kernel_t;
static const char *const k_name[K_COUNT]  = { "read", "copy", "triad" };
static const double      k_bytes[K_COUNT] = { 8.0, 16.0, 24.0 };

typedef enum { CORES_ANY, CORES_P, CORES_E } cores_t;
static const char *const cores_name[] = { "all", "P", "E" };

typedef struct { cores_t cores; int threads; } point_t;

/* Sense-reversing spin barrier. pthread_barrier_t is optional in POSIX and
 * macOS does not ship it. */
typedef struct {
    atomic_int count;
    atomic_int sense;
    int        n;
} barrier_t;

static void barrier_wait(barrier_t *b, int *local)
{
    *local = !*local;
    if (atomic_fetch_add(&b->count, 1) == b->n - 1) {
        atomic_store(&b->count, 0);
        atomic_store(&b->sense, *local);
    } else {
        while (atomic_load(&b->sense) != *local) {}
    }
}

typedef struct {
    kernel_t      k;
    double       *a, *b;
    const double *c;
    size_t        lo, hi;
    unsigned long nrep;          /* warm-up + timed */
    barrier_t    *bar;
    atomic_int   *finished;
    double       *t0, *t1;       /* [nrep] */
    size_t        n_e;           /* cpu ids below this are E cores; 0 = unknown */
    cores_t       want;
    uint64_t      sum;           /* read: this slice's sum */
    bool          sum_stable;    /* ...and it was the same on every rep */
    unsigned      stray;         /* timed reps that started or ended off-class */
} job_t;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t cpu_now(void)
{
#if defined(__APPLE__)
    size_t cpu;
    if (pthread_cpu_number_np(&cpu) == 0) return cpu;
#endif
    return CPU_UNKNOWN;
}

/* Apple Silicon numbers the E cluster first; on this M1 ioreg lists cpu0-3 as
 * cluster-type E and cpu4-7 as P. */
static bool off_class(size_t cpu, size_t n_e, cores_t want)
{
    if (cpu == CPU_UNKNOWN || n_e == 0 || want == CORES_ANY) return false;
    return (want == CORES_P) == (cpu < n_e);
}

/* Sum the bit patterns as integers. Integer addition is associative, so the
 * compiler may vectorize and reorder it freely; a float sum it may not, and a
 * single chain of dependent FADDs would time the adder rather than memory. */
static uint64_t read_sum(const double *c, size_t lo, size_t hi)
{
    uint64_t s = 0;
    for (size_t i = lo; i < hi; i++) {
        uint64_t v;
        memcpy(&v, &c[i], sizeof v);
        s += v;
    }
    return s;
}

static void copy(double *restrict b, const double *restrict a, size_t lo, size_t hi)
{
    for (size_t i = lo; i < hi; i++) b[i] = a[i];
}

static void triad(double *restrict a, const double *restrict b,
                  const double *restrict c, size_t lo, size_t hi)
{
    for (size_t i = lo; i < hi; i++) a[i] = b[i] + Q * c[i];
}

static void *worker(void *arg)
{
    job_t *j = arg;
    int sense = 0;
    j->sum_stable = true;
    for (unsigned long r = 0; r < j->nrep; r++) {
        barrier_wait(j->bar, &sense);
        size_t cpu0 = cpu_now();
        j->t0[r] = now();
        switch (j->k) {
        case K_READ: {
            uint64_t s = read_sum(j->c, j->lo, j->hi);
            if (r > 0 && s != j->sum) j->sum_stable = false;
            j->sum = s;
            break;
        }
        case K_COPY:  copy(j->b, j->a, j->lo, j->hi); break;
        case K_TRIAD: triad(j->a, j->b, j->c, j->lo, j->hi); break;
        case K_COUNT: break;
        }
        j->t1[r] = now();
        size_t cpu1 = cpu_now();
        if (r > 0 && (off_class(cpu0, j->n_e, j->want) || off_class(cpu1, j->n_e, j->want)))
            j->stray++;
    }
    atomic_fetch_add(j->finished, 1);
    return NULL;
}

/* Rep 0 is the warm-up; gbs[] receives the `reps` timed ones. Exits on thread
 * creation failure: a spin barrier cannot be released for a short crew. */
static void run_point(kernel_t k, double *a, double *b, const double *c, size_t n,
                      point_t pt, unsigned long reps, size_t n_e,
                      double *gbs, uint64_t *sum, bool *sum_stable, unsigned *stray)
{
    size_t nt = (size_t)pt.threads;
    unsigned long nrep = reps + 1;
    job_t jobs[MAX_THREADS];
    pthread_t tid[MAX_THREADS];

    double *times = malloc(2 * nt * nrep * sizeof *times);
    if (!times) { fprintf(stderr, "tc: out of memory\n"); exit(1); }

    barrier_t bar;
    atomic_init(&bar.count, 0);
    atomic_init(&bar.sense, 0);
    bar.n = pt.threads;
    atomic_int finished;
    atomic_init(&finished, 0);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
#if defined(__APPLE__)
    pthread_attr_set_qos_class_np(&attr, pt.cores == CORES_E ? QOS_CLASS_BACKGROUND
                                                             : QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    /* Contiguous slices whose boundaries fall on cache lines, so no two
     * threads ever write the same line. */
    for (size_t t = 0; t < nt; t++) {
        size_t lo = (n * t / nt) / LINE_ELEMS * LINE_ELEMS;
        size_t hi = (t + 1 == nt) ? n : (n * (t + 1) / nt) / LINE_ELEMS * LINE_ELEMS;
        jobs[t] = (job_t){ .k = k, .a = a, .b = b, .c = c, .lo = lo, .hi = hi,
                           .nrep = nrep, .bar = &bar, .finished = &finished,
                           .t0 = times + 2 * t * nrep, .t1 = times + (2 * t + 1) * nrep,
                           .n_e = n_e, .want = pt.cores };
    }
    for (size_t t = 0; t < nt; t++) {
        if (pthread_create(&tid[t], &attr, worker, &jobs[t]) != 0) {
            fprintf(stderr, "tc: cannot create thread %zu of %zu\n", t + 1, nt);
            exit(1);
        }
    }
    pthread_attr_destroy(&attr);

    /* Poll rather than join until the work is done: a joining thread lends its
     * QoS to the one it waits on, and would lift an E worker onto a P core. */
    const struct timespec ms = { 0, 1000000 };
    while (atomic_load(&finished) < pt.threads) nanosleep(&ms, NULL);
    for (size_t t = 0; t < nt; t++) pthread_join(tid[t], NULL);

    for (unsigned long r = 1; r < nrep; r++) {
        double t0 = jobs[0].t0[r], t1 = jobs[0].t1[r];
        for (size_t t = 1; t < nt; t++) {
            if (jobs[t].t0[r] < t0) t0 = jobs[t].t0[r];
            if (jobs[t].t1[r] > t1) t1 = jobs[t].t1[r];
        }
        gbs[r - 1] = k_bytes[k] * (double)n / (t1 - t0) / 1e9;
    }

    *sum = 0;
    *sum_stable = true;
    for (size_t t = 0; t < nt; t++) {
        *sum += jobs[t].sum;
        *sum_stable = *sum_stable && jobs[t].sum_stable;
        *stray += jobs[t].stray;
    }
    free(times);
}

static int cmp_double(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

/* Postconditions. copy must leave b == a; triad must leave a == b + q*c,
 * exactly, because every value is an integer well below 2^53. */
static bool check(kernel_t k, const double *a, const double *b, const double *c, size_t n)
{
    switch (k) {
    case K_COPY:
        for (size_t i = 0; i < n; i++) if (b[i] != a[i]) return false;
        return true;
    case K_TRIAD:
        for (size_t i = 0; i < n; i++) if (a[i] != b[i] + Q * c[i]) return false;
        return true;
    case K_READ:
    case K_COUNT:
        break;
    }
    return true;
}

static uint64_t xorshift64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

static void cpu_name(char *out, size_t cap)
{
    snprintf(out, cap, "unknown CPU");
#if defined(__APPLE__)
    size_t len = cap;
    if (sysctlbyname("machdep.cpu.brand_string", out, &len, NULL, 0) != 0)
        snprintf(out, cap, "unknown CPU");
#else
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "model name", 10) != 0) continue;
        const char *p = strchr(line, ':');
        if (!p) break;
        for (p++; *p == ' '; p++) {}
        snprintf(out, cap, "%.*s", (int)strcspn(p, "\n"), p);
        break;
    }
    fclose(f);
#endif
}

/* Performance-level core counts: [0] = P, [1] = E. Zero when the machine does
 * not report a split (Linux, Intel Macs), and then the sweep uses "all" only. */
static void core_split(int split[2])
{
    split[0] = split[1] = 0;
#if defined(__APPLE__)
    int32_t v = 0;
    size_t len = sizeof v;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &len, NULL, 0) == 0) split[0] = v;
    len = sizeof v;
    if (sysctlbyname("hw.perflevel1.physicalcpu", &v, &len, NULL, 0) == 0) split[1] = v;
#endif
}

static void usage(void)
{
    fprintf(stderr, "usage: tc-bandwidth [--mib=N] [--reps=N] [--no-color]\n");
}

int main(int argc, char **argv)
{
    unsigned long mib = 128, reps = 10;
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (strncmp(s, "--mib=", 6) == 0)        mib  = strtoul(s + 6, NULL, 10);
        else if (strncmp(s, "--reps=", 7) == 0)  reps = strtoul(s + 7, NULL, 10);
        else if (strcmp(s, "--no-color") == 0)   g_color = false;
        else                                     { usage(); return 2; }
    }
    if (mib == 0 || mib > 16384 || reps == 0 || reps > 1000) { usage(); return 2; }

    long online = sysconf(_SC_NPROCESSORS_ONLN);
    int ncpu = online > 0 ? (int)(online < MAX_THREADS ? online : MAX_THREADS) : 1;
    int split[2];
    core_split(split);
    if (split[0] + split[1] != ncpu) split[0] = split[1] = 0;
    size_t n_e = (size_t)split[1];

    size_t bytes = (size_t)mib << 20;
    size_t n = bytes / sizeof(double);
    double *a = aligned_alloc(16384, bytes);
    double *b = aligned_alloc(16384, bytes);
    double *c = aligned_alloc(16384, bytes);
    if (!a || !b || !c) { fprintf(stderr, "tc: cannot allocate 3 x %lu MiB\n", mib); return 1; }

    /* Integers below 2^32: incompressible enough, and exact under triad. */
    uint64_t sa = 0x9E3779B97F4A7C15u, sc = 0xD1B54A32D192ED03u, want_sum = 0;
    for (size_t i = 0; i < n; i++) {
        a[i] = (double)(xorshift64(&sa) >> 32);
        b[i] = 0.0;
        c[i] = (double)(xorshift64(&sc) >> 32);
        uint64_t v;
        memcpy(&v, &c[i], sizeof v);
        want_sum += v;
    }
    int lock_err = 0;
    if (mlock(a, bytes) != 0 || mlock(b, bytes) != 0 || mlock(c, bytes) != 0) lock_err = errno;

    char cpu[128];
    cpu_name(cpu, sizeof cpu);
    printf("%stc-bandwidth%s  %s", bold(), rst(), cpu);
    if (split[0]) printf(" · %d P + %d E cores", split[0], split[1]);
    else          printf(" · %d cores", ncpu);
    printf(" · 3 arrays x %lu MiB · %lu reps · ", mib, reps);
    if (lock_err) printf("pages NOT locked (mlock: %s)\n", strerror(lock_err));
    else          printf("pages locked\n");
#ifdef TC_SANITIZED
    printf("  %s!! sanitizer build — these numbers are not measurements%s\n", bold(), rst());
#endif
    printf("  %sGB/s = 1e9 B/s · bytes per element: read 8, copy 16, triad 24 · "
           "best / median%s\n", dim(), rst());
    if (split[0])
        printf("  %sE rows run at background QoS, which macOS also clocks down: "
               "a floor, not the E cluster's peak%s\n", dim(), rst());

    point_t pts[16];
    int npts = 0;
    if (split[0]) {
        int np = split[0], ne = split[1];
        pts[npts++] = (point_t){ CORES_P, 1 };
        if (np > 2) pts[npts++] = (point_t){ CORES_P, 2 };
        if (np > 1) pts[npts++] = (point_t){ CORES_P, np };
        pts[npts++] = (point_t){ CORES_E, 1 };
        if (ne > 1) pts[npts++] = (point_t){ CORES_E, ne };
        pts[npts++] = (point_t){ CORES_ANY, ncpu };
    } else {
        for (int t = 1; t < ncpu && npts < 15; t *= 2) pts[npts++] = (point_t){ CORES_ANY, t };
        pts[npts++] = (point_t){ CORES_ANY, ncpu };
    }

    printf("\n  %s%-5s %7s   %-15s %-15s %-15s %s%s\n", dim(), "cores", "threads",
           k_name[K_READ], k_name[K_COPY], k_name[K_TRIAD],
           split[0] ? "off-class" : "", rst());

    double *gbs = malloc(reps * sizeof *gbs);
    if (!gbs) { fprintf(stderr, "tc: out of memory\n"); return 1; }
    double best_read = 0.0;
    int best_pt = 0;
    bool all_ok = true;

    for (int p = 0; p < npts; p++) {
        printf("  %-5s %7d  ", cores_name[pts[p].cores], pts[p].threads);
        fflush(stdout);
        unsigned stray = 0;
        for (int k = 0; k < K_COUNT; k++) {
            uint64_t sum = 0;
            bool stable = true;
            run_point((kernel_t)k, a, b, c, n, pts[p], reps, n_e, gbs, &sum, &stable, &stray);
            bool ok = (k == K_READ) ? (stable && sum == want_sum)
                                    : check((kernel_t)k, a, b, c, n);
            if (!ok) { printf(" %-15s", "FAILED"); all_ok = false; continue; }

            qsort(gbs, reps, sizeof *gbs, cmp_double);
            double best = gbs[reps - 1], med = gbs[reps / 2];
            printf(" %6.1f / %-6.1f", best, med);
            if (k == K_READ && best > best_read) { best_read = best; best_pt = p; }
        }
        if (split[0] && pts[p].cores != CORES_ANY)
            printf(" %u/%lu", stray, 3 * reps * (unsigned long)pts[p].threads);
        printf("\n");
    }

    if (best_read > 0.0)
        printf("\n  %sceiling input: read %.1f GB/s%s  %s(best point: %s x%d) — "
               "%.0f%% of the %.2f GB/s M1 spec%s\n",
               bold(), best_read, rst(), dim(), cores_name[pts[best_pt].cores],
               pts[best_pt].threads, 100.0 * best_read / SPEC_M1_GBS, SPEC_M1_GBS, rst());
    if (split[0])
        printf("  %soff-class: timed thread-reps that started or ended on the other "
               "core type%s\n", dim(), rst());
    printf("  %s%s%s\n", all_ok ? dim() : bold(),
           all_ok ? "every pass verified: read checksums, copy and triad postconditions"
                  : "VERIFICATION FAILED — do not use these numbers", rst());

    free(gbs);
    free(a); free(b); free(c);
    return all_ok ? 0 : 1;
}
