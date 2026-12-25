/* tc-flops — the OTHER roof, measured.
 *
 * The roofline has two ceilings. `tc-bandwidth` measured the memory one on this
 * machine (62 GB/s read, against Apple's 68.26 spec figure). The compute one was
 * still arithmetic on a spec sheet: "4 P cores x 3.2 GHz x 4 FMA/cycle x 4 lanes
 * x 2 flops". This measures it, and then measures how far the engine's actual
 * kernel is from it, which is the number that decides whether optimizing is
 * worth anything.
 *
 *   tc-flops                 peak, then each kernel against it
 *   tc-flops --no-kernel     peak only
 *
 * Two numbers come out, and they are not the same kind of thing:
 *
 *   PEAK    independent FMA chains in registers, nothing touching memory. It is
 *           the ceiling: no real kernel exceeds it, and one that claims to has
 *           a measurement bug.
 *   KERNEL  tc_ref_gemm on a ViT-shaped matmul. Scalar, unoptimized, and the
 *           DEFINITION of the op — so this is the honest starting line for
 *           stage 02, not an embarrassment.
 *
 * The ridge point (peak / bandwidth) is where the two roofs cross: below that
 * arithmetic intensity a kernel is bandwidth-bound and SIMD buys nothing, above
 * it the reverse. Printing it is the whole point of the exercise — the repo is
 * named after that graph.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include "arena.h"
#include "gemm.h"
#include "mha.h"
#include "ops.h"
#include "pool.h"
#include "quant.h"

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

/* MEASURED by `make bandwidth` on this M1 on 2026-09-11: best read 61.2-62.4
 * GB/s over four runs. Pass --bw= when running on other hardware. */
#define TC_BW_M1_GBS 62.0

#define MAX_THREADS  64
#define UNROLL       8     /* iterations per inner step, to amortize the loop  */

/* Flops per inner iteration: NACC fused multiply-adds, each on VW lanes,
 * each counting as two operations. */
#if defined(__ARM_NEON)
#define VW 4
#define NACC 16            /* independent chains; enough to cover FMA latency  */
#define SIMD_NAME "NEON"
#define GEMM_NAME "NEON 4x4 tile"
#elif defined(__AVX2__) && defined(__FMA__)
#define VW 8
#define NACC 12            /* with x and y, 14 of the 16 ymm registers; two
                              ports at 4-5 cycles need 8-10 chains (DERIVED)   */
#define SIMD_NAME "AVX2"
#define GEMM_NAME "AVX2 3x4 tile"
#else
#define VW 1
#define NACC 16
#define GEMM_NAME "no SIMD kernel on this ISA: the reference again"
#endif
#define FLOPS_PER_ITER ((double)NACC * (double)VW * 2.0)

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

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* The kernel. NACC accumulators are independent, so the pipeline is limited by
 * FMA *throughput* rather than latency — which is what "peak" means. Nothing is
 * loaded or stored inside the loop: the moment a value comes from memory this
 * measures the other roof instead.
 *
 * `out` consumes the accumulators so nothing can be folded away, and the value
 * is checked by the caller: a compiler that eliminated the arithmetic would be
 * caught by the result, not merely hoped against. */
static double fma_chain(unsigned long iters)
{
#if defined(__ARM_NEON)
    float32x4_t acc[NACC], x = vdupq_n_f32(1.0000001f), y = vdupq_n_f32(1e-8f);
    for (int i = 0; i < NACC; i++) acc[i] = vdupq_n_f32((float)i * 1e-3f);
    for (unsigned long it = 0; it < iters; it++)
        for (int i = 0; i < NACC; i++) acc[i] = vfmaq_f32(acc[i], x, y);
    float32x4_t s = acc[0];
    for (int i = 1; i < NACC; i++) s = vaddq_f32(s, acc[i]);
    return (double)(vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) +
                    vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc[NACC], x = _mm256_set1_ps(1.0000001f), y = _mm256_set1_ps(1e-8f);
    for (int i = 0; i < NACC; i++) acc[i] = _mm256_set1_ps((float)i * 1e-3f);
    for (unsigned long it = 0; it < iters; it++)
        for (int i = 0; i < NACC; i++) acc[i] = _mm256_fmadd_ps(x, y, acc[i]);
    __m256 s = acc[0];
    for (int i = 1; i < NACC; i++) s = _mm256_add_ps(s, acc[i]);
    float lanes[8];
    _mm256_storeu_ps(lanes, s);
    double r = 0.0;
    for (int i = 0; i < 8; i++) r += (double)lanes[i];
    return r;
#else
    float acc[NACC], x = 1.0000001f, y = 1e-8f;
    for (int i = 0; i < NACC; i++) acc[i] = (float)i * 1e-3f;
    for (unsigned long it = 0; it < iters; it++)
        for (int i = 0; i < NACC; i++) acc[i] += x * y;
    double s = 0.0;
    for (int i = 0; i < NACC; i++) s += (double)acc[i];
    return s;
#endif
}

typedef struct {
    unsigned long iters;
    unsigned long nrep;
    barrier_t    *bar;
    atomic_int   *finished;
    double       *t0, *t1;
    double        sink;
} job_t;

static void *worker(void *arg)
{
    job_t *j = arg;
    int sense = 0;
    for (unsigned long r = 0; r < j->nrep; r++) {
        barrier_wait(j->bar, &sense);
        j->t0[r] = now();
        j->sink += fma_chain(j->iters);
        j->t1[r] = now();
    }
    atomic_fetch_add(j->finished, 1);
    return NULL;
}

static int cmp_double(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

static double cpu_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---- quantized weights: tc_linear_q -------------------------------------
 *
 * Two shapes, because the two model families sit on opposite sides of the
 * ridge (ARCHITECTURE.md §3):
 *
 *   GEMV, [1,4096] x [14336,4096]^T — one decode step of an 8B Llama's
 *   ffn_up (Q4_K: [28672,4096], gate and up together; Q6_K: [20480,4096], no
 *   layer's shape, only its size). Every weight is read once and used once: 2
 *   flops per weight, so ~1.9 flops per byte of Q8_0, ~3.6 of Q4_K and ~2.4
 *   of Q6_K, all left of the ridge. The number that matters is bytes of
 *   WEIGHT per second against the measured read bandwidth; GFLOP/s is printed
 *   for completeness. Each matrix is ~64 MiB, several times every cache, so
 *   each run streams it from DRAM.
 *
 *   GEMM, [257,1024] x [4096,1024]^T — the ViT's ffn_up, the shape tc_gemm is
 *   measured on. Compute-bound; the decode is 1/257 of the work, so it should
 *   land near the fp32 kernel's rate, and that ratio is printed.
 *
 * Wall time is the best run; CPU time over wall time across all the runs is
 * printed beside it, because on a loaded machine the two disagree and the
 * ratio is the parallelism actually obtained. */

static void fill_q8_0_blocks(unsigned char *W, size_t nblocks)
{
    for (size_t b = 0; b < nblocks; b++) {
        unsigned char *blk = W + b * 34;
        const uint16_t d16 = (uint16_t)(0x2000u + (b % 97u));       /* ~2^-7 */
        memcpy(blk, &d16, 2);
        for (size_t j = 0; j < 32; j++)
            blk[2 + j] = (unsigned char)((b * 31u + j * 7u) % 255u);
    }
}

/* Best wall time of the runs, and CPU over wall across ALL of them: process
 * CPU time is accounted coarsely for threads other than the caller (MEASURED:
 * a single 6 ms pooled run reported 9.2x on 8 threads), so the ratio is taken
 * over at least 5 runs and 0.25 s. */
/* Q4_K superblocks with the structure a real quantizer leaves: d and dmin
 * small and positive, every scale and min byte and nibble varied. Only the
 * work matters here; the values are checksum fodder. */
static void fill_q4_k_blocks(unsigned char *W, size_t nblocks)
{
    for (size_t b = 0; b < nblocks; b++) {
        unsigned char *blk = W + b * 144;
        const uint16_t d16 = (uint16_t)(0x1C00u + (b % 89u));     /* ~2^-8 */
        const uint16_t m16 = (uint16_t)(0x1800u + (b % 83u));
        memcpy(blk, &d16, 2);
        memcpy(blk + 2, &m16, 2);
        for (size_t j = 4; j < 144; j++)
            blk[j] = (unsigned char)((b * 131u + j * 29u) % 251u);
    }
}

/* Q6_K superblocks: d small and positive, every code and scale byte varied. */
static void fill_q6_k_blocks(unsigned char *W, size_t nblocks)
{
    for (size_t b = 0; b < nblocks; b++) {
        unsigned char *blk = W + b * 210;
        const uint16_t d16 = (uint16_t)(0x0800u + (b % 89u));     /* ~2^-13 */
        for (size_t j = 0; j < 208; j++)
            blk[j] = (unsigned char)((b * 131u + j * 29u) % 251u);
        memcpy(blk + 208, &d16, 2);
    }
}

typedef struct { double gflops, wall, ratio; int runs; } qrun_t;

static qrun_t time_linear_q(float *y, const float *x, const unsigned char *W,
                            ggml_type_t wt, int M, int N, int K,
                            float *scratch, tc_pool_t *pool)
{
    const double flops = 2.0 * (double)M * (double)N * (double)K;
    qrun_t best = { 0.0, 1e30, 0.0, 0 };
    const double c0 = cpu_now(), t0 = now();
    int r = 0;
    for (; r < 500 && (r < 5 || now() - t0 < 0.25); r++) {
        const double t1 = now();
        if (!tc_linear_q(y, x, W, wt, NULL, M, N, K, scratch, pool)) {
            fprintf(stderr, "tc: tc_linear_q refused %s [%d,%d]x[%d,%d]\n",
                    ggml_type_name(wt), M, K, N, K);
            exit(1);
        }
        const double el = now() - t1;
        if (el < best.wall) best.wall = el;
    }
    best.ratio = (cpu_now() - c0) / (now() - t0);
    best.gflops = flops / best.wall / 1e9;
    best.runs = r;
    return best;
}

static void quant_lines(ggml_type_t wt, double one, double allc, double bw,
                        int ncpu, tc_pool_t *pool, double gemm1, double gemmn)
{
    /* GEMV: ~64 MiB of weights whatever the type, several times every cache —
     * so Q4_K's matrix has twice the rows (an 8B Llama's ffn_gate and ffn_up
     * together) and Q6_K's 1.4x. GFLOP/s and GB/s do not depend on N. */
    const int GK = 4096, GN = wt == GGML_TYPE_Q4_K ? 28672
                            : wt == GGML_TYPE_Q6_K ? 20480 : 14336;
    const int MM = 257, MN = 4096, MK = 1024;      /* GEMM */
    const size_t rb_g = tc_quant_row_bytes(wt, GK), rb_m = tc_quant_row_bytes(wt, MK);
    const size_t wg = (size_t)GN * rb_g, wm = (size_t)MN * rb_m;
    const size_t sfl = tc_linear_q_scratch_floats(MM, MK, ncpu);
    const size_t need = wg + wm + ((size_t)GK + (size_t)GN + (size_t)MM * (size_t)MK +
                        (size_t)MM * (size_t)MN + sfl) * sizeof(float) + (4u << 20);
    arena_t a = arena_create(need, "quant");
    if (!arena_ok(&a)) { fprintf(stderr, "tc: cannot reserve %zu bytes\n", need); exit(1); }
    unsigned char *Wg = (unsigned char *)arena_alloc_or_die(&a, wg, 64);
    unsigned char *Wm = (unsigned char *)arena_alloc_or_die(&a, wm, 64);
    float *xg = ARENA_ARRAY(&a, float, (size_t)GK);
    float *yg = ARENA_ARRAY(&a, float, (size_t)GN);
    float *xm = ARENA_ARRAY(&a, float, (size_t)MM * (size_t)MK);
    float *ym = ARENA_ARRAY(&a, float, (size_t)MM * (size_t)MN);
    float *sc = ARENA_ARRAY(&a, float, sfl);
    if (wt == GGML_TYPE_Q8_0) {
        fill_q8_0_blocks(Wg, wg / 34);
        fill_q8_0_blocks(Wm, wm / 34);
    } else if (wt == GGML_TYPE_Q4_K) {
        fill_q4_k_blocks(Wg, wg / 144);
        fill_q4_k_blocks(Wm, wm / 144);
    } else {
        fill_q6_k_blocks(Wg, wg / 210);
        fill_q6_k_blocks(Wm, wm / 210);
    }
    for (size_t i = 0; i < (size_t)GK; i++) xg[i] = (float)((i % 17) + 1) * 0.01f;
    for (size_t i = 0; i < (size_t)MM * (size_t)MK; i++) xm[i] = (float)((i % 17) + 1) * 0.01f;

    const char *tn = ggml_type_name(wt);
    const double bpw = (double)ggml_type_size(wt) * 8.0 / (double)ggml_blck_size(wt);
    printf("\n  %stc_linear_q — %s weights (%.2f bits each), decoded inside the loop%s\n",
           bold(), tn, bpw, rst());

    qrun_t g1 = time_linear_q(yg, xg, Wg, wt, 1, GN, GK, NULL, NULL);
    printf("    GEMV [1,%d] x [%d,%d]^T, 1 thread   %6.2f GFLOP/s  %s%4.1f%% of peak%s"
           "   %5.1f GB/s of weights = %4.1f%% of %.1f   %s(%.2f ms best of %d; cpu/wall %.2f)%s\n",
           GK, GN, GK, g1.gflops, dim(), 100.0 * g1.gflops / one, rst(),
           (double)wg / g1.wall / 1e9, 100.0 * (double)wg / g1.wall / 1e9 / bw, bw,
           dim(), g1.wall * 1e3, g1.runs, g1.ratio, rst());
    if (pool != NULL) {
        qrun_t gn = time_linear_q(yg, xg, Wg, wt, 1, GN, GK, NULL, pool);
        printf("    GEMV, %d threads                   %6.2f GFLOP/s  %s%4.1f%% of peak%s"
               "   %5.1f GB/s of weights = %4.1f%% of %.1f   %s(%.2f ms best of %d; cpu/wall %.2f)%s\n",
               ncpu, gn.gflops, dim(), 100.0 * gn.gflops / allc, rst(),
               (double)wg / gn.wall / 1e9, 100.0 * (double)wg / gn.wall / 1e9 / bw, bw,
               dim(), gn.wall * 1e3, gn.runs, gn.ratio, rst());
    }
    printf("    %schecksum %.6f%s\n", dim(), (double)yg[0], rst());

    qrun_t m1 = time_linear_q(ym, xm, Wm, wt, MM, MN, MK, sc, NULL);
    printf("    GEMM [%d,%d] x [%d,%d]^T, 1 thread  %6.2f GFLOP/s  %s%4.1f%% of peak, "
           "%.2fx tc_gemm fp32   (%.2f ms best of %d; cpu/wall %.2f)%s\n",
           MM, MK, MN, MK, m1.gflops, dim(), 100.0 * m1.gflops / one,
           m1.gflops / gemm1, m1.wall * 1e3, m1.runs, m1.ratio, rst());
    if (pool != NULL) {
        qrun_t mn = time_linear_q(ym, xm, Wm, wt, MM, MN, MK, sc, pool);
        printf("    GEMM, %d threads                   %6.2f GFLOP/s  %s%4.1f%% of peak, "
               "%.2fx tc_gemm fp32   (%.2f ms best of %d; cpu/wall %.2f)%s\n",
               ncpu, mn.gflops, dim(), 100.0 * mn.gflops / allc,
               gemmn > 0.0 ? mn.gflops / gemmn : 0.0, mn.wall * 1e3, mn.runs,
               mn.ratio, rst());
    }
    printf("    %schecksum %.6f%s\n", dim(), (double)ym[0], rst());
    arena_destroy(&a);
}

/* The fp32 GEMV, for what the quantized one saves: the same streaming loop
 * reading 4 bytes a weight. [1,4096] x [4096,4096]^T is 64 MiB, beyond every
 * cache; its GB/s is comparable across shapes, its GFLOP/s is not. */
static void fp32_gemv_line(double bw, tc_pool_t *pool, int ncpu)
{
    const int K = 4096, N = 4096;
    const size_t nw = (size_t)N * (size_t)K;
    arena_t a = arena_create(nw * 4 + (size_t)(K + N) * 4 + (1u << 20), "gemv");
    if (!arena_ok(&a)) { fprintf(stderr, "tc: cannot reserve the fp32 GEMV\n"); exit(1); }
    float *W = ARENA_ARRAY(&a, float, nw);
    float *x = ARENA_ARRAY(&a, float, (size_t)K);
    float *y = ARENA_ARRAY(&a, float, (size_t)N);
    for (size_t i = 0; i < nw; i++) W[i] = (float)((i % 13) + 1) * 0.01f;
    for (size_t i = 0; i < (size_t)K; i++) x[i] = (float)((i % 17) + 1) * 0.01f;
    printf("\n  %stc_linear — fp32 weights, the same GEMV, for the bytes the blocks save%s\n",
           bold(), rst());
    for (int pass = 0; pass < (pool != NULL ? 2 : 1); pass++) {
        tc_pool_t *p = pass == 0 ? NULL : pool;
        double best = 1e30;
        const double c0 = cpu_now(), t0 = now();
        int r = 0;
        for (; r < 500 && (r < 5 || now() - t0 < 0.25); r++) {
            const double t1 = now();
            tc_linear(y, x, W, NULL, 1, N, K, p);
            const double el = now() - t1;
            if (el < best) best = el;
        }
        const double ratio = (cpu_now() - c0) / (now() - t0);
        printf("    GEMV [1,%d] x [%d,%d]^T, %d thread%s  %5.1f GB/s of weights = %4.1f%% of %.1f"
               "   %s(%.2f ms best of %d; cpu/wall %.2f)%s\n",
               K, N, K, pass == 0 ? 1 : ncpu, pass == 0 ? " " : "s",
               (double)nw * 4.0 / best / 1e9, 100.0 * (double)nw * 4.0 / best / 1e9 / bw, bw,
               dim(), best * 1e3, r, ratio, rst());
    }
    printf("    %schecksum %.6f%s\n", dim(), (double)y[0], rst());
    arena_destroy(&a);
}

/* An empty chunk, for measuring what a tc_pool_run costs by itself. */
static void noop_chunk(void *ctx, int chunk, int tid)
{
    (void)ctx; (void)chunk; (void)tid;
}

/* Rep 0 is the warm-up; gflops[] receives the timed ones. */
static double run_peak(int threads, unsigned long iters, unsigned long reps,
                       bool background, double *sink_out)
{
    unsigned long nrep = reps + 1;
    job_t jobs[MAX_THREADS];
    pthread_t tid[MAX_THREADS];
    double *times = malloc(2 * (size_t)threads * nrep * sizeof *times);
    double *gf = malloc(reps * sizeof *gf);
    if (times == NULL || gf == NULL) { fprintf(stderr, "tc: out of memory\n"); exit(1); }

    barrier_t bar;
    atomic_init(&bar.count, 0);
    atomic_init(&bar.sense, 0);
    bar.n = threads;
    atomic_int finished;
    atomic_init(&finished, 0);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
#if defined(__APPLE__)
    pthread_attr_set_qos_class_np(&attr, background ? QOS_CLASS_BACKGROUND
                                                    : QOS_CLASS_USER_INTERACTIVE, 0);
#else
    (void)background;
#endif
    for (int t = 0; t < threads; t++) {
        jobs[t] = (job_t){ .iters = iters, .nrep = nrep, .bar = &bar,
                           .finished = &finished,
                           .t0 = times + 2 * (size_t)t * nrep,
                           .t1 = times + (2 * (size_t)t + 1) * nrep,
                           .sink = 0.0 };
    }
    for (int t = 0; t < threads; t++) {
        if (pthread_create(&tid[t], &attr, worker, &jobs[t]) != 0) {
            fprintf(stderr, "tc: cannot create thread %d of %d\n", t + 1, threads);
            exit(1);
        }
    }
    pthread_attr_destroy(&attr);

    /* Poll rather than join: a joining thread lends its QoS to the one it waits
     * on, which would lift a background worker onto a P core. */
    const struct timespec ms = { 0, 1000000 };
    while (atomic_load(&finished) < threads) nanosleep(&ms, NULL);
    for (int t = 0; t < threads; t++) pthread_join(tid[t], NULL);

    for (unsigned long r = 1; r < nrep; r++) {
        double t0 = jobs[0].t0[r], t1 = jobs[0].t1[r];
        for (int t = 1; t < threads; t++) {
            if (jobs[t].t0[r] < t0) t0 = jobs[t].t0[r];
            if (jobs[t].t1[r] > t1) t1 = jobs[t].t1[r];
        }
        gf[r - 1] = FLOPS_PER_ITER * (double)iters * (double)threads / (t1 - t0) / 1e9;
    }
    qsort(gf, reps, sizeof *gf, cmp_double);
    double best = gf[reps - 1];

    double sink = 0.0;
    for (int t = 0; t < threads; t++) sink += jobs[t].sink;
    *sink_out = sink;

    free(times);
    free(gf);
    return best;
}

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

static void cpu_name(char *out, size_t cap)
{
    snprintf(out, cap, "unknown CPU");
#if defined(__APPLE__)
    size_t len = cap;
    if (sysctlbyname("machdep.cpu.brand_string", out, &len, NULL, 0) != 0)
        snprintf(out, cap, "unknown CPU");
#else
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f == NULL) return;
    char line[256];
    while (fgets(line, sizeof line, f) != NULL) {
        if (strncmp(line, "model name", 10) != 0) continue;
        const char *p = strchr(line, ':');
        if (p == NULL) break;
        for (p++; *p == ' '; p++) {}
        snprintf(out, cap, "%.*s", (int)strcspn(p, "\n"), p);
        break;
    }
    fclose(f);
#endif
}

static void usage(void)
{
    fprintf(stderr, "usage: tc-flops [--iters=N] [--reps=N] [--bw=GBS] "
                    "[--no-kernel] [--no-color]\n");
}

int main(int argc, char **argv)
{
    unsigned long iters = 20000000, reps = 5;
    double bw = TC_BW_M1_GBS;
    bool do_kernel = true;

    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (strncmp(s, "--iters=", 8) == 0)      iters = strtoul(s + 8, NULL, 10);
        else if (strncmp(s, "--reps=", 7) == 0)  reps  = strtoul(s + 7, NULL, 10);
        else if (strncmp(s, "--bw=", 5) == 0)    bw    = strtod(s + 5, NULL);
        else if (strcmp(s, "--no-kernel") == 0)  do_kernel = false;
        else if (strcmp(s, "--no-color") == 0)   g_color = false;
        else                                     { usage(); return 2; }
    }
    if (iters == 0 || reps == 0 || reps > 1000 || !(bw > 0.0)) { usage(); return 2; }

    long online = sysconf(_SC_NPROCESSORS_ONLN);
    int ncpu = online > 0 ? (int)(online < MAX_THREADS ? online : MAX_THREADS) : 1;
    int split[2];
    core_split(split);
    if (split[0] + split[1] != ncpu) split[0] = split[1] = 0;

    char cpu[128];
    cpu_name(cpu, sizeof cpu);
    printf("%stc-flops%s  %s", bold(), rst(), cpu);
    if (split[0] != 0) printf(" · %d P + %d E cores", split[0], split[1]);
    printf("\n  fp32 FMA, %d independent chains", NACC);
#if defined(SIMD_NAME)
    printf(", " SIMD_NAME " %d-wide\n", VW);
#else
    printf(", no SIMD intrinsics on this ISA — this is a SCALAR figure\n");
#endif

#if defined(TC_SANITIZED)
    printf("  %srefusing to report under a sanitizer: it would measure the "
           "sanitizer%s\n", dim(), rst());
    return 1;
#endif

    double sink = 0.0, total = 0.0;
    printf("\n  %speak — registers only, nothing touching memory%s\n", bold(), rst());

    double one = run_peak(1, iters, reps, false, &sink);
    total += sink;
    printf("    1 thread            %8.1f GFLOP/s\n", one);

    double allc = one;
    if (ncpu > 1) {
        allc = run_peak(ncpu, iters, reps, false, &sink);
        total += sink;
        printf("    %d threads           %8.1f GFLOP/s   %s(%.2fx)%s\n",
               ncpu, allc, dim(), allc / one, rst());
    }
    if (split[0] != 0 && split[0] < ncpu) {
        double ponly = run_peak(split[0], iters, reps, false, &sink);
        total += sink;
        printf("    %d P cores           %8.1f GFLOP/s\n", split[0], ponly);
    }

    /* If the arithmetic had been folded away the accumulators would still be
     * their seeds; each chain adds iters * 1e-8 on top of that. */
    if (!(total > 0.0)) {
        fprintf(stderr, "tc: accumulator sink is %g — the loop was optimized "
                        "out, the number above is meaningless\n", total);
        return 1;
    }

    printf("\n  %sthe ridge point%s  %s(where the two roofs cross)%s\n",
           bold(), rst(), dim(), rst());
    printf("    %.1f GFLOP/s / %.1f GB/s = %.1f flops per byte\n", allc, bw, allc / bw);
    printf("    %sbelow that intensity a kernel is bandwidth-bound and SIMD buys\n"
           "    nothing; above it, the reverse.%s\n", dim(), rst());

    if (do_kernel) {
        /* A ViT-shaped matmul: one block's ffn_up at batch 1 — [257,1024] x
         * [4096,1024]^T. Large enough that setup does not matter, small enough
         * to stay well inside the arena. */
        const int M = 257, N = 4096, K = 1024;
        size_t need = ((size_t)M * (size_t)K + (size_t)N * (size_t)K +
                       (size_t)M * (size_t)N) * sizeof(float) + (1u << 20);
        arena_t a = arena_create(need, "gemm");
        if (!arena_ok(&a)) { fprintf(stderr, "tc: cannot reserve %zu bytes\n", need); return 1; }
        float *A = ARENA_ARRAY(&a, float, (size_t)M * (size_t)K);
        float *B = ARENA_ARRAY(&a, float, (size_t)N * (size_t)K);
        float *C = ARENA_ARRAY(&a, float, (size_t)M * (size_t)N);
        for (size_t i = 0; i < (size_t)M * (size_t)K; i++) A[i] = (float)((i % 17) + 1) * 0.01f;
        for (size_t i = 0; i < (size_t)N * (size_t)K; i++) B[i] = (float)((i % 13) + 1) * 0.01f;

        double flops = 2.0 * (double)M * (double)N * (double)K;
        double best = 0.0;
        for (unsigned long r = 0; r < 3; r++) {
            double t0 = now();
            tc_ref_gemm(C, A, B, M, N, K, true);
            double el = now() - t0;
            double g = flops / el / 1e9;
            if (g > best) best = g;
        }
        printf("\n  %stc_ref_gemm — the reference, the definition of the op%s\n", bold(), rst());
        printf("    [%d,%d] x [%d,%d]^T   %8.2f GFLOP/s   %s%.2f%% of peak%s\n",
               M, K, N, K, best, dim(), 100.0 * best / allc, rst());
        printf("    arithmetic intensity %.1f flops/byte %s(weights streamed once)%s\n",
               flops / ((double)N * (double)K * sizeof(float)),
               dim(), rst());
        printf("    %sScalar and unoptimized on purpose: it is the definition of the\n"
               "    op, never optimized, and every fast kernel is checked against it.%s\n",
               dim(), rst());
        printf("    %schecksum %.6f%s\n", dim(), (double)C[0], rst());

        /* The stage-02 kernel, against the same shape. It is gated for
         * correctness by build/test_gemm; this only measures it. Compared to
         * the single-thread peak because it is single-threaded. */
        double bestf = 0.0, bestp_all = 0.0;
        for (unsigned long r = 0; r < 5; r++) {
            double t0 = now();
            tc_gemm(C, A, B, M, N, K, true, NULL);
            double el = now() - t0;
            double g = flops / el / 1e9;
            if (g > bestf) bestf = g;
        }
        printf("\n  %stc_gemm — stage 02, " GEMM_NAME ", one thread%s\n", bold(), rst());
        printf("    [%d,%d] x [%d,%d]^T   %8.2f GFLOP/s   %s%.1f%% of 1-thread peak, "
               "%.1fx the reference%s\n",
               M, K, N, K, bestf, dim(), 100.0 * bestf / one, bestf / best, rst());
        printf("    %schecksum %.6f%s\n", dim(), (double)C[0], rst());

        /* The same kernel on a pool of every CPU, against the all-core peak
         * measured above in this same run. Its bits are gated equal to the
         * one-thread result by build/test_gemm; this only measures it. First
         * the cost of a dispatch by itself — an empty job, so the number is
         * the pool's and not a kernel's. */
        tc_pool_t *pool = ncpu > 1 ? tc_pool_create(ncpu) : NULL;
        if (pool != NULL) {
            const unsigned long nd = 2000;
            tc_pool_run(pool, noop_chunk, NULL, ncpu);          /* wake them */
            double t0 = now();
            for (unsigned long r = 0; r < nd; r++) tc_pool_run(pool, noop_chunk, NULL, ncpu);
            double per = (now() - t0) / (double)nd;
            printf("\n  %stc_pool — %d threads, one job of %d empty chunks%s\n",
                   bold(), ncpu, ncpu, rst());
            printf("    %.2f us per dispatch   %s(a ViT-L forward dispatches ~170 of them)%s\n",
                   per * 1e6, dim(), rst());

            double bestp = 0.0;
            for (unsigned long r = 0; r < 5; r++) {
                t0 = now();
                tc_gemm(C, A, B, M, N, K, true, pool);
                double el = now() - t0;
                double g = flops / el / 1e9;
                if (g > bestp) bestp = g;
            }
            bestp_all = bestp;
            printf("\n  %stc_gemm — the same kernel, %d threads%s\n", bold(), ncpu, rst());
            printf("    [%d,%d] x [%d,%d]^T   %8.2f GFLOP/s   %s%.1f%% of %d-thread peak, "
                   "%.2fx one thread%s\n",
                   M, K, N, K, bestp, dim(), 100.0 * bestp / allc, ncpu, bestp / bestf, rst());
            printf("    %schecksum %.6f%s\n", dim(), (double)C[0], rst());

            if (split[0] != 0 && split[0] < ncpu) {
                tc_pool_t *pp = tc_pool_create(split[0]);
                if (pp != NULL) {
                    double bestq = 0.0;
                    for (unsigned long r = 0; r < 5; r++) {
                        t0 = now();
                        tc_gemm(C, A, B, M, N, K, true, pp);
                        double el = now() - t0;
                        double g = flops / el / 1e9;
                        if (g > bestq) bestq = g;
                    }
                    printf("    %d threads               %8.2f GFLOP/s   %s%.2fx one thread "
                           "(no core steering — wherever the OS puts them)%s\n",
                           split[0], bestq, dim(), bestq / bestf, rst());
                    tc_pool_destroy(pp);
                }
            }
        }
        arena_destroy(&a);

        /* ---- attention, the forward's second line ----
         * The profile that put this second is in mha.h. The shape is the
         * ViT-L/14 forward's own, one layer of it: T=257, 16 heads of 64.
         *
         * flops = 4*D*T^2 per layer — two dot products of length head_dim for
         * every (head, query, key) triple, one for the score and one for the
         * value accumulation. The T*T exps are not flops and are not counted;
         * they are a MEASURED 2.63 ns each and so a floor of 0.067 s per
         * forward under any kernel that keeps libm's expf, which both of these
         * do. Reported per forward as well as per second, because 24 layers of
         * it is the number that competes with the matmuls' 1.89 s. */
        const int Tq = 257, NH = 16, HD = 64, NL = 24;
        const size_t Dq = (size_t)NH * (size_t)HD, nq = (size_t)Tq * Dq;
        size_t mneed = 4u * nq * sizeof(float)
                     + tc_mha_scratch_floats(Tq, ncpu) * sizeof(float) + (1u << 20);
        arena_t ma = arena_create(mneed, "mha");
        if (!arena_ok(&ma)) { fprintf(stderr, "tc: cannot reserve %zu bytes\n", mneed); return 1; }
        float *q = ARENA_ARRAY(&ma, float, nq);
        float *k = ARENA_ARRAY(&ma, float, nq);
        float *v = ARENA_ARRAY(&ma, float, nq);
        float *o = ARENA_ARRAY(&ma, float, nq);
        float *sc = ARENA_ARRAY(&ma, float, tc_mha_scratch_floats(Tq, ncpu));
        /* Bounded and varied: scores near zero would make every exp 1.0 and
         * measure a softmax that never happens in a real forward. */
        for (size_t i = 0; i < nq; i++) {
            q[i] = (float)((i % 29) + 1) * 0.03f - 0.45f;
            k[i] = (float)((i % 23) + 1) * 0.04f - 0.48f;
            v[i] = (float)((i % 19) + 1) * 0.05f - 0.50f;
        }

        double mflops = 4.0 * (double)Dq * (double)Tq * (double)Tq;
        double mbest = 0.0, mref_s = 0.0;
        for (unsigned long r = 0; r < 3; r++) {
            double t0 = now();
            tc_ref_mha(o, q, k, v, Tq, NH, HD, sc);
            double el = now() - t0;
            double g = mflops / el / 1e9;
            if (g > mbest) { mbest = g; mref_s = el; }
        }
        printf("\n  %stc_ref_mha — the reference, the definition of the op%s\n", bold(), rst());
        printf("    T=%d, %d heads of %d   %8.2f GFLOP/s   %s%.2f%% of 1-thread peak%s\n",
               Tq, NH, HD, mbest, dim(), 100.0 * mbest / one, rst());
        printf("    %s%.3f s for %d layers — the forward's second line, after the matmuls%s\n",
               dim(), mref_s * NL, NL, rst());
        printf("    %schecksum %.6f%s\n", dim(), (double)o[0], rst());

        double mfast = 0.0, mfast_s = 0.0;
        for (unsigned long r = 0; r < 5; r++) {
            double t0 = now();
            tc_mha(o, q, k, v, Tq, NH, HD, sc, NULL);
            double el = now() - t0;
            double g = mflops / el / 1e9;
            if (g > mfast) { mfast = g; mfast_s = el; }
        }
        printf("\n  %stc_mha — stage 02, 4-row strip, one thread%s\n", bold(), rst());
        printf("    T=%d, %d heads of %d   %8.2f GFLOP/s   %s%.1f%% of 1-thread peak, "
               "%.1fx the reference%s\n",
               Tq, NH, HD, mfast, dim(), 100.0 * mfast / one, mfast / mbest, rst());
        printf("    %s%.3f s for %d layers, of which %.3f s is expf that neither kernel "
               "approximates%s\n", dim(), mfast_s * NL, NL,
               2.63e-9 * (double)NH * (double)Tq * (double)Tq * (double)NL, rst());
        printf("    %schecksum %.6f%s\n", dim(), (double)o[0], rst());

        if (pool != NULL) {
            double mp = 0.0, mp_s = 0.0;
            for (unsigned long r = 0; r < 5; r++) {
                double t0 = now();
                tc_mha(o, q, k, v, Tq, NH, HD, sc, pool);
                double el = now() - t0;
                double g = mflops / el / 1e9;
                if (g > mp) { mp = g; mp_s = el; }
            }
            printf("\n  %stc_mha — the same kernel, %d threads%s\n", bold(), ncpu, rst());
            printf("    T=%d, %d heads of %d   %8.2f GFLOP/s   %s%.1f%% of %d-thread peak, "
                   "%.2fx one thread%s\n",
                   Tq, NH, HD, mp, dim(), 100.0 * mp / allc, ncpu, mp / mfast, rst());
            printf("    %s%.3f s for %d layers%s\n", dim(), mp_s * NL, NL, rst());
            printf("    %schecksum %.6f%s\n", dim(), (double)o[0], rst());
        }
        arena_destroy(&ma);

        /* ---- quantized weights, then the fp32 GEMV they are measured against */
        quant_lines(GGML_TYPE_Q8_0, one, allc, bw, ncpu, pool, bestf, bestp_all);
        quant_lines(GGML_TYPE_Q4_K, one, allc, bw, ncpu, pool, bestf, bestp_all);
        quant_lines(GGML_TYPE_Q6_K, one, allc, bw, ncpu, pool, bestf, bestp_all);
        fp32_gemv_line(bw, pool, ncpu);
        if (pool != NULL) tc_pool_destroy(pool);
    }

    return 0;
}
