/* Gate for the stage-02 GEMM.
 *
 * tc_gemm is checked two ways, and they answer different questions:
 *
 *   against tc_ref_gemm — the DEFINITION of the op — on shapes chosen to hit
 *   every path in the kernel: the 4x4 tile, the m tail, the n tail, the K
 *   vector remainder, and the degenerate sizes. The difference is pure fp32
 *   reassociation (lane-split accumulators vs the reference's sequential
 *   order), so the tolerance is tight and a real indexing bug — reading the
 *   wrong row, dropping a tail — is a factor of everything, not of ten.
 *
 *   against the same numpy float64 golden vectors the reference is gated by
 *   (tests/fixtures/ops.gguf), so the fast kernel is anchored to the outside
 *   world and not merely to another file in this repository.
 *
 * Tolerances are ~10x the error MEASURED on arm64, not round numbers.
 *
 * Threads are gated differently, and more strictly: the kernel on a pool of
 * 2, 3 and 8 threads must give the SAME BITS as the kernel on none, on every
 * shape above. ARCHITECTURE.md §1 promises that, and memcmp is the only
 * tolerance that promise admits. */
#include "tt.h"
#include "arena.h"
#include "gemm.h"
#include "gguf.h"
#include "ops.h"
#include "pool.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>

static gguf_t G;
static arena_t A;

/* Pools the single-thread result is compared against, bit for bit. 2 is the
 * smallest that threads at all, 3 is odd so chunks never divide evenly, 8 is
 * this machine's CPU count and more claimants than a small shape has chunks. */
static const int POOL_SIZES[] = { 2, 3, 8 };
#define N_POOLS (int)(sizeof POOL_SIZES / sizeof POOL_SIZES[0])
static tc_pool_t *POOLS[N_POOLS];

/* xorshift32, fixed seed: varied signs and magnitudes, same bits every run. */
static uint32_t rng_state = 0x9E3779B9u;
static float frand(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return (float)(x >> 8) * (1.0f / 8388608.0f) - 1.0f;   /* [-1, 1) */
}

static void fill(float *p, size_t n)
{
    for (size_t i = 0; i < n; i++) p[i] = frand();
}

static const float *T(const char *name)
{
    const gguf_tensor_t *t = gguf_tensor(&G, name);
    if (t == NULL || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "  missing or non-F32 fixture tensor '%s'\n", name);
        exit(1);
    }
    return (const float *)t->data;
}

/* Worst absolute and relative error; fail only when BOTH bounds are exceeded,
 * for the reason test_ops.c gives: either alone lies. */
static void cmp(const char *what, const float *got, const float *want,
                size_t n, float atol, float rtol)
{
    double worst_abs = 0.0, worst_rel = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs((double)got[i] - (double)want[i]);
        double scale = fabs((double)want[i]);
        double r = scale > 1e-6 ? a / scale : 0.0;
        if (a > worst_abs) { worst_abs = a; at = i; }
        if (r > worst_rel) worst_rel = r;
        if (!isfinite(got[i])) {
            fprintf(stderr, "  \033[31mFAIL\033[0m %s: non-finite at %zu\n", what, i);
            exit(1);
        }
    }
    tt_ran++;
    if (worst_abs > (double)atol && worst_rel > (double)rtol) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %-24s abs %.3g (at %zu) rel %.3g"
                        "  [atol %.g rtol %.g]\n",
                what, worst_abs, at, worst_rel, (double)atol, (double)rtol);
    } else {
        printf("   %-24s abs %.3g  rel %.3g\n", what, worst_abs, worst_rel);
    }
}

int main(void)
{
    A = arena_create(96u << 20, "test-gemm");
    CHECK(arena_ok(&A));
    for (int i = 0; i < N_POOLS; i++) {
        POOLS[i] = tc_pool_create(POOL_SIZES[i]);
        CHECK(POOLS[i] != NULL);
        if (POOLS[i] == NULL) return 1;
    }
    if (!gguf_open(&G, "tests/fixtures/ops.gguf", &A)) {
        fprintf(stderr, "  %s\n  (run: .venv/bin/python tools/gen_op_fixtures.py)\n", G.err);
        return 1;
    }

    /* ---- the golden vectors the reference is gated by ---- */
    {
        const char *tags[] = { "small", "wide" };
        float *out = (float *)arena_alloc_or_die(&A, (size_t)1 << 20, 64);
        for (int i = 0; i < 2; i++) {
            char k[64];
            snprintf(k, sizeof k, "gemm.%s.M", tags[i]);
            int M = (int)gguf_u64_or(&G, k, 0);
            snprintf(k, sizeof k, "gemm.%s.N", tags[i]);
            int N = (int)gguf_u64_or(&G, k, 0);
            snprintf(k, sizeof k, "gemm.%s.K", tags[i]);
            int K = (int)gguf_u64_or(&G, k, 0);
            snprintf(k, sizeof k, "gemm.%s.A", tags[i]);
            const float *a = T(k);
            snprintf(k, sizeof k, "gemm.%s.B", tags[i]);
            const float *b = T(k);
            snprintf(k, sizeof k, "gemm.%s.C", tags[i]);
            const float *c = T(k);
            tc_gemm(out, a, b, M, N, K, true, NULL);
            snprintf(k, sizeof k, "golden %s", tags[i]);
            cmp(k, out, c, (size_t)M * (size_t)N, 2e-4f, 1e-5f);
        }
    }

    /* ---- against the reference, every kernel path ----
     * 4x4-exact, m tails 1..3, n tails 1..3, K remainders (K%16, K%4),
     * K below one vector, and the ViT shapes' row lengths in miniature.
     *
     * The difference is reassociation only, so it grows with K: measured worst
     * on arm64 is 6.5e-5 abs at K=1024 (the same ~1e-4 scale test_ops.c
     * documents for sequential fp32 at that depth) and 2.4e-5 rel on elements
     * of real magnitude. The tolerances are ~10x that. An indexing bug — a
     * wrong row, a dropped tail — is a factor of everything, not of ten. */
    static const struct { int M, N, K; } shapes[] = {
        { 1, 1, 1 },     { 1, 1, 3 },     { 2, 2, 4 },    { 4, 4, 16 },
        { 3, 5, 7 },     { 5, 7, 19 },    { 6, 9, 33 },   { 7, 129, 64 },
        { 4, 8, 588 },   { 8, 4, 1024 },  { 13, 1026, 33 }, { 257, 96, 1024 },
    };
    const int n_shapes = (int)(sizeof shapes / sizeof shapes[0]);
    for (int i = 0; i < n_shapes; i++) {
        const int M = shapes[i].M, N = shapes[i].N, K = shapes[i].K;
        const size_t mark = arena_mark(&A);
        float *a  = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)K * 4, 64);
        float *b  = (float *)arena_alloc_or_die(&A, (size_t)N * (size_t)K * 4, 64);
        float *cr = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4, 64);
        float *cf = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4, 64);
        fill(a, (size_t)M * (size_t)K);
        fill(b, (size_t)N * (size_t)K);
        tc_ref_gemm(cr, a, b, M, N, K, true);
        tc_gemm(cf, a, b, M, N, K, true, NULL);
        char what[64];
        snprintf(what, sizeof what, "vs ref %dx%dx%d", M, N, K);
        cmp(what, cf, cr, (size_t)M * (size_t)N, 7e-4f, 2e-4f);

        /* same input, second call: the reduction order is fixed, so the bits
         * must be too — this is the property threading must not break */
        if (i == n_shapes - 1) {
            float *c2 = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4, 64);
            tc_gemm(c2, a, b, M, N, K, true, NULL);
            CHECK(memcmp(cf, c2, (size_t)M * (size_t)N * 4) == 0);
        }

        /* ...and the same bits on a pool of any size: chunks partition the
         * columns of C, so no reduction is split and the thread that ran a
         * chunk cannot show in its result. Poisoned first, so a chunk that
         * never ran fails too. */
        for (int pi = 0; pi < N_POOLS; pi++) {
            float *cp = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4, 64);
            for (size_t e = 0; e < (size_t)M * (size_t)N; e++) cp[e] = -12345.0f;
            tc_gemm(cp, a, b, M, N, K, true, POOLS[pi]);
            CHECK(memcmp(cf, cp, (size_t)M * (size_t)N * 4) == 0);
        }
        arena_release(&A, mark);
    }

    /* ---- the untransposed path delegates to the reference: bit-identical ---- */
    {
        const int M = 3, N = 5, K = 7;
        float a[3 * 7], b[7 * 5], cr[3 * 5], cf[3 * 5];
        fill(a, sizeof a / 4);
        fill(b, sizeof b / 4);
        tc_ref_gemm(cr, a, b, M, N, K, false);
        tc_gemm(cf, a, b, M, N, K, false, NULL);
        CHECK(memcmp(cr, cf, sizeof cr) == 0);
        tc_gemm(cf, a, b, M, N, K, false, POOLS[N_POOLS - 1]);   /* pool ignored */
        CHECK(memcmp(cr, cf, sizeof cr) == 0);
    }

    /* ---- degenerate sizes must match the reference's behavior exactly ---- */
    {
        float a[8], b[8], c[12];
        fill(a, 8);
        fill(b, 8);
        for (int i = 0; i < 12; i++) c[i] = 7.0f;
        tc_gemm(c, a, b, 3, 4, 0, true, NULL);           /* K=0: C is zeroed */
        for (int i = 0; i < 12; i++) CHECK(c[i] == 0.0f);
        for (int i = 0; i < 12; i++) c[i] = 7.0f;
        tc_gemm(c, a, b, 0, 4, 2, true, NULL);           /* M=0: C untouched */
        tc_gemm(c, a, b, 3, 0, 2, true, NULL);           /* N=0: C untouched */
        for (int i = 0; i < 12; i++) CHECK(c[i] == 7.0f);
        for (int pi = 0; pi < N_POOLS; pi++) {           /* same on a pool    */
            tc_gemm(c, a, b, 3, 4, 0, true, POOLS[pi]);
            for (int i = 0; i < 12; i++) CHECK(c[i] == 0.0f);
            for (int i = 0; i < 12; i++) c[i] = 7.0f;
            tc_gemm(c, a, b, 0, 4, 2, true, POOLS[pi]);
            tc_gemm(c, a, b, 3, 0, 2, true, POOLS[pi]);
            for (int i = 0; i < 12; i++) CHECK(c[i] == 7.0f);
        }
    }

    /* ---- negative dimensions are refused: nothing read, nothing written ----
     * The inputs are NULL, so a call that reads one faults here; the output is
     * poisoned. Every sign pattern, both layouts, with and without a bias, no
     * pool and every pool. */
    {
        static const struct { int M, N, K; } bad[] = {
            { -1, 4, 8 }, { 4, -1, 8 }, { 4, 4, -1 }, { -1, -1, 8 },
            { -1, 4, -1 }, { 4, -1, -1 }, { -1, -1, -1 }, { -4, 8, 16 },
            { 8, -4, 16 }, { 5, 5, -16 }, { 0, 4, -1 }, { 4, 0, -1 },
            { -1, 4, 0 }, { 4, -1, 0 }, { INT_MIN, 4, 8 }, { 4, INT_MIN, 8 },
            { 4, 4, INT_MIN },
        };
        float c[64], bias[8];
        fill(bias, 8);
        for (int i = 0; i < 64; i++) c[i] = 7.0f;
        for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
            const int M = bad[i].M, N = bad[i].N, K = bad[i].K;
            for (int pi = -1; pi < N_POOLS; pi++) {
                tc_pool_t *p = pi < 0 ? NULL : POOLS[pi];
                tc_gemm(c, NULL, NULL, M, N, K, true, p);
                tc_gemm(c, NULL, NULL, M, N, K, false, p);
                tc_linear(c, NULL, NULL, NULL, M, N, K, p);
                tc_linear(c, NULL, NULL, bias, M, N, K, p);
                int touched = 0;
                for (int e = 0; e < 64; e++) touched += c[e] != 7.0f;
                CHECK(touched == 0);
            }
        }
    }

    /* ---- tc_linear: the bias path, against the reference ---- */
    {
        const int M = 5, N = 129, K = 64;
        const size_t mark = arena_mark(&A);
        float *x    = (float *)arena_alloc_or_die(&A, (size_t)M * K * 4, 64);
        float *w    = (float *)arena_alloc_or_die(&A, (size_t)N * K * 4, 64);
        float *bias = (float *)arena_alloc_or_die(&A, (size_t)N * 4, 64);
        float *yr   = (float *)arena_alloc_or_die(&A, (size_t)M * N * 4, 64);
        float *yf   = (float *)arena_alloc_or_die(&A, (size_t)M * N * 4, 64);
        fill(x, (size_t)M * K);
        fill(w, (size_t)N * K);
        fill(bias, (size_t)N);
        tc_ref_linear(yr, x, w, bias, M, N, K);
        tc_linear(yf, x, w, bias, M, N, K, NULL);
        cmp("linear vs ref", yf, yr, (size_t)M * N, 7e-4f, 2e-4f);

        /* the bias is added inside each chunk, including the 1-column tail
         * chunk N=129 leaves: same bits as the single-thread pass */
        for (int pi = 0; pi < N_POOLS; pi++) {
            float *yp = (float *)arena_alloc_or_die(&A, (size_t)M * N * 4, 64);
            for (size_t e = 0; e < (size_t)M * N; e++) yp[e] = -12345.0f;
            tc_linear(yp, x, w, bias, M, N, K, POOLS[pi]);
            CHECK(memcmp(yf, yp, (size_t)M * N * 4) == 0);
        }
        /* and with no bias, tc_linear is tc_gemm */
        tc_linear(yf, x, w, NULL, M, N, K, NULL);
        tc_gemm(yr, x, w, M, N, K, true, NULL);
        CHECK(memcmp(yf, yr, (size_t)M * N * 4) == 0);
        arena_release(&A, mark);
    }

    for (int i = 0; i < N_POOLS; i++) tc_pool_destroy(POOLS[i]);

    gguf_close(&G);
    arena_destroy(&A);
    TT_DONE();
}
