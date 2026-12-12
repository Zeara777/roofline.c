/* Gate for the quantized-weight linear: the reference (quant.h).
 *
 * tc_ref_linear_q is the DEFINITION of "a block-quantized W times fp32 x". It
 * is checked against the long way round — convert W with tc_dequant, then run
 * tc_ref_linear. Every weight of these formats is exact in fp32 (quant.h), and
 * the reference adds the products in tc_ref_gemm's sequential order, so the
 * two paths differ in one thing only: whether a product is rounded before it
 * is added. And that is the build's choice, not the source's — MEASURED: at
 * -O1 (ASAN) both fuse and agree bit for bit; at -O2 the loop vectorizer
 * splits tc_ref_gemm into vector multiplies and an ordered scalar add chain,
 * so its products are rounded first while the reference's fmadd is not.
 *
 * So the gate is a tolerance, on the scale that rounding lives on: |d| over
 * sum_k |x_k * w_k| (+ |bias|), the error of a K-term sum relative to the
 * magnitude it was summed from. A plain relative error would be meaningless
 * here — these tests span weights from 2^-24 to 8e6 and sums that cancel. The
 * tolerance is ~10x the worst value MEASURED at -O2; the count of elements
 * whose bits differ is printed beside it.
 *
 * The other checks are the ones a format reader gets wrong:
 *   - known values, decoded through the dot-product path itself (x = one-hot
 *     rows), so the reference is held to numbers written in this file and not
 *     only to dequant.c, which shares its author;
 *   - the scale's edges: +0, -0, the largest f16, subnormals, Inf, NaN, and
 *     q = -128, which the format holds though ggml's quantizer never writes it;
 *   - shapes: M, N, K of zero, every M and N tail, K of one block and of 4096,
 *     rows that are not whole blocks (refused), negative dimensions (refused);
 *   - a misaligned W — rows of 34-byte blocks are only 2-byte aligned, so the
 *     reader must never cast — which UBSan checks under `make ASAN=1`;
 *   - every type without a kernel, Q6_K included, refused with y untouched. */
#include "tt.h"
#include "arena.h"
#include "dequant.h"
#include "gguf.h"
#include "ops.h"
#include "quant.h"

#include <math.h>
#include <stdint.h>

static arena_t A;

/* xorshift32, fixed seed: same bits every run. */
static uint32_t rng_state = 0x2545F491u;
static uint32_t urand(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}
static float frand(void)                                  /* [-1, 1) */
{
    return (float)(urand() >> 8) * (1.0f / 8388608.0f) - 1.0f;
}
static void fill(float *p, size_t n)
{
    for (size_t i = 0; i < n; i++) p[i] = frand();
}

/* A random finite, normal f16 scale of either sign, 2^-10 .. ~2^5: the range
 * real Q8_0 scales live in (max|w| / 127 for weights of order 1e-2 .. 1). The
 * edges get their own section. */
static uint16_t rand_scale(void)
{
    const uint32_t r = urand();
    const uint16_t sign = (uint16_t)((r & 1u) << 15);
    const uint16_t exp  = (uint16_t)(5u + (r >> 1) % 16u);     /* 5 .. 20 */
    const uint16_t mant = (uint16_t)((r >> 8) & 0x3FFu);
    return (uint16_t)(sign | (uint16_t)(exp << 10) | mant);
}

static void put_q8_0_block(unsigned char *blk, uint16_t d16, const signed char *q)
{
    memcpy(blk, &d16, 2);
    memcpy(blk + 2, q, 32);
}

/* N rows of K/32 random Q8_0 blocks. */
static void fill_q8_0(unsigned char *W, int N, int K)
{
    const size_t nb = (size_t)N * (size_t)(K / 32);
    for (size_t b = 0; b < nb; b++) {
        signed char q[32];
        for (int j = 0; j < 32; j++) q[j] = (signed char)((int)(urand() % 256u) - 128);
        put_q8_0_block(W + b * 34, rand_scale(), q);
    }
}

/* ---- the measurement, then the gate ----------------------------------- */

/* MEASURED on arm64 (Apple clang 21, -O2): worst |d| / sum|x*w| = 8.2e-8 over
 * the random shapes below (2318 of 2958 elements differ in their bits; worst
 * |d| 0.023 on sums of order 1e5) and 3.5e-8 over the scale edges; 0 under
 * ASAN at -O1, where nothing differs. The tolerance is ~10x. A wrong block,
 * scale or row is an error of order 1 on this scale, not of 1e-7. */
#define TOL_SUM_REL 8e-7

typedef struct {
    int    shapes;
    size_t elems, differ;      /* elements whose bits differ                 */
    double worst_abs;          /* max |got - want|                           */
    double worst_rel;          /* max |got - want| / (sum_k |x*w| + |bias|)  */
    size_t nonfinite_bad;      /* Inf or NaN on one side only, or different  */
} tally_t;

/* x is [M,K], wf the dequantized [N,K] W, bias [N] or NULL. */
static void tally(tally_t *t, const float *got, const float *want,
                  const float *x, const float *wf, const float *bias,
                  int M, int N, int K)
{
    t->shapes++;
    for (size_t m = 0; m < (size_t)M; m++)
        for (size_t n = 0; n < (size_t)N; n++) {
            const size_t i = m * (size_t)N + n;
            const float g = got[i], w = want[i];
            t->elems++;
            if (memcmp(&g, &w, sizeof g) == 0) continue;
            t->differ++;
            if (!isfinite(g) || !isfinite(w)) {
                /* NaN payloads are not compared: neither path promises one */
                if (!(isnan(g) && isnan(w))) t->nonfinite_bad++;
                continue;
            }
            double s = bias != NULL ? fabs((double)bias[n]) : 0.0;
            for (size_t k = 0; k < (size_t)K; k++)
                s += fabs((double)x[m * (size_t)K + k] * (double)wf[n * (size_t)K + k]);
            const double a = fabs((double)g - (double)w);
            const double r = s > 0.0 ? a / s : (double)INFINITY;
            if (a > t->worst_abs) t->worst_abs = a;
            if (r > t->worst_rel) t->worst_rel = r;
        }
}

static void report(const char *what, const tally_t *t, double tol)
{
    tt_ran++;
    const bool ok = t->worst_rel <= tol && t->nonfinite_bad == 0;
    if (!ok) tt_fail++;
    fprintf(ok ? stdout : stderr,
            "  %s %-30s %2d shapes, %4zu of %5zu differ, max |d| %.3g, "
            "|d|/sum|xw| %.2g  [tol %.0g]\n",
            ok ? "" : "\033[31mFAIL\033[0m", what, t->shapes, t->differ,
            t->elems, t->worst_abs, t->worst_rel, tol);
    if (t->nonfinite_bad != 0)
        fprintf(stderr, "    %zu elements non-finite on one side only\n",
                t->nonfinite_bad);
}

/* The gate itself: reference vs tc_dequant + tc_ref_linear, with and without
 * a bias. W is placed at an odd address on purpose. */
static void gate_q8_0(tally_t *t, int M, int N, int K, bool with_bias)
{
    const size_t mark = arena_mark(&A);
    const size_t wbytes = (size_t)N * tc_quant_row_bytes(GGML_TYPE_Q8_0, K);
    unsigned char *wbuf = (unsigned char *)arena_alloc_or_die(&A, wbytes + 1, 64);
    unsigned char *W = wbuf + 1;                       /* misaligned */
    float *x  = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)K * 4 + 4, 64);
    float *wf = (float *)arena_alloc_or_die(&A, (size_t)N * (size_t)K * 4 + 4, 64);
    float *b  = (float *)arena_alloc_or_die(&A, (size_t)N * 4 + 4, 64);
    float *yr = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4 + 4, 64);
    float *yd = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4 + 4, 64);
    fill_q8_0(W, N, K);
    fill(x, (size_t)M * (size_t)K);
    fill(b, (size_t)N);

    CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q8_0, with_bias ? b : NULL, M, N, K));
    CHECK(tc_dequant(wf, W, (size_t)N * (size_t)K, GGML_TYPE_Q8_0));
    tc_ref_linear(yd, x, wf, with_bias ? b : NULL, M, N, K);
    tally(t, yr, yd, x, wf, with_bias ? b : NULL, M, N, K);
    arena_release(&A, mark);
}

/* ------------------------------------------------------------------------ */

static void section_layout(void)
{
    /* the kernel's layout constants agree with the loader's type table */
    CHECK_EQ_U(TC_Q8_0_QK, ggml_blck_size(GGML_TYPE_Q8_0));
    CHECK_EQ_U(TC_Q8_0_BYTES, ggml_type_size(GGML_TYPE_Q8_0));
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q8_0, 0), 0);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q8_0, 32), 34);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q8_0, 4096), 128 * 34);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q8_0, 33), 0);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q8_0, -32), 0);
    CHECK(tc_quant_supported(GGML_TYPE_Q8_0));
}

/* Known values, through the dot product: with x the K x K identity, row m of y
 * is column m of W^T, i.e. y[k, n] = w(n, k). The expected weights are
 * computed here from an f16 scale whose value is known exactly (0x3400 is
 * 0.25), not from tc_f16_to_f32. */
static void section_known_values(void)
{
    enum { K = 64, N = 2 };
    unsigned char W[N * 2 * 34];
    for (int n = 0; n < N; n++)
        for (int blk = 0; blk < 2; blk++) {
            signed char q[32];
            for (int j = 0; j < 32; j++)
                q[j] = (signed char)((j * 9 + blk * 50 + n * 3) % 256 - 128);
            put_q8_0_block(W + (n * 2 + blk) * 34, n == 0 ? 0x3400 : 0xB400, q);
        }
    float eye[K * K], y[K * N], wf[N * K];
    memset(eye, 0, sizeof eye);
    for (int k = 0; k < K; k++) eye[k * K + k] = 1.0f;
    CHECK(tc_ref_linear_q(y, eye, W, GGML_TYPE_Q8_0, NULL, K, N, K));
    CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q8_0));
    int bad_ref = 0, bad_deq = 0;
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) {
            const int blk = k / 32, j = k % 32;
            const int q = (j * 9 + blk * 50 + n * 3) % 256 - 128;
            const float want = (n == 0 ? 0.25f : -0.25f) * (float)q;
            if (y[k * N + n] != want) bad_ref++;
            if (wf[n * K + k] != want) bad_deq++;
        }
    CHECK(bad_ref == 0);
    CHECK(bad_deq == 0);
    printf("   known values, x = identity            %d weights decoded exactly "
           "(q = -128 .. 127 included)\n", N * K);
}

/* Scale edges. Each case is one Q8_0 row pair, run through both paths and
 * held to the same gate (a non-finite result must be non-finite on both). Then the value is checked against
 * what IEEE says the product must be, so "both paths agree" cannot mean "both
 * paths are wrong the same way". */
static void section_scale_edges(tally_t *t)
{
    static const struct { uint16_t d16; const char *name; } cases[] = {
        { 0x0000, "+0" },          { 0x8000, "-0" },
        { 0x7BFF, "65504 (max)" }, { 0xFBFF, "-65504" },
        { 0x0001, "2^-24 (min subnormal)" }, { 0x03FF, "max subnormal" },
        { 0x0400, "2^-14 (min normal)" },
        { 0x7C00, "+Inf" },        { 0x7E00, "NaN" },
    };
    const int n_cases = (int)(sizeof cases / sizeof cases[0]);
    enum { M = 3, N = 2, K = 64 };
    signed char q[32];
    for (int j = 0; j < 32; j++) q[j] = (signed char)(j % 2 ? 127 - j : -128 + j);
    q[5] = 0;                                         /* Inf * 0 = NaN, on purpose */

    int value_bad = 0;
    for (int c = 0; c < n_cases; c++) {
        unsigned char W[N * 2 * 34];
        for (int b = 0; b < N * 2; b++) put_q8_0_block(W + b * 34, cases[c].d16, q);
        float x[M * K], wf[N * K], yr[M * N], yd[M * N];
        fill(x, M * K);
        CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q8_0, NULL, M, N, K));
        CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q8_0));
        tc_ref_linear(yd, x, wf, NULL, M, N, K);
        tally(t, yr, yd, x, wf, NULL, M, N, K);

        const float d = tc_f16_to_f32(cases[c].d16);
        for (int k = 0; k < K; k++) {
            const float want = d * (float)q[k % 32];
            const float got = wf[k];
            if (!(isnan(want) ? isnan(got) : memcmp(&got, &want, 4) == 0)) value_bad++;
        }
        /* and the f16 decode itself, for the values that have a closed form */
        if (cases[c].d16 == 0x7BFF) CHECK(d == 65504.0f);
        if (cases[c].d16 == 0x0001) CHECK(d == ldexpf(1.0f, -24));
        if (cases[c].d16 == 0x8000) CHECK(d == 0.0f && signbit(d));
        if (cases[c].d16 == 0x7C00) CHECK(isinf(d) && d > 0.0f);
    }
    CHECK(value_bad == 0);
    /* +0 and -0 rows contribute nothing: y must be exactly zero */
    {
        unsigned char W[2 * 34];
        put_q8_0_block(W, 0x8000, q);
        put_q8_0_block(W + 34, 0x0000, q);
        float x[64], y[1];
        fill(x, 64);
        CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 1, 1, 64));
        CHECK(y[0] == 0.0f);
    }
    /* the largest weight the format holds, 65504 * -128, still finite */
    {
        unsigned char W[34];
        signed char qm[32];
        for (int j = 0; j < 32; j++) qm[j] = -128;
        put_q8_0_block(W, 0x7BFF, qm);
        float x[32], y[1];
        for (int j = 0; j < 32; j++) x[j] = 1.0f;
        CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 1, 1, 32));
        CHECK(y[0] == 32.0f * 65504.0f * -128.0f);         /* exact: a power-of-2 sum */
    }
}

/* Shapes the format refuses, and the degenerate ones it allows. */
static void section_shapes(void)
{
    unsigned char W[4 * 34 * 4];
    fill_q8_0(W, 4, 128);
    float x[8 * 128], b[8], y[64];
    fill(x, 8 * 128);
    fill(b, 8);

    /* rows that are not whole blocks: refused, y untouched */
    static const int bad_k[] = { 1, 16, 31, 33, 48, 100 };
    for (size_t i = 0; i < sizeof bad_k / sizeof bad_k[0]; i++) {
        for (int e = 0; e < 64; e++) y[e] = -7.0f;
        CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 2, 2, bad_k[i]));
        for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    }
    /* negative dimensions: refused, not walked */
    for (int e = 0; e < 64; e++) y[e] = -7.0f;
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, -1, 2, 32));
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 2, -1, 32));
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 2, 2, -32));
    for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    /* M = 0 or N = 0: accepted, nothing written */
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 0, 4, 32));
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 4, 0, 32));
    for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    /* K = 0: an empty sum, so y is the bias, or zero — as tc_ref_linear */
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 3, 4, 0));
    for (int m = 0; m < 3; m++)
        for (int n = 0; n < 4; n++) CHECK(y[m * 4 + n] == b[n]);
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 3, 4, 0));
    for (int e = 0; e < 12; e++) CHECK(y[e] == 0.0f);
    /* dequant refuses a count that is not whole blocks */
    float wf[64];
    CHECK(!tc_dequant(wf, W, 48, GGML_TYPE_Q8_0));
}

/* Every type without a kernel is refused by name, y untouched. Q6_K matters
 * most: it is the other type in a Q4_K_M file, and it has no kernel here. */
static void section_unsupported(void)
{
    static const int types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_1, GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_K, GGML_TYPE_BF16, 16 /* IQ2_XXS */, 63, 9999,
    };
    unsigned char W[1024];
    memset(W, 0x11, sizeof W);
    float x[256], y[4], wf[256];
    fill(x, 256);
    int refused = 0;
    for (size_t i = 0; i < sizeof types / sizeof types[0]; i++) {
        const ggml_type_t t = (ggml_type_t)types[i];
        for (int e = 0; e < 4; e++) y[e] = -7.0f;
        const bool ok = tc_ref_linear_q(y, x, W, t, NULL, 1, 2, 256);
        CHECK(!ok);
        CHECK(!tc_quant_supported(t));
        CHECK_EQ_U(tc_quant_row_bytes(t, 256), 0);
        for (int e = 0; e < 4; e++) CHECK(y[e] == -7.0f);
        if (!ok) refused++;
    }
    /* and dequant converts none of the block types it has no kernel for */
    CHECK(!tc_dequant(wf, W, 256, GGML_TYPE_Q6_K));
    CHECK(!tc_dequant(wf, W, 256, GGML_TYPE_Q4_0));
    printf("   %d types without a kernel refused, y untouched (Q6_K among them)\n",
           refused);
}

int main(void)
{
    A = arena_create(64u << 20, "test-quant");
    CHECK(arena_ok(&A));

    section_layout();
    section_known_values();

    /* ---- the reference against dequantize + tc_ref_linear ----
     * M tails 1..5, N tails, K of one block up to 4096 (a Llama row), and a
     * ViT-sized slice, with and without a bias. */
    tally_t tq = { 0, 0, 0, 0.0, 0.0, 0 };
    static const struct { int M, N, K; } shapes[] = {
        { 1, 1, 32 },   { 1, 7, 64 },    { 2, 3, 96 },    { 3, 5, 160 },
        { 4, 4, 32 },   { 5, 9, 256 },   { 1, 64, 1024 }, { 2, 3, 4096 },
        { 7, 33, 128 }, { 17, 64, 1024 },
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        gate_q8_0(&tq, shapes[i].M, shapes[i].N, shapes[i].K, false);
        gate_q8_0(&tq, shapes[i].M, shapes[i].N, shapes[i].K, true);
    }
    report("Q8_0 ref vs dequant+ref_linear", &tq, TOL_SUM_REL);

    tally_t te = { 0, 0, 0, 0.0, 0.0, 0 };
    section_scale_edges(&te);
    report("Q8_0 scale edges", &te, TOL_SUM_REL);

    section_shapes();
    section_unsupported();

    arena_destroy(&A);
    TT_DONE();
}
