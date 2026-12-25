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
 *   - every type without a kernel refused with y untouched. */
#include "tt.h"
#include "arena.h"
#include "dequant.h"
#include "gemm.h"
#include "gguf.h"
#include "ops.h"
#include "pool.h"
#include "quant.h"

#include <math.h>
#include <stdint.h>

static arena_t A;

/* Pools the kernel's single-thread result is compared against, bit for bit:
 * 1 (a pool with no workers), 2, 3 (odd, so chunks never divide evenly), 4,
 * and 8, this machine's CPU count. */
static const int POOL_SIZES[] = { 1, 2, 3, 4, 8 };
#define N_POOLS (int)(sizeof POOL_SIZES / sizeof POOL_SIZES[0])
static tc_pool_t *POOLS[N_POOLS];

/* xorshift32, fixed seed: same bits every run. Reseeded at the start of each
 * measured group (seed_rng), so a group's data — and so the error its
 * tolerance comment quotes — does not move when another section is added. */
#define RNG_SEED 0x2545F491u
static uint32_t rng_state = RNG_SEED;
static void seed_rng(void) { rng_state = RNG_SEED; }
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

/* ---- Q4_K, written by an ENCODER ----------------------------------------
 *
 * ggml's packing rule for the 6-bit scales and mins, transcribed from the
 * quantizer's side (quantize_row_q4_K_ref) rather than the decoder's: the
 * kernel's tc_q4_k_scale_min is held to this, so a mistake would have to be
 * made twice, in two different shapes, to pass. */
static void pack_q4_k_scales(unsigned char scales[12],
                             const unsigned sc[8], const unsigned mn[8])
{
    memset(scales, 0, 12);
    for (int j = 0; j < 8; j++) {
        if (j < 4) {
            scales[j]     = (unsigned char)sc[j];
            scales[j + 4] = (unsigned char)mn[j];
        } else {
            scales[j + 4]  = (unsigned char)((sc[j] & 0xF) | ((mn[j] & 0xF) << 4));
            scales[j - 4] |= (unsigned char)((sc[j] >> 4) << 6);
            scales[j - 0] |= (unsigned char)((mn[j] >> 4) << 6);
        }
    }
}

/* q[256] in weight order; byte i of group g holds q[64g + i] (low nibble) and
 * q[64g + 32 + i] (high), as the quantizer writes them. */
static void put_q4_k_block(unsigned char *blk, uint16_t d16, uint16_t m16,
                           const unsigned sc[8], const unsigned mn[8],
                           const unsigned char q[256])
{
    memcpy(blk, &d16, 2);
    memcpy(blk + 2, &m16, 2);
    pack_q4_k_scales(blk + 4, sc, mn);
    for (int g = 0; g < 4; g++)
        for (int i = 0; i < 32; i++)
            blk[16 + 32 * g + i] = (unsigned char)(q[64 * g + i] | (q[64 * g + 32 + i] << 4));
}

/* N rows of K/256 random Q4_K superblocks: every byte of the scales random,
 * so every 6-bit code and every high-bit pattern turns up. */
static void fill_q4_k(unsigned char *W, int N, int K)
{
    const size_t nb = (size_t)N * (size_t)(K / 256);
    for (size_t b = 0; b < nb; b++) {
        unsigned char *blk = W + b * 144;
        const uint16_t d16 = rand_scale(), m16 = rand_scale();
        memcpy(blk, &d16, 2);
        memcpy(blk + 2, &m16, 2);
        for (int i = 4; i < 144; i++) blk[i] = (unsigned char)(urand() >> 24);
    }
}

/* ---- Q6_K, written by an ENCODER ----------------------------------------
 *
 * Transcribed from the quantizer's side (quantize_row_q6_K_ref), which walks
 * the 256 codes in two halves and writes FOUR weights, 32 apart, per step:
 * two bytes of ql and one of qh. The readers are element-indexed (quant.c),
 * lane-wise (dequant.c) and SIMD (gemm.c), so none of them has this shape. */
static void put_q6_k_block(unsigned char *blk, uint16_t d16, const signed char sc[16],
                           const signed char q[256])                 /* -32 .. 31 */
{
    unsigned char L[256];
    for (int j = 0; j < 256; j++) L[j] = (unsigned char)(q[j] + 32);
    unsigned char *ql = blk, *qh = blk + 128;
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; l++) {
            const unsigned q1 = L[j + l], q2 = L[j + l + 32],
                           q3 = L[j + l + 64], q4 = L[j + l + 96];
            ql[l]      = (unsigned char)((q1 & 0xF) | ((q3 & 0xF) << 4));
            ql[l + 32] = (unsigned char)((q2 & 0xF) | ((q4 & 0xF) << 4));
            qh[l] = (unsigned char)((q1 >> 4) | ((q2 >> 4) << 2) |
                                    ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
        }
        ql += 64;
        qh += 32;
    }
    memcpy(blk + 192, sc, 16);
    memcpy(blk + 208, &d16, 2);
}

/* N rows of K/256 random Q6_K superblocks: every code and scale byte random. */
static void fill_q6_k(unsigned char *W, int N, int K)
{
    const size_t nb = (size_t)N * (size_t)(K / 256);
    for (size_t b = 0; b < nb; b++) {
        unsigned char *blk = W + b * 210;
        const uint16_t d16 = rand_scale();
        for (int i = 0; i < 208; i++) blk[i] = (unsigned char)(urand() >> 24);
        memcpy(blk + 208, &d16, 2);
    }
}

static void fill_blocks(unsigned char *W, ggml_type_t wt, int N, int K)
{
    if (wt == GGML_TYPE_Q8_0) fill_q8_0(W, N, K);
    if (wt == GGML_TYPE_Q4_K) fill_q4_k(W, N, K);
    if (wt == GGML_TYPE_Q6_K) fill_q6_k(W, N, K);
}

/* ---- the measurement, then the gate ----------------------------------- */

/* MEASURED on arm64 (Apple clang 21, -O2): worst |d| / sum|x*w| = 8.2e-8 over
 * the random Q8_0 shapes below (2318 of 2958 elements differ in their bits;
 * worst |d| 0.023 on sums of order 1e5), 2.9e-8 over its scale edges; Q4_K
 * 7.7e-8 and 2.7e-8; Q6_K 6.1e-8 and 2.8e-8; on real Q4_K blocks 4.2e-8 and
 * 3.4e-8, on real Q6_K blocks 4.7e-8 at worst. 0 under ASAN at
 * -O1, where nothing differs. The tolerance is ~10x. A wrong block, scale,
 * nibble or row is an error of order 1 on this scale, not of 1e-7. */
#define TOL_SUM_REL 8e-7

/* MEASURED on arm64: worst |d| / sum|x*w| of tc_linear_q against the
 * reference = 4.8e-7 over the Q8_0 shapes below (worst |d| 0.18, K = 4096)
 * and 1.1e-7 over its scale edges; Q4_K 4.6e-7 and 1.3e-7; Q6_K 4.4e-7 and
 * 7.6e-8; on real Q4_K blocks 3.4e-7 and 3.1e-7, real Q6_K 2.6e-7. The same at -O2 and under ASAN at -O1 — the
 * kernel's order is fixed by intrinsics, and the reference's fusion choice
 * is small beside the lane split. The tolerance is ~10x (12-13x of the
 * worst; one tolerance for every format, since the error is the order's,
 * not the format's). */
#define TOL_KERNEL 6e-6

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
static void gate_ref(tally_t *t, ggml_type_t wt, int M, int N, int K, bool with_bias)
{
    const size_t mark = arena_mark(&A);
    const size_t wbytes = (size_t)N * tc_quant_row_bytes(wt, K);
    unsigned char *wbuf = (unsigned char *)arena_alloc_or_die(&A, wbytes + 1, 64);
    unsigned char *W = wbuf + 1;                       /* misaligned */
    float *x  = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)K * 4 + 4, 64);
    float *wf = (float *)arena_alloc_or_die(&A, (size_t)N * (size_t)K * 4 + 4, 64);
    float *b  = (float *)arena_alloc_or_die(&A, (size_t)N * 4 + 4, 64);
    float *yr = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4 + 4, 64);
    float *yd = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4 + 4, 64);
    fill_blocks(W, wt, N, K);
    fill(x, (size_t)M * (size_t)K);
    fill(b, (size_t)N);

    CHECK(tc_ref_linear_q(yr, x, W, wt, with_bias ? b : NULL, M, N, K));
    CHECK(tc_dequant(wf, W, (size_t)N * (size_t)K, wt));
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

    CHECK_EQ_U(TC_Q4_K_QK, ggml_blck_size(GGML_TYPE_Q4_K));
    CHECK_EQ_U(TC_Q4_K_BYTES, ggml_type_size(GGML_TYPE_Q4_K));
    CHECK_EQ_U(TC_Q4_K_BYTES, 2 + 2 + 12 + 128);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q4_K, 256), 144);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q4_K, 4096), 16 * 144);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q4_K, 32), 0);     /* a Q8_0 row, */
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q4_K, 128), 0);    /* not a Q4_K one */
    CHECK(tc_quant_supported(GGML_TYPE_Q4_K));

    CHECK_EQ_U(TC_Q6_K_QK, ggml_blck_size(GGML_TYPE_Q6_K));
    CHECK_EQ_U(TC_Q6_K_BYTES, ggml_type_size(GGML_TYPE_Q6_K));
    CHECK_EQ_U(TC_Q6_K_BYTES, 128 + 64 + 16 + 2);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q6_K, 256), 210);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q6_K, 4096), 16 * 210);
    CHECK_EQ_U(tc_quant_row_bytes(GGML_TYPE_Q6_K, 128), 0);
    CHECK(tc_quant_supported(GGML_TYPE_Q6_K));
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

/* Every type without a kernel is refused by name, y untouched. Q5_K matters
 * most: Q6_K's nearest neighbour, one min and one bit away from it. */
static void section_unsupported(void)
{
    static const int types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_1, GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K, GGML_TYPE_Q5_K,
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
    CHECK(!tc_dequant(wf, W, 256, GGML_TYPE_Q5_K));
    CHECK(!tc_dequant(wf, W, 256, GGML_TYPE_Q4_0));
    printf("   %d types without a kernel refused, y untouched (Q5_K among them)\n",
           refused);
}

/* ==== Q4_K: the definition =============================================== */

/* The 6-bit unpacking against the encoder, on every code in every slot: 64
 * blocks, block b giving sub-block s the scale (b + 5s) % 64 and the min
 * (3b + 7s + 1) % 64, so each of the 64 codes lands in each of the 8 slots,
 * for both fields, with their high bits in every combination the packing
 * produces. */
static void section_q4_k_scales(void)
{
    int bad = 0;
    for (unsigned b = 0; b < 64; b++) {
        unsigned sc[8], mn[8];
        for (unsigned s = 0; s < 8; s++) {
            sc[s] = (b + 5 * s) % 64;
            mn[s] = (3 * b + 7 * s + 1) % 64;
        }
        unsigned char packed[12];
        pack_q4_k_scales(packed, sc, mn);
        for (unsigned s = 0; s < 8; s++) {
            unsigned gs, gm;
            tc_q4_k_scale_min(packed, s, &gs, &gm);
            if (gs != sc[s] || gm != mn[s]) bad++;
        }
    }
    CHECK(bad == 0);
    printf("   Q4_K 6-bit scales and mins          64 codes x 8 slots x 2 fields "
           "unpacked = encoded\n");
}

/* Known values through the dot product (x = identity), as for Q8_0: 4 rows of
 * two superblocks, d = 1 and dmin = 0.5 exactly (0x3C00, 0x3800), every scale
 * and min code once, and q = (7j + block) % 16 so every nibble value appears
 * in both halves of every byte. The expected weight is computed here. */
static void section_q4_k_known_values(void)
{
    enum { N = 4, K = 512 };
    unsigned char W[N * 2 * 144];
    unsigned char q[8][256];
    unsigned scs[8][8], mns[8][8];
    for (unsigned blk = 0; blk < 8; blk++) {
        for (unsigned s = 0; s < 8; s++) {
            scs[blk][s] = blk * 8 + s;                  /* 0 .. 63, once each */
            mns[blk][s] = (blk * 8 + s) * 5 % 64;       /* 5 is a unit mod 64 */
        }
        for (unsigned j = 0; j < 256; j++) q[blk][j] = (unsigned char)((7 * j + blk) % 16);
        put_q4_k_block(W + blk * 144, 0x3C00, 0x3800, scs[blk], mns[blk], q[blk]);
    }
    const size_t mark = arena_mark(&A);
    float *eye = (float *)arena_alloc_or_die(&A, (size_t)K * K * 4, 64);
    float *y   = (float *)arena_alloc_or_die(&A, (size_t)K * N * 4, 64);
    float *wf  = (float *)arena_alloc_or_die(&A, (size_t)N * K * 4, 64);
    memset(eye, 0, (size_t)K * K * 4);
    for (int k = 0; k < K; k++) eye[(size_t)k * K + (size_t)k] = 1.0f;
    CHECK(tc_ref_linear_q(y, eye, W, GGML_TYPE_Q4_K, NULL, K, N, K));
    CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q4_K));
    int bad_ref = 0, bad_deq = 0;
    for (unsigned n = 0; n < N; n++)
        for (unsigned k = 0; k < K; k++) {
            const unsigned blk = n * 2 + k / 256, j = k % 256;
            const unsigned s = (j / 64) * 2 + (j % 64 >= 32 ? 1 : 0);
            const float want = 1.0f * (float)scs[blk][s] * (float)q[blk][j]
                             - 0.5f * (float)mns[blk][s];
            if (y[(size_t)k * N + n] != want) bad_ref++;
            if (wf[(size_t)n * K + k] != want) bad_deq++;
        }
    CHECK(bad_ref == 0);
    CHECK(bad_deq == 0);
    arena_release(&A, mark);
    printf("   Q4_K known values, x = identity       %d weights decoded exactly "
           "(every code, every nibble)\n", N * K);
}

/* Scale edges for Q4_K: d and dmin each through +-0, the largest f16,
 * subnormals, Inf and NaN, with the largest codes (sc = m = 63, q = 15), and
 * the value checked against IEEE as well as between the two paths. */
static void section_q4_k_edges(tally_t *t)
{
    static const struct { uint16_t d, dmin; } cases[] = {
        { 0x0000, 0x0000 }, { 0x8000, 0x8000 }, { 0x7BFF, 0x7BFF },
        { 0x7BFF, 0x0000 }, { 0x0000, 0x7BFF }, { 0xFBFF, 0x7BFF },
        { 0x0001, 0x0001 }, { 0x03FF, 0x0400 }, { 0x7C00, 0x0000 },
        { 0x0000, 0x7C00 }, { 0x7E00, 0x3C00 }, { 0x3C00, 0x7E00 },
    };
    static const unsigned sc[8] = { 63, 0, 1, 62, 31, 32, 15, 48 };
    static const unsigned mn[8] = { 0, 63, 62, 1, 32, 31, 48, 63 };
    unsigned char q[256];
    for (int j = 0; j < 256; j++) q[j] = (unsigned char)(j % 16);
    enum { M = 3, N = 2, K = 512 };
    int value_bad = 0;
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        unsigned char W[N * 2 * 144];
        for (int b = 0; b < N * 2; b++)
            put_q4_k_block(W + b * 144, cases[c].d, cases[c].dmin, sc, mn, q);
        float x[M * K], wf[N * K], yr[M * N], yd[M * N];
        fill(x, M * K);
        CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q4_K, NULL, M, N, K));
        CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q4_K));
        tc_ref_linear(yd, x, wf, NULL, M, N, K);
        tally(t, yr, yd, x, wf, NULL, M, N, K);

        const float d = tc_f16_to_f32(cases[c].d), dm = tc_f16_to_f32(cases[c].dmin);
        for (int k = 0; k < 256; k++) {
            const int s = (k / 64) * 2 + (k % 64 >= 32 ? 1 : 0);
            const float want = d * (float)sc[s] * (float)q[k] - dm * (float)mn[s];
            const float got = wf[k];
            if (!(isnan(want) ? isnan(got) : memcmp(&got, &want, 4) == 0)) value_bad++;
        }
    }
    CHECK(value_bad == 0);
    /* the largest weight: 65504 * 63 * 15 - 0, still finite and exact */
    {
        unsigned char W[144];
        const unsigned s63[8] = { 63, 63, 63, 63, 63, 63, 63, 63 }, z[8] = { 0 };
        unsigned char q15[256];
        memset(q15, 15, sizeof q15);
        put_q4_k_block(W, 0x7BFF, 0x0000, s63, z, q15);
        float wf[256];
        CHECK(tc_dequant(wf, W, 256, GGML_TYPE_Q4_K));
        CHECK(wf[0] == 65504.0f * 63.0f * 15.0f && wf[255] == wf[0]);
    }
}

static void section_q4_k_shapes(void)
{
    unsigned char W[4 * 2 * 144];
    fill_q4_k(W, 4, 512);
    float x[4 * 512], b[4], y[64];
    fill(x, 4 * 512);
    fill(b, 4);
    /* whole Q8_0 blocks are not whole Q4_K superblocks: refused */
    static const int bad_k[] = { 32, 128, 255, 288, 300, 511 };
    for (size_t i = 0; i < sizeof bad_k / sizeof bad_k[0]; i++) {
        for (int e = 0; e < 64; e++) y[e] = -7.0f;
        CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q4_K, NULL, 2, 2, bad_k[i]));
        CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q4_K, NULL, 2, 2, bad_k[i], NULL, NULL));
        for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    }
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q4_K, NULL, -1, 2, 256));
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q4_K, b, 0, 4, 256));
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q4_K, b, 3, 4, 0));
    for (int m = 0; m < 3; m++)
        for (int n = 0; n < 4; n++) CHECK(y[m * 4 + n] == b[n]);
    float wf[512];
    CHECK(!tc_dequant(wf, W, 288, GGML_TYPE_Q4_K));
}

/* The Q4_K scale edges through both kernel paths, as section_kernel_edges does
 * for Q8_0: against the reference, and bit for bit against tc_linear on the
 * dequantized matrix wherever the result is finite. */
static void section_q4_k_kernel_edges(tally_t *t, size_t *structural_bad)
{
    static const struct { uint16_t d, dmin; } cases[] = {
        { 0x0000, 0x0000 }, { 0x8000, 0x8000 }, { 0x7BFF, 0x7BFF },
        { 0x7BFF, 0x0000 }, { 0x0000, 0x7BFF }, { 0xFBFF, 0x7BFF },
        { 0x0001, 0x0001 }, { 0x03FF, 0x0400 }, { 0x7C00, 0x0000 },
        { 0x0000, 0x7C00 }, { 0x7E00, 0x3C00 }, { 0x3C00, 0x7E00 },
    };
    static const unsigned sc[8] = { 63, 0, 1, 62, 31, 32, 15, 48 };
    static const unsigned mn[8] = { 0, 63, 62, 1, 32, 31, 48, 63 };
    unsigned char q[256];
    for (int j = 0; j < 256; j++) q[j] = (unsigned char)((j * 5) % 16);
    enum { N = 5, K = 512 };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
        for (int M = 1; M <= 5; M += 4) {                  /* GEMV, then panel */
            unsigned char W[N * 2 * 144];
            for (int b = 0; b < N * 2; b++)
                put_q4_k_block(W + b * 144, cases[c].d, cases[c].dmin, sc, mn, q);
            float x[5 * K], wf[N * K], yr[5 * N], yk[5 * N], yd[5 * N], scr[4 * K];
            fill(x, (size_t)M * K);
            CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q4_K, NULL, M, N, K));
            CHECK(tc_linear_q(yk, x, W, GGML_TYPE_Q4_K, NULL, M, N, K, scr, NULL));
            CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q4_K));
            tally(t, yk, yr, x, wf, NULL, M, N, K);
            tc_linear(yd, x, wf, NULL, M, N, K, NULL);
            for (int e = 0; e < M * N; e++)
                if (isfinite(yd[e]) && memcmp(&yk[e], &yd[e], 4) != 0) (*structural_bad)++;
        }
}

/* ==== Q6_K: the definition =============================================== */

/* quant.h's exactness claim, exhaustively over one binade: every 11-bit
 * significand of d, every int8 scale, every q. The products are formed in
 * fp32 in the readers' order and compared with the exact integer product; the
 * widest significand seen is the "23 of fp32's 24" quant.h states. (Another
 * exponent of d shifts the product and changes nothing else; f16 subnormals
 * have fewer bits, and the range 2^-24 .. 65504 * 2^12 is all normal fp32.) */
static void section_q6_k_exactness(void)
{
    size_t bad = 0;
    int widest = 0;
    for (int mant = 1024; mant < 2048; mant++) {
        const float d = (float)mant;
        for (int sc = -128; sc < 128; sc++) {
            const float d1 = d * (float)sc;
            for (int q = -32; q < 32; q++) {
                const int exact = mant * sc * q;            /* < 2^23 */
                const float w = d1 * (float)q;
                if ((double)w != (double)exact) bad++;
                unsigned u = (unsigned)(exact < 0 ? -exact : exact);
                if (u >> widest == 0) continue;             /* no wider than seen */
                while ((u & 1u) == 0) u >>= 1;
                while (u >> widest != 0) widest++;
            }
        }
    }
    CHECK(bad == 0);
    CHECK_EQ_U(widest, 23);
    printf("   Q6_K (d * sc) * q                   1024 x 256 x 64 products exact in "
           "fp32, widest %d bits\n", widest);
}

/* Known values through the dot product (x = identity): 8 rows of two
 * superblocks, d = 0.25 exactly on even rows and -0.25 on odd, each of the 256
 * scale codes once, and q = (5j + 7b) % 64 - 32 so every code reaches both
 * nibbles and all four bit pairs. The expected weight is computed here. */
static void section_q6_k_known_values(void)
{
    enum { N = 8, K = 512 };
    unsigned char W[N * 2 * 210];
    signed char q[N * 2][256], sc[N * 2][16];
    for (int b = 0; b < N * 2; b++) {
        for (int s = 0; s < 16; s++) sc[b][s] = (signed char)(b * 16 + s - 128);
        for (int j = 0; j < 256; j++) q[b][j] = (signed char)((5 * j + 7 * b) % 64 - 32);
        put_q6_k_block(W + b * 210, (b / 2) % 2 ? 0xB400 : 0x3400, sc[b], q[b]);
    }
    const size_t mark = arena_mark(&A);
    float *eye = (float *)arena_alloc_or_die(&A, (size_t)K * K * 4, 64);
    float *y   = (float *)arena_alloc_or_die(&A, (size_t)K * N * 4, 64);
    float *wf  = (float *)arena_alloc_or_die(&A, (size_t)N * K * 4, 64);
    memset(eye, 0, (size_t)K * K * 4);
    for (int k = 0; k < K; k++) eye[(size_t)k * K + (size_t)k] = 1.0f;
    CHECK(tc_ref_linear_q(y, eye, W, GGML_TYPE_Q6_K, NULL, K, N, K));
    CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q6_K));
    int bad_ref = 0, bad_deq = 0;
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) {
            const int b = n * 2 + k / 256, j = k % 256;
            const float want = (n % 2 ? -0.25f : 0.25f) * (float)(sc[b][j / 16] * q[b][j]);
            if (y[(size_t)k * N + (size_t)n] != want) bad_ref++;
            if (wf[(size_t)n * K + (size_t)k] != want) bad_deq++;
        }
    CHECK(bad_ref == 0);
    CHECK(bad_deq == 0);
    arena_release(&A, mark);
    printf("   Q6_K known values, x = identity       %d weights decoded exactly "
           "(every scale code, every q)\n", N * K);
}

/* Scale edges for Q6_K: d through +-0, the largest f16, subnormals, Inf and
 * NaN, under the extreme codes; values checked against IEEE as well. */
static const uint16_t Q6_EDGE_D[] = {
    0x0000, 0x8000, 0x7BFF, 0xFBFF, 0x0001, 0x03FF, 0x0400, 0x7C00, 0x7E00,
};
#define N_Q6_EDGE_D (sizeof Q6_EDGE_D / sizeof Q6_EDGE_D[0])
static const signed char Q6_EDGE_SC[16] = {
    -128, 127, 0, 1, -1, 64, -64, 100, -127, 126, 0, 2, -2, 63, -33, 7,
};

static void section_q6_k_edges(tally_t *t)
{
    signed char q[256];
    for (int j = 0; j < 256; j++) q[j] = (signed char)((j * 5) % 64 - 32);
    enum { M = 3, N = 2, K = 512 };
    int value_bad = 0;
    for (size_t c = 0; c < N_Q6_EDGE_D; c++) {
        unsigned char W[N * 2 * 210];
        for (int b = 0; b < N * 2; b++)
            put_q6_k_block(W + b * 210, Q6_EDGE_D[c], Q6_EDGE_SC, q);
        float x[M * K], wf[N * K], yr[M * N], yd[M * N];
        fill(x, M * K);
        CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q6_K, NULL, M, N, K));
        CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q6_K));
        tc_ref_linear(yd, x, wf, NULL, M, N, K);
        tally(t, yr, yd, x, wf, NULL, M, N, K);
        const float d = tc_f16_to_f32(Q6_EDGE_D[c]);
        for (int k = 0; k < 256; k++) {
            const float want = d * (float)Q6_EDGE_SC[k / 16] * (float)q[k];
            const float got = wf[k];
            if (!(isnan(want) ? isnan(got) : memcmp(&got, &want, 4) == 0)) value_bad++;
        }
    }
    CHECK(value_bad == 0);
    /* the largest weight, 65504 * -128 * -32: finite and exact */
    {
        unsigned char W[210];
        signed char s128[16], q32[256];
        memset(s128, -128, sizeof s128);
        memset(q32, -32, sizeof q32);
        put_q6_k_block(W, 0x7BFF, s128, q32);
        float wf[256];
        CHECK(tc_dequant(wf, W, 256, GGML_TYPE_Q6_K));
        CHECK(wf[0] == 268304384.0f && wf[255] == wf[0]);
    }
}

static void section_q6_k_shapes(void)
{
    unsigned char W[4 * 2 * 210];
    fill_q6_k(W, 4, 512);
    float x[4 * 512], b[4], y[64];
    fill(x, 4 * 512);
    fill(b, 4);
    /* whole 16-weight sub-blocks, and whole Q8_0 blocks, are not whole Q6_K
     * superblocks: refused by the definition and the kernel alike */
    static const int bad_k[] = { 16, 32, 128, 255, 288, 300, 511 };
    for (size_t i = 0; i < sizeof bad_k / sizeof bad_k[0]; i++) {
        for (int e = 0; e < 64; e++) y[e] = -7.0f;
        CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, NULL, 2, 2, bad_k[i]));
        CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q6_K, NULL, 2, 2, bad_k[i], NULL, NULL));
        for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    }
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, NULL, -1, 2, 256));
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, NULL, 2, -1, 256));
    CHECK(!tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, NULL, 2, 2, -256));
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, b, 0, 4, 256));
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, b, 4, 0, 256));
    for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    CHECK(tc_ref_linear_q(y, x, W, GGML_TYPE_Q6_K, b, 3, 4, 0));
    for (int m = 0; m < 3; m++)
        for (int n = 0; n < 4; n++) CHECK(y[m * 4 + n] == b[n]);
    float wf[512];
    CHECK(!tc_dequant(wf, W, 288, GGML_TYPE_Q6_K));
}

/* The Q6_K scale edges through both kernel paths, as for Q4_K. */
static void section_q6_k_kernel_edges(tally_t *t, size_t *structural_bad)
{
    signed char q[256];
    for (int j = 0; j < 256; j++) q[j] = (signed char)((j * 11) % 64 - 32);
    enum { N = 5, K = 512 };
    for (size_t c = 0; c < N_Q6_EDGE_D; c++)
        for (int M = 1; M <= 5; M += 4) {                  /* GEMV, then panel */
            unsigned char W[N * 2 * 210];
            for (int b = 0; b < N * 2; b++)
                put_q6_k_block(W + b * 210, Q6_EDGE_D[c], Q6_EDGE_SC, q);
            float x[5 * K], wf[N * K], yr[5 * N], yk[5 * N], yd[5 * N], scr[4 * K];
            fill(x, (size_t)M * K);
            CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q6_K, NULL, M, N, K));
            CHECK(tc_linear_q(yk, x, W, GGML_TYPE_Q6_K, NULL, M, N, K, scr, NULL));
            CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q6_K));
            tally(t, yk, yr, x, wf, NULL, M, N, K);
            tc_linear(yd, x, wf, NULL, M, N, K, NULL);
            for (int e = 0; e < M * N; e++)
                if (isfinite(yd[e]) && memcmp(&yk[e], &yd[e], 4) != 0) (*structural_bad)++;
        }
}

/* ---- real data: Q4_K and Q6_K tensors from a real GGUF ------------------------------
 *
 * Opt-in, because the file is gigabytes and not in the repository:
 *   TC_REAL_GGUF=/path/to/llama-Q4_K_M.gguf ./build/test_quant
 * It is read-only and mapped; only the tensors named are touched. What it
 * shows that synthetic blocks cannot: the decoder on blocks a real quantizer
 * wrote, whose scale codes have the structure that quantizer gives them —
 * ggml stores d = max(sub-block scale) / 63, so without an importance matrix
 * the largest of a superblock's eight 6-bit scale codes is 63. A misread of
 * the packing breaks that statistic outright. */
static void fingerprint_q4_k(const unsigned char *p, size_t nsb)
{
    size_t top_sc = 0, top_m = 0, zero_m = 0;
    for (size_t b = 0; b < nsb; b++, p += 144) {
        unsigned msc = 0, mm = 0;
        for (unsigned s = 0; s < 8; s++) {
            unsigned sc, m;
            tc_q4_k_scale_min(p + 4, s, &sc, &m);
            if (sc > msc) msc = sc;
            if (m > mm) mm = m;
        }
        top_sc += msc == 63;
        top_m += mm == 63;
        zero_m += mm == 0;
    }
    printf("        %zu superblocks: max scale code 63 in %zu (%.1f%%), "
           "max min code 63 in %zu, all mins 0 in %zu\n",
           nsb, top_sc, 100.0 * (double)top_sc / (double)nsb, top_m, zero_m);
    /* MEASURED on Llama-3.1-8B-Instruct Q4_K_M (the Ollama blob): 100% for
     * both fields in both tensors. A wrong unpacking of the high bits would
     * put the top code at 63 in ~12% of superblocks (1 - (63/64)^8 for codes
     * that look random); 99% separates the two with room for a file whose
     * quantizer used an importance matrix on a few blocks. */
    CHECK(top_sc * 100 >= nsb * 99);
    CHECK(top_m * 100 >= nsb * 99);
}

/* Q6_K's fingerprint has two parts. ggml divides the 16 sub-block scales by
 * -128 / (the one of largest magnitude), so every superblock holds the code
 * -128 (random bytes: 6%). And it signs each sub-block's scale so that its
 * largest-magnitude weight lands at the NEGATIVE end of q, about -32 — which
 * holds only if the 16 codes read as one sub-block really are one, low nibble
 * and top bits alike. The codes come from the reference reader: q = w / (d*sc),
 * exact, since w is. MEASURED on the same file: 100% and 100% in the first
 * 16,384 to 40,000 superblocks of blk.0's attn_v and ffn_down and of output; four plausible misreadings (Q4_K's nibble pairing, bit
 * pairs shared by neighbours, bit pairs reversed, nibbles swapped) give
 * 74-90% on the second. */
static void fingerprint_q6_k(const unsigned char *p, const float *wf, size_t nsb)
{
    size_t top = 0, subs = 0, neg = 0;
    for (size_t b = 0; b < nsb; b++, p += 210) {
        uint16_t h;
        memcpy(&h, p + 208, sizeof h);
        const float d = tc_f16_to_f32(h);
        bool has = false;
        for (size_t s = 0; s < 16; s++) {
            const int sc = ((const signed char *)(p + 192))[s];
            has = has || sc == -128;
            if (sc == 0 || d == 0.0f) continue;
            float lo = 0.0f, hi = 0.0f;
            for (size_t j = 0; j < 16; j++) {
                const float q = wf[b * 256 + s * 16 + j] / (d * (float)sc);
                if (q < lo) lo = q;
                if (q > hi) hi = q;
            }
            subs++;
            neg += -lo >= hi && lo <= -29.0f;
        }
        top += has;
    }
    printf("        %zu superblocks: a scale code of -128 in %zu (%.1f%%); of %zu "
           "sub-blocks, extreme q in [-32,-29] in %zu (%.2f%%)\n",
           nsb, top, 100.0 * (double)top / (double)nsb, subs, neg,
           100.0 * (double)neg / (double)subs);
    CHECK(top * 100 >= nsb * 99);
    CHECK(neg * 100 >= subs * 99);
}

static void real_tensor(const gguf_t *g, const char *name, int rows, ggml_type_t wt)
{
    const gguf_tensor_t *t = gguf_tensor(g, name);
    CHECK(t != NULL);
    if (t == NULL) return;
    CHECK(t->type == wt);
    if (t->type != wt) return;
    const int K = (int)t->dims[0];
    const int N = rows < (int)t->dims[1] ? rows : (int)t->dims[1];
    const size_t rb = tc_quant_row_bytes(wt, K);
    CHECK(rb != 0);
    const size_t mark = arena_mark(&A);
    const size_t nw = (size_t)N * (size_t)K;
    float *wf = (float *)arena_alloc_or_die(&A, nw * 4, 64);
    CHECK(tc_dequant(wf, t->data, nw, wt));

    /* the weights: finite, and their spread */
    size_t nonfinite = 0;
    double sum = 0.0, sum2 = 0.0, amax = 0.0;
    for (size_t i = 0; i < nw; i++) {
        if (!isfinite(wf[i])) { nonfinite++; continue; }
        sum += (double)wf[i];
        sum2 += (double)wf[i] * (double)wf[i];
        if (fabs((double)wf[i]) > amax) amax = fabs((double)wf[i]);
    }
    CHECK(nonfinite == 0);
    const double mean = sum / (double)nw, sd = sqrt(sum2 / (double)nw - mean * mean);

    /* the reference on those blocks, against dequantize + tc_ref_linear */
    enum { M = 2 };
    float *x  = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)K * 4, 64);
    float *yr = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4, 64);
    float *yd = (float *)arena_alloc_or_die(&A, (size_t)M * (size_t)N * 4, 64);
    fill(x, (size_t)M * (size_t)K);
    CHECK(tc_ref_linear_q(yr, x, t->data, wt, NULL, M, N, K));
    tc_ref_linear(yd, x, wf, NULL, M, N, K);
    tally_t tr = { 0, 0, 0, 0.0, 0.0, 0 };
    tally(&tr, yr, yd, x, wf, NULL, M, N, K);
    CHECK(tr.worst_rel <= TOL_SUM_REL && tr.nonfinite_bad == 0);

    printf("   real %s %s [%d of %llu rows x %d]: mean %+.2e sd %.4f max|w| %.3f\n",
           ggml_type_name(wt), name, N, (unsigned long long)t->dims[1], K, mean, sd, amax);
    /* the quantizer's fingerprint on the codes */
    if (wt == GGML_TYPE_Q4_K)
        fingerprint_q4_k((const unsigned char *)t->data, nw / 256);
    else
        fingerprint_q6_k((const unsigned char *)t->data, wf, nw / 256);
    printf("        ref vs dequant+ref_linear: |d|/sum|xw| %.2g  [tol %.0g]\n",
           tr.worst_rel, TOL_SUM_REL);
    /* the kernel on the same real blocks, both paths: a GEMV (M = 2, straight
     * off the blocks) and the panel path (M = 5), against the reference, and
     * bit for bit against tc_linear on the dequantized rows */
    {
        enum { MP = 5 };
        float *xp = (float *)arena_alloc_or_die(&A, (size_t)MP * (size_t)K * 4, 64);
        float *y1 = (float *)arena_alloc_or_die(&A, (size_t)MP * (size_t)N * 4, 64);
        float *y2 = (float *)arena_alloc_or_die(&A, (size_t)MP * (size_t)N * 4, 64);
        float *y3 = (float *)arena_alloc_or_die(&A, (size_t)MP * (size_t)N * 4, 64);
        const size_t sfl = tc_linear_q_scratch_floats(MP, K, POOL_SIZES[N_POOLS - 1]);
        float *scr = (float *)arena_alloc_or_die(&A, sfl * 4, 64);
        fill(xp, (size_t)MP * (size_t)K);
        tally_t tk = { 0, 0, 0, 0.0, 0.0, 0 };
        size_t sbad = 0;
        for (int mm = 2; mm <= MP; mm += 3) {
            CHECK(tc_linear_q(y1, xp, t->data, wt, NULL, mm, N, K, scr,
                              POOLS[N_POOLS - 1]));
            CHECK(tc_ref_linear_q(y2, xp, t->data, wt, NULL, mm, N, K));
            tally(&tk, y1, y2, xp, wf, NULL, mm, N, K);
            tc_linear(y3, xp, wf, NULL, mm, N, K, NULL);
            if (memcmp(y1, y3, (size_t)mm * (size_t)N * 4) != 0) sbad++;
        }
        CHECK(tk.worst_rel <= TOL_KERNEL && tk.nonfinite_bad == 0);
        CHECK(sbad == 0);
        printf("        tc_linear_q (GEMV and panel, 8 threads) vs ref: |d|/sum|xw| %.2g"
               "  [tol %.0g]; = tc_linear(dequant) %s\n",
               tk.worst_rel, TOL_KERNEL, sbad ? "NO" : "bit for bit");
    }
    arena_release(&A, mark);
}

/* Every Q6_K tensor's size, as the program that WROTE the file laid it out:
 * the distance to the next tensor's offset. Independent of this engine's type
 * table, which says 210 bytes a superblock. */
static void real_q6_k_sizes(const gguf_t *g)
{
    int seen = 0, good = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor_t *t = &g->tensors[i];
        if (t->type != GGML_TYPE_Q6_K) continue;
        seen++;
        uint64_t next = g->data_size;
        for (uint64_t k = 0; k < g->n_tensors; k++)
            if (g->tensors[k].offset > t->offset && g->tensors[k].offset < next)
                next = g->tensors[k].offset;
        const uint64_t al = g->alignment, want = t->n_elem / 256 * TC_Q6_K_BYTES;
        good += next - t->offset == (want + al - 1) / al * al;
    }
    CHECK(seen > 0);
    CHECK(seen == good);
    printf("   real file: %d of %d Q6_K tensors span exactly blocks x 210 bytes "
           "(padded) to the next offset\n", good, seen);
}

static double corr(const double *a, const double *b, size_t n)
{
    double ma = 0.0, mb = 0.0, ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= (double)n;
    mb /= (double)n;
    for (size_t i = 0; i < n; i++) {
        ab += (a[i] - ma) * (b[i] - mb);
        aa += (a[i] - ma) * (a[i] - ma);
        bb += (b[i] - mb) * (b[i] - mb);
    }
    return ab / sqrt(aa * bb);
}

/* The ORDER of a Q6_K row, which the fingerprint cannot see (a reader that
 * permuted whole sub-blocks, or lanes within one, would keep it). attn_v
 * (Q6_K) and attn_q (Q4_K) of one layer read the same 4096 input features, so
 * the per-column RMS of the two matrices is related column by column; permute
 * one and the relation is gone. Likewise the size of the scale the file gives
 * sub-block s, against the largest |w| of attn_q in the same 16 columns.
 * MEASURED on Llama-3.1-8B-Instruct Q4_K_M, layer 10: |r| = 0.69 for the
 * columns (0.39 with parts 1 and 2 exchanged, 0.01 or less for the other
 * permutations), 0.55 for the scales (0.13 or less permuted). The gate asks for
 * a margin of 0.15. */
static void real_q6_k_order(const gguf_t *g)
{
    enum { L = 1024, K = 4096, SB = K / 16 };
    const gguf_tensor_t *v = gguf_tensor(g, "blk.10.attn_v.weight");
    const gguf_tensor_t *q = gguf_tensor(g, "blk.10.attn_q.weight");
    CHECK(v != NULL && q != NULL);
    if (v == NULL || q == NULL) return;
    const bool shaped = v->type == GGML_TYPE_Q6_K && q->type == GGML_TYPE_Q4_K &&
                        v->dims[0] == K && q->dims[0] == K &&
                        v->dims[1] >= L && q->dims[1] >= L;
    CHECK(shaped);
    if (!shaped) return;
    const size_t mark = arena_mark(&A);
    float  *w  = (float *)arena_alloc_or_die(&A, (size_t)L * K * sizeof(float), 64);
    double *cv = (double *)arena_alloc_or_die(&A, K * sizeof(double), 64);
    double *cq = (double *)arena_alloc_or_die(&A, K * sizeof(double), 64);
    double *cp = (double *)arena_alloc_or_die(&A, K * sizeof(double), 64);
    double sv[SB], sq[SB], sp[SB];
    memset(cv, 0, K * sizeof(double));
    memset(cq, 0, K * sizeof(double));
    memset(sv, 0, sizeof sv);
    memset(sq, 0, sizeof sq);

    CHECK(tc_dequant(w, v->data, (size_t)L * K, GGML_TYPE_Q6_K));
    for (size_t r = 0; r < L; r++)
        for (size_t k = 0; k < K; k++) cv[k] += (double)w[r * K + k] * (double)w[r * K + k];
    CHECK(tc_dequant(w, q->data, (size_t)L * K, GGML_TYPE_Q4_K));
    for (size_t r = 0; r < L; r++)
        for (size_t s = 0; s < SB; s++) {
            double m = 0.0;
            for (size_t j = 0; j < 16; j++) {
                const double e = fabs((double)w[r * K + s * 16 + j]);
                cq[s * 16 + j] += e * e;
                if (e > m) m = e;
            }
            sq[s] += m;
        }
    const unsigned char *p = (const unsigned char *)v->data;
    for (size_t r = 0; r < L; r++)
        for (size_t b = 0; b < K / 256; b++, p += TC_Q6_K_BYTES) {
            uint16_t h;
            memcpy(&h, p + 208, sizeof h);
            const double d = fabs((double)tc_f16_to_f32(h));
            for (size_t s = 0; s < 16; s++)
                sv[b * 16 + s] += d * fabs((double)((const signed char *)(p + 192))[s]);
        }
    for (size_t k = 0; k < K; k++) { cv[k] = log(cv[k]); cq[k] = log(cq[k]); }
    for (size_t s = 0; s < SB; s++) { sv[s] = log(sv[s]); sq[s] = log(sq[s]); }

    const double rc = fabs(corr(cv, cq, K)), rs = fabs(corr(sv, sq, SB));
    double pc = 0.0, ps = 0.0;
    static const size_t flips[] = { 1, 2, 4, 8, 16, 128 };         /* index ^ flip */
    for (size_t f = 0; f < sizeof flips / sizeof flips[0]; f++) {
        for (size_t k = 0; k < K; k++) cp[k] = cv[k ^ flips[f]];
        pc = fmax(pc, fabs(corr(cp, cq, K)));
    }
    for (size_t k = 0; k < K; k++) {                               /* parts 1, 2 */
        const size_t part = (k >> 5) & 3, to = part == 1 ? 2 : part == 2 ? 1 : part;
        cp[k] = cv[(k & ~(size_t)96) | (to << 5)];
    }
    pc = fmax(pc, fabs(corr(cp, cq, K)));
    for (size_t f = 0; f < 4; f++) {
        for (size_t s = 0; s < SB; s++) sp[s] = sv[s ^ flips[f]];
        ps = fmax(ps, fabs(corr(sp, sq, SB)));
    }
    CHECK(rc > pc + 0.15);
    CHECK(rs > ps + 0.15);
    printf("   real Q6_K order, blk.10 attn_v against attn_q (Q4_K): column RMS |r| %.2f "
           "(best permutation %.2f), scales |r| %.2f (%.2f)\n", rc, pc, rs, ps);
    arena_release(&A, mark);
}

static void section_real_file(void)
{
    const char *path = getenv("TC_REAL_GGUF");
    if (path == NULL || *path == '\0') {
        printf("   real-file check SKIPPED: set TC_REAL_GGUF to a Q4_K_M GGUF to run it\n");
        return;
    }
    seed_rng();
    gguf_t g;
    const size_t mark = arena_mark(&A);
    const bool opened = gguf_open(&g, path, &A);
    CHECK(opened);                                   /* asked for, so required */
    if (!opened) {
        fprintf(stderr, "  TC_REAL_GGUF: %s\n", g.err);
        arena_release(&A, mark);
        return;
    }
    real_tensor(&g, "blk.0.attn_k.weight", 1024, GGML_TYPE_Q4_K);
    real_tensor(&g, "blk.0.attn_q.weight", 512, GGML_TYPE_Q4_K);
    real_tensor(&g, "blk.0.attn_v.weight", 1024, GGML_TYPE_Q6_K);
    real_tensor(&g, "blk.0.ffn_down.weight", 256, GGML_TYPE_Q6_K);   /* K = 14336 */
    real_tensor(&g, "output.weight", 512, GGML_TYPE_Q6_K);
    real_q6_k_sizes(&g);
    real_q6_k_order(&g);
    gguf_close(&g);
    arena_release(&A, mark);
}

/* ==== the optimized kernel: tc_linear_q (gemm.h) ==========================
 *
 * Three gates, in order of importance:
 *
 *   against tc_ref_linear_q, the definition — a tolerance on the same
 *   |d| / sum|x*w| scale as above, because the kernel adds in the fp32 GEMM's
 *   lane-split order and the reference sequentially;
 *
 *   against tc_linear on the dequantized matrix — memcmp. Not a substitute for
 *   the first gate (that would be checking one fast kernel against another);
 *   it pins a structural claim gemm.h makes: decoding in place changed no
 *   weight and no order, so the only difference from the fp32 kernel is where
 *   the weights came from;
 *
 *   on pools of 1, 2, 3, 4 and 8 — memcmp against no pool, outputs poisoned
 *   first, and a canary past each pool's scratch. */



typedef struct { size_t structural_bad, pool_bad, canary_bad, runs; } kstats_t;

#define CANARY 16
static const float CANARY_VAL = -31337.25f;

static float *scratch_with_canary(size_t floats)
{
    float *s = (float *)arena_alloc_or_die(&A, (floats + CANARY) * sizeof(float), 64);
    for (size_t i = 0; i < floats + CANARY; i++) s[i] = CANARY_VAL;
    return s;
}
static bool canary_ok(const float *s, size_t floats)
{
    for (size_t i = floats; i < floats + CANARY; i++)
        if (s[i] != CANARY_VAL) return false;
    return true;
}

static void gate_kernel(tally_t *t, kstats_t *ks, ggml_type_t wt,
                        int M, int N, int K, bool with_bias)
{
    const size_t mark = arena_mark(&A);
    const size_t MK = (size_t)M * (size_t)K, NK = (size_t)N * (size_t)K,
                 MN = (size_t)M * (size_t)N;
    const size_t wbytes = (size_t)N * tc_quant_row_bytes(wt, K);
    unsigned char *W = (unsigned char *)arena_alloc_or_die(&A, wbytes + 1, 64) + 1;
    float *x  = (float *)arena_alloc_or_die(&A, MK * 4 + 4, 64);
    float *wf = (float *)arena_alloc_or_die(&A, NK * 4 + 4, 64);
    float *b  = (float *)arena_alloc_or_die(&A, (size_t)N * 4 + 4, 64);
    float *yr = (float *)arena_alloc_or_die(&A, MN * 4 + 4, 64);
    float *yk = (float *)arena_alloc_or_die(&A, MN * 4 + 4, 64);
    float *yd = (float *)arena_alloc_or_die(&A, MN * 4 + 4, 64);
    float *yp = (float *)arena_alloc_or_die(&A, MN * 4 + 4, 64);
    fill_blocks(W, wt, N, K);
    fill(x, MK);
    fill(b, (size_t)N);
    const float *bias = with_bias ? b : NULL;

    CHECK(tc_ref_linear_q(yr, x, W, wt, bias, M, N, K));
    const size_t s1 = tc_linear_q_scratch_floats(M, K, 1);
    float *sc = scratch_with_canary(s1);
    CHECK(tc_linear_q(yk, x, W, wt, bias, M, N, K, s1 ? sc : NULL, NULL));
    CHECK(tc_dequant(wf, W, NK, wt));
    tally(t, yk, yr, x, wf, bias, M, N, K);

    tc_linear(yd, x, wf, bias, M, N, K, NULL);
    if (memcmp(yk, yd, MN * 4) != 0) ks->structural_bad++;
    if (!canary_ok(sc, s1)) ks->canary_bad++;

    for (int pi = 0; pi < N_POOLS; pi++) {
        const size_t sp = tc_linear_q_scratch_floats(M, K, POOL_SIZES[pi]);
        float *scp = scratch_with_canary(sp);
        for (size_t e = 0; e < MN; e++) yp[e] = -12345.0f;
        CHECK(tc_linear_q(yp, x, W, wt, bias, M, N, K, sp ? scp : NULL, POOLS[pi]));
        if (memcmp(yk, yp, MN * 4) != 0) ks->pool_bad++;
        if (!canary_ok(scp, sp)) ks->canary_bad++;
    }
    ks->runs++;
    arena_release(&A, mark);
}

static void report_kstats(const char *what, const kstats_t *ks)
{
    CHECK(ks->structural_bad == 0);
    CHECK(ks->pool_bad == 0);
    CHECK(ks->canary_bad == 0);
    printf("   %-30s %zu runs: bits = tc_linear(dequant) %s, same bits on "
           "pools of 1,2,3,4,8 %s, canaries %s\n", what, ks->runs,
           ks->structural_bad ? "NO" : "yes", ks->pool_bad ? "NO" : "yes",
           ks->canary_bad ? "HIT" : "intact");
}

/* Every path in the kernel: GEMV panels (M < 4) in chunks of 8 panels with a
 * partial last chunk (N = 110: 27 panels), the 4x4 tile and its m tails
 * (M >= 4), N tails of 1..3 (tail chunk alone when N < 4), one block and a
 * Llama-width row, and the ViT's 257 rows in miniature. Q4_K's K is in whole
 * superblocks, so it has its own list of the same paths. */
typedef struct { int M, N, K; } shape_t;
static const shape_t KSHAPES_Q8_0[] = {
    { 1, 1, 32 },    { 1, 3, 64 },    { 2, 5, 96 },    { 3, 7, 160 },
    { 1, 110, 256 }, { 1, 64, 4096 }, { 4, 4, 32 },    { 5, 9, 256 },
    { 6, 2, 64 },    { 8, 36, 1024 }, { 17, 67, 256 }, { 257, 12, 1024 },
};
static const shape_t KSHAPES_Q4_K[] = {
    { 1, 1, 256 },   { 1, 3, 512 },   { 2, 5, 768 },   { 3, 7, 256 },
    { 1, 110, 256 }, { 1, 64, 4096 }, { 4, 4, 256 },   { 5, 9, 256 },
    { 6, 2, 512 },   { 8, 36, 1024 }, { 17, 67, 256 }, { 257, 12, 1024 },
};

static void section_kernel(ggml_type_t wt, const char *name,
                           const shape_t *shapes, size_t n_shapes)
{
    tally_t t = { 0, 0, 0, 0.0, 0.0, 0 };
    kstats_t ks = { 0, 0, 0, 0 };
    for (size_t i = 0; i < n_shapes; i++) {
        gate_kernel(&t, &ks, wt, shapes[i].M, shapes[i].N, shapes[i].K, false);
        gate_kernel(&t, &ks, wt, shapes[i].M, shapes[i].N, shapes[i].K, true);
    }
    char what[64];
    snprintf(what, sizeof what, "%s tc_linear_q vs ref", name);
    report(what, &t, TOL_KERNEL);
    snprintf(what, sizeof what, "%s tc_linear_q", name);
    report_kstats(what, &ks);
}

/* The kernel refuses what the reference refuses, plus a missing scratch when
 * the shape needs one; it accepts NULL scratch for a GEMV. */
static void section_kernel_contract(void)
{
    unsigned char W[8 * 4 * 34];
    fill_q8_0(W, 8, 128);
    float x[8 * 128], b[8], y[64], yr[64];
    fill(x, 8 * 128);
    fill(b, 8);
    float sc[4 * 128];

    for (int e = 0; e < 64; e++) y[e] = -7.0f;
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q5_K, NULL, 1, 2, 256, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q4_0, NULL, 1, 2, 64, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_F32, NULL, 1, 2, 64, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 2, 2, 48, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, -1, 2, 32, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 2, -1, 32, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 2, 2, -32, NULL, NULL));
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 4, 2, 32, NULL, NULL));  /* needs scratch */
    CHECK(!tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 4, 2, 32, NULL, POOLS[N_POOLS - 1]));
    for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    CHECK_EQ_U(tc_linear_q_scratch_floats(3, 1024, 8), 0);
    CHECK_EQ_U(tc_linear_q_scratch_floats(4, 1024, 8), 4u * 1024u * 8u);
    CHECK_EQ_U(tc_linear_q_scratch_floats(4, 0, 8), 0);
    CHECK_EQ_U(tc_linear_q_scratch_floats(4, 1024, 0), 0);
    /* M < 4 needs none: NULL is accepted and the result is the gated one */
    CHECK(tc_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 3, 8, 128, NULL, POOLS[N_POOLS - 1]));
    CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q8_0, b, 3, 8, 128));
    {
        float wf[8 * 128];
        CHECK(tc_dequant(wf, W, 8 * 128, GGML_TYPE_Q8_0));
        tally_t t = { 0, 0, 0, 0.0, 0.0, 0 };
        tally(&t, y, yr, x, wf, b, 3, 8, 128);
        CHECK(t.worst_rel <= TOL_KERNEL && t.nonfinite_bad == 0);
    }
    /* M = 0, N = 0: nothing written; K = 0: the bias, or zero */
    for (int e = 0; e < 64; e++) y[e] = -7.0f;
    CHECK(tc_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 0, 4, 32, sc, NULL));
    CHECK(tc_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 4, 0, 32, sc, POOLS[1]));
    for (int e = 0; e < 64; e++) CHECK(y[e] == -7.0f);
    CHECK(tc_linear_q(y, x, W, GGML_TYPE_Q8_0, b, 5, 4, 0, NULL, POOLS[2]));
    for (int m = 0; m < 5; m++)
        for (int n = 0; n < 4; n++) CHECK(y[m * 4 + n] == b[n]);
    CHECK(tc_linear_q(y, x, W, GGML_TYPE_Q8_0, NULL, 5, 4, 0, NULL, NULL));
    for (int e = 0; e < 20; e++) CHECK(y[e] == 0.0f);
}

/* The scale edges again, through both kernel paths (GEMV and panel): against
 * the reference on the usual scale, non-finite only as non-finite. */
static void section_kernel_edges(tally_t *t)
{
    static const uint16_t scales[] = {
        0x0000, 0x8000, 0x7BFF, 0xFBFF, 0x0001, 0x03FF, 0x0400, 0x7C00, 0x7E00,
    };
    enum { N = 5, K = 64 };
    signed char q[32];
    for (int j = 0; j < 32; j++) q[j] = (signed char)(j % 2 ? 127 - j : -128 + j);
    q[5] = 0;
    for (size_t c = 0; c < sizeof scales / sizeof scales[0]; c++)
        for (int M = 1; M <= 5; M += 4) {                  /* GEMV, then panel */
            unsigned char W[N * 2 * 34];
            for (int blk = 0; blk < N * 2; blk++) put_q8_0_block(W + blk * 34, scales[c], q);
            float x[5 * K], wf[N * K], yr[5 * N], yk[5 * N], sc[4 * K];
            fill(x, (size_t)M * K);
            CHECK(tc_ref_linear_q(yr, x, W, GGML_TYPE_Q8_0, NULL, M, N, K));
            CHECK(tc_linear_q(yk, x, W, GGML_TYPE_Q8_0, NULL, M, N, K, sc, NULL));
            CHECK(tc_dequant(wf, W, (size_t)N * K, GGML_TYPE_Q8_0));
            tally(t, yk, yr, x, wf, NULL, M, N, K);
        }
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
    seed_rng();
    tally_t tq = { 0, 0, 0, 0.0, 0.0, 0 };
    static const struct { int M, N, K; } shapes[] = {
        { 1, 1, 32 },   { 1, 7, 64 },    { 2, 3, 96 },    { 3, 5, 160 },
        { 4, 4, 32 },   { 5, 9, 256 },   { 1, 64, 1024 }, { 2, 3, 4096 },
        { 7, 33, 128 }, { 17, 64, 1024 },
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        gate_ref(&tq, GGML_TYPE_Q8_0, shapes[i].M, shapes[i].N, shapes[i].K, false);
        gate_ref(&tq, GGML_TYPE_Q8_0, shapes[i].M, shapes[i].N, shapes[i].K, true);
    }
    report("Q8_0 ref vs dequant+ref_linear", &tq, TOL_SUM_REL);

    seed_rng();
    tally_t te = { 0, 0, 0, 0.0, 0.0, 0 };
    section_scale_edges(&te);
    report("Q8_0 scale edges", &te, TOL_SUM_REL);

    section_shapes();
    section_unsupported();

    /* ---- Q4_K, the definition ---- */
    section_q4_k_scales();
    section_q4_k_known_values();
    seed_rng();
    tally_t t4 = { 0, 0, 0, 0.0, 0.0, 0 };
    static const struct { int M, N, K; } shapes4[] = {
        { 1, 1, 256 },  { 1, 7, 512 },   { 2, 3, 768 },   { 3, 5, 256 },
        { 4, 4, 256 },  { 5, 9, 1024 },  { 1, 64, 4096 }, { 2, 3, 4096 },
        { 7, 33, 256 }, { 17, 64, 1024 },
    };
    for (size_t i = 0; i < sizeof shapes4 / sizeof shapes4[0]; i++) {
        gate_ref(&t4, GGML_TYPE_Q4_K, shapes4[i].M, shapes4[i].N, shapes4[i].K, false);
        gate_ref(&t4, GGML_TYPE_Q4_K, shapes4[i].M, shapes4[i].N, shapes4[i].K, true);
    }
    report("Q4_K ref vs dequant+ref_linear", &t4, TOL_SUM_REL);
    seed_rng();
    tally_t t4e = { 0, 0, 0, 0.0, 0.0, 0 };
    section_q4_k_edges(&t4e);
    report("Q4_K scale edges", &t4e, TOL_SUM_REL);
    section_q4_k_shapes();

    /* ---- Q6_K, the definition ---- */
    section_q6_k_exactness();
    section_q6_k_known_values();
    seed_rng();
    tally_t t6 = { 0, 0, 0, 0.0, 0.0, 0 };
    for (size_t i = 0; i < sizeof shapes4 / sizeof shapes4[0]; i++) {
        gate_ref(&t6, GGML_TYPE_Q6_K, shapes4[i].M, shapes4[i].N, shapes4[i].K, false);
        gate_ref(&t6, GGML_TYPE_Q6_K, shapes4[i].M, shapes4[i].N, shapes4[i].K, true);
    }
    report("Q6_K ref vs dequant+ref_linear", &t6, TOL_SUM_REL);
    seed_rng();
    tally_t t6e = { 0, 0, 0, 0.0, 0.0, 0 };
    section_q6_k_edges(&t6e);
    report("Q6_K scale edges", &t6e, TOL_SUM_REL);
    section_q6_k_shapes();

    /* ---- the optimized kernel ---- */
    for (int i = 0; i < N_POOLS; i++) {
        POOLS[i] = tc_pool_create(POOL_SIZES[i]);
        CHECK(POOLS[i] != NULL);
        if (POOLS[i] == NULL) return 1;
    }
    seed_rng();
    section_kernel(GGML_TYPE_Q8_0, "Q8_0", KSHAPES_Q8_0,
                   sizeof KSHAPES_Q8_0 / sizeof KSHAPES_Q8_0[0]);
    seed_rng();
    tally_t tk = { 0, 0, 0, 0.0, 0.0, 0 };
    section_kernel_edges(&tk);
    report("Q8_0 kernel, scale edges", &tk, TOL_KERNEL);
    section_kernel_contract();

    seed_rng();
    section_kernel(GGML_TYPE_Q4_K, "Q4_K", KSHAPES_Q4_K,
                   sizeof KSHAPES_Q4_K / sizeof KSHAPES_Q4_K[0]);
    seed_rng();
    tally_t tk4 = { 0, 0, 0, 0.0, 0.0, 0 };
    size_t sbad4 = 0;
    section_q4_k_kernel_edges(&tk4, &sbad4);
    report("Q4_K kernel, scale edges", &tk4, TOL_KERNEL);
    CHECK(sbad4 == 0);

    /* the same shapes as Q4_K: both are 256-weight superblocks */
    seed_rng();
    section_kernel(GGML_TYPE_Q6_K, "Q6_K", KSHAPES_Q4_K,
                   sizeof KSHAPES_Q4_K / sizeof KSHAPES_Q4_K[0]);
    seed_rng();
    tally_t tk6 = { 0, 0, 0, 0.0, 0.0, 0 };
    size_t sbad6 = 0;
    section_q6_k_kernel_edges(&tk6, &sbad6);
    report("Q6_K kernel, scale edges", &tk6, TOL_KERNEL);
    CHECK(sbad6 == 0);

    section_real_file();
    for (int i = 0; i < N_POOLS; i++) tc_pool_destroy(POOLS[i]);

    arena_destroy(&A);
    TT_DONE();
}
