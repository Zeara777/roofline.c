#include "gemm.h"

#include "ops.h"
#include "quant.h"

/* One 4-row panel of decoded weights per thread, when there are enough rows
 * of x to reuse it. Not ISA-dependent, for mha.h's reason: a caller's arena
 * budget must not change shape with the ISA. */
size_t tc_linear_q_scratch_floats(int M, int K, int n_threads)
{
    if (M < 4 || K <= 0 || n_threads <= 0) return 0;
    return 4u * (size_t)K * (size_t)n_threads;
}

/* What tc_linear_q refuses, before any kernel runs; shared by both ISAs. K = 0
 * is an empty sum on every path: y is the bias, or zero, as the reference. */
static bool qlinear_prologue(float *y, const void *W, ggml_type_t wt,
                             const float *bias, int M, int N, int K,
                             const float *scratch, int n_threads, bool *done)
{
    *done = false;
    if (!tc_quant_supported(wt) || M < 0 || N < 0 || K < 0) return false;
    if (K != 0 && tc_quant_row_bytes(wt, K) == 0) return false;
    if (tc_linear_q_scratch_floats(M, K, n_threads) != 0 && scratch == NULL) return false;
    if (W == NULL && K != 0 && N != 0) return false;
    if (K == 0) {
        for (size_t m = 0; m < (size_t)M; m++)
            for (size_t n = 0; n < (size_t)N; n++)
                y[m * (size_t)N + n] = bias != NULL ? bias[n] : 0.0f;
        *done = true;
    }
    return true;
}

/* The ISAs with a written kernel. Each supplies the same primitives — dot_k,
 * the register tile, and a decode and a dot per block format — and everything
 * built on them below is one body. NEON's are in this file; AVX2's in
 * gemm_avx2.h. F16C is asked for by name because the block scales need it;
 * every CPU with AVX2 and FMA has it. */
#if defined(__ARM_NEON) || (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))

#if !defined(__ARM_NEON)
#include "gemm_avx2.h"
#else

#include <arm_neon.h>
#include <stddef.h>
#include <string.h>

/* Rows of A per tile. */
#define TILE_M 4

/* Dot product of two contiguous K-vectors — the edge kernel, for the rows and
 * columns a 4x4 tile does not cover. Four accumulators so the FMA pipeline is
 * not stalled on its own latency; their combine order below is fixed, and the
 * scalar tail is appended after the vector sum, so the reduction order is a
 * function of K alone. */
static float dot_k(const float *a, const float *b, size_t K)
{
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    size_t k = 0;
    for (; k + 16 <= K; k += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k),      vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4),  vld1q_f32(b + k + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + k + 8),  vld1q_f32(b + k + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
    }
    for (; k + 4 <= K; k += 4)
        s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
    float r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; k < K; k++) r += a[k] * b[k];
    return r;
}

/* The 4x4 register tile: sixteen independent fp32x4 accumulators, so each
 * k-step issues 16 FMAs against 8 loads. The M1's four FMA pipes need ~16
 * independent chains to run at throughput rather than latency (the same
 * number tc-flops uses to reach peak), and 2 FMAs per load keeps the three
 * load ports from being the limit. 16 accumulators + 8 operands fit the 32
 * NEON registers with room for the loop.
 *
 * Each output element is one accumulator reduced lane-wise at the end, with
 * any K remainder added after — a fixed order, same bits every call. */
static void tile_4x4(float *C, size_t ldc,
                     const float *a0, const float *a1,
                     const float *a2, const float *a3,
                     const float *b0, const float *b1,
                     const float *b2, const float *b3, size_t K)
{
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = c00, c02 = c00, c03 = c00,
                c10 = c00, c11 = c00, c12 = c00, c13 = c00,
                c20 = c00, c21 = c00, c22 = c00, c23 = c00,
                c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    size_t k = 0;
    for (; k + 4 <= K; k += 4) {
        const float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k),
                          va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
        const float32x4_t vb0 = vld1q_f32(b0 + k), vb1 = vld1q_f32(b1 + k),
                          vb2 = vld1q_f32(b2 + k), vb3 = vld1q_f32(b3 + k);
        c00 = vfmaq_f32(c00, va0, vb0); c01 = vfmaq_f32(c01, va0, vb1);
        c02 = vfmaq_f32(c02, va0, vb2); c03 = vfmaq_f32(c03, va0, vb3);
        c10 = vfmaq_f32(c10, va1, vb0); c11 = vfmaq_f32(c11, va1, vb1);
        c12 = vfmaq_f32(c12, va1, vb2); c13 = vfmaq_f32(c13, va1, vb3);
        c20 = vfmaq_f32(c20, va2, vb0); c21 = vfmaq_f32(c21, va2, vb1);
        c22 = vfmaq_f32(c22, va2, vb2); c23 = vfmaq_f32(c23, va2, vb3);
        c30 = vfmaq_f32(c30, va3, vb0); c31 = vfmaq_f32(c31, va3, vb1);
        c32 = vfmaq_f32(c32, va3, vb2); c33 = vfmaq_f32(c33, va3, vb3);
    }
    float r00 = vaddvq_f32(c00), r01 = vaddvq_f32(c01),
          r02 = vaddvq_f32(c02), r03 = vaddvq_f32(c03),
          r10 = vaddvq_f32(c10), r11 = vaddvq_f32(c11),
          r12 = vaddvq_f32(c12), r13 = vaddvq_f32(c13),
          r20 = vaddvq_f32(c20), r21 = vaddvq_f32(c21),
          r22 = vaddvq_f32(c22), r23 = vaddvq_f32(c23),
          r30 = vaddvq_f32(c30), r31 = vaddvq_f32(c31),
          r32 = vaddvq_f32(c32), r33 = vaddvq_f32(c33);
    for (; k < K; k++) {
        const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
        const float y0 = b0[k], y1 = b1[k], y2 = b2[k], y3 = b3[k];
        r00 += x0 * y0; r01 += x0 * y1; r02 += x0 * y2; r03 += x0 * y3;
        r10 += x1 * y0; r11 += x1 * y1; r12 += x1 * y2; r13 += x1 * y3;
        r20 += x2 * y0; r21 += x2 * y1; r22 += x2 * y2; r23 += x2 * y3;
        r30 += x3 * y0; r31 += x3 * y1; r32 += x3 * y2; r33 += x3 * y3;
    }
    C[0 * ldc + 0] = r00; C[0 * ldc + 1] = r01; C[0 * ldc + 2] = r02; C[0 * ldc + 3] = r03;
    C[1 * ldc + 0] = r10; C[1 * ldc + 1] = r11; C[1 * ldc + 2] = r12; C[1 * ldc + 3] = r13;
    C[2 * ldc + 0] = r20; C[2 * ldc + 1] = r21; C[2 * ldc + 2] = r22; C[2 * ldc + 3] = r23;
    C[3 * ldc + 0] = r30; C[3 * ldc + 1] = r31; C[3 * ldc + 2] = r32; C[3 * ldc + 3] = r33;
}

/* TILE_M contiguous rows of A against a 4-row panel: what the chunks call. */
static inline void tile_rows(float *C, size_t ldc, const float *a,
                             const float *b0, const float *b1,
                             const float *b2, const float *b3, size_t K)
{
    tile_4x4(C, ldc, a, a + K, a + 2 * K, a + 3 * K, b0, b1, b2, b3, K);
}

#endif /* __ARM_NEON */

/* How many of M rows the tile covers; dot_k takes the rest. None below four,
 * whatever TILE_M is: that is where the quantized kernel stops decoding panels
 * (tc_linear_q_scratch_floats), and with the same rule here a row of x meets
 * the same reduction order in both kernels, which is what makes their bits
 * comparable. */
static size_t tiled_rows(size_t M)
{
    return M < 4 ? 0 : M - M % TILE_M;
}

typedef struct {
    float       *C;
    const float *A, *B, *bias;      /* bias may be NULL                      */
    size_t       M, N, K;
    size_t       Mt, N4;            /* rows the tile covers; whole panels    */
    size_t       n_panels;          /* N4 / 4                                */
} gemm_job_t;

/* One chunk is one 4-column panel of B swept against all of A — or, for the
 * last chunk when N % 4 != 0, the 1..3 tail columns. Chunks partition the
 * COLUMNS of C, so every output element is written by exactly one chunk, in
 * the tile's or dot_k's fixed reduction order; which thread ran the chunk
 * cannot change a bit.
 *
 * B-panel outer, as before threading: a 4-row panel of B (16 KiB at K=1024)
 * stays hot in L1 across the whole sweep of A, so B streams from memory once
 * in total rather than once per row tile of A. On the ffn_up shape that is
 * the difference between ~21 MiB of DRAM traffic and ~1 GiB — and with eight
 * threads the latter would be bandwidth-bound at a sixth of the compute
 * roof. A (1 MiB) re-streams per panel, but from L2, which the P cores share.
 *
 * A panel is ~26 us of work at the ViT shape (2*257*4*1024 flops at 80
 * GFLOP/s), so the atomic claim per chunk is well under 1% of it, and 256 to
 * 1024 chunks per matmul leave the fast cores free to take more of them. */
static void gemm_chunk(void *ctx, int chunk, int tid)
{
    (void)tid;
    const gemm_job_t *j = ctx;
    const size_t Ms = j->M, Ns = j->N, Ks = j->K, Mt = j->Mt;
    const float *A = j->A, *B = j->B, *bias = j->bias;
    float *C = j->C;

    if ((size_t)chunk < j->n_panels) {
        const size_t n0 = (size_t)chunk * 4;
        const float *b0 = B + (n0 + 0) * Ks, *b1 = B + (n0 + 1) * Ks,
                    *b2 = B + (n0 + 2) * Ks, *b3 = B + (n0 + 3) * Ks;
        for (size_t m0 = 0; m0 < Mt; m0 += TILE_M)
            tile_rows(C + m0 * Ns + n0, Ns, A + m0 * Ks, b0, b1, b2, b3, Ks);
        for (size_t m = Mt; m < Ms; m++) {
            const float *a = A + m * Ks;
            float *c = C + m * Ns + n0;
            c[0] = dot_k(a, b0, Ks);
            c[1] = dot_k(a, b1, Ks);
            c[2] = dot_k(a, b2, Ks);
            c[3] = dot_k(a, b3, Ks);
        }
        if (bias != NULL) {
            const float y0 = bias[n0], y1 = bias[n0 + 1],
                        y2 = bias[n0 + 2], y3 = bias[n0 + 3];
            for (size_t m = 0; m < Ms; m++) {
                float *c = C + m * Ns + n0;
                c[0] += y0; c[1] += y1; c[2] += y2; c[3] += y3;
            }
        }
    } else {
        for (size_t n = j->N4; n < Ns; n++) {
            const float *b = B + n * Ks;
            for (size_t m = 0; m < Ms; m++)
                C[m * Ns + n] = dot_k(A + m * Ks, b, Ks);
        }
        if (bias != NULL)
            for (size_t m = 0; m < Ms; m++)
                for (size_t n = j->N4; n < Ns; n++) C[m * Ns + n] += bias[n];
    }
}

/* The b_transposed GEMM, with or without a bias and with or without a pool.
 * There is one body: the single-thread path is this same chunk function run
 * in order on the caller, not a second kernel. */
static void gemm_bt(float *C, const float *A, const float *B, const float *bias,
                    int M, int N, int K, tc_pool_t *pool)
{
    gemm_job_t j;
    j.C = C; j.A = A; j.B = B; j.bias = bias;
    j.M = (size_t)M; j.N = (size_t)N; j.K = (size_t)K;
    j.Mt = tiled_rows(j.M);
    j.N4 = j.N & ~(size_t)3;
    j.n_panels = j.N4 / 4;
    const int n_chunks = (int)j.n_panels + (j.N4 != j.N ? 1 : 0);
    tc_pool_run(pool, gemm_chunk, &j, n_chunks);
}

void tc_gemm(float *C, const float *A, const float *B,
             int M, int N, int K, bool b_transposed, tc_pool_t *pool)
{
    /* Refused before any of them is cast: (size_t)-1 is SIZE_MAX, so a negative
     * M or K is a loop or a stride across the address space (gemm.h). */
    if (M < 0 || N < 0 || K < 0) return;
    if (!b_transposed) {
        /* The untransposed case has one call site, the [1,d_out] projection —
         * ~0.001% of an encode. Optimizing it would be unmeasured complexity. */
        tc_ref_gemm(C, A, B, M, N, K, false);
        return;
    }
    gemm_bt(C, A, B, NULL, M, N, K, pool);
}

void tc_linear(float *y, const float *x, const float *W, const float *bias,
               int M, int N, int K, tc_pool_t *pool)
{
    if (M < 0 || N < 0 || K < 0) return;
    gemm_bt(y, x, W, bias, M, N, K, pool);
}

/* ---- quantized weights ---------------------------------------------------
 *
 * Each format has two primitives: decode a row into fp32 (the panel path)
 * and dot a row against x without storing it (the GEMV path). NEON's: */
#if defined(__ARM_NEON)

/* Q8_0: { f16 d; int8 qs[32]; }, w = d * q. Decoded four lanes at a time:
 * int8 -> int16 -> int32 -> fp32, times d. Both conversions are exact and so
 * is the product (quant.h), so each lane holds exactly the weight dequant.c
 * would have written to memory — which is what lets these functions follow
 * tile_4x4 and dot_k's accumulation order and land on their bits. */

/* An f16 scale, by the hardware conversion. Exact for every finite value and
 * infinity, as tc_f16_to_f32 is; a NaN stays a NaN (quieted, where the
 * software path keeps a signaling payload — no result here depends on one). */
static inline float32x4_t f16_scale(const unsigned char *p)
{
    uint16_t h;
    memcpy(&h, p, sizeof h);
    return vdupq_laneq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}

/* Sixteen int8 codes times one scale -> w0 (0..3) .. w3 (12..15). Q8_0's half
 * block and Q6_K's sub-block are both this. */
#define S8_DECODE16(q, d, w0, w1, w2, w3) do {                                \
        const int8x16_t q_ = (q);                                             \
        const int16x8_t lo_ = vmovl_s8(vget_low_s8(q_));                      \
        const int16x8_t hi_ = vmovl_high_s8(q_);                              \
        w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_))), d);      \
        w1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo_)), d);               \
        w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_))), d);      \
        w3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi_)), d);               \
    } while (0)

/* One row of K weights into dst — the panel path. */
static void q8_0_decode_row(float *dst, const unsigned char *row, size_t K)
{
    for (size_t b = 0; b < K / 32; b++) {
        const unsigned char *blk = row + b * 34;
        const float32x4_t d = f16_scale(blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *o = dst + b * 32;
        float32x4_t w0, w1, w2, w3;
        S8_DECODE16(vld1q_s8(qs), d, w0, w1, w2, w3);
        vst1q_f32(o, w0);      vst1q_f32(o + 4, w1);
        vst1q_f32(o + 8, w2);  vst1q_f32(o + 12, w3);
        S8_DECODE16(vld1q_s8(qs + 16), d, w0, w1, w2, w3);
        vst1q_f32(o + 16, w0); vst1q_f32(o + 20, w1);
        vst1q_f32(o + 24, w2); vst1q_f32(o + 28, w3);
    }
}

/* x . w for one row of W, decoded in registers — the GEMV path. dot_k's four
 * accumulators fed in dot_k's order (K is whole blocks, so a multiple of 16
 * and dot_k's 4-wide and scalar tails never run), hence dot_k's bits on the
 * decoded row. */
static float q8_0_dot(const float *a, const unsigned char *row, size_t K)
{
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    for (size_t b = 0; b < K / 32; b++) {
        const unsigned char *blk = row + b * 34;
        const float32x4_t d = f16_scale(blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *ak = a + b * 32;
        float32x4_t w0, w1, w2, w3;
        S8_DECODE16(vld1q_s8(qs), d, w0, w1, w2, w3);
        s0 = vfmaq_f32(s0, vld1q_f32(ak),      w0);
        s1 = vfmaq_f32(s1, vld1q_f32(ak + 4),  w1);
        s2 = vfmaq_f32(s2, vld1q_f32(ak + 8),  w2);
        s3 = vfmaq_f32(s3, vld1q_f32(ak + 12), w3);
        S8_DECODE16(vld1q_s8(qs + 16), d, w0, w1, w2, w3);
        s0 = vfmaq_f32(s0, vld1q_f32(ak + 16), w0);
        s1 = vfmaq_f32(s1, vld1q_f32(ak + 20), w1);
        s2 = vfmaq_f32(s2, vld1q_f32(ak + 24), w2);
        s3 = vfmaq_f32(s3, vld1q_f32(ak + 28), w3);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

/* Q4_K: 144-byte superblocks (layout in quant.h). Per 64-weight group g, the
 * 32 bytes at qs + 32g give sub-block 2g its low nibbles and 2g+1 its high
 * ones; each sub-block's 32 weights share d1 = d*sc and m1 = dmin*m. A weight
 * is decoded as fma(q, d1, -m1): d1*q is exact (quant.h), so the fused form
 * rounds once, at the subtraction, exactly where the reference does — one
 * instruction where a multiply and a subtract would also give these bits. */

/* d and dmin, both f16, by one hardware conversion. */
static inline void q4_k_dmin(const unsigned char *blk, float *d, float *dmin)
{
    uint32_t both;
    memcpy(&both, blk, sizeof both);
    const float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u32(vdup_n_u32(both)));
    *d = vgetq_lane_f32(f, 0);
    *dmin = vgetq_lane_f32(f, 1);
}

/* Sixteen nibble values (0..15, one per byte of n) -> w0 .. w3. */
#define Q4_DECODE16(n, d1, nm1, w0, w1, w2, w3) do {                          \
        const uint16x8_t lo_ = vmovl_u8(vget_low_u8(n));                      \
        const uint16x8_t hi_ = vmovl_high_u8(n);                              \
        w0 = vfmaq_f32(nm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_))), d1); \
        w1 = vfmaq_f32(nm1, vcvtq_f32_u32(vmovl_high_u16(lo_)), d1);         \
        w2 = vfmaq_f32(nm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_))), d1); \
        w3 = vfmaq_f32(nm1, vcvtq_f32_u32(vmovl_high_u16(hi_)), d1);         \
    } while (0)

/* Sub-block s's d1 and -m1, broadcast. */
static inline void q4_k_sub(const unsigned char *blk, unsigned s, float d, float dmin,
                            float32x4_t *d1, float32x4_t *nm1)
{
    unsigned sc, m;
    tc_q4_k_scale_min(blk + 4, s, &sc, &m);
    *d1  = vdupq_n_f32(d * (float)sc);
    *nm1 = vdupq_n_f32(-(dmin * (float)m));
}

static void q4_k_decode_row(float *dst, const unsigned char *row, size_t K)
{
    const uint8x16_t low4 = vdupq_n_u8(0x0F);
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 144;
        float d, dmin;
        q4_k_dmin(blk, &d, &dmin);
        for (unsigned g = 0; g < 4; g++) {
            float32x4_t da, na, db, nb, w0, w1, w2, w3;
            q4_k_sub(blk, 2 * g, d, dmin, &da, &na);
            q4_k_sub(blk, 2 * g + 1, d, dmin, &db, &nb);
            const uint8x16_t v0 = vld1q_u8(blk + 16 + 32 * g);
            const uint8x16_t v1 = vld1q_u8(blk + 16 + 32 * g + 16);
            float *o = dst + b * 256 + g * 64;
            Q4_DECODE16(vandq_u8(v0, low4), da, na, w0, w1, w2, w3);
            vst1q_f32(o, w0);      vst1q_f32(o + 4, w1);
            vst1q_f32(o + 8, w2);  vst1q_f32(o + 12, w3);
            Q4_DECODE16(vandq_u8(v1, low4), da, na, w0, w1, w2, w3);
            vst1q_f32(o + 16, w0); vst1q_f32(o + 20, w1);
            vst1q_f32(o + 24, w2); vst1q_f32(o + 28, w3);
            Q4_DECODE16(vshrq_n_u8(v0, 4), db, nb, w0, w1, w2, w3);
            vst1q_f32(o + 32, w0); vst1q_f32(o + 36, w1);
            vst1q_f32(o + 40, w2); vst1q_f32(o + 44, w3);
            Q4_DECODE16(vshrq_n_u8(v1, 4), db, nb, w0, w1, w2, w3);
            vst1q_f32(o + 48, w0); vst1q_f32(o + 52, w1);
            vst1q_f32(o + 56, w2); vst1q_f32(o + 60, w3);
        }
    }
}

/* x . w for one Q4_K row, decoded in registers, in dot_k's order. */
static float q4_k_dot(const float *a, const unsigned char *row, size_t K)
{
    const uint8x16_t low4 = vdupq_n_u8(0x0F);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 144;
        float d, dmin;
        q4_k_dmin(blk, &d, &dmin);
        for (unsigned g = 0; g < 4; g++) {
            float32x4_t da, na, db, nb, w0, w1, w2, w3;
            q4_k_sub(blk, 2 * g, d, dmin, &da, &na);
            q4_k_sub(blk, 2 * g + 1, d, dmin, &db, &nb);
            const uint8x16_t v0 = vld1q_u8(blk + 16 + 32 * g);
            const uint8x16_t v1 = vld1q_u8(blk + 16 + 32 * g + 16);
            const float *ak = a + b * 256 + g * 64;
            Q4_DECODE16(vandq_u8(v0, low4), da, na, w0, w1, w2, w3);
            s0 = vfmaq_f32(s0, vld1q_f32(ak),      w0);
            s1 = vfmaq_f32(s1, vld1q_f32(ak + 4),  w1);
            s2 = vfmaq_f32(s2, vld1q_f32(ak + 8),  w2);
            s3 = vfmaq_f32(s3, vld1q_f32(ak + 12), w3);
            Q4_DECODE16(vandq_u8(v1, low4), da, na, w0, w1, w2, w3);
            s0 = vfmaq_f32(s0, vld1q_f32(ak + 16), w0);
            s1 = vfmaq_f32(s1, vld1q_f32(ak + 20), w1);
            s2 = vfmaq_f32(s2, vld1q_f32(ak + 24), w2);
            s3 = vfmaq_f32(s3, vld1q_f32(ak + 28), w3);
            Q4_DECODE16(vshrq_n_u8(v0, 4), db, nb, w0, w1, w2, w3);
            s0 = vfmaq_f32(s0, vld1q_f32(ak + 32), w0);
            s1 = vfmaq_f32(s1, vld1q_f32(ak + 36), w1);
            s2 = vfmaq_f32(s2, vld1q_f32(ak + 40), w2);
            s3 = vfmaq_f32(s3, vld1q_f32(ak + 44), w3);
            Q4_DECODE16(vshrq_n_u8(v1, 4), db, nb, w0, w1, w2, w3);
            s0 = vfmaq_f32(s0, vld1q_f32(ak + 48), w0);
            s1 = vfmaq_f32(s1, vld1q_f32(ak + 52), w1);
            s2 = vfmaq_f32(s2, vld1q_f32(ak + 56), w2);
            s3 = vfmaq_f32(s3, vld1q_f32(ak + 60), w3);
        }
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

/* Q6_K: 210-byte superblocks (layout in quant.h), sixteen sub-blocks of 16
 * weights that share d1 = d*sc. The 6-bit codes are put back together 16
 * lanes at a time: `v0` and `v1` hold bytes of ql, `t` the bytes of qh over
 * the same lanes, and shifting t by 2p leaves part p's top bits at
 * the bottom. With the 32 taken off the codes are int8 and the rest is Q8_0's
 * decode; (d*sc)*q is exact, so these are the reference's weights. */

/* The eight sub-blocks of one half, in weight order, as int8 codes. */
static inline void q6_k_codes(const unsigned char *ql, const unsigned char *qh, int8x16_t q[8])
{
    const uint8x16_t low4 = vdupq_n_u8(0x0F), top2 = vdupq_n_u8(0x30);
    const int8x16_t bias = vdupq_n_s8(32);
    for (int half = 0; half < 2; half++) {               /* lanes 0-15, 16-31 */
        const uint8x16_t t  = vld1q_u8(qh + 16 * half);
        const uint8x16_t v0 = vld1q_u8(ql + 16 * half);           /* parts 0, 2 */
        const uint8x16_t v1 = vld1q_u8(ql + 32 + 16 * half);      /* parts 1, 3 */
        const uint8x16_t p0 = vorrq_u8(vandq_u8(v0, low4), vandq_u8(vshlq_n_u8(t, 4), top2));
        const uint8x16_t p1 = vorrq_u8(vandq_u8(v1, low4), vandq_u8(vshlq_n_u8(t, 2), top2));
        const uint8x16_t p2 = vorrq_u8(vshrq_n_u8(v0, 4), vandq_u8(t, top2));
        const uint8x16_t p3 = vorrq_u8(vshrq_n_u8(v1, 4), vandq_u8(vshrq_n_u8(t, 2), top2));
        q[half + 0] = vsubq_s8(vreinterpretq_s8_u8(p0), bias);
        q[half + 2] = vsubq_s8(vreinterpretq_s8_u8(p1), bias);
        q[half + 4] = vsubq_s8(vreinterpretq_s8_u8(p2), bias);
        q[half + 6] = vsubq_s8(vreinterpretq_s8_u8(p3), bias);
    }
}

static void q6_k_decode_row(float *dst, const unsigned char *row, size_t K)
{
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 210;
        const int8_t *sc = (const int8_t *)(blk + 192);
        const float32x4_t d = f16_scale(blk + 208);
        float *o = dst + b * 256;
        for (size_t h = 0; h < 2; h++) {
            int8x16_t q[8];
            q6_k_codes(blk + 64 * h, blk + 128 + 32 * h, q);
            for (size_t s = 0; s < 8; s++, o += 16) {
                const float32x4_t d1 = vmulq_n_f32(d, (float)sc[8 * h + s]);
                float32x4_t w0, w1, w2, w3;
                S8_DECODE16(q[s], d1, w0, w1, w2, w3);
                vst1q_f32(o, w0);     vst1q_f32(o + 4, w1);
                vst1q_f32(o + 8, w2); vst1q_f32(o + 12, w3);
            }
        }
    }
}

/* x . w for one Q6_K row, decoded in registers. A sub-block is 16 weights,
 * which is one step of dot_k's four accumulators. */
static float q6_k_dot(const float *a, const unsigned char *row, size_t K)
{
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 210;
        const int8_t *sc = (const int8_t *)(blk + 192);
        const float32x4_t d = f16_scale(blk + 208);
        const float *ak = a + b * 256;
        for (size_t h = 0; h < 2; h++) {
            int8x16_t q[8];
            q6_k_codes(blk + 64 * h, blk + 128 + 32 * h, q);
            for (size_t s = 0; s < 8; s++, ak += 16) {
                const float32x4_t d1 = vmulq_n_f32(d, (float)sc[8 * h + s]);
                float32x4_t w0, w1, w2, w3;
                S8_DECODE16(q[s], d1, w0, w1, w2, w3);
                s0 = vfmaq_f32(s0, vld1q_f32(ak),      w0);
                s1 = vfmaq_f32(s1, vld1q_f32(ak + 4),  w1);
                s2 = vfmaq_f32(s2, vld1q_f32(ak + 8),  w2);
                s3 = vfmaq_f32(s3, vld1q_f32(ak + 12), w3);
            }
        }
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

#endif /* __ARM_NEON */

typedef void  (*q_decode_fn)(float *dst, const unsigned char *row, size_t K);
typedef float (*q_dot_fn)(const float *a, const unsigned char *row, size_t K);

typedef struct {
    float               *y;
    const float         *x, *bias;          /* bias may be NULL              */
    const unsigned char *W;
    float               *scratch;           /* 4*K per thread, when Mt > 0   */
    size_t               M, N, K, Mt, N4;
    size_t               row_bytes;
    size_t               n_panels;          /* N4 / 4                        */
    size_t               ppc;               /* panels per chunk              */
    size_t               n_panel_chunks;
    q_decode_fn          decode_row;        /* the format's two primitives   */
    q_dot_fn             dot;
} qlin_job_t;

/* Output columns n0..n0+3 for every row of x. gemm_chunk's body, with B's
 * four rows decoded first (M >= 4) or straight off the blocks (M < 4). */
static void qlin_panel(const qlin_job_t *j, size_t n0, int tid)
{
    const size_t Ms = j->M, Ns = j->N, Ks = j->K, Mt = j->Mt;
    const float *X = j->x;
    float *Y = j->y;
    const unsigned char *w0 = j->W + (n0 + 0) * j->row_bytes,
                        *w1 = j->W + (n0 + 1) * j->row_bytes,
                        *w2 = j->W + (n0 + 2) * j->row_bytes,
                        *w3 = j->W + (n0 + 3) * j->row_bytes;
    if (Mt > 0) {
        float *b0 = j->scratch + (size_t)tid * 4 * Ks;
        float *b1 = b0 + Ks, *b2 = b1 + Ks, *b3 = b2 + Ks;
        j->decode_row(b0, w0, Ks);
        j->decode_row(b1, w1, Ks);
        j->decode_row(b2, w2, Ks);
        j->decode_row(b3, w3, Ks);
        for (size_t m0 = 0; m0 < Mt; m0 += TILE_M)
            tile_rows(Y + m0 * Ns + n0, Ns, X + m0 * Ks, b0, b1, b2, b3, Ks);
        for (size_t m = Mt; m < Ms; m++) {
            const float *a = X + m * Ks;
            float *c = Y + m * Ns + n0;
            c[0] = dot_k(a, b0, Ks);
            c[1] = dot_k(a, b1, Ks);
            c[2] = dot_k(a, b2, Ks);
            c[3] = dot_k(a, b3, Ks);
        }
    } else {
        for (size_t m = 0; m < Ms; m++) {
            const float *a = X + m * Ks;
            float *c = Y + m * Ns + n0;
            c[0] = j->dot(a, w0, Ks);
            c[1] = j->dot(a, w1, Ks);
            c[2] = j->dot(a, w2, Ks);
            c[3] = j->dot(a, w3, Ks);
        }
    }
    if (j->bias != NULL) {
        const float y0 = j->bias[n0], y1 = j->bias[n0 + 1],
                    y2 = j->bias[n0 + 2], y3 = j->bias[n0 + 3];
        for (size_t m = 0; m < Ms; m++) {
            float *c = Y + m * Ns + n0;
            c[0] += y0; c[1] += y1; c[2] += y2; c[3] += y3;
        }
    }
}

/* A chunk is `ppc` consecutive panels, or — the last chunk, when N % 4 != 0 —
 * the 1..3 tail columns, each a format dot per row as gemm_chunk's tail is a
 * dot_k. Chunks partition the columns of y; no reduction is split. */
static void qlin_chunk(void *ctx, int chunk, int tid)
{
    const qlin_job_t *j = ctx;
    if ((size_t)chunk < j->n_panel_chunks) {
        const size_t p0 = (size_t)chunk * j->ppc;
        const size_t p1 = p0 + j->ppc < j->n_panels ? p0 + j->ppc : j->n_panels;
        for (size_t p = p0; p < p1; p++) qlin_panel(j, p * 4, tid);
        return;
    }
    for (size_t n = j->N4; n < j->N; n++) {
        const unsigned char *w = j->W + n * j->row_bytes;
        for (size_t m = 0; m < j->M; m++)
            j->y[m * j->N + n] = j->dot(j->x + m * j->K, w, j->K);
    }
    if (j->bias != NULL)
        for (size_t m = 0; m < j->M; m++)
            for (size_t n = j->N4; n < j->N; n++) j->y[m * j->N + n] += j->bias[n];
}

bool tc_linear_q(float *y, const float *x, const void *W, ggml_type_t wt,
                 const float *bias, int M, int N, int K,
                 float *scratch, tc_pool_t *pool)
{
    bool done;
    if (!qlinear_prologue(y, W, wt, bias, M, N, K, scratch, tc_pool_size(pool), &done))
        return false;
    if (done || M == 0 || N == 0) return true;
    qlin_job_t j;
    switch (wt) {
    case GGML_TYPE_Q8_0: j.decode_row = q8_0_decode_row; j.dot = q8_0_dot; break;
    case GGML_TYPE_Q4_K: j.decode_row = q4_k_decode_row; j.dot = q4_k_dot; break;
    case GGML_TYPE_Q6_K: j.decode_row = q6_k_decode_row; j.dot = q6_k_dot; break;
    default:             return false;    /* unreachable: the prologue refused it */
    }
    j.y = y; j.x = x; j.bias = bias;
    j.W = (const unsigned char *)W;
    j.scratch = scratch;
    j.M = (size_t)M; j.N = (size_t)N; j.K = (size_t)K;
    j.Mt = tiled_rows(j.M);
    j.N4 = j.N & ~(size_t)3;
    j.row_bytes = tc_quant_row_bytes(wt, K);
    j.n_panels = j.N4 / 4;
    /* A GEMV panel is ~1 us of work at K = 4096; eight of them per claim keep
     * the atomic well under the work. With M >= 4 a panel is M times longer
     * and one per claim is gemm_chunk's choice. Neither changes a bit. */
    j.ppc = j.Mt > 0 ? 1 : 8;
    j.n_panel_chunks = (j.n_panels + j.ppc - 1) / j.ppc;
    const int n_chunks = (int)j.n_panel_chunks + (j.N4 != j.N ? 1 : 0);
    tc_pool_run(pool, qlin_chunk, &j, n_chunks);
    return true;
}

#else /* no kernel written for this ISA yet — see gemm.h */

void tc_gemm(float *C, const float *A, const float *B,
             int M, int N, int K, bool b_transposed, tc_pool_t *pool)
{
    if (M < 0 || N < 0 || K < 0) return;
    (void)pool;
    tc_ref_gemm(C, A, B, M, N, K, b_transposed);
}

void tc_linear(float *y, const float *x, const float *W, const float *bias,
               int M, int N, int K, tc_pool_t *pool)
{
    /* Not left to tc_gemm: the bias loop below casts M and N itself. */
    if (M < 0 || N < 0 || K < 0) return;
    tc_gemm(y, x, W, M, N, K, true, pool);
    if (bias != NULL)
        for (size_t m = 0; m < (size_t)M; m++) {
            float *row = y + m * (size_t)N;
            for (size_t n = 0; n < (size_t)N; n++) row[n] += bias[n];
        }
}

bool tc_linear_q(float *y, const float *x, const void *W, ggml_type_t wt,
                 const float *bias, int M, int N, int K,
                 float *scratch, tc_pool_t *pool)
{
    bool done;
    if (!qlinear_prologue(y, W, wt, bias, M, N, K, scratch, tc_pool_size(pool), &done))
        return false;
    if (done) return true;
    return tc_ref_linear_q(y, x, W, wt, bias, M, N, K);
}

#endif /* an ISA with a kernel */
