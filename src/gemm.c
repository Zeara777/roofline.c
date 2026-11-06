#include "gemm.h"

#include "ops.h"

#if defined(__ARM_NEON)

#include <arm_neon.h>
#include <stddef.h>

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

typedef struct {
    float       *C;
    const float *A, *B, *bias;      /* bias may be NULL                      */
    size_t       M, N, K;
    size_t       M4, N4;            /* rounded down to the tile              */
    size_t       n_panels;          /* N4 / 4                                */
} gemm_job_t;

/* One chunk is one 4-column panel of B swept against all of A — or, for the
 * last chunk when N % 4 != 0, the 1..3 tail columns. Chunks partition the
 * COLUMNS of C, so every output element is written by exactly one chunk, in
 * tile_4x4's or dot_k's fixed reduction order; which thread ran the chunk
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
    const size_t Ms = j->M, Ns = j->N, Ks = j->K, M4 = j->M4;
    const float *A = j->A, *B = j->B, *bias = j->bias;
    float *C = j->C;

    if ((size_t)chunk < j->n_panels) {
        const size_t n0 = (size_t)chunk * 4;
        const float *b0 = B + (n0 + 0) * Ks, *b1 = B + (n0 + 1) * Ks,
                    *b2 = B + (n0 + 2) * Ks, *b3 = B + (n0 + 3) * Ks;
        for (size_t m0 = 0; m0 < M4; m0 += 4)
            tile_4x4(C + m0 * Ns + n0, Ns,
                     A + (m0 + 0) * Ks, A + (m0 + 1) * Ks,
                     A + (m0 + 2) * Ks, A + (m0 + 3) * Ks,
                     b0, b1, b2, b3, Ks);
        for (size_t m = M4; m < Ms; m++) {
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
    j.M4 = j.M & ~(size_t)3;
    j.N4 = j.N & ~(size_t)3;
    j.n_panels = j.N4 / 4;
    const int n_chunks = (int)j.n_panels + (j.N4 != j.N ? 1 : 0);
    tc_pool_run(pool, gemm_chunk, &j, n_chunks);
}

void tc_gemm(float *C, const float *A, const float *B,
             int M, int N, int K, bool b_transposed, tc_pool_t *pool)
{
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
    gemm_bt(y, x, W, bias, M, N, K, pool);
}

#else /* no kernel written for this ISA yet — see gemm.h */

void tc_gemm(float *C, const float *A, const float *B,
             int M, int N, int K, bool b_transposed, tc_pool_t *pool)
{
    (void)pool;
    tc_ref_gemm(C, A, B, M, N, K, b_transposed);
}

void tc_linear(float *y, const float *x, const float *W, const float *bias,
               int M, int N, int K, tc_pool_t *pool)
{
    tc_gemm(y, x, W, M, N, K, true, pool);
    if (bias != NULL)
        for (size_t m = 0; m < (size_t)M; m++) {
            float *row = y + m * (size_t)N;
            for (size_t n = 0; n < (size_t)N; n++) row[n] += bias[n];
        }
}

#endif /* __ARM_NEON */
