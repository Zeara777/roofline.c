/* gemm_avx2.h — the AVX2 + FMA + F16C primitives behind gemm.c. Private to it:
 * gemm.c includes this in place of its NEON primitives, and everything above
 * them — panels, chunks, the pool, the refusals — is the same code on both
 * ISAs. So is every contract in gemm.h, scratch size included.
 *
 * What differs is the arithmetic order: 8 lanes per accumulator where NEON has
 * 4, so the two ISAs' results differ in their last bits. Each is gated against
 * the scalar reference on its own; neither is compared with the other.
 *
 * STATUS: gated for CORRECTNESS on the x86 build, which this project has so far
 * run only under Rosetta 2 on an M1 (`make X86=avx2`). The register counts
 * below are arithmetic; no throughput has been measured on x86 hardware
 * (docs/X86_PORT.md). */
#ifndef TC_GEMM_AVX2_H
#define TC_GEMM_AVX2_H

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "quant.h"

/* Rows of A per tile. See tile_3x4. */
#define TILE_M 3

/* The eight lanes, summed in one fixed order: halves, then pairs, then the
 * last two. */
static inline float hsum8(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* The four accumulators of a dot, combined in the order every dot here uses. */
static inline float sum4(__m256 s0, __m256 s1, __m256 s2, __m256 s3)
{
    return hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

/* Dot product of two contiguous K-vectors: gemm.c's dot_k, eight lanes wide.
 * The reduction order is a function of K alone. */
static float dot_k(const float *a, const float *b, size_t K)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t k = 0;
    for (; k + 32 <= K; k += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),      _mm256_loadu_ps(b + k),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8),  _mm256_loadu_ps(b + k + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 16), _mm256_loadu_ps(b + k + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 24), _mm256_loadu_ps(b + k + 24), s3);
    }
    for (; k + 8 <= K; k += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
    float r = sum4(s0, s1, s2, s3);
    for (; k < K; k++) r += a[k] * b[k];
    return r;
}

/* The register tile: 3 rows of A by the panel's 4 rows of B. NEON's 4x4 does
 * not fit here — sixteen accumulators would be all sixteen ymm registers, with
 * none left for an operand. 3x4 is twelve accumulators, three rows of A held
 * in registers and one register for the B row in flight: sixteen exactly. And
 * twelve independent chains are enough to run two FMA ports at throughput at
 * up to 6 cycles of latency (DERIVED from the published 4-5; not measured).
 * Keeping the 4 on B's side keeps the panels, the chunks and the scratch
 * contract the same on both ISAs. */
static void tile_3x4(float *C, size_t ldc,
                     const float *a0, const float *a1, const float *a2,
                     const float *b0, const float *b1,
                     const float *b2, const float *b3, size_t K)
{
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c02 = c00, c03 = c00,
           c10 = c00, c11 = c00, c12 = c00, c13 = c00,
           c20 = c00, c21 = c00, c22 = c00, c23 = c00;
    size_t k = 0;
    for (; k + 8 <= K; k += 8) {
        const __m256 va0 = _mm256_loadu_ps(a0 + k), va1 = _mm256_loadu_ps(a1 + k),
                     va2 = _mm256_loadu_ps(a2 + k);
        __m256 vb = _mm256_loadu_ps(b0 + k);
        c00 = _mm256_fmadd_ps(va0, vb, c00);
        c10 = _mm256_fmadd_ps(va1, vb, c10);
        c20 = _mm256_fmadd_ps(va2, vb, c20);
        vb = _mm256_loadu_ps(b1 + k);
        c01 = _mm256_fmadd_ps(va0, vb, c01);
        c11 = _mm256_fmadd_ps(va1, vb, c11);
        c21 = _mm256_fmadd_ps(va2, vb, c21);
        vb = _mm256_loadu_ps(b2 + k);
        c02 = _mm256_fmadd_ps(va0, vb, c02);
        c12 = _mm256_fmadd_ps(va1, vb, c12);
        c22 = _mm256_fmadd_ps(va2, vb, c22);
        vb = _mm256_loadu_ps(b3 + k);
        c03 = _mm256_fmadd_ps(va0, vb, c03);
        c13 = _mm256_fmadd_ps(va1, vb, c13);
        c23 = _mm256_fmadd_ps(va2, vb, c23);
    }
    float r00 = hsum8(c00), r01 = hsum8(c01), r02 = hsum8(c02), r03 = hsum8(c03),
          r10 = hsum8(c10), r11 = hsum8(c11), r12 = hsum8(c12), r13 = hsum8(c13),
          r20 = hsum8(c20), r21 = hsum8(c21), r22 = hsum8(c22), r23 = hsum8(c23);
    for (; k < K; k++) {
        const float x0 = a0[k], x1 = a1[k], x2 = a2[k];
        const float y0 = b0[k], y1 = b1[k], y2 = b2[k], y3 = b3[k];
        r00 += x0 * y0; r01 += x0 * y1; r02 += x0 * y2; r03 += x0 * y3;
        r10 += x1 * y0; r11 += x1 * y1; r12 += x1 * y2; r13 += x1 * y3;
        r20 += x2 * y0; r21 += x2 * y1; r22 += x2 * y2; r23 += x2 * y3;
    }
    C[0 * ldc + 0] = r00; C[0 * ldc + 1] = r01; C[0 * ldc + 2] = r02; C[0 * ldc + 3] = r03;
    C[1 * ldc + 0] = r10; C[1 * ldc + 1] = r11; C[1 * ldc + 2] = r12; C[1 * ldc + 3] = r13;
    C[2 * ldc + 0] = r20; C[2 * ldc + 1] = r21; C[2 * ldc + 2] = r22; C[2 * ldc + 3] = r23;
}

/* TILE_M contiguous rows of A against a 4-row panel: what gemm.c calls. */
static inline void tile_rows(float *C, size_t ldc, const float *a,
                             const float *b0, const float *b1,
                             const float *b2, const float *b3, size_t K)
{
    tile_3x4(C, ldc, a, a + K, a + 2 * K, b0, b1, b2, b3, K);
}

/* ---- quantized weights ---------------------------------------------------
 *
 * The two primitives per format that gemm.c describes: decode a row into fp32,
 * and dot a row against x without storing it. The decoded values are the
 * reference's own (every product exact, quant.h), and the dots feed dot_k's
 * four accumulators in dot_k's order — 32 weights a step, which is one Q8_0
 * block, one Q4_K sub-block, or two Q6_K sub-blocks — so here too the result
 * is the same bits as tc_linear on the dequantized matrix. */

/* `s` += eight inputs at `a` times the eight weights `w`. */
#define FMA_IN(s, a, w) ((s) = _mm256_fmadd_ps(_mm256_loadu_ps(a), (w), (s)))

/* One or two f16s at `p` (n = 2 or 4 bytes) by the hardware conversion; exact,
 * as tc_f16_to_f32 is, except that a signaling NaN comes back quiet. */
static inline __m128 f16_load(const unsigned char *p, size_t n)
{
    uint32_t h = 0;
    memcpy(&h, p, n);
    return _mm_cvtph_ps(_mm_cvtsi32_si128((int)h));
}

/* The low eight bytes of q as int8, or as uint8, widened to fp32. */
static inline __m256 s8_to_f32(__m128i q) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)); }
static inline __m256 u8_to_f32(__m128i q) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q)); }

/* Sixteen int8 codes times one scale: Q8_0's half block, Q6_K's sub-block. */
static inline void s8_decode16(__m128i q, __m256 d, __m256 *w0, __m256 *w1)
{
    *w0 = _mm256_mul_ps(s8_to_f32(q), d);
    *w1 = _mm256_mul_ps(s8_to_f32(_mm_srli_si128(q, 8)), d);
}

static inline __m128i load16(const unsigned char *p)
{
    return _mm_loadu_si128((const __m128i *)(const void *)p);
}
static inline __m256i load32(const unsigned char *p)
{
    return _mm256_loadu_si256((const __m256i *)(const void *)p);
}

/* Q8_0, one block: 32 weights as four vectors. */
static inline void q8_0_block(const unsigned char *blk, __m256 w[4])
{
    const __m256 d = _mm256_broadcastss_ps(f16_load(blk, 2));
    s8_decode16(load16(blk + 2),  d, &w[0], &w[1]);
    s8_decode16(load16(blk + 18), d, &w[2], &w[3]);
}

static void q8_0_decode_row(float *dst, const unsigned char *row, size_t K)
{
    for (size_t b = 0; b < K / 32; b++) {
        __m256 w[4];
        q8_0_block(row + b * 34, w);
        for (size_t i = 0; i < 4; i++) _mm256_storeu_ps(dst + b * 32 + 8 * i, w[i]);
    }
}

static float q8_0_dot(const float *a, const unsigned char *row, size_t K)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (size_t b = 0; b < K / 32; b++, a += 32) {
        __m256 w[4];
        q8_0_block(row + b * 34, w);
        FMA_IN(s0, a, w[0]);      FMA_IN(s1, a + 8, w[1]);
        FMA_IN(s2, a + 16, w[2]); FMA_IN(s3, a + 24, w[3]);
    }
    return sum4(s0, s1, s2, s3);
}

/* Q4_K, one sub-block s: the 32 nibbles in the bytes of n, as fma(q, d*sc,
 * -dmin*m) — one rounding, where the reference's subtraction has it. */
static inline void q4_k_sub(const unsigned char *blk, unsigned s, __m256i n,
                            float d, float dmin, __m256 w[4])
{
    unsigned sc, m;
    tc_q4_k_scale_min(blk + 4, s, &sc, &m);
    const __m256 d1  = _mm256_set1_ps(d * (float)sc);
    const __m256 nm1 = _mm256_set1_ps(-(dmin * (float)m));
    const __m128i lo = _mm256_castsi256_si128(n), hi = _mm256_extracti128_si256(n, 1);
    w[0] = _mm256_fmadd_ps(u8_to_f32(lo), d1, nm1);
    w[1] = _mm256_fmadd_ps(u8_to_f32(_mm_srli_si128(lo, 8)), d1, nm1);
    w[2] = _mm256_fmadd_ps(u8_to_f32(hi), d1, nm1);
    w[3] = _mm256_fmadd_ps(u8_to_f32(_mm_srli_si128(hi, 8)), d1, nm1);
}

/* Q4_K, 64-weight group g: sub-block 2g from the low nibbles, 2g+1 from the
 * high ones. There is no byte shift; the 16-bit one drags in a neighbour's
 * bits and the mask drops them. */
static inline void q4_k_group(const unsigned char *blk, unsigned g,
                              float d, float dmin, __m256 w[8])
{
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m256i v = load32(blk + 16 + 32 * g);
    q4_k_sub(blk, 2 * g,     _mm256_and_si256(v, low4), d, dmin, w);
    q4_k_sub(blk, 2 * g + 1, _mm256_and_si256(_mm256_srli_epi16(v, 4), low4), d, dmin, w + 4);
}

static void q4_k_decode_row(float *dst, const unsigned char *row, size_t K)
{
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 144;
        const __m128 f = f16_load(blk, 4);
        const float d = _mm_cvtss_f32(f), dmin = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 1));
        for (unsigned g = 0; g < 4; g++, dst += 64) {
            __m256 w[8];
            q4_k_group(blk, g, d, dmin, w);
            for (size_t i = 0; i < 8; i++) _mm256_storeu_ps(dst + 8 * i, w[i]);
        }
    }
}

static float q4_k_dot(const float *a, const unsigned char *row, size_t K)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 144;
        const __m128 f = f16_load(blk, 4);
        const float d = _mm_cvtss_f32(f), dmin = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 1));
        for (unsigned g = 0; g < 4; g++, a += 64) {
            __m256 w[8];
            q4_k_group(blk, g, d, dmin, w);
            FMA_IN(s0, a, w[0]);      FMA_IN(s1, a + 8, w[1]);
            FMA_IN(s2, a + 16, w[2]); FMA_IN(s3, a + 24, w[3]);
            FMA_IN(s0, a + 32, w[4]); FMA_IN(s1, a + 40, w[5]);
            FMA_IN(s2, a + 48, w[6]); FMA_IN(s3, a + 56, w[7]);
        }
    }
    return sum4(s0, s1, s2, s3);
}

/* Q6_K, one half h of a superblock: its 128 codes as four 32-byte parts. The
 * qh byte over lane l carries part p's top bits at 2p; each shift brings them
 * to bits 4-5, above the nibble. */
static inline void q6_k_codes(const unsigned char *blk, size_t h, __m256i q[4])
{
    const __m256i low4 = _mm256_set1_epi8(0x0F), top2 = _mm256_set1_epi8(0x30);
    const __m256i bias = _mm256_set1_epi8(32);
    const __m256i v0 = load32(blk + 64 * h), v1 = load32(blk + 64 * h + 32);
    const __m256i t  = load32(blk + 128 + 32 * h);
    const __m256i p0 = _mm256_or_si256(_mm256_and_si256(v0, low4),
                                       _mm256_and_si256(_mm256_slli_epi16(t, 4), top2));
    const __m256i p1 = _mm256_or_si256(_mm256_and_si256(v1, low4),
                                       _mm256_and_si256(_mm256_slli_epi16(t, 2), top2));
    const __m256i p2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 4), low4),
                                       _mm256_and_si256(t, top2));
    const __m256i p3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v1, 4), low4),
                                       _mm256_and_si256(_mm256_srli_epi16(t, 2), top2));
    q[0] = _mm256_sub_epi8(p0, bias);
    q[1] = _mm256_sub_epi8(p1, bias);
    q[2] = _mm256_sub_epi8(p2, bias);
    q[3] = _mm256_sub_epi8(p3, bias);
}

/* Part p of half h: 32 weights, sub-blocks 8h + 2p and the next. */
static inline void q6_k_part(const unsigned char *blk, size_t h, size_t p, __m256i q,
                             float d, __m256 w[4])
{
    const signed char *sc = (const signed char *)(blk + 192) + 8 * h + 2 * p;
    s8_decode16(_mm256_castsi256_si128(q), _mm256_set1_ps(d * (float)sc[0]), &w[0], &w[1]);
    s8_decode16(_mm256_extracti128_si256(q, 1), _mm256_set1_ps(d * (float)sc[1]), &w[2], &w[3]);
}

static void q6_k_decode_row(float *dst, const unsigned char *row, size_t K)
{
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 210;
        const float d = _mm_cvtss_f32(f16_load(blk + 208, 2));
        for (size_t h = 0; h < 2; h++) {
            __m256i q[4];
            q6_k_codes(blk, h, q);
            for (size_t p = 0; p < 4; p++, dst += 32) {
                __m256 w[4];
                q6_k_part(blk, h, p, q[p], d, w);
                for (size_t i = 0; i < 4; i++) _mm256_storeu_ps(dst + 8 * i, w[i]);
            }
        }
    }
}

static float q6_k_dot(const float *a, const unsigned char *row, size_t K)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (size_t b = 0; b < K / 256; b++) {
        const unsigned char *blk = row + b * 210;
        const float d = _mm_cvtss_f32(f16_load(blk + 208, 2));
        for (size_t h = 0; h < 2; h++) {
            __m256i q[4];
            q6_k_codes(blk, h, q);
            for (size_t p = 0; p < 4; p++, a += 32) {
                __m256 w[4];
                q6_k_part(blk, h, p, q[p], d, w);
                FMA_IN(s0, a, w[0]);      FMA_IN(s1, a + 8, w[1]);
                FMA_IN(s2, a + 16, w[2]); FMA_IN(s3, a + 24, w[3]);
            }
        }
    }
    return sum4(s0, s1, s2, s3);
}

#endif /* TC_GEMM_AVX2_H */
