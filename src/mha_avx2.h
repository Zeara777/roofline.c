/* mha_avx2.h — the AVX2 + FMA primitives behind mha.c. Private to it: mha.c
 * includes this in place of its NEON primitives, and the strips, the chunks
 * and the scratch are the same code on both ISAs.
 *
 * The property mha.h claims holds here too: the softmax and the value
 * accumulation keep the reference's order, so the score dot products are the
 * only reassociation.
 *
 * STATUS: as gemm_avx2.h — gated for correctness, run so far only under
 * Rosetta 2, never timed on x86 hardware (docs/X86_PORT.md). */
#ifndef TC_MHA_AVX2_H
#define TC_MHA_AVX2_H

#include <immintrin.h>
#include <math.h>
#include <stddef.h>

/* Key positions per scores tile. See score_keys. */
#define TILE_KEYS 3

static inline float hsum8(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* gemm_avx2.h's dot_k, private here for the reason mha.c gives. */
static float dot_hd(const float *a, const float *b, size_t hd)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t d = 0;
    for (; d + 32 <= hd; d += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),      _mm256_loadu_ps(b + d),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8),  _mm256_loadu_ps(b + d + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), s3);
    }
    for (; d + 8 <= hd; d += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), s0);
    float r = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; d < hd; d++) r += a[d] * b[d];
    return r;
}

/* Phase 1, the scores tile: the strip's four query rows by THREE key
 * positions, `k` the first and Ds apart. Four by four needs sixteen
 * accumulators, which is every ymm register there is; four by three leaves
 * three for the keys and one for the query in flight. Element (r, j) lands at
 * S[r*lds + j]. */
static void score_keys(float *S, size_t lds,
                       const float *q0, const float *q1,
                       const float *q2, const float *q3,
                       const float *k, size_t Ds, size_t hd, float scale)
{
    const float *q[4] = { q0, q1, q2, q3 };
    const float *k0 = k, *k1 = k + Ds, *k2 = k + 2 * Ds;
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c02 = c00,
           c10 = c00, c11 = c00, c12 = c00,
           c20 = c00, c21 = c00, c22 = c00,
           c30 = c00, c31 = c00, c32 = c00;
    size_t d = 0;
    for (; d + 8 <= hd; d += 8) {
        const __m256 vk0 = _mm256_loadu_ps(k0 + d), vk1 = _mm256_loadu_ps(k1 + d),
                     vk2 = _mm256_loadu_ps(k2 + d);
        __m256 vq = _mm256_loadu_ps(q0 + d);
        c00 = _mm256_fmadd_ps(vq, vk0, c00);
        c01 = _mm256_fmadd_ps(vq, vk1, c01);
        c02 = _mm256_fmadd_ps(vq, vk2, c02);
        vq = _mm256_loadu_ps(q1 + d);
        c10 = _mm256_fmadd_ps(vq, vk0, c10);
        c11 = _mm256_fmadd_ps(vq, vk1, c11);
        c12 = _mm256_fmadd_ps(vq, vk2, c12);
        vq = _mm256_loadu_ps(q2 + d);
        c20 = _mm256_fmadd_ps(vq, vk0, c20);
        c21 = _mm256_fmadd_ps(vq, vk1, c21);
        c22 = _mm256_fmadd_ps(vq, vk2, c22);
        vq = _mm256_loadu_ps(q3 + d);
        c30 = _mm256_fmadd_ps(vq, vk0, c30);
        c31 = _mm256_fmadd_ps(vq, vk1, c31);
        c32 = _mm256_fmadd_ps(vq, vk2, c32);
    }
    float r[4][3] = {
        { hsum8(c00), hsum8(c01), hsum8(c02) },
        { hsum8(c10), hsum8(c11), hsum8(c12) },
        { hsum8(c20), hsum8(c21), hsum8(c22) },
        { hsum8(c30), hsum8(c31), hsum8(c32) },
    };
    for (; d < hd; d++)
        for (size_t i = 0; i < 4; i++) {
            const float x = q[i][d];
            r[i][0] += x * k0[d];
            r[i][1] += x * k1[d];
            r[i][2] += x * k2[d];
        }
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 3; j++) S[i * lds + j] = r[i][j] * scale;
}

/* Phase 2, in place: mha.c's softmax_row, the reference's exp loop and double
 * accumulator between a vector max and a vector scale. */
static void softmax_row(float *row, size_t T)
{
    if (T == 0) return;

    float mx = -INFINITY;
    size_t s = 0;
    if (T >= 8) {
        __m256 m = _mm256_loadu_ps(row);
        for (s = 8; s + 8 <= T; s += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(row + s));
        float lanes[8];
        _mm256_storeu_ps(lanes, m);
        for (size_t i = 0; i < 8; i++) if (lanes[i] > mx) mx = lanes[i];
    }
    for (; s < T; s++) if (row[s] > mx) mx = row[s];

    double sum = 0.0;
    for (s = 0; s < T; s++) {
        row[s] = expf(row[s] - mx);
        sum += (double)row[s];
    }
    const float inv = (float)(1.0 / sum);

    const __m256 vinv = _mm256_set1_ps(inv);
    for (s = 0; s + 8 <= T; s += 8)
        _mm256_storeu_ps(row + s, _mm256_mul_ps(_mm256_loadu_ps(row + s), vinv));
    for (; s < T; s++) row[s] *= inv;
}

/* Phase 3, four output rows, s ascending as in the reference. Sixteen floats
 * of head_dim at a time is two vectors a row: eight accumulators, two value
 * vectors and the four weights are fourteen registers. (Twenty-four floats
 * would give twelve chains, and would not divide the ViT's 64; which is faster
 * on real x86 is not measured.) */
static void accum_v_4(float *o0, float *o1, float *o2, float *o3,
                      const float *w0, const float *w1,
                      const float *w2, const float *w3,
                      const float *vh, size_t Ds, size_t hd, size_t T)
{
    size_t d = 0;
    for (; d + 16 <= hd; d += 16) {
        __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00,
               a20 = a00, a21 = a00, a30 = a00, a31 = a00;
        for (size_t s = 0; s < T; s++) {
            const float *vp = vh + s * Ds + d;
            const __m256 v0 = _mm256_loadu_ps(vp), v1 = _mm256_loadu_ps(vp + 8);
            const __m256 x0 = _mm256_broadcast_ss(w0 + s), x1 = _mm256_broadcast_ss(w1 + s),
                         x2 = _mm256_broadcast_ss(w2 + s), x3 = _mm256_broadcast_ss(w3 + s);
            a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v1, x0, a01);
            a10 = _mm256_fmadd_ps(v0, x1, a10); a11 = _mm256_fmadd_ps(v1, x1, a11);
            a20 = _mm256_fmadd_ps(v0, x2, a20); a21 = _mm256_fmadd_ps(v1, x2, a21);
            a30 = _mm256_fmadd_ps(v0, x3, a30); a31 = _mm256_fmadd_ps(v1, x3, a31);
        }
        _mm256_storeu_ps(o0 + d, a00); _mm256_storeu_ps(o0 + d + 8, a01);
        _mm256_storeu_ps(o1 + d, a10); _mm256_storeu_ps(o1 + d + 8, a11);
        _mm256_storeu_ps(o2 + d, a20); _mm256_storeu_ps(o2 + d + 8, a21);
        _mm256_storeu_ps(o3 + d, a30); _mm256_storeu_ps(o3 + d + 8, a31);
    }
    for (; d + 8 <= hd; d += 8) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t s = 0; s < T; s++) {
            const __m256 vv = _mm256_loadu_ps(vh + s * Ds + d);
            a0 = _mm256_fmadd_ps(vv, _mm256_broadcast_ss(w0 + s), a0);
            a1 = _mm256_fmadd_ps(vv, _mm256_broadcast_ss(w1 + s), a1);
            a2 = _mm256_fmadd_ps(vv, _mm256_broadcast_ss(w2 + s), a2);
            a3 = _mm256_fmadd_ps(vv, _mm256_broadcast_ss(w3 + s), a3);
        }
        _mm256_storeu_ps(o0 + d, a0); _mm256_storeu_ps(o1 + d, a1);
        _mm256_storeu_ps(o2 + d, a2); _mm256_storeu_ps(o3 + d, a3);
    }
    for (; d < hd; d++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (size_t s = 0; s < T; s++) {
            const float x = vh[s * Ds + d];
            a0 += w0[s] * x; a1 += w1[s] * x;
            a2 += w2[s] * x; a3 += w3[s] * x;
        }
        o0[d] = a0; o1[d] = a1; o2[d] = a2; o3[d] = a3;
    }
}

/* Phase 3 for a row no strip covers. */
static void accum_v_1(float *o, const float *w, const float *vh,
                      size_t Ds, size_t hd, size_t T)
{
    size_t d = 0;
    for (; d + 8 <= hd; d += 8) {
        __m256 a = _mm256_setzero_ps();
        for (size_t s = 0; s < T; s++)
            a = _mm256_fmadd_ps(_mm256_loadu_ps(vh + s * Ds + d), _mm256_broadcast_ss(w + s), a);
        _mm256_storeu_ps(o + d, a);
    }
    for (; d < hd; d++) {
        float a = 0.0f;
        for (size_t s = 0; s < T; s++) a += w[s] * vh[s * Ds + d];
        o[d] = a;
    }
}

#endif /* TC_MHA_AVX2_H */
