#include "mha.h"

#include "ops.h"

#include <limits.h>
#include <math.h>

/* Query rows softmaxed together. Four is what the register file allows at both
 * ends of the kernel: phase 1 wants 4x4 accumulators reducing over head_dim,
 * and phase 3 wants 4 rows x 4 vectors of head_dim — sixteen either way, which
 * is also the number of independent chains the M1's four FMA pipes need to run
 * at throughput instead of latency (gemm.c says the same thing at more
 * length). Eight rows would need 32 accumulators and spill. */
#define STRIP 4

/* Strips per pool chunk. A chunk is (head, STRIP*STRIPS_PER_CHUNK query rows):
 * 32 rows is ~45 us of work at the ViT shape (4 * 32 * 257 * 64 * 2 flops at
 * 47 GFLOP/s), enough to make the atomic claim per chunk negligible, and
 * 16 heads x 9 groups = 144 chunks per layer is enough for the fast cores to
 * take more than their share. Only the claiming granularity depends on it;
 * the rows a strip covers, and so the bits, do not. */
#define STRIPS_PER_CHUNK 8

size_t tc_mha_scratch_floats(int T, int n_threads)
{
    if (T <= 0 || n_threads <= 0) return 0;
    /* Deliberately not ISA-dependent — see mha.h. The reference needs only T,
     * but a caller's arena budget must not change shape with the ISA. */
    return (size_t)STRIP * (size_t)T * (size_t)n_threads;
}

/* As gemm.c: each ISA supplies the phases' primitives, and the strips and
 * chunks below them are one body. NEON's are here; AVX2's in mha_avx2.h. */
#if defined(__ARM_NEON) || (defined(__AVX2__) && defined(__FMA__))

#if !defined(__ARM_NEON)
#include "mha_avx2.h"
#else

#include <arm_neon.h>
#include <stddef.h>

/* Key positions per scores tile. */
#define TILE_KEYS 4

/* Dot product of two contiguous head_dim-vectors — the edge kernel, for the
 * query rows and key positions a 4x4 tile does not cover. Four accumulators so
 * the FMA pipeline is not stalled on its own latency; the combine order is
 * fixed and the scalar tail is appended after the vector sum, so the reduction
 * order is a function of head_dim alone. (gemm.c has the same function for the
 * same reason; it stays private to each kernel rather than becoming a shared
 * header, so that neither kernel's reduction order can be changed from under
 * it by work on the other.) */
static float dot_hd(const float *a, const float *b, size_t hd)
{
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    size_t d = 0;
    for (; d + 16 <= hd; d += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d),      vld1q_f32(b + d));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4),  vld1q_f32(b + d + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + d + 8),  vld1q_f32(b + d + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + d + 12), vld1q_f32(b + d + 12));
    }
    for (; d + 4 <= hd; d += 4)
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), vld1q_f32(b + d));
    float r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; d < hd; d++) r += a[d] * b[d];
    return r;
}

/* Phase 1, the scores tile: four query rows against four key positions,
 * reduced over head_dim. Sixteen independent accumulators, 16 FMAs per 8
 * loads — the shape of gemm.c's tile, but with K fixed at head_dim (64 here,
 * not 1024) and the scale folded into the stores rather than left to a second
 * pass over the T*T scores.
 *
 * S is the strip's scratch at key offset sj, and lds is T: element (r, j)
 * lands at S[r*lds + j], which is row r's scratch at key sj+j. */
static void score_tile(float *S, size_t lds,
                       const float *q0, const float *q1,
                       const float *q2, const float *q3,
                       const float *k0, const float *k1,
                       const float *k2, const float *k3,
                       size_t hd, float scale)
{
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = c00, c02 = c00, c03 = c00,
                c10 = c00, c11 = c00, c12 = c00, c13 = c00,
                c20 = c00, c21 = c00, c22 = c00, c23 = c00,
                c30 = c00, c31 = c00, c32 = c00, c33 = c00;
    size_t d = 0;
    for (; d + 4 <= hd; d += 4) {
        const float32x4_t vq0 = vld1q_f32(q0 + d), vq1 = vld1q_f32(q1 + d),
                          vq2 = vld1q_f32(q2 + d), vq3 = vld1q_f32(q3 + d);
        const float32x4_t vk0 = vld1q_f32(k0 + d), vk1 = vld1q_f32(k1 + d),
                          vk2 = vld1q_f32(k2 + d), vk3 = vld1q_f32(k3 + d);
        c00 = vfmaq_f32(c00, vq0, vk0); c01 = vfmaq_f32(c01, vq0, vk1);
        c02 = vfmaq_f32(c02, vq0, vk2); c03 = vfmaq_f32(c03, vq0, vk3);
        c10 = vfmaq_f32(c10, vq1, vk0); c11 = vfmaq_f32(c11, vq1, vk1);
        c12 = vfmaq_f32(c12, vq1, vk2); c13 = vfmaq_f32(c13, vq1, vk3);
        c20 = vfmaq_f32(c20, vq2, vk0); c21 = vfmaq_f32(c21, vq2, vk1);
        c22 = vfmaq_f32(c22, vq2, vk2); c23 = vfmaq_f32(c23, vq2, vk3);
        c30 = vfmaq_f32(c30, vq3, vk0); c31 = vfmaq_f32(c31, vq3, vk1);
        c32 = vfmaq_f32(c32, vq3, vk2); c33 = vfmaq_f32(c33, vq3, vk3);
    }
    float r00 = vaddvq_f32(c00), r01 = vaddvq_f32(c01),
          r02 = vaddvq_f32(c02), r03 = vaddvq_f32(c03),
          r10 = vaddvq_f32(c10), r11 = vaddvq_f32(c11),
          r12 = vaddvq_f32(c12), r13 = vaddvq_f32(c13),
          r20 = vaddvq_f32(c20), r21 = vaddvq_f32(c21),
          r22 = vaddvq_f32(c22), r23 = vaddvq_f32(c23),
          r30 = vaddvq_f32(c30), r31 = vaddvq_f32(c31),
          r32 = vaddvq_f32(c32), r33 = vaddvq_f32(c33);
    for (; d < hd; d++) {
        const float x0 = q0[d], x1 = q1[d], x2 = q2[d], x3 = q3[d];
        const float y0 = k0[d], y1 = k1[d], y2 = k2[d], y3 = k3[d];
        r00 += x0 * y0; r01 += x0 * y1; r02 += x0 * y2; r03 += x0 * y3;
        r10 += x1 * y0; r11 += x1 * y1; r12 += x1 * y2; r13 += x1 * y3;
        r20 += x2 * y0; r21 += x2 * y1; r22 += x2 * y2; r23 += x2 * y3;
        r30 += x3 * y0; r31 += x3 * y1; r32 += x3 * y2; r33 += x3 * y3;
    }
    S[0 * lds + 0] = r00 * scale; S[0 * lds + 1] = r01 * scale;
    S[0 * lds + 2] = r02 * scale; S[0 * lds + 3] = r03 * scale;
    S[1 * lds + 0] = r10 * scale; S[1 * lds + 1] = r11 * scale;
    S[1 * lds + 2] = r12 * scale; S[1 * lds + 3] = r13 * scale;
    S[2 * lds + 0] = r20 * scale; S[2 * lds + 1] = r21 * scale;
    S[2 * lds + 2] = r22 * scale; S[2 * lds + 3] = r23 * scale;
    S[3 * lds + 0] = r30 * scale; S[3 * lds + 1] = r31 * scale;
    S[3 * lds + 2] = r32 * scale; S[3 * lds + 3] = r33 * scale;
}

/* A strip against the TILE_KEYS keys from k on, Ds apart: what a chunk calls. */
static inline void score_keys(float *S, size_t lds,
                              const float *q0, const float *q1,
                              const float *q2, const float *q3,
                              const float *k, size_t Ds, size_t hd, float scale)
{
    score_tile(S, lds, q0, q1, q2, q3, k, k + Ds, k + 2 * Ds, k + 3 * Ds, hd, scale);
}

/* Phase 2, in place over row[0..T): max-subtract, exp, normalize.
 *
 * The exp loop and its sum are in the REFERENCE'S order and precision — a
 * double accumulator, swept s ascending, and one float reciprocal — so this
 * phase reproduces tc_ref_mha's softmax bit for bit given the same scores, and
 * contributes nothing to the measured difference between the two kernels. That
 * is on purpose: it leaves the score dot products as the only reassociation in
 * the kernel, so test_mha's tolerance is reporting one thing and not three.
 *
 * libm's expf is kept rather than approximated. It is a MEASURED 2.63 ns/call
 * and the forward does n_head*T*T of them per layer, which is 0.067 s of the
 * 0.77 s this kernel was written to attack — 8.7%, and the only part of it
 * that an approximation could reach, at the cost of an accuracy claim this
 * kernel would then have to carry. The max is taken vector-wise, which is
 * order-independent for the finite inputs the gate feeds it. */
static void softmax_row(float *row, size_t T)
{
    if (T == 0) return;

    float mx = -INFINITY;
    size_t s = 0;
    if (T >= 4) {
        float32x4_t m = vld1q_f32(row);
        for (s = 4; s + 4 <= T; s += 4) m = vmaxq_f32(m, vld1q_f32(row + s));
        mx = vmaxvq_f32(m);
    }
    for (; s < T; s++) if (row[s] > mx) mx = row[s];

    double sum = 0.0;
    for (s = 0; s < T; s++) {
        row[s] = expf(row[s] - mx);
        sum += (double)row[s];
    }
    const float inv = (float)(1.0 / sum);

    const float32x4_t vinv = vdupq_n_f32(inv);
    for (s = 0; s + 4 <= T; s += 4)
        vst1q_f32(row + s, vmulq_f32(vld1q_f32(row + s), vinv));
    for (; s < T; s++) row[s] *= inv;
}

/* Phase 3: o_r[0..hd) = sum_s w_r[s] * v[s][0..hd), four output rows at once.
 *
 * head_dim is walked in chunks of 16 so that four rows x four vectors is again
 * sixteen accumulators, each fed by one value row load shared across all four
 * query rows — the reuse that makes this worth tiling at all. Each output
 * element accumulates over s ASCENDING, which is the reference's own order, so
 * this phase does not reassociate either. */
static void accum_v_4(float *o0, float *o1, float *o2, float *o3,
                      const float *w0, const float *w1,
                      const float *w2, const float *w3,
                      const float *vh, size_t Ds, size_t hd, size_t T)
{
    size_t d = 0;
    for (; d + 16 <= hd; d += 16) {
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00,
                    a10 = a00, a11 = a00, a12 = a00, a13 = a00,
                    a20 = a00, a21 = a00, a22 = a00, a23 = a00,
                    a30 = a00, a31 = a00, a32 = a00, a33 = a00;
        for (size_t s = 0; s < T; s++) {
            const float *vp = vh + s * Ds + d;
            const float32x4_t v0 = vld1q_f32(vp),     v1 = vld1q_f32(vp + 4),
                              v2 = vld1q_f32(vp + 8), v3 = vld1q_f32(vp + 12);
            const float x0 = w0[s], x1 = w1[s], x2 = w2[s], x3 = w3[s];
            a00 = vfmaq_n_f32(a00, v0, x0); a01 = vfmaq_n_f32(a01, v1, x0);
            a02 = vfmaq_n_f32(a02, v2, x0); a03 = vfmaq_n_f32(a03, v3, x0);
            a10 = vfmaq_n_f32(a10, v0, x1); a11 = vfmaq_n_f32(a11, v1, x1);
            a12 = vfmaq_n_f32(a12, v2, x1); a13 = vfmaq_n_f32(a13, v3, x1);
            a20 = vfmaq_n_f32(a20, v0, x2); a21 = vfmaq_n_f32(a21, v1, x2);
            a22 = vfmaq_n_f32(a22, v2, x2); a23 = vfmaq_n_f32(a23, v3, x2);
            a30 = vfmaq_n_f32(a30, v0, x3); a31 = vfmaq_n_f32(a31, v1, x3);
            a32 = vfmaq_n_f32(a32, v2, x3); a33 = vfmaq_n_f32(a33, v3, x3);
        }
        vst1q_f32(o0 + d, a00); vst1q_f32(o0 + d + 4, a01);
        vst1q_f32(o0 + d + 8, a02); vst1q_f32(o0 + d + 12, a03);
        vst1q_f32(o1 + d, a10); vst1q_f32(o1 + d + 4, a11);
        vst1q_f32(o1 + d + 8, a12); vst1q_f32(o1 + d + 12, a13);
        vst1q_f32(o2 + d, a20); vst1q_f32(o2 + d + 4, a21);
        vst1q_f32(o2 + d + 8, a22); vst1q_f32(o2 + d + 12, a23);
        vst1q_f32(o3 + d, a30); vst1q_f32(o3 + d + 4, a31);
        vst1q_f32(o3 + d + 8, a32); vst1q_f32(o3 + d + 12, a33);
    }
    for (; d + 4 <= hd; d += 4) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (size_t s = 0; s < T; s++) {
            const float32x4_t vv = vld1q_f32(vh + s * Ds + d);
            a0 = vfmaq_n_f32(a0, vv, w0[s]); a1 = vfmaq_n_f32(a1, vv, w1[s]);
            a2 = vfmaq_n_f32(a2, vv, w2[s]); a3 = vfmaq_n_f32(a3, vv, w3[s]);
        }
        vst1q_f32(o0 + d, a0); vst1q_f32(o1 + d, a1);
        vst1q_f32(o2 + d, a2); vst1q_f32(o3 + d, a3);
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

/* Phase 3 for one output row. */
static void accum_v_1(float *o, const float *w, const float *vh,
                      size_t Ds, size_t hd, size_t T)
{
    size_t d = 0;
    for (; d + 4 <= hd; d += 4) {
        float32x4_t a = vdupq_n_f32(0.0f);
        for (size_t s = 0; s < T; s++)
            a = vfmaq_n_f32(a, vld1q_f32(vh + s * Ds + d), w[s]);
        vst1q_f32(o + d, a);
    }
    for (; d < hd; d++) {
        float a = 0.0f;
        for (size_t s = 0; s < T; s++) a += w[s] * vh[s * Ds + d];
        o[d] = a;
    }
}

#endif /* __ARM_NEON */

/* One query row, start to finish: the path for the rows a strip does not cover
 * (T % STRIP of them, and all of T when T < STRIP). Vectorized but untiled —
 * there is no second row to share a key or value load with. */
static void mha_row(float *o, const float *qh, const float *kh, const float *vh,
                    size_t Ds, size_t hd, size_t T, float scale, float *scr)
{
    for (size_t s = 0; s < T; s++)
        scr[s] = dot_hd(qh, kh + s * Ds, hd) * scale;

    softmax_row(scr, T);
    accum_v_1(o, scr, vh, Ds, hd, T);
}

typedef struct {
    float       *out;
    const float *q, *k, *v;
    float       *scratch;           /* STRIP * T floats per thread           */
    size_t       T, hd, Ds;
    size_t       groups_per_head;   /* ceil(T / (STRIP * STRIPS_PER_CHUNK))  */
    float        scale;
} mha_job_t;

/* One chunk: one head, one group of up to STRIP*STRIPS_PER_CHUNK query rows.
 * Full strips go through the tiled path; the rows past the last full strip —
 * only ever in a head's last group, since groups start on a strip boundary —
 * go through mha_row, exactly the rows that went there before threading.
 * Each output row is written by one chunk, with the phases' fixed orders, so
 * the thread that ran it cannot change a bit. The thread's own slice of the
 * scratch is what makes that safe: nothing here is shared but the inputs. */
static void mha_chunk(void *ctx, int chunk, int tid)
{
    const mha_job_t *j = ctx;
    const size_t Ts = j->T, hd = j->hd, Ds = j->Ds;
    const float scale = j->scale;
    const size_t h = (size_t)chunk / j->groups_per_head;
    const size_t g = (size_t)chunk % j->groups_per_head;
    float *scratch = j->scratch + (size_t)tid * STRIP * Ts;

    const size_t off = h * hd;
    const float *qh = j->q + off, *kh = j->k + off, *vh = j->v + off;
    float *oh = j->out + off;

    const size_t t_begin = g * STRIP * STRIPS_PER_CHUNK;
    size_t t_end = t_begin + STRIP * STRIPS_PER_CHUNK;
    if (t_end > Ts) t_end = Ts;

    size_t t0 = t_begin;
    for (; t0 + STRIP <= t_end; t0 += STRIP) {
        float *w0 = scratch, *w1 = scratch + Ts,
              *w2 = scratch + 2 * Ts, *w3 = scratch + 3 * Ts;
        const float *q0 = qh + (t0 + 0) * Ds, *q1 = qh + (t0 + 1) * Ds,
                    *q2 = qh + (t0 + 2) * Ds, *q3 = qh + (t0 + 3) * Ds;

        size_t s = 0;
        for (; s + TILE_KEYS <= Ts; s += TILE_KEYS)
            score_keys(scratch + s, Ts, q0, q1, q2, q3, kh + s * Ds, Ds, hd, scale);
        for (; s < Ts; s++) {
            const float *kp = kh + s * Ds;
            w0[s] = dot_hd(q0, kp, hd) * scale;
            w1[s] = dot_hd(q1, kp, hd) * scale;
            w2[s] = dot_hd(q2, kp, hd) * scale;
            w3[s] = dot_hd(q3, kp, hd) * scale;
        }

        softmax_row(w0, Ts); softmax_row(w1, Ts);
        softmax_row(w2, Ts); softmax_row(w3, Ts);

        accum_v_4(oh + (t0 + 0) * Ds, oh + (t0 + 1) * Ds,
                  oh + (t0 + 2) * Ds, oh + (t0 + 3) * Ds,
                  w0, w1, w2, w3, vh, Ds, hd, Ts);
    }

    for (size_t t = t0; t < t_end; t++)
        mha_row(oh + t * Ds, qh + t * Ds, kh, vh, Ds, hd, Ts, scale, scratch);
}

void tc_mha(float *out, const float *q, const float *k, const float *v,
            int T, int n_head, int head_dim, float *scratch, tc_pool_t *pool)
{
    /* Degenerate shapes go to the reference rather than being special-cased
     * here, so that "what does tc_mha do at T == 0" has exactly one answer and
     * it is the definition's. */
    if (T <= 0 || n_head <= 0 || head_dim <= 0) {
        tc_ref_mha(out, q, k, v, T, n_head, head_dim, scratch);
        return;
    }

    mha_job_t j;
    j.out = out; j.q = q; j.k = k; j.v = v; j.scratch = scratch;
    j.T = (size_t)T;
    j.hd = (size_t)head_dim;
    j.Ds = (size_t)n_head * j.hd;
    j.groups_per_head = (j.T + STRIP * STRIPS_PER_CHUNK - 1) / (STRIP * STRIPS_PER_CHUNK);
    j.scale = 1.0f / sqrtf((float)head_dim);
    /* The pool counts chunks in an int. n_head * T/32 passes INT_MAX only for
     * shapes no machine holds, but a truncated count would skip work and say
     * nothing, so such a shape goes to the definition, which counts in size_t. */
    const size_t n_chunks = (size_t)n_head * j.groups_per_head;
    if (n_chunks > INT_MAX) {
        tc_ref_mha(out, q, k, v, T, n_head, head_dim, scratch);
        return;
    }
    /* One body, pool or no pool: with NULL the chunks run in order on the
     * caller, head-major — the loop order this kernel had before threading. */
    tc_pool_run(pool, mha_chunk, &j, (int)n_chunks);
}

#else /* no kernel written for this ISA yet — see mha.h */

void tc_mha(float *out, const float *q, const float *k, const float *v,
            int T, int n_head, int head_dim, float *scratch, tc_pool_t *pool)
{
    (void)pool;
    tc_ref_mha(out, q, k, v, T, n_head, head_dim, scratch);
}

#endif /* an ISA with a kernel */
