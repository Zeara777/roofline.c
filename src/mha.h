/* mha.h — stage 02's second optimized kernel: bidirectional fp32 attention.
 *
 * Same contract as tc_ref_mha in ops.h, with one difference, below: the
 * reference is the definition of the op; this kernel is gated against it
 * (tests/test_mha.c) and is never the thing another kernel is checked against.
 *
 * Why this op, and why now: with the stage-02 GEMM in place the matmuls run at
 * 80-84% of the one-thread roof, and a profile of the warm forward (14 s of
 * 1 ms samples, `sample` on a process that re-runs the forward so the 1.2 GiB
 * mapping is resident) put tc_ref_mha second at 27% of it — 6.49 GFLOP at a
 * MEASURED 8.4 GFLOP/s, 8% of the same roof the GEMM reaches 80% of. Nothing
 * else came to 3%.
 *
 * Deterministic by construction, on the same terms as gemm.h: the reduction
 * order of every output element is a fixed function of (T, n_head, head_dim)
 * and nothing else — not thread count, not data. The softmax is computed in
 * the reference's own order, so it contributes no error at all; only the score
 * dot products reassociate. Threading partitions (head, group of query rows)
 * and never a reduction, so a pool of any size gives the bits a pool of none
 * gives; test_mha gates that with memcmp.
 *
 * SCRATCH: this kernel needs tc_mha_scratch_floats(T, n_threads) floats, NOT
 * the T that tc_ref_mha asks for — it softmaxes a strip of query rows at a
 * time so that each key and value row loaded serves four of them, and each
 * thread of the pool owns a strip's worth. Callers size their arena from the
 * function with tc_pool_size(pool), which returns the same value on every ISA
 * so that a scratch budget is not an ISA-dependent quantity.
 *
 * NEON (mha.c) and AVX2 + FMA (mha_avx2.h) have written kernels.
 *
 * On an ISA without a written kernel this delegates to the reference, for the
 * reason gemm.h gives: an unmeasured "portable optimized" path is a claim, and
 * this repository ships measurements.
 */
#ifndef TC_MHA_H
#define TC_MHA_H

#include <stddef.h>

#include "pool.h"

/* Floats tc_mha requires in `scratch`, for a given token count on a pool of
 * n_threads (tc_pool_size(pool); 1 for NULL). 0 for a nonsense argument. */
size_t tc_mha_scratch_floats(int T, int n_threads);

/* out[T, n_head*head_dim] = attention(q, k, v), heads contiguous within a row.
 * No mask — the encoder case. scale is 1/sqrt(head_dim), as in the reference.
 * `scratch` must hold tc_mha_scratch_floats(T, tc_pool_size(pool)) floats.
 * `pool` may be NULL: the kernel then runs on the caller. */
void tc_mha(float *out, const float *q, const float *k, const float *v,
            int T, int n_head, int head_dim, float *scratch, tc_pool_t *pool);

#endif /* TC_MHA_H */
