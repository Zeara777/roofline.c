/* gemm.h — stage 02's first optimized kernel: fp32 GEMM.
 *
 * Same contract as tc_ref_gemm / tc_ref_linear in ops.h. The reference is the
 * definition of the op; this kernel is gated against it (tests/test_gemm.c)
 * and is never the thing another kernel is checked against.
 *
 * Deterministic by construction: the reduction order of every output element
 * is a fixed function of (M, N, K) and nothing else — not thread count, not
 * data — so a given input produces the same bits on every call. Threading
 * partitions whole output elements (4-column panels of C) rather than
 * splitting K, which keeps that property (ARCHITECTURE.md §1): the result on
 * a pool of any size is memcmp-identical to the result on none, and
 * test_gemm gates exactly that.
 *
 * NEON (gemm.c) and AVX2 + FMA (gemm_avx2.h) have written kernels; the two
 * reduce over different lane counts, so their bits differ from each other, and
 * each is gated against the reference on its own.
 *
 * On an ISA without a written kernel these delegate to the reference. That is
 * deliberate: a "portable optimized" path nobody has measured would be a
 * claim, and this repository only ships measurements. The pool is unused
 * there — the reference is never threaded (ops.h).
 */
#ifndef TC_GEMM_H
#define TC_GEMM_H

#include <stdbool.h>
#include <stddef.h>

#include "gguf.h"
#include "pool.h"

/* C[M,N] = A[M,K] * B, where B is [K,N], or [N,K] when b_transposed.
 * Only the b_transposed case — the nn.Linear layout, and every hot matmul in
 * the ViT — is optimized; the other delegates to the reference (its one call
 * site is the [1,d_out] projection, ~0.001% of an encode), pool or no pool.
 * A negative dimension is refused, here and in tc_linear: the call returns
 * having read and written nothing.
 * `pool` may be NULL: the kernel then runs on the caller. */
void tc_gemm(float *C, const float *A, const float *B,
             int M, int N, int K, bool b_transposed, tc_pool_t *pool);

/* y[M,N] = x[M,K] * W[N,K]^T + b[N].  bias may be NULL; pool may be NULL.
 * The bias is added inside each panel's chunk while the tile is still in
 * cache — one float add per element either way, the same bits as a second
 * pass. */
void tc_linear(float *y, const float *x, const float *W, const float *bias,
               int M, int N, int K, tc_pool_t *pool);

/* ---- the same linear, with W left in its ggml blocks -------------------
 *
 * y[M,N] = x[M,K] * W^T + b, W stored as N rows of tc_quant_row_bytes(wt, K)
 * bytes — the mapping itself. The DEFINITION is tc_ref_linear_q (quant.h);
 * this is gated against it, and refuses exactly what it refuses (false, y
 * untouched): a type without a kernel, a negative dimension, K that is not
 * whole blocks — and, here only, a NULL scratch the shape needs.
 *
 * No tensor is ever converted. Each chunk decodes what it is about to use and
 * nothing more, so the weights stay at their stored size in memory, which is
 * the point of storing them quantized (ARCHITECTURE.md §4):
 *
 *   M >= 4 (prefill, the ViT's 257 rows): a 4-row panel of W is decoded into
 *   the thread's scratch — 4*K floats, ~16 KiB at K = 1024, L1-resident — and
 *   swept against every row of x by the fp32 GEMM's own 4x4 tile. Decoding is
 *   then 1/M of the work.
 *
 *   M < 4 (an LM's decode, the GEMV): no panel. Each weight is decoded in
 *   registers and consumed by the FMA that needs it, straight off the blocks,
 *   because here every weight is used once and the job is to stream W.
 *
 * Every weight of these formats is exact in fp32 (quant.h), and both paths add
 * the products in the fp32 GEMM's own order — so the result is the same bits
 * as tc_linear on the dequantized matrix, a structural property test_quant
 * also gates. Chunks are 4-column panels of y, as in tc_linear, so the bits do
 * not depend on the pool either.
 *
 * scratch: tc_linear_q_scratch_floats(M, K, tc_pool_size(pool)) floats, or
 * NULL when that is 0 (M < 4). */
size_t tc_linear_q_scratch_floats(int M, int K, int n_threads);

bool tc_linear_q(float *y, const float *x, const void *W, ggml_type_t wt,
                 const float *bias, int M, int N, int K,
                 float *scratch, tc_pool_t *pool);

#endif /* TC_GEMM_H */
