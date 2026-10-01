/* gemm.h — stage 02's first optimized kernel: fp32 GEMM.
 *
 * Same contract as tc_ref_gemm / tc_ref_linear in ops.h. The reference is the
 * definition of the op; this kernel is gated against it (tests/test_gemm.c)
 * and is never the thing another kernel is checked against.
 *
 * Deterministic by construction: the reduction order of every output element
 * is a fixed function of (M, N, K) and nothing else — not thread count, not
 * data — so a given input produces the same bits on every call. Threading,
 * when it lands, partitions whole output elements rather than splitting K,
 * which keeps that property (ARCHITECTURE.md §1).
 *
 * On an ISA without a written kernel these delegate to the reference. That is
 * deliberate: a "portable optimized" path nobody has measured would be a
 * claim, and this repository only ships measurements.
 */
#ifndef TC_GEMM_H
#define TC_GEMM_H

#include <stdbool.h>

/* C[M,N] = A[M,K] * B, where B is [K,N], or [N,K] when b_transposed.
 * Only the b_transposed case — the nn.Linear layout, and every hot matmul in
 * the ViT — is optimized; the other delegates to the reference (its one call
 * site is the [1,d_out] projection, ~0.001% of an encode). */
void tc_gemm(float *C, const float *A, const float *B,
             int M, int N, int K, bool b_transposed);

/* y[M,N] = x[M,K] * W[N,K]^T + b[N].  bias may be NULL. */
void tc_linear(float *y, const float *x, const float *W, const float *bias,
               int M, int N, int K);

#endif /* TC_GEMM_H */
