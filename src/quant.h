/* quant.h — a quantized weight matrix times fp32 activations: the DEFINITION.
 *
 *   y[M,N] = x[M,K] * W[N,K]^T + b[N]
 *
 * the same contract as tc_ref_linear (ops.h), except that W stays in the ggml
 * blocks the GGUF file stores. Each row of W — one output feature — is K/blck
 * whole blocks, contiguous, which is the on-disk layout (dims[0] = K is the
 * fastest axis). The pointer is the mapping itself; nothing is converted.
 *
 * Why the linear shape and not a GEMV: tc_linear is how the forward reaches
 * the matmul, and it is called with M = 257 token rows for the ViT and will be
 * called with M = 1 for an LM's decode. The GEMV is the M = 1 case of this
 * contract, so one definition serves both and the optimized kernel is gated on
 * both shapes against the same thing.
 *
 * What the op MEANS. A block type encodes each weight as a small integer and
 * per-block scales; the weight's value is what ggml's dequantization gives:
 *
 *   Q8_0   w = d * q                        d f16, q int8
 *   Q4_K   w = (d * sc) * q - (dmin * m)    d, dmin f16; sc, m 6-bit; q 4-bit
 *   Q6_K   w = (d * sc) * q                 d f16; sc int8; q 6-bit, -32 .. 31
 *
 * Every one of those products is EXACT in fp32 (an f16 significand has 11
 * bits, so d * q needs at most 11 + 8 = 19 of fp32's 24, and Q4_K's chain
 * at most 11 + 6 + 4 = 21), and the only rounding in a Q4_K weight is its one
 * subtraction. Q6_K comes closest to the edge and stays inside it: an int8
 * scale has at most 7 significant bits (-128 has one) and q at most 5 (-32
 * has one, 31 has five), so the chain needs at most 11 + 7 + 5 = 23. A
 * Q6_K weight does not round at all.
 * So each weight has exactly one fp32 value, whatever order the
 * scales are applied in and whether the compiler fuses a multiply-add (the
 * one thing the order can move is the sign of a zero weight, which no sum
 * that starts at +0 can show; every reader here uses ggml's order). The
 * reference below decodes each weight in place and accumulates in
 * tc_ref_gemm's sequential order: the same products, added in the same order,
 * as "dequantize, then tc_ref_linear". What is NOT fixed by the source is
 * whether each product is rounded before its add — C lets the compiler fuse
 * (FP_CONTRACT), and at -O2 it fuses this loop but vectorizes tc_ref_gemm's
 * multiplies and does not. MEASURED: bit-identical at -O1, ~1e-7 of
 * sum|x*w| apart at -O2. tests/test_quant.c gates that, with a tolerance.
 *
 * Like ops.h: scalar, never optimized, never vectorized, never threaded. An
 * optimized kernel is checked against this, never the other way round.
 *
 * Fail loudly on the unknown. Only the types named in tc_quant_supported()
 * have a definition here; everything else is refused with
 * `false` and y untouched, never approximated. So is a row length that is not
 * a whole number of blocks: ggml never writes one (a block cannot straddle two
 * rows), and the loader refuses such a file (gguf.c), but the kernel does not
 * rely on that.
 */
#ifndef TC_QUANT_H
#define TC_QUANT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

/* The block layouts, in bytes, as the kernels read them. test_quant checks
 * these agree with the loader's type table rather than trusting either.
 *
 *   Q8_0  { f16 d; int8 qs[32]; }                                34 bytes
 *
 *   Q4_K  { f16 d; f16 dmin; u8 scales[12]; u8 qs[128]; }       144 bytes
 *         256 weights in 8 sub-blocks of 32. Sub-block s has a 6-bit scale
 *         sc and a 6-bit min m, packed into scales[12]:
 *           s < 4:  sc = scales[s] & 63            m = scales[s+4] & 63
 *           s >= 4: sc = (scales[s+4] & 15) | (scales[s-4] >> 6) << 4
 *                   m  = (scales[s+4] >> 4) | (scales[s]   >> 6) << 4
 *         qs holds the 4-bit q in four 32-byte groups; group g (weights
 *         64g .. 64g+63) gives sub-block 2g its LOW nibbles and sub-block
 *         2g+1 its HIGH nibbles, byte i serving weights 64g+i and 64g+32+i.
 *         w = (d * sc) * q - (dmin * m).
 *
 *   Q6_K  { u8 ql[128]; u8 qh[64]; int8 scales[16]; f16 d; }    210 bytes
 *         256 weights in 16 sub-blocks of 16, scales[s] for sub-block s; no
 *         mins. Note the f16 comes LAST. q is stored as q + 32 in 6 bits: the
 *         low four in ql, the top two in qh. Each half h (weights 128h ..
 *         128h+127) has ql + 64h and qh + 32h to itself; in it, weight
 *         i = 32p + l (p = 0 .. 3, l = 0 .. 31) is
 *           low 4 bits:  ql[64h + 32(p & 1) + l], the LOW nibble for p < 2,
 *                        the HIGH nibble for p >= 2
 *           top 2 bits:  qh[32h + l] >> 2p
 *         so one qh byte serves four weights 32 apart, not four neighbours.
 *         w = (d * sc) * q.
 */
#define TC_Q8_0_QK      32
#define TC_Q8_0_BYTES   34
#define TC_Q4_K_QK     256
#define TC_Q4_K_BYTES  144
#define TC_Q6_K_QK     256
#define TC_Q6_K_BYTES  210

/* Sub-block s's 6-bit scale and min from a Q4_K block's scales[12], exactly as
 * tabulated above. Shared by the reference, dequant.c and the NEON kernel:
 * the bit-packing is the one place a reading of Q4_K can be subtly wrong, so
 * there is one copy of it, and test_quant checks it against an ENCODER
 * written separately from ggml's packing rule, on every code in every slot. */
static inline void tc_q4_k_scale_min(const unsigned char *scales, unsigned s,
                                     unsigned *sc, unsigned *m)
{
    if (s < 4) {
        *sc = scales[s] & 63u;
        *m  = scales[s + 4] & 63u;
    } else {
        *sc = (scales[s + 4] & 15u) | ((unsigned)(scales[s - 4] >> 6) << 4);
        *m  = (unsigned)(scales[s + 4] >> 4) | ((unsigned)(scales[s] >> 6) << 4);
    }
}

/* True for the block types that have a kernel: Q8_0, Q4_K and Q6_K. */
bool tc_quant_supported(ggml_type_t t);

/* Bytes in one row of K weights of type t. 0 when the type has no kernel, K is
 * negative, or K is not a whole number of blocks. */
size_t tc_quant_row_bytes(ggml_type_t t, int K);

/* y[M,N] = x[M,K] * W^T + b, W of type `wt` stored as N rows of
 * tc_quant_row_bytes(wt, K) bytes. bias may be NULL.
 *
 * Returns false, writing nothing, when wt has no kernel, a dimension is
 * negative, or K is not a multiple of the block size. M = 0 or N = 0 writes
 * nothing; K = 0 writes the bias (or zeros), as tc_ref_linear does. */
bool tc_ref_linear_q(float *y, const float *x, const void *W, ggml_type_t wt,
                     const float *bias, int M, int N, int K);

#endif /* TC_QUANT_H */
