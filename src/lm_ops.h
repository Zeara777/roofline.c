/* lm_ops.h — scalar fp32 reference kernels for the causal language model.
 *
 * The ops a Llama-family block needs beyond ops.h, on the same terms: each is
 * the DEFINITION of its operation, never optimized, vectorized or threaded; raw
 * pointers and explicit dimensions; matmul-like sums accumulate in fp32 in a
 * fixed sequential order, norms and softmax reduce in double (ops.c says why).
 */
#ifndef TC_LM_OPS_H
#define TC_LM_OPS_H

#include <stdbool.h>
#include <stddef.h>

/* Per row: x / sqrt(mean(x^2) + eps) * gamma. No mean is subtracted and there
 * is no bias. out may be x. */
void tc_ref_rmsnorm(float *out, const float *x, const float *gamma,
                    int rows, int cols, float eps);

/* SiLU(gate) * up, elementwise, with SiLU(x) = x / (1 + exp(-x)). out may be
 * either input. */
void tc_ref_swiglu(float *out, const float *gate, const float *up, size_t n);

/* The angle per position of each rotated pair, in double:
 *
 *   freq[i] = base^(-2i / head_dim) / factor[i]      i < head_dim / 2
 *
 * factor is a checkpoint's own long-context table (rope_freqs.weight) or NULL. */
void tc_ref_rope_freqs(double *freq, int head_dim, double base, const float *factor);

/* Rotary position embedding, in place. x is [T, n_head * head_dim]; row t is at
 * position pos0 + t. Within each head the ADJACENT pair (x[2i], x[2i+1]) turns
 * by position * freq[i]:
 *
 *   x[2i]'   = x[2i] cos - x[2i+1] sin
 *   x[2i+1]' = x[2i] sin + x[2i+1] cos
 *
 * That is the layout of Meta's weights and of a GGUF with architecture "llama".
 * Other exports pair x[i] with x[i + head_dim/2] and permute the q and k
 * weights to match; the two are not interchangeable on the same weights, and
 * confusing them gives fluent nonsense rather than an error.
 *
 * Angles are formed in double and only sin and cos are rounded. Implementations
 * that form them in fp32 drift from this one as the position grows. */
void tc_ref_rope(float *x, int T, int n_head, int head_dim, int pos0, const double *freq);

/* One query of one head against n_key keys:
 *
 *   out = sum_s softmax(q . k_s / sqrt(head_dim))_s v_s
 *
 * k and v point at this head's part of key 0 and value 0; the next key is
 * `stride` floats on. scratch holds n_key floats. The caller gives a query only
 * the keys it may see, so causality is n_key and not a mask. */
void tc_ref_attend(float *out, const float *q, const float *k, const float *v,
                   size_t n_key, size_t stride, size_t head_dim, float *scratch);

/* Causal grouped-query attention over a key/value store.
 *
 *   q, out  [T, n_head * head_dim]             queries at positions pos0 ..
 *   k, v    [pos0 + T, n_kv_head * head_dim]   every position so far
 *
 * Query t sees positions 0 .. pos0 + t. Query head h reads key/value head
 * h / (n_head / n_kv_head). scratch holds pos0 + T floats. Returns false,
 * writing nothing, for a dimension that is not positive, a negative T or pos0,
 * or heads that do not divide into groups. */
bool tc_ref_gqa(float *out, const float *q, const float *k, const float *v,
                int T, int pos0, int n_head, int n_kv_head, int head_dim, float *scratch);

#endif /* TC_LM_OPS_H */
