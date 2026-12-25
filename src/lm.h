/* lm.h — causal language model of the Llama family: token ids in, logits out.
 *
 *   embedding lookup
 *   n_layer x  [ rmsnorm -> q, k, v -> rope(q, k) -> causal GQA -> attn_output -> +residual
 *                rmsnorm -> ffn_down(silu(ffn_gate) * ffn_up) -> +residual ]
 *   rmsnorm -> output matrix -> n_vocab logits per position
 *
 * One forward serves both jobs. A prompt goes in as many tokens at once
 * (prefill, a GEMM per matrix); generation feeds one token per call (decode, a
 * GEMV per matrix). Keys and values of every position so far live in a cache
 * the caller owns, so a call costs only its new tokens.
 *
 * Every hyperparameter comes from the file. The loader refuses, with a reason:
 *
 *   an architecture other than "llama"
 *   a missing key — none has a default here
 *   a "llama.*" key it does not know, because such keys change the arithmetic
 *     (sliding windows, experts, rope scaling by formula)
 *   a tensor that is missing, has the wrong shape, or has a type without a kernel
 *   a tensor it would not read (a bias, a q norm), for the same reason
 *
 * so a model that loads is a model whose arithmetic is fully determined.
 *
 * Weights stay where they are: F32 and the block types of quant.h are read from
 * the mapping, F16 is converted once into the arena.
 */
#ifndef TC_LM_H
#define TC_LM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "arena.h"
#include "gguf.h"
#include "pool.h"

/* A weight matrix used as y = W x: n_out rows of n_in weights. */
typedef struct {
    const void *data;
    ggml_type_t type;               /* F32, or a type tc_quant_supported()    */
    int         n_in, n_out;
} tc_lm_mat_t;

typedef struct {
    const float *attn_norm, *ffn_norm;                  /* [D]                */
    tc_lm_mat_t  q, k, v, out;                          /* D -> H*hd, G*hd .. */
    tc_lm_mat_t  gate, up, down;                        /* D -> F, F -> D     */
} tc_lm_block_t;

typedef struct {
    int    n_layer, d_model, n_head, n_kv_head, head_dim, d_ffn, n_vocab;
    int    n_ctx_train;             /* context_length: the cache's upper bound */
    float  rms_eps, rope_base;
    bool   rope_scaled;             /* the file has a rope_freqs table        */
    bool   tied;                    /* no output matrix: the embedding is it  */

    tc_lm_mat_t    embd, output;
    const float   *norm;            /* [D]                                    */
    tc_lm_block_t *blocks;
    double        *rope_freq;       /* [head_dim / 2]                         */

    /* Set by the caller after loading: run every matmul on the scalar
     * reference instead of the stage-02 kernels. Slow, and exactly
     * reproducible across batch sizes, which the fast kernels are not: their
     * reduction order depends on how many rows they are given. */
    bool   reference;

    gguf_t gguf;
    size_t weight_bytes;            /* arena spent materializing F16          */
    char   err[256];
} tc_lm_t;

/* Open `path` and resolve every weight; metadata comes from `a`, which must
 * outlive the model. False with a reason in out->err. */
bool tc_lm_load(tc_lm_t *out, const char *path, arena_t *a);
void tc_lm_free(tc_lm_t *m);

/* Keys and values of one sequence, fp32, allocated once at a fixed length.
 * Setting n_past lower rewinds the sequence to that length. */
typedef struct {
    int    n_ctx, n_past;
    float *k, *v;                   /* [n_layer, n_ctx, n_kv_head * head_dim] */
} tc_lm_cache_t;

/* False when n_ctx is not in 1 .. n_ctx_train or the arena is too small. */
bool   tc_lm_cache_init(tc_lm_cache_t *c, const tc_lm_t *m, int n_ctx, arena_t *a);
size_t tc_lm_cache_bytes_per_token(const tc_lm_t *m);

typedef enum {
    TC_LM_OK = 0,
    TC_LM_BAD_ARG,                  /* n < 1, or n_logits outside 0 .. n      */
    TC_LM_BAD_TOKEN,                /* an id outside the vocabulary           */
    TC_LM_CONTEXT_FULL,             /* n_past + n would pass the cache        */
    TC_LM_NO_SCRATCH
} tc_lm_status_t;

const char *tc_lm_status_str(tc_lm_status_t s);

/* Intermediate activations, as in vit.h: "embd", "blk0", "blk_last", "norm". */
typedef void (*tc_lm_tap_fn)(void *ud, const char *name,
                             const float *data, int rows, int cols);

/* Run n tokens at positions n_past .. n_past + n - 1 and append them to the
 * cache. logits receives [n_logits, n_vocab], for the last n_logits of the n
 * positions: 1 to generate, n to score every position, 0 (and NULL) while more
 * prompt follows. On any failure the cache is unchanged.
 *
 * pool may be NULL. The bits of the result do not depend on it (gated); they do
 * depend on how a sequence is cut into calls, at rounding level, unless
 * m->reference is set. */
tc_lm_status_t tc_lm_forward(const tc_lm_t *m, tc_lm_cache_t *c,
                             const int32_t *tokens, int n,
                             float *logits, int n_logits,
                             arena_t *scratch, tc_pool_t *pool,
                             tc_lm_tap_fn tap, void *ud);

/* Feed a prompt of any length, at most `batch` tokens per forward, and return
 * the logits of its last position. Scratch then need only cover `batch` tokens.
 * n_past stops at the last whole batch that ran if a later one fails. */
tc_lm_status_t tc_lm_prefill(const tc_lm_t *m, tc_lm_cache_t *c,
                             const int32_t *tokens, int n, int batch,
                             float *logits, arena_t *scratch, tc_pool_t *pool);

/* Scratch that a call with n tokens needs when it ends at position n_total, on
 * n_threads threads (1 for a NULL pool). */
size_t tc_lm_scratch_bytes(const tc_lm_t *m, int n, int n_total, int n_threads);

#endif /* TC_LM_H */
