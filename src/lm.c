#include "lm.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dequant.h"
#include "gemm.h"
#include "lm_ops.h"
#include "ops.h"
#include "quant.h"

#define ERR(m, ...) (snprintf((m)->err, sizeof (m)->err, __VA_ARGS__), false)

/* ---------------------------------------------------------------- loading */

/* A required integer that has to fit the kernels' int dimensions. */
static bool want_dim(tc_lm_t *m, const char *key, int *out)
{
    uint64_t v;
    if (!gguf_get_u64(&m->gguf, key, &v)) return ERR(m, "no integer key '%s'", key);
    if (v == 0 || v > (1u << 28)) return ERR(m, "'%s' is %llu", key, (unsigned long long)v);
    *out = (int)v;
    return true;
}

static bool want_f32(tc_lm_t *m, const char *key, float *out)
{
    if (!gguf_get_f32(&m->gguf, key, out)) return ERR(m, "no float key '%s'", key);
    if (!isfinite(*out) || *out <= 0.0f) return ERR(m, "'%s' is %g", key, (double)*out);
    return true;
}

/* Every architecture key is either read below or a reason to stop. */
static bool check_keys(tc_lm_t *m)
{
    static const char *const KNOWN[] = {
        "llama.block_count", "llama.context_length", "llama.embedding_length",
        "llama.feed_forward_length", "llama.vocab_size", "llama.attention.head_count",
        "llama.attention.head_count_kv", "llama.attention.layer_norm_rms_epsilon",
        "llama.attention.key_length", "llama.attention.value_length",
        "llama.rope.freq_base", "llama.rope.dimension_count",
    };
    for (uint64_t i = 0; i < m->gguf.n_kv; i++) {
        const gguf_str_t key = m->gguf.kv[i].key;
        if (key.len < 6 || memcmp(key.ptr, "llama.", 6) != 0) continue;
        bool known = false;
        for (size_t j = 0; j < sizeof KNOWN / sizeof KNOWN[0]; j++)
            known = known || gguf_str_eq(key, KNOWN[j]);
        if (!known) {
            char b[96];
            return ERR(m, "key '%s' is not implemented", gguf_str_cstr(b, sizeof b, key));
        }
    }
    return true;
}

/* A tensor by name with exactly these dims; n_out = 0 for a vector. ggml lists
 * the fastest axis first, so an nn.Linear [out, in] reads (in, out). */
static const gguf_tensor_t *want_tensor(tc_lm_t *m, bool *seen, const char *name,
                                        int n_in, int n_out)
{
    const gguf_tensor_t *t = gguf_tensor(&m->gguf, name);
    if (t == NULL) { ERR(m, "missing tensor '%s'", name); return NULL; }
    const uint32_t rank = n_out == 0 ? 1 : 2;
    if (t->n_dims != rank || t->dims[0] != (uint64_t)n_in ||
        (rank == 2 && t->dims[1] != (uint64_t)n_out)) {
        ERR(m, "tensor '%s' is %u-d [%llu, %llu], expected [%d, %d]", name, t->n_dims,
            (unsigned long long)t->dims[0],
            (unsigned long long)(t->n_dims > 1 ? t->dims[1] : 0), n_in, n_out);
        return NULL;
    }
    seen[t - m->gguf.tensors] = true;
    return t;
}

static bool want_vec(tc_lm_t *m, bool *seen, const char *name, int n, const float **out)
{
    const gguf_tensor_t *t = want_tensor(m, seen, name, n, 0);
    if (t == NULL) return false;
    if (t->type != GGML_TYPE_F32)
        return ERR(m, "tensor '%s' is %s, expected F32", name, ggml_type_name(t->type));
    *out = (const float *)t->data;
    return true;
}

/* Shape only. The type is settled in resolve_mat, after the whole file's
 * structure has been checked, so "no kernel for this type" is never hiding a
 * structural problem. */
static bool want_mat(tc_lm_t *m, bool *seen, const char *name, int n_in, int n_out,
                     tc_lm_mat_t *out)
{
    const gguf_tensor_t *t = want_tensor(m, seen, name, n_in, n_out);
    if (t == NULL) return false;
    *out = (tc_lm_mat_t){ t, t->type, n_in, n_out };    /* data: the descriptor, for now */
    return true;
}

static bool resolve_mat(tc_lm_t *m, tc_lm_mat_t *w, arena_t *a)
{
    const gguf_tensor_t *t = (const gguf_tensor_t *)w->data;
    char nm[96];
    gguf_str_cstr(nm, sizeof nm, t->name);
    if (t->type == GGML_TYPE_F32) { w->data = t->data; return true; }
    if (t->type == GGML_TYPE_F16) {
        w->data = tc_dequant_view(t, a, NULL);
        if (w->data == NULL) return ERR(m, "arena exhausted converting '%s'", nm);
        w->type = GGML_TYPE_F32;
        m->weight_bytes += (size_t)t->n_elem * sizeof(float);
        return true;
    }
    if (!tc_quant_supported(t->type))
        return ERR(m, "tensor '%s' is %s, which has no kernel", nm, ggml_type_name(t->type));
    if (tc_quant_row_bytes(t->type, w->n_in) == 0)
        return ERR(m, "tensor '%s': rows of %d are not whole %s blocks", nm, w->n_in,
                   ggml_type_name(t->type));
    w->data = t->data;
    return true;
}

static bool load(tc_lm_t *m, arena_t *a)
{
    const gguf_t *g = &m->gguf;
    gguf_str_t arch;
    char nm[96];
    if (!gguf_get_str(g, "general.architecture", &arch)) return ERR(m, "no general.architecture");
    if (!gguf_str_eq(arch, "llama"))
        return ERR(m, "architecture '%s' not implemented (only llama)",
                   gguf_str_cstr(nm, sizeof nm, arch));

    int rope_dim;
    if (!check_keys(m) ||
        !want_dim(m, "llama.block_count", &m->n_layer) ||
        !want_dim(m, "llama.context_length", &m->n_ctx_train) ||
        !want_dim(m, "llama.embedding_length", &m->d_model) ||
        !want_dim(m, "llama.feed_forward_length", &m->d_ffn) ||
        !want_dim(m, "llama.vocab_size", &m->n_vocab) ||
        !want_dim(m, "llama.attention.head_count", &m->n_head) ||
        !want_dim(m, "llama.attention.head_count_kv", &m->n_kv_head) ||
        !want_dim(m, "llama.rope.dimension_count", &rope_dim) ||
        !want_f32(m, "llama.attention.layer_norm_rms_epsilon", &m->rms_eps) ||
        !want_f32(m, "llama.rope.freq_base", &m->rope_base)) return false;

    if (m->d_model % m->n_head != 0)
        return ERR(m, "width %d not divisible by %d heads", m->d_model, m->n_head);
    if (m->n_head % m->n_kv_head != 0)
        return ERR(m, "%d heads do not share %d key/value heads evenly", m->n_head, m->n_kv_head);
    m->head_dim = m->d_model / m->n_head;
    if (m->head_dim % 2 != 0) return ERR(m, "head width %d is odd: rope turns pairs", m->head_dim);
    const uint64_t hd = (uint64_t)m->head_dim;
    if ((uint64_t)rope_dim != hd)
        return ERR(m, "rope over %d of %d head dimensions not implemented", rope_dim, m->head_dim);
    if (gguf_u64_or(g, "llama.attention.key_length", hd) != hd ||
        gguf_u64_or(g, "llama.attention.value_length", hd) != hd)
        return ERR(m, "a head width other than embedding_length / head_count is not implemented");

    bool *seen = arena_calloc(a, (size_t)g->n_tensors + 1, sizeof *seen, _Alignof(bool));
    m->blocks    = arena_alloc(a, (size_t)m->n_layer * sizeof *m->blocks, _Alignof(tc_lm_block_t));
    m->rope_freq = arena_alloc(a, (size_t)hd / 2 * sizeof(double), _Alignof(double));
    if (seen == NULL || m->blocks == NULL || m->rope_freq == NULL)
        return ERR(m, "arena exhausted (model)");

    /* ---- structure: every tensor by name and shape, and none left over */
    const int D = m->d_model, F = m->d_ffn, H = m->n_head * m->head_dim,
              G = m->n_kv_head * m->head_dim;
    if (!want_mat(m, seen, "token_embd.weight", D, m->n_vocab, &m->embd) ||
        !want_vec(m, seen, "output_norm.weight", D, &m->norm)) return false;
    m->tied = gguf_tensor(g, "output.weight") == NULL;
    if (m->tied) m->output = m->embd;
    else if (!want_mat(m, seen, "output.weight", D, m->n_vocab, &m->output)) return false;

    const float *factor = NULL;
    m->rope_scaled = gguf_tensor(g, "rope_freqs.weight") != NULL;
    if (m->rope_scaled) {
        if (!want_vec(m, seen, "rope_freqs.weight", m->head_dim / 2, &factor)) return false;
        for (int i = 0; i < m->head_dim / 2; i++)
            if (!isfinite(factor[i]) || factor[i] <= 0.0f)
                return ERR(m, "rope_freqs.weight[%d] is %g", i, (double)factor[i]);
    }
    tc_ref_rope_freqs(m->rope_freq, m->head_dim, (double)m->rope_base, factor);

    for (int i = 0; i < m->n_layer; i++) {
        tc_lm_block_t *b = &m->blocks[i];
#define NM(suffix) (snprintf(nm, sizeof nm, "blk.%d." suffix ".weight", i), nm)
        if (!want_vec(m, seen, NM("attn_norm"), D, &b->attn_norm) ||
            !want_mat(m, seen, NM("attn_q"), D, H, &b->q) ||
            !want_mat(m, seen, NM("attn_k"), D, G, &b->k) ||
            !want_mat(m, seen, NM("attn_v"), D, G, &b->v) ||
            !want_mat(m, seen, NM("attn_output"), H, D, &b->out) ||
            !want_vec(m, seen, NM("ffn_norm"), D, &b->ffn_norm) ||
            !want_mat(m, seen, NM("ffn_gate"), D, F, &b->gate) ||
            !want_mat(m, seen, NM("ffn_up"), D, F, &b->up) ||
            !want_mat(m, seen, NM("ffn_down"), F, D, &b->down)) return false;
#undef NM
    }
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (!seen[i])
            return ERR(m, "tensor '%s' would not be read: this is another architecture",
                       gguf_str_cstr(nm, sizeof nm, g->tensors[i].name));

    /* ---- types */
    if (!resolve_mat(m, &m->embd, a)) return false;
    if (m->tied) m->output = m->embd;
    else if (!resolve_mat(m, &m->output, a)) return false;
    for (int i = 0; i < m->n_layer; i++) {
        tc_lm_block_t *b = &m->blocks[i];
        tc_lm_mat_t *const w[] = { &b->q, &b->k, &b->v, &b->out, &b->gate, &b->up, &b->down };
        for (size_t j = 0; j < sizeof w / sizeof w[0]; j++)
            if (!resolve_mat(m, w[j], a)) return false;
    }
    /* The embedding is read a row at a time through tc_dequant, so its type
     * needs that conversion as well as a kernel. */
    if (m->embd.type != GGML_TYPE_F32) {
        const size_t mark = arena_mark(a);
        float *row = arena_alloc(a, (size_t)D * sizeof(float), ARENA_DEFAULT_ALIGN);
        const bool ok = row != NULL && tc_dequant(row, m->embd.data, (size_t)D, m->embd.type);
        arena_release(a, mark);
        if (!ok) return ERR(m, "cannot decode a row of the %s embedding",
                            ggml_type_name(m->embd.type));
    }
    return true;
}

bool tc_lm_load(tc_lm_t *m, const char *path, arena_t *a)
{
    memset(m, 0, sizeof *m);
    if (!gguf_open(&m->gguf, path, a)) {
        snprintf(m->err, sizeof m->err, "%s", m->gguf.err);
        return false;
    }
    if (load(m, a)) return true;
    gguf_close(&m->gguf);
    return false;
}

void tc_lm_free(tc_lm_t *m) { gguf_close(&m->gguf); }

/* ------------------------------------------------------------------ cache */

size_t tc_lm_cache_bytes_per_token(const tc_lm_t *m)
{
    return 2u * (size_t)m->n_layer * (size_t)m->n_kv_head * (size_t)m->head_dim * sizeof(float);
}

bool tc_lm_cache_init(tc_lm_cache_t *c, const tc_lm_t *m, int n_ctx, arena_t *a)
{
    memset(c, 0, sizeof *c);
    if (n_ctx < 1 || n_ctx > m->n_ctx_train) return false;
    const size_t half = tc_lm_cache_bytes_per_token(m) / 2 * (size_t)n_ctx;
    c->k = arena_alloc(a, half, ARENA_DEFAULT_ALIGN);
    c->v = arena_alloc(a, half, ARENA_DEFAULT_ALIGN);
    if (c->k == NULL || c->v == NULL) return false;
    c->n_ctx = n_ctx;
    return true;
}

/* ---------------------------------------------------------------- forward
 *
 * Matmuls run on the gated stage-02 kernels (gemm.h). Everything else is the
 * reference op of lm_ops.h or ops.h, called unchanged on one row range, or one
 * query of one head, per pool chunk. No reduction crosses a chunk, so the pool
 * cannot change a bit. */

typedef enum { ROWS_RMSNORM, ROWS_SWIGLU, ROWS_ADD, ROWS_ROPE } rows_op_t;

typedef struct {
    rows_op_t     op;
    float        *out;
    const float  *a, *b;
    size_t        rows, cols;
    float         eps;
    int           head_dim, pos0;       /* ROWS_ROPE only */
    const double *freq;
} rows_job_t;

#define ROWS_PER_CHUNK 16

static void rows_chunk(void *ctx, int chunk, int tid)
{
    (void)tid;
    const rows_job_t *j = ctx;
    const size_t r0 = (size_t)chunk * ROWS_PER_CHUNK;
    const size_t r1 = r0 + ROWS_PER_CHUNK < j->rows ? r0 + ROWS_PER_CHUNK : j->rows;
    const size_t off = r0 * j->cols, n = (r1 - r0) * j->cols;
    switch (j->op) {
    case ROWS_RMSNORM:
        tc_ref_rmsnorm(j->out + off, j->a + off, j->b, (int)(r1 - r0), (int)j->cols, j->eps);
        break;
    case ROWS_SWIGLU:
        tc_ref_swiglu(j->out + off, j->a + off, j->b + off, n);
        break;
    case ROWS_ADD:
        tc_ref_add(j->out + off, j->a + off, j->b + off, n);
        break;
    case ROWS_ROPE:
        tc_ref_rope(j->out + off, (int)(r1 - r0), (int)j->cols / j->head_dim, j->head_dim,
                    j->pos0 + (int)r0, j->freq);
        break;
    }
}

static void run_rows(tc_pool_t *pool, rows_job_t j)
{
    tc_pool_run(pool, rows_chunk, &j, (int)((j.rows + ROWS_PER_CHUNK - 1) / ROWS_PER_CHUNK));
}

typedef struct {
    float       *out;
    const float *q, *k, *v;
    float       *scratch;               /* n_total floats per thread */
    size_t       pos0, n_total, n_head, n_kv_head, head_dim;
} attn_job_t;

/* One query row of one head: tc_ref_gqa's loop body, one body per chunk. */
static void attn_chunk(void *ctx, int chunk, int tid)
{
    const attn_job_t *j = ctx;
    const size_t t = (size_t)chunk / j->n_head, h = (size_t)chunk % j->n_head, hd = j->head_dim;
    const size_t at = (t * j->n_head + h) * hd, g = h / (j->n_head / j->n_kv_head) * hd;
    tc_ref_attend(j->out + at, j->q + at, j->k + g, j->v + g, j->pos0 + t + 1,
                  j->n_kv_head * hd, hd, j->scratch + (size_t)tid * j->n_total);
}

/* y = x W^T for M rows. The loader has already refused every type and shape
 * that these kernels refuse, and scratch is sized by the kernel's own function. */
static void matmul(const tc_lm_t *m, float *y, const float *x, const tc_lm_mat_t *w,
                   int M, float *scratch, tc_pool_t *pool)
{
    if (w->type == GGML_TYPE_F32) {
        const float *W = (const float *)w->data;
        if (m->reference) tc_ref_linear(y, x, W, NULL, M, w->n_out, w->n_in);
        else              tc_linear(y, x, W, NULL, M, w->n_out, w->n_in, pool);
    } else {
        if (m->reference) (void)tc_ref_linear_q(y, x, w->data, w->type, NULL, M, w->n_out, w->n_in);
        else (void)tc_linear_q(y, x, w->data, w->type, NULL, M, w->n_out, w->n_in, scratch, pool);
    }
}

static size_t quant_scratch_floats(const tc_lm_t *m, int n, int n_threads)
{
    const int K = m->d_model > m->d_ffn ? m->d_model : m->d_ffn;
    return tc_linear_q_scratch_floats(n, K, n_threads);
}

size_t tc_lm_scratch_bytes(const tc_lm_t *m, int n, int n_total, int n_threads)
{
    const size_t N = (size_t)n, D = (size_t)m->d_model, F = (size_t)m->d_ffn;
    /* x, h, q, attn (N*D); gate, up (N*F); one softmax row per thread; the
     * quantized kernel's panels. Eight allocations, each aligned up. */
    return (4 * N * D + 2 * N * F + (size_t)n_total * (size_t)n_threads
            + quant_scratch_floats(m, n, n_threads)) * sizeof(float)
           + 8 * ARENA_DEFAULT_ALIGN;
}

const char *tc_lm_status_str(tc_lm_status_t s)
{
    switch (s) {
    case TC_LM_OK:           return "ok";
    case TC_LM_BAD_ARG:      return "a count is out of range";
    case TC_LM_BAD_TOKEN:    return "a token id is outside the vocabulary";
    case TC_LM_CONTEXT_FULL: return "the context is full";
    case TC_LM_NO_SCRATCH:   return "scratch arena exhausted";
    }
    return "?";
}

tc_lm_status_t tc_lm_forward(const tc_lm_t *m, tc_lm_cache_t *c,
                             const int32_t *tokens, int n,
                             float *logits, int n_logits,
                             arena_t *scratch, tc_pool_t *pool,
                             tc_lm_tap_fn tap, void *ud)
{
    if (n < 1 || n_logits < 0 || n_logits > n || c->n_past < 0) return TC_LM_BAD_ARG;
    if (n > c->n_ctx - c->n_past) return TC_LM_CONTEXT_FULL;
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= m->n_vocab) return TC_LM_BAD_TOKEN;

    const size_t N = (size_t)n, D = (size_t)m->d_model, F = (size_t)m->d_ffn,
                 KV = (size_t)m->n_kv_head * (size_t)m->head_dim;
    const int pos0 = c->n_past, total = pos0 + n, nt = tc_pool_size(pool);
    const size_t mark = arena_mark(scratch);

#define ALLOC(count) (float *)arena_alloc(scratch, (count) * sizeof(float), ARENA_DEFAULT_ALIGN)
    float *x    = ALLOC(N * D);
    float *h    = ALLOC(N * D);
    float *q    = ALLOC(N * D);
    float *attn = ALLOC(N * D);
    float *gate = ALLOC(N * F);
    float *up   = ALLOC(N * F);
    float *sm   = ALLOC((size_t)total * (size_t)nt);
    float *qs   = ALLOC(quant_scratch_floats(m, n, nt));
#undef ALLOC
    /* All of them: a small request can still succeed after a large one failed. */
    if (!x || !h || !q || !attn || !gate || !up || !sm || !qs) {
        arena_release(scratch, mark);
        return TC_LM_NO_SCRATCH;
    }

    const size_t row = m->embd.type == GGML_TYPE_F32 ? D * sizeof(float)
                                                     : tc_quant_row_bytes(m->embd.type, m->d_model);
    for (size_t i = 0; i < N; i++)
        (void)tc_dequant(x + i * D, (const unsigned char *)m->embd.data + (size_t)tokens[i] * row,
                         D, m->embd.type);
    if (tap) tap(ud, "embd", x, n, m->d_model);

    for (int l = 0; l < m->n_layer; l++) {
        const tc_lm_block_t *b = &m->blocks[l];
        float *K = c->k + (size_t)l * (size_t)c->n_ctx * KV;
        float *V = c->v + (size_t)l * (size_t)c->n_ctx * KV;
        float *knew = K + (size_t)pos0 * KV, *vnew = V + (size_t)pos0 * KV;

        run_rows(pool, (rows_job_t){ .op = ROWS_RMSNORM, .out = h, .a = x, .b = b->attn_norm,
                                     .rows = N, .cols = D, .eps = m->rms_eps });
        matmul(m, q, h, &b->q, n, qs, pool);
        matmul(m, knew, h, &b->k, n, qs, pool);
        matmul(m, vnew, h, &b->v, n, qs, pool);
        rows_job_t rope = { .op = ROWS_ROPE, .out = q, .rows = N, .cols = D,
                            .head_dim = m->head_dim, .pos0 = pos0, .freq = m->rope_freq };
        run_rows(pool, rope);
        rope.out = knew;
        rope.cols = KV;
        run_rows(pool, rope);

        attn_job_t j = { .out = attn, .q = q, .k = K, .v = V, .scratch = sm,
                         .pos0 = (size_t)pos0, .n_total = (size_t)total,
                         .n_head = (size_t)m->n_head, .n_kv_head = (size_t)m->n_kv_head,
                         .head_dim = (size_t)m->head_dim };
        tc_pool_run(pool, attn_chunk, &j, n * m->n_head);
        matmul(m, h, attn, &b->out, n, qs, pool);
        run_rows(pool, (rows_job_t){ .op = ROWS_ADD, .out = x, .a = x, .b = h,
                                     .rows = N, .cols = D });

        run_rows(pool, (rows_job_t){ .op = ROWS_RMSNORM, .out = h, .a = x, .b = b->ffn_norm,
                                     .rows = N, .cols = D, .eps = m->rms_eps });
        matmul(m, gate, h, &b->gate, n, qs, pool);
        matmul(m, up, h, &b->up, n, qs, pool);
        run_rows(pool, (rows_job_t){ .op = ROWS_SWIGLU, .out = up, .a = gate, .b = up,
                                     .rows = N, .cols = F });
        matmul(m, h, up, &b->down, n, qs, pool);
        run_rows(pool, (rows_job_t){ .op = ROWS_ADD, .out = x, .a = x, .b = h,
                                     .rows = N, .cols = D });

        if (tap && l == 0)              tap(ud, "blk0", x, n, m->d_model);
        if (tap && l == m->n_layer - 1) tap(ud, "blk_last", x, n, m->d_model);
    }

    if (n_logits > 0 || tap) {
        run_rows(pool, (rows_job_t){ .op = ROWS_RMSNORM, .out = x, .a = x, .b = m->norm,
                                     .rows = N, .cols = D, .eps = m->rms_eps });
        if (tap) tap(ud, "norm", x, n, m->d_model);
    }
    if (n_logits > 0)
        matmul(m, logits, x + (N - (size_t)n_logits) * D, &m->output, n_logits, qs, pool);

    arena_release(scratch, mark);
    c->n_past = total;
    return TC_LM_OK;
}

tc_lm_status_t tc_lm_prefill(const tc_lm_t *m, tc_lm_cache_t *c,
                             const int32_t *tokens, int n, int batch,
                             float *logits, arena_t *scratch, tc_pool_t *pool)
{
    if (n < 1 || batch < 1) return TC_LM_BAD_ARG;
    if (n > c->n_ctx - c->n_past) return TC_LM_CONTEXT_FULL;    /* before any work */
    for (int i = 0; i < n;) {
        const int k = n - i < batch ? n - i : batch;
        const bool last = i + k == n;
        const tc_lm_status_t st = tc_lm_forward(m, c, tokens + i, k, last ? logits : NULL,
                                                last ? 1 : 0, scratch, pool, NULL, NULL);
        if (st != TC_LM_OK) return st;
        i += k;
    }
    return TC_LM_OK;
}
