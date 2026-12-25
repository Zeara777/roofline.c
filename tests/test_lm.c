/* Gate for the causal language model (src/lm.c, src/lm_ops.c).
 *
 * Expected values come from tools/gen_lm_fixtures.py: float64 torch, stored as
 * fp32, on two tiny random-weight models that between them take every branch
 * the loader has (grouped heads or not, a rope table or not, tied or not). The
 * reference's block wiring was written for this repository, from the same
 * reading of the architecture as the C code. So these numbers catch a kernel or
 * an indexing bug; they are not agreement with another engine.
 *
 * What a real checkpoint can add without a forward is checked when one is
 * given: that its keys, names and shapes are the ones the loader expects, and
 * that its weights show the rotary pair layout the engine assumes.
 *
 *   TC_REAL_GGUF=/path/to/llama-3.gguf ./build/test_lm
 */
#include "tt.h"
#include "arena.h"
#include "dequant.h"
#include "gguf.h"
#include "lm.h"
#include "lm_ops.h"
#include "pool.h"
#include "quant.h"

#include <math.h>
#include <unistd.h>

#define FX_REF  "tests/fixtures/lm_ref.gguf"
#define FX_LM   "tests/fixtures/lm.gguf"
#define FX_TIED "tests/fixtures/lm_tied.gguf"

static arena_t A, S;                        /* models and fixtures; scratch */
static gguf_t FX;

static const float *fixture(const char *name, size_t n)
{
    const gguf_tensor_t *t = gguf_tensor(&FX, name);
    if (t == NULL || t->type != GGML_TYPE_F32 || t->n_elem != n) {
        fprintf(stderr, "  missing fixture '%s' of %zu floats\n", name, n);
        exit(1);
    }
    return (const float *)t->data;
}

static double worst(const float *got, const float *want, size_t n)
{
    double w = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)got[i] - (double)want[i]);
        if (!(d <= w)) w = isnan(d) ? (double)INFINITY : d;
    }
    return w;
}

static void within(const char *what, const float *got, const float *want, size_t n, double tol)
{
    const double w = worst(got, want, n);
    printf("     %-26s max|d| %.2e  [tol %.1e]\n", what, w, tol);
    CHECK(w <= tol);
}

static float *floats(size_t n)
{
    return arena_alloc_or_die(&A, n * sizeof(float), 64);
}

/* ------------------------------------------------------------------- ops
 *
 * Tolerances here and below are about 10x the error measured on arm64, the
 * larger of -O2 and ASAN's -O1. */

static void section_ops(void)
{
    printf("   reference ops against float64 torch\n");
    float *o = floats(4096);
    /* rows of very different scale, so compare each on its own */
    const float *x = fixture("rmsnorm.x", 5 * 48), *w = fixture("rmsnorm.out", 5 * 48);
    tc_ref_rmsnorm(o, x, fixture("rmsnorm.gamma", 48), 5, 48, 1e-5f);
    within("rmsnorm", o, w, 5 * 48, 5e-6);
    memcpy(o, x, 5 * 48 * sizeof(float));
    tc_ref_rmsnorm(o, o, fixture("rmsnorm.gamma", 48), 5, 48, 1e-5f);
    within("rmsnorm in place", o, w, 5 * 48, 5e-6);

    tc_ref_swiglu(o, fixture("swiglu.gate", 257), fixture("swiglu.up", 257), 257);
    within("swiglu, |gate| to 100", o, fixture("swiglu.out", 257), 257, 2e-5);

    double freq[8];
    tc_ref_rope_freqs(freq, 16, 500000.0, fixture("rope.factor", 8));
    static const int POS[] = { 0, 5, 100000 };
    for (int i = 0; i < 3; i++) {
        char nm[32], what[32];
        snprintf(nm, sizeof nm, "rope.out%d", POS[i]);
        snprintf(what, sizeof what, "rope from position %d", POS[i]);
        memcpy(o, fixture("rope.x", 7 * 48), 7 * 48 * sizeof(float));
        tc_ref_rope(o, 7, 3, 16, POS[i], freq);
        within(what, o, fixture(nm, 7 * 48), 7 * 48, 3e-6);
    }

    float sm[15];
    const float *q = fixture("gqa.q", 6 * 48), *k = fixture("gqa.k", 15 * 16),
                *v = fixture("gqa.v", 15 * 16);
    CHECK(tc_ref_gqa(o, q, k, v, 6, 9, 6, 2, 8, sm));
    within("gqa, 6 heads on 2, pos 9", o, fixture("gqa.out", 6 * 48), 6 * 48, 5e-6);

    static const int BAD[][5] = { { -1, 9, 6, 2, 8 }, { 6, -1, 6, 2, 8 }, { 6, 9, 0, 2, 8 },
                                  { 6, 9, 6, 0, 8 }, { 6, 9, 6, 2, 0 }, { 6, 9, 6, 4, 8 } };
    for (size_t i = 0; i < sizeof BAD / sizeof BAD[0]; i++) {
        o[0] = -7.0f;
        CHECK(!tc_ref_gqa(o, q, k, v, BAD[i][0], BAD[i][1], BAD[i][2], BAD[i][3], BAD[i][4], sm));
        CHECK(o[0] == -7.0f);
    }
}

/* --------------------------------------------------------------- the forward */

typedef struct { const char *prefix; double tol[5]; } taps_t;
static const char *const TAP[5] = { "embd", "blk0", "blk_last", "norm", "logits" };

static void check_tap(void *ud, const char *name, const float *data, int rows, int cols)
{
    const taps_t *t = ud;
    char nm[64];
    snprintf(nm, sizeof nm, "%s.%s", t->prefix, name);
    for (int i = 0; i < 5; i++)
        if (strcmp(name, TAP[i]) == 0) {
            const size_t n = (size_t)rows * (size_t)cols;
            within(nm, data, fixture(nm, n), n, t->tol[i]);
            return;
        }
    fprintf(stderr, "  no tolerance for tap '%s'\n", name);
    CHECK(false);
}

static const int32_t *tokens(const char *prefix, int *n)
{
    char nm[64];
    snprintf(nm, sizeof nm, "%s.tokens", prefix);
    const gguf_tensor_t *t = gguf_tensor(&FX, nm);
    if (t == NULL || t->type != GGML_TYPE_I32) exit(1);
    *n = (int)t->n_elem;
    return t->data;
}

/* The whole sequence in one call, every position scored. */
static bool run_all(const tc_lm_t *m, const int32_t *ids, int n, float *logits,
                    tc_pool_t *pool, tc_lm_tap_fn tap, void *ud)
{
    const size_t mark = arena_mark(&S);
    tc_lm_cache_t c;
    bool ok = tc_lm_cache_init(&c, m, n, &S);
    ok = ok && tc_lm_forward(m, &c, ids, n, logits, n, &S, pool, tap, ud) == TC_LM_OK
            && c.n_past == n;
    arena_release(&S, mark);
    return ok;
}

static void section_model(const char *prefix, const char *path, const double tol[5])
{
    tc_lm_t m;
    const bool loaded = tc_lm_load(&m, path, &A);
    CHECK(loaded);
    if (!loaded) { fprintf(stderr, "  %s: %s\n", path, m.err); return; }
    int n;
    const int32_t *ids = tokens(prefix, &n);
    const size_t nl = (size_t)n * (size_t)m.n_vocab;
    float *a = floats(nl), *b = floats(nl);
    taps_t t = { prefix, { tol[0], tol[1], tol[2], tol[3], tol[4] } };

    printf("   %s: %d layers, width %d, %d heads on %d, vocab %d%s%s, %d tokens\n", path,
           m.n_layer, m.d_model, m.n_head, m.n_kv_head, m.n_vocab, m.tied ? ", tied" : "",
           m.rope_scaled ? ", rope table" : "", n);
    CHECK(run_all(&m, ids, n, a, NULL, check_tap, &t));
    check_tap(&t, "logits", a, n, m.n_vocab);
    printf("    the same on the scalar reference kernels\n");
    m.reference = true;
    CHECK(run_all(&m, ids, n, b, NULL, check_tap, &t));
    check_tap(&t, "logits", b, n, m.n_vocab);
    m.reference = false;

    static const int POOL[] = { 2, 3, 8 };
    for (size_t i = 0; i < 3; i++) {
        tc_pool_t *p = tc_pool_create(POOL[i]);
        CHECK(p != NULL);
        memset(b, 0, nl * sizeof(float));
        CHECK(run_all(&m, ids, n, b, p, NULL, NULL));
        CHECK(memcmp(a, b, nl * sizeof(float)) == 0);
        tc_pool_destroy(p);
    }
    printf("    the same bits on pools of 2, 3 and 8 threads\n");
    CHECK_EQ_U(arena_used(&S), 0);
    tc_lm_free(&m);
}

/* ---- the cache: a sequence cut into calls against the same sequence at once.
 *
 * On the reference kernels the two are the same bits, because every op's order
 * depends only on its own row; that pins the cache's indexing with no tolerance
 * to hide in. The stage-02 GEMM reduces a row differently in a 4-row tile than
 * alone (gemm.h), so there the cut moves the result at rounding level, and the
 * gate is a tolerance, plus the same bound against torch as the whole run. */
static bool run_cut(const tc_lm_t *m, tc_lm_cache_t *c, const int32_t *ids, int n,
                    const int *cut, float *logits, tc_pool_t *pool)
{
    c->n_past = 0;
    for (int i = 0, k = 0; i < n; i += cut[k++]) {
        const int step = cut[k];
        if (tc_lm_forward(m, c, ids + i, step, logits + (size_t)i * (size_t)m->n_vocab, step,
                          &S, pool, NULL, NULL) != TC_LM_OK || c->n_past != i + step) return false;
    }
    return true;
}

static void section_cache(void)
{
    tc_lm_t m;
    if (!tc_lm_load(&m, FX_LM, &A)) { CHECK(false); return; }
    int n;
    const int32_t *ids = tokens("lm", &n);
    const size_t V = (size_t)m.n_vocab, nl = (size_t)n * V;
    float *whole = floats(nl), *got = floats(nl), *one = floats(nl);
    tc_lm_cache_t c;
    CHECK(tc_lm_cache_init(&c, &m, n, &A));
    int ones[49], cuts[4][49] = { { 48, 1 }, { 1, 48 }, { 7, 1, 1, 13, 4, 3, 2, 18 }, { 16, 16, 16, 1 } };
    CHECK_EQ_U(n, 49);
    for (int i = 0; i < n; i++) ones[i] = 1;

    m.reference = true;
    CHECK(run_all(&m, ids, n, whole, NULL, NULL, NULL));
    CHECK(run_cut(&m, &c, ids, n, ones, got, NULL));
    CHECK(memcmp(whole, got, nl * sizeof(float)) == 0);
    for (int i = 0; i < 4; i++) {
        memset(got, 0, nl * sizeof(float));
        CHECK(run_cut(&m, &c, ids, n, cuts[i], got, NULL));
        CHECK(memcmp(whole, got, nl * sizeof(float)) == 0);
    }
    /* Rewind: feed other tokens after position 20, come back, and continue. */
    c.n_past = 20;
    CHECK(tc_lm_forward(&m, &c, ids, 10, got, 1, &S, NULL, NULL, NULL) == TC_LM_OK);
    CHECK(memcmp(got, whole + 29 * V, V * sizeof(float)) != 0);
    c.n_past = 20;
    CHECK(tc_lm_forward(&m, &c, ids + 20, n - 20, got, n - 20, &S, NULL, NULL, NULL) == TC_LM_OK);
    CHECK(memcmp(got, whole + 20 * V, (size_t)(n - 20) * V * sizeof(float)) == 0);
    /* Full: refused, and what is there still stands. */
    CHECK(tc_lm_forward(&m, &c, ids, 1, got, 1, &S, NULL, NULL, NULL) == TC_LM_CONTEXT_FULL);
    CHECK_EQ_U(c.n_past, n);
    /* Prefill: the last position's logits, whatever the batch. */
    static const int BATCH[] = { 1, 5, 16, 49, 1000 };
    for (size_t i = 0; i < 5; i++) {
        c.n_past = 0;
        CHECK(tc_lm_prefill(&m, &c, ids, n, BATCH[i], got, &S, NULL) == TC_LM_OK);
        CHECK(c.n_past == n && memcmp(got, whole + (size_t)(n - 1) * V, V * sizeof(float)) == 0);
    }
    c.n_past = 1;
    CHECK(tc_lm_prefill(&m, &c, ids, n, 5, got, &S, NULL) == TC_LM_CONTEXT_FULL);
    CHECK_EQ_U(c.n_past, 1);
    CHECK(tc_lm_prefill(&m, &c, ids, n, 0, got, &S, NULL) == TC_LM_BAD_ARG);
    printf("   cache, reference kernels: one token at a time, 4 other cuts, a rewind and"
           " 5 prefill batches\n     all give the bits of the whole sequence\n");

    m.reference = false;
    CHECK(run_all(&m, ids, n, whole, NULL, NULL, NULL));
    CHECK(run_cut(&m, &c, ids, n, ones, one, NULL));
    within("one at a time vs whole", one, whole, nl, 1e-4);
    within("one at a time vs torch", one, fixture("lm.logits", nl), nl, 1e-4);
    tc_pool_t *p = tc_pool_create(4);
    CHECK(run_cut(&m, &c, ids, n, ones, got, p));
    CHECK(memcmp(one, got, nl * sizeof(float)) == 0);
    tc_pool_destroy(p);
    tc_lm_free(&m);
}

/* ---- quantized weights: a Q8_0 copy of the model must give the bits of the
 * fp32 model that holds its decoded weights. gemm.h promises that per matmul;
 * here it says the forward hands every matrix over in the right shape. */

static void quantize_q8_0(unsigned char *dst, const float *src, size_t n)
{
    for (size_t b = 0; b < n / 32; b++, dst += 34, src += 32) {
        float mx = 0.0f;
        for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(src[i]));
        /* A power of two is exact in f16 and keeps the encoder obvious. */
        int e = 0;
        (void)frexpf(mx / 127.0f, &e);
        const uint16_t h = (uint16_t)((unsigned)(e + 15) << 10);
        memcpy(dst, &h, 2);
        const float d = ldexpf(1.0f, e);
        for (int i = 0; i < 32; i++) dst[2 + i] = (unsigned char)(signed char)lrintf(src[i] / d);
    }
}

static void section_quantized(void)
{
    tc_lm_t q, f;
    if (!tc_lm_load(&q, FX_LM, &A) || !tc_lm_load(&f, FX_LM, &A)) { CHECK(false); return; }
    for (int l = -1; l < q.n_layer; l++) {
        tc_lm_mat_t *qm[7], *fm[7];
        int k = 0;
        if (l < 0) {
            qm[k] = &q.embd; fm[k++] = &f.embd;
            qm[k] = &q.output; fm[k++] = &f.output;
        } else {
            tc_lm_block_t *x = &q.blocks[l], *y = &f.blocks[l];
            tc_lm_mat_t *const xs[] = { &x->q, &x->k, &x->v, &x->out, &x->gate, &x->up, &x->down };
            tc_lm_mat_t *const ys[] = { &y->q, &y->k, &y->v, &y->out, &y->gate, &y->up, &y->down };
            for (; k < 7; k++) { qm[k] = xs[k]; fm[k] = ys[k]; }
        }
        for (int i = 0; i < k; i++) {
            const size_t n = (size_t)qm[i]->n_in * (size_t)qm[i]->n_out;
            unsigned char *blocks = arena_alloc_or_die(&A, n / 32 * 34, 64);
            float *back = floats(n);
            quantize_q8_0(blocks, (const float *)qm[i]->data, n);
            CHECK(tc_dequant(back, blocks, n, GGML_TYPE_Q8_0));
            qm[i]->data = blocks;
            qm[i]->type = GGML_TYPE_Q8_0;
            fm[i]->data = back;
        }
    }
    int n;
    const int32_t *ids = tokens("lm", &n);
    const size_t nl = (size_t)n * (size_t)q.n_vocab;
    float *a = floats(nl), *b = floats(nl);
    CHECK(run_all(&q, ids, n, a, NULL, NULL, NULL));
    CHECK(run_all(&f, ids, n, b, NULL, NULL, NULL));
    CHECK(memcmp(a, b, nl * sizeof(float)) == 0);
    tc_pool_t *p = tc_pool_create(4);
    CHECK(run_all(&q, ids, n, b, p, NULL, NULL));
    CHECK(memcmp(a, b, nl * sizeof(float)) == 0);
    tc_pool_destroy(p);
    const double cost = worst(a, fixture("lm.logits", nl), nl);
    printf("   Q8_0 copy: the bits of its decoded weights, on 1 and 4 threads"
           " (logits move %.2f from fp32's)\n", cost);
    CHECK(cost > 1e-3);                     /* it did run on other weights */
    tc_lm_free(&q);
    tc_lm_free(&f);
}

/* The same promise for Q4_K, whose 256-weight blocks do not fit the fixture's
 * width: one wide layer put together here, random blocks, no file. The numbers
 * mean nothing; that both runs give the same bits is the check. */
static uint32_t rng_state = 7;
static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}

static void q4_k_pair(tc_lm_mat_t *q, tc_lm_mat_t *f, int n_in, int n_out)
{
    const size_t n = (size_t)n_in * (size_t)n_out, bytes = n / TC_Q4_K_QK * TC_Q4_K_BYTES;
    unsigned char *w = arena_alloc_or_die(&A, bytes, 64);
    float *back = floats(n);
    for (size_t i = 0; i < bytes; i++) w[i] = (unsigned char)(rnd() >> 24);
    for (size_t b = 0; b < bytes; b += TC_Q4_K_BYTES) {
        const uint16_t d = 0x0C00, dmin = 0x1400;       /* 2^-12 and 2^-10 */
        memcpy(w + b, &d, 2);
        memcpy(w + b + 2, &dmin, 2);
    }
    CHECK(tc_dequant(back, w, n, GGML_TYPE_Q4_K));
    *q = (tc_lm_mat_t){ w, GGML_TYPE_Q4_K, n_in, n_out };
    *f = (tc_lm_mat_t){ back, GGML_TYPE_F32, n_in, n_out };
}

static void section_q4_k(void)
{
    enum { D = 256, V = 32, T = 9 };
    static float one[D];
    static double freq[32];
    for (int i = 0; i < D; i++) one[i] = 1.0f;
    tc_ref_rope_freqs(freq, 64, 10000.0, NULL);
    tc_lm_block_t bq = { .attn_norm = one, .ffn_norm = one }, bf = bq;
    tc_lm_t q = { .n_layer = 1, .d_model = D, .n_head = 4, .n_kv_head = 1, .head_dim = 64,
                  .d_ffn = 512, .n_vocab = V, .n_ctx_train = T, .rms_eps = 1e-5f,
                  .norm = one, .blocks = &bq, .rope_freq = freq };
    tc_lm_t f = q;
    f.blocks = &bf;
    q4_k_pair(&q.embd, &f.embd, D, V);
    q4_k_pair(&q.output, &f.output, D, V);
    q4_k_pair(&bq.q, &bf.q, D, D);
    q4_k_pair(&bq.k, &bf.k, D, 64);
    q4_k_pair(&bq.v, &bf.v, D, 64);
    q4_k_pair(&bq.out, &bf.out, D, D);
    q4_k_pair(&bq.gate, &bf.gate, D, 512);
    q4_k_pair(&bq.up, &bf.up, D, 512);
    q4_k_pair(&bq.down, &bf.down, 512, D);
    static const int32_t ids[T] = { 3, 1, 4, 1, 5, 9, 2, 6, 31 };
    static float a[T * V], b[T * V];
    tc_lm_cache_t c;
    CHECK(tc_lm_cache_init(&c, &q, T, &A));
    /* eight at once take the kernel's panel path, the ninth its GEMV path */
    const int cut[2] = { T - 1, 1 };
    CHECK(run_cut(&q, &c, ids, T, cut, a, NULL));
    CHECK(run_cut(&f, &c, ids, T, cut, b, NULL));
    CHECK(memcmp(a, b, sizeof a) == 0);
    CHECK(isfinite(a[0]) && a[0] != a[1]);
    tc_pool_t *p = tc_pool_create(4);
    CHECK(run_cut(&q, &c, ids, T, cut, b, p));
    CHECK(memcmp(a, b, sizeof a) == 0);
    tc_pool_destroy(p);
    printf("   Q4_K layer: the bits of its decoded weights, prefill and decode, on 1 and 4 threads\n");
}

/* ---------------------------------------------------------------- contract */

static void section_contract(void)
{
    tc_lm_t m;
    if (!tc_lm_load(&m, FX_LM, &A)) { CHECK(false); return; }
    float *lg = floats((size_t)m.n_vocab * 4);
    tc_lm_cache_t c;
    CHECK(!tc_lm_cache_init(&c, &m, 0, &A));
    CHECK(!tc_lm_cache_init(&c, &m, m.n_ctx_train + 1, &A));
    arena_t none = { 0 };
    CHECK(!tc_lm_cache_init(&c, &m, 4, &none));
    CHECK(tc_lm_cache_init(&c, &m, 4, &A));
    /* 2 (k and v) x 2 layers x 2 heads x 16 wide x 4 bytes */
    CHECK_EQ_U(tc_lm_cache_bytes_per_token(&m), 512);

    const int32_t ids[5] = { 1, 2, 3, 4, 5 }, neg[1] = { -1 }, big[1] = { m.n_vocab };
    CHECK(tc_lm_forward(&m, &c, ids, 0, lg, 0, &S, NULL, NULL, NULL) == TC_LM_BAD_ARG);
    CHECK(tc_lm_forward(&m, &c, ids, 2, lg, 3, &S, NULL, NULL, NULL) == TC_LM_BAD_ARG);
    CHECK(tc_lm_forward(&m, &c, ids, 2, lg, -1, &S, NULL, NULL, NULL) == TC_LM_BAD_ARG);
    CHECK(tc_lm_forward(&m, &c, neg, 1, lg, 1, &S, NULL, NULL, NULL) == TC_LM_BAD_TOKEN);
    CHECK(tc_lm_forward(&m, &c, big, 1, lg, 1, &S, NULL, NULL, NULL) == TC_LM_BAD_TOKEN);
    CHECK(tc_lm_forward(&m, &c, ids, 5, lg, 1, &S, NULL, NULL, NULL) == TC_LM_CONTEXT_FULL);
    CHECK_EQ_U(c.n_past, 0);

    /* The scratch bound is enough, and every smaller arena is refused whole. */
    const size_t need = tc_lm_scratch_bytes(&m, 4, 4, 1);
    arena_t exact = arena_create(need, "exact");
    exact.cap = need;                       /* arena_create rounds up to a page */
    CHECK(tc_lm_forward(&m, &c, ids, 4, lg, 4, &exact, NULL, NULL, NULL) == TC_LM_OK);
    CHECK_EQ_U(c.n_past, 4);
    c.n_past = 0;
    for (size_t cap = 0; cap + 8 * 64 < need; cap += 997) {
        exact.cap = cap;
        CHECK(tc_lm_forward(&m, &c, ids, 4, lg, 4, &exact, NULL, NULL, NULL) == TC_LM_NO_SCRATCH);
        CHECK(c.n_past == 0 && exact.used == 0);
    }
    exact.cap = need;
    arena_destroy(&exact);
    tc_lm_free(&m);
}

/* Each edit replaces bytes of lm.gguf in place and must turn it into a file
 * that is refused for the stated reason. */
static void refused(const unsigned char *file, size_t n, const char *find, const void *put,
                    size_t put_len, size_t skip, const char *needle)
{
    const char *dir = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/tc_lm_test_XXXXXX", dir != NULL && *dir ? dir : "/tmp");
    unsigned char *copy = malloc(n);
    if (copy == NULL) exit(1);
    memcpy(copy, file, n);
    const size_t fl = strlen(find);
    size_t at = 0;
    while (at + fl <= n && memcmp(copy + at, find, fl) != 0) at++;
    CHECK(at + fl <= n);
    if (at + fl > n) { fprintf(stderr, "  '%s' is not in the file\n", find); free(copy); return; }
    memcpy(copy + at + skip, put, put_len);

    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) { free(copy); return; }
    const bool written = write(fd, copy, n) == (ssize_t)n;
    close(fd);
    free(copy);
    CHECK(written);
    const size_t mark = arena_mark(&A);
    tc_lm_t m;
    const bool ok = tc_lm_load(&m, path, &A);
    unlink(path);
    CHECK(!ok);
    const bool says = !ok && strstr(m.err, needle) != NULL;
    CHECK(says);
    if (!says) fprintf(stderr, "  %s: expected \"%s\", got \"%s\"\n", find, needle,
                       ok ? "loaded" : m.err);
    if (ok) tc_lm_free(&m);
    arena_release(&A, mark);
}

static void section_refusals(void)
{
    FILE *f = fopen(FX_LM, "rb");
    if (f == NULL) exit(1);
    fseek(f, 0, SEEK_END);
    const size_t n = (size_t)ftell(f);
    rewind(f);
    unsigned char *file = malloc(n);
    if (file == NULL || fread(file, 1, n, f) != n) exit(1);
    fclose(f);

    static const char *const KEY[] = {
        "llama.block_count", "llama.context_length", "llama.embedding_length",
        "llama.feed_forward_length", "llama.vocab_size", "llama.attention.head_count_kv",
        "llama.rope.dimension_count", "llama.rope.freq_base",
        "llama.attention.layer_norm_rms_epsilon",
    };
    for (size_t i = 0; i < sizeof KEY / sizeof KEY[0]; i++)
        refused(file, n, KEY[i], "X", 1, 0, KEY[i]);                /* the key is gone */
    refused(file, n, "llama.block_count", "X", 1, 12, "is not implemented");  /* unknown key */

    /* A u32 value follows its key and a 4-byte type. */
#define VALUE(key, v, needle) do {                                             \
        const uint32_t v_ = (v);                                               \
        refused(file, n, key, &v_, 4, sizeof key - 1 + 4, needle);             \
    } while (0)
    VALUE("llama.attention.head_count_kv", 3u, "do not share");
    VALUE("llama.rope.dimension_count", 8u, "8 of 16");
    VALUE("llama.block_count", 3u, "missing tensor 'blk.2.attn_norm.weight'");
    VALUE("llama.block_count", 1u, "would not be read");
    VALUE("llama.block_count", 0u, "'llama.block_count' is 0");
    VALUE("llama.vocab_size", 447u, "token_embd.weight");
    VALUE("llama.feed_forward_length", 64u, "ffn_gate.weight");
#undef VALUE
    refused(file, n, "blk.1.attn_k.weight", "X", 1, 0, "missing tensor 'blk.1.attn_k.weight'");
    refused(file, n, "rope_freqs.weight", "X", 1, 0, "'Xope_freqs.weight' would not be read");
    /* name, u32 rank, two u64 dims, then the type: Q4_0 has no kernel. */
    const uint32_t q4_0 = GGML_TYPE_Q4_0;
    refused(file, n, "blk.0.ffn_up.weight", &q4_0, 4, 19 + 4 + 16, "Q4_0");
    free(file);

    tc_lm_t m;
    CHECK(!tc_lm_load(&m, FX_REF, &A) && strstr(m.err, "tc-lm-fixtures") != NULL);
    CHECK(!tc_lm_load(&m, "tests/fixtures/none.gguf", &A) && m.err[0] != '\0');
}

/* ------------------------------------------------------- a real checkpoint */

/* Correlation, over all heads, between the log norms of a head's rows i and
 * i + step, each head's own level removed. */
static double row_correlation(const double *lognorm, int n_head, int hd, int step)
{
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = 0;
    for (int h = 0; h < n_head; h++) {
        const double *r = lognorm + h * hd;
        double mean = 0;
        for (int i = 0; i < hd; i++) mean += r[i] / hd;
        for (int i = 0; i + step < hd; i++) {
            const double x = r[i] - mean, y = r[i + step] - mean;
            sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; n += 1;
        }
    }
    return (sxy - sx * sy / n) / sqrt((sxx - sx * sx / n) * (syy - sy * sy / n));
}

/* Which rows of a head turn together, read off the weights. Row size follows
 * rotary frequency smoothly. If rows i and i + hd/2 shared a frequency, the
 * profile would repeat with that period and those rows would correlate as
 * neighbours do; if (2i, 2i+1) share one, it is a single trend over the head.
 * The layers were picked after looking at several: the first ones show little
 * trend and decide nothing. */
static void rotary_layout(const gguf_t *g, const tc_lm_t *m, int layer)
{
    char nm[64];
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", layer);
    const gguf_tensor_t *q = gguf_tensor(g, nm);
    if (q == NULL || !tc_quant_supported(q->type)) return;
    const int D = m->d_model;
    const size_t rb = tc_quant_row_bytes(q->type, D);
    double *ln = arena_alloc_or_die(&A, (size_t)D * sizeof *ln, 8);
    float *row = floats((size_t)D);
    bool decoded = true;
    for (int r = 0; r < D; r++) {
        decoded = decoded && tc_dequant(row, (const unsigned char *)q->data + (size_t)r * rb,
                                        (size_t)D, q->type);
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)row[i] * (double)row[i];
        ln[r] = 0.5 * log(s);
    }
    CHECK(decoded);
    const double near = row_correlation(ln, m->n_head, m->head_dim, 1),
                 half = row_correlation(ln, m->n_head, m->head_dim, m->head_dim / 2);
    printf("     %s: row norms correlate %.2f at distance 1, %.2f at %d: adjacent pairs\n",
           nm, near, half, m->head_dim / 2);
    CHECK(near > 0.5 && half < 0.0);
}

static void section_real(void)
{
    const char *path = getenv("TC_REAL_GGUF");
    if (path == NULL || *path == '\0') {
        printf("   \033[33mSKIP\033[0m real checkpoint: set TC_REAL_GGUF to a Llama-3 GGUF to run it\n");
        return;
    }
    /* Structure. The loader checks every key, name and shape before any type,
     * so either it loads or the only complaint left is a type without a kernel. */
    tc_lm_t m;
    const bool ok = tc_lm_load(&m, path, &A);
    const bool type_only = !ok && strstr(m.err, "which has no kernel") != NULL;
    CHECK(ok || type_only);
    printf("   real checkpoint: %s\n", ok ? "loads" : m.err);
    if (!ok && !type_only) return;
    printf("     every key and all tensors as expected: %d layers, width %d, %d heads on %d,"
           " ffn %d, vocab %d, %s, %s; KV cache %zu bytes a token\n",
           m.n_layer, m.d_model, m.n_head, m.n_kv_head, m.d_ffn, m.n_vocab,
           m.tied ? "tied" : "own output matrix", m.rope_scaled ? "rope table" : "no rope table",
           tc_lm_cache_bytes_per_token(&m));
    if (ok) tc_lm_free(&m);

    gguf_t g;
    if (!gguf_open(&g, path, &A)) { CHECK(false); return; }
    if (m.n_layer > 15) {
        rotary_layout(&g, &m, 10);
        rotary_layout(&g, &m, 15);
    }
    /* What the table is: Llama 3.1's published long-context rule (factor 8,
     * low 1, high 4, trained to 8192), as the divisor of each frequency. */
    const gguf_tensor_t *rf = gguf_tensor(&g, "rope_freqs.weight");
    if (rf != NULL && rf->type == GGML_TYPE_F32) {
        double off = 0.0;
        for (int i = 0; i < m.head_dim / 2; i++) {
            const double f = pow((double)m.rope_base, -2.0 * i / m.head_dim);
            const double turns = 8192.0 * f / (2.0 * 3.14159265358979323846);
            const double s = (turns - 1.0) / 3.0;
            const double want = turns > 4.0 ? 1.0 : turns < 1.0 ? 8.0 : 1.0 / ((1.0 - s) / 8.0 + s);
            off = fmax(off, fabs((double)((const float *)rf->data)[i] / want - 1.0));
        }
        printf("     rope_freqs.weight is the Llama 3.1 rule's divisor to %.1e relative\n", off);
        CHECK(off < 1e-5);
    }
    gguf_close(&g);
}

int main(void)
{
    A = arena_create(256ull << 20, "models");
    S = arena_create(64ull << 20, "scratch");
    CHECK(arena_ok(&A) && arena_ok(&S));
    if (!gguf_open(&FX, FX_REF, &A)) { fprintf(stderr, "  %s\n", FX.err); return 1; }

    section_ops();
    static const double LM[5]   = { 0.0, 5e-5, 8e-5, 4e-5, 1e-4 };
    static const double TIED[5] = { 0.0, 2.5e-5, 2.5e-5, 2e-5, 8e-5 };
    section_model("lm", FX_LM, LM);
    section_model("lm_tied", FX_TIED, TIED);
    section_cache();
    section_quantized();
    section_q4_k();
    section_contract();
    section_refusals();
    section_real();

    gguf_close(&FX);
    arena_destroy(&A);
    arena_destroy(&S);
    TT_DONE();
}
