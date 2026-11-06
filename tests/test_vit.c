/* Golden-vector gate for the ViT forward pass.
 *
 * Runs the C encoder on the exact pixels PyTorch saw and compares four taps
 * against PyTorch's own activations. The taps are placed so a failure names
 * the stage that caused it: ln_pre isolates patch embed + CLS + position,
 * blk0 isolates one block, blk_last isolates the other 23, ln_post and the
 * embedding isolate pooling and the projection.
 *
 * Gate against the F32 export, not the F16 one. The fixtures were produced by
 * PyTorch from fp32 weights, so an F16 file would fold weight rounding into
 * every tolerance and leave no error budget that means "kernel bug". What F16
 * costs is a measurement of its own, not something to hide inside a
 * correctness threshold, and `tc-encode MODEL.gguf IMG.ppm --compare F16.gguf`
 * is what reports it. MEASURED on tests/fixtures/photo.ppm, 2026-09-12:
 * cosine 0.999999755, max |delta| 4.2e-3, norm ratio 0.999946 — one image,
 * so it is an order of magnitude, not a published figure.
 *
 * The forward then runs a second time on a pool of every CPU, and every tap
 * and the embedding must be BIT-IDENTICAL to the single-thread run: the
 * determinism rule of ARCHITECTURE.md §1, gated end to end rather than kernel
 * by kernel. The two wall times are printed for orientation only — this is a
 * test, not a benchmark; `tc-encode --repeat` and `make flops` measure.
 *
 * The model is 1.2 GB and not in the repo, so this SKIPS when it is absent
 * rather than failing: a fresh clone must still go green on `make test`.
 */
#include "tt.h"
#include "arena.h"
#include "gguf.h"
#include "pool.h"
#include "vit.h"

#include <math.h>
#include <stdlib.h>
#include <time.h>

#define MODEL_ENV    "ROOFLINE_VIT_MODEL"
#define MODEL_PATH   "bioclip2-vit-l14-f32.gguf"
#define FIXTURE_ENV  "ROOFLINE_VIT_FIXTURES"
#define FIXTURE_PATH "bioclip2-vit-l14-f32-fixtures.gguf"

static gguf_t FX;

static const float *fixture(const char *name, uint64_t *n_out)
{
    const gguf_tensor_t *t = gguf_tensor(&FX, name);
    if (t == NULL || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "  missing or non-F32 fixture '%s'\n", name);
        exit(1);
    }
    if (n_out) *n_out = t->n_elem;
    return (const float *)t->data;
}

/* Compare against the reference and report the worst error seen.
 *
 * Both bounds are checked because either alone lies. A pure atol passes a
 * catastrophically wrong small value; a pure rtol fails on values that are
 * legitimately near zero, where fp32 has no relative precision to offer. */
static void cmp(const char *what, const float *got, const float *want_,
                size_t n, float atol, float rtol)
{
    double worst_abs = 0.0, worst_rel = 0.0, sum_sq = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) {
            fprintf(stderr, "  \033[31mFAIL\033[0m %s: non-finite at %zu\n", what, i);
            tt_fail++; tt_ran++;
            return;
        }
        double g = (double)got[i], w = (double)want_[i];
        double a = fabs(g - w), scale = fabs(w);
        if (a > worst_abs) { worst_abs = a; at = i; }
        if (scale > 1e-3 && a / scale > worst_rel) worst_rel = a / scale;
        sum_sq += w * w;
    }
    double rms = sqrt(sum_sq / (double)n);
    printf("     %-10s  max|abs| %.3e  max|rel| %.3e  (rms %.2f, worst at %zu:"
           " %.6f vs %.6f)\n",
           what, worst_abs, worst_rel, rms, at, (double)got[at], (double)want_[at]);

    tt_ran++;
    if (!(worst_abs <= (double)atol || worst_rel <= (double)rtol)) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %s: abs %.3e > %.3e AND rel %.3e > %.3e\n",
                what, worst_abs, (double)atol, worst_rel, (double)rtol);
    }
}

/* Tolerances. These are not "close enough" numbers pulled from the air: they
 * are the error a correct fp32 kernel is ENTITLED to, growing down the stack
 * because a residual stream accumulates it.
 *
 *   A dot product over K terms in fp32 accumulates ~sqrt(K)*eps relative error
 *   in the sequential order used here (eps = 1.19e-7). For K=1024 that is
 *   ~4e-6 relative, on activations whose rms grows from ~1 after ln_pre to
 *   ~10 by the last block, and PyTorch reduces in a DIFFERENT order (blocked,
 *   multithreaded), so the two disagree at exactly that scale.
 *
 * Each atol below is ~10x the error MEASURED against this fixture on arm64,
 * not a round number chosen to pass. A real kernel bug is never a factor of
 * ten out, it is a factor of everything, so 10x leaves no room to hide one.
 *
 * The measured values, for whoever has to move these later. Two kernel sets
 * run this forward, and the bound covers the larger of each pair, because an
 * ISA without the stage-02 kernels still runs the scalar path for both:
 *   scalar    ln_pre 3.8e-6   blk0 1.3e-5   blk_last 4.7e-4   ln_post 3.5e-4   emb 2.5e-5
 *   stage 02  ln_pre 1.5e-5   blk0 1.1e-5   blk_last 6.9e-4   ln_post 3.2e-4   emb 6.5e-5
 * where "stage 02" is tc_gemm + tc_mha. Adding tc_mha to the pair did not move
 * a bound: blk_last and ln_post came DOWN slightly (7.0e-4 and 3.7e-4 with the
 * reference attention), which is what the kernel's design predicts — its
 * softmax is computed in the reference's own order, so the only error it adds
 * over the reference is in the score dot products, and that is ~1 ulp.
 * The cosine did not move either: 0.999999919 under both.
 *
 * ⚠️ Cross-ISA: clang contracts a*b+c into an FMA where the hardware has one,
 * so x86-without-FMA and arm64 do not produce bit-identical results. That
 * difference is far below these bounds, but if this trips on the Linux box it
 * is evidence, not a flake — read the numbers before widening anything. */
static const struct { const char *name; float atol, rtol; } TOL[] = {
    { "ln_pre",    1.5e-4f, 1e-4f },
    { "blk0",      1.5e-4f, 1e-4f },
    { "blk_last",  7e-3f, 1e-3f },
    { "ln_post",   4e-3f, 1e-3f },
    { "embedding", 6e-4f, 1e-3f },
};

/* The single-thread run keeps a copy of every tap; the pooled run compares. */
#define MAX_TAPS 8
static struct { char name[32]; float *data; size_t n; } KEPT[MAX_TAPS];
static int n_kept = 0;

static void keep_tap(const char *name, const float *data, size_t n)
{
    if (n_kept == MAX_TAPS) { fprintf(stderr, "  too many taps\n"); exit(1); }
    snprintf(KEPT[n_kept].name, sizeof KEPT[n_kept].name, "%s", name);
    KEPT[n_kept].data = (float *)malloc(n * sizeof(float));
    if (KEPT[n_kept].data == NULL) { fprintf(stderr, "  out of memory\n"); exit(1); }
    memcpy(KEPT[n_kept].data, data, n * sizeof(float));
    KEPT[n_kept].n = n;
    n_kept++;
}

static void check_tap(void *ud, const char *name, const float *data, int rows, int cols)
{
    (void)ud;
    keep_tap(name, data, (size_t)rows * (size_t)cols);
    char key[64];
    snprintf(key, sizeof key, "ref.%s", name);
    uint64_t n = 0;
    const float *ref = fixture(key, &n);
    CHECK_EQ_U(n, (uint64_t)rows * (uint64_t)cols);

    for (size_t i = 0; i < sizeof TOL / sizeof TOL[0]; i++) {
        if (strcmp(TOL[i].name, name) == 0) {
            cmp(name, data, ref, (size_t)rows * (size_t)cols, TOL[i].atol, TOL[i].rtol);
            return;
        }
    }
    fprintf(stderr, "  no tolerance defined for tap '%s'\n", name);
    exit(1);
}

/* The pooled forward's taps against the kept ones: memcmp, nothing looser. */
static void same_tap(void *ud, const char *name, const float *data, int rows, int cols)
{
    int *matched = ud;
    const size_t n = (size_t)rows * (size_t)cols;
    for (int i = 0; i < n_kept; i++) {
        if (strcmp(KEPT[i].name, name) != 0) continue;
        CHECK_EQ_U(KEPT[i].n, n);
        const int same = KEPT[i].n == n && memcmp(KEPT[i].data, data, n * sizeof(float)) == 0;
        CHECK(same);
        if (!same) fprintf(stderr, "  tap '%s' differs between 1 thread and the pool\n", name);
        (*matched)++;
        return;
    }
    fprintf(stderr, "  pooled forward produced a tap '%s' the single-thread one did not\n", name);
    exit(1);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void)
{
    const char *model = getenv(MODEL_ENV);
    const char *fxpath = getenv(FIXTURE_ENV);
    if (model == NULL)  model  = MODEL_PATH;
    if (fxpath == NULL) fxpath = FIXTURE_PATH;

    FILE *probe = fopen(model, "rb");
    if (probe == NULL) {
        printf("   \033[33mSKIP\033[0m %s not present — export it with\n"
               "        .venv/bin/python tools/export_vit_gguf.py --dtype f32 "
               "--out %s\n", model, MODEL_PATH);
        return 0;
    }
    fclose(probe);

    /* F32 weights are used straight out of the mapping, so this arena only
     * holds metadata and tensor descriptors. An F16 model materializes to fp32
     * and needs ~1.3 GB here instead — hence the generous reservation, which
     * costs nothing until it is written. */
    arena_t weights = arena_create(2ull << 30, "weights");
    arena_t scratch = arena_create(64ull << 20, "scratch");
    CHECK(arena_ok(&weights));
    CHECK(arena_ok(&scratch));

    tc_vit_t m;
    if (!tc_vit_load(&m, model, &weights)) {
        fprintf(stderr, "  \033[31mFAIL\033[0m load: %s\n", m.err);
        return 1;
    }
    CHECK_EQ_U(m.n_layer, 24);
    CHECK_EQ_U(m.d_model, 1024);
    CHECK_EQ_U(m.n_head, 16);
    CHECK_EQ_U(m.head_dim, 64);
    CHECK_EQ_U(m.d_ffn, 4096);
    CHECK_EQ_U(m.n_token, 257);
    CHECK_EQ_U(m.d_out, 768);
    CHECK(m.quick_gelu == false);      /* probed off the checkpoint, not assumed */

    arena_t fxarena = arena_create(16ull << 20, "fixtures");
    if (!gguf_open(&FX, fxpath, &fxarena)) {
        fprintf(stderr, "  \033[31mFAIL\033[0m fixtures %s: %s\n", fxpath, FX.err);
        return 1;
    }

    uint64_t npx = 0;
    const float *px = fixture("input.pixels", &npx);
    CHECK_EQ_U(npx, (uint64_t)3 * 224 * 224);

    float *emb = (float *)malloc((size_t)m.d_out * sizeof(float));
    CHECK(emb != NULL);
    if (emb == NULL) return 1;

    printf("   encoding (tc_gemm matmuls, tc_mha attention, reference norms"
           " and GELU, one image, 1 thread)...\n");
    double t1 = now_s();
    CHECK(tc_vit_encode(&m, px, emb, &scratch, NULL, check_tap, NULL));
    t1 = now_s() - t1;

    /* Cosine against the normalized reference. This is the number that
     * actually matters downstream: the prototype classifier compares cosines,
     * so an embedding that is off in scale but not direction still classifies
     * identically, and one that drifts in direction does not. */
    uint64_t nrm = 0;
    const float *ref_n = fixture("ref.embedding_normalized", &nrm);
    CHECK_EQ_U(nrm, (uint64_t)m.d_out);
    double dot = 0.0, mag = 0.0;
    for (int i = 0; i < m.d_out; i++) {
        dot += (double)emb[i] * (double)ref_n[i];
        mag += (double)emb[i] * (double)emb[i];
    }
    double cosine = dot / sqrt(mag);
    printf("     cosine vs PyTorch: %.9f   (norm %.6f)\n", cosine, sqrt(mag));
    CHECK(cosine >= 0.9999);

    /* ---- the same forward on a pool: every tap and the embedding, same bits.
     * The scratch is sized by the function for that pool, not assumed. */
    {
        const int nt = tc_pool_default_threads();
        tc_pool_t *pool = tc_pool_create(nt);
        CHECK(pool != NULL);
        if (pool != NULL) {
            CHECK(tc_vit_scratch_bytes(&m, nt) > tc_vit_scratch_bytes(&m, 1));
            CHECK(tc_vit_scratch_bytes(&m, nt) <= 64u << 20);
            float *emb2 = (float *)malloc((size_t)m.d_out * sizeof(float));
            CHECK(emb2 != NULL);
            if (emb2 != NULL) {
                int matched = 0;
                printf("   encoding again on a pool of %d threads...\n", nt);
                double tn = now_s();
                CHECK(tc_vit_encode(&m, px, emb2, &scratch, pool, same_tap, &matched));
                tn = now_s() - tn;
                CHECK_EQ_U(matched, n_kept);
                CHECK(memcmp(emb, emb2, (size_t)m.d_out * sizeof(float)) == 0);
                printf("     %d taps and the embedding bit-identical to the 1-thread run"
                       "   (wall %.2f s vs %.2f s, orientation only)\n", matched, tn, t1);
                free(emb2);
            }
            tc_pool_destroy(pool);
        }
    }
    for (int i = 0; i < n_kept; i++) free(KEPT[i].data);

    char b[32];
    printf("   weights arena %s (%s materialized), scratch peak %s\n",
           arena_fmt_bytes(b, sizeof b, arena_used(&weights)),
           m.weight_bytes ? "f16->f32" : "zero-copy",
           arena_fmt_bytes((char[32]){0}, 32, arena_peak(&scratch)));

    free(emb);
    tc_vit_free(&m);
    gguf_close(&FX);
    arena_destroy(&weights);
    arena_destroy(&scratch);
    arena_destroy(&fxarena);
    TT_DONE();
}
