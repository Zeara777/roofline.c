/* Gate for the stage-02 attention kernel.
 *
 * tc_mha is checked the two ways test_gemm.c checks tc_gemm, for the same
 * reasons:
 *
 *   against tc_ref_mha — the DEFINITION of the op — on shapes chosen to hit
 *   every path in the kernel: the 4-row strip, the 1..3-row strip tail, the
 *   4-key score tile and its key tail, and each of head_dim's three walks
 *   (chunks of 16, chunks of 4, scalar remainder) in both the dot products and
 *   the value accumulation. Multi-head shapes are the point of most of them:
 *   every pointer in this kernel is strided by n_head*head_dim and off by one
 *   head is the bug that a single-head test cannot see.
 *
 *   against the same numpy float64 golden vectors the reference is gated by
 *   (tests/fixtures/ops.gguf), so the fast kernel is anchored to the outside
 *   world and not merely to another file in this repository.
 *
 * The tolerance is far tighter than test_gemm's, and that is a claim about the
 * kernel rather than luck: softmax is computed in the reference's own order
 * and precision, and the value accumulation sweeps s ascending as the
 * reference does, so the ONLY reassociation is in the score dot products,
 * which reduce over head_dim — 64 terms at the ViT shape, not 1024. If this
 * tolerance ever has to be loosened, the thing to look for is a phase that
 * stopped matching the reference's order, not a rounding surplus.
 *
 * Threads are gated more strictly than that: on a pool of 2, 3 and 8 threads
 * the kernel must give the SAME BITS as on none, every shape, with the
 * canary past each pool's scratch intact — the only tolerance ARCHITECTURE.md
 * §1 admits.
 *
 * Tolerances are ~10x the error MEASURED on arm64, not round numbers. Worst
 * measured over every shape below: 7.45e-8 abs (T64 H8 HD64) — one or two ulp
 * of an output of magnitude ~1 — so atol is 8e-7. ABSOLUTE ERROR IS THE
 * OPERATIVE BOUND here, and deliberately: attention output is a convex
 * combination of value rows, so it cannot exceed their magnitude and an
 * absolute bound does not drift with the shape. The relative bound is the
 * escape hatch for an element of real magnitude, and stays tight (1e-5) so
 * that it catches rather than excuses. The worst measured RELATIVE error is
 * 1.03e-2, at T257 H16 HD64, on an element of magnitude 5.8e-6 — a near
 * cancellation, whose abs error is 5.96e-8 and which therefore never reaches
 * the rtol test. That asymmetry is exactly what cmp's both-bounds rule is for.
 */
#include "tt.h"
#include "arena.h"
#include "gguf.h"
#include "mha.h"
#include "ops.h"
#include "pool.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

static gguf_t G;
static arena_t A;

/* As in test_gemm.c: the smallest pool that threads, an odd one, and this
 * machine's CPU count — more claimants than a T=1 shape has chunks. */
static const int POOL_SIZES[] = { 2, 3, 8 };
#define N_POOLS (int)(sizeof POOL_SIZES / sizeof POOL_SIZES[0])
static tc_pool_t *POOLS[N_POOLS];

/* xorshift32, fixed seed: varied signs and magnitudes, same bits every run. */
static uint32_t rng_state = 0x9E3779B9u;
static float frand(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return (float)(x >> 8) * (1.0f / 8388608.0f) - 1.0f;   /* [-1, 1) */
}

static void fill(float *p, size_t n)
{
    for (size_t i = 0; i < n; i++) p[i] = frand();
}

static const float *TN(const char *name)
{
    const gguf_tensor_t *t = gguf_tensor(&G, name);
    if (t == NULL || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "  missing or non-F32 fixture tensor '%s'\n", name);
        exit(1);
    }
    return (const float *)t->data;
}

/* Worst absolute and relative error; fail only when BOTH bounds are exceeded,
 * for the reason test_ops.c gives: either alone lies. */
static void cmp(const char *what, const float *got, const float *want,
                size_t n, float atol, float rtol)
{
    double worst_abs = 0.0, worst_rel = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs((double)got[i] - (double)want[i]);
        double scale = fabs((double)want[i]);
        double r = scale > 1e-6 ? a / scale : 0.0;
        if (a > worst_abs) { worst_abs = a; at = i; }
        if (r > worst_rel) worst_rel = r;
        if (!isfinite(got[i])) {
            fprintf(stderr, "  \033[31mFAIL\033[0m %s: non-finite at %zu\n", what, i);
            exit(1);
        }
    }
    tt_ran++;
    if (worst_abs > (double)atol && worst_rel > (double)rtol) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %-26s abs %.3g (at %zu) rel %.3g"
                        "  [atol %.g rtol %.g]\n",
                what, worst_abs, at, worst_rel, (double)atol, (double)rtol);
    } else {
        printf("   %-26s abs %.3g  rel %.3g\n", what, worst_abs, worst_rel);
    }
}

int main(void)
{
    A = arena_create(96u << 20, "test-mha");
    CHECK(arena_ok(&A));
    for (int i = 0; i < N_POOLS; i++) {
        POOLS[i] = tc_pool_create(POOL_SIZES[i]);
        CHECK(POOLS[i] != NULL);
        if (POOLS[i] == NULL) return 1;
    }
    if (!gguf_open(&G, "tests/fixtures/ops.gguf", &A)) {
        fprintf(stderr, "  %s\n  (run: .venv/bin/python tools/gen_op_fixtures.py)\n", G.err);
        return 1;
    }

    /* ---- the golden vectors the reference is gated by ----
     * numpy float64 attention, T=17 H=4 HD=16: a strip tail row, a multi-head
     * stride, and head_dim exactly one 16-chunk. */
    {
        const int Tn = (int)gguf_u64_or(&G, "mha.T", 0);
        const int H  = (int)gguf_u64_or(&G, "mha.n_head", 0);
        const int HD = (int)gguf_u64_or(&G, "mha.head_dim", 0);
        CHECK(Tn > 0 && H > 0 && HD > 0);
        const size_t n = (size_t)Tn * (size_t)H * (size_t)HD;
        float *out = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *scr = (float *)arena_alloc_or_die(&A,
                         tc_mha_scratch_floats(Tn, 1) * sizeof(float), 64);
        tc_mha(out, TN("mha.q"), TN("mha.k"), TN("mha.v"), Tn, H, HD, scr, NULL);
        cmp("golden mha", out, TN("mha.out"), n, 1e-5f, 1e-5f);
    }

    /* ---- against the reference, every kernel path ----
     * head_dim picks the walk: 64 and 16 are chunk-exact, 20 is 16+4, 13 is
     * 4+4+4+1, 7 is 4+3, 1 and 3 are scalar-only. T picks the strip: 4, 8, 16,
     * 64, 256 are exact, 1..3 are strip-tail-only, 5/7/17/33/257 leave a tail.
     * The last shape is the ViT-L/14 forward's own. */
    static const struct { int T, H, HD; } shapes[] = {
        { 1,   1,  1 },  { 1,   1,  4 },  { 2,   3,  8 },  { 3,   2, 16 },
        { 3,   1,  3 },  { 4,   1, 16 },  { 4,   2, 64 },  { 5,   1, 17 },
        { 5,   4,  7 },  { 7,   3, 20 },  { 8,   4, 13 },  { 16,  2, 32 },
        { 17,  4, 16 },  { 33,  5,  7 },  { 64,  8, 64 },  { 257, 16, 64 },
    };
    const int n_shapes = (int)(sizeof shapes / sizeof shapes[0]);
    for (int i = 0; i < n_shapes; i++) {
        const int Tn = shapes[i].T, H = shapes[i].H, HD = shapes[i].HD;
        const size_t D = (size_t)H * (size_t)HD, n = (size_t)Tn * D;
        const size_t mark = arena_mark(&A);

        float *q  = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *k  = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *v  = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *orf = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *ofs = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *sref = (float *)arena_alloc_or_die(&A, (size_t)Tn * sizeof(float), 64);
        /* 16 floats of canary past what the kernel is allowed to touch: the
         * scratch contract is wider than the reference's and a kernel that
         * quietly needed more would otherwise corrupt a caller's arena. */
        const size_t need = tc_mha_scratch_floats(Tn, 1);
        float *sfst = (float *)arena_alloc_or_die(&A, (need + 16) * sizeof(float), 64);
        fill(q, n);
        fill(k, n);
        fill(v, n);
        for (size_t j = 0; j < 16; j++) sfst[need + j] = -7.5f;

        tc_ref_mha(orf, q, k, v, Tn, H, HD, sref);
        tc_mha(ofs, q, k, v, Tn, H, HD, sfst, NULL);

        char what[64];
        snprintf(what, sizeof what, "vs ref T%d H%d HD%d", Tn, H, HD);
        cmp(what, ofs, orf, n, 8e-7f, 1e-5f);

        for (size_t j = 0; j < 16; j++) CHECK(sfst[need + j] == -7.5f);

        /* same input, second call: the reduction order is fixed, so the bits
         * must be too — this is the property threading must not break */
        if (Tn == 257 || Tn == 17) {
            float *o2 = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
            tc_mha(o2, q, k, v, Tn, H, HD, sfst, NULL);
            CHECK(memcmp(ofs, o2, n * sizeof(float)) == 0);
        }

        /* ...and the same bits on a pool of any size, each thread in its own
         * slice of a scratch sized for that pool, with a canary past the
         * whole of it. Output poisoned first so an unrun chunk fails too. */
        for (int pi = 0; pi < N_POOLS; pi++) {
            const size_t needp = tc_mha_scratch_floats(Tn, POOL_SIZES[pi]);
            CHECK_EQ_U(needp, need * (size_t)POOL_SIZES[pi]);
            float *op = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
            float *sp = (float *)arena_alloc_or_die(&A, (needp + 16) * sizeof(float), 64);
            for (size_t j = 0; j < n; j++) op[j] = -12345.0f;
            for (size_t j = 0; j < 16; j++) sp[needp + j] = -7.5f;
            tc_mha(op, q, k, v, Tn, H, HD, sp, POOLS[pi]);
            CHECK(memcmp(ofs, op, n * sizeof(float)) == 0);
            for (size_t j = 0; j < 16; j++) CHECK(sp[needp + j] == -7.5f);
        }
        arena_release(&A, mark);
    }

    /* ---- the softmax rows must still be a distribution ----
     * Attention output is a convex combination of value rows, so every output
     * element lies within that head's min/max of v. A dropped or doubled
     * weight passes a loose tolerance but not this. */
    {
        const int Tn = 37, H = 3, HD = 20;
        const size_t D = (size_t)H * (size_t)HD, n = (size_t)Tn * D;
        const size_t mark = arena_mark(&A);
        float *q = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *k = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *v = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *o = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *s = (float *)arena_alloc_or_die(&A,
                       tc_mha_scratch_floats(Tn, 1) * sizeof(float), 64);
        fill(q, n);
        fill(k, n);
        fill(v, n);
        tc_mha(o, q, k, v, Tn, H, HD, s, NULL);
        for (int h = 0; h < H; h++)
            for (int d = 0; d < HD; d++) {
                const size_t col = (size_t)h * (size_t)HD + (size_t)d;
                float lo = INFINITY, hi = -INFINITY;
                for (int t = 0; t < Tn; t++) {
                    const float x = v[(size_t)t * D + col];
                    if (x < lo) lo = x;
                    if (x > hi) hi = x;
                }
                for (int t = 0; t < Tn; t++) {
                    const float y = o[(size_t)t * D + col];
                    CHECK(y >= lo - 1e-5f && y <= hi + 1e-5f);
                }
            }
        arena_release(&A, mark);
    }

    /* ---- large scores: the max-subtraction is what keeps this finite ----
     * exp(score) overflows fp32 above ~88. Scaled-up q and k drive the scores
     * past that, so this fails outright if the shift is dropped, rather than
     * drifting within a tolerance. */
    {
        const int Tn = 9, H = 2, HD = 16;
        const size_t D = (size_t)H * (size_t)HD, n = (size_t)Tn * D;
        const size_t mark = arena_mark(&A);
        float *q = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *k = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *v = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *o = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        float *sr = (float *)arena_alloc_or_die(&A, (size_t)Tn * sizeof(float), 64);
        float *sf = (float *)arena_alloc_or_die(&A,
                        tc_mha_scratch_floats(Tn, 1) * sizeof(float), 64);
        float *orr = (float *)arena_alloc_or_die(&A, n * sizeof(float), 64);
        fill(q, n);
        fill(k, n);
        fill(v, n);
        for (size_t j = 0; j < n; j++) { q[j] *= 60.0f; k[j] *= 60.0f; }
        tc_ref_mha(orr, q, k, v, Tn, H, HD, sr);
        tc_mha(o, q, k, v, Tn, H, HD, sf, NULL);
        for (size_t j = 0; j < n; j++) CHECK(isfinite(o[j]));
        cmp("saturating scores", o, orr, n, 8e-7f, 1e-5f);
        arena_release(&A, mark);
    }

    /* ---- degenerate sizes delegate to the reference: bit-identical ----
     * Zero and negative. A zero dimension has an answer, and it writes no
     * output. A negative one has none: tc_ref_mha refuses it before any cast
     * to size_t (where -1 is SIZE_MAX, and the loops would walk the address
     * space — ASAN caught exactly that on T = -1) and returns having read and
     * written nothing, scratch included. tc_mha is not separately guarded: it
     * delegates every dimension <= 0 to the reference, so it is exactly as
     * safe as the definition it is checked against, never quietly safer, and
     * the memcmp below holds on the refused cases as on the rest. The loader
     * still refuses nonsense dimensions first (tc_vit_load); this is what a
     * caller that skips it gets. tc_mha_scratch_floats is total too, since a
     * caller sizes an allocation from it before any of that is known. */
    {
        float q[16], k[16], v[16], orr[16], ofs[16], s[64];
        fill(q, 16);
        fill(k, 16);
        fill(v, 16);
        const struct { int T, H, HD; } bad[] = {
            { 0, 2, 4 }, { 2, 0, 4 }, { 2, 2, 0 }, { 0, 0, 0 },
            { -1, 2, 4 }, { 2, -1, 4 }, { 2, 2, -1 }, { -1, -1, -1 },
            { 0, -1, 4 }, { INT_MIN, 2, 4 },
            /* n_head * head_dim past INT_MAX: the product is formed in size_t.
             * T = 0 keeps the buffers out of it, so what is gated is the
             * multiply, and it is UBSan (make ASAN=1) that can see it. */
            { 0, 2, INT_MAX }, { 0, 65536, 65536 },
        };
        const int n_bad = (int)(sizeof bad / sizeof bad[0]);
        for (int i = 0; i < n_bad; i++) {
            const bool refused = bad[i].T < 0 || bad[i].H < 0 || bad[i].HD < 0;
            for (int j = 0; j < 16; j++) { orr[j] = 3.0f; ofs[j] = 3.0f; }
            for (int j = 0; j < 64; j++) s[j] = -7.5f;
            tc_ref_mha(orr, q, k, v, bad[i].T, bad[i].H, bad[i].HD, s);
            for (int j = 0; j < 16; j++) CHECK(orr[j] == 3.0f);
            if (refused) for (int j = 0; j < 64; j++) CHECK(s[j] == -7.5f);
            tc_mha(ofs, q, k, v, bad[i].T, bad[i].H, bad[i].HD, s, NULL);
            CHECK(memcmp(orr, ofs, sizeof orr) == 0);
            tc_mha(ofs, q, k, v, bad[i].T, bad[i].H, bad[i].HD, s, POOLS[N_POOLS - 1]);
            CHECK(memcmp(orr, ofs, sizeof orr) == 0);
            if (refused) for (int j = 0; j < 64; j++) CHECK(s[j] == -7.5f);
        }
        /* and the scratch the caller must size from is zero for those */
        CHECK_EQ_U(tc_mha_scratch_floats(0, 1), 0);
        CHECK_EQ_U(tc_mha_scratch_floats(-3, 1), 0);
        CHECK_EQ_U(tc_mha_scratch_floats(257, 0), 0);
        CHECK_EQ_U(tc_mha_scratch_floats(257, -1), 0);
        CHECK_EQ_U(tc_mha_scratch_floats(257, 1) >= 257, 1);
        CHECK_EQ_U(tc_mha_scratch_floats(5, 3), 3 * tc_mha_scratch_floats(5, 1));
    }

    for (int i = 0; i < N_POOLS; i++) tc_pool_destroy(POOLS[i]);

    gguf_close(&G);
    arena_destroy(&A);
    TT_DONE();
}
