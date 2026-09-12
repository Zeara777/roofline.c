/* Golden-vector gate for preprocessing: PIL's arithmetic, or a different pipeline.
 *
 * The fixtures in tests/fixtures/image.gguf were produced by PIL + numpy, and
 * the generator asserts — before writing anything — that its own reference
 * equals the transform open_clip actually builds. So what is gated here is the
 * library, not a paraphrase of it.
 *
 * The gate is EQUALITY, not a tolerance, and that is the whole point. PIL
 * resamples 8-bit images in 22-bit fixed point and clips to a byte after every
 * pass, so a float bicubic — however principled — lands up to 1/255 per channel
 * away. Divided by a CLIP std of ~0.26 that is ~1.4e-2 in tensor space, which
 * is ~500x the 2.5e-5 that f16 weights cost on the embedding. Since measuring
 * that f16 cost is why this engine exists, a tolerance wide enough to admit a
 * "close enough" resampler would swallow the entire measurement. Bytes match,
 * or the port is wrong.
 *
 * Stages are checked separately, and in order — size, resize, crop, normalize,
 * then the whole pipeline — so a failure names the stage that caused it rather
 * than just the result. The normalize check runs on the REFERENCE crop, not on
 * ours, so a crop bug cannot masquerade as a normalize bug.
 *
 * Unlike test_vit, nothing here is skippable: the fixture is 1.2 MB and lives
 * in the repo, so this gate runs on a fresh clone with no model present.
 */
#include "tt.h"
#include "arena.h"
#include "gguf.h"
#include "image.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define FIXTURE_ENV  "ROOFLINE_IMAGE_FIXTURES"
#define FIXTURE_PATH "tests/fixtures/image.gguf"

static gguf_t FX;

/* A missing fixture key is a broken fixture, not a failed check: there is
 * nothing to report a tolerance about, so stop rather than emit noise. */
static int need_u32(const char *key)
{
    uint64_t v = 0;
    if (!gguf_get_u64(&FX, key, &v)) {
        fprintf(stderr, "  fixture is missing key '%s'\n", key);
        exit(1);
    }
    return (int)v;
}

/* 8-bit pixels travel as ggml I8 (there is no unsigned byte type) and come
 * back as the bytes they were — see tools/gguf_writer.py. */
static const uint8_t *need_bytes(const char *key, uint64_t want_n)
{
    const gguf_tensor_t *t = gguf_tensor(&FX, key);
    if (t == NULL || t->type != GGML_TYPE_I8) {
        fprintf(stderr, "  fixture '%s' missing or not I8\n", key);
        exit(1);
    }
    if (t->n_elem != want_n) {
        fprintf(stderr, "  fixture '%s' has %llu elements, expected %llu\n",
                key, (unsigned long long)t->n_elem, (unsigned long long)want_n);
        exit(1);
    }
    return (const uint8_t *)t->data;
}

static const float *opt_floats(const char *key, uint64_t want_n)
{
    const gguf_tensor_t *t = gguf_tensor(&FX, key);
    if (t == NULL) return NULL;
    if (t->type != GGML_TYPE_F32 || t->n_elem != want_n) {
        fprintf(stderr, "  fixture '%s' is not %llu F32 elements\n",
                key, (unsigned long long)want_n);
        exit(1);
    }
    return (const float *)t->data;
}

/* Byte equality, reported so a near-miss is distinguishable from a rewrite:
 * "3 bytes differ by 1" is a rounding bug, "all of them" is a wrong filter. */
static void cmp_bytes(const char *what, const uint8_t *got, const uint8_t *want,
                      size_t n)
{
    size_t bad = 0, first = 0;
    int worst = 0;
    for (size_t i = 0; i < n; i++) {
        int d = (int)got[i] - (int)want[i];
        if (d != 0) {
            if (bad == 0) first = i;
            bad++;
            if (d < 0) d = -d;
            if (d > worst) worst = d;
        }
    }
    tt_ran++;
    if (bad != 0) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %s: %zu of %zu bytes differ, "
                        "worst |d| %d, first at %zu (%u vs %u)\n",
                what, bad, n, worst, first,
                (unsigned)got[first], (unsigned)want[first]);
    }
}

/* Exact too, and it is not optimism: ToTensor and Normalize are the same three
 * fp32 operations in the same order on both sides, with no reduction to
 * reassociate and no contraction available, so any difference is a real one.
 * The worst |diff| is printed on failure to say how real. */
static void cmp_f32_exact(const char *what, const float *got, const float *want,
                          size_t n)
{
    size_t bad = 0, at = 0;
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) {
            tt_ran++; tt_fail++;
            fprintf(stderr, "  \033[31mFAIL\033[0m %s: non-finite at %zu\n", what, i);
            return;
        }
        if (got[i] != want[i]) {
            double d = fabs((double)got[i] - (double)want[i]);
            if (bad == 0) at = i;
            bad++;
            if (d > worst) { worst = d; at = i; }
        }
    }
    tt_ran++;
    if (bad != 0) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %s: %zu of %zu floats differ, "
                        "worst %.3e at %zu (%.9f vs %.9f)\n",
                what, bad, n, worst, at, (double)got[at], (double)want[at]);
    }
}

static void run_case(const char *name, const float mean[3], const float std[3],
                     arena_t *scratch)
{
    char key[160];

    snprintf(key, sizeof key, "case.%s.w", name);         int w  = need_u32(key);
    snprintf(key, sizeof key, "case.%s.h", name);         int h  = need_u32(key);
    snprintf(key, sizeof key, "case.%s.target", name);    int tg = need_u32(key);
    snprintf(key, sizeof key, "case.%s.resized_w", name); int rw = need_u32(key);
    snprintf(key, sizeof key, "case.%s.resized_h", name); int rh = need_u32(key);

    snprintf(key, sizeof key, "in.%s", name);
    const uint8_t *in = need_bytes(key, (uint64_t)w * (uint64_t)h * 3);
    snprintf(key, sizeof key, "ref.resized.%s", name);
    const uint8_t *ref_rs = need_bytes(key, (uint64_t)rw * (uint64_t)rh * 3);
    snprintf(key, sizeof key, "ref.crop.%s", name);
    const uint8_t *ref_cr = need_bytes(key, (uint64_t)tg * (uint64_t)tg * 3);
    snprintf(key, sizeof key, "ref.tensor.%s", name);
    const float *ref_t = opt_floats(key, (uint64_t)tg * (uint64_t)tg * 3);

    printf("     %-13s %3dx%-3d -> resize %3dx%-3d -> crop %d%s\n",
           name, w, h, rw, rh, tg, ref_t ? "  + tensor" : "");

    /* 1. the size torchvision would have chosen */
    int gw = -1, gh = -1;
    tc_image_resized_size(w, h, tg, &gw, &gh);
    CHECK_EQ_U(gw, rw);
    CHECK_EQ_U(gh, rh);

    /* Exact allocations, so a one-byte overrun is an ASAN report, not a
     * write into slack that nothing notices. */
    size_t n_rs = (size_t)rw * (size_t)rh * 3;
    size_t n_cr = (size_t)tg * (size_t)tg * 3;
    uint8_t *rs = (uint8_t *)malloc(n_rs);
    uint8_t *cr = (uint8_t *)malloc(n_cr);
    float   *tn = (float *)malloc(n_cr * sizeof(float));
    float   *pp = (float *)malloc(n_cr * sizeof(float));
    CHECK(rs != NULL && cr != NULL && tn != NULL && pp != NULL);
    if (rs == NULL || cr == NULL || tn == NULL || pp == NULL) exit(1);

    /* 2. the resample itself */
    CHECK(tc_image_resize_bicubic(rs, rw, rh, in, w, h, scratch));
    cmp_bytes("resize", rs, ref_rs, n_rs);

    /* 3. the crop, from the reference resize so stage 2 cannot cascade */
    tc_image_center_crop(cr, tg, tg, ref_rs, rw, rh);
    cmp_bytes("crop", cr, ref_cr, n_cr);

    if (ref_t != NULL) {
        /* 4. normalize, again from the reference input */
        tc_image_to_tensor(tn, ref_cr, tg, tg, mean, std);
        cmp_f32_exact("normalize", tn, ref_t, n_cr);

        /* 5. and the composition of all of it */
        char err[128] = "unset";
        CHECK(tc_image_preprocess(pp, in, w, h, tg, mean, std, scratch, err));
        CHECK_STR(err, "");
        cmp_f32_exact("preprocess", pp, ref_t, n_cr);
    }

    free(rs); free(cr); free(tn); free(pp);
}

/* The contract cases: the shapes that have no fixture because no reference
 * image would exercise them — arithmetic limits and refusals. */
static void run_contract(const float mean[3], const float std[3], arena_t *scratch)
{
    int a = -1, b = -1;

    /* Truncation, not rounding: int(2 * 7 / 3) is 4, and a rounding
     * implementation would say 5. torchvision truncates. */
    tc_image_resized_size(3, 7, 2, &a, &b);
    CHECK_EQ_U(a, 2); CHECK_EQ_U(b, 4);

    /* Landscape is the same computation with the axes swapped. */
    tc_image_resized_size(7, 3, 2, &a, &b);
    CHECK_EQ_U(a, 4); CHECK_EQ_U(b, 2);

    /* A square is its own resize. */
    tc_image_resized_size(64, 64, 64, &a, &b);
    CHECK_EQ_U(a, 64); CHECK_EQ_U(b, 64);

    /* The largest inputs the module accepts. `target * longer` in int would
     * overflow here (65535 * 65535 > INT_MAX) — undefined behaviour that UBSan
     * traps on, which is why the multiply is done in double. */
    tc_image_resized_size(65535, 65535, 65535, &a, &b);
    CHECK_EQ_U(a, 65535); CHECK_EQ_U(b, 65535);

    tc_image_resized_size(65535, 32768, 224, &a, &b);
    CHECK_EQ_U(a, 447); CHECK_EQ_U(b, 224);

    /* Degenerate resizes are refused rather than guessed at. */
    uint8_t px[3 * 2 * 2] = {0};
    uint8_t out[3 * 2 * 2] = {0};
    CHECK(tc_image_resize_bicubic(out, 0, 2, px, 2, 2, scratch) == false);
    CHECK(tc_image_resize_bicubic(out, 2, 2, px, 2, 0, scratch) == false);
    CHECK(tc_image_resize_bicubic(out, 65536, 2, px, 2, 2, scratch) == false);

    /* A crop larger than its source violates the caller's contract, and the
     * module leaves the destination alone rather than reading past the end. */
    uint8_t dst[3 * 4 * 4];
    memset(dst, 0xAB, sizeof dst);
    tc_image_center_crop(dst, 4, 4, px, 2, 2);
    int untouched = 1;
    for (size_t i = 0; i < sizeof dst; i++) if (dst[i] != 0xAB) untouched = 0;
    CHECK(untouched == 1);

    /* Refusals from the pipeline, each with a reason rather than a bare false. */
    float t[3 * 4 * 4];
    char err[128];
    CHECK(tc_image_preprocess(t, px, 0, 2, 4, mean, std, scratch, err) == false);
    CHECK(err[0] != '\0');
    CHECK(tc_image_preprocess(t, px, 2, 2, 0, mean, std, scratch, err) == false);
    CHECK(err[0] != '\0');

    const float zero_std[3] = { 0.26862954f, 0.0f, 0.27577711f };
    CHECK(tc_image_preprocess(t, px, 2, 2, 2, mean, zero_std, scratch, err) == false);
    CHECK(err[0] != '\0');

    /* Exhaustion is reported, not crashed through. One page cannot hold a
     * 320x240 resize, and the arena must say so. */
    arena_t tiny = arena_create(1024, "tiny");
    CHECK(arena_ok(&tiny));
    const uint8_t *photo = need_bytes("in.photo", (uint64_t)320 * 240 * 3);
    float *big = (float *)malloc((size_t)224 * 224 * 3 * sizeof(float));
    CHECK(big != NULL);
    if (big != NULL) {
        CHECK(tc_image_preprocess(big, photo, 320, 240, 224, mean, std, &tiny, err) == false);
        CHECK(err[0] != '\0');
        free(big);
    }
    arena_destroy(&tiny);
}

int main(void)
{
    const char *path = getenv(FIXTURE_ENV);
    if (path == NULL) path = FIXTURE_PATH;

    arena_t fxarena = arena_create(8ull << 20, "fixtures");
    arena_t scratch = arena_create(8ull << 20, "scratch");
    CHECK(arena_ok(&fxarena));
    CHECK(arena_ok(&scratch));

    if (!gguf_open(&FX, path, &fxarena)) {
        fprintf(stderr, "  \033[31mFAIL\033[0m fixtures %s: %s\n", path, FX.err);
        return 1;
    }

    /* The normalization constants come from the fixture, not from a constant
     * in this file: they are BioCLIP-2's, the exporter writes them into every
     * model file, and a copy here could drift from both. */
    const gguf_kv_t *kv_mean = gguf_find(&FX, "preprocess.mean");
    const gguf_kv_t *kv_std  = gguf_find(&FX, "preprocess.std");
    if (kv_mean == NULL || kv_std == NULL ||
        kv_mean->type != GGUF_T_ARRAY || kv_std->type != GGUF_T_ARRAY ||
        kv_mean->v.arr.type != GGUF_T_FLOAT32 || kv_std->v.arr.type != GGUF_T_FLOAT32 ||
        kv_mean->v.arr.len != 3 || kv_std->v.arr.len != 3) {
        fprintf(stderr, "  fixture lacks 3-element f32 preprocess.mean/std\n");
        return 1;
    }
    /* Copied out, not aliased. Metadata arrays are packed into the mapping
     * with no alignment guarantee, so reading a float straight off that
     * pointer is undefined — UBSan catches it. src/vit.c reads the model's own
     * preprocess.mean/std the same way, for the same reason. */
    float mean[3], std[3];
    memcpy(mean, kv_mean->v.arr.data, sizeof mean);
    memcpy(std,  kv_std->v.arr.data,  sizeof std);

    const gguf_kv_t *kv_cases = gguf_find(&FX, "cases");
    if (kv_cases == NULL || kv_cases->type != GGUF_T_ARRAY ||
        kv_cases->v.arr.type != GGUF_T_STRING || kv_cases->v.arr.len == 0) {
        fprintf(stderr, "  fixture lacks a non-empty 'cases' string array\n");
        return 1;
    }

    printf("   %llu cases, gated byte-for-byte against PIL\n",
           (unsigned long long)kv_cases->v.arr.len);

    for (uint64_t i = 0; i < kv_cases->v.arr.len; i++) {
        char name[64];
        gguf_str_cstr(name, sizeof name, kv_cases->v.arr.strs[i]);
        run_case(name, mean, std, &scratch);
    }

    printf("   contract: sizes, refusals, exhaustion\n");
    run_contract(mean, std, &scratch);

    char b[32];
    printf("   scratch peak %s\n", arena_fmt_bytes(b, sizeof b, arena_peak(&scratch)));

    gguf_close(&FX);
    arena_destroy(&fxarena);
    arena_destroy(&scratch);
    TT_DONE();
}
